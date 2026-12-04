# PIPELINE 3 - BiLSTM on Frozen XLM-RoBERTa Embeddings

#   Pretrained XLM-RoBERTa (xlm-roberta-base), FROZEN
#     - per-sentence token embeddings computed once and cached to disk
#     - BiLSTM over those contextualised embeddings
#     - mean pooling across all timesteps
 
import os

import numpy as np
import pandas as pd
import openpyxl                                

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# =====================================================
# Independently tuned values for this pipeline
# =====================================================

HOMOGRAPH_NAME = "bukas"                                   # replace with current homograph
DATASET_FILE = f"{HOMOGRAPH_NAME}.csv"       # replace with current dataset

# Encoder (frozen)
MODEL_NAME = "xlm-roberta-base"
MAX_LEN = 64

# Train / test split 
TEST_SIZE = 0.15
RANDOM_STATE = 42                              

# Model architecture 
HIDDEN_DIM = 256
DROPOUT_RATE = 0.4

# Optimisation 
BATCH_SIZE = 16
LR = 0.0005
NUM_EPOCHS = 15
PATIENCE = 3                                   # early-stopping patience

# Optional learning-rate scheduler
USE_LR_SCHEDULER = False
SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 1
SCHEDULER_MIN_LR = 1e-6

# Cross-validation 
CV_SPLITS = 5
CV_EPOCHS = 5

# Output paths 
CACHE_FILE = f"{HOMOGRAPH_NAME}_cached_embeddings_and_split.pt"
BEST_MODEL_FILE = f"best_bilstm_{HOMOGRAPH_NAME}.pt"
PREDICTIONS_DIR = "xmlr_sentence_predictions"


# =============================================================================
# DEVICE
# =============================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {device}")
print(f"Homograph: {HOMOGRAPH_NAME}")


# =============================================================================
# LOAD DATASET
# =============================================================================
df = pd.read_csv(DATASET_FILE)

sentences = df["sentence"].tolist()
labels = torch.tensor(df["label"].values, dtype=torch.long)
num_classes = labels.unique().numel()

print(f"\nTotal samples: {len(df)}")
print(f"Number of classes: {num_classes}")
print("\nClass distribution:")
print(df["label"].value_counts())


# =============================================================================
# FROZEN XLM-R EMBEDDINGS AND TRAIN / TEST SPLIT
# =============================================================================
CACHE_KEYS = (
    "X_train",
    "X_test",
    "y_train",
    "y_test",
    "sent_test",
    "embeddings",
    "labels",
)

cache_is_usable = False

if os.path.exists(CACHE_FILE):
    # Caches written by this version hold only tensors, plain lists and ints,
    # so they load under the strict default of PyTorch >= 2.6
    try:
        cache = torch.load(CACHE_FILE, weights_only=True)
    except Exception:
        print(
            "\nCache was written in the older numpy format; loading it in "
            "compatibility mode."
        )
        cache = torch.load(CACHE_FILE, weights_only=False)

    if all(key in cache for key in CACHE_KEYS):
        print("\nLoading cached embeddings and data split ...")
        X_train = cache["X_train"]
        X_test = cache["X_test"]
        y_train = cache["y_train"]
        y_test = cache["y_test"]
        sent_test = list(cache["sent_test"])      
        embeddings = cache["embeddings"]
        labels = cache["labels"]
        cache_is_usable = True
    else:
        print(
            "\nExisting cache predates the cross-validation section and lacks "
            "the full embedding tensor. Recomputing (the split is seeded, so "
            "the train / test partition is unchanged)."
        )

if not cache_is_usable:
    print("\nComputing XLM-R embeddings ...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    encoder = AutoModel.from_pretrained(MODEL_NAME).to(device)
    encoder.eval()                              # XLM-R is frozen, never trained

    all_embeddings = []

    with torch.no_grad():
        for sent in tqdm(sentences, desc="Embedding sentences"):
            enc = tokenizer(
                sent,
                truncation=True,
                padding="max_length",
                max_length=MAX_LEN,
                return_tensors="pt",
            ).to(device)

            outputs = encoder(**enc)
            seq_emb = outputs.last_hidden_state.squeeze(0).cpu()    
            all_embeddings.append(seq_emb)

    embeddings = torch.stack(all_embeddings)
    sentences = np.array(sentences)

    X_train, X_test, y_train, y_test, sent_train, sent_test = train_test_split(
        embeddings,
        labels,
        sentences,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    sent_test = list(sent_test)

    torch.save(
        {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "sent_test": sent_test,
            "embeddings": embeddings,
            "labels": labels,
        },
        CACHE_FILE,
    )

    print("Cached embeddings and splits saved.")

print(f"\nEmbedding tensor shape: {embeddings.shape}")
print(f"Train samples: {len(y_train)} | Test samples: {len(y_test)}")


# =============================================================================
# DATALOADERS
# =============================================================================
train_loader = DataLoader(
    TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True
)
test_loader = DataLoader(
    TensorDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False
)


# =============================================================================
# MODEL DEFINITION
#  
# BiLSTM over the frozen XLM-R token embeddings, followed by mean pooling over
# the sequence and a linear classifier.
# =============================================================================
class BiLSTMClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout):
        super().__init__()

        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True,
        )

        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, output_dim),
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        pooled = lstm_out.mean(dim=1)           # mean over ALL timesteps
        return self.fc(pooled)


# =============================================================================
# TRAINING SETUP
# =============================================================================
model = BiLSTMClassifier(
    input_dim=X_train.size(-1),
    hidden_dim=HIDDEN_DIM,
    output_dim=num_classes,
    dropout=DROPOUT_RATE,
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# Optional Learning Rate scheduler 
if USE_LR_SCHEDULER:
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",                      # minimise validation loss
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
        min_lr=SCHEDULER_MIN_LR,
    )
else:
    scheduler = None

print("\nHyperparameters:")
print(
    f"batch_size={BATCH_SIZE}, lr={LR}, hidden_dim={HIDDEN_DIM}, "
    f"dropout_rate={DROPOUT_RATE}, num_epochs={NUM_EPOCHS}, max_len={MAX_LEN}"
)


# =============================================================================
# TRAINING LOOP (with early stopping on validation loss)
# =============================================================================
best_val_loss = float("inf")
epochs_no_improve = 0

train_losses, val_losses = [], []
train_accuracies, val_accuracies = [], []

for epoch in range(NUM_EPOCHS):

    # training
    model.train()
    train_loss = 0
    correct = 0

    for X, y in train_loader:
        X, y = X.to(device), y.to(device)

        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        correct += (logits.argmax(1) == y).sum().item()

    train_acc = correct / len(y_train)

    # validation 
    model.eval()
    val_loss = 0
    correct = 0

    with torch.no_grad():
        for X, y in test_loader:
            X, y = X.to(device), y.to(device)

            logits = model(X)
            loss = criterion(logits, y)

            val_loss += loss.item()
            correct += (logits.argmax(1) == y).sum().item()

    val_acc = correct / len(y_test)

    # optional learning rate scheduler  
    if scheduler is not None:
        scheduler.step(val_loss / len(test_loader))

    # history 
    train_losses.append(train_loss / len(train_loader))
    val_losses.append(val_loss / len(test_loader))
    train_accuracies.append(train_acc)
    val_accuracies.append(val_acc)

    print(
        f"Epoch {epoch+1:02d} | "
        f"Train Acc: {train_acc:.4f} | "
        f"Val Acc: {val_acc:.4f}"
    )

    # early stopping 
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        epochs_no_improve = 0
        torch.save(model.state_dict(), BEST_MODEL_FILE)
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= PATIENCE:
            print("Early stopping triggered.")
            break


# =============================================================================
# FINAL EVALUATION ON THE HELD-OUT SPLIT
# =============================================================================
model.load_state_dict(torch.load(BEST_MODEL_FILE))
model.eval()

y_true, y_pred = [], []
all_sentences = []
idx = 0

with torch.no_grad():
    for X, y in test_loader:
        batch_size_curr = X.size(0)

        X = X.to(device)
        preds = model(X).argmax(1).cpu()

        y_true.extend(y.numpy())
        y_pred.extend(preds.numpy())

        # test_loader uses shuffle=False, so sentences line up with predictions
        all_sentences.extend(sent_test[idx : idx + batch_size_curr])
        idx += batch_size_curr


# =============================================================================
# SAVE CORRECT / WRONG PREDICTIONS PER SENTENCE
# =============================================================================
results_df = pd.DataFrame(
    {
        "homograph": HOMOGRAPH_NAME,
        "sentence": all_sentences,
        "true_label": y_true,
        "predicted_label": y_pred,
    }
)

correct_df = results_df[results_df["true_label"] == results_df["predicted_label"]]
wrong_df = results_df[results_df["true_label"] != results_df["predicted_label"]]

os.makedirs(PREDICTIONS_DIR, exist_ok=True)
output_file = os.path.join(PREDICTIONS_DIR, f"{HOMOGRAPH_NAME}_predictions.xlsx")

with pd.ExcelWriter(output_file) as writer:
    correct_df.to_excel(writer, sheet_name="Correct", index=False)
    wrong_df.to_excel(writer, sheet_name="Wrong", index=False)

print(f"\nSaved {len(correct_df)} correct and {len(wrong_df)} wrong predictions")
print(f"to {output_file}")


# =============================================================================
# METRICS
# =============================================================================

# per-class metrics 
classes = sorted(df["label"].unique())
for cls in classes:
    cls_precision = precision_score(
        y_true, y_pred, labels=[cls], average="weighted", zero_division=0
    )
    cls_recall = recall_score(
        y_true, y_pred, labels=[cls], average="weighted", zero_division=0
    )
    cls_f1 = f1_score(
        y_true, y_pred, labels=[cls], average="weighted", zero_division=0
    )
    print(
        f"Class {cls}: Precision={cls_precision:.4f}, "
        f"Recall={cls_recall:.4f}, F1={cls_f1:.4f}"
    )

# overall weighted metrics 
print("\nOverall Weighted Metrics:")
print(
    f"Precision: "
    f"{precision_score(y_true, y_pred, average='weighted', zero_division=0):.4f}"
)
print(
    f"Recall:    "
    f"{recall_score(y_true, y_pred, average='weighted', zero_division=0):.4f}"
)
print(
    f"F1-score:  "
    f"{f1_score(y_true, y_pred, average='weighted', zero_division=0):.4f}"
)

# full classification report 
print("\nClassification Report:")
print(classification_report(y_true, y_pred, zero_division=0, digits=4))


# =============================================================================
# CONFUSION MATRIX (text output)
# =============================================================================
cm = confusion_matrix(y_true, y_pred)

print("\nConfusion Matrix:")
print(cm)


# =============================================================================
#  5-FOLD CROSS-VALIDATION ON THE FULL DATASET
# 
# Same procedure as Pipeline 1:
# =============================================================================
print(
    f"\nRunning {CV_SPLITS}-fold cross-validation on the full dataset "
    f"({len(embeddings)} samples)."
)

kf = KFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)

cv_accs = []
cv_f1s = []

for fold, (train_idx, val_idx) in enumerate(kf.split(embeddings)):
    print(f"\n=== Fold {fold + 1}/{CV_SPLITS} ===")

    # fold data loaders 
    X_train_cv, X_val_cv = embeddings[train_idx], embeddings[val_idx]
    y_train_cv, y_val_cv = labels[train_idx], labels[val_idx]

    train_loader_cv = DataLoader(
        TensorDataset(X_train_cv, y_train_cv), batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader_cv = DataLoader(
        TensorDataset(X_val_cv, y_val_cv), batch_size=BATCH_SIZE, shuffle=False
    )

    # fresh model per fold 
    model_cv = BiLSTMClassifier(
        input_dim=embeddings.size(-1),
        hidden_dim=HIDDEN_DIM,
        output_dim=num_classes,
        dropout=DROPOUT_RATE,
    ).to(device)

    optimizer_cv = torch.optim.Adam(model_cv.parameters(), lr=LR)
    criterion_cv = nn.CrossEntropyLoss()

    # train fold
    for epoch in range(CV_EPOCHS):
        model_cv.train()
        total_loss = 0

        for X, y in train_loader_cv:
            X, y = X.to(device), y.to(device)

            optimizer_cv.zero_grad()
            logits = model_cv(X)
            loss = criterion_cv(logits, y)
            loss.backward()
            optimizer_cv.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader_cv)
        print(f"Epoch {epoch+1}/{CV_EPOCHS} - Avg Train Loss: {avg_loss:.4f}")

    # evaluate fold 
    model_cv.eval()
    all_labels_cv, all_preds_cv = [], []

    with torch.no_grad():
        for X, y in val_loader_cv:
            X = X.to(device)
            preds = model_cv(X).argmax(1).cpu()

            all_labels_cv.extend(y.numpy())
            all_preds_cv.extend(preds.numpy())

    acc_fold = (np.array(all_labels_cv) == np.array(all_preds_cv)).mean()
    f1_fold = f1_score(all_labels_cv, all_preds_cv, average="weighted", zero_division=0)

    cv_accs.append(acc_fold)
    cv_f1s.append(f1_fold)

    print(f"Fold {fold+1} Results -> Accuracy: {acc_fold:.4f}, F1: {f1_fold:.4f}")


# =============================================================================
# CROSS-VALIDATION SUMMARY
# =============================================================================
print("\n=== Cross-Validation Summary ===")
print(f"Accuracy: {np.mean(cv_accs):.4f} +/- {np.std(cv_accs):.4f}")
print(f"F1 Score: {np.mean(cv_f1s):.4f} +/- {np.std(cv_f1s):.4f}")
print("DONE")

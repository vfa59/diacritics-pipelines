# PIPELINE 2 - BiLSTM with Local Context Window + FastText Embeddings

# Pretrained Tagalog FastText embeddings (fine-tuned during training)
# - BiLSTM over the full sentence
# - a fixed local context window of +/- WINDOW_SIZE tokens (words) around the
#  target homograph is sliced out of the LSTM outputs

import os
import glob
import pickle
from collections import Counter

import numpy as np
import pandas as pd
import spacy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset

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

HOMOGRAPH_NAME = "bukas"                        # replace with current homograph
DATASET_FILE = "bukas.csv"         # replace with current dataset 
FASTTEXT_FILE = "cc.tl.300.vec"
FASTTEXT_CACHE = "fasttext_cache.pt"
SPACY_MODEL = "en_core_web_sm"

# Train / test split 
TEST_SIZE = 0.15
RANDOM_STATE = 42                            

# Model architecture 
HIDDEN_DIM = 128
DROPOUT_RATE = 0.4
WINDOW_SIZE = 3                                # +/- tokens (words) around the homograph 

# Optimisation 
BATCH_SIZE = 16
LR = 0.0001
WEIGHT_DECAY = 1e-5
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
VOCAB_DIR = "."
RESULTS_FILE = f"training_results_{HOMOGRAPH_NAME}.csv"
PREDICTIONS_DIR = "diacritics_window"


# =============================================================================
# MODEL CHECKPOINT NAMING
# Picks the next unused best_model_<homograph>_<n>.pt so repeated runs do not
# overwrite earlier checkpoints.
# =============================================================================

def get_next_model_filename(homograph_name, base_dir="."):
    pattern = os.path.join(base_dir, f"best_model_{homograph_name}_*.pt")
    existing = glob.glob(pattern)

    if not existing:
        return os.path.join(base_dir, f"best_model_{homograph_name}_1.pt")

    numbers = []
    for f in existing:
        try:
            n = int(f.split("_")[-1].split(".")[0])
            numbers.append(n)
        except ValueError:
            continue

    next_idx = max(numbers) + 1 if numbers else 1
    return os.path.join(base_dir, f"best_model_{homograph_name}_{next_idx}.pt")


save_path = get_next_model_filename(HOMOGRAPH_NAME)


# =============================================================================
# FASTTEXT EMBEDDING LOADING 
# =============================================================================
def load_fasttext_vectors_cached(vec_path, cache_path=FASTTEXT_CACHE):
    if os.path.exists(cache_path):
        print(f"Loading cached FastText vectors from {cache_path} ...")
        return torch.load(cache_path)

    print("Reading FastText .vec file (first run, may take a while) ...")

    vocab = {}
    vectors = []

    with open(vec_path, "r", encoding="utf-8", newline="\n", errors="ignore") as f:
        next(f)                                # skip the "<n_words> <dim>" header
        for line in f:
            tokens = line.rstrip().split(" ")
            word = tokens[0]
            vec = torch.tensor(list(map(float, tokens[1:])))
            vocab[word] = len(vectors)
            vectors.append(vec)

    vectors = torch.stack(vectors)
    torch.save((vocab, vectors), cache_path)
    print(f"Cached FastText vectors to {cache_path}")

    return vocab, vectors


ft_vocab_dict, ft_vectors = load_fasttext_vectors_cached(FASTTEXT_FILE)


# =============================================================================
# TOKENISATION AND HOMOGRAPH LOCATION
# =============================================================================
spacy_tok = spacy.load(SPACY_MODEL)


def tokenize(text):
    return [tok.text.lower() for tok in spacy_tok(text)]


def get_homograph_position(tokens, target=HOMOGRAPH_NAME):
    try:
        return tokens.index(target)
    except ValueError:
        return len(tokens) // 2


# =============================================================================
# LOAD DATASET AND BUILD THE TRAIN / TEST SPLIT
# =============================================================================
df = pd.read_csv(DATASET_FILE)

train_df, test_df = train_test_split(
    df,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=df["label"],
)

print(f"\nHomograph: {HOMOGRAPH_NAME}")
print(f"Total samples: {len(df)}")
print(f"Train samples: {len(train_df)} | Test samples: {len(test_df)}")


# =============================================================================
# VOCABULARY (built from the training split only)
# =============================================================================
def build_vocab(token_lists, specials=["<unk>", "<pad>"]):
    counter = Counter()
    for tokens in token_lists:
        counter.update(tokens)

    sorted_tokens = specials + [word for word, _ in counter.most_common()]
    stoi = {word: idx for idx, word in enumerate(sorted_tokens)}
    itos = {idx: word for word, idx in stoi.items()}
    return stoi, itos


train_tokens = [tokenize(text) for text in train_df["sentence"]]
stoi, itos = build_vocab(train_tokens)

# Persist the mappings so saved checkpoints can be reused later.
stoi_path = os.path.join(VOCAB_DIR, f"stoi_{HOMOGRAPH_NAME}_window_pipeline1.pkl")
itos_path = os.path.join(VOCAB_DIR, f"itos_{HOMOGRAPH_NAME}_window_pipeline1.pkl")

with open(stoi_path, "wb") as f:
    pickle.dump(stoi, f)
with open(itos_path, "wb") as f:
    pickle.dump(itos, f)

print(f"Saved stoi to {stoi_path}")
print(f"Saved itos to {itos_path}")

unk_idx = stoi["<unk>"]
pad_idx = stoi["<pad>"]


def numericalize(tokens):
    return [stoi.get(token, unk_idx) for token in tokens]


# =============================================================================
# DATASET AND BATCHING
# Each item carries the homograph's token index alongside the sentence, so the
# model knows where to centre its context window.
# =============================================================================
class TextDataset(Dataset):
    def __init__(self, df, tokenizer, numericalizer):
        self.df = df
        self.tokenizer = tokenizer
        self.numericalizer = numericalizer

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        text = self.df.iloc[idx]["sentence"]
        label = self.df.iloc[idx]["label"]

        tokens = self.tokenizer(text)
        indices = self.numericalizer(tokens)
        homograph_pos = get_homograph_position(tokens)

        return (
            torch.tensor(indices, dtype=torch.long),
            torch.tensor(label, dtype=torch.long),
            torch.tensor(homograph_pos, dtype=torch.long),
        )


def collate_fn(batch):
    texts, labels, homograph_positions = zip(*batch)
    texts = torch.nn.utils.rnn.pad_sequence(
        texts, batch_first=True, padding_value=pad_idx
    )
    return texts, torch.tensor(labels), torch.tensor(homograph_positions)


train_dataset = TextDataset(train_df, tokenize, numericalize)
test_dataset = TextDataset(test_df, tokenize, numericalize)

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn
)
test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn
)


# =============================================================================
# EMBEDDING MATRIX
# Rows for words present in FastText are initialised from the pretrained
# vectors; words absent from FastText stay as zero vectors.
# =============================================================================
vocab_size = len(stoi)
embedding_dim = ft_vectors.shape[1]
output_dim = len(df["label"].unique())

pretrained_embeddings = torch.zeros(vocab_size, embedding_dim)
for word, idx in stoi.items():
    if word in ft_vocab_dict:
        pretrained_embeddings[idx] = ft_vectors[ft_vocab_dict[word]]


# =============================================================================
# MODEL DEFINITION
# BiLSTM over the full sentence, but classification reads only a local window
# of +/- window_size tokens (words) centred on the homograph.
# =============================================================================
class BiLSTMClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim,
        hidden_dim,
        output_dim,
        pad_idx,
        pretrained_embeddings,
        dropout_rate=0.3,
        window_size=3,
    ):
        super(BiLSTMClassifier, self).__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.embedding.weight.data.copy_(pretrained_embeddings)

        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            bidirectional=True,
            batch_first=True,
            dropout=dropout_rate,
        )

        self.dropout = nn.Dropout(dropout_rate)
        self.window_size = window_size

        # attention layer scoring each token inside the local context window
        self.attn = nn.Linear(hidden_dim * 2, 1)

        # final classifier
        self.fc = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, text, homograph_positions):
        """
        text:                (batch, seq_len)
        homograph_positions: (batch,) index of the target homograph per sentence
        """
        embedded = self.embedding(text)                  
        lstm_out, _ = self.lstm(embedded)                 

        batch_size, seq_len, hidden_size = lstm_out.size()
        outputs = []

        for i in range(batch_size):
            pos = homograph_positions[i]

            # window is clipped at the sentence boundaries
            left = max(0, pos - self.window_size)
            right = min(seq_len, pos + self.window_size + 1)

            local_context = lstm_out[i, left:right, :]           

            attn_weights = torch.softmax(
                self.attn(local_context).squeeze(-1), dim=0
            )                                                     

            context_vec = torch.sum(
                attn_weights.unsqueeze(-1) * local_context, dim=0
            )                                                     

            outputs.append(context_vec)

        outputs = torch.stack(outputs)                   
        outputs = self.dropout(outputs)
        return self.fc(outputs)


# =============================================================================
# TRAINING SETUP
# =============================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = BiLSTMClassifier(
    vocab_size=vocab_size,
    embedding_dim=embedding_dim,
    hidden_dim=HIDDEN_DIM,
    output_dim=output_dim,
    pad_idx=pad_idx,
    pretrained_embeddings=pretrained_embeddings,
    dropout_rate=DROPOUT_RATE,
    window_size=WINDOW_SIZE,
).to(device)

criterion = nn.CrossEntropyLoss().to(device)
optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

# Optional LR scheduler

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

print(f"\nUsing device: {device}")
print("Hyperparameters:")
print(
    f"batch_size={BATCH_SIZE}, lr={LR}, weight_decay={WEIGHT_DECAY}, "
    f"hidden_dim={HIDDEN_DIM}, dropout_rate={DROPOUT_RATE}, "
    f"num_epochs={NUM_EPOCHS}, window_size={WINDOW_SIZE}"
)


# =============================================================================
# TRAINING LOOP (with early stopping on validation loss)
# =============================================================================
best_val_loss = float("inf")
best_val_acc = 0.0
best_state_dict = None
epochs_no_improve = 0

train_losses, val_losses = [], []

for epoch in range(NUM_EPOCHS):

    # train
    model.train()
    total_train_loss, correct_train, total_train = 0, 0, 0

    for texts, labels, homograph_pos in train_loader:
        texts, labels = texts.to(device), labels.to(device)
        homograph_pos = homograph_pos.to(device)

        optimizer.zero_grad()
        predictions = model(texts, homograph_pos)
        loss = criterion(predictions, labels)
        loss.backward()
        optimizer.step()

        total_train_loss += loss.item()
        _, predicted = torch.max(predictions, 1)
        correct_train += (predicted == labels).sum().item()
        total_train += labels.size(0)

    avg_train_loss = total_train_loss / len(train_loader)
    train_accuracy = correct_train / total_train

    # validation
    model.eval()
    total_val_loss, correct_val, total_val = 0, 0, 0

    with torch.no_grad():
        for texts, labels, homograph_pos in test_loader:
            texts, labels = texts.to(device), labels.to(device)
            homograph_pos = homograph_pos.to(device)

            predictions = model(texts, homograph_pos)
            loss = criterion(predictions, labels)

            total_val_loss += loss.item()
            _, predicted = torch.max(predictions, 1)
            correct_val += (predicted == labels).sum().item()
            total_val += labels.size(0)

    avg_val_loss = total_val_loss / len(test_loader)
    val_accuracy = correct_val / total_val

    # optional learning rate scheduler 
    if scheduler is not None:
        scheduler.step(avg_val_loss)

    train_losses.append(avg_train_loss)
    val_losses.append(avg_val_loss)

    print(
        f"Epoch {epoch+1}/{NUM_EPOCHS}, "
        f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_accuracy:.4f}, "
        f"Val Loss: {avg_val_loss:.4f}, Val Acc: {val_accuracy:.4f}"
    )

    # early stopping 
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        best_val_acc = val_accuracy
        best_state_dict = model.state_dict()
        epochs_no_improve = 0
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= PATIENCE:
            print(f"Early stopping at epoch {epoch+1}")
            break


# =============================================================================
# SAVE BEST CHECKPOINT
# =============================================================================
if best_state_dict is not None:
    torch.save(best_state_dict, save_path)
    print(
        f"Best model saved to {save_path} "
        f"with Val Loss={best_val_loss:.4f}, Val Acc={best_val_acc:.4f}"
    )


# =============================================================================
# FINAL EVALUATION ON THE HELD-OUT SPLIT
# =============================================================================
model.load_state_dict(best_state_dict)         # use best weights
model.eval()

all_labels, all_preds = [], []

with torch.no_grad():
    for texts, labels, homograph_pos in test_loader:
        texts = texts.to(device)
        labels = labels.to(device)
        homograph_pos = homograph_pos.to(device)

        outputs = model(texts, homograph_pos)
        _, predicted = torch.max(outputs, 1)

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(predicted.cpu().numpy())

precision = precision_score(all_labels, all_preds, average="weighted", zero_division=0)
recall = recall_score(all_labels, all_preds, average="weighted", zero_division=0)
f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)

print(f"\nPrecision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")


# =============================================================================
# SAVE RUN RESULTS TO CSV
# =============================================================================
row = {
    "model_file": os.path.basename(save_path),
    "batch_size": BATCH_SIZE,
    "lr": LR,
    "weight_decay": WEIGHT_DECAY,
    "hidden_dim": HIDDEN_DIM,
    "dropout_rate": DROPOUT_RATE,
    "num_epochs": NUM_EPOCHS,
    "train_accuracy": train_accuracy,          # last epoch's train acc
    "val_accuracy": val_accuracy,              # last epoch's val acc
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
}

if not os.path.exists(RESULTS_FILE):
    pd.DataFrame([row]).to_csv(RESULTS_FILE, index=False)
else:
    pd.DataFrame([row]).to_csv(RESULTS_FILE, mode="a", header=False, index=False)

print(f"Saved results to {RESULTS_FILE}")


# =============================================================================
# CONFUSION MATRIX AND CLASSIFICATION REPORT (text output)
# =============================================================================
cm = confusion_matrix(all_labels, all_preds)
label_names = sorted(df["label"].unique())

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(
    classification_report(
        all_labels,
        all_preds,
        target_names=[str(l) for l in label_names],
        zero_division=0,
        digits=4,
    )
)


# =============================================================================
# SAVE CORRECT / INCORRECT PREDICTIONS PER SENTENCE
# =============================================================================
os.makedirs(PREDICTIONS_DIR, exist_ok=True)

correct_rows = []
incorrect_rows = []

test_sentences = test_df["sentence"].tolist()
test_labels = test_df["label"].tolist()

for sentence, true_label, pred_label in zip(test_sentences, test_labels, all_preds):
    row = {
        "sentence": sentence,
        "true_label": true_label,
        "predicted_label": pred_label,
    }
    if true_label == pred_label:
        correct_rows.append(row)
    else:
        incorrect_rows.append(row)

correct_file = os.path.join(
    PREDICTIONS_DIR, f"{HOMOGRAPH_NAME}_correct_predictions.csv"
)
incorrect_file = os.path.join(
    PREDICTIONS_DIR, f"{HOMOGRAPH_NAME}_incorrect_predictions.csv"
)

pd.DataFrame(correct_rows).to_csv(correct_file, index=False)
pd.DataFrame(incorrect_rows).to_csv(incorrect_file, index=False)

print(f"Saved {len(correct_rows)} correct predictions to {correct_file}")
print(f"Saved {len(incorrect_rows)} incorrect predictions to {incorrect_file}")


# =============================================================================
# 5-FOLD CROSS-VALIDATION ON THE FULL DATASET
# 
# Same procedure as Pipeline 1.  A fresh model is trained per
# fold for a fixed number of epochs (no early stopping, no scheduler and no
# gradient clipping) to keep runtime manageable.
# =============================================================================
full_df = df.reset_index(drop=True)
print(
    f"\nRunning {CV_SPLITS}-fold cross-validation on the full dataset "
    f"({len(full_df)} samples)."
)

full_dataset = TextDataset(full_df, tokenize, numericalize)
kf = KFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)

cv_accs = []
cv_f1s = []

for fold, (train_idx, val_idx) in enumerate(kf.split(full_dataset)):
    print(f"\n=== Fold {fold + 1}/{CV_SPLITS} ===")

    # fold data loaders 
    train_subset = Subset(full_dataset, train_idx)
    val_subset = Subset(full_dataset, val_idx)

    train_loader_cv = DataLoader(
        train_subset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn
    )
    val_loader_cv = DataLoader(
        val_subset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn
    )

    # fresh model per fold 
    model_cv = BiLSTMClassifier(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        hidden_dim=HIDDEN_DIM,
        output_dim=output_dim,
        pad_idx=pad_idx,
        pretrained_embeddings=pretrained_embeddings,
        dropout_rate=DROPOUT_RATE,
        window_size=WINDOW_SIZE,
    ).to(device)

    optimizer_cv = optim.Adam(model_cv.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion_cv = nn.CrossEntropyLoss().to(device)

    #  train fold 
    for epoch in range(CV_EPOCHS):
        model_cv.train()
        total_loss = 0

        for texts, labels, homograph_pos in train_loader_cv:
            texts, labels = texts.to(device), labels.to(device)
            homograph_pos = homograph_pos.to(device)

            optimizer_cv.zero_grad()
            predictions = model_cv(texts, homograph_pos)
            loss = criterion_cv(predictions, labels)
            loss.backward()
            optimizer_cv.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader_cv)
        print(f"Epoch {epoch+1}/{CV_EPOCHS} - Avg Train Loss: {avg_loss:.4f}")

    #  evaluate fold 
    model_cv.eval()
    all_labels_cv, all_preds_cv = [], []

    with torch.no_grad():
        for texts, labels, homograph_pos in val_loader_cv:
            texts, labels = texts.to(device), labels.to(device)
            homograph_pos = homograph_pos.to(device)

            outputs = model_cv(texts, homograph_pos)
            _, predicted = torch.max(outputs, 1)

            all_labels_cv.extend(labels.cpu().numpy())
            all_preds_cv.extend(predicted.cpu().numpy())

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

import pandas as pd
import numpy as np
from gensim.models import KeyedVectors
from sklearn.model_selection import GridSearchCV, train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from nltk.tokenize import word_tokenize
import nltk
import re
#nltk.download('punkt')

df = pd.read_csv("puno_5000_cleaned.csv")
df['Tokens'] = df['sentence'].apply(lambda x: re.findall(r'\b\w+\b', str(x).lower()))

train_df, val_df = train_test_split(df, test_size=0.15, random_state=42, stratify=df['label'])

def load_fasttext_vec(file_path, expected_dim=300):
    word_vectors = {}
    skipped = 0
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        next(f)  # skip header line
        for line in f:
            parts = line.rstrip().split(' ')
            word = parts[0]
            vec = parts[1:]
            if len(vec) != expected_dim:
                skipped += 1
                continue
            word_vectors[word] = np.array(vec, dtype=np.float32)
    print(f"Skipped {skipped} lines due to vector size mismatch.")
    return word_vectors

vec_file = "cc.tl.300.vec"
fasttext_vectors = load_fasttext_vec(vec_file)

def sentence_to_vector(tokens, model, dim=300):
    vectors = [model[word] for word in tokens if word in model]
    return np.mean(vectors, axis=0) if vectors else np.zeros(dim)

X_train = np.array([sentence_to_vector(tokens, fasttext_vectors) for tokens in train_df['Tokens']])
y_train = train_df['label'].values

X_val = np.array([sentence_to_vector(re.findall(r'\b\w+\b', str(s).lower()), fasttext_vectors) for s in val_df['sentence']])
y_val = val_df['label'].values

models = {
    "SVM": (SVC(), {"C": [0.01, 0.1, 1, 10], "kernel": ['linear', 'rbf']})
}

cv_strategy = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

for model_name, (model, param_grid) in models.items():
    grid_search = GridSearchCV(model, param_grid, cv=cv_strategy, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_

    y_pred = best_model.predict(X_val)
    accuracy = accuracy_score(y_val, y_pred)
    print(f"{model_name} - Best Params: {grid_search.best_params_}")
    print(f"Validation Accuracy: {accuracy:.4f}")
    print(classification_report(y_val, y_pred, digits=4))
    print("-" * 50)
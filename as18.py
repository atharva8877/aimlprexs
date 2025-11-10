# Implementation an Email Spam Detection model using a Support Vector Machine (SVM) for binary classification, where emails are categorized as Normal (Not Spam) or Abnormal (Spam). Apply oversampling or undersampling techniques to handle class imbalance and analyze model performance using appropriate evaluation metrics.
import pandas as pd
import numpy as np
import re
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE

# Load dataset (using emails dataset for spam detection)
df = pd.read_csv('aiml data set/emails_16_17_18_19.csv')
print(df.head())
df.dropna(inplace=True)

# Basic text cleaning
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

df['clean_text'] = df['text'].apply(preprocess)

# Assume 'label' column: 0 for normal, 1 for spam
# If not, map sentiment or create dummy
if 'label' not in df.columns:
    df['label'] = df['sentiment'].map({'positive': 0, 'negative': 1, 'neutral': 0})  # Dummy mapping

# Build vocabulary
vocab = set()
for text in df['clean_text']:
    vocab.update(text.split())

vocab = list(vocab)
word_to_idx = {word: i for i, word in enumerate(vocab)}

# Convert text to vectors
def text_to_vector(text):
    words = text.split()
    vector = np.zeros(len(vocab))
    for word in words:
        if word in word_to_idx:
            vector[word_to_idx[word]] += 1
    return vector

X = np.array([text_to_vector(text) for text in df['clean_text']])
y = df['label'].values

# Handle class imbalance with SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)

# SVM from scratch
class SVM:
    def __init__(self, learning_rate=0.001, lambda_param=0.01, n_iters=1000):
        self.lr = learning_rate
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.w = None
        self.b = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        y_ = np.where(y <= 0, -1, 1)
        self.w = np.zeros(n_features)
        self.b = 0

        for _ in range(self.n_iters):
            for idx, x_i in enumerate(X):
                condition = y_[idx] * (np.dot(x_i, self.w) - self.b) >= 1
                if condition:
                    self.w -= self.lr * (2 * self.lambda_param * self.w)
                else:
                    self.w -= self.lr * (2 * self.lambda_param * self.w - np.dot(x_i, y_[idx]))
                    self.b -= self.lr * y_[idx]

    def predict(self, X):
        approx = np.dot(X, self.w) - self.b
        return np.sign(approx)

# Train SVM
svm = SVM()
svm.fit(X_train, y_train)
y_pred = svm.predict(X_test)

# Convert predictions back to 0/1
y_pred = np.where(y_pred == -1, 0, 1)

# Evaluate
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))

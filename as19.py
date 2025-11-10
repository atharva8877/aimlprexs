import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv('aiml data set/emails_16_17_18_19.csv')
df.dropna(inplace=True)

# Features & labels
X = df.drop(columns=['Prediction', 'Email No.'], errors='ignore').values
y = np.where(df['Prediction'] == 1, 1, -1)

# Scale data (very important for SVM!)
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Linear kernel
def linear_kernel(x1, x2):
    return np.dot(x1, x2)

# Train SVM (with bias + regularization)
def train_svm(X, y, lr=0.0005, epochs=100, C=1.0):
    n = len(X)
    alpha = np.zeros(n)
    b = 0
    K = np.array([[linear_kernel(X[i], X[j]) for j in range(n)] for i in range(n)])

    for _ in range(epochs):
        for i in range(n):
            prediction = np.sum(alpha * y * K[:, i]) + b
            if y[i] * prediction < 1:
                alpha[i] += lr * (1 - y[i] * prediction)
                b += lr * y[i]
            else:
                alpha[i] -= lr * C * alpha[i]
    return alpha, b

# Prediction
def predict_svm(X_train, y_train, alpha, b, X_test):
    preds = []
    for x in X_test:
        decision = np.sum(alpha * y_train * np.dot(X_train, x)) + b
        preds.append(1 if decision > 0 else -1)
    return np.array(preds)

# Train model
alpha, b = train_svm(X_train, y_train)

# Predict
y_pred = predict_svm(X_train, y_train, alpha, b, X_test)

# Evaluation
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Accuracy:", round(accuracy_score(y_test, y_pred), 3))
print("Precision:", round(precision_score(y_test, y_pred, pos_label=1), 3))
print("Recall:", round(recall_score(y_test, y_pred, pos_label=1), 3))
print("F1-Score:", round(f1_score(y_test, y_pred, pos_label=1), 3))

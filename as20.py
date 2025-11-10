import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('aiml data set/student_performance_dataset_20.csv')
df.dropna(inplace=True)

# Encode categorical if any, but here Pass_Fail is string
X = df[['Study_Hours_per_Week', 'Attendance_Rate', 'Internal_Scores']].values
y = np.where(df['Pass_Fail'] == 'Pass', 1, -1)

# Scale features to prevent kernel explosion
scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

def poly_kernel(x1, x2, degree=2, c=1):
    return (np.dot(x1, x2) + c) ** degree

def train_svm(X, y, lr=0.0005, epochs=300, C=1.0):
    n = len(X)
    alpha = np.zeros(n)
    K = np.array([[poly_kernel(X[i], X[j]) for j in range(n)] for i in range(n)])
    for _ in range(epochs):
        for i in range(n):
            margin = y[i] * np.sum(alpha * y * K[:, i])
            if margin < 1:
                alpha[i] += lr * (1 - margin)
            else:
                alpha[i] -= lr * C * alpha[i]
    return alpha

def predict_svm(X_train, y_train, alpha, X_test):
    preds = []
    for x in X_test:
        score = sum(alpha[i] * y_train[i] * poly_kernel(X_train[i], x) for i in range(len(alpha)))
        preds.append(1 if score > 0 else -1)
    return np.array(preds)

alpha = train_svm(X_train, y_train)
y_pred = predict_svm(X_train, y_train, alpha, X_test)

precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Precision:", round(precision, 3))
print("Recall:", round(recall, 3))
print("F1-Score:", round(f1, 3))

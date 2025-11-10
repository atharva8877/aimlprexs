# Implement a Linear Regression model to predict house prices from area, bedrooms, and location features. Apply K-Fold Cross-Validation to validate the model.
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv('aiml data set/House Price Prediction Dataset_11.csv')
print(df.head())

# Features and target
X = df[['Area', 'Bedrooms', 'Bathrooms']].values
y = df['Price'].values

# Encode location if needed, but for now use numerical features

# Linear Regression from scratch
class LinearRegressionScratch:
    def __init__(self):
        self.weights = None

    def fit(self, X, y):
        # Add bias term
        X = np.c_[np.ones(X.shape[0]), X]
        # Normal equation
        self.weights = np.linalg.inv(X.T @ X) @ X.T @ y

    def predict(self, X):
        X = np.c_[np.ones(X.shape[0]), X]
        return X @ self.weights

# K-Fold Cross-Validation
kf = KFold(n_splits=5, shuffle=True, random_state=42)
mse_scores = []
r2_scores = []

for train_index, test_index in kf.split(X):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    model = LinearRegressionScratch()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    mse_scores.append(mse)
    r2_scores.append(r2)

print(f"Average MSE: {np.mean(mse_scores):.4f}")
print(f"Average R²: {np.mean(r2_scores):.4f}")
print("MSE scores:", mse_scores)
print("R² scores:", r2_scores)

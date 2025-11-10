# Create a Linear Regression model to forecast monthly sales using ad spend, discounts, and customer footfall. Use 5-Fold Cross-Validation to assess prediction accuracy.
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score

# Generate synthetic sales data since no specific dataset is provided
np.random.seed(42)
n_samples = 1000
ad_spend = np.random.uniform(1000, 10000, n_samples)
discounts = np.random.uniform(0, 50, n_samples)
customer_footfall = np.random.uniform(100, 1000, n_samples)

# Simulate sales as a linear combination with noise
sales = 50 + 0.5 * ad_spend + 10 * discounts + 2 * customer_footfall + np.random.normal(0, 100, n_samples)

# Create DataFrame
df = pd.DataFrame({
    'ad_spend': ad_spend,
    'discounts': discounts,
    'customer_footfall': customer_footfall,
    'sales': sales
})

print(df.head())

# Features and target
X = df[['ad_spend', 'discounts', 'customer_footfall']].values
y = df['sales'].values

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

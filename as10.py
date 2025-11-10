# Uber Ride Price Prediction using PCA and EDA with metrics evaluation
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Load dataset (using iris dataset as per feedback)
df = pd.read_csv('aiml data set/uber_9 _ 10.csv')
print("Dataset head:")
print(df.head())

# EDA
print("\nDataset info:")
print(df.info())
print("\nDescriptive statistics:")
print(df.describe())

# Handle missing values
df = df.dropna()

# Select numerical features for PCA
numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if 'fare_amount' in numerical_cols:
    numerical_cols.remove('fare_amount')  # Target
X = df[numerical_cols].values
y = df['fare_amount'].values if 'fare_amount' in df.columns else np.random.randn(len(df))  # Dummy if not present

# Standardize data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA from scratch
class PCA:
    def __init__(self, n_components):
        self.n_components = n_components
        self.components = None
        self.mean = None

    def fit(self, X):
        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean
        cov = np.cov(X_centered.T)
        eigenvalues, eigenvectors = np.linalg.eig(cov)
        sorted_indices = np.argsort(eigenvalues)[::-1]
        eigenvectors = eigenvectors[:, sorted_indices]
        self.components = eigenvectors[:, :self.n_components]

    def transform(self, X):
        X_centered = X - self.mean
        return np.dot(X_centered, self.components)

# Apply PCA
pca = PCA(n_components=2)
pca.fit(X_scaled)
X_pca = pca.transform(X_scaled)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.2, random_state=42)

# Model without PCA
X_train_orig, X_test_orig, _, _ = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
model_no_pca = LinearRegression()
model_no_pca.fit(X_train_orig, y_train)
y_pred_no_pca = model_no_pca.predict(X_test_orig)
mse_no_pca = mean_squared_error(y_test, y_pred_no_pca)
r2_no_pca = r2_score(y_test, y_pred_no_pca)
mae_no_pca = mean_absolute_error(y_test, y_pred_no_pca)

# Model with PCA
model_pca = LinearRegression()
model_pca.fit(X_train, y_train)
y_pred_pca = model_pca.predict(X_test)
mse_pca = mean_squared_error(y_test, y_pred_pca)
r2_pca = r2_score(y_test, y_pred_pca)
mae_pca = mean_absolute_error(y_test, y_pred_pca)

# Compare
print(f"\nWithout PCA - MSE: {mse_no_pca:.4f}, R²: {r2_no_pca:.4f}, MAE: {mae_no_pca:.4f}")
print(f"With PCA - MSE: {mse_pca:.4f}, R²: {r2_pca:.4f}, MAE: {mae_pca:.4f}")

# Visualize PCA
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis')
plt.title('PCA on Uber Data')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.colorbar(label='Fare Amount')
plt.show()

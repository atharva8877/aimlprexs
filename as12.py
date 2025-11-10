# Build a Linear Regression model from scratch to predict students’ final exam scores based on their study hours. Implement all computations manually (without using built-in regression libraries) — including parameter estimation, prediction, and model evaluation using Mean Squared Error (MSE) and R² Score.
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv('aiml data set/student_exam_scores_12_13.csv')
print(df.head())

# Extract X and y
X = df['hours_studied'].values
y = df['exam_score'].values

# Step 1: Mean of X and y
mean_x = np.mean(X)
mean_y = np.mean(y)

# Step 2: Calculate slope (m) and intercept (c)
numerator = np.sum((X - mean_x) * (y - mean_y))
denominator = np.sum((X - mean_x)**2)
m = numerator / denominator
c = mean_y - m * mean_x

# Step 3: Predictions
y_pred = m * X + c

# Step 4: Mean Squared Error (MSE)
mse = np.mean((y - y_pred)**2)

# Step 5: R² Score
ss_total = np.sum((y - mean_y)**2)
ss_res = np.sum((y - y_pred)**2)
r2 = 1 - (ss_res / ss_total)

plt.scatter(X, y)
plt.plot(X, y_pred, color='red')
plt.title('Study Hours vs Exam Score with Regression Line')
plt.xlabel('Hours Studied')
plt.ylabel('Exam Score')
plt.show()

print("Slope (m):", m)
print("Intercept (c):", c)
print("MSE:", mse)
print("R² Score:", r2)


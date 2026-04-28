import numpy as np
import matplotlib.pyplot as plt

# Step 2: Define Dataset
X = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 6, 8, 10])  # y = 2x

# Step 3: Initialize Parameters
m = 0  # Initial slope
b = 0  # Initial intercept
learning_rate = 0.01  # Step size
epochs = 1000  # Number of iterations
n = len(X)  # Number of data points

# Step 4: Implement Gradient Descent
for _ in range(epochs):
    y_pred = m * X + b  # Predict values
    error = y_pred - y  # Compute error

    # Compute gradients
    dm = (2/n) * np.sum(X * error)  # Partial derivative w.r.t m
    db = (2/n) * np.sum(error)      # Partial derivative w.r.t b

    # Update parameters
    m -= learning_rate * dm
    b -= learning_rate * db

# Step 5: Print optimized values
print(f"Optimized Slope (m): {m:.4f}")
print(f"Optimized Intercept (b): {b:.4f}")

# Step 6: Plot the Best-Fit Line
plt.scatter(X, y, color='red', label='Actual Data')
plt.plot(X, m*X + b, color='blue', label='Best-Fit Line')
plt.xlabel('X')
plt.ylabel('y')
plt.legend()
plt.show()
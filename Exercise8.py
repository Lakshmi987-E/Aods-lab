import numpy as np

# Sigmoid function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Derivative of sigmoid
def sigmoid_derivative(x):
    return x * (1 - x)

# Input (XOR problem)
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])

# Output
y = np.array([[0], [1], [1], [0]])

# Set random seed
np.random.seed(42)

# Initialize weights
input_layer_neurons = 2
hidden_layer_neurons = 2
output_neurons = 1

# Weights and biases
W1 = np.random.rand(input_layer_neurons, hidden_layer_neurons)
b1 = np.random.rand(1, hidden_layer_neurons)

W2 = np.random.rand(hidden_layer_neurons, output_neurons)
b2 = np.random.rand(1, output_neurons)

# Learning rate
lr = 0.1

# Training
for epoch in range(10000):

    # Forward pass
    hidden_input = np.dot(X, W1) + b1
    hidden_output = sigmoid(hidden_input)

    final_input = np.dot(hidden_output, W2) + b2
    predictions = sigmoid(final_input)

    # Error
    error = y - predictions

    # Backpropagation
    d_output = error * sigmoid_derivative(predictions)

    hidden_error = d_output.dot(W2.T)
    d_hidden = hidden_error * sigmoid_derivative(hidden_output)

    # Update weights
    W2 += hidden_output.T.dot(d_output) * lr
    b2 += np.sum(d_output, axis=0, keepdims=True) * lr

    W1 += X.T.dot(d_hidden) * lr
    b1 += np.sum(d_hidden, axis=0, keepdims=True) * lr

    # Print loss
    if epoch % 1000 == 0:
        loss = np.mean(np.square(error))
        print(f"Epoch {epoch}, Loss: {loss:.4f}")

# Final output
print("\nFinal Predictions:")
print(np.round(predictions, 3))
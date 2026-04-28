# Install (run in terminal)
# pip install torch

import torch
import torch.nn as nn
import torch.optim as optim

# Set random seed for reproducibility
torch.manual_seed(42)

# Dummy dataset
X = torch.rand(100, 10)              # 100 samples, 10 features
y = torch.randint(0, 2, (100,))      # Binary labels (0 or 1)

# Define MLP Model
class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(10, 32),   # Input → Hidden
            nn.ReLU(),
            nn.Linear(32, 2)     # Hidden → Output (2 classes)
        )

    def forward(self, x):
        return self.network(x)

# Initialize model, loss, optimizer
model = MLP()
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# Training loop
epochs = 10
for epoch in range(epochs):
    outputs = model(X)
    loss = criterion(outputs, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

# Evaluate model
with torch.no_grad():
    outputs = model(X)
    _, predicted = torch.max(outputs, 1)
    accuracy = (predicted == y).float().mean()

print("\nTraining Accuracy: {:.2f}%".format(accuracy * 100))
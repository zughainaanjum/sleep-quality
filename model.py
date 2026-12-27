# PyTorch, its neural network layers and the Dataset class
import torch
from torch import nn
from torch.utils.data import Dataset


# wraps X and Y so DataLoader can batch them
class SleepDataset(Dataset):
    # Store the features (X) and sleep scores (Y)
    def __init__(self, X, Y):
        self.X = X
        self.Y = Y

    # Number of rows
    def __len__(self):
        return len(self.X)

    # Return one row: its features and its score
    def __getitem__(self, i):
        return self.X[i], self.Y[i]


# 2 hidden layers, 1 output (the score)
class Net(nn.Module):

    # n_features: number of inputs
    # hidden: neurons in the first layer
    # dropout: fraction of neurons switched off in training
    def __init__(self, n_features, hidden, dropout):
        super().__init__()
        # First hidden layer
        self.fc1 = nn.Linear(n_features, hidden)
        # Second hidden layer, half the size of the first
        self.fc2 = nn.Linear(hidden, hidden // 2)
        # Output layer: one number, the predicted score
        self.out = nn.Linear(hidden // 2, 1)
        # Dropout reduces overfitting
        self.drop = nn.Dropout(dropout)

    # How data flows through the network
    def forward(self, x):
        # Layer, then ReLU, then dropout
        x = self.drop(torch.relu(self.fc1(x)))
        x = self.drop(torch.relu(self.fc2(x)))
        # No ReLU here because this is regression
        return self.out(x)


# quick check of shapes, runs only with: python model.py
if __name__ == "__main__":
    # Imported here because only the shape check needs it
    from data import X, device

    # Example settings, only for this check
    net = Net(X.shape[1], hidden=16, dropout=0.1).to(device)
    # Take the first 8 rows as a sample batch
    x = X[:8].to(device)
    print("input ", x.shape)
    x = torch.relu(net.fc1(x))
    print("fc1   ", x.shape, " weights", net.fc1.weight.shape, " bias", net.fc1.bias.shape)
    x = torch.relu(net.fc2(x))
    print("fc2   ", x.shape)
    print("output", net.out(x).shape)
    # Total number of weights and biases
    print("parameters:", sum(p.numel() for p in net.parameters()))

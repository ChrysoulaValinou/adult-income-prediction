import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from preprocessing import load_and_split_data, handle_missing_values, handle_outliers, add_features, encode_features, scale_features

# 1. Ορισμός της Αρχιτεκτονικής (Task 3.2)
class IncomeNN(nn.Module):
    def __init__(self, input_dim):
        super(IncomeNN, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2), # Dropout για regularisation 
            nn.Linear(64, 32),
            nn.LeakyReLU(), # Πειραματισμός με εναλλακτικό activation [cite: 162]
            nn.Linear(32, 1),
            nn.Sigmoid() # Sigmoid για binary classification [cite: 163]
        )
        
    def forward(self, x):
        return self.network(x)

def train_neural():
    # Προετοιμασία δεδομένων (όπως και στο κλασικό μοντέλο)
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data()
    X_train, X_val, X_test = handle_missing_values(X_train, X_val, X_test)
    X_train, X_val, X_test = handle_outliers(X_train, X_val, X_test)
    X_train, X_val, X_test = add_features(X_train, X_val, X_test)
    X_train, X_val, X_test, y_train, y_val, y_test = encode_features(X_train, X_val, X_test, y_train, y_val, y_test)
    X_train, X_val, X_test = scale_features(X_train, X_val, X_test)

    # Μετατροπή σε PyTorch Tensors
    X_train_t = torch.FloatTensor(X_train.values)
    y_train_t = torch.FloatTensor(y_train).view(-1, 1)
    X_val_t = torch.FloatTensor(X_val.values)
    y_val_t = torch.FloatTensor(y_val).view(-1, 1)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=64, shuffle=True)

    model = IncomeNN(X_train.shape[1])
    criterion = nn.BCELoss() # Binary Cross Entropy για binary classification
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training Loop με Early Stopping [cite: 165, 166]
    epochs = 100
    patience = 10
    best_val_loss = float('inf')
    counter = 0
    train_losses, val_losses = [], []

    print("Training Neural Network...")
    for epoch in range(epochs):
        model.train()
        batch_losses = []
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())
        
        train_loss = np.mean(batch_losses)
        train_losses.append(train_loss)

        # Validation set evaluation
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_t)
            val_loss = criterion(val_outputs, y_val_t).item()
            val_losses.append(val_loss)

        if (epoch+1) % 5 == 0:
            print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        # Early Stopping logic 
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'models/neural_network.pt')
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # Plot Loss Curves (Task 3.2) [cite: 166]
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.savefig('loss_curves.png')
    print("Loss curves saved as 'loss_curves.png'")

if __name__ == "__main__":
    train_neural()
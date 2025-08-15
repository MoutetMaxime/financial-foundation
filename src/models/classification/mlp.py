import torch
import torch.nn as nn
from src.utils.log import get_logger

logger = get_logger()

class BinaryMLP(nn.Module):
    """MLP for Binary Classification"""
    def __init__(self, input_size, hidden_size, output_size, dropout=0.2, num_layers=2, lr=0.001, epochs=100):
        super(BinaryMLP, self).__init__()
        self.num_layers = num_layers
        self.epochs = epochs
        self.lr = lr

        self.input_layer = nn.Linear(input_size, hidden_size)
        self.hidden_layers = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(num_layers)])
        self.output_layer = nn.Linear(hidden_size, output_size)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = torch.relu(self.input_layer(x))
        for layer in self.hidden_layers:
            x = self.dropout(x)
            x = torch.relu(layer(x))
        x = self.output_layer(x)
        return x
    
    def fit(self, X_train, y_train):
        self.train()
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()

        X_train = torch.tensor(X_train.values, dtype=torch.float32)
        y_train = torch.tensor(y_train.values, dtype=torch.long)

        for epoch in range(self.epochs):
            optimizer.zero_grad()
            y_pred = self(X_train)
            loss = criterion(y_pred, y_train)
            loss.backward()
            optimizer.step()

            if epoch % 10 == 0: 
                logger.info(f"Epoch {epoch+1}/{self.epochs} | Loss: {loss.item()}")

        return self
    
    def predict(self, X_test):
        self.eval()
        X_test = torch.tensor(X_test.values, dtype=torch.float32)
        y_pred = self(X_test).detach().numpy()
        return y_pred.argmax(axis=1)
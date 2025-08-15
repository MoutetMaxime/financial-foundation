import torch
import torch.nn as nn
from src.utils.log import get_logger

logger = get_logger()

class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers=2, dropout=0.2, lr=0.001, epochs=100):
        super(LSTM, self).__init__()
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.output_size = output_size

        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, dropout=dropout, batch_first=True)
        self.output_layer = nn.Linear(hidden_size, output_size)

        self.epochs = epochs
        self.lr = lr

    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_size)
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)  # (num_layers, batch_size, hidden_size)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)  # (num_layers, batch_size, hidden_size)
        out, _ = self.lstm(x, (h0, c0))  # (sequence_length, batch_size, hidden_size)
        out = self.output_layer(out[:, -1, :])  # (batch_size, output_size)
        return out
    
    def fit(self, X_train, y_train):
        self.train()
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()

        X_train = torch.tensor(X_train, dtype=torch.float32)
        y_train = torch.tensor(y_train, dtype=torch.long)

        for epoch in range(self.epochs):
            optimizer.zero_grad()
            y_pred = self(X_train)
            loss = criterion(y_pred, y_train)
            loss.backward()
            optimizer.step()

            if epoch % 10 == 0: 
                logger.info(f"Epoch {epoch+1}/{self.epochs} | Loss: {loss.item()}")
    
    def predict(self, X_test):
        self.eval()
        X_test = torch.tensor(X_test, dtype=torch.float32)
        y_pred = self(X_test).detach().numpy()
        return y_pred.argmax(axis=1)

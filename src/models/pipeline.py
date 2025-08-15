import torch
import torch.nn as nn

from src.models.classification.mini_transformer import TimeSeriesTransformer
from src.data.stock_price import StockPrice
from src.utils.log import get_logger

logger = get_logger()
criterion = nn.BCELoss()

def train_mini_transformer(X_seq, y_seq, epochs: int = 100):
    model = TimeSeriesTransformer(num_features=X_seq.shape[2])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_seq)

        loss = criterion(outputs.squeeze(), y_seq.float())
        loss.backward()
        optimizer.step()

        logger.info(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item()}")

    return model

def test_mini_transformer(model, X_seq, y_seq):
    model.eval()
    with torch.no_grad():
        outputs = model(X_seq)
        loss = criterion(outputs.squeeze(), y_seq.float())
        return loss

    

if __name__ == "__main__":
    data = StockPrice("NVDA", start_date="2020-01-01")
    data.add_classification_target()

    X_train, X_test, y_train, y_test = data.train_test_split(target_col="cls_target")
    X_train_scaled, X_test_scaled, _ = data.scale_features(X_train, X_test)
    X_train, y_train = data.to_sequences(X_train_scaled, y_train, sequence_length=20, stride=4)
    X_test, y_test = data.to_sequences(X_test_scaled, y_test, sequence_length=20)

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.int64)

    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.int64)

    logger.info(X_train.shape)

    model = train_mini_transformer(X_train, y_train, epochs=500)
    loss = test_mini_transformer(model, X_test, y_test)
    logger.info(f"Loss: {loss}")

    # Accuracy
    y_pred = model(X_test)
    y_pred = (y_pred > 0.5).float()
    accuracy = (y_pred == y_test).float().mean()
    logger.info(f"Accuracy: {accuracy}")




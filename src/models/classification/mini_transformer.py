import torch
import torch.nn as nn

from src.utils.log import get_logger

logger = get_logger()

class TimeSeriesTransformer(nn.Module):
    def __init__(
        self,
        num_features: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1
    ):
        super().__init__()

        self.feature_projection = nn.Linear(num_features, d_model)
        self.pos_embedding = nn.Parameter(torch.zeros(1, 500, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        x: shape (batch, seq_length, num_features)
        """
        seq_length = x.shape[1]
        x = self.feature_projection(x)  # (batch, seq_length, d_model)
        x = x + self.pos_embedding[:, :seq_length, :]
        x = self.transformer_encoder(x)  # (batch, seq_length, d_model)
        x = x.mean(dim=1)  # (batch, d_model)
        out = self.classifier(x)  # (batch, 1)
        return out

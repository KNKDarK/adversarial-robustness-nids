"""
Model Architectures for Baseline NIDS (Step 2):
- Random Forest (RF) via Scikit-Learn
- Deep Neural Network (DNN) via PyTorch
- 1D Convolutional Neural Network (CNN) via PyTorch
- Long Short-Term Memory Network (LSTM) via PyTorch

All PyTorch models provide clean forward passes and logits compatible with
IBM ART PyTorchClassifier for adversarial generation (Step 3).
"""

import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier


def get_random_forest(n_estimators: int = 100, max_depth: int = 20, random_state: int = 42):
    """Instantiate baseline Random Forest Classifier."""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1
    )


class DNNModel(nn.Module):
    """Multi-Layer Perceptron (DNN) for Tabular Network Traffic."""
    def __init__(self, input_dim: int, num_classes: int = 2, dropout_rate: float = 0.2):
        super(DNNModel, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            
            nn.Linear(32, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNN1DModel(nn.Module):
    """1D-CNN for Sequential/Feature Pattern Extraction in Network Packets."""
    def __init__(self, input_dim: int, num_classes: int = 2):
        super(CNN1DModel, self).__init__()
        # Input shape: (Batch, Channels=1, Length=input_dim)
        self.features = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(output_size=4)
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 4, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (Batch, 1, input_dim)
        feat = self.features(x)
        flat = feat.view(feat.size(0), -1)
        return self.classifier(flat)


class LSTMModel(nn.Module):
    """LSTM Network for Temporal/Sequential Traffic Sequence Analysis."""
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2, num_classes: int = 2):
        super(LSTMModel, self).__init__()
        # Input shape: (Batch, Seq_len=input_dim, Feature_dim=1)
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(-1)  # (Batch, input_dim, 1)
        lstm_out, _ = self.lstm(x)
        # Use output of the last sequence element
        last_out = lstm_out[:, -1, :]
        return self.fc(last_out)

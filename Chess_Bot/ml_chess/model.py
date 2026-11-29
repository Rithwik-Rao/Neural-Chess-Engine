import torch.nn as nn


INPUT_FEATURES = 838


class ChessNetwork(nn.Module):

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(INPUT_FEATURES, 256),
            nn.ReLU(),
            nn.Dropout(p=0.10),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(p=0.10),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.network(x)

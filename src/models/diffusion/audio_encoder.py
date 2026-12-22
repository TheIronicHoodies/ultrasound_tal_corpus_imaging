import torch
import torch.nn as nn

class AudioEncoder(nn.Module):
    def __init__(self, mel_bins=80, embed_dim=128):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv1d(mel_bins, 128, kernel_size=3, padding=1),
            nn.SiLU(),

            nn.Conv1d(128, embed_dim, kernel_size=3, padding=1),
            nn.SiLU()
        )

    def forward(self, mel):
        if mel.max() > self.num_classes:
            raise ValueError(f"Label index {mel.max()} exceeds num_classes {self.num_classes}")

        return self.mlp(self.embedding(mel)) # [batch, embed_dim]

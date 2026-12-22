import torch
import torch.nn as nn

class AudioEncoder(nn.Module):
    def __init__(self, num_classes=10, embed_dim=128, device='cpu'):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv1d(mel_bins, 128, kernel_size=3, padding=1),
            nn.SiLU(),

            nn.Conv1d(128, embed_dim, kernel_size=3, padding=1),
            nn.SiLU()
        )

    def forward(self, mel):
        if labels.max() > self.num_classes:
            raise ValueError(f"Label index {labels.max()} exceeds num_classes {self.num_classes}")

        return self.mlp(self.embedding(labels)) # [batch, embed_dim]

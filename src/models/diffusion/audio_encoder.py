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
        return self.encoder(mel).transpose(1, 2)

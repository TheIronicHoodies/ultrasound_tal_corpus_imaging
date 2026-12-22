import torch
from torch.utils.data import Dataset


class UltrasoundDataset(Dataset):

    def __init__(self, mel_data, ultrasound_data):
        self.mel_data = mel_data
        self.ultrasound_data = ultrasound_data

    def __len__(self):
        return len(self.mel_data)

    def __getitem__(self, index):

        mel = self.mel_data[index]
        ultrasound = self.ultrasound_data[index]

        return mel, ultrasound

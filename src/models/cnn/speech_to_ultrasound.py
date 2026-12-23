import torch
import torch.nn as nn

# turns a window of mel frames into the ultrasound frame at its centre
# adapted from Wav2Lip, without its face encoder (personal, research and non-commercial use only):
# https://github.com/Rudrabha/Wav2Lip/blob/master/models/wav2lip.py
# https://github.com/Rudrabha/Wav2Lip/blob/master/models/conv.py

# a convolution that can add its input to its output (residual)
class ConvBlock(nn.Module):
    def __init__(self, channels_in, channels_out, kernel_size=3, stride=1, padding=1, residual=False):
        super().__init__()
        self.conv = nn.Conv2d(channels_in, channels_out, kernel_size, stride, padding)
        self.norm = nn.BatchNorm2d(channels_out)
        self.residual = residual

    def forward(self, x):
        out = self.norm(self.conv(x))
        if self.residual:
            out = out + x
        return torch.relu(out)


# doubles the height and width
def upsample_block(channels_in, channels_out):
    return nn.Sequential(
        nn.ConvTranspose2d(channels_in, channels_out, kernel_size=3, stride=2, padding=1, output_padding=1),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(),
        ConvBlock(channels_out, channels_out, residual=True),
        ConvBlock(channels_out, channels_out, residual=True),
    )


class SpeechToUltrasound(nn.Module):
    # time_stride=1 fits 9 mel frames. use time_stride=2, as in Wav2Lip, for 17
    def __init__(self, time_stride=1):
        super().__init__()
        # the sizes are (mel bands, mel frames) for 9 mel frames
        self.speech_encoder = nn.Sequential(
            ConvBlock(1, 32),  # 80 x 9
            ConvBlock(32, 32, residual=True),
            ConvBlock(32, 32, residual=True),
            ConvBlock(32, 64, stride=(3, 1)),  # 27 x 9
            ConvBlock(64, 64, residual=True),
            ConvBlock(64, 64, residual=True),
            ConvBlock(64, 128, stride=3),  # 9 x 3
            ConvBlock(128, 128, residual=True),
            ConvBlock(128, 128, residual=True),
            ConvBlock(128, 256, stride=(3, time_stride)),  # 3 x 3
            ConvBlock(256, 256, residual=True),
            ConvBlock(256, 512, padding=0),  # 1 x 1
            ConvBlock(512, 512, kernel_size=1, padding=0),
        )
        # the sizes are (scan lines, pixels per scan line)
        # Wav2Lip starts from 3 x 3, for square images
        self.ultrasound_decoder = nn.Sequential(
            ConvBlock(512, 512, kernel_size=1, padding=0),  # 1 x 1
            nn.ConvTranspose2d(512, 512, kernel_size=(2, 4)),  # 2 x 4
            nn.BatchNorm2d(512),
            nn.ReLU(),
            ConvBlock(512, 512, residual=True),
            upsample_block(512, 512),  # 4 x 8
            upsample_block(512, 384),  # 8 x 16
            upsample_block(384, 256),  # 16 x 32
            upsample_block(256, 128),  # 32 x 64
            upsample_block(128, 64),  # 64 x 128
            ConvBlock(64, 32),
            nn.Conv2d(32, 1, kernel_size=1),
            nn.Sigmoid(),  # 0 to 1, like the ultrasound from MelUltrasoundDataset
        )

    def forward(self, mel):
        speech = self.speech_encoder(mel)
        if speech.shape[-2:] != (1, 1):
            raise ValueError(f"{mel.shape[-1]} mel frames do not fit this time_stride")
        return self.ultrasound_decoder(speech)

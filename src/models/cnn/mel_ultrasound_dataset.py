import bisect
from itertools import accumulate
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

# take the log floor from the training clips only,
# but use it for every split
def mel_floor(clips):
    return max(clip["mel"].max().item() for clip in clips) * 1e-4

# pairs each ultrasound frame with the mel frames around it, for the clips from create_dataset
# custom datasets: https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html
# a window of mel frames for each image, as in Wav2Lip:
# https://github.com/Rudrabha/Wav2Lip/blob/master/wav2lip_train.py
# the window runs from about 50 ms before the frame to 50 ms after it (4 frames of about 12.3 ms
# each way), since sound boundaries come up to about 50 ms from the tongue movement on average:
# Svensson Lundmark 2023, https://doi.org/10.1121/10.0017362
class MelUltrasoundDataset(Dataset):
    def __init__(self, clips, floor, before=4, after=4, size=(64, 128)):
        self.clips = clips
        self.floor = floor
        self.before = before  # mel frames before the ultrasound frame
        self.after = after    # mel frames after it
        self.size = size      # (scan lines, pixels per scan line)
        # index of the first item of each clip, then the total number of items
        # https://docs.python.org/3/library/itertools.html#itertools.accumulate
        self.starts = list(accumulate((len(clip["ult"]) for clip in clips), initial=0))

    def __len__(self):
        return self.starts[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        clip_index = bisect.bisect_right(self.starts, index) - 1
        clip = self.clips[clip_index]
        t = index - self.starts[clip_index]

        # mel frames t-before to t+after. frames past either end of the clip are silence
        mel_length = clip["mel"].shape[-1]
        start = t - self.before
        end = t + self.after + 1
        missing_at_start = max(-start, 0)
        missing_at_end = max(end - mel_length, 0)
        mel = clip["mel"][..., max(start, 0) : min(end, mel_length)]
        mel = F.pad(mel, (missing_at_start, missing_at_end), value=self.floor)
        mel = torch.log(torch.clamp(mel, min=self.floor))

        # ultrasound frame t, from 0 to 255 into 0 to 1, made smaller by averaging pixels
        ult = torch.from_numpy(np.array(clip["ult"][t], dtype=np.float32)) / 255
        ult = F.interpolate(ult[None, None], size=self.size, mode="area")[0]

        return mel, ult

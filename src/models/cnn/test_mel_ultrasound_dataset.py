'''
Quick checks for the dataset that pairs mel frames with ultrasound frames. No dataset needed.
Run with: python src/models/cnn/test_mel_ultrasound_dataset.py

Based on https://docs.python.org/3/library/unittest.html
'''
import math
import unittest
import numpy as np
import torch

from mel_ultrasound_dataset import MelUltrasoundDataset, mel_floor

# a clip like the ones from create_dataset, where frame t holds the value t + 1:
# mel (1, 80, frames) and ultrasound (frames, 64, 842)
def make_clip(n_frames):
    values = torch.arange(1, n_frames + 1, dtype=torch.float32)
    mel = values.repeat(1, 80, 1)
    ult = np.broadcast_to(np.arange(1, n_frames + 1, dtype=np.uint8)[:, None, None], (n_frames, 64, 842))
    return {"mel": mel, "ult": ult}


class TestMelUltrasoundDataset(unittest.TestCase):
    def setUp(self):
        self.floor = 0.5
        self.clips = [make_clip(30), make_clip(20)]
        self.dataset = MelUltrasoundDataset(self.clips, self.floor)

    def test_one_item_per_ultrasound_frame(self):
        self.assertEqual(len(self.dataset), 50)

    def test_shapes(self):
        mel, ult = self.dataset[0]
        self.assertEqual((mel.shape, ult.shape), ((1, 80, 9), (1, 64, 128)))

    # 4 mel frames before the ultrasound frame and 4 after it
    def test_mel_window_is_placed_around_the_ultrasound_frame(self):
        mel, ult = self.dataset[10]
        expected = torch.log(torch.arange(7, 16, dtype=torch.float32))  # frames 6 to 14
        torch.testing.assert_close(mel[0, 0], expected)
        torch.testing.assert_close(ult, torch.full((1, 64, 128), 11 / 255))

    def test_missing_mel_frames_at_the_start_are_silence(self):
        mel, _ = self.dataset[0]
        torch.testing.assert_close(mel[0, 0, :4], torch.full((4,), math.log(self.floor)))
        torch.testing.assert_close(mel[0, 0, 4], torch.tensor(0.0))

    def test_missing_mel_frames_at_the_end_are_silence(self):
        mel, _ = self.dataset[29]  # last frame of the first clip
        torch.testing.assert_close(mel[0, 0, 4], torch.tensor(math.log(30)))
        torch.testing.assert_close(mel[0, 0, 5:], torch.full((4,), math.log(self.floor)))

    def test_items_continue_into_the_next_clip(self):
        mel, ult = self.dataset[30]
        torch.testing.assert_close(mel[0, 0, 4], torch.tensor(0.0))
        torch.testing.assert_close(ult, torch.full((1, 64, 128), 1 / 255))

    def test_index_outside_the_dataset_is_rejected(self):
        for index in (50, -1):
            with self.assertRaises(IndexError):
                self.dataset[index]

    # 80 dB below the loudest value, see the README
    def test_floor_is_from_the_loudest_value(self):
        self.assertAlmostEqual(mel_floor(self.clips), 30 * 1e-4)


if __name__ == "__main__":
    unittest.main()

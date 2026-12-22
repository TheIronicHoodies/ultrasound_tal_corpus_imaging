'''
Quick checks for create_dataset, using small made-up recordings. No dataset needed.
Run with: python src/preprocessing/test_create_dataset.py

Based on https://docs.python.org/3/library/unittest.html
'''
import contextlib
import io
import os
import tempfile
import unittest
import numpy as np
from scipy.io import wavfile

from create_dataset import create_dataset, sample_rate

# one second of noise, with an ultrasound frame every 600 samples (80 fps)
# returns the ultrasound frames that were saved
def save_recording(folder, name, seed):
    rng = np.random.default_rng(seed)
    path = os.path.join(folder, name)

    wavfile.write(path + ".wav", sample_rate, rng.integers(-9000, 9000, sample_rate, dtype=np.int16))

    sync = np.zeros(sample_rate, dtype=np.int16)
    for start in range(0, sample_rate, 600):
        sync[start:start + 48] = 9000
    wavfile.write(path + ".sync", sample_rate, sync)

    with open(path + ".param", "w") as f:
        f.write("NumVectors=4\nPixPerVector=8\nFramesPerSec=80.0\nTimeInSecsOfFirstFrame=0.0\n")

    ult = rng.integers(0, 256, (80, 4, 8), dtype=np.uint8)
    ult.tofile(path + ".ult")
    return ult


class TestCreateDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Windows cannot delete the .ult files while they are still in use
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.addClassCleanup(folder.cleanup)
        cls.saved = [save_recording(folder.name, f"{i:03d}_aud", seed=i) for i in range(6)]
        with contextlib.redirect_stdout(io.StringIO()):
            cls.mels, cls.clips = create_dataset(os.path.join(folder.name, "*.wav"))

    def test_every_recording_has_a_mel_and_a_clip(self):
        self.assertEqual((len(self.mels), len(self.clips)), (6, 6))

    def test_every_clip_has_its_own_ultrasound(self):
        self.assertEqual(len(self.clips), len(self.saved))
        for clip, saved in zip(self.clips, self.saved):
            np.testing.assert_array_equal(clip["ult"], saved[:len(clip["ult"])])

    def test_mel_and_ultrasound_have_the_same_number_of_frames(self):
        self.assertEqual(len(self.clips), len(self.saved))
        for clip in self.clips:
            self.assertEqual(clip["mel"].shape[-1], len(clip["ult"]))

    # the full dataset does not fit in memory
    def test_ultrasound_stays_on_disk(self):
        for clip in self.clips:
            self.assertIsInstance(clip["ult"], np.memmap)


if __name__ == "__main__":
    unittest.main()

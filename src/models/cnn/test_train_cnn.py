'''
Quick checks for the CNN's training loop. No dataset needed.
Run with: pytest src/models/cnn/test_train_cnn.py

Based on https://docs.python.org/3/library/unittest.html
'''
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from mel_ultrasound_dataset import MelUltrasoundDataset
from speech_to_ultrasound import SpeechToUltrasound
from train_cnn import evaluate, mean_image, train, train_one_epoch

# a clip like the ones from create_dataset, with one ultrasound frame per given value (0 to 255)
def make_clip(values):
    ult = np.array(values, dtype=np.uint8)[:, None, None]
    return {"mel": torch.rand(1, 80, len(values)),
            "ult": np.broadcast_to(ult, (len(values), 64, 842))}

def make_dataset(values):
    return MelUltrasoundDataset([make_clip(values)], floor=1e-4)


class TestTrainCnn(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    # the last batch is smaller, but its frames count as much as the others
    def test_error_is_averaged_over_frames(self):
        loader = DataLoader(make_dataset([0, 0, 255]), batch_size=2)
        error = evaluate(lambda mel: torch.zeros(len(mel), 1, 64, 128), loader, "cpu")
        self.assertAlmostEqual(error, 1 / 3, places=5)

    def test_mean_image_is_the_average_of_the_frames(self):
        torch.testing.assert_close(mean_image(make_dataset([0, 51, 255]), step=1),
                                   torch.full((1, 64, 128), 0.4))

    def test_training_lowers_the_error(self):
        loader = DataLoader(make_dataset([255] * 4), batch_size=4)
        model = SpeechToUltrasound()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        errors = [train_one_epoch(model, loader, optimizer, "cpu") for _ in range(4)]
        self.assertLess(errors[-1], errors[0])

    # the validation frames are the opposite of the training frames,
    # so every epoch makes the model worse on them and the first one is the best
    def test_best_epoch_is_saved_instead_of_the_last(self):
        train_set, val_set = make_dataset([255] * 4), make_dataset([0] * 4)
        with tempfile.TemporaryDirectory() as folder:
            save_path = Path(folder) / "model.pt"
            errors = train(SpeechToUltrasound(), train_set, val_set, save_path,
                           epochs=4, batch_size=4, learning_rate=1e-3, device="cpu")
            saved = torch.load(save_path)

        best = min(errors)
        self.assertLess(best, errors[-1])
        self.assertEqual(saved["val_error"], best)
        self.assertEqual(saved["epoch"], errors.index(best) + 1)

        # the saved weights are the ones that gave that error
        model = SpeechToUltrasound()
        model.load_state_dict(saved["model"])
        model.eval()
        self.assertAlmostEqual(evaluate(model, DataLoader(val_set, batch_size=4), "cpu"), best, places=5)

    # needed to prepare the audio the same way when the model is used
    def test_window_and_floor_are_saved_with_the_model(self):
        dataset = make_dataset([0, 255])
        with tempfile.TemporaryDirectory() as folder:
            save_path = Path(folder) / "model.pt"
            train(SpeechToUltrasound(), dataset, dataset, save_path,
                  epochs=1, batch_size=2, learning_rate=1e-3, device="cpu")
            saved = torch.load(save_path)
        self.assertEqual((saved["before"], saved["after"], saved["floor"]), (4, 4, 1e-4))


if __name__ == "__main__":
    unittest.main()

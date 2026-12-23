'''
Quick checks for the model that turns mel frames into ultrasound frames. No dataset needed.
Run with: pytest src/models/cnn/test_speech_to_ultrasound.py

Based on https://docs.python.org/3/library/unittest.html
'''
import unittest
import torch

from speech_to_ultrasound import SpeechToUltrasound


class TestSpeechToUltrasound(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    # the shapes from MelUltrasoundDataset, with a batch of 2
    def test_9_mel_frames_become_one_ultrasound_frame(self):
        ult = SpeechToUltrasound()(torch.randn(2, 1, 80, 9))
        self.assertEqual(ult.shape, (2, 1, 64, 128))

    # before=8, after=8, to compare with before=4, after=4
    def test_17_mel_frames_need_a_time_stride_of_2(self):
        ult = SpeechToUltrasound(time_stride=2)(torch.randn(2, 1, 80, 17))
        self.assertEqual(ult.shape, (2, 1, 64, 128))

    # 17 frames would otherwise give a wider image, without any error
    def test_window_that_does_not_fit_the_time_stride_is_rejected(self):
        with self.assertRaises(ValueError):
            SpeechToUltrasound()(torch.randn(2, 1, 80, 17))

    # same range as the ultrasound from MelUltrasoundDataset
    def test_output_is_between_0_and_1(self):
        ult = SpeechToUltrasound()(100 * torch.randn(2, 1, 80, 9))
        self.assertGreaterEqual(ult.min().item(), 0)
        self.assertLessEqual(ult.max().item(), 1)

    def test_every_layer_is_trained(self):
        model = SpeechToUltrasound()
        model(torch.randn(2, 1, 80, 9)).mean().backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(parameter.grad.any(), name)


if __name__ == "__main__":
    unittest.main()

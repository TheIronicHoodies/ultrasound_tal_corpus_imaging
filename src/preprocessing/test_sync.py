'''
Quick checks for the sync and mel functions. No dataset needed.
Run with: python src/preprocessing/test_sync.py

Based on https://docs.python.org/3/library/unittest.html
'''
import unittest
import numpy as np
import torch

from create_dataset import RevisedMelSpec, mel_at_pulses, sample_rate
from load_recordings import extract_sync_pulses, trim_to_parallel_streams

# a .sync-like signal with a 1ms pulse at each time (in samples)
def make_sync_signal(starts, length=sample_rate):
    signal = np.zeros(length)
    for start in starts:
        signal[start:start + 48] = 1.0
    return signal


class TestSync(unittest.TestCase):
    def test_pulse_times_are_pulse_starts(self):
        starts = np.arange(1000, 40000, 589)
        pulses = extract_sync_pulses(make_sync_signal(starts), sample_rate)
        np.testing.assert_allclose(pulses, starts / sample_rate)

    def test_pulse_that_dips_is_counted_once(self):
        starts = np.arange(1000, 40000, 589)
        signal = make_sync_signal(starts)
        signal[starts + 20] = 0.0
        self.assertEqual(len(extract_sync_pulses(signal, sample_rate)), len(starts))

    # evenly spaced pulses should give exactly what torchaudio gives
    def test_mel_matches_torchaudio(self):
        wav = torch.randn(1, sample_rate, generator=torch.Generator().manual_seed(0))
        expected = RevisedMelSpec(wav)
        pulses = np.arange(expected.shape[-1]) * RevisedMelSpec.hop_length / sample_rate
        torch.testing.assert_close(mel_at_pulses(wav, pulses, sample_rate), expected)

    # a click placed on a late pulse should be loudest in that pulse's frame,
    # even if the pulses are not hop_length samples apart
    def test_mel_does_not_drift(self):
        pulses = np.arange(1500) * 580 / sample_rate
        wav = torch.zeros(1, 1500 * 580)
        wav[0, 1400 * 580] = 1.0
        mel = mel_at_pulses(wav, pulses, sample_rate)
        self.assertEqual(mel.sum(dim=1).argmax().item(), 1400)

    def test_trim_keeps_shared_part(self):
        params = {"FramesPerSec": 80.0, "TimeInSecsOfFirstFrame": 0.5}
        ult = np.zeros((80, 64, 842), dtype=np.uint8)
        wav = torch.arange(sample_rate * 3)[None]
        ult_out, wav_out = trim_to_parallel_streams(ult, wav, params, sample_rate)
        self.assertEqual((len(ult_out), wav_out.shape[-1]), (80, sample_rate))
        self.assertEqual(wav_out[0, 0].item(), sample_rate // 2)

    def test_start_outside_audio_is_rejected(self):
        ult = np.zeros((10, 64, 842), dtype=np.uint8)
        for start in (-0.1, 2.0):
            params = {"FramesPerSec": 80.0, "TimeInSecsOfFirstFrame": start}
            with self.assertRaises(ValueError):
                trim_to_parallel_streams(ult, torch.zeros(1, sample_rate), params, sample_rate)


if __name__ == "__main__":
    unittest.main()

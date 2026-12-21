import glob
import time
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import numpy as np
from scipy.io import wavfile
from scipy.ndimage import map_coordinates
from scipy.signal import find_peaks
import sounddevice as sd
import torch
import torchaudio
import torchaudio.functional as F
import torchaudio.transforms as T

# get ultrasound time
# note that this only aligns which part of the audio sample
# corresponds to the ultrasound recording,
# but it does not necessarily sync each individual frame
def trim_to_parallel_streams(ult, wav, params, wav_sr):
    ult_fps = params['FramesPerSec']

    wav_len = wav.shape[-1] / wav_sr
    ult_len = ult.shape[0] / ult_fps

    # get ultrasound start time relative to the audio
    start_time = params['TimeInSecsOfFirstFrame']

    # a negative start would wrap the slice below to the end of the audio,
    # and a start past the end of the audio leaves nothing to pair
    if not 0 <= start_time < wav_len:
        raise ValueError(f"TimeInSecsOfFirstFrame={start_time} is outside the audio (0 to {wav_len:.3f} s)")

    # determine if ultrasound video or the audio finishes first
    end_time = min(start_time + ult_len, wav_len)

    # AUDIO
    sample_start = int(start_time * wav_sr)
    sample_end = int(end_time * wav_sr)
    wav = wav[..., sample_start : sample_end]

    # ULTRASOUND
    frame_end = int((end_time - start_time) * ult_fps)
    ult = ult[:frame_end, :, :]

    # at this point, we have trimmed ultrasound to match audio
    # but they are not exactly synchronized yet.
    return ult, wav

# this function will then sync frame by frame
def extract_sync_pulses(sync_signal, sync_sr, threshold=None):
    signal = sync_signal.astype(np.float64)

    # handle stereo recordings
    if signal.ndim > 1:
        signal = signal.mean(axis=1)

    # normalize the amplitude
    signal /= np.max(np.abs(signal))

    # determine threshold
    if threshold is None:
        threshold = 0.2

    # a pulse starts where the signal rises above the threshold.
    # a pulse can dip below it and look like two, so anything
    # less than 4ms after the last active sample is the same pulse
    # (pulses are about 12ms apart)
    active = np.where(np.abs(signal) > threshold)[0]
    is_start = np.diff(active, prepend=-np.inf) > 0.004 * sync_sr

    # calc pulse starts (in secs), which is what TimeInSecsOfFirstFrame refers to
    pulse_times = active[is_start] / sync_sr

    return pulse_times


# obviously, this loads params
def load_params(param_file):
    params = {}

    with open(param_file, "r") as f:
        for line in f:
            if "=" in line:
                key, value = line.strip().split("=", 1)

                try:
                    params[key] = float(value)
                    if params[key].is_integer():
                        params[key] = int(params[key])
                except ValueError:
                    params[key] = value

    return params

# obviously, this loads ultrasound data
def load_ultrasound(ult_file, params):
    num_vectors = int(params["NumVectors"])
    pix_per_vector = int(params["PixPerVector"])

    ult = np.fromfile(ult_file, dtype=np.uint8)

    frame_size = num_vectors * pix_per_vector

    if ult.size % frame_size != 0:
        raise ValueError("Unexpected ultrasound file size.")

    ult = ult.reshape(-1, num_vectors, pix_per_vector)

    return ult




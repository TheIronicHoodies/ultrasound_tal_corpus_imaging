
import glob
import math
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import find_peaks
import torch
import torchaudio
import torchaudio.transforms as T

'''
PART 1: SPECTROGRAM CONVERSION

This section handles the configurations necessary to convert
.wav audio into Mel spectrograms.
'''
# config for plotting
def plot_spectrogram(specgram,
                     title=None,
                     ylabel="freq_bin",
                     ax=None,
                     # the three values below are to be inputted
                     floor=0.01,
                     vmin=None,
                     vmax=None,
):
    if ax is None:
        _, ax = plt.subplots(1,1)
    if title is not None:
        ax.set_title(title)
    ax.set_ylabel(ylabel)

    logmel = torch.log(torch.clamp(specgram, min=floor))
    ax.imshow(logmel[0],
                origin="lower",
                aspect="auto",
                vmin=vmin,
                vmax=vmax)


# Config for audio to MelSpectrogram
sample_rate = 48000

# Based on research (refer to README)
RevisedMelSpec = T.MelSpectrogram(
    sample_rate=sample_rate,
    hop_length=589,
    win_length=1200,
    n_fft=2048,
    n_mels=80,
    f_min=80.0,
    f_max=7600.0,
    power=1.0,
)

'''
PART 2: SYNCHRONIZATION

Next, we must sync the spectrogram & audio with the ultrasound.
Note that the ultrasound has an approximately 900ms delay.

This uses a timestamp in the .param metadata file to align the
two signals together.
'''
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

    # identify rising and falling "edges"
    active = np.abs(signal) > threshold
    edges = np.diff(np.pad(active.astype(int), (1, 1)))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]

    # calc pulse centers (in secs)
    pulse_samples = (starts+ends) // 2
    pulse_times = pulse_samples / sync_sr

    return pulse_times


'''
PART 3: PARSING

This section contains helper functions for parsing both the
ultrasound and param files.
'''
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

'''
PART 4: PLOTTING

This section puts everything together to plot the spectrogram
data alongside the ultrasound data to provide a visualization.
'''

# Iterate through all .wav files and
# plot them as MelSpectrograms
filepath = "TaL1/samples/*/*/*.wav"

wave_files = sorted(glob.glob(filepath))
if not wave_files:
    raise FileNotFoundError("No .wav files found.")


# since the floor and color range depend on all mel spectrograms,
# each of them should be computed first. each mel is kept in memory.
mels = []
for wave_file in wave_files:
    print(f"Processing {wave_file}")

    # AUDIO
    wave_form, wav_sr = torchaudio.load(wave_file)
    if wav_sr != sample_rate:
        raise ValueError(f"{wave_file} is {wav_sr} Hz; RevisedMelSpec expects {sample_rate} Hz")

    # SYNC
    sync_file = wave_file.replace(".wav", ".sync")
    sync_sr, sync_signal = wavfile.read(sync_file)

    # PARAM
    param_file = wave_file.replace(".wav", ".param")
    params = load_params(param_file)

    # ULTRASOUND
    ult_file = wave_file.replace(".wav", ".ult")
    ult = load_ultrasound(ult_file, params)

    # trim
    ult, wave_form = trim_to_parallel_streams(ult, wave_form, params, wav_sr)

    # extract pulses
    pulse_times = extract_sync_pulses(sync_signal, sync_sr)

    start_time = params['TimeInSecsOfFirstFrame']
    ult_pulses = pulse_times[pulse_times >= start_time - 0.01]

    # center=True gives one extra mel frame (e.g. 212 vs 211),
    # so cut both to the shorter one so that mel frame t pairs with ultrasound frame t
    mel = RevisedMelSpec(wave_form)
    n_frames = min(mel.shape[-1], ult.shape[0])
    mel = mel[..., :n_frames]
    ult = ult[:n_frames]

    mels.append(mel)

# compute global_max and recompute mels if that becomes too much
# (use global_max * 1e-8 instead if power=2.0)
global_max = max(mel.max() for mel in mels)
floor = global_max * 1e-4

# one colour range for every plot, from the log-compressed spectrograms
logmels = [torch.log(torch.clamp(mel, min=floor)) for mel in mels]
vmin = min(logmel.min() for logmel in logmels).item()
vmax = max(logmel.max() for logmel in logmels).item()

# actually plot stuff
rows = 8
cols = 2
fig, axs = plt.subplots(rows, cols, layout="constrained")

for idx, (wave_file, mel) in enumerate(zip(wave_files, mels)):
    plot_spectrogram(mel,
                     title=wave_file,
                     ax=axs[math.floor(idx/cols), idx % cols],
                     floor=floor,
                     vmin=vmin,
                     vmax=vmax)

fig.set_size_inches(15, rows*4)
plt.show()

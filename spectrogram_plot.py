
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

    # a pulse starts where the signal rises above the threshold.
    # a pulse can dip below it and look like two, so anything
    # less than 4ms after the last active sample is the same pulse
    # (pulses are about 12ms apart)
    active = np.where(np.abs(signal) > threshold)[0]
    is_start = np.diff(active, prepend=-np.inf) > 0.004 * sync_sr

    # calc pulse starts (in secs), which is what TimeInSecsOfFirstFrame refers to
    pulse_times = active[is_start] / sync_sr

    return pulse_times

# compute one mel frame per ultrasound frame.
# a fixed hop_length slowly drifts away from the ultrasound,
# so each window is centered on that frame's sync pulse instead.
# one pulse per ultrasound frame: https://ultrasuite.github.io/data/tal_corpus_sync/
# same steps as torchaudio's MelSpectrogram, except for where the windows are placed:
# https://docs.pytorch.org/audio/stable/_modules/torchaudio/transforms/_transforms.html#MelSpectrogram
def mel_at_pulses(wav, pulse_times, wav_sr):
    stft = RevisedMelSpec.spectrogram

    centers = torch.from_numpy(np.rint(pulse_times * wav_sr)).long().clamp(min=0)
    centers = centers[centers < wav.shape[-1]]

    # cut out one window per pulse: (channels, pulses, n_fft)
    padded = torch.nn.functional.pad(wav, (stft.n_fft // 2, stft.n_fft // 2), mode="reflect")
    windows = padded[:, centers[:, None] + torch.arange(stft.n_fft)]

    # center=False, since the windows are already centered
    spec = F.spectrogram(windows, pad=0, window=stft.window, n_fft=stft.n_fft,
                         hop_length=stft.hop_length, win_length=stft.win_length,
                         power=stft.power, normalized=stft.normalized, center=False)

    return RevisedMelSpec.mel_scale(spec[..., 0].transpose(1, 2))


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

# display the ultrasound video in a fan shape, just like in TaL1
# based on https://github.com/UltraSuite/ultrasuite-tools/blob/master/ustools/transform_ultrasound.py
def fan_coordinates(params, step=5):
    num_vectors = int(params["NumVectors"])
    zero_offset = params["ZeroOffset"]  # probe surface to the fan's center, in pixels
    angle = params["Angle"]             # between two scan lines, in radians

    middle = (num_vectors - 1) / 2
    radius = zero_offset + params["PixPerVector"]
    half_width = radius * np.sin(middle * angle)

    x, y = np.meshgrid(np.arange(-half_width, half_width, step),
                       np.arange(zero_offset * np.cos(middle * angle), radius, step))

    return np.arctan2(x, y) / angle + middle, np.hypot(x, y) - zero_offset

# pixels outside the fan are black
def to_fan(frame, coordinates):
    return map_coordinates(frame, coordinates, order=1, cval=0)

'''
PART 4: PLOTTING

This section puts everything together to plot the spectrogram
data alongside the ultrasound data to provide a visualization.
'''

# Iterate through all .wav files and
# plot them as MelSpectrograms
filepath = "data/*/*.wav"

wave_files = sorted(glob.glob(filepath))
if not wave_files:
    raise FileNotFoundError("No .wav files found.")


# since the floor and color range depend on all mel spectrograms,
# each of them should be computed first. each mel is kept in memory.
mels = []

# only the first few clips are shown, as a proof of concept
sample_clips = 4 # to display all, change this to len(wave_files)
clips = []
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
    # the trimmed audio starts at start_time, so count from there
    ult_pulses = pulse_times[pulse_times >= start_time - 0.001] - start_time

    # one mel frame per pulse, then cut both to the shorter one
    # so that mel frame t pairs with ultrasound frame t
    mel = mel_at_pulses(wave_form, ult_pulses, wav_sr)
    n_frames = min(mel.shape[-1], ult.shape[0])
    mel = mel[..., :n_frames]
    ult = ult[:n_frames]

    mels.append(mel)
    if len(clips) < sample_clips:
        clips.append({"file": wave_file,
                      "mel": mel,
                      "audio": wave_form.T.numpy(),
                      "ult": ult,
                      "fan": fan_coordinates(params),
                      # measured from the pulses, since FramesPerSec is less accurate
                      "fps": (n_frames - 1) / (ult_pulses[n_frames - 1] - ult_pulses[0])})

# compute global_max and recompute mels if that becomes too much
# (use global_max * 1e-8 instead if power=2.0)
global_max = max(mel.max() for mel in mels)
floor = global_max * 1e-4

# one colour range for every plot, from the log-compressed spectrograms
logmels = [torch.log(torch.clamp(mel, min=floor)) for mel in mels]
vmin = min(logmel.min() for logmel in logmels).item()
vmax = max(logmel.max() for logmel in logmels).item()

# actually plot stuff
# crop the audio at TimeInSecsOfFirstFrame, and draw each ultrasound frame
# based on https://github.com/UltraSuite/ultrasuite-tools/blob/master/ustools/animate_utterance.py
# Play buttons: https://matplotlib.org/stable/gallery/widgets/buttons.html
# frame updates: https://matplotlib.org/stable/gallery/event_handling/timers.html
# fast redrawing: https://matplotlib.org/stable/users/explain/animations/blitting.html
# audio: https://python-sounddevice.readthedocs.io/en/0.5.6/usage.html
fig, axs = plt.subplots(len(clips), 3,
                        layout="constrained",
                        squeeze=False,
                        gridspec_kw={"width_ratios": [4, 1.5, 0.5]})

buttons = []
for clip, (mel_ax, ult_ax, button_ax) in zip(clips, axs):
    plot_spectrogram(clip["mel"],
                     title=clip["file"],
                     ax=mel_ax,
                     floor=floor,
                     vmin=vmin,
                     vmax=vmax)
    # after trimming, mel frame t pairs with ultrasound frame t,
    # so the playhead is drawn in mel frames
    clip["playhead"] = mel_ax.axvline(0, color="white", animated=True)

    # probe at the bottom, like the videos in TaL1/samples/videos
    clip["img"] = ult_ax.imshow(to_fan(clip["ult"][0], clip["fan"]),
                                origin="lower",
                                aspect="equal",
                                interpolation="bilinear",
                                cmap="gray",
                                vmin=0,
                                vmax=255,
                                animated=True)
    ult_ax.set_title("ultrasound")
    ult_ax.axis("off")

    button = Button(button_ax, "Play")
    button.on_clicked(lambda event, clip=clip: play(clip))
    buttons.append(button)  # widgets stop responding if they are garbage collected

fig.set_size_inches(15, len(clips)*3)


# one clip is played at a time, and the video follows the time since its audio started
playing = {"clip": None, "start": 0.0}
timer = fig.canvas.new_timer(interval=1)

# redraw only the moving image instead of the entire plot.
def draw_moving_parts(clip):
    for part in (clip["playhead"], clip["img"]):
        fig.canvas.restore_region(clip["background"][part])
        part.axes.draw_artist(part)

# runs whenever the whole window is redrawn (e.g., when it is resized)
def save_backgrounds(event):
    for clip in clips:
        clip["background"] = {part: fig.canvas.copy_from_bbox(part.axes.bbox)
                              for part in (clip["playhead"], clip["img"])}
        draw_moving_parts(clip)

fig.canvas.mpl_connect("draw_event", save_backgrounds)

def show_frame(clip, frame):
    clip["img"].set_data(to_fan(clip["ult"][frame], clip["fan"]))
    clip["playhead"].set_xdata([frame, frame])
    draw_moving_parts(clip)
    fig.canvas.blit(clip["playhead"].axes.bbox)
    fig.canvas.blit(clip["img"].axes.bbox)

def play(clip):
    if playing["clip"] is not None:
        show_frame(playing["clip"], 0)
    sd.play(clip["audio"], sample_rate)  # also stops any clip already playing
    playing["clip"] = clip
    # the sound is only heard after the output delay (about 0.2s on Windows)
    playing["start"] = time.perf_counter() + sd.get_stream().latency
    timer.start()

def update():
    clip = playing["clip"]
    frame = max(0, int((time.perf_counter() - playing["start"]) * clip["fps"]))
    if frame >= len(clip["ult"]):
        timer.stop()
        return
    show_frame(clip, frame)

timer.add_callback(update)

plt.show()
sd.stop()

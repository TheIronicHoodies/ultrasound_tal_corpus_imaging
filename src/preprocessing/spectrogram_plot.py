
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

from create_dataset import create_dataset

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

def plot_recordings(mels, clips, sample_rate=48000):
    # compute global_max and recompute mels if that becomes too much
    # (use global_max * 1e-8 instead if power=2.0)
    global_max = max(mel.max() for mel in mels)
    floor = global_max * 1e-4

    # one colour range for every plot, from the log-compressed spectrograms
    logmels = [torch.log(torch.clamp(mel, min=floor)) for mel in mels]
    vmin = min(logmel.min() for logmel in logmels).item()
    vmax = max(logmel.max() for logmel in logmels).item()
    
    # only clips with audio can be played
    clips = [clip for clip in clips if "audio" in clip]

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
        clip["fan"] = fan_coordinates(clip["params"])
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

# only runs when this file is run directly, not when it is imported
if __name__ == "__main__":
    mels, clips = create_dataset("data/*/*.wav")
    plot_recordings(mels, clips)

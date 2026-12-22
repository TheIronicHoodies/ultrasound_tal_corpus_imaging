
import glob
import numpy as np
from scipy.io import wavfile
import torch
import torchaudio
import torchaudio.functional as F
import torchaudio.transforms as T

from load_recordings import *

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

# go through every voiced recording that matches filepath (e.g., "data/*/*.wav")
# returns the mel of each one, and the first few clips for plotting
# finding the files: https://docs.python.org/3/library/glob.html
def create_dataset(filepath):
    # skip silent (sil, xsil), whispered (whi, xwhi) and swallow (swa) recordings
    # file tags: https://ultrasuite.github.io/data/tal_corpus/
    skip_tags = ("_sil.wav", "_xsil.wav", "_whi.wav", "_xwhi.wav", "_swa.wav")
    wave_files = sorted(f for f in glob.glob(filepath) if not f.endswith(skip_tags))
    if not wave_files:
        raise FileNotFoundError("No valid .wav files found.")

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
                          "params": params, # for fan_coordinates, when plotting
                          # measured from the pulses, since FramesPerSec is less accurate
                          "fps": (n_frames - 1) / (ult_pulses[n_frames - 1] - ult_pulses[0])})

    return mels, clips


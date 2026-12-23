# ultrasound_tal_corpus_imaging

## Objectives
This repository accomplishes two main objectives:
1. Convert audio waveforms from the TaL1 dataset to Mel Spectrograms, and synchronize them with the corresponding ultrasound using the sync file provided by TaL1.
2. Show the Mel Spectogram and ground-truth ultrasound video side by side, with audio

## Setup
### 1. Install the requirements
Run these from the repository folder (tested with Python 3.13 on Windows).

Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Download the data
Download the data by running the following command (partly from [here](https://ultrasuite.github.io/download/)). Run it from the repository folder.
`
rsync -avm --include="*/" --include="*.wav" --include="*.ult" --include="*.sync" --include="*.param" --include="*.txt" --exclude="*" ultrasuite-rsync.inf.ed.ac.uk::tal-corpus/TaL1/samples/core/ data
`
*Note: Windows does not come with `rsync`, so follow [these instructions](https://ultrasuite.github.io/download_win/) first if on Windows.*

This downloads only the `.wav`, `.ult`, `.sync`, `.param`, and `.txt` files from `TaL1/samples/core`. To get the full TaL1 dataset needed for training, change `TaL1/samples/core/` to `TaL1/core/` (*Note the `/` at the end*).

Folder structure after download:
```
($pwd)/
|---data/
    |---day1_no_vid_sync/   # Only in the full dataset
    |---day2/
    |---day3/
    |---day4/
    |---day5/
    |---day6/
```

Command to get a tree, for double-checking, and coz I like trees (from [StackOverflow](https://stackoverflow.com/a/64826275)):
```
find . | sed -e "s/[^-][^\/]*\//  |/g" -e "s/|\([^ ]\)/|-\1/"
```

### 3. Run the script
Run the following script from the repository root folder.
```
python src/preprocessing/spectrogram_plot.py
```

This opens a window with the first four recordings. Each one has its Mel Spectrogram, its ultrasound video, and a play button.

## Testing
The tests are run with [pytest](https://docs.pytest.org/en/stable/), which also runs tests written with Python's built-in [unittest](https://docs.pytest.org/en/stable/how-to/unittest.html). Run them from the repository folder after changing the code:
```
pytest
```

This runs every test file in the repository. It should end with `passed`. If a test fails, its name is shown after `FAILED`.

To run only some tests, add a folder or file (e.g., `pytest src/preprocessing` or `pytest src/preprocessing/test_sync.py`). What each test checks is explained in its file. Name new test files `test_*.py` so that the command above finds them, and give each one a name that no other test file uses ([test discovery](https://docs.pytest.org/en/stable/explanation/goodpractices.html#test-discovery)).

## Notes from Researching

- `sample_rate`: The audio from the dataset was sampled at a frequency of 48 kHz **[1]**.

- `hop_length`: **[1]** mentioned that the ultrasound videos are at ~80 fps, while **[2]** mentions 81.5 fps. however, each recording also has a corresponding `.param` file that indicates the actual fps. for simplicity, using `hop_length = sample_rate / frame_rate` **[3, 4]**, `hop_length=48000/81.5≈589`. A fixed hop slowly drifts from the ultrasound though: up to 47 ms by the end of the longest TaL1 clips, and the `.param` frame rate is only an average, so it is no better (measured on `TaL1/core`). Instead, each mel frame is centred on the pulse that marks its ultrasound frame in the `.sync` file ([TaL synchronisation notes](https://ultrasuite.github.io/data/tal_corpus_sync/)). These pulses are about 589 samples apart.

- `win_length`: Two papers **[5, 6]** on acoustic-to-articulatory inversion used a window size of 25 ms, giving `win_length=0.025*48000=1200`

- `n_fft`: Each frame is windowed to `win_length` samples and then zero-padded to `n_fft` **[7, 8]**, so `n_fft` must be at least `win_length` (librosa states the rule directly as `win_length <= n_fft` **[8]**). `n_fft` is usually set to a power of two for speed, but this is not required **[8]**. The next power of two above 1200 is `n_fft=2048`.

- `n_mels`: TaLNet **[2]** and an acoustic-to-articulatory inversion study on ultrasound **[9]** used `n_mels=80`. The torchaudio default is 128 **[10]**.

- `f_min`, `f_max`: TaLNet uses 80–7600 Hz on TaL data **[2]**. TaLNet transfers from text-to-speech, and this range follows Tacotron 2's 125–7600 Hz **[11]**. Before a vowel, /l/ and /ɹ/ are told apart mainly by the onset frequency of the third formant (F3), with onset F2 and the rate of the F1 transition as further cues **[12]**. F3 sits around 1300–1900 Hz for /ɹ/ **[13]** and around 2500 Hz for /l/ **[12]**. Duration, F1, F2 and F3 were also the measures used for native Japanese speakers' English /l/ and /ɹ/ **[14]**. The highest of these cues, F3 for /l/, is well within 7600 Hz. Adult men's voice pitch (F0) averages about 102 to 126 Hz across age groups **[15]**, so `f_min=80.0` keeps the voice and drops rumble and DC offset below it.

- `power`: `power=1.0` (magnitude), followed by a natural log with a floor. HTK bins FFT magnitudes by default **[16]**, Kaldi uses power by default **[17]**, and Tacotron 2 log-compresses magnitudes **[11]**. After the log, the two differ mainly by a factor of 2 (log x² = 2 log x), which feature standardisation largely removes, so `power=2.0` might be worth checking.

- Other parameters are kept at their torchaudio defaults **[10]**:
    - `center=True`: frame `t` is centred at `t × hop_length` **[10]**, so with a fixed hop, mel frame `t` roughly lines up with ultrasound frame `t` after trimming. Centring each window on its `.sync` pulse (see `hop_length`) keeps this idea, but without the drift. With `center=False`, every frame would sit half a window (12.5 ms) late. Experts could not detect audio-ultrasound offsets between -125 ms and +45 ms **[18]**, so this is minor, but `center=True` gives the cleaner alignment.

    - `pad=0`: extra padding on both sides **[10]** would shift every frame and break the alignment above.
    
    - `pad_mode="reflect"`: with `center=True`, the waveform is padded on both ends so that the first frame can be centred on the first sample **[10, 7]**; `pad_mode` only decides what fills that padding. Each 1200-sample window reaches 600 samples either side of its centre, and centres are 589 samples apart, so at the start only frame 0 uses the padding (frame 1 reaches 11 samples into it, at the tapered edge of its window, where the Hann window is near zero), and the same holds at the end. `pad_mode` therefore affects about one frame at each end of an utterance, so the default is kept.
    
    - `window_fn=torch.hann_window`, `wkwargs=None`: librosa calls the Hann window "adequate for most applications in audio signal processing" **[8]**, and Tacotron 2 uses it **[11]**. `wkwargs` only matters for windows with parameters.

    - `normalized=False`: a boolean **[10]**. When `True`, torchaudio divides the spectrogram by the window's L2 energy **[19]**. After the log, a constant becomes an offset, and since the floor here is relative to the loudest value, the result only shifts by that offset, which standardisation removes. This setting has no effect on what the model sees.

    - `norm=None`: `"slaney"` divides the triangular mel weights by the width of the mel band **[10]**, a fixed gain per band. After the log, that is a fixed offset per band, which per-band standardisation removes.
    
    - `mel_scale="htk"`: the torchaudio default **[10]**, also used in ultrasound-based articulatory-to-acoustic mapping **[20]**.

    - `onesided`: deprecated and unused **[10]**.

- Compression: the Revised Mel Spectrogram is log-compressed with a floor, `log(clamp(x, min=floor))`. Tacotron 2 clips mel magnitudes at 0.01 and then takes the natural log **[11]**, and TaLNet also log-compresses its mel features on TaL data **[2]**. torchaudio's `AmplitudeToDB` is the alternative, but its output depends on the maximum value in the input, so a clip split into snippets gives different values than the whole clip **[21]**. Check notes.

- Standardisation: after compression, each mel band should be scaled to zero mean and unit variance, as in an ultrasound-to-mel study that standardised each of its 80 mel-spectrogram bands **[22]**. An acoustic-to-articulatory study on ultrasound scaled its inputs and outputs to [0, 1] instead **[9]**. Per-band standardisation is also what the `power`, `normalized` and `norm` notes rely on.

**References**
1. [TaL: A Synchronised Multi-Speaker Corpus of Ultrasound Tongue Imaging, Audio, and Lip Videos](https://ultrasuite.github.io/papers/tal_corpus_SLT2021.pdf)
2. [TaLNet: Voice Reconstruction from Tongue and Lip Articulation with Transfer Learning from Text-to-Speech Synthesis](https://cdn.aaai.org/ojs/17693/17693-13-21187-1-2-20210518.pdf)
3. [Understanding the shape of spectrograms and n_mels](https://stackoverflow.com/questions/62584184/understanding-the-shape-of-spectrograms-and-n-mels)
4. [Mel Spectrograms in Audio Processing for Deep Learning | Portrait Animation Series #5](https://medium.com/ai-tinkerer/mel-spectrograms-in-audio-processing-for-deep-learning-portrait-animation-series-5-fbf1cd978753)
5. [Improved Acoustic-to-Articulatory Inversion Using Representations from Pretrained Self-Supervised Learning Models](https://arxiv.org/pdf/2210.16871)
6. [Complete Reconstruction of the Tongue Contour through Acoustic to Articulatory Inversion Using Real-Time MRI Data](https://arxiv.org/pdf/2411.02037)
7. [torch.stft - PyTorch documentation](https://docs.pytorch.org/docs/main/generated/torch.stft.html)
8. [librosa.stft - librosa 0.11.0 documentation](https://librosa.org/doc/0.11.0/generated/librosa.stft.html)
9. [Comparison of acoustic-to-articulatory and brain-to-articulatory mapping during speech production using ultrasound tongue imaging and EEG](https://www.isca-archive.org/smm_2023/csapo23_smm.pdf)
10. [MelSpectrogram - Torchaudio 2.11 documentation](https://docs.pytorch.org/audio/stable/generated/torchaudio.transforms.MelSpectrogram.html)
11. [Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions (Tacotron 2)](https://arxiv.org/abs/1712.05884)
12. [Production and Perception of English /l/ and /r/ by 4-, 5-, and 8-Year-Old Children (Idemaru and Holt, ICPhS 2011)](https://www.cmu.edu/dietrich/psychology/holtlab/PDF/lori.%20MY%20Papers/IdemaruHolt2011_icphs.pdf)
13. [Acoustic Modelling of American English /r/ (Espy-Wilson et al., Eurospeech 1997)](https://doi.org/10.21437/Eurospeech.1997-147)
14. [An acoustic analysis of American English liquids by adults and children: Native English speakers and native Japanese speakers of English (Aoyama et al., JASA 2019)](https://doi.org/10.1121/1.5130574)
15. [Effects of Aging on Vocal Fundamental Frequency and Vowel Formants in Men and Women (Eichhorn et al., Journal of Voice 2018)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5832520/)
16. [The HTK Book (v2.1), Section 5.4: Filterbank Analysis](https://www.ee.columbia.edu/~dpwe/LabROSA/doc/HTKBook21/node54.html)
17. [torchaudio.compliance.kaldi.fbank - Torchaudio documentation (matches Kaldi's compute-fbank-feats)](https://docs.pytorch.org/audio/stable/generated/torchaudio.compliance.kaldi.fbank.html)
18. [Automatic audiovisual synchronisation for ultrasound tongue imaging (Eshky et al., Speech Communication 2021)](https://arxiv.org/pdf/2105.15162)
19. [Source code for torchaudio.functional.functional (spectrogram)](https://pytorch.org/audio/main/_modules/torchaudio/functional/functional.html)
20. [Ultrasound-based Articulatory-to-Acoustic Mapping with WaveGlow Speech Synthesis (Csapó et al., Interspeech 2020)](https://arxiv.org/abs/2008.03152)
21. [AmplitudeToDB - Torchaudio documentation](https://docs.pytorch.org/audio/stable/generated/torchaudio.transforms.AmplitudeToDB.html)
22. [Improved Processing of Ultrasound Tongue Videos by Combining ConvLSTM and 3D Convolutional Networks (Shandiz and Tóth, 2022)](https://arxiv.org/abs/2206.12947)
23. [The Tongue and Lips (TaL) Corpus: file identifiers](https://ultrasuite.github.io/data/tal_corpus/)
24. [Acoustic characteristics of English fricatives (Jongman, Wayland and Wong, JASA 2000)](https://doi.org/10.1121/1.1288413)
25. [torchaudio.functional.amplitude_to_DB - Torchaudio documentation](https://docs.pytorch.org/audio/stable/generated/torchaudio.functional.amplitude_to_DB.html)

**Notes:**
- The silent (`sil`, `xsil`), whispered (`whi`, `xwhi`) and swallow (`swa`) recordings **[23]** have little or no voiced audio, so they are skipped.
- Sibilants such as /ʃ/ and /s/ have spectral peaks near 3.8 kHz and 6.8 kHz **[24]**, and part of the /s/ energy may lie above 7600 Hz. This matters for predicting tongue shapes for all sounds, not just for /l/ and /ɹ/. Consider testing for `f_max` above 7600 Hz.
- For compression, obtain the floor from the data. Compute the Revised Mel Spectrogram of every file, take the largest value across all of them (`global_max`), and set `floor = global_max * 1e-4`. One floor is used for all files because a reference taken from each clip's own maximum gives the same audio different values when it is split into snippets **[21]**. With `power=1.0` (magnitude), this is 80 dB below the loudest value (20 log10(1e-4) = -80 dB); with `power=2.0`, use `global_max * 1e-8` for the same 80 dB, since decibels use a multiplier of 20 for amplitude and 10 for power **[25]**. torchaudio suggests 80 dB as a reasonable cut-off **[21]**. The floor is then applied as `log(clamp(x, min=floor))`, the same clip-then-log step that Tacotron 2 uses with its fixed floor of 0.01 **[11]**. Use this one floor for every file, and pass it to `plot_spectrogram` with `vmin` and `vmax` taken from the log-compressed spectrograms of all files, so every plot shares one colour range.

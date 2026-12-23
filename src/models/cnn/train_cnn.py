'''
Trains the CNN on days 1 to 4, and checks it on day 5 after every epoch.
Run with: python src/models/cnn/train_cnn.py "data/*/*.wav" --checkpoint-folder <folder>

Based on https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html
'''
import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mel_ultrasound_dataset import MelUltrasoundDataset, mel_floor
from speech_to_ultrasound import SpeechToUltrasound
from split_dataset import split_by_day

sys.path.append(str(Path(__file__).parents[2] / "preprocessing"))
from create_dataset import create_dataset

# mel frames on each side of the ultrasound frame, and the time_stride that fits them
TIME_STRIDES = {4: 1, 8: 2}

# average difference per pixel, as in Wav2Lip:
# https://github.com/Rudrabha/Wav2Lip/blob/master/wav2lip_train.py
l1_loss = torch.nn.L1Loss()


# mixed precision makes training faster on the GPU
# https://docs.pytorch.org/docs/stable/amp.html
def mixed_precision(device):
    return torch.autocast(device, dtype=torch.bfloat16, enabled=(device == "cuda"))


# returns the average error over the training frames
def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_error = torch.zeros((), device=device)
    n_frames = 0
    start_time = time.time()

    for batch, (mel, ult) in enumerate(loader, start=1):
        mel, ult = mel.to(device), ult.to(device)

        with mixed_precision(device):
            prediction = model(mel)
        loss = l1_loss(prediction.float(), ult)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # kept on the GPU, since reading the value makes the CPU wait for it
        total_error += loss.detach() * len(mel)
        n_frames += len(mel)

        if batch % 1000 == 0:
            speed = n_frames / (time.time() - start_time)
            print(f"  batch {batch} of {len(loader)}: error {total_error.item() / n_frames:.4f}, "
                  f"{speed:.0f} frames per second", flush=True)

    return total_error.item() / n_frames


# returns the average error over the frames. predict is a function that turns mel into ultrasound
@torch.no_grad()
def evaluate(predict, loader, device):
    total_error = torch.zeros((), device=device)
    n_frames = 0

    for mel, ult in loader:
        mel, ult = mel.to(device), ult.to(device)
        with mixed_precision(device):
            prediction = predict(mel)
        total_error += l1_loss(prediction.float(), ult) * len(mel)
        n_frames += len(mel)

    return total_error.item() / n_frames


# the average of every 50th ultrasound frame.
# always guessing this image is the error that the model has to beat
def mean_image(dataset, step=50):
    indices = range(0, len(dataset), step)
    return sum(dataset[index][1] for index in indices) / len(indices)


# saves the model from the epoch with the lowest validation error
# returns the validation error of every epoch
def train(model, train_set, val_set, save_path, epochs, batch_size, learning_rate, device):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    # batch normalization cannot train on a single frame, so an incomplete last batch is dropped
    train_loader = DataLoader(train_set, batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size)

    val_errors = []
    for epoch in range(1, epochs + 1):
        start_time = time.time()
        train_error = train_one_epoch(model, train_loader, optimizer, device)
        model.eval()
        val_error = evaluate(model, val_loader, device)
        minutes = (time.time() - start_time) / 60
        print(f"epoch {epoch}: training error {train_error:.4f}, "
              f"validation error {val_error:.4f} ({minutes:.1f} min)", flush=True)

        if not val_errors or val_error < min(val_errors):
            torch.save({"model": model.state_dict(),
                        "epoch": epoch,
                        "val_error": val_error,
                        "before": train_set.before,
                        "after": train_set.after,
                        "floor": train_set.floor}, save_path)
        val_errors.append(val_error)

    return val_errors


def main():
    parser = argparse.ArgumentParser(description="Train the CNN on days 1 to 4.")
    parser.add_argument("wave_files", nargs="?", default="data/*/*.wav",
                        help="which recordings to load, in quotes (default: %(default)s)")
    parser.add_argument("--context", type=int, choices=TIME_STRIDES, default=4,
                        help="mel frames on each side of the ultrasound frame (default: %(default)s)")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--checkpoint-folder", type=Path, required=True,
                        help="where to save the best model, as cnn_context<context>.pt")
    args = parser.parse_args()

    save_path = args.checkpoint_folder / f"cnn_context{args.context}.pt"
    if save_path.exists():
        parser.error(f"{save_path} already exists. Move it, or choose another --checkpoint-folder")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on: {device}")
    torch.manual_seed(0)

    _, clips = create_dataset(args.wave_files)
    train_clips, val_clips, _ = split_by_day(clips)
    floor = mel_floor(train_clips)
    train_set = MelUltrasoundDataset(train_clips, floor, before=args.context, after=args.context)
    val_set = MelUltrasoundDataset(val_clips, floor, before=args.context, after=args.context)
    print(f"{len(train_set)} training frames, {len(val_set)} validation frames")

    guess = mean_image(train_set).to(device)
    guess_error = evaluate(lambda mel: guess.expand(len(mel), -1, -1, -1),
                           DataLoader(val_set, args.batch_size), device)
    print(f"validation error to beat (always guessing the average image): {guess_error:.4f}", flush=True)

    model = SpeechToUltrasound(time_stride=TIME_STRIDES[args.context])
    val_errors = train(model, train_set, val_set, save_path,
                       args.epochs, args.batch_size, args.learning_rate, device)
    best = min(val_errors)
    print(f"best: epoch {val_errors.index(best) + 1}, validation error {best:.4f}, saved to {save_path}")


if __name__ == "__main__":
    main()

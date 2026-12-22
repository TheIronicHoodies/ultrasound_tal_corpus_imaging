import os
import time
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


def load_checkpoint(
    model: nn.Module,
    ckpt_dir: str,
    timesteps: int = 1000,
    device: str = "cpu",
):
    print(f"Checkpoint dir: {ckpt_dir}")
    print(f"Timesteps: {timesteps} | Device: {device}")
    
    checkpoints = [
        f
        for f in os.listdir(ckpt_dir)
        if f.startswith("model_weight_") and f.endswith(".pth")
    ]
    print(f"Checkpoints found: {checkpoints}")

    if checkpoints:
        checkpoints = [
            f
            for f in checkpoints
            if f.startswith(f"model_weight_timesteps_{timesteps}_")
        ]

        epochs = [int(f.split("epoch_")[1].split(".pth")[0]) for f in checkpoints]
        latest_epoch = max(epochs)
        ckpt_path = os.path.join(
            ckpt_dir,
            f"model_weight_timesteps_{timesteps}_epoch_{latest_epoch}.pth",
        )
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        print("Model loaded!")
        return model.to(device)
    else:
        print("No checkpoints found! Loading Default.")
        return model.to(device)


def generate(
    model: nn.Module,
    save_path: str,
    device: str = "cuda",
    num_samples: int = 8,
    single_image: bool = False,
    mels: torch.Tensor | None = None,
    guidance_scale: float = 7.5,
):
    """
    Generate ultrasound samples conditioned by mel-spectrogram features.

    Args:
        mels: Mel-spectrogram tensor shaped ``[80, frames]`` or
            ``[batch, 80, frames]``.
    """
    if mels is None:
        raise ValueError("mels is required to condition ultrasound generation")

    model = model.to(device)
    model.eval()

    if not isinstance(mels, torch.Tensor):
        raise TypeError("mels must be a torch.Tensor")

    if mels.ndim == 2:
        mels = mels.unsqueeze(0)
    elif mels.ndim != 3:
        raise ValueError("mels must have shape [80, frames] or [batch, 80, frames]")

    batch_size = 1 if single_image else num_samples
    mels = mels.to(device)

    if mels.shape[0] == 1:
        mels = mels.repeat(batch_size, 1, 1)
    elif mels.shape[0] < batch_size:
        raise ValueError(
            f"Only {mels.shape[0]} conditioning tensors were provided "
            f"for {batch_size} requested samples"
        )
    else:
        mels = mels[:batch_size]

    st = time.time()
    with torch.inference_mode():
        samples = model.sample(
            mels=mels,
            shape=(batch_size, 1, 32, 32),
            device=device,
            guidance_scale=guidance_scale,
        )
    et = time.time()
    print(f"Time taken: {et - st:.2f} seconds")

    samples = samples.detach().cpu()
    if samples.ndim == 3:
        samples = samples.unsqueeze(1)
    if samples.ndim != 4:
        raise ValueError("model.sample() must return a [batch, channels, height, width] tensor")

    if os.path.isdir(save_path) or not os.path.splitext(save_path)[1]:
        os.makedirs(save_path, exist_ok=True)
        save_path = os.path.join(save_path, "samples.png")
    else:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

    columns = min(batch_size, 4)
    rows = (batch_size + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(3 * columns, 3 * rows))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for i, ax in enumerate(axes):
        ax.axis("off")
        if i < batch_size:
            image = samples[i].squeeze(0)
            ax.imshow(image.numpy(), cmap="gray")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Samples saved to: {save_path}")

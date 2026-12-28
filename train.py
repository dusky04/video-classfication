from pathlib import Path
from typing import Callable, Optional

import torch
from torch import nn
from torch.amp.grad_scaler import GradScaler
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from config import Config
from dataset import CricShot, cache_on_device

# how often (in batches) to read the metrics back from the GPU for the progress bar
LOG_EVERY = 10


def prepare_videos(
    videos: torch.Tensor,
    device: torch.device,
    transform: Optional[Callable[[torch.Tensor], torch.Tensor]],
) -> torch.Tensor:
    # move first and transform after: uint8 is 4x smaller to transfer than float32
    videos = videos.to(device, non_blocking=True)
    if transform is None:
        return videos
    # apply per clip, so that every clip gets its own random augmentation
    return torch.stack([transform(video) for video in videos])


def train_model(
    config: Config,
    model: nn.Module,
    train_dataloader: DataLoader,
    test_dataloader: DataLoader,
    device: torch.device,
    train_transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    test_transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
):
    Path(config.MODEL_FOLDER).mkdir(parents=True, exist_ok=True)

    # setup tensorboard
    writer: SummaryWriter = SummaryWriter(config.EXPERIMENT_NAME)

    model = model.to(device)

    use_amp = config.USE_AMP and device.type == "cuda"
    use_bf16 = use_amp and torch.cuda.is_bf16_supported(including_emulation=False)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    # input sizes are fixed, so let cuDNN pick the fastest convolution algorithms
    torch.backends.cudnn.benchmark = True

    loss_fn = nn.CrossEntropyLoss().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY
    )
    # only float16 needs loss scaling, bfloat16 has the same range as float32
    scaler = GradScaler(device.type, enabled=use_amp and not use_bf16)

    # TODO: Add lr scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=20)

    if config.CACHE_CLIPS:
        train_dataloader = cache_on_device(train_dataloader, device, shuffle=True)
        test_dataloader = cache_on_device(test_dataloader, device, shuffle=False)

    # training loop
    for epoch in range(config.NUM_EPOCHS):
        model.train()
        # kept on the device, as calling .item() on every batch stalls the GPU
        running_loss = torch.zeros((), device=device)
        correct = torch.zeros((), device=device)
        total = 0
        batch_iterator: tqdm[DataLoader[CricShot]] = tqdm(
            train_dataloader, desc=f"Processing Epoch: {epoch + 1:02d}"
        )
        for batch_idx, (videos, labels) in enumerate(batch_iterator):
            videos = prepare_videos(videos, device, train_transform)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()

            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(videos)
                loss = loss_fn(outputs, labels)

            scaler.scale(loss).backward()
            # gradients must be unscaled before clipping, otherwise the scaled
            # gradients get clipped and the updates become vanishingly small
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.detach() * videos.size(0)
            correct += (outputs.argmax(1) == labels).sum()
            total += labels.size(0)

            if batch_idx % LOG_EVERY == 0:
                batch_iterator.set_postfix(
                    {"loss": loss.item(), "acc": 100.0 * correct.item() / total}
                )

        epoch_loss = running_loss.item() / total if total > 0 else 0
        epoch_acc = 100.0 * correct.item() / total if total > 0 else 0
        writer.add_scalar("Loss/train", epoch_loss, epoch)
        writer.add_scalar("Accuracy/train", epoch_acc, epoch)

        # Validation
        model.eval()
        val_loss = torch.zeros((), device=device)
        val_correct = torch.zeros((), device=device)
        val_total = 0
        with torch.inference_mode():
            for videos, labels in test_dataloader:
                videos = prepare_videos(videos, device, test_transform)
                labels = labels.to(device, non_blocking=True)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    outputs = model(videos)
                    loss = loss_fn(outputs, labels)
                val_loss += loss * videos.size(0)
                val_correct += (outputs.argmax(1) == labels).sum()
                val_total += labels.size(0)
        val_epoch_loss = val_loss.item() / val_total if val_total > 0 else 0
        val_epoch_acc = 100.0 * val_correct.item() / val_total if val_total > 0 else 0
        writer.add_scalar("Loss/val", val_epoch_loss, epoch)
        writer.add_scalar("Accuracy/val", val_epoch_acc, epoch)
        scheduler.step()

        print(
            f"Epoch {epoch + 1}/{config.NUM_EPOCHS} | Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.2f}% | Val Loss: {val_epoch_loss:.4f} | Val Acc: {val_epoch_acc:.2f}%"
        )

        # Save model checkpoint
        torch.save(
            model.state_dict(),
            Path(config.MODEL_FOLDER)
            / f"{config.EXPERIMENT_NAME}_epoch{epoch + 1}.pth",
        )

    writer.close()
    print("Training complete.")

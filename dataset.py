from pathlib import Path
from typing import Iterator, Optional, Tuple, Union

import torch
from decord import VideoReader
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from config import Config
from utils import get_classes


class CricShot(Dataset):
    def __init__(
        self,
        dir: Path,
        transform: Optional[transforms.Compose],
        config: Config,
    ) -> None:
        self.dataset_dir = dir
        # paths of all the videos present in the dataset - label / video.avi
        self.video_paths = list(dir.glob("*/*.avi"))
        self.transform = transform
        self.class_names, self.class_to_idx = get_classes(dir)
        self.config = config

    def __len__(self) -> int:
        return len(self.video_paths)

    def load_video_frames(self, idx: int) -> torch.Tensor:
        # one thread per reader, the DataLoader workers already use all the cores
        vr = VideoReader(str(self.video_paths[idx]), num_threads=1)
        indices = torch.linspace(
            0, len(vr) - 1, self.config.NUM_FRAMES, dtype=torch.float32
        ).tolist()
        frames = torch.from_numpy(vr.get_batch(indices=indices).asnumpy()).permute(
            0, 3, 1, 2
        )
        if self.transform:
            return self.transform(frames)
        return frames

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        if self.config.NUM_FRAMES > 32:
            raise Exception("CANT HANDLE 32 FRAMES")

        video = self.load_video_frames(idx)
        label = self.video_paths[idx].parent.name
        label_idx = self.class_to_idx[label]
        return video, label_idx


def get_dataloaders(
    config: Config,
    train_transform: Optional[transforms.Compose] = None,
    test_transform: Optional[transforms.Compose] = None,
) -> Tuple[DataLoader[CricShot], DataLoader[CricShot]]:
    # Transforms given here run on the CPU, inside the workers. Leave them as None to
    # get raw uint8 clips, and pass the transforms to `train_model` to run them on the GPU.
    train_dir = Path(config.DATASET_NAME) / "train"
    test_dir = Path(config.DATASET_NAME) / "test"

    train_dataset = CricShot(dir=train_dir, transform=train_transform, config=config)
    test_dataset = CricShot(dir=test_dir, transform=test_transform, config=config)

    train_dataloader = DataLoader(
        train_dataset,
        shuffle=True,
        pin_memory=True,
        prefetch_factor=config.PREFETCH_FACTOR,
        persistent_workers=True,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
    )
    test_dataloader = DataLoader(
        test_dataset,
        shuffle=False,
        pin_memory=True,
        prefetch_factor=config.PREFETCH_FACTOR,
        persistent_workers=True,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
    )
    return train_dataloader, test_dataloader


class DeviceClips:
    """Batches of clips that already live on the GPU, used in place of a DataLoader."""

    def __init__(
        self, videos: torch.Tensor, labels: torch.Tensor, batch_size: int, shuffle: bool
    ) -> None:
        self.videos = videos
        self.labels = labels
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __len__(self) -> int:
        return -(-len(self.labels) // self.batch_size)

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        n, device = len(self.labels), self.labels.device
        if self.shuffle:
            order = torch.randperm(n, device=device)
        else:
            order = torch.arange(n, device=device)
        for idx in order.split(self.batch_size):
            yield self.videos[idx], self.labels[idx]


def cache_on_device(
    dataloader: DataLoader[CricShot], device: torch.device, shuffle: bool
) -> Union[DataLoader[CricShot], DeviceClips]:
    """Decodes the whole dataset onto the GPU, or returns the dataloader if it won't fit."""
    dataset = dataloader.dataset
    # clips transformed by the workers are randomly augmented, so they can't be reused
    if device.type != "cuda" or dataset.transform is not None or len(dataset) == 0:
        return dataloader

    shape = (len(dataset), *dataset[0][0].shape)
    num_bytes = torch.Size(shape).numel()  # uint8, so one byte per value
    # leave at least half of the free memory for training
    if num_bytes > torch.cuda.mem_get_info(device)[0] // 2:
        return dataloader

    videos = torch.empty(shape, dtype=torch.uint8, device=device)
    labels = torch.empty(len(dataset), dtype=torch.long, device=device)
    start = 0
    for batch, batch_labels in DataLoader(
        dataset,
        batch_size=dataloader.batch_size,
        num_workers=dataloader.num_workers,
        pin_memory=True,
    ):
        end = start + len(batch_labels)
        videos[start:end] = batch.to(device, non_blocking=True)
        labels[start:end] = batch_labels.to(device, non_blocking=True)
        start = end
    return DeviceClips(videos, labels, dataloader.batch_size, shuffle)

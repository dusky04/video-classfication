import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    NUM_FRAMES = 32
    EXPERIMENT_NAME = "CNN-LSTM-Model"
    DATASET_NAME = "CricShot10"
    DOWNLOAD_DIR = Path("zipped-data")
    MODEL_FOLDER = "weights"
    FRAME_SIZE = (224, 224)
    BATCH_SIZE = 10
    NUM_CLASSES = 10
    TRAIN_SIZE = 0.8
    # leave a couple of cores for the main process
    NUM_WORKERS = min(16, max(1, (os.cpu_count() or 1) - 2))
    LSTM_HIDDEN_DIM = 256
    LSTM_NUM_LAYERS = 1
    # TO_DIR = Path("dataset")
    LR = 1e-3
    NUM_EPOCHS = 20
    WEIGHT_DECAY = 5e-4
    PREFETCH_FACTOR = 4
    # decode every clip once and keep them all on the GPU, skipped if they don't fit
    # turn this off if the frames of a clip should change between epochs
    CACHE_CLIPS = True
    LSTM_DROPOUT = 0.5
    # mixed precision training, only takes effect on CUDA
    # uses bfloat16 where the GPU supports it, float16 otherwise
    # off by default: faster, but validation accuracy was slightly lower on average
    USE_AMP = False

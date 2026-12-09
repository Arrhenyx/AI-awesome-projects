
    
  
"""Convolutional autoencoder + latent-space KDE for image anomaly detection.

Train on normal images only. Thresholds are calibrated on a separate normal
validation set; the anomaly test set is reserved for final evaluation.

Example:
python anomaly_autoencoder.py --train-dir cell_images2/uninfected_train \
  --validation-dir cell_images2/uninfected_test \
  --normal-test-dir cell_images2/uninfected_test \
  --anomaly-test-dir cell_images2/parasitized --output-dir artifacts

Single-image inference:
python anomaly_autoencoder.py --skip-training --output-dir artifacts \
  --predict-image path/to/image.png

Dependencies: tensorflow, scikit-learn, matplotlib, pillow, joblib.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.neighbors import KernelDensity
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import Model, layers

LOGGER = logging.getLogger("anomaly_detection")


@dataclass(frozen=True)
class Config:
    image_size: int = 128
    batch_size: int = 64
    epochs: int = 100
    latent_dim: int = 64
    learning_rate: float = 1e-3
    kde_bandwidth: float = 0.2
    false_positive_rate: float = 0.01
    seed: int = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def validate_directory(directory: Path) -> None:
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory not found: {directory}")
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
    if not any(p.is_file() and p.suffix.lower() in extensions for p in directory.rglob("*")):
        raise ValueError(f"No supported images found under: {directory}")


def make_dataset(directory: Path, cfg: Config, shuffle: bool) -> tf.data.Dataset:
    validate_directory(directory)
    ds = tf.keras.utils.image_dataset_from_directory(
        str(directory), labels=None, label_mode=None, color_mode="rgb",
        batch_size=cfg.batch_size, image_size=(cfg.image_size, cfg.image_size),
        shuffle=shuffle, seed=cfg.seed if shuffle else None,
    )
    ds = ds.map(lambda x: tf.cast(x, tf.float32) / 255.0,
                num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def build_models(cfg: Config) -> tuple[Model, Model]:
    inputs = layers.Input((cfg.image_size, cfg.image_size, 3), name="image")
    x = inputs
    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, strides=2, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
    x = layers.Flatten()(x)
    latent = layers.Dense(cfg.latent_dim, name="latent_vector")(x)
    encoder = Model(inputs, latent, name="encoder")

    latent_input = layers.Input((cfg.latent_dim,), name="latent_input")
    x = layers.Dense((cfg.image_size // 8) ** 2 * 128, activation="relu")(latent_input)
    x = layers.Reshape((cfg.image_size // 8, cfg.image_size // 8, 128))(x)
    for filters in (128, 64, 32):
        x = layers.Conv2DTranspose(filters, 3, strides=2, padding="same", activation="relu")(x)
        if filters != 32:


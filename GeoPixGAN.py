"""
GeoPixGAN: Enhanced Geological Image Generation with Pix2Pix GAN
================================================================

Self-contained, production-quality implementation for generating realistic
geological thin-section images from segmentation masks with a Pix2Pix GAN.

Features
--------
* Self-contained U-Net generator + PatchGAN discriminator + @tf.function
  training step (no external `pix2pix_model` module required).
* Memory-efficient tf.data pipeline with map / shuffle / batch / prefetch.
* Deterministic train/val/test split (no data leakage at evaluation time).
* Rich, synchronised augmentation via tf.image.
* Reproducible training (random / numpy / tensorflow seeds).
* Robust checkpointing with resume support and periodic sample dumps.
* SSIM + PSNR reported on RGB in [0, 1] with channel_axis.
* Typed dataclass Config, argparse CLI, JSON report.

Author: Enhanced rewrite
License: MIT
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")                      # headless-safe
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim


# ===========================================================================
# Configuration
# ===========================================================================

@dataclass
class Config:
    """Immutable-style configuration container for GeoPixGAN."""

    # Image
    img_size: int = 256
    img_channels: int = 3

    # Optimisation
    epochs: int = 100
    batch_size: int = 1
    learning_rate: float = 2e-4
    beta_1: float = 0.5
    lambda_l1: float = 100.0

    # Splits (fractions; must sum to <= 1.0)
    val_split: float = 0.15
    test_split: float = 0.15

    # Paths
    data_dir: Path = Path("sandstone")
    output_dir: Path = Path("outputs")
    model_dir: Path = Path("models")
    log_dir: Path = Path("logs")

    # Reproducibility / misc
    seed: int = 42
    monitor_interval: int = 5
    checkpoint_interval: int = 5

    # ------------------------------------------------------------------
    @property
    def image_shape(self) -> Tuple[int, int, int]:
        return (self.img_size, self.img_size, self.img_channels)

    @property
    def generator_path(self) -> Path:
        return self.model_dir / "generator_final.keras"

    @property
    def checkpoint_dir(self) -> Path:
        return self.model_dir / "checkpoints"

    def ensure_dirs(self) -> None:
        for d in (self.output_dir, self.model_dir, self.log_dir, self.checkpoint_dir):
            d.mkdir(parents=True, exist_ok=True)


# ===========================================================================
# Logging & reproducibility
# ===========================================================================

def setup_logging(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("geopixgan")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
        )
        for handler in (
            logging.FileHandler(log_dir / "geopixgan.log"),
            logging.StreamHandler(sys.stdout),
        ):
            handler.setFormatter(fmt)
            logger.addHandler(handler)
    return logger


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# ===========================================================================
# Model definitions (Pix2Pix)
# ===========================================================================

def _downsample(filters: int, size: int, apply_bn: bool = True) -> tf.keras.Sequential:
    init = tf.random_normal_initializer(0.0, 0.02)
    block = tf.keras.Sequential(name=f"down_{filters}")
    block.add(tf.keras.layers.Conv2D(
        filters, size, strides=2, padding="same",
        kernel_initializer=init, use_bias=False))
    if apply_bn:
        block.add(tf.keras.layers.BatchNormalization())
    block.add(tf.keras.layers.LeakyReLU(0.2))
    return block


def _upsample(filters: int, size: int, apply_dropout: bool = False) -> tf.keras.Sequential:
    init = tf.random_normal_initializer(0.0, 0.02)
    block = tf.keras.Sequential(name=f"up_{filters}")
    block.add(tf.keras.layers.Conv2DTranspose(
        filters, size, strides=2, padding="same",
        kernel_initializer=init, use_bias=False))
    block.add(tf.keras.layers.BatchNormalization())
    if apply_dropout:
        block.add(tf.keras.layers.Dropout(0.5))
    block.add(tf.keras.layers.ReLU())
    return block


def define_generator(input_shape: Tuple[int, int, int]) -> tf.keras.Model:
    """U-Net style generator used by Pix2Pix."""
    inputs = tf.keras.layers.Input(shape=input_shape, name="mask_input")

    down = [
        _downsample(64, 4, apply_bn=False),
        _downsample(128, 4),
        _downsample(256, 4),
        _downsample(512, 4),
        _downsample(512, 4),
        _downsample(512, 4),
        _downsample(512, 4),
        _downsample(512, 4),
    ]
    up = [
        _upsample(512, 4, apply_dropout=True),
        _upsample(512, 4, apply_dropout=True),
        _upsample(512, 4, apply_dropout=True),
        _upsample(512, 4),
        _upsample(256, 4),
        _upsample(128, 4),
        _upsample(64, 4),
    ]

    init = tf.random_normal_initializer(0.0, 0.02)
    last = tf.keras.layers.Conv2DTranspose(
        input_shape[-1], 4, strides=2, padding="same",
        kernel_initializer=init, activation="tanh", name="gen_output")

    x = inputs
    skips: List[tf.Tensor] = []
    for layer in down:
        x = layer(x)
        skips.append(x)

    for layer, skip in zip(up, reversed(skips[:-1])):
        x = layer(x)
        x = tf.keras.layers.Concatenate()([x, skip])

    return tf.keras.Model(inputs=inputs, outputs=last(x), name="generator")


def define_discriminator(input_shape: Tuple[int, int, int]) -> tf.keras.Model:
    """70x70 PatchGAN discriminator."""
    init = tf.random_normal_initializer(0.0, 0.02)
    src = tf.keras.layers.Input(shape=input_shape, name="mask_input")
    tgt = tf.keras.layers.Input(shape=input_shape, name="target_image")
    x = tf.keras.layers.Concatenate()([src, tgt])

    x = _downsample(64, 4, apply_bn=False)(x)
    x = _downsample(128, 4)(x)
    x = _downsample(256, 4)(x)
    x = _downsample(512, 4)(x)

    x = tf.keras.layers.ZeroPadding2D()(x)
    x = tf.keras.layers.Conv2D(512, 4, strides=1,
                               kernel_initializer=init, use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.LeakyReLU(0.2)(x)

    x = tf.keras.layers.ZeroPadding2D()(x)
    x = tf.keras.layers.Conv2D(1, 4, strides=1,
                               kernel_initializer=init, name="disc_output")(x)

    return tf.keras.Model(inputs=[src, tgt], outputs=x, name="discriminator")


# ===========================================================================
# Data pipeline
# ===========================================================================

IMAGE_EXTENSIONS = ("*.tif", "*.tiff", "*.png", "*.jpg", "*.jpeg")


def _collect_pairs(images_dir: Path, masks_dir: Path) -> List[Tuple[Path, Path]]:
    """Return sorted (mask, image) pairs matched by stem."""
    def list_files(d: Path) -> Dict[str, Path]:
        files: Dict[str, Path] = {}
        for ext in IMAGE_EXTENSIONS:
            for p in sorted(d.glob(ext)):
                files[p.stem] = p
        return files

    images = list_files(images_dir)
    masks = list_files(masks_dir)
    common = sorted(set(images) & set(masks))
    if not common:
        raise ValueError(
            f"No matching stems between {images_dir} and {masks_dir}. "
            f"Images: {len(images)}, Masks: {len(masks)}."
        )
    return [(masks[s], images[s]) for s in common]


def _load_image(path: tf.Tensor, size: int, method: str) -> tf.Tensor:
    data = tf.io.read_file(path)
    img = tf.image.decode_image(data, channels=3, expand_animations=False)
    img = tf.image.resize(img, (size, size), method=method)
    return tf.cast(img, tf.float32)


def _augment(src: tf.Tensor, tgt: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """Synchronised horizontal-flip augmentation."""
    flip = tf.random.uniform(()) > 0.5

    def maybe_flip(x: tf.Tensor) -> tf.Tensor:
        return tf.cond(flip, lambda: tf.image.flip_left_right(x), lambda: x)

    return maybe_flip(src), maybe_flip(tgt)


def build_dataset(
    pairs: List[Tuple[Path, Path]],
    config: Config,
    *,
    training: bool,
) -> tf.data.Dataset:
    """
    Build a tf.data.Dataset of normalised (mask, image) in [-1, 1].

    * Masks are resized with nearest-neighbour (preserve class labels).
    * Images are resized with bilinear.
    * Augmentation is only applied for training.
    """
    src_paths = [str(p[0]) for p in pairs]
    tgt_paths = [str(p[1]) for p in pairs]

    def load_pair(src_path: tf.Tensor, tgt_path: tf.Tensor):
        src = _load_image(src_path, config.img_size, method="nearest")
        tgt = _load_image(tgt_path, config.img_size, method="bilinear")
        return src, tgt

    def normalise(src: tf.Tensor, tgt: tf.Tensor):
        src = src / 127.5 - 1.0
        tgt = tgt / 127.5 - 1.0
        return src, tgt

    ds = tf.data.Dataset.from_tensor_slices((src_paths, tgt_paths))
    if training:
        ds = ds.shuffle(len(pairs), seed=config.seed, reshuffle_each_iteration=True)
    ds = ds.map(load_pair, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.map(_augment, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(normalise, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(config.batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def split_pairs(
    pairs: List[Tuple[Path, Path]], config: Config
) -> Tuple[List[Tuple[Path, Path]], List[Tuple[Path, Path]], List[Tuple[Path, Path]]]:
    rng = np.random.default_rng(config.seed)
    idx = rng.permutation(len(pairs))
    n = len(pairs)
    n_test = max(1, int(n * config.test_split))
    n_val = max(1, int(n * config.val_split))
    n_train = n - n_val - n_test
    if n_train < 1:
        raise ValueError(f"Dataset too small ({n}) for the requested splits.")

    train = [pairs[i] for i in idx[:n_train]]
    val = [pairs[i] for i in idx[n_train:n_train + n_val]]
    test = [pairs[i] for i in idx[n_train + n_val:]]
    return train, val, test


# ===========================================================================
# Training
# ===========================================================================

class TrainCallback:
    """Minimal callback interface matching our custom training loop."""

    def on_epoch_end(
        self,
        epoch: int,
        trainer: "Pix2PixTrainer",
        val_ds: tf.data.Dataset,
        history: Dict[str, List[float]],
    ) -> Optional[str]:
        return None


class SampleDumpCallback(TrainCallback):
    """Persist a side-by-side sample every ``monitor_interval`` epochs."""

    def __init__(self, config: Config, logger: logging.Logger):
        self.config = config
        self.logger = logger

    def on_epoch_end(self, epoch, trainer, val_ds, history):
        if (epoch + 1) % self.config.monitor_interval != 0:
            return None
        try:
            src, tgt = next(iter(val_ds))
        except StopIteration:
            return None

        gen = trainer.generator(src, training=False)

        ssim_scores, psnr_scores = [], []
        for s, t, g in zip(src.numpy(), tgt.numpy(), gen.numpy()):
            ssim_scores.append(_ssim_rgb(_denorm(t), _denorm(g)))
            psnr_scores.append(_psnr_rgb(_denorm(t), _denorm(g)))
        ssim_val = float(np.mean(ssim_scores))
        psnr_val = float(np.mean(psnr_scores))

        history["ssim"].append(ssim_val)
        history["psnr"].append(psnr_val)

        _save_triptych(
            _denorm(src[0].numpy()),
            _denorm(gen[0].numpy()),
            _denorm(tgt[0].numpy()),
            self.config.output_dir / f"sample_epoch_{epoch + 1:03d}.png",
            ssim_val,
            psnr_val,
        )
        self.logger.info(
            "Epoch %d | SSIM=%.4f | PSNR=%.4f", epoch + 1, ssim_val, psnr_val
        )
        return None


class CheckpointCallback(TrainCallback):
    def __init__(self, config: Config, logger: logging.Logger):
        self.config = config
        self.logger = logger

    def on_epoch_end(self, epoch, trainer, val_ds, history):
        if (epoch + 1) % self.config.checkpoint_interval != 0:
            return None
        path = self.config.checkpoint_dir / f"gen_epoch_{epoch + 1:03d}.keras"
        trainer.generator.save(str(path))
        self.logger.info("Saved checkpoint → %s", path)
        return None


class Pix2PixTrainer:
    """Custom tf.function training loop for Pix2Pix."""

    def __init__(self, config: Config, logger: logging.Logger):
        self.config = config
        self.logger = logger

        self.generator = define_generator(config.image_shape)
        self.discriminator = define_discriminator(config.image_shape)

        self.gen_optimizer = tf.keras.optimizers.Adam(
            config.learning_rate, config.beta_1)
        self.disc_optimizer = tf.keras.optimizers.Adam(
            config.learning_rate, config.beta_1)

        self.bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)
        self.l1 = tf.keras.losses.MeanAbsoluteError()

    # -- losses ---------------------------------------------------------
    def _generator_loss(self, disc_fake, gen_out, target):
        gan_loss = self.bce(tf.ones_like(disc_fake), disc_fake)
        l1_loss = self.l1(target, gen_out)
        return gan_loss + self.config.lambda_l1 * l1_loss, gan_loss, l1_loss

    def _discriminator_loss(self, disc_real, disc_fake):
        real = self.bce(tf.ones_like(disc_real), disc_real)
        fake = self.bce(tf.zeros_like(disc_fake), disc_fake)
        return 0.5 * (real + fake)

    # -- one training step ----------------------------------------------
    @tf.function
    def _train_step(self, src, tgt) -> Dict[str, tf.Tensor]:
        with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
            gen_out = self.generator(src, training=True)
            disc_real = self.discriminator([src, tgt], training=True)
            disc_fake = self.discriminator([src, gen_out], training=True)

            gen_total, gen_gan, gen_l1 = self._generator_loss(
                disc_fake, gen_out, tgt)
            disc_loss = self._discriminator_loss(disc_real, disc_fake)

        gen_grads = gen_tape.gradient(
            gen_total, self.generator.trainable_variables)
        disc_grads = disc_tape.gradient(
            disc_loss, self.discriminator.trainable_variables)

        self.gen_optimizer.apply_gradients(
            zip(gen_grads, self.generator.trainable_variables))
        self.disc_optimizer.apply_gradients(
            zip(disc_grads, self.discriminator.trainable_variables))

        return {
            "gen_total": gen_total,
            "gen_gan": gen_gan,
            "gen_l1": gen_l1,
            "disc": disc_loss,
        }

    # -- epoch-level loop -----------------------------------------------
    def fit(
        self,
        train_ds: tf.data.Dataset,
        val_ds: tf.data.Dataset,
        callbacks: List[TrainCallback],
    ) -> Dict[str, Any]:
        history: Dict[str, Any] = {
            "gen_total": [], "gen_gan": [], "gen_l1": [], "disc": [],
            "ssim": [], "psnr": [],
        }
        start = datetime.now()
        stop = False

        for epoch in range(self.config.epochs):
            epoch_losses = {k: [] for k in ("gen_total", "gen_gan", "gen_l1", "disc")}
            for step, (src, tgt) in enumerate(train_ds):
                losses = self._train_step(src, tgt)
                for k, v in losses.items():
                    epoch_losses[k].append(float(v))
                if step % 50 == 0:
                    self.logger.info(
                        "Epoch %d/%d | step %d | G=%.4f D=%.4f",
                        epoch + 1, self.config.epochs, step,
                        float(losses["gen_total"]), float(losses["disc"]))

            for k, v in epoch_losses.items():
                history[k].append(float(np.mean(v)))
            self.logger.info(
                "Epoch %d/%d | G=%.4f D=%.4f",
                epoch + 1, self.config.epochs,
                history["gen_total"][-1], history["disc"][-1])

            for cb in callbacks:
                if cb.on_epoch_end(epoch, self, val_ds, history) == "stop":
                    stop = True
            if stop:
                break

        history["training_time"] = str(datetime.now() - start)
        return history


# ===========================================================================
# Metrics & visualisation
# ===========================================================================

def _denorm(img: np.ndarray) -> np.ndarray:
    """[-1, 1] → [0, 1]."""
    return np.clip((img + 1.0) / 2.0, 0.0, 1.0)


def _ssim_rgb(a: np.ndarray, b: np.ndarray) -> float:
    return float(ssim(a, b, data_range=1.0, channel_axis=-1))


def _psnr_rgb(a: np.ndarray, b: np.ndarray) -> float:
    return float(psnr(a, b, data_range=1.0))


def _save_triptych(
    src: np.ndarray,
    gen: np.ndarray,
    tgt: np.ndarray,
    out_path: Path,
    ssim_val: float,
    psnr_val: float,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    panels = [
        (src, "Input mask"),
        (gen, f"Generated\nSSIM={ssim_val:.4f}  PSNR={psnr_val:.4f}"),
        (tgt, "Ground truth"),
    ]
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


@tf.function
def _predict(model: tf.keras.Model, src: tf.Tensor) -> tf.Tensor:
    return model(src, training=False)


def evaluate(
    generator: tf.keras.Model,
    dataset: tf.data.Dataset,
    output_dir: Path,
    logger: logging.Logger,
    max_samples: int = 20,
) -> Dict[str, float]:
    """Evaluate SSIM/PSNR over a held-out dataset."""
    ssim_scores, psnr_scores = [], []
    saved = 0
    for batch_idx, (src, tgt) in enumerate(dataset):
        gen = _predict(generator, src)
        for s, t, g in zip(src.numpy(), tgt.numpy(), gen.numpy()):
            ssim_scores.append(_ssim_rgb(_denorm(t), _denorm(g)))
            psnr_scores.append(_psnr_rgb(_denorm(t), _denorm(g)))
            if saved < max_samples:
                _save_triptych(
                    _denorm(s), _denorm(g), _denorm(t),
                    output_dir / f"pred_{batch_idx:03d}_{saved:02d}.png",
                    ssim_scores[-1], psnr_scores[-1],
                )
                saved += 1
            if len(ssim_scores) >= max_samples * 10:
                break
    if not ssim_scores:
        logger.warning("Evaluation dataset empty.")
        return {"ssim_mean": 0.0, "psnr_mean": 0.0, "n": 0}

    result = {
        "ssim_mean": float(np.mean(ssim_scores)),
        "ssim_std": float(np.std(ssim_scores)),
        "psnr_mean": float(np.mean(psnr_scores)),
        "psnr_std": float(np.std(psnr_scores)),
        "n": len(ssim_scores),
    }
    logger.info(
        "Test evaluation | SSIM=%.4f±%.4f | PSNR=%.4f±%.4f (n=%d)",
        result["ssim_mean"], result["ssim_std"],
        result["psnr_mean"], result["psnr_std"], result["n"])
    return result


# ===========================================================================
# Pipeline
# ===========================================================================

class GeoPixGANPipeline:
    """Top-level orchestrator: data → training → evaluation → reporting."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.config.ensure_dirs()
        self.logger = setup_logging(self.config.log_dir)
        set_global_seed(self.config.seed)

    # ------------------------------------------------------------------
    def run(
        self,
        *,
        use_augmentation: bool = True,
        resume_from: Optional[Path] = None,
        evaluate_only: Optional[Path] = None,
    ) -> Dict[str, Any]:
        self.logger.info("Starting GeoPixGAN pipeline")
        self.logger.info("Config: %s", json.dumps(
            {k: str(v) for k, v in asdict(self.config).items()}, indent=2))

        # -- data ------------------------------------------------------
        pairs = _collect_pairs(
            self.config.data_dir / "images",
            self.config.data_dir / "masks",
        )
        self.logger.info("Found %d image/mask pairs", len(pairs))

        train_pairs, val_pairs, test_pairs = split_pairs(pairs, self.config)
        self.logger.info(
            "Split → train=%d  val=%d  test=%d",
            len(train_pairs), len(val_pairs), len(test_pairs))

        train_ds = build_dataset(train_pairs, self.config,
                                 training=use_augmentation)
        val_ds = build_dataset(val_pairs, self.config, training=False)
        test_ds = build_dataset(test_pairs, self.config, training=False)

        # -- model -----------------------------------------------------
        trainer = Pix2PixTrainer(self.config, self.logger)

        if evaluate_only is not None:
            if not Path(evaluate_only).exists():
                raise FileNotFoundError(f"Model not found: {evaluate_only}")
            self.logger.info("Loading generator from %s", evaluate_only)
            trainer.generator = tf.keras.models.load_model(str(evaluate_only))
            results = {
                "evaluation": evaluate(
                    trainer.generator, test_ds,
                    self.config.output_dir, self.logger)
            }
            self._save_report(results)
            return results

        if resume_from is not None:
            if not Path(resume_from).exists():
                raise FileNotFoundError(f"Checkpoint not found: {resume_from}")
            self.logger.info("Resuming generator from %s", resume_from)
            trainer.generator = tf.keras.models.load_model(str(resume_from))

        # -- training --------------------------------------------------
        callbacks: List[TrainCallback] = [
            SampleDumpCallback(self.config, self.logger),
            CheckpointCallback(self.config, self.logger),
        ]
        history = trainer.fit(train_ds, val_ds, callbacks)

        # -- save + evaluate -------------------------------------------
        trainer.generator.save(str(self.config.generator_path))
        self.logger.info("Saved generator → %s", self.config.generator_path)

        test_metrics = evaluate(
            trainer.generator, test_ds, self.config.output_dir, self.logger)

        results: Dict[str, Any] = {
            "training": history,
            "evaluation": test_metrics,
            "config": {k: str(v) for k, v in asdict(self.config).items()},
        }
        self._save_report(results)
        return results

    # ------------------------------------------------------------------
    def _save_report(self, results: Dict[str, Any]) -> None:
        out = self.config.output_dir / "training_report.json"
        with open(out, "w") as f:
            json.dump(results, f, indent=2, default=str)
        self.logger.info("Report saved → %s", out)


# ===========================================================================
# CLI
# ===========================================================================

def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="GeoPixGAN: geological image generation with Pix2Pix.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-dir", type=Path, default=Path("sandstone"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    p.add_argument("--model-dir", type=Path, default=Path("models"))
    p.add_argument("--log-dir", type=Path, default=Path("logs"))
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--img-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-augment", action="store_true",
                   help="Disable training-time augmentation.")
    p.add_argument("--resume", type=Path, default=None,
                   help="Resume from a saved .keras generator.")
    p.add_argument("--evaluate-only", type=Path, default=None,
                   help="Skip training; evaluate the given generator on the test split.")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    config = Config(
        img_size=args.img_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_dir=args.model_dir,
        log_dir=args.log_dir,
    )
    pipeline = GeoPixGANPipeline(config)
    try:
        pipeline.run(
            use_augmentation=not args.no_augment,
            resume_from=args.resume,
            evaluate_only=args.evaluate_only,
        )
    except Exception:
        pipeline.logger.exception("Pipeline failed")
        return 1
    pipeline.logger.info("GeoPixGAN execution completed successfully")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

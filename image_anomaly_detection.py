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
            x = layers.BatchNormalization()(x)
    outputs = layers.Conv2D(3, 3, padding="same", activation="sigmoid")(x)
    decoder = Model(latent_input, outputs, name="decoder")

    autoencoder = Model(inputs, decoder(encoder(inputs)), name="autoencoder")
    autoencoder.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss="mean_squared_error",
    )
    return autoencoder, encoder


def collect_images(ds: tf.data.Dataset) -> np.ndarray:
    batches = [batch.numpy() for batch in ds]
    if not batches:
        raise ValueError("Dataset is empty.")
    return np.concatenate(batches, axis=0)


def reconstruction_errors(model: Model, images: np.ndarray, batch_size: int) -> np.ndarray:
    recon = model.predict(images, batch_size=batch_size, verbose=0)
    return np.mean(np.square(images - recon), axis=(1, 2, 3))


def latent_vectors(encoder: Model, images: np.ndarray, batch_size: int) -> np.ndarray:
    return encoder.predict(images, batch_size=batch_size, verbose=0)


def fit_kde(encoder: Model, train_images: np.ndarray, cfg: Config
            ) -> tuple[StandardScaler, KernelDensity]:
    z = latent_vectors(encoder, train_images, cfg.batch_size)
    scaler = StandardScaler().fit(z)
    kde = KernelDensity(kernel="gaussian", bandwidth=cfg.kde_bandwidth)
    kde.fit(scaler.transform(z))
    return scaler, kde


def get_density_scores(encoder: Model, scaler: StandardScaler, kde: KernelDensity,
                       images: np.ndarray, batch_size: int) -> np.ndarray:
    z = latent_vectors(encoder, images, batch_size)
    return kde.score_samples(scaler.transform(z))


def calibrate_thresholds(model: Model, encoder: Model, scaler: StandardScaler,
                         kde: KernelDensity, validation_images: np.ndarray,
                         cfg: Config) -> dict[str, float]:
    errors = reconstruction_errors(model, validation_images, cfg.batch_size)
    densities = get_density_scores(encoder, scaler, kde, validation_images, cfg.batch_size)
    alpha = cfg.false_positive_rate
    return {
        "reconstruction_error": float(np.quantile(errors, 1 - alpha)),
        "kde_log_density": float(np.quantile(densities, alpha)),
        "false_positive_rate_per_signal": float(alpha),
    }


def classify(errors: np.ndarray, densities: np.ndarray,
             thresholds: dict[str, float]) -> np.ndarray:
    # Either unusually poor reconstruction or unusually low normal-data density
    # is sufficient to flag an image.
    return ((errors > thresholds["reconstruction_error"]) |
            (densities < thresholds["kde_log_density"])).astype(np.int32)


def evaluate(model: Model, encoder: Model, scaler: StandardScaler, kde: KernelDensity,
             thresholds: dict[str, float], normal: np.ndarray, anomaly: np.ndarray,
             batch_size: int) -> dict[str, Any]:
    images = np.concatenate((normal, anomaly), axis=0)
    y_true = np.concatenate((np.zeros(len(normal), dtype=int), np.ones(len(anomaly), dtype=int)))
    errors = reconstruction_errors(model, images, batch_size)
    densities = get_density_scores(encoder, scaler, kde, images, batch_size)
    y_pred = classify(errors, densities, thresholds)
    result: dict[str, Any] = {
        "normal_test_images": int(len(normal)),
        "anomaly_test_images": int(len(anomaly)),
        "confusion_matrix_labels": ["normal", "anomaly"],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=[0, 1], target_names=["normal", "anomaly"],
            output_dict=True, zero_division=0,
        ),
        "normal_false_positive_rate": float(np.mean(y_pred[:len(normal)] == 1)),
        "anomaly_detection_rate": float(np.mean(y_pred[len(normal):] == 1)),
    }
    if len(np.unique(y_true)) == 2:
        err_score = errors / max(thresholds["reconstruction_error"], np.finfo(float).eps)
        density_score = (thresholds["kde_log_density"] - densities) / max(
            abs(thresholds["kde_log_density"]), 1.0
        )
        result["roc_auc"] = float(roc_auc_score(y_true, np.maximum(err_score, density_score)))
    return result


def save_plots(history: tf.keras.callbacks.History, model: Model,
               images: np.ndarray, output_dir: Path) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"], label="Training loss")
    if "val_loss" in history.history:
        plt.plot(history.history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("Autoencoder training history")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "training_history.png", dpi=150)
    plt.close()

    count = min(5, len(images))
    if count == 0:
        return
    originals = images[:count]
    recon = model.predict(originals, verbose=0)
    fig, axes = plt.subplots(2, count, figsize=(3 * count, 6), squeeze=False)
    for i in range(count):
        axes[0, i].imshow(originals[i]); axes[0, i].set_title("Original"); axes[0, i].axis("off")
        axes[1, i].imshow(recon[i]); axes[1, i].set_title("Reconstruction"); axes[1, i].axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "reconstruction_examples.png", dpi=150)
    plt.close(fig)


def load_image(path: Path, image_size: int) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image = image.resize((image_size, image_size), Image.Resampling.LANCZOS)
        array = np.asarray(image, dtype=np.float32) / 255.0
    return array[None, ...]


def predict_one(image_path: Path, output_dir: Path, image_size: int) -> dict[str, Any]:
    paths = {
        "autoencoder": output_dir / "autoencoder.keras",
        "encoder": output_dir / "encoder.keras",
        "scaler": output_dir / "latent_scaler.joblib",
        "kde": output_dir / "latent_kde.joblib",
        "thresholds": output_dir / "thresholds.json",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing trained artifacts: " + ", ".join(missing))
    model = tf.keras.models.load_model(paths["autoencoder"])
    encoder = tf.keras.models.load_model(paths["encoder"])
    scaler = joblib.load(paths["scaler"])
    kde = joblib.load(paths["kde"])
    thresholds = json.loads(paths["thresholds"].read_text(encoding="utf-8"))
    image = load_image(image_path, image_size)
    error = float(reconstruction_errors(model, image, 1)[0])
    density = float(get_density_scores(encoder, scaler, kde, image, 1)[0])
    prediction = "anomaly" if classify(np.array([error]), np.array([density]), thresholds)[0] else "normal"
    return {
        "image": str(image_path), "prediction": prediction,
        "reconstruction_error": error, "kde_log_density": density,
        "thresholds": thresholds,
    }


def train(args: argparse.Namespace) -> None:
    cfg = Config(
        image_size=args.image_size, batch_size=args.batch_size, epochs=args.epochs,
        latent_dim=args.latent_dim, learning_rate=args.learning_rate,
        kde_bandwidth=args.kde_bandwidth, false_positive_rate=args.false_positive_rate,
        seed=args.seed,
    )
    random.seed(cfg.seed); np.random.seed(cfg.seed); tf.keras.utils.set_random_seed(cfg.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.validation_dir.resolve() == args.normal_test_dir.resolve():
        raise ValueError(
            "Validation and normal-test directories must be different. "
            "Do not calibrate thresholds and report final metrics on the same images."
        )

    train_ds = make_dataset(args.train_dir, cfg, shuffle=True)
    val_ds = make_dataset(args.validation_dir, cfg, shuffle=False)
    model, encoder = build_models(cfg)
    model.summary()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=15,
                                         min_delta=1e-5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=5, min_lr=1e-6, verbose=1),
    ]
    history = model.fit(
        train_ds.map(lambda x: (x, x)),
        validation_data=val_ds.map(lambda x: (x, x)),
        epochs=cfg.epochs, callbacks=callbacks, verbose=1,
    )

    # Use deterministic, non-shuffled datasets for fitting KDE and reporting metrics.
    train_images = collect_images(make_dataset(args.train_dir, cfg, shuffle=False))
    val_images = collect_images(val_ds)
    normal_test = collect_images(make_dataset(args.normal_test_dir, cfg, shuffle=False))
    anomaly_test = collect_images(make_dataset(args.anomaly_test_dir, cfg, shuffle=False))

    scaler, kde = fit_kde(encoder, train_images, cfg)
    thresholds = calibrate_thresholds(model, encoder, scaler, kde, val_images, cfg)
    metrics = evaluate(model, encoder, scaler, kde, thresholds,
                       normal_test, anomaly_test, cfg.batch_size)

    model.save(args.output_dir / "autoencoder.keras")
    encoder.save(args.output_dir / "encoder.keras")
    joblib.dump(scaler, args.output_dir / "latent_scaler.joblib")
    joblib.dump(kde, args.output_dir / "latent_kde.joblib")
    (args.output_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    (args.output_dir / "evaluation.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (args.output_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    save_plots(history, model, normal_test, args.output_dir)
    LOGGER.info("Thresholds: %s", json.dumps(thresholds, indent=2))
    LOGGER.info("Evaluation: %s", json.dumps(metrics, indent=2))
    LOGGER.info("Artifacts saved to %s", args.output_dir.resolve())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Autoencoder + KDE anomaly detection")
    parser.add_argument("--train-dir", type=Path, default=Path("cell_images2/uninfected_train"))
    parser.add_argument("--validation-dir", type=Path, default=Path("cell_images2/uninfected_test"))
    parser.add_argument("--normal-test-dir", type=Path, default=Path("cell_images2/uninfected_test"))
    parser.add_argument("--anomaly-test-dir", type=Path, default=Path("cell_images2/parasitized"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--predict-image", type=Path)
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--kde-bandwidth", type=float, default=0.2)
    parser.add_argument("--false-positive-rate", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    if args.image_size <= 0 or args.image_size % 8:
        raise ValueError("--image-size must be a positive multiple of 8")
    if min(args.batch_size, args.epochs, args.latent_dim) <= 0:
        raise ValueError("Batch size, epochs, and latent dimension must be positive")
    if args.kde_bandwidth <= 0:
        raise ValueError("--kde-bandwidth must be positive")
    if not 0 < args.false_positive_rate < 0.5:
        raise ValueError("--false-positive-rate must be between 0 and 0.5")
    if not args.skip_training:
        train(args)
    if args.predict_image:
        print(json.dumps(predict_one(args.predict_image, args.output_dir, args.image_size), indent=2))


if __name__ == "__main__":
    main()

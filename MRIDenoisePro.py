from pathlib import Path

code = r'''"""
MRI Image Denoising Toolkit
===========================

A practical 2D MRI denoising pipeline with:
- Gaussian, bilateral, total-variation, wavelet, non-local-means,
  and optional BM3D denoising.
- Optional parameter search when a clean reference image is available.
- PSNR, SSIM, NRMSE, MAE, and correlation metrics.
- Single-image and batch processing.
- TIFF/PNG/JPEG input and optional DICOM input.
- JSON reports, comparison figures, and denoised image exports.

Important:
- This implementation does not include pretrained deep-learning models.
- Metrics that require a clean reference are omitted when no reference is supplied.
- Denoising is not a substitute for clinical image review or validation.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
from matplotlib import pyplot as plt
from scipy.ndimage import gaussian_filter
from skimage import io, img_as_float32
from skimage.metrics import (
    mean_squared_error,
    normalized_root_mse,
    peak_signal_noise_ratio,
    structural_similarity,
)
from skimage.restoration import (
    denoise_bilateral,
    denoise_nl_means,
    denoise_tv_chambolle,
    denoise_wavelet,
)

LOGGER = logging.getLogger("mri_denoising")

SUPPORTED_IMAGE_SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
SUPPORTED_METHODS = {
    "gaussian",
    "bilateral",
    "tv",
    "wavelet",
    "nlm",
    "bm3d",
}


@dataclass(frozen=True)
class PipelineConfig:
    """Runtime configuration for the denoising pipeline."""

    output_dir: Path = Path("denoising_results")
    data_range: float = 1.0
    optimize: bool = False
    optimization_steps: int = 8
    save_comparison: bool = True
    recursive: bool = False

    def __post_init__(self) -> None:
        if self.data_range <= 0:
            raise ValueError("data_range must be greater than zero.")
        if self.optimization_steps < 2:
            raise ValueError("optimization_steps must be at least 2.")


@dataclass
class DenoisingResult:
    """Denoising output and its evaluation metadata."""

    input_name: str
    method: str
    parameters: dict[str, Any]
    processing_time_seconds: float
    image_shape: tuple[int, ...]
    metrics: dict[str, float] = field(default_factory=dict)
    output_path: str | None = None
    error: str | None = None


def configure_logging(level: int = logging.INFO) -> None:
    """Configure console logging without adding duplicate handlers."""
    if LOGGER.handlers:
        LOGGER.setLevel(level)
        return

    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
    )
    LOGGER.addHandler(handler)
    LOGGER.setLevel(level)
    LOGGER.propagate = False


def _to_grayscale_2d(image: np.ndarray) -> np.ndarray:
    """Convert supported image arrays to a finite, two-dimensional float array."""
    array = np.asarray(image)

    if array.ndim == 3:
        if array.shape[-1] in (3, 4):
            # skimage handles RGB/RGBA conversion and ignores alpha.
            from skimage.color import rgba2rgb, rgb2gray

            if array.shape[-1] == 4:
                array = rgba2rgb(array)
            array = rgb2gray(array)
        else:
            raise ValueError(
                f"Expected a 2D image or RGB/RGBA image; got shape {array.shape}."
            )
    elif array.ndim != 2:
        raise ValueError(
            f"Only 2D images are supported by this pipeline; got shape {array.shape}."
        )

    if not np.isfinite(array).all():
        raise ValueError("Image contains NaN or infinite pixel values.")

    if np.issubdtype(array.dtype, np.integer):
        array = img_as_float32(array)
    else:
        array = array.astype(np.float32, copy=False)

    minimum = float(np.min(array))
    maximum = float(np.max(array))

    if maximum == minimum:
        return np.zeros_like(array, dtype=np.float32)

    # MRI magnitude images and common image formats are mapped to [0, 1].
    array = (array - minimum) / (maximum - minimum)
    return np.clip(array, 0.0, 1.0).astype(np.float32, copy=False)


def load_image(path: Path) -> np.ndarray:
    """Load a 2D image from a standard image file or a DICOM file."""
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Image file does not exist: {path}")

    if path.suffix.lower() == ".dcm":
        try:
            import pydicom
        except ImportError as exc:
            raise RuntimeError(
                "DICOM input requires pydicom. Install it with: pip install pydicom"
            ) from exc

        dataset = pydicom.dcmread(str(path))
        if not hasattr(dataset, "PixelData"):
            raise ValueError(f"DICOM file has no pixel data: {path}")

        pixels = dataset.pixel_array.astype(np.float32)
        if pixels.ndim != 2:
            raise ValueError(
                "This implementation accepts single-frame 2D DICOM images only."
            )

        slope = float(getattr(dataset, "RescaleSlope", 1.0))
        intercept = float(getattr(dataset, "RescaleIntercept", 0.0))
        pixels = pixels * slope + intercept
        return _to_grayscale_2d(pixels)

    if path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
        raise ValueError(f"Unsupported image format: {path.suffix}")

    return _to_grayscale_2d(io.imread(str(path)))


def save_image(image: np.ndarray, path: Path) -> None:
    """Save a normalized 2D image as an 8-bit image."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    array = np.asarray(image, dtype=np.float32)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("Only finite 2D images can be saved.")

    array = np.clip(array, 0.0, 1.0)
    io.imsave(str(path), np.round(array * 255).astype(np.uint8), check_contrast=False)


def estimate_noise(image: np.ndarray) -> float:
    """Estimate Gaussian noise using the robust wavelet estimator in scikit-image."""
    from skimage.restoration import estimate_sigma

    estimate = np.asarray(
        estimate_sigma(image, channel_axis=None), dtype=np.float64
    )
    value = float(np.mean(estimate))
    return max(value, 1e-8)


def calculate_metrics(
    reference: np.ndarray,
    denoised: np.ndarray,
    data_range: float = 1.0,
) -> dict[str, float]:
    """Calculate full-reference image-quality metrics."""
    reference = np.asarray(reference, dtype=np.float32)
    denoised = np.asarray(denoised, dtype=np.float32)

    if reference.shape != denoised.shape:
        raise ValueError(
            f"Reference shape {reference.shape} does not match "
            f"denoised shape {denoised.shape}."
        )
    if reference.ndim != 2:
        raise ValueError("Metrics expect 2D grayscale images.")
    if not np.isfinite(reference).all() or not np.isfinite(denoised).all():
        raise ValueError("Metric inputs must contain only finite values.")

    mse = float(mean_squared_error(reference, denoised))
    psnr = (
        float("inf")
        if mse == 0
        else float(peak_signal_noise_ratio(reference, denoised, data_range=data_range))
    )

    min_dimension = min(reference.shape)
    win_size = min(7, min_dimension if min_dimension % 2 else min_dimension - 1)
    if win_size < 3:
        raise ValueError("Images must be at least 3x3 pixels to calculate SSIM.")

    ssim = float(
        structural_similarity(
            reference,
            denoised,
            data_range=data_range,
            win_size=win_size,
        )
    )

    reference_range = float(np.ptp(reference))
    nrmse = (
        0.0
        if reference_range == 0 and mse == 0
        else float(np.sqrt(mse) / max(reference_range, 1e-12))
    )

    reference_flat = reference.ravel().astype(np.float64)
    denoised_flat = denoised.ravel().astype(np.float64)
    if np.std(reference_flat) == 0 or np.std(denoised_flat) == 0:
        correlation = float("nan")
    else:
        correlation = float(np.corrcoef(reference_flat, denoised_flat)[0, 1])

    return {
        "psnr": psnr,
        "ssim": ssim,
        "nrmse": nrmse,
        "mae": float(np.mean(np.abs(reference - denoised))),
        "correlation": correlation,
    }


def _denoise_gaussian(image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    return gaussian_filter(image, sigma=sigma)


def _denoise_bilateral(
    image: np.ndarray,
    sigma_spatial: float = 5.0,
    sigma_color: float = 0.05,
) -> np.ndarray:
    return denoise_bilateral(
        image,
        sigma_spatial=sigma_spatial,
        sigma_color=sigma_color,
        channel_axis=None,
    )


def _denoise_tv(image: np.ndarray, weight: float = 0.1) -> np.ndarray:
    return denoise_tv_chambolle(image, weight=weight, channel_axis=None)


def _denoise_wavelet(image: np.ndarray, sigma: float | None = None) -> np.ndarray:
    kwargs: dict[str, Any] = {
        "channel_axis": None,
        "rescale_sigma": True,
    }
    if sigma is not None:
        kwargs["sigma"] = sigma
    return denoise_wavelet(image, **kwargs)


def _denoise_nlm(
    image: np.ndarray,
    h: float,
    patch_size: int = 7,
    patch_distance: int = 11,
) -> np.ndarray:
    return denoise_nl_means(
        image,
        h=h,
        patch_size=patch_size,
        patch_distance=patch_distance,
        fast_mode=True,
        channel_axis=None,
    )


def _denoise_bm3d(image: np.ndarray, sigma: float) -> np.ndarray:
    try:
        import bm3d
    except ImportError as exc:
        raise RuntimeError(
            "BM3D requires the optional 'bm3d' package. Install it with: pip install bm3d"
        ) from exc

    return np.asarray(bm3d.bm3d(image, sigma_psd=sigma), dtype=np.float32)


class MRIDenoisingPipeline:
    """Orchestrates denoising, optional tuning, evaluation, and result export."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

        self._denoisers: dict[str, Callable[..., np.ndarray]] = {
            "gaussian": _denoise_gaussian,
            "bilateral": _denoise_bilateral,
            "tv": _denoise_tv,
            "wavelet": _denoise_wavelet,
            "nlm": _denoise_nlm,
            "bm3d": _denoise_bm3d,
        }

    def _default_parameters(self, method: str, image: np.ndarray) -> dict[str, Any]:
        noise = estimate_noise(image)
        defaults: dict[str, dict[str, Any]] = {
            "gaussian": {"sigma": 1.0},
            "bilateral": {"sigma_spatial": 5.0, "sigma_color": max(noise, 0.02)},
            "tv": {"weight": max(noise * 0.8, 0.03)},
            "wavelet": {"sigma": noise},
            "nlm": {"h": max(noise * 0.8, 0.02), "patch_size": 7, "patch_distance": 11},
            "bm3d": {"sigma": noise},
        }
        return defaults[method].copy()

    def _parameter_candidates(self, method: str, image: np.ndarray) -> list[dict[str, Any]]:
        """Build a small deterministic search space for reference-based tuning."""
        noise = estimate_noise(image)
        steps = self.config.optimization_steps

        if method == "gaussian":
            values = np.linspace(0.3, 2.5, steps)
            return [{"sigma": float(v)} for v in values]
        if method == "bilateral":
            spatial = np.linspace(2.0, 10.0, steps)
            colors = np.linspace(max(noise * 0.5, 0.01), max(noise * 2.0, 0.05), steps)
            return [
                {"sigma_spatial": float(s), "sigma_color": float(c)}
                for s, c in zip(spatial, colors)
            ]
        if method == "tv":
            return [{"weight": float(v)} for v in np.linspace(0.02, 0.25, steps)]
        if method == "wavelet":
            return [{"sigma": float(v)} for v in np.linspace(noise * 0.5, noise * 1.5, steps)]
        if method == "nlm":
            return [
                {"h": float(v), "patch_size": 7, "patch_distance": 11}
                for v in np.linspace(max(noise * 0.5, 0.01), max(noise * 1.5, 0.03), steps)
            ]
        if method == "bm3d":
            return [{"sigma": float(v)} for v in np.linspace(noise * 0.5, noise * 1.5, steps)]
        return []

    def _run_denoiser(
        self,
        method: str,
        image: np.ndarray,
        parameters: dict[str, Any],
    ) -> np.ndarray:
        denoised = self._denoisers[method](image, **parameters)
        denoised = np.asarray(denoised, dtype=np.float32)

        if denoised.shape != image.shape:
            raise RuntimeError(
                f"{method} returned shape {denoised.shape}; expected {image.shape}."
            )
        if not np.isfinite(denoised).all():
            raise RuntimeError(f"{method} returned NaN or infinite pixel values.")

        return np.clip(denoised, 0.0, 1.0)

    def process(
        self,
        image: np.ndarray,
        method: str,
        reference: np.ndarray | None = None,
        input_name: str = "image",
        parameters: dict[str, Any] | None = None,
    ) -> tuple[DenoisingResult, np.ndarray]:
        """Denoise one image and return both metadata and the output array."""
        method = method.lower().strip()
        if method not in self._denoisers:
            raise ValueError(
                f"Unknown method '{method}'. Available methods: "
                f"{', '.join(sorted(self._denoisers))}."
            )

        image = _to_grayscale_2d(image)
        if reference is not None:
            reference = _to_grayscale_2d(reference)
            if reference.shape != image.shape:
                raise ValueError(
                    f"Reference shape {reference.shape} does not match "
                    f"input shape {image.shape}."
                )

        chosen_parameters = parameters or self._default_parameters(method, image)

        if self.config.optimize and reference is not None and parameters is None:
            candidates = self._parameter_candidates(method, image)
            best_score = float("-inf")
            best_parameters = chosen_parameters

            for candidate in candidates:
                candidate_output = self._run_denoiser(method, image, candidate)
                score = calculate_metrics(
                    reference, candidate_output, self.config.data_range
                )["psnr"]
                if score > best_score:
                    best_score = score
                    best_parameters = candidate

            chosen_parameters = best_parameters
            LOGGER.info(
                "Selected %s parameters using reference PSNR: %s",
                method,
                chosen_parameters,
            )

        started = time.perf_counter()
        output = self._run_denoiser(method, image, chosen_parameters)
        elapsed = time.perf_counter() - started

        metrics = (
            calculate_metrics(reference, output, self.config.data_range)
            if reference is not None
            else {}
        )

        result = DenoisingResult(
            input_name=input_name,
            method=method,
            parameters=chosen_parameters,
            processing_time_seconds=elapsed,
            image_shape=tuple(output.shape),
            metrics=metrics,
        )
        return result, output

    def process_file(
        self,
        input_path: Path,
        methods: Iterable[str],
        reference_path: Path | None = None,
        output_dir: Path | None = None,
    ) -> list[DenoisingResult]:
        """Process one image with one or more methods and save outputs."""
        input_path = Path(input_path)
        target_dir = Path(output_dir) if output_dir else self.config.output_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        image = load_image(input_path)
        reference = load_image(reference_path) if reference_path else None
        results: list[DenoisingResult] = []

        for method in methods:
            try:
                result, denoised = self.process(
                    image=image,
                    method=method,
                    reference=reference,
                    input_name=input_path.name,
                )
                output_path = target_dir / f"{input_path.stem}_{method}.png"
                save_image(denoised, output_path)
                result.output_path = str(output_path)
                results.append(result)
                LOGGER.info(
                    "%s completed in %.3f seconds",
                    method,
                    result.processing_time_seconds,
                )
            except Exception as exc:
                LOGGER.exception("Failed to process %s with %s", input_path, method)
                results.append(
                    DenoisingResult(
                        input_name=input_path.name,
                        method=method,
                        parameters={},
                        processing_time_seconds=0.0,
                        image_shape=tuple(image.shape),
                        error=str(exc),
                    )
                )

        self._save_report(results, target_dir, input_path.name)
        if self.config.save_comparison:
            self._save_comparison(image, results, target_dir, input_path.stem)

        return results

    def process_directory(
        self,
        input_dir: Path,
        methods: Iterable[str],
        reference_dir: Path | None = None,
        output_dir: Path | None = None,
    ) -> list[DenoisingResult]:
        """Process supported images in a directory, optionally recursively."""
        input_dir = Path(input_dir)
        if not input_dir.is_dir():
            raise NotADirectoryError(f"Input directory does not exist: {input_dir}")

        pattern = "**/*" if self.config.recursive else "*"
        files = sorted(
            path
            for path in input_dir.glob(pattern)
            if path.is_file()
            and (
                path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
                or path.suffix.lower() == ".dcm"
            )
        )

        if not files:
            LOGGER.warning("No supported images found in %s", input_dir)
            return []

        all_results: list[DenoisingResult] = []
        for image_path in files:
            reference_path = (
                Path(reference_dir) / image_path.name if reference_dir else None
            )
            if reference_path is not None and not reference_path.is_file():
                LOGGER.warning("Reference image not found: %s", reference_path)
                reference_path = None

            per_image_output = (
                Path(output_dir) / image_path.stem if output_dir else None
            )
            all_results.extend(
                self.process_file(
                    image_path,
                    methods,
                    reference_path=reference_path,
                    output_dir=per_image_output,
                )
            )

        self._save_report(all_results, Path(output_dir or self.config.output_dir), "batch")
        return all_results

    @staticmethod
    def _json_safe(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: MRIDenoisingPipeline._json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [MRIDenoisingPipeline._json_safe(item) for item in value]
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating, float)):
            number = float(value)
            return number if np.isfinite(number) else None
        if isinstance(value, Path):
            return str(value)
        return value

    def _save_report(
        self,
        results: list[DenoisingResult],
        output_dir: Path,
        report_name: str,
    ) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = output_dir / f"{report_name}_report.json"

        payload = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "number_of_results": len(results),
            "results": [asdict(result) for result in results],
        }
        report_path.write_text(
            json.dumps(self._json_safe(payload), indent=2, allow_nan=False),
            encoding="utf-8",
        )
        return report_path

    @staticmethod
    def _save_comparison(
        original: np.ndarray,
        results: list[DenoisingResult],
        output_dir: Path,
        image_stem: str,
    ) -> None:
        successful = [item for item in results if item.error is None and item.output_path]
        if not successful:
            return

        figure, axes = plt.subplots(
            1, len(successful) + 1, figsize=(4 * (len(successful) + 1), 4)
        )
        axes = np.atleast_1d(axes)

        axes[0].imshow(original, cmap="gray", vmin=0, vmax=1)
        axes[0].set_title("Original")
        axes[0].axis("off")

        for axis, result in zip(axes[1:], successful):
            output = load_image(Path(result.output_path))
            axis.imshow(output, cmap="gray", vmin=0, vmax=1)
            metric_text = (
                f"\nPSNR: {result.metrics['psnr']:.2f} dB"
                if "psnr" in result.metrics
                else ""
            )
            axis.set_title(f"{result.method}{metric_text}")
            axis.axis("off")

        figure.tight_layout()
        output_dir.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_dir / f"{image_stem}_comparison.png", dpi=160)
        plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Denoise 2D MRI images and optionally evaluate against a reference."
    )
    parser.add_argument("--input", type=Path, required=True, help="Image file or directory.")
    parser.add_argument(
        "--reference",
        type=Path,
        help="Clean reference image, or matching reference directory for batch input.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=sorted(SUPPORTED_METHODS),
        default=["gaussian", "bilateral", "tv", "wavelet", "nlm"],
    )
    parser.add_argument("--output", type=Path, default=Path("denoising_results"))
    parser.add_argument(
        "--optimize",
        action="store_true",
        help="Search parameters using reference-image PSNR (requires --reference).",
    )
    parser.add_argument("--recursive", action="store_true", help="Search directories recursively.")
    parser.add_argument("--no-comparison", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    configure_logging(logging.DEBUG if args.verbose else logging.INFO)

    if args.optimize and args.reference is None:
        raise SystemExit("--optimize requires --reference.")

    config = PipelineConfig(
        output_dir=args.output,
        optimize=args.optimize,
        recursive=args.recursive,
        save_comparison=not args.no_comparison,
    )
    pipeline = MRIDenoisingPipeline(config)

    if args.input.is_dir():
        results = pipeline.process_directory(
            input_dir=args.input,
            methods=args.methods,
            reference_dir=args.reference,
            output_dir=args.output,
        )
    else:
        if args.reference is not None and args.reference.is_dir():
            raise SystemExit("--reference must be a file when --input is a file.")
        results = pipeline.process_file(
            input_path=args.input,
            methods=args.methods,
            reference_path=args.reference,
            output_dir=args.output,
        )

    print("\nMRI DENOISING SUMMARY")
    print("-" * 100)
    print(f"{'Method':<16} {'Time (s)':>12} {'PSNR (dB)':>12} {'SSIM':>10} {'Status':>12}")
    print("-" * 100)

    for result in results:
        psnr = result.metrics.get("psnr")
        ssim = result.metrics.get("ssim")
        psnr_text = f"{psnr:.2f}" if psnr is not None else "N/A"
        ssim_text = f"{ssim:.4f}" if ssim is not None else "N/A"
        status = "FAILED" if result.error else "OK"
        print(
            f"{result.method:<16} "
            f"{result.processing_time_seconds:>12.3f} "
            f"{psnr_text:>12} "
            f"{ssim_text:>10} "
            f"{status:>12}"
        )
        if result.error:
            print(f"  Error: {result.error}")

    print(f"\nResults saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
'''
path = Path("/mnt/data/mri_denoising_refactored.py")
path.write_text(code, encoding="utf-8")
print(f"Created: {path}")
print(f"Lines: {len(code.splitlines())}")

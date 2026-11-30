"""Real-time face analysis: emotion, gender and age estimation from a webcam.

Controls: press 'q' to quit, 's' to save the current annotated frame.
"""

import logging
import sys
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from time import perf_counter
from typing import List, Optional, Tuple

import cv2
import numpy as np
import tensorflow as tf

logger = logging.getLogger(__name__)

BoundingBox = Tuple[int, int, int, int]  # x, y, width, height

# Assumption: model files are located relative to this script, so the program
# works regardless of the directory it is launched from.
BASE_DIR = Path(__file__).resolve().parent


class ModelType(Enum):
    EMOTION = "emotion"
    AGE = "age"
    GENDER = "gender"


@dataclass(frozen=True)
class ModelSpec:
    """Location and input format of a TFLite model."""

    path: Path
    input_size: Tuple[int, int]  # width, height
    channels: int

    @property
    def input_shape(self) -> Tuple[int, int, int, int]:
        width, height = self.input_size
        return (1, height, width, self.channels)


class Config:
    """Static application settings."""

    CASCADE_PATH = BASE_DIR / "haarcascades_models" / "haarcascade_frontalface_default.xml"

    MODELS = {
        ModelType.EMOTION: ModelSpec(
            BASE_DIR / "emotion_detection_model_100epochs_no_opt.tflite", (48, 48), 1
        ),
        ModelType.AGE: ModelSpec(
            BASE_DIR / "age_detection_model_50epochs_no_opt.tflite", (200, 200), 3
        ),
        ModelType.GENDER: ModelSpec(
            BASE_DIR / "gender_detection_model_50epochs_no_opt.tflite", (200, 200), 3
        ),
    }

    # Assumption: label order matches the class indices used during training.
    EMOTION_LABELS = ("Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise")
    GENDER_LABELS = ("Male", "Female")
    # Assumption: the gender model has one sigmoid output; values >= threshold mean "Female".
    GENDER_THRESHOLD = 0.5

    # Assumption: all models were trained on pixels scaled to [0, 1], and the
    # age and gender models expect BGR channel order (OpenCV's default).
    PIXEL_SCALE = 255.0

    CAMERA_INDEX = 0
    CAMERA_WIDTH = 1280
    CAMERA_HEIGHT = 720
    CAMERA_FPS = 30

    DETECTION_SCALE_FACTOR = 1.1
    DETECTION_MIN_NEIGHBORS = 5
    DETECTION_MIN_SIZE = (30, 30)

    WINDOW_NAME = "Face Analysis Dashboard"
    OUTPUT_DIR = Path.cwd()

    # Colors are in BGR order.
    BOX_COLOR = (0, 255, 255)
    LABEL_BACKGROUND_COLOR = (0, 0, 0)
    LABEL_TEXT_COLOR = (0, 255, 0)
    METRICS_COLOR = (255, 0, 0)

    FONT = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE = 0.6
    FONT_THICKNESS = 2

    FPS_SMOOTHING = 0.9


@dataclass(frozen=True)
class DetectionResult:
    """Analysis result for a single face."""

    emotion: str
    emotion_confidence: float
    gender: str
    age: int
    bbox: BoundingBox


@dataclass(frozen=True)
class FrameAnalysis:
    """Results and timings (in seconds) for a single frame."""

    results: List[DetectionResult]
    detected_faces: int
    detection_time: float
    inference_time: float  # includes face preprocessing
    processing_time: float


class TFLiteModel:
    """Loads one TFLite model and runs inference on it."""

    def __init__(self, spec: ModelSpec) -> None:
        if not spec.path.is_file():
            raise FileNotFoundError(f"Model file not found: {spec.path}")

        self._interpreter = tf.lite.Interpreter(model_path=str(spec.path))
        self._interpreter.allocate_tensors()
        input_details = self._interpreter.get_input_details()[0]

        actual_shape = tuple(int(dim) for dim in input_details["shape"])
        if actual_shape != spec.input_shape:
            raise ValueError(
                f"{spec.path.name}: expected input shape {spec.input_shape}, got {actual_shape}"
            )
        if input_details["dtype"] != np.float32:
            raise ValueError(f"{spec.path.name}: only float32 input models are supported")

        self._input_index = input_details["index"]
        self._output_index = self._interpreter.get_output_details()[0]["index"]
        logger.info("Loaded model: %s", spec.path.name)

    def predict(self, input_data: np.ndarray) -> np.ndarray:
        self._interpreter.set_tensor(self._input_index, input_data)
        self._interpreter.invoke()
        return self._interpreter.get_tensor(self._output_index)


class FaceDetector:
    """Detects faces with a Haar cascade."""

    def __init__(self, cascade_path: Path) -> None:
        if not cascade_path.is_file():
            raise FileNotFoundError(f"Cascade file not found: {cascade_path}")

        self._classifier = cv2.CascadeClassifier(str(cascade_path))
        if self._classifier.empty():
            raise RuntimeError(f"Failed to load Haar cascade: {cascade_path}")

    def detect(self, gray_frame: np.ndarray) -> List[BoundingBox]:
        faces = self._classifier.detectMultiScale(
            gray_frame,
            scaleFactor=Config.DETECTION_SCALE_FACTOR,
            minNeighbors=Config.DETECTION_MIN_NEIGHBORS,
            minSize=Config.DETECTION_MIN_SIZE,
        )
        return [(int(x), int(y), int(w), int(h)) for x, y, w, h in faces]


class FacePreprocessor:
    """Converts a cropped face into a model input tensor."""

    @staticmethod
    def prepare(face: np.ndarray, spec: ModelSpec) -> np.ndarray:
        """Resize and scale a grayscale (1-channel) or BGR (3-channel) crop."""
        if face.size == 0:
            raise ValueError("Empty face image")

        target_width, target_height = spec.input_size
        height, width = face.shape[:2]
        is_shrinking = height > target_height and width > target_width
        interpolation = cv2.INTER_AREA if is_shrinking else cv2.INTER_LINEAR

        resized = cv2.resize(face, spec.input_size, interpolation=interpolation)
        scaled = resized.astype(np.float32) / Config.PIXEL_SCALE
        return scaled.reshape(spec.input_shape)


class FaceAnalyzer:
    """Estimates emotion, gender and age for a single face."""

    def __init__(
        self,
        emotion_model: TFLiteModel,
        age_model: TFLiteModel,
        gender_model: TFLiteModel,
    ) -> None:
        self._emotion_model = emotion_model
        self._age_model = age_model
        self._gender_model = gender_model

    def analyze(
        self, gray_face: np.ndarray, color_face: np.ndarray, bbox: BoundingBox
    ) -> DetectionResult:
        emotion_scores = self._emotion_model.predict(
            FacePreprocessor.prepare(gray_face, Config.MODELS[ModelType.EMOTION])
        )[0]
        gender_score = self._gender_model.predict(
            FacePreprocessor.prepare(color_face, Config.MODELS[ModelType.GENDER])
        )[0][0]
        age_value = self._age_model.predict(
            FacePreprocessor.prepare(color_face, Config.MODELS[ModelType.AGE])
        )[0][0]

        emotion_index = int(np.argmax(emotion_scores))
        return DetectionResult(
            emotion=Config.EMOTION_LABELS[emotion_index],
            emotion_confidence=float(emotion_scores[emotion_index]),
            gender=Config.GENDER_LABELS[int(gender_score >= Config.GENDER_THRESHOLD)],
            # Assumption: the age model regresses age in years.
            age=max(0, round(float(age_value))),
            bbox=bbox,
        )


class FrameProcessor:
    """Runs detection and analysis on a frame and measures the timings."""

    def __init__(self, detector: FaceDetector, analyzer: FaceAnalyzer) -> None:
        self._detector = detector
        self._analyzer = analyzer

    def process(self, frame: np.ndarray) -> FrameAnalysis:
        start = perf_counter()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        detection_start = perf_counter()
        faces = self._detector.detect(gray)
        detection_time = perf_counter() - detection_start

        results: List[DetectionResult] = []
        inference_time = 0.0

        for bbox in faces:
            x, y, w, h = bbox
            top, bottom = max(0, y), min(y + h, frame.shape[0])
            left, right = max(0, x), min(x + w, frame.shape[1])
            if bottom <= top or right <= left:
                continue

            inference_start = perf_counter()
            try:
                results.append(
                    self._analyzer.analyze(
                        gray[top:bottom, left:right], frame[top:bottom, left:right], bbox
                    )
                )
            except (cv2.error, ValueError, RuntimeError):
                # One failed face must not stop the video stream.
                logger.exception("Failed to analyze face at %s", bbox)
            finally:
                inference_time += perf_counter() - inference_start

        return FrameAnalysis(
            results=results,
            detected_faces=len(faces),
            detection_time=detection_time,
            inference_time=inference_time,
            processing_time=perf_counter() - start,
        )


class FpsMeter:
    """Computes an exponentially smoothed frame rate."""

    def __init__(self, smoothing: float) -> None:
        self._smoothing = smoothing
        self._last_tick: Optional[float] = None
        self._fps = 0.0

    def tick(self) -> float:
        now = perf_counter()
        if self._last_tick is not None and now > self._last_tick:
            current_fps = 1.0 / (now - self._last_tick)
            # The first measurement seeds the average, so no initial guess is needed.
            self._fps = (
                current_fps
                if self._fps == 0.0
                else self._smoothing * self._fps + (1 - self._smoothing) * current_fps
            )
        self._last_tick = now
        return self._fps


class Visualizer:
    """Draws analysis results and performance metrics onto a frame."""

    def draw(self, frame: np.ndarray, analysis: FrameAnalysis, fps: float) -> None:
        for result in analysis.results:
            self._draw_face(frame, result)
        self._draw_metrics(frame, analysis, fps)

    def _draw_face(self, frame: np.ndarray, result: DetectionResult) -> None:
        x, y, w, h = result.bbox
        cv2.rectangle(frame, (x, y), (x + w, y + h), Config.BOX_COLOR, 2)

        label = (
            f"{result.emotion} ({result.emotion_confidence:.2f}) | "
            f"{result.gender} | {result.age}y"
        )
        (text_width, text_height), baseline = cv2.getTextSize(
            label, Config.FONT, Config.FONT_SCALE, Config.FONT_THICKNESS
        )
        label_height = text_height + baseline + 4

        # Place the label above the box, or inside it when there is no room above.
        label_top = y - label_height if y >= label_height else y
        label_left = max(0, min(x, frame.shape[1] - text_width))

        cv2.rectangle(
            frame,
            (label_left, label_top),
            (label_left + text_width, label_top + label_height),
            Config.LABEL_BACKGROUND_COLOR,
            cv2.FILLED,
        )
        self._put_text(
            frame, label, (label_left, label_top + text_height + 2), Config.LABEL_TEXT_COLOR
        )

    def _draw_metrics(self, frame: np.ndarray, analysis: FrameAnalysis, fps: float) -> None:
        lines = (
            f"FPS: {fps:.1f}",
            f"Faces: {analysis.detected_faces}",
            f"Detection: {analysis.detection_time * 1000:.1f} ms",
            f"Inference: {analysis.inference_time * 1000:.1f} ms",
            f"Processing: {analysis.processing_time * 1000:.1f} ms",
        )
        for index, line in enumerate(lines):
            self._put_text(frame, line, (10, 30 + index * 25), Config.METRICS_COLOR)

    @staticmethod
    def _put_text(
        frame: np.ndarray, text: str, origin: Tuple[int, int], color: Tuple[int, int, int]
    ) -> None:
        cv2.putText(
            frame, text, origin, Config.FONT, Config.FONT_SCALE, color, Config.FONT_THICKNESS
        )


class Camera:
    """Owns the video capture device."""

    def __init__(self, index: int) -> None:
        self._index = index
        self._capture: Optional[cv2.VideoCapture] = None

    def __enter__(self) -> "Camera":
        capture = cv2.VideoCapture(self._index)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Cannot open camera {self._index}")

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, Config.CAMERA_WIDTH)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.CAMERA_HEIGHT)
        capture.set(cv2.CAP_PROP_FPS, Config.CAMERA_FPS)
        logger.info(
            "Camera resolution: %dx%d",
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        self._capture = capture
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def read(self) -> np.ndarray:
        if self._capture is None:
            raise RuntimeError("Camera is not open")
        success, frame = self._capture.read()
        if not success:
            raise RuntimeError("Failed to capture frame")
        return frame


class FrameSaver:
    """Writes frames to disk."""

    def __init__(self, output_dir: Path) -> None:
        self._output_dir = output_dir

    def save(self, frame: np.ndarray) -> None:
        # Microseconds prevent files saved within the same second from being overwritten.
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path = self._output_dir / f"face_analysis_{timestamp}.jpg"
        if cv2.imwrite(str(path), frame):
            logger.info("Frame saved: %s", path)
        else:
            logger.error("Could not save frame: %s", path)


class Application:
    """Coordinates the capture, processing and display loop."""

    def __init__(
        self,
        camera: Camera,
        processor: FrameProcessor,
        visualizer: Visualizer,
        fps_meter: FpsMeter,
        saver: FrameSaver,
    ) -> None:
        self._camera = camera
        self._processor = processor
        self._visualizer = visualizer
        self._fps_meter = fps_meter
        self._saver = saver

    def run(self) -> None:
        try:
            with self._camera as camera:
                logger.info("Started. Press 'q' to quit, 's' to save the frame.")
                while True:
                    frame = camera.read()
                    analysis = self._processor.process(frame)
                    self._visualizer.draw(frame, analysis, self._fps_meter.tick())
                    cv2.imshow(Config.WINDOW_NAME, frame)

                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if key == ord("s"):
                        self._saver.save(frame)
        finally:
            cv2.destroyAllWindows()
            logger.info("Resources released")


def build_application() -> Application:
    """Create and connect all application components."""
    models = {model_type: TFLiteModel(spec) for model_type, spec in Config.MODELS.items()}
    analyzer = FaceAnalyzer(
        emotion_model=models[ModelType.EMOTION],
        age_model=models[ModelType.AGE],
        gender_model=models[ModelType.GENDER],
    )
    return Application(
        camera=Camera(Config.CAMERA_INDEX),
        processor=FrameProcessor(FaceDetector(Config.CASCADE_PATH), analyzer),
        visualizer=Visualizer(),
        fps_meter=FpsMeter(Config.FPS_SMOOTHING),
        saver=FrameSaver(Config.OUTPUT_DIR),
    )


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    try:
        build_application().run()
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception:
        logger.exception("Face analyzer stopped because of an error")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

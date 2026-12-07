#!/usr/bin/env python3
"""Low-latency RTSP licence plate pipeline with staged processing.

This script improves on the legacy `rtsp_plate_pipeline.py` by splitting the work
into three asynchronous stages:

1. Frame ingestion (producer thread) keeps reading from the RTSP socket and
   pushes frames into a bounded queue while shedding frames when the detector is
   busy, avoiding unbounded latency build-up.
2. Detection & tracking (main thread) pulls frames from the queue, runs the
   YOLOv11 model on the GPU, maintains lightweight IOU-based tracks, and decides
   when to trigger OCR for a track.
3. OCR (worker thread) consumes cropped plate images in-memory and returns text
   results without hitting the filesystem for intermediate crops. Only
   committed plates are written to disk, keeping IO minimal under heavy load.
"""
from __future__ import annotations

import argparse
import json
import queue
import re
import signal
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Protocol, Tuple
from urllib.parse import urlsplit

import cv2
import numpy as np
from PIL import Image
from difflib import SequenceMatcher
from gstreamer_capture import GStreamerAppSinkCapture, gstreamer_runtime_available

try:
    from ultralytics import YOLO  # type: ignore
except ModuleNotFoundError as exc:
    raise SystemExit("[error] Missing dependency: install 'ultralytics'.") from exc

try:
    from fast_plate_ocr import LicensePlateRecognizer
except ModuleNotFoundError as exc:
    raise SystemExit(
        "[error] Missing dependency: install fast-plate-ocr, e.g. \n"
        "    pip install fast-plate-ocr[onnx]'"
    ) from exc

try:
    import torch
    TORCH_AVAILABLE = True
except ModuleNotFoundError:
    TORCH_AVAILABLE = False

# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURATION BLOCK - Edit these values to customize behavior
# ═══════════════════════════════════════════════════════════════════════════

class Config:
    """Centralized configuration for the license plate detection pipeline."""

    # --- Model & Detection Settings ---
    DETECTOR_WEIGHTS = Path("detector_weights/license-plate-finetune-v1x.pt")
    DETECTION_CONFIDENCE = 0.6          # YOLO detection confidence threshold
    MIN_DETECTION_CONF_FOR_OCR = 0.6   # Minimum confidence to process for OCR
    MIN_PLATE_AREA = 35 * 20            # Minimum pixel area for valid plates
    DEVICE = "auto"                     # Device: auto/cpu/cuda/mps

    # --- OCR Settings ---
    OCR_MODEL = "cct-xs-v1-global-model"
    OCR_PROVIDERS = None                # None=auto, or list like ["CUDAExecutionProvider", "CPUExecutionProvider"]
    MIN_OCR_CHARS = 5                   # Minimum characters in valid OCR result
    MIN_OCR_CONFIDENCE = 0.55           # Minimum OCR confidence to accept result
    MAX_OCR_ATTEMPTS = 3                # Max OCR attempts per track
    OCR_WORKERS = 2                     # Number of parallel OCR worker threads
    OCR_TASK_QUEUE_SIZE = 32            # Max OCR tasks buffered

    # --- Tracking Settings ---
    MIN_TRACK_FRAMES = 1                # Minimum frames before triggering OCR
    IOU_THRESHOLD = 0.1                 # IOU threshold for track matching
    MAX_TRACK_GAP = 20                  # Max frames gap before track is considered stale

    # --- Frame Processing Settings ---
    FRAME_STRIDE = 1                    # Let latest-frame dropping control sampling
    FRAME_QUEUE_SIZE = 1                 # Process the newest frame, not a stale backlog
    FRAME_QUEUE_TIMEOUT = 0.15          # Timeout for frame queue operations
    DROP_OLDEST_FRAME = True            # Keep recent frames when inference is slower
    INFERENCE_SIZE = 640                # Ultralytics default; preserve plate detail
    CPU_INFERENCE_THREADS = 6            # Leave CPU capacity for video decode and OCR

    # --- RTSP/Streaming Settings ---
    USE_GSTREAMER = True               # Use GStreamer pipeline for RTSP
    GSTREAMER_LATENCY = 200             # GStreamer latency in milliseconds

    # --- Output Settings ---
    OUTPUT_DIR = Path("output/rtsp")
    MAX_PLATES = 0                      # Stop after N plates (0=unlimited)
    DUPLICATE_TIME_THRESHOLD = 20.0     # Seconds before same plate allowed again
    SKIP_VALIDATION = False             # Skip Swiss plate format validation
    VERBOSE = False                     # Verbose logging

    # --- Internal Timeouts ---
    OCR_QUEUE_TIMEOUT = 1.5            # Timeout for OCR queue operations

# Create global config instance
CONFIG = Config()


def is_rtsp_stream(stream_url: str) -> bool:
    return urlsplit(stream_url).scheme.lower() in {"rtsp", "rtsps"}


def stream_display_name(stream_url: str) -> str:
    """Return a log-safe source label without credentials or local directories."""
    if stream_url.isdecimal():
        return f"webcam {stream_url}"
    parsed = urlsplit(stream_url)
    if parsed.scheme.lower() in {"rtsp", "rtsps"}:
        return f"{parsed.scheme.lower()}://<redacted>"
    if parsed.scheme and not (len(parsed.scheme) == 1 and stream_url[1:2] == ":"):
        return f"{parsed.scheme.lower()}://<redacted>"
    return Path(stream_url).name or "local video"

# ═══════════════════════════════════════════════════════════════════════════
# END CONFIGURATION BLOCK
# ═══════════════════════════════════════════════════════════════════════════

SWISS_CANTONS = {
    "AG",
    "AI",
    "AR",
    "BE",
    "BL",
    "BS",
    "FR",
    "GE",
    "GL",
    "GR",
    "JU",
    "LU",
    "NE",
    "NW",
    "OW",
    "SG",
    "SH",
    "SO",
    "SZ",
    "TG",
    "TI",
    "UR",
    "VD",
    "VS",
    "ZG",
    "ZH",
}

# --- Data containers -------------------------------------------------------


@dataclass
class FramePacket:
    frame_index: int
    timestamp: float
    image: np.ndarray


@dataclass
class PlateRecord:
    plate_id: str
    text: str
    ocr_confidence: Optional[float]
    detection_confidence: float
    frame_index: int
    timestamp: float
    crop_path: Path


@dataclass
class PendingTrack:
    tracker_id: int
    first_seen_frame: int
    last_seen_frame: int
    last_seen_timestamp: float
    best_confidence: float
    best_bbox: Tuple[int, int, int, int]
    current_bbox: Tuple[int, int, int, int]
    frames_seen: int = 0
    best_crop: Optional[np.ndarray] = None
    best_frame: Optional[np.ndarray] = None
    best_frame_index: Optional[int] = None
    best_timestamp: Optional[float] = None
    ocr_attempts: int = 0
    ocr_in_flight: bool = False
    last_ocr_frame_index: Optional[int] = None
    ocr_status: str = "Plate detected"
    ocr_error: Optional[str] = None
    ocr_results: List[Tuple[str, Optional[float]]] = field(default_factory=list)
    ocr_observations: List[OCRResult] = field(default_factory=list)
    recognized_crop: Optional[np.ndarray] = None
    recognized_frame_index: Optional[int] = None
    recognized_timestamp: Optional[float] = None
    recognized_detection_confidence: Optional[float] = None
    ocr_text: str = ""
    ocr_confidence: Optional[float] = None
    committed: bool = False
    finalized: bool = False


@dataclass
class OCRTask:
    tracker_id: int
    frame_index: int
    timestamp: float
    detection_confidence: float
    crop_bgr: np.ndarray


@dataclass
class OCRResult:
    tracker_id: int
    frame_index: int
    timestamp: float
    detection_confidence: float
    text: str
    confidence: Optional[float]
    crop_bgr: np.ndarray
    error: Optional[str] = None
    elapsed_seconds: float = 0.0


# --- Utility functions -----------------------------------------------------


def sanitise_text(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"[^0-9A-Za-z]", "", text)


def bbox_area(bbox: Tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = bbox
    return max(0, x2 - x1) * max(0, y2 - y1)


def compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    if inter_area == 0:
        return 0.0
    area_a = bbox_area(box_a)
    area_b = bbox_area(box_b)
    union = area_a + area_b - inter_area
    return inter_area / union if union else 0.0


def is_valid_swiss_plate(text: str, strict_canton: bool = True) -> bool:
    if not text or len(text) < 5:
        return False
    clean = text.replace(" ", "").upper()
    if not (len(clean) >= 5 and clean[:2].isalpha()):
        return False
    canton_code = clean[:2]
    if strict_canton and canton_code not in SWISS_CANTONS:
        return False
    remaining = clean[2:]
    digit_count = sum(c.isdigit() for c in remaining)
    if digit_count < 3 or digit_count > 6:
        return False
    if len(remaining) - digit_count > 1:
        return False
    return True


def vote_best_ocr_result(results: Iterable[Tuple[str, Optional[float]]]) -> Tuple[str, Optional[float]]:
    valid = [(text, conf) for text, conf in results if text and len(text) >= CONFIG.MIN_OCR_CHARS]
    if not valid:
        return "", None
    counts = Counter(text for text, _ in valid)
    most_common = counts.most_common(1)[0]
    if most_common[1] > 1:
        best_candidates = [(text, conf) for text, conf in valid if text == most_common[0]]
        return max(best_candidates, key=lambda item: item[1] or 0.0)
    return max(valid, key=lambda item: item[1] or 0.0)


def is_duplicate_text(candidate: str, records: List[PlateRecord], current_timestamp: float, min_time_diff: float) -> Tuple[bool, Optional[float]]:
    if not candidate:
        return False, None
    for record in records:
        if not record.text:
            continue
        if candidate == record.text:
            same = True
        else:
            similarity = SequenceMatcher(None, candidate, record.text).ratio()
            same = similarity >= 0.90
        if same:
            delta = abs(current_timestamp - record.timestamp)
            if delta < min_time_diff:
                return True, delta
    return False, None


def recognition_rejection_reason(
    track: PendingTrack,
    records: List[PlateRecord],
    current_timestamp: float,
) -> Optional[str]:
    if not track.ocr_text or len(track.ocr_text) < CONFIG.MIN_OCR_CHARS:
        return "OCR returned no usable text"
    if (
        track.ocr_confidence is not None
        and track.ocr_confidence < CONFIG.MIN_OCR_CONFIDENCE
    ):
        return (
            f"OCR confidence {track.ocr_confidence:.3f} is below "
            f"{CONFIG.MIN_OCR_CONFIDENCE:.3f}"
        )
    if not CONFIG.SKIP_VALIDATION and not is_valid_swiss_plate(
        track.ocr_text, strict_canton=True
    ):
        return "Swiss plate format validation failed"
    is_duplicate, delta = is_duplicate_text(
        track.ocr_text,
        records,
        current_timestamp,
        CONFIG.DUPLICATE_TIME_THRESHOLD,
    )
    if is_duplicate:
        delta_text = f"{delta:.1f}s" if delta is not None else "unknown time"
        return f"duplicate recognition suppressed ({delta_text})"
    if track.recognized_crop is None and track.best_crop is None:
        return "no plate crop available"
    return None


def parse_ocr_payload(payload) -> Tuple[str, Optional[float]]:
    if payload is None:
        return "", None
    if isinstance(payload, str):
        return sanitise_text(payload.strip()), None
    if isinstance(payload, tuple) and len(payload) == 2:
        predictions, confidence_values = payload
        if isinstance(predictions, (list, tuple)) and predictions:
            raw_text = predictions[0]
            if isinstance(raw_text, str):
                confidence = None
                try:
                    scores = np.asarray(confidence_values, dtype=float)
                    if scores.ndim > 1:
                        scores = scores[0]
                    character_count = len(raw_text)
                    if character_count and scores.size >= character_count:
                        confidence = float(np.mean(scores[:character_count]))
                except (TypeError, ValueError):
                    confidence = None
                return sanitise_text(raw_text.strip()), confidence
        if isinstance(predictions, str) and isinstance(confidence_values, (int, float)):
            return sanitise_text(predictions.strip()), float(confidence_values)
    if isinstance(payload, dict):
        text_val = ""
        for key in ("text", "prediction", "plate", "license_plate", "characters"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                text_val = value.strip()
                break
        score_val: Optional[float] = None
        for key in ("score", "confidence", "prob", "probability"):
            value = payload.get(key)
            if isinstance(value, (int, float)):
                score_val = float(value)
                break
        return sanitise_text(text_val), score_val
    if isinstance(payload, (list, tuple)):
        for entry in payload:
            text_val, score_val = parse_ocr_payload(entry)
            if text_val:
                return text_val, score_val
        return "", None
    if hasattr(payload, "text") and isinstance(getattr(payload, "text"), str):
        text_val = getattr(payload, "text").strip()
        score_val = None
        if hasattr(payload, "score") and isinstance(getattr(payload, "score"), (int, float)):
            score_val = float(getattr(payload, "score"))
        return sanitise_text(text_val), score_val
    return sanitise_text(str(payload)), None


# --- OCR worker ------------------------------------------------------------


class OcrWorker(threading.Thread):
    """Dedicated OCR worker thread processing crops from a queue."""

    def __init__(
        self,
        name: str,
        recognizer: LicensePlateRecognizer,
        task_queue: "queue.Queue[OCRTask]",
        result_queue: "queue.Queue[OCRResult]",
        stop_event: threading.Event,
        diagnostics: bool = False,
    ) -> None:
        super().__init__(name=name, daemon=True)
        self._recognizer = recognizer
        self._task_queue = task_queue
        self._result_queue = result_queue
        self._stop_event = stop_event
        self._diagnostics = diagnostics
        self._timing_lock = threading.Lock()
        self._total_ocr_seconds = 0.0
        self._ocr_result_count = 0

    def run(self) -> None:
        while not self._stop_event.is_set() or not self._task_queue.empty():
            try:
                task = self._task_queue.get(timeout=CONFIG.OCR_QUEUE_TIMEOUT)
            except queue.Empty:
                continue
            if task is None:  # type: ignore[comparison-overlap]
                # Sentinel for shutdown
                break
            error = None
            started = time.perf_counter()
            try:
                text, conf = self._recognise(task.crop_bgr)
            except Exception as exc:
                text, conf = "", None
                error = str(exc)
                print(
                    f"[error] OCR failed for track={task.tracker_id} "
                    f"frame={task.frame_index}: {error}",
                    file=sys.stderr,
                )
            elapsed = time.perf_counter() - started
            with self._timing_lock:
                self._total_ocr_seconds += elapsed
                self._ocr_result_count += 1
            result = OCRResult(
                tracker_id=task.tracker_id,
                frame_index=task.frame_index,
                timestamp=task.timestamp,
                detection_confidence=task.detection_confidence,
                text=text,
                confidence=conf,
                crop_bgr=task.crop_bgr,
                error=error,
                elapsed_seconds=elapsed,
            )
            self._result_queue.put(result)
            if self._diagnostics:
                confidence = f"{conf:.3f}" if conf is not None else "unavailable"
                height, width = task.crop_bgr.shape[:2]
                print(
                    f"[ocr] track={task.tracker_id} frame={task.frame_index} "
                    f"crop={width}x{height} text={text or '<empty>'!r} "
                    f"confidence={confidence} elapsed={elapsed:.3f}s "
                    f"error={error or 'none'}"
                )

    @property
    def average_ocr_seconds(self) -> float:
        with self._timing_lock:
            if not self._ocr_result_count:
                return 0.0
            return self._total_ocr_seconds / self._ocr_result_count

    @property
    def ocr_result_count(self) -> int:
        with self._timing_lock:
            return self._ocr_result_count

    def _recognise(self, crop_bgr: np.ndarray) -> Tuple[str, Optional[float]]:
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        payload = self._recognizer.run(crop_rgb, return_confidence=True)
        return parse_ocr_payload(payload)


# --- Frame ingest ----------------------------------------------------------


class CaptureBackend(Protocol):
    def isOpened(self) -> bool: ...

    def read(self) -> Tuple[bool, Optional[np.ndarray]]: ...

    def release(self) -> None: ...


class FrameGrabber(threading.Thread):
    """Capture frames from a file, webcam, or RTSP source."""

    def __init__(
        self,
        stream_url: str,
        frame_queue: "queue.Queue[FramePacket]",
        frame_stride: int,
        drop_oldest: bool,
        stop_event: threading.Event,
        use_gstreamer: bool = False,
        gstreamer_latency: int = 200,
        verbose: bool = False,
    ) -> None:
        super().__init__(name="frame-grabber", daemon=True)
        self._stream_url = stream_url
        self._queue = frame_queue
        self._stride = max(1, frame_stride)
        self._drop_oldest = drop_oldest
        self._stop_event = stop_event
        self._use_gstreamer = use_gstreamer
        self._gstreamer_latency = gstreamer_latency
        self._verbose = verbose
        self._capture: Optional[CaptureBackend] = None
        self._start_monotonic = 0.0
        self.finished_event = threading.Event()
        self.status_message = "Opening source"
        self.error_message: Optional[str] = None
        self.frame_index = 0
        self.captured_frames = 0
        self.dropped_frames = 0
        self.finished_monotonic = 0.0

    def run(self) -> None:
        self._start_monotonic = time.monotonic()
        source_name = stream_display_name(self._stream_url)
        webcam_source = self._stream_url.isdecimal()
        rtsp_source = is_rtsp_stream(self._stream_url)
        local_file = not webcam_source and not rtsp_source

        if local_file and not Path(self._stream_url).is_file():
            self.status_message = f"Video file not found: {source_name}"
            self.error_message = self.status_message
            print(f"[error] {self.status_message}", file=sys.stderr)
            self.finished_event.set()
            return

        retry_delay = 0.5
        try:
            while not self._stop_event.is_set():
                self.status_message = f"Connecting to {source_name}"
                try:
                    self._capture = self._open_capture()
                except (RuntimeError, ValueError, cv2.error) as exc:
                    self.status_message = str(exc)
                    self.error_message = self.status_message
                    print(f"[error] {self.status_message}", file=sys.stderr)
                    return

                if self._capture is None or not self._capture.isOpened():
                    if self._capture is not None:
                        self._capture.release()
                        self._capture = None
                    if local_file:
                        self.status_message = f"Could not open video file: {source_name}"
                        self.error_message = self.status_message
                        print(f"[error] {self.status_message}", file=sys.stderr)
                        return
                    self.status_message = f"Could not open {source_name}; retrying"
                    print(
                        f"[warn] {self.status_message} in {retry_delay:.1f}s",
                        file=sys.stderr,
                    )
                    if self._stop_event.wait(retry_delay):
                        return
                    retry_delay = min(retry_delay * 2, 8.0)
                    continue

                retry_delay = 0.5
                self.status_message = f"Connected to {source_name}"
                print(f"[info] {self.status_message}")
                reached_end_of_file = False
                frame_interval = 0.0
                if local_file:
                    get_capture_property = getattr(self._capture, "get", None)
                    if callable(get_capture_property):
                        source_fps = float(get_capture_property(cv2.CAP_PROP_FPS))
                        if np.isfinite(source_fps) and source_fps > 0:
                            frame_interval = 1.0 / source_fps
                next_frame_deadline = time.monotonic()

                while not self._stop_event.is_set():
                    if frame_interval:
                        wait_seconds = next_frame_deadline - time.monotonic()
                        if wait_seconds > 0 and self._stop_event.wait(wait_seconds):
                            break
                    ok, frame = self._capture.read()
                    if not ok or frame is None:
                        if local_file:
                            reached_end_of_file = True
                            self.status_message = f"Video playback complete: {source_name}"
                            print(f"[info] {self.status_message}")
                        else:
                            capture_error = getattr(self._capture, "last_error", None)
                            self.status_message = (
                                capture_error
                                or f"Stream interrupted; reconnecting to {source_name}"
                            )
                            self.error_message = capture_error
                            print(f"[warn] {self.status_message}", file=sys.stderr)
                        break

                    if frame_interval:
                        next_frame_deadline += frame_interval
                        now = time.monotonic()
                        if next_frame_deadline < now:
                            next_frame_deadline = now

                    self.frame_index += 1
                    self.captured_frames += 1
                    if self._stride > 1 and (self.frame_index % self._stride) != 0:
                        continue
                    timestamp = time.monotonic() - self._start_monotonic
                    packet = FramePacket(
                        frame_index=self.frame_index,
                        timestamp=timestamp,
                        image=frame,
                    )
                    if self._drop_oldest:
                        try:
                            self._queue.put_nowait(packet)
                        except queue.Full:
                            try:
                                self._queue.get_nowait()
                            except queue.Empty:
                                continue
                            try:
                                self._queue.put_nowait(packet)
                            except queue.Full:
                                self.dropped_frames += 1
                            else:
                                self.dropped_frames += 1
                    else:
                        try:
                            self._queue.put(packet, timeout=CONFIG.FRAME_QUEUE_TIMEOUT)
                        except queue.Full:
                            self.dropped_frames += 1
                            if self._verbose:
                                print(
                                    f"[drop] queue full, skipping frame "
                                    f"{packet.frame_index}"
                                )

                self._capture.release()
                self._capture = None
                if reached_end_of_file or self._stop_event.is_set():
                    return
                self.status_message = f"Reconnecting to {source_name}"
                if self._stop_event.wait(retry_delay):
                    return
                retry_delay = min(retry_delay * 2, 8.0)
        finally:
            if self._capture is not None:
                self._capture.release()
                self._capture = None
            self.finished_monotonic = time.monotonic()
            self.finished_event.set()

    @property
    def average_capture_fps(self) -> float:
        if not self._start_monotonic:
            return 0.0
        end_time = self.finished_monotonic or time.monotonic()
        elapsed = end_time - self._start_monotonic
        return self.captured_frames / elapsed if elapsed > 0 else 0.0

    def _open_capture(self) -> Optional[CaptureBackend]:
        if is_rtsp_stream(self._stream_url):
            if not self._use_gstreamer:
                return cv2.VideoCapture(self._stream_url, cv2.CAP_FFMPEG)
            pipeline = self._build_gstreamer_pipeline(self._stream_url, self._gstreamer_latency)
            return GStreamerAppSinkCapture(pipeline, "plate_sink")

        if self._stream_url.isdecimal():
            cap = cv2.VideoCapture(int(self._stream_url), cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(self._stream_url, cv2.CAP_FFMPEG)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    @staticmethod
    def _build_gstreamer_pipeline(url: str, latency_ms: int) -> str:
        escaped_url = url.replace("\\", "\\\\").replace('"', '\\"')
        return (
            f'rtspsrc location="{escaped_url}" latency={latency_ms} protocols=tcp ! '
            "rtph264depay ! h264parse ! avdec_h264 ! videoconvert ! "
            "video/x-raw,format=BGRx ! "
            "appsink name=plate_sink max-buffers=1 drop=true sync=false wait-on-eos=false"
        )


# --- CLI parsing -----------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Low-latency license plate detection from video, webcam, or RTSP",
        epilog="Edit the CONFIG block in the script to customize detection parameters."
    )
    parser.add_argument(
        "--stream",
        type=str,
        required=True,
        help="RTSP URL, local video path, or webcam index (for example: 0)",
    )
    parser.add_argument("--debug", action="store_true", help="Debug logging (includes skipped detections)")
    return parser.parse_args()


# --- Device & recognizer helpers ------------------------------------------


def detect_device(requested_device: str = "auto") -> Tuple[str, List[str]]:
    if requested_device == "cpu":
        return "cpu", ["CPUExecutionProvider"]
    if TORCH_AVAILABLE:
        if requested_device == "cuda" or (requested_device == "auto" and torch.cuda.is_available()):
            return "cuda", ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
        if requested_device == "mps" or (requested_device == "auto" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            return "mps", ["CPUExecutionProvider"]
    return "cpu", ["CPUExecutionProvider"]


def configure_cpu_inference_threads(device: str) -> None:
    if device != "cpu" or not TORCH_AVAILABLE:
        return
    if CONFIG.CPU_INFERENCE_THREADS < 1:
        raise ValueError("CPU_INFERENCE_THREADS must be at least 1.")
    torch.set_num_threads(CONFIG.CPU_INFERENCE_THREADS)


def ensure_weights_path(path: Path) -> Path:
    if path.exists():
        return path
    name = path.name
    if name.startswith("yolov11") and name.endswith("-license-plate.pt"):
        variant = name[len("yolov11"): len("yolov11") + 1]
        alt = Path("detector_weights") / f"license-plate-finetune-v1{variant}.pt"
        if alt.exists():
            return alt
    return path


# --- Detection pipeline ----------------------------------------------------


def process_frames(
    detector: YOLO,
    recognizer: LicensePlateRecognizer,
    frame_queue: "queue.Queue[FramePacket]",
    ocr_task_queue: "queue.Queue[OCRTask]",
    ocr_result_queue: "queue.Queue[OCRResult]",
    args: argparse.Namespace,
    stop_event: threading.Event,
    source_finished_event: Optional[threading.Event] = None,
    frame_grabber: Optional[FrameGrabber] = None,
    ocr_workers: Optional[List[OcrWorker]] = None,
) -> List[PlateRecord]:
    pending_tracks: Dict[int, PendingTrack] = {}
    committed_records: List[PlateRecord] = []
    rejection_stats = {
        "ocr_failed": 0,
        "ocr_confidence_low": 0,
        "invalid_format": 0,
        "duplicate": 0,
        "total_tracks": 0,
        "stale_tracks": 0,
    }
    crops_dir = CONFIG.OUTPUT_DIR / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    # Use configured min detection confidence for OCR
    min_detection_conf = CONFIG.MIN_DETECTION_CONF_FOR_OCR

    next_track_id = 1
    last_cleanup_frame = 0

    fps_report_interval = 10.0
    processing_started = time.monotonic()
    last_fps_report_time = time.monotonic()
    frames_since_report = 0
    total_processed_frames = 0
    last_capture_count = 0
    inference_seconds = 0.0
    inference_count = 0
    total_inference_seconds = 0.0
    total_inference_count = 0

    while not stop_event.is_set():
        try:
            packet = frame_queue.get(timeout=0.2)
        except queue.Empty:
            if stop_event.is_set():
                break
            # Still check OCR results while waiting
            _drain_ocr_results(pending_tracks, ocr_result_queue, args, rejection_stats, committed_records, crops_dir, stop_event)
            if (
                source_finished_event is not None
                and source_finished_event.is_set()
                and frame_queue.empty()
                and ocr_task_queue.empty()
                and not any(track.ocr_in_flight for track in pending_tracks.values())
            ):
                break
            continue

        frame = packet.image
        frames_since_report += 1
        total_processed_frames += 1

        current_time = time.monotonic()
        if current_time - last_fps_report_time >= fps_report_interval:
            elapsed = current_time - last_fps_report_time
            captured = (
                frame_grabber.captured_frames
                if frame_grabber is not None
                else packet.frame_index
            )
            stream_fps = max(0, captured - last_capture_count) / elapsed if elapsed > 0 else 0.0
            processing_fps = frames_since_report / elapsed if elapsed > 0 else 0.0
            average_inference = (
                total_inference_seconds / total_inference_count
                if total_inference_count
                else 0.0
            )
            completed_ocr = (
                sum(worker.ocr_result_count for worker in ocr_workers)
                if ocr_workers
                else 0
            )
            total_ocr_seconds = (
                sum(
                    worker.average_ocr_seconds * worker.ocr_result_count
                    for worker in ocr_workers
                )
                if ocr_workers
                else 0.0
            )
            average_ocr = total_ocr_seconds / completed_ocr if completed_ocr else 0.0
            print(
                f"[perf] capture={stream_fps:.1f}fps process={processing_fps:.1f}fps "
                f"YOLO_avg={average_inference:.3f}s OCR_avg={average_ocr:.3f}s "
                f"queue={frame_queue.qsize()} dropped="
                f"{frame_grabber.dropped_frames if frame_grabber else 'n/a'} "
                f"plates={len(committed_records)}"
            )
            last_fps_report_time = current_time
            frames_since_report = 0
            last_capture_count = captured
            inference_seconds = 0.0
            inference_count = 0
        inference_started = time.perf_counter()
        results = detector.predict(
            source=frame,
            conf=CONFIG.DETECTION_CONFIDENCE,
            imgsz=CONFIG.INFERENCE_SIZE,
            verbose=False,
        )
        inference_elapsed = time.perf_counter() - inference_started
        inference_seconds += inference_elapsed
        inference_count += 1
        total_inference_seconds += inference_elapsed
        total_inference_count += 1
        if not results:
            _drain_ocr_results(pending_tracks, ocr_result_queue, args, rejection_stats, committed_records, crops_dir, stop_event)
            continue

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or boxes.shape[0] == 0:
            _drain_ocr_results(pending_tracks, ocr_result_queue, args, rejection_stats, committed_records, crops_dir, stop_event)
            continue

        xyxy = boxes.xyxy.cpu().tolist()
        confs = boxes.conf.cpu().tolist() if getattr(boxes, "conf", None) is not None else [0.0] * len(xyxy)

        if args.debug and len(xyxy) > 0:
            print(f"[detect] frame={packet.frame_index} detections={len(xyxy)} confidences={[f'{c:.3f}' for c in confs]}")

        for det_bbox, det_conf in zip(xyxy, confs):
            x1, y1, x2, y2 = det_bbox
            left = max(0, int(round(x1)))
            top = max(0, int(round(y1)))
            right = min(frame.shape[1], int(round(x2)))
            bottom = min(frame.shape[0], int(round(y2)))
            if left >= right or top >= bottom:
                continue
            cleaned_bbox = (left, top, right, bottom)
            area = bbox_area(cleaned_bbox)
            if area < CONFIG.MIN_PLATE_AREA or det_conf < min_detection_conf:
                if args.debug:
                    reason = "area" if area < CONFIG.MIN_PLATE_AREA else "confidence"
                    print(f"[skip] frame={packet.frame_index} reason={reason} conf={det_conf:.3f} bbox={cleaned_bbox}")
                continue

            best_track_id = None
            best_iou = 0.0
            for track_id, track in pending_tracks.items():
                if track.committed or track.finalized:
                    continue
                iou_val = compute_iou(cleaned_bbox, track.current_bbox)
                if iou_val > best_iou and iou_val >= CONFIG.IOU_THRESHOLD:
                    best_iou = iou_val
                    best_track_id = track_id

            if best_track_id is None:
                track_id = next_track_id
                next_track_id += 1
                rejection_stats["total_tracks"] += 1
                pending_tracks[track_id] = PendingTrack(
                    tracker_id=track_id,
                    first_seen_frame=packet.frame_index,
                    last_seen_frame=packet.frame_index,
                    last_seen_timestamp=packet.timestamp,
                    best_confidence=float(det_conf),
                    best_bbox=cleaned_bbox,
                    current_bbox=cleaned_bbox,
                    frames_seen=1,
                )
                track = pending_tracks[track_id]
            else:
                track = pending_tracks[best_track_id]
                track.last_seen_frame = packet.frame_index
                track.last_seen_timestamp = packet.timestamp
                track.current_bbox = cleaned_bbox
                track.frames_seen += 1
                if det_conf > track.best_confidence:
                    track.best_confidence = float(det_conf)
                    track.best_bbox = cleaned_bbox

            if track.committed or track.finalized:
                continue

            crop = frame[top:bottom, left:right]
            if crop.size == 0:
                continue
            if track.best_crop is None or det_conf >= track.best_confidence:
                track.best_crop = crop
                track.best_frame_index = packet.frame_index
                track.best_timestamp = packet.timestamp

            if track.frames_seen < CONFIG.MIN_TRACK_FRAMES:
                continue

            if (
                track.ocr_attempts >= CONFIG.MAX_OCR_ATTEMPTS
                or track.ocr_in_flight
                or track.best_frame_index == track.last_ocr_frame_index
            ):
                continue

            if track.best_crop is not None:
                task = OCRTask(
                    tracker_id=track.tracker_id,
                    frame_index=track.best_frame_index or packet.frame_index,
                    timestamp=(
                        track.best_timestamp
                        if track.best_timestamp is not None
                        else packet.timestamp
                    ),
                    detection_confidence=track.best_confidence,
                    crop_bgr=track.best_crop.copy(),
                )
                try:
                    ocr_task_queue.put(task, timeout=CONFIG.OCR_QUEUE_TIMEOUT)
                    track.ocr_attempts += 1
                    track.ocr_in_flight = True
                    track.last_ocr_frame_index = task.frame_index
                    track.ocr_status = "OCR processing"
                    if args.debug:
                        print(
                            f"[crop] track={track.tracker_id} frame={task.frame_index} "
                            f"bbox={track.best_bbox} shape="
                            f"{task.crop_bgr.shape[1]}x{task.crop_bgr.shape[0]} "
                            f"det_conf={track.best_confidence:.3f} "
                            f"ocr_attempt={track.ocr_attempts}"
                        )
                except queue.Full:
                    if CONFIG.VERBOSE or args.debug:
                        print(f"[warn] OCR queue full, skipping OCR for track {track.tracker_id}")

        _drain_ocr_results(pending_tracks, ocr_result_queue, args, rejection_stats, committed_records, crops_dir, stop_event)

        if packet.frame_index - last_cleanup_frame >= CONFIG.MAX_TRACK_GAP:
            _cleanup_stale_tracks(
                pending_tracks,
                packet.frame_index,
                args,
                rejection_stats,
                committed_records,
                crops_dir,
            )
            last_cleanup_frame = packet.frame_index

        if CONFIG.MAX_PLATES and len(committed_records) >= CONFIG.MAX_PLATES:
            print(f"[info] Reached plate limit ({CONFIG.MAX_PLATES}), stopping.")
            stop_event.set()
            break

    # Final drain before exiting
    _drain_ocr_results(pending_tracks, ocr_result_queue, args, rejection_stats, committed_records, crops_dir, stop_event)
    _cleanup_stale_tracks(pending_tracks, float("inf"), args, rejection_stats, committed_records, crops_dir)

    if CONFIG.VERBOSE or args.debug:
        print("Rejection stats:")
        for key, value in rejection_stats.items():
            print(f"  - {key}: {value}")

    total_elapsed = max(time.monotonic() - processing_started, 1e-9)
    average_inference = (
        total_inference_seconds / total_inference_count
        if total_inference_count
        else 0.0
    )
    completed_ocr = (
        sum(worker.ocr_result_count for worker in ocr_workers)
        if ocr_workers
        else 0
    )
    total_ocr_seconds = (
        sum(
            worker.average_ocr_seconds * worker.ocr_result_count
            for worker in ocr_workers
        )
        if ocr_workers
        else 0.0
    )
    average_ocr = total_ocr_seconds / completed_ocr if completed_ocr else 0.0
    print(
        f"[perf-final] capture={frame_grabber.average_capture_fps:.2f}fps "
        f"process={total_processed_frames / total_elapsed:.2f}fps "
        f"YOLO_avg={average_inference:.3f}s OCR_avg={average_ocr:.3f}s "
        f"frames={frame_grabber.captured_frames} "
        f"dropped={frame_grabber.dropped_frames} OCR_calls={completed_ocr}"
    )

    return committed_records


def _drain_ocr_results(
    pending_tracks: Dict[int, PendingTrack],
    ocr_result_queue: "queue.Queue[OCRResult]",
    args: argparse.Namespace,
    rejection_stats: Dict[str, int],
    committed_records: List[PlateRecord],
    crops_dir: Path,
    stop_event: threading.Event,
) -> None:
    while True:
        try:
            result = ocr_result_queue.get_nowait()
        except queue.Empty:
            return
        track = pending_tracks.get(result.tracker_id)
        if not track or track.committed:
            if args.debug:
                reason = "track no longer active" if not track else "track already committed"
                print(
                    f"[ocr-orphan] track={result.tracker_id} frame={result.frame_index} "
                    f"reason={reason}"
                )
            continue
        track.ocr_in_flight = False
        if result.error or not result.text or len(result.text) < CONFIG.MIN_OCR_CHARS:
            track.ocr_status = "OCR failed"
            if args.debug:
                reason = result.error or (
                    f"empty/short text ({len(result.text)} chars; "
                    f"minimum {CONFIG.MIN_OCR_CHARS})"
                )
                print(
                    f"[ocr-failed] track={track.tracker_id} frame={result.frame_index} "
                    f"reason={reason}"
                )
        if result.text and len(result.text) >= CONFIG.MIN_OCR_CHARS:
            track.ocr_results.append((result.text, result.confidence))
            track.ocr_observations.append(result)
            track.ocr_text, track.ocr_confidence = vote_best_ocr_result(track.ocr_results)
            selected = max(
                (
                    observation
                    for observation in track.ocr_observations
                    if observation.text == track.ocr_text
                ),
                key=lambda observation: observation.confidence or 0.0,
            )
            track.recognized_crop = selected.crop_bgr
            track.recognized_frame_index = selected.frame_index
            track.recognized_timestamp = selected.timestamp
            track.recognized_detection_confidence = selected.detection_confidence
            track.ocr_status = "OCR candidate received"
            if args.debug:
                confidence = (
                    f"{result.confidence:.3f}"
                    if result.confidence is not None
                    else "unavailable"
                )
                print(
                    f"[ocr-result] track={track.tracker_id} frame={result.frame_index} "
                    f"text={result.text!r} confidence={confidence} "
                    f"average_candidate={track.ocr_text!r} "
                    f"average_confidence={track.ocr_confidence!r}"
                )

        rejection = recognition_rejection_reason(
            track, committed_records, track.last_seen_timestamp
        )
        retryable = rejection is not None and not rejection.startswith(
            "duplicate recognition suppressed"
        ) and rejection != "no plate crop available"
        if (
            retryable
            and track.ocr_attempts < CONFIG.MAX_OCR_ATTEMPTS
        ):
            track.ocr_status = f"OCR rejected; waiting for a better crop ({rejection})"
            if args.debug:
                print(
                    f"[ocr-retry] track={track.tracker_id} "
                    f"attempt={track.ocr_attempts}/{CONFIG.MAX_OCR_ATTEMPTS} "
                    f"reason={rejection}"
                )
            continue
        _finalise_track(
            track,
            args,
            rejection_stats,
            committed_records,
            crops_dir,
            stop_event,
        )


def _finalise_track(
    track: PendingTrack,
    args: argparse.Namespace,
    rejection_stats: Dict[str, int],
    committed_records: List[PlateRecord],
    crops_dir: Path,
    stop_event: threading.Event,
) -> None:
    if track.committed or track.finalized:
        return
    rejection = recognition_rejection_reason(
        track, committed_records, track.last_seen_timestamp
    )
    if rejection:
        track.ocr_status = rejection
        if rejection == "OCR returned no usable text":
            rejection_stats["ocr_failed"] += 1
        elif rejection.startswith("OCR confidence"):
            rejection_stats["ocr_confidence_low"] += 1
        elif rejection == "Swiss plate format validation failed":
            rejection_stats["invalid_format"] += 1
        elif rejection.startswith("duplicate recognition"):
            rejection_stats["duplicate"] += 1
        track.finalized = True
        if CONFIG.VERBOSE or args.debug:
            print(
                f"[reject] track={track.tracker_id:04d} "
                f"text={track.ocr_text or '<empty>'!r} "
                f"confidence={track.ocr_confidence!r} reason={rejection}"
            )
        return
    record_crop = (
        track.recognized_crop
        if track.recognized_crop is not None
        else track.best_crop
    )
    if record_crop is None:
        track.ocr_status = "No plate crop available"
        track.finalized = True
        return
    plate_id = f"track_{track.tracker_id:04d}"
    crop_path = crops_dir / f"{plate_id}_{track.ocr_text}.png"
    crop_rgb = cv2.cvtColor(record_crop, cv2.COLOR_BGR2RGB)
    Image.fromarray(crop_rgb).save(crop_path)
    record = PlateRecord(
        plate_id=plate_id,
        text=track.ocr_text,
        ocr_confidence=track.ocr_confidence,
        detection_confidence=(
            track.recognized_detection_confidence
            if track.recognized_detection_confidence is not None
            else track.best_confidence
        ),
        frame_index=(
            track.recognized_frame_index
            if track.recognized_frame_index is not None
            else track.best_frame_index or track.last_seen_frame
        ),
        timestamp=(
            track.recognized_timestamp
            if track.recognized_timestamp is not None
            else track.best_timestamp
            if track.best_timestamp is not None
            else track.last_seen_timestamp
        ),
        crop_path=crop_path,
    )
    committed_records.append(record)
    track.committed = True
    track.finalized = True
    track.ocr_status = "OCR successful"

    # Always print detected plates (not duplicates)
    conf = track.ocr_confidence if track.ocr_confidence is not None else float("nan")
    print(
        f"✓ PLATE DETECTED: {track.ocr_text} | frame={record.frame_index} | "
        f"det_conf={track.best_confidence:.3f} | ocr_conf={conf:.3f}"
    )

    if CONFIG.MAX_PLATES and len(committed_records) >= CONFIG.MAX_PLATES:
        stop_event.set()


def _cleanup_stale_tracks(
    pending_tracks: Dict[int, PendingTrack],
    current_frame: float,
    args: argparse.Namespace,
    rejection_stats: Dict[str, int],
    committed_records: List[PlateRecord],
    crops_dir: Path,
) -> None:
    stale_ids = [
        track_id
        for track_id, track in pending_tracks.items()
        if (
            not track.committed
            and not track.ocr_in_flight
            and current_frame - track.last_seen_frame > CONFIG.MAX_TRACK_GAP
        )
    ]
    for track_id in stale_ids:
        track = pending_tracks.pop(track_id)
        rejection_stats["stale_tracks"] += 1
        _finalise_track(track, args, rejection_stats, committed_records, crops_dir, threading.Event())


# --- Output helpers --------------------------------------------------------


def write_summary(records: List[PlateRecord], output_dir: Path) -> None:
    summary = [
        {
            "plate_id": record.plate_id,
            "text": record.text,
            "ocr_confidence": record.ocr_confidence,
            "detection_confidence": record.detection_confidence,
            "frame_index": record.frame_index,
            "timestamp": record.timestamp,
            "crop_path": str(record.crop_path.relative_to(output_dir)),
        }
        for record in records
    ]
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))


# --- Main ------------------------------------------------------------------


def main() -> int:
    args = parse_args()

    if not args.stream.strip():
        print("[error] Missing RTSP stream URL", file=sys.stderr)
        return 1

    weights_path = ensure_weights_path(CONFIG.DETECTOR_WEIGHTS)
    if not weights_path.exists():
        print(f"[error] Detector weights not found: {weights_path}", file=sys.stderr)
        return 1

    output_dir = CONFIG.OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    yolo_device, ocr_providers = detect_device(CONFIG.DEVICE)

    print("Configuration:")
    print(f"  - Stream: {stream_display_name(args.stream)}")
    print(f"  - Weights: {weights_path}")
    print(f"  - Device: YOLO={yolo_device}")
    if yolo_device == "cpu" and TORCH_AVAILABLE:
        print(f"  - CPU inference threads: {CONFIG.CPU_INFERENCE_THREADS}")
    print(f"  - Detection confidence: {CONFIG.DETECTION_CONFIDENCE}")
    print(f"  - Min detection conf for OCR: {CONFIG.MIN_DETECTION_CONF_FOR_OCR}")
    print(f"  - Frame stride: {CONFIG.FRAME_STRIDE}")
    print(f"  - Frame queue size: {CONFIG.FRAME_QUEUE_SIZE}")
    print(f"  - OCR min confidence: {CONFIG.MIN_OCR_CONFIDENCE}")
    print(f"  - Min track frames: {CONFIG.MIN_TRACK_FRAMES}")
    print(f"  - Max plates: {CONFIG.MAX_PLATES if CONFIG.MAX_PLATES else 'unlimited'}")
    print(f"  - Drop oldest frame: {'yes' if CONFIG.DROP_OLDEST_FRAME else 'no'}")
    if is_rtsp_stream(args.stream):
        if CONFIG.USE_GSTREAMER:
            gstreamer_status = (
                "runtime found" if gstreamer_runtime_available() else "runtime not found"
            )
            capture_backend = f"GStreamer/appsink via direct adapter ({gstreamer_status})"
        else:
            capture_backend = "FFmpeg (explicitly configured)"
    elif args.stream.isdecimal():
        capture_backend = "OpenCV DirectShow (webcam)"
    else:
        capture_backend = "OpenCV FFmpeg (file)"
    print(f"  - Capture backend: {capture_backend}")
    print(f"  - Debug: {'yes' if args.debug else 'no'}")
    print(f"  - OCR workers: {CONFIG.OCR_WORKERS}")
    print(f"  - OCR task queue size: {CONFIG.OCR_TASK_QUEUE_SIZE}")

    configure_cpu_inference_threads(yolo_device)
    detector = YOLO(weights_path.as_posix())
    detector.to(yolo_device)

    if TORCH_AVAILABLE and yolo_device == "cuda":
        print(f"  ✓ CUDA GPU: {torch.cuda.get_device_name(0)}")
    elif TORCH_AVAILABLE and yolo_device == "mps":
        print("  ✓ Apple MPS detected")
    else:
        print("  ℹ Using CPU for YOLO")

    # Initialize OCR recognizer with configured providers
    if CONFIG.OCR_PROVIDERS:
        provider_args = CONFIG.OCR_PROVIDERS
    else:
        provider_args = ocr_providers

    recognizer = LicensePlateRecognizer(
        hub_ocr_model=CONFIG.OCR_MODEL,
        providers=provider_args,
    )

    print("  ℹ OCR providers:", getattr(recognizer, "providers", "default"))

    frame_queue: "queue.Queue[FramePacket]" = queue.Queue(maxsize=max(1, CONFIG.FRAME_QUEUE_SIZE))
    ocr_task_queue: "queue.Queue[OCRTask]" = queue.Queue(maxsize=max(1, CONFIG.OCR_TASK_QUEUE_SIZE))
    ocr_result_queue: "queue.Queue[OCRResult]" = queue.Queue()

    stop_event = threading.Event()

    def _handle_sigint(signum, frame):
        print("\n[info] Interrupt received, shutting down...")
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_sigint)

    grabber = FrameGrabber(
        stream_url=args.stream,
        frame_queue=frame_queue,
        frame_stride=CONFIG.FRAME_STRIDE,
        drop_oldest=CONFIG.DROP_OLDEST_FRAME,
        stop_event=stop_event,
        use_gstreamer=CONFIG.USE_GSTREAMER,
        gstreamer_latency=CONFIG.GSTREAMER_LATENCY,
        verbose=args.debug,
    )
    grabber.start()

    ocr_workers: List[OcrWorker] = []
    for worker_idx in range(CONFIG.OCR_WORKERS):
        worker = OcrWorker(
            name=f"ocr-worker-{worker_idx+1}",
            recognizer=recognizer,
            task_queue=ocr_task_queue,
            result_queue=ocr_result_queue,
            stop_event=stop_event,
            diagnostics=args.debug or CONFIG.VERBOSE,
        )
        worker.start()
        ocr_workers.append(worker)

    try:
        records = process_frames(
            detector=detector,
            recognizer=recognizer,
            frame_queue=frame_queue,
            ocr_task_queue=ocr_task_queue,
            ocr_result_queue=ocr_result_queue,
            args=args,
            stop_event=stop_event,
            source_finished_event=grabber.finished_event,
            frame_grabber=grabber,
            ocr_workers=ocr_workers,
        )
    finally:
        stop_event.set()
        # Send one sentinel per worker to stop them cleanly
        for _ in ocr_workers:
            try:
                ocr_task_queue.put_nowait(None)  # Sentinel for OCR worker
            except queue.Full:
                break
        grabber.join(timeout=2.0)
        for worker in ocr_workers:
            worker.join(timeout=2.0)

    write_summary(records, output_dir)

    # Always show summary
    print("\n" + "="*70)
    print(f"SESSION COMPLETE: Captured {len(records)} unique plate(s)")
    print("="*70)
    if records:
        print("\nDetected plates:")
        for i, record in enumerate(records, 1):
            conf = record.ocr_confidence if record.ocr_confidence is not None else float("nan")
            print(f"  {i}. {record.text} (frame {record.frame_index}, ocr_conf={conf:.3f})")
    print(f"\nSummary saved to: {output_dir / 'summary.json'}")
    if grabber.dropped_frames:
        print(f"Frames dropped: {grabber.dropped_frames}")
    print("="*70 + "\n")

    return 1 if grabber.error_message else 0


if __name__ == "__main__":
    raise SystemExit(main())

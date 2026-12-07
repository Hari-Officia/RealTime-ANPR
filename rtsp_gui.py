#!/usr/bin/env python3
"""GUI version of rtsp.py with live stream visualization and detected plates."""
from __future__ import annotations

import argparse
import json
import queue
import signal
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk

try:
    from ultralytics import YOLO
except ModuleNotFoundError as exc:
    raise SystemExit("[error] Missing dependency: install 'ultralytics'.") from exc

try:
    from fast_plate_ocr import LicensePlateRecognizer
except ModuleNotFoundError as exc:
    raise SystemExit("[error] Missing dependency: install 'fast-plate-ocr'.") from exc

try:
    import torch
    TORCH_AVAILABLE = True
except ModuleNotFoundError:
    TORCH_AVAILABLE = False

# Import components directly from rtsp
import sys
sys.path.insert(0, str(Path(__file__).parent))
import rtsp

# Re-use components from rtsp
CONFIG = rtsp.CONFIG
FramePacket = rtsp.FramePacket
PlateRecord = rtsp.PlateRecord
PendingTrack = rtsp.PendingTrack
OCRTask = rtsp.OCRTask
OCRResult = rtsp.OCRResult
OcrWorker = rtsp.OcrWorker
FrameGrabber = rtsp.FrameGrabber
parse_ocr_payload = rtsp.parse_ocr_payload
sanitise_text = rtsp.sanitise_text
bbox_area = rtsp.bbox_area
compute_iou = rtsp.compute_iou
is_valid_swiss_plate = rtsp.is_valid_swiss_plate
vote_best_ocr_result = rtsp.vote_best_ocr_result
is_duplicate_text = rtsp.is_duplicate_text
detect_device = rtsp.detect_device
ensure_weights_path = rtsp.ensure_weights_path


@dataclass
class GUIPlateDisplay:
    """Container for displaying a detected plate in the GUI."""
    plate_record: PlateRecord
    crop_image: np.ndarray
    timestamp: float


@dataclass
class LatestDetectionEvent:
    status: str
    details: str
    crop_image: Optional[np.ndarray] = None


class LicensePlateGUI:
    """GUI application for real-time license plate detection."""

    def __init__(self, stream_url: str, debug: bool = False):
        self.stream_url = stream_url
        self.debug = debug

        # Create main window
        self.root = tk.Tk()
        self.root.title("License Plate Detection - RTSP Stream")
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        # Threading control
        self.stop_event = threading.Event()

        # Detection components
        self.detector: Optional[YOLO] = None
        self.recognizer: Optional[LicensePlateRecognizer] = None
        self.frame_queue: queue.Queue[FramePacket] = queue.Queue(maxsize=1)
        self.ocr_task_queue: queue.Queue[OCRTask] = queue.Queue(maxsize=8)
        self.ocr_result_queue: queue.Queue[OCRResult] = queue.Queue()
        self.display_queue: queue.Queue[GUIPlateDisplay] = queue.Queue()
        self.latest_detection_queue: queue.Queue[LatestDetectionEvent] = queue.Queue(maxsize=1)

        # State
        self.committed_records: List[PlateRecord] = []
        self.pending_tracks: Dict[int, PendingTrack] = {}
        self.current_frame: Optional[np.ndarray] = None
        self.annotated_frame: Optional[np.ndarray] = None
        self.display_revision = 0
        self.last_display_revision = -1
        self.frame_lock = threading.Lock()
        self.latest_plate_photo: Optional[ImageTk.PhotoImage] = None

        # Setup GUI
        self._setup_gui()

        # Initialize detection models
        self._initialize_models()

        # Start threads
        self._start_threads()

        # Start GUI update loop
        self.root.after(30, self._update_display)

    def _setup_gui(self):
        """Setup the GUI layout."""
        # Set window size and style
        self.root.geometry("1400x900")
        self.root.configure(bg='#0f172a')

        # Style configuration
        style = ttk.Style()
        style.theme_use('clam')

        surface_bg = '#0f172a'
        card_bg = '#111c2f'
        border_color = '#1e293b'
        header_fg = '#cbd5f5'
        muted_fg = '#94a3b8'

        # Main container
        main_container = tk.Frame(self.root, bg=surface_bg, padx=12, pady=12)
        main_container.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_container.columnconfigure(0, weight=2)  # Video takes more space
        main_container.columnconfigure(1, weight=1)  # Plates panel
        main_container.rowconfigure(0, weight=1)

        # Left side: Video streams (raw + annotated)
        video_container = tk.Frame(main_container, bg=surface_bg)
        video_container.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))
        video_container.columnconfigure(0, weight=1)
        video_container.rowconfigure(0, weight=4)
        video_container.rowconfigure(1, weight=2)
        video_container.rowconfigure(2, weight=0)

        # Raw stream
        raw_section = tk.Frame(
            video_container,
            bg=card_bg,
            highlightbackground=border_color,
            highlightthickness=1
        )
        raw_section.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))

        tk.Label(
            raw_section,
            text="RAW STREAM",
            font=("Helvetica", 12, "bold"),
            fg=header_fg,
            bg=card_bg
        ).pack(anchor='w', padx=18, pady=(16, 10))

        self.raw_video_label = tk.Label(raw_section, background='black', bd=0)
        self.raw_video_label.pack(fill='both', expand=True, padx=18, pady=(0, 18))

        # Annotated stream
        annotated_section = tk.Frame(
            video_container,
            bg=card_bg,
            highlightbackground=border_color,
            highlightthickness=1
        )
        annotated_section.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))

        tk.Label(
            annotated_section,
            text="DETECTION VIEW",
            font=("Helvetica", 12, "bold"),
            fg=header_fg,
            bg=card_bg
        ).pack(anchor='w', padx=18, pady=(16, 10))

        self.annotated_video_label = tk.Label(annotated_section, background='black', bd=0)
        self.annotated_video_label.pack(fill='both', expand=True, padx=18, pady=(0, 18))

        # Right side: Detected plates
        plates_outer = tk.Frame(main_container, bg=surface_bg)
        plates_outer.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        plates_outer.columnconfigure(0, weight=1)

        plates_card = tk.Frame(
            plates_outer,
            bg=card_bg,
            highlightbackground=border_color,
            highlightthickness=1
        )
        plates_card.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        plates_outer.rowconfigure(0, weight=1)

        tk.Label(
            plates_card,
            text="DETECTIONS",
            font=("Helvetica", 12, "bold"),
            fg=header_fg,
            bg=card_bg
        ).pack(anchor='w', padx=18, pady=(18, 12))

        plates_body = tk.Frame(plates_card, bg=card_bg)
        plates_body.pack(fill='both', expand=True, padx=0, pady=(0, 0))

        # Spotlight for the most recent plate
        latest_wrapper = tk.Frame(plates_body, bg=card_bg)
        latest_wrapper.pack(fill='x', pady=(0, 12))

        self.latest_plate_header = tk.Label(
            latest_wrapper,
            text="LATEST DETECTION",
            font=("Helvetica", 11, "bold"),
            fg=muted_fg,
            bg=card_bg
        )
        self.latest_plate_header.pack(anchor='w', pady=(0, 6))

        self.latest_plate_card = tk.Frame(
            latest_wrapper,
            bg='#101828',
            padx=20,
            pady=20
        )
        self.latest_plate_card.pack(fill='x')
        self.latest_plate_card.columnconfigure(0, weight=1)

        self.latest_status_label = tk.Label(
            self.latest_plate_card,
            text="Waiting for detections",
            font=("Helvetica", 13),
            fg='#94a3b8',
            bg='#101828'
        )
        self.latest_status_label.pack(pady=(60, 60))

        self.latest_plate_image_label = tk.Label(
            self.latest_plate_card,
            bg='#101828'
        )
        self.latest_plate_text_label = tk.Label(
            self.latest_plate_card,
            font=("Helvetica", 26, "bold"),
            fg='#e2e8f0',
            bg='#101828'
        )
        self.latest_plate_meta_label = tk.Label(
            self.latest_plate_card,
            font=("Helvetica", 11),
            fg='#94a3b8',
            bg='#101828'
        )

        # History heading
        history_label = tk.Label(
            plates_body,
            text="HISTORY",
            font=("Helvetica", 11, "bold"),
            fg=muted_fg,
            bg=card_bg
        )
        history_label.pack(anchor='w', pady=(8, 4))

        # Scrollable frame for plates
        history_container = tk.Frame(plates_body, bg=card_bg)
        history_container.pack(fill='both', expand=True)

        canvas = tk.Canvas(history_container, width=400, bg=card_bg, highlightthickness=0, bd=0)
        scrollbar = ttk.Scrollbar(history_container, orient="vertical", command=canvas.yview)
        self.plates_container = tk.Frame(canvas, bg=card_bg)

        self.plates_container.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=self.plates_container, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Status bar at bottom
        status_frame = tk.Frame(self.root, bg='#0f172a', pady=8, padx=12)
        status_frame.grid(row=1, column=0, sticky=(tk.W, tk.E))

        self.status_label = tk.Label(
            status_frame,
            text="Starting...",
            font=("Helvetica", 10),
            fg='#94a3b8',
            bg='#0f172a'
        )
        self.status_label.pack(side="left")

        self.status_prefix = "Starting..."
        self.status_stats = ""
        self.detection_status = "No plate detected"
        self.capture_status = ""
        self._refresh_status_label()

        self.plates_count_label = tk.Label(
            status_frame,
            text="Plates: 0",
            font=("Helvetica", 11, "bold"),
            fg='#e2e8f0',
            bg='#0f172a'
        )
        self.plates_count_label.pack(side="right")

    def _initialize_models(self):
        """Initialize YOLO detector and OCR recognizer."""
        weights_path = ensure_weights_path(CONFIG.DETECTOR_WEIGHTS)
        if not weights_path.exists():
            raise FileNotFoundError(f"Detector weights not found: {weights_path}")

        yolo_device, ocr_providers = detect_device(CONFIG.DEVICE)
        rtsp.configure_cpu_inference_threads(yolo_device)

        self.detector = YOLO(weights_path.as_posix())
        self.detector.to(yolo_device)

        # Initialize OCR
        provider_args = CONFIG.OCR_PROVIDERS if CONFIG.OCR_PROVIDERS else ocr_providers
        self.recognizer = LicensePlateRecognizer(
            hub_ocr_model=CONFIG.OCR_MODEL,
            providers=provider_args,
        )

        device_info = f"YOLO: {yolo_device}"
        if yolo_device == "cpu" and TORCH_AVAILABLE:
            device_info += f" ({CONFIG.CPU_INFERENCE_THREADS} threads)"
        elif TORCH_AVAILABLE and yolo_device == "cuda":
            device_info += f" ({torch.cuda.get_device_name(0)})"
        elif TORCH_AVAILABLE and yolo_device == "mps":
            device_info += " (Apple Silicon)"

        self.status_prefix = f"Ready | {device_info}"
        self._refresh_status_label()

    def _start_threads(self):
        """Start all processing threads."""
        # Frame grabber
        self.frame_grabber = FrameGrabber(
            stream_url=self.stream_url,
            frame_queue=self.frame_queue,
            frame_stride=CONFIG.FRAME_STRIDE,
            drop_oldest=CONFIG.DROP_OLDEST_FRAME,
            stop_event=self.stop_event,
            use_gstreamer=CONFIG.USE_GSTREAMER,
            gstreamer_latency=CONFIG.GSTREAMER_LATENCY,
            verbose=self.debug,
        )
        self.frame_grabber.start()

        # OCR worker
        self.ocr_worker = OcrWorker(
            name="ocr-worker",
            recognizer=self.recognizer,
            task_queue=self.ocr_task_queue,
            result_queue=self.ocr_result_queue,
            stop_event=self.stop_event,
            diagnostics=self.debug or CONFIG.VERBOSE,
        )
        self.ocr_worker.start()

        # Detection processor
        self.detection_thread = threading.Thread(
            target=self._process_frames,
            name="detection-processor",
            daemon=True
        )
        self.detection_thread.start()

    def _process_frames(self):
        """Main detection processing loop (runs in background thread)."""
        next_track_id = 1
        last_cleanup_frame = 0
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

        min_detection_conf = CONFIG.MIN_DETECTION_CONF_FOR_OCR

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

        while not self.stop_event.is_set():
            try:
                packet = self.frame_queue.get(timeout=0.2)
            except queue.Empty:
                if self.stop_event.is_set():
                    break
                self._drain_ocr_results(rejection_stats, crops_dir)
                if (
                    self.frame_grabber.finished_event.is_set()
                    and self.frame_queue.empty()
                    and self.ocr_task_queue.empty()
                    and not any(
                        track.ocr_in_flight
                        for track in self.pending_tracks.values()
                    )
                ):
                    break
                continue

            frame = packet.image
            frames_since_report += 1
            total_processed_frames += 1

            # Update current frame for display
            with self.frame_lock:
                self.current_frame = frame
                self.display_revision += 1

            # FPS reporting
            current_time = time.monotonic()
            if current_time - last_fps_report_time >= fps_report_interval:
                elapsed = current_time - last_fps_report_time
                captured = self.frame_grabber.captured_frames
                stream_fps = max(0, captured - last_capture_count) / elapsed if elapsed > 0 else 0.0
                processing_fps = frames_since_report / elapsed if elapsed > 0 else 0.0
                average_inference = (
                    total_inference_seconds / total_inference_count
                    if total_inference_count
                    else 0.0
                )

                stats_text = (
                    f"Capture {stream_fps:.1f} fps | Process {processing_fps:.1f} fps "
                    f"| YOLO avg {average_inference:.3f}s "
                    f"| OCR avg {self.ocr_worker.average_ocr_seconds:.3f}s"
                )
                self._schedule_ui(
                    lambda text=stats_text: self._update_status_stats(text)
                )

                last_fps_report_time = current_time
                frames_since_report = 0
                last_capture_count = captured
                inference_seconds = 0.0
                inference_count = 0

            # Run detection
            inference_started = time.perf_counter()
            results = self.detector.predict(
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
                with self.frame_lock:
                    self.annotated_frame = frame.copy()
                    self.display_revision += 1
                self._publish_latest_detection(
                    "No plate detected", f"Frame {packet.frame_index}"
                )
                self._drain_ocr_results(rejection_stats, crops_dir)
                continue

            result = results[0]
            boxes = getattr(result, "boxes", None)
            if boxes is None or boxes.shape[0] == 0:
                with self.frame_lock:
                    self.annotated_frame = frame.copy()
                    self.display_revision += 1
                self._publish_latest_detection(
                    "No plate detected", f"Frame {packet.frame_index}"
                )
                self._drain_ocr_results(rejection_stats, crops_dir)
                continue

            xyxy = boxes.xyxy.cpu().tolist()
            confs = boxes.conf.cpu().tolist() if getattr(boxes, "conf", None) is not None else [0.0] * len(xyxy)
            if self.debug:
                print(
                    f"[detect] frame={packet.frame_index} count={len(xyxy)} "
                    f"confidences={[f'{confidence:.3f}' for confidence in confs]}"
                )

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
                    continue

                # Track matching
                best_track_id = None
                best_iou = 0.0
                for track_id, track in self.pending_tracks.items():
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
                    self.pending_tracks[track_id] = PendingTrack(
                        tracker_id=track_id,
                        first_seen_frame=packet.frame_index,
                        last_seen_frame=packet.frame_index,
                        last_seen_timestamp=packet.timestamp,
                        best_confidence=float(det_conf),
                        best_bbox=cleaned_bbox,
                        current_bbox=cleaned_bbox,
                        frames_seen=1,
                    )
                    track = self.pending_tracks[track_id]
                else:
                    track = self.pending_tracks[best_track_id]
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
                    track.best_frame = frame
                    track.best_frame_index = packet.frame_index
                    track.best_timestamp = packet.timestamp
                    track.best_confidence = float(det_conf)
                    track.best_bbox = cleaned_bbox

                self._publish_latest_detection(
                    "Plate detected",
                    f"DET {track.best_confidence:.2f} | frame {packet.frame_index}",
                    track.best_crop,
                )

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
                        self.ocr_task_queue.put(task, timeout=CONFIG.OCR_QUEUE_TIMEOUT)
                        track.ocr_attempts += 1
                        track.ocr_in_flight = True
                        track.last_ocr_frame_index = task.frame_index
                        track.ocr_status = "OCR processing"
                        self._publish_latest_detection(
                            "OCR processing",
                            f"DET {track.best_confidence:.2f} | "
                            f"attempt {track.ocr_attempts}/{CONFIG.MAX_OCR_ATTEMPTS} | "
                            f"frame {task.frame_index}",
                            task.crop_bgr,
                        )
                        if self.debug:
                            print(
                                f"[crop] track={track.tracker_id} "
                                f"frame={task.frame_index} bbox={track.best_bbox} "
                                f"shape={task.crop_bgr.shape[1]}x{task.crop_bgr.shape[0]} "
                                f"det_conf={track.best_confidence:.3f} "
                                f"attempt={track.ocr_attempts}"
                            )
                        self._update_detection_view_from_track(track)
                    except queue.Full:
                        if self.debug:
                            print(
                                f"[ocr-queue-full] track={track.tracker_id} "
                                f"frame={packet.frame_index}"
                            )

            self._drain_ocr_results(rejection_stats, crops_dir)

            if packet.frame_index - last_cleanup_frame >= CONFIG.MAX_TRACK_GAP:
                self._cleanup_stale_tracks(packet.frame_index, rejection_stats, crops_dir)
                last_cleanup_frame = packet.frame_index

            if CONFIG.MAX_PLATES and len(self.committed_records) >= CONFIG.MAX_PLATES:
                self.stop_event.set()
                break

        self._drain_ocr_results(rejection_stats, crops_dir)
        if self.frame_grabber.finished_event.is_set():
            self._cleanup_stale_tracks(float("inf"), rejection_stats, crops_dir)
        total_elapsed = max(time.monotonic() - processing_started, 1e-9)
        average_inference = (
            total_inference_seconds / total_inference_count
            if total_inference_count
            else 0.0
        )
        print(
            f"[perf-final] capture={self.frame_grabber.average_capture_fps:.2f}fps "
            f"process={total_processed_frames / total_elapsed:.2f}fps "
            f"YOLO_avg={average_inference:.3f}s "
            f"OCR_avg={self.ocr_worker.average_ocr_seconds:.3f}s "
            f"frames={self.frame_grabber.captured_frames} "
            f"dropped={self.frame_grabber.dropped_frames} "
            f"OCR_calls={self.ocr_worker.ocr_result_count}"
        )

    def _drain_ocr_results(self, rejection_stats: Dict[str, int], crops_dir: Path):
        """Process OCR results from the queue."""
        while True:
            try:
                result = self.ocr_result_queue.get_nowait()
            except queue.Empty:
                return

            track = self.pending_tracks.get(result.tracker_id)
            if not track or track.committed:
                if self.debug:
                    reason = "track no longer active" if not track else "already recognized"
                    print(
                        f"[ocr-orphan] track={result.tracker_id} "
                        f"frame={result.frame_index} reason={reason}"
                    )
                continue

            track.ocr_in_flight = False
            track.ocr_error = result.error
            track.ocr_status = "OCR failed" if (
                result.error
                or not result.text
                or len(result.text) < CONFIG.MIN_OCR_CHARS
            ) else "OCR candidate received"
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

            rejection = rtsp.recognition_rejection_reason(
                track, self.committed_records, track.last_seen_timestamp
            )
            retryable = rejection is not None and not rejection.startswith(
                "duplicate recognition suppressed"
            ) and rejection != "no plate crop available"
            if rejection:
                track.ocr_status = (
                    "OCR failed"
                    if rejection == "OCR returned no usable text"
                    else "OCR rejected"
                )
            if self.debug:
                confidence = (
                    f"{result.confidence:.3f}"
                    if result.confidence is not None
                    else "unavailable"
                )
                print(
                    f"[ocr-result] track={track.tracker_id} frame={result.frame_index} "
                    f"text={result.text or '<empty>'!r} confidence={confidence} "
                    f"elapsed={result.elapsed_seconds:.3f}s "
                    f"vote={track.ocr_text or '<empty>'!r} "
                    f"rejection={rejection or 'none'}"
                )

            if (
                retryable
                and track.ocr_attempts < CONFIG.MAX_OCR_ATTEMPTS
            ):
                track.ocr_status = (
                    "OCR failed; waiting for a better crop"
                    if rejection == "OCR returned no usable text"
                    else "OCR rejected; waiting for a better crop"
                )
                crop = (
                    track.recognized_crop
                    if track.recognized_crop is not None
                    else track.best_crop
                )
                if crop is not None:
                    self._publish_latest_detection(
                        track.ocr_status,
                        f"{rejection} | attempt "
                        f"{track.ocr_attempts}/{CONFIG.MAX_OCR_ATTEMPTS}",
                        crop,
                    )
                if self.debug:
                    print(
                        f"[ocr-retry] track={track.tracker_id} "
                        f"attempt={track.ocr_attempts}/{CONFIG.MAX_OCR_ATTEMPTS} "
                        f"reason={rejection}; next attempt requires a new best crop"
                    )
                continue

            self._finalise_track(track, rejection_stats, crops_dir)

    def _finalise_track(
        self,
        track: PendingTrack,
        rejection_stats: Dict[str, int],
        crops_dir: Path,
        result_error: Optional[str] = None,
    ):
        """Finalize a track and commit if valid."""
        if track.committed or track.finalized:
            return None
        result_error = result_error or track.ocr_error

        rejection = rtsp.recognition_rejection_reason(
            track, self.committed_records, track.last_seen_timestamp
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
            crop = track.recognized_crop if track.recognized_crop is not None else track.best_crop
            if crop is not None:
                detail = rejection
                if result_error:
                    detail = f"{rejection}: {result_error}"
                elif track.ocr_text:
                    detail = f"{rejection} | candidate {track.ocr_text!r}"
                self._publish_latest_detection(track.ocr_status, detail, crop)
            if self.debug:
                print(
                    f"[recognition-rejected] track={track.tracker_id} "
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
            return "No plate crop available"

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

        self.committed_records.append(record)
        track.committed = True
        track.finalized = True
        track.ocr_status = "OCR successful"

        # Refresh detection view to highlight the committed frame
        self._update_detection_view_from_track(track, committed=True)

        # Add to display queue
        display = GUIPlateDisplay(
            plate_record=record,
            crop_image=record_crop.copy(),
            timestamp=record.timestamp
        )
        self.display_queue.put(display)

        # Update plate count
        self._schedule_ui(
            lambda: self.plates_count_label.config(
                text=f"Plates: {len(self.committed_records)}"
            )
        )
        self._publish_latest_detection(
            "OCR successful",
            f"{record.text} | OCR "
            f"{record.ocr_confidence:.0%}" if record.ocr_confidence is not None else record.text,
            record_crop,
        )
        if self.debug:
            print(
                f"[recognized] track={track.tracker_id} plate={record.text!r} "
                f"frame={record.frame_index} det_conf={record.detection_confidence:.3f} "
                f"ocr_conf={record.ocr_confidence!r}"
            )
        return None

    def _cleanup_stale_tracks(self, current_frame: float, rejection_stats: Dict[str, int], crops_dir: Path):
        """Remove stale tracks."""
        stale_ids = [
            track_id
            for track_id, track in self.pending_tracks.items()
            if (
                not track.committed
                and not track.ocr_in_flight
                and current_frame - track.last_seen_frame > CONFIG.MAX_TRACK_GAP
            )
        ]
        for track_id in stale_ids:
            track = self.pending_tracks.pop(track_id)
            rejection_stats["stale_tracks"] += 1
            self._finalise_track(track, rejection_stats, crops_dir)

    def _publish_latest_detection(
        self,
        status: str,
        details: str,
        crop_image: Optional[np.ndarray] = None,
    ) -> None:
        event = LatestDetectionEvent(
            status=status,
            details=details,
            crop_image=crop_image,
        )
        try:
            self.latest_detection_queue.put_nowait(event)
        except queue.Full:
            try:
                self.latest_detection_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.latest_detection_queue.put_nowait(event)
            except queue.Full:
                if self.debug:
                    print("[gui-event-drop] latest detection status queue remained full")

    def _update_display(self):
        """Update GUI with current frame and detected plates."""
        if self.stop_event.is_set():
            return

        capture_status = self.frame_grabber.status_message
        if capture_status != self.capture_status:
            self.capture_status = capture_status
            self._refresh_status_label()

        # Update video displays (both raw and annotated)
        with self.frame_lock:
            raw_frame = self.current_frame
            annotated_frame = self.annotated_frame
            display_revision = self.display_revision

        if display_revision != self.last_display_revision:
            if raw_frame is not None:
                display_raw = self._prepare_display_frame(raw_frame, max_width=640)
                img_raw = Image.fromarray(display_raw)
                imgtk_raw = ImageTk.PhotoImage(image=img_raw)
                self.raw_video_label.imgtk = imgtk_raw
                self.raw_video_label.configure(image=imgtk_raw)

            if annotated_frame is not None:
                display_annotated = self._prepare_display_frame(
                    annotated_frame, target_size=(700, 390)
                )
                img_annotated = Image.fromarray(display_annotated)
                imgtk_annotated = ImageTk.PhotoImage(image=img_annotated)
                self.annotated_video_label.imgtk = imgtk_annotated
                self.annotated_video_label.configure(image=imgtk_annotated)
            self.last_display_revision = display_revision

        # Update detected plates (newest first)
        while True:
            try:
                detection_event = self.latest_detection_queue.get_nowait()
                self._apply_latest_detection_event(detection_event)
            except queue.Empty:
                break

        while True:
            try:
                plate_display = self.display_queue.get_nowait()
                self._add_plate_to_gui(plate_display)
            except queue.Empty:
                break

        # Schedule next update
        self.root.after(30, self._update_display)

    def _update_detection_view_from_track(self, track: PendingTrack, *, committed: bool = False) -> None:
        """Render the frame used for OCR in the detection view."""
        if track.best_frame is None:
            return

        frame = track.best_frame.copy()
        left, top, right, bottom = track.best_bbox

        zoomed, offset = self._extract_zoomed_region(frame, track.best_bbox)
        if zoomed is None:
            return

        offset_x, offset_y = offset
        box_left = max(0, left - offset_x)
        box_top = max(0, top - offset_y)
        box_right = min(zoomed.shape[1], right - offset_x)
        box_bottom = min(zoomed.shape[0], bottom - offset_y)

        color = (0, 255, 0) if committed else (0, 215, 255)
        cv2.rectangle(zoomed, (box_left, box_top), (box_right, box_bottom), color, 3)

        overlay_lines: List[str] = []
        if track.ocr_text:
            overlay_lines.append(track.ocr_text)

        overlay_lines.append(track.ocr_status)
        if track.ocr_attempts:
            overlay_lines.append(f"OCR attempt {track.ocr_attempts}")

        overlay_lines.append(f"DET {track.best_confidence:.2f}")
        if track.best_frame_index is not None:
            overlay_lines.append(f"Frame {track.best_frame_index}")

        self._draw_overlay_text(zoomed, (box_left, box_top, box_right, box_bottom), overlay_lines, color)

        with self.frame_lock:
            self.annotated_frame = zoomed
            self.display_revision += 1

    def _refresh_status_label(self) -> None:
        """Update the footer with combined status prefix and stats."""
        text = self.status_prefix or ""
        if self.detection_status:
            text = f"{text}  |  {self.detection_status}" if text else self.detection_status
        if self.capture_status:
            text = f"{text}  |  {self.capture_status}" if text else self.capture_status
        if self.status_stats:
            text = f"{text}  |  {self.status_stats}" if text else self.status_stats
        self.status_label.config(text=text)

    def _schedule_ui(self, callback: Callable[[], None], delay_ms: int = 0) -> None:
        if self.stop_event.is_set():
            return
        try:
            self.root.after(delay_ms, callback)
        except tk.TclError:
            if not self.stop_event.is_set():
                raise

    def _update_status_stats(self, stats_text: str) -> None:
        """Safely update the status bar statistics."""
        self.status_stats = stats_text
        self._refresh_status_label()

    def _apply_latest_detection_event(self, event: LatestDetectionEvent) -> None:
        self.detection_status = event.status
        self._refresh_status_label()
        if event.crop_image is None:
            return

        if self.latest_status_label.winfo_ismapped():
            self.latest_status_label.pack_forget()
            self.latest_plate_image_label.pack(pady=(0, 16))
            self.latest_plate_text_label.pack(pady=(4, 4))
            self.latest_plate_meta_label.pack()

        crop_rgb = cv2.cvtColor(event.crop_image, cv2.COLOR_BGR2RGB)
        height, width = crop_rgb.shape[:2]
        if width > 520:
            scale = 520 / width
            crop_rgb = cv2.resize(
                crop_rgb,
                (520, max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        self.latest_plate_photo = ImageTk.PhotoImage(image=Image.fromarray(crop_rgb))
        self.latest_plate_image_label.configure(image=self.latest_plate_photo)
        self.latest_plate_image_label.image = self.latest_plate_photo
        self.latest_plate_text_label.configure(text=event.status)
        self.latest_plate_meta_label.configure(text=event.details)

    def _extract_zoomed_region(self, frame: np.ndarray, bbox: Tuple[int, int, int, int], *, zoom_factor: float = 1.2, min_context: int = 120) -> Tuple[Optional[np.ndarray], Tuple[int, int]]:
        """Return a moderately zoomed crop around the supplied bounding box."""
        if frame.size == 0:
            return None, (0, 0)

        h, w = frame.shape[:2]
        left, top, right, bottom = bbox
        box_width = max(1, right - left)
        box_height = max(1, bottom - top)

        # Compute desired zoom dimensions with some breathing room.
        half_w = max(box_width * zoom_factor / 2.0, box_width / 2.0 + min_context)
        half_h = max(box_height * zoom_factor / 2.0, box_height / 2.0 + min_context)

        cx = (left + right) / 2.0
        cy = (top + bottom) / 2.0

        zoom_left = int(round(cx - half_w))
        zoom_right = int(round(cx + half_w))
        zoom_top = int(round(cy - half_h))
        zoom_bottom = int(round(cy + half_h))

        # Clamp to frame bounds while preserving the desired size as much as possible.
        if zoom_left < 0:
            zoom_right -= zoom_left
            zoom_left = 0
        if zoom_top < 0:
            zoom_bottom -= zoom_top
            zoom_top = 0
        if zoom_right > w:
            shift = zoom_right - w
            zoom_left = max(0, zoom_left - shift)
            zoom_right = w
        if zoom_bottom > h:
            shift = zoom_bottom - h
            zoom_top = max(0, zoom_top - shift)
            zoom_bottom = h

        zoom_left = max(0, zoom_left)
        zoom_top = max(0, zoom_top)
        zoom_right = min(w, zoom_right)
        zoom_bottom = min(h, zoom_bottom)

        if zoom_right <= zoom_left or zoom_bottom <= zoom_top:
            return None, (0, 0)

        cropped = frame[zoom_top:zoom_bottom, zoom_left:zoom_right]
        return cropped, (zoom_left, zoom_top)

    def _draw_overlay_text(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        lines: List[str],
        color: Tuple[int, int, int]
    ) -> None:
        """Draw a small text block near the provided bounding box."""
        if not lines:
            return

        left, top, right, bottom = bbox
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        line_spacing = 6

        text_height = cv2.getTextSize("Ag", font, font_scale, thickness)[0][1]
        line_height = text_height + line_spacing
        total_text_height = line_height * len(lines)

        start_y = bottom + 20
        if start_y + total_text_height > image.shape[0] - 10:
            start_y = max(20, top - 20 - total_text_height)

        text_x = max(10, min(left, image.shape[1] - 10))

        for idx, line in enumerate(lines):
            (text_width, text_h), _ = cv2.getTextSize(line, font, font_scale, thickness)
            line_y = start_y + idx * line_height
            top_left = (text_x - 6, line_y - text_h - 6)
            bottom_right = (text_x + text_width + 6, line_y + 4)
            cv2.rectangle(image, top_left, bottom_right, (0, 0, 0), -1)
            cv2.putText(image, line, (text_x, line_y), font, font_scale, color, thickness, cv2.LINE_AA)

    def _prepare_display_frame(
        self,
        frame: np.ndarray,
        max_width: int = 800,
        min_width: Optional[int] = None,
        target_size: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """Prepare frame for display: resize (optionally letterboxed) and convert to RGB."""
        if target_size is not None:
            target_w, target_h = target_size
            h, w = frame.shape[:2]
            if w == 0 or h == 0 or target_w <= 0 or target_h <= 0:
                safe_w = max(target_w, 1)
                safe_h = max(target_h, 1)
                frame = np.zeros((safe_h, safe_w, 3), dtype=np.uint8)
                return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            scale = min(target_w / w, target_h / h)
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)

            canvas = np.zeros((target_h, target_w, 3), dtype=frame.dtype)
            offset_x = (target_w - new_w) // 2
            offset_y = (target_h - new_h) // 2
            canvas[offset_y:offset_y + new_h, offset_x:offset_x + new_w] = resized
            frame = canvas
        else:
            h, w = frame.shape[:2]
            scale = 1.0

            if w > max_width:
                scale = max_width / w
            elif min_width is not None and w < min_width:
                scale = min_width / max(1, w)

            if scale != 1.0:
                new_w = int(round(w * scale))
                new_h = int(round(h * scale))
                frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)

        # Convert BGR to RGB for Tkinter display
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def _format_plate_text(self, text: str) -> str:
        """Create a readable, plate-like representation."""
        if not text:
            return ""

        cleaned = text.strip().upper()
        if " " in cleaned:
            parts = [part for part in cleaned.split() if part]
            if parts:
                return "  |  ".join(parts)

        letters = ''.join(ch for ch in cleaned if ch.isalpha())
        digits = ''.join(ch for ch in cleaned if ch.isdigit())
        if letters and digits and letters + digits == cleaned:
            return f"{letters}  |  {digits}"

        return ' '.join(list(cleaned))

    def _update_latest_plate_display(self, record: PlateRecord, crop: np.ndarray):
        """Refresh the spotlight card for the newest plate."""
        if self.latest_status_label.winfo_ismapped():
            self.latest_status_label.pack_forget()
            self.latest_plate_image_label.pack(pady=(0, 16))
            self.latest_plate_text_label.pack(pady=(4, 4))
            self.latest_plate_meta_label.pack()

        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        h, w = crop_rgb.shape[:2]
        max_w = 520
        if w > max_w:
            scale = max_w / w
            new_w = int(w * scale)
            new_h = int(h * scale)
            crop_rgb = cv2.resize(crop_rgb, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        latest_img = Image.fromarray(crop_rgb)
        self.latest_plate_photo = ImageTk.PhotoImage(image=latest_img)
        self.latest_plate_image_label.configure(image=self.latest_plate_photo)
        self.latest_plate_image_label.image = self.latest_plate_photo  # Keep reference

        formatted_text = self._format_plate_text(record.text) or record.text
        self.latest_plate_text_label.config(text=formatted_text)

        ocr_conf = f"{record.ocr_confidence:.0%}" if record.ocr_confidence is not None else "N/A"
        det_conf = f"{record.detection_confidence:.2f}" if record.detection_confidence is not None else "N/A"
        timestamp = f"{record.timestamp:.1f}s"
        self.latest_plate_meta_label.config(
            text=f"OCR {ocr_conf}  |  DET {det_conf}  |  t {timestamp}"
        )

    def _add_plate_to_gui(self, plate_display: GUIPlateDisplay):
        """Add a detected plate to the GUI display (newest at top)."""
        record = plate_display.plate_record
        crop = plate_display.crop_image

        # Spotlight the newest plate
        self._update_latest_plate_display(record, crop)

        # Create frame for this plate with a minimal card layout
        first_child = self.plates_container.winfo_children()[0] if self.plates_container.winfo_children() else None
        plate_frame = tk.Frame(
            self.plates_container,
            bg='#101828',
            padx=18,
            pady=18
        )
        plate_frame.pack(fill="x", padx=6, pady=6, before=first_child)

        formatted_plate = self._format_plate_text(record.text) or record.text

        header = tk.Frame(plate_frame, bg='#101828')
        header.pack(fill='x')
        tk.Label(
            header,
            text=formatted_plate,
            font=("Helvetica", 14, "bold"),
            fg='#e2e8f0',
            bg='#101828'
        ).pack(side='left')
        tk.Label(
            header,
            text=f"{record.timestamp:.1f}s",
            font=("Helvetica", 11),
            fg='#64748b',
            bg='#101828'
        ).pack(side='right')

        tk.Frame(plate_frame, bg='#1e293b', height=1).pack(fill='x', pady=(10, 14))

        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        h, w = crop_rgb.shape[:2]
        max_w = 360
        if w > max_w:
            scale = max_w / w
            new_w = int(w * scale)
            new_h = int(h * scale)
            crop_rgb = cv2.resize(crop_rgb, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        img = Image.fromarray(crop_rgb)
        imgtk = ImageTk.PhotoImage(image=img)

        crop_label = tk.Label(plate_frame, image=imgtk, bg='#101828')
        crop_label.image = imgtk  # Keep reference
        crop_label.pack(pady=(0, 14))

        meta_row = tk.Frame(plate_frame, bg='#101828')
        meta_row.pack(fill='x')

        def _metric_block(parent: tk.Frame, title: str, value: str, color: str) -> None:
            block = tk.Frame(parent, bg='#101828')
            block.pack(side='left', expand=True, fill='x')
            tk.Label(block, text=title, font=("Helvetica", 9, "bold"), fg='#64748b', bg='#101828').pack(anchor='w')
            tk.Label(block, text=value, font=("Helvetica", 11, "bold"), fg=color, bg='#101828').pack(anchor='w')

        ocr_val = f"{record.ocr_confidence:.0%}" if record.ocr_confidence is not None else "N/A"
        det_val = f"{record.detection_confidence:.2f}" if record.detection_confidence is not None else "N/A"
        frame_val = str(record.frame_index)
        ocr_color = '#22d3ee' if (record.ocr_confidence or 0) >= 0.75 else '#f97316' if (record.ocr_confidence or 0) >= 0.5 else '#f43f5e'
        _metric_block(meta_row, "OCR", ocr_val, ocr_color)
        _metric_block(meta_row, "DET", det_val, '#38bdf8')
        _metric_block(meta_row, "FRAME", frame_val, '#94a3b8')

    def on_closing(self):
        """Handle window closing."""
        print("\n[info] Shutting down...")
        self.stop_event.set()
        deadline = time.monotonic() + 2.0
        for worker in (
            self.detection_thread,
            self.frame_grabber,
            self.ocr_worker,
        ):
            worker.join(timeout=max(0.0, deadline - time.monotonic()))
            if worker.is_alive():
                print(
                    f"[warn] {worker.name} did not stop before the shutdown timeout",
                    file=sys.stderr,
                )

        try:
            output_dir = CONFIG.OUTPUT_DIR
            output_dir.mkdir(parents=True, exist_ok=True)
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
                for record in self.committed_records
            ]
            summary_path = output_dir / "summary.json"
            summary_path.write_text(json.dumps(summary, indent=2))

            print(f"[done] Captured {len(self.committed_records)} unique plates")
            print(f"       Summary: {summary_path}")
        finally:
            self.root.destroy()

    def run(self):
        """Start the GUI application."""
        self.root.mainloop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GUI license plate detection from video, webcam, or RTSP",
        epilog="Edit the CONFIG block in rtsp.py to customize detection parameters."
    )
    parser.add_argument(
        "--stream",
        type=str,
        required=True,
        help="RTSP URL, local video path, or webcam index (for example: 0)",
    )
    parser.add_argument("--debug", action="store_true", help="Debug logging")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.stream.strip():
        print("[error] Missing stream URL", file=sys.stderr)
        return 1

    try:
        app = LicensePlateGUI(stream_url=args.stream, debug=args.debug)
        app.run()
        return 0
    except KeyboardInterrupt:
        print("\n[info] Interrupted by user")
        return 0
    except Exception as exc:
        print(f"[error] {exc}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

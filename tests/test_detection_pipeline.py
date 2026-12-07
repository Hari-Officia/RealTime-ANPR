import queue
import threading
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

import rtsp
import rtsp_gui


class DetectionPipelineTests(unittest.TestCase):
    def make_track(self, *, text: str = "", confidence: float = 0.0) -> rtsp.PendingTrack:
        crop = np.zeros((24, 96, 3), dtype=np.uint8)
        return rtsp.PendingTrack(
            tracker_id=1,
            first_seen_frame=10,
            last_seen_frame=10,
            last_seen_timestamp=1.0,
            best_confidence=0.8,
            best_bbox=(0, 0, 96, 24),
            current_bbox=(0, 0, 96, 24),
            best_crop=crop,
            best_frame_index=10,
            best_timestamp=1.0,
            ocr_text=text,
            ocr_confidence=confidence,
        )

    def make_gui(self, track: rtsp.PendingTrack, result: rtsp.OCRResult):
        app = rtsp_gui.LicensePlateGUI.__new__(rtsp_gui.LicensePlateGUI)
        app.pending_tracks = {track.tracker_id: track}
        app.committed_records = []
        app.debug = False
        app.ocr_result_queue = queue.Queue()
        app.ocr_result_queue.put(result)
        app.latest_detection_queue = queue.Queue(maxsize=1)
        app.display_queue = queue.Queue()
        app._schedule_ui = lambda callback: None
        app._update_detection_view_from_track = lambda *args, **kwargs: None
        return app

    def test_source_labels_hide_credentials_and_local_directories(self) -> None:
        credential_url = "".join(
            (
                "rtsp",
                "://",
                "user",
                ":",
                "fixture",
                "@",
                "example.invalid",
                "/stream",
                "?token=",
                "fixture",
            )
        )
        rtsp_label = rtsp.stream_display_name(credential_url)
        self.assertEqual(rtsp_label, "rtsp://<redacted>")
        self.assertNotIn("fixture", rtsp_label)
        self.assertEqual(
            rtsp.stream_display_name(r"C:\Private\traffic.mp4"),
            "traffic.mp4",
        )

    def test_in_flight_track_survives_stale_cleanup(self) -> None:
        track = self.make_track()
        track.ocr_in_flight = True
        pending = {track.tracker_id: track}
        stats = {"stale_tracks": 0}
        with tempfile.TemporaryDirectory() as output:
            rtsp._cleanup_stale_tracks(
                pending,
                float("inf"),
                type("Args", (), {"debug": False})(),
                stats,
                [],
                Path(output),
            )
        self.assertIn(track.tracker_id, pending)
        self.assertEqual(stats["stale_tracks"], 0)

    def test_local_video_capture_is_paced_to_source_fps(self) -> None:
        class FakeCapture:
            def __init__(self) -> None:
                self.remaining_frames = 3

            def isOpened(self) -> bool:
                return True

            def get(self, _property: int) -> float:
                return 20.0

            def read(self):
                if self.remaining_frames == 0:
                    return False, None
                self.remaining_frames -= 1
                return True, np.zeros((2, 2, 3), dtype=np.uint8)

            def release(self) -> None:
                pass

        capture = FakeCapture()

        class TestFrameGrabber(rtsp.FrameGrabber):
            def _open_capture(self):
                return capture

        with tempfile.TemporaryDirectory() as output:
            video_path = Path(output) / "paced.mp4"
            video_path.touch()
            frame_queue = queue.Queue(maxsize=10)
            grabber = TestFrameGrabber(
                stream_url=str(video_path),
                frame_queue=frame_queue,
                frame_stride=1,
                drop_oldest=False,
                stop_event=threading.Event(),
            )
            started = time.monotonic()
            grabber.start()
            grabber.join(timeout=2.0)
            elapsed = time.monotonic() - started

        self.assertFalse(grabber.is_alive())
        self.assertEqual(grabber.captured_frames, 3)
        self.assertGreaterEqual(elapsed, 0.08)

    def test_invalid_ocr_is_visible_but_not_counted(self) -> None:
        track = self.make_track()
        track.ocr_attempts = rtsp.CONFIG.MAX_OCR_ATTEMPTS
        track.ocr_in_flight = True
        result = rtsp.OCRResult(
            tracker_id=track.tracker_id,
            frame_index=10,
            timestamp=1.0,
            detection_confidence=0.8,
            text="AB1234",
            confidence=0.9,
            crop_bgr=track.best_crop,
        )
        app = self.make_gui(track, result)
        stats = {
            "ocr_failed": 0,
            "ocr_confidence_low": 0,
            "invalid_format": 0,
            "duplicate": 0,
        }
        with tempfile.TemporaryDirectory() as output:
            app._drain_ocr_results(stats, Path(output))

        self.assertEqual(app.committed_records, [])
        self.assertEqual(stats["invalid_format"], 1)
        event = app.latest_detection_queue.get_nowait()
        self.assertEqual(event.status, "Swiss plate format validation failed")
        self.assertEqual(event.crop_image.shape, track.best_crop.shape)

    def test_valid_ocr_creates_recognition_event(self) -> None:
        track = self.make_track()
        track.ocr_attempts = 1
        track.ocr_in_flight = True
        result = rtsp.OCRResult(
            tracker_id=track.tracker_id,
            frame_index=10,
            timestamp=1.0,
            detection_confidence=0.8,
            text="ZH123456",
            confidence=0.9,
            crop_bgr=track.best_crop,
        )
        app = self.make_gui(track, result)
        app.plates_count_label = None
        stats = {
            "ocr_failed": 0,
            "ocr_confidence_low": 0,
            "invalid_format": 0,
            "duplicate": 0,
        }
        with tempfile.TemporaryDirectory() as output:
            app._drain_ocr_results(stats, Path(output))

        self.assertEqual(len(app.committed_records), 1)
        self.assertTrue(track.committed)
        self.assertTrue(track.finalized)
        self.assertEqual(app.display_queue.qsize(), 1)
        self.assertEqual(app.latest_detection_queue.get_nowait().status, "OCR successful")


if __name__ == "__main__":
    unittest.main()

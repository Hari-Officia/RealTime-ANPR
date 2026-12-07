"""Direct GStreamer appsink capture for RTSP sources on Windows."""
from __future__ import annotations

import ctypes
import os
import shutil
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


_GST_MESSAGE_EOS = 1 << 0
_GST_MESSAGE_ERROR = 1 << 1
_GST_STATE_NULL = 1
_GST_STATE_PLAYING = 4
_DLL_DIRECTORY_HANDLES: list[object] = []
_DLL_DIRECTORY_PATHS: set[str] = set()


class _GError(ctypes.Structure):
    _fields_ = [
        ("domain", ctypes.c_uint),
        ("code", ctypes.c_int),
        ("message", ctypes.c_char_p),
    ]


def find_gstreamer_root() -> Optional[Path]:
    candidates = [
        os.environ.get("GSTREAMER"),
        os.environ.get("GSTREAMER_1_0_ROOT_MSVC_X86_64"),
        os.environ.get("GSTREAMER_ROOT"),
    ]
    gst_launch = shutil.which("gst-launch-1.0.exe") or shutil.which("gst-launch-1.0")
    if gst_launch:
        candidates.append(str(Path(gst_launch).resolve().parent.parent))

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        candidates.append(
            str(Path(local_app_data) / "Programs" / "GStreamer" / "1.0" / "msvc_x86_64")
        )
    candidates.extend(
        [
            r"C:\gstreamer\1.0\msvc_x86_64",
            r"C:\Program Files\GStreamer\1.0\msvc_x86_64",
        ]
    )

    for candidate in candidates:
        if not candidate:
            continue
        root = Path(candidate)
        if root.name.lower() == "bin":
            root = root.parent
        if (root / "bin" / "gstreamer-1.0-0.dll").is_file():
            return root
    return None


def gstreamer_runtime_available() -> bool:
    return find_gstreamer_root() is not None


class GStreamerAppSinkCapture:
    """VideoCapture-like reader that pulls BGR frames directly from appsink."""

    _PULL_TIMEOUT_NS = 250_000_000

    def __init__(self, pipeline_description: str, sink_name: str) -> None:
        if sys.platform != "win32":
            raise RuntimeError("The direct GStreamer appsink adapter currently supports Windows only.")

        root = find_gstreamer_root()
        if root is None:
            raise RuntimeError(
                "Direct GStreamer RTSP capture requires the GStreamer 1.0 MSVC x86_64 "
                "runtime. Install GStreamer with RTSP/H.264 plugins or set the GSTREAMER "
                "environment variable to its installation directory."
            )

        bin_dir = root / "bin"
        plugin_dir = root / "lib" / "gstreamer-1.0"
        if not plugin_dir.is_dir():
            raise RuntimeError(
                f"GStreamer plugin directory not found at {plugin_dir}; install the runtime plugins."
            )

        bin_path = str(bin_dir.resolve())
        if bin_path.casefold() not in _DLL_DIRECTORY_PATHS:
            _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(bin_path))
            _DLL_DIRECTORY_PATHS.add(bin_path.casefold())
        current_path = os.environ.get("PATH", "")
        if bin_path.casefold() not in {
            entry.casefold() for entry in current_path.split(os.pathsep)
        }:
            os.environ["PATH"] = os.pathsep.join([bin_path, current_path])
        os.environ.setdefault("GST_PLUGIN_SYSTEM_PATH_1_0", str(plugin_dir))
        os.environ["GST_DEBUG"] = "0"
        try:
            self._gst = ctypes.CDLL(str(bin_dir / "gstreamer-1.0-0.dll"))
            self._gst_app = ctypes.CDLL(str(bin_dir / "gstapp-1.0-0.dll"))
            self._glib = ctypes.CDLL(str(bin_dir / "glib-2.0-0.dll"))
        except OSError as exc:
            raise RuntimeError(
                f"Could not load GStreamer runtime libraries from {bin_dir}; "
                "verify the MSVC x86_64 installation."
            ) from exc

        self._configure_functions()
        self._pipeline = None
        self._sink = None
        self._bus = None
        self._opened = False
        self.last_error: Optional[str] = None
        self._gst.gst_init(None, None)

        error = ctypes.POINTER(_GError)()
        self._pipeline = self._gst.gst_parse_launch(
            pipeline_description.encode("utf-8"), ctypes.byref(error)
        )
        if error:
            self._glib.g_error_free(error)
            self.release()
            raise RuntimeError(
                "GStreamer could not parse the RTSP pipeline; verify required source, "
                "depayloader, parser, decoder, and appsink plugins."
            )
        if not self._pipeline:
            raise RuntimeError("GStreamer did not create an RTSP pipeline.")

        self._sink = self._gst.gst_bin_get_by_name(
            self._pipeline, sink_name.encode("utf-8")
        )
        if not self._sink:
            self.release()
            raise RuntimeError("The GStreamer pipeline does not contain its named appsink.")
        self._bus = self._gst.gst_element_get_bus(self._pipeline)

        state_result = self._gst.gst_element_set_state(
            self._pipeline, _GST_STATE_PLAYING
        )
        if state_result == 0:
            self.release()
            raise RuntimeError(
                "GStreamer could not start the RTSP pipeline; verify stream connectivity "
                "and installed plugins."
            )
        self._opened = True

    def _configure_functions(self) -> None:
        pointer = ctypes.c_void_p
        self._gst.gst_init.argtypes = [pointer, pointer]
        self._gst.gst_init.restype = None
        self._gst.gst_parse_launch.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.POINTER(_GError)),
        ]
        self._gst.gst_parse_launch.restype = pointer
        self._gst.gst_bin_get_by_name.argtypes = [pointer, ctypes.c_char_p]
        self._gst.gst_bin_get_by_name.restype = pointer
        self._gst.gst_element_get_bus.argtypes = [pointer]
        self._gst.gst_element_get_bus.restype = pointer
        self._gst.gst_element_set_state.argtypes = [pointer, ctypes.c_int]
        self._gst.gst_element_set_state.restype = ctypes.c_int
        self._gst.gst_object_unref.argtypes = [pointer]
        self._gst.gst_object_unref.restype = None
        self._gst.gst_mini_object_unref.argtypes = [pointer]
        self._gst.gst_mini_object_unref.restype = None
        self._gst.gst_sample_get_caps.argtypes = [pointer]
        self._gst.gst_sample_get_caps.restype = pointer
        self._gst.gst_sample_get_buffer.argtypes = [pointer]
        self._gst.gst_sample_get_buffer.restype = pointer
        self._gst.gst_caps_get_structure.argtypes = [pointer, ctypes.c_uint]
        self._gst.gst_caps_get_structure.restype = pointer
        self._gst.gst_structure_get_int.argtypes = [
            pointer,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int),
        ]
        self._gst.gst_structure_get_int.restype = ctypes.c_int
        self._gst.gst_buffer_extract.argtypes = [
            pointer,
            ctypes.c_size_t,
            pointer,
            ctypes.c_size_t,
        ]
        self._gst.gst_buffer_extract.restype = ctypes.c_size_t
        self._gst.gst_bus_timed_pop_filtered.argtypes = [
            pointer,
            ctypes.c_uint64,
            ctypes.c_uint,
        ]
        self._gst.gst_bus_timed_pop_filtered.restype = pointer
        self._gst.gst_message_parse_error.argtypes = [
            pointer,
            ctypes.POINTER(ctypes.POINTER(_GError)),
            ctypes.POINTER(ctypes.c_char_p),
        ]
        self._gst.gst_message_parse_error.restype = None
        self._glib.g_free.argtypes = [pointer]
        self._glib.g_free.restype = None
        self._gst_app.gst_app_sink_try_pull_sample.argtypes = [
            pointer,
            ctypes.c_uint64,
        ]
        self._gst_app.gst_app_sink_try_pull_sample.restype = pointer
        self._gst_app.gst_app_sink_is_eos.argtypes = [pointer]
        self._gst_app.gst_app_sink_is_eos.restype = ctypes.c_int
        self._glib.g_error_free.argtypes = [ctypes.POINTER(_GError)]
        self._glib.g_error_free.restype = None

    def isOpened(self) -> bool:
        return self._opened

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        self.last_error = None
        if not self._opened or not self._sink:
            return False, None

        while self._opened:
            sample = self._gst_app.gst_app_sink_try_pull_sample(
                self._sink, self._PULL_TIMEOUT_NS
            )
            if sample:
                try:
                    return True, self._sample_to_bgr(sample)
                except (RuntimeError, ValueError) as exc:
                    self.last_error = str(exc)
                    return False, None
                finally:
                    self._gst.gst_mini_object_unref(sample)

            if self._poll_bus_error():
                return False, None
            if self._gst_app.gst_app_sink_is_eos(self._sink):
                return False, None

        return False, None

    def _sample_to_bgr(self, sample: int) -> np.ndarray:
        caps = self._gst.gst_sample_get_caps(sample)
        buffer = self._gst.gst_sample_get_buffer(sample)
        if not caps or not buffer:
            raise RuntimeError("GStreamer appsink returned a sample without caps or a buffer.")

        structure = self._gst.gst_caps_get_structure(caps, 0)
        width = ctypes.c_int()
        height = ctypes.c_int()
        if (
            not structure
            or not self._gst.gst_structure_get_int(
                structure, b"width", ctypes.byref(width)
            )
            or not self._gst.gst_structure_get_int(
                structure, b"height", ctypes.byref(height)
            )
            or width.value <= 0
            or height.value <= 0
        ):
            raise RuntimeError("GStreamer appsink returned invalid video dimensions.")

        expected_size = width.value * height.value * 4
        frame_bgrx = np.empty((height.value, width.value, 4), dtype=np.uint8)
        extracted = self._gst.gst_buffer_extract(
            buffer,
            0,
            ctypes.c_void_p(frame_bgrx.ctypes.data),
            expected_size,
        )
        if extracted != expected_size:
            raise RuntimeError(
                "GStreamer returned an unexpected BGRx frame layout or buffer size."
            )
        return frame_bgrx[:, :, :3].copy()

    def _poll_bus_error(self) -> bool:
        if not self._bus:
            return False
        message = self._gst.gst_bus_timed_pop_filtered(self._bus, 0, _GST_MESSAGE_ERROR)
        if not message:
            message = self._gst.gst_bus_timed_pop_filtered(
                self._bus, 0, _GST_MESSAGE_EOS
            )
            if not message:
                return False
            self._gst.gst_mini_object_unref(message)
            return True
        try:
            error = ctypes.POINTER(_GError)()
            debug = ctypes.c_char_p()
            self._gst.gst_message_parse_error(
                message, ctypes.byref(error), ctypes.byref(debug)
            )
            if error:
                self._glib.g_error_free(error)
            if debug:
                self._glib.g_free(ctypes.cast(debug, ctypes.c_void_p))
            self.last_error = (
                "GStreamer reported an RTSP pipeline error; check stream "
                "connectivity and installed plugins."
            )
            return True
        finally:
            self._gst.gst_mini_object_unref(message)

    def release(self) -> None:
        self._opened = False
        if self._pipeline:
            self._gst.gst_element_set_state(self._pipeline, _GST_STATE_NULL)
        for attribute in ("_bus", "_sink", "_pipeline"):
            handle = getattr(self, attribute, None)
            if handle:
                self._gst.gst_object_unref(handle)
                setattr(self, attribute, None)

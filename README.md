# RealTime-ANPR

Real-time Automatic Number Plate Recognition (ANPR) system built with Python,
GStreamer, OpenCV, Ultralytics YOLO, and OCR for license plate detection and
recognition from video streams.

> **Scope:** Plate text is currently accepted only when it passes the
> application's Swiss plate-format validation. Other registration formats may
> be detected and read by OCR, but are shown as rejected and are not counted.

## Overview

RealTime-ANPR reads video from a local file, webcam, or RTSP source, detects
license plates with a fine-tuned Ultralytics YOLO model, extracts plate crops,
and sends those crops to Fast-Plate-OCR. It provides both a Tkinter GUI and a
command-line runner.

## Features

- Local video and webcam capture through OpenCV.
- RTSP capture through a direct GStreamer `appsink` adapter on Windows; it does
  not silently switch to FFmpeg when GStreamer is unavailable.
- YOLO plate detection, IoU-based track matching, and OCR on cropped plates.
- A bounded latest-frame queue that drops stale frames when processing cannot
  keep up. Local video input is paced to its reported frame rate.
- GUI live video, latest detection status, and history for accepted,
  non-duplicate recognitions. OCR failures and validation rejections show the
  detected crop and status but do not increment the counter.
- Optional `--debug` diagnostics and capture, processing, YOLO, and OCR timing
  summaries.
- Accepted results are written to `output/rtsp/summary.json`; recognized crops
  are saved under `output/rtsp/crops/`. These runtime outputs are ignored by
  Git.

## Technology

The verified Windows environment used Python 3.11.9, GStreamer 1.28.9,
OpenCV 4.12.0.88, Ultralytics 8.3.205, PyTorch 2.8.0 (CPU build),
Fast-Plate-OCR 1.0.2, ONNX Runtime 1.23.0, NumPy 2.2.6, and Pillow 11.3.0.
The direct dependency requirements are in `requirements.txt`; compatible
transitive versions may differ.

## Architecture

```text
Local video ─┐
Webcam ──────┼─> Capture thread
RTSP ────────┘     ├─ Local video/webcam: OpenCV
                    └─ RTSP: GStreamer pipeline -> appsink -> BGR frame
                                  |
                         Bounded latest-frame queue
                                  |
                    Python frame processing + YOLO
                                  |
                   IoU track matching + plate crop
                                  |
                      OCR worker (Fast-Plate-OCR)
                                  |
                  Swiss format / confidence / duplicate checks
                            /                 \
             GUI status and accepted history   CLI results
                                                  |
                                   JSON summary and accepted crops
```

RTSP uses `rtspsrc ! rtph264depay ! h264parse ! avdec_h264 ! videoconvert !
appsink`. The appsink adapter currently requests BGRx buffers and converts
them to OpenCV-compatible BGR frames. Local files and webcams use OpenCV's
FFmpeg and DirectShow backends respectively.

## Project layout

```text
RealTime-ANPR/
├── .gitignore
├── LICENSE
├── README.md
├── mediamtx.yml
├── requirements.txt
├── rtsp.py
├── rtsp_gui.py
├── gstreamer_capture.py
├── scripts/
│   └── download_weights.py
└── tests/
    └── test_detection_pipeline.py
```

The `detector_weights/` directory is created when weights are downloaded.
Generated output, local videos, and model weights are not committed.

## Installation (Windows PowerShell)

Use Python 3.11 (64-bit) and install the GStreamer MSVC x86_64 runtime with
the RTSP/H.264 plugins required below.

```powershell
git clone https://github.com/Hari-Officia/RealTime-ANPR.git
cd RealTime-ANPR

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Tkinter is included with the standard Windows Python installer. If it is
missing, install Python with Tcl/Tk support.

### GStreamer setup

Install the GStreamer **MSVC x86_64 runtime** from the
[official GStreamer downloads page](https://gstreamer.freedesktop.org/download/).
Include plugins that provide `rtspsrc`, `rtph264depay`, `h264parse`,
`avdec_h264`, and `appsink`. Verify the installation in PowerShell:

```powershell
gst-launch-1.0 --version
gst-inspect-1.0 rtspsrc
gst-inspect-1.0 rtph264depay
gst-inspect-1.0 h264parse
gst-inspect-1.0 avdec_h264
gst-inspect-1.0 appsink
```

The adapter checks `GSTREAMER`, `GSTREAMER_1_0_ROOT_MSVC_X86_64`,
`GSTREAMER_ROOT`, `PATH`, and standard Windows installation locations. If
GStreamer is installed elsewhere, set its root for the current PowerShell
session:

```powershell
$env:GSTREAMER = "C:\path\to\gstreamer\1.0\msvc_x86_64"
$env:Path = "$env:GSTREAMER\bin;$env:Path"
```

RTSP will fail with a clear error if the required runtime or plugins cannot be
loaded; the application does not silently fall back to another capture
backend.

The included `mediamtx.yml` is an optional local test configuration. It binds
RTSP to loopback and permits anonymous local publishers/readers; do not expose
that listener to an untrusted network.

## YOLO model weights

Weights are not included in this repository. The download script uses the
configured Hugging Face repository
`morsetechlab/yolov11-license-plate-detection` and saves the model under
`detector_weights/`:

```powershell
python .\scripts\download_weights.py --filename license-plate-finetune-v1x.pt
```

The expected default path is
`detector_weights/license-plate-finetune-v1x.pt`. The application checks for
that file and loads it with Ultralytics. To download a different available
variant, pass its filename; use `--force` to download it again. Review the
model repository's terms and redistribution permissions separately; model
weights are ignored by Git.

## Run

All commands require `--stream`. Use an existing local video path, a webcam
index, or your own RTSP URL; no camera URL is supplied by this project.

GUI with a local video:

```powershell
python .\rtsp_gui.py --stream "C:\path\to\video.mp4" --debug
```

CLI with a local video:

```powershell
python .\rtsp.py --stream "C:\path\to\video.mp4" --debug
```

Webcam:

```powershell
python .\rtsp_gui.py --stream 0
```

RTSP camera:

```powershell
python .\rtsp_gui.py --stream "rtsp://YOUR_CAMERA_URL"
```

Do not put camera credentials in source code or share them in logs. The
application redacts RTSP URLs in its source labels, but credentials may still
be processed by the RTSP client and should be handled as secrets. Debug logs
also include OCR candidate text, which may contain vehicle registration data;
review and redact logs before sharing them.

## Configuration and troubleshooting

- **Missing weights:** run the download command above and confirm the file is
  at the configured path before starting either entry point.
- **Video file not found or cannot open:** quote paths containing spaces and
  confirm the local OpenCV FFmpeg backend can decode the file.
- **RTSP cannot connect:** verify the camera URL and network access, then
  confirm the GStreamer runtime and all required plugins with `gst-inspect-1.0`.
  Credentials should not be pasted into issue reports.
- **Slow CPU processing:** CPU inference is not real-time on every machine.
  The queue intentionally drops stale frames to keep latency bounded. A CUDA
  capable PyTorch installation and supported GPU may improve throughput.
- **OCR failure/rejection:** use `--debug` to inspect detected crop dimensions,
  OCR candidate/confidence, and the final rejection reason. Low-confidence,
  empty, duplicate, or non-Swiss-format candidates do not enter accepted
  history or the plate count.
- **PowerShell activation is blocked:** use the project interpreter directly
  (`.\.venv\Scripts\python.exe`) or follow your organization's PowerShell
  execution policy guidance.

## Verified limitations

- Plate validation is Swiss-specific; other regional formats are rejected
  until support is implemented.
- On the available CPU, the supplied 4K/30 FPS, 60-second test video measured
  about 0.30 processed frames per second in the CLI and 0.21 in the GUI, with
  average YOLO times of 3.268 and 4.656 seconds respectively. These are
  measurements from that machine and video, not a general performance claim.
- OCR returned candidates for the tested UK-style plates, but they were
  rejected by Swiss validation. There was no labeled ground truth to verify
  transcription accuracy.
- RTSP appsink was smoke-tested with a generated GStreamer test frame. A live
  camera endpoint was not available for end-to-end testing.

## Planned improvements

- Add configurable validation for plate formats beyond Swiss registrations.
- Profile and optimize high-resolution CPU inference without reducing plate
  detail unnecessarily.
- Add labeled evaluation footage and metrics for detection and OCR accuracy.

## License and acknowledgements

The project is distributed under the MIT License; see `LICENSE` for the
existing copyright notices and terms. Ultralytics, Fast-Plate-OCR, OpenCV,
PyTorch, GStreamer, and the separately downloaded model remain subject to
their own licenses and terms. This repository does not claim ownership of
those third-party projects or model weights.

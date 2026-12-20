# 2D Biomechanical Knee Motion Analysis System

A modular, local-first **2D Sagittal Knee Biomechanical Motion Analysis System** built with Python, OpenCV, NumPy, SciPy, Pandas, Plotly, ReportLab, and FastAPI.

The system processes uploaded lower-limb movement videos (`MP4`, `AVI`, `MOV`) frame by frame using physical optical markers attached to three anatomical landmarks — **Greater Trochanter (HIP)**, **Lateral Femoral Epicondyle (KNEE)**, and **Lateral Malleolus (ANKLE)** — to compute knee joint angles, range of motion (ROM), signed angular velocity, angular acceleration, movement phases, completed repetition cycles, and multi-format analysis reports.

---

## Main Features

- **Frame-by-Frame Video Ingestion (`MP4`, `AVI`, `MOV`)**
  - Extracts frames sequentially while reading native video frame rate (`CAP_PROP_FPS`) and per-frame container presentation timestamps (`CAP_PROP_POS_MSEC`), falling back to nominal FPS timing only when container timestamps are unavailable.
  - Transcodes uploaded clips into keyframe-dense H.264 streams (`-g 12 -movflags +faststart`) served with HTTP Byte-Range (`206 Partial Content`) support for frame-accurate browser scrubbing.
- **Automatic Physical Marker Detection & Interactive Manual Calibration**
  - Automatically detects three marker visual modalities: **Dark-on-White Fiducials**, **Colored Stickers**, and **Bright / Retroreflective Markers**, solving for anatomically valid `HIP – KNEE – ANKLE` triplets with sub-pixel contrast-weighted centroid refinement.
  - Includes an interactive **Manual 3-Point Calibration Mode** allowing the user to click `HIP`, `KNEE`, and `ANKLE` directly on any reference frame when automatic initialization is affected by lighting, clothing, or background clutter.
- **Multi-Cue Optical Marker Tracking & Occlusion Handling**
  - Fuses forward-backward pyramidal Lucas-Kanade optical flow, local ROI marker re-detection, template normalized cross-correlation (NCC), kinematic segment-length gating, and a 2D constant-velocity Kalman filter.
  - Survives temporary marker occlusion via internal search-gate coasting for automatic re-acquisition while **never fabricating coordinates** — genuinely lost marker frames are recorded as `LOST` (`None`/`NaN`) with explicit dashboard and report warnings.
- **Biomechanical Kinematics & Signal Processing**
  - Computes exact planar vector joint angles:
    - $\mathbf{V}_1 = \mathbf{K} - \mathbf{H}$ (`HIP → KNEE` vector) and $\mathbf{V}_2 = \mathbf{K} - \mathbf{A}$ (`ANKLE → KNEE` vector)
    - $\theta_{\text{included}} = \arccos\left(\frac{\mathbf{V}_1 \cdot \mathbf{V}_2}{\|\mathbf{V}_1\| \cdot \|\mathbf{V}_2\|}\right) \times \frac{180^\circ}{\pi}$
    - $\theta_{\text{flexion}} = 180^\circ - \theta_{\text{included}}$ (`0°` = full knee extension, `90°` = `90°` flexion)
  - Applies zero-phase 4th-order dual-pass Butterworth low-pass filtering (configurable cutoff, default `6.0 Hz`, with adaptive Savitzky-Golay fallback on short segments) strictly within contiguous valid tracking runs without interpolating across missing marker gaps.
  - Differentiates using 2nd-order finite differences over actual per-frame timestamps to compute signed **Angular Velocity** (`°/s`, `+` flexion / `−` extension) and **Angular Acceleration** (`°/s²`).
- **Automatic Movement Phase & Completed Cycle Detection**
  - Classifies frames into five movement phases: *Initial Position*, *Knee Flexion*, *Maximum Flexion*, *Knee Extension*, and *Return to Initial Position*.
  - Identifies completed baseline-to-peak-to-baseline repetitions while excluding incomplete or cut-off movements.
  - Separates **objective biomechanical metrics** (SPARC spectral arc length, RMS angular jerk, inter-repetition ROM & peak velocity coefficient of variation, temporal symmetry ratio, valid frame coverage, apparent segment-length CV) from **heuristic composite indices** (`0–100`).
- **Interactive Dark Biomedical Dashboard**
  - Synchronized HTML5 `<video>` and High-DPI vector `<canvas>` overlay displaying markers, skeletal segments, live knee angle arc, motion trails, frame/time/confidence telemetry, frame-by-frame stepping (`-1F` / `+1F`), playback speed (`0.10×`–`2.00×`), and zoom/pan (`1.0×`–`5.0×`).
  - Fixed right-hand **Live Measurements** sidebar (Current Frame, Range of Motion, Movement Speed, Movement Performance, Live Marker Coordinates).
  - Five interactive **Plotly** graphs (*Knee Flexion vs. Time*, *Angular Velocity vs. Time*, *Angular Acceleration vs. Time*, *2D Sagittal Marker Trajectories*, *Repetition Analysis*) with synchronized playhead cursor and **click-any-point-to-seek** synchronization.
- **Data Export & Scientific Reporting**
  - **CSV**: Frame-by-frame coordinates, confidence scores, raw/filtered angles, velocity, acceleration, phases, and warning flags.
  - **Excel (`.xlsx`)**: Styled three-sheet workbook (*Executive Summary*, *Repetition Analysis*, *Frame Measurements* with conditional highlighting of flagged frames).
  - **PDF Report**: Multi-page ReportLab scientific report containing video parameters, marker tracking audit, mathematical methodology, kinematic summary tables, embedded high-DPI Matplotlib charts, quality indicators, and 2D biomechanical limitations.
  - **Annotated Video (`.mp4`)**: Full H.264 video rendered with tracked markers, skeletal vectors, knee angle arc, and telemetry HUD.

---

## Technologies and Libraries

| Layer | Technology / Package | Role in System |
|---|---|---|
| Backend API | **Python 3.10+**, **FastAPI**, **Uvicorn**, `python-multipart` | REST API endpoints, video upload handling, static asset & byte-range video serving |
| Computer Vision | **OpenCV (`opencv-python`)**, `imageio-ffmpeg` | Frame decoding, multi-scale fiducial/color/reflective blob detection, pyramidal Lucas-Kanade optical flow, H.264 transcoding & annotated video export |
| Numerical & Signal Processing | **NumPy**, **SciPy** | Vector dot-product angle math, Kalman state filtering, zero-phase Butterworth & Savitzky-Golay smoothing, peak detection, SPARC smoothness |
| Data & Reporting | **Pandas**, **OpenPyXL**, **ReportLab**, **Matplotlib** | Tabular data structuring, formatted multi-sheet Excel export, static report figures, multi-page PDF generation |
| Interactive Frontend | **HTML5**, **CSS3**, **Vanilla ES6 JavaScript**, **Plotly (`plotly.min.js`)** | Real-time 60Hz video/canvas vector overlay, manual 3-point calibration UI, interactive click-to-seek telemetry charts (offline-bundled) |
| Testing | **Pytest**, **HTTPX** | Automated unit tests for vector geometry, occlusion integrity, velocity sign, incomplete-cycle exclusion, and FastAPI endpoint integration |

---

## Project Structure

```text
2D-Biomechanical-Knee-Motion-Analysis/
├── app.py                         # FastAPI application server & CLI entrypoint
├── Dockerfile                     # Production container image (OpenCV + FFmpeg + FastAPI)
├── .dockerignore                  # Container build exclusions
├── render.yaml                    # Render Docker web-service deployment blueprint
├── .env.example                   # Environment variable configuration template
├── requirements.txt               # Python dependencies
├── run.bat                        # Windows convenience launcher
├── README.md                      # Project documentation
├── .gitignore                     # Excludes virtual environments, caches, and private videos
├── engine/
│   ├── __init__.py
│   ├── models.py                  # Dataclasses & anatomical marker definitions
│   ├── video_processor.py         # Video validation, PTS extraction, H.264 preview & annotated video renderer
│   ├── marker_detection.py        # Automatic physical marker detection & anatomical triplet solver
│   ├── marker_tracking.py         # Multi-cue optical flow + ROI re-detection + Kalman tracker
│   ├── biomechanics.py            # Joint angle math, zero-phase filtering, derivatives, SPARC & quality metrics
│   ├── repetition_detector.py     # 5-phase state labeling & completed repetition cycle detector
│   ├── visualization.py           # Plotly dashboard chart specs & Matplotlib PDF chart renderers
│   ├── report_exporter.py         # CSV, Excel (.xlsx), and ReportLab PDF generators
│   └── pipeline.py                # End-to-end session manager & manual recalibration pipeline
├── static/
│   ├── index.html                 # Biomedical analysis workstation layout
│   ├── styles.css                 # Dark charcoal/cyan responsive UI styles
│   ├── app.js                     # Video-canvas overlay sync, zoom/pan, calibration & Plotly event bindings
│   └── vendor/
│       └── plotly.min.js          # Bundled offline Plotly.js library
└── tests/
    └── test_biomechanics_and_pipeline.py
```

---

## Installation Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/MO-104/2D-Biomechanical-Knee-Motion-Analysis.git
   cd 2D-Biomechanical-Knee-Motion-Analysis
   ```

2. **Create and activate a Python virtual environment (Python 3.10–3.12 recommended):**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## How to Run the Application

Start the local FastAPI server:

```bash
python app.py --host 127.0.0.1 --port 8000
```

*(On Windows with `.venv` created in the project root, you can also run `run.bat`.)*

Open **http://127.0.0.1:8000** in a modern web browser (Chrome, Edge, or Firefox).

### Running Automated Tests

```bash
pytest -v
```

### Docker & Cloud Deployment

Build and run with Docker locally (exposes port `7860` by default, configurable via `PORT`):

```bash
docker build -t knee-biomechanics-2d .
docker run --rm -p 7860:7860 knee-biomechanics-2d
```

Open **http://127.0.0.1:7860**. The same `Dockerfile` deploys directly to **Hugging Face Spaces (Docker SDK)** and **Render (Docker Web Service via `render.yaml`)**.

---

## Usage Instructions

1. **Marker Placement & Recording Setup:**
   - Attach three high-contrast physical markers (e.g., dark circular fiducials on white backing patches, colored stickers, or bright reflective dots) to the lateral side of the lower limb:
     - **Marker 1 — HIP:** Greater Trochanter (proximal femur).
     - **Marker 2 — KNEE:** Lateral Femoral Epicondyle (knee joint center).
     - **Marker 3 — ANKLE:** Lateral Malleolus (distal lower leg).
   - Record the movement from a perpendicular side-view (sagittal plane) camera orientation in `MP4`, `AVI`, or `MOV` format.
2. **Upload & Configure Analysis:**
   - Select the **Marker Type** (*Auto-Detect*, *Dark-on-White Fiducial*, *Colored Sticker*, or *Reflective / Bright*) and low-pass **Filter (Hz)** cutoff (default `6.0 Hz`), then click **Upload Video (MP4 / AVI / MOV)** or drag and drop the file onto the upload card.
3. **Interactive Inspection:**
   - Use **Play / Pause** (`Space`), **-1F / +1F** (`←` / `→` arrow keys), playback **Speed**, the timeline slider, and **Zoom / Pan** (mouse wheel + drag) to inspect tracking frame by frame while monitoring the **Live Measurements** right sidebar.
   - Click any point on **Graphs 1–5** (or any row button in the **Completed Repetition Cycles** table) to jump the video directly to that frame.
4. **Manual 3-Point Calibration (When Needed):**
   - If automatic detection fails or misidentifies a marker due to clothing, lighting, or background clutter, navigate to the desired reference frame, click **Manual 3-Pt Calibration**, click **HIP → KNEE → ANKLE** directly on the video canvas, and click **Initialize Tracking**.
5. **Export Results:**
   - Use the top export toolbar to download **CSV**, **Excel**, **PDF Report**, or **Annotated Video**.

---

## Limitations

- **2D Sagittal-Plane Approximation:** This software performs single-camera two-dimensional planar analysis and is **not** a clinical 3D motion capture system. Measurements have not been clinically validated for medical diagnosis.
- **Perspective & Out-of-Plane Motion:** Camera tilt, lens distortion, non-perpendicular alignment, or out-of-plane hip abduction/internal rotation alter apparent 2D segment lengths and projected joint angles.
- **Soft-Tissue & Garment Artifact:** Markers mounted on skin or loose clothing shift relative to underlying skeletal landmarks during high-flexion movement, and loose upper garments may temporarily occlude the hip marker near peak hip flexion.

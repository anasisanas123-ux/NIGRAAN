# NIGRAAN — AI Campus Surveillance System

NIGRAAN (Urdu for "the one who watches over") is a final-year project that turns
ordinary webcams and CCTV cameras into a smart campus security system. It
recognises enrolled students and staff by face in real time, gives everyone else
a stable **Unknown** ID, follows people across cameras, and keeps a clean log of
who arrived, where, and for how long. A web dashboard shows the live cameras,
logs, alerts and reports.

## Features

**Face recognition**
- Real-time recognition with SCRFD (face detector) and AdaFace, on an NVIDIA GPU.
  ArcFace is used when the AdaFace file is missing.
- Works on front and side views (up to about 75°). Side views must pass stricter
  checks, so a turned face is not given the wrong name.
- Everyone enrolled in the database is shown by name. Anyone else gets an Unknown
  ID (`UNK-001`, `UNK-002`, ...) that stays the same when they come back.
- Several people in view each keep their own ID, including look-alikes such as
  siblings.
- Person tracking (YOLO11s fine-tuned for high cameras and crowds, + BoT-SORT) and body re-identification (fine-tuned PersonViT + OSNet) keep a
  person's identity while their face is turned away.
- Works with USB webcams and IP/CCTV cameras (RTSP).
- Recognition zones: draw an area on a camera, and only people inside it are
  recognised and logged.

**Enrollment**
- Guided enrollment from the dashboard: 12 face angles (front, left, right, up,
  down and in between), captured from any camera, including CCTV.
- New photos are added to a person's existing data and never replace it. Every
  photo is checked; unusable ones (no face, too dark, blurry or too small) are
  rejected with the reason.

**Logs and alerts**
- One log per visit, not one per frame: *Entered*, *Reappeared*, *Camera change*
  and *Exit* (with how long the person stayed).
- A poor view of an enrolled person (head down, dim light, too close) is held
  until the face is clear, instead of being logged as a new unknown person.
- Unknown-arrival alerts have a cooldown, so phones and devices are not spammed.
- Dashboard statistics count distinct people, not detections.

**More modules** (details in [Add-on features](#add-on-features)): notifications
(sound, pop-up, email, SMS), attendance, recording, appearance search, exam mode,
restricted areas, expired-visitor alerts, and violence and weapon detection
(Activity Review).

## Tech stack

| Part | Technology |
|---|---|
| AI engine | Python 3.11, Flask (port 5001), OpenCV, PyTorch, ONNX Runtime GPU |
| Models | InsightFace antelopev2 (SCRFD), AdaFace IR101, YOLO11s (fine-tuned) + BoT-SORT, PersonViT-S + OSNet (fine-tuned), X3D-M (violence), YOLO11s (weapons), CLIP (appearance search) |
| Dashboard | Node.js, Express, Socket.IO (port 3000) |
| Database | MongoDB |

```
Webcam / CCTV (RTSP)
   └─> camera_stream ─> camera_worker: person detection + tracking
                          ─> face detection + AdaFace match ─> body Re-ID
                          ─> presence events (entered / exit / ...)
   └─> engine_api (Flask :5001) ─> dashboard (Express :3000, Socket.IO) ─> browser
                                     └─> MongoDB (people, logs, unknowns, attendance)
```

Tested on Windows 11 with an NVIDIA RTX 3050 (8 GB), a USB webcam and a Dahua-based
IP camera.

## First-time setup (new PC)

Run all commands from this project folder.

Install first:

- **Python 3.11** (python.org; newer versions do not work with the pinned packages)
- **Node.js 20 LTS** or newer
- **MongoDB Community Server**, installed as a Windows service
- **NVIDIA GPU driver** for real-time face recognition (without a GPU it runs on
  the CPU, much more slowly). No separate CUDA install is needed.

Then, from the project folder:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

The script creates `venv`, installs the Python packages (about 3 GB), downloads
and verifies the person Re-ID model into `models/`, creates `.env` and
`dashboard/.env` from the `.env.example` files, installs the dashboard packages
and runs the tests. It is safe to run again.

After setup:

1. Optional second camera: put its RTSP address in `.env` (examples inside).
   Camera A is the PC webcam, device `0` in `config.py`; change it if your
   webcam is a different device (for example when OBS Virtual Camera is installed).
2. Better face recognition: run `venv\Scripts\python.exe tools\prepare_face_model.py` once
   (downloads about 260 MB). Without it the engine uses ArcFace. See `docs/ACCURACY.md`.
3. Start the project (below), open the dashboard and enroll your face on the
   **Enroll** page. Face data and photos are never stored in the repository.

<details><summary>Manual setup (what the script does)</summary>

```powershell
py -3.11 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
# insightface also installs the CPU-only onnxruntime, which overwrites the GPU
# build in the same folder. Keep only the GPU build:
.\venv\Scripts\python.exe -m pip uninstall -y onnxruntime onnxruntime-gpu
.\venv\Scripts\python.exe -m pip install --no-deps onnxruntime-gpu==1.20.2
.\venv\Scripts\python.exe scripts\download_models.py
copy .env.example .env
copy dashboard\.env.example dashboard\.env
cd dashboard; npm ci; cd ..
```

`pip check` then reports that insightface requires `onnxruntime`; the GPU build
provides the same module, so this message is expected.
</details>

YOLO and InsightFace weights download automatically on first start. Weapon and
violence models are optional; see `docs/`. Measured results are in `docs/ACCURACY.md`. How false alerts are kept down: `docs/FALSE_ALERTS.md`.

## Start

```powershell
.\venv\Scripts\python.exe main.py
```

In a second terminal:

```powershell
cd dashboard
npm start
```

Open http://localhost:3000 and refresh with Ctrl+F5 after a dashboard update.
Use **Set zones** under a live camera to draw recognition and restricted areas.
To restart both already-running project services:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/restart_project_engines.ps1
```

Set `SHOW_DESKTOP_WINDOWS=0` in `.env` to run only the dashboard preview, without
OpenCV desktop windows. Startup logs from the restart script are in `data/logs/`.

## Add-on features

None of these change face recognition, Re-ID or tracking.

| Feature | Where | Notes |
|---|---|---|
| Alert notifications | top bar (Sound on/off), Activity Review (test button) | Sound and pop-ups work out of the box. Email (SMTP) and SMS (Twilio) are optional: fill in the commented settings in `dashboard/.env`. |
| Attendance | **Attendance** tab | Create a class (camera, days, times, students). Students recognised on that camera are marked present or late; staff can correct entries; CSV export. Uses the engine's sightings log (`/sightings`), stored in MongoDB. |
| Recording | **Recordings** tab | Start/stop per camera. H.264 MP4 files in `data/recordings/<camera>/`, split every 10 minutes. |
| Appearance search | **Recordings** tab | Search recordings or uploaded videos by description ("red hoodie", "glasses"), clothing colour, or a photo (face + look). Runs in `search_service.py`, which the dashboard starts on demand on 127.0.0.1:5002. CLIP weights (~600 MB) download into `data/models/clip` on first use. |
| Exam mode | **Exam** tab, opens its own window | Flags a visible phone, looking around, leaving a seat, and students too close, with snapshots and a saved report in `data/exams/` (reports can be deleted). Face recognition is paused on the exam camera while the exam runs; students are numbered by seat (S1, S2, ...). The pose model downloads on first use (~6 MB). Thresholds are `EXAM_*` in `config.py`. |
| Restricted areas | **Set zones** under a camera; log on the **Zones** tab | Each area is always closed or open during set hours. While closed, anyone inside is alerted and logged (entry, exit, people, snapshot) in `data/restricted_log/`. Uses its own person detector, so it works without recognition and outside the recognition zone. |
| Unknown people | **Unknowns** in the top bar | See unknown people with their pictures; delete one or all (pictures, face and body data, log entries) |
| Restart | **Restart** in the top bar | Restart the cameras and AI engine, also after a crash; a running recording or exam is saved first |
| Detection switches | **Live** tab, above the cameras | One switch each for weapon detection, violence detection and every trained detector (hard hat, fire and smoke, ...). They change the same settings as the Modules window. |
| Modules | **⚙ Modules** in the top bar | Switch optional features on or off (weapon, violence, restricted areas, rapid movement, expired visitor, attendance, exam, recording, appearance search, custom detectors, gait). A switched-off feature stops analysing frames and its pages are hidden. Saved in `data/module_settings.json`. |
| Custom detector training | **Training** tab | Upload a labelled YOLO zip (Roboflow/Kaggle export) for objects such as hard hats, vests, guns or ID cards, or a zip of `Fight/` and `NonFight/` video clips for violence. Labels are checked, a 70/20/10 split is made if needed, training runs with live progress, and a report says how many of every 100 new pictures it judged correctly and picks the alert level. Deploy it to the cameras, choose which classes alert, and roll back to any version. Runs in `trainer_service.py` (127.0.0.1:5003, started on demand) or on another GPU machine (`TRAINER_URL` in `dashboard/.env`). Data in `data/training/` and `data/custom_models/`. |
| Expired visitor alert | automatic | A checked-out or expired visitor seen again raises an alert. Their face data is kept in `data/visitor_watchlist/` for `VISITOR_WATCHLIST_KEEP_DAYS` (7) days, then deleted. |

## Layout

| Location | Purpose |
|---|---|
| `main.py` | Starts the AI engine |
| `config.py` | Camera, recognition and processing settings |
| `python_engine/runtime.py` | Model composition and application lifecycle |
| `python_engine/camera_stream.py`, `frame_buffer.py` | Unique captured frames, reconnects, bounded transport |
| `python_engine/camera_worker.py` | Existing tracking and identity decisions |
| `python_engine/preview.py`, `display.py` | Independent previews and desktop display |
| `python_engine/engine_api.py` | Dashboard APIs, shared JPEG encoding and health |
| `python_engine/training/`, `trainer_service.py` | Dataset import, training jobs and evaluation for the Training tab |
| `python_engine/custom_detectors.py`, `violence_versions.py` | Deployed custom detectors and violence model versions |
| `dashboard/` | Express app and browser UI |
| `tests/` | Automated offline regressions |
| `scripts/` | Setup, model download, restart and diagnostic utilities |
| `docs/` | Setup, recognition, behavior and evaluation guides; `docs/report/` has the project and viva guide, presentation, script and report corrections |
| `models/` | OSNet Re-ID weights: the original (downloaded by setup) and `osnet_nigraan_multicam.pth` (fine-tuned; used when present) |
| `data/` | Persistent galleries, enrollment images, local models and logs |

Occasional-use scripts, run from the project folder: `tools/enroll_from_cctv.py`, `tools/capture_from_cctv.py` and `tools/check_embeddings.py`
(command-line enrollment), `tools/evaluate_faces.py`, `tools/evaluate_reid.py` and
`tools/evaluate_gait.py` (evaluation), `tools/download_violence_model.py`, `tools/prepare_weapon_model.py`,
`tools/prepare_face_model.py`, `tools/verify_weapon_model.py` and `tools/verify_behavior_model.py` (optional models).
Earlier versions and removed legacy code are in the Git history.

## Camera performance

- Each inference worker processes a capture sequence at most once.
- AI analysis runs at most `AI_MAX_FPS=12` times per second per camera, which
  leaves CPU free for the dashboard and the optional models. The video preview
  is not limited by this.
- Face checks are limited to once every `FACE_INFERENCE_INTERVAL=0.1` seconds
  per camera; person tracking continues between those checks. Confirmation still
  requires three matching observations using distinct source frames, or two when
  both are clear and score at least `FACE_STRONG_MATCH=0.75`.
- USB cameras request 25 FPS at the configured resolution. `USB_CAMERA_MJPEG`
  is enabled because uncompressed YUY2 limits many USB webcams to 5-10 FPS at
  720p/1080p; it falls back to the default format if MJPEG capture fails.
- Preview delivery runs independently, up to `PREVIEW_FPS=20`, preserving aspect
  ratio. It does not lower the resolution used by the recognition models.
- Stale person overlays disappear after `OVERLAY_MAX_AGE=1.5` seconds, or on a
  reconnect/deleted identity. Fresh video may continue while AI catches up.
- Browser viewers share JPEGs; desktop windows reuse the same rendered previews.
- One latest-result slot per camera prevents a backlog and camera starvation.
- The dashboard shows preview and AI FPS separately. Hover for capture FPS,
  inference time and result age. `/api/cameras/health` also exposes person/face
  inference milliseconds and skipped source-frame counts.
- Skipping source frames under load is intentional: latency takes precedence
  over analyzing old frames. This does not establish crowded-campus throughput.

Keep `FRAME_SKIP=1` for normal operation. Lowering person-detector resolution or
identity thresholds is not part of this optimization because it can reduce
distant-person detection or increase false matches.

## Validation

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
node --test tests/alert-notifier.test.cjs tests/attendance.test.cjs tests/capture-camera.test.cjs tests/detection-log.test.cjs tests/student-deletion.test.cjs tests/student-enrollment.test.cjs tests/zone-editor.test.cjs
```

Use [the CCTV guide](docs/CCTV_RECOGNITION_GUIDE.md) and `tools/evaluate_faces.py` for
local recognition evaluation. Other guides are in [docs](docs/).
See [performance notes](docs/PERFORMANCE_REFACTOR.md) for the live measurements,
refactor details and validation limits.

The completed 2.5 GiB PyTorch installation wheel can be removed once the installed
environment is verified. It is not needed to run the application. The setup
script can download pinned versions again if reinstalling becomes necessary.
Keep `venv/`, model weights and biometric galleries locally; they are not cleanup
targets. Optional formatting tools are listed in `requirements-dev.txt`.

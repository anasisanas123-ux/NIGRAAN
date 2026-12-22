# NIGRAAN — Complete Project Documentation

**AI campus surveillance system** · Final Year Project · December 2026

NIGRAAN (Urdu for "the one who watches over") turns ordinary webcams and CCTV
cameras into a smart security system. It recognises enrolled students and staff
by face, gives every stranger a stable *Unknown* ID, follows people across
cameras, logs who was where and for how long, and raises alerts for weapons,
fights, restricted areas, missing safety gear and more. A web dashboard shows the
live cameras, logs, alerts and reports. Administrators can also **train their own
detectors** from the dashboard, without writing code.

---

## Contents

1. System overview and architecture
2. Technology stack and hardware
3. The live camera pipeline, step by step
4. Face recognition (SCRFD + ArcFace)
5. Person detection and tracking (YOLOv8 + BoT-SORT)
6. Body re-identification (OSNet)
7. Unknown people: IDs, galleries and merging
8. Enrollment
9. Presence events, logs and recognition zones
10. Add-on modules (weapon, violence, custom detectors, restricted areas,
    rapid movement, expired visitor, attendance, exam mode, recording,
    appearance search, gait, notifications)
11. The Modules panel (feature switches)
12. The custom training system
13. Training we performed and the results
14. Performance optimisation and crowded scenes
15. Testing and validation
16. Data, privacy, security and deployment
17. Limitations and future work
18. Glossary of metrics

---

## 1. System overview and architecture

NIGRAAN is made of four cooperating programs on one PC:

| Program | Language | Port | Job |
|---|---|---|---|
| **AI engine** (`main.py` → `python_engine/`) | Python 3.11, Flask | 5001 | Reads cameras, runs every AI model, serves video previews and results |
| **Dashboard** (`dashboard/`) | Node.js, Express, Socket.IO | 3000 | Web interface, REST API, live events, database access, notifications |
| **Search service** (`search_service.py`) | Python | 5002 | Appearance search over recordings; started by the dashboard on demand |
| **Trainer service** (`trainer_service.py`) | Python | 5003 | Dataset import and model training; started by the dashboard on demand |

A **MongoDB** database stores people, detection logs, unknown IDs, visitors and
attendance. Face embeddings and galleries are stored as files in `data/`.

```
 Webcam / CCTV (RTSP)
   │
   ▼
 camera_stream ──► camera_worker (per camera)
   │                 ├─ person detection + tracking (YOLOv8s + BoT-SORT)
   │                 ├─ face detection + recognition (SCRFD + ArcFace)
   │                 ├─ body re-identification (OSNet)
   │                 └─ presence events (Entered / Reappeared / Camera change / Exit)
   │
   ├──► preview loop ─► activity models on raw frames
   │                    (weapon, violence, custom detectors, restricted areas,
   │                     exam mode, recording)
   ▼
 engine_api (Flask :5001) ──HTTP──► dashboard (Express :3000) ──Socket.IO──► browser
                                     │        └─► MongoDB
                                     ├─► search_service (:5002)
                                     └─► trainer_service (:5003)
```

**Design principle.** Face recognition, tracking and logging are the *core*.
Every other feature is an add-on that only reads the frames or the finished
recognition results, never changes them, and can be switched off.

---

## 2. Technology stack and hardware

| Area | Technology |
|---|---|
| Face detection | SCRFD-10G (InsightFace *antelopev2* pack), ONNX Runtime GPU |
| Face recognition | ArcFace ResNet-100 (`glintr100`, trained on Glint360K), 512-D embeddings |
| Head pose | InsightFace 3D 68-point landmark model (`1k3d68`) |
| Person detection | YOLOv8s (COCO "person"), PyTorch, FP16 on GPU |
| Tracking | BoT-SORT (Ultralytics), custom config `botsort_nigraan.yaml` |
| Body Re-ID | OSNet x1.0 trained on MSMT17 (torchreid), 512-D |
| Weapons | YOLO11n detector (gun, knife), ONNX Runtime GPU — **retrained by us** |
| Violence | X3D-M video network (PyTorchVideo), RWF-2000 — **fine-tuned by us** |
| Custom detectors | Any Ultralytics YOLO model trained in the Training tab (e.g. hard hats) |
| Exam mode | YOLO11n-pose (keypoints) + YOLOv8s (cell phone class) |
| Appearance search | OpenCLIP ViT-B/32 (LAION-2B) + YOLO + ByteTrack + ArcFace |
| Recording | FFmpeg H.264 (libx264, or NVIDIA NVENC) |
| Dashboard | Node.js 20, Express 5, Socket.IO, MongoDB |

**Development machine:** MSI Katana GF76 laptop, NVIDIA RTX 3070 Laptop GPU
(8 GB), Windows 11, PyTorch 2.4.1 + CUDA 12.1, Ultralytics 8.4.68,
ONNX Runtime GPU 1.20.2.

---

## 3. The live camera pipeline, step by step

For every camera the engine runs these steps continuously:

1. **Capture** (`camera_stream.py`). Frames are read at up to 25 FPS
   (USB cameras use MJPEG so 1080p is not limited to 5–10 FPS). Each frame gets
   a sequence number, so no frame is analysed twice. The stream reconnects by
   itself if a camera drops.
2. **Rate limit.** AI analysis runs at most `AI_MAX_FPS = 12` times per second
   per camera. If the AI is busy, old frames are skipped on purpose: the newest
   frame is always more useful than a backlog.
3. **Person detection and tracking** on every analysed frame (section 5). Each
   person gets a camera-local track ID.
4. **Face detection and recognition** at most every `0.2 s` per camera
   (section 4). Faces are matched to tracks by position.
5. **Body Re-ID** samples each track about every `0.4 s` (section 6), so a
   person keeps their identity when their face is turned away.
6. **Identity decision** (`camera_worker.py`). Combines face, body and track
   history. A name is only shown after **3 matching face observations from
   different frames** (`FACE_CONFIRM_OBSERVATIONS = 3`).
7. **Presence events** (`presence_events.py`). Turns per-frame results into
   one log per visit: *Entered*, *Reappeared*, *Camera change*, *Exit* (with
   duration). These are sent to the dashboard and stored in MongoDB.
8. **Preview.** A separate loop draws boxes and names and serves JPEGs at up to
   20 FPS to the browser. The same raw frames feed the activity models (weapon,
   violence, custom detectors, restricted areas, exam, recording), which run in
   their own background threads so they never slow down recognition.

---

## 4. Face recognition (SCRFD + ArcFace)

### 4.1 Detection — SCRFD
**SCRFD** (*Sample and Computation Redistribution for Face Detection*) is a
one-stage face detector that redistributes computation across the network's
scales, so it finds small faces efficiently. We use the 10-GFLOP version at an
input size of **1280 × 1280**. For every face it returns a box, a confidence
score and **5 landmarks** (two eyes, nose, two mouth corners).

Faces of people far away are tiny in a 1080p frame. So every `0.8 s`, up to 4
person boxes are also cropped and re-scanned at 640 × 640, which finds faces
the full-frame pass missed. A face already found is not analysed twice.

### 4.2 Alignment and embedding — ArcFace
1. The 5 landmarks are used for a **similarity transform** that rotates and
   scales the face into a standard 112 × 112 position (eyes and mouth always
   in the same place).
2. The aligned face goes through **ArcFace ResNet-100** (`glintr100`). ArcFace
   is trained with an *additive angular margin loss*: it pushes embeddings of
   the same person together and different people apart on a hypersphere.
3. The output is a **512-number vector (embedding)**, normalised to length 1.

### 4.3 Matching
Two faces are compared with **cosine similarity** (dot product of the unit
vectors; 1 = identical, 0 = unrelated). The new embedding is compared with every
enrolled embedding in one matrix multiplication.

| Rule | Value |
|---|---|
| Match threshold (clear frontal face) | 0.60 |
| Side view (up to 75°) | 0.65, and a larger margin (0.08) |
| Soft / slightly blurry face | 0.70 |
| **Open-set margin:** best match must beat the second-best person by | 0.05 |
| Confirmation | 3 matching observations from distinct frames |

The margin rule is what keeps look-alikes (for example siblings) apart: if two
enrolled people are almost equally similar, the system does not guess.

### 4.4 Quality gates (`face_quality.py`)
A face is only used for naming if it passes all checks:
- size at least **60 px** (shorter side) and detector score at least 0.65;
- brightness between 25 and 235, not severely blurred (Laplacian sharpness);
- head pose (from the 3D landmark model) within 45° for normal matching, up to
  75° with the stricter side-view rules.

**Poor view of an enrolled person.** If a face fails these checks but is at
least 40 px and still resembles an enrolled person (similarity ≥ 0.45), the
track is *held* as "being confirmed" instead of being logged as a new unknown.
It is never named from such a face.

---

## 5. Person detection and tracking (YOLOv8 + BoT-SORT)

**YOLOv8s** (*You Only Look Once*, small) is a one-stage, anchor-free object
detector. It divides the image into a grid at three scales and predicts boxes
and classes in one pass. We only keep the COCO class "person", run at
**1280 px** input (to see distant people) with a low confidence of **0.10**
(the tracker filters weak boxes), in **FP16** on the GPU.

**BoT-SORT** links detections over time into tracks:
1. A **Kalman filter** predicts where each existing track should be in the next
   frame (position, size and velocity).
2. **Camera-motion compensation** corrects the prediction if the camera moves.
3. New detections are matched to predictions by box overlap (IoU) using the
   **Hungarian algorithm** (optimal one-to-one assignment).
4. Unmatched detections start new tracks; tracks missing for too long end.

Track IDs only live on one camera. Identity across cameras and over time comes
from faces and Re-ID.

---

## 6. Body re-identification (OSNet)

**OSNet** (*Omni-Scale Network*) learns features at several scales at once
(small details like a logo and large patterns like clothing colour) and mixes
them with a learned *aggregation gate*. We use OSNet x1.0 trained on
**MSMT17**, a large multi-camera person dataset.

Pipeline per person crop:
1. Reject crops narrower than 30 px, shorter than 60 px, or severely blurred.
2. Resize to **256 × 128**, normalise (ImageNet mean/std) — done on the GPU.
3. Run OSNet on the crop **and its mirror image** and average the two
   (*flip test*), so the result does not depend on which side faces the camera.
4. Output: a 512-D embedding, compared with cosine similarity.

| Rule | Value |
|---|---|
| Same-camera match | ≥ 0.85 |
| Cross-camera match | ≥ 0.88 |
| Margin over the second-best ID | 0.12 |
| Frames to confirm | 3 |
| Before creating a new unknown ID | 8 frames over at least 6 s |
| Embeddings kept per ID | 20 |

Faces always win over bodies. Body Re-ID mainly keeps an identity while the
face is not visible, and links an unknown person between cameras.

---

## 7. Unknown people: IDs, galleries and merging

- Anyone not enrolled gets an ID **UNK-001, UNK-002 …** (`reid_manager.py`).
- Each unknown ID keeps a **face gallery** (`anonymous_face_reid.py`) of ArcFace
  embeddings. A returning stranger is matched to their old ID at similarity
  ≥ 0.66 (with a margin of 0.08). New samples are only added if they are
  ≥ 0.70 similar, so the gallery is not polluted.
- **Merging duplicates.** Sometimes one person gets two IDs (e.g. seen first by
  body on CCTV, then by face on the webcam). If, on one track, the face says
  UNK-012 while the body strongly says UNK-011, that disagreement is evidence
  that both are the same person, and the IDs are merged into the older one.
  Merged IDs are remembered as aliases, so old references still resolve.
- An unknown ID is released if later face evidence clearly contradicts it.

---

## 8. Enrollment

- Done from the dashboard (**Enroll** page) with any camera, including CCTV.
- A guided capture asks for **12 face angles** (front, left, right, up, down and
  in between), so recognition works from different directions.
- Every photo is checked (face found, size ≥ 80 px, brightness, sharpness, pose).
  Rejected photos show the reason.
- New photos are **added** to a person's data and never replace it.
- People have a role (student, staff, visitor). Visitors can have an expiry
  time; after check-out their face data moves to the visitor watch list.

---

## 9. Presence events, logs and recognition zones

**Events, not frames.** A person standing in front of a camera for an hour
produces one *Entered* log and one *Exit* log (with the duration), not 40,000
detections. Other events: *Reappeared* (came back after a gap, 30 s) and
*Camera change* (seen on another camera within 120 s).

**Recognition zones.** In the zone editor you can draw an area on a camera.
Only people inside it are recognised and logged (useful to ignore a corridor
behind a door, for example).

**Dashboard statistics** count distinct people, not detections.

---

## 10. Add-on modules

All add-ons give **review cues**: they draw attention to footage for a human to
check. Each has a confirmation rule (several hits in a short window) and a
cooldown, so a single noisy frame does not raise an alarm.

### 10.1 Weapon detection (`weapon_detector.py`)
- **Model:** YOLO11n detector with two classes, `gun` and `knife`, exported to
  ONNX, 640 × 640 input, run on the GPU with ONNX Runtime.
- **Retrained by us** on CCTV footage (section 13.1).
- **How it runs:** twice per second per camera. Besides the full frame it also
  checks **crops around each detected person**, because a pistol in a hand is
  very small in a wide CCTV view. Overlapping results are merged.
- **Thresholds:** gun 0.45, knife 0.50.
- **Confirmation (k-of-n):** an alert needs **2 hits among the last 4 checks**
  (about 2 s), or **one very confident hit (≥ 0.85)**. Cooldown 20 s per camera
  and weapon type.

### 10.2 Violence detection (`violence_classifier.py`)
- **Model:** **X3D-M**, a 3D convolutional network for video. X3D ("expanded
  3D") was designed by growing a small 2D network step by step along time,
  frame size, width and depth, keeping only the expansions that help. It looks
  at **16 frames** of 224 × 224 together, so it understands *motion*, not just
  single images.
- Originally trained on **RWF-2000** (2,000 real-world fight / non-fight
  surveillance clips). **Fine-tuned by us** on a surveillance fight dataset
  (section 13.2).
- **How it runs:** one frame is sampled every 0.3 s, so 16 frames cover about
  **4.8 s**, matching the training clips. A clip is classified once per second.
  The network outputs a fight probability (softmax).
- **Confirmation:** **2 positive clips among the last 3**, or one clip ≥ 0.75.
  Threshold 0.55 for the fine-tuned model (0.40 for the original). Cooldown 20 s.
- **Versions:** each fine-tune is saved as a new version. The Training tab can
  switch between versions or roll back to the original at any time.

### 10.3 Custom detectors (`custom_detectors.py`)
- Any detector trained in the Training tab (for example the **hard-hat
  detector**) is deployed here.
- Each detector has: name, classes, **alert classes** (which labels raise an
  alert, e.g. `no_helmet`), confidence threshold, on/off switch and versions.
- Runs about once per second per camera on the GPU (FP16). Alert classes are
  drawn in red, other classes in teal.
- **Confirmation:** 2 hits among the last 4 checks, or one hit ≥ 0.85; cooldown
  30 s. Alerts appear in Activity Review and can be emailed.

### 10.4 Restricted areas (`restricted_monitor.py`)
- Draw a zone and set it **always closed** or **open only during set hours**.
- While closed, the module runs its own person detector on the raw frames
  (independent of face recognition) and alerts when anyone is inside.
- Each visit is logged with entry/exit time, duration, number of people and a
  snapshot (`data/restricted_log/`).

### 10.5 Rapid movement (`behavior_monitor.py`)
- For each tracked person, the box centre's speed is measured in **body lengths
  per second** (distance moved ÷ body height ÷ time). Using body height makes
  the rule work whether the person is near or far from the camera.
- **≥ 3.2 body lengths per second** gives a "rapid movement" cue (running,
  chasing). Cooldown 30 s.

### 10.6 Expired visitor alert (`visitor_watchlist.py`)
- When a visitor checks out or expires, their face embeddings are moved to a
  watch list. If that face is seen again (ArcFace similarity ≥ 0.50, 2 matches
  within 10 s), an alert is raised.
- Watch-list face data is **deleted after 7 days**.

### 10.7 Attendance (`presence_log.py`, dashboard)
- Create a class: camera, days, start/end time and students.
- The engine keeps a throttled stream of *sightings* (each recognised person on
  each camera at most once per 30 s). Students seen on that camera during the
  class are marked **present** or **late**. Staff can correct entries; CSV export.

### 10.8 Exam mode (`exam_monitor.py`)
- While an exam runs on a camera, face recognition is paused there and students
  get seat-based IDs ("Student 3"). Seats are learned in the first 15 s.
- Models: **YOLO11n-pose** (17 body keypoints) and YOLOv8s (cell phone class).
- Cues:
  - **Phone visible** in 2 consecutive analysed frames (confidence ≥ 0.40);
  - **Looking around:** nose off-centre between the eyes (yaw ratio ≥ 0.55) for 3 s;
  - **Left seat:** a learned seat empty for 45 s;
  - **Too close:** two heads closer than 0.6 × shoulder width for 4 s.
- Each cue saves a snapshot; a report is stored per exam.

### 10.9 Recording (`recorder.py`)
- Start/stop per camera. Raw frames (no overlays) are encoded to H.264 MP4 on a
  separate thread at 15 FPS, max width 1280, split into 10-minute files
  (a crash loses at most the open file). Each file has a JSON sidecar with the
  camera and start/end time.

### 10.10 Appearance search (`appearance_search.py`, `search_service.py`)
- **Indexing** (once per video): sample frames, detect and track people (YOLO +
  ByteTrack), keep the best crops of each person, then describe each track with:
  - **CLIP** image embeddings of the body and of the head region. CLIP is trained
    on 2 billion image–text pairs, so images and sentences share one embedding
    space;
  - upper and lower clothing colour (pixel colours combined with CLIP's opinion);
  - an **ArcFace** face embedding if a usable face was seen.
- **Search:** a text query ("red hoodie", "glasses", "backpack") is compared with
  the CLIP embeddings; a photo is compared by face (ArcFace) and by overall look
  (CLIP). Results jump to the exact time in the video.

### 10.11 Gait observation (`gait_pose.py`, `gait_signature.py`)
- Diagnostic only: extracts walking-pattern signatures from pose keypoints for
  unknown people. It never assigns or changes identities.

### 10.12 Notifications (`alertNotifier.js`)
- Sound and pop-ups in the browser; optional **email** (SMTP) and **SMS**
  (Twilio). Alerts are de-duplicated with a cooldown per camera and event, so
  phones are not spammed.

---

## 11. The Modules panel (feature switches)

The **⚙ Modules** button opens a panel with an on/off switch for every optional
feature: weapon, violence, restricted areas, rapid movement, expired visitor,
attendance, exam mode, recording, appearance search, custom detectors and gait.

- A switched-off module stops analysing frames (saving GPU time), raises no
  alerts, and its dashboard tab is hidden. Its status shows **disabled**.
- Choices are saved in `data/module_settings.json` and survive restarts.
- **Every trained detector appears automatically** as its own switch under
  "Custom detectors" (e.g. *Hard hat detector*). The main switch turns all of
  them off; when it is off the detector rows are dimmed. A newly deployed
  detector needs no code change to appear. The switch is the same setting as in
  the Training tab, so both always agree.
- Face recognition, tracking and logging have no switch: they are the core that
  attendance, alerts and Re-ID depend on.

---

## 12. The custom training system

The **Training** tab lets an administrator teach NIGRAAN new things without
code: upload labelled data, train, read a plain-language report, and deploy.

### 12.1 Architecture
- `trainer_service.py` (port 5003) runs imports and training jobs, one job at a
  time, in a separate process. Jobs are queued and survive a dashboard restart.
  A job running when the trainer stops is marked as failed ("start it again").
- It can also run on **another, more powerful PC** (`TRAINER_URL` +
  `TRAINER_TOKEN`); the dashboard then uploads datasets and downloads the trained
  weights. A token is required whenever the trainer listens beyond localhost.

### 12.2 Dataset import (`python_engine/training/dataset.py`, `video_dataset.py`)
**Object detection datasets** (zip). Accepted layouts:
- Roboflow / Ultralytics: `train/images`, `train/labels`, `valid/…`, `test/…` + `data.yaml`;
- `images/train` + `labels/train` + `data.yaml`;
- a folder of images with YOLO `.txt` labels + `classes.txt` / `obj.names`;
- **Pascal VOC** (`Annotations/*.xml` + `JPEGImages/`), converted automatically
  to YOLO; `ImageSets/Main/train|val|test.txt` gives the split. *(added for the
  hard-hat dataset)*

The importer checks every label line, drops invalid ones, turns polygon labels
into boxes, keeps unlabelled images as *background* images, skips broken images,
blocks unsafe zip paths ("zip-slip"), and makes a repeatable 70/20/10 split if the
zip has none. It writes a report with images and boxes per class and warnings
(e.g. "class X has only 30 boxes").

**Violence datasets** (zip of videos in `Fight/` and `NonFight/` folders; names
like `fight`, `noFight`, `violence`, `normal` are recognised). Each video is cut
into up to 8 clips of 16 frames (224 px) spanning about 4.8 s, stored as JPEG
strips, and split per class into train/val/test.

### 12.3 Training object detectors (`run_job.py`)
- **Transfer learning:** training starts from a pretrained model (YOLO11n,
  YOLO11s, YOLOv8s, or **NIGRAAN's own weapon model**), so far less data is
  needed than training from scratch.
- Ultralytics YOLO training: mosaic / flip / colour augmentation; loss =
  box regression (CIoU + Distribution Focal Loss) + classification (BCE);
  early stopping when validation stops improving (patience). Progress and ETA
  are shown live.
- **Evaluation** on the held-out test split: mAP50, mAP50-95, precision, recall,
  per class. **Verdict:** *good* (mAP50 ≥ 0.75), *usable* (≥ 0.50), *weak* below.

### 12.4 Fine-tuning the violence model (`run_video_job.py`)
- Starts from the current X3D-M weights.
- AdamW (learning rate 1e-4, weight decay 0.01), cosine schedule, mixed
  precision (AMP), **class-weighted cross-entropy** (balances fight / non-fight),
  dropout 0.3, light augmentation (random crop, flip, brightness), early stopping
  (patience 4).
- **Threshold selection:** the alert threshold (0.20–0.80) with the best F1 on
  the validation split is chosen automatically.
- The report compares the **original model** and the **fine-tuned model** on the
  same test clips, so you can see whether training actually helped.
  *Good* F1 ≥ 0.85, *usable* ≥ 0.70.

### 12.5 Deployment, versions and rollback
- Detection jobs deploy as a **custom detector** (or a new version of one);
  violence jobs deploy as a **new violence version**.
- Older versions are kept; one click switches back. The engine reloads the model
  live, without a restart.

---

## 13. Training we performed and the results

All results are on **test images/clips the model never saw during training**.

### 13.1 Guns — replaced the built-in weapon detector
- **Data:** *CCTV Gun* (Roboflow `cctv-gun-vbxyt` v1, CC BY 4.0). 5,149 CCTV
  images (train 3,604 / val 1,030 / test 515). Classes *Handgun*, *Knife*,
  *Short_rifle*. 3,615 images contain no weapon, which teaches the model what
  *not* to flag.
- **Preparation:** Handgun and Short_rifle → `gun`, Knife → `knife`, so the
  model fits the engine's two-class weapon detector. 2,511 gun boxes, 210 knife boxes.
- **Training:** started from the previous built-in model (YOLO11n gun/knife),
  640 px, batch 16, up to 80 epochs with early stopping. About 40 minutes.
- **Result on the 515 test images:**

| Model | mAP50 | Gun AP50 | Knife AP50 | Precision | Recall |
|---|---|---|---|---|---|
| Previous built-in model | 0.003 | 0.006 | 0.000 | 0.01 | 0.04 |
| **Our retrained model** | **0.627** | **0.761** | **0.494** | 0.61 | 0.62 |

- **Through the live engine code:** 75 % of weapon images flagged, **0 of 361
  empty images** falsely flagged; alerts on 10/10 gun scenes and 0/10 empty scenes.
- The previous model (trained on close-up photos) almost never detected guns in
  CCTV footage, so this is a large real improvement. Knife detection is weaker
  because the dataset has only 210 knife boxes. The old model is kept as
  `weapon_gun_knife_yolo11n.original.onnx`.

### 13.2 Violence — fine-tuned the X3D-M model
- **Data:** *Surveillance Camera Fight Dataset* (Aktı, Tataroğlu, Ekenel, IPTA
  2019): 300 two-second clips from surveillance cameras (150 fight, 150 non-fight).
  Split 210 / 60 / 30.
- **Training:** 12 epochs maximum; best epoch 3, stopped early after 7; 71 seconds.
  Chosen threshold 0.55.

| Test set | Original model F1 | Fine-tuned F1 |
|---|---|---|
| Surveillance fights (30 clips) | 0.846 | 0.846 |
| RWF-2000 sample (12 clips) | 0.800 | **0.909** |

- Neither model produced a false alarm (precision 1.00).
- **Through the live engine code:** alerts on **5/6 fight videos, 0/6 normal videos**.
- Interpretation: the fine-tuned model is *no worse and slightly better*. The test
  sets are small, and the original model was already strong on this kind of
  footage. It is deployed as violence **version 1**; the original can be restored.

### 13.3 Hard hats — a new detector through the Training module
- **Data:** *SHWD — Safety Helmet Wearing Dataset* (VOC2028): 7,581 images in
  Pascal VOC format, 9,044 helmet boxes and 111,514 bare-head boxes.
- **Preparation:** classes renamed `hat` → `helmet`, `person` (a head without a
  helmet) → `no_helmet`; 3 stray `dog` boxes removed. Uploaded as a normal zip to
  show the module working end to end. The importer's new VOC support converted it.
  Split from the dataset: 5,457 / 607 / 1,517.
- **Training:** YOLO11n, 640 px, batch 16, 50 epochs.
- **Result on 1,517 test images:** **mAP50 0.92 — verdict "good"**
  (no_helmet 0.94, helmet 0.91; precision 0.92, recall 0.86, mAP50-95 0.59).
- **Deployed** as *Hard hat detector*, alert class `no_helmet`, threshold 0.50.
- **Through the live engine code:** alerts on 13/15 scenes with bare heads and
  **0/15 scenes where everyone wears a helmet**. On the live webcam it correctly
  raised a `no_helmet` alert for a person without a helmet.

### 13.4 Earlier pipeline demos (public datasets)
| Demo | Result | Verdict |
|---|---|---|
| Construction PPE (Ultralytics, 12 classes) | mAP50 0.765 | good |
| Small handgun subset | mAP50 0.22 | weak (too little variety) — correctly flagged |
| A dataset with misaligned labels | — | flagged as weak by the report, not deployed |
| RWF-2000, 120 clips | F1 0.80 | usable |

These show the reports are honest: weak data is reported as weak.

---

## 14. Performance optimisation and crowded scenes

Measured on crowd video (10–50 people) with the RTX 3070. None of these change a
threshold or a decision.

| Optimisation | Effect |
|---|---|
| Faces too small to ever be used (< 40 px or score < 0.40) skip the identity and pose models; the rest are identified in **one batch** | Crowded frame **298 ms → 120 ms**, identical embeddings (cosine 1.000000) |
| Re-ID resize and normalisation moved from CPU (PIL) to GPU | about 22 % faster per person; embeddings match old ones (cosine ≥ 0.999), so saved galleries still work |
| YOLO person detection in **FP16** | about 11 % faster, same number of people found |

**How it behaves with 10–20 people in one camera:**
- Detection and tracking of everyone works (YOLO at 1280 px).
- Faces of distant people are often under 40–60 px in 1080p, so they are
  recognised only when they come closer. This is deliberate: a tiny face gives
  an unreliable match, and a wrong name is worse than no name.
- Body Re-ID keeps everyone's track; at about 22 people it costs ~60–80 ms per
  round, run every 0.4 s per person.
- Frames are skipped under load, so latency stays low.
- Switching off unused modules in the Modules panel frees GPU time.

---

## 15. Testing and validation

- **Automated tests:** 152 Python tests (recognition rules, Re-ID, quality,
  presence events, modules, custom detectors, training import, VOC conversion,
  video datasets, weapon confirmation, trainer options…) and 33 Node tests
  (alerts, attendance, enrollment, deletion, zone editor, training routes…).
  All pass.
- **Model tests** through the engine's own detector classes on held-out data
  (section 13).
- **Live smoke test:** engine + dashboard + webcam; all 22 pages and API routes
  return 200; each Modules switch was turned off and on, and the matching model
  was confirmed *disabled* / *ready*; trained detectors appear in the panel
  automatically; no errors in the logs.
- **Bug found by testing and fixed:** if the ONNX weapon model loaded before
  PyTorch, the PyTorch GPU models failed (cuDNN DLL conflict on Windows). The
  weapon detector now always loads PyTorch first.

Run the tests:
```
venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
node --test tests/*.test.cjs
```

---

## 16. Data, privacy, security and deployment

- **Never in Git:** `.env` (camera passwords), face photos, embeddings, galleries,
  recordings, model weights, `data/camera_zones.json`.
- Expired-visitor face data is deleted after 7 days. Exam mode pauses face
  recognition.
- All alerts are *review cues* for a human, not automatic decisions.
- **Security caveat:** the current login is checked in the browser only; the
  server API has no authentication and accepts any origin. That is fine on one
  PC or a private network, but **before exposing it to the internet**, add real
  server-side login (sessions on every API, socket and video stream).
- **Recommended remote access:** keep everything on the laptop and use
  **Tailscale** (private network, only your devices) or **Cloudflare Tunnel**
  (public HTTPS link, after adding server login). Hosting only the frontend on
  Vercel brings no benefit, because the laptop must run the cameras and AI anyway.

---

## 17. Limitations and future work

- Knife detection needs more knife images (only 210 boxes).
- Violence test sets are small; more clips from the campus cameras would give a
  stronger evaluation and a better model.
- Distant faces cannot be recognised reliably at 1080p; higher-resolution or
  zoomed cameras at entrances help.
- Server-side authentication before any internet deployment.
- Optional: auto-labelling (a zero-shot detector proposes boxes, a human checks
  them) to make building new datasets faster.

---

## 18. Glossary of metrics

| Term | Meaning |
|---|---|
| **Embedding** | A list of numbers (here 512) that describes a face or body; similar people give similar lists |
| **Cosine similarity** | How alike two embeddings are: 1 = same direction, 0 = unrelated |
| **Precision** | Of the alerts raised, how many were correct (few false alarms = high precision) |
| **Recall** | Of the real events, how many were caught (few misses = high recall) |
| **F1** | One number combining precision and recall (their harmonic mean) |
| **IoU** | Overlap of two boxes: shared area ÷ combined area |
| **AP50 / mAP50** | Average precision when a box counts as correct at IoU ≥ 0.5; mAP is the mean over classes |
| **mAP50-95** | The same, averaged over stricter IoU thresholds 0.5 to 0.95 (box tightness) |
| **k-of-n confirmation** | Alert only if at least k of the last n checks were positive |
| **Transfer learning / fine-tuning** | Starting from a model already trained on a related task and adapting it with new data |
| **FP16** | Half-precision numbers on the GPU: faster, with negligible accuracy change |
| **Epoch** | One pass over the whole training set |

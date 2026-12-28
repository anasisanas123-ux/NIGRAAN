# Gun and knife review cues

This add-on uses a separate local YOLO11n model exported to ONNX. Existing face,
person, Re-ID, gait, and violence checkpoints are not modified. Source:
https://huggingface.co/cosgun99/gun-knife-yolo11n, revision `572728c`.
The publisher labels classes `0: gun`, `1: knife`, and describes the model as an
academic demonstration. Its reported test metrics do not establish accuracy on
these campus cameras. Export provenance and hashes are saved beside the ONNX file.

The detector runs asynchronously on CPU with two inference threads, sampling each
camera at most twice per second. Latest pending frames replace older frames;
camera publishing does not wait for inference. The dashboard and native camera
windows draw orange boxes around possible guns/knives. Results expire after two
seconds. Two consecutive observations are required for a review alert, and each
camera/weapon class has a 20-second cooldown. The cue does not identify a person
or establish possession, intent, or whether an object is real.

Controls in `config.py`:

```python
WEAPON_MODEL_ENABLED = True
WEAPON_MODEL_THRESHOLDS = {'gun': 0.35, 'knife': 0.55}  # Normal
WEAPON_MODEL_SENSITIVITY = {'low': {'gun': 0.45, 'knife': 0.60}, 'high': {'gun': 0.35, 'knife': 0.40}}
WEAPON_MODEL_INTERVAL = 0.5
WEAPON_MODEL_CONFIRM_FRAMES = 2   # hits needed, in about the same place...
WEAPON_MODEL_CONFIRM_WINDOW = 4   # ...among the last 4 checks
WEAPON_MODEL_STRONG_SCORE = None  # a single hit never alerts
WEAPON_MODEL_COOLDOWN = 20.0
```

Restart the Python engine after changing these settings. Refresh Activity Review
to inspect readiness, per-camera detections, and recent review cues.

Offline checks:

```powershell
.\venv\Scripts\python.exe tools/verify_weapon_model.py
.\venv\Scripts\python.exe tools/verify_weapon_model.py --image "C:\path\to\test-image.jpg"
.\venv\Scripts\python.exe -m unittest discover -s tests -p test_weapon_detector.py -v
```

The default smoke test uses a blank synthetic image and only checks execution.
Evaluate representative weapon-positive and ordinary negative images/clips before
tuning thresholds. A displayed photograph can also trigger an object cue.

To recreate the model file, download `best.pt` from the pinned source into
`data/setup_cache/weapon_gun_knife_yolo11n.pt`, then run
`.\venv\Scripts\python.exe tools/prepare_weapon_model.py`. The preparation command uses
restricted checkpoint loading and exports `data/models/weapon_gun_knife_yolo11n.onnx`.
The running engine only loads that ONNX file and never downloads models at startup.

## Version 7 (2026-12-28)

Version 6 retrained with person crops cut from the original 1920x1080 pictures of the
"US Real-time gun detection in CCTV" set (CC BY-NC 4.0, non-commercial), then averaged
with version 6. Details: `data/models/weapon_gun_knife_yolo11n.json`.

- Armed clips with an alert: 11 of 26 (version 6: 6).
- Weapons found per picture in CCTV segments kept out of this training (same
  cameras): 33% (version 6: 5%).
- False alerts in clips without a weapon: 2 of 189 (version 6: 0): a cigarette and a
  phone or paper in someone's hands.

## Version 8 (2026-12-28, installed)

Version 7 trained further with the University of Granada handheld-objects pictures
(CC BY-SA 4.0): knives and pistols, and also phones, wallets, notes and cards as
"not a weapon". Thresholds are now gun 0.35 and knife 0.40.

| Test | Version 7 (0.50 / 0.55) | Version 8 (0.35 / 0.40) |
|---|---|---|
| Gun video clips with an alert (28) | 16 | 21 |
| Pictures with a gun found (85) | 41 | 65 |
| Pictures with a knife found (281) | 107 | 210 |
| Phones, wallets, cards called a weapon (320) | 11 | 16 |
| Webcam people called armed (750) | 1 | 1 |
| Calm staged clips with a false alert (54) | 0 | 4 |
| Everyday and normal CCTV clips with a false alert (134) | 2 | 9 |

The version 8 thresholds were chosen by comparing settings on these same tests, so
expect slightly lower results on new footage. Small knives far from the camera are
still mostly missed. For fewer false alerts raise the thresholds to 0.45 / 0.50.
To go back, copy the `.v7.onnx`, `.v7.pt` and `.v7.json` files over the installed
ones and restore 0.50 / 0.55 in `config.py`.

## Sensitivity (2026-12-29)

The thresholds in the version 8 table are now the **High** setting. **Normal** is gun
0.35 / knife 0.55 and **Low** is gun 0.45 / knife 0.60, chosen on the Live page.

| | Low | Normal | High |
|---|---|---|---|
| Gun video clips with an alert (28) | 17 | 21 | 21 |
| False alerts, 188 clips without a weapon | 3 | 7 | 13 |

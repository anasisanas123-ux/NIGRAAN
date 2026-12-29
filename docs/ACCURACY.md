# Measured accuracy (2026-12-29)

"Correct" counts both sides: the event was found, or a normal video/picture stayed
quiet. "Found" counts only the events. All test material was kept out of training, but
alert levels were chosen by comparing settings on many of these same tests, so expect
somewhat lower results on new cameras.

| Part | Test | Correct | Found | False alerts |
|---|---|---|---|---|
| Face recognition | 76 passes by enrolled people and 50 by strangers, 5 new recordings | 93% | 71 of 76 named | 0 wrong names |
| Person detection | crowded office / lobby, two cameras | - | 95% / 91% | - |
| Unknown-person IDs | 5 two-camera scenes, 7 people each, right ID when one is shown | 91% | about 8 IDs for 7 people | - |
| Weapons, video | 28 gun clips, 188 clips without a weapon | 94% | 21 of 28 | 7 of 188 |
| Weapons, pictures | 366 gun/knife, 320 phones, wallets, cards | 76% | 214 of 366 | 12 of 320 |
| Violence, real CCTV | 35 fights, 45 normal videos | 95% | 31 of 35 | 0 of 45 |
| Violence, acted | 187 acted fights, 90 calm clips | 81% | 135 of 187 | 2 of 90 |
| Fire and smoke (installed version 2) | 22 fire/smoke, 118 other videos | 94% | 20 of 22 | 6 of 118 |
| Hard hat | its own test pictures | mAP50 0.92 | - | - |

## New face and body models (2026-12-29)

ArcFace was trained mostly on clear photos, so it was compared with AdaFace, which was
trained to handle unclear faces. Bodies are now described by PersonViT, tuned on indoor
multi-camera recordings (MMPTracking), with OSNet as a second opinion. A track also gives
up its unknown ID when it suddenly looks much more like another numbered person.

| Test | Before | Now |
|---|---|---|
| People named by the full engine, 5 ChokePoint recordings not used before | 67 of 76 | 71 of 76 |
| Single faces recognised at the live level (2,227 faces, same recordings) | 91.3% | 95.7% |
| The same faces at half size | 85.5% | 93.2% |
| Highest score of a stranger (level 0.60) | 0.50 | 0.47 |
| QMUL-SurvFace, very small CCTV faces, pairs judged correctly | 62.7% | 68.7% |
| Right person first on another camera, scenes kept out of training | 72% | 82% |
| Right unknown ID when one is shown, 5 scenes, 2 runs each | 87% | 91% |
| Time per face / for one body | 7.3 / 15.7 ms | 10.6 / 23.1 ms |

- Repeated runs of one scene differ by up to 10 points, so the ID gain is small but it
  appeared in the average of both runs. The five people still missed were in view for less than a second.
- One person whose photos failed the enrolment checks is not counted.
- AdaFace scores are shifted onto the ArcFace scale, so all levels in `config.py` stay valid.
- Tried and not used: SigLIP 2 for bodies (79%, too large), longer PersonViT training
  (it got worse on new scenes), looser joining across cameras (more wrong joins), and
  checking people more often after they cross (no gain).

The model files are not in this repository. `tools/prepare_face_model.py` downloads and
prepares AdaFace. Without `data/models/face_adaface_ir101.onnx` the engine uses ArcFace,
and without `data/models/person_reid_vit_s.pt` only OSNet. Each model keeps its own face
and body data. At the first start with AdaFace everybody is enrolled again from their saved
photos; `data/embeddings/adaface/converted.json` lists who needs new photos.

Sources: AdaFace (MIT code; WebFace12M weights, research use), PersonViT (Apache-2.0;
MSMT17 weights, research use), ChokePoint, MMPTracking and QMUL-SurvFace (research use).

## Where it is still weak

- Weapons: 1 in 4 gun clips is missed, and in single pictures about 4 in 10 guns and knives. Small knives far from the camera are
  usually missed; in most of the staged stabbing clips even a person cannot see the knife,
  so those clips are not in the table.
- Violence: slaps and pushes are missed most often (about 1 in 4 acted fights in total).
- Fire on street CCTV: only 19 of 44 arson and explosion clips raised an alert.
- IDs: a person seen from the front on one camera and from behind on the other can still
  get two IDs. Joining more eagerly would mix up different people.

## Self-trainer check (Training tab)

The first fire detector trained in the dashboard found fires but raised many false alerts.
The trainer now starts from a larger model, adds black-and-white and noisy camera-like
copies, and picks the alert level itself. A new detector trained only through the dashboard
(quick setting, 12 rounds, 64 minutes) on the same dataset:

| | First one | After the fix |
|---|---|---|
| Fire/smoke videos found (22) | 19 | 19 |
| False alerts (118 other videos) | 20 | 12 |
| Correct | 84% | 89% |

On 2,000 test pictures it judged 91% correctly. The installed version 2 is still better,
so it was kept.

## Weapon sensitivity (2026-12-29)

The weapon rows above are the Normal setting (gun 0.35, knife 0.55). It was made stricter
to halve the false alerts on video; the price is fewer knives found.

| Setting | Gun clips found (28) | False, video (188) | Guns in pictures (85) | Knives in pictures (281) | False, pictures (320) | Pictures correct |
|---|---|---|---|---|---|---|
| Low | 17 | 3 | 60 | 127 | 6 | 73% |
| Normal | 21 | 7 | 65 | 149 | 12 | 76% |
| High (the earlier setting) | 21 | 13 | 65 | 210 | 16 | 84% |

The levels were chosen on these same tests, so new footage may do slightly worse.

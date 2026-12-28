# Fewer false alerts

An alert is a suggestion for a person to check, never proof. These tools keep the number
of wrong ones down. Everything they store stays on this PC and is ignored by git.

## Low / Normal / High (Live page)

Each detector has its own setting, saved in `data/alert_feedback/settings.json`.

| Detector | Low | Normal | High |
|---|---|---|---|
| Weapons (gun / knife score) | 0.45 / 0.60 | 0.35 / 0.55 | 0.35 / 0.40 |
| Violence | model level + 0.10, 3 of 4 checks | model level, 2 of 3 | model level - 0.20, 2 of 3 |
| Trained detectors | level + 0.10, 3 of 5 checks | level, 2 of 4 | level - 0.10, 2 of 4 |
| Rapid movement | 3 fast steps in a row | 2 | 1 |

A trained detector no longer alerts on a single very confident check. Rapid movement
ignores a box that only changed shape, for example when somebody leans.

## Wrong alert and Ignore this spot (Activity Review)

Weapon, violence and trained-detector alerts keep their camera picture. The last 300
stay, plus up to 2,000 marked wrong. **Wrong alert** keeps the picture as a "nothing
here" example for the next training. **Ignore this spot** also silences the same object
in the same place on that camera; another object, or a clearly different box, still alerts.
Marking does not change a detector by itself. It helps when a detector is trained again.
"Delete all alert pictures" removes them.

## Self-trainer (Training tab)

1. A warning appears when fewer than 1 in 5 pictures show nothing. About a third is good.
2. **Record normal footage** saves one picture a second from a live camera while nothing
   to detect is visible. Two thirds is used for training (at most a third of all training
   pictures); the last third is never trained on.
3. Normal footage and wrong alerts are ticked by default only when every class is
   something unusual (fire, gun). For hard hats it must be ticked by hand, because a hard
   hat in unlabelled footage would teach the detector to ignore hard hats.
4. The alert level is raised until at most 1 in 100 normal pictures triggers. With fewer
   than 50 normal pictures this cannot be measured, so the level is raised by 0.10.
5. A **trial run** plays the held-back footage through the live alert rule, and the report
   says how many false alerts it raised. It uses the same cameras as the training, so
   other places can differ.

For the self-trained fire detector of 2026-12-29 this limit gives a level of about 0.37
instead of 0.26: 4 false alerts in 118 videos instead of 12, and 17 of 22 fires found
instead of 19. Trainings finished before this change keep their old level.

Violence training uses clips marked wrong, but not normal footage (one picture a second
is too slow for movement).

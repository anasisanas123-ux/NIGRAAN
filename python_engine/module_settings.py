"""On/off switches for the optional features, changed live from the dashboard.

Face recognition, tracking and logging are the core and are always on. Every
other feature can be switched off: it then stops analysing frames (saving GPU
time), raises no alerts and its dashboard tab is hidden. The choice is kept in
data/module_settings.json and survives restarts.
"""
import json
import os
import tempfile
import threading

# key: (label shown in the dashboard, short explanation, default)
MODULES = {
    "weapon": ("Weapon detection", "Gun and knife alerts.", True),
    "violence": ("Violence detection", "Possible fight alerts from the video model.", True),
    "restricted": ("Restricted areas", "Alerts and log for people in closed areas.", True),
    "rapid_movement": ("Rapid movement", "Alerts when someone moves unusually fast.", True),
    "visitor_watchlist": ("Expired visitor alert", "Alert when a checked-out visitor is seen again.", True),
    "attendance": ("Attendance", "Records sightings of students for class attendance.", True),
    "exam": ("Exam mode", "Cheating cues during exams.", True),
    "recording": ("Recording", "Record cameras to video files.", True),
    "appearance_search": ("Appearance search", "Search videos by clothing, description or photo.", True),
    "custom_detectors": ("Custom detectors", "Detectors you trained in the Training tab (e.g. hard hats).", True),
    "gait": ("Gait observation", "Diagnostic walking-pattern check for unknown people.", True),
}


class ModuleSettings:
    def __init__(self, path, defaults=None):
        self.path = path
        self.lock = threading.RLock()
        self._listeners = []
        self.values = {key: info[2] for key, info in MODULES.items()}
        self.values.update({k: bool(v) for k, v in (defaults or {}).items() if k in MODULES})
        self._load()

    def _load(self):
        try:
            with open(self.path, "r", encoding="utf-8") as handle:
                saved = json.load(handle)
        except (OSError, ValueError):
            return
        if isinstance(saved, dict):
            for key, value in saved.items():
                if key in MODULES and isinstance(value, bool):
                    self.values[key] = value

    def enabled(self, key):
        with self.lock:
            return bool(self.values.get(key, True))

    def describe(self):
        with self.lock:
            return [{"key": key, "label": label, "description": text, "enabled": self.values[key]}
                    for key, (label, text, _default) in MODULES.items()]

    def on_change(self, callback):
        """callback(key, enabled) runs after a switch changes."""
        self._listeners.append(callback)

    def update(self, changes):
        """Apply {key: bool}; unknown keys or non-boolean values are rejected."""
        if not isinstance(changes, dict) or not changes:
            raise ValueError("Send the modules to change, for example {\"weapon\": false}.")
        for key, value in changes.items():
            if key not in MODULES:
                raise ValueError(f"Unknown module: {key}")
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be true or false.")
        with self.lock:
            changed = {k: v for k, v in changes.items() if self.values[k] != v}
            previous = dict(self.values)
            self.values.update(changed)
            try:
                self._save()
            except OSError:
                self.values = previous
                raise
        for key, value in changed.items():
            for callback in self._listeners:
                try:
                    callback(key, value)
                except Exception as error:  # a listener must not undo the saved choice
                    print(f"[MODULES] {key} -> {value}: {type(error).__name__}: {error}")
        return self.describe()

    def _save(self):
        folder = os.path.dirname(self.path)
        os.makedirs(folder, exist_ok=True)
        fd, temp = tempfile.mkstemp(dir=folder, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(self.values, handle, indent=2)
            os.replace(temp, self.path)
        except OSError:
            try:
                os.remove(temp)
            except OSError:
                pass
            raise

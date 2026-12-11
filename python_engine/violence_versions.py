"""Versions of the violence model: the original (version 0) plus any the client
fine-tuned in the Training tab. One is active; switching is instant and the
original can always be restored.

Files: data/custom_models/violence/registry.json and v1.pt, v2.pt ...
"""
import json
import os
import shutil
import time


class ViolenceVersions:
    def __init__(self, folder, incoming, classifier, original_path, original_threshold):
        self.folder, self.incoming, self.classifier = folder, incoming, classifier
        self.original = {"version": 0, "name": "Original (RWF-2000)", "threshold": float(original_threshold),
                         "metrics": {}, "created_at": None}
        self.original_path = original_path
        self.path = os.path.join(folder, "registry.json")
        self.data = self._load()

    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as handle:
                data = json.load(handle)
            if isinstance(data.get("versions"), list) and isinstance(data.get("active_version"), int):
                return data
        except (OSError, ValueError, AttributeError):
            pass
        return {"versions": [], "active_version": 0}

    def _save(self):
        os.makedirs(self.folder, exist_ok=True)
        with open(f"{self.path}.tmp", "w", encoding="utf-8") as handle:
            json.dump(self.data, handle, indent=2)
        os.replace(f"{self.path}.tmp", self.path)

    def _file(self, version):
        return self.original_path if version == 0 else os.path.join(self.folder, f"v{int(version)}.pt")

    def _entry(self, version):
        if version == 0:
            return self.original
        return next((v for v in self.data["versions"] if v["version"] == version), None)

    def describe(self):
        return {"active_version": self.data["active_version"], "versions": [self.original] + self.data["versions"]}

    def apply(self):
        """Point the classifier at the active version (at start-up and after a change)."""
        entry = self._entry(self.data["active_version"])
        if entry is None or not os.path.isfile(self._file(entry["version"])):
            entry = self.original
            self.data["active_version"] = 0
        self.classifier.switch_model(self._file(entry["version"]), entry["threshold"])

    def deploy(self, weights_file, threshold, metrics=None, job_id=None, dataset=None):
        source = os.path.realpath(weights_file)
        if not source.startswith(os.path.realpath(self.incoming) + os.sep) or not os.path.isfile(source):
            raise ValueError("The trained weights were not found.")
        threshold = float(threshold)
        if not 0.05 <= threshold <= 0.95:
            raise ValueError("Threshold must be between 0.05 and 0.95.")
        version = max([v["version"] for v in self.data["versions"]] or [0]) + 1
        os.makedirs(self.folder, exist_ok=True)
        shutil.move(source, self._file(version))
        self.data["versions"].append({
            "version": version, "name": f"Fine-tuned v{version}" + (f" ({dataset})" if dataset else ""),
            "threshold": round(threshold, 3), "metrics": metrics or {}, "job_id": job_id, "dataset": dataset,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        self.data["active_version"] = version
        self._save()
        self.apply()
        return self.describe()

    def activate(self, version):
        try:
            version = int(version)
        except (TypeError, ValueError):
            raise ValueError("Unknown version.") from None
        if self._entry(version) is None or not os.path.isfile(self._file(version)):
            raise ValueError("Unknown version.")
        self.data["active_version"] = version
        self._save()
        self.apply()
        return self.describe()

    def delete(self, version):
        version = int(version)
        if version == 0:
            raise ValueError("The original model cannot be deleted.")
        if self._entry(version) is None:
            raise KeyError(version)
        self.data["versions"] = [v for v in self.data["versions"] if v["version"] != version]
        if self.data["active_version"] == version:
            self.data["active_version"] = 0
        self._save()
        try:
            os.remove(self._file(version))
        except OSError:
            pass
        self.apply()
        return self.describe()

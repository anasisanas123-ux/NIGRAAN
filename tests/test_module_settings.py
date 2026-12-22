from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python_engine.module_settings import MODULES, ModuleSettings


class ModuleSettingsTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = str(Path(self.folder.name) / "module_settings.json")

    def tearDown(self):
        self.folder.cleanup()

    def test_everything_starts_on_and_defaults_apply(self):
        settings = ModuleSettings(self.path, defaults={"weapon": False})
        self.assertFalse(settings.enabled("weapon"))
        self.assertTrue(all(settings.enabled(key) for key in MODULES if key != "weapon"))
        self.assertEqual([m["key"] for m in settings.describe()], list(MODULES))

    def test_choice_is_saved_and_survives_restart(self):
        ModuleSettings(self.path).update({"exam": False})
        self.assertEqual(json.loads(Path(self.path).read_text())["exam"], False)
        self.assertFalse(ModuleSettings(self.path, defaults={"exam": True}).enabled("exam"))

    def test_bad_input_is_rejected_without_changes(self):
        settings = ModuleSettings(self.path)
        for bad in ({}, None, [], {"nope": False}, {"weapon": "off"}, {"weapon": 0}):
            with self.assertRaises(ValueError):
                settings.update(bad)
        self.assertTrue(settings.enabled("weapon"))
        self.assertFalse(Path(self.path).exists())

    def test_listeners_hear_only_real_changes(self):
        settings = ModuleSettings(self.path)
        heard = []
        settings.on_change(lambda key, value: heard.append((key, value)))
        settings.update({"weapon": False, "violence": True})
        self.assertEqual(heard, [("weapon", False)])

    def test_failing_listener_keeps_the_choice(self):
        settings = ModuleSettings(self.path)
        settings.on_change(lambda key, value: 1 / 0)
        settings.update({"gait": False})
        self.assertFalse(settings.enabled("gait"))

    def test_save_failure_rolls_back(self):
        settings = ModuleSettings(self.path)
        with patch.object(settings, "_save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                settings.update({"recording": False})
        self.assertTrue(settings.enabled("recording"))

    def test_corrupt_file_is_ignored(self):
        Path(self.path).write_text("{not json")
        self.assertTrue(ModuleSettings(self.path).enabled("weapon"))


class ModulesEndpointTests(unittest.TestCase):
    def setUp(self):
        from python_engine import engine_api
        self.api = engine_api
        self.folder = tempfile.TemporaryDirectory()
        self.settings = ModuleSettings(str(Path(self.folder.name) / "m.json"))
        self.client = engine_api.app.test_client()

    def tearDown(self):
        self.folder.cleanup()

    class FakeDetectors:
        def __init__(self):
            self.models = {"hard-hat": {"id": "hard-hat", "name": "Hard hat detector", "enabled": True,
                                        "alert_classes": ["no_helmet"]}}

        def list_models(self):
            return [dict(m) for m in self.models.values()]

        def update_model(self, model_id, changes):
            self.models[model_id].update(changes)

    def test_get_and_put(self):
        with patch.object(self.api, "module_settings", self.settings), \
                patch.object(self.api, "custom_detectors", self.FakeDetectors()):
            listing = self.client.get("/modules").get_json()["data"]
            self.assertEqual(len(listing), len(MODULES) + 1)
            response = self.client.put("/modules", json={"gait": False})
            self.assertEqual(response.status_code, 200)
            self.assertFalse(self.settings.enabled("gait"))
            self.assertEqual(self.client.put("/modules", json={"gait": "x"}).status_code, 400)

    def test_each_trained_detector_gets_its_own_switch(self):
        detectors = self.FakeDetectors()
        with patch.object(self.api, "module_settings", self.settings), \
                patch.object(self.api, "custom_detectors", detectors):
            row = self.client.get("/modules").get_json()["data"][-1]
            self.assertEqual((row["key"], row["label"], row["parent"], row["enabled"]),
                             ("custom:hard-hat", "Hard hat detector", "custom_detectors", True))
            self.assertIn("no_helmet", row["description"])
            response = self.client.put("/modules", json={"custom:hard-hat": False, "gait": False})
            self.assertEqual(response.status_code, 200)
            self.assertFalse(detectors.models["hard-hat"]["enabled"])
            self.assertFalse(self.settings.enabled("gait"))
            # A new detector appears with no code change.
            detectors.models["fire"] = {"id": "fire", "name": "Fire", "enabled": False, "alert_classes": []}
            keys = [m["key"] for m in self.client.get("/modules").get_json()["data"]]
            self.assertIn("custom:fire", keys)
            # Unknown or non-boolean detector switches change nothing.
            self.assertEqual(self.client.put("/modules", json={"custom:nope": True}).status_code, 400)
            self.assertEqual(self.client.put("/modules", json={"custom:fire": "yes", "gait": True}).status_code, 400)
            self.assertFalse(self.settings.enabled("gait"))

    def test_switched_off_model_reports_disabled(self):
        model = self.api.weapon_detector
        with patch.object(model, "enabled", False):
            self.assertEqual(self.api._switched_status(model)["state"], "disabled")

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import trainer_service


class WeaponBaseModelTests(unittest.TestCase):
    def test_weapon_model_is_offered_only_when_installed(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(trainer_service, "MODELS_DIR", folder):
            self.assertNotIn(trainer_service.WEAPON_BASE, trainer_service.base_models())
            Path(folder, trainer_service.WEAPON_BASE).write_bytes(b"weights")
            models = trainer_service.base_models()
            self.assertIn(trainer_service.WEAPON_BASE, models)
            self.assertIn("yolo11n.pt", models)
            self.assertNotIn(trainer_service.WEAPON_BASE, trainer_service.BASE_MODELS)  # list itself unchanged


if __name__ == "__main__":
    unittest.main()

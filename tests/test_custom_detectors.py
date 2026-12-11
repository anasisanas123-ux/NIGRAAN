from pathlib import Path
import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python_engine.custom_detectors import CustomDetectors, default_alert_classes
from python_engine.training.run_job import verdict


def detection(label='no_helmet', score=.6):
    return {'label': label, 'confidence': score, 'box': [.1, .1, .3, .3]}


class CustomDetectorTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.d = CustomDetectors(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def weights(self, name='w.pt'):
        os.makedirs(self.d.incoming, exist_ok=True)
        path = os.path.join(self.d.incoming, name)
        Path(path).write_bytes(b'weights')
        return path

    def deploy(self, **extra):
        return self.d.deploy('Safety gear', self.weights(), ['helmet', 'no_helmet', 'vest'], **extra)

    def test_alert_class_guesses(self):
        self.assertEqual(default_alert_classes(['helmet', 'no_helmet', 'head', 'person', 'NO-Hardhat', 'vest']),
                         ['no_helmet', 'head', 'NO-Hardhat'])
        self.assertEqual(default_alert_classes(['Gun', 'knife', 'smoke', 'cup']), ['Gun', 'knife', 'smoke'])

    def test_deploy_versions_rollback_and_reload_from_disk(self):
        model = self.deploy(metrics={'map50': .8})
        self.assertEqual(model['alert_classes'], ['no_helmet'])
        self.assertTrue(os.path.isfile(os.path.join(self.folder.name, model['id'], 'v1.pt')))
        second = self.d.deploy('x', self.weights('b.pt'), ['helmet', 'no_helmet', 'vest'], model_id=model['id'])
        self.assertEqual(second['active_version'], 2)
        self.d.update_model(model['id'], {'active_version': 1})
        reloaded = CustomDetectors(self.folder.name).list_models()[0]
        self.assertEqual((reloaded['active_version'], len(reloaded['versions'])), (1, 2))

    def test_deploy_rejects_outside_files_and_class_mismatch(self):
        outside = Path(self.folder.name) / 'outside.pt'
        outside.write_bytes(b'x')
        with self.assertRaises(ValueError):
            self.d.deploy('x', str(outside), ['a'])
        model = self.deploy()
        with self.assertRaises(ValueError):
            self.d.deploy('x', self.weights('c.pt'), ['cat', 'dog'], model_id=model['id'])

    def test_update_validation(self):
        model = self.deploy()
        for bad in ({'alert_classes': ['dog']}, {'threshold': 2}, {'threshold': 'x'},
                    {'active_version': 9}, {'enabled': 'yes'}):
            with self.assertRaises(ValueError):
                self.d.update_model(model['id'], bad)
        with self.assertRaises(KeyError):
            self.d.update_model('missing', {})

    def test_two_of_four_rule_cooldown_and_only_alert_classes(self):
        model = self.deploy()
        for moment, found in ((1, [detection()]), (2, [detection('helmet', .99)]), (3, [detection()])):
            self.d.record('cam_a', model, found, moment, now=moment)
        alerts = self.d.snapshot()
        self.assertEqual([(a['label'], a['detector']) for a in alerts], [('no_helmet', 'Safety gear')])
        self.d.record('cam_a', model, [detection()], 4, now=4)
        self.assertEqual(len(self.d.snapshot()), 1)  # cooldown

    def test_confident_single_hit_and_camera_gap(self):
        model = self.deploy()
        self.d.record('cam_b', model, [detection(score=.9)], 1, now=1)
        self.assertEqual(len(self.d.snapshot()), 1)
        self.d.record('cam_c', model, [detection()], 1, now=1)
        self.d.record('cam_c', model, [detection()], 30, now=30)  # long gap: start again
        self.assertEqual(len(self.d.snapshot()), 1)

    def test_switched_off_detector_gets_no_frames(self):
        model = self.deploy()
        self.d.update_model(model['id'], {'enabled': False})
        self.d.update('cam_a', np.zeros((10, 10, 3), np.uint8))
        self.assertEqual(self.d._pending, {})
        self.d.delete_model(model['id'])
        self.assertFalse(os.path.isdir(os.path.join(self.folder.name, model['id'])))
        self.assertEqual(json.loads(Path(self.d.registry_path).read_text())['models'], [])

    def test_verdict_levels(self):
        self.assertEqual(verdict(.8)[0], 'good')
        self.assertEqual(verdict(.6)[0], 'usable')
        self.assertEqual(verdict(.2)[0], 'weak')


if __name__ == '__main__':
    unittest.main()

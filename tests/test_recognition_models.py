"""New face and body models: score scale, separate data, automatic re-enrolment, ID numbers."""
import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from python_engine.face_model import SHIFT, AdaFace
from python_engine.arcface_recognizer import ArcFaceRecognizer
from python_engine.reid_manager import ReIDManager


class FakeSession:
    """Returns the average colour of each half of the face as its features."""
    def __init__(self): self.batches = []
    def get_inputs(self): return [SimpleNamespace(name='data')]
    def run(self, _, feed):
        x = feed['data']; self.batches.append(x)
        out = np.zeros((len(x), 512), np.float32); out[:, :3] = x.mean((2, 3)); out[:, 3:6] = x[:, :, :, :56].mean((2, 3))
        return [out]


class AdaFaceTests(unittest.TestCase):
    def setUp(self):
        self.session = FakeSession(); self.model = AdaFace('x', session=self.session)

    def test_unit_length_and_own_size(self):
        out = self.model.get_feat([np.random.randint(0, 255, (112, 112, 3), np.uint8)] * 2)
        self.assertEqual(out.shape, (2, 513))  # not 512: cannot be compared with ArcFace data
        np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1, atol=1e-5)

    def test_score_shift(self):
        a, b = np.zeros((112, 112, 3), np.uint8), np.full((112, 112, 3), 255, np.uint8)
        x, y = self.model.get_feat([a, b])
        raw = float((x[:512] @ y[:512]) * (1 + SHIFT))
        self.assertAlmostEqual(float(x @ y), (raw + SHIFT) / (1 + SHIFT), places=4)
        self.assertAlmostEqual(float(x @ x), 1, places=5)

    def test_colour_order_and_mirror(self):
        face = np.zeros((112, 112, 3), np.uint8); face[:, :56, 2] = 255  # left half red (BGR)
        self.model.get_feat([face]); batch = self.session.batches[0]
        self.assertEqual(batch.shape, (2, 3, 112, 112))
        self.assertAlmostEqual(float(batch[0, 0, 0, 0]), 1); self.assertAlmostEqual(float(batch[0, 2, 0, 0]), -1)
        self.assertAlmostEqual(float(batch[1, 0, 0, 111]), 1); self.assertAlmostEqual(float(batch[1, 0, 0, 0]), -1)


class ConversionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup); t = self.temp.name
        self.old, self.photos = os.path.join(t, 'embeddings'), os.path.join(t, 'raw_images')
        os.makedirs(self.old); os.makedirs(os.path.join(self.photos, 'S1_Ali_Khan')); os.makedirs(os.path.join(self.photos, 'S12_Other'))
        for person in ('S1', 'S2'): np.save(os.path.join(self.old, person + '.npy'), np.ones((1, 512), np.float32))
        with open(os.path.join(self.old, 'names.txt'), 'w', encoding='utf-8') as f: f.write('S1,Ali Khan\nS2,Sara')
        with open(os.path.join(self.old, 'roles.json'), 'w', encoding='utf-8') as f: json.dump({'S1': {'role': 'student'}}, f)
        for name, value in dict(EMBEDDINGS_DIR=os.path.join(self.old, 'adaface'), FACE_DATA_TAG='adaface', RAW_IMAGES_DIR=self.photos).items():
            p = patch.object(config, name, value, create=True); p.start(); self.addCleanup(p.stop)
        self.rec = ArcFaceRecognizer.__new__(ArcFaceRecognizer); self.rec.model_name = 'test'; self.added = []
        self.rec._load_folder_photos = lambda folder: [('a.jpg', os.path.basename(folder))]
        def add(person, name, photos, role, valid_until): self.added.append((person, name, photos, role))
        self.rec.add_identity_from_images = add

    def test_people_are_enrolled_again_once_and_old_data_is_kept(self):
        self.rec._convert_earlier_people()
        self.assertEqual(self.added, [('S1', 'Ali Khan', ['S1_Ali_Khan'], 'student')])
        with open(os.path.join(config.EMBEDDINGS_DIR, 'converted.json'), encoding='utf-8') as f:
            self.assertEqual(json.load(f), {'converted': ['S1'], 'need_new_photos': ['S2']})
        self.assertTrue(os.path.isfile(os.path.join(self.old, 'S2.npy')))
        self.rec._convert_earlier_people(); self.assertEqual(len(self.added), 1)

    def test_without_the_new_model_nothing_happens(self):
        with patch.object(config, 'FACE_DATA_TAG', ''), patch.object(config, 'EMBEDDINGS_DIR', self.old):
            self.rec._convert_earlier_people()
        self.assertEqual(self.added, []); self.assertFalse(os.path.exists(os.path.join(self.old, 'adaface')))


class UnknownIdTests(unittest.TestCase):
    def test_numbers_of_the_earlier_model_are_not_used_again(self):
        with tempfile.TemporaryDirectory() as t:
            base = os.path.join(t, 'reid_gallery'); os.makedirs(base)
            with open(os.path.join(base, 'last_id.txt'), 'w') as f: f.write('8')
            np.save(os.path.join(base, 'UNK-011.npy'), np.ones((1, 512), np.float32))
            with patch.object(config, 'DATA_DIR', t), patch.object(config, 'BODY_DATA_TAG', 'vit', create=True):
                manager = ReIDManager()
            self.assertEqual(manager.next_global_id, 12)
            self.assertEqual(manager.unknown_gallery, {})
            self.assertTrue(manager.gallery_dir.endswith('vit'))


class BodyModelTests(unittest.TestCase):
    def test_pair_keeps_the_score_scale(self):
        import torch
        from python_engine.body_reid import BodyReID
        body = BodyReID.__new__(BodyReID); body.device = torch.device('cpu'); body.flip_test = True
        body.model = lambda x: x.mean((2, 3)); body.partner = lambda x: x.amax((2, 3))
        with patch.object(config, 'REID_OSNET_SHARE', 0.5, create=True), patch.object(config, 'REID_SCORE_SHIFT', 0.3, create=True):
            a, b = body._describe(torch.rand(2, 3, 256, 128) - .5)
        self.assertEqual(len(a), 7)
        unit = lambda v: v / np.linalg.norm(v)
        raw = (a[:6] @ b[:6]) / 1.25
        self.assertAlmostEqual(float(unit(a) @ unit(b)), float((raw + .3) / 1.3), places=4)
        body.partner = None; self.assertEqual(body._describe(torch.rand(2, 3, 256, 128)).shape, (2, 3))

    def test_network_shape(self):
        import torch
        from python_engine.person_vit import PersonViT
        with torch.no_grad(): self.assertEqual(tuple(PersonViT().eval()(torch.zeros(2, 3, 256, 128)).shape), (2, 384))


if __name__ == '__main__':
    unittest.main()

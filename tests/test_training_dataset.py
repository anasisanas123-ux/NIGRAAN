from pathlib import Path
import io
import json
import sys
import tempfile
import unittest
import zipfile

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python_engine.training.dataset import DatasetError, clean_label_lines, import_dataset


def image_bytes(seed=0):
    rng = np.random.default_rng(seed)
    ok, data = cv2.imencode('.jpg', rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
    return data.tobytes()


def make_zip(path, files):
    with zipfile.ZipFile(path, 'w') as archive:
        for name, content in files.items():
            archive.writestr(name, content)


class LabelLineTests(unittest.TestCase):
    def test_valid_bad_and_polygon_lines(self):
        text = '0 0.5 0.5 0.2 0.2\n1 0.5 0.5 0 0.2\n5 0.5 0.5 0.2 0.2\nx 1 2 3 4\n0.5 .5 .5 .1 .1\n1 0.1 0.1 0.3 0.1 0.3 0.4\n\n'
        lines, dropped = clean_label_lines(text, 2)
        self.assertEqual(dropped, 4)
        self.assertEqual(lines[0], '0 0.500000 0.500000 0.200000 0.200000')
        self.assertEqual(lines[1], '1 0.200000 0.250000 0.200000 0.300000')


class ImportTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def test_roboflow_layout_keeps_its_split(self):
        files = {'data.yaml': yaml.safe_dump({'names': ['helmet', 'head'], 'nc': 2})}
        for split, count in (('train', 6), ('valid', 2), ('test', 2)):
            for i in range(count):
                files[f'{split}/images/{i}.jpg'] = image_bytes(i)
                files[f'{split}/labels/{i}.txt'] = f'{i % 2} 0.5 0.5 0.3 0.3\n'
        files['train/images/bg.jpg'] = image_bytes(99)  # background image, no label
        files['train/images/broken.jpg'] = b'not an image'
        make_zip(self.root / 'd.zip', files)
        report = import_dataset(str(self.root / 'd.zip'), str(self.root / 'out'), 'Hard hats')
        self.assertEqual(report['split'], 'kept the split from the zip')
        self.assertEqual({k: v['images'] for k, v in report['splits'].items()}, {'train': 7, 'val': 2, 'test': 2})
        self.assertEqual(report['background_images'], 1)
        self.assertEqual(report['broken_images'], 1)
        self.assertTrue(report['has_test_split'])
        data = yaml.safe_load((self.root / 'out' / 'data.yaml').read_text())
        self.assertEqual(data['names'], {0: 'helmet', 1: 'head'})
        self.assertEqual(len(list((self.root / 'out' / 'images' / 'train').iterdir())), 7)
        self.assertTrue(any('Only' in w for w in report['warnings']))
        self.assertEqual(json.loads((self.root / 'out' / 'report.json').read_text())['images'], 11)

    def test_flat_folder_with_classes_txt_gets_70_20_10_split(self):
        files = {'export/classes.txt': 'gun\nknife\n'}
        for i in range(20):
            files[f'export/img{i}.png'] = image_bytes(i)
            files[f'export/img{i}.txt'] = '0 0.5 0.5 0.4 0.4\n'
        make_zip(self.root / 'd.zip', files)
        report = import_dataset(str(self.root / 'd.zip'), str(self.root / 'out'), 'Weapons')
        self.assertEqual(report['split'], 'made a 70/20/10 split')
        self.assertEqual({k: v['images'] for k, v in report['splits'].items()}, {'train': 14, 'val': 4, 'test': 2})
        self.assertIn("Class 'knife' has no labelled boxes; the detector cannot learn it.", report['warnings'])

    def test_unusable_zips_are_rejected_and_leave_nothing(self):
        cases = {
            'no names': {'a/1.jpg': image_bytes(), 'a/1.txt': '0 .5 .5 .1 .1'},
            'no labels': {'classes.txt': 'x', '1.jpg': image_bytes()},
            'unsafe': {'classes.txt': 'x', '../evil.txt': 'x'},
        }
        for title, files in cases.items():
            with self.subTest(title):
                make_zip(self.root / 'd.zip', files)
                with self.assertRaises(DatasetError):
                    import_dataset(str(self.root / 'd.zip'), str(self.root / 'out'), 'x')
                self.assertFalse((self.root / 'out').exists())
        (self.root / 'bad.zip').write_bytes(b'nope')
        with self.assertRaises(DatasetError):
            import_dataset(str(self.root / 'bad.zip'), str(self.root / 'out'), 'x')


if __name__ == '__main__':
    unittest.main()

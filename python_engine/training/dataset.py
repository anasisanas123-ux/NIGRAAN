"""Import a labelled YOLO dataset from a zip file.

Accepted layouts (what Roboflow, Kaggle and CVAT exports usually look like):

* ``train/images + train/labels``, ``valid/...``, ``test/...`` plus ``data.yaml``
* ``images/train + labels/train`` ... plus ``data.yaml``
* one folder of images with a ``.txt`` label next to each image (or in a
  sibling ``labels`` folder) plus ``classes.txt`` / ``obj.names``
* Pascal VOC: ``.xml`` boxes (e.g. ``Annotations/`` + ``JPEGImages/``). These
  are converted to YOLO; ``ImageSets/Main/{train,val,test}.txt`` give the split

Every label line is checked. Bad lines are dropped and counted, polygon
(segmentation) lines are turned into boxes, and images without a label file
are kept as background images. If the zip has no train/val split, one is made
(70% train, 20% validation, 10% test) with a fixed seed so it is repeatable.

The result is written in one clean layout::

    <dest>/images/{train,val,test}/000001.jpg
    <dest>/labels/{train,val,test}/000001.txt
    <dest>/data.yaml
    <dest>/report.json
"""
import json
import os
import random
import shutil
import time
import zipfile
from collections import Counter, defaultdict

import yaml

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
KEEP_TYPES = IMAGE_TYPES | {".txt", ".yaml", ".yml", ".names", ".labels", ".xml"}
SPLITS = ("train", "val", "test")
SPLIT_WORDS = {"train": "train", "training": "train", "val": "val", "valid": "val",
               "validation": "val", "test": "test", "testing": "test"}
SPLIT_RATIOS = (0.7, 0.2, 0.1)
MIN_BOXES_PER_CLASS = 50
MIN_IMAGES = 100


class DatasetError(ValueError):
    """The zip cannot be used; the message says why in plain words."""


def _safe_extract(zip_path, folder, max_bytes, max_files, keep=KEEP_TYPES):
    try:
        archive = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile as error:
        raise DatasetError("The file is not a valid zip archive.") from error
    with archive:
        members = [m for m in archive.infolist() if not m.is_dir()]
        kept = [m for m in members if os.path.splitext(m.filename)[1].lower() in keep
                and not os.path.basename(m.filename).startswith(".")
                and "__MACOSX" not in m.filename]
        if len(kept) > max_files:
            raise DatasetError(f"The zip has more than {max_files} files.")
        if sum(m.file_size for m in kept) > max_bytes:
            raise DatasetError(f"The unzipped dataset is larger than {max_bytes // 1048576} MB.")
        root = os.path.realpath(folder)
        for member in kept:
            target = os.path.realpath(os.path.join(root, member.filename))
            if not target.startswith(root + os.sep):
                raise DatasetError("The zip contains an unsafe file path.")
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with archive.open(member) as source, open(target, "wb") as out:
                shutil.copyfileobj(source, out, 1 << 20)


def _walk(folder):
    for base, _dirs, files in os.walk(folder):
        for name in files:
            yield os.path.join(base, name)


def _parse_names(value):
    if isinstance(value, dict):
        try:
            items = sorted((int(k), str(v)) for k, v in value.items())
        except (TypeError, ValueError):
            return None
        if [k for k, _ in items] != list(range(len(items))):
            return None
        return [v for _, v in items]
    if isinstance(value, list) and value:
        return [str(v) for v in value]
    return None


def find_class_names(folder):
    """Class names from data.yaml, or classes.txt / obj.names / _darknet.labels."""
    files = sorted(_walk(folder), key=lambda p: (p.count(os.sep), p))
    for path in files:
        if os.path.splitext(path)[1].lower() in (".yaml", ".yml"):
            try:
                with open(path, encoding="utf-8") as handle:
                    data = yaml.safe_load(handle)
            except (OSError, yaml.YAMLError, UnicodeDecodeError):
                continue
            if isinstance(data, dict) and "names" in data:
                names = _parse_names(data["names"])
                if names:
                    return names
    for path in files:
        if os.path.basename(path).lower() in ("classes.txt", "obj.names", "_darknet.labels", "classes.names"):
            with open(path, encoding="utf-8", errors="replace") as handle:
                names = [line.strip() for line in handle if line.strip()]
            if names:
                return names
    return None


def _split_of(path, folder):
    parts = os.path.relpath(path, folder).replace("\\", "/").lower().split("/")[:-1]
    for part in parts:
        if part in SPLIT_WORDS:
            return SPLIT_WORDS[part]
    return None


def _label_for(image_path):
    """The label file for an image: in a mirrored 'labels' folder, or beside it."""
    stem = os.path.splitext(image_path)[0]
    parts = stem.replace("\\", "/").split("/")
    candidates = []
    for index in range(len(parts) - 1, -1, -1):
        if parts[index].lower() == "images":
            mirrored = parts[:index] + ["labels"] + parts[index + 1:]
            candidates.append(os.path.normpath("/".join(mirrored) + ".txt"))
            break
    candidates.append(stem + ".txt")
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    return None


def clean_label_lines(text, class_count):
    """Return (valid 'cls cx cy w h' lines, number of dropped lines)."""
    lines, dropped = [], 0
    for raw in text.splitlines():
        values = raw.split()
        if not values:
            continue
        try:
            cls = int(float(values[0]))
            numbers = [float(v) for v in values[1:]]
        except ValueError:
            dropped += 1
            continue
        if not 0 <= cls < class_count or float(values[0]) != cls:
            dropped += 1
            continue
        if len(numbers) == 4:
            cx, cy, w, h = numbers
        elif len(numbers) >= 6 and len(numbers) % 2 == 0:
            xs, ys = numbers[0::2], numbers[1::2]  # polygon -> its bounding box
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
        else:
            dropped += 1
            continue
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1.001 and 0 < h <= 1.001):
            dropped += 1
            continue
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {min(w, 1.0):.6f} {min(h, 1.0):.6f}")
    return lines, dropped


def _voc_boxes(xml_path):
    """(filename, width, height, [(name, x1, y1, x2, y2)]) from a VOC file, or None."""
    import xml.etree.ElementTree as ET
    try:
        root = ET.parse(xml_path).getroot()
    except (ET.ParseError, OSError):
        return None
    if root.tag != "annotation":
        return None
    try:
        width = float(root.findtext("size/width") or 0)
        height = float(root.findtext("size/height") or 0)
    except ValueError:
        width = height = 0
    boxes = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        try:
            x1, y1, x2, y2 = (float(obj.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax"))
        except (TypeError, ValueError):
            boxes.append((name, None, None, None, None))
            continue
        boxes.append((name, x1, y1, x2, y2))
    return (root.findtext("filename") or "").strip(), width, height, boxes


def convert_voc(folder):
    """Write YOLO labels beside the images for every VOC .xml in ``folder``.

    Returns (class names, {image path: split}) or (None, {}) when there is no
    VOC annotation. Classes are ordered by how many boxes they have.
    """
    parsed = {}
    for path in _walk(folder):
        if path.lower().endswith(".xml"):
            result = _voc_boxes(path)
            if result is not None:
                parsed[path] = result
    if not parsed:
        return None, {}
    images = {}
    for path in _walk(folder):
        if os.path.splitext(path)[1].lower() in IMAGE_TYPES:
            images.setdefault(os.path.splitext(os.path.basename(path))[0], path)
    counts = Counter(name for _f, _w, _h, boxes in parsed.values() for name, *_ in boxes if name)
    names = [name for name, _n in counts.most_common()]
    index = {name: i for i, name in enumerate(names)}
    for xml_path, (filename, width, height, boxes) in parsed.items():
        stem = os.path.splitext(filename or os.path.basename(xml_path))[0]
        image = images.get(stem) or images.get(os.path.splitext(os.path.basename(xml_path))[0])
        if image is None:
            continue
        if width <= 0 or height <= 0:
            try:
                from PIL import Image
                with Image.open(image) as opened:
                    width, height = opened.size
            except Exception:
                continue
        lines = []
        for name, x1, y1, x2, y2 in boxes:
            if name not in index or x1 is None:
                lines.append("bad")  # counted as a dropped line by clean_label_lines
                continue
            x1, x2 = max(0.0, min(x1, x2)), min(width, max(x1, x2))
            y1, y2 = max(0.0, min(y1, y2)), min(height, max(y1, y2))
            lines.append(f"{index[name]} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                         f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
        with open(os.path.splitext(image)[0] + ".txt", "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
    splits = {}
    for path in _walk(folder):
        parts = path.replace("\\", "/").lower().split("/")
        split = SPLIT_WORDS.get(os.path.splitext(parts[-1])[0])
        if split and len(parts) >= 3 and parts[-2] == "main" and parts[-3] == "imagesets":
            with open(path, encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    stem = line.split()[0] if line.split() else ""
                    if stem in images:
                        splits[images[stem]] = split
    return names, splits


def _image_ok(path):
    try:
        from PIL import Image
        with Image.open(path) as image:
            image.verify()
        return True
    except Exception:
        return False


def import_dataset(zip_path, dest, name, max_bytes=8 << 30, max_files=300_000, seed=42):
    """Unpack, check and reorganise a YOLO dataset zip into ``dest``. Returns the report."""
    if os.path.exists(dest):
        raise DatasetError("The dataset folder already exists.")
    raw = dest + ".unpacking"
    shutil.rmtree(raw, ignore_errors=True)
    os.makedirs(raw)
    try:
        _safe_extract(zip_path, raw, max_bytes, max_files)
        names = find_class_names(raw)
        voc_splits = {}
        if not names:
            names, voc_splits = convert_voc(raw)
        if not names:
            raise DatasetError("No class names found. Include data.yaml (with 'names'), classes.txt, "
                               "or Pascal VOC .xml annotations.")
        images = sorted(p for p in _walk(raw) if os.path.splitext(p)[1].lower() in IMAGE_TYPES)
        if not images:
            raise DatasetError("The zip has no images (.jpg, .png, .bmp or .webp).")

        report = {"name": name, "classes": names, "warnings": [], "dropped_lines": 0,
                  "broken_images": 0, "background_images": 0}
        items = []  # (image_path, label_lines, given_split)
        for image in images:
            if not _image_ok(image):
                report["broken_images"] += 1
                continue
            label = _label_for(image)
            lines = []
            if label:
                with open(label, encoding="utf-8", errors="replace") as handle:
                    lines, dropped = clean_label_lines(handle.read(), len(names))
                report["dropped_lines"] += dropped
            if not lines:
                report["background_images"] += 1
            items.append((image, lines, voc_splits.get(image) or _split_of(image, raw)))
        if not items:
            raise DatasetError("None of the images could be read.")
        if all(not lines for _, lines, _ in items):
            raise DatasetError("No usable labels found. Labels must be YOLO .txt files (class cx cy w h) "
                               "or Pascal VOC .xml files.")

        given = {split for _, _, split in items if split}
        if "train" in given and "val" in given:
            report["split"] = "kept the split from the zip"
            assigned = [(img, lines, split or "train") for img, lines, split in items]
        else:
            report["split"] = "made a 70/20/10 split"
            order = list(range(len(items)))
            random.Random(seed).shuffle(order)
            train_end = round(len(order) * SPLIT_RATIOS[0])
            val_end = train_end + max(1, round(len(order) * SPLIT_RATIOS[1]))
            split_of = {}
            for rank, index in enumerate(order):
                split_of[index] = "train" if rank < train_end else "val" if rank < val_end else "test"
            assigned = [(img, lines, split_of[i]) for i, (img, lines, _s) in enumerate(items)]

        per_split = {s: {"images": 0, "boxes": Counter()} for s in SPLITS}
        for number, (image, lines, split) in enumerate(assigned, 1):
            ext = os.path.splitext(image)[1].lower()
            image_dir = os.path.join(raw + ".out", "images", split)
            label_dir = os.path.join(raw + ".out", "labels", split)
            os.makedirs(image_dir, exist_ok=True)
            os.makedirs(label_dir, exist_ok=True)
            shutil.move(image, os.path.join(image_dir, f"{number:06d}{ext}"))
            with open(os.path.join(label_dir, f"{number:06d}.txt"), "w", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + ("\n" if lines else ""))
            per_split[split]["images"] += 1
            per_split[split]["boxes"].update(names[int(line.split()[0])] for line in lines)

        os.replace(raw + ".out", dest)
        splits_present = [s for s in SPLITS if per_split[s]["images"]]
        data = {"path": os.path.abspath(dest), "train": "images/train", "val": "images/val",
                "names": dict(enumerate(names))}
        if "test" in splits_present:
            data["test"] = "images/test"
        with open(os.path.join(dest, "data.yaml"), "w", encoding="utf-8") as handle:
            yaml.safe_dump(data, handle, sort_keys=False, allow_unicode=True)

        totals = Counter()
        for split in SPLITS:
            totals.update(per_split[split]["boxes"])
        report["splits"] = {s: {"images": per_split[s]["images"], "boxes": dict(per_split[s]["boxes"])}
                            for s in splits_present}
        report["images"] = sum(per_split[s]["images"] for s in SPLITS)
        report["boxes_per_class"] = {n: totals.get(n, 0) for n in names}
        report["has_test_split"] = "test" in splits_present
        report["created_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        warnings = report["warnings"]
        if per_split["val"]["images"] == 0:
            raise DatasetError("The validation split is empty. Add images to the val/valid folder.")
        if report["images"] < MIN_IMAGES:
            warnings.append(f"Only {report['images']} images. Aim for at least a few hundred for a reliable detector.")
        if report["background_images"] < 0.20 * report["images"]:
            warnings.append(f"Only {report['background_images']} of {report['images']} pictures show nothing to detect. "
                            "A detector that has seen few normal pictures raises many false alerts. Aim for about "
                            "a third, or record normal footage in step 2.")
        for cls, count in report["boxes_per_class"].items():
            if count == 0:
                warnings.append(f"Class '{cls}' has no labelled boxes; the detector cannot learn it.")
            elif count < MIN_BOXES_PER_CLASS:
                warnings.append(f"Class '{cls}' has only {count} boxes. Aim for 100+ per class.")
        if report["dropped_lines"]:
            warnings.append(f"{report['dropped_lines']} label lines were invalid and were skipped.")
        if report["broken_images"]:
            warnings.append(f"{report['broken_images']} images could not be read and were skipped.")
        with open(os.path.join(dest, "report.json"), "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        return report
    except BaseException:
        shutil.rmtree(raw + ".out", ignore_errors=True)
        shutil.rmtree(dest, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(raw, ignore_errors=True)

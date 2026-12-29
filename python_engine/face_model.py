"""AdaFace: turns an aligned face into numbers that identify the person.

It replaces the ArcFace model of the antelopev2 pack when its file is present,
because it was trained for unclear faces and does better on small CCTV faces
(docs/ACCURACY.md). Detection and head angle still come from antelopev2.

Its raw scores for strangers are lower than ArcFace's, while the level rules all
over the engine were measured on ArcFace scores. A constant extra number puts the
scores on the same scale: score = (raw + SHIFT) / (1 + SHIFT). The result has 513
numbers instead of 512, so the two models' data can never be compared by accident.
"""
import numpy as np

SHIFT = 0.09  # strangers then score no higher than they did with ArcFace


class AdaFace:
    taskname = 'recognition'
    input_size = (112, 112)
    embedding_size = 513

    def __init__(self, path, providers=('CUDAExecutionProvider', 'CPUExecutionProvider'), session=None):
        self.model_file = path
        if session is None:
            import onnxruntime
            session = onnxruntime.InferenceSession(path, providers=list(providers))
        self.session = session
        self.input_name = session.get_inputs()[0].name

    def prepare(self, *args, **kwargs):
        """Same interface as the insightface models; nothing to prepare."""

    def get_feat(self, crops):
        """One row per aligned 112x112 BGR face. The mirrored face is averaged in."""
        crops = crops if isinstance(crops, list) else [crops]
        rows = []
        for crop in crops:  # one at a time: ONNX Runtime re-tunes when the batch size changes
            face = np.asarray(crop)[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 127.5 - 1.0
            out = self.session.run(None, {self.input_name: np.stack([face, face[:, :, ::-1]])})[0]
            total = out.sum(axis=0)
            norm = float(np.linalg.norm(total))
            if not np.isfinite(norm) or norm <= 1e-10:
                rows.append(np.zeros(self.embedding_size, np.float32))
                continue
            rows.append(np.append(total / norm, np.sqrt(SHIFT)).astype(np.float32) / np.float32(np.sqrt(1 + SHIFT)))
        return np.stack(rows)

    def get(self, image, face):
        from insightface.utils import face_align
        face.embedding = self.get_feat([face_align.norm_crop(image, landmark=face.kps, image_size=112)])[0]
        return face.embedding

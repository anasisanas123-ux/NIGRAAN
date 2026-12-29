import os
import sys

import numpy as np
import cv2
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

import torchreid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config


class BodyReID:

    def __init__(self):

        # =====================================================
        # DEVICE
        # =====================================================
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"\nBodyReID device: {self.device}")

        # =====================================================
        # PROJECT ROOT
        # =====================================================
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        # =====================================================
        # RE-ID CHECKPOINT
        # =====================================================
        self.model_path = os.path.join(
            project_root,
            "models",
            "osnet_x1_0_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth",
        )
        # The version fine-tuned on people seen by several high cameras, if present.
        tuned = getattr(config, "BODY_REID_MODEL", None)
        if tuned and os.path.exists(tuned):
            self.model_path = tuned
        if not os.path.exists(self.model_path):
            raise FileNotFoundError("\nOSNet Re-ID checkpoint not found:\n" f"{self.model_path}")

        # =====================================================
        # IMAGE PREPROCESSING
        # =====================================================
        self.transform = transforms.Compose(
            [
                transforms.Resize((256, 128)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

        # OSNet is trained with horizontal-flip augmentation. Averaging the
        # original and flipped descriptors makes inference less sensitive to
        # which side of a person faces the camera. Keep the switch configurable
        # because it trades additional inference work for view robustness.
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(3, 1, 1)
        self.flip_test = bool(getattr(config, "REID_FLIP_TEST", True))
        self.min_crop_blur = float(getattr(config, "REID_MIN_CROP_BLUR", 2.0))

        # =====================================================
        # BUILD OSNET
        # =====================================================
        print("Loading OSNet x1.0 architecture...")
        self.model = torchreid.models.build_model(
            name="osnet_x1_0", num_classes=1000, loss="softmax", pretrained=False
        )

        # =====================================================
        # LOAD PERSON RE-ID WEIGHTS
        # =====================================================
        print("Loading person-ReID checkpoint:\n" f"{self.model_path}")
        torchreid.utils.load_pretrained_weights(self.model, self.model_path)
        self.model = self.model.to(self.device)
        self.model.eval()
        # The tuned transformer, if present, does most of the work; OSNet adds a
        # second opinion. A constant keeps the scores on OSNet's scale, which the
        # rules in ReIDManager were measured on.
        self.partner = None
        self.embedding_size = 512
        partner = getattr(config, "BODY_REID_VIT", None)
        if partner and os.path.exists(partner):
            from python_engine.person_vit import PersonViT
            network = PersonViT()
            network.load_state_dict(torch.load(partner, map_location="cpu", weights_only=True))
            self.partner = network.to(self.device).eval()
            self.embedding_size = 384 + 512 + 1
        print("\n========================================")
        print("BodyReID ready")
        print("Model      : " + ("PersonViT-S + OSNet x1.0" if self.partner is not None else "OSNet x1.0"))
        print("Dataset    : MSMT17" + (" + multi-camera fine-tuning" if self.model_path == tuned else " combineall"))
        print("Checkpoint : " + os.path.basename(self.model_path))
        print(f"Device     : {self.device}")
        print("========================================\n")

    # =========================================================
    # NORMALIZE EMBEDDING
    # =========================================================

    @staticmethod
    def _normalize_embedding(embedding):
        if embedding is None:
            return None
        embedding = np.asarray(embedding, dtype=np.float32).flatten()
        if not embedding.size or not np.isfinite(embedding).all():
            return None
        norm = np.linalg.norm(embedding)
        if not np.isfinite(norm) or norm <= 1e-10:
            return None
        return embedding / norm

    def _describe(self, batch):
        """Features of prepared pictures (each averaged with its mirror image)."""
        with torch.inference_mode():
            size = len(batch)
            if self.flip_test:
                batch = torch.cat([batch, torch.flip(batch, dims=[3])], dim=0)
            def run(network):
                features = network(batch).float()
                return (features[:size] + features[size:]) * 0.5 if self.flip_test else features
            features = run(self.model)
            partner = getattr(self, "partner", None)
            if partner is not None:
                weight, shift = config.REID_OSNET_SHARE, config.REID_SCORE_SHIFT
                with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
                    main = run(partner)
                unit = torch.nn.functional.normalize
                constant = torch.full((size, 1), (shift * (1 + weight ** 2)) ** 0.5, device=batch.device)
                features = torch.cat([unit(main, dim=1), weight * unit(features, dim=1), constant], dim=1)
            return features.detach().cpu().numpy()

    # =========================================================
    # PREPARE BODY CROP
    # =========================================================

    def _prepare_crop(self, crop):
        if crop is None:
            return None
        if not isinstance(crop, np.ndarray):
            return None
        if crop.size == 0:
            return None
        height, width = crop.shape[:2]
        if width < 30:
            return None
        if height < 60:
            return None

        # Reject only severely blurred crops. These otherwise contaminate the
        # track/gallery prototype and can make later cross-camera matches less
        # stable. The low default is deliberately conservative.
        try:
            if crop.ndim == 3 and crop.shape[2] >= 3:
                gray = cv2.cvtColor(crop[:, :, :3], cv2.COLOR_RGB2GRAY)
            elif crop.ndim == 2:
                gray = crop
            else:
                return None
            blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if not np.isfinite(blur_score) or blur_score < self.min_crop_blur:
                return None
        except (cv2.error, TypeError, ValueError):
            return None
        if crop.ndim == 2:
            crop = np.repeat(crop[:, :, None], 3, axis=2)
        # Same steps as the PIL transform kept in self.transform (antialiased
        # bilinear resize to 256x128, scale to 0-1, ImageNet normalisation),
        # done on the GPU: one upload of the raw crop instead of a CPU resize.
        tensor = torch.from_numpy(np.ascontiguousarray(crop[:, :, :3])).to(self.device)
        tensor = tensor.permute(2, 0, 1).float().div_(255.0)
        tensor = TF.resize(tensor, [256, 128], interpolation=InterpolationMode.BILINEAR, antialias=True)
        tensor = (tensor.clamp_(0.0, 1.0) - self.mean) / self.std
        return tensor.unsqueeze(0)

    # =========================================================
    # SINGLE EMBEDDING
    # =========================================================

    def get_embedding(self, crop):
        tensor = self._prepare_crop(crop)
        if tensor is None:
            return None
        try:
            return self._normalize_embedding(self._describe(tensor)[0])
        except Exception as error:
            print(f"[BODY REID ERROR] " f"{error}")
            return None

    # =========================================================
    # BATCH EMBEDDINGS
    # =========================================================

    def get_embeddings(self, crops):
        if not crops:
            return []
        tensors = []
        valid_indices = []
        for index, crop in enumerate(crops):
            tensor = self._prepare_crop(crop)
            if tensor is None:
                continue
            tensors.append(tensor.squeeze(0))
            valid_indices.append(index)
        results = [None for _ in crops]
        if not tensors:
            return results
        batch = torch.stack(tensors).to(self.device)
        try:
            features = self._describe(batch)
            for original_index, feature in zip(valid_indices, features):
                results[original_index] = self._normalize_embedding(feature)
        except Exception as error:
            print(f"[BODY REID BATCH ERROR] " f"{error}")
        return results

    # =========================================================
    # COSINE SIMILARITY
    # =========================================================

    @staticmethod
    def similarity(embedding_a, embedding_b):
        if embedding_a is None or embedding_b is None:
            return 0.0
        embedding_a = np.asarray(embedding_a, dtype=np.float32).flatten()
        embedding_b = np.asarray(embedding_b, dtype=np.float32).flatten()
        if (
            (embedding_a.shape != embedding_b.shape)
            or not np.isfinite(embedding_a).all()
            or not np.isfinite(embedding_b).all()
        ):
            return 0.0
        return float(
            np.dot(embedding_a, embedding_b)
            / (np.linalg.norm(embedding_a) * np.linalg.norm(embedding_b) + 1e-10)
        )

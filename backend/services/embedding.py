"""DINOv2 embedding extraction for Product Identity Embedding (PID).

Supports multi-view embedding enhancement: generates 3 augmentations
(brightness jitter, mild rotation) and averages their DINOv2 [CLS] embeddings
for a more robust product identity vector that generalises across lighting,
shooting angle, and minor occlusion.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

from backend.config import settings
from backend.services.model_cache import resolve_dinov2_model

_DEFAULT_AUGMENTATION_COUNT = 3
_CROSS_VALIDATION_SIMILARITY_THRESHOLD = 0.85


class EmbeddingExtractor:
    """Extract DINOv2 [CLS] embedding from masked product regions.

    PID = Emb_shape + Emb_color + Emb_texture + Emb_logo
    (All captured in a single DINOv2 forward pass on the masked region.)
    """

    def __init__(self, model_name: str | None = None) -> None:
        self._model_name = model_name
        self._processor = None
        self._model = None
        self._device = None

    def _load_model(self):
        """Lazy-load DINOv2 model."""
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoImageProcessor

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_source, local_files_only = (
            (self._model_name, False)
            if self._model_name
            else resolve_dinov2_model()
        )
        self._processor = AutoImageProcessor.from_pretrained(
            model_source,
            local_files_only=local_files_only,
        )
        self._model = AutoModel.from_pretrained(
            model_source,
            local_files_only=local_files_only,
        ).to(self._device)
        self._model.eval()

    async def extract_pid(
        self,
        image_path: str,
        mask_path: str,
        job_id: str,
        *,
        augment_count: int = _DEFAULT_AUGMENTATION_COUNT,
    ) -> str:
        """Extract DINOv2 embedding from masked product region.

        Generates `augment_count` variants (brightness-jitter, micro-rotation)
        of the masked product region, extracts a DINOv2 [CLS] embedding for
        each, L2-normalises them, and writes the mean vector to disk together
        with a per-variant variance diagnostic.

        Args:
            image_path: Path to the original image.
            mask_path: Path to the product mask PNG.
            job_id: Current job ID for storage.
            augment_count: Number of augmented views (default 3).

        Returns:
            Path to saved .npy embedding file.
        """
        import asyncio

        mask_dir = Path(settings.storage_dir) / "masks" / job_id
        mask_dir.mkdir(parents=True, exist_ok=True)

        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            self._extract_averaged,
            image_path,
            mask_path,
            augment_count,
        )

        out_path = str(mask_dir / "pid.npy")
        np.save(out_path, result["embedding"])
        # Save variance diagnostic alongside embedding
        variance_path = str(mask_dir / "pid_variance.npy")
        np.save(variance_path, np.array(result["cosine_variances"], dtype=np.float32))
        return out_path

    async def extract_single_pid(
        self,
        image_path: str,
        mask_path: str,
        job_id: str,
        suffix: str = "",
    ) -> tuple[str, np.ndarray]:
        """Extract a single (non-averaged) embedding for cross-validation.

        Returns (file_path, embedding_array).
        """
        import asyncio

        mask_dir = Path(settings.storage_dir) / "masks" / job_id
        mask_dir.mkdir(parents=True, exist_ok=True)

        loop = asyncio.get_event_loop()
        embedding = await loop.run_in_executor(
            None, self._extract_sync, image_path, mask_path
        )
        embedding = self._l2_normalize(embedding)

        stem = f"pid_{suffix}" if suffix else "pid_single"
        out_path = str(mask_dir / f"{stem}.npy")
        np.save(out_path, embedding)
        return out_path, embedding

    def cross_validate_embeddings(
        self,
        image_paths: list[str],
        mask_paths: list[dict[str, str]],
    ) -> dict:
        """Cross-validate product identity across multiple uploaded images.

        Extracts single-view DINOv2 embeddings for every image and computes
        pairwise cosine similarities. Images whose similarity to the first
        (assumed anchor) is below the threshold may be a different product
        or a heavily corrupted view.

        Args:
            image_paths: Uploaded image paths (typically 1-5).
            mask_paths: Per-image mask dicts with "product" key.

        Returns:
            Dict with keys:
            - passed: bool, whether all images are consistent
            - pairwise_similarities: list[list[float]] matrix
            - anchor_similarities: list[float] similarity of each image to anchor
            - suspect_indices: list[int] indices of potentially mismatched images
        """
        if len(image_paths) < 2:
            return {
                "passed": True,
                "pairwise_similarities": [[1.0]],
                "anchor_similarities": [1.0],
                "suspect_indices": [],
            }

        embeddings: list[np.ndarray] = []
        for idx, (img_path, masks) in enumerate(zip(image_paths, mask_paths)):
            mask_path = (
                masks.get("product")
                if isinstance(masks, dict)
                else None
            )
            if not mask_path or not Path(mask_path).exists():
                continue
            try:
                emb = self._extract_sync(img_path, mask_path)
                embeddings.append(self._l2_normalize(emb))
            except Exception:
                embeddings.append(np.array([]))

        n = len(embeddings)
        pairwise = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            for j in range(n):
                if i == j:
                    pairwise[i, j] = 1.0
                elif embeddings[i].size > 0 and embeddings[j].size > 0:
                    pairwise[i, j] = float(
                        np.dot(embeddings[i], embeddings[j])
                    )

        anchor_similarities = pairwise[0].tolist() if n > 0 else [1.0]
        suspect_indices = [
            idx
            for idx, sim in enumerate(anchor_similarities)
            if sim < _CROSS_VALIDATION_SIMILARITY_THRESHOLD
        ]
        return {
            "passed": len(suspect_indices) == 0,
            "pairwise_similarities": pairwise.tolist(),
            "anchor_similarities": anchor_similarities,
            "suspect_indices": suspect_indices,
        }

    def _extract_averaged(
        self,
        image_path: str,
        mask_path: str,
        augment_count: int,
    ) -> dict:
        """Build augmented views, extract per-view embeddings, average."""
        self._load_model()

        img_original = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        mask_np = np.array(mask).astype(np.float32) / 255.0

        variants = self._build_variants(img_original, mask_np, augment_count)
        embeddings = []
        for variant in variants:
            emb = self._extract_from_image(variant)
            embeddings.append(self._l2_normalize(emb))

        if not embeddings:
            return {
                "embedding": np.array([], dtype=np.float32),
                "cosine_variances": [],
            }

        stacked = np.stack(embeddings, axis=0)
        mean_embedding = stacked.mean(axis=0)
        mean_embedding = self._l2_normalize(mean_embedding)

        # Pairwise cosine variance among variants
        cosine_variances = []
        for i in range(stacked.shape[0]):
            sim = float(np.dot(mean_embedding, stacked[i]))
            cosine_variances.append(round(1.0 - sim, 4))

        return {
            "embedding": mean_embedding.astype(np.float32),
            "cosine_variances": cosine_variances,
        }

    def _extract_sync(self, image_path: str, mask_path: str) -> np.ndarray:
        """Synchronous embedding extraction (original single-view path, kept
        for backwards compatibility and cross-validation)."""
        self._load_model()

        import torch

        img = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        mask_np = np.array(mask) / 255.0

        # Apply mask: black out background
        img_np = np.array(img).astype(np.float32)
        masked = img_np * mask_np[..., None]
        masked_img = Image.fromarray(masked.astype(np.uint8))

        return self._extract_from_image(masked_img)

    def _extract_from_image(self, pil_image: Image.Image) -> np.ndarray:
        """Run DINOv2 forward pass and return [CLS] embedding."""
        import torch

        inputs = self._processor(images=pil_image, return_tensors="pt").to(
            self._device
        )
        with torch.no_grad():
            outputs = self._model(**inputs)

        # Use [CLS] token as the product identity embedding
        return outputs.last_hidden_state[:, 0, :].cpu().numpy().flatten()

    @staticmethod
    def _build_variants(
        img: Image.Image,
        mask_np: np.ndarray,
        count: int,
    ) -> list[Image.Image]:
        """Generate augmented views of the masked product region.

        Variants:
          0. original (always included)
          1. brightness +15% (brighter lighting)
          2. rotation +5° (slight camera angle shift)
        """
        # Apply mask
        img_np = np.array(img).astype(np.float32)
        masked = img_np * mask_np[..., None]
        base = Image.fromarray(masked.astype(np.uint8))

        variants = [base]
        if count >= 2:
            bright = ImageEnhance.Brightness(base).enhance(1.15)
            variants.append(bright)
        if count >= 3:
            rotated = base.rotate(5.0, resample=Image.Resampling.BILINEAR, expand=False)
            variants.append(rotated)

        return variants[:count]

    @staticmethod
    def _l2_normalize(vec: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vec))
        if norm < 1e-8:
            return vec
        return vec / norm

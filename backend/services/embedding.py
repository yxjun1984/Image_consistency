"""DINOv2 embedding extraction for Product Identity Embedding (PID)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from backend.config import settings
from backend.services.model_cache import resolve_dinov2_model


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
        self, image_path: str, mask_path: str, job_id: str
    ) -> str:
        """Extract DINOv2 embedding from masked product region.

        Args:
            image_path: Path to the original image.
            mask_path: Path to the product mask PNG.
            job_id: Current job ID for storage.

        Returns:
            Path to saved .npy embedding file.
        """
        import asyncio

        mask_dir = Path(settings.storage_dir) / "masks" / job_id
        mask_dir.mkdir(parents=True, exist_ok=True)

        loop = asyncio.get_event_loop()
        embedding = await loop.run_in_executor(
            None, self._extract_sync, image_path, mask_path
        )

        out_path = str(mask_dir / "pid.npy")
        np.save(out_path, embedding)
        return out_path

    def _extract_sync(self, image_path: str, mask_path: str) -> np.ndarray:
        """Synchronous embedding extraction (runs in thread pool)."""
        self._load_model()

        import torch

        img = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        mask_np = np.array(mask) / 255.0

        # Apply mask: black out background
        img_np = np.array(img).astype(np.float32)
        masked = img_np * mask_np[..., None]
        masked_img = Image.fromarray(masked.astype(np.uint8))

        # Process and extract embedding
        inputs = self._processor(images=masked_img, return_tensors="pt").to(
            self._device
        )
        with torch.no_grad():
            outputs = self._model(**inputs)

        # Use [CLS] token as the product identity embedding
        cls_embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy().flatten()
        return cls_embedding

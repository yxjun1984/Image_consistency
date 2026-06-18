"""In-memory multi-modal index for semantic tag and product matching.

Layer 3: Indexes semantic tags, visual features, and use scenarios.
Intentionally lightweight for v0 — uses in-memory dict structures.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from backend.config import settings
from backend.models.product import ProductProfile


@dataclass
class IndexEntry:
    """A single entry in the multi-modal index."""

    job_id: str
    product_type: str
    sub_category: str
    colors: list[str]
    materials: list[str]
    scenes: list[str]
    pid_embedding_path: str | None = None
    control_signal_paths: dict[str, str] = field(default_factory=dict)
    material_map_paths: dict[str, str] = field(default_factory=dict)
    part_relations: list[dict] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)


class Indexer:
    """Simple in-memory index for product analysis results."""

    def __init__(self) -> None:
        self._by_product_type: dict[str, list[IndexEntry]] = defaultdict(list)
        self._by_scene: dict[str, list[IndexEntry]] = defaultdict(list)
        self._entries: dict[str, IndexEntry] = {}

    def build_control_signals(
        self, image_path: str, product_mask_path: str, job_id: str
    ) -> dict[str, str]:
        """Create Canny/depth/normal structural maps for Layer 3.

        These files are lightweight local equivalents of the design's structure
        index and are saved so the generation trace can point to the exact
        controls used for grounding.
        """
        signal_dir = Path(settings.storage_dir) / "controls" / job_id
        signal_dir.mkdir(parents=True, exist_ok=True)

        image = np.array(Image.open(image_path).convert("RGB"))
        mask = np.array(Image.open(product_mask_path).convert("L")) > 127

        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        canny = cv2.Canny(gray, 80, 160)
        canny[~mask] = 0
        canny_path = str(signal_dir / "canny.png")
        Image.fromarray(canny).save(canny_path)

        ys, xs = np.where(mask)
        depth = np.zeros(gray.shape, dtype=np.uint8)
        normal = np.zeros((*gray.shape, 3), dtype=np.uint8)
        if len(ys):
            y1, y2 = ys.min(), ys.max()
            x1, x2 = xs.min(), xs.max()
            denom = max(1, y2 - y1)
            depth_vals = 255 - (((ys - y1) / denom) * 155).astype(np.uint8)
            depth[ys, xs] = depth_vals

            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            nz = np.ones_like(gx) * 255.0
            norm = np.sqrt(gx * gx + gy * gy + nz * nz)
            normal_map = np.dstack(
                (
                    ((gx / norm) * 127 + 128),
                    ((gy / norm) * 127 + 128),
                    ((nz / norm) * 127 + 128),
                )
            )
            normal[mask] = normal_map[mask].astype(np.uint8)

        depth_path = str(signal_dir / "depth.png")
        normal_path = str(signal_dir / "normal.png")
        Image.fromarray(depth).save(depth_path)
        Image.fromarray(normal).save(normal_path)

        return {"canny": canny_path, "depth": depth_path, "normal": normal_path}

    def extract_part_relations(self, part_masks: dict[str, str]) -> list[dict]:
        """Extract part position/proportion relations from saved part masks."""
        relations: list[dict] = []
        for name, path in part_masks.items():
            mask = np.array(Image.open(path).convert("L")) > 127
            ys, xs = np.where(mask)
            if len(ys) == 0:
                continue
            h, w = mask.shape
            x1, x2 = int(xs.min()), int(xs.max()) + 1
            y1, y2 = int(ys.min()), int(ys.max()) + 1
            relations.append(
                {
                    "part": name,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "center_norm": [
                        round(((x1 + x2) / 2) / max(w, 1), 4),
                        round(((y1 + y2) / 2) / max(h, 1), 4),
                    ],
                    "area_ratio": round(float(mask.sum()) / float(h * w), 6),
                }
            )
        return relations

    def index_product(
        self,
        job_id: str,
        profile: ProductProfile,
        pid_embedding_path: str | None = None,
        control_signal_paths: dict[str, str] | None = None,
        material_map_paths: dict[str, str] | None = None,
        part_relations: list[dict] | None = None,
    ) -> None:
        """Index a product profile for future retrieval."""
        entry = IndexEntry(
            job_id=job_id,
            product_type=profile.product_type,
            sub_category=profile.sub_category,
            colors=[c.color_name for c in profile.visual_features.dominant_colors],
            materials=[m.type for m in profile.visual_features.materials],
            scenes=[s.scene for s in profile.use_scenarios],
            pid_embedding_path=pid_embedding_path,
            control_signal_paths=control_signal_paths or {},
            material_map_paths=material_map_paths or {},
            part_relations=part_relations or [],
        )
        self._entries[job_id] = entry
        self._by_product_type[profile.product_type].append(entry)
        for scene in entry.scenes:
            self._by_scene[scene].append(entry)

    def search_by_type(self, product_type: str) -> list[IndexEntry]:
        """Find previous jobs for the same product type."""
        return self._by_product_type.get(product_type, [])

    def search_by_scene(self, scene: str) -> list[IndexEntry]:
        """Find previous jobs for the same scene."""
        return self._by_scene.get(scene, [])

    def get_entry(self, job_id: str) -> IndexEntry | None:
        """Get a specific index entry."""
        return self._entries.get(job_id)


# Global singleton
indexer = Indexer()

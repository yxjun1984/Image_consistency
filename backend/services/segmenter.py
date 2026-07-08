"""Image segmentation service using rembg (RMBG-2.0) for product mask extraction.

Falls back to rembg for CPU-friendly foreground/background separation.
For finer component-level masks, SAM2 can be added as an optional upgrade.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from backend.config import settings
from backend.services.physical_pipeline import PhysicalModelPipelineClient


class Segmenter:
    """Segment product images into foreground/background masks."""

    def __init__(
        self, physical_client: PhysicalModelPipelineClient | None = None
    ) -> None:
        self._session = None
        self._physical_client = physical_client or PhysicalModelPipelineClient()

    def _get_session(self):
        """Lazy-load rembg session."""
        if self._session is None:
            try:
                from rembg import new_session
            except SystemExit as exc:
                raise RuntimeError(
                    "rembg is installed without an ONNX Runtime backend. "
                    'Install CPU support with: pip install "rembg[cpu]"'
                ) from exc

            self._session = new_session(settings.rembg_model)
        return self._session

    async def segment(self, image_path: str, job_id: str, *, crop_bbox: tuple[int, int, int, int] | None = None) -> dict[str, str]:
        """Segment a product image, saving masks to storage.

        Args:
            image_path: Absolute path to the input image.
            job_id: Current job ID for storage path.
            crop_bbox: Optional (x1, y1, x2, y2) in pixel coords. When provided,
                the image is cropped to this region before segmentation and the
                resulting masks are remapped back to full-image coordinates.

        Returns:
            Dict with product/background masks plus lightweight part/material masks.
            When crop_bbox is used, includes an extra "mask_dilated_path" key.
        """
        import asyncio

        effective_path = image_path
        image_offset = (0, 0)
        full_size: tuple[int, int] | None = None
        crop_size: tuple[int, int] | None = None

        if crop_bbox is not None:
            x1, y1, x2, y2 = crop_bbox
            img = Image.open(image_path).convert("RGB")
            full_size = img.size  # (width, height)
            # Clamp bbox to image bounds
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(full_size[0], x2)
            y2 = min(full_size[1], y2)
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"Invalid crop_bbox: {crop_bbox}")
            crop_img = img.crop((x1, y1, x2, y2))
            crop_size = crop_img.size  # (width, height)
            mask_dir = Path(settings.storage_dir) / "masks" / job_id
            mask_dir.mkdir(parents=True, exist_ok=True)
            cropped_path = str(mask_dir / "cropped_input.png")
            crop_img.save(cropped_path)
            effective_path = cropped_path
            image_offset = (x1, y1)

        if settings.segmentation_backend == "physical" or settings.physical_pipeline_required:
            masks = await self._physical_client.segment(effective_path, job_id)
            self._validate_physical_masks(masks)

            if crop_bbox is not None and full_size is not None and crop_size is not None:
                masks = self._remap_masks_to_full(masks, image_path, job_id, image_offset, crop_size)

            # Snap the (full-coordinate) product mask to true image edges.
            self._apply_edge_refinement(masks, image_path)

            # Dilate mask when using crop_bbox (Tier 2/3 fallback)
            if crop_bbox is not None:
                product_mask_path = masks.get("product", "")
                if product_mask_path:
                    dilated_path = self._dilate_mask(product_mask_path, mask_dir)
                    masks["mask_dilated"] = str(dilated_path)

            return masks

        mask_dir = Path(settings.storage_dir) / "masks" / job_id
        mask_dir.mkdir(parents=True, exist_ok=True)

        img = Image.open(effective_path).convert("RGB")
        img_np = np.array(img)

        # Run rembg in a thread to avoid blocking the event loop
        loop = asyncio.get_event_loop()
        mask_np = await loop.run_in_executor(None, self._predict_mask, img_np)

        # Save product mask
        mask_img = Image.fromarray((mask_np * 255).astype(np.uint8))
        mask_path = str(mask_dir / "product_mask.png")
        mask_img.save(mask_path)

        bg_path = str(mask_dir / "background_mask.png")
        Image.fromarray(((1.0 - mask_np) * 255).astype(np.uint8)).save(bg_path)

        part_paths = self._save_part_masks(mask_np, mask_dir)
        material_paths = self._save_material_masks(img_np, mask_np, mask_dir)

        result = {
            "product": mask_path,
            "background": bg_path,
            "parts": part_paths,
            "materials": material_paths,
        }

        if crop_bbox is not None and full_size is not None:
            result = self._remap_masks_to_full(result, image_path, job_id, image_offset, (crop_bbox[2] - crop_bbox[0], crop_bbox[3] - crop_bbox[1]))

        # Snap the (full-coordinate) product mask to true image edges.
        self._apply_edge_refinement(result, image_path)

        if crop_bbox is not None and result.get("product"):
            dilated = self._dilate_mask(str(result["product"]), mask_dir)
            result["mask_dilated"] = str(dilated)

        return result

    def _apply_edge_refinement(self, masks: dict, image_path: str) -> None:
        """Refine the product mask boundary toward true image edges, in place.

        Applies to both the physical and rembg backends. Fully guarded — a
        failure or a low-confidence refine leaves the original mask untouched
        (see mask_refine.refine_to_edges), so segmentation is never degraded.
        """
        import logging

        product_path = masks.get("product")
        if not product_path or not Path(str(product_path)).exists():
            return
        try:
            import cv2

            from backend.services.mask_refine import refine_to_edges

            img = np.array(Image.open(image_path).convert("RGB"))
            coarse = np.array(Image.open(str(product_path)).convert("L"))
            if coarse.shape[:2] != img.shape[:2]:
                coarse = cv2.resize(
                    coarse, (img.shape[1], img.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
            refined = refine_to_edges(img, coarse > 127)
            Image.fromarray(
                (np.clip(refined, 0.0, 1.0) * 255).astype(np.uint8)
            ).save(str(product_path))
        except Exception:
            logging.getLogger(__name__).warning(
                "Edge refinement skipped for %s", product_path, exc_info=True
            )

    @staticmethod
    def _remap_masks_to_full(
        masks: dict[str, object],
        original_image_path: str,
        job_id: str,
        offset: tuple[int, int],
        crop_size: tuple[int, int],
    ) -> dict[str, str]:
        """Remap masks from cropped coordinates back to full-image coordinates.

        Saves new mask files for product, background, parts, and materials with
        the crop region placed at the correct offset in a full-size canvas.
        """
        import cv2

        full_img = np.array(Image.open(original_image_path).convert("RGB"))
        full_h, full_w = full_img.shape[:2]
        ox, oy = offset
        crop_w, crop_h = crop_size

        mask_dir = Path(settings.storage_dir) / "masks" / job_id
        remapped: dict[str, str] = {}

        def _remap_single(mask_path: str | None, name: str) -> str | None:
            if not mask_path or not Path(mask_path).exists():
                return None
            mask = np.array(Image.open(mask_path).convert("L"))
            # Resize to crop size if needed (in case segmenter changed resolution)
            if mask.shape[0] != crop_h or mask.shape[1] != crop_w:
                mask = cv2.resize(mask, (crop_w, crop_h), interpolation=cv2.INTER_NEAREST)
            full_mask = np.zeros((full_h, full_w), dtype=np.uint8)
            full_mask[oy:oy + crop_h, ox:ox + crop_w] = mask
            out_path = str(mask_dir / f"{name}_full.png")
            Image.fromarray(full_mask).save(out_path)
            return out_path

        product = _remap_single(str(masks.get("product", "")), "product_mask")
        if product:
            remapped["product"] = product
        background = _remap_single(str(masks.get("background", "")), "background_mask")
        if background:
            remapped["background"] = background

        parts = masks.get("parts")
        if isinstance(parts, dict):
            part_remapped: dict[str, str] = {}
            for name, path in parts.items():
                rp = _remap_single(str(path), f"part_{name}")
                if rp:
                    part_remapped[str(name)] = rp
            if part_remapped:
                remapped["parts"] = part_remapped  # type: ignore[assignment]

        materials = masks.get("materials")
        if isinstance(materials, dict):
            mat_remapped: dict[str, str] = {}
            for name, path in materials.items():
                rp = _remap_single(str(path), f"material_{name}")
                if rp:
                    mat_remapped[str(name)] = rp
            if mat_remapped:
                remapped["materials"] = mat_remapped  # type: ignore[assignment]

        return remapped

    @staticmethod
    def _dilate_mask(mask_path: str, output_dir: Path) -> Path:
        """Dilate mask outward by ~5% of the image's short side, with soft edge.

        Uses an elliptical structuring element for dilation followed by Gaussian
        blur for a soft transition at the expanded boundary. The original mask
        interior is kept intact (hard > 0.5 threshold preserved).
        """
        import cv2

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.size == 0:
            return Path(mask_path)

        h, w = mask.shape[:2]
        short_side = min(h, w)
        dilate_px = max(3, int(short_side * 0.05))
        blur_px = max(2, dilate_px // 2)
        if blur_px % 2 == 0:
            blur_px += 1  # Gaussian blur kernel must be odd

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1))
        dilated = cv2.dilate(mask, kernel, iterations=1)

        # Gaussian blur for soft edge transition
        dilated_float = dilated.astype(np.float32)
        blurred = cv2.GaussianBlur(dilated_float, (blur_px, blur_px), 0)

        # Hard threshold inside original mask boundary so product pixels stay fully protected
        original_bool = mask > 127
        blurred[original_bool] = 255.0

        result = np.clip(blurred, 0, 255).astype(np.uint8)
        out_path = output_dir / "product_mask_dilated.png"
        cv2.imwrite(str(out_path), result)
        return out_path

    @staticmethod
    def _validate_physical_masks(masks: dict) -> None:
        """Require design-level segmentation outputs in strict mode."""
        missing: list[str] = []
        if not masks.get("product"):
            missing.append("product mask")
        if not masks.get("background"):
            missing.append("background mask")
        if not isinstance(masks.get("parts"), dict) or not masks["parts"]:
            missing.append("part masks")
        if not isinstance(masks.get("materials"), dict) or not masks["materials"]:
            missing.append("material masks")
        if missing:
            raise ValueError(
                "Physical segmentation response is incomplete: " + ", ".join(missing)
            )

    def _predict_mask(self, img_np: np.ndarray) -> np.ndarray:
        """Run rembg inference and return the soft alpha matte (0..1).

        The alpha-matting result carries an accurate soft edge for reflective /
        fuzzy / hair boundaries. Previously this was re-binarized at > 0.5,
        discarding that edge; keeping the soft matte preserves it for the
        compositor's blend and for GrabCut edge refinement.
        """
        session = self._get_session()
        from rembg import remove

        result = remove(
            Image.fromarray(img_np),
            session=session,
            only_mask=True,
            alpha_matting=True,
            alpha_matting_foreground_threshold=240,
            alpha_matting_background_threshold=10,
            alpha_matting_erode_size=10,
        )
        mask = np.array(result.convert("L")).astype(np.float32) / 255.0
        return np.clip(mask, 0.0, 1.0)

    def _save_part_masks(self, mask_np: np.ndarray, mask_dir: Path) -> dict[str, str]:
        """Save connected-component part masks as a SAM2/Grounding-DINO stand-in.

        The design calls for product/part/material masks. In the lightweight local
        pipeline we keep the exact product mask and decompose visible connected
        product regions into deterministic part masks so later layers can trace
        placement/proportion metadata even when SAM2 is not installed.

        Enhancement: edge-guided subdivision — Canny edges inside large connected
        components are used to split them into finer sub-parts, yielding more
        meaningful part topology for the identity contract.
        """
        import cv2

        binary = (mask_np > 0.5).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
        total_area = float(binary.sum())
        components: list[tuple[int, int]] = []
        for label in range(1, num_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if total_area and area / total_area >= 0.005:  # lowered from 0.01
                components.append((label, area))

        components.sort(key=lambda item: item[1], reverse=True)
        if not components and total_area:
            components = [(1, int(total_area))]

        # Edge-guided subdivision for large components
        subdivided: dict[int, np.ndarray] = {}
        for label, area in components[:8]:
            component_mask = (labels == label).astype(np.uint8)
            if area / max(total_area, 1) > 0.30:
                subdivided[label] = self._subdivide_by_edges(
                    component_mask, labels, label
                )
            else:
                subdivided[label] = component_mask

        paths: dict[str, str] = {}
        part_idx = 1
        for label, _ in components[:8]:
            sub_mask = subdivided[label]
            # If subdivision produced multiple sub-regions, save each
            sub_labels, sub_n = cv2.connectedComponentsWithStats(
                sub_mask, connectivity=8
            )
            for sub_label in range(1, min(sub_n, 5)):
                sub_component = (sub_labels == sub_label).astype(np.uint8) * 255
                if sub_component.sum() < 32:
                    continue
                path = str(mask_dir / f"part_{part_idx}_mask.png")
                Image.fromarray(sub_component).save(path)
                paths[f"part_{part_idx}"] = path
                part_idx += 1
            if sub_n <= 1:
                part_mask = sub_mask * 255
                path = str(mask_dir / f"part_{part_idx}_mask.png")
                Image.fromarray(part_mask).save(path)
                paths[f"part_{part_idx}"] = path
                part_idx += 1
        return paths

    @staticmethod
    def _subdivide_by_edges(
        component_mask: np.ndarray, labels: np.ndarray, label: int
    ) -> np.ndarray:
        """Split a large component mask along internal Canny edges."""
        import cv2

        ys, xs = np.where(component_mask)
        if len(ys) < 64:
            return component_mask
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        x1, x2 = int(xs.min()), int(xs.max()) + 1

        # Extract the component's bounding box region from the full label map
        region = (labels[y1:y2, x1:x2] == label).astype(np.uint8) * 255

        # Detect internal edges within this region
        edges = cv2.Canny(region, 30, 100)
        # Dilate edges to create cutting lines
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        edges_dilated = cv2.dilate(edges, kernel, iterations=1)

        # Subtract edges from the component to split it
        split = region.copy()
        split[edges_dilated > 0] = 0

        # Only keep the largest resulting fragments (>= 5% of region area)
        num_labels_sub, sub_labels, sub_stats, _ = cv2.connectedComponentsWithStats(
            split, connectivity=8
        )
        region_area = max(1, int(region.sum() / 255))
        result = np.zeros_like(component_mask, dtype=np.uint8)
        for sub_l in range(1, num_labels_sub):
            sub_area = int(sub_stats[sub_l, cv2.CC_STAT_AREA])
            if sub_area / region_area >= 0.05:
                sub_ys, sub_xs = np.where(sub_labels == sub_l)
                result[y1 + sub_ys, x1 + sub_xs] = 1

        return result if result.any() else component_mask

    def _save_material_masks(
        self, img_np: np.ndarray, mask_np: np.ndarray, mask_dir: Path
    ) -> dict[str, str]:
        """Save color/material region masks from product pixels.

        Enhancement: dual-space clustering (RGB + LAB) with Gabor texture response
        for finer material differentiation. LAB-space clusters align with CIEDE2000
        perceptual distance, and Gabor features separate same-color-different-texture
        regions (e.g. matte vs glossy surfaces of the same color).
        """
        import cv2

        product_mask = mask_np > 0.5
        pixels_rgb = img_np[product_mask]
        if len(pixels_rgb) == 0:
            return {}

        # Build feature vector: RGB (3) + LAB (3) + Gabor response (2)
        img_lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
        pixels_lab = img_lab[product_mask]

        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gabor_features = self._gabor_response_map(gray)

        feature_dims = 8  # RGB(3) + LAB(3) + Gabor(2)
        features = np.zeros((len(pixels_rgb), feature_dims), dtype=np.float32)
        features[:, 0:3] = pixels_rgb.astype(np.float32) / 255.0
        features[:, 3:6] = pixels_lab.astype(np.float32) / np.array([100.0, 255.0, 255.0])
        features[:, 6:8] = np.column_stack(
            [gabor_features[0][product_mask], gabor_features[1][product_mask]]
        ).astype(np.float32)

        k = max(2, min(6, len(pixels_rgb) // 150 + 1))
        sample = features.astype(np.float32)
        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.1,
        )
        _compactness, labels, centers = cv2.kmeans(
            sample,
            k,
            None,
            criteria,
            5,
            cv2.KMEANS_PP_CENTERS,
        )

        full_labels = np.full(mask_np.shape, -1, dtype=np.int32)
        full_labels[product_mask] = labels.flatten()
        order = np.argsort(-np.bincount(labels.flatten(), minlength=k))

        paths: dict[str, str] = {}
        for rank, cluster_id in enumerate(order, start=1):
            mat_mask = (full_labels == int(cluster_id)).astype(np.uint8) * 255
            if mat_mask.sum() == 0:
                continue
            r, g, b = centers[int(cluster_id), 0:3].astype(np.float64)
            r = int(min(255, max(0, r * 255)))
            g = int(min(255, max(0, g * 255)))
            b = int(min(255, max(0, b * 255)))
            path = str(mask_dir / f"material_{rank}_{r:02x}{g:02x}{b:02x}.png")
            Image.fromarray(mat_mask).save(path)
            paths[f"material_{rank}"] = path

        # Also save edge/texture region masks
        edge_paths = self._save_edge_region_masks(gray, mask_np, mask_dir)
        paths.update(edge_paths)
        return paths

    @staticmethod
    def _gabor_response_map(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute 2-channel Gabor texture response for material separation.

        Returns two filter responses tuned to different spatial frequencies —
        low for coarse textures (fabric weave, wood grain) and high for fine
        textures (metal brushing, smooth plastic specular).
        """
        import cv2

        h, w = gray.shape
        # Normalize gray to [0, 1] range
        gray_f = gray.astype(np.float32) / 255.0

        # Low-frequency Gabor (coarse textures)
        kernel_low = cv2.getGaborKernel(
            (21, 21), sigma=4.0, theta=0, lambd=10.0, gamma=0.5, psi=0
        )
        response_low = cv2.filter2D(gray_f, cv2.CV_32F, kernel_low)

        # High-frequency Gabor (fine textures)
        kernel_high = cv2.getGaborKernel(
            (11, 11), sigma=2.0, theta=np.pi / 4, lambd=4.0, gamma=0.5, psi=0
        )
        response_high = cv2.filter2D(gray_f, cv2.CV_32F, kernel_high)

        return response_low, response_high

    @staticmethod
    def _save_edge_region_masks(
        gray: np.ndarray,
        mask_np: np.ndarray,
        mask_dir: Path,
    ) -> dict[str, str]:
        """Extract high-frequency edge-density regions as auxiliary masks.

        Identifies product regions with concentrated edges (text/logos/seams/
        surface texture) and saves them as separate mask files for downstream
        verification and grounding.
        """
        import cv2

        product_mask = mask_np > 0.5
        if not product_mask.any():
            return {}

        # Compute edge density in local windows
        edges = cv2.Canny(
            gray.astype(np.uint8), threshold1=50, threshold2=150
        ).astype(np.float32)
        kernel = np.ones((9, 9), dtype=np.float32) / 81.0
        edge_density = cv2.filter2D(edges, cv2.CV_32F, kernel)

        # High edge-density regions (top 30% within product mask)
        density_values = edge_density[product_mask]
        if len(density_values) < 32:
            return {}
        threshold = np.percentile(density_values, 70)
        high_density = (edge_density > threshold) & product_mask

        # Texture regions: moderate edge density (30-70 percentile)
        mid_low = np.percentile(density_values, 30)
        texture_regions = (
            (edge_density > mid_low) & (edge_density <= threshold) & product_mask
        )

        paths: dict[str, str] = {}
        if high_density.any():
            hd_path = str(mask_dir / "edge_high_density.png")
            Image.fromarray(high_density.astype(np.uint8) * 255).save(hd_path)
            paths["edge_regions"] = hd_path

        if texture_regions.any():
            tex_path = str(mask_dir / "texture_regions.png")
            Image.fromarray(texture_regions.astype(np.uint8) * 255).save(tex_path)
            paths["texture_regions"] = tex_path

        return paths

    async def close(self) -> None:
        self._session = None
        await self._physical_client.close()

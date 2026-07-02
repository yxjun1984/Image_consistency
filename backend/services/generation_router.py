"""Routes generation payloads to the configured image backend."""

from __future__ import annotations

from PIL import Image

from backend.services.gen_client import GenerationClient
from backend.services.generation_payload import GenerationPayload


class GenerationBackendRouter:
    """Execute model generation and persist the raw generated image."""

    async def generate_raw(
        self,
        client: GenerationClient,
        payload: GenerationPayload,
    ) -> Image.Image:
        img_bytes = await client.generate(
            prompt=payload.prompt,
            size=payload.size,
            reference_image_path=payload.reference_image_path,
            additional_reference_paths=payload.additional_reference_paths,
            product_mask_path=payload.product_mask_path,
            product_layer_path=payload.product_layer_path,
            control_signal_paths=payload.control_signal_paths,
            material_map_paths=payload.material_map_paths,
            part_relations=payload.part_relations,
            identity_embedding_path=payload.identity_embedding_path,
            force_physical=payload.force_physical,
            force_mouxihub=payload.force_mouxihub,
        )
        with open(payload.raw_path, "wb") as f:
            f.write(img_bytes)

        generated_img = Image.open(payload.raw_path).convert("RGB")
        if generated_img.size != payload.target_size:
            generated_img = generated_img.resize(
                payload.target_size,
                Image.Resampling.LANCZOS,
            )
            generated_img.save(payload.raw_path)
        return generated_img

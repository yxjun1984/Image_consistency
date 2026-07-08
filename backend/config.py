"""Application configuration via environment variables."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from .env file."""

    # Dashscope VLM
    dashscope_api_key: str = ""
    dashscope_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    vlm_model_name: str = "qwen2.5-vl-32b-instruct"

    # Mouxihub Image Generation (gpt-image-2 proxy)
    mouxihub_api_key: str = ""
    mouxihub_base_url: str = "https://apicn.mouxihub.com"
    gen_model_name: str = "gpt-image-2"
    mouxihub_timeout_s: float = 420.0
    mouxihub_grounding_max_side: int = 1024
    mouxihub_grounding_max_side_product: int = 2048
    mouxihub_grounding_jpeg_quality: int = 82
    mouxihub_debug_print: bool = False

    # Physical-grade model pipeline.
    #
    # When physical_pipeline_required is true, analysis/generation uses real
    # model services for SAM2/GroundingDINO segmentation, control-map
    # preprocessing, and IP-Adapter + ControlNet + masked diffusion generation.
    # Missing services fail the job instead of falling back to lightweight local
    # approximations.
    physical_pipeline_required: bool = True
    segmentation_backend: str = "physical"  # "rembg" or "physical"
    # rembg model for the local/fallback segmentation path. BiRefNet gives much
    # sharper product cutouts than the legacy u2net; keep u2net as a fallback.
    rembg_model: str = "birefnet-general"
    # Product lighting fusion (scheme A compositor + verifier). When false, the
    # compositor reverts to the legacy flat-fill hard-replace and the verifier
    # skips lighting normalization. Kill-switch for one-click rollback / A-B.
    product_lighting_fusion: bool = True
    # --- Remote best-effort consistency (GPU-free, no paste-back) ---
    # Canvas mode for the Mouxihub edit call: "protect" shows the real product
    # under a protect mask (identity carried by the model + prompt, verified,
    # not pasted); "gray" is the legacy scheme-A gray-placeholder fallback.
    remote_edit_mode: str = "protect"  # "protect" | "gray"
    # Feedback-driven retry budget for the remote candidate loop.
    remote_feedback_retries: int = 2
    # Scene-coherence soft gate (SceneVerifier). No-op without a dashscope key.
    scene_gate_enabled: bool = True
    # Below this product-identity confidence the output is completed but flagged
    # low-confidence (advise reshoot) rather than failed — GPU-free/no-paste has
    # no local salvage.
    identity_advisory_floor: float = 0.3
    # Targeted paste-back for hard product kinds (text_logo/transparent/set) only.
    # Off by default; enable only if the milestone-0 mask-fidelity probe shows the
    # model does not hold those kinds under the protect mask.
    hard_kind_paste_fallback: bool = False
    control_backend: str = "physical"  # "local" or "physical"
    generation_backend: str = "physical"  # "mouxihub" or "physical"
    physical_pipeline_base_url: str = ""
    physical_pipeline_api_key: str = ""
    physical_pipeline_timeout_s: float = 300.0
    physical_generation_timeout_s: float = 1800.0
    physical_segment_endpoint: str = "/v1/product/segment"
    physical_controls_endpoint: str = "/v1/product/controls"
    physical_generate_endpoint: str = "/v1/product/generate"
    physical_segmenter_model: str = "sam2-grounding-dino"
    physical_depth_model: str = "zoedepth"
    physical_normal_model: str = "dsine"
    physical_generation_model: str = "sdxl-controlnet-ipadapter-inpaint"
    strict_diffusion_model_id: str = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
    strict_diffusion_device: str = "cuda"
    strict_diffusion_steps: int = 10
    strict_diffusion_guidance: float = 6.0
    strict_ip_adapter_path: str = ""
    strict_ip_adapter_subfolder: str = "sdxl_models"
    strict_ip_adapter_weight_name: str = "ip-adapter_sdxl.safetensors"
    strict_controlnet_canny: str = ""
    strict_controlnet_depth: str = ""
    strict_controlnet_normal: str = ""
    raw_product_confidence_threshold: float = 0.35
    raw_product_confidence_required: bool = True
    raw_generation_max_retries: int = 1
    final_generation_max_retries: int = 1
    physical_generation_max_side: int = 1024
    physical_generation_candidate_count: int = 3
    physical_generation_feedback_retries: int = 1

    # Product anchor lock policy.
    # "rigid" locks the product position/pose exactly; the verifier skips
    # geometric alignment and treats any candidate pose drift as a failure.
    # "reposeable" keeps current behavior: the product may move when the
    # personalized prompt asks for it, and geometric alignment gates it.
    anchor_lock_mode: str = "reposeable"

    # Scene integrity gate: when true, final verification also rejects duplicate
    # products, ghost silhouettes, or product-colored artifacts outside the
    # locked product mask. Disable only for multiplicity scenes where repeated
    # identical products are expected.
    scene_integrity_required: bool = True
    scene_integrity_max_outside_product_ratio: float = 0.015

    # Local model cache. Keep DINOv2 local to avoid runtime Hugging Face HEAD
    # retries during analysis and verification.
    dinov2_model_name: str = "facebook/dinov2-base"
    dinov2_local_dir: str = "./storage/models/dinov2-base"
    dinov2_local_files_only: bool = True

    # Storage (relative paths are resolved to absolute at init)
    storage_dir: str = "./storage"
    upload_max_files: int = 5
    max_image_size_mb: int = 20

    # Server
    host: str = "0.0.0.0"
    port: int = 8000

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()

# Resolve storage_dir to absolute path at import time
# This ensures OpenCV and other C-libraries can find files regardless of CWD
settings.storage_dir = str(Path(settings.storage_dir).resolve())
settings.dinov2_local_dir = str(Path(settings.dinov2_local_dir).resolve())

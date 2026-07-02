"""Adaptive product identity contract.

The contract is the shared source of truth between prompting, compositing, and
verification. It is intentionally derived from observed product evidence instead
of a fixed product-type template so unusual products can still be protected.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ProductInstanceContract:
    id: str
    role: str = "primary_product"
    source_image_index: int = 0
    name: str = ""
    category: str = ""
    description: str = ""
    attributes: list[str] = field(default_factory=list)
    must_preserve: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ProductIdentityContract:
    product_kinds: list[str] = field(default_factory=list)
    instances: list[ProductInstanceContract] = field(default_factory=list)
    part_names: list[str] = field(default_factory=list)
    material_names: list[str] = field(default_factory=list)
    texture_names: list[str] = field(default_factory=list)
    logo_text_regions: list[str] = field(default_factory=list)
    part_evidence: list[dict] = field(default_factory=list)
    must_preserve: list[str] = field(default_factory=list)
    allowed_scene_changes: list[str] = field(default_factory=list)
    forbidden_product_changes: list[str] = field(default_factory=list)
    verification_gates: list[str] = field(default_factory=list)
    inventory_policy: str = "single_primary_product"
    allows_repeated_instances: bool = False
    requires_manual_confirmation: bool = False
    manual_confirmation_reasons: list[str] = field(default_factory=list)
    confidence: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "product_kinds": list(self.product_kinds),
            "instances": [instance.__dict__ for instance in self.instances],
            "part_names": list(self.part_names),
            "material_names": list(self.material_names),
            "texture_names": list(self.texture_names),
            "logo_text_regions": list(self.logo_text_regions),
            "part_evidence": list(self.part_evidence),
            "must_preserve": list(self.must_preserve),
            "allowed_scene_changes": list(self.allowed_scene_changes),
            "forbidden_product_changes": list(self.forbidden_product_changes),
            "verification_gates": list(self.verification_gates),
            "inventory_policy": self.inventory_policy,
            "allows_repeated_instances": self.allows_repeated_instances,
            "requires_manual_confirmation": self.requires_manual_confirmation,
            "manual_confirmation_reasons": list(self.manual_confirmation_reasons),
            "confidence": float(self.confidence),
        }

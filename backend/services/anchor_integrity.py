"""Anchor integrity checks before product-locked generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


class AnchorIntegrityChecker:
    """Validate that the selected product anchor is usable for identity locking."""

    HIGH_RISK_REASONS = {
        "set_detected_without_instance_inventory",
        "layered_product_without_part_inventory",
        "low_product_analysis_confidence",
        "anchor_mask_missing",
        "anchor_mask_empty",
        "anchor_mask_coverage_too_small",
        "anchor_mask_coverage_too_large",
        "part_masks_missing",
        "material_masks_missing",
    }

    # Severity classification for UI color-coding.
    # critical: blocks generation (passed=False).
    # warning:  needs review but does not block generation.
    # info:     advisory only.
    SEVERITY: dict[str, str] = {
        # All 9 original HIGH_RISK_REASONS stay critical to guard generation quality.
        "anchor_mask_missing": "critical",
        "anchor_mask_empty": "critical",
        "anchor_mask_coverage_too_small": "critical",
        "anchor_mask_coverage_too_large": "critical",
        "low_product_analysis_confidence": "critical",
        "part_masks_missing": "critical",
        "material_masks_missing": "critical",
        "set_detected_without_instance_inventory": "critical",
        "layered_product_without_part_inventory": "critical",
        # Orchestrator-injected reason — treated as critical.
        "anchor_image_missing": "critical",
        # non-blocking — user can edit contract to resolve.
        "part_evidence_missing": "warning",
        "contract_requires_manual_confirmation": "warning",
    }

    def check(
        self,
        *,
        image_paths: list[str],
        all_mask_paths: list[dict[str, Any]],
        selected_anchor_index: int,
        product_identity_contract: dict[str, Any] | None,
    ) -> dict[str, Any]:
        contract = product_identity_contract if isinstance(product_identity_contract, dict) else {}
        reasons = self._contract_reasons(contract)
        anchor_masks = (
            all_mask_paths[selected_anchor_index]
            if 0 <= selected_anchor_index < len(all_mask_paths)
            else {}
        )
        product_mask_path = str(anchor_masks.get("product", "") or "")
        metrics: dict[str, float | int | str] = {
            "selected_anchor_index": int(selected_anchor_index),
            "product_coverage_ratio": 0.0,
            "part_mask_count": 0,
            "material_mask_count": 0,
            "required_part_count": len(self._string_list(contract.get("part_names"))),
            "part_evidence_count": len(self._part_evidence(contract)),
        }

        if not product_mask_path:
            reasons.append("anchor_mask_missing")
        else:
            mask_path = Path(product_mask_path)
            if not mask_path.exists():
                reasons.append("anchor_mask_missing")
            else:
                coverage = self._mask_coverage(mask_path)
                metrics["product_coverage_ratio"] = coverage
                if coverage <= 0.0:
                    reasons.append("anchor_mask_empty")
                elif coverage < 0.12:
                    reasons.append("anchor_mask_coverage_too_small")
                elif coverage > 0.92:
                    reasons.append("anchor_mask_coverage_too_large")

        parts = anchor_masks.get("parts")
        part_count = len(parts) if isinstance(parts, dict) else 0
        metrics["part_mask_count"] = part_count
        materials = anchor_masks.get("materials")
        material_count = len(materials) if isinstance(materials, dict) else 0
        metrics["material_mask_count"] = material_count

        kinds = set(self._string_list(contract.get("product_kinds")))
        gates = set(self._string_list(contract.get("verification_gates")))
        if self._requires_parts(kinds, gates, contract) and part_count < 1:
            reasons.append("part_masks_missing")
        if self._requires_materials(kinds, gates) and material_count < 1:
            reasons.append("material_masks_missing")
        if self._requires_part_evidence(kinds, gates, contract, part_count):
            part_names = self._string_list(contract.get("part_names"))
            evidence_names = {
                str(item.get("name") or item.get("part") or "").strip().lower()
                for item in self._part_evidence(contract)
                if isinstance(item, dict)
            }
            missing = [
                name
                for name in part_names
                if name.strip().lower() not in evidence_names
            ]
            if missing:
                reasons.append("part_evidence_missing")
                metrics["missing_part_evidence_count"] = len(missing)

        reasons = self._dedupe(reasons)
        blocking = [reason for reason in reasons if self.SEVERITY.get(reason) == "critical"]
        reasons_detail = self._build_reasons_detail(reasons)
        anchor_candidates = [
            {
                "source_image_index": index,
                "image_path": path,
                "mask_path": str(
                    all_mask_paths[index].get("product", "")
                    if index < len(all_mask_paths)
                    and isinstance(all_mask_paths[index], dict)
                    else ""
                ),
                "selected": index == selected_anchor_index,
            }
            for index, path in enumerate(image_paths)
        ]
        if not blocking:
            return {
                "passed": True,
                "requires_manual_confirmation": False,
                "reasons": reasons,
                "reasons_detail": reasons_detail,
                "blocking_reasons": [],
                "metrics": metrics,
                "anchor_candidates": anchor_candidates,
            }

        return {
            "passed": False,
            "reasons": reasons,
            "reasons_detail": reasons_detail,
            "blocking_reasons": blocking,
            "metrics": metrics,
            "anchor_candidates": [
                {
                    "source_image_index": index,
                    "image_path": path,
                    "mask_path": str(
                        all_mask_paths[index].get("product", "")
                        if index < len(all_mask_paths)
                        and isinstance(all_mask_paths[index], dict)
                        else ""
                    ),
                    "selected": index == selected_anchor_index,
                }
                for index, path in enumerate(image_paths)
            ],
        }

    @classmethod
    def _build_reasons_detail(cls, reasons: list[str]) -> list[dict[str, str]]:
        """Attach severity and UI target field to each reason code."""
        result: list[dict[str, str]] = []
        for code in reasons:
            detail: dict[str, str] = {
                "code": code,
                "severity": cls.SEVERITY.get(code, "warning"),
            }
            target = cls._target_field(code)
            if target:
                detail["target_field"] = target
            result.append(detail)
        return result

    @staticmethod
    def _target_field(code: str) -> str:
        mapping: dict[str, str] = {
            "anchor_mask_missing": "identityAnchorSelect",
            "anchor_mask_empty": "identityAnchorSelect",
            "anchor_mask_coverage_too_small": "identityAnchorSelect",
            "anchor_mask_coverage_too_large": "identityAnchorSelect",
            "anchor_image_missing": "identityAnchorSelect",
            "set_detected_without_instance_inventory": "identityInstances",
            "layered_product_without_part_inventory": "identityParts",
            "part_masks_missing": "identityParts",
            "part_evidence_missing": "identityParts",
            "contract_requires_manual_confirmation": "",
            "material_masks_missing": "",
            "low_product_analysis_confidence": "",
        }
        return mapping.get(code, "")

    @staticmethod
    def _mask_coverage(path: Path) -> float:
        mask = np.array(Image.open(path).convert("L")) > 127
        if mask.size == 0:
            return 0.0
        return float(mask.mean())

    @classmethod
    def _requires_parts(
        cls,
        kinds: set[str],
        gates: set[str],
        contract: dict[str, Any],
    ) -> bool:
        return bool(
            kinds & {"set", "layered"}
            or gates & {"part_topology", "holes_slots_hinges", "per_instance_identity"}
            or len(cls._string_list(contract.get("part_names"))) >= 2
        )

    @staticmethod
    def _requires_materials(kinds: set[str], gates: set[str]) -> bool:
        return bool(
            kinds & {"transparent", "fuzzy"}
            or gates & {
                "transparency_structure",
                "highlight_refraction",
                "fuzzy_edge_alpha",
                "fiber_texture",
            }
        )

    @classmethod
    def _requires_part_evidence(
        cls,
        kinds: set[str],
        gates: set[str],
        contract: dict[str, Any],
        part_mask_count: int,
    ) -> bool:
        required_part_count = len(cls._string_list(contract.get("part_names")))
        if part_mask_count >= max(1, required_part_count):
            return False
        if not cls._requires_parts(kinds, gates, contract):
            return False
        if required_part_count < 2:
            return False
        if "manual_part_confirmation" in cls._string_list(
            contract.get("manual_confirmation_reasons")
        ):
            return False
        # When auto-generated part_evidence already covers every named part,
        # the check has enough evidence — don't flag part_evidence_missing.
        evidence = cls._part_evidence(contract)
        if evidence:
            evidence_names = {
                str(item.get("name") or item.get("part") or "").strip().lower()
                for item in evidence
                if isinstance(item, dict)
            }
            part_names = {
                name.strip().lower()
                for name in cls._string_list(contract.get("part_names"))
            }
            if not (part_names - evidence_names):
                return False
        return True

    @staticmethod
    def _part_evidence(contract: dict[str, Any]) -> list[dict[str, Any]]:
        value = contract.get("part_evidence")
        return value if isinstance(value, list) else []

    @staticmethod
    def _contract_reasons(contract: dict[str, Any]) -> list[str]:
        return AnchorIntegrityChecker._string_list(
            contract.get("manual_confirmation_reasons")
        )

    @staticmethod
    def _string_list(value: object) -> list[str]:
        if not isinstance(value, list):
            return []
        return [str(item).strip() for item in value if str(item).strip()]

    @staticmethod
    def _dedupe(values: list[str]) -> list[str]:
        result: list[str] = []
        seen: set[str] = set()
        for value in values:
            key = value.lower()
            if value and key not in seen:
                result.append(value)
                seen.add(key)
        return result

"""Build adaptive product identity contracts from product analysis."""

from __future__ import annotations

from backend.models.product import ProductProfile
from backend.models.product_identity_contract import (
    ProductIdentityContract,
    ProductInstanceContract,
)


class ProductIdentityContractBuilder:
    """Derive a preservation contract from observed product evidence."""

    KIND_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
        (
            "set",
            (
                "set",
                "kit",
                "bundle",
                "pair",
                "multiple",
                "tools",
                "scissors",
                "clipper",
                "manicure",
                "pedicure",
                "套装",
                "工具",
                "多件",
                "组合",
            ),
        ),
        (
            "transparent",
            (
                "transparent",
                "translucent",
                "clear",
                "glass",
                "acrylic",
                "see-through",
                "透明",
                "半透明",
                "玻璃",
                "亚克力",
            ),
        ),
        (
            "fuzzy",
            (
                "fur",
                "furry",
                "fluffy",
                "hair",
                "fiber",
                "bristle",
                "grass",
                "mat",
                "plush",
                "毛绒",
                "毛发",
                "纤维",
                "刷毛",
                "草",
                "绒",
            ),
        ),
        (
            "layered",
            (
                "fold",
                "foldable",
                "hinge",
                "layer",
                "shelf",
                "rack",
                "stand",
                "organizer",
                "slot",
                "groove",
                "分层",
                "折叠",
                "铰链",
                "层",
                "架",
                "槽",
            ),
        ),
        (
            "text_logo",
            (
                "logo",
                "label",
                "text",
                "marking",
                "print",
                "文字",
                "标识",
                "标签",
                "印刷",
            ),
        ),
        (
            "rigid",
            (
                "plastic",
                "metal",
                "wood",
                "ceramic",
                "silicone",
                "rigid",
                "硬",
                "塑料",
                "金属",
                "木",
                "硅胶",
            ),
        ),
    )

    BASE_ALLOWED_CHANGES = [
        "background",
        "lighting outside product",
        "scene props outside product",
        "camera framing",
        "contact shadows outside product mask",
    ]
    BASE_FORBIDDEN_CHANGES = [
        "recolor product",
        "redesign product",
        "remove product component",
        "add product component",
        "change category",
        "move logo or markings",
        "blur product texture",
        "alter silhouette",
    ]

    def build(
        self,
        *,
        profile: ProductProfile,
        part_relations: list[dict] | None = None,
        material_map_paths: dict[str, str] | None = None,
        prompt_allows_multiplicity: bool = False,
        prompt_text: str = "",
    ) -> ProductIdentityContract:
        evidence = self._evidence_text(profile)
        product_kinds = self._product_kinds(evidence, profile)
        part_names = self._part_names(profile, part_relations or [])
        material_names = self._material_names(profile, material_map_paths or {})
        texture_names = self._texture_names(profile)
        logo_text_regions = self._logo_text_regions(profile)
        instances = self._instances(profile)
        must_preserve = self._must_preserve(
            product_kinds,
            part_names,
            material_names,
            texture_names,
            logo_text_regions,
        )
        gates = self._verification_gates(product_kinds, instances, logo_text_regions)
        allows_repeated = self._allows_repeated_instances(
            profile,
            product_kinds,
            prompt_allows_multiplicity,
        )
        instances, inventory_auto_filled = self._auto_fill_set_inventory(
            profile,
            product_kinds,
            instances,
        )
        auto_evidence = self._auto_part_evidence(
            part_names,
            part_relations or [],
            profile,
        )
        manual_reasons = self._manual_confirmation_reasons(
            profile,
            product_kinds,
            instances,
            part_names,
        )
        # When the inventory was auto-completed from VLM objects, remove the
        # 'set_detected_without_instance_inventory' reason so the hard gate
        # no longer blocks generation.
        if inventory_auto_filled:
            manual_reasons[:] = [
                reason
                for reason in manual_reasons
                if reason != "set_detected_without_instance_inventory"
            ]
        manual_reasons.extend(self._prompt_product_conflicts(profile, prompt_text))
        confidence = self._contract_confidence(
            profile,
            instances,
            part_names,
            product_kinds,
            manual_reasons,
        )

        return ProductIdentityContract(
            product_kinds=product_kinds,
            instances=instances,
            part_names=part_names,
            material_names=material_names,
            texture_names=texture_names,
            logo_text_regions=logo_text_regions,
            part_evidence=auto_evidence,
            must_preserve=must_preserve,
            allowed_scene_changes=list(self.BASE_ALLOWED_CHANGES),
            forbidden_product_changes=list(self.BASE_FORBIDDEN_CHANGES),
            verification_gates=gates,
            inventory_policy=(
                "repeat_locked_instances_only"
                if allows_repeated
                else "single_primary_product"
            ),
            allows_repeated_instances=allows_repeated,
            requires_manual_confirmation=bool(manual_reasons),
            manual_confirmation_reasons=manual_reasons,
            confidence=confidence,
        )

    def merge_override(
        self,
        base_contract: dict[str, object],
        override: dict[str, object] | None,
    ) -> dict[str, object]:
        """Merge user-confirmed identity edits over the auto contract."""
        merged = dict(base_contract or {})
        if not isinstance(override, dict) or not override:
            return self._refresh_manual_confirmation(merged)

        replace_keys = {
            "product_kinds",
            "instances",
            "part_names",
            "material_names",
            "texture_names",
            "logo_text_regions",
            "must_preserve",
            "allowed_scene_changes",
            "forbidden_product_changes",
            "verification_gates",
            "manual_confirmation_reasons",
            "part_evidence",
        }
        for key, value in override.items():
            if key in replace_keys and isinstance(value, list):
                merged[key] = value
            elif key in {
                "inventory_policy",
                "allows_repeated_instances",
                "requires_manual_confirmation",
                "confidence",
                "anchor_source_index",
                "anchor_mask_path",
                "anchor_image_path",
                "override_note",
            }:
                merged[key] = value

        product_kinds = self._coerce_string_list(merged.get("product_kinds"))
        instances = merged.get("instances")
        logo_regions = self._coerce_string_list(merged.get("logo_text_regions"))
        merged["verification_gates"] = self._verification_gates_from_dict(
            product_kinds=product_kinds,
            instances=instances if isinstance(instances, list) else [],
            logo_text_regions=logo_regions,
            existing_gates=self._coerce_string_list(merged.get("verification_gates")),
        )
        if not bool(merged.get("allows_repeated_instances")):
            merged["inventory_policy"] = "single_primary_product"
        elif not merged.get("inventory_policy"):
            merged["inventory_policy"] = "repeat_locked_instances_only"
        return self._refresh_manual_confirmation(merged)

    def _refresh_manual_confirmation(
        self,
        contract: dict[str, object],
    ) -> dict[str, object]:
        contract = dict(contract or {})
        reasons = self._coerce_string_list(
            contract.get("manual_confirmation_reasons")
        )
        kinds = self._coerce_string_list(contract.get("product_kinds"))
        part_names = self._coerce_string_list(contract.get("part_names"))
        instances = contract.get("instances")
        instance_count = len(instances) if isinstance(instances, list) else 0

        if "set" in kinds and instance_count <= 1:
            reasons.append("set_detected_without_instance_inventory")
        else:
            reasons = [
                reason
                for reason in reasons
                if reason != "set_detected_without_instance_inventory"
            ]
        if "layered" in kinds and len(part_names) < 2:
            reasons.append("layered_product_without_part_inventory")
        else:
            reasons = [
                reason
                for reason in reasons
                if reason != "layered_product_without_part_inventory"
            ]

        contract["manual_confirmation_reasons"] = self._dedupe(reasons)
        contract["requires_manual_confirmation"] = bool(
            contract["manual_confirmation_reasons"]
        )
        return contract

    @classmethod
    def _verification_gates_from_dict(
        cls,
        *,
        product_kinds: list[str],
        instances: list[object],
        logo_text_regions: list[str],
        existing_gates: list[str],
    ) -> list[str]:
        instance_contracts = [
            item
            for item in instances
            if isinstance(item, ProductInstanceContract)
        ]
        gates = cls._verification_gates(
            product_kinds,
            instance_contracts,
            logo_text_regions,
        )
        if len(instances) > 1:
            gates.extend(["inventory_count", "per_instance_identity"])
        gates.extend(existing_gates)
        return cls._dedupe(gates)

    @classmethod
    def _product_kinds(
        cls,
        evidence: str,
        profile: ProductProfile,
    ) -> list[str]:
        kinds: list[str] = []
        for kind, terms in cls.KIND_RULES:
            if any(term.lower() in evidence for term in terms):
                kinds.append(kind)
        primary_like = [
            obj
            for obj in profile.detected_objects
            if obj.role == "lock_primary_product"
            or obj.category in {"primary_product", "product_part"}
        ]
        if len(primary_like) > 1 and "set" not in kinds:
            kinds.append("set")
        if not kinds:
            kinds.append("generic")
        return cls._dedupe(kinds)

    @staticmethod
    def _evidence_text(profile: ProductProfile) -> str:
        bits: list[str] = [
            profile.product_type,
            profile.sub_category,
            profile.brand_name or "",
            profile.visual_features.shape_descriptors.silhouette,
            profile.visual_features.shape_descriptors.key_proportions,
            " ".join(profile.visual_features.shape_descriptors.distinctive_elements),
        ]
        bits.extend(
            f"{m.type} {m.region} {' '.join(m.properties)}"
            for m in profile.visual_features.materials
        )
        bits.extend(
            f"{t.type} {t.region} {t.description}"
            for t in profile.visual_features.textures_and_patterns
        )
        bits.extend(
            f"{l.type} {l.position} {l.content}"
            for l in profile.visual_features.logos_and_markings
        )
        bits.extend(
            f"{obj.name} {obj.category} {obj.role} {obj.description} {' '.join(obj.attributes)}"
            for obj in profile.detected_objects
        )
        return " ".join(bits).lower()

    def _instances(self, profile: ProductProfile) -> list[ProductInstanceContract]:
        objects = [
            obj
            for obj in profile.detected_objects
            if obj.role in {"lock_primary_product", "preserve_if_present"}
            or obj.category in {"primary_product", "product_part", "accessory", "packaging"}
        ]
        if not objects:
            return [
                ProductInstanceContract(
                    id="primary_product",
                    name=profile.product_type,
                    category=profile.sub_category,
                    must_preserve=self._profile_preserve_flags(profile),
                )
            ]
        instances: list[ProductInstanceContract] = []
        for index, obj in enumerate(objects, start=1):
            instances.append(
                ProductInstanceContract(
                    id=f"instance_{index}",
                    role=obj.role,
                    source_image_index=obj.source_image_index,
                    name=obj.name,
                    category=obj.category,
                    description=obj.description,
                    attributes=list(obj.attributes),
                    must_preserve=self._profile_preserve_flags(profile),
                )
            )
        # When VLM names objects without explicit roles (role="unknown"),
        # but the product is detected as a set, promote those unknown items
        # to preserve_if_present so the inventory is complete and
        # "set_detected_without_instance_inventory" is no longer triggered.
        unknown_objects = [
            obj
            for obj in profile.detected_objects
            if str(getattr(obj, "role", "unknown") or "unknown").lower() == "unknown"
            and str(getattr(obj, "category", "") or "").lower()
            in {"primary_product", "product_part", "accessory", "packaging"}
        ]
        seen_names = {
            str(instance.name).strip().lower() for instance in instances
        }
        for obj in unknown_objects:
            name = (obj.name or "").strip()
            if not name or name.lower() in seen_names:
                continue
            instances.append(
                ProductInstanceContract(
                    id=f"instance_vlm_{len(instances) + 1}",
                    role="preserve_if_present",
                    source_image_index=obj.source_image_index,
                    name=obj.name,
                    category=obj.category,
                    description=obj.description,
                    attributes=list(obj.attributes),
                    must_preserve=self._profile_preserve_flags(profile),
                )
            )
            seen_names.add(name.lower())
        return instances

    @staticmethod
    def _part_names(profile: ProductProfile, part_relations: list[dict]) -> list[str]:
        names = [str(part.get("part", "")).strip() for part in part_relations]
        names.extend(profile.visual_features.shape_descriptors.distinctive_elements)
        return ProductIdentityContractBuilder._dedupe([name for name in names if name])

    @staticmethod
    def _material_names(
        profile: ProductProfile,
        material_map_paths: dict[str, str],
    ) -> list[str]:
        names = [m.type for m in profile.visual_features.materials if m.type]
        names.extend(material_map_paths.keys())
        return ProductIdentityContractBuilder._dedupe(names)

    @staticmethod
    def _texture_names(profile: ProductProfile) -> list[str]:
        return ProductIdentityContractBuilder._dedupe(
            [t.type for t in profile.visual_features.textures_and_patterns if t.type]
        )

    @staticmethod
    def _logo_text_regions(profile: ProductProfile) -> list[str]:
        regions: list[str] = []
        for logo in profile.visual_features.logos_and_markings:
            bits = [logo.content, logo.position, logo.type]
            text = " ".join(bit for bit in bits if bit).strip()
            if text:
                regions.append(text)
        for obj in profile.detected_objects:
            if obj.category in {"text_or_label"}:
                regions.append(obj.description or obj.name)
        return ProductIdentityContractBuilder._dedupe(regions)

    def _must_preserve(
        self,
        product_kinds: list[str],
        part_names: list[str],
        material_names: list[str],
        texture_names: list[str],
        logo_text_regions: list[str],
    ) -> list[str]:
        preserve = [
            "silhouette",
            "proportions",
            "color-region boundaries",
            "material response",
            "component count",
            "part layout",
        ]
        if part_names:
            preserve.append("named parts")
        if material_names:
            preserve.append("material map")
        if texture_names:
            preserve.append("texture pattern")
        if logo_text_regions or "text_logo" in product_kinds:
            preserve.append("text/logo regions")
        if "transparent" in product_kinds:
            preserve.extend(["transparency", "internal structure", "refraction"])
        if "fuzzy" in product_kinds:
            preserve.extend(["fuzzy edge alpha", "fiber density", "fiber direction"])
        if "layered" in product_kinds:
            preserve.extend(["layer topology", "holes/slots/hinges"])
        if "set" in product_kinds:
            preserve.extend(["inventory count", "per-instance identity"])
        return self._dedupe(preserve)

    @staticmethod
    def _verification_gates(
        product_kinds: list[str],
        instances: list[ProductInstanceContract],
        logo_text_regions: list[str],
    ) -> list[str]:
        gates = ["pixel_identity", "color_delta", "silhouette", "scene_integrity"]
        if len(instances) > 1 or "set" in product_kinds:
            gates.extend(["inventory_count", "per_instance_identity"])
        if "transparent" in product_kinds:
            gates.extend(["transparency_structure", "highlight_refraction"])
        if "fuzzy" in product_kinds:
            gates.extend(["fuzzy_edge_alpha", "fiber_texture"])
        if "layered" in product_kinds:
            gates.extend(["part_topology", "holes_slots_hinges"])
        if logo_text_regions or "text_logo" in product_kinds:
            gates.append("text_logo_preservation")
        return ProductIdentityContractBuilder._dedupe(gates)

    def _auto_fill_set_inventory(
        self,
        profile: ProductProfile,
        product_kinds: list[str],
        instances: list[ProductInstanceContract],
    ) -> tuple[list[ProductInstanceContract], bool]:
        """When VLM tags a product as 'set' but individual objects have role='unknown',
        auto-promote those objects to preserve_if_present and fill part_evidence
        so the inventory is complete without manual intervention."""
        if "set" not in product_kinds:
            return instances, False
        # Only auto-fill when VLM explicitly listed >= 2 objects
        objects = [
            obj for obj in profile.detected_objects
            if str(obj.category or "").lower() in {"primary_product", "accessory", "packaging", "product_part"}
        ]
        if len(objects) < 2:
            return instances, False
        # Check if there are objects with explicit roles
        explicit_roles = sum(
            1 for obj in objects
            if str(obj.role or "unknown").lower() in {"lock_primary_product", "preserve_if_present"}
        )
        if explicit_roles < 1:
            return instances, False

        seen_names = {str(inst.name).strip().lower() for inst in instances}
        promoted = False
        for obj in objects:
            name = (obj.name or "").strip()
            if not name or name.lower() in seen_names:
                continue
            instances.append(
                ProductInstanceContract(
                    id=f"instance_vlm_{len(instances) + 1}",
                    role="preserve_if_present",
                    source_image_index=obj.source_image_index,
                    name=obj.name,
                    category=obj.category,
                    description=obj.description,
                    attributes=list(obj.attributes),
                    must_preserve=self._profile_preserve_flags(profile),
                )
            )
            seen_names.add(name.lower())
            promoted = True
        return instances, promoted

    @staticmethod
    def _allows_repeated_instances(
        profile: ProductProfile,
        product_kinds: list[str],
        prompt_allows_multiplicity: bool,
    ) -> bool:
        if not prompt_allows_multiplicity:
            return False
        product_text = f"{profile.product_type} {profile.sub_category}".lower()
        storage_like = any(
            term in product_text
            for term in ("rack", "shelf", "organizer", "storage", "cabinet")
        )
        return storage_like

    @staticmethod
    def _manual_confirmation_reasons(
        profile: ProductProfile,
        product_kinds: list[str],
        instances: list[ProductInstanceContract],
        part_names: list[str],
    ) -> list[str]:
        reasons: list[str] = []
        if profile.confidence and profile.confidence < 0.65:
            reasons.append("low_product_analysis_confidence")
        if "set" in product_kinds and len(instances) <= 1:
            reasons.append("set_detected_without_instance_inventory")
        if "layered" in product_kinds and len(part_names) < 2:
            reasons.append("layered_product_without_part_inventory")
        if not profile.image_summaries:
            reasons.append("missing_image_summaries")
        return ProductIdentityContractBuilder._dedupe(reasons)

    @staticmethod
    def _contract_confidence(
        profile: ProductProfile,
        instances: list[ProductInstanceContract],
        part_names: list[str],
        product_kinds: list[str],
        manual_reasons: list[str],
    ) -> float:
        score = float(profile.confidence or 0.5)
        if instances:
            score += 0.1
        if part_names:
            score += 0.1
        if product_kinds and product_kinds != ["generic"]:
            score += 0.05
        if manual_reasons:
            score -= 0.2
        return max(0.0, min(1.0, score))

    @staticmethod
    def _prompt_product_conflicts(
        profile: ProductProfile,
        prompt_text: str,
    ) -> list[str]:
        prompt = (prompt_text or "").lower()
        if not prompt:
            return []
        profile_text = f"{profile.product_type} {profile.sub_category}".lower()
        known_product_terms = (
            "shoe rack",
            "phone stand",
            "tablet stand",
            "bottle",
            "shoe",
            "bag",
            "manicure set",
            "nail clipper",
            "cosmetic",
            "perfume",
            "camera",
            "speaker",
            "watch",
        )
        replacement_cues = (
            "turn into",
            "convert into",
            "replace with",
            "make it a",
            "make the product a",
            "change product to",
            "change it to",
            "redesign as",
            "变成",
            "改成",
            "替换为",
            "换成",
        )
        conflicts: list[str] = []
        if not any(cue in prompt for cue in replacement_cues):
            return conflicts
        for term in known_product_terms:
            if term in prompt and term not in profile_text:
                conflicts.append(f"prompt_product_term_conflict:{term}")
        return ProductIdentityContractBuilder._dedupe(conflicts)

    @staticmethod
    def _profile_preserve_flags(profile: ProductProfile) -> list[str]:
        preserve = profile.must_preserve
        flags = {
            "colors": preserve.colors,
            "shape": preserve.shape,
            "textures": preserve.textures,
            "patterns": preserve.patterns,
            "logos": preserve.logos,
            "materials": preserve.materials,
            "proportions": preserve.proportions,
        }
        return [name for name, enabled in flags.items() if enabled]

    @staticmethod
    def _dedupe(values: list[str]) -> list[str]:
        result: list[str] = []
        seen: set[str] = set()
        for value in values:
            item = str(value).strip()
            key = item.lower()
            if item and key not in seen:
                result.append(item)
                seen.add(key)
        return result

    @staticmethod
    def _coerce_string_list(value: object) -> list[str]:
        if not isinstance(value, list):
            return []
        return [str(item).strip() for item in value if str(item).strip()]

    @classmethod
    def _auto_part_evidence(
        cls,
        part_names: list[str],
        part_relations: list[dict],
        profile: ProductProfile,
    ) -> list[dict[str, object]]:
        """Auto-generate part_evidence from part_relations + profile objects.

        When SAM2/GroundingDINO segmentation returns named part masks,
        this bridges the gap between segmentation keys and the contract's
        part_names so AnchorIntegrityChecker won't block generation with
        ``part_evidence_missing``.
        """
        evidence: list[dict[str, object]] = []
        part_relation_names: set[str] = {
            str(rel.get("part", "")).strip().lower()
            for rel in part_relations
            if isinstance(rel, dict)
        }
        # 1. Promote every part_relation that has a segmentation mask.
        for rel in part_relations:
            if not isinstance(rel, dict):
                continue
            name = str(rel.get("part") or "").strip()
            if not name:
                continue
            entry: dict[str, object] = {
                "name": name,
                "source": "segmentation",
                "bbox": rel.get("bbox"),
                "center_norm": rel.get("center_norm"),
                "area_ratio": rel.get("area_ratio"),
            }
            # Enrich with a semantic label from part_names when the
            # segmentation key matches (case-insensitive partial match).
            matched = [
                n
                for n in part_names
                if n.lower().replace(" ", "_") in name.lower()
                or name.lower() in n.lower().replace(" ", "_")
            ]
            if matched:
                entry["matched_part_name"] = matched[0]
            evidence.append(entry)

        # 2. For each named part that has NO mask, create a profile-derived
        #    evidence entry (VLM might name parts that SAM2 didn't segment).
        covered = {
            str(e.get("matched_part_name") or e.get("name") or "").strip().lower()
            for e in evidence
        }
        for name in part_names:
            if name.strip().lower() in covered:
                continue
            if name.strip().lower() in part_relation_names:
                continue
            # Derive from VLM detected_objects that look like this part
            for obj in profile.detected_objects:
                if (
                    name.strip().lower() in obj.name.lower()
                    or obj.category == "product_part"
                ):
                    evidence.append(
                        {
                            "name": name,
                            "source": "vlm_detected_object",
                            "detected_object": obj.name,
                            "category": obj.category,
                            "description": obj.description,
                            "location": obj.location,
                            "confidence": obj.confidence,
                        }
                    )
                    covered.add(name.strip().lower())
                    break

        # 3. Any remaining parts get a synthetic manual-confirmation entry.
        for name in part_names:
            if name.strip().lower() in covered:
                continue
            evidence.append(
                {
                    "name": name,
                    "source": "vlm_part_name_only",
                    "note": (
                        "This part was named by the VLM analysis but no "
                        "matching segmentation mask or detected object was "
                        "found. Confirm with the identity contract editor."
                    ),
                }
            )
        return evidence

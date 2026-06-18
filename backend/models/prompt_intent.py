"""Structured user prompt intent model."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PromptIntent:
    """Parsed visual requirements from a free-form user prompt."""

    raw_prompt: str = ""
    subjects: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    setting: str = ""
    composition: str = ""
    style: str = ""
    forbidden: list[str] = field(default_factory=list)
    product_interaction: bool = False
    needs_people: bool = False

    @property
    def has_requirements(self) -> bool:
        return bool(
            self.subjects
            or self.actions
            or self.setting
            or self.composition
            or self.style
            or self.forbidden
            or self.product_interaction
            or self.needs_people
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "raw_prompt": self.raw_prompt,
            "subjects": list(self.subjects),
            "actions": list(self.actions),
            "setting": self.setting,
            "composition": self.composition,
            "style": self.style,
            "forbidden": list(self.forbidden),
            "product_interaction": self.product_interaction,
            "needs_people": self.needs_people,
        }

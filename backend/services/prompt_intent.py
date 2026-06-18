"""Rule-based parser for free-form image prompt intent."""

from __future__ import annotations

import re

from backend.models.prompt_intent import PromptIntent


class PromptIntentParser:
    """Parse common English and Chinese scene prompts into visual requirements."""

    SUBJECT_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("Mom", ("mom", "mother", "妈妈", "母亲", "宝妈")),
        ("Dad", ("dad", "father", "爸爸", "父亲")),
        ("Baby", ("baby", "infant", "toddler", "宝宝", "婴儿", "幼儿")),
        ("Child", ("child", "kid", "children", "儿童", "孩子", "小孩")),
        ("Hands", ("hand", "hands", "手", "手部", "双手")),
        ("Person", ("person", "people", "model", "human", "人物", "真人", "模特")),
        ("Office worker", ("office worker", "worker", "白领", "办公人员", "上班族")),
        ("Athlete", ("athlete", "runner", "fitness model", "运动员", "健身", "跑者")),
        ("Cyclist", ("cyclist", "cycling", "biker", "骑行者", "骑手")),
        ("Chef", ("chef", "cook", "barista", "厨师", "烘焙师", "咖啡师")),
        ("Family", ("family", "parents", "家庭", "一家人", "亲子")),
        ("Pet owner", ("pet owner", "owner", "主人", "铲屎官")),
        ("Pet", ("pet", "dog", "cat", "宠物", "狗", "猫")),
    )

    ACTION_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("Feeding action", ("feed", "feeding", "喂水", "喂", "喂宝宝")),
        ("Holding product", ("hold", "holding", "carry", "拿", "握", "手持", "拿着")),
        ("Using product", ("use", "using", "operate", "使用", "在用", "使用产品")),
        ("Pouring", ("pour", "pouring", "倒", "倒入", "倾倒")),
        ("Drinking", ("drink", "drinking", "sip", "喝", "喝水", "饮用")),
        ("Unboxing", ("unbox", "unboxing", "opening package", "开箱", "拆箱", "打开包装")),
        ("Cooking", ("cook", "cooking", "blend", "blending", "烹饪", "制作", "搅拌")),
        ("Working", ("work", "working", "typing", "办公", "工作", "打字")),
        ("Cycling", ("cycle", "cycling", "bike", "骑行", "骑车")),
        ("Hiking", ("hike", "hiking", "camping", "户外徒步", "徒步", "露营")),
        ("Gifting", ("gift", "gifting", "present", "送礼", "礼物", "赠送")),
        ("Playing", ("playing", "play", "玩耍", "互动")),
    )

    SETTING_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("home lifestyle", ("home", "living room", "家居", "居家", "客厅", "温馨家")),
        ("kitchen", ("kitchen", "counter", "厨房", "料理台", "台面")),
        ("office", ("office", "desk", "workplace", "办公室", "办公桌", "工位")),
        ("outdoor", ("outdoor", "outside", "park", "户外", "公园", "露营")),
        ("studio", ("studio", "影棚", "摄影棚", "棚拍")),
        ("bathroom", ("bathroom", "洗手间", "浴室")),
        ("gym", ("gym", "fitness", "健身房", "运动场")),
        ("car", ("car", "vehicle", "汽车", "车内")),
        ("cafe", ("cafe", "coffee shop", "咖啡馆", "咖啡厅")),
        ("nursery", ("nursery", "baby room", "婴儿房", "儿童房")),
        ("holiday", ("christmas", "holiday", "xmas", "圣诞", "节日")),
    )

    STYLE_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("premium", ("premium", "luxury", "高端", "高级", "质感")),
        ("warm", ("warm", "cozy", "温馨", "暖色", "柔和")),
        ("natural light", ("natural light", "window light", "自然光", "窗光")),
        ("minimal", ("minimal", "clean", "简约", "极简", "干净")),
        ("festive", ("festive", "christmas", "节日", "圣诞")),
        ("lifestyle", ("lifestyle", "生活方式", "场景化")),
        ("photorealistic", ("photorealistic", "realistic", "真实", "写实")),
        ("commercial", ("commercial", "e-commerce", "广告", "商业", "电商")),
    )

    COMPOSITION_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("close-up", ("close-up", "close up", "macro", "特写", "近景")),
        ("wide scene", ("wide", "full scene", "全景", "大场景")),
        ("flat lay", ("flat lay", "top view", "俯拍", "平铺")),
        ("product centered", ("centered", "center", "居中", "正中")),
        ("detail page", ("detail page", "详情页", "主图")),
    )

    INTERACTION_TERMS: tuple[str, ...] = (
        "with the product",
        "using the product",
        "hold",
        "holding",
        "use",
        "using",
        "feed",
        "feeding",
        "pour",
        "drink",
        "产品",
        "使用",
        "手持",
        "拿",
        "握",
        "喂",
        "喝",
        "倒",
    )

    PEOPLE_TERMS: tuple[str, ...] = (
        "mom",
        "mother",
        "dad",
        "father",
        "baby",
        "child",
        "kid",
        "person",
        "people",
        "model",
        "worker",
        "athlete",
        "chef",
        "family",
        "妈妈",
        "爸爸",
        "宝宝",
        "孩子",
        "人物",
        "真人",
        "模特",
        "白领",
        "运动员",
        "厨师",
        "家庭",
    )

    FORBIDDEN_PATTERNS: tuple[re.Pattern[str], ...] = (
        re.compile(r"\b(?:no|without|avoid)\s+([^,.;，。；]+)", re.IGNORECASE),
        re.compile(r"(?:不要|避免|无|没有)([^,.;，。；]+)"),
    )

    @classmethod
    def parse(cls, style_prompt: str | None) -> PromptIntent:
        raw_prompt = cls._sanitize_style_prompt(style_prompt)
        if not raw_prompt:
            return PromptIntent()

        text = raw_prompt.lower()
        forbidden = cls._extract_forbidden(raw_prompt)
        forbidden_text = " ".join(forbidden).lower()
        subjects = cls._match_rules(text, cls.SUBJECT_RULES, forbidden_text)
        actions = cls._match_rules(text, cls.ACTION_RULES, forbidden_text)
        settings = cls._match_rules(text, cls.SETTING_RULES)
        styles = cls._match_rules(text, cls.STYLE_RULES)
        compositions = cls._match_rules(text, cls.COMPOSITION_RULES)

        people_mentioned = cls._contains_any(text, cls.PEOPLE_TERMS)
        people_forbidden = cls._contains_any(forbidden_text, cls.PEOPLE_TERMS)
        needs_people = (people_mentioned and not people_forbidden) or any(
            subject not in {"Pet"} for subject in subjects
        )
        product_interaction = cls._contains_any(text, cls.INTERACTION_TERMS) or bool(
            set(actions)
            & {
                "Feeding action",
                "Holding product",
                "Using product",
                "Pouring",
                "Drinking",
            }
        )

        return PromptIntent(
            raw_prompt=raw_prompt,
            subjects=subjects,
            actions=actions,
            setting=", ".join(settings),
            composition=", ".join(compositions),
            style=", ".join(styles),
            forbidden=forbidden,
            product_interaction=product_interaction,
            needs_people=needs_people,
        )

    @classmethod
    def _match_rules(
        cls,
        text: str,
        rules: tuple[tuple[str, tuple[str, ...]], ...],
        forbidden_text: str = "",
    ) -> list[str]:
        matches: list[str] = []
        for label, terms in rules:
            if cls._contains_any(text, terms) and not cls._contains_any(
                forbidden_text,
                terms,
            ):
                matches.append(label)
        return matches

    @staticmethod
    def _contains_any(text: str, terms: tuple[str, ...]) -> bool:
        return any(term.lower() in text for term in terms)

    @staticmethod
    def _sanitize_style_prompt(style_prompt: str | None, max_len: int = 300) -> str:
        if not style_prompt:
            return ""
        cleaned = " ".join(str(style_prompt).split())
        return cleaned[:max_len]

    @classmethod
    def _extract_forbidden(cls, raw_prompt: str) -> list[str]:
        forbidden: list[str] = []
        for pattern in cls.FORBIDDEN_PATTERNS:
            for match in pattern.finditer(raw_prompt):
                item = match.group(1).strip(" ,.;，。；")
                if item and item not in forbidden:
                    forbidden.append(item)
        return forbidden

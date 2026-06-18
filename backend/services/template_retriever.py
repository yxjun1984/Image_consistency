"""Scene template and e-commerce platform specification matching.

Layer 4: Matches product profiles to scene templates and platform specs.
"""

from __future__ import annotations

from backend.models.generation import PlatformSpec, SceneTemplate
from backend.models.product import ProductProfile

# ---- Scene Template Catalog ----

SCENE_TEMPLATES: list[SceneTemplate] = [
    SceneTemplate(
        scene_id="urban_night_run",
        name="城市夜跑",
        tags=["运动", "户外", "夜跑", "城市"],
        suitable_lighting="暖色路灯 + 冷色环境光混合，产品补光",
        suitable_composition="低角度，产品在运动姿态中突出",
        background_description="夜间城市街道，霓虹灯光，模糊动态背景",
        mood_keywords="dynamic, energetic, urban, night, neon",
    ),
    SceneTemplate(
        scene_id="outdoor_adventure",
        name="户外探险",
        tags=["户外", "自然", "运动", "探险"],
        suitable_lighting="自然日光，侧光突出纹理，HDR",
        suitable_composition="广角，产品与环境互动",
        background_description="山脉/森林/岩石地形，自然光",
        mood_keywords="adventurous, rugged, natural, sunlight",
    ),
    SceneTemplate(
        scene_id="casual_daily",
        name="日常通勤",
        tags=["日常", "城市", "通勤", "生活"],
        suitable_lighting="柔和自然光，街拍风格",
        suitable_composition="平视，产品在手持/穿戴状态",
        background_description="城市街道/咖啡店/地铁站背景",
        mood_keywords="casual, daily, relaxed, urban lifestyle",
    ),
    SceneTemplate(
        scene_id="studio_clean",
        name="专业影棚",
        tags=["影棚", "商业", "产品展示"],
        suitable_lighting="三点布光，柔光箱，轮廓光",
        suitable_composition="产品居中，轻微仰角，景深浅",
        background_description="纯色渐变背景（白/灰/品牌色）",
        mood_keywords="professional, clean, commercial, premium",
    ),
    SceneTemplate(
        scene_id="lifestyle_home",
        name="居家生活",
        tags=["居家", "生活", "温馨", "日常"],
        suitable_lighting="窗户自然光 + 暖色室内补光",
        suitable_composition="产品在生活场景中自然出现",
        background_description="客厅/卧室/厨房/书房温馨环境",
        mood_keywords="cozy, warm, home, lifestyle, natural",
    ),
    SceneTemplate(
        scene_id="gym_fitness",
        name="健身房",
        tags=["健身", "运动", "室内", "力量"],
        suitable_lighting="冷色顶部光 + 运动补光，高对比",
        suitable_composition="动态角度，产品在使用中",
        background_description="健身房器械区/瑜伽室，镜面反射",
        mood_keywords="energetic, powerful, sporty, fit",
    ),
    SceneTemplate(
        scene_id="outdoor_nature",
        name="自然风光",
        tags=["自然", "户外", "风景", "旅行"],
        suitable_lighting="黄金时刻自然光，温暖柔和",
        suitable_composition="产品融入自然景观",
        background_description="海滩/森林/草地/湖边自然景色",
        mood_keywords="peaceful, natural, scenic, travel",
    ),
]

# ---- Platform Specification Catalog ----

PLATFORM_SPECS: list[PlatformSpec] = [
    PlatformSpec(
        platform_id="taobao_800",
        name="淘宝主图",
        resolution="800×800",
        aspect_ratio="1:1",
        product_size_percent=85,
        description="淘宝/天猫商品主图，白底或浅色底，产品清晰居中",
    ),
    PlatformSpec(
        platform_id="jd_white",
        name="京东白底",
        resolution="800×800",
        aspect_ratio="1:1",
        product_size_percent=90,
        background_color="#FFFFFF",
        description="京东标准白底主图，纯白背景，产品最大展示",
    ),
    PlatformSpec(
        platform_id="xiaohongshu_3_4",
        name="小红书笔记图",
        resolution="1080×1440",
        aspect_ratio="3:4",
        product_size_percent=60,
        description="小红书竖版笔记封面，场景感强，有生活气息",
    ),
    PlatformSpec(
        platform_id="wechat_moment",
        name="朋友圈社交图",
        resolution="1080×1080",
        aspect_ratio="1:1",
        product_size_percent=50,
        description="微信朋友圈分享图，产品 + 生活场景，有品牌调性",
    ),
    PlatformSpec(
        platform_id="pdd_800",
        name="拼多多主图",
        resolution="800×800",
        aspect_ratio="1:1",
        product_size_percent=85,
        description="拼多多商品主图，白底，产品突出，可加卖点文字",
    ),
    PlatformSpec(
        platform_id="detail_1200",
        name="详情页宽图",
        resolution="1200×1200",
        aspect_ratio="1:1",
        product_size_percent=70,
        description="商品详情页展示图，多角度展示产品细节",
    ),
]


class TemplateRetriever:
    """Match product profiles to scene templates and platform specs."""

    def match_scenes(
        self, profile: ProductProfile, top_k: int = 3
    ) -> list[SceneTemplate]:
        """Match product use scenarios to scene templates.

        Args:
            profile: Analyzed product profile.
            top_k: Maximum number of templates to return.

        Returns:
            Ranked list of SceneTemplate matches.
        """
        product_tags = set()
        for scenario in profile.use_scenarios:
            product_tags.update(t.lower() for t in scenario.tags)
        product_tags.add(profile.product_type.lower())

        scored: list[tuple[SceneTemplate, int]] = []
        for template in SCENE_TEMPLATES:
            template_tags = {t.lower() for t in template.tags}
            overlap = len(product_tags & template_tags)
            if overlap > 0:
                scored.append((template, overlap))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [t for t, _ in scored[:top_k]]

    def get_template(self, scene_id: str) -> SceneTemplate | None:
        """Get template by ID."""
        for t in SCENE_TEMPLATES:
            if t.scene_id == scene_id:
                return t
        return None

    def match_platform(self, platform_id: str) -> PlatformSpec | None:
        """Get platform spec by ID."""
        for p in PLATFORM_SPECS:
            if p.platform_id == platform_id:
                return p
        return None

    def list_all_templates(self) -> list[SceneTemplate]:
        """Return all available scene templates."""
        return list(SCENE_TEMPLATES)

    def list_all_platforms(self) -> list[PlatformSpec]:
        """Return all available platform specs."""
        return list(PLATFORM_SPECS)


# Global singleton
template_retriever = TemplateRetriever()

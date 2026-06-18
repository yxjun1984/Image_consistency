# 电商产品图片编辑生成工具 — 完整架构设计

> 基于 NotebookLM 七层架构思想，将 "Source Grounding" 映射为 "Product Grounding"

---

## 设计哲学

- **NotebookLM 原则**：每句话都能回溯到原文，回答只能来自 sources
- **ProductGen 原则**：每个像素的改动都能回溯到原图，产品区域零失真

---

## 一、整体七层架构

```
用户上传最多5张产品图片
       ↓
┌──────────────────────────────────────────────────────────┐
│ ① Product Understanding（产品理解层）                     │  ← 对应 NBLM 文档理解
│    VLM 分析：产品类型 / 颜色 / 材质 / 纹理 / 卖点 / 场景     │
├──────────────────────────────────────────────────────────┤
│ ② Feature Decomposition（特征分解层）                     │  ← 对应 NBLM 多粒度切分
│    SAM2 分割 → 产品/部件/材质掩码 → DINOv2 身份向量         │
├──────────────────────────────────────────────────────────┤
│ ③ Multi-Modal Indexing（多模态索引层）                    │  ← 对应 NBLM 混合索引
│    语义标签 / 视觉特征 / 结构图 (Canny/Depth) / 材质图      │
├──────────────────────────────────────────────────────────┤
│ ④ Parameter Retrieval（参数检索层）                       │  ← 对应 NBLM 检索排序
│    场景模板匹配 / 电商规格匹配 / 风格预设匹配               │
├──────────────────────────────────────────────────────────┤
│ ⑤ Prompt Engineering（提示词工程层）                      │  ← 对应 NBLM 上下文工程
│    四层结构化 Prompt：锚定 → 描述 → 场景 → 技术约束        │
├──────────────────────────────────────────────────────────┤
│ ⑥ Grounded Generation（锚定生成层）                       │  ← 对应 NBLM 基于资料生成
│    IP-Adapter + Reference ControlNet + Masked Diffusion    │
├──────────────────────────────────────────────────────────┤
│ ⑦ Verification（验证追溯层）                              │  ← 对应 NBLM 引用追溯
│    SSIM/ΔE/LPIPS/DINOv2 自动校验 + 差异热力图 + 追溯报告   │
└──────────────────────────────────────────────────────────┘
```

---

## 二、各层详细设计

### ① Product Understanding — 产品理解层

**输入**：1-5 张不同角度产品图（正面/45°/细节/背面/场景）

**VLM 分析 Prompt**：

```
Analyze the uploaded product image(s) with EXTREME precision.
Your output will directly control image generation parameters.

## REQUIRED OUTPUT (Strict JSON):

### product_profile
- product_type: primary category
- sub_category: detailed sub-category
- brand_name: if visible
- confidence: 0-1

### visual_features
- dominant_colors: [{color_name, hex, region}]
- materials: [{type, region, properties}]
- textures_and_patterns: [{type, region, description}]
- shape_descriptors: {silhouette, key_proportions, distinctive_elements}
- logos_and_markings: [{type, position, size, content}]

### selling_points (from visual evidence only)
[{point, evidence, source_image_index}]

### use_scenarios (inferred from product type)
[{scene, tags[], suitable_lighting, suitable_composition}]

### must_preserve
{colors: true, shape: true, textures: true, patterns: true,
 logos: true, materials: true, proportions: true}
```

---

### ② Feature Decomposition — 特征分解层

```
原始产品图像 (2K-4K)
       ↓
SAM2 / Grounding DINO
├→ 前景掩码 (产品整体)
├→ 部件掩码 (各部件分别 mask)
└→ 材质掩码 (编织区/橡胶区/金属区/Logo区)
       ↓
DINOv2 / CLIP ViT-L
└→ Product Identity Embedding (不可变向量)
   公式: PID = Emb_shape + Emb_color + Emb_texture + Emb_logo
```

**Product Identity Embedding 作用**：作为生成时的硬约束条件，在 latent space 中强制对齐。

---

### ③ Multi-Modal Indexing — 多模态索引层

| 索引类型 | 内容 | 用途 |
|----------|------|------|
| 语义标签索引 | 产品类型、卖点、场景、颜色名 | 场景/文案匹配 |
| 视觉特征向量 | CLIP/DINOv2 embedding | 相似产品检索 |
| 结构索引 | Canny edge / Depth / Normal | ControlNet 约束 |
| 材质索引 | 纹理掩码 + 材质描述 | 纹理保持 |
| 部件关系索引 | 部件位置/比例关系 | 姿态变化约束 |

---

### ④ Parameter Retrieval — 参数检索层

```
VLM 分析结果 → 检索匹配
  ├→ 场景模板库    → "城市夜跑" → 匹配背景/参考图/光照参数
  ├→ 电商规格库    → "运动鞋/京东主图" → 800×800, 白底, product>85%
  ├→ 风格预设库    → "品牌调性" → 视觉规范参数
  └→ 文案模板库    → 卖点列表 → 自动生成商品描述
```

---

### ⑤ Prompt Engineering — 提示词工程层（核心）

采用**四层结构化提示词**，从硬到软逐层叠加：

```
┌─────────────────────────────────────────────┐
│ Layer 1: IDENTITY ANCHOR（身份锚定）         │
│   绝对不变区域，硬约束，负向提示词              │
├─────────────────────────────────────────────┤
│ Layer 2: PRODUCT DESCRIPTION（产品描述）     │
│   从VLM自动填充的产品外观精确描述              │
├─────────────────────────────────────────────┤
│ Layer 3: SCENE CONTEXT（场景上下文）         │
│   场景、背景、光照、氛围、构图                 │
├─────────────────────────────────────────────┤
│ Layer 4: TECHNICAL CONSTRAINTS（技术约束）   │
│   分辨率、电商规范、质量参数                   │
└─────────────────────────────────────────────┘
```

#### 提示词模板 A：产品场景图生成

```markdown
# SYSTEM
You are a product image generation system. Your PRIMARY DIRECTIVE is
PRESERVATION, not creation. The product in the output MUST be
pixel-level identical to the reference product.

You may ONLY modify: background, lighting environment, scene composition.
The product is sacred and immutable.

# LAYER 1: IDENTITY ANCHOR
[REFERENCE_IMAGE: all_uploaded_product_images]
This is the ONLY product to appear.

## Product Region — ABSOLUTELY IMMUTABLE:
- Shape/silhouette → EXACT match to reference
  [Enforced by: Canny Edge ControlNet, weight=1.0]
- Colors (all regions) → EXACT match to reference
  [Enforced by: IP-Adapter, weight=1.0, ColorPreserve=ON]
- Textures and patterns → EXACT match to reference
  [Enforced by: IP-Adapter Texture Module + Tile ControlNet]
- Logos and markings → EXACT match to reference
  [Enforced by: Reference-Only ControlNet]
- Material appearance → EXACT match to reference
  [Enforced by: Material Reference Map]
- Proportions → EXACT match to reference
  [Enforced by: Depth ControlNet + Pose ControlNet]

VIOLATION OF ANY OF THESE = GENERATION FAILED.

# LAYER 2: PRODUCT DESCRIPTION
(automatically populated from VLM analysis)
A {product_type} with:
- Colors: {dominant_colors_list}
- Materials: {materials_list}
- Textures: {textures_list}
- Key features: {distinctive_elements_list}
- Logos: {logos_list}

# LAYER 3: SCENE CONTEXT
Place the UNCHANGED product into this environment:
- Scene: {selected_use_scenario}
- Background: {background_description}
- Mood: {mood_keywords}
- Lighting: {lighting_spec} (product lit consistently with scene)
- Composition: {composition_rule}, product {product_position}
- Camera: {camera_angle}, {focal_length} equivalent

# LAYER 4: TECHNICAL CONSTRAINTS
- Output resolution: {target_resolution}
- Aspect ratio: {target_ratio}
- Product occupies {product_size_percent}% of frame
- Style: photorealistic e-commerce product photography
- Quality: commercial grade, sharp focus on product
- Format: RGB, sRGB color space

# NEGATIVE PROMPT (STRICT)
deformed product, distorted product, warped shape, stretched product,
squashed product, color changed, different color, color shifted,
color bleeding, texture changed, texture blurred, pattern altered,
logo changed, logo missing, different product, wrong product,
ugly, low quality, blurry product, watermark, text overlay,
multiple different products, product merging with background,
product ghosting, product semi-transparent, motion blur on product,
cropped product, out of frame product
```

#### 提示词模板 B：白底主图生成

```markdown
# SCENE TYPE: E-commerce White Background Main Image

## OVERRIDE Layer 3 - Scene Context:
- Background: pure white (#FFFFFF), seamless, infinite white sweep
- Lighting: soft diffused studio lighting from 3-point setup
  - Key light: 45° left, softbox, 5600K
  - Fill light: right, -1.5 stops, 5600K
  - Rim/hair light: top-back, +0.5 stops, 5600K
- Shadow: soft natural contact shadow on floor only, no harsh drop shadow
- Composition: product centered, slightly elevated, shot at product eye-level
- No props, no additional elements, no text, no graphics

## OVERRIDE Layer 4 - Technical:
- Resolution: 2000×2000 (1:1)
- Product area: 85-90% of frame
- Pure white background RGB(255,255,255) confirmed at edges

## SPECIAL NEGATIVE for White Background:
colored background, gray background, gradient background,
reflective floor, mirror surface, harsh shadows, busy background
```

#### 提示词模板 C：场景合成（人物 + 产品，产品不变）

```markdown
# SCENE TYPE: Lifestyle with Human Model

## CRITICAL CONSTRAINT:
The product is a CUTOUT placed into the scene. The model interacts with
the product, but the product itself is sourced DIRECTLY from the
reference image with ZERO modification.

## MASKED GENERATION PROTOCOL:
1. Product region: PIXEL-FOR-PIXEL from reference image
2. Overlap region (model hand touching product): blended with
   product having priority (product pixels override model pixels)
3. Background and model: freely generated

## LAYER 3 Override - Scene:
- Model: {model_description}, {pose}, {expression}
- Interaction: {model_hand_position} holding/touching/using the product
  naturally, product is visually dominant
- Environment: {lifestyle_environment}
- Lighting: {lighting} matching product's original light direction

## SPECIAL NEGATIVE for Human+Product:
model's hand covering product logo, model's hand deforming product,
product looking smaller/larger in model's hand, product floating,
disconnected product, product scale wrong relative to human
```

---

### ⑥ Grounded Generation — 锚定生成层

#### 技术选型矩阵

| 技术方案 | 约束维度 | 强度 | 适用场景 |
|----------|----------|------|----------|
| **Reference-Only ControlNet** | 产品整体外观保持 | ★★★★★ | 主生成管线 |
| **IP-Adapter (Face/ID)** | 产品"身份"锁定 | ★★★★★ | 辅助约束 |
| **Canny Edge ControlNet** | 轮廓不变形 | ★★★★ | 结构约束 |
| **SoftEdge ControlNet** | 边界自然过渡 | ★★★ | 边缘融合 |
| **Depth ControlNet** | 3D 空间深度关系 | ★★★ | 场景合成 |
| **Tile ControlNet** | 纹理/纹路保持 | ★★★★ | 细密纹理产品 |
| **Inpaint Mask + Original** | 产品区域绝对不变 | ★★★★★ | 背景替换 |
| **Latent Blend** | 产品-背景过渡自然 | ★★★★ | 光照融合 |

#### 推荐主生成管线

```
STEP 1: 产品提取
  SAM2 → Product Mask (M_product), Background Mask (M_bg)

STEP 2: Control 信号构建
  Ref_img → IP-Adapter Image Encoder → Identity Tokens
  Ref_img → Canny Edge → ControlNet conditioning
  Ref_img → Reference-Only ControlNet → Product Feature Lock

STEP 3: Masked Diffusion（核心）
  For each denoising step t:
    z_t = Denoise(z_{t-1})
    z_t = M_bg ⊙ z_t + M_product ⊙ z_t^ref
    ↑ 产品区域 latent 每步强制 = 原图对应 latent

STEP 4: Boundary Blending
  在产品边界 5-10px 做 latent blending：
  z_t[boundary] = (1-w)·z_t[boundary] + w·z_t^ref[boundary]
  w: 产品侧=1.0 → 背景侧=0.0（线性渐变）

STEP 5: Decode
  VAE Decode z_0 → 最终图片
```

#### 备选方案 B（轻量快速版）

```
适用场景：纯背景替换，产品光照不变
方案：RMBG-2.0 去背景 + 产品原图直接叠加到新背景
       + SD Inpaint 仅在边界 10px 区域做融合
优势：100% 保证产品不变，速度快
劣势：场景光无法改变产品光照
```

---

### ⑦ Verification — 验证追溯层

#### 自动校验指标

```python
def verify_product_consistency(original, generated, product_mask):
    results = {}

    # 1. 结构相似性 (SSIM)
    results['ssim'] = ssim(original ⊙ product_mask, generated ⊙ product_mask)
    # 阈值: >0.95 通过

    # 2. 色差 (CIEDE2000)
    results['delta_e'] = ciede2000(
        original[product_mask], generated[product_mask]
    )
    # 阈值: 平均值 <2.0 通过（人眼不可感知）

    # 3. 感知相似性 (LPIPS)
    results['lpips'] = lpips_distance(
        original[product_mask], generated[product_mask]
    )
    # 阈值: <0.05 通过

    # 4. 特征一致性 (DINOv2 cosine similarity)
    results['dino_sim'] = cosine_similarity(
        DINOv2(original[product_mask]),
        DINOv2(generated[product_mask])
    )
    # 阈值: >0.92 通过

    # 5. 差异热力图
    diff_map = pixelwise_lab_diff(original, generated)
    # 产品区域内红色像素（ΔE>3）占比应 <1%

    # 综合判定
    passed = (
        results['ssim'] > 0.95 and
        results['delta_e'] < 2.0 and
        results['lpips'] < 0.05 and
        results['dino_sim'] > 0.92
    )

    return {
        "passed": passed,
        "metrics": results,
        "diff_heatmap": diff_map,
        "unaltered_percentage": 100 * (
            diff_map[product_mask] < 1.0
        ).sum() / product_mask.sum()
    }
```

#### 追溯报告模板

```json
{
  "generation_trace": {
    "generation_id": "gen_20260610_001",
    "source_images": ["img_001.png", "img_002.png"],
    "product_mask_source": "img_001.png (SAM2 segmentation)",
    "identity_embedding_source": "img_001 + img_002 (DINOv2 ensemble)",
    "control_signals": {
      "canny": "img_001",
      "depth": "img_001 + ZoeDepth estimation",
      "ip_adapter": "img_001"
    },
    "generated_image": "output_scene_01.png",
    "verification": {
      "passed": true,
      "ssim": 0.972,
      "delta_e_mean": 1.34,
      "lpips": 0.028,
      "dino_similarity": 0.951,
      "unaltered_product_pixels": "99.2%"
    }
  }
}
```

---

## 三、完整工作流程

```
STEP 0: 图片上传
  用户上传 1-5 张产品照片
  建议：正面 / 45° / 细节 / 背面 / 场景各一张

        ↓

STEP 1: 产品分析（~3-5秒）
  VLM 分析所有图片
  → 输出 product_profile JSON
  → 自动识别：类型 / 颜色 / 材质 / 纹理 / 图案 / Logo / 卖点 / 场景

        ↓

STEP 2: 用户确认 + 补充（交互）
  展示分析结果，允许用户：
  ├─ 修正产品类型/分类
  ├─ 补充/调整卖点
  ├─ 选择目标场景（城市夜跑 / 健身房 / 日常通勤...）
  ├─ 选择生成类型（白底主图 / 场景图 / 详情图 / 社交图）
  └─ 选择目标平台（淘宝 800×800 / 京东白底 / 小红书 3:4...）

        ↓

STEP 3: 特征分解 & 索引（~2-5秒）
  ├─ SAM2 → 产品精确掩码
  ├─ Canny/Depth/Normal → 结构控制图
  ├─ DINOv2 → Product Identity Embedding
  └─ 材质/颜色分离 → 属性控制图

        ↓

STEP 4: 提示词构建（自动，<1秒）
  四层模板 + VLM输出参数自动注入
  → 用户无需手写任何 prompt

        ↓

STEP 5: 锚定生成（~5-15秒/张）
  IP-Adapter + Reference ControlNet + Masked Diffusion
  ├─ 所有 ControlNet + IP-Adapter 锁定产品
  ├─ 背景自由生成
  ├─ Product mask latent 每步强制对齐
  └─ 边界 blending 融合

        ↓

STEP 6: 一致性验证（~2-3秒）
  SSIM / ΔE / LPIPS / DINOv2 自动校验
  ├─ 通过 → 继续
  └─ 不通过 → 自动重试（最多3次）或标记异常

        ↓

STEP 7: 输出
  输出包：
  ├─ 生成图片（多规格）
  ├─ 一致性验证报告（含差异热力图）
  ├─ 产品结构化数据（JSON，可复用于ERP/商品系统）
  └─ Generation Trace（追溯链）
```

---

## 四、电商多场景 Prompt 速查表

### 场景 1：白底主图（淘宝/京东/天猫）

```
Core: 产品居中，纯白底，无任何干扰
Prompt 重点: 背景=纯白，product=85-90%，柔和自然阴影
ControlNet: Canny 1.0 + IP-Adapter 1.0
Mask: 产品原图直接叠加 + 白底，边界 5px Inpaint 融合
```

### 场景 2：场景图（小红书/得物）

```
Core: 产品置于生活场景，氛围感强
Prompt 重点: 环境与产品调性匹配，自然光照，有景深感
ControlNet: Canny 0.8 + IP-Adapter 1.0 + Depth 0.5
Mask: Background only generation, product pixel-locked
```

### 场景 3：细节特写（详情页）

```
Core: 产品局部放大展示，纹理清晰
Prompt 重点: macro photography, 极致细节, 质感突出
ControlNet: Tile 1.0 + IP-Adapter 1.0
Mask: 不需要——因为是原图裁切+增强，不改变产品
```

### 场景 4：多色变体（SKU 展示）

```
Core: 同一产品展示不同颜色版本
Prompt 重点: 只改变颜色，形状纹理材质完全不变
ControlNet: Canny 1.0 + Reference-Only 1.0 + Tile 1.0
特殊处理: 颜色掩码区域做 hue-shift，纹理和材质用 IP-Adapter 锁定
注意: 此场景中 "颜色可变" 覆盖全局 "颜色不变" 规则
```

### 场景 5：搭配推荐（组合图）

```
Core: 主产品 + 搭配产品，主产品不变
Prompt 重点: 主产品=reference locked，搭配品=自由生成
特殊处理: 主产品 mask → pixel-locked
          搭配品区域 → 自由扩散
          接触区域 → blending
```

---

## 五、提示词方案总结

### 核心原则（映射 NotebookLM → ProductGen）

| NotebookLM 概念 | ProductGen 映射 |
|-----------------|-----------------|
| **Sources** | 用户上传的 1-5 张产品原图 |
| **Source Grounding** | Product Grounding（产品像素原图锚定） |
| **Retrieval & Ranking** | VLM 分析 + 场景/参数检索匹配 |
| **Context Engineering** | 四层结构化 Prompt |
| **Grounded Generation** | Masked Diffusion + ControlNet 锁定 |
| **Citation Traceability** | 验证报告 + 差异热力图 + 追溯链 |
| **Chat / Studio Panel** | 用户确认界面 / 批量生成队列 |

### 关键技术组合

```
主生成管线:
  IP-Adapter (product identity lock, weight=1.0)
  + Reference-Only ControlNet (appearance lock, weight=1.0)
  + Canny Edge ControlNet (silhouette lock, weight=1.0)
  + Masked Diffusion (pixel-level product protection per denoising step)
  + Boundary Latent Blending (10px edge transition zone)

验证防线:
  SSIM > 0.95 + ΔE < 2.0 + LPIPS < 0.05 + DINOv2 > 0.92
  → 任一未通过 → 自动重试（强化约束权重）

最坏情况保底:
  方案 B（纯合成）：RMBG 去底 + 产品原图直接贴合 + 边界融合
  → 100% 产品不变，仅背景可变化
```

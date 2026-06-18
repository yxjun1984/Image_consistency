/**
 * 生图Demo2 - Frontend Application
 * Manages: upload, analysis polling, generation trigger, results display
 */

"use strict";

// ---- API Client ----

const API = {
    async upload(files) {
        const formData = new FormData();
        files.forEach(f => formData.append("files", f));
        const res = await fetch("/api/upload", { method: "POST", body: formData });
        if (!res.ok) throw new Error((await res.json()).detail || "Upload failed");
        return res.json();
    },

    async getAnalysis(jobId) {
        const res = await fetch(`/api/analysis/${jobId}`);
        if (!res.ok) throw new Error("Failed to fetch analysis");
        return res.json();
    },

    async getTemplates() {
        const res = await fetch("/api/templates");
        if (!res.ok) throw new Error("Failed to fetch templates");
        return res.json();
    },

    async generate(jobId, templateType, sceneId, platformId, stylePrompt = "", mode = "strict_diffusion", strictness = "pixel_lock", confidenceThreshold = 0.98) {
        const params = new URLSearchParams({
            template_type: templateType,
            scene_id: sceneId,
            platform_id: platformId,
            style_prompt: stylePrompt,
            mode,
            strictness,
            confidence_threshold: String(confidenceThreshold)
        });
        const res = await fetch(`/api/generate/${jobId}?${params}`, { method: "POST" });
        if (!res.ok) throw new Error((await res.json()).detail || "Generation failed");
        return res.json();
    },

    async getStatus(jobId) {
        const res = await fetch(`/api/status/${jobId}`);
        if (!res.ok) throw new Error("Failed to fetch status");
        return res.json();
    },

    async getResults(jobId) {
        const res = await fetch(`/api/results/${jobId}`);
        if (!res.ok) throw new Error("Failed to fetch results");
        return res.json();
    }
};

// ---- Upload Page ----

function initUploadPage() {
    const dropZone = document.getElementById("dropZone");
    const fileInput = document.getElementById("fileInput");
    const previewGrid = document.getElementById("previewGrid");
    const analyzeBtn = document.getElementById("analyzeBtn");
    const statusSection = document.getElementById("statusSection");
    const progressFill = document.getElementById("progressFill");
    const statusText = document.getElementById("statusText");

    if (!dropZone) return; // Not on upload page

    const files = [];

    // Click to open file picker
    dropZone.addEventListener("click", () => fileInput.click());

    // Drag and drop
    dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropZone.classList.add("dragover");
    });
    dropZone.addEventListener("dragleave", () => {
        dropZone.classList.remove("dragover");
    });
    dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropZone.classList.remove("dragover");
        addFiles(Array.from(e.dataTransfer.files));
    });

    // File input change
    fileInput.addEventListener("change", () => {
        addFiles(Array.from(fileInput.files));
        fileInput.value = "";
    });

    function addFiles(newFiles) {
        const imageFiles = newFiles.filter(f => f.type.startsWith("image/"));
        const remaining = 5 - files.length;
        const toAdd = imageFiles.slice(0, remaining);
        files.push(...toAdd);
        renderPreviews();
        analyzeBtn.disabled = files.length === 0;
        if (imageFiles.length > remaining) {
            alert(`最多上传 5 张图片，已忽略 ${imageFiles.length - remaining} 张`);
        }
    }

    function renderPreviews() {
        previewGrid.innerHTML = "";
        files.forEach((file, i) => {
            const div = document.createElement("div");
            div.className = "preview-item";
            const img = document.createElement("img");
            img.src = URL.createObjectURL(file);
            const btn = document.createElement("button");
            btn.className = "remove-btn";
            btn.textContent = "×";
            btn.onclick = () => {
                files.splice(i, 1);
                renderPreviews();
                analyzeBtn.disabled = files.length === 0;
            };
            div.appendChild(img);
            div.appendChild(btn);
            previewGrid.appendChild(div);
        });
    }

    // Start analysis
    analyzeBtn.addEventListener("click", async () => {
        analyzeBtn.disabled = true;
        analyzeBtn.textContent = "⏳ 上传中...";
        statusSection.style.display = "block";

        try {
            const { job_id } = await API.upload(files);
            pollAnalysis(job_id, progressFill, statusText);
        } catch (err) {
            statusText.textContent = `❌ 上传失败: ${err.message}`;
            analyzeBtn.disabled = false;
            analyzeBtn.textContent = "🔍 开始分析";
        }
    });
}

function pollAnalysis(jobId, progressFill, statusText) {
    const interval = setInterval(async () => {
        try {
            const data = await API.getAnalysis(jobId);
            progressFill.style.width = `${data.progress * 100}%`;
            statusText.textContent = `分析进度: ${Math.round(data.progress * 100)}%`;

            if (data.status === "analyzed") {
                clearInterval(interval);
                window.location.href = `/analysis/${jobId}`;
            } else if (data.status === "failed") {
                clearInterval(interval);
                statusText.textContent = `❌ 分析失败: ${data.error || "未知错误"}`;
            }
        } catch (err) {
            clearInterval(interval);
            statusText.textContent = `❌ 错误: ${err.message}`;
        }
    }, 1000);
}

// ---- Analysis Page ----

async function initAnalysisPage() {
    const loadingState = document.getElementById("loadingState");
    const analysisContent = document.getElementById("analysisContent");
    const generateBtn = document.getElementById("generateBtn");
    const generatingState = document.getElementById("generatingState");
    const genProgressFill = document.getElementById("genProgressFill");
    const sceneSelect = document.getElementById("sceneSelect");
    const platformSelect = document.getElementById("platformSelect");

    if (!loadingState) return; // Not on analysis page

    // Load templates
    const templates = await API.getTemplates();
    populateSelect(sceneSelect, templates.scenes, "scene_id", "name");
    populateSelect(platformSelect, templates.platforms, "platform_id", "name");

    // Load analysis
    try {
        const data = await API.getAnalysis(JOB_ID);
        if (data.status === "failed") {
            loadingState.innerHTML = `<p class="failed">❌ 分析失败: ${data.error || "未知错误"}</p>`;
            return;
        }
        if (data.status !== "analyzed" && data.status !== "completed") {
            // Still analyzing — poll
            pollAnalysisPage(JOB_ID);
            return;
        }

        loadingState.style.display = "none";
        analysisContent.style.display = "block";
        renderAnalysis(data.analysis);
    } catch (err) {
        loadingState.innerHTML = `<p class="failed">❌ ${err.message}</p>`;
    }

    // Generate button
    generateBtn.addEventListener("click", async () => {
        const templateType = document.getElementById("templateType").value;
        const sceneId = sceneSelect.value;
        const platformId = platformSelect.value;
        const stylePrompt = document.getElementById("stylePrompt")?.value || "";
        const mode = document.getElementById("generationMode")?.value || "strict_diffusion";
        const confidenceThreshold = Number(document.getElementById("confidenceThreshold")?.value || 0.98);

        generateBtn.disabled = true;
        generateBtn.textContent = "⏳ 生成中...";
        generatingState.style.display = "block";

        try {
            await API.generate(JOB_ID, templateType, sceneId, platformId, stylePrompt, mode, "pixel_lock", confidenceThreshold);
            pollGeneration(JOB_ID, genProgressFill);
        } catch (err) {
            generatingState.innerHTML = `<p class="failed">❌ ${err.message}</p>`;
            generateBtn.disabled = false;
            generateBtn.textContent = "🚀 开始生成";
        }
    });
}

function pollAnalysisPage(jobId) {
    const interval = setInterval(async () => {
        try {
            const data = await API.getAnalysis(jobId);
            const progressFill = document.getElementById("progressFill");
            if (progressFill) {
                progressFill.style.width = `${data.progress * 100}%`;
            }
            if (data.status === "analyzed" || data.status === "completed") {
                clearInterval(interval);
                window.location.reload();
            } else if (data.status === "failed") {
                clearInterval(interval);
                const loadingState = document.getElementById("loadingState");
                if (loadingState) {
                    loadingState.innerHTML = `<p class="failed">❌ 分析失败: ${data.error || "未知错误"}</p>`;
                }
            }
        } catch (err) {
            clearInterval(interval);
        }
    }, 1000);
}

function pollGeneration(jobId, progressFill) {
    const interval = setInterval(async () => {
        try {
            const data = await API.getStatus(jobId);
            if (progressFill) {
                progressFill.style.width = `${data.progress * 100}%`;
            }
            if (data.status === "completed") {
                clearInterval(interval);
                window.location.href = `/results/${jobId}`;
            } else if (data.status === "failed") {
                clearInterval(interval);
                const generatingState = document.getElementById("generatingState");
                if (generatingState) {
                    generatingState.innerHTML = `<p class="failed">❌ 生成失败: ${data.error || "未知错误"}</p>`;
                }
            }
        } catch (err) {
            clearInterval(interval);
        }
    }, 2000);
}

function populateSelect(select, items, valueKey, labelKey) {
    select.innerHTML = items.map(item =>
        `<option value="${item[valueKey]}">${item[labelKey]}</option>`
    ).join("");
}

function renderAnalysis(analysis) {
    if (!analysis) return;

    // Product info
    const infoGrid = document.getElementById("productInfo");
    infoGrid.innerHTML = `
        <div class="info-item"><span class="label">产品类型</span><div class="value">${analysis.product_type || "—"}</div></div>
        <div class="info-item"><span class="label">子类别</span><div class="value">${analysis.sub_category || "—"}</div></div>
        <div class="info-item"><span class="label">品牌</span><div class="value">${analysis.brand_name || "未识别"}</div></div>
        <div class="info-item"><span class="label">置信度</span><div class="value">${(analysis.confidence * 100).toFixed(0)}%</div></div>
        <div class="info-item"><span class="label">轮廓描述</span><div class="value">${analysis.shape_silhouette || "—"}</div></div>
    `;

    // Visual features
    const featuresDiv = document.getElementById("visualFeatures");
    featuresDiv.innerHTML = `
        <div class="info-item">
            <span class="label">颜色</span>
            <div class="value"><div class="tags-list">${(analysis.colors || []).map(c => `<span class="tag-pill" style="background:${c.hex}">${c.name}</span>`).join("")}</div></div>
        </div>
        <div class="info-item">
            <span class="label">材质</span>
            <div class="value">${(analysis.materials || []).map(m => `${m.type} (${m.region})`).join(", ") || "—"}</div>
        </div>
        <div class="info-item">
            <span class="label">纹理</span>
            <div class="value">${(analysis.textures || []).map(t => t.type).join(", ") || "—"}</div>
        </div>
        <div class="info-item">
            <span class="label">Logo</span>
            <div class="value">${(analysis.logos || []).map(l => `${l.content} (${l.position})`).join(", ") || "无"}</div>
        </div>
    `;

    // Selling points
    const spList = document.getElementById("sellingPoints");
    spList.innerHTML = (analysis.selling_points || []).map(sp =>
        `<li><strong>${sp.point}</strong> — ${sp.evidence}</li>`
    ).join("") || "<li>暂未识别出卖点</li>";

    const objectList = document.getElementById("detectedObjects");
    if (objectList) {
        objectList.innerHTML = (analysis.detected_objects || []).map(obj =>
            `<li><strong>${obj.name || "object"}</strong> [${obj.category || "unknown"} / ${obj.role || "unknown"}] image ${obj.source_image_index}: ${obj.description || ""}</li>`
        ).join("") || "<li>No object inventory available.</li>";
    }

    const relationshipList = document.getElementById("imageRelationships");
    if (relationshipList) {
        relationshipList.innerHTML = (analysis.image_relationships || []).map(rel =>
            `<li><strong>${rel.relationship_type || "relationship"}</strong> images ${(rel.source_image_indices || []).join(", ")}: ${rel.description || ""}</li>`
        ).join("") || "<li>No multi-image relationship detected.</li>";
    }

    // Scene templates
    const sceneGrid = document.getElementById("sceneGrid");
    sceneGrid.innerHTML = (analysis.use_scenarios || []).map(s =>
        `<div class="scene-card">
            <h4>${s.scene}</h4>
            <div class="tags">${(s.tags || []).map(t => `<span class="tag">${t}</span>`).join("")}</div>
        </div>`
    ).join("");
}

// ---- Results Page ----

async function initResultsPage() {
    const loadingState = document.getElementById("loadingState");
    const resultContent = document.getElementById("resultContent");
    const errorState = document.getElementById("errorState");

    if (!loadingState) return; // Not on results page

    // Check if still generating
    const status = await API.getStatus(JOB_ID);
    if (status.status !== "completed" && status.status !== "failed") {
        // Poll
        pollResultsGeneration(JOB_ID);
        return;
    }

    try {
        const data = await API.getResults(JOB_ID);
        loadingState.style.display = "none";

        if (data.status === "failed") {
            errorState.style.display = "block";
            document.getElementById("errorMessage").textContent = data.error || "未知错误";
            return;
        }

        resultContent.style.display = "block";
        renderResults(data);
    } catch (err) {
        loadingState.style.display = "none";
        errorState.style.display = "block";
        document.getElementById("errorMessage").textContent = err.message;
    }
}

function pollResultsGeneration(jobId) {
    const interval = setInterval(async () => {
        try {
            const data = await API.getStatus(jobId);
            if (data.status === "completed") {
                clearInterval(interval);
                window.location.reload();
            } else if (data.status === "failed") {
                clearInterval(interval);
                const loadingState = document.getElementById("loadingState");
                const errorState = document.getElementById("errorState");
                if (loadingState) loadingState.style.display = "none";
                if (errorState) {
                    errorState.style.display = "block";
                    document.getElementById("errorMessage").textContent = data.error || "未知错误";
                }
            }
        } catch (err) {
            clearInterval(interval);
        }
    }, 2000);
}

function renderResults(data) {
    const r = data.results;
    const v = data.verification;

    // Images
    document.getElementById("originalImage").src = `/api/download/${JOB_ID}/product_mask.png`;
    document.getElementById("generatedImage").src = r.output_image;

    // Heatmap
    if (data.diff_heatmap) {
        document.getElementById("heatmapContainer").style.display = "block";
        document.getElementById("heatmapImage").src = data.diff_heatmap;
    }

    // Verification metrics
    const metricsContainer = document.getElementById("metricsContainer");
    if (v && v.metrics) {
        metricsContainer.innerHTML = v.metrics.map(m => {
            const maxVal = m.name === "delta_e" ? 5 : 1;
            const pct = Math.min((m.value / maxVal) * 100, 100);
            const cssClass = m.passed ? "passed" : "failed";
            const fillClass = m.passed ? "pass-fill" : "fail-fill";
            const barWidth = m.name === "delta_e" ? pct : m.value * 100;

            return `
                <div class="metric-bar">
                    <span class="metric-name">${m.name}</span>
                    <div class="metric-fill">
                        <div class="metric-fill-bar ${fillClass}" style="width:${barWidth}%"></div>
                    </div>
                    <span class="metric-value ${cssClass}">${m.value.toFixed(4)} / ${m.threshold}</span>
                </div>
            `;
        }).join("");

        const verdict = document.getElementById("verdictBadge");
        verdict.className = `verdict ${v.passed ? "passed" : "failed"}`;
        verdict.textContent = v.passed
            ? `✅ 验证通过 · 产品区域 ${v.unaltered_percentage.toFixed(1)}% 未改变`
            : `❌ 验证未通过 · 部分指标低于阈值`;
    }

    // Prompt
    if (data.results?.generated_prompt) {
        document.getElementById("promptDisplay").textContent = data.results.generated_prompt;
    }

    const trace = data.results?.generation_trace || {};
    const traceContainer = document.getElementById("traceContainer");
    if (traceContainer) {
        const fallback = cleanFallbackReason(data.results?.fallback_reason || trace.fallback_reason || "none");
        const target = trace.target_size ? `${trace.target_size.width}x${trace.target_size.height}` : "-";
        const scene = data.scene_verification || trace.scene_verification || {};
        const sceneScore = typeof scene.score === "number" ? scene.score.toFixed(3) : "-";
        const sceneStatus = scene.passed === true ? "passed" : (scene.available === false ? "unavailable" : "failed");
        traceContainer.innerHTML = `
            <div class="info-grid">
                <div class="info-item"><span class="label">Strategy</span><div class="value">${data.results?.strategy || "-"}</div></div>
                <div class="info-item"><span class="label">Mode</span><div class="value">${data.results?.generation_mode || trace.generation_mode || "-"}</div></div>
                <div class="info-item"><span class="label">Strictness</span><div class="value">${data.results?.strictness || trace.strictness || "-"}</div></div>
                <div class="info-item"><span class="label">Confidence</span><div class="value">${v?.confidence_score?.toFixed ? v.confidence_score.toFixed(3) : "-"}</div></div>
                <div class="info-item"><span class="label">Threshold</span><div class="value">${data.results?.confidence_threshold ?? trace.verification_confidence_threshold ?? "-"}</div></div>
                <div class="info-item"><span class="label">Latent Lock</span><div class="value">${data.results?.latent_lock_enabled ? "enabled" : "disabled"}</div></div>
                <div class="info-item"><span class="label">Target Size</span><div class="value">${target}</div></div>
                <div class="info-item"><span class="label">Fallback</span><div class="value">${fallback}</div></div>
                <div class="info-item"><span class="label">Scene Match</span><div class="value">${sceneStatus} (${sceneScore})</div></div>
                <div class="info-item"><span class="label">Style</span><div class="value">${data.results?.style_prompt || "-"}</div></div>
            </div>
        `;
    }

    // Download
    const downloadBtn = document.getElementById("downloadBtn");
    downloadBtn.href = r.output_image;
}

function cleanFallbackReason(reason) {
    if (!reason || reason === "none") return "none";
    const text = String(reason)
        .replace(/<[^>]*>/g, " ")
        .replace(/\s+/g, " ")
        .trim();
    if (/502 Bad Gateway/i.test(text)) {
        return "Upstream image service returned 502 Bad Gateway";
    }
    return text.slice(0, 180);
}

// ---- Init ----

document.addEventListener("DOMContentLoaded", () => {
    initUploadPage();
    initAnalysisPage();
    initResultsPage();
});

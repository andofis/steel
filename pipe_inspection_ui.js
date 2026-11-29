(() => {
  const byId = (id) => document.getElementById(id);
  const select = byId("pipeTemplateSelect");
  const viewTemplateBtn = byId("pipeViewTemplate");
  const compareTemplateBtn = byId("pipeCompareTemplate");
  const deleteTemplateBtn = byId("pipeDeleteTemplate");
  const deleteConfirm = byId("pipeDeleteConfirm");
  const deleteConfirmText = byId("pipeDeleteConfirmText");
  const confirmDeleteBtn = byId("pipeConfirmDeleteBtn");
  const cancelDeleteBtn = byId("pipeCancelDeleteBtn");
  const record = byId("pipeRecordTemplate");
  const backend = byId("pipeInferenceBackend");
  const toggle = byId("pipeInspectionToggle");
  const form = byId("pipeTemplateForm");
  const limits = byId("pipeInspectionLimits");
  const status = byId("pipeInspectionStatus");
  const verdict = byId("pipeVerdict");
  const verdictDetail = byId("pipeVerdictDetail");
  const lineState = byId("pipeLineState");

  const viewerTitle = byId("inspectionViewerTitle");
  const imageMeta = byId("pipeImageMeta");
  const viewerStage = byId("pipeViewerStage");
  const modeButtons = document.querySelectorAll("[data-view-mode]");
  const zoomButtons = document.querySelectorAll("[data-zoom]");

  const currentPane = byId("currentPane");
  const currentPaneBar = byId("currentPaneBar");
  const currentPaneTitle = byId("currentPaneTitle");
  const currentPaneMeta = byId("currentPaneMeta");
  const scroll = byId("pipeImageScroll");
  const image = byId("unwrappedImage");
  const placeholder = byId("pipeImagePlaceholder");
  const canvas = byId("pipeInspectionOverlay");

  const templatePane = byId("templatePane");
  const templatePaneTitle = byId("templatePaneTitle");
  const templatePaneMeta = byId("templatePaneMeta");
  const templateFlipWrap = byId("templateFlipWrap");
  const templateFollowFlip = byId("templateFollowFlip");
  const templateScroll = byId("templateImageScroll");
  const templateImage = byId("templateImage");
  const templatePlaceholder = byId("templateImagePlaceholder");
  const templateCanvas = byId("templateOverlay");

  const showRefOverlay = byId("showRefOverlay");
  const showCurrentRefOverlay = byId("showCurrentRefOverlay");
  const currentRefToggleWrap = byId("currentRefToggleWrap");
  const compareDrawer = byId("pipeCompareDrawer");
  const compareDrawerTitle = byId("pipeCompareDrawerTitle");
  const compareDrawerSummary = byId("pipeCompareDrawerSummary");
  const compareHead = byId("pipeCompareHead");
  const compareBody = byId("pipeCompareBody");

  const findingNames = {
    ok: "合格",
    missing: "漏孔",
    extra: "多孔",
    shifted: "孔位偏移",
    size: "面积异常",
    shape: "形状异常",
  };
  const statusLabels = {
    pending: "正在检测",
    template: "已录入样管",
    pass: "通过",
    fail: "不通过",
    review: "待复核",
    error: "检测失败",
  };

  let settings = null;
  let captureMode = "idle";
  let pipeId = "";
  let capturedAt = "";
  let captureDims = null;
  let retryImage = false;
  let zoom = null;
  let result = null;
  let busy = false;
  let busyLabel = "";
  let error = "";
  let request = null;
  let lastChecked = "";

  let viewMode = "current"; // "current" | "template" | "compare"
  let templateCache = new Map();
  let templateDetail = null;
  let templateLoadingId = "";
  let templateLoadedId = "";
  let templateImageError = false;
  let selectedCompareKey = "";
  let syncingScroll = false;
  let suppressSyncUntil = 0;

  async function readJson(path, options) {
    const response = await fetch(path, options);
    const data = await response.json();
    if (!response.ok || data.ok === false) throw new Error(data.error || "检测服务暂不可用");
    return data;
  }

  function api(path = "", body, signal) {
    const options = { signal };
    if (body !== undefined) {
      Object.assign(options, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
    }
    return readJson("/api/inspection" + path, options);
  }

  function currentTemplateId() {
    if (!settings) return "";
    if (viewMode === "compare" && result?.template_id &&
        settings.templates.some((t) => t.id === result.template_id)) {
      return result.template_id;
    }
    return settings.active_template || "";
  }

  function hasReferenceContours() {
    return Boolean(result?.pipe_id === pipeId &&
      (result.findings || []).some((f) => f.reference_contours?.length || f.kind === "missing"));
  }

  function isTemplateFlipped() {
    return viewMode === "compare" && Boolean(result?.alignment?.flipped) && templateFollowFlip.checked;
  }

  function updateLineState() {
    if (!settings) return;
    let text = "流水线已停止";
    let warn = false;
    if (settings.enabled) {
      if (captureMode === "acquisition") {
        text = "流水线运行中 · 等待光电触发";
      } else {
        text = "流水线运行中 · 触发采集未运行";
        warn = true;
      }
    } else if (captureMode === "acquisition") {
      text = "流水线已停止 · 外部触发采集中";
    }
    lineState.textContent = text;
    lineState.dataset.enabled = String(settings.enabled);
    lineState.dataset.warn = String(warn);
  }

  function updateControls() {
    const locked = !settings || settings.enabled || busy || settings?.recording;
    const hasTemplate = Boolean(settings?.active_template);
    const hasCurrentImage = !image.hidden;
    const hasTemplateImg = !templateImage.hidden;
    const canZoom = (viewMode === "current" && hasCurrentImage) ||
      (viewMode === "template" && hasTemplateImg) ||
      (viewMode === "compare" && (hasCurrentImage || hasTemplateImg));

    select.disabled = backend.disabled = locked;
    viewTemplateBtn.disabled = !hasTemplate || busy;
    compareTemplateBtn.disabled = !hasTemplate || busy;
    deleteTemplateBtn.disabled = locked || !hasTemplate;
    confirmDeleteBtn.disabled = locked || !hasTemplate;
    cancelDeleteBtn.disabled = busy;
    if (locked || !hasTemplate) deleteConfirm.hidden = true;

    for (const control of limits.elements) control.disabled = locked;
    for (const control of form.elements) control.disabled = locked || !hasCurrentImage;
    for (const button of zoomButtons) button.disabled = !canZoom;
    for (const button of modeButtons) {
      const mode = button.dataset.viewMode;
      button.disabled = mode !== "current" && !hasTemplate;
      button.classList.toggle("active", mode === viewMode);
      button.setAttribute("aria-selected", String(mode === viewMode));
    }

    record.disabled = locked || !pipeId || !hasCurrentImage;
    toggle.disabled = !hasTemplate || busy || Boolean(settings?.recording);
    toggle.textContent = settings?.enabled ? "停止流水线检测" : "开启流水线检测";
    toggle.setAttribute("aria-pressed", String(Boolean(settings?.enabled)));

    currentRefToggleWrap.hidden = viewMode !== "current" || !hasReferenceContours();
    templateFlipWrap.hidden = viewMode !== "compare" || !result?.alignment?.flipped;
    updateLineState();
  }

  function updateViewerHeader() {
    const tmplSummary = settings?.templates?.find((t) => t.id === currentTemplateId());
    if (viewMode === "template") {
      viewerTitle.textContent = "模板展开图";
      if (templateDetail) {
        imageMeta.textContent = `模板「${templateDetail.name}」· ${templateDetail.pipe_id} · ${templateDetail.width} × ${templateDetail.height} · ${templateDetail.hole_count} 孔`;
      } else if (tmplSummary) {
        imageMeta.textContent = `模板「${tmplSummary.name}」· ${tmplSummary.pipe_id} · ${tmplSummary.hole_count} 孔`;
      } else {
        imageMeta.textContent = "未选择模板";
      }
    } else if (viewMode === "compare") {
      viewerTitle.textContent = "模板与本次分割对比";
      const tmplLabel = templateDetail ? `模板「${templateDetail.name}」(${templateDetail.hole_count} 孔)` :
        (tmplSummary ? `模板「${tmplSummary.name}」(${tmplSummary.hole_count} 孔)` : "未选择模板");
      const curLabel = pipeId ? `本次 ${pipeId}${result?.hole_count != null ? ` (${result.hole_count} 孔)` : ""}` : "暂无本次展开图";
      imageMeta.textContent = `${tmplLabel}  ⇄  ${curLabel}`;
    } else {
      viewerTitle.textContent = "钢管展开图";
      imageMeta.textContent = pipeId && captureDims ? `${pipeId} · ${captureDims.width} × ${captureDims.height}` : "";
    }

    if (templateDetail) {
      templatePaneTitle.textContent = `模板「${templateDetail.name}」`;
      templatePaneMeta.textContent = `${templateDetail.pipe_id} · ${templateDetail.hole_count} 孔`;
    } else if (tmplSummary) {
      templatePaneTitle.textContent = `模板「${tmplSummary.name}」`;
      templatePaneMeta.textContent = `${tmplSummary.pipe_id} · ${tmplSummary.hole_count} 孔`;
    } else {
      templatePaneTitle.textContent = "模板分割";
      templatePaneMeta.textContent = "";
    }

    currentPaneTitle.textContent = "本次分割";
    const verdictTag = result?.pipe_id === pipeId && statusLabels[result.status] ? ` · ${statusLabels[result.status]}` : "";
    currentPaneMeta.textContent = pipeId ? `${pipeId}${verdictTag}` : "等待采图";
  }

  function showSettings(next, mode) {
    settings = next;
    if (typeof mode === "string" && mode) captureMode = mode;
    select.replaceChildren(new Option("请选择模板", ""));
    for (const template of settings.templates) {
      select.add(new Option(`${template.name} · ${template.hole_count} 孔`, template.id));
    }
    select.value = settings.active_template;
    backend.value = settings.backend;
    for (const [key, value] of Object.entries(settings.tolerances)) {
      const input = limits.elements.namedItem(key);
      if (input) input.value = key === "shape_iou" ? Math.round(value * 1000) / 10 : value;
    }
    if (!settings.active_template && viewMode !== "current") {
      setViewMode("current");
    } else {
      updateViewerHeader();
      updateControls();
      if (viewMode !== "current") void ensureTemplateLoaded();
    }
  }

  function showStatus() {
    const kind = error || settings?.error ? "error" : result?.status || "";
    status.dataset.status = kind;
    let title = statusLabels[kind];
    let detail = error || settings?.error || "";
    if (!detail && result) {
      const counts = new Map();
      for (const finding of result.findings || []) {
        counts.set(finding.kind, (counts.get(finding.kind) || 0) + 1);
      }
      const found = Array.from(counts, ([key, count]) => `${findingNames[key] || key} ${count}`).join(" · ");
      const timing = Number.isFinite(result.after_last_frame_ms) ?
        `末帧至判定 ${Math.round(result.after_last_frame_ms)} ms` : "";
      const pose = result.alignment;
      const transform = Number.isFinite(pose?.rotation_deg) && Number.isFinite(pose?.axial_pct) ?
        `${pose.flipped ? "掉头" : "同向"}，转角 ${pose.rotation_deg.toFixed(1)}°，轴移 ${pose.axial_pct.toFixed(2)}%` : "";
      const offImage = result.pipe_id === pipeId ? "" : result.pipe_id;
      detail = [offImage, result.template_name, found, result.reason, transform, timing].filter(Boolean).join(" · ");
    }
    if (!title && busy) title = busyLabel || "正在更新检测设置";
    if (!title && settings) {
      title = settings.enabled ? "等待下一根钢管" : "等待检测";
      if (!settings.templates.length) detail = "先采集一根合格样管，再录入模板。";
    }
    verdict.textContent = title || "正在读取检测设置";
    verdictDetail.textContent = detail;
    verdictDetail.hidden = !detail;
  }

  function fitScaleFor(container, imgEl) {
    if (imgEl.hidden || !imgEl.naturalWidth || !imgEl.naturalHeight) return null;
    const w = Math.max(40, container.clientWidth - 24);
    const h = Math.max(40, container.clientHeight - 24);
    return Math.min(w / imgEl.naturalWidth, h / imgEl.naturalHeight, 1);
  }

  function activeFitScale() {
    const scales = [];
    if (viewMode !== "template") {
      const s = fitScaleFor(scroll, image);
      if (s !== null) scales.push(s);
    }
    if (viewMode !== "current") {
      const s = fitScaleFor(templateScroll, templateImage);
      if (s !== null) scales.push(s);
    }
    return scales.length ? Math.min(...scales) : 1;
  }

  function sizeImages() {
    const scale = zoom ?? activeFitScale();
    if (!image.hidden && image.naturalWidth) {
      image.parentElement.style.width = `${Math.max(1, Math.floor(image.naturalWidth * scale))}px`;
    }
    if (!templateImage.hidden && templateImage.naturalWidth) {
      templateImage.parentElement.style.width = `${Math.max(1, Math.floor(templateImage.naturalWidth * scale))}px`;
    }
  }

  function unwrapContours(contours, cx, width) {
    return (contours || []).map((polygon) => polygon.map(([x, y]) =>
      [cx + ((((x - cx + width / 2) % width) + width) % width) - width / 2, y]));
  }

  function drawPolygons(ctx, contours, shifts, strokeStyle, fillStyle, dashed, unit) {
    ctx.strokeStyle = strokeStyle;
    ctx.fillStyle = fillStyle;
    if (dashed) ctx.setLineDash([4 * unit, 3 * unit]);
    for (const shift of shifts) {
      for (const polygon of contours) {
        if (polygon.length < 3) continue;
        ctx.beginPath();
        ctx.moveTo(polygon[0][0] + shift, polygon[0][1]);
        for (const [x, y] of polygon.slice(1)) ctx.lineTo(x + shift, y);
        ctx.closePath();
        if (fillStyle) ctx.fill();
        ctx.stroke();
      }
    }
    if (dashed) ctx.setLineDash([]);
  }

  function drawLabel(ctx, text, cx, cy, width, height, unit, fillColor) {
    const textWidth = ctx.measureText(text).width;
    const x = Math.max(2 * unit, Math.min(width - textWidth - 3 * unit, cx + 10 * unit));
    const y = Math.min(height - 4 * unit, Math.max(11 * unit, cy));
    ctx.strokeStyle = "#081014";
    ctx.lineWidth = Math.max(2.5, 2.2 * unit);
    ctx.fillStyle = fillColor;
    ctx.strokeText(text, x, y);
    ctx.fillText(text, x, y);
  }

  function drawOverlay() {
    const { width, height, findings } = result || {};
    canvas.hidden = true;
    if (result?.pipe_id !== pipeId || image.hidden || !findings?.length ||
        image.naturalWidth !== width || image.naturalHeight !== height) return;
    const scale = Math.min(1, Math.sqrt(5000000 / (width * height)));
    canvas.width = Math.max(1, Math.round(width * scale));
    canvas.height = Math.max(1, Math.round(height * scale));
    const ctx = canvas.getContext("2d");
    ctx.scale(canvas.width / width, canvas.height / height);
    const unit = width / 500;
    const shifts = [-width, 0, width];
    ctx.font = `600 ${Math.max(13, 11 * unit)}px "Microsoft YaHei", sans-serif`;

    const drawRef = viewMode === "compare" ? showRefOverlay.checked : showCurrentRefOverlay.checked;

    for (let idx = 0; idx < findings.length; idx += 1) {
      const finding = findings[idx];
      const [cx, cy] = finding.center;
      const ok = finding.kind === "ok";
      const missing = finding.kind === "missing";
      const key = `f:${idx}`;
      const highlighted = selectedCompareKey === key;

      if (drawRef && !missing && finding.reference_contours?.length && finding.reference_center) {
        const [rx, ry] = finding.reference_center;
        const refContours = unwrapContours(finding.reference_contours, rx, width);
        ctx.lineWidth = Math.max(1.5, (highlighted ? 2.4 : 1.5) * unit);
        drawPolygons(ctx, refContours, shifts, "#4dd4ff", "#4dd4ff20", true, unit);
      }

      const contours = unwrapContours(finding.contours, cx, width);
      const points = contours.flat();
      ctx.lineWidth = Math.max(1.5, (highlighted ? 2.6 : 1.6) * unit);
      if (!missing) {
        drawPolygons(
          ctx,
          contours,
          shifts,
          ok ? "#60f2a7" : "#ff555f",
          ok ? "#19ba7060" : "#ff555f40",
          false,
          unit,
        );
      }

      if (!ok || highlighted) {
        const margin = (highlighted ? 6 : 3) * unit;
        const left0 = (points.length ? Math.min(...points.map((p) => p[0])) : cx - 5 * unit) - margin;
        const right0 = (points.length ? Math.max(...points.map((p) => p[0])) : cx + 5 * unit) + margin;
        const top = (points.length ? Math.min(...points.map((p) => p[1])) : cy - 5 * unit) - margin;
        const bottom = (points.length ? Math.max(...points.map((p) => p[1])) : cy + 5 * unit) + margin;
        ctx.strokeStyle = highlighted ? "#ffe066" : "#ff555f";
        ctx.lineWidth = Math.max(1.8, (highlighted ? 2.4 : 1.6) * unit);
        for (const shift of shifts) {
          const left = left0 + shift;
          const right = right0 + shift;
          if (right < 0 || left >= width) continue;
          if (missing) ctx.setLineDash([4 * unit, 3 * unit]);
          ctx.strokeRect(left, top, right - left, bottom - top);
          ctx.setLineDash([]);
        }
      }

      const indexPrefix = finding.template_index ? `#${finding.template_index}` : "";
      if (!ok) {
        const label = [indexPrefix, findingNames[finding.kind] || finding.kind].filter(Boolean).join(" ");
        drawLabel(ctx, label, cx, cy, width, height, unit, "#ff878e");
      } else if (viewMode === "compare" && indexPrefix) {
        drawLabel(ctx, indexPrefix, cx, cy, width, height, unit, "#88f7be");
      }
    }
    canvas.hidden = false;
  }

  function drawTemplateOverlay() {
    templateCanvas.hidden = true;
    if (!templateDetail || templateImage.hidden || !templateDetail.holes?.length ||
        templateImage.naturalWidth !== templateDetail.width ||
        templateImage.naturalHeight !== templateDetail.height) {
      return;
    }
    const { width, height, holes } = templateDetail;
    const flipped = isTemplateFlipped();
    templateImage.classList.toggle("flipped-view", flipped);

    const scale = Math.min(1, Math.sqrt(5000000 / (width * height)));
    templateCanvas.width = Math.max(1, Math.round(width * scale));
    templateCanvas.height = Math.max(1, Math.round(height * scale));
    const ctx = templateCanvas.getContext("2d");
    ctx.scale(templateCanvas.width / width, templateCanvas.height / height);
    const unit = width / 500;
    const shifts = [-width, 0, width];
    ctx.font = `600 ${Math.max(13, 11 * unit)}px "Microsoft YaHei", sans-serif`;

    for (const hole of holes) {
      const rawCx = hole.center[0];
      const rawCy = hole.center[1];
      const cx = flipped ? width - rawCx : rawCx;
      const cy = flipped ? height - rawCy : rawCy;
      const rawContours = unwrapContours(hole.contours, rawCx, width);
      const contours = flipped
        ? rawContours.map((poly) => poly.map(([x, y]) => [width - x, height - y]))
        : rawContours;
      const key = viewMode === "template" ? `t:${hole.index}` : `ti:${hole.index}`;
      const highlighted = selectedCompareKey === key ||
        (viewMode === "compare" && selectedCompareKey.startsWith("f:") &&
          result?.findings?.[Number(selectedCompareKey.slice(2))]?.template_index === hole.index);

      ctx.lineWidth = Math.max(1.5, (highlighted ? 2.6 : 1.6) * unit);
      drawPolygons(ctx, contours, shifts, "#4dd4ff", "#4dd4ff38", false, unit);

      if (highlighted) {
        const points = contours.flat();
        const margin = 6 * unit;
        const left0 = (points.length ? Math.min(...points.map((p) => p[0])) : cx - 5 * unit) - margin;
        const right0 = (points.length ? Math.max(...points.map((p) => p[0])) : cx + 5 * unit) + margin;
        const top = (points.length ? Math.min(...points.map((p) => p[1])) : cy - 5 * unit) - margin;
        const bottom = (points.length ? Math.max(...points.map((p) => p[1])) : cy + 5 * unit) + margin;
        ctx.strokeStyle = "#ffe066";
        ctx.lineWidth = Math.max(2, 2.4 * unit);
        for (const shift of shifts) {
          const left = left0 + shift;
          const right = right0 + shift;
          if (right < 0 || left >= width) continue;
          ctx.strokeRect(left, top, right - left, bottom - top);
        }
      }

      drawLabel(ctx, `#${hole.index}`, cx, cy, width, height, unit, "#8ae6ff");
    }
    templateCanvas.hidden = false;
  }

  function scrollPaneTo(container, imgEl, cx, cy, imgWidth, imgHeight) {
    if (imgEl.hidden || !imgWidth || !imgHeight) return;
    const minZoom = Math.min(1, Math.max(zoom ?? activeFitScale(), 0.45));
    if ((zoom ?? activeFitScale()) < minZoom) {
      zoom = minZoom;
      sizeImages();
    }
    const scale = zoom ?? activeFitScale();
    const displayW = Math.max(1, Math.floor(imgEl.naturalWidth * scale));
    const displayH = Math.max(1, Math.floor(imgEl.naturalHeight * scale));
    const targetX = (cx / imgWidth) * displayW - container.clientWidth / 2;
    const targetY = (cy / imgHeight) * displayH - container.clientHeight / 2;
    suppressSyncUntil = performance.now() + 650;
    container.scrollTo({
      left: Math.max(0, targetX),
      top: Math.max(0, targetY),
      behavior: "smooth",
    });
  }

  function renderCompareTable() {
    compareHead.replaceChildren();
    compareBody.replaceChildren();

    if (viewMode === "current") {
      compareDrawer.hidden = true;
      return;
    }

    if (viewMode === "template") {
      if (!templateDetail?.holes?.length) {
        compareDrawer.hidden = true;
        return;
      }
      compareDrawer.hidden = false;
      compareDrawerTitle.textContent = `模板「${templateDetail.name}」分割孔洞明细`;
      compareDrawerSummary.textContent = `共 ${templateDetail.holes.length} 孔 · 点击行定位`;
      const headRow = document.createElement("tr");
      for (const label of ["孔号", "状态", "中心坐标 (px)", "分割面积 (px²)", "置信度"]) {
        const th = document.createElement("th");
        th.textContent = label;
        headRow.appendChild(th);
      }
      compareHead.appendChild(headRow);
      for (const hole of templateDetail.holes) {
        const key = `t:${hole.index}`;
        const tr = document.createElement("tr");
        if (selectedCompareKey === key) tr.classList.add("selected");
        const cells = [
          `#${hole.index}`,
          null,
          `(${Math.round(hole.center[0])}, ${Math.round(hole.center[1])})`,
          `${Math.round(hole.area)}`,
          `${(hole.score * 100).toFixed(1)}%`,
        ];
        cells.forEach((value, i) => {
          const td = document.createElement("td");
          if (i === 1) {
            const badge = document.createElement("span");
            badge.className = "compare-badge template";
            badge.textContent = "模板基准";
            td.appendChild(badge);
          } else {
            td.textContent = value;
          }
          tr.appendChild(td);
        });
        tr.addEventListener("click", () => {
          selectedCompareKey = key;
          renderCompareTable();
          drawTemplateOverlay();
          scrollPaneTo(templateScroll, templateImage, hole.center[0], hole.center[1],
            templateDetail.width, templateDetail.height);
        });
        compareBody.appendChild(tr);
      }
      return;
    }

    // Compare mode
    const findings = result?.pipe_id === pipeId ? (result.findings || []) : [];
    if (!findings.length) {
      compareDrawer.hidden = false;
      compareDrawerTitle.textContent = "模板与本次孔洞对比";
      compareDrawerSummary.textContent = result?.status === "review"
        ? `本次待复核：${result.reason || ""}`
        : "暂无本次分割对比数据";
      return;
    }

    compareDrawer.hidden = false;
    const okCount = findings.filter((f) => f.kind === "ok").length;
    const defectCount = findings.length - okCount;
    compareDrawerTitle.textContent = "模板与本次孔洞逐孔对比";
    compareDrawerSummary.textContent = `合格 ${okCount} · 异常 ${defectCount} · 点击行同步定位`;

    const headRow = document.createElement("tr");
    for (const label of ["孔号", "判定", "模板面积", "本次面积 (偏差)", "形状重合", "位置偏差", "置信度"]) {
      const th = document.createElement("th");
      th.textContent = label;
      headRow.appendChild(th);
    }
    compareHead.appendChild(headRow);

    findings.forEach((finding, idx) => {
      const key = `f:${idx}`;
      const tr = document.createElement("tr");
      if (selectedCompareKey === key) tr.classList.add("selected");
      const ok = finding.kind === "ok";
      const holeLabel = finding.template_index ? `#${finding.template_index}` : (finding.kind === "extra" ? "新增" : `#${idx + 1}`);
      const refArea = Number.isFinite(finding.reference_area) ? `${Math.round(finding.reference_area)} px²` : "—";
      let curArea = "—";
      if (Number.isFinite(finding.area)) {
        const diff = Number.isFinite(finding.area_diff_pct)
          ? ` (${finding.area_diff_pct >= 0 ? "+" : ""}${finding.area_diff_pct.toFixed(1)}%)`
          : "";
        curArea = `${Math.round(finding.area)} px²${diff}`;
      }
      const iouText = Number.isFinite(finding.shape_iou) ? `${(finding.shape_iou * 100).toFixed(1)}%` : "—";
      const posText = Number.isFinite(finding.position_diff_pct) ? `${finding.position_diff_pct.toFixed(2)}%` : "—";
      const scoreText = Number.isFinite(finding.score) ? `${(finding.score * 100).toFixed(1)}%` : "—";

      const cells = [holeLabel, null, refArea, curArea, iouText, posText, scoreText];
      cells.forEach((value, i) => {
        const td = document.createElement("td");
        if (i === 1) {
          const badge = document.createElement("span");
          badge.className = `compare-badge ${ok ? "ok" : "defect"}`;
          badge.textContent = findingNames[finding.kind] || finding.kind;
          td.appendChild(badge);
        } else {
          td.textContent = value;
        }
        tr.appendChild(td);
      });
      tr.addEventListener("click", () => {
        selectedCompareKey = key;
        renderCompareTable();
        drawOverlay();
        drawTemplateOverlay();
        if (finding.center && result?.width && result?.height) {
          scrollPaneTo(scroll, image, finding.center[0], finding.center[1], result.width, result.height);
        }
        if (templateDetail && finding.template_index) {
          const thole = templateDetail.holes.find((h) => h.index === finding.template_index);
          if (thole) {
            const flipped = isTemplateFlipped();
            const tx = flipped ? templateDetail.width - thole.center[0] : thole.center[0];
            const ty = flipped ? templateDetail.height - thole.center[1] : thole.center[1];
            scrollPaneTo(templateScroll, templateImage, tx, ty, templateDetail.width, templateDetail.height);
          }
        }
      });
      compareBody.appendChild(tr);
    });
  }

  async function ensureTemplateLoaded(force = false) {
    const id = currentTemplateId();
    if (!id) {
      templateDetail = null;
      templateLoadedId = "";
      templateImage.hidden = true;
      templateCanvas.hidden = true;
      templatePlaceholder.hidden = false;
      templatePlaceholder.querySelector("strong").textContent = "未选择模板";
      templatePlaceholder.querySelector("p").textContent = "请先录入或在右侧选择一个检测模板。";
      updateViewerHeader();
      renderCompareTable();
      updateControls();
      return;
    }

    if (!force && templateDetail?.id === id && !templateImageError) {
      updateViewerHeader();
      drawTemplateOverlay();
      renderCompareTable();
      sizeImages();
      updateControls();
      return;
    }

    templateLoadingId = id;
    templateImageError = false;
    if (templateLoadedId !== id) {
      templateImage.hidden = true;
      templateCanvas.hidden = true;
      templatePlaceholder.hidden = false;
      templatePlaceholder.querySelector("strong").textContent = "正在加载模板";
      templatePlaceholder.querySelector("p").textContent = "";
    }

    try {
      let detail = force ? null : templateCache.get(id);
      if (!detail) {
        const data = await api(`/templates/${encodeURIComponent(id)}`);
        detail = data.template;
        templateCache.set(id, detail);
      }
      if (templateLoadingId !== id) return;
      templateDetail = detail;
      updateViewerHeader();
      renderCompareTable();
      if (detail.surface_image && detail.image_url) {
        const url = new URL(detail.image_url, window.location.href);
        url.searchParams.set("id", id);
        if (templateLoadedId !== id || templateImage.hidden) {
          templateLoadedId = id;
          templateImage.src = url.href;
        } else {
          drawTemplateOverlay();
          sizeImages();
        }
      } else {
        templateLoadedId = id;
        templateImage.hidden = true;
        templateCanvas.hidden = true;
        templatePlaceholder.hidden = false;
        templatePlaceholder.querySelector("strong").textContent = "该模板未保存展开原图";
        templatePlaceholder.querySelector("p").textContent = `模板「${detail.name}」包含 ${detail.hole_count} 个孔洞基准，可在下方查看孔洞明细。`;
      }
    } catch (err) {
      if (templateLoadingId !== id) return;
      templateDetail = null;
      templateImage.hidden = true;
      templateCanvas.hidden = true;
      templatePlaceholder.hidden = false;
      templatePlaceholder.querySelector("strong").textContent = "模板读取失败";
      templatePlaceholder.querySelector("p").textContent = err.message;
    } finally {
      updateControls();
    }
  }

  function setViewMode(nextMode) {
    if (nextMode !== "current" && !settings?.active_template) return;
    viewMode = nextMode;
    selectedCompareKey = "";
    viewerStage.dataset.mode = viewMode;
    templatePane.hidden = viewMode === "current";
    currentPane.hidden = viewMode === "template";
    currentPaneBar.hidden = viewMode !== "compare";
    zoom = null;
    updateViewerHeader();
    updateControls();
    if (viewMode !== "current") {
      void ensureTemplateLoaded();
    } else {
      renderCompareTable();
    }
    requestAnimationFrame(() => {
      sizeImages();
      drawOverlay();
      drawTemplateOverlay();
    });
  }

  async function watchResult() {
    request?.abort();
    if (!pipeId) return;
    const controller = new AbortController();
    request = controller;
    const query = new URLSearchParams({ pipe: pipeId, wait: "1" });
    try {
      do {
        const data = await api(`/result?${query}`, undefined, controller.signal);
        if (request !== controller) return;
        result = data.result;
        showStatus();
        updateViewerHeader();
        updateControls();
        drawOverlay();
        renderCompareTable();
        if (viewMode === "compare") void ensureTemplateLoaded();
      } while (result?.status === "pending");
    } catch (err) {
      if (err.name !== "AbortError" && request === controller) {
        error = err.message;
        showStatus();
      }
    }
  }

  async function change(path, body, label = "") {
    busy = true;
    busyLabel = label;
    error = "";
    updateControls();
    showStatus();
    try {
      const data = await api(path, body);
      showSettings(data.state, data.mode);
      return true;
    } catch (err) {
      if (settings) showSettings(settings);
      error = err.message;
      return false;
    } finally {
      busy = false;
      busyLabel = "";
      updateControls();
      showStatus();
    }
  }

  function showCapture(capture) {
    if (!capture?.pipe_id || !capture.url) return;
    const stamp = capture.captured_at || "";
    if (stamp && stamp < capturedAt) return;
    const changed = pipeId !== capture.pipe_id;
    if (!changed && !retryImage) return;
    pipeId = capture.pipe_id;
    capturedAt = stamp;
    captureDims = { width: capture.width, height: capture.height };
    retryImage = false;
    image.hidden = true;
    placeholder.hidden = false;
    placeholder.querySelector("strong").textContent = "正在加载展开图";
    placeholder.querySelector("p").textContent = pipeId;
    if (changed) {
      result = settings?.enabled ? { pipe_id: pipeId, status: "pending" } : null;
      error = "";
      form.hidden = true;
      form.reset();
      selectedCompareKey = "";
      if (viewMode === "current") {
        zoom = null;
        scroll.scrollTo(0, 0);
      }
    }
    updateViewerHeader();
    const url = new URL(capture.url, window.location.href);
    url.searchParams.set("pipe", pipeId);
    image.src = url.href;
    updateControls();
    showStatus();
    drawOverlay();
    renderCompareTable();
    if (changed) void watchResult();
  }

  async function watchCaptures() {
    for (;;) {
      try {
        const query = new URLSearchParams({ after: pipeId });
        const data = await readJson(`/api/unwrapped/wait?${query}`);
        showCapture(data.result);
      } catch {
        await new Promise((resolve) => setTimeout(resolve, 1500));
      }
    }
  }

  async function pollCaptureState() {
    try {
      const { state } = await readJson("/api/state");
      if (state.mode && state.mode !== captureMode) {
        captureMode = state.mode;
        updateLineState();
      }
      showCapture(state.latest_unwrapped);
      // A failed capture can have a verdict even when it produced no panorama.
      const attempt = state.save_pipe_id;
      if (settings?.enabled && attempt && attempt !== pipeId && attempt !== lastChecked &&
          ["raw_saving", "raw_saved", "completed", "failed"].includes(state.save_phase)) {
        const displayed = pipeId;
        const data = await api(`/result?${new URLSearchParams({ pipe: attempt })}`);
        if (displayed === pipeId && data.result?.status === "error") {
          lastChecked = attempt;
          request?.abort();
          result = data.result;
          showStatus();
          drawOverlay();
        }
      }
    } catch {
      // The notification request also brings in new panoramas.
    } finally {
      setTimeout(pollCaptureState, 1500);
    }
  }

  function syncScroll(source, target) {
    if (viewMode !== "compare" || syncingScroll || performance.now() < suppressSyncUntil) return;
    syncingScroll = true;
    const maxSrcY = Math.max(1, source.scrollHeight - source.clientHeight);
    const maxDstY = Math.max(1, target.scrollHeight - target.clientHeight);
    target.scrollTop = (source.scrollTop / maxSrcY) * maxDstY;
    requestAnimationFrame(() => { syncingScroll = false; });
  }

  scroll.addEventListener("scroll", () => syncScroll(scroll, templateScroll), { passive: true });
  templateScroll.addEventListener("scroll", () => syncScroll(templateScroll, scroll), { passive: true });

  image.addEventListener("load", () => {
    image.hidden = false;
    placeholder.hidden = true;
    sizeImages();
    updateControls();
    drawOverlay();
  });
  image.addEventListener("error", () => {
    retryImage = true;
    placeholder.querySelector("strong").textContent = "展开图读取失败";
    placeholder.querySelector("p").textContent = "正在重新获取当前批次。";
  });

  templateImage.addEventListener("load", () => {
    templateImage.hidden = false;
    templatePlaceholder.hidden = true;
    templateImageError = false;
    sizeImages();
    updateControls();
    drawTemplateOverlay();
  });
  templateImage.addEventListener("error", () => {
    templateImageError = true;
    templateImage.hidden = true;
    templateCanvas.hidden = true;
    templatePlaceholder.hidden = false;
    templatePlaceholder.querySelector("strong").textContent = "模板图像读取失败";
    templatePlaceholder.querySelector("p").textContent = "未找到对应的模板展开图文件。";
    updateControls();
  });

  const resizeObserver = new ResizeObserver(sizeImages);
  resizeObserver.observe(scroll);
  resizeObserver.observe(templateScroll);

  for (const button of modeButtons) {
    button.addEventListener("click", () => setViewMode(button.dataset.viewMode));
  }
  for (const button of zoomButtons) {
    button.addEventListener("click", () => {
      const action = button.dataset.zoom;
      const scale = zoom ?? activeFitScale();
      if (action === "fit") zoom = null;
      else if (action === "actual") zoom = 1;
      else zoom = Math.min(4, Math.max(0.02, scale * (action === "in" ? 1.35 : 1 / 1.35)));
      sizeImages();
    });
  }

  showRefOverlay.addEventListener("change", drawOverlay);
  showCurrentRefOverlay.addEventListener("change", drawOverlay);
  templateFollowFlip.addEventListener("change", drawTemplateOverlay);

  select.addEventListener("change", async () => {
    deleteConfirm.hidden = true;
    if (await change("/config", { active_template: select.value })) {
      void watchResult();
      if (viewMode !== "current") void ensureTemplateLoaded();
    }
  });
  viewTemplateBtn.addEventListener("click", () => setViewMode("template"));
  compareTemplateBtn.addEventListener("click", () => setViewMode("compare"));
  deleteTemplateBtn.addEventListener("click", () => {
    const active = settings?.templates?.find((t) => t.id === settings.active_template);
    if (!active) return;
    deleteConfirmText.textContent = `确认删除模板「${active.name}」（${active.pipe_id}，${active.hole_count} 孔）？删除后不可恢复。`;
    deleteConfirm.hidden = false;
  });
  cancelDeleteBtn.addEventListener("click", () => { deleteConfirm.hidden = true; });
  confirmDeleteBtn.addEventListener("click", async () => {
    const targetId = settings?.active_template;
    if (!targetId || busy) return;
    deleteConfirm.hidden = true;
    if (await change("/templates/delete", { template_id: targetId }, "正在删除模板")) {
      templateCache.delete(targetId);
      if (templateDetail?.id === targetId) {
        templateDetail = null;
        templateLoadedId = "";
      }
      if (!settings?.active_template) {
        setViewMode("current");
      } else if (viewMode !== "current") {
        void ensureTemplateLoaded(true);
      }
      void watchResult();
    }
  });

  backend.addEventListener("change", () => change("/config", { backend: backend.value }));
  toggle.addEventListener("click", () => {
    const nextEnabled = !settings.enabled;
    const label = nextEnabled ? "正在启动触发采集与流水线" : "正在停止流水线检测";
    void change("/enabled", { enabled: nextEnabled }, label);
  });
  record.addEventListener("click", () => {
    deleteConfirm.hidden = true;
    form.hidden = false;
    form.elements.namedItem("name").focus();
  });
  byId("pipeCancelTemplate").addEventListener("click", () => { form.hidden = true; });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (busy || !pipeId) return;
    const name = form.elements.namedItem("name").value;
    if (await change("/templates", { name, pipe_id: pipeId }, "正在分割并录入模板")) {
      form.reset();
      form.hidden = true;
      templateCache.clear();
      void watchResult();
      if (viewMode !== "current") void ensureTemplateLoaded(true);
    }
  });
  limits.addEventListener("submit", (event) => {
    event.preventDefault();
    const values = Object.fromEntries(Array.from(new FormData(limits), ([key, value]) =>
      [key, Number(value) / (key === "shape_iou" ? 100 : 1)]));
    void change("/config", { tolerances: values });
  });

  api().then((data) => {
    showSettings(data.state, data.mode);
    showStatus();
  }).catch((err) => {
    error = err.message;
    showStatus();
  });
  void watchCaptures();
  void pollCaptureState();
})();

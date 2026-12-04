(() => {
  "use strict";

  const root = document.getElementById("inspectionView");
  if (!root) return;

  const byId = (id) => document.getElementById(id);
  const workspace = byId("inspectionWorkspace");
  const inspectionTabDot = byId("inspectionTabDot");

  // History panel controls
  const historyPanel = byId("pipeHistoryPanel");
  const historyCount = byId("pipeHistoryCount");
  const historyRefreshBtn = byId("pipeHistoryRefreshBtn");
  const historyCollapseBtn = byId("pipeHistoryCollapseBtn");
  const historyExpandBtn = byId("pipeHistoryExpandBtn");
  const historyModeBadge = byId("pipeHistoryModeBadge");
  const historyReturnLiveBtn = byId("pipeHistoryReturnLiveBtn");
  const historyPassCount = byId("pipeHistoryPassCount");
  const historyFailCount = byId("pipeHistoryFailCount");
  const historyMismatchCount = byId("pipeHistoryMismatchCount");
  const historyReviewCount = byId("pipeHistoryReviewCount");
  const historyErrorCount = byId("pipeHistoryErrorCount");
  const historyFilterButtons = root.querySelectorAll("[data-history-status]");
  const historySearchInput = byId("pipeHistorySearch");
  const historyBatchBtn = byId("pipeHistoryBatchBtn");
  const historyBatchBar = byId("pipeHistoryBatchBar");
  const historySelectAll = byId("pipeHistorySelectAll");
  const historySelectedCount = byId("pipeHistorySelectedCount");
  const historyBatchDeleteBtn = byId("pipeHistoryBatchDeleteBtn");
  const historyBatchCancelBtn = byId("pipeHistoryBatchCancelBtn");
  const historyDeleteConfirm = byId("pipeHistoryDeleteConfirm");
  const historyDeleteConfirmText = byId("pipeHistoryDeleteConfirmText");
  const historyConfirmDeleteBtn = byId("pipeHistoryConfirmDeleteBtn");
  const historyCancelDeleteBtn = byId("pipeHistoryCancelDeleteBtn");
  const historyListEl = byId("pipeHistoryList");

  // History review banner controls
  const historyBanner = byId("pipeHistoryBanner");
  const historyBannerText = byId("pipeHistoryBannerText");
  const historyBannerMeta = byId("pipeHistoryBannerMeta");
  const historyPrevBtn = byId("pipeHistoryPrevBtn");
  const historyNextBtn = byId("pipeHistoryNextBtn");
  const historyOpenFolderBtn = byId("pipeHistoryOpenFolderBtn");
  const historyDeleteBtn = byId("pipeHistoryDeleteBtn");
  const historyBackToLiveBtn = byId("pipeHistoryBackToLiveBtn");
  const historyBannerDeleteConfirm = byId("pipeHistoryBannerDeleteConfirm");
  const historyBannerDeleteText = byId("pipeHistoryBannerDeleteText");
  const historyBannerConfirmDeleteBtn = byId("pipeHistoryBannerConfirmDeleteBtn");
  const historyBannerCancelDeleteBtn = byId("pipeHistoryBannerCancelDeleteBtn");

  // Verdict & Settings controls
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
  const verdictAction = byId("pipeVerdictAction");
  const verdictActionText = byId("pipeVerdictActionText");
  const verdictActionNote = byId("pipeVerdictActionNote");
  const verdictSourceBadge = byId("pipeVerdictSourceBadge");
  const lineState = byId("pipeLineState");
  const outputPathEl = byId("pipeOutputPath");
  const chooseOutputBtn = byId("pipeChooseOutputBtn");
  const openOutputBtn = byId("pipeOpenOutputBtn");

  // Viewer controls
  const viewerTitle = byId("inspectionViewerTitle");
  const imageMeta = byId("pipeImageMeta");
  const viewerStage = byId("pipeViewerStage");
  const currentTabBtn = byId("pipeCurrentTabBtn");
  const modeButtons = root.querySelectorAll("[data-view-mode]");
  const zoomButtons = root.querySelectorAll("[data-zoom]");

  const currentPane = byId("currentPane");
  const currentPaneBar = byId("currentPaneBar");
  const currentPaneTitle = byId("currentPaneTitle");
  const currentPaneMeta = byId("currentPaneMeta");
  const scroll = byId("pipeImageScroll");
  const image = byId("pipeUnwrappedImage");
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
    review: "待复核",
    missing: "漏孔",
    extra: "多孔",
    shifted: "孔位偏移",
    size: "面积异常",
    shape: "形状异常",
  };
  const reviewSuspectNames = {
    extra: "疑似多孔",
    shifted: "疑似偏移",
    size: "疑似面积异常",
    shape: "疑似形状异常",
    ambiguous: "候选冲突",
    ambiguous_ref: "冲突孔位",
    out_of_range: "超出范围",
    unaligned: "已检出",
  };
  function findingLabel(finding) {
    if (!finding) return "";
    if (finding.kind === "review") {
      return reviewSuspectNames[finding.suspect_kind] || findingNames.review;
    }
    return findingNames[finding.kind] || finding.kind;
  }
  function isReferenceOnlyFinding(finding) {
    return Boolean(
      finding && (
        finding.kind === "missing" ||
        (finding.kind === "review" && (
          finding.suspect_kind === "ambiguous_ref" ||
          (finding.suspect_kind === "out_of_range" && !Number.isFinite(finding.area))
        ))
      ),
    );
  }
  const statusLabels = {
    pending: "正在检测",
    template: "已录入样管",
    pass: "通过",
    fail: "不通过",
    mismatch: "模板不匹配",
    review: "待复核",
    error: "检测失败",
  };
  const historyPillLabels = {
    pass: "通过",
    fail: "不通过",
    mismatch: "未匹配",
    review: "待复核",
    error: "失败",
  };
  function fallbackActionFor(kind, errText = "") {
    if (kind === "fail") {
      return "隔离该根钢管，在「模板对比」视图中人工核验异常孔位，确认后按不合格品处理。";
    }
    if (kind === "mismatch") {
      return "拦停该根钢管，确认是否混入其他型号或换产未切换模板；如为未录入的新管型，请先停止流水线并「录入当前样管」。";
    }
    if (kind === "review") {
      return "请结合「模板对比」视图与孔洞明细人工复核该根钢管，确认无异常后再放行。";
    }
    if (kind === "error") {
      const text = String(errText || "");
      if (text.includes("连接") || text.includes("离线") || text.toLowerCase().includes("fetch")) {
        return "请检查本地控制台与推理服务进程是否正常运行，恢复连接后点击刷新或重新检测。";
      }
      return "请查看上方报错详情及运行日志，排查相机采集与推理服务状态后重试。";
    }
    return "";
  }
  const backendLabels = {
    cpu: "CPU",
    gpu: "GPU · ONNX",
    tensorrt: "TensorRT",
  };

  const COLLAPSE_STORAGE_KEY = "pipeInspection.historyCollapsed.v1";
  const HISTORY_AUTO_REFRESH_MS = 4000;

  // Pipeline & Live state
  let settings = null;
  let captureMode = "idle";
  let livePipeId = "";
  let liveCapturedAt = "";
  let liveCaptureUrl = "";
  let liveCaptureDims = null;
  let liveRetryImage = false;
  let liveResult = null;
  let liveWatchController = null;
  let latestServerPipeId = "";
  let latestServerCapturedAt = "";
  let dismissedLivePipeId = "";
  let dismissedLiveCapturedAt = "";
  let initialServerStateSynced = false;
  let lastSeenSaveAttempt = "";
  let liveResetToken = 0;
  let lastCheckedAttempt = "";
  let lastCompletedSaveKey = "";
  let lastHistorySyncedKey = "";
  let lastOutputPath = "";

  // History browser & review state
  let historyMode = false;
  let selectedHistoryId = "";
  let historyRecord = null;
  let historyLoading = false;
  let historyDetailError = "";
  let historyDetailController = null;
  let historyListController = null;
  let historyRequestIsForeground = false;
  let historyItems = [];
  let historyCounts = { pass: 0, fail: 0, mismatch: 0, review: 0, error: 0 };
  let latestMismatchStreak = 0;
  let latestMismatchFolders = new Set();
  let historyTotal = 0;
  let historyFiltered = 0;
  let historyStatusFilter = "";
  let historySearchQuery = "";
  let historySearchTimer = null;
  let historyListError = "";
  let historyLoadedOnce = false;
  let lastHistorySignature = "";
  let historyBatchMode = false;
  let selectedBatchIds = new Set();
  let pendingDeleteFolders = [];
  let pendingDeleteSource = ""; // "panel" | "banner"
  let historyDeleting = false;
  let historyCollapsed = (() => {
    try { return localStorage.getItem(COLLAPSE_STORAGE_KEY) === "1"; }
    catch { return false; }
  })();

  // Viewer & template state
  let zoom = null;
  let zoomMode = "fit"; // "fit" | "actual" | "custom"
  let busy = false;
  let busyLabel = "";
  let error = "";
  let viewMode = "current"; // "current" | "template" | "compare"
  let templateCache = new Map();
  let templateDetail = null;
  let templateLoadingId = "";
  let templateLoadedId = "";
  let templateImageError = false;
  let selectedCompareKey = "";
  let syncingScroll = false;
  let suppressSyncUntil = 0;
  let imageLoadToken = 0;

  function activePipeId() {
    return historyMode ? (historyRecord?.pipe_id || selectedHistoryId) : livePipeId;
  }

  function activeResult() {
    return historyMode ? (historyRecord?.result || null) : liveResult;
  }

  function activeDims() {
    const res = activeResult();
    if (historyMode) {
      if (res?.width && res?.height) return { width: res.width, height: res.height };
      if (!image.hidden && image.naturalWidth && image.naturalHeight) {
        return { width: image.naturalWidth, height: image.naturalHeight };
      }
      return null;
    }
    if (liveCaptureDims?.width && liveCaptureDims?.height) return liveCaptureDims;
    if (res?.width && res?.height) return { width: res.width, height: res.height };
    return null;
  }

  function formatTimestamp(iso, compact = false) {
    if (!iso) return "—";
    const cleaned = String(iso).replace("T", " ").replace(/\.\d+$/, "");
    if (compact && cleaned.length >= 19) return cleaned.slice(5, 19);
    return cleaned;
  }

  function notifyToast(title, message, type = "success") {
    if (window.consoleBus?.showToast) {
      window.consoleBus.showToast(title, message, type);
    }
  }

  async function readJson(path, options) {
    const response = await fetch(path, options);
    let data = {};
    try { data = await response.json(); } catch { data = {}; }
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

  function templateExists(templateId) {
    return Boolean(templateId && settings?.templates?.some((t) => t.id === templateId));
  }

  function missingCompareTemplateName() {
    const res = activeResult();
    if (viewMode === "compare" && res?.template_id && !templateExists(res.template_id)) {
      return res.template_name || res.template_id;
    }
    return "";
  }

  function currentTemplateId() {
    if (!settings) return "";
    const res = activeResult();
    if (viewMode === "compare" && res?.template_id) {
      return templateExists(res.template_id) ? res.template_id : "";
    }
    if (settings.active_template) return settings.active_template;
    if (res?.template_id && templateExists(res.template_id)) return res.template_id;
    return "";
  }

  function canOpenTemplateMode() {
    return Boolean(settings?.active_template || (activeResult()?.template_id && templateExists(activeResult().template_id)));
  }

  function canOpenCompareMode() {
    const res = activeResult();
    if (res?.template_id) return true; // Even if deleted, compare mode shows honest deleted notice + findings table.
    return Boolean(settings?.active_template);
  }

  function hasReferenceContours() {
    const res = activeResult();
    const pid = activePipeId();
    return Boolean(res?.pipe_id === pid &&
      (res.findings || []).some((f) => f.reference_contours?.length || f.kind === "missing"));
  }

  function isTemplateFlipped() {
    const res = activeResult();
    return viewMode === "compare" && Boolean(res?.alignment?.flipped) && templateFollowFlip.checked;
  }

  function applyHistoryCollapsed() {
    workspace.classList.toggle("history-collapsed", historyCollapsed);
    historyExpandBtn.hidden = !historyCollapsed;
    try { localStorage.setItem(COLLAPSE_STORAGE_KEY, historyCollapsed ? "1" : "0"); }
    catch { /* ignore storage errors */ }
    requestAnimationFrame(() => {
      sizeImages();
      drawOverlay();
      drawTemplateOverlay();
    });
  }

  function updateLineState() {
    if (!settings) return;
    let text = "流水线已停止";
    let warn = false;
    if (settings.enabled) {
      if (captureMode === "acquisition") {
        text = "运行中 · 等待触发";
      } else {
        text = "运行中 · 采集未启";
        warn = true;
      }
    } else if (captureMode === "acquisition") {
      text = "已停止 · 外部采集中";
    }
    lineState.textContent = text;
    lineState.dataset.enabled = String(settings.enabled);
    lineState.dataset.warn = String(warn);
    if (inspectionTabDot) inspectionTabDot.hidden = !settings.enabled;
  }

  function updateHistoryBanner() {
    historyModeBadge.dataset.mode = historyMode ? "history" : "live";
    historyModeBadge.textContent = historyMode ? "历史回看" : "实时跟踪";
    historyReturnLiveBtn.hidden = !historyMode;
    historyReturnLiveBtn.textContent = "返回实时检测";

    historyBanner.hidden = !historyMode;
    verdictSourceBadge.hidden = !historyMode;
    if (!historyMode) return;

    const pid = activePipeId();
    const res = historyRecord?.result;
    const summaryItem = historyItems.find((item) => item.folder_name === selectedHistoryId);
    historyBannerText.textContent = pid || selectedHistoryId;

    const metaParts = [];
    const captured = historyRecord?.captured_at || summaryItem?.captured_at;
    if (captured) metaParts.push(formatTimestamp(captured));
    const tname = res?.template_name || summaryItem?.template_name;
    if (tname) metaParts.push(`模板「${tname}」`);
    const bname = res?.backend || summaryItem?.backend;
    if (bname) metaParts.push(backendLabels[bname] || bname);
    historyBannerMeta.textContent = metaParts.join(" · ");

    const idx = historyItems.findIndex((item) => item.folder_name === selectedHistoryId);
    historyPrevBtn.disabled = idx <= 0;
    historyNextBtn.disabled = idx < 0 || idx >= historyItems.length - 1;
    historyOpenFolderBtn.disabled = !selectedHistoryId || historyDeleting;
    historyDeleteBtn.disabled = !selectedHistoryId || historyDeleting;
    historyBackToLiveBtn.textContent = "返回实时检测";
  }

  function updateControls() {
    const locked = !settings || settings.enabled || busy || settings?.recording;
    const hasTemplate = Boolean(settings?.active_template);
    const hasCurrentImage = !image.hidden;
    const hasTemplateImg = !templateImage.hidden;
    const canZoom = (viewMode === "current" && hasCurrentImage) ||
      (viewMode === "template" && hasTemplateImg) ||
      (viewMode === "compare" && (hasCurrentImage || hasTemplateImg));
    const res = activeResult();

    select.disabled = backend.disabled = locked;
    viewTemplateBtn.disabled = !canOpenTemplateMode() || busy;
    compareTemplateBtn.disabled = !canOpenCompareMode() || busy;
    compareTemplateBtn.textContent = historyMode ? "对比历史" : "对比本次";
    deleteTemplateBtn.disabled = locked || !hasTemplate;
    confirmDeleteBtn.disabled = locked || !hasTemplate;
    cancelDeleteBtn.disabled = busy;
    if (locked || !hasTemplate) deleteConfirm.hidden = true;

    for (const control of limits.elements) control.disabled = locked;
    for (const control of form.elements) control.disabled = locked || historyMode || !hasCurrentImage;
    for (const button of zoomButtons) button.disabled = !canZoom;
    if (currentTabBtn) currentTabBtn.textContent = historyMode ? "历史检测" : "本次检测";

    for (const button of modeButtons) {
      const mode = button.dataset.viewMode;
      if (mode === "template") button.disabled = !canOpenTemplateMode();
      else if (mode === "compare") button.disabled = !canOpenCompareMode();
      else button.disabled = false;
      button.classList.toggle("active", mode === viewMode);
      button.setAttribute("aria-selected", String(mode === viewMode));
    }

    record.disabled = locked || historyMode || !livePipeId || !hasCurrentImage;
    record.title = historyMode ? "历史回看模式下不可录入样管，请先返回实时检测" : "";
    if (historyMode) form.hidden = true;

    toggle.disabled = !hasTemplate || busy || Boolean(settings?.recording);
    toggle.textContent = settings?.enabled ? "停止流水线检测" : "开启流水线检测";
    toggle.setAttribute("aria-pressed", String(Boolean(settings?.enabled)));

    currentRefToggleWrap.hidden = viewMode !== "current" || !hasReferenceContours();
    templateFlipWrap.hidden = viewMode !== "compare" || !res?.alignment?.flipped;
    updateLineState();
    updateHistoryBanner();
  }

  function updateViewerHeader() {
    const pid = activePipeId();
    const res = activeResult();
    const dims = activeDims();
    const tmplId = currentTemplateId();
    const tmplSummary = settings?.templates?.find((t) => t.id === tmplId);
    const missingTmpl = missingCompareTemplateName();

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
      viewerTitle.textContent = historyMode ? "模板与历史记录对比" : "模板与本次分割对比";
      let tmplLabel = "未选择模板";
      if (templateDetail) tmplLabel = `模板「${templateDetail.name}」(${templateDetail.hole_count} 孔)`;
      else if (tmplSummary) tmplLabel = `模板「${tmplSummary.name}」(${tmplSummary.hole_count} 孔)`;
      else if (missingTmpl) tmplLabel = `原模板「${missingTmpl}」(已删除)`;
      const prefix = historyMode ? "历史" : "本次";
      const curLabel = pid ? `${prefix} ${pid}${res?.hole_count != null ? ` (${res.hole_count} 孔)` : ""}` : "暂无展开图";
      imageMeta.textContent = `${tmplLabel}  ⇄  ${curLabel}`;
    } else {
      viewerTitle.textContent = historyMode ? "历史检测展开图" : "钢管展开图";
      const parts = [];
      if (pid) parts.push(pid);
      if (dims) parts.push(`${dims.width} × ${dims.height}`);
      if (historyMode && historyRecord?.captured_at) parts.push(formatTimestamp(historyRecord.captured_at));
      imageMeta.textContent = parts.join(" · ");
    }

    if (templateDetail) {
      templatePaneTitle.textContent = `模板「${templateDetail.name}」`;
      templatePaneMeta.textContent = `${templateDetail.pipe_id} · ${templateDetail.hole_count} 孔`;
    } else if (tmplSummary) {
      templatePaneTitle.textContent = `模板「${tmplSummary.name}」`;
      templatePaneMeta.textContent = `${tmplSummary.pipe_id} · ${tmplSummary.hole_count} 孔`;
    } else if (missingTmpl) {
      templatePaneTitle.textContent = `原模板「${missingTmpl}」`;
      templatePaneMeta.textContent = "模板已删除";
    } else {
      templatePaneTitle.textContent = "模板分割";
      templatePaneMeta.textContent = "";
    }

    templatePaneTitle.title = templatePaneTitle.textContent;
    templatePaneMeta.title = templatePaneMeta.textContent;

    currentPaneTitle.textContent = historyMode ? "历史分割" : "本次分割";
    const verdictTag = res?.pipe_id === pid && statusLabels[res.status] ? ` · ${statusLabels[res.status]}` : "";
    currentPaneMeta.textContent = pid ? `${pid}${verdictTag}` : "等待采图";
    currentPaneMeta.title = currentPaneMeta.textContent;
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
    if ((viewMode === "template" && !canOpenTemplateMode()) || (viewMode === "compare" && !canOpenCompareMode())) {
      setViewMode("current");
    } else {
      updateViewerHeader();
      updateControls();
      if (viewMode !== "current") void ensureTemplateLoaded();
    }
  }

  function showStatus() {
    const pid = activePipeId();
    const res = activeResult();
    const activeErr = historyMode ? historyDetailError : (error || settings?.error);
    const kind = activeErr ? "error" : res?.status || "";
    status.dataset.status = kind;

    let title = statusLabels[kind];
    let detail = activeErr || "";

    if (historyMode && historyLoading) {
      status.dataset.status = "";
      title = "正在读取历史记录";
      detail = selectedHistoryId;
    } else if (!detail && res) {
      const counts = new Map();
      for (const finding of res.findings || []) {
        const label = findingLabel(finding);
        counts.set(label, (counts.get(label) || 0) + 1);
      }
      const found = Array.from(counts, ([label, count]) => `${label} ${count}`).join(" · ");
      const timing = Number.isFinite(res.after_last_frame_ms)
        ? `末帧至判定 ${Math.round(res.after_last_frame_ms)} ms`
        : (Number.isFinite(res.inspection_ms) ? `检测耗时 ${Math.round(res.inspection_ms)} ms` : "");
      const pose = res.alignment;
      const transform = Number.isFinite(pose?.rotation_deg) && Number.isFinite(pose?.axial_pct)
        ? `${pose.flipped ? "掉头" : "同向"}，转角 ${pose.rotation_deg.toFixed(1)}°，轴移 ${pose.axial_pct.toFixed(2)}%`
        : "";
      const timeTag = historyMode && historyRecord?.captured_at ? formatTimestamp(historyRecord.captured_at) : "";
      const tmplTag = res.template_name ? `模板 ${res.template_name}` : "";
      const offImage = res.pipe_id && res.pipe_id !== pid ? res.pipe_id : "";
      detail = [timeTag, offImage, tmplTag, found, res.reason, transform, timing].filter(Boolean).join(" · ");
    }

    if (!title && busy) title = busyLabel || "正在更新检测设置";
    if (!title && settings) {
      title = settings.enabled ? "等待下一根钢管" : "等待检测";
      if (!settings.templates.length) detail = "先采集一根合格样管，再录入模板。";
    }
    verdict.textContent = title || "正在读取检测设置";
    verdictDetail.textContent = detail;
    verdictDetail.hidden = !detail;

    const showAction =
      !(historyMode && historyLoading) &&
      (kind === "fail" || kind === "mismatch" || kind === "review" || kind === "error");
    if (showAction) {
      const actionMsg = (!activeErr && res?.action)
        ? String(res.action).trim()
        : fallbackActionFor(kind, activeErr || res?.reason);
      verdictActionText.textContent = actionMsg;
      const inLatestStreak =
        kind === "mismatch" &&
        latestMismatchStreak >= 2 &&
        (!historyMode || latestMismatchFolders.has(selectedHistoryId));
      if (inLatestStreak) {
        verdictActionNote.textContent = `提示：近期连续 ${latestMismatchStreak} 根未匹配，疑似已换产但未切换检测模板。`;
        verdictActionNote.hidden = false;
      } else {
        verdictActionNote.textContent = "";
        verdictActionNote.hidden = true;
      }
      verdictAction.hidden = !actionMsg;
    } else {
      verdictActionText.textContent = "";
      verdictActionNote.textContent = "";
      verdictActionNote.hidden = true;
      verdictAction.hidden = true;
    }
  }

  function fitScaleFor(container, imgEl) {
    if (imgEl.hidden || !imgEl.naturalWidth || !imgEl.naturalHeight) return null;
    if (container.clientWidth < 20 || container.clientHeight < 20) return null;
    const w = Math.max(40, container.clientWidth - 24);
    const h = Math.max(40, container.clientHeight - 24);
    return Math.min(w / imgEl.naturalWidth, h / imgEl.naturalHeight, 1);
  }

  function fitWidthScaleFor(container, imgEl) {
    if (imgEl.hidden || !imgEl.naturalWidth || !imgEl.naturalHeight) return null;
    if (container.clientWidth < 20 || container.clientHeight < 20) return null;
    const rawInnerW = Math.max(40, container.clientWidth - 24);
    const fillRatio = 0.86;
    const rawScale = Math.min((rawInnerW * fillRatio) / imgEl.naturalWidth, 1);
    const needsVScroll = imgEl.naturalHeight * rawScale > Math.max(40, container.clientHeight - 24);
    const hasVScroll = container.offsetWidth > 0 && (container.offsetWidth - container.clientWidth) >= 4;
    const innerW = Math.max(40, rawInnerW - (needsVScroll && !hasVScroll ? 17 : 0));
    return Math.min((innerW * fillRatio) / imgEl.naturalWidth, 1);
  }

  function activeScaleFor(scaleFn) {
    const scales = [];
    if (viewMode !== "template") {
      const s = scaleFn(scroll, image);
      if (s !== null) scales.push(s);
    }
    if (viewMode !== "current") {
      const s = scaleFn(templateScroll, templateImage);
      if (s !== null) scales.push(s);
    }
    return scales.length ? Math.min(...scales) : 1;
  }

  function activeFitScale() {
    return activeScaleFor(fitScaleFor);
  }

  function activeWidthScale() {
    return activeScaleFor(fitWidthScaleFor);
  }

  function currentScale() {
    if (zoomMode === "custom" && Number.isFinite(zoom)) return zoom;
    if (zoomMode === "actual") return activeWidthScale();
    return activeFitScale();
  }

  function sizeImages() {
    if (root.hidden) return;
    const scale = currentScale();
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
    const res = activeResult();
    const pid = activePipeId();
    const { width, height, findings } = res || {};
    canvas.hidden = true;
    if (res?.pipe_id !== pid || image.hidden || !findings?.length ||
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
    const drawOrder = findings.map((_, idx) => idx).sort((a, b) => {
      const rank = (index) => {
        if (selectedCompareKey === `f:${index}`) return 3;
        const k = findings[index].kind;
        if (k === "ok") return 0;
        if (k === "review") return 1;
        return 2;
      };
      return rank(a) - rank(b) || a - b;
    });

    for (const idx of drawOrder) {
      const finding = findings[idx];
      const [cx, cy] = finding.center;
      const ok = finding.kind === "ok";
      const review = finding.kind === "review";
      const unaligned = review && finding.suspect_kind === "unaligned";
      const mismatchHole = unaligned && res?.status === "mismatch";
      const refOnly = isReferenceOnlyFinding(finding);
      const key = `f:${idx}`;
      const highlighted = selectedCompareKey === key;

      if (drawRef && !refOnly && finding.reference_contours?.length && finding.reference_center) {
        const [rx] = finding.reference_center;
        const refContours = unwrapContours(finding.reference_contours, rx, width);
        ctx.lineWidth = Math.max(1.5, (highlighted ? 2.4 : 1.5) * unit);
        drawPolygons(ctx, refContours, shifts, "#4dd4ff", "#4dd4ff20", true, unit);
      }

      const contours = unwrapContours(finding.contours, cx, width);
      const points = contours.flat();
      ctx.lineWidth = Math.max(1.5, (highlighted ? 2.6 : 1.6) * unit);
      if (!refOnly) {
        const stroke = ok ? "#60f2a7" : (mismatchHole ? "#9d94ff" : (review ? "#efc36c" : "#ff555f"));
        const fill = ok ? "#19ba7060" : (mismatchHole ? "#9d94ff38" : (review ? "#efc36c38" : "#ff555f40"));
        drawPolygons(ctx, contours, shifts, stroke, fill, false, unit);
      } else if (review) {
        drawPolygons(ctx, contours, shifts, "#efc36c", "#efc36c1c", true, unit);
      }

      if ((!ok && !unaligned) || highlighted) {
        const margin = (highlighted ? 6 : 3) * unit;
        const left0 = (points.length ? Math.min(...points.map((p) => p[0])) : cx - 5 * unit) - margin;
        const right0 = (points.length ? Math.max(...points.map((p) => p[0])) : cx + 5 * unit) + margin;
        const top = (points.length ? Math.min(...points.map((p) => p[1])) : cy - 5 * unit) - margin;
        const bottom = (points.length ? Math.max(...points.map((p) => p[1])) : cy + 5 * unit) + margin;
        ctx.strokeStyle = highlighted ? "#ffe066" : (mismatchHole ? "#9d94ff" : (review ? "#efc36c" : "#ff555f"));
        ctx.lineWidth = Math.max(1.8, (highlighted ? 2.4 : 1.6) * unit);
        for (const shift of shifts) {
          const left = left0 + shift;
          const right = right0 + shift;
          if (right < 0 || left >= width) continue;
          if (refOnly) ctx.setLineDash([4 * unit, 3 * unit]);
          ctx.strokeRect(left, top, right - left, bottom - top);
          ctx.setLineDash([]);
        }
      }

      const indexPrefix = finding.template_index ? `#${finding.template_index}` : "";
      if (unaligned) {
        const confTag = finding.low_confidence && Number.isFinite(finding.score)
          ? ` ${(finding.score * 100).toFixed(0)}%`
          : "";
        drawLabel(ctx, `#${idx + 1}${confTag}`, cx, cy, width, height, unit, mismatchHole ? "#c7c1ff" : "#f6d58f");
      } else if (review) {
        const confTag = finding.low_confidence && Number.isFinite(finding.score)
          ? `${(finding.score * 100).toFixed(1)}%`
          : "";
        const label = [indexPrefix, findingLabel(finding), confTag].filter(Boolean).join(" ");
        drawLabel(ctx, label, cx, cy, width, height, unit, "#f6d58f");
      } else if (!ok) {
        const label = [indexPrefix, findingLabel(finding)].filter(Boolean).join(" ");
        drawLabel(ctx, label, cx, cy, width, height, unit, "#ff878e");
      } else if ((viewMode === "compare" || res?.status === "review" || res?.status === "mismatch") && indexPrefix) {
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
    const res = activeResult();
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
          res?.findings?.[Number(selectedCompareKey.slice(2))]?.template_index === hole.index);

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
    const cur = currentScale();
    const minZoom = Math.min(1, Math.max(cur, 0.45));
    if (zoomMode !== "actual" && cur < minZoom) {
      zoomMode = "custom";
      zoom = minZoom;
      sizeImages();
    }
    const scale = currentScale();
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

  function renderCompareTable(autoOpen = false) {
    compareHead.replaceChildren();
    compareBody.replaceChildren();

    if (viewMode === "template") {
      if (!templateDetail?.holes?.length) {
        compareDrawer.hidden = true;
        return;
      }
      compareDrawer.hidden = false;
      if (autoOpen) compareDrawer.open = true;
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

    const res = activeResult();
    const pid = activePipeId();
    const findings = res?.pipe_id === pid ? (res.findings || []) : [];

    const isMismatch = res?.status === "mismatch";
    const okCount = findings.filter((f) => f.kind === "ok").length;
    const unalignedCount = isMismatch
      ? findings.filter((f) => f.kind === "review" && f.suspect_kind === "unaligned").length
      : 0;
    const reviewCount = findings.filter((f) => f.kind === "review").length - unalignedCount;
    const defectCount = findings.length - okCount - reviewCount - unalignedCount;
    const summaryCounts = (reviewCount > 0 || unalignedCount > 0)
      ? [
          okCount > 0 ? `合格 ${okCount}` : "",
          unalignedCount > 0 ? `未匹配已检出 ${unalignedCount}` : "",
          reviewCount > 0 ? `待复核 ${reviewCount}` : "",
          defectCount > 0 ? `异常 ${defectCount}` : "",
        ].filter(Boolean).join(" · ")
      : `合格 ${okCount} · 异常 ${defectCount}`;

    if (viewMode === "current") {
      if (!findings.length) {
        compareDrawer.hidden = true;
        compareDrawer.open = false;
        return;
      }
      compareDrawer.hidden = false;
      if (autoOpen) {
        compareDrawer.open = res?.status === "review" || isMismatch || (historyMode && defectCount > 0);
      }
      compareDrawerTitle.textContent = historyMode ? "历史检测孔洞明细" : "本次检测孔洞明细";
      compareDrawerSummary.textContent = `${summaryCounts} · 点击行定位`;
    } else {
      // Compare mode
      if (!findings.length) {
        compareDrawer.hidden = false;
        if (autoOpen) compareDrawer.open = true;
        compareDrawerTitle.textContent = historyMode ? "模板与历史孔洞对比" : "模板与本次孔洞对比";
        if (res?.status === "review" || isMismatch) {
          const legacyHint = res.hole_count > 0 ? "（该旧记录未保存分割轮廓）" : "";
          const prefix = isMismatch ? "模板不匹配" : "待复核";
          compareDrawerSummary.textContent = `${prefix}：${res.reason || ""}${legacyHint}`;
        } else {
          compareDrawerSummary.textContent = res?.status === "error"
            ? `检测失败：${res.reason || ""}`
            : "暂无分割对比数据";
        }
        return;
      }
      compareDrawer.hidden = false;
      if (autoOpen) compareDrawer.open = true;
      compareDrawerTitle.textContent = historyMode ? "模板与历史孔洞逐孔对比" : "模板与本次孔洞逐孔对比";
      compareDrawerSummary.textContent = `${summaryCounts} · 点击行同步定位`;
    }

    const headRow = document.createElement("tr");
    for (const label of ["孔号", "判定", "模板面积", "检出面积 (偏差)", "形状重合", "位置偏差", "置信度"]) {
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
      const review = finding.kind === "review";
      const holeLabel = finding.template_index
        ? `#${finding.template_index}`
        : (finding.kind === "extra" || finding.suspect_kind === "extra"
          ? "新增"
          : (finding.suspect_kind === "ambiguous" ? "冲突" : `#${idx + 1}`));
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
          const mismatchBadge = isMismatch && review && finding.suspect_kind === "unaligned";
          badge.className = `compare-badge ${ok ? "ok" : (mismatchBadge ? "mismatch" : (review ? "review" : "defect"))}`;
          badge.textContent = findingLabel(finding);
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
        if (finding.center && res?.width && res?.height) {
          scrollPaneTo(scroll, image, finding.center[0], finding.center[1], res.width, res.height);
        }
        if (viewMode === "compare" && templateDetail && finding.template_index) {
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
    const missingTmpl = missingCompareTemplateName();
    if (!id) {
      templateDetail = null;
      templateLoadedId = "";
      templateImage.hidden = true;
      templateCanvas.hidden = true;
      templatePlaceholder.hidden = false;
      if (missingTmpl) {
        templatePlaceholder.querySelector("strong").textContent = `原模板「${missingTmpl}」已被删除`;
        templatePlaceholder.querySelector("p").textContent = "该历史记录对应的原模板图像已不存在；仍可在右侧与下方查看检测结果及孔洞明细。";
      } else {
        templatePlaceholder.querySelector("strong").textContent = "未选择模板";
        templatePlaceholder.querySelector("p").textContent = "请先录入或在右侧选择一个检测模板。";
      }
      updateViewerHeader();
      renderCompareTable();
      updateControls();
      return;
    }

    if (!force && templateDetail?.id === id && !templateImageError) {
      updateViewerHeader();
      if (templateDetail.surface_image && templateImage.complete && templateImage.naturalWidth) {
        templateImage.hidden = false;
        templatePlaceholder.hidden = true;
      }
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
          if (templateImage.src === url.href && templateImage.complete && templateImage.naturalWidth) {
            templateImage.hidden = false;
            templatePlaceholder.hidden = true;
            sizeImages();
            drawTemplateOverlay();
          } else {
            templateImage.src = url.href;
          }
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
    if (nextMode === "template" && !canOpenTemplateMode()) return;
    if (nextMode === "compare" && !canOpenCompareMode()) return;
    viewMode = nextMode;
    selectedCompareKey = "";
    viewerStage.dataset.mode = viewMode;
    templatePane.hidden = viewMode === "current";
    currentPane.hidden = viewMode === "template";
    currentPaneBar.hidden = viewMode !== "compare";
    zoomMode = "fit";
    zoom = null;
    updateViewerHeader();
    updateControls();
    if (viewMode !== "current") {
      void ensureTemplateLoaded();
      renderCompareTable(true);
    } else {
      renderCompareTable(true);
    }
    requestAnimationFrame(() => {
      sizeImages();
      drawOverlay();
      drawTemplateOverlay();
    });
  }

  function loadDisplayImage(url, loadingText, subText) {
    const token = ++imageLoadToken;
    image.dataset.loadToken = String(token);
    canvas.hidden = true;
    if (!url) {
      image.hidden = true;
      image.removeAttribute("src");
      placeholder.hidden = false;
      placeholder.querySelector("strong").textContent = loadingText;
      placeholder.querySelector("p").textContent = subText || "";
      updateControls();
      return;
    }
    const absoluteUrl = new URL(url, window.location.href).href;
    if (image.src === absoluteUrl && image.complete && image.naturalWidth > 0) {
      image.hidden = false;
      placeholder.hidden = true;
      sizeImages();
      updateControls();
      drawOverlay();
      return;
    }
    image.hidden = true;
    placeholder.hidden = false;
    placeholder.querySelector("strong").textContent = loadingText;
    placeholder.querySelector("p").textContent = subText || "";
    image.src = absoluteUrl;
    updateControls();
  }

  function renderCurrentSurface() {
    selectedCompareKey = "";
    if (historyMode) {
      if (historyLoading) {
        loadDisplayImage("", "正在读取历史检测记录", selectedHistoryId);
      } else if (historyDetailError) {
        loadDisplayImage("", "历史检测记录读取失败", historyDetailError);
      } else if (historyRecord) {
        if (historyRecord.has_image && historyRecord.image_url) {
          loadDisplayImage(historyRecord.image_url, "正在加载历史展开图", historyRecord.pipe_id);
        } else {
          loadDisplayImage(
            "",
            "该历史记录无展开图",
            historyRecord.result?.reason || "该批次未生成可显示的展开图。",
          );
        }
      }
    } else {
      if (livePipeId && liveCaptureUrl) {
        const url = new URL(liveCaptureUrl, window.location.href);
        url.searchParams.set("pipe", livePipeId);
        loadDisplayImage(url.href, "正在加载展开图", livePipeId);
      } else {
        loadDisplayImage(
          "",
          "暂无展开图",
          "点击“开启流水线检测”将自动启动四路触发采集并更新展开图，也可点击左侧历史记录查看过往结果。",
        );
      }
    }
    if (viewMode === "current") {
      zoomMode = "fit";
      zoom = null;
      scroll.scrollTo(0, 0);
    }
    updateViewerHeader();
    showStatus();
    renderCompareTable(true);
    updateControls();
    if (viewMode !== "current") void ensureTemplateLoaded();
  }

  // ---------- History Panel Logic ----------

  function computeHistorySignature(total, filtered, counts, streak, items) {
    return JSON.stringify([
      total,
      filtered,
      counts.pass || 0,
      counts.fail || 0,
      counts.mismatch || 0,
      counts.review || 0,
      counts.error || 0,
      streak || 0,
      items.map((it) => [
        it.folder_name,
        it.pipe_id,
        it.status,
        it.template_name,
        it.matched_template_name || "",
        it.hole_count,
        it.review_count || 0,
        it.defect_count || 0,
        Boolean(it.has_image),
        it.reason,
        it.captured_at,
        it.inspected_at,
      ]),
    ]);
  }

  function updateBatchControls() {
    historyBatchBtn.setAttribute("aria-pressed", String(historyBatchMode));
    historyBatchBtn.disabled = historyDeleting || (historyTotal === 0 && !historyBatchMode);
    historyBatchBar.hidden = !historyBatchMode;
    if (!historyBatchMode) return;
    const visibleIds = historyItems.map((it) => it.folder_name);
    const visibleSelected = visibleIds.filter((id) => selectedBatchIds.has(id)).length;
    const totalSelected = selectedBatchIds.size;
    historySelectedCount.textContent = `已选 ${totalSelected} 条`;
    historySelectAll.disabled = !visibleIds.length || historyDeleting;
    historySelectAll.checked = visibleIds.length > 0 && visibleSelected === visibleIds.length;
    historySelectAll.indeterminate = visibleSelected > 0 && visibleSelected < visibleIds.length;
    historyBatchDeleteBtn.disabled = totalSelected === 0 || historyDeleting;
    historyBatchCancelBtn.disabled = historyDeleting;
  }

  function closeHistoryDeleteConfirm() {
    pendingDeleteFolders = [];
    pendingDeleteSource = "";
    historyDeleteConfirm.hidden = true;
    historyBannerDeleteConfirm.hidden = true;
  }

  function setHistoryBatchMode(enabled) {
    historyBatchMode = Boolean(enabled);
    if (!historyBatchMode) {
      selectedBatchIds.clear();
      if (pendingDeleteSource === "panel") closeHistoryDeleteConfirm();
    }
    updateBatchControls();
    renderHistoryList();
  }

  function buildDeleteConfirmMessage(folderNames) {
    const idSet = new Set(folderNames);
    const pipeIds = new Set(folderNames);
    for (const item of historyItems) {
      if (idSet.has(item.folder_name) && item.pipe_id) pipeIds.add(item.pipe_id);
    }
    if (historyRecord && idSet.has(historyRecord.folder_name) && historyRecord.pipe_id) {
      pipeIds.add(historyRecord.pipe_id);
    }
    const touchesTemplate = Boolean(
      settings?.templates?.some((t) => pipeIds.has(t.pipe_id)),
    );
    const templateNote = touchesTemplate ? "（已录入的模板不受影响）" : "";
    if (folderNames.length === 1) {
      const target = folderNames[0];
      const item = historyItems.find((it) => it.folder_name === target);
      const label = item?.pipe_id || (historyRecord?.folder_name === target ? historyRecord.pipe_id : target);
      return `确认删除历史记录「${label}」？将同时删除该批次目录及图像文件，删除后不可恢复。${templateNote}`;
    }
    return `确认删除已选的 ${folderNames.length} 条历史记录？将同时删除对应批次目录及图像文件，删除后不可恢复。${templateNote}`;
  }

  function promptDeleteHistory(folderNames, source = "panel") {
    const names = Array.from(new Set((folderNames || []).filter(Boolean)));
    if (!names.length || historyDeleting) return;
    pendingDeleteFolders = names;
    pendingDeleteSource = source;
    const message = buildDeleteConfirmMessage(names);
    if (source === "banner") {
      historyDeleteConfirm.hidden = true;
      historyBannerDeleteText.textContent = message;
      historyBannerDeleteConfirm.hidden = false;
      historyBannerConfirmDeleteBtn.disabled = false;
      historyBannerCancelDeleteBtn.disabled = false;
    } else {
      historyBannerDeleteConfirm.hidden = true;
      historyDeleteConfirmText.textContent = message;
      historyDeleteConfirm.hidden = false;
      historyConfirmDeleteBtn.disabled = false;
      historyCancelDeleteBtn.disabled = false;
    }
  }

  async function executeDeleteHistory() {
    if (historyDeleting || !pendingDeleteFolders.length) return;
    const targets = [...pendingDeleteFolders];
    historyDeleting = true;
    historyConfirmDeleteBtn.disabled = true;
    historyCancelDeleteBtn.disabled = true;
    historyBannerConfirmDeleteBtn.disabled = true;
    historyBannerCancelDeleteBtn.disabled = true;
    updateBatchControls();
    updateHistoryBanner();

    const targetSet = new Set(targets);
    let nextFolderToView = "";
    const deletingCurrent = historyMode && targetSet.has(selectedHistoryId);
    if (deletingCurrent) {
      const curIdx = historyItems.findIndex((it) => it.folder_name === selectedHistoryId);
      const remaining = historyItems.filter((it) => !targetSet.has(it.folder_name));
      if (remaining.length) {
        const after = curIdx >= 0
          ? historyItems.slice(curIdx + 1).find((it) => !targetSet.has(it.folder_name))
          : null;
        const before = curIdx > 0
          ? [...historyItems.slice(0, curIdx)].reverse().find((it) => !targetSet.has(it.folder_name))
          : null;
        nextFolderToView = (after || before || remaining[0]).folder_name;
      }
    }

    try {
      const body = targets.length === 1
        ? { folder_name: targets[0] }
        : { folder_names: targets };
      const data = await api("/history/delete", body);
      const deleted = Array.isArray(data.deleted) ? data.deleted : [];
      const failed = Array.isArray(data.failed) ? data.failed : [];
      const deletedSet = new Set(deleted.map((d) => d.folder_name));
      for (const name of deletedSet) selectedBatchIds.delete(name);
      closeHistoryDeleteConfirm();

      if (failed.length && deleted.length) {
        notifyToast(
          "部分历史记录已删除",
          `已删除 ${deleted.length} 条，${failed.length} 条失败：${failed[0].error}`,
          "warn",
        );
      } else if (deleted.length === 1) {
        notifyToast("已删除历史记录", deleted[0].pipe_id || deleted[0].folder_name, "success");
      } else if (deleted.length > 1) {
        notifyToast("已删除历史记录", `共删除 ${deleted.length} 条记录及批次目录。`, "success");
      }

      lastHistorySignature = "";
      await refreshHistory({ silent: true, forceRender: true });
      if (historyBatchMode && historyTotal === 0) {
        historyBatchMode = false;
        selectedBatchIds.clear();
        updateBatchControls();
      }
      if (deletingCurrent && deletedSet.has(selectedHistoryId)) {
        if (nextFolderToView && historyItems.some((it) => it.folder_name === nextFolderToView)) {
          void selectHistoryRecord(nextFolderToView);
        } else {
          exitHistoryMode();
        }
      }
    } catch (err) {
      notifyToast("删除历史记录失败", err.message, "error");
    } finally {
      historyDeleting = false;
      historyConfirmDeleteBtn.disabled = false;
      historyCancelDeleteBtn.disabled = false;
      historyBannerConfirmDeleteBtn.disabled = false;
      historyBannerCancelDeleteBtn.disabled = false;
      updateBatchControls();
      updateHistoryBanner();
    }
  }

  function createTrashIconSvg() {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "1.8");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", "M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6M10 11v6M14 11v6");
    svg.appendChild(path);
    return svg;
  }

  function renderHistoryList() {
    const prevScrollTop = historyListEl.scrollTop;
    historyPassCount.textContent = String(historyCounts.pass || 0);
    historyFailCount.textContent = String(historyCounts.fail || 0);
    if (historyMismatchCount) historyMismatchCount.textContent = String(historyCounts.mismatch || 0);
    historyReviewCount.textContent = String(historyCounts.review || 0);
    historyErrorCount.textContent = String(historyCounts.error || 0);
    historyCount.textContent = historyFiltered !== historyTotal
      ? `${historyFiltered} / ${historyTotal} 条`
      : `${historyTotal} 条`;
    updateBatchControls();

    historyListEl.replaceChildren();
    if (historyListError) {
      const empty = document.createElement("div");
      empty.className = "inspection-history-empty";
      empty.textContent = `历史记录加载失败：${historyListError}`;
      historyListEl.appendChild(empty);
      return;
    }

    if (!historyItems.length) {
      const empty = document.createElement("div");
      empty.className = "inspection-history-empty";
      empty.textContent = historyTotal > 0
        ? "当前筛选条件下没有匹配的历史记录。"
        : "暂无已归档的历史检测记录。\n完成流水线检测后会自动显示在此处。";
      historyListEl.appendChild(empty);
      return;
    }

    const fragment = document.createDocumentFragment();
    for (const item of historyItems) {
      const card = document.createElement("div");
      card.className = "history-record-card";
      card.setAttribute("role", "option");
      card.tabIndex = 0;
      card.dataset.folder = item.folder_name;
      card.dataset.status = item.status || "error";

      const isSelected = historyMode && selectedHistoryId === item.folder_name;
      const isLiveLatest = Boolean(livePipeId && item.pipe_id === livePipeId);
      const isChecked = historyBatchMode && selectedBatchIds.has(item.folder_name);
      card.classList.toggle("selected", isSelected);
      card.classList.toggle("live-current", !historyMode && isLiveLatest);
      card.classList.toggle("batch-checked", isChecked);
      card.setAttribute("aria-selected", String(historyBatchMode ? isChecked : isSelected));

      const top = document.createElement("div");
      top.className = "history-card-top";
      if (historyBatchMode) {
        const check = document.createElement("input");
        check.type = "checkbox";
        check.className = "history-card-check";
        check.checked = isChecked;
        check.setAttribute("aria-label", `选择 ${item.pipe_id}`);
        check.addEventListener("click", (event) => {
          event.stopPropagation();
          if (check.checked) selectedBatchIds.add(item.folder_name);
          else selectedBatchIds.delete(item.folder_name);
          card.classList.toggle("batch-checked", check.checked);
          card.setAttribute("aria-selected", String(check.checked));
          updateBatchControls();
        });
        top.appendChild(check);
      }

      const idSpan = document.createElement("span");
      idSpan.className = "history-card-id";
      idSpan.textContent = item.pipe_id;
      idSpan.title = item.pipe_id;

      const topRight = document.createElement("div");
      topRight.className = "history-card-top-right";

      const pill = document.createElement("span");
      const pillClass = historyPillLabels[item.status] ? item.status : "error";
      pill.className = `history-status-pill ${pillClass}`;
      pill.textContent = historyPillLabels[item.status] || statusLabels[item.status] || item.status;
      topRight.appendChild(pill);

      if (!historyBatchMode) {
        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "history-card-delete-btn";
        delBtn.title = `删除 ${item.pipe_id}`;
        delBtn.setAttribute("aria-label", `删除历史记录 ${item.pipe_id}`);
        delBtn.appendChild(createTrashIconSvg());
        delBtn.addEventListener("click", (event) => {
          event.stopPropagation();
          promptDeleteHistory([item.folder_name], "panel");
        });
        topRight.appendChild(delBtn);
      }

      top.append(idSpan, topRight);

      const meta = document.createElement("div");
      meta.className = "history-card-meta";

      const timeSpan = document.createElement("span");
      timeSpan.textContent = formatTimestamp(item.captured_at, true);
      meta.appendChild(timeSpan);

      if (item.template_name) {
        const tmplSpan = document.createElement("span");
        tmplSpan.textContent = `模板 ${item.template_name}`;
        meta.appendChild(tmplSpan);
      }

      if (item.defect_count > 0) {
        const defSpan = document.createElement("span");
        defSpan.className = "history-card-defect";
        defSpan.textContent = `异常 ${item.defect_count}`;
        meta.appendChild(defSpan);
      } else if (Number.isFinite(item.hole_count)) {
        const holeSpan = document.createElement("span");
        holeSpan.textContent = `${item.hole_count} 孔`;
        meta.appendChild(holeSpan);
      }

      if (item.matched_template_name) {
        const matchSpan = document.createElement("span");
        matchSpan.className = "history-card-mismatch";
        matchSpan.textContent = `疑似模板 ${item.matched_template_name}`;
        meta.appendChild(matchSpan);
      }

      if (item.status === "review" && item.review_count > 0 && item.defect_count === 0) {
        const revSpan = document.createElement("span");
        revSpan.className = "history-card-review";
        revSpan.textContent = `复核 ${item.review_count}`;
        meta.appendChild(revSpan);
      }

      if (isLiveLatest) {
        const latestTag = document.createElement("span");
        latestTag.className = "history-card-tag";
        latestTag.textContent = "最新";
        meta.appendChild(latestTag);
      }

      if (!item.has_image) {
        const noImgTag = document.createElement("span");
        noImgTag.className = "history-card-tag muted";
        noImgTag.textContent = "无展开图";
        meta.appendChild(noImgTag);
      }

      card.append(top, meta);

      if (item.status !== "pass" && item.reason) {
        const reasonLine = document.createElement("div");
        reasonLine.className = "history-card-reason";
        reasonLine.textContent = item.reason;
        reasonLine.title = item.reason;
        card.appendChild(reasonLine);
      }

      const activateCard = () => {
        if (historyBatchMode) {
          if (selectedBatchIds.has(item.folder_name)) selectedBatchIds.delete(item.folder_name);
          else selectedBatchIds.add(item.folder_name);
          const nowChecked = selectedBatchIds.has(item.folder_name);
          card.classList.toggle("batch-checked", nowChecked);
          card.setAttribute("aria-selected", String(nowChecked));
          const cb = card.querySelector(".history-card-check");
          if (cb) cb.checked = nowChecked;
          updateBatchControls();
          return;
        }
        void selectHistoryRecord(item.folder_name);
      };

      card.addEventListener("click", activateCard);
      card.addEventListener("keydown", (event) => {
        if (event.target !== card) return;
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          activateCard();
        }
      });
      fragment.appendChild(card);
    }
    historyListEl.appendChild(fragment);
    historyListEl.scrollTop = prevScrollTop;
  }

  async function refreshHistory({ silent = false, background = false, forceRender = false } = {}) {
    if (background && (historyRequestIsForeground || historyDeleting)) return;
    historyListController?.abort();
    const controller = new AbortController();
    historyListController = controller;
    historyRequestIsForeground = !background;
    if (!silent) historyRefreshBtn.classList.add("spinning");

    const params = new URLSearchParams({ limit: "300" });
    if (historyStatusFilter) params.set("status", historyStatusFilter);
    if (historySearchQuery.trim()) params.set("q", historySearchQuery.trim());

    try {
      const data = await api(`/history?${params}`, undefined, controller.signal);
      if (historyListController !== controller) return;
      const nextItems = Array.isArray(data.items) ? data.items : [];
      const nextCounts = data.counts || { pass: 0, fail: 0, mismatch: 0, review: 0, error: 0 };
      const nextTotal = Number(data.total || 0);
      const nextFiltered = Number(data.filtered ?? nextItems.length);
      const nextStreak = Number(data.latest_mismatch_streak || 0);
      const nextStreakFolders = new Set(Array.isArray(data.latest_mismatch_folders) ? data.latest_mismatch_folders : []);
      const signature = computeHistorySignature(nextTotal, nextFiltered, nextCounts, nextStreak, nextItems);
      const changed = signature !== lastHistorySignature || Boolean(historyListError) || !historyLoadedOnce;

      historyItems = nextItems;
      historyCounts = nextCounts;
      historyTotal = nextTotal;
      historyFiltered = nextFiltered;
      latestMismatchStreak = nextStreak;
      latestMismatchFolders = nextStreakFolders;
      historyListError = "";
      historyLoadedOnce = true;
      lastHistorySignature = signature;

      if (!historyStatusFilter && !historySearchQuery.trim() && selectedBatchIds.size) {
        const present = new Set(historyItems.map((it) => it.folder_name));
        for (const id of [...selectedBatchIds]) {
          if (!present.has(id)) selectedBatchIds.delete(id);
        }
      }

      if (changed || forceRender) {
        renderHistoryList();
        updateHistoryBanner();
        if (activeResult()?.status === "mismatch") showStatus();
      }
    } catch (err) {
      if (err.name === "AbortError" || historyListController !== controller) return;
      if (background && historyLoadedOnce) return;
      historyListError = err.message;
      renderHistoryList();
    } finally {
      if (historyListController === controller) {
        historyRequestIsForeground = false;
        historyRefreshBtn.classList.remove("spinning");
      }
    }
  }

  async function selectHistoryRecord(folderName) {
    if (!folderName) return;
    if (pendingDeleteSource === "banner") closeHistoryDeleteConfirm();
    historyDetailController?.abort();
    const controller = new AbortController();
    historyDetailController = controller;

    historyMode = true;
    selectedHistoryId = folderName;
    historyRecord = null;
    historyLoading = true;
    historyDetailError = "";
    renderHistoryList();
    renderCurrentSurface();

    // Scroll selected card into view gently if keyboard navigating
    const selectedEl = historyListEl.querySelector(`.history-record-card.selected`);
    if (selectedEl) selectedEl.scrollIntoView({ block: "nearest" });

    try {
      const data = await api(`/history/${encodeURIComponent(folderName)}`, undefined, controller.signal);
      if (historyDetailController !== controller) return;
      historyRecord = data.record;
      historyLoading = false;
      historyDetailError = "";
      renderCurrentSurface();
    } catch (err) {
      if (err.name === "AbortError" || historyDetailController !== controller) return;
      historyLoading = false;
      historyDetailError = err.message;
      renderCurrentSurface();
    }
  }

  function exitHistoryMode() {
    if (!historyMode) return;
    if (pendingDeleteSource === "banner") closeHistoryDeleteConfirm();
    historyDetailController?.abort();
    historyDetailController = null;
    liveWatchController?.abort();
    liveWatchController = null;
    liveResetToken += 1;

    const serverState = window.consoleBus?.getServerState?.();
    const serverLatest = serverState?.latest_unwrapped;
    const suppressPipeId = livePipeId || latestServerPipeId || serverLatest?.pipe_id || dismissedLivePipeId;
    const suppressStamp = livePipeId
      ? liveCapturedAt
      : (latestServerPipeId
        ? latestServerCapturedAt
        : (serverLatest?.pipe_id ? (serverLatest.captured_at || "") : dismissedLiveCapturedAt));
    const suppressAttempt = lastSeenSaveAttempt || serverState?.save_pipe_id || "";
    if (suppressPipeId) {
      dismissedLivePipeId = suppressPipeId;
      dismissedLiveCapturedAt = suppressStamp;
    }
    if (suppressAttempt) {
      lastCheckedAttempt = suppressAttempt;
    }

    historyMode = false;
    selectedHistoryId = "";
    historyRecord = null;
    historyLoading = false;
    historyDetailError = "";

    livePipeId = "";
    liveCapturedAt = "";
    liveCaptureUrl = "";
    liveCaptureDims = null;
    liveRetryImage = false;
    liveResult = null;
    error = "";

    viewMode = "current";
    selectedCompareKey = "";
    zoomMode = "fit";
    zoom = null;
    templateLoadingId = "";
    viewerStage.dataset.mode = "current";
    templatePane.hidden = true;
    currentPane.hidden = false;
    currentPaneBar.hidden = true;
    templateImage.classList.remove("flipped-view");
    image.parentElement.style.width = "";
    templateImage.parentElement.style.width = "";
    templateScroll.scrollTo(0, 0);
    if (templateDetail && templateDetail.id !== currentTemplateId()) {
      templateDetail = null;
      templateLoadedId = "";
      templateImage.hidden = true;
      templateImage.removeAttribute("src");
      templateCanvas.hidden = true;
    }
    showCurrentRefOverlay.checked = false;
    compareDrawer.open = false;
    compareDrawer.hidden = true;
    compareDrawerTitle.textContent = "孔洞对比明细";
    compareDrawerSummary.textContent = "";
    historyBannerText.textContent = "";
    historyBannerMeta.textContent = "";
    deleteConfirm.hidden = true;
    form.hidden = true;
    form.reset();

    renderHistoryList();
    renderCurrentSurface();
  }

  function stepHistory(delta) {
    if (!historyMode || !historyItems.length) return;
    const idx = historyItems.findIndex((item) => item.folder_name === selectedHistoryId);
    if (idx < 0) return;
    const nextIdx = idx + delta;
    if (nextIdx >= 0 && nextIdx < historyItems.length) {
      void selectHistoryRecord(historyItems[nextIdx].folder_name);
    }
  }

  async function openHistoryFolder() {
    if (!selectedHistoryId) return;
    try {
      const data = await api("/history/open-folder", { folder_name: selectedHistoryId });
      notifyToast("已打开历史记录目录", data.path || selectedHistoryId, "success");
    } catch (err) {
      notifyToast("打开目录失败", err.message, "error");
    }
  }

  // ---------- Live Result & Capture Sync ----------

  async function watchLiveResult({ notifyNew = false } = {}) {
    liveWatchController?.abort();
    if (!livePipeId) return;
    const controller = new AbortController();
    liveWatchController = controller;
    const targetPipe = livePipeId;
    const query = new URLSearchParams({ pipe: targetPipe, wait: "1" });
    let wasPending = false;
    try {
      do {
        const data = await api(`/result?${query}`, undefined, controller.signal);
        if (liveWatchController !== controller) return;
        liveResult = data.result;
        if (liveResult?.status === "pending") wasPending = true;
        if (!historyMode) {
          showStatus();
          updateViewerHeader();
          updateControls();
          drawOverlay();
          renderCompareTable(liveResult?.status === "review" || liveResult?.status === "mismatch");
          if (viewMode === "compare") void ensureTemplateLoaded();
        }
      } while (liveResult?.status === "pending");

      if (liveResult && liveResult.status !== "pending") {
        const syncKey = `${targetPipe}:${liveResult.status}`;
        if (liveResult.status !== "template" &&
            (wasPending || notifyNew || !historyLoadedOnce || lastHistorySyncedKey !== syncKey)) {
          lastHistorySyncedKey = syncKey;
          void refreshHistory({ silent: true });
        }
      }
    } catch (err) {
      if (err.name !== "AbortError" && liveWatchController === controller && !historyMode) {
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
      if (path === "/enabled" && window.consoleBus?.pollStateNow) {
        void window.consoleBus.pollStateNow();
      }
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

  function handleLiveCapture(capture) {
    if (!capture?.pipe_id || !capture.url) return;
    const stamp = capture.captured_at || "";
    if (!initialServerStateSynced && !dismissedLivePipeId && !livePipeId && capture.archive_status !== "pending") {
      latestServerPipeId = capture.pipe_id;
      latestServerCapturedAt = stamp;
      dismissedLivePipeId = capture.pipe_id;
      dismissedLiveCapturedAt = stamp;
      return;
    }
    if (stamp ? (!latestServerCapturedAt || stamp >= latestServerCapturedAt) : !latestServerCapturedAt) {
      latestServerPipeId = capture.pipe_id;
      latestServerCapturedAt = stamp;
    }
    const hadDismissedLive = Boolean(dismissedLivePipeId);
    if (dismissedLivePipeId) {
      if (capture.pipe_id === dismissedLivePipeId) return;
      if (stamp && dismissedLiveCapturedAt && stamp < dismissedLiveCapturedAt) return;
      dismissedLivePipeId = "";
      dismissedLiveCapturedAt = "";
    }
    if (stamp && stamp < liveCapturedAt) return;
    const changed = livePipeId !== capture.pipe_id;
    if (!changed && !liveRetryImage) return;

    const hadPreviousLive = Boolean(livePipeId || hadDismissedLive);
    livePipeId = capture.pipe_id;
    liveCapturedAt = stamp;
    liveCaptureUrl = capture.url;
    liveCaptureDims = { width: capture.width, height: capture.height };
    liveRetryImage = false;

    if (changed) {
      liveResult = settings?.enabled ? { pipe_id: livePipeId, status: "pending" } : null;
      error = "";
      form.hidden = true;
      form.reset();
    }

    if (historyMode) {
      renderHistoryList();
      if (changed) void watchLiveResult({ notifyNew: hadPreviousLive });
      return;
    }

    renderCurrentSurface();
    renderHistoryList();
    if (changed) void watchLiveResult({ notifyNew: hadPreviousLive });
  }

  async function handleConsoleState(serverState) {
    if (!serverState) return;
    if (!initialServerStateSynced) {
      initialServerStateSynced = true;
      const baseline = serverState.latest_unwrapped;
      if (baseline?.pipe_id) {
        const baselineStamp = baseline.captured_at || "";
        if (baselineStamp ? (!latestServerCapturedAt || baselineStamp >= latestServerCapturedAt) : !latestServerCapturedAt) {
          latestServerPipeId = baseline.pipe_id;
          latestServerCapturedAt = baselineStamp;
        }
        if (!livePipeId && !dismissedLivePipeId) {
          dismissedLivePipeId = baseline.pipe_id;
          dismissedLiveCapturedAt = baselineStamp;
        }
      }
      if (serverState.save_pipe_id) {
        lastSeenSaveAttempt = serverState.save_pipe_id;
        if (["raw_saving", "raw_saved", "completed", "failed"].includes(serverState.save_phase)) {
          lastCheckedAttempt = serverState.save_pipe_id;
        }
        if (serverState.save_phase === "completed" || serverState.save_phase === "failed") {
          lastCompletedSaveKey = `${serverState.save_pipe_id}:${serverState.save_phase}`;
        }
      }
    }
    if (serverState.mode && serverState.mode !== captureMode) {
      captureMode = serverState.mode;
      updateLineState();
    }
    if (serverState.output_path && serverState.output_path !== lastOutputPath) {
      const changedDir = Boolean(lastOutputPath);
      lastOutputPath = serverState.output_path;
      if (outputPathEl) {
        outputPathEl.textContent = lastOutputPath;
        outputPathEl.title = lastOutputPath;
      }
      if (changedDir) {
        closeHistoryDeleteConfirm();
        selectedBatchIds.clear();
        if (historyBatchMode) setHistoryBatchMode(false);
        if (historyMode) exitHistoryMode();
        lastHistorySignature = "";
        void refreshHistory({ silent: true, forceRender: true });
      }
    }
    if (serverState.latest_unwrapped) {
      handleLiveCapture(serverState.latest_unwrapped);
    }

    const attempt = serverState.save_pipe_id;
    const phase = serverState.save_phase;
    if (attempt) lastSeenSaveAttempt = attempt;
    if (attempt && (phase === "completed" || phase === "failed")) {
      const saveKey = `${attempt}:${phase}`;
      if (saveKey !== lastCompletedSaveKey) {
        lastCompletedSaveKey = saveKey;
        void refreshHistory({ silent: true });
      }
    }

    // A failed or skipped capture can have a verdict even when it produced no panorama.
    if (settings?.enabled && attempt && attempt !== livePipeId && attempt !== dismissedLivePipeId &&
        attempt !== lastCheckedAttempt &&
        ["raw_saving", "raw_saved", "completed", "failed"].includes(phase)) {
      const displayed = livePipeId;
      const resetToken = liveResetToken;
      try {
        const data = await api(`/result?${new URLSearchParams({ pipe: attempt })}`);
        if (resetToken === liveResetToken && displayed === livePipeId &&
            (data.result?.status === "error" || data.result?.status === "review" || data.result?.status === "mismatch")) {
          lastCheckedAttempt = attempt;
          liveWatchController?.abort();
          liveResult = data.result;
          void refreshHistory({ silent: true });
          if (!historyMode) {
            showStatus();
            drawOverlay();
          }
        }
      } catch {
        // Ignore transient poll errors.
      }
    }
  }

  // ---------- Event Listeners ----------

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
    if (image.dataset.loadToken !== String(imageLoadToken) || !image.getAttribute("src")) return;
    image.hidden = false;
    placeholder.hidden = true;
    sizeImages();
    updateViewerHeader();
    updateControls();
    drawOverlay();
  });
  image.addEventListener("error", () => {
    if (image.dataset.loadToken !== String(imageLoadToken) || !image.getAttribute("src")) return;
    image.hidden = true;
    canvas.hidden = true;
    placeholder.hidden = false;
    if (historyMode) {
      placeholder.querySelector("strong").textContent = "历史展开图读取失败";
      placeholder.querySelector("p").textContent = "该历史记录的 unwrapped.png 无法读取或已移动。";
    } else {
      liveRetryImage = true;
      placeholder.querySelector("strong").textContent = "展开图读取失败";
      placeholder.querySelector("p").textContent = "正在重新获取当前批次。";
    }
    updateControls();
  });

  templateImage.addEventListener("load", () => {
    if (!templateImage.getAttribute("src")) return;
    templateImage.hidden = false;
    templatePlaceholder.hidden = true;
    templateImageError = false;
    sizeImages();
    updateControls();
    drawTemplateOverlay();
  });
  templateImage.addEventListener("error", () => {
    if (!templateImage.getAttribute("src")) return;
    templateImageError = true;
    templateImage.hidden = true;
    templateCanvas.hidden = true;
    templatePlaceholder.hidden = false;
    templatePlaceholder.querySelector("strong").textContent = "模板图像读取失败";
    templatePlaceholder.querySelector("p").textContent = "未找到对应的模板展开图文件。";
    updateControls();
  });

  let resizeRaf = 0;
  const resizeObserver = new ResizeObserver(() => {
    if (resizeRaf) cancelAnimationFrame(resizeRaf);
    resizeRaf = requestAnimationFrame(() => {
      resizeRaf = 0;
      sizeImages();
    });
  });
  resizeObserver.observe(scroll);
  resizeObserver.observe(templateScroll);

  for (const button of modeButtons) {
    button.addEventListener("click", () => setViewMode(button.dataset.viewMode));
  }
  for (const button of zoomButtons) {
    button.addEventListener("click", () => {
      const action = button.dataset.zoom;
      const scale = currentScale();
      if (action === "fit") {
        zoomMode = "fit";
        zoom = null;
      } else if (action === "actual") {
        zoomMode = "actual";
        zoom = null;
        scroll.scrollLeft = 0;
        templateScroll.scrollLeft = 0;
      } else {
        zoomMode = "custom";
        zoom = Math.min(4, Math.max(0.02, scale * (action === "in" ? 1.35 : 1 / 1.35)));
      }
      sizeImages();
    });
  }

  // History panel events
  historyRefreshBtn.addEventListener("click", () => void refreshHistory({ forceRender: true }));
  historyCollapseBtn.addEventListener("click", () => {
    historyCollapsed = true;
    applyHistoryCollapsed();
  });
  historyExpandBtn.addEventListener("click", () => {
    historyCollapsed = false;
    applyHistoryCollapsed();
  });
  historyReturnLiveBtn.addEventListener("click", exitHistoryMode);
  historyBackToLiveBtn.addEventListener("click", exitHistoryMode);
  historyPrevBtn.addEventListener("click", () => stepHistory(-1));
  historyNextBtn.addEventListener("click", () => stepHistory(1));
  historyOpenFolderBtn.addEventListener("click", () => void openHistoryFolder());
  historyDeleteBtn.addEventListener("click", () => {
    if (selectedHistoryId) promptDeleteHistory([selectedHistoryId], "banner");
  });
  historyBatchBtn.addEventListener("click", () => setHistoryBatchMode(!historyBatchMode));
  historyBatchCancelBtn.addEventListener("click", () => setHistoryBatchMode(false));
  historySelectAll.addEventListener("change", () => {
    for (const item of historyItems) {
      if (historySelectAll.checked) selectedBatchIds.add(item.folder_name);
      else selectedBatchIds.delete(item.folder_name);
    }
    renderHistoryList();
  });
  historyBatchDeleteBtn.addEventListener("click", () => {
    promptDeleteHistory([...selectedBatchIds], "panel");
  });
  historyConfirmDeleteBtn.addEventListener("click", () => void executeDeleteHistory());
  historyCancelDeleteBtn.addEventListener("click", closeHistoryDeleteConfirm);
  historyBannerConfirmDeleteBtn.addEventListener("click", () => void executeDeleteHistory());
  historyBannerCancelDeleteBtn.addEventListener("click", closeHistoryDeleteConfirm);

  for (const btn of historyFilterButtons) {
    btn.addEventListener("click", () => {
      historyStatusFilter = btn.dataset.historyStatus || "";
      for (const b of historyFilterButtons) {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      }
      void refreshHistory({ forceRender: true });
    });
  }

  historySearchInput.addEventListener("input", () => {
    historySearchQuery = historySearchInput.value;
    window.clearTimeout(historySearchTimer);
    historySearchTimer = window.setTimeout(() => void refreshHistory({ silent: true, forceRender: true }), 180);
  });

  historyPanel.addEventListener("keydown", (event) => {
    if (event.target === historySearchInput) return;
    if (event.key === "ArrowDown") {
      event.preventDefault();
      if (!historyMode && historyItems.length) void selectHistoryRecord(historyItems[0].folder_name);
      else stepHistory(1);
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      if (historyMode) stepHistory(-1);
    } else if (event.key === "Escape") {
      if (pendingDeleteFolders.length) {
        event.preventDefault();
        closeHistoryDeleteConfirm();
      } else if (historyBatchMode) {
        event.preventDefault();
        setHistoryBatchMode(false);
      } else if (historyMode) {
        event.preventDefault();
        exitHistoryMode();
      }
    }
  });

  // Overlay & Settings events
  showRefOverlay.addEventListener("change", drawOverlay);
  showCurrentRefOverlay.addEventListener("change", drawOverlay);
  templateFollowFlip.addEventListener("change", drawTemplateOverlay);

  select.addEventListener("change", async () => {
    deleteConfirm.hidden = true;
    if (await change("/config", { active_template: select.value })) {
      if (!historyMode) void watchLiveResult();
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
      if (!canOpenTemplateMode() && viewMode === "template") {
        setViewMode("current");
      } else if (viewMode !== "current") {
        void ensureTemplateLoaded(true);
      }
      if (!historyMode) void watchLiveResult();
      void refreshHistory({ silent: true });
    }
  });

  backend.addEventListener("change", () => change("/config", { backend: backend.value }));
  toggle.addEventListener("click", () => {
    const nextEnabled = !settings.enabled;
    const label = nextEnabled ? "正在启动触发采集与流水线" : "正在停止流水线检测";
    void change("/enabled", { enabled: nextEnabled }, label);
  });
  record.addEventListener("click", () => {
    if (historyMode) return;
    deleteConfirm.hidden = true;
    form.hidden = false;
    form.elements.namedItem("name").focus();
  });
  byId("pipeCancelTemplate").addEventListener("click", () => { form.hidden = true; });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (busy || historyMode || !livePipeId) return;
    const name = form.elements.namedItem("name").value;
    if (await change("/templates", { name, pipe_id: livePipeId }, "正在分割并录入模板")) {
      form.reset();
      form.hidden = true;
      templateCache.clear();
      void watchLiveResult();
      void refreshHistory({ silent: true });
      if (viewMode !== "current") void ensureTemplateLoaded(true);
    }
  });
  limits.addEventListener("submit", (event) => {
    event.preventDefault();
    const values = Object.fromEntries(Array.from(new FormData(limits), ([key, value]) =>
      [key, Number(value) / (key === "shape_iou" ? 100 : 1)]));
    void change("/config", { tolerances: values });
  });
  if (chooseOutputBtn) {
    chooseOutputBtn.addEventListener("click", () => {
      void window.consoleBus?.chooseOutputDirectory?.(chooseOutputBtn);
    });
  }
  if (openOutputBtn) {
    openOutputBtn.addEventListener("click", () => {
      void window.consoleBus?.openOutputDirectory?.(openOutputBtn);
    });
  }

  // Console bus events from app.js
  window.addEventListener("console:state", (event) => {
    void handleConsoleState(event.detail);
  });
  window.addEventListener("console:unwrapped", (event) => {
    handleLiveCapture(event.detail);
  });
  window.addEventListener("console:viewchange", (event) => {
    if (event.detail?.view === "inspection") {
      void refreshHistory({ silent: historyLoadedOnce });
      requestAnimationFrame(() => {
        sizeImages();
        drawOverlay();
        drawTemplateOverlay();
      });
    }
  });

  // Initial bootstrap & automatic background sync
  applyHistoryCollapsed();
  api().then((data) => {
    showSettings(data.state, data.mode);
    showStatus();
  }).catch((err) => {
    error = err.message;
    showStatus();
  });
  void refreshHistory({ silent: true });

  window.setInterval(() => {
    if (!root.hidden && !document.hidden) {
      void refreshHistory({ silent: true, background: true });
    }
  }, HISTORY_AUTO_REFRESH_MS);

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && !root.hidden) {
      void refreshHistory({ silent: true, background: true });
    }
  });

  const initialServerState = window.consoleBus?.getServerState?.();
  if (initialServerState) {
    void handleConsoleState(initialServerState);
  }
})();

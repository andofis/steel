"""Local controller between panorama publication and the segmentation service."""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import select
import shutil
import socket
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, urlopen


DEFAULT_URL = "http://127.0.0.1:8766"
BACKEND_TIMEOUTS = {"cpu": 180, "gpu": 30, "tensorrt": 30}
BACKENDS = frozenset(BACKEND_TIMEOUTS)
HISTORY_STATUSES = frozenset({"pass", "fail", "mismatch", "review", "error"})
_DEFECT_LABELS = (
    ("missing", "漏孔"),
    ("extra", "多孔"),
    ("shifted", "孔位偏移"),
    ("size", "面积异常"),
    ("shape", "形状异常"),
)


def _is_legacy_mismatch_reason(reason: str) -> bool:
    return (
        "能一致支持同一对齐位置的孔洞不足" in reason
        or "明显少于模板" in reason
    )


def _infer_reason_code(status: str, reason: str) -> str:
    text = reason or ""
    lower = text.lower()
    if status == "pass":
        return "ok"
    if status == "mismatch":
        if "完全吻合" in text or "更匹配模板" in text:
            return "wrong_template"
        return "template_mismatch"
    if status == "fail":
        return "hole_defect"
    if status == "review":
        if "相位标定" in text:
            return "phase_calibration_mismatch"
        if "仍在检测" in text:
            return "queue_busy"
        if "检测阈值无效" in text:
            return "invalid_tolerances"
        if "数据无效" in text:
            return "invalid_input"
        if "模板孔洞数量不足" in text:
            return "insufficient_template_holes"
        if "孔洞数量不足" in text:
            return "insufficient_holes"
        if "高置信度孔洞不足" in text:
            return "low_confidence_anchors"
        if "无法确定唯一" in text:
            return "ambiguous_pose"
        if "超出允许范围" in text:
            return "pose_out_of_bounds"
        if "对应关系" in text:
            return "ambiguous_match"
        if "未覆盖预期孔洞" in text:
            return "axial_out_of_range"
        if "疑似异常孔洞的置信度不足" in text:
            return "low_confidence_defect"
        if "未匹配孔洞的置信度不足" in text:
            return "low_confidence_extra"
        if _is_legacy_mismatch_reason(text):
            return "template_mismatch"
        return "review_required"
    if status == "error":
        if "推理模型已变更" in text:
            return "model_changed"
        if "展开图生成失败" in text or "未生成可检测的展开图" in text or "原图不完整" in text:
            return "unwrap_failed"
        if "超时" in text or "timeout" in lower:
            return "inference_timeout"
        if "无法连接推理服务" in text or "connection" in lower or "10053" in text or "离线" in text:
            return "inference_connection"
        return "inspection_error"
    return ""


def build_verdict_guidance(result: dict) -> str:
    """Return a concise operator remediation step for any non-pass verdict."""
    status = str(result.get("status") or "")
    if status not in ("fail", "mismatch", "review", "error"):
        return ""
    reason = str(result.get("reason") or "")
    code = str(result.get("reason_code") or "") or _infer_reason_code(status, reason)
    matched_name = str(result.get("matched_template_name") or "").strip()

    if status == "fail":
        findings = result.get("findings") if isinstance(result.get("findings"), list) else []
        counts: dict[str, int] = {}
        for item in findings:
            if not isinstance(item, dict):
                continue
            kind = str(item.get("kind") or "")
            if kind in ("missing", "extra", "shifted", "size", "shape"):
                counts[kind] = counts.get(kind, 0) + 1
        parts = [f"{label} {counts[key]}" for key, label in _DEFECT_LABELS if counts.get(key)]
        has_count_defect = bool(counts.get("missing") or counts.get("extra"))
        has_geom_defect = bool(counts.get("shifted") or counts.get("size") or counts.get("shape"))
        if parts:
            summary = "、".join(parts)
            if has_count_defect and not has_geom_defect:
                advice = (
                    f"隔离该根钢管并对照「模板对比」核验异常孔位（{summary}），"
                    "确认是漏冲/多冲还是异物油污遮挡；若连续出现请排查冲孔设备与来料批次。"
                )
            elif has_geom_defect and not has_count_defect:
                advice = (
                    f"隔离该根钢管并核验异常孔位（{summary}），"
                    "检查工装定位、冲头磨损或管材展开形变；若实物确认合格，可酌情复核孔洞公差。"
                )
            else:
                advice = (
                    f"隔离该根钢管并对照「模板对比」逐孔核验（{summary}），"
                    "排查冲孔设备、异物遮挡及来料批次，确认异常后按不合格品处理。"
                )
        else:
            advice = "隔离该根钢管，在「模板对比」视图中人工核验异常孔位，确认后按不合格品处理。"
        if matched_name:
            advice += f" 另：当前孔位与已录入模板「{matched_name}」完全吻合，请同步核对是否混料或忘切模板。"
        return advice

    if status == "mismatch":
        if code == "wrong_template" and matched_name:
            return (
                f"拦停该根钢管并核对是否混料；当前孔位与模板「{matched_name}」完全吻合。"
                f"如已换产，请停止流水线并在右侧切换为模板「{matched_name}」后继续检测。"
            )
        return (
            "拦停该根钢管，确认是否混入其他型号或换产未切换模板；"
            "如为未录入的新管型，请先停止流水线并「录入当前样管」；"
            "若确认属于当前模板，请排查是否大面积漏孔/错位或孔位偏差公差过严。"
        )

    if status == "review":
        review_guides = {
            "phase_calibration_mismatch": "请停止流水线，使用当前相机相位标定重新采集一根合格样管并录入模板。",
            "queue_busy": "检测排队繁忙导致该批次跳过自动判定；请人工核验展开图，若频繁出现请拉大送管间隔或改用 GPU / TensorRT 推理。",
            "insufficient_template_holes": "当前模板少于 3 个孔洞无法可靠对齐，请核查样管分割结果并重新录入合格模板。",
            "insufficient_holes": "检出孔洞少于 3 个；请排查是否为空管、严重漏冲、光照/曝光异常导致漏检，或送入了少孔型号钢管。",
            "low_confidence_anchors": "高置信度孔洞不足；请检查钢管表面油污、反光、曝光增益及展开清晰度，并对该管人工复判。",
            "ambiguous_pose": "孔位呈对称或近似重复分布，无法唯一确定方向；请人工对照「模板对比」视图确认掉头方向与各孔状态。",
            "pose_out_of_bounds": "孔位已对齐但转角或轴向偏移超出限位；请检查送管定位/光电触发延时，或在「对齐限位与孔洞公差」中适当放宽限位。",
            "ambiguous_match": "预期孔位附近存在多个候选目标；请点击下方孔洞明细放大查看，排查污渍或重影误检后人工确认。",
            "axial_out_of_range": "展开图未完整覆盖预期孔洞的轴向范围；请检查光电触发头尾延时及采集是否截断，并对该管复检。",
            "low_confidence_defect": "存在低置信度疑似异常孔；请点击下方孔洞明细放大查看，排查阴影、反光或边缘毛刺后人工确认。",
            "low_confidence_extra": "存在低置信度未匹配目标；请点击下方孔洞明细放大查看，确认是油污/反光误检还是真实多孔。",
            "invalid_tolerances": "请展开右侧「对齐限位与孔洞公差」，检查并重新保存合法的公差数值。",
            "invalid_input": "检测输入数据异常，请重新采集该根钢管或重新录入模板；如持续出现请检查推理服务输出。",
        }
        return review_guides.get(code, "请结合「模板对比」视图与孔洞明细人工复核该根钢管，确认无异常后再放行。")

    error_guides = {
        "unwrap_failed": "展开图生成失败；请检查报错对应的相机画面、钢管是否跑偏出视野、光源亮度及四路采集完整性，排除后重新送检。",
        "inference_connection": "无法连接推理服务；请确认推理服务容器或进程正在运行且端口可访问，恢复后重新检测。",
        "inference_timeout": "推理请求超时；请检查 GPU/CPU 负载与推理服务状态，必要时重启服务或切换至 TensorRT 后端。",
        "model_changed": "推理模型版本已变更；请停止流水线，重新采集合格样管并录入新模板后再开启检测。",
    }
    return error_guides.get(code, "请查看上方报错详情及运行日志，排查相机采集与推理服务状态后重新检测该根钢管。")


def _normalize_archived_result(data: dict) -> dict:
    """Normalize legacy inspection.json payloads on read without mutating disk files."""
    normalized = dict(data)
    status = str(normalized.get("status") or "error")
    reason = str(normalized.get("reason") or "")
    has_code = bool(normalized.get("reason_code"))
    if status == "review" and not has_code and _is_legacy_mismatch_reason(reason):
        status = "mismatch"
        normalized["status"] = status
        normalized["reason_code"] = "template_mismatch"
    elif not has_code and status in HISTORY_STATUSES:
        normalized["reason_code"] = _infer_reason_code(status, reason)
    if status in ("fail", "mismatch", "review", "error") and not normalized.get("action"):
        normalized["action"] = build_verdict_guidance(normalized)
    return normalized


def _find_matching_template(detection: dict, active_template: dict, other_templates: list[dict], limits: dict) -> dict | None:
    """Pure geometric cross-check against other enrolled templates when active fails or mismatches."""
    if not other_templates:
        return None
    from pipe_alignment import inspect_pipe

    active_phase = active_template.get("phase_calibration_id")
    det_model = detection.get("model_id")
    matches: list[tuple[int, float, dict]] = []
    for candidate in other_templates:
        if candidate.get("id") == active_template.get("id"):
            continue
        if candidate.get("phase_calibration_id") != active_phase:
            continue
        cand_model = candidate.get("model_id")
        if cand_model and det_model and cand_model != det_model:
            continue
        verdict = inspect_pipe(candidate, detection, limits)
        if verdict.get("status") != "pass":
            continue
        align = verdict.get("alignment") or {}
        inliers = int(align.get("inliers") or len(candidate.get("holes") or ()))
        rms = float(align.get("rms_position_pct") if align.get("rms_position_pct") is not None else 999.0)
        matches.append((inliers, rms, candidate))
    if not matches:
        return None
    matches.sort(key=lambda item: (-item[0], item[1]))
    best_inliers, best_rms, best_tpl = matches[0]
    if len(matches) > 1:
        second_inliers, second_rms, _ = matches[1]
        if second_inliers == best_inliers and abs(second_rms - best_rms) <= 0.05:
            return None
    return {
        "id": str(best_tpl["id"]),
        "name": str(best_tpl["name"]),
        "hole_count": len(best_tpl.get("holes") or ()),
        "inliers": best_inliers,
        "rms_position_pct": round(best_rms, 3),
    }
_PIPE_TIMESTAMP_RE = re.compile(r"(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})(?:_(\d{3}))?")
TOLERANCE_LIMITS = {
    "max_rotation_deg": (180, 0, 180),
    "max_axial_pct": (5, 0, 25),
    "position_pct": (0.5, 0.01, 5),
    "size_pct": (35, 0, 100),
    "shape_iou": (0.55, 0, 1),
}


def _tolerances(values):
    if not isinstance(values, dict) or values.keys() - TOLERANCE_LIMITS.keys():
        raise ValueError("检测阈值格式错误")
    result = {}
    for key, (default, low, high) in TOLERANCE_LIMITS.items():
        value = values.get(key, default)
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{key} 必须在 {low} 至 {high} 之间")
        result[key] = float(value)
    return result


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            scratch = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False, allow_nan=False, indent=2)
        scratch.replace(path)
    finally:
        if scratch is not None:
            scratch.unlink(missing_ok=True)


_HTTP_POOL_LOCK = threading.Lock()
_HTTP_CONNS: dict[tuple[str, int], tuple[threading.Lock, list]] = {}
_HTTP_KEEPALIVE_MAX_IDLE = 3.5
_RAW_UNSUPPORTED_URLS: set[str] = set()
_WARMUP_UNSUPPORTED_URLS: set[str] = set()
_MAX_RESPONSE_BYTES = 8 * 1024 * 1024


def _close_conn(conn: http.client.HTTPConnection | None) -> None:
    if conn is not None:
        try:
            conn.close()
        except OSError:
            pass


def _is_connection_stale(conn: http.client.HTTPConnection | None, last_used: float) -> bool:
    if conn is None:
        return True
    if time.monotonic() - last_used >= _HTTP_KEEPALIVE_MAX_IDLE:
        return True
    sock = getattr(conn, "sock", None)
    if sock is not None:
        try:
            readable, _, _ = select.select([sock], [], [], 0.0)
            if readable:
                return True
        except (OSError, ValueError, TypeError):
            return True
    return False


def _http_post_keepalive(url: str, path_with_query: str, body, content_type: str, timeout: float) -> tuple[int, bytes]:
    parsed = urlsplit(url)
    if parsed.scheme != "http" or not parsed.hostname:
        full_url = f"{url.rstrip('/')}{path_with_query}"
        data = bytes(body) if isinstance(body, memoryview) else body
        request = Request(
            full_url,
            data=data,
            headers={"Content-Type": content_type, "Accept": "application/json"},
        )
        try:
            with urlopen(request, timeout=timeout) as response:
                return response.status, response.read(_MAX_RESPONSE_BYTES + 1)
        except HTTPError as exc:
            with exc:
                return exc.code, exc.read(4096)

    host = parsed.hostname
    port = parsed.port or 80
    base_path = parsed.path.rstrip("/")
    target = f"{base_path}{path_with_query}"
    key = (host, port)
    with _HTTP_POOL_LOCK:
        entry = _HTTP_CONNS.get(key)
        if entry is None:
            entry = (threading.Lock(), [None, 0.0])
            _HTTP_CONNS[key] = entry
    lock, slot = entry
    headers = {
        "Content-Type": content_type,
        "Accept": "application/json",
        "Connection": "keep-alive",
    }
    with lock:
        for attempt in range(2):
            conn, last_used = slot[0], slot[1]
            if conn is not None and _is_connection_stale(conn, last_used):
                _close_conn(conn)
                conn = None
                slot[0] = None
                slot[1] = 0.0
            reused = conn is not None
            try:
                if conn is None:
                    conn = http.client.HTTPConnection(host, port, timeout=timeout)
                    conn.connect()
                    if getattr(conn, "sock", None) is not None:
                        try:
                            conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        except OSError:
                            pass
                    slot[0] = conn
                else:
                    conn.timeout = timeout
                    if getattr(conn, "sock", None) is not None:
                        conn.sock.settimeout(timeout)
                conn.request("POST", target, body=body, headers=headers)
                response = conn.getresponse()
                status = response.status
                raw = response.read(_MAX_RESPONSE_BYTES + 1 if status == 200 else 4096)
                if response.will_close:
                    _close_conn(conn)
                    slot[0] = None
                    slot[1] = 0.0
                else:
                    slot[1] = time.monotonic()
                return status, raw
            except (http.client.HTTPException, ConnectionError):
                _close_conn(conn)
                slot[0] = None
                slot[1] = 0.0
                if reused and attempt == 0:
                    continue
                raise
            except (TimeoutError, OSError):
                _close_conn(conn)
                slot[0] = None
                slot[1] = 0.0
                raise
    raise OSError("HTTP request failed")


def segment_panorama(url, png, backend, cut_x, width, height, *, raw_image=None):
    timeout = BACKEND_TIMEOUTS[backend]
    use_raw = (
        raw_image is not None
        and url not in _RAW_UNSUPPORTED_URLS
        and getattr(raw_image, "ndim", 0) == 2
        and getattr(raw_image, "shape", None) == (height, width)
    )
    try:
        if use_raw:
            import numpy as np

            contig = np.ascontiguousarray(raw_image, dtype=np.uint8)
            query = urlencode({"backend": backend, "cut_x": cut_x, "width": width, "height": height})
            status, raw = _http_post_keepalive(
                url, f"/v1/segment?{query}", memoryview(contig).cast("B"), "application/octet-stream", timeout,
            )
            if status == 415:
                _RAW_UNSUPPORTED_URLS.add(url)
                use_raw = False
        if not use_raw:
            payload_png = png
            if payload_png is None and raw_image is not None:
                from image_codec import encode_mono8_png
                import numpy as np

                contig = np.ascontiguousarray(raw_image, dtype=np.uint8)
                payload_png = encode_mono8_png(width, height, memoryview(contig).cast("B"))
            query = urlencode({"backend": backend, "cut_x": cut_x})
            status, raw = _http_post_keepalive(
                url, f"/v1/segment?{query}", payload_png, "image/png", timeout,
            )
    except TimeoutError as exc:
        raise RuntimeError(f"推理服务在 {timeout} 秒内未返回结果，请检查服务日志") from exc
    except (URLError, OSError, http.client.HTTPException) as exc:
        raise RuntimeError(f"无法连接推理服务 {url}，{exc}") from exc

    if status != 200:
        try:
            error_body = json.loads(raw)
            message = error_body.get("error") or error_body.get("detail")
        except (ValueError, AttributeError):
            message = None
        raise RuntimeError(f"推理服务 HTTP {status}，{message or '请查看推理服务日志'}")

    try:
        if len(raw) > _MAX_RESPONSE_BYTES:
            raise ValueError("响应过大")
        result = json.loads(raw)
        if (result["width"], result["height"], result["backend"]) != (width, height, backend):
            raise ValueError("推理后端或图像尺寸不一致")
        holes = result["holes"]
        if not isinstance(holes, list):
            raise ValueError("掩膜列表格式错误")
        for hole in holes:
            x, y = hole["center"]
            if not (0 <= x < width and 0 <= y < height and 0 < hole["area"] <= width * height
                    and 0 <= hole["score"] <= 1 and hole["contours"]):
                raise ValueError("孔洞坐标或掩膜无效")
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        raise RuntimeError(f"推理服务返回无效结果，{exc}") from exc
    return result


def _format_epoch_iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch).isoformat(timespec="seconds")


def _timestamp_from_name(name: str) -> str:
    match = _PIPE_TIMESTAMP_RE.search(name)
    if not match:
        return ""
    year, month, day, hour, minute, second, ms = match.groups()
    base = f"{year}-{month}-{day}T{hour}:{minute}:{second}"
    return f"{base}.{ms}" if ms else base


def _resolve_history_dir(archive_root: Path, folder_name: str) -> Path:
    if (
        not isinstance(folder_name, str)
        or not folder_name
        or folder_name in (".", "..")
        or "/" in folder_name
        or "\\" in folder_name
        or "\x00" in folder_name
        or Path(folder_name).name != folder_name
    ):
        raise ValueError("无效的历史记录编号")
    root = Path(archive_root).resolve()
    target = (root / folder_name).resolve()
    if target.parent != root or not target.is_dir():
        raise FileNotFoundError("未找到对应的历史检测记录")
    return target


def _read_capture_meta(folder: Path) -> dict:
    capture_path = folder / "capture.json"
    if not capture_path.is_file():
        return {}
    try:
        data = json.loads(capture_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _extract_timestamps(folder: Path, insp_mtime: float, capture_meta: dict) -> tuple[str, str]:
    captured_at = str(capture_meta.get("captured_at") or "").strip()
    if not captured_at:
        captured_at = _timestamp_from_name(folder.name)
    inspected_at = _format_epoch_iso(insp_mtime)
    if not captured_at:
        captured_at = inspected_at
    return captured_at, inspected_at


def _summarize_inspection(folder: Path, data: dict, captured_at: str, inspected_at: str, has_image: bool) -> dict:
    data = _normalize_archived_result(data)
    findings = data.get("findings") if isinstance(data.get("findings"), list) else []
    ok_count = 0
    review_count = 0
    defect_counts: dict[str, int] = {}
    for item in findings:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "")
        if kind == "ok":
            ok_count += 1
        elif kind == "review":
            review_count += 1
        elif kind:
            defect_counts[kind] = defect_counts.get(kind, 0) + 1
    defect_count = sum(defect_counts.values())
    alignment = data.get("alignment") if isinstance(data.get("alignment"), dict) else None
    folder_name = folder.name
    pipe_id = str(data.get("pipe_id") or folder_name)
    status = str(data.get("status") or "error")
    hole_count = data.get("hole_count")
    if hole_count is None and findings:
        hole_count = len([
            f for f in findings
            if isinstance(f, dict)
            and f.get("kind") != "missing"
            and not (f.get("kind") == "review" and f.get("area") is None)
        ])
    return {
        "folder_name": folder_name,
        "pipe_id": pipe_id,
        "status": status,
        "reason_code": str(data.get("reason_code") or ""),
        "template_id": str(data.get("template_id") or ""),
        "template_name": str(data.get("template_name") or ""),
        "matched_template_id": str(data.get("matched_template_id") or ""),
        "matched_template_name": str(data.get("matched_template_name") or ""),
        "backend": str(data.get("backend") or ""),
        "reason": str(data.get("reason") or ""),
        "action": str(data.get("action") or ""),
        "hole_count": hole_count,
        "ok_count": ok_count,
        "review_count": review_count,
        "defect_count": defect_count,
        "defect_counts": defect_counts,
        "width": data.get("width"),
        "height": data.get("height"),
        "inspection_ms": data.get("inspection_ms"),
        "inference_ms": data.get("inference_ms"),
        "after_last_frame_ms": data.get("after_last_frame_ms"),
        "flipped": alignment.get("flipped") if alignment is not None else None,
        "captured_at": captured_at,
        "inspected_at": inspected_at,
        "has_image": has_image,
        "image_url": f"/api/inspection/history/{quote(folder_name, safe='')}/image.png" if has_image else "",
    }


class PipeInspection:
    def __init__(self, index: Path, url: str | None = None):
        self.index = index
        self.url = (url or os.environ.get("PIPE_INFERENCE_URL") or DEFAULT_URL).rstrip("/")
        self._condition = threading.Condition()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pipe-inspection")
        self._surface_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pipe-surface-prep")
        self._prewarm_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pipe-prewarm")
        self._last_prewarm = 0.0
        self._running = 0
        self._closed = False
        self._recording = False
        self._results = OrderedDict()
        self._history_lock = threading.Lock()
        self._history_cache: OrderedDict[str, tuple[tuple[int, int, int, bool], dict]] = OrderedDict()
        self._templates = {}
        self._active = ""
        self._backend = "cpu"
        self._limits = _tolerances({})
        self._enabled = False
        self._load_error = ""
        try:
            saved = json.loads(index.read_text(encoding="utf-8"))
            templates = {item["id"]: item for item in saved["templates"]}
            active = saved["active_template"]
            backend = saved["backend"]
            limits = _tolerances(saved["tolerances"])
            if backend not in BACKENDS or (active and active not in templates):
                raise ValueError("设置内容无效")
            if any(not isinstance(item["name"], str) or not isinstance(item["pipe_id"], str)
                   or not isinstance(item["holes"], list) or not item["holes"]
                   for item in templates.values()):
                raise ValueError("模板内容无效")
            self._templates, self._active, self._backend, self._limits = templates, active, backend, limits
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._load_error = f"模板文件无法读取，{exc}"

    def close(self):
        with self._condition:
            self._closed = True
            self._enabled = False
            self._condition.notify_all()
        self._executor.shutdown(wait=True)
        self._surface_executor.shutdown(wait=True)
        self._prewarm_executor.shutdown(wait=False)

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()

    def state(self):
        with self._condition:
            return {
                "enabled": self._enabled,
                "recording": self._recording,
                "backend": self._backend,
                "tolerances": dict(self._limits),
                "active_template": self._active,
                "templates": [
                    {
                        **{key: item[key] for key in ("id", "name", "pipe_id")},
                        "hole_count": len(item["holes"]),
                        "width": item.get("width"),
                        "height": item.get("height"),
                        "cut_x": item.get("cut_x", 0),
                        "backend": item.get("backend", ""),
                        "surface_image": bool(item.get("surface_image"))
                        and self._template_image_path(item["id"]).is_file(),
                    }
                    for item in self._templates.values()
                ],
                "error": self._load_error,
            }

    def _save_settings(self, templates, active, backend, limits):
        if self._load_error:
            raise RuntimeError(self._load_error)
        try:
            _write_json(self.index, {"templates": list(templates.values()), "active_template": active,
                                     "backend": backend, "tolerances": limits})
        except OSError as exc:
            raise RuntimeError(f"保存模板或检测设置失败，{exc}") from exc
        self._templates, self._active, self._backend, self._limits = templates, active, backend, limits

    def configure(self, *, backend=None, tolerances=None, active_template=None):
        with self._condition:
            if self._enabled or self._recording:
                raise RuntimeError("请在流水线停止且模板录入结束后修改设置")
            backend = self._backend if backend is None else backend
            active = self._active if active_template is None else active_template
            if not isinstance(backend, str) or backend not in BACKENDS:
                raise ValueError("请选择 CPU、GPU 或 TensorRT")
            if not isinstance(active, str) or (active and active not in self._templates):
                raise ValueError("所选模板不存在")
            if tolerances is not None and not isinstance(tolerances, dict):
                raise ValueError("检测阈值格式错误")
            limits = self._limits if tolerances is None else _tolerances({**self._limits, **tolerances})
            self._save_settings(self._templates, active, backend, limits)
            return self.state()

    def set_enabled(self, enabled):
        if type(enabled) is not bool:
            raise ValueError("流水线开关必须为布尔值")
        with self._condition:
            if enabled and (not self._active or self._load_error or self._recording or self._closed):
                raise RuntimeError(self._load_error or "请先录入并选择模板")
            self._enabled = enabled
            return self.state()

    def _segment(self, png, info, backend, *, raw_image=None):
        if not info.get("width") or not info.get("height"):
            raise ValueError("当前展开图缺少尺寸，请重新采集合格样管")
        seam = info.get("panorama_seam") or {}
        cut_x = int(seam.get("cut_x") or 0) % info["width"]
        if raw_image is not None:
            result = segment_panorama(self.url, png, backend, cut_x, info["width"], info["height"],
                                      raw_image=raw_image)
        else:
            result = segment_panorama(self.url, png, backend, cut_x, info["width"], info["height"])
        return dict(result, cut_x=cut_x, phase_calibration_id=info.get("phase_calibration_id"))

    def _template_image_path(self, template_id):
        return self.index.parent / (self.index.stem + "_images") / (uuid.UUID(template_id).hex + ".png")

    def get_template(self, template_id):
        if not isinstance(template_id, str) or not template_id:
            raise ValueError("请指定要查看的模板")
        with self._condition:
            template = self._templates.get(template_id)
            if template is None:
                raise ValueError("所选模板不存在")
            has_image = bool(template.get("surface_image")) and self._template_image_path(template_id).is_file()
            return {
                "id": template["id"],
                "name": template["name"],
                "pipe_id": template["pipe_id"],
                "width": template["width"],
                "height": template["height"],
                "cut_x": template.get("cut_x", 0),
                "backend": template.get("backend", ""),
                "hole_count": len(template["holes"]),
                "surface_image": has_image,
                "image_url": f"/api/inspection/templates/{template['id']}/image.png" if has_image else "",
                "holes": [
                    {
                        "index": index + 1,
                        "center": list(hole["center"]),
                        "contours": hole["contours"],
                        "area": hole["area"],
                        "score": hole["score"],
                    }
                    for index, hole in enumerate(template["holes"])
                ],
            }

    def get_template_image(self, template_id):
        if not isinstance(template_id, str) or not template_id:
            raise ValueError("请指定要查看的模板")
        with self._condition:
            template = self._templates.get(template_id)
            if template is None:
                raise ValueError("所选模板不存在")
            path = self._template_image_path(template_id)
            meta = {"width": template["width"], "height": template["height"], "name": template["name"]}
        if not path.is_file():
            raise FileNotFoundError("该模板未保存展开原图")
        return path.read_bytes(), meta

    def delete_template(self, template_id):
        if not isinstance(template_id, str) or not template_id:
            raise ValueError("请选择要删除的模板")
        with self._condition:
            if self._load_error:
                raise RuntimeError(self._load_error)
            if self._enabled or self._recording or self._running or self._closed:
                raise RuntimeError("请停止流水线并等待当前检测完成后删除模板")
            if template_id not in self._templates:
                raise ValueError("所选模板不存在")
            remaining = {key: value for key, value in self._templates.items() if key != template_id}
            next_active = next(iter(remaining), "") if self._active == template_id else self._active
            image_path = self._template_image_path(template_id)
            self._save_settings(remaining, next_active, self._backend, self._limits)
        image_path.unlink(missing_ok=True)
        return self.state()

    def record_template(self, name, png, info):
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 60:
            raise ValueError("模板名称需要 1 至 60 个字符")
        if not info.get("pipe_id") or info["pipe_id"].startswith("incomplete_"):
            raise ValueError("请先完整采集一根合格样管")
        with self._condition:
            if self._load_error:
                raise RuntimeError(self._load_error)
            if self._enabled or self._recording or self._running or self._closed:
                raise RuntimeError("请停止流水线并等待当前检测完成后录入模板")
            if any(t["name"] == name.strip() for t in self._templates.values()):
                raise ValueError("模板名称已存在")
            backend = self._backend
            self._recording = True
        try:
            detection = self._segment(png, info, backend)
            if not detection["holes"]:
                raise RuntimeError("样管未分割出孔洞，无法建立对齐模板")
            template_id = uuid.uuid4().hex
            template = dict(detection, id=template_id, name=name.strip(), pipe_id=info["pipe_id"], surface_image=True)
            image_path = self._template_image_path(template_id)
            image_path.parent.mkdir(parents=True, exist_ok=True)
            handle = image_path.open("xb")
            try:
                with handle:
                    handle.write(png)
                with self._condition:
                    self._save_settings({**self._templates, template_id: template}, template_id, backend, self._limits)
                    self._results.pop(template["pipe_id"], None)
            except (OSError, RuntimeError, ValueError, TypeError):
                image_path.unlink(missing_ok=True)
                raise
        finally:
            with self._condition:
                self._recording = False
        return self.state()

    def submit(self, png, info, archive: Path | None = None, *, image=None, after_encode=None):
        """Called by the capture worker with the unwrapped image (or encoded PNG)."""
        pipe_id = info["pipe_id"]
        with self._condition:
            if not self._enabled or self._closed or pipe_id in self._results:
                return False
            template = self._templates[self._active]
            result = {
                "pipe_id": pipe_id, "template_id": template["id"], "template_name": template["name"],
                "backend": self._backend, "status": "pending", "findings": [],
                "width": info.get("width"), "height": info.get("height"),
            }
            self._results[pipe_id] = result
            while len(self._results) > 32:
                self._results.popitem(last=False)
            if png is None and image is None:
                result.update(
                    status="error",
                    reason_code="unwrap_failed",
                    reason=info.get("failure_reason") or "未生成可检测的展开图",
                )
            elif template.get("phase_calibration_id") != info.get("phase_calibration_id"):
                result.update(
                    status="review",
                    reason_code="phase_calibration_mismatch",
                    reason="模板与当前展开图的相位标定不同，请使用当前标定重新录入模板",
                )
            elif self._running >= 2:
                result.update(
                    status="review",
                    reason_code="queue_busy",
                    reason="上一根钢管仍在检测，当前批次需要复核",
                )
            else:
                self._running += 1
                self._executor.submit(
                    self._inspect, png, info, archive, template, self._limits, dict(result),
                    image=image, after_encode=after_encode,
                )
                return True
            action = build_verdict_guidance(result)
            if action:
                result["action"] = action
            self._archive_result(archive, result)
            self._condition.notify_all()
            return True

    def prewarm(self) -> None:
        """Asynchronously wake the GPU inference container and warm the keep-alive connection."""
        with self._condition:
            if not self._enabled or self._closed or self._backend not in ("tensorrt", "gpu"):
                return
            now = time.monotonic()
            if now - self._last_prewarm < 2.0:
                return
            self._last_prewarm = now
            backend = self._backend
            url = self.url
        if url in _WARMUP_UNSUPPORTED_URLS:
            return
        try:
            self._prewarm_executor.submit(self._run_prewarm, url, backend)
        except RuntimeError:
            pass

    @staticmethod
    def _run_prewarm(url: str, backend: str) -> None:
        try:
            query = urlencode({"backend": backend})
            status, _ = _http_post_keepalive(
                url, f"/v1/warmup?{query}", b"", "application/octet-stream", 2.0,
            )
            if status == 404:
                _WARMUP_UNSUPPORTED_URLS.add(url)
        except Exception:
            pass

    def wait_done(self, pipe_id, timeout=10.0) -> None:
        """Wait until an active inspection finishes (lets heavy raw disk archiving avoid competing with GPU/CPU)."""
        with self._condition:
            self._condition.wait_for(
                lambda: self._closed or pipe_id not in self._results or self._results[pipe_id]["status"] != "pending",
                timeout,
            )

    @staticmethod
    def _archive_result(archive, result):
        if archive is not None:
            try:
                _write_json(archive / "inspection.json", result)
            except (OSError, ValueError, TypeError) as exc:
                result["archive_error"] = str(exc)

    def _inspect(self, png, info, archive, template, limits, result, *, image=None, after_encode=None):
        started = time.perf_counter()
        prep_future = None
        try:
            from pipe_alignment import inspect_pipe

            surface_enabled = bool(template.get("surface_image"))
            ref_path = self._template_image_path(template["id"]) if surface_enabled else None
            if surface_enabled and info.get("width") and info.get("height"):
                seam = info.get("panorama_seam") or {}
                sample_cut_x = int(seam.get("cut_x") or 0) % info["width"]
                sample_source = image if image is not None else png
                template_cut = int(template.get("cut_x") or 0)

                def _prepare_surfaces():
                    if after_encode is not None:
                        after_encode.wait(timeout=0.35)
                    from pipe_surface import get_reference_surface, prepare_sample_surface

                    st = ref_path.stat()
                    ref_cache_key = (template["id"], st.st_mtime_ns, st.st_size)
                    sample_img, sample_tex = prepare_sample_surface(sample_source, sample_cut_x)
                    # Pre-warm unflipped reference surface concurrently with GPU inference.
                    get_reference_surface(ref_path.read_bytes, template_cut, False, cache_key=ref_cache_key)
                    return ref_path.read_bytes, ref_cache_key, sample_img, sample_tex

                try:
                    prep_future = self._surface_executor.submit(_prepare_surfaces)
                except RuntimeError:
                    prep_future = None

            detection = self._segment(png, info, result["backend"], raw_image=image)
            if template.get("model_id") and detection.get("model_id") != template["model_id"]:
                raise RuntimeError("推理模型已变更，请重新录入模板")
            surface_pngs = None
            surface_context = None
            if surface_enabled:
                if prep_future is not None:
                    surface_context = prep_future.result()
                    prep_future = None
                else:
                    reference = ref_path.read_bytes()
                    sample_source = image if image is not None else png
                    surface_pngs = (reference, sample_source)
            result.update(inspect_pipe(
                template, detection, limits,
                surface_pngs=surface_pngs, surface_context=surface_context,
            ))
            if result.get("status") in ("mismatch", "fail"):
                with self._condition:
                    other_templates = [
                        item for tid, item in self._templates.items() if tid != template["id"]
                    ]
                matched = _find_matching_template(detection, template, other_templates, limits)
                if matched is not None:
                    result["matched_template_id"] = matched["id"]
                    result["matched_template_name"] = matched["name"]
                    if result["status"] == "mismatch":
                        result["reason_code"] = "wrong_template"
                        result["reason"] = (
                            f'与当前模板「{template["name"]}」不匹配，'
                            f'但与已录入模板「{matched["name"]}」完全吻合。'
                        )
                    else:
                        findings = result.get("findings") or []
                        has_extra = any(f.get("kind") == "extra" for f in findings)
                        if has_extra:
                            defect_count = sum(f.get("kind") != "ok" for f in findings)
                            result["status"] = "mismatch"
                            result["reason_code"] = "wrong_template"
                            result["reason"] = (
                                f'按当前模板「{template["name"]}」存在 {defect_count} 处异常，'
                                f'但与已录入模板「{matched["name"]}」完全吻合。'
                            )
            result["inference_ms"] = detection.get("elapsed_ms")
            result["hole_count"] = len(detection["holes"])
        except Exception as exc:
            err_reason = str(exc)
            result.update(
                status="error",
                reason_code=_infer_reason_code("error", err_reason),
                reason=err_reason,
                findings=[],
            )
        finally:
            if prep_future is not None and not prep_future.done() and not prep_future.cancel():
                try:
                    prep_future.exception()
                except Exception:
                    pass
        action = build_verdict_guidance(result)
        if action:
            result["action"] = action
        else:
            result.pop("action", None)
        result["inspection_ms"] = round((time.perf_counter() - started) * 1000, 1)
        if info.get("last_frame_epoch") is not None:
            result["after_last_frame_ms"] = round((time.time() - info["last_frame_epoch"]) * 1000, 1)
        self._archive_result(archive, result)
        with self._condition:
            self._running -= 1
            if result["pipe_id"] in self._results:
                self._results[result["pipe_id"]] = result
            self._condition.notify_all()

    def wait_result(self, pipe_id, timeout=0):
        with self._condition:
            self._condition.wait_for(
                lambda: self._closed or pipe_id not in self._results or self._results[pipe_id]["status"] != "pending",
                timeout,
            )
            result = self._results.get(pipe_id)
            if result is None and self._active:
                template = self._templates[self._active]
                if template["pipe_id"] == pipe_id:
                    return {
                        "pipe_id": pipe_id, "status": "template",
                        "template_id": template["id"], "template_name": template["name"],
                        "width": template["width"], "height": template["height"],
                        "hole_count": len(template["holes"]),
                        "findings": [
                            dict(hole, kind="ok", template_index=idx + 1, reference_area=round(float(hole["area"]), 1))
                            for idx, hole in enumerate(template["holes"])
                        ],
                    }
            return dict(result) if result else None

    def _load_history_summary(self, folder: Path) -> dict | None:
        insp_path = folder / "inspection.json"
        try:
            insp_stat = insp_path.stat()
        except OSError:
            return None
        cap_path = folder / "capture.json"
        try:
            cap_mtime_ns = cap_path.stat().st_mtime_ns
        except OSError:
            cap_mtime_ns = 0
        has_image = (folder / "unwrapped.png").is_file()
        signature = (insp_stat.st_mtime_ns, insp_stat.st_size, cap_mtime_ns, has_image)
        cache_key = str(insp_path)
        with self._history_lock:
            cached = self._history_cache.get(cache_key)
            if cached is not None and cached[0] == signature:
                self._history_cache.move_to_end(cache_key)
                return dict(cached[1])
        try:
            data = json.loads(insp_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        capture_meta = _read_capture_meta(folder) if cap_mtime_ns else {}
        captured_at, inspected_at = _extract_timestamps(folder, insp_stat.st_mtime, capture_meta)
        summary = _summarize_inspection(folder, data, captured_at, inspected_at, has_image)
        with self._history_lock:
            self._history_cache[cache_key] = (signature, summary)
            self._history_cache.move_to_end(cache_key)
            while len(self._history_cache) > 2000:
                self._history_cache.popitem(last=False)
        return dict(summary)

    def list_history(
        self,
        archive_root: Path,
        *,
        status: str = "",
        query: str = "",
        limit: int = 200,
        offset: int = 0,
    ) -> dict:
        root = Path(archive_root)
        status_filter = (status or "").strip().lower()
        if status_filter == "all":
            status_filter = ""
        if status_filter and status_filter not in HISTORY_STATUSES:
            raise ValueError("无效的状态筛选条件")
        limit = max(1, min(500, int(limit)))
        offset = max(0, int(offset))
        needle = (query or "").strip().lower()

        with self._condition:
            template_ids = set(self._templates.keys())

        entries: list[dict] = []
        if root.is_dir():
            try:
                folders = [item for item in root.iterdir() if item.is_dir()]
            except OSError:
                folders = []
            for folder in folders:
                summary = self._load_history_summary(folder)
                if summary is None:
                    continue
                summary["template_exists"] = bool(summary["template_id"] and summary["template_id"] in template_ids)
                entries.append(summary)

        entries.sort(
            key=lambda item: (item["captured_at"], item["inspected_at"], item["folder_name"]),
            reverse=True,
        )

        counts = {"pass": 0, "fail": 0, "mismatch": 0, "review": 0, "error": 0}
        for item in entries:
            st = item["status"]
            if st in counts:
                counts[st] += 1

        latest_mismatch_folders: list[str] = []
        for item in entries:
            if item["status"] == "mismatch":
                latest_mismatch_folders.append(item["folder_name"])
            else:
                break

        filtered = entries
        if status_filter:
            filtered = [item for item in filtered if item["status"] == status_filter]
        if needle:
            filtered = [
                item for item in filtered
                if needle in item["pipe_id"].lower()
                or needle in item["folder_name"].lower()
                or needle in item["template_name"].lower()
                or needle in item["matched_template_name"].lower()
                or needle in item["reason"].lower()
                or needle in item["action"].lower()
                or needle in item["captured_at"].lower()
                or needle in item["backend"].lower()
            ]

        return {
            "total": len(entries),
            "filtered": len(filtered),
            "counts": counts,
            "latest_mismatch_streak": len(latest_mismatch_folders),
            "latest_mismatch_folders": latest_mismatch_folders[:20],
            "items": filtered[offset:offset + limit],
            "output_dir": str(root),
        }

    def get_history_detail(self, archive_root: Path, folder_name: str) -> dict:
        folder = _resolve_history_dir(archive_root, folder_name)
        insp_path = folder / "inspection.json"
        if not insp_path.is_file():
            raise FileNotFoundError("该批次未保存检测结果文件")
        try:
            insp_stat = insp_path.stat()
            data = json.loads(insp_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"无法解析历史检测结果：{exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("历史检测结果格式无效")
        data = _normalize_archived_result(data)
        capture_meta = _read_capture_meta(folder)
        captured_at, inspected_at = _extract_timestamps(folder, insp_stat.st_mtime, capture_meta)
        has_image = (folder / "unwrapped.png").is_file()
        with self._condition:
            template_exists = bool(data.get("template_id") and data.get("template_id") in self._templates)
        return {
            "folder_name": folder.name,
            "pipe_id": str(data.get("pipe_id") or folder.name),
            "captured_at": captured_at,
            "inspected_at": inspected_at,
            "has_image": has_image,
            "image_url": f"/api/inspection/history/{quote(folder.name, safe='')}/image.png" if has_image else "",
            "template_exists": template_exists,
            "result": data,
        }

    def get_history_image(self, archive_root: Path, folder_name: str) -> tuple[bytes, dict]:
        folder = _resolve_history_dir(archive_root, folder_name)
        image_path = folder / "unwrapped.png"
        if not image_path.is_file():
            raise FileNotFoundError("该历史记录未保存展开图")
        meta = {"width": "", "height": "", "pipe_id": folder.name}
        insp_path = folder / "inspection.json"
        if insp_path.is_file():
            try:
                data = json.loads(insp_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    if data.get("width"):
                        meta["width"] = data["width"]
                    if data.get("height"):
                        meta["height"] = data["height"]
                    if data.get("pipe_id"):
                        meta["pipe_id"] = data["pipe_id"]
            except (OSError, ValueError):
                pass
        return image_path.read_bytes(), meta

    def delete_history(
        self,
        archive_root: Path,
        folder_name: str,
        *,
        active_save_pipe_id: str = "",
    ) -> dict:
        folder = _resolve_history_dir(archive_root, folder_name)
        raw_target = Path(archive_root) / folder_name
        if raw_target.is_symlink():
            raise ValueError("不允许删除符号链接目录")
        insp_path = folder / "inspection.json"
        if not insp_path.is_file():
            raise FileNotFoundError("该目录不是有效的历史检测记录")
        pipe_id = folder.name
        try:
            data = json.loads(insp_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("pipe_id"):
                pipe_id = str(data["pipe_id"])
        except (OSError, ValueError):
            pass
        if active_save_pipe_id and active_save_pipe_id in (folder.name, pipe_id):
            raise RuntimeError("该批次正在保存文件，请等待保存完成后再删除")
        with self._condition:
            for key in (pipe_id, folder.name):
                existing = self._results.get(key)
                if existing is not None and existing.get("status") == "pending":
                    raise RuntimeError("该批次正在检测中，请稍后再删除")
        try:
            shutil.rmtree(folder)
        except OSError as exc:
            raise RuntimeError(f"删除历史记录目录失败，可能有文件正被占用：{exc}") from exc
        with self._history_lock:
            self._history_cache.pop(str(insp_path), None)
        with self._condition:
            for key in (pipe_id, folder.name):
                existing = self._results.get(key)
                if existing is not None and existing.get("status") != "pending":
                    self._results.pop(key, None)
        return {"folder_name": folder.name, "pipe_id": pipe_id}

    def delete_history_batch(
        self,
        archive_root: Path,
        folder_names,
        *,
        active_save_pipe_id: str = "",
    ) -> dict:
        if not isinstance(folder_names, list) or not folder_names:
            raise ValueError("请选择要删除的历史记录")
        if len(folder_names) > 500:
            raise ValueError("单次最多删除 500 条历史记录")
        unique_names: list[str] = []
        seen: set[str] = set()
        for item in folder_names:
            if not isinstance(item, str) or not item:
                raise ValueError("无效的历史记录编号")
            if item not in seen:
                seen.add(item)
                unique_names.append(item)
        deleted: list[dict] = []
        failed: list[dict] = []
        for name in unique_names:
            try:
                deleted.append(self.delete_history(archive_root, name, active_save_pipe_id=active_save_pipe_id))
            except (ValueError, FileNotFoundError, RuntimeError) as exc:
                failed.append({"folder_name": name, "error": str(exc)})
        if not deleted and failed:
            raise RuntimeError(failed[0]["error"])
        return {"deleted": deleted, "failed": failed}

    @staticmethod
    def resolve_history_folder(archive_root: Path, folder_name: str) -> Path:
        return _resolve_history_dir(archive_root, folder_name)


class PipelineCoordinator:
    """Coordinate pipeline inspection enablement with camera trigger acquisition."""

    def __init__(self, inspection: PipeInspection, service):
        self.inspection = inspection
        self.service = service
        self._lock = threading.Lock()
        self._owned_acquisition = False

    def set_enabled(self, enabled):
        if type(enabled) is not bool:
            raise ValueError("流水线开关必须为布尔值")
        with self._lock:
            if enabled:
                state = self.inspection.set_enabled(True)
                if self.service.mode != "acquisition":
                    try:
                        self.service.start_acquisition()
                        self._owned_acquisition = True
                    except Exception:
                        self.inspection.set_enabled(False)
                        raise
                else:
                    self._owned_acquisition = False
                return state
            state = self.inspection.set_enabled(False)
            if self._owned_acquisition:
                self._owned_acquisition = False
                if self.service.mode == "acquisition":
                    self.service.stop_acquisition()
            return state

    def release_acquisition(self) -> None:
        with self._lock:
            self._owned_acquisition = False

# -*- coding: utf-8 -*-
"""Adapter that applies the supplied tube_unwrap module to acquisition packets."""

from __future__ import annotations

import json
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from tube_unwrap import HoleSettings, PhaseCalibration, Recipe, TubeUnwrapper, UnwrapStatus
from tube_unwrap.geometry import CameraCalibration
from tube_unwrap.panorama_seam import PanoramaSeam, present_panorama
from unwrap_output import OutputSizes

ROOT = Path(__file__).resolve().parent
DEFAULT_RECIPE = ROOT / "tube_unwrap_recipe.json"


@dataclass(frozen=True)
class BridgeResult:
    status: str
    image: Optional[np.ndarray]
    message: str
    elapsed_ms: float
    hole_count: int
    bounds: Tuple[Tuple[float, float, float, float], ...]
    input_shapes: Tuple[Tuple[int, int], ...]
    panorama_seam: Optional[PanoramaSeam] = None
    phase_calibration_id: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == UnwrapStatus.OK.value and self.image is not None


_MIN_EDGE_WINDOW = 20


def _vertical_step_profile(image: np.ndarray) -> Tuple[np.ndarray, int]:
    """Return signed persistent vertical step response (bright tube on darker background)."""
    height = int(image.shape[0])
    if height < 64:
        raise ValueError("图像高度过小，无法定位钢管端部")
    if image.dtype == np.uint8 and image.shape[1] <= 8_000_000:
        row_sum = cv2.reduce(image, 1, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel().astype(np.float64)
    else:
        row_sum = cv2.reduce(image, 1, cv2.REDUCE_SUM, dtype=cv2.CV_64F).ravel()
    profile = row_sum / image.shape[1]
    win = min(64, max(16, height // 120))
    idx = np.arange(win, height - win)
    if idx.size < 32:
        raise ValueError("图像高度过小，无法定位钢管端部")
    cumsum = np.concatenate(([0.0], np.cumsum(profile)))
    before = (cumsum[idx] - cumsum[idx - win]) / win
    after = (cumsum[idx + win] - cumsum[idx]) / win
    step = np.zeros(height, dtype=np.float64)
    step[idx] = after - before
    # Taper the exterior half-window near the frame borders so a tube ending within
    # [min_edge, win) rows of the top or bottom border still produces a full step peak.
    min_edge = min(win, _MIN_EDGE_WINDOW)
    if min_edge < win:
        top_edge = np.arange(min_edge, win)
        step[top_edge] = (cumsum[top_edge + win] - cumsum[top_edge]) / win - cumsum[top_edge] / top_edge
        bot_edge = np.arange(height - win, height - min_edge)
        rem = height - bot_edge
        step[bot_edge] = (cumsum[height] - cumsum[bot_edge]) / rem - (cumsum[bot_edge] - cumsum[bot_edge - win]) / win
    return step, win


def _vertical_search_limits(height: int, win: int) -> Tuple[int, int, int, int]:
    min_edge = min(win, _MIN_EDGE_WINDOW)
    top_start = max(min_edge, int(height * 0.03))
    top_end = min(int(height * 0.25), height - min_edge)
    bottom_start = max(min_edge, int(height * 0.70))
    bottom_end = height - min_edge
    return top_start, top_end, bottom_start, bottom_end


def _estimate_vertical_bounds(image: np.ndarray) -> Tuple[int, int]:
    """Locate persistent tube end transitions in the line-scan image."""
    height = int(image.shape[0])
    step, win = _vertical_step_profile(image)

    top_start, top_end, bottom_start, bottom_end = _vertical_search_limits(height, win)
    if top_end <= top_start or bottom_end <= bottom_start:
        raise ValueError("钢管端部搜索范围无效")

    top_slice = step[top_start:top_end]
    bot_slice = -step[bottom_start:bottom_end]
    top = top_start + int(np.argmax(top_slice if top_slice.max() > 0 else np.abs(top_slice)))
    bottom = bottom_start + int(np.argmax(bot_slice if bot_slice.max() > 0 else np.abs(bot_slice)))
    if bottom - top < max(128, int(height * 0.3)):
        raise ValueError("未能可靠定位钢管上下端")
    return top, bottom


def _reconcile_vertical_bounds(
    frames: Sequence[np.ndarray], bounds: List[Tuple[int, int]],
) -> List[Tuple[int, int]]:
    """Repair outlier camera end bounds using the consensus pipe length across views."""
    if len(frames) != 4 or len(bounds) != 4:
        return bounds
    spans = np.array([bottom - top for top, bottom in bounds], dtype=np.float64)
    heights = np.array([int(frame.shape[0]) for frame in frames], dtype=np.float64)
    median_span = float(np.median(spans))
    tolerance = max(120.0, 0.03 * median_span)
    inliers = np.abs(spans - median_span) <= tolerance
    if int(inliers.sum()) >= 3:
        inlier_indices = np.flatnonzero(inliers)
    else:
        # When two cameras simultaneously lock onto interior dark bands (shortening their spans),
        # allow two agreeing same-height views with the longest valid span to anchor the repair.
        best_pair: Optional[Tuple[int, int]] = None
        best_span = -1.0
        for i in range(4):
            for j in range(i + 1, 4):
                if abs(heights[i] - heights[j]) >= 128.0:
                    continue
                pair_span = 0.5 * (spans[i] + spans[j])
                pair_tol = max(120.0, 0.03 * pair_span)
                if abs(spans[i] - spans[j]) <= pair_tol and pair_span > best_span:
                    others = [k for k in range(4) if k not in (i, j)]
                    if all(spans[k] < pair_span - pair_tol for k in others):
                        best_span = pair_span
                        best_pair = (i, j)
        if best_pair is None:
            return bounds
        inlier_indices = np.array(best_pair, dtype=np.intp)
        inliers = np.zeros(4, dtype=bool)
        inliers[inlier_indices] = True

    inlier_height = float(np.median(heights[inlier_indices]))
    outlier_indices = [
        int(index) for index in np.flatnonzero(~inliers)
        # Dropped or extra line-scan frames genuinely alter that camera's tube span;
        # never overwrite its bounds with a peer span from a different frame count.
        if abs(heights[index] - inlier_height) < 128.0
    ]
    if not outlier_indices:
        return bounds

    peer_top_steps: List[float] = []
    peer_bot_steps: List[float] = []
    for peer in inlier_indices:
        peer_step, _ = _vertical_step_profile(frames[int(peer)])
        pt, pb = bounds[int(peer)]
        peer_top_steps.append(float(peer_step[pt]))
        peer_bot_steps.append(float(-peer_step[pb]))
    min_top_step = max(2.0, 0.20 * float(np.median(peer_top_steps)))
    min_bot_step = max(2.0, 0.20 * float(np.median(peer_bot_steps)))

    target_span = float(np.median(spans[inlier_indices]))
    margin = max(180, int(round(0.03 * target_span)))
    repaired = list(bounds)
    for index in outlier_indices:
        frame = frames[index]
        height = int(frame.shape[0])
        step, win = _vertical_step_profile(frame)
        top, bottom = bounds[index]
        top_min, top_max, bot_min, bot_max = _vertical_search_limits(height, win)
        candidates: List[Tuple[float, int, int]] = []

        # Hypothesis A: bottom is correct, refine top around bottom - target_span.
        t_lo = max(top_min, int(round(bottom - target_span)) - margin)
        t_hi = min(top_max, int(round(bottom - target_span)) + margin + 1)
        if t_hi > t_lo and -step[bottom] >= min_bot_step:
            best_t = t_lo + int(np.argmax(step[t_lo:t_hi]))
            if step[best_t] >= min_top_step and bottom - best_t >= max(128, int(height * 0.3)):
                candidates.append((float(step[best_t] - step[bottom]), best_t, bottom))

        # Hypothesis B: top is correct, refine bottom around top + target_span.
        b_lo = max(bot_min, int(round(top + target_span)) - margin)
        b_hi = min(bot_max, int(round(top + target_span)) + margin + 1)
        if b_hi > b_lo and step[top] >= min_top_step:
            best_b = b_lo + int(np.argmax(-step[b_lo:b_hi]))
            if -step[best_b] >= min_bot_step and best_b - top >= max(128, int(height * 0.3)):
                candidates.append((float(step[top] - step[best_b]), top, best_b))

        if candidates:
            _, new_top, new_bottom = max(candidates, key=lambda item: item[0])
            repaired[index] = (new_top, new_bottom)
    return repaired


class TubeUnwrapBridge:
    """Build a per-capture recipe from fixed optical calibration and dynamic tube ends."""

    def __init__(self, recipe_path: Path | str = DEFAULT_RECIPE, *, localization_executor: ThreadPoolExecutor | None = None) -> None:
        self.recipe_path = Path(recipe_path)
        self.localization_executor = localization_executor
        self.config = json.loads(self.recipe_path.read_text(encoding="utf-8"))
        if self.config.get("panorama_seam", "auto") not in ("auto", "fixed"):
            raise ValueError("展开图切口模式必须为 auto 或 fixed")
        if len(self.config.get("cameras", [])) != 4:
            raise ValueError("拼接配方必须包含四台相机")
        self._lut_cache: Dict[Tuple[int, float, float], np.ndarray] = {}

    def _apply_contrast(self, slot: int, image: np.ndarray) -> np.ndarray:
        settings = self.config.get("contrast_luts", {}).get(str(slot))
        if not settings:
            return image
        offset = float(settings.get("offset", 0.0))
        gain = float(settings.get("gain", 1.0))
        key = (slot, offset, gain)
        lut = self._lut_cache.get(key)
        if lut is None:
            lut = np.clip(np.rint((np.arange(256, dtype=np.float64) - offset) * gain + offset), 0, 255).astype(np.uint8)
            self._lut_cache[key] = lut
        return cv2.LUT(image, lut)

    @property
    def output_sizes(self) -> OutputSizes:
        return OutputSizes(self.config.get("output_width", 1536), self.config.get("output_height", 10000))

    def _build_recipe(self, frames: Sequence[np.ndarray], bounds: Sequence[Tuple[int, int]],
                      output_size: tuple[int, int] | None = None) -> Recipe:
        grid = self.output_sizes
        out_w, out_h = grid.validate(*(grid.native if output_size is None else output_size))
        width = int(self.config["input_width"])
        heights = [int(frame.shape[0]) for frame in frames]
        nominal_height = max(heights)
        minimum_height = min(heights)
        perspective = float(self.config.get("perspective", 0.09))
        search_x = int(self.config.get("search_x", 100))
        search_y = int(self.config.get("search_y", 75))
        profile = self.config.get("nominal_phase_calibration")
        cameras: List[CameraCalibration] = []
        for camera_config, frame, (top, bottom) in zip(self.config["cameras"], frames, bounds):
            frame_height = int(frame.shape[0])
            margin_y = min(int(top) - 4, frame_height - int(bottom) - 4)
            cam_search_y = min(search_y, margin_y) if margin_y >= 16 else search_y
            cameras.append(CameraCalibration(
                left=float(camera_config["left"]),
                right=float(camera_config["right"]),
                top=float(top),
                bottom=float(bottom),
                phase=float(camera_config["phase"]),  # Phase is calibrated on the reference grid.
                perspective=perspective,
                search_x=search_x,
                search_y=cam_search_y,
            ))
        return Recipe(
            cameras=tuple(cameras),
            input_shape=(nominal_height, width),
            input_height_range=(minimum_height, nominal_height),
            width=out_w,
            height=out_h,
            reference_size=grid.native,
            trim_px=float(self.config.get("trim_px", 5.0)),
            blend_px=round(self.config.get("blend_px", 20) * out_w / grid.width),
            max_view_deg=float(self.config.get("max_view_deg", 68.0)),
            hole_settings=HoleSettings(**self.config.get("hole_settings", {})),
            nominal_phase_calibration=PhaseCalibration(**profile) if profile is not None else None,
        )

    def process_packets(self, packets: Dict[int, Any], *, output_size: tuple[int, int] | None = None) -> BridgeResult:
        if sorted(packets) != [0, 1, 2, 3]:
            return BridgeResult(
                status=UnwrapStatus.INVALID_INPUT.value,
                image=None,
                message="四路钢管图片不完整，无法调用展开模块",
                elapsed_ms=0.0,
                hole_count=0,
                bounds=(),
                input_shapes=(),
            )

        raw_arrays: List[np.ndarray] = []
        shapes: List[Tuple[int, int]] = []
        for slot in range(4):
            packet = packets[slot]
            expected = int(packet.width) * int(packet.height)
            data = packet.data
            if expected <= 0 or len(data) < expected:
                return BridgeResult(
                    status=UnwrapStatus.INVALID_INPUT.value,
                    image=None,
                    message="相机 %d 图像数据不足" % (slot + 1),
                    elapsed_ms=0.0,
                    hole_count=0,
                    bounds=(),
                    input_shapes=tuple(shapes),
                )
            image = np.frombuffer(data, dtype=np.uint8, count=expected).reshape(
                int(packet.height), int(packet.width)
            )
            if not isinstance(data, bytes):
                image = image.copy()
            raw_arrays.append(image)
            shapes.append((int(packet.width), int(packet.height)))

        def prepare_one(slot: int) -> Tuple[np.ndarray, Tuple[int, int]]:
            img = self._apply_contrast(slot, raw_arrays[slot])
            return img, _estimate_vertical_bounds(img)

        bounds_list: List[Tuple[int, int]] = []
        try:
            executor = self.localization_executor
            if executor is not None:
                futures = {}
                for slot in range(1, 4):
                    try:
                        futures[slot] = executor.submit(prepare_one, slot)
                    except RuntimeError:
                        break
                try:
                    prepared: List[Optional[Tuple[np.ndarray, Tuple[int, int]]]] = [None] * 4
                    prepared[0] = prepare_one(0)
                    for slot in range(1, 4):
                        fut = futures.get(slot)
                        if fut is not None:
                            try:
                                prepared[slot] = fut.result()
                            except CancelledError:
                                prepared[slot] = prepare_one(slot)
                        else:
                            prepared[slot] = prepare_one(slot)
                finally:
                    for fut in futures.values():
                        if not fut.done():
                            try:
                                fut.exception()
                            except CancelledError:
                                pass
                arrays = [item[0] for item in prepared]  # type: ignore[index]
                bounds_list = [item[1] for item in prepared]  # type: ignore[index]
            else:
                arrays = [self._apply_contrast(slot, raw_arrays[slot]) for slot in range(4)]
                for image in arrays:
                    bounds_list.append(_estimate_vertical_bounds(image))
            bounds_list = _reconcile_vertical_bounds(arrays, bounds_list)
            recipe = self._build_recipe(arrays, bounds_list, output_size)
            result = TubeUnwrapper(recipe).process(arrays, localization_executor=self.localization_executor)
        except Exception as exc:
            return BridgeResult(
                status=UnwrapStatus.REVIEW.value,
                image=None,
                message=str(exc),
                elapsed_ms=0.0,
                hole_count=0,
                bounds=tuple((0.0, 0.0, float(top), float(bottom)) for top, bottom in bounds_list),
                input_shapes=tuple(shapes),
            )

        seam = None
        image = result.image
        seam_ms = 0.0
        if image is not None and result.status == UnwrapStatus.OK:
            started = perf_counter()
            image, seam = present_panorama(image, result.holes, self.config.get("panorama_seam", "auto"))
            seam_ms = (perf_counter() - started) * 1000.0
        calibration_bounds = result.camera_bounds or tuple(
            (float(camera.left), float(camera.right), float(camera.top), float(camera.bottom))
            for camera in recipe.cameras
        )
        return BridgeResult(
            status=result.status.value,
            image=image,
            panorama_seam=seam,
            message=result.message,
            elapsed_ms=float(result.elapsed_ms) + seam_ms,
            hole_count=len(result.holes),
            bounds=calibration_bounds,
            input_shapes=tuple(shapes),
            phase_calibration_id=result.phase_calibration_id,
        )

"""Locate the tube in each camera and map between image and surface pixels."""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraCalibration:
    """Silhouette in camera pixels; phase is the frontal column in the calibrated reference panorama."""

    left: float
    right: float
    top: float
    bottom: float
    phase: float
    perspective: float = 0.09
    search_x: int = 32
    search_y: int = 54

    def __post_init__(self) -> None:
        if not np.isfinite((self.left, self.right, self.top, self.bottom,
                            self.phase, self.perspective)).all():
            raise ValueError("Camera calibration must contain finite numbers")
        if self.left >= self.right or self.top >= self.bottom:
            raise ValueError("Camera calibration bounds are reversed or empty")
        if not 0 <= self.perspective < 1:
            raise ValueError("Camera perspective must be in [0, 1)")
        if any(not isinstance(span, int) or span < 4 for span in (self.search_x, self.search_y)):
            raise ValueError("Camera search windows must be integers of at least 4 pixels")

    @property
    def center(self) -> float:
        return (self.left + self.right) / 2

    @property
    def radius(self) -> float:
        return (self.right - self.left) / 2


@dataclass(frozen=True)
class BodyGeometry:
    """Current side boundaries and cubic end curves in source image coordinates."""

    left: np.ndarray
    right: np.ndarray
    top: float
    bottom: float
    top_curve: np.ndarray
    bottom_curve: np.ndarray
    # Center and radius used for projection when the measured width is unstable.
    projection_profile: tuple[np.ndarray, np.ndarray] | None = None


def _gradient(image: np.ndarray, dx: int, dy: int) -> np.ndarray:
    blurred = cv2.GaussianBlur(image, (5, 5), 1)
    return cv2.Sobel(blurred, cv2.CV_16S, dx, dy, ksize=3)


def _restore_supported_runs(
    points: np.ndarray, reference: np.ndarray, displaced: np.ndarray, recovered: np.ndarray,
    gradient: np.ndarray, persistent: np.ndarray, floors: tuple[float, float], *, min_rows: int,
) -> None:
    anchors = np.flatnonzero(np.abs(points - reference) <= 7)
    columns = np.rint(points[anchors]).astype(np.intp)
    anchor_signal = np.column_stack((gradient[anchors, columns], persistent[anchors, columns]))
    validated = (anchor_signal >= floors).all(axis=1)
    anchors, anchor_signal = anchors[validated], anchor_signal[validated]
    signal = np.column_stack((gradient[displaced, recovered], persistent[displaced, recovered]))
    half_floors = np.asarray(floors) * 0.5
    splits = np.flatnonzero(np.diff(displaced) > 1) + 1
    for run in np.split(np.arange(len(displaced)), splits):
        if run.size < min_rows:
            continue
        start, stop = displaced[run[0]], displaced[run[-1]] + 1
        before, first, last, after = np.searchsorted(anchors, (start-256, start, stop, stop+256))
        if min(first-before, after-last) < 8:
            continue
        # A weak line next to the tube must resemble the confirmed edge on both sides.
        shoulder = np.minimum(np.median(anchor_signal[before:first], axis=0),
                              np.median(anchor_signal[last:after], axis=0))
        threshold = np.maximum(half_floors, 0.45 * shoulder)
        matched = run[(signal[run] >= threshold).all(axis=1)]
        if matched.size < max(2, 0.8 * run.size):
            continue
        points[displaced[matched]] = recovered[matched]
        # Bridge brief losses of contrast between verified samples of the same edge.
        gaps = np.diff(matched)
        for index in np.flatnonzero((gaps > 1) & (gaps <= 25)):
            start, stop = matched[index:index+2]
            points[displaced[start+1:stop]] = np.linspace(
                recovered[start], recovered[stop], stop-start+1,
            )[1:-1]


def _sliding_extremum_1d(arr: np.ndarray, window: int, *, maximum: bool) -> np.ndarray:
    """Exact Van Herk-Gil-Werman O(N) 1-D sliding min/max matching OpenCV BORDER_REPLICATE."""
    n = arr.shape[0]
    if window <= 1 or n <= 1:
        return arr.copy()
    pad = window // 2
    padded = np.empty(n + 2 * pad, dtype=arr.dtype)
    padded[:pad] = arr[0]
    padded[pad:pad + n] = arr
    padded[pad + n:] = arr[-1]
    m = padded.shape[0]
    rem = m % window
    if rem:
        full = np.empty(m + (window - rem), dtype=arr.dtype)
        full[:m] = padded
        full[m:] = padded[-1]
    else:
        full = padded
    blocks = full.reshape(-1, window)
    acc = np.maximum.accumulate if maximum else np.minimum.accumulate
    prefix = acc(blocks, axis=1)
    suffix = acc(blocks[:, ::-1], axis=1)[:, ::-1]
    out_start = suffix.ravel()[:n]
    out_end = prefix.ravel()[window - 1:window - 1 + n]
    return np.maximum(out_start, out_end) if maximum else np.minimum(out_start, out_end)


def _morph_open_1d(arr: np.ndarray, radius: int) -> np.ndarray:
    window = 2 * radius + 1
    eroded = _sliding_extremum_1d(arr, window, maximum=False)
    return _sliding_extremum_1d(eroded, window, maximum=True)


def _restore_outer_edge(
    points: np.ndarray, gradient: np.ndarray, persistent: np.ndarray, sign: int,
    persistent_floor: float, strength_floor: float,
) -> None:
    extent = np.ptp(points)
    if len(points) <= 300 or extent < 6:
        return
    # Signed inward jumps are peaks. Use a wider longitudinal window for a
    # stripe that suppressed the outer edge for longer than the short pass,
    # and repair shorter 6..24 px transition shoulders when the true outer
    # silhouette still has full-strength gradient and persistent support.
    long_radius = max(300, len(points) // 12)
    for radius, jump, search, signal_fraction, min_rows in (
        (150, 30, 5, 1.0, 1),
        (long_radius, 24, 7, 0.5, 1),
        (150, 6, 5, 1.0, 1),
        (long_radius, 6, 5, 1.0, 1),
        (long_radius, 10, 5, 0.5, 64),
    ):
        if len(points) <= 2 * radius or extent < jump:
            continue
        signed = points * sign
        envelope = _morph_open_1d(signed, radius)
        # Both shoulders of the jump must lie on the imaged body.
        displaced = np.flatnonzero(signed[radius:-radius] - envelope[radius:-radius] >= jump) + radius
        if displaced.size == 0:
            continue

        centers = np.rint(envelope[displaced] * sign).astype(np.intp)
        columns = np.clip(centers[:, None] + np.arange(-search, search + 1), 2, gradient.shape[1] - 3)
        supported = persistent[displaced[:, None], columns] >= persistent_floor * signal_fraction
        scores = np.where(supported, gradient[displaced[:, None], columns], np.iinfo(gradient.dtype).min)
        best = scores.argmax(axis=1)
        row_indices = np.arange(len(displaced))
        proven = scores[row_indices, best] >= strength_floor * signal_fraction
        recovered = columns[row_indices, best]
        if signal_fraction == 1.0:
            points[displaced[proven]] = recovered[proven]
        _restore_supported_runs(points, envelope * sign, displaced, recovered,
                                gradient, persistent, (strength_floor, persistent_floor), min_rows=min_rows)


def _side_boundary(
    image: np.ndarray, rows: np.ndarray, x: int, span: int, sign: int, *,
    edge_gain: float = 1.0, _side_cache: dict | None = None,
) -> np.ndarray:
    start = x - span
    cache_key = (int(rows[0]), int(rows[-1]), int(x), int(span), int(sign))
    cached = _side_cache.get(cache_key) if _side_cache is not None else None
    if cached is not None:
        gradient, persistent, row_max, row_cap = cached
    else:
        region = image[rows[0]-3:rows[-1]+4, start-3:x+span+4]
        gradient = sign * _gradient(region, 1, 0)[3:-3, 3:-3]
        # An interior mark can be stronger than the silhouette on individual rows.
        # Find the outermost persistent edge first, then refine close to that edge.
        persistent = gradient.astype(np.float32)
        for _ in range(3):
            cv2.blur(persistent, (1, 133), dst=persistent)
        row_max = persistent.max(axis=1, keepdims=True)
        row_cap = float(np.median(row_max)) * 1.25
        if _side_cache is not None:
            _side_cache[cache_key] = (gradient, persistent, row_max, row_cap)
    persistent_floor, strength_floor = 25 / edge_gain, 40 / edge_gain
    # Cap localized interior glare spikes so they cannot push the relative
    # threshold above a steady outer silhouette edge on those rows.
    threshold = np.maximum(persistent_floor, np.minimum(row_max, row_cap) * 0.44)
    candidates = persistent >= threshold
    candidates[:, :2] = False
    candidates[:, 2 * span - 1:] = False
    if sign > 0:
        outer = candidates.argmax(axis=1)
    else:
        outer = gradient.shape[1] - 1 - candidates[:, ::-1].argmax(axis=1)
    row_indices = np.arange(len(rows))
    has_edge = candidates[row_indices, outer]
    nearby = np.clip(outer[:, None] + np.arange(-5, 6), 0, gradient.shape[1] - 1)
    nearby_gradients = gradient[row_indices[:, None], nearby]
    best = nearby_gradients.argmax(axis=1)
    peaks = nearby[row_indices, best]
    strengths = nearby_gradients[row_indices, best]
    usable = has_edge & (strengths >= strength_floor) & (peaks > 1) & (peaks < 2 * span - 1)
    if usable.mean() < 0.70:
        raise ValueError("Tube side edge is weak or outside the calibrated search window")

    points = np.interp(rows, rows[usable], peaks[usable]).astype(np.float32)
    _restore_outer_edge(points, gradient, persistent, sign, persistent_floor, strength_floor)
    points = cv2.medianBlur(np.rint(points).astype(np.uint16)[:, None], 5)
    smoothed = cv2.GaussianBlur(points.astype(np.float32), (1, 111), 18.5).ravel()
    return np.interp(np.arange(image.shape[0]), rows, smoothed + start).astype(np.float32)


def _end_curve(
    image: np.ndarray,
    calibration: CameraCalibration,
    columns: np.ndarray,
    nominal_y: float,
    sign: int,
) -> np.ndarray:
    y = round(nominal_y)
    span = calibration.search_y
    region = image[y-span-3:y+span+4, columns[0]-3:columns[-1]+4]
    gradient = sign * _gradient(region, 0, 1)[3:-3, 3:-3]
    peaks = gradient.argmax(axis=0)
    strengths = gradient[peaks, np.arange(len(columns))]
    x = (columns - calibration.center) / calibration.radius
    positions = peaks + y - span
    usable = (strengths >= max(32, np.percentile(strengths, 25)))
    usable &= (peaks > 1) & (peaks < 2 * span - 1)
    for _ in range(4):
        if usable.mean() < 0.45 or np.ptp(x[usable]) < 0.95:
            raise ValueError("Tube end edge has insufficient support in the search window")
        curve = np.polynomial.polynomial.polyfit(x[usable], positions[usable], 3)
        residual = np.abs(np.polynomial.polynomial.polyval(x, curve) - positions)
        usable &= residual < max(2.0, 2 * np.percentile(residual[usable], 70))
    if usable.mean() < 0.45 or np.ptp(x[usable]) < 0.95:
        raise ValueError("Tube end profile could not be fitted reliably")
    return np.polynomial.polynomial.polyfit(x[usable], positions[usable], 3).astype(np.float32)


def _axial_trend(values: np.ndarray, quantile: float = 0.5, *, radius: int | None = None) -> np.ndarray:
    """Estimate slow changes along the tube without following local edge dropouts."""
    count = len(values)
    span = max(16, count // 12) if radius is None else max(16, radius)
    knots = np.linspace(0, count - 1, min(25, count), dtype=np.intp)
    samples = [np.quantile(values[max(0, k - span):min(count, k + span + 1)], quantile) for k in knots]
    return np.interp(np.arange(count), knots, samples).astype(np.float32)


def _fit_projection_profile(
    left: np.ndarray, right: np.ndarray, rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    width = right[rows] - left[rows]
    # Local edge dropouts mostly shrink the observed width. Use a wide window
    # and upper quantile so sustained or end-adjacent dropouts do not drag the
    # reference width downward.
    expected_width = _axial_trend(width, 0.75, radius=max(16, len(width) // 4))
    tolerance = max(2.5, 0.006 * float(np.median(expected_width)))
    if np.max(np.abs(width - expected_width)) < tolerance:
        return None

    row_axis = np.arange(len(left))
    # Estimate the axial center trend from width-consistent anchor rows so a long
    # one-sided edge dropout cannot pull the center prior off-axis.
    raw_center = (left[rows] + right[rows]) * 0.5
    reliable = np.abs(width - expected_width) <= max(tolerance, 4.0)
    if reliable.mean() >= 0.35:
        clean_center = np.interp(rows, rows[reliable], raw_center[reliable]).astype(np.float32)
    else:
        clean_center = raw_center
    expected_center = _axial_trend(clean_center)
    prior = np.interp(row_axis, rows, expected_center).astype(np.float32)
    radius = np.interp(row_axis, rows, expected_width * 0.5).astype(np.float32)
    left_center, right_center = left + radius, right - radius
    # Each side proposes a center using the same scale. When one side wanders,
    # favor the one that follows the axial trend. Two agreeing sides retain motion.
    left_weight = 1 / (1 + ((left_center - prior) * 0.5)**4)
    right_weight = 1 / (1 + ((right_center - prior) * 0.5)**4)
    center = (left_center * left_weight + right_center * right_weight) / (left_weight + right_weight)
    center.flags.writeable = False
    radius.flags.writeable = False
    return center, radius


def locate_body(
    image: np.ndarray, calibration: CameraCalibration, *,
    edge_gain: float = 1.0, _side_cache: dict | None = None,
) -> BodyGeometry:
    """Fit the side and end profiles. Raise ValueError if a profile is unreliable."""
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Tube localization requires a 2-D uint8 image")
    h, w = image.shape
    xl, xr, yt, yb = map(round, (calibration.left, calibration.right,
                                 calibration.top, calibration.bottom))
    sx, sy = calibration.search_x, calibration.search_y
    if xl - sx < 3 or xr + sx + 3 >= w or yt - sy < 3 or yb + sy + 3 >= h:
        raise ValueError("Calibrated silhouette search windows exceed the input image")
    if xr - xl < 35 or yb - yt <= 2 * (sy + 30) + 8:
        raise ValueError("Calibrated silhouette is too small for the configured search windows")

    rows = np.arange(yt + sy + 30, yb - sy - 30)
    left = _side_boundary(image, rows, xl, sx, 1, edge_gain=edge_gain, _side_cache=_side_cache)
    right = _side_boundary(image, rows, xr, sx, -1, edge_gain=edge_gain, _side_cache=_side_cache)
    widths = (right - left)[rows]
    if np.mean((0.8 * (xr - xl) <= widths) & (widths <= 1.2 * (xr - xl))) < 0.95:
        raise ValueError("Observed tube width is inconsistent with its calibration")

    columns = np.arange(xl + 15, xr - 14)
    top_curve = _end_curve(image, calibration, columns, calibration.top, 1)
    bottom_curve = _end_curve(image, calibration, columns, calibration.bottom, -1)
    test_x = np.linspace(-1, 1, 33)
    lengths = np.polynomial.polynomial.polyval(test_x, bottom_curve - top_curve)
    if np.any(np.abs(lengths - (yb - yt)) > 2 * sy):
        raise ValueError("Observed tube length is inconsistent with its calibration")

    for array in (left, right, top_curve, bottom_curve):
        array.flags.writeable = False
    projection = _fit_projection_profile(left, right, rows)
    return BodyGeometry(left, right, float(top_curve[0]), float(bottom_curve[0]),
                        top_curve, bottom_curve, projection)


def _recenter_side_search(
    image: np.ndarray, calibration: CameraCalibration, *, edge_gain: float,
) -> CameraCalibration:
    inset = calibration.search_y + 30
    start = round(calibration.top) + inset
    stop = round(calibration.bottom) - inset
    if not 0 <= start < stop <= image.shape[0]:
        raise ValueError("Tube ends leave no interior rows for automatic side search")

    rows = np.linspace(start, stop - 1, min(129, stop - start), dtype=np.intp)
    sampled = cv2.GaussianBlur(image[rows], (5, 1), 1)
    # Leave room for the side fitter's minimum search window and padding.
    margin = 7
    if image.shape[1] < 2 * margin + 36:
        raise ValueError("Image is too narrow for automatic side search")
    gradient = cv2.Sobel(sampled, cv2.CV_16S, 1, 0, ksize=3)[:, margin:-margin]
    profile = np.median(gradient, axis=0)
    left, right = int(profile.argmax()), int(profile.argmin())
    if right - left < 35 or profile[left] < 25 / edge_gain or profile[right] > -25 / edge_gain:
        # A slanted edge can be strong in each row but weak at any fixed column.
        left_peaks, right_peaks = gradient.argmax(axis=1), gradient.argmin(axis=1)
        samples = np.arange(len(rows))
        usable = ((right_peaks - left_peaks >= 35)
                  & (gradient[samples, left_peaks] >= 40 / edge_gain)
                  & (gradient[samples, right_peaks] <= -40 / edge_gain))
        if usable.mean() < 0.70:
            raise ValueError("Could not find two persistent tube side edges")
        left = round(float(np.median(left_peaks[usable])))
        right = round(float(np.median(right_peaks[usable])))
    left += margin
    right += margin

    span = min(calibration.search_x, left - 3, image.shape[1] - right - 4, (right - left) // 4)
    return replace(calibration, left=float(left), right=float(right), search_x=span)


def _recenter_from_ends(image: np.ndarray, calibration: CameraCalibration) -> CameraCalibration:
    """Use the shared footprint of both ends to seed the outer side edges."""
    inner = max(3, calibration.search_y // 5)
    outer = max(inner + 3, 3 * calibration.search_y // 4)
    top, bottom = round(calibration.top), round(calibration.bottom)
    if top < outer or bottom + outer > image.shape[0] or bottom - top <= 2 * outer:
        raise ValueError("Tube ends leave insufficient rows for independent side search")

    def onset(row: int, sign: int) -> np.ndarray:
        before = np.median(image[row - outer:row - inner], axis=0)
        after = np.median(image[row + inner:row + outer], axis=0)
        change = (sign * (after - before)).astype(np.float32)
        return cv2.blur(change[None, :], (11, 1)).ravel()

    support = np.minimum(onset(top, 1), onset(bottom, -1)) >= 6
    gap = max(3, 2 * round(calibration.radius * .2) + 1)
    filled = cv2.morphologyEx(
        support[None, :].astype(np.uint8), cv2.MORPH_CLOSE,
        np.ones((1, gap), dtype=np.uint8),
    ).ravel()
    columns = np.flatnonzero(filled)
    candidates = [
        (int(support[span].sum()), int(span[0]), int(span[-1]))
        for span in np.split(columns, np.flatnonzero(np.diff(columns) != 1) + 1)
        if span.size >= 36 and support[span].mean() >= .70
    ]
    if not candidates:
        raise ValueError("Tube ends do not support a common outer span")
    candidates.sort(reverse=True)
    strongest, left, right = candidates[0]
    if len(candidates) > 1 and candidates[1][0] >= .8 * strongest:
        raise ValueError("Tube ends support more than one outer span")
    span = min(calibration.search_x, max(12, round(.09 * (right - left))),
               left - 3, image.shape[1] - right - 4)
    return replace(calibration, left=float(left), right=float(right), search_x=span)


def _covers_end_footprint(body: BodyGeometry, ends: CameraCalibration, search_y: int) -> bool:
    """Reject fits locked onto an interior stripe when both ends confirm a wider body."""
    tol = max(14.0, 0.04 * (ends.right - ends.left))
    inset = search_y + 30
    top = int(np.clip(round(body.top) + inset, 0, len(body.left) - 1))
    bottom = int(np.clip(round(body.bottom) - inset, 0, len(body.left) - 1))
    return (max(float(body.left[top]), float(body.left[bottom])) <= ends.left + tol
            and min(float(body.right[top]), float(body.right[bottom])) >= ends.right - tol)


def _window_can_cover_end_footprint(calibration: CameraCalibration, ends: CameraCalibration) -> bool:
    """Fast exact bound: every point from _side_boundary stays in [x - sx, x + sx]."""
    tol = max(14.0, 0.04 * (ends.right - ends.left))
    xl, xr = round(calibration.left), round(calibration.right)
    sx = calibration.search_x
    return (xl - sx <= ends.left + tol) and (xr + sx >= ends.right - tol)


def locate_body_with_fallback(
    image: np.ndarray, calibration: CameraCalibration,
) -> tuple[BodyGeometry, CameraCalibration]:
    """Locate the tube and use both ends to resolve ambiguous side searches."""
    ends: CameraCalibration | None = None
    ends_error: str | None = None
    try:
        ends = _recenter_from_ends(image, calibration)
    except ValueError as error:
        ends_error = str(error)

    side_cache: dict = {}
    errors = []
    for edge_gain in (1.0, 2.0):
        for recenter in (False, True):
            try:
                adjusted = (_recenter_side_search(image, calibration, edge_gain=edge_gain)
                            if recenter else calibration)
                if recenter and not .8 * calibration.radius <= adjusted.radius <= 1.2 * calibration.radius:
                    # A strong stripe can yield two internal edges. A large width change
                    # requires independent support from the tube ends.
                    raise ValueError("Recentered tube width needs support from both ends")
                if ends is not None and not _window_can_cover_end_footprint(adjusted, ends):
                    raise ValueError("Located side edges do not cover the tube end footprint")
                body = locate_body(image, adjusted, edge_gain=edge_gain, _side_cache=side_cache)
                if ends is not None and not _covers_end_footprint(body, ends, adjusted.search_y):
                    raise ValueError("Located side edges do not cover the tube end footprint")
                return body, adjusted
            except ValueError as error:
                errors.append(str(error))
    if ends is None:
        if ends_error is not None:
            errors.append(ends_error)
    else:
        # The ends establish the footprint before the fitter tries weaker side gradients.
        for edge_gain in (1.0, 2.0, 4.0):
            try:
                return locate_body(image, ends, edge_gain=edge_gain, _side_cache=side_cache), ends
            except ValueError as error:
                errors.append(str(error))
    raise ValueError(f"{errors[0]}; automatic side search failed: {errors[-1]}")


def _row_profiles(
    body: BodyGeometry, row_fraction: np.ndarray, trim: float,
) -> tuple[np.ndarray, np.ndarray]:
    y = body.top + trim + row_fraction * (body.bottom - body.top - 2 * trim)
    lower = np.clip(y.astype(np.intp), 0, len(body.left) - 2)
    fraction = y - lower.astype(np.float32)
    if body.projection_profile is not None:
        center, radius = body.projection_profile
        return (center[lower] + fraction * (center[lower + 1] - center[lower]),
                radius[lower] + fraction * (radius[lower + 1] - radius[lower]))
    left = body.left[lower] + fraction * (body.left[lower + 1] - body.left[lower])
    right = body.right[lower] + fraction * (body.right[lower + 1] - body.right[lower])
    return (left + right) * 0.5, (right - left) * 0.5


def _evaluate_curve(coordinate: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    result = coefficients[3] * coordinate
    result += coefficients[2]
    result *= coordinate
    result += coefficients[1]
    result *= coordinate
    result += coefficients[0]
    return result


def source_coordinates(
    body: BodyGeometry,
    calibration: CameraCalibration,
    projected_ratio: np.ndarray,
    output_rows: np.ndarray,
    trim: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return OpenCV remap grids for the supplied projection ratios and row fractions."""
    row_fraction = np.asarray(output_rows, dtype=np.float32)
    ratios = np.asarray(projected_ratio, dtype=np.float32)
    center, radius = _row_profiles(body, row_fraction, trim)
    map_x = radius[:, None] * ratios[None, :]
    map_x += center[:, None]
    normalized_x = map_x - calibration.center
    normalized_x /= calibration.radius
    start = _evaluate_curve(normalized_x, body.top_curve)
    start += trim
    map_y = _evaluate_curve(normalized_x, body.bottom_curve)
    map_y -= trim
    map_y -= start
    map_y *= row_fraction[:, None]
    map_y += start
    return map_x, map_y


def project_contour(
    points: np.ndarray,
    body: BodyGeometry,
    calibration: CameraCalibration,
    width: int,
    height: int,
    trim: float,
) -> tuple[np.ndarray, float]:
    """Map camera contour points to wrapped panorama pixels and report frontality."""
    x, y = np.asarray(points, dtype=np.float32).T
    normalized_x = (x - calibration.center) / calibration.radius
    start = _evaluate_curve(normalized_x, body.top_curve) + trim
    end = _evaluate_curve(normalized_x, body.bottom_curve) - trim
    row_fraction = (y - start) / (end - start)
    center, radius = _row_profiles(body, np.clip(row_fraction, 0, 1), trim)
    ratio = np.clip((x - center) / radius, -1, 1)

    # Rearranging the perspective model yields a sine with a phase offset.
    k = calibration.perspective
    s = np.float32(np.sqrt(1 - k * k))
    offset = k * ratio
    angle = np.arcsin(np.clip(ratio / np.hypot(s, offset), -1, 1)) - np.arctan2(offset, s)
    panorama_x = (calibration.phase + angle * (width / (2 * np.pi))) % width
    panorama_y = row_fraction * (height - 1)
    return np.column_stack((panorama_x, panorama_y)), float(np.cos(angle).mean())

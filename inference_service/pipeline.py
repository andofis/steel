"""YOLO-World mask decoding and cylindrical panorama projection."""

from dataclasses import dataclass
from math import ceil

import cv2
import numpy as np

from tube_unwrap.tile_detection import (
    STEP_X,
    STEP_Y,
    TILE,
    WORKING_SIZE,
    TileBox,
    merge_holes,
    project_tile_box,
)

WORK_WIDTH, WORK_HEIGHT = WORKING_SIZE
WINDOWS = tuple(
    (x, y)
    for y in sorted({*range(0, WORK_HEIGHT - TILE + 1, STEP_Y), WORK_HEIGHT - TILE})
    for x in range(0, WORK_WIDTH, STEP_X)
)
CONFIDENCE = 0.25
MAX_MASK_BYTES = 64 * 1024 * 1024
EDGE_CONTACT = 4
STRIP_CONTEXT = 16
EDGE_FRAGMENT_SCORE = 0.60
FRAGMENT_MASK_COVERAGE = 0.70
COMPLEMENTARY_MASK_COVERAGE = 0.55


class MaskBudgetExceeded(ValueError):
    """The panorama produced more candidate mask data than the service can retain."""


@dataclass
class PackedMask:
    origin: tuple[int, int]
    shape: tuple[int, int]
    bits: np.ndarray

    def unpack(self):
        rows, cols = self.shape
        return np.unpackbits(self.bits, count=rows * cols).reshape(self.shape)


_INV_255 = np.float32(1 / 255)


def fill_model_inputs(padded, windows, out):
    """Fill a preallocated (N, 3, TILE, TILE) float32 buffer directly from horizontally wrapped image."""
    for i, (x, y) in enumerate(windows):
        np.multiply(padded[y:y + TILE, x:x + TILE], _INV_255, out=out[i, 0])
        out[i, 1] = out[i, 0]
        out[i, 2] = out[i, 0]
    return out


def model_inputs(canonical, windows):
    padded = cv2.copyMakeBorder(canonical, 0, 0, 0, TILE, cv2.BORDER_WRAP)
    inputs = np.empty((len(windows), 3, TILE, TILE), dtype=np.float32)
    return fill_model_inputs(padded, windows, inputs)


def tile_masks(tile, boxes, scores, coefficients, prototypes):
    cand = np.flatnonzero((scores > CONFIDENCE) & (scores <= 1))
    if not cand.size:
        return
    cand_boxes = boxes[cand]
    valid = (
        np.isfinite(cand_boxes).all(axis=1)
        & (cand_boxes[:, 2] > cand_boxes[:, 0])
        & (cand_boxes[:, 3] > cand_boxes[:, 1])
    )
    anchors = cand[valid]
    if not anchors.size:
        return

    raw_boxes = boxes[anchors].astype(np.float32)
    tile_scores = scores[anchors].astype(np.float32)
    rectangles = raw_boxes.copy()
    rectangles[:, 2:] -= rectangles[:, :2]
    indices = cv2.dnn.NMSBoxes(rectangles.tolist(), tile_scores.tolist(), CONFIDENCE, 0.70)
    indices = np.asarray(indices, dtype=np.intp).ravel()[:300]
    if not indices.size:
        return

    proto = prototypes.astype(np.float32, copy=False)
    weights = coefficients[anchors[indices]].astype(np.float32, copy=False)
    logits = cv2.gemm(weights, proto.reshape(proto.shape[0], -1), 1, None, 0)
    np.clip(logits, -80, 80, out=logits)
    probabilities = 1 / (1 + np.exp(-logits))
    for box, score, probability in zip(raw_boxes[indices], tile_scores[indices], probabilities, strict=True):
        left, top, right, bottom = np.clip(box, 0, TILE)
        x1, y1, x2, y2 = map(ceil, (left, top, right, bottom))
        if x1 == x2 or y1 == y2:
            continue
        # The benchmark interpolates probabilities before thresholding and applies the box at pixel indices.
        resized = cv2.resize(probability.reshape(proto.shape[1:]), (TILE, TILE), interpolation=cv2.INTER_LINEAR)
        mask = resized[y1:y2, x1:x2] > 0.5
        if mask.any():
            key = project_tile_box(tile, (left, top, right, bottom, score), *WORKING_SIZE, TILE)
            yield key, PackedMask((x1, y1), mask.shape, np.packbits(mask))


def _working_origin(tile, origin):
    return tile[0] + origin[0], tile[1] + origin[1]


def display_hole(box, mask, origin, width, height, cut_x):
    native_x, native_y = _working_origin(box.tile, origin)
    # Keep the seam arithmetic integral until projection, including cuts inside a working-grid pixel.
    first_edge = native_x * width - cut_x * WORK_WIDTH
    last_edge = first_edge + mask.shape[1] * width
    period = width * WORK_WIDTH
    max_x, max_y = np.nextafter([float(width), float(height)], 0)
    contours = []
    for band in range(first_edge // period, (last_edge - 1) // period + 1):
        left = band * period
        start = max(0, (left - first_edge) // width)
        stop = min(mask.shape[1], -((first_edge - left - period) // width))
        # A 2x raster gives even a one-pixel mask four vertices on the cell edges.
        doubled = np.repeat(np.repeat(mask[:, start:stop], 2, axis=0), 2, axis=1)
        outlines, _ = cv2.findContours(doubled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for outline in outlines:
            edges = (outline[:, 0] + 1) // 2
            x = ((edges[:, 0] + start) * width + first_edge - left) / WORK_WIDTH
            y = (edges[:, 1] + native_y) * (height / WORK_HEIGHT)
            points = np.column_stack((np.clip(x, 0, max_x), np.clip(y, 0, max_y)))
            distinct = (points != np.roll(points, 1, axis=0)).any(axis=1)
            contours.append(points[distinct].tolist())

    moments = cv2.moments(mask, binaryImage=True)
    pixels = moments["m00"]
    center_x = (moments["m10"] / pixels + 0.5) * width + first_edge
    center_y = (moments["m01"] / pixels + 0.5 + native_y) * (height / WORK_HEIGHT)
    return {
        "score": box.score,
        "center": [min(max_x, (center_x % period) / WORK_WIDTH), min(max_y, center_y)],
        "contours": contours,
        "area": pixels * (width / WORK_WIDTH) * (height / WORK_HEIGHT),
    }


def _overlap_arrays(pixels, origin, other_pixels, other_origin):
    """Return foreground overlap and the first mask's offset into the second mask's grid."""
    x, y = origin
    rows, cols = pixels.shape
    other_x, other_y = other_origin
    other_rows, other_cols = other_pixels.shape
    top, bottom = max(y, other_y), min(y + rows, other_y + other_rows)
    if top >= bottom:
        return 0, 0
    best_overlap, offset = 0, 0
    base = ((other_x - x) % WORK_WIDTH) + x
    for start in (base - WORK_WIDTH, base):
        left, right = max(x, start), min(x + cols, start + other_cols)
        if left >= right:
            continue
        part = pixels[top - y:bottom - y, left - x:right - x]
        complete = other_pixels[top - other_y:bottom - other_y, left - start:right - start]
        overlap = int(np.count_nonzero(part & complete))
        if overlap > best_overlap:
            best_overlap, offset = overlap, other_x - start
    return best_overlap, offset


def _overlap_with_full_mask(pixels, origin, full, full_origin):
    """Return the foreground overlap and the fragment's offset into the full mask's grid."""
    x, y = origin
    rows, cols = pixels.shape
    other_x, other_y = full_origin
    other_rows, other_cols = full.shape
    top, bottom = max(y, other_y), min(y + rows, other_y + other_rows)
    if top >= bottom:
        return 0, 0
    base = ((other_x - x) % WORK_WIDTH) + x
    if not any(max(x, start) < min(x + cols, start + other_cols) for start in (base - WORK_WIDTH, base)):
        return 0, 0
    return _overlap_arrays(pixels, origin, full.unpack(), full_origin)


def _has_interior_view(box, pixels, origin):
    """Return True when another tile sees the mask well inside its internal cuts."""
    offset_x, offset_y, width, height = cv2.boundingRect(pixels)
    if width <= 0 or height <= 0:
        return False
    left, top = origin[0] + offset_x, origin[1] + offset_y
    right, bottom = left + width, top + height
    for other_x, other_y in WINDOWS:
        interior_top = other_y + STRIP_CONTEXT if other_y > 0 else 0
        interior_bottom = other_y + TILE - STRIP_CONTEXT if other_y + TILE < WORK_HEIGHT else WORK_HEIGHT
        if (other_x, other_y) == box.tile or top < interior_top or bottom > interior_bottom:
            continue
        if any(other_x + STRIP_CONTEXT <= left + shift
               and right + shift <= other_x + TILE - STRIP_CONTEXT
               for shift in (-WORK_WIDTH, 0, WORK_WIDTH)):
            return True
    return False


def _combine_masks(origin, pixels, fragments):
    planes = [(origin, pixels), *fragments]
    left = min(x for (x, _), _ in planes)
    top = min(y for (_, y), _ in planes)
    right = max(x + p.shape[1] for (x, _), p in planes)
    bottom = max(y + p.shape[0] for (_, y), p in planes)
    merged = np.zeros((bottom - top, right - left), dtype=np.uint8)
    for (x, y), p in planes:
        x0, y0 = x - left, y - top
        merged[y0:y0 + p.shape[0], x0:x0 + p.shape[1]] |= p
    return (left, top), merged


def _resolve_edge_masks(kept, found):
    complete = [(key, found[key], _working_origin(key.tile, found[key].origin))
                for key in kept if not key.at_edge]
    discarded, joins = set(), {}
    for key in kept:
        if not key.at_edge:
            continue
        packed = found[key]
        pixels = packed.unpack()
        origin = _working_origin(key.tile, packed.origin)
        area = np.count_nonzero(pixels)
        matches = [(other, *_overlap_with_full_mask(pixels, origin, mask, full_origin))
                   for other, mask, full_origin in complete if other.tile != key.tile]
        if any(overlap >= FRAGMENT_MASK_COVERAGE * area for _, overlap, _ in matches):
            discarded.add(key)
            continue
        partners = [(other, offset) for other, overlap, offset in matches
                    if overlap >= COMPLEMENTARY_MASK_COVERAGE * area]
        if key.score >= EDGE_FRAGMENT_SCORE and len(partners) == 1 and partners[0][0].score >= key.score:
            other, offset = partners[0]
            joins.setdefault(other, []).append(((origin[0] + offset, origin[1]), pixels))
            discarded.add(key)
            continue
        # Reject internal tile-cut clippings when an overlapping interior view found nothing there.
        if not any(overlap > 0 for _, overlap, _ in matches) and _has_interior_view(key, pixels, origin):
            discarded.add(key)
    return discarded, joins


def _suppress_nested_masks(candidates):
    """Drop weaker duplicate detections whose masks are covered by a higher-confidence hole mask."""
    kept = []
    for candidate in sorted(candidates, key=lambda item: (-item[0].score, -item[3])):
        _, origin, pixels, area = candidate
        if area <= 0:
            continue
        if any(
            _overlap_arrays(pixels, origin, other_pixels, other_origin)[0] >= FRAGMENT_MASK_COVERAGE * area
            for _, other_origin, other_pixels, _ in kept
        ):
            continue
        kept.append(candidate)
    return kept


def segment(image, cut_x, runner):
    height, width = image.shape
    if (width, height) == WORKING_SIZE:
        padded = np.empty((WORK_HEIGHT, WORK_WIDTH + TILE), dtype=np.uint8)
        if cut_x:
            split = WORK_WIDTH - cut_x
            padded[:, :cut_x] = image[:, split:]
            padded[:, cut_x:WORK_WIDTH] = image[:, :split]
        else:
            padded[:, :WORK_WIDTH] = image
        padded[:, WORK_WIDTH:] = padded[:, :TILE]
    else:
        canonical = np.roll(image, cut_x, axis=1) if cut_x else image
        canonical = cv2.resize(canonical, WORKING_SIZE, interpolation=cv2.INTER_AREA)
        padded = cv2.copyMakeBorder(canonical, 0, 0, 0, TILE, cv2.BORDER_WRAP)

    found: dict[TileBox, PackedMask] = {}
    mask_bytes = 0
    batches = [WINDOWS[offset:offset + runner.batch_size] for offset in range(0, len(WINDOWS), runner.batch_size)]
    if hasattr(runner, "iter_batches"):
        batch_iter = runner.iter_batches(padded, batches, fill_model_inputs)
    else:
        buf = np.empty((runner.batch_size, 3, TILE, TILE), dtype=np.float32)

        def _serial_batches():
            for group in batches:
                batch_in = buf[:len(group)]
                fill_model_inputs(padded, group, batch_in)
                yield group, runner(batch_in)

        batch_iter = _serial_batches()

    for group, predictions in batch_iter:
        for tile, output in zip(group, zip(*predictions, strict=True), strict=True):
            for key, mask in tile_masks(tile, *output):
                mask_bytes += mask.bits.nbytes
                if mask_bytes > MAX_MASK_BYTES:
                    raise MaskBudgetExceeded("Panorama exceeds the candidate mask budget")
                found[key] = mask

    kept = merge_holes(list(found), WORK_WIDTH)
    discarded, joins = _resolve_edge_masks(kept, found)
    candidates = []
    for key in kept:
        if key in discarded:
            continue
        packed = found[key]
        origin, pixels = _working_origin(key.tile, packed.origin), packed.unpack()
        if key in joins:
            origin, pixels = _combine_masks(origin, pixels, joins[key])
        candidates.append((key, origin, pixels, int(np.count_nonzero(pixels))))
    holes = [
        display_hole(key, pixels, (origin[0] - key.tile[0], origin[1] - key.tile[1]), width, height, cut_x)
        for key, origin, pixels, _ in _suppress_nested_masks(candidates)
    ]
    return holes

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .types import Detection, expand_bbox


QR_RETRY_EXHAUSTED = "__QR_RETRY_EXHAUSTED__"


def _load_pyzbar():
    """Optional zbar-backed decoder. cv2.QRCodeDetector is notoriously weak
    against mild motion blur / low module contrast -- the classic "the code
    looks perfectly clear but decode fails" symptom. zbar decodes a large
    fraction of those frames. Board install: `pip install pyzbar` plus the
    system package `libzbar0` (apt). Missing -> silently unused."""
    try:
        from pyzbar import pyzbar  # type: ignore

        return pyzbar
    except Exception:
        return None


_PYZBAR = _load_pyzbar()


def _pyzbar_decode(roi) -> list["QRResult"]:
    if _PYZBAR is None or roi is None or getattr(roi, "size", 0) == 0:
        return []
    try:
        symbols = _PYZBAR.decode(roi)
    except Exception:
        return []
    results: list[QRResult] = []
    for symbol in symbols:
        try:
            text = symbol.data.decode("utf-8", errors="replace").strip()
        except Exception:
            continue
        if not text:
            continue
        points: tuple[tuple[float, float], ...] = ()
        polygon = getattr(symbol, "polygon", None)
        if polygon:
            try:
                points = tuple((float(p.x), float(p.y)) for p in polygon)
            except Exception:
                points = ()
        gong_id = extract_gong_id(text)
        results.append(QRResult(text, gong_id, gong_id is not None, points))
    return results


REFERENCE_QR_MODULES: dict[int, tuple[str, ...]] = {
    2: (
        "111111100011101111111",
        "100000100111101000001",
        "101110101000001011101",
        "101110100011001011101",
        "101110101111001011101",
        "100000101111101000001",
        "111111101010101111111",
        "000000000101000000000",
        "010010101101010110100",
        "101110011011000101011",
        "110110101101101110110",
        "001111001001011010000",
        "011001100000011001111",
        "000000001111111000101",
        "111111100000110000110",
        "100000100101100101010",
        "101110101101001111001",
        "101110100101100001011",
        "101110100011001110000",
        "100000101010011101000",
        "111111100100111001001",
    ),
    1: (
        "111111101011101111111",
        "100000101100101000001",
        "101110101110101011101",
        "101110101111001011101",
        "101110101110001011101",
        "100000100011001000001",
        "111111101010101111111",
        "000000001011000000000",
        "011010110001101011111",
        "100000001110101000110",
        "110100110001000011011",
        "110111011000101000010",
        "110000110110001011101",
        "000000001001110101000",
        "111111101001011101011",
        "100000100011010111000",
        "101110101011111101011",
        "101110100100001100110",
        "101110101100100011101",
        "100000101000001001010",
        "111111100010101011011",
    ),
}

_ALPHANUMERIC = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:"


@dataclass(frozen=True)
class QRResult:
    raw_text: str
    gong_id: int | None
    matched: bool
    points: tuple[tuple[float, float], ...] = ()


def extract_gong_id(text: str) -> int | None:
    normalized = text.strip()
    if not normalized:
        return None
    match = re.search(r"(?:pos|position|gong|id)?\s*[=:#-]?\s*([12])", normalized, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


class OpenCvQrScanner:
    def __init__(self, crop_padding_ratio: float = 0.20, debug_dir: Path | None = None):
        self.crop_padding_ratio = crop_padding_ratio
        self.debug_dir = debug_dir
        self.last_debug: dict[str, Any] = {}
        self._debug_seq = 0

    def scan_frame(self, frame, gong: Detection | tuple[float, float, float, float] | None = None) -> list[QRResult]:
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("OpenCV is required for QR scanning") from exc

        prefix = self._next_debug_prefix()
        self.last_debug = {"target_bbox": None, "roi_paths": [], "variant_paths": []}
        rois: list[tuple[str, Any]] = [("full", frame)]
        if gong is not None:
            bbox = gong.bbox if isinstance(gong, Detection) else gong
            frame_h, frame_w = frame.shape[:2]
            x1, y1, x2, y2 = expand_bbox(bbox, frame_w, frame_h, self.crop_padding_ratio)
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                return []
            self.last_debug["target_bbox"] = (x1, y1, x2, y2)
            rois = [("target", roi)]
            wide_x1, wide_y1, wide_x2, wide_y2 = expand_bbox(bbox, frame_w, frame_h, max(self.crop_padding_ratio, 0.85))
            wide_roi = frame[wide_y1:wide_y2, wide_x1:wide_x2]
            if wide_roi.size > 0 and wide_roi.shape[:2] != roi.shape[:2]:
                rois.append(("wide", wide_roi))
            rois.append(("full", frame))

        detector = cv2.QRCodeDetector()
        for roi_name, candidate_roi in rois:
            roi_path = _write_debug_image(cv2, self.debug_dir, f"{prefix}_{roi_name}.jpg", candidate_roi)
            if roi_path:
                self.last_debug["roi_paths"].append(roi_path)
            for variant_name, variant in _qr_roi_variants(cv2, candidate_roi):
                if variant_name != "raw":
                    variant_path = _write_debug_image(cv2, self.debug_dir, f"{prefix}_{roi_name}_{variant_name}.png", variant)
                    if variant_path:
                        self.last_debug["variant_paths"].append(variant_path)
                results = _scan_roi(detector, variant)
                if results:
                    return results

        return []

    def _next_debug_prefix(self) -> str:
        self._debug_seq += 1
        return f"qr_{self._debug_seq:06d}"


def _scan_roi(detector, roi) -> list[QRResult]:
    results: list[QRResult] = []

    zbar_results = _pyzbar_decode(roi)
    if zbar_results:
        matched = [result for result in zbar_results if result.matched]
        return matched or zbar_results

    if hasattr(detector, "detectAndDecodeMulti"):
        ok, decoded, points, _ = detector.detectAndDecodeMulti(roi)
        if ok:
            for idx, text in enumerate(decoded):
                raw_points = points[idx] if points is not None and len(points) > idx else None
                pts = _points_to_tuple(raw_points)
                decoded_text = text or _decode_version1_from_points(roi, raw_points)
                if not decoded_text:
                    continue
                gong_id = extract_gong_id(decoded_text)
                results.append(QRResult(decoded_text, gong_id, gong_id is not None, pts))

    if not results:
        text, points, _ = detector.detectAndDecode(roi)
        decoded_text = text or _decode_version1_from_points(roi, points)
        if decoded_text:
            gong_id = extract_gong_id(decoded_text)
            results.append(QRResult(decoded_text, gong_id, gong_id is not None, _points_to_tuple(points)))

    if not results:
        decoded_text = _decode_version1_from_axis_aligned_roi(roi)
        if decoded_text:
            gong_id = extract_gong_id(decoded_text)
            results.append(QRResult(decoded_text, gong_id, gong_id is not None, ()))

    if results:
        matched = [result for result in results if result.matched]
        return matched or results
    return results


def _qr_roi_variants(cv2, roi) -> list[tuple[str, Any]]:
    try:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
    except Exception:
        return [("raw", roi)]
    variants: list[tuple[str, Any]] = [("raw", roi), ("gray", gray)]
    height, width = gray.shape[:2]
    min_side = max(1, min(height, width))
    scale = 1.0
    if min_side < 160:
        scale = 3.0
    elif min_side < 260:
        scale = 2.0
    if scale > 1.0:
        resized = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        variants.append((f"scale{int(scale)}x", resized))
    else:
        resized = gray
    blurred = cv2.GaussianBlur(resized, (3, 3), 0)
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(
        resized,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        7,
    )
    variants.append(("otsu", otsu))
    variants.append(("adaptive", adaptive))
    try:
        # Unsharp mask: recovers a useful share of mildly motion-blurred
        # frames (the robot is often still settling on the first SCAN_QR
        # frames). Cheap: one Gaussian + one weighted add.
        soft = cv2.GaussianBlur(resized, (0, 0), 2.0)
        sharpened = cv2.addWeighted(resized, 1.6, soft, -0.6, 0)
        variants.append(("sharpen", sharpened))
    except Exception:
        pass
    variants.extend(_qr_frontalized_variants(cv2, resized))
    return variants


def _qr_frontalized_variants(cv2, image) -> list[tuple[str, Any]]:
    try:
        import numpy as np
    except ImportError:
        return []
    if image is None or getattr(image, "size", 0) == 0:
        return []
    height, width = image.shape[:2]
    if height < 24 or width < 24:
        return []

    variants: list[tuple[str, Any]] = []
    try:
        stretch_w = max(width + 1, int(round(width * 1.30)))
        variants.append(("front_stretch_wide", cv2.resize(image, (stretch_w, height), interpolation=cv2.INTER_CUBIC)))
    except Exception:
        pass

    dst_side = max(64, int(round(max(width, height) * 1.10)))
    dst = np.asarray([[0, 0], [dst_side - 1, 0], [dst_side - 1, dst_side - 1], [0, dst_side - 1]], dtype=np.float32)
    perspective_sources = (
        (
            "front_persp_left",
            np.asarray(
                [
                    [width * 0.16, height * 0.06],
                    [width - 1, 0],
                    [width - 1, height - 1],
                    [width * 0.16, height * 0.94],
                ],
                dtype=np.float32,
            ),
        ),
        (
            "front_persp_right",
            np.asarray(
                [
                    [0, 0],
                    [width * 0.84, height * 0.06],
                    [width * 0.84, height * 0.94],
                    [0, height - 1],
                ],
                dtype=np.float32,
            ),
        ),
    )
    for name, src in perspective_sources:
        try:
            transform = cv2.getPerspectiveTransform(src, dst)
            warped = cv2.warpPerspective(image, transform, (dst_side, dst_side), borderMode=cv2.BORDER_REPLICATE)
            variants.append((name, warped))
        except Exception:
            continue

    center = (width / 2.0, height / 2.0)
    for angle in (-8.0, 8.0):
        try:
            matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
            suffix = "cw" if angle < 0 else "ccw"
            variants.append((f"deskew_{suffix}8", rotated))
        except Exception:
            continue
    return variants


def _points_to_tuple(points) -> tuple[tuple[float, float], ...]:
    if points is None:
        return ()
    try:
        flat: Iterable = points.reshape(-1, 2)
    except Exception:
        flat = []
    return tuple((float(x), float(y)) for x, y in flat)


def _decode_version1_from_points(image, points) -> str | None:
    if points is None:
        return None
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    try:
        src = _order_points(np.asarray(points, dtype=np.float32).reshape(4, 2))
    except Exception:
        return None
    dst = np.asarray([[0, 0], [335, 0], [335, 335], [0, 335]], dtype=np.float32)
    try:
        transform = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(image, transform, (336, 336))
    except Exception:
        return None
    return _decode_version1_from_warped(warped)


def _decode_version1_from_axis_aligned_roi(image) -> str | None:
    return _decode_version1_from_warped(image)


def _decode_version1_from_warped(image) -> str | None:
    modules = _sample_version1_modules(image)
    if modules is None:
        return None
    return _decode_version1_modules_robust(modules)


def _decode_version1_modules_robust(modules) -> str | None:
    for candidate in _module_orientation_variants(modules):
        parsed = _parse_version1_qr_modules(candidate)
        if parsed:
            return parsed
    best_id: int | None = None
    best_score = -1
    for candidate in _module_orientation_variants(modules):
        gong_id, score = _classify_reference_modules_with_score(candidate)
        if score > best_score:
            best_id = gong_id
            best_score = score
    total = 21 * 21
    gong_id = best_id if best_score >= int(total * 0.82) else None
    return f"POS={gong_id}" if gong_id is not None else None


def _module_orientation_variants(modules):
    try:
        import numpy as np
    except ImportError:
        return (modules,)
    return (
        modules,
        np.rot90(modules, 1),
        np.rot90(modules, 2),
        np.rot90(modules, 3),
        np.fliplr(modules),
        np.flipud(modules),
        modules.T,
        np.fliplr(np.flipud(modules)).T,
    )


def _order_points(points):
    import numpy as np

    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).reshape(-1)
    ordered[0] = points[int(np.argmin(sums))]
    ordered[2] = points[int(np.argmax(sums))]
    ordered[1] = points[int(np.argmin(diffs))]
    ordered[3] = points[int(np.argmax(diffs))]
    return ordered


def _sample_version1_modules(image):
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    if image is None or getattr(image, "size", 0) == 0:
        return None
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        resized = cv2.resize(gray, (336, 336), interpolation=cv2.INTER_AREA)
        blurred = cv2.GaussianBlur(resized, (3, 3), 0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    except Exception:
        return None

    modules = np.zeros((21, 21), dtype=np.uint8)
    for row in range(21):
        for col in range(21):
            patch = binary[row * 16 : (row + 1) * 16, col * 16 : (col + 1) * 16]
            modules[row, col] = 1 if float(patch.mean()) < 128.0 else 0
    return modules


def _parse_version1_qr_modules(modules) -> str | None:
    for mask in range(8):
        bits = _read_version1_data_bits(modules, mask)
        text = _parse_qr_payload_bits(bits)
        if text and extract_gong_id(text) is not None:
            return text
    return None


def _read_version1_data_bits(modules, mask: int) -> list[int]:
    function_modules = _version1_function_modules()
    bits: list[int] = []
    upward = True
    col = 20
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(20, -1, -1) if upward else range(21)
        for row in rows:
            for data_col in (col, col - 1):
                if function_modules[row][data_col]:
                    continue
                bit = int(modules[row, data_col])
                if _mask_bit(mask, row, data_col):
                    bit ^= 1
                bits.append(bit)
        upward = not upward
        col -= 2
    return bits


def _version1_function_modules() -> list[list[bool]]:
    mask = [[False for _ in range(21)] for _ in range(21)]
    for row_start, col_start in ((0, 0), (0, 12), (12, 0)):
        for row in range(row_start, min(21, row_start + 9)):
            for col in range(col_start, min(21, col_start + 9)):
                mask[row][col] = True
    for idx in range(21):
        mask[6][idx] = True
        mask[idx][6] = True
    for col in range(0, 9):
        mask[8][col] = True
    for row in range(0, 9):
        mask[row][8] = True
    for col in range(13, 21):
        mask[8][col] = True
    for row in range(14, 21):
        mask[row][8] = True
    mask[13][8] = True
    return mask


def _mask_bit(mask: int, row: int, col: int) -> bool:
    if mask == 0:
        return (row + col) % 2 == 0
    if mask == 1:
        return row % 2 == 0
    if mask == 2:
        return col % 3 == 0
    if mask == 3:
        return (row + col) % 3 == 0
    if mask == 4:
        return ((row // 2) + (col // 3)) % 2 == 0
    if mask == 5:
        return ((row * col) % 2 + (row * col) % 3) == 0
    if mask == 6:
        return (((row * col) % 2 + (row * col) % 3) % 2) == 0
    if mask == 7:
        return (((row + col) % 2 + (row * col) % 3) % 2) == 0
    return False


def _parse_qr_payload_bits(bits: list[int]) -> str | None:
    def take(pos: int, count: int) -> tuple[int, int] | None:
        if pos + count > len(bits):
            return None
        value = 0
        for bit in bits[pos : pos + count]:
            value = (value << 1) | int(bit)
        return value, pos + count

    pos = 0
    output: list[str] = []
    while pos + 4 <= len(bits):
        chunk = take(pos, 4)
        if chunk is None:
            return None
        mode, pos = chunk
        if mode == 0:
            break
        if mode == 1:
            chunk = take(pos, 10)
            if chunk is None:
                return None
            count, pos = chunk
            text = ""
            while count >= 3:
                chunk = take(pos, 10)
                if chunk is None:
                    return None
                value, pos = chunk
                text += f"{value:03d}"
                count -= 3
            if count == 2:
                chunk = take(pos, 7)
                if chunk is None:
                    return None
                value, pos = chunk
                text += f"{value:02d}"
            elif count == 1:
                chunk = take(pos, 4)
                if chunk is None:
                    return None
                value, pos = chunk
                text += str(value)
            output.append(text)
            continue
        if mode == 2:
            chunk = take(pos, 9)
            if chunk is None:
                return None
            count, pos = chunk
            text = ""
            while count >= 2:
                chunk = take(pos, 11)
                if chunk is None:
                    return None
                value, pos = chunk
                if value >= len(_ALPHANUMERIC) * len(_ALPHANUMERIC):
                    return None
                text += _ALPHANUMERIC[value // 45] + _ALPHANUMERIC[value % 45]
                count -= 2
            if count == 1:
                chunk = take(pos, 6)
                if chunk is None:
                    return None
                value, pos = chunk
                if value >= len(_ALPHANUMERIC):
                    return None
                text += _ALPHANUMERIC[value]
            output.append(text)
            continue
        if mode == 4:
            chunk = take(pos, 8)
            if chunk is None:
                return None
            count, pos = chunk
            values = []
            for _ in range(count):
                chunk = take(pos, 8)
                if chunk is None:
                    return None
                value, pos = chunk
                values.append(value)
            try:
                output.append(bytes(values).decode("utf-8"))
            except UnicodeDecodeError:
                return None
            continue
        return None
    return "".join(output) or None


def _classify_reference_modules(modules) -> int | None:
    best_id, best_score = _classify_reference_modules_with_score(modules)
    total = 21 * 21
    return best_id if best_score >= int(total * 0.82) else None


def _classify_reference_modules_with_score(modules) -> tuple[int | None, int]:
    best_id: int | None = None
    best_score = -1
    for gong_id, rows in REFERENCE_QR_MODULES.items():
        score = 0
        for row_idx, row in enumerate(rows):
            for col_idx, expected in enumerate(row):
                if int(modules[row_idx, col_idx]) == (1 if expected == "1" else 0):
                    score += 1
        if score > best_score:
            best_score = score
            best_id = gong_id
    return best_id, best_score


def _write_debug_image(cv2, debug_dir: Path | None, name: str, image) -> str | None:
    if debug_dir is None:
        return None
    try:
        debug_dir.mkdir(parents=True, exist_ok=True)
        path = debug_dir / name
        if cv2.imwrite(str(path), image):
            return str(path)
    except OSError:
        return None
    return None

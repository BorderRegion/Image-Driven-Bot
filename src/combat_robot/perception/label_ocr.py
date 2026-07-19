from __future__ import annotations

import math
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .types import Detection, expand_bbox


FULLWIDTH_TRANS = str.maketrans(
    "０１２３４５６７８９：；，。！？（）" + "①②⑴⑵⒈⒉ⅠⅡⅰⅱ",
    "0123456789:;,.!?()" + "1212121212",
)

DEFAULT_POSITION_KEYWORDS = {
    1: ("位置1", "位置一", "一号", "1号", "gong1", "GONG1"),
    2: ("位置2", "位置二", "二号", "2号", "gong2", "GONG2"),
}

DEFAULT_ACTION_KEYWORDS = {
    "chop": ("劈砍", "劈", "砍", "斩", "pk"),
    "thrust": ("刺击", "刺杀", "突刺", "刺", "击", "cj"),
}

ACTION_COMMANDS = {
    "chop": "pk",
    "thrust": "cj",
}

ACTION_DISPLAY = {
    "chop": "劈砍",
    "thrust": "刺击",
}


@dataclass(frozen=True)
class LabelTask:
    raw_text: str
    normalized_text: str
    position_id: int | None
    action_key: str | None
    action_command: str | None
    matched: bool

    @property
    def action_display(self) -> str | None:
        if self.action_key is None:
            return None
        return ACTION_DISPLAY.get(self.action_key, self.action_key)


@dataclass(frozen=True)
class TesseractConfig:
    binary: str = "tesseract"
    language: str = "chi_sim"
    timeout_s: float = 8.0
    crop_padding_ratio: float = 0.12
    psm: int = 6
    use_preprocessing: bool = True
    debug_dir: Path | None = None


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", text.translate(FULLWIDTH_TRANS)).strip()


def parse_label_text(
    text: str,
    position_keywords: dict[int, Iterable[str]] | None = None,
    action_keywords: dict[str, Iterable[str]] | None = None,
) -> LabelTask:
    normalized = normalize_text(text)
    positions = position_keywords or DEFAULT_POSITION_KEYWORDS
    actions = action_keywords or DEFAULT_ACTION_KEYWORDS

    position_id = None
    for candidate, keywords in positions.items():
        if any(normalize_text(keyword) in normalized for keyword in keywords):
            position_id = int(candidate)
            break

    if position_id is None:
        # Contextual digit first: 位置X / 锣X / gongX / X号. A bare digit is
        # only trusted when it is UNAMBIGUOUS: board OCR noise regularly
        # contains stray digits (e.g. "2人 ... 1由" in the runtime logs), and
        # the old first-match regex would confidently pick whichever came
        # first. When both 1 and 2 appear with no context, abstain and let
        # the multi-sample vote decide.
        contextual = re.search(r"(?:位置|锣|gong|GONG)([12])", normalized) or re.search(
            r"([12])号", normalized
        )
        if contextual:
            position_id = int(contextual.group(1))
        else:
            bare_digits = set(re.findall(r"[12]", normalized))
            if len(bare_digits) == 1:
                position_id = int(bare_digits.pop())

    action_key = None
    for candidate, keywords in actions.items():
        if any(normalize_text(keyword).lower() in normalized.lower() for keyword in keywords):
            action_key = candidate
            break
    if action_key is None:
        action_key = _infer_action_from_ocr_noise(normalized)

    command = ACTION_COMMANDS.get(action_key or "")
    return LabelTask(
        raw_text=text,
        normalized_text=normalized,
        position_id=position_id,
        action_key=action_key,
        action_command=command,
        matched=position_id is not None and action_key is not None,
    )


class TesseractLabelOcr:
    def __init__(self, config: TesseractConfig | None = None):
        self.config = config or TesseractConfig()
        self.last_debug: dict[str, Any] = {}
        self._debug_seq = 0

    def recognize_image(self, image_path: str | Path) -> LabelTask:
        text = self.read_text(image_path)
        return parse_label_text(text)

    def recognize_frame(self, frame, label: Detection | tuple[float, float, float, float]) -> LabelTask:
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("OpenCV is required for recognize_frame") from exc

        bbox = label.bbox if isinstance(label, Detection) else label
        frame_h, frame_w = frame.shape[:2]
        x1, y1, x2, y2 = expand_bbox(bbox, frame_w, frame_h, self.config.crop_padding_ratio)
        crop = frame[y1:y2, x1:x2]
        self.last_debug = {
            "bbox": (x1, y1, x2, y2),
            "crop_path": None,
            "variant_paths": [],
            "raw_texts": [],
            "support_texts": [],
            "text_path": None,
        }
        if crop.size == 0:
            return parse_label_text("")

        prefix = self._next_debug_prefix()
        self.last_debug["crop_path"] = _write_debug_image(cv2, self.config.debug_dir, f"{prefix}_crop.jpg", crop)
        with tempfile.TemporaryDirectory(prefix="combat_ocr_") as tmp_dir:
            path = Path(tmp_dir) / "label.jpg"
            if not cv2.imwrite(str(path), crop):
                raise RuntimeError("failed to write temporary label crop")
            raw_text = self.read_text(path)
            texts = [raw_text]
            self.last_debug["raw_texts"] = list(texts)
            raw_task = parse_label_text(raw_text)
            if raw_task.matched or not self.config.use_preprocessing:
                self._write_debug_text(prefix, texts)
                return raw_task

            for variant_index, (name, image) in enumerate(_preprocessed_crop_variants(cv2, crop)):
                prep_path = Path(tmp_dir) / f"label_{name}.png"
                if not cv2.imwrite(str(prep_path), image):
                    raise RuntimeError(f"failed to write temporary {name} label crop")
                debug_path = _write_debug_image(cv2, self.config.debug_dir, f"{prefix}_{name}.png", image)
                if debug_path:
                    self.last_debug["variant_paths"].append(debug_path)
                prep_text = self.read_text(prep_path)
                texts.append(prep_text)
                self.last_debug["raw_texts"] = list(texts)
                task = parse_label_text("\n".join(text for text in texts if text))
                if task.matched:
                    self._write_debug_text(prefix, texts)
                    return task
                if variant_index == 0:
                    # One bounded extra pass on the cleanest variant: the
                    # label is often a single text line ("位置X 劈砍") that
                    # the default block segmenter (psm 6) shreds into
                    # columns; psm 7 treats the crop as one line and
                    # regularly recovers exactly these cases.
                    line_text = self.read_text(prep_path, psm=7)
                    if line_text and line_text not in texts:
                        texts.append(line_text)
                        self.last_debug["raw_texts"] = list(texts)
                        task = parse_label_text("\n".join(text for text in texts if text))
                        if task.matched:
                            self._write_debug_text(prefix, texts)
                            return task

            support_texts: list[str] = []
            for name, image in _frontalized_crop_variants(cv2, crop):
                candidates = [(name, image)]
                try:
                    preprocessed = _preprocessed_crop_variants(cv2, image)
                    if preprocessed:
                        candidates.append((f"{name}_{preprocessed[0][0]}", preprocessed[0][1]))
                except Exception:
                    pass
                for candidate_name, candidate_image in candidates:
                    prep_path = Path(tmp_dir) / f"label_{candidate_name}.png"
                    if not cv2.imwrite(str(prep_path), candidate_image):
                        raise RuntimeError(f"failed to write temporary {candidate_name} label crop")
                    debug_path = _write_debug_image(cv2, self.config.debug_dir, f"{prefix}_{candidate_name}.png", candidate_image)
                    if debug_path:
                        self.last_debug["variant_paths"].append(debug_path)
                    candidate_text = self.read_text(prep_path)
                    support_texts.append(candidate_text)
                    self.last_debug["support_texts"] = list(support_texts)
                    task = parse_label_text(candidate_text)
                    if task.matched:
                        self._write_debug_text(prefix, texts + support_texts)
                        return task
            self._write_debug_text(prefix, texts + support_texts)
            return parse_label_text("\n".join(text for text in texts if text))

    def read_text(self, image_path: str | Path, psm: int | None = None) -> str:
        command = [self.config.binary, str(image_path), "stdout", "-l", self.config.language]
        effective_psm = self.config.psm if psm is None else int(psm)
        if effective_psm > 0:
            command.extend(["--psm", str(effective_psm)])
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=self.config.timeout_s,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"tesseract failed: {completed.stderr.strip()}")
        return completed.stdout.strip()

    def _next_debug_prefix(self) -> str:
        self._debug_seq += 1
        return f"ocr_{self._debug_seq:06d}"

    def _write_debug_text(self, prefix: str, texts: list[str]) -> None:
        if self.config.debug_dir is None:
            return
        try:
            self.config.debug_dir.mkdir(parents=True, exist_ok=True)
            path = self.config.debug_dir / f"{prefix}_text.txt"
            path.write_text("\n\n---\n\n".join(texts), encoding="utf-8")
            self.last_debug["text_path"] = str(path)
        except OSError:
            return


def majority_vote(tasks: Iterable[LabelTask], min_ratio: float = 0.60) -> LabelTask:
    votes: dict[tuple[int | None, str | None], list[LabelTask]] = {}
    task_list = list(tasks)
    for task in task_list:
        votes.setdefault((task.position_id, task.action_key), []).append(task)
    if not task_list:
        return parse_label_text("")
    best_key, best_items = max(votes.items(), key=lambda item: len(item[1]))
    ratio = len(best_items) / len(task_list)
    if ratio >= min_ratio and best_key[0] is not None and best_key[1] is not None:
        return best_items[0]

    position_id = _component_vote([task.position_id for task in task_list], min_count=_component_min_count(task_list, min_ratio))
    action_min_count = 1 if position_id is not None else _component_min_count(task_list, 0.35)
    action_key = _component_vote([task.action_key for task in task_list], min_count=action_min_count)
    joined = "\n".join(task.raw_text for task in task_list)
    if position_id is None or action_key is None:
        return LabelTask(joined, normalize_text(joined), None, None, None, False)
    command = ACTION_COMMANDS.get(action_key)
    return LabelTask(joined, normalize_text(joined), int(position_id), action_key, command, command is not None)


def _infer_action_from_ocr_noise(normalized: str) -> str | None:
    lowered = normalized.lower()
    # 噼/霹 are common OCR misreads of 劈; 剌 of 刺; 戳 only ever appears as a
    # thrust-word misread. The label text space is only 4 phrases, so these
    # confusable hits are near-certain signals rather than guesses.
    if any(token in lowered for token in ("pk", "劈", "砍", "斩", "噼", "霹")):
        return "chop"
    if any(token in lowered for token in ("cj", "刺", "击", "殺", "杀", "剌", "戳")):
        return "thrust"
    return None


def _component_min_count(task_list: list[LabelTask], ratio: float) -> int:
    return max(1, min(2, int(math.ceil(len(task_list) * ratio))))


def _component_vote(values: Iterable[object | None], min_count: int) -> object | None:
    counts: dict[object, int] = {}
    for value in values:
        if value is None:
            continue
        counts[value] = counts.get(value, 0) + 1
    if not counts:
        return None
    ordered = sorted(counts.items(), key=lambda item: item[1], reverse=True)
    best_value, best_count = ordered[0]
    if best_count < min_count:
        return None
    if len(ordered) > 1 and ordered[1][1] == best_count:
        return None
    return best_value


def _white_quad_deskew(cv2, crop):
    """Perspective-rectify the label from its white paper quad.

    The synthetic left/right warps below only approximate two fixed view
    angles; when the actual white paper contour is visible, fitting its four
    corners and warping to a fronto-parallel rectangle is strictly better
    and directly attacks the "OCR is inaccurate unless the view is frontal"
    failure mode. Returns the rectified BGR patch or None (every failure
    path degrades to the existing variants, never blocks)."""
    try:
        import numpy as np

        if crop is None or getattr(crop, "size", 0) == 0 or len(crop.shape) != 3:
            return None
        height, width = crop.shape[:2]
        if height < 24 or width < 32:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # Same white definition as the frontality gate: bright and
        # unsaturated, which excludes red/green/yellow pillar faces.
        mask = ((hsv[:, :, 2] >= 150) & (hsv[:, :, 1] <= 95)).astype("uint8") * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(contour) < 0.10 * height * width:
            return None
        peri = cv2.arcLength(contour, True)
        quad = cv2.approxPolyDP(contour, 0.04 * peri, True)
        if len(quad) != 4:
            quad = cv2.boxPoints(cv2.minAreaRect(contour))
        pts = np.asarray(quad, dtype="float32").reshape(4, 2)
        sums = pts.sum(axis=1)
        diffs = (pts[:, 1] - pts[:, 0])
        tl, br = pts[int(sums.argmin())], pts[int(sums.argmax())]
        tr, bl = pts[int(diffs.argmin())], pts[int(diffs.argmax())]
        w_a, w_b = float(np.linalg.norm(br - bl)), float(np.linalg.norm(tr - tl))
        h_a, h_b = float(np.linalg.norm(tr - br)), float(np.linalg.norm(tl - bl))
        out_w, out_h = int(max(w_a, w_b)), int(max(h_a, h_b))
        if out_w < 32 or out_h < 14 or out_w > width * 1.6 or out_h > height * 1.6:
            return None
        # Already fronto-parallel: skip (a warp only adds resampling loss).
        if (
            min(w_a, w_b) / max(w_a, w_b, 1e-6) > 0.92
            and min(h_a, h_b) / max(h_a, h_b, 1e-6) > 0.92
        ):
            return None
        src = np.asarray([tl, tr, br, bl], dtype="float32")
        dst = np.asarray(
            [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype="float32"
        )
        matrix = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(crop, matrix, (out_w, out_h))
    except Exception:
        return None


def _despeckle(cv2, binary, scale: int = 3):
    """Morphological CLOSE on white-background binaries: removes the black
    pepper specks (pillar texture, paper grain) that tesseract otherwise
    reads as stray strokes. The kernel scales with the upscale factor --
    a 1 px speck becomes ~scale x scale after INTER_CUBIC -- while upscaled
    text strokes (>= 2 px * scale) are far too thick to be eaten."""
    size = max(2, int(scale) + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)


def _preprocessed_crop_variants(cv2, crop) -> list[tuple[str, Any]]:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
    scale = 4 if min(gray.shape[:2]) < 80 else 3
    variants: list[tuple[str, Any]] = []

    deskewed = _white_quad_deskew(cv2, crop)
    if deskewed is not None:
        # Rectified view first: the same value-channel + Otsu pipeline, but
        # on the perspective-corrected paper, so oblique views OCR as if
        # they were frontal.
        d_scale = 4 if min(deskewed.shape[:2]) < 80 else 3
        d_value = deskewed.max(axis=2)
        d_up = cv2.resize(d_value, None, fx=d_scale, fy=d_scale, interpolation=cv2.INTER_CUBIC)
        d_blur = cv2.GaussianBlur(d_up, (3, 3), 0)
        _, d_binary = cv2.threshold(d_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if float(d_binary.mean()) < 127.0:
            d_binary = 255 - d_binary
        variants.append(("deskew_value_otsu", _despeckle(cv2, d_binary, d_scale)))

    if len(crop.shape) == 3:
        # Max-channel ("HSV value") gray, tried FIRST. The label is black
        # text on white paper, but the crop's padding ring is pillar-colored.
        # Luminance gray (0.299R+0.587G+0.114B) keeps only ~29/255 contrast
        # between white paper (255) and a bright yellow pillar (~226), and
        # ~105 for green, which is how Otsu/adaptive turned the ring and
        # paper edge into garbage blobs on yellow/green pillars while red
        # (~76) stayed easy. The max channel maps ANY saturated pillar color
        # to its brightest channel -- red, green, and yellow all rise to
        # ~paper level and blend into the background -- while black text
        # stays black in every channel.
        value = crop.max(axis=2)
        value_up = cv2.resize(value, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        value_blur = cv2.GaussianBlur(value_up, (3, 3), 0)
        _, value_binary = cv2.threshold(value_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if float(value_binary.mean()) < 127.0:
            value_binary = 255 - value_binary
        variants.append(("value_otsu", _despeckle(cv2, value_binary, scale)))

        # CLAHE on the value channel for dim / low-contrast lighting where
        # even the max channel is compressed (evening runs, auto-exposure
        # clamped by a bright gong reflection).
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        value_eq = clahe.apply(value_up)
        _, clahe_binary = cv2.threshold(
            cv2.GaussianBlur(value_eq, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        if float(clahe_binary.mean()) < 127.0:
            clahe_binary = 255 - clahe_binary
        variants.append(("value_clahe_otsu", _despeckle(cv2, clahe_binary, scale)))

    upscaled = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    blurred = cv2.GaussianBlur(upscaled, (3, 3), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if float(binary.mean()) < 127.0:
        binary = 255 - binary
    binary = _despeckle(cv2, binary, scale)
    adaptive = cv2.adaptiveThreshold(
        upscaled,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        9,
    )
    sharpened = cv2.addWeighted(upscaled, 1.7, cv2.GaussianBlur(upscaled, (0, 0), 2.0), -0.7, 0)
    variants.extend([("otsu", binary), ("adaptive", adaptive), ("sharpen", sharpened)])
    return variants


def _frontalized_crop_variants(cv2, crop) -> list[tuple[str, Any]]:
    try:
        import numpy as np
    except ImportError:
        return []
    if crop is None or getattr(crop, "size", 0) == 0:
        return []
    height, width = crop.shape[:2]
    if height < 12 or width < 12:
        return []

    variants: list[tuple[str, Any]] = []
    try:
        stretch_w = max(width + 1, int(round(width * 1.35)))
        variants.append(("front_stretch_wide", cv2.resize(crop, (stretch_w, height), interpolation=cv2.INTER_CUBIC)))
    except Exception:
        pass

    dst_w = max(width + 1, int(round(width * 1.25)))
    dst_h = max(height, int(round(height * 1.05)))
    dst = np.asarray([[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]], dtype=np.float32)
    perspective_sources = (
        (
            "front_persp_left",
            np.asarray(
                [
                    [width * 0.18, height * 0.08],
                    [width - 1, 0],
                    [width - 1, height - 1],
                    [width * 0.18, height * 0.92],
                ],
                dtype=np.float32,
            ),
        ),
        (
            "front_persp_right",
            np.asarray(
                [
                    [0, 0],
                    [width * 0.82, height * 0.08],
                    [width * 0.82, height * 0.92],
                    [0, height - 1],
                ],
                dtype=np.float32,
            ),
        ),
    )
    for name, src in perspective_sources:
        try:
            transform = cv2.getPerspectiveTransform(src, dst)
            warped = cv2.warpPerspective(crop, transform, (dst_w, dst_h), borderMode=cv2.BORDER_REPLICATE)
            variants.append((name, warped))
        except Exception:
            continue
    return variants


def _write_preprocessed_crop(cv2, crop, output_path: Path) -> None:
    variants = _preprocessed_crop_variants(cv2, crop)
    image = variants[0][1]
    if not cv2.imwrite(str(output_path), image):
        raise RuntimeError("failed to write temporary preprocessed label crop")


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

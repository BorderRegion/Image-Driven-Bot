from __future__ import annotations

import json
import os
import shlex
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .types import Detection


CLASSES = ("pillar", "gong", "qrcode", "label")


@dataclass(frozen=True)
class YoloScriptConfig:
    model: Path = Path("/root/yolo_board_work/om/yolov5n_best.om")
    infer_script: Path = Path("/root/yolo_board_work/board_yolov5_acl_infer.py")
    deploy_dir: Path = Path("/root/yolo_board_work")
    ascend_env: Path = Path("/usr/local/Ascend/ascend-toolkit/set_env.sh")
    python: str = "python3"
    imgsz: int = 640
    conf: float = 0.25
    iou: float = 0.45
    warmup: int = 1
    repeat: int = 1


def detections_from_result(
    result: dict[str, Any],
    frame_w: int | None = None,
    frame_h: int | None = None,
) -> list[Detection]:
    image_w, image_h = _image_size_from_result(result)
    width_hint = frame_w or image_w
    height_hint = frame_h or image_h
    detections = []
    for item in result.get("detections", []):
        raw_box = item.get("box_xyxy", item.get("xyxy"))
        if raw_box is None:
            continue
        bbox = tuple(float(v) for v in raw_box)
        class_id = int(item.get("class_id", 0)) if "class_id" in item else None
        class_name = item.get("class_name")
        if class_name is None:
            class_name = CLASSES[class_id] if class_id is not None and 0 <= class_id < len(CLASSES) else str(class_id or 0)
        width = int(width_hint or result.get("frame_w") or result.get("image_width") or max(bbox[0], bbox[2]) + 1)
        height = int(height_hint or result.get("frame_h") or result.get("image_height") or max(bbox[1], bbox[3]) + 1)
        detections.append(
            Detection(
                cls=str(class_name),
                bbox=bbox,  # type: ignore[arg-type]
                conf=float(item.get("confidence", 0.0)),
                frame_w=width,
                frame_h=height,
                class_id=class_id,
            ).clipped()
        )
    detections.sort(key=lambda det: det.conf, reverse=True)
    return detections


def detections_from_json(path: str | os.PathLike[str], frame_w: int | None = None, frame_h: int | None = None) -> list[Detection]:
    with open(path, "r", encoding="utf-8") as f:
        return detections_from_result(json.load(f), frame_w=frame_w, frame_h=frame_h)


def _image_size_from_result(result: dict[str, Any]) -> tuple[int | None, int | None]:
    image_path = result.get("image")
    if not image_path:
        return None, None
    try:
        import cv2
    except ImportError:
        return None, None
    image = cv2.imread(str(image_path))
    if image is None:
        return None, None
    h, w = image.shape[:2]
    return int(w), int(h)


class YoloScriptDetector:
    """Adapter around the existing Atlas ACL YOLO script.

    This intentionally reuses the board-side Atlas ACL YOLO script
    instead of reimplementing the YOLO network. It is suitable for Phase 1 image
    smoke tests. A persistent ACL model wrapper can replace it later for the
    real-time state machine.
    """

    def __init__(self, config: YoloScriptConfig | None = None):
        self.config = config or YoloScriptConfig()

    def detect_image(self, image_path: str | os.PathLike[str], output_dir: str | os.PathLike[str] | None = None) -> list[Detection]:
        image = Path(image_path)
        if output_dir is None:
            tmp = tempfile.TemporaryDirectory(prefix="combat_yolo_")
            out_dir = Path(tmp.name)
        else:
            tmp = None
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)

        json_path = out_dir / "result.json"
        out_image = out_dir / "annotated.jpg"
        try:
            self._run_script(image, out_image, json_path)
            return detections_from_json(json_path)
        finally:
            if tmp is not None:
                tmp.cleanup()

    def detect(self, frame: Any) -> list[Detection]:
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("OpenCV is required to run detect(frame)") from exc
        with tempfile.TemporaryDirectory(prefix="combat_yolo_frame_") as tmp_dir:
            image_path = Path(tmp_dir) / "frame.jpg"
            if not cv2.imwrite(str(image_path), frame):
                raise RuntimeError("failed to write temporary frame for YOLO inference")
            return self.detect_image(image_path, output_dir=tmp_dir)

    def _run_script(self, image: Path, out_image: Path, json_path: Path) -> None:
        cfg = self.config
        args = [
            cfg.python,
            str(cfg.infer_script),
            "--model",
            str(cfg.model),
            "--image",
            str(image),
            "--output-json",
            str(json_path),
            "--imgsz",
            str(cfg.imgsz),
            "--conf-thres",
            str(cfg.conf),
            "--iou-thres",
            str(cfg.iou),
            "--warmup",
            str(cfg.warmup),
            "--repeats",
            str(cfg.repeat),
        ]
        env = os.environ.copy()
        pythonpath = [str(cfg.deploy_dir / "python_deps")]
        if env.get("PYTHONPATH"):
            pythonpath.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(pythonpath)

        if cfg.ascend_env.exists() and os.name != "nt":
            command = "source " + shlex.quote(str(cfg.ascend_env)) + " >/dev/null 2>&1; " + " ".join(shlex.quote(v) for v in args)
            completed = subprocess.run(["bash", "-lc", command], env=env, capture_output=True, text=True, timeout=120)
        else:
            completed = subprocess.run(args, env=env, capture_output=True, text=True, timeout=120)

        if completed.returncode != 0:
            raise RuntimeError(
                "YOLO script failed with code "
                f"{completed.returncode}\nSTDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
            )


def filter_detections(detections: Sequence[Detection], cls: str, min_conf: float = 0.0) -> list[Detection]:
    return [det for det in detections if det.cls == cls and det.conf >= min_conf]


@dataclass(frozen=True)
class AtlasAclConfig:
    model: Path = Path("/root/yolo_board_work/om/yolov5n_best.om")
    deploy_dir: Path = Path("/root/yolo_board_work")
    imgsz: int = 640
    conf: float = 0.25
    conf_pillar: float = 0.25
    conf_gong: float = 0.25
    conf_qrcode: float = 0.20
    conf_label: float = 0.25
    iou: float = 0.45
    open_retries: int = 3
    open_retry_delay_s: float = 2.0
    class_names: tuple[str, ...] = CLASSES


@dataclass
class AtlasAclYoloDetector:
    """Persistent Atlas ACL YOLO detector for real-time loops."""

    config: AtlasAclConfig = field(default_factory=AtlasAclConfig)
    _resource: Any = field(default=None, init=False, repr=False)
    _model: Any = field(default=None, init=False, repr=False)

    def open(self) -> None:
        if self._model is not None:
            return
        last_error: Exception | None = None
        retries = max(1, int(self.config.open_retries))
        for attempt in range(retries):
            try:
                self._open_once()
                return
            except Exception as exc:
                last_error = exc
                self.close()
                if attempt + 1 < retries:
                    time.sleep(max(0.0, float(self.config.open_retry_delay_s)))
        raise RuntimeError(f"failed to initialize Atlas ACL YOLO detector after {retries} attempts") from last_error

    def _open_once(self) -> None:
        _add_runtime_paths(self.config.deploy_dir)
        from acllite_model import AclLiteModel
        from acllite_resource import AclLiteResource

        self._resource = AclLiteResource()
        self._resource.init()
        self._model = AclLiteModel(str(self.config.model))

    def close(self) -> None:
        if self._model is not None:
            self._model.destroy()
            self._model = None
        self._resource = None

    def __enter__(self) -> "AtlasAclYoloDetector":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def detect(self, frame: Any) -> list[Detection]:
        if self._model is None:
            self.open()
        assert self._model is not None
        tensor, ratio, pad = _frame_to_tensor(frame, self.config.imgsz)
        outputs = self._model.execute([tensor])
        if outputs is None:
            raise RuntimeError("ACL inference returned None")
        return _postprocess_acl_output(
            outputs[0],
            frame.shape,
            ratio,
            pad,
            self.config.conf,
            [
                self.config.conf_pillar,
                self.config.conf_gong,
                self.config.conf_qrcode,
                self.config.conf_label,
            ],
            self.config.iou,
            self.config.class_names,
        )


def _add_runtime_paths(deploy_dir: Path) -> None:
    candidates = [
        str(deploy_dir),
        str(deploy_dir / "python_deps"),
        "/usr/local/Ascend/thirdpart/aarch64/acllite",
        "/usr/local/Ascend/ascend-toolkit/latest/pyACL/python/site-packages",
    ]
    for candidate in candidates:
        if os.path.isdir(candidate) and candidate not in os.sys.path:
            os.sys.path.insert(0, candidate)


def _letterbox(image: Any, new_shape: tuple[int, int], color: tuple[int, int, int] = (114, 114, 114)):
    import cv2

    shape = image.shape[:2]
    ratio = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    resized = (int(round(shape[1] * ratio)), int(round(shape[0] * ratio)))
    dw = (new_shape[1] - resized[0]) / 2
    dh = (new_shape[0] - resized[1]) / 2
    if shape[::-1] != resized:
        image = cv2.resize(image, resized, interpolation=cv2.INTER_LINEAR)
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return image, ratio, (left, top)


def _frame_to_tensor(frame: Any, imgsz: int):
    import cv2
    import numpy as np

    padded, ratio, pad = _letterbox(frame, (imgsz, imgsz))
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(tensor), ratio, pad


def _xywh_to_xyxy(x: Any):
    import numpy as np

    y = np.empty_like(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y


def _nms(boxes: Any, scores: Any, iou_thres: float) -> list[int]:
    import numpy as np

    if boxes.size == 0:
        return []
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter + 1e-7
        order = order[np.where(inter / union <= iou_thres)[0] + 1]
    return keep


def _postprocess_acl_output(
    pred: Any,
    frame_shape: tuple[int, ...],
    ratio: float,
    pad: tuple[int, int],
    conf_thres: float,
    class_conf: Sequence[float],
    iou_thres: float,
    class_names: Sequence[str] = CLASSES,
) -> list[Detection]:
    import numpy as np

    pred = np.asarray(pred)
    if pred.ndim == 3:
        pred = pred[0]
    pred = pred.astype(np.float32, copy=False)
    class_count = min(max(1, len(class_names)), max(1, pred.shape[1] - 5))
    obj = pred[:, 4]
    cls_scores = pred[:, 5 : 5 + class_count]
    cls_ids = cls_scores.argmax(axis=1)
    conf = obj * cls_scores[np.arange(cls_scores.shape[0]), cls_ids]
    thresholds = np.array(class_conf if class_conf else [conf_thres] * class_count, dtype=np.float32)
    if thresholds.size < class_count:
        thresholds = np.pad(thresholds, (0, class_count - thresholds.size), constant_values=conf_thres)
    elif thresholds.size > class_count:
        thresholds = thresholds[:class_count]
    mask = conf >= thresholds[cls_ids]
    if not np.any(mask):
        return []

    boxes = _xywh_to_xyxy(pred[mask, :4])
    scores = conf[mask]
    cls_ids = cls_ids[mask]
    detections: list[Detection] = []
    frame_h, frame_w = frame_shape[:2]
    for cls_id in range(class_count):
        cls_mask = cls_ids == cls_id
        if not np.any(cls_mask):
            continue
        cls_boxes = boxes[cls_mask].copy()
        cls_scores = scores[cls_mask]
        for kept in _nms(cls_boxes, cls_scores, iou_thres):
            box = cls_boxes[kept]
            box[[0, 2]] -= pad[0]
            box[[1, 3]] -= pad[1]
            box[:4] /= ratio
            detections.append(
                Detection(
                    cls=str(class_names[int(cls_id)]),
                    bbox=tuple(float(v) for v in box.tolist()),
                    conf=float(cls_scores[kept]),
                    frame_w=int(frame_w),
                    frame_h=int(frame_h),
                    class_id=int(cls_id),
                ).clipped()
            )
    detections.sort(key=lambda item: item.conf, reverse=True)
    return detections

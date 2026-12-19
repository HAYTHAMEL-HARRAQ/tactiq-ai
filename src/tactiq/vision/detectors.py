"""Detectors for the video pipeline: your own YOLO weights, a stock Ultralytics model, a Roboflow
hosted model, or the colour-blob detector used on synthetic test videos.

Every detector returns the same `Boxes`: corners, confidence, one of four kinds (player,
goalkeeper, referee, ball) and the label the model gave, so `tracking.track` does not care
which one ran.

Your own weights (`--weights models/best.pt`): the class names stored in the weights are read
and mapped onto the four kinds through `LABELS`, so a model trained on the 12-class football
dataset (Arbitre, Ballon, Football, Gardien, Joueur, Player, ball, big, person, player,
refere, score) works as it is. `big` and `score` (the scoreboard) are never predicted.
Because the dataset has several names for the same thing (Joueur / Player / player / person),
one player can get two boxes with two labels; non-maximum suppression runs across classes
(`agnostic_nms`) so only the best box is kept. A stock COCO model goes through the same code:
`person` maps to a player and `sports ball` to the ball.

The Roboflow detector runs a model from Roboflow Universe through the `inference` package
(`pip install -e ".[vision,roboflow]"`). The default is `test_project-3cocv/1`, a YOLOv5
football detector (Roboflow lists 47.4% mAP@50, 50.3% precision and 65.7% recall). Its
labels mix languages and spellings: player/Player/Joueur, ball/Ballon/Football,
Arbitre/refere, Gardien, plus person and big. `LABELS` maps them onto the four kinds; `big`
is not documented, so it is counted and dropped. `summary.json` lists the labels the model
actually returned (`labels_seen`).

The API key is read from the ROBOFLOW_API_KEY environment variable only. It is never taken
as an argument, written to a file or put in a summary.
"""

from __future__ import annotations

import functools
import os
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

KINDS = ("player", "goalkeeper", "referee", "ball")
PLAYER, GOALKEEPER, REFEREE, BALL = range(4)
OTHER = -1

ROBOFLOW_MODEL = "test_project-3cocv/1"
KEY_ENV = "ROBOFLOW_API_KEY"

# lower-cased label -> kind. "person" is a generic person on the pitch: treated as a player
# and still filtered by the grass check in `vision.track`, like YOLO's COCO people.
LABELS = {
    "player": PLAYER,
    "players": PLAYER,
    "joueur": PLAYER,
    "person": PLAYER,
    "goalkeeper": GOALKEEPER,
    "goalie": GOALKEEPER,
    "gardien": GOALKEEPER,
    "keeper": GOALKEEPER,
    "gk": GOALKEEPER,
    "referee": REFEREE,
    "refere": REFEREE,
    "arbitre": REFEREE,
    "ref": REFEREE,
    "ball": BALL,
    "ballon": BALL,
    "football": BALL,
    "sports ball": BALL,  # COCO
}
DEFAULT_WEIGHTS_ENV = "TACTIQ_WEIGHTS"
OWN_WEIGHTS = (
    "models/bestfootball.pt",
    "models/FOOTBALLai.pt",
    "models/best.pt",
    "models/bestfootball-960.onnx",
)


def kind_of(label: str) -> int:
    return LABELS.get(str(label).strip().lower(), OTHER)


@dataclass
class Boxes:
    xyxy: np.ndarray  # (n, 4) pixel corners
    confidence: np.ndarray  # (n,)
    kind: np.ndarray  # (n,) one of PLAYER, GOALKEEPER, REFEREE, BALL
    label: list[str] = field(default_factory=list)  # the model's own label for each box

    def __len__(self) -> int:
        return len(self.confidence)

    def __getitem__(self, keep) -> Boxes:
        keep = np.asarray(keep)
        idx = np.flatnonzero(keep) if keep.dtype == bool else keep
        return Boxes(self.xyxy[idx], self.confidence[idx], self.kind[idx], [self.label[i] for i in idx])

    @classmethod
    def empty(cls) -> Boxes:
        return cls(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int), [])


def class_map(names: dict[int, str] | list[str]) -> dict[int, int]:
    """Model class id -> kind, for the classes that map to one. Everything else is dropped."""
    items = names.items() if isinstance(names, dict) else enumerate(names)
    return {int(i): kind_of(n) for i, n in items if kind_of(n) != OTHER}


def default_weights() -> str:
    """$TACTIQ_WEIGHTS, else your own weights in models/ (bestfootball.pt, FOOTBALLai.pt, best.pt, then the
    ONNX export bestfootball-960.onnx) when they exist, else the stock yolo11n.pt."""
    from pathlib import Path

    env = os.environ.get(DEFAULT_WEIGHTS_ENV, "").strip()
    if env:
        return env
    for own in OWN_WEIGHTS:
        if Path(own).exists():
            return own
    return "yolo11n.pt"


class UltralyticsDetector:
    """Any Ultralytics YOLO or RT-DETR weights: your football fine-tune or a COCO model.

    The class names come from the weights, so no class list is hard-coded: the 12-class
    football model and COCO both work. Classes that are not a player, goalkeeper, referee or
    ball (COCO's cars and chairs, the dataset's `big` and `score`) are not even predicted.
    """

    name = "yolo"

    def __init__(
        self, weights: str | None = None, imgsz: int = 1280, conf: float = 0.1, device: str = "cpu"
    ):
        from pathlib import Path

        from ultralytics import RTDETR, YOLO

        weights = weights or default_weights()
        self.weights = str(weights)
        self.model = RTDETR(weights) if "rtdetr" in Path(weights).name.lower() else YOLO(weights)
        self.names = {int(k): str(v) for k, v in dict(self.model.names).items()}
        self.kinds = class_map(self.names)
        if not self.kinds:
            raise ValueError(f"none of the classes in {weights} is a player, referee or ball: {self.names}")
        self.imgsz, self.conf, self.device = imgsz, conf, device
        self.labels_seen: Counter = Counter()
        self.dropped: Counter = Counter()

    def __call__(self, frame: np.ndarray) -> Boxes:
        r = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.conf,
            classes=sorted(self.kinds),
            agnostic_nms=True,
            device=self.device,
            verbose=False,
        )[0]
        return boxes_from_arrays(
            r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy(), self
        )


PEOPLE_WEIGHTS = ("models/yolo11s.pt", "yolo11s.pt")


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over union of every box in `a` with every box in `b` (x1, y1, x2, y2)."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])  # noqa: E731
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-9)


class HybridDetector:
    """People from a stock COCO model, roles and the ball from your football model.

    On broadcast footage the football model trained on the 12-class dataset finds two or three
    of the fourteen people in a wide shot, while a stock YOLO11s finds nearly all of them. So
    every person comes from YOLO11s; a referee or goalkeeper box from your model that overlaps
    a person gives that person its role; and every ball either model sees is passed on (the same
    ball seen by both counts once), so the tracker's one-match-ball step can choose between the
    match ball and spare balls instead of taking the most confident one. Teams are still split by
    shirt colour, with a third colour group for referees that your model missed.

    Thresholds per class: people from 0.1, but a new track needs 0.3 (ByteTrack keeps a missed player going with its
    low-score pass, and the pitch mask drops people off the pitch), a referee or goalkeeper role
    from 0.3, the ball from 0.1 (it is small and blurred)."""

    PEOPLE_CONF, ROLE_CONF, BALL_CONF, MAX_BALLS = 0.1, 0.3, 0.1, 6

    name = "hybrid"

    def __init__(self, people: str | None = None, own: str | None = None, imgsz: int = 1280, conf: float = 0.1, device: str = "cpu"):
        from pathlib import Path

        people = people or next((w for w in PEOPLE_WEIGHTS if Path(w).exists()), PEOPLE_WEIGHTS[-1])
        self.people = UltralyticsDetector(people, imgsz=imgsz, conf=min(conf, self.BALL_CONF), device=device)
        own = own or default_weights()
        self.own = None
        if own and Path(own).exists() and not str(own).endswith(".onnx"):
            self.own = UltralyticsDetector(own, imgsz=imgsz, conf=min(conf, self.BALL_CONF), device=device)
        self.weights = f"{people} + {own if self.own else 'none'}"
        self.kinds: dict = {}  # no role classes the whole time: three colour groups in the team split
        self.labels_seen: Counter = Counter()
        self.dropped: Counter = Counter()

    def __call__(self, frame: np.ndarray) -> Boxes:
        a = self.people(frame)
        people = (a.kind == PLAYER) & (a.confidence >= self.PEOPLE_CONF)
        xyxy, conf = a.xyxy[people], a.confidence[people]
        kind = np.full(len(xyxy), PLAYER)
        balls = [(a.xyxy[i], a.confidence[i]) for i in np.flatnonzero((a.kind == BALL) & (a.confidence >= self.BALL_CONF))]
        if self.own is not None:
            b = self.own(frame)
            roles = np.isin(b.kind, [REFEREE, GOALKEEPER]) & (b.confidence >= self.ROLE_CONF)
            if roles.any() and len(xyxy):
                iou = _iou(xyxy, b.xyxy[roles])
                best = iou.argmax(axis=1)
                hit = iou.max(axis=1) >= 0.5
                kind[hit] = b.kind[roles][best[hit]]
            balls += [(b.xyxy[i], b.confidence[i]) for i in np.flatnonzero((b.kind == BALL) & (b.confidence >= self.BALL_CONF))]
        labels = [KINDS[k] for k in kind]
        kept: list = []
        for bx, bc in sorted(balls, key=lambda t: -t[1]):  # one box per ball, most confident first
            if len(kept) >= self.MAX_BALLS:
                break
            if kept and _iou(np.asarray(bx, float)[None], np.array([k[0] for k in kept], float)).max() > 0.2:
                continue
            kept.append((bx, bc))
        if kept:
            xyxy = np.vstack([xyxy.reshape(-1, 4)] + [np.asarray(k[0], float)[None] for k in kept])
            conf = np.r_[conf, [k[1] for k in kept]]
            kind = np.r_[kind, [BALL] * len(kept)]
            labels += ["ball"] * len(kept)
        self.labels_seen.update(labels)
        return Boxes(xyxy.reshape(-1, 4), np.asarray(conf, float), np.asarray(kind, int), labels)


@functools.lru_cache(maxsize=2)
def _onnx_session(weights: str, threads: int):
    """One ONNX Runtime session per model file, shared by every detector in the process (the
    API's preview and the runs), since a second copy would not fit a 512 MB server."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.enable_cpu_mem_arena = False  # smaller peak memory, at a small cost in speed
    if threads:
        so.intra_op_num_threads = threads
    return ort.InferenceSession(weights, so, providers=["CPUExecutionProvider"])


class OnnxDetector:
    """A YOLO model exported to ONNX (`scripts/export_onnx.py`), run with ONNX Runtime.

    No PyTorch or Ultralytics needed, so a server needs about half the memory: this is what
    the small free hosts run. The class names and input size are read from the export's
    metadata, so the same label mapping applies as for the .pt weights.
    """

    name = "onnx"

    def __init__(self, weights: str, conf: float = 0.1, iou: float = 0.7, threads: int | None = None):
        import ast

        n = threads or int(os.environ.get("TACTIQ_THREADS", "0") or 0)
        self.session = _onnx_session(str(weights), n)
        self.weights = str(weights)
        meta = self.session.get_modelmeta().custom_metadata_map
        names = ast.literal_eval(meta["names"]) if "names" in meta else {}
        self.names = {int(k): str(v) for k, v in dict(names).items()}
        self.kinds = class_map(self.names)
        if not self.kinds:
            raise ValueError(f"none of the classes in {weights} is a player, referee or ball: {self.names}")
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.height, self.width = int(inp.shape[2]), int(inp.shape[3])
        self.conf, self.iou = conf, iou
        self.labels_seen: Counter = Counter()
        self.dropped: Counter = Counter()

    def _letterbox(self, frame: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        import cv2

        h, w = frame.shape[:2]
        r = min(self.height / h, self.width / w)
        nh, nw = round(h * r), round(w * r)
        top, left = (self.height - nh) // 2, (self.width - nw) // 2
        canvas = np.full((self.height, self.width, 3), 114, np.uint8)
        canvas[top : top + nh, left : left + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return np.ascontiguousarray(x), r, left, top

    def __call__(self, frame: np.ndarray) -> Boxes:
        import cv2

        x, r, left, top = self._letterbox(frame)
        out = self.session.run(None, {self.input_name: x})[0][0]  # (4 + classes, anchors)
        scores = out[4:]
        cls = scores.argmax(0)
        conf = scores[cls, np.arange(scores.shape[1])]
        keep = (conf >= self.conf) & np.isin(cls, list(self.kinds))
        if not keep.any():
            return Boxes.empty()
        cx, cy, bw, bh = out[:4, keep]
        conf, cls = conf[keep], cls[keep]
        xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
        xyxy = (xyxy - [left, top, left, top]) / r
        idx = cv2.dnn.NMSBoxes(
            [[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in xyxy],
            conf.astype(float).tolist(), self.conf, self.iou,
        )
        idx = np.asarray(idx, int).reshape(-1)
        hh, ww = frame.shape[:2]
        xyxy = np.clip(xyxy[idx], 0, [ww, hh, ww, hh])
        return boxes_from_arrays(xyxy, conf[idx], cls[idx], self)


def boxes_from_arrays(xyxy, conf, cls, det) -> Boxes:
    """`Boxes` from raw model output, using the detector's `names` and `kinds`; counts labels."""
    cls = np.asarray(cls).astype(int)
    labels = [det.names.get(int(c), str(c)) for c in cls]
    det.labels_seen.update(labels)
    kinds = np.array([det.kinds.get(int(c), OTHER) for c in cls], int)
    det.dropped.update(lab for lab, k in zip(labels, kinds, strict=True) if k == OTHER)
    keep = kinds != OTHER
    return Boxes(
        np.asarray(xyxy, float).reshape(-1, 4)[keep],
        np.asarray(conf, float)[keep],
        kinds[keep],
        [lab for lab, k in zip(labels, keep, strict=True) if k],
    )


def _get(p, *names, default=None):
    for n in names:
        if isinstance(p, dict) and n in p:
            return p[n]
        if hasattr(p, n):
            return getattr(p, n)
    return default


def parse_predictions(result) -> list[tuple[float, float, float, float, float, str]]:
    """(x1, y1, x2, y2, confidence, label) from an `inference` result or a hosted-API dict.

    Roboflow gives the box centre and size; this turns them into corners.
    """
    preds = _get(result, "predictions", default=[]) or []
    out = []
    for p in preds:
        x, y = float(_get(p, "x")), float(_get(p, "y"))
        w, h = float(_get(p, "width")), float(_get(p, "height"))
        label = str(_get(p, "class_name", "class", default=""))
        out.append(
            (x - w / 2, y - h / 2, x + w / 2, y + h / 2, float(_get(p, "confidence", default=0.0)), label)
        )
    return out


class RoboflowDetector:
    """A Roboflow Universe model run through `inference.get_model`.

    The key comes only from ROBOFLOW_API_KEY. `labels_seen` counts every label the model
    returned, so a run shows which of its overlapping class names it really uses.
    """

    name = "roboflow"

    def __init__(self, model_id: str = ROBOFLOW_MODEL, conf: float = 0.1):
        key = os.environ.get(KEY_ENV, "").strip()
        if not key:
            raise RuntimeError(
                f"Set the {KEY_ENV} environment variable to your Roboflow API key first "
                f'(PowerShell: $env:{KEY_ENV}="..."; macOS/Linux: export {KEY_ENV}=...). '
                "The key is never read from the command line or saved."
            )
        try:
            from inference import get_model
        except ImportError as e:  # pragma: no cover - depends on the extra
            raise RuntimeError('Install the Roboflow extra first: pip install -e ".[vision,roboflow]"') from e
        self.model_id, self.conf = model_id, conf
        self.model = get_model(model_id=model_id, api_key=key)
        self.labels_seen: Counter = Counter()
        self.dropped: Counter = Counter()

    def __call__(self, frame: np.ndarray) -> Boxes:
        res = self.model.infer(frame, confidence=self.conf)
        res = res[0] if isinstance(res, list | tuple) else res
        rows = parse_predictions(res)
        self.labels_seen.update(r[5] for r in rows)
        kinds = np.array([kind_of(r[5]) for r in rows], int)
        self.dropped.update(r[5] for r, k in zip(rows, kinds, strict=True) if k == OTHER)
        keep = kinds != OTHER
        if not keep.any():
            return Boxes.empty()
        arr = np.array([r[:5] for r in rows], float)[keep]
        return Boxes(arr[:, :4], arr[:, 4], kinds[keep], [r[5] for r, k in zip(rows, keep, strict=True) if k])


def make(
    name: str,
    weights: str | None = None,
    imgsz: int = 1280,
    conf: float = 0.1,
    device: str = "cpu",
    model_id: str = ROBOFLOW_MODEL,
):
    if name == "roboflow":
        return RoboflowDetector(model_id=model_id, conf=conf)
    if name == "onnx" or (name == "yolo" and str(weights or default_weights()).endswith(".onnx")):
        return OnnxDetector(weights or default_weights(), conf=conf)
    if name == "yolo":
        return UltralyticsDetector(weights=weights, imgsz=imgsz, conf=conf, device=device)
    if name == "hybrid":
        return HybridDetector(own=weights, imgsz=imgsz, conf=conf, device=device)
    if name == "blobs":
        from ..synthetic import BlobDetector

        return BlobDetector()
    raise ValueError(f"unknown detector {name!r}: use hybrid, yolo, onnx, roboflow or blobs")


def summary(det) -> dict:
    """What the detector saw, for summary.json. Never includes the key."""
    s = {"detector": det.name, "labels_seen": dict(det.labels_seen.most_common())}
    if det.dropped:
        s["labels_dropped"] = dict(det.dropped.most_common())
    if getattr(det, "model_id", None):
        s["model_id"] = det.model_id
    if getattr(det, "weights", None):
        s["weights"] = det.weights
    return s

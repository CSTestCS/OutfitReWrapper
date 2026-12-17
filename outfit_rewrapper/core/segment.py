"""Finds individual clothing items in a reference image.

Primary detector: SegFormer-B2 fine-tuned for clothes parsing (ONNX, runs on
CPU through onnxruntime). If the model is unavailable, a GrabCut foreground +
colour clustering fallback is used. Every detected item can be split further
by colour and edited by hand in the UI.
"""
from __future__ import annotations

import os
import sys
import urllib.request
from dataclasses import dataclass, field

import cv2
import numpy as np

LABELS = ["Background", "Hat", "Hair", "Sunglasses", "Upper-clothes", "Skirt", "Pants",
          "Dress", "Belt", "Left-shoe", "Right-shoe", "Face", "Left-leg", "Right-leg",
          "Left-arm", "Right-arm", "Bag", "Scarf"]

# detector label -> (item name, suggested VRoid clothing type)
ITEM_CLASSES = {
    "Upper-clothes": ("Top", "tops"),
    "Skirt": ("Skirt", "bottoms"),
    "Pants": ("Pants", "bottoms"),
    "Dress": ("Dress", "onepiece"),
    "Shoes": ("Shoes", "shoes"),
    "Hat": ("Hat", "hat"),
    "Belt": ("Belt", "accessory"),
    "Scarf": ("Scarf", "accessory"),
    "Bag": ("Bag", "accessory"),
}

MODEL_FILE = "segformer_b2_clothes_quantized.onnx"
MODEL_URL = "https://huggingface.co/Xenova/segformer_b2_clothes/resolve/main/onnx/model_quantized.onnx"


@dataclass
class ClothingItem:
    name: str
    suggested_type: str
    mask: np.ndarray                 # bool (H,W) in reference-image pixels
    source: str = "detector"
    color: tuple[int, int, int] = (255, 255, 255)
    extra: dict = field(default_factory=dict)

    def bbox(self):
        ys, xs = np.nonzero(self.mask)
        if len(xs) == 0:
            return 0, 0, 1, 1
        return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _resource_dirs():
    dirs = []
    if getattr(sys, "_MEIPASS", None):
        dirs.append(os.path.join(sys._MEIPASS, "outfit_rewrapper", "models"))
    dirs.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"))
    dirs.append(user_model_dir())
    return dirs


def user_model_dir():
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "OutfitReWrapper", "models")


def find_model() -> str | None:
    for d in _resource_dirs():
        p = os.path.join(d, MODEL_FILE)
        if os.path.isfile(p):
            return p
    return None


def download_model(progress=None) -> str:
    os.makedirs(user_model_dir(), exist_ok=True)
    dst = os.path.join(user_model_dir(), MODEL_FILE)
    tmp = dst + ".part"
    with urllib.request.urlopen(MODEL_URL, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            if progress and total:
                progress(got / total)
    os.replace(tmp, dst)
    return dst


class ClothesSegmenter:
    def __init__(self, model_path: str | None = None):
        import onnxruntime as ort
        self.path = model_path or find_model()
        if not self.path:
            raise FileNotFoundError("Clothing detection model not found.")
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(self.path, so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name

    def label_map(self, rgb: np.ndarray, size: int = 512) -> np.ndarray:
        h, w = rgb.shape[:2]
        x = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        x = x.transpose(2, 0, 1)[None]
        logits = self.sess.run(None, {self.inp: x})[0][0]           # (18, s/4, s/4)
        up = np.stack([cv2.resize(l, (w, h), interpolation=cv2.INTER_LINEAR) for l in logits])
        return up.argmax(0).astype(np.uint8)


def _clean(mask: np.ndarray, min_frac=0.0005) -> np.ndarray:
    m = mask.astype(np.uint8)
    k = max(1, int(round(min(m.shape) / 300)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros(n, bool)
    area_min = min_frac * m.size
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= area_min
    return keep[lab]


def mean_color(rgb, mask):
    if mask.sum() == 0:
        return (128, 128, 128)
    c = np.median(rgb[mask], axis=0)
    return tuple(int(v) for v in c)


def detect_items(rgb: np.ndarray, segmenter: ClothesSegmenter | None) -> tuple[list[ClothingItem], np.ndarray | None]:
    """Returns (items, label_map)."""
    items: list[ClothingItem] = []
    lab = None
    if segmenter is not None:
        lab = segmenter.label_map(rgb)
        groups = {"Shoes": [LABELS.index("Left-shoe"), LABELS.index("Right-shoe")]}
        for name in ITEM_CLASSES:
            ids = groups.get(name, [LABELS.index(name)] if name in LABELS else [])
            m = _clean(np.isin(lab, ids))
            if m.sum() < 0.002 * m.size:
                continue
            nm, typ = ITEM_CLASSES[name]
            items.append(ClothingItem(nm, typ, m, "detector", mean_color(rgb, m)))
    else:
        fg = foreground_mask(rgb)
        items.append(ClothingItem("Outfit (whole figure)", "onepiece", fg, "fallback", mean_color(rgb, fg)))
    return items, lab


def foreground_mask(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    # images with transparency: use alpha directly (handled by caller); else GrabCut
    rect = (int(w * 0.03), int(h * 0.02), int(w * 0.94), int(h * 0.96))
    return grabcut_rect(rgb, rect)


def grabcut_rect(rgb: np.ndarray, rect, iters=5) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = min(1.0, 700.0 / max(h, w))
    small = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale)))) if scale < 1 else rgb
    x, y, rw, rh = [int(round(v * scale)) for v in rect]
    rw, rh = max(rw, 2), max(rh, 2)
    mask = np.zeros(small.shape[:2], np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), mask, (x, y, rw, rh), bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        mask[y:y + rh, x:x + rw] = cv2.GC_FGD
    m = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    if scale < 1:
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    return _clean(m)


def split_by_color(rgb: np.ndarray, item: ClothingItem, k: int) -> list[ClothingItem]:
    """Splits one item into k colour regions (e.g. jacket vs. shirt)."""
    m = item.mask
    px = rgb[m].astype(np.float32)
    if len(px) < k * 10:
        return [item]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    feats = lab[m]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    sample = feats if len(feats) < 200000 else feats[np.random.default_rng(0).choice(len(feats), 200000, replace=False)]
    _, _, centers = cv2.kmeans(sample, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    d = ((feats[:, None, :] - centers[None]) ** 2).sum(-1)
    assign = d.argmin(1)
    full = np.full(m.shape, -1, np.int32)
    full[m] = assign
    out = []
    for i in range(k):
        mi = full == i
        mi = cv2.medianBlur(mi.astype(np.uint8), 5).astype(bool) & m
        mi = _clean(mi, 0.0002)
        if mi.sum() == 0:
            continue
        out.append(ClothingItem(f"{item.name} – part {i + 1}", item.suggested_type, mi, "split", mean_color(rgb, mi)))
    out.sort(key=lambda it: -it.mask.sum())
    return out or [item]


def figure_info(lab: np.ndarray | None):
    """From the detector's label map: (figure height in px or None, occluder mask).

    The height is only returned when the whole figure (head to feet) is in the
    picture, so it can be used as a reliable scale reference."""
    if lab is None:
        return None, None
    person = (lab != 0) & (lab != LABELS.index("Bag"))
    person = _clean(person, 0.002)
    occl = np.isin(lab, [LABELS.index(n) for n in ("Hair", "Bag", "Sunglasses", "Scarf")])
    ys = np.nonzero(person.any(1))[0]
    if len(ys) == 0:
        return None, occl
    has_head = np.isin(lab, [LABELS.index("Hair"), LABELS.index("Face"), LABELS.index("Hat")]).sum() > 0.001 * lab.size
    feet = np.isin(lab, [LABELS.index("Left-shoe"), LABELS.index("Right-shoe")])
    legs = np.isin(lab, [LABELS.index("Left-leg"), LABELS.index("Right-leg")])
    h = lab.shape[0]
    rows = np.nonzero(person.sum(1) > max(2, 0.002 * lab.shape[1]))[0]
    top, bot = rows.min(), rows.max()
    full = has_head and (feet.sum() > 0.0005 * lab.size or (legs.any() and bot < h - 3)) and top > 0
    return (float(bot - top + 1) if full else None), occl

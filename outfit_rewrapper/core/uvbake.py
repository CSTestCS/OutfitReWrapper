"""Projects a clothing item from a reference image onto a VRoid UV layout.

For every texel of the target texture we know (from the VRM mesh) which
triangle covers it, and therefore its 3D position and surface normal. The
texel is coloured by projecting that 3D point into the front reference image
(and the back of the garment from a back image, or from the front). Because
the texel -> 3D mapping comes from the user's own VRoid export, the result is
aligned to VRoid's UV islands by construction.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


# --------------------------------------------------------------------------
# texel geometry
# --------------------------------------------------------------------------
@dataclass
class TexelGeometry:
    width: int
    height: int
    valid: np.ndarray        # (H,W) bool
    ys: np.ndarray           # (K,) row of each valid texel
    xs: np.ndarray           # (K,)
    P: np.ndarray            # (K,3) 3D position
    N: np.ndarray            # (K,3) normal
    uv: np.ndarray           # (T,3,2) triangles (for wireframes)
    A: np.ndarray | None = None   # (K,) interpolated extra attribute (sleeve weight)


def build_texel_geometry(uv: np.ndarray, pos: np.ndarray, nrm: np.ndarray,
                         width: int, height: int, attr: np.ndarray | None = None) -> TexelGeometry:
    T = uv.shape[0]
    idmap = np.zeros((height, width), np.float32)
    shift = 4
    pts = np.round((uv * np.array([width, height], np.float32) - 0.5) * (1 << shift)).astype(np.int32)
    for t in range(T):
        cv2.fillPoly(idmap, [pts[t]], float(t + 1), lineType=cv2.LINE_8, shift=shift)
    valid = idmap > 0
    ys, xs = np.nonzero(valid)
    tid = idmap[ys, xs].astype(np.int64) - 1
    q = np.stack([(xs + 0.5) / width, (ys + 0.5) / height], 1).astype(np.float64)
    a, b, c = uv[tid, 0].astype(np.float64), uv[tid, 1].astype(np.float64), uv[tid, 2].astype(np.float64)
    v0, v1, v2 = b - a, c - a, q - a
    d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
    d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) < 1e-18, 1e-18, den)
    w1 = (d11 * d20 - d01 * d21) / den
    w2 = (d00 * d21 - d01 * d20) / den
    bc = np.clip(np.stack([1 - w1 - w2, w1, w2], 1), 0, None)
    bc /= np.maximum(bc.sum(1, keepdims=True), 1e-9)
    P = (pos[tid] * bc[:, :, None]).sum(1)
    N = (nrm[tid] * bc[:, :, None]).sum(1)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    A = (attr[tid] * bc).sum(1).astype(np.float32) if attr is not None else None
    return TexelGeometry(width, height, valid, ys, xs, P.astype(np.float32), N.astype(np.float32), uv, A)


def draw_wireframe(uv: np.ndarray, width: int, height: int, color=(0, 255, 255, 255), thickness=1) -> np.ndarray:
    img = np.zeros((height, width, 4), np.uint8)
    shift = 4
    pts = np.round((uv * np.array([width, height], np.float32) - 0.5) * (1 << shift)).astype(np.int32)
    cv2.polylines(img, list(pts), True, color, thickness, cv2.LINE_AA, shift)
    return img


def uv_guide(uv: np.ndarray, width: int, height: int) -> np.ndarray:
    """A VRoid-style UV guide: grey islands with wire edges, transparent elsewhere."""
    img = np.zeros((height, width, 4), np.uint8)
    shift = 4
    pts = np.round((uv * np.array([width, height], np.float32) - 0.5) * (1 << shift)).astype(np.int32)
    cv2.fillPoly(img, list(pts), (200, 200, 200, 255), cv2.LINE_8, shift)
    cv2.polylines(img, list(pts), True, (40, 40, 40, 255), max(1, width // 1024), cv2.LINE_AA, shift)
    return img


# --------------------------------------------------------------------------
# reference preparation
# --------------------------------------------------------------------------
def nearest_fill(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Colours every pixel outside `mask` with the nearest garment pixel."""
    if mask.all() or not mask.any():
        return rgb.copy()
    src = (~mask).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(mask)
    lut = np.zeros((labels.max() + 1, 3), np.uint8)
    lut[labels[ys, xs]] = rgb[ys, xs]
    out = lut[labels]
    out[mask] = rgb[mask]
    return out


def robust_bbox(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        h, w = mask.shape
        return 0.0, 0.0, float(w), float(h)
    x0, x1 = np.percentile(xs, [1, 99])
    y0, y1 = np.percentile(ys, [0.5, 99.5])
    return float(x0), float(y0), float(x1 + 1), float(y1 + 1)


def flatten_shading(rgb: np.ndarray, mask: np.ndarray, amount: float) -> np.ndarray:
    """Removes large-scale light/shadow baked into the drawing."""
    if amount <= 0:
        return rgb
    f = rgb.astype(np.float32) / 255.0
    lum = f @ np.array([0.299, 0.587, 0.114], np.float32)
    k = max(3, int(max(rgb.shape[:2]) / 12) | 1)
    m = mask.astype(np.float32)
    blur = cv2.GaussianBlur(lum * m, (k, k), 0) / np.maximum(cv2.GaussianBlur(m, (k, k), 0), 1e-4)
    target = np.median(lum[mask]) if mask.any() else 0.5
    gain = np.clip(target / np.maximum(blur, 1e-3), 0.4, 2.5)
    gain = 1 + (gain - 1) * amount
    out = np.clip(f * gain[..., None], 0, 1)
    return (out * 255).astype(np.uint8)


def simplify_palette(rgb: np.ndarray, mask: np.ndarray, n: int) -> np.ndarray:
    """Cel-style colour reduction inside the garment (anime look)."""
    if n <= 1 or not mask.any():
        return rgb
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    feats = lab[mask]
    sample = feats if len(feats) <= 100000 else feats[np.random.default_rng(1).choice(len(feats), 100000, replace=False)]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    _, _, centers = cv2.kmeans(sample, n, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    out_lab = lab.copy()
    idx = np.empty(len(feats), np.int64)
    for s in range(0, len(feats), 262144):
        ch = feats[s:s + 262144]
        idx[s:s + 262144] = ((ch[:, None, :] - centers[None]) ** 2).sum(-1).argmin(1)
    out_lab[mask] = centers[idx]
    return cv2.cvtColor(np.clip(out_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def _largest_rect(mask: np.ndarray):
    """Largest axis-aligned rectangle of True pixels (x0, y0, x1, y1)."""
    h, w = mask.shape
    heights = np.zeros(w, np.int32)
    best = (0, 0, 0, 0, 0)
    for y in range(h):
        heights = np.where(mask[y], heights + 1, 0)
        stack = []
        for x in range(w + 1):
            cur = heights[x] if x < w else 0
            start = x
            while stack and stack[-1][1] >= cur:
                sx, sh = stack.pop()
                area = sh * (x - sx)
                if area > best[0]:
                    best = (area, sx, y - sh + 1, x, y + 1)
                start = sx
            stack.append((start, cur))
    return best[1:]


def _fill_holes(m: np.ndarray) -> np.ndarray:
    m8 = m.astype(np.uint8)
    h, w = m8.shape
    ff = np.pad(m8, 1)
    mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 2)
    return (ff[1:-1, 1:-1] != 2)


class ReferenceView:
    """One reference picture (front or back) of a single clothing item.

    rgb            the picture
    mask           pixels that show the item
    occluders      pixels of things in front of the item (hair, bag…) – the
                   item is assumed to continue underneath them
    px_per_m       image pixels per metre of body height (from the whole
                   figure) – keeps patterns at the right size
    """

    def __init__(self, rgb: np.ndarray, mask: np.ndarray, occluders: np.ndarray | None = None,
                 px_per_m: float | None = None):
        self.rgb = rgb
        self.mask = mask.astype(bool)
        self.px_per_m = px_per_m
        self.bbox = robust_bbox(self.mask)
        self._cache: dict = {}
        self.main_color = (np.median(rgb[self.mask], axis=0) if self.mask.any() else np.array([200, 200, 200])).astype(np.float32)
        bh = self.bbox[3] - self.bbox[1]
        # item outline used to cut the garment's shape
        shape = self.mask.copy()
        if occluders is not None and self.mask.any():
            hull = cv2.convexHull(np.argwhere(self.mask)[:, ::-1].astype(np.int32))
            hm = np.zeros(self.mask.shape, np.uint8)
            cv2.fillConvexPoly(hm, hull, 1)
            shape |= (hm > 0) & occluders
        k = max(3, int(bh * 0.03) | 1)
        shape = cv2.morphologyEx(shape.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
        self.shape = _fill_holes(shape)
        # reliable interior (detector outlines bleed into the background)
        e = int(np.clip(bh * 0.012, 1, 12))
        core = cv2.erode(self.mask.astype(np.uint8), np.ones((2 * e + 1, 2 * e + 1), np.uint8)) > 0
        self.core = core if core.sum() > 0.3 * self.mask.sum() else self.mask
        # top centre of the item (collar / waistband) used as anchor
        ys, xs = np.nonzero(self.mask)
        if len(ys):
            top = self.bbox[1]
            band = ys < top + 0.15 * bh
            self.anchor = (float(np.median(xs[band])) if band.any() else (self.bbox[0] + self.bbox[2]) / 2, float(top))
        else:
            self.anchor = (0.0, 0.0)

    def prepared(self, flatten: float, palette: int, detail_blur: float):
        key = (round(flatten, 3), int(palette), round(detail_blur, 3))
        if key not in self._cache:
            if len(self._cache) > 6:
                self._cache.clear()
            img = flatten_shading(self.rgb, self.mask, flatten)
            img = simplify_palette(img, self.mask, palette)
            if detail_blur > 0:
                s = detail_blur * max(img.shape[:2]) / 60.0
                img = cv2.GaussianBlur(img, (0, 0), s)
            filled = nearest_fill(img, self.core)
            tile = self._fabric_tile(img)
            weight = self._direct_weight()
            self._cache[key] = dict(img=filled.astype(np.float32), tile=tile, weight=weight,
                                    shape=self._soft_shape(), body_shape=self._soft_shape(True))
        return self._cache[key]

    def _direct_weight(self):
        d = cv2.distanceTransform(self.core.astype(np.uint8), cv2.DIST_L2, 3)
        r = max(2.0, (self.bbox[3] - self.bbox[1]) * 0.02)
        return np.clip(d / r, 0, 1).astype(np.float32)

    def _soft_shape(self, rows_filled=False):
        s = self.shape
        if rows_filled and s.any():
            # body panels: no holes between arms and torso (armpits, waist gaps)
            idx = np.arange(s.shape[1])
            has = s.any(1)
            left = np.where(has, s.argmax(1), s.shape[1])
            right = np.where(has, s.shape[1] - 1 - s[:, ::-1].argmax(1), -1)
            s = (idx[None, :] >= left[:, None]) & (idx[None, :] <= right[:, None])
        s = s.astype(np.float32)
        k = max(3, int((self.bbox[3] - self.bbox[1]) * 0.01) | 1)
        return cv2.GaussianBlur(s, (k, k), 0)

    def _fabric_tile(self, img):
        """A seamless swatch of the item's fabric (largest clean rectangle,
        lighting removed, mirror-tiled)."""
        m = self.core
        h, w = m.shape
        f = min(1.0, 160.0 / max(h, w))
        small = cv2.resize(m.astype(np.uint8), (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_NEAREST) > 0
        x0, y0, x1, y1 = _largest_rect(small)
        if (x1 - x0) * (y1 - y0) == 0:
            c = np.empty((8, 8, 3), np.float32); c[:] = self.main_color
            return c
        x0, y0, x1, y1 = int(x0 / f), int(y0 / f), int(x1 / f), int(y1 / f)
        patch = img[y0:y1, x0:x1].astype(np.float32)
        if patch.shape[0] < 4 or patch.shape[1] < 4:
            c = np.empty((8, 8, 3), np.float32); c[:] = self.main_color
            return c
        # remove the photo's large-scale light gradient so repeats don't show
        # (folds and light gradients are broader than the fabric's pattern)
        lum = patch @ np.array([0.299, 0.587, 0.114], np.float32)
        sig = max(2.0, min(patch.shape[:2]) / 6.0)
        low = cv2.GaussianBlur(lum, (0, 0), sig)
        gain = np.clip(np.median(lum) / np.maximum(low, 1.0), 0.5, 2.0)
        patch = np.clip(patch * gain[..., None], 0, 255)
        return make_seamless(patch)


def make_seamless(patch: np.ndarray) -> np.ndarray:
    """Tileable version of a swatch: cross-fade with a half-offset copy so the
    edges wrap invisibly (no mirror symmetry)."""
    h, w = patch.shape[:2]
    if h < 8 or w < 8:
        return patch.astype(np.float32)
    shifted = np.roll(np.roll(patch, h // 2, 0), w // 2, 1)
    wy = 1 - np.abs(np.linspace(-1, 1, h, dtype=np.float32))
    wx = 1 - np.abs(np.linspace(-1, 1, w, dtype=np.float32))
    a = np.clip(np.minimum(wy[:, None], wx[None, :]) * 2.5, 0, 1)[..., None]   # 1 in the middle, 0 at edges
    return np.ascontiguousarray((patch * a + shifted * (1 - a)).astype(np.float32))


# --------------------------------------------------------------------------
# settings & baking
# --------------------------------------------------------------------------
BACK_MODES = {
    "fabric": "Fabric from the reference (no front details)",
    "mirror": "Copy the front picture",
    "solid": "Solid main colour",
    "image": "Back reference image",
}
FIT_MODES = {
    "body": "Match body size (keeps pattern scale)",
    "item": "Stretch item to fill the garment",
}


@dataclass
class BakeSettings:
    # placement
    fit: str = "body"
    scale: float = 1.0
    stretch_x: float = 1.0
    offset_x: float = 0.0
    offset_y: float = 0.0
    arm_angle: float = 70.0
    back_mode: str = "fabric"
    side_blend: float = 0.3
    cut_to_shape: bool = True
    shape_margin: float = 0.03
    # reference clean-up
    flatten: float = 0.0
    palette: int = 0
    detail_blur: float = 0.0
    fabric_scale: float = 1.0
    # colour
    hue: float = 0.0
    saturation: float = 1.0
    brightness: float = 1.0
    contrast: float = 1.0
    tint: tuple = (255, 255, 255)
    tint_amount: float = 0.0
    # shading
    vroid_shading: float = 0.5
    light_strength: float = 0.0
    light_azimuth: float = 30.0
    light_elevation: float = 45.0
    ambient: float = 0.55
    edge_darken: float = 0.0
    # output
    background: str = "transparent"       # transparent | original | color
    background_color: tuple = (255, 255, 255)
    padding: int = 8
    extra: dict = field(default_factory=dict)


def _sample(img: np.ndarray, px: np.ndarray, py: np.ndarray, wrap=False) -> np.ndarray:
    """Bilinear sample of `img` at float pixel positions (K,), returns (K,C)."""
    K = len(px)
    side = int(np.ceil(np.sqrt(max(K, 1))))
    mx = np.zeros(side * side, np.float32); my = np.zeros(side * side, np.float32)
    if wrap:
        h, w = img.shape[:2]
        px = np.mod(px, w); py = np.mod(py, h)
    mx[:K] = px; my[:K] = py
    r = cv2.remap(img, mx.reshape(side, side), my.reshape(side, side), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_WRAP if wrap else cv2.BORDER_REPLICATE)
    return r.reshape(side * side, -1)[:K]


def garment_frame(geom: TexelGeometry, front_sign: float):
    sx = geom.P[:, 0] * front_sign
    sy = geom.P[:, 1]
    facing = geom.N[:, 2] * front_sign
    sel = facing > 0.2
    if sel.sum() < 20:
        sel = np.ones_like(facing, bool)
    x0, x1 = np.percentile(sx[sel], [2, 98])
    y0, y1 = np.percentile(sy[sel], [1, 99.5])
    return sx, sy, facing, (float(x0), float(y0), float(x1), float(y1))


def _scale(ref: ReferenceView, frame, s: BakeSettings):
    gx0, gy0, gx1, gy1 = frame
    bx0, by0, bx1, by1 = ref.bbox
    if s.fit == "body" and ref.px_per_m:
        return ref.px_per_m * s.scale
    return (by1 - by0) / max(gy1 - gy0, 1e-6) * s.scale


def _project(ref: ReferenceView, sx, sy, frame, s: BakeSettings, mirror: bool):
    """Model (screen-space metres) -> reference pixels."""
    gx0, gy0, gx1, gy1 = frame
    bx0, by0, bx1, by1 = ref.bbox
    bw, bh = bx1 - bx0, by1 - by0
    k = _scale(ref, frame, s)
    sgn = -1 if mirror else 1
    if s.fit == "body" and ref.px_per_m:
        ax, ay = ref.anchor          # item top centre  <->  garment top centre
        px = ax + sgn * (sx - (gx0 + gx1) / 2) * k * s.stretch_x + sgn * s.offset_x * bw
        py = ay + (gy1 - sy) * k + s.offset_y * bh
    else:
        px = (bx0 + bx1) / 2 + sgn * (sx - (gx0 + gx1) / 2) * k * s.stretch_x + sgn * s.offset_x * bw
        py = (by0 + by1) / 2 - (sy - (gy0 + gy1) / 2) * k + s.offset_y * bh
    return px.astype(np.float32), py.astype(np.float32), k


def _triplanar(tile, P, N, k, front_sign, fabric_scale):
    """Wraps the fabric swatch around the garment at the reference's scale."""
    kk = k / max(fabric_scale, 1e-3)
    sx = P[:, 0] * front_sign * kk
    sy = -P[:, 1] * kk
    sz = P[:, 2] * kk
    w = np.abs(N) ** 4
    w /= np.maximum(w.sum(1, keepdims=True), 1e-6)
    out = _sample(tile, sx, sy, wrap=True) * w[:, 2:3]
    out += _sample(tile, sz + 0.37 * tile.shape[1], sy, wrap=True) * w[:, 0:1]
    out += _sample(tile, sx, sz + 0.53 * tile.shape[0], wrap=True) * w[:, 1:2]
    return out


def _hsv_adjust(col: np.ndarray, s: BakeSettings) -> np.ndarray:
    """col: (K,3) float 0..255"""
    c = col
    if s.hue or s.saturation != 1.0:
        img = np.clip(c, 0, 255).astype(np.uint8).reshape(-1, 1, 3)
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV_FULL).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + s.hue / 360.0 * 256.0) % 256.0
        hsv[..., 1] = np.clip(hsv[..., 1] * s.saturation, 0, 255)
        c = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB_FULL).reshape(-1, 3).astype(np.float32)
    if s.contrast != 1.0:
        c = (c - 128.0) * s.contrast + 128.0
    if s.brightness != 1.0:
        c = c * s.brightness
    if s.tint_amount > 0:
        t = np.array(s.tint, np.float32)
        lum = (c @ np.array([0.299, 0.587, 0.114], np.float32))[:, None] / 255.0
        c = c * (1 - s.tint_amount) + (t * lum * 1.15) * s.tint_amount
    return np.clip(c, 0, 255)


def _pad(rgb: np.ndarray, valid: np.ndarray, iters: int):
    """Extends island colours outwards to hide seams (texture gutter)."""
    col = rgb.astype(np.float32) * valid[..., None]
    w = valid.astype(np.float32)
    cur_valid = valid.copy()
    for _ in range(iters):
        cs = cv2.blur(col, (3, 3))
        ws = cv2.blur(w, (3, 3))
        grow = (~cur_valid) & (ws > 1e-4)
        col[grow] = cs[grow] / ws[grow][:, None]
        w[grow] = 1.0
        cur_valid |= grow
    return col, cur_valid


def fold_shading(original: np.ndarray, geom: TexelGeometry) -> np.ndarray:
    """Per-texel fold/seam shading factor taken from VRoid's own texture:
    only the local light/dark variation, not the garment's base colour."""
    H, W = geom.height, geom.width
    o = original if original.shape[:2] == (H, W) else cv2.resize(original, (W, H), interpolation=cv2.INTER_AREA)
    lum = o[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    if o.shape[2] == 4:
        vis = (o[..., 3] > 20) & geom.valid
    else:
        vis = geom.valid
    m = vis.astype(np.float32)
    fine = max(0.6, W / 1024.0)
    lum = cv2.GaussianBlur(lum, (0, 0), fine)                       # drops tiny print / text
    big = max(4.0, W / 24.0)
    num = cv2.GaussianBlur(lum * m, (0, 0), big)
    den = cv2.GaussianBlur(m, (0, 0), big)
    local = num / np.maximum(den, 1e-4)
    ratio = (lum + 8.0) / (local + 8.0)
    ratio = np.where(vis, ratio, 1.0)
    return np.clip(ratio[geom.ys, geom.xs], 0.45, 1.35).astype(np.float32)


def bake(geom: TexelGeometry, front_sign: float, front: ReferenceView,
         back: ReferenceView | None, s: BakeSettings,
         original: np.ndarray | None = None) -> np.ndarray:
    """Returns an RGBA uint8 texture of size (geom.height, geom.width)."""
    H, W = geom.height, geom.width
    sx, sy, facing, frame = garment_frame(geom, front_sign)

    F = front.prepared(s.flatten, s.palette, s.detail_blur)
    px, py, k = _project(front, sx, sy, frame, s, mirror=False)
    direct_f = _sample(F["img"], px, py)
    wdir_f = _sample(F["weight"], px, py)[:, 0]
    fabric = _triplanar(F["tile"], geom.P, geom.N, k, front_sign, s.fabric_scale)

    sb = max(s.side_blend, 1e-3)
    t = np.clip((facing + sb) / (2 * sb), 0, 1)
    wf = t * t * (3 - 2 * t)                       # 1 = faces the viewer of the front picture

    # front half: the picture where the item is visible, fabric elsewhere
    a = (wdir_f * wf)[:, None]
    col_front = direct_f * a + fabric * (1 - a)

    # back half
    if s.back_mode == "image" and back is not None:
        B = back.prepared(s.flatten, s.palette, s.detail_blur)
        bpx, bpy, kb = _project(back, sx, sy, frame, s, mirror=True)
        wb = _sample(B["weight"], bpx, bpy)[:, 0][:, None]
        fab_b = _triplanar(B["tile"], geom.P, geom.N, kb, front_sign, s.fabric_scale)
        col_back = _sample(B["img"], bpx, bpy) * wb + fab_b * (1 - wb)
    elif s.back_mode == "mirror":
        wb = wdir_f[:, None]
        col_back = direct_f * wb + fabric * (1 - wb)
    elif s.back_mode == "solid":
        col_back = np.tile(front.main_color[None], (len(px), 1))
    else:
        col_back = fabric
    col = col_front * wf[:, None] + col_back * (1 - wf[:, None])

    # garment shape: cut away what the reference item does not cover
    alpha_t = None
    if s.cut_to_shape:
        def grown(img, ref):
            g = s.shape_margin * (ref.bbox[3] - ref.bbox[1])
            if g > 0.5:
                kk = int(g) * 2 + 1
                img = cv2.dilate(img, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
            return img

        def inside_of(P_, ref, x, y):
            # sleeves follow the exact outline (sleeve length); body panels the
            # gap-filled one, so arms hanging close to the body don't punch holes
            exact = _sample(grown(P_["shape"], ref), x, y)[:, 0]
            if geom.A is None:
                return exact
            body = _sample(grown(P_["body_shape"], ref), x, y)[:, 0]
            aw = np.clip(geom.A * 1.5, 0, 1)
            return exact * aw + np.maximum(exact, body) * (1 - aw)

        inside = inside_of(F, front, px, py)
        if s.back_mode == "image" and back is not None:
            # the silhouette is the same from both sides: keep what either view covers
            inside = inside * wf + np.maximum(inside, inside_of(B, back, bpx, bpy)) * (1 - wf)
        alpha_t = np.clip((inside - 0.25) / 0.5, 0, 1)

    col = _hsv_adjust(col, s)

    # ---- shading ---------------------------------------------------------
    shade = np.ones(len(col), np.float32)
    if s.vroid_shading > 0 and original is not None:
        shade *= 1 + (fold_shading(original, geom) - 1) * s.vroid_shading
    if s.light_strength > 0:
        az, el = np.radians(s.light_azimuth), np.radians(s.light_elevation)
        L = np.array([np.sin(az) * np.cos(el) * front_sign, np.sin(el), np.cos(az) * np.cos(el) * front_sign], np.float32)
        lam = np.clip(geom.N @ L, 0, 1)
        lit = s.ambient + (1 - s.ambient) * lam
        shade *= 1 - s.light_strength * (1 - lit)
    if s.edge_darken > 0:
        dist = cv2.distanceTransform(geom.valid.astype(np.uint8), cv2.DIST_L2, 3)
        r = max(W, H) / 512.0 * 3.0
        shade *= 1 - s.edge_darken * np.exp(-dist[geom.ys, geom.xs] / r)
    col = np.clip(col * shade[:, None], 0, 255)

    # ---- compose -----------------------------------------------------------
    rgb = np.zeros((H, W, 3), np.float32)
    rgb[geom.ys, geom.xs] = col
    alpha_map = np.zeros((H, W), np.float32)
    alpha_map[geom.ys, geom.xs] = 1.0 if alpha_t is None else alpha_t
    pad = int(round(s.padding * max(W, H) / 2048.0)) if s.padding > 0 else 0
    if pad > 0:
        rgb, grown = _pad(rgb, geom.valid, pad)
        if alpha_t is None:
            alpha_map = grown.astype(np.float32)
        else:
            a_pad, _ = _pad(np.repeat(alpha_map[..., None], 3, 2), geom.valid, pad)
            alpha_map = np.where(grown, a_pad[..., 0], 0)
    out = np.zeros((H, W, 4), np.float32)
    if s.background == "original" and original is not None:
        o = original if original.shape[:2] == (H, W) else cv2.resize(original, (W, H), interpolation=cv2.INTER_AREA)
        base = o[..., :3].astype(np.float32)
        out[..., 3] = 255
    elif s.background == "color":
        base = np.empty((H, W, 3), np.float32); base[:] = s.background_color
        out[..., 3] = 255
    else:
        base = rgb
        out[..., 3] = alpha_map * 255
    if s.background != "transparent":
        a = alpha_map[..., None]
        out[..., :3] = rgb * a + base * (1 - a)
    else:
        out[..., :3] = rgb
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# quick front/back preview of the textured model (point splatting)
# --------------------------------------------------------------------------
def _sub(g: TexelGeometry, keep: np.ndarray) -> TexelGeometry:
    return TexelGeometry(g.width, g.height, g.valid, g.ys[keep], g.xs[keep], g.P[keep], g.N[keep], g.uv,
                         None if g.A is None else g.A[keep])


def render_view(parts, front_sign: float, size=(420, 640), back=False, bg=(235, 235, 240)):
    """parts: list of (geom, colors (K,3) or (K,4) uint8). Texels with alpha
    below 50% are invisible, like transparent texture areas in VRoid.
    Returns an RGB image."""
    parts = [(g, c[:, :3]) if c.shape[1] == 3 else (_sub(g, c[:, 3] >= 128), c[c[:, 3] >= 128, :3]) for g, c in parts]
    parts = [(g, c) for g, c in parts if len(c)]
    if not parts:
        return np.full((size[1], size[0], 3), bg, np.uint8)
    Wc, Hc = size
    allP = np.concatenate([g.P for g, _ in parts]) if parts else np.zeros((1, 3))
    sgn = -front_sign if back else front_sign
    sx_all = allP[:, 0] * sgn
    x0, x1 = sx_all.min(), sx_all.max()
    y0, y1 = allP[:, 1].min(), allP[:, 1].max()
    k = 0.94 * min(Wc / max(x1 - x0, 1e-6), Hc / max(y1 - y0, 1e-6))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    xs, ys, zs, cs = [], [], [], []
    for g, c in parts:
        xs.append(((g.P[:, 0] * sgn - cx) * k + Wc / 2).astype(np.int32))
        ys.append(((cy - g.P[:, 1]) * k + Hc / 2).astype(np.int32))
        zs.append(g.P[:, 2] * sgn)
        cs.append(c)
    X, Y, Z, C = map(np.concatenate, (xs, ys, zs, cs))
    # 2x2 splats so that front surfaces fully hide what is behind them
    X = np.concatenate([X, X + 1, X, X + 1]); Y = np.concatenate([Y, Y, Y + 1, Y + 1])
    Z = np.tile(Z, 4); C = np.tile(C, (4, 1))
    ok = (X >= 0) & (X < Wc) & (Y >= 0) & (Y < Hc)
    X, Y, Z, C = X[ok], Y[ok], Z[ok], C[ok]
    order = np.argsort(Z, kind="stable")            # far -> near
    img = np.zeros((Hc, Wc, 3), np.uint8)
    cov = np.zeros((Hc, Wc), np.uint8)
    flat = Y[order] * Wc + X[order]
    last = np.unique(flat[::-1], return_index=True)[1]    # nearest sample per pixel
    sel = order[::-1][last]
    img.reshape(-1, 3)[Y[sel] * Wc + X[sel]] = C[sel]
    cov.reshape(-1)[Y[sel] * Wc + X[sel]] = 1
    # close pin-holes
    dil = cv2.dilate(img, np.ones((3, 3), np.uint8))
    cdil = cv2.dilate(cov, np.ones((3, 3), np.uint8))
    hole = (cov == 0) & (cdil > 0)
    img[hole] = dil[hole]
    cov[hole] = 1
    out = np.empty_like(img); out[:] = bg
    out[cov > 0] = img[cov > 0]
    return out


def texel_colors(geom: TexelGeometry, tex: np.ndarray, keep_alpha: bool = False) -> np.ndarray:
    """Look up colours of `geom` texels in a texture of any resolution.
    With keep_alpha the result is RGBA, otherwise alpha is flattened."""
    h, w = tex.shape[:2]
    if (h, w) == (geom.height, geom.width):
        c = tex[geom.ys, geom.xs]
    else:
        yy = np.clip(((geom.ys + 0.5) * h / geom.height).astype(np.int64), 0, h - 1)
        xx = np.clip(((geom.xs + 0.5) * w / geom.width).astype(np.int64), 0, w - 1)
        c = tex[yy, xx]
    if keep_alpha:
        if c.shape[1] == 3:
            c = np.concatenate([c, np.full((len(c), 1), 255, c.dtype)], 1)
        return c
    if c.shape[1] == 4:
        a = c[:, 3:4].astype(np.float32) / 255.0
        c = (c[:, :3].astype(np.float32) * a + 200 * (1 - a)).astype(np.uint8)
    return c[:, :3]

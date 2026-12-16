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


def build_texel_geometry(uv: np.ndarray, pos: np.ndarray, nrm: np.ndarray,
                         width: int, height: int) -> TexelGeometry:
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
    return TexelGeometry(width, height, valid, ys, xs, P.astype(np.float32), N.astype(np.float32), uv)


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


def _remove_small_details(img: np.ndarray, bbox) -> np.ndarray:
    """Keeps large colour areas but removes small front-only features
    (emblems, buttons, ribbons) - used for the back of the garment."""
    h, w = img.shape[:2]
    f = min(1.0, 384.0 / max(h, w))
    small = cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    k = int((bbox[3] - bbox[1]) * f / 3) | 1
    k = int(np.clip(k, 3, 151))
    med = cv2.medianBlur(small, k)
    med = cv2.GaussianBlur(med, (0, 0), max(1.0, k / 6))
    return cv2.resize(med, (w, h), interpolation=cv2.INTER_LINEAR)


class ReferenceView:
    """One reference picture (front or back) of a single clothing item."""

    def __init__(self, rgb: np.ndarray, mask: np.ndarray):
        self.rgb = rgb
        self.mask = mask.astype(bool)
        self.bbox = robust_bbox(self.mask)
        self._cache: dict = {}
        self.main_color = (np.median(rgb[self.mask], axis=0) if self.mask.any() else np.array([200, 200, 200])).astype(np.float32)

    def prepared(self, flatten: float, palette: int, detail_blur: float):
        key = (round(flatten, 3), int(palette), round(detail_blur, 3))
        if key not in self._cache:
            if len(self._cache) > 6:
                self._cache.clear()
            img = flatten_shading(self.rgb, self.mask, flatten)
            img = simplify_palette(img, self.mask, palette)
            # sample from a slightly shrunken mask: detector outlines tend to
            # bleed a few pixels into the background / skin
            e = int(np.clip((self.bbox[3] - self.bbox[1]) * 0.012, 1, 12))
            core = cv2.erode(self.mask.astype(np.uint8), np.ones((2 * e + 1, 2 * e + 1), np.uint8)) > 0
            if core.sum() < 0.3 * self.mask.sum():
                core = self.mask
            filled = nearest_fill(img, core)
            k = max(1, int(max(img.shape[:2]) / 200)) | 1
            filled = np.where(self.mask[..., None], filled, cv2.GaussianBlur(filled, (k, k), 0))
            if detail_blur > 0:
                s = detail_blur * max(img.shape[:2]) / 40.0
                filled = cv2.GaussianBlur(filled, (0, 0), s)
            blurred = _remove_small_details(filled, self.bbox)
            mask_f = self.mask.astype(np.float32)
            self._cache[key] = (filled.astype(np.float32), blurred.astype(np.float32), mask_f)
        return self._cache[key]


# --------------------------------------------------------------------------
# settings & baking
# --------------------------------------------------------------------------
BACK_MODES = {
    "mirror": "Copy front exactly",
    "soft": "Front colours, softened (no front-only details)",
    "solid": "Solid main colour",
    "image": "Back reference image",
}


@dataclass
class BakeSettings:
    # placement
    scale: float = 1.0
    stretch_x: float = 1.0
    offset_x: float = 0.0
    offset_y: float = 0.0
    arm_angle: float = 60.0
    back_mode: str = "mirror"
    side_blend: float = 0.3
    clip_to_item: bool = False
    # reference clean-up
    flatten: float = 0.0
    palette: int = 0
    detail_blur: float = 0.0
    # colour
    hue: float = 0.0
    saturation: float = 1.0
    brightness: float = 1.0
    contrast: float = 1.0
    tint: tuple = (255, 255, 255)
    tint_amount: float = 0.0
    # shading
    vroid_shading: float = 0.6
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


def _sample(img: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Bilinear sample of `img` at float pixel positions (K,), returns (K,C)."""
    K = len(px)
    side = int(np.ceil(np.sqrt(max(K, 1))))
    mx = np.zeros(side * side, np.float32); my = np.zeros(side * side, np.float32)
    mx[:K] = px; my[:K] = py
    r = cv2.remap(img, mx.reshape(side, side), my.reshape(side, side), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return r.reshape(side * side, -1)[:K]


def garment_frame(geom: TexelGeometry, front_sign: float):
    sx = geom.P[:, 0] * front_sign
    sy = geom.P[:, 1]
    facing = geom.N[:, 2] * front_sign
    sel = facing > 0.2
    if sel.sum() < 20:
        sel = np.ones_like(facing, bool)
    x0, x1 = np.percentile(sx[sel], [2, 98])
    y0, y1 = np.percentile(sy[sel], [1, 99])
    return sx, sy, facing, (float(x0), float(y0), float(x1), float(y1))


def _project(ref: ReferenceView, sx, sy, frame, s: BakeSettings, mirror: bool):
    gx0, gy0, gx1, gy1 = frame
    bx0, by0, bx1, by1 = ref.bbox
    bw, bh = bx1 - bx0, by1 - by0
    k = bh / max(gy1 - gy0, 1e-6) * s.scale
    gcx, gcy = (gx0 + gx1) / 2, (gy0 + gy1) / 2
    dx = (sx - gcx) * (-1 if mirror else 1)
    ox = s.offset_x * bw * (-1 if mirror else 1)
    px = (bx0 + bx1) / 2 + dx * k * s.stretch_x + ox
    py = (by0 + by1) / 2 - (sy - gcy) * k + s.offset_y * bh
    return px.astype(np.float32), py.astype(np.float32)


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


def bake(geom: TexelGeometry, front_sign: float, front: ReferenceView,
         back: ReferenceView | None, s: BakeSettings,
         original: np.ndarray | None = None) -> np.ndarray:
    """Returns an RGBA uint8 texture of size (geom.height, geom.width)."""
    H, W = geom.height, geom.width
    sx, sy, facing, frame = garment_frame(geom, front_sign)

    f_img, f_blur, f_mask = front.prepared(s.flatten, s.palette, s.detail_blur)
    px, py = _project(front, sx, sy, frame, s, mirror=False)
    col_f = _sample(f_img, px, py)
    inside = _sample(f_mask, px, py)[:, 0] if s.clip_to_item else None

    if s.back_mode == "image" and back is not None:
        b_img, _, b_mask = back.prepared(s.flatten, s.palette, s.detail_blur)
        bpx, bpy = _project(back, sx, sy, frame, s, mirror=True)
        col_b = _sample(b_img, bpx, bpy)
        if s.clip_to_item:
            inside_b = _sample(b_mask, bpx, bpy)[:, 0]
    elif s.back_mode == "mirror":
        col_b = col_f
    elif s.back_mode == "solid":
        col_b = np.tile(front.main_color[None], (len(px), 1))
    else:
        col_b = _sample(f_blur, px, py)

    sb = max(s.side_blend, 1e-3)
    t = np.clip((facing + sb) / (2 * sb), 0, 1)
    wf = (t * t * (3 - 2 * t))[:, None]
    col = col_f * wf + col_b * (1 - wf)
    if s.clip_to_item:
        if s.back_mode == "image" and back is not None:
            inside = inside * wf[:, 0] + inside_b * (1 - wf[:, 0])
        alpha_t = np.clip((inside - 0.3) / 0.4, 0, 1)
    else:
        alpha_t = None

    col = _hsv_adjust(col, s)

    # ---- shading ---------------------------------------------------------
    shade = np.ones(len(col), np.float32)
    if s.vroid_shading > 0 and original is not None:
        o = original
        if o.shape[0] != H or o.shape[1] != W:
            o = cv2.resize(o, (W, H), interpolation=cv2.INTER_AREA)
        lum = o[geom.ys, geom.xs, :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
        ref_l = np.percentile(lum, 75) if len(lum) else 1.0
        f = np.clip(lum / max(ref_l, 1.0), 0.0, 1.3)
        shade *= 1 + (f - 1) * s.vroid_shading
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
    a = alpha_map[..., None] if s.background != "transparent" else 1.0
    out[..., :3] = rgb * a + base * (1 - a) if s.background != "transparent" else rgb
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# quick front/back preview of the textured model (point splatting)
# --------------------------------------------------------------------------
def render_view(parts, front_sign: float, size=(420, 640), back=False, bg=(235, 235, 240)):
    """parts: list of (geom, colors (K,3) uint8). Returns RGB image."""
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


def texel_colors(geom: TexelGeometry, tex: np.ndarray) -> np.ndarray:
    """Look up colours of `geom` texels in a texture of any resolution."""
    h, w = tex.shape[:2]
    if (h, w) == (geom.height, geom.width):
        c = tex[geom.ys, geom.xs]
    else:
        yy = np.clip(((geom.ys + 0.5) * h / geom.height).astype(np.int64), 0, h - 1)
        xx = np.clip(((geom.xs + 0.5) * w / geom.width).astype(np.int64), 0, w - 1)
        c = tex[yy, xx]
    if c.shape[1] == 4:
        a = c[:, 3:4].astype(np.float32) / 255.0
        c = (c[:, :3].astype(np.float32) * a + 200 * (1 - a)).astype(np.uint8)
    return c[:, :3]

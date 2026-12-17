import os
import urllib.request

import numpy as np
import pytest

from outfit_rewrapper.core.uvbake import (BakeSettings, ReferenceView, bake, build_texel_geometry,
                                          nearest_fill, render_view, texel_colors)
from outfit_rewrapper.core.vrm import classify_material, load_vrm, posed_geometry

SAMPLE_URL = ("https://raw.githubusercontent.com/pixiv/three-vrm/dev/packages/three-vrm/"
              "examples/models/VRM1_Constraint_Twist_Sample.vrm")


def quad(front=1.0):
    uv = np.array([[[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]], [[0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]], np.float32)
    pos = np.array([[[-1, 1, 0], [1, 1, 0], [-1, -1, 0]], [[1, 1, 0], [1, -1, 0], [-1, -1, 0]]], np.float32)
    nrm = np.zeros_like(pos)
    nrm[..., 2] = front
    return uv, pos, nrm


def test_classify_vroid_material_names():
    assert classify_material("N00_002_01_Tops_01_CLOTH (Instance)") == "tops"
    assert classify_material("Bottoms_01_CLOTH") == "bottoms"
    assert classify_material("N00_004_01_Onepiece_00_CLOTH (Instance)") == "onepiece"
    assert classify_material("Shoes_01_CLOTH") == "shoes"
    assert classify_material("N00_008_01_Accessory_Neck_01_CLOTH") == "accessory"
    assert classify_material("Body_00_SKIN") == "body"
    assert classify_material("Hair_00_HAIR") is None
    assert classify_material("Face_00_SKIN") is None


def test_texel_geometry_covers_uv_island_and_interpolates_position():
    uv, pos, nrm = quad()
    g = build_texel_geometry(uv, pos, nrm, 100, 100)
    assert g.valid[50, 50] and not g.valid[2, 2]
    assert 0.75 * 80 * 80 < g.valid.sum() < 1.1 * 82 * 82
    # texel at uv (0.5, 0.5) is the middle of the quad -> 3D (0, 0)
    k = np.where((g.ys == 49) & (g.xs == 49))[0][0]
    assert np.allclose(g.P[k, :2], [0, 0], atol=0.03)
    # v grows downward in glTF: top row of the island is the top of the quad (y=+1)
    top = g.P[g.ys == g.ys.min()]
    assert top[:, 1].mean() > 0.9


def test_projection_left_right_and_back_mirroring():
    uv, pos, nrm = quad()
    g = build_texel_geometry(uv, pos, nrm, 64, 64)
    ref = np.zeros((100, 100, 3), np.uint8)
    ref[:, :50] = (255, 0, 0)
    ref[:, 50:] = (0, 0, 255)
    mask = np.zeros((100, 100), bool)
    mask[10:90, 10:90] = True
    out = bake(g, 1.0, ReferenceView(ref, mask), None, BakeSettings(vroid_shading=0), None)
    assert out[32, 12, 0] > 200 and out[32, 52, 2] > 200   # +X (screen right) -> image right
    assert out[2, 2, 3] == 0 and out[32, 32, 3] == 255     # transparent outside islands
    # a back-facing panel viewed from the front sees the image mirrored when a back image is used
    uv, pos, nrm = quad(front=-1.0)
    gb = build_texel_geometry(uv, pos, nrm, 64, 64)
    back = ReferenceView(ref, mask)
    out_b = bake(gb, 1.0, ReferenceView(ref, mask), back, BakeSettings(vroid_shading=0, back_mode="image"), None)
    assert out_b[32, 12, 2] > 200 and out_b[32, 52, 0] > 200


def test_nearest_fill_extends_garment_colours():
    img = np.zeros((20, 20, 3), np.uint8)
    img[5:10, 5:10] = (10, 200, 30)
    m = np.zeros((20, 20), bool)
    m[5:10, 5:10] = True
    f = nearest_fill(img, m)
    assert (f == (10, 200, 30)).all()


def test_colour_adjustments_and_padding():
    uv, pos, nrm = quad()
    g = build_texel_geometry(uv, pos, nrm, 64, 64)
    ref = np.full((50, 50, 3), (200, 50, 50), np.uint8)
    mask = np.ones((50, 50), bool)
    out = bake(g, 1.0, ReferenceView(ref, mask), None, BakeSettings(vroid_shading=0, hue=120, padding=0), None)
    c = out[32, 32, :3].astype(int)
    assert c[1] > c[0] and c[1] > c[2]          # red shifted to green
    g = build_texel_geometry(uv, pos, nrm, 256, 256)       # island starts at row ~25
    nopad = bake(g, 1.0, ReferenceView(ref, mask), None, BakeSettings(vroid_shading=0, padding=0), None)
    padded = bake(g, 1.0, ReferenceView(ref, mask), None, BakeSettings(vroid_shading=0, padding=64), None)
    assert nopad[21, 128, 3] == 0 and padded[21, 128, 3] == 255


@pytest.fixture(scope="session")
def sample_vrm(tmp_path_factory):
    path = os.environ.get("VRM_SAMPLE")
    if path and os.path.exists(path):
        return path
    dst = tmp_path_factory.mktemp("vrm") / "sample.vrm"
    try:
        urllib.request.urlretrieve(SAMPLE_URL, dst)
    except Exception as ex:  # pragma: no cover
        pytest.skip(f"sample VRM unavailable: {ex}")
    return str(dst)


def test_real_vroid_model(sample_vrm):
    m = load_vrm(sample_vrm)
    assert m.vrm_version == "1.0" and m.front_sign == 1.0
    cats = {x.category for x in m.materials}
    assert {"tops", "bottoms", "shoes", "body"} <= cats
    tops = m.by_category("tops")[0]
    assert tops.texture is not None and tops.texture_size == (1024, 2048)
    # the UV islands we rasterise must coincide with the painted area of VRoid's own texture
    g = build_texel_geometry(tops.uv, tops.pos, tops.nrm, *tops.texture_size)
    tex = np.array(tops.texture)
    painted = tex[..., :3].astype(int).sum(-1) > 0
    assert painted[g.valid].mean() > 0.97
    # lowering arms moves sleeve geometry down and inwards
    p, _ = posed_geometry(m, tops, 60)
    assert p[..., 0].max() < tops.pos[..., 0].max() - 0.03
    img = render_view([(g, texel_colors(g, tex))], m.front_sign, (100, 160))
    assert img.shape == (160, 100, 3)


# ---------------------------------------------------------------- new pipeline
from outfit_rewrapper.core.templates import list_templates, load_pack  # noqa: E402
from outfit_rewrapper.core.uvbake import fold_shading, make_seamless  # noqa: E402
from outfit_rewrapper.core.vrm import arm_weights  # noqa: E402


def tall_quad(h=2.0):
    uv = np.array([[[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]], [[0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]], np.float32)
    pos = np.array([[[-0.5, h, 0], [0.5, h, 0], [-0.5, 0, 0]], [[0.5, h, 0], [0.5, 0, 0], [-0.5, 0, 0]]], np.float32)
    nrm = np.zeros_like(pos); nrm[..., 2] = 1
    return uv, pos, nrm


def test_cut_to_shape_makes_uncovered_part_transparent():
    # garment is 2 m tall, the reference item only covers the top 1 m (100 px/m)
    uv, pos, nrm = tall_quad()
    g = build_texel_geometry(uv, pos, nrm, 128, 128)
    ref = np.full((300, 200, 3), 230, np.uint8)
    mask = np.zeros((300, 200), bool)
    mask[20:120, 50:150] = True
    ref[mask] = (200, 30, 30)
    view = ReferenceView(ref, mask, None, px_per_m=100.0)
    out = bake(g, 1.0, view, None, BakeSettings(vroid_shading=0, padding=0, shape_margin=0), None)
    assert out[25, 64, 3] == 255 and out[25, 64, 0] > 150       # top of garment: painted red
    assert out[110, 64, 3] == 0                                   # bottom: cut away
    keep = bake(g, 1.0, view, None, BakeSettings(vroid_shading=0, padding=0, cut_to_shape=False), None)
    assert keep[110, 64, 3] == 255 and keep[110, 64, 0] > 150    # not cut: fabric fill continues


def test_body_fit_keeps_pattern_scale():
    uv, pos, nrm = tall_quad(1.0)
    g = build_texel_geometry(uv, pos, nrm, 200, 200)
    ref = np.zeros((400, 400, 3), np.uint8)
    ref[:, :, 0] = ((np.arange(400) // 10) % 2 * 255)[None, :]     # 10 px stripes
    mask = np.zeros((400, 400), bool); mask[100:300, 100:300] = True
    view = ReferenceView(ref, mask, None, px_per_m=200.0)            # 0.05 m stripes
    out = bake(g, 1.0, view, None, BakeSettings(vroid_shading=0, padding=0, cut_to_shape=False), None)
    row = out[100, 20:180, 0] > 128
    changes = np.count_nonzero(row[1:] != row[:-1])
    # 1 m wide garment over 160 texels -> 0.05 m stripes = 8 texels -> ~19 changes
    assert 14 <= changes <= 24


def test_fold_shading_does_not_darken_dark_garments():
    uv, pos, nrm = quad()
    g = build_texel_geometry(uv, pos, nrm, 128, 128)
    dark = np.full((128, 128, 4), 25, np.uint8); dark[..., 3] = 255
    f = fold_shading(dark, g)
    assert abs(float(np.median(f)) - 1.0) < 0.05


def test_seamless_tile_wraps():
    rng = np.random.default_rng(0)
    p = cv2_blur(rng.random((60, 80, 3)).astype(np.float32) * 255)
    t = make_seamless(p)
    edge = np.abs(t[0] - t[-1]).mean() + np.abs(t[:, 0] - t[:, -1]).mean()
    inner = np.abs(t[30] - t[29]).mean() + np.abs(t[:, 40] - t[:, 39]).mean()
    assert edge < 3 * inner + 1


def cv2_blur(a):
    import cv2
    return cv2.GaussianBlur(a, (0, 0), 3)


def test_builtin_template_library():
    entries = list_templates()
    cats = {e.category for e in entries}
    assert {"tops", "bottoms", "onepiece", "shoes", "accessory"} <= cats
    assert len(entries) >= 15
    checked = []
    for path in sorted({e.pack_path for e in entries}):
        m = load_pack(path)
        assert m.height > 1.0
        for e in [e for e in entries if e.pack_path == path]:
            mat = next(x for x in m.materials if x.index == e.material_index)
            # everything VRoid painted (opaque) in its own texture must lie on the
            # UV islands we rasterise (VRoid hides unused parts with alpha, so the
            # converse does not hold)
            g = build_texel_geometry(mat.uv, mat.pos, mat.nrm, *mat.texture.size)
            tex = np.array(mat.texture)
            opaque = tex[..., 3] > 200
            if opaque.mean() > 0.97:          # texture without transparency: nothing to compare
                continue
            import cv2
            k = max(5, mat.texture.size[0] // 32 | 1)          # VRoid pads its textures past the islands
            islands = cv2.dilate(g.valid.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
            checked.append(mat.name)
            assert islands[opaque].mean() > 0.97, (path, mat.name, islands[opaque].mean())
    assert len(checked) >= 8, checked


def test_sleeves_follow_arm_bones():
    entries = [e for e in list_templates() if e.category == "tops"]
    m = load_pack(entries[0].pack_path)
    tops = next(x for x in m.materials if x.index == entries[0].material_index)
    aw = arm_weights(m, tops)
    x = np.abs(tops.pos[..., 0])
    assert aw[x > np.percentile(x, 97)].mean() > 0.7      # sleeve ends
    assert aw[x < 0.05].mean() < 0.2                      # centre of the torso

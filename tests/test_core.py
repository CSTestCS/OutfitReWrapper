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

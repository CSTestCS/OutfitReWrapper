"""Built-in library of real VRoid garments.

Each pack holds the mesh data (UVs, rest-pose positions, normals, skin
weights, skeleton) of one VRoid-exported sample model, plus small copies of
its textures. A pack loads as a regular `VrmModel`, so the rest of the app
treats a built-in garment exactly like one read from the user's own .vrm.

Packs are produced by tools/build_templates.py from VRoid sample models that
pixiv / the VRoid Project allow to be reused (see TEMPLATE_SOURCES.md).
"""
from __future__ import annotations

import glob
import io
import json
import os
import sys
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .vrm import TYPE_NAMES, MaterialMesh, VrmModel

PACK_VERSION = 1


def templates_dir() -> str:
    if getattr(sys, "_MEIPASS", None):
        return os.path.join(sys._MEIPASS, "outfit_rewrapper", "templates")
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "templates")


def _png_bytes(img: Image.Image, max_side: int) -> bytes:
    img = img.copy()
    img.thumbnail((max_side, max_side), Image.LANCZOS)
    b = io.BytesIO()
    img.save(b, "PNG", optimize=True)
    return b.getvalue()


def save_pack(model: VrmModel, path: str, meta: dict, tex_side: int = 512,
              garment_tex_side: int = 1024) -> None:
    arrays: dict[str, np.ndarray] = {}
    mats = []
    for i, m in enumerate(model.materials):
        p = f"m{i}_"
        arrays[p + "uv"] = m.uv.astype(np.float32)
        arrays[p + "pos"] = m.pos.astype(np.float16)
        arrays[p + "nrm"] = m.nrm.astype(np.float16)
        if m.joints is not None:
            arrays[p + "joints"] = m.joints.astype(np.int16)
            arrays[p + "weights"] = m.weights.astype(np.float16)
        if m.texture is not None:
            side = garment_tex_side if m.category else tex_side
            arrays[p + "tex"] = np.frombuffer(_png_bytes(m.texture, side), np.uint8)
        mats.append(dict(index=m.index, name=m.name, category=m.category,
                         texture_size=list(m.texture_size), skin=getattr(m, "skin_index", None)))
    arrays["node_world"] = model.node_world.astype(np.float32)
    children_flat, offsets = [], [0]
    for ch in model.node_children:
        children_flat += ch
        offsets.append(len(children_flat))
    arrays["children"] = np.array(children_flat, np.int32)
    arrays["children_off"] = np.array(offsets, np.int32)
    for si, joints in model.skin_joints.items():
        arrays[f"skin{si}_joints"] = np.array(joints, np.int32)
        arrays[f"skin{si}_ibm"] = model.skin_ibm[si].astype(np.float32)
    info = dict(meta, pack_version=PACK_VERSION, vrm_version=model.vrm_version,
                front_sign=model.front_sign, materials=mats, human_bones=model.human_bones,
                skins=sorted(model.skin_joints))
    arrays["meta"] = np.frombuffer(json.dumps(info).encode("utf-8"), np.uint8)
    np.savez_compressed(path, **arrays)


def load_pack(path: str) -> VrmModel:
    z = np.load(path, allow_pickle=False)
    info = json.loads(bytes(z["meta"]).decode("utf-8"))
    off = z["children_off"]
    ch = z["children"]
    model = VrmModel(path=path, vrm_version=info["vrm_version"], front_sign=float(info["front_sign"]),
                     node_world=z["node_world"].astype(np.float64),
                     node_children=[list(map(int, ch[off[i]:off[i + 1]])) for i in range(len(off) - 1)],
                     human_bones={k: int(v) for k, v in info["human_bones"].items()})
    for si in info["skins"]:
        model.skin_joints[si] = list(map(int, z[f"skin{si}_joints"]))
        model.skin_ibm[si] = z[f"skin{si}_ibm"].astype(np.float64)
    for i, md in enumerate(info["materials"]):
        p = f"m{i}_"
        tex = None
        if p + "tex" in z:
            tex = Image.open(io.BytesIO(z[p + "tex"].tobytes()))
            tex.load()
            tex = tex.convert("RGBA")
        mm = MaterialMesh(
            index=md["index"], name=md["name"], category=md["category"],
            uv=z[p + "uv"], pos=z[p + "pos"].astype(np.float32), nrm=z[p + "nrm"].astype(np.float32),
            joints=z[p + "joints"].astype(np.int64) if p + "joints" in z else None,
            weights=z[p + "weights"].astype(np.float32) if p + "weights" in z else None,
            texture=tex, texture_size=tuple(md["texture_size"]))
        mm.skin_index = md["skin"]
        model.materials.append(mm)
    model.pack_info = info
    return model


@dataclass
class TemplateEntry:
    pack_path: str
    material_index: int
    category: str
    label: str
    source: str
    vroid_version: str
    texture_size: tuple


def list_templates() -> list[TemplateEntry]:
    """All garments in the bundled packs (reads only the metadata)."""
    out = []
    for path in sorted(glob.glob(os.path.join(templates_dir(), "*.npz"))):
        try:
            with np.load(path, allow_pickle=False) as z:
                info = json.loads(bytes(z["meta"]).decode("utf-8"))
        except Exception:
            continue
        labels = info.get("labels", {})
        for md in info["materials"]:
            cat = md["category"]
            if not cat or str(md["index"]) not in labels:
                continue
            out.append(TemplateEntry(path, md["index"], cat, labels[str(md["index"])],
                                     info.get("source_name", os.path.basename(path)),
                                     info.get("vroid_version", "?"), tuple(md["texture_size"])))
    era = {"1": 0}
    out.sort(key=lambda e: ([k for k, _, _ in _ORDER].index(e.category) if e.category in _KEYS else 99,
                            era.get(e.vroid_version[:1], 1), e.label))
    return out


from .vrm import CLOTHING_TYPES as _ORDER  # noqa: E402
_KEYS = {k for k, _, _ in _ORDER}


def entry_title(e: TemplateEntry) -> str:
    return f"{e.label}  —  {e.source}, VRoid {e.vroid_version}  ({e.texture_size[0]}×{e.texture_size[1]})"


__all__ = ["save_pack", "load_pack", "list_templates", "entry_title", "TemplateEntry", "TYPE_NAMES"]

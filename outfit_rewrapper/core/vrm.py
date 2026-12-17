"""Reads VRoid-exported VRM files (VRM 0.x and 1.0, both are glTF binary).

The UV layout of every VRoid clothing item is taken directly from the model
file the user exported from VRoid Studio, so the generated textures line up
exactly with the UV islands VRoid itself uses for that item.
"""
from __future__ import annotations

import io
import json
import re
import struct
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

# --------------------------------------------------------------------------
# VRoid clothing categories
# --------------------------------------------------------------------------
# (key, display name, regex matched against the material name)
CLOTHING_TYPES: list[tuple[str, str, str]] = [
    ("tops", "Tops", r"tops"),
    ("bottoms", "Bottoms", r"bottoms"),
    ("onepiece", "One-piece", r"one[\s_-]?pi?e?ce"),
    ("shoes", "Shoes", r"shoes"),
    ("socks", "Socks / Legwear", r"socks|legwear|tights|stocking"),
    ("gloves", "Gloves", r"glove"),
    ("hat", "Hat / Headwear", r"hat|headwear|cap"),
    ("accessory", "Accessories (neck / arm / leg)", r"acce"),
    ("inner", "Inner wear", r"inner|underwear"),
    ("body", "Body skin (painted-on: tights, socks, underwear)", r"body.*skin"),
    ("other", "Other clothing", r"_cloth"),
]
TYPE_NAMES = {k: n for k, n, _ in CLOTHING_TYPES}


def classify_material(name: str) -> str | None:
    low = name.lower()
    for key, _, rx in CLOTHING_TYPES:
        if re.search(rx, low):
            return key
    return None


_COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16,
         5125: np.uint32, 5126: np.float32}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


@dataclass
class MaterialMesh:
    """All triangles of the model that use one material."""
    index: int
    name: str
    category: str | None
    uv: np.ndarray          # (T,3,2) float32, glTF UV space (v grows downward)
    pos: np.ndarray         # (T,3,3) float32, rest pose, world space
    nrm: np.ndarray         # (T,3,3) float32
    joints: np.ndarray | None = None   # (T,3,4) int
    weights: np.ndarray | None = None  # (T,3,4) float32
    texture: Image.Image | None = None
    texture_size: tuple[int, int] = (2048, 2048)

    @property
    def display_name(self) -> str:
        cat = TYPE_NAMES.get(self.category or "", "Not clothing")
        return f"{self.name}  [{cat}]"


@dataclass
class VrmModel:
    path: str
    vrm_version: str               # "0.x" or "1.0"
    front_sign: float              # +1 if the model faces +Z, -1 if -Z
    materials: list[MaterialMesh] = field(default_factory=list)
    # skinning data
    node_world: np.ndarray | None = None      # (N,4,4)
    node_children: list[list[int]] = field(default_factory=list)
    skin_joints: dict[int, list[int]] = field(default_factory=dict)
    skin_ibm: dict[int, np.ndarray] = field(default_factory=dict)
    human_bones: dict[str, int] = field(default_factory=dict)

    @property
    def height(self) -> float:
        """Standing height of the model (feet to top of head/hair) in metres."""
        ys = np.concatenate([m.pos[..., 1].ravel() for m in self.materials]) if self.materials else np.zeros(2)
        return float(np.percentile(ys, 99.9) - ys.min())

    def clothing(self) -> list[MaterialMesh]:
        return [m for m in self.materials if m.category is not None]

    def by_category(self, cat: str) -> list[MaterialMesh]:
        return [m for m in self.materials if m.category == cat]


def _quat_to_mat(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _node_local(n) -> np.ndarray:
    if "matrix" in n:
        return np.array(n["matrix"], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4)
    s = np.array(n.get("scale", [1, 1, 1]), dtype=np.float64)
    m[:3, :3] = _quat_to_mat(n.get("rotation", [0, 0, 0, 1])) * s[None, :]
    m[:3, 3] = n.get("translation", [0, 0, 0])
    return m


class _Gltf:
    def __init__(self, data: bytes):
        if data[:4] != b"glTF":
            raise ValueError("Not a VRM/GLB file (missing glTF header).")
        off = 12
        self.json = None
        self.bin = b""
        while off < len(data):
            length, ctype = struct.unpack_from("<II", data, off)
            chunk = data[off + 8: off + 8 + length]
            if ctype == 0x4E4F534A:
                self.json = json.loads(chunk.decode("utf-8"))
            elif ctype == 0x004E4942:
                self.bin = chunk
            off += 8 + length
        if self.json is None:
            raise ValueError("VRM file has no JSON chunk.")

    def view_bytes(self, idx: int) -> bytes:
        bv = self.json["bufferViews"][idx]
        o = bv.get("byteOffset", 0)
        return self.bin[o: o + bv["byteLength"]]

    def accessor(self, idx: int) -> np.ndarray:
        acc = self.json["accessors"][idx]
        dtype = np.dtype(_COMP[acc["componentType"]])
        nc = _NCOMP[acc["type"]]
        count = acc["count"]
        if "bufferView" in acc:
            bv = self.json["bufferViews"][acc["bufferView"]]
            base = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
            stride = bv.get("byteStride", 0) or dtype.itemsize * nc
            if stride == dtype.itemsize * nc:
                arr = np.frombuffer(self.bin, dtype=dtype, count=count * nc, offset=base).reshape(count, nc)
            else:
                need = stride * (count - 1) + dtype.itemsize * nc
                raw = np.frombuffer(self.bin, dtype=np.uint8, count=need, offset=base)
                rows = np.lib.stride_tricks.as_strided(raw, shape=(count, dtype.itemsize * nc), strides=(stride, 1))
                arr = np.ascontiguousarray(rows).view(dtype).reshape(count, nc)
        else:
            arr = np.zeros((count, nc), dtype=dtype)
        if acc.get("normalized") and dtype != np.float32:
            arr = arr.astype(np.float32) / float(np.iinfo(dtype).max)
        sparse = acc.get("sparse")
        if sparse:
            arr = np.array(arr, copy=True)
            si = sparse["indices"]
            sv = sparse["values"]
            idt = np.dtype(_COMP[si["componentType"]])
            ib = self.json["bufferViews"][si["bufferView"]]
            ids = np.frombuffer(self.bin, idt, sparse["count"], ib.get("byteOffset", 0) + si.get("byteOffset", 0))
            vb = self.json["bufferViews"][sv["bufferView"]]
            vals = np.frombuffer(self.bin, dtype, sparse["count"] * nc, vb.get("byteOffset", 0) + sv.get("byteOffset", 0))
            arr[ids] = vals.reshape(-1, nc)
        return arr

    def image(self, idx: int) -> Image.Image:
        im = self.json["images"][idx]
        if "bufferView" not in im:
            raise ValueError("External image URIs are not supported.")
        img = Image.open(io.BytesIO(self.view_bytes(im["bufferView"])))
        img.load()
        return img


def load_vrm(path: str) -> VrmModel:
    with open(path, "rb") as f:
        g = _Gltf(f.read())
    j = g.json
    ext = j.get("extensions", {})
    if "VRMC_vrm" in ext:
        version, front = "1.0", 1.0
        hb = ext["VRMC_vrm"].get("humanoid", {}).get("humanBones", {})
        human = {k: v["node"] for k, v in hb.items() if "node" in v}
    elif "VRM" in ext:
        version, front = "0.x", -1.0
        hb = ext["VRM"].get("humanoid", {}).get("humanBones", [])
        human = {b["bone"]: b["node"] for b in hb if "node" in b}
    else:
        version, front, human = "glTF", 1.0, {}

    nodes = j.get("nodes", [])
    children = [list(n.get("children", [])) for n in nodes]
    parent = [-1] * len(nodes)
    for i, ch in enumerate(children):
        for c in ch:
            parent[c] = i
    world = np.zeros((len(nodes), 4, 4))
    done = [False] * len(nodes)

    def compute(i):
        if done[i]:
            return world[i]
        loc = _node_local(nodes[i])
        world[i] = loc if parent[i] < 0 else compute(parent[i]) @ loc
        done[i] = True
        return world[i]

    for i in range(len(nodes)):
        compute(i)

    model = VrmModel(path=path, vrm_version=version, front_sign=front,
                     node_world=world, node_children=children, human_bones=human)
    for si, sk in enumerate(j.get("skins", [])):
        model.skin_joints[si] = sk["joints"]
        if "inverseBindMatrices" in sk:
            ibm = g.accessor(sk["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        else:
            ibm = np.tile(np.eye(4), (len(sk["joints"]), 1, 1))
        model.skin_ibm[si] = ibm.astype(np.float64)

    mats = j.get("materials", [])
    textures = j.get("textures", [])
    per_mat: dict[int, dict[str, list]] = {}
    for ni, node in enumerate(nodes):
        if "mesh" not in node:
            continue
        mesh = j["meshes"][node["mesh"]]
        skin = node.get("skin")
        for prim in mesh["primitives"]:
            if prim.get("mode", 4) != 4 or "TEXCOORD_0" not in prim["attributes"]:
                continue
            a = prim["attributes"]
            pos = g.accessor(a["POSITION"]).astype(np.float64)
            uv = g.accessor(a["TEXCOORD_0"]).astype(np.float32)
            nrm = g.accessor(a["NORMAL"]).astype(np.float64) if "NORMAL" in a else None
            idx = (g.accessor(prim["indices"]).reshape(-1).astype(np.int64)
                   if "indices" in prim else np.arange(len(pos)))
            idx = idx[: len(idx) // 3 * 3].reshape(-1, 3)
            if skin is None:
                M = world[ni]
                pos = pos @ M[:3, :3].T + M[:3, 3]
                if nrm is not None:
                    nrm = nrm @ np.linalg.inv(M[:3, :3])
            # skinned meshes: glTF says to ignore the node transform; bind pose == rest pose
            if nrm is None:
                nrm = _vertex_normals(pos, idx)
            nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
            d = per_mat.setdefault(prim.get("material", -1), {"uv": [], "pos": [], "nrm": [], "j": [], "w": [], "skin": skin})
            d["uv"].append(uv[idx])
            d["pos"].append(pos[idx].astype(np.float32))
            d["nrm"].append(nrm[idx].astype(np.float32))
            if skin is not None and "JOINTS_0" in a and "WEIGHTS_0" in a:
                jt = g.accessor(a["JOINTS_0"]).astype(np.int64)
                jt = np.asarray(model.skin_joints[skin], dtype=np.int64)[np.clip(jt, 0, len(model.skin_joints[skin]) - 1)]
                w = g.accessor(a["WEIGHTS_0"]).astype(np.float32)
                d["j"].append(jt[idx])
                d["w"].append(w[idx])
            else:
                d["j"].append(None)
                d["w"].append(None)

    for mi, d in per_mat.items():
        name = mats[mi].get("name", f"material_{mi}") if 0 <= mi < len(mats) else "default"
        cat = classify_material(name)
        tex_img = None
        try:
            bct = mats[mi].get("pbrMetallicRoughness", {}).get("baseColorTexture")
            if bct is None:  # VRM 0.x MToon stores it in materialProperties
                vm = ext.get("VRM", {}).get("materialProperties", [])
                for p in vm:
                    if p.get("name") == name and "_MainTex" in p.get("textureProperties", {}):
                        bct = {"index": p["textureProperties"]["_MainTex"]}
            if bct is not None:
                src = textures[bct["index"]]["source"]
                tex_img = g.image(src).convert("RGBA")
        except Exception:
            tex_img = None
        has_skin = all(x is not None for x in d["j"])
        mm = MaterialMesh(
            index=mi, name=name, category=cat,
            uv=np.concatenate(d["uv"]), pos=np.concatenate(d["pos"]), nrm=np.concatenate(d["nrm"]),
            joints=np.concatenate(d["j"]) if has_skin else None,
            weights=np.concatenate(d["w"]) if has_skin else None,
            texture=tex_img,
            texture_size=tex_img.size if tex_img is not None else (2048, 2048),
        )
        mm.skin_index = d["skin"]
        model.materials.append(mm)
    model.materials.sort(key=lambda m: m.index)
    return model


def _vertex_normals(pos, idx):
    n = np.zeros_like(pos)
    fn = np.cross(pos[idx[:, 1]] - pos[idx[:, 0]], pos[idx[:, 2]] - pos[idx[:, 0]])
    for k in range(3):
        np.add.at(n, idx[:, k], fn)
    return n


# --------------------------------------------------------------------------
# Posing: rotate the T-posed arms down so they match a reference drawing
# --------------------------------------------------------------------------
def _subtree(model, root):
    out, stack = [], [root]
    while stack:
        n = stack.pop()
        out.append(n)
        stack.extend(model.node_children[n])
    return out


def _arm_nodes(model, side):
    """The upper-arm subtree plus VRoid's sleeve helper bones (J_Aim_*/J_Sec_*
    under the shoulder) that sit at or beyond the shoulder joint."""
    ua = model.human_bones.get(f"{side}UpperArm")
    if ua is None:
        return set()
    pivot = model.node_world[ua][:3, 3]
    la = model.human_bones.get(f"{side}LowerArm") or model.human_bones.get(f"{side}Hand")
    dx = (model.node_world[la][0, 3] - pivot[0]) if la is not None else (np.sign(pivot[0]) or 1.0)
    targets = set(_subtree(model, ua))
    sh = model.human_bones.get(f"{side}Shoulder")
    if sh is not None:
        for n in _subtree(model, sh):
            if n != sh and (model.node_world[n][0, 3] - pivot[0]) * np.sign(dx) > -0.02:
                targets.add(n)
    return targets


def arm_weights(model: "VrmModel", mat: "MaterialMesh") -> np.ndarray:
    """(T,3) how strongly each vertex follows the arms (1 = sleeve, 0 = body)."""
    if mat.joints is None or model.node_world is None:
        return np.zeros(mat.uv.shape[:2], np.float32)
    arm = np.zeros(len(model.node_world), np.float32)
    for side in ("left", "right"):
        for n in _arm_nodes(model, side):
            arm[n] = 1.0
    W = mat.weights.astype(np.float32)
    W = W / np.maximum(W.sum(-1, keepdims=True), 1e-9)
    return (arm[mat.joints] * W).sum(-1).astype(np.float32)


def _rot_about(pivot, axis, angle):
    axis = axis / np.linalg.norm(axis)
    c, s = np.cos(angle), np.sin(angle)
    x, y, z = axis
    R = np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                  [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                  [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = pivot - R @ pivot
    return M


def posed_geometry(model: VrmModel, mat: MaterialMesh, arm_down_deg: float):
    """Returns (pos, nrm) of the material's triangles with arms lowered."""
    if abs(arm_down_deg) < 1e-3 or mat.joints is None or model.node_world is None:
        return mat.pos, mat.nrm
    world = model.node_world.copy()
    for side in ("left", "right"):
        ua = model.human_bones.get(f"{side}UpperArm")
        la = model.human_bones.get(f"{side}LowerArm") or model.human_bones.get(f"{side}Hand")
        if ua is None:
            continue
        pivot = world[ua][:3, 3]
        tip = world[la][:3, 3] if la is not None else pivot + np.array([np.sign(pivot[0]) or 1.0, 0, 0])
        dx = tip[0] - pivot[0]
        # rotating about Z by -theta moves +X downward, by +theta moves -X downward
        ang = np.radians(arm_down_deg) * (-1.0 if dx > 0 else 1.0)
        R = _rot_about(pivot, np.array([0.0, 0.0, 1.0]), ang)
        targets = _arm_nodes(model, side)
        for n in targets:
            world[n] = R @ world[n]
    skin = getattr(mat, "skin_index", None)
    if skin is None:
        return mat.pos, mat.nrm
    joints = model.skin_joints[skin]
    ibm = model.skin_ibm[skin]
    # skin matrix per node (only joints of this skin)
    skm = np.tile(np.eye(4), (len(world), 1, 1))
    for k, nidx in enumerate(joints):
        skm[nidx] = world[nidx] @ ibm[k]
    T = mat.pos.shape[0]
    J = mat.joints.reshape(-1, 4)
    W = mat.weights.reshape(-1, 4).astype(np.float64)
    W = W / np.maximum(W.sum(1, keepdims=True), 1e-9)
    M = np.einsum("vk,vkij->vij", W, skm[J])
    p = mat.pos.reshape(-1, 3).astype(np.float64)
    n = mat.nrm.reshape(-1, 3).astype(np.float64)
    pp = np.einsum("vij,vj->vi", M[:, :3, :3], p) + M[:, :3, 3]
    nn = np.einsum("vij,vj->vi", M[:, :3, :3], n)
    nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
    return pp.reshape(T, 3, 3).astype(np.float32), nn.reshape(T, 3, 3).astype(np.float32)

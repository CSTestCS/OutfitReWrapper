"""Builds the built-in VRoid garment library (outfit_rewrapper/templates/*.npz).

    python tools/build_templates.py [--cache DIR]

Downloads the VRoid sample models listed in SOURCES, extracts every garment
(UV layout, rest-pose mesh, skinning) and writes one compact pack per model.
Garments whose UV layout duplicates one from an earlier source are kept in the
pack (for the on-model preview) but not listed as separate templates.
"""
import argparse
import hashlib
import json
import os
import struct
import sys
import urllib.request

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from outfit_rewrapper.core.templates import save_pack, templates_dir  # noqa: E402
from outfit_rewrapper.core.vrm import load_vrm, TYPE_NAMES  # noqa: E402

MADJIN = "https://raw.githubusercontent.com/madjin/vrm-samples/master/vroid/"
COOKIE = "https://raw.githubusercontent.com/Cookieboty/companion-desk-models/main/models/"
SOURCES = [
    # id, display name, url, licence note
    ("avatar_sample_b_v122", "AvatarSample_B (pixiv)",
     "https://raw.githubusercontent.com/pixiv/ChatVRM/main/public/AvatarSample_B.vrm",
     "VRoid sample model AvatarSample_B – pixiv; free to use, no credit required"),
    ("vrm1_twist_sample", "VRM 1.0 sample (pixiv three-vrm)",
     "https://raw.githubusercontent.com/pixiv/three-vrm/dev/packages/three-vrm/examples/models/VRM1_Constraint_Twist_Sample.vrm",
     "VRM 1.0 sample model from pixiv/three-vrm (made with VRoid Studio)"),
    ("avatar_sample_a", "AvatarSample_A (pixiv)", MADJIN + "stable/AvatarSample_A.vrm",
     "VRoid sample model AvatarSample_A – pixiv; free to use, no credit required"),
    ("avatar_sample_c", "AvatarSample_C (pixiv)", MADJIN + "stable/AvatarSample_C.vrm",
     "VRoid sample model AvatarSample_C – pixiv; free to use, no credit required"),
    ("sendagaya_shino", "Sendagaya Shino (VRoid CC0)", MADJIN + "beta/Sendagaya_Shino.vrm", "CC0 (VRoid Project)"),
    ("sakurada_fumiriya", "Sakurada Fumiriya (VRoid CC0)", MADJIN + "beta/Sakurada_Fumiriya.vrm", "CC0 (VRoid Project)"),
    ("vita", "Vita (VRoid CC0)", MADJIN + "beta/Vita.vrm", "CC0 (VRoid Project)"),
    ("victoria_rubin", "Victoria Rubin (VRoid CC0)", MADJIN + "beta/Victoria_Rubin.vrm", "CC0 (VRoid Project)"),
    ("vivi", "Vivi (VRoid CC0)", MADJIN + "beta/Vivi.vrm", "CC0 (VRoid Project)"),
    ("darkness_shibu", "Darkness Shibu (VRoid CC0)", MADJIN + "beta/Darkness_Shibu.vrm", "CC0 (VRoid Project)"),
    ("sendagaya_shibu", "Sendagaya Shibu (VRoid CC0)", COOKIE + "default-character/model.vrm",
     "CC0 (VRoid Project), AvatarSample_D"),
    ("vita_onepiece", "Vita, one-piece version (VRoid Project)", COOKIE + "vita/model.vrm",
     "VRoid Project; redistribution & modification allowed, no credit required"),
    ("victoria_rubin_onepiece", "Victoria Rubin, one-piece version (VRoid Project)", COOKIE + "victoria-rubin/model.vrm",
     "VRoid Project; redistribution & modification allowed, no credit required"),
    ("vivi_onepiece", "Vivi, one-piece version (VRoid Project)", COOKIE + "vivi/model.vrm",
     "VRoid Project; redistribution & modification allowed, no credit required"),
]


def vroid_version(path):
    with open(path, "rb") as f:
        d = f.read()
    j = json.loads(d[20:20 + struct.unpack("<I", d[12:16])[0]])
    gen = j.get("asset", {}).get("generator", "") or ""
    exp = j.get("extensions", {}).get("VRM", {}).get("exporterVersion", "") or ""
    for s in (gen, exp):
        if "VRoid" in s:
            return s.split("-")[-1]
    if "VRMC_vrm" in j.get("extensions", {}):
        return "1.x"
    return "0.x (beta)"


def uv_signature(m):
    img = np.zeros((96, 96), np.uint8)
    pts = np.round(m.uv * 96 * 16).astype(np.int32)
    for t in pts:
        cv2.fillPoly(img, [t], 255, cv2.LINE_8, 4)
    return hashlib.sha1(img.tobytes()).hexdigest()


def describe(model, m):
    """Short human description of a garment from its 3D shape."""
    p = m.pos.reshape(-1, 3)
    H = model.height
    y0, y1 = p[:, 1].min() / H, p[:, 1].max() / H
    xw = np.percentile(np.abs(p[:, 0]), 99.5)
    cat = m.category
    def length(lo):
        return "long" if lo < 0.3 else "knee-length" if lo < 0.42 else "mid-length" if lo < 0.52 else "short"
    if cat in ("tops", "onepiece"):
        # sleeve reach (T-pose): shoulder ~0.11H, elbow ~0.27H, wrist ~0.4H
        r = xw / H
        sleeve = "long sleeves" if r > 0.33 else "elbow sleeves" if r > 0.2 else "short sleeves" if r > 0.12 else "sleeveless"
        if cat == "onepiece":
            return f"One-piece, {length(y0)}, {sleeve}"
        hem = "long coat" if y0 < 0.35 else "hip length" if y0 < 0.5 else "waist length" if y0 < 0.6 else "cropped"
        return f"Top, {sleeve}, {hem}"
    if cat == "bottoms":
        # pants have a gap between the legs just above the hem
        band = p[(p[:, 1] / H > y0 + 0.004) & (p[:, 1] / H < y0 + 0.025)]
        pants = len(band) > 0 and (np.abs(band[:, 0]) < 0.015 * H).mean() < 0.01
        if pants:
            if y0 < 0.12:
                return "Bottoms, long pants"
            return "Bottoms, capri pants" if y0 < 0.3 else "Bottoms, shorts"
        if y0 > 0.4:
            return "Bottoms, short (mini skirt / shorts)"
        return f"Bottoms, {length(y0)} skirt"
    if cat == "shoes":
        return "Shoes, boots" if y1 > 0.12 else "Shoes, high-tops" if y1 > 0.07 else "Shoes, low"
    if cat == "accessory":
        where = "neck" if y0 > 0.7 else "arm" if xw / H > 0.2 else "leg" if y1 < 0.5 else "waist"
        return f"Accessory, {where}"
    return TYPE_NAMES.get(cat, cat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(os.path.expanduser("~"), ".cache", "outfit_rewrapper_sources"))
    args = ap.parse_args()
    os.makedirs(args.cache, exist_ok=True)
    out_dir = templates_dir()
    os.makedirs(out_dir, exist_ok=True)
    seen = {}
    report = []
    for sid, name, url, lic in SOURCES:
        path = os.path.join(args.cache, sid + ".vrm")
        if not os.path.exists(path):
            print("downloading", url)
            urllib.request.urlretrieve(url, path + ".part")
            os.replace(path + ".part", path)
        model = load_vrm(path)
        ver = vroid_version(path)
        labels = {}
        for m in model.materials:
            if m.category in (None, "body", "other"):
                continue
            sig = (m.category, uv_signature(m))
            if sig in seen:
                report.append(f"  = {m.name} ({sid}) duplicates {seen[sig]}")
                continue
            seen[sig] = f"{sid}:{m.name}"
            labels[str(m.index)] = describe(model, m)
            report.append(f"  + {labels[str(m.index)]:40s} {m.name} ({sid}, VRoid {ver})")
        if not labels:
            continue
        meta = dict(source_id=sid, source_name=name, source_url=url, licence=lic,
                    vroid_version=ver, labels=labels)
        save_pack(model, os.path.join(out_dir, sid + ".npz"), meta)
    print("\n".join(report))
    total = sum(os.path.getsize(os.path.join(out_dir, f)) for f in os.listdir(out_dir))
    print(f"library size: {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

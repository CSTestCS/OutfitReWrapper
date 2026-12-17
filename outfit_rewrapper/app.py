import os
import sys
import traceback


def _excepthook(exc_type, exc, tb):
    text = "".join(traceback.format_exception(exc_type, exc, tb))
    try:
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        d = os.path.join(base, "OutfitReWrapper")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "error.log"), "a", encoding="utf-8") as f:
            f.write(text + "\n")
    except Exception:
        pass
    try:
        from PySide6.QtWidgets import QMessageBox
        QMessageBox.critical(None, "Outfit ReWrapper – error", text[-2000:])
    except Exception:
        print(text, file=sys.stderr)


def selftest() -> int:
    """Headless check used by the Windows build pipeline."""
    import numpy as np
    from outfit_rewrapper.core import segment
    from outfit_rewrapper.core.uvbake import BakeSettings, ReferenceView, bake, build_texel_geometry
    path = segment.find_model()
    print("model:", path)
    if path:
        s = segment.ClothesSegmenter(path)
        img = np.full((256, 192, 3), 230, np.uint8)
        img[60:160, 50:140] = (200, 30, 30)
        items, _ = segment.detect_items(img, s)
        print("detector ok,", len(items), "items")
    uv = np.array([[[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]], [[0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]], np.float32)
    pos = np.array([[[-1, 1, 0], [1, 1, 0], [-1, -1, 0]], [[1, 1, 0], [1, -1, 0], [-1, -1, 0]]], np.float32)
    nrm = np.zeros_like(pos); nrm[..., 2] = 1
    g = build_texel_geometry(uv, pos, nrm, 64, 64)
    ref = np.zeros((100, 100, 3), np.uint8); ref[:, :50] = (255, 0, 0); ref[:, 50:] = (0, 0, 255)
    m = np.zeros((100, 100), bool); m[10:90, 10:90] = True
    out = bake(g, 1.0, ReferenceView(ref, m), None, BakeSettings(vroid_shading=0), None)
    assert out[32, 12, 0] > 200 and out[32, 52, 2] > 200, "projection check failed"
    print("bake ok")
    from outfit_rewrapper.core.templates import list_templates, load_pack
    entries = list_templates()
    cats = sorted({e.category for e in entries})
    assert len(entries) >= 15, "built-in VRoid garment library missing"
    m = load_pack(entries[0].pack_path)
    print(f"templates ok: {len(entries)} garments ({', '.join(cats)}), model height {m.height:.2f} m")
    from PySide6.QtWidgets import QApplication  # noqa: F401  (Qt plugins load)
    print("SELFTEST OK")
    return 0


def main():
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QIcon
    from outfit_rewrapper.ui.main_window import MainWindow

    sys.excepthook = _excepthook
    app = QApplication(sys.argv)
    app.setApplicationName("Outfit ReWrapper")
    app.setStyle("Fusion")
    icon = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "icon.png")
    if os.path.exists(icon):
        app.setWindowIcon(QIcon(icon))
    w = MainWindow()
    w.show()
    for a in sys.argv[1:]:
        if a.lower().endswith((".vrm", ".glb")):
            w._load_vrm_path(a)
        elif os.path.isfile(a):
            w._load_ref_path(a, False)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

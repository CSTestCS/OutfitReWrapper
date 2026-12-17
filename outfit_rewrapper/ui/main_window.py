from __future__ import annotations

import os
import traceback

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import Qt, QTimer, QSettings, QObject, Signal, QRunnable, QThreadPool, QSize
from PySide6.QtGui import QIcon, QPixmap, QAction, QKeySequence
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QSplitter, QPushButton, QLabel, QComboBox,
    QListWidget, QListWidgetItem, QFileDialog, QMessageBox, QTabWidget, QGroupBox, QFormLayout,
    QCheckBox, QSpinBox, QScrollArea, QButtonGroup, QToolButton, QInputDialog, QProgressDialog,
    QApplication, QSizePolicy,
)

from ..core import segment as seg
from ..core import templates as tpl
from ..core.uvbake import (BakeSettings, BACK_MODES, FIT_MODES, ReferenceView, bake, build_texel_geometry,
                           draw_wireframe, render_view, texel_colors, uv_guide)
from ..core.vrm import CLOTHING_TYPES, TYPE_NAMES, arm_weights, load_vrm, posed_geometry
from .widgets import ColorButton, ImageCanvas, LabeledSlider, np_to_qimage

APP_NAME = "Outfit ReWrapper"
PREVIEW_MAX = 1024
MAX_REF_SIDE = 2048
ITEM_COLORS = [(255, 64, 64), (64, 160, 255), (80, 220, 80), (255, 170, 0), (200, 80, 255),
               (0, 220, 210), (255, 90, 200), (160, 160, 40)]


# ---------------------------------------------------------------------------
# background work helper
# ---------------------------------------------------------------------------
class _Signals(QObject):
    done = Signal(object)
    failed = Signal(str)
    progress = Signal(float)


class _Job(QRunnable):
    def __init__(self, fn, *args):
        super().__init__()
        self.fn, self.args = fn, args
        self.signals = _Signals()

    def run(self):
        try:
            self.signals.done.emit(self.fn(*self.args))
        except Exception:
            self.signals.failed.emit(traceback.format_exc())


class RefState:
    """A loaded reference image (front or back) and its clothing items."""

    def __init__(self):
        self.path = None
        self.rgb: np.ndarray | None = None
        self.alpha: np.ndarray | None = None
        self.items: list[seg.ClothingItem] = []
        self.views: dict = {}
        self.figure_px: float | None = None     # full-figure height in pixels
        self.occluders: np.ndarray | None = None

    def view_for(self, idx: int, model_height: float | None) -> ReferenceView | None:
        if self.rgb is None or not (0 <= idx < len(self.items)):
            return None
        it = self.items[idx]
        ppm = self.figure_px / model_height if (self.figure_px and model_height) else None
        key = (id(it), round(ppm or 0, 3))
        v = self.views.get(key)
        if v is None:
            if len(self.views) > 16:
                self.views.clear()
            v = ReferenceView(self.rgb, it.mask, self.occluders, ppm)
            self.views[key] = v
        return v

    def invalidate(self, item):
        for k in [k for k in self.views if k[0] == id(item)]:
            self.views.pop(k, None)


def load_image_rgb(path):
    im = Image.open(path)
    im.load()
    alpha = None
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        a = np.array(im)[..., 3]
        if (a < 250).mean() > 0.01:
            alpha = a
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    im = im.convert("RGB")
    s = MAX_REF_SIDE / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
        if alpha is not None:
            alpha = cv2.resize(alpha, im.size, interpolation=cv2.INTER_AREA)
    return np.array(im), alpha


# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1500, 900)
        self.settings_store = QSettings("OutfitReWrapper", "OutfitReWrapper")
        self.pool = QThreadPool.globalInstance()
        self._jobs = []
        self.segmenter = None
        self.front = RefState()
        self.back = RefState()
        self.model = None          # model of the selected garment (user VRM or built-in pack)
        self.user_model = None     # the .vrm the user opened
        self.packs: dict = {}
        self.template_entries = tpl.list_templates()
        self.geom_cache: dict = {}
        self.preview_geoms: dict = {}
        self.preview_arm = None
        self.last_bake: np.ndarray | None = None
        self._busy = 0

        self.bake_timer = QTimer(self, singleShot=True, interval=120)
        self.bake_timer.timeout.connect(self.update_preview)
        self.model_timer = QTimer(self, singleShot=True, interval=350)
        self.model_timer.timeout.connect(self.update_model_view)

        self._build_ui()
        self._build_menu()
        self._fill_materials()
        self.statusBar().showMessage(
            f"Open a reference image of an outfit. {len(self.template_entries)} real VRoid garments are built in; "
            "you can also open your own VRoid model (.vrm).")

    # ------------------------------------------------------------------ UI
    def _build_menu(self):
        m = self.menuBar().addMenu("&File")
        for text, slot, key in [("Open front reference image…", self.open_front, "Ctrl+O"),
                                ("Open back reference image…", self.open_back, None),
                                ("Open VRoid model (.vrm)…", self.open_vrm, "Ctrl+M"),
                                ("Export texture PNG…", self.export_png, "Ctrl+E"),
                                ("Export UV guide PNG…", self.export_guide, None)]:
            a = QAction(text, self)
            if key:
                a.setShortcut(QKeySequence(key))
            a.triggered.connect(slot)
            m.addAction(a)
        m.addSeparator()
        q = QAction("Quit", self); q.triggered.connect(self.close); m.addAction(q)
        h = self.menuBar().addMenu("&Help")
        a = QAction("How to use / import into VRoid Studio", self); a.triggered.connect(self.show_help); h.addAction(a)
        a = QAction("About", self); a.triggered.connect(self.show_about); h.addAction(a)

    def _build_ui(self):
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self._build_reference_panel())
        split.addWidget(self._build_target_panel())
        split.addWidget(self._build_adjust_panel())
        split.setSizes([480, 640, 380])
        self.setCentralWidget(split)

    # ---- left: reference ------------------------------------------------
    def _build_reference_panel(self):
        w = QWidget(); lay = QVBoxLayout(w)
        title = QLabel("<b>1 · Reference outfit</b>"); lay.addWidget(title)
        row = QHBoxLayout()
        b1 = QPushButton("Open front image…"); b1.clicked.connect(self.open_front)
        b2 = QPushButton("Open back image (optional)…"); b2.clicked.connect(self.open_back)
        row.addWidget(b1); row.addWidget(b2); lay.addLayout(row)

        self.ref_tabs = QTabWidget()
        self.front_canvas = ImageCanvas(); self.front_canvas.placeholder = "Open a front reference image of the outfit\n(drag & drop also works)"
        self.back_canvas = ImageCanvas(); self.back_canvas.placeholder = "Optional: a back view of the same outfit"
        self.ref_tabs.addTab(self.front_canvas, "Front")
        self.ref_tabs.addTab(self.back_canvas, "Back")
        self.ref_tabs.currentChanged.connect(self._ref_tab_changed)
        lay.addWidget(self.ref_tabs, 3)
        for c in (self.front_canvas, self.back_canvas):
            c.strokeAt.connect(self._brush)
            c.strokeEnd.connect(self._brush_end)
            c.boxDrawn.connect(self._box_item)

        tools = QHBoxLayout()
        self.tool_group = QButtonGroup(self)
        for key, text, tip in [("pan", "Pan/Zoom", "Drag to pan, wheel to zoom, double-click to fit"),
                               ("add", "Brush +", "Paint to add pixels to the selected item"),
                               ("erase", "Brush −", "Paint to remove pixels (hair, hands…) from the selected item"),
                               ("box", "New item (box)", "Drag a box around a garment the detector missed")]:
            b = QToolButton(); b.setText(text); b.setCheckable(True); b.setToolTip(tip); b.setProperty("tool", key)
            self.tool_group.addButton(b); tools.addWidget(b)
            if key == "pan":
                b.setChecked(True)
        self.tool_group.buttonClicked.connect(lambda b: self._set_tool(b.property("tool")))
        tools.addWidget(QLabel("Size"))
        self.brush_size = QSpinBox(); self.brush_size.setRange(1, 300); self.brush_size.setValue(14)
        self.brush_size.valueChanged.connect(lambda v: [setattr(c, "brush_radius", v) for c in (self.front_canvas, self.back_canvas)])
        tools.addWidget(self.brush_size); tools.addStretch(1)
        lay.addLayout(tools)

        row = QHBoxLayout()
        self.detect_btn = QPushButton("Scan for clothing"); self.detect_btn.clicked.connect(self.detect_current)
        self.split_btn = QPushButton("Split by colour…"); self.split_btn.clicked.connect(self.split_item)
        self.split_btn.setToolTip("Separate one detected item into colour regions, e.g. jacket vs. shirt underneath")
        self.del_btn = QPushButton("Remove"); self.del_btn.clicked.connect(self.remove_item)
        row.addWidget(self.detect_btn); row.addWidget(self.split_btn); row.addWidget(self.del_btn)
        lay.addLayout(row)
        lay.addWidget(QLabel("Detected clothing items (double-click to rename):"))
        self.item_list = QListWidget(); self.item_list.setIconSize(QSize(56, 56))
        self.item_list.currentRowChanged.connect(self._item_selected)
        self.item_list.itemChanged.connect(self._item_renamed)
        lay.addWidget(self.item_list, 2)
        return w

    # ---- middle: target -----------------------------------------------
    def _build_target_panel(self):
        w = QWidget(); lay = QVBoxLayout(w)
        lay.addWidget(QLabel("<b>2 · VRoid clothing UV</b>"))
        row = QHBoxLayout()
        b = QPushButton("Add my VRoid model (.vrm)…"); b.clicked.connect(self.open_vrm)
        b.setToolTip("Optional: use the exact garments your own character wears (export from VRoid Studio as VRM)")
        row.addWidget(b)
        self.vrm_label = QLabel("Using the built-in library of VRoid garments."); self.vrm_label.setWordWrap(True)
        row.addWidget(self.vrm_label, 1)
        lay.addLayout(row)
        form = QFormLayout()
        self.type_combo = QComboBox()
        for key, name, _ in CLOTHING_TYPES:
            self.type_combo.addItem(name, key)
        self.type_combo.currentIndexChanged.connect(self._type_changed)
        form.addRow("Clothing type:", self.type_combo)
        self.mat_combo = QComboBox()
        self.mat_combo.currentIndexChanged.connect(self._material_changed)
        self.mat_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        form.addRow("VRoid garment (UV layout):", self.mat_combo)
        self.size_combo = QComboBox()
        for label, f in [("Same as VRoid texture", 1.0), ("Half size", 0.5), ("Double size", 2.0)]:
            self.size_combo.addItem(label, f)
        self.size_combo.currentIndexChanged.connect(self._update_size_label)
        self.size_label = QLabel("")
        srow = QHBoxLayout(); srow.addWidget(self.size_combo); srow.addWidget(self.size_label, 1)
        form.addRow("Export size:", srow)
        lay.addLayout(form)

        self.view_tabs = QTabWidget()
        uvw = QWidget(); uvl = QVBoxLayout(uvw); uvl.setContentsMargins(0, 0, 0, 0)
        self.uv_canvas = ImageCanvas(checker=True)
        self.uv_canvas.placeholder = "The UV-unwrapped texture appears here once a reference item\nand a VRoid model are loaded."
        uvl.addWidget(self.uv_canvas, 1)
        r = QHBoxLayout()
        self.wire_cb = QCheckBox("Show UV wireframe"); self.wire_cb.setChecked(True); self.wire_cb.toggled.connect(self._refresh_uv_view)
        self.orig_cb = QCheckBox("Show original VRoid texture"); self.orig_cb.toggled.connect(self._refresh_uv_view)
        self.others_cb = QCheckBox("On model: show the other clothes")
        self.others_cb.setToolTip("Show the rest of the template model's outfit in the on-model views")
        self.others_cb.toggled.connect(lambda _: self.model_timer.start())
        r.addWidget(self.wire_cb); r.addWidget(self.orig_cb); r.addWidget(self.others_cb); r.addStretch(1)
        uvl.addLayout(r)
        self.view_tabs.addTab(uvw, "UV texture")
        self.front_view = ImageCanvas(); self.back_view = ImageCanvas()
        self.view_tabs.addTab(self.front_view, "On model – front")
        self.view_tabs.addTab(self.back_view, "On model – back")
        self.view_tabs.currentChanged.connect(lambda _: self.model_timer.start())
        lay.addWidget(self.view_tabs, 1)
        return w

    # ---- right: adjustments ---------------------------------------------
    def _build_adjust_panel(self):
        outer = QWidget(); ol = QVBoxLayout(outer)
        ol.addWidget(QLabel("<b>3 · Adjust & export</b>"))
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        inner = QWidget(); lay = QVBoxLayout(inner)
        S = self.sl = {}

        def group(title, rows):
            g = QGroupBox(title); gl = QVBoxLayout(g)
            for r in rows:
                gl.addWidget(r) if isinstance(r, QWidget) else gl.addLayout(r)
            lay.addWidget(g)

        def slider(key, *a, **k):
            s = LabeledSlider(*a, **k); s.valueChanged.connect(self._settings_changed); S[key] = s; return s

        self.back_combo = QComboBox()
        for k, v in BACK_MODES.items():
            self.back_combo.addItem(v, k)
        self.back_combo.currentIndexChanged.connect(self._settings_changed)
        brow = QHBoxLayout(); brow.addWidget(QLabel("Back side:")); brow.addWidget(self.back_combo, 1)
        self.fit_combo = QComboBox()
        for k, v in FIT_MODES.items():
            self.fit_combo.addItem(v, k)
        self.fit_combo.currentIndexChanged.connect(self._settings_changed)
        frow = QHBoxLayout(); frow.addWidget(QLabel("Fit:")); frow.addWidget(self.fit_combo, 1)
        self.clip_cb = QCheckBox("Cut garment to the reference's shape (length, sleeves)")
        self.clip_cb.setChecked(True)
        self.clip_cb.setToolTip("VRoid shapes clothing with texture transparency: parts the reference item\n"
                                "doesn't cover become transparent (e.g. a long coat template becomes a short jacket).")
        self.clip_cb.toggled.connect(self._settings_changed)
        group("Scale & placement", [
            frow,
            slider("scale", "Scale", 0.3, 3.0, 1.0, 0.01),
            slider("stretch_x", "Width stretch", 0.3, 3.0, 1.0, 0.01),
            slider("offset_x", "Offset X", -1.0, 1.0, 0.0, 0.005, 3),
            slider("offset_y", "Offset Y", -1.0, 1.0, 0.0, 0.005, 3),
            slider("arm_angle", "Arm angle", 0, 85, 70, 1, 0, "°",
                   "Lowers the model's T-pose arms to match the pose in your reference so sleeves line up."),
            brow,
            slider("side_blend", "Front/back blend", 0.02, 0.8, 0.3, 0.01),
            self.clip_cb,
            slider("shape_margin", "Shape margin", 0, 0.15, 0.03, 0.005, 3,
                   tip="Grows the cut-out shape slightly so edges don't fray"),
        ])
        group("Reference clean-up", [
            slider("flatten", "Remove drawn shading", 0, 1, 0, 0.01, tip="Evens out light/shadow painted into the reference"),
            slider("palette", "Simplify colours", 0, 16, 0, 1, 0, tip="0 = off. Reduces to N flat colours (anime / cel look)"),
            slider("detail_blur", "Soften details", 0, 1, 0, 0.01),
            slider("fabric_scale", "Fabric pattern scale", 0.25, 4, 1, 0.01,
                   tip="Size of the fabric pattern used for the sides, back and hidden areas"),
        ])
        self.tint_btn = ColorButton((255, 220, 220)); self.tint_btn.colorChanged.connect(self._settings_changed)
        trow = QHBoxLayout(); trow.addWidget(QLabel("Tint colour")); trow.addStretch(1); trow.addWidget(self.tint_btn)
        group("Colours", [
            slider("hue", "Hue shift", -180, 180, 0, 1, 0, "°"),
            slider("saturation", "Saturation", 0, 3, 1, 0.01),
            slider("brightness", "Brightness", 0.2, 2.5, 1, 0.01),
            slider("contrast", "Contrast", 0.2, 2.5, 1, 0.01),
            trow,
            slider("tint_amount", "Tint amount", 0, 1, 0, 0.01),
        ])
        group("Shading", [
            slider("vroid_shading", "VRoid fold shading", 0, 1, 0.5, 0.01,
                   tip="Keeps the folds/seams painted in the original VRoid texture"),
            slider("light_strength", "Baked light", 0, 1, 0, 0.01, tip="Adds soft lighting from the 3D shape"),
            slider("light_azimuth", "Light direction", -180, 180, 30, 1, 0, "°"),
            slider("light_elevation", "Light height", -30, 90, 45, 1, 0, "°"),
            slider("ambient", "Shadow lift", 0, 1, 0.55, 0.01),
            slider("edge_darken", "Seam darkening", 0, 1, 0, 0.01),
        ])
        self.bg_combo = QComboBox()
        self.bg_combo.addItem("Transparent (import as a VRoid layer)", "transparent")
        self.bg_combo.addItem("Over the original VRoid texture", "original")
        self.bg_combo.addItem("Solid colour", "color")
        self.bg_combo.currentIndexChanged.connect(self._settings_changed)
        self.bg_color = ColorButton((255, 255, 255)); self.bg_color.colorChanged.connect(self._settings_changed)
        bgrow = QHBoxLayout(); bgrow.addWidget(self.bg_combo, 1); bgrow.addWidget(self.bg_color)
        group("Output", [bgrow, slider("padding", "Edge padding", 0, 32, 8, 1, 0, " px",
                                       "Extends colours past UV island edges so no seams show in VRoid")])
        lay.addStretch(1)
        scroll.setWidget(inner)
        ol.addWidget(scroll, 1)
        r = QHBoxLayout()
        rb = QPushButton("Reset"); rb.clicked.connect(self.reset_settings)
        gb = QPushButton("Export UV guide…"); gb.clicked.connect(self.export_guide)
        r.addWidget(rb); r.addWidget(gb); ol.addLayout(r)
        self.export_btn = QPushButton("Export texture PNG…")
        self.export_btn.setStyleSheet("font-weight: bold; padding: 8px;")
        self.export_btn.clicked.connect(self.export_png)
        ol.addWidget(self.export_btn)
        self.setAcceptDrops(True)
        return outer

    # ----------------------------------------------------------- helpers
    def _run(self, fn, args, on_done, label="Working…"):
        job = _Job(fn, *args)
        self._jobs.append(job)
        self._busy += 1
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.statusBar().showMessage(label)

        def finish():
            self._busy -= 1
            QApplication.restoreOverrideCursor()
            if job in self._jobs:
                self._jobs.remove(job)

        def ok(res):
            finish()
            on_done(res)

        def bad(tb):
            finish()
            self.statusBar().showMessage("Error")
            QMessageBox.critical(self, APP_NAME, tb.strip().splitlines()[-1] + "\n\nDetails:\n" + tb[-1500:])

        job.signals.done.connect(ok)
        job.signals.failed.connect(bad)
        self.pool.start(job)

    def _dir(self, key):
        return self.settings_store.value(f"dir/{key}", os.path.expanduser("~"))

    def _set_dir(self, key, path):
        self.settings_store.setValue(f"dir/{key}", os.path.dirname(path))

    def _cur_ref(self) -> RefState:
        return self.front if self.ref_tabs.currentIndex() == 0 else self.back

    def _cur_canvas(self) -> ImageCanvas:
        return self.front_canvas if self.ref_tabs.currentIndex() == 0 else self.back_canvas

    def _set_tool(self, tool):
        for c in (self.front_canvas, self.back_canvas):
            c.set_tool(tool)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            if p.lower().endswith((".vrm", ".glb")):
                self._load_vrm_path(p)
            elif p:
                self._load_ref_path(p, self.ref_tabs.currentIndex() == 1)

    # ---------------------------------------------------------- reference
    def open_front(self):
        self._open_ref(False)

    def open_back(self):
        self._open_ref(True)

    def _open_ref(self, back):
        p, _ = QFileDialog.getOpenFileName(self, "Open reference image", self._dir("ref"),
                                           "Images (*.png *.jpg *.jpeg *.webp *.bmp *.gif *.tif *.tiff)")
        if p:
            self._set_dir("ref", p)
            self._load_ref_path(p, back)

    def _load_ref_path(self, path, back):
        try:
            rgb, alpha = load_image_rgb(path)
        except Exception as ex:
            QMessageBox.warning(self, APP_NAME, f"Could not open image:\n{ex}")
            return
        st = self.back if back else self.front
        st.path, st.rgb, st.alpha, st.items, st.views = path, rgb, alpha, [], {}
        st.figure_px, st.occluders = None, None
        self.ref_tabs.setCurrentIndex(1 if back else 0)
        self._cur_canvas().set_image(rgb, fit=True)
        self._refresh_items()
        self.detect_current()

    def _ensure_segmenter(self):
        if self.segmenter is not None:
            return True
        path = seg.find_model()
        if path is None:
            r = QMessageBox.question(
                self, APP_NAME,
                "The clothing detection model (~28 MB) is not installed.\n\nDownload it now from Hugging Face?\n"
                "(Choose No to use simple foreground detection instead.)")
            if r != QMessageBox.Yes:
                return False
            dlg = QProgressDialog("Downloading clothing detection model…", None, 0, 100, self)
            dlg.setWindowModality(Qt.WindowModal); dlg.show()
            try:
                path = seg.download_model(lambda f: (dlg.setValue(int(f * 100)), QApplication.processEvents()))
            except Exception as ex:
                dlg.close()
                QMessageBox.warning(self, APP_NAME, f"Download failed:\n{ex}")
                return False
            dlg.close()
        try:
            self.segmenter = seg.ClothesSegmenter(path)
            return True
        except Exception as ex:
            QMessageBox.warning(self, APP_NAME, f"Could not load the detection model:\n{ex}")
            return False

    def detect_current(self):
        st = self._cur_ref()
        if st.rgb is None:
            return
        use_model = self._ensure_segmenter()
        segm = self.segmenter if use_model else None
        back = st is self.back

        def work(rgb, alpha):
            if segm is None and alpha is not None:
                fg = seg._clean(alpha > 128)
                return [seg.ClothingItem("Outfit (whole figure)", "onepiece", fg, "alpha", seg.mean_color(rgb, fg))], None
            return seg.detect_items(rgb, segm)

        def done(res):
            items, lab = res
            st.items, st.views = items, {}
            st.figure_px, st.occluders = seg.figure_info(lab)
            self._refresh_items()
            if back:
                self._match_back_item()
            n = len(items)
            self.statusBar().showMessage(
                f"Found {n} clothing item{'s' if n != 1 else ''}. Select one, then choose the VRoid clothing type."
                if n else "No clothing found – draw a box around the garment with “New item (box)”.")
            if not back and items:
                self.item_list.setCurrentRow(0)

        self._run(work, (st.rgb, st.alpha), done, "Scanning image for clothing…")

    def _refresh_items(self):
        st = self._cur_ref()
        self.item_list.blockSignals(True)
        self.item_list.clear()
        for i, it in enumerate(st.items):
            x0, y0, x1, y1 = it.bbox()
            crop = st.rgb[y0:y1, x0:x1].copy()
            m = it.mask[y0:y1, x0:x1]
            crop[~m] = (crop[~m] * 0.25 + 190).astype(np.uint8)
            ic = QIcon(QPixmap.fromImage(np_to_qimage(crop)).scaled(56, 56, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            li = QListWidgetItem(ic, f"{it.name}   →  {TYPE_NAMES.get(it.suggested_type, '')}")
            li.setData(Qt.UserRole, it.name)
            li.setFlags(li.flags() | Qt.ItemIsEditable)
            self.item_list.addItem(li)
        self.item_list.blockSignals(False)
        self._refresh_overlay()

    def _refresh_overlay(self):
        st = self._cur_ref()
        canvas = self._cur_canvas()
        if st.rgb is None:
            canvas.set_overlay(None); return
        h, w = st.rgb.shape[:2]
        ov = np.zeros((h, w, 4), np.uint8)
        sel = self.item_list.currentRow()
        for i, it in enumerate(st.items):
            c = ITEM_COLORS[i % len(ITEM_COLORS)]
            a = 200 if i == sel else 60
            ov[it.mask] = (*c, a)
        if 0 <= sel < len(st.items):
            edge = cv2.morphologyEx(st.items[sel].mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
            ov[edge] = (255, 255, 0, 255)
        canvas.set_overlay(ov, 0.6)

    def _ref_tab_changed(self, _):
        self._refresh_items()
        if self._cur_ref() is self.back:
            self._match_back_item()

    def _item_selected(self, row):
        self._refresh_overlay()
        st = self._cur_ref()
        if st is self.front and 0 <= row < len(st.items):
            it = st.items[row]
            idx = self.type_combo.findData(it.suggested_type)
            if idx >= 0 and self.type_combo.currentIndex() != idx:
                self.type_combo.setCurrentIndex(idx)   # triggers material refresh
            self.selected_front = row
            self._schedule()
        elif st is self.back:
            self.selected_back = row
            self._schedule()

    def _match_back_item(self):
        if not self.back.items:
            return
        fi = getattr(self, "selected_front", -1)
        want = self.front.items[fi].suggested_type if 0 <= fi < len(self.front.items) else None
        best = next((i for i, it in enumerate(self.back.items) if it.suggested_type == want), 0)
        self.selected_back = best
        if self._cur_ref() is self.back:
            self.item_list.setCurrentRow(best)

    def _item_renamed(self, li):
        st = self._cur_ref()
        row = self.item_list.row(li)
        if 0 <= row < len(st.items):
            name = li.text().split("  →")[0].strip()
            st.items[row].name = name

    def split_item(self):
        st = self._cur_ref(); row = self.item_list.currentRow()
        if not (0 <= row < len(st.items)):
            return
        k, ok = QInputDialog.getInt(self, "Split by colour", "Number of colour regions:", 2, 2, 8)
        if not ok:
            return
        parts = seg.split_by_color(st.rgb, st.items[row], k)
        st.items[row:row + 1] = parts
        self._refresh_items()
        self.item_list.setCurrentRow(row)

    def remove_item(self):
        st = self._cur_ref(); row = self.item_list.currentRow()
        if 0 <= row < len(st.items):
            del st.items[row]
            self._refresh_items()

    def _brush(self, x, y, first):
        st = self._cur_ref(); row = self.item_list.currentRow()
        if st.rgb is None or not (0 <= row < len(st.items)):
            if first:
                self.statusBar().showMessage("Select an item in the list first, then paint.")
            return
        add = self._cur_canvas()._tool == "add"
        it = st.items[row]
        m = it.mask.astype(np.uint8)
        r = self.brush_size.value()
        p = (int(round(x)), int(round(y)))
        if not first and getattr(self, "_last_brush", None):
            cv2.line(m, self._last_brush, p, 1 if add else 0, 2 * r)
        cv2.circle(m, p, r, 1 if add else 0, -1)
        self._last_brush = p
        it.mask = m.astype(bool)
        self._refresh_overlay()

    def _brush_end(self):
        self._last_brush = None
        st = self._cur_ref(); row = self.item_list.currentRow()
        if 0 <= row < len(st.items):
            st.invalidate(st.items[row])
            self._refresh_items()
            self.item_list.setCurrentRow(row)
            self._schedule()

    def _box_item(self, rect):
        st = self._cur_ref()
        if st.rgb is None:
            return
        h, w = st.rgb.shape[:2]
        x0, y0 = max(0, int(rect.left())), max(0, int(rect.top()))
        x1, y1 = min(w, int(rect.right())), min(h, int(rect.bottom()))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return

        def done(mask):
            typ = self.type_combo.currentData() or "tops"
            st.items.append(seg.ClothingItem("Custom item", typ, mask, "box", seg.mean_color(st.rgb, mask)))
            self._refresh_items()
            self.item_list.setCurrentRow(len(st.items) - 1)

        self._run(seg.grabcut_rect, (st.rgb, (x0, y0, x1 - x0, y1 - y0)), done, "Cutting out item…")

    # --------------------------------------------------------------- VRM
    def open_vrm(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open VRoid model", self._dir("vrm"), "VRM model (*.vrm *.glb)")
        if p:
            self._set_dir("vrm", p)
            self._load_vrm_path(p)

    def _load_vrm_path(self, p):
        def done(model):
            self.user_model = model
            cl = model.clothing()
            cats = sorted({TYPE_NAMES[m.category] for m in cl if m.category})
            self.vrm_label.setText(f"<b>{os.path.basename(p)}</b> (VRM {model.vrm_version}) – "
                                   f"{len(cl)} clothing materials: {', '.join(cats) or 'none'}")
            if not any(m.category not in (None, "body") for m in cl):
                QMessageBox.information(
                    self, APP_NAME,
                    "No VRoid clothing materials were found in this model.\n\n"
                    "Make sure the model is wearing the clothing type you want, and export it from VRoid Studio "
                    "WITHOUT “Reduce materials / texture atlas” (that option merges and re-packs the UVs).")
            self._fill_materials()
            self.statusBar().showMessage("VRoid model loaded.")

        self._run(load_vrm, (p,), done, "Reading VRoid model…")

    def _type_changed(self, _):
        self._fill_materials()

    def _fill_materials(self):
        """Garments of the chosen type: the user's own model first, then the
        built-in library of real VRoid garments."""
        cat = self.type_combo.currentData()
        prev = self.mat_combo.currentData()
        if cat != getattr(self, "_last_cat", None):
            # garments VRoid shapes with transparency get cut to the reference's outline;
            # shoes/accessories keep their full mesh (pose differences would punch holes)
            self._last_cat = cat
            self.clip_cb.blockSignals(True)
            self.clip_cb.setChecked(cat in ("tops", "bottoms", "onepiece", "socks", "inner", "body", "other"))
            self.clip_cb.blockSignals(False)
        self.mat_combo.blockSignals(True)
        self.mat_combo.clear()
        if self.user_model:
            for m in self.user_model.by_category(cat):
                self.mat_combo.addItem(f"Your model: {m.name}", ("vrm", "", m.index))
        for e in self.template_entries:
            if e.category == cat:
                self.mat_combo.addItem(f"Built-in: {tpl.entry_title(e)}", ("tpl", e.pack_path, e.material_index))
        if self.mat_combo.count() == 0:
            self.mat_combo.addItem(f"(no built-in {TYPE_NAMES[cat]} – open your VRoid model that wears one)", None)
            if self.user_model:
                for m in self.user_model.materials:
                    self.mat_combo.addItem(f"Your model: {m.display_name}", ("vrm", "", m.index))
        i = self.mat_combo.findData(prev)
        self.mat_combo.setCurrentIndex(i if i >= 0 else 0)
        self.mat_combo.blockSignals(False)
        self._material_changed()

    def _material(self):
        d = self.mat_combo.currentData()
        if not d:
            self._set_model(None)
            return None
        kind, path, idx = d
        if kind == "vrm":
            model = self.user_model
        else:
            model = self.packs.get(path)
            if model is None:
                model = tpl.load_pack(path)
                self.packs[path] = model
        self._set_model(model)
        return next((m for m in model.materials if m.index == idx), None) if model else None

    def _set_model(self, model):
        if model is not self.model:
            self.model = model
            self.geom_cache.clear(); self.preview_geoms.clear(); self.preview_arm = None

    def _material_changed(self, *_):
        self._update_size_label()
        self._schedule()

    def _out_size(self, mat):
        f = self.size_combo.currentData() or 1.0
        w, h = mat.texture_size
        return max(64, int(round(w * f))), max(64, int(round(h * f)))

    def _update_size_label(self):
        mat = self._material()
        self.size_label.setText(f"{self._out_size(mat)[0]} × {self._out_size(mat)[1]} px" if mat else "")

    # --------------------------------------------------------- settings
    def current_settings(self) -> BakeSettings:
        s = BakeSettings()
        for k, w in self.sl.items():
            v = w.value()
            setattr(s, k, int(round(v)) if k in ("palette", "padding") else v)
        s.back_mode = self.back_combo.currentData()
        s.cut_to_shape = self.clip_cb.isChecked()
        s.fit = self.fit_combo.currentData()
        s.tint = self.tint_btn.color()
        s.background = self.bg_combo.currentData()
        s.background_color = self.bg_color.color()
        return s

    def reset_settings(self):
        for w in self.sl.values():
            w.blockSignals(True); w.reset(); w.blockSignals(False)
        self.back_combo.setCurrentIndex(0)
        self.fit_combo.setCurrentIndex(0)
        self.clip_cb.setChecked(True)
        self._schedule()

    def _settings_changed(self, *_):
        self._schedule()

    def _schedule(self):
        self.bake_timer.start()

    # --------------------------------------------------------- baking
    def _geom(self, mat, w, h, arm):
        key = (id(self.model), mat.index, w, h, round(arm, 1))
        g = self.geom_cache.get(key)
        if g is None:
            if len(self.geom_cache) > 8:
                self.geom_cache.clear()
            p, n = posed_geometry(self.model, mat, arm)
            g = build_texel_geometry(mat.uv, p, n, w, h, arm_weights(self.model, mat))
            self.geom_cache[key] = g
        return g

    def _inputs(self):
        mat = self._material()
        fi = getattr(self, "selected_front", -1)
        H = self.model.height if self.model else None
        fv = self.front.view_for(fi, H)
        bv = self.back.view_for(getattr(self, "selected_back", -1), H) if self.back.items else None
        return mat, fv, bv

    def update_preview(self):
        mat, fv, bv = self._inputs()
        if mat is None:
            self.uv_canvas.set_image(None)
            return
        s = self.current_settings()
        W, H = mat.texture_size
        f = min(1.0, PREVIEW_MAX / max(W, H))
        pw, ph = max(64, int(W * f)), max(64, int(H * f))
        orig = np.array(mat.texture) if mat.texture is not None else None
        if fv is None:
            self.last_bake = None
            self.preview_orig = orig
            self._refresh_uv_view(size=(pw, ph))
            return
        try:
            g = self._geom(mat, pw, ph, s.arm_angle)
            s_prev = BakeSettings(**{**s.__dict__, "padding": s.padding})
            self.last_bake = bake(g, self.model.front_sign, fv, bv, s_prev, orig)
        except Exception:
            self.last_bake = None
            self.statusBar().showMessage("Preview failed: " + traceback.format_exc().strip().splitlines()[-1])
        self._refresh_uv_view(size=(pw, ph))
        self.model_timer.start()

    def _refresh_uv_view(self, *_, size=None):
        mat = self._material()
        if mat is None:
            return
        W, H = mat.texture_size
        f = min(1.0, PREVIEW_MAX / max(W, H))
        pw, ph = size or (max(64, int(W * f)), max(64, int(H * f)))
        if self.last_bake is not None and not self.orig_cb.isChecked() and self.last_bake.shape[:2] == (ph, pw):
            img = self.last_bake
        elif mat.texture is not None:
            img = np.array(mat.texture.convert("RGBA").resize((pw, ph)))
        else:
            img = uv_guide(mat.uv, pw, ph)
        self.uv_canvas.set_image(img)
        self.uv_canvas.set_overlay(draw_wireframe(mat.uv, pw, ph, (0, 200, 255, 255)) if self.wire_cb.isChecked() else None, 0.7)

    def update_model_view(self):
        if self.view_tabs.currentIndex() == 0:
            return
        mat = self._material()
        if not self.model:
            return
        s = self.current_settings()
        arm = round(s.arm_angle, 0)
        if self.preview_arm != arm:
            self.preview_geoms.clear()
            for m in self.model.materials:
                w, h = m.texture_size
                f = min(1.0, 768 / max(w, h))
                p, n = posed_geometry(self.model, m, arm)
                # left and right halves separately: VRoid often mirrors both sides onto one UV island
                side = p[:, :, 0].mean(1) >= 0
                self.preview_geoms[m.index] = [build_texel_geometry(m.uv[sel], p[sel], n[sel], max(32, int(w * f)), max(32, int(h * f)))
                                               for sel in (side, ~side) if sel.any()]
            self.preview_arm = arm
        parts = []
        for m in self.model.materials:
            geoms = self.preview_geoms[m.index]
            if mat is not None and m.index == mat.index and self.last_bake is not None:
                tex = self.last_bake          # transparent texels = invisible, as in VRoid
            elif (m.category not in (None, "body") and mat is not None and m.index != mat.index
                  and not self.others_cb.isChecked()):
                continue
            elif m.texture is not None:
                tex = np.array(m.texture.convert("RGBA"))
            else:
                tex = np.full((8, 8, 4), 200, np.uint8)
            parts.extend((g, texel_colors(g, tex, keep_alpha=True)) for g in geoms)
        if self.view_tabs.currentIndex() == 1:
            self.front_view.set_image(render_view(parts, self.model.front_sign, (520, 820)))
        else:
            self.back_view.set_image(render_view(parts, self.model.front_sign, (520, 820), back=True))

    # --------------------------------------------------------- export
    def export_png(self):
        mat, fv, bv = self._inputs()
        if mat is None or fv is None:
            QMessageBox.information(self, APP_NAME, "Load a reference image, select a clothing item, and load a VRoid model first.")
            return
        st = self.front.items[self.selected_front]
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in f"{mat.name}_{st.name}")
        p, _ = QFileDialog.getSaveFileName(self, "Export texture", os.path.join(self._dir("export"), safe + ".png"), "PNG image (*.png)")
        if not p:
            return
        if not p.lower().endswith(".png"):
            p += ".png"
        self._set_dir("export", p)
        s = self.current_settings()
        W, H = self._out_size(mat)
        orig = np.array(mat.texture) if mat.texture is not None else None
        model = self.model

        def work():
            p_, n_ = posed_geometry(model, mat, s.arm_angle)
            g = build_texel_geometry(mat.uv, p_, n_, W, H, arm_weights(model, mat))
            out = bake(g, model.front_sign, fv, bv, s, orig)
            Image.fromarray(out, "RGBA").save(p, optimize=False)
            return p

        self._run(work, (), lambda path: self.statusBar().showMessage(f"Saved {path}  ({W}×{H})"), f"Exporting {W}×{H} texture…")

    def export_guide(self):
        mat = self._material()
        if mat is None:
            QMessageBox.information(self, APP_NAME, "Load a VRoid model first.")
            return
        p, _ = QFileDialog.getSaveFileName(self, "Export UV guide", os.path.join(self._dir("export"), f"{mat.name}_UVguide.png"), "PNG image (*.png)")
        if p:
            self._set_dir("export", p)
            W, H = self._out_size(mat)
            Image.fromarray(uv_guide(mat.uv, W, H), "RGBA").save(p)
            self.statusBar().showMessage(f"Saved {p}")

    # --------------------------------------------------------- help
    def show_help(self):
        QMessageBox.information(self, "How to use", HELP_TEXT)

    def show_about(self):
        QMessageBox.about(self, APP_NAME,
                          f"<b>{APP_NAME}</b><br>Turns outfit reference images into VRoid clothing textures.<br><br>"
                          "Clothing detection: SegFormer-B2 clothes model (mattmdjaga/segformer_b2_clothes, MIT).<br>"
                          "UV layouts are read from your own VRoid Studio export.")


HELP_TEXT = """\
1. Open a front reference image of the outfit (optionally a back view too). The app scans it and lists
   the clothing items it finds. Use Brush +/− to fix an item's outline (hair, hands, bags in front of
   it), “Split by colour” to separate layered garments, or “New item (box)” for anything it missed.
   A full-body picture (head to feet) gives the most accurate pattern scale.

2. Pick the item, the clothing type, and the VRoid garment whose UV layout to use:
   • Built-in: real garments extracted from VRoid's own sample models.
   • Your model: open a .vrm exported from VRoid Studio to use the exact garments your character
     wears (export with “Reduce materials / texture atlas” OFF – it re-packs the UVs).

3. Adjust scale, placement, colours and shading and check the “On model” tabs.
   VRoid shapes clothing with transparency: with “Cut garment to the reference's shape” on, parts the
   reference item doesn't cover (longer hems, sleeves) become transparent, just like in VRoid.

4. Export the PNG. In VRoid Studio select the same garment (same template) → Edit texture → add a
   layer and import the PNG, then hide the default layers underneath so the transparent cut-outs
   take effect. “Over the original VRoid texture” exports a complete opaque texture instead.
"""

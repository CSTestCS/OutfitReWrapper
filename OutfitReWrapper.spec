# PyInstaller spec – build with:  pyinstaller OutfitReWrapper.spec
import os

datas = [("outfit_rewrapper/assets", "outfit_rewrapper/assets"),
         ("outfit_rewrapper/templates", "outfit_rewrapper/templates")]
model = "outfit_rewrapper/models/segformer_b2_clothes_quantized.onnx"
if os.path.exists(model):
    datas.append((model, "outfit_rewrapper/models"))
else:
    print("WARNING: detection model not bundled; the app will offer to download it on first use.")

a = Analysis(
    ["run.py"],
    pathex=["."],
    datas=datas,
    hiddenimports=[],
    excludes=["tkinter", "matplotlib", "scipy", "pandas", "torch", "IPython",
              "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.Qt3DCore",
              "PySide6.QtMultimedia", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtPdf"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, a.binaries, a.datas, [],
    name="OutfitReWrapper",
    icon="outfit_rewrapper/assets/icon.ico",
    console=False,
    upx=False,
    runtime_tmpdir=None,
)

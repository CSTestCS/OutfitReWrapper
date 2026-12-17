# Outfit ReWrapper

A Windows desktop app that turns outfit reference images (anime art, character sheets or photos) into ready-to-import **VRoid Studio clothing textures**.

1. **Upload a reference image** of a character's outfit. A back view is optional; turnaround sheets work well.
2. The app **scans the image and lists each clothing item** it finds: top, skirt, pants, dress, shoes, hat, belt, scarf, bag.
3. **Pick an item and a VRoid garment.** The app **UV-unwraps the item onto that garment's exact VRoid UV layout**. It ships with real VRoid garments built in, or you can use the garments your own character wears.
4. **Adjust** the scale, placement, colours and shading, and check the result live on a VRoid model (front and back).
5. **Export the finished UV texture as a PNG** for VRoid Studio's texture editor.

## Accurate VRoid UV layouts

The app never uses hand-drawn templates. Every UV layout comes from real VRoid-exported models.

- **Built-in library (19 garments).** These are extracted from VRoid's own sample models (see [TEMPLATE_SOURCES.md](TEMPLATE_SOURCES.md)):

  | Type | Garments |
  |---|---|
  | Tops | Short-sleeve tops, long-sleeve tops, long coats/jackets |
  | Bottoms | Mini skirt/shorts, long pants |
  | One-piece | Knee-length dress |
  | Shoes | Low shoes, high-tops/boots |
  | Accessories | Neck accessories |

  The tests check every built-in garment against VRoid's own texture for that garment: 97–100% of the pixels VRoid painted lie on the UV islands the app generates.

- **Your own model.** Click **Add my VRoid model (.vrm)…** to use the exact garments your character wears. This covers every type, including ones not in the library yet: socks, gloves, hats, arm/leg accessories, inner wear and items painted on the body. Export from VRoid Studio with **"Reduce materials" / texture atlas OFF**, because that option re-packs the UVs.

## How a texture is made

- **3D projection.** Each texel of the garment knows its 3D position on the VRoid mesh. It is projected into the reference image at the scale of the whole figure, so patterns keep their real size. The item is anchored at its collar or waistband, and the model's arms are lowered to match the drawing's pose.
- **Garment shape.** VRoid shapes clothing with texture transparency, and the app cuts the garment to the reference item's outline the same way. A long-coat template becomes a cropped jacket; a long-sleeve template becomes short-sleeved. Sleeves use the exact outline. Body panels use a gap-filled outline so arms near the body don't punch holes. Hair, bags and hands in front of the garment are bridged over.
- **Hidden areas.** Sides, the back and covered spots are filled with a seamless swatch of the item's own fabric, wrapped around the 3D shape. If you load a back view, the back comes from that instead.
- **Shading.** The folds and seams from VRoid's original texture can be kept as shading. Only their light/dark detail is used, so a dark original garment doesn't darken your design.

## Getting the .exe

Every push builds the app on GitHub Actions (`.github/workflows/build-windows.yml`):

- Open the repository's **Actions** tab, then the latest **Build Windows app** run.
- Download the **OutfitReWrapper-windows** artifact. It contains `OutfitReWrapper.exe`, a single self-contained file that needs no Python or install.

Windows SmartScreen may warn because the exe is not code-signed. Click *More info → Run anyway*.

## Using it with VRoid Studio

1. **Open the outfit image** with **Open front image…**, and optionally **Open back image…**.
   - A full-body picture (head to feet) gives the most accurate pattern scale.
2. **Fix the detected items if needed:**
   - **Brush +/−**: add or remove pixels from an item's outline.
   - **Split by colour**: separate layered garments, such as a jacket and the shirt under it.
   - **New item (box)**: cut out something the scanner missed.
3. **Pick the item, then the VRoid garment.** Use a built-in one, or one from your own model. Choose the same template you use in VRoid Studio.
4. **Adjust and check.** Watch the **On model** tabs while you adjust, then click **Export texture PNG…**.
5. **Import in VRoid Studio.** Open the same garment's **texture editor**, add a layer, **import** the PNG, and hide the default layers underneath. The transparent parts then trim the garment to shape.
   - Choose **Over the original VRoid texture** instead if you want a complete opaque texture.

Use **Export UV guide…** for a plain UV template to paint on in another program.

### Adjustment reference

| Group | Controls |
|---|---|
| Scale & placement | Fit (match body size or stretch the item to the garment), scale, width stretch, X/Y offset; arm angle (to match the drawing's pose); back-side source (fabric, copy front, solid colour, back image); front/back blend; cut to the reference's shape, shape margin |
| Reference clean-up | Remove shading drawn into the reference, reduce to N flat (cel) colours, soften details, fabric pattern scale |
| Colours | Hue, saturation, brightness, contrast, tint colour and amount |
| Shading | Keep VRoid's fold shading, baked 3D light (direction, height, shadow lift), seam darkening |
| Output | Transparent, over the original texture, or a solid background; edge padding to hide seams; export at ½×, 1× or 2× the VRoid texture size |

## Running from source

```bash
pip install -r requirements-dev.txt
python run.py
```

On first scan, the app offers to download the detection model (about 28 MB) if it is not bundled.

Run the tests:

```bash
python -m pytest -q tests
```

Build the exe on Windows (the model must first be downloaded to `outfit_rewrapper/models/`, as the workflow does):

```bash
pyinstaller OutfitReWrapper.spec
```

Rebuild the built-in garment library:

```bash
python tools/build_templates.py
```

## Limitations

- **Library coverage.** VRoid Studio has many garment templates per type, and only those found in freely licensed sample models are built in. For anything else, add your own .vrm. VRoid keeps UV layouts stable across versions (the 0.8.1 and 1.22 Bottoms are identical), but a template that changed in a newer VRoid version should also come from your own export.
- **Clothing detection.** It uses a SegFormer-B2 model trained on photos of people ([mattmdjaga/segformer_b2_clothes](https://huggingface.co/mattmdjaga/segformer_b2_clothes), MIT licence). It works on anime art too, but check the outlines and fix them with the brush tools.
- **Pose.** The reference is a 2D drawing. When arms are pressed against a wide skirt, the sleeve length can be ambiguous. Use the arm angle and shape margin settings, or the brush.

## Project layout

```
outfit_rewrapper/core/vrm.py        VRM 0.x / 1.0 reader, VRoid clothing types, arm posing, sleeve weights
outfit_rewrapper/core/templates.py  built-in garment library (packs in outfit_rewrapper/templates/)
outfit_rewrapper/core/segment.py    clothing detection (ONNX), figure size, GrabCut box cut-out, colour split
outfit_rewrapper/core/uvbake.py     UV rasterisation, projection, shape cut, fabric fill, shading, preview
outfit_rewrapper/ui/                PySide6 interface
tools/build_templates.py            builds the garment library from VRoid sample models
```

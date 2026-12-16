# Outfit ReWrapper

A Windows desktop app that turns outfit reference images into ready-to-import **VRoid Studio clothing textures**.

1. **Upload a reference image** of a character's outfit (front view; a back view is optional).
2. The app **scans the image and lists each clothing item** it finds: top, skirt, pants, dress, shoes, hat, belt, scarf, bag.
3. **Pick an item and a VRoid clothing type**: Tops, Bottoms, One-piece, Shoes, Socks/Legwear, Gloves, Hat, Accessories, Inner wear, or Body skin. The app **UV-unwraps the item onto that VRoid garment's exact UV layout**.
4. **Adjust** the scale, placement, colours and shading, and check the result live on your character (front and back view).
5. **Export the finished UV texture as a PNG** and import it in VRoid Studio's texture editor.

## Why the UV maps are exact

VRoid's UV layouts are not published as a spec, and they can differ between garment presets and VRoid versions. So the app does not rely on hand-drawn templates. It **reads the UV layout directly from a `.vrm` you export from VRoid Studio**. Every texel of the output is generated from the actual triangle of your VRoid garment that covers it, so the texture lines up with VRoid's UV islands by construction. This holds for every clothing type your model is wearing, including accessories and custom items.

The automated tests check this against a real VRoid-made model. Over 97% of the texels the app generates for the Tops garment fall exactly on the area VRoid's own texture paints.

How the texture is made: each texel's 3D position and surface normal on the garment are projected into the reference image, and the arms are lowered to match the reference pose. The back of the garment comes from the back image, or is derived from the front. The original VRoid texture's fold shading can optionally be kept.

## Getting the .exe

Every push builds the app on GitHub Actions (`.github/workflows/build-windows.yml`):

- Open the repository's **Actions** tab, then the latest **Build Windows app** run.
- Download the **OutfitReWrapper-windows** artifact. It contains `OutfitReWrapper.exe`, a single self-contained file that needs no Python or install.

Windows SmartScreen may warn because the exe is not code-signed. Click *More info → Run anyway*.

## Using it with VRoid Studio

1. In VRoid Studio, dress your character in the garment type you want to texture (for example a Tops item).
2. Export it: **Camera/Exporter → Export → VRM**. Leave **"Reduce materials" / texture atlas OFF**, because that option re-packs the UVs. Polygon reduction is fine.
3. In Outfit ReWrapper, use **Open VRoid model (.vrm)…** and **Open front image…**.
4. Select the detected item. Fix it if needed:
   - **Brush +/−**: add or remove pixels, for example hair or hands covering the garment.
   - **Split by colour**: separate a jacket from the shirt under it.
   - **New item (box)**: cut out something the scanner missed.
5. Check the **Clothing type** and **VRoid item / material**, adjust, and click **Export texture PNG…**.
6. In VRoid Studio, open the same garment's **texture editor**, add a layer, and **import** the PNG.
   - The default *Transparent* export keeps VRoid's own layers visible beneath yours.
   - *Over the original VRoid texture* gives a complete replacement.

Use **Export UV guide…** if you want a plain UV template to paint on in another program.

### Adjustment reference

| Group | Controls |
|---|---|
| Scale & placement | Scale, width stretch, X/Y offset; arm angle (to match the reference pose); back-side source (copy front, softened, solid colour, back image); front/back blend; "only paint where the item covers the body" (for tights, socks or underwear on the Body texture) |
| Reference clean-up | Remove shading drawn into the reference, reduce to N flat (cel) colours, soften details |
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

## Limitations

- Clothing detection uses a SegFormer-B2 model trained on photos of people ([mattmdjaga/segformer_b2_clothes](https://huggingface.co/mattmdjaga/segformer_b2_clothes), MIT licence). It works on anime-style art but can be rough there. Use the brush, split and box tools to correct it.
- A single front image can't show the sides or the back. Those areas are filled from the nearest visible garment colours, the back image, or the options above.
- The texture is projected from the front, so very loose garments or unusual poses may need scale, offset and arm-angle tweaks.

## Project layout

```
outfit_rewrapper/core/vrm.py      VRM 0.x / 1.0 reader, VRoid clothing classification, arm posing
outfit_rewrapper/core/segment.py  clothing detection (ONNX), GrabCut box cut-out, colour split
outfit_rewrapper/core/uvbake.py   UV rasterisation, projection, colour/shading, padding, preview render
outfit_rewrapper/ui/              PySide6 interface
```

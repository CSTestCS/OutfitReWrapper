# Built-in VRoid garment library: sources and licences

`outfit_rewrapper/templates/*.npz` contains garment meshes extracted from VRoid sample models with
`tools/build_templates.py`. Each pack holds the UVs, rest-pose mesh, skinning and reduced-size
textures. VRoid Studio's guidelines allow anyone to use the meshes, textures and preset items
VRoid Studio provides, including commercially ([VRoid Studio Guidelines](https://vroid.com/en/studio/guidelines)).
The sample models below are distributed by pixiv / the VRoid Project under terms that allow
modification and redistribution.

| Pack | Model | VRoid version | Downloaded from | Licence |
|---|---|---|---|---|
| avatar_sample_b_v122 | AvatarSample_B | 1.22.0 | [pixiv/ChatVRM](https://github.com/pixiv/ChatVRM) | VRoid sample model terms: free use, modification and redistribution, no credit required ([conditions](https://vroid.pixiv.help/hc/en-us/articles/4402394424089)) |
| vrm1_twist_sample | VRM1_Constraint_Twist_Sample | 1.x | [pixiv/three-vrm](https://github.com/pixiv/three-vrm) | VRM Public License 1.0: redistribution and modification allowed |
| avatar_sample_a, avatar_sample_c | AvatarSample_A / C | 0.14.0 | [madjin/vrm-samples](https://github.com/madjin/vrm-samples) | VRoid sample model terms (as above) |
| sendagaya_shino, sakurada_fumiriya, vita | VRoid beta sample models | 0.8.1 | [madjin/vrm-samples](https://github.com/madjin/vrm-samples) | CC0 ([OpenGameArt](https://opengameart.org/content/vroid-studio-cc0-models)) |
| vita_onepiece | Vita (one-piece version) | beta | [Cookieboty/companion-desk-models](https://github.com/Cookieboty/companion-desk-models) | VRoid Project: redistribution and modification allowed, credit not required |

Garments with identical UV layouts are listed once. For example, the AvatarSample_B Bottoms from
VRoid 1.22 has exactly the same UV layout as the 0.8.1 Bottoms. Packs from Victoria Rubin, Vivi,
Darkness Shibu and Sendagaya Shibu contributed no new layouts.

To rebuild: `python tools/build_templates.py`.

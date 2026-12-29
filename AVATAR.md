# Avatar creation and rendering

## Make a profile

1. Launch **Face Studio.cmd**. Select the MX Brio and sit in diffuse light. Keep one head visible anywhere in the frame, including the hair and chin. Remove tinted glasses if possible. A face around half the image height works well for fine detail.
2. Select **Create avatar → Guided scan**. Face forward, turn 25° then 60° to your left, then turn 25° and 60° to your right. Face forward and lower your chin 60° for the crown. Raise your chin 30° above level for the jaw. Finally turn your chair for the rear shot. Hold each pose until the next spoken cue. Each accepted shot shows its actual dimensions. **Add photo** is still available for a manual scan of at least three face views. The sample video retains the eight-second scan.
3. Aim for **3/3 angles**. A narrow capture can still build, but provides much less information about the sides. Select **Build avatar**. The camera continues running while the separate fitting thread works. A successful fit switches the right pane to **Gaussian splatting**.
4. Smile, blink or speak to drive the avatar. Drag to orbit and use the wheel to zoom. **Standard mesh** shows the textured surface. **Gaussian splatting** renders the saved skin and hair splats. [**DLSS 5 · Community**](README.md#dlss-5-output) estimates motion from the image sequence. [**DLSS 5 · Native motion**](README.md#native-motion) obtains velocity and depth from the renderer. Both use the optional unsigned community runtime. **Wireframe** is available outside post-processing modes. **Rest pose** freezes the avatar for inspection. **Live estimate** switches back to the original frame-by-frame head. **Stop** releases the camera and leaves the selected avatar at rest.
5. Choose **Save…** to keep a Face Studio profile before opening or building another one or closing the app. **Open…** reloads it. A profile works with a different live performer. **Export GLB…** creates a neutral rigged mesh. You can save both files.

**Local photo storage.** Each eight-photo guided scan writes a new timestamped folder under `Scans` next to Face Studio. Files run from `01-front.png` to `08-back.png`. Each accepted image is saved losslessly at the camera's original pixel dimensions, before the next pose. The `scan.json` file records the dimensions, angles, order and completion status. Cancelling or closing keeps accepted photos on disk. A rescan creates a separate folder. The avatar NPZ remains a separate fitted model.

**Privacy.** The archive excludes rejected shots, preview frames, manual captures and the two-shot hair update. Face Studio does not record a webcam video. Keep photos, profiles and exported meshes private. Deleting a profile does not delete its photos. Git ignores `Scans/`. If this directory is synced by another app, its sync settings still apply.

## Guided portrait scan and quality check

Run **Detail Scan.cmd** with the MX Brio for all eight views and an automatic live test. Drag an existing NPZ profile onto **Hair Scan.cmd** to take just two new photos. It writes `My Avatar - Hair.npz` or the next available numbered copy, leaving the source intact. Use diffuse light and choose a background with some contrast against the hair.

* The scan uses the full frame. Your face landmarks should span at least 18% of the shorter image dimension. The guide measures head turns relative to the lens from your location. You can shift sideways during the countdown as long as the pose stays in range and the head stays in view.
* Spoken directions use your own left and right even if you turn off the mirror. “Move your head forward” means move in the direction your nose points while keeping the same angle. “Move towards the camera” means get closer to the lens. “Turn your head” means change the angle.

* The first five shots allow ±15° of yaw around the target. For the 60° profiles, turn 45° to 75° in the indicated direction. The preview and the high-resolution still use the same limits, including both endpoints. If two face windows overlap, turn a little farther toward the next target to avoid repeating the previous pose.
* For the crown, face forward and lower your chin to about −60° pitch. The scan accepts −80° to −40° of pitch (±20°) with yaw within ±20°. Face Studio compares several crop sizes to reduce sudden jumps in the pitch estimate.
* For chin up, face forward with yaw within ±15° and lift your chin about 30°. The scan accepts +10° to +50° of pitch (±20°). The jaw texture uses this extra view while the eyes and upper face keep their level reference.
* For the back, start by turning your chair or body to your left. If you turn to the right instead, the guide follows that turn. Once you are within 60° of facing away, listen for smaller head turns. “Your left” and “your right” always mean your own left and right as you face now. If you turn too far, the guide asks you to turn back the other way. Hold your head level. The scan accepts 160° through 180° in either direction. Wait for the completion cue before facing the camera again.
* The [full-range pose model](https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation) checks the crown and back poses. Face Studio segments the head, checks for stable alignment and rechecks the pose on the actual still. The face landmark fit uses only the six facial poses. The two hair photos guide the scalp independently.
* **Voice** toggles local speech. [Gradium's Phonon runtime](https://github.com/gradium-ai/xn-ptts) synthesizes a bank of English cues during setup. Playback needs no network, microphone or live TTS model. The Voice tooltip identifies the installed model. To use [6.8M](https://huggingface.co/gradium/phonon-6.8m-en), accept the gated CC BY-NC 4.0 terms and run **Setup Phonon 6.8M.cmd** with a Hugging Face read token. Enter it only at the local sign-in prompt. The public [31M](https://huggingface.co/gradium/phonon-31m-en) model is the default.

Every webcam shot releases DirectShow, queries [Windows photo formats](https://learn.microsoft.com/en-us/windows/apps/develop/camera/set-media-encoding-properties) for that device and selects the largest pixel count. [The photo helper](studio/still.py) calls the Windows still-capture API and returns an uncompressed image in memory. Face Studio checks the decoded size, locates the face again and fits the landmarks on the actual photo. A failed capture displays an error and resumes preview. It never substitutes an earlier preview frame.

The tested MX Brio 705 exposes a shared photo and video stream. It delivered **3840 × 2160** stills. Allow about four seconds for each shot. To minimize camera restarts, the Brio uses its quick-start **640 × 480** video mode between guided poses. Two successive tests resumed feedback in about 5.2 seconds each, including capture. The last photo and individual shots restore the normal **1280 × 720 at 60 FPS** request, which takes a few seconds longer. Other cameras may expose different formats or timings.

To inspect a saved profile offline, use the commands below with a profile and unused output filenames. The PNG shows eight poses. The optional MP4 requires FFmpeg on PATH. It renders a full orbit and rig expressions offline at 60 frames/s. The guide measures live presentation separately after 90 consecutive tracked swaps. If no stable track appears in 90 seconds the guide releases the camera and leaves the model at rest.

```powershell
.\.venv\Scripts\python.exe guided_scan.py
.\.venv\Scripts\python.exe guided_scan.py --avatar Head.npz
.\.venv\Scripts\python.exe inspect_avatar.py Head.npz Views.png --height 480
.\.venv\Scripts\python.exe inspect_avatar.py Head.npz Orbit.mp4 --height 800
```

## Try it with synthetic input

[Avatar Demo.cmd](Avatar%20Demo.cmd) plays one synthetic performance through a different synthetic head. The source clip runs at 10 FPS. The first run downloads the second clip and builds `assets/example.npz` locally. Use **Export GLB…** in the viewer to try it in Blender.

## Blender workflow

Use **File → Import → glTF 2.0** in Blender, select the GLB and use Material Preview to see the texture. Select the head and open **Object Data Properties → Shape Keys**. Start with `SmileWide`, `MouthOpen`, `BlinkLeft` or `BlinkRight` and move a slider from 0 to 1. The head and eyes can be posed using the armature. Blender and Sculta are optional inspection tools.

| File | Contents |
|---|---|
| Face Studio `.npz` | GNM v4 identity, 2048 × 2048 RGB texture, iris tint and optional 128 × 64 iris detail, hair samples and aggregate fit statistics. Legacy 1024 × 1024 textures remain supported. |
| Binary glTF `.glb` | Neutral head in meters, embedded PNG, UVs, vertex colors, normals, 4 skinning joints and 23 named expression morphs. The head has 17,191 render vertices and 33,788 triangles. Refined profiles add eyelash geometry driven by the same morphs and export double-sided hair strips attached to the head joint when present. |
| Live renderer only | Gaussian blending, eye highlights, oral shading, pose-driven crease shading, joint pose correctives and GNM's full 383-component expression space. The exported hair approximates the splats. The GLB contains no performance recording. |

The app computes each animation frame from the saved identity and the driver's expression, head rotations, eye rotations and translation. The raw camera estimate remains available for the next scan. A tracker reset does not erase the saved identity.

### Photo-fitted profiles

Profiles fitted offline against an eight-photo reference can include per-channel lighting coefficients. Both the mesh and Gaussian renderers use the saved light field, eyelid adjustment and finer lashes. The color response depends on surface orientation, position relative to the head and the eye material. Camera zoom leaves the light unchanged.

### Portrait materials and age control

The [portrait material bake](studio/portrait.py) runs when a profile opens or is created. It preserves the original texture. The mesh and the Gaussian shaders share two scales of skin highlights, fine detail tied to the surface, and signed color adjustments for younger and older appearances. The slider blends soft-tissue offsets in the moving skull frame. Eyelid and lash adjustments follow the blink. A fixed gray threshold along each hair guide keeps its color stable through motion. The effect is an artistic adult age variation, with no prediction of chronological age or future appearance.

New scans with at least three distinct views spanning 30° or more also use a [directional fit](studio/reflectance.py). A depth test excludes hidden skin. Confidence drops at grazing angles, large color discrepancies, open lips and lash margins. Each supported patch stores four bounded RGB coefficients for the frontal response, horizontal turn, squared turn and pitch. These terms fade out behind the head. The viewer uses head orientation to sample the result without revisiting the photos. Old profiles can use the slider without a new fit.

Use the matching eight-photo folder for an existing avatar. The following commands create a separate profile, open it with a relative age adjustment, make a side-by-side PNG and test throughput using the built-in sample.

```powershell
.\.venv\Scripts\python.exe create_avatar.py --scan "Scans\YOUR_SCAN_FOLDER" --refine Head.npz --output Studio.npz
.\.venv\Scripts\python.exe app.py --avatar Studio.npz --render dlss5-native --age 60
.\.venv\Scripts\python.exe inspect_avatar.py Studio.npz Age.png --age-sheet --height 768
.\.venv\Scripts\python.exe check_camera.py --synthetic --seconds 30 --avatar Studio.npz --dlss5-native --age 100
```

The design draws on [Nobody's age interpolation](https://github.com/EddizEge/nobody/blob/main/src/yas/yas.ts) and [skin lighting](https://github.com/EddizEge/nobody/blob/main/src/cizici/yuzey.wgsl). [OpenPersonGS's multi-view tests](https://github.com/justianbuilds/OpenPersonGS/blob/main/scripts/sweep.py) inspired the matching of camera poses and inspection of separate image regions. Face Studio retains its animated GNM rig and local renderer.

### Iterative photo fitting

After a full guided scan, choose **Build + refine…**. An existing eight-view profile has a **Refine…** button. Face Studio suggests a matching archive by yaw span and checks the reconstructed identity and span before fitting. Keep the original scan folder. The avatar file alone does not contain the eight photos. If the scan was moved, choose its folder with **Browse…**.

The [comparison renderer](studio/comparison.py) registers the six face views using GNM poses and landmarks. It uses the estimated head pose and bounding box for the crown and back. Both the mesh and Gaussian renderer run at 960 × 960 with age at its scan setting, before DLSS. The [local fitter](studio/photo_fit.py) samples visible skin, eye coordinates and surface normals from OpenGL. It estimates lighting, projects bounded color corrections into the texture and strands, and adjusts hair contours using the segmented photographs. The optional hair template transfers only the groom. All passes use local numerical code with no LLM calls.

[Eyelid cleanup](studio/lids.py) runs automatically on new builds and when you refine an existing profile. It samples skin and visible eyeshadow on each lid to remove projected lashes from the texture. The eyelashes move separately with the eyelids. Later color and lighting passes protect the cleaned area. Very dark eyeliner close to the lashes can soften.

Each renderer's score averages the mean absolute 8-bit RGB differences for skin, hair, eyes, lids and lash margins, plus a hair outline penalty of 50 times one minus the intersection over union. Each region is averaged over the views in which it is visible. Lower is better. The required eyelid cleanup can raise the error against open-eye photos that include lash shadows. Subsequent candidates must improve both renderer scores relative to the best result since cleanup. Up to seven correction passes run with smaller steps on rejection. An individual region can get worse even if both overall scores improve. These are fitting scores on the input views.

The review window shows the registered photograph and the starting and selected renders. The age setting is restored for live use. Refinement leaves the existing file on disk intact until you choose a destination with **Save…**. The comparison sheet includes your original photos, so treat it as private.

For a command-line run, use a new output name. The command writes the NPZ, a comparison PNG and a JSON history of accepted and rejected steps. Omit `--refine Input.npz` to build directly from the archive. Add `--hair-template Earlier.npz` to try an existing hairstyle. Using `--refine` alone retains the faster directional color fit.

```powershell
.\.venv\Scripts\python.exe create_avatar.py --scan "Scans\YourScan" --refine Input.npz --photo-fit --output Refined.npz
```

## Local files and tests

From PowerShell in the project folder, substitute your own existing input paths and unused output paths. Use `--scan` with the folder containing `scan.json` to rebuild an eight-photo scan offline. This preserves the special handling for the crown, chin and back. The command also accepts 3–32 face photos of one person or a short video and samples at most 32 frames.

```powershell
.\.venv\Scripts\python.exe create_avatar.py --scan ".\Scans\YOUR_SCAN_FOLDER" --output Rebuilt.npz --glb Rebuilt.glb
.\.venv\Scripts\python.exe create_avatar.py --photos front.jpg left.jpg right.jpg --output Head.npz --glb Head.glb
.\.venv\Scripts\python.exe create_avatar.py --video turn.mp4 --output Turn.npz --glb Turn.glb
.\.venv\Scripts\python.exe app.py --avatar Head.npz
.\.venv\Scripts\python.exe check_camera.py --synthetic --seconds 20 --avatar Head.npz
.\.venv\Scripts\python.exe check_camera.py --seconds 20 --avatar Head.npz
```

The synthetic timing test predecodes the sample and delivers it at 60 frames/s at 1280 × 720. It exercises GLR, GMR, deformation, skin and hair rendering, and presentation. The last command uses the actual webcam. Both discard the first 120 inputs. A new mesh with a valid face detection counts once at the Qt frame swap. Neither test measures exposure or display scanout.

## Research and implementation choices

Opening an older profile refines it in memory. Save a separate copy to keep the result. For dense short hair, the [strand fitter](studio/strand_field.py) estimates local color and direction from the fitted hair samples. Mesh ribbons and elongated splats follow the same tapered curves. [Mesh-2-Hair](https://github.com/vibegameengine/mesh-2-hair) informed the grouping of strands and directional highlights.

The [Portrait Acting Studio manifest](https://huggingface.co/spaces/rafaelcaricio/portrait-acting-studio/blob/main/assets/track4_web/track4_manifest.json) and [Wisefool's digital twin](https://x.com/wisefool/status/2136138000035692733) informed the separation of eye, eyelid and hair motion. Face Studio [cleans the lid margins](studio/lids.py) using nearby skin and attaches curved lashes to both lids. The mesh renders these as ribbons. The Gaussian pass follows each lash segment between frames to provide motion vectors.

| Source | Decision for this app |
|---|---|
| [Google GNM Head](https://google.github.io/GNM/head/index.html), [prediction and fitting](https://github.com/google/GNM/tree/main/gnm/prediction) | The existing regressor, landmark correspondences, identity basis and eye joints all use GNM v4. Sharing one identity across frames keeps vertex indices and expression transfer consistent. This is the closest source match. |
| [Google's multi-stage fitter](https://google.github.io/GNM/prediction/index.html) | Informed the objective. The local solver uses robust least squares and a smaller parameter set. It omits Google's JAX temporal and collision stages. |
| [Anyone3D](https://github.com/CharlieDreemur/Anyone3D) | Editable expression controls and modeled oral anatomy are useful goals. Its workflow depends on Blender and may start from a generated external asset. The local implementation uses the GNM anatomy and user's own images. |
| [DECA](https://github.com/yfeng95/DECA), [VHAP](https://github.com/ShenhanQian/VHAP) | Relevant single-image detail and multi-view tracking baselines. Both use FLAME workflows and would require a separate mapping to the GNM rig. No code or weights from either are included. |
| [Open3D texture projection](https://github.com/isl-org/Open3D/blob/main/examples/python/geometry/triangle_mesh_project_to_albedo.py), [MediaPipe Image Segmenter](https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter) | The app projects observed colors into the GNM skin UV tile with visibility checks. The Google selfie model estimates hair masks locally. |
| [GaussianAvatars](https://arxiv.org/abs/2312.02069), [2D Gaussian Splatting](https://surfsplatting.github.io/) | Triangle binding and oriented surface primitives are relevant for an animated head. Face Studio implements its own OpenGL renderer, with no per-person neural training or external CUDA extension. |
| [Salis reconstruction](https://x.com/christofsalis/status/2133110248026386445), [animation reference](https://x.com/christofsalis/status/2133286476389790157) | The references show detailed expression transfer and describe constrained Gaussian splatting. They serve as visual targets. No private code, trained avatar or assets from the posts were used. |
| [Khronos glTF 2.0](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html), [Blender glTF documentation](https://docs.blender.org/manual/en/latest/addons/scene_gltf2.html) | Binary glTF carries the texture, joint hierarchy and named expression targets in one file, allowing direct import without a Blender runtime dependency. |

### How the reconstruction works

* [View selection and fit](studio/avatar.py) checks exposure, detail, pose, framing and landmark uncertainty. It favors neutral, sharp samples across different yaw angles, retaining up to nine. A clipped quality-weighted estimate initializes all 253 identity coefficients. Five iterations refine the 170 head coefficients against 729 projected landmarks with a robust loss. Each image has independent rigid and expression corrections. A Schur complement eliminates those local variables. Eye and dental identity stay at their initial estimates. Intrinsics use the tracker's 60° diagonal field-of-view assumption.
* [Texture projection](studio/texture.py) rasterizes barycentric coordinates in UV space and projects them into up to five level face views plus the chin-up view. Reciprocal-depth tests, view angle and sharpness determine the weight of each sample. A multiscale fill handles small gaps. Large unseen regions fade toward estimated skin or hair tones. [Appearance fitting](studio/appearance.py) estimates iris color and places segmented hair samples on an approximate cranial surface.
* [Skin and hair](studio/groom.py) use the fitted skull for area-weighted roots. Visible hair color and estimated front hairline guide a layered approximation of the crown, ear arches and nape. If the photographed hair falls below the jaw on both sides, longer locks connect it across the back. A bald scan without crown evidence skips this step. The approach draws on [Gaussian Haircut](https://eth-ait.github.io/GaussianHaircut/) and [GaussianHair](https://arxiv.org/abs/2402.10483) for strand alignment. It uses procedural paths and local geometry without their training pipelines.
* [The OpenGL renderer](studio/splats.py) binds 155,178 skin splats to GNM triangles. Inspired by [textured Gaussian avatars](https://kelianb.github.io/GTAvatar/), each splat uses the deformed triangle to transform screen pixels into texture coordinates. The shader filters fine detail separately across the Gaussian footprint. The depth proxy supplies eyes, teeth and gap coverage under matching lighting. This is a local implementation with approximate transparency. It does not train a radiance field.
* New scans use local landmark corrections, depth and angle tests to register the photos. The texture bake combines broad color across views. It gives fine detail from the best supported view much more weight to avoid double edges. A close frontal shot can also supply iris texture. Software never adds random grain to simulate skin pores.
* [Hair registration](studio/scalp.py) fits a weak-perspective projection to each head crop and maps measured color, mask coverage and image gradients to the fitted scalp. A local structure tensor estimates the direction of the hair. Visibility and confidence determine how much each photograph contributes. The [groom](studio/groom.py) borrows the guide and follower concept from [Humanoit's hair editor](https://github.com/azakhary/humanoit/blob/main/docs/hair.md). Each short guide has two followers with varied tip length and a shared bend. The [mesh viewer and GLB](studio/hair_mesh.py) use matching tapered ribbons. The splat renderer retains its 180,000-point hair limit. Strand depth, occluded regions and long locks remain estimates.
* [Export](studio/glb.py) evaluates a neutral GNM identity, splits UV seams and calculates the inverse bind transforms. [Preset generation](tools/expression_presets.py) evaluates Google's semantic decoder at its latent center. The 20 preset vectors plus two regional blinks and a mouth-opening control are generated locally in `assets/expressions.npz`. Google's [shape documentation](https://github.com/google/GNM/blob/main/gnm/shape/README.md) describes the shared full-head expression basis across v3 and v4. To regenerate the table, pass the original [expression decoder](https://github.com/google/GNM/blob/b59175f5fb5bac72da2c0a030c780913c1c433f1/gnm/shape/data/semantic_sampler/expression_decoder_model.npz) to the script.

### Quality and verification

The portrait update was compared with the previous photo-fit renderer on one eight-view scan. Each pair used the same registered camera and neutral age setting. The table gives mean absolute RGB error in 8-bit levels at 1152 × 1152 before DLSS. Lower values indicate a closer color match. Skin and hair use eight views, and the eye regions use the six face views. The lash measurement covers a narrow strip along the eyelid margin.

| Region | Mesh before | Mesh after | Splats before | Splats after |
| --- | ---: | ---: | ---: | ---: |
| Skin | 9.41 | 8.55 | 9.84 | 8.56 |
| Hair | 13.32 | 11.95 | 11.41 | 11.37 |
| Eyes | 20.69 | 19.91 | 20.76 | 20.07 |
| Eyelids | 12.50 | 11.66 | 12.20 | 11.64 |
| Lash margin | 18.30 | 17.91 | 18.22 | 18.01 |

Hair silhouette overlap (intersection over union) changed from 0.857 to 0.856 for mesh and from 0.856 to 0.858 for splats. The photo comparisons reuse the fitting views. They measure agreement with that scan and leave appearance at new angles and the realism of the age effect untested.

An earlier validation run used nine views from synthetic clip 04 with a median per-view reprojection error of 1.37 pixels. A separate three-photo test on synthetic subject 02 measured 1.76 pixels. These are landmark consistency measurements, not a physical scan accuracy or likeness score. The GLB from that earlier run passed the Khronos validator with no errors or warnings. A headless import into Blender 5.2 found all four bones, the UV layer, embedded image and 23 shape keys. Setting SmileWide to 1 moved vertices by up to 12.4 mm. Sculta also loaded the test geometry. The neck and independent anatomical shells form an open animation mesh, unsuitable for printing as a watertight solid.

A quick scan captures visible color including the room lighting. Severe profile turns, hair behind the ears, glasses, fine eyelid contact, teeth and expression-dependent skin creases can differ from the source. The current workflow does not perform manual sculpting, per-subject Gaussian optimization or strand simulation.

### Renderer motion and depth

DLSS 5 Native motion follows the [engine motion approach described by NVIDIA](https://developer.nvidia.com/blog/whats-new-for-game-developers-dlss-5-with-3d-guided-neural-rendering-nvidia-ace-updates-and-new-rtx-kit-capabilities/). The renderer draws a second floating-point attachment in the same pass as the splats. It records previous minus current position in input pixels, X right and Y down, along with device depth from 0 near to 1 far. The projection has zero jitter. The static backdrop uses zero motion and far depth.

* [Motion history](studio/motion.py) advances on accepted submissions. Each pose uses the preceding accepted pose for velocity, even if the helper is still processing that pose. Profile changes, tracking transitions, large jumps and long gaps reset history.
* The [viewer](studio/dlss_view.py) uses three full-resolution render targets for the displayed pose, the pose in neural evaluation and the next pose. It retains the corresponding color, guides and camera timestamp until each result is presented. On Windows the OpenGL transfer releases Python's interpreter lock so tracking and neural processing can continue during driver waits. All four guide channels stay in 32-bit floating point during transfer.
* [Opaque geometry](studio/renderer.py) interpolates the previous projected position on the deformed head, eyes and mouth. [Skin splats](studio/splats.py) use barycentric correspondence and the change in the projected triangle to move fragments within each footprint. Hair uses the cranium transform, projected tangent and changing ellipse dimensions. Velocity and depth blend with the same coverage as the colors. This approximates translucent edges where multiple surfaces contribute to a pixel.
* The [native helper](native/dlss/main.cpp) receives the full guide image and elapsed time. In the pinned [D3D12 renderer](https://github.com/2600th/dlss5-video-player/blob/dlss5-video-player-v0.30.0/src/D3D12Renderer.cpp), disabling the hardware flow override selects a one-to-one copy of the provided guide channels into RG16F motion and D32 depth. Face Studio skips the video estimator in this mode. The upstream initialization log can still mention hardware optical flow. Look for the Face Studio guide override line to identify the active path.
* [GPU tests](tests/test_motion.py) cover stillness, camera turns and zoom, facial deformation, hair beyond the mesh, dropped poses and history resets. Inspection colors follow the idea of [Unreal’s velocity visualization](https://dev.epicgames.com/documentation/unreal-engine/temporal-upscalers-in-unreal-engine). They are drawn after inference.

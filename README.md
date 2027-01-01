# Face Studio

Face Studio is a Windows app for creating, animating and talking to 3D avatars. Build a head from eight photographs, render it as a textured mesh or Gaussian splats, and export a GLB rig for Blender. Both animation modes support the optional [DLSS 5 community renderer](#dlss-5-output).

| After [installation](#installation) | Open | What drives the avatar |
|---|---|---|
| [Scan yourself](#first-scan) or animate a head live | `Face Studio.cmd` | Google GNM v4 tracks your face and head through the webcam |
| [Talk to a saved avatar](#conversation) | `Conversation.cmd` | The avatar speaks and moves in response to your voice or typed messages. The webcam stays off |
| Try a synthetic head | `Avatar Demo.cmd` | A sample video drives the head. You can also switch the input to **Conversation** |

## Installation

Use **Windows x64**, a desktop **OpenGL 3.3** driver, [Git for Windows](https://git-scm.com/download/win) and [uv](https://docs.astral.sh/uv/getting-started/installation/). A CUDA-capable NVIDIA GPU with a compatible driver is recommended for live tracking. CPU mode is available for diagnostics. A webcam is optional for the synthetic demo.

Open PowerShell in a writable folder. If you downloaded a ZIP from GitHub, extract it and run the last two commands from the extracted directory.

```powershell
git clone https://github.com/nchauvin74/FaceStudio.git
cd FaceStudio
.\Setup.cmd
& ".\Face Studio.cmd"
```

[Setup.cmd](Setup.cmd) creates a local Python 3.13 environment in `.venv`, installs [requirements.txt](requirements.txt) and prepares the base models. The Windows PyTorch wheel is about 2.75 GB and the base model downloads total roughly 2.1 GB. Allow additional disk space for the installed packages and caches. The first launch may take a while to initialize CUDA. [Conversation](#conversation) also needs Ollama and a local reply model.

**Updating an existing checkout.** Close Face Studio, run `git pull --ff-only`, then rerun `.\Setup.cmd` to install the new speech and animation packages. The alternate [requirement.txt](requirement.txt) includes the same dependency list.

**Try it without a webcam.** Run `.\Sample.cmd` for landmark and mesh tracking. Run `& ".\Avatar Demo.cmd"` to build a separate demo head from a second synthetic video on first use. Both clips come from Google's GNM sample data. No personal avatar is required.

### Automatic downloads

The standard setup needs internet access on first use. It works without a Hugging Face account. The [model loader](studio/assets.py) and [scan setup](studio/scan_setup.py) check local copies, fetch missing resources and verify the public downloads with SHA-256. Rerun `.\Setup.cmd` after updating dependencies or to repair a failed installation. Once the files are cached, the standard viewer and guided scan can work offline.

| Component | Source | Local files |
|---|---|---|
| Landmarks, mesh regression and head basis | [GLR](https://huggingface.co/google/glr-v4), [GMR](https://huggingface.co/google/gmr-v4), [GNM](https://huggingface.co/google/gnm-v4) | `models/glr/`, `models/gmr/`, `models/gnm_head.npz` |
| Face detection and segmentation | [OpenCV YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), [MediaPipe Selfie Multiclass](https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter) | `models/yunet.onnx`, `models/selfie.tflite` |
| Full-circle scan pose | [HFHPE](https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation) | `models/hfhpe.onnx` |
| English voice prompts | [Gradium Phonon 31M](https://huggingface.co/gradium/phonon-31m-en) | `models/phonon-31m-en/` |
| Expression presets and synthetic samples | [Google GNM](https://github.com/google/GNM/tree/b59175f5fb5bac72da2c0a030c780913c1c433f1/gnm) | Decoder in `models/`, generated presets and sample clips in `assets/` |

The optional [Phonon 6.8M](https://huggingface.co/gradium/phonon-6.8m-en) requires access from Gradium. After accepting the model terms on Hugging Face, run **Setup Phonon 6.8M.cmd** and sign in locally. Keep tokens out of the project. For the separate, experimental DLSS installation, read [DLSS 5 output](#dlss-5-output) before running its installer. No neural weights, executables or third-party runtimes are stored in this repository.

### First scan

1. Open **Face Studio.cmd**. The app prefers an MX Brio when available. Use **Input** to change the camera.
2. Select **Create avatar → Guided scan** and follow the voice through eight poses. Hold still during each switch to full-resolution photo mode. Left and right refer to your own left and right.
3. Choose **Build avatar** or **Build + refine…**. The latter compares both renderers against the original photographs and cleans projected eyelashes from the eyelid texture.
4. Select **Save…** to keep an NPZ profile. **Export GLB…** writes the textured rig, hair and expression controls. Blender is optional.

For a two-photo hair update, open an existing profile and choose **Create avatar → Scan hair**. See the [capture and export guide](AVATAR.md) for the exact poses, photo fitting, command-line tools and Blender workflow.

### Privacy and local files

Full guided scans save accepted, full-resolution photos and a manifest in a new `Scans/` folder immediately, even if you later cancel. Live preview frames stay in memory. Avatar profiles, exported heads and comparison sheets can identify a person. Keep the original scan folder for later refinement.

The [Git ignore rules](.gitignore) allow source files, launchers, documentation, dependency lists, third-party notices and the [public speaker catalog](assets/phonon-voices.json). Scans, media, avatars, voice preferences, weights, caches and local environments stay untracked. Check what is staged before sharing any changes. Git ignore rules do not protect files you force-add, upload manually or sync with another service.

## Conversation

### First conversation

1. Complete the [base installation](#installation). Install [Ollama for Windows](https://ollama.com/download/windows), start it and download the default reply model once in PowerShell.

   ```powershell
   ollama pull qwen3-vl:2b-instruct
   ```

2. Launch **Conversation.cmd** and choose **Open…** to load a saved `.npz` avatar. You can also drag an NPZ onto the launcher. To try the synthetic head, run **Avatar Demo.cmd** once and open `assets\example.npz`. In an open viewer, choose **Conversation** from the input menu. Switching away from a live scan ends the scan.
3. Select the spoken **Language**. English works without a Hugging Face account. For other languages, follow [Phonon setup](#phonon-setup). Face Studio quietly auditions eligible speakers and caches three generic mouth movement measurements per voice. The first match can take longer while it downloads and evaluates voices.
4. When the panel shows **Ready**, type a question and press **Enter** to test the spoken reply. To use your microphone, click **Start listening**, wait for **Listening**, speak and pause for about a second. Face Studio releases the default Windows microphone while the avatar answers and reopens it for the next turn.
5. Use **Mute mic** to stop listening or **Interrupt** (`Esc`) to stop a reply. **New chat**, changing the avatar or language, and leaving Conversation clear the session and turn off the microphone. Changing the render output preserves the conversation.

To start directly with a saved profile, replace `Head.npz` with your avatar path. Gaussian splatting is the default. After [DLSS setup](#dlss-5-output), you can append `--render dlss5-native` to the Python command for native motion at 768 × 768.

```powershell
.\.venv\Scripts\python.exe app.py --conversation --avatar "Head.npz"
```

### Phonon setup

**Speech synthesis.** English, French, German, Spanish and Portuguese share [Phonon 40M multilingual](https://huggingface.co/gradium/phonon-40m-multilingual). Arabic, Dutch, Finnish, Hindi, Italian, Japanese, Korean, Norwegian, Polish and Swedish use their respective [Gradium](https://huggingface.co/gradium) 40M language checkpoints. English automatically falls back to the public [Phonon 31M](https://huggingface.co/gradium/phonon-31m-en) if the 40M download is unavailable.

For a first 40M installation, review the checkpoint terms on Hugging Face and request access. Run `.venv\Scripts\hf.exe auth login` in the project directory, then open the conversation or select **Retry**. You can also download `model.q8.gguf`, `default-voice.safetensors`, `config.json` and `tokenizer.json` from the signed-in multilingual repository to `models/phonon-40m-multilingual/`. Face Studio verifies those four files and can reuse them offline. It calibrates the voices separately for each model size.

### Automatic voice matching

Phonon 40M multilingual uses the conversational speakers in [Gradium’s catalog](https://huggingface.co/gradium/phonon-voices) for the selected language. There are 30 English, 15 French, 13 German, 25 Spanish and 12 Portuguese voices. The English pool includes the bundled default, Reuben, and excludes the separate character voices.

The [voice estimator](studio/voice_estimator.py) uses the original front and two 25° photos from a uniquely matching scan. It skips ambiguous faces, corrects head tilt and combines the views with their mirror images. On first use, Face Studio downloads and verifies the TinyLens [age](https://huggingface.co/tinylens/age-classifier-small) and [gender](https://huggingface.co/tinylens/gender-classifier-small) models (about 26 MB total). They run locally on the CPU during voice selection. Crops and estimates stay in memory.

The [matcher](studio/voice_match.py) uses the suggested male or female voice category, prefers the closest available age group, then compares predicted mouth movement with the scan. It ignores each uncertain estimate independently. Without usable photos it can still match mouth movement against the saved mesh. Hover over the voice label to see how it was selected. The displayed age group and gender describe the Gradium voice. Photo estimates can be wrong and cannot establish a person's gender identity, exact age, personality or natural voice.

**Optional voice preference.** A saved preference skips photo estimation and applies to refinements with the same rig. To set one from PowerShell, substitute your avatar filename in the following command.

```powershell
.\.venv\Scripts\python.exe -m studio.voice_preferences "avatar.npz" --gender male --age-group Middle-age
```

Choose `male` or `female`. The optional age group can be `Young`, `"Young Adult"`, `Adult`, `Middle-age` or `"Older Adult"`. To restore automatic estimates, replace the options after the filename with `--clear`. Reopen the avatar in Conversation to apply changes. Preferences stay in the local, Git-ignored `VoicePreferences/` folder.

### Local speech and animation

**How it moves.** The design adapts [Pocket Avatar's conversation loop](https://github.com/kerpopule/pocket-avatar/blob/main/src/index.ts) and [audio-driven animation](https://github.com/kerpopule/pocket-avatar/blob/main/src/photo/mouth.worker.ts) to the saved 3D rig. Phonon synthesizes each reply. [Callable LipSync Tiny](https://github.com/callabledev/callable-lipsync) converts its audio to expression, jaw, gaze and head motion. Face Studio interpolates the motion against speaker playback time and deforms the saved GNM head without webcam landmarks or mesh regression. The expression and age sliders still work.

**Live transcription.** When you first enable listening, [pytinyasr](https://pypi.org/project/pytinyasr/) downloads the selected language pack and a Silero speech detector from [Telegram TinyASR](https://huggingface.co/TelegramMessenger/TinyASR). It verifies checksums and reuses the cache in `models/tinyasr/`. TinyASR processes 16 kHz mono audio on the CPU. The live preview changes as you speak. Only finalized words enter the conversation. The app allows extra time for short hesitations and discards unfinished speech when you mute or interrupt.

**Local processing.** The app sends text and up to six previous turns to Ollama on this computer at 127.0.0.1 port 11434. Set `FACE_STUDIO_OLLAMA_MODEL` to use a different installed local model. Audio and transcripts stay in memory in Face Studio. Photos remain local. The app sends no media to the language model.

### Conversation troubleshooting

| Symptom | What to check |
|---|---|
| The voice is ready but the avatar cannot reply | Start Ollama and run `ollama list`. If the default model is missing, run `ollama pull qwen3-vl:2b-instruct`. |
| Voice setup pauses | Check model access for the chosen language, sign in as described in [Phonon setup](#phonon-setup) and choose **Retry**. The first match also needs internet access for the speaker files in `models/phonon-voices/`. |
| Typed replies work but speech input fails | Check the default input device and microphone access for desktop apps in Windows. Allow the first TinyASR download to complete. |
| The voice label reports a mesh fallback | Keep the original eight-photo archive under `Scans/`. Automatic estimates need a unique match and a clear face in at least one front or 25° view. The optional preference works without photos. |

## Viewer controls

| Control | Behavior |
|---|---|
| Stop / Start | Releases the input or starts it again. A selected avatar remains visible at rest |
| Landmarks | Toggles the GLR overlay. The regressor continues running |
| Mirror | Flips both views for a mirror-like preview. The model receives the original pixels |
| Smooth | Stabilizes identity over time and applies a lighter filter to expression and pose |
| Lock shape | Holds the current identity coefficients while tracking continues. Expression and joints stay live |
| Wireframe | Displays the triangulated surface over the colored mesh |
| Drag / wheel | Orbits or zooms the 3D view. Double-click or press Reset view to restore it |

Keep your head visible anywhere in the frame, use even lighting and start facing the camera. The largest detected face is selected. During scans, the voice uses your own left and right. Moving forward follows the direction of your nose. Moving towards the camera brings you closer to the lens. Losing tracking resets the driver's pose and live shape estimate. A selected avatar keeps its identity. Closing the app releases capture. If the camera is busy, close other camera apps, check the Windows desktop camera permission and click Start. If the camera stays blank, try a different input or check its privacy shutter.

## MX Brio at 60 FPS

Face Studio selects the MX Brio first and requests 1280 × 720 at 60 FPS in its native YUY2 format. The camera settings below were applied on the MX Brio 705 for Business used in testing. Face Studio leaves these controls alone at launch, so check them again after a reset or if another app changes them.

| Setting | Tested value |
|---|---|
| Connection | USB 3 SuperSpeed |
| HDR in Logi Tune | Off |
| Auto exposure | On |
| Low-light compensation (auto exposure priority) | Off |
| Anti-flicker in Logi Tune | 60 Hz / NTSC |

The camera controls may also affect other apps. Auto exposure can produce a darker image in a dim room with low-light compensation off. Add light if needed. Anti-flicker sets the lighting frequency and is separate from the frame rate. If 50 Hz lights cause bands, try 50 Hz / PAL and recheck the measured FPS. This Brio originally delivered about 25 FPS and stayed near 30 FPS with HDR on even when DirectShow accepted the 60 FPS request.

The rate beside the resolution measures camera reads. **Track** counts successful GNM landmark and mesh estimates per second. **View** counts new tracked meshes presented by Qt. It ignores redraws of an unchanged mesh when orbiting or zooming. These are rolling rates over up to 120 samples. A missing face lowers the tracked rates. GLR, GMR and Head show timings for one recent frame.

## What runs on every frame

1. OpenCV captures the newest available frame on a separate thread. Windows capture requests 720p60 YUY2 on the MX Brio and MJPEG on other webcams. The actual rate depends on the camera, its settings and exposure. The reader and display each keep one pending frame, dropping stale frames during slowdowns. OpenGL draws both the camera texture with landmark overlay and the 3D surface.
2. YuNet locates the first face and reacquires it after loss. [GNM GLR Edge XXS](https://huggingface.co/google/glr-v4) runs on a 448 × 448 RGB crop. It estimates 729 points and their uncertainties. The app maps coordinates back to the original image, rejects implausible results and uses the bounds for the next crop.
3. [GNM GMR ViT-L](https://huggingface.co/google/gmr-v4) uses the 252 × 252 RGB crop and the camera-aware signature. Intrinsics assume a 60° diagonal field of view, matching Google’s default approximation. The result includes 253 identity values, 383 expression values, four joint rotation matrices and translation in meters.
4. The [GNM Head v4](https://huggingface.co/google/gnm-v4) basis, corrective shapes, joint hierarchy and skinning weights produce 17,821 camera-space vertices. The viewer centers the head for inspection and applies simple region colors. Clear outer corneas are omitted from the opaque visualizer so the eyes remain visible.

The tracking entry point is `Tracker.predict(frame)` in [studio/tracking.py](studio/tracking.py). A BGR input produces a `Prediction` or `None` on tracking loss. The result exposes point coordinates and uncertainty in pixels, the face crop, original and filtered parameters, vertices, normals and stage timings.

After loading or building an avatar, use the render menu above the viewer. Your saved identity drives all four outputs while expressions and rotations remain live.

| Render output | Image | Launch argument |
|---|---|---|
| 1. Standard mesh | Textured head | `--render mesh` |
| 2. Gaussian splatting | Skin and hair splats, the default | `--render splats` |
| 3. DLSS 5 · Community | 768 × 768 neural rendering with motion estimated from video | `--render dlss5` |
| 4. DLSS 5 · Native motion | 768 × 768 neural rendering with velocity and depth from the animated geometry | `--render dlss5-native` |

**Live estimate** shows the original per-frame model. **Rest pose** freezes the saved head for inspection.

### Refine from eight photos

Choose **Create avatar** and complete a guided scan. **Build + refine…** runs the extra comparison passes. For an existing eight-view profile, choose **Open…** and then **Refine…**. Check the suggested scan folder or browse to the folder containing its original `scan.json`. **Try another…** optionally tests the hair from an earlier NPZ against the new photographs. The face stays with the current scan.

Select **Start refinement**. Face Studio renders each camera angle in both mesh and Gaussian splatting modes, then adjusts lighting, texture and hair. When it finishes, switch views in the review window and use **Save comparison…** to keep the side-by-side photos. Choose **Done**, then **Save…** with a new filename to keep the refined profile. See [photo fitting](AVATAR.md#iterative-photo-fitting) for how the scores work.

### Adjust expression strength

Move **Expression** toward **Subtle** to relax facial movements or toward **Exaggerated** to amplify them. **Natural** restores the original GNM response at 100%. The range is 0–200%, with limits on extra eyelid and mouth travel. Head motion, gaze and scan measurements are independent of this live setting.

### Adjust the avatar's age

Open a profile and move the **Younger – Older** slider below the 3D head. **Reset age** returns to the original scan. The percentage controls the strength of the effect. It does not estimate your age. The control works with mesh, splats, rest pose and both DLSS outputs.

**Save…** keeps the adjustment and the underlying scan parameters together in the NPZ. Choose a new filename to keep both profiles. **Export GLB…** bakes the adjusted shape, texture and hair color into a rigged Blender-compatible file. The live lighting, corneal reflections and age slider are specific to Face Studio.

New multi-angle scans fit a directional skin color map during avatar creation. To update a previous profile using its original scan or generate a local preview, see [Portrait materials and age control](AVATAR.md#portrait-materials-and-age-control).

## DLSS 5 output

Open an avatar and choose **DLSS 5 · Community**. Splats stay visible while the renderer starts. **Strength** starts at 100%. Lower it to restore some of the original brightness and fine hair detail. Each post-processing mode remembers its own setting for the session.

Both DLSS 5 modes use [2600th’s v0.30.0 video player](https://github.com/2600th/dlss5-video-player/releases/tag/dlss5-video-player-v0.30.0). It includes modified, unsigned NVIDIA neural runtime files and unsigned ReShade and RenoDX components. Matching hashes verify the release contents and do not guarantee safety. Review the [upstream runtime notes](https://github.com/2600th/dlss5-video-player/blob/dlss5-video-player-v0.30.0/docs/DLSS5_SETUP.md) and the installed `models/dlss5/EXPERIMENTAL_RUNTIME_NOTICE.txt` and `THIRD_PARTY.md` before use or redistribution.

For a fresh install, close the viewer and run **Setup DLSS 5.cmd** after the base setup. It needs Windows x64, an NVIDIA RTX GPU, driver 610.47 or newer, Git, curl, CMake and Visual Studio 2022 with desktop C++ tools and a Windows SDK. The [installer](studio/dlss_assets.py) downloads the pinned source, NVIDIA SDK files and a 617 MB release archive. It builds the [native helper](native/dlss/main.cpp) locally. The downloads and build are cached under `.work`. Runtime files stay under `models/dlss5`. The other modes work without this setup.

The viewer sends rendered splats through a local pipe to one Direct3D 12 process. The helper uses the player's network A, motion guides and native-resolution DLAA. It verifies the loaded runtime and checks the session log for successful creation and evaluation of neural feature 18. If startup or inference fails, Face Studio switches back to splats and shows the error. Check `models/dlss5/neural-runtime/ReShade.log` and `FaceStudioNR.log` for diagnostics. Leaving this mode closes the helper.

Both modes can prepare the next pose while the helper evaluates the current one. The viewer retains at most two outstanding poses and pairs every result with its original color buffer. **View** counts the completed poses on screen. Sudden motion, interruptions and tracking loss reset temporal history. DLSS changes only the displayed image.

The portrait update was timed with a saved eight-view avatar, the age control fully toward Older and paced synthetic 720p60 input. Each 30-second test ran after warm-up on an RTX 5090 Laptop GPU at 768 × 768. These are completed viewer frames. The viewer skips stale input when processing takes longer than a camera frame.

| DLSS 5 mode | Displayed frames | Average FPS | Median processing | Median input to swap |
| --- | ---: | ---: | ---: | ---: |
| Community | 1,403 | 46.76 | 14.51 ms | 73.11 ms |
| Native motion | 1,136 | 37.86 | 20.16 ms | 91.47 ms |

These rates depend on the portrait and GPU load. A live webcam introduces additional capture and exposure timing. To repeat the test, use your saved profile in place of Head.npz.

```powershell
.\.venv\Scripts\python.exe app.py --avatar Head.npz --render dlss5
.\.venv\Scripts\python.exe check_camera.py --synthetic --seconds 30 --avatar Head.npz --dlss5 --age 100
.\.venv\Scripts\python.exe check_camera.py --synthetic --seconds 30 --avatar Head.npz --dlss5-native --age 100
.\.venv\Scripts\python.exe inspect_avatar.py Head.npz DLSS-comparison.mp4 --height 768 --compare-dlss5
```

The offline comparison uses FFmpeg to show Gaussian splats on the left and the matching DLSS 5 output on the right. Its 30 FPS playback rate is fixed. Choose a PNG output for a pose sheet.

### Native motion

Open an avatar and select **DLSS 5 · Native motion**. If upgrading from an older build, run **Setup DLSS 5.cmd** once to update the helper. The native part is Face Studio's production of scene color, velocity and depth. Neural evaluation still uses the community runtime. The OpenGL renderer and Direct3D 12 helper exchange buffers through system memory.

Use **Output** for the finished portrait. **Velocity** colors each pixel by the direction back to its previous position. Brightness increases with speed and stationary areas are black. **Depth** shows near surfaces in lighter shades. These inspection views use the same frame as the output, with contrast adjusted only for display.

Use the command with `--mx-brio` below to benchmark a saved portrait on an MX Brio. Keep your face in view and move naturally. The viewer closes after 20 seconds of measurement following warm-up. The console reports capture FPS, newly displayed tracked DLSS frames per second, and camera-read-to-display latency. The test records no video and will report an error if it cannot find the Brio.

```powershell
.\.venv\Scripts\python.exe app.py --avatar Head.npz --render dlss5-native
.\.venv\Scripts\python.exe check_camera.py --mx-brio --seconds 20 --avatar Head.npz --dlss5-native
.\.venv\Scripts\python.exe check_camera.py --synthetic --seconds 20 --avatar Head.npz --dlss5-native
.\.venv\Scripts\python.exe inspect_avatar.py Head.npz Native.mp4 --height 640 --compare-dlss5-native
```

The last command creates a four-panel video showing the input, result, velocity and depth. A PNG output captures one pose change. The [geometry guide implementation](AVATAR.md#renderer-motion-and-depth) covers the head, eyes, mouth, skin and hair.

Native motion overlaps tracking, splat rendering and neural evaluation. Two poses can be in flight. Color, motion, depth and neural output remain at 768 × 768. The viewer presents each finished pose with its own guides and capture timestamp. No frames are interpolated.

With the saved portrait on an RTX 5090 Laptop GPU, the paced 720p60 benchmark improved from 22.46 to 38.76 displayed DLSS frames per second. The following measurements exclude warm-up.

| Input | Displayed DLSS frames | Average FPS | Median read to swap | 95th percentile read to swap |
|---|---:|---:|---:|---:|
| Paced synthetic 720p60 | 582 in 15.01 s | 38.76 | 87.40 ms | 101.10 ms |
| MX Brio 705 at 720p50 with a moving sample face overlaid in memory | 1,110 in 30.01 s | 36.99 | 91.68 ms | 116.44 ms |

The Brio supplied live camera frames. No face was detected during the initial live check, so the second measurement uses sample motion to exercise the tracker and renderer under camera load. The standard test command always uses the unmodified camera feed. Results vary with lighting, facial movement, avatar density and GPU load.

In a controlled 14-pose turn, the original and optimized transfers returned byte-identical color and geometry buffers. The final enhanced RGB images also matched pixel for pixel. In a separate motion test, zeroing only the velocity changed the result on all 13 moving frames.

## Runtime choice

| Option | Performance considerations |
|---|---|
| Python 3.13 with PyTorch CUDA and native OpenCV | Chosen for the RTX laptop. Python coordinates capture and display. Each model launches a recorded GPU graph, leaving the transformer operations on the GPU. |
| Rust | A good option for a low-overhead capture loop and memory management. Running the same graphs would still require native inference bindings and the same GPU work. |
| C++ with CUDA or TensorRT | Offers direct access to device buffers and graphics interop. Useful if future profiling identifies copies or scheduling as a bottleneck. A TensorRT model port would need a fresh accuracy and latency comparison. |

The measurements below compare tracking paths on the same development laptop. The tracker runs in Python. The optional DLSS 5 helper runs in C++. CPU versus GPU timings do not measure a language difference.

Google distributes both regressors as LiteRT FlatBuffers. The CUDA adapter in [studio/cuda.py](studio/cuda.py) reads their weights directly, lowers the required operators to PyTorch, fuses layer normalization and GMR attention, and packs projections that share an input. GLR convolutions and dense layers use mixed precision. The two models and head deformation with normals each run as [CUDA graphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/). The loader checks SHA-256 hashes before using the adapter because it supports these specific releases. The CPU path uses the original LiteRT interpreter as a reference.

## Measurements on the development laptop

Windows, Intel Core Ultra 9 285H, NVIDIA GeForce RTX 5090 Laptop GPU with 24 GB VRAM. CUDA handles inference and head evaluation. Qt selected the integrated Intel Arc GPU for OpenGL.

The original live mesh test with both panes visible and the MX Brio at 1280 × 720 measured **60.00 camera FPS, 60.00 preview FPS and 60.00 tracked mesh FPS** after 120 warm-up frames. All 1,200 displayed frames contained a fresh prediction and zero captured frame numbers were skipped. Performance can vary with lighting, movement, power mode and GPU load.

With the 2048-pixel texture, 155,178 skin splats and 149,431 hair splats, a **synthetic** 720p60 run delivered 841 tracked frames in 14.01 seconds with no skipped inputs and 28.90 ms median read-to-swap time. This test used a saved synthetic profile and preset driver. Performance with a new live Brio scan remains unverified. The table below describes the original live mesh test.

| Live stage | Median | 95th percentile |
|---|---:|---:|
| GLR and face crop | 3.42 ms | 4.13 ms |
| GMR, crop and filtering | 9.45 ms | 10.18 ms |
| Head and normals | 0.73 ms | 1.01 ms |
| Full tracking call | **13.64 ms** | **15.02 ms** |
| Camera read to Qt frame swap | 18.14 ms | 22.23 ms |

At 60 FPS each new frame arrives about every 16.67 ms. Capture, tracking and rendering overlap, so latency for one frame can exceed that interval. Read-to-swap time starts after OpenCV delivers an image and ends at Qt's frame swap. It excludes exposure, camera transport and monitor scanout.

The unpaced synthetic test tracked 240/240 frames at **71.9 frames/s** with five warm-up frames, excluding capture and display. Median tracking time was 13.78 ms and the 95th percentile was 14.91 ms. The CPU reference spot check took about 43 ms for GLR and 0.7–1.6 seconds for GMR per warmed inference with eight CPU threads.

On four synthetic frames placed off-center in a 720p image, the largest frame-mean differences between the CUDA and LiteRT paths were 0.071 pixels for GLR points and 0.303 mm for GMR-derived vertices using identical crops. This compares numerical agreement with reference inference. Physical accuracy was not measured. A separate comparison against Google's NumPy GNM Head implementation with matching parameters had a maximum absolute coordinate difference below 0.0001 mm.

## Tests and troubleshooting

Run these commands in PowerShell after setup. The test suite uses generated fixtures and cached model data. It does not open the webcam. The validation script compares CUDA and LiteRT, so it requires an NVIDIA GPU. The camera tests need an available webcam. Replace the example camera index with your own.

```powershell
.\.venv\Scripts\python.exe app.py --demo
.\.venv\Scripts\python.exe app.py --camera 1 --device cuda
.\.venv\Scripts\python.exe app.py --demo --device cpu
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe validate.py
.\.venv\Scripts\python.exe benchmark.py --frames 240
.\.venv\Scripts\python.exe check_camera.py --seconds 5
.\.venv\Scripts\python.exe check_camera.py --preview --seconds 20
```

Close other camera apps before using either camera test. Both print aggregate results and release the camera automatically. The first runs without the viewer. The second warms up for 120 camera frames, then times unique preview frames and reports how many contained a tracked mesh. Keep the viewer visible and your face in frame. The CPU option is intended for diagnostics and can be slow.

## Credits

- [Google GNM Prediction](https://github.com/google/GNM/tree/b59175f5fb5bac72da2c0a030c780913c1c433f1/gnm/prediction) and GNM Head by Google LLC. The demo downloads [synthetic sample clips](https://github.com/google/GNM/tree/b59175f5fb5bac72da2c0a030c780913c1c433f1/gnm/prediction/fitter/sample_data) on demand. See [GNM license](assets/LICENSE-GNM.txt).
- [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) by Shiqi Yu, [MIT license](assets/LICENSE-YuNet.txt).

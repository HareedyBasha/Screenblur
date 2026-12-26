# Screen Blur

A Windows tool that helps you lower your gaze by blurring women in the apps you choose (games, browsers, video players, anything), or across your whole primary screen. It runs on your own PC and draws the blur in a click-through overlay. It can also blur a video file ahead of time, and you can tune it on examples you label yourself.

> **Status:** prototype. Detection is probabilistic, so it will miss some people and blur some it shouldn't.

**Using it:** [Setup](#setup) · [Run](#run) · [Performance modes](#performance-modes-start) · [Hotkeys](#hotkeys) · [Per-app scanning](#per-app-scanning) · [Video](#pre-blurring-a-video-video) · [Corrections](#learning-from-your-corrections)

**Improving it:** [Tuning to your labels](#tuning-to-your-own-labels) · [Recording and replaying](#recording-and-replaying) · [Settings](#settings) · [Config file](#config-file)

**How it is built:** [How it works](#how-it-works) · [Folder layout](#folder-layout) · [Known limitations](#known-limitations)

## How it works

```
frame -> person detector -> tracker -> face reading  --\
                                    -> body reading  ---> fused p(female) -> blur decision -> overlay
frame -> full-screen face scan (faces with no person box) -> face blur, extended over a body if CLIP sees one --/
```

1. **Capture:** `dxcam` reads frames through Windows Graphics Capture (its `winrt` backend). The overlay is excluded from capture, so the detector never sees its own blur. Windows normally draws a colored border around a captured screen; the program turns that off (see *Capture border* below).
2. **Person detector:** YOLOv8n finds people in the scanned area (the target apps' windows, or the whole screen).
   **Anime person detector (optional):** YOLOv8n is trained on photos and misses much flat 2D anime art, and nothing can be blurred (or flagged) that no detector boxes. A second detector trained on anime art runs on its own thread, next to YOLO, and its boxes are merged into YOLO's. YOLO's boxes are never changed; an anime box is added only when it isn't a duplicate. Everything after that is shared.
3. **Tracker:** gives each person a stable identity, so the slower stages run a few times per person, not every frame. Boxes move with scrolling content between detections. Detector blinks don't reset a person: a weak detection (between `CONF_LOW` and `CONF`) can keep an existing person alive but never creates one, a missing person is held for at least `HOLD_S` (`HOLD_ESTABLISHED_S` once seen in 8+ loops), an established person the detector just lost gets a second look in a zoomed crop around where they were (`RECOVER`), and a new box on the spot of a person who just disappeared inherits their readings, decision and flag (`GRAVE_S`).
4. **Face reading (InsightFace):** looks for a face in the head region and estimates `p(female)`. Accurate on real photos, but needs a visible face.
5. **Body reading (CLIP, or PaddleClas):** looks at the whole person (hair, clothing, build, posture) and estimates `p(female)`. Works from behind, and CLIP in particular copes with game and anime art. Optionally (`CLIP_VIEWS`, off by default) CLIP reads each crop a few ways (the crop, its mirror image, a slightly tighter crop) and averages them; the extra views are only used when the first reading is not already decisive.
6. **Fusion:** face and body evidence are averaged in log-odds, weighted by `FACE_WEIGHT` and `BODY_WEIGHT`. If you have trained the classifier (see *The classifier stage*) and turned it on, it adds a learned correction to the whole-body CLIP reading first. A confident source outweighs an unsure one, and a person seen only from behind is judged on the body alone. The body reading is weighted by how much of a body is in view: the size of the person's box relative to their face (a whole person is about 8 face heights tall, a bust about 3). A bust or a bare face counts at only `BODY_MIN_W` of the full body weight, so a body reading of a chest-up crop can't outvote a feminine face; a masked bust with no readable face is still judged on the body alone.
   **Style router:** the same CLIP embedding also answers "real photo / realistic render, or drawn (anime, cartoon)?". On drawn people the face model counts for less (it was trained on real faces and is unreliable on drawn ones), so the body reading carries more weight. A person who looks like a photo is judged exactly as before. On a scan-found drawn face, CLIP's reading of the head stands in for the missing body reading.
7. **Decision:** blur when the fused `p(female)` is clearly above `BLUR_THRESHOLD`, don't blur when it is clearly below. In between (a dead zone of `UNCERTAIN_Z` log-odds on each side) the evidence is too weak to say anything, so the previous decision stays, and a person with no decision yet follows `BLUR_UNKNOWN`. This is what stops covered, armored or otherwise uninformative people from flipping on noise.
8. **Full-screen face scan:** a separate thread scans for faces the person detector missed (close-ups, cropped heads, stylized characters). Such a face is blurred on its own (the face box, grown a little). The program also guesses an upper-body box under it from the face size, and shows CLIP the area *below the face* with a second question: not woman or man, but "is this a person's body?" (zero-shot prompts such as "a person's torso wearing clothes" against "a game user interface", "an empty background", and so on). If CLIP says it is a body, the blur extends over the whole guessed box, whatever its gender rating, since the face already passed. If it isn't a body, only the face stays blurred, so text or scenery under a face isn't blurred for nothing. The body reading can extend the blur but never cancels a face-based decision. A scan-found face also consults the feedback memory and the gear question using a crop of the head (the same crop a flag is saved from), so flagging one affects later detections of the same character, and a helmeted, masked or armored head pulls the decision toward not blurring.
9. **Overlay:** a transparent, always-on-top, click-through window draws the blurred patches.

## Why face and body are fused

Face models are strong on real photographs but need a visible face, and they were trained on real faces, so 3D game faces are out of their depth. Body-only models are usually weaker on real photos, but they work from behind and see clothing and build. Neither is reliable alone for game characters, so the evidence is combined, and CLIP (trained on web-scale images including games and anime) is the recommended body stage. Everything is tunable: raise `BODY_WEIGHT` if bodies prove more reliable in your games, or lower `BLUR_THRESHOLD` to blur more when unsure.

## Body sections

The whole-body reading looks at the person's whole box at once, so a woman in a helmet-and-boots outfit or a bust with a mask dilutes the one part that says the most. **Body sections** read parts of the body separately, each with its own weight: **chest, stomach, waist, thigh and knee-down**. All five weights are 0 by default (not used, no cost); `tune` finds which ones are worth something on your labels.

- **Placement.** The sections are placed from the face: below the chin, in face heights (`BODY_SECTION_EDGES`, default `0.3,1.8,2.8,3.8,5.6,8.5` for chest, stomach, waist, thigh, knee-down). A bust box therefore only reaches the chest, a waist-up box reaches chest to thigh, a full body all five. A section counts for its weight times how much of its band is inside the box, and is skipped if less than `SECTION_MIN_COV` (35%) is. The face only places the sections (`SECTION_FACE_CONF`, 0.30, looser than the face whose gender counts), so a section is available whenever a face was found in the head area, whether or not that face reading is trusted.
- **Weights.** The face counts 1.0, the whole-body reading `BODY_WEIGHT` (times the bust discount `BODY_MIN_W`), and each section `BODY_W_CHEST`, `BODY_W_STOMACH`, `BODY_W_WAIST`, `BODY_W_THIGH`, `BODY_W_KNEE` times its coverage. They are averaged in log-odds like everything else. So a chest weight of 1.5 lets a clear chest reading count 1.5 times as much as the face even in a bust, where the whole-body reading counts only 0.2 of `BODY_WEIGHT`.
- **Cost.** Each section in use is one more CLIP pass per body check (and the tuner reads them all once, when it prepares your crops, so the first `tune` run after this is slower). The tuner therefore keeps a section only if it adds at least 1 point of match rate (`--section-tol`). With CLIP on the GPU (`CLIP_DEVICE`) the cost mostly disappears.
- **The reading.** A section crop is judged with the same woman / man prompts, gear correction and `CLIP_SCALE` as the whole body. Those prompts were made for whole people, so a lone section can read weakly; the weights exist to let your labels decide how much to trust each part. The debug view shows each section's reading (`chest 0.82 ...`) next to the person.
- **Limits.** The placement assumes an upright figure with the head at the top of the box: a lying, bent or strongly side-on person gets the bands in the wrong place. A person with no readable face gets no sections (only the whole-body reading). The band edges can be edited in the config file if your games draw people with different proportions (a chibi has a much bigger head), but the tuner doesn't tune them.

## Setup

Requirements: Windows 10 version 2004 or later, Python 3.12 to 3.14 (not 3.14.1; tick "Add to PATH" when installing), and a DirectX 12 GPU for DirectML (it also runs on CPU, slower). Microsoft C++ Build Tools may be needed for `insightface`.

Double-click **`setup.bat`**, or run `python -m screenblur setup` in this folder. It installs the package versions listed in `requirements.txt` (changing other installed versions to match, so use a separate Python environment if other projects share them), fixes the CPU-only `onnxruntime` overwriting `onnxruntime-directml`, builds the CLIP files, offers the anime detector, and helps you pick the person detector size. It is safe to run again at any time (`--check` only reports).

**Detector size.** Put 1 to 6 screenshots of a situation that is hard for the detector in `data\benchmark_images\`. Setup times each size on them and recommends the smallest one that finds at least 95% of the people the biggest finds, within 30 ms. Annotated pictures go to `data\bench_out\`.

**PaddleClas fallback (optional).** Used only if CLIP isn't available and `models\person_attribute.onnx` exists.

On first run InsightFace downloads its `buffalo_s` models into your user folder, so you need internet once.

## Folder layout

```
setup.bat  start.bat   double-click these
requirements.txt       the package versions setup installs
screenblur/            the code
  settings.py          every setting and the config file
  paths.py             every folder and data file
  core/                tracking, evidence and the blur decision (no Windows, no models)
  models/              loading and running each model
  live/                capture, windows, overlay, hotkeys, pipeline
  offline/             replay and video
  tuning/              collect, label, tune and its classifier stage, reports
  install/             setup, performance modes, model downloads and exports
  bench/               benchmarks
tests/                 python -m unittest discover tests
models/                model files (created by setup)
user/                  config, modes, target apps, flags
data/                  recordings, dataset, benchmark pictures
```

`python -m screenblur help` lists the commands, and `-h` after one shows its options. Run them from the project folder.

| Command | What it does |
|---|---|
| `setup` | install and check everything |
| `start` | pick a performance mode and run (the default command) |
| `run` | run with your config as it is |
| `video` | blur a video file |
| `replay` | replay a recording and report flicker |
| `collect`, `label`, `tune` | tune to your own labels |
| `eval-style` | measure what the style router changes |
| `bench-detector`, `bench-clip` | time the models |
| `build-clip` | rebuild the CLIP files after editing prompts |
| `get-anime-model` | download the anime detector |
| `migrate` | move files from the old single-folder version |

One extra report has no short name: `python -m screenblur.tuning.face_size` compares the face model and CLIP by face size, on your labels.

### Moving from the old single-folder version

```
python -m screenblur migrate "C:\path\to\old folder" --dry-run
python -m screenblur migrate "C:\path\to\old folder"
python -m screenblur setup
```

It moves models, settings, flags, recordings and datasets; it never overwrites or deletes. Old `blur_*.bat` shortcuts must be made again (`python -m screenblur start --make-bats`).

## Run

```
python -m screenblur start
```

This starts the program in the performance mode you pick (see *Performance modes*). `python -m screenblur run` starts it directly, with the built-in settings and your `user\config.json`.

Press **Ctrl+C** in the console to quit. The overlay disappears immediately and the process ends. Pressing it may take up to a tenth of a second to register.

If no body model is found, the program prints a warning: people whose face isn't visible then stay "unknown" and follow `BLUR_UNKNOWN`.

## Choosing the detector

```
python -m screenblur detector yolo26n     # try it
python -m screenblur detector yolov8n     # go back
```

The command exports the model at your size, times it against the current one on `PERSON_DEVICE`, and switches only if it is no more than 5 % slower (`--force` overrides). On COCO, Ultralytics lists YOLO26n at 40.9 mAP with 5.4 billion operations against 37.3 and 8.7 for YOLOv8n; how much that buys on your games is something only your recordings can show (`replay` with `--set MODEL=...`). The choice is kept in `user\detector.txt`; the modes and video mode follow it. Scores are on much the same scale, so a tuned `CONF` carries over.

## Performance modes (start)

Instead of editing settings, start the program through `start` and pick how hard it should work:

```
python -m screenblur start                 menu (Enter = the mode you used last time)
python -m screenblur start turbo           start straight in a mode (a name, a number, or the start of a name: perf)
python -m screenblur start --list          show every mode and exactly what it changes
python -m screenblur start --make-bats     write blur_<mode>.bat files to double-click or pin
python -m screenblur start performance --base user\config.tuned.json    start from another settings file
python -m screenblur start turbo --dry-run                           write config.active.json, show the command, don't start
```

Anything after the mode that `start` doesn't know is passed on to the program (for example `--list-windows`). `python -m screenblur run` still works on its own, with your normal config.

| Mode | Detector | On the GPU | For |
|---|---|---|---|
| **Turbo** | about 1.5x your default | person detector, CLIP, anime detector | light games, video, browsing; tightest intervals, most second looks |
| **Balanced** | your default | person detector | the built-in settings and your config |
| **Performance** | about 0.45x your default | person detector | GPU-heavy games: anime detector and face scan run less often, still frames skipped more |
| **No-GPU** | about 0.25x your default, on the CPU | nothing | games that are GPU-bound but not CPU-bound: costs CPU instead |

- **Sizes are relative to your default.** The default detector size is the one you chose in setup. A mode asks for a detector with a certain amount of work compared with it (`yolo_scale`) and takes the nearest of the known sizes, so with a 736x1312 default Turbo uses 896x1600 and Performance 480x864, and with 288x512 they use 384x672 and 224x384. A size that isn't exported yet is exported on first use.
- **Your settings stay in effect.** `user\config.json` (for example from `tune`) is loaded first, the mode's settings go on top, and the result is written to `user\config.active.json`, which the program starts with. Your own files are never changed, and a note is printed when a mode overrides a value your config sets.
- **Switching needs a restart.** Models move between GPU and CPU only when they load, so a mode can't change while the program runs: press Ctrl+C and start again with another mode (start-up takes a few seconds).
- **Editing the modes.** `user\profiles.json` (created on first run) holds them. Use any setting name from the tables below; `"yolo_scale"` sets the detector relative to your default, `"yolo": "HxW"` pins an exact size, neither keeps `models\yolov8n.onnx` as it is. Add your own modes freely. Delete a built-in mode and it comes back; delete the file to reset all. A file from an older version is updated and kept as `profiles.json.bak`.
- **Not available per mode:** `ANIME_IMGSZ` (it isn't a setting a config file can change), so the anime detector can only be slowed down or moved to the CPU.
- **Finding your own balance:** which models deserve the GPU depends on whether your game is limited by the GPU or the CPU (Task Manager while playing). The `MODELS` timing table (`TIMING = True`) shows what each model costs.

## Pre-blurring a video (video)

```
python -m screenblur video movie.mp4                       asks which mode (Enter = the one you used last)
python -m screenblur video movie.mp4 --mode standard       -> movie_blurred.mp4 and movie_blurred_analysis\
python -m screenblur video movie.mp4 --limit 60            only the first minute: to try a mode and see its speed
python -m screenblur video movie.mp4 --clear-track 7 --blur-track 12     fix mistakes, then it renders again in minutes
```

Live, every decision has to be made in a tenth of a second while your game runs, and you can correct it with F9 and the flag keys. An exported video has neither, so the work is split in two: a slow analysis whose thoroughness you choose, and a fast second pass that makes the final decisions with the whole video known. The second pass costs almost nothing and gives most of the improvement over live; the expensive part of the analysis has sharply diminishing returns, which is why there are modes.

**Modes** (sizes are relative to your default detector size from setup; the menu shows the speed each mode reached on your PC the last time):

| Mode | Detector | Checks | Other |
|---|---|---|---|
| **Draft** | YOLOv8n, 0.45x your default | live schedule, stretched to 2.5 s once stable | CLIP one way, cheap face scan (480), still frames skipped. Faster than live. |
| **Balanced** | your live detector and size | your live settings | the same as the live program; what it adds is the second pass below |
| **Standard** | YOLOv8s, 1.0x | every 0.25 s | all models on the GPU, anime detector every 0.1 s, face scan at 640 every 0.1 s |
| **High** | YOLOv8m, 1.5x | every 0.15 s | CLIP two ways, face scan at 960 on every frame, no frame skipping |
| **Max** | YOLOv8m at the video's own size | every 0.1 s | CLIP three ways, anime detector at up to 1920, face scan at 1280 on every frame, up to 10 second looks |

Whatever the mode, your `user\config.json` (for example from `tune`), your flags in `user\feedback\` and your tuned weights still apply, and each mode's detector is exported on first use into `models\sizes\`. At the end of an analysis it prints where the time went (detector, anime detector, face scan, face and CLIP checks) so you can see what a mode is paying for; `--detector`, `--yolo`, `--read-interval` and `--scan-size` override single items of a mode. For every person the analysis records the box and the evidence in every frame, and saves that in `<output>_analysis\` (`analysis.json.gz`, a picture of each person, `review.html`). The saved analysis is reused only when the mode and settings are the same.

**2. Decide and render (fast, no models).** With the whole video known, each person gets one consistent decision from all their evidence:

- the blur starts on the person's first frame, with no wait for a first reading;
- the evidence is smoothed over time (`--smooth-s`) and shifted by the lag of the reading window, so a decision follows what the person is and doesn't flip on single frames; changes shorter than `--min-seg-s` are removed;
- gaps are interpolated while the detector had lost someone, a blurred person lost and found again under a new identity is bridged (`--bridge-s`), blur starts `--lead-s` early and ends `--tail-s` late;
- each box covers its neighbouring frames (`--box-union`), so movement and jitter stay covered;
- detections shorter than `--min-track-s` that never looked like a woman are dropped.

The video is written with ffmpeg (x264 at CRF 14, preset slow; `--encoder nvenc` for the GPU) and the original audio. Without ffmpeg you get a silent video encoded by OpenCV (setup tells you whether ffmpeg is installed).

**Correcting mistakes.** You can't flag anything in an exported video, so open `<output>_analysis\review.html`: one picture per person with the decision, and the doubtful ones first (a margin near 0 means the evidence was close to the threshold; positive means woman). To change someone, run the same command again with `--blur-track N` or `--clear-track N` (several: `3,7,12`). The saved analysis is reused, so that takes a render, not another analysis. The deciding and box options can be changed the same way; `--reanalyze` starts over. Flags you made live in `user\feedback\` also improve the next analysis.

**Limits.** A constant frame rate is assumed. The analysis is saved only when it finishes (a crash loses it). `--limit 60` analyses and renders only the first minute: the same quality per frame, a shorter video, a quick way to try a mode and read its speed (a full run afterwards analyses again). A person the detector never sees can't be blurred; a larger `--yolo` size or `--detector yolov8x` finds more, at a cost. Streaming or copy-protected video can't be read at all. The `--detector` models other than `yolov8n` are checked at load (output must be the YOLOv8 layout); if the check fails the program uses `yolov8n.onnx` as it is and says so.

## Capture border

Windows Graphics Capture makes Windows draw a thin colored border (about 2 px on a scaled display) around the monitor being captured. It is not part of the overlay window, so window-style tweaks don't remove it. The program turns it off in `screenblur\live\pipeline.py`, before `dxcam` is imported:

```python
import os
os.environ["DXCAM_WINRT_BORDER_REQUIRED"] = "0"
```

This only works on recent Windows 11 builds. On an older build `dxcam` prints `Failed to set session is_border_required` and the border stays. In that case, switch (in the same file) `dxcam.create(output_color="RGB", backend="winrt")` to `backend="dxgi"` (Desktop Duplication, no border). The two backends can behave differently with some fullscreen or HDR content, so test your games. 

The mouse cursor is also left out of the captured frames, with `os.environ["DXCAM_WINRT_CURSOR_CAPTURE"] = "0"` in the same place. Otherwise the cursor you hover with to flag someone would appear in the crops the models see, in the saved `user\feedback\` pictures, and in the blur patches. The cursor position used for flagging is read from Windows directly, so flagging still works. Remove the line if you want the cursor captured again.

## Per-app scanning

List the apps to scan in `user\target_apps.txt` (created on first run), one `.exe` per line:

```
chrome.exe
vlc.exe
```

- **Finding names:** `python -m screenblur run --list-windows` prints visible windows with their `.exe` names. Note that Steam's interface is usually `steamwebhelper.exe`, and some games run under a different process than the launcher.
- **Live edits:** the file is re-read while the program runs.
- **Empty list:** the whole screen is scanned.
- **App closed or minimized:** nothing is scanned or blurred.
- **One window:** only its rectangle is cropped and scanned. It doesn't have to be fullscreen.
- **Several windows:** `TARGET_MODE = "auto"` uses one combined box when it's at most `UNION_MAX_RATIO` (1.5x) the windows' total area, or when there are more than `MAX_SEPARATE` (4) windows. Otherwise it scans each window separately. In the combined box, detections outside the windows are dropped, so other apps are never blurred.
- The face scan, motion estimate and scene-cut detector all respect the same areas.

## Labels and stability

- **Re-checking:** nothing is final. Settled people are re-checked periodically and old readings roll out of a window of 8.
- **Conflict reset:** if repeated face readings sharply disagree with a person's average (two people crossing paths and swapping IDs, say), the old readings are replaced. One odd reading never flips a label.
- **Scene cuts:** a drastic change inside the scanned area (a video cut, a level load) clears all tracks, and the memory of recently vanished ones, so a new person can't inherit an old label.
- **Blinks:** a person the detector briefly loses keeps their readings, decision and flag: held for `HOLD_S` as a track, then remembered for `GRAVE_S`, during which a new box on the same spot takes them over. Weak detections (`CONF_LOW` to `CONF`) only keep people alive, they never start one, so a borderline detector score doesn't make someone blink in and out on a still frame.
- **Second look:** when an established person is missing from a detector loop, the area around them is searched again in a crop with several times more pixels per person than the full frame. Borderline people are usually found there, and the result can only keep the same person alive.
- **Dead zone:** once someone is decided, the fused `p(female)` must move `UNCERTAIN_Z` log-odds past `BLUR_THRESHOLD` (about p 0.35 and 0.65) to change it. Evidence inside the band changes nothing. The cost: a weakly feminine reading with no face and no flag stays unblurred. Lower `UNCERTAIN_Z` if too many people are missed.
- **Why it changed:** with `DEBUG_FLIPS = True` every decision change prints the evidence behind it (`face`, `body`, `drawn`, `learned`, `pin`), so you can see what moved a person.

## Smoothness

- **Scrolling:** the dominant motion of the scanned area is estimated each frame and existing boxes are moved with it, so blur follows scrolling content between detections, tracks survive fast scrolls, and held boxes don't linger where the content used to be. It only applies when the motion is a clean shift (`MOTION_MIN_RESPONSE`), so 3D camera movement in games is left alone. Set `MOTION_COMP = False` to turn it off.
- **Scroll prediction:** the blur you see is built from a frame captured a few tens of milliseconds earlier, so on its own it would land behind scrolling content. The detector loop measures the scroll speed (px/s), and the overlay moves each patch ahead by `speed x (age of the frame + MOTION_LEAD_EXTRA_MS)`, re-positioning it every `MOTION_REPAINT_MS` between detector updates so it moves at display rate instead of 30 fps. Speed fades out within a few frames when the scroll stops or isn't a clean shift. Tuning: if the blur trails the content while scrolling, raise `MOTION_LEAD_EXTRA_MS`; if it runs ahead, lower it. `MOTION_PREDICT = False` turns it off.
- **Repaint cost:** the overlay repaints only the rectangles that changed, and skips updates when there is nothing to draw.
- **Measuring:** with `TIMING = True` the console prints timing tables every `TIMING_EVERY_S` seconds: each stage of the frame path (ms per frame and share), the face / body / scan / anime models and any wait for the GPU lock, how long a new person took from first detection to the blur decision, and the delay from captured frame to painted blur. `tune` prints the time per crop (read, face, CLIP) and per search stage.

## Keeping the delay low

The first reading of a new person and a flag both need CPU, and the anime detector, face scan, face workers and CLIP all share it with your game. What keeps that cheap:

- **No busy-waiting:** idle ONNX Runtime threads don't spin (`session.intra_op.allow_spinning = 0`), so ten-odd model threads don't eat the cores while waiting.
- **Anime detector only when useful:** it runs at `ANIME_INTERVAL_S` while it is finding people YOLO misses or someone on screen looks drawn, otherwise at `ANIME_IDLE_INTERVAL_S`. In a realistic game that cuts its load by about two thirds. If it is still too heavy, try `ANIME_DEVICE = "gpu"` (a small model on DirectML) and compare the `anime detector: ... ms avg` line.
- **CLIP on the GPU:** `python -m screenblur bench-clip` times CLIP on the CPU and on DirectML, one reading at a time and with several threads at once, and checks that both give the same answer. If the GPU is clearly faster, set `CLIP_DEVICE = "gpu"`. It is the heaviest CPU model, so this often frees the most CPU for the game. Test in a game: it costs GPU time. `FACE_DEVICE = "gpu"` does the same for the face models.
- **Extra views are optional:** if you turn `CLIP_VIEWS` on, it adds 1-2 more CLIP passes for ambiguous people (`CLIP_VIEWS_MARGIN` skips it for clear ones). If delays grow, set it back to `1` or move CLIP to the GPU.
- **Identical pictures aren't re-read:** a still frame is not re-detected by the anime detector or the face scan, and a face or body crop that hasn't changed isn't sent through InsightFace or CLIP again.
- **New people first:** a person with no reading yet is always served before re-checks of people already decided, and people found only by the anime detector come last.
- **Flags act before they are saved:** the pin takes effect right after CLIP embeds the crop; writing the picture and the memory to disk happens after.
- **Measuring it:** with `DEBUG_FLIPS = True`, the first few new people print `new person decided N ms after it appeared`, and each flag prints `embed N ms, save N ms`. If `embed` is large, the CPU is overloaded: lower `FACE_WORKERS`, `SCAN_THREADS` or `ANIME_THREADS`, or raise `SCAN_INTERVAL_S`.

## Threading

- **Capture:** dxcam's own thread, keeping only the newest frame.
- **Anime detector (optional):** runs the anime person detector on the newest frame as often as `ANIME_INTERVAL_S` allows, and leaves its boxes for the detector thread to merge. Boxes are moved along with any scrolling that happened since their frame, so nothing slow runs on the latency path.
- **Window watcher:** finds the target apps' windows about 5 times a second.
- **Detector thread:** person detection, tracking, motion and blur patches. This is the latency path, and nothing slow runs on it.
- **Workers (CPU):** face and body readings, whichever is most overdue first. This includes body-presence checks of the area under likely-female scan-found faces.
- **Scan thread (CPU):** the full-screen face scan.
- **Main thread:** paints the newest patches and nothing else.

- **DirectML calls take turns.** DirectML allows only one thread inside `Run` per session, and some `onnxruntime-directml` versions stall or crash when several threads run different sessions on one adapter at once. Every GPU session (person detector, anime detector, CLIP, face models) is therefore wrapped in `LockedSession`, which takes one shared lock around each call. With only the detector on the GPU nothing changes; with several models on the GPU (Turbo mode) they take turns, which is also how the GPU would run them.

Threads are used instead of processes because `onnxruntime` and OpenCV release Python's GIL while computing, and copying full-screen frames between processes would cost more than it saves.

## Settings

All settings are constants in `screenblur\settings.py`. Change them in `user\config.json` (see *Config file*) instead of editing the code.

**Blur decision**

| Setting | Default | Effect |
|---|---|---|
| `BLUR_THRESHOLD` | `0.50` | Blur when fused `p(female)` is at least this. **Lower blurs more when unsure** (more men blurred, fewer misses). Raise it for fewer false blurs. |
| `PERSON_GATE_MIN` / `_LO` / `_HI` | `1.0` / `0.30` / `0.70` | The person gate: CLIP also asks "is this a person at all?" (needs `build-clip`). The less a crop looks like one (between `LO` and `HI`), the more all its face and body evidence is shrunk toward "no information", down to this share. `1.0` = off, which is the default; `tune` decides from your labeled text, cars and UI squares. |
| `PART_VETO` | `0.80` | The person detector also counts a lone hand, arm or foot as a person. A box with no face that CLIP rates above this as only a body part is never blurred; a blur flag beats it. Lower rejects more (and may clear people seen from behind); `0` = off. `tune` searches 0.30 to 1.0 (1.0 rejects nothing), using your labels: hand crops labeled `N` against people. A value of 0 is left alone. Needs `build-clip`. |
| `PERSON_VETO` | `0.0` | The learned *person check* (see *The person check*): a box it rates below this is never blurred. A blur flag beats it. `0` = off; `tune` chooses it. |
| `SECOND_FACE_SHARE` | `0.5` | One box can hold two people: a face with at least this share of the largest face's area that reads clearly female counts instead. `1.0` = largest face only. Tuned by `tune`. |
| `UNBLUR_EXTRA_Z` | `0.4` | Extra log-odds needed to clear someone who is already blurred, so a turned back or one bad frame doesn't un-blur a woman. `0` = same as the dead zone. |
| `UNCERTAIN_Z_FACE` | `0.2` | The dead zone for people who have a face reading. A face is real evidence even when weak, so it needs a much smaller push than a body-only reading to decide. |
| `UNCERTAIN_Z` | `0.6` | Dead zone, in log-odds, on each side of `BLUR_THRESHOLD`. Inside it the previous decision stays (new people follow `BLUR_UNKNOWN`). **Raise it** if armored or covered people still flip; lower it if real women are missed. `0` turns it off. |
| `CLIP_CLASSIFIER` | `False` | Add the correction `tune` learned from your labels (`user\classifier.npz`) to the whole-body CLIP reading. `tune` writes this into `config.tuned.json`. |
| `HYSTERESIS` | `0.05` | Only used for whether a scan-found face's blur extends over the body. Person decisions use `UNCERTAIN_Z`. |
| `DEBUG_FLIPS` | `True` | Print every decision change with the evidence behind it. |
| `FACE_WEIGHT` / `BODY_WEIGHT` | `1.0` / `1.0` | How much the face and the whole-body reading count. Only their ratio matters (the evidence is a weighted average), so `FACE_WEIGHT` is the fixed unit and `tune` tunes `BODY_WEIGHT`: 1.0 = equal, 0.92 = the face counts about 9% more. These are the *base* weights: for a drawn character the face counts less (`STYLE_FACE_CUT`), for a bust the body counts less (`BODY_MIN_W`), and body sections and the person gate come on top, so 1 : 1 is the real ratio only for a realistic full-body figure. |
| `BODY_VIS_BUST` / `BODY_VIS_FULL` | `3.0` / `6.0` | Box size divided by face height. At or below the first (a bust or a face) the body reading counts least; at or above the second (about knees up) it counts fully; in between it ramps up. |
| `BODY_W_CHEST` / `_STOMACH` / `_WAIST` / `_THIGH` / `_KNEE` | `0.0` each | The weight of each body section's own CLIP reading (see *Body sections*). `0` = the section is not read at all. A face counts 1.0. |
| `BODY_SECTION_EDGES` | `"0.3,1.8,2.8,3.8,5.6,8.5"` | Where the sections lie: band edges below the chin, in face heights (chest, stomach, waist, thigh, knee-down). |
| `SECTION_FACE_CONF` / `SECTION_MIN_COV` / `SECTION_PAD` | `0.30` / `0.35` / `0.25` | A face this sure places the sections; a section needs this much of its band inside the box; context added above and below each band, in face heights. |
| `BODY_MIN_W` | `0.20` | The share of `BODY_WEIGHT` a body reading keeps when almost no body is in view. Raise it if busts of women are missed because their chest reads male less than it should; lower it if body readings of busts still overrule faces. `1.0` turns the weighting off. |
| `BLUR_UNKNOWN` | `False` | Blur people with no reading of any kind yet. |
| `CONF` | `0.30` | Person detector threshold for *starting* a person. Lower finds more game characters, with more false boxes. |
| `CONF_LOW` | `0.15` | Detections between this and `CONF` can only keep an existing person alive. Raise toward `CONF` if ghost boxes linger. |
| `PAD` | `0.08` | Extra margin around each blur box. |
| `BLUR_SHORT_SIDE` | `32` | Blur strength: the patch is shrunk to about this many pixels on its short side. Lower is stronger. |
| `HOLD` / `HOLD_S` | `4` / `0.6` | A vanished person stays blurred for at least this many detector loops and this many seconds. |
| `HOLD_ESTABLISHED_S` | `1.5` | Hold time for a person seen in 8 or more loops. |
| `RECOVER` / `RECOVER_MAX` | `True` / `2` | Second look in a zoomed crop for people the detector just lost; at most this many per loop. Costs one extra small detector run per lost person. |
| `BODY_SKIP_DIFF` | `2.0` | A face or body crop that differs from the last read one by less than this (0-255, 12x12 thumbnail) is not read again. Raise it to save more CPU, lower it to re-read more often. |
| `GRAVE_S` | `3.0` | A person who disappeared is remembered this long: a new box on the same spot inherits their readings, decision and flag. |

**Hardware**

| Setting | Default | Effect |
|---|---|---|
| `PERSON_DEVICE` | `"gpu"` | `"gpu"` (DirectML) or `"cpu"` for the person detector. Benchmark both. |
| `GPU_ID` | `0` | DirectML adapter index (0 = Windows' default adapter, usually the one driving the primary display). With an integrated and a dedicated GPU, test the others with `python -m screenblur bench-detector --bench --gpu-ids 0 1` and check Task Manager to see which GPU is busy. The start-up line `person detector: DmlExecutionProvider (adapter N)` shows what was actually used. |
| `FACE_DEVICE` | `"cpu"` | Where the face models run. CPU keeps the GPU free for games. |
| `PERSON_THREADS` | `6` | CPU threads for the person detector (only with `"cpu"`). |
| `FACE_WORKERS` / `FACE_THREADS` | `2` / `3` | Worker threads, and CPU threads per worker's face models. |
| `CLIP_THREADS` | `3` | CPU threads for the CLIP model. |
| `SCAN_THREADS` | `4` | CPU threads for the scan models. |

**Face stage**

| Setting | Default | Effect |
|---|---|---|
| `FACE_CONF` | `0.50` | Minimum face detection score. |
| `MIN_FACE_PX` | `24` | Ignore faces smaller than this. |
| `HEAD_FRACTION` | `0.45` | Top part of a person box searched for a face. |
| `VOTES_NEEDED` | `3` | Readings before a person counts as settled. |
| `WINDOW` | `8` | Recent readings kept per person. |
| `RECHECK_UNKNOWN_S` / `RECHECK_VOTING_S` / `RECHECK_STABLE_S` | `0.20` / `0.10` / `1.50` | Seconds between face checks: no face yet, collecting first readings, settled. |
| `CONFLICT_DELTA` / `CONFLICT_COUNT` | `0.60` / `2` | A reading this far from the average is a conflict; this many in a row replace the old average. |

**Body stage**

| Setting | Default | Effect |
|---|---|---|
| `CLIP_IMAGE_MODEL` / `CLIP_PROMPTS` / `BODY_MODEL` | files in `models\` | Paths of the CLIP image model, its prompts and the PaddleClas fallback. |
| `BODY_BACKEND` | `"auto"` | `"auto"` (CLIP if its files exist, else Paddle), `"clip"`, `"paddle"` or `"off"`. |
| `CLIP_DEVICE` | `"cpu"` | `"cpu"` or `"gpu"` (DirectML) for the CLIP model. The GPU frees the CPU for your game but uses GPU time. Pick with `python -m screenblur bench-clip`, then check your FPS in a game. |
| `CLIP_VIEWS` | `1` | How many views CLIP averages per reading: `1` = the crop only (off), `2` = + mirrored, `3` = + a slightly tighter crop. More views steady the readings of ambiguous people at 2-3x the CLIP cost for those people. Off by default because readings are already averaged over time; turn it on only if `python -m screenblur replay <folder> --sweep CLIP_VIEWS=1,2,3` shows fewer flips on your own recordings. Flag pictures are read again once after you change it. |
| `CLIP_VIEWS_MARGIN` | `3.0` | The extra views are skipped when the first view is already this decisive (the woman-vs-man logit gap). Lower: fewer people get the extra views (faster); `0`: everyone does. |
| `CLIP_SCALE` | `100.0` | CLIP's logit scale. Higher gives more decisive probabilities. |
| `BODY_FAST_S` / `BODY_STABLE_S` | `0.15` / `1.00` | Seconds between body readings: first few, then afterwards. |
| `BODY_MIN_PX` | `64` | Skip people shorter than this on screen. |
| `BODY_THREADS` / `BODY_GENDER_INDEX` | `2` / `22` | Paddle backend only. Don't change the index unless you swap models. |

**Anime person detector**

| Setting | Default | Effect |
|---|---|---|
| `ANIME_DETECTOR` | `True` | Turn it on or off. Needs `models\anime_person.onnx` (see Setup); without the file nothing changes. |
| `ANIME_MODEL` | `models\anime_person.onnx` | Path to the model. |
| `ANIME_CONF` | `0.30` | Its detection threshold, separate from `CONF`. **Lower finds more anime, with more false boxes.** |
| `ANIME_IMGSZ` | `(640, 352)` | Input size (width, height), multiples of 32, used when the model accepts any size (a fixed-size model keeps its own). A 16:9 screen fits 640x352. Larger sees smaller characters, at a cost in speed, for example `(960, 544)`. |
| `ANIME_DEVICE` / `ANIME_THREADS` | `"cpu"` / `2` | Where it runs, and CPU threads. It shares the CPU with the face, body and scan threads, so the `n` model is a good start. |
| `ANIME_INTERVAL_S` | `0.10` | Minimum seconds between its runs while it is useful. Raise to save CPU: new characters then appear a little later, and detections follow scrolling in between. |
| `ANIME_CONF_LOW` | `0.15` | Anime detections between this and `ANIME_CONF` only keep an existing person alive, never create one (same idea as `CONF_LOW`). |
| `ANIME_IDLE_INTERVAL_S` / `ANIME_IDLE_AFTER_S` | `0.35` / `3.0` | While it found nobody YOLO had nothing near for `ANIME_IDLE_AFTER_S` seconds, and nobody on screen looks drawn, it runs this slowly instead. It speeds up again the moment either changes. |
| `STILL_DIFF` / `STILL_MAX_S` | `1.5` / `0.8` | The anime detector and the face scan skip a picture that hardly differs from the last one they processed (mean 0-255 on a 64x36 thumbnail), but never for longer than `STILL_MAX_S`. Set `STILL_DIFF = 0` to turn this off. |
| `ANIME_IOU` | `0.50` | Overlap above which the anime detector merges two of its own boxes. |
| `ANIME_MAX_AGE_S` | `0.60` | Its boxes older than this are ignored. |
| `ANIME_DUP_IOU` / `ANIME_DUP_INSIDE` | `0.40` / `0.80` | An anime box is dropped as a duplicate of a YOLO box when it overlaps that much, or lies that much inside it. |

**Style router**

| Setting | Default | Effect |
|---|---|---|
| `STYLE_ROUTER` | `True` | Turn the style router on or off. Needs `python -m screenblur build-clip`; without the prompts nothing changes. |
| `STYLE_MIN_P` | `0.60` | A person with p(drawn) below this is treated as a photo: behaviour exactly as before. **Raise it** if real photos or realistic game characters get affected; lower it if drawn characters aren't recognised as drawn. |
| `STYLE_FULL_P` | `0.90` | At this p(drawn) and above the full effect applies; in between it grows gradually. |
| `STYLE_FACE_CUT` | `0.85` | Share of `FACE_WEIGHT` removed on drawn people at full effect. `1.0` would ignore the face model there. It only matters when a body (or head) reading exists: a drawn person with only a face reading is judged on it as before. |
| `STYLE_HEAD_READING` | `True` | Scan-found faces have no body box. On drawn heads, CLIP's woman/man reading of the head is used as the body reading. |

**Full-screen face scan**

| Setting | Default | Effect |
|---|---|---|
| `SCAN_ENABLED` | `True` | Turn the scan on or off. |
| `SCAN_DET_SIZE` | `640` | Face detector input size for the scan. |
| `SCAN_INTERVAL_S` | `0.15` | Minimum seconds between scans. |
| `SCAN_MIN_FACE_PX` | `40` | Ignore faces smaller than this in the scan. |
| `SCAN_BODY_ESTIMATE` | `True` | Allow the blur to extend down over a guessed body under a scan-found face (only when a body is found there, see `SCAN_BODY_PRESENT_P`). `False` blurs only the face area, grown by `SCAN_EXPAND`. |
| `SCAN_FACE_GROW` | `1.6` | A scan-found face is blurred on its own: the face box grown by this factor, to cover hair and chin. |
| `SCAN_BODY_PRESENT_P` | `0.50` | The blur extends over the body when CLIP's "is it a body" reading for the area under the face is at least this. The gender rating doesn't matter. **Lower extends more often, higher less often.** Needs `build-clip`. |
| `SCAN_BODY_MIN_P` | `0.50` | Fallback when the body-presence prompts are missing (or with the Paddle body stage): extend only if the guessed body reads at least this feminine. |
| `SCAN_BODY_WIDTH` / `SCAN_BODY_DEPTH` | `3.2` / `4.5` | Size of the guessed body: width in face widths, and bottom edge in face heights below the top of the face. Lower the depth for less blur under the face. |
| `SCAN_EXPAND` | `2.2` | Face box growth when `SCAN_BODY_ESTIMATE` is off. |
| `GEAR_CLASS` | `True` | CLIP also asks "is this someone in a helmet / mask / combat gear?" for every body reading. The more a crop looks like that, the less its "female" reading counts. Needs the gear prompts (`python -m screenblur build-clip`). |
| `GEAR_BIAS` | `0.0` | Logit shift for that question. Negative: gear has to be more obvious before it counts (try `-3` if ordinary people start getting missed). Positive: it counts sooner. |
| `FACE_TRACK_TTL_S` | `1.20` | How long a scan-found face stays blurred after it was last seen. |

**Per-app scanning, motion and scene cuts**

| Setting | Default | Effect |
|---|---|---|
| `TARGET_APPS_FILE` | `user\target_apps.txt` | The `.exe` list. Empty means the whole screen. |
| `FEEDBACK_DIR` | `user\feedback` | Where flags are kept. |
| `TARGET_MODE` / `UNION_MAX_RATIO` / `MAX_SEPARATE` | `"auto"` / `1.5` / `4` | How several windows are scanned (see above). |
| `WINDOW_POLL_S` / `MIN_WINDOW_PX` | `0.20` / `120` | How often windows are looked up; windows smaller than this are ignored. |
| `MOTION_COMP` | `True` | Move boxes with scrolling content. |
| `MOTION_SCALE` / `MOTION_MIN_RESPONSE` | `4` / `0.30` | Motion is estimated on a picture this many times smaller; how clean the motion must look to be used. |
| `SCENE_CUT_THRESHOLD` | `45` | Mean pixel change that counts as a scene cut. |
| `MOTION_PREDICT` | `True` | Move the drawn blur ahead by scroll speed x delay (see Smoothness). |
| `MOTION_LEAD_EXTRA_MS` / `MOTION_MAX_LEAD_MS` | `10` / `80` | Extra delay assumed beyond the frame's age; cap on how far ahead the blur may be moved. |
| `MOTION_REPAINT_MS` | `8` | How often the overlay re-positions the blur between detector updates. |
| `TIMING` / `DEBUG_RAW` | `True` / `True` | Print timings, and the first few raw model outputs. |
| `DEBUG_VIEW_LEGEND` | `True` | Show the key to the colours and tags under the debug panel. |
| `DEBUG_VIEW_RAW` | `True` | In the debug view, also outline every raw detection. |
| `RECORD_DIR` / `RECORD_MAX_S` / `RECORD_JPEG_QUALITY` | `data\recordings` / `20.0` / `95` | Where recordings go, when a recording stops by itself, and how strongly frames are compressed. |

## Checking the style router

`eval-style` runs the face model, CLIP and the fusion on your own labeled pictures, once with the style router off and once on, and prints misses and false blurs for each group. Layout:

```
data/eval/photo/female/  data/eval/photo/male/    real photos and realistic game characters
data/eval/anime/female/  data/eval/anime/male/    anime, cartoon and other drawn characters
```

Use tight crops of one person, like the pictures the flag hotkeys save in `user\feedback\`. In the `photo` group the line `changed decision` should be about 0: that is the proof the router costs real-photo detection nothing. In the drawn group, misses and false blurs should go down. With `DEBUG_RAW = True`, the program also prints the first few `clip style: p(drawn) = ...` values at start-up, which helps to pick `STYLE_MIN_P`.

## Debug view

Press `DEBUG_VIEW_KEY` (ctrl+alt+d) to draw what the pipeline thinks, on the overlay. The overlay is excluded from capture, so it never affects detection.

- **Solid box, one per person:** red = blurred, green = not blurred, grey = no decision yet. The label shows the fused `p(female)`, the average face and body readings, and tags: `HELD n` (not detected for n loops, drawn dashed), `weak` (kept alive by a weak detection or a second look), `anime` (found only by the anime detector), `scan` (a face found by the face scan), `drawn p` (the style router's reading), `chest 0.82 ...` (a body section's reading, for sections with a weight), `flag +10` (pinned by a hotkey flag), `mem +4.2` (push from the feedback memory).
- **Thin outlines (`DEBUG_VIEW_RAW`):** every raw detection of that loop: white = YOLO, orange = weak, magenta = anime-only. A person whose white box blinks while the solid box stays is being held; a solid box that blinks means the person was really lost.
- **Top-left panel:** loop rate, number of people, scan faces, remembered (recently vanished) people, whether the anime detector is running fast or idle, and the recording status.
- **Legend:** under the panel, a key to the box colours and styles and to the label tags (`DEBUG_VIEW_LEGEND = False` hides it once you know them).

## Recording and replaying

Flashing is hard to judge by eye, and it changes with every run. A recording lets you run exactly the same frames through the pipeline again, offline, after every change.

1. **Record:** press `RECORD_KEY` (ctrl+alt+r) when the problem is on screen. Press it again to stop (it also stops by itself after `RECORD_MAX_S`). While recording, press `MARK_KEY` (ctrl+alt+m) with the cursor on a person whenever you see something wrong. Frames are saved as JPEGs in `data\recordings\<time>\` (about 6 MB per 30 frames at 1080p, so keep recordings short). Recording costs some CPU and disk, so don't judge speed while recording.
2. **Replay:** `python -m screenblur replay data\recordings\<time>`. It runs the real code (`Pipeline.process_frame`, the anime and face scan steps and the face and body checks) on a virtual clock, so the same recording always gives the same numbers.

```
python -m screenblur replay data\recordings\20261220_213000
python -m screenblur replay data\recordings\20261220_213000 --set CONF=0.35 --set UNCERTAIN_Z=0.3
python -m screenblur replay data\recordings\20261220_213000 --sweep UNCERTAIN_Z=0,0.3,0.6,1.0
python -m screenblur replay data\recordings\20261220_213000 --verbose
```

- **`--set NAME=VALUE`** overrides any setting for that run. **`--sweep NAME=a,b,c`** runs once per value and prints a comparison table.
- **`--verbose`** lists every dropout and decision flip with the evidence behind it.
- **`--worker-latency`** (default 0.10 s) is how long a face or body check takes to finish. Live, that depends on the CPU; in a replay it is fixed, so replays measure the logic, not CPU load.

What the report shows:

| Line | Meaning |
|---|---|
| dropouts | A blur box vanished and the blur came back on the same spot within 3 s: the flashing. Frames without blur are counted. |
| decision flips | A person's decision changed between blur and clear. |
| first decision | How long a new person waited for its first decision (in a replay: detector plus the modelled check latency). |
| tracks created | More tracks than people means identities are being lost and rebuilt. |
| MARK | For each mark: the person nearest the cursor, its decision and evidence, and the dropouts and flips within a second. |

A good way to use it: record a scene where something is wrong, mark the moment, then sweep one setting. Because every run sees the same frames, a difference in the table is the setting, not luck. The limits: the replay has no CPU contention, and flags you make live aren't recorded (it uses the flags saved in `user\feedback\`).

## Config file

Settings don't have to be edited into the program. Any setting in the settings block (numbers, switches, device names and key chords) can be overridden from a JSON file:

```json
{ "CONF": 0.27, "BODY_MIN_W": 0.3, "BLUR_UNKNOWN": false }
```

- The file is `user\config.json` if it exists, or the path given with `--config PATH` (`python -m screenblur run --config user\config.tuned.json`; this lasts for that run only), or the `BLUR_CONFIG` environment variable. `replay`, `tune` and `eval-style` read it the same way.
- Only the settings you list are changed; everything else keeps the built-in value.
- Unknown names and values of the wrong type are reported at start and ignored. Keys starting with `_` are notes and are ignored.
- `python -m screenblur run --write-config` writes `user\config.json` (**replacing the one you have**) containing every current setting (except file paths), as a starting point to edit.

## Tuning to your own labels

Tuning by eye, from whatever happens to be on screen, can't tell whether a change helps overall. Instead you label a set of crops once, and `tune` searches for the settings that agree with your labels best. It needs three steps.

### Quick start

```
python -m screenblur collect data\recordings\<time>  "D:\clips\game.mp4"  "D:\screenshots\store"    <- 1. find candidate boxes (minutes)
python -m screenblur label                                                                  <- 2. press W / M / N for each crop (about 1 s each)
python -m screenblur tune                                                                   <- 3. search + report (a few minutes)
```

Then read the report's **MATCH RATE** block and its **held-out** line. If it says the settings are recommended, run `copy user\config.tuned.json user\config.json`. If it used flags, also run `python -m screenblur tune --install-flags`. To undo anything: delete `user\config.json` (or restore your copy of it), and delete the `tuned_*` pictures in `user\feedback\blur` and `user\feedback\unblur`. Nothing else is touched. Record several different sources, label a few hundred crops (at least about 50 `W` and 50 `M`+`N`), and re-run `tune` whenever you add labels.

**1. Collect candidates** (`collect`)

```
python -m screenblur collect data\recordings\20261220_213000 "D:\clips\gameplay.mp4" "D:\screenshots\store_pages"
```

Takes recordings (from the record hotkey), videos, folders of screenshots or single pictures, in any mix. Folders are searched with their subfolders (`--no-recursive` turns that off), and wildcards such as `D:\clips\*.mp4` work. It runs the YOLO and anime detectors at a low confidence (`--low-conf 0.15`), so it finds boxes the program itself would not act on: real people and the detector's mistakes. Each kept box becomes a crop in `data\dataset\`.

It throws most boxes away on purpose, because labeling time is the scarce thing:

- Boxes under 96 px tall (`--min-height`) or under 4.5% of the frame height (`--min-height-frac`) are ignored.
- The same person in neighbouring frames is one track, with at most `--max-per-track` crops.
- Near-identical pictures are kept once (`--dup-diff`).
- Crops that CLIP finds alike (the same background character after the camera moved) are kept once per source, including against that source's crops from earlier runs. `--same-look` (0.95) sets how alike; lower drops more, `0` turns it off. `--show-dropped` saves each dropped crop beside the one it matched in `data\dataset\dropped\`.
- Each source adds at most `--per-source` crops per run, weighted toward confident detections (`--bin-weights 0,1,3,6`).

Videos are scanned from start to end (`--start` / `--end` in seconds limit that, `--max-frames` stops early). `--preview` counts what would be kept and saves nothing. Running it again adds to the dataset without touching your labels. Use a variety of sources: a source (a video, a recording, a screenshot folder) is the unit the tuner keeps together when it checks itself, and it is recognised by its name.

**2. Label them** (`label`): one key per crop.

| Key | Meaning |
|---|---|
| `W` | any female (a woman, a girl or a female character): blur |
| `M` | any other person: don't blur |
| `N` | not a person at all (text, cars, logos, UI, scenery, a piece of a body): don't blur |
| `U` | unsure: skipped by the tuner |
| `Z` | undo (`A` / `D` or the arrows go back / forward) |

The window shows the crop, and next to it the whole frame with the box outlined, for the hard ones. Labels are saved after every key, so you can stop any time. Define `W` the way you want the program to behave (an armored character that looks like a woman: `W` if she should be blurred, `M` if not), and be consistent: the tuner learns your rule. A few hundred labels, with at least about 50 `W` and 50 `M`+`N` from several sources, is a good start. A box holding both a woman and a man is `W` if she should be blurred.

```
python -m screenblur label --show W              review one class again (W, M, N, U or all)
python -m screenblur label --source Steam XBox   only these sources
python -m screenblur label --mistakes            what the last tune run got wrong; C confirms a label
python -m screenblur label --higher-than 0.9     only crops the program finds likely to be a woman
python -m screenblur label --lower-than 0.3      only crops it finds unlikely to be one
python -m screenblur label --limit 300           stop by itself after 300
python -m screenblur label --drop-missing        forget entries whose picture is gone
python -m screenblur label --remove-unlabeled    move unlabeled crops to data\dataset\removed
```

**3. Tune** (`tune`)

```
python -m screenblur tune
python -m screenblur tune --budget thorough          (longer search)
python -m screenblur tune --fp-weight 2              (a false blur costs twice as much as a missed woman)
python -m screenblur tune --freeze CONF,ANIME_CONF   (don't touch these settings)
python -m screenblur tune --evidence                 (no tuning: which evidence is the better judge, with your current settings)
python -m screenblur tune --flags off                (no flag stage)
python -m screenblur tune --classifier off           (no classifier stage, much faster; "on" forces it)
python -m screenblur tune --test data\heldout        (also compare current and new settings on a folder kept out)
python -m screenblur tune --only CONF,BODY_WEIGHT    (change only these settings)
python -m screenblur tune --section-tol 0.02         (a body section must add 2 points to stay on; each costs a CLIP pass)
python -m screenblur tune --install-flags            (copy the flags the last run chose into user\feedback\)
python -m screenblur tune --verify                   (only check the fast evaluator against the live code)
```

It writes `user\config.tuned.json`, which nothing loads by itself. If the report says the gain is real, run `copy user\config.tuned.json user\config.json`.

### The person check

Your `N` labels teach a second, separate question: *is there a person in this box at all?* It is a small classifier on the same CLIP embedding, trained on `W` + `M` against `N`, and judged only on sources it did not learn from. The report shows, per threshold, how many women it keeps and how many not-a-person boxes it rejects. `tune` then picks `PERSON_VETO` with the other settings, and saves the check to `user\person.npz`. A rejected box is never blurred (the debug view says `NOT A PERSON`). Because junk no longer gets through, `tune` can also afford a lower `CONF`, which finds more women.

It needs 3 sources, 20 `W`/`M` and 20 `N` crops; `--person off` disables it. `N` includes "a piece of a body", so if you want partly hidden women blurred, check that *keeps women* stays near 100%. It covers boxes from the person detectors, not faces found by the full-screen scan.

### The classifier stage

Before tuning the settings, `tune` trains a small classifier on your labels: a correction added to CLIP's whole-body woman / man score (`W` is female, `M` is not; `N` crops are left to the person check, and count as not female only when there is none). It is pulled toward what the text prompts say, and moves away only as far as that helps on sources it did not train on.

- **The comparison.** For each group of sources, the settings are tuned on the other sources twice, without and with the classifier, both starting from the built-in defaults, and judged on the group neither saw. It is used only if it adds at least 1 point of match rate (`--classifier on` / `off` overrides).
- **What it saves.** `user\classifier.npz`, and `"CLIP_CLASSIFIER": true` or `false` in `config.tuned.json`. An earlier classifier file is kept as `classifier.npz.bak`.
- **Needs** at least 3 sources, 20 `W` and 20 `M`/`N` crops. It takes noticeably longer to run.
- **Flags are different:** a flag remembers one character, the classifier learns what your `W` crops have in common. Flag memory is not part of the comparison.
- **After changing the CLIP prompts or model** the old classifier is ignored until you run `tune` again.

### What it tunes, and how

It tunes the settings that act after the models have produced their outputs, plus the detector confidences: `CONF`, `ANIME_CONF` (from how many of the boxes you called "not a person" they let through), `FACE_CONF`, `MIN_FACE_PX`, `BODY_MIN_PX`, `BLUR_THRESHOLD`, `BODY_WEIGHT`, the body-visibility settings, the five body-section weights, the two dead zones, `CLIP_SCALE`, the style-router settings, `GEAR_BIAS`, the person gate and `BLUR_UNKNOWN`. Settings without data (no anime boxes collected, no gear prompts installed) are left alone, and so is everything about timing and tracking, which crops can't measure (`replay` is for that).

- **The slow part runs once.** For every labeled crop it stores the face model's and CLIP's raw outputs (`data\dataset\features.npz`). Everything the program does with them is arithmetic, so a whole candidate configuration is scored on all crops in a fraction of a millisecond, using the same formulas as the live program (`core\combine.py`), applied to all crops at once; `--verify` checks that the two agree.
- **What is scored.** A crop counts as blurred if the detector would have boxed it under the candidate confidences and the decision says blur. Score = blur rate on `W` minus `--fp-weight` times the false-blur rate on `M` and `N`. Classes count by rate, not by size. A small term rewards decisions made with margin, and a tiny pull toward your current values breaks ties. The flag memory is not used (otherwise crops you flagged would match themselves).
- **The search.** The score is a staircase with many flat plateaus, so hill climbing and gradients don't work. It samples the whole space (Latin hypercube), then runs several CMA-ES searches (a derivative-free optimizer that only needs the ranking of candidates) from the best samples and from your current settings, with restarts. Then it moves each setting to the *centre* of its widest best plateau, not to an edge, so the result doesn't sit on a knife edge, then a fine scan around it (so a weight of 1.05 can be told from 1.10 where your labels support it; with a few hundred labels, differences that small usually change no decision, and the stability line is where to see that). Finally it puts every setting whose change doesn't matter back to your current value, so the config changes as little as possible (`--prune-tol`).
- **How much to believe it.** Crops from one source are always kept together. The held-back groups are chosen automatically from the data and `--seed`. The whole search is repeated on part of the sources and tested on the others (cross-validation), and the *held-out* line in the report is the number to believe. It comes with a bootstrap interval and "chance the tuned settings are really better". It also nudges the final settings by about 3% to check that the score doesn't collapse, and shows what each changed setting is worth.
- **The mistakes list.** The report names the crops it still gets wrong. With human labels, a good share of them are wrong labels: check those first (`python -m screenblur label --mistakes`), re-run, and the tuner gets better with no extra search.

### Reading the report

- **MATCH RATE** is the headline: how well the decisions agree with your labels, from 0 to 100%. A woman counts as correct when she is blurred; an M or N crop counts as correct when it is left alone. The women count as much as all the others together (`--fp-weight`, default 1), and M and N count by rate, not by how many crops each has, so a mountain of easy crops can't hide a bad result on the hard ones. 50% is what blurring nothing scores; 100% is every label matched. The plain accuracy is printed too, for reference.
- **The table** shows the match rate and each class's rate for: your current settings; the tuned settings on the crops it was tuned on (optimistic); and the tuned settings on **held-out sources** (tuned on other games, tested on these: the number to believe).
- **Held-out gain** is the difference to your current settings with a 95% interval and "chance the tuned settings are really better". The **stability** line shows how much the result moves when every setting is nudged a little (a small spread means the settings don't hang on a knife edge).
- **Changed settings** lists each change and what the match rate would lose if you put it back.
- **WHICH EVIDENCE TELLS WOMEN FROM MEN BETTER** judges each source alone, on your `W` and `M` crops: the face, the whole body, and each body section (even those whose weight is 0, so you can see whether a section is worth turning on before paying for it). For each: how many of the people it has a reading for; **ranks right** (the chance a random woman scores higher than a random man: 50% is a coin flip, 100% perfect, and it doesn't depend on any threshold); **right at 0.5** (women above 0.5 and men below, averaged); and how often it calls a not-a-person box a woman. It names the better judge, and counts who is right when the face and the body disagree, next to the current `FACE_WEIGHT : BODY_WEIGHT`. `python -m screenblur tune --evidence` prints just this table with your current settings, without tuning.
- **WHERE IT FALLS SHORT** says why it still gets crops wrong: for each class, how many were missed or wrongly blurred, split by cause (never boxed by the detector; judged not female; too close to call; read as female; undecided with `BLUR_UNKNOWN` on), and the match rate per source, worst first, so you can see which game or art style is the problem.
- **The most confident mistakes** names the crops behind it. Open them with `python -m screenblur label --mistakes`: some will be wrong labels. Fix them and re-run; that improves the result more than a longer search.

### The flag stage

After the settings are found, the tuner can also pick crops to **flag**, in the same sense as your live flag hotkeys: a flagged picture is remembered, and a person who looks like it (CLIP similarity above `FEEDBACK_SIM`) is pushed toward the flagged answer. This can fix characters the settings keep getting wrong the same way (a woman the models read as male, a man they read as female). It cannot fix a box the detector never made, and it does nothing for a character that looks like nothing else in your labels.

The risk is that flags are memorization: a flag always "fixes" its own crop, so judging them on the crops they were taken from would show a perfect score and mean nothing. So:

- **Each flag is judged only by what it does to the other crops.** A crop never gets credit from its own flag. A flag is kept only if it fixes look-alikes (the same character in other frames) without dragging different people with it. Because of this, a wrong label on a one-off crop gains nothing and is not chosen.
- **It picks the flags greedily** (the one that helps most, then the next), tries four values of `FEEDBACK_SIM` (0.82 to 0.94) and keeps the best, up to `--max-flags` (60).
- **Two checks decide whether to use them.** The *same-game estimate* is the match rate with flags, with every crop judged without its own flag: what flags do when the same characters come back. The *unseen-source test* repeats the whole selection on part of the sources and tests on the others: the check that flags don't hurt new games. Flags are used only if the same-game estimate gains at least 1 point and the unseen-source test loses no more than 0.5 points. Otherwise the report says why, and the result is settings only.
- **Where they go.** `user\flags_tuned\blur` and `user\flags_tuned\unblur`, as pictures named `tuned_*`. `python -m screenblur tune --install-flags` copies them into `user\feedback\`; your own live flags there are never touched or replaced, and deleting the `tuned_*` pictures removes the tuned ones. The chosen `FEEDBACK_SIM` is written to the config file. The report lists the flagged crops: check that their labels are right, because a flag on a wrongly labeled character makes the program wrong on every look-alike.
- **What to expect.** Flags help most inside games you play again and again. They do little for a new game, which is why the unseen-source number is reported separately instead of being folded into one flattering figure.

### Limits

- **Detector misses are invisible.** Crops can only teach what the detector boxed. A woman it never boxed isn't in the data, so `CONF` is tuned to reject junk, not to find people. Use `replay` on recordings for that.
- **Tracking and timing aren't tuned** (`HOLD_S`, `GRAVE_S`, `UNCERTAIN_Z` as a flicker guard...). The tuner scores single crops; flicker is a property of sequences.
- **Your current settings look better than they are** when they were tuned on the same crops: they have seen the answers, the held-out candidate has not.
- **The result is only as good as the data.** Cover art isn't gameplay; thirty crops of one game can't set thresholds for another. When the held-out number is no better than your current settings, the report says so, and the answer is more labels from more sources, not a longer search.
- **Overfitting is real with few labels.** The held-out line, the interval and the stability line are there to catch it.

## Hotkeys

Hotkeys are polled, so they work while a game has focus. Change them in `user\config.json` (a chord is keys joined by `+`, for example `ctrl+alt+b` or `f9`).

| Setting | Default | What it does |
|---|---|---|
| `PAUSE_KEY` | `ctrl+alt+b` | Press to pause or resume. Paused: the overlay is cleared, tracks are dropped, and detection, face, body and scan threads idle. Capture keeps running (cheap), so resuming is instant. |
| `REVEAL_KEY` | `f9` | Hold to show the screen unblurred. Tracking keeps running, so the blur returns the moment you release. |
| `FLAG_UNBLUR_KEY` | `ctrl+alt+u` | The person under the cursor was blurred wrongly: stop blurring them and learn it. |
| `FLAG_BLUR_KEY` | `ctrl+alt+j` | The person under the cursor should be blurred (a miss): blur them and learn it. |
| `UNDO_FLAG_KEY` | `ctrl+alt+y` | Undo the last flag made in this session. |
| `DEBUG_VIEW_KEY` | `ctrl+alt+d` | Show or hide the on-screen debug view (see *Debug view*). |
| `RECORD_KEY` | `ctrl+alt+r` | Start or stop recording the frames the detector sees (see *Recording and replaying*). One rising pair of beeps = started, falling pair = stopped. |
| `MARK_KEY` | `ctrl+alt+m` | While recording: mark "something went wrong here". The cursor position is saved, and `replay` reports on the person nearest to it. |
| `HOTKEY_BEEP` | `True` | Beeps confirm each action: pause = one low beep, resume = one higher beep, flag "blur" = rising pair, flag "don't blur" = falling pair, undo = low double beep. One long low beep means "no person near the cursor". |

## Learning from your corrections

The models are not retrained. Each flag stores the person's CLIP embedding (and a picture) in `user\feedback\`. Later, anyone whose embedding is close to a flagged one gets a push in the fused log-odds toward the flagged answer, so the correction generalizes to the same character in other poses and angles, and survives restarts.

- **Picking the person:** the person nearest the cursor, within `FEEDBACK_MAX_DIST` pixels of their box. In games that lock the cursor to the center, aim the camera so the character is near the center.
- **Strength:** `FEEDBACK_STRENGTH` (10.0) overrides any single stage for a near-identical look. A weaker resemblance gives a weaker push.
- **Pinned to the person:** besides the stored embedding, a flag is pinned to that person's track with the same strength, so it keeps working even when the crop changes a little and the match to the stored picture wobbles. The pin follows the person through detector blinks (`GRAVE_S`) and is removed by undo. The embedding memory is what carries the flag to later sessions and other poses.
- **Flags beat the gear guess:** the helmet / mask / gear question never cancels a flag. It only pulls scan-found heads toward not blurring when nothing was flagged.
- **Reach:** `FEEDBACK_SIM` (0.85) is the cosine similarity where a flag starts to count. Lower it if a flag doesn't carry over to the same character; raise it if flags spill onto other people.
- **Needs the CLIP body stage.** The face stage doesn't learn, but a flag outweighs it.
- **The folders are the truth.** At every start the program rebuilds its memory from the pictures in `user\feedback\blur\` (blur this) and `user\feedback\unblur\` (don't blur this), so you can edit them by hand:
  - **Forget a flag:** delete its picture.
  - **Flip a flag:** move the picture to the other folder.
  - **Teach it a character:** drop a picture of them (`.jpg` or `.png`) into `blur/` or `unblur/`. A tight crop of one whole person works best, like the ones the hotkeys save.
  - A flag's picture should show the person and little else. Pictures that contain subtitles, the taskbar or letterbox bars match mostly other pictures with the same clutter, so they generalize poorly. Delete those and re-flag. For a scan-found face, the picture is now a crop of the head, not the guessed body box.
  - Pictures are read in name order. Only new or changed pictures need a CLIP pass, so start-up stays fast. `user\feedback\cache.npz` holds the embeddings of unchanged pictures, and deleting it just means everything is read again once.
- **Other files:** `user\feedback\memory.npz` is rewritten from the folders at every start, so editing it directly has no lasting effect. The first time the program runs with this scheme, your old `memory.npz` is kept once as `memory.npz.bak`. A flag whose picture failed to save, or that was only in an old `memory.npz`, is lost at the next start. `ctrl+alt+y` (undo) still removes the last flag of the current session, and deletes its picture.

### Flags teach `tune` too

`ctrl+alt+j` labels the person `W` (blur), `ctrl+alt+u` labels them `M` (don't), and `ctrl+alt+n` marks a box that isn't a person (`N`). Each takes effect at once, and the next `tune` also trains the woman / man classifier and the person check on them: flag as you play, tune at the end of the day. The folders (`blur`, `unblur`, `notperson`) are the labels, so move or delete a picture to fix a wrong key press. Flags only add training examples; scores are still measured on your labelled crops. Flags made before this (no `.json` beside the picture) and scan-found heads are not used for training.

## Games and anti-cheat

- Use **borderless windowed** mode. In exclusive fullscreen, capture may come back black and the overlay may not appear.
- The tool uses GPU and CPU time, so expect some FPS loss in demanding games.
- It only reads the screen through standard Windows APIs and draws its own window. It never touches a game's memory or files and injects nothing, so it is a screen filter, not a cheat. Some kernel-level anti-cheat is strict about overlays and capture software anyway. For single-player games the risk is negligible; for competitive online games, check the game's policy first.

## Known limitations

- **Accuracy:** gender classification from images is imperfect, and worse for stylized or unusual characters. CLIP is expected to handle games better than the alternatives, but I haven't measured it. Tune `BLUR_THRESHOLD`, `FACE_WEIGHT` and `BODY_WEIGHT` against real examples.
- **Brief gap on new people:** until the first reading arrives (about a tenth of a second with CLIP), a new person follows `BLUR_UNKNOWN`. A person the detector merely lost for a moment is not new: they keep their readings (see *Blinks*).
- **Small or borderline people:** the person detector sees a downscaled frame (the model's fixed input size). People that score near `CONF` are detected inconsistently, and an identical still frame gives an identical result. `CONF_LOW` and the hold make this less visible, but a larger export (`imgsz=(384, 672)` or more) is the real fix.
- **Latency and motion:** blur is a snapshot of the frame being processed, so fast motion other than scrolling (a character running) trails slightly.
- **Covered windows:** if another window covers part of a target window, anything visible in it can still be detected and blurred, because the screen is captured as one image.
- **Primary monitor only.** Target windows on other monitors are ignored.
- **Fullscreen and protected content** may capture as black.
- **Capture border:** removing Windows' capture border needs a recent Windows 11 build (see *Capture border*).
- **Scan-found faces with no body model:** with `BODY_BACKEND = "off"`, nothing can confirm a body, so these faces are blurred as the face area only.
- **Covered or armored people:** CLIP's woman/man reading is unreliable for helmets, masks and dark silhouettes, and a masked face leaves the face model only the eyes to judge. The gear question (`GEAR_CLASS`) is a zero-shot guess with prompts that aren't tuned on your content. With `DEBUG_RAW = True` the first readings print as `p(female) = ..., gear = ... -> ...`, which shows whether it is helping. Averaging several views (`CLIP_VIEWS`) steadies these readings; to see its effect on a recording, run `python -m screenblur replay <folder> --sweep CLIP_VIEWS=1,2,3` and compare the flips. It also reduces the blur on a real woman in tactical gear, which is intended. Gear prompts only cover the armor types they describe, so the dead zone (`UNCERTAIN_Z`) is the general protection: when the woman/man reading carries no real information, it stays near 0.5 and nobody is blurred or unblurred on noise. If a figure still flips, read the `decision ->` line printed by `DEBUG_FLIPS`: with `face -` the body reading is the cause.
- **Body presence is a guess too:** CLIP can mistake a dark background for a body or miss an unusual pose. If it extends too often, raise `SCAN_BODY_PRESENT_P`. With `DEBUG_RAW = True` the first few readings print as `clip body presence: p(body) = ...`, which helps pick a value.
- **Anime detector:** it is a separate model with its own mistakes. It can box real people, UI art or backgrounds, which the face, body and fusion stages then judge like any other box; raise `ANIME_CONF` if you see junk. Characters it doesn't see are still invisible to everything after it (and can't be flagged). Its boxes lag a few tens of milliseconds more than YOLO's.
- **Style router is a guess too:** CLIP can call a stylized 3D character real or the reverse (cel-shaded 3D counts as drawn, realistic 3D as real). Since it needs two readings that agree before it does anything, and only acts above `STYLE_MIN_P`, an unsure reading leaves the old behaviour in place. Gender of drawn characters stays ambiguous for androgynous designs; the flag hotkeys still correct those.
- **Display scaling:** window positions are read in real pixels, which relies on the process being DPI-aware (Qt does this). If blur lands in the wrong place on a scaled display, check this first.

## Roadmap

Detection ideas: a separate bias for drawn characters, and separate "not a woman" prompt groups.

1. Clip each target window to its visible area, so covering windows are never scanned.
2. Labels for whole recordings (who is a woman, per frame), so that `replay` can report detector misses and real miss and false-blur rates over time, not only flicker. (Labels for single crops exist now: see *Tuning to your own labels*.)
3. Optional live compositor blur (a blur-behind window) to remove snapshot lag entirely.
4. Multi-monitor support.
5. Usability: a global quit hotkey.

## Files

See *Folder layout*. What gets written where:

- `models\`: `yolov8n.onnx`, `anime_person.onnx`, `clip_image.onnx`, `clip_prompts.npz`, and `sizes\` for other detector sizes.
- `user\`: `config.json` (yours), `config.tuned.json` and `flags_tuned\` (from tune), `config.active.json` (what the last mode used), `classifier.npz`, `profiles.json`, `target_apps.txt`, `feedback\`, and small state files.
- `data\`: `recordings\`, `dataset\`, `eval\`, `benchmark_images\`, `bench_out\`.

## Tests

```
python -m unittest discover tests
```

They cover the tracker, the decision formulas, the classifier and settings checks, without Windows or model files.

## License
AGPL-3.0, see LICENSE. Model files are not included and keep their own
licenses. InsightFace's pretrained models are for non-commercial research only.
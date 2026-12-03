# Tester guide: running TotK Recomp on your GPU

> [!NOTE]
> This page comes from TotK Recomp, which DKB Recomp is built on, and describes *Tears of the Kingdom*. For Donkey
> Kong Bananza, see [dkb-testing.md](dkb-testing.md).

This guide is for testing the build on a GPU other than the developer's (AMD RX 9070). You build it from source with
your own copy of the game and your own console keys. Nothing from the game is in this repository, and nothing you build
from it may be shared.

## What you need

- Windows 10 or later, an x86-64 CPU with AVX2, about 60 GB free.
- A GPU with Vulkan 1.3 and `VK_EXT_external_memory_host`, with a current driver.
- *Tears of the Kingdom* base game (1.0.0) and the 1.2.1 or 1.4.3 update, dumped from your own Switch as NSP or XCI.
- `prod.keys` dumped from your own Switch. Never send it to anyone, and never paste it into a log or an issue.

## Build

1. Follow [building.md](building.md): the toolchain, then build steps 1-6 (Python environments, `config.local.toml`
   with your own paths, extraction, the shader translator, lifting and linking, shader preparation). The result is
   `build\<ver>\dkb.exe`, with `<ver>` the game version you built (`v143` or `v121`).
2. Check the build without the game: `build\<ver>\dkb.exe --selftest` must print a pass.
3. To run the build on another of your machines, package a portable folder ([building.md](building.md), "Portable
   folder"). The folder holds game code: for your own machines only.
4. The installer ([installer.md](installer.md)) is the other route to a machine without the toolchain: it builds the
   game there from your own files. Installer packages are on the repository's releases page.

## Run and collect the log

Every run writes its log to `logs\dkb.log` next to `dkb.exe`; the four runs before it are kept as `dkb.1.log` to
`dkb.4.log`, and Open log folder in the settings menu's Advanced tab (F1) shows them. Copy the log before you start the
game again. A file stops at 64 MiB. Started with `2> file`, the game writes its log to that file instead.

From `cmd.exe` in the repository root, with the validation layer on:

```bat
set DKB_VK_VALIDATION=1
build\<ver>\dkb.exe
```

`DKB_VK_VALIDATION=1` turns on the Vulkan validation layer (it comes with the Vulkan SDK). It makes the game slower;
do one run with it and one without (`set DKB_VK_VALIDATION=`).

The game keeps running behind other windows (`assume_focus = 0` in `dkb.ini` pauses it instead). Shaders the preparation did not cover compile on first use, so
the first minutes of play can stutter.
Play into the open field (load a save, walk around for a minute, fight something if you can), then close the window.

## Choosing the GPU

A laptop with an iGPU and a discrete GPU, or two cards, lists every GPU at the top of the log (`vk: gpu 0: ...`).

- `set DKB_GPU_NAME=Radeon` picks the first usable GPU whose name contains that text (case does not matter).
- `set DKB_GPU_INDEX=1` picks GPU 1 from that list.

The line `vk: using gpu N: <name>` says which one ran.

## What to send back

1. `logs\dkb.log` from each run. It contains no keys and no game files. The lines that matter most start with
   `vk caps:` (GPU, driver, features and the fallbacks taken), `vk: gpu`, `validation` and `gfx_shader:`.
2. GPU model, driver version, CPU, RAM, and whether it is a laptop. Copy system info in the settings menu's Advanced
   tab (F1) puts these and your changed settings on the clipboard. Say which game update you ran.
3. What you saw: how far it got (menu, loading, field), roughly how smooth it ran, and screenshots of anything wrong
   (black or missing areas, flickering, wrong colours, missing grass). Win+Shift+S is fine.
4. If it crashed or hung: what you were doing. The log of that run ends with the crash report, so send it whole.
5. For a bug you can trigger again: a recording of your input (`set DKB_INPUT_RECORD=input.txt`, see
   [controls.md](controls.md), "Scripted input") and the save you started from.

## Steam Deck

Build or install on Linux ([installer.md](installer.md), "Linux release"), in Desktop Mode. The game then runs in either
mode; for Game Mode, add `dkb` from the install folder to Steam as a non-Steam game.

The game recognises the Deck (LCD and OLED) and uses its device profile for every setting `dkb.ini` does not set:
fullscreen, the screen's own 1280x800 (16:10: the camera and interface take that shape), the game's own 3D scale,
vsync and a 40 fps limit. These are starting points, not measurements. What helps most:

1. The performance overlay (F10, or both stick clicks L3 + R3) in full mode: the frame rate, mean and longest frame
   time over a minute in the tutorial cave, on the Hilltop Layer and while smashing a lot of terrain, with the
   settings named.
2. The same with `fps_limit` 30, 40 and 60, and with `preset = lowspec`, so the defaults can be picked from
   measurements. Steam's own performance overlay (the ... button) adds power draw and temperatures.
3. LCD or OLED, SteamOS version (`uname -r` in Desktop Mode's terminal), and the game update (1.0.0 or 3.2.0).
4. Anything that looks stretched, squeezed or cut off, with a screenshot. At 16:10 the menus keep their 16:9
   proportions in the middle of the taller screen, the HUD sits at the top and bottom edges, and full-screen
   backgrounds reach them; pre-rendered cutscenes play stretched.

`device_profile = desktop` in `dkb.ini` turns the profile off; `deck` turns it on elsewhere, to try the Deck's
settings on a PC.

## Other handhelds

The ROG Ally and Ally X, Legion Go and Go S, MSI Claw and similar Windows handhelds have no device profile yet: 0.6.0
adds them, and their defaults should come from your numbers. Until then, start from `preset = lowspec` and
`fps_limit = 40` in `dkb.ini`, and send the same measurements as for the Deck, with the model, the power mode (watts)
and the Windows version. The settings menu (F1, or the controller shortcut in [controls.md](controls.md)) works with
the built-in controls.

## Switches for the developer's questions

Only set these when asked; each forces a fallback the build picks by itself on GPUs that need it.

| Variable | Effect |
|---|---|
| `DKB_VK_NO_FLOAT64=1` | Translate shaders without 64-bit floats |
| `DKB_VK_SSBO_ALIGN=64` | Treat storage buffers as needing 64-byte alignment |
| `DKB_VK_SUBGROUP_PIN=0` | Do not pin shaders to 32 lanes; tell the translator the GPU's own subgroup size |

Each switch makes the first launch translate every shader again.

DKB Recomp 0.5.6: a static recompilation of *Donkey Kong Bananza* (Switch 2) to a native Windows exe with a Vulkan renderer. It is still experimental (0.x). This is a fix release for 0.5.5: setup refused 3.2.0 dumps that carry the update alone as an incomplete RomFS, and the game window opened behind the console window without the keyboard focus.

**The packages hold no game data, and no release ever will.** You build the game on your own PC from your own dump of **1.0.0 or the 3.2.0 update**, given as a `.nup` or `.nx` file or as ExeFS and RomFS folders. Other updates are not supported.

## What is new since 0.5.5

- **Update-only 3.2.0 dumps work again (#634, thanks @cirnoice9 and @byronlai99).** 0.5.5's RomFS count check (#632) knew only the count of the base plus the update (77,383 files), and a `.nup` or `.nx` with the 3.2.0 update alone has 77,342: the 41 files that exist in 1.0.0 only are removed by the update, and the game never loads them. Setup now accepts anything between the two counts, so update-only containers, RomFS folders extracted from them and installs made with 0.5.4 pass again, while a folder as short as #632's is still refused. If you edited `tools/data/expected-dkb458752.json` as a workaround, the new setup replaces it.
- **The game window opens in front with the keyboard focus (#639).** It used to open behind other windows, and on Windows 11 the console window that Windows Terminal hosts kept the focus until Alt+Tab.

Everything 0.5.5 brought (fewer drops while smashing, the USB pad freeze fix, a field-of-view setting, less ghosting with the temporal upscalers, faster Linux on AMD and Intel, the stale-build warning, the idle player 1 handover in co-op and more) is in its [release notes](https://github.com/Lucas-blip-png/dkb-pc-recomp/releases/tag/v0.5.5).

## Issues fixed or answered

#634, #635, #638 and #643 (update-only dumps refused, @cirnoice9, @Alexandria778, @SercanDmr, @mpregmafia, with the counts from @byronlai99), #639 (window focus, @javsp, @bredonkulous), #641.

## Thanks

cirnoice9 for the diagnosis and #636, byronlai99 for the counts and the tested workaround, and everyone who reported the 0.5.5 setup failure within hours. Thank you, and sorry for the trouble.

## Download

| Package | For | Status |
|---|---|---|
| `DKB-Launcher.exe` | Windows 10/11 x64 | The simplest way. Put it in a folder of its own and start it. It downloads the tools zip below, checks its SHA-256, builds the game from your dump and offers each later release with one click (docs/installer.md, "Launcher and updates"). |
| `DKB-Setup-<version>-windows.zip` | Windows 10/11 x64 | Supported. Carries its own tools and the installer window: unpack, run `DKB-Setup.exe`, pick your dump. |
| `dkb-release.txt` | the launcher | The version, file names, sizes and SHA-256 the launcher checks. |
| `DKB-Setup-<version>-linux-x86_64.tar.gz` | Linux x86-64, kernel 6.7 or later | Preview. Source package with `setup.sh`. You install the system packages it lists (`./setup.sh --check`), then it runs the command-line installer. |
| `DKB-Setup-<version>-x86_64.AppImage` | Linux x86-64 (SteamOS, any distribution with glibc 2.31 or later) | Preview. Self-contained: bundles Python, LLVM and a sysroot, so no system packages are needed. Make it executable and run it. |
| `DKB-Setup-<version>-macos-arm64.zip` | macOS 14.4 or later, Apple silicon | Preview. Same idea with `setup.command`. Play is not verified, and the destructible terrain is missing because Metal has no geometry stage. |

## Requirements (Windows)

- NVIDIA GPU with a recent driver (tested on an RTX 5060 Ti and an RTX 3070 Ti Laptop). AMD and Intel are experimental. On AMD's Windows driver the device loss most players hit is fixed (recorder thread off), but RADV on Linux can still hang (#99, #122, #198, #204). Intel Arc: #3.
- 16 GB of RAM plus a large page file (the process commits about 9 GB); 32 GB is comfortable. Cards with 4 GB of video memory should use `preset = 1` or `2` (docs/requirements.md).
- A controller is recommended. Switch 2 controllers on USB work without Steam (`pad_libusb`, docs/controls.md).

## Known issues

- GPU hangs under RADV on Linux (#99, #122, #198, #204), and a driver fault on Intel Arc (#3).
- Black shards where salt or acid meets slime (#139, #266, #387). The muck cases of #439 are fixed in 0.5.2 and 0.5.3; retest and tell us if you still see them.
- Crashes reported without a reproduction here: #126 (Lagoon to Hilltop tunnel, retest asked) and #148 (Linux, after the first boss).
- Hitches in the Resort and Tempest layers on 4 GB cards may remain in some scenes (#437; try `astc_bc = 1`).
- Another device loss on an RTX 5080 at B1000 (#336).
- On CPUs with 4 to 6 threads, heavy scenes stay around 40 to 45 fps. A first run with an empty pipeline cache still stalls about 3 s on its first heavy frame.
- Checkerboard textures (#5), #112 and unrecorded NVN 2 calls (#6).

## Reporting a bug

Open an issue with the log (`dkb.log`), the build line at its top (`dkb 0.5.5+<commit>`), your GPU and driver, and what you did before it failed. **Never share generated files, keys or screenshots that show game content.** Questions and chat: the [Discord server](https://discord.gg/kCkDsqu37y) (#help, #bugs, and #brasil in Portuguese).

## Support the project

Tips go to [ko-fi.com/lucasblippng](https://ko-fi.com/lucasblippng) or [GitHub Sponsors](https://github.com/sponsors/Lucas-blip-png), once or monthly. A tip pays for time on the project; it buys no game files, builds or early access, and everything stays open source. The current goal is US$20 a month for the Claude Pro plan used to work on the project. Starring the repository and sharing it with people who know GPUs, ARM64 or the Switch helps too.

Roadmap: #10.


**Full Changelog**: https://github.com/Lucas-blip-png/dkb-pc-recomp/compare/v0.5.4...v0.5.5

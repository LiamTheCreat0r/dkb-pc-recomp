# Mods

DKB Recomp reads mods from the `mods` folder next to `dkb.exe` (`DKB_ROMFS_MODS`, or `romfs_mods` in `dkb.ini`, names
another folder; `DKB_ROMFS_MODS=0` turns mods off). A mod replaces files of the game's RomFS or adds new ones. Nothing
from a mod goes in the repository: mods are yours, the game is yours, and the repository holds neither.

## Folders

Every folder directly under `mods` is one mod. The exception is a folder named like a top-level folder of the game's
RomFS: it and any plain file lying in `mods` itself form the "loose files" mod, so installs from before the mod manager
(`mods/Sound/Resource/Foo.bwav` replacing `Sound/Resource/Foo.bwav`) keep working. The loose mod always has the lowest
priority and cannot be switched off.

Inside a mod folder the RomFS root is the first of these that exists:

1. `<mod>/romfs/` (the layout Eden and yuzu use in `load/<title id>/<mod>/romfs`);
2. `<mod>/atmosphere/contents/<title id>/romfs/`;
3. `<mod>/contents/<title id>/romfs/`;
4. the mod folder itself, its files mirroring the RomFS root (`mod.toml` and an `exefs` folder there are not RomFS files).

A file's path below the root is its RomFS path. A path the RomFS has is replaced, one it lacks is added. Compressed
files (`.zs` and the like) must keep the game's own format: the game opens them as it always does, so a replacement has
to be compressed the same way. Files are not checked against anything; a mod that breaks the game is the mod's problem.

A folder with a `manifest.tsv` in `mods` itself is still read as a checked overlay (`romfs.c`, "Overlays") and not as mods.

## mod.toml

Optional, in the mod folder. Plain `key = "value"` lines; `name`, `author`, `version` and `description` are read and
anything else is ignored (it is not parsed as full TOML). The name shown defaults to the folder's name.

```
name = "Gold Banana"
author = "someone"
version = "1.0"
description = "Banana models in gold."
```

## Priority and conflicts

`mods_order` in `dkb.ini` lists folder names, comma-separated, highest priority first. Mods not listed follow
alphabetically, and the loose mod is last. `mods_disabled` lists folders that stay off. For each path the enabled mod of
the highest priority wins. The log has a line per mod (`RomFS mods: <name> (<folder>): N files (R replace, A add), C
overridden by higher mods`) and the first 16 conflicts (`RomFS mods: conflict <path>: <winner> over <loser>`).

## The menu

F1 > Mods lists the mods in priority order. Click a mod or press A to switch it on or off; the left and right arrows (the
D-pad too) move it up or down in the order. Each row says the author, the version, the number of files, the conflicts
and, for a mod with code patches, that setup applies them. Changes apply at the next start. "Open mods folder" creates
the folder when it is missing and shows it.

## Code patches (exefs)

A mod with an `exefs` folder (also under `atmosphere/contents/<title id>/`) holds patches of the game's code. They are
not applied at run time: the log says `mods: <mod> has code patches (exefs); setup applies them`, and the setup will
apply them when that part is written. Until then those mods only work for their RomFS files.

## Zip files

Mod sites ship .zip files and the game has no inflate, so setup unpacks them. Drop the zip in `mods/` and run setup (or the launcher's update), or run `python -m installer --dest <install folder> --add-mod Foo.zip` (repeatable), which copies the zip into `mods/` and unpacks it without rebuilding anything.

- `mods/Foo.zip` becomes `mods/Foo/`. When every entry sits under one top-level folder other than `romfs`, `exefs`, `atmosphere` or `contents`, that folder is stripped (`Foo/romfs/...` becomes `mods/Foo/romfs/...`).
- It is unpacked into a temporary folder inside `mods/` and renamed at the end, so an error leaves no half folder.
- The zip then moves to `mods/.zips/`: it is kept, and not unpacked again.
- A zip is refused (and stays in `mods/`, with a warning in the setup log) when an entry has an absolute path, a drive letter, a `..` part or is a symlink, when it holds more than 200,000 entries or 8 GiB unpacked, or when it is empty or broken.
- When `mods/<zip name>/` already exists the zip is skipped with a warning; delete the folder to unpack again.

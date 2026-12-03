// A recording as a scenario (DKB_INPUT_RECORD, docs/controls.md "Scripted input"): the folder scenarios/<stamp>/ beside
// dkb.exe with the recorded script, the save the game started from and a scenario.toml for tools/scenario.py.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

// At the start of a recording: creates the folder and copies the profile's save/ and account.uid into it, before the
// game writes again. The profile is only read.
void scenario_begin(void);

// When the recording stops: copies the recorded script (the file at input_path, flushed) into the folder as input.txt and
// writes scenario.toml (the run lasts seconds of game time plus a margin) and README.txt. Does nothing without
// scenario_begin.
void scenario_end(const char *input_path, unsigned seconds);

#ifdef __cplusplus
}
#endif

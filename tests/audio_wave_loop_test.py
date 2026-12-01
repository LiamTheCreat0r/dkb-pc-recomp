"""Exercise the renderer's PCM/ADPCM loop walker and the guest-visible playback cursor without an audio device."""
import argparse
import os
from pathlib import Path
import subprocess

from audio_splitter_order_test import function

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cc', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    service = (ROOT / 'runtime/audren.c').read_text(encoding='utf-8')
    mixer = (ROOT / 'runtime/audio_mixer.c').read_text(encoding='utf-8')
    voice = mixer[mixer.index('typedef struct { ServerVoice *v;'):mixer.index('/* ---------- mixing ---------- */')]
    service_functions = ('static void need(', 'static void voice_reset(', 'static void prepare_loop(', 'static void update_voice(',
                         'int audio_buffer_empty(', 'static void skip_empty(', 'static void voices_prepare(',
                         'static void advance_voice(')
    production = '\n'.join([*(function(service, decl) for decl in service_functions), voice])
    fixture = (ROOT / 'tests/audio_wave_loop.c').read_text(encoding='utf-8')
    src = args.out.resolve() / 'fixture.c'
    exe = args.out.resolve() / ('fixture.exe' if os.name == 'nt' else 'fixture')
    src.write_text(fixture.replace('/* @PRODUCTION@ */', production), encoding='utf-8')
    subprocess.run([args.cc, '-std=gnu11', '-O2', '-Wall', '-Wextra', '-Werror', '-I', str(ROOT / 'runtime'),
                    str(src), '-o', str(exe)], check=True, timeout=60)
    for mode in ('default', 'linear'):
        subprocess.run([str(exe), mode], check=True, timeout=30)


if __name__ == '__main__':
    main()

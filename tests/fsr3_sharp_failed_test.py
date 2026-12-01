"""FSR 3.1 without the sharpening image (vk_fsr3.c make_images, sharp_failed_note).

When the image RCAS writes (G.sharp) cannot be made, FSR 3.1 keeps running without the sharpening: make_images returns
1, G.sharp stays empty, G.sharp_failed is set and the log says so once a run; the make-alone branch (same sizes) does
not try again every frame, and a full re-make (a size change) clears the flag and tries again. Another image failing
still fails FSR 3.1. With the sizes unchanged, toggling the sharpening makes or drops G.sharp alone and keeps the
history (G.first).

The real make_images, sharp_failed_note and all_images are cut out of the source, with G's and Img's own definitions,
and compiled with stubs for make_image (succeeds, except for one image the case names; counts its calls), drop_image
and rt_log (captures the lines). vk_fsr3_record's gate on G.sharp.view records Vulkan commands and is not covered here.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from nvn2_compute_c0_test import function

ROOT = Path(__file__).resolve().parents[1]

FIXTURE = r'''
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
typedef uint64_t VkImage, VkImageView, VkDescriptorSetLayout, VkPipelineLayout, VkPipeline, VkSampler, VkBuffer;
typedef uint64_t VmaAllocation, VkDeviceSize;
typedef int VkFormat;
enum { VK_FORMAT_R8_UNORM = 1, VK_FORMAT_R16_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16G16B16A16_SFLOAT,
       VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_UINT, VK_FORMAT_R32G32B32A32_SFLOAT,
       VK_FORMAT_R16_SNORM };
#define PASS_COUNT 4
#define VK_NULL_HANDLE 0
@DEFS@
static uint32_t max_u(uint32_t a, uint32_t b) { return a > b ? a : b; }

static const Img *fail_at;   // the image make_image refuses
static int make_calls, sharp_calls, drop_calls;
static char lines[32][256];
static int nlines, sharp_lines;
static void rt_log(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    if (nlines < 32) vsnprintf(lines[nlines], sizeof lines[0], fmt, ap);
    va_end(ap);
    sharp_lines += !strcmp(lines[nlines],
        "fsr3: the image for RCAS sharpening could not be made: FSR 3.1 runs without the sharpening");
    nlines++;
}
static int make_image(Img *t, VkFormat fmt, uint32_t w, uint32_t h, uint32_t levels) {
    (void)fmt, (void)levels;
    make_calls++;
    sharp_calls += t == &G.sharp;
    if (t == fail_at) return 0;
    t->image = 1, t->view = 1, t->w = w, t->h = h;
    return 1;
}
static void drop_image(Img *t) {
    drop_calls++;
    memset(t, 0, sizeof *t);
}
@FUNCS@
static unsigned failures;
static void check(int ok, const char *what) {
    if (!ok) failures++, fprintf(stderr, "FAIL %s\n", what);
}
static void reset(void) { make_calls = sharp_calls = drop_calls = 0; }
#define S1 640, 360, 1280, 720
#define S2 800, 450, 1600, 900
#define S3 960, 540, 1920, 1080
#define S4 320, 180, 640, 360

int main(void) {
    int r;
    // 1: the first full make, G.sharp refused
    fail_at = &G.sharp;
    r = make_images(S1, 1);
    check(r == 1, "1: a refused G.sharp does not fail FSR 3.1");
    check(!G.sharp.image && G.sharp_failed == 1, "1: G.sharp empty, sharp_failed set");
    check(G.output.image && G.first == 1, "1: the other images were made");
    check(sharp_lines == 1, "1: exactly one log line with the exact text (rt_log counts the lines equal to it)");
    // 2: the same sizes again: no attempt, no new line
    reset();
    int before = nlines;
    r = make_images(S1, 1);
    check(r == 1 && make_calls == 0 && nlines == before, "2: no attempt every frame, no new line");
    // 3: toggled off and on at the same sizes: the flag holds
    reset();
    r = make_images(S1, 0);
    check(r == 1 && make_calls == 0, "3: off at S1 returns 1, no make");
    r = make_images(S1, 1);
    check(r == 1 && make_calls == 0 && nlines == before && G.sharp_failed == 1, "3: on again, still no attempt");
    // 4: a size change makes everything again, G.sharp succeeds
    fail_at = NULL;
    reset();
    r = make_images(S2, 1);
    check(r == 1 && make_calls > 1 && sharp_calls == 1, "4: a full make, G.sharp tried once");
    check(G.sharp_failed == 0 && G.sharp.image && G.sharp_new == 0,
          "4: sharp_failed cleared, G.sharp made, sharp_new 0");
    // 5: sharpening off at the same sizes: G.sharp dropped, history kept
    G.first = 0;
    reset();
    r = make_images(S2, 0);
    check(r == 1 && !G.sharp.image && make_calls == 0 && G.first == 0, "5: G.sharp dropped alone, history kept");
    // 6: on again: G.sharp made alone
    reset();
    r = make_images(S2, 1);
    check(r == 1 && G.sharp.image && make_calls == 1 && sharp_calls == 1 && G.sharp_new == 1 && G.first == 0,
          "6: G.sharp made alone, sharp_new set, nothing else made, history kept");
    // 7: off, then on with G.sharp refused: no second line
    G.sharp_new = 0;
    r = make_images(S2, 0);
    check(r == 1, "7: off");
    fail_at = &G.sharp;
    before = nlines;
    r = make_images(S2, 1);
    check(r == 1 && G.sharp_failed == 1 && !G.sharp.image && G.first == 0,
          "7: refused alone: 1, flag set, history kept");
    check(sharp_lines == 1 && nlines == before, "7: no second line (once a run)");
    // 8: another image refused: FSR 3.1's own images still fail it
    fail_at = &G.output;
    r = make_images(S3, 1);
    check(r == 0, "8: a refused G.output fails make_images");
    check(!G.output.image && !G.sharp.image && G.rw == 0, "8: everything dropped");
    // 9: sharpening off at a full make
    fail_at = NULL;
    r = make_images(S4, 0);
    check(r == 1 && !G.sharp.image && G.output.image, "9: no G.sharp without the setting, returns 1");
    printf("fsr3 sharp image: %u failures\n", failures);
    return failures != 0;
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cc', default=os.environ.get('CC') or shutil.which('clang') or shutil.which('gcc'))
    parser.add_argument('--root', default=str(ROOT), help='the tree to test (default: this one)')
    args = parser.parse_args()
    if not args.cc:
        parser.error('pass --cc with a C compiler')
    source = (Path(args.root) / 'runtime/vk_fsr3.c').read_text(encoding='utf-8')
    if 'sharp_failed' not in source:
        print('vk_fsr3.c has no sharp_failed: a refused RCAS image still fails FSR 3.1')
        return 1
    macros = '\n'.join(next(line for line in source.splitlines() if line.startswith(f'#define {name} '))
                       for name in ('SPD_STORED_MIPS', 'MAX_LEVELS', 'RING'))
    start = source.index('typedef struct {\n    VkDescriptorSetLayout set;')
    pipe = source[start:source.index('} Pipe;') + len('} Pipe;')]
    img = source[source.index('typedef struct {\n    VkImage image;'):source.index('} Img;') + len('} Img;')]
    state = source[source.index('static struct {\n    int tried, ok, wave, failed;'):source.index('} G = {.wave = 1};')
                   + len('} G = {.wave = 1};')]
    defs = '\n'.join([macros, pipe, img, state])
    funcs = '\n'.join(function(source, start) for start in (
        'static void sharp_failed_note(', 'static Img *const *all_images(', 'static int make_images('))
    with tempfile.TemporaryDirectory() as temp:
        src = Path(temp) / 'fixture.c'
        src.write_text(FIXTURE.replace('@DEFS@', defs).replace('@FUNCS@', funcs), encoding='utf-8')
        for opt in ('-O0', '-O2'):
            exe = Path(temp) / ('fixture' + opt + ('.exe' if os.name == 'nt' else ''))
            cmd = [args.cc, '-std=gnu11', opt, '-Wall', '-Wextra', '-Werror', str(src), '-o', str(exe), '-lm']
            built = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if built.returncode:
                print(built.stdout + built.stderr)
                return built.returncode
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
            print(opt, run.stdout + run.stderr, end='')
            if run.returncode:
                return run.returncode
    return 0


if __name__ == '__main__':
    sys.exit(main())

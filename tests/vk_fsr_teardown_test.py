"""The window scaling's passes and their teardown (vk_fsr.c ensure_locked, vk_fsr_release, vk_fsr_destroy).

FSR 3.1's RCAS queues packets on the replay thread with the passes (pipeline, sampler, layouts) of vk_fsr.c, and the
present releases at exit. vk_fsr_release (the present's release, both paths) must free only the present's own images
and source views; the passes go in vk_fsr_destroy (vk_device.c destroy_all, after the replay is drained and the device
idle) and are not made again afterwards.

The real functions and F's own definition are cut out of the source and compiled with stubs for init (it makes fake
handles and counts its calls), free_images and the vkDestroy calls (each handle may be destroyed once). Cases, with the
passes made: ensure_locked makes them once; vk_fsr_release frees the images and views, destroys no pass and leaves
ensure_locked at 1 without a new init; vk_fsr_destroy then destroys every pipeline, the sampler and both layouts
once, zeroes F and sets released; afterwards ensure_locked is 0 and never calls init. With the passes never made,
vk_fsr_destroy destroys nothing, sets released and ensure_locked is 0. A static check puts vk_fsr_destroy() after
vkDeviceWaitIdle in vk_device.c destroy_all.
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
#include <stdint.h>
#include <stdio.h>
#include <string.h>
typedef uint64_t VkImage, VkImageView, VkPipeline, VkSampler, VkPipelineLayout, VkDescriptorSetLayout, VmaAllocation;
typedef uint64_t VkDevice;
#define VK_NULL_HANDLE 0
typedef int VkFormat;
typedef void *PFN_vkCmdPushDescriptorSetKHR;
typedef struct { VkDevice device; } VkCtx;
typedef struct { int unused; } PlatMutex;
#define PLAT_MUTEX_INIT {0}
@DEFS@
static VkCtx the_ctx = {1};
static VkCtx *vk_ctx(void) { return &the_ctx; }
static int locks, unlocks;
static void plat_mutex_lock(PlatMutex *m) { (void)m; locks++; }
static void plat_mutex_unlock(PlatMutex *m) { (void)m; unlocks++; }

enum { H_EASU = 0x101, H_RCAS, H_WIN, H_WIN_PQ, H_SAMPLER = 0x201, H_LAYOUT = 0x301, H_DSL, H_VIEW = 0x1000 };
static int init_calls, free_images_calls;
static uint64_t destroyed[64];
static int ndestroyed, double_destroys;
static void note(uint64_t h) {
    for (int i = 0; i < ndestroyed; i++) double_destroys += destroyed[i] == h;
    if (ndestroyed < 64) destroyed[ndestroyed++] = h;
}
static int count(uint64_t h) {
    int n = 0;
    for (int i = 0; i < ndestroyed; i++) n += destroyed[i] == h;
    return n;
}
static void vkDestroyImageView(VkDevice d, VkImageView h, const void *a) { (void)d, (void)a, note(h); }
static void vkDestroyPipeline(VkDevice d, VkPipeline h, const void *a) { (void)d, (void)a, note(h); }
static void vkDestroySampler(VkDevice d, VkSampler h, const void *a) { (void)d, (void)a, note(h); }
static void vkDestroyPipelineLayout(VkDevice d, VkPipelineLayout h, const void *a) { (void)d, (void)a, note(h); }
static void vkDestroyDescriptorSetLayout(VkDevice d, VkDescriptorSetLayout h, const void *a) {
    (void)d, (void)a, note(h);
}
static void free_images(VkCtx *c) {
    (void)c;
    free_images_calls++;
    F.view[0] = F.view[1] = 0;
}
static int init(VkCtx *c) {
    (void)c;
    init_calls++;
    F.tried = 1;
    F.easu = H_EASU, F.rcas = H_RCAS, F.win = H_WIN, F.win_pq = H_WIN_PQ;
    F.sampler = H_SAMPLER, F.layout = H_LAYOUT, F.dsl = H_DSL;
    return F.ok = 1;
}
@FUNCS@
static unsigned failures;
static void check(int ok, const char *what) {
    if (!ok) failures++, fprintf(stderr, "FAIL %s\n", what);
}
static int zeroed(void) {
    static const unsigned char zero[sizeof F];
    return !memcmp(&F, zero, sizeof F);
}
static void balanced(const char *what) {
    check(locks == unlocks, what);
}

int main(int argc, char **argv) {
    int never = argc > 1 && !strcmp(argv[1], "never");
    if (never) {
        vk_fsr_destroy();
        balanced("never: the lock is released");
        check(ndestroyed == 0, "never: nothing destroyed");
        check(released == 1, "never: released is set");
        check(ensure_locked(&the_ctx) == 0, "never: ensure_locked is 0 after the destroy");
        check(init_calls == 0, "never: init is not called");
        printf("fsr teardown (never made): %u failures\n", failures);
        return failures != 0;
    }
    check(ensure_locked(&the_ctx) == 1, "ensure_locked makes the passes");
    check(ensure_locked(&the_ctx) == 1 && init_calls == 1, "ensure_locked makes them once");
    F.view[0] = 0x501, F.view[1] = 0x502;
    for (int i = 0; i < SLOTS; i++) F.src_view[i] = i < 3 ? H_VIEW + i : 0;

    vk_fsr_release();
    balanced("release: the lock is released");
    check(free_images_calls == 1 && !F.view[0] && !F.view[1], "release frees the images");
    for (int i = 0; i < 3; i++) check(count(H_VIEW + i) == 1, "release destroys each source view once");
    for (int i = 0; i < SLOTS; i++) check(F.src_view[i] == 0, "release clears the source views");
    check(count(H_EASU) + count(H_RCAS) + count(H_WIN) + count(H_WIN_PQ) == 0, "release destroys no pipeline");
    check(count(H_SAMPLER) + count(H_LAYOUT) + count(H_DSL) == 0, "release destroys no sampler or layout");
    check(F.rcas == H_RCAS && F.layout == H_LAYOUT, "release leaves the passes in F");
    check(released == 0, "release does not mark the passes released");
    check(ensure_locked(&the_ctx) == 1 && init_calls == 1, "ensure_locked still 1 after release, without a new init");

    vk_fsr_destroy();
    balanced("destroy: the lock is released");
    check(count(H_EASU) == 1 && count(H_RCAS) == 1 && count(H_WIN) == 1 && count(H_WIN_PQ) == 1,
          "destroy destroys each pipeline once");
    check(count(H_SAMPLER) == 1, "destroy destroys the sampler once");
    check(count(H_LAYOUT) == 1 && count(H_DSL) == 1, "destroy destroys both layouts once");
    for (int i = 0; i < 3; i++) check(count(H_VIEW + i) == 1, "no source view destroyed twice");
    check(double_destroys == 0, "no handle destroyed twice");
    check(zeroed(), "destroy zeroes F");
    check(released == 1, "destroy sets released");
    check(ensure_locked(&the_ctx) == 0, "ensure_locked is 0 after the destroy");
    check(init_calls == 1, "ensure_locked never calls init after the destroy");
    printf("fsr teardown: %u failures\n", failures);
    return failures != 0;
}
'''


def run(cc, temp, source, mode):
    defs = source[source.index('#define SLOTS'):source.index('static int released;') + len('static int released;')]
    funcs = '\n'.join(function(source, start) for start in (
        'static int ensure_locked(', 'void vk_fsr_release(', 'void vk_fsr_destroy('))
    src = Path(temp) / 'fixture.c'
    src.write_text(FIXTURE.replace('@DEFS@', defs).replace('@FUNCS@', funcs), encoding='utf-8')
    for opt in ('-O0', '-O2'):
        exe = Path(temp) / ('fixture' + opt + ('.exe' if os.name == 'nt' else ''))
        built = subprocess.run([cc, '-std=gnu11', opt, '-Wall', '-Wextra', '-Werror', str(src), '-o', str(exe)],
                               capture_output=True, text=True, timeout=60)
        if built.returncode:
            print(built.stdout + built.stderr)
            return built.returncode
        out = subprocess.run([str(exe)] + mode, capture_output=True, text=True, timeout=60)
        print(opt, out.stdout + out.stderr, end='')
        if out.returncode:
            return out.returncode
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cc', default=os.environ.get('CC') or shutil.which('clang') or shutil.which('gcc'))
    parser.add_argument('--root', default=str(ROOT), help='the tree to test (default: this one)')
    args = parser.parse_args()
    if not args.cc:
        parser.error('pass --cc with a C compiler')
    root = Path(args.root)
    source = (root / 'runtime/vk_fsr.c').read_text(encoding='utf-8')
    device = (root / 'runtime/vk_device.c').read_text(encoding='utf-8')
    body = function(device, 'static void destroy_all(')
    if 'vk_fsr_destroy()' not in body or body.index('vk_fsr_destroy()') < body.index('vkDeviceWaitIdle'):
        print('vk_device.c destroy_all does not call vk_fsr_destroy() after vkDeviceWaitIdle')
        return 1
    if 'void vk_fsr_destroy(' not in source:
        print('vk_fsr.c has no vk_fsr_destroy')
        return 1
    with tempfile.TemporaryDirectory() as temp:
        for mode in ([], ['never']):
            code = run(args.cc, temp, source, mode)
            if code:
                return code
    return 0


if __name__ == '__main__':
    sys.exit(main())

"""Exercise Vulkan present failure and recovery with a fake driver, without a window, GPU or game files."""
import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Window, renderer and driver entry points outside the fixture. Each stub evaluates its arguments and returns a
# zero of the declared return type. Calls whose arguments or outcomes matter have typed implementations in the test.
STUBS = """
cfg_get cfg_version gfx_window_apply_settings gfx_window_dpi gfx_window_exiting gfx_window_start
hdr_native_on hdr_trace_on menu_overlay_draw menu_overlay_frame menu_vk_release perf_gpu_timing
perf_present_gpu plat_rmutex_lock plat_rmutex_unlock rc_vkCmdBeginRendering rc_vkCmdBlitImage rc_vkCmdClearColorImage
rc_vkCmdCopyImageToBuffer rc_vkCmdEndRendering rc_vkCmdPipelineBarrier2 rc_vkCmdResetQueryPool rc_vkCmdWriteTimestamp
res_fov_live rt_fatal rt_log rt_write_png vkAllocateCommandBuffers vkBeginCommandBuffer vkCreateCommandPool
vkCreateImageView vkDestroyCommandPool vkDestroyFence vkDestroyImageView vkDestroySemaphore
vkDestroySurfaceKHR vkDestroySwapchainKHR vkDeviceWaitIdle vkEndCommandBuffer vkGetQueryPoolResults
vkResetCommandBuffer vkResetFences vk_color_record vk_color_release vk_crt_idle vk_crt_record
vk_crt_release vk_crumb vk_device_fault_report vk_dlssg_release vk_fg_release vk_fsr3fi_release vk_fsr_record
vk_fsr_release vk_hdr_metadata vk_hdr_mid vk_hdr_off vk_hdr_record vk_hdr_release vk_hdr_surface_format
vk_hdr_to_srgb8 vk_hdr_ui_compose vk_hdr_ui_target vk_init vk_present_drain vk_smaa_record vk_smaa_release vk_ts_pool
vmaCreateBuffer vmaCreateImage vmaDestroyBuffer vmaDestroyImage vmaInvalidateAllocation
wsys_minimized wsys_open wsys_surface
""".split()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cc', required=True)
    parser.add_argument('--deps', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=ROOT / 'build/tests/vk-present-recovery')
    args = parser.parse_args()
    include = args.deps / 'include' if (args.deps / 'include').is_dir() else args.deps
    args.out.mkdir(parents=True, exist_ok=True)
    stubs = args.out / 'vk_present_recovery_stubs.h'
    stubs.write_text('static void ignore_args(int unused, ...) { (void)unused; }\n' +
                     ''.join(f'#define {name}(...) (ignore_args(0, ##__VA_ARGS__), '
                             f'(__typeof__(({name})(__VA_ARGS__)))0)\n' for name in STUBS), encoding='utf-8')
    for opt in ('-O0', '-O2'):
        exe = args.out / f'present-recovery-{opt[1:]}.exe'
        subprocess.run([args.cc, '-std=gnu11', opt, '-Wall', '-Wextra', '-Werror', '-I', str(ROOT / 'runtime'),
                        '-I', str(include), '-I', str(include / 'vma'), '-I', str(args.out),
                        str(ROOT / 'tests/vk_present_recovery_test.c'), '-o', str(exe)], check=True, timeout=120)
        subprocess.run([str(exe)], check=True, timeout=20)


if __name__ == '__main__':
    main()

// Interface of the host runtime: guest memory, modules, kernel, IPC, file system and boot.
//
// Guest addresses are host addresses. Every guest-visible region lies below 2^39 (IPC buffer descriptors carry 39
// address bits). Fixed parts of the guest address map:
//   modules           MOD_<X>_BASE from layout.h, from 0x70_0000_0000
//   kernel region     RT_KERNEL_BASE, 256 MiB: TLR, TLS blocks, host objects the guest reads (mem_kernel_alloc)
//   host functions    RT_HOSTFN_BASE, 1 MiB, never accessible: synthetic addresses of host functions
// The stack, heap and alias regions are placed at start-up (mem_layout).
#pragma once
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "cpu.h"
#include "dispatch.h"

// ---- logging and results
void rt_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));   // "[host] <msg>\n" to the log, one write
// The log is stderr plus, in a game run whose stderr is not a file, logs\dkb.log next to dkb.exe (main.c log_open).
// rt_logf and rt_log_raw write to both without the prefix and the newline: crash reports, fatal errors, guest output.
void rt_logf(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void rt_vlogf(const char *fmt, va_list ap);
void rt_log_raw(const char *p, size_t n);
const char *rt_log_path(void);                  // the log file, NULL when this run writes none
enum { RT_TRACE_SVC = 1, RT_TRACE_HOSTCALL = 2, RT_TRACE_IPC = 4, RT_TRACE_FS = 8, RT_TRACE_GFX = 16, RT_TRACE_PERF = 32,
       RT_TRACE_SCHED = 64, RT_TRACE_AUDIO = 128, RT_TRACE_PRESENT = 256, RT_TRACE_CODEC = 512 };
extern unsigned rt_trace;                       // from DKB_TRACE=svc,host,ipc,fs,gfx,perf,sched,audio,present,codec (or all)
// prof_win.c: DKB_PROFILE=<path> sampling profiler; DKB_TRACE=perf frame timing (waits of the render thread)
// PERF_TEX: texture uploads on the render thread (deswizzle, decode, staging), PERF_ASTC included
enum { PERF_PACE, PERF_FENCE, PERF_DRAIN, PERF_PIPE, PERF_XLATE, PERF_TEX, PERF_ASTC, PERF_N };
void prof_start(void);
void prof_write(void);                          // idempotent; boot.c calls it before _exit
uint64_t perf_begin(void);                      // start time of a wait; pair with perf_end
void perf_end(int kind, uint64_t t0);           // counts render-thread time only
void perf_replay(uint64_t t0);                  // replay (NVN -> Vulkan recording) time on any thread, waits inside it included
// DKB_TRACE=perf: the replay of a slow frame by part (perf.c, "replay by part"). submit_record (vk_sync.c) brackets its
// recording with perf_ph_replay_begin/end; inside, each part named here is timed on the recording thread, every
// perf_begin/perf_end pair among them (the PERF_ kinds above keep their numbers), and each part's time is its own, the
// named parts inside it taken out. The rest of the replay is printed as such. perf_ph_begin returns 0 on a thread that is
// not recording or with the trace off, and perf_ph_end does nothing then; perf_ph_begin_cpu also takes the thread's CPU
// time, for the parts where waiting and working are to be told apart.
enum { PERF_PH_IMPORT = PERF_N, PERF_PH_MIRROR, PERF_PH_MIRROR_BEGIN, PERF_PH_MSYNC, PERF_PH_WW, PERF_PH_SHADER,
       PERF_PH_IMAGE, PERF_PH_DLSS_CREATE, PERF_PH_DLSS_EVAL, PERF_PH_TEMPORAL, PERF_PH_SPIRV_HASH, PERF_PH_SLICE_START,
       PERF_PH_SLICE_WAIT, PERF_PH_SUBMIT, PERF_PH_USNAP, PERF_PH_BUDGET, PERF_PH_PROLOGUE, PERF_PH_MIRROR_END,
       PERF_PH_WB_LISTS, PERF_PH_ST_SPLIT, PERF_PH_WB_HELD, PERF_PH_N };
int perf_ph_replay_begin(void);                 // returns what perf_ph_replay_end takes
void perf_ph_replay_end(int prev);
int perf_ph_worker_begin(void);                 // a slice worker records a slice: its parts go to a bank of their own
void perf_ph_worker_end(int prev);
uint64_t perf_ph_begin(void);
uint64_t perf_ph_begin_cpu(void);
void perf_ph_end(int part, uint64_t t0);
// A pass the replay recorded unsliced because its targets had no history (vk_exec.c vk_exec_pass_end): its time,
// with the parts inside it, for the same line.
void perf_ph_unsliced(uint64_t ns, uint32_t draws);
// Running totals after a replay: draws and dispatches recorded, descriptor pools taken and created (the per-draw cost
// and pool line of DKB_TRACE=perf).
void perf_replay_totals(uint64_t draws, uint64_t pools_taken, uint64_t pools_created);
void perf_replay_thread(void);                  // the calling thread replays for the render thread: perf_end counts its waits
void perf_main_thread(void);                    // the calling thread is the guest main thread (DKB_PROFILE_MAIN)
// Events per 60-frame window: graphics pipelines finished by the background workers, draws skipped while pending,
// first texture uploads and re-uploads after CPU writes, draws skipped while a shader translates in the background,
// draws that waited for their pending pipeline and got it, draws into a target the previous frame did not render that
// waited for their pending shader or pipeline instead of being skipped (vk_exec_draw.c prepare_draw). The rest feed only
// the flight recorder (flight.c): graphics pipelines created on any thread, texture images created, images created at an
// address where a live image of another descriptor already starts, write-backs done and skipped because the CPU
// rewrote the storage after the GPU render (vk_texture.c vk_texture_write_back).
enum { PERF_CNT_PIPE_ASYNC, PERF_CNT_PIPE_SKIP, PERF_CNT_TEX_UP, PERF_CNT_TEX_REUP, PERF_CNT_SHADER_SKIP,
       PERF_CNT_PIPE_WAIT, PERF_CNT_ONESHOT_WAIT, PERF_CNT_PIPE_BUILT, PERF_CNT_TEX_NEW, PERF_CNT_TEX_ALIAS,
       PERF_CNT_WB, PERF_CNT_WB_SKIP, PERF_CNT_N };
void perf_count(int kind);
// The Debug tab's totals (ui/menu.cpp): draws recorded by the replay and graphics pipelines built, running since the
// overlay's counting started (the tab turns it on); pipeline jobs queued or running; stalls the watchdog reported.
void perf_debug_totals(uint64_t *draws, int64_t *pipes_built);
uint32_t vk_pipeline_inflight(void);   // vk_pipeline.c
uint32_t kern_stall_count(void);       // kernel.c
// DKB_TRACE=perf: a contended acquire of one of the replay's shared locks waited ns (callers time only after a failed
// try). The perf line counts the waits over 100 us per lock and the longest: slices of parallel passes stalled for
// milliseconds now and then, and a lock held by another thread is one cause.
enum { PERF_LOCK_TEXTURE, PERF_LOCK_POOL, PERF_LOCK_MIRROR, PERF_LOCK_GEN, PERF_LOCK_N };
void perf_lock_wait(int lock, uint64_t ns);
void perf_present(uint64_t frame);
void perf_summary_flush(void);                  // prints the frame-time summary of the running period (exit); the 60 s lines come from perf_present
void gfx_exit_log(void);                        // back end's lines for the exit summary (weak no-op in prof_win.c)
int vk_backend_selftest(void);                  // replay write-back deduplication cases; failures (vk_backend.c)
void perf_gpu_wait(uint64_t t0);                // a wait for a GPU fence ended (any thread; the render thread's also counts as PERF_FENCE)
// GPU side of the 60-frame perf line, filled by the graphics back end when it set perf_gpu_stats. gpu_ns: GPU busy time
// since the previous call (timestamp queries, overlaps counted once), have_gpu 0 when the device has no timestamps.
typedef struct {
    int have_gpu, have_vram, vram_exact;
    uint64_t gpu_ns, gpu_parts, gpu_missed;     // busy time, submission parts timed, parts left untimed
    uint64_t vram_used, vram_budget;
    uint64_t up_gpu_ns, up_timed, up_batches, up_wait_ns, up_bytes;   // upload batches (vk_memory.c, vk_upload_perf)
} PerfGpu;
extern void (*perf_gpu_stats)(PerfGpu *out);
// The performance overlay (perfmon.c): mode 0 off, 1 fps, 2 full. While it is on, perf_present hands every frame to
// perfmon_frame; full also takes the event counts (perf_count) and the GPU timestamps as DKB_TRACE=perf does.
void perf_set_overlay(int mode);
int perf_gpu_timing(void);                      // GPU timestamps wanted: DKB_TRACE=perf or the full overlay
void perf_gpu_busy(uint64_t ns);                // GPU busy time of a timed submission part (vk_sync.c, any thread)
void perf_present_gpu(uint64_t ns);             // GPU time of one present submission (vk_present.c), for the perf line
uint64_t perf_gpu_busy_total(void);             // its running total (the overlay's GPU time per frame)
#define RT_RESULT(module, desc) ((uint32_t)(module) | ((uint32_t)(desc) << 9))
void rt_sha256(const void *p, size_t n, uint8_t out[32]);   // BCrypt; fatal if the provider fails

// ---- guest address map (fixed part)
#define RT_ADDRESS_LIMIT (1ull << 39)
#define RT_KERNEL_BASE 0x7010000000ull
#define RT_KERNEL_SIZE 0x10000000ull
#define RT_HOSTFN_BASE 0x7020000000ull
// The game's application/program id (main.npdm ACI0): Donkey Kong Bananza. GetInfo 18 returns it and save data is
// kept for it alone.
#define RT_APPLICATION_ID 0x040074a01bf12000ull
#define RT_HOSTFN_SIZE 0x100000ull

// ---- AAPCS64 argument access for host functions (section 2.2)
static inline uint64_t arg_x(const Cpu *c, int i) { return i < 8 ? c->x[i] : LD64(c->sp + 8 * (uint64_t)(i - 8)); }
static inline void *arg_p(const Cpu *c, int i) { return (void *)(uintptr_t)arg_x(c, i); }
static inline float arg_s(const Cpu *c, int i) { uint32_t b = (uint32_t)c->v[i]; float f; memcpy(&f, &b, 4); return f; }
static inline double arg_d(const Cpu *c, int i) { uint64_t b = (uint64_t)c->v[i]; double d; memcpy(&d, &b, 8); return d; }
static inline void ret_x(Cpu *c, uint64_t v) { c->x[0] = v; }
static inline void ret_s(Cpu *c, float f) { uint32_t b; memcpy(&b, &f, 4); c->v[0] = b; }
static inline void ret_d(Cpu *c, double d) { uint64_t b; memcpy(&b, &d, 8); c->v[0] = b; }

// ---- host functions (hostfn.c)
// Every host function is a GuestFn at a synthetic address RT_HOSTFN_BASE + 16*i. It runs on the calling guest thread,
// may clobber x0-x18, v0-v7, v16-v31, must preserve x19-x29, sp, v8-v15, tpidr, and returns to the guest BL site with
// a C return. On entry c->pc holds the function's own synthetic address.
typedef struct { const char *name; GuestFn fn; } RtHostEntry;
#define RT_CAT2(a, b) a##b
#define RT_CAT(a, b) RT_CAT2(a, b)
// File-scope declarations; fn must be declared before. The loader binds them by symbol name. The entries of every
// object file meet in one section per kind, which hostfn.c walks: on PE/COFF ".ovr$m", which the linker sorts between
// hostfn.c's ".ovr$a" and ".ovr$z" markers; on ELF "dkb_ovr", which the linker brackets with __start_dkb_ovr and
// __stop_dkb_ovr; on Mach-O "__DATA,__dkb_ovr", which ld64 brackets with section$start$__DATA$__dkb_ovr and
// section$end$__DATA$__dkb_ovr.
#ifdef _WIN32
#define RT_HOST_SECTION(kind) section("." #kind "$m")
#elif defined(__APPLE__)
#define RT_HOST_SECTION(kind) section("__DATA,__dkb_" #kind)
#else
#define RT_HOST_SECTION(kind) section("dkb_" #kind)
#endif
#define HOST_OVERRIDE(sym, fn) /* replaces sym in every GOT/GLOB_DAT/ABS64 of every module */                  \
    __attribute__((used, RT_HOST_SECTION(ovr))) static const RtHostEntry RT_CAT(rt_ovr_, __COUNTER__) = {sym, fn}
#define HOST_OBSERVER(sym, fn) /* JUMP_SLOT only; fn calls rt_original(c) */                                    \
    __attribute__((used, RT_HOST_SECTION(obs))) static const RtHostEntry RT_CAT(rt_obs_, __COUNTER__) = {sym, fn}
uint64_t hostfn_register(const char *name, GuestFn fn);    // synthetic address; before hostfn_seal only. The same
                                                           // (name, fn) pair returns the same address
GuestFn hostfn_override(const char *name);                 // NULL if none
GuestFn hostfn_observer(const char *name);                 // NULL if none
void hostfn_add_override(const char *name, GuestFn fn);    // an override outside the linker table (probes); before
                                                           // ldr_load
const char *hostfn_name(uint64_t addr);                    // name registered at a synthetic address, NULL if none
void hostfn_seal(void);                                    // build the dispatch table (rt_dispatch_init over every
                                                           // linked module); idempotent; registration ends here
void hostfn_ab_sync(int ab_side);                          // DKB_HOSTFN_FAST=ab: switch fast dispatch on A/B flips
uint64_t hostfn_calls(void);                               // host-function calls so far, all threads
void hostfn_report(void);                                  // call count per host function to stderr, busiest first
int hostfn_table_size(int observers);                      // linked HOST_OVERRIDE (0) / HOST_OBSERVER (1) entries
const char *hostfn_table_name(int observers, int i);       // symbol of linked entry i, NULL past the end
uint64_t rt_original(Cpu *c);                              // inside an observer: call the guest definition with the
                                                           // current x0..x7, return x0. Uses c->pc, so call it before
                                                           // anything that changes c->pc (rt_call restores it)
uint64_t rt_call(Cpu *c, uint64_t fn, int n, ...);         // host -> guest, section 2.3. n <= 8 arguments, each read
                                                           // as uint64_t: cast every argument. Seals the dispatch
                                                           // table on first use. Sets x30 = RT_RET_HOST, restores
                                                           // x30 and pc, returns x0. Does not touch sp
#define RT_RET_HOST 0x70200ff000ull                        // x30 sentinel inside the host-function window; a jump to
                                                           // it is a named fatal

// ---- guest memory (memory.c)
typedef struct { uint64_t base, size; } RtRange;
typedef struct { RtRange aslr, stack, heap, alias, kernel, hostfn; uint64_t pool; } RtGuestLayout;
typedef struct { uint64_t base, size; uint32_t state, attr, perm, ipc, device, pad; } RtMemoryInfo;   // Horizon layout
void mem_init(void);                                       // reserve every region; on a collision re-run the process
                                                           // (up to 20 times, DKB_REEXEC), then fatal
const RtGuestLayout *mem_layout(void);
uint32_t mem_set_heap_size(uint64_t size, uint64_t *addr);                      // 0x01
uint32_t mem_set_permission(uint64_t a, uint64_t n, uint32_t perm);             // 0x02
uint32_t mem_set_attribute(uint64_t a, uint64_t n, uint32_t mask, uint32_t at); // 0x03
uint32_t mem_map(uint64_t dst, uint64_t src, uint64_t n);                       // 0x04
uint32_t mem_unmap(uint64_t dst, uint64_t src, uint64_t n);                     // 0x05
uint32_t mem_query(uint64_t a, RtMemoryInfo *out);                              // 0x06
uint32_t mem_map_physical(uint64_t a, uint64_t n);                              // 0x2C
uint32_t mem_unmap_physical(uint64_t a, uint64_t n);                            // 0x2D
int mem_info(uint32_t id, uint64_t *out);                  // GetInfo memory ids 2-7, 12-17, 21, 22, 28; 0 if not a memory id
void *mem_kernel_alloc(uint64_t size, uint64_t align);     // zeroed, guest-visible, in the kernel region; align <= 64 KiB
uint64_t mem_written_pages(uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max);
                                                           // GetWriteWatch(RESET): fills pages[] (4 KiB addresses)
                                                           // with the pages of [addr, addr+size) written since the
                                                           // last call, returns their count (at most max; a page
                                                           // past max stays reported next time). The range must lie
                                                           // inside the stack/heap block or the alias region
                                                           // (write watch); otherwise returns UINT64_MAX
uint64_t mem_written_peek(uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max);
                                                           // the same without the reset: the bits stay for the next
                                                           // mem_written_pages (verify checks only)
int mem_freeze(uint64_t a);                                // makes the 2 MiB region at a (2 MiB aligned, watched,
                                                           // committed PAGE_READWRITE) read-only until a write or
                                                           // mem_thaw thaws it; 1 frozen (or already), 0 refused
int mem_frozen(uint64_t a);                                // the 2 MiB region of a is frozen: no page in it changed
                                                           // since its freeze
// Thaws the regions over [a, a+n) for good: mem_freeze refuses them.
void mem_freeze_exclude(uint64_t a, uint64_t n);
// Called by mem_thaw, before its lock, for a range with such regions.
void mem_thaw_hook(void (*fn)(uint64_t a, uint64_t n));
// Called by memory.c after decommitting [a, a+n) (under memory.c's lock, after frz_lock is released).
void mem_decommit_hook(void (*fn)(uint64_t a, uint64_t n));
void mem_thaw(uint64_t a, uint64_t n);                     // makes the frozen regions over [a, a+n) writable again;
                                                           // before a kernel write (file read) into guest memory
int mem_guest_readable(uint64_t a, uint64_t n);            // 1 a read of [a, a+n) succeeds (heap, mapped alias pages;
                                                           // GPU-owned staged pages fault into the fetch), 0 it may
                                                           // not, -1 not guest heap or alias memory; from memory.c's
                                                           // own map, no system call
void mem_touch_stats(uint64_t out[4]);                     // mem_touch totals: calls, 64 KiB chunks the commit map
                                                           // answered, chunks queried, map errors (DKB_TOUCH_MAP=verify)
void mem_touch(uint64_t a, uint64_t n);                    // commits the lazy guest heap (DKB_HEAP_LAZY) over [a, a+n)
                                                           // before a kernel or driver access; no-op otherwise
// Read probe (memory.c, DKB_STAGED_READ_PROBE, Windows only): mem_probe_on reads the switch once; mem_probe_protect
// makes the pages of a range PAGE_NOACCESS until their first access, which is counted; mem_probe_release lifts it
// uncounted; mem_probe_copy copies guest memory without lifting it; mem_probe_log logs the counts (final: the totals).
int mem_probe_on(void);
void mem_probe_protect(uint64_t a, uint64_t n);
void mem_probe_release(uint64_t a, uint64_t n);
void mem_probe_copy(void *dst, uint64_t src, uint64_t n);
void mem_probe_log(uint64_t frame, int final);
extern volatile uint64_t mem_probe_frame;                  // the present being made (vk_mem_census)
// GPU-owned pages (memory.c, vk_memory.c staged mirror with DKB_STAGED_WB=fault, Windows only): mem_guard_own makes a
// page PAGE_NOACCESS (1 when it changed the protection); its first access, or a kernel-path release (mem_thaw,
// mem_touch, plat_mem_read), calls the hook with the page read-write and claimed, and the hook fetches the GPU's bytes
// and calls mem_guard_clear. mem_guard_tryclaim claims another owned page the same way (0: not owned or busy).
// mem_guard_state: 1 owned, 2 being settled, 0 neither. mem_guard_drop opens a range's owned pages without fetching
// (the pool goes away) and returns how many; *claimed: the pages it left to the threads that claim them. mem_thaw_keep
// is mem_thaw without settling guarded pages.
void mem_guard_hook(int (*fetch)(uint64_t page, int write, uint64_t rip, int kernel));
int mem_guard_own(uint64_t p);
int mem_guard_own_range(uint64_t a, uint64_t n, int *failed);   // mem_guard_own over a range, one protection per run
int mem_guard_tryclaim(uint64_t p);
void mem_guard_clear(uint64_t p);
int mem_guard_state(uint64_t a);
int mem_guard_drop(uint64_t a, uint64_t n, int *claimed);
void mem_thaw_keep(uint64_t a, uint64_t n);
void mem_touch_keep(uint64_t a, uint64_t n);               // mem_touch without settling guarded pages
void mem_commit_later(uint64_t a, uint64_t n);             // mem_touch_keep over [a, a+n) on a thread of its own, about
                                                           // 2 s later (a staged pool, never imported); no-op without
                                                           // DKB_HEAP_LAZY
void mem_commit_later_stats(uint64_t out[4]);              // since the last call: ranges, bytes, ns, ranges dropped
void mem_commit_report(const char *when);                  // logs where the process's commit goes (DKB_MEM_REPORT)
void mem_freeze_stats(uint64_t *frozen, uint64_t *freezes, uint64_t *fault_thaws, uint64_t *other_thaws);
                                                           // regions frozen now; freezes and thaws since the last call
#define MEM_FRZ_NO_N 4
void mem_freeze_refusals(uint64_t out[MEM_FRZ_NO_N]);     // mem_freeze's refusals since the last call: a guarded page,
                                                           // held after a thaw, never frozen, page states (memory.c)
void mem_kernel_free(void *p, uint64_t size);              // TLR/TLS reuse after thread exit

// ---- modules (loader.c)
typedef struct {
    const char *name; uint64_t base, size, text_end, data_off;   // text_end, data_off: offsets from base
    uint64_t init, init_array, init_array_size, ctor_flag;  // absolute guest addresses; init_array_size in bytes
} RtLoaded;
void ldr_load(const char *exefs_dir);                      // load, relocate (overrides applied), seal; once
int ldr_count(void);
const RtLoaded *ldr_module(int i);                         // order: main, subsdk0, sdk
uint64_t ldr_symbol(const char *name);                     // exported definition, 0 if none
uint64_t ldr_plt_stub(const char *module, const char *name); // PLT stub whose GOT slot holds name, 0 if none
const char *ldr_describe(uint64_t a, char *buf, int n);    // "main+0x1234 (symbol+0x10)", "host <name>", or the address
// DKB_HDR_TRACE=1 (ov_gfx.c): hdr_trace_on is the setting. hdr_trace_hit counts a call of the named HDR/colour-space
// API and, for the first 20 and then every 600th, logs "hdr-trace: <name> #<count> from <caller>" and returns 1 so the
// caller may log its arguments; 0 when off.
int hdr_trace_on(void);
int hdr_trace_hit(const Cpu *c, const char *name);
// Logs the first 64 bytes at p (a guest metadata struct) as hex, "null" or "not readable"; call after a hdr_trace_hit
// that returned 1.
void hdr_trace_dump(const char *name, const void *p);
// DKB_HDR_NATIVE=1 in effect (ov_gfx.c): the setting, on game 3.2.0 with hdr = 1. Read once.
int hdr_native_on(void);
// The peak in nits the game last said its HDR picture reaches (SetLayerNextHdrExtendedContentLuminanceRangeMetadata),
// 0 before it said one (ov_gfx.c). Any thread.
int hdr_game_content_peak(void);
uint8_t *ldr_read_verified(const char *dir, const char *file, size_t *len);   // whole file, SHA-256 checked against
                                                           // modules.c (fatal on mismatch); free() it

// Written by tools/build_game.py into build/<version>/modules.c.
typedef struct { const char *file, *sha256; } RtFileHash;
extern const RtFileHash rt_exefs_sha256[];                 // tools/data/expected-<version>.json "exefs_sha256"
extern const int rt_exefs_sha256_count;
// Code patches of mods (installer/exefs_patch.py, docs/mods.md): bytes written into a module's guest image right after
// it is loaded. Setup records them in gen/exefs_patches.json; the table is empty (count 0) without patches.
typedef struct { const char *module; uint32_t offset, size; const uint8_t *data; } RtModPatch;
extern const RtModPatch rt_mod_patches[];
extern const int rt_mod_patch_count;
extern const char rt_default_exefs[], rt_default_romfs[], rt_default_profile[];
extern const int rt_game_version;                          // the game build: 111 (1.1.1), 121 (1.2.1) or 143 (1.4.3)
extern const char rt_game_target[];                        // build target, including dkb100 and dkb458752
extern const char rt_game_display[];                       // the same version as a release name: 1.4.3, 1.0.0+458752
const char *rt_stale_tools(void);                          // main.c: the setup tools' version when it differs from rt_port_version's release, else NULL
extern const char rt_port_version[];                       // VERSION at the build's root: 0.1.0, 0.1.0+973c626 in a release
#define RT_V111 (rt_game_version == 111)                    // 1.1.1: its own boot constants and data slots
#define RT_V143 (rt_game_version >= 143)

// ---- kernel (kernel.c)
typedef struct RtThread RtThread;
Cpu *kern_cpu(void);                                       // current guest thread's Cpu, NULL on host threads
void kern_cores_report(const char *tag);                    // logs each virtual core's owner and where its host
                                                           // thread runs (one sample); from a guest thread, rare
uint32_t kern_main_thread(Cpu **cpu);                      // main thread object and Cpu for the calling host thread
                                                           // (main.npdm: 1 MiB stack at the top of the stack region,
                                                           // priority 44, core 0); on the main thread: its handle
void kern_main_stack(uint64_t *base, uint64_t *size);      // the main thread's stack, size 0 before kern_main_thread;
                                                           // svc.c reports it to QueryMemory, memory.c does not know it
void kern_run_on_guest_main(void (*fn)(Cpu *c));           // start the guest main host thread, run fn there, join
int kern_core_away(void);                                  // give the virtual core up around a blocking host wait
void kern_core_back(int *away);
void kern_checkpoint(void);                                // preemption point, at every SVC and indirect call
// DKB_SCHED_HANDOFF (kernel.c, "directed core hand-off"): rt_svc calls kern_svc_return after each SVC while it is
// nonzero. Off unless set; with "ab" the present switches it with the A/B blocks.
extern int kern_sched_handoff;
void kern_svc_return(void);
// A preempt request is pending for the thread (Cpu.thread): its RtThread starts with the flag (kernel.c).
static inline int kern_preempt_pending(const void *thread) { return __atomic_load_n((const int *)thread, __ATOMIC_RELAXED); }
// Set once before guest threads start (DKB_CORE_DIAG, DKB_ASYNC_PREEMPT): host calls (hostfn.c) and SVCs (svc.c) count their depth in
// the thread's second int, so the kernel knows whether a core owner runs game code at the top level.
extern int kern_host_track;
static inline int *kern_host_depth(void *thread) { return (int *)thread + 1; }
void kern_host_left(void *thread);                         // back at depth 0 with a preempt request pending
int kern_core_diag_on(void);                               // DKB_CORE_DIAG
void kern_core_diag_frame(uint64_t frame, uint64_t interval_ns);   // perf_present, every present (also logs the
                                                           // asynchronous preemption counters)
// perf_present, every present: closes the frame's core wait counters (kernel.c); log bit 0 logs this frame, bit 1 the
// window since the previous bit-1 call.
void kern_core_waits_frame(uint64_t frame, uint64_t interval_ns, int log);
void kern_core_waits_exit(void);                           // the run's core wait counters (DKB_TRACE=perf, at exit)
void kern_ap_exit(void);                                   // asynchronous preemption counters at exit
void kern_sched_report(uint64_t frame);                    // DKB_TRACE=sched: per-thread time split, on present
uint32_t kern_handle_new(int kind, void *obj);             // kind: KERN_SESSION or KERN_TMEM (ipc.c)
void *kern_handle_get(uint32_t h, int kind);
struct IpcSession;
struct IpcSession *kern_session_acquire(uint32_t h);        // retained under the handle lock; release after use
void kern_handle_close(uint32_t h);                        // CloseHandle from the host side, any thread; fatal on a
                                                           // bad handle
enum { KERN_SESSION = 4, KERN_TMEM = 5 };
uint32_t kern_event_new(void);                             // writable handle
uint32_t kern_event_readable(uint32_t writable);
void kern_event_signal(uint32_t writable);
void kern_bind_system_event(Cpu *c, uint64_t ev, int autoclear);   // guest thread only
void kern_signal_system_event(uint64_t ev);                // any thread
void kern_forget_system_event(uint64_t ev);                // any thread: ev was destroyed, a later bind makes it anew
int kern_svc(Cpu *c, uint32_t imm);                        // thread/sync SVCs; 1 if handled
uint64_t kern_now_ns(void);
extern uint64_t rt_guest_start_ns;   // kern_now_ns when the guest started (boot.c), 0 before
typedef struct { uint64_t svcs, threads, host_calls; } RtStats;
RtStats rt_stats(void);                                    // host_calls: hostfn_calls()

// ---- IPC (ipc.c)
int ipc_svc(Cpu *c, uint32_t imm);                         // 0x15, 0x1F, 0x21, 0x22; 1 if handled
void ipc_handle_closed(int kind, void *obj);               // CloseHandle on a KERN_SESSION/KERN_TMEM handle
void ipc_session_retain(struct IpcSession *session);        // atomic retain; caller owns a ref or holds the handle lock

// ---- file system (romfs.c / fs_host.c)
void fs_init(void);                                        // idempotent; paths from rt_config()

// ---- account (ov_system.c)
void account_uid(uint64_t out[2]);                         // the local user's nn::account::Uid {lo, hi}, persistent in
                                                           // <profile>/account.uid; fs_host.c names save data after it

// ---- movies (ov_movie.c)
void movie_tick(Cpu *c);                                   // at every present, on the presenting guest thread: hands
                                                           // decoded movie frames over when due, signals their events
// ---- game resolution (resolution.c): DKB_OUTPUT_RES, DKB_RENDER_SCALE
uint64_t res_heap_extra_bytes(void);                       // added to the application pool (mem_init), 2 MiB steps
uint64_t res_heap_extra_kib(void);                         // added to the HeapDef texture heap and its parent; 0 = none
int res_heapdef_build(const void *in, size_t n, void **out, size_t *out_n);   // the HeapDef table (.byml.zs) with
                                                           // the grown heaps, malloc'd; 0 = cannot (logged)
void res_heapdef_served(void);                             // romfs.c serves the grown table
int res_heapdef_grown(void);                               // 1 once romfs.c serves it
const char *res_heapdef_path(void);                        // the game's HeapDef table in the RomFS
void res_init(void);                                       // after rt_patches_init: the patch page and the sets
void dkb_wide_init(void);                                  // Bananza-only virtual display and camera patch values
uint64_t dkb_wide_heap_extra_kib(void);                    // Bananza: what the render-target pool needs added to GSys
int dkb_native_aa(void);                                   // Bananza: the game's upscale step runs at full size now
int dkb_native_aa_issued_by(uint64_t caller);              // ... and a dispatch issued at that guest address is it
void dkb_native_aa_live(void);                             // re-read the Upscaler setting (frame_step_present)
// The 3D scene ratio DKB_DLSS_MODE names (dlaa 1.0, quality 1.5, balanced 1.724, performance 2.0, ultra_performance
// 3.0); 0 for auto or a word that is none of them.
float dkb_dlss_mode_ratio(const char *mode);
int dkb_ui_overlay(void);                                  // wider than 16:9, or taller with Vert+
int dkb_wide_fov(int pct);                                 // DKB_FOV through the Vert+ sites; 0 without them
int dkb_wide_output(unsigned out[2]);                      // active mode; optional output gets its size or the stock size
void dkb_wide_upscale_output(unsigned out[2]);             // Bananza: the size the game's upscaler writes
int res_sizes(unsigned out[2], unsigned scene[2]);         // the output and scene sizes in effect (the game's own
                                                           // until res_init switched the sets on). Bananza: the game's
                                                           // upscaler output and input; 0 (both zero) when none ran
                                                           // in the last 120 presents
void res_note_upscaler(unsigned in_w, unsigned in_h, unsigned out_w, unsigned out_h);   // Bananza: a dispatch of the
                                                           // game's upscaler (vk_exec_draw.c op_dispatch)
int res_is_16x9(unsigned w, unsigned h);                   // within 1% of 16:9 (the test res_init and romfs.c share)
int res_wants_wide_overlay(const unsigned out[2]);         // not 16:9 on a game version with the camera aspect patch
void res_wanted(unsigned out[2]);                          // the output size DKB_OUTPUT_RES asks for
void res_fov_live(void);                                   // DKB_FOV to the camera (set fov); on a settings change
// ---- code patches (patches.c) and the frame step (frame_rate.c)
void rt_patches_init(void);                                // after ldr_load: switches from the environment, the patch
                                                           // page committed; logs the sets
int rt_patch_set(const char *name);                        // index of a set of generated patches.h, -1 if absent
int rt_patch_enabled(int set);                             // the set is on (0 for -1)
int rt_patch_wanted(int set);                              // the switch rt_patches_init gives it, readable before
void rt_patch_disable(int set);                            // before the guest starts: a set needs another that is off
void rt_patch_switch(int set, int on);                     // at run time (live settings): each site takes the new code
                                                           // the next time it runs
void *rt_patch_page(void);                                 // the page the patched code reads (NULL without the table)
void rt_guard_stats(uint64_t *checks, uint64_t *misses);   // pointer guards run and page-cache misses since the last call
void dkb_camera_init(void);                                // camera patch callbacks, before hostfn_seal
void frame_step_init(void);                                // after rt_patches_init: the real-time step's first value
int frame_step_realtime(void);                             // the real-time step is on: presents ignore the interval
uint64_t frame_step_cap_ns(void);                          // with the real-time step: the shortest frame in ns
double frame_step_limit_hz(void);                         // the frame rate the limit gives (overlay); 0 unknown
int64_t frame_step_world_us(void);                         // game time since the loaded save's first frame, -1 before
                                                           // (DKB_FPS_LIMIT, live)
uint64_t frame_step_ticks(void);                           // game time since the first present in 60 Hz ticks (input scripts)
// In-launch A/B measurement: DKB_AB=<seconds> splits the world clock (frame_step_world_us) into blocks of that much
// game time in the order A B B A (repeated); rt_ab() is 1 in the B blocks, 0 in A blocks, before the world clock and
// without DKB_AB. rt_knob(name, def) reads the switch
// DKB_<name> once per call (def when unset): 0 off, 2 for "ab" (on in the B blocks only), 1 for anything else;
// callers keep it and test it with RT_KNOB_ON. The perf line counts the B frames of its window (tools/ab_summary.py
// compares the windows that are wholly A or wholly B).
int rt_ab(void);
int rt_knob(const char *name, const char *def);
#define RT_KNOB_ON(mode) ((mode) == 2 ? rt_ab() : (mode))
void frame_step_present(uint64_t display_ns, uint64_t phase_ns, int interval); // display time, pacer phase, 60 Hz ticks
// ---- boot (boot.c, main.c)
typedef struct { const char *exefs, *romfs, *profile; int boot; double seconds; const char *shot, *gpu; } RtConfig;
                                                           // romfs: directory with romfs.bin and index.json;
                                                           // frames: --frames N (0 = no limit); shot: --shot
                                                           // PATH; gpu: DKB_GPU
const RtConfig *rt_config(void);
// 8-bit RGBA PNG with stored deflate blocks (boot.c); stops with rt_fatal when the file cannot be written.
void rt_write_png(const char *path, const uint8_t *rgba, uint32_t w, uint32_t h);
void rt_boot_event(const char *what, Cpu *c, const char *detail);   // checkpoint log; "nvn" ends --boot
void rt_boot(void);                                        // boot.c
// Modes of dkb.exe. main.c has run mem_init and parsed the paths; each mode calls ldr_load itself if it needs the
// modules, registers its host functions, then seals (hostfn_seal, or implicitly at the first rt_call). Return the
// process exit code.
int probe_cfg(void);                                       // cfg_probe.c
int probe_dpi(void);                                       // dpi_probe_win.c (Windows only)
int probe_loader(void), probe_kernel(void), probe_ipc(void), probe_ipc_lifetime(void), probe_services(void), probe_fs(void);
int probe_gfx_abi(void);                                   // gfx_abi_probe.c
int probe_vkdevice(void);                                 // vk_device.c
int probe_nvn(void), probe_nvn_tex(void);                  // nvn_probe.c, nvn_tex_probe.c
int probe_window(void);                                    // gfx_window_probe.c
int probe_shader(void);                                    // gfx_shader.c
int probe_geometry_shader(void);                           // gfx_geometry_probe.c: original GS service/cache roundtrip
int probe_vkgeometry(void);                                // vk_geometry_probe.c: original ordinary-GS replay/readback
int probe_vkgeometry_passthrough(void);                    // original portable-passthrough replay/readback
int probe_vkgeometry_ordering(void);                       // original portable producer/barrier/indirect in one submission
int probe_census_dir(char *dir, size_t n);                 // gfx_shader_probe.c: build/<version>/shaders for the probes
int probe_vkmem(void), probe_vkexec(void), probe_astc(void);                 // tex_probe.c, vk_exec_probe.c, astc_probe.c
int probe_vkcopy_astc(void);                              // vk_copy_probe.c: original ASTC copy replay/readback
int probe_vkpool(void);                                   // vk_pool_probe.c: original descriptor-pool sampling
int probe_vkreset(void);                                  // vk_reset_probe.c: original indirect reset ordering
int probe_vkclear(void);                                                  // vk_clear_probe.c
int probe_movie(void);                                     // movie_probe.c: host VP9 movie::Decoder on one RomFS movie
int probe_splash(void);                                    // vk_splash.c: the start-up screen drawn in states and sizes
int vk_pipeline_prepare_shaders(void);                     // vk_pipeline.c: --prepare-shaders (tools/prepare_shaders.py)
int vk_pipeline_translate_shaders(void);                  // vk_pipeline.c: --translate-shaders (installer/bananza.py)
int vk_pipeline_warm_shaders(void);                       // vk_pipeline.c: --warm-shaders (tools/build_game.py)
int vk_pipeline_warm_shaders_if_needed(void);             // vk_pipeline.c: --warm-shaders-if-needed (launcher)

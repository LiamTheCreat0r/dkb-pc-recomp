#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "audren.h"
#include "host.h"
#include "third_party/eglantine/audio_resample_lut.h"

#define MAX_FRAME 32
static const char *src_mode;
static const char *cfg_get(const char *name) { (void)name; return src_mode; }
void ipc_backtrace(void) {}
_Noreturn void rt_fatal(const char *message, ...) { fputs(message, stderr); abort(); }

/* @PRODUCTION@ */

// Start through the service's ordinary update/prepare path. At unity pitch Low quality returns each exact PCM sample.
static int check(const char *name, const AudrenVoiceIn *input, const int *expected, int count,
                 unsigned final_slot, uint64_t final_offset, uint32_t consumed, uint64_t played) {
    for (int block = 1; block <= count; block++) {
        ServerVoice voice = {0};
        AudioRenderer r = {.param = {.sample_rate = 48000, .voice_count = 1}, .voices = &voice};
        update_voice(&r, input);
        voices_prepare(&r);
        for (int at = 0; at < count;) {
            int n = count - at < block ? count - at : block;
            float out[6][MAX_FRAME] = {0};
            voice_render(&r, &voice, out, n);
            advance_voice(&r, &voice, (double)n / r.param.sample_rate);
            for (int i = 0; i < n; i++) {
                float got = out[0][i] * 32768.0f;
                if (got != expected[at + i]) {
                    fprintf(stderr, "%s (%s, %d/frame), sample %d: got %g, expected %d\n",
                            name, src_mode, block, at + i, got, expected[at + i]);
                    return 1;
                }
            }
            at += n;
        }
        if (voice.index != final_slot || voice.offset != final_offset || voice.consumed != consumed ||
            !voice.valid[final_slot] || voice.played != played) {
            fprintf(stderr, "%s (%s, %d/frame): slot %u, offset %llu, consumed %u, played %llu\n",
                    name, src_mode, block, voice.index, (unsigned long long)voice.offset, voice.consumed,
                    (unsigned long long)voice.played);
            return 1;
        }
    }
    printf("%s (%s) passed\n", name, src_mode);
    return 0;
}

// Compare the resampler's lookahead and history against the same source with both repeats already spliced in.
static int check_filtered(AudrenVoiceIn input, int quality) {
    const int16_t expanded[] = {10,11,12,13,14,15,16,17,12,13,12,13,20,21,22,23,24,25,26,27};
    input.src_quality = (uint8_t)quality;
    input.pitch = 1.25f;
    AudrenVoiceIn flat = input;
    flat.wave_buffers[0] = (AudrenWaveBuffer){.address = (uintptr_t)expanded, .size = sizeof expanded, .end = 20};
    flat.wave_buffers[1].sent = 1;
    for (int block = 1; block <= 16; block++) {
        ServerVoice voices[2] = {0};
        AudioRenderer r = {.param = {.sample_rate = 48000, .voice_count = 1}};
        for (int i = 0; i < 2; i++) {
            r.voices = &voices[i];
            update_voice(&r, i ? &flat : &input);
            voices_prepare(&r);
        }
        for (int at = 0; at < 16;) {
            int n = 16 - at < block ? 16 - at : block;
            float out[2][6][MAX_FRAME] = {0};
            for (int i = 0; i < 2; i++) {
                voice_render(&r, &voices[i], out[i], n);
                advance_voice(&r, &voices[i], (double)n / r.param.sample_rate);
            }
            if (memcmp(out[0][0], out[1][0], (size_t)n * sizeof(float))) {
                fprintf(stderr, "%s quality %d, %d/frame: loop differs from spliced PCM at block %d\n",
                        src_mode, quality, block, at);
                return 1;
            }
            at += n;
        }
    }
    printf("resampled loop matches spliced PCM (quality %d, %s)\n", quality, src_mode);
    return 0;
}

static int check_voice_update(AudrenVoiceIn in) {
    ServerVoice v = {0};
    AudioRenderer r = {.param = {.sample_rate = 48000, .voice_count = 1}, .voices = &v};
    float out[6][MAX_FRAME] = {0};
    update_voice(&r, &in);
    voices_prepare(&r);
    voice_render(&r, &v, out, 10);
    advance_voice(&r, &v, 10.0 / 48000);
    // Parameters for an already sent slot don't replace its active repeat.
    in.is_new = 0;
    in.wave_buffers[0].sent = in.wave_buffers[1].sent = 1;
    in.wave_buffers[0].loop_end = 1;
    update_voice(&r, &in);
    voices_prepare(&r);
    voice_render(&r, &v, out, 1);
    advance_voice(&r, &v, 1.0 / 48000);
    if (out[0][0] * 32768 != 12 || v.offset != 1 || v.loops_done != 2) return 1;
    // A replacement of the active slot starts its own first pass, even in the middle of the old repeat.
    in.wave_buffers[0].sent = 0;
    in.wave_buffers[0].start = 6;
    in.wave_buffers[0].loop_start = 0;
    in.wave_buffers[0].loop_end = 2;
    in.wave_buffers[0].loop_count = 1;
    update_voice(&r, &in);
    voices_prepare(&r);
    voice_render(&r, &v, out, 5);
    advance_voice(&r, &v, 5.0 / 48000);
    const int expected[] = {16,17,10,11,20};
    for (int i = 0; i < 5; i++) if (out[0][i] * 32768 != expected[i]) return 1;
    return v.index != 1 || v.offset != 1 || v.consumed != 1 || v.played != 16;
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    src_mode = argv[1];
    const int16_t pcm[] = {10,11,12,13,14,15,16,17};
    const int16_t next[] = {20,21,22,23,24,25,26,27};
    AudrenVoiceIn in = {.in_use = 1, .is_new = 1, .sample_rate = 48000, .sample_format = FMT_PCM16,
                        .channel_count = 1, .play_state = PLAY_STARTED, .pitch = 1, .src_quality = 2};
    in.wave_buffers[0] = (AudrenWaveBuffer){.address = (uintptr_t)pcm, .size = sizeof pcm, .end = 8,
                                           .loop = 1, .loop_count = 2, .loop_start = 2, .loop_end = 4};
    in.wave_buffers[1] = (AudrenWaveBuffer){.address = (uintptr_t)next, .size = sizeof next, .end = 8};
    in.wave_buffers[2].sent = in.wave_buffers[3].sent = 1;
    AudrenWaveBuffer *b = &in.wave_buffers[0];

    int fail = check("two repeats and next buffer", &in,
                     (int[]){10,11,12,13,14,15,16,17,12,13,12,13,20,21,22,23}, 16, 1, 4, 1, 16);
    fail |= check_filtered(in, 0);
    fail |= check_filtered(in, 1);
    if (check_voice_update(in)) { fprintf(stderr, "active slot update failed (%s)\n", src_mode); fail = 1; }
    b->start = 4; b->end = 7; b->loop_start = 1; b->loop_end = 3; b->loop_count = -1;
    fail |= check("endless repeat before first-pass start", &in, (int[]){14,15,16,11,12,11,12,11}, 8, 0, 1, 0, 8);
    b->loop_count = 0;
    fail |= check("zero repeats", &in, (int[]){14,15,16,20,21,22,23,24}, 8, 1, 5, 1, 8);
    b->start = 0; b->end = 3; b->loop_count = 2; b->loop_start = 5; b->loop_end = 6;
    fail |= check("repeat after first-pass end", &in, (int[]){10,11,12,15,15,20,21,22}, 8, 1, 3, 1, 8);
    b->start = 4; b->end = 7;
    b->loop_count = 1; b->loop_start = b->loop_end = 0;
    fail |= check("unspecified loop range", &in, (int[]){14,15,16,14,15,16,20,21}, 8, 1, 2, 1, 8);
    b->loop_start = 5;
    fail |= check("start-only loop range", &in, (int[]){14,15,16,15,16,20,21,22}, 8, 1, 3, 1, 8);
    b->loop_end = INT32_MAX;
    fail |= check("repeat end outside sample storage", &in, (int[]){14,15,16,15,16,20,21,22}, 8, 1, 3, 1, 8);
    b->loop_start = -1; b->loop_end = 3;
    fail |= check("negative repeat start", &in, (int[]){14,15,16,14,15,16,20,21}, 8, 1, 2, 1, 8);
    b->start = -1;
    fail |= check("negative wave start", &in, (int[]){20,21,22,23}, 4, 1, 4, 1, 4);
    b->start = 4;
    b->end = b->start; b->loop_count = -1;
    fail |= check("empty endless buffer stays queued", &in, (int[]){0,0,0,0}, 4, 0, 0, 0, 0);
    in.channel_count = 2;
    b->start = 0; b->end = 2; b->loop_start = 1; b->loop_end = 4;
    fail |= check("stereo repeat reaches end of storage", &in, (int[]){10,12,12,14,16}, 5, 0, 0, 0, 5);
    b->loop_end = 5;
    fail |= check("stereo repeat exceeds storage by one frame", &in, (int[]){10,12,12,12,12}, 5, 0, 0, 0, 5);
    in.channel_count = 1;

    // Every nibble is +1. Frame predictor 0 emits 1; context predictor 1 adds the previous sample.
    const uint8_t adpcm[] = {0,0x11,0x11,0x11,0x11,0x11,0x11,0x11};
    const uint8_t predictor[] = {0x10,0x11,0x11,0x11,0x11,0x11,0x11,0x11};
    const int16_t coef[16] = {[2] = 2048};
    const int16_t context[] = {0x10,100,0};
    in.sample_format = FMT_ADPCM; in.extra_address = (uintptr_t)coef; in.extra_size = sizeof coef;
    *b = (AudrenWaveBuffer){.address = (uintptr_t)adpcm, .size = sizeof adpcm, .end = 4, .loop = 1,
                            .loop_start = 3, .loop_end = 4, .loop_count = -1,
                            .context_address = (uintptr_t)context, .context_size = sizeof context};
    fail |= check("one-sample ADPCM loop reloads its context", &in, (int[]){1,1,1,1,101,101,101,101}, 8, 0, 0, 0, 8);
    const uint8_t partial_adpcm[] = {0,0x11,0x11}; // predictor byte and four nibbles
    b->address = (uintptr_t)partial_adpcm; b->size = sizeof partial_adpcm;
    fail |= check("ADPCM repeat in a partial frame", &in, (int[]){1,1,1,1,101,101,101,101}, 8, 0, 0, 0, 8);
    b->address = (uintptr_t)predictor; b->context_address = 0; b->context_size = 0;
    fail |= check("ADPCM loop carries history without a context", &in, (int[]){1,2,3,4,5,6,7,8}, 8, 0, 0, 0, 8);
    in.pitch = 2;
    fail |= check("pitched ADPCM loop carries skipped samples", &in, (int[]){1,3,5,7}, 4, 0, 0, 0, 8);
    const uint8_t two_frames[] = {0,0x11,0x11,0x11,0x11,0x11,0x11,0x11,0x10,0x11};
    in.pitch = 1;
    b->address = (uintptr_t)two_frames; b->size = sizeof two_frames;
    b->start = 12; b->end = 16; b->loop_start = 2; b->loop_end = 4;
    fail |= check("mid-frame jump carries the last frame's predictor", &in,
                  (int[]){1,1,2,3,4,5,6,7}, 8, 0, 0, 0, 8);
    return fail;
}

#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FP16_FORMAT_IEEE) && !defined(__CUDACC__) && !defined(__MUSACC__)
#include <arm_neon.h>
#define GGML_CPU_FA_KPACK_NEON 1
#else
#define GGML_CPU_FA_KPACK_NEON 0
#endif

// Returns false without writing. The caller keeps the scalar packing path.
static inline bool ggml_cpu_flash_attn_try_pack_k(
        float * dst, const void * src, ggml_type type,
        int64_t dk, int rows, int columns, size_t row_stride) {
#if GGML_CPU_FA_KPACK_NEON
    if (type != GGML_TYPE_F16 || dk <= 0 || dk % 4 != 0 ||
        rows <= 0 || rows != columns || columns % 4 != 0 ||
        row_stride != size_t(dk) * sizeof(ggml_fp16_t) ||
        reinterpret_cast<uintptr_t>(src) % 8 != 0 ||
        reinterpret_cast<uintptr_t>(dst) % 16 != 0) {
        return false;
    }

    uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    // Keep alternative half format, FZ16, and enabled FP traps on the scalar path.
    if (fpcr & ((UINT64_C(1) << 26) | (UINT64_C(1) << 19) | UINT64_C(0x9f00))) {
        return false;
    }

    const auto * base = static_cast<const uint16_t *>(src);
    for (int tk = 0; tk < rows; tk += 4) {
        for (int64_t d = 0; d < dk; d += 4) {
            const uint16x4_t a = vld1_u16(base + (tk + 0) * dk + d);
            const uint16x4_t b = vld1_u16(base + (tk + 1) * dk + d);
            const uint16x4_t c = vld1_u16(base + (tk + 2) * dk + d);
            const uint16x4_t e = vld1_u16(base + (tk + 3) * dk + d);

            const uint16x4x2_t ab = vtrn_u16(a, b);
            const uint16x4x2_t ce = vtrn_u16(c, e);
            const uint32x2x2_t even = vtrn_u32(vreinterpret_u32_u16(ab.val[0]), vreinterpret_u32_u16(ce.val[0]));
            const uint32x2x2_t odd  = vtrn_u32(vreinterpret_u32_u16(ab.val[1]), vreinterpret_u32_u16(ce.val[1]));

            vst1q_f32(dst + (d + 0) * columns + tk, vcvt_f32_f16(vreinterpret_f16_u32(even.val[0])));
            vst1q_f32(dst + (d + 1) * columns + tk, vcvt_f32_f16(vreinterpret_f16_u32(odd.val[0])));
            vst1q_f32(dst + (d + 2) * columns + tk, vcvt_f32_f16(vreinterpret_f16_u32(even.val[1])));
            vst1q_f32(dst + (d + 3) * columns + tk, vcvt_f32_f16(vreinterpret_f16_u32(odd.val[1])));
        }
    }
    return true;
#else
    (void) dst;
    (void) src;
    (void) type;
    (void) dk;
    (void) rows;
    (void) columns;
    (void) row_stride;
    return false;
#endif
}

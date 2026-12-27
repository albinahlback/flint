/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <stdlib.h>
#include "test_helpers.h"
#include "ulong_extras.h"
#include "slp.h"
#include "../arm64.h"

/* The words of LLVM's assembler (llvm-mc -triple=aarch64) for each. */
static const struct { uint32_t ref; const char * as; } _a64_golden[] = {
    { 0x8b020020, "add x0, x1, x2" },
    { 0xab051c83, "adds x3, x4, x5, lsl #7" },
    { 0xcb87ffe6, "sub x6, xzr, x7, asr #63" },
    { 0xeb09011f, "subs xzr, x8, x9" },
    { 0x8acc056a, "and x10, x11, x12, ror #1" },
    { 0xaa0e03ed, "orr x13, xzr, x14" },
    { 0xca51820f, "eor x15, x16, x17, lsr #32" },
    { 0xea140272, "ands x18, x19, x20" },
    { 0x8a3702d5, "bic x21, x22, x23" },
    { 0xaa3a0338, "orn x24, x25, x26" },
    { 0xca3d039b, "eon x27, x28, x29" },
    { 0x9a020020, "adc x0, x1, x2" },
    { 0xba050083, "adcs x3, x4, x5" },
    { 0xda0800e6, "sbc x6, x7, x8" },
    { 0xfa0b0149, "sbcs x9, x10, x11" },
    { 0x9ace09ac, "udiv x12, x13, x14" },
    { 0x9ad10e0f, "sdiv x15, x16, x17" },
    { 0x9ad42272, "lsl x18, x19, x20" },
    { 0x9ad726d5, "lsr x21, x22, x23" },
    { 0x9ada2b38, "asr x24, x25, x26" },
    { 0x9add2f9b, "ror x27, x28, x29" },
    { 0x9bc27c20, "umulh x0, x1, x2" },
    { 0x9b457c83, "smulh x3, x4, x5" },
    { 0x9b0824e6, "madd x6, x7, x8, x9" },
    { 0x9b0cb56a, "msub x10, x11, x12, x13" },
    { 0xdac011ee, "clz x14, x15" },
    { 0xdac00230, "rbit x16, x17" },
    { 0x913fffff, "add sp, sp, #4095" },
    { 0xb1400420, "adds x0, x1, #1, lsl #12" },
    { 0xd10043e2, "sub x2, sp, #16" },
    { 0xf100007f, "subs xzr, x3, #0" },
    { 0x92401c9f, "and sp, x4, #0xff" },
    { 0xb200f3e5, "orr x5, xzr, #0x5555555555555555" },
    { 0xd24104e6, "eor x6, x7, #0x8000000000000001" },
    { 0xf27ff928, "ands x8, x9, #0xfffffffffffffffe" },
    { 0x9280000a, "movn x10, #0, lsl #0" },
    { 0xd2ffffeb, "movz x11, #0xffff, lsl #48" },
    { 0xf2a2468c, "movk x12, #0x1234, lsl #16" },
    { 0xd343fdcd, "ubfm x13, x14, #3, #63" },
    { 0x937ffe0f, "sbfm x15, x16, #63, #63" },
    { 0x93d33651, "extr x17, x18, x19, #13" },
    { 0x9a9622b4, "csel x20, x21, x22, hs" },
    { 0x9a9f17f7, "csinc x23, xzr, xzr, ne" },
    { 0xda9ab338, "csinv x24, x25, x26, lt" },
    { 0xda9dc79b, "csneg x27, x28, x29, gt" },
    { 0xf97fffe0, "ldr x0, [sp, #32760]" },
    { 0xf9000041, "str x1, [x2]" },
    { 0xb97ffd23, "ldr w3, [x9, #16380]" },
    { 0xf8500083, "ldur x3, [x4, #-256]" },
    { 0xf80ff3e5, "stur x5, [sp, #255]" },
    { 0xf86878e6, "ldr x6, [x7, x8, lsl #3]" },
    { 0xf82b6949, "str x9, [x10, x11]" },
    { 0xa8c17bfd, "ldp x29, x30, [sp], #16" },
    { 0xa9bf7bfd, "stp x29, x30, [sp, #-16]!" },
    { 0xa95fd3f3, "ldp x19, x20, [sp, #504]" },
    { 0xa9205af5, "stp x21, x22, [x23, #-512]" },
    { 0xf84ff447, "ldr x7, [x2], #255" },
    { 0xf8100405, "str x5, [x0], #-256" },
    { 0xa8a01404, "stp x4, x5, [x0], #-512" },
    { 0x16000000, "b #-134217728" },
    { 0x95ffffff, "bl #134217724" },
    { 0x54800003, "b.lo #-1048576" },
    { 0xb47fffe0, "cbz x0, #1048572" },
    { 0xb5ffffff, "cbnz xzr, #-4" },
    { 0xb6fbffe1, "tbz x1, #63, #32764" },
    { 0x37040002, "tbnz x2, #0, #-32768" },
    { 0xd61f0200, "br x16" },
    { 0xd63f0220, "blr x17" },
    { 0xd65f03c0, "ret" },
    { 0xd503201f, "nop" },
    { 0x1e622820, "fadd d0, d1, d2" },
    { 0x1e653883, "fsub d3, d4, d5" },
    { 0x1e6808e6, "fmul d6, d7, d8" },
    { 0x1e6b1949, "fdiv d9, d10, d11" },
    { 0x1e6e49ac, "fmax d12, d13, d14" },
    { 0x1e715a0f, "fmin d15, d16, d17" },
    { 0x1f545672, "fmadd d18, d19, d20, d21" },
    { 0x1f54d672, "fmsub d18, d19, d20, d21" },
    { 0x1f745672, "fnmadd d18, d19, d20, d21" },
    { 0x1f61fbe0, "fnmsub d0, d31, d1, d30" },
    { 0x1e6142f6, "fneg d22, d23" },
    { 0x1e60c338, "fabs d24, d25" },
    { 0x1e61c37a, "fsqrt d26, d27" },
    { 0x1e6043bc, "fmov d28, d29" },
    { 0x1e7f23c0, "fcmp d30, d31" },
    { 0x1e624c20, "fcsel d0, d1, d2, mi" },
    { 0x9e620083, "scvtf d3, x4" },
    { 0x9e7800c5, "fcvtzs x5, d6" },
    { 0x1e6e1007, "fmov d7, #1.0" },
    { 0x1e781008, "fmov d8, #-0.125" },
    { 0x2f00e409, "movi d9, #0" },
    { 0xfd40056a, "ldr d10, [x11, #8]" },
    { 0xfc5f81ac, "ldur d12, [x13, #-8]" },
    { 0xfc7079ee, "ldr d14, [x15, x16, lsl #3]" },
    { 0xfd000a51, "str d17, [x18, #16]" },
    { 0xfc1f0293, "stur d19, [x20, #-16]" },
    { 0xfc377ad5, "str d21, [x22, x23, lsl #3]" },
    { 0x6d416758, "ldp d24, d25, [x26, #16]" },
    { 0x6d3f73bb, "stp d27, d28, [x29, #-16]" },
    { 0xfc4087dd, "ldr d29, [x30], #8" },
    { 0xfc1f841e, "str d30, [x0], #-8" },
    { 0x6cc10861, "ldp d1, d2, [x3], #16" },
    { 0x6cbf14c4, "stp d4, d5, [x6], #-16" },
    { 0x9e670020, "fmov d0, x1" },
    { 0x9e660062, "fmov x2, d3" },
    { 0x1e222820, "fadd s0, s1, s2" },
    { 0x1f14d672, "fmsub s18, s19, s20, s21" },
    { 0x1e224c20, "fcsel s0, s1, s2, mi" },
    { 0x9e220083, "scvtf s3, x4" },
    { 0x9e3800c5, "fcvtzs x5, s6" },
    { 0x1e381008, "fmov s8, #-0.125" },
    { 0xbd40056a, "ldr s10, [x11, #4]" },
    { 0xbd3ffe51, "str s17, [x18, #16380]" },
    { 0x1e270020, "fmov s0, w1" },
    { 0x1e260062, "fmov w2, s3" },
    { 0x0b020020, "add w0, w1, w2" },
    { 0x3a050083, "adcs w3, w4, w5" },
    { 0x6b0800e6, "subs w6, w7, w8" },
    { 0x1b0b3149, "madd w9, w10, w11, w12" },
    { 0x5ac011cd, "clz w13, w14" },
    { 0x1ad12e0f, "ror w15, w16, w17" },
    { 0x113ffe72, "add w18, w19, #4095" },
    { 0x531b6ab4, "lsl w20, w21, #5" },
    { 0x531f7ef6, "lsr w22, w23, #31" },
    { 0x13991f38, "ror w24, w25, #7" },
    { 0x397fff7a, "ldrb w26, [x27, #4095]" },
    { 0x3900001c, "strb w28, [x0]" },
    { 0x797ffc41, "ldrh w1, [x2, #8190]" },
    { 0x79000483, "strh w3, [x4, #2]" },
    { 0x385ff0c5, "ldurb w5, [x6, #-1]" },
    { 0x781fd107, "sturh w7, [x8, #-3]" },
    { 0x38401549, "ldrb w9, [x10], #1" },
    { 0x781fe58b, "strh w11, [x12], #-2" },
    { 0x386f79cd, "ldrb w13, [x14, x15, lsl #0]" },
    { 0x78327a30, "strh w16, [x17, x18, lsl #1]" },
    { 0xb9400693, "ldr w19, [x20, #4]" },
    { 0xb9000ad5, "str w21, [x22, #8]" },
    { 0xdac01883, "ctz x3, x4" },
    { 0x5ac018c5, "ctz w5, w6" },
    { 0xdac01d07, "cnt x7, x8" },
    { 0x5ac0018b, "rbit w11, w12" },
    { 0x1e644041, "frintn d1, d2" },
    { 0x1e64c083, "frintp d3, d4" },
    { 0x1e6540c5, "frintm d5, d6" },
    { 0x1e244041, "frintn s1, s2" },
    { 0x1e24c083, "frintp s3, s4" },
    { 0x1e2540c5, "frintm s5, s6" },
    { 0x0e205907, "cnt v7.8b, v8.8b" },
    { 0x0e31b949, "addv b9, v10.8b" },
    { 0x4e62d420, "fadd v0.2d, v1.2d, v2.2d" },
    { 0x4e22d420, "fadd v0.4s, v1.4s, v2.4s" },
    { 0x4ee5d483, "fsub v3.2d, v4.2d, v5.2d" },
    { 0x6e68dce6, "fmul v6.2d, v7.2d, v8.2d" },
    { 0x6e6bfd49, "fdiv v9.2d, v10.2d, v11.2d" },
    { 0x4e6ef5ac, "fmax v12.2d, v13.2d, v14.2d" },
    { 0x4ef1f60f, "fmin v15.2d, v16.2d, v17.2d" },
    { 0x4e74ce72, "fmla v18.2d, v19.2d, v20.2d" },
    { 0x4ef7ced5, "fmls v21.2d, v22.2d, v23.2d" },
    { 0x4eb7ced5, "fmls v21.4s, v22.4s, v23.4s" },
    { 0x4ee0fb38, "fabs v24.2d, v25.2d" },
    { 0x6ee0fb7a, "fneg v26.2d, v27.2d" },
    { 0x6ee1fbbc, "fsqrt v28.2d, v29.2d" },
    { 0x6ea1fbbc, "fsqrt v28.4s, v29.4s" },
    { 0x4e618bfe, "frintn v30.2d, v31.2d" },
    { 0x4ee18841, "frintp v1.2d, v2.2d" },
    { 0x4e619883, "frintm v3.2d, v4.2d" },
    { 0x7e61d841, "ucvtf d1, d2" },
    { 0x7ee1b93e, "fcvtzu d30, d9" },
    { 0x6e61dbe3, "ucvtf v3.2d, v31.2d" },
    { 0x6ee1b891, "fcvtzu v17.2d, v4.2d" },
    { 0x4ea18841, "frintp v1.4s, v2.4s" },
    { 0x6f03f605, "fmov v5.2d, #1.0" },
    { 0x6f06f406, "fmov v6.2d, #-0.125" },
    { 0x4f06f406, "fmov v6.4s, #-0.125" },
    { 0x4e080507, "dup v7.2d, v8.d[0]" },
    { 0x4e040549, "dup v9.4s, v10.s[0]" },
    { 0x5e18058b, "mov d11, v12.d[1]" },
    { 0x5e1c05cd, "mov s13, v14.s[3]" },
    { 0x6e18060f, "mov v15.d[1], v16.d[0]" },
    { 0x6e140651, "mov v17.s[2], v18.s[0]" },
    { 0x4eb41e93, "mov v19.16b, v20.16b" },
    { 0x4e62e420, "fcmeq v0.2d, v1.2d, v2.2d" },
    { 0x4e22e420, "fcmeq v0.4s, v1.4s, v2.4s" },
    { 0x6e65e483, "fcmge v3.2d, v4.2d, v5.2d" },
    { 0x6ee8e4e6, "fcmgt v6.2d, v7.2d, v8.2d" },
    { 0x6ea8e4e6, "fcmgt v6.4s, v7.4s, v8.4s" },
    { 0x4e2b1d49, "and v9.16b, v10.16b, v11.16b" },
    { 0x4eae1dac, "orr v12.16b, v13.16b, v14.16b" },
    { 0x6e311e0f, "eor v15.16b, v16.16b, v17.16b" },
    { 0x6e741e72, "bsl v18.16b, v19.16b, v20.16b" },
    { 0x6e205ad5, "mvn v21.16b, v22.16b" },
    { 0x4e080f17, "dup v23.2d, x24" },
    { 0x4e040f59, "dup v25.4s, w26" },
    { 0x4e183f9b, "mov x27, v28.d[1]" },
    { 0x0e1c3fdd, "mov w29, v30.s[3]" },
    { 0x4e181c3f, "mov v31.d[1], x1" },
    { 0x4e141c62, "mov v2.s[2], w3" },
    { 0x3dc0056a, "ldr q10, [x11, #16]" },
    { 0x3dbffe51, "str q17, [x18, #65520]" },
    { 0x3cdf81ac, "ldur q12, [x13, #-8]" },
    { 0x3c8ff3f3, "stur q19, [sp, #255]" },
    { 0x3cf079ee, "ldr q14, [x15, x16, lsl #4]" },
    { 0x3cb069ee, "str q14, [x15, x16]" },
    { 0x3cc107dd, "ldr q29, [x30], #16" },
    { 0x3c9f041e, "str q30, [x0], #-16" },
    { 0xad416758, "ldp q24, q25, [x26, #32]" },
    { 0xad2073fb, "stp q27, q28, [sp, #-1024]" },
    { 0xacc10861, "ldp q1, q2, [x3], #32" },
    { 0xacbf14c4, "stp q4, q5, [x6], #-32" },
    { 0x4ead8503, "add v3.4s, v8.4s, v13.4s" },
    { 0x6eb485ea, "sub v10.4s, v15.4s, v20.4s" },
    { 0x4ebb9ed1, "mul v17.4s, v22.4s, v27.4s" },
    { 0x4ea297b8, "mla v24.4s, v29.4s, v2.4s" },
    { 0x6ea9649f, "umax v31.4s, v4.4s, v9.4s" },
    { 0x6eb06d66, "umin v6.4s, v11.4s, v16.4s" },
    { 0x6eb78e4d, "cmeq v13.4s, v18.4s, v23.4s" },
    { 0x6ebe3734, "cmhi v20.4s, v25.4s, v30.4s" },
    { 0x6ea53c1b, "cmhs v27.4s, v0.4s, v5.4s" },
    { 0x6eac44e2, "ushl v2.4s, v7.4s, v12.4s" },
    { 0x6ea0b9c9, "neg v9.4s, v14.4s" },
    { 0x6e600ab0, "rev32 v16.8h, v21.8h" },
    { 0x4f205797, "shl v23.4s, v28.4s, #0" },
    { 0x4f3f547e, "shl v30.4s, v3.4s, #31" },
    { 0x6f3f0545, "ushr v5.4s, v10.4s, #1" },
    { 0x6f20062c, "ushr v12.4s, v17.4s, #32" },
    { 0x6f394713, "sri v19.4s, v24.4s, #7" },
    { 0x6f2047fa, "sri v26.4s, v31.4s, #32" },
    { 0x2eadc103, "umull v3.2d, v8.2s, v13.2s" },
    { 0x6eb4c1ea, "umull2 v10.2d, v15.4s, v20.4s" },
    { 0x4e9b1ad1, "uzp1 v17.4s, v22.4s, v27.4s" },
    { 0x4e825bb8, "uzp2 v24.4s, v29.4s, v2.4s" },
    { 0x4ea009c9, "rev64 v9.4s, v14.4s" },
    { 0x6e032041, "ext v1.16b, v2.16b, v3.16b, #4" },
    { 0x6e097a1f, "ext v31.16b, v16.16b, v9.16b, #15" },
    { 0x2f08a503, "ushll v3.8h, v8.8b, #0" },
    { 0x2f10a61f, "ushll v31.4s, v16.4h, #0" },
    { 0x0e2129ea, "xtn v10.8b, v15.8h" },
    { 0x0e612bd1, "xtn v17.4h, v30.4s" },
    { 0x2e6fc145, "umull v5.4s, v10.4h, v15.4h" },
    { 0x2e6283b8, "umlal v24.4s, v29.4h, v2.4h" },
    { 0x4eed8503, "add v3.2d, v8.2d, v13.2d" },
    { 0x6ef485ea, "sub v10.2d, v15.2d, v20.2d" },
    { 0x6ef78e4d, "cmeq v13.2d, v18.2d, v23.2d" },
    { 0x6efe3734, "cmhi v20.2d, v25.2d, v30.2d" },
    { 0x6ee53c1b, "cmhs v27.2d, v0.2d, v5.2d" },
    { 0x6eec44e2, "ushl v2.2d, v7.2d, v12.2d" },
    { 0x6ee0b9c9, "neg v9.2d, v14.2d" },
    { 0x4f405797, "shl v23.2d, v28.2d, #0" },
    { 0x4f7f547e, "shl v30.2d, v3.2d, #63" },
    { 0x6f7f0545, "ushr v5.2d, v10.2d, #1" },
    { 0x6f40062c, "ushr v12.2d, v17.2d, #64" },
    { 0x6f794713, "sri v19.2d, v24.2d, #7" },
    { 0x6f4047fa, "sri v26.2d, v31.2d, #64" },
};

/* Returns how many there are, to be as many as in _a64_golden. */
static slong
_a64_encode(uint32_t * w)
{
    slong n = 0;

    w[n++] = a64_rrr(A64_ADD, 0, 1, 2);
    w[n++] = a64_rrrs(A64_ADDS, 3, 4, 5, A64_LSL, 7);
    w[n++] = a64_rrrs(A64_SUB, 6, A64_ZR, 7, A64_ASR, 63);
    w[n++] = a64_cmp(8, 9);
    w[n++] = a64_rrrs(A64_AND, 10, 11, 12, A64_ROR, 1);
    w[n++] = a64_mov(13, 14);
    w[n++] = a64_rrrs(A64_EOR, 15, 16, 17, A64_LSR, 32);
    w[n++] = a64_rrr(A64_ANDS, 18, 19, 20);
    w[n++] = a64_rrr(A64_BIC, 21, 22, 23);
    w[n++] = a64_rrr(A64_ORN, 24, 25, 26);
    w[n++] = a64_rrr(A64_EON, 27, 28, 29);
    w[n++] = a64_rrr(A64_ADC, 0, 1, 2);
    w[n++] = a64_rrr(A64_ADCS, 3, 4, 5);
    w[n++] = a64_rrr(A64_SBC, 6, 7, 8);
    w[n++] = a64_rrr(A64_SBCS, 9, 10, 11);
    w[n++] = a64_rrr(A64_UDIV, 12, 13, 14);
    w[n++] = a64_rrr(A64_SDIV, 15, 16, 17);
    w[n++] = a64_rrr(A64_LSLV, 18, 19, 20);
    w[n++] = a64_rrr(A64_LSRV, 21, 22, 23);
    w[n++] = a64_rrr(A64_ASRV, 24, 25, 26);
    w[n++] = a64_rrr(A64_RORV, 27, 28, 29);
    w[n++] = a64_rrr(A64_UMULH, 0, 1, 2);
    w[n++] = a64_rrr(A64_SMULH, 3, 4, 5);
    w[n++] = a64_rrrr(A64_MADD, 6, 7, 8, 9);
    w[n++] = a64_rrrr(A64_MSUB, 10, 11, 12, 13);
    w[n++] = a64_rr(A64_CLZ, 14, 15);
    w[n++] = a64_rr(A64_RBIT, 16, 17);
    w[n++] = a64_addsub_imm(A64_ADDI, A64_SP, A64_SP, 4095, 0);
    w[n++] = a64_addsub_imm(A64_ADDSI, 0, 1, 1, 1);
    w[n++] = a64_addsub_imm(A64_SUBI, 2, A64_SP, 16, 0);
    w[n++] = a64_cmp_imm(3, 0);
    w[n++] = a64_logical_imm(A64_ANDI, A64_SP, 4, 0xff);
    w[n++] = a64_logical_imm(A64_ORRI, 5, A64_ZR, UINT64_C(0x5555555555555555));
    w[n++] = a64_logical_imm(A64_EORI, 6, 7, UINT64_C(0x8000000000000001));
    w[n++] = a64_logical_imm(A64_ANDSI, 8, 9, UINT64_C(0xfffffffffffffffe));
    w[n++] = a64_mov_imm(A64_MOVN, 10, 0, 0);
    w[n++] = a64_mov_imm(A64_MOVZ, 11, 0xffff, 3);
    w[n++] = a64_mov_imm(A64_MOVK, 12, 0x1234, 1);
    w[n++] = a64_lsr(13, 14, 3);
    w[n++] = a64_asr(15, 16, 63);
    w[n++] = a64_extr(17, 18, 19, 13);
    w[n++] = a64_csel(A64_CSEL, 20, 21, 22, A64_HS);
    w[n++] = a64_cset(23, A64_EQ);
    w[n++] = a64_csel(A64_CSINV, 24, 25, 26, A64_LT);
    w[n++] = a64_csel(A64_CSNEG, 27, 28, 29, A64_GT);
    w[n++] = a64_ldst(A64_LDR, 0, A64_SP, 32760);
    w[n++] = a64_ldst(A64_STR, 1, 2, 0);
    w[n++] = a64_ldr_w(3, 9, 16380);
    w[n++] = a64_ldst_unscaled(A64_LDUR, 3, 4, -256);
    w[n++] = a64_ldst_unscaled(A64_STUR, 5, A64_SP, 255);
    w[n++] = a64_ldst_reg(A64_LDRR, 6, 7, 8, 1);
    w[n++] = a64_ldst_reg(A64_STRR, 9, 10, 11, 0);
    w[n++] = a64_ldst_pair(A64_LDP_POST, 29, 30, A64_SP, 16);
    w[n++] = a64_ldst_pair(A64_STP_PRE, 29, 30, A64_SP, -16);
    w[n++] = a64_ldst_pair(A64_LDP, 19, 20, A64_SP, 504);
    w[n++] = a64_ldst_pair(A64_STP, 21, 22, 23, -512);
    w[n++] = a64_ldst_post(A64_LDR_POST, 7, 2, 255);
    w[n++] = a64_ldst_post(A64_STR_POST, 5, 0, -256);
    w[n++] = a64_ldst_pair(A64_STP_POST, 4, 5, 0, -512);
    w[n++] = a64_b(A64_B, -(INT64_C(1) << 27));
    w[n++] = a64_b(A64_BL, (INT64_C(1) << 27) - 4);
    w[n++] = a64_bcond(A64_LO, -(INT64_C(1) << 20));
    w[n++] = a64_cb(A64_CBZ, 0, (INT64_C(1) << 20) - 4);
    w[n++] = a64_cb(A64_CBNZ, A64_ZR, -4);
    w[n++] = a64_tb(A64_TBZ, 1, 63, 32764);
    w[n++] = a64_tb(A64_TBNZ, 2, 0, -32768);
    w[n++] = a64_br(A64_BR, 16);
    w[n++] = a64_br(A64_BLR, 17);
    w[n++] = a64_ret();
    w[n++] = A64_NOP;
    w[n++] = a64_rrr(A64_FADD, 0, 1, 2);
    w[n++] = a64_rrr(A64_FSUB, 3, 4, 5);
    w[n++] = a64_rrr(A64_FMUL, 6, 7, 8);
    w[n++] = a64_rrr(A64_FDIV, 9, 10, 11);
    w[n++] = a64_rrr(A64_FMAX, 12, 13, 14);
    w[n++] = a64_rrr(A64_FMIN, 15, 16, 17);
    w[n++] = a64_rrrr(A64_FMADD, 18, 19, 20, 21);
    w[n++] = a64_rrrr(A64_FMSUB, 18, 19, 20, 21);
    w[n++] = a64_rrrr(A64_FNMADD, 18, 19, 20, 21);
    w[n++] = a64_rrrr(A64_FNMSUB, 0, 31, 1, 30);
    w[n++] = a64_rr(A64_FNEG, 22, 23);
    w[n++] = a64_rr(A64_FABS, 24, 25);
    w[n++] = a64_rr(A64_FSQRT, 26, 27);
    w[n++] = a64_rr(A64_FMOV, 28, 29);
    w[n++] = a64_rrr(A64_FCMP, 0, 30, 31);
    w[n++] = a64_csel(A64_FCSEL, 0, 1, 2, A64_MI);
    w[n++] = a64_rr(A64_SCVTF, 3, 4);
    w[n++] = a64_rr(A64_FCVTZS, 5, 6);
    w[n++] = a64_fmov_imm(7, a64_fp_imm8(UINT64_C(0x3ff0000000000000)));
    w[n++] = a64_fmov_imm(8, a64_fp_imm8(UINT64_C(0xbfc0000000000000)));
    w[n++] = A64_MOVI0 | 9;
    w[n++] = a64_ldst(A64_LDRD, 10, 11, 8);
    w[n++] = a64_ldst_unscaled(A64_LDURD, 12, 13, -8);
    w[n++] = a64_ldst_reg(A64_LDRDR, 14, 15, 16, 1);
    w[n++] = a64_ldst(A64_STRD, 17, 18, 16);
    w[n++] = a64_ldst_unscaled(A64_STURD, 19, 20, -16);
    w[n++] = a64_ldst_reg(A64_STRDR, 21, 22, 23, 1);
    w[n++] = a64_ldst_pair(A64_LDPD, 24, 25, 26, 16);
    w[n++] = a64_ldst_pair(A64_STPD, 27, 28, 29, -16);
    w[n++] = a64_ldst_post(A64_LDRD_POST, 29, 30, 8);
    w[n++] = a64_ldst_post(A64_STRD_POST, 30, 0, -8);
    w[n++] = a64_ldst_pair(A64_LDPD_POST, 1, 2, 3, 16);
    w[n++] = a64_ldst_pair(A64_STPD_POST, 4, 5, 6, -16);
    w[n++] = a64_rr(A64_FMOV_DX, 0, 1);
    w[n++] = a64_rr(A64_FMOV_XD, 2, 3);
    w[n++] = a64_rrr(A64_FADD, 0, 1, 2) & ~A64_SINGLE;
    w[n++] = a64_rrrr(A64_FMSUB, 18, 19, 20, 21) & ~A64_SINGLE;
    w[n++] = a64_csel(A64_FCSEL, 0, 1, 2, A64_MI) & ~A64_SINGLE;
    w[n++] = a64_rr(A64_SCVTF, 3, 4) & ~A64_SINGLE;
    w[n++] = a64_rr(A64_FCVTZS, 5, 6) & ~A64_SINGLE;
    w[n++] = a64_fmov_imm(8, a64_fp_imm8(UINT64_C(0xbfc0000000000000))) & ~A64_SINGLE;
    w[n++] = a64_rr(A64_LDRS, 10, 11) | (4 / 4) << 10;
    w[n++] = a64_rr(A64_STRS, 17, 18) | (16380 / 4) << 10;
    w[n++] = a64_rr(A64_FMOV_SW, 0, 1);
    w[n++] = a64_rr(A64_FMOV_WS, 2, 3);
    w[n++] = a64_rrr(A64_ADD, 0, 1, 2) & ~A64_SF;
    w[n++] = a64_rrr(A64_ADCS, 3, 4, 5) & ~A64_SF;
    w[n++] = a64_rrr(A64_SUBS, 6, 7, 8) & ~A64_SF;
    w[n++] = a64_rrrr(A64_MADD, 9, 10, 11, 12) & ~A64_SF;
    w[n++] = a64_rr(A64_CLZ, 13, 14) & ~A64_SF;
    w[n++] = a64_rrr(A64_RORV, 15, 16, 17) & ~A64_SF;
    w[n++] = a64_addsub_imm(A64_ADDI, 18, 19, 4095, 0) & ~A64_SF;
    w[n++] = a64_lsl_w(20, 21, 5);
    w[n++] = a64_lsr_w(22, 23, 31);
    w[n++] = a64_extr_w(24, 25, 25, 7);
    w[n++] = a64_ldst_size(a64_rr(A64_LDR, 26, 27) | 4095 << 10, 1);
    w[n++] = a64_ldst_size(a64_rr(A64_STR, 28, 0), 1);
    w[n++] = a64_ldst_size(a64_rr(A64_LDR, 1, 2) | 4095 << 10, 2);
    w[n++] = a64_ldst_size(a64_rr(A64_STR, 3, 4) | 1 << 10, 2);
    w[n++] = a64_ldst_size(a64_ldst_unscaled(A64_LDUR, 5, 6, -1), 1);
    w[n++] = a64_ldst_size(a64_ldst_unscaled(A64_STUR, 7, 8, -3), 2);
    w[n++] = a64_ldst_size(a64_ldst_post(A64_LDR_POST, 9, 10, 1), 1);
    w[n++] = a64_ldst_size(a64_ldst_post(A64_STR_POST, 11, 12, -2), 2);
    w[n++] = a64_ldst_size(a64_ldst_reg(A64_LDRR, 13, 14, 15, 1), 1);
    w[n++] = a64_ldst_size(a64_ldst_reg(A64_STRR, 16, 17, 18, 1), 2);
    w[n++] = a64_ldst_size(a64_rr(A64_LDR, 19, 20) | 1 << 10, 4);
    w[n++] = a64_ldst_size(a64_rr(A64_STR, 21, 22) | 2 << 10, 4);
    w[n++] = a64_rr(A64_CTZ, 3, 4);
    w[n++] = a64_rr(A64_CTZ, 5, 6) & ~A64_SF;
    w[n++] = a64_rr(A64_CNT, 7, 8);
    w[n++] = a64_rr(A64_RBIT, 11, 12) & ~A64_SF;
    w[n++] = a64_rr(A64_FRINTN, 1, 2);
    w[n++] = a64_rr(A64_FRINTP, 3, 4);
    w[n++] = a64_rr(A64_FRINTM, 5, 6);
    w[n++] = a64_rr(A64_FRINTN, 1, 2) & ~A64_SINGLE;
    w[n++] = a64_rr(A64_FRINTP, 3, 4) & ~A64_SINGLE;
    w[n++] = a64_rr(A64_FRINTM, 5, 6) & ~A64_SINGLE;
    w[n++] = a64_rr(A64_CNT_8B, 7, 8);
    w[n++] = a64_rr(A64_ADDV_8B, 9, 10);
    w[n++] = a64_rrr(A64_VFADD, 0, 1, 2);
    w[n++] = a64_rrr(A64_VFADD, 0, 1, 2) & ~A64_SINGLE;
    w[n++] = a64_rrr(A64_VFSUB, 3, 4, 5);
    w[n++] = a64_rrr(A64_VFMUL, 6, 7, 8);
    w[n++] = a64_rrr(A64_VFDIV, 9, 10, 11);
    w[n++] = a64_rrr(A64_VFMAX, 12, 13, 14);
    w[n++] = a64_rrr(A64_VFMIN, 15, 16, 17);
    w[n++] = a64_rrr(A64_VFMLA, 18, 19, 20);
    w[n++] = a64_rrr(A64_VFMLS, 21, 22, 23);
    w[n++] = a64_rrr(A64_VFMLS, 21, 22, 23) & ~A64_SINGLE;
    w[n++] = a64_rr(A64_VFABS, 24, 25);
    w[n++] = a64_rr(A64_VFNEG, 26, 27);
    w[n++] = a64_rr(A64_VFSQRT, 28, 29);
    w[n++] = a64_rr(A64_VFSQRT, 28, 29) & ~A64_SINGLE;
    w[n++] = a64_rr(A64_VFRINTN, 30, 31);
    w[n++] = a64_rr(A64_VFRINTP, 1, 2);
    w[n++] = a64_rr(A64_VFRINTM, 3, 4);
    w[n++] = a64_rr(A64_UCVTF, 1, 2);
    w[n++] = a64_rr(A64_FCVTZU, 30, 9);
    w[n++] = a64_rr(A64_VUCVTF, 3, 31);
    w[n++] = a64_rr(A64_VFCVTZU, 17, 4);
    w[n++] = a64_rr(A64_VFRINTP, 1, 2) & ~A64_SINGLE;
    w[n++] = a64_vfmov_imm(5, a64_fp_imm8(UINT64_C(0x3ff0000000000000)), 0);
    w[n++] = a64_vfmov_imm(6, a64_fp_imm8(UINT64_C(0xbfc0000000000000)), 0);
    w[n++] = a64_vfmov_imm(6, a64_fp_imm8(UINT64_C(0xbfc0000000000000)), 1);
    w[n++] = a64_vdup(7, 8, 0, 8);
    w[n++] = a64_vdup(9, 10, 0, 4);
    w[n++] = a64_vget(11, 12, 1, 8);
    w[n++] = a64_vget(13, 14, 3, 4);
    w[n++] = a64_vins(15, 1, 16, 0, 8);
    w[n++] = a64_vins(17, 2, 18, 0, 4);
    w[n++] = a64_vmov(19, 20);
    w[n++] = a64_rrr(A64_VFCMEQ, 0, 1, 2);
    w[n++] = a64_rrr(A64_VFCMEQ, 0, 1, 2) & ~A64_SINGLE;
    w[n++] = a64_rrr(A64_VFCMGE, 3, 4, 5);
    w[n++] = a64_rrr(A64_VFCMGT, 6, 7, 8);
    w[n++] = a64_rrr(A64_VFCMGT, 6, 7, 8) & ~A64_SINGLE;
    w[n++] = a64_rrr(A64_VAND, 9, 10, 11);
    w[n++] = a64_rrr(A64_VORR, 12, 13, 14);
    w[n++] = a64_rrr(A64_VEOR, 15, 16, 17);
    w[n++] = a64_rrr(A64_VBSL, 18, 19, 20);
    w[n++] = a64_rr(A64_VNOT, 21, 22);
    w[n++] = a64_vdupx(23, 24, 8);
    w[n++] = a64_vdupx(25, 26, 4);
    w[n++] = a64_vgetx(27, 28, 1, 8);
    w[n++] = a64_vgetx(29, 30, 3, 4);
    w[n++] = a64_vinsx(31, 1, 1, 8);
    w[n++] = a64_vinsx(2, 2, 3, 4);
    w[n++] = a64_ldst_q(A64_LDRQ, 10, 11, 16);
    w[n++] = a64_ldst_q(A64_STRQ, 17, 18, 65520);
    w[n++] = a64_ldst_unscaled(A64_LDURQ, 12, 13, -8);
    w[n++] = a64_ldst_unscaled(A64_STURQ, 19, A64_SP, 255);
    w[n++] = a64_ldst_reg(A64_LDRQR, 14, 15, 16, 1);
    w[n++] = a64_ldst_reg(A64_STRQR, 14, 15, 16, 0);
    w[n++] = a64_ldst_post(A64_LDRQ_POST, 29, 30, 16);
    w[n++] = a64_ldst_post(A64_STRQ_POST, 30, 0, -16);
    w[n++] = a64_ldst_pair_q(A64_LDPQ, 24, 25, 26, 32);
    w[n++] = a64_ldst_pair_q(A64_STPQ, 27, 28, A64_SP, -1024);
    w[n++] = a64_ldst_pair_q(A64_LDPQ_POST, 1, 2, 3, 32);
    w[n++] = a64_ldst_pair_q(A64_STPQ_POST, 4, 5, 6, -32);
    w[n++] = a64_rrr(A64_VADD, 3, 8, 13);
    w[n++] = a64_rrr(A64_VSUB, 10, 15, 20);
    w[n++] = a64_rrr(A64_VMUL, 17, 22, 27);
    w[n++] = a64_rrr(A64_VMLA, 24, 29, 2);
    w[n++] = a64_rrr(A64_VUMAX, 31, 4, 9);
    w[n++] = a64_rrr(A64_VUMIN, 6, 11, 16);
    w[n++] = a64_rrr(A64_VCMEQ, 13, 18, 23);
    w[n++] = a64_rrr(A64_VCMHI, 20, 25, 30);
    w[n++] = a64_rrr(A64_VCMHS, 27, 0, 5);
    w[n++] = a64_rrr(A64_VUSHL, 2, 7, 12);
    w[n++] = a64_rr(A64_VNEG, 9, 14);
    w[n++] = a64_rr(A64_VREV32, 16, 21);
    w[n++] = a64_vshift(A64_VSHL, 23, 28, 0);
    w[n++] = a64_vshift(A64_VSHL, 30, 3, 31);
    w[n++] = a64_vshift(A64_VUSHR, 5, 10, 1);
    w[n++] = a64_vshift(A64_VUSHR, 12, 17, 32);
    w[n++] = a64_vshift(A64_VSRI, 19, 24, 7);
    w[n++] = a64_vshift(A64_VSRI, 26, 31, 32);
    w[n++] = a64_rrr(A64_VUMULL, 3, 8, 13);
    w[n++] = a64_rrr(A64_VUMULL2, 10, 15, 20);
    w[n++] = a64_rrr(A64_VUZP1, 17, 22, 27);
    w[n++] = a64_rrr(A64_VUZP2, 24, 29, 2);
    w[n++] = a64_rr(A64_VREV64, 9, 14);
    w[n++] = a64_vext(1, 2, 3, 4);
    w[n++] = a64_vext(31, 16, 9, 15);
    w[n++] = a64_rr(A64_VUXTL_8B, 3, 8);
    w[n++] = a64_rr(A64_VUXTL_4H, 31, 16);
    w[n++] = a64_rr(A64_VXTN_8H, 10, 15);
    w[n++] = a64_rr(A64_VXTN_4S, 17, 30);
    w[n++] = a64_rrr(A64_VUMULL_4H, 5, 10, 15);
    w[n++] = a64_rrr(A64_VUMLAL_4H, 24, 29, 2);
    w[n++] = a64_rrr(A64_VADD | A64_VD, 3, 8, 13);
    w[n++] = a64_rrr(A64_VSUB | A64_VD, 10, 15, 20);
    w[n++] = a64_rrr(A64_VCMEQ | A64_VD, 13, 18, 23);
    w[n++] = a64_rrr(A64_VCMHI | A64_VD, 20, 25, 30);
    w[n++] = a64_rrr(A64_VCMHS | A64_VD, 27, 0, 5);
    w[n++] = a64_rrr(A64_VUSHL | A64_VD, 2, 7, 12);
    w[n++] = a64_rr(A64_VNEG | A64_VD, 9, 14);
    w[n++] = a64_vshift_2d(A64_VSHL, 23, 28, 0);
    w[n++] = a64_vshift_2d(A64_VSHL, 30, 3, 63);
    w[n++] = a64_vshift_2d(A64_VUSHR, 5, 10, 1);
    w[n++] = a64_vshift_2d(A64_VUSHR, 12, 17, 64);
    w[n++] = a64_vshift_2d(A64_VSRI, 19, 24, 7);
    w[n++] = a64_vshift_2d(A64_VSRI, 26, 31, 64);
    return n;
}

/* The value of the bitmask immediate with fields f = N:immr:imms, as the
 * architecture decodes it; 0 if the fields are reserved. */
static uint64_t
_a64_decode_bitmask(int32_t f)
{
    unsigned n = (f >> 12) & 1, immr = (f >> 6) & 63, imms = f & 63, len, size, s, r, k;
    uint64_t e, x = 0, mask;

    /* the element size is given by the highest bit of N:~imms */
    k = (n << 6) | (~imms & 63);
    if (k == 0)
        return 0;
    for (len = 6; !((k >> len) & 1); len--)
        ;
    if (len == 0)
        return 0;

    size = 1u << len;
    s = imms & (size - 1);
    r = immr & (size - 1);
    if (s == size - 1)
        return 0;

    mask = (size == 64) ? UINT64_MAX : (UINT64_C(1) << size) - 1;
    e = (UINT64_C(1) << (s + 1)) - 1;
    if (r != 0)
        e = ((e >> r) | (e << (size - r))) & mask;
    for (k = 0; k < 64; k += size)
        x |= e << k;

    return x;
}

static int
_a64_cmp_u64(const void * a, const void * b)
{
    uint64_t x = *(const uint64_t *) a, y = *(const uint64_t *) b;

    return (x > y) - (x < y);
}

#if defined(__aarch64__) || defined(_M_ARM64)

typedef struct { uint64_t lo, hi; } _a64_pair;

/* Sets f to the n words of w, and checks that this works. */
#define _A64_SET(f, w, n) \
    do { \
        if (_slp_code_set(f, w, 4 * (n), -1) != SLP_SUCCESS || (f)->entry == NULL) \
            TEST_FUNCTION_FAIL("cannot set code\n"); \
    } while (0)

#endif

TEST_FUNCTION_START(slp_arm64, state)
{
    slong i, n = sizeof(_a64_golden) / sizeof(_a64_golden[0]);
    uint32_t w[1000];

    /* encodings agree with LLVM's */
    if (_a64_encode(w) != n)
        TEST_FUNCTION_FAIL("not as many instructions as references\n");
    for (i = 0; i < n; i++)
        if (w[i] != _a64_golden[i].ref)
            TEST_FUNCTION_FAIL("%s: %08x, expected %08x\n", _a64_golden[i].as,
                    (unsigned) w[i], (unsigned) _a64_golden[i].ref);

    /* the fmov immediates: each imm8 is found again from its double (as
       VFPExpandImm makes it), and doubles of no imm8 are rejected */
    {
        int k;

        for (k = 0; k < 256; k++)
        {
            unsigned b = (k >> 6) & 1;
            uint64_t e = ((uint64_t) (b ^ 1) << 10) | (b ? UINT64_C(0xff) << 2 : 0) | ((k >> 4) & 3);
            uint64_t x = ((uint64_t) (k >> 7) << 63) | e << 52 | (uint64_t) (k & 15) << 48;

            if (a64_fp_imm8(x) != k)
                TEST_FUNCTION_FAIL("fmov imm8 %d: %d\n", k, a64_fp_imm8(x));
        }
        if (a64_fp_imm8(0) != -1 || a64_fp_imm8(UINT64_C(0x3ff0000000000001)) != -1
                || a64_fp_imm8(UINT64_C(0x3ff8000000000000) + (UINT64_C(1) << 47)) != -1
                || a64_fp_imm8(UINT64_C(0x4040000000000000)) != -1          /* 32 */
                || a64_fp_imm8(UINT64_C(0x3fb0000000000000)) != -1          /* 1/16 */
                || a64_fp_imm8(UINT64_C(0x7ff0000000000000)) != -1)
            TEST_FUNCTION_FAIL("fmov imm8 of no immediate\n");
    }

    /* the condition codes and their negations */
    if (A64_INVERT(A64_EQ) != A64_NE || A64_INVERT(A64_HS) != A64_LO
            || A64_INVERT(A64_HI) != A64_LS || A64_INVERT(A64_GE) != A64_LT
            || A64_INVERT(A64_LE) != A64_GT)
        TEST_FUNCTION_FAIL("condition codes\n");

    /* all 5334 bitmask immediates are accepted, with fields that decode to
       them, and other values are rejected */
    {
        uint64_t * all = flint_malloc(5334 * sizeof(uint64_t));
        slong nr = 0, k;
        unsigned size, ones, r, j;

        for (size = 2; size <= 64; size *= 2)
            for (ones = 1; ones < size; ones++)
                for (r = 0; r < size; r++)
                {
                    uint64_t mask = (size == 64) ? UINT64_MAX : (UINT64_C(1) << size) - 1;
                    uint64_t e = (UINT64_C(1) << ones) - 1, x = 0;
                    int32_t f;

                    if (r != 0)
                        e = ((e >> r) | (e << (size - r))) & mask;
                    for (j = 0; j < 64; j += size)
                        x |= e << j;

                    f = a64_bitmask(x);
                    if (f < 0 || _a64_decode_bitmask(f) != x)
                        TEST_FUNCTION_FAIL("bitmask %016wx: fields %d\n", (ulong) x, (int) f);

                    all[nr++] = x;
                }

        if (nr != 5334)
            TEST_FUNCTION_FAIL("%wd bitmasks\n", nr);

        qsort(all, nr, sizeof(uint64_t), _a64_cmp_u64);
        for (k = 1; k < nr; k++)
            if (all[k] == all[k - 1])
                TEST_FUNCTION_FAIL("bitmask %016wx twice\n", (ulong) all[k]);

        for (k = 0; k < 10000 * flint_test_multiplier(); k++)
        {
            uint64_t x;
            int32_t f;
            int member;

            switch (n_randint(state, 3))
            {
                case 0: x = n_randtest(state); break;
                case 1: x = all[n_randint(state, nr)] ^ (UWORD(1) << n_randint(state, 64)); break;
                default: x = all[n_randint(state, nr)];
            }

            f = a64_bitmask(x);
            member = bsearch(&x, all, nr, sizeof(uint64_t), _a64_cmp_u64) != NULL;
            if (member != (f >= 0) || (member && _a64_decode_bitmask(f) != x))
                TEST_FUNCTION_FAIL("bitmask %016wx: fields %d\n", (ulong) x, (int) f);
        }

        flint_free(all);
    }

#if defined(__aarch64__) || defined(_M_ARM64)
    /* code runs, and may be replaced */
    {
        slp_code_t f;
        uint32_t c[32];
        slong k;

        slp_code_init(f);

        /* (a, b) -> a b mod 2^64 + floor(a b / 2^64) */
        c[0] = a64_rrr(A64_UMULH, 2, 0, 1);
        c[1] = a64_mul(0, 0, 1);
        c[2] = a64_rrr(A64_ADD, 0, 0, 2);
        c[3] = a64_ret();
        _A64_SET(f, c, 4);
        for (k = 0; k < 100; k++)
        {
            ulong a = n_randtest(state), b = n_randtest(state), hi, lo;
            uint64_t (* fn)(uint64_t, uint64_t) = (uint64_t (*)(uint64_t, uint64_t)) f->entry;

            umul_ppmm(hi, lo, a, b);
            if (fn(a, b) != lo + hi)
                TEST_FUNCTION_FAIL("mul: wrong value\n");
        }

        /* the sum of x[0], ..., x[n - 1]: a forward branch and a loop */
        k = 0;
        c[k++] = a64_mov(2, A64_ZR);
        c[k++] = a64_cb(A64_CBZ, 1, 4 * 7);                 /* to the last mov */
        c[k++] = a64_mov(4, A64_ZR);
        c[k++] = a64_ldst_reg(A64_LDRR, 3, 0, 4, 1);        /* loop: */
        c[k++] = a64_rrr(A64_ADD, 2, 2, 3);
        c[k++] = a64_addsub_imm(A64_ADDI, 4, 4, 1, 0);
        c[k++] = a64_cmp(4, 1);
        c[k++] = a64_bcond(A64_NE, -4 * 4);                 /* to loop */
        c[k++] = a64_mov(0, 2);
        c[k++] = a64_ret();
        _A64_SET(f, c, k);
        {
            uint64_t x[20], s = 0;
            uint64_t (* fn)(const uint64_t *, uint64_t) = (uint64_t (*)(const uint64_t *, uint64_t)) f->entry;

            for (k = 0; k <= 20; k++)
            {
                if (fn(x, k) != s)
                    TEST_FUNCTION_FAIL("sum of %wd: wrong value\n", k);
                if (k < 20)
                    s += x[k] = n_randtest(state);
            }
        }

        /* (a1:a0) + (b1:b0), returned in x0, x1, using x19 with a frame */
        k = 0;
        c[k++] = a64_ldst_pair(A64_STP_PRE, 29, 30, A64_SP, -32);
        c[k++] = a64_addsub_imm(A64_ADDI, 29, A64_SP, 0, 0);
        c[k++] = a64_ldst(A64_STR, 19, A64_SP, 16);
        c[k++] = a64_rrr(A64_ADDS, 19, 0, 2);
        c[k++] = a64_rrr(A64_ADC, 1, 1, 3);
        c[k++] = a64_mov(0, 19);
        c[k++] = a64_ldst(A64_LDR, 19, A64_SP, 16);
        c[k++] = a64_ldst_pair(A64_LDP_POST, 29, 30, A64_SP, 32);
        c[k++] = a64_ret();
        _A64_SET(f, c, k);
        for (k = 0; k < 100; k++)
        {
            ulong a0 = n_randtest(state), a1 = n_randtest(state);
            ulong b0 = n_randtest(state), b1 = n_randtest(state), s0, s1;
            _a64_pair (* fn)(uint64_t, uint64_t, uint64_t, uint64_t)
                = (_a64_pair (*)(uint64_t, uint64_t, uint64_t, uint64_t)) f->entry;
            _a64_pair r = fn(a0, a1, b0, b1);

            add_ssaaaa(s1, s0, a1, a0, b1, b0);
            if (r.lo != s0 || r.hi != s1)
                TEST_FUNCTION_FAIL("add: wrong value\n");
        }

        /* the first code again, in the same object */
        c[0] = a64_rrr(A64_UMULH, 2, 0, 1);
        c[1] = a64_mul(0, 0, 1);
        c[2] = a64_rrr(A64_ADD, 0, 0, 2);
        c[3] = a64_ret();
        _A64_SET(f, c, 4);
        if (((uint64_t (*)(uint64_t, uint64_t)) f->entry)(3, 5) != 15)
            TEST_FUNCTION_FAIL("replaced code: wrong value\n");

        slp_code_clear(f);
        if (f->base != NULL || f->entry != NULL)
            TEST_FUNCTION_FAIL("not cleared\n");
    }
#endif

    TEST_FUNCTION_END(state);
}

/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <string.h>
#include "test_helpers.h"
#include "ulong_extras.h"
#include "slp.h"
#include "../jit.h"
#include "../arm64.h"

/* Instructions and their text by llvm-mc --disassemble (LLVM 22), a few of
   each kind of every mnemonic: from the encoder, and from random words
   that the disassembler takes. */
static const struct { uint32_t w; const char * s; } _disasm_golden[] = {
        { UINT32_C(0x9a1603a7), "adc x7, x29, x22" },
        { UINT32_C(0x9a1f0028), "adc x8, x1, xzr" },
        { UINT32_C(0xba0400ed), "adcs x13, x7, x4" },
        { UINT32_C(0xba0a03e0), "adcs x0, xzr, x10" },
        { UINT32_C(0x912ef4e3), "add x3, x7, #3005" },
        { UINT32_C(0x8b1603e9), "add x9, xzr, x22" },
        { UINT32_C(0x9122f7f4), "add x20, sp, #2237" },
        { UINT32_C(0x9150470b), "add x11, x24, #1041, lsl #12" },
        { UINT32_C(0x8b1a7fec), "add x12, xzr, x26, lsl #31" },
        { UINT32_C(0x915d7ffe), "add x30, sp, #1887, lsl #12" },
        { UINT32_C(0xb111a843), "adds x3, x2, #1130" },
        { UINT32_C(0xab1603f6), "adds x22, xzr, x22" },
        { UINT32_C(0xb10533f3), "adds x19, sp, #332" },
        { UINT32_C(0xb1682548), "adds x8, x10, #2569, lsl #12" },
        { UINT32_C(0xab8723f9), "adds x25, xzr, x7, asr #8" },
        { UINT32_C(0xb15f9bf0), "adds x16, sp, #2022, lsl #12" },
        { UINT32_C(0x9249ad1b), "and x27, x8, #0xff800007ffffffff" },
        { UINT32_C(0x9206abf3), "and x19, xzr, #0xfc1ffc1ffc1ffc1f" },
        { UINT32_C(0x927d705f), "and sp, x2, #0xfffffff8" },
        { UINT32_C(0x926f5bff), "and sp, xzr, #0xfffffe0000" },
        { UINT32_C(0x8ad1cae6), "and x6, x23, x17, ror #50" },
        { UINT32_C(0x8a0063fa), "and x26, xzr, x0, lsl #24" },
        { UINT32_C(0xf205a280), "ands x0, x20, #0xf80ff80ff80ff80f" },
        { UINT32_C(0xea1403ec), "ands x12, xzr, x20" },
        { UINT32_C(0xea0f07dc), "ands x28, x30, x15, lsl #1" },
        { UINT32_C(0xea5c0bf8), "ands x24, xzr, x28, lsr #2" },
        { UINT32_C(0x9371fc8f), "asr x15, x4, #49" },
        { UINT32_C(0x936bffee), "asr x14, xzr, #43" },
        { UINT32_C(0x15af3ce5), "b #113046420" },
        { UINT32_C(0x17ebd76c), "b #-5284432" },
        { UINT32_C(0x542a1cee), "b.al #344988" },
        { UINT32_C(0x54c8bf6e), "b.al #-452628" },
        { UINT32_C(0x54070460), "b.eq #57484" },
        { UINT32_C(0x54dcf920), "b.eq #-286940" },
        { UINT32_C(0x54400a2a), "b.ge #524612" },
        { UINT32_C(0x549b1baa), "b.ge #-826508" },
        { UINT32_C(0x541fd20c), "b.gt #260672" },
        { UINT32_C(0x54d7512c), "b.gt #-333276" },
        { UINT32_C(0x546603e8), "b.hi #835708" },
        { UINT32_C(0x54b74388), "b.hi #-595856" },
        { UINT32_C(0x54161102), "b.hs #180768" },
        { UINT32_C(0x54f6d742), "b.hs #-75032" },
        { UINT32_C(0x5447192d), "b.le #582436" },
        { UINT32_C(0x549232cd), "b.le #-899496" },
        { UINT32_C(0x543601c3), "b.lo #442424" },
        { UINT32_C(0x54c53fc3), "b.lo #-481288" },
        { UINT32_C(0x5419dd09), "b.ls #211872" },
        { UINT32_C(0x549e2149), "b.ls #-801752" },
        { UINT32_C(0x542b7d6b), "b.lt #356268" },
        { UINT32_C(0x54cff8cb), "b.lt #-393448" },
        { UINT32_C(0x54484f04), "b.mi #592352" },
        { UINT32_C(0x54d07e64), "b.mi #-389172" },
        { UINT32_C(0x5434bb01), "b.ne #431968" },
        { UINT32_C(0x549da9c1), "b.ne #-805576" },
        { UINT32_C(0x5455d08f), "b.nv #702992" },
        { UINT32_C(0x54af32af), "b.nv #-661932" },
        { UINT32_C(0x5470a765), "b.pl #922860" },
        { UINT32_C(0x54b20625), "b.pl #-638780" },
        { UINT32_C(0x541d4227), "b.vc #239684" },
        { UINT32_C(0x54c85da7), "b.vc #-455756" },
        { UINT32_C(0x541628c6), "b.vs #181528" },
        { UINT32_C(0x54814c86), "b.vs #-1037936" },
        { UINT32_C(0x8a260066), "bic x6, x3, x6" },
        { UINT32_C(0x8a3d03f5), "bic x21, xzr, x29" },
        { UINT32_C(0x8ab7b35d), "bic x29, x26, x23, asr #44" },
        { UINT32_C(0x8a3feddb), "bic x27, x14, xzr, lsl #59" },
        { UINT32_C(0xea3b02d9), "bics x25, x22, x27" },
        { UINT32_C(0xea21017f), "bics xzr, x11, x1" },
        { UINT32_C(0xeaaf0876), "bics x22, x3, x15, asr #2" },
        { UINT32_C(0xea3f7663), "bics x3, x19, xzr, lsl #29" },
        { UINT32_C(0x94ab321f), "bl #44877948" },
        { UINT32_C(0x967655b0), "bl #-103196992" },
        { UINT32_C(0xd63f0100), "blr x8" },
        { UINT32_C(0xd63f03e0), "blr xzr" },
        { UINT32_C(0xd61f0080), "br x4" },
        { UINT32_C(0xd61f03e0), "br xzr" },
        { UINT32_C(0xb54f6cec), "cbnz x12, #650652" },
        { UINT32_C(0xb5f3db44), "cbnz x4, #-99480" },
        { UINT32_C(0xb503705f), "cbnz xzr, #28168" },
        { UINT32_C(0xb5966b1f), "cbnz xzr, #-864928" },
        { UINT32_C(0xb45c60fd), "cbz x29, #756764" },
        { UINT32_C(0xb4c455a5), "cbz x5, #-488780" },
        { UINT32_C(0xb46e011f), "cbz xzr, #901152" },
        { UINT32_C(0xb4db0adf), "cbz xzr, #-302760" },
        { UINT32_C(0x9a9b6772), "cinc x18, x27, vc" },
        { UINT32_C(0x9a9ec7df), "cinc xzr, x30, le" },
        { UINT32_C(0xda800012), "cinv x18, x0, ne" },
        { UINT32_C(0xda9792ff), "cinv xzr, x23, hi" },
        { UINT32_C(0xdac01222), "clz x2, x17" },
        { UINT32_C(0xdac0115f), "clz xzr, x10" },
        { UINT32_C(0xab0902ff), "cmn x23, x9" },
        { UINT32_C(0xab1f01bf), "cmn x13, xzr" },
        { UINT32_C(0xb10527ff), "cmn sp, #329" },
        { UINT32_C(0xab9835ff), "cmn x15, x24, asr #13" },
        { UINT32_C(0xab1f819f), "cmn x12, xzr, lsl #32" },
        { UINT32_C(0xeb15037f), "cmp x27, x21" },
        { UINT32_C(0xeb1f001f), "cmp x0, xzr" },
        { UINT32_C(0xf10727ff), "cmp sp, #457" },
        { UINT32_C(0xeb0810ff), "cmp x7, x8, lsl #4" },
        { UINT32_C(0xeb9f009f), "cmp x4, xzr, asr #0" },
        { UINT32_C(0xf1618bff), "cmp sp, #2146, lsl #12" },
        { UINT32_C(0xda91363c), "cneg x28, x17, hs" },
        { UINT32_C(0xda9f47f1), "cneg x17, xzr, pl" },
        { UINT32_C(0x9a8bb126), "csel x6, x9, x11, lt" },
        { UINT32_C(0x9a9f23e6), "csel x6, xzr, xzr, hs" },
        { UINT32_C(0x9a9f17fb), "cset x27, eq" },
        { UINT32_C(0x9a9f17ff), "cset xzr, eq" },
        { UINT32_C(0xda9fb3f4), "csetm x20, ge" },
        { UINT32_C(0xda9f73ff), "csetm xzr, vs" },
        { UINT32_C(0x9a9db617), "csinc x23, x16, x29, lt" },
        { UINT32_C(0x9a9d47e6), "csinc x6, xzr, x29, mi" },
        { UINT32_C(0xda84c152), "csinv x18, x10, x4, gt" },
        { UINT32_C(0xda9fb3ca), "csinv x10, x30, xzr, lt" },
        { UINT32_C(0xda8a071b), "csneg x27, x24, x10, eq" },
        { UINT32_C(0xda8a565f), "csneg xzr, x18, x10, pl" },
        { UINT32_C(0xca360387), "eon x7, x28, x22" },
        { UINT32_C(0xcae9d8e6), "eon x6, x7, x9, ror #54" },
        { UINT32_C(0xca3f9a29), "eon x9, x17, xzr, lsl #38" },
        { UINT32_C(0xd226d78a), "eor x10, x28, #0xfcfcfcfcfcfcfcfc" },
        { UINT32_C(0xd20f43e2), "eor x2, xzr, #0xfffe0003fffe0003" },
        { UINT32_C(0xd230263f), "eor sp, x17, #0x3ff000003ff0000" },
        { UINT32_C(0xd200ebff), "eor sp, xzr, #0x7777777777777777" },
        { UINT32_C(0xcadd8f0f), "eor x15, x24, x29, ror #35" },
        { UINT32_C(0xcac003eb), "eor x11, xzr, x0, ror #0" },
        { UINT32_C(0x93c70e06), "extr x6, x16, x7, #3" },
        { UINT32_C(0x93de1fe0), "extr x0, xzr, x30, #7" },
        { UINT32_C(0xa9406219), "ldp x25, x24, [x16]" },
        { UINT32_C(0xf8408425), "ldr x5, [x1], #8" },
        { UINT32_C(0xf8100405), "str x5, [x0], #-256" },
        { UINT32_C(0xa8821404), "stp x4, x5, [x0], #32" },
        { UINT32_C(0xa95caf27), "ldp x7, x11, [x25, #456]" },
        { UINT32_C(0xa96b79a0), "ldp x0, x30, [x13, #-336]" },
        { UINT32_C(0xa8c9df22), "ldp x2, x23, [x25], #152" },
        { UINT32_C(0xa8fd2d18), "ldp x24, x11, [x8], #-48" },
        { UINT32_C(0xa9d82d46), "ldp x6, x11, [x10, #384]!" },
        { UINT32_C(0xa9f5e046), "ldp x6, x24, [x2, #-168]!" },
        { UINT32_C(0xa95d73bf), "ldp xzr, x28, [x29, #464]" },
        { UINT32_C(0xa977c6df), "ldp xzr, x17, [x22, #-136]" },
        { UINT32_C(0xa8c5f0df), "ldp xzr, x28, [x6], #88" },
        { UINT32_C(0xa8f4501f), "ldp xzr, x20, [x0], #-192" },
        { UINT32_C(0xa9d0da9f), "ldp xzr, x22, [x20, #264]!" },
        { UINT32_C(0xa9e9d43f), "ldp xzr, x21, [x1, #-360]!" },
        { UINT32_C(0xa9416fe3), "ldp x3, x27, [sp, #16]" },
        { UINT32_C(0xa9660be9), "ldp x9, x2, [sp, #-416]" },
        { UINT32_C(0xa8c3d3f9), "ldp x25, x20, [sp], #56" },
        { UINT32_C(0xa8f25fee), "ldp x14, x23, [sp], #-224" },
        { UINT32_C(0xa9c96ff8), "ldp x24, x27, [sp, #144]!" },
        { UINT32_C(0xa9e28fef), "ldp x15, x3, [sp, #-472]!" },
        { UINT32_C(0xa8d4fff6), "ldp x22, xzr, [sp], #328" },
        { UINT32_C(0xa8f0fff0), "ldp x16, xzr, [sp], #-248" },
        { UINT32_C(0xf9400276), "ldr x22, [x19]" },
        { UINT32_C(0xfd400020), "ldr d0, [x1]" },
        { UINT32_C(0xfd4007ff), "ldr d31, [sp, #8]" },
        { UINT32_C(0x9e6700be), "fmov d30, x5" },
        { UINT32_C(0x9e6703ff), "fmov d31, xzr" },
        { UINT32_C(0x9e6603c7), "fmov x7, d30" },
        { UINT32_C(0x9e66001f), "fmov xzr, d0" },
        { UINT32_C(0xf94ba5d1), "ldr x17, [x14, #5960]" },
        { UINT32_C(0xf949839f), "ldr xzr, [x28, #4864]" },
        { UINT32_C(0xf86d6be2), "ldr x2, [sp, x13]" },
        { UINT32_C(0xf9595fff), "ldr xzr, [sp, #12984]" },
        { UINT32_C(0xf8677aa6), "ldr x6, [x21, x7, lsl #3]" },
        { UINT32_C(0xf872795f), "ldr xzr, [x10, x18, lsl #3]" },
        { UINT32_C(0xf86b7bec), "ldr x12, [sp, x11, lsl #3]" },
        { UINT32_C(0xf8627bff), "ldr xzr, [sp, x2, lsl #3]" },
        { UINT32_C(0xf84001f7), "ldur x23, [x15]" },
        { UINT32_C(0xf844331e), "ldur x30, [x24, #67]" },
        { UINT32_C(0xf85252f9), "ldur x25, [x23, #-219]" },
        { UINT32_C(0xf84d13df), "ldur xzr, [x30, #209]" },
        { UINT32_C(0xf85b129f), "ldur xzr, [x20, #-79]" },
        { UINT32_C(0xf84393fd), "ldur x29, [sp, #57]" },
        { UINT32_C(0xf85ac3ea), "ldur x10, [sp, #-84]" },
        { UINT32_C(0xf85263ff), "ldur xzr, [sp, #-218]" },
        { UINT32_C(0xd34a24c7), "lsl x7, x6, #54" },
        { UINT32_C(0xd36fb87f), "lsl xzr, x3, #17" },
        { UINT32_C(0xd379fc8c), "lsr x12, x4, #57" },
        { UINT32_C(0xd36afcff), "lsr xzr, x7, #42" },
        { UINT32_C(0x9b014a7c), "madd x28, x19, x1, x18" },
        { UINT32_C(0x9b1043df), "madd xzr, x30, x16, x16" },
        { UINT32_C(0x9b1afd97), "mneg x23, x12, x26" },
        { UINT32_C(0x9b05ffed), "mneg x13, xzr, x5" },
        { UINT32_C(0xd2c2d173), "mov x19, #24786256265216" },
        { UINT32_C(0x92ad8525), "mov x5, #-1814626305" },
        { UINT32_C(0xaa1c03ff), "mov xzr, x28" },
        { UINT32_C(0x928c119f), "mov xzr, #-24717" },
        { UINT32_C(0xb217cbff), "mov sp, #1012762419733073422" },
        { UINT32_C(0xb207dbff), "mov sp, #-72340172838076674" },
        { UINT32_C(0xf28d14af), "movk x15, #26789" },
        { UINT32_C(0xf29e621f), "movk xzr, #62224" },
        { UINT32_C(0xf2e9b186), "movk x6, #19852, lsl #48" },
        { UINT32_C(0xf2f6c37f), "movk xzr, #46619, lsl #48" },
        { UINT32_C(0xd2c00002), "movz x2, #0, lsl #32" },
        { UINT32_C(0x9b108274), "msub x20, x19, x16, x0" },
        { UINT32_C(0x9b098c1f), "msub xzr, x0, x9, x3" },
        { UINT32_C(0x9b0f7c14), "mul x20, x0, x15" },
        { UINT32_C(0x9b1b7fdf), "mul xzr, x30, x27" },
        { UINT32_C(0xaa3203fa), "mvn x26, x18" },
        { UINT32_C(0xaa3f03f6), "mvn x22, xzr" },
        { UINT32_C(0xaa7513f6), "mvn x22, x21, lsr #4" },
        { UINT32_C(0xaa7203ff), "mvn xzr, x18, lsr #0" },
        { UINT32_C(0xcb0f03f5), "neg x21, x15" },
        { UINT32_C(0xcb1503ff), "neg xzr, x21" },
        { UINT32_C(0xcb9b0bf4), "neg x20, x27, asr #2" },
        { UINT32_C(0xcb9f13fa), "neg x26, xzr, asr #4" },
        { UINT32_C(0xeb1603fe), "negs x30, x22" },
        { UINT32_C(0xeb5683fe), "negs x30, x22, lsr #32" },
        { UINT32_C(0xeb5f2bed), "negs x13, xzr, lsr #10" },
        { UINT32_C(0xda1e03f4), "ngc x20, x30" },
        { UINT32_C(0xda1f03ff), "ngc xzr, xzr" },
        { UINT32_C(0xfa0a03e2), "ngcs x2, x10" },
        { UINT32_C(0xfa1f03eb), "ngcs x11, xzr" },
        { UINT32_C(0xd503201f), "nop" },
        { UINT32_C(0xaa2f0378), "orn x24, x27, x15" },
        { UINT32_C(0xaa3f01f2), "orn x18, x15, xzr" },
        { UINT32_C(0xaaf22e9c), "orn x28, x20, x18, ror #11" },
        { UINT32_C(0xaae854ff), "orn xzr, x7, x8, ror #21" },
        { UINT32_C(0xb2262cf5), "orr x21, x7, #0xfc00003ffc00003f" },
        { UINT32_C(0xaa0103bf), "orr xzr, x29, x1" },
        { UINT32_C(0xb203cd5f), "orr sp, x10, #0xe1e1e1e1e1e1e1e1" },
        { UINT32_C(0xaac282d5), "orr x21, x22, x2, ror #32" },
        { UINT32_C(0xaa1e13e5), "orr x5, xzr, x30, lsl #4" },
        { UINT32_C(0xdac00205), "rbit x5, x16" },
        { UINT32_C(0xdac003e4), "rbit x4, xzr" },
        { UINT32_C(0xd65f0080), "ret x4" },
        { UINT32_C(0xd65f03e0), "ret xzr" },
        { UINT32_C(0x93c1b03e), "ror x30, x1, #44" },
        { UINT32_C(0x9acb2fea), "ror x10, xzr, x11" },
        { UINT32_C(0xda0101a8), "sbc x8, x13, x1" },
        { UINT32_C(0xda1f0226), "sbc x6, x17, xzr" },
        { UINT32_C(0xfa00029d), "sbcs x29, x20, x0" },
        { UINT32_C(0xfa0c027f), "sbcs xzr, x19, x12" },
        { UINT32_C(0x93713bdb), "sbfiz x27, x30, #15, #15" },
        { UINT32_C(0x935633e2), "sbfiz x2, xzr, #42, #13" },
        { UINT32_C(0x9358de09), "sbfx x9, x16, #24, #32" },
        { UINT32_C(0x9349afe1), "sbfx x1, xzr, #9, #35" },
        { UINT32_C(0x9ad20ca7), "sdiv x7, x5, x18" },
        { UINT32_C(0x9ac90c9f), "sdiv xzr, x4, x9" },
        { UINT32_C(0x9b4e7c2e), "smulh x14, x1, x14" },
        { UINT32_C(0x9b5f7e1e), "smulh x30, x16, xzr" },
        { UINT32_C(0xa90065c1), "stp x1, x25, [x14]" },
        { UINT32_C(0xa90063f9), "stp x25, x24, [sp]" },
        { UINT32_C(0xa90a86c3), "stp x3, x1, [x22, #168]" },
        { UINT32_C(0xa93a32ed), "stp x13, x12, [x23, #-96]" },
        { UINT32_C(0xa899d783), "stp x3, x21, [x28], #408" },
        { UINT32_C(0xa8b0c505), "stp x5, x17, [x8], #-248" },
        { UINT32_C(0xa99c5008), "stp x8, x20, [x0, #448]!" },
        { UINT32_C(0xa9b4f127), "stp x7, x28, [x9, #-184]!" },
        { UINT32_C(0xa9187f61), "stp x1, xzr, [x27, #384]" },
        { UINT32_C(0xa92a5e1f), "stp xzr, x23, [x16, #-352]" },
        { UINT32_C(0xa8947e05), "stp x5, xzr, [x16], #320" },
        { UINT32_C(0xa8a2353f), "stp xzr, x13, [x9], #-480" },
        { UINT32_C(0xa98f7ea3), "stp x3, xzr, [x21, #240]!" },
        { UINT32_C(0xa9bd7d56), "stp x22, xzr, [x10, #-48]!" },
        { UINT32_C(0xa91833e3), "stp x3, x12, [sp, #384]" },
        { UINT32_C(0xa92157fe), "stp x30, x21, [sp, #-496]" },
        { UINT32_C(0xa89e03e0), "stp x0, x0, [sp], #480" },
        { UINT32_C(0xa8aed7fe), "stp x30, x21, [sp], #-280" },
        { UINT32_C(0xa98927fb), "stp x27, x9, [sp, #144]!" },
        { UINT32_C(0xa9b0cfec), "stp x12, x19, [sp, #-248]!" },
        { UINT32_C(0xa90407ff), "stp xzr, x1, [sp, #64]" },
        { UINT32_C(0xa8a6ffe9), "stp x9, xzr, [sp], #-408" },
        { UINT32_C(0xa9a8bbff), "stp xzr, x14, [sp, #-376]!" },
        { UINT32_C(0xf90000ce), "str x14, [x6]" },
        { UINT32_C(0xfd3ffffe), "str d30, [sp, #32760]" },
        { UINT32_C(0xf9059f46), "str x6, [x26, #2872]" },
        { UINT32_C(0xf92d7e1f), "str xzr, [x16, #23288]" },
        { UINT32_C(0xf924afe3), "str x3, [sp, #18776]" },
        { UINT32_C(0xf93e2bff), "str xzr, [sp, #31824]" },
        { UINT32_C(0xf832793d), "str x29, [x9, x18, lsl #3]" },
        { UINT32_C(0xf82b79ff), "str xzr, [x15, x11, lsl #3]" },
        { UINT32_C(0xf8377bfd), "str x29, [sp, x23, lsl #3]" },
        { UINT32_C(0xf8297bff), "str xzr, [sp, x9, lsl #3]" },
        { UINT32_C(0xf80003c4), "stur x4, [x30]" },
        { UINT32_C(0xf806c2c4), "stur x4, [x22, #108]" },
        { UINT32_C(0xf8182192), "stur x18, [x12, #-126]" },
        { UINT32_C(0xf801111f), "stur xzr, [x8, #17]" },
        { UINT32_C(0xf819623f), "stur xzr, [x17, #-106]" },
        { UINT32_C(0xf80853ed), "stur x13, [sp, #133]" },
        { UINT32_C(0xf81093fa), "stur x26, [sp, #-247]" },
        { UINT32_C(0xf808f3ff), "stur xzr, [sp, #143]" },
        { UINT32_C(0xd12e6f3b), "sub x27, x25, #2971" },
        { UINT32_C(0xcb1e011f), "sub xzr, x8, x30" },
        { UINT32_C(0xd10a049f), "sub sp, x4, #641" },
        { UINT32_C(0xd1592cbd), "sub x29, x5, #1611, lsl #12" },
        { UINT32_C(0xcb8d02df), "sub xzr, x22, x13, asr #0" },
        { UINT32_C(0xd15d47f1), "sub x17, sp, #1873, lsl #12" },
        { UINT32_C(0xeb0200be), "subs x30, x5, x2" },
        { UINT32_C(0xeb1f01f7), "subs x23, x15, xzr" },
        { UINT32_C(0xf110d3e2), "subs x2, sp, #1076" },
        { UINT32_C(0xf140f504), "subs x4, x8, #61, lsl #12" },
        { UINT32_C(0xeb1f104f), "subs x15, x2, xzr, lsl #4" },
        { UINT32_C(0xf17ab3e6), "subs x6, sp, #3756, lsl #12" },
        { UINT32_C(0x93401db1), "sxtb x17, w13" },
        { UINT32_C(0x93403e27), "sxth x7, w17" },
        { UINT32_C(0x93407d67), "sxtw x7, w11" },
        { UINT32_C(0xb77bd8c6), "tbnz x6, #47, #31512" },
        { UINT32_C(0xb77c6cb9), "tbnz x25, #47, #-29292" },
        { UINT32_C(0xb79ad09f), "tbnz xzr, #51, #23056" },
        { UINT32_C(0xb7af0aff), "tbnz xzr, #53, #-7844" },
        { UINT32_C(0x36421bb2), "tbz w18, #8, #17268" },
        { UINT32_C(0x36e44be6), "tbz w6, #28, #-30340" },
        { UINT32_C(0xb6a06f1f), "tbz xzr, #52, #3552" },
        { UINT32_C(0x3624215f), "tbz wzr, #4, #-31704" },
        { UINT32_C(0xf250f8bf), "tst x5, #0xffff7fffffffffff" },
        { UINT32_C(0xea1a03ff), "tst xzr, x26" },
        { UINT32_C(0xea16241f), "tst x0, x22, lsl #9" },
        { UINT32_C(0xea09fbff), "tst xzr, x9, lsl #62" },
        { UINT32_C(0xd3676e2b), "ubfiz x11, x17, #25, #28" },
        { UINT32_C(0xd35c63f9), "ubfiz x25, xzr, #36, #25" },
        { UINT32_C(0xd3649fc1), "ubfx x1, x30, #36, #4" },
        { UINT32_C(0xd34a4ffe), "ubfx x30, xzr, #10, #10" },
        { UINT32_C(0x9ac20972), "udiv x18, x11, x2" },
        { UINT32_C(0x9ac80bfa), "udiv x26, xzr, x8" },
        { UINT32_C(0x9bdc7e97), "umulh x23, x20, x28" },
        { UINT32_C(0x9bdf7c42), "umulh x2, x2, xzr" },
        { UINT32_C(0x1e622820), "fadd d0, d1, d2" },
        { UINT32_C(0x1e653883), "fsub d3, d4, d5" },
        { UINT32_C(0x1e6808e6), "fmul d6, d7, d8" },
        { UINT32_C(0x1e6b1949), "fdiv d9, d10, d11" },
        { UINT32_C(0x1e6e49ac), "fmax d12, d13, d14" },
        { UINT32_C(0x1e715a0f), "fmin d15, d16, d17" },
        { UINT32_C(0x1f545672), "fmadd d18, d19, d20, d21" },
        { UINT32_C(0x1e6142f6), "fneg d22, d23" },
        { UINT32_C(0x1e60c338), "fabs d24, d25" },
        { UINT32_C(0x1e61c37a), "fsqrt d26, d27" },
        { UINT32_C(0x1e6043bc), "fmov d28, d29" },
        { UINT32_C(0x1e7f23c0), "fcmp d30, d31" },
        { UINT32_C(0x1e624c20), "fcsel d0, d1, d2, mi" },
        { UINT32_C(0x9e620083), "scvtf d3, x4" },
        { UINT32_C(0x9e7800c5), "fcvtzs x5, d6" },
        { UINT32_C(0x1e6e1007), "fmov d7, #1.00000000" },
        { UINT32_C(0x1e781008), "fmov d8, #-0.12500000" },
        { UINT32_C(0x2f00e409), "movi d9, #0000000000000000" },
        { UINT32_C(0xfd40056a), "ldr d10, [x11, #8]" },
        { UINT32_C(0xfc5f81ac), "ldur d12, [x13, #-8]" },
        { UINT32_C(0xfc7079ee), "ldr d14, [x15, x16, lsl #3]" },
        { UINT32_C(0xfd000a51), "str d17, [x18, #16]" },
        { UINT32_C(0xfc1f0293), "stur d19, [x20, #-16]" },
        { UINT32_C(0xfc377ad5), "str d21, [x22, x23, lsl #3]" },
        { UINT32_C(0x6d416758), "ldp d24, d25, [x26, #16]" },
        { UINT32_C(0x6d3f73bb), "stp d27, d28, [x29, #-16]" },
        { UINT32_C(0xfc4087dd), "ldr d29, [x30], #8" },
        { UINT32_C(0xfc1f841e), "str d30, [x0], #-8" },
        { UINT32_C(0x6cc10861), "ldp d1, d2, [x3], #16" },
        { UINT32_C(0x6cbf14c4), "stp d4, d5, [x6], #-16" },
        { UINT32_C(0x6d0127e8), "stp d8, d9, [sp, #16]" },
        { UINT32_C(0x6d422fea), "ldp d10, d11, [sp, #32]" },
        { UINT32_C(0x9e670020), "fmov d0, x1" },
        { UINT32_C(0x9e660062), "fmov x2, d3" },
        { UINT32_C(0x1e7f1000), "fmov d0, #-1.50000000" },
        { UINT32_C(0x1e222820), "fadd s0, s1, s2" },
        { UINT32_C(0x1e253883), "fsub s3, s4, s5" },
        { UINT32_C(0x1e2808e6), "fmul s6, s7, s8" },
        { UINT32_C(0x1e2b1949), "fdiv s9, s10, s11" },
        { UINT32_C(0x1e2e49ac), "fmax s12, s13, s14" },
        { UINT32_C(0x1e315a0f), "fmin s15, s16, s17" },
        { UINT32_C(0x1f145672), "fmadd s18, s19, s20, s21" },
        { UINT32_C(0x1f14d672), "fmsub s18, s19, s20, s21" },
        { UINT32_C(0x1f345672), "fnmadd s18, s19, s20, s21" },
        { UINT32_C(0x1f21fbe0), "fnmsub s0, s31, s1, s30" },
        { UINT32_C(0x1e2142f6), "fneg s22, s23" },
        { UINT32_C(0x1e20c338), "fabs s24, s25" },
        { UINT32_C(0x1e21c37a), "fsqrt s26, s27" },
        { UINT32_C(0x1e2043bc), "fmov s28, s29" },
        { UINT32_C(0x1e3f23c0), "fcmp s30, s31" },
        { UINT32_C(0x1e224c20), "fcsel s0, s1, s2, mi" },
        { UINT32_C(0x9e220083), "scvtf s3, x4" },
        { UINT32_C(0x9e3800c5), "fcvtzs x5, s6" },
        { UINT32_C(0x1e2e1007), "fmov s7, #1.00000000" },
        { UINT32_C(0x1e381008), "fmov s8, #-0.12500000" },
        { UINT32_C(0xbd40056a), "ldr s10, [x11, #4]" },
        { UINT32_C(0xbc5fc1ac), "ldur s12, [x13, #-4]" },
        { UINT32_C(0xbc7079ee), "ldr s14, [x15, x16, lsl #2]" },
        { UINT32_C(0xbd3ffe51), "str s17, [x18, #16380]" },
        { UINT32_C(0xbc100293), "stur s19, [x20, #-256]" },
        { UINT32_C(0xbc377ad5), "str s21, [x22, x23, lsl #2]" },
        { UINT32_C(0x2d606758), "ldp s24, s25, [x26, #-256]" },
        { UINT32_C(0x2d1ff3bb), "stp s27, s28, [x29, #252]" },
        { UINT32_C(0xbc4047dd), "ldr s29, [x30], #4" },
        { UINT32_C(0xbc1fc41e), "str s30, [x0], #-4" },
        { UINT32_C(0x2cc10861), "ldp s1, s2, [x3], #8" },
        { UINT32_C(0x2cbf14c4), "stp s4, s5, [x6], #-8" },
        { UINT32_C(0x1e270020), "fmov s0, w1" },
        { UINT32_C(0xbc4af1fa), "ldur s26, [x15, #175]" },
        { UINT32_C(0xbd1f1f36), "str s22, [x25, #7964]" },
        { UINT32_C(0x1e260083), "fmov w3, s4" },
        { UINT32_C(0xbd400443), "ldr s3, [x2, #4]" },
        { UINT32_C(0xbd000be5), "str s5, [sp, #8]" },
        { UINT32_C(0x1e260062), "fmov w2, s3" },
        { UINT32_C(0xb90008a4), "str w4, [x5, #8]" },
        { UINT32_C(0xb86878e6), "ldr w6, [x7, x8, lsl #2]" },
        { UINT32_C(0x293f2969), "stp w9, w10, [x11, #-8]" },
        { UINT32_C(0xb81fc1ac), "stur w12, [x13, #-4]" },
        { UINT32_C(0xb80045ee), "str w14, [x15], #4" },
        { UINT32_C(0x1e601000), "fmov d0, #2.00000000" },
        /* 32-bit forms, bytes and halves */
        { UINT32_C(0x1a1d0005), "adc w5, w0, w29" },
        { UINT32_C(0x3a1e0105), "adcs w5, w8, w30" },
        { UINT32_C(0x0b81192e), "add w14, w9, w1, asr #6" },
        { UINT32_C(0x11763138), "add w24, w9, #3468, lsl #12" },
        { UINT32_C(0x0b9601fc), "add w28, w15, w22, asr #0" },
        { UINT32_C(0x0b880bdf), "add wzr, w30, w8, asr #2" },
        { UINT32_C(0x31208d6d), "adds w13, w11, #2083" },
        { UINT32_C(0x1adc28af), "asr w15, w5, w28" },
        { UINT32_C(0x0a7e7292), "bic w18, w20, w30, lsr #28" },
        { UINT32_C(0x6a686281), "bics w1, w20, w8, lsr #24" },
        { UINT32_C(0x5ac01015), "clz w21, w0" },
        { UINT32_C(0x6b19007f), "cmp w3, w25" },
        { UINT32_C(0x4af617d8), "eon w24, w30, w22, ror #5" },
        { UINT32_C(0x4ac44fd6), "eor w22, w30, w4, ror #19" },
        { UINT32_C(0x13917d0b), "extr w11, w8, w17, #31" },
        { UINT32_C(0x138a65d0), "extr w16, w14, w10, #25" },
        { UINT32_C(0x13835f75), "extr w21, w27, w3, #23" },
        { UINT32_C(0x13971684), "extr w4, w20, w23, #5" },
        { UINT32_C(0x3945336b), "ldrb w11, [x27, #332]" },
        { UINT32_C(0x386569b2), "ldrb w18, [x13, x5]" },
        { UINT32_C(0x39491e23), "ldrb w3, [x17, #583]" },
        { UINT32_C(0x38666989), "ldrb w9, [x12, x6]" },
        { UINT32_C(0x786c7aaa), "ldrh w10, [x21, x12, lsl #1]" },
        { UINT32_C(0x79407a2f), "ldrh w15, [x17, #60]" },
        { UINT32_C(0x794d8474), "ldrh w20, [x3, #1730]" },
        { UINT32_C(0x3841d2df), "ldurb wzr, [x22, #29]" },
        { UINT32_C(0x1acb2011), "lsl w17, w0, w11" },
        { UINT32_C(0x1ad32546), "lsr w6, w10, w19" },
        { UINT32_C(0x1b113ef3), "madd w19, w23, w17, w15" },
        { UINT32_C(0x1b11fc4e), "mneg w14, w2, w17" },
        { UINT32_C(0x1b09e105), "msub w5, w8, w9, w24" },
        { UINT32_C(0x1b117c0f), "mul w15, w0, w17" },
        { UINT32_C(0x2af067fe), "mvn w30, w16, ror #25" },
        { UINT32_C(0x4b9077f7), "neg w23, w16, asr #29" },
        { UINT32_C(0x6b4b4bf7), "negs w23, w11, lsr #18" },
        { UINT32_C(0x5a1f03fc), "ngc w28, wzr" },
        { UINT32_C(0x7a1e03fd), "ngcs w29, w30" },
        { UINT32_C(0x2af52dd2), "orn w18, w14, w21, ror #11" },
        { UINT32_C(0x2a650372), "orn w18, w27, w5, lsr #0" },
        { UINT32_C(0x2ab00a54), "orn w20, w18, w16, asr #2" },
        { UINT32_C(0x2a511608), "orr w8, w16, w17, lsr #5" },
        { UINT32_C(0x5ac0029a), "rbit w26, w20" },
        { UINT32_C(0xdac01883), "ctz x3, x4" },
        { UINT32_C(0x5ac018c5), "ctz w5, w6" },
        { UINT32_C(0xdac01d07), "cnt x7, x8" },
        { UINT32_C(0x5ac01d49), "cnt w9, w10" },
        { UINT32_C(0x1e644041), "frintn d1, d2" },
        { UINT32_C(0x1e64c083), "frintp d3, d4" },
        { UINT32_C(0x1e6540c5), "frintm d5, d6" },
        { UINT32_C(0x1e65c041), "frintz d1, d2" },
        { UINT32_C(0x1e244041), "frintn s1, s2" },
        { UINT32_C(0x1e24c083), "frintp s3, s4" },
        { UINT32_C(0x1e2540c5), "frintm s5, s6" },
        { UINT32_C(0x0e205907), "cnt v7.8b, v8.8b" },
        { UINT32_C(0x0e31b949), "addv b9, v10.8b" },
        { UINT32_C(0x1ad32db6), "ror w22, w13, w19" },
        { UINT32_C(0x5a15025b), "sbc w27, w18, w21" },
        { UINT32_C(0x7a0002ce), "sbcs w14, w22, w0" },
        { UINT32_C(0x131d6b79), "sbfiz w25, w27, #3, #27" },
        { UINT32_C(0x13050d64), "sbfiz w4, w11, #27, #4" },
        { UINT32_C(0x130c71c2), "sbfx w2, w14, #12, #17" },
        { UINT32_C(0x131a7139), "sbfx w25, w9, #26, #3" },
        { UINT32_C(0x130c6929), "sbfx w9, w9, #12, #15" },
        { UINT32_C(0x1ad20c09), "sdiv w9, w0, w18" },
        { UINT32_C(0x39321cc0), "strb w0, [x6, #3207]" },
        { UINT32_C(0x392b2b8f), "strb w15, [x28, #2762]" },
        { UINT32_C(0x39016950), "strb w16, [x10, #90]" },
        { UINT32_C(0x383f69da), "strb w26, [x14, xzr]" },
        { UINT32_C(0x790094ea), "strh w10, [x7, #74]" },
        { UINT32_C(0x78011490), "strh w16, [x4], #17" },
        { UINT32_C(0x7802a6b2), "strh w18, [x21], #42" },
        { UINT32_C(0x783879da), "strh w26, [x14, x24, lsl #1]" },
        { UINT32_C(0x7815a71c), "strh w28, [x24], #-166" },
        { UINT32_C(0x792d0ea6), "strh w6, [x21, #5766]" },
        { UINT32_C(0x7822683f), "strh wzr, [x1, x2]" },
        { UINT32_C(0x78237b1f), "strh wzr, [x24, x3, lsl #1]" },
        { UINT32_C(0x381642ef), "sturb w15, [x23, #-156]" },
        { UINT32_C(0x38139237), "sturb w23, [x17, #-199]" },
        { UINT32_C(0x4b804666), "sub w6, w19, w0, asr #17" },
        { UINT32_C(0x7134d7c1), "subs w1, w30, #3381" },
        { UINT32_C(0x714f256d), "subs w13, w11, #969, lsl #12" },
        { UINT32_C(0x712b4876), "subs w22, w3, #2770" },
        { UINT32_C(0x710e243b), "subs w27, w1, #905" },
        { UINT32_C(0x530303c9), "ubfiz w9, w30, #29, #1" },
        { UINT32_C(0x5307296a), "ubfx w10, w11, #7, #4" },
        { UINT32_C(0x53187993), "ubfx w19, w12, #24, #7" },
        { UINT32_C(0x530558a6), "ubfx w6, w5, #5, #18" },
        { UINT32_C(0x53052f27), "ubfx w7, w25, #5, #7" },
        { UINT32_C(0x1adc0aa3), "udiv w3, w21, w28" },
        { UINT32_C(0x4e62d420), "fadd v0.2d, v1.2d, v2.2d" },
        { UINT32_C(0x4e22d420), "fadd v0.4s, v1.4s, v2.4s" },
        { UINT32_C(0x4ee5d483), "fsub v3.2d, v4.2d, v5.2d" },
        { UINT32_C(0x6e68dce6), "fmul v6.2d, v7.2d, v8.2d" },
        { UINT32_C(0x6e6bfd49), "fdiv v9.2d, v10.2d, v11.2d" },
        { UINT32_C(0x4e6ef5ac), "fmax v12.2d, v13.2d, v14.2d" },
        { UINT32_C(0x4ef1f60f), "fmin v15.2d, v16.2d, v17.2d" },
        { UINT32_C(0x4e74ce72), "fmla v18.2d, v19.2d, v20.2d" },
        { UINT32_C(0x4ef7ced5), "fmls v21.2d, v22.2d, v23.2d" },
        { UINT32_C(0x4eb7ced5), "fmls v21.4s, v22.4s, v23.4s" },
        { UINT32_C(0x4ee0fb38), "fabs v24.2d, v25.2d" },
        { UINT32_C(0x6ee0fb7a), "fneg v26.2d, v27.2d" },
        { UINT32_C(0x6ee1fbbc), "fsqrt v28.2d, v29.2d" },
        { UINT32_C(0x6ea1fbbc), "fsqrt v28.4s, v29.4s" },
        { UINT32_C(0x4e618bfe), "frintn v30.2d, v31.2d" },
        { UINT32_C(0x4ee18841), "frintp v1.2d, v2.2d" },
        { UINT32_C(0x4e619883), "frintm v3.2d, v4.2d" },
        { UINT32_C(0x4ea18841), "frintp v1.4s, v2.4s" },
        { UINT32_C(0x6f03f605), "fmov v5.2d, #1.00000000" },
        { UINT32_C(0x6f06f406), "fmov v6.2d, #-0.12500000" },
        { UINT32_C(0x4f06f406), "fmov v6.4s, #-0.12500000" },
        { UINT32_C(0x4e080507), "dup v7.2d, v8.d[0]" },
        { UINT32_C(0x4e040549), "dup v9.4s, v10.s[0]" },
        { UINT32_C(0x5e18058b), "mov d11, v12.d[1]" },
        { UINT32_C(0x5e1c05cd), "mov s13, v14.s[3]" },
        { UINT32_C(0x6e18060f), "mov v15.d[1], v16.d[0]" },
        { UINT32_C(0x6e140651), "mov v17.s[2], v18.s[0]" },
        { UINT32_C(0x4eb41e93), "mov v19.16b, v20.16b" },
        { UINT32_C(0x4e62e420), "fcmeq v0.2d, v1.2d, v2.2d" },
        { UINT32_C(0x4e22e420), "fcmeq v0.4s, v1.4s, v2.4s" },
        { UINT32_C(0x6e65e483), "fcmge v3.2d, v4.2d, v5.2d" },
        { UINT32_C(0x6ee8e4e6), "fcmgt v6.2d, v7.2d, v8.2d" },
        { UINT32_C(0x6ea8e4e6), "fcmgt v6.4s, v7.4s, v8.4s" },
        { UINT32_C(0x4e2b1d49), "and v9.16b, v10.16b, v11.16b" },
        { UINT32_C(0x4eed8503), "add v3.2d, v8.2d, v13.2d" },
        { UINT32_C(0x6ef485ea), "sub v10.2d, v15.2d, v20.2d" },
        { UINT32_C(0x6ef78e4d), "cmeq v13.2d, v18.2d, v23.2d" },
        { UINT32_C(0x6efe3734), "cmhi v20.2d, v25.2d, v30.2d" },
        { UINT32_C(0x6ee53c1b), "cmhs v27.2d, v0.2d, v5.2d" },
        { UINT32_C(0x6eec44e2), "ushl v2.2d, v7.2d, v12.2d" },
        { UINT32_C(0x6ee0b9c9), "neg v9.2d, v14.2d" },
        { UINT32_C(0x4f405797), "shl v23.2d, v28.2d, #0" },
        { UINT32_C(0x4f7f547e), "shl v30.2d, v3.2d, #63" },
        { UINT32_C(0x6f7f0545), "ushr v5.2d, v10.2d, #1" },
        { UINT32_C(0x6f40062c), "ushr v12.2d, v17.2d, #64" },
        { UINT32_C(0x6f794713), "sri v19.2d, v24.2d, #7" },
        { UINT32_C(0x6f4047fa), "sri v26.2d, v31.2d, #64" },
        { UINT32_C(0x4eae1dac), "orr v12.16b, v13.16b, v14.16b" },
        { UINT32_C(0x6e311e0f), "eor v15.16b, v16.16b, v17.16b" },
        { UINT32_C(0x6e741e72), "bsl v18.16b, v19.16b, v20.16b" },
        { UINT32_C(0x6e205ad5), "mvn v21.16b, v22.16b" },
        { UINT32_C(0x4e080f17), "dup v23.2d, x24" },
        { UINT32_C(0x4e040f59), "dup v25.4s, w26" },
        { UINT32_C(0x4e183f9b), "mov x27, v28.d[1]" },
        { UINT32_C(0x0e1c3fdd), "mov w29, v30.s[3]" },
        { UINT32_C(0x4e181c3f), "mov v31.d[1], x1" },
        { UINT32_C(0x4e141c62), "mov v2.s[2], w3" },
        { UINT32_C(0x6e25e483), "fcmge v3.4s, v4.4s, v5.4s" },
        { UINT32_C(0x4e631c41), "bic v1.16b, v2.16b, v3.16b" },
        { UINT32_C(0x4ee31c41), "orn v1.16b, v2.16b, v3.16b" },
        { UINT32_C(0x6ea31c41), "bit v1.16b, v2.16b, v3.16b" },
        { UINT32_C(0x6ee31c41), "bif v1.16b, v2.16b, v3.16b" },
        { UINT32_C(0x3dc0056a), "ldr q10, [x11, #16]" },
        { UINT32_C(0x3dbffe51), "str q17, [x18, #65520]" },
        { UINT32_C(0x3cdf81ac), "ldur q12, [x13, #-8]" },
        { UINT32_C(0x3c8ff3f3), "stur q19, [sp, #255]" },
        { UINT32_C(0x3cf079ee), "ldr q14, [x15, x16, lsl #4]" },
        { UINT32_C(0x3cb069ee), "str q14, [x15, x16]" },
        { UINT32_C(0x3cc107dd), "ldr q29, [x30], #16" },
        { UINT32_C(0x3c9f041e), "str q30, [x0], #-16" },
        { UINT32_C(0xad416758), "ldp q24, q25, [x26, #32]" },
        { UINT32_C(0xad2073fb), "stp q27, q28, [sp, #-1024]" },
        { UINT32_C(0xacc10861), "ldp q1, q2, [x3], #32" },
        { UINT32_C(0xacbf14c4), "stp q4, q5, [x6], #-32" },
        { UINT32_C(0xaddacfac), "ldp q12, q19, [x29, #848]!" },
        { UINT32_C(0xad907ee5), "stp q5, q31, [x23, #512]!" },
};

/* A random bitmask immediate. */
static uint64_t
_disasm_bitmask(flint_rand_t state)
{
    unsigned size = 2u << n_randint(state, 6), ones = 1 + n_randint(state, size - 1);
    unsigned r = n_randint(state, size), k;
    uint64_t m = (size == 64) ? ~UWORD(0) : (UWORD(1) << size) - 1;
    uint64_t run = (UWORD(1) << ones) - 1, e, x = 0;

    e = r ? (((run >> r) | (run << (size - r))) & m) : run;
    for (k = 0; k < 64; k += size)
        x |= e << k;
    return x;
}

TEST_FUNCTION_START(slp_disasm, state)
{
    char s[96];
    slong i, iter;

    /* the text of LLVM */
    for (i = 0; i < (slong) (sizeof(_disasm_golden) / sizeof(_disasm_golden[0])); i++)
    {
        if (_slp_arm64_disasm(s, sizeof(s), _disasm_golden[i].w) != 1
                || strcmp(s, _disasm_golden[i].s) != 0)
            TEST_FUNCTION_FAIL("%08x: \"%s\", expected \"%s\"\n",
                    (unsigned) _disasm_golden[i].w, s, _disasm_golden[i].s);
    }

    /* everything the encoder makes is known */
    for (iter = 0; iter < 2000 * flint_test_multiplier(); iter++)
    {
        static const uint32_t rrrs[] = { A64_ADD, A64_ADDS, A64_SUB, A64_SUBS, A64_AND, A64_ORR,
            A64_EOR, A64_ANDS, A64_BIC, A64_ORN, A64_EON };
        static const uint32_t rrr[] = { A64_ADC, A64_ADCS, A64_SBC, A64_SBCS, A64_UDIV, A64_SDIV,
            A64_LSLV, A64_LSRV, A64_ASRV, A64_RORV, A64_UMULH, A64_SMULH };
        static const uint32_t addi[] = { A64_ADDI, A64_ADDSI, A64_SUBI, A64_SUBSI };
        static const uint32_t logi[] = { A64_ANDI, A64_ORRI, A64_EORI, A64_ANDSI };
        static const uint32_t csel[] = { A64_CSEL, A64_CSINC, A64_CSINV, A64_CSNEG };
        static const uint32_t pair[] = { A64_LDP, A64_STP, A64_LDP_POST, A64_STP_PRE };
        unsigned d = n_randint(state, 32), a = n_randint(state, 32), b = n_randint(state, 32);
        unsigned c = n_randint(state, 32), k = n_randint(state, 64);
        int64_t off = (int64_t) n_randint(state, 1 << 20) - (1 << 19);
        uint32_t w[80];
        slong j, nw = 0;

        w[nw++] = a64_rrrs(rrrs[n_randint(state, 11)], d, a, b, (a64_shift_t) n_randint(state, 3), k);
        w[nw++] = a64_rrr(rrr[n_randint(state, 12)], d, a, b);
        w[nw++] = a64_rrrr(n_randint(state, 2) ? A64_MADD : A64_MSUB, d, a, b, c);
        w[nw++] = a64_rr(n_randint(state, 2) ? A64_CLZ : A64_RBIT, d, a);
        w[nw++] = a64_addsub_imm(addi[n_randint(state, 4)], d, a, n_randint(state, 4096), n_randint(state, 2));
        w[nw++] = a64_logical_imm(logi[n_randint(state, 4)], d, a, _disasm_bitmask(state));
        w[nw++] = a64_mov_imm(n_randint(state, 2) ? A64_MOVZ : n_randint(state, 2) ? A64_MOVN : A64_MOVK,
                d, n_randint(state, 65536), n_randint(state, 4));
        w[nw++] = a64_bfm(n_randint(state, 2) ? A64_SBFM : A64_UBFM, d, a, k, n_randint(state, 64));
        w[nw++] = a64_extr(d, a, b, k);
        w[nw++] = a64_csel(csel[n_randint(state, 4)], d, a, b, (a64_cond_t) n_randint(state, 15));
        w[nw++] = a64_ldst(n_randint(state, 2) ? A64_LDR : A64_STR, d, a, 8 * n_randint(state, 4096));
        w[nw++] = a64_ldr_w(d, a, 4 * n_randint(state, 4096));
        w[nw++] = a64_ldst(n_randint(state, 2) ? A64_LDRD : A64_STRD, d, a, 8 * n_randint(state, 4096));
        w[nw++] = a64_rr(n_randint(state, 2) ? A64_FMOV_DX : A64_FMOV_XD, d, a);
        w[nw++] = a64_ldst_unscaled(n_randint(state, 2) ? A64_LDUR : A64_STUR, d, a, (int) n_randint(state, 512) - 256);
        w[nw++] = a64_ldst_reg(n_randint(state, 2) ? A64_LDRR : A64_STRR, d, a, b, n_randint(state, 2));
        w[nw++] = a64_ldst_pair(pair[n_randint(state, 4)], d, b, a, 8 * ((int) n_randint(state, 128) - 64));
        w[nw++] = a64_b(n_randint(state, 2) ? A64_B : A64_BL, 4 * off);
        w[nw++] = a64_bcond((a64_cond_t) n_randint(state, 15), 4 * (off >> 2));
        w[nw++] = a64_cb(n_randint(state, 2) ? A64_CBZ : A64_CBNZ, d, 4 * (off >> 2));
        w[nw++] = a64_tb(n_randint(state, 2) ? A64_TBZ : A64_TBNZ, d, k, 4 * (off >> 7));
        w[nw++] = a64_br(n_randint(state, 2) ? A64_BR : n_randint(state, 2) ? A64_BLR : A64_RET, a);
        w[nw++] = A64_NOP;
        {
            static const uint32_t f2[] = { A64_FADD, A64_FSUB, A64_FMUL, A64_FDIV, A64_FMAX, A64_FMIN };
            static const uint32_t f1[] = { A64_FMOV, A64_FABS, A64_FNEG, A64_FSQRT, A64_SCVTF, A64_FCVTZS,
                A64_FRINTN, A64_FRINTP, A64_FRINTM, A64_CNT_8B, A64_ADDV_8B, A64_CTZ, A64_CNT,
                A64_UCVTF, A64_FCVTZU, A64_VUCVTF, A64_VFCVTZU };
            static const uint32_t fm[] = { A64_LDURD, A64_STURD, A64_LDRD_POST, A64_STRD_POST };
            static const uint32_t fp[] = { A64_LDPD, A64_STPD, A64_LDPD_POST, A64_STPD_POST };

            w[nw++] = a64_rrr(f2[n_randint(state, 6)], d, a, b);
            w[nw++] = a64_rr(f1[n_randint(state, 17)], d, a);
            w[nw++] = a64_rrrr(A64_FMADD, d, a, b, k % 32);
            w[nw++] = a64_rrr(A64_FCMP, 0, a, b);
            {
                static const uint32_t v2[] = { A64_VFADD, A64_VFSUB, A64_VFMUL, A64_VFDIV, A64_VFMAX, A64_VFMIN,
                    A64_VFMLA, A64_VFMLS, A64_VFCMEQ, A64_VFCMGE, A64_VFCMGT };
                static const uint32_t vb[] = { A64_VAND, A64_VORR, A64_VEOR, A64_VBSL };
                static const uint32_t v1[] = { A64_VFABS, A64_VFNEG, A64_VFSQRT, A64_VFRINTN, A64_VFRINTP,
                    A64_VFRINTM };
                static const uint32_t q1[] = { A64_LDURQ, A64_STURQ, A64_LDRQ_POST, A64_STRQ_POST };
                static const uint32_t q2[] = { A64_LDPQ, A64_STPQ, A64_LDPQ_POST, A64_STPQ_POST };
                uint32_t dbl = n_randint(state, 2) ? ~UINT32_C(0) : ~A64_SINGLE;
                int sz = n_randint(state, 2) ? 4 : 8;

                w[nw++] = a64_rrr(v2[n_randint(state, 11)], d, a, b) & dbl;
                w[nw++] = a64_rrr(vb[n_randint(state, 4)], d, a, b);
                w[nw++] = a64_rr(A64_VNOT, d, a);
                {
                    static const uint32_t i2[] = { A64_VADD, A64_VSUB, A64_VMUL, A64_VMLA, A64_VUMAX, A64_VUMIN,
                        A64_VCMEQ, A64_VCMHI, A64_VCMHS, A64_VUSHL };

                    w[nw++] = a64_rrr(i2[n_randint(state, 10)], d, a, b);
                    w[nw++] = a64_rr(n_randint(state, 2) ? A64_VNEG : A64_VREV32, d, a);
                    w[nw++] = a64_vshift(A64_VSHL, d, a, k % 32);
                    w[nw++] = a64_vshift(n_randint(state, 2) ? A64_VUSHR : A64_VSRI, d, a, 1 + k % 32);
                }
                w[nw++] = a64_rr(A64_VREV64, d, a);
                w[nw++] = a64_rr(n_randint(state, 2) ? A64_VUXTL_8B : A64_VUXTL_4H, d, a);
                w[nw++] = a64_rr(n_randint(state, 2) ? A64_VXTN_8H : A64_VXTN_4S, d, a);
                w[nw++] = a64_rrr(n_randint(state, 2) ? A64_VUMULL_4H : A64_VUMLAL_4H, d, a, b);
                w[nw++] = a64_vext(d, a, b, k % 16);
                w[nw++] = a64_vdupx(d, a, sz);
                w[nw++] = a64_vgetx(d, a, n_randint(state, 16 / sz), sz);
                w[nw++] = a64_vinsx(d, n_randint(state, 16 / sz), a, sz);
                w[nw++] = a64_rr(v1[n_randint(state, 6)], d, a) & dbl;
                w[nw++] = a64_vfmov_imm(d, (int) n_randint(state, 256), sz == 4);
                w[nw++] = a64_vdup(d, a, n_randint(state, 16 / sz), sz);
                w[nw++] = a64_vget(d, a, n_randint(state, 16 / sz), sz);
                w[nw++] = a64_vins(d, n_randint(state, 16 / sz), a, n_randint(state, 16 / sz), sz);
                w[nw++] = a64_vmov(d, a);
                w[nw++] = a64_ldst_q(n_randint(state, 2) ? A64_LDRQ : A64_STRQ, d, a, 16 * n_randint(state, 4096));
                w[nw++] = a64_ldst_unscaled(q1[n_randint(state, 4)], d, a, (int) n_randint(state, 512) - 256);
                w[nw++] = a64_ldst_reg(n_randint(state, 2) ? A64_LDRQR : A64_STRQR, d, a, b, n_randint(state, 2));
                w[nw++] = a64_ldst_pair_q(q2[n_randint(state, 4)], d, b, a, 16 * ((int) n_randint(state, 128) - 64));
            }
            w[nw++] = a64_csel(A64_FCSEL, d, a, b, (a64_cond_t) n_randint(state, 15));
            w[nw++] = a64_fmov_imm(d, (int) n_randint(state, 256));
            w[nw++] = A64_MOVI0 | d;
            w[nw++] = a64_ldst_unscaled(fm[n_randint(state, 4)], d, a, (int) n_randint(state, 512) - 256);
            w[nw++] = a64_ldst_reg(n_randint(state, 2) ? A64_LDRDR : A64_STRDR, d, a, b, n_randint(state, 2));
            w[nw++] = a64_ldst_pair(fp[n_randint(state, 4)], d, b, a, 8 * ((int) n_randint(state, 128) - 64));
        }

        /* the 32-bit forms, and loads and stores of bytes and halves */
        {
            static const uint32_t rrr32[] = { A64_ADC, A64_ADCS, A64_SBC, A64_SBCS, A64_UDIV,
                A64_LSLV, A64_LSRV, A64_RORV };
            static const uint32_t ldst[] = { A64_LDR, A64_STR };
            int sz = n_randint(state, 2) ? 1 : 2;

            w[nw++] = a64_rrrs(rrrs[n_randint(state, 11)], d, a, b, (a64_shift_t) n_randint(state, 3), k % 32)
                      & ~A64_SF;
            w[nw++] = a64_rrr(rrr32[n_randint(state, 8)], d, a, b) & ~A64_SF;
            w[nw++] = a64_rrrr(n_randint(state, 2) ? A64_MADD : A64_MSUB, d, a, b, c) & ~A64_SF;
            w[nw++] = a64_rr(A64_CLZ, d, a) & ~A64_SF;
            w[nw++] = a64_addsub_imm(addi[n_randint(state, 4)], d, a, n_randint(state, 4096), n_randint(state, 2))
                      & ~A64_SF;
            w[nw++] = n_randint(state, 2) ? a64_lsl_w(d, a, k % 32) : a64_lsr_w(d, a, k % 32);
            w[nw++] = a64_extr_w(d, a, b, k % 32);
            w[nw++] = a64_ldst_size(a64_rr(ldst[n_randint(state, 2)], d, a) | (uint32_t) n_randint(state, 4096) << 10, sz);
            w[nw++] = a64_ldst_size(a64_ldst_unscaled(n_randint(state, 2) ? A64_LDUR : A64_STUR, d, a,
                                    (int) n_randint(state, 512) - 256), sz);
            w[nw++] = a64_ldst_size(a64_ldst_post(n_randint(state, 2) ? A64_LDR_POST : A64_STR_POST, d, a,
                                    (int) n_randint(state, 512) - 256), sz);
            w[nw++] = a64_ldst_size(a64_ldst_reg(n_randint(state, 2) ? A64_LDRR : A64_STRR, d, a, b,
                                    n_randint(state, 2)), sz);
        }

        for (j = 0; j < nw; j++)
            if (_slp_arm64_disasm(s, sizeof(s), w[j]) != 1)
                TEST_FUNCTION_FAIL("%08x (encoder word %wd) not known: %s\n", (unsigned) w[j], j, s);
    }

    /* orr from xzr is mov only where movz and movn cannot make the value */
    {
        static const struct { uint32_t w; const char * s; } orr[] = {
            { UINT32_C(0xb2401fe0), "orr x0, xzr, #0xff" },
            { UINT32_C(0xb27003e0), "orr x0, xzr, #0x10000" },
            { UINT32_C(0xb270bfe0), "orr x0, xzr, #0xffffffffffff0000" },
            { UINT32_C(0xb2103fe0), "mov x0, #-281470681808896" },
            { UINT32_C(0xb200f3e0), "mov x0, #6148914691236517205" },
        };

        for (i = 0; i < (slong) (sizeof(orr) / sizeof(orr[0])); i++)
            if (_slp_arm64_disasm(s, sizeof(s), orr[i].w) != 1 || strcmp(s, orr[i].s) != 0)
                TEST_FUNCTION_FAIL("%08x: \"%s\", expected \"%s\"\n", (unsigned) orr[i].w, s, orr[i].s);
    }

    /* others are shown as words, and short buffers are not overrun */
    {
        /* words llvm-mc decodes as instructions outside the subset (32-bit
           logical immediates and moves, bfm, ccmp, other loads and so on),
           and a few that are not instructions */
        static const uint32_t bad[] = {
            UINT32_C(0x9eaf0020),   /* fmov v0.d[1], x1 */
            UINT32_C(0x9eae0041),   /* fmov x1, v2.d[1] */
            UINT32_C(0x0e62d420),   /* (fadd on one double) */
            UINT32_C(0x0ea21c20),   /* orr v0.8b, v1.8b, v2.8b */
            UINT32_C(0x4e010420),   /* dup v0.16b, v1.b[0] */
            UINT32_C(0x4e020c20),   /* dup v0.8h, w1 */
            UINT32_C(0x4e180c20),   /* (dup v0.2d, x1 with imm5 of lane 1) */
            UINT32_C(0x50c721ec),   /* adr x12, #-465858 */
            UINT32_C(0xb02429bf),   /* adrp xzr, #1213419520 */
            UINT32_C(0x12156cb8),   /* and w24, w5, #0xfffff87f */
            UINT32_C(0x7203e053),   /* ands w19, w2, #0x22222222 */
            UINT32_C(0xb3540de6),   /* bfi x6, x15, #44, #4 */
            UINT32_C(0xb36bfde7),   /* bfxil x7, x15, #43, #21 */
            UINT32_C(0x353b96c7),   /* cbnz w7, #488152 */
            UINT32_C(0x34dea599),   /* cbz w25, #-273232 */
            UINT32_C(0xba468b4c),   /* ccmn x26, #6, #12, hi */
            UINT32_C(0x7a45e02d),   /* ccmp w1, w5, #13, al */
            UINT32_C(0x1a939663),   /* cinc w3, w19, hi */
            UINT32_C(0x5a9b0363),   /* cinv w3, w27, ne */
            UINT32_C(0xab20e17f),   /* cmn x11, x0, sxtx */
            UINT32_C(0x5a9f27ec),   /* cneg w12, wzr, lo */
            UINT32_C(0x1a8f9242),   /* csel w2, w18, w15, ls */
            UINT32_C(0x1a9f17fe),   /* cset w30, eq */
            UINT32_C(0x5a9f83f1),   /* csetm w17, ls */
            UINT32_C(0x1a9ce7ca),   /* csinc w10, w30, w28, al */
            UINT32_C(0x5a914070),   /* csinv w16, w3, w17, mi */
            UINT32_C(0x5a85e757),   /* csneg w23, w26, w5, al */
            UINT32_C(0xd69f03e0),   /* eret */
            UINT32_C(0xd503241f),   /* hint #32 */
            UINT32_C(0x2876ab60),   /* ldnp w0, w10, [x27, #-76] */
            UINT32_C(0x68d29f43),   /* ldpsw x3, x7, [x26], #148 */
            UINT32_C(0x1831ca26),   /* ldr w6, #407876 */
            UINT32_C(0x989d181c),   /* ldrsw x28, #-810240 */
            UINT32_C(0xb8903037),   /* ldursw x23, [x1, #-253] */
            UINT32_C(0xc84d111d),   /* ldxr x29, [x8] */
            UINT32_C(0x52b36d40),   /* mov w0, #-1687552000 */
            UINT32_C(0x729d3f92),   /* movk w18, #59900 */
            UINT32_C(0x32201d5c),   /* orr w28, w10, #0xff */
            UINT32_C(0xd8461c7b),   /* prfm #27, #574348 */
            UINT32_C(0x9b28149c),   /* smaddl x28, w4, w8, x5 */
            UINT32_C(0x9b26df27),   /* smsubl x7, w25, w6, x23 */
            UINT32_C(0x9b42767e),   /* smulh x30, x19, x2 */
            UINT32_C(0x6c01cf29),   /* stnp d9, d19, [x25, #24] */
            UINT32_C(0x7c04b18f),   /* stur h15, [x12, #75] */
            UINT32_C(0x88066649),   /* stxr w6, w9, [x18] */
            UINT32_C(0x722f64ff),   /* tst w7, #0xfffe07ff */
            UINT32_C(0x9ba145db),   /* umaddl x27, w14, w1, x17 */
            UINT32_C(0x9ba2c1c1),   /* umsubl x1, w14, w2, x16 */
            UINT32_C(0x9bd86f75),   /* umulh x21, x27, x24 */
            UINT32_C(0x00000000), UINT32_C(0x8bc00000), UINT32_C(0x9a800800), UINT32_C(0xd67f0000)
        };

        for (i = 0; i < (slong) (sizeof(bad) / sizeof(bad[0])); i++)
        {
            char t[32];

            flint_sprintf(t, ".inst 0x%08x", (unsigned) bad[i]);
            if (_slp_arm64_disasm(s, sizeof(s), bad[i]) != 0 || strcmp(s, t) != 0)
                TEST_FUNCTION_FAIL("%08x: \"%s\"\n", (unsigned) bad[i], s);
        }

        for (iter = 0; iter < 1000; iter++)
        {
            uint32_t w = (uint32_t) n_randlimb(state);
            size_t n = 1 + n_randint(state, 12);

            memset(s, 'x', sizeof(s));
            _slp_arm64_disasm(s, n, w);
            if (strlen(s) >= n || s[n] != 'x')
                TEST_FUNCTION_FAIL("buffer of %wu overrun\n", (ulong) n);
        }
    }

    TEST_FUNCTION_END(state);
}

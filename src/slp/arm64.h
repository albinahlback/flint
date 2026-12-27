/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#ifndef SLP_ARM64_H
#define SLP_ARM64_H

/* Encoding of arm64 instructions, on 64-bit registers (and the 32-bit
 * forms of a few, by A64_SF, and loads and stores of bytes, halves and
 * words, by a64_ldst_size).  Each function
 * returns the instruction word; operands must be in range (asserted).
 * Offsets, which are exact multiples of their unit, are taken modulo the
 * field through unsigned shifts, which is what dividing would give.
 *
 * Registers are numbered 0 to 31, where 31 is xzr, or sp for the base of a
 * load or store and the operands of add and sub with an immediate.  The
 * base words name the instruction with all fields zero. */

#include <stdint.h>
#include "flint.h"

#define A64_SP  31
#define A64_ZR  31
#define A64_LR  30

/* Condition codes, and how they read after cmp a, b (unsigned, signed). */
typedef enum
{
    A64_EQ, A64_NE,
    A64_HS, A64_LO,             /* a >= b, a < b unsigned; carry set, clear */
    A64_MI, A64_PL, A64_VS, A64_VC,
    A64_HI, A64_LS,             /* a > b, a <= b unsigned */
    A64_GE, A64_LT, A64_GT, A64_LE,
    A64_AL
}
a64_cond_t;

/* the negation of a condition other than AL */
#define A64_INVERT(c) ((a64_cond_t) ((c) ^ 1))

/* Shifts of a register operand. */
typedef enum { A64_LSL, A64_LSR, A64_ASR, A64_ROR } a64_shift_t;

/* Base words *****************************************************************/

/* sf: the 64-bit form of a data-processing op, clear for the 32-bit form
   (on w registers, which zeroes the upper half of rd); for bitfield moves
   and extr N must be clear with it, and the fields below 32 */
#define A64_SF      (UINT32_C(1) << 31)
#define A64_N       (UINT32_C(1) << 22)

/* three registers: op rd, rn, rm (with a shift for the first eight) */
#define A64_ADD     UINT32_C(0x8b000000)
#define A64_ADDS    UINT32_C(0xab000000)
#define A64_SUB     UINT32_C(0xcb000000)
#define A64_SUBS    UINT32_C(0xeb000000)
#define A64_AND     UINT32_C(0x8a000000)
#define A64_ORR     UINT32_C(0xaa000000)
#define A64_EOR     UINT32_C(0xca000000)
#define A64_ANDS    UINT32_C(0xea000000)
#define A64_BIC     UINT32_C(0x8a200000)   /* rn & ~rm */
#define A64_ORN     UINT32_C(0xaa200000)
#define A64_EON     UINT32_C(0xca200000)
#define A64_ADC     UINT32_C(0x9a000000)
#define A64_ADCS    UINT32_C(0xba000000)
#define A64_SBC     UINT32_C(0xda000000)
#define A64_SBCS    UINT32_C(0xfa000000)
#define A64_UDIV    UINT32_C(0x9ac00800)
#define A64_SDIV    UINT32_C(0x9ac00c00)
#define A64_LSLV    UINT32_C(0x9ac02000)
#define A64_LSRV    UINT32_C(0x9ac02400)
#define A64_ASRV    UINT32_C(0x9ac02800)
#define A64_RORV    UINT32_C(0x9ac02c00)
#define A64_UMULH   UINT32_C(0x9bc07c00)
#define A64_SMULH   UINT32_C(0x9b407c00)

/* multiply-add: op rd, rn, rm, ra */
#define A64_MADD    UINT32_C(0x9b000000)   /* ra + rn rm */
#define A64_MSUB    UINT32_C(0x9b008000)   /* ra - rn rm */

/* two registers: op rd, rn */
#define A64_CLZ     UINT32_C(0xdac01000)
#define A64_RBIT    UINT32_C(0xdac00000)
#define A64_CTZ     UINT32_C(0xdac01800)   /* (with CSSC) */
#define A64_CNT     UINT32_C(0xdac01c00)   /* (with CSSC) */

/* add and sub with a 12-bit immediate, optionally shifted by 12 */
#define A64_ADDI    UINT32_C(0x91000000)
#define A64_ADDSI   UINT32_C(0xb1000000)
#define A64_SUBI    UINT32_C(0xd1000000)
#define A64_SUBSI   UINT32_C(0xf1000000)

/* logical with a bitmask immediate */
#define A64_ANDI    UINT32_C(0x92000000)
#define A64_ORRI    UINT32_C(0xb2000000)
#define A64_EORI    UINT32_C(0xd2000000)
#define A64_ANDSI   UINT32_C(0xf2000000)

/* moves of a 16-bit immediate at bit 16 hw */
#define A64_MOVN    UINT32_C(0x92800000)
#define A64_MOVZ    UINT32_C(0xd2800000)
#define A64_MOVK    UINT32_C(0xf2800000)

/* bitfield moves and extraction */
#define A64_SBFM    UINT32_C(0x93400000)
#define A64_UBFM    UINT32_C(0xd3400000)
#define A64_EXTR    UINT32_C(0x93c00000)

/* conditional select: op rd, rn, rm, cond */
#define A64_CSEL    UINT32_C(0x9a800000)   /* c ? rn : rm */
#define A64_CSINC   UINT32_C(0x9a800400)   /* c ? rn : rm + 1 */
#define A64_CSINV   UINT32_C(0xda800000)   /* c ? rn : ~rm */
#define A64_CSNEG   UINT32_C(0xda800400)   /* c ? rn : -rm */

/* loads and stores of 64 bits */
#define A64_LDR     UINT32_C(0xf9400000)   /* [rn + 8 imm12] */
#define A64_STR     UINT32_C(0xf9000000)
#define A64_LDUR    UINT32_C(0xf8400000)   /* [rn + imm9] */
#define A64_STUR    UINT32_C(0xf8000000)
#define A64_LDRW    UINT32_C(0xb9400000)   /* 32 bits, zero-extended: [rn + 4 imm12] */
#define A64_LDRR    UINT32_C(0xf8606800)   /* [rn + rm], or [rn + 8 rm] */
#define A64_STRR    UINT32_C(0xf8206800)
#define A64_LDP     UINT32_C(0xa9400000)   /* [rn + 8 imm7] */
#define A64_STP     UINT32_C(0xa9000000)
#define A64_LDP_POST UINT32_C(0xa8c00000)  /* [rn], then rn += 8 imm7 */
#define A64_STP_PRE UINT32_C(0xa9800000)   /* rn += 8 imm7, then [rn] */
#define A64_STP_POST UINT32_C(0xa8800000)  /* [rn], then rn += 8 imm7 */
#define A64_LDR_POST UINT32_C(0xf8400400)  /* [rn], then rn += imm9 */
#define A64_STR_POST UINT32_C(0xf8000400)

/* loads and stores of the 64-bit SIMD&FP register dt (with a64_ldst), and
   moves between it and a GPR (with a64_rr) */
#define A64_LDRD    UINT32_C(0xfd400000)   /* [rn + 8 imm12] */
#define A64_STRD    UINT32_C(0xfd000000)
#define A64_FMOV_DX UINT32_C(0x9e670000)   /* fmov dd, xn */
#define A64_FMOV_XD UINT32_C(0x9e660000)   /* fmov xd, dn */
#define A64_LDURD   UINT32_C(0xfc400000)   /* [rn + imm9] */
#define A64_STURD   UINT32_C(0xfc000000)
#define A64_LDRDR   UINT32_C(0xfc606800)   /* [rn + rm], or [rn + 8 rm] */
#define A64_STRDR   UINT32_C(0xfc206800)
#define A64_LDPD    UINT32_C(0x6d400000)   /* [rn + 8 imm7] */
#define A64_STPD    UINT32_C(0x6d000000)
#define A64_LDPD_POST UINT32_C(0x6cc00000) /* [rn], then rn += 8 imm7 */
#define A64_STPD_POST UINT32_C(0x6c800000)
#define A64_LDRD_POST UINT32_C(0xfc400400) /* [rn], then rn += imm9 */
#define A64_STRD_POST UINT32_C(0xfc000400)

/* single precision: the loads and stores of the 32-bit SIMD&FP register
   st are those of x registers with bit 30 clear (bit 31 for pairs), and
   bit 26 set: [rn + 4 imm12], [rn + 4 rm] and [rn + 4 imm7] for pairs.
   The arithmetic below is on sd with A64_SINGLE clear, and the moves of
   the bits are fmov sd, wn and fmov wd, sn */
#define A64_LDRS    UINT32_C(0xbd400000)   /* [rn + 4 imm12] */
#define A64_STRS    UINT32_C(0xbd000000)
#define A64_FMOV_SW UINT32_C(0x1e270000)   /* fmov sd, wn */
#define A64_FMOV_WS UINT32_C(0x1e260000)   /* fmov wd, sn */
#define A64_SINGLE  (UINT32_C(1) << 22)

/* double-precision arithmetic on SIMD&FP registers: with a64_rrr (dd; dn,
   dm), a64_rrrr (fmadd: dd = da + dn dm), a64_rr (dd; dn, and the
   conversions xd; dn and dd; xn), a64_csel (fcsel) and a64_rrr into 0
   (fcmp dn, dm) */
#define A64_FADD    UINT32_C(0x1e602800)
#define A64_FSUB    UINT32_C(0x1e603800)
#define A64_FMUL    UINT32_C(0x1e600800)
#define A64_FDIV    UINT32_C(0x1e601800)
#define A64_FMAX    UINT32_C(0x1e604800)   /* NaN if either is, -0 < +0 */
#define A64_FMIN    UINT32_C(0x1e605800)
#define A64_FMADD   UINT32_C(0x1f400000)   /* da + dn dm, rounded once */
#define A64_FMSUB   UINT32_C(0x1f408000)   /* da - dn dm, rounded once */
#define A64_FNMADD  UINT32_C(0x1f600000)   /* -da - dn dm, rounded once */
#define A64_FNMSUB  UINT32_C(0x1f608000)   /* -da + dn dm, rounded once */
#define A64_FMOV    UINT32_C(0x1e604000)   /* fmov dd, dn */
#define A64_FABS    UINT32_C(0x1e60c000)
#define A64_FNEG    UINT32_C(0x1e614000)
#define A64_FSQRT   UINT32_C(0x1e61c000)
#define A64_FRINTN  UINT32_C(0x1e644000)   /* to the nearest integer, ties to even */
#define A64_FRINTP  UINT32_C(0x1e64c000)   /* up */
#define A64_FRINTM  UINT32_C(0x1e654000)   /* down */
#define A64_FCMP    UINT32_C(0x1e602000)
#define A64_FCSEL   UINT32_C(0x1e600c00)   /* c ? dn : dm */
#define A64_UCVTF   UINT32_C(0x7e61d800)   /* dd = the integer that the bits of dn are */
#define A64_FCVTZU  UINT32_C(0x7ee1b800)   /* and to it, rounded toward zero */
#define A64_SCVTF   UINT32_C(0x9e620000)   /* dd = xn, rounded to nearest */
#define A64_FCVTZS  UINT32_C(0x9e780000)   /* xd = dn, rounded toward zero */
#define A64_FMOVI   UINT32_C(0x1e601000)   /* fmov dd, #imm8 */
#define A64_MOVI0   UINT32_C(0x2f00e400)   /* movi dd, #0 */

/* the ones of each byte of dn, and the sum of the bytes (with a64_rr) */
#define A64_CNT_8B  UINT32_C(0x0e205800)   /* cnt vd.8b, vn.8b */
#define A64_ADDV_8B UINT32_C(0x0e31b800)   /* addv bd, vn.8b */

/* arithmetic on each of the two doubles of vd.2d, or, with A64_SINGLE
   clear, the four floats of vd.4s (with a64_rrr or a64_rr) */
#define A64_VFADD   UINT32_C(0x4e60d400)
#define A64_VFSUB   UINT32_C(0x4ee0d400)
#define A64_VFMUL   UINT32_C(0x6e60dc00)
#define A64_VFDIV   UINT32_C(0x6e60fc00)
#define A64_VFMAX   UINT32_C(0x4e60f400)
#define A64_VFMIN   UINT32_C(0x4ee0f400)
#define A64_VFMLA   UINT32_C(0x4e60cc00)   /* vd + vn vm, rounded once */
#define A64_VFMLS   UINT32_C(0x4ee0cc00)   /* vd - vn vm, rounded once */
#define A64_VFABS   UINT32_C(0x4ee0f800)
#define A64_VFNEG   UINT32_C(0x6ee0f800)
#define A64_VFSQRT  UINT32_C(0x6ee1f800)
#define A64_VFRINTN UINT32_C(0x4e618800)
#define A64_VFRINTP UINT32_C(0x4ee18800)
#define A64_VFRINTM UINT32_C(0x4e619800)
#define A64_VUCVTF  UINT32_C(0x6e61d800)   /* as A64_UCVTF and A64_FCVTZU */
#define A64_VFCVTZU UINT32_C(0x6ee1b800)
/* all ones where vn = vm, vn >= vm, vn > vm, else 0 */
#define A64_VFCMEQ  UINT32_C(0x4e60e400)
#define A64_VFCMGE  UINT32_C(0x6e60e400)
#define A64_VFCMGT  UINT32_C(0x6ee0e400)

/* on the bits of vd.16b (with a64_rrr or a64_rr; bit 22 is of the op) */
#define A64_VAND    UINT32_C(0x4e201c00)
#define A64_VORR    UINT32_C(0x4ea01c00)
#define A64_VEOR    UINT32_C(0x6e201c00)
#define A64_VBSL    UINT32_C(0x6e601c00)   /* vd ? vn : vm */
#define A64_VNOT    UINT32_C(0x6e205800)

/* on each of the four words of vd.4s (with a64_rrr or a64_rr); with A64_VD, but for
   the products, uzp1, uzp2, umax and umin, on the two lanes of 64 bits of vd.2d */
#define A64_VD      (UINT32_C(1) << 22)
#define A64_VADD    UINT32_C(0x4ea08400)
#define A64_VSUB    UINT32_C(0x6ea08400)
#define A64_VMUL    UINT32_C(0x4ea09c00)
#define A64_VUMULL  UINT32_C(0x2ea0c000)   /* the products, of 64 bits, of the
                                              words 0 and 1 */
#define A64_VUMULL2 UINT32_C(0x6ea0c000)   /* ... and of the words 2 and 3 */
#define A64_VUMULL_4H UINT32_C(0x2e60c000) /* the products, of 32 bits, of the
                                              low 4 halves */
#define A64_VUMLAL_4H UINT32_C(0x2e608000) /* vd + these */
#define A64_VUZP1   UINT32_C(0x4e801800)   /* the words 0 and 2 of vn, then vm */
#define A64_VUZP2   UINT32_C(0x4e805800)   /* ... and 1 and 3 */
#define A64_VMLA    UINT32_C(0x4ea09400)   /* vd + vn vm */
#define A64_VUMAX   UINT32_C(0x6ea06400)
#define A64_VUMIN   UINT32_C(0x6ea06c00)
#define A64_VCMEQ   UINT32_C(0x6ea08c00)   /* all ones where vn = vm, else 0 */
#define A64_VCMHI   UINT32_C(0x6ea03400)   /* ... vn > vm */
#define A64_VCMHS   UINT32_C(0x6ea03c00)   /* ... vn >= vm */
#define A64_VUSHL   UINT32_C(0x6ea04400)   /* vn 2^k, for k the low byte of the
                                              lane of vm, signed */
#define A64_VNEG    UINT32_C(0x6ea0b800)
#define A64_VREV32  UINT32_C(0x6e600800)   /* the halves of each word swapped */
#define A64_VREV64  UINT32_C(0x4ea00800)   /* words 0 and 1, and 2 and 3, swapped */
#define A64_VEXT    UINT32_C(0x6e000000)   /* (with a64_vext) */
#define A64_VUXTL_8B UINT32_C(0x2f08a400)  /* the low 8 bytes, to halves: ushll #0 */
#define A64_VUXTL_4H UINT32_C(0x2f10a400)  /* the low 4 halves, to words */
#define A64_VXTN_8H UINT32_C(0x0e212800)   /* the low bytes of the halves, in the
                                              low 8 bytes (the others 0) */
#define A64_VXTN_4S UINT32_C(0x0e612800)   /* the low halves of the words, ... */
/* (with a64_vshift, or a64_vshift_2d) */
#define A64_VSHL    UINT32_C(0x4f005400)
#define A64_VUSHR   UINT32_C(0x6f000400)
#define A64_VSRI    UINT32_C(0x6f004400)   /* vn >> k, below the top k bits of
                                              vd, which stay */

/* loads and stores of the 128-bit SIMD&FP register qt (with a64_ldst_q,
   a64_ldst_unscaled, a64_ldst_post, a64_ldst_reg and a64_ldst_pair_q) */
#define A64_LDRQ    UINT32_C(0x3dc00000)   /* [rn + 16 imm12] */
#define A64_STRQ    UINT32_C(0x3d800000)
#define A64_LDURQ   UINT32_C(0x3cc00000)   /* [rn + imm9] */
#define A64_STURQ   UINT32_C(0x3c800000)
#define A64_LDRQR   UINT32_C(0x3ce06800)   /* [rn + rm], or [rn + 16 rm] */
#define A64_STRQR   UINT32_C(0x3ca06800)
#define A64_LDRQ_POST UINT32_C(0x3cc00400) /* [rn], then rn += imm9 */
#define A64_STRQ_POST UINT32_C(0x3c800400)
#define A64_LDPQ    UINT32_C(0xad400000)   /* [rn + 16 imm7] */
#define A64_STPQ    UINT32_C(0xad000000)
#define A64_LDPQ_POST UINT32_C(0xacc00000) /* [rn], then rn += 16 imm7 */
#define A64_STPQ_POST UINT32_C(0xac800000)

/* branches */
#define A64_B       UINT32_C(0x14000000)
#define A64_BL      UINT32_C(0x94000000)
#define A64_BCOND   UINT32_C(0x54000000)
#define A64_CBZ     UINT32_C(0xb4000000)
#define A64_CBNZ    UINT32_C(0xb5000000)
#define A64_TBZ     UINT32_C(0x36000000)
#define A64_TBNZ    UINT32_C(0x37000000)
#define A64_BR      UINT32_C(0xd61f0000)
#define A64_BLR     UINT32_C(0xd63f0000)
#define A64_RET     UINT32_C(0xd65f0000)
#define A64_NOP     UINT32_C(0xd503201f)

/* Formats *******************************************************************/

static inline uint32_t
a64_reg(unsigned r)
{
    FLINT_ASSERT(r < 32);
    return r;
}

static inline uint32_t
a64_rrr(uint32_t op, unsigned rd, unsigned rn, unsigned rm)
{
    return op | a64_reg(rm) << 16 | a64_reg(rn) << 5 | a64_reg(rd);
}

/* op rd, rn, rm, shift #amount; for add, sub and the logical ops */
static inline uint32_t
a64_rrrs(uint32_t op, unsigned rd, unsigned rn, unsigned rm, a64_shift_t shift, unsigned amount)
{
    FLINT_ASSERT(amount < 64);
    FLINT_ASSERT(shift != A64_ROR || (op & 0x1f000000) == 0x0a000000);
    return a64_rrr(op, rd, rn, rm) | (uint32_t) shift << 22 | amount << 10;
}

static inline uint32_t
a64_rrrr(uint32_t op, unsigned rd, unsigned rn, unsigned rm, unsigned ra)
{
    return a64_rrr(op, rd, rn, rm) | a64_reg(ra) << 10;
}

static inline uint32_t
a64_rr(uint32_t op, unsigned rd, unsigned rn)
{
    return op | a64_reg(rn) << 5 | a64_reg(rd);
}

/* op rd, rn, #(imm << 12 sh) */
static inline uint32_t
a64_addsub_imm(uint32_t op, unsigned rd, unsigned rn, unsigned imm, int sh)
{
    FLINT_ASSERT(imm < 4096 && (unsigned) sh < 2);
    return a64_rr(op, rd, rn) | (uint32_t) sh << 22 | imm << 10;
}

/* Trailing and leading zeros of x != 0. */
static inline unsigned
a64_ctz(uint64_t x)
{
#if defined(__GNUC__)
    return __builtin_ctzll(x);
#else
    unsigned k = 0;

    for ( ; !(x & 1); x >>= 1)
        k++;
    return k;
#endif
}

static inline unsigned
a64_clz(uint64_t x)
{
#if defined(__GNUC__)
    return __builtin_clzll(x);
#else
    unsigned k = 0;

    for ( ; !(x >> 63); x <<= 1)
        k++;
    return k;
#endif
}

/* Whether x is one run of ones, 1...10...0 shifted left. */
static inline int
a64_is_run(uint64_t x)
{
    uint64_t y = (x - 1) | x;

    return x != 0 && ((y + 1) & y) == 0;
}

/* The fields N:immr:imms of a bitmask immediate x, or -1 if x is not one.
 * A bitmask immediate is an element of 2, 4, ..., 64 bits, repeated, which
 * is a run of ones rotated right by immr; 0 and all ones are not.  This is
 * LLVM's method: the run starts at the trailing zeros of the element, or,
 * if it wraps around, the bits above the element are set and the run of
 * zeros of the result found instead. */
static inline int32_t
a64_bitmask(uint64_t x)
{
    unsigned size = 64, start, ones;
    uint64_t mask, e;

    if (x == 0 || x == UINT64_MAX)
        return -1;

    /* the smallest period */
    while (size > 2)
    {
        unsigned half = size / 2;

        mask = (UINT64_C(1) << half) - 1;
        if ((x & mask) != ((x >> half) & mask))
            break;
        size = half;
    }

    mask = (size == 64) ? UINT64_MAX : (UINT64_C(1) << size) - 1;
    e = x & mask;

    if (a64_is_run(e))
    {
        start = a64_ctz(e);
        ones = a64_ctz(~(e >> start));
    }
    else
    {
        /* the run wraps: the bits outside it, in e with the bits above the
           element set, must be one run */
        uint64_t y = e | ~mask;
        unsigned lead;

        if (!a64_is_run(~y))
            return -1;

        lead = a64_clz(~y);
        start = 64 - lead;
        ones = lead + a64_ctz(~y) - (64 - size);
    }

    return (int32_t) ((size == 64) << 12 | ((size - start) & (size - 1)) << 6
                      | ((~(2 * size - 1) & 0x3f) | (ones - 1)));
}

/* op rd, rn, #x for a bitmask immediate x */
static inline uint32_t
a64_logical_imm(uint32_t op, unsigned rd, unsigned rn, uint64_t x)
{
    int32_t f = a64_bitmask(x);

    FLINT_ASSERT(f >= 0);
    return a64_rr(op, rd, rn) | (uint32_t) f << 10;
}

/* op rd, #(imm16 << 16 hw) */
static inline uint32_t
a64_mov_imm(uint32_t op, unsigned rd, unsigned imm16, unsigned hw)
{
    FLINT_ASSERT(imm16 < 65536 && hw < 4);
    return op | hw << 21 | imm16 << 5 | a64_reg(rd);
}

static inline uint32_t
a64_bfm(uint32_t op, unsigned rd, unsigned rn, unsigned immr, unsigned imms)
{
    FLINT_ASSERT(immr < 64 && imms < 64);
    return a64_rr(op, rd, rn) | immr << 16 | imms << 10;
}

/* rd = (rn:rm) >> lsb, the low 64 bits */
static inline uint32_t
a64_extr(unsigned rd, unsigned rn, unsigned rm, unsigned lsb)
{
    FLINT_ASSERT(lsb < 64);
    return a64_rrr(A64_EXTR, rd, rn, rm) | lsb << 10;
}

/* wd = (wn:wm) >> lsb, the low 32 bits */
static inline uint32_t
a64_extr_w(unsigned rd, unsigned rn, unsigned rm, unsigned lsb)
{
    FLINT_ASSERT(lsb < 32);
    return a64_rrr(A64_EXTR & ~(A64_SF | A64_N), rd, rn, rm) | lsb << 10;
}

static inline uint32_t
a64_csel(uint32_t op, unsigned rd, unsigned rn, unsigned rm, a64_cond_t c)
{
    FLINT_ASSERT((unsigned) c < 15);
    return a64_rrr(op, rd, rn, rm) | (uint32_t) c << 12;
}

/* ldr or str rt, [rn + off], off a multiple of 8 below 32768 */
static inline uint32_t
a64_ldst(uint32_t op, unsigned rt, unsigned rn, unsigned off)
{
    FLINT_ASSERT(off % 8 == 0 && off < 32768);
    return a64_rr(op, rt, rn) | (off / 8) << 10;
}

/* The load or store w of one register of 64 bits (in any addressing form)
 * made one of sz bytes (1, 2, 4 or 8), of a w register for sz < 8: bytes
 * and halves are zero-extended when loaded. */
static inline uint32_t
a64_ldst_size(uint32_t w, int sz)
{
    unsigned k = (sz == 1) ? 0 : (sz == 2) ? 1 : (sz == 4) ? 2 : 3;

    FLINT_ASSERT(sz == 1 || sz == 2 || sz == 4 || sz == 8);
    return (w & ~UINT32_C(0xc0000000)) | (uint32_t) k << 30;
}

/* ldr wt, [rn + off], off a multiple of 4 below 16384 */
static inline uint32_t
a64_ldr_w(unsigned rt, unsigned rn, unsigned off)
{
    FLINT_ASSERT(off % 4 == 0 && off < 16384);
    return a64_rr(A64_LDRW, rt, rn) | (off / 4) << 10;
}

/* ldur or stur rt, [rn + off], -256 <= off < 256 */
static inline uint32_t
a64_ldst_unscaled(uint32_t op, unsigned rt, unsigned rn, int off)
{
    FLINT_ASSERT(off >= -256 && off < 256);
    return a64_rr(op, rt, rn) | ((uint32_t) off & 0x1ff) << 12;
}

/* ldr or str rt, [rn], #off (post-index: rn += off after), -256 <= off < 256 */
static inline uint32_t
a64_ldst_post(uint32_t op, unsigned rt, unsigned rn, int off)
{
    FLINT_ASSERT(off >= -256 && off < 256);
    return a64_rr(op, rt, rn) | ((uint32_t) off & 0x1ff) << 12;
}

/* ldr or str rt, [rn + (rm << 3 scaled)] */
static inline uint32_t
a64_ldst_reg(uint32_t op, unsigned rt, unsigned rn, unsigned rm, int scaled)
{
    return a64_rrr(op, rt, rn, rm) | (uint32_t) (scaled != 0) << 12;
}

/* ldp or stp rt, rt2 with [rn + off], -512 <= off < 512 a multiple of 8 */
static inline uint32_t
a64_ldst_pair(uint32_t op, unsigned rt, unsigned rt2, unsigned rn, int off)
{
    FLINT_ASSERT(off % 8 == 0 && off >= -512 && off < 512);
    return a64_rr(op, rt, rn) | a64_reg(rt2) << 10 | ((uint32_t) ((uint64_t) (int64_t) off >> 3) & 0x7f) << 15;
}

/* ldr or str qt, [rn + off], off a multiple of 16 below 65536 */
static inline uint32_t
a64_ldst_q(uint32_t op, unsigned rt, unsigned rn, unsigned off)
{
    FLINT_ASSERT(off % 16 == 0 && off < 65536);
    return a64_rr(op, rt, rn) | (off / 16) << 10;
}

/* ldp or stp qt, qt2 with [rn + off], -1024 <= off < 1024 a multiple of 16 */
static inline uint32_t
a64_ldst_pair_q(uint32_t op, unsigned rt, unsigned rt2, unsigned rn, int off)
{
    FLINT_ASSERT(off % 16 == 0 && off >= -1024 && off < 1024);
    return a64_ldst_pair(op, rt, rt2, rn, off / 2);
}

/* The lanes of a vector register, of sz = 8 or 4 bytes: the field of ops on
 * one, for lane i. */
static inline uint32_t
a64_lane(unsigned i, int sz)
{
    FLINT_ASSERT((sz == 8 && i < 2) || (sz == 4 && i < 4));
    return (uint32_t) (2 * i + 1) * (uint32_t) sz << 16;
}

/* dup vd, vn.[i]: lane i of vn in every lane of vd */
static inline uint32_t
a64_vdup(unsigned rd, unsigned rn, unsigned i, int sz)
{
    return a64_rr(UINT32_C(0x4e000400), rd, rn) | a64_lane(i, sz);
}

/* mov dd, vn.d[i], or mov sd, vn.s[i]: lane i of vn, the rest of vd 0 */
static inline uint32_t
a64_vget(unsigned rd, unsigned rn, unsigned i, int sz)
{
    return a64_rr(UINT32_C(0x5e000400), rd, rn) | a64_lane(i, sz);
}

/* mov vd.[i], vn.[j]: lane j of vn in lane i of vd, its others kept */
static inline uint32_t
a64_vins(unsigned rd, unsigned i, unsigned rn, unsigned j, int sz)
{
    FLINT_ASSERT(j * sz < 16);
    return a64_rr(UINT32_C(0x6e000400), rd, rn) | a64_lane(i, sz) | (uint32_t) (j * sz) << 11;
}

/* vd.4s = vn.4s shifted by k, 0 <= k < 32 left (A64_VSHL) or 1 <= k <= 32
 * right */
static inline uint32_t
a64_vshift(uint32_t op, unsigned d, unsigned n, unsigned k)
{
    FLINT_ASSERT(op == A64_VSHL ? k < 32 : (k >= 1 && k <= 32));
    return op | (op == A64_VSHL ? 32 + k : 64 - k) << 16 | a64_reg(n) << 5 | a64_reg(d);
}

/* The same on two lanes of 64 bits: vd.2d = vn.2d shifted by k, 0 <= k < 64 left or
 * 1 <= k <= 64 right. */
static inline uint32_t
a64_vshift_2d(uint32_t op, unsigned d, unsigned n, unsigned k)
{
    FLINT_ASSERT(op == A64_VSHL ? k < 64 : (k >= 1 && k <= 64));
    return op | (op == A64_VSHL ? 64 + k : 128 - k) << 16 | a64_reg(n) << 5 | a64_reg(d);
}

/* dup vd.2d, xn, or dup vd.4s, wn */
static inline uint32_t
a64_vdupx(unsigned rd, unsigned rn, int sz)
{
    return a64_rr(UINT32_C(0x4e000c00), rd, rn) | a64_lane(0, sz);
}

/* mov xd, vn.d[i], or mov wd, vn.s[i] */
static inline uint32_t
a64_vgetx(unsigned rd, unsigned rn, unsigned i, int sz)
{
    return a64_rr((sz == 8) ? UINT32_C(0x4e003c00) : UINT32_C(0x0e003c00), rd, rn) | a64_lane(i, sz);
}

/* mov vd.d[i], xn, or mov vd.s[i], wn: in lane i of vd, its others kept */
static inline uint32_t
a64_vinsx(unsigned rd, unsigned i, unsigned rn, int sz)
{
    return a64_rr(UINT32_C(0x4e001c00), rd, rn) | a64_lane(i, sz);
}

/* mov vd.16b, vn.16b */
static inline uint32_t
a64_vmov(unsigned rd, unsigned rn)
{
    return a64_rrr(UINT32_C(0x4ea01c00), rd, rn, rn);
}

/* The imm8 of fmov dd, #imm8 that makes the double with bits x, or -1 if
 * there is none: x = +-(16 + m) / 16 2^e with 0 <= m < 16, -3 <= e <= 4.
 * (fmov sd, #imm8 makes the same value as a float.) */
static inline int
a64_fp_imm8(uint64_t x)
{
    unsigned e = (x >> 52) & 0x7ff;

    if ((x & UINT64_C(0xffffffffffff)) != 0 || ((e >> 2) != 0x100 && (e >> 2) != 0xff))
        return -1;
    return (int) ((x >> 63) << 7 | ((e >> 8) & 1) << 6 | (e & 3) << 4 | ((x >> 48) & 15));
}

static inline uint32_t
a64_fmov_imm(unsigned rd, int imm8)
{
    FLINT_ASSERT(imm8 >= 0 && imm8 < 256);
    return A64_FMOVI | (uint32_t) imm8 << 13 | a64_reg(rd);
}

/* fmov vd.2d, #imm8, or vd.4s: the value in every lane */
static inline uint32_t
a64_vfmov_imm(unsigned rd, int imm8, int single)
{
    FLINT_ASSERT(imm8 >= 0 && imm8 < 256);
    return (single ? UINT32_C(0x4f00f400) : UINT32_C(0x6f00f400))
           | (uint32_t) (imm8 >> 5) << 16 | (uint32_t) (imm8 & 31) << 5 | a64_reg(rd);
}

/* Branches, with the offset from the branch in bytes. */

static inline uint32_t
a64_b(uint32_t op, int64_t off)
{
    FLINT_ASSERT(off % 4 == 0 && off >= -(INT64_C(1) << 27) && off < (INT64_C(1) << 27));
    return op | ((uint32_t) ((uint64_t) off >> 2) & 0x3ffffff);
}

static inline uint32_t
a64_bcond(a64_cond_t c, int64_t off)
{
    FLINT_ASSERT(off % 4 == 0 && off >= -(INT64_C(1) << 20) && off < (INT64_C(1) << 20));
    FLINT_ASSERT((unsigned) c < 15);
    return A64_BCOND | ((uint32_t) ((uint64_t) off >> 2) & 0x7ffff) << 5 | (uint32_t) c;
}

static inline uint32_t
a64_cb(uint32_t op, unsigned rt, int64_t off)
{
    FLINT_ASSERT(off % 4 == 0 && off >= -(INT64_C(1) << 20) && off < (INT64_C(1) << 20));
    return op | ((uint32_t) ((uint64_t) off >> 2) & 0x7ffff) << 5 | a64_reg(rt);
}

/* tbz or tbnz rt, #bit */
static inline uint32_t
a64_tb(uint32_t op, unsigned rt, unsigned bit, int64_t off)
{
    FLINT_ASSERT(bit < 64);
    FLINT_ASSERT(off % 4 == 0 && off >= -(INT64_C(1) << 15) && off < (INT64_C(1) << 15));
    return op | (bit >> 5) << 31 | (bit & 31) << 19 | ((uint32_t) ((uint64_t) off >> 2) & 0x3fff) << 5
              | a64_reg(rt);
}

static inline uint32_t
a64_br(uint32_t op, unsigned rn)
{
    return op | a64_reg(rn) << 5;
}

/* ext vd.16b, vn.16b, vm.16b, #k: the bytes from k < 16 on of vn and then vm */
static inline uint32_t
a64_vext(unsigned rd, unsigned rn, unsigned rm, unsigned k)
{
    FLINT_ASSERT(k < 16);
    return a64_rrr(A64_VEXT, rd, rn, rm) | (uint32_t) k << 11;
}

/* Aliases *******************************************************************/

/* mov rd, rm (not sp) */
static inline uint32_t a64_mov(unsigned rd, unsigned rm) { return a64_rrr(A64_ORR, rd, A64_ZR, rm); }

/* cmp rn, rm, and cmp rn, #imm */
static inline uint32_t a64_cmp(unsigned rn, unsigned rm) { return a64_rrr(A64_SUBS, A64_ZR, rn, rm); }
static inline uint32_t a64_cmp_imm(unsigned rn, unsigned imm) { return a64_addsub_imm(A64_SUBSI, A64_ZR, rn, imm, 0); }

/* rd = c ? 1 : 0, and c ? -1 : 0 */
static inline uint32_t a64_cset(unsigned rd, a64_cond_t c) { return a64_csel(A64_CSINC, rd, A64_ZR, A64_ZR, A64_INVERT(c)); }
static inline uint32_t a64_csetm(unsigned rd, a64_cond_t c) { return a64_csel(A64_CSINV, rd, A64_ZR, A64_ZR, A64_INVERT(c)); }

/* shifts by an immediate, 0 <= s < 64 */
static inline uint32_t a64_lsl(unsigned rd, unsigned rn, unsigned s) { return a64_bfm(A64_UBFM, rd, rn, (64 - s) % 64, 63 - s); }
static inline uint32_t a64_lsr(unsigned rd, unsigned rn, unsigned s) { return a64_bfm(A64_UBFM, rd, rn, s, 63); }
static inline uint32_t a64_asr(unsigned rd, unsigned rn, unsigned s) { return a64_bfm(A64_SBFM, rd, rn, s, 63); }

/* ... of w registers, 0 <= s < 32 */
static inline uint32_t a64_lsl_w(unsigned rd, unsigned rn, unsigned s) { FLINT_ASSERT(s < 32); return a64_bfm(A64_UBFM & ~(A64_SF | A64_N), rd, rn, (32 - s) % 32, 31 - s); }
static inline uint32_t a64_lsr_w(unsigned rd, unsigned rn, unsigned s) { FLINT_ASSERT(s < 32); return a64_bfm(A64_UBFM & ~(A64_SF | A64_N), rd, rn, s, 31); }

static inline uint32_t a64_mul(unsigned rd, unsigned rn, unsigned rm) { return a64_rrrr(A64_MADD, rd, rn, rm, A64_ZR); }
static inline uint32_t a64_ret(void) { return a64_br(A64_RET, A64_LR); }

#endif

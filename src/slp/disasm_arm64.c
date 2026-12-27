/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <stdio.h>
#include "jit.h"

/* A disassembler for the arm64 instructions the encoder (arm64.h) makes:
 * the 64-bit forms of the integer, load and store and branch instructions,
 * the 32-bit forms of the data-processing ones but logical immediates and
 * moves of immediates, the double- and single-precision ones, and a few
 * besides (tbz, bics, loads and stores of words, halves and bytes).  The text is LLVM's (as
 * llvm-mc --disassemble prints it, without comments), aliases included,
 * so that the two can be compared.  Branch targets are offsets from the
 * instruction. */

static const char * _cond[16] = {
    "eq", "ne", "hs", "lo", "mi", "pl", "vs", "vc",
    "hi", "ls", "ge", "lt", "gt", "le", "al", "nv"
};

static const char * _shift[4] = { "lsl", "lsr", "asr", "ror" };

/* Register names: 31 is the zero register, or sp where the field says. */
typedef struct
{
    char s[4][8];
    int k;
}
_names;

static const char *
_x(_names * nm, unsigned r, int sp)
{
    char * s = nm->s[nm->k++ & 3];

    if (r == 31)
        snprintf(s, 8, sp ? "sp" : "xzr");
    else
        snprintf(s, 8, "x%u", r);
    return s;
}

static const char *
_w(_names * nm, unsigned r)
{
    char * s = nm->s[nm->k++ & 3];

    if (r == 31)
        snprintf(s, 8, "wzr");
    else
        snprintf(s, 8, "w%u", r);
    return s;
}

/* An x register, or a w register if not sf (31 as for _x). */
static const char *
_r(_names * nm, unsigned r, int sf, int sp)
{
    char * s = nm->s[nm->k++ & 3];

    if (r == 31)
        snprintf(s, 8, sp ? (sf ? "sp" : "wsp") : (sf ? "xzr" : "wzr"));
    else
        snprintf(s, 8, "%c%u", sf ? 'x' : 'w', r);
    return s;
}

/* An s register (if single) or a d register. */
static const char *
_f(_names * nm, unsigned r, int single)
{
    char * s = nm->s[nm->k++ & 3];

    snprintf(s, 8, "%c%u", single ? 's' : 'd', r);
    return s;
}

static const char *
_q(_names * nm, unsigned r)
{
    char * s = nm->s[nm->k++ & 3];

    snprintf(s, 8, "q%u", r);
    return s;
}

/* The value of the immediate k of an fmov (VFPExpandImm). */
static double
_fp_imm8(unsigned k)
{
    unsigned b = (k >> 6) & 1;
    double x = (16 + (k & 15)) / 16.0;
    int e = (int) (((b ^ 1) << 2) | ((k >> 4) & 3)) - 3;

    x = (e >= 0) ? x * (double) (1 << e) : x / (double) (1 << -e);
    return (k >> 7) ? -x : x;
}

#define RD (w & 31)

/* rt of a load or store of one register: a SIMD&FP register if bit 26
 * is set, of 32 bits (w or s) if bit 30 is clear (and a w register for a
 * byte or a half) */
static const char *
_rt(_names * nm, uint32_t w)
{
    int single = !((w >> 30) & 1);

    if ((w >> 26) & 1)
        return _f(nm, w & 31, single);
    return single ? _w(nm, w & 31) : _x(nm, w & 31, 0);
}
#define RN ((w >> 5) & 31)
#define RM ((w >> 16) & 31)
#define RA ((w >> 10) & 31)

/* The value of a logical immediate, or 0 if the fields are not valid
 * (0 is not such a value).  As DecodeBitMasks of the Arm ARM. */
static uint64_t
_bitmask(unsigned n, unsigned immr, unsigned imms)
{
    unsigned len, size, s, r, k;
    uint64_t e, x;

    len = n ? 6 : 0;
    if (!n)
        for (len = 5; len > 0 && ((imms >> len) & 1); len--)
            ;
    if (!n && len == 0)
        return 0;
    if (!n && ((imms >> len) & 1))
        return 0;

    size = 1u << len;
    s = imms & (size - 1);
    r = immr & (size - 1);
    if (s == size - 1)
        return 0;

    e = (s + 1 == 64) ? ~UINT64_C(0) : (UINT64_C(1) << (s + 1)) - 1;
    if (r != 0)
        e = ((e >> r) | (e << (size - r))) & ((size == 64) ? ~UINT64_C(0) : (UINT64_C(1) << size) - 1);

    x = 0;
    for (k = 0; k < 64; k += size)
        x |= e << k;
    return x;
}

/* Whether movz or movn makes x: all but one 16-bit chunk of x, or of ~x,
 * are 0. */
static int
_movzn(uint64_t x)
{
    int k, a = 0, b = 0;

    for (k = 0; k < 4; k++)
    {
        a += ((x >> (16 * k)) & 0xffff) != 0;
        b += ((~x >> (16 * k)) & 0xffff) != 0;
    }
    return a <= 1 || b <= 1;
}

static int64_t
_sext(uint64_t x, unsigned bits)
{
    uint64_t m = UINT64_C(1) << (bits - 1);

    x &= (m << 1) - 1;
    return (int64_t) ((x ^ m) - m);
}

/* ", lsl #3", or nothing for lsl #0 */
static void
_shift_text(char * s, size_t n, unsigned sh, unsigned amount)
{
    if (sh == 0 && amount == 0)
        s[0] = '\0';
    else
        snprintf(s, n, ", %s #%u", _shift[sh], amount);
}

int
_slp_arm64_disasm(char * s, size_t n, uint32_t w)
{
    _names nm;
    char t[24];
    unsigned top = w >> 24;
    char fc = ((w >> 22) & 1) ? 'd' : 's';     /* of an op on floats */

    nm.k = 0;

    /* add, sub, logical (shifted register) */
    /* (sf, bit 31, clear for the 32-bit forms, of which shift amounts are
       below 32) */
    if ((w & 0x1f000000) == 0x0b000000 && !((w >> 21) & 1))
    {
        static const char * name[4] = { "add", "adds", "sub", "subs" };
        unsigned op = (w >> 29) & 3, sh = (w >> 22) & 3, am = (w >> 10) & 63;
        int sf = w >> 31;

        if (sh == 3 || (!sf && am >= 32))
            goto unknown;
        _shift_text(t, sizeof(t), sh, am);

        if ((op == 1 || op == 3) && RD == 31)
            snprintf(s, n, "%s %s, %s%s", op == 1 ? "cmn" : "cmp", _r(&nm, RN, sf, 0), _r(&nm, RM, sf, 0), t);
        else if (op >= 2 && RN == 31)
            snprintf(s, n, "%s %s, %s%s", op == 2 ? "neg" : "negs", _r(&nm, RD, sf, 0), _r(&nm, RM, sf, 0), t);
        else
            snprintf(s, n, "%s %s, %s, %s%s", name[op], _r(&nm, RD, sf, 0), _r(&nm, RN, sf, 0),
                    _r(&nm, RM, sf, 0), t);
        return 1;
    }

    if ((w & 0x1f000000) == 0x0a000000)
    {
        static const char * name[8] = { "and", "bic", "orr", "orn", "eor", "eon", "ands", "bics" };
        unsigned op = 2 * ((w >> 29) & 3) + ((w >> 21) & 1), sh = (w >> 22) & 3, am = (w >> 10) & 63;
        int sf = w >> 31;

        if (!sf && am >= 32)
            goto unknown;
        _shift_text(t, sizeof(t), sh, am);

        if (op == 2 && RN == 31 && sh == 0 && am == 0)
            snprintf(s, n, "mov %s, %s", _r(&nm, RD, sf, 0), _r(&nm, RM, sf, 0));
        else if (op == 3 && RN == 31)
            snprintf(s, n, "mvn %s, %s%s", _r(&nm, RD, sf, 0), _r(&nm, RM, sf, 0), t);
        else if (op == 6 && RD == 31)
            snprintf(s, n, "tst %s, %s%s", _r(&nm, RN, sf, 0), _r(&nm, RM, sf, 0), t);
        else
            snprintf(s, n, "%s %s, %s, %s%s", name[op], _r(&nm, RD, sf, 0), _r(&nm, RN, sf, 0),
                    _r(&nm, RM, sf, 0), t);
        return 1;
    }

    /* adc, sbc */
    if ((w & 0x1fe0fc00) == 0x1a000000)
    {
        static const char * name[4] = { "adc", "adcs", "sbc", "sbcs" };
        unsigned op = (w >> 29) & 3;
        int sf = w >> 31;

        if (op >= 2 && RN == 31)
            snprintf(s, n, "%s %s, %s", op == 2 ? "ngc" : "ngcs", _r(&nm, RD, sf, 0), _r(&nm, RM, sf, 0));
        else
            snprintf(s, n, "%s %s, %s, %s", name[op], _r(&nm, RD, sf, 0), _r(&nm, RN, sf, 0),
                    _r(&nm, RM, sf, 0));
        return 1;
    }

    /* two sources: divisions and variable shifts */
    if ((w & 0x7fe0f000) == 0x1ac00000 || (w & 0x7fe0f000) == 0x1ac02000)
    {
        int sf = w >> 31;
        const char * name;

        switch ((w >> 10) & 63)
        {
            case 0x02: name = "udiv"; break;
            case 0x03: name = "sdiv"; break;
            case 0x08: name = "lsl"; break;
            case 0x09: name = "lsr"; break;
            case 0x0a: name = "asr"; break;
            case 0x0b: name = "ror"; break;
            default: goto unknown;
        }
        snprintf(s, n, "%s %s, %s, %s", name, _r(&nm, RD, sf, 0), _r(&nm, RN, sf, 0), _r(&nm, RM, sf, 0));
        return 1;
    }

    /* three sources */
    if ((w & 0x7fe08000) == 0x1b000000 || (w & 0x7fe08000) == 0x1b008000)
    {
        int sub = (w >> 15) & 1, sf = w >> 31;

        if (RA == 31)
            snprintf(s, n, "%s %s, %s, %s", sub ? "mneg" : "mul", _r(&nm, RD, sf, 0), _r(&nm, RN, sf, 0),
                    _r(&nm, RM, sf, 0));
        else
            snprintf(s, n, "%s %s, %s, %s, %s", sub ? "msub" : "madd", _r(&nm, RD, sf, 0), _r(&nm, RN, sf, 0),
                    _r(&nm, RM, sf, 0), _r(&nm, RA, sf, 0));
        return 1;
    }

    if ((w & 0xffe0fc00) == 0x9bc07c00 || (w & 0xffe0fc00) == 0x9b407c00)
    {
        snprintf(s, n, "%s %s, %s, %s", ((w >> 23) & 1) ? "umulh" : "smulh",
                _x(&nm, RD, 0), _x(&nm, RN, 0), _x(&nm, RM, 0));
        return 1;
    }

    /* one source */
    if ((w & 0x7ffffc00) == 0x5ac01000 || (w & 0x7ffffc00) == 0x5ac00000
            || (w & 0x7ffff800) == 0x5ac01800)
    {
        static const char * name[4] = { "rbit", "clz", "ctz", "cnt" };
        int sf = w >> 31;

        snprintf(s, n, "%s %s, %s", name[((w >> 12) & 1) + ((w >> 11) & 1) + ((w >> 10) & 1)], _r(&nm, RD, sf, 0), _r(&nm, RN, sf, 0));
        return 1;
    }

    /* add, sub (immediate) */
    if ((w & 0x1f800000) == 0x11000000)
    {
        static const char * name[4] = { "add", "adds", "sub", "subs" };
        unsigned op = (w >> 29) & 3, imm = (w >> 10) & 0xfff, sh = (w >> 22) & 1;
        int flags = op & 1, sf = w >> 31;

        if (sh)
            snprintf(t, sizeof(t), ", lsl #12");
        else
            t[0] = '\0';

        if (op == 0 && imm == 0 && !sh && (RD == 31 || RN == 31))
            snprintf(s, n, "mov %s, %s", _r(&nm, RD, sf, 1), _r(&nm, RN, sf, 1));
        else if (flags && RD == 31)
            snprintf(s, n, "%s %s, #%u%s", op == 1 ? "cmn" : "cmp", _r(&nm, RN, sf, 1), imm, t);
        else
            snprintf(s, n, "%s %s, %s, #%u%s", name[op], _r(&nm, RD, sf, !flags), _r(&nm, RN, sf, 1), imm, t);
        return 1;
    }

    /* logical (immediate) */
    if ((w & 0x9f800000) == 0x92000000)
    {
        static const char * name[4] = { "and", "orr", "eor", "ands" };
        unsigned op = (w >> 29) & 3;
        uint64_t x = _bitmask((w >> 22) & 1, (w >> 16) & 63, (w >> 10) & 63);

        if (x == 0)
            goto unknown;

        if (op == 1 && RN == 31 && !_movzn(x))
            snprintf(s, n, "mov %s, #%lld", _x(&nm, RD, 1), (long long) x);
        else if (op == 3 && RD == 31)
            snprintf(s, n, "tst %s, #0x%llx", _x(&nm, RN, 0), (unsigned long long) x);
        else
            snprintf(s, n, "%s %s, %s, #0x%llx", name[op], _x(&nm, RD, op != 3), _x(&nm, RN, 0),
                    (unsigned long long) x);
        return 1;
    }

    /* move wide */
    if ((w & 0x9f800000) == 0x92800000 && ((w >> 29) & 3) != 1)
    {
        unsigned op = (w >> 29) & 3, imm = (w >> 5) & 0xffff, hw = (w >> 21) & 3;
        uint64_t x = (uint64_t) imm << (16 * hw);

        if (op == 3)
            snprintf(s, n, "movk %s, #%u%s", _x(&nm, RD, 0), imm, hw ? (hw == 1 ? ", lsl #16" : hw == 2 ? ", lsl #32" : ", lsl #48") : "");
        else if (imm == 0 && hw != 0)
            snprintf(s, n, "%s %s, #0, lsl #%u", op == 0 ? "movn" : "movz", _x(&nm, RD, 0), 16 * hw);
        else
            snprintf(s, n, "mov %s, #%lld", _x(&nm, RD, 0), (long long) (op == 0 ? ~x : x));
        return 1;
    }

    /* bitfield moves (of w registers: sf and N clear, the fields below
       32) */
    if ((w & 0xffc00000) == 0x93400000 || (w & 0xffc00000) == 0xd3400000
            || (w & 0xffc00000) == 0x13000000 || (w & 0xffc00000) == 0x53000000)
    {
        int u = ((top & 0x7f) == 0x53), sf = w >> 31;
        unsigned r = (w >> 16) & 63, i = (w >> 10) & 63, top_bit = sf ? 63 : 31;
        const char * d = _r(&nm, RD, sf, 0), * a = _r(&nm, RN, sf, 0);

        if (!sf && (r >= 32 || i >= 32))
            goto unknown;
        if (i == top_bit)
            snprintf(s, n, "%s %s, %s, #%u", u ? "lsr" : "asr", d, a, r);
        else if (u && i + 1 == r)
            snprintf(s, n, "lsl %s, %s, #%u", d, a, top_bit - i);
        else if (!u && r == 0 && (i == 7 || i == 15 || (sf && i == 31)))
            snprintf(s, n, "%s %s, %s", i == 7 ? "sxtb" : i == 15 ? "sxth" : "sxtw", d, _w(&nm, RN));
        else if (u && !sf && r == 0 && (i == 7 || i == 15))
            snprintf(s, n, "%s %s, %s", i == 7 ? "uxtb" : "uxth", d, a);
        else if (i < r)
            snprintf(s, n, "%s %s, %s, #%u, #%u", u ? "ubfiz" : "sbfiz", d, a, top_bit + 1 - r, i + 1);
        else
            snprintf(s, n, "%s %s, %s, #%u, #%u", u ? "ubfx" : "sbfx", d, a, r, i - r + 1);
        return 1;
    }

    if ((w & 0xffe00000) == 0x93c00000 || ((w & 0xffe00000) == 0x13800000 && !((w >> 15) & 1)))
    {
        unsigned lsb = (w >> 10) & 63;
        int sf = w >> 31;

        if (RN == RM)
            snprintf(s, n, "ror %s, %s, #%u", _r(&nm, RD, sf, 0), _r(&nm, RN, sf, 0), lsb);
        else
            snprintf(s, n, "extr %s, %s, %s, #%u", _r(&nm, RD, sf, 0), _r(&nm, RN, sf, 0),
                    _r(&nm, RM, sf, 0), lsb);
        return 1;
    }

    /* conditional selects */
    if ((w & 0xbfe00800) == 0x9a800000)
    {
        static const char * name[4] = { "csel", "csinc", "csinv", "csneg" };
        unsigned op = 2 * ((w >> 30) & 1) + ((w >> 10) & 1), c = (w >> 12) & 15;

        if (c < 14 && RN == RM && op != 0)
        {
            if (RN == 31 && op == 1)
                snprintf(s, n, "cset %s, %s", _x(&nm, RD, 0), _cond[c ^ 1]);
            else if (RN == 31 && op == 2)
                snprintf(s, n, "csetm %s, %s", _x(&nm, RD, 0), _cond[c ^ 1]);
            else
                snprintf(s, n, "%s %s, %s, %s", op == 1 ? "cinc" : op == 2 ? "cinv" : "cneg",
                        _x(&nm, RD, 0), _x(&nm, RN, 0), _cond[c ^ 1]);
        }
        else
            snprintf(s, n, "%s %s, %s, %s, %s", name[op], _x(&nm, RD, 0), _x(&nm, RN, 0), _x(&nm, RM, 0), _cond[c]);
        return 1;
    }

    /* double and single precision (with bit 22 clear: s registers) */
    if ((w & 0xffa00c00) == 0x1e200800 && ((w >> 12) & 15) < 6)
    {
        static const char * name[6] = { "fmul", "fdiv", "fadd", "fsub", "fmax", "fmin" };

        snprintf(s, n, "%s %c%u, %c%u, %c%u", name[(w >> 12) & 15], fc, RD, fc, RN, fc, RM);
        return 1;
    }
    if ((w & 0xff800000) == 0x1f000000)
    {
        static const char * name[4] = { "fmadd", "fmsub", "fnmadd", "fnmsub" };

        snprintf(s, n, "%s %c%u, %c%u, %c%u, %c%u", name[((w >> 20) & 2) | ((w >> 15) & 1)],
                 fc, RD, fc, RN, fc, RM, fc, RA);
        return 1;
    }
    if ((w & 0xffbe7c00) == 0x1e204000)
    {
        static const char * name[4] = { "fmov", "fabs", "fneg", "fsqrt" };

        snprintf(s, n, "%s %c%u, %c%u", name[(w >> 15) & 3], fc, RD, fc, RN);
        return 1;
    }
    if ((w & 0xffbe7c00) == 0x1e244000)
    {
        static const char * name[4] = { "frintn", "frintp", "frintm", "frintz" };

        snprintf(s, n, "%s %c%u, %c%u", name[(w >> 15) & 3], fc, RD, fc, RN);
        return 1;
    }
    if ((w & 0xfffffc00) == 0x0e205800)
    {
        snprintf(s, n, "cnt v%u.8b, v%u.8b", RD, RN);
        return 1;
    }
    if ((w & 0xfffffc00) == 0x0e31b800)
    {
        snprintf(s, n, "addv b%u, v%u.8b", RD, RN);
        return 1;
    }
    if ((w & 0xffa0fc1f) == 0x1e202000)
    {
        snprintf(s, n, "fcmp %c%u, %c%u", fc, RN, fc, RM);
        return 1;
    }
    if ((w & 0xffa00c00) == 0x1e200c00)
    {
        snprintf(s, n, "fcsel %c%u, %c%u, %c%u, %s", fc, RD, fc, RN, fc, RM, _cond[(w >> 12) & 15]);
        return 1;
    }
    if ((w & 0xfffffc00) == 0x7e61d800 || (w & 0xfffffc00) == 0x7ee1b800)
    {
        snprintf(s, n, "%s d%u, d%u", ((w >> 23) & 1) ? "fcvtzu" : "ucvtf", RD, RN);
        return 1;
    }
    if ((w & 0xffbffc00) == 0x9e220000)
    {
        snprintf(s, n, "scvtf %c%u, %s", fc, RD, _x(&nm, RN, 0));
        return 1;
    }
    if ((w & 0xffbffc00) == 0x9e380000)
    {
        snprintf(s, n, "fcvtzs %s, %c%u", _x(&nm, RD, 0), fc, RN);
        return 1;
    }
    if ((w & 0xffa01fe0) == 0x1e201000)
    {
        snprintf(s, n, "fmov %c%u, #%.8f", fc, RD, _fp_imm8((w >> 13) & 0xff));
        return 1;
    }
    if ((w & 0xffffffe0) == 0x2f00e400)
    {
        snprintf(s, n, "movi d%u, #0000000000000000", RD);
        return 1;
    }

    /* vectors of two doubles, or (with bit 22 clear) four floats */
    if ((w & 0x9f200400) == 0x0e200400)
    {
        static const struct { uint32_t w; const char * s; } name[] = {
            { 0x4e20d400, "fadd" }, { 0x4ea0d400, "fsub" }, { 0x6e20dc00, "fmul" }, { 0x6e20fc00, "fdiv" },
            { 0x4e20f400, "fmax" }, { 0x4ea0f400, "fmin" }, { 0x4e20cc00, "fmla" }, { 0x4ea0cc00, "fmls" },
            { 0x4e20e400, "fcmeq" }, { 0x6e20e400, "fcmge" }, { 0x6ea0e400, "fcmgt" } };
        const char * t = ((w >> 22) & 1) ? "2d" : "4s";
        size_t k;

        for (k = 0; k < sizeof(name) / sizeof(name[0]); k++)
            if ((w & 0xffa0fc00) == name[k].w)
            {
                snprintf(s, n, "%s v%u.%s, v%u.%s, v%u.%s", name[k].s, RD, t, RN, t, RM, t);
                return 1;
            }
    }
    if ((w & 0x9f200c00) == 0x0e200800)
    {
        static const struct { uint32_t w; const char * s; } name[] = {
            { 0x4ea0f800, "fabs" }, { 0x6ea0f800, "fneg" }, { 0x6ea1f800, "fsqrt" },
            { 0x4e218800, "frintn" }, { 0x4ea18800, "frintp" }, { 0x4e219800, "frintm" },
            { 0x6e21d800, "ucvtf" }, { 0x6ea1b800, "fcvtzu" } };
        const char * t = ((w >> 22) & 1) ? "2d" : "4s";
        size_t k;

        for (k = 0; k < sizeof(name) / sizeof(name[0]); k++)
            if ((w & 0xffbffc00) == name[k].w)
            {
                snprintf(s, n, "%s v%u.%s, v%u.%s", name[k].s, RD, t, RN, t);
                return 1;
            }
    }
    if ((w & 0xffe0fc00) == 0x4ea01c00 && RN == RM)
    {
        snprintf(s, n, "mov v%u.16b, v%u.16b", RD, RN);
        return 1;
    }
    if ((w & 0xdf20fc00) == 0x4e201c00)
    {
        static const char * const name[] = { "and", "bic", "orr", "orn", "eor", "bsl", "bit", "bif" };

        snprintf(s, n, "%s v%u.16b, v%u.16b, v%u.16b", name[((w >> 22) & 3) | ((w >> 27) & 4)], RD, RN, RM);
        return 1;
    }
    if ((w & 0xfffffc00) == 0x6e205800)
    {
        snprintf(s, n, "mvn v%u.16b, v%u.16b", RD, RN);
        return 1;
    }
    if ((w & 0xdff8fc00) == 0x4f00f400)
    {
        snprintf(s, n, "fmov v%u.%s, #%.8f", RD, ((w >> 29) & 1) ? "2d" : "4s",
                 _fp_imm8(((w >> 11) & 0xe0) | ((w >> 5) & 31)));
        return 1;
    }

    /* vectors of four words, or of two of 64 bits (bit 22) */
    {
        static const struct { uint32_t w; const char * s; } rrr[] = {
            { 0x4ea08400, "add" }, { 0x6ea08400, "sub" }, { 0x4ea09c00, "mul" }, { 0x4ea09400, "mla" },
            { 0x6ea06400, "umax" }, { 0x6ea06c00, "umin" }, { 0x6ea08c00, "cmeq" }, { 0x6ea03400, "cmhi" },
            { 0x6ea03c00, "cmhs" }, { 0x6ea04400, "ushl" } };
        size_t k;

        const char * t = ((w >> 22) & 1) ? "2d" : "4s";

        /* (the products, umax and umin, from 2 to 5, are of words alone) */
        for (k = 0; k < sizeof(rrr) / sizeof(rrr[0]); k++)
            if ((w & ((k >= 2 && k <= 5) ? 0xffe0fc00 : 0xffa0fc00)) == rrr[k].w)
            {
                snprintf(s, n, "%s v%u.%s, v%u.%s, v%u.%s", rrr[k].s, RD, t, RN, t, RM, t);
                return 1;
            }
        if ((w & 0xbfe0fc00) == 0x2ea0c000)
        {
            const char * q = ((w >> 30) & 1) ? "4s" : "2s";

            snprintf(s, n, "umull%s v%u.2d, v%u.%s, v%u.%s", ((w >> 30) & 1) ? "2" : "", RD, RN, q, RM, q);
            return 1;
        }
        if ((w & 0xffe0bc00) == 0x2e608000)
        {
            snprintf(s, n, "%s v%u.4s, v%u.4h, v%u.4h", ((w >> 14) & 1) ? "umull" : "umlal", RD, RN, RM);
            return 1;
        }
        if ((w & 0xffe0bc00) == 0x4e801800)
        {
            snprintf(s, n, "uzp%u v%u.4s, v%u.4s, v%u.4s", 1 + ((w >> 14) & 1), RD, RN, RM);
            return 1;
        }
        if ((w & 0xffbffc00) == 0x6ea0b800)
        {
            snprintf(s, n, "neg v%u.%s, v%u.%s", RD, t, RN, t);
            return 1;
        }
        if ((w & 0xfffffc00) == 0x2f08a400 || (w & 0xfffffc00) == 0x2f10a400)
        {
            int h = (w >> 20) & 1;

            snprintf(s, n, "ushll v%u.%s, v%u.%s, #0", RD, h ? "4s" : "8h", RN, h ? "4h" : "8b");
            return 1;
        }
        if ((w & 0xffbffc00) == 0x0e212800)
        {
            int h = (w >> 22) & 1;

            snprintf(s, n, "xtn v%u.%s, v%u.%s", RD, h ? "4h" : "8b", RN, h ? "4s" : "8h");
            return 1;
        }
        if ((w & 0xfffffc00) == 0x6e600800)
        {
            snprintf(s, n, "rev32 v%u.8h, v%u.8h", RD, RN);
            return 1;
        }
        if ((w & 0xfffffc00) == 0x4ea00800)
        {
            snprintf(s, n, "rev64 v%u.4s, v%u.4s", RD, RN);
            return 1;
        }
        if ((w & 0xffe08400) == 0x6e000000)
        {
            snprintf(s, n, "ext v%u.16b, v%u.16b, v%u.16b, #%u", RD, RN, RM, (w >> 11) & 15);
            return 1;
        }
        if ((w & 0xffe0fc00) == 0x4f205400)
        {
            snprintf(s, n, "shl v%u.4s, v%u.4s, #%u", RD, RN, RM);
            return 1;
        }
        if ((w & 0xffc0fc00) == 0x4f405400)
        {
            snprintf(s, n, "shl v%u.2d, v%u.2d, #%u", RD, RN, (w >> 16) & 63);
            return 1;
        }
        if ((w & 0xffc0fc00) == 0x6f400400 || (w & 0xffc0fc00) == 0x6f404400)
        {
            snprintf(s, n, "%s v%u.2d, v%u.2d, #%u", ((w >> 14) & 1) ? "sri" : "ushr", RD, RN, 64 - ((w >> 16) & 63));
            return 1;
        }
        if ((w & 0xffe0fc00) == 0x6f200400 || (w & 0xffe0fc00) == 0x6f204400)
        {
            snprintf(s, n, "%s v%u.4s, v%u.4s, #%u", ((w >> 14) & 1) ? "sri" : "ushr", RD, RN, 32 - RM);
            return 1;
        }
    }

    /* moves of lanes: imm5 (bits 16 to 20) is the lane of d (i1000) or s
       (ii100) */
    if (((w >> 16) & 15) == 8 || ((w >> 16) & 7) == 4)
    {
        int d = ((w >> 16) & 7) != 4;
        char c = d ? 'd' : 's';
        unsigned i = (w >> (d ? 20 : 19)) & (d ? 1 : 3), j = (w >> 11) & 15, sz = d ? 8 : 4;

        if ((w & 0xffe0fc00) == 0x4e000400)
        {
            snprintf(s, n, "dup v%u.%s, v%u.%c[%u]", RD, d ? "2d" : "4s", RN, c, i);
            return 1;
        }
        if ((w & 0xffe0fc00) == 0x5e000400)
        {
            snprintf(s, n, "mov %c%u, v%u.%c[%u]", c, RD, RN, c, i);
            return 1;
        }
        if ((w & 0xffe0fc00) == 0x4e000c00 && i == 0)
        {
            snprintf(s, n, "dup v%u.%s, %s", RD, d ? "2d" : "4s", d ? _x(&nm, RN, 0) : _w(&nm, RN));
            return 1;
        }
        if ((w & 0xffe0fc00) == (d ? 0x4e003c00 : 0x0e003c00))
        {
            snprintf(s, n, "mov %s, v%u.%c[%u]", d ? _x(&nm, RD, 0) : _w(&nm, RD), RN, c, i);
            return 1;
        }
        if ((w & 0xffe0fc00) == 0x4e001c00)
        {
            snprintf(s, n, "mov v%u.%c[%u], %s", RD, c, i, d ? _x(&nm, RN, 0) : _w(&nm, RN));
            return 1;
        }
        if ((w & 0xffe08400) == 0x6e000400 && j % sz == 0)
        {
            snprintf(s, n, "mov v%u.%c[%u], v%u.%c[%u]", RD, c, i, RN, c, j / sz);
            return 1;
        }
    }

    /* moves between SIMD&FP and general registers */
    if ((w & 0xfffffc00) == 0x9e670000)
    {
        snprintf(s, n, "fmov d%u, %s", RD, _x(&nm, RN, 0));
        return 1;
    }
    if ((w & 0xfffffc00) == 0x9e660000)
    {
        snprintf(s, n, "fmov %s, d%u", _x(&nm, RD, 0), RN);
        return 1;
    }
    if ((w & 0xfffffc00) == 0x1e270000)
    {
        snprintf(s, n, "fmov s%u, %s", RD, _w(&nm, RN));
        return 1;
    }
    if ((w & 0xfffffc00) == 0x1e260000)
    {
        snprintf(s, n, "fmov %s, s%u", _w(&nm, RD), RN);
        return 1;
    }

    /* loads and stores */
    /* (of x, w, d or s: bit 30 clear for 32 bits, bit 26 set for SIMD&FP) */
    if ((top == 0xf9 || top == 0xb9 || top == 0xfd || top == 0xbd) && ((w >> 23) & 1) == 0)
    {
        int ld = (w >> 22) & 1;
        unsigned off = ((w >> 10) & 0xfff) * (((w >> 30) & 1) ? 8 : 4);
        const char * rt = _rt(&nm, w);

        if (off == 0)
            snprintf(s, n, "%s %s, [%s]", ld ? "ldr" : "str", rt, _x(&nm, RN, 1));
        else
            snprintf(s, n, "%s %s, [%s, #%u]", ld ? "ldr" : "str", rt, _x(&nm, RN, 1), off);
        return 1;
    }

    /* of q registers */
    if ((w & 0xff800000) == 0x3d800000)
    {
        unsigned off = 16 * ((w >> 10) & 0xfff);
        const char * op = ((w >> 22) & 1) ? "ldr" : "str";

        if (off == 0)
            snprintf(s, n, "%s q%u, [%s]", op, RD, _x(&nm, RN, 1));
        else
            snprintf(s, n, "%s q%u, [%s, #%u]", op, RD, _x(&nm, RN, 1), off);
        return 1;
    }
    if ((w & 0xffa00000) == 0x3c800000 && ((w >> 10) & 3) < 2)
    {
        int ld = (w >> 22) & 1;
        long long off = (long long) _sext(w >> 12, 9);

        if ((w >> 10) & 1)
            snprintf(s, n, "%s q%u, [%s], #%lld", ld ? "ldr" : "str", RD, _x(&nm, RN, 1), off);
        else if (off == 0)
            snprintf(s, n, "%s q%u, [%s]", ld ? "ldur" : "stur", RD, _x(&nm, RN, 1));
        else
            snprintf(s, n, "%s q%u, [%s, #%lld]", ld ? "ldur" : "stur", RD, _x(&nm, RN, 1), off);
        return 1;
    }
    if ((w & 0xffa0ec00) == 0x3ca06800)
    {
        snprintf(s, n, "%s q%u, [%s, %s%s]", ((w >> 22) & 1) ? "ldr" : "str", RD, _x(&nm, RN, 1),
                _x(&nm, RM, 0), ((w >> 12) & 1) ? ", lsl #4" : "");
        return 1;
    }

    /* of bytes and halves, of w registers */
    if ((top == 0x39 || top == 0x79) && ((w >> 23) & 1) == 0)
    {
        int ld = (w >> 22) & 1, h = (top == 0x79);
        unsigned off = ((w >> 10) & 0xfff) << h;
        const char * rt = _w(&nm, RD);

        if (off == 0)
            snprintf(s, n, "%s%s %s, [%s]", ld ? "ldr" : "str", h ? "h" : "b", rt, _x(&nm, RN, 1));
        else
            snprintf(s, n, "%s%s %s, [%s, #%u]", ld ? "ldr" : "str", h ? "h" : "b", rt, _x(&nm, RN, 1), off);
        return 1;
    }

    /* (unscaled, or post-index) */
    if ((w & 0xbfa00000) == 0x38000000 && ((w >> 10) & 3) < 2)
    {
        int ld = (w >> 22) & 1, h = (w >> 30) & 1, post = (w >> 10) & 1;
        int64_t off = _sext(w >> 12, 9);
        const char * rt = _w(&nm, RD);

        if (post)
            snprintf(s, n, "%s%s %s, [%s], #%lld", ld ? "ldr" : "str", h ? "h" : "b", rt, _x(&nm, RN, 1),
                    (long long) off);
        else if (off == 0)
            snprintf(s, n, "%s%s %s, [%s]", ld ? "ldur" : "stur", h ? "h" : "b", rt, _x(&nm, RN, 1));
        else
            snprintf(s, n, "%s%s %s, [%s, #%lld]", ld ? "ldur" : "stur", h ? "h" : "b", rt, _x(&nm, RN, 1),
                    (long long) off);
        return 1;
    }

    if ((w & 0xbfa0ec00) == 0x38206800)
    {
        int ld = (w >> 22) & 1, h = (w >> 30) & 1;

        snprintf(s, n, "%s%s %s, [%s, %s%s]", ld ? "ldr" : "str", h ? "h" : "b", _w(&nm, RD),
                _x(&nm, RN, 1), _x(&nm, RM, 0), !((w >> 12) & 1) ? "" : h ? ", lsl #1" : ", lsl #0");
        return 1;
    }

    /* (bit 26 makes rt a d register) */
    if ((w & 0xbba00c00) == 0xb8000400)
    {
        int ld = (w >> 22) & 1;
        const char * rt = _rt(&nm, w);

        snprintf(s, n, "%s %s, [%s], #%lld", ld ? "ldr" : "str", rt, _x(&nm, RN, 1),
                (long long) _sext(w >> 12, 9));
        return 1;
    }

    if ((w & 0xbba00c00) == 0xb8000000)
    {
        int ld = (w >> 22) & 1;
        int64_t off = _sext(w >> 12, 9);
        const char * rt = _rt(&nm, w);

        if (off == 0)
            snprintf(s, n, "%s %s, [%s]", ld ? "ldur" : "stur", rt, _x(&nm, RN, 1));
        else
            snprintf(s, n, "%s %s, [%s, #%lld]", ld ? "ldur" : "stur", rt, _x(&nm, RN, 1), (long long) off);
        return 1;
    }

    if ((w & 0xbba0ec00) == 0xb8206800)
    {
        int ld = (w >> 22) & 1;
        const char * rt = _rt(&nm, w);

        snprintf(s, n, "%s %s, [%s, %s%s]", ld ? "ldr" : "str", rt, _x(&nm, RN, 1),
                _x(&nm, RM, 0), !((w >> 12) & 1) ? "" : ((w >> 30) & 1) ? ", lsl #3" : ", lsl #2");
        return 1;
    }

    /* pairs: x (opc 10, V 0), w (00, 0), q (10, 1), d (01, 1) and s (00, 1) */
    if (((w & 0xfe000000) == 0xa8000000 || (w & 0xfe000000) == 0x28000000 || (w & 0xfe000000) == 0xac000000
            || (w & 0xfe000000) == 0x6c000000 || (w & 0xfe000000) == 0x2c000000)
            && ((w >> 23) & 3) != 0)
    {
        int ld = (w >> 22) & 1, v = (w >> 26) & 1, wide = (w >> 30) != 0;
        unsigned mode = (w >> 23) & 3;     /* 1 post, 2 offset, 3 pre */
        int q = v && (w >> 30) == 2;
        int64_t off = (q ? 16 : wide ? 8 : 4) * _sext(w >> 15, 7);
        const char * op = ld ? "ldp" : "stp";
        const char * a = q ? _q(&nm, RD) : v ? _f(&nm, RD, !wide) : wide ? _x(&nm, RD, 0) : _w(&nm, RD);
        const char * b = q ? _q(&nm, RA) : v ? _f(&nm, RA, !wide) : wide ? _x(&nm, RA, 0) : _w(&nm, RA);
        const char * base = _x(&nm, RN, 1);

        if (mode == 1)
            snprintf(s, n, "%s %s, %s, [%s], #%lld", op, a, b, base, (long long) off);
        else if (mode == 3)
            snprintf(s, n, "%s %s, %s, [%s, #%lld]!", op, a, b, base, (long long) off);
        else if (off == 0)
            snprintf(s, n, "%s %s, %s, [%s]", op, a, b, base);
        else
            snprintf(s, n, "%s %s, %s, [%s, #%lld]", op, a, b, base, (long long) off);
        return 1;
    }

    /* branches */
    if ((w & 0x7c000000) == 0x14000000)
    {
        snprintf(s, n, "%s #%lld", (w >> 31) ? "bl" : "b", (long long) (4 * _sext(w, 26)));
        return 1;
    }

    if ((w & 0xff000010) == 0x54000000)
    {
        snprintf(s, n, "b.%s #%lld", _cond[w & 15], (long long) (4 * _sext(w >> 5, 19)));
        return 1;
    }

    if ((w & 0xfe000000) == 0xb4000000)
    {
        snprintf(s, n, "%s %s, #%lld", ((w >> 24) & 1) ? "cbnz" : "cbz", _x(&nm, RD, 0),
                (long long) (4 * _sext(w >> 5, 19)));
        return 1;
    }

    if ((w & 0x7e000000) == 0x36000000)
    {
        unsigned bit = ((w >> 31) << 5) | ((w >> 19) & 31);

        snprintf(s, n, "%s %s, #%u, #%lld", ((w >> 24) & 1) ? "tbnz" : "tbz",
                bit < 32 ? _w(&nm, RD) : _x(&nm, RD, 0), bit, (long long) (4 * _sext(w >> 5, 14)));
        return 1;
    }

    if ((w & 0xff9ffc1f) == 0xd61f0000 && ((w >> 21) & 3) != 3)
    {
        unsigned op = (w >> 21) & 3;

        if (op == 2 && RN == 30)
            snprintf(s, n, "ret");
        else
            snprintf(s, n, "%s %s", op == 0 ? "br" : op == 1 ? "blr" : "ret", _x(&nm, RN, 0));
        return 1;
    }

    if (w == 0xd503201f)
    {
        snprintf(s, n, "nop");
        return 1;
    }

unknown:
    snprintf(s, n, ".inst 0x%08x", (unsigned) w);
    return 0;
}

void
_slp_code_print(const void * code, size_t len, slp_arch_t arch)
{
    const unsigned char * c = code;
    char s[64];
    size_t k;

    if (arch == SLP_ARCH_X86_64)
    {
        for (k = 0; k < len; )
        {
            size_t j, m = _slp_x86_disasm(s, sizeof(s), c + k, len - k);

            flint_printf("%6wx:  ", (ulong) k);
            for (j = 0; j < 8; j++)
                flint_printf((j < m) ? "%02x" : "  ", (unsigned) c[k + FLINT_MIN(j, m - 1)]);
            flint_printf("%s  %s\n", (m > 8) ? "+" : " ", s);
            k += m;
        }
        return;
    }

    if (arch != SLP_ARCH_ARM64)
    {
        flint_printf("(no disassembler for this target)\n");
        return;
    }

    for (k = 0; k + 4 <= len; k += 4)
    {
        uint32_t w = (uint32_t) c[k] | (uint32_t) c[k + 1] << 8
                   | (uint32_t) c[k + 2] << 16 | (uint32_t) c[k + 3] << 24;

        _slp_arm64_disasm(s, sizeof(s), w);
        flint_printf("%6wx:  %08x  %s\n", (ulong) k, (unsigned) w, s);
    }
}

#undef RD
#undef RN
#undef RM
#undef RA

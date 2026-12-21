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
 * the double-precision ones, and a few besides (tbz, bics, ldr of a
 * word).  The text is LLVM's (as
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

static const char *
_d(_names * nm, unsigned r)
{
    char * s = nm->s[nm->k++ & 3];

    snprintf(s, 8, "d%u", r);
    return s;
}

#define RD (w & 31)

/* rt of a load or store: a d register if bit 26 is set */
static const char *
_rt(_names * nm, uint32_t w)
{
    return ((w >> 26) & 1) ? _d(nm, RD) : _x(nm, RD, 0);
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

    nm.k = 0;

    /* add, sub, logical (shifted register) */
    if ((w & 0x1f000000) == 0x0b000000 && (w >> 31) && !((w >> 21) & 1))
    {
        static const char * name[4] = { "add", "adds", "sub", "subs" };
        unsigned op = (w >> 29) & 3, sh = (w >> 22) & 3, am = (w >> 10) & 63;

        if (sh == 3)
            goto unknown;
        _shift_text(t, sizeof(t), sh, am);

        if ((op == 1 || op == 3) && RD == 31)
            snprintf(s, n, "%s %s, %s%s", op == 1 ? "cmn" : "cmp", _x(&nm, RN, 0), _x(&nm, RM, 0), t);
        else if (op >= 2 && RN == 31)
            snprintf(s, n, "%s %s, %s%s", op == 2 ? "neg" : "negs", _x(&nm, RD, 0), _x(&nm, RM, 0), t);
        else
            snprintf(s, n, "%s %s, %s, %s%s", name[op], _x(&nm, RD, 0), _x(&nm, RN, 0), _x(&nm, RM, 0), t);
        return 1;
    }

    if ((w & 0x1f000000) == 0x0a000000 && (w >> 31))
    {
        static const char * name[8] = { "and", "bic", "orr", "orn", "eor", "eon", "ands", "bics" };
        unsigned op = 2 * ((w >> 29) & 3) + ((w >> 21) & 1), sh = (w >> 22) & 3, am = (w >> 10) & 63;

        _shift_text(t, sizeof(t), sh, am);

        if (op == 2 && RN == 31 && sh == 0 && am == 0)
            snprintf(s, n, "mov %s, %s", _x(&nm, RD, 0), _x(&nm, RM, 0));
        else if (op == 3 && RN == 31)
            snprintf(s, n, "mvn %s, %s%s", _x(&nm, RD, 0), _x(&nm, RM, 0), t);
        else if (op == 6 && RD == 31)
            snprintf(s, n, "tst %s, %s%s", _x(&nm, RN, 0), _x(&nm, RM, 0), t);
        else
            snprintf(s, n, "%s %s, %s, %s%s", name[op], _x(&nm, RD, 0), _x(&nm, RN, 0), _x(&nm, RM, 0), t);
        return 1;
    }

    /* adc, sbc */
    if ((w & 0x9fe0fc00) == 0x9a000000)
    {
        static const char * name[4] = { "adc", "adcs", "sbc", "sbcs" };
        unsigned op = (w >> 29) & 3;

        if (op >= 2 && RN == 31)
            snprintf(s, n, "%s %s, %s", op == 2 ? "ngc" : "ngcs", _x(&nm, RD, 0), _x(&nm, RM, 0));
        else
            snprintf(s, n, "%s %s, %s, %s", name[op], _x(&nm, RD, 0), _x(&nm, RN, 0), _x(&nm, RM, 0));
        return 1;
    }

    /* two sources: divisions and variable shifts */
    if ((w & 0xffe0f000) == 0x9ac00000 || (w & 0xffe0f000) == 0x9ac02000)
    {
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
        snprintf(s, n, "%s %s, %s, %s", name, _x(&nm, RD, 0), _x(&nm, RN, 0), _x(&nm, RM, 0));
        return 1;
    }

    /* three sources */
    if ((w & 0xffe08000) == 0x9b000000 || (w & 0xffe08000) == 0x9b008000)
    {
        int sub = (w >> 15) & 1;

        if (RA == 31)
            snprintf(s, n, "%s %s, %s, %s", sub ? "mneg" : "mul", _x(&nm, RD, 0), _x(&nm, RN, 0), _x(&nm, RM, 0));
        else
            snprintf(s, n, "%s %s, %s, %s, %s", sub ? "msub" : "madd", _x(&nm, RD, 0), _x(&nm, RN, 0),
                    _x(&nm, RM, 0), _x(&nm, RA, 0));
        return 1;
    }

    if ((w & 0xffe0fc00) == 0x9bc07c00 || (w & 0xffe0fc00) == 0x9b407c00)
    {
        snprintf(s, n, "%s %s, %s, %s", ((w >> 23) & 1) ? "umulh" : "smulh",
                _x(&nm, RD, 0), _x(&nm, RN, 0), _x(&nm, RM, 0));
        return 1;
    }

    /* one source */
    if ((w & 0xfffffc00) == 0xdac01000 || (w & 0xfffffc00) == 0xdac00000)
    {
        snprintf(s, n, "%s %s, %s", ((w >> 12) & 1) ? "clz" : "rbit", _x(&nm, RD, 0), _x(&nm, RN, 0));
        return 1;
    }

    /* add, sub (immediate) */
    if ((w & 0x9f800000) == 0x91000000)
    {
        static const char * name[4] = { "add", "adds", "sub", "subs" };
        unsigned op = (w >> 29) & 3, imm = (w >> 10) & 0xfff, sh = (w >> 22) & 1;
        int flags = op & 1;

        if (sh)
            snprintf(t, sizeof(t), ", lsl #12");
        else
            t[0] = '\0';

        if (op == 0 && imm == 0 && !sh && (RD == 31 || RN == 31))
            snprintf(s, n, "mov %s, %s", _x(&nm, RD, 1), _x(&nm, RN, 1));
        else if (flags && RD == 31)
            snprintf(s, n, "%s %s, #%u%s", op == 1 ? "cmn" : "cmp", _x(&nm, RN, 1), imm, t);
        else
            snprintf(s, n, "%s %s, %s, #%u%s", name[op], _x(&nm, RD, !flags), _x(&nm, RN, 1), imm, t);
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

    /* bitfield moves */
    if ((w & 0xffc00000) == 0x93400000 || (w & 0xffc00000) == 0xd3400000)
    {
        int u = (top == 0xd3);
        unsigned r = (w >> 16) & 63, i = (w >> 10) & 63;
        const char * d = _x(&nm, RD, 0), * a = _x(&nm, RN, 0);

        if (i == 63)
            snprintf(s, n, "%s %s, %s, #%u", u ? "lsr" : "asr", d, a, r);
        else if (u && i + 1 == r)
            snprintf(s, n, "lsl %s, %s, #%u", d, a, 63 - i);
        else if (!u && r == 0 && (i == 7 || i == 15 || i == 31))
            snprintf(s, n, "%s %s, %s", i == 7 ? "sxtb" : i == 15 ? "sxth" : "sxtw", d, _w(&nm, RN));
        else if (i < r)
            snprintf(s, n, "%s %s, %s, #%u, #%u", u ? "ubfiz" : "sbfiz", d, a, 64 - r, i + 1);
        else
            snprintf(s, n, "%s %s, %s, #%u, #%u", u ? "ubfx" : "sbfx", d, a, r, i - r + 1);
        return 1;
    }

    if ((w & 0xffe00000) == 0x93c00000)
    {
        unsigned lsb = (w >> 10) & 63;

        if (RN == RM)
            snprintf(s, n, "ror %s, %s, #%u", _x(&nm, RD, 0), _x(&nm, RN, 0), lsb);
        else
            snprintf(s, n, "extr %s, %s, %s, #%u", _x(&nm, RD, 0), _x(&nm, RN, 0), _x(&nm, RM, 0), lsb);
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

    /* double precision */
    if ((w & 0xffe00c00) == 0x1e600800 && ((w >> 12) & 15) < 6)
    {
        static const char * name[6] = { "fmul", "fdiv", "fadd", "fsub", "fmax", "fmin" };

        snprintf(s, n, "%s d%u, d%u, d%u", name[(w >> 12) & 15], RD, RN, RM);
        return 1;
    }
    if ((w & 0xffc00000) == 0x1f400000)
    {
        static const char * name[4] = { "fmadd", "fmsub", "fnmadd", "fnmsub" };

        snprintf(s, n, "%s d%u, d%u, d%u, d%u", name[((w >> 20) & 2) | ((w >> 15) & 1)],
                 RD, RN, RM, RA);
        return 1;
    }
    if ((w & 0xfffe7c00) == 0x1e604000)
    {
        static const char * name[4] = { "fmov", "fabs", "fneg", "fsqrt" };

        snprintf(s, n, "%s d%u, d%u", name[(w >> 15) & 3], RD, RN);
        return 1;
    }
    if ((w & 0xffe0fc1f) == 0x1e602000)
    {
        snprintf(s, n, "fcmp d%u, d%u", RN, RM);
        return 1;
    }
    if ((w & 0xffe00c00) == 0x1e600c00)
    {
        snprintf(s, n, "fcsel d%u, d%u, d%u, %s", RD, RN, RM, _cond[(w >> 12) & 15]);
        return 1;
    }
    if ((w & 0xfffffc00) == 0x9e620000)
    {
        snprintf(s, n, "scvtf d%u, %s", RD, _x(&nm, RN, 0));
        return 1;
    }
    if ((w & 0xfffffc00) == 0x9e780000)
    {
        snprintf(s, n, "fcvtzs %s, d%u", _x(&nm, RD, 0), RN);
        return 1;
    }
    if ((w & 0xffe01fe0) == 0x1e601000)
    {
        /* VFPExpandImm */
        unsigned k = (w >> 13) & 0xff, b = (k >> 6) & 1;
        double x = (16 + (k & 15)) / 16.0;
        int e = (int) (((b ^ 1) << 2) | ((k >> 4) & 3)) - 3;

        x = (e >= 0) ? x * (double) (1 << e) : x / (double) (1 << -e);
        snprintf(s, n, "fmov d%u, #%.8f", RD, (k >> 7) ? -x : x);
        return 1;
    }
    if ((w & 0xffffffe0) == 0x2f00e400)
    {
        snprintf(s, n, "movi d%u, #0000000000000000", RD);
        return 1;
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

    /* loads and stores */
    if ((w & 0xffc00000) == 0xf9400000 || (w & 0xffc00000) == 0xf9000000
            || (w & 0xffc00000) == 0xb9400000
            || (w & 0xffc00000) == 0xfd400000 || (w & 0xffc00000) == 0xfd000000)
    {
        int ld = (w >> 22) & 1, word = (top == 0xb9);
        unsigned off = ((w >> 10) & 0xfff) * (word ? 4 : 8);
        const char * rt;

        if (top == 0xfd)
        {
            snprintf(t, sizeof(t), "d%u", RD);
            rt = t;
        }
        else
            rt = word ? _w(&nm, RD) : _x(&nm, RD, 0);

        if (off == 0)
            snprintf(s, n, "%s %s, [%s]", ld ? "ldr" : "str", rt, _x(&nm, RN, 1));
        else
            snprintf(s, n, "%s %s, [%s, #%u]", ld ? "ldr" : "str", rt, _x(&nm, RN, 1), off);
        return 1;
    }

    /* (bit 26 makes rt a d register) */
    if ((w & 0xfba00c00) == 0xf8000400)
    {
        int ld = (w >> 22) & 1;
        const char * rt = _rt(&nm, w);

        snprintf(s, n, "%s %s, [%s], #%lld", ld ? "ldr" : "str", rt, _x(&nm, RN, 1),
                (long long) _sext(w >> 12, 9));
        return 1;
    }

    if ((w & 0xfba00c00) == 0xf8000000)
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

    if ((w & 0xfba0ec00) == 0xf8206800)
    {
        int ld = (w >> 22) & 1;
        const char * rt = _rt(&nm, w);

        snprintf(s, n, "%s %s, [%s, %s%s]", ld ? "ldr" : "str", rt, _x(&nm, RN, 1),
                _x(&nm, RM, 0), ((w >> 12) & 1) ? ", lsl #3" : "");
        return 1;
    }

    if (((w & 0xfe000000) == 0xa8000000 || (w & 0xfe000000) == 0x6c000000) && ((w >> 23) & 3) != 0)
    {
        int ld = (w >> 22) & 1, d = (top >> 2) == 0x1b;
        unsigned mode = (w >> 23) & 3;     /* 1 post, 2 offset, 3 pre */
        int64_t off = 8 * _sext(w >> 15, 7);
        const char * op = ld ? "ldp" : "stp";
        const char * a = d ? _d(&nm, RD) : _x(&nm, RD, 0), * b = d ? _d(&nm, RA) : _x(&nm, RA, 0);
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

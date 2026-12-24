/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "test_helpers.h"
#include "ulong_extras.h"
#include "gr.h"
#include "slp.h"
#include "../jit.h"
#include "../x86.h"
#include "longlong.h"

#if defined(__x86_64__) || defined(_M_X64)
# define _X86_HOST 1
#endif

typedef void (* _x86_boxed_fn)(uint64_t *, void * const *);

/* MIR, as isel makes it ******************************************************/

static uint32_t
_xg(slp_mir_ptr m)
{
    return _slp_mir_vreg(m, SLP_RC_GPR);
}

/* a GPR already in register r */
static uint32_t
_xp(slp_mir_ptr m, unsigned r)
{
    uint32_t v = _xg(m);

    m->vreg[v].reg = r;
    return v;
}

static uint32_t
_xf(slp_mir_ptr m)
{
    return _slp_mir_vreg(m, SLP_RC_FLAGS);
}

#define OPS(...) ((const uint32_t []) { __VA_ARGS__ })

static slp_mins_ptr
_xop(slp_mir_ptr m, unsigned op, slong nr_def, slong nr_use, const uint32_t * o)
{
    return _slp_mir_add(m, op, nr_def, nr_use, o);
}

/* a copy of v, in register r unless it is SLP_NOREG */
static uint32_t
_xcp(slp_mir_ptr m, uint32_t v, unsigned r)
{
    uint32_t w = (r == SLP_NOREG) ? _xg(m) : _xp(m, r);

    _xop(m, SLP_MIR_COPY, 1, 1, OPS(w, v));
    return w;
}

/* d = op a, b, ... (tied: a through a copy); with flags f if f != NULL */
static uint32_t
_xbin(slp_mir_ptr m, unsigned op, uint32_t a, uint32_t b, uint32_t * f, uint32_t fin)
{
    uint32_t t = _xcp(m, a, SLP_NOREG), d = _xg(m), o[5];
    slong nd = 0, nu = 0;

    o[nd++] = d;
    if (f != NULL)
        o[nd++] = *f = _xf(m);
    o[nd + nu++] = t;
    if (b != SLP_NONE)
        o[nd + nu++] = b;
    if (fin != SLP_NONE)
        o[nd + nu++] = fin;
    _xop(m, op, nd, nu, o);
    return d;
}

/* The arguments 0 to 7 of the native entry, as isel takes them: 0 to 5
 * from their registers, copied out at once, and 6 and 7 from the stack. */
static void
_xargs(slp_mir_ptr m, uint32_t * x)
{
    uint32_t o[12];
    slong k;

    for (k = 0; k < 8; k++)
    {
        uint32_t v = (k < 6) ? _xp(m, _slp_x86_arg_reg(k)) : _xg(m);

        _xop(m, SLP_MIR_ARG, 1, 0, OPS(v))->imm = (k < 6) ? k : 64 + (k - 6);
        if (k < 6)
        {
            o[6 + k] = v;
            o[k] = x[k] = _xg(m);
        }
        else
            x[k] = v;
    }
    _xop(m, SLP_MIR_COPY, 6, 6, o);
}

/* Emits m as the native entry, then the boxed entry for p, checks that the
 * disassembler reads every instruction, and on x86 hosts sets f to it.
 * Returns 1, or 0 (after printing why) if that fails. */
static int
_xcode(slp_code_t f, const slp_mir_struct * m, const slp_t p, slp_arena_ptr a)
{
    slp_buf_struct b = { NULL, 0, 0 };
    size_t boxed, at;
    char s[128];

    _slp_arena_reset(a);
    _slp_x86_emit(&b, m, a);
    boxed = _slp_x86_boxed(&b, p, 0);

    for (at = 0; at < b.len; )
    {
        size_t len = _slp_x86_disasm(s, sizeof(s), b.data + at, b.len - at);

        if (s[0] == '.')
        {
            _slp_mir_print(m);
            _slp_code_print(b.data, b.len, SLP_ARCH_X86_64);
            flint_printf("not an instruction of the encoder at %wu\n", (ulong) at);
            flint_free(b.data);
            return 0;
        }
        at += len;
    }

#ifdef _X86_HOST
    if (_slp_code_set(f, b.data, b.len, (slong) boxed) != SLP_SUCCESS)
    {
        flint_printf("cannot set code\n");
        flint_free(b.data);
        return 0;
    }
#else
    (void) f;
    (void) boxed;
#endif
    flint_free(b.data);
    return 1;
}

/* Reference *****************************************************************/

#ifdef _X86_HOST

/* Condition cc after an op with result r, carry cf and overflow of. */
static int
_xcond(int cc, uint64_t r, int cf, int of)
{
    int zf = (r == 0), sf = (int) (r >> 63), pf = 1, t;
    unsigned k;

    for (k = 0; k < 8; k++)
        pf ^= (r >> k) & 1;

    switch (cc >> 1)
    {
        case 0: t = of; break;
        case 1: t = cf; break;
        case 2: t = zf; break;
        case 3: t = cf | zf; break;
        case 4: t = sf; break;
        case 5: t = pf; break;
        case 6: t = (sf != of); break;
        default: t = zf | (sf != of);
    }
    return t ^ (cc & 1);
}

/* cc after cmp a, b */
static int
_xcmp(int cc, uint64_t a, uint64_t b)
{
    uint64_t r = a - b;

    return _xcond(cc, r, a < b, (int) (((a ^ b) & (a ^ r)) >> 63));
}

static int
_xclz(uint64_t a)
{
    int k = 0;

    if (a == 0)
        return 64;
    while (!(a >> 63))
    {
        a <<= 1;
        k++;
    }
    return k;
}

static int
_xctz(uint64_t a)
{
    int k = 0;

    if (a == 0)
        return 64;
    while (!(a & 1))
    {
        a >>= 1;
        k++;
    }
    return k;
}

#endif

/* Cases *********************************************************************/

enum
{
    C_ADD, C_SUB, C_AND, C_OR, C_XOR, C_IMUL,
    C_ADDS, C_SUBS, C_ANDS, C_ADC, C_SBB,
    C_CMP, C_TEST,
    C_ADDI, C_SUBI, C_ANDI, C_ORI, C_XORI, C_ADDSI, C_SUBSI, C_CMPI, C_TESTI, C_IMULI,
    C_SHLI, C_SHRI, C_SARI, C_SHL, C_SHR, C_SAR, C_SHLDI, C_SHRDI,
    C_NEG, C_NOT, C_NEGS,
    C_MUL, C_DIV, C_IDIV,
    C_LZCNT, C_TZCNT, C_BSR, C_BSF, C_POPCNT,
    C_MULX, C_SHLX, C_SHRX, C_SARX, C_ANDN,
    C_MOVI, C_LEA, C_LEAX, C_LEAS, C_CMOV,
    C_LOOP, C_DECS, C_ARGS, C_SPILL, C_ADX, C_JRCX,
    C_END
};

/* Appends to m (with arguments x) the code of case c, with condition cc
 * and immediate imm, and returns the two words to return in r. */
static void
_xbuild(slp_mir_ptr m, const uint32_t * x, int c, int cc, int64_t imm, uint32_t * r)
{
    static const unsigned bin[] = { X86M_ADD, X86M_SUB, X86M_AND, X86M_OR, X86M_XOR, X86M_IMUL };
    static const unsigned bini[] = { X86M_ADDI, X86M_SUBI, X86M_ANDI, X86M_ORI, X86M_XORI };
    uint32_t a = x[0], b = x[1], cv = x[2], f, g, t, u;

    r[0] = r[1] = a;

    switch (c)
    {
        case C_ADD: case C_SUB: case C_AND: case C_OR: case C_XOR: case C_IMUL:
            r[0] = _xbin(m, bin[c - C_ADD], a, b, NULL, SLP_NONE);
            break;
        case C_ADDS: case C_SUBS: case C_ANDS:
            r[0] = _xbin(m, (c == C_ADDS) ? X86M_ADDS : (c == C_SUBS) ? X86M_SUBS : X86M_ANDS,
                    a, b, &f, SLP_NONE);
            r[1] = _xg(m);
            _xop(m, X86M_SETCC, 1, 1, OPS(r[1], f))->cc = cc;
            break;
        case C_ADC: case C_SBB:
            /* CF = (c != 0), then adc without flags and adcs */
            _xbin(m, X86M_NEGS, cv, SLP_NONE, &f, SLP_NONE);
            r[0] = _xbin(m, (c == C_ADC) ? X86M_ADC : X86M_SBB, a, b, NULL, f);
            _xbin(m, X86M_NEGS, cv, SLP_NONE, &f, SLP_NONE);
            t = _xbin(m, (c == C_ADC) ? X86M_ADCS : X86M_SBBS, a, b, &g, f);
            r[1] = _xg(m);
            _xop(m, X86M_SETCC, 1, 1, OPS(r[1], g))->cc = cc;
            r[0] = _xbin(m, X86M_XOR, r[0], t, NULL, SLP_NONE);
            break;
        case C_CMP: case C_TEST:
            f = _xf(m);
            _xop(m, (c == C_CMP) ? X86M_CMP : X86M_TEST, 1, 2, OPS(f, a, b));
            r[0] = _xg(m);
            _xop(m, X86M_SETCC, 1, 1, OPS(r[0], f))->cc = cc;
            break;
        case C_ADDI: case C_SUBI: case C_ANDI: case C_ORI: case C_XORI:
            t = _xcp(m, a, SLP_NOREG);
            r[0] = _xg(m);
            _xop(m, bini[c - C_ADDI], 1, 1, OPS(r[0], t))->imm = imm;
            break;
        case C_ADDSI: case C_SUBSI:
            t = _xcp(m, a, SLP_NOREG);
            r[0] = _xg(m);
            f = _xf(m);
            _xop(m, (c == C_ADDSI) ? X86M_ADDSI : X86M_SUBSI, 2, 1, OPS(r[0], f, t))->imm = imm;
            r[1] = _xg(m);
            _xop(m, X86M_SETCC, 1, 1, OPS(r[1], f))->cc = cc;
            break;
        case C_CMPI: case C_TESTI:
            f = _xf(m);
            _xop(m, (c == C_CMPI) ? X86M_CMPI : X86M_TESTI, 1, 1, OPS(f, a))->imm = imm;
            r[0] = _xg(m);
            _xop(m, X86M_SETCC, 1, 1, OPS(r[0], f))->cc = cc;
            break;
        case C_IMULI:
            r[0] = _xg(m);
            _xop(m, X86M_IMULI, 1, 1, OPS(r[0], a))->imm = imm;
            break;
        case C_SHLI: case C_SHRI: case C_SARI:
            t = _xcp(m, a, SLP_NOREG);
            r[0] = _xg(m);
            _xop(m, (c == C_SHLI) ? X86M_SHLI : (c == C_SHRI) ? X86M_SHRI : X86M_SARI,
                    1, 1, OPS(r[0], t))->imm = imm;
            break;
        case C_SHL: case C_SHR: case C_SAR:
            t = _xcp(m, a, SLP_NOREG);
            u = _xcp(m, b, X86_RCX);
            r[0] = _xg(m);
            _xop(m, (c == C_SHL) ? X86M_SHL : (c == C_SHR) ? X86M_SHR : X86M_SAR,
                    1, 2, OPS(r[0], t, u));
            break;
        case C_SHLDI: case C_SHRDI:
            t = _xcp(m, a, SLP_NOREG);
            r[0] = _xg(m);
            _xop(m, (c == C_SHLDI) ? X86M_SHLDI : X86M_SHRDI, 1, 2, OPS(r[0], t, b))->imm = imm;
            break;
        case C_NEG: case C_NOT:
            r[0] = _xbin(m, (c == C_NEG) ? X86M_NEG : X86M_NOT, a, SLP_NONE, NULL, SLP_NONE);
            break;
        case C_NEGS:
            r[0] = _xbin(m, X86M_NEGS, a, SLP_NONE, &f, SLP_NONE);
            r[1] = _xg(m);
            _xop(m, X86M_SETCC, 1, 1, OPS(r[1], f))->cc = cc;
            break;
        case C_MUL:
            t = _xcp(m, a, X86_RAX);
            u = _xp(m, X86_RAX);
            g = _xp(m, X86_RDX);
            _xop(m, X86M_MUL, 2, 2, OPS(u, g, t, b));
            r[0] = _xcp(m, u, SLP_NOREG);
            r[1] = _xcp(m, g, SLP_NOREG);
            break;
        case C_DIV: case C_IDIV:
            t = _xcp(m, a, X86_RAX);
            if (c == C_DIV)
                g = _xcp(m, cv, X86_RDX);
            else
            {
                g = _xp(m, X86_RDX);
                _xop(m, X86M_CQO, 1, 1, OPS(g, t));
            }
            {
                uint32_t q = _xp(m, X86_RAX), rr = _xp(m, X86_RDX);

                _xop(m, (c == C_DIV) ? X86M_DIV : X86M_IDIV, 2, 3, OPS(q, rr, t, g, b));
                r[0] = _xcp(m, q, SLP_NOREG);
                r[1] = _xcp(m, rr, SLP_NOREG);
            }
            break;
        case C_LZCNT: case C_TZCNT: case C_BSR: case C_BSF: case C_POPCNT:
            r[0] = _xg(m);
            _xop(m, (c == C_LZCNT) ? X86M_LZCNT : (c == C_TZCNT) ? X86M_TZCNT
                        : (c == C_POPCNT) ? X86M_POPCNT : (c == C_BSF) ? X86M_BSF : X86M_BSR,
                    1, 1, OPS(r[0], a));
            break;
        case C_MULX:
            t = _xcp(m, a, X86_RDX);
            u = _xg(m);
            g = _xg(m);
            _xop(m, X86M_MULX, 2, 2, OPS(u, g, t, b));
            r[0] = g;
            r[1] = u;
            break;
        case C_SHLX: case C_SHRX: case C_SARX:
            r[0] = _xg(m);
            _xop(m, (c == C_SHLX) ? X86M_SHLX : (c == C_SHRX) ? X86M_SHRX : X86M_SARX,
                    1, 2, OPS(r[0], a, b));
            break;
        case C_ANDN:
            r[0] = _xg(m);
            _xop(m, X86M_ANDN, 1, 2, OPS(r[0], a, b));
            break;
        case C_MOVI:
            r[0] = _xg(m);
            _xop(m, X86M_MOVI, 1, 0, OPS(r[0]))->imm = imm;
            break;
        case C_LEA:
            r[0] = _xg(m);
            _xop(m, X86M_LEA, 1, 1, OPS(r[0], a))->imm = imm;
            break;
        case C_LEAX:
            r[0] = _xg(m);
            _xop(m, X86M_LEAX, 1, 2, OPS(r[0], a, b))->imm = imm;
            m->ins[m->nr_ins - 1].aux = cc & 3;
            break;
        case C_LEAS:
            r[0] = _xg(m);
            _xop(m, X86M_LEAS, 1, 1, OPS(r[0], a))->imm = imm;
            m->ins[m->nr_ins - 1].aux = cc & 3;
            break;
        case C_CMOV:
            f = _xf(m);
            _xop(m, X86M_CMP, 1, 2, OPS(f, a, b));
            t = _xcp(m, cv, SLP_NOREG);
            r[0] = _xg(m);
            _xop(m, X86M_CMOV, 1, 3, OPS(r[0], t, b, f))->cc = cc;
            break;
        case C_LOOP:
        {
            /* s = c; i = a & 15; while (i != 0) { s = s * 3 + b; i--; },
               with the test at the end */
            uint32_t s, i, l0 = _slp_mir_label(m), l1 = _slp_mir_label(m);

            s = _xcp(m, cv, SLP_NOREG);
            i = _xcp(m, a, SLP_NOREG);
            _xop(m, X86M_ANDI, 1, 1, OPS(i, i))->imm = 15;
            _xop(m, X86M_JMP, 0, 0, NULL)->aux = l1;
            _xop(m, SLP_MIR_LABEL, 0, 0, NULL)->aux = l0;
            t = _xg(m);
            _xop(m, X86M_IMULI, 1, 1, OPS(t, s))->imm = 3;
            _xop(m, X86M_ADD, 1, 2, OPS(t, t, b));
            _xop(m, SLP_MIR_COPY, 1, 1, OPS(s, t));
            _xop(m, X86M_SUBI, 1, 1, OPS(i, i))->imm = 1;
            _xop(m, SLP_MIR_LABEL, 0, 0, NULL)->aux = l1;
            f = _xf(m);
            _xop(m, X86M_TEST, 1, 2, OPS(f, i, i));
            _xop(m, X86M_JCC, 0, 1, OPS(f))->cc = X86_NE;
            m->ins[m->nr_ins - 1].aux = l0;
            r[0] = s;
            r[1] = i;
            break;
        }
        case C_DECS:
        {
            /* s = a; CF = b < c; repeat (a & 7) + 1 times: s = s + b + CF
               (setting CF), counted down by dec, which leaves CF */
            uint32_t s, i, fc, l0 = _slp_mir_label(m);

            i = _xcp(m, a, SLP_NOREG);
            _xop(m, X86M_ANDI, 1, 1, OPS(i, i))->imm = 7;
            _xop(m, X86M_ADDI, 1, 1, OPS(i, i))->imm = 1;
            s = _xcp(m, a, SLP_NOREG);
            fc = _xf(m);
            m->vreg[fc].cc = X86_B;
            _xop(m, X86M_CMP, 1, 2, OPS(fc, b, cv));
            _xop(m, SLP_MIR_LABEL, 0, 0, NULL)->aux = l0;
            g = _xf(m);
            m->vreg[g].cc = X86_B;
            _xop(m, X86M_ADCS, 2, 3, OPS(s, g, s, b, fc));
            _xop(m, SLP_MIR_COPY, 1, 1, OPS(fc, g));
            f = _xf(m);
            m->vreg[f].cc = X86_NE;
            _xop(m, X86M_DECS, 2, 1, OPS(i, f, i));
            _xop(m, X86M_JCC, 0, 1, OPS(f))->cc = X86_NE;
            m->ins[m->nr_ins - 1].aux = l0;
            r[0] = s;
            r[1] = _xg(m);
            _xop(m, X86M_SETCC, 1, 1, OPS(r[1], fc))->cc = X86_B;
            break;
        }
        case C_ADX:
        {
            /* a chain in CF and one in OF, interleaved: s1 = a + b, s2 = b
               + c, s3 = s1 + c + CF, s4 = s2 + a + OF, by adcx, adox and an
               adcs (made adcx, as OF is live); with imm odd, a cmp between
               moves both carries */
            uint32_t z, fo, fc, s1, c1, s2, o1, s3, c2, s4, o2, g1, g2;

            z = _xg(m);
            _xop(m, X86M_MOVI, 1, 0, OPS(z))->imm = 0;
            fo = _xf(m);
            m->vreg[fo].cc = X86_O;
            _xop(m, X86M_TEST, 1, 2, OPS(fo, z, z));
            fc = _xf(m);
            m->vreg[fc].cc = X86_B;
            _xop(m, X86M_CLC, 1, 0, OPS(fc));
            t = _xcp(m, a, SLP_NOREG);
            s1 = _xg(m);
            c1 = _xf(m);
            m->vreg[c1].cc = X86_B;
            _xop(m, X86M_ADCX, 2, 3, OPS(s1, c1, t, b, fc));
            t = _xcp(m, b, SLP_NOREG);
            s2 = _xg(m);
            o1 = _xf(m);
            m->vreg[o1].cc = X86_O;
            _xop(m, X86M_ADOX, 2, 3, OPS(s2, o1, t, cv, fo));
            if (imm & 1)
            {
                f = _xf(m);
                _xop(m, X86M_CMP, 1, 2, OPS(f, a, b));
            }
            t = _xcp(m, s1, SLP_NOREG);
            s3 = _xg(m);
            c2 = _xf(m);
            m->vreg[c2].cc = X86_B;
            _xop(m, X86M_ADCS, 2, 3, OPS(s3, c2, t, cv, c1));
            t = _xcp(m, s2, SLP_NOREG);
            s4 = _xg(m);
            o2 = _xf(m);
            m->vreg[o2].cc = X86_O;
            _xop(m, X86M_ADOX, 2, 3, OPS(s4, o2, t, a, o1));
            g1 = _xg(m);
            _xop(m, X86M_SETCC, 1, 1, OPS(g1, c2))->cc = X86_B;
            g2 = _xg(m);
            _xop(m, X86M_SETCC, 1, 1, OPS(g2, o2))->cc = X86_O;
            r[1] = _xg(m);
            _xop(m, X86M_LEAX, 1, 2, OPS(r[1], g1, g2))->aux = 1;
            r[0] = _xbin(m, X86M_XOR, s3, s4, NULL, SLP_NONE);
            break;
        }
        case C_JRCX:
        {
            /* s = a; OF = 0; repeat (a & 7) + 1 times: s = s + b + OF
               (setting OF), counted down by lea and jrcxz, which leave OF */
            uint32_t s, i, z, fo, l0 = _slp_mir_label(m);

            i = _xcp(m, a, SLP_NOREG);
            _xop(m, X86M_ANDI, 1, 1, OPS(i, i))->imm = 7;
            _xop(m, X86M_ADDI, 1, 1, OPS(i, i))->imm = 1;
            s = _xcp(m, a, SLP_NOREG);
            z = _xg(m);
            _xop(m, X86M_MOVI, 1, 0, OPS(z))->imm = 0;
            fo = _xf(m);
            m->vreg[fo].cc = X86_O;
            _xop(m, X86M_TEST, 1, 2, OPS(fo, z, z));
            _xop(m, SLP_MIR_LABEL, 0, 0, NULL)->aux = l0;
            g = _xf(m);
            m->vreg[g].cc = X86_O;
            _xop(m, X86M_ADOX, 2, 3, OPS(s, g, s, b, fo));
            _xop(m, SLP_MIR_COPY, 1, 1, OPS(fo, g));
            t = _xp(m, X86_RCX);
            _xop(m, X86M_LEA, 1, 1, OPS(t, i))->imm = -1;
            _xop(m, SLP_MIR_COPY, 1, 1, OPS(i, t));
            _xop(m, X86M_JRCXNZ, 0, 1, OPS(t))->aux = l0;
            r[0] = s;
            r[1] = _xg(m);
            _xop(m, X86M_SETCC, 1, 1, OPS(r[1], fo))->cc = X86_O;
            break;
        }
        case C_ARGS:
        {
            /* t = 3 t ^ x[k], over all eight */
            slong k;

            t = x[0];
            for (k = 1; k < 8; k++)
            {
                u = _xg(m);
                _xop(m, X86M_IMULI, 1, 1, OPS(u, t))->imm = 3;
                t = _xbin(m, X86M_XOR, u, x[k], NULL, SLP_NONE);
            }
            r[0] = t;
            r[1] = x[7];
            break;
        }
        case C_SPILL:
        {
            /* v[k] = a + (k + 1) b, all live at once, then combined as t =
               3 t ^ v[k]: more than there are registers */
            uint32_t v[24];
            slong k;

            for (k = 0; k < 24; k++)
            {
                u = _xg(m);
                _xop(m, X86M_IMULI, 1, 1, OPS(u, b))->imm = k + 1;
                v[k] = _xbin(m, X86M_ADD, u, a, NULL, SLP_NONE);
            }
            t = v[23];
            for (k = 22; k >= 0; k--)
            {
                u = _xg(m);
                _xop(m, X86M_IMULI, 1, 1, OPS(u, t))->imm = 3;
                t = _xbin(m, X86M_XOR, u, v[k], NULL, SLP_NONE);
            }
            r[0] = t;
            r[1] = v[0];
            break;
        }
        default:
            FLINT_UNREACHABLE;
    }
}

/* the features a case needs */
static uint64_t
_xneeds(int c)
{
    switch (c)
    {
        case C_LZCNT: return SLP_X86_LZCNT;
        case C_POPCNT: return SLP_X86_POPCNT;
        case C_TZCNT: case C_ANDN: return SLP_X86_BMI1;
        case C_MULX: case C_SHLX: case C_SHRX: case C_SARX: return SLP_X86_BMI2;
        case C_ADX: case C_JRCX: return SLP_X86_ADX;
        default: return 0;
    }
}

#ifdef _X86_HOST

/* Makes the arguments x of case c valid (shift counts, divisors). */
static void
_xinputs(uint64_t * x, int c, flint_rand_t state)
{
    switch (c)
    {
        case C_ADC: case C_SBB:
            x[2] = n_randint(state, 2);
            break;
        case C_DIV:
            if (x[1] == 0)
                x[1] = 1;
            x[2] %= x[1];
            break;
        case C_IDIV:
            if (x[1] == 0 || (x[1] == UWORD_MAX && x[0] == UWORD(1) << 63))
                x[1] = 3;
            break;
        case C_BSR: case C_BSF:
            x[0] |= UWORD(1) << n_randint(state, 64);
            break;
        default:
            break;
    }
}

/* The words case c returns for arguments x. */
static void
_xref(uint64_t * r, const uint64_t * x, int c, int cc, int64_t imm)
{
    uint64_t a = x[0], b = x[1], cv = x[2], s, t;
    uint64_t i = (uint64_t) imm;
    int k;

    r[0] = r[1] = a;

    switch (c)
    {
        case C_ADD: r[0] = a + b; break;
        case C_SUB: r[0] = a - b; break;
        case C_AND: r[0] = a & b; break;
        case C_OR: r[0] = a | b; break;
        case C_XOR: r[0] = a ^ b; break;
        case C_IMUL: r[0] = a * b; break;
        case C_ADDS:
            r[0] = a + b;
            r[1] = _xcond(cc, r[0], r[0] < a, (int) ((~(a ^ b) & (a ^ r[0])) >> 63));
            break;
        case C_SUBS:
            r[0] = a - b;
            r[1] = _xcmp(cc, a, b);
            break;
        case C_ANDS:
            r[0] = a & b;
            r[1] = _xcond(cc, r[0], 0, 0);
            break;
        case C_ADC:
            s = a + b + cv;
            r[0] = s ^ s;
            r[1] = _xcond(cc, s, (s < a) || (s == a && cv),
                    (int) ((~(a ^ b) & (a ^ s)) >> 63));
            break;
        case C_SBB:
            s = a - b - cv;
            r[0] = s ^ s;
            r[1] = _xcond(cc, s, (a < b) || (a == b && cv),
                    (int) (((a ^ b) & (a ^ s)) >> 63));
            break;
        case C_CMP: r[0] = _xcmp(cc, a, b); break;
        case C_TEST: r[0] = _xcond(cc, a & b, 0, 0); break;
        case C_ADDI: r[0] = a + i; break;
        case C_SUBI: r[0] = a - i; break;
        case C_ANDI: r[0] = a & i; break;
        case C_ORI: r[0] = a | i; break;
        case C_XORI: r[0] = a ^ i; break;
        case C_ADDSI:
            r[0] = a + i;
            r[1] = _xcond(cc, r[0], r[0] < a, (int) ((~(a ^ i) & (a ^ r[0])) >> 63));
            break;
        case C_SUBSI:
            r[0] = a - i;
            r[1] = _xcmp(cc, a, i);
            break;
        case C_CMPI: r[0] = _xcmp(cc, a, i); break;
        case C_TESTI: r[0] = _xcond(cc, a & i, 0, 0); break;
        case C_IMULI: r[0] = a * i; break;
        case C_SHLI: r[0] = a << imm; break;
        case C_SHRI: r[0] = a >> imm; break;
        case C_SARI: r[0] = (imm == 0) ? a : (uint64_t) ((int64_t) a >> imm); break;
        case C_SHL: case C_SHLX: r[0] = a << (b & 63); break;
        case C_SHR: case C_SHRX: r[0] = a >> (b & 63); break;
        case C_SAR: case C_SARX: r[0] = (uint64_t) ((int64_t) a >> (b & 63)); break;
        case C_SHLDI: r[0] = (imm == 0) ? a : (a << imm) | (b >> (64 - imm)); break;
        case C_SHRDI: r[0] = (imm == 0) ? a : (a >> imm) | (b << (64 - imm)); break;
        case C_NEG: r[0] = -a; break;
        case C_NOT: r[0] = ~a; break;
        case C_NEGS:
            r[0] = -a;
            r[1] = _xcond(cc, r[0], a != 0, a == UWORD(1) << 63);
            break;
        case C_MUL: umul_ppmm(r[1], r[0], a, b); break;
        case C_DIV: udiv_qrnnd(r[0], r[1], cv, a, b); break;
        case C_IDIV:
            r[0] = (uint64_t) ((int64_t) a / (int64_t) b);
            r[1] = (uint64_t) ((int64_t) a % (int64_t) b);
            break;
        case C_LZCNT: r[0] = _xclz(a); break;
        case C_TZCNT: r[0] = _xctz(a); break;
        case C_BSR: r[0] = 63 - _xclz(a); break;
        case C_BSF: r[0] = _xctz(a); break;
        case C_POPCNT:
            for (r[0] = 0; a != 0; a &= a - 1)
                r[0]++;
            break;
        case C_MULX: umul_ppmm(r[1], r[0], a, b); break;
        case C_ANDN: r[0] = ~a & b; break;
        case C_MOVI: r[0] = i; break;
        case C_LEA: r[0] = a + i; break;
        case C_LEAX: r[0] = a + (b << (cc & 3)) + i; break;
        case C_LEAS: r[0] = (a << (cc & 3)) + i; break;
        case C_CMOV: r[0] = _xcmp(cc, a, b) ? b : cv; break;
        case C_LOOP:
            s = cv;
            for (t = a & 15; t != 0; t--)
                s = 3 * s + b;
            r[0] = s;
            r[1] = 0;
            break;
        case C_ADX:
        {
            uint64_t s1 = a + b, c1 = (s1 < a), s2 = b + cv, o1 = (s2 < b);
            uint64_t s3 = s1 + cv + c1, c2 = (s3 < s1) || (s3 == s1 && c1);
            uint64_t s4 = s2 + a + o1, o2 = (s4 < s2) || (s4 == s2 && o1);

            r[0] = s3 ^ s4;
            r[1] = c2 + 2 * o2;
            break;
        }
        case C_JRCX:
        {
            uint64_t s = a, of = 0, sum;

            for (t = (a & 7) + 1; t != 0; t--)
            {
                sum = s + b + of;
                of = (sum < s) || (sum == s && of);
                s = sum;
            }
            r[0] = s;
            r[1] = of;
            break;
        }
        case C_DECS:
        {
            uint64_t s = a, cf = (b < cv), sum;

            for (t = (a & 7) + 1; t != 0; t--)
            {
                sum = s + b + cf;
                cf = (sum < s) || (sum == s && cf);
                s = sum;
            }
            r[0] = s;
            r[1] = cf;
            break;
        }
        case C_ARGS:
            t = x[0];
            for (k = 1; k < 8; k++)
                t = 3 * t ^ x[k];
            r[0] = t;
            r[1] = x[7];
            break;
        case C_SPILL:
            t = a + 24 * b;
            for (k = 22; k >= 0; k--)
                t = 3 * t ^ (a + (k + 1) * b);
            r[0] = t;
            r[1] = a + b;
            break;
        default:
            FLINT_UNREACHABLE;
    }
}

#endif

/* An immediate for case c. */
static int64_t
_ximm(int c, flint_rand_t state)
{
    switch (c)
    {
        case C_SHLI: case C_SHRI: case C_SARI: case C_SHLDI: case C_SHRDI:
            return n_randint(state, 64);
        case C_MOVI:
            switch (n_randint(state, 4))
            {
                case 0: return n_randint(state, 256);
                case 1: return (int64_t) (int32_t) n_randtest(state);
                case 2: return (int64_t) (uint32_t) n_randtest(state);
                default: return (int64_t) n_randtest(state);
            }
        default:
            return (n_randint(state, 2)) ? (int64_t) n_randint(state, 256) - 128
                                         : (int64_t) (int32_t) n_randtest(state);
    }
}

/* Parallel copies ***********************************************************/

/* The twelve locations of the copy tests: registers, or slot l. */
static const uint8_t _xloc[12] = {
    X86_RSI, X86_RDX, X86_RCX, X86_R8, X86_R9, X86_R10, X86_R11,
    X86_RAX, X86_RBX, X86_RBP, X86_R12, X86_R13
};

/* Random moves of x1, ..., x7 (in locations 0 to 6) to distinct locations
 * of the twelve, each register or slot at random (if slots), all at once,
 * with flags made before and read after; each location then stored to
 * out (argument 0), and the flags (a setcc) after them. */
static void
_xcopy_case(slp_mir_ptr m, flint_rand_t state, int slots, unsigned * dst, unsigned * src,
        slong * nr)
{
    uint32_t arg[8], loc[12], opnd[24], f, g;
    int slot[12];
    slong n, k, j;

    n = 1 + n_randint(state, 12);
    for (k = 0; k < 12; k++)
    {
        dst[k] = k;
        slot[k] = slots && n_randint(state, 2);
    }
    for (k = 0; k < n; k++)
    {
        unsigned t;

        j = k + n_randint(state, 12 - k);
        t = dst[k]; dst[k] = dst[j]; dst[j] = t;
        /* mostly from where some other move goes, for cycles */
        src[k] = (n_randint(state, 2) && dst[k] < 7) ? dst[k] : n_randint(state, 7);
    }
    if (n_randint(state, 2))
    {
        /* a permutation of some of x1, ..., x7 */
        n = 1 + n_randint(state, 7);
        for (k = 0; k < 7; k++)
            dst[k] = src[k] = k;
        for (k = 0; k < 7; k++)
        {
            unsigned t;

            j = k + n_randint(state, 7 - k);
            t = src[k]; src[k] = src[j]; src[j] = t;
        }
    }
    *nr = n;

    _slp_mir_reset(m, SLP_ARCH_X86_64);
    m->nr_slot = 12;

    /* the arguments: out in rdi, x1 to x5 in their registers, x6 and x7
       loaded into r14 and r15 */
    for (k = 0; k < 8; k++)
    {
        arg[k] = _xp(m, (k < 6) ? _slp_x86_arg_reg(k) : (k == 6) ? X86_R14 : X86_R15);
        _xop(m, SLP_MIR_ARG, 1, 0, OPS(arg[k]))->imm = (k < 6) ? k : 64 + (k - 6);
    }

    /* x1, ..., x7 to locations 0 to 6 */
    for (k = 0; k < 7; k++)
    {
        opnd[k] = loc[k] = _xp(m, _xloc[k]);
        if (slot[k])
            m->vreg[loc[k]].spill = k;
        opnd[7 + k] = arg[k + 1];
    }
    _xop(m, SLP_MIR_COPY, 7, 7, opnd);

    /* flags, live across the copy: x1 < x2 */
    f = _xf(m);
    _xop(m, X86M_CMP, 1, 2, OPS(f, arg[1], arg[2]));

    for (k = 0; k < n; k++)
    {
        opnd[k] = _xp(m, _xloc[dst[k]]);
        if (slot[dst[k]])
            m->vreg[opnd[k]].spill = dst[k];
        opnd[n + k] = loc[src[k]];
    }
    _xop(m, SLP_MIR_COPY, n, n, opnd);

    g = _xp(m, X86_R14);
    _xop(m, X86M_SETCC, 1, 1, OPS(g, f))->cc = X86_B;
    _xop(m, X86M_STORE, 0, 2, OPS(g, arg[0]))->imm = 8 * n;

    for (k = 0; k < n; k++)
    {
        uint32_t v = opnd[k];

        if (m->vreg[v].spill != SLP_NONE)
        {
            uint32_t w = _xp(m, X86_R15);

            _xop(m, SLP_MIR_RELOAD, 1, 0, OPS(w))->imm = m->vreg[v].spill;
            v = w;
        }
        _xop(m, X86M_STORE, 0, 2, OPS(v, arg[0]))->imm = 8 * k;
    }
    _xop(m, SLP_MIR_RET, 0, 0, NULL);
}

TEST_FUNCTION_START(slp_mir_x86, state)
{
    slp_mir_struct m;
    slp_arena_struct a;
    slp_target_t host;
    gr_ctx_t ctx;
    slp_t p, q;
    slp_code_t f;
    slong k, iter, nr_case[C_END];

    slp_target_host(host);
    _slp_mir_init(&m);
    _slp_arena_init(&a);
    gr_ctx_init_limb(ctx);
    slp_code_init(f);

    /* the boxed entry of p: eight scalars, two returned words */
    slp_init(p, ctx);
    slp_fit_length(p, 16, 16, 0);
    {
        slp_val x[8];

        for (k = 0; k < 8; k++)
            x[k] = slp_scalar(p, SLP_Z64);
        slp_return2(p, x[0], x[1]);
    }

    /* that of q: an output array (of length x7), seven scalars, none
       returned */
    slp_init(q, ctx);
    slp_fit_length(q, 16, 16, 0);
    {
        slp_arr out = slp_output(q, SLP_Z64);
        slp_val n = SLP_NONE;

        for (k = 1; k < 8; k++)
            n = slp_scalar(q, SLP_Z64);
        slp_arr_len(q, out, n);
    }

    /* emission at an offset, as bytes of the encoder, on any host: saved
       registers and a frame, an argument from the stack, branches both
       ways, a spill and reload, a copy and two returned words swapped */
    {
        slp_buf_struct b = { NULL, 0, 0 };
        uint8_t want[128];
        uint32_t x0, x1, x6, s, y, fl, l0, l1;
        slp_mins_ptr x;
        size_t n = 0, j0, j1;

        _slp_mir_reset(&m, SLP_ARCH_X86_64);
        m.nr_slot = 3;
        x0 = _xp(&m, X86_RDI);
        x1 = _xp(&m, X86_RSI);
        x6 = _xp(&m, X86_R12);
        l0 = _slp_mir_label(&m);
        l1 = _slp_mir_label(&m);

        _xop(&m, SLP_MIR_ARG, 1, 0, OPS(x0))->imm = 0;
        _xop(&m, SLP_MIR_ARG, 1, 0, OPS(x1))->imm = 1;
        _xop(&m, SLP_MIR_ARG, 1, 0, OPS(x6))->imm = 64;
        _xop(&m, SLP_MIR_LABEL, 0, 0, NULL)->aux = l0;
        fl = _xf(&m);
        _xop(&m, X86M_CMP, 1, 2, OPS(fl, x0, x1));
        x = _xop(&m, X86M_JCC, 0, 1, OPS(fl));
        x->cc = X86_E;
        x->aux = l1;
        _xop(&m, SLP_MIR_SPILL, 0, 1, OPS(x6))->imm = 2;
        s = _xp(&m, X86_RBX);
        _xop(&m, SLP_MIR_RELOAD, 1, 0, OPS(s))->imm = 2;
        _xop(&m, X86M_ADD, 1, 2, OPS(s, s, x1));
        y = _xp(&m, X86_RDI);
        _xop(&m, SLP_MIR_COPY, 1, 1, OPS(y, s));
        _xop(&m, X86M_JMP, 0, 0, NULL)->aux = l0;
        _xop(&m, SLP_MIR_LABEL, 0, 0, NULL)->aux = l1;
        x0 = _xp(&m, X86_RDX);
        x1 = _xp(&m, X86_RAX);
        _xop(&m, SLP_MIR_COPY, 2, 2, OPS(x0, x1, y, x6));
        _xop(&m, SLP_MIR_RET, 0, 2, OPS(x0, x1));

        n += x86_push(want + n, X86_RBX);
        n += x86_push(want + n, X86_R12);
        n += x86_ri(want + n, X86_SUBI, X86_RSP, 24);
        n += x86_rm(want + n, X86_LOAD, X86_R12, x86_addr(X86_RSP, X86_NOREG, 0, 24 + 16 + 8));
        j0 = n;                                                     /* L0 */
        n += x86_rr(want + n, X86_CMP, X86_RSI, X86_RDI);
        n += x86_jcc(want + n, X86_E, 0);
        j1 = n;
        n += x86_rm(want + n, X86_MOV, X86_R12, x86_addr(X86_RSP, X86_NOREG, 0, 16));
        n += x86_rm(want + n, X86_LOAD, X86_RBX, x86_addr(X86_RSP, X86_NOREG, 0, 16));
        n += x86_rr(want + n, X86_ADD, X86_RSI, X86_RBX);
        n += x86_rr(want + n, X86_MOV, X86_RBX, X86_RDI);
        n += x86_jmp(want + n, 0);
        _x86_put32(want + n - 4, (uint32_t) (j0 - n));
        /* L1, that only jumps reach, at a multiple of 64 of the buffer, where
           there are 2 bytes before */
        n += x86_nops(want + n, 62 - n);
        _x86_put32(want + j1 - 4, (uint32_t) (n - j1));
        n += x86_rr(want + n, X86_MOV, X86_RDI, X86_RDX);
        n += x86_rr(want + n, X86_MOV, X86_R12, X86_RAX);
        n += x86_xchg(want + n, X86_RAX, X86_RDX);
        n += x86_ri(want + n, X86_ADDI, X86_RSP, 24);
        n += x86_pop(want + n, X86_R12);
        n += x86_pop(want + n, X86_RBX);
        n += x86_ret(want + n);

        _slp_buf_fit(&b, 2);
        b.data[b.len++] = 0x90;
        b.data[b.len++] = 0x90;
        _slp_arena_reset(&a);
        _slp_x86_emit(&b, &m, &a);

        if (b.len != 2 + n || memcmp(b.data + 2, want, n) != 0)
        {
            _slp_mir_print(&m);
            flint_printf("got:\n");
            _slp_code_print(b.data + 2, b.len - 2, SLP_ARCH_X86_64);
            flint_printf("expected:\n");
            _slp_code_print(want, n, SLP_ARCH_X86_64);
            TEST_FUNCTION_FAIL("emitted code differs\n");
        }

        flint_free(b.data);
    }

    /* ops, through the flags pass and register allocation, against the
       reference, with random condition codes and immediates */
    for (k = 0; k < C_END; k++)
        nr_case[k] = 0;

    for (iter = 0; iter < 400 * flint_test_multiplier(); iter++)
    {
        uint32_t x[8], r[2];
        int c = (iter < C_END) ? (int) iter : (int) n_randint(state, C_END);
        int cc = n_randint(state, 16), status;
        int64_t imm = _ximm(c, state);
        slong j;

        _slp_mir_reset(&m, SLP_ARCH_X86_64);
        m.features = _xneeds(c);
        _xargs(&m, x);
        _xbuild(&m, x, c, cc, imm, r);
        _xop(&m, SLP_MIR_RET, 0, 2, OPS(r[0], r[1]));

        _slp_arena_reset(&a);
        status = _slp_flags(&m, &a);
        if (status == SLP_SUCCESS)
        {
            _slp_arena_reset(&a);
            status = _slp_regalloc(&m, &a);
        }
        if (status != SLP_SUCCESS)
        {
            _slp_mir_print(&m);
            TEST_FUNCTION_FAIL("case %d: status %d\n", c, status);
        }

        if (!_xcode(f, &m, p, &a))
            TEST_FUNCTION_FAIL("case %d\n", c);

#ifdef _X86_HOST
        if ((host->features & _xneeds(c)) != _xneeds(c))
            continue;
        nr_case[c]++;

        for (j = 0; j < 20; j++)
        {
            uint64_t in[8], ret[2] = { 5, 5 }, want[2];
            void * args[8];
            slong i;

            for (i = 0; i < 8; i++)
            {
                in[i] = n_randtest(state);
                args[i] = in + i;
            }
            _xinputs(in, c, state);
            _xref(want, in, c, cc, imm);
            ((_x86_boxed_fn) f->boxed)(ret, args);

            if (ret[0] != want[0] || ret[1] != want[1])
            {
                _slp_mir_print(&m);
                _slp_code_print(f->base, (size_t) ((char *) f->boxed - (char *) f->base), SLP_ARCH_X86_64);
                TEST_FUNCTION_FAIL("case %d (cc %d, imm %wd) on (%wx, %wx, %wx): "
                        "(%wx, %wx), expected (%wx, %wx)\n", c, cc, (slong) imm,
                        in[0], in[1], in[2], ret[0], ret[1], want[0], want[1]);
            }
        }
#else
        (void) j;
#endif
    }

#ifdef _X86_HOST
    /* (all cases run, where the host has their features) */
    for (k = 0; k < C_END; k++)
        if (nr_case[k] == 0 && (host->features & _xneeds(k)) == _xneeds(k))
            TEST_FUNCTION_FAIL("case %wd never run\n", k);
#endif

    /* parallel copies, over registers, then over registers and slots */
    for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
    {
        unsigned dst[12], src[12];
        slong n;

        _xcopy_case(&m, state, iter & 1, dst, src, &n);
        if (!_xcode(f, &m, q, &a))
            TEST_FUNCTION_FAIL("copy\n");

#ifdef _X86_HOST
        {
            uint64_t x[8], y[13];
            void * args[8];
            int64_t len = 13;

            args[0] = y;
            for (k = 1; k < 7; k++)
            {
                x[k] = n_randtest(state);
                args[k] = x + k;
            }
            args[7] = &len;
            x[7] = len;

            ((_x86_boxed_fn) f->boxed)(NULL, args);

            for (k = 0; k < n; k++)
                if (y[k] != x[src[k] + 1])
                {
                    _slp_mir_print(&m);
                    TEST_FUNCTION_FAIL("copy %wd: location %u = %wx, expected x%u = %wx\n", k,
                            dst[k], y[k], src[k] + 1, x[src[k] + 1]);
                }
            if (y[n] != (x[1] < x[2]))
                TEST_FUNCTION_FAIL("copy: flags not kept\n");
        }
#endif
    }

    /* zeros: made by xor where no flags are live, in the first block,
       else by mov: z1 = 0 (xor); f = clc; z2 = 0 (mov: f live); e, g =
       adcx d, z2, f; z3 = 0 (xor: f, g dead); label; z4 = 0 (mov) */
    {
        static const char * want[] = { "xor", "clc", "mov", "adcx", "xor", "mov" };
        slp_buf_struct b = { NULL, 0, 0 };
        uint32_t d, z1, z2, z3, z4, fl, g, e;
        size_t at;
        slong k;
        char s[128];

        _slp_mir_reset(&m, SLP_ARCH_X86_64);
        d = _xp(&m, X86_RDI);
        e = _xp(&m, X86_RDI);
        z1 = _xp(&m, X86_RAX);
        z2 = _xp(&m, X86_RCX);
        z3 = _xp(&m, X86_RDX);
        z4 = _xp(&m, X86_RSI);
        fl = _xf(&m);
        g = _xf(&m);
        _xop(&m, SLP_MIR_ARG, 1, 0, OPS(d))->imm = 0;
        _xop(&m, X86M_MOVI, 1, 0, OPS(z1))->imm = 0;
        _xop(&m, X86M_CLC, 1, 0, OPS(fl));
        _xop(&m, X86M_MOVI, 1, 0, OPS(z2))->imm = 0;
        _xop(&m, X86M_ADCX, 2, 3, OPS(e, g, d, z2, fl));
        _xop(&m, X86M_MOVI, 1, 0, OPS(z3))->imm = 0;
        _xop(&m, SLP_MIR_LABEL, 0, 0, NULL)->aux = _slp_mir_label(&m);
        _xop(&m, X86M_MOVI, 1, 0, OPS(z4))->imm = 0;

        _slp_arena_reset(&a);
        _slp_x86_emit(&b, &m, &a);
        for (at = 0, k = 0; at < b.len; k++)
        {
            at += _slp_x86_disasm(s, sizeof(s), b.data + at, b.len - at);
            if (k >= 6 || strncmp(s, want[k], strlen(want[k])) != 0)
            {
                _slp_code_print(b.data, b.len, SLP_ARCH_X86_64);
                TEST_FUNCTION_FAIL("zeros: instruction %wd is %s\n", k, s);
            }
        }
        if (k != 6)
            TEST_FUNCTION_FAIL("zeros: %wd instructions\n", k);
        flint_free(b.data);
    }

    slp_code_clear(f);
    slp_clear(p);
    slp_clear(q);
    gr_ctx_clear(ctx);
    _slp_mir_clear(&m);
    _slp_arena_clear(&a);

    TEST_FUNCTION_END(state);
}

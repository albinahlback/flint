/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "test_helpers.h"
#include "slp.h"
#include "../jit.h"
#include "../x86.h"

/* Cases of _slp_x86_fold and _slp_x86_peep, on any host.  First of
 * loads: t = load b, 8, then what comes between, then d, f = adcs d, t, f
 * (or what the case says), and whether the load is folded. */
enum
{
    FX_PLAIN,           /* nothing between: folded */
    FX_ALU,             /* an add on other registers between: folded */
    FX_STORE_OTHER,     /* a store through b to another word: folded */
    FX_STORE_SAME,      /* a store through b to the word: not */
    FX_STORE_NEAR,      /* a store through b over part of the word: not */
    FX_STORE_VEC,       /* a store of a vector through b from below over the
                           word: not */
    FX_STORE_VEC_OTHER, /* one that ends where the word begins: folded */
    FX_STORE_NARROW,    /* one of 8 lanes as 16 bytes, over the word: not */
    FX_STORE_NARROW_OTHER,  /* and that ends where the word begins: folded */
    FX_STORE_BASE,      /* a store through another register: not */
    FX_STOREX,          /* an indexed store: not */
    FX_BASE,            /* b written between: not */
    FX_LABEL,           /* a label between: not */
    FX_TWO,             /* t also copied between: not */
    FX_TIED,            /* t the tied use: not */
    FX_PINNED,          /* t pinned to a register: not */
    FX_NOFORM,          /* t used by an op without a memory form: not */
    FX_MULX,            /* t into mulx: folded */
    FX_CMP,             /* t compared with: folded */
    FX_COPY,            /* a copy of other registers between: folded */
    FX_END
};

TEST_FUNCTION_START(slp_fold_x86, state)
{
    slp_mir_struct m;
    slp_arena_struct a;
    int c;

    _slp_mir_init(&m);
    _slp_arena_init(&a);

    for (c = 0; c < FX_END; c++)
    {
        uint32_t b, t, d, f, g, e, x, y, h;
        slp_mins_ptr z;
        slong ix, nr_load = 0, nr_ins, use = -1;
        int fold = (c == FX_PLAIN || c == FX_ALU || c == FX_STORE_OTHER || c == FX_MULX
                    || c == FX_CMP || c == FX_COPY || c == FX_STORE_VEC_OTHER
                    || c == FX_STORE_NARROW_OTHER);

        _slp_mir_reset(&m, SLP_ARCH_X86_64);
        b = _slp_mir_vreg(&m, SLP_RC_GPR);
        d = _slp_mir_vreg(&m, SLP_RC_GPR);
        x = _slp_mir_vreg(&m, SLP_RC_GPR);
        f = _slp_mir_vreg(&m, SLP_RC_FLAGS);
        _slp_mir_add(&m, SLP_MIR_ARG, 1, 0, (const uint32_t []) { b })->imm = 0;
        _slp_mir_add(&m, SLP_MIR_ARG, 1, 0, (const uint32_t []) { d })->imm = 1;
        _slp_mir_add(&m, SLP_MIR_ARG, 1, 0, (const uint32_t []) { x })->imm = 2;
        _slp_mir_add(&m, X86M_CLC, 1, 0, (const uint32_t []) { f });

        t = _slp_mir_vreg(&m, SLP_RC_GPR);
        if (c == FX_PINNED)
            m.vreg[t].reg = 3;
        z = _slp_mir_add(&m, X86M_LOAD, 1, 1, (const uint32_t []) { t, b });
        z->imm = 8;
        z->aux = 3;

        switch (c)
        {
            case FX_ALU:
                y = _slp_mir_vreg(&m, SLP_RC_GPR);
                _slp_mir_add(&m, X86M_LEAX, 1, 2, (const uint32_t []) { y, x, d });
                break;
            case FX_STORE_OTHER:
                _slp_mir_add(&m, X86M_STORE, 0, 2, (const uint32_t []) { x, b })->imm = 16;
                break;
            case FX_STORE_SAME:
                _slp_mir_add(&m, X86M_STORE, 0, 2, (const uint32_t []) { x, b })->imm = 8;
                break;
            case FX_STORE_NEAR:
                _slp_mir_add(&m, X86M_STORE, 0, 2, (const uint32_t []) { x, b })->imm = 12;
                break;
            case FX_STORE_VEC:
            case FX_STORE_VEC_OTHER:
                y = _slp_mir_vreg(&m, SLP_RC_FPR);
                z = _slp_mir_add(&m, X86M_VSTORE, 0, 2, (const uint32_t []) { y, b });
                z->imm = (c == FX_STORE_VEC) ? -16 : -24;
                z->vec = 32;
                break;
            case FX_STORE_NARROW:
            case FX_STORE_NARROW_OTHER:
                y = _slp_mir_vreg(&m, SLP_RC_FPR);
                z = _slp_mir_add(&m, X86M_VSTOREN, 0, 2, (const uint32_t []) { y, b });
                z->imm = (c == FX_STORE_NARROW) ? -7 : -8;
                z->vec = 32;
                z->width = 16;
                break;
            case FX_STORE_BASE:
                _slp_mir_add(&m, X86M_STORE, 0, 2, (const uint32_t []) { x, d })->imm = 64;
                break;
            case FX_STOREX:
                _slp_mir_add(&m, X86M_STOREX, 0, 3, (const uint32_t []) { x, b, d })->imm = 64;
                break;
            case FX_BASE:
                _slp_mir_add(&m, X86M_LEA, 1, 1, (const uint32_t []) { b, b })->imm = 8;
                break;
            case FX_LABEL:
                _slp_mir_add(&m, SLP_MIR_LABEL, 0, 0, NULL)->aux = _slp_mir_label(&m);
                break;
            case FX_COPY:
            case FX_TWO:
                y = _slp_mir_vreg(&m, SLP_RC_GPR);
                _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { y, (c == FX_TWO) ? t : x });
                break;
            default:
                break;
        }

        e = _slp_mir_vreg(&m, SLP_RC_GPR);
        g = _slp_mir_vreg(&m, SLP_RC_FLAGS);
        h = _slp_mir_vreg(&m, SLP_RC_GPR);
        use = m.nr_ins;
        if (c == FX_TIED)
            z = _slp_mir_add(&m, X86M_ADCS, 2, 3, (const uint32_t []) { e, g, t, d, f });
        else if (c == FX_NOFORM)
            z = _slp_mir_add(&m, X86M_CMOV, 1, 3, (const uint32_t []) { e, d, t, f });
        else if (c == FX_MULX)
        {
            uint32_t r = _slp_mir_vreg(&m, SLP_RC_GPR);

            m.vreg[r].reg = 2;
            _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { r, d });
            use = m.nr_ins;
            z = _slp_mir_add(&m, X86M_MULX, 2, 2, (const uint32_t []) { e, h, r, t });
        }
        else if (c == FX_CMP)
            z = _slp_mir_add(&m, X86M_CMP, 1, 2, (const uint32_t []) { g, d, t });
        else
            z = _slp_mir_add(&m, X86M_ADCS, 2, 3, (const uint32_t []) { e, g, d, t, f });
        (void) z;
        if (c != FX_CMP)
            _slp_mir_add(&m, SLP_MIR_RET, 0, 1, (const uint32_t []) { e });
        else
            _slp_mir_add(&m, SLP_MIR_RET, 0, 0, NULL);

        nr_ins = m.nr_ins;
        _slp_arena_reset(&a);
        _slp_x86_fold(&m, &a);

        for (ix = 0; ix < m.nr_ins; ix++)
            nr_load += (m.ins[ix].op == X86M_LOAD);
        if (fold)
        {
            const slp_mins_struct * u = m.ins + use - 1;

            if (nr_load != 0 || m.nr_ins != nr_ins - 1 || u->imm != 8 || u->aux != 3
                    || m.opnd[u->opnd + u->nr_def + 1] != b
                    || u->op != (c == FX_MULX ? X86M_MULXM : c == FX_CMP ? X86M_CMPM : X86M_ADCSM))
            {
                _slp_mir_print(&m);
                TEST_FUNCTION_FAIL("case %d: not folded\n", c);
            }
        }
        else if (nr_load != 1 || m.nr_ins != nr_ins)
        {
            _slp_mir_print(&m);
            TEST_FUNCTION_FAIL("case %d: folded\n", c);
        }
    }

    /* constants: t = movi w, then d, f = adcs d, t, f (or what the case
       says), and whether t is made an immediate */
    for (c = 0; c < 6; c++)
    {
        uint32_t d, f, t, e, g, y;
        int64_t w = (c == 1) ? INT64_C(1) << 31 : (c == 4) ? -5 : 0;
        int fold = (c == 0 || c == 4);
        slong ix, nr_movi = 0;
        const slp_mins_struct * u;

        _slp_mir_reset(&m, SLP_ARCH_X86_64);
        d = _slp_mir_vreg(&m, SLP_RC_GPR);
        f = _slp_mir_vreg(&m, SLP_RC_FLAGS);
        _slp_mir_add(&m, SLP_MIR_ARG, 1, 0, (const uint32_t []) { d })->imm = 0;
        _slp_mir_add(&m, X86M_CLC, 1, 0, (const uint32_t []) { f });
        t = _slp_mir_vreg(&m, SLP_RC_GPR);
        if (c == 3)
            m.vreg[t].reg = 3;
        _slp_mir_add(&m, X86M_MOVI, 1, 0, (const uint32_t []) { t })->imm = w;
        if (c == 2)
        {
            y = _slp_mir_vreg(&m, SLP_RC_GPR);
            _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { y, t });
        }
        e = _slp_mir_vreg(&m, SLP_RC_GPR);
        g = _slp_mir_vreg(&m, SLP_RC_FLAGS);
        if (c == 4)
            _slp_mir_add(&m, X86M_CMP, 1, 2, (const uint32_t []) { g, d, t });
        else
            _slp_mir_add(&m, (c == 5) ? X86M_ADCX : X86M_ADCS, 2, 3, (const uint32_t []) { e, g, d, t, f });
        u = m.ins + m.nr_ins - 1;
        _slp_mir_add(&m, SLP_MIR_RET, 0, 0, NULL);

        _slp_arena_reset(&a);
        _slp_x86_peep(&m, &a);
        u = m.ins + m.nr_ins - 2;

        for (ix = 0; ix < m.nr_ins; ix++)
            nr_movi += (m.ins[ix].op == X86M_MOVI);
        if (fold ? (nr_movi != 0 || u->imm != w || u->op != ((c == 4) ? X86M_CMPI : X86M_ADCSI)
                    || u->nr_use != ((c == 4) ? 1 : 2)
                    || (c != 4 && m.opnd[u->opnd + u->nr_def + 1] != f))
                 : nr_movi != 1)
        {
            _slp_mir_print(&m);
            TEST_FUNCTION_FAIL("constant, case %d\n", c);
        }
    }

    /* adcx for the adds with carry of a run with a mulx, on Zen 4 with ADX:
       d = arg; f = clc; [mulx;] [label;] e, g = adcs d, d, f (g read as
       the cc case says) or e = adc d, d, f; ret e */
    for (c = 0; c < 7; c++)
    {
        uint32_t d, f, e, g, r, h, l;
        int zen4 = (c != 2), mulx = (c != 1), label = (c == 3), plain = (c == 4),
            flagcc = (c == 5) ? X86_E : X86_B, adx = (c != 6);
        int want = (c == 0 || c == 4);
        const slp_mins_struct * u;
        slong at;

        _slp_mir_reset(&m, SLP_ARCH_X86_64);
        m.model = zen4 ? SLP_MODEL_ZEN4 : SLP_MODEL_GENERIC;
        m.features = adx ? SLP_X86_ADX | SLP_X86_BMI2 : SLP_X86_BMI2;
        d = _slp_mir_vreg(&m, SLP_RC_GPR);
        f = _slp_mir_vreg(&m, SLP_RC_FLAGS);
        m.vreg[f].cc = X86_B;
        _slp_mir_add(&m, SLP_MIR_ARG, 1, 0, (const uint32_t []) { d })->imm = 0;
        _slp_mir_add(&m, X86M_CLC, 1, 0, (const uint32_t []) { f });
        if (mulx)
        {
            r = _slp_mir_vreg(&m, SLP_RC_GPR);
            h = _slp_mir_vreg(&m, SLP_RC_GPR);
            l = _slp_mir_vreg(&m, SLP_RC_GPR);
            m.vreg[r].reg = 2;
            _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { r, d });
            _slp_mir_add(&m, X86M_MULX, 2, 2, (const uint32_t []) { h, l, r, d });
        }
        if (label)
            _slp_mir_add(&m, SLP_MIR_LABEL, 0, 0, NULL)->aux = _slp_mir_label(&m);
        e = _slp_mir_vreg(&m, SLP_RC_GPR);
        g = _slp_mir_vreg(&m, SLP_RC_FLAGS);
        m.vreg[g].cc = flagcc;
        at = m.nr_ins;
        if (plain)
            _slp_mir_add(&m, X86M_ADC, 1, 3, (const uint32_t []) { e, d, d, f });
        else
            _slp_mir_add(&m, X86M_ADCS, 2, 3, (const uint32_t []) { e, g, d, d, f });
        _slp_mir_add(&m, SLP_MIR_RET, 0, 1, (const uint32_t []) { e });

        _slp_arena_reset(&a);
        _slp_x86_fold(&m, &a);

        u = m.ins + at;
        if (want ? (u->op != X86M_ADCX || u->nr_def != 2 || u->nr_use != 3
                    || m.opnd[u->opnd] != e || m.vreg[m.opnd[u->opnd + 1]].cls != SLP_RC_FLAGS
                    || m.opnd[u->opnd + 2] != d || m.opnd[u->opnd + 3] != d || m.opnd[u->opnd + 4] != f)
                 : u->op != (plain ? X86M_ADC : X86M_ADCS))
        {
            _slp_mir_print(&m);
            TEST_FUNCTION_FAIL("adcx with mulx, case %d\n", c);
        }
    }

    /* z = movi w; o = test z, z; [between]; c = clc; d = arg; e, g =
       adcx d, d, c [; ret z]; ret e: with w = 0, the test is z, o = zero
       and the clc goes, the adcx then reading o, unless what is between
       writes flags (case 1), z has another use (case 2) or w is not 0
       (case 3), or the test is z, d (case 6, z returned too); case 4 has
       a copy between, case 5 no clc */
    for (c = 0; c < 7; c++)
    {
        uint32_t z, of, cf, d, e, g, y, w;
        slong at, k, nr_clc = 0;
        int zero = (c != 2 && c != 3 && c != 6), merge = zero && (c != 1 && c != 5);
        const slp_mins_struct * u;

        _slp_mir_reset(&m, SLP_ARCH_X86_64);
        m.features = SLP_X86_ADX | SLP_X86_BMI2;
        z = _slp_mir_vreg(&m, SLP_RC_GPR);
        of = _slp_mir_vreg(&m, SLP_RC_FLAGS);
        cf = _slp_mir_vreg(&m, SLP_RC_FLAGS);
        d = _slp_mir_vreg(&m, SLP_RC_GPR);
        e = _slp_mir_vreg(&m, SLP_RC_GPR);
        g = _slp_mir_vreg(&m, SLP_RC_FLAGS);
        y = _slp_mir_vreg(&m, SLP_RC_GPR);
        w = _slp_mir_vreg(&m, SLP_RC_FLAGS);
        m.vreg[of].cc = X86_O;
        m.vreg[cf].cc = X86_B;
        m.vreg[g].cc = X86_B;
        m.vreg[w].cc = X86_E;
        _slp_mir_add(&m, SLP_MIR_ARG, 1, 0, (const uint32_t []) { d })->imm = 0;
        _slp_mir_add(&m, X86M_MOVI, 1, 0, (const uint32_t []) { z })->imm = (c == 3) ? 5 : 0;
        at = m.nr_ins;
        _slp_mir_add(&m, X86M_TEST, 1, 2, (const uint32_t []) { of, z, (c == 6) ? d : z });
        if (c == 1)
            _slp_mir_add(&m, X86M_CMP, 1, 2, (const uint32_t []) { w, d, d });
        if (c == 4)
            _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { y, d });
        if (c != 5)
            _slp_mir_add(&m, X86M_CLC, 1, 0, (const uint32_t []) { cf });
        _slp_mir_add(&m, X86M_ADCX, 2, 3, (const uint32_t []) { e, g, d, d, (c == 5) ? of : cf });
        if (c == 2 || c == 6)
            _slp_mir_add(&m, SLP_MIR_RET, 0, 1, (const uint32_t []) { z });
        _slp_mir_add(&m, SLP_MIR_RET, 0, 1, (const uint32_t []) { e });

        _slp_arena_reset(&a);
        _slp_x86_peep(&m, &a);

        for (k = 0; k < m.nr_ins; k++)
            nr_clc += (m.ins[k].op == X86M_CLC);
        u = m.ins + (zero ? at - 1 : at);
        if (zero ? (u->op != X86M_ZERO || u->nr_def != 2 || u->nr_use != 0
                    || m.opnd[u->opnd] != z || m.opnd[u->opnd + 1] != of)
                 : (u->op != X86M_TEST || m.ins[at - 1].op != X86M_MOVI))
        {
            _slp_mir_print(&m);
            TEST_FUNCTION_FAIL("zero, case %d\n", c);
        }
        for (k = 0; k < m.nr_ins && m.ins[k].op != X86M_ADCX; k++)
            ;
        if (nr_clc != (c != 5 && !merge) || k == m.nr_ins
                || m.opnd[m.ins[k].opnd + 4] != ((merge || c == 5) ? of : cf))
        {
            _slp_mir_print(&m);
            TEST_FUNCTION_FAIL("zero and clc, case %d\n", c);
        }
    }

    /* a load folded before _slp_flags, into an add with carry over which
       an OF stays live: z = movi 0; o = test z, z; f = clc; t = load b, 8;
       e, g = adcs d, t, f; h, w = adox e, d, o; k, y = adcs h, d, g; ret
       k.  With ADX, _slp_flags makes the adcsm adcxm, keeping o in the
       flags; without, it moves o through a register. */
    for (c = 0; c < 2; c++)
    {
        uint32_t b, d, z, o, f, t, e, g, h, w, k, y;
        slong ix, nr_setcc = 0, nr_adcxm = 0, nr_adcsm = 0;
        int adx = (c == 0);

        _slp_mir_reset(&m, SLP_ARCH_X86_64);
        m.features = adx ? SLP_X86_ADX | SLP_X86_BMI2 : SLP_X86_BMI2;
        b = _slp_mir_vreg(&m, SLP_RC_GPR);
        d = _slp_mir_vreg(&m, SLP_RC_GPR);
        z = _slp_mir_vreg(&m, SLP_RC_GPR);
        o = _slp_mir_vreg(&m, SLP_RC_FLAGS);
        f = _slp_mir_vreg(&m, SLP_RC_FLAGS);
        t = _slp_mir_vreg(&m, SLP_RC_GPR);
        e = _slp_mir_vreg(&m, SLP_RC_GPR);
        g = _slp_mir_vreg(&m, SLP_RC_FLAGS);
        h = _slp_mir_vreg(&m, SLP_RC_GPR);
        w = _slp_mir_vreg(&m, SLP_RC_FLAGS);
        k = _slp_mir_vreg(&m, SLP_RC_GPR);
        y = _slp_mir_vreg(&m, SLP_RC_FLAGS);
        m.vreg[o].cc = X86_O;
        m.vreg[f].cc = X86_B;
        m.vreg[g].cc = X86_B;
        m.vreg[w].cc = X86_O;
        m.vreg[y].cc = X86_B;
        _slp_mir_add(&m, SLP_MIR_ARG, 1, 0, (const uint32_t []) { b })->imm = 0;
        _slp_mir_add(&m, SLP_MIR_ARG, 1, 0, (const uint32_t []) { d })->imm = 1;
        _slp_mir_add(&m, X86M_MOVI, 1, 0, (const uint32_t []) { z })->imm = 0;
        _slp_mir_add(&m, X86M_TEST, 1, 2, (const uint32_t []) { o, z, z });
        _slp_mir_add(&m, X86M_CLC, 1, 0, (const uint32_t []) { f });
        _slp_mir_add(&m, X86M_LOAD, 1, 1, (const uint32_t []) { t, b })->imm = 8;
        _slp_mir_add(&m, X86M_ADCS, 2, 3, (const uint32_t []) { e, g, d, t, f });
        _slp_mir_add(&m, X86M_ADOX, 2, 3, (const uint32_t []) { h, w, e, d, o });
        _slp_mir_add(&m, X86M_ADCS, 2, 3, (const uint32_t []) { k, y, h, d, g });
        _slp_mir_add(&m, SLP_MIR_RET, 0, 1, (const uint32_t []) { k });

        _slp_arena_reset(&a);
        _slp_x86_fold(&m, &a);
        _slp_arena_reset(&a);
        if (_slp_flags(&m, &a) != SLP_SUCCESS)
        {
            _slp_mir_print(&m);
            TEST_FUNCTION_FAIL("narrow, case %d: flags failed\n", c);
        }

        for (ix = 0; ix < m.nr_ins; ix++)
        {
            nr_setcc += (m.ins[ix].op == X86M_SETCC);
            nr_adcxm += (m.ins[ix].op == X86M_ADCXM);
            nr_adcsm += (m.ins[ix].op == X86M_ADCSM);
        }
        if (adx ? (nr_adcxm != 1 || nr_adcsm != 0 || nr_setcc != 0)
                : (nr_adcxm != 0 || nr_adcsm != 1 || nr_setcc == 0))
        {
            _slp_mir_print(&m);
            TEST_FUNCTION_FAIL("narrow, case %d\n", c);
        }
    }

    /* shared zeros: z1 = movi 0; e, g = adcx d, z1, f; z2 = movi 0; h, w =
       adcx e, z2, g; ret h, where adcx has no immediate: z2 goes, h reading
       z1, but not over a label (case 1) nor if z2 is fixed to a register
       (case 2) */
    for (c = 0; c < 3; c++)
    {
        uint32_t d, f, z1, z2, e, g, h, w;
        slong ix, nr_movi = 0;
        const slp_mins_struct * u;
        int shared = (c == 0);

        _slp_mir_reset(&m, SLP_ARCH_X86_64);
        d = _slp_mir_vreg(&m, SLP_RC_GPR);
        f = _slp_mir_vreg(&m, SLP_RC_FLAGS);
        z1 = _slp_mir_vreg(&m, SLP_RC_GPR);
        z2 = _slp_mir_vreg(&m, SLP_RC_GPR);
        e = _slp_mir_vreg(&m, SLP_RC_GPR);
        g = _slp_mir_vreg(&m, SLP_RC_FLAGS);
        h = _slp_mir_vreg(&m, SLP_RC_GPR);
        w = _slp_mir_vreg(&m, SLP_RC_FLAGS);
        if (c == 2)
            m.vreg[z2].reg = 3;
        _slp_mir_add(&m, SLP_MIR_ARG, 1, 0, (const uint32_t []) { d })->imm = 0;
        _slp_mir_add(&m, X86M_CLC, 1, 0, (const uint32_t []) { f });
        _slp_mir_add(&m, X86M_MOVI, 1, 0, (const uint32_t []) { z1 })->imm = 0;
        _slp_mir_add(&m, X86M_ADCX, 2, 3, (const uint32_t []) { e, g, d, z1, f });
        if (c == 1)
            _slp_mir_add(&m, SLP_MIR_LABEL, 0, 0, NULL)->aux = _slp_mir_label(&m);
        _slp_mir_add(&m, X86M_MOVI, 1, 0, (const uint32_t []) { z2 })->imm = 0;
        _slp_mir_add(&m, X86M_ADCX, 2, 3, (const uint32_t []) { h, w, e, z2, g });
        _slp_mir_add(&m, SLP_MIR_RET, 0, 1, (const uint32_t []) { h });

        _slp_arena_reset(&a);
        _slp_x86_peep(&m, &a);
        u = m.ins + m.nr_ins - 2;

        for (ix = 0; ix < m.nr_ins; ix++)
            nr_movi += (m.ins[ix].op == X86M_MOVI);
        if (u->op != X86M_ADCX || nr_movi != (shared ? 1 : 2)
                || m.opnd[u->opnd + u->nr_def + 1] != (shared ? z1 : z2))
        {
            _slp_mir_print(&m);
            TEST_FUNCTION_FAIL("shared zero, case %d\n", c);
        }
    }

    /* zeros of a block made one, before scheduling: d = arg; f = clc; t =
       movi 0; k, f2 = adcs d, t, f; z1 = movi 0; e, g = adcx k, z1, f2; z2
       = movi 0; h, w = adcx e, z2, g; ret h: z1 stays, z2 goes, h reading
       z1, and t (used once, by an op with an immediate form) stays; not
       over a label (case 1) */
    for (c = 0; c < 2; c++)
    {
        uint32_t d, f, t, k, f2, z1, z2, e, g, h, w;
        slong ix, nr_movi = 0;
        const slp_mins_struct * u;
        int shared = (c == 0);

        _slp_mir_reset(&m, SLP_ARCH_X86_64);
        d = _slp_mir_vreg(&m, SLP_RC_GPR);
        f = _slp_mir_vreg(&m, SLP_RC_FLAGS);
        t = _slp_mir_vreg(&m, SLP_RC_GPR);
        k = _slp_mir_vreg(&m, SLP_RC_GPR);
        f2 = _slp_mir_vreg(&m, SLP_RC_FLAGS);
        z1 = _slp_mir_vreg(&m, SLP_RC_GPR);
        z2 = _slp_mir_vreg(&m, SLP_RC_GPR);
        e = _slp_mir_vreg(&m, SLP_RC_GPR);
        g = _slp_mir_vreg(&m, SLP_RC_FLAGS);
        h = _slp_mir_vreg(&m, SLP_RC_GPR);
        w = _slp_mir_vreg(&m, SLP_RC_FLAGS);
        _slp_mir_add(&m, SLP_MIR_ARG, 1, 0, (const uint32_t []) { d })->imm = 0;
        _slp_mir_add(&m, X86M_CLC, 1, 0, (const uint32_t []) { f });
        _slp_mir_add(&m, X86M_MOVI, 1, 0, (const uint32_t []) { t })->imm = 0;
        _slp_mir_add(&m, X86M_ADCS, 2, 3, (const uint32_t []) { k, f2, d, t, f });
        _slp_mir_add(&m, X86M_MOVI, 1, 0, (const uint32_t []) { z1 })->imm = 0;
        _slp_mir_add(&m, X86M_ADCX, 2, 3, (const uint32_t []) { e, g, k, z1, f2 });
        if (c == 1)
            _slp_mir_add(&m, SLP_MIR_LABEL, 0, 0, NULL)->aux = _slp_mir_label(&m);
        _slp_mir_add(&m, X86M_MOVI, 1, 0, (const uint32_t []) { z2 })->imm = 0;
        _slp_mir_add(&m, X86M_ADCX, 2, 3, (const uint32_t []) { h, w, e, z2, g });
        _slp_mir_add(&m, SLP_MIR_RET, 0, 1, (const uint32_t []) { h });

        _slp_arena_reset(&a);
        _slp_x86_fold(&m, &a);
        u = m.ins + m.nr_ins - 2;

        for (ix = 0; ix < m.nr_ins; ix++)
            nr_movi += (m.ins[ix].op == X86M_MOVI);
        if (u->op != X86M_ADCX || nr_movi != (shared ? 2 : 3)
                || m.opnd[u->opnd + u->nr_def + 1] != (shared ? z1 : z2)
                || (shared && (m.ins[4].op != X86M_MOVI || m.opnd[m.ins[4].opnd] != z1
                        || m.ins[2].op != X86M_MOVI || m.opnd[m.ins[2].opnd] != t))
                || (!shared && m.ins[1].op != X86M_CLC))
        {
            _slp_mir_print(&m);
            TEST_FUNCTION_FAIL("zero of a block, case %d\n", c);
        }
    }

    /* loads of an input array folded into all their uses: t = load b, 8
       (of an input array), then h1, l1 = mulx r, t; h2, l2 = mulx r, t;
       ret h1, h2 (r = rdx, an argument): both become mulxm b, 8, but not if
       t is not of an input array (case 1), nor if a use has no memory form
       (case 2, y = copy t, y returned too); but a copy of t to a fixed
       register is one, which then loads it (case 3, as in a square: y =
       copy t in rdx, then h2, l2 = mulx y, t: y = load b, 8, and both
       mulx read b, 8) */
    for (c = 0; c < 4; c++)
    {
        uint32_t b, r, t, h1, l1, h2, l2, y;
        slong ix, nr_load = 0, nr_mulxm = 0, nr_rdx = 0;
        int fold = (c == 0 || c == 3);

        _slp_mir_reset(&m, SLP_ARCH_X86_64);
        b = _slp_mir_vreg(&m, SLP_RC_GPR);
        r = _slp_mir_vreg(&m, SLP_RC_GPR);
        t = _slp_mir_vreg(&m, SLP_RC_GPR);
        h1 = _slp_mir_vreg(&m, SLP_RC_GPR);
        l1 = _slp_mir_vreg(&m, SLP_RC_GPR);
        h2 = _slp_mir_vreg(&m, SLP_RC_GPR);
        l2 = _slp_mir_vreg(&m, SLP_RC_GPR);
        y = _slp_mir_vreg(&m, SLP_RC_GPR);
        m.vreg[r].reg = X86_RDX;
        if (c == 3)
            m.vreg[y].reg = X86_RDX;
        if (c != 1)
            m.vreg[t].flags |= SLP_VREG_REMAT;
        _slp_mir_add(&m, SLP_MIR_ARG, 1, 0, (const uint32_t []) { b })->imm = 0;
        _slp_mir_add(&m, SLP_MIR_ARG, 1, 0, (const uint32_t []) { r })->imm = 1;
        _slp_mir_add(&m, X86M_LOAD, 1, 1, (const uint32_t []) { t, b })->imm = 8;
        _slp_mir_add(&m, X86M_MULX, 2, 2, (const uint32_t []) { h1, l1, r, t });
        if (c >= 2)
            _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { y, t });
        _slp_mir_add(&m, X86M_MULX, 2, 2, (const uint32_t []) { h2, l2, (c == 3) ? y : r, t });
        _slp_mir_add(&m, SLP_MIR_RET, 0, 2, (const uint32_t []) { h1, (c == 2) ? y : h2 });

        _slp_arena_reset(&a);
        _slp_x86_fold(&m, &a);

        for (ix = 0; ix < m.nr_ins; ix++)
        {
            const slp_mins_struct * u = m.ins + ix;

            nr_load += (u->op == X86M_LOAD);
            if (u->op == X86M_LOAD && m.opnd[u->opnd] == y && u->imm == 8 && m.opnd[u->opnd + 1] == b)
                nr_rdx++;
            if (u->op == X86M_MULXM && u->imm == 8 && m.opnd[u->opnd + 3] == b)
                nr_mulxm++;
        }
        if (fold ? (nr_load != (c == 3) || nr_rdx != (c == 3) || nr_mulxm != 2)
                 : (nr_load != 1 || nr_mulxm != 0))
        {
            _slp_mir_print(&m);
            TEST_FUNCTION_FAIL("loads folded into all uses, case %d\n", c);
        }
    }

    /* a load into a fixed register: t = load b, 16; r = copy t (r = rdx);
       h, l = mulx r, x; ret h: the copy becomes r = load b, 16, but not
       when b is written in between (case 1) */
    for (c = 0; c < 2; c++)
    {
        uint32_t b, x, t, r, h, l;
        slong ix, nr_copy = 0;
        const slp_mins_struct * u = NULL;

        _slp_mir_reset(&m, SLP_ARCH_X86_64);
        b = _slp_mir_vreg(&m, SLP_RC_GPR);
        x = _slp_mir_vreg(&m, SLP_RC_GPR);
        t = _slp_mir_vreg(&m, SLP_RC_GPR);
        r = _slp_mir_vreg(&m, SLP_RC_GPR);
        h = _slp_mir_vreg(&m, SLP_RC_GPR);
        l = _slp_mir_vreg(&m, SLP_RC_GPR);
        m.vreg[r].reg = X86_RDX;
        _slp_mir_add(&m, SLP_MIR_ARG, 1, 0, (const uint32_t []) { b })->imm = 0;
        _slp_mir_add(&m, SLP_MIR_ARG, 1, 0, (const uint32_t []) { x })->imm = 1;
        _slp_mir_add(&m, X86M_LOAD, 1, 1, (const uint32_t []) { t, b })->imm = 16;
        if (c == 1)
            _slp_mir_add(&m, X86M_MOVI, 1, 0, (const uint32_t []) { b })->imm = 0;
        _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { r, t });
        _slp_mir_add(&m, X86M_MULX, 2, 2, (const uint32_t []) { h, l, r, x });
        _slp_mir_add(&m, SLP_MIR_RET, 0, 1, (const uint32_t []) { h });

        _slp_arena_reset(&a);
        _slp_x86_fold(&m, &a);

        for (ix = 0; ix < m.nr_ins; ix++)
        {
            nr_copy += (m.ins[ix].op == SLP_MIR_COPY);
            if (m.ins[ix].op == X86M_LOAD)
                u = m.ins + ix;
        }
        if (c == 0 ? (nr_copy != 0 || u == NULL || m.opnd[u->opnd] != r || u->imm != 16
                    || m.opnd[u->opnd + 1] != b)
                   : (nr_copy != 1 || u == NULL || m.opnd[u->opnd] != t))
        {
            _slp_mir_print(&m);
            TEST_FUNCTION_FAIL("load into a fixed register, case %d\n", c);
        }
    }

    /* s' = s; t = a op b (or s'' = s; t = s'' + a b), what comes between, then d =
       t in the lanes of c, else s': made one op under a mask, or not */
    {
        static const struct
        {
            unsigned op;
            int single, what, merged;
        }
        s[] = {
            { X86M_VADDSD,   0, 0, 1 },
            { X86M_VPMINUD,  1, 0, 1 },
            { X86M_VXORPD,   1, 0, 1 },
            { X86M_VFMADD,   1, 0, 1 },
            { X86M_VFNMSUB,  0, 0, 1 },
            { X86M_VPMADD52LUQ, 0, 0, 1 },
            { X86M_VPMADD52HUQ, 0, 9, 1 },
            { X86M_VPMADD52HUQ, 0, 7, 0 },
            /* no such op, or its lanes are of 64 bits */
            { X86M_VMOVSHDUP, 1, 0, 0 },
            { X86M_VPMULUDQ, 1, 0, 0 },
            { X86M_VPADDQ,   1, 0, 0 },
            /* 1: t also returned; 2: b written between; 3: a label between; 4: lanes of
               another size; 5: fewer lanes; 6: t fixed to a register */
            { X86M_VADDSD,   0, 1, 0 },
            { X86M_VADDSD,   0, 2, 0 },
            { X86M_VADDSD,   0, 3, 0 },
            { X86M_VADDSD,   0, 4, 0 },
            { X86M_VADDSD,   0, 5, 0 },
            { X86M_VADDSD,   0, 6, 0 },
            { X86M_VFMADD,   1, 1, 0 },
            { X86M_VFMADD,   1, 2, 0 },
            { X86M_VFMADD,   1, 3, 0 },
            /* 7: added to another than s; 8: s written between its copies; 9: d is s,
               with no copy; 10: the same, and s written in between */
            { X86M_VFMADD,   1, 7, 0 },
            { X86M_VFMADD,   1, 8, 0 },
            { X86M_VFMADD,   1, 9, 1 },
            { X86M_VFMADD,   1, 10, 0 },
            { X86M_VPADDD,   1, 9, 1 },
        };
        slong i, ix;

        for (i = 0; i < (slong) (sizeof(s) / sizeof(s[0])); i++)
        {
            uint32_t v[4], q, t, e, d, b;
            slong nr_op = 0, nr_merge = 0, nr_mov = 0, k;
            int fma = (s[i].op == X86M_VFMADD || s[i].op == X86M_VFNMSUB
                    || s[i].op == X86M_VPMADD52LUQ || s[i].op == X86M_VPMADD52HUQ), one = (s[i].op == X86M_VMOVSHDUP), ok;
            slp_mins_ptr z;

            _slp_mir_reset(&m, SLP_ARCH_X86_64);
            b = _slp_mir_vreg(&m, SLP_RC_GPR);
            _slp_mir_add(&m, SLP_MIR_ARG, 1, 0, (const uint32_t []) { b })->imm = 0;
            /* s, a, b and another */
            for (k = 0; k < 4; k++)
            {
                v[k] = _slp_mir_vreg(&m, SLP_RC_FPR);
                z = _slp_mir_add(&m, X86M_VLOAD, 1, 1, (const uint32_t []) { v[k], b });
                z->imm = 64 * k;
                z->vec = 64;
                z->single = s[i].single;
            }
            q = _slp_mir_vreg(&m, SLP_RC_FPR);
            e = _slp_mir_vreg(&m, SLP_RC_FPR);
            t = _slp_mir_vreg(&m, SLP_RC_FPR);
            d = _slp_mir_vreg(&m, SLP_RC_FPR);
            if (s[i].what == 6)
                m.vreg[t].reg = SLP_FPR0 + 3;
            if (fma)
            {
                _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { e, v[(s[i].what == 7) ? 3 : 0] })->vec = 64;
                z = _slp_mir_add(&m, s[i].op, 1, 3, (const uint32_t []) { t, e, v[1], v[2] });
            }
            else
                z = _slp_mir_add(&m, s[i].op, 1, one ? 1 : 2, (const uint32_t []) { t, v[1], v[2] });
            z->vec = (s[i].what == 5) ? 32 : 64;
            z->single = s[i].single ^ (s[i].what == 4);
            if (s[i].what == 2 || s[i].what == 8 || s[i].what == 10)
            {
                z = _slp_mir_add(&m, X86M_VLOAD, 1, 1, (const uint32_t []) { v[(s[i].what == 2) ? 2 : 0], b });
                z->vec = 64;
                z->single = s[i].single;
            }
            if (s[i].what == 3)
                _slp_mir_add(&m, SLP_MIR_LABEL, 0, 0, NULL)->aux = _slp_mir_label(&m);
            if (s[i].what >= 9)
                d = q = v[0];
            else
                _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { q, v[0] })->vec = 64;
            z = _slp_mir_add(&m, X86M_VMOVK, 1, 3, (const uint32_t []) { d, q, t, b });
            z->vec = 64;
            z->single = s[i].single;
            _slp_mir_add(&m, SLP_MIR_RET, 0, (s[i].what == 1) ? 2 : 1, (const uint32_t []) { d, t });

            _slp_arena_reset(&a);
            _slp_x86_fold(&m, &a);
            ok = 1;
            for (ix = 0; ix < m.nr_ins; ix++)
            {
                const uint32_t * o = m.opnd + m.ins[ix].opnd;

                nr_op += (m.ins[ix].op == s[i].op);
                nr_mov += (m.ins[ix].op == X86M_VMOVK);
                if (m.ins[ix].op == X86M_VMERGE)
                {
                    nr_merge++;
                    ok = (m.ins[ix].aux == s[i].op && m.ins[ix].vec == 64 && m.ins[ix].single == s[i].single
                            && o[0] == d && o[1] == q && o[2] == v[1] && o[3] == v[2] && o[4] == b);
                }
                /* (the copy of s for t is gone) */
                if (s[i].merged && m.ins[ix].op == SLP_MIR_COPY && o[0] == e)
                    ok = 0;
            }
            if (!ok || nr_merge != s[i].merged || nr_op != !s[i].merged || nr_mov != !s[i].merged)
            {
                _slp_mir_print(&m);
                TEST_FUNCTION_FAIL("an op under a mask, case %wd\n", i);
            }
        }
    }

    /* t = b + 5 (or b - 5, b + 2000), then shifts of it: of 32 bits on models
       where a shift else waits, if only shifts read it, and its low 32 bits */
    {
        static const struct
        {
            unsigned op, shift;
            int use, width, imm, more, narrow;
        }
        s[] = {
            /* a count, of each shift */
            { X86M_LEA,  X86M_SHLX, 1,  0,  0, 0, 1 },
            { X86M_LEA,  X86M_SHRX, 1,  0,  0, 0, 1 },
            { X86M_LEA,  X86M_SARX, 1,  0,  0, 0, 1 },
            { X86M_ADDI, X86M_SHLX, 1,  0,  0, 0, 1 },
            { X86M_SUBI, X86M_SHLX, 1,  0,  0, 0, 1 },
            /* a value, of 64 bits and of 32 */
            { X86M_LEA,  X86M_SHLX, 0,  0,  0, 0, 0 },
            { X86M_LEA,  X86M_SHRX, 0,  0,  0, 0, 0 },
            { X86M_LEA,  X86M_SHLX, 0, 32,  0, 0, 1 },
            /* a value, by a constant */
            { X86M_LEA,  X86M_SHLI, 0,  0, 31, 0, 0 },
            { X86M_LEA,  X86M_SHLI, 0,  0, 32, 0, 1 },
            { X86M_LEA,  X86M_SHLI, 0,  0, 52, 0, 1 },
            { X86M_LEA,  X86M_SHRI, 0,  0, 52, 0, 0 },
            { X86M_LEA,  X86M_SARI, 0,  0, 52, 0, 0 },
            { X86M_LEA,  X86M_SHRI, 0, 32,  3, 0, 1 },
            /* through a copy, as isel makes it; one also returned */
            { X86M_LEA,  X86M_SHLI, 0,  0, 52, 3, 1 },
            { X86M_LEA,  X86M_SHLI, 0,  0, 31, 3, 0 },
            { X86M_LEA,  X86M_SHLI, 0,  0, 52, 4, 0 },
            { X86M_LEA,  X86M_SHL,  1,  0,  0, 3, 1 },
            /* also copied, second of two in one copy, to what is returned */
            { X86M_LEA,  X86M_SHLI, 0,  0, 52, 5, 0 },
            /* also returned; the constant too large */
            { X86M_LEA,  X86M_SHLX, 1,  0,  0, 1, 0 },
            { X86M_LEA,  X86M_SHLX, 1,  0,  0, 2, 0 },
        };
        static const slp_model_t models[] = { SLP_MODEL_GENERIC, SLP_MODEL_GOLDEN_COVE, SLP_MODEL_ZEN4 };
        slong i;
        int k;

        for (i = 0; i < (slong) (sizeof(s) / sizeof(s[0])); i++)
        for (k = 0; k < 3; k++)
        {
            uint32_t b, t, d, u, v;
            slp_mins_ptr z;
            slong ix, nr = 0;

            _slp_mir_reset(&m, SLP_ARCH_X86_64);
            m.model = models[k];
            b = _slp_mir_vreg(&m, SLP_RC_GPR);
            t = _slp_mir_vreg(&m, SLP_RC_GPR);
            d = _slp_mir_vreg(&m, SLP_RC_GPR);
            _slp_mir_add(&m, SLP_MIR_ARG, 1, 0, (const uint32_t []) { b })->imm = 0;
            _slp_mir_add(&m, s[i].op, 1, 1, (const uint32_t []) { t, b })->imm = (s[i].more == 2) ? 2000 : 5;
            u = t;
            v = t;
            if (s[i].more >= 3)
            {
                u = v = _slp_mir_vreg(&m, SLP_RC_GPR);
                if (s[i].more == 5)
                {
                    v = _slp_mir_vreg(&m, SLP_RC_GPR);
                    _slp_mir_add(&m, SLP_MIR_COPY, 2, 2, (const uint32_t []) { u, v, t, t });
                }
                else
                    _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { u, t });
            }
            if (s[i].shift == X86M_SHLI || s[i].shift == X86M_SHRI || s[i].shift == X86M_SARI)
                z = _slp_mir_add(&m, s[i].shift, 1, 1, (const uint32_t []) { d, u });
            else
                z = _slp_mir_add(&m, s[i].shift, 1, 2, (const uint32_t []) { d, s[i].use ? b : u, s[i].use ? u : b });
            z->imm = s[i].imm;
            z->width = s[i].width;
            _slp_mir_add(&m, SLP_MIR_RET, 0, (s[i].more == 1 || s[i].more >= 4) ? 2 : 1,
                    (const uint32_t []) { d, v });

            _slp_arena_reset(&a);
            _slp_x86_peep(&m, &a);
            for (ix = 0; ix < m.nr_ins; ix++)
                nr += (m.ins[ix].op == s[i].op && m.ins[ix].width == 32);
            if (nr != (s[i].narrow && models[k] != SLP_MODEL_ZEN4))
            {
                _slp_mir_print(&m);
                TEST_FUNCTION_FAIL("shift of a sum, case %wd, model %d\n", i, (int) models[k]);
            }
        }
    }

    _slp_arena_clear(&a);
    _slp_mir_clear(&m);

    TEST_FUNCTION_END(state);
}

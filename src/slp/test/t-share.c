/*
    Copyright (C) 2027 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <string.h>
#include "test_helpers.h"
#include "slp.h"
#include "slp/jit.h"

#define SHARE_SLOTS 8
#define SHARE_WORDS 6
#define SHARE_FUNCS 3
#define SHARE_LEN 4000

/* What the code m does, as what each op and each call reads: values are numbers, those
 * that an op, or a call, makes being new, and moves pass them on.  Returns how many were written to out. */
static slong
_share_run(ulong * out, const slp_mir_struct * m)
{
    ulong * reg = flint_calloc(m->nr_vreg + 1, sizeof(ulong)), at[SHARE_SLOTS + SHARE_WORDS], now = 1, tmp[256];
    slong ix, k, n = 0;

    for (k = 0; k < m->nr_slot + m->nr_out; k++)
        at[k] = 0;
#define LOC(v) (*((m->vreg[v].spill != SLP_NONE) ? at + m->vreg[v].spill : reg + (v)))
    for (ix = 0; ix < m->nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;
        const uint32_t * d = m->opnd + x->opnd, * u = d + x->nr_def;

        switch (x->op)
        {
            case SLP_MIR_SPILL: at[x->imm] = LOC(u[0]); break;
            case SLP_MIR_RELOAD: LOC(d[0]) = at[x->imm]; break;
            case SLP_MIR_OUT_STORE: at[m->nr_slot + x->imm] = LOC(u[0]); break;
            case SLP_MIR_OUT_LOAD: LOC(d[0]) = at[m->nr_slot + x->imm]; break;
            case SLP_MIR_COPY:
                for (k = 0; k < x->nr_use; k++)
                    tmp[k] = LOC(u[k]);
                for (k = 0; k < x->nr_def; k++)
                    LOC(d[k]) = tmp[k];
                break;
            case SLP_MIR_CALL:
            {
                const slp_iface_struct * I = m->iface + x->aux;

                for (k = 0; k < I->nr_in; k++)
                    out[n++] = at[m->nr_slot + I->in[k] - 64];
                for (k = 0; k < I->nr_out; k++)
                    if (I->out[k] != SLP_NONE)
                        at[m->nr_slot + I->out[k] - 64] = now++;
                break;
            }
            default:
                for (k = 0; k < x->nr_use; k++)
                    out[n++] = LOC(u[k]);
                for (k = 0; k < x->nr_def; k++)
                    LOC(d[k]) = now++;
        }
    }
#undef LOC
    flint_free(reg);
    return n;
}

typedef struct
{
    slp_mir_struct m;
    uint32_t held[SHARE_SLOTS];         /* the spilled register in each slot, or SLP_NONE */
}
_share_struct;

static uint32_t
_share_new(_share_struct * S, slong slot)
{
    uint32_t v = _slp_mir_vreg(&S->m, SLP_RC_GPR);

    if (slot >= 0)
    {
        S->m.vreg[v].spill = (uint32_t) slot;
        S->held[slot] = v;
    }
    return v;
}

/* A value in a register: made, or loaded from a slot. */
static uint32_t
_share_value(_share_struct * S, flint_rand_t state)
{
    slong s = n_randint(state, S->m.nr_slot);
    uint32_t v = _share_new(S, -1);

    if (S->held[s] != SLP_NONE && n_randint(state, 5) != 0)
        _slp_mir_add(&S->m, SLP_MIR_RELOAD, 1, 0, &v)->imm = s;
    else
        _slp_mir_add(&S->m, SLP_MIR_TARGET, 1, 0, &v);
    return v;
}

/* Something that is no call: a store of v, if it is not SLP_NONE, or else of a new value, to a
 * slot, an op on one, or a copy. */
static void
_share_step(_share_struct * S, flint_rand_t state, uint32_t v)
{
    slp_mir_ptr m = &S->m;
    slong s = n_randint(state, m->nr_slot), r = n_randint(state, m->nr_slot);
    uint32_t o[4];

    switch ((v != SLP_NONE) ? 0 : n_randint(state, 5))
    {
        case 0:
        case 1:
            if (v == SLP_NONE)
                v = _share_value(S, state);
            _share_new(S, s);
            _slp_mir_add(m, SLP_MIR_SPILL, 0, 1, &v)->imm = s;
            break;
        case 2:
            v = _share_value(S, state);
            _slp_mir_add(m, SLP_MIR_TARGET, 0, 1, &v);
            break;
        case 3:
            /* (an argument of the function itself, that goes to a slot) */
            o[0] = _share_new(S, s);
            _slp_mir_add(m, SLP_MIR_IN_LOAD, 1, 0, o);
            break;
        default:
            /* two slots, or a slot and a register, to others */
            if (S->held[s] == SLP_NONE || S->held[r] == SLP_NONE || s == r)
                break;
            o[2] = S->held[s];
            o[3] = S->held[r];
            o[0] = _share_new(S, n_randint(state, 2) ? r : -1);
            o[1] = _share_new(S, n_randint(state, 2) ? s : -1);
            _slp_mir_add(m, SLP_MIR_COPY, 2, 2, o);
            if (m->vreg[o[1]].spill == SLP_NONE)
                _slp_mir_add(m, SLP_MIR_TARGET, 0, 1, o + 1);
    }
}

/* One op and its operand, if it has one (a new register, if it is a def). */
static uint32_t
_share_op(_share_struct * S, unsigned op, uint32_t v, slong imm)
{
    int def = (op == SLP_MIR_RELOAD || op == SLP_MIR_OUT_LOAD);

    if (def || v == SLP_NONE)
        v = _share_new(S, -1);
    _slp_mir_add(&S->m, op, def, !def, &v)->imm = imm;
    return v;
}

/* The value in slot s to word w. */
static void
_share_pass(_share_struct * S, slong s, slong w)
{
    _share_op(S, SLP_MIR_OUT_STORE, _share_op(S, SLP_MIR_RELOAD, SLP_NONE, s), w);
}

TEST_FUNCTION_START(slp_share, state)
{
    _share_struct S;
    slp_mir_ptr m = &S.m;
    slp_arena_struct a;
    ulong * one = flint_malloc(SHARE_LEN * sizeof(ulong)), * two = flint_malloc(SHARE_LEN * sizeof(ulong));
    slong iter, nr_saved = 0, nr_shared = 0;

    _slp_mir_init(m);
    _slp_arena_init(&a);

    for (iter = 0; iter < 20000 * flint_test_multiplier(); iter++)
    {
        slp_iface_struct I[SHARE_FUNCS];
        uint32_t in[SHARE_FUNCS][SHARE_WORDS], out[SHARE_FUNCS][SHARE_WORDS];
        slong f, k, j, n, nr_ins, len, saved, nr_call = 1 + n_randint(state, 6);

        _slp_arena_reset(&a);
        _slp_mir_reset(m, n_randint(state, 2) ? SLP_ARCH_ARM64 : SLP_ARCH_X86_64);
        m->nr_slot = 1 + n_randint(state, SHARE_SLOTS);
        m->nr_out = 1 + n_randint(state, SHARE_WORDS);
        m->iface = I;
        memset(I, 0, sizeof(I));
        for (k = 0; k < SHARE_SLOTS; k++)
            S.held[k] = SLP_NONE;

        /* functions whose arguments are in some of the words, and results in some of the others */
        for (f = 0; f < SHARE_FUNCS; f++)
        {
            I[f].in = in[f];
            I[f].out = out[f];
            for (k = 0; k < m->nr_out; k++)
                if ((j = n_randint(state, 5)) < 2)
                    in[f][I[f].nr_in++] = 64 + k;
                else if (j < 4)
                    out[f][I[f].nr_out++] = (n_randint(state, 8) == 0) ? SLP_NONE : 64 + k;
        }

        for (n = 0; n < nr_call; n++)
        {
            for (k = n_randint(state, 5); k > 0; k--)
                _share_step(&S, state, SLP_NONE);
            f = n_randint(state, SHARE_FUNCS);
            for (k = 0; k < I[f].nr_in; k++)
            {
                uint32_t v = _share_value(&S, state);

                _slp_mir_add(m, SLP_MIR_OUT_STORE, 0, 1, &v)->imm = in[f][k] - 64;
                /* (used after that too) */
                if (n_randint(state, 8) == 0)
                    _slp_mir_add(m, SLP_MIR_TARGET, 0, 1, &v);
                if (n_randint(state, 4) == 0)
                    _share_step(&S, state, SLP_NONE);
            }
            _slp_mir_add(m, SLP_MIR_CALL, 0, 0, NULL)->aux = (uint32_t) f;
            for (k = 0; k < I[f].nr_out; k++)
                if (out[f][k] != SLP_NONE && n_randint(state, 5) != 0)
                {
                    uint32_t v = _share_new(&S, -1);

                    _slp_mir_add(m, SLP_MIR_OUT_LOAD, 1, 0, &v)->imm = out[f][k] - 64;
                    if (n_randint(state, 4) == 0)
                        _share_step(&S, state, SLP_NONE);
                    if (n_randint(state, 8) == 0)
                        _slp_mir_add(m, SLP_MIR_TARGET, 0, 1, &v);
                    if (n_randint(state, 4) != 0)
                        _share_step(&S, state, v);
                }
        }
        /* what is in the slots at the end */
        for (k = 0; k < m->nr_slot; k++)
            if (S.held[k] != SLP_NONE && n_randint(state, 2))
            {
                uint32_t v = _share_new(&S, -1);

                _slp_mir_add(m, SLP_MIR_RELOAD, 1, 0, &v)->imm = k;
                _slp_mir_add(m, SLP_MIR_TARGET, 0, 1, &v);
            }

        nr_ins = m->nr_ins;
        len = _share_run(one, m);
        saved = _slp_share_slots(m, &a);
        if (len > SHARE_LEN || m->nr_ins != nr_ins - saved || _share_run(two, m) != len
                || memcmp(one, two, len * sizeof(ulong)) != 0)
            TEST_FUNCTION_FAIL("iter %wd: %wd of %wd instructions saved\n", iter, saved, nr_ins);
        nr_saved += saved;
        nr_shared += (saved != 0);
    }
    /* (that it does something) */
    if (nr_shared < iter / 4 || nr_saved < iter / 2)
        TEST_FUNCTION_FAIL("%wd programs, %wd with moves saved, %wd of them\n", iter, nr_shared, nr_saved);

    /* how much it saves: a function with arguments in words 0 and 1, and a result in word 2 */
    for (iter = 0; iter < 7; iter++)
    {
        static const slong want[7] = { 2, 4, 2, 2, 4, 8, 0 };
        uint32_t in[2] = { 64, 65 }, out[1] = { 66 }, v;
        slp_iface_struct I;
        slong k, saved;

        memset(&I, 0, sizeof(I));
        I.nr_in = 2;
        I.in = in;
        I.nr_out = 1;
        I.out = out;
        _slp_arena_reset(&a);
        _slp_mir_reset(m, SLP_ARCH_X86_64);
        m->nr_slot = 2;
        m->nr_out = 3;
        m->iface = &I;
#define MAKE(s) \
        do { \
            _slp_mir_add(m, SLP_MIR_TARGET, 1, 0, (v = _share_new(&S, -1), &v)); \
            _share_op(&S, SLP_MIR_SPILL, v, s); \
        } while (0)
#define CALL() _slp_mir_add(m, SLP_MIR_CALL, 0, 0, NULL)->aux = 0
#define USE(s) _share_op(&S, SLP_MIR_TARGET, _share_op(&S, SLP_MIR_RELOAD, SLP_NONE, s), 0)
        MAKE(0);
        switch (iter)
        {
            case 0:     /* passed, and used after the call */
                _share_pass(&S, 0, 0);
                CALL();
                USE(0);
                break;
            case 1:     /* passed twice in the same word */
                _share_pass(&S, 0, 0);
                CALL();
                _share_pass(&S, 0, 0);
                CALL();
                break;
            case 2:     /* and with another value in that word between, which is saved */
                _share_pass(&S, 0, 0);
                CALL();
                MAKE(1);
                _share_pass(&S, 1, 0);
                CALL();
                _share_pass(&S, 0, 0);
                CALL();
                break;
            case 3:     /* a result */
                CALL();
                v = _share_op(&S, SLP_MIR_OUT_LOAD, SLP_NONE, 2);
                _share_op(&S, SLP_MIR_SPILL, v, 1);
                USE(1);
                USE(0);
                break;
            case 4:     /* passed in one word once, and in another twice */
                _share_pass(&S, 0, 0);
                CALL();
                for (k = 0; k < 2; k++)
                {
                    _share_pass(&S, 0, 1);
                    CALL();
                }
                break;
            case 6:     /* a result stored to its slot after another call, which writes its word */
                CALL();
                v = _share_op(&S, SLP_MIR_OUT_LOAD, SLP_NONE, 2);
                CALL();
                _share_op(&S, SLP_MIR_SPILL, v, 1);
                USE(1);
                break;
            default:    /* that, and then another value the other way */
                _share_pass(&S, 0, 0);
                CALL();
                for (k = 0; k < 2; k++)
                {
                    _share_pass(&S, 0, 1);
                    CALL();
                }
                MAKE(1);
                _share_pass(&S, 1, 1);
                CALL();
                for (k = 0; k < 2; k++)
                {
                    _share_pass(&S, 1, 0);
                    CALL();
                }
                break;
        }
#undef MAKE
#undef CALL
#undef USE
        k = m->nr_ins;
        saved = _slp_share_slots(m, &a);
        if (saved != want[iter] || m->nr_ins != k - saved)
            TEST_FUNCTION_FAIL("case %wd: %wd saved, not %wd\n", iter, saved, want[iter]);
    }

    /* and that the compiler does it */
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_ptr g;
        slp_compiler_t c;
        slp_code_t f;
        slp_target_struct t;
        slp_opts_struct opts = { &t, 0, SLP_OBJECTIVE_DEFAULT, SLP_CALLS_ALWAYS };
        slp_func F;
        slp_val x[40], y[40], z;
        slp_arr b;
        slong k, n = 0;

        memset(&t, 0, sizeof(t));
        gr_ctx_init_limb(ctx);
        slp_compiler_init(c);
        for (iter = 0; iter < 2; iter++)
        {
            t.arch = iter ? SLP_ARCH_X86_64 : SLP_ARCH_ARM64;
            slp_init(p, ctx);
            slp_code_init(f);
            F = slp_func_new(p);
            g = slp_func_body(p, F);
            for (k = 0; k < 40; k++)
                x[k] = slp_scalar(g, SLP_MAIN);
            /* (more results than registers, which are passed on in another order) */
            slp_fit_length(g, 79, 78, 40);
            for (k = 1; k < 40; k++)
                x[k] = slp_add(g, slp_mul(g, x[k - 1], x[k - 1]), x[k]);
            slp_return_n(g, x, 40);
            b = slp_inplace(p, SLP_MAIN);
            slp_arr_len(p, b, slp_const_z64(p, 40));
            z = slp_const_z64(p, 0);
            slp_fit_length(p, 200, 200, 200);
            for (k = 0; k < 40; k++)
                x[k] = slp_load(p, b, z, k);
            slp_call(p, x, F, x);
            for (k = 0; k < 40; k++)
                y[k] = x[39 - k];
            slp_call(p, y, F, y);
            for (k = 0; k < 40; k++)
                slp_store(p, b, z, k, y[k]);
            if (slp_compile(f, c, p, &opts) != SLP_SUCCESS || c->nr_func != 1)
                TEST_FUNCTION_FAIL("not compiled\n");
            for (n = k = 0; k < c->mir.nr_ins; k++)
                n += ((c->mir.ins[k].op == SLP_MIR_SPILL || c->mir.ins[k].op == SLP_MIR_RELOAD)
                        && c->mir.ins[k].imm >= c->mir.nr_slot);
            if (n == 0)
                TEST_FUNCTION_FAIL("no value in a word as its slot\n");
            slp_code_clear(f);
            slp_clear(p);
        }
        slp_compiler_clear(c);
        gr_ctx_clear(ctx);
    }

    _slp_arena_clear(&a);
    _slp_mir_clear(m);
    flint_free(one);
    flint_free(two);
    TEST_FUNCTION_END(state);
}

#undef SHARE_SLOTS
#undef SHARE_WORDS
#undef SHARE_FUNCS
#undef SHARE_LEN

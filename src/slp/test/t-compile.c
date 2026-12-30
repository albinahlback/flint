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
#include "fmpz.h"
#include "gr.h"
#include "dfloat.h"
#include "slp.h"
#include "../jit.h"

typedef void (* _compile_boxed_fn)(uint64_t *, void * const *);

#if defined(__aarch64__) || defined(_M_ARM64)
# define _COMPILE_RUNS 1
#else
# define _COMPILE_RUNS 0
#endif

/* The options to compile with: NULL (for the host) where the code runs,
 * else for arm64, where it is only made. */
static slp_opts_srcptr
_compile_opts(void)
{
    static slp_target_struct t;
    static slp_opts_struct opts = { NULL, 0 };

    if (_COMPILE_RUNS)
        return NULL;

    t.arch = SLP_ARCH_ARM64;
    t.features = 0;
    t.model = SLP_MODEL_GENERIC;
    t.vector_bits = 0;
    opts.target = &t;
    return &opts;
}

/* Whether the words ra and rb that p returns are the same: doubles as
 * _slp_float_same (any NaN the same), others as words. */
static int
_ret_same(const slp_t p, const uint64_t * ra, const uint64_t * rb)
{
    slong ix, k;

    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == SLP_OP_RETURN)
        {
            for (k = 0; k < 2; k++)
            {
                slp_val v = p->ins[ix].in[k];

                /* (a float as its bits, zero-extended) */
                if (v != SLP_NONE && p->vals[v].type == SLP_MAIN && _slp_ctx_float(p->ctx)
                        ? !_slp_float_same_n(ra[k], rb[k], _slp_ctx_float(p->ctx))
                          || (_slp_ctx_float(p->ctx) == 32 && (rb[k] >> 32) != 0)
                        : ra[k] != rb[k])
                    return 0;
            }
            return 1;
        }

    return ra[0] == rb[0] && ra[1] == rb[1];
}

/* Whether the code of f does what slp_run does with p on nr sets of
 * arguments for spec. */
static int
_compile_agrees(const slp_code_t f, const slp_t p, const slp_randtest_spec_t spec,
        flint_rand_t state, slong nr)
{
    slp_randtest_args_t a, b;
    slong i;
    int ok = 1;

    slp_randtest_args_init(a, p);
    slp_randtest_args_init(b, p);

    for (i = 0; i < nr && ok; i++)
    {
        uint64_t ra[2] = { 0, 0 }, rb[2] = { 0, 0 };

        slp_randtest_args_rand(a, p, spec, state);
        slp_randtest_args_set(b, a);

        if (slp_run(ra, p, a->ptr, SLP_RUN_DEBUG) != GR_SUCCESS)
            flint_throw(FLINT_ERROR, "slp_run failed\n");
        ((_compile_boxed_fn) f->boxed)(rb, b->ptr);

        ok = slp_randtest_args_equal(a, b) && _ret_same(p, ra, rb);
        if (!ok)
        {
            flint_printf("arguments:\n");
            slp_randtest_args_print(a);
            flint_printf("\nafter slp_run, returning %wu, %wu:\n", (ulong) ra[0], (ulong) ra[1]);
            slp_randtest_args_print(a);
            flint_printf("\nafter the code, returning %wu, %wu:\n", (ulong) rb[0], (ulong) rb[1]);
            slp_randtest_args_print(b);
            flint_printf("\n");
        }
    }

    slp_randtest_args_clear(a);
    slp_randtest_args_clear(b);
    return ok;
}

/* Compiles p, which must be supported, and checks it against slp_run on
 * args (when the host runs the code). */
static void
_compile_check_args(slp_compiler_t c, const slp_t p, void * const * args, const char * what)
{
    slp_code_t f;
    uint64_t ra[2] = { 0, 0 }, rb[2] = { 0, 0 };

    slp_code_init(f);
    if (slp_compile(f, c, p, _compile_opts()) != SLP_SUCCESS)
    {
        slp_print(p);
        flint_throw(FLINT_ERROR, "%s: not compiled\n", what);
    }

    if (_COMPILE_RUNS)
    {
        if (slp_run(ra, p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
            flint_throw(FLINT_ERROR, "%s: slp_run failed\n", what);
        ((_compile_boxed_fn) f->boxed)(rb, args);
        if (!_ret_same(p, ra, rb))
        {
            slp_print(p);
            flint_printf("\n");
            _slp_code_print(c->code.data, c->code.len, SLP_ARCH_ARM64);
            flint_throw(FLINT_ERROR, "%s: returned %wx, %wx, expected %wx, %wx\n", what,
                    (ulong) rb[0], (ulong) rb[1], (ulong) ra[0], (ulong) ra[1]);
        }
    }

    slp_code_clear(f);
}

/* Sets p to the program (a[64], x) -> t, for t = 3 t + a[x + i] with i in
 * 0..5, from t = 0: a loop by a pointer that starts at a variable element. */
static void
_compile_from_x(slp_t p)
{
    slp_arr a = slp_input(p, SLP_MAIN);
    slp_val x = slp_scalar(p, SLP_Z64), t, u, k;
    slp_loop l;

    slp_arr_len(p, a, slp_const_z64(p, 64));
    k = slp_const_z64(p, 5);
    slp_fit_length(p, 10, 10, 10);
    t = slp_set_z64(p, slp_sub(p, x, x));
    l = slp_loop_begin(p, k, 5, 5, 1, &t);
    t = slp_loop_carried(l, 0);
    u = slp_add(p, slp_add(p, t, t), t);
    u = slp_add(p, u, slp_load(p, a, slp_add(p, x, slp_loop_index(l)), 0));
    slp_loop_end(p, l, &u, &t);
    slp_return(p, t);
}

/* Random code on carries: chains of ADC and SBB, with compares, selects,
 * min and max (which write the flags) between, and loops carrying carries
 * and ifs choosing them, nested; the values are drawn from the pools. */
typedef struct
{
    slp_ptr p;
    flint_rand_struct * state;
    slp_val n;                  /* a trip count, from 1 on */
    slp_val limb[256];
    slong nr_limb;
    slp_val carry[256];
    uint8_t chain[256];         /* made by ADC or SBB */
    slong nr_carry;
}
_flags_gen;

static slp_val
_flags_limb(_flags_gen * g)
{
    return g->limb[n_randint(g->state, g->nr_limb)];
}

static slp_val
_flags_carry(_flags_gen * g)
{
    /* (often the last, for chains) */
    slp_val c = g->carry[n_randint(g->state, 2) ? g->nr_carry - 1 : n_randint(g->state, g->nr_carry)];

    switch (n_randint(g->state, 6))
    {
        case 0: return slp_not(g->p, c);
        case 1: return slp_const_carry(g->p, (int) n_randint(g->state, 2));
        default: return c;
    }
}

static slp_val
_flags_any(_flags_gen * g, int carry)
{
    return carry ? _flags_carry(g) : _flags_limb(g);
}

/* The last carry made by ADC or SBB (or its negation), often, as the next
 * value of a loop (which then may have to be made again in the flags
 * before the end, or moved under the other condition). */
static slp_val
_flags_next(_flags_gen * g)
{
    slong k;

    if (n_randint(g->state, 2))
        for (k = g->nr_carry - 1; k >= 0; k--)
            if (g->chain[k])
                return n_randint(g->state, 3) ? g->carry[k] : slp_not(g->p, g->carry[k]);
    return _flags_carry(g);
}

static void
_flags_push(_flags_gen * g, slp_val v)
{
    if (g->p->vals[v].type == SLP_CARRY)
    {
        if (g->nr_carry < 256)
        {
            g->chain[g->nr_carry] = 0;
            g->carry[g->nr_carry++] = v;
        }
    }
    else if (g->nr_limb < 256)
        g->limb[g->nr_limb++] = v;
}

static void
_flags_block(_flags_gen * g, int depth)
{
    slp_ptr p = g->p;
    flint_rand_struct * state = g->state;
    slong steps = 1 + n_randint(state, 6), i, k;

    for (i = 0; i < steps; i++)
    {
        slp_val r, c;
        ulong kind = n_randint(state, (depth < 2) ? 10 : 8);

        slp_fit_length(p, 64, 128, 16);
        switch (kind)
        {
            case 0: case 1: case 2:
                if (n_randint(state, 2))
                    slp_adc(p, &r, &c, _flags_limb(g), _flags_limb(g), _flags_carry(g));
                else
                    slp_sbb(p, &r, &c, _flags_limb(g), _flags_limb(g), _flags_carry(g));
                _flags_push(g, r);
                _flags_push(g, c);
                if (g->nr_carry > 0 && g->carry[g->nr_carry - 1] == c)
                    g->chain[g->nr_carry - 1] = 1;
                break;
            case 3:
                switch (n_randint(state, 4))
                {
                    case 0: c = slp_lt(p, _flags_limb(g), _flags_limb(g)); break;
                    case 1: c = slp_le(p, _flags_limb(g), _flags_limb(g)); break;
                    case 2: c = slp_eq(p, _flags_limb(g), _flags_limb(g)); break;
                    default: c = slp_ne(p, _flags_limb(g), _flags_limb(g));
                }
                _flags_push(g, c);
                break;
            case 4:
                if (n_randint(state, 4))
                    _flags_push(g, slp_sel(p, _flags_carry(g), _flags_limb(g), _flags_limb(g)));
                else
                    _flags_push(g, slp_sel(p, _flags_carry(g), _flags_carry(g), _flags_carry(g)));
                break;
            case 5:
                r = n_randint(state, 2) ? slp_min(p, _flags_limb(g), _flags_limb(g))
                                        : slp_max(p, _flags_limb(g), _flags_limb(g));
                _flags_push(g, r);
                break;
            case 6: case 7:
                _flags_push(g, slp_xor(p, _flags_limb(g), _flags_limb(g)));
                break;
            case 8:
            {
                /* a loop, its first carried values carries */
                slong nr = 1 + n_randint(state, 3), nl = g->nr_limb, nc = g->nr_carry;
                slp_val init[3], next[3], res[3], trip;
                int type[3];
                slp_loop l;

                for (k = 0; k < nr; k++)
                {
                    type[k] = (k == 0 || n_randint(state, 2));
                    init[k] = _flags_any(g, type[k]);
                }
                trip = n_randint(state, 2) ? g->n : slp_const_z64(p, 1 + n_randint(state, 3));
                l = slp_loop_begin(p, trip, 1, 1, nr, init);
                for (k = 0; k < nr; k++)
                    _flags_push(g, slp_loop_carried(l, k));
                _flags_block(g, depth + 1);
                for (k = 0; k < nr; k++)
                    next[k] = type[k] ? _flags_next(g) : _flags_limb(g);
                slp_fit_length(p, 8, 16, 8);
                slp_loop_end(p, l, next, res);
                g->nr_limb = nl;
                g->nr_carry = nc;
                for (k = 0; k < nr; k++)
                    _flags_push(g, res[k]);
                break;
            }
            default:
            {
                /* an if, on a carry */
                slong nr = 1 + n_randint(state, 2), nl = g->nr_limb, nc = g->nr_carry;
                slp_val yield[2], res[2];
                int type[2];
                slp_cond h;

                for (k = 0; k < nr; k++)
                    type[k] = (int) n_randint(state, 2);
                h = slp_if(p, _flags_carry(g), nr);
                _flags_block(g, depth + 1);
                for (k = 0; k < nr; k++)
                    yield[k] = _flags_any(g, type[k]);
                g->nr_limb = nl;
                g->nr_carry = nc;
                slp_fit_length(p, 8, 16, 8);
                slp_else(p, h, yield);
                _flags_block(g, depth + 1);
                for (k = 0; k < nr; k++)
                    yield[k] = _flags_any(g, type[k]);
                g->nr_limb = nl;
                g->nr_carry = nc;
                slp_fit_length(p, 8, 16, 8);
                slp_fi(p, h, yield, res);
                for (k = 0; k < nr; k++)
                    _flags_push(g, res[k]);
            }
        }
    }
}

/* A random loop for unrolling: a straight body loading from inputs A[0]
 * and A[1] and in-place A[3], and storing to output A[2] and A[3], at the
 * index plus small offsets (rarely too far for unrolling), with ADC and
 * SBB chains through a carried carry, products, selects and compares; its
 * trip count n has random loop facts, and is the constant *cn if that is
 * set (to at least 0).  The arrays hold n + 32 limbs. */
static void
_unroll_program(slp_t p, gr_ctx_t limb, flint_rand_t state, int32_t * min, int32_t * mult,
        int64_t * cn)
{
    slp_arr A[4];
    slp_val n, len, x, cin, lv[64], cv[64], init[3], next[3], res[3], r, cy, ret[2];
    slong nl = 0, nc = 0, nr, k, steps, i;
    int type[3];
    slp_loop l;

    slp_init(p, limb);
    slp_fit_length(p, 256, 512, 64);
    A[0] = slp_input(p, SLP_MAIN);
    A[1] = slp_input(p, SLP_MAIN);
    A[2] = slp_output(p, SLP_MAIN);
    A[3] = slp_inplace(p, SLP_MAIN);
    n = slp_scalar(p, SLP_Z64);
    len = slp_scalar(p, SLP_Z64);
    x = slp_scalar(p, SLP_MAIN);
    cin = slp_scalar(p, SLP_CARRY);
    for (k = 0; k < 4; k++)
        slp_arr_len(p, A[k], len);

    *min = (int32_t) n_randint(state, 6);
    *mult = (int32_t) 1 << n_randint(state, 4);
    *cn = -1;
    if (n_randint(state, 4) == 0)
    {
        do
            *cn = *mult * (int64_t) n_randint(state, 64 / *mult + 1);
        while (*cn < *min);
        n = slp_const_z64(p, *cn);
    }
    nr = n_randint(state, 4);
    for (k = 0; k < nr; k++)
    {
        type[k] = (k == 0) ? (int) n_randint(state, 4) != 0 : (int) n_randint(state, 2);
        init[k] = type[k] ? (n_randint(state, 2) ? cin : slp_const_carry(p, (int) n_randint(state, 2)))
                          : (n_randint(state, 2) ? x : slp_const_main(p, (ulong []) { n_randtest(state) }));
    }
    l = slp_loop_begin(p, n, *min, *mult, nr, init);
    lv[nl++] = x;
    lv[nl++] = slp_const_main(p, (ulong []) { 0 });
    cv[nc++] = cin;
    for (k = 0; k < nr; k++)
    {
        if (type[k])
            cv[nc++] = slp_loop_carried(l, k);
        else
            lv[nl++] = slp_loop_carried(l, k);
    }

#define LIMB lv[n_randint(state, nl)]
#define CARRY (n_randint(state, 2) ? cv[nc - 1] : cv[n_randint(state, nc)])
#define OFF ((int32_t) (n_randint(state, 16) ? n_randint(state, 4) : 28 + n_randint(state, 4)))
    steps = 1 + n_randint(state, n_randint(state, 2) ? 8 : 30);
    for (i = 0; i < steps && nl < 60 && nc < 60; i++)
    {
        switch (n_randint(state, 9))
        {
            case 0: case 1:
                r = slp_load(p, A[(slong []) { 0, 1, 3 }[n_randint(state, 3)]], l.index, OFF);
                lv[nl++] = r;
                break;
            case 2:
                slp_store(p, A[2 + n_randint(state, 2)], l.index, OFF, LIMB);
                break;
            case 3: case 4:
                if (n_randint(state, 2))
                    slp_adc(p, &r, &cy, LIMB, LIMB, CARRY);
                else
                    slp_sbb(p, &r, &cy, LIMB, LIMB, CARRY);
                lv[nl++] = r;
                cv[nc++] = cy;
                break;
            case 5:
                slp_mulfull(p, &r, &cy, LIMB, LIMB);
                lv[nl++] = r;
                lv[nl++] = cy;
                break;
            case 6:
                r = n_randint(state, 2) ? slp_add(p, LIMB, LIMB) : slp_xor(p, LIMB, LIMB);
                lv[nl++] = r;
                break;
            case 7:
                r = slp_sel(p, CARRY, LIMB, LIMB);
                lv[nl++] = r;
                break;
            default:
                cy = slp_lt(p, LIMB, LIMB);
                cv[nc++] = cy;
        }
    }
    for (k = 0; k < nr; k++)
        next[k] = type[k] ? CARRY : LIMB;
    slp_loop_end(p, l, next, res);
    for (k = 0; k < 2; k++)
        ret[k] = (k < nr && n_randint(state, 4)) ? res[k] : x;
    for (k = 0; k < 2; k++)
        if (p->vals[ret[k]].type == SLP_CARRY)
            ret[k] = slp_sel(p, ret[k], slp_const_main(p, (ulong []) { 1 }), slp_const_main(p, (ulong []) { 0 }));
    slp_return2(p, ret[0], ret[1]);
#undef LIMB
#undef CARRY
#undef OFF
}

/* Doubles *****************************************************************/

/* special doubles and some others */
static const uint64_t _compile_dbl[] = {
    UINT64_C(0x0000000000000000), UINT64_C(0x8000000000000000),     /* +-0 */
    UINT64_C(0x0000000000000001), UINT64_C(0x8000000000000001),     /* +-least subnormal */
    UINT64_C(0x000fffffffffffff), UINT64_C(0x0010000000000000),     /* largest subnormal, least normal */
    UINT64_C(0x3ff0000000000000), UINT64_C(0xbff0000000000000),     /* +-1 */
    UINT64_C(0x3ff8000000000000), UINT64_C(0xc00c000000000000),     /* 1.5, -3.5 */
    UINT64_C(0x3fb999999999999a), UINT64_C(0x4340000000000001),     /* 0.1, 2^53 + 2 */
    UINT64_C(0x7fefffffffffffff), UINT64_C(0xffefffffffffffff),     /* +-max */
    UINT64_C(0x7ff0000000000000), UINT64_C(0xfff0000000000000),     /* +-inf */
    UINT64_C(0x7ff8000000000000), UINT64_C(0xfff4000000000001),     /* NaNs */
};

#define _COMPILE_NR_DBL ((slong) (sizeof(_compile_dbl) / sizeof(_compile_dbl[0])))

/* A target the doubles are compiled for: with opts, for arch, its code run
 * if runs. */
typedef struct
{
    slp_opts_srcptr opts;
    slp_arch_t arch;
    int runs;
}
_compile_tgt;

/* The features of x86-64 that doubles need */
#define _COMPILE_X86_FP (SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA)

/* Whether every instruction of the x86-64 code of c is one the
 * disassembler reads. */
static int
_compile_x86_readable(const slp_compiler_t c)
{
    size_t at = 0;
    char s[128];

    while (at < c->code.len)
    {
        at += _slp_x86_disasm(s, sizeof(s), c->code.data + at, c->code.len - at);
        if (s[0] == '.')
            return 0;
    }
    return 1;
}

/* Whether every word of the arm64 code of c is an instruction the
 * disassembler reads (as hardware may run some encodings that are not). */
static int
_compile_a64_readable(const slp_compiler_t c)
{
    size_t at;
    char s[128];

    for (at = 0; at + 4 <= c->code.len; at += 4)
    {
        uint32_t w;

        memcpy(&w, c->code.data + at, 4);
        if (_slp_arm64_disasm(s, sizeof(s), w) != 1)
            return 0;
    }
    return 1;
}

/* Compiles p for T, and where it runs, runs it on each of the n sets of
 * nr_args arguments at args, checking it against slp_run. */
static void
_compile_check_many(slp_compiler_t c, const _compile_tgt * T, const slp_t p,
        void * const * args, slong nr_args, slong n, const char * what)
{
    slp_code_t f;
    slong k;

    slp_code_init(f);
    if (slp_compile(f, c, p, T->opts) != SLP_SUCCESS)
    {
        slp_print(p);
        flint_throw(FLINT_ERROR, "%s: not compiled\n", what);
    }
    if (T->arch == SLP_ARCH_ARM64 && !_compile_a64_readable(c))
    {
        _slp_code_print(c->code.data, c->code.len, T->arch);
        flint_throw(FLINT_ERROR, "%s: code the disassembler does not read\n", what);
    }
    if (T->arch == SLP_ARCH_X86_64 && !_compile_x86_readable(c))
    {
        _slp_code_print(c->code.data, c->code.len, T->arch);
        flint_throw(FLINT_ERROR, "%s: code the disassembler does not read\n", what);
    }

    for (k = 0; k < n && T->runs; k++)
    {
        uint64_t ra[2] = { 0, 0 }, rb[2] = { 0, 0 };

        if (slp_run(ra, p, args + k * nr_args, SLP_RUN_DEBUG) != GR_SUCCESS)
            flint_throw(FLINT_ERROR, "%s: slp_run failed\n", what);
        ((_compile_boxed_fn) f->boxed)(rb, args + k * nr_args);
        if (!_ret_same(p, ra, rb))
        {
            slong j;

            slp_print(p);
            flint_printf("\n");
            _slp_code_print(c->code.data, c->code.len, T->arch);
            for (j = 0; j < nr_args; j++)
                flint_printf("argument %wd: %016wx\n", j, *(const ulong *) args[k * nr_args + j]);
            flint_throw(FLINT_ERROR, "%s: returned %wx, %wx, expected %wx, %wx\n", what,
                    (ulong) rb[0], (ulong) rb[1], (ulong) ra[0], (ulong) ra[1]);
        }
    }

    slp_code_clear(f);
}

/* Empties the programs of c, which hold the MAIN constants of ctx, before
 * ctx is cleared. */
static void
_compile_drop(slp_compiler_t c, gr_ctx_t ctx)
{
    _slp_reset(&c->work, ctx);
    _slp_reset(&c->tmp, ctx);
}

/* Constants out of loops (_slp_isel_hoist): a loop over doubles making
 * constants of more than one instruction (through a general register),
 * two of them sharing their low 32 bits (so that merged, they would share
 * a tied movk on arm64), one twice, and one the initial value of what it
 * carries, its result when it runs no times (made on the exit path): as
 * slp_run for 0 to 16 iterations, and none of those instructions is left
 * in a loop (from a label to a branch back to it; unrolling may make the
 * loop two, each with its own constants). */
static void
_compile_hoisted(slp_compiler_t c, const _compile_tgt * T, flint_rand_t state)
{
    static const uint64_t w[] = {
        UINT64_C(0x3fd5555555555555), UINT64_C(0x4000123400005678),
        UINT64_C(0x4010123400005678), UINT64_C(0x3fb999999999999a),
        UINT64_C(0x4000123400005678)
    };
    static const int64_t ns[] = { 0, 1, 2, 3, 7, 16 };
    gr_ctx_t ctx;
    slp_t p;
    slp_arr xp, yp;
    slp_val n, k[5], x, y, s, res;
    slp_loop l;
    double xs[16], ys[16];
    void * args[3 * 6];
    slong i, ix, nr_loops;

    GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
    slp_init(p, ctx);
    slp_fit_length(p, 64, 64, 8);
    xp = slp_input(p, SLP_MAIN);
    yp = slp_output(p, SLP_MAIN);
    n = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, xp, n);
    slp_arr_len(p, yp, n);
    for (i = 0; i < 5; i++)
    {
        double d;

        memcpy(&d, w + i, 8);
        k[i] = slp_const_main(p, &d);
    }

    l = slp_loop_begin(p, n, 0, 1, 1, k);
    s = slp_loop_carried(l, 0);
    x = slp_load(p, xp, l.index, 0);
    y = slp_add(p, slp_mul(p, slp_add(p, slp_mul(p, x, k[1]), k[2]), x), k[3]);
    slp_store(p, yp, l.index, 0, slp_mul(p, y, k[4]));
    s = slp_fma(p, s, k[3], y);
    slp_loop_end(p, l, &s, &res);
    slp_return(p, res);

    for (i = 0; i < 16; i++)
        xs[i] = (double) n_randint(state, 1000) / 500 - 1;
    for (i = 0; i < 6; i++)
    {
        args[3 * i] = xs;
        args[3 * i + 1] = ys;
        args[3 * i + 2] = (void *) (ns + i);
    }
    _compile_check_many(c, T, p, args, 3, 6, "constants out of loops");

    /* (c holds the code of the last compile): each loop, from a label to
       a branch back to it */
    nr_loops = 0;
    for (ix = 0; ix < c->mir.nr_ins; ix++)
    {
        const slp_mins_struct * z = c->mir.ins + ix;
        slong j, t;

        if (z->op < SLP_MIR_TARGET || !(_slp_mop_info(&c->mir, z->op)->flags & SLP_MOP_BRANCH))
            continue;
        for (j = 0; j < ix && !(c->mir.ins[j].op == SLP_MIR_LABEL && c->mir.ins[j].aux == z->aux); j++)
            ;
        if (j == ix)
            continue;
        nr_loops++;
        for (t = j; t < ix; t++)
        {
            unsigned op = c->mir.ins[t].op;

            if (T->arch == SLP_ARCH_ARM64 ? (op == A64M_MOVK || op == A64M_FMOVDX) : op == X86M_VMOVQ_XR)
            {
                _slp_mir_print(&c->mir);
                flint_throw(FLINT_ERROR, "constants out of loops: one made in a loop\n");
            }
        }
    }
    if (nr_loops == 0)
        flint_throw(FLINT_ERROR, "constants out of loops: no loop\n");

    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
}

/* Relaxations: with all of them, exact instructions compute as slp_run,
 * on every special triple, for programs each relaxation would rewrite
 * otherwise; and the code contracts a b + c (rounding once) and divides
 * by 10 as a product by 0.1. */
static void
_compile_relaxed(slp_compiler_t c, const _compile_tgt * T)
{
    slp_opts_struct o = { NULL, 0 };
    _compile_tgt R = *T;
    gr_ctx_t ctx;
    slong nd = _COMPILE_NR_DBL, i, j, k, l, n = 0;
    void ** args = flint_malloc(3 * nd * nd * nd * sizeof(void *));

    if (T->opts != NULL)
        o = *T->opts;
    o.fp = SLP_FP_FINITE | SLP_FP_NO_SIGNED_ZEROS | SLP_FP_REASSOC
         | SLP_FP_RECIP | SLP_FP_CONTRACT;
    R.opts = &o;
    GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));

    for (i = 0; i < nd; i++)
        for (j = 0; j < nd; j++)
            for (k = 0; k < nd; k++)
            {
                args[3 * n] = (void *) (_compile_dbl + i);
                args[3 * n + 1] = (void *) (_compile_dbl + j);
                args[3 * n + 2] = (void *) (_compile_dbl + k);
                n++;
            }

    for (l = 0; l < 6; l++)
    {
        slp_t p;
        slp_val x, y, z, r, s;
        double three = 3.0, zero = 0.0;

        slp_init(p, ctx);
        slp_fit_length(p, 8, 16, 0);
        x = slp_scalar(p, SLP_MAIN);
        y = slp_scalar(p, SLP_MAIN);
        z = slp_scalar(p, SLP_MAIN);
        slp_exact_begin(p);
        switch (l)
        {
            case 0: r = slp_add(p, slp_mul(p, x, y), z); s = slp_sub(p, z, slp_mul(p, x, slp_const_main(p, &three))); break;
            case 1: r = slp_sub(p, x, x); s = slp_div(p, y, y); break;
            case 2: r = slp_add(p, slp_div(p, x, y), slp_div(p, z, y)); s = slp_div(p, x, slp_const_main(p, &three)); break;
            case 3: r = slp_mul(p, x, slp_const_main(p, &zero)); s = slp_add(p, y, slp_const_main(p, &zero)); break;
            case 4: r = slp_eq(p, x, x); s = slp_le(p, y, y); break;
            default: r = slp_ne(p, x, x); s = slp_sub(p, slp_mul(p, x, y), slp_const_main(p, &three)); break;
        }
        slp_exact_end(p);
        slp_return2(p, r, s);
        _compile_check_many(c, &R, p, args, 3, n, "relaxed: exact");
        slp_clear(p);
    }

    /* relaxed MIN and MAX (one vminsd on x86-64), up to the sign of 0, and
       EQ and NE (by vucomisd), on finite special pairs */
    for (l = 0; l < 4; l++)
    {
        slp_code_t f;
        slp_t p;
        slp_val x, y;
        slong ix, nr_op = 0;

        slp_code_init(f);
        slp_init(p, ctx);
        slp_fit_length(p, 8, 8, 0);
        x = slp_scalar(p, SLP_MAIN);
        y = slp_scalar(p, SLP_MAIN);
        slp_return(p, (l == 0) ? slp_min(p, x, y) : (l == 1) ? slp_max(p, x, y)
                    : (l == 2) ? slp_eq(p, x, y) : slp_ne(p, x, y));
        if (slp_compile(f, c, p, &o) != SLP_SUCCESS)
            flint_throw(FLINT_ERROR, "relaxed: min, max, eq, ne not compiled\n");

        for (ix = 0; ix < c->mir.nr_ins; ix++)
        {
            unsigned op = c->mir.ins[ix].op;

            nr_op += (l < 2) ? (op == X86M_VMINSD || op == X86M_VMAXSD)
                             : (op == X86M_VCMPSD || op == X86M_VCMPK);
        }
        if (T->arch == SLP_ARCH_X86_64 && nr_op != ((l < 2) ? 1 : 0))
        {
            _slp_code_print(c->code.data, c->code.len, T->arch);
            flint_throw(FLINT_ERROR, "relaxed: min, max, eq, ne %wd: %wd ops\n", l, nr_op);
        }

        for (i = 0; i < nd && R.runs; i++)
            for (j = 0; j < nd; j++)
            {
                uint64_t ra[2] = { 0, 0 }, rb[2] = { 0, 0 };
                void * a2[2] = { (void *) (_compile_dbl + i), (void *) (_compile_dbl + j) };

                if (((_compile_dbl[i] >> 52) & 0x7ff) == 0x7ff || ((_compile_dbl[j] >> 52) & 0x7ff) == 0x7ff)
                    continue;
                GR_MUST_SUCCEED(slp_run(ra, p, a2, SLP_RUN_DEBUG));
                ((_compile_boxed_fn) f->boxed)(rb, a2);
                if (ra[0] != rb[0] && !(l < 2 && (ra[0] << 1) == 0 && (rb[0] << 1) == 0))
                {
                    slp_print(p);
                    _slp_code_print(c->code.data, c->code.len, T->arch);
                    flint_throw(FLINT_ERROR, "relaxed: min, max, eq, ne %wd on %016wx, %016wx: %wx, expected %wx\n",
                            l, (ulong) _compile_dbl[i], (ulong) _compile_dbl[j], (ulong) rb[0], (ulong) ra[0]);
                }
            }
        slp_clear(p);
        slp_code_clear(f);
    }

    /* relaxed */
    {
        slp_code_t f;
        slp_t p;
        double ab = 1 + 0x1p-52, cc = -(1 + 0x1p-51), ten = 10.0, xt = 3.0, rr[2];
        void * a1[3] = { &ab, &ab, &cc };
        void * a2[1] = { &xt };
        slp_val x, y, z;

        slp_code_init(f);
        slp_init(p, ctx);
        slp_fit_length(p, 8, 16, 0);
        x = slp_scalar(p, SLP_MAIN);
        y = slp_scalar(p, SLP_MAIN);
        z = slp_scalar(p, SLP_MAIN);
        slp_return(p, slp_add(p, slp_mul(p, x, y), z));
        if (slp_compile(f, c, p, &o) != SLP_SUCCESS)
            flint_throw(FLINT_ERROR, "relaxed: fma not compiled\n");
        if (R.runs)
        {
            ((_compile_boxed_fn) f->boxed)((uint64_t *) rr, a1);
            if (rr[0] != 0x1p-104)
                flint_throw(FLINT_ERROR, "relaxed: a b + c is %a, not rounded once\n", rr[0]);
        }
        slp_clear(p);

        slp_init(p, ctx);
        slp_fit_length(p, 8, 16, 0);
        x = slp_scalar(p, SLP_MAIN);
        slp_return(p, slp_div(p, x, slp_const_main(p, &ten)));
        if (slp_compile(f, c, p, &o) != SLP_SUCCESS)
            flint_throw(FLINT_ERROR, "relaxed: x / 10 not compiled\n");
        if (R.runs)
        {
            ((_compile_boxed_fn) f->boxed)((uint64_t *) rr, a2);
            /* (3 / 10 rounds to the double below 0.3, 3 * 0.1 above) */
            if (rr[0] != 3 * 0.1 || rr[0] == 3 / ten)
                flint_throw(FLINT_ERROR, "relaxed: 3 / 10 is %a\n", rr[0]);
        }
        slp_clear(p);
        slp_code_clear(f);
    }

    flint_free(args);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
}

static void
_compile_doubles(slp_compiler_t c, const _compile_tgt * T, flint_rand_t state)
{
    gr_ctx_t ctx;
    slong nd = _COMPILE_NR_DBL, it;

    GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));

    /* every operation on all special values (and FMA on all triples), as
       slp_run */
    {
        static const slp_op_t ops[] = {
            SLP_OP_ADD, SLP_OP_SUB, SLP_OP_MUL, SLP_OP_DIV, SLP_OP_MIN, SLP_OP_MAX,
            SLP_OP_EQ, SLP_OP_NE, SLP_OP_LT, SLP_OP_LE, SLP_OP_NEG, SLP_OP_ABS,
            SLP_OP_SQRT, SLP_OP_INV, SLP_OP_SQR, SLP_OP_FMA
        };
        void ** args = flint_malloc(3 * nd * nd * nd * sizeof(void *));
        slong i, j, k, l;

        for (l = 0; l < (slong) (sizeof(ops) / sizeof(ops[0])); l++)
        {
            slp_t p;
            slp_val x, y, z, r;
            slong n = 0;

            slp_init(p, ctx);
            slp_fit_length(p, 4, 4, 0);
            x = slp_scalar(p, SLP_MAIN);
            y = slp_scalar(p, SLP_MAIN);
            z = slp_scalar(p, SLP_MAIN);
            switch (ops[l])
            {
                case SLP_OP_ADD: r = slp_add(p, x, y); break;
                case SLP_OP_SUB: r = slp_sub(p, x, y); break;
                case SLP_OP_MUL: r = slp_mul(p, x, y); break;
                case SLP_OP_DIV: r = slp_div(p, x, y); break;
                case SLP_OP_MIN: r = slp_min(p, x, y); break;
                case SLP_OP_MAX: r = slp_max(p, x, y); break;
                case SLP_OP_EQ:  r = slp_eq(p, x, y); break;
                case SLP_OP_NE:  r = slp_ne(p, x, y); break;
                case SLP_OP_LT:  r = slp_lt(p, x, y); break;
                case SLP_OP_LE:  r = slp_le(p, x, y); break;
                case SLP_OP_NEG: r = slp_neg(p, x); break;
                case SLP_OP_ABS: r = slp_abs(p, x); break;
                case SLP_OP_SQRT: r = slp_sqrt(p, x); break;
                case SLP_OP_INV: r = slp_inv(p, x); break;
                case SLP_OP_SQR: r = slp_sqr(p, x); break;
                default:         r = slp_fma(p, x, y, z); break;
            }
            slp_return(p, r);

            for (i = 0; i < nd; i++)
                for (j = 0; j < nd; j++)
                    for (k = 0; k < (ops[l] == SLP_OP_FMA ? nd : 1); k++)
                    {
                        args[3 * n] = (void *) (_compile_dbl + i);
                        args[3 * n + 1] = (void *) (_compile_dbl + j);
                        args[3 * n + 2] = (void *) (_compile_dbl + k);
                        n++;
                    }
            _compile_check_many(c, T, p, args, 3, n, "doubles: special values");
            slp_clear(p);
        }

        flint_free(args);
    }

    /* fma rounds once: (1 + 2^-52)^2 - (1 + 2^-51) is 2^-104 */
    {
        slp_t p;
        uint64_t a = UINT64_C(0x3ff0000000000001), b = UINT64_C(0xbff0000000000002);
        void * args[3] = { &a, &a, &b };
        slp_val x, y, z;

        slp_init(p, ctx);
        slp_fit_length(p, 4, 4, 0);
        x = slp_scalar(p, SLP_MAIN);
        y = slp_scalar(p, SLP_MAIN);
        z = slp_scalar(p, SLP_MAIN);
        slp_return(p, slp_fma(p, x, y, z));
        _compile_check_many(c, T, p, args, 3, 1, "doubles: fma");
        {
            uint64_t r[2];

            GR_MUST_SUCCEED(slp_run(r, p, args, SLP_RUN_DEBUG));
            if (r[0] != UINT64_C(0x3970000000000000))
                flint_throw(FLINT_ERROR, "doubles: slp_run fma %wx\n", (ulong) r[0]);
        }
        slp_clear(p);
    }

    /* FMA with NEGs of its operands (mask m: of x, y, z), folded into
       fmsub, fnmadd, fnmsub (vfmsub231sd, ...), as slp_run on every
       special triple; none left */
    {
        void ** args = flint_malloc(3 * nd * nd * nd * sizeof(void *));
        slong i, j, k, n = 0, m;

        for (i = 0; i < nd; i++)
            for (j = 0; j < nd; j++)
                for (k = 0; k < nd; k++)
                {
                    args[3 * n] = (void *) (_compile_dbl + i);
                    args[3 * n + 1] = (void *) (_compile_dbl + j);
                    args[3 * n + 2] = (void *) (_compile_dbl + k);
                    n++;
                }

        for (m = 1; m < 8; m++)
        {
            slp_t p;
            slp_val x, y, z;
            slong ix, nr_neg = 0, nr_fma = 0;
            int np = ((m & 1) != 0) ^ ((m & 2) != 0), nc = (m & 4) != 0;
            unsigned want;

            slp_init(p, ctx);
            slp_fit_length(p, 8, 8, 0);
            x = slp_scalar(p, SLP_MAIN);
            y = slp_scalar(p, SLP_MAIN);
            z = slp_scalar(p, SLP_MAIN);
            if (m & 1) x = slp_neg(p, x);
            if (m & 2) y = slp_neg(p, y);
            if (m & 4) z = slp_neg(p, z);
            slp_return(p, slp_fma(p, x, y, z));
            _compile_check_many(c, T, p, args, 3, n, "doubles: fma of negations");

            if (T->arch == SLP_ARCH_ARM64)
                want = nc ? (np ? A64M_FNMADD : A64M_FNMSUB) : (np ? A64M_FMSUB : A64M_FMADD);
            else
                want = np ? (nc ? X86M_VFNMSUB : X86M_VFNMADD) : (nc ? X86M_VFMSUB : X86M_VFMADD);
            for (ix = 0; ix < c->mir.nr_ins; ix++)
            {
                unsigned op = c->mir.ins[ix].op;

                nr_neg += (T->arch == SLP_ARCH_ARM64) ? (op == A64M_FNEG) : (op == X86M_VXORPD);
                nr_fma += (op == want);
            }
            if (nr_neg != 0 || nr_fma != 1)
            {
                slp_print(p);
                _slp_code_print(c->code.data, c->code.len, T->arch);
                flint_throw(FLINT_ERROR, "doubles: fma of negations %wd: %wd negations, %wd of the op\n",
                        m, nr_neg, nr_fma);
            }
            slp_clear(p);
        }

        flint_free(args);
    }

    /* conversions: to Z64 toward zero (in range), from Z64 to nearest */
    {
        static const double d[] = { 0.0, -0.0, 0.5, -0.5, 1.5, -2.5, 1e18, -1e18,
            9223372036854774784.0, -9223372036854775808.0, 4503599627370497.5 };
        static const int64_t z[] = { 0, 1, -1, INT64_MAX, INT64_MIN, (INT64_C(1) << 53) + 1,
            -(INT64_C(1) << 53) - 1, INT64_C(0x7ffffffffffffdff) };
        void * args[11];
        slp_t p;
        slong k;

        slp_init(p, ctx);
        slp_fit_length(p, 4, 4, 0);
        slp_return(p, slp_get_z64(p, slp_scalar(p, SLP_MAIN)));
        for (k = 0; k < 11; k++)
            args[k] = (void *) (d + k);
        _compile_check_many(c, T, p, args, 1, 11, "doubles: get_z64");
        slp_clear(p);

        slp_init(p, ctx);
        slp_fit_length(p, 4, 4, 0);
        slp_return(p, slp_set_z64(p, slp_scalar(p, SLP_Z64)));
        for (k = 0; k < 8; k++)
            args[k] = (void *) (z + k);
        _compile_check_many(c, T, p, args, 1, 8, "doubles: set_z64");
        slp_clear(p);
    }

    /* MUL_2EXP and DIV_2EXP by counts in a register and constant, around
       where the steps of their lowering change */
    {
        static const int64_t ks[] = { 0, 1, 52, 53, 54, 968, 969, 970, 1021, 1022, 1023,
            1024, 1025, 1073, 1074, 1075, 1076, 1077, 1938, 1991, 1992, 2045, 2046, 2047,
            2097, 2098, 2099, 2100, 2199, 2200, 2201, 3069, 3070, 100000, INT64_C(1) << 40,
            INT64_MAX };
        static const uint64_t more[4] = { UINT64_C(0x0008000000000001), UINT64_C(0x0000000000000003),
            UINT64_C(0x3ff0000000000001), UINT64_C(0x001fffffffffffff) };
        slong nk = sizeof(ks) / sizeof(ks[0]), i, k, n = 0;
        void ** args = flint_malloc(2 * (nd + 4) * nk * sizeof(void *));
        int div;

        for (i = 0; i < nd + 4; i++)
            for (k = 0; k < nk; k++)
            {
                args[2 * n] = (void *) ((i < nd) ? _compile_dbl + i : more + (i - nd));
                args[2 * n + 1] = (void *) (ks + k);
                n++;
            }

        for (div = 0; div < 2; div++)
        {
            slp_t p;
            slp_val x, e;

            slp_init(p, ctx);
            slp_fit_length(p, 4, 4, 0);
            x = slp_scalar(p, SLP_MAIN);
            e = slp_scalar(p, SLP_Z64);
            slp_return(p, div ? slp_div_2exp(p, x, e) : slp_mul_2exp(p, x, e));
            _compile_check_many(c, T, p, args, 2, n, "doubles: 2exp");
            slp_clear(p);
        }

        for (div = 0; div < 2; div++)
            for (k = 0; k < nk; k++)
            {
                slp_t p;
                slp_val x, e;

                slp_init(p, ctx);
                slp_fit_length(p, 4, 4, 0);
                x = slp_scalar(p, SLP_MAIN);
                (void) slp_scalar(p, SLP_Z64);
                e = slp_const_z64(p, ks[k]);
                slp_return(p, div ? slp_div_2exp(p, x, e) : slp_mul_2exp(p, x, e));
                /* (the count argument is not read) */
                _compile_check_many(c, T, p, args + 2 * k, 2 * nk, nd + 4, "doubles: 2exp by a constant");
                slp_clear(p);
            }

        flint_free(args);
    }

    /* returned doubles moved to d0, d1 (xmm0, xmm1) in every way, and
       mixed with a word (returned in x0, x1; rax and xmm0) */
    {
        int i, j;
        double x[3] = { 1.25, -2.5, 3.75 };
        int64_t z = -77;
        void * args[4] = { x, x + 1, x + 2, &z };

        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
            {
                slp_t p;
                slp_val v[4];

                slp_init(p, ctx);
                slp_fit_length(p, 4, 4, 0);
                v[0] = slp_scalar(p, SLP_MAIN);
                v[1] = slp_scalar(p, SLP_MAIN);
                v[2] = slp_scalar(p, SLP_MAIN);
                v[3] = slp_scalar(p, SLP_Z64);
                slp_return2(p, v[i], v[j]);
                _compile_check_many(c, T, p, args, 4, 1, "doubles: returns");
                slp_clear(p);
            }
    }

    /* arguments past what registers hold, of both kinds in any order */
    for (it = 0; it < 20 * flint_test_multiplier(); it++)
    {
        slp_t p;
        slp_val v[30], sd, sz, t;
        double xd[30];
        int64_t xz[30];
        void * args[30];
        int isd[30];
        slong k, n = 1 + n_randint(state, 30);

        slp_init(p, ctx);
        slp_fit_length(p, 4 * n + 8, 8 * n + 8, 0);
        for (k = 0; k < n; k++)
        {
            isd[k] = n_randint(state, 2);
            v[k] = slp_scalar(p, isd[k] ? SLP_MAIN : SLP_Z64);
            xd[k] = (double) n_randint(state, 1000) / 8 - 60;
            xz[k] = (int64_t) n_randint(state, 1000) - 500;
            args[k] = isd[k] ? (void *) (xd + k) : (void *) (xz + k);
        }
        sd = sz = SLP_NONE;
        for (k = 0; k < n; k++)
        {
            /* (by k + 1, so that each argument tells) */
            if (isd[k])
            {
                double m = (double) (k + 1);

                t = slp_mul(p, v[k], slp_const_main(p, &m));
                sd = (sd == SLP_NONE) ? t : slp_add(p, sd, t);
            }
            else
            {
                t = slp_mul(p, v[k], slp_const_z64(p, k + 1));
                sz = (sz == SLP_NONE) ? t : slp_add(p, sz, t);
            }
        }
        if (sd == SLP_NONE)
        {
            double h = 0.5;

            sd = slp_const_main(p, &h);
        }
        if (sz == SLP_NONE)
            sz = slp_const_z64(p, 3);
        slp_return2(p, sd, sz);
        _compile_check_many(c, T, p, args, n, 1, "doubles: arguments");
        slp_clear(p);
    }

    /* more live doubles than registers: some spilled, and on arm64 d8 to
       d15 used (and saved), on x86-64 with AVX-512 xmm16 to xmm31 */
    {
        slp_t p;
        slp_arr a;
        slp_val v[48], s, t;
        double x[48];
        int64_t nn = 48;
        void * args[2] = { x, &nn };
        slong k, n = 48, nr_d8 = 0;

        for (k = 0; k < n; k++)
            x[k] = 1.0 + (double) k / 64;

        slp_init(p, ctx);
        slp_fit_length(p, 8 * n, 8 * n, 0);
        a = slp_input(p, SLP_MAIN);
        slp_arr_len(p, a, slp_scalar(p, SLP_Z64));
        for (k = 0; k < n; k++)
            v[k] = slp_sqrt(p, slp_load(p, a, slp_const_z64(p, k), 0));
        /* (each is read again at the end, after all are made) */
        s = v[0];
        for (k = 1; k < n; k++)
            s = slp_fma(p, v[k], v[k - 1], s);
        t = v[n - 1];
        for (k = n - 2; k >= 0; k--)
            t = slp_sub(p, slp_mul(p, t, v[k]), v[(k + 7) % n]);
        slp_return2(p, s, t);
        _compile_check_many(c, T, p, args, 2, 1, "doubles: pressure");
        for (k = 0; k < c->mir.nr_vreg; k++)
            nr_d8 += (c->mir.vreg[k].cls == SLP_RC_FPR
                      && c->mir.vreg[k].reg >= SLP_FPR0 + (T->arch == SLP_ARCH_ARM64 ? 8 : 16)
                      && c->mir.vreg[k].reg < SLP_FPR0 + (T->arch == SLP_ARCH_ARM64 ? 16 : 32));
        if (c->mir.nr_slot == 0 || ((T->arch == SLP_ARCH_ARM64
                || (T->opts->target->features & SLP_X86_EVEX)) ? nr_d8 == 0 : nr_d8 != 0))
            flint_throw(FLINT_ERROR, "doubles: pressure: %wd slots, %wd in d8 to d15 (xmm16 to xmm31)\n",
                    (slong) c->mir.nr_slot, nr_d8);
        slp_clear(p);
    }

    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
}

/* Floats ******************************************************************/

/* special floats and some others */
static const uint32_t _compile_flt[] = {
    0x00000000, 0x80000000,     /* +-0 */
    0x00000001, 0x80000001,     /* +-least subnormal */
    0x007fffff, 0x00800000,     /* largest subnormal, least normal */
    0x3f800000, 0xbf800000,     /* +-1 */
    0x3fc00000, 0xc0600000,     /* 1.5, -3.5 */
    0x3dcccccd, 0x4b800001,     /* 0.1, 2^24 + 2 */
    0x7f7fffff, 0xff7fffff,     /* +-max */
    0x7f800000, 0xff800000,     /* +-inf */
    0x7fc00000, 0xffa00001,     /* NaNs */
};

#define _COMPILE_NR_FLT ((slong) (sizeof(_compile_flt) / sizeof(_compile_flt[0])))

/* As _compile_doubles, for floats; and arrays of them, walked by pointers
 * (4 bytes an element) beside arrays of words. */
static void
_compile_floats(slp_compiler_t c, const _compile_tgt * T, flint_rand_t state)
{
    gr_ctx_t ctx;
    slong nd = _COMPILE_NR_FLT, it, i, j, k, l, n;
    void ** args = flint_malloc(3 * nd * nd * nd * sizeof(void *));

    gr_ctx_init_ffloat(ctx);

    /* every operation on all special values (and FMA on all triples), as
       slp_run; FMA also with NEGs of its operands (mask m: of x, y, z),
       folded into fmsub, fnmadd, fnmsub */
    n = 0;
    for (i = 0; i < nd; i++)
        for (j = 0; j < nd; j++)
            for (k = 0; k < nd; k++)
            {
                args[3 * n] = (void *) (_compile_flt + i);
                args[3 * n + 1] = (void *) (_compile_flt + j);
                args[3 * n + 2] = (void *) (_compile_flt + k);
                n++;
            }
    for (l = 0; l < 16 + 7; l++)
    {
        static const slp_op_t ops[] = {
            SLP_OP_ADD, SLP_OP_SUB, SLP_OP_MUL, SLP_OP_DIV, SLP_OP_MIN, SLP_OP_MAX,
            SLP_OP_EQ, SLP_OP_NE, SLP_OP_LT, SLP_OP_LE, SLP_OP_NEG, SLP_OP_ABS,
            SLP_OP_SQRT, SLP_OP_INV, SLP_OP_SQR, SLP_OP_FMA
        };
        slp_op_t op = (l < 16) ? ops[l] : SLP_OP_FMA;
        slong m = (l < 16) ? 0 : l - 15, ix, nr_neg = 0, nr_fma = 0;
        int np = ((m & 1) != 0) ^ ((m & 2) != 0), nc = (m & 4) != 0;
        slp_t p;
        slp_val x, y, z, r;

        slp_init(p, ctx);
        slp_fit_length(p, 8, 8, 0);
        x = slp_scalar(p, SLP_MAIN);
        y = slp_scalar(p, SLP_MAIN);
        z = slp_scalar(p, SLP_MAIN);
        if (m & 1) x = slp_neg(p, x);
        if (m & 2) y = slp_neg(p, y);
        if (m & 4) z = slp_neg(p, z);
        switch (op)
        {
            case SLP_OP_ADD: r = slp_add(p, x, y); break;
            case SLP_OP_SUB: r = slp_sub(p, x, y); break;
            case SLP_OP_MUL: r = slp_mul(p, x, y); break;
            case SLP_OP_DIV: r = slp_div(p, x, y); break;
            case SLP_OP_MIN: r = slp_min(p, x, y); break;
            case SLP_OP_MAX: r = slp_max(p, x, y); break;
            case SLP_OP_EQ:  r = slp_eq(p, x, y); break;
            case SLP_OP_NE:  r = slp_ne(p, x, y); break;
            case SLP_OP_LT:  r = slp_lt(p, x, y); break;
            case SLP_OP_LE:  r = slp_le(p, x, y); break;
            case SLP_OP_NEG: r = slp_neg(p, x); break;
            case SLP_OP_ABS: r = slp_abs(p, x); break;
            case SLP_OP_SQRT: r = slp_sqrt(p, x); break;
            case SLP_OP_INV: r = slp_inv(p, x); break;
            case SLP_OP_SQR: r = slp_sqr(p, x); break;
            default:         r = slp_fma(p, x, y, z); break;
        }
        slp_return(p, r);
        /* (the others read the first nd^2 sets, all pairs) */
        _compile_check_many(c, T, p, args, 3, (op == SLP_OP_FMA) ? n : nd * nd, "floats: special values");

        if (m != 0)
        {
            unsigned want = (T->arch == SLP_ARCH_ARM64)
                ? (nc ? (np ? A64M_FNMADD : A64M_FNMSUB) : (np ? A64M_FMSUB : A64M_FMADD))
                : (np ? (nc ? X86M_VFNMSUB : X86M_VFNMADD) : (nc ? X86M_VFMSUB : X86M_VFMADD));

            for (ix = 0; ix < c->mir.nr_ins; ix++)
            {
                unsigned o = c->mir.ins[ix].op;

                nr_neg += (T->arch == SLP_ARCH_ARM64) ? (o == A64M_FNEG) : (o == X86M_VXORPD);
                nr_fma += (o == want && c->mir.ins[ix].single);
            }
            if (nr_neg != 0 || nr_fma != 1)
                flint_throw(FLINT_ERROR, "floats: fma of negations %wd: %wd negations, %wd of the op\n",
                        m, nr_neg, nr_fma);
        }
        slp_clear(p);
    }

    /* fma rounds once: (1 + 2^-23)^2 - (1 + 2^-22) is 2^-46; and on random
       triples, many near a tie */
    {
        slp_t p;
        slp_val x, y, z;
        uint32_t * v = flint_malloc(3 * 1000 * sizeof(uint32_t));
        float fv[3];

        for (k = 0; k < 1000; k++)
        {
            for (j = 0; j < 3; j++)
                v[3 * k + j] = (uint32_t) n_randtest(state);
            if (k == 0)
            {
                v[0] = v[1] = 0x3f800001;
                v[2] = 0xbf800002;
            }
            else if (n_randint(state, 2))
            {
                for (j = 0; j < 2; j++)
                    v[3 * k + j] = (v[3 * k + j] & 0x807fffff) | ((uint32_t) (127 - 8 + n_randint(state, 16)) << 23);
                memcpy(fv, v + 3 * k, 2 * sizeof(float));
                fv[2] = -(fv[0] * fv[1]);
                memcpy(v + 3 * k + 2, fv + 2, sizeof(float));
                v[3 * k + 2] += (uint32_t) n_randint(state, 5) - 2;
            }
            for (j = 0; j < 3; j++)
                args[3 * k + j] = v + 3 * k + j;
        }

        slp_init(p, ctx);
        slp_fit_length(p, 4, 4, 0);
        x = slp_scalar(p, SLP_MAIN);
        y = slp_scalar(p, SLP_MAIN);
        z = slp_scalar(p, SLP_MAIN);
        slp_return(p, slp_fma(p, x, y, z));
        _compile_check_many(c, T, p, args, 3, 1000, "floats: fma");
        {
            uint64_t r[2];

            GR_MUST_SUCCEED(slp_run(r, p, args, SLP_RUN_DEBUG));
            if (r[0] != UINT64_C(0x28800000))
                flint_throw(FLINT_ERROR, "floats: slp_run fma %wx\n", (ulong) r[0]);
        }
        slp_clear(p);
        flint_free(v);
    }

    /* conversions: to Z64 toward zero (in range), from Z64 to nearest */
    {
        static const float d[] = { 0.0f, -0.0f, 0.5f, -0.5f, 1.5f, -2.5f, 1e18f, -1e18f,
            9223371487098961920.0f, -9223372036854775808.0f, 8388609.5f };
        static const int64_t z[] = { 0, 1, -1, INT64_MAX, INT64_MIN, (INT64_C(1) << 24) + 1,
            -(INT64_C(1) << 24) - 3, (INT64_C(1) << 40) + (INT64_C(1) << 16) + 1 };
        slp_t p;

        slp_init(p, ctx);
        slp_fit_length(p, 4, 4, 0);
        slp_return(p, slp_get_z64(p, slp_scalar(p, SLP_MAIN)));
        for (k = 0; k < 11; k++)
            args[k] = (void *) (d + k);
        _compile_check_many(c, T, p, args, 1, 11, "floats: get_z64");
        slp_clear(p);

        slp_init(p, ctx);
        slp_fit_length(p, 4, 4, 0);
        slp_return(p, slp_set_z64(p, slp_scalar(p, SLP_Z64)));
        for (k = 0; k < 8; k++)
            args[k] = (void *) (z + k);
        _compile_check_many(c, T, p, args, 1, 8, "floats: set_z64");
        slp_clear(p);
    }

    /* MUL_2EXP and DIV_2EXP by counts in a register and constant, around
       where the steps of their lowering change */
    {
        static const int64_t ks[] = { 0, 1, 23, 24, 25, 101, 102, 103, 125, 126, 127, 128,
            129, 148, 149, 150, 151, 152, 228, 229, 230, 253, 254, 255, 277, 278, 279, 280,
            380, 381, 382, 2200, 2201, 100000, INT64_C(1) << 40, INT64_MAX };
        static const uint32_t more[4] = { 0x00400001, 0x00000003, 0x3f800001, 0x00ffffff };
        slong nk = sizeof(ks) / sizeof(ks[0]);
        void ** a2 = flint_malloc(2 * (nd + 4) * nk * sizeof(void *));
        int div;

        n = 0;
        for (i = 0; i < nd + 4; i++)
            for (k = 0; k < nk; k++)
            {
                a2[2 * n] = (void *) ((i < nd) ? _compile_flt + i : more + (i - nd));
                a2[2 * n + 1] = (void *) (ks + k);
                n++;
            }

        for (div = 0; div < 2; div++)
        {
            slp_t p;
            slp_val x, e;

            slp_init(p, ctx);
            slp_fit_length(p, 4, 4, 0);
            x = slp_scalar(p, SLP_MAIN);
            e = slp_scalar(p, SLP_Z64);
            slp_return(p, div ? slp_div_2exp(p, x, e) : slp_mul_2exp(p, x, e));
            _compile_check_many(c, T, p, a2, 2, n, "floats: 2exp");
            slp_clear(p);

            for (k = 0; k < nk; k++)
            {
                slp_init(p, ctx);
                slp_fit_length(p, 4, 4, 0);
                x = slp_scalar(p, SLP_MAIN);
                (void) slp_scalar(p, SLP_Z64);
                e = slp_const_z64(p, ks[k]);
                slp_return(p, div ? slp_div_2exp(p, x, e) : slp_mul_2exp(p, x, e));
                /* (the count argument is not read) */
                _compile_check_many(c, T, p, a2 + 2 * k, 2 * nk, nd + 4, "floats: 2exp by a constant");
                slp_clear(p);
            }
        }

        flint_free(a2);
    }

    /* returned floats in s0, s1 in every way, and mixed with a word (as
       words); arguments past what registers hold, of both kinds in any
       order; and constants of every kind */
    {
        float x[3] = { 1.25f, -2.5f, 3.75f };
        int64_t z = -77;
        void * a4[4] = { x, x + 1, x + 2, &z };

        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
            {
                slp_t p;
                slp_val v[4];

                slp_init(p, ctx);
                slp_fit_length(p, 4, 4, 0);
                v[0] = slp_scalar(p, SLP_MAIN);
                v[1] = slp_scalar(p, SLP_MAIN);
                v[2] = slp_scalar(p, SLP_MAIN);
                v[3] = slp_scalar(p, SLP_Z64);
                slp_return2(p, v[i], v[j]);
                _compile_check_many(c, T, p, a4, 4, 1, "floats: returns");
                slp_clear(p);
            }
    }

    for (it = 0; it < 20 * flint_test_multiplier(); it++)
    {
        slp_t p;
        slp_val v[30], sd, sz, t;
        float xd[30], h = 0.5f;
        int64_t xz[30];
        void * a30[30];
        int isd[30];

        n = 1 + n_randint(state, 30);
        slp_init(p, ctx);
        slp_fit_length(p, 4 * n + 8, 8 * n + 8, 0);
        for (k = 0; k < n; k++)
        {
            isd[k] = n_randint(state, 2);
            v[k] = slp_scalar(p, isd[k] ? SLP_MAIN : SLP_Z64);
            xd[k] = (float) n_randint(state, 1000) / 8 - 60;
            xz[k] = (int64_t) n_randint(state, 1000) - 500;
            a30[k] = isd[k] ? (void *) (xd + k) : (void *) (xz + k);
        }
        sd = sz = SLP_NONE;
        for (k = 0; k < n; k++)
        {
            /* (by k + 1, so that each argument tells) */
            if (isd[k])
            {
                float m = (float) (k + 1);

                t = slp_mul(p, v[k], slp_const_main(p, &m));
                sd = (sd == SLP_NONE) ? t : slp_add(p, sd, t);
            }
            else
            {
                t = slp_mul(p, v[k], slp_const_z64(p, k + 1));
                sz = (sz == SLP_NONE) ? t : slp_add(p, sz, t);
            }
        }
        if (sd == SLP_NONE)
            sd = slp_const_main(p, &h);
        if (sz == SLP_NONE)
            sz = slp_const_z64(p, 3);
        slp_return2(p, sd, sz);
        _compile_check_many(c, T, p, a30, n, 1, "floats: arguments");
        slp_clear(p);
    }

    {
        /* 0, the 8-bit form (fmov), and through a GPR; returned as made,
           and stored as made */
        static const float cs[6] = { 0.0f, 2.5f, -0.125f, 0.1f, -0.0f, 3e38f };
        float x = 1.75f, out[6];
        int64_t six = 6;
        void * a3[3] = { &x, out, &six };

        for (k = 0; k < 6; k++)
        {
            slp_t p;
            slp_arr o;
            slp_val y;

            slp_init(p, ctx);
            slp_fit_length(p, 16, 32, 0);
            y = slp_scalar(p, SLP_MAIN);
            o = slp_output(p, SLP_MAIN);
            slp_arr_len(p, o, slp_scalar(p, SLP_Z64));
            for (j = 0; j < 6; j++)
                slp_store(p, o, slp_const_z64(p, j), 0, slp_const_main(p, cs + (j + k) % 6));
            slp_return2(p, slp_const_main(p, cs + k), slp_add(p, y, slp_const_main(p, cs + k)));
            _compile_check_many(c, T, p, a3, 3, 1, "floats: constants");
            if (T->runs)
                for (j = 0; j < 6; j++)
                    if (memcmp(out + j, cs + (j + k) % 6, sizeof(float)) != 0)
                        flint_throw(FLINT_ERROR, "floats: constants: stored %wd\n", j);
            slp_clear(p);
        }
    }

    /* arrays: for i < n, b[i] = a[i] a[i + 1] + 2 a[i + 2] and w[i] = w[i] +
       i (or + 5, so that i is only an index, and all are walked by
       pointers), with floats and words walked side by side (pairs among
       them), in arrays with a canary after each (and before b, which a
       loop entered at the wrong place, with its pointers moved alike,
       would write); for odd and even n (the loop, unrolled, entered
       between its copies) */
    for (it = 0; it < 8; it++)
    {
        slp_t p;
        slp_arr a, b, w;
        slp_val len, i0, x, y, z, r;
        slp_loop L;
        float av[40], b0[41], bw[40], two = 2.0f, * bv = b0 + 1;
        int by_ptr = (it >> 1) & 1;
        int64_t wv[40], ww[40], nn = 1 + it + 8 * n_randint(state, 4), na = nn + 2;
        void * a5[5] = { av, bv, wv, &nn, &na };
        float lv[3];

        for (k = 0; k < 40; k++)
        {
            av[k] = (float) n_randint(state, 1000) / 16 - 30;
            bv[k] = bw[k] = -1.0f;
            wv[k] = ww[k] = (int64_t) n_randint(state, 1000);
        }
        b0[0] = -1.0f;

        slp_init(p, ctx);
        slp_fit_length(p, 64, 64, 0);
        a = slp_input(p, SLP_MAIN);
        b = slp_output(p, SLP_MAIN);
        w = slp_inplace(p, SLP_Z64);
        len = slp_scalar(p, SLP_Z64);
        slp_arr_len(p, a, slp_scalar(p, SLP_Z64));
        slp_arr_len(p, b, len);
        slp_arr_len(p, w, len);
        L = slp_loop_begin(p, len, 1, 1, 0, NULL);
        i0 = slp_loop_index(L);
        x = slp_load(p, a, i0, 0);
        y = slp_load(p, a, i0, 1);
        z = slp_load(p, a, i0, 2);
        r = slp_fma(p, x, y, slp_mul(p, z, slp_const_main(p, &two)));
        slp_store(p, b, i0, 0, r);
        slp_store(p, w, i0, 0, slp_add(p, slp_load(p, w, i0, 0), by_ptr ? slp_const_z64(p, 5) : i0));
        slp_loop_end(p, L, NULL, NULL);
        slp_return(p, slp_load(p, a, slp_const_z64(p, 0), 1));
        _compile_check_many(c, T, p, a5, 5, 1, "floats: arrays");
        if (T->runs)
        {
            for (k = 0; k < nn; k++)
            {
                memcpy(lv, av + k, sizeof(lv));
                bw[k] = fmaf(lv[0], lv[1], lv[2] * 2.0f);
                ww[k] += by_ptr ? 5 : k;
            }
            /* (the code ran once more than slp_run on the same arrays) */
            for (k = 0; k < 40; k++)
                if (memcmp(bv + k, bw + k, sizeof(float)) != 0 || b0[0] != -1.0f
                        || wv[k] != ((k < nn) ? ww[k] + (by_ptr ? 5 : k) : ww[k]))
                    flint_throw(FLINT_ERROR, "floats: arrays: element %wd of %wd%s\n", k, (slong) nn,
                            by_ptr ? ", by pointers" : "");
        }
        slp_clear(p);
    }

    /* pointers starting at element m (an argument) and 5: for i < n,
       b[i] = a[i + m] - a[i + 5] */
    for (it = 0; it < 4; it++)
    {
        slp_t p;
        slp_arr a, b;
        slp_val len, i0, m;
        slp_loop L;
        float av[60], bv[40];
        int64_t nn = 1 + 9 * it, na = 60, mv = (int64_t) n_randint(state, 20);
        void * a5[5] = { av, bv, &nn, &na, &mv };

        for (k = 0; k < 60; k++)
            av[k] = (float) k * 0.25f + (float) n_randint(state, 4);
        for (k = 0; k < 40; k++)
            bv[k] = -1.0f;

        slp_init(p, ctx);
        slp_fit_length(p, 64, 64, 0);
        a = slp_input(p, SLP_MAIN);
        b = slp_output(p, SLP_MAIN);
        len = slp_scalar(p, SLP_Z64);
        slp_arr_len(p, a, slp_scalar(p, SLP_Z64));
        slp_arr_len(p, b, len);
        m = slp_scalar(p, SLP_Z64);
        L = slp_loop_begin(p, len, 1, 1, 0, NULL);
        i0 = slp_loop_index(L);
        slp_store(p, b, i0, 0, slp_sub(p, slp_load(p, a, slp_add(p, i0, m), 0),
                                       slp_load(p, a, slp_add(p, i0, slp_const_z64(p, 5)), 0)));
        slp_loop_end(p, L, NULL, NULL);
        _compile_check_many(c, T, p, a5, 5, 1, "floats: pointers");
        for (k = 0; k < 40 && T->runs; k++)
        {
            float want = (k < nn) ? av[k + mv] - av[k + 5] : -1.0f;

            if (memcmp(bv + k, &want, sizeof(float)) != 0)
                flint_throw(FLINT_ERROR, "floats: pointers: element %wd\n", k);
        }
        slp_clear(p);
    }

    /* more live floats than registers: some spilled, d8 to d15 used, and
       compares spilled around (each read again at the end) */
    {
        slp_t p;
        slp_arr a;
        slp_val v[48], s, t, e;
        float x[48];
        int64_t nn = 48, sh = 130;
        void * a2[3] = { x, &nn, &sh };
        slong nr_d8 = 0;

        n = 48;
        for (k = 0; k < n; k++)
            x[k] = 1.0f + (float) k / 64;

        slp_init(p, ctx);
        slp_fit_length(p, 16 * n, 16 * n, 0);
        a = slp_input(p, SLP_MAIN);
        slp_arr_len(p, a, slp_scalar(p, SLP_Z64));
        e = slp_scalar(p, SLP_Z64);
        /* (and scaled by 2^-130 among them: its factors, the constants 1
           and 2^-102, may be made again) */
        for (k = 0; k < n; k++)
        {
            v[k] = slp_sqrt(p, slp_load(p, a, slp_const_z64(p, k), 0));
            if (k % 8 == 7)
                v[k] = slp_mul_2exp(p, slp_div_2exp(p, v[k], e), e);
        }
        s = v[0];
        for (k = 1; k < n; k++)
            s = slp_fma(p, v[k], v[k - 1], s);
        t = v[n - 1];
        e = slp_const_z64(p, 0);
        for (k = n - 2; k >= 0; k--)
        {
            /* (constants of fmov, which may be made again where used) */
            float h = 1.5f + (float) (k % 4) / 8;

            t = slp_sub(p, slp_mul(p, t, v[k]), slp_mul(p, v[(k + 7) % n], slp_const_main(p, &h)));
            e = slp_add(p, e, slp_sel(p, slp_lt(p, v[k], v[(k + 3) % n]), slp_const_z64(p, k), slp_const_z64(p, 1)));
        }
        slp_return2(p, slp_add(p, s, t), e);
        _compile_check_many(c, T, p, a2, 3, 1, "floats: pressure");
        for (k = 0; k < c->mir.nr_vreg; k++)
            nr_d8 += (c->mir.vreg[k].cls == SLP_RC_FPR
                      && c->mir.vreg[k].reg >= SLP_FPR0 + (T->arch == SLP_ARCH_ARM64 ? 8 : 16)
                      && c->mir.vreg[k].reg < SLP_FPR0 + (T->arch == SLP_ARCH_ARM64 ? 16 : 32));
        if (c->mir.nr_slot == 0 || ((T->arch == SLP_ARCH_ARM64
                || (T->opts->target->features & SLP_X86_EVEX)) ? nr_d8 == 0 : nr_d8 != 0))
            flint_throw(FLINT_ERROR, "floats: pressure: %wd slots, %wd in d8 to d15 (xmm16 to xmm31)\n",
                    (slong) c->mir.nr_slot, nr_d8);
        slp_clear(p);
    }

    flint_free(args);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
}

/* Bit counts, rounding and the bits of floats ******************************/

/* CTZ and POPCNT of limbs of every width, on one-hot words, runs of ones
 * and random ones; ROUND, FLOOR and CEIL on special values and those near
 * integers and halves; GET_BITS and SET_BITS. */
static void
_compile_bits(slp_compiler_t c, const _compile_tgt * T, flint_rand_t state)
{
    uint64_t feat = T->opts->target->features;
    int arm = (T->arch == SLP_ARCH_ARM64), cssc = arm && (feat & SLP_ARM64_CSSC);
    uint64_t v[400];
    void * args[400];
    slong n, k, j;
    int w, op;

    for (w = 8; w <= 64; w *= 2)
    {
        uint64_t mask = (w == 64) ? UINT64_MAX : (UINT64_C(1) << w) - 1;
        gr_ctx_t ctx;

        gr_ctx_init_uint(ctx, w);

        n = 0;
        v[n++] = 0;
        for (k = 0; k < w; k++)
        {
            v[n++] = UINT64_C(1) << k;
            v[n++] = mask >> k;
            v[n++] = (mask << k) & mask;
        }
        while (n < 400)
            v[n++] = n_randlimb(state) & n_randlimb(state) & mask;
        for (k = 0; k < n; k++)
            args[k] = v + k;

        for (op = 0; op < 2; op++)
        {
            slp_t p;
            slp_val x;
            slong nr_f = 0, nr_c = 0;

            slp_init(p, ctx);
            slp_fit_length(p, 4, 4, 0);
            x = slp_scalar(p, SLP_MAIN);
            slp_return(p, op ? slp_popcnt(p, x) : slp_ctz(p, x));
            _compile_check_many(c, T, p, args, 1, n, op ? "popcnt" : "ctz");

            /* by one instruction where the target has it, and for arm64
               then in general registers */
            for (k = 0; k < c->mir.nr_vreg; k++)
                nr_f += (c->mir.vreg[k].cls == SLP_RC_FPR);
            for (k = 0; k < c->mir.nr_ins; k++)
                nr_c += (c->mir.ins[k].op == (arm ? (op ? A64M_CNT : A64M_CTZ)
                                                  : (op ? X86M_POPCNT : X86M_TZCNT)));
            if (nr_c != (arm ? cssc : (feat & (op ? SLP_X86_POPCNT : SLP_X86_BMI1)) != 0)
                    || (nr_f != 0) != (arm && op && !cssc))
                flint_throw(FLINT_ERROR, "%s of %d bits: %wd single instructions, %wd in FPRs\n",
                        op ? "popcnt" : "ctz", w, nr_c, nr_f);
            slp_clear(p);
        }
        _compile_drop(c, ctx);
        gr_ctx_clear(ctx);
    }

    for (w = 32; w <= 64; w *= 2)
    {
        gr_ctx_t ctx;
        uint64_t f[400];
        void * fargs[400];

        if (w == 32)
            gr_ctx_init_ffloat(ctx);
        else
            GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));

        /* half integers and their neighbours, up to where there are none;
           then any */
        n = 0;
        for (k = 0; k < _COMPILE_NR_DBL; k++)
            f[n++] = (w == 64) ? _compile_dbl[k] : _compile_flt[k];
        while (n < 400)
        {
            double d = ldexp((double) (n_randlimb(state) >> n_randint(state, 64)), -1);
            float s;
            uint32_t u;

            if (n_randint(state, 2)) d = -d;
            if (n % 4 == 0)
                f[n] = n_randtest(state);
            else if (w == 64)
            {
                memcpy(f + n, &d, 8);
                f[n] += n_randint(state, 3) - 1;
            }
            else
            {
                s = (float) d;
                memcpy(&u, &s, 4);
                f[n] = (uint32_t) (u + (uint32_t) n_randint(state, 3) - 1);
            }
            n++;
        }

        for (op = 0; op < 5; op++)
        {
            slp_t p;
            slp_val x;

            slp_init(p, ctx);
            slp_fit_length(p, 4, 4, 0);
            x = slp_scalar(p, (op == 4) ? SLP_Z64 : SLP_MAIN);
            switch (op)
            {
                case 0: x = slp_round(p, x); break;
                case 1: x = slp_floor(p, x); break;
                case 2: x = slp_ceil(p, x); break;
                case 3: x = slp_get_bits(p, x); break;
                default: x = slp_set_bits(p, x); break;
            }
            slp_return(p, x);

            for (j = k = 0; k < n; k++)
            {
                /* (the bits of a NaN are unspecified) */
                if (op == 3 && (w == 64 ? (f[k] << 1) > UINT64_C(0xffe0000000000000)
                                        : (uint32_t) (f[k] << 1) > UINT32_C(0xff000000)))
                    continue;
                /* (of which only the low half counts, for floats) */
                if (op == 4 && w == 32)
                    f[k] |= n_randlimb(state) << 32;
                fargs[j++] = f + k;
            }
            _compile_check_many(c, T, p, fargs, 1, j, "rounding and bits of floats");
            slp_clear(p);
        }
        _compile_drop(c, ctx);
        gr_ctx_clear(ctx);
    }
}

TEST_FUNCTION_START(slp_compile, state)
{
    slp_compiler_t c;
    gr_ctx_t limb, zz, dbl, flt, uint[3];
    slong iter, nr_compiled = 0, nr_flt = 0, nr_uint = 0;

    slp_compiler_init(c);
    gr_ctx_init_limb(limb);
    gr_ctx_init_uint(uint[0], 8);
    gr_ctx_init_uint(uint[1], 16);
    gr_ctx_init_uint(uint[2], 32);
    gr_ctx_init_fmpz(zz);
    GR_MUST_SUCCEED(gr_ctx_init_dfloat(dbl, 1, 0));
    gr_ctx_init_ffloat(flt);

    /* random programs of every preset, over limbs (of 64, 8, 16 and 32
       bits), Z (with no MAIN values), doubles and floats (for arm64;
       t-compile_x86 has those of x86-64): what compiles agrees with
       slp_run */
    for (iter = 0; iter < 300 * flint_test_multiplier(); iter++)
    {
        int which = n_randint(state, 6), over_z = (which == 0), over_d = (which == 1),
            over_f = (which == 2), over_u = (which == 3);
        gr_ctx_struct * ctx = over_z ? zz : over_d ? dbl : over_f ? flt
                            : over_u ? uint[n_randint(state, 3)] : limb;
        slp_randtest_opts_struct o;
        slp_randtest_spec_t spec;
        slp_t p;
        slp_code_t f;
        int status;

        slp_randtest_opts_init(&o, ctx, n_randint(state, SLP_RAND_MIXED + 1));
        o.nr_ins = 1 + n_randint(state, 80);
        o.nr_ret = (int) n_randint(state, 4) - 1;
        o.nr_scalars = n_randint(state, 12);
        o.nr_funcs = n_randint(state, 2) ? 0 : 1 + n_randint(state, 3);
        o.edge = n_randint(state, 1001);
        o.locality = n_randint(state, 1001);
        if (over_z)
            o.w_type[SLP_MAIN] = 0;

        slp_init(p, ctx);
        slp_randtest_spec_init(spec);
        slp_code_init(f);
        slp_randtest(p, spec, state, &o);

        status = slp_compile(f, c, p, _compile_opts());
        if (status == SLP_SUCCESS)
        {
            nr_compiled++;
            nr_flt += over_f;
            nr_uint += over_u;
            if (!_compile_a64_readable(c))
            {
                _slp_code_print(c->code.data, c->code.len, SLP_ARCH_ARM64);
                TEST_FUNCTION_FAIL("code the disassembler does not read\n");
            }
            if (_COMPILE_RUNS && !_compile_agrees(f, p, spec, state, 4))
            {
                slp_print(p);
                flint_printf("\noptimised:\n");
                slp_print(&c->work);
                flint_printf("\n");
                _slp_mir_print(&c->mir);
                flint_printf("\n");
                _slp_code_print(c->code.data, c->code.len, SLP_ARCH_ARM64);
                TEST_FUNCTION_FAIL("compiled code disagrees\n");
            }
            if (!_COMPILE_RUNS && (f->entry != NULL || c->code.len == 0))
                TEST_FUNCTION_FAIL("code for another host\n");
        }
        else if (status != SLP_ERR_UNSUPPORTED)
            TEST_FUNCTION_FAIL("status %d\n", status);

        slp_code_clear(f);
        slp_clear(p);
        slp_randtest_spec_clear(spec);
    }

    if (nr_compiled < 100 * flint_test_multiplier() || nr_flt < 10 * flint_test_multiplier()
            || nr_uint < 10 * flint_test_multiplier())
        TEST_FUNCTION_FAIL("only %wd programs compiled, %wd over floats, %wd over narrow limbs\n",
                nr_compiled, nr_flt, nr_uint);

    /* a pointer starting at a variable element, of every size */
    {
        unsigned char x[64 * 8];
        int64_t at = 17;
        void * args[2] = { x, &at };
        slong k;

        for (k = 0; k < 64 * 8; k++)
            x[k] = n_randint(state, 256);
        for (k = 0; k < 4; k++)
        {
            slp_t p;

            slp_init(p, (k < 3) ? uint[k] : limb);
            _compile_from_x(p);
            _compile_check_args(c, p, args, "pointer from x");
            slp_clear(p);
        }
    }

    /* constants of every shape, returned */
    {
        static const uint64_t w[] = {
            0, 1, 0xffff, 0x10000, 0xffff0000, 0x12340000ffff, UINT64_MAX,
            ~UINT64_C(0xff), ~UINT64_C(0xffff0000), UINT64_C(0x5555555555555555),
            UINT64_C(0x123456789abcdef0), UINT64_C(1) << 63, UINT64_C(0x8000000000000001),
            UINT64_C(0xffffffff00000000), UINT64_C(0x00ff00ff00ff00ff), 4095, 4096
        };
        slong i, n = sizeof(w) / sizeof(w[0]);

        for (i = 0; i < n; i++)
        {
            slp_t p;
            ulong x = w[i], y = ~w[i];

            slp_init(p, limb);
            slp_fit_length(p, 4, 4, 0);
            slp_return2(p, slp_const_main(p, &x), slp_const_main(p, &y));
            _compile_check_args(c, p, NULL, "constant");
            slp_clear(p);
        }
    }

    /* returned values moved to x0, x1 in every way */
    {
        int i, j;

        for (i = 0; i < 3; i++)
            for (j = 0; j < 3; j++)
            {
                slp_t p;
                slp_val v[3];
                int64_t x[3] = { 11, -22, 33 };
                void * args[3] = { x, x + 1, x + 2 };

                slp_init(p, limb);
                slp_fit_length(p, 4, 4, 0);
                v[0] = slp_scalar(p, SLP_Z64);
                v[1] = slp_scalar(p, SLP_Z64);
                v[2] = slp_scalar(p, SLP_Z64);
                slp_return2(p, v[i], v[j]);
                _compile_check_args(c, p, args, "returns");
                slp_clear(p);
            }
    }

    /* loads and stores at constant indices beyond the immediate range,
       and at offsets from an index */
    {
        slp_t p;
        slp_arr x, y;
        slp_val i, n, t;
        ulong * xa = flint_malloc(6000 * sizeof(ulong));
        ulong * ya = flint_malloc(6000 * sizeof(ulong));
        int64_t ii = 3000, nn = 6000;
        void * args[4] = { xa, ya, &nn, &ii };
        slong k;

        for (k = 0; k < 6000; k++)
        {
            xa[k] = n_randtest(state);
            ya[k] = 0;
        }

        slp_init(p, limb);
        slp_fit_length(p, 32, 32, 0);
        x = slp_input(p, SLP_MAIN);
        y = slp_output(p, SLP_MAIN);
        n = slp_scalar(p, SLP_Z64);
        i = slp_scalar(p, SLP_Z64);
        slp_arr_len(p, x, n);
        slp_arr_len(p, y, n);
        t = slp_add(p, slp_load(p, x, slp_const_z64(p, 5000), 0), slp_load(p, x, i, -2000));
        slp_store(p, y, slp_const_z64(p, 4095), 1, t);
        slp_store(p, y, i, 2999, slp_load(p, x, slp_const_z64(p, 0), 0));
        slp_store(p, y, i, -3000, slp_load(p, x, i, 0));
        slp_return2(p, t, slp_load(p, x, slp_const_z64(p, 5999), 0));
        _compile_check_args(c, p, args, "indices");

        if (_COMPILE_RUNS && (ya[4096] != xa[5000] + xa[1000] || ya[5999] != xa[0] || ya[0] != xa[3000]))
            TEST_FUNCTION_FAIL("indices: wrong stores\n");

        flint_free(xa);
        flint_free(ya);
        slp_clear(p);
    }

    /* limb shifts by variable counts, from 64 on giving 0 */
    {
        int64_t k;

        for (k = 0; k <= 70; k++)
        {
            slp_t p;
            slp_val a, n;
            ulong aa = n_randtest(state) | 1;
            void * args[2] = { &aa, &k };

            slp_init(p, limb);
            slp_fit_length(p, 4, 4, 0);
            a = slp_scalar(p, SLP_MAIN);
            n = slp_scalar(p, SLP_Z64);
            slp_return2(p, slp_mul_2exp(p, a, n), slp_div_2exp(p, a, n));
            _compile_check_args(c, p, args, "shifts");
            slp_clear(p);
        }
    }

    /* chains of ADC and SBB, with carries in from the carry before (in
       the flags, of either polarity), its negation, constants, an argument
       or a compare between */
    for (iter = 0; iter < 200 * flint_test_multiplier(); iter++)
    {
        slp_t p;
        slp_val x[4], cy, acc, t;
        ulong xx[4];
        int cc;
        void * args[5];
        slong k, n = 1 + n_randint(state, 12);

        slp_init(p, limb);
        slp_fit_length(p, 6 * n + 8, 12 * n + 16, 0);
        for (k = 0; k < 4; k++)
            x[k] = slp_scalar(p, SLP_MAIN);
        cy = slp_scalar(p, SLP_CARRY);
        acc = x[0];

        for (k = 0; k < n; k++)
        {
            slp_val cin;

            switch (n_randint(state, 6))
            {
                case 0: cin = cy; break;
                case 1: cin = slp_not(p, cy); break;
                case 2: cin = slp_const_carry(p, (int) n_randint(state, 2)); break;
                case 3: cin = slp_lt(p, acc, x[n_randint(state, 4)]); break;
                case 4: t = slp_eq(p, acc, x[1]); cin = cy; acc = slp_sel(p, t, acc, x[2]); break;
                default: cin = cy;
            }

            if (n_randint(state, 2))
                slp_adc(p, &acc, &cy, acc, x[n_randint(state, 4)], cin);
            else
                slp_sbb(p, &acc, &cy, x[n_randint(state, 4)], acc, cin);
        }
        slp_return2(p, slp_sel(p, cy, acc, slp_not(p, acc)), cy);

        for (k = 0; k < 4; k++)
        {
            xx[k] = n_randtest(state);
            args[k] = xx + k;
        }
        cc = (int) n_randint(state, 2);
        args[4] = &cc;

        _compile_check_args(c, p, args, "carry chain");
        slp_clear(p);
    }

    /* spilling: loops and do loops carrying more values than there are
       registers, passed on permuted (so their copies, in slots, have
       cycles) or mixed, from arguments (most on the stack) */
    for (iter = 0; iter < 20 * flint_test_multiplier(); iter++)
    {
        slp_t p;
        slp_val cv[65], next[65], res[65], init[65], n, t, u;
        ulong x[64];
        int64_t nn = 1 + n_randint(state, 4);
        void * args[65];
        slong k, K = 8 + n_randint(state, 57), perm[64];
        int do_loop = n_randint(state, 2);

        for (k = 0; k < K; k++)
            perm[k] = k;
        for (k = 0; k < K; k++)
        {
            slong j = k + n_randint(state, K - k), tt = perm[k];

            perm[k] = perm[j];
            perm[j] = tt;
        }

        slp_init(p, limb);
        slp_fit_length(p, 4 * K + 16, 8 * K + 32, 4 * K + 8);
        n = slp_scalar(p, SLP_Z64);
        for (k = 0; k < K; k++)
            init[k] = slp_scalar(p, SLP_MAIN);

        if (do_loop)
        {
            /* the last carried value counts down from n */
            slp_do d;

            init[K] = n;
            d = slp_do_begin(p, K + 1, init);
            for (k = 0; k < K; k++)
                cv[k] = slp_do_carried(d, k);
            for (k = 0; k < K; k++)
                next[k] = (k % 3 == 0) ? slp_add(p, cv[perm[k]], cv[k]) : cv[perm[k]];
            next[K] = slp_sub(p, slp_do_carried(d, K), slp_const_z64(p, 1));
            slp_do_end(p, d, slp_lt(p, slp_const_z64(p, 0), next[K]), next, res);
        }
        else
        {
            slp_loop l = slp_loop_begin(p, n, 1, 1, K, init);

            for (k = 0; k < K; k++)
                cv[k] = slp_loop_carried(l, k);
            for (k = 0; k < K; k++)
                next[k] = (k % 3 == 0) ? slp_add(p, cv[perm[k]], cv[k]) : cv[perm[k]];
            slp_loop_end(p, l, next, res);
        }

        /* all of them, weighted, so that each is seen */
        t = res[0];
        u = res[0];
        for (k = 1; k < K; k++)
        {
            t = slp_add(p, slp_mul(p, t, slp_const_main(p, (ulong []) { 3 })), res[k]);
            u = slp_xor(p, u, res[k]);
        }
        slp_return2(p, t, u);

        args[0] = &nn;
        for (k = 0; k < K; k++)
        {
            x[k] = n_randtest(state);
            args[1 + k] = x + k;
        }

        _compile_check_args(c, p, args, do_loop ? "wide do loop" : "wide loop");
        if (K > 32 && c->mir.nr_slot == 0)
            TEST_FUNCTION_FAIL("wide loop of %wd: no spills\n", K);
        slp_clear(p);
    }

    /* spilling, how much: a loop rotating K carried values needs K + 3
       registers in it (with n, the index and the next index), so there is
       nothing to spill up to K = 26, and little past it */
    {
        static const slong sizes[] = { 8, 20, 26, 27, 28, 29, 30 };
        slong s;

        for (s = 0; s < (slong) (sizeof(sizes) / sizeof(sizes[0])); s++)
        {
            slp_t p;
            slp_val cv[30], next[30], res[30], init[30], n, t;
            slong k, K = sizes[s];
            int64_t nn = 3;
            ulong x[30];
            void * args[31];
            slp_loop l;

            slp_init(p, limb);
            slp_fit_length(p, 4 * K + 16, 8 * K + 32, 4 * K + 8);
            n = slp_scalar(p, SLP_Z64);
            for (k = 0; k < K; k++)
                init[k] = slp_scalar(p, SLP_MAIN);
            l = slp_loop_begin(p, n, 1, 1, K, init);
            for (k = 0; k < K; k++)
                cv[k] = slp_loop_carried(l, k);
            for (k = 0; k < K; k++)
                next[k] = cv[(k + 1) % K];
            slp_loop_end(p, l, next, res);
            t = res[0];
            for (k = 1; k < K; k++)
                t = slp_xor(p, slp_mul(p, t, slp_const_main(p, (ulong []) { 3 })), res[k]);
            slp_return(p, t);

            args[0] = &nn;
            for (k = 0; k < K; k++)
            {
                x[k] = n_randtest(state);
                args[1 + k] = x + k;
            }

            _compile_check_args(c, p, args, "rotating loop");
            if (c->mir.nr_slot > FLINT_MAX(0, 2 * (K + 3 - 29)))
                TEST_FUNCTION_FAIL("rotating loop of %wd: %wd slots\n", K, c->mir.nr_slot);
            slp_clear(p);
        }
    }

    /* spilling: K values all live at once (made in order, used in reverse,
       each changing the result), for frames past 4095 bytes, and past what the
       offset of a load reaches on arm64 */
    for (iter = 0; iter < 2 * flint_test_multiplier() + 5; iter++)
    {
        /* first: a frame of 18 segments, then of 1, 3, 5 and 6
           (and as many arguments as can be) */
        static const slong sizes[] = { 9000, 700, 1600, 2600, 3300 };
        slp_t p;
        slp_val x[4], * v, t;
        ulong xv[4];
        void * args[4];
        slong k, K = (iter < 5) ? sizes[iter] : 20 + n_randint(state, 6000);

        slp_init(p, limb);
        slp_fit_length(p, 6 * K + 16, 6 * K + 16, 0);
        v = flint_malloc(K * sizeof(slp_val));
        for (k = 0; k < 4; k++)
            x[k] = slp_scalar(p, SLP_MAIN);
        for (k = 0; k < K; k++)
            v[k] = slp_mul(p, x[k % 4], slp_const_main(p, (ulong []) { 2 * k + 3 }));
        t = v[K - 1];
        for (k = K - 2; k >= 0; k--)
            t = slp_xor(p, slp_mul(p, t, slp_const_main(p, (ulong []) { 3 })), v[k]);
        slp_return(p, t);

        for (k = 0; k < 4; k++)
        {
            xv[k] = n_randtest(state);
            args[k] = xv + k;
        }

        _compile_check_args(c, p, args, "many live values");
        if (8 * c->mir.nr_slot < 4096 * ((K - 30) / 512))
            TEST_FUNCTION_FAIL("%wd live values: %wd slots\n", K, c->mir.nr_slot);

        flint_free(v);
        slp_clear(p);
    }

    /* more input arrays than registers, all of whose words are loaded before any is
       used: they would be loaded again instead of spilled, but for want of registers
       for the arrays */
    for (iter = 0; iter < 4; iter++)
    {
        slp_t p;
        slp_val v[120], t;
        slp_arr arr[40];
        ulong xv[40][3];
        void * args[40];
        slong k, j, K = 10 * (iter + 1);

        slp_init(p, limb);
        slp_fit_length(p, 30 * K + 16, 30 * K + 16, 0);
        for (k = 0; k < K; k++)
        {
            arr[k] = slp_input(p, SLP_MAIN);
            args[k] = xv[k];
            for (j = 0; j < 3; j++)
                xv[k][j] = n_randtest(state);
        }
        for (k = 0; k < K; k++)
            slp_arr_len(p, arr[k], slp_const_z64(p, 3));
        for (k = 0; k < 3 * K; k++)
            v[k] = slp_load(p, arr[k % K], slp_const_z64(p, 0), (int32_t) (k / K));
        t = v[0];
        for (k = 1; k < 3 * K; k++)
            t = slp_add(p, slp_mul(p, t, v[k]), v[(k * 7 + 1) % (3 * K)]);
        for (k = 3 * K - 1; k >= 0; k--)
            t = slp_xor(p, slp_mul(p, t, slp_const_main(p, (ulong []) { 3 })), v[k]);
        slp_return(p, t);
        _compile_check_args(c, p, args, "many arrays");
        slp_clear(p);
    }

    /* slots are shared: 100 times K values live at once, those of one time
       dead at the next, take the slots of one time */
    {
        slp_t p;
        slp_val x[4], v[50], t;
        ulong xv[4];
        void * args[4];
        slong i, k, K = 50;

        slp_init(p, limb);
        slp_fit_length(p, 600 * K + 16, 600 * K + 16, 0);
        for (k = 0; k < 4; k++)
        {
            x[k] = slp_scalar(p, SLP_MAIN);
            xv[k] = n_randtest(state);
            args[k] = xv + k;
        }
        t = x[0];
        for (i = 0; i < 100; i++)
        {
            for (k = 0; k < K; k++)
                v[k] = slp_mul(p, slp_xor(p, t, x[k % 4]), slp_const_main(p, (ulong []) { 2 * k + 3 }));
            for (k = K - 1; k >= 0; k--)
                t = slp_xor(p, slp_mul(p, t, slp_const_main(p, (ulong []) { 3 })), v[k]);
        }
        slp_return(p, t);
        _compile_check_args(c, p, args, "values live in turn");
        if (c->mir.nr_slot == 0 || c->mir.nr_slot > 2 * K)
            TEST_FUNCTION_FAIL("values live in turn: %wd slots\n", c->mir.nr_slot);
        slp_clear(p);
    }

    /* spilling: K words loaded from an input, all live at once (loaded in
       order, used in reverse by ops of every kind, each changing the
       result), which may be loaded again where they are used rather than
       given slots (see t-compile_x86) */
    for (iter = 0; iter < 4 * flint_test_multiplier(); iter++)
    {
        slp_t p;
        slp_arr x;
        slp_val * v, t, s, cy, z;
        ulong * xa;
        void * args[2];
        slong k, K = 20 + n_randint(state, 200);

        xa = flint_malloc(K * sizeof(ulong));
        for (k = 0; k < K; k++)
            xa[k] = n_randtest(state);
        args[0] = xa;

        slp_init(p, limb);
        slp_fit_length(p, 8 * K + 16, 8 * K + 16, 0);
        v = flint_malloc(K * sizeof(slp_val));
        x = slp_input(p, SLP_MAIN);
        s = slp_scalar(p, SLP_MAIN);
        slp_arr_len(p, x, slp_const_z64(p, K));
        z = slp_const_main(p, (ulong []) { 0 });
        for (k = 0; k < K; k++)
            v[k] = slp_load(p, x, slp_const_z64(p, 0), (int32_t) k);
        t = s;
        for (k = K - 1; k >= 0; k--)
        {
            switch (n_randint(state, 7))
            {
                case 0: t = slp_add(p, t, v[k]); break;
                case 1: t = slp_xor(p, v[k], t); break;
                case 2: t = slp_sub(p, t, v[k]); break;
                case 3: t = slp_add(p, slp_mul(p, t, v[k]), v[k]); break;
                case 4: t = slp_xor(p, slp_mulhi(p, v[k], t), t); break;
                case 5: t = slp_add(p, slp_mulhi(p, v[k], v[k]), t); break;
                default:
                    slp_adc(p, &t, &cy, t, v[k], slp_const_carry(p, 0));
                    slp_adc(p, &t, &cy, t, z, cy);
                    break;
            }
        }
        slp_return(p, t);

        {
            ulong sv = n_randtest(state);

            args[1] = &sv;
            _compile_check_args(c, p, args, "loads live at once");
        }

        flint_free(v);
        flint_free(xa);
        slp_clear(p);
    }

    /* spilling: K values made by one ALU op each from two arguments (adds,
       subtracts of, ands with immediates), all live at once, used twice
       (as common subexpressions) or in a loop between, with the arguments
       live to the end: those spilled are made again where they are used
       rather than given slots */
    for (iter = 0; iter < 8 * flint_test_multiplier(); iter++)
    {
        slp_t p;
        slp_val x0, x1, n, * v, t, three, five;
        ulong xv[2];
        int64_t nn = 1 + n_randint(state, 4);
        void * args[3];
        slong k, K = 40 + n_randint(state, 100);
        int loop = iter & 1;

        slp_init(p, limb);
        slp_fit_length(p, 8 * K + 32, 8 * K + 32, 8);
        v = flint_malloc(K * sizeof(slp_val));
        x0 = slp_scalar(p, SLP_MAIN);
        x1 = slp_scalar(p, SLP_MAIN);
        n = slp_scalar(p, SLP_Z64);
        three = slp_const_main(p, (ulong []) { 3 });
        five = slp_const_main(p, (ulong []) { 5 });
        for (k = 0; k < K; k++)
        {
            slp_val c = slp_const_main(p, (ulong []) { (k % 3 == 2) ? (UWORD(2) << (k % 61)) - 1 : 2 * k + 1 });

            v[k] = (k % 3 == 0) ? slp_add(p, x0, c) : (k % 3 == 1) ? slp_sub(p, x1, c) : slp_and(p, x0, c);
        }

        t = slp_mul(p, x0, x1);
        if (loop)
        {
            slp_loop l = slp_loop_begin(p, n, 1, 1, 1, &t);
            slp_val u = slp_loop_carried(l, 0);

            for (k = 0; k < K; k++)
                u = slp_xor(p, slp_mul(p, u, three), v[k]);
            slp_loop_end(p, l, &u, &t);
        }
        else
        {
            for (k = 0; k < K; k++)
                t = slp_xor(p, slp_mul(p, t, three), v[k]);
            for (k = K - 1; k >= 0; k--)
                t = slp_add(p, slp_mul(p, t, five), v[k]);
        }
        t = slp_xor(p, t, slp_add(p, x0, slp_mul(p, x1, x1)));
        slp_return(p, t);

        xv[0] = n_randtest(state);
        xv[1] = n_randtest(state);
        args[0] = xv;
        args[1] = xv + 1;
        args[2] = &nn;
        _compile_check_args(c, p, args, loop ? "values made again in a loop" : "values made again");
        if (c->mir.nr_slot != 0)
            TEST_FUNCTION_FAIL("values made again: %wd slots\n", c->mir.nr_slot);

        flint_free(v);
        slp_clear(p);
    }

    /* many arguments, all live to the end, and each changing the result
       (t = 3t ^ v[k]): those from 8 on are loaded from
       above a frame of many slots, beyond what one load reaches; past the
       arguments there may be, unsupported */
    for (iter = 0; iter < flint_test_multiplier() + 5; iter++)
    {
        static const slong sizes[] = { SLP_A64_MAX_ARGS + 1, 9, 600, 1500, 3000 };
        slp_t p;
        slp_val * v, t;
        ulong * xv;
        void ** args;
        slong k, N = (iter < 5) ? sizes[iter] : 9 + n_randint(state, 3000);

        slp_init(p, limb);
        slp_fit_length(p, 5 * N + 16, 5 * N + 16, 0);
        v = flint_malloc(N * sizeof(slp_val));
        xv = flint_malloc(N * sizeof(ulong));
        args = flint_malloc(N * sizeof(void *));
        for (k = 0; k < N; k++)
            v[k] = slp_scalar(p, SLP_MAIN);
        t = v[N - 1];
        for (k = N - 2; k >= 0; k--)
            t = slp_xor(p, slp_mul(p, t, slp_const_main(p, (ulong []) { 3 })), v[k]);
        slp_return(p, t);

        for (k = 0; k < N; k++)
        {
            xv[k] = n_randtest(state);
            args[k] = xv + k;
        }

        if (N > SLP_A64_MAX_ARGS)
        {
            slp_code_t f;
            int status;

            slp_code_init(f);
            status = slp_compile(f, c, p, _compile_opts());
            if (status != SLP_ERR_UNSUPPORTED)
                TEST_FUNCTION_FAIL("%wd arguments: status %d\n", N, status);
            slp_code_clear(f);
        }
        else
            _compile_check_args(c, p, args, "many arguments");

        flint_free(v);
        flint_free(xv);
        flint_free(args);
        slp_clear(p);
    }

    /* spilling: large random programs of every preset, with operands drawn
       from all values, so that many are live */
    {
        slong nr_spilled = 0;

        /* (about one in five spills) */
        for (iter = 0; iter < 30 * flint_test_multiplier(); iter++)
        {
            slp_randtest_opts_struct o;
            slp_randtest_spec_t spec;
            slp_t p;
            slp_code_t f;
            gr_ctx_struct * ctx = n_randint(state, 2) ? limb : uint[n_randint(state, 3)];

            slp_randtest_opts_init(&o, ctx, n_randint(state, SLP_RAND_MIXED + 1));
            o.nr_ins = 100 + n_randint(state, 400);
            o.nr_ret = (int) n_randint(state, 3);
            o.locality = n_randint(state, 200);

            slp_init(p, ctx);
            slp_randtest_spec_init(spec);
            slp_code_init(f);
            slp_randtest(p, spec, state, &o);

            if (slp_compile(f, c, p, _compile_opts()) != SLP_SUCCESS)
                TEST_FUNCTION_FAIL("large program not compiled\n");
            nr_spilled += (c->mir.nr_slot != 0);
            if (_COMPILE_RUNS && !_compile_agrees(f, p, spec, state, 2))
            {
                slp_print(p);
                flint_printf("\n");
                _slp_code_print(c->code.data, c->code.len, SLP_ARCH_ARM64);
                TEST_FUNCTION_FAIL("large program disagrees\n");
            }

            slp_code_clear(f);
            slp_clear(p);
            slp_randtest_spec_clear(spec);
        }

        if (nr_spilled == 0)
            TEST_FUNCTION_FAIL("no large program spilled\n");
    }

    /* do loops on a compare made just before (so on its flags), stepping
       by more than 1 so that the conditions differ: x = s, 2s, ... while
       x < b, x <= b, not b < x, not b <= x, x == b or not x != b (all of
       which end; NOT inverts the condition on the flags) */
    {
        slong i;

        for (i = 0; i < 6; i++)
            {
                int64_t st, bound;

                for (st = 1; st <= 4; st++)
                    for (bound = -1; bound <= 13; bound++)
                    {
                        slp_t p;
                        slp_val s, b, x, cond, zero;
                        slp_do d;
                        void * args[2] = { &st, &bound };

                        slp_init(p, limb);
                        slp_fit_length(p, 16, 16, 8);
                        s = slp_scalar(p, SLP_Z64);
                        b = slp_scalar(p, SLP_Z64);
                        zero = slp_const_z64(p, 0);
                        d = slp_do_begin(p, 1, &zero);
                        x = slp_add(p, slp_do_carried(d, 0), s);
                        switch (i)
                        {
                            case 0: cond = slp_lt(p, x, b); break;
                            case 1: cond = slp_le(p, x, b); break;
                            case 2: cond = slp_not(p, slp_lt(p, b, x)); break;
                            case 3: cond = slp_not(p, slp_le(p, b, x)); break;
                            case 4: cond = slp_eq(p, x, b); break;
                            default: cond = slp_not(p, slp_ne(p, x, b)); break;
                        }
                        slp_do_end(p, d, cond, &x, &x);
                        slp_return(p, x);

                        _compile_check_args(c, p, args, "do on flags");
                        slp_clear(p);
                    }
            }
    }

    /* an n-limb add is three arguments (the length is unused), n times two
       loads, adds or adcs and a store, then a cset for the carry and ret,
       with the loads and stores of neighbouring limbs paired (ldp, stp) */
    {
        slong n, k, nr_cset, nr_add;

        for (n = 1; n <= 8; n++)
        {
            slp_t p;
            slp_arr A, B, R;
            slp_val len, cy;
            slp_code_t f;

            slp_init(p, limb);
            slp_fit_length(p, 8 * n + 8, 8 * n + 16, 0);
            A = slp_input(p, SLP_MAIN);
            B = slp_input(p, SLP_MAIN);
            R = slp_output(p, SLP_MAIN);
            len = slp_scalar(p, SLP_Z64);
            slp_arr_len(p, A, len);
            slp_arr_len(p, B, len);
            slp_arr_len(p, R, len);
            cy = slp_const_carry(p, 0);
            for (k = 0; k < n; k++)
            {
                slp_val r, i = slp_const_z64(p, k);

                slp_adc(p, &r, &cy, slp_load(p, A, i, 0), slp_load(p, B, i, 0), cy);
                slp_store(p, R, i, 0, r);
            }
            slp_return(p, cy);

            slp_code_init(f);
            if (slp_compile(f, c, p, _compile_opts()) != SLP_SUCCESS)
                TEST_FUNCTION_FAIL("add_n: not compiled\n");

            nr_cset = nr_add = 0;
            for (k = 0; k < c->mir.nr_ins; k++)
            {
                unsigned op = c->mir.ins[k].op;

                nr_cset += (op == A64M_CSET);
                nr_add += (op == A64M_ADDS || op == A64M_ADCS);
            }
            if (nr_cset != 1 || nr_add != n || c->mir.nr_ins != 4 * n + 6 - 3 * (n / 2))
            {
                _slp_mir_print(&c->mir);
                TEST_FUNCTION_FAIL("add_n %wd: %wd csets, %wd adds\n", n, nr_cset, nr_add);
            }

            slp_code_clear(f);
            slp_clear(p);
        }
    }

    /* carries kept in the flags, and moved out where something writes
       them in between: random code on carries, with loops and ifs */
    for (iter = 0; iter < 2000 * flint_test_multiplier(); iter++)
    {
        slp_t p;
        _flags_gen g;
        ulong xx[4];
        int cc;
        int64_t nn = 1 + n_randint(state, 4);
        void * args[6];
        slong k;

        slp_init(p, limb);
        slp_fit_length(p, 16, 32, 8);
        g.p = p;
        g.state = state;
        g.nr_limb = g.nr_carry = 0;
        for (k = 0; k < 4; k++)
        {
            _flags_push(&g, slp_scalar(p, SLP_MAIN));
            xx[k] = n_randtest(state);
            args[k] = xx + k;
        }
        _flags_push(&g, slp_scalar(p, SLP_CARRY));
        cc = (int) n_randint(state, 2);
        args[4] = &cc;
        g.n = slp_scalar(p, SLP_Z64);
        args[5] = &nn;

        _flags_block(&g, 0);
        slp_fit_length(p, 8, 16, 0);
        slp_return2(p, g.limb[g.nr_limb - 1 - n_randint(state, FLINT_MIN(g.nr_limb, 3))],
                _flags_carry(&g));

        _compile_check_args(c, p, args, "flags");
        slp_clear(p);
    }

    /* a loop carrying a carry, in every way it may be kept in the flags or
       moved out: bit 0, ADC or SBB reads it (so it is in the flags as
       carry or borrow); bit 1, the next is made by ADC or SBB; bit 2, the
       next is its NOT; bit 3, a compare before it is read; bit 4, it is
       read again after the next is made; bit 5, a min after the next is
       made; bits 6 and 7, it starts as 0, 1, an argument or its NOT; bit 8,
       an ADC reads the result, else it is returned; bit 9, it starts as the
       carry of an ADC before, read again after */
    {
        slong mask, t;

        for (mask = 0; mask < 1024; mask++)
            for (t = 0; t < 4; t++)
            {
                slp_t p;
                slp_val x, y, ca, n, init[2], next[2], res[2], cy, v, r, c1, r2, c2;
                slp_loop l;
                ulong xx = n_randtest(state), yy = n_randtest(state);
                int cc = (int) n_randint(state, 2);
                int64_t nn = 1 + t + (t == 3);
                void * args[4] = { &xx, &yy, &cc, &nn };

                slp_init(p, limb);
                slp_fit_length(p, 32, 64, 8);
                x = slp_scalar(p, SLP_MAIN);
                y = slp_scalar(p, SLP_MAIN);
                ca = slp_scalar(p, SLP_CARRY);
                n = slp_scalar(p, SLP_Z64);
                switch ((mask >> 6) & 3)
                {
                    case 0: init[0] = slp_const_carry(p, 0); break;
                    case 1: init[0] = slp_const_carry(p, 1); break;
                    case 2: init[0] = ca; break;
                    default: init[0] = slp_not(p, ca);
                }
                if (mask & 512)
                {
                    slp_val u;

                    slp_adc(p, &u, &init[0], x, y, init[0]);
                }
                init[1] = x;
                l = slp_loop_begin(p, n, 1, 1, 2, init);
                cy = slp_loop_carried(l, 0);
                v = slp_loop_carried(l, 1);
                if (mask & 8)
                    v = slp_sel(p, slp_lt(p, v, y), y, v);
                if (mask & 1)
                    slp_sbb(p, &r, &c1, v, y, cy);
                else
                    slp_adc(p, &r, &c1, v, y, cy);
                if (mask & 2)
                    slp_sbb(p, &r2, &c2, r, x, c1);
                else
                    slp_adc(p, &r2, &c2, r, x, c1);
                if (mask & 16)
                    r2 = slp_sel(p, cy, r2, slp_xor(p, r2, y));
                if (mask & 32)
                    r2 = slp_min(p, r2, slp_xor(p, x, y));
                next[0] = (mask & 4) ? slp_not(p, c2) : c2;
                next[1] = r2;
                slp_loop_end(p, l, next, res);
                if (mask & 512)
                    res[1] = slp_sel(p, init[0], res[1], slp_add(p, res[1], x));
                if (mask & 256)
                {
                    slp_val s, sc;

                    slp_adc(p, &s, &sc, res[1], y, res[0]);
                    slp_return2(p, s, sc);
                }
                else
                    slp_return2(p, res[1], res[0]);

                _compile_check_args(c, p, args, "carried carry");
                slp_clear(p);
            }
    }

    /* random loops for unrolling, with trip counts meeting their facts:
       the arrays and returned values agree with slp_run */
    for (iter = 0; iter < 300 * flint_test_multiplier(); iter++)
    {
        slp_t p;
        int32_t min, mult;
        int64_t cn;
        slong t, k;

        _unroll_program(p, limb, state, &min, &mult, &cn);

        for (t = 0; t < 4; t++)
        {
            ulong arr[2][4][64 + 32], xs = n_randtest(state);
            int64_t n, len;
            int cs = (int) n_randint(state, 2);
            uint64_t ret[2][2] = { { 0, 0 }, { 0, 0 } };
            slp_code_t f;
            slong j;

            do
                n = mult * (int64_t) n_randint(state, 64 / mult + 1);
            while (n < min);
            if (cn >= 0)
                n = cn;
            len = n + 32;
            for (k = 0; k < 4; k++)
                for (j = 0; j < 64 + 32; j++)
                    arr[0][k][j] = arr[1][k][j] = n_randtest(state);

            slp_code_init(f);
            if (slp_compile(f, c, p, _compile_opts()) != SLP_SUCCESS)
            {
                slp_print(p);
                TEST_FUNCTION_FAIL("unrolled loop: not compiled\n");
            }
            if (_COMPILE_RUNS)
            {
                for (j = 0; j < 2; j++)
                {
                    void * args[8] = { arr[j][0], arr[j][1], arr[j][2], arr[j][3], &n, &len, &xs, &cs };

                    if (j == 0)
                        slp_run(ret[0], p, args, SLP_RUN_DEBUG);
                    else
                        ((_compile_boxed_fn) f->boxed)(ret[1], args);
                }
                if (memcmp(arr[0], arr[1], sizeof(arr[0])) != 0
                        || ret[0][0] != ret[1][0] || ret[0][1] != ret[1][1])
                {
                    slp_print(p);
                    flint_printf("\n");
                    _slp_mir_print(&c->mir);
                    TEST_FUNCTION_FAIL("unrolled loop: disagrees with slp_run (n = %wd)\n", (slong) n);
                }
            }
            slp_code_clear(f);
        }
        slp_clear(p);
    }

    /* pairs made in an unrolled body cover two words, which an access
       moving past them must respect: stores to 5, 6, 6 and 7 (the first
       two pair, and the third must not move past them to pair with the
       fourth), and a store to 5, a load from 7, a store to 6 and a load
       from 6 (the stores pair, and the load from 6 must not move up past
       them to pair with that from 7) */
    {
        int which;

        for (which = 0; which < 2; which++)
        {
            slp_t p;
            slp_arr A;
            slp_val n, len, a, b, res;
            slp_loop l;
            int64_t nn, ln;
            slong k;

            slp_init(p, limb);
            slp_fit_length(p, 32, 64, 8);
            A = slp_inplace(p, SLP_MAIN);
            n = slp_scalar(p, SLP_Z64);
            len = slp_scalar(p, SLP_Z64);
            slp_arr_len(p, A, len);
            l = slp_loop_begin(p, n, 1, 1, 0, NULL);
            a = slp_load(p, A, l.index, 0);
            b = slp_load(p, A, l.index, 1);
            if (which == 0)
            {
                slp_store(p, A, l.index, 5, a);
                slp_store(p, A, l.index, 6, b);
                slp_store(p, A, l.index, 6, slp_xor(p, a, b));
                slp_store(p, A, l.index, 7, slp_add(p, a, b));
            }
            else
            {
                slp_store(p, A, l.index, 5, a);
                res = slp_load(p, A, l.index, 7);
                slp_store(p, A, l.index, 6, b);
                slp_store(p, A, l.index, 2, slp_xor(p, res, slp_load(p, A, l.index, 6)));
            }
            slp_loop_end(p, l, NULL, NULL);

            for (nn = 1; nn <= 9; nn++)
            {
                ulong arr[2][9 + 8];
                uint64_t ret[2];
                slp_code_t f;

                ln = nn + 8;
                for (k = 0; k < ln; k++)
                    arr[0][k] = arr[1][k] = n_randtest(state);
                slp_code_init(f);
                if (slp_compile(f, c, p, _compile_opts()) != SLP_SUCCESS)
                    TEST_FUNCTION_FAIL("pairs: not compiled\n");
                if (_COMPILE_RUNS)
                {
                    void * a0[2] = { arr[0], &nn }, * a1[2] = { arr[1], &nn };
                    void * x0[3] = { a0[0], a0[1], &ln }, * x1[3] = { a1[0], a1[1], &ln };

                    slp_run(ret, p, x0, SLP_RUN_DEBUG);
                    ((_compile_boxed_fn) f->boxed)(ret, x1);
                    if (memcmp(arr[0], arr[1], ln * sizeof(ulong)) != 0)
                    {
                        _slp_mir_print(&c->mir);
                        TEST_FUNCTION_FAIL("pairs (%d): disagree with slp_run (n = %wd)\n", which, (slong) nn);
                    }
                }
                slp_code_clear(f);
            }
            slp_clear(p);
        }
    }

    /* zero as an operand, in xzr: of ADC and SBB (with carries in of 0, 1
       or a variable, where a carry of 1 compares the first operand), SEL,
       MIN and MAX, AND, MUL and FMA, and stored */
    for (iter = 0; iter < 30 * flint_test_multiplier(); iter++)
    {
        slp_t p;
        slp_val x, y, cz, z, zz, r[16], cin, s0, c0;
        slp_arr A;
        ulong xx = n_randtest(state), yy = n_randtest(state), out[2] = { 1, 1 };
        int cc = (int) n_randint(state, 2);
        int64_t zv = (int64_t) n_randint(state, 3) - 1;
        void * args[5] = { out, &xx, &yy, &cc, &zv };
        slong k, nr = 0, which = n_randint(state, 4);

        slp_init(p, limb);
        slp_fit_length(p, 64, 128, 8);
        A = slp_output(p, SLP_MAIN);
        x = slp_scalar(p, SLP_MAIN);
        y = slp_scalar(p, SLP_MAIN);
        cz = slp_scalar(p, SLP_CARRY);
        zz = slp_scalar(p, SLP_Z64);
        slp_arr_len(p, A, slp_const_z64(p, 2));
        z = slp_const_main(p, (ulong []) { 0 });
        cin = (which == 0) ? slp_const_carry(p, 0) : (which == 1) ? slp_const_carry(p, 1) : cz;

        slp_adc(p, &r[nr], &c0, z, x, cin); nr++;
        r[nr++] = slp_sel(p, c0, z, y);
        slp_adc(p, &r[nr], &c0, x, z, cin); nr++;
        r[nr++] = slp_sel(p, c0, y, z);
        slp_sbb(p, &r[nr], &c0, z, x, cin); nr++;
        r[nr++] = slp_sel(p, c0, x, z);
        slp_sbb(p, &r[nr], &c0, x, z, cin); nr++;
        r[nr++] = slp_sel(p, c0, z, x);
        r[nr++] = slp_max(p, z, x);
        r[nr++] = slp_min(p, y, z);
        r[nr++] = slp_and(p, x, slp_add(p, y, z));
        r[nr++] = slp_fma(p, x, y, z);
        r[nr++] = slp_mul(p, x, slp_xor(p, y, z));
        s0 = slp_add(p, slp_max(p, zz, slp_const_z64(p, 0)), slp_min(p, slp_const_z64(p, 0), zz));
        slp_store(p, A, slp_const_z64(p, 0), 0, z);
        slp_store(p, A, slp_const_z64(p, 0), 1, r[n_randint(state, nr)]);

        {
            slp_val t = slp_xor(p, r[0], slp_const_main(p, (ulong []) { 0 }));

            for (k = 1; k < nr; k++)
                t = slp_add(p, slp_mul(p, t, slp_const_main(p, (ulong []) { 3 })), r[k]);
            slp_return2(p, t, s0);
        }

        _compile_check_args(c, p, args, "zero operands");
        slp_clear(p);
    }

    /* a loop whose next value is its index (which is then stepped into a
       new register, not in place) */
    {
        int64_t nn;

        for (nn = 1; nn <= 4; nn++)
        {
            slp_t p;
            slp_val n, init[2], next[2], res[2], one;
            slp_loop l;
            void * args[1] = { &nn };

            slp_init(p, limb);
            slp_fit_length(p, 16, 32, 8);
            n = slp_scalar(p, SLP_Z64);
            one = slp_const_z64(p, 1);
            init[0] = slp_const_z64(p, 7);
            init[1] = one;
            l = slp_loop_begin(p, n, 1, 1, 2, init);
            next[0] = l.index;
            next[1] = slp_add(p, slp_mul(p, slp_loop_carried(l, 1), slp_const_z64(p, 3)), l.index);
            slp_loop_end(p, l, next, res);
            slp_return2(p, res[0], res[1]);

            _compile_check_args(c, p, args, "next is the index");
            slp_clear(p);
        }
    }

    /* an add or subtract of n limbs as a loop is unrolled 4 times and keeps
       its carry in the flags: the main loop has 4 adcs or sbcs, loads and
       stores in pairs, and no cset, compare, constant made or copy of a
       register; its 3 pointers are stepped by their first ldp or stp
       (post-index), and it ends with sub and cbnz */
    {
        int sub;

        for (sub = 0; sub < 2; sub++)
        {
            slp_t p;
            slp_arr A, B, R;
            slp_val len, cy, a, b, r, res;
            slp_loop l;
            slp_code_t f;
            slong k, head = -1, end = -1, nr_carry = 0, nr_bad = 0, nr_step = 0, nr_pair = 0, nr_post = 0;
            ulong xa[9], xb[9], xr[9];
            int64_t n;
            void * args[4] = { xr, xa, xb, &n };

            slp_init(p, limb);
            slp_fit_length(p, 16, 32, 8);
            R = slp_output(p, SLP_MAIN);
            A = slp_input(p, SLP_MAIN);
            B = slp_input(p, SLP_MAIN);
            len = slp_scalar(p, SLP_Z64);
            slp_arr_len(p, R, len);
            slp_arr_len(p, A, len);
            slp_arr_len(p, B, len);
            cy = slp_const_carry(p, 0);
            l = slp_loop_begin(p, len, 1, 1, 1, &cy);
            a = slp_load(p, A, l.index, 0);
            b = slp_load(p, B, l.index, 0);
            if (sub)
                slp_sbb(p, &r, &cy, a, b, slp_loop_carried(l, 0));
            else
                slp_adc(p, &r, &cy, a, b, slp_loop_carried(l, 0));
            slp_store(p, R, l.index, 0, r);
            slp_loop_end(p, l, &cy, &res);
            slp_return(p, res);

            slp_code_init(f);
            if (slp_compile(f, c, p, _compile_opts()) != SLP_SUCCESS)
                TEST_FUNCTION_FAIL("add_n loop: not compiled\n");

            /* the main loop: from the label the last cbnz goes to */
            for (k = 0; k < c->mir.nr_ins; k++)
                if (c->mir.ins[k].op == A64M_CBNZ)
                    end = k;
            for (k = 0; end >= 0 && k < end; k++)
                if (c->mir.ins[k].op == SLP_MIR_LABEL && c->mir.ins[k].aux == c->mir.ins[end].aux)
                    head = k;
            for (k = head + 1; head >= 0 && k < end; k++)
            {
                unsigned op = c->mir.ins[k].op;
                const uint32_t * o = c->mir.opnd + c->mir.ins[k].opnd;

                nr_carry += (op == A64M_ADCS || op == A64M_SBCS);
                nr_pair += (op == A64M_LDP || op == A64M_STP);
                nr_post += (op == A64M_LDPPOST || op == A64M_STPPOST);
                nr_bad += (op == A64M_CSET || op == A64M_CMP || op == A64M_CMPI || op == A64M_CMPZ
                           || op == A64M_MOVZ || op == A64M_MOVN || op == A64M_MOVI
                           || op == A64M_LDR || op == A64M_STR || op == A64M_LDRX || op == A64M_STRX);
                /* the pointers and counter stepped in their registers */
                if (op == A64M_ADDI || op == A64M_SUBI)
                    nr_step += (o[0] == o[1]);
                /* the copy at the end moves no register */
                if (op == SLP_MIR_COPY)
                {
                    const slp_mins_struct * y = c->mir.ins + k;
                    slong j;

                    for (j = 0; j < y->nr_def; j++)
                        nr_bad += (c->mir.vreg[c->mir.opnd[y->opnd + j]].cls == SLP_RC_GPR);
                }
            }
            if (head < 0 || c->mir.ins[end - 1].op != A64M_SUBI
                    || nr_carry != 4 || nr_pair != 3 || nr_post != 3 || nr_bad != 0 || nr_step != 1)
            {
                _slp_mir_print(&c->mir);
                TEST_FUNCTION_FAIL("add_n loop (sub %d): not unrolled with the carry in the flags\n", sub);
            }

            for (n = 1; n <= 9; n++)
            {
                for (k = 0; k < 9; k++)
                {
                    xa[k] = n_randtest(state);
                    xb[k] = n_randtest(state);
                }
                _compile_check_args(c, p, args, "add_n loop");
            }

            slp_code_clear(f);
            slp_clear(p);
        }
    }

    /* a loop of addmul_1 that chains both carries (as two carried values)
       has them merged into its carried word, and is then rechained as
       addmul_1: its main loop has no cset or compare (and no copy of a
       register), with adcs for its carries */
    {
        slp_t p;
        slp_arr A, R;
        slp_val len, b, zl, init[3], c1, c2, h, a, r, lo, hi, s, t, next[3], res[3], u, v, w;
        slp_loop l;
        slp_code_t f;
        slong k, head = -1, end = -1, nr_carry = 0, nr_cset = 0, nr_cmp = 0;
        ulong xa[24], xr[24], xr2[24], xb;
        int64_t n;
        void * args[4] = { xr, xa, &n, &xb };

        slp_init(p, limb);
        slp_fit_length(p, 24, 48, 8);
        R = slp_inplace(p, SLP_MAIN);
        A = slp_input(p, SLP_MAIN);
        len = slp_scalar(p, SLP_Z64);
        b = slp_scalar(p, SLP_MAIN);
        slp_arr_len(p, R, len);
        slp_arr_len(p, A, len);
        zl = slp_const_main(p, (ulong []) { 0 });
        init[0] = init[1] = slp_const_carry(p, 0);
        init[2] = zl;
        l = slp_loop_begin(p, len, 1, 1, 3, init);
        c1 = slp_loop_carried(l, 0);
        c2 = slp_loop_carried(l, 1);
        h = slp_loop_carried(l, 2);
        a = slp_load(p, A, l.index, 0);
        r = slp_load(p, R, l.index, 0);
        slp_mulfull(p, &lo, &hi, a, b);
        slp_adc(p, &s, &next[0], lo, h, c1);
        slp_adc(p, &t, &next[1], r, s, c2);
        slp_store(p, R, l.index, 0, t);
        next[2] = hi;
        slp_loop_end(p, l, next, res);
        slp_adc(p, &u, &v, res[2], zl, res[0]);
        slp_adc(p, &w, &v, u, zl, res[1]);
        slp_return(p, w);

        slp_code_init(f);
        if (slp_compile(f, c, p, _compile_opts()) != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("addmul_1c loop: not compiled\n");

        for (k = 0; k < c->mir.nr_ins; k++)
            if (c->mir.ins[k].op == A64M_CBNZ)
                end = k;
        for (k = 0; end >= 0 && k < end; k++)
            if (c->mir.ins[k].op == SLP_MIR_LABEL && c->mir.ins[k].aux == c->mir.ins[end].aux)
                head = k;
        for (k = head + 1; head >= 0 && k < end; k++)
        {
            unsigned op = c->mir.ins[k].op;

            nr_carry += (op == A64M_ADCS);
            nr_cset += (op == A64M_CSET);
            nr_cmp += (op == A64M_CMP || op == A64M_CMPI || op == A64M_CMPZ);
            /* (the carry in a register is set there by its cset, not copied) */
            if (op == SLP_MIR_COPY)
            {
                const slp_mins_struct * y = c->mir.ins + k;
                slong j;

                for (j = 0; j < y->nr_def; j++)
                    nr_cset += 3 * (c->mir.vreg[c->mir.opnd[y->opnd + j]].cls == SLP_RC_GPR);
            }
        }
        if (head < 0 || nr_carry < 4 || nr_cset != 0 || nr_cmp != 0)
        {
            _slp_mir_print(&c->mir);
            TEST_FUNCTION_FAIL("addmul_1c loop: %wd adcs, %wd csets, %wd compares\n",
                nr_carry, nr_cset, nr_cmp);
        }

        for (n = 1; n <= 20 && _COMPILE_RUNS; n++)
        {
            uint64_t ret[2][2] = { { 0, 0 }, { 0, 0 } };

            for (k = 0; k < 24; k++)
            {
                xa[k] = n_randtest(state);
                xr[k] = xr2[k] = n_randtest(state);
            }
            xb = n_randtest(state);
            slp_run(ret[0], p, args, SLP_RUN_DEBUG);
            args[0] = xr2;
            ((_compile_boxed_fn) f->boxed)(ret[1], args);
            args[0] = xr;
            if (memcmp(xr, xr2, sizeof(xr)) != 0 || ret[0][0] != ret[1][0])
                TEST_FUNCTION_FAIL("addmul_1c loop: disagrees with slp_run (n = %wd)\n", (slong) n);
        }

        slp_code_clear(f);
        slp_clear(p);
    }

    /* addmul_1 carrying only the high limb, with assumes that adding the
       carries to it does not overflow: compiled, it agrees with slp_run
       (in debug mode, which checks the assumes) */
    {
        slp_t p;
        slp_arr A, R;
        slp_val len, b, zl, zc, h, a, r, lo, hi, s, c1, t, c2, h1, z1, h2, z2, res;
        slp_loop l;
        slp_code_t f;
        slong k;
        ulong xa[24], xr[24], xr2[24], xb;
        int64_t n;
        void * args[4] = { xr, xa, &n, &xb };

        slp_init(p, limb);
        slp_fit_length(p, 24, 48, 8);
        R = slp_inplace(p, SLP_MAIN);
        A = slp_input(p, SLP_MAIN);
        len = slp_scalar(p, SLP_Z64);
        b = slp_scalar(p, SLP_MAIN);
        slp_arr_len(p, R, len);
        slp_arr_len(p, A, len);
        zl = slp_const_main(p, (ulong []) { 0 });
        zc = slp_const_carry(p, 0);
        l = slp_loop_begin(p, len, 1, 1, 1, &zl);
        h = slp_loop_carried(l, 0);
        a = slp_load(p, A, l.index, 0);
        r = slp_load(p, R, l.index, 0);
        slp_mulfull(p, &lo, &hi, a, b);
        slp_adc(p, &s, &c1, lo, h, zc);
        slp_adc(p, &t, &c2, r, s, zc);
        slp_store(p, R, l.index, 0, t);
        slp_adc(p, &h1, &z1, hi, zl, c1);
        slp_assume(p, slp_not(p, z1));
        slp_adc(p, &h2, &z2, h1, zl, c2);
        slp_assume(p, slp_not(p, z2));
        slp_loop_end(p, l, &h2, &res);
        slp_return(p, res);

        slp_code_init(f);
        if (slp_compile(f, c, p, _compile_opts()) != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("addmul_1 with assumes: not compiled\n");

        for (n = 1; n <= 20 && _COMPILE_RUNS; n++)
        {
            uint64_t ret[2][2] = { { 0, 0 }, { 0, 0 } };

            for (k = 0; k < 24; k++)
            {
                xa[k] = n_randtest(state);
                xr[k] = xr2[k] = n_randtest(state);
            }
            xb = n_randtest(state);
            slp_run(ret[0], p, args, SLP_RUN_DEBUG);
            args[0] = xr2;
            ((_compile_boxed_fn) f->boxed)(ret[1], args);
            args[0] = xr;
            if (memcmp(xr, xr2, sizeof(xr)) != 0 || ret[0][0] != ret[1][0])
                TEST_FUNCTION_FAIL("addmul_1 with assumes: disagrees with slp_run (n = %wd)\n", (slong) n);
        }

        slp_code_clear(f);
        slp_clear(p);
    }

    /* a loop of mul_1 (limbs times a limb, carrying a limb) makes no
       constant: its zeros are xzr */
    {
        slp_t p;
        slp_arr A, R;
        slp_val len, b, zl, zc, cy, lo, hi, sl, c1, t, u, res;
        slp_loop l;
        slp_code_t f;
        slong k, head = -1, nr_bad = 0;
        ulong xa[3] = { 5, UWORD_MAX, 7 }, xr[3], xb = UWORD_MAX - 2;
        int64_t n = 3;
        void * args[4] = { xr, xa, &n, &xb };

        slp_init(p, limb);
        slp_fit_length(p, 16, 32, 8);
        R = slp_output(p, SLP_MAIN);
        A = slp_input(p, SLP_MAIN);
        len = slp_scalar(p, SLP_Z64);
        b = slp_scalar(p, SLP_MAIN);
        slp_arr_len(p, R, len);
        slp_arr_len(p, A, len);
        zl = slp_const_main(p, (ulong []) { 0 });
        zc = slp_const_carry(p, 0);
        l = slp_loop_begin(p, len, 1, 1, 1, &zl);
        cy = slp_loop_carried(l, 0);
        slp_mulfull(p, &lo, &hi, slp_load(p, A, l.index, 0), b);
        slp_adc(p, &sl, &c1, lo, cy, zc);
        slp_adc(p, &t, &u, hi, zl, c1);
        slp_store(p, R, l.index, 0, sl);
        slp_loop_end(p, l, &t, &res);
        slp_return(p, res);

        slp_code_init(f);
        if (slp_compile(f, c, p, _compile_opts()) != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("mul_1 loop: not compiled\n");
        for (k = 0; k < c->mir.nr_ins; k++)
        {
            unsigned op = c->mir.ins[k].op;

            if (op == SLP_MIR_LABEL)
                head = k;
            if (head >= 0)
                nr_bad += (op == A64M_MOVZ || op == A64M_MOVN || op == A64M_MOVI);
        }
        if (head < 0 || nr_bad != 0)
        {
            _slp_mir_print(&c->mir);
            TEST_FUNCTION_FAIL("mul_1 loop: constants made in the loop\n");
        }
        _compile_check_args(c, p, args, "mul_1 loop");

        slp_code_clear(f);
        slp_clear(p);
    }

    /* the inverses of odd limbs of each width, of 8 bits all of them */
    for (iter = 0; iter < 4 * (128 + 100 * flint_test_multiplier()); iter++)
    {
        gr_ctx_struct * ctx = (iter % 4 < 3) ? uint[iter % 4] : limb;
        ulong x = (iter < 4 * 128) ? 2 * (iter / 4) + 1 : n_randtest(state) | 1;
        uint8_t x8 = (uint8_t) x;
        uint16_t x16 = (uint16_t) x;
        uint32_t x32 = (uint32_t) x;
        void * args[1];
        slp_t p;

        args[0] = (ctx->sizeof_elem == 1) ? (void *) &x8 : (ctx->sizeof_elem == 2) ? (void *) &x16
                : (ctx->sizeof_elem == 4) ? (void *) &x32 : (void *) &x;
        slp_init(p, ctx);
        slp_fit_length(p, 8, 8, 8);
        slp_return(p, slp_inv(p, slp_scalar(p, SLP_MAIN)));
        _compile_check_args(c, p, args, "inv");
        slp_clear(p);
    }

    /* udivrem_2by1, of a divisor and its inverse that are arguments: with
       quotients and remainders at their ends, and of divisors about 2^63,
       2^64 and 2^63 + 2^32, where both corrections of the quotient occur */
    {
        slp_t p;
        slp_val hi, lo, d, dinv, q, r;

        slp_init(p, limb);
        slp_fit_length(p, 8, 8, 8);
        hi = slp_scalar(p, SLP_MAIN);
        lo = slp_scalar(p, SLP_MAIN);
        d = slp_scalar(p, SLP_MAIN);
        dinv = slp_scalar(p, SLP_MAIN);
        slp_udivrem_2by1(p, &q, &r, hi, lo, d, dinv);
        slp_return2(p, q, r);
        for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
        {
            ulong top = UWORD(1) << (FLINT_BITS - 1), vd, vq, vr, vhi, vlo, vdinv;
            void * args[4] = { &vhi, &vlo, &vd, &vdinv };

            switch (n_randint(state, 4))
            {
                case 0: vd = top + n_randint(state, 8); break;
                case 1: vd = -(1 + n_randint(state, 8)); break;
                case 2: vd = top + (UWORD(1) << 32) - 4 + n_randint(state, 8); break;
                default: vd = n_randtest(state) | top; break;
            }
            vq = n_randint(state, 2) ? n_randtest(state) : -(1 + n_randint(state, 8));
            vr = n_randint(state, 2) ? n_randint(state, vd) : n_randint(state, 2) ? vd - 1 : 0;
            umul_ppmm(vhi, vlo, vq, vd);
            add_ssaaaa(vhi, vlo, vhi, vlo, 0, vr);
            vdinv = n_preinvert_limb(vd);
            _compile_check_args(c, p, args, "udivrem_2by1");
        }
        slp_clear(p);
    }

    /* in a loop, a constant and longer ones that movk makes from it, in every
       order: moved out of the loop, they cannot share the register of the
       first, which movk writes */
    {
        static const ulong w[4] = { UWORD(0x12345678), UWORD(0x9abc12345678),
            UWORD(0xdef012345678), UWORD(0x1357def012345678) };
        int i, j, k;

        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                for (k = 0; k < 4; k++)
                {
                    slp_t p;
                    slp_loop l;
                    slp_val n, s, res;
                    ulong x = n_randlimb(state);
                    int64_t nn = 5;
                    void * args[2] = { &x, &nn };

                    slp_init(p, limb);
                    slp_fit_length(p, 16, 32, 8);
                    s = slp_scalar(p, SLP_MAIN);
                    n = slp_scalar(p, SLP_Z64);
                    l = slp_loop_begin(p, n, 1, 1, 1, &s);
                    s = slp_loop_carried(l, 0);
                    s = slp_mul(p, slp_xor(p, s, slp_const_main(p, w + i)), slp_const_main(p, w + j));
                    s = slp_xor(p, s, slp_const_main(p, w + k));
                    slp_loop_end(p, l, &s, &res);
                    slp_return(p, res);
                    _compile_check_args(c, p, args, "constants sharing chunks");
                    slp_clear(p);
                }
    }

    /* not supported: MAIN values over Z */
    {
        slp_t p;
        slp_code_t f;
        slp_val r;

        slp_code_init(f);
        slp_init(p, zz);
        slp_fit_length(p, 4, 4, 0);
        r = slp_scalar(p, SLP_MAIN);
        slp_store(p, slp_output(p, SLP_MAIN), slp_const_z64(p, 0), 0, slp_add(p, r, r));
        slp_arr_len(p, 0, slp_const_z64(p, 1));
        if (slp_compile(f, c, p, _compile_opts()) != SLP_ERR_UNSUPPORTED || f->entry != NULL)
            TEST_FUNCTION_FAIL("fmpz compiled\n");
        slp_clear(p);
        slp_code_clear(f);
    }

    /* bit counts, rounding and the bits of floats, for arm64 without CSSC
       and with it, and for x86-64 without popcnt and tzcnt, with them, and
       with AVX-512 (run on a host that has the features) */
    {
        static const struct { slp_arch_t arch; uint64_t features; } tg[5] = {
            { SLP_ARCH_ARM64, 0 }, { SLP_ARCH_ARM64, SLP_ARM64_CSSC },
            { SLP_ARCH_X86_64, _COMPILE_X86_FP },
            { SLP_ARCH_X86_64, _COMPILE_X86_FP | SLP_X86_POPCNT | SLP_X86_BMI1 },
            { SLP_ARCH_X86_64, _COMPILE_X86_FP | SLP_X86_EVEX } };
        _compile_tgt T;
        slp_target_struct t, host;
        slp_opts_struct opts = { NULL, 0 };
        int k;

        slp_target_host(&host);
        for (k = 0; k < 5; k++)
        {
            memset(&t, 0, sizeof(t));
            t.arch = tg[k].arch;
            t.features = tg[k].features;
            t.model = SLP_MODEL_GENERIC;
            opts.target = &t;
            T.opts = &opts;
            T.arch = t.arch;
            T.runs = (host.arch == t.arch) && (host.features & t.features) == t.features;
            _compile_bits(c, &T, state);
        }
    }

    /* the doubles, for arm64, and for x86-64 with AVX2 and FMA, without
       AVX-512 and with it (run on a host that has the features) */
    {
        _compile_tgt T;
        slp_target_struct t, host;
        slp_opts_struct opts = { NULL, 0 };
        int evex;

        T.opts = _compile_opts();
        T.arch = SLP_ARCH_ARM64;
        T.runs = _COMPILE_RUNS;
        _compile_doubles(c, &T, state);
        _compile_relaxed(c, &T);
        _compile_hoisted(c, &T, state);

        slp_target_host(&host);
        for (evex = 0; evex < 2; evex++)
        {
            t.arch = SLP_ARCH_X86_64;
            t.features = _COMPILE_X86_FP | (evex ? SLP_X86_EVEX : 0);
            t.model = SLP_MODEL_GENERIC;
            t.vector_bits = 0;
            opts.target = &t;
            T.opts = &opts;
            T.arch = SLP_ARCH_X86_64;
            T.runs = host.arch == SLP_ARCH_X86_64 && (host.features & t.features) == t.features;
            _compile_doubles(c, &T, state);
            _compile_relaxed(c, &T);
            _compile_hoisted(c, &T, state);
        }
    }

    /* floats, as the doubles */
    {
        _compile_tgt T;
        slp_target_struct t, host;
        slp_opts_struct opts = { NULL, 0 };
        int evex;

        T.opts = _compile_opts();
        T.arch = SLP_ARCH_ARM64;
        T.runs = _COMPILE_RUNS;
        _compile_floats(c, &T, state);

        slp_target_host(&host);
        for (evex = 0; evex < 2; evex++)
        {
            t.arch = SLP_ARCH_X86_64;
            t.features = _COMPILE_X86_FP | (evex ? SLP_X86_EVEX : 0);
            t.model = SLP_MODEL_GENERIC;
            t.vector_bits = 0;
            opts.target = &t;
            T.opts = &opts;
            T.arch = SLP_ARCH_X86_64;
            T.runs = host.arch == SLP_ARCH_X86_64 && (host.features & t.features) == t.features;
            _compile_floats(c, &T, state);
        }
        _compile_drop(c, flt);
    }
    slp_compiler_clear(c);

    gr_ctx_clear(limb);
    gr_ctx_clear(uint[0]);
    gr_ctx_clear(uint[1]);
    gr_ctx_clear(uint[2]);
    gr_ctx_clear(zz);
    gr_ctx_clear(dbl);
    gr_ctx_clear(flt);

    TEST_FUNCTION_END(state);
}

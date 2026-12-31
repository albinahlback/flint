/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <stdarg.h>
#include <string.h>
#include "test_helpers.h"
#include "ulong_extras.h"
#include "fmpz.h"
#include "gr.h"
#include "dfloat.h"
#include "slp.h"
#include "../jit.h"

/* The programs being checked, printed on failure. */
static const slp_struct * _simplify_p = NULL;
static const slp_struct * _simplify_q = NULL;

static void
_simplify_print(void)
{
    if (_simplify_p != NULL)
    {
        flint_printf("p:\n");
        slp_print(_simplify_p);
    }
    if (_simplify_q != NULL)
    {
        flint_printf("q:\n");
        slp_print(_simplify_q);
    }
}

static void
_simplify_throw(flint_err_t exc, const char * msg, va_list ap)
{
    flint_vprintf(msg, ap);
    _simplify_print();
    flint_abort();
}

static slong
_simplify_count(const slp_t p, slp_op_t op)
{
    slong ix, n = 0;

    for (ix = 0; ix < p->nr_ins; ix++)
        n += (p->ins[ix].op == op);

    return n;
}

static void
_simplify_ctx(gr_ctx_t ctx, flint_rand_t state)
{
    switch (n_randint(state, 5))
    {
        case 0: gr_ctx_init_limb(ctx); break;
        case 1: gr_ctx_init_uint(ctx, 8 << n_randint(state, 4)); break;
        case 2: gr_ctx_init_fmpz(ctx); break;
        case 3:
            if (n_randint(state, 2))
                GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
            else
                gr_ctx_init_ffloat(ctx);
            break;
        default:
            _slp_randtest_nmod(ctx, state);
            break;
    }
}

/* The two-operand op on a and b. */
static slp_val
_simplify_op2(slp_t p, slp_op_t op, slp_val a, slp_val b)
{
    switch (op)
    {
        case SLP_OP_ADD: return slp_add(p, a, b);
        case SLP_OP_SUB: return slp_sub(p, a, b);
        case SLP_OP_MUL: return slp_mul(p, a, b);
        case SLP_OP_DIV: return slp_div(p, a, b);
        case SLP_OP_MIN: return slp_min(p, a, b);
        case SLP_OP_MAX: return slp_max(p, a, b);
        case SLP_OP_EQ:  return slp_eq(p, a, b);
        case SLP_OP_NE:  return slp_ne(p, a, b);
        case SLP_OP_LT:  return slp_lt(p, a, b);
        default:         return slp_le(p, a, b);
    }
}

/* simplify, then dce */
static void
_simplify_dce(slp_t q, const slp_t p)
{
    slp_simplify(q, p);
    slp_dce(q, q);
}

/* _slp_simplify with the relaxations fp, then dce */
static void
_simplify_fp(slp_t q, const slp_t p, uint32_t fp)
{
    slp_arena_struct a;
    slp_t t;

    _slp_arena_init(&a);
    slp_init(t, p->ctx);
    _slp_simplify(t, p, fp, &a);
    _slp_arena_clear(&a);
    slp_clear(q);
    *q = *t;
    slp_dce(q, q);
}

#define _SIMPLIFY_FP_ALL (SLP_FP_FINITE | SLP_FP_NO_SIGNED_ZEROS | SLP_FP_REASSOC \
                          | SLP_FP_RECIP | SLP_FP_CONTRACT)

/* Whether the double with bits w is neither infinite nor NaN. */
static int
_simplify_finite(uint64_t w, int bits)
{
    if (bits == 32)
        return ((w >> 23) & 0xff) != 0xff;
    return ((w >> 52) & 0x7ff) != 0x7ff;
}

/* The height of v in p without blocks: the longest chain of instructions
 * that make it. */
static slong
_simplify_height(const slp_t p, slp_val v)
{
    slp_ins_srcptr ins;
    slong h = 0, k;

    if (p->vals[v].kind != SLP_VAL_INS)
        return 0;
    ins = p->ins + p->vals[v].aux;
    for (k = 0; k < ins->nr_in; k++)
        h = FLINT_MAX(h, _simplify_height(p, ins->in[k]));
    return h + 1;
}

/* The number of instructions _slp_licm moves out of loops in p, and in its functions. */
static slong
_simplify_licm(const slp_t p)
{
    slp_arena_struct a;
    slp_licm_struct h;
    slong n, k;

    _slp_arena_init(&a);
    n = _slp_licm(&h, p, &a);
    _slp_arena_clear(&a);
    if (p->func == SLP_NONE && p->funcs != NULL)
        for (k = 0; k < p->funcs->nr; k++)
            n += _simplify_licm(p->funcs->body[k]);

    return n;
}

/* The depth (0 outside of any loop or if) of the instruction number nth
 * with op in p, or -1 if there is none. */
static slong
_simplify_depth(const slp_t p, slp_op_t op, slong nth)
{
    slong ix, d = 0;

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_op_t o = (slp_op_t) p->ins[ix].op;

        if (o == SLP_OP_LOOP_END || o == SLP_OP_DO_END || o == SLP_OP_FI)
            d--;
        else if (o == op && nth-- == 0)
            return d;
        if (o == SLP_OP_LOOP_BEGIN || o == SLP_OP_DO_BEGIN || o == SLP_OP_IF)
            d++;
    }

    return -1;
}

TEST_FUNCTION_START(slp_simplify, state)
{
    slong iter;

    flint_set_throw(_simplify_throw);

    /* random programs */
    for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
    {
        gr_ctx_t ctx;
        slp_t p, q, q2;
        slp_randtest_opts_struct o;
        slp_randtest_spec_t spec;
        char * s1, * s2;
        slong where, k;
        int err;

        _simplify_ctx(ctx, state);
        slp_randtest_opts_init(&o, ctx, n_randint(state, SLP_RAND_MIXED + 1));
        o.nr_ins = n_randint(state, 80);
        o.max_carried = n_randint(state, 7);
        o.max_res = n_randint(state, 7);
        o.nr_ret = n_randint(state, 4) - 1;
        o.nr_funcs = n_randint(state, 2) ? 0 : 1 + n_randint(state, 3);
        o.max_n = 1 + n_randint(state, 20);
        o.edge = n_randint(state, 1001);
        o.locality = n_randint(state, 1001);
        o.exact = n_randint(state, 2) ? 1000 : n_randint(state, 1001);

        slp_init(p, ctx);
        slp_init(q, ctx);
        slp_init(q2, ctx);
        slp_randtest_spec_init(spec);
        slp_randtest(p, spec, state, &o);
        _slp_randtest_words(p, state);

        _simplify_p = p;
        _simplify_q = q;
        slp_simplify(q, p);

        err = slp_verify(&where, q);
        if (err != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("error %d at %wd\n", err, where);

        if (q->nr_ins > p->nr_ins || q->nr_args != p->nr_args)
            TEST_FUNCTION_FAIL("%wd instructions and %wd arguments from %wd and %wd\n",
                    q->nr_ins, q->nr_args, p->nr_ins, p->nr_args);

        /* random programs are UB-free and succeed, so q behaves as p */
        if (!slp_randtest_equivalent(p, q, spec, state, 3))
        {
            _simplify_print();
            TEST_FUNCTION_FAIL("not equivalent\n");
        }

        /* with dce, once nothing is left to move out of loops (what
           becomes invariant only as it is simplified moves in the next
           round), a second round changes nothing; over a ring that is not
           ordered, the order of two MAIN constants may change */
        _simplify_dce(q, p);
        for (k = 0; k < 8 && _simplify_licm(q) != 0; k++)
            _simplify_dce(q, q);
        if (k == 8)
            TEST_FUNCTION_FAIL("still moving after 8 rounds\n");

        /* with every instruction exact, the passes keep them all so */
        for (k = 0; k < q->nr_ins && o.exact == 1000; k++)
            if (q->ins[k].op >= SLP_OP_MOVE && q->ins[k].flags != SLP_INS_EXACT)
            {
                _simplify_print();
                TEST_FUNCTION_FAIL("instruction %wd is not exact\n", k);
            }
        /* with every instruction exact, relaxations change nothing; and
           whatever they are, the output is valid */
        if (_slp_ctx_float(ctx))
        {
            uint32_t fp = (o.exact == 1000) ? _SIMPLIFY_FP_ALL : n_randint(state, 32);

            _simplify_fp(q2, p, fp);
            err = slp_verify(&where, q2);
            if (err != SLP_SUCCESS)
                TEST_FUNCTION_FAIL("relaxed %u: error %d at %wd\n", (unsigned) fp, err, where);
            if (o.exact == 1000)
            {
                slp_t q3;

                slp_init(q3, ctx);
                _simplify_fp(q3, p, 0);
                slp_get_str(&s1, q3);
                slp_get_str(&s2, q2);
                if (strcmp(s1, s2) != 0)
                {
                    _simplify_print();
                    TEST_FUNCTION_FAIL("relaxed but exact:\n%s\nstrict:\n%s", s2, s1);
                }
                flint_free(s1);
                flint_free(s2);
                slp_clear(q3);
            }
        }

        _simplify_dce(q2, q);
        slp_get_str(&s1, q);
        slp_get_str(&s2, q2);
        if ((ctx->which_ring == GR_CTX_LIMB || _slp_ctx_float(ctx) || gr_ctx_is_ordered_ring(ctx) == T_TRUE)
                ? strcmp(s1, s2) != 0
                : (q->nr_ins != q2->nr_ins || q->nr_vals != q2->nr_vals))
        {
            _simplify_print();
            TEST_FUNCTION_FAIL("not idempotent:\n%s", s2);
        }
        flint_free(s1);
        flint_free(s2);

        _simplify_p = _simplify_q = NULL;
        slp_randtest_spec_clear(spec);
        slp_clear(p);
        slp_clear(q);
        slp_clear(q2);
        gr_ctx_clear(ctx);
    }

    /* folding, identities and merging over Z64 */
    {
        gr_ctx_t ctx;
        slp_t p, q;
        slp_val x, y, c, t[8];
        slp_cond h;
        slong where;
        uint64_t ret[2];
        int64_t xx, yy;
        void * args[2] = { &xx, &yy };

        gr_ctx_init_limb(ctx);
        slp_init(p, ctx);
        slp_init(q, ctx);
        slp_fit_length(p, 64, 64, 32);

        x = slp_scalar(p, SLP_Z64);
        y = slp_scalar(p, SLP_Z64);

        /* (2 + 3) * 4 = 20, folded */
        t[0] = slp_mul(p, slp_add(p, slp_const_z64(p, 2), slp_const_z64(p, 3)),
                          slp_const_z64(p, 4));
        /* INT64_MAX + 1 overflows: not folded */
        t[1] = slp_add(p, slp_const_z64(p, INT64_MAX), slp_const_z64(p, 1));
        /* x + y and y + x merged; x + 0 = x; x - x = 0 */
        t[2] = slp_add(p, x, y);
        t[3] = slp_add(p, y, x);
        t[4] = slp_add(p, slp_sub(p, x, x), slp_add(p, x, slp_const_z64(p, 0)));

        /* x * y inside an if arm is not reused after it, nor in the other
           arm; x + y from before is reused inside */
        c = slp_lt(p, x, y);
        h = slp_if(p, c, 1);
        t[5] = slp_add(p, slp_mul(p, x, y), slp_add(p, x, y));
        slp_else(p, h, t + 5);
        t[6] = slp_mul(p, x, y);
        slp_fi(p, h, t + 6, t + 7);
        t[6] = slp_add(p, t[7], slp_mul(p, x, y));

        slp_return2(p, slp_add(p, slp_add(p, t[0], t[2]), slp_add(p, t[3], t[4])), t[6]);

        _simplify_p = p;
        _simplify_q = q;

        if (slp_verify(&where, p) != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("directed: invalid program\n");

        _simplify_dce(q, p);
        if (slp_verify(&where, q) != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("directed: invalid result\n");

        slp_simplify(q, p);

        /* adds left: INT64_MAX + 1, x + y, one in the then arm (x + y is
           reused there), one after the if, and three for the return;
           muls: one in each arm and one after the if */
        if (_simplify_count(q, SLP_OP_ADD) != 7 || _simplify_count(q, SLP_OP_SUB) != 0
                || _simplify_count(q, SLP_OP_MUL) != 3)
            TEST_FUNCTION_FAIL("directed: %wd add, %wd sub, %wd mul\n",
                    _simplify_count(q, SLP_OP_ADD), _simplify_count(q, SLP_OP_SUB),
                    _simplify_count(q, SLP_OP_MUL));

        /* (the overflowing add is dead, so it may run) */
        slp_dce(q, q);
        for (xx = -3; xx <= 3; xx++)
            for (yy = -3; yy <= 3; yy++)
            {
                int64_t s = xx + yy, m = xx * yy;
                int64_t r0 = 20 + s + s + xx, r1 = ((xx < yy) ? m + s : m) + m;

                if (slp_run(ret, q, args, SLP_RUN_DEBUG) != GR_SUCCESS
                        || (int64_t) ret[0] != r0 || (int64_t) ret[1] != r1)
                    TEST_FUNCTION_FAIL("directed: x = %wd, y = %wd: got %wd, %wd\n",
                            (slong) xx, (slong) yy, (slong) ret[0], (slong) ret[1]);
            }

        _simplify_p = _simplify_q = NULL;
        slp_clear(p);
        slp_clear(q);
        gr_ctx_clear(ctx);
    }

    /* products and quotients by powers of two */
    for (iter = 0; iter < 100 * flint_test_multiplier(); iter++)
    {
        gr_ctx_t limb, zz;
        slp_t p, q;
        slp_val x, y, r[8];
        slp_arr out;
        fmpz_t c, e;
        fmpz v[4];
        uint64_t ret[2];
        /* |x| < 2^(60 - k), so that the sum returned, 3 x 2^k plus a
           quotient, does not overflow */
        int k = 1 + n_randint(state, 60), j;
        ulong m = UWORD(1) << (k + n_randint(state, 4)), xl = n_randtest(state);
        int64_t xz = (int64_t) n_randint(state, UWORD(1) << (61 - k)) - (WORD(1) << (60 - k));

        gr_ctx_init_limb(limb);
        gr_ctx_init_fmpz(zz);

        /* Z64: x * 2^k and 2^k * x merged into one shift; x / 2^k and
           x * -2^k kept.  Limbs: x * m and x / m shifted, x rem m masked */
        slp_init(p, limb);
        slp_init(q, limb);
        slp_fit_length(p, 32, 32, 0);
        x = slp_scalar(p, SLP_Z64);
        y = slp_scalar(p, SLP_MAIN);
        r[0] = slp_mul(p, x, slp_const_z64(p, WORD(1) << k));
        r[1] = slp_mul(p, slp_const_z64(p, WORD(1) << k), x);
        r[2] = slp_div(p, x, slp_const_z64(p, WORD(1) << k));
        r[3] = slp_mul(p, x, slp_const_z64(p, -(WORD(1) << k)));
        r[4] = slp_mul(p, y, slp_const_main(p, &m));
        r[5] = slp_div(p, y, slp_const_main(p, &m));
        r[6] = slp_rem(p, y, slp_const_main(p, &m));
        r[7] = slp_xor(p, slp_xor(p, r[4], r[5]), r[6]);
        slp_return2(p, slp_add(p, slp_add(p, r[0], r[1]), slp_sub(p, r[2], r[3])), r[7]);

        _simplify_p = p;
        _simplify_q = q;
        slp_simplify(q, p);
        slp_dce(q, q);

        if (_simplify_count(q, SLP_OP_MUL_2EXP) != 2 || _simplify_count(q, SLP_OP_DIV_2EXP) != 1
                || _simplify_count(q, SLP_OP_AND) != 1 || _simplify_count(q, SLP_OP_MUL) != 1
                || _simplify_count(q, SLP_OP_DIV) != 1 || _simplify_count(q, SLP_OP_REM) != 0)
            TEST_FUNCTION_FAIL("powers of two: wrong ops (k = %d)\n", k);

        {
            void * args[2] = { &xz, &xl };
            int64_t a = xz * (WORD(1) << k);

            if (slp_run(ret, q, args, SLP_RUN_DEBUG) != GR_SUCCESS
                    || (int64_t) ret[0] != a + a + (xz / (WORD(1) << k) + a)
                    || ret[1] != ((xl * m) ^ (xl / m) ^ (xl % m)))
                TEST_FUNCTION_FAIL("powers of two: wrong value (k = %d)\n", k);
        }

        slp_clear(p);
        slp_clear(q);

        /* Z: x * 2^k shifted; x / 2^k and x * -2^k kept */
        slp_init(p, zz);
        slp_init(q, zz);
        slp_fit_length(p, 16, 16, 0);
        fmpz_init(c);
        fmpz_init(e);
        for (j = 0; j < 4; j++)
            fmpz_init(v + j);

        out = slp_output(p, SLP_MAIN);
        y = slp_scalar(p, SLP_MAIN);
        slp_arr_len(p, out, slp_const_z64(p, 3));
        fmpz_one_2exp(c, k + 40);
        r[0] = slp_mul(p, y, slp_const_main(p, c));
        r[1] = slp_div(p, y, slp_const_main(p, c));
        fmpz_neg(c, c);
        r[2] = slp_mul(p, y, slp_const_main(p, c));
        for (j = 0; j < 3; j++)
            slp_store(p, out, slp_const_z64(p, j), 0, r[j]);

        _simplify_p = p;
        _simplify_q = q;
        slp_simplify(q, p);
        if (_simplify_count(q, SLP_OP_MUL_2EXP) != 1 || _simplify_count(q, SLP_OP_DIV) != 1
                || _simplify_count(q, SLP_OP_MUL) != 1)
            TEST_FUNCTION_FAIL("powers of two over Z: wrong ops (k = %d)\n", k);

        {
            void * args[2] = { v, v + 3 };

            fmpz_randtest(v + 3, state, 200);
            if (slp_run(NULL, q, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                TEST_FUNCTION_FAIL("powers of two over Z: status\n");
            fmpz_mul_2exp(e, v + 3, k + 40);
            if (!fmpz_equal(v + 0, e))
                TEST_FUNCTION_FAIL("powers of two over Z: wrong product\n");
            fmpz_fdiv_q_2exp(e, v + 3, k + 40);
            if (!fmpz_equal(v + 1, e))
                TEST_FUNCTION_FAIL("powers of two over Z: wrong quotient\n");
        }

        _simplify_p = _simplify_q = NULL;
        fmpz_clear(c);
        fmpz_clear(e);
        for (j = 0; j < 4; j++)
            fmpz_clear(v + j);
        slp_clear(p);
        slp_clear(q);
        gr_ctx_clear(limb);
        gr_ctx_clear(zz);
    }

    /* folding MAIN values: over Z, and limbs with preconditions */
    {
        gr_ctx_t zz, limb;
        slp_t p, q;
        slp_val r0, r1;
        slp_arr out;
        fmpz_t a, b;
        fmpz v[2];
        ulong d, dinv;
        int good;

        gr_ctx_init_fmpz(zz);
        gr_ctx_init_limb(limb);
        fmpz_init(a);
        fmpz_init(b);
        fmpz_init(v + 0);
        fmpz_init(v + 1);

        /* (3^70) divrem 7, folded to constants */
        slp_init(p, zz);
        slp_init(q, zz);
        slp_fit_length(p, 8, 8, 0);
        fmpz_ui_pow_ui(a, 3, 70);
        fmpz_set_ui(b, 7);
        out = slp_output(p, SLP_MAIN);
        slp_arr_len(p, out, slp_const_z64(p, 2));
        slp_divrem(p, &r0, &r1, slp_const_main(p, a), slp_const_main(p, b));
        slp_store(p, out, slp_const_z64(p, 0), 0, r0);
        slp_store(p, out, slp_const_z64(p, 1), 0, r1);

        _simplify_p = p;
        _simplify_q = q;
        slp_simplify(q, p);
        if (_simplify_count(q, SLP_OP_DIVREM) != 0)
            TEST_FUNCTION_FAIL("fmpz divrem not folded\n");
        {
            void * args[1] = { v };

            if (slp_run(NULL, q, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                TEST_FUNCTION_FAIL("fmpz divrem: status\n");
            fmpz_fdiv_qr(a, b, a, b);
            if (!fmpz_equal(v + 0, a) || !fmpz_equal(v + 1, b))
                TEST_FUNCTION_FAIL("fmpz divrem: wrong value\n");
        }
        slp_clear(p);
        slp_clear(q);

        /* udivrem_2by1 is folded only with a normalised divisor and its
           inverse */
        for (good = 0; good < 2; good++)
        {
            uint64_t ret[2];

            d = good ? (UWORD(1) << (FLINT_BITS - 1)) + 12345 : 12345;
            dinv = n_preinvert_limb(d);

            slp_init(p, limb);
            slp_init(q, limb);
            slp_fit_length(p, 8, 16, 0);
            slp_udivrem_2by1(p, &r0, &r1, slp_const_main(p, &(ulong) { 5 }),
                    slp_const_main(p, &(ulong) { 99 }), slp_const_main(p, &d),
                    slp_const_main(p, &dinv));
            slp_return2(p, r0, r1);

            _simplify_p = p;
            _simplify_q = q;
            slp_simplify(q, p);

            if (_simplify_count(q, SLP_OP_UDIVREM_2BY1) != !good)
                TEST_FUNCTION_FAIL("udivrem_2by1: folded with good = %d\n", good);

            if (good)
            {
                ulong qq, rr;

                udiv_qrnnd_preinv(qq, rr, 5, 99, d, dinv);
                if (slp_run(ret, q, NULL, SLP_RUN_DEBUG) != GR_SUCCESS
                        || ret[0] != qq || ret[1] != rr)
                    TEST_FUNCTION_FAIL("udivrem_2by1: wrong value\n");
            }

            slp_clear(p);
            slp_clear(q);
        }

        _simplify_p = _simplify_q = NULL;
        fmpz_clear(a);
        fmpz_clear(b);
        fmpz_clear(v + 0);
        fmpz_clear(v + 1);
        gr_ctx_clear(zz);
        gr_ctx_clear(limb);
    }

    /* adds and subtracts with borrow of limbs: x + 0 + 0 (either way round)
       and x - 0 - 0 are x, carrying nothing, which then folds the next
       x + 0 + carry; x + 0 + c, x + y + 0 and 0 - x - 0 are kept */
    {
        gr_ctx_t limb;
        slong kind;

        gr_ctx_init_limb(limb);
        for (kind = 0; kind < 6; kind++)
        {
            slp_t p, q;
            slp_val x, y, c, zw, zc, s0, c0, s1, c1;
            slong nr;
            int folds = (kind <= 2);
            ulong xv, yv;
            uint64_t ret[2][2];

            slp_init(p, limb);
            slp_init(q, limb);
            slp_fit_length(p, 8, 16, 0);
            x = slp_scalar(p, SLP_MAIN);
            y = slp_scalar(p, SLP_MAIN);
            zw = slp_const_main(p, (ulong []) { 0 });
            zc = slp_const_carry(p, 0);
            c = slp_lt(p, x, y);
            if (kind == 0)
                slp_adc(p, &s0, &c0, x, zw, zc);
            else if (kind == 1)
                slp_adc(p, &s0, &c0, zw, x, zc);
            else if (kind == 2)
                slp_sbb(p, &s0, &c0, x, zw, zc);
            else if (kind == 3)
                slp_adc(p, &s0, &c0, x, zw, c);
            else if (kind == 4)
                slp_adc(p, &s0, &c0, x, y, zc);
            else
                slp_sbb(p, &s0, &c0, zw, x, zc);
            /* (then y + 0 + that carry) */
            slp_adc(p, &s1, &c1, y, zw, c0);
            slp_return2(p, s0, s1);

            _simplify_p = p;
            _simplify_q = q;
            _simplify_dce(q, p);
            nr = _simplify_count(q, SLP_OP_ADC) + _simplify_count(q, SLP_OP_SBB);
            if (nr != (folds ? 0 : 2))
                TEST_FUNCTION_FAIL("adc/sbb with zeros (kind %wd): %wd left\n", kind, nr);

            for (nr = 0; nr < 8; nr++)
            {
                void * args[2] = { &xv, &yv };

                xv = n_randtest(state);
                yv = n_randtest(state);
                if (slp_run(ret[0], p, args, SLP_RUN_DEBUG) != GR_SUCCESS
                        || slp_run(ret[1], q, args, SLP_RUN_DEBUG) != GR_SUCCESS
                        || ret[0][0] != ret[1][0] || ret[0][1] != ret[1][1])
                    TEST_FUNCTION_FAIL("adc/sbb with zeros (kind %wd): differs\n", kind);
            }

            _simplify_p = _simplify_q = NULL;
            slp_clear(p);
            slp_clear(q);
        }
        gr_ctx_clear(limb);
    }

    /* what an assume says holds in its block, and not after: limbs x, y
     * and a Z64 k, with c = x < y, d = k == 3, e = c | d and g = c & d,
     *
     *     if c { assume c; u = sel(c, x, y) } else { assume !c; u = sel(c, x, y) }
     *     if e { assume e; v = sel(c, x, y) } else { assume !e; v = sel(c, x, y) + sel(d, x, y) }
     *     if g { assume g; v2 = sel(c, x, y) + sel(d, x, y) } else { assume !g; v2 = sel(c, x, y) }
     *     if d { assume d; w = k + k } else { assume !d; w = k * k }
     *     (h, z) = adc(x, 0, c); assume !z; t = sel(z, x, y)
     *     return u + v + v2 + sel(c, x, y) + t, w + k
     *
     * the selects of c or d where an assume fixes them, and of z, become
     * their operands, and k + k is 6, but the selects of c where e is 1 or
     * g is 0, and after the ifs, are kept; q agrees with p for inputs where
     * the assumes hold (x < 2^64 - 1, so the add of c to x does not
     * overflow) */
    {
        gr_ctx_t limb;
        slp_t p, q;
        slp_val x, y, k, c, d, e, g, u, v, v2, w, h, z, t, r, ry, a[1];
        slp_cond hc;

        gr_ctx_init_limb(limb);
        slp_init(p, limb);
        slp_init(q, limb);
        slp_fit_length(p, 64, 64, 64);
        x = slp_scalar(p, SLP_MAIN);
        y = slp_scalar(p, SLP_MAIN);
        k = slp_scalar(p, SLP_Z64);
        c = slp_lt(p, x, y);
        d = slp_eq(p, k, slp_const_z64(p, 3));
        e = slp_or(p, c, d);
        g = slp_and(p, c, d);

        hc = slp_if(p, c, 1);
        slp_assume(p, c);
        a[0] = slp_sel(p, c, x, y);
        slp_else(p, hc, a);
        slp_assume(p, slp_not(p, c));
        a[0] = slp_sel(p, c, x, y);
        slp_fi(p, hc, a, &u);

        hc = slp_if(p, e, 1);
        slp_assume(p, e);
        a[0] = slp_sel(p, c, x, y);
        slp_else(p, hc, a);
        slp_assume(p, slp_not(p, e));
        a[0] = slp_add(p, slp_sel(p, c, x, y), slp_sel(p, d, x, y));
        slp_fi(p, hc, a, &v);

        hc = slp_if(p, g, 1);
        slp_assume(p, g);
        a[0] = slp_add(p, slp_sel(p, c, x, y), slp_sel(p, d, x, y));
        slp_else(p, hc, a);
        slp_assume(p, slp_not(p, g));
        a[0] = slp_sel(p, c, x, y);
        slp_fi(p, hc, a, &v2);

        hc = slp_if(p, d, 1);
        slp_assume(p, d);
        a[0] = slp_add(p, k, k);
        slp_else(p, hc, a);
        slp_assume(p, slp_not(p, d));
        a[0] = slp_mul(p, k, k);
        slp_fi(p, hc, a, &w);

        slp_adc(p, &h, &z, x, slp_const_main(p, (ulong []) { 0 }), c);
        slp_assume(p, slp_not(p, z));
        t = slp_sel(p, z, x, y);

        r = slp_add(p, slp_add(p, slp_add(p, u, v), v2), slp_add(p, slp_sel(p, c, x, y), t));
        ry = slp_add(p, w, k);
        slp_return2(p, r, ry);

        _simplify_p = p;
        _simplify_q = q;
        _simplify_dce(q, p);

        /* sel(c, x, y) where e is 1, where g is 0 and after the ifs; adds:
           x + y where g is 1, y + y where e is 0, the 5 of the returns,
           and none of k + k */
        if (_simplify_count(q, SLP_OP_SEL) != 3 || _simplify_count(q, SLP_OP_ASSUME) != 9
                || _simplify_count(q, SLP_OP_ADD) != 7)
            TEST_FUNCTION_FAIL("assume: %wd selects, %wd assumes, %wd adds\n",
                    _simplify_count(q, SLP_OP_SEL), _simplify_count(q, SLP_OP_ASSUME),
                    _simplify_count(q, SLP_OP_ADD));

        for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
        {
            ulong xv = n_randtest(state), yv = n_randtest(state);
            int64_t kv = (int64_t) n_randint(state, 6);
            uint64_t rp[2], rq[2];
            void * args[3] = { &xv, &yv, &kv };

            if (xv == UWORD_MAX)
                xv--;
            if (slp_run(rp, p, args, SLP_RUN_DEBUG) != GR_SUCCESS
                    || slp_run(rq, q, args, SLP_RUN_DEBUG) != GR_SUCCESS
                    || rp[0] != rq[0] || rp[1] != rq[1])
                TEST_FUNCTION_FAIL("assume: x = %wu, y = %wu, k = %wd\n", xv, yv, (slong) kv);
        }

        _simplify_p = _simplify_q = NULL;
        slp_clear(p);
        slp_clear(q);
        gr_ctx_clear(limb);
    }

    /* a MADD52LO and a MADD52HI, each made twice in a loop with the factors swapped:
       one of each, before the loop */
    {
        gr_ctx_t limb;
        slp_t p, q;
        slp_val x, y, z, n, u, v;
        slp_loop l;

        gr_ctx_init_limb(limb);
        slp_init(p, limb);
        slp_init(q, limb);
        slp_fit_length(p, 20, 30, 10);
        x = slp_scalar(p, SLP_MAIN);
        y = slp_scalar(p, SLP_MAIN);
        z = slp_scalar(p, SLP_MAIN);
        n = slp_scalar(p, SLP_Z64);
        l = slp_loop_begin(p, n, 0, 1, 1, &z);
        u = slp_xor(p, _slp_madd52lo(p, x, y, z), slp_rotl(p, slp_loop_carried(l, 0), slp_loop_index(l)));
        u = slp_add(p, slp_mul(p, u, _slp_madd52hi(p, y, x, z)), _slp_madd52lo(p, y, x, z));
        u = slp_sub(p, u, _slp_madd52hi(p, x, y, z));
        slp_loop_end(p, l, &u, &v);
        slp_return(p, v);

        _simplify_p = p;
        _simplify_q = q;
        _simplify_dce(q, p);
        if (_simplify_count(q, SLP_OP_MADD52LO) != 1 || _simplify_count(q, SLP_OP_MADD52HI) != 1
                || _simplify_depth(q, SLP_OP_MADD52LO, 0) != 0 || _simplify_depth(q, SLP_OP_MADD52HI, 0) != 0)
            TEST_FUNCTION_FAIL("madd52: factors swapped, in a loop\n");
        for (iter = 0; iter < 100 * flint_test_multiplier(); iter++)
        {
            ulong w[3] = { n_randtest(state), n_randtest(state), n_randtest(state) };
            int64_t k = n_randint(state, 4);
            uint64_t rp[2], rq[2];
            void * args[4] = { w, w + 1, w + 2, &k };

            if (slp_run(rp, p, args, SLP_RUN_DEBUG) != GR_SUCCESS || slp_run(rq, q, args, SLP_RUN_DEBUG) != GR_SUCCESS
                    || rp[0] != rq[0])
                TEST_FUNCTION_FAIL("madd52: not equivalent\n");
        }

        _simplify_p = _simplify_q = NULL;
        slp_clear(p);
        slp_clear(q);
        gr_ctx_clear(limb);
    }

    /* moving out of loops: an inner loop of min 0 or 1, alone or in an
       outer loop of min 0 or 1, running

           for i in 0..n (min m):
               ak = a[k]; bk = b[k]; w = z - u; t = x * y
               e, f = (x ^ y, x / y) if i < k else (x, y)
               r[i] = t + ak + e + f
               b[i] = w + bk

       x * y and x ^ y always move out of all loops (they cannot fail),
       x / y never (it may divide by 0 and is in an if), b[k] never (b is
       stored to), and a[k] and z - u (which may overflow) out of the loops
       that run at least once */
    {
        gr_ctx_t limb;
        int outer, m;

        gr_ctx_init_limb(limb);

        for (outer = -1; outer <= 1; outer++)
        for (m = 0; m <= 1; m++)
        {
            slp_t p, q;
            slp_arr a, r, b;
            slp_val n, n2, k, x, y, z, u, i, ak, bk, w, t, c, v[2], res[2];
            slp_loop l, lo;
            slp_cond h;
            slong din = (outer >= 0) ? 2 : 1, dmov;
            ulong av[8], rp[8], rq[8];
            int64_t bp[8], bq[8];

            slp_init(p, limb);
            slp_init(q, limb);
            slp_fit_length(p, 64, 64, 32);

            a = slp_input(p, SLP_MAIN);
            r = slp_output(p, SLP_MAIN);
            b = slp_inplace(p, SLP_Z64);
            n = slp_scalar(p, SLP_Z64);
            n2 = slp_scalar(p, SLP_Z64);
            k = slp_scalar(p, SLP_Z64);
            x = slp_scalar(p, SLP_MAIN);
            y = slp_scalar(p, SLP_MAIN);
            z = slp_scalar(p, SLP_Z64);
            u = slp_scalar(p, SLP_Z64);
            slp_arr_len(p, a, slp_const_z64(p, 8));
            slp_arr_len(p, r, slp_const_z64(p, 8));
            slp_arr_len(p, b, slp_const_z64(p, 8));

            if (outer >= 0)
                lo = slp_loop_begin(p, n2, outer, 1, 0, NULL);
            l = slp_loop_begin(p, n, m, 1, 0, NULL);
            i = slp_loop_index(l);
            ak = slp_load(p, a, k, 0);
            bk = slp_load(p, b, k, 0);
            w = slp_sub(p, z, u);
            t = slp_mul(p, x, y);
            c = slp_lt(p, i, k);
            h = slp_if(p, c, 2);
            v[0] = slp_xor(p, x, y);
            v[1] = slp_div(p, x, y);
            slp_else(p, h, v);
            v[0] = x;
            v[1] = y;
            slp_fi(p, h, v, res);
            slp_store(p, r, i, 0, slp_add(p, slp_add(p, t, ak), slp_add(p, res[0], res[1])));
            slp_store(p, b, i, 0, slp_add(p, w, bk));
            slp_loop_end(p, l, NULL, NULL);
            if (outer >= 0)
                slp_loop_end(p, lo, NULL, NULL);

            _simplify_p = p;
            _simplify_q = q;
            slp_simplify(q, p);

            /* a[k] and z - u: out of the inner loop if it runs, and then
               the outer one if it runs too */
            dmov = !m ? din : (outer == 0) ? 1 : 0;
            if (_simplify_depth(q, SLP_OP_MUL, 0) != 0
                    || _simplify_depth(q, SLP_OP_XOR, 0) != 0
                    || _simplify_depth(q, SLP_OP_DIV, 0) != din + 1
                    || _simplify_depth(q, SLP_OP_SUB, 0) != dmov
                    || _simplify_depth(q, SLP_OP_LOAD, 0) != dmov
                    || _simplify_depth(q, SLP_OP_LOAD, 1) != din)
                TEST_FUNCTION_FAIL("licm (outer %d, min %d): depths %wd %wd %wd %wd %wd %wd\n",
                        outer, m, _simplify_depth(q, SLP_OP_MUL, 0),
                        _simplify_depth(q, SLP_OP_XOR, 0), _simplify_depth(q, SLP_OP_DIV, 0),
                        _simplify_depth(q, SLP_OP_SUB, 0), _simplify_depth(q, SLP_OP_LOAD, 0),
                        _simplify_depth(q, SLP_OP_LOAD, 1));

            for (iter = 0; iter < 100 * flint_test_multiplier(); iter++)
            {
                int64_t nv = n_randint(state, 9), n2v = outer + n_randint(state, 3);
                int64_t kv = n_randint(state, 8);
                int64_t zv = n_randint(state, 1000) - 500, uv = n_randint(state, 1000) - 500;
                ulong xv = n_randtest(state), yv = n_randtest_not_zero(state);
                void * ap[10] = { av, rp, bp, &nv, &n2v, &kv, &xv, &yv, &zv, &uv };
                void * aq[10] = { av, rq, bq, &nv, &n2v, &kv, &xv, &yv, &zv, &uv };
                int j;

                if (nv < m)
                    nv = m;
                for (j = 0; j < 8; j++)
                {
                    av[j] = n_randtest(state);
                    rp[j] = rq[j] = 0;
                    bp[j] = bq[j] = (int64_t) n_randint(state, 1000) - 500;
                }

                if (slp_run(NULL, p, ap, SLP_RUN_DEBUG) != GR_SUCCESS
                        || slp_run(NULL, q, aq, SLP_RUN_DEBUG) != GR_SUCCESS
                        || memcmp(rp, rq, sizeof(rp)) != 0 || memcmp(bp, bq, sizeof(bp)) != 0)
                    TEST_FUNCTION_FAIL("licm (outer %d, min %d): not equivalent\n", outer, m);
            }

            _simplify_p = _simplify_q = NULL;
            slp_clear(p);
            slp_clear(q);
        }

        gr_ctx_clear(limb);
    }

    /* a LOAD_IF moves out of a loop as a LOAD does: from a, if the loop runs at
       least once (min m), but not from b, which a STORE_IF writes

           for i in 0..n (min m):
               b[k] = b[k] + a[k] if c, each load 0 if not c */
    {
        gr_ctx_t limb;
        int m;

        gr_ctx_init_limb(limb);

        for (m = 0; m <= 1; m++)
        {
            slp_t p, q;
            slp_arr a, b;
            slp_val n, k, c, x, y;
            slp_loop l;

            slp_init(p, limb);
            slp_init(q, limb);
            a = slp_input(p, SLP_MAIN);
            b = slp_inplace(p, SLP_MAIN);
            n = slp_scalar(p, SLP_Z64);
            k = slp_scalar(p, SLP_Z64);
            c = slp_scalar(p, SLP_CARRY);
            slp_arr_len(p, a, slp_const_z64(p, 8));
            slp_arr_len(p, b, slp_const_z64(p, 8));
            slp_fit_length(p, 10, 10, 10);
            l = slp_loop_begin(p, n, m, 1, 0, NULL);
            x = slp_load_if(p, b, k, 0, c, 1);
            y = slp_load_if(p, a, k, 0, c, 1);
            slp_store_if(p, b, k, 0, c, slp_add(p, x, y));
            slp_loop_end(p, l, NULL, NULL);

            _simplify_p = p;
            _simplify_q = q;
            slp_simplify(q, p);

            /* (that from a comes first if it is moved) */
            if (_simplify_depth(q, SLP_OP_LOAD_IF, 0) != !m || _simplify_depth(q, SLP_OP_LOAD_IF, 1) != 1
                    || _simplify_depth(q, SLP_OP_STORE_IF, 0) != 1)
                TEST_FUNCTION_FAIL("licm of load_if (min %d)\n", m);

            for (iter = 0; iter < 100 * flint_test_multiplier(); iter++)
            {
                ulong av[8], bp[8], bq[8];
                int64_t nv = m + n_randint(state, 5), kv;
                int cv = n_randint(state, 2), j;
                void * ap[5] = { av, bp, &nv, &kv, &cv };
                void * aq[5] = { av, bq, &nv, &kv, &cv };

                /* (outside of the arrays, if nothing is accessed) */
                kv = cv ? (int64_t) n_randint(state, 8) : (int64_t) n_randint(state, 1000) - 500;
                for (j = 0; j < 8; j++)
                {
                    av[j] = n_randtest(state);
                    bp[j] = bq[j] = n_randtest(state);
                }
                if (slp_run(NULL, p, ap, SLP_RUN_DEBUG) != GR_SUCCESS
                        || slp_run(NULL, q, aq, SLP_RUN_DEBUG) != GR_SUCCESS
                        || memcmp(bp, bq, sizeof(bp)) != 0)
                    TEST_FUNCTION_FAIL("licm of load_if (min %d): not equivalent\n", m);
            }

            _simplify_p = _simplify_q = NULL;
            slp_clear(p);
            slp_clear(q);
        }

        gr_ctx_clear(limb);
    }

    /* FROM_WORD and TO_WORD: of a constant they are folded only if they are defined
       of it, and they move out of a loop only if it runs at least once */
    {
        /* (what each is of: no word, and then one) */
        static const uint64_t at[2][2] = { { UINT64_C(1) << 52, 3 },
            { UINT64_C(0x3fe0000000000000), UINT64_C(0x4008000000000000) } };
        gr_ctx_t ctx;
        int to, m;

        GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
        for (to = 0; to < 2; to++)
            for (m = 0; m < 2; m++)
            {
                slp_op_t op = to ? SLP_OP_TO_WORD : SLP_OP_FROM_WORD;
                slp_t p, q;
                slp_arr a;
                slp_val n, x;
                slp_loop l;
                slong k, left = 0;

                slp_init(p, ctx);
                slp_init(q, ctx);
                slp_fit_length(p, 4, 4, 0);
                x = slp_const_main(p, at[to] + m);
                slp_return(p, to ? _slp_to_word(p, x) : _slp_from_word(p, x));
                slp_simplify(q, p);
                slp_dce(q, q);
                for (k = 0; k < q->nr_ins; k++)
                    left += (q->ins[k].op == op);
                if (left != !m)
                    TEST_FUNCTION_FAIL("%s of a constant (%d): %wd left\n", slp_op_info[op].name, m, left);
                slp_clear(p);
                slp_clear(q);

                slp_init(p, ctx);
                slp_init(q, ctx);
                a = slp_inplace(p, SLP_MAIN);
                n = slp_scalar(p, SLP_Z64);
                x = slp_scalar(p, SLP_MAIN);
                slp_arr_len(p, a, slp_const_z64(p, 8));
                slp_fit_length(p, 8, 8, 8);
                l = slp_loop_begin(p, n, m, 1, 0, NULL);
                slp_store(p, a, slp_loop_index(l), 0, to ? _slp_to_word(p, x) : _slp_from_word(p, x));
                slp_loop_end(p, l, NULL, NULL);
                slp_simplify(q, p);
                if (_simplify_depth(q, op, 0) != !m)
                    TEST_FUNCTION_FAIL("licm of %s (min %d)\n", slp_op_info[op].name, m);
                slp_clear(p);
                slp_clear(q);
            }
        gr_ctx_clear(ctx);
    }

    /* an exact instruction is merged with an exact one, not with one that
       may be relaxed */
    {
        gr_ctx_t ctx;
        slp_t p, q;
        slp_val x, y, a, b, c;
        slong k, nr_add, nr_exact;

        GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
        slp_init(p, ctx);
        slp_init(q, ctx);
        slp_fit_length(p, 8, 16, 0);
        x = slp_scalar(p, SLP_MAIN);
        y = slp_scalar(p, SLP_MAIN);
        a = slp_add(p, x, y);
        slp_exact_begin(p);
        b = slp_add(p, x, y);
        c = slp_add(p, y, x);
        slp_exact_end(p);
        slp_return2(p, slp_sub(p, a, b), slp_sub(p, c, x));

        _simplify_dce(q, p);
        nr_add = nr_exact = 0;
        for (k = 0; k < q->nr_ins; k++)
        {
            nr_add += (q->ins[k].op == SLP_OP_ADD);
            nr_exact += (q->ins[k].flags == SLP_INS_EXACT);
        }
        if (nr_add != 2 || nr_exact != 1)
        {
            slp_print(p);
            slp_print(q);
            TEST_FUNCTION_FAIL("exact cse: %wd adds, %wd exact\n", nr_add, nr_exact);
        }

        slp_clear(q);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    /* doubles: x op c, c op x and x op x keep their value for every x and
       c among the special doubles, -0 and NaN included, whatever
       identities simplify applies (and x / c is x * (1 / c) only where
       1 / c is exact: for c = 2^1023, 2^-1023, but not -2^-1024); and with
       relaxations of signed zeros and of infinities and NaNs, keep it up
       to the sign of zero, or where x, c and the result are finite; the
       same for floats */
    {
        static const uint32_t e32[19] = {
            0, 0x80000000, 0x3f800000, 0xbf800000, 0x40000000, 0x3f800001,
            0x7f800000, 0xff800000, 0x7fc00000, 0xffc00001, 0x00000001,
            0x007fffff, 0x00800000, 0x7f7fffff, 0x80800000, 0x40400000,
            0x7f000000, 0x00400000, 0x80200000 };
        static const int64_t counts32[5] = { 0, 1, 150, 300, 5000 };
        static const uint64_t e[19] = {
            UINT64_C(0), UINT64_C(0x8000000000000000), UINT64_C(0x3ff0000000000000),
            UINT64_C(0xbff0000000000000), UINT64_C(0x4000000000000000),
            UINT64_C(0x3ff0000000000001), UINT64_C(0x7ff0000000000000),
            UINT64_C(0xfff0000000000000), UINT64_C(0x7ff8000000000000),
            UINT64_C(0xfff8000000000001), UINT64_C(0x0000000000000001),
            UINT64_C(0x000fffffffffffff), UINT64_C(0x0010000000000000),
            UINT64_C(0x7fefffffffffffff), UINT64_C(0x8010000000000000),
            UINT64_C(0x4008000000000000), UINT64_C(0x7fe0000000000000),
            UINT64_C(0x0008000000000000), UINT64_C(0x8004000000000000) };
        static const slp_op_t ops[10] = {
            SLP_OP_ADD, SLP_OP_SUB, SLP_OP_MUL, SLP_OP_DIV, SLP_OP_MIN,
            SLP_OP_MAX, SLP_OP_EQ, SLP_OP_NE, SLP_OP_LT, SLP_OP_LE };
        static const int64_t counts[5] = { 0, 1, 1075, 2200, 5000 };
        static const uint32_t fps[4] = { 0, SLP_FP_NO_SIGNED_ZEROS, SLP_FP_FINITE,
                                         SLP_FP_FINITE | SLP_FP_NO_SIGNED_ZEROS };
        gr_ctx_t ctx;
        slp_t p, q;
        slp_val x, c, r;
        int i, j, k, order, f, bits;

        for (bits = 64; bits >= 32; bits -= 32)
        {
            if (bits == 64)
                GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
            else
                gr_ctx_init_ffloat(ctx);

            /* order 0: x op c, 1: c op x, 2: x op x; then x * 2^k, x / 2^k */
            for (f = 0; f < 4; f++)
            for (i = 0; i < 10 + 2; i++)
            for (order = 0; order < 3; order++)
            for (j = 0; j < ((i < 10) ? 19 : 5); j++)
            {
                if (i >= 10 && order != 0)
                    continue;

                slp_init(p, ctx);
                slp_init(q, ctx);
                slp_fit_length(p, 4, 8, 0);
                x = slp_scalar(p, SLP_MAIN);

                if (i < 10)
                {
                    c = (bits == 64) ? slp_const_main(p, e + j) : slp_const_main(p, e32 + j);
                    if (order == 0) r = _simplify_op2(p, ops[i], x, c);
                    else if (order == 1) r = _simplify_op2(p, ops[i], c, x);
                    else r = _simplify_op2(p, ops[i], x, x);
                }
                else
                {
                    c = slp_const_z64(p, (bits == 64) ? counts[j] : counts32[j]);
                    r = (i == 10) ? slp_mul_2exp(p, x, c) : slp_div_2exp(p, x, c);
                }
                slp_return(p, r);

                _simplify_p = p;
                _simplify_q = q;
                _simplify_fp(q, p, fps[f]);

                for (k = 0; k < 19; k++)
                {
                    uint64_t rp[2], rq[2], xv = (bits == 64) ? e[k] : e32[k];
                    uint32_t xv32 = (uint32_t) xv;
                    void * args[1];
                    int cmp = (i >= 6 && i < 10);

                    args[0] = (bits == 64) ? (void *) &xv : (void *) &xv32;
                    if (slp_run(rp, p, args, SLP_RUN_DEBUG) != GR_SUCCESS
                            || slp_run(rq, q, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                        TEST_FUNCTION_FAIL("doubles: status\n");

                    if ((fps[f] & SLP_FP_FINITE) && (!_simplify_finite(xv, bits)
                            || (i < 10 && order != 2
                                && !_simplify_finite((bits == 64) ? e[j] : e32[j], bits))
                            || (!cmp && !_simplify_finite(rp[0], bits))))
                        continue;
                    /* (both zeros, of either sign) */
                    if ((fps[f] & SLP_FP_NO_SIGNED_ZEROS) && !cmp
                            && (rp[0] << (65 - bits)) == 0 && (rq[0] << (65 - bits)) == 0)
                        continue;

                    if (!_slp_float_same_n(rp[0], rq[0], bits))
                    {
                        _simplify_print();
                        TEST_FUNCTION_FAIL("%d-bit floats: %s (order %d, fp %u), x = %016llx: %016llx, simplified %016llx\n",
                            bits,
                            slp_op_info[(i < 10) ? ops[i] : (i == 10) ? SLP_OP_MUL_2EXP : SLP_OP_DIV_2EXP].name,
                            order, (unsigned) fps[f], (unsigned long long) xv, (unsigned long long) rp[0],
                            (unsigned long long) rq[0]);
                    }
                }

                _simplify_p = _simplify_q = NULL;
                slp_clear(p);
                slp_clear(q);
            }

            gr_ctx_clear(ctx);
        }
    }

    /* floats: constants are read and made as floats, in the strict x / 2^k
       = x * 2^-k (not for x / 3), under RECIP (x / 10 = x * fl(1 / 10)) and
       under REASSOC (constants folded in float arithmetic, leaving one
       instruction and the return); gone, if not SLP_OP_COUNT, is the op
       that must be gone */
    {
        static const struct { int op; float c, d, x; uint32_t fp; slp_op_t gone; } c[5] = {
            { 0, 4.0f, 0, 1.5f, 0, SLP_OP_DIV },
            { 0, 10.0f, 0, 3.0f, SLP_FP_RECIP, SLP_OP_DIV },
            { 1, 0.1f, 0.2f, 0.0f, SLP_FP_REASSOC, SLP_OP_COUNT },
            { 2, 3.0f, 5.0f, 1.0f, SLP_FP_REASSOC, SLP_OP_COUNT },
            { 0, 3.0f, 0, 1.0f, 0, SLP_OP_MUL } };
        volatile float vc, vd, vx;
        gr_ctx_t ctx;
        slp_t p, q;
        slp_val x, r;
        uint64_t ret[2];
        uint32_t want;
        float w;
        void * args[1];
        slong k;

        gr_ctx_init_ffloat(ctx);
        for (k = 0; k < 5; k++)
        {
            slp_init(p, ctx);
            slp_init(q, ctx);
            slp_fit_length(p, 4, 8, 0);
            x = slp_scalar(p, SLP_MAIN);
            vc = c[k].c;
            vd = c[k].d;
            vx = c[k].x;
            if (c[k].op == 0)
            {
                r = slp_div(p, x, slp_const_main(p, &c[k].c));
                w = (c[k].fp & SLP_FP_RECIP) ? vx * (1.0f / vc) : vx / vc;
            }
            else if (c[k].op == 1)
            {
                r = slp_add(p, slp_add(p, x, slp_const_main(p, &c[k].c)), slp_const_main(p, &c[k].d));
                w = vx + (vc + vd);
            }
            else
            {
                r = slp_mul(p, slp_mul(p, x, slp_const_main(p, &c[k].c)), slp_const_main(p, &c[k].d));
                w = vx * (vc * vd);
            }
            slp_return(p, r);
            memcpy(&want, &w, sizeof(want));

            _simplify_p = p;
            _simplify_q = q;
            _simplify_fp(q, p, c[k].fp);
            args[0] = (void *) &c[k].x;
            if (slp_run(ret, q, args, SLP_RUN_DEBUG) != GR_SUCCESS || ret[0] != want
                    || (c[k].gone != SLP_OP_COUNT && _simplify_count(q, c[k].gone) != 0)
                    || (c[k].gone == SLP_OP_COUNT && q->nr_ins != 2)
                    || (k == 4 && _simplify_count(q, SLP_OP_DIV) != 1))
            {
                _simplify_print();
                TEST_FUNCTION_FAIL("floats: case %wd: %08llx, expected %08x\n", k,
                                   (unsigned long long) ret[0], (unsigned) want);
            }

            _simplify_p = _simplify_q = NULL;
            slp_clear(p);
            slp_clear(q);
        }
        gr_ctx_clear(ctx);
    }

    /* relaxations: what fires, with which flags, and not on exact
       instructions */
    {
        gr_ctx_t ctx;
        slp_t p, q;
        slp_val x, y, z, v[2];
        slong k;
        double three = 3.0, w;

        GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
        slp_init(q, ctx);

        /* case k: the instructions left of x - x, x / x, x == x, x <= x,
           x != x, x + 0, x - -0, x * 0, with FINITE (even), NO_SIGNED_ZEROS
           (odd), both (k >= 16) or none, and exact (k & 2) */
        for (k = 0; k < 24 * 8; k++)
        {
            static const uint32_t fps[3] = { SLP_FP_FINITE, SLP_FP_NO_SIGNED_ZEROS,
                                             SLP_FP_FINITE | SLP_FP_NO_SIGNED_ZEROS };
            slong which = k % 8, mode = k / 8;
            uint32_t fp = (mode % 4 == 3) ? 0 : fps[(mode >= 16) ? 2 : (mode % 4) & 1];
            int exact = (mode & 2) != 0 && fp != 0, fires;
            slp_val r, zero;
            double nz = -0.0, pz = 0.0;

            slp_init(p, ctx);
            slp_fit_length(p, 4, 8, 0);
            x = slp_scalar(p, SLP_MAIN);
            zero = slp_const_main(p, (which == 6) ? &nz : &pz);
            if (exact)
                slp_exact_begin(p);
            switch (which)
            {
                case 0: r = slp_sub(p, x, x); break;
                case 1: r = slp_div(p, x, x); break;
                case 2: r = slp_eq(p, x, x); break;
                case 3: r = slp_le(p, x, x); break;
                case 4: r = slp_ne(p, x, x); break;
                case 5: r = slp_add(p, x, zero); break;
                case 6: r = slp_sub(p, x, zero); break;
                default: r = slp_mul(p, x, zero); break;
            }
            slp_exact_end(p);
            slp_return(p, r);

            _simplify_p = p;
            _simplify_q = q;
            _simplify_fp(q, p, fp);
            fires = !exact && ((which <= 4) ? (fp & SLP_FP_FINITE) != 0
                             : (which <= 6) ? (fp & SLP_FP_NO_SIGNED_ZEROS) != 0
                             : fp == (SLP_FP_FINITE | SLP_FP_NO_SIGNED_ZEROS));
            if (q->nr_ins != (fires ? 1 : 2))
            {
                _simplify_print();
                TEST_FUNCTION_FAIL("relaxed identity %wd (fp %u, exact %d): %wd instructions\n",
                        which, (unsigned) fp, exact, q->nr_ins);
            }
            _simplify_p = _simplify_q = NULL;
            slp_clear(p);
        }

        /* with RECIP (k = 0, 1), x / 3 as x * (1 / 3), and x / y + z / y as
           x * (1 / y) + z * (1 / y), but z / y alone stays; strict (k = 2)
           or exact (k = 3), all stay */
        for (k = 0; k < 4; k++)
        {
            slp_init(p, ctx);
            slp_fit_length(p, 8, 16, 0);
            x = slp_scalar(p, SLP_MAIN);
            y = slp_scalar(p, SLP_MAIN);
            z = slp_scalar(p, SLP_MAIN);
            if (k == 3)
                slp_exact_begin(p);
            v[0] = slp_div(p, x, slp_const_main(p, &three));
            v[1] = (k == 1) ? slp_div(p, z, y) : slp_add(p, slp_div(p, x, y), slp_div(p, z, y));
            slp_exact_end(p);
            slp_return2(p, v[0], v[1]);

            _simplify_p = p;
            _simplify_q = q;
            _simplify_fp(q, p, (k == 2) ? 0 : SLP_FP_RECIP);
            if (_simplify_count(q, SLP_OP_DIV) != ((k == 0) ? 0 : (k == 1) ? 1 : 3)
                    || _simplify_count(q, SLP_OP_INV) != (k == 0)
                    || _simplify_count(q, SLP_OP_MUL) != ((k == 0) ? 3 : (k == 1) ? 1 : 0))
            {
                _simplify_print();
                TEST_FUNCTION_FAIL("recip %wd\n", k);
            }
            w = 1.0 / 3;
            if (k <= 1 && (q->ins[0].op != SLP_OP_MUL || q->vals[q->ins[0].in[1]].kind != SLP_VAL_CONST
                    || memcmp(GR_ENTRY(q->cst, q->vals[q->ins[0].in[1]].aux, ctx->sizeof_elem),
                              &w, sizeof(double)) != 0))
            {
                _simplify_print();
                TEST_FUNCTION_FAIL("recip %wd: not by 1 / 3\n", k);
            }
            _simplify_p = _simplify_q = NULL;
            slp_clear(p);
        }

        /* r[i] = a[i] / y in a loop: 1 / y before it, in the second round */
        {
            slp_compiler_t c;
            slp_arr a, r;
            slp_loop l;
            slp_val n, i;

            slp_compiler_init(c);
            slp_init(p, ctx);
            slp_fit_length(p, 8, 16, 0);
            a = slp_input(p, SLP_MAIN);
            r = slp_output(p, SLP_MAIN);
            n = slp_scalar(p, SLP_Z64);
            y = slp_scalar(p, SLP_MAIN);
            slp_arr_len(p, a, n);
            slp_arr_len(p, r, n);
            l = slp_loop_begin(p, n, 0, 1, 0, NULL);
            i = slp_loop_index(l);
            slp_store(p, r, i, 0, slp_div(p, slp_load(p, a, i, 0), y));
            slp_loop_end(p, l, NULL, NULL);

            _simplify_p = p;
            _simplify_q = &c->work;
            _slp_compiler_optimize(c, p, SLP_FP_RECIP);
            if (_simplify_count(&c->work, SLP_OP_DIV) != 0
                    || _simplify_depth(&c->work, SLP_OP_INV, 0) != 0
                    || _simplify_depth(&c->work, SLP_OP_MUL, 0) != 1)
            {
                _simplify_print();
                TEST_FUNCTION_FAIL("recip in a loop\n");
            }
            _simplify_p = _simplify_q = NULL;
            slp_clear(p);
            slp_compiler_clear(c);
        }

        /* contraction: x y + z, x y - 3, z - x 3 (k < 3) as an FMA, and
           z - x y as one of -x (k = 3); not with the add or the product
           exact, nor without CONTRACT (k = 4 to 6) */
        for (k = 0; k < 7; k++)
        {
            slp_val m;

            slp_init(p, ctx);
            slp_fit_length(p, 8, 16, 0);
            x = slp_scalar(p, SLP_MAIN);
            y = slp_scalar(p, SLP_MAIN);
            z = slp_scalar(p, SLP_MAIN);
            if (k == 5)
                slp_exact_begin(p);
            m = slp_mul(p, x, (k == 2) ? slp_const_main(p, &three) : y);
            slp_exact_end(p);
            if (k == 4)
                slp_exact_begin(p);
            if (k == 1) v[0] = slp_sub(p, m, slp_const_main(p, &three));
            else if (k == 2 || k == 3) v[0] = slp_sub(p, z, m);
            else v[0] = slp_add(p, m, z);
            slp_exact_end(p);
            slp_return(p, v[0]);

            _simplify_p = p;
            _simplify_q = q;
            _simplify_fp(q, p, (k == 6) ? _SIMPLIFY_FP_ALL & ~SLP_FP_CONTRACT : _SIMPLIFY_FP_ALL);
            if (_simplify_count(q, SLP_OP_FMA) != (k < 4) || _simplify_count(q, SLP_OP_NEG) != (k == 3)
                    || q->nr_ins != ((k < 3) ? 2 : 3))
            {
                _simplify_print();
                TEST_FUNCTION_FAIL("contract %wd\n", k);
            }
            if (k < 4)
            {
                /* (1 + 2^-52)^2 - (1 + 2^-51) is 2^-104 rounded once, 0
                   rounded twice */
                double ab = 1 + 0x1p-52, cc = -(1 + 0x1p-51), rr[2];
                void * args[3] = { &ab, &ab, &cc };

                /* (the flags are those of both, here all) */
                if (q->ins[q->nr_ins - 2].flags != (_SIMPLIFY_FP_ALL << 1))
                    TEST_FUNCTION_FAIL("contract %wd: flags %d\n", k, (int) q->ins[0].flags);
                GR_MUST_SUCCEED(slp_run((uint64_t *) rr, q, args, SLP_RUN_DEBUG));
                if (k == 0 && rr[0] != 0x1p-104)
                {
                    _simplify_print();
                    TEST_FUNCTION_FAIL("contract: not rounded once\n");
                }

                /* (on small integers, all is exact) */
                {
                    double xs[3] = { 2.0, 5.0, 7.0 }, rp[2];
                    void * small[3] = { xs, xs + 1, xs + 2 };

                    GR_MUST_SUCCEED(slp_run((uint64_t *) rp, p, small, SLP_RUN_DEBUG));
                    GR_MUST_SUCCEED(slp_run((uint64_t *) rr, q, small, SLP_RUN_DEBUG));
                    if (rp[0] != rr[0])
                    {
                        _simplify_print();
                        TEST_FUNCTION_FAIL("contract %wd: %g, expected %g\n", k, rr[0], rp[0]);
                    }
                }
            }
            _simplify_p = _simplify_q = NULL;
            slp_clear(p);
        }

        /* the flags of an FMA from flags of the instructions, without
           options: those of both */
        {
            slp_val m;

            slp_init(p, ctx);
            slp_fit_length(p, 8, 16, 0);
            x = slp_scalar(p, SLP_MAIN);
            y = slp_scalar(p, SLP_MAIN);
            z = slp_scalar(p, SLP_MAIN);
            m = slp_mul(p, x, y);
            slp_return(p, slp_add(p, m, z));
            p->ins[0].flags = SLP_INS_CONTRACT | SLP_INS_FINITE | SLP_INS_RECIP;
            p->ins[1].flags = SLP_INS_CONTRACT | SLP_INS_FINITE | SLP_INS_NO_SIGNED_ZEROS;

            _simplify_p = p;
            _simplify_q = q;
            _simplify_fp(q, p, 0);
            if (q->nr_ins != 2 || q->ins[0].op != SLP_OP_FMA
                    || q->ins[0].flags != (SLP_INS_CONTRACT | SLP_INS_FINITE))
            {
                _simplify_print();
                TEST_FUNCTION_FAIL("contract by flags\n");
            }
            _simplify_p = _simplify_q = NULL;
            slp_clear(p);
        }

        /* reassociation: a chain of 8 sums (with SUBs) or products of
           height 7 is made a tree of height 3; with one exact (k = 2, 3),
           the trees on both sides of it are made again (height 4); not
           without REASSOC (k = 4, 5); its constants as one: (x0 +
           1) + ... + (x6 + 1) - 4 as one sum by 3 */
        for (k = 0; k < 8; k++)
        {
            slp_val xs[8], r;
            double one = 1.0, four = 4.0, rp[2], rq[2];
            double vals[8] = { 1, -2, 3, 5, -7, 11, 13, -17 };
            void * args[8];
            slong j, mul = k & 1, h;

            slp_init(p, ctx);
            slp_fit_length(p, 32, 64, 0);
            for (j = 0; j < 8; j++)
            {
                xs[j] = slp_scalar(p, SLP_MAIN);
                args[j] = vals + j;
            }
            if (k >= 6)
            {
                r = slp_add(p, xs[0], slp_const_main(p, &one));
                for (j = 1; j < 7; j++)
                    r = slp_add(p, r, slp_add(p, xs[j], slp_const_main(p, &one)));
                r = slp_sub(p, r, slp_const_main(p, &four));
                if (k == 7)
                    r = slp_mul(p, r, xs[7]);
            }
            else
            {
                r = xs[0];
                for (j = 1; j < 8; j++)
                {
                    if (k / 2 == 1 && j == 4)
                        slp_exact_begin(p);
                    r = mul ? slp_mul(p, r, xs[j]) : (j % 3 == 0) ? slp_sub(p, r, xs[j]) : slp_add(p, r, xs[j]);
                    slp_exact_end(p);
                }
            }
            slp_return(p, r);

            _simplify_p = p;
            _simplify_q = q;
            _simplify_fp(q, p, (k / 2 == 2) ? _SIMPLIFY_FP_ALL & ~SLP_FP_REASSOC : _SIMPLIFY_FP_ALL);
            h = _simplify_height(q, q->ins[q->nr_ins - 1].in[0]);
            if (h != ((k < 2) ? 3 : (k < 4) ? 4 : (k < 6) ? 7 : (k == 6) ? 3 : 4)
                    || (k >= 6 && q->nr_ins != ((k == 6) ? 8 : 9)))
            {
                _simplify_print();
                TEST_FUNCTION_FAIL("reassoc %wd: height %wd, %wd instructions\n", k, h, q->nr_ins);
            }
            GR_MUST_SUCCEED(slp_run((uint64_t *) rp, p, args, SLP_RUN_DEBUG));
            GR_MUST_SUCCEED(slp_run((uint64_t *) rq, q, args, SLP_RUN_DEBUG));
            if (rp[0] != rq[0])
            {
                _simplify_print();
                TEST_FUNCTION_FAIL("reassoc %wd: %g, expected %g\n", k, rq[0], rp[0]);
            }
            _simplify_p = _simplify_q = NULL;
            slp_clear(p);
        }

        /* a sum before a loop, used once in it, is not part of a tree
           there */
        {
            slp_arr a, r;
            slp_loop l;
            slp_val n, i, t;

            slp_init(p, ctx);
            slp_fit_length(p, 16, 32, 0);
            a = slp_input(p, SLP_MAIN);
            r = slp_output(p, SLP_MAIN);
            n = slp_scalar(p, SLP_Z64);
            x = slp_scalar(p, SLP_MAIN);
            y = slp_scalar(p, SLP_MAIN);
            slp_arr_len(p, a, n);
            slp_arr_len(p, r, n);
            t = slp_add(p, x, y);
            l = slp_loop_begin(p, n, 1, 1, 0, NULL);
            i = slp_loop_index(l);
            slp_store(p, r, i, 0, slp_add(p, slp_load(p, a, i, 0), t));
            slp_loop_end(p, l, NULL, NULL);

            _simplify_p = p;
            _simplify_q = q;
            _simplify_fp(q, p, _SIMPLIFY_FP_ALL);
            if (_simplify_depth(q, SLP_OP_ADD, 0) != 0 || _simplify_depth(q, SLP_OP_ADD, 1) != 1
                    || _simplify_count(q, SLP_OP_ADD) != 2)
            {
                _simplify_print();
                TEST_FUNCTION_FAIL("reassoc across a loop\n");
            }
            _simplify_p = _simplify_q = NULL;
            slp_clear(p);
        }

        slp_clear(q);
        gr_ctx_clear(ctx);
    }

    /* random trees of ADD, SUB and MUL (some exact, some used twice) on
       small integers, where every way of computing them is exact: with
       relaxations of order and contraction, the same up to the sign of
       zero */
    for (iter = 0; iter < 200 * flint_test_multiplier(); iter++)
    {
        gr_ctx_t ctx;
        slp_t p, q;
        slp_val v[64];
        double xs[6], cs[3] = { 1.0, -2.0, 3.0 }, rp[2], rq[2];
        void * args[6];
        slong nv = 0, n = 1 + n_randint(state, 40), j, k, nm = 0, where;
        uint32_t fp = SLP_FP_REASSOC | (n_randint(state, 2) ? SLP_FP_CONTRACT : 0)
                    | (n_randint(state, 2) ? SLP_FP_NO_SIGNED_ZEROS : 0);

        GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
        slp_init(p, ctx);
        slp_init(q, ctx);
        slp_fit_length(p, 2 * n + 8, 4 * n + 16, 0);
        for (j = 0; j < 6; j++)
        {
            v[nv++] = slp_scalar(p, SLP_MAIN);
            args[j] = xs + j;
        }
        for (j = 0; j < 3; j++)
            v[nv++] = slp_const_main(p, cs + j);

        /* mostly the newest value, so that there are chains; at most 6
           products, so that nothing is larger than 2^53 */
        for (j = 0; j < n && nv < 64; j++)
        {
            slp_val a = v[nv - 1 - (slong) n_randint(state, FLINT_MIN(nv, n_randint(state, 4) ? 2 : nv))];
            slp_val b = v[n_randint(state, nv)];
            int op = n_randint(state, 3);

            if (n_randint(state, 2))
                FLINT_SWAP(slp_val, a, b);
            if (op == 2 && nm++ >= 6)
                op = 0;
            if (n_randint(state, 10) == 0)
                slp_exact_begin(p);
            v[nv++] = (op == 0) ? slp_add(p, a, b) : (op == 1) ? slp_sub(p, a, b) : slp_mul(p, a, b);
            slp_exact_end(p);
        }
        slp_return2(p, v[nv - 1], v[nv - 1 - n_randint(state, 3)]);

        _simplify_p = p;
        _simplify_q = q;
        _simplify_fp(q, p, fp);
        if (slp_verify(&where, q) != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("random trees: invalid\n");

        for (k = 0; k < 10; k++)
        {
            for (j = 0; j < 6; j++)
                xs[j] = (double) n_randint(state, 9) - 4;
            GR_MUST_SUCCEED(slp_run((uint64_t *) rp, p, args, SLP_RUN_DEBUG));
            GR_MUST_SUCCEED(slp_run((uint64_t *) rq, q, args, SLP_RUN_DEBUG));
            for (j = 0; j < 2; j++)
                if (rp[j] != rq[j])
                {
                    _simplify_print();
                    TEST_FUNCTION_FAIL("random trees (fp %u): result %wd is %g, expected %g\n",
                            (unsigned) fp, j, rq[j], rp[j]);
                }
        }

        _simplify_p = _simplify_q = NULL;
        slp_clear(p);
        slp_clear(q);
        gr_ctx_clear(ctx);
    }

    TEST_FUNCTION_END(state);
}

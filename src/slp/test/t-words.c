/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "test_helpers.h"
#include "mpn_extras.h"
#include "fmpz.h"
#include "gr.h"
#include "slp.h"
#include "../jit.h"

#define WORDS_IN 4          /* integers read */
#define WORDS_OPS 9
#define WORDS_ALL (WORDS_IN + WORDS_OPS)
#define WORDS_MOST 14       /* limbs of one */

/* The nr limbs of x in two's complement. */
static void
_words_get(ulong * r, const fmpz_t x, slong nr)
{
    fmpz_t t;

    fmpz_init(t);
    fmpz_fdiv_r_2exp(t, x, 64 * nr);
    fmpz_get_ui_array(r, nr, t);
    fmpz_clear(t);
}

/* A random integer of at most nr limbs, often 0 or near a power of 2. */
static void
_words_rand(fmpz_t x, flint_rand_t state, slong nr)
{
    fmpz_randtest_unsigned(x, state, n_randint(state, 64 * nr) + 1);
    if (n_randint(state, 3) == 0)
    {
        fmpz_one(x);
        fmpz_mul_2exp(x, x, n_randint(state, 64 * nr) + 1);
        fmpz_sub_ui(x, x, n_randint(state, 3));
        fmpz_abs(x, x);
        fmpz_fdiv_r_2exp(x, x, 64 * nr);
    }
}

static void
_words_range(fmpz_t neg, fmpz_t pos, const slp_words_struct * x)
{
    fmpz_zero(neg);
    fmpz_zero(pos);
    if (x->neg_nr != 0)
        fmpz_set_ui_array(neg, x->neg, x->neg_nr);
    if (x->pos_nr != 0)
        fmpz_set_ui_array(pos, x->pos, x->pos_nr);
}

enum { ADD, SUB, NEG, MUL, SQR, SHL, SHR, MULHI, REDC, CORRECT, NR_KINDS };

/* An op: of values s[0] and s[1], or of s[0] and a count k or a constant y;
 * and of a MULHI the guard limb, and the most that is missing in it. */
typedef struct
{
    int op;
    slong s[2], k;
    ulong y[WORDS_MOST];
    slong yn;
    slp_val guard;
    slong err;
}
_words_op_struct;

static void
_words_do(slp_words_struct * r, slp_words_ctx_struct * o, _words_op_struct * f, const slp_words_struct * u,
        const slp_words_struct * w, slong m)
{
    switch (f->op)
    {
        case ADD: _slp_words_add(r, o, u, w, m); break;
        case SUB: _slp_words_sub(r, o, u, w, m); break;
        case NEG: _slp_words_neg(r, o, u, m); break;
        case MUL: _slp_words_mul(r, o, u, w, m); break;
        case SQR: _slp_words_sqr(r, o, u, m); break;
        case SHL: _slp_words_shl(r, o, u, f->k, m); break;
        case SHR: _slp_words_shr(r, o, u, f->k, m); break;
        case MULHI: f->err = _slp_words_mulhi(r, &f->guard, o, u, w, f->k / 64, m); break;
        case REDC: _slp_words_redc(r, o, u, f->y, f->yn, m); break;
        default: _slp_words_correct(r, o, u, f->y, f->yn, m);
    }
}

/* Its result v[k]; of MULHI, got if that and the guard limb may be given, else -1 */
static void
_words_value(fmpz * v, slong k, const _words_op_struct * f, const fmpz_t got, ulong guard)
{
    const fmpz * u = v + f->s[0], * w = v + f->s[1];
    fmpz_t t;

    fmpz_init(t);
    switch (f->op)
    {
        case ADD: fmpz_add(v + k, u, w); break;
        case SUB: fmpz_sub(v + k, u, w); break;
        case NEG: fmpz_neg(v + k, u); break;
        case MUL: fmpz_mul(v + k, u, w); break;
        case SQR: fmpz_mul(v + k, u, u); break;
        case SHL: fmpz_mul_2exp(v + k, u, f->k); break;
        case SHR: fmpz_fdiv_q_2exp(v + k, u, f->k); break;
        case MULHI:
            /* t = what is missing, in guard limbs */
            fmpz_mul(t, u, w);
            fmpz_mul_2exp(t, t, 64);
            fmpz_fdiv_q_2exp(t, t, 64 * (f->k / 64));
            fmpz_mul_2exp(v + k, got, 64);
            fmpz_add_ui(v + k, v + k, guard);
            fmpz_sub(t, t, v + k);
            if (fmpz_sgn(t) >= 0 && fmpz_cmp_si(t, f->err) <= 0)
                fmpz_set(v + k, got);
            else
                fmpz_set_si(v + k, -1);
            break;
        case REDC:
        {
            /* (x + (-x / n mod R) n) / R */
            fmpz_t n, R;

            fmpz_init(n);
            fmpz_init(R);
            fmpz_set_ui_array(n, f->y, f->yn);
            fmpz_one(R);
            fmpz_mul_2exp(R, R, 64 * f->yn);
            if (!fmpz_invmod(t, n, R))
                flint_abort();
            fmpz_mul(t, t, u);
            fmpz_neg(t, t);
            fmpz_mod(t, t, R);
            fmpz_mul(t, t, n);
            fmpz_add(t, t, u);
            fmpz_divexact(v + k, t, R);
            fmpz_clear(n);
            fmpz_clear(R);
            break;
        }
        default:
            fmpz_set_ui_array(t, f->y, f->yn);
            if (fmpz_cmp(u, t) >= 0)
                fmpz_sub(v + k, u, t);
            else
                fmpz_set(v + k, u);
    }
    fmpz_clear(t);
}

static int
_words_fits(const slp_words_struct * x)
{
    return x->nr >= _slp_words_size(x);
}

/* Random formulas in integers with known ranges, against fmpz: each limb, that
 * ranges hold, also where all is as great as it may be, and _slp_words_size. */
TEST_FUNCTION_START(slp_words, state)
{
    slong iter;
    gr_ctx_t limb;
    slp_arena_struct a;
    slp_compiler_t c;

    gr_ctx_init_limb(limb);
    _slp_arena_init(&a);
    slp_compiler_init(c);

    for (iter = 0; iter < 2000 * flint_test_multiplier(); iter++)
    {
        slp_t p;
        slp_words_ctx_struct o;
        slp_words_struct x[WORDS_ALL];
        slp_arr ap, rp;
        slp_val i0;
        slp_code_t f;
        fmpz neg[WORDS_IN], pos[WORDS_IN], v[WORDS_ALL];
        fmpz_t lo, hi, t;
        int is_const[WORDS_IN], code;
        _words_op_struct op[WORDS_ALL];
        slong at[WORDS_ALL + 1], k, j, run;

        _slp_arena_reset(&a);
        fmpz_init(lo);
        fmpz_init(hi);
        fmpz_init(t);
        for (k = 0; k < WORDS_ALL; k++)
            fmpz_init(v + k);

        slp_init(p, limb);
        rp = slp_output(p, SLP_MAIN);
        ap = slp_input(p, SLP_MAIN);
        slp_fit_length(p, 0, 4, 0);
        slp_arr_len(p, rp, slp_const_z64(p, WORDS_ALL * (WORDS_MOST + 1)));
        slp_arr_len(p, ap, slp_const_z64(p, 4 * WORDS_IN));
        i0 = slp_const_z64(p, 0);
        _slp_words_init(&o, p, &a);

        for (k = 0; k < WORDS_IN; k++)
        {
            slp_val l[4];
            ulong n[5], m[5];
            slong nr = 1 + n_randint(state, 4);
            int sign = n_randint(state, 3) == 0;

            fmpz_init(neg + k);
            fmpz_init(pos + k);
            _words_rand(pos + k, state, nr);
            if (sign)
            {
                _words_rand(neg + k, state, nr);
                /* (both to fit in two's complement) */
                fmpz_fdiv_r_2exp(pos + k, pos + k, 64 * nr - 1);
                fmpz_fdiv_r_2exp(neg + k, neg + k, 64 * nr - 1);
            }
            slp_fit_length(p, nr, nr, 0);
            for (j = 0; j < nr; j++)
                l[j] = slp_load(p, ap, i0, (int32_t) (4 * k + j));
            _words_get(n, neg + k, 5);
            _words_get(m, pos + k, 5);
            if (!sign && n_randint(state, 4) == 0)
            {
                /* a constant */
                _slp_words_const(x + k, &o, m, nr);
                is_const[k] = 1;
            }
            else
            {
                _slp_words_set(x + k, &o, l, nr, n, 5, m, 5);
                is_const[k] = 0;
            }
        }

        for (k = WORDS_IN; k < WORDS_ALL; k++)
        {
            _words_op_struct * f = op + k;
            const slp_words_struct * u, * w;
            slp_words_struct r;
            slong m, size, most = WORDS_MOST;

            f->s[0] = n_randint(state, k);
            f->s[1] = n_randint(state, k);
            f->op = n_randint(state, NR_KINDS);
            f->k = n_randint(state, 4) ? n_randint(state, 320) : 64 * n_randint(state, 5);
            f->err = 0;
            f->guard = o.zero;
            u = x + f->s[0];
            w = x + f->s[1];

            /* products and shifts only of what is not too large, */
            size = _slp_words_size(u);
            if ((f->op == MUL || f->op == MULHI) && size + _slp_words_size(w) > WORDS_MOST)
                f->op = ADD;
            if ((f->op == SQR && 2 * size > WORDS_MOST) || (f->op == SHL && size + 6 > WORDS_MOST))
                f->op = SUB;
            /* and those that need all of their operands, or none below 0, if so */
            if (f->op == MULHI && (u->neg_nr != 0 || w->neg_nr != 0 || !_words_fits(u) || !_words_fits(w)))
                f->op = MUL;
            if (f->op == REDC && !_words_fits(u))
                f->op = NEG;
            if (f->op == REDC)
            {
                /* n odd, of any size in its limbs, or near the greatest */
                f->yn = 1 + n_randint(state, 4);
                _words_rand(t, state, f->yn);
                _words_get(f->y, t, f->yn);
                f->y[0] |= 1;
                if (n_randint(state, 3) == 0)
                    f->y[f->yn - 1] = UWORD_MAX;
                if (f->yn == 1)
                    f->y[0] |= 2;
            }
            if (f->op == CORRECT && (u->neg_nr != 0 || !_words_fits(u) || u->pos_nr == 0 || u->pos_nr > WORDS_MOST))
                f->op = NEG;
            if (f->op == CORRECT)
            {
                fmpz_set_ui_array(t, u->pos, u->pos_nr);
                /* (about half of the most, and at times more than it) */
                fmpz_fdiv_q_2exp(t, t, n_randint(state, 3));
                fmpz_add_ui(t, t, 1 + n_randint(state, 2));
                f->yn = (fmpz_bits(t) + 63) / 64;
                if (f->yn > WORDS_MOST)
                    f->op = NEG;
                else
                    _words_get(f->y, t, f->yn);
            }

            /* no more limbs than the operands are known to */
            if (!_words_fits(u))
                most = u->nr;
            if (f->op == SHR && !_words_fits(u))
                most -= f->k / 64 + (f->k % 64 != 0);
            if ((f->op == ADD || f->op == SUB || f->op == MUL) && !_words_fits(w))
                most = FLINT_MIN(most, w->nr);
            if (most < 1)
            {
                f->op = NEG;
                most = u->nr;
            }

            /* what it takes, or fewer, or more */
            _words_do(&r, &o, f, u, w, 1);
            m = _slp_words_size(&r) + (n_randint(state, 4) == 0);
            if (n_randint(state, 4) == 0 && f->op != MULHI)
                m = 1 + n_randint(state, m);
            m = FLINT_MIN(m, most);

            /* (sometimes r is an operand) */
            r = *u;
            if (n_randint(state, 2))
                u = &r;
            _words_do(&r, &o, f, u, w, m);
            x[k] = r;
            if (r.nr != m)
                TEST_FUNCTION_FAIL("%wd limbs, not %wd\n", r.nr, m);
        }

        at[0] = 0;
        for (k = 0; k < WORDS_ALL; k++)
        {
            slp_fit_length(p, x[k].nr, 0, 0);
            for (j = 0; j < x[k].nr; j++)
                slp_store(p, rp, i0, (int32_t) (at[k] + j), x[k].limb[j]);
            at[k + 1] = at[k] + x[k].nr;
            if (k >= WORDS_IN)
            {
                /* (guards after all the values) */
                slp_fit_length(p, 1, 0, 0);
                slp_store(p, rp, i0, (int32_t) (WORDS_ALL * WORDS_MOST + k), op[k].guard);
            }

            /* the size: enough, and one limb less is not */
            _words_range(lo, hi, x + k);
            for (j = 0; j < 2; j++)
            {
                slong nr = _slp_words_size(x + k) - j, e = 64 * nr - !fmpz_is_zero(lo);
                int fits;

                if (nr == 0)
                    continue;
                fmpz_one(t);
                fmpz_mul_2exp(t, t, e);
                fits = fmpz_cmp(hi, t) < 0 && fmpz_cmp(lo, t) <= 0;
                if (fits != (j == 0))
                    TEST_FUNCTION_FAIL("size %wd\n", _slp_words_size(x + k));
            }
        }

        code = slp_verify(&k, p);
        if (code != SLP_SUCCESS)
        {
            slp_print(p);
            TEST_FUNCTION_FAIL("not a valid program: error %d at %wd\n", code, k);
        }
        slp_code_init(f);
        code = slp_compile(f, c, p, NULL);
        if (code != SLP_SUCCESS && code != SLP_ERR_UNSUPPORTED)
            TEST_FUNCTION_FAIL("slp_compile: %d\n", code);

        for (run = 0; run < 6; run++)
        {
            ulong in[4 * WORDS_IN], out[2][WORDS_ALL * (WORDS_MOST + 1)], want[WORDS_MOST];
            void * args[2];
            int z;

            for (k = 0; k < WORDS_IN; k++)
            {
                /* the ends of the range at first */
                if (is_const[k] || (run < 2 && (n_randint(state, 4) != 0 || run == 0)))
                    fmpz_set(v + k, pos + k);
                else if (run < 4 && n_randint(state, 2))
                    fmpz_neg(v + k, neg + k);
                else
                {
                    fmpz_add(t, neg + k, pos + k);
                    fmpz_add_ui(t, t, 1);
                    fmpz_randm(v + k, state, t);
                    fmpz_sub(v + k, v + k, neg + k);
                }
                _words_get(in + 4 * k, v + k, 4);
            }
            for (z = 0; z < 1 + (code == SLP_SUCCESS); z++)
            {
                args[0] = out[z];
                args[1] = in;
                if (z == 0 && slp_run(NULL, p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                    TEST_FUNCTION_FAIL("slp_run\n");
                if (z == 1)
                    ((void (*)(ulong *, const ulong *)) f->entry)(out[1], in);
                for (k = 0; k < WORDS_ALL; k++)
                {
                    if (k >= WORDS_IN)
                    {
                        fmpz_set_ui_array(t, out[z] + at[k], x[k].nr);
                        _words_value(v, k, op + k, t, out[z][WORDS_ALL * WORDS_MOST + k]);
                    }
                    _words_get(want, v + k, x[k].nr);
                    _words_range(lo, hi, x + k);
                    fmpz_neg(lo, lo);
                    if (mpn_cmp(want, out[z] + at[k], x[k].nr) != 0 || fmpz_cmp(v + k, lo) < 0 || fmpz_cmp(v + k, hi) > 0)
                    {
                        slp_print(p);
                        flint_printf("\nvalue %wd of %wd limbs, op %d, %s: ", k, x[k].nr, (k < WORDS_IN) ? -1 : op[k].op, z ? "compiled" : "run");
                        fmpz_print(v + k);
                        flint_printf(" in [");
                        fmpz_print(lo);
                        flint_printf(", ");
                        fmpz_print(hi);
                        flint_printf("]\n");
                        TEST_FUNCTION_FAIL("wrong\n");
                    }
                }
            }
        }

        slp_code_clear(f);
        slp_clear(p);
        for (k = 0; k < WORDS_IN; k++)
        {
            fmpz_clear(neg + k);
            fmpz_clear(pos + k);
        }
        for (k = 0; k < WORDS_ALL; k++)
            fmpz_clear(v + k);
        fmpz_clear(lo);
        fmpz_clear(hi);
        fmpz_clear(t);
    }

    slp_compiler_clear(c);
    _slp_arena_clear(&a);
    gr_ctx_clear(limb);
    TEST_FUNCTION_END(state);
}

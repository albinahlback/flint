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

/* Random sums and products of integers with known ranges, against fmpz: each limb, that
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
        int op[WORDS_ALL], s[WORDS_ALL][2], code;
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
        slp_arr_len(p, rp, slp_const_z64(p, WORDS_ALL * WORDS_MOST));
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
                op[k] = 1;
            }
            else
            {
                _slp_words_set(x + k, &o, l, nr, n, 5, m, 5);
                op[k] = 0;
            }
        }

        for (k = WORDS_IN; k < WORDS_ALL; k++)
        {
            const slp_words_struct * u, * w;
            slp_words_struct r;
            slong m;

            /* (products only of what is not too large) */
            s[k][0] = n_randint(state, k);
            s[k][1] = n_randint(state, k);
            op[k] = n_randint(state, 5);
            u = x + s[k][0];
            w = x + s[k][1];
            if (op[k] >= 3 && u->neg_nr + u->pos_nr + w->neg_nr + w->pos_nr > WORDS_MOST)
                op[k] = n_randint(state, 3);

            /* what it takes, or fewer, or more, but no more than the operands are known to */
            r = *u;
            if (op[k] == 0) _slp_words_add(&r, &o, u, w, 1);
            else if (op[k] == 1) _slp_words_sub(&r, &o, u, w, 1);
            else if (op[k] == 2) _slp_words_neg(&r, &o, u, 1);
            else _slp_words_mul(&r, &o, u, w, 1);
            m = _slp_words_size(&r) + (n_randint(state, 4) == 0);
            if (n_randint(state, 4) == 0)
                m = 1 + n_randint(state, m);
            m = FLINT_MIN(m, WORDS_MOST);
            if (u->nr < _slp_words_size(u))
                m = FLINT_MIN(m, u->nr);
            if (op[k] != 2 && w->nr < _slp_words_size(w))
                m = FLINT_MIN(m, w->nr);

            /* (sometimes r is an operand) */
            r = *u;
            if (n_randint(state, 2))
                u = &r;
            if (op[k] == 0) _slp_words_add(&r, &o, u, w, m);
            else if (op[k] == 1) _slp_words_sub(&r, &o, u, w, m);
            else if (op[k] == 2) _slp_words_neg(&r, &o, u, m);
            else _slp_words_mul(&r, &o, u, w, m);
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
            ulong in[4 * WORDS_IN], out[2][WORDS_ALL * WORDS_MOST], want[WORDS_MOST];
            void * args[2];
            int z;

            for (k = 0; k < WORDS_IN; k++)
            {
                /* the ends of the range at first */
                if (op[k] == 1 || (run < 2 && (n_randint(state, 4) != 0 || run == 0)))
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
            for (k = WORDS_IN; k < WORDS_ALL; k++)
            {
                const fmpz * u = v + s[k][0], * w = v + s[k][1];

                if (op[k] == 0) fmpz_add(v + k, u, w);
                else if (op[k] == 1) fmpz_sub(v + k, u, w);
                else if (op[k] == 2) fmpz_neg(v + k, u);
                else fmpz_mul(v + k, u, w);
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
                    _words_get(want, v + k, x[k].nr);
                    _words_range(lo, hi, x + k);
                    fmpz_neg(lo, lo);
                    if (mpn_cmp(want, out[z] + at[k], x[k].nr) != 0 || fmpz_cmp(v + k, lo) < 0 || fmpz_cmp(v + k, hi) > 0)
                    {
                        slp_print(p);
                        flint_printf("\nvalue %wd of %wd limbs, op %d, %s: ", k, x[k].nr, op[k], z ? "compiled" : "run");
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

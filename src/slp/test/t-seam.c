/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "test_helpers.h"
#include "fmpz.h"
#include "gr.h"
#include "slp.h"

/* out[i] = acc = 3 acc + a[i] for i < n, from acc = 1, counting the copies
 * run, by a loop of u copies split by SEAMs (as unrolling makes it):
 *
 *      e = (u - n mod u) mod u
 *      for k (propagate acc = 1, cnt = 0)
 *          copy j (after SEAM j, for j > 0): i = u k - e + j,
 *              acc = 3 acc + a[i], out[i] = acc, cnt = cnt + 1
 *      return cnt
 *
 * (each copy makes its own i, as what a copy makes is not seen after the
 * next SEAM) */
static void
_seam_prog(slp_t p, gr_ctx_t ctx, slong u)
{
    slp_arr out, a;
    slp_val n, uc, e, base, init[2], st[2], res[2], three, one, i, x;
    slp_loop l;
    slong j;

    slp_init(p, ctx);
    slp_fit_length(p, 16 + 8 * u, 32 + 16 * u, 16 + 4 * u);
    out = slp_output(p, SLP_MAIN);
    a = slp_input(p, SLP_MAIN);
    n = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, out, n);
    slp_arr_len(p, a, n);

    uc = slp_const_z64(p, u);
    one = slp_const_z64(p, 1);
    if (ctx->which_ring == GR_CTX_LIMB)
    {
        ulong w = 1, t = 3;

        init[0] = slp_const_main(p, &w);
        three = slp_const_main(p, &t);
    }
    else
    {
        fmpz_t f;

        fmpz_init_set_ui(f, 1);
        init[0] = slp_const_main(p, f);
        fmpz_set_ui(f, 3);
        three = slp_const_main(p, f);
        fmpz_clear(f);
    }
    init[1] = slp_const_z64(p, 0);
    e = slp_rem(p, slp_sub(p, uc, slp_rem(p, n, uc)), uc);

    l = slp_loop_begin(p, n, 0, 1, 2, init);
    st[0] = slp_loop_carried(l, 0);
    st[1] = slp_loop_carried(l, 1);
    for (j = 0; j < u; j++)
    {
        if (j > 0)
            slp_seam(p, l, st, st);
        base = slp_sub(p, slp_mul(p, slp_loop_index(l), uc), e);
        i = slp_add(p, base, slp_const_z64(p, j));
        x = slp_load(p, a, i, 0);
        st[0] = slp_add(p, slp_mul(p, st[0], three), x);
        slp_store(p, out, i, 0, st[0]);
        st[1] = slp_add(p, st[1], one);
    }
    slp_loop_end(p, l, st, res);
    slp_return(p, res[1]);
}

/* Runs loops split by SEAMs over the limb ring and over Z, for each count,
 * against the same sums made directly; slp_compile rejects them. */
TEST_FUNCTION_START(slp_seam, state)
{
    slong u, which;

    for (which = 0; which < 2; which++)
    {
        gr_ctx_t ctx;

        if (which == 0)
            gr_ctx_init_limb(ctx);
        else
            gr_ctx_init_fmpz(ctx);

        for (u = 1; u <= 5; u++)
        {
            slp_t p;
            slong where, ix, nr_seam = 0;
            slp_val index = SLP_NONE;
            int64_t n;

            _seam_prog(p, ctx, u);
            if (slp_verify(&where, p) != SLP_SUCCESS)
            {
                slp_print(p);
                TEST_FUNCTION_FAIL("u = %wd: invalid at %wd\n", u, where);
            }

            /* (the slots of the SEAMs: the state, then the index) */
            for (ix = 0; ix < p->nr_ins; ix++)
            {
                slp_ins_srcptr ins = p->ins + ix;

                if (ins->op == SLP_OP_LOOP_BEGIN)
                    index = ins->out0;
                if (ins->op != SLP_OP_SEAM)
                    continue;
                nr_seam++;
                if (ins->nr_in != 2 || ins->nr_out != 2 || slp_ins_nr_slots(ins) != 3
                        || slp_ins_get_slot(p, ins, 2) != index
                        || p->vals[ins->out0].type != SLP_MAIN || p->vals[ins->out0 + 1].type != SLP_Z64)
                    TEST_FUNCTION_FAIL("u = %wd: seam %wd\n", u, ix);
            }
            if (nr_seam != u - 1)
                TEST_FUNCTION_FAIL("u = %wd: %wd seams\n", u, nr_seam);

            if (u > 1)
            {
                slp_compiler_t c;
                slp_code_t f;

                slp_compiler_init(c);
                slp_code_init(f);
                if (slp_compile(f, c, p, NULL) != SLP_ERR_UNSUPPORTED)
                    TEST_FUNCTION_FAIL("u = %wd: compiled\n", u);
                slp_code_clear(f);
                slp_compiler_clear(c);
            }

            for (n = 0; n <= 20; n++)
            {
                uint64_t ret[2] = { 0, 0 };
                slong j;

                if (which == 0)
                {
                    ulong out[20], a[20], acc = 1;
                    void * args[3] = { out, a, &n };

                    for (j = 0; j < n; j++)
                        a[j] = n_randtest(state);
                    if (slp_run(ret, p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                        TEST_FUNCTION_FAIL("u = %wd, n = %wd: run failed\n", u, (slong) n);
                    for (j = 0; j < n; j++)
                    {
                        acc = 3 * acc + a[j];
                        if (out[j] != acc)
                            TEST_FUNCTION_FAIL("u = %wd, n = %wd: out[%wd]\n", u, (slong) n, j);
                    }
                }
                else
                {
                    fmpz out[20], a[20];
                    fmpz_t acc;
                    void * args[3] = { out, a, &n };

                    fmpz_init_set_ui(acc, 1);
                    for (j = 0; j < 20; j++)
                    {
                        fmpz_init(out + j);
                        fmpz_init(a + j);
                        fmpz_randtest(a + j, state, 100);
                    }
                    if (slp_run(ret, p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                        TEST_FUNCTION_FAIL("u = %wd, n = %wd: run failed\n", u, (slong) n);
                    for (j = 0; j < n; j++)
                    {
                        fmpz_mul_ui(acc, acc, 3);
                        fmpz_add(acc, acc, a + j);
                        if (!fmpz_equal(out + j, acc))
                            TEST_FUNCTION_FAIL("u = %wd, n = %wd: out[%wd] over Z\n", u, (slong) n, j);
                    }
                    for (j = 0; j < 20; j++)
                    {
                        fmpz_clear(out + j);
                        fmpz_clear(a + j);
                    }
                    fmpz_clear(acc);
                }

                if ((int64_t) ret[0] != n)
                    TEST_FUNCTION_FAIL("u = %wd, n = %wd: %wd copies run\n", u, (slong) n, (slong) ret[0]);
            }

            slp_clear(p);
        }

        gr_ctx_clear(ctx);
    }

    TEST_FUNCTION_END(state);
}

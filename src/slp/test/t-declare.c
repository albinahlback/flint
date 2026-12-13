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

#define MAX_DECL 50

/* Declares random arguments and constants and checks the tables. */
TEST_FUNCTION_START(slp_declare, state)
{
    slong iter;

    for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
    {
        gr_ctx_t ctx;
        slp_t p;
        fmpz_t c, cs[MAX_DECL];
        uint64_t c64[MAX_DECL];
        int what[MAX_DECL];
        uint32_t handle[MAX_DECL];
        slp_val len = SLP_NONE;
        slong nr_decl, ix, nr_args, nr_arrs, nr_cst64, nr_cst;

        gr_ctx_init_fmpz(ctx);
        slp_init(p, ctx);
        fmpz_init(c);

        nr_decl = n_randint(state, MAX_DECL + 1);
        for (ix = 0; ix < nr_decl; ix++)
        {
            fmpz_init(cs[ix]);
            what[ix] = n_randint(state, 8);

            switch (what[ix])
            {
                case 0: handle[ix] = slp_scalar(p, SLP_Z64); len = handle[ix]; break;
                case 1: handle[ix] = slp_input(p, SLP_N64); break;
                case 2: handle[ix] = slp_output(p, SLP_MAIN); break;
                case 3: handle[ix] = slp_inplace(p, SLP_N64); break;
                case 4: c64[ix] = n_randtest(state); handle[ix] = slp_const_z64(p, c64[ix]); break;
                case 5: c64[ix] = n_randtest(state); handle[ix] = slp_const_n64(p, c64[ix]); break;
                case 6: c64[ix] = n_randint(state, 2); handle[ix] = slp_const_carry(p, 7 * c64[ix]); break;
                default:
                    /* large enough to live on the heap, so slp_clear must free it */
                    fmpz_randtest(c, state, 200);
                    fmpz_set(cs[ix], c);
                    handle[ix] = slp_const_main(p, c);
                    fmpz_add_ui(c, c, 1);   /* the program must hold a copy */
            }

            if (what[ix] >= 1 && what[ix] <= 3 && len != SLP_NONE)
                slp_arr_len(p, handle[ix], len);
        }

        nr_args = nr_arrs = nr_cst64 = nr_cst = 0;
        for (ix = 0; ix < nr_decl; ix++)
        {
            if (what[ix] == 0)
            {
                const slp_val_struct * v = p->vals + handle[ix];

                if (v->kind != SLP_VAL_ARG || v->type != SLP_Z64 || v->aux != nr_args
                        || p->args[nr_args].is_array || p->args[nr_args].idx != handle[ix])
                    TEST_FUNCTION_FAIL("scalar %wd\n", ix);
                nr_args++;
            }
            else if (what[ix] <= 3)
            {
                const slp_arr_struct * a = p->arrs + handle[ix];
                slp_arr_kind_t kind = (what[ix] == 1) ? SLP_ARR_INPUT
                                    : (what[ix] == 2) ? SLP_ARR_OUTPUT : SLP_ARR_INPLACE;
                slp_type_t type = (what[ix] == 2) ? SLP_MAIN : SLP_N64;

                if (handle[ix] != nr_arrs || a->kind != kind || a->type != type
                        || a->arg != nr_args || !p->args[nr_args].is_array
                        || p->args[nr_args].idx != handle[ix])
                    TEST_FUNCTION_FAIL("array %wd\n", ix);
                nr_arrs++;
                nr_args++;
            }
            else if (what[ix] <= 6)
            {
                const slp_val_struct * v = p->vals + handle[ix];
                slp_type_t type = (what[ix] == 4) ? SLP_Z64
                                : (what[ix] == 5) ? SLP_N64 : SLP_CARRY;

                if (v->kind != SLP_VAL_CONST || v->type != type || v->aux != nr_cst64
                        || p->cst64[nr_cst64] != c64[ix])
                    TEST_FUNCTION_FAIL("constant %wd\n", ix);
                nr_cst64++;
            }
            else
            {
                const slp_val_struct * v = p->vals + handle[ix];

                if (v->kind != SLP_VAL_CONST || v->type != SLP_MAIN || v->aux != nr_cst
                        || !fmpz_equal(p->cst[nr_cst], cs[ix]))
                    TEST_FUNCTION_FAIL("main constant %wd\n", ix);
                nr_cst++;
            }
        }

        if (nr_args != p->nr_args || nr_arrs != p->nr_arrs
                || nr_cst64 != p->nr_cst64 || nr_cst != p->nr_cst)
            TEST_FUNCTION_FAIL("table sizes\n");

        /* lengths: set from the most recent scalar, if any */
        len = SLP_NONE;
        for (ix = 0; ix < nr_decl; ix++)
        {
            if (what[ix] == 0)
                len = handle[ix];
            else if (what[ix] <= 3 && p->arrs[handle[ix]].len != len)
                TEST_FUNCTION_FAIL("length of array %wd\n", ix);
        }

        for (ix = 0; ix < nr_decl; ix++)
            fmpz_clear(cs[ix]);
        fmpz_clear(c);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    TEST_FUNCTION_END(state);
}

#undef MAX_DECL

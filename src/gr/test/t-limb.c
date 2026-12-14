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

TEST_FUNCTION_START(gr_limb, state)
{
    gr_ctx_t R;
    ulong x, y, z;
    fmpz_t t;
    slong iter;

    gr_ctx_init_limb(R);
    gr_test_ring(R, 10000, GR_TEST_ALWAYS_ABLE);

    /* wraparound */
    x = UWORD(1) << (FLINT_BITS - 1);
    GR_MUST_SUCCEED(gr_mul_two(&y, &x, R));
    if (y != 0)
        TEST_FUNCTION_FAIL("2 * 2^(B - 1) = %wu\n", y);

    GR_MUST_SUCCEED(gr_set_si(&y, -1, R));
    if (y != UWORD_MAX)
        TEST_FUNCTION_FAIL("set_si(-1) = %wu\n", y);

    /* reduction of fmpz, also of large and negative values */
    fmpz_init(t);
    for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
    {
        fmpz_randtest(t, state, 200);
        GR_MUST_SUCCEED(gr_set_fmpz(&x, t, R));
        fmpz_fdiv_r_2exp(t, t, FLINT_BITS);
        if (fmpz_get_ui(t) != x)
            TEST_FUNCTION_FAIL("set_fmpz\n");
    }
    fmpz_clear(t);

    /* units are the odd values */
    for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
    {
        x = n_randtest(state);
        if ((gr_inv(&y, &x, R) == GR_SUCCESS) != (x & 1))
            TEST_FUNCTION_FAIL("inv of %wu\n", x);
        if ((x & 1) && x * y != 1)
            TEST_FUNCTION_FAIL("inv of %wu\n", x);
    }

    /* non-unique division by even values */
    for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
    {
        x = n_randtest(state);
        y = n_randtest(state);
        if (gr_div_nonunique(&z, &x, &y, R) == GR_SUCCESS)
        {
            if (y * z != x || gr_divides(&y, &x, R) != T_TRUE)
                TEST_FUNCTION_FAIL("div_nonunique(%wu, %wu)\n", x, y);
        }
        else if (gr_divides(&y, &x, R) != T_FALSE)
        {
            TEST_FUNCTION_FAIL("divides(%wu, %wu)\n", y, x);
        }
    }

    gr_ctx_clear(R);

    TEST_FUNCTION_END(state);
}

/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <math.h>
#include <string.h>
#include "test_helpers.h"
#include "fmpz.h"
#include "arf.h"
#include "gr.h"

TEST_FUNCTION_START(gr_ffloat, state)
{
    gr_ctx_t R;
    float x, y, z;
    fmpz_t t;
    arf_t a;
    slong iter;

    gr_ctx_init_ffloat(R);
    gr_test_floating_point(R, 1000, 0);

    /* integers rounded to nearest once: against arf, rounding to 24 bits
       (which a float holds, or overflows as the float does), around
       halfway cases too */
    fmpz_init(t);
    arf_init(a);
    for (iter = 0; iter < 10000 * flint_test_multiplier(); iter++)
    {
        slong bits = 1 + n_randint(state, 140);

        fmpz_randtest(t, state, bits);
        if (n_randint(state, 2))
        {
            /* (2^k + 1) 2^j, 2^k + 2^j ... near halfway */
            fmpz_one(t);
            fmpz_mul_2exp(t, t, 24 + n_randint(state, 4));
            fmpz_add_si(t, t, (slong) n_randint(state, 5) - 2);
            fmpz_mul_2exp(t, t, n_randint(state, 100));
            if (n_randint(state, 2))
                fmpz_add_si(t, t, (slong) n_randint(state, 3) - 1);
            if (n_randint(state, 2))
                fmpz_neg(t, t);
        }
        GR_MUST_SUCCEED(gr_set_fmpz(&x, t, R));
        arf_set_round_fmpz(a, t, 24, ARF_RND_NEAR);
        y = (float) arf_get_d(a, ARF_RND_NEAR);
        if (memcmp(&x, &y, sizeof(float)) != 0)
        {
            fmpz_print(t);
            TEST_FUNCTION_FAIL(": set_fmpz %a, expected %a\n", (double) x, (double) y);
        }

        if (fmpz_bits(t) <= 63)
        {
            GR_MUST_SUCCEED(gr_set_si(&z, fmpz_get_si(t), R));
            if (memcmp(&x, &z, sizeof(float)) != 0)
                TEST_FUNCTION_FAIL("set_si %a, expected %a\n", (double) z, (double) x);
        }

        /* and back, where integral */
        if (isfinite(x))
        {
            GR_MUST_SUCCEED(gr_get_fmpz(t, &x, R));
            if (fmpz_get_d(t) != (double) x)
                TEST_FUNCTION_FAIL("get_fmpz of %a\n", (double) x);
        }
    }
    arf_clear(a);
    fmpz_clear(t);

    /* IEEE results, where gr fails at 0 */
    x = 1.0f;
    y = 0.0f;
    if (gr_div(&z, &x, &y, R) != GR_DOMAIN || gr_inv(&z, &y, R) != GR_DOMAIN)
        TEST_FUNCTION_FAIL("division by 0\n");
    x = NAN;
    if (gr_equal(&x, &x, R) != T_UNKNOWN)
        TEST_FUNCTION_FAIL("NaN equal\n");

    /* the shortest decimal that reads back */
    {
        static const float v[5] = { 0.1f, 1.0f / 3, -0.0f, 0x1p-149f, 16777216.0f };
        static const char * s[5] = { "0.1", "0.33333334", "-0", "1e-45", "16777216" };
        int k;

        for (k = 0; k < 5; k++)
        {
            char * u;

            GR_MUST_SUCCEED(gr_get_str(&u, (gr_srcptr) (v + k), R));
            if (strcmp(u, s[k]) != 0)
                TEST_FUNCTION_FAIL("write: %s, expected %s\n", u, s[k]);
            flint_free(u);
        }
    }

    gr_ctx_clear(R);

    TEST_FUNCTION_END(state);
}

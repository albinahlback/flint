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

/* _slp_flow_cut on small random graphs, against all cuts. */
TEST_FUNCTION_START(slp_flow, state)
{
    slong iter;
    slp_arena_struct a;

    _slp_arena_init(&a);
    for (iter = 0; iter < 2000 * flint_test_multiplier(); iter++)
    {
        slp_flow_struct f;
        slong n = 2 + n_randint(state, 7), m = n_randint(state, 25), u[25], v[25], c[25], e, k, best = WORD_MAX, sum, got = 0;
        uint8_t side[8];
        ulong set, least = 0;

        _slp_arena_reset(&a);
        _slp_flow_init(&f, n, m, &a);
        for (e = 0; e < m; e++)
        {
            u[e] = n_randint(state, n);
            v[e] = n_randint(state, n);
            c[e] = n_randint(state, 4) ? n_randint(state, 6) : n_randint(state, 1000);
            _slp_flow_edge(&f, u[e], v[e], c[e]);
        }
        sum = _slp_flow_cut(side, &f, 0, 1);

        /* node 0 on the one side and 1 on the other; the best cuts all have the smallest
           best one in them */
        for (set = 1; set < (UWORD(1) << n); set += 4)
        {
            slong x = 0;

            for (e = 0; e < m; e++)
                if (((set >> u[e]) & 1) && !((set >> v[e]) & 1))
                    x += c[e];
            if (x < best)
                least = set;
            else if (x == best)
                least &= set;
            best = FLINT_MIN(best, x);
        }
        for (e = 0; e < m; e++)
            if (side[u[e]] && !side[v[e]])
                got += c[e];
        for (k = 0; k < n; k++)
            if (side[k] != ((least >> k) & 1))
                TEST_FUNCTION_FAIL("node %wd is on the wrong side\n", k);
        if (sum != best || got != best)
            TEST_FUNCTION_FAIL("%wd, of cut %wd, not %wd\n", sum, got, best);
    }
    _slp_arena_clear(&a);
    TEST_FUNCTION_END(state);
}

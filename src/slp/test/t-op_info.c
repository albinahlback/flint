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

TEST_FUNCTION_START(slp_op_info, state)
{
    slong op;

    for (op = 0; op < SLP_OP_COUNT; op++)
    {
        slp_op_info_srcptr info = slp_op_info + op;
        int var_in = (op == SLP_OP_CALL || op == SLP_OP_LOOP_BEGIN || op == SLP_OP_LOOP_END
                        || op == SLP_OP_SEAM || op == SLP_OP_DO_BEGIN || op == SLP_OP_DO_END
                        || op == SLP_OP_ELSE || op == SLP_OP_FI);
        int var_out = (op == SLP_OP_CALL || op == SLP_OP_LOOP_BEGIN || op == SLP_OP_LOOP_END
                        || op == SLP_OP_SEAM || op == SLP_OP_DO_BEGIN || op == SLP_OP_DO_END
                        || op == SLP_OP_FI);

        if (info->name == NULL)
            TEST_FUNCTION_FAIL("op %wd has no entry\n", op);

        if (info->types == 0)
            TEST_FUNCTION_FAIL("%s acts on no type\n", info->name);

        if ((info->types >> SLP_TYPE_COUNT) != 0)
            TEST_FUNCTION_FAIL("%s has an unknown type bit\n", info->name);

        if (var_in != (info->nr_in == SLP_VARIABLE)
                || var_out != (info->nr_out == SLP_VARIABLE))
            TEST_FUNCTION_FAIL("%s: wrong use of SLP_VARIABLE\n", info->name);

        if (info->flags != 0 && !(info->types & SLP_TYPE_MASK(SLP_MAIN)))
            TEST_FUNCTION_FAIL("%s has flags but does not act on main\n", info->name);

        if ((info->flags & ~(SLP_OP_LIMB | SLP_OP_ORDERED | SLP_OP_FLOAT | SLP_OP_FLOAT_ONLY
                             | SLP_OP_LIMB64 | SLP_OP_SHIFT | SLP_OP_FLOAT64)) != 0)
            TEST_FUNCTION_FAIL("%s has an unknown flag\n", info->name);

        if ((info->flags & SLP_OP_LIMB64) && !(info->flags & SLP_OP_LIMB))
            TEST_FUNCTION_FAIL("%s is of width 64 but not a limb op\n", info->name);

        if ((info->flags & SLP_OP_FLOAT64) && !(info->flags & SLP_OP_FLOAT_ONLY))
            TEST_FUNCTION_FAIL("%s is of doubles but not only for floats\n", info->name);

        if ((info->flags & SLP_OP_FLOAT_ONLY) && !(info->flags & SLP_OP_FLOAT))
            TEST_FUNCTION_FAIL("%s is only for floats but not for them\n", info->name);

        /* (a STORE_IF is in ext, which passes must have room for) */
        if (!var_in && info->nr_in + info->nr_imm > 4 && op != SLP_OP_STORE_IF)
            TEST_FUNCTION_FAIL("%s does not fit in a record\n", info->name);
    }

    TEST_FUNCTION_END(state);
}

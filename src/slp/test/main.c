/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

/* Include functions *********************************************************/

#include "t-arm64.c"
#include "t-assign.c"
#include "t-batch.c"
#include "t-columns.c"
#include "t-constants.c"
#include "t-cost.c"
#include "t-compile.c"
#include "t-compile_vectors.c"
#include "t-compile_x86.c"
#include "t-compiler.c"
#include "t-cut.c"
#include "t-dce.c"
#include "t-disasm.c"
#include "t-exists.c"
#include "t-declare.c"
#include "t-fit_length.c"
#include "t-flow.c"
#include "t-fold_x86.c"
#include "t-func.c"
#include "t-if.c"
#include "t-lanes.c"
#include "t-layout.c"
#include "t-loop.c"
#include "t-lower.c"
#include "t-lower_mpn.c"
#include "t-measure.c"
#include "t-mir.c"
#include "t-mir_x86.c"
#include "t-op_info.c"
#include "t-plan.c"
#include "t-randtest.c"
#include "t-run.c"
#include "t-sched.c"
#include "t-share.c"
#include "t-seam.c"
#include "t-simplify.c"
#include "t-simplify_lanes.c"
#include "t-target.c"
#include "t-trace.c"
#include "t-turns.c"
#include "t-verify.c"
#include "t-unroll.c"
#include "t-widen.c"
#include "t-words.c"
#include "t-write.c"
#include "t-x86.c"

/* Array of test functions ***************************************************/

test_struct tests[] =
{
    TEST_FUNCTION(slp_arm64),
    TEST_FUNCTION(slp_assign),
    TEST_FUNCTION(slp_batch),
    TEST_FUNCTION(slp_columns),
    TEST_FUNCTION(slp_constants),
    TEST_FUNCTION(slp_cost),
    TEST_FUNCTION(slp_compile),
    TEST_FUNCTION(slp_compile_vectors),
    TEST_FUNCTION(slp_compile_x86),
    TEST_FUNCTION(slp_compiler),
    TEST_FUNCTION(slp_cut),
    TEST_FUNCTION(slp_dce),
    TEST_FUNCTION(slp_disasm),
    TEST_FUNCTION(slp_exists),
    TEST_FUNCTION(slp_declare),
    TEST_FUNCTION(slp_fit_length),
    TEST_FUNCTION(slp_flow),
    TEST_FUNCTION(slp_fold_x86),
    TEST_FUNCTION(slp_func),
    TEST_FUNCTION(slp_if),
    TEST_FUNCTION(slp_lanes),
    TEST_FUNCTION(slp_layout),
    TEST_FUNCTION(slp_loop),
    TEST_FUNCTION(slp_lower),
    TEST_FUNCTION(slp_lower_mpn),
    TEST_FUNCTION(slp_measure),
    TEST_FUNCTION(slp_mir),
    TEST_FUNCTION(slp_mir_x86),
    TEST_FUNCTION(slp_op_info),
    TEST_FUNCTION(slp_plan),
    TEST_FUNCTION(slp_randtest),
    TEST_FUNCTION(slp_run),
    TEST_FUNCTION(slp_sched),
    TEST_FUNCTION(slp_share),
    TEST_FUNCTION(slp_seam),
    TEST_FUNCTION(slp_simplify),
    TEST_FUNCTION(slp_simplify_lanes),
    TEST_FUNCTION(slp_target),
    TEST_FUNCTION(slp_trace),
    TEST_FUNCTION(slp_turns),
    TEST_FUNCTION(slp_unroll),
    TEST_FUNCTION(slp_verify),
    TEST_FUNCTION(slp_widen),
    TEST_FUNCTION(slp_words),
    TEST_FUNCTION(slp_write),
    TEST_FUNCTION(slp_x86),
};

/* main function *************************************************************/

TEST_MAIN(tests)

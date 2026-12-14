/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

/* Compile time: nanoseconds per instruction of each stage, on random
 * programs of the generator presets over the limb ring.
 *
 *     walk      reading every record and its operands, a lower bound
 *     verify    slp_verify
 *     dce       slp_dce, allocating its memory
 *     simplify  slp_simplify, allocating its memory
 *     ctx       slp_compiler_optimize (simplify, then dce) with a reused
 *               compiler
 *
 * Pass a seed as the argument for other programs. */

#include <stdlib.h>
#include "profiler.h"
#include "ulong_extras.h"
#include "gr.h"
#include "slp.h"

#define NR_PROGS 32

/* Sums the opcodes and operands of p, so that nothing is skipped. */
static ulong
_walk(const slp_t p)
{
    slong ix, k;
    ulong h = 0;

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        slong nr = slp_ins_nr_slots(ins);

        h += ins->op + ins->out0;
        for (k = 0; k < nr; k++)
            h += slp_ins_get_slot(p, ins, k);
    }

    return h;
}

int
main(int argc, char ** argv)
{
    static const int presets[] = { SLP_RAND_STRAIGHT, SLP_RAND_LOOP, SLP_RAND_MIXED };
    static const char * names[] = { "straight", "loop", "mixed" };
    static const slong sizes[] = { 30, 300, 3000 };
    flint_rand_t state;
    gr_ctx_t ctx;
    slp_compiler_t c;
    slong i, j, k;

    flint_rand_init(state);
    if (argc > 1)
        flint_rand_set_seed(state, strtoul(argv[1], NULL, 10), 1);

    gr_ctx_init_limb(ctx);
    slp_compiler_init(c);

    flint_printf("ns per instruction (of the program before passes)\n\n");
    flint_printf("%-9s %6s %8s %9s %9s %9s %9s %9s %7s\n",
            "preset", "size", "ins", "walk", "verify", "dce", "simplify", "ctx", "kept");

    for (i = 0; i < 3; i++)
    {
        for (j = 0; j < 3; j++)
        {
            slp_t p[NR_PROGS], q;
            slp_randtest_opts_struct o;
            slp_randtest_spec_t spec;
            slong nr_ins = 0, nr_kept = 0, where;
            double tcpu, twalk, tverify, tdce, tsimp, tctx;
            volatile ulong h = 0;

            slp_randtest_opts_init(&o, ctx, presets[i]);
            o.nr_ins = sizes[j];
            o.nr_ret = -1;
            slp_randtest_spec_init(spec);

            for (k = 0; k < NR_PROGS; k++)
            {
                slp_init(p[k], ctx);
                slp_randtest(p[k], spec, state, &o);
                nr_ins += p[k]->nr_ins;

                slp_compiler_optimize(c, p[k]);
                nr_kept += c->work.nr_ins;
            }

            TIMEIT_START
            for (k = 0; k < NR_PROGS; k++)
                h += _walk(p[k]);
            TIMEIT_STOP_VALUES(tcpu, twalk);

            TIMEIT_START
            for (k = 0; k < NR_PROGS; k++)
                h += slp_verify(&where, p[k]);
            TIMEIT_STOP_VALUES(tcpu, tverify);

            TIMEIT_START
            for (k = 0; k < NR_PROGS; k++)
            {
                slp_init(q, ctx);
                slp_dce(q, p[k]);
                h += q->nr_ins;
                slp_clear(q);
            }
            TIMEIT_STOP_VALUES(tcpu, tdce);

            TIMEIT_START
            for (k = 0; k < NR_PROGS; k++)
            {
                slp_init(q, ctx);
                slp_simplify(q, p[k]);
                h += q->nr_ins;
                slp_clear(q);
            }
            TIMEIT_STOP_VALUES(tcpu, tsimp);

            TIMEIT_START
            for (k = 0; k < NR_PROGS; k++)
            {
                slp_compiler_optimize(c, p[k]);
                h += c->work.nr_ins;
            }
            TIMEIT_STOP_VALUES(tcpu, tctx);

            (void) tcpu;
            (void) h;

#define NS(t) (1e9 * (t) / nr_ins)
            flint_printf("%-9s %6wd %8.0f %9.2f %9.2f %9.2f %9.2f %9.2f %6.0f%%\n",
                    names[i], sizes[j], (double) nr_ins / NR_PROGS,
                    NS(twalk), NS(tverify), NS(tdce), NS(tsimp), NS(tctx),
                    100.0 * nr_kept / nr_ins);
#undef NS

            for (k = 0; k < NR_PROGS; k++)
                slp_clear(p[k]);
            slp_randtest_spec_clear(spec);
        }
    }

    slp_compiler_clear(c);
    gr_ctx_clear(ctx);
    flint_rand_clear(state);
    return 0;
}

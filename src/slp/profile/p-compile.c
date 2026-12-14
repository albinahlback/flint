/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

/* Compile time: nanoseconds per instruction of each stage, over the limb
 * ring, on random programs of the generator presets and on Horner's rule
 * (a regular chain of products and sums with constants).
 *
 *     walk      reading every record and its operands, a lower bound
 *     verify    slp_verify
 *     dce       _slp_dce alone, reusing its output and arena
 *     simplify  _slp_simplify alone, reusing its output and arena
 *     ctx       slp_compiler_optimize (all passes, in order) with a reused
 *               compiler
 *
 * Each pass gets a column of its own, timed on p as generated, without the
 * cost of allocation.  Pass a seed as the argument for other programs. */

#include <stdlib.h>
#include "profiler.h"
#include "ulong_extras.h"
#include "gr.h"
#include "slp.h"

#define NR_PROGS 32
#define NR_PRESETS 4

/* p evaluates a polynomial of degree about n / 2 at an argument. */
static void
_horner(slp_t p, slong n, flint_rand_t state)
{
    slp_val x, acc;
    slong k;

    slp_fit_length(p, n + 2, n + 2, 0);
    x = slp_scalar(p, SLP_MAIN);
    acc = x;
    for (k = 0; k < n / 2; k++)
    {
        ulong c = n_randtest(state);

        acc = slp_add(p, slp_mul(p, acc, x), slp_const_main(p, &c));
    }
    slp_return2(p, acc, SLP_NONE);
}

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
    static const char * names[] = { "straight", "loop", "mixed", "horner" };
    static const slong sizes[] = { 30, 300, 3000 };
    flint_rand_t state;
    gr_ctx_t ctx;
    slp_compiler_t c;
    slp_arena_struct a;
    slp_t q;
    slong i, j, k;

    flint_rand_init(state);
    if (argc > 1)
        flint_rand_set_seed(state, strtoul(argv[1], NULL, 10), 1);

    gr_ctx_init_limb(ctx);
    slp_compiler_init(c);
    _slp_arena_init(&a);
    slp_init(q, ctx);

    flint_printf("ns per instruction (of the program before passes)\n\n");
    flint_printf("%-9s %6s %8s %9s %9s %9s %9s %9s %7s\n",
            "preset", "size", "ins", "walk", "verify", "dce", "simplify", "ctx", "kept");

    for (i = 0; i < NR_PRESETS; i++)
    {
        for (j = 0; j < 3; j++)
        {
            slp_t p[NR_PROGS];
            slp_randtest_opts_struct o;
            slp_randtest_spec_t spec;
            slong nr_ins = 0, nr_kept = 0, where;
            double tcpu, twalk, tverify, tdce, tsimp, tctx;
            volatile ulong h = 0;

            slp_randtest_spec_init(spec);
            if (i < 3)
            {
                slp_randtest_opts_init(&o, ctx, presets[i]);
                o.nr_ins = sizes[j];
                o.nr_ret = -1;
            }

            for (k = 0; k < NR_PROGS; k++)
            {
                slp_init(p[k], ctx);
                if (i < 3)
                    slp_randtest(p[k], spec, state, &o);
                else
                    _horner(p[k], sizes[j], state);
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
                _slp_arena_reset(&a);
                _slp_reset(q, ctx);
                _slp_dce(q, p[k], &a);
                h += q->nr_ins;
            }
            TIMEIT_STOP_VALUES(tcpu, tdce);

            TIMEIT_START
            for (k = 0; k < NR_PROGS; k++)
            {
                _slp_arena_reset(&a);
                _slp_reset(q, ctx);
                _slp_simplify(q, p[k], &a);
                h += q->nr_ins;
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

    slp_clear(q);
    _slp_arena_clear(&a);
    slp_compiler_clear(c);
    gr_ctx_clear(ctx);
    flint_rand_clear(state);
    return 0;
}

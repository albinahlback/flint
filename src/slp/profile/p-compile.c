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
 *     licm      _slp_licm alone (which _slp_simplify runs), reusing its
 *               arena
 *     lower     _slp_lower_nmod alone, on programs of the same kind over
 *               Z/nZ (n of 62 bits, without INV), and per instruction of
 *               those, reusing its output and arena
 *     ctx       slp_compiler_optimize (all passes, in order) with a reused
 *               compiler
 *
 * Each pass gets a column of its own, timed on p as generated, without the
 * cost of allocation.
 *
 * Then each back end (arm64, then x86-64), on programs that it compiles,
 * in nanoseconds per instruction of the optimised program:
 *
 *     unroll    _slp_unroll alone, on the program from slp_compiler_optimize,
 *               reusing its output and arena
 *     columns   _slp_columns alone, on the program from _slp_unroll (or
 *               slp_compiler_optimize), reusing its output and arena
 *     isel      instruction selection alone, reusing the MIR and arena
 *     mdce      _slp_mir_dce alone, on a copy of the instructions from isel
 *               (the copying included)
 *     fold      the folding of loads of the back end alone (x86-64), on a
 *               copy of the machine IR from mdce (the copying included)
 *     sched     _slp_sched alone, on a copy of the machine IR from fold
 *               (the copying included)
 *     flags     _slp_flags alone, on a copy of the machine IR from sched
 *               (the copying included)
 *     peep      the peephole rewrites of the back end alone (x86-64), on a
 *               copy of the machine IR from flags (the copying included)
 *     live      _slp_live alone, on the machine IR from peep
 *     spill     _slp_spill alone, on a copy of the machine IR from peep and
 *               its live ranges (the copying included)
 *     assign    _slp_assign alone, on a copy of the virtual registers from
 *               spill (the copying included)
 *     emit      emission and the boxed entry, reusing the buffer
 *     code      _slp_code_set, reusing the mapping (on hosts of the target)
 *     compile   slp_compile, end to end, with a reused compiler
 *
 * Then the passes for batches, on programs over the doubles, for arm64 (any
 * host), in nanoseconds per instruction of the program of one instance:
 *
 *     batch     slp_batch alone, for 8 lanes
 *     exists    _slp_exists alone, on the program of one instance (slp_batch
 *               and _slp_widen include it)
 *     guards    _slp_guards alone, on the program from slp_batch, optimised
 *     cut       _slp_cut alone, into pieces of 8, on the program from slp_batch
 *               for 1 lane, a loop over the instances, reusing its output and
 *               arena
 *     widen     _slp_widen alone, on the program from slp_batch, optimised,
 *               reusing its output and arena
 *     split     _slp_split alone, on the program from _slp_widen, optimised,
 *               reusing its output and arena
 *     cost      _slp_cost alone, on the program from _slp_split
 *     plan      slp_plan, which does all of these, and the optimising, for
 *               each number of lanes that it tries
 *
 * wide is the share of batches widened.
 *
 * fail is the share of generated programs not compiled (for needing more
 * stack slots than there may be), mins the machine instructions (after
 * spilling) and bytes the length of the code, per instruction.  Pass a seed as the argument for
 * other programs. */

#include <stdlib.h>
#include <string.h>
#include "profiler.h"
#include "ulong_extras.h"
#include "dfloat.h"
#include "gr.h"
#include "slp.h"
#include "../jit.h"

#define NR_PROGS 32
#define NR_PRESETS 4

/* p evaluates a polynomial of degree about n / 2 at an argument. */
static void
_horner(slp_t p, slong n, flint_rand_t state)
{
    slp_val x, acc;
    slong k;

    /* (the values: x, and a product, a constant and a sum per step) */
    slp_fit_length(p, n + 2, 3 * (n / 2) + 2, 0);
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

/* The table of the passes for batches. */
static void
_batches(flint_rand_t state, slp_compiler_t c)
{
    static const char * names[] = { "straight", "loop", "mixed" };
    static const int presets[] = { SLP_RAND_STRAIGHT, SLP_RAND_LOOP, SLP_RAND_MIXED };
    static const slong sizes[] = { 30, 300 };
    const slp_backend_struct * B = _slp_backend(SLP_ARCH_ARM64);
    slp_target_struct t;
    slp_opts_struct opts = { NULL, 0 };
    slp_arena_struct a;
    uint8_t lanes[SLP_OP_COUNT];
    gr_ctx_t ctx;
    slp_layout_t l;
    slp_t q;
    slong i, j, k;

    memset(&t, 0, sizeof(t));
    t.arch = SLP_ARCH_ARM64;
    opts.target = &t;
    for (k = 0; k < SLP_OP_COUNT; k++)
        lanes[k] = (uint8_t) B->lanes(&t, 64, 0, (slp_op_t) k);
    GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
    GR_MUST_SUCCEED(slp_layout_native(l, SLP_MAIN, ctx, 8));
    _slp_arena_init(&a);
    slp_init(q, ctx);

    flint_printf("\nbatches over the doubles, ns per instruction (of one instance)\n\n");
    flint_printf("%-9s %6s %8s %6s %9s %9s %9s %9s %9s %9s %9s %9s\n", "preset", "size", "ins", "wide",
            "batch", "exists", "guards", "cut", "widen", "split", "cost", "plan");

    for (i = 0; i < 3; i++)
        for (j = 0; j < 2; j++)
        {
            slp_t p[NR_PROGS], b[NR_PROGS], w[NR_PROGS], v[NR_PROGS], m[NR_PROGS];
            slp_plan_t plan[NR_PROGS], fixed[NR_PROGS];
            slp_randtest_opts_struct o;
            slp_randtest_spec_t spec;
            slong nr_ins = 0, nr_wide = 0;
            uint8_t * guard;
            double tcpu, tbatch, texists, tguards, tcut, twiden, tsplit, tcost, tplan;
            volatile double h = 0;

            slp_randtest_spec_init(spec);
            slp_randtest_opts_init(&o, ctx, presets[i]);
            o.nr_ins = sizes[j];
            o.nr_ret = 1;
            o.w_op[SLP_OP_RETURN] = 0;

            for (k = 0; k < NR_PROGS; k++)
            {
                slong g;

                slp_init(p[k], ctx);
                slp_init(b[k], ctx);
                slp_init(w[k], ctx);
                slp_init(v[k], ctx);
                slp_init(m[k], ctx);
                slp_randtest(p[k], spec, state, &o);
                nr_ins += p[k]->nr_ins;

                slp_plan_init(plan[k], p[k], 1);
                slp_plan_init(fixed[k], p[k], 1);
                for (g = 0; g < p[k]->nr_args; g++)
                    if (p[k]->args[g].is_array && p[k]->arrs[p[k]->args[g].idx].type == SLP_MAIN)
                        slp_plan_fix(fixed[k], g, l);
                GR_MUST_SUCCEED(slp_plan(fixed[k], c, p[k], &opts));
                fixed[k]->lanes = 1;
                GR_MUST_SUCCEED(slp_batch(m[k], p[k], fixed[k]));
                /* (if there are no such arrays) */
                fixed[k]->lanes = 8;

                GR_MUST_SUCCEED(slp_batch(q, p[k], fixed[k]));
                slp_compiler_optimize(c, q);
                _slp_reset(q, ctx);
                _slp_arena_reset(&a);
                _slp_dce(b[k], &c->work, &a);
                _slp_arena_reset(&a);
                if (_slp_widen(q, b[k], NULL, 4, 0, &a) != 0)
                {
                    slp_compiler_optimize(c, q);
                    nr_wide++;
                }
                _slp_reset(q, ctx);
                _slp_arena_reset(&a);
                _slp_dce(w[k], &c->work, &a);
                _slp_arena_reset(&a);
                /* (left empty if too many values go around a loop) */
                if (_slp_split(v[k], w[k], lanes, &a) != SLP_SUCCESS)
                    _slp_reset(v[k], ctx);
            }

#define TIME(x, code) \
            TIMEIT_START \
            for (k = 0; k < NR_PROGS; k++) \
            { \
                _slp_arena_reset(&a); \
                _slp_reset(q, ctx); \
                code; \
            } \
            TIMEIT_STOP_VALUES(tcpu, x)

            TIME(tbatch, h += slp_batch(q, p[k], fixed[k]));
            TIME(texists, h += _slp_exists(_slp_arena_alloc(&a, p[k]->nr_ins + 1), p[k], &a));
            TIME(tguards, guard = _slp_arena_alloc(&a, b[k]->nr_ins + 1);
                    _slp_guards(guard, b[k], B->machine(&t), lanes, &a); h += guard[0]);
            TIME(tcut, h += _slp_cut(q, m[k], 8, 4, 0, 0, &a));
            TIME(twiden, h += _slp_widen(q, b[k], NULL, 4, 0, &a));
            TIME(tsplit, h += _slp_split(q, w[k], lanes, &a));
            TIME(tcost, h += _slp_cost(v[k], B->machine(&t), &a));
            TIME(tplan, h += slp_plan(plan[k], c, p[k], &opts));
#undef TIME

            (void) tcpu;
            (void) h;

#define NS(t) (1e9 * (t) / nr_ins)
            flint_printf("%-9s %6wd %8.0f %5.0f%% %9.2f %9.2f %9.2f %9.2f %9.2f %9.2f %9.2f %9.2f\n",
                    names[i], sizes[j], (double) nr_ins / NR_PROGS, 100.0 * nr_wide / NR_PROGS,
                    NS(tbatch), NS(texists), NS(tguards), NS(tcut), NS(twiden), NS(tsplit), NS(tcost), NS(tplan));
#undef NS

            for (k = 0; k < NR_PROGS; k++)
            {
                slp_plan_clear(plan[k]);
                slp_plan_clear(fixed[k]);
                slp_clear(p[k]);
                slp_clear(b[k]);
                slp_clear(w[k]);
                slp_clear(v[k]);
                slp_clear(m[k]);
            }
            slp_randtest_spec_clear(spec);
        }

    slp_clear(q);
    _slp_arena_clear(&a);
    _slp_reset(&c->work, c->limb);
    _slp_reset(&c->tmp, c->limb);
    gr_ctx_clear(ctx);
}

/* The table of the back end for arch. */
static void
_back_end(flint_rand_t state, gr_ctx_t ctx, slp_compiler_t c, slp_arch_t arch)
{
    const slp_backend_struct * B = _slp_backend(arch);
    static const char * names[] = { "straight", "mixed", "horner" };
    static const int presets[] = { SLP_RAND_STRAIGHT, SLP_RAND_MIXED };
    static const slong sizes[] = { 30, 300, 3000 };
    slp_target_struct t;
    slp_opts_struct opts = { NULL, 0 };
    slp_arena_struct a;
    slp_buf_struct b = { NULL, 0, 0 };
    slp_code_t f;
    slong i, j, k;
    int host;

    slp_target_host(&t);
    host = (t.arch == arch);
    t.arch = arch;
    t.features = 0;
    opts.target = &t;

    _slp_arena_init(&a);
    slp_code_init(f);

    flint_printf("\n%s back end, ns per instruction (of the optimised program)\n\n",
            (arch == SLP_ARCH_ARM64) ? "arm64" : "x86-64");
    flint_printf("%-9s %6s %8s %6s %9s %9s %9s %9s %9s %9s %9s %9s %9s %9s %9s %9s %9s %9s %6s %6s\n", "preset", "size",
            "ins", "fail", "unroll", "columns", "isel", "mdce", "fold", "sched", "flags", "peep", "live", "spill", "assign",
            "emit", "code", "compile", "mins", "bytes");

    for (i = 0; i < 3; i++)
    {
        for (j = 0; j < 3; j++)
        {
            slp_t p[NR_PROGS], u[NR_PROGS], w[NR_PROGS];    /* u: before unroll, w: before columns */
            slp_mir_struct m[NR_PROGS];
            slp_vreg_struct * v[NR_PROGS];
            slp_mins_struct * ins[NR_PROGS], * dins[NR_PROGS];
            uint32_t * opnd[NR_PROGS];
            slong nr_isel[NR_PROGS], nr_dce[NR_PROGS], nr_opnd[NR_PROGS], nr_vreg[NR_PROGS];
            slp_mins_struct * sins[NR_PROGS];               /* after sched */
            slong nr_sins[NR_PROGS];
            slp_mins_struct * kins[NR_PROGS];               /* after fold */
            uint32_t * kopnd[NR_PROGS];
            slp_vreg_struct * kv[NR_PROGS];
            slong nr_kins[NR_PROGS], nr_kopnd[NR_PROGS], nr_kvreg[NR_PROGS];
            slp_mins_struct * fins[NR_PROGS];               /* after peep */
            uint32_t * fopnd[NR_PROGS];
            slp_mins_struct * gins[NR_PROGS];               /* after flags */
            uint32_t * gopnd[NR_PROGS];
            slp_vreg_struct * gv[NR_PROGS];
            slong nr_gins[NR_PROGS], nr_gopnd[NR_PROGS], nr_gvreg[NR_PROGS];
            slp_vreg_struct * fv[NR_PROGS];
            slong nr_fins[NR_PROGS], nr_fopnd[NR_PROGS], nr_fvreg[NR_PROGS];
            slp_vreg_struct * v2[NR_PROGS];                 /* after spill */
            slong * ls[NR_PROGS], * le[NR_PROGS];           /* live ranges after mdce */
            slong * l2s[NR_PROGS], * l2e[NR_PROGS];         /* and after spill */
            slong nr_vreg2[NR_PROGS];
            slp_live_struct L;
            slp_randtest_opts_struct o;
            slp_randtest_spec_t spec;
            slong nr = 0, tries = 0, nr_ins = 0, nr_mins = 0, nr_bytes = 0;
            double tcpu, tunroll, tcolumns, tisel, tdce, tflags, tfold = 0, tsched, tpeep = 0, tlive, tspill, tassign, temit, tcode = 0, tcompile;
            volatile ulong h = 0;

            slp_randtest_spec_init(spec);
            slp_randtest_opts_init(&o, ctx, presets[FLINT_MIN(i, 1)]);
            o.nr_ins = sizes[j];
            o.nr_ret = -1;
            o.w_op[SLP_OP_INV] = 0;
            o.w_op[SLP_OP_UDIVREM_2BY1] = 0;

            /* NR_PROGS programs that compile, optimised, and their MIR */
            while (nr < NR_PROGS)
            {
                slp_t r;

                slp_init(r, ctx);
                if (i < 2)
                    slp_randtest(r, spec, state, &o);
                else
                    _horner(r, sizes[j], state);
                tries++;

                if (slp_compile(f, c, r, &opts) == SLP_SUCCESS)
                {
                    slp_init(p[nr], ctx);
                    slp_init(u[nr], ctx);
                    slp_init(w[nr], ctx);
                    _slp_arena_reset(&a);
                    _slp_dce(p[nr], &c->work, &a);
                    nr_ins += p[nr]->nr_ins;
                    nr_bytes += c->code.len;
                    slp_compiler_optimize(c, r);
                    _slp_arena_reset(&a);
                    _slp_dce(u[nr], &c->work, &a);
                    _slp_arena_reset(&a);
                    _slp_reset(&c->tmp, ctx);
                    if (_slp_unroll(&c->tmp, u[nr], 1, 4, 0, 0, &a) != 0)
                        _slp_dce(w[nr], &c->tmp, &a);
                    else
                        _slp_dce(w[nr], u[nr], &a);

                    _slp_mir_init(&m[nr]);
                    _slp_mir_reset(&m[nr], arch);
                    _slp_arena_reset(&a);
                    B->isel(&m[nr], p[nr], &t, &a);
                    nr_isel[nr] = m[nr].nr_ins;
                    ins[nr] = flint_malloc(FLINT_MAX(m[nr].nr_ins, 1) * sizeof(slp_mins_struct));
                    memcpy(ins[nr], m[nr].ins, m[nr].nr_ins * sizeof(slp_mins_struct));
                    _slp_arena_reset(&a);
                    _slp_mir_dce(&m[nr], &a);
                    nr_dce[nr] = m[nr].nr_ins;
                    dins[nr] = flint_malloc(FLINT_MAX(m[nr].nr_ins, 1) * sizeof(slp_mins_struct));
                    memcpy(dins[nr], m[nr].ins, m[nr].nr_ins * sizeof(slp_mins_struct));
                    nr_opnd[nr] = m[nr].nr_opnd;
                    opnd[nr] = flint_malloc(FLINT_MAX(m[nr].nr_opnd, 1) * sizeof(uint32_t));
                    memcpy(opnd[nr], m[nr].opnd, m[nr].nr_opnd * sizeof(uint32_t));
                    nr_vreg[nr] = m[nr].nr_vreg;
                    v[nr] = flint_malloc(FLINT_MAX(m[nr].nr_vreg, 1) * sizeof(slp_vreg_struct));
                    memcpy(v[nr], m[nr].vreg, m[nr].nr_vreg * sizeof(slp_vreg_struct));

                    if (B->fold != NULL)
                    {
                        _slp_arena_reset(&a);
                        B->fold(&m[nr], &a);
                    }
                    nr_kins[nr] = m[nr].nr_ins;
                    kins[nr] = flint_malloc(FLINT_MAX(m[nr].nr_ins, 1) * sizeof(slp_mins_struct));
                    memcpy(kins[nr], m[nr].ins, m[nr].nr_ins * sizeof(slp_mins_struct));
                    nr_kopnd[nr] = m[nr].nr_opnd;
                    kopnd[nr] = flint_malloc(FLINT_MAX(m[nr].nr_opnd, 1) * sizeof(uint32_t));
                    memcpy(kopnd[nr], m[nr].opnd, m[nr].nr_opnd * sizeof(uint32_t));
                    nr_kvreg[nr] = m[nr].nr_vreg;
                    kv[nr] = flint_malloc(FLINT_MAX(m[nr].nr_vreg, 1) * sizeof(slp_vreg_struct));
                    memcpy(kv[nr], m[nr].vreg, m[nr].nr_vreg * sizeof(slp_vreg_struct));

                    /* (sched only reorders the instructions) */
                    _slp_arena_reset(&a);
                    _slp_sched(&m[nr], &a);
                    nr_sins[nr] = m[nr].nr_ins;
                    sins[nr] = flint_malloc(FLINT_MAX(m[nr].nr_ins, 1) * sizeof(slp_mins_struct));
                    memcpy(sins[nr], m[nr].ins, m[nr].nr_ins * sizeof(slp_mins_struct));

                    _slp_arena_reset(&a);
                    _slp_flags(&m[nr], &a);
                    nr_gins[nr] = m[nr].nr_ins;
                    nr_gopnd[nr] = m[nr].nr_opnd;
                    nr_gvreg[nr] = m[nr].nr_vreg;
                    gins[nr] = flint_malloc(FLINT_MAX(m[nr].nr_ins, 1) * sizeof(slp_mins_struct));
                    memcpy(gins[nr], m[nr].ins, m[nr].nr_ins * sizeof(slp_mins_struct));
                    gopnd[nr] = flint_malloc(FLINT_MAX(m[nr].nr_opnd, 1) * sizeof(uint32_t));
                    memcpy(gopnd[nr], m[nr].opnd, m[nr].nr_opnd * sizeof(uint32_t));
                    gv[nr] = flint_malloc(FLINT_MAX(m[nr].nr_vreg, 1) * sizeof(slp_vreg_struct));
                    memcpy(gv[nr], m[nr].vreg, m[nr].nr_vreg * sizeof(slp_vreg_struct));
                    if (B->peep != NULL)
                    {
                        _slp_arena_reset(&a);
                        B->peep(&m[nr], &a);
                    }
                    nr_fins[nr] = m[nr].nr_ins;
                    nr_fopnd[nr] = m[nr].nr_opnd;
                    nr_fvreg[nr] = m[nr].nr_vreg;
                    fins[nr] = flint_malloc(FLINT_MAX(m[nr].nr_ins, 1) * sizeof(slp_mins_struct));
                    memcpy(fins[nr], m[nr].ins, m[nr].nr_ins * sizeof(slp_mins_struct));
                    fopnd[nr] = flint_malloc(FLINT_MAX(m[nr].nr_opnd, 1) * sizeof(uint32_t));
                    memcpy(fopnd[nr], m[nr].opnd, m[nr].nr_opnd * sizeof(uint32_t));
                    fv[nr] = flint_malloc(FLINT_MAX(m[nr].nr_vreg, 1) * sizeof(slp_vreg_struct));
                    memcpy(fv[nr], m[nr].vreg, m[nr].nr_vreg * sizeof(slp_vreg_struct));

                    _slp_arena_reset(&a);
                    _slp_live(&L, &m[nr], &a);
                    ls[nr] = flint_malloc(FLINT_MAX(nr_fvreg[nr], 1) * sizeof(slong));
                    le[nr] = flint_malloc(FLINT_MAX(nr_fvreg[nr], 1) * sizeof(slong));
                    memcpy(ls[nr], L.start, nr_fvreg[nr] * sizeof(slong));
                    memcpy(le[nr], L.end, nr_fvreg[nr] * sizeof(slong));
                    _slp_spill(&m[nr], &L, &a);
                    nr_mins += m[nr].nr_ins;
                    nr_vreg2[nr] = m[nr].nr_vreg;
                    v2[nr] = flint_malloc(FLINT_MAX(m[nr].nr_vreg, 1) * sizeof(slp_vreg_struct));
                    memcpy(v2[nr], m[nr].vreg, m[nr].nr_vreg * sizeof(slp_vreg_struct));
                    l2s[nr] = flint_malloc(FLINT_MAX(m[nr].nr_vreg, 1) * sizeof(slong));
                    l2e[nr] = flint_malloc(FLINT_MAX(m[nr].nr_vreg, 1) * sizeof(slong));
                    memcpy(l2s[nr], L.start, m[nr].nr_vreg * sizeof(slong));
                    memcpy(l2e[nr], L.end, m[nr].nr_vreg * sizeof(slong));
                    nr++;
                }

                slp_clear(r);
            }

            TIMEIT_START
            for (k = 0; k < NR_PROGS; k++)
            {
                _slp_arena_reset(&a);
                _slp_reset(&c->tmp, ctx);
                h += _slp_unroll(&c->tmp, u[k], 1, 4, 0, 0, &a);
            }
            TIMEIT_STOP_VALUES(tcpu, tunroll);

            TIMEIT_START
            for (k = 0; k < NR_PROGS; k++)
            {
                _slp_arena_reset(&a);
                _slp_reset(&c->tmp, ctx);
                h += _slp_columns(&c->tmp, w[k], 1, &a);
            }
            TIMEIT_STOP_VALUES(tcpu, tcolumns);

            TIMEIT_START
            for (k = 0; k < NR_PROGS; k++)
            {
                _slp_arena_reset(&a);
                _slp_mir_reset(&c->mir, arch);
                h += B->isel(&c->mir, p[k], &t, &a);
            }
            TIMEIT_STOP_VALUES(tcpu, tisel);

            TIMEIT_START
            for (k = 0; k < NR_PROGS; k++)
            {
                _slp_arena_reset(&a);
                memcpy(m[k].ins, ins[k], nr_isel[k] * sizeof(slp_mins_struct));
                memcpy(m[k].opnd, opnd[k], nr_opnd[k] * sizeof(uint32_t));
                m[k].nr_ins = nr_isel[k];
                m[k].nr_opnd = nr_opnd[k];
                _slp_mir_dce(&m[k], &a);
                h += m[k].nr_ins;
            }
            TIMEIT_STOP_VALUES(tcpu, tdce);

            if (B->fold != NULL)
            {
                TIMEIT_START
                for (k = 0; k < NR_PROGS; k++)
                {
                    _slp_arena_reset(&a);
                    memcpy(m[k].ins, dins[k], nr_dce[k] * sizeof(slp_mins_struct));
                    memcpy(m[k].opnd, opnd[k], nr_opnd[k] * sizeof(uint32_t));
                    memcpy(m[k].vreg, v[k], nr_vreg[k] * sizeof(slp_vreg_struct));
                    m[k].nr_ins = nr_dce[k];
                    m[k].nr_opnd = nr_opnd[k];
                    m[k].nr_vreg = nr_vreg[k];
                    B->fold(&m[k], &a);
                    h += m[k].nr_ins;
                }
                TIMEIT_STOP_VALUES(tcpu, tfold);
            }

            TIMEIT_START
            for (k = 0; k < NR_PROGS; k++)
            {
                _slp_arena_reset(&a);
                memcpy(m[k].ins, kins[k], nr_kins[k] * sizeof(slp_mins_struct));
                memcpy(m[k].opnd, kopnd[k], nr_kopnd[k] * sizeof(uint32_t));
                memcpy(m[k].vreg, kv[k], nr_kvreg[k] * sizeof(slp_vreg_struct));
                m[k].nr_ins = nr_kins[k];
                m[k].nr_opnd = nr_kopnd[k];
                m[k].nr_vreg = nr_kvreg[k];
                _slp_sched(&m[k], &a);
                h += m[k].nr_ins;
            }
            TIMEIT_STOP_VALUES(tcpu, tsched);

            TIMEIT_START
            for (k = 0; k < NR_PROGS; k++)
            {
                _slp_arena_reset(&a);
                memcpy(m[k].ins, sins[k], nr_sins[k] * sizeof(slp_mins_struct));
                memcpy(m[k].opnd, kopnd[k], nr_kopnd[k] * sizeof(uint32_t));
                memcpy(m[k].vreg, kv[k], nr_kvreg[k] * sizeof(slp_vreg_struct));
                m[k].nr_ins = nr_sins[k];
                m[k].nr_opnd = nr_kopnd[k];
                m[k].nr_vreg = nr_kvreg[k];
                h += _slp_flags(&m[k], &a);
            }
            TIMEIT_STOP_VALUES(tcpu, tflags);

            if (B->peep != NULL)
            {
                TIMEIT_START
                for (k = 0; k < NR_PROGS; k++)
                {
                    _slp_arena_reset(&a);
                    memcpy(m[k].ins, gins[k], nr_gins[k] * sizeof(slp_mins_struct));
                    memcpy(m[k].opnd, gopnd[k], nr_gopnd[k] * sizeof(uint32_t));
                    memcpy(m[k].vreg, gv[k], nr_gvreg[k] * sizeof(slp_vreg_struct));
                    m[k].nr_ins = nr_gins[k];
                    m[k].nr_opnd = nr_gopnd[k];
                    m[k].nr_vreg = nr_gvreg[k];
                    B->peep(&m[k], &a);
                    h += m[k].nr_ins;
                }
                TIMEIT_STOP_VALUES(tcpu, tpeep);
            }

            /* (the machine IR from peep, untimed: live only reads) */
            for (k = 0; k < NR_PROGS; k++)
            {
                memcpy(m[k].ins, fins[k], nr_fins[k] * sizeof(slp_mins_struct));
                memcpy(m[k].opnd, fopnd[k], nr_fopnd[k] * sizeof(uint32_t));
                memcpy(m[k].vreg, fv[k], nr_fvreg[k] * sizeof(slp_vreg_struct));
                m[k].nr_ins = nr_fins[k];
                m[k].nr_opnd = nr_fopnd[k];
                m[k].nr_vreg = nr_fvreg[k];
            }

            TIMEIT_START
            for (k = 0; k < NR_PROGS; k++)
            {
                _slp_arena_reset(&a);
                _slp_live(&L, &m[k], &a);
                h += (ulong) (L.start != NULL);
            }
            TIMEIT_STOP_VALUES(tcpu, tlive);

            TIMEIT_START
            for (k = 0; k < NR_PROGS; k++)
            {
                _slp_arena_reset(&a);
                memcpy(m[k].ins, fins[k], nr_fins[k] * sizeof(slp_mins_struct));
                memcpy(m[k].opnd, fopnd[k], nr_fopnd[k] * sizeof(uint32_t));
                memcpy(m[k].vreg, fv[k], nr_fvreg[k] * sizeof(slp_vreg_struct));
                m[k].nr_ins = nr_fins[k];
                m[k].nr_opnd = nr_fopnd[k];
                m[k].nr_vreg = nr_fvreg[k];
                m[k].nr_slot = 0;
                L.start = ls[k];
                L.end = le[k];
                h += _slp_spill(&m[k], &L, &a);
            }
            TIMEIT_STOP_VALUES(tcpu, tspill);

            TIMEIT_START
            for (k = 0; k < NR_PROGS; k++)
            {
                _slp_arena_reset(&a);
                memcpy(m[k].vreg, v2[k], nr_vreg2[k] * sizeof(slp_vreg_struct));
                L.start = l2s[k];
                L.end = l2e[k];
                h += _slp_assign(&m[k], &L, &a);
            }
            TIMEIT_STOP_VALUES(tcpu, tassign);

            TIMEIT_START
            for (k = 0; k < NR_PROGS; k++)
            {
                _slp_arena_reset(&a);
                b.len = 0;
                B->emit(&b, &m[k], &a);
                h += B->boxed(&b, p[k], 0);
            }
            TIMEIT_STOP_VALUES(tcpu, temit);

            if (host)
            {
                TIMEIT_START
                for (k = 0; k < NR_PROGS; k++)
                    h += _slp_code_set(f, b.data, b.len, 0);
                TIMEIT_STOP_VALUES(tcpu, tcode);
            }

            TIMEIT_START
            for (k = 0; k < NR_PROGS; k++)
                h += slp_compile(f, c, p[k], &opts);
            TIMEIT_STOP_VALUES(tcpu, tcompile);

            (void) tcpu;
            (void) h;

#define NS(t) (1e9 * (t) / nr_ins)
            flint_printf("%-9s %6wd %8.0f %5.0f%% %9.2f %9.2f %9.2f %9.2f ", names[i], sizes[j],
                    (double) nr_ins / NR_PROGS, 100.0 * (tries - NR_PROGS) / tries,
                    NS(tunroll), NS(tcolumns), NS(tisel), NS(tdce));
            if (B->fold != NULL)
                flint_printf("%9.2f ", NS(tfold));
            else
                flint_printf("%9s ", "-");
            flint_printf("%9.2f %9.2f ", NS(tsched), NS(tflags));
            if (B->peep != NULL)
                flint_printf("%9.2f ", NS(tpeep));
            else
                flint_printf("%9s ", "-");
            flint_printf("%9.2f %9.2f %9.2f %9.2f ", NS(tlive), NS(tspill), NS(tassign), NS(temit));
            if (host)
                flint_printf("%9.2f ", NS(tcode));
            else
                flint_printf("%9s ", "-");
            flint_printf("%9.2f %6.2f %6.2f\n", NS(tcompile),
                    (double) nr_mins / nr_ins, (double) nr_bytes / nr_ins);
#undef NS

            for (k = 0; k < NR_PROGS; k++)
            {
                slp_clear(p[k]);
                slp_clear(u[k]);
                slp_clear(w[k]);
                _slp_mir_clear(&m[k]);
                flint_free(v[k]);
                flint_free(ins[k]);
                flint_free(dins[k]);
                flint_free(opnd[k]);
                flint_free(fins[k]);
                flint_free(sins[k]);
                flint_free(kins[k]);
                flint_free(kopnd[k]);
                flint_free(kv[k]);
                flint_free(gins[k]);
                flint_free(gopnd[k]);
                flint_free(gv[k]);
                flint_free(fopnd[k]);
                flint_free(fv[k]);
                flint_free(v2[k]);
                flint_free(ls[k]);
                flint_free(le[k]);
                flint_free(l2s[k]);
                flint_free(l2e[k]);
            }
            slp_randtest_spec_clear(spec);
        }
    }

    flint_free(b.data);
    slp_code_clear(f);
    _slp_arena_clear(&a);
}

int
main(int argc, char ** argv)
{
    static const int presets[] = { SLP_RAND_STRAIGHT, SLP_RAND_LOOP, SLP_RAND_MIXED };
    static const char * names[] = { "straight", "loop", "mixed", "horner" };
    static const slong sizes[] = { 30, 300, 3000 };
    flint_rand_t state;
    gr_ctx_t ctx, zn;
    slp_compiler_t c;
    slp_arena_struct a;
    slp_t q;
    slong i, j, k;

    flint_rand_init(state);
    if (argc > 1)
        flint_rand_set_seed(state, strtoul(argv[1], NULL, 10), 1);

    gr_ctx_init_limb(ctx);
    gr_ctx_init_nmod(zn, (UWORD(1) << 62) - 57);
    slp_compiler_init(c);
    _slp_arena_init(&a);
    slp_init(q, ctx);

    flint_printf("ns per instruction (of the program before passes)\n\n");
    flint_printf("%-9s %6s %8s %9s %9s %9s %9s %9s %9s %9s %7s %7s\n",
            "preset", "size", "ins", "walk", "verify", "dce", "simplify", "licm", "lower", "ctx",
            "kept", "moved");

    for (i = 0; i < NR_PRESETS; i++)
    {
        for (j = 0; j < 3; j++)
        {
            slp_t p[NR_PROGS], z[NR_PROGS];
            slp_randtest_opts_struct o;
            slp_randtest_spec_t spec;
            slong nr_ins = 0, nr_zn = 0, nr_kept = 0, nr_moved = 0, where;
            double tcpu, twalk, tverify, tdce, tsimp, tlicm, tlower, tctx;
            slp_licm_struct lh;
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

                slp_init(z[k], zn);
                if (i < 3)
                {
                    slp_randtest_opts_struct oz = o;

                    oz.w_op[SLP_OP_INV] = 0;
                    slp_randtest(z[k], spec, state, &oz);
                }
                else
                    _horner(z[k], sizes[j], state);
                nr_zn += z[k]->nr_ins;

                slp_compiler_optimize(c, p[k]);
                nr_kept += c->work.nr_ins;

                _slp_arena_reset(&a);
                nr_moved += _slp_licm(&lh, p[k], &a);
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
                _slp_simplify(q, p[k], 0, &a);
                h += q->nr_ins;
            }
            TIMEIT_STOP_VALUES(tcpu, tsimp);

            TIMEIT_START
            for (k = 0; k < NR_PROGS; k++)
            {
                _slp_arena_reset(&a);
                h += _slp_licm(&lh, p[k], &a);
            }
            TIMEIT_STOP_VALUES(tcpu, tlicm);

            TIMEIT_START
            for (k = 0; k < NR_PROGS; k++)
            {
                _slp_arena_reset(&a);
                _slp_reset(q, ctx);
                h += _slp_lower_nmod(q, z[k], 0, &a);
            }
            TIMEIT_STOP_VALUES(tcpu, tlower);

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
            flint_printf("%-9s %6wd %8.0f %9.2f %9.2f %9.2f %9.2f %9.2f %9.2f %9.2f %6.0f%% %6.1f%%\n",
                    names[i], sizes[j], (double) nr_ins / NR_PROGS,
                    NS(twalk), NS(tverify), NS(tdce), NS(tsimp), NS(tlicm),
                    1e9 * tlower / nr_zn, NS(tctx),
                    100.0 * nr_kept / nr_ins, 100.0 * nr_moved / nr_ins);
#undef NS

            for (k = 0; k < NR_PROGS; k++)
            {
                slp_clear(p[k]);
                slp_clear(z[k]);
            }
            slp_randtest_spec_clear(spec);
        }
    }

    _back_end(state, ctx, c, SLP_ARCH_ARM64);
    _back_end(state, ctx, c, SLP_ARCH_X86_64);
    _batches(state, c);

    slp_clear(q);
    _slp_arena_clear(&a);
    slp_compiler_clear(c);
    gr_ctx_clear(ctx);
    gr_ctx_clear(zn);
    flint_rand_clear(state);
    return 0;
}

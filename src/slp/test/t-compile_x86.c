/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "test_helpers.h"
#include "ulong_extras.h"
#include "gr.h"
#include "dfloat.h"
#include "slp.h"
#include "../jit.h"

#if defined(__x86_64__) || defined(_M_X64)
# define _CX_RUNS 1
#else
# define _CX_RUNS 0
#endif

typedef void (* _cx_boxed_fn)(uint64_t *, void * const *);

#define _CX_ALL (SLP_X86_POPCNT | SLP_X86_LZCNT | SLP_X86_BMI1 | SLP_X86_BMI2 | SLP_X86_ADX)

/* the features doubles need */
#define _CX_FP (SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA)

/* The target to compile for: x86-64 with the features f. */
static void
_cx_target(slp_target_struct * t, slp_opts_struct * opts, uint64_t f)
{
    t->arch = SLP_ARCH_X86_64;
    t->features = f;
    t->model = SLP_MODEL_GENERIC;
    t->vector_bits = 0;
    opts->target = t;
    opts->fp = 0;
    opts->objective = SLP_OBJECTIVE_DEFAULT;
}

/* Sets spec to any values for the arguments of p, made by hand. */
static void
_cx_spec(slp_randtest_spec_t spec, const slp_t p)
{
    slong k;

    if (spec->alloc_args < p->nr_args)
    {
        spec->args = flint_realloc(spec->args, p->nr_args * sizeof(slp_randtest_arg_struct));
        spec->alloc_args = p->nr_args;
    }
    for (k = 0; k < p->nr_args; k++)
        memset(spec->args + k, 0, sizeof(slp_randtest_arg_struct));
    spec->nr_args = p->nr_args;
    spec->edge = 300;
}

/* Features to compile with: where the code runs, those of the host (half
 * the time), none, or any of them; else any. */
static uint64_t
_cx_features(flint_rand_t state, const slp_target_struct * host)
{
    if (_CX_RUNS)
        return n_randint(state, 2) ? host->features
             : n_randint(state, 2) ? 0 : host->features & n_randlimb(state);
    return n_randint(state, 2) ? _CX_ALL : n_randlimb(state) & _CX_ALL;
}

/* Whether every instruction of the code of c is one the disassembler
 * reads. */
static int
_cx_readable(const slp_compiler_t c)
{
    size_t at = 0;
    char s[128];

    while (at < c->code.len)
    {
        size_t len = _slp_x86_disasm(s, sizeof(s), c->code.data + at, c->code.len - at);

        if (s[0] == '.')
        {
            flint_printf("not an instruction of the encoder at %wu\n", (ulong) at);
            return 0;
        }
        at += len;
    }
    return 1;
}

/* Whether the words ra and rb that p returns are the same: doubles as
 * _slp_float_same (any NaN the same), others as words. */
static int
_cx_ret_same(const slp_t p, const uint64_t * ra, const uint64_t * rb)
{
    slong ix, k;

    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == SLP_OP_RETURN)
        {
            for (k = 0; k < 2; k++)
            {
                slp_val v = p->ins[ix].in[k];

                if (v != SLP_NONE && p->vals[v].type == SLP_MAIN && _slp_ctx_float(p->ctx)
                        ? !_slp_float_same(ra[k], rb[k]) : ra[k] != rb[k])
                    return 0;
            }
            return 1;
        }

    return ra[0] == rb[0] && ra[1] == rb[1];
}

/* Whether the code of f does what slp_run does with p on nr sets of
 * arguments for spec. */
static int
_cx_agrees(const slp_code_t f, const slp_t p, const slp_randtest_spec_t spec,
        flint_rand_t state, slong nr)
{
    slp_randtest_args_t a, b;
    slong i;
    int ok = 1;

    slp_randtest_args_init(a, p);
    slp_randtest_args_init(b, p);

    for (i = 0; i < nr && ok; i++)
    {
        uint64_t ra[2] = { 0, 0 }, rb[2] = { 0, 0 };

        slp_randtest_args_rand(a, p, spec, state);
        slp_randtest_args_set(b, a);

        if (slp_run(ra, p, a->ptr, SLP_RUN_DEBUG) != GR_SUCCESS)
            flint_throw(FLINT_ERROR, "slp_run failed\n");
        ((_cx_boxed_fn) f->boxed)(rb, b->ptr);

        ok = slp_randtest_args_equal(a, b) && _cx_ret_same(p, ra, rb);
        if (!ok)
        {
            flint_printf("arguments:\n");
            slp_randtest_args_print(a);
            flint_printf("\nafter slp_run, returning %wx, %wx:\n", (ulong) ra[0], (ulong) ra[1]);
            slp_randtest_args_print(a);
            flint_printf("\nafter the code, returning %wx, %wx:\n", (ulong) rb[0], (ulong) rb[1]);
            slp_randtest_args_print(b);
            flint_printf("\n");
        }
    }

    slp_randtest_args_clear(a);
    slp_randtest_args_clear(b);
    return ok;
}

/* Compiles p for x86-64 with features f (it must be supported), and checks
 * the code: that it is readable, and where it runs, against slp_run on nr
 * sets of arguments for spec.  Returns 1, or 0 after printing why not. */
static int
_cx_check(slp_compiler_t c, const slp_t p, const slp_randtest_spec_t spec, uint64_t f,
        flint_rand_t state, slong nr)
{
    slp_target_struct t;
    slp_opts_struct opts = { NULL, 0 };
    slp_code_t code;
    int status, ok = 1;

    if ((status = slp_verify(NULL, p)) != SLP_SUCCESS)
    {
        slp_print(p);
        flint_printf("\ninvalid program: %d\n", status);
        return 0;
    }

    /* (tuned for Zen 4 at times: adcx by mulx) */
    _cx_target(&t, &opts, f);
    t.model = n_randint(state, 2) ? SLP_MODEL_ZEN4 : SLP_MODEL_GENERIC;
    slp_code_init(code);
    status = slp_compile(code, c, p, &opts);

    if (status != SLP_SUCCESS)
    {
        flint_printf("status %d\n", status);
        ok = 0;
    }
    else if (!_cx_readable(c))
        ok = 0;
    else if (_CX_RUNS && !_cx_agrees(code, p, spec, state, nr))
        ok = 0;
    else if (!_CX_RUNS && (code->entry != NULL || c->code.len == 0))
    {
        flint_printf("code for another host\n");
        ok = 0;
    }

    if (!ok)
    {
        slp_print(p);
        flint_printf("\nfeatures %wx, model %d, optimised:\n", (ulong) f, (int) t.model);
        slp_print(&c->work);
        flint_printf("\n");
        _slp_mir_print(&c->mir);
        flint_printf("\n");
        if (status == SLP_SUCCESS)
            _slp_code_print(c->code.data, c->code.len, SLP_ARCH_X86_64);
    }

    slp_code_clear(code);
    return ok;
}

/* Compiles p for x86-64 with features f (it must be supported), and checks
 * the code: that it is readable, and where it runs, that it returns what
 * slp_run does with p on the arguments args.  Returns 1, or 0 after
 * printing why not. */
static int
_cx_same(slp_compiler_t c, const slp_t p, void * const * args, uint64_t f)
{
    slp_target_struct t;
    slp_opts_struct opts = { NULL, 0 };
    slp_code_t code;
    uint64_t ra[2] = { 0, 0 }, rb[2] = { 0, 0 };
    int status, ok = 1;

    _cx_target(&t, &opts, f);
    slp_code_init(code);
    status = slp_compile(code, c, p, &opts);
    if (status != SLP_SUCCESS)
    {
        flint_printf("status %d\n", status);
        ok = 0;
    }
    else if (!_cx_readable(c))
        ok = 0;
    else if (_CX_RUNS)
    {
        if (slp_run(ra, p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
            flint_throw(FLINT_ERROR, "slp_run failed\n");
        ((_cx_boxed_fn) code->boxed)(rb, args);
        if (!_cx_ret_same(p, ra, rb))
        {
            flint_printf("returned %wx, %wx, expected %wx, %wx\n", (ulong) rb[0], (ulong) rb[1],
                    (ulong) ra[0], (ulong) ra[1]);
            ok = 0;
        }
    }

    if (!ok)
    {
        slp_print(p);
        flint_printf("\nfeatures %wx\n", (ulong) f);
        if (status == SLP_SUCCESS)
            _slp_code_print(c->code.data, c->code.len, SLP_ARCH_X86_64);
    }

    slp_code_clear(code);
    return ok;
}

/* The copies between two registers in the loops of the code of c: from a label to the
 * last branch back to it.  (Not those to rdx, which mulx reads.) */
static slong
_cx_copies(const slp_compiler_t c)
{
    slp_mir_srcptr m = &c->mir;
    slong ix, jx, end = -1, n = 0, k;

    for (ix = 0; ix < m->nr_ins; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;

        if (x->op == SLP_MIR_LABEL)
            for (jx = ix + 1; jx < m->nr_ins; jx++)
                if ((_slp_mop_info(m, m->ins[jx].op)->flags & SLP_MOP_BRANCH) && m->ins[jx].aux == x->aux)
                    end = FLINT_MAX(end, jx);
        if (ix >= end)
            continue;
        if (x->op == SLP_MIR_COPY)
            for (k = 0; k < x->nr_def; k++)
            {
                int r = m->vreg[m->opnd[x->opnd + k]].reg;

                n += (r != X86_RDX && r != m->vreg[m->opnd[x->opnd + x->nr_def + k]].reg);
            }
    }
    return n;
}

/* A value carried by a loop is added to and so on in its register, whichever operand
 * it is.  Kinds: a product, or an element, and the op. */
static int
_cx_accumulate(slp_compiler_t c, gr_ctx_t ctx, int kind, flint_rand_t state)
{
    static const slp_op_t ops[5] = { SLP_OP_ADD, SLP_OP_XOR, SLP_OP_AND, SLP_OP_OR, SLP_OP_MUL };
    ulong z[20];
    int64_t n = n_randint(state, 21);
    void * args[2] = { z, &n };
    slp_op_t op = ops[kind / 4];
    slp_val nv, s, x, y;
    slp_arr a;
    slp_loop l;
    slp_t p;
    slong k;
    int ok;

    for (k = 0; k < 20; k++)
        z[k] = n_randlimb(state);
    slp_init(p, ctx);
    slp_fit_length(p, 30, 30, 10);
    a = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, a, nv);
    s = slp_const_main(p, (ulong []) { 3 });
    l = slp_loop_begin(p, nv, 0, 1, 1, &s);
    s = slp_loop_carried(l, 0);
    x = slp_load(p, a, l.index, 0);
    if (kind & 1)
        x = slp_mulhi(p, x, slp_const_main(p, (ulong []) { UWORD(0x9e3779b97f4a7c15) }));
    y = (kind & 2) ? x : s;
    x = (kind & 2) ? s : x;
    s = (op == SLP_OP_ADD) ? slp_add(p, y, x) : (op == SLP_OP_XOR) ? slp_xor(p, y, x)
      : (op == SLP_OP_AND) ? slp_and(p, y, x) : (op == SLP_OP_OR) ? slp_or(p, y, x) : slp_mul(p, y, x);
    slp_loop_end(p, l, &s, &s);
    slp_return(p, s);

    ok = _cx_same(c, p, args, SLP_X86_BMI2);
    if (ok && _cx_copies(c) != 0)
    {
        _slp_mir_print(&c->mir);
        flint_printf("%wd copies in the loop\n", _cx_copies(c));
        ok = 0;
    }
    slp_clear(p);
    return ok;
}

/* The same of a sum of three words, that products are added to. */
static int
_cx_accumulate3(slp_compiler_t c, gr_ctx_t ctx, int swap, flint_rand_t state)
{
    ulong z[20];
    int64_t n = n_randint(state, 21);
    void * args[2] = { z, &n };
    slp_val nv, s[3], x[3], cy;
    slp_arr a;
    slp_loop l;
    slp_t p;
    slong k;
    int ok;

    for (k = 0; k < 20; k++)
        z[k] = n_randlimb(state);
    slp_init(p, ctx);
    slp_fit_length(p, 40, 40, 10);
    a = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, a, nv);
    s[0] = s[1] = s[2] = slp_const_main(p, (ulong []) { 0 });
    l = slp_loop_begin(p, nv, 0, 1, 3, s);
    x[1] = slp_load(p, a, l.index, 0);
    slp_mulfull(p, &x[0], &x[1], x[1], x[1]);
    x[2] = slp_const_main(p, (ulong []) { 0 });
    cy = slp_const_carry(p, 0);
    for (k = 0; k < 3; k++)
    {
        s[k] = slp_loop_carried(l, k);
        if (swap >> k & 1)
            slp_adc(p, &s[k], &cy, s[k], x[k], cy);
        else
            slp_adc(p, &s[k], &cy, x[k], s[k], cy);
    }
    slp_loop_end(p, l, s, s);
    slp_return(p, slp_xor(p, slp_xor(p, slp_mul(p, s[0], slp_const_main(p, (ulong []) { 1000003 })), s[1]),
                slp_mul(p, s[2], slp_const_main(p, (ulong []) { 77777 }))));

    ok = _cx_same(c, p, args, SLP_X86_BMI2);
    if (ok && _cx_copies(c) != 0)
    {
        _slp_mir_print(&c->mir);
        flint_printf("%wd copies in the loop\n", _cx_copies(c));
        ok = 0;
    }
    /* (on Zen 4, whose adcs beside a mulx are adcx, those of the third word are adc r, 0
       all the same: three in the copies, and one after) */
    if (ok)
    {
        slp_target_struct t;
        slp_opts_struct opts = { NULL, 0 };
        slp_code_t code;
        slong x = 0, i = 0;

        _cx_target(&t, &opts, SLP_X86_BMI2 | SLP_X86_ADX);
        t.model = SLP_MODEL_ZEN4;
        slp_code_init(code);
        ok = (slp_compile(code, c, p, &opts) == SLP_SUCCESS);
        for (k = 0; ok && k < c->mir.nr_ins; k++)
        {
            x += (c->mir.ins[k].op == X86M_ADCX);
            i += (c->mir.ins[k].op == X86M_ADCI || c->mir.ins[k].op == X86M_ADCSI);
        }
        if (x != 4 || i != 4)
        {
            _slp_mir_print(&c->mir);
            flint_printf("%wd adcx, %wd adc of a constant\n", x, i);
            ok = 0;
        }
        slp_code_clear(code);
    }
    slp_clear(p);
    return ok;
}

/* A sum of two words that carries nothing out, on Zen 4 with ADX: added to by adcx and
 * adox in turns, whose carries stay in the flags. */
static int
_cx_turns(slp_compiler_t c, gr_ctx_t ctx, const slp_target_struct * host, flint_rand_t state)
{
    ulong z[20];
    int64_t n = n_randint(state, 21);
    void * args[2] = { z, &n };
    slp_val nv, s[2], lo, hi, cy;
    slp_target_struct t;
    slp_opts_struct opts = { NULL, 0 };
    slp_code_t code;
    slp_arr a;
    slp_loop l;
    slp_t p;
    slong k, nr[3] = { 0, 0, 0 };
    int ok;

    for (k = 0; k < 20; k++)
        z[k] = n_randtest(state) >> 4;
    slp_init(p, ctx);
    slp_fit_length(p, 40, 40, 10);
    a = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, a, nv);
    s[0] = slp_const_main(p, (ulong []) { UWORD_MAX });
    s[1] = slp_const_main(p, (ulong []) { 5 });
    l = slp_loop_begin(p, nv, 0, 1, 2, s);
    hi = slp_load(p, a, l.index, 0);
    slp_mulfull(p, &lo, &hi, hi, hi);
    slp_adc(p, &s[0], &cy, slp_loop_carried(l, 0), lo, slp_const_carry(p, 0));
    slp_adc(p, &s[1], &cy, slp_loop_carried(l, 1), hi, cy);
    slp_assume(p, slp_not(p, cy));
    slp_loop_end(p, l, s, s);
    slp_return2(p, s[0], s[1]);

    _cx_target(&t, &opts, SLP_X86_BMI2 | SLP_X86_ADX);
    t.model = SLP_MODEL_ZEN4;
    slp_code_init(code);
    ok = (slp_compile(code, c, p, &opts) == SLP_SUCCESS);
    for (k = 0; ok && k < c->mir.nr_ins; k++)
    {
        nr[0] += (c->mir.ins[k].op == X86M_ADCX);
        nr[1] += (c->mir.ins[k].op == X86M_ADOX);
        nr[2] += (c->mir.ins[k].op == X86M_ADDS || c->mir.ins[k].op == X86M_SETCC);
    }
    ok = ok && nr[0] == 4 && nr[1] == 4 && nr[2] == 0;
    if (ok && _CX_RUNS && (host->features & t.features) == t.features)
    {
        uint64_t ra[2], rb[2];

        if (slp_run(ra, p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
            flint_throw(FLINT_ERROR, "slp_run failed\n");
        ((_cx_boxed_fn) code->boxed)(rb, args);
        ok = (ra[0] == rb[0] && ra[1] == rb[1]);
    }
    if (!ok)
    {
        _slp_mir_print(&c->mir);
        flint_printf("%wd adcx, %wd adox, %wd others, n = %wd\n", nr[0], nr[1], nr[2], (slong) n);
    }
    /* (not on Golden Cove, where that is slower) */
    t.model = SLP_MODEL_GOLDEN_COVE;
    ok = ok && (slp_compile(code, c, p, &opts) == SLP_SUCCESS);
    for (k = 0; ok && k < c->mir.nr_ins; k++)
        if (c->mir.ins[k].op == X86M_ADOX)
        {
            flint_printf("adox on Golden Cove\n");
            ok = 0;
        }
    slp_code_clear(code);
    slp_clear(p);
    return ok;
}

/* l + 38 h, for l and h of 4 limbs, with ADX: both halves of each product by mulx, as an imul for
 * the low ones would end the carries of the two chains. */
static int
_cx_small(slp_compiler_t c, gr_ctx_t ctx, const slp_target_struct * host, flint_rand_t state)
{
    ulong z[8], u[5], v[5];
    void * args[2] = { u, z };
    slp_val i0, d, w[5], lo, hi[4], b;
    slp_target_struct t;
    slp_opts_struct opts = { NULL, 0 };
    slp_code_t code;
    slp_arr r, a;
    slp_t p;
    slong k, nr[2] = { 0, 0 };
    int ok;

    for (k = 0; k < 8; k++)
        z[k] = n_randtest(state);
    slp_init(p, ctx);
    slp_fit_length(p, 60, 80, 10);
    r = slp_output(p, SLP_MAIN);
    a = slp_input(p, SLP_MAIN);
    slp_arr_len(p, r, slp_const_z64(p, 5));
    slp_arr_len(p, a, slp_const_z64(p, 8));
    i0 = slp_const_z64(p, 0);
    d = slp_const_main(p, (ulong []) { 38 });
    b = slp_const_carry(p, 0);
    for (k = 0; k < 4; k++)
    {
        slp_mulfull(p, &lo, hi + k, slp_load(p, a, i0, k + 4), d);
        slp_adc(p, w + k, &b, slp_load(p, a, i0, k), lo, b);
    }
    slp_adc(p, w + 4, &b, hi[3], slp_const_main(p, (ulong []) { 0 }), b);
    slp_assume(p, slp_not(p, b));
    b = slp_const_carry(p, 0);
    for (k = 1; k < 5; k++)
        slp_adc(p, w + k, &b, w[k], (k < 4) ? hi[k - 1] : slp_const_main(p, (ulong []) { 0 }), b);
    slp_assume(p, slp_not(p, b));
    for (k = 0; k < 5; k++)
        slp_store(p, r, i0, k, w[k]);
    slp_return(p, SLP_NONE);

    _cx_target(&t, &opts, SLP_X86_BMI2 | SLP_X86_ADX);
    slp_code_init(code);
    ok = (slp_compile(code, c, p, &opts) == SLP_SUCCESS);
    for (k = 0; ok && k < c->mir.nr_ins; k++)
    {
        nr[0] += (c->mir.ins[k].op == X86M_IMUL || c->mir.ins[k].op == X86M_IMULI
                || c->mir.ins[k].op == X86M_SETCC);
        nr[1] += (c->mir.ins[k].op == X86M_ADOX);
    }
    ok = ok && nr[0] == 0 && nr[1] >= 3;
    if (ok && _CX_RUNS && (host->features & t.features) == t.features)
    {
        v[4] = mpn_mul_1(v, z + 4, 4, 38);
        v[4] += mpn_add_n(v, v, z, 4);
        ((_cx_boxed_fn) code->boxed)(NULL, args);
        for (k = 0; k < 5; k++)
            ok = ok && (u[k] == v[k]);
    }
    if (!ok)
    {
        _slp_mir_print(&c->mir);
        flint_printf("%wd imul and setcc, %wd adox\n", nr[0], nr[1]);
    }
    slp_code_clear(code);
    slp_clear(p);
    return ok;
}

/* Loops of a few ops on carried values, elements and each other, the next values being
 * any of these: carried values are read after what is made of them, passed around, or
 * made by several ops one after the other. */
static int
_cx_carried(slp_compiler_t c, gr_ctx_t ctx, uint64_t f, flint_rand_t state)
{
    ulong z[40];
    int64_t n = n_randint(state, 12);
    void * args[2] = { z, &n };
    slong k, nr = 1 + n_randint(state, 3), nr_v = 0, nr_op = 1 + n_randint(state, 6);
    slp_val nv, s[3], v[16];
    slp_arr a;
    slp_loop l;
    slp_t p;
    int ok;

    for (k = 0; k < 40; k++)
        z[k] = n_randlimb(state);
    slp_init(p, ctx);
    slp_fit_length(p, 60, 60, 20);
    a = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, a, slp_const_z64(p, 40));
    for (k = 0; k < nr; k++)
        s[k] = slp_load(p, a, slp_const_z64(p, 30 + k), 0);
    l = slp_loop_begin(p, nv, 0, 1, nr, s);
    for (k = 0; k < nr; k++)
        v[nr_v++] = slp_loop_carried(l, k);
    v[nr_v++] = slp_load(p, a, l.index, 0);
    for (k = 0; k < nr_op; k++)
    {
        slp_val x = v[n_randint(state, nr_v)], y = v[n_randint(state, nr_v)];

        switch (n_randint(state, 6))
        {
            case 0: x = slp_add(p, x, y); break;
            case 1: x = slp_xor(p, x, y); break;
            case 2: x = slp_mul(p, x, y); break;
            case 3: x = slp_sub(p, x, y); break;
            case 4: x = slp_mulhi(p, x, y); break;
            default:
            {
                slp_val cy;

                slp_adc(p, &x, &cy, x, y, slp_const_carry(p, 0));
                v[nr_v++] = x;
                slp_adc(p, &x, &cy, v[n_randint(state, nr_v)], v[n_randint(state, nr_v)], cy);
                break;
            }
        }
        v[nr_v++] = x;
    }
    for (k = 0; k < nr; k++)
        s[k] = v[n_randint(state, 4) ? nr_v - 1 - n_randint(state, FLINT_MIN(nr_v, 3)) : n_randint(state, nr_v)];
    slp_loop_end(p, l, s, s);
    for (k = 1; k < nr; k++)
        s[0] = slp_add(p, slp_mul(p, s[0], slp_const_main(p, (ulong []) { 1000003 })), s[k]);
    slp_return(p, s[0]);
    ok = _cx_same(c, p, args, f);
    slp_clear(p);
    return ok;
}

TEST_FUNCTION_START(slp_compile_x86, state)
{
    slp_compiler_t c;
    slp_target_t host;
    gr_ctx_t limb, uint[3];
    slong iter, k, nr_compiled = 0, nr_uint = 0;

    slp_compiler_init(c);
    slp_target_host(host);
    gr_ctx_init_limb(limb);
    gr_ctx_init_uint(uint[0], 8);
    gr_ctx_init_uint(uint[1], 16);
    gr_ctx_init_uint(uint[2], 32);

    /* random programs of every preset, over limbs of 64 bits, or of 8, 16
       or 32, large ones needing spills (a few may need more stack slots
       than there may be) */
    for (iter = 0; iter < 300 * flint_test_multiplier(); iter++)
    {
        int preset = (int) n_randint(state, SLP_RAND_MIXED + 1);
        gr_ctx_struct * ctx = n_randint(state, 2) ? limb : uint[n_randint(state, 3)];
        slp_randtest_opts_struct o;
        slp_randtest_spec_t spec;
        slp_target_struct t;
        slp_opts_struct opts = { NULL, 0 };
        slp_code_t f;
        slp_t p;
        int status;

        slp_randtest_opts_init(&o, ctx, preset);
        o.nr_ins = 1 + n_randint(state, n_randint(state, 8) ? 80 : 600);
        o.nr_ret = (int) n_randint(state, 4) - 1;
        o.nr_scalars = n_randint(state, 12);
        o.nr_funcs = n_randint(state, 2) ? 0 : 1 + n_randint(state, 3);
        o.edge = n_randint(state, 1001);
        o.locality = n_randint(state, 1001);

        slp_init(p, ctx);
        slp_randtest_spec_init(spec);
        slp_randtest(p, spec, state, &o);

        _cx_target(&t, &opts, 0);
        slp_code_init(f);
        status = slp_compile(f, c, p, &opts);
        slp_code_clear(f);

        if (status == SLP_SUCCESS)
        {
            nr_compiled++;
            nr_uint += (ctx != limb);
            if (!_cx_check(c, p, spec, _cx_features(state, host), state, 4))
                TEST_FUNCTION_FAIL("random program, preset %d, limbs of %d bits\n", preset,
                        8 * (int) ctx->sizeof_elem);
        }
        else if (status != SLP_ERR_UNSUPPORTED)
        {
            slp_print(p);
            TEST_FUNCTION_FAIL("status %d, preset %d\n", status, preset);
        }

        slp_clear(p);
        slp_randtest_spec_clear(spec);
    }

    if (nr_compiled < 280 * flint_test_multiplier() || nr_uint < 100 * flint_test_multiplier())
        TEST_FUNCTION_FAIL("only %wd programs compiled, %wd over narrow limbs\n", nr_compiled, nr_uint);

    /* random programs of every preset over doubles and floats, with AVX2
       and FMA (where the code runs, if the host has them) */
    if (!_CX_RUNS || (host->features & _CX_FP) == _CX_FP)
    {
        gr_ctx_t dbl, flt;
        slong nr_flt = 0;

        GR_MUST_SUCCEED(gr_ctx_init_dfloat(dbl, 1, 0));
        gr_ctx_init_ffloat(flt);
        nr_compiled = 0;
        for (iter = 0; iter < 300 * flint_test_multiplier(); iter++)
        {
            int preset = (int) n_randint(state, SLP_RAND_MIXED + 1), single = n_randint(state, 2);
            gr_ctx_struct * ctx = single ? flt : dbl;
            slp_randtest_opts_struct o;
            slp_randtest_spec_t spec;
            slp_target_struct t;
            slp_opts_struct opts = { NULL, 0 };
            slp_code_t f;
            slp_t p;
            int status;

            slp_randtest_opts_init(&o, ctx, preset);
            o.nr_ins = 1 + n_randint(state, n_randint(state, 8) ? 80 : 400);
            o.nr_ret = (int) n_randint(state, 4) - 1;
            o.nr_scalars = n_randint(state, 12);
            o.nr_funcs = n_randint(state, 2) ? 0 : 1 + n_randint(state, 3);
            o.edge = n_randint(state, 1001);
            o.locality = n_randint(state, 1001);
            o.w_op[SLP_OP_UDIVREM_2BY1] = 0;

            slp_init(p, ctx);
            slp_randtest_spec_init(spec);
            slp_randtest(p, spec, state, &o);

            _cx_target(&t, &opts, _CX_FP);
            slp_code_init(f);
            status = slp_compile(f, c, p, &opts);
            slp_code_clear(f);

            if (status == SLP_SUCCESS)
            {
                /* (where the code runs, with AVX-512 if the host has it) */
                uint64_t f = _cx_features(state, host) | _CX_FP;

                if (!_CX_RUNS && n_randint(state, 2))
                    f |= SLP_X86_EVEX;
                nr_compiled++;
                nr_flt += single;
                if (!_cx_check(c, p, spec, f, state, 4))
                    TEST_FUNCTION_FAIL("random program over %s, preset %d\n",
                            single ? "floats" : "doubles", preset);
            }
            else if (status != SLP_ERR_UNSUPPORTED)
            {
                slp_print(p);
                TEST_FUNCTION_FAIL("status %d, preset %d, over %s\n", status, preset,
                        single ? "floats" : "doubles");
            }

            slp_clear(p);
            slp_randtest_spec_clear(spec);
        }

        if (nr_compiled < 250 * flint_test_multiplier() || nr_flt < 100 * flint_test_multiplier())
            TEST_FUNCTION_FAIL("only %wd programs over doubles and floats compiled, %wd over floats\n",
                    nr_compiled, nr_flt);

        /* (c may hold a program over one of them) */
        slp_compiler_clear(c);
        slp_compiler_init(c);
        gr_ctx_clear(dbl);
        gr_ctx_clear(flt);
    }

    /* each op on few values (so constants, flags and pinned registers
       meet), with many arguments (from 6 on on the stack), over limbs of
       64 bits, or of 8, 16 or 32 */
    for (iter = 0; iter < 300 * flint_test_multiplier(); iter++)
    {
        gr_ctx_struct * ctx = n_randint(state, 3) ? limb : uint[n_randint(state, 3)];
        slp_randtest_opts_struct o;
        slp_randtest_spec_t spec;
        slp_t p;

        slp_randtest_opts_init(&o, ctx, SLP_RAND_STRAIGHT);
        o.nr_ins = 1 + n_randint(state, 12);
        o.nr_ret = (int) n_randint(state, 4) - 1;
        o.nr_scalars = n_randint(state, 12);
        o.nr_arrays = n_randint(state, 4);
        o.edge = n_randint(state, 1001);
        o.locality = 1000;
        if (n_randint(state, 2))
        {
            /* mostly one op */
            int op = SLP_OP_LOAD + n_randint(state, SLP_OP_POPCNT + 1 - SLP_OP_LOAD);

            o.w_op[op] = 10000;
        }

        slp_init(p, ctx);
        slp_randtest_spec_init(spec);
        slp_randtest(p, spec, state, &o);

        if (!_cx_check(c, p, spec, _cx_features(state, host), state, 8))
            TEST_FUNCTION_FAIL("small program, limbs of %d bits\n", 8 * (int) ctx->sizeof_elem);

        slp_clear(p);
        slp_randtest_spec_clear(spec);
    }

    /* shifts and rotations of limbs of each width, of values with their
       top and bottom bits set, by counts about the width and 64, constant
       or passed, with and without BMI2 */
    for (k = 0; k < 8; k++)
    {
        static const uint64_t cnt[] = { 0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65,
            127, 128, UINT64_C(0x100000001), UINT64_C(0x7fffffffffffffff) };
        gr_ctx_struct * ctx = (k % 4 < 3) ? uint[k % 4] : limb;
        uint64_t mask = (k % 4 < 3) ? (UINT64_C(1) << (8 << (k % 4))) - 1 : UINT64_MAX;
        uint64_t f = (k < 4) ? 0 : _CX_RUNS ? host->features : _CX_ALL;
        slong j;
        int op, var;

        for (op = 0; op < 4; op++)
            for (j = 0; j < (slong) (sizeof(cnt) / sizeof(cnt[0])); j++)
                for (var = 0; var < 2; var++)
                {
                    uint64_t va = (UINT64_C(0x8123456789abcdef) & mask) | (mask ^ (mask >> 1)) | 1;
                    uint64_t vn = cnt[j];
                    void * args[2];
                    slp_val x, n, r;
                    slp_t p;

                    slp_init(p, ctx);
                    slp_fit_length(p, 8, 8, 0);
                    x = slp_scalar(p, SLP_MAIN);
                    n = var ? slp_scalar(p, SLP_Z64) : slp_const_z64(p, (int64_t) vn);
                    r = (op == 0) ? slp_mul_2exp(p, x, n) : (op == 1) ? slp_div_2exp(p, x, n)
                      : (op == 2) ? slp_rotl(p, x, n) : slp_rotr(p, x, n);
                    slp_return(p, r);
                    args[0] = &va;
                    args[1] = &vn;

                    if (!_cx_same(c, p, args, f))
                        TEST_FUNCTION_FAIL("op %d by %wu, %s, limbs of %d bits\n", op, (ulong) vn,
                                var ? "passed" : "constant", 8 * (int) ctx->sizeof_elem);
                    slp_clear(p);
                }
    }

    /* a loop carrying a carry in CF (into SBB) and one in OF (into ADC,
       with ADX), starting as constants, which are made in the flags (the
       one in CF writing CF alone, after the other), over limbs of each
       width */
    for (k = 0; k < 16; k++)
    {
        gr_ctx_struct * ctx = (k % 4 < 3) ? uint[k % 4] : limb;
        uint64_t mask = (k % 4 < 3) ? (UINT64_C(1) << (8 << (k % 4))) - 1 : UINT64_MAX;
        uint64_t va = UINT64_C(0xfedcba9876543210) & mask, vb = UINT64_C(0x8f0e1d2c3b4a5968) & mask;
        uint64_t vn = 3, f = _CX_RUNS ? host->features : _CX_ALL;
        slp_val x, y, init[3], next[3], res[3], sum, co, dif, bo;
        void * args[3];
        slp_loop l;
        slp_t p;

        slp_init(p, ctx);
        slp_fit_length(p, 32, 32, 32);
        x = slp_scalar(p, SLP_MAIN);
        y = slp_scalar(p, SLP_MAIN);
        init[0] = x;
        init[1] = slp_const_carry(p, (k >> 2) & 1);
        init[2] = slp_const_carry(p, (k >> 3) & 1);
        l = slp_loop_begin(p, slp_scalar(p, SLP_Z64), 1, 1, 3, init);
        slp_adc(p, &sum, &co, slp_loop_carried(l, 0), y, slp_loop_carried(l, 2));
        slp_sbb(p, &dif, &bo, sum, y, slp_loop_carried(l, 1));
        next[0] = dif;
        next[1] = bo;
        next[2] = co;
        slp_loop_end(p, l, next, res);
        slp_return2(p, res[0], res[1]);
        args[0] = &va;
        args[1] = &vb;
        args[2] = &vn;

        if (!_cx_same(c, p, args, f))
            TEST_FUNCTION_FAIL("carries in CF and OF from %d, %d, limbs of %d bits\n",
                    (int) ((k >> 2) & 1), (int) ((k >> 3) & 1), 8 * (int) ctx->sizeof_elem);
        slp_clear(p);
    }

    /* returned words moved to rax and rdx in every way: (a, b), (b, a),
       (a, a), each from an add of the arguments (which isel prefers in
       rax and rdx), or an argument itself */
    for (k = 0; k < 18; k++)
    {
        slp_randtest_spec_t spec;
        slp_val x[3], v[2];
        slp_t p;
        slong j;

        slp_init(p, limb);
        slp_fit_length(p, 16, 16, 0);
        slp_randtest_spec_init(spec);
        for (j = 0; j < 3; j++)
            x[j] = slp_scalar(p, SLP_MAIN);
        v[0] = x[k % 3];
        v[1] = x[(k / 3) % 3];
        if (k >= 9)
            v[0] = slp_add(p, v[0], x[2]);
        slp_return2(p, v[0], v[1]);
        _cx_spec(spec, p);

        if (!_cx_check(c, p, spec, 0, state, 8))
            TEST_FUNCTION_FAIL("returned words %wd\n", k);

        slp_clear(p);
        slp_randtest_spec_clear(spec);
    }

    /* an n-limb add of two arguments, with its carry chain kept in the
       flags, and the carry returned */
    for (k = 1; k <= 8; k++)
    {
        slp_randtest_spec_t spec;
        slp_arr A, B, R;
        slp_val cy;
        slp_t p;
        slong j;

        slp_init(p, limb);
        slp_fit_length(p, 64, 64, 0);
        slp_randtest_spec_init(spec);
        R = slp_output(p, SLP_MAIN);
        A = slp_input(p, SLP_MAIN);
        B = slp_input(p, SLP_MAIN);
        for (j = 0; j < 3; j++)
            slp_arr_len(p, j, slp_const_z64(p, k));
        cy = slp_scalar(p, SLP_CARRY);
        for (j = 0; j < k; j++)
        {
            slp_val r, i = slp_const_z64(p, j);

            slp_adc(p, &r, &cy, slp_load(p, A, i, 0), slp_load(p, B, i, 0), cy);
            slp_store(p, R, i, 0, r);
        }
        slp_return(p, cy);
        _cx_spec(spec, p);

        if (!_cx_check(c, p, spec, 0, state, 8))
            TEST_FUNCTION_FAIL("add_n %wd\n", k);
        {
            slong ix, nr_set = 0, nr_bt = 0;

            /* the carry in made once, none moved out */
            for (ix = 0; ix < c->mir.nr_ins; ix++)
            {
                nr_set += (c->mir.ins[ix].op == X86M_SETCC);
                nr_bt += (c->mir.ins[ix].op == X86M_BTI);
            }
            if (nr_set != 1 || nr_bt != 1)
            {
                _slp_mir_print(&c->mir);
                TEST_FUNCTION_FAIL("add_n %wd: %wd setcc, %wd bt\n", k, nr_set, nr_bt);
            }
        }

        slp_clear(p);
        slp_randtest_spec_clear(spec);
    }

    /* an add of two arrays of n limbs (n an argument, from min on) by a
       loop carrying the carry, which stays in the flags in the loops (that
       of the unrolled body and that of the remainder), which reach the
       arrays through pointers; the carry is returned */
    for (k = 0; k < 2; k++)
    {
        slp_randtest_spec_t spec;
        slp_arr A, B, R;
        slp_val n, cy, i, r, res;
        slp_loop l;
        slp_t p;
        slong j, ix, nr_moved = 0;

        slp_init(p, limb);
        slp_fit_length(p, 64, 64, 64);
        slp_randtest_spec_init(spec);
        R = slp_output(p, SLP_MAIN);
        A = slp_input(p, SLP_MAIN);
        B = slp_input(p, SLP_MAIN);
        n = slp_scalar(p, SLP_Z64);
        for (j = 0; j < 3; j++)
            slp_arr_len(p, j, n);
        cy = slp_scalar(p, SLP_CARRY);
        l = slp_loop_begin(p, n, (int32_t) (1 - k), 1, 1, &cy);
        i = slp_loop_index(l);
        {
            slp_val c1 = slp_loop_carried(l, 0);

            slp_adc(p, &r, &c1, slp_load(p, A, i, 0), slp_load(p, B, i, 0), c1);
            slp_store(p, R, i, 0, r);
            slp_loop_end(p, l, &c1, &res);
        }
        slp_return(p, res);
        _cx_spec(spec, p);
        spec->args[3].kind = SLP_RAND_ARG_RANGE;
        spec->args[3].lo = 1 - k;
        spec->args[3].hi = 13;

        if (!_cx_check(c, p, spec, 0, state, 40))
            TEST_FUNCTION_FAIL("add_n loop, min %wd\n", 1 - k);
        for (ix = 0; ix < c->mir.nr_ins; ix++)
        {
            const slp_mins_struct * x = c->mir.ins + ix;
            slong top;

            if (x->op == X86M_LOADX || x->op == X86M_STOREX || x->op == X86M_LEAS)
                nr_moved += 1000;
            if (x->op != X86M_JCC)
                continue;
            for (top = ix - 1; top >= 0 && !(c->mir.ins[top].op == SLP_MIR_LABEL
                                            && c->mir.ins[top].aux == x->aux); top--)
                ;
            for (top++; top > 0 && top < ix; top++)
                nr_moved += (c->mir.ins[top].op == X86M_SETCC || c->mir.ins[top].op == X86M_BTI);
        }
        if (nr_moved != 0)
        {
            _slp_mir_print(&c->mir);
            TEST_FUNCTION_FAIL("add_n loop, min %wd: carry moved in a loop (%wd), or no pointers (%wd)\n",
                    1 - k, nr_moved % 1000, nr_moved / 1000);
        }

        slp_clear(p);
        slp_randtest_spec_clear(spec);
    }

    /* R += A b with two carries carried apart, as mpn_addmul_1 with ADX
       has them (s = lo + h + c1, R[i] = R[i] + s + c2, carrying c1, c2
       and h = hi, which are added up after): with ADX, c1 stays in CF and
       c2 in OF in the loops, which end by lea, jrcxz; the loops run from
       min 0 or 1, and the carries start at 0 or at arguments */
    for (k = 0; k < 4; k++)
    {
        slp_randtest_spec_t spec;
        slp_arr A, R;
        slp_val n, b, zl, init[3], c1, c2, h, lo, hi, s, t, next[3], res[3], u, v, w;
        slp_loop l;
        slp_t p;
        uint64_t f = SLP_X86_ADX | SLP_X86_BMI2;
        slong j, ix, nr_moved = 0, nr_ox = 0, nr_rcx = 0, nr_copies = 0, nr_loads = 0, nr_mulx, loop_copies, loop_loads;

        if (_CX_RUNS && (host->features & f) != f)
            break;

        slp_init(p, limb);
        slp_fit_length(p, 64, 64, 64);
        slp_randtest_spec_init(spec);
        R = slp_inplace(p, SLP_MAIN);
        A = slp_input(p, SLP_MAIN);
        n = slp_scalar(p, SLP_Z64);
        b = slp_scalar(p, SLP_MAIN);
        slp_arr_len(p, R, n);
        slp_arr_len(p, A, n);
        zl = slp_const_main(p, (ulong []) { 0 });
        if (k & 2)
        {
            init[0] = slp_scalar(p, SLP_CARRY);
            init[1] = slp_scalar(p, SLP_CARRY);
        }
        else
            init[0] = init[1] = slp_const_carry(p, 0);
        init[2] = zl;

        l = slp_loop_begin(p, n, (int32_t) (k & 1), 1, 3, init);
        c1 = slp_loop_carried(l, 0);
        c2 = slp_loop_carried(l, 1);
        h = slp_loop_carried(l, 2);
        slp_mulfull(p, &lo, &hi, slp_load(p, A, slp_loop_index(l), 0), b);
        slp_adc(p, &s, &next[0], lo, h, c1);
        slp_adc(p, &t, &next[1], slp_load(p, R, slp_loop_index(l), 0), s, c2);
        slp_store(p, R, slp_loop_index(l), 0, t);
        next[2] = hi;
        slp_loop_end(p, l, next, res);
        slp_adc(p, &u, &v, res[2], zl, res[0]);
        slp_adc(p, &w, &v, u, zl, res[1]);
        slp_return(p, w);
        _cx_spec(spec, p);
        spec->args[2].kind = SLP_RAND_ARG_RANGE;
        spec->args[2].lo = k & 1;
        spec->args[2].hi = 13;

        if (!_cx_check(c, p, spec, f, state, 40))
            TEST_FUNCTION_FAIL("addmul_1 with ADX, case %wd\n", k);
        for (ix = 0; ix < c->mir.nr_ins; ix++)
        {
            const slp_mins_struct * x = c->mir.ins + ix;
            slong top;

            if (x->op != X86M_JRCXNZ)
                continue;
            nr_rcx++;
            for (top = ix - 1; top >= 0 && !(c->mir.ins[top].op == SLP_MIR_LABEL
                                            && c->mir.ins[top].aux == x->aux); top--)
                ;
            for (top++, nr_mulx = loop_copies = loop_loads = 0; top > 0 && top < ix; top++)
            {
                const slp_mins_struct * y = c->mir.ins + top;
                const uint32_t * op = c->mir.opnd + y->opnd;

                nr_moved += (y->op == X86M_SETCC || y->op == X86M_BTI || y->op == X86M_ADDS);
                nr_ox += (y->op == X86M_ADOX || y->op == X86M_ADOXM);
                nr_mulx += (y->op == X86M_MULX || y->op == X86M_MULXM);
                loop_loads += (y->op == X86M_LOAD);
                for (j = 0; y->op == SLP_MIR_COPY && j < y->nr_def; j++)
                    loop_copies += (c->mir.vreg[op[j]].reg != c->mir.vreg[op[y->nr_def + j]].reg);
            }
            if (nr_mulx > 1)
            {
                nr_copies += loop_copies;
                nr_loads += loop_loads;
            }
        }
        /* (with the multiplier kept in rdx, the counter in rcx and the
           adds tied to the carried word made in it, the unrolled loop,
           entered between its copies, copies nothing, and its loads are all
           in the mulx and adox that read them) */
        if (nr_rcx != 1 || nr_ox == 0 || nr_moved != 0 || nr_copies != 0 || nr_loads != 0)
        {
            _slp_mir_print(&c->mir);
            TEST_FUNCTION_FAIL("addmul_1 with ADX, case %wd: %wd loops by jrcxz, %wd adox, %wd carries moved, %wd copies, %wd loads\n",
                    k, nr_rcx, nr_ox, nr_moved, nr_copies, nr_loads);
        }

        /* (and without ADX, BMI2 or either) */
        for (j = 0; j < 3; j++)
            if (!_cx_check(c, p, spec, (j & 1) * SLP_X86_ADX | (j & 2) / 2 * SLP_X86_BMI2, state, 40))
                TEST_FUNCTION_FAIL("addmul_1 with features %wd, case %wd\n", j, k);

        slp_clear(p);
        slp_randtest_spec_clear(spec);
    }

    /* udivrem_2by1, with and without mulx, by the inverse, not div: with
       quotients and remainders at their ends, and divisors about 2^63, 2^64
       and 2^63 + 2^32, where both corrections occur; k & 3 the values
       returned, k & 4 for d and its inverse constants */
    for (k = 0; k < 400 * flint_test_multiplier(); k++)
    {
        ulong top = UWORD(1) << (FLINT_BITS - 1), vd, vq, vr, vhi, vlo, vdinv;
        void * args[4] = { &vhi, &vlo, &vd, &vdinv };
        slp_val hi, lo, d, dinv, q, r;
        slp_t p;
        slong ix;

        switch (n_randint(state, 4))
        {
            case 0: vd = top + n_randint(state, 8); break;
            case 1: vd = -(1 + n_randint(state, 8)); break;
            case 2: vd = top + (UWORD(1) << 32) - 4 + n_randint(state, 8); break;
            default: vd = n_randtest(state) | top; break;
        }
        vq = n_randint(state, 2) ? n_randtest(state) : -(1 + n_randint(state, 8));
        vr = n_randint(state, 2) ? n_randint(state, vd) : n_randint(state, 2) ? vd - 1 : 0;
        umul_ppmm(vhi, vlo, vq, vd);
        add_ssaaaa(vhi, vlo, vhi, vlo, 0, vr);
        vdinv = n_preinvert_limb(vd);

        slp_init(p, limb);
        slp_fit_length(p, 8, 8, 8);
        hi = slp_scalar(p, SLP_MAIN);
        lo = slp_scalar(p, SLP_MAIN);
        d = (k & 4) ? slp_const_main(p, &vd) : slp_scalar(p, SLP_MAIN);
        dinv = (k & 4) ? slp_const_main(p, &vdinv) : slp_scalar(p, SLP_MAIN);
        slp_udivrem_2by1(p, &q, &r, hi, lo, d, dinv);
        if ((k & 3) == 0)
            slp_return(p, q);
        else if ((k & 3) == 1)
            slp_return(p, r);
        else
            slp_return2(p, q, r);

        if (!_cx_same(c, p, args, (k & 8) ? _cx_features(state, host) : 0))
            TEST_FUNCTION_FAIL("udivrem_2by1 of %wx, %wx by %wx, case %wd\n", vhi, vlo, vd, k);
        for (ix = 0; ix < c->mir.nr_ins; ix++)
            if (c->mir.ins[ix].op == X86M_DIV)
                TEST_FUNCTION_FAIL("udivrem_2by1 by div, case %wd\n", k);
        slp_clear(p);
    }

    /* K words loaded from an input, all live at once (loaded in order, used
       in reverse by ops of every kind, each changing the result), are
       loaded again where they are used (into the instruction, as mulx
       [base + imm], or into a temporary, or into the register a copy
       makes), rather than given slots */
    for (k = 0; k < 6 * flint_test_multiplier(); k++)
    {
        slp_randtest_spec_t spec;
        slp_arr x;
        slp_val * v, t, cy, z;
        slp_t p;
        slong j, K = 20 + n_randint(state, 200);

        slp_init(p, limb);
        slp_fit_length(p, 8 * K + 16, 8 * K + 16, 0);
        slp_randtest_spec_init(spec);
        v = flint_malloc(K * sizeof(slp_val));
        x = slp_input(p, SLP_MAIN);
        t = slp_scalar(p, SLP_MAIN);
        slp_arr_len(p, x, slp_const_z64(p, K));
        z = slp_const_main(p, (ulong []) { 0 });
        for (j = 0; j < K; j++)
            v[j] = slp_load(p, x, slp_const_z64(p, 0), (int32_t) j);
        for (j = K - 1; j >= 0; j--)
        {
            switch (n_randint(state, 7))
            {
                case 0: t = slp_add(p, t, v[j]); break;
                case 1: t = slp_xor(p, v[j], t); break;
                case 2: t = slp_sub(p, t, v[j]); break;
                case 3: t = slp_add(p, slp_mul(p, t, v[j]), v[j]); break;
                case 4: t = slp_xor(p, slp_mulhi(p, v[j], t), t); break;
                case 5: t = slp_add(p, slp_mulhi(p, v[j], v[j]), t); break;
                default:
                    slp_adc(p, &t, &cy, t, v[j], slp_const_carry(p, 0));
                    slp_adc(p, &t, &cy, t, z, cy);
                    break;
            }
        }
        slp_return(p, t);
        _cx_spec(spec, p);

        if (!_cx_check(c, p, spec, _cx_features(state, host), state, 4))
            TEST_FUNCTION_FAIL("%wd loads live at once\n", K);
        if (c->mir.nr_slot > K / 8)
        {
            _slp_mir_print(&c->mir);
            TEST_FUNCTION_FAIL("%wd loads live at once: %wd slots\n", K, (slong) c->mir.nr_slot);
        }

        flint_free(v);
        slp_clear(p);
        slp_randtest_spec_clear(spec);
    }

    /* K values made by lea from two arguments (adds of, subtracts of
       immediates), all live at once, used twice (as common subexpressions)
       or in a loop between, with the arguments live to the end: those
       spilled are made again where they are used rather than given slots */
    for (k = 0; k < 6 * flint_test_multiplier(); k++)
    {
        slp_randtest_spec_t spec;
        slp_val x0, x1, * v, t, three, five;
        slp_t p;
        slong j, K = 30 + n_randint(state, 100);
        int loop = k & 1;

        slp_init(p, limb);
        slp_fit_length(p, 8 * K + 32, 8 * K + 32, 8);
        slp_randtest_spec_init(spec);
        v = flint_malloc(K * sizeof(slp_val));
        x0 = slp_scalar(p, SLP_MAIN);
        x1 = slp_scalar(p, SLP_MAIN);
        three = slp_const_main(p, (ulong []) { 3 });
        five = slp_const_main(p, (ulong []) { 5 });
        for (j = 0; j < K; j++)
        {
            slp_val c = slp_const_main(p, (ulong []) { 2 * j + 1 });

            v[j] = (j % 2 == 0) ? slp_add(p, x0, c) : slp_sub(p, x1, c);
        }

        t = slp_mul(p, x0, x1);
        if (loop)
        {
            slp_loop l = slp_loop_begin(p, slp_const_z64(p, 3), 1, 1, 1, &t);
            slp_val u = slp_loop_carried(l, 0);

            for (j = 0; j < K; j++)
                u = slp_xor(p, slp_mul(p, u, three), v[j]);
            slp_loop_end(p, l, &u, &t);
        }
        else
        {
            for (j = 0; j < K; j++)
                t = slp_xor(p, slp_mul(p, t, three), v[j]);
            for (j = K - 1; j >= 0; j--)
                t = slp_add(p, slp_mul(p, t, five), v[j]);
        }
        t = slp_xor(p, t, slp_add(p, x0, slp_mul(p, x1, x1)));
        slp_return(p, t);
        _cx_spec(spec, p);

        if (!_cx_check(c, p, spec, _cx_features(state, host), state, 4))
            TEST_FUNCTION_FAIL("%wd values made again%s\n", K, loop ? " in a loop" : "");
        if (c->mir.nr_slot != 0)
        {
            _slp_mir_print(&c->mir);
            TEST_FUNCTION_FAIL("%wd values made again%s: %wd slots\n", K,
                    loop ? " in a loop" : "", (slong) c->mir.nr_slot);
        }

        flint_free(v);
        slp_clear(p);
        slp_randtest_spec_clear(spec);
    }

    /* loops through pointers that start at a variable element: R[x + i] =
       A[x + i] + 1 for i < n, then R[n + j] = A[n + j] ^ 5 for j < m (where
       the first loop's pointers, which end at x + n, must not be taken for
       the second's) */
    for (k = 0; k < 4; k++)
    {
        slp_randtest_spec_t spec;
        slp_arr A, R;
        slp_val x, n, m1, res;
        slp_loop l;
        slp_t p;

        slp_init(p, limb);
        slp_fit_length(p, 64, 64, 64);
        slp_randtest_spec_init(spec);
        R = slp_output(p, SLP_MAIN);
        A = slp_input(p, SLP_MAIN);
        slp_arr_len(p, R, slp_const_z64(p, 16));
        slp_arr_len(p, A, slp_const_z64(p, 16));
        x = slp_scalar(p, SLP_Z64);
        n = slp_scalar(p, SLP_Z64);
        m1 = slp_scalar(p, SLP_Z64);

        l = slp_loop_begin(p, n, 0, 1, 0, NULL);
        {
            slp_val i = slp_add(p, x, slp_loop_index(l));

            slp_store(p, R, i, 0, slp_add(p, slp_load(p, A, i, 0), slp_const_main(p, (ulong []) { 1 })));
            slp_loop_end(p, l, NULL, NULL);
        }
        l = slp_loop_begin(p, m1, 0, 1, 0, NULL);
        {
            slp_val j = slp_add(p, n, slp_loop_index(l));

            slp_store(p, R, j, 0, slp_xor(p, slp_load(p, A, j, 0), slp_const_main(p, (ulong []) { 5 })));
            slp_loop_end(p, l, NULL, NULL);
        }
        res = slp_load(p, A, slp_const_z64(p, 3), 0);
        slp_return(p, res);
        _cx_spec(spec, p);
        for (res = 2; res < 5; res++)
        {
            spec->args[res].kind = SLP_RAND_ARG_RANGE;
            spec->args[res].lo = 0;
            spec->args[res].hi = 6;
        }

        if (!_cx_check(c, p, spec, 0, state, 40))
            TEST_FUNCTION_FAIL("loops from variable elements\n");

        slp_clear(p);
        slp_randtest_spec_clear(spec);
    }

    /* a value carried through a loop unchanged, by which a two-address op
       multiplies (which must not be made in its register, as nothing makes
       it again): R[i] = x A[i] for i < n, then return x */
    for (k = 0; k < 2; k++)
    {
        slp_randtest_spec_t spec;
        slp_arr A, R;
        slp_val x, n, res;
        slp_loop l;
        slp_t p;

        slp_init(p, limb);
        slp_fit_length(p, 64, 64, 64);
        slp_randtest_spec_init(spec);
        R = slp_output(p, SLP_MAIN);
        A = slp_input(p, SLP_MAIN);
        slp_arr_len(p, R, slp_const_z64(p, 16));
        slp_arr_len(p, A, slp_const_z64(p, 16));
        n = slp_scalar(p, SLP_Z64);
        x = slp_scalar(p, SLP_MAIN);

        l = slp_loop_begin(p, n, (int32_t) k, 1, 1, &x);
        {
            slp_val y = slp_loop_carried(l, 0);

            slp_store(p, R, slp_loop_index(l), 0, slp_mul(p, y, slp_load(p, A, slp_loop_index(l), 0)));
            slp_loop_end(p, l, &y, &res);
        }
        slp_return(p, res);
        _cx_spec(spec, p);
        spec->args[2].kind = SLP_RAND_ARG_RANGE;
        spec->args[2].lo = k;
        spec->args[2].hi = 16;

        if (!_cx_check(c, p, spec, 0, state, 40))
            TEST_FUNCTION_FAIL("loop carrying a value unchanged, case %wd\n", k);

        slp_clear(p);
        slp_randtest_spec_clear(spec);
    }

    /* a zero added to words used once, as the top words of the rows of a
       product: r[j], cy = 0 + hi(A[j] B[j]) + cy, for j < 4, then return
       cy; isel copies and writes the word, which dies there, not the zero,
       which lives on: no copy reads the zero (which, as adcx has no form
       with an immediate, would be a move per row) */
    {
        const slp_backend_struct * BE = _slp_backend(SLP_ARCH_X86_64);
        slp_target_struct t;
        slp_mir_struct m;
        slp_arena_struct a;
        slp_arr A, B, R;
        slp_val cy, z;
        slp_t p;
        slong j, ix, d, nr_zcopy = 0, nr_adc = 0;

        slp_init(p, limb);
        slp_fit_length(p, 64, 64, 0);
        R = slp_output(p, SLP_MAIN);
        A = slp_input(p, SLP_MAIN);
        B = slp_input(p, SLP_MAIN);
        for (j = 0; j < 3; j++)
            slp_arr_len(p, j, slp_const_z64(p, 4));
        cy = slp_scalar(p, SLP_CARRY);
        z = slp_const_main(p, (ulong []) { 0 });
        for (j = 0; j < 4; j++)
        {
            slp_val r, i = slp_const_z64(p, j);

            slp_adc(p, &r, &cy, z, slp_mulhi(p, slp_load(p, A, i, 0), slp_load(p, B, i, 0)), cy);
            slp_store(p, R, i, 0, r);
        }
        slp_return(p, cy);

        slp_target_host(&t);
        t.arch = SLP_ARCH_X86_64;
        t.features = SLP_X86_ADX | SLP_X86_BMI2;
        t.model = SLP_MODEL_GENERIC;
        _slp_mir_init(&m);
        _slp_arena_init(&a);
        _slp_mir_reset(&m, SLP_ARCH_X86_64);
        m.features = t.features;
        m.model = t.model;
        if (BE->isel(&m, p, &t, &a) != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("zero added to words used once: no isel\n");
        for (ix = 0; ix < m.nr_ins; ix++)
        {
            const slp_mins_struct * x = m.ins + ix;

            nr_adc += (x->op == X86M_ADCS);
            if (x->op != SLP_MIR_COPY || x->nr_def != 1)
                continue;
            for (d = 0; d < ix; d++)
                if (m.ins[d].op == X86M_MOVI && m.ins[d].nr_def == 1
                        && m.opnd[m.ins[d].opnd] == m.opnd[x->opnd + 1])
                    nr_zcopy++;
        }
        if (nr_adc != 4 || nr_zcopy != 0)
        {
            _slp_mir_print(&m);
            TEST_FUNCTION_FAIL("zero added to words used once: %wd adc, %wd copies of the zero\n",
                nr_adc, nr_zcopy);
        }

        _slp_arena_clear(&a);
        _slp_mir_clear(&m);
        slp_clear(p);
    }

    /* the rows of a product, as in the first rows of a high product: row i
       multiplies B[i] by A[2 - i], ..., A[3] (the high halves stored); A[3]
       is in more products to come than B[0], but the next product shares
       B[0]: isel keeps B[i] in rdx through row i, copying into rdx once a
       row, not A[j] (copied for nearly each product) */
    {
        const slp_backend_struct * BE = _slp_backend(SLP_ARCH_X86_64);
        slp_target_struct t;
        slp_mir_struct m;
        slp_arena_struct a;
        slp_arr A, B, R;
        slp_val av[4], bv[3];
        slp_t p;
        slong i, j, k = 0, ix, nr_rdx = 0;

        slp_init(p, limb);
        slp_fit_length(p, 64, 64, 0);
        R = slp_output(p, SLP_MAIN);
        A = slp_input(p, SLP_MAIN);
        B = slp_input(p, SLP_MAIN);
        slp_arr_len(p, 0, slp_const_z64(p, 9));
        slp_arr_len(p, 1, slp_const_z64(p, 4));
        slp_arr_len(p, 2, slp_const_z64(p, 4));
        for (j = 0; j < 4; j++)
            av[j] = slp_load(p, A, slp_const_z64(p, j), 0);
        for (i = 0; i < 3; i++)
            bv[i] = slp_load(p, B, slp_const_z64(p, i), 0);
        for (i = 0; i < 3; i++)
            for (j = 2 - i; j < 4; j++)
                slp_store(p, R, slp_const_z64(p, k++), 0, slp_mulhi(p, bv[i], av[j]));
        slp_return(p, SLP_NONE);

        slp_target_host(&t);
        t.arch = SLP_ARCH_X86_64;
        t.features = SLP_X86_ADX | SLP_X86_BMI2;
        t.model = SLP_MODEL_GENERIC;
        _slp_mir_init(&m);
        _slp_arena_init(&a);
        _slp_mir_reset(&m, SLP_ARCH_X86_64);
        m.features = t.features;
        m.model = t.model;
        if (BE->isel(&m, p, &t, &a) != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("rows of a product: no isel\n");
        for (ix = 0; ix < m.nr_ins; ix++)
        {
            const slp_mins_struct * x = m.ins + ix;

            if (x->op == SLP_MIR_COPY && x->nr_def == 1 && m.vreg[m.opnd[x->opnd]].reg == X86_RDX)
                nr_rdx++;
        }
        if (nr_rdx != 3)
        {
            _slp_mir_print(&m);
            TEST_FUNCTION_FAIL("rows of a product: %wd copies into rdx\n", nr_rdx);
        }

        _slp_arena_clear(&a);
        _slp_mir_clear(&m);
        slp_clear(p);
    }

    /* many loads of narrow limbs live at once, so made again where they
       are used: in memory only by ops of their width, not by the ops of 64
       bits that high products and those of 8 and 16 bits are */
    for (iter = 0; iter < 12 * flint_test_multiplier(); iter++)
    {
        gr_ctx_struct * ctx = uint[iter % 3];
        slong K = 24 + n_randint(state, 24), sz = ctx->sizeof_elem;
        ulong in[48];
        void * args[2];
        slp_val v[48], t;
        slp_arr A;
        slp_t p;
        uint8_t x[8] = { 0 };

        for (k = 0; k < 48; k++)
            in[k] = n_randlimb(state);
        for (k = 0; k < sz; k++)
            x[k] = 0xff;
        args[0] = in;
        args[1] = x;

        slp_init(p, ctx);
        slp_fit_length(p, 8 * K, 8 * K, 0);
        A = slp_input(p, SLP_MAIN);
        slp_arr_len(p, A, slp_const_z64(p, K));
        t = slp_scalar(p, SLP_MAIN);
        for (k = 0; k < K; k++)
            v[k] = slp_load(p, A, slp_const_z64(p, k), 0);
        for (k = 0; k < K; k++)
            t = slp_xor(p, slp_mulhi(p, t, v[k]), v[(k + 7) % K]);
        for (k = K - 1; k >= 0; k--)
            t = slp_max(p, slp_sub(p, t, v[k]), slp_mulhi(p, t, v[k]));
        slp_return(p, t);

        if (!_cx_same(c, p, args, _cx_features(state, host)))
            TEST_FUNCTION_FAIL("many loads live at once, limbs of %wd bits\n", 8 * sz);
        slp_clear(p);
    }

    for (k = 0; k < 20; k++)
        if (!_cx_accumulate(c, limb, (int) k, state))
            TEST_FUNCTION_FAIL("carried value and an op, kind %wd\n", k);
    for (k = 0; k < 8; k++)
        if (!_cx_accumulate3(c, limb, (int) k, state))
            TEST_FUNCTION_FAIL("carried sum of three words, %wd\n", k);
    for (k = 0; k < 100; k++)
        if (!_cx_turns(c, limb, host, state))
            TEST_FUNCTION_FAIL("two chains in turns\n");
    for (k = 0; k < 20; k++)
        if (!_cx_small(c, limb, host, state))
            TEST_FUNCTION_FAIL("a product by a small constant, in turns\n");
    for (iter = 0; iter < 3000 * flint_test_multiplier(); iter++)
        if (!_cx_carried(c, limb, _cx_features(state, host), state))
            TEST_FUNCTION_FAIL("ops on carried values\n");

    /* a pointer starting at a variable element, of every size */
    {
        unsigned char x[64 * 8];
        int64_t at = 17;
        void * args[2] = { x, &at };
        slong k;

        for (k = 0; k < 64 * 8; k++)
            x[k] = n_randint(state, 256);
        for (k = 0; k < 4; k++)
        {
            slp_t p;

            slp_init(p, (k < 3) ? uint[k] : limb);
            _compile_from_x(p);
            if (!_cx_same(c, p, args, _cx_features(state, host)))
                TEST_FUNCTION_FAIL("pointer from x\n");
            slp_clear(p);
        }
    }

    slp_compiler_clear(c);
    gr_ctx_clear(limb);
    gr_ctx_clear(uint[0]);
    gr_ctx_clear(uint[1]);
    gr_ctx_clear(uint[2]);

    TEST_FUNCTION_END(state);
}

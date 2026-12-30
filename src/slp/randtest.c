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
#include "ulong_extras.h"
#include "fmpz.h"
#include "gr.h"
#include "slp.h"
#include "jit.h"

/* The generator keeps, for every value, what it may be at run time, given
 * the spec: a range [lo, hi] for Z64, and (over Z) a bound hi on the bits
 * of MAIN values.  Before an op that could be undefined or fail for its
 * operands, it guards them: Z64 operands are masked (AND) or shifted
 * (DIV_2EXP) into a smaller range, divisors are made nonzero (SEL or OR),
 * and so on.  Over the limb ring, finite rings and float rings, MAIN values
 * need no bounds; over a float ring nothing needs a guard but shift
 * counts.  For MAIN values over the limb ring and Z, lo holds facts
 * (MAIN_NZ, MAIN_ODD) that spare guards.
 *
 * Besides ranges, it keeps one relation: lt[v] = s if 0 <= v < s, and
 * le[v] = s if v <= s, for a scalar argument s.  A loop index j has lt[j]
 * = n if its trip count n is an argument.  This lets j (and i - j, in a
 * loop running to i + 1) index arrays of length n, or n + c, without a
 * guard.
 *
 * Loops carry values of four kinds: free ones, kept in a fixed range by
 * guarding what is carried over; accumulators, to which a bounded term is
 * added in every iteration, so that their range follows from the trip
 * count; carries of chains of ADC or SBB (over the limb ring); and values
 * passed through unchanged.  Free values of the same type and range may be
 * permuted or duplicated in what is carried over.
 *
 * Do loops carry the same kinds of values, plus a counter k and possibly
 * a flag.  They repeat while k + 1 < K and some random carry, or while the
 * carried flag, set to that, is true, so that they run at most K or K + 1
 * times; this bound takes the place of the trip count.
 *
 * Outside loops, an arm of an if may end with an early return.  A block
 * ending with an if whose arms both return ends there.
 *
 * Functions are made before what calls them, as programs of their own, with a
 * spec of their arguments, into which a call guards what it passes.  What they
 * may return, the ranges of the operands of all their RETURNs, is then known
 * of the results of calls. */

#define MAIN_NZ  1               /* known to be nonzero */
#define MAIN_ODD 2               /* known to be odd */

#define CONST_PERMILLE 100      /* operands that are new constants */
#define SINK_PERMILLE 750       /* stores and returns of unused values */

#define MAX_RET 6               /* values returned by a function */
#define MAX_WORK 10000          /* instructions run in the calls of a body */

/* Rings *********************************************************************/

#define RING_LIMB   0
#define RING_Z      1
#define RING_FINITE 2
#define RING_FLOAT  3

static int
_ring(gr_ctx_t ctx)
{
    if (ctx->which_ring == GR_CTX_LIMB)
        return RING_LIMB;
    if (ctx->which_ring == GR_CTX_FMPZ)
        return RING_Z;
    if (_slp_ctx_float(ctx))
        return RING_FLOAT;
    if (gr_ctx_is_finite(ctx) == T_TRUE)
        return RING_FINITE;

    flint_throw(FLINT_ERROR, "slp_randtest: unsupported ring\n");
}

/* Whether the generator can emit op on operands of type t over the ring. */
static int
_op_ok(slp_op_t op, int t, int ring, int field, int limb, int flt)
{
    slp_op_info_srcptr info = slp_op_info + op;

    /* (values of one lane only) */
    if (op == SLP_OP_BITS)
        return t == SLP_Z64;
    if (op < SLP_OP_MOVE || op >= SLP_OP_BROADCAST)
        return 0;

    if (t == SLP_MAIN && (info->flags & SLP_OP_LIMB64) && limb != 64)
        return 0;

    if (t == SLP_MAIN && (info->flags & SLP_OP_FLOAT64) && flt != 64)
        return 0;

    if (!(SLP_TYPE_MASK(t) & info->types))
        return 0;

    if (t == SLP_MAIN && ring != RING_FLOAT && (info->flags & SLP_OP_FLOAT_ONLY))
        return 0;

    if (t != SLP_MAIN || ring == RING_LIMB)
        return 1;

    if (ring == RING_FLOAT)
        return (info->flags & SLP_OP_FLOAT) != 0;

    if (info->flags & SLP_OP_LIMB)
        return 0;

    switch (op)
    {
        case SLP_OP_MIN:
        case SLP_OP_MAX:
        case SLP_OP_LT:
        case SLP_OP_LE:
        case SLP_OP_MUL_2EXP:
        case SLP_OP_DIV:
        case SLP_OP_REM:
        case SLP_OP_DIVREM:
            return ring == RING_Z;
        case SLP_OP_DIV_2EXP:
            return 0;
        case SLP_OP_INV:
            return field;
        default:
            return 1;
    }
}

/* Options *******************************************************************/

void
slp_randtest_opts_init(slp_randtest_opts_ptr o, gr_ctx_t ctx, int preset)
{
    int ring = _ring(ctx);
    int field = (gr_ctx_is_field(ctx) == T_TRUE);
    int op, t;

    memset(o, 0, sizeof(slp_randtest_opts_struct));

    o->nr_ins = 32;
    o->nr_scalars = 4;
    o->nr_arrays = 2;
    o->max_carried = 3;
    o->max_res = 2;
    o->nr_ret = -1;
    o->max_n = 16;
    o->max_bits = 256;
    o->locality = 600;
    o->edge = 200;
    o->exact = 100;

    o->w_type[SLP_Z64] = 10;
    o->w_type[SLP_CARRY] = 4;
    o->w_type[SLP_MAIN] = 20;

    for (op = SLP_OP_MOVE; op < SLP_OP_COUNT; op++)
        for (t = 0; t < SLP_TYPE_COUNT; t++)
            if (_op_ok(op, t, ring, field, _slp_ctx_limb(ctx), _slp_ctx_float(ctx)))
                o->w_op[op] = 10;

    o->w_op[SLP_OP_MOVE] = 2;
    o->w_op[SLP_OP_SEL] = 5;
    o->w_op[SLP_OP_LOAD] = 20;
    o->w_op[SLP_OP_STORE] = 20;
    o->w_op[SLP_OP_LOAD_IF] = 2;
    o->w_op[SLP_OP_STORE_IF] = 2;
    o->w_op[SLP_OP_BITS] = 2;
    o->w_op[SLP_OP_CALL] = 40;

    if (preset == SLP_RAND_LOOP || preset == SLP_RAND_NEST || preset == SLP_RAND_MIXED)
    {
        o->w_op[SLP_OP_LOOP_BEGIN] = 15;
        o->w_op[SLP_OP_DO_BEGIN] = 8;
    }

    if (preset == SLP_RAND_BRANCHY || preset == SLP_RAND_MIXED)
    {
        o->w_op[SLP_OP_IF] = 15;
        o->w_op[SLP_OP_ELSE] = 10;
        o->w_op[SLP_OP_RETURN] = 5;
    }

    if (preset == SLP_RAND_LOOP) o->max_depth = 1;
    else if (preset != SLP_RAND_STRAIGHT) o->max_depth = 3;
}

/* Specs *********************************************************************/

void
slp_randtest_spec_init(slp_randtest_spec_t spec)
{
    spec->args = NULL;
    spec->nr_args = 0;
    spec->alloc_args = 0;
    spec->edge = 0;
}

void
slp_randtest_spec_clear(slp_randtest_spec_t spec)
{
    flint_free(spec->args);
}

static slp_randtest_arg_ptr
_spec_push(slp_randtest_spec_t spec)
{
    slp_randtest_arg_ptr a;

    if (spec->nr_args == spec->alloc_args)
    {
        spec->alloc_args = FLINT_MAX(8, 2 * spec->alloc_args);
        spec->args = flint_realloc(spec->args, spec->alloc_args * sizeof(slp_randtest_arg_struct));
    }

    a = spec->args + spec->nr_args++;
    memset(a, 0, sizeof(slp_randtest_arg_struct));
    a->mult = 1;
    return a;
}

/* Generator state ***********************************************************/

/* A function that may be called. */
typedef struct
{
    slp_srcptr p;
    slp_randtest_spec_t spec;
    int nr_ret;
    int64_t ret_lo[MAX_RET];    /* as lo and hi of slp_gen, of what it returns */
    int64_t ret_hi[MAX_RET];
    double work;                /* at most so many instructions are run */
}
slp_gen_func;

typedef struct
{
    slp_ptr p;
    slp_randtest_spec_struct * spec;
    flint_rand_struct * state;
    slp_randtest_opts_srcptr o;
    gr_ctx_struct * ctx;
    int ring;
    int field;

    int64_t * lo;               /* per value */
    int64_t * hi;
    uint32_t * lt;
    uint32_t * le;
    char * used;
    slong alloc;

    /* All memory is carved from block, sized by the bounds of
       _slp_randtest_bounds; it is only outgrown if these are wrong, into
       extra (per value) and own_pool. */
    char * block;
    char * extra;
    char * stack;               /* frames of open loops and ifs */
    size_t stack_used;
    size_t stack_alloc;

    /* open loops, innermost last */
    slp_val * fr_index;         /* index */
    slp_val * fr_tri;           /* i if the loop runs to i + 1, else SLP_NONE */
    int depth;                  /* open for loops */
    int nr_do;                  /* open do loops */
    int nest;                   /* open loops and ifs */

    slp_val * pool[SLP_TYPE_COUNT];     /* values that may be operands */
    slong nr_pool[SLP_TYPE_COUNT];
    slong alloc_pool[SLP_TYPE_COUNT];
    int own_pool[SLP_TYPE_COUNT];

    /* weighted choice of the next instruction */
    uint16_t * cand_op;
    uint8_t * cand_type;
    ulong * cand_cum;           /* weights of candidates 0 to k */
    slong nr_cand;
    ulong total_w;
    ulong w_ins;
    ulong w_load;
    ulong w_store;
    ulong w_loop;
    ulong w_do;
    ulong w_if;
    ulong w_call;

    const slp_gen_func * func;  /* the functions that may be called */
    slong nr_func;
    double times;               /* how often this place is come to, at most, */
    double max_times;           /* the largest that this was, */
    double work;                /* and instructions run in calls, at most */

    slp_val sizes[2];           /* size arguments */

    int nr_ret;
    uint8_t ret_type[MAX_RET];
    int64_t ret_lo[MAX_RET];
    int64_t ret_hi[MAX_RET];
    int any_ret;                /* there was a RETURN */
}
slp_gen;

/* Memory *******************************************************************/

/* Takes n bytes from *cur, keeping 8-byte alignment. */
static void *
_carve(char ** cur, size_t n)
{
    void * r = *cur;

    *cur += (n + 7) & ~(size_t) 7;
    return r;
}

#define VAL_BYTES (2 * sizeof(int64_t) + 2 * sizeof(uint32_t) + 1)

/* Moves the per-value arrays to room for n values. */
static void
_grow_vals(slp_gen * g, slong n)
{
    char * e = flint_malloc(n * VAL_BYTES + 64), * cur = e;
    int64_t * lo = _carve(&cur, n * sizeof(int64_t));
    int64_t * hi = _carve(&cur, n * sizeof(int64_t));
    uint32_t * lt = _carve(&cur, n * sizeof(uint32_t));
    uint32_t * le = _carve(&cur, n * sizeof(uint32_t));
    char * used = _carve(&cur, n);

    memcpy(lo, g->lo, g->alloc * sizeof(int64_t));
    memcpy(hi, g->hi, g->alloc * sizeof(int64_t));
    memcpy(lt, g->lt, g->alloc * sizeof(uint32_t));
    memcpy(le, g->le, g->alloc * sizeof(uint32_t));
    memcpy(used, g->used, g->alloc);

    flint_free(g->extra);
    g->extra = e;
    g->lo = lo;
    g->hi = hi;
    g->lt = lt;
    g->le = le;
    g->used = used;
    g->alloc = n;
}

/* n bytes on the frame stack; frames are released by restoring
 * stack_used. */
static void *
_stack(slp_gen * g, size_t n)
{
    void * r = g->stack + g->stack_used;

    n = (n + 7) & ~(size_t) 7;
    if (n > g->stack_alloc - g->stack_used)
        flint_throw(FLINT_ERROR, "slp_randtest: frame stack overflow\n");

    g->stack_used += n;
    return r;
}

/* Records what v may be, and makes room for it. */
static void
_info(slp_gen * g, slp_val v, int64_t lo, int64_t hi)
{
    if ((slong) v >= g->alloc)
        _grow_vals(g, FLINT_MAX(2 * g->alloc, (slong) v + 16));

    g->lt[v] = SLP_NONE;
    g->le[v] = SLP_NONE;

    /* MAIN values are only bounded over Z, and have facts only over the
       limb ring and Z */
    if (g->p->vals[v].type == SLP_MAIN && g->ring != RING_Z)
        hi = 0;
    if (g->p->vals[v].type == SLP_MAIN && (g->ring == RING_FINITE || g->ring == RING_FLOAT))
        lo = 0;

    g->lo[v] = lo;
    g->hi[v] = hi;
    g->used[v] = 0;
}

static void
_push(slp_gen * g, slp_val v)
{
    int t = g->p->vals[v].type;

    if (g->nr_pool[t] == g->alloc_pool[t])
    {
        slong n = FLINT_MAX(16, 2 * g->alloc_pool[t]);
        slp_val * q = flint_malloc(n * sizeof(slp_val));

        memcpy(q, g->pool[t], g->nr_pool[t] * sizeof(slp_val));
        if (g->own_pool[t])
            flint_free(g->pool[t]);
        g->pool[t] = q;
        g->alloc_pool[t] = n;
        g->own_pool[t] = 1;
    }

    g->pool[t][g->nr_pool[t]++] = v;
}

/* A new value of the result of an instruction. */
static slp_val
_res(slp_gen * g, slp_val v, int64_t lo, int64_t hi)
{
    _info(g, v, lo, hi);
    _push(g, v);
    return v;
}

/* Room for one instruction. */
static void
_room(slp_gen * g)
{
    slp_fit_length(g->p, 1, 2, 8);
}

static int
_chance(slp_gen * g, ulong permille)
{
    return _n_randint(g->state, 1000) < permille;
}

/* Z64 ranges ****************************************************************/

/* 2^b - 1, for 0 <= b <= 63 */
static int64_t
_mask(int b)
{
    return (b >= 63) ? INT64_MAX : (INT64_C(1) << b) - 1;
}

/* The least b <= 63 with [lo, hi] in [-2^b, 2^b - 1]. */
static int
_bits(int64_t lo, int64_t hi)
{
    int b = 0;

    while (b < 63 && (lo < -_mask(b) - 1 || hi > _mask(b)))
        b++;

    return b;
}

/* Arithmetic right shift. */
static int64_t
_sar(int64_t x, int s)
{
    return (x >= 0) ? (x >> s) : -1 - ((-1 - x) >> s);
}

/* max |x| for x in [lo, hi], as an unsigned value. */
static uint64_t
_abs_max(int64_t lo, int64_t hi)
{
    uint64_t a = (lo < 0) ? -(uint64_t) lo : (uint64_t) lo;
    uint64_t b = (hi < 0) ? -(uint64_t) hi : (uint64_t) hi;

    return FLINT_MAX(a, b);
}

/* The range of a + b, or a - b if sub; returns 0 if it may overflow. */
static int
_sum_range(int64_t * x, const slp_gen * g, slp_val a, slp_val b, int sub)
{
    int64_t alo = g->lo[a], ahi = g->hi[a], blo, bhi;

    if (sub)
    {
        if (g->lo[b] == INT64_MIN)
            return 0;
        blo = -g->hi[b];
        bhi = -g->lo[b];
    }
    else
    {
        blo = g->lo[b];
        bhi = g->hi[b];
    }

    if ((blo < 0 && alo < INT64_MIN - blo) || (bhi > 0 && ahi > INT64_MAX - bhi))
        return 0;

    x[0] = alo + blo;
    x[1] = ahi + bhi;
    return 1;
}

/* Facts about the limb c. */
static int64_t
_facts(ulong c)
{
    return ((c != 0) ? MAIN_NZ : 0) | ((c & 1) ? MAIN_ODD : 0);
}

/* Constants *****************************************************************/

static slp_val
_z64_const(slp_gen * g, int64_t c)
{
    slp_val v = slp_const_z64(g->p, c);

    _info(g, v, c, c);
    return v;
}

static slp_val
_main_const_ui(slp_gen * g, ulong c)
{
    slp_val v;
    gr_ptr x;

    GR_TMP_INIT(x, g->ctx);
    GR_MUST_SUCCEED(gr_set_ui(x, c, g->ctx));
    v = slp_const_main(g->p, x);
    GR_TMP_CLEAR(x, g->ctx);

    _info(g, v, _facts(c), (g->ring == RING_Z) ? FLINT_BIT_COUNT(c) : 0);
    return v;
}

/* Over a float ring: the constant x (rounded to a float). */
static slp_val
_float_const(slp_gen * g, double x)
{
    gr_ctx_struct * ctx = g->p->ctx;
    slp_val v;
    gr_ptr t;

    GR_TMP_INIT(t, ctx);
    GR_MUST_SUCCEED(gr_set_d(t, x, ctx));
    v = slp_const_main(g->p, t);
    GR_TMP_CLEAR(t, ctx);

    _info(g, v, 0, 0);
    return v;
}

/* Over Z: the constant 2^b. */
static slp_val
_main_const_2exp(slp_gen * g, slong b)
{
    slp_val v;
    fmpz_t x;

    fmpz_init(x);
    fmpz_one_2exp(x, b);
    v = slp_const_main(g->p, x);
    fmpz_clear(x);

    _info(g, v, (b == 0) ? MAIN_NZ | MAIN_ODD : MAIN_NZ, b + 1);
    return v;
}

static slp_val
_rand_const(slp_gen * g, int t)
{
    flint_rand_struct * state = g->state;
    slp_val v;

    if (t == SLP_Z64)
    {
        int b = _n_randint(state, 2) ? _n_randint(state, 9) : _n_randint(state, 64);
        int64_t lo = _n_randint(state, 3) ? -_mask(b) - 1 : 0;

        return _z64_const(g, _slp_randtest_z64(state, lo, _mask(b), g->o->edge));
    }
    else if (t == SLP_CARRY)
    {
        v = slp_const_carry(g->p, _n_randint(state, 2));
        _info(g, v, 0, 1);
        return v;
    }
    else
    {
        slong bits = 0;
        int64_t facts = 0;
        gr_ptr x;

        GR_TMP_INIT(x, g->ctx);
        if (g->ring == RING_Z)
        {
            bits = _n_randint(state, 2) ? 8 : 128;
            bits = FLINT_MIN(g->o->max_bits, bits);
            bits = 1 + _n_randint(state, bits);
        }
        _slp_randtest_main(x, state, g->ctx, bits, g->o->edge);
        if (g->ring == RING_Z)
        {
            bits = fmpz_bits(x);
            facts = (fmpz_is_zero(x) ? 0 : MAIN_NZ) | (fmpz_is_odd(x) ? MAIN_ODD : 0);
        }
        else if (g->ring == RING_LIMB)
            facts = _facts(_slp_word_get(x, g->ctx->sizeof_elem));
        v = slp_const_main(g->p, x);
        GR_TMP_CLEAR(x, g->ctx);

        _info(g, v, facts, bits);
        return v;
    }
}

/* Operands ******************************************************************/

/* An operand of type t: a new constant, a recent value or any value. */
static slp_val
_pick(slp_gen * g, int t)
{
    slong n = g->nr_pool[t], d = 0;
    slp_val v;

    if (n == 0 || _chance(g, CONST_PERMILLE))
        return _rand_const(g, t);

    if (_chance(g, g->o->locality))
    {
        while (d + 1 < n && _n_randint(g->state, 2))
            d++;
    }
    else
        d = _n_randint(g->state, n);

    v = g->pool[t][n - 1 - d];
    g->used[v] = 1;
    return v;
}

/* As _pick, preferring a value that is not used yet. */
static slp_val
_pick_sink(slp_gen * g, int t)
{
    slong k;

    if (_chance(g, SINK_PERMILLE))
    {
        for (k = g->nr_pool[t] - 1; k >= 0; k--)
        {
            slp_val v = g->pool[t][k];

            if (!g->used[v])
            {
                g->used[v] = 1;
                return v;
            }
        }
    }

    return _pick(g, t);
}

/* Z64 guards ****************************************************************/

/* A value equal to v, or derived from it, in [-2^b, 2^b - 1]. */
static slp_val
_z64_fit(slp_gen * g, slp_val v, int b)
{
    int64_t lo = g->lo[v], hi = g->hi[v];
    int s = _bits(lo, hi) - b;
    slp_val c;

    if (s <= 0)
        return v;

    if (lo >= 0 || _n_randint(g->state, 2))
    {
        c = _z64_const(g, _mask(b));
        _room(g);
        return _res(g, slp_and(g->p, v, c), 0, _mask(b));
    }
    else
    {
        c = _z64_const(g, s);
        _room(g);
        return _res(g, slp_div_2exp(g->p, v, c), _sar(lo, s), _sar(hi, s));
    }
}

/* A value equal to v, or derived from it, in [0, 2^b - 1]. */
static slp_val
_z64_fit_nonneg(slp_gen * g, slp_val v, int b)
{
    slp_val c;

    if (g->lo[v] >= 0 && g->hi[v] <= _mask(b))
        return v;

    c = _z64_const(g, _mask(b));
    _room(g);
    return _res(g, slp_and(g->p, v, c), 0, _mask(b));
}

/* A value equal to v if v is nonzero, and nonzero otherwise. */
static slp_val
_z64_nonzero(slp_gen * g, slp_val v)
{
    int64_t lo = g->lo[v], hi = g->hi[v];
    slp_val c0, c1, e;

    if (lo > 0 || hi < 0)
        return v;

    c1 = _z64_const(g, 1);
    if (_n_randint(g->state, 2))
    {
        _room(g);
        return _res(g, slp_or(g->p, v, c1), lo, hi | 1);
    }

    c0 = _z64_const(g, 0);
    _room(g);
    e = _res(g, slp_eq(g->p, v, c0), 0, 1);
    _room(g);
    return _res(g, slp_sel(g->p, e, c1, v), lo, FLINT_MAX(hi, 1));
}

/* Into the range of an array entry or argument described by a. */
static slp_val
_z64_into(slp_gen * g, slp_val v, slp_randtest_arg_srcptr a)
{
    int b = _bits(a->lo, a->hi);

    if (a->lo >= 0)
        return _z64_fit_nonneg(g, v, b);
    else
        return _z64_fit(g, v, b);
}

/* MAIN guards ***************************************************************/

/* Over Z: a value equal to v, or derived from it, of at most b bits. */
static slp_val
_main_fit(slp_gen * g, slp_val v, slong b)
{
    slp_val c;

    if (g->ring != RING_Z || g->hi[v] <= b)
        return v;

    c = _main_const_2exp(g, b);
    _room(g);
    return _res(g, slp_rem(g->p, v, c), 0, b);
}

/* A value equal to v if v is nonzero (and odd, for inversion over the limb
 * ring), and nonzero otherwise. */
static slp_val
_main_nonzero(slp_gen * g, slp_val v, int odd)
{
    slp_val c0, c1, e;
    int64_t bits = FLINT_MAX(g->hi[v], 1);

    if (g->lo[v] & (odd ? MAIN_ODD : MAIN_NZ))
        return v;

    c1 = _main_const_ui(g, 1);
    if (odd || (g->ring == RING_LIMB && _n_randint(g->state, 2)))
    {
        _room(g);
        return _res(g, slp_or(g->p, v, c1), MAIN_NZ | MAIN_ODD, bits);
    }

    c0 = _main_const_ui(g, 0);
    _room(g);
    e = _res(g, slp_eq(g->p, v, c0), 0, 1);
    _room(g);
    return _res(g, slp_sel(g->p, e, c1, v), MAIN_NZ, bits);
}

/* A Z64 shift count in [0, K] for some K <= kmax; sets K. */
static slp_val
_count(slp_gen * g, int64_t kmax, int64_t * K)
{
    slp_val k = _pick(g, SLP_Z64);
    int b;

    if (g->lo[k] >= 0 && g->hi[k] <= kmax)
    {
        *K = g->hi[k];
        return k;
    }

    b = FLINT_BIT_COUNT(kmax + 1) - 1;  /* 2^b - 1 <= kmax */
    b = _n_randint(g->state, b + 1);
    k = _z64_fit_nonneg(g, k, b);
    *K = g->hi[k];
    return k;
}

/* Instructions **************************************************************/

static void
_gen_z64(slp_gen * g, slp_op_t op)
{
    slp_ptr p = g->p;
    slp_val a, b, c, r, q;
    int64_t alo, ahi, blo, bhi, K, x[4];
    int ba, bb, k;

    a = _pick(g, SLP_Z64);
    b = (slp_op_info[op].nr_in >= 2 && op != SLP_OP_MUL_2EXP && op != SLP_OP_DIV_2EXP)
        ? _pick(g, SLP_Z64) : SLP_NONE;

    switch (op)
    {
        case SLP_OP_MOVE:
            _room(g);
            _res(g, slp_move(p, a), g->lo[a], g->hi[a]);
            break;

        case SLP_OP_SEL:
            c = _pick(g, SLP_CARRY);
            _room(g);
            _res(g, slp_sel(p, c, a, b), FLINT_MIN(g->lo[a], g->lo[b]),
                    FLINT_MAX(g->hi[a], g->hi[b]));
            break;

        case SLP_OP_NEG:
            if (g->lo[a] == INT64_MIN)
                a = _z64_fit(g, a, 62);
            _room(g);
            _res(g, slp_neg(p, a), -g->hi[a], -g->lo[a]);
            break;

        case SLP_OP_ADD:
        case SLP_OP_SUB:
            if (!_sum_range(x, g, a, b, op == SLP_OP_SUB))
            {
                a = _z64_fit(g, a, 62);
                b = _z64_fit(g, b, 62);
                _sum_range(x, g, a, b, op == SLP_OP_SUB);
            }

            _room(g);
            r = (op == SLP_OP_ADD) ? slp_add(p, a, b) : slp_sub(p, a, b);
            _res(g, r, x[0], x[1]);
            break;

        case SLP_OP_MUL:
        case SLP_OP_SQR:
            if (op == SLP_OP_SQR)
                b = a;

            ba = _bits(g->lo[a], g->hi[a]);
            bb = _bits(g->lo[b], g->hi[b]);

            if (op == SLP_OP_SQR)
            {
                a = b = _z64_fit(g, a, 31);
            }
            else if (ba + bb > 62)
            {
                if (ba <= 31) b = _z64_fit(g, b, 62 - ba);
                else if (bb <= 31) a = _z64_fit(g, a, 62 - bb);
                else { a = _z64_fit(g, a, 31); b = _z64_fit(g, b, 31); }
            }

            x[0] = g->lo[a] * g->lo[b];
            x[1] = g->lo[a] * g->hi[b];
            x[2] = g->hi[a] * g->lo[b];
            x[3] = g->hi[a] * g->hi[b];

            _room(g);
            if (op == SLP_OP_SQR)
            {
                r = slp_sqr(p, a);
                if (g->lo[a] >= 0) _res(g, r, x[0], x[3]);
                else if (g->hi[a] <= 0) _res(g, r, x[3], x[0]);
                else _res(g, r, 0, FLINT_MAX(x[0], x[3]));
            }
            else
            {
                r = slp_mul(p, a, b);
                _res(g, r, FLINT_MIN(FLINT_MIN(x[0], x[1]), FLINT_MIN(x[2], x[3])),
                           FLINT_MAX(FLINT_MAX(x[0], x[1]), FLINT_MAX(x[2], x[3])));
            }
            break;

        case SLP_OP_MUL_2EXP:
            b = _count(g, 62, &K);
            a = _z64_fit(g, a, 62 - K);
            alo = g->lo[a]; ahi = g->hi[a];
            _room(g);
            _res(g, slp_mul_2exp(p, a, b),
                    FLINT_MIN(alo, alo * (INT64_C(1) << K)),
                    FLINT_MAX(ahi, ahi * (INT64_C(1) << K)));
            break;

        case SLP_OP_DIV_2EXP:
            b = _count(g, 63, &K);
            alo = g->lo[a]; ahi = g->hi[a];
            _room(g);
            _res(g, slp_div_2exp(p, a, b),
                    (alo >= 0) ? _sar(alo, K) : alo,
                    (ahi >= 0) ? ahi : _sar(ahi, K));
            break;

        case SLP_OP_NOT:
            _room(g);
            _res(g, slp_not(p, a), -1 - g->hi[a], -1 - g->lo[a]);
            break;

        case SLP_OP_AND:
        case SLP_OP_OR:
        case SLP_OP_XOR:
            alo = g->lo[a]; ahi = g->hi[a];
            blo = g->lo[b]; bhi = g->hi[b];
            k = FLINT_MAX(_bits(alo, ahi), _bits(blo, bhi));

            _room(g);
            if (op == SLP_OP_AND)
            {
                r = slp_and(p, a, b);
                if (alo >= 0 && blo >= 0) _res(g, r, 0, FLINT_MIN(ahi, bhi));
                else if (alo >= 0) _res(g, r, 0, ahi);
                else if (blo >= 0) _res(g, r, 0, bhi);
                else _res(g, r, -_mask(k) - 1, _mask(k));
            }
            else
            {
                r = (op == SLP_OP_OR) ? slp_or(p, a, b) : slp_xor(p, a, b);
                if (alo >= 0 && blo >= 0) _res(g, r, 0, _mask(k));
                else _res(g, r, -_mask(k) - 1, _mask(k));
            }
            break;

        case SLP_OP_MIN:
            _room(g);
            _res(g, slp_min(p, a, b), FLINT_MIN(g->lo[a], g->lo[b]), FLINT_MIN(g->hi[a], g->hi[b]));
            break;

        case SLP_OP_MAX:
            _room(g);
            _res(g, slp_max(p, a, b), FLINT_MAX(g->lo[a], g->lo[b]), FLINT_MAX(g->hi[a], g->hi[b]));
            break;

        case SLP_OP_BITS:
            _room(g);
            _res(g, slp_bits(p, a, 1), 0, 1);
            break;

        case SLP_OP_EQ:
        case SLP_OP_NE:
        case SLP_OP_LT:
        case SLP_OP_LE:
            _room(g);
            if (op == SLP_OP_EQ) r = slp_eq(p, a, b);
            else if (op == SLP_OP_NE) r = slp_ne(p, a, b);
            else if (op == SLP_OP_LT) r = slp_lt(p, a, b);
            else r = slp_le(p, a, b);
            _res(g, r, 0, 1);
            break;

        case SLP_OP_DIV:
        case SLP_OP_REM:
        case SLP_OP_DIVREM:
        {
            uint64_t ma, mb, mr;

            b = _z64_nonzero(g, b);
            if (g->lo[a] == INT64_MIN && g->lo[b] <= -1 && g->hi[b] >= -1)
                a = _z64_fit(g, a, 62);

            alo = g->lo[a]; ahi = g->hi[a];
            ma = _abs_max(alo, ahi);
            mb = _abs_max(g->lo[b], g->hi[b]);
            mr = FLINT_MIN(ma, mb - 1);

            /* quotient: |q| <= |a| */
            x[0] = (ma > (uint64_t) INT64_MAX) ? INT64_MIN : -(int64_t) ma;
            x[1] = (ma > (uint64_t) INT64_MAX) ? INT64_MAX : (int64_t) ma;
            /* remainder: |r| < |b|, |r| <= |a|, with the sign of a */
            x[2] = (alo >= 0) ? 0 : -(int64_t) mr;
            x[3] = (ahi <= 0) ? 0 : (int64_t) mr;

            _room(g);
            if (op == SLP_OP_DIV)
            {
                _res(g, slp_div(p, a, b), x[0], x[1]);
            }
            else if (op == SLP_OP_REM)
            {
                _res(g, slp_rem(p, a, b), x[2], x[3]);
            }
            else
            {
                slp_divrem(p, &q, &r, a, b);
                _res(g, q, x[0], x[1]);
                _res(g, r, x[2], x[3]);
            }
            break;
        }

        default:
            flint_throw(FLINT_ERROR, "slp_randtest: bad z64 op %d\n", (int) op);
    }
}

static void
_gen_carry(slp_gen * g, slp_op_t op)
{
    slp_ptr p = g->p;
    slp_val a = _pick(g, SLP_CARRY), b, c, r;

    b = (slp_op_info[op].nr_in >= 2) ? _pick(g, SLP_CARRY) : SLP_NONE;

    _room(g);
    switch (op)
    {
        case SLP_OP_MOVE: r = slp_move(p, a); break;
        case SLP_OP_NOT:  r = slp_not(p, a); break;
        case SLP_OP_AND:  r = slp_and(p, a, b); break;
        case SLP_OP_OR:   r = slp_or(p, a, b); break;
        case SLP_OP_XOR:  r = slp_xor(p, a, b); break;
        case SLP_OP_EQ:   r = slp_eq(p, a, b); break;
        case SLP_OP_NE:   r = slp_ne(p, a, b); break;
        case SLP_OP_SEL:
            c = _pick(g, SLP_CARRY);
            r = slp_sel(p, c, a, b);
            break;
        default:
            flint_throw(FLINT_ERROR, "slp_randtest: bad carry op %d\n", (int) op);
    }

    _res(g, r, 0, 1);
}

static void
_gen_main(slp_gen * g, slp_op_t op)
{
    slp_ptr p = g->p;
    slong mb = g->o->max_bits;
    int z = (g->ring == RING_Z);
    slp_val a, b, c, d, r, r1, e;
    int64_t K, ba, bb;
    ulong dc;

    a = _pick(g, (op == SLP_OP_SET_Z64 || op == SLP_OP_SET_BITS) ? SLP_Z64 : SLP_MAIN);
    b = (slp_op_info[op].nr_in >= 2 && op != SLP_OP_MUL_2EXP && op != SLP_OP_DIV_2EXP)
        ? _pick(g, SLP_MAIN) : SLP_NONE;

    switch (op)
    {
        case SLP_OP_MOVE:
            _room(g);
            _res(g, slp_move(p, a), g->lo[a], g->hi[a]);
            break;

        case SLP_OP_SEL:
            c = _pick(g, SLP_CARRY);
            _room(g);
            _res(g, slp_sel(p, c, a, b), g->lo[a] & g->lo[b], FLINT_MAX(g->hi[a], g->hi[b]));
            break;

        case SLP_OP_ABS:
        case SLP_OP_SQRT:
        case SLP_OP_ROUND:
        case SLP_OP_FLOOR:
        case SLP_OP_CEIL:
        case SLP_OP_SET_Z64:
        case SLP_OP_SET_BITS:
            _room(g);
            switch (op)
            {
                case SLP_OP_ABS:     r = slp_abs(p, a); break;
                case SLP_OP_SQRT:    r = slp_sqrt(p, a); break;
                case SLP_OP_ROUND:   r = slp_round(p, a); break;
                case SLP_OP_FLOOR:   r = slp_floor(p, a); break;
                case SLP_OP_CEIL:    r = slp_ceil(p, a); break;
                case SLP_OP_SET_Z64: r = slp_set_z64(p, a); break;
                default:             r = slp_set_bits(p, a); break;
            }
            _res(g, r, 0, 0);
            break;

        case SLP_OP_GET_BITS:
            /* of a, or of 0 if a is a NaN */
            _room(g);
            c = _res(g, slp_eq(p, a, a), 0, 1);
            _room(g);
            a = _res(g, slp_sel(p, c, a, _float_const(g, 0.0)), 0, 0);
            _room(g);
            if (_slp_ctx_float(g->ctx) == 64)
                _res(g, slp_get_bits(p, a), INT64_MIN, INT64_MAX);
            else
                _res(g, slp_get_bits(p, a), 0, UINT32_MAX);
            break;

        case SLP_OP_FROM_WORD:
        case SLP_OP_TO_WORD:
            /* of an integer 0 <= a < 2^52, else (NaN too) of 0; and there and back,
               as nearly no double has the bits of such an integer */
            _room(g);
            a = _res(g, slp_floor(p, a), 0, 0);
            _room(g);
            c = _res(g, slp_le(p, _float_const(g, 0.0), a), 0, 1);
            _room(g);
            r = _res(g, slp_lt(p, a, _float_const(g, 0x1p52)), 0, 1);
            _room(g);
            c = _res(g, slp_and(p, c, r), 0, 1);
            _room(g);
            a = _res(g, slp_sel(p, c, a, _float_const(g, 0.0)), 0, 0);
            _room(g);
            a = _res(g, _slp_to_word(p, a), 0, 0);
            if (op == SLP_OP_FROM_WORD)
            {
                _room(g);
                _res(g, _slp_from_word(p, a), 0, 0);
            }
            break;

        case SLP_OP_GET_Z64:
            if (g->ring == RING_LIMB)
            {
                int w = _slp_ctx_limb(g->ctx);

                _room(g);
                if (w == 64)
                    _res(g, slp_get_z64(p, a), INT64_MIN, INT64_MAX);
                else
                    _res(g, slp_get_z64(p, a), 0, _mask(w));
                break;
            }
            /* of a with -2^K < a < 2^K, else (NaN too) of 0 */
            K = _n_randint(g->state, 64);
            d = _float_const(g, ldexp(1.0, (int) K));
            e = _float_const(g, -ldexp(1.0, (int) K));
            _room(g);
            c = _res(g, slp_lt(p, e, a), 0, 1);
            _room(g);
            r = _res(g, slp_lt(p, a, d), 0, 1);
            _room(g);
            c = _res(g, slp_and(p, c, r), 0, 1);
            _room(g);
            a = _res(g, slp_sel(p, c, a, _float_const(g, 0.0)), 0, 0);
            _room(g);
            ba = (K == 63) ? INT64_MAX : (INT64_C(1) << K) - 1;
            _res(g, slp_get_z64(p, a), -ba, ba);
            break;

        case SLP_OP_NEG:
        case SLP_OP_NOT:
        case SLP_OP_CLZ:
        case SLP_OP_CTZ:
        case SLP_OP_POPCNT:
            _room(g);
            if (op == SLP_OP_NEG) r = slp_neg(p, a);
            else if (op == SLP_OP_NOT) r = slp_not(p, a);
            else if (op == SLP_OP_CTZ) r = slp_ctz(p, a);
            else if (op == SLP_OP_POPCNT) r = slp_popcnt(p, a);
            else r = slp_clz(p, a);
            _res(g, r, 0, g->hi[a]);
            break;

        case SLP_OP_ADD:
        case SLP_OP_SUB:
        case SLP_OP_MIN:
        case SLP_OP_MAX:
        case SLP_OP_AND:
        case SLP_OP_OR:
        case SLP_OP_XOR:
            if (z && FLINT_MAX(g->hi[a], g->hi[b]) + 1 > mb)
            {
                a = _main_fit(g, a, mb - 1);
                b = _main_fit(g, b, mb - 1);
            }

            _room(g);
            switch (op)
            {
                case SLP_OP_ADD: r = slp_add(p, a, b); break;
                case SLP_OP_SUB: r = slp_sub(p, a, b); break;
                case SLP_OP_MIN: r = slp_min(p, a, b); break;
                case SLP_OP_MAX: r = slp_max(p, a, b); break;
                case SLP_OP_AND: r = slp_and(p, a, b); break;
                case SLP_OP_OR:  r = slp_or(p, a, b); break;
                default:         r = slp_xor(p, a, b); break;
            }
            _res(g, r, 0, FLINT_MAX(g->hi[a], g->hi[b]) + 1);
            break;

        case SLP_OP_MUL:
        case SLP_OP_MULLO:
        case SLP_OP_MULHI:
        case SLP_OP_MULFULL:
        case SLP_OP_SQR:
            if (op == SLP_OP_SQR)
                b = a;

            if (z && g->hi[a] + g->hi[b] > mb)
            {
                a = _main_fit(g, a, mb / 2);
                b = (op == SLP_OP_SQR) ? a : _main_fit(g, b, mb / 2);
            }

            _room(g);
            switch (op)
            {
                case SLP_OP_MUL:   r = slp_mul(p, a, b); break;
                case SLP_OP_MULLO: r = slp_mullo(p, a, b); break;
                case SLP_OP_MULHI: r = slp_mulhi(p, a, b); break;
                case SLP_OP_SQR:   r = slp_sqr(p, a); break;
                default:
                    slp_mulfull(p, &r, &r1, a, b);
                    _res(g, r1, 0, 0);
                    break;
            }
            _res(g, r, 0, g->hi[a] + g->hi[b]);
            break;

        case SLP_OP_FMA:
            c = _pick(g, SLP_MAIN);
            if (z && FLINT_MAX(g->hi[a] + g->hi[b], g->hi[c]) + 1 > mb)
            {
                a = _main_fit(g, a, (mb - 1) / 2);
                b = _main_fit(g, b, (mb - 1) / 2);
                c = _main_fit(g, c, mb - 1);
            }
            _room(g);
            _res(g, slp_fma(p, a, b, c), 0, FLINT_MAX(g->hi[a] + g->hi[b], g->hi[c]) + 1);
            break;

        case SLP_OP_MUL_2EXP:
        case SLP_OP_DIV_2EXP:
            if (z)
            {
                b = _count(g, mb / 2, &K);
                a = _main_fit(g, a, mb - K);
            }
            else if (g->ring == RING_FLOAT)
            {
                /* past the clamp of 2200 too */
                static const int64_t kmax[4] = { 7, 63, 1100, 4000 };

                b = _count(g, kmax[_n_randint(g->state, 4)], &K);
            }
            else
            {
                b = _count(g, _n_randint(g->state, 2) ? 127 : 63, &K);
            }

            _room(g);
            r = (op == SLP_OP_MUL_2EXP) ? slp_mul_2exp(p, a, b) : slp_div_2exp(p, a, b);
            _res(g, r, 0, g->hi[a] + K);
            break;

        case SLP_OP_ROTL:
        case SLP_OP_ROTR:
            /* (any count, negative ones too) */
            b = _pick(g, SLP_Z64);
            _room(g);
            _res(g, (op == SLP_OP_ROTL) ? slp_rotl(p, a, b) : slp_rotr(p, a, b), 0, 0);
            break;

        case SLP_OP_EQ:
        case SLP_OP_NE:
        case SLP_OP_LT:
        case SLP_OP_LE:
            _room(g);
            if (op == SLP_OP_EQ) r = slp_eq(p, a, b);
            else if (op == SLP_OP_NE) r = slp_ne(p, a, b);
            else if (op == SLP_OP_LT) r = slp_lt(p, a, b);
            else r = slp_le(p, a, b);
            _res(g, r, 0, 1);
            break;

        case SLP_OP_ADC:
        case SLP_OP_SBB:
            c = _pick(g, SLP_CARRY);
            _room(g);
            if (op == SLP_OP_ADC) slp_adc(p, &r, &r1, a, b, c);
            else slp_sbb(p, &r, &r1, a, b, c);
            _res(g, r, 0, 0);
            _res(g, r1, 0, 1);
            break;

        case SLP_OP_DIV:
        case SLP_OP_REM:
        case SLP_OP_DIVREM:
            if (g->ring != RING_FLOAT)
                b = _main_nonzero(g, b, 0);
            if (z && g->hi[a] + 1 > mb)
                a = _main_fit(g, a, mb - 1);
            ba = g->hi[a];
            bb = g->hi[b];

            _room(g);
            if (op == SLP_OP_DIV)
            {
                _res(g, slp_div(p, a, b), 0, ba + 1);
            }
            else if (op == SLP_OP_REM)
            {
                _res(g, slp_rem(p, a, b), 0, bb);
            }
            else
            {
                slp_divrem(p, &r, &r1, a, b);
                _res(g, r, 0, ba + 1);
                _res(g, r1, 0, bb);
            }
            break;

        case SLP_OP_MADD52LO:
        case SLP_OP_MADD52HI:
            c = _pick(g, SLP_MAIN);
            _room(g);
            r = (op == SLP_OP_MADD52LO) ? _slp_madd52lo(p, a, b, c) : _slp_madd52hi(p, a, b, c);
            _res(g, r, 0, 0);
            break;

        case SLP_OP_DIVREM_PREINV:
            /* the divisor is a constant, so that its inverse is one too */
            do dc = n_randtest(g->state); while (dc == 0);
            d = _main_const_ui(g, dc);
            e = _main_const_ui(g, n_preinvert_limb(dc));
            _room(g);
            slp_divrem_preinv(p, &r, &r1, a, d, e);
            _res(g, r, 0, 0);
            _res(g, r1, 0, 0);
            break;

        case SLP_OP_UDIVREM_2BY1:
            dc = n_randtest(g->state) | (UWORD(1) << (FLINT_BITS - 1));
            d = _main_const_ui(g, dc);
            e = _main_const_ui(g, n_preinvert_limb(dc));

            /* the high limb must be below d */
            if (_n_randint(g->state, 2))
            {
                _room(g);
                c = _res(g, slp_lt(p, a, d), 0, 1);
                _room(g);
                r = _res(g, slp_sub(p, a, d), 0, 0);
                _room(g);
                a = _res(g, slp_sel(p, c, a, r), 0, 0);
            }
            else
            {
                _room(g);
                a = _res(g, slp_rem(p, a, d), 0, 0);
            }

            _room(g);
            slp_udivrem_2by1(p, &r, &r1, a, b, d, e);
            _res(g, r, 0, 0);
            _res(g, r1, 0, 0);
            break;

        case SLP_OP_INV:
            if (g->ring != RING_FLOAT)
                a = _main_nonzero(g, a, g->ring == RING_LIMB);
            _room(g);
            _res(g, slp_inv(p, a), 0, 0);
            break;

        default:
            flint_throw(FLINT_ERROR, "slp_randtest: bad main op %d\n", (int) op);
    }
}

/* Memory ********************************************************************/

/* The least length arr may have. */
static int64_t
_len_min(slp_gen * g, slp_arr arr)
{
    return g->lo[g->p->arrs[arr].len];
}

/* The spec of v if it is an argument, else NULL. */
static slp_randtest_arg_srcptr
_arg_spec(const slp_gen * g, slp_val v)
{
    slp_val_info_srcptr info = g->p->vals + v;

    return (info->kind == SLP_VAL_ARG) ? g->spec->args + info->aux : NULL;
}

/* If len is s + c for a size argument s, returns s and sets c. */
static slp_val
_len_base(const slp_gen * g, slp_val len, int64_t * c)
{
    slp_randtest_arg_srcptr a = _arg_spec(g, len);

    *c = 0;
    if (a == NULL)
        return SLP_NONE;

    if (a->kind == SLP_RAND_ARG_DERIVED)
    {
        *c = a->lo;
        return g->p->args[a->base].idx;
    }

    return len;
}

/* Whether v + off is an index into an array of length len for all off in
 * [*olo, *ohi], for some such nonempty range, which it sets.  s + c is len
 * as given by _len_base, and m is the least length. */
static int
_index_ok(const slp_gen * g, slp_val v, slp_val len, slp_val s, int64_t c,
        int64_t m, int64_t * olo, int64_t * ohi)
{
    if (g->lt[v] == len)
    {
        *olo = *ohi = 0;
        return 1;
    }

    if (s != SLP_NONE && g->lt[v] == s)
    {
        *olo = 0;
        *ohi = c;
        return 1;
    }

    if (g->lo[v] >= 0 && g->hi[v] < m)
    {
        *olo = -FLINT_MIN(g->lo[v], 3);
        *ohi = FLINT_MIN(m - 1 - g->hi[v], 3);
        return 1;
    }

    return 0;
}

/* An index into arr: a value known to be in range (such as a loop index),
 * a constant, or a value reduced modulo the length. */
static slp_val
_index(slp_gen * g, slp_arr arr, int32_t * off)
{
    slp_val len = g->p->arrs[arr].len, v, s;
    const slp_val * pool = g->pool[SLP_Z64];
    slong n = g->nr_pool[SLP_Z64], k, nr = 0, pick;
    int64_t c, m = _len_min(g, arr), olo, ohi;

    s = _len_base(g, len, &c);

    if (_n_randint(g->state, 4) < (g->depth > 0 ? 3 : 1))
    {
        slp_val i, j;

        /* i - j, where j < i + 1 */
        i = (g->depth > 0) ? g->fr_tri[g->depth - 1] : SLP_NONE;
        if (i != SLP_NONE && (g->lt[i] == len || (s != SLP_NONE && g->lt[i] == s))
                && _n_randint(g->state, 2))
        {
            j = g->fr_index[g->depth - 1];
            _room(g);
            v = _res(g, slp_sub(g->p, i, j), 0, g->hi[i]);
            g->lt[v] = g->lt[i];
            g->used[i] = g->used[j] = 1;

            _index_ok(g, v, len, s, c, m, &olo, &ohi);
            *off = olo + _n_randint(g->state, ohi - olo + 1);
            return v;
        }

        for (k = 0; k < n; k++)
            nr += _index_ok(g, pool[k], len, s, c, m, &olo, &ohi);

        if (nr > 0)
        {
            pick = _n_randint(g->state, nr);
            for (k = 0; ; k++)
                if (_index_ok(g, pool[k], len, s, c, m, &olo, &ohi) && pick-- == 0)
                    break;

            v = pool[k];
            g->used[v] = 1;
            *off = olo + _n_randint(g->state, ohi - olo + 1);
            return v;
        }
    }

    if (n == 0 || _n_randint(g->state, 2))
    {
        int64_t i = _n_randint(g->state, m);

        *off = (int32_t) _n_randint(g->state, 7) - 3;
        return _z64_const(g, i - *off);
    }

    *off = 0;
    v = _z64_fit_nonneg(g, _pick(g, SLP_Z64), 62);
    _room(g);
    return _res(g, slp_rem(g->p, v, len), 0, g->hi[len] - 1);
}

/* Some array with the given kind (load: not output; store: not input). */
static slp_arr
_rand_arr(slp_gen * g, int store)
{
    slp_ptr p = g->p;
    slong k, n = 0, pick;

    for (k = 0; k < p->nr_arrs; k++)
        if (p->arrs[k].kind != (store ? SLP_ARR_INPUT : SLP_ARR_OUTPUT))
            n++;

    if (n == 0)
        return SLP_NONE;

    pick = _n_randint(g->state, n);
    for (k = 0; k < p->nr_arrs; k++)
        if (p->arrs[k].kind != (store ? SLP_ARR_INPUT : SLP_ARR_OUTPUT))
            if (pick-- == 0)
                return k;

    return SLP_NONE;
}

/* A LOAD, or if cond a LOAD_IF. */
static void
_gen_load(slp_gen * g, int cond)
{
    slp_arr arr = _rand_arr(g, 0);
    slp_randtest_arg_srcptr a;
    slp_val i, c, r;
    int32_t off;

    if (arr == SLP_NONE)
        return;

    a = g->spec->args + g->p->arrs[arr].arg;
    c = cond ? _pick(g, SLP_CARRY) : SLP_NONE;
    i = _index(g, arr, &off);
    _room(g);
    r = cond ? slp_load_if(g->p, arr, i, off, c, 1) : slp_load(g->p, arr, i, off);
    if (g->p->arrs[arr].type != SLP_Z64)
        _res(g, r, 0, a->hi);
    else if (cond)
        _res(g, r, FLINT_MIN(a->lo, 0), FLINT_MAX(a->hi, 0));
    else
        _res(g, r, a->lo, a->hi);
}

/* A STORE, or if cond a STORE_IF. */
static void
_gen_store(slp_gen * g, int cond)
{
    slp_arr arr = _rand_arr(g, 1);
    slp_randtest_arg_srcptr a;
    slp_val i, v, c;
    int32_t off;
    int t;

    if (arr == SLP_NONE)
        return;

    a = g->spec->args + g->p->arrs[arr].arg;
    t = g->p->arrs[arr].type;
    v = _pick_sink(g, t);

    /* what is stored to an in-place array may be loaded back */
    if (g->p->arrs[arr].kind == SLP_ARR_INPLACE)
    {
        if (t == SLP_Z64) v = _z64_into(g, v, a);
        else v = _main_fit(g, v, a->hi);
    }

    c = cond ? _pick(g, SLP_CARRY) : SLP_NONE;
    i = _index(g, arr, &off);
    _room(g);
    if (cond) slp_store_if(g->p, arr, i, off, c, v);
    else slp_store(g->p, arr, i, off, v);
}

/* Arguments *****************************************************************/

static int
_rand_type(slp_gen * g, int main_ok, int carry_ok)
{
    const uint16_t * w = g->o->w_type;
    ulong w0 = w[SLP_Z64], w1 = carry_ok ? w[SLP_CARRY] : 0, w2 = main_ok ? w[SLP_MAIN] : 0;
    ulong r;

    if (w0 + w1 + w2 == 0)
        return SLP_Z64;

    r = _n_randint(g->state, w0 + w1 + w2);
    if (r < w0) return SLP_Z64;
    if (r < w0 + w1) return SLP_CARRY;
    return SLP_MAIN;
}

/* Fills in a random description of a value of type t. */
static void
_rand_spec(slp_gen * g, slp_randtest_arg_ptr a, int t)
{
    flint_rand_struct * state = g->state;

    if (t == SLP_Z64)
    {
        int b = _n_randint(state, 4) ? _n_randint(state, 63) : 63;

        a->kind = SLP_RAND_ARG_RANGE;
        a->lo = _n_randint(state, 3) ? -_mask(b) - 1 : 0;
        a->hi = _mask(b);
    }
    else if (t == SLP_MAIN && g->ring == RING_Z)
    {
        a->kind = SLP_RAND_ARG_BITS;
        a->hi = 1 + _n_randint(state, FLINT_MIN(g->o->max_bits, 128));
    }
    else
        a->kind = SLP_RAND_ARG_ANY;
}

static void
_declare(slp_gen * g)
{
    slp_ptr p = g->p;
    flint_rand_struct * state = g->state;
    slong nr_scalars = g->o->nr_scalars, nr_arrays = g->o->nr_arrays, nr_sizes;
    slong k, nr_size_vals = 0;
    slp_val * sizes;
    slp_randtest_arg_ptr a;

    nr_sizes = (nr_arrays > 0 || g->w_loop != 0) ? 1 + _n_randint(state, 2) : 0;
    sizes = g->sizes;

    /* declarations in random order */
    while (nr_scalars + nr_arrays + nr_sizes > 0)
    {
        ulong r = _n_randint(state, nr_scalars + nr_arrays + nr_sizes);

        if (r < (ulong) nr_sizes)
        {
            int64_t m0;
            slp_val v = slp_scalar(p, SLP_Z64);

            a = _spec_push(g->spec);
            a->kind = SLP_RAND_ARG_SIZE;
            a->lo = 1 + _n_randint(state, 3);
            a->mult = _n_randint(state, 2) ? 1 : (1 << _n_randint(state, 3));
            m0 = ((a->lo + a->mult - 1) / a->mult) * a->mult;
            a->hi = FLINT_MAX(g->o->max_n, m0);

            _info(g, v, m0, (a->hi / a->mult) * a->mult);
            _push(g, v);
            sizes[nr_size_vals++] = v;
            nr_sizes--;
        }
        else if (r < (ulong) (nr_sizes + nr_scalars))
        {
            int t = _rand_type(g, 1, 1);
            slp_val v = slp_scalar(p, t);

            a = _spec_push(g->spec);
            _rand_spec(g, a, t);
            _info(g, v, (t == SLP_Z64) ? a->lo : 0, (t == SLP_CARRY) ? 1 : a->hi);
            _push(g, v);
            nr_scalars--;
        }
        else
        {
            int t = _rand_type(g, 1, 0);
            ulong kind = _n_randint(state, 3);

            if (kind == 0) slp_input(p, t);
            else if (kind == 1) slp_output(p, t);
            else slp_inplace(p, t);

            a = _spec_push(g->spec);
            _rand_spec(g, a, t);
            nr_arrays--;
        }
    }

    for (k = 0; k < p->nr_arrs; k++)
    {
        slp_val len;

        ulong r = _n_randint(state, 4);

        if (nr_size_vals > 0 && r < 2)
        {
            len = sizes[_n_randint(state, nr_size_vals)];
        }
        else if (nr_size_vals > 0 && r == 2)
        {
            /* a length of s + c */
            slp_val base = sizes[_n_randint(state, nr_size_vals)];
            int64_t c = _n_randint(state, 4);

            len = slp_scalar(p, SLP_Z64);
            a = _spec_push(g->spec);
            a->kind = SLP_RAND_ARG_DERIVED;
            a->base = p->vals[base].aux;
            a->lo = c;
            _info(g, len, g->lo[base] + c, g->hi[base] + c);
            _push(g, len);
        }
        else
        {
            int64_t c = 1 + _n_randint(state, 8);

            len = _z64_const(g, c);
        }

        slp_arr_len(p, k, len);
    }
}

/* Calls *********************************************************************/

/* A value for a size argument with spec a. */
static slp_val
_size_into(slp_gen * g, slp_randtest_arg_srcptr a)
{
    /* the sizes are m0 + k mult for 0 <= k <= K */
    int64_t m0 = ((a->lo + a->mult - 1) / a->mult) * a->mult, K = (a->hi - m0) / a->mult;
    int b = FLINT_BIT_COUNT(K + 1) - 1;
    slp_val v, c;

    if (b == 0 || _n_randint(g->state, 4) == 0)
        return _z64_const(g, m0 + a->mult * (int64_t) _n_randint(g->state, K + 1));

    v = _z64_fit_nonneg(g, _pick(g, SLP_Z64), _n_randint(g->state, b + 1));
    if (a->mult != 1)
    {
        c = _z64_const(g, a->mult);
        _room(g);
        v = _res(g, slp_mul(g->p, v, c), g->lo[v] * a->mult, g->hi[v] * a->mult);
    }
    c = _z64_const(g, m0);
    _room(g);
    return _res(g, slp_add(g->p, v, c), g->lo[v] + m0, g->hi[v] + m0);
}

/* A call of a random function, or a MOVE if none is short enough. */
static void
_gen_call(slp_gen * g)
{
    const slp_gen_func * f;
    slp_val * args, res[MAX_RET];
    slong k, nr = 0, pick;

#define CALL_OK(f) (g->work + g->times * (f)->work <= MAX_WORK)
    for (k = 0; k < g->nr_func; k++)
        nr += CALL_OK(g->func + k);
    if (nr == 0)
    {
        _gen_z64(g, SLP_OP_MOVE);
        return;
    }
    pick = _n_randint(g->state, nr);
    for (k = 0; ; k++)
        if (CALL_OK(g->func + k) && pick-- == 0)
            break;
#undef CALL_OK
    f = g->func + k;
    g->work += g->times * f->work;

    args = flint_malloc((f->p->nr_args + 1) * sizeof(slp_val));
    for (k = 0; k < f->p->nr_args; k++)
    {
        slp_randtest_arg_srcptr a = f->spec->args + k;
        int t = f->p->vals[f->p->args[k].idx].type;

        if (a->kind == SLP_RAND_ARG_SIZE)
            args[k] = _size_into(g, a);
        else if (t == SLP_Z64)
            args[k] = _z64_into(g, _pick(g, t), a);
        else if (t == SLP_MAIN)
            args[k] = _main_fit(g, _pick(g, t), a->hi);
        else
            args[k] = _pick(g, t);
        g->used[args[k]] = 1;
    }

    slp_fit_length(g->p, 1, f->nr_ret, 1 + f->p->nr_args);
    slp_call(g->p, res, f->p->func, args);
    for (k = 0; k < f->nr_ret; k++)
        _res(g, res[k], f->ret_lo[k], f->ret_hi[k]);
    flint_free(args);
}

/* Driver ********************************************************************/

/* Steps are drawn in two stages: an instruction, a load, a store or a
 * loop by w_op, where instructions weigh the sum of the weights of the ops
 * that may be emitted; then, for an instruction, the op and type by w_op
 * times w_type. */
static void
_cand_init(slp_gen * g)
{
    const uint16_t * w = g->o->w_op;
    slong nr = 0;
    int op, t, any;

    g->total_w = 0;
    g->w_ins = 0;

    for (op = SLP_OP_MOVE; op < SLP_OP_COUNT; op++)
    {
        any = 0;
        for (t = 0; t < SLP_TYPE_COUNT; t++)
            if (_op_ok(op, t, g->ring, g->field, _slp_ctx_limb(g->ctx), _slp_ctx_float(g->ctx)) && w[op] != 0
                    && g->o->w_type[t] != 0)
            {
                g->cand_op[nr] = op;
                g->cand_type[nr] = t;
                g->total_w += (ulong) w[op] * g->o->w_type[t];
                g->cand_cum[nr] = g->total_w;
                nr++;
                any = 1;
            }

        if (any)
            g->w_ins += w[op];
    }

    g->nr_cand = nr;
    g->w_load = (_rand_arr(g, 0) != SLP_NONE) ? w[SLP_OP_LOAD] + w[SLP_OP_LOAD_IF] : 0;
    g->w_store = (_rand_arr(g, 1) != SLP_NONE) ? w[SLP_OP_STORE] + w[SLP_OP_STORE_IF] : 0;
}

/* Loops *********************************************************************/

#define CARRIED_FREE  0
#define CARRIED_ACCUM 1
#define CARRIED_CHAIN 2
#define CARRIED_PASS  3

typedef struct
{
    int type;
    int kind;
    int64_t lo;         /* FREE: range (Z64) or bits (hi, over Z) */
    int64_t hi;
    int64_t body;       /* ACCUM: bound in the body (Z64) or bits (over Z) */
    int64_t res;        /* ACCUM: bound of the result (Z64) */
    int bt;             /* ACCUM: bits of a term */
}
slp_gen_carried;

/* A trip count n with facts min and mult that it satisfies; sets tri to i
 * if n is i + 1 for the index i of the innermost loop. */
static slp_val
_trip(slp_gen * g, int32_t * min, int32_t * mult, slp_val * tri)
{
    flint_rand_struct * state = g->state;
    int64_t tmax = FLINT_MAX(g->o->max_n, 8);
    const slp_val * pool = g->pool[SLP_Z64];
    slong k, nr = 0, pick;
    ulong r = _n_randint(state, 4);
    slp_val n;

    *tri = SLP_NONE;
    *min = 1;
    *mult = 1;

    if (r == 0 && g->depth > 0)
    {
        slp_val i = g->fr_index[g->depth - 1];

        _room(g);
        n = _res(g, slp_add(g->p, i, _z64_const(g, 1)), g->lo[i] + 1, g->hi[i] + 1);
        g->le[n] = g->lt[i];
        g->used[i] = 1;
        *tri = i;
        return n;
    }

    for (k = 0; k < g->nr_pool[SLP_Z64]; k++)
        nr += (g->lo[pool[k]] >= 1 && g->hi[pool[k]] <= tmax);

    if (r == 1 || nr == 0)
    {
        int64_t c = 1 + _n_randint(state, FLINT_MAX(FLINT_MIN(g->o->max_n, 8), 1));
        int64_t d = 1 + _n_randint(state, c);

        n = _z64_const(g, c);
        *min = _n_randint(state, c + 1);
        *mult = (c % d == 0) ? d : 1;
        return n;
    }

    pick = _n_randint(state, nr);
    for (k = 0; ; k++)
        if (g->lo[pool[k]] >= 1 && g->hi[pool[k]] <= tmax && pick-- == 0)
            break;

    n = pool[k];
    g->used[n] = 1;
    *min = _n_randint(state, g->lo[n] + 1);

    if (_arg_spec(g, n) != NULL && _arg_spec(g, n)->kind == SLP_RAND_ARG_SIZE)
    {
        int32_t u = _arg_spec(g, n)->mult >> _n_randint(state, 3);

        *mult = FLINT_MAX(u, 1);
    }

    return n;
}

/* Into the range of a free carried value. */
static slp_val
_carried_into(slp_gen * g, slp_val v, const slp_gen_carried * c)
{
    slp_randtest_arg_struct a;

    if (c->type == SLP_Z64)
    {
        a.lo = c->lo;
        a.hi = c->hi;
        return _z64_into(g, v, &a);
    }

    if (c->type == SLP_MAIN)
        return _main_fit(g, v, c->hi);

    return v;
}

/* Chooses the kind and range of carried value k and returns its initial
 * value. */
static slp_val
_carried_init(slp_gen * g, slp_gen_carried * c, slong k, int64_t nmax)
{
    flint_rand_struct * state = g->state;
    slp_gen_carried * d = c + k;
    int nb = FLINT_BIT_COUNT(nmax);
    ulong r = _n_randint(state, 8);
    slong mb = g->o->max_bits;
    slong j;
    slp_val v;

    d->type = _rand_type(g, 1, 1);
    d->kind = CARRIED_FREE;

    if (r == 7)
        d->kind = CARRIED_PASS;
    else if (r >= 5 && d->type == SLP_CARRY && g->ring == RING_LIMB && g->nr_pool[SLP_MAIN] > 0)
        d->kind = CARRIED_CHAIN;
    else if (r >= 4 && d->type == SLP_Z64 && nb < 62)
        d->kind = CARRIED_ACCUM;
    else if (r >= 4 && d->type == SLP_MAIN && (g->ring != RING_Z || nb < mb))
        d->kind = CARRIED_ACCUM;

    if (d->kind == CARRIED_PASS || d->kind == CARRIED_CHAIN)
        return _pick(g, d->type);

    if (d->kind == CARRIED_ACCUM)
    {
        int bi;

        if (d->type == SLP_Z64)
        {
            /* |acc| <= 2^bi + t 2^bt after t iterations, with t <= nmax */
            d->bt = _n_randint(state, 62 - nb);
            bi = _n_randint(state, 62);
            d->body = (INT64_C(1) << bi) + (nmax - 1) * (INT64_C(1) << d->bt);
            d->res = (INT64_C(1) << bi) + nmax * (INT64_C(1) << d->bt);
            return _z64_fit(g, _pick(g, SLP_Z64), bi);
        }

        if (g->ring != RING_Z)
            return _pick(g, SLP_MAIN);

        d->bt = _n_randint(state, mb - nb);
        bi = _n_randint(state, mb);
        d->body = FLINT_MAX(bi, d->bt + nb) + 1;
        return _main_fit(g, _pick(g, SLP_MAIN), bi);
    }

    /* free: often in the range of an earlier free value of the same type,
       so that they may be permuted */
    for (j = k - 1; j >= 0; j--)
        if (c[j].kind == CARRIED_FREE && c[j].type == d->type)
            break;

    if (j >= 0 && _n_randint(state, 2))
    {
        d->lo = c[j].lo;
        d->hi = c[j].hi;
    }
    else if (d->type == SLP_Z64)
    {
        int b = _n_randint(state, 4) ? _n_randint(state, 63) : 63;

        d->lo = _n_randint(state, 3) ? -_mask(b) - 1 : 0;
        d->hi = _mask(b);
    }
    else
    {
        d->lo = 0;
        d->hi = (d->type == SLP_MAIN && g->ring == RING_Z) ? 1 + (slong) _n_randint(state, mb) : 1;
    }

    v = _pick(g, d->type);
    return _carried_into(g, v, d);
}

/* The value carried over for carried value k. */
static slp_val
_carried_next(slp_gen * g, const slp_gen_carried * d, slp_val cur)
{
    slp_ptr p = g->p;
    slp_val x, y, r, cy;
    int sub = _n_randint(g->state, 2);

    g->used[cur] = 1;

    switch (d->kind)
    {
        case CARRIED_PASS:
            return cur;

        case CARRIED_FREE:
            return _carried_into(g, _pick(g, d->type), d);

        case CARRIED_CHAIN:
            x = _pick(g, SLP_MAIN);
            y = _pick(g, SLP_MAIN);
            _room(g);
            if (sub) slp_sbb(p, &r, &cy, x, y, cur);
            else slp_adc(p, &r, &cy, x, y, cur);
            _res(g, r, 0, 0);
            return _res(g, cy, 0, 1);

        default:    /* CARRIED_ACCUM */
            if (d->type == SLP_Z64)
            {
                x = _z64_fit(g, _pick(g, SLP_Z64), d->bt);
                _room(g);
                r = sub ? slp_sub(p, cur, x) : slp_add(p, cur, x);
                return _res(g, r, -d->res, d->res);
            }

            if (_n_randint(g->state, 2))
            {
                /* a dot product */
                x = _main_fit(g, _pick(g, SLP_MAIN), d->bt / 2);
                y = _main_fit(g, _pick(g, SLP_MAIN), d->bt - d->bt / 2);
                _room(g);
                return _res(g, slp_fma(p, x, y, cur), 0, d->body);
            }

            x = _main_fit(g, _pick(g, SLP_MAIN), d->bt);
            _room(g);
            r = sub ? slp_sub(p, cur, x) : slp_add(p, cur, x);
            return _res(g, r, 0, d->body);
    }
}

/* The range of carried value k in the body, or of its result. */
static void
_carried_info(slp_gen * g, slp_val v, const slp_gen_carried * d, slp_val init, int result)
{
    if (d->kind == CARRIED_PASS)
        _info(g, v, g->lo[init], g->hi[init]);
    else if (d->kind == CARRIED_CHAIN)
        _info(g, v, 0, 1);
    else if (d->kind == CARRIED_FREE)
        _info(g, v, (d->type == SLP_MAIN) ? 0 : d->lo, d->hi);
    else if (d->type == SLP_Z64)
        _info(g, v, result ? -d->res : -d->body, result ? d->res : d->body);
    else
        _info(g, v, 0, d->body);

    _push(g, v);
}

static int _gen_block(slp_gen * g, slong end);

static void
_gen_loop(slp_gen * g, slong end)
{
    slp_ptr p = g->p;
    flint_rand_struct * state = g->state;
    slong nr_c = _n_randint(state, g->o->max_carried + 1), k, j;
    size_t frame = g->stack_used;
    slp_gen_carried * c = _stack(g, nr_c * sizeof(slp_gen_carried));
    slp_val * init = _stack(g, 3 * nr_c * sizeof(slp_val));
    slp_val * next = init + nr_c, * res = next + nr_c;
    slp_val n, tri, idx;
    slong mark[SLP_TYPE_COUNT];
    double times = g->times;
    int32_t min, mult;
    int t;
    slp_loop l;

    memset(c, 0, nr_c * sizeof(slp_gen_carried));
    n = _trip(g, &min, &mult, &tri);

    for (k = 0; k < nr_c; k++)
        init[k] = _carried_init(g, c, k, g->hi[n]);

    slp_fit_length(p, 1, 1 + nr_c, 3 + nr_c);
    l = slp_loop_begin(p, n, min, mult, nr_c, init);
    if (_chance(g, 300))
        slp_loop_expect(p, l, _n_randint(state, 200) / 4.0);
    g->used[n] = 1;
    for (k = 0; k < nr_c; k++)
        g->used[init[k]] = 1;

    for (t = 0; t < SLP_TYPE_COUNT; t++)
        mark[t] = g->nr_pool[t];

    idx = _res(g, slp_loop_index(l), 0, g->hi[n] - 1);
    g->lt[idx] = (p->vals[n].kind == SLP_VAL_ARG) ? n : g->le[n];
    for (k = 0; k < nr_c; k++)
        _carried_info(g, slp_loop_carried(l, k), c + k, init[k], 0);

    g->fr_index[g->depth] = idx;
    g->fr_tri[g->depth] = tri;
    g->depth++;
    g->nest++;
    g->times *= g->hi[n];
    g->max_times = FLINT_MAX(g->max_times, g->times);

    _gen_block(g, end);

    for (k = 0; k < nr_c; k++)
        next[k] = _carried_next(g, c + k, slp_loop_carried(l, k));

    /* permute or duplicate free values of the same type and range */
    for (k = 0; k < nr_c; k++)
        for (j = k + 1; j < nr_c; j++)
            if (c[k].kind == CARRIED_FREE && c[j].kind == CARRIED_FREE
                    && c[k].type == c[j].type && c[k].lo == c[j].lo && c[k].hi == c[j].hi)
            {
                ulong r = _n_randint(state, 8);

                if (r < 2) FLINT_SWAP(slp_val, next[k], next[j]);
                else if (r == 2) next[j] = next[k];
            }

    g->depth--;
    g->nest--;
    g->times = times;

    slp_fit_length(p, 1, nr_c, 1 + nr_c);
    slp_loop_end(p, l, next, res);

    for (t = 0; t < SLP_TYPE_COUNT; t++)
        g->nr_pool[t] = mark[t];

    for (k = 0; k < nr_c; k++)
        _carried_info(g, res[k], c + k, init[k], 1);

    g->stack_used = frame;
}

/* Ifs and returns ***********************************************************/

static void
_gen_return(slp_gen * g)
{
    slp_val v[MAX_RET];
    int k;

    for (k = 0; k < g->nr_ret; k++)
    {
        int64_t lo, hi;

        v[k] = _pick_sink(g, g->ret_type[k]);
        lo = g->lo[v[k]];
        hi = g->hi[v[k]];
        if (g->any_ret)
        {
            lo = (g->ret_type[k] == SLP_MAIN) ? (lo & g->ret_lo[k]) : FLINT_MIN(lo, g->ret_lo[k]);
            hi = FLINT_MAX(hi, g->ret_hi[k]);
        }
        g->ret_lo[k] = lo;
        g->ret_hi[k] = hi;
    }
    g->any_ret = 1;

    slp_fit_length(g->p, 1, 0, 1 + g->nr_ret);
    slp_return_n(g->p, v, g->nr_ret);
}

/* An arm of an if, until there are about end instructions; returns 1 if it
 * returns. */
static int
_gen_arm(slp_gen * g, slong end)
{
    ulong w = g->o->w_op[SLP_OP_RETURN];

    if (_gen_block(g, end))
        return 1;

    /* early returns are not allowed in loops */
    if (g->depth == 0 && g->nr_do == 0 && w != 0 && _n_randint(g->state, w + 10) < w)
    {
        _gen_return(g);
        return 1;
    }

    return 0;
}

/* Returns 1 if both arms return. */
static int
_gen_if(slp_gen * g, slong end)
{
    slp_ptr p = g->p;
    flint_rand_struct * state = g->state;
    const uint16_t * w = g->o->w_op;
    int has_else = (_n_randint(state, w[SLP_OP_IF] + w[SLP_OP_ELSE]) >= w[SLP_OP_IF]);
    slong nr_res = has_else ? _n_randint(state, g->o->max_res + 1) : 0, k;
    size_t frame = g->stack_used;
    slp_val * y = _stack(g, 3 * nr_res * sizeof(slp_val));
    slp_val * z = y + nr_res, * res = z + nr_res;
    uint8_t * type = _stack(g, nr_res);
    slong mark[SLP_TYPE_COUNT];
    int t, done_then, done_else = 0;
    slp_val c;
    slp_cond h;

    for (k = 0; k < nr_res; k++)
        type[k] = _rand_type(g, 1, 1);

    c = _pick(g, SLP_CARRY);
    _room(g);
    h = slp_if(p, c, nr_res);
    if (_chance(g, 300))
        slp_if_prob(p, h, _n_randint(state, 257) / 256.0);

    for (t = 0; t < SLP_TYPE_COUNT; t++)
        mark[t] = g->nr_pool[t];
    g->nest++;

    done_then = _gen_arm(g, p->nr_ins + 1 + _n_randint(state, FLINT_MAX(end - p->nr_ins, 1)));

    if (has_else)
    {
        for (k = 0; k < nr_res; k++)
            y[k] = _pick(g, type[k]);

        slp_fit_length(p, 1, 0, 1 + nr_res);
        slp_else(p, h, y);

        for (t = 0; t < SLP_TYPE_COUNT; t++)
            g->nr_pool[t] = mark[t];

        done_else = _gen_arm(g, p->nr_ins + 1 + _n_randint(state, FLINT_MAX(end - p->nr_ins, 1)));

        for (k = 0; k < nr_res; k++)
            z[k] = _pick(g, type[k]);
    }

    slp_fit_length(p, 1, nr_res, 1 + nr_res);
    slp_fi(p, h, z, res);

    for (t = 0; t < SLP_TYPE_COUNT; t++)
        g->nr_pool[t] = mark[t];
    g->nest--;

    /* a result is one of its two yields */
    for (k = 0; k < nr_res; k++)
    {
        slp_val a = y[k], b = z[k];

        if (type[k] == SLP_MAIN)
            _info(g, res[k], g->lo[a] & g->lo[b], FLINT_MAX(g->hi[a], g->hi[b]));
        else
            _info(g, res[k], FLINT_MIN(g->lo[a], g->lo[b]), FLINT_MAX(g->hi[a], g->hi[b]));

        if (g->lt[a] == g->lt[b])
            g->lt[res[k]] = g->lt[a];

        _push(g, res[k]);
    }

    g->stack_used = frame;

    return has_else && done_then && done_else;
}

static void
_gen_do(slp_gen * g, slong end)
{
    slp_ptr p = g->p;
    flint_rand_struct * state = g->state;
    slong nr_c = _n_randint(state, g->o->max_carried + 1), nr = nr_c, k;
    int flag = _n_randint(state, 2);
    int64_t lim = 1 + _n_randint(state, FLINT_MAX(FLINT_MIN(g->o->max_n, 8), 1));
    int64_t T = lim + flag;     /* iterations, at most */
    size_t frame = g->stack_used;
    slp_gen_carried * c = _stack(g, (nr_c + 2) * sizeof(slp_gen_carried));
    slp_val * init = _stack(g, 3 * (nr_c + 2) * sizeof(slp_val));
    slp_val * next = init + nr_c + 2, * res = next + nr_c + 2;
    slp_val cnt, cnt1, more, cond, test;
    slong mark[SLP_TYPE_COUNT];
    double times = g->times;
    int t;
    slp_do h;

    for (k = 0; k < nr_c; k++)
        init[k] = _carried_init(g, c, k, T);
    init[nr++] = _z64_const(g, 0);
    if (flag)
        init[nr++] = _pick(g, SLP_CARRY);

    slp_fit_length(p, 1, nr, nr);
    h = slp_do_begin(p, nr, init);
    for (k = 0; k < nr; k++)
        g->used[init[k]] = 1;

    for (t = 0; t < SLP_TYPE_COUNT; t++)
        mark[t] = g->nr_pool[t];

    for (k = 0; k < nr_c; k++)
        _carried_info(g, slp_do_carried(h, k), c + k, init[k], 0);
    cnt = _res(g, slp_do_carried(h, nr_c), 0, T - 1);
    if (flag)
        _res(g, slp_do_carried(h, nr_c + 1), 0, 1);

    g->nest++;
    g->nr_do++;
    g->times *= T;
    g->max_times = FLINT_MAX(g->max_times, g->times);

    _gen_block(g, end);

    for (k = 0; k < nr_c; k++)
        next[k] = _carried_next(g, c + k, slp_do_carried(h, k));

    _room(g);
    cnt1 = _res(g, slp_add(p, cnt, _z64_const(g, 1)), 1, T);
    _room(g);
    more = _res(g, slp_lt(p, cnt1, _z64_const(g, lim)), 0, 1);

    if (_n_randint(state, 3) == 0)
    {
        cond = more;
    }
    else
    {
        slp_val x = _pick(g, SLP_CARRY);

        _room(g);
        cond = _res(g, _n_randint(state, 2) ? slp_and(p, x, more) : slp_and(p, more, x), 0, 1);
    }

    next[nr_c] = cnt1;
    if (flag)
    {
        next[nr_c + 1] = cond;
        test = slp_do_carried(h, nr_c + 1);
    }
    else
        test = cond;

    g->nest--;
    g->nr_do--;
    g->times = times;

    slp_fit_length(p, 1, nr, 2 + nr);
    slp_do_end(p, h, test, next, res);

    for (t = 0; t < SLP_TYPE_COUNT; t++)
        g->nr_pool[t] = mark[t];

    for (k = 0; k < nr_c; k++)
        _carried_info(g, res[k], c + k, init[k], 1);
    _info(g, res[nr_c], 1, T);
    _push(g, res[nr_c]);
    if (flag)
    {
        _info(g, res[nr_c + 1], 0, 1);
        _push(g, res[nr_c + 1]);
    }

    g->stack_used = frame;
}

/* Driver ********************************************************************/

/* Returns 1 if the step ends the block (an if returning in both arms). */
static int
_gen_step(slp_gen * g, slong end)
{
    ulong w_loop = (g->nest < g->o->max_depth) ? g->w_loop : 0;
    ulong w_do = (g->nest < g->o->max_depth) ? g->w_do : 0;
    ulong w_if = (g->nest < g->o->max_depth) ? g->w_if : 0;
    ulong r;
    slong k, lo, hi;
    slp_op_t op;

    if (g->w_ins + g->w_load + g->w_store + w_loop + w_do + w_if + g->w_call == 0)
    {
        _gen_z64(g, SLP_OP_MOVE);
        return 0;
    }

    r = _n_randint(g->state,
            g->w_ins + g->w_load + g->w_store + w_loop + w_do + w_if + g->w_call);

    if (r < g->w_load)
    {
        _gen_load(g, _n_randint(g->state, g->w_load) < g->o->w_op[SLP_OP_LOAD_IF]);
        return 0;
    }
    r -= g->w_load;

    if (r < g->w_store)
    {
        _gen_store(g, _n_randint(g->state, g->w_store) < g->o->w_op[SLP_OP_STORE_IF]);
        return 0;
    }
    r -= g->w_store;

    if (r < w_loop)
    {
        _gen_loop(g, g->p->nr_ins + 1 + _n_randint(g->state, FLINT_MAX(end - g->p->nr_ins, 1)));
        return 0;
    }
    r -= w_loop;

    if (r < w_do)
    {
        _gen_do(g, g->p->nr_ins + 1 + _n_randint(g->state, FLINT_MAX(end - g->p->nr_ins, 1)));
        return 0;
    }
    r -= w_do;

    if (r < w_if)
        return _gen_if(g, end);
    r -= w_if;

    if (r < g->w_call)
    {
        _gen_call(g);
        return 0;
    }

    /* the first candidate whose cumulative weight exceeds r */
    r = _n_randint(g->state, g->total_w);
    lo = 0;
    hi = g->nr_cand - 1;
    while (lo < hi)
    {
        k = (lo + hi) / 2;
        if (r < g->cand_cum[k]) hi = k;
        else lo = k + 1;
    }
    k = lo;

    op = (slp_op_t) g->cand_op[k];

    if (g->cand_type[k] == SLP_Z64) _gen_z64(g, op);
    else if (g->cand_type[k] == SLP_CARRY) _gen_carry(g, op);
    else _gen_main(g, op);

    return 0;
}

/* Instructions until there are about end of them; returns 1 if the block
 * returns (it then ends). */
static int
_gen_block(slp_gen * g, slong end)
{
    while (g->p->nr_ins + 1 < end)
        if (_gen_step(g, end))
            return 1;

    return 0;
}

/* Every step emits at most STEP_INS instructions, besides those of the
 * loops and ifs it opens; a loop or an if emits at most FRAME_INS, plus
 * CARRIED_INS per carried value, for its trip count, guards, conditions and
 * returns.  Every instruction comes with at most 6 + 2 m values, outputs
 * and constants, where m is the most carried values or results of a
 * construct.  A call instead comes with at most CALL_INS instructions for each
 * argument, and has one value for each besides its results. */
#define STEP_INS 16
#define FRAME_INS 32
#define CARRIED_INS 12
#define CALL_INS 3

/* Clamped so that the bounds are only used for allocation. */
#define BOUND_MAX (WORD(1) << 28)

void
_slp_randtest_bounds(slong * nr_ins, slong * nr_vals, slong * nr_ext,
        slong * nr_args, slp_randtest_opts_srcptr o)
{
    slong n = FLINT_MAX(o->nr_ins, 0), d = FLINT_MAX(o->max_depth, 0);
    slong mc = FLINT_MAX(o->max_carried, 0) + 2;       /* do loops add 2 */
    slong m = FLINT_MAX(mc, FLINT_MAX(o->max_res, 0));
    slong s = FLINT_MAX(o->nr_scalars, 0), a = FLINT_MAX(o->nr_arrays, 0);
    slong ins, step = STEP_INS;

    /* (functions have at most s + 2 arguments) */
    if (o->nr_funcs > 0)
    {
        step = FLINT_MAX(step, 1 + CALL_INS * (s + 2));
        m = FLINT_MAX(m, MAX_RET + s + 2);
    }

    n = FLINT_MIN(n, BOUND_MAX);
    ins = n + 2 + step + d * (FRAME_INS + CARRIED_INS * mc);

    /* scalars, arrays, at most 2 sizes, and a derived length per array */
    *nr_args = s + 2 * a + 2;
    *nr_ins = ins;
    *nr_vals = FLINT_MIN(*nr_args + a + ins * (6 + 2 * m), BOUND_MAX);
    /* only loops and ifs (of at least 2 instructions), and calls, use ext
       slots */
    *nr_ext = FLINT_MIN((o->nr_funcs > 0 ? ins : ins / 2 + 1) * (4 + m), BOUND_MAX);
}

/* Sets p, which is empty, to a random program that may call the nr_func
 * functions func, or if f is not NULL, to a random function, which f is set
 * to but for its spec. */
static void
_randtest(slp_t p, slp_randtest_spec_t spec, flint_rand_t state,
        slp_randtest_opts_srcptr o, const slp_gen_func * func, slong nr_func, slp_gen_func * f)
{
    slp_gen g;
    slong nr_ins, nr_vals, nr_ext, nr_args, depth = FLINT_MAX(o->max_depth, 0);
    size_t frame, bytes;
    char * cur;
    int t, k;

    _slp_randtest_bounds(&nr_ins, &nr_vals, &nr_ext, &nr_args, o);
    slp_fit_length(p, nr_ins, nr_vals, nr_ext);
    _slp_fit_tables(p, nr_args, FLINT_MAX(o->nr_arrays, 0), nr_vals, nr_vals);

    if (spec->alloc_args < nr_args)
    {
        spec->alloc_args = nr_args;
        spec->args = flint_realloc(spec->args, nr_args * sizeof(slp_randtest_arg_struct));
    }

    memset(&g, 0, sizeof(slp_gen));

    /* one block: per value, pools, loop frames, candidates and the frame
       stack, which holds at most one frame per level of nesting */
    frame = FLINT_MAX(
        (FLINT_MAX(o->max_carried, 0) + 2) * (sizeof(slp_gen_carried) + 3 * sizeof(slp_val)),
        FLINT_MAX(o->max_res, 0) * (3 * sizeof(slp_val) + 1)) + 32;
    bytes = nr_vals * (VAL_BYTES + SLP_TYPE_COUNT * sizeof(slp_val))
          + 2 * (depth + 1) * sizeof(slp_val)
          + SLP_OP_COUNT * SLP_TYPE_COUNT * (sizeof(uint16_t) + 1 + sizeof(ulong))
          + depth * frame + 16 * 8;

    g.block = cur = flint_malloc(bytes);
    g.alloc = nr_vals;
    g.lo = _carve(&cur, nr_vals * sizeof(int64_t));
    g.hi = _carve(&cur, nr_vals * sizeof(int64_t));
    g.cand_cum = _carve(&cur, SLP_OP_COUNT * SLP_TYPE_COUNT * sizeof(ulong));
    g.lt = _carve(&cur, nr_vals * sizeof(uint32_t));
    g.le = _carve(&cur, nr_vals * sizeof(uint32_t));
    for (t = 0; t < SLP_TYPE_COUNT; t++)
    {
        g.pool[t] = _carve(&cur, nr_vals * sizeof(slp_val));
        g.alloc_pool[t] = nr_vals;
    }
    g.fr_index = _carve(&cur, (depth + 1) * sizeof(slp_val));
    g.fr_tri = _carve(&cur, (depth + 1) * sizeof(slp_val));
    g.cand_op = _carve(&cur, SLP_OP_COUNT * SLP_TYPE_COUNT * sizeof(uint16_t));
    g.cand_type = _carve(&cur, SLP_OP_COUNT * SLP_TYPE_COUNT);
    g.used = _carve(&cur, nr_vals);
    g.stack_alloc = depth * frame;
    g.stack = _carve(&cur, g.stack_alloc);
    FLINT_ASSERT(cur <= g.block + bytes);

    g.p = p;
    g.spec = spec;
    g.state = state;
    g.o = o;
    g.ctx = p->ctx;
    g.ring = _ring(p->ctx);
    g.field = (gr_ctx_is_field(p->ctx) == T_TRUE);
    g.w_loop = o->w_op[SLP_OP_LOOP_BEGIN];
    g.w_do = o->w_op[SLP_OP_DO_BEGIN];
    g.w_if = (ulong) o->w_op[SLP_OP_IF] + o->w_op[SLP_OP_ELSE];
    g.w_call = (nr_func > 0) ? o->w_op[SLP_OP_CALL] : 0;
    g.func = func;
    g.nr_func = nr_func;
    g.times = g.max_times = 1;

    spec->nr_args = 0;
    spec->edge = o->edge;

    /* (a function may return elements of any ring) */
    g.nr_ret = (o->nr_ret >= 0) ? FLINT_MIN(o->nr_ret, (f != NULL) ? MAX_RET : 2)
                                : _n_randint(state, 3);
    for (k = 0; k < g.nr_ret; k++)
        g.ret_type[k] = _rand_type(&g,
                f != NULL || g.ring == RING_LIMB || _slp_ctx_nmod(p->ctx), 1);

    _declare(&g);
    _cand_init(&g);

    /* a program returning values must return on every path */
    if (!_gen_block(&g, o->nr_ins) && (g.nr_ret != 0 || _n_randint(state, 2)))
        _gen_return(&g);

    /* (guards and index arithmetic too) */
    for (k = 0; k < p->nr_ins; k++)
        if (p->ins[k].op >= SLP_OP_MOVE && _chance(&g, o->exact))
            p->ins[k].flags = SLP_INS_EXACT;

    for (t = 0; t < SLP_TYPE_COUNT; t++)
        if (g.own_pool[t])
            flint_free(g.pool[t]);
    flint_free(g.extra);
    flint_free(g.block);

    if (f != NULL)
    {
        f->p = p;
        f->nr_ret = g.nr_ret;
        memcpy(f->ret_lo, g.ret_lo, sizeof(g.ret_lo));
        memcpy(f->ret_hi, g.ret_hi, sizeof(g.ret_hi));
        f->work = p->nr_ins * g.max_times + g.work;
    }
}

void
slp_randtest(slp_t p, slp_randtest_spec_t spec, flint_rand_t state,
        slp_randtest_opts_srcptr o)
{
    slong nr = FLINT_MAX(o->nr_funcs, 0), k;
    slp_gen_func * func = flint_malloc((nr + 1) * sizeof(slp_gen_func));

    _slp_reset(p, p->ctx);

    for (k = 0; k < nr; k++)
    {
        slp_randtest_opts_struct b = *o;
        int depth = _n_randint(state, 4);

        b.nr_ins = _n_randint(state, FLINT_MAX(o->nr_ins / 2, 0) + 1);
        b.nr_scalars = _n_randint(state, FLINT_MAX(o->nr_scalars, 0) + 1);
        b.nr_arrays = 0;
        b.max_depth = FLINT_MIN(o->max_depth, depth);
        b.nr_ret = _n_randint(state, MAX_RET + 1);
        slp_randtest_spec_init(func[k].spec);
        _randtest(slp_func_body(p, slp_func_new(p)), func[k].spec, state, &b, func, k, func + k);
    }

    _randtest(p, spec, state, o, func, nr, NULL);

    for (k = 0; k < nr; k++)
        slp_randtest_spec_clear(func[k].spec);
    flint_free(func);
}

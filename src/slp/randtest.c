/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <string.h>
#include "ulong_extras.h"
#include "fmpz.h"
#include "gr.h"
#include "slp.h"

/* The generator keeps, for every value, what it may be at run time, given
 * the spec: a range [lo, hi] for Z64, and (over Z) a bound hi on the bits
 * of MAIN values.  Before an op that could be undefined or fail for its
 * operands, it guards them: Z64 operands are masked (AND) or shifted
 * (DIV_2EXP) into a smaller range, divisors are made nonzero (SEL or OR),
 * and so on.  Over the limb ring and finite rings, MAIN values need no
 * bounds.  For MAIN values over the limb ring and Z, lo holds facts
 * (MAIN_NZ, MAIN_ODD) that spare guards. */

#define MAIN_NZ  1               /* known to be nonzero */
#define MAIN_ODD 2               /* known to be odd */

#define CONST_PERMILLE 100      /* operands that are new constants */
#define SINK_PERMILLE 750       /* stores and returns of unused values */

/* Rings *********************************************************************/

#define RING_LIMB   0
#define RING_Z      1
#define RING_FINITE 2

static int
_ring(gr_ctx_t ctx)
{
    if (ctx->which_ring == GR_CTX_LIMB)
        return RING_LIMB;
    if (ctx->which_ring == GR_CTX_FMPZ)
        return RING_Z;
    if (gr_ctx_is_finite(ctx) == T_TRUE)
        return RING_FINITE;

    flint_throw(FLINT_ERROR, "slp_randtest: unsupported ring\n");
}

/* Whether the generator can emit op on operands of type t over the ring. */
static int
_op_ok(slp_op_t op, int t, int ring, int field)
{
    slp_op_info_srcptr info = slp_op_info + op;

    if (op < SLP_OP_MOVE)
        return 0;

    if (!(SLP_TYPE_MASK(t) & info->types))
        return 0;

    if (t != SLP_MAIN || ring == RING_LIMB)
        return 1;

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

    o->w_type[SLP_Z64] = 10;
    o->w_type[SLP_CARRY] = 4;
    o->w_type[SLP_MAIN] = 20;

    for (op = SLP_OP_MOVE; op < SLP_OP_COUNT; op++)
        for (t = 0; t < SLP_TYPE_COUNT; t++)
            if (_op_ok(op, t, ring, field))
                o->w_op[op] = 10;

    o->w_op[SLP_OP_MOVE] = 2;
    o->w_op[SLP_OP_SEL] = 5;
    o->w_op[SLP_OP_LOAD] = 10;
    o->w_op[SLP_OP_STORE] = 10;

    if (preset == SLP_RAND_LOOP || preset == SLP_RAND_NEST || preset == SLP_RAND_MIXED)
        o->w_op[SLP_OP_LOOP_BEGIN] = 2;

    if (preset == SLP_RAND_BRANCHY || preset == SLP_RAND_MIXED)
    {
        o->w_op[SLP_OP_IF] = 2;
        o->w_op[SLP_OP_ELSE] = 2;
        o->w_op[SLP_OP_RETURN] = 1;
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
    char * used;
    slong alloc;

    slp_val * pool[SLP_TYPE_COUNT];     /* values that may be operands */
    slong nr_pool[SLP_TYPE_COUNT];
    slong alloc_pool[SLP_TYPE_COUNT];

    /* weighted choice of the next instruction */
    uint16_t * cand_op;
    uint8_t * cand_type;
    ulong * cand_w;
    slong nr_cand;
    ulong total_w;

    int nr_ret;
    uint8_t ret_type[2];
}
slp_gen;

/* Records what v may be, and makes room for it. */
static void
_info(slp_gen * g, slp_val v, int64_t lo, int64_t hi)
{
    if ((slong) v >= g->alloc)
    {
        slong n = FLINT_MAX(2 * g->alloc, (slong) v + 16);

        g->lo = flint_realloc(g->lo, n * sizeof(int64_t));
        g->hi = flint_realloc(g->hi, n * sizeof(int64_t));
        g->used = flint_realloc(g->used, n);
        g->alloc = n;
    }

    /* MAIN values are only bounded over Z, and have facts only over the
       limb ring and Z */
    if (g->p->vals[v].type == SLP_MAIN && g->ring != RING_Z)
        hi = 0;
    if (g->p->vals[v].type == SLP_MAIN && g->ring == RING_FINITE)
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
        g->alloc_pool[t] = FLINT_MAX(16, 2 * g->alloc_pool[t]);
        g->pool[t] = flint_realloc(g->pool[t], g->alloc_pool[t] * sizeof(slp_val));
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
    return n_randint(g->state, 1000) < permille;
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
        int b = n_randint(state, 2) ? n_randint(state, 9) : n_randint(state, 64);
        int64_t lo = n_randint(state, 3) ? -_mask(b) - 1 : 0;

        return _z64_const(g, _slp_randtest_z64(state, lo, _mask(b), g->o->edge));
    }
    else if (t == SLP_CARRY)
    {
        v = slp_const_carry(g->p, n_randint(state, 2));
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
            bits = FLINT_MIN(g->o->max_bits, n_randint(state, 2) ? 8 : 128);
            bits = 1 + n_randint(state, bits);
        }
        _slp_randtest_main(x, state, g->ctx, bits, g->o->edge);
        if (g->ring == RING_Z)
        {
            bits = fmpz_bits(x);
            facts = (fmpz_is_zero(x) ? 0 : MAIN_NZ) | (fmpz_is_odd(x) ? MAIN_ODD : 0);
        }
        else if (g->ring == RING_LIMB)
            facts = _facts(*(ulong *) x);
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
        while (d + 1 < n && n_randint(g->state, 2))
            d++;
    }
    else
        d = n_randint(g->state, n);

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

    if (lo >= 0 || n_randint(g->state, 2))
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
    if (n_randint(g->state, 2))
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
    if (odd || (g->ring == RING_LIMB && n_randint(g->state, 2)))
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
    b = n_randint(g->state, b + 1);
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

    a = _pick(g, SLP_MAIN);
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

        case SLP_OP_NEG:
        case SLP_OP_NOT:
        case SLP_OP_CLZ:
            _room(g);
            if (op == SLP_OP_NEG) r = slp_neg(p, a);
            else if (op == SLP_OP_NOT) r = slp_not(p, a);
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
            else
            {
                b = _count(g, n_randint(g->state, 2) ? 127 : 63, &K);
            }

            _room(g);
            r = (op == SLP_OP_MUL_2EXP) ? slp_mul_2exp(p, a, b) : slp_div_2exp(p, a, b);
            _res(g, r, 0, g->hi[a] + K);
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
            if (n_randint(g->state, 2))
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

/* An index into arr: a constant, or a value reduced modulo the length. */
static slp_val
_index(slp_gen * g, slp_arr arr, int32_t * off)
{
    slp_val len = g->p->arrs[arr].len, v;

    if (g->nr_pool[SLP_Z64] == 0 || n_randint(g->state, 2))
    {
        int64_t k = n_randint(g->state, _len_min(g, arr));

        *off = (int32_t) n_randint(g->state, 7) - 3;
        return _z64_const(g, k - *off);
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

    pick = n_randint(g->state, n);
    for (k = 0; k < p->nr_arrs; k++)
        if (p->arrs[k].kind != (store ? SLP_ARR_INPUT : SLP_ARR_OUTPUT))
            if (pick-- == 0)
                return k;

    return SLP_NONE;
}

static void
_gen_load(slp_gen * g)
{
    slp_arr arr = _rand_arr(g, 0);
    slp_randtest_arg_srcptr a;
    slp_val i;
    int32_t off;

    if (arr == SLP_NONE)
        return;

    a = g->spec->args + g->p->arrs[arr].arg;
    i = _index(g, arr, &off);
    _room(g);
    if (g->p->arrs[arr].type == SLP_Z64)
        _res(g, slp_load(g->p, arr, i, off), a->lo, a->hi);
    else
        _res(g, slp_load(g->p, arr, i, off), 0, a->hi);
}

static void
_gen_store(slp_gen * g)
{
    slp_arr arr = _rand_arr(g, 1);
    slp_randtest_arg_srcptr a;
    slp_val i, v;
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

    i = _index(g, arr, &off);
    _room(g);
    slp_store(g->p, arr, i, off, v);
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

    r = n_randint(g->state, w0 + w1 + w2);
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
        int b = n_randint(state, 4) ? n_randint(state, 63) : 63;

        a->kind = SLP_RAND_ARG_RANGE;
        a->lo = n_randint(state, 3) ? -_mask(b) - 1 : 0;
        a->hi = _mask(b);
    }
    else if (t == SLP_MAIN && g->ring == RING_Z)
    {
        a->kind = SLP_RAND_ARG_BITS;
        a->hi = 1 + n_randint(state, FLINT_MIN(g->o->max_bits, 128));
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

    nr_sizes = (nr_arrays > 0) ? 1 + n_randint(state, 2) : 0;
    sizes = flint_malloc(FLINT_MAX(nr_sizes, 1) * sizeof(slp_val));

    /* declarations in random order */
    while (nr_scalars + nr_arrays + nr_sizes > 0)
    {
        ulong r = n_randint(state, nr_scalars + nr_arrays + nr_sizes);

        if (r < (ulong) nr_sizes)
        {
            int64_t m0;
            slp_val v = slp_scalar(p, SLP_Z64);

            a = _spec_push(g->spec);
            a->kind = SLP_RAND_ARG_SIZE;
            a->lo = 1 + n_randint(state, 3);
            a->mult = n_randint(state, 2) ? 1 : (1 << n_randint(state, 3));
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
            ulong kind = n_randint(state, 3);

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

        if (nr_size_vals > 0 && n_randint(state, 4))
        {
            len = sizes[n_randint(state, nr_size_vals)];
        }
        else
        {
            int64_t c = 1 + n_randint(state, 8);

            len = _z64_const(g, c);
        }

        slp_arr_len(p, k, len);
    }

    flint_free(sizes);
}

/* Driver ********************************************************************/

static void
_cand_init(slp_gen * g)
{
    const uint16_t * w = g->o->w_op;
    slong nr = 0;
    int op, t;

    g->cand_op = flint_malloc((SLP_OP_COUNT * SLP_TYPE_COUNT + 2) * sizeof(uint16_t));
    g->cand_type = flint_malloc(SLP_OP_COUNT * SLP_TYPE_COUNT + 2);
    g->cand_w = flint_malloc((SLP_OP_COUNT * SLP_TYPE_COUNT + 2) * sizeof(ulong));
    g->total_w = 0;

    for (op = SLP_OP_MOVE; op < SLP_OP_COUNT; op++)
        for (t = 0; t < SLP_TYPE_COUNT; t++)
            if (_op_ok(op, t, g->ring, g->field) && w[op] != 0 && g->o->w_type[t] != 0)
            {
                g->cand_op[nr] = op;
                g->cand_type[nr] = t;
                g->cand_w[nr] = (ulong) w[op] * g->o->w_type[t];
                g->total_w += g->cand_w[nr];
                nr++;
            }

    if (_rand_arr(g, 0) != SLP_NONE && w[SLP_OP_LOAD] != 0)
    {
        g->cand_op[nr] = SLP_OP_LOAD;
        g->cand_type[nr] = SLP_TYPE_NONE;
        g->cand_w[nr] = (ulong) w[SLP_OP_LOAD] * 10;
        g->total_w += g->cand_w[nr];
        nr++;
    }

    if (_rand_arr(g, 1) != SLP_NONE && w[SLP_OP_STORE] != 0)
    {
        g->cand_op[nr] = SLP_OP_STORE;
        g->cand_type[nr] = SLP_TYPE_NONE;
        g->cand_w[nr] = (ulong) w[SLP_OP_STORE] * 10;
        g->total_w += g->cand_w[nr];
        nr++;
    }

    g->nr_cand = nr;
}

static void
_gen_step(slp_gen * g)
{
    ulong r;
    slong k;
    slp_op_t op;

    if (g->total_w == 0)
    {
        _gen_z64(g, SLP_OP_MOVE);
        return;
    }

    r = n_randint(g->state, g->total_w);
    for (k = 0; r >= g->cand_w[k]; k++)
        r -= g->cand_w[k];

    op = (slp_op_t) g->cand_op[k];

    if (op == SLP_OP_LOAD) _gen_load(g);
    else if (op == SLP_OP_STORE) _gen_store(g);
    else if (g->cand_type[k] == SLP_Z64) _gen_z64(g, op);
    else if (g->cand_type[k] == SLP_CARRY) _gen_carry(g, op);
    else _gen_main(g, op);
}

static void
_gen_return(slp_gen * g)
{
    slp_val v[2] = { SLP_NONE, SLP_NONE };
    int k;

    if (g->nr_ret == 0 && n_randint(g->state, 2))
        return;

    for (k = 0; k < g->nr_ret; k++)
        v[k] = _pick_sink(g, g->ret_type[k]);

    _room(g);
    slp_return2(g->p, v[0], v[1]);
}

void
slp_randtest(slp_t p, slp_randtest_spec_t spec, flint_rand_t state,
        slp_randtest_opts_srcptr o)
{
    slp_gen g;
    int t, k;

    if (p->nr_ins != 0 || p->nr_vals != 0 || p->nr_args != 0)
        flint_throw(FLINT_ERROR, "slp_randtest: the program is not empty\n");

    memset(&g, 0, sizeof(slp_gen));
    g.p = p;
    g.spec = spec;
    g.state = state;
    g.o = o;
    g.ctx = p->ctx;
    g.ring = _ring(p->ctx);
    g.field = (gr_ctx_is_field(p->ctx) == T_TRUE);

    spec->nr_args = 0;
    spec->edge = o->edge;

    g.nr_ret = (o->nr_ret >= 0) ? FLINT_MIN(o->nr_ret, 2) : n_randint(state, 3);
    for (k = 0; k < g.nr_ret; k++)
        g.ret_type[k] = _rand_type(&g, g.ring == RING_LIMB, 1);

    _declare(&g);
    _cand_init(&g);

    while (p->nr_ins + 1 < o->nr_ins)
        _gen_step(&g);

    _gen_return(&g);

    flint_free(g.lo);
    flint_free(g.hi);
    flint_free(g.used);
    for (t = 0; t < SLP_TYPE_COUNT; t++)
        flint_free(g.pool[t]);
    flint_free(g.cand_op);
    flint_free(g.cand_type);
    flint_free(g.cand_w);
}

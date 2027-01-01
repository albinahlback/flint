/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "ulong_extras.h"
#include "nmod.h"
#include "fmpz.h"
#include "gr.h"
#include "slp.h"
#include <string.h>

/* Samplers ******************************************************************/

/* A random value in [lo, hi]: an edge value with probability edge / 1000,
 * otherwise uniform or from n_randtest. */
int64_t
_slp_randtest_z64(flint_rand_t state, int64_t lo, int64_t hi, int edge)
{
    uint64_t span = (uint64_t) hi - (uint64_t) lo;
    uint64_t x;

    if (n_randint(state, 1000) < (ulong) edge)
    {
        int64_t c[8];
        int64_t y;

        c[0] = lo;
        c[1] = hi;
        c[2] = 0;
        c[3] = 1;
        c[4] = -1;
        c[5] = (lo < hi) ? lo + 1 : lo;
        c[6] = (lo < hi) ? hi - 1 : hi;
        c[7] = (hi >= 0 && lo < 0) ? -(hi / 2) : lo + (int64_t) (span / 2);

        y = c[n_randint(state, 8)];
        if (lo <= y && y <= hi)
            return y;
    }

    if (n_randint(state, 2))
    {
        x = n_randtest(state);
        if (span != UINT64_MAX)
            x %= span + 1;
    }
    else
        x = n_randint(state, span + 1);

    return (int64_t) ((uint64_t) lo + x);
}

/* A random multiple of mult in [lo, hi], which must contain one. */
int64_t
_slp_randtest_size(flint_rand_t state, int64_t lo, int64_t hi, int32_t mult, int edge)
{
    int64_t m0, m1, count;

    m0 = (lo <= 0) ? 0 : ((lo + mult - 1) / mult) * mult;
    m1 = (hi / mult) * mult;
    count = (m1 - m0) / mult + 1;

    if (n_randint(state, 1000) < (ulong) edge)
        return n_randint(state, 2) ? m0 : m1;

    return m0 + mult * (int64_t) n_randint(state, count);
}

/* A random element of ctx; over Z, with absolute value < 2^bits. */
void
_slp_randtest_main(gr_ptr x, flint_rand_t state, gr_ctx_t ctx, slong bits, int edge)
{
    int use_edge = (n_randint(state, 1000) < (ulong) edge);

    if (ctx->which_ring == GR_CTX_LIMB)
    {
        /* (of the width w: 0, 1, 2, -1, -2, 2^(w - 1) and its neighbours) */
        ulong h = UWORD(1) << (_slp_ctx_limb(ctx) - 1);
        ulong c[8] = { 0, 1, 2, UWORD_MAX, UWORD_MAX - 1, h, h - 1, h + 1 };
        ulong y;

        if (use_edge) y = c[n_randint(state, 8)];
        else if (n_randint(state, 2)) y = n_randtest(state);
        else y = n_randlimb(state);

        GR_MUST_SUCCEED(gr_set_ui(x, y, ctx));
    }
    else if (ctx->which_ring == GR_CTX_FMPZ)
    {
        fmpz * f = x;

        if (use_edge)
        {
            switch (n_randint(state, 8))
            {
                case 0: fmpz_zero(f); break;
                case 1: fmpz_one(f); break;
                case 2: fmpz_set_si(f, COEFF_MAX); break;
                case 3: fmpz_set_si(f, COEFF_MAX); fmpz_add_ui(f, f, 1); break;
                case 4: fmpz_one_2exp(f, FLINT_BITS - 2); break;
                case 5: fmpz_set_ui(f, UWORD_MAX); break;
                case 6: fmpz_one_2exp(f, FLINT_BITS); break;
                default: fmpz_one_2exp(f, bits); fmpz_sub_ui(f, f, 1); break;
            }

            if (n_randint(state, 2))
                fmpz_neg(f, f);

            if ((slong) fmpz_bits(f) <= bits)
                return;
        }

        fmpz_randtest(f, state, bits);
    }
    else if (_slp_ctx_float(ctx) == 32)
    {
        static const uint32_t c[16] = {
            UINT32_C(0),                        /* +0 */
            UINT32_C(0x80000000),               /* -0 */
            UINT32_C(0x3f800000),               /* 1 */
            UINT32_C(0xbf800000),               /* -1 */
            UINT32_C(0x3f000000),               /* 0.5 */
            UINT32_C(0x4b800000),               /* 2^24 */
            UINT32_C(0x3f800001),               /* 1 + 2^-23 */
            UINT32_C(0x7f800000),               /* inf */
            UINT32_C(0xff800000),               /* -inf */
            UINT32_C(0x7fc00000),               /* NaN */
            UINT32_C(0x00000001),               /* least subnormal */
            UINT32_C(0x007fffff),               /* greatest subnormal */
            UINT32_C(0x00800000),               /* least normal */
            UINT32_C(0x7f7fffff),               /* greatest finite */
            UINT32_C(0x80800000),               /* -least normal */
            UINT32_C(0xff7fffff) };             /* -greatest finite */
        uint32_t y;

        if (use_edge)
            y = c[n_randint(state, 16)];
        else if (n_randint(state, 4))
        {
            /* a modest exponent, so that sums and products stay finite */
            y = (uint32_t) n_randtest(state) & UINT32_C(0x807fffff);
            y |= (uint32_t) (127 - 20 + n_randint(state, 41)) << 23;
        }
        else
            y = (uint32_t) n_randtest(state);

        memcpy(x, &y, sizeof(y));
    }
    else if (_slp_ctx_float(ctx))
    {
        static const uint64_t c[16] = {
            UINT64_C(0),                        /* +0 */
            UINT64_C(0x8000000000000000),       /* -0 */
            UINT64_C(0x3ff0000000000000),       /* 1 */
            UINT64_C(0xbff0000000000000),       /* -1 */
            UINT64_C(0x3fe0000000000000),       /* 0.5 */
            UINT64_C(0x4340000000000000),       /* 2^53 */
            UINT64_C(0x3ff0000000000001),       /* 1 + 2^-52 */
            UINT64_C(0x7ff0000000000000),       /* inf */
            UINT64_C(0xfff0000000000000),       /* -inf */
            UINT64_C(0x7ff8000000000000),       /* NaN */
            UINT64_C(0x0000000000000001),       /* least subnormal */
            UINT64_C(0x000fffffffffffff),       /* greatest subnormal */
            UINT64_C(0x0010000000000000),       /* least normal */
            UINT64_C(0x7fefffffffffffff),       /* greatest finite */
            UINT64_C(0x8010000000000000),       /* -least normal */
            UINT64_C(0xffefffffffffffff) };     /* -greatest finite */
        uint64_t y;

        if (use_edge)
            y = c[n_randint(state, 16)];
        else if (n_randint(state, 4))
        {
            /* a modest exponent, so that sums and products stay finite */
            y = n_randtest(state) & UINT64_C(0x800fffffffffffff);
            y |= (uint64_t) (1023 - 40 + n_randint(state, 81)) << 52;
        }
        else
            y = n_randtest(state);

        memcpy(x, &y, sizeof(y));
    }
    else if (_slp_ctx_nmod(ctx) && n_randint(state, 2))
    {
        /* (uniform, or 0, 1, n - 1, n - 2, n / 2 or n / 2 + 1) */
        ulong n = NMOD_CTX(ctx).n;
        ulong c[6] = { 0, 1, n - 1, n - 2, n / 2, n / 2 + 1 };

        _slp_word_set(x, (use_edge ? c[n_randint(state, 6)] : n_randlimb(state)) % n, ctx->sizeof_elem);
    }
    else
    {
        if (use_edge)
        {
            switch (n_randint(state, 3))
            {
                case 0: GR_MUST_SUCCEED(gr_zero(x, ctx)); break;
                case 1: GR_MUST_SUCCEED(gr_one(x, ctx)); break;
                default: GR_MUST_SUCCEED(gr_neg_one(x, ctx)); break;
            }
        }
        else
            GR_MUST_SUCCEED(gr_randtest(x, state, ctx));
    }
}

ulong
_slp_randtest_modulus(flint_rand_t state)
{
    ulong n;

    switch (n_randint(state, 4))
    {
        /* near the greatest n with n^3 < 2^64, or up to 1.6 times that */
        case 0:
            n = UWORD(2642245) - 8 + n_randint(state, n_randint(state, 2) ? 17 : 1600000);
            break;
        /* near 2^k */
        case 1:
            n = (UWORD(1) << n_randint(state, FLINT_BITS)) + n_randint(state, 9) - 4;
            break;
        case 2:
            n = n_randtest_prime(state, 0);
            break;
        /* of any number of bits */
        default:
            n = n_randlimb(state) >> n_randint(state, FLINT_BITS);
            break;
    }

    return (n == 0) ? 1 : n;
}

void
_slp_randtest_nmod(gr_ctx_t ctx, flint_rand_t state)
{
    ulong n = n_randint(state, 2) ? n_randtest_prime(state, 0) : n_randtest_not_zero(state);

    if (n_randint(state, 2))
    {
        /* (2^32 has the low bits 0) */
        n = (n > UINT32_MAX) ? (uint32_t) n | 1 : n;
        GR_MUST_SUCCEED(gr_ctx_init_nmod32(ctx, n));
    }
    else
        GR_MUST_SUCCEED(gr_ctx_init_nmod(ctx, n));
}

void
_slp_randtest_words(slp_t p, flint_rand_t state)
{
    slong k;

    for (k = 0; k < p->nr_arrs; k++)
        if (n_randint(state, 4) != 0)
            /* (or not, if it does not fit) */
            (void) slp_arr_word(p, (slp_arr) k, 8 << n_randint(state, 4));
    if (_slp_form_fits(p->ctx))
        for (k = 0; k < p->nr_arrs; k++)
            if (p->arrs[k].type == SLP_MAIN)
                p->args[p->arrs[k].arg].form = n_randint(state, 2) ? SLP_FORM_MONTGOMERY : SLP_FORM_PLAIN;
}

/* Draws one value of the given type, as described by a. */
static void
_draw(void * x, uint8_t type, slp_randtest_arg_srcptr a, flint_rand_t state,
        gr_ctx_t ctx, int edge)
{
    if (type == SLP_Z64)
    {
        if (a->kind == SLP_RAND_ARG_SIZE)
            *(int64_t *) x = _slp_randtest_size(state, a->lo, a->hi, a->mult, edge);
        else
            *(int64_t *) x = _slp_randtest_z64(state, a->lo, a->hi, edge);
    }
    else if (type == SLP_CARRY)
        *(int *) x = n_randint(state, 2);
    else
        _slp_randtest_main(x, state, ctx, a->hi, edge);
}

/* Arguments *****************************************************************/

void
slp_randtest_args_init(slp_randtest_args_t a, const slp_t p)
{
    slong k;

    a->nr_args = p->nr_args;
    a->ctx = p->ctx;
    a->ptr = flint_calloc(FLINT_MAX(p->nr_args, 1), sizeof(void *));
    a->len = flint_calloc(FLINT_MAX(p->nr_args, 1), sizeof(slong));
    a->type = flint_malloc(FLINT_MAX(p->nr_args, 1));
    a->is_array = flint_malloc(FLINT_MAX(p->nr_args, 1));
    a->word = flint_calloc(FLINT_MAX(p->nr_args, 1), 1);

    for (k = 0; k < p->nr_args; k++)
    {
        slp_arg_srcptr g = p->args + k;

        a->is_array[k] = g->is_array;
        a->type[k] = g->is_array ? p->arrs[g->idx].type : p->vals[g->idx].type;

        if (g->is_array)
        {
            a->word[k] = g->word;
            continue;
        }

        if (a->type[k] == SLP_Z64) a->ptr[k] = flint_calloc(1, sizeof(int64_t));
        else if (a->type[k] == SLP_CARRY) a->ptr[k] = flint_calloc(1, sizeof(int));
        else a->ptr[k] = gr_heap_init(p->ctx);
    }
}

/* An array of n elements for argument k. */
static void *
_init_vec(const slp_randtest_args_struct * a, slong k, slong n)
{
    if (a->word[k] != 0)
        return flint_calloc(FLINT_MAX(n, 1), a->word[k] / 8);
    if (a->type[k] == SLP_MAIN)
        return gr_heap_init_vec(n, a->ctx);
    return flint_malloc(FLINT_MAX(n, 1) * sizeof(int64_t));
}

static void
_clear_arg(slp_randtest_args_t a, slong k)
{
    if (a->type[k] == SLP_MAIN && a->word[k] == 0)
    {
        if (a->is_array[k]) gr_heap_clear_vec(a->ptr[k], a->len[k], a->ctx);
        else gr_heap_clear(a->ptr[k], a->ctx);
    }
    else
        flint_free(a->ptr[k]);

    a->ptr[k] = NULL;
    a->len[k] = 0;
}

void
slp_randtest_args_clear(slp_randtest_args_t a)
{
    slong k;

    for (k = 0; k < a->nr_args; k++)
        if (a->ptr[k] != NULL)
            _clear_arg(a, k);

    flint_free(a->ptr);
    flint_free(a->len);
    flint_free(a->type);
    flint_free(a->is_array);
    flint_free(a->word);
}

void
slp_randtest_args_rand(slp_randtest_args_t a, const slp_t p,
        const slp_randtest_spec_t spec, flint_rand_t state)
{
    gr_ctx_struct * ctx = p->ctx;
    slong sz = ctx->sizeof_elem;
    slong k, j;

    /* scalars first, as array lengths may be given by them, and derived
       scalars after the ones they are derived from */
    for (k = 0; k < p->nr_args; k++)
        if (!a->is_array[k] && spec->args[k].kind != SLP_RAND_ARG_DERIVED)
            _draw(a->ptr[k], a->type[k], spec->args + k, state, ctx, spec->edge);

    for (k = 0; k < p->nr_args; k++)
        if (!a->is_array[k] && spec->args[k].kind == SLP_RAND_ARG_DERIVED)
            *(int64_t *) a->ptr[k] = *(int64_t *) a->ptr[spec->args[k].base]
                                     + spec->args[k].lo;

    for (k = 0; k < p->nr_args; k++)
    {
        slp_arr_info_srcptr arr;
        slp_val_info_srcptr len;
        slong n;

        if (!a->is_array[k])
            continue;

        arr = p->arrs + p->args[k].idx;
        len = p->vals + arr->len;
        if (len->kind == SLP_VAL_CONST)
            n = (slong) p->cst64[len->aux];
        else
            n = (slong) *(int64_t *) a->ptr[len->aux];
        if (arr->times != SLP_NONE)
        {
            len = p->vals + arr->times;
            n *= (len->kind == SLP_VAL_CONST) ? (slong) p->cst64[len->aux]
                                              : (slong) *(int64_t *) a->ptr[len->aux];
        }

        if (a->ptr[k] != NULL)
            _clear_arg(a, k);

        a->len[k] = n;
        a->ptr[k] = _init_vec(a, k, n);

        for (j = 0; j < n; j++)
        {
            uint64_t t = 0;
            void * x = (a->word[k] != 0) ? (void *) &t : (a->type[k] == SLP_MAIN)
                ? GR_ENTRY(a->ptr[k], j, sz)
                : (void *) ((int64_t *) a->ptr[k] + j);

            _draw(x, a->type[k], spec->args + k, state, ctx, spec->edge);
            if (a->word[k] != 0)
                _slp_word_set((char *) a->ptr[k] + j * (a->word[k] / 8), _slp_word_get(&t, sz), a->word[k] / 8);
        }
    }
}

/* Copies, comparison and printing *******************************************/

/* The address of entry j of argument k (j = 0 for a scalar). */
static void *
_entry(const slp_randtest_args_struct * a, slong k, slong j)
{
    if (a->type[k] == SLP_MAIN)
        return GR_ENTRY(a->ptr[k], j, a->word[k] ? a->word[k] / 8 : a->ctx->sizeof_elem);
    if (a->type[k] == SLP_Z64)
        return (int64_t *) a->ptr[k] + j;
    return (int *) a->ptr[k] + j;
}

static void
_check_signature(const slp_randtest_args_struct * a, const slp_randtest_args_struct * b)
{
    slong k;

    if (a->nr_args != b->nr_args || a->ctx != b->ctx)
        flint_throw(FLINT_ERROR, "slp_randtest_args: different signatures\n");

    for (k = 0; k < a->nr_args; k++)
        if (a->type[k] != b->type[k] || a->is_array[k] != b->is_array[k] || a->word[k] != b->word[k])
            flint_throw(FLINT_ERROR, "slp_randtest_args: different signatures\n");
}

void
slp_randtest_args_set(slp_randtest_args_t b, const slp_randtest_args_t a)
{
    slong k, j, n;

    if (a == b)
        return;

    _check_signature(a, b);

    for (k = 0; k < a->nr_args; k++)
    {
        n = a->is_array[k] ? a->len[k] : 1;

        if (a->is_array[k] && a->ptr[k] == NULL)
        {
            if (b->ptr[k] != NULL)
                _clear_arg(b, k);
            continue;
        }

        if (a->is_array[k] && (b->ptr[k] == NULL || b->len[k] != n))
        {
            if (b->ptr[k] != NULL)
                _clear_arg(b, k);

            b->len[k] = n;
            b->ptr[k] = _init_vec(b, k, n);
        }

        for (j = 0; j < n; j++)
        {
            if (a->word[k] != 0)
                memcpy(_entry(b, k, j), _entry(a, k, j), a->word[k] / 8);
            else if (a->type[k] == SLP_MAIN)
                GR_MUST_SUCCEED(gr_set(_entry(b, k, j), _entry(a, k, j), a->ctx));
            else if (a->type[k] == SLP_Z64)
                *(int64_t *) _entry(b, k, j) = *(int64_t *) _entry(a, k, j);
            else
                *(int *) _entry(b, k, j) = *(int *) _entry(a, k, j);
        }
    }
}

/* Whether the MAIN values x and y are the same: over a float ring, with
 * the same bits or both NaN (whose bits are unspecified), so that -0 and +0
 * differ. */
static int
_main_same(gr_srcptr x, gr_srcptr y, gr_ctx_t ctx)
{
    if (!_slp_ctx_float(ctx))
        return gr_equal(x, y, ctx) == T_TRUE;

    return _slp_float_same_n(_slp_word_get(x, ctx->sizeof_elem),
                             _slp_word_get(y, ctx->sizeof_elem), _slp_ctx_float(ctx));
}

int
slp_randtest_args_equal(const slp_randtest_args_t a, const slp_randtest_args_t b)
{
    slong k, j, n;

    _check_signature(a, b);

    for (k = 0; k < a->nr_args; k++)
    {
        if (a->is_array[k] && a->len[k] != b->len[k])
            return 0;
        if (a->is_array[k] && (a->ptr[k] == NULL) != (b->ptr[k] == NULL))
            return 0;
        if (a->is_array[k] && a->ptr[k] == NULL)
            continue;

        n = a->is_array[k] ? a->len[k] : 1;
        for (j = 0; j < n; j++)
        {
            int eq;

            if (a->word[k] != 0)
                eq = (memcmp(_entry(a, k, j), _entry(b, k, j), a->word[k] / 8) == 0);
            else if (a->type[k] == SLP_MAIN)
                eq = _main_same(_entry(a, k, j), _entry(b, k, j), a->ctx);
            else if (a->type[k] == SLP_Z64)
                eq = (*(int64_t *) _entry(a, k, j) == *(int64_t *) _entry(b, k, j));
            else
                eq = ((*(int *) _entry(a, k, j) != 0) == (*(int *) _entry(b, k, j) != 0));

            if (!eq)
                return 0;
        }
    }

    return 1;
}

void
slp_randtest_args_print(const slp_randtest_args_t a)
{
    slong k, j, n;

    for (k = 0; k < a->nr_args; k++)
    {
        flint_printf("arg %wd: ", k);

        if (a->is_array[k] && a->ptr[k] == NULL)
        {
            flint_printf("(not drawn)\n");
            continue;
        }

        n = a->is_array[k] ? a->len[k] : 1;
        if (a->is_array[k])
            flint_printf("[");

        for (j = 0; j < n; j++)
        {
            if (j != 0)
                flint_printf(", ");

            if (a->word[k] != 0)
                flint_printf("%wu", (ulong) _slp_word_get(_entry(a, k, j), a->word[k] / 8));
            else if (a->type[k] == SLP_MAIN)
                GR_MUST_SUCCEED(gr_print(_entry(a, k, j), a->ctx));
            else if (a->type[k] == SLP_Z64)
                flint_printf("%wd", (slong) *(int64_t *) _entry(a, k, j));
            else
                flint_printf("%d", *(int *) _entry(a, k, j) != 0);
        }

        flint_printf(a->is_array[k] ? "]\n" : "\n");
    }
}

/* Differential testing ******************************************************/

/* The number of values p returns; sets flt[k] to the width of value k if
 * it is a float, else to 0. */
static int
_nr_ret(int * flt, const slp_t p)
{
    slong ix, k;

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;

        if (ins->op != SLP_OP_RETURN)
            continue;

        for (k = 0; k < 2; k++)
            flt[k] = (ins->in[k] != SLP_NONE && p->vals[ins->in[k]].type == SLP_MAIN)
                        ? _slp_ctx_float(p->ctx) : 0;

        return (ins->in[0] != SLP_NONE) + (ins->in[1] != SLP_NONE);
    }

    return 0;
}

int
slp_randtest_equivalent(const slp_t p, const slp_t q,
        const slp_randtest_spec_t spec, flint_rand_t state, slong nr)
{
    slp_randtest_args_t a, b;
    int flt[2], flt_q[2], nr_ret = _nr_ret(flt, p), ok = 1, k;
    slong i;

    if (_nr_ret(flt_q, q) != nr_ret)
        return 0;

    slp_randtest_args_init(a, p);
    slp_randtest_args_init(b, q);
    _check_signature(a, b);

    for (i = 0; i < nr && ok; i++)
    {
        uint64_t ra[2] = { 0, 0 }, rb[2] = { 0, 0 };

        slp_randtest_args_rand(a, p, spec, state);
        slp_randtest_args_set(b, a);

        ok = (slp_run(ra, p, a->ptr, SLP_RUN_DEBUG) == GR_SUCCESS)
          && (slp_run(rb, q, b->ptr, SLP_RUN_DEBUG) == GR_SUCCESS)
          && slp_randtest_args_equal(a, b);

        for (k = 0; k < nr_ret && ok; k++)
            ok = flt[k] ? _slp_float_same_n(ra[k], rb[k], flt[k]) : (ra[k] == rb[k]);
    }

    slp_randtest_args_clear(a);
    slp_randtest_args_clear(b);

    return ok;
}

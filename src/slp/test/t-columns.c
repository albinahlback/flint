/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <string.h>
#include "test_helpers.h"
#include "ulong_extras.h"
#include "fmpz.h"
#include "mpn_extras.h"
#include "gr.h"
#include "slp.h"

#if defined(__aarch64__) || defined(_M_ARM64)
# define _COL_RUNS 1
#else
# define _COL_RUNS 0
#endif

typedef void (* _col_boxed_fn)(uint64_t *, void * const *);

/* A random loop summing, at each index i, terms in columns: products
 * (lo, hi) of words loaded from A[0] and A[1] (at i plus small offsets) and
 * the scalar x, words loaded, and the nd - 1 words it carries (h_1 in
 * column 0, h_2 in column 1, ...).  The sum is made by ADCs in a random
 * order, its digit 0 stored to A[2] at i, and its digits 1, ..., nd - 1
 * carried; carries out of column nd - 1 are dropped, sometimes after an
 * ASSUME that they are 0 when that holds.  nd is the least number of
 * digits that always hold the sum, or (if short) one less, so that the
 * dropped carries may be 1.  The carried words are returned (the first
 * two).  The arrays hold n + 8 words.
 *
 * At times the sum has a flaw that it may not be rewritten with (or only
 * if the flaw is harmless): a sum dropped, a sum also stored (to A[2] at
 * i + 4), a carry dropped below the top, or two words of column 0 left
 * and stored (at i and i + 5). */
static void
_col_program(slp_t p, gr_ctx_t limb, flint_rand_t state, int * exact)
{
    slp_arr A[3];
    slp_val n, len, x, zw, zc, init[3], h[3], next[3], res[3];
    slp_val words[4][24], carries[5][24];
    slong nw[4] = { 0, 0, 0, 0 }, nc[5] = { 0, 0, 0, 0, 0 };
    slong nd, nh, k, nt, steps = 0;
    int short_ = (n_randint(state, 4) == 0);
    int flaw = (n_randint(state, 3) == 0) ? 1 + (int) n_randint(state, 4) : 0, split = 0;
    fmpz_t total, t, cap;
    slp_loop l;

    fmpz_init(total);
    fmpz_init(t);
    fmpz_init(cap);

    slp_init(p, limb);
    slp_fit_length(p, 256, 512, 64);
    A[0] = slp_input(p, SLP_MAIN);
    A[1] = slp_input(p, SLP_MAIN);
    A[2] = slp_output(p, SLP_MAIN);
    n = slp_scalar(p, SLP_Z64);
    len = slp_scalar(p, SLP_Z64);
    x = slp_scalar(p, SLP_MAIN);
    for (k = 0; k < 3; k++)
        slp_arr_len(p, A[k], len);
    zw = slp_const_main(p, (ulong []) { 0 });
    zc = slp_const_carry(p, 0);

    /* the terms, and the least nd with total + B^(nd - 1) - 1 < B^nd */
    nt = 1 + n_randint(state, 5);
    {
        slong np = 0, nl = 0;

        for (k = 0; k < nt; k++)
            if (n_randint(state, 3) != 0)
                np++;
            else
                nl++;
        fmpz_set_ui(t, UWORD_MAX);
        fmpz_mul(t, t, t);
        fmpz_mul_ui(total, t, np);
        fmpz_set_ui(t, UWORD_MAX);
        fmpz_addmul_ui(total, t, nl);
        for (nd = 2; ; nd++)
        {
            fmpz_one(cap);
            fmpz_mul_2exp(cap, cap, 64 * (nd - 1));
            fmpz_sub_ui(cap, cap, 1);
            fmpz_add(cap, cap, total);
            if (fmpz_bits(cap) <= (flint_bitcnt_t) (64 * nd))
                break;
        }
        *exact = !short_ || nd == 2;
        if (short_ && nd > 2)
            nd--;
        nh = nd - 1;

        for (k = 0; k < nh; k++)
            init[k] = n_randint(state, 2) ? zw : x;
        l = slp_loop_begin(p, n, (int32_t) n_randint(state, 3), 1, nh, init);
        for (k = 0; k < nh; k++)
        {
            h[k] = slp_loop_carried(l, k);
            words[k][nw[k]++] = h[k];
        }

        for (k = 0; k < np; k++)
        {
            slp_val a = slp_load(p, A[n_randint(state, 2)], l.index, (int32_t) n_randint(state, 4)), lo, hi;

            if (n_randint(state, 2))
                a = slp_load(p, A[0], l.index, 0);
            slp_mulfull(p, &lo, &hi, a, n_randint(state, 2) ? x : slp_load(p, A[1], l.index, 1));
            words[0][nw[0]++] = lo;
            /* (the high half in column 0 at times: less to sum) */
            if (n_randint(state, 8) == 0)
                words[0][nw[0]++] = hi;
            else
                words[1][nw[1]++] = hi;
        }
        for (k = 0; k < nl; k++)
            words[0][nw[0]++] = slp_load(p, A[n_randint(state, 2)], l.index, (int32_t) n_randint(state, 4));
    }

    /* summed in a random order, column by column, until a word each */
    for (;;)
    {
        slong col, a, b, c;
        slp_val s, cy;

        for (col = 0; col < nd && nw[col] + nc[col] < 2 && !(nw[col] == 0 && nc[col] == 1); col++)
            ;
        if (col == nd || ++steps > 200)
            break;

        /* a random column with work, the lowest at times */
        do
            k = n_randint(state, nd);
        while (n_randint(state, 3) != 0 && nw[k] + nc[k] < 2 && !(nw[k] == 0 && nc[k] == 1));
        if (nw[k] + nc[k] >= 2 || (nw[k] == 0 && nc[k] == 1))
            col = k;

        if (nw[col] >= 2)
        {
            a = n_randint(state, nw[col]);
            s = words[col][a];
            words[col][a] = words[col][--nw[col]];
            b = n_randint(state, nw[col]);
            cy = words[col][b];
            words[col][b] = words[col][--nw[col]];
            c = (nc[col] > 0 && n_randint(state, 2)) ? n_randint(state, nc[col]) : -1;
            slp_adc(p, &s, &cy, s, cy, (c >= 0) ? carries[col][c] : zc);
            if (c >= 0)
                carries[col][c] = carries[col][--nc[col]];
        }
        else if (nw[col] == 1)
        {
            c = n_randint(state, nc[col]);
            slp_adc(p, &s, &cy, words[col][0], zw, carries[col][c]);
            carries[col][c] = carries[col][--nc[col]];
            nw[col] = 0;
        }
        else
        {
            c = n_randint(state, nc[col]);
            slp_adc(p, &s, &cy, zw, zw, carries[col][c]);
            carries[col][c] = carries[col][--nc[col]];
        }
        if (flaw == 1 && n_randint(state, 3) == 0)
            flaw = 0;                   /* (the sum dropped) */
        else
            words[col][nw[col]++] = s;
        if (flaw == 2)
        {
            slp_store(p, A[2], l.index, 4, s);
            flaw = 0;
        }

        /* two words of column 0 left */
        if (flaw == 4 && nw[0] == 2 && nc[0] == 0)
        {
            slp_store(p, A[2], l.index, 0, words[0][0]);
            slp_store(p, A[2], l.index, 5, words[0][1]);
            nw[0] = 0;
            split = 1;
            flaw = 0;
        }

        /* the carry out: up a column, or dropped above the top */
        if (flaw == 3 && col + 1 < nd)
            flaw = 0;                   /* (dropped) */
        else if (col + 1 < nd)
            carries[col + 1][nc[col + 1]++] = cy;
        else if (*exact && n_randint(state, 2))
            slp_assume(p, slp_not(p, cy));
    }

    if (!split)
        slp_store(p, A[2], l.index, 0, (nw[0] > 0) ? words[0][0] : zw);
    for (k = 0; k < nh; k++)
        next[k] = (nw[k + 1] > 0) ? words[k + 1][0] : zw;
    slp_loop_end(p, l, next, res);
    if (nh >= 2)
        slp_return2(p, res[0], res[1]);
    else
        slp_return(p, res[0]);

    fmpz_clear(total);
    fmpz_clear(t);
    fmpz_clear(cap);
}

/* Whether v is a constant 0 of p (a word or a carry). */
static int
_col_is_zero(slp_srcptr p, slp_val v)
{
    const slp_val_info_struct * info = p->vals + v;

    if (info->kind != SLP_VAL_CONST)
        return 0;
    if (info->type != SLP_MAIN)
        return p->cst64[info->aux] == 0;
    return *(const ulong *) GR_ENTRY(p->cst, info->aux, p->ctx->sizeof_elem) == 0;
}

/* The program p after the passes before _slp_columns, and then (into q)
 * after it: returns what it returns. */
static slong
_col_passes(slp_t q, slp_compiler_t c, slp_arena_struct * a, const slp_t p)
{
    slp_compiler_optimize(c, p);
    _slp_arena_reset(a);
    _slp_reset(&c->tmp, p->ctx);
    if (_slp_unroll(&c->tmp, &c->work, 1, 4, 0, 0, a) != 0)
        FLINT_SWAP(slp_struct, c->work, c->tmp);
    _slp_arena_reset(a);
    return _slp_columns(q, &c->work, 1, a);
}

/* rp, ap, n, b -> rp + ap b, the carry limb, carrying it (with ASSUMEs
 * for its carries if assume, as p-bench's addmul_1a, else as its
 * addmul_1) */
static void
_col_addmul(slp_t p, gr_ctx_t limb, int assume)
{
    slp_arr rp, ap;
    slp_val nv, bv, zl, zc, h, a, r, lo, hi, s, c1, t, c2, h1, z1, h2, z2, res;
    slp_loop l;

    slp_init(p, limb);
    slp_fit_length(p, 32, 64, 8);
    rp = slp_inplace(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    bv = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, rp, nv);
    slp_arr_len(p, ap, nv);
    zl = slp_const_main(p, (ulong []) { 0 });
    zc = slp_const_carry(p, 0);

    l = slp_loop_begin(p, nv, 1, 1, 1, &zl);
    h = slp_loop_carried(l, 0);
    a = slp_load(p, ap, l.index, 0);
    r = slp_load(p, rp, l.index, 0);
    slp_mulfull(p, &lo, &hi, a, bv);
    slp_adc(p, &s, &c1, lo, h, zc);
    slp_adc(p, &t, &c2, r, s, zc);
    slp_store(p, rp, l.index, 0, t);
    slp_adc(p, &h1, &z1, hi, zl, c1);
    if (assume)
        slp_assume(p, slp_not(p, z1));
    slp_adc(p, &h2, &z2, h1, zl, c2);
    if (assume)
        slp_assume(p, slp_not(p, z2));
    slp_loop_end(p, l, &h2, &res);
    slp_return(p, res);
}

/* A straight sum of products a_i b_j (of a, of na words, and b, of nb, a
 * random set of them, or all; at times with the high half not a column
 * above the low one, or only one half, by MUL or MULHI) and of words of c
 * at random columns, by ADCs in a random order, column by column, until a
 * word each: its nd digits (the least that always hold it, or at times
 * one less) are stored to r, carries out of the top dropped (after an
 * ASSUME that they are 0, at times, if they are).  At times two words of
 * a column are summed first and their sum is added twice (as x + x, its
 * carry once), so that it ends one network and is an atom of the next.
 * Returns nd. */
/* Whether columns 0, ..., c are summed (a word at most each, no carry). */
static int
_col_final(const slong * nw, const slong * nc, slong c)
{
    slong k;

    for (k = 0; k <= c; k++)
        if (nw[k] > 1 || nc[k] > 0)
            return 0;
    return 1;
}

static slong
_col_products(slp_t p, gr_ctx_t limb, flint_rand_t state, slong na, slong nb, int all)
{
    slp_arr A, Bv, C, Rr;
    slp_val i0, zw, zc, a[8], b[8], words[24][48], carries[24][48];
    slong nw[24], nc[24], nd, i, j, k, steps = 0, nf, fsrc[2], fdst[2];
    int fdone[2];
    int short_ = (n_randint(state, 4) == 0), drop_some = (n_randint(state, 4) == 0);
    fmpz_t total, t;

    fmpz_init(total);
    fmpz_init(t);
    memset(nw, 0, sizeof(nw));
    memset(nc, 0, sizeof(nc));

    slp_init(p, limb);
    slp_fit_length(p, 512, 1024, 64);
    A = slp_input(p, SLP_MAIN);
    Bv = slp_input(p, SLP_MAIN);
    C = slp_input(p, SLP_MAIN);
    Rr = slp_output(p, SLP_MAIN);
    i0 = slp_const_z64(p, 0);
    slp_arr_len(p, A, slp_const_z64(p, 8));
    slp_arr_len(p, Bv, slp_const_z64(p, 8));
    slp_arr_len(p, C, slp_const_z64(p, 8));
    slp_arr_len(p, Rr, slp_const_z64(p, 24));
    zw = slp_const_main(p, (ulong []) { 0 });
    zc = slp_const_carry(p, 0);

    for (i = 0; i < FLINT_MAX(na, nb); i++)
    {
        if (i < na)
            a[i] = slp_load(p, A, i0, (int32_t) i);
        if (i < nb)
            b[i] = slp_load(p, Bv, i0, (int32_t) i);
    }

    /* the terms, and their bound */
    for (j = 0; j < nb; j++)
        for (i = 0; i < na; i++)
        {
            slp_val lo, hi;

            if (!all && n_randint(state, 6) == 0)
                continue;
            fmpz_set_ui(t, UWORD_MAX);
            fmpz_mul_2exp(t, t, 64 * (i + j));
            if (!all && n_randint(state, 8) == 0)
            {
                /* (a low half alone) */
                words[i + j][nw[i + j]++] = slp_mul(p, a[i], b[j]);
                fmpz_add(total, total, t);
                continue;
            }
            if (!all && n_randint(state, 8) == 0)
            {
                /* (a high half alone) */
                words[i + j + 1][nw[i + j + 1]++] = slp_mulhi(p, a[i], b[j]);
                fmpz_mul_2exp(t, t, 64);
                fmpz_add(total, total, t);
                continue;
            }
            /* (either way round) */
            if (n_randint(state, 2))
                slp_mulfull(p, &lo, &hi, a[i], b[j]);
            else
                slp_mulfull(p, &lo, &hi, b[j], a[i]);
            words[i + j][nw[i + j]++] = lo;
            fmpz_set_ui(t, UWORD_MAX);
            if (n_randint(state, 16) != 0)
            {
                words[i + j + 1][nw[i + j + 1]++] = hi;
                fmpz_mul(t, t, t);
                fmpz_mul_2exp(t, t, 64 * (i + j));
                fmpz_add(total, total, t);
            }
            else
            {
                /* (the high half in the column of the low half, or two
                   up: no product) */
                slong h = i + j + 2 * (slong) n_randint(state, 2);

                words[h][nw[h]++] = hi;
                fmpz_mul_2exp(t, t, 64 * (i + j));
                fmpz_add(total, total, t);
                fmpz_set_ui(t, UWORD_MAX);
                fmpz_mul_2exp(t, t, 64 * h);
                fmpz_add(total, total, t);
            }
        }
    for (k = n_randint(state, 4); k > 0; k--)
    {
        slong col = n_randint(state, na + nb);

        words[col][nw[col]++] = slp_load(p, C, i0, (int32_t) n_randint(state, 8));
        fmpz_set_ui(t, UWORD_MAX);
        fmpz_mul_2exp(t, t, 64 * col);
        fmpz_add(total, total, t);
    }
    /* a sum of two words, added twice */
    for (k = 0; k < 24 && n_randint(state, 3) == 0; k++)
    {
        slong col = n_randint(state, na + nb);
        slp_val x, cy;

        if (nw[col] < 2)
            continue;
        slp_adc(p, &x, &cy, words[col][nw[col] - 1], words[col][nw[col] - 2], zc);
        words[col][nw[col] - 2] = x;
        words[col][nw[col] - 1] = x;
        carries[col + 1][nc[col + 1]++] = cy;
        fmpz_set_ui(t, UWORD_MAX);
        fmpz_mul_2exp(t, t, 64 * col);
        fmpz_add(total, total, t);
        break;
    }
    /* products of a digit and a word of C, added a column or more up as
       soon as the digit is summed (a digit used by what makes a term of
       its own sum) */
    nf = (na + nb > 1) ? n_randint(state, 3) : 0;
    for (k = 0; k < nf; k++)
    {
        fsrc[k] = n_randint(state, na + nb - 1);
        fdst[k] = fsrc[k] + 1 + n_randint(state, na + nb - 1 - fsrc[k]);
        fdone[k] = 0;
        fmpz_set_ui(t, UWORD_MAX);
        fmpz_mul_2exp(t, t, 64 * fdst[k]);
        fmpz_add(total, total, t);
    }

    nd = FLINT_MAX(1, (fmpz_bits(total) + 63) / 64);
    if (short_ && nd > 1)
        nd--;
    for (k = 0; k < nf; k++)
        if (fsrc[k] >= nd)
            fdone[k] = 1;

    /* summed in a random order, the lowest column at times */
    for (;;)
    {
        slong col, x, y, cc;
        slp_val s, cy;

        for (k = 0; k < nf; k++)
        {
            slong k2;

            for (k2 = 0; k2 < nf && (fdone[k2] || fdst[k2] > fsrc[k]); k2++)
                ;
            if (!fdone[k] && k2 == nf && _col_final(nw, nc, fsrc[k]))
            {
                slp_val dg = (nw[fsrc[k]] > 0) ? words[fsrc[k]][0] : zw;

                words[fdst[k]][nw[fdst[k]]++] = slp_mul(p, dg,
                    slp_load(p, C, i0, (int32_t) n_randint(state, 8)));
                fdone[k] = 1;
            }
        }

        for (col = 0; col < nd && nw[col] + nc[col] < 2 && !(nw[col] == 0 && nc[col] == 1); col++)
            ;
        if (col == nd || ++steps > 2000)
        {
            for (k = 0; k < nf && fdone[k]; k++)
                ;
            if (k < nf && steps <= 2000)
                continue;
            break;
        }
        if (n_randint(state, 2))
        {
            k = n_randint(state, nd);
            if (nw[k] + nc[k] >= 2 || (nw[k] == 0 && nc[k] == 1))
                col = k;
        }

        if (nw[col] >= 2)
        {
            x = n_randint(state, nw[col]);
            s = words[col][x];
            words[col][x] = words[col][--nw[col]];
            y = n_randint(state, nw[col]);
            cy = words[col][y];
            words[col][y] = words[col][--nw[col]];
            cc = (nc[col] > 0 && n_randint(state, 2)) ? n_randint(state, nc[col]) : -1;
            slp_adc(p, &s, &cy, s, cy, (cc >= 0) ? carries[col][cc] : zc);
            if (cc >= 0)
                carries[col][cc] = carries[col][--nc[col]];
        }
        else
        {
            cc = n_randint(state, nc[col]);
            slp_adc(p, &s, &cy, (nw[col] == 1) ? words[col][0] : zw, zw, carries[col][cc]);
            carries[col][cc] = carries[col][--nc[col]];
            nw[col] = 0;
        }
        words[col][nw[col]++] = s;
        /* (a carry dropped below the top at times, 0 or not: the pass
           must prove it 0, or leave the sum) */
        if (col + 1 < nd)
        {
            if (!drop_some || n_randint(state, 6) != 0)
                carries[col + 1][nc[col + 1]++] = cy;
        }
        else if (!short_ && n_randint(state, 2))
            slp_assume(p, slp_not(p, cy));
    }

    for (k = 0; k < nd; k++)
        slp_store(p, Rr, i0, (int32_t) k, (nw[k] > 0) ? words[k][0] : zw);

    fmpz_clear(total);
    fmpz_clear(t);
    return nd;
}

/* r = a b, of na and nb words, row by row with the carry a word, as
 * p-bench's mul. */
static void
_col_schoolbook(slp_t p, gr_ctx_t limb, slong na, slong nb)
{
    slp_arr A, Bv, Rr;
    slp_val i0, zl, zc, a[8], b[8], r[16];
    slong i, j;

    slp_init(p, limb);
    slp_fit_length(p, 16 * na * nb + 64, 32 * na * nb + 64, 8);
    A = slp_input(p, SLP_MAIN);
    Bv = slp_input(p, SLP_MAIN);
    Rr = slp_output(p, SLP_MAIN);
    i0 = slp_const_z64(p, 0);
    slp_arr_len(p, A, slp_const_z64(p, na));
    slp_arr_len(p, Bv, slp_const_z64(p, nb));
    slp_arr_len(p, Rr, slp_const_z64(p, na + nb));
    zl = slp_const_main(p, (ulong []) { 0 });
    zc = slp_const_carry(p, 0);
    for (i = 0; i < na; i++)
        a[i] = slp_load(p, A, i0, (int32_t) i);
    for (j = 0; j < nb; j++)
        b[j] = slp_load(p, Bv, i0, (int32_t) j);

    for (j = 0; j < nb; j++)
    {
        slp_val cy = zl;

        for (i = 0; i < na; i++)
        {
            slp_val lo, hi, c, c2, u, s;

            slp_mulfull(p, &lo, &hi, a[i], b[j]);
            slp_adc(p, &s, &c, lo, cy, zc);
            slp_adc(p, &cy, &u, hi, zl, c);
            if (j == 0)
                r[i] = s;
            else
            {
                slp_adc(p, &r[i + j], &c2, r[i + j], s, zc);
                slp_adc(p, &cy, &u, cy, zl, c2);
            }
        }
        r[na + j] = cy;
    }
    for (i = 0; i < na + nb; i++)
        slp_store(p, Rr, i0, (int32_t) i, r[i]);
}

/* r[i + j] += a[i] b for i0 <= i < i1, as p-bench's mul (see _mul_row
 * there): r[c] is SLP_NONE if column c has no sum yet; the high half of
 * product i0 alone if hi_first, the low half of product i1 - 1 alone (in
 * the top column) if lo_last; the carry out goes to r[i1 + j] unless
 * lo_last. */
static void
_col_row(slp_t p, slp_val * r, const slp_val * a, slp_val b, slong j,
        slong i0, slong i1, int hi_first, int lo_last)
{
    slp_val zl = slp_const_main(p, (ulong []) { 0 }), zc = slp_const_carry(p, 0), cy = zl;
    slong i;

    if (hi_first)
        cy = slp_mulhi(p, a[i0++], b);
    for (i = i0; i < i1; i++)
    {
        slp_val lo, hi, c, c2, u, s;
        slong k = i + j;

        if (lo_last && i == i1 - 1)
        {
            slp_adc(p, &s, &u, slp_mul(p, a[i], b), cy, zc);
            if (r[k] == SLP_NONE)
                r[k] = s;
            else
                slp_adc(p, &r[k], &u, r[k], s, zc);
            return;
        }
        slp_mulfull(p, &lo, &hi, a[i], b);
        slp_adc(p, &s, &c, lo, cy, zc);
        slp_adc(p, &cy, &u, hi, zl, c);
        if (r[k] == SLP_NONE)
            r[k] = s;
        else
        {
            slp_adc(p, &r[k], &c2, r[k], s, zc);
            slp_adc(p, &cy, &u, cy, zl, c2);
        }
    }
    r[i1 + j] = cy;
}

/* The products of p-bench, of n words: kind 0 is a b (2n words), 2 is
 * a b mod B^n (n words), 3 is the high half of a b (n words, then the word
 * below: the products in columns n - 1 and up, and the high halves of
 * those in column n - 2); kinds 1, 4 and 5 are those of a^2 (the products
 * a_i a_j, i > j, doubled, and the squares added). */
static void
_col_product_kind(slp_t p, gr_ctx_t limb, slong n, int kind)
{
    slp_arr A, Bv, Rr;
    slp_val i0, zl, zc, a[8], b[8], r[16], t[16], d[16], c, u;
    int sq = (kind == 1 || kind == 4 || kind == 5);
    int part = (kind == 0 || kind == 1) ? 0 : (kind == 2 || kind == 4) ? 1 : 2;
    slong i, j, nr = (part == 0) ? 2 * n : (part == 1) ? n : n + 1;
    slong c0 = (part == 2) ? n - 1 : 0, c1 = (part == 1) ? n - 1 : 2 * n - 1;

    slp_init(p, limb);
    slp_fit_length(p, 16 * n * n + 64, 32 * n * n + 64, 8);
    A = slp_input(p, SLP_MAIN);
    Bv = slp_input(p, SLP_MAIN);
    Rr = slp_output(p, SLP_MAIN);
    i0 = slp_const_z64(p, 0);
    slp_arr_len(p, A, slp_const_z64(p, n));
    slp_arr_len(p, Bv, slp_const_z64(p, n));
    slp_arr_len(p, Rr, slp_const_z64(p, nr));
    zl = slp_const_main(p, (ulong []) { 0 });
    zc = slp_const_carry(p, 0);
    for (i = 0; i < n; i++)
    {
        a[i] = slp_load(p, A, i0, (int32_t) i);
        b[i] = sq ? a[i] : slp_load(p, Bv, i0, (int32_t) i);
    }
    for (i = 0; i < 2 * n; i++)
        r[i] = t[i] = d[i] = SLP_NONE;

    if (kind == 0)
        for (j = 0; j < n; j++)
            _col_row(p, r, a, b[j], j, 0, n, 0, 0);
    else if (kind == 2)
        for (j = 0; j < n; j++)
            _col_row(p, r, a, b[j], j, 0, n - j, 0, 1);
    else if (kind == 3)
        for (j = 0; j < n; j++)
            _col_row(p, r, a, b[j], j, FLINT_MAX(n - 2 - j, 0), n, n - 2 - j >= 0, 0);
    else
    {
        /* (as p-bench's _build_sqr_part) */
        for (j = 0; j + 1 < n; j++)
        {
            if (part == 0)
                _col_row(p, t, a, a[j], j, j + 1, n, 0, 0);
            else if (part == 1 && j + 1 <= n - 1 - j)
                _col_row(p, t, a, a[j], j, j + 1, n - j, 0, 1);
            else if (part == 2)
            {
                int h = (n - 2 - j >= j + 1);

                _col_row(p, t, a, a[j], j, h ? n - 2 - j : FLINT_MAX(j + 1, n - 1 - j), n, h, 0);
            }
        }
        c = zc;
        for (i = c0; i <= c1; i++)
            if (t[i] != SLP_NONE)
                slp_adc(p, &t[i], &c, t[i], t[i], c);
        if (n > 1 && t[c1] == SLP_NONE)
            slp_adc(p, &t[c1], &u, zl, zl, c);
        for (i = 0; i < n; i++)
        {
            int lo = (2 * i >= c0 && 2 * i <= c1), hi = (2 * i + 1 >= c0 && 2 * i + 1 <= c1);

            if (lo && hi)
                slp_mulfull(p, &d[2 * i], &d[2 * i + 1], a[i], a[i]);
            else if (lo)
                d[2 * i] = slp_mul(p, a[i], a[i]);
            else if (hi)
                d[2 * i + 1] = slp_mulhi(p, a[i], a[i]);
        }
        c = SLP_NONE;
        for (i = c0; i <= c1; i++)
        {
            if (t[i] == SLP_NONE && c == SLP_NONE)
                r[i] = d[i];
            else
                slp_adc(p, &r[i], &c, d[i], (t[i] == SLP_NONE) ? zl : t[i], (c == SLP_NONE) ? zc : c);
        }
    }

    for (i = 0; i < nr; i++)
        slp_store(p, Rr, i0, (int32_t) i,
            (part < 2) ? r[i] : (i < n) ? r[n + i] : r[n - 1]);
}

/* What kind (as above) gives: r of nr words. */
static void
_col_product_ref(ulong * r, const ulong * x, const ulong * y, slong n, int kind)
{
    ulong tp[17];
    slong i, j;

    if (kind == 0)
        mpn_mul_n(r, x, y, n);
    else if (kind == 1)
        mpn_sqr(r, x, n);
    else if (kind == 2 || kind == 4)
    {
        mpn_mul_n(tp, x, y, n);
        memcpy(r, tp, n * sizeof(ulong));
    }
    else
    {
        /* the products in columns n - 1 and up, and the high halves of
           those in column n - 2 (for kind 5, y = x) */
        memset(tp, 0, sizeof(tp));
        for (i = 0; i < n; i++)
            for (j = 0; j < n; j++)
            {
                ulong hi, lo;

                umul_ppmm(hi, lo, x[i], y[j]);
                if (i + j >= n - 1)
                {
                    mpn_add_1(tp + i + j, tp + i + j, 2 * n + 1 - i - j, lo);
                    mpn_add_1(tp + i + j + 1, tp + i + j + 1, 2 * n - i - j, hi);
                }
                else if (i + j == n - 2)
                    mpn_add_1(tp + n - 1, tp + n - 1, n + 2, hi);
            }
        memcpy(r, tp + n, n * sizeof(ulong));
        r[n] = tp[n - 1];
    }
}

/* The number of chains of ADCs of p that start while a carry of another is still to be used. */
static slong
_columns_turns(const slp_t p)
{
    slong ix, y, end = -1, r = 0;

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr x = p->ins + ix;

        if (x->op != SLP_OP_ADC)
            continue;
        if (p->vals[x->in[2]].kind != SLP_VAL_INS)
            r += (end > ix);
        for (y = ix + 1; y < p->nr_ins; y++)
            if (p->ins[y].op == SLP_OP_ADC && p->ins[y].in[2] == x->out0 + 1)
                end = FLINT_MAX(end, y);
    }
    return r;
}

TEST_FUNCTION_START(slp_columns, state)
{
    slong iter, nr_rewritten = 0, nr_rows = 0;
    gr_ctx_t limb;
    slp_arena_struct a;
    slp_compiler_t c;

    gr_ctx_init_limb(limb);
    _slp_arena_init(&a);
    slp_compiler_init(c);

    /* random sums in loops: the program after the passes, and the code,
       agree with slp_run */
    for (iter = 0; iter < 300 * flint_test_multiplier(); iter++)
    {
        slp_t p, q;
        int exact;
        slong t, nr, where, k;

        _col_program(p, limb, state, &exact);
        slp_init(q, limb);

        if (slp_verify(&where, p) != SLP_SUCCESS)
        {
            slp_print(p);
            TEST_FUNCTION_FAIL("generated program invalid at %wd\n", where);
        }

        /* the passes before, then this one (for a target keeping one or
           two carries in its flags, entering loops between their copies
           or not) */
        slp_compiler_optimize(c, p);
        _slp_arena_reset(&a);
        _slp_reset(&c->tmp, limb);
        if (_slp_unroll(&c->tmp, &c->work, 1 + (int) (iter & 1), (iter & 1) ? 8 : 4,
                    (iter & 2) ? 13 : 0, 0, &a) != 0)
            FLINT_SWAP(slp_struct, c->work, c->tmp);
        _slp_arena_reset(&a);
        nr = _slp_columns(q, &c->work, 1 + (int) (iter & 1), &a);
        if (nr != 0)
        {
            nr_rewritten++;
            if (slp_verify(&where, q) != SLP_SUCCESS)
            {
                slp_print(&c->work);
                slp_print(q);
                TEST_FUNCTION_FAIL("invalid at %wd\n", where);
            }
        }
        else if (q->nr_ins != 0)
            TEST_FUNCTION_FAIL("nothing rewritten, but q is not empty\n");

        for (t = 0; t < 4; t++)
        {
            ulong arr[3][3][40 + 8], xs = n_randtest(state);
            uint64_t ret[3][2];
            int64_t n = (int64_t) n_randint(state, 40), len = n + 8;
            slp_code_t f;
            slong j, runs = (nr != 0) ? 2 : 1;

            if (n < 2)
                n = 2 + n_randint(state, 2);        /* (the loop's min is at most 2) */
            len = n + 8;
            memset(ret, 0, sizeof(ret));
            for (j = 0; j < 40 + 8; j++)
            {
                arr[0][0][j] = n_randtest(state);
                arr[0][1][j] = n_randtest(state);
                arr[0][2][j] = n_randtest(state);
            }
            memcpy(arr[1], arr[0], sizeof(arr[0]));
            memcpy(arr[2], arr[0], sizeof(arr[0]));

            for (j = 0; j < runs; j++)
            {
                void * args[6] = { arr[j][0], arr[j][1], arr[j][2], &n, &len, &xs };

                if (slp_run(ret[j], (j == 0) ? p : q, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                {
                    slp_print(p);
                    TEST_FUNCTION_FAIL("run %wd failed (exact %d)\n", j, exact);
                }
            }
            if (runs == 2 && (memcmp(arr[0], arr[1], sizeof(arr[0])) != 0
                    || ret[0][0] != ret[1][0] || ret[0][1] != ret[1][1]))
            {
                slp_print(&c->work);
                slp_print(q);
                TEST_FUNCTION_FAIL("rewritten program disagrees (n = %wd)\n", (slong) n);
            }

            if (_COL_RUNS)
            {
                void * args[6] = { arr[2][0], arr[2][1], arr[2][2], &n, &len, &xs };

                slp_code_init(f);
                if (slp_compile(f, c, p, NULL) != SLP_SUCCESS)
                    TEST_FUNCTION_FAIL("not compiled\n");
                ((_col_boxed_fn) f->boxed)(ret[2], args);
                if (memcmp(arr[0], arr[2], sizeof(arr[0])) != 0
                        || ret[0][0] != ret[2][0] || ret[0][1] != ret[2][1])
                {
                    slp_print(p);
                    TEST_FUNCTION_FAIL("code disagrees (n = %wd)\n", (slong) n);
                }
                slp_code_clear(f);
            }
        }
        (void) k;
        slp_clear(q);
        slp_clear(p);
    }

    /* addmul_1, with and without ASSUMEs, is rewritten */
    {
        int assume;

        for (assume = 0; assume < 2; assume++)
        {
            slp_t p, q;

            _col_addmul(p, limb, assume);
            slp_init(q, limb);
            if (_col_passes(q, c, &a, p) < 1)
            {
                slp_print(&c->work);
                TEST_FUNCTION_FAIL("addmul_1 (assume %d): not rewritten\n", assume);
            }
            slp_clear(q);
            slp_clear(p);
        }
    }

    /* digit 1 stored before an atom of column 0 is loaded, on which the
       rewrite makes it depend (as the original drops the carry between,
       which an ASSUME says is 0): not rewritten, and runs as before.  The
       words are small, so that the ASSUMEs hold. */
    for (iter = 0; iter < 2; iter++)
    {
        slp_t p, q;
        slp_arr A0, A1, A2;
        slp_val n, len, zw, zc, h, x, y, z, w, t, c0, d1, c1, d0, c2, res;
        slp_loop l;
        ulong arr[2][3][16];
        uint64_t ret[2] = { 0, 0 };
        int64_t nn = 8, ll = 16;
        slong j, k;

        slp_init(p, limb);
        slp_fit_length(p, 64, 128, 16);
        A0 = slp_input(p, SLP_MAIN);
        A1 = slp_input(p, SLP_MAIN);
        A2 = slp_output(p, SLP_MAIN);
        n = slp_scalar(p, SLP_Z64);
        len = slp_scalar(p, SLP_Z64);
        slp_arr_len(p, A0, len);
        slp_arr_len(p, A1, len);
        slp_arr_len(p, A2, len);
        zw = slp_const_main(p, (ulong []) { 0 });
        zc = slp_const_carry(p, 0);
        l = slp_loop_begin(p, n, 1, 1, 1, &zw);
        h = slp_loop_carried(l, 0);
        x = slp_load(p, A0, l.index, 0);
        y = slp_load(p, A1, l.index, 0);
        z = slp_load(p, A0, l.index, 1);
        slp_adc(p, &t, &c0, x, y, zc);
        slp_adc(p, &d1, &c1, z, h, c0);
        slp_assume(p, slp_not(p, c1));
        if (iter == 0)
            slp_store(p, A2, l.index, 1, d1);       /* (before w) */
        w = slp_load(p, A1, l.index, 1);
        slp_adc(p, &d0, &c2, t, w, zc);
        slp_assume(p, slp_not(p, c2));
        slp_store(p, A2, l.index, 0, d0);
        if (iter == 1)
            slp_store(p, A2, l.index, 1, d1);
        slp_loop_end(p, l, &d1, &res);
        slp_return(p, res);

        slp_init(q, limb);
        k = _col_passes(q, c, &a, p);
        if ((iter == 0) != (k == 0))
        {
            slp_print(&c->work);
            TEST_FUNCTION_FAIL("store before an atom (%wd): %wd rewritten\n", iter, k);
        }
        for (j = 0; j < 16; j++)
            arr[0][0][j] = arr[0][1][j] = n_randint(state, UWORD(1) << 40);
        for (j = 0; j < 16; j++)
            arr[0][2][j] = 0;
        memcpy(arr[1], arr[0], sizeof(arr[0]));
        for (j = 0; j < 1 + (k != 0); j++)
        {
            void * args[5] = { arr[j][0], arr[j][1], arr[j][2], &nn, &ll };

            if (slp_run(ret + j, j ? q : p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                TEST_FUNCTION_FAIL("store before an atom (%wd): run %wd failed\n", iter, j);
        }
        if (k != 0 && (memcmp(arr[0], arr[1], sizeof(arr[0])) != 0 || ret[0] != ret[1]))
            TEST_FUNCTION_FAIL("store before an atom (%wd): disagrees\n", iter);
        slp_clear(q);
        slp_clear(p);
    }

    /* a dropped carry that is 1 when all is B - 1: the low word of the
       product (B - 1)^2 is 1, and lo + w1 + k and then + w2 carry out 1
       each, so that hi + 1 + 1 = B.  The program drops that carry, and
       must not be rewritten (with digit 2 changed). */
    {
        slp_t p, q;
        slp_arr A0, A1;
        slp_val n, len, kc, a0, xv, lo, hi, w1, w2, w3, s, cy0, s2, c2, t, u, t2, u2, t3, c3, w4, hh, d2, z, res, ini;
        slp_loop l;
        ulong in[16], out[2][16];
        uint64_t ret[2] = { 0, 0 };
        int64_t nn = 1, ll = 16;
        ulong xs = UWORD_MAX;
        slong j, k;

        slp_init(p, limb);
        slp_fit_length(p, 64, 128, 16);
        A0 = slp_input(p, SLP_MAIN);
        A1 = slp_output(p, SLP_MAIN);
        n = slp_scalar(p, SLP_Z64);
        len = slp_scalar(p, SLP_Z64);
        xv = slp_scalar(p, SLP_MAIN);
        slp_arr_len(p, A0, len);
        slp_arr_len(p, A1, len);
        ini = slp_const_carry(p, 1);
        l = slp_loop_begin(p, n, 1, 1, 1, &ini);
        kc = slp_loop_carried(l, 0);
        a0 = slp_load(p, A0, l.index, 0);
        w1 = slp_load(p, A0, l.index, 1);
        w2 = slp_load(p, A0, l.index, 2);
        w3 = slp_load(p, A0, l.index, 3);
        slp_mulfull(p, &lo, &hi, a0, xv);
        hh = slp_mulhi(p, w1, xv);
        slp_adc(p, &s, &cy0, lo, w1, kc);
        slp_adc(p, &s2, &c2, s, w2, slp_const_carry(p, 0));
        slp_adc(p, &t, &z, hi, slp_const_main(p, (ulong []) { 0 }), cy0);
        slp_adc(p, &t2, &u2, t, slp_const_main(p, (ulong []) { 0 }), c2);
        slp_adc(p, &t3, &c3, t2, w3, slp_const_carry(p, 0));
        w4 = hh;
        slp_adc(p, &d2, &u, w4, slp_const_main(p, (ulong []) { 0 }), c3);
        slp_store(p, A1, l.index, 0, s2);
        slp_store(p, A1, l.index, 1, t3);
        slp_store(p, A1, l.index, 2, d2);
        z = slp_lt(p, w1, w3);              /* (not of the network) */
        slp_loop_end(p, l, &z, &res);
        slp_return(p, slp_const_main(p, (ulong []) { 0 }));
        (void) u; (void) u2; (void) z; (void) res;

        slp_init(q, limb);
        k = _col_passes(q, c, &a, p);
        for (j = 0; j < 16; j++)
            in[j] = UWORD_MAX;
        memset(out, 0, sizeof(out));
        for (j = 0; j < 1 + (k != 0); j++)
        {
            void * args[5] = { in, out[j], &nn, &ll, &xs };

            if (slp_run(ret + j, j ? q : p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                TEST_FUNCTION_FAIL("carry 1 at B - 1: run %wd failed\n", j);
        }
        if (k != 0 && memcmp(out[0], out[1], sizeof(out[0])) != 0)
        {
            slp_print(&c->work);
            slp_print(q);
            TEST_FUNCTION_FAIL("carry 1 at B - 1: rewritten, and disagrees\n");
        }
        slp_clear(q);
        slp_clear(p);
    }

    /* straight sums of products and words, in random orders: the program
       after the passes, and the code, agree with slp_run */
    for (iter = 0; iter < 200 * flint_test_multiplier(); iter++)
    {
        slp_t p, q;
        slong na = 1 + n_randint(state, 6), nb = 1 + n_randint(state, 6), k, t, j, where;
        int all = n_randint(state, 2);

        _col_products(p, limb, state, na, nb, all);
        if (slp_verify(&where, p) != SLP_SUCCESS)
        {
            slp_print(p);
            TEST_FUNCTION_FAIL("products: generated program invalid at %wd\n", where);
        }
        slp_init(q, limb);
        k = _col_passes(q, c, &a, p);
        nr_rows += (k != 0);
        if (k != 0 && slp_verify(&where, q) != SLP_SUCCESS)
        {
            slp_print(&c->work);
            slp_print(q);
            TEST_FUNCTION_FAIL("products: invalid at %wd\n", where);
        }

        for (t = 0; t < 3; t++)
        {
            ulong x[3][8], r[3][24];
            int ones = (n_randint(state, 3) == 0);
            slp_code_t f;

            for (j = 0; j < 8; j++)
            {
                x[0][j] = ones ? UWORD_MAX : n_randtest(state);
                x[1][j] = ones ? UWORD_MAX : n_randtest(state);
                x[2][j] = ones ? UWORD_MAX : n_randtest(state);
            }
            memset(r, 0, sizeof(r));
            for (j = 0; j < 2; j++)
            {
                void * args[4] = { x[0], x[1], x[2], r[j] };

                if (j == 1 && k == 0)
                    break;
                if (slp_run(NULL, j ? q : p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                    TEST_FUNCTION_FAIL("products: run %wd failed\n", j);
            }
            if (k != 0 && memcmp(r[0], r[1], sizeof(r[0])) != 0)
            {
                slp_print(&c->work);
                slp_print(q);
                TEST_FUNCTION_FAIL("products: rewritten program disagrees\n");
            }
            if (_COL_RUNS)
            {
                void * args[4] = { x[0], x[1], x[2], r[2] };

                slp_code_init(f);
                if (slp_compile(f, c, p, NULL) != SLP_SUCCESS)
                    TEST_FUNCTION_FAIL("products: not compiled\n");
                ((_col_boxed_fn) f->boxed)(NULL, args);
                if (memcmp(r[0], r[2], sizeof(r[0])) != 0)
                {
                    slp_print(p);
                    TEST_FUNCTION_FAIL("products: code disagrees\n");
                }
                slp_code_clear(f);
            }
        }
        slp_clear(q);
        slp_clear(p);
    }
    if (nr_rows < 20 * flint_test_multiplier())
        TEST_FUNCTION_FAIL("only %wd of the sums of products rewritten\n", nr_rows);

    /* products written row by row, with the carry a word, are summed by
       rows: rewritten, with no MULFULL left but the one whose low word is
       digit 0, and as mpn_mul */
    {
        slong na, nb;

        for (na = 1; na <= 6; na++)
            for (nb = 1; nb <= 6; nb++)
            {
                slp_t p, q;
                slong k, j, nfull = 0;

                _col_schoolbook(p, limb, na, nb);
                slp_init(q, limb);
                k = _col_passes(q, c, &a, p);
                for (j = 0; j < q->nr_ins; j++)
                    nfull += (q->ins[j].op == SLP_OP_MULFULL);
                if (na * nb > 1 && (k != 1 || nfull != 1))
                {
                    slp_print(&c->work);
                    slp_print(q);
                    TEST_FUNCTION_FAIL("schoolbook %wd x %wd: %wd rewritten, %wd MULFULL\n", na, nb, k, nfull);
                }

                for (j = 0; j < 4; j++)
                {
                    ulong x[8], y[8], r[2][16], s[16];
                    slp_code_t f;
                    int ones = (j == 0);
                    slong i;

                    for (i = 0; i < 8; i++)
                    {
                        x[i] = ones ? UWORD_MAX : n_randtest(state);
                        y[i] = ones ? UWORD_MAX : n_randtest(state);
                    }
                    memset(r, 0, sizeof(r));
                    if (na >= nb)
                        mpn_mul(s, x, na, y, nb);
                    else
                        mpn_mul(s, y, nb, x, na);
                    {
                        void * args[3] = { x, y, r[0] };

                        if (slp_run(NULL, (k != 0) ? q : p, args, SLP_RUN_DEBUG) != GR_SUCCESS
                                || memcmp(r[0], s, (na + nb) * sizeof(ulong)) != 0)
                            TEST_FUNCTION_FAIL("schoolbook %wd x %wd: wrong\n", na, nb);
                    }
                    if (_COL_RUNS)
                    {
                        void * args[3] = { x, y, r[1] };

                        slp_code_init(f);
                        if (slp_compile(f, c, p, NULL) != SLP_SUCCESS)
                            TEST_FUNCTION_FAIL("schoolbook: not compiled\n");
                        ((_col_boxed_fn) f->boxed)(NULL, args);
                        if (memcmp(r[1], s, (na + nb) * sizeof(ulong)) != 0)
                            TEST_FUNCTION_FAIL("schoolbook %wd x %wd: code wrong\n", na, nb);
                        slp_code_clear(f);
                    }
                }
                slp_clear(q);
                slp_clear(p);
            }
    }

    /* the products of p-bench: rewritten, and as the references */
    {
        slong n;
        int kind;

        for (kind = 0; kind < 6; kind++)
            for (n = 1; n <= 8; n++)
            {
                slp_t p, q;
                slong k, j, nr = (kind < 2) ? 2 * n : (kind == 2 || kind == 4) ? n : n + 1;

                _col_product_kind(p, limb, n, kind);
                slp_init(q, limb);
                k = _col_passes(q, c, &a, p);
                /* (a square in two networks: the products, and their
                   double with the squares, of the first's digits) */
                if ((k == 0 && n > 1) || (kind == 1 && n > 2 && k < 2))
                {
                    slp_print(&c->work);
                    TEST_FUNCTION_FAIL("product %d of %wd: %wd rewritten\n", kind, n, k);
                }
                /* (sqrlo and sqrhi rewrite at least their products) */
                if ((kind == 4 || kind == 5) && n > 3 && k == 0)
                {
                    slp_print(&c->work);
                    TEST_FUNCTION_FAIL("product %d of %wd: %wd rewritten\n", kind, n, k);
                }

                for (j = 0; j < 6; j++)
                {
                    ulong x[8], y[8], r[2][17], s[17];
                    slp_code_t f;
                    slong i;

                    for (i = 0; i < 8; i++)
                    {
                        x[i] = (j == 0) ? UWORD_MAX : (j == 1) ? UWORD_MAX - (UWORD(1) << 32) - 1 : n_randtest(state);
                        y[i] = (j == 0) ? UWORD_MAX : (j == 1) ? UWORD_MAX - (UWORD(1) << 32) + 1 : n_randtest(state);
                    }
                    if (kind == 1 || kind == 4 || kind == 5)
                        memcpy(y, x, sizeof(x));
                    memset(r, 0, sizeof(r));
                    _col_product_ref(s, x, y, n, kind);
                    {
                        void * args[3] = { x, y, r[0] };

                        if (slp_run(NULL, (k != 0) ? q : p, args, SLP_RUN_DEBUG) != GR_SUCCESS
                                || memcmp(r[0], s, nr * sizeof(ulong)) != 0)
                        {
                            slp_print(q);
                            TEST_FUNCTION_FAIL("product %d of %wd: wrong\n", kind, n);
                        }
                    }
                    if (_COL_RUNS)
                    {
                        void * args[3] = { x, y, r[1] };

                        slp_code_init(f);
                        if (slp_compile(f, c, p, NULL) != SLP_SUCCESS)
                            TEST_FUNCTION_FAIL("product: not compiled\n");
                        ((_col_boxed_fn) f->boxed)(NULL, args);
                        if (memcmp(r[1], s, nr * sizeof(ulong)) != 0)
                            TEST_FUNCTION_FAIL("product %d of %wd: code wrong\n", kind, n);
                        slp_code_clear(f);
                    }
                }
                slp_clear(q);
                slp_clear(p);
            }
    }

    /* full products, for a target of two carries: no carry of a row goes
       into a word of its own, 0 + 0 + c, but into the high half of the
       last product of the row (hi + 0 + c, + 0 + c'), and they are right */
    {
        slong n;

        for (n = 2; n <= 8; n++)
        {
            slp_t p, q;
            slong j, nr_zz = 0;

            _col_product_kind(p, limb, n, 0);
            slp_init(q, limb);
            slp_compiler_optimize(c, p);
            _slp_arena_reset(&a);
            _slp_reset(&c->tmp, p->ctx);
            if (_slp_unroll(&c->tmp, &c->work, 2, 4, 0, 0, &a) != 0)
                FLINT_SWAP(slp_struct, c->work, c->tmp);
            _slp_arena_reset(&a);
            if (_slp_columns(q, &c->work, 2, &a) == 0)
                TEST_FUNCTION_FAIL("two carries, product of %wd: not rewritten\n", n);
            for (j = 0; j < q->nr_ins; j++)
            {
                slp_ins_srcptr x = q->ins + j;

                if (x->op == SLP_OP_ADC && _col_is_zero(q, x->in[0]) && _col_is_zero(q, x->in[1]))
                    nr_zz++;
            }
            if (nr_zz != 0)
            {
                slp_print(q);
                TEST_FUNCTION_FAIL("two carries, product of %wd: %wd sums 0 + 0 + c\n", n, nr_zz);
            }
            for (j = 0; j < 4; j++)
            {
                ulong x[8], y[8], r[16], s[16];
                slong i;
                void * args[3] = { x, y, r };

                for (i = 0; i < 8; i++)
                {
                    x[i] = (j == 0) ? UWORD_MAX : n_randtest(state);
                    y[i] = (j == 0) ? UWORD_MAX : n_randtest(state);
                }
                _col_product_ref(s, x, y, n, 0);
                if (slp_run(NULL, q, args, SLP_RUN_DEBUG) != GR_SUCCESS
                        || memcmp(r, s, 2 * n * sizeof(ulong)) != 0)
                {
                    slp_print(q);
                    TEST_FUNCTION_FAIL("two carries, product of %wd: wrong\n", n);
                }
            }
            slp_clear(q);
            slp_clear(p);
        }
    }

    /* a product of n limbs and Montgomery's reduction of it: the product and each row are
       networks of their own, though each row is made from the sum of those before; or
       the low n limbs of the product alone.  With two carries, the two chains of each row
       are made in turns, but for the first of a product, which has one (and short ones) */
    for (iter = 0; iter < 120 * flint_test_multiplier(); iter++)
    {
        slp_t p, q;
        slp_arr rp, ap, bp;
        slp_val i0, l[2][8];
        slp_words_ctx_struct o;
        slp_words_struct x, y;
        ulong m[8], top[8], u[8], v[8], r[2][8];
        slong n = 2 + n_randint(state, 5), i, j, nr, nr_turns;
        int carries = 1 + iter % 2, low = (iter % 8 >= 4);

        for (i = 0; i < n; i++)
        {
            /* (no limb with which products are simple) */
            m[i] = n_randlimb(state) | 5;
            top[i] = UWORD_MAX;
        }
        if (iter % 4 < 2)
            m[n - 1] = UWORD_MAX;

        _slp_arena_reset(&a);
        slp_init(p, limb);
        ap = slp_input(p, SLP_MAIN);
        bp = slp_input(p, SLP_MAIN);
        rp = slp_output(p, SLP_MAIN);
        slp_fit_length(p, 40, 40, 0);
        slp_arr_len(p, ap, slp_const_z64(p, n));
        slp_arr_len(p, bp, slp_const_z64(p, n));
        slp_arr_len(p, rp, slp_const_z64(p, n));
        i0 = slp_const_z64(p, 0);
        _slp_words_init(&o, p, &a);
        slp_fit_length(p, 2 * n, 2 * n, 0);
        for (i = 0; i < n; i++)
        {
            l[0][i] = slp_load(p, ap, i0, (int32_t) i);
            l[1][i] = slp_load(p, bp, i0, (int32_t) i);
        }
        _slp_words_set(&x, &o, l[0], n, NULL, 0, top, n);
        _slp_words_set(&y, &o, l[1], n, NULL, 0, top, n);
        _slp_words_mul(&x, &o, &x, &y, low ? n : 0);
        if (!low)
            _slp_words_redc(&x, &o, &x, m, n, n);
        slp_fit_length(p, n, 0, 0);
        for (i = 0; i < n; i++)
            slp_store(p, rp, i0, (int32_t) i, x.limb[i]);

        slp_init(q, limb);
        slp_compiler_optimize(c, p);
        _slp_arena_reset(&a);
        nr = _slp_columns(q, &c->work, carries, &a);
        nr_turns = _columns_turns(q);
        if (nr < (low ? 1 : n + 1) || slp_verify(NULL, q) != SLP_SUCCESS
                || nr_turns < ((carries == 1) ? 0 : low ? n - 3 : (n == 2) ? 2 : 2 * n - 1))
        {
            slp_print(p);
            TEST_FUNCTION_FAIL("%s of %wd limbs, %d carries: %wd networks, %wd in turns\n",
                    low ? "low product" : "Montgomery's reduction", n, carries, nr, nr_turns);
        }
        for (j = 0; j < 20; j++)
        {
            void * args[3] = { u, v, NULL };
            int z;

            for (i = 0; i < n; i++)
            {
                u[i] = (j == 0) ? UWORD_MAX : n_randtest(state);
                v[i] = (j == 0) ? UWORD_MAX : n_randtest(state);
            }
            for (z = 0; z < 2; z++)
            {
                args[2] = r[z];
                if (slp_run(NULL, z ? q : p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                    TEST_FUNCTION_FAIL("Montgomery's reduction: slp_run\n");
            }
            if (memcmp(r[0], r[1], n * sizeof(ulong)) != 0)
            {
                slp_print(q);
                TEST_FUNCTION_FAIL("Montgomery's reduction of %wd limbs: wrong\n", n);
            }
        }
        slp_clear(q);
        slp_clear(p);
    }

    /* (enough of them rewritten) */
    if (nr_rewritten < 30 * flint_test_multiplier())
        TEST_FUNCTION_FAIL("only %wd of the random sums rewritten\n", nr_rewritten);

    slp_compiler_clear(c);
    _slp_arena_clear(&a);
    gr_ctx_clear(limb);
    TEST_FUNCTION_END(state);
}

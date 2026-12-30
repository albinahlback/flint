/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "test_helpers.h"
#include "fmpz.h"
#include "gr.h"
#include "dfloat.h"
#include "slp.h"
#include "../jit.h"

/* Returns 1 (after printing p) if slp_verify does not give code and where. */
static int
_check_verify(const slp_t p, int code, slong where, const char * what)
{
    slong w;
    int c = slp_verify(&w, p);

    if (c == code && w == where)
        return 0;

    flint_printf("%s: got %d at %wd, expected %d at %wd\n", what, c, w, code, where);
    slp_print(p);
    return 1;
}

/* mpn_addmul_1 over the limb ring:
 *
 *      0  loop_begin   n, zero         -> i, cy
 *      1  load         a[i]            -> x
 *      2  mulfull      x, b            -> lo, hi
 *      3  adc          lo, cy, nc      -> s1, c1
 *      4  load         r[i]            -> y
 *      5  adc          s1, y, nc       -> s2, c2
 *      6  store        r[i], s2
 *      7  adc          hi, zero, c1    -> t1
 *      8  adc          t1, zero, c2    -> t2
 *      9  loop_end     t2              -> res
 *     10  return       res
 */
static void
_addmul_1(slp_t p, gr_ctx_t ctx)
{
    slp_arr r, a;
    slp_val n, b, zero, nc, i, cy, x, lo, hi, s1, c1, y, s2, c2, t1, t2, res;
    slp_loop l;
    ulong z = 0;

    slp_init(p, ctx);
    slp_fit_length(p, 16, 32, 16);

    r = slp_inplace(p, SLP_MAIN);
    a = slp_input(p, SLP_MAIN);
    n = slp_scalar(p, SLP_Z64);
    b = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, r, n);
    slp_arr_len(p, a, n);

    if (ctx->which_ring == GR_CTX_LIMB)
        zero = slp_const_main(p, &z);
    else
    {
        fmpz_t f;
        fmpz_init(f);
        zero = slp_const_main(p, f);
        fmpz_clear(f);
    }
    nc = slp_const_carry(p, 0);

    l = slp_loop_begin(p, n, 1, 1, 1, &zero);
    i = slp_loop_index(l);
    cy = slp_loop_carried(l, 0);
    x = slp_load(p, a, i, 0);
    slp_mulfull(p, &lo, &hi, x, b);
    slp_adc(p, &s1, &c1, lo, cy, nc);
    y = slp_load(p, r, i, 0);
    slp_adc(p, &s2, &c2, s1, y, nc);
    slp_store(p, r, i, 0, s2);
    slp_adc(p, &t1, NULL, hi, zero, c1);
    slp_adc(p, &t2, NULL, t1, zero, c2);
    slp_loop_end(p, l, &t2, &res);
    slp_return(p, res);
}

/* Over fmpz:
 *
 *      0  lt           n, zero         -> c
 *      1  if           c
 *      2  return       zero
 *      3  fi
 *      4  loop_begin   n               -> i
 *      5  load         r[i]            -> v
 *      6  add          v, one          -> w
 *      7  store        r[i], w
 *      8  loop_end
 *      9  return       n
 */
static void
_early_return(slp_t p, gr_ctx_t ctx)
{
    slp_arr r;
    slp_val n, zero, one, c, v, w;
    slp_loop l;
    slp_cond h;
    fmpz_t f;

    slp_init(p, ctx);
    slp_fit_length(p, 16, 32, 16);

    r = slp_inplace(p, SLP_MAIN);
    n = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, r, n);
    zero = slp_const_z64(p, 0);
    fmpz_init_set_ui(f, 1);
    one = slp_const_main(p, f);
    fmpz_clear(f);

    c = slp_lt(p, n, zero);
    h = slp_if(p, c, 0);
    slp_return(p, zero);
    slp_fi(p, h, NULL, NULL);

    l = slp_loop_begin(p, n, 1, 1, 0, NULL);
    v = slp_load(p, r, slp_loop_index(l), 0);
    w = slp_add(p, v, one);
    slp_store(p, r, slp_loop_index(l), 0, w);
    slp_loop_end(p, l, NULL, NULL);
    slp_return(p, n);
}

/* Functions, over ring:
 *
 *     $0 (x, k)  ->  x + x, k, x       $1 (x, k)  ->  x + x, by $0 in an if
 *
 * and a program that calls $1 in a loop. */
static void
_functions(slp_t p, gr_ctx_t ctx)
{
    slp_ptr g;
    slp_val v[3], r[3], c;
    slp_arr a;
    slp_loop l;
    slp_cond h;

    slp_init(p, ctx);

    slp_func_new(p);
    g = slp_func_body(p, 0);
    slp_fit_length(g, 2, 8, 8);
    v[2] = slp_scalar(g, SLP_MAIN);
    v[1] = slp_scalar(g, SLP_Z64);
    v[0] = slp_add(g, v[2], v[2]);
    slp_return_n(g, v, 3);

    slp_func_new(p);
    g = slp_func_body(p, 1);
    slp_fit_length(g, 8, 8, 8);
    v[0] = slp_scalar(g, SLP_MAIN);
    v[1] = slp_scalar(g, SLP_Z64);
    c = slp_lt(g, v[1], slp_const_z64(g, 3));       /* 0 */
    h = slp_if(g, c, 0);
    slp_call(g, r, 0, v);                           /* 2 */
    slp_return_n(g, r, 1);
    slp_else(g, h, NULL);
    slp_return_n(g, v, 1);
    slp_fi(g, h, NULL, NULL);

    slp_fit_length(p, 8, 8, 8);
    a = slp_inplace(p, SLP_MAIN);
    c = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, a, c);
    l = slp_loop_begin(p, c, 1, 1, 0, NULL);        /* 0 */
    v[1] = slp_loop_index(l);
    v[0] = slp_load(p, a, v[1], 0);
    slp_call(p, r, 1, v);                           /* 2 */
    slp_store(p, a, v[1], 0, r[0]);
    slp_loop_end(p, l, NULL, NULL);
}

TEST_FUNCTION_START(slp_verify, state)
{
    gr_ctx_t limb, zz, zn;
    slp_t p;
    slp_val c, v, w, y, res;
    slp_cond h;
    slp_loop l;
    slp_do d;
    slp_val n;

    gr_ctx_init_limb(limb);
    gr_ctx_init_fmpz(zz);
    GR_MUST_SUCCEED(gr_ctx_init_nmod(zn, 17));

    /* mpn_addmul_1 and mutations of it */
    _addmul_1(p, limb);
    if (_check_verify(p, SLP_SUCCESS, -1, "addmul_1"))
        TEST_FUNCTION_FAIL("\n");
    p->nr_ins = 10;
    if (_check_verify(p, SLP_SUCCESS, -1, "no return"))
        TEST_FUNCTION_FAIL("\n");
    slp_clear(p);

    _addmul_1(p, zz);
    if (_check_verify(p, SLP_ERR_TYPE, 2, "mulfull over fmpz"))
        TEST_FUNCTION_FAIL("\n");
    slp_clear(p);

#define MUTATE(stmt, code, where, what)                     \
    do {                                                    \
        _addmul_1(p, limb);                                 \
        stmt;                                               \
        if (_check_verify(p, code, where, what))            \
            TEST_FUNCTION_FAIL("\n");                       \
        slp_clear(p);                                       \
    } while (0)

    MUTATE(p->ins[6].in[2] = 1, SLP_ERR_ARRAY, 6, "store to input");
    MUTATE(p->ins[1].in[1] = 7, SLP_ERR_HANDLE, 1, "bad array");
    MUTATE(p->ins[1].in[0] = 3, SLP_ERR_TYPE, 1, "index of type carry");
    MUTATE(p->ins[3].in[1] = 0x0b, SLP_ERR_HANDLE, 3, "use before definition");
    MUTATE(p->ins[3].in[2] = 0x02, SLP_ERR_TYPE, 3, "carry-in of type main");
    MUTATE(p->ins[3].in[0] = 0x999, SLP_ERR_HANDLE, 3, "undefined value");
    MUTATE(p->ins[10].in[0] = 0x10, SLP_ERR_SCOPE, 10, "value used after its loop");
    MUTATE(p->ins[9].in[1] = 0x05, SLP_ERR_LOOP, 9, "loop_end naming another loop");
    MUTATE(p->ins[0].in[2] = (uint32_t) -1, SLP_ERR_LOOP, 0, "min < 0");
    MUTATE(p->ins[0].in[3] = (uint32_t) -2, SLP_ERR_LOOP, 0, "mult < 0");
    MUTATE(p->ins[2].nr_out = 1, SLP_ERR_FORMAT, 2, "wrong nr_out");
    MUTATE(p->ins[2].op = 200, SLP_ERR_FORMAT, 2, "bad opcode");
    MUTATE((p->ins[10].in[1] = p->ins[10].in[0], p->ins[10].in[0] = SLP_NONE),
            SLP_ERR_FORMAT, 10, "return of none, value");
    MUTATE(p->vals[0x07].type = SLP_Z64, SLP_ERR_TYPE, 2, "wrong output type");
    MUTATE(p->vals[0x07].aux = 3, SLP_ERR_HANDLE, 2, "output not of its instruction");
    MUTATE(p->ins[3].out0 = 0x07, SLP_ERR_HANDLE, 3, "output defined twice");
    MUTATE((p->ins[9].nr_in = p->ins[9].nr_out = 0, p->ins[9].out0 = SLP_NONE),
            SLP_ERR_LOOP, 9, "loop_end without carried");
    MUTATE(p->nr_ins = 9, SLP_ERR_LOOP, 0, "loop not closed");
    MUTATE(p->nr_ins = 8, SLP_ERR_LOOP, 0, "loop not closed, outputs undefined");
    MUTATE(p->arrs[0].len = SLP_NONE, SLP_ERR_ARRAY, -1, "array without length");
    MUTATE(p->arrs[0].len = 0x05, SLP_ERR_ARRAY, -1, "length not known at entry");
    MUTATE(p->arrs[0].kind = 7, SLP_ERR_ARRAY, -1, "bad array kind");
    MUTATE(p->arrs[0].type = SLP_CARRY, SLP_ERR_TYPE, -1, "array of carries");
    MUTATE(p->cst64[0] = 2, SLP_ERR_RANGE, -1, "carry constant 2");
    MUTATE(p->args[2].idx = 1, SLP_ERR_ARG, -1, "argument table");
    MUTATE(p->vals[p->nr_vals++] = p->vals[0x06], SLP_ERR_HANDLE, -1, "value never defined");

#undef MUTATE

    /* udivrem_2by1 is only for limbs */
    {
        gr_ctx_struct * ctxs[2] = { limb, zz };
        int k;

        for (k = 0; k < 2; k++)
        {
            slp_val hi, lo, d, dinv, q, r;

            slp_init(p, ctxs[k]);
            slp_fit_length(p, 4, 8, 0);
            hi = slp_scalar(p, SLP_MAIN);
            lo = slp_scalar(p, SLP_MAIN);
            d = slp_scalar(p, SLP_MAIN);
            dinv = slp_scalar(p, SLP_MAIN);
            slp_udivrem_2by1(p, &q, &r, hi, lo, d, dinv);
            slp_return2(p, q, r);
            if (_check_verify(p, (k == 0) ? SLP_SUCCESS : SLP_ERR_TYPE,
                              (k == 0) ? -1 : 0, "udivrem_2by1"))
                TEST_FUNCTION_FAIL("\n");

            p->ins[0].in[2] = 0x99;
            if (k == 0 && _check_verify(p, SLP_ERR_HANDLE, 0, "udivrem_2by1, undefined d"))
                TEST_FUNCTION_FAIL("\n");
            slp_clear(p);
        }
    }

    /* early return over fmpz, and mutations of it */
    _early_return(p, zz);
    if (_check_verify(p, SLP_SUCCESS, -1, "early return"))
        TEST_FUNCTION_FAIL("\n");
    p->ins[2].in[0] = 2;                    /* return main over fmpz */
    if (_check_verify(p, SLP_ERR_TYPE, 2, "return of main"))
        TEST_FUNCTION_FAIL("\n");
    p->ins[2].in[0] = 0;                    /* return n, n */
    p->ins[2].in[1] = 0;
    if (_check_verify(p, SLP_ERR_RETURN, 9, "returns of different arity"))
        TEST_FUNCTION_FAIL("\n");
    p->ins[2].in[1] = SLP_NONE;
    p->nr_ins = 9;
    if (_check_verify(p, SLP_ERR_RETURN, 8, "falling off the end"))
        TEST_FUNCTION_FAIL("\n");
    slp_clear(p);

    /* lt on main needs an ordered ring or the limb ring */
    _early_return(p, zn);
    if (_check_verify(p, SLP_SUCCESS, -1, "early return over nmod"))
        TEST_FUNCTION_FAIL("\n");
    slp_clear(p);

    slp_init(p, zn);
    slp_fit_length(p, 8, 8, 0);
    n = slp_scalar(p, SLP_MAIN);
    c = slp_lt(p, n, n);
    if (_check_verify(p, SLP_ERR_TYPE, 0, "lt over nmod"))
        TEST_FUNCTION_FAIL("\n");
    slp_clear(p);

    /* elements of Z/nZ of fewer bits in memory, if n <= 2^word: each word for a
       few n, with elements of 32 bits and of 64 in the ring */
    {
        static const ulong mods[] = { 1, 17, 256, 257, 65536, 65537, UWORD(0xffffffff), 0 };
        int i, e, word;

        for (e = 32; e <= FLINT_BITS; e *= 2)
            for (i = 0; i < 8; i++)
                for (word = 0; word <= 128; word += 8)
                {
                    /* (the last is 2^32, or 2^32 + 1, only of 64 bits) */
                    ulong m = (mods[i] != 0) ? mods[i] : (UWORD(1) << (FLINT_BITS / 2)) + (word % 16 != 0);
                    int fits = (word == e || ((word == 8 || word == 16 || word == 32) && word < e
                                && (m - 1) >> (word - 1) >> 1 == 0));
                    gr_ctx_t ctx;
                    slp_arr a, b;

                    if (mods[i] == 0 && e == 32)
                        continue;
                    if (e == 32) GR_MUST_SUCCEED(gr_ctx_init_nmod32(ctx, (unsigned int) m));
                    else gr_ctx_init_nmod(ctx, m);
                    slp_init(p, ctx);
                    a = slp_input(p, SLP_MAIN);
                    b = slp_input(p, SLP_Z64);
                    n = slp_scalar(p, SLP_MAIN);
                    slp_arr_len(p, a, slp_const_z64(p, 5));
                    slp_arr_len(p, b, slp_const_z64(p, 5));
                    if (slp_arr_word(p, a, word) != (fits ? SLP_SUCCESS : SLP_ERR_ARG)
                            || p->args[0].word != ((fits && word != e) ? word : 0)
                            || slp_arr_word(p, b, word) != SLP_ERR_ARG
                            || slp_arr_word(p, 2, word) != SLP_ERR_ARG)
                        TEST_FUNCTION_FAIL("n = %wu, %d bits, word %d\n", m, e, word);
                    if (_check_verify(p, SLP_SUCCESS, -1, "words over nmod"))
                        TEST_FUNCTION_FAIL("\n");
                    p->args[0].word = (uint8_t) word;
                    if (_check_verify(p, ((fits && word != e) || word == 0) ? SLP_SUCCESS : SLP_ERR_ARG, -1,
                                "a word over nmod"))
                        TEST_FUNCTION_FAIL("n = %wu, %d bits, word %d\n", m, e, word);
                    /* (scalars are as in the ring) */
                    p->args[0].word = 0;
                    p->args[2].word = 8;
                    if (_check_verify(p, SLP_ERR_ARG, -1, "a word of a scalar over nmod"))
                        TEST_FUNCTION_FAIL("\n");
                    slp_clear(p);
                    gr_ctx_clear(ctx);
                }
    }

    slp_init(p, zz);
    slp_fit_length(p, 8, 8, 0);
    n = slp_scalar(p, SLP_MAIN);
    c = slp_lt(p, n, n);
    if (_check_verify(p, SLP_SUCCESS, -1, "lt over fmpz"))
        TEST_FUNCTION_FAIL("\n");
    slp_clear(p);

    /* return inside a loop */
    slp_init(p, zz);
    slp_fit_length(p, 8, 8, 0);
    n = slp_scalar(p, SLP_Z64);
    c = slp_lt(p, n, n);
    l = slp_loop_begin(p, n, 1, 1, 0, NULL);
    h = slp_if(p, c, 0);
    slp_return(p, n);
    slp_fi(p, h, NULL, NULL);
    slp_loop_end(p, l, NULL, NULL);
    if (_check_verify(p, SLP_ERR_RETURN, 3, "return inside a loop"))
        TEST_FUNCTION_FAIL("\n");
    slp_clear(p);

    /* ifs with results: scope of the arms and yield types */
    slp_init(p, zz);
    slp_fit_length(p, 16, 16, 0);
    n = slp_scalar(p, SLP_Z64);
    c = slp_lt(p, n, n);                    /* 0 */
    h = slp_if(p, c, 1);                    /* 1 */
    v = slp_add(p, n, n);                   /* 2 */
    slp_else(p, h, &v);                     /* 3 */
    w = slp_sub(p, n, n);                   /* 4 */
    slp_fi(p, h, &w, &res);                 /* 5 */
    y = slp_mul(p, res, n);                 /* 6 */
    slp_return(p, y);                       /* 7 */
    if (_check_verify(p, SLP_SUCCESS, -1, "if with a result"))
        TEST_FUNCTION_FAIL("\n");

    p->ins[4].in[0] = v;
    if (_check_verify(p, SLP_ERR_SCOPE, 4, "then value used in else arm"))
        TEST_FUNCTION_FAIL("\n");
    p->ins[4].in[0] = n;

    p->ins[6].in[0] = w;
    if (_check_verify(p, SLP_ERR_SCOPE, 6, "else value used after fi"))
        TEST_FUNCTION_FAIL("\n");
    p->ins[6].in[0] = res;

    p->ins[5].in[0] = c;
    if (_check_verify(p, SLP_ERR_TYPE, 5, "yields of different types"))
        TEST_FUNCTION_FAIL("\n");
    p->ins[5].in[0] = w;

    p->ins[1].in[0] = n;
    if (_check_verify(p, SLP_ERR_TYPE, 1, "condition of type z64"))
        TEST_FUNCTION_FAIL("\n");
    p->ins[1].in[0] = c;

    p->ins[3].in[1] = 0;
    if (_check_verify(p, SLP_ERR_LOOP, 3, "else naming another if"))
        TEST_FUNCTION_FAIL("\n");
    p->ins[3].in[1] = 1;

    slp_clear(p);

    /* return not last in its arm */
    slp_init(p, zz);
    slp_fit_length(p, 8, 8, 0);
    n = slp_scalar(p, SLP_Z64);
    c = slp_lt(p, n, n);
    h = slp_if(p, c, 0);
    slp_return(p, n);
    slp_add(p, n, n);
    slp_fi(p, h, NULL, NULL);
    if (_check_verify(p, SLP_ERR_RETURN, 2, "return not last in its arm"))
        TEST_FUNCTION_FAIL("\n");
    slp_clear(p);

    slp_init(p, zz);
    slp_fit_length(p, 8, 8, 0);
    n = slp_scalar(p, SLP_Z64);
    c = slp_lt(p, n, n);
    h = slp_if(p, c, 1);
    slp_fi(p, h, &n, &res);
    if (_check_verify(p, SLP_ERR_LOOP, 2, "result without else"))
        TEST_FUNCTION_FAIL("\n");
    slp_clear(p);

    /* returning on every path through ifs:
     *
     *      0  lt   n, n -> c
     *      1  if   c
     *      2    if   c
     *      3      return  n
     *      4    else
     *      5      return  n
     *      6    fi
     *      7  else
     *      8    return  n
     *      9  fi
     */
    slp_init(p, zz);
    slp_fit_length(p, 16, 8, 0);
    n = slp_scalar(p, SLP_Z64);
    c = slp_lt(p, n, n);
    h = slp_if(p, c, 0);
    {
        slp_cond g = slp_if(p, c, 0);
        slp_return(p, n);
        slp_else(p, g, NULL);
        slp_return(p, n);
        slp_fi(p, g, NULL, NULL);
    }
    slp_else(p, h, NULL);
    slp_return(p, n);
    slp_fi(p, h, NULL, NULL);
    if (_check_verify(p, SLP_SUCCESS, -1, "every arm returns"))
        TEST_FUNCTION_FAIL("\n");

    slp_return(p, n);
    if (_check_verify(p, SLP_ERR_RETURN, 9, "return after an if that returns"))
        TEST_FUNCTION_FAIL("\n");
    p->nr_ins--;

    p->ins[8].op = SLP_OP_MOVE;             /* else arm does not return */
    p->ins[8].nr_in = 1;
    p->ins[8].nr_out = 1;
    p->ins[8].out0 = p->nr_vals;
    p->vals[p->nr_vals].type = SLP_Z64;
    p->vals[p->nr_vals].kind = SLP_VAL_INS;
    p->vals[p->nr_vals].lanes = 1;
    p->vals[p->nr_vals].aux = 8;
    p->nr_vals++;
    if (_check_verify(p, SLP_ERR_RETURN, 9, "an arm does not return"))
        TEST_FUNCTION_FAIL("\n");

    p->ins[5].op = SLP_OP_MOVE;             /* inner if does not return */
    p->ins[5].nr_in = 1;
    p->ins[5].nr_out = 1;
    p->ins[5].out0 = p->nr_vals;
    p->vals[p->nr_vals].type = SLP_Z64;
    p->vals[p->nr_vals].kind = SLP_VAL_INS;
    p->vals[p->nr_vals].lanes = 1;
    p->vals[p->nr_vals].aux = 5;
    p->nr_vals++;
    slp_return(p, n);                       /* both arms fall through to it */
    if (_check_verify(p, SLP_SUCCESS, -1, "final return after the ifs"))
        TEST_FUNCTION_FAIL("\n");
    slp_clear(p);

    /* an if without else does not return */
    slp_init(p, zz);
    slp_fit_length(p, 8, 8, 0);
    n = slp_scalar(p, SLP_Z64);
    c = slp_lt(p, n, n);
    h = slp_if(p, c, 0);
    slp_return(p, n);
    slp_fi(p, h, NULL, NULL);
    if (_check_verify(p, SLP_ERR_RETURN, 3, "if without else"))
        TEST_FUNCTION_FAIL("\n");
    slp_clear(p);

    /* do loops:
     *
     *      0  do_begin  n                  -> x
     *      1  add       x, n               -> y
     *      2  lt        y, n               -> c
     *      3  do_end    c, y               -> res
     *      4  return    res
     */
    slp_init(p, zz);
    slp_fit_length(p, 16, 16, 8);
    n = slp_scalar(p, SLP_Z64);
    d = slp_do_begin(p, 1, &n);
    v = slp_add(p, slp_do_carried(d, 0), n);
    c = slp_lt(p, v, n);
    slp_do_end(p, d, c, &v, &res);
    slp_return(p, res);
    if (_check_verify(p, SLP_SUCCESS, -1, "do loop"))
        TEST_FUNCTION_FAIL("\n");

    p->ins[3].in[0] = v;
    if (_check_verify(p, SLP_ERR_TYPE, 3, "do condition of type z64"))
        TEST_FUNCTION_FAIL("\n");
    p->ins[3].in[0] = c;

    p->ins[3].in[1] = c;
    if (_check_verify(p, SLP_ERR_TYPE, 3, "do next of the wrong type"))
        TEST_FUNCTION_FAIL("\n");
    p->ins[3].in[1] = v;

    p->ins[4].in[0] = v;
    if (_check_verify(p, SLP_ERR_SCOPE, 4, "do body value used after the loop"))
        TEST_FUNCTION_FAIL("\n");
    p->ins[4].in[0] = res;

    p->ins[3].in[2] = 1;
    if (_check_verify(p, SLP_ERR_LOOP, 3, "do_end naming another instruction"))
        TEST_FUNCTION_FAIL("\n");
    p->ins[3].in[2] = 0;

    p->ins[3].nr_out = 2;
    if (_check_verify(p, SLP_ERR_FORMAT, 3, "do_end with a wrong nr_out"))
        TEST_FUNCTION_FAIL("\n");
    p->ins[3].nr_out = 1;

    p->nr_ins = 3;
    if (_check_verify(p, SLP_ERR_LOOP, 0, "do not closed"))
        TEST_FUNCTION_FAIL("\n");
    slp_clear(p);

    /* a do closed by loop_end, a loop closed by do_end, and a return inside
       a do */
    slp_init(p, zz);
    slp_fit_length(p, 8, 8, 8);
    n = slp_scalar(p, SLP_Z64);
    d = slp_do_begin(p, 0, NULL);
    l = slp_loop_begin(p, n, 1, 1, 0, NULL);
    c = slp_lt(p, n, n);
    slp_do_end(p, d, c, NULL, NULL);
    if (_check_verify(p, SLP_ERR_LOOP, 3, "loop closed by do_end"))
        TEST_FUNCTION_FAIL("\n");
    slp_clear(p);

    slp_init(p, zz);
    slp_fit_length(p, 8, 8, 8);
    n = slp_scalar(p, SLP_Z64);
    l = slp_loop_begin(p, n, 1, 1, 0, NULL);
    d = slp_do_begin(p, 0, NULL);
    slp_loop_end(p, l, NULL, NULL);
    if (_check_verify(p, SLP_ERR_LOOP, 2, "do closed by loop_end"))
        TEST_FUNCTION_FAIL("\n");
    slp_clear(p);

    slp_init(p, zz);
    slp_fit_length(p, 8, 8, 8);
    n = slp_scalar(p, SLP_Z64);
    c = slp_lt(p, n, n);
    d = slp_do_begin(p, 0, NULL);
    h = slp_if(p, c, 0);
    slp_return(p, n);
    slp_fi(p, h, NULL, NULL);
    slp_do_end(p, d, c, NULL, NULL);
    slp_return(p, n);
    if (_check_verify(p, SLP_ERR_RETURN, 3, "return inside a do"))
        TEST_FUNCTION_FAIL("\n");
    slp_clear(p);

    /* assume takes a carry */
    slp_init(p, zz);
    slp_fit_length(p, 8, 8, 0);
    n = slp_scalar(p, SLP_Z64);
    c = slp_lt(p, n, n);
    slp_assume(p, c);
    if (_check_verify(p, SLP_SUCCESS, -1, "assume"))
        TEST_FUNCTION_FAIL("\n");
    slp_assume(p, n);
    if (_check_verify(p, SLP_ERR_TYPE, 2, "assume of a z64"))
        TEST_FUNCTION_FAIL("\n");
    slp_clear(p);

    /* seams: what a copy makes is seen only up to the next SEAM, the index
       and carried values everywhere; a SEAM is of the carried values, at
       the top of the body of a counted loop */
    {
        slp_val i, t;

#define SEAM_PROG                                                       \
        do {                                                            \
            slp_init(p, zz);                                            \
            slp_fit_length(p, 16, 32, 16);                              \
            n = slp_scalar(p, SLP_Z64);                                 \
            c = slp_lt(p, n, n);                    /* 0 */             \
            l = slp_loop_begin(p, n, 0, 1, 1, &n);  /* 1 */             \
            i = slp_loop_index(l);                                      \
            t = slp_loop_carried(l, 0);                                 \
            v = slp_add(p, t, n);                   /* 2 */             \
            slp_seam(p, l, &v, &w);                 /* 3 */             \
            y = slp_add(p, w, i);                   /* 4 */             \
            y = slp_add(p, y, t);                   /* 5 */             \
            slp_loop_end(p, l, &y, &res);           /* 6 */             \
        } while (0)

        SEAM_PROG;
        slp_return(p, res);                         /* 7 */
        if (_check_verify(p, SLP_SUCCESS, -1, "seam"))
            TEST_FUNCTION_FAIL("\n");
        p->ins[4].in[0] = v;
        if (_check_verify(p, SLP_ERR_SCOPE, 4, "value of the copy before a seam"))
            TEST_FUNCTION_FAIL("\n");
        p->ins[4].in[0] = w;
        p->ins[6].in[0] = v;
        if (_check_verify(p, SLP_ERR_SCOPE, 6, "next value of the first copy"))
            TEST_FUNCTION_FAIL("\n");
        p->ins[6].in[0] = y;
        p->ins[7].in[0] = w;
        if (_check_verify(p, SLP_ERR_SCOPE, 7, "seam value after the loop"))
            TEST_FUNCTION_FAIL("\n");
        p->ins[7].in[0] = res;
        p->ins[3].in[0] = c;
        if (_check_verify(p, SLP_ERR_TYPE, 3, "seam of another type"))
            TEST_FUNCTION_FAIL("\n");
        p->ins[3].in[0] = v;
        p->ins[3].in[1] = n;
        if (_check_verify(p, SLP_ERR_LOOP, 3, "seam naming no loop"))
            TEST_FUNCTION_FAIL("\n");
        p->ins[3].in[1] = i;
        p->ins[3].nr_in = p->ins[3].nr_out = 0;
        p->ins[3].out0 = SLP_NONE;
        if (_check_verify(p, SLP_ERR_LOOP, 3, "seam of fewer values"))
            TEST_FUNCTION_FAIL("\n");
        slp_clear(p);

        SEAM_PROG;
        slp_seam(p, l, &n, NULL);                   /* 7 */
        if (_check_verify(p, SLP_ERR_LOOP, 7, "seam after its loop"))
            TEST_FUNCTION_FAIL("\n");
        slp_clear(p);

        slp_init(p, zz);
        slp_fit_length(p, 16, 32, 16);
        n = slp_scalar(p, SLP_Z64);
        c = slp_lt(p, n, n);                        /* 0 */
        l = slp_loop_begin(p, n, 0, 1, 1, &n);      /* 1 */
        h = slp_if(p, c, 0);                        /* 2 */
        slp_seam(p, l, &n, NULL);                   /* 3 */
        slp_fi(p, h, NULL, NULL);
        slp_loop_end(p, l, &n, NULL);
        if (_check_verify(p, SLP_ERR_LOOP, 3, "seam inside an if"))
            TEST_FUNCTION_FAIL("\n");
        slp_clear(p);
#undef SEAM_PROG
    }

    /* over doubles: only ops flagged SLP_OP_FLOAT, comparisons and
       conversions included */
    {
        gr_ctx_t dd;
        slp_val x, y;
        int k, ok;

        GR_MUST_SUCCEED(gr_ctx_init_dfloat(dd, 1, 0));
        for (k = 0; k < 9; k++)
        {
            slp_init(p, dd);
            slp_fit_length(p, 8, 8, 0);
            x = slp_scalar(p, SLP_MAIN);
            y = slp_scalar(p, SLP_MAIN);
            switch (k)
            {
                case 0: slp_return(p, slp_fma(p, x, y, slp_min(p, x, y))); break;
                case 1: slp_return(p, slp_lt(p, slp_inv(p, x), slp_div(p, x, y))); break;
                case 2: slp_return(p, slp_get_z64(p, slp_sqrt(p, slp_abs(p,
                                   slp_set_z64(p, slp_get_z64(p, x)))))); break;
                case 3: slp_return(p, slp_and(p, x, y)); break;
                case 4: slp_return(p, slp_rem(p, x, y)); break;
                case 5: slp_return(p, slp_mullo(p, x, y)); break;
                case 6: slp_return(p, slp_ctz(p, x)); break;
                case 7: slp_return(p, slp_round(p, slp_floor(p, slp_ceil(p,
                                   slp_set_bits(p, slp_get_bits(p, x)))))); break;
                default: slp_return(p, slp_set_z64(p, x)); break;
            }
            ok = (k < 3 || k == 7);
            if (_check_verify(p, ok ? SLP_SUCCESS : SLP_ERR_TYPE, ok ? -1 : 0, "ops over doubles"))
                TEST_FUNCTION_FAIL("case %d\n", k);
            slp_clear(p);
        }
        gr_ctx_clear(dd);
    }

    /* FROM_WORD and TO_WORD, only over doubles */
    {
        gr_ctx_t r[3];
        int k, j;

        GR_MUST_SUCCEED(gr_ctx_init_dfloat(r[0], 1, 0));
        gr_ctx_init_ffloat(r[1]);
        gr_ctx_init_limb(r[2]);
        for (j = 0; j < 3; j++)
        {
            for (k = 0; k < 2; k++)
            {
                slp_val x;

                slp_init(p, r[j]);
                slp_fit_length(p, 2, 4, 0);
                x = slp_scalar(p, SLP_MAIN);
                slp_return(p, k ? _slp_from_word(p, x) : _slp_to_word(p, x));
                if (_check_verify(p, (j == 0) ? SLP_SUCCESS : SLP_ERR_TYPE, (j == 0) ? -1 : 0, "from_word and to_word"))
                    TEST_FUNCTION_FAIL("ring %d\n", j);
                slp_clear(p);
            }
            gr_ctx_clear(r[j]);
        }
    }

    /* SLP_INS_EXACT or relaxations on ops MOVE to GET_Z64 only, not both,
       and no other flag */
    {
        slp_val x, a;
        slp_arr in;
        int k;

        for (k = 0; k < 7; k++)
        {
            slp_init(p, zz);
            slp_fit_length(p, 4, 8, 0);
            in = slp_input(p, SLP_Z64);
            x = slp_scalar(p, SLP_Z64);
            slp_arr_len(p, in, x);
            slp_exact_begin(p);
            a = slp_load(p, in, x, 0);
            a = slp_add(p, a, x);
            slp_exact_end(p);
            slp_return(p, a);
            if (k == 1) p->ins[0].flags = SLP_INS_EXACT;
            if (k == 2) p->ins[1].flags = 64;
            if (k == 3) p->ins[2].flags = SLP_INS_EXACT;
            if (k == 4) p->ins[1].flags = SLP_INS_EXACT | SLP_INS_FINITE;
            if (k == 5) p->ins[1].flags = SLP_INS_RELAX;
            if (k == 6) p->ins[0].flags = SLP_INS_CONTRACT;
            if (_check_verify(p, (k == 0 || k == 5) ? SLP_SUCCESS : SLP_ERR_FORMAT,
                              (k == 0 || k == 5) ? -1 : (k == 1 || k == 6) ? 0 : (k == 3) ? 2 : 1,
                              "exact flags"))
                TEST_FUNCTION_FAIL("case %d\n", k);
            slp_clear(p);
        }
    }

    /* lanes: k changes one thing in a valid program */
    {
        /* the instruction that is wrong, or -1 for the tables */
        static const int bad[] = { 0, -1, -1, 0, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 4, 6, 7 };
        int k;

        for (k = 0; k < (int) (sizeof(bad) / sizeof(bad[0])); k++)
        {
            slp_t p;
            slp_arr a;
            slp_val n, cy, v, u, e, w, res;
            slp_loop l;
            slp_do h;
            slp_cond f;
            slp_val next[2];

            /* (the ELSE is compared with the FI, as 14) */
            if (k == 13)
                continue;

            slp_init(p, zz);
            slp_fit_length(p, 20, 30, 30);
            a = slp_inplace(p, SLP_Z64);
            n = slp_scalar(p, SLP_Z64);
            cy = slp_scalar(p, SLP_CARRY);
            slp_arr_len(p, a, n);

            v = slp_broadcast(p, n, 4);                             /* 0 */
            u = slp_load_lanes(p, a, n, 0, 4);                      /* 1 */
            w = slp_add(p, v, (k == 5) ? n : u);                    /* 2 */
            e = slp_extract(p, w, (k == 6) ? 4 : (k == 7) ? -1 : 3);/* 3 */
            w = slp_insert(p, w, (k == 8) ? 4 : 0, (k == 20) ? v : e);  /* 4 */
            slp_store(p, a, (k == 9) ? v : n, 0, w);                /* 5 */
            l = slp_loop_begin(p, (k == 10) ? v : n, 0, 1, 1, &w);  /* 6 */
            slp_loop_end(p, l, (k == 11) ? &n : &v, &res);          /* 7 */
            f = slp_if(p, (k == 12) ? slp_eq(p, v, u) : cy, 1);     /* 8 */
            slp_else(p, f, &res);                                   /* 9 */
            slp_fi(p, f, (k == 14) ? &n : &v, &res);                /* 10 */
            h = slp_do_begin(p, 1, &res);                           /* 11 */
            next[0] = (k == 16) ? n : w;
            slp_do_end(p, h, cy, next, &res);                       /* 12 */
            w = slp_eq(p, res, u);                                  /* 13 */
            slp_assume(p, (k == 18) ? w : cy);                      /* 14 */
            slp_return(p, (k == 19) ? v : n);                       /* 15 */

            if (k == 1) p->vals[n].lanes = 2;
            if (k == 2) p->vals[v].lanes = 0;
            if (k == 3) p->vals[v].lanes = 1;
            if (k == 4) p->ins[1].in[0] = v;
            if (k == 15) p->vals[slp_do_carried(h, 0)].lanes = 3;
            if (k == 17) p->vals[w].lanes = 1;
            if (k == 21) p->vals[l.index].lanes = 4;
            if (k == 22) p->vals[p->ins[7].out0].lanes = 1;
            /* (the EQ is an instruction before the IF) */
            if (_check_verify(p, (k == 0) ? SLP_SUCCESS : SLP_ERR_LANES,
                              (k == 0) ? -1 : bad[k] + (k == 12), "lanes"))
                TEST_FUNCTION_FAIL("case %d\n", k);
            slp_clear(p);
        }
    }

    /* ANY: of CARRYs of several lanes, to a scalar */
    {
        int k;

        for (k = 0; k < 4; k++)
        {
            slp_t p;
            slp_val n, v, r;

            slp_init(p, zz);
            slp_fit_length(p, 5, 5, 0);
            n = slp_scalar(p, (k == 1) ? SLP_Z64 : SLP_CARRY);
            v = slp_broadcast(p, n, 4);
            r = slp_any(p, (k == 2) ? n : v);
            slp_return(p, r);
            if (k == 3) p->vals[r].lanes = 4;
            if (_check_verify(p, (k == 0) ? SLP_SUCCESS : (k == 1) ? SLP_ERR_TYPE : SLP_ERR_LANES,
                              (k == 0) ? -1 : 1, "any"))
                TEST_FUNCTION_FAIL("case %d\n", k);
            slp_clear(p);
        }
    }

    /* PERM: from vectors to vectors, of lanes that are there */
    {
        int k;

        for (k = 0; k < 8; k++)
        {
            slp_t p;
            slp_val n, v, r;
            uint8_t ix[4] = { 3, 0, 0, 2 };

            if (k == 1) ix[2] = 4;
            if (k == 2) ix[3] = 0x80;
            slp_init(p, zz);
            slp_fit_length(p, 5, 5, 0);
            n = slp_scalar(p, SLP_Z64);
            v = slp_broadcast(p, n, 4);
            r = slp_perm(p, (k == 3) ? n : v, ix, (k == 4) ? 1 : (k == 5) ? 2 : 4);
            slp_return(p, n);
            if (k == 6) p->ins[1].in[1] = 1;
            if (k == 7) p->vals[r].type = SLP_CARRY;
            if (_check_verify(p, (k == 0 || k == 5) ? SLP_SUCCESS : (k == 7) ? SLP_ERR_TYPE : SLP_ERR_LANES,
                              (k == 0 || k == 5) ? -1 : 1, "perm"))
                TEST_FUNCTION_FAIL("case %d\n", k);
            slp_clear(p);
        }
    }

    /* BITS: of a scalar Z64, to at most 64 CARRYs */
    {
        int k;

        for (k = 0; k < 6; k++)
        {
            slp_t p;
            slp_val n, r;

            slp_init(p, zz);
            slp_fit_length(p, 5, 5, 0);
            n = slp_scalar(p, (k == 1) ? SLP_CARRY : SLP_Z64);
            r = slp_bits(p, n, (k == 2) ? 65 : (k == 4) ? 1 : (k == 5) ? 64 : 4);
            slp_return(p, n);
            if (k == 3) p->vals[r].type = SLP_Z64;
            if (_check_verify(p, (k == 0 || k >= 4) ? SLP_SUCCESS : (k == 2) ? SLP_ERR_LANES : SLP_ERR_TYPE,
                              (k == 0 || k >= 4) ? -1 : 0, "bits"))
                TEST_FUNCTION_FAIL("case %d\n", k);
            slp_clear(p);
        }
    }

    /* LOAD_IF and STORE_IF: a CARRY for each lane or for all, and arrays as of
       LOAD and STORE */
    {
        static const int want[] = { SLP_SUCCESS, SLP_SUCCESS, SLP_ERR_TYPE, SLP_ERR_LANES, SLP_ERR_LANES,
            SLP_ERR_ARRAY, SLP_ERR_TYPE, SLP_ERR_FORMAT };
        int k, store;

        for (k = 0; k < 8; k++)
        for (store = 0; store < 2; store++)
        {
            slp_t p;
            slp_arr a;
            slp_val n, len, i, c, v, cy;

            slp_init(p, zz);
            /* (an array that may not be accessed so) */
            a = ((k == 5) != store) ? slp_output(p, SLP_Z64) : slp_input(p, SLP_Z64);
            n = slp_scalar(p, SLP_Z64);
            cy = slp_scalar(p, SLP_CARRY);
            len = slp_const_z64(p, 4);
            slp_arr_len(p, a, len);
            slp_fit_length(p, 8, 8, 5);
            v = slp_broadcast(p, n, 4);                             /* 0 */
            c = slp_bits(p, n, (k == 3) ? 2 : 4);                   /* 1 */
            i = (k == 4) ? v : (k == 6) ? cy : n;
            c = (k == 1) ? cy : (k == 2) ? v : c;
            if (store) slp_store_if(p, a, i, 0, c, v);              /* 2 */
            else slp_load_if(p, a, i, 0, c, 4);
            if (k == 7) p->ins[2].flags = SLP_INS_EXACT;
            slp_return(p, n);
            if (_check_verify(p, want[k], (k < 2) ? -1 : 2, store ? "store_if" : "load_if"))
                TEST_FUNCTION_FAIL("case %d, %d\n", k, store);
            slp_clear(p);
        }
    }

    /* independent iterations: a flag of LOOP_BEGIN alone, and not of a loop
       with SEAMs */
    {
        int k;

        for (k = 0; k < 5; k++)
        {
            slp_t p;
            slp_val n;
            slp_loop l;

            slp_init(p, zz);
            slp_fit_length(p, 4, 8, 0);
            n = slp_scalar(p, SLP_Z64);
            l = slp_loop_begin(p, n, 0, 1, 0, NULL);
            slp_loop_independent(p, l);
            if (k == 4) slp_seam(p, l, NULL, NULL);
            slp_add(p, n, n);
            slp_loop_end(p, l, NULL, NULL);
            if (p->ins[0].flags != SLP_INS_INDEPENDENT)
                TEST_FUNCTION_FAIL("not marked\n");
            /* (any other flags are a count) */
            if (k == 1) p->ins[0].flags |= SLP_INS_INDEPENDENT - 1;
            if (k == 2) p->ins[1].flags = SLP_INS_INDEPENDENT;
            if (k == 3) p->ins[2].flags = SLP_INS_INDEPENDENT;
            if (_check_verify(p, (k <= 1) ? SLP_SUCCESS : (k == 4) ? SLP_ERR_LOOP : SLP_ERR_FORMAT,
                              (k <= 1) ? -1 : (k == 4) ? 1 : k - 1, "independent"))
                TEST_FUNCTION_FAIL("case %d\n", k);
            slp_clear(p);
        }
    }

    /* the ops only for floats, over the limb ring and Z, and the conversions,
       CTZ and POPCNT, for limbs */
    {
        gr_ctx_struct * rings[2] = { limb, zz };
        slp_val x;
        int k, j;

        for (j = 0; j < 2; j++)
        for (k = 0; k < 11; k++)
        {
            int ok = (j == 0 && (k == 2 || k == 3 || k >= 9));

            slp_init(p, rings[j]);
            slp_fit_length(p, 4, 8, 0);
            x = slp_scalar(p, (k == 2 || k == 8) ? SLP_Z64 : SLP_MAIN);
            switch (k)
            {
                case 0: slp_return(p, slp_abs(p, x)); break;
                case 1: slp_return(p, slp_sqrt(p, x)); break;
                case 2: slp_return(p, slp_set_z64(p, x)); break;
                case 3: slp_return(p, slp_get_z64(p, x)); break;
                case 4: slp_return(p, slp_round(p, x)); break;
                case 5: slp_return(p, slp_floor(p, x)); break;
                case 6: slp_return(p, slp_ceil(p, x)); break;
                case 7: slp_return(p, slp_get_bits(p, x)); break;
                case 8: slp_return(p, slp_set_bits(p, x)); break;
                case 9: slp_return(p, slp_ctz(p, x)); break;
                default: slp_return(p, slp_popcnt(p, x)); break;
            }
            if (_check_verify(p, ok ? SLP_SUCCESS : SLP_ERR_TYPE,
                              ok ? -1 : 0, "float op over another ring"))
                TEST_FUNCTION_FAIL("ring %d, case %d\n", j, k);
            slp_clear(p);
        }
    }

    /* functions, and what is wrong with some */
    {
        gr_ctx_struct * rings[3] = { limb, zz, zn };
        int j, k;

        for (j = 0; j < 3; j++)
        for (k = 0; k < 17; k++)
        {
            slp_ptr f0, f1;
            slp_t p;
            slong where = -1;
            int code = SLP_SUCCESS;

            _functions(p, rings[j]);
            f0 = slp_func_body(p, 0);
            f1 = slp_func_body(p, 1);
            switch (k)
            {
                case 0: break;
                /* a function that is not there, in the program */
                case 1: slp_ins_slots(p, p->ins + 2)[2] = 2; code = SLP_ERR_HANDLE; where = 2; break;
                /* calls of itself, and of a later one */
                case 2: slp_ins_slots(f1, f1->ins + 2)[2] = 1; code = SLP_ERR_HANDLE; where = -3; break;
                case 3: f0->ins[0].op = SLP_OP_CALL; f0->ins[0].in[2] = 1; code = SLP_ERR_HANDLE; where = -2; break;
                /* another function, with more results */
                case 4: slp_ins_slots(p, p->ins + 2)[2] = 0; code = SLP_ERR_FORMAT; where = 2; break;
                /* an argument too few, and one of another type */
                case 5: p->ins[2].nr_in = 1; p->ins[2].in[1] = 1; code = SLP_ERR_FORMAT; where = 2; break;
                case 6: slp_ins_slots(p, p->ins + 2)[1] = p->ins[1].out0; code = SLP_ERR_TYPE; where = 2; break;
                /* a result of another type, and of several lanes */
                case 7: p->vals[p->ins[2].out0].type = SLP_Z64; code = SLP_ERR_TYPE; where = 2; break;
                case 8: p->vals[p->ins[2].out0].lanes = 2; code = SLP_ERR_LANES; where = 2; break;
                case 9: p->vals[p->ins[1].out0].lanes = 2; code = SLP_ERR_LANES; where = 2; break;
                /* arrays, and narrower arguments */
                case 10: slp_arr_len(f0, slp_input(f0, SLP_Z64), 1); code = SLP_ERR_ARG; where = -2; break;
                case 11: f1->args[0].word = 32; code = SLP_ERR_ARG; where = -3; break;
                /* RETURNs of different types, and none on a path */
                case 12: slp_ins_slots(f1, f1->ins + 5)[0] = 1; code = SLP_ERR_RETURN; where = -3; break;
                case 13: f1->ins[5].op = SLP_OP_ASSUME; f1->ins[5].nr_in = 1; f1->ins[5].in[0] = f1->ins[0].out0;
                         code = SLP_ERR_RETURN; where = -3; break;
                /* an undefined value returned after others, and one that is absent */
                case 14: slp_ins_slots(f0, f0->ins + 1)[2] = 99; code = SLP_ERR_HANDLE; where = -2; break;
                case 15: slp_ins_slots(f0, f0->ins + 1)[2] = SLP_NONE; code = SLP_ERR_HANDLE; where = -2; break;
                /* another ring */
                default: f0->ctx = rings[(j + 1) % 3]; code = SLP_ERR_FORMAT; where = -2; break;
            }
            if (_check_verify(p, code, where, "functions"))
                TEST_FUNCTION_FAIL("ring %d, case %d\n", j, k);
            /* the body that is wrong says where itself, and those before it are right */
            if (where < -1 && k != 16)
            {
                static const slong at[17] = { [2] = 2, [10] = -1, [11] = -1, [12] = 5, [13] = 6, [14] = 1, [15] = 1 };

                if (_check_verify(slp_func_body(p, -2 - where), code, at[k], "the body of a function")
                        || (where == -3 && _check_verify(f0, SLP_SUCCESS, -1, "a function before it")))
                    TEST_FUNCTION_FAIL("ring %d, case %d\n", j, k);
            }
            slp_clear(p);
        }

        /* a program returns at most two */
        {
            slp_t p;
            slp_val v[3];

            slp_init(p, limb);
            slp_fit_length(p, 1, 0, 0);
            v[0] = v[1] = v[2] = slp_scalar(p, SLP_Z64);
            slp_return_n(p, v, 3);
            if (_check_verify(p, SLP_ERR_FORMAT, 0, "three values returned"))
                TEST_FUNCTION_FAIL("return\n");
            slp_clear(p);
        }
    }

    gr_ctx_clear(limb);
    gr_ctx_clear(zz);
    gr_ctx_clear(zn);

    TEST_FUNCTION_END(state);
}

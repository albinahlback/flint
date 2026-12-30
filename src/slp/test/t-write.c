/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <stdio.h>
#include <string.h>
#include "test_helpers.h"
#include "fmpz.h"
#include "gr.h"
#include "slp.h"

/* Returns 1 (after printing both) if p is not written as expected. */
static int
_check_str(const slp_t p, const char * expected)
{
    char * s;
    int bad;

    bad = (slp_get_str(&s, p) != GR_SUCCESS || strcmp(s, expected) != 0);
    if (bad)
        flint_printf("expected:\n%s\ngot:\n%s\n", expected, s);

    flint_free(s);
    return bad;
}

/* Returns 1 (after printing s) if s does not contain part. */
static int
_check_contains(const char * s, const char * part)
{
    int bad = (strstr(s, part) == NULL);

    if (bad)
        flint_printf("missing \"%s\" in\n%s\n", part, s);

    return bad;
}

TEST_FUNCTION_START(slp_write, state)
{
    /* exact instructions are marked */
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_val x, y, r;
        char * s;

        gr_ctx_init_fmpz(ctx);
        slp_init(p, ctx);
        slp_fit_length(p, 4, 8, 0);
        x = slp_scalar(p, SLP_Z64);
        y = slp_scalar(p, SLP_Z64);
        slp_exact_begin(p);
        r = slp_add(p, x, y);
        slp_exact_end(p);
        slp_return(p, slp_sub(p, r, y));

        if (slp_get_str(&s, p) != GR_SUCCESS)
            TEST_FUNCTION_FAIL("exact: status\n");
        if (_check_contains(s, "add! ") || strstr(s, "sub!") != NULL)
            TEST_FUNCTION_FAIL("exact: %s\n", s);
        flint_free(s);

        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    /* functions */
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_ptr g;
        slp_val v[3], r[3];
        char * s;

        gr_ctx_init_fmpz(ctx);
        slp_init(p, ctx);
        slp_func_new(p);
        g = slp_func_body(p, 0);
        slp_fit_length(g, 2, 3, 0);
        v[0] = slp_scalar(g, SLP_MAIN);
        v[1] = slp_scalar(g, SLP_Z64);
        v[2] = slp_add(g, v[0], v[0]);
        slp_return_n(g, v, 3);
        slp_func_new(p);
        slp_fit_length(p, 3, 5, 0);
        v[0] = slp_scalar(p, SLP_MAIN);
        v[1] = slp_scalar(p, SLP_Z64);
        slp_call(p, r, 0, v);
        slp_call(p, NULL, 1, NULL);
        slp_return(p, r[1]);

        if (_check_str(p,
            "fn $0 (%0: main, %1: z64)\n"
            "    %2 = add %0, %0\n"
            "    return %0, %1, %2\n"
            "\n"
            "fn $1 ()\n"
            "\n"
            "fn (%0: main, %1: z64)\n"
            "    %2, %3, %4 = call $0 %0, %1\n"
            "    call $1\n"
            "    return %3\n"))
            TEST_FUNCTION_FAIL("functions\n");
        if (_check_str(g,
            "fn $0 (%0: main, %1: z64)\n"
            "    %2 = add %0, %0\n"
            "    return %0, %1, %2\n"))
            TEST_FUNCTION_FAIL("one function\n");

        p->ins[1].in[0] = 7;
        slp_get_str(&s, p);
        if (_check_contains(s, "call $?7"))
            TEST_FUNCTION_FAIL("a function that is not there\n");
        flint_free(s);

        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    /* lanes */
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_arr x;
        slp_val m, v, w;
        slp_loop l;
        slp_cond h;

        gr_ctx_init_fmpz(ctx);
        slp_init(p, ctx);
        slp_fit_length(p, 15, 15, 10);
        x = slp_inplace(p, SLP_MAIN);
        m = slp_scalar(p, SLP_Z64);
        slp_arr_len(p, x, m);
        v = slp_load_lanes(p, x, m, 0, 4);
        l = slp_loop_begin(p, m, 0, 1, 1, &v);
        slp_loop_expect(p, l, 3.5);
        w = slp_add(p, slp_loop_carried(l, 0), v);
        slp_loop_end(p, l, &w, &w);
        v = slp_insert(p, w, 2, slp_extract(p, w, 3));
        slp_store(p, x, m, 0, v);
        slp_store(p, x, m, 4, slp_load(p, x, m, 0));
        /* (one after the other: C gives arguments no order) */
        v = slp_broadcast(p, m, 16);
        w = slp_broadcast(p, m, 16);
        h = slp_if(p, slp_any(p, slp_eq(p, v, w)), 0);
        slp_if_prob(p, h, 0.25);
        slp_fi(p, h, NULL, NULL);

        if (_check_str(p,
            "fn (@0: inplace main[%0], %0: z64)\n"
            "    %1<4> = load @0[%0 + 0]\n"
            "    %5<4> = for %2 in 0..%0 (min 0, mult 1, expect 3.5) propagate (%3<4> = %1)\n"
            "    {\n"
            "        %4<4> = add %3, %1\n"
            "        next %4\n"
            "    }\n"
            "    %6 = extract %5[3]\n"
            "    %7<4> = insert %5[2], %6\n"
            "    store @0[%0 + 0], %7\n"
            "    %8 = load @0[%0 + 0]\n"
            "    store @0[%0 + 4], %8\n"
            "    %9<16> = broadcast %0\n"
            "    %a<16> = broadcast %0\n"
            "    %b<16> = eq %9, %a\n"
            "    %c = any %b\n"
            "    if %c prob 0.250\n"
            "    {\n"
            "    }\n"))
            TEST_FUNCTION_FAIL("%s\n", "lanes");
        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    /* mpn_addmul_1; fmpz stands in for the limb ring, which the printer
       does not need */
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_arr r, a;
        fmpz_t c0;
        slp_val n, b, zero, nc, i, cy, x, lo, hi, s1, c1, y, s2, c2, t1, t2, res;
        slp_loop l;

        gr_ctx_init_fmpz(ctx);
        slp_init(p, ctx);
        slp_fit_length(p, 16, 32, 16);

        r = slp_inplace(p, SLP_MAIN);
        a = slp_input(p, SLP_MAIN);
        n = slp_scalar(p, SLP_Z64);
        b = slp_scalar(p, SLP_MAIN);
        slp_arr_len(p, r, n);
        slp_arr_len(p, a, n);

        fmpz_init(c0);
        zero = slp_const_main(p, c0);
        fmpz_clear(c0);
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

        if (_check_str(p,
            "fn (@0: inplace main[%00], @1: input main[%00], %00: z64, %01: main)\n"
            "    %02 = const main 0\n"
            "    %03 = const carry 0\n"
            "    %12 = for %04 in 0..%00 (min 1, mult 1) propagate (%05 = %02)\n"
            "    {\n"
            "        %06 = load @1[%04 + 0]\n"
            "        %07, %08 = mulfull %06, %01\n"
            "        %09, %0a = adc %07, %05, %03\n"
            "        %0b = load @0[%04 + 0]\n"
            "        %0c, %0d = adc %09, %0b, %03\n"
            "        store @0[%04 + 0], %0c\n"
            "        %0e, %0f = adc %08, %02, %0a\n"
            "        %10, %11 = adc %0e, %02, %0d\n"
            "        next %10\n"
            "    }\n"
            "    return %12\n"))
            TEST_FUNCTION_FAIL("%s\n", "mpn_addmul_1");

        /* slp_fprint writes the same text */
        {
            FILE * fp = tmpfile();
            char * s, buf[1024];
            size_t len;

            if (fp == NULL)
                TEST_FUNCTION_FAIL("tmpfile failed\n");

            if (slp_fprint(fp, p) != GR_SUCCESS)
                TEST_FUNCTION_FAIL("slp_fprint failed\n");

            rewind(fp);
            len = fread(buf, 1, sizeof(buf) - 1, fp);
            buf[len] = '\0';
            fclose(fp);

            slp_get_str(&s, p);
            if (strcmp(s, buf) != 0)
                TEST_FUNCTION_FAIL("slp_fprint:\n%s\nslp_get_str:\n%s\n", buf, s);
            flint_free(s);
        }

        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    /* nested loops, MAIN constant, negative offset and constant */
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_arr x, y;
        slp_val m, c, k, v, w;
        slp_loop outer, inner;
        fmpz_t five;

        gr_ctx_init_fmpz(ctx);
        slp_init(p, ctx);
        slp_fit_length(p, 16, 16, 0);
        fmpz_init_set_ui(five, 5);

        x = slp_input(p, SLP_MAIN);
        y = slp_output(p, SLP_MAIN);
        m = slp_scalar(p, SLP_Z64);
        slp_arr_len(p, x, m);
        slp_arr_len(p, y, m);

        c = slp_const_main(p, five);
        k = slp_const_z64(p, -3);

        outer = slp_loop_begin(p, m, 1, 2, 0, NULL);
        slp_loop_independent(p, outer);
        inner = slp_loop_begin(p, m, 1, 1, 0, NULL);
        v = slp_load(p, x, slp_loop_index(inner), -2);
        w = slp_mul(p, v, c);
        slp_store(p, y, slp_loop_index(outer), 7, w);
        slp_loop_end(p, inner, NULL, NULL);
        slp_loop_end(p, outer, NULL, NULL);
        slp_return2(p, k, m);

        if (_check_str(p,
            "fn (@0: input main[%0], @1: output main[%0], %0: z64)\n"
            "    %1 = const main 5\n"
            "    %2 = const z64 -3\n"
            "    for %3 in 0..%0 (min 1, mult 2, independent)\n"
            "    {\n"
            "        for %4 in 0..%0 (min 1, mult 1)\n"
            "        {\n"
            "            %5 = load @0[%4 - 2]\n"
            "            %6 = mul %5, %1\n"
            "            store @1[%3 + 7], %6\n"
            "        }\n"
            "    }\n"
            "    return %2, %0\n"))
            TEST_FUNCTION_FAIL("%s\n", "nested loops");

        fmpz_clear(five);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    /* nested do loops, with and without carried values */
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_val n, one, y, c, e, res;
        slp_do outer, inner;

        gr_ctx_init_fmpz(ctx);
        slp_init(p, ctx);
        slp_fit_length(p, 16, 16, 8);

        n = slp_scalar(p, SLP_Z64);
        one = slp_const_z64(p, 1);

        outer = slp_do_begin(p, 0, NULL);
        inner = slp_do_begin(p, 1, &n);
        y = slp_sub(p, slp_do_carried(inner, 0), one);
        c = slp_lt(p, one, y);
        slp_do_end(p, inner, c, &y, &res);
        e = slp_eq(p, res, n);
        slp_do_end(p, outer, e, NULL, NULL);
        slp_return(p, n);

        if (_check_str(p,
            "fn (%0: z64)\n"
            "    %1 = const z64 1\n"
            "    do\n"
            "    {\n"
            "        %5 = do propagate (%2 = %0)\n"
            "        {\n"
            "            %3 = sub %2, %1\n"
            "            %4 = lt %1, %3\n"
            "            next %3\n"
            "        } while %4\n"
            "        %6 = eq %5, %0\n"
            "    } while %6\n"
            "    return %0\n"))
            TEST_FUNCTION_FAIL("%s\n", "do loops");

        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    /* ifs with and without results and else */
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_arr r;
        slp_val n, one, i, v, c, w, res;
        slp_loop l;
        slp_cond h;
        fmpz_t c1;

        gr_ctx_init_fmpz(ctx);
        slp_init(p, ctx);
        slp_fit_length(p, 16, 16, 0);
        fmpz_init_set_ui(c1, 1);

        r = slp_inplace(p, SLP_MAIN);
        n = slp_scalar(p, SLP_Z64);
        slp_arr_len(p, r, n);
        one = slp_const_main(p, c1);

        l = slp_loop_begin(p, n, 1, 1, 0, NULL);
        i = slp_loop_index(l);
        v = slp_load(p, r, i, 0);
        c = slp_lt(p, v, one);
        h = slp_if(p, c, 1);
        w = slp_add(p, v, one);
        slp_else(p, h, &w);
        slp_fi(p, h, &v, &res);
        slp_store(p, r, i, 0, res);
        h = slp_if(p, c, 0);
        slp_store(p, r, i, 1, one);
        slp_fi(p, h, NULL, NULL);
        slp_loop_end(p, l, NULL, NULL);

        if (_check_str(p,
            "fn (@0: inplace main[%0], %0: z64)\n"
            "    %1 = const main 1\n"
            "    for %2 in 0..%0 (min 1, mult 1)\n"
            "    {\n"
            "        %3 = load @0[%2 + 0]\n"
            "        %4 = lt %3, %1\n"
            "        %6 = if %4\n"
            "        {\n"
            "            %5 = add %3, %1\n"
            "            yield %5\n"
            "        }\n"
            "        else\n"
            "        {\n"
            "            yield %3\n"
            "        }\n"
            "        store @0[%2 + 0], %6\n"
            "        if %4\n"
            "        {\n"
            "            store @0[%2 + 1], %1\n"
            "        }\n"
            "    }\n"))
            TEST_FUNCTION_FAIL("%s\n", "ifs");

        fmpz_clear(c1);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    /* invalid program: must be printed, not followed */
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_val z;
        slp_loop l;
        slp_cond h;
        char * s, bad_ext[64];

        gr_ctx_init_fmpz(ctx);
        slp_init(p, ctx);
        slp_fit_length(p, 16, 16, 0);

        z = slp_scalar(p, SLP_Z64);

        slp_neg(p, z);
        p->ins[0].op = 200;                     /* unknown opcode */

        slp_add(p, z, 0x999);                   /* undefined value */

        l.index = z;                            /* loop_end without loop_begin */
        l.nr_carried = 0;
        slp_loop_end(p, l, NULL, NULL);

        h.begin = 0;                            /* else without if */
        h.nr_res = 0;
        slp_else(p, h, NULL);

        h = slp_if(p, z, 0);
        h.begin = 99;                           /* fi naming another if */
        slp_fi(p, h, NULL, NULL);

        slp_loop_begin(p, z, 1, 1, 0, NULL);    /* loop_begin without loop_end */

        p->ins[p->nr_ins].op = SLP_OP_LOOP_BEGIN;   /* ext slots out of range */
        p->ins[p->nr_ins].nr_in = 5;
        p->ins[p->nr_ins].nr_out = 0;
        p->ins[p->nr_ins].in[0] = 1000;
        p->nr_ins++;

        slp_get_str(&s, p);
        if (_check_contains(s, "<op 200>"))
            TEST_FUNCTION_FAIL("%s\n", "unknown opcode");
        if (_check_contains(s, "add %0, %?999"))
            TEST_FUNCTION_FAIL("%s\n", "undefined value");
        if (_check_contains(s, "}  # no matching for"))
            TEST_FUNCTION_FAIL("%s\n", "unmatched loop_end");
        if (_check_contains(s, "}  # no matching if\n"))
            TEST_FUNCTION_FAIL("%s\n", "unmatched else");
        if (_check_contains(s, "}  # closes instruction 99\n"))
            TEST_FUNCTION_FAIL("%s\n", "fi naming another if");
        if (_check_contains(s, "# not closed"))
            TEST_FUNCTION_FAIL("%s\n", "unclosed loop_begin");
        snprintf(bad_ext, sizeof(bad_ext), "<bad ext for op %d>", (int) SLP_OP_LOOP_BEGIN);
        if (_check_contains(s, bad_ext))
            TEST_FUNCTION_FAIL("%s\n", "ext out of range");
        flint_free(s);

        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    TEST_FUNCTION_END(state);
}

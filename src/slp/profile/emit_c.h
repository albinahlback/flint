/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

/* Prints slp programs as C, to compare the JIT with C compilers (and to
 * check it against a third implementation).  A profiling tool: it is kept
 * out of the library.
 *
 * The program becomes
 *
 *     slp_c_ret NAME(arguments in order);
 *     void NAME_boxed(uint64_t * ret, void * const * args);
 *
 * the first with the platform's calling convention, as the JIT's entry
 * (scalars by value, arrays as pointers, the two returned words in a
 * struct, which arm64 and x86-64 return in registers), the second as
 * slp_run (a CARRY argument an int, taken as 1 if not 0).
 *
 * Each value is a C variable of its type (int64_t for Z64, uint64_t for
 * limbs and carries, carries being 0 or 1, uint8_t, uint16_t or uint32_t
 * for limbs of 8, 16 or 32 bits, double or float for floats), declared at
 * the top.  Ops on narrow limbs are C's on their promotions, those that
 * could leave int (products) on uint64_t, cast back to the limbs' type;
 * rotations are the shifts and or that compilers make rotations of.  Loops
 * become do-while loops (with a test first if they may run no times),
 * updating their carried values at once at the end; ifs become ifs.  Carry
 * chains use __builtin_addcll and __builtin_subcll (clang, and GCC from 14
 * on; else __builtin_add_overflow and __builtin_sub_overflow), products of two limbs unsigned __int128.  Z64 arithmetic is C's,
 * with its undefined overflow as in slp.  Floats are C's, as slp_run's
 * (IEEE, rounding each op once: compile with -ffp-contract=off, as GCC
 * contracts across statements by default), but for the ops of slp's own
 * (min and max, which give a NaN if either is one and take -0 < +0;
 * get_z64 out of range; counts of 2^k from 2200 on), and returned as
 * their bits.  Programs over the limb rings (gr_ctx_init_uint), doubles
 * (dfloat of one double) or floats (ffloat) are supported, or without MAIN values.  The
 * relaxations of instructions (SLP_FP_*) are not printed: those are for
 * the C compiler's options to allow.
 *
 * The functions of the program are printed before it, as
 *
 *     static void NAME_fK(uint64_t * res, arguments in order);
 *
 * with their results in res, floats as their bits.  Which of them to inline is
 * the C compiler's choice. */

#ifndef SLP_PROFILE_EMIT_C_H
#define SLP_PROFILE_EMIT_C_H

#include <stdio.h>
#include "gr.h"
#include "slp.h"

/* What every file of programs starts with. */
static void
slp_emit_c_prelude(FILE * out)
{
    fprintf(out,
        "#include <stdint.h>\n"
        "#include <string.h>\n"
        "#include <math.h>\n"
        "\n"
        "/* defined before as restrict, if the arrays are distinct */\n"
        "#ifndef SLP_C_RESTRICT\n"
        "# define SLP_C_RESTRICT\n"
        "#endif\n"
        "\n"
        "typedef struct { uint64_t r0, r1; } slp_c_ret;\n"
        "\n"
        "static inline uint64_t slp_c_clz(uint64_t a) { return a ? (uint64_t) __builtin_clzll(a) : 64; }\n"
        "static inline uint64_t slp_c_ctz(uint64_t a, int w) { return a ? (uint64_t) __builtin_ctzll(a) : (uint64_t) w; }\n"
        "\n"
        "/* a + b + c and a - b - c with their carries, for c 0 or 1 (by the\n"
        "   builtins of clang and GCC 14 where there are) */\n"
        "#if defined(__has_builtin)\n"
        "# if __has_builtin(__builtin_addcll) && __has_builtin(__builtin_subcll)\n"
        "#  define SLP_C_ADDCLL\n"
        "# endif\n"
        "#endif\n"
        "static inline uint64_t slp_c_addc(uint64_t a, uint64_t b, uint64_t c, unsigned long long * co)\n"
        "{\n"
        "#ifdef SLP_C_ADDCLL\n"
        "    return __builtin_addcll(a, b, c, co);\n"
        "#else\n"
        "    uint64_t s, t;\n"
        "    int c1 = __builtin_add_overflow(a, b, &s), c2 = __builtin_add_overflow(s, c, &t);\n"
        "    *co = c1 | c2;\n"
        "    return t;\n"
        "#endif\n"
        "}\n"
        "static inline uint64_t slp_c_subc(uint64_t a, uint64_t b, uint64_t c, unsigned long long * co)\n"
        "{\n"
        "#ifdef SLP_C_ADDCLL\n"
        "    return __builtin_subcll(a, b, c, co);\n"
        "#else\n"
        "    uint64_t s, t;\n"
        "    int c1 = __builtin_sub_overflow(a, b, &s), c2 = __builtin_sub_overflow(s, c, &t);\n"
        "    *co = c1 | c2;\n"
        "    return t;\n"
        "#endif\n"
        "}\n"
        "\n"
        "/* the inverse of odd a modulo 2^64, by Newton (3 bits to 96) */\n"
        "static inline uint64_t slp_c_inv(uint64_t a)\n"
        "{\n"
        "    uint64_t x = a;\n"
        "    int k;\n"
        "    for (k = 0; k < 5; k++)\n"
        "        x *= 2 - a * x;\n"
        "    return x;\n"
        "}\n"
        "\n"
        "/* floats: by their bits, and the ops of slp's own */\n"
        "static inline double slp_c_d(uint64_t w) { double x; memcpy(&x, &w, 8); return x; }\n"
        "static inline float slp_c_f(uint64_t w) { uint32_t u = (uint32_t) w; float x; memcpy(&x, &u, 4); return x; }\n"
        "static inline uint64_t slp_c_bd(double x) { uint64_t w; memcpy(&w, &x, 8); return w; }\n"
        "static inline uint64_t slp_c_bf(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }\n"
        "static inline double slp_c_mind(double a, double b)\n"
        "{ if (a != a || b != b) return a + b; if (a != b) return a < b ? a : b; return signbit(a) ? a : b; }\n"
        "static inline double slp_c_maxd(double a, double b)\n"
        "{ if (a != a || b != b) return a + b; if (a != b) return a > b ? a : b; return signbit(a) ? b : a; }\n"
        "static inline float slp_c_minf(float a, float b)\n"
        "{ if (a != a || b != b) return a + b; if (a != b) return a < b ? a : b; return signbit(a) ? a : b; }\n"
        "static inline float slp_c_maxf(float a, float b)\n"
        "{ if (a != a || b != b) return a + b; if (a != b) return a > b ? a : b; return signbit(a) ? b : a; }\n"
        "static inline int slp_c_2exp(int64_t k) { return (int) (k < 2200 ? k : 2200); }\n"
        "static inline int64_t slp_c_getd(double a)\n"
        "{ return (a >= -0x1p63 && a < 0x1p63) ? (int64_t) a : INT64_MIN; }\n");
    /* rotations by k mod w: of 8 bits by one shift of the byte twice (by two shifts,
       macOS's malware scanner takes the code of Apple's clang for malware) */
    fprintf(out,
        "static inline uint8_t slp_c_rotl8(uint8_t a, int64_t k)\n"
        "{ return (uint8_t) (((a * 0x101u) << ((unsigned) k & 7)) >> 8); }\n"
        "static inline uint8_t slp_c_rotr8(uint8_t a, int64_t k)\n"
        "{ return (uint8_t) ((a * 0x101u) >> ((unsigned) k & 7)); }\n");
    {
        int w;

        for (w = 16; w <= 64; w *= 2)
            fprintf(out,
                "static inline uint%d_t slp_c_rotl%d(uint%d_t a, int64_t k)\n"
                "{ unsigned s = (unsigned) k & %d; return (uint%d_t) ((a << s) | (a >> (-s & %d))); }\n"
                "static inline uint%d_t slp_c_rotr%d(uint%d_t a, int64_t k)\n"
                "{ unsigned s = (unsigned) k & %d; return (uint%d_t) ((a >> s) | (a << (-s & %d))); }\n",
                w, w, w, w - 1, w, w - 1, w, w, w, w - 1, w, w - 1);
    }
}

/* The C type of floats of p's MAIN values (0 if they are not floats). */
static int
_c_flt(const slp_struct * p)
{
    return _slp_ctx_float(p->ctx);
}

/* The width of p's limbs, if they are narrower than 64 bits, else 0. */
static int
_c_narrow(const slp_struct * p)
{
    int w = (p->ctx->which_ring == GR_CTX_LIMB) ? _slp_ctx_limb(p->ctx) : 0;

    return (w < 64) ? w : 0;
}

static const uint32_t *
_c_slots(const slp_struct * p, slp_ins_srcptr ins)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
}

static const char *
_c_type(const slp_struct * p, int type)
{
    if (type == SLP_MAIN && _c_flt(p) != 0)
        return (_c_flt(p) == 64) ? "double" : "float";
    if (type == SLP_MAIN && _c_narrow(p) != 0)
        return (_c_narrow(p) == 8) ? "uint8_t" : (_c_narrow(p) == 16) ? "uint16_t" : "uint32_t";
    return (type == SLP_Z64) ? "int64_t" : "uint64_t";
}

static void
_c_indent(FILE * out, int depth)
{
    int k;

    for (k = 0; k < depth; k++)
        fputs("    ", out);
}

/* v_k = w_k for all k at once (the w may be among the v). */
static void
_c_parallel(FILE * out, const slp_struct * p, int depth, slp_val v, const uint32_t * w, slong n)
{
    slong k;

    if (n == 0)
        return;

    _c_indent(out, depth);
    fputs("{\n", out);
    for (k = 0; k < n; k++)
    {
        _c_indent(out, depth + 1);
        fprintf(out, "%s t%ld = v%u;\n", _c_type(p, p->vals[v + k].type), (long) k, (unsigned) w[k]);
    }
    for (k = 0; k < n; k++)
    {
        _c_indent(out, depth + 1);
        fprintf(out, "v%u = t%ld;\n", (unsigned) (v + k), (long) k);
    }
    _c_indent(out, depth);
    fputs("}\n", out);
}

/* The expression of a one-value op on floats (flt bits: 64 or 32), or 0.
 * a, b and c name the inputs. */
static int
_c_expr_flt(char * s, size_t n, slp_op_t op, int flt, const char * a, const char * b, const char * c)
{
    const char * f = (flt == 64) ? "" : "f", * one = (flt == 64) ? "1.0" : "1.0f";

    switch (op)
    {
        case SLP_OP_ADD: snprintf(s, n, "%s + %s", a, b); break;
        case SLP_OP_SUB: snprintf(s, n, "%s - %s", a, b); break;
        case SLP_OP_NEG: snprintf(s, n, "-%s", a); break;
        case SLP_OP_MUL: snprintf(s, n, "%s * %s", a, b); break;
        case SLP_OP_SQR: snprintf(s, n, "%s * %s", a, a); break;
        case SLP_OP_DIV: snprintf(s, n, "%s / %s", a, b); break;
        case SLP_OP_INV: snprintf(s, n, "%s / %s", one, a); break;
        case SLP_OP_FMA: snprintf(s, n, "fma%s(%s, %s, %s)", f, a, b, c); break;
        case SLP_OP_SQRT: snprintf(s, n, "sqrt%s(%s)", f, a); break;
        case SLP_OP_ABS: snprintf(s, n, "fabs%s(%s)", f, a); break;
        case SLP_OP_ROUND: snprintf(s, n, "rint%s(%s)", f, a); break;
        case SLP_OP_FLOOR: snprintf(s, n, "floor%s(%s)", f, a); break;
        case SLP_OP_CEIL: snprintf(s, n, "ceil%s(%s)", f, a); break;
        case SLP_OP_GET_BITS: snprintf(s, n, "(int64_t) slp_c_b%s(%s)", (flt == 64) ? "d" : "f", a); break;
        case SLP_OP_SET_BITS: snprintf(s, n, "slp_c_%s((uint64_t) %s)", (flt == 64) ? "d" : "f", a); break;
        case SLP_OP_FROM_WORD: snprintf(s, n, "(double) slp_c_bd(%s)", a); break;
        case SLP_OP_TO_WORD: snprintf(s, n, "slp_c_d((uint64_t) %s)", a); break;
        case SLP_OP_MIN: snprintf(s, n, "slp_c_min%s(%s, %s)", (flt == 64) ? "d" : "f", a, b); break;
        case SLP_OP_MAX: snprintf(s, n, "slp_c_max%s(%s, %s)", (flt == 64) ? "d" : "f", a, b); break;
        case SLP_OP_MUL_2EXP: snprintf(s, n, "ldexp%s(%s, slp_c_2exp(%s))", f, a, b); break;
        case SLP_OP_DIV_2EXP: snprintf(s, n, "ldexp%s(%s, -slp_c_2exp(%s))", f, a, b); break;
        case SLP_OP_EQ: snprintf(s, n, "(uint64_t) (%s == %s)", a, b); break;
        case SLP_OP_NE: snprintf(s, n, "(uint64_t) (%s != %s)", a, b); break;
        case SLP_OP_LT: snprintf(s, n, "(uint64_t) (%s < %s)", a, b); break;
        case SLP_OP_LE: snprintf(s, n, "(uint64_t) (%s <= %s)", a, b); break;
        case SLP_OP_SET_Z64: snprintf(s, n, "(%s) %s", (flt == 64) ? "double" : "float", a); break;
        case SLP_OP_GET_Z64: snprintf(s, n, "slp_c_getd(%s)", a); break;
        default:
            return 0;
    }
    return 1;
}

/* The expression of a one-value op, or NULL.  a, b and c name the inputs,
 * of the type type, limbs being of w bits.  (Of a narrow limb, the result
 * is to be cast to its type.) */
static int
_c_expr(char * s, size_t n, slp_op_t op, int type, int w, const char * a, const char * b, const char * c)
{
    int z = (type == SLP_Z64), carry = (type == SLP_CARRY);

    if (type == SLP_MAIN && w < 64)
        switch (op)
        {
            case SLP_OP_MUL:
            case SLP_OP_MULLO: snprintf(s, n, "(uint64_t) %s * %s", a, b); return 1;
            case SLP_OP_SQR: snprintf(s, n, "(uint64_t) %s * %s", a, a); return 1;
            case SLP_OP_FMA: snprintf(s, n, "(uint64_t) %s * %s + %s", a, b, c); return 1;
            case SLP_OP_MULHI: snprintf(s, n, "((uint64_t) %s * %s) >> %d", a, b, w); return 1;
            case SLP_OP_MUL_2EXP:
                snprintf(s, n, "((uint64_t) %s < %d ? (uint64_t) %s << %s : 0)", b, w, a, b);
                return 1;
            case SLP_OP_DIV_2EXP:
                snprintf(s, n, "((uint64_t) %s < %d ? %s >> %s : 0)", b, w, a, b);
                return 1;
            case SLP_OP_CLZ: snprintf(s, n, "slp_c_clz(%s) - %d", a, 64 - w); return 1;
            default:
                break;
        }

    switch (op)
    {
        case SLP_OP_ADD: snprintf(s, n, "%s + %s", a, b); break;
        case SLP_OP_SUB: snprintf(s, n, "%s - %s", a, b); break;
        case SLP_OP_NEG: snprintf(s, n, "-%s", a); break;
        case SLP_OP_MUL:
        case SLP_OP_MULLO: snprintf(s, n, "%s * %s", a, b); break;
        case SLP_OP_SQR: snprintf(s, n, "%s * %s", a, a); break;
        case SLP_OP_FMA: snprintf(s, n, "%s * %s + %s", a, b, c); break;
        case SLP_OP_MULHI:
            snprintf(s, n, "(uint64_t) (((unsigned __int128) %s * %s) >> 64)", a, b);
            break;
        case SLP_OP_MUL_2EXP:
            if (z)
                snprintf(s, n, "(int64_t) ((uint64_t) %s << %s)", a, b);
            else
                snprintf(s, n, "((uint64_t) %s < 64 ? %s << %s : 0)", b, a, b);
            break;
        case SLP_OP_DIV_2EXP:
            if (z)
                snprintf(s, n, "%s >> %s", a, b);
            else
                snprintf(s, n, "((uint64_t) %s < 64 ? %s >> %s : 0)", b, a, b);
            break;
        case SLP_OP_NOT: snprintf(s, n, carry ? "%s ^ 1" : "~%s", a); break;
        case SLP_OP_AND: snprintf(s, n, "%s & %s", a, b); break;
        case SLP_OP_OR:  snprintf(s, n, "%s | %s", a, b); break;
        case SLP_OP_XOR: snprintf(s, n, "%s ^ %s", a, b); break;
        case SLP_OP_MIN: snprintf(s, n, "%s < %s ? %s : %s", a, b, a, b); break;
        case SLP_OP_MAX: snprintf(s, n, "%s > %s ? %s : %s", a, b, a, b); break;
        case SLP_OP_CLZ: snprintf(s, n, "slp_c_clz(%s)", a); break;
        case SLP_OP_CTZ: snprintf(s, n, "slp_c_ctz(%s, %d)", a, w); break;
        case SLP_OP_POPCNT: snprintf(s, n, "(uint64_t) __builtin_popcountll(%s)", a); break;
        case SLP_OP_EQ: snprintf(s, n, "(uint64_t) (%s == %s)", a, b); break;
        case SLP_OP_NE: snprintf(s, n, "(uint64_t) (%s != %s)", a, b); break;
        case SLP_OP_LT: snprintf(s, n, "(uint64_t) (%s < %s)", a, b); break;
        case SLP_OP_LE: snprintf(s, n, "(uint64_t) (%s <= %s)", a, b); break;
        case SLP_OP_DIV: snprintf(s, n, "%s / %s", a, b); break;
        case SLP_OP_REM: snprintf(s, n, "%s %% %s", a, b); break;
        case SLP_OP_INV: snprintf(s, n, "slp_c_inv(%s)", a); break;
        case SLP_OP_MADD52LO:
            snprintf(s, n, "%s + ((%s * %s) & UINT64_C(0xfffffffffffff))", c, a, b);
            break;
        case SLP_OP_MADD52HI:
            snprintf(s, n, "%s + (uint64_t) (((unsigned __int128) (%s << 12) * (%s << 12)) >> 76)", c, a, b);
            break;
        /* (of limbs: the result cast to its type) */
        case SLP_OP_SET_Z64: snprintf(s, n, "(uint64_t) %s", a); break;
        case SLP_OP_GET_Z64: snprintf(s, n, "(int64_t) %s", a); break;
        case SLP_OP_ROTL: snprintf(s, n, "slp_c_rotl%d(%s, %s)", w, a, b); break;
        case SLP_OP_ROTR: snprintf(s, n, "slp_c_rotr%d(%s, %s)", w, a, b); break;
        default:
            return 0;
    }
    return 1;
}

/* Prints the value v of p as a uint64_t, a float as its bits. */
static void
_c_word(FILE * out, const slp_struct * p, slp_val v)
{
    if (p->vals[v].type == SLP_MAIN && _c_flt(p) != 0)
        fprintf(out, "slp_c_b%s(v%u)", (_c_flt(p) == 64) ? "d" : "f", (unsigned) v);
    else
        fprintf(out, "(uint64_t) v%u", (unsigned) v);
}

/* Prints p, the program name or the body of one of its functions, as a C function.
 * Returns as slp_emit_c. */
static int
_c_function(FILE * out, const slp_struct * p, const char * name)
{
    slong ix, k, depth = 1;
    slong * fi;
    int has_main = 0, ended = 0, body = (p->func != SLP_NONE);

    for (k = 0; k < p->nr_vals; k++)
        has_main |= (p->vals[k].type == SLP_MAIN);
    if (has_main && p->ctx->which_ring != GR_CTX_LIMB && _c_flt(p) == 0)
        return -1;

    /* the FI of each IF */
    fi = flint_malloc(FLINT_MAX(p->nr_ins, 1) * sizeof(slong));
    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == SLP_OP_FI)
            fi[_c_slots(p, p->ins + ix)[p->ins[ix].nr_in]] = ix;

    /* the signature */
    if (body)
        fprintf(out, "\nstatic void %s_f%u(uint64_t * res%s", name, (unsigned) p->func, (p->nr_args != 0) ? ", " : "");
    else
        fprintf(out, "\nslp_c_ret %s(", name);
    for (k = 0; k < p->nr_args; k++)
    {
        const slp_arg_struct * a = p->args + k;

        if (k > 0)
            fputs(", ", out);
        if (a->is_array)
            fprintf(out, "%s * SLP_C_RESTRICT A%u", _c_type(p, p->arrs[a->idx].type), (unsigned) a->idx);
        else
            fprintf(out, "%s v%u", _c_type(p, p->vals[a->idx].type), (unsigned) a->idx);
    }
    if (p->nr_args == 0 && !body)
        fputs("void", out);
    fputs(")\n{\n", out);

    /* the values, constants given */
    for (k = 0; k < p->nr_vals; k++)
    {
        const slp_val_info_struct * v = p->vals + k;

        if (v->kind == SLP_VAL_INS)
            fprintf(out, "    %s v%ld;\n", _c_type(p, v->type), (long) k);
        else if (v->kind == SLP_VAL_CONST)
        {
            uint64_t w = (v->type == SLP_MAIN)
                ? _slp_word_get(GR_ENTRY(p->cst, v->aux, p->ctx->sizeof_elem), p->ctx->sizeof_elem)
                : p->cst64[v->aux];

            if (v->type == SLP_MAIN && _c_flt(p) != 0)
                fprintf(out, "    const %s v%ld = slp_c_%s(UINT64_C(0x%llx));\n", _c_type(p, v->type),
                        (long) k, (_c_flt(p) == 64) ? "d" : "f", (unsigned long long) w);
            else
                fprintf(out, "    const %s v%ld = (%s) UINT64_C(0x%llx);\n", _c_type(p, v->type), (long) k,
                        _c_type(p, v->type), (unsigned long long) w);
        }
    }
    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == SLP_OP_DO_END)
            fprintf(out, "    uint64_t d%ld;\n", (long) ix);
    fputs("\n", out);

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _c_slots(p, ins);
        slp_op_t op = (slp_op_t) ins->op;
        slong nin = ins->nr_in;
        slp_val r = ins->out0;
        int type = (nin > 0 && s[0] != SLP_NONE) ? p->vals[s[0]].type : SLP_Z64;
        char e[256], a[16], b[16], c[16];

        ended = 0;
        switch (op)
        {
            case SLP_OP_RETURN:
                for (k = 0; k < nin && body; k++)
                {
                    if (s[k] == SLP_NONE)
                        continue;
                    _c_indent(out, depth);
                    fprintf(out, "res[%ld] = ", (long) k);
                    _c_word(out, p, s[k]);
                    fputs(";\n", out);
                }
                _c_indent(out, depth);
                ended = 1;
                if (body)
                {
                    fputs("return;\n", out);
                    break;
                }
                fprintf(out, "return (slp_c_ret) { ");
                for (k = 0; k < 2; k++)
                {
                    if (s[k] == SLP_NONE)
                        fputs("0", out);
                    else
                        _c_word(out, p, s[k]);
                    fputs(k == 0 ? ", " : " };\n", out);
                }
                break;

            case SLP_OP_CALL:
                _c_indent(out, depth);
                fprintf(out, "{ uint64_t t[%d]; %s_f%u(t", FLINT_MAX(ins->nr_out, 1), name, (unsigned) s[nin]);
                for (k = 0; k < nin; k++)
                    fprintf(out, ", v%u", (unsigned) s[k]);
                fputs(");", out);
                for (k = 0; k < ins->nr_out; k++)
                {
                    slp_val v = r + k;

                    if (p->vals[v].type == SLP_MAIN && _c_flt(p) != 0)
                        fprintf(out, " v%u = slp_c_%s(t[%ld]);", (unsigned) v, (_c_flt(p) == 64) ? "d" : "f", (long) k);
                    else
                        fprintf(out, " v%u = (%s) t[%ld];", (unsigned) v, _c_type(p, p->vals[v].type), (long) k);
                }
                fputs(" }\n", out);
                break;

            case SLP_OP_LOOP_BEGIN:
            {
                int32_t min = (int32_t) s[nin], mult = (int32_t) s[nin + 1];

                _c_indent(out, depth);
                fprintf(out, "v%u = 0;\n", (unsigned) r);
                for (k = 1; k < nin; k++)
                {
                    _c_indent(out, depth);
                    fprintf(out, "v%u = v%u;\n", (unsigned) (r + k), (unsigned) s[k]);
                }
                /* what the program promises */
                _c_indent(out, depth);
                fprintf(out, "if (!(v%u >= %d && v%u %% %d == 0)) __builtin_unreachable();\n",
                        (unsigned) s[0], (int) min, (unsigned) s[0], (int) mult);
                if (min < 1)
                {
                    _c_indent(out, depth);
                    fprintf(out, "if (v%u > 0)\n", (unsigned) s[0]);
                }
                _c_indent(out, depth);
                fputs("do {\n", out);
                depth++;
                break;
            }

            case SLP_OP_LOOP_END:
            {
                slp_val index = s[nin];
                slp_ins_srcptr lb = p->ins + p->vals[index].aux;

                _c_parallel(out, p, depth, index + 1, s, nin);
                depth--;
                _c_indent(out, depth);
                fprintf(out, "} while (++v%u < v%u);\n", (unsigned) index, (unsigned) _c_slots(p, lb)[0]);
                for (k = 0; k < ins->nr_out; k++)
                {
                    _c_indent(out, depth);
                    fprintf(out, "v%u = v%u;\n", (unsigned) (r + k), (unsigned) (index + 1 + k));
                }
                break;
            }

            case SLP_OP_DO_BEGIN:
                for (k = 0; k < nin; k++)
                {
                    _c_indent(out, depth);
                    fprintf(out, "v%u = v%u;\n", (unsigned) (r + k), (unsigned) s[k]);
                }
                _c_indent(out, depth);
                fputs("do {\n", out);
                depth++;
                break;

            case SLP_OP_DO_END:
            {
                slp_val first = p->ins[s[nin]].out0;

                /* (the condition is read before the carried values change) */
                _c_indent(out, depth);
                fprintf(out, "d%ld = (uint64_t) v%u;\n", (long) ix, (unsigned) s[0]);
                _c_parallel(out, p, depth, first, s + 1, nin - 1);
                depth--;
                _c_indent(out, depth);
                fprintf(out, "} while (d%ld != 0);\n", (long) ix);
                for (k = 0; k < ins->nr_out; k++)
                {
                    _c_indent(out, depth);
                    fprintf(out, "v%u = v%u;\n", (unsigned) (r + k), (unsigned) (first + k));
                }
                break;
            }

            case SLP_OP_IF:
                _c_indent(out, depth);
                fprintf(out, "if (v%u) {\n", (unsigned) s[0]);
                depth++;
                break;

            case SLP_OP_ELSE:
            {
                slp_val res = p->ins[fi[s[nin]]].out0;

                for (k = 0; k < nin; k++)
                {
                    _c_indent(out, depth);
                    fprintf(out, "v%u = v%u;\n", (unsigned) (res + k), (unsigned) s[k]);
                }
                _c_indent(out, depth - 1);
                fputs("} else {\n", out);
                break;
            }

            case SLP_OP_FI:
                for (k = 0; k < nin; k++)
                {
                    _c_indent(out, depth);
                    fprintf(out, "v%u = v%u;\n", (unsigned) (r + k), (unsigned) s[k]);
                }
                depth--;
                _c_indent(out, depth);
                fputs("}\n", out);
                break;

            case SLP_OP_LOAD:
                _c_indent(out, depth);
                fprintf(out, "v%u = A%u[v%u + %d];\n", (unsigned) r, (unsigned) s[1],
                        (unsigned) s[0], (int) (int32_t) s[2]);
                break;

            case SLP_OP_STORE:
                _c_indent(out, depth);
                fprintf(out, "A%u[v%u + %d] = v%u;\n", (unsigned) s[2], (unsigned) s[1],
                        (int) (int32_t) s[3], (unsigned) s[0]);
                break;

            /* (scalars, as all here) */
            case SLP_OP_LOAD_IF:
                _c_indent(out, depth);
                fprintf(out, "v%u = v%u ? A%u[v%u + %d] : 0;\n", (unsigned) r, (unsigned) s[1],
                        (unsigned) s[2], (unsigned) s[0], (int) (int32_t) s[3]);
                break;

            case SLP_OP_STORE_IF:
                _c_indent(out, depth);
                fprintf(out, "if (v%u) A%u[v%u + %d] = v%u;\n", (unsigned) s[2], (unsigned) s[3],
                        (unsigned) s[1], (int) (int32_t) s[4], (unsigned) s[0]);
                break;

            case SLP_OP_BITS:
                _c_indent(out, depth);
                fprintf(out, "v%u = v%u & 1;\n", (unsigned) r, (unsigned) s[0]);
                break;

            case SLP_OP_ASSUME:
                _c_indent(out, depth);
                fprintf(out, "if (!v%u) __builtin_unreachable();\n", (unsigned) s[0]);
                break;

            case SLP_OP_MOVE:
                _c_indent(out, depth);
                fprintf(out, "v%u = v%u;\n", (unsigned) r, (unsigned) s[0]);
                break;

            case SLP_OP_SEL:
                _c_indent(out, depth);
                fprintf(out, "v%u = v%u ? v%u : v%u;\n", (unsigned) r, (unsigned) s[0],
                        (unsigned) s[1], (unsigned) s[2]);
                break;

            case SLP_OP_MULFULL:
                _c_indent(out, depth);
                if (_c_narrow(p) != 0)
                    fprintf(out, "{ uint64_t t = (uint64_t) v%u * v%u; v%u = (%s) t; v%u = (%s) (t >> %d); }\n",
                        (unsigned) s[0], (unsigned) s[1], (unsigned) r, _c_type(p, SLP_MAIN),
                        (unsigned) (r + 1), _c_type(p, SLP_MAIN), _c_narrow(p));
                else
                fprintf(out, "{ unsigned __int128 t = (unsigned __int128) v%u * v%u; "
                        "v%u = (uint64_t) t; v%u = (uint64_t) (t >> 64); }\n",
                        (unsigned) s[0], (unsigned) s[1], (unsigned) r, (unsigned) (r + 1));
                break;

            case SLP_OP_ADC:
            case SLP_OP_SBB:
                _c_indent(out, depth);
                /* (narrow: the carry is bit w of the sum, the borrow the
                   sign of the difference) */
                if (_c_narrow(p) != 0 && type == SLP_MAIN)
                    fprintf(out, "{ uint64_t t = (uint64_t) v%u %s v%u %s v%u; v%u = (%s) t; v%u = t >> %d; }\n",
                        (unsigned) s[0], (op == SLP_OP_ADC) ? "+" : "-", (unsigned) s[1],
                        (op == SLP_OP_ADC) ? "+" : "-", (unsigned) s[2], (unsigned) r,
                        _c_type(p, SLP_MAIN), (unsigned) (r + 1), (op == SLP_OP_ADC) ? _c_narrow(p) : 63);
                else
                fprintf(out, "{ unsigned long long c; v%u = slp_c_%sc(v%u, v%u, v%u, &c); v%u = c; }\n",
                        (unsigned) r, (op == SLP_OP_ADC) ? "add" : "sub", (unsigned) s[0],
                        (unsigned) s[1], (unsigned) s[2], (unsigned) (r + 1));
                break;

            case SLP_OP_DIVREM:
            case SLP_OP_DIVREM_PREINV:
                _c_indent(out, depth);
                fprintf(out, "v%u = v%u / v%u; v%u = v%u %% v%u;\n", (unsigned) r, (unsigned) s[0],
                        (unsigned) s[1], (unsigned) (r + 1), (unsigned) s[0], (unsigned) s[1]);
                break;

            case SLP_OP_UDIVREM_2BY1:
                _c_indent(out, depth);
                fprintf(out, "{ unsigned __int128 t = ((unsigned __int128) v%u << 64) | v%u; "
                        "v%u = (uint64_t) (t / v%u); v%u = (uint64_t) (t %% v%u); }\n",
                        (unsigned) s[0], (unsigned) s[1], (unsigned) r, (unsigned) s[2],
                        (unsigned) (r + 1), (unsigned) s[2]);
                break;

            default:
                snprintf(a, sizeof(a), "v%u", (unsigned) s[0]);
                snprintf(b, sizeof(b), "v%u", (unsigned) ((nin >= 2) ? s[1] : 0));
                snprintf(c, sizeof(c), "v%u", (unsigned) ((nin >= 3) ? s[2] : 0));
                if (_c_flt(p) != 0 && (type == SLP_MAIN || op == SLP_OP_SET_Z64 || op == SLP_OP_SET_BITS)
                        && op != SLP_OP_MULLO && op != SLP_OP_MULHI)
                {
                    if (!_c_expr_flt(e, sizeof(e), op, _c_flt(p), a, b, c))
                    {
                        flint_free(fi);
                        return -1;
                    }
                }
                else if (!_c_expr(e, sizeof(e), op, type, _c_narrow(p) ? _c_narrow(p) : 64, a, b, c))
                {
                    flint_free(fi);
                    return -1;
                }
                _c_indent(out, depth);
                if (_c_narrow(p) != 0 && p->vals[r].type == SLP_MAIN)
                    fprintf(out, "v%u = (%s) (%s);\n", (unsigned) r, _c_type(p, SLP_MAIN), e);
                else
                    fprintf(out, "v%u = %s;\n", (unsigned) r, e);
        }
    }

    if (!ended && !body)
        fputs("    return (slp_c_ret) { 0, 0 };\n", out);
    fputs("}\n", out);

    flint_free(fi);
    return 0;
}

/* Prints p as the C function name (and name_boxed), after its functions.
 * Returns 0, or -1 if p has MAIN values over another ring than the limbs,
 * doubles or floats. */
static int
slp_emit_c(FILE * out, const slp_struct * p, const char * name)
{
    slong k;

    for (k = 0; p->funcs != NULL && k < p->funcs->nr; k++)
        if (_c_function(out, p->funcs->body[k], name) != 0)
            return -1;
    if (_c_function(out, p, name) != 0)
        return -1;

    /* the boxed entry */
    fprintf(out, "\nvoid %s_boxed(uint64_t * ret, void * const * args)\n{\n", name);
    fprintf(out, "    slp_c_ret r = %s(", name);
    for (k = 0; k < p->nr_args; k++)
    {
        const slp_arg_struct * a = p->args + k;

        if (k > 0)
            fputs(", ", out);
        if (a->is_array)
            fprintf(out, "(%s *) args[%ld]", _c_type(p, p->arrs[a->idx].type), (long) k);
        else if (p->vals[a->idx].type == SLP_CARRY)
            fprintf(out, "(uint64_t) (*(const int *) args[%ld] != 0)", (long) k);
        else
            fprintf(out, "*(const %s *) args[%ld]", _c_type(p, p->vals[a->idx].type), (long) k);
    }
    fputs(");\n", out);
    fputs("    if (ret != 0) { ret[0] = r.r0; ret[1] = r.r1; }\n}\n", out);

    return 0;
}

#endif

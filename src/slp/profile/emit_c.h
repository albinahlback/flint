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
 * limbs and carries, carries being 0 or 1), declared at the top.  Loops
 * become do-while loops (with a test first if they may run no times),
 * updating their carried values at once at the end; ifs become ifs.  Carry
 * chains use __builtin_addcll and __builtin_subcll (clang, and GCC from 14
 * on), products of two limbs unsigned __int128.  Z64 arithmetic is C's,
 * with its undefined overflow as in slp.  Only programs over the limb ring
 * (or without MAIN values) are supported. */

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
        "\n"
        "typedef struct { uint64_t r0, r1; } slp_c_ret;\n"
        "\n"
        "static inline uint64_t slp_c_clz(uint64_t a) { return a ? (uint64_t) __builtin_clzll(a) : 64; }\n"
        "\n"
        "/* the inverse of odd a modulo 2^64, by Newton (3 bits to 96) */\n"
        "static inline uint64_t slp_c_inv(uint64_t a)\n"
        "{\n"
        "    uint64_t x = a;\n"
        "    int k;\n"
        "    for (k = 0; k < 5; k++)\n"
        "        x *= 2 - a * x;\n"
        "    return x;\n"
        "}\n");
}

static const uint32_t *
_c_slots(const slp_struct * p, slp_ins_srcptr ins)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
}

static const char *
_c_type(int type)
{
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
        fprintf(out, "%s t%ld = v%u;\n", _c_type(p->vals[v + k].type), (long) k, (unsigned) w[k]);
    }
    for (k = 0; k < n; k++)
    {
        _c_indent(out, depth + 1);
        fprintf(out, "v%u = t%ld;\n", (unsigned) (v + k), (long) k);
    }
    _c_indent(out, depth);
    fputs("}\n", out);
}

/* The expression of a one-value op, or NULL.  a, b and c name the inputs. */
static int
_c_expr(char * s, size_t n, slp_op_t op, int type, const char * a, const char * b, const char * c)
{
    int z = (type == SLP_Z64), carry = (type == SLP_CARRY);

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
        case SLP_OP_EQ: snprintf(s, n, "(uint64_t) (%s == %s)", a, b); break;
        case SLP_OP_NE: snprintf(s, n, "(uint64_t) (%s != %s)", a, b); break;
        case SLP_OP_LT: snprintf(s, n, "(uint64_t) (%s < %s)", a, b); break;
        case SLP_OP_LE: snprintf(s, n, "(uint64_t) (%s <= %s)", a, b); break;
        case SLP_OP_DIV: snprintf(s, n, "%s / %s", a, b); break;
        case SLP_OP_REM: snprintf(s, n, "%s %% %s", a, b); break;
        case SLP_OP_INV: snprintf(s, n, "slp_c_inv(%s)", a); break;
        default:
            return 0;
    }
    return 1;
}

/* Prints p as the C function name (and name_boxed).  Returns 0, or -1 if p
 * has MAIN values over another ring than the limbs. */
static int
slp_emit_c(FILE * out, const slp_struct * p, const char * name)
{
    slong ix, k, depth = 1;
    slong * fi;
    int has_main = 0, ended = 0;

    for (k = 0; k < p->nr_vals; k++)
        has_main |= (p->vals[k].type == SLP_MAIN);
    if (has_main && p->ctx->which_ring != GR_CTX_LIMB)
        return -1;

    /* the FI of each IF */
    fi = flint_malloc(FLINT_MAX(p->nr_ins, 1) * sizeof(slong));
    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == SLP_OP_FI)
            fi[_c_slots(p, p->ins + ix)[p->ins[ix].nr_in]] = ix;

    /* the signature */
    fprintf(out, "\nslp_c_ret %s(", name);
    for (k = 0; k < p->nr_args; k++)
    {
        const slp_arg_struct * a = p->args + k;

        if (k > 0)
            fputs(", ", out);
        if (a->is_array)
            fprintf(out, "%s * A%u", _c_type(p->arrs[a->idx].type), (unsigned) a->idx);
        else
            fprintf(out, "%s v%u", _c_type(p->vals[a->idx].type), (unsigned) a->idx);
    }
    if (p->nr_args == 0)
        fputs("void", out);
    fputs(")\n{\n", out);

    /* the values, constants given */
    for (k = 0; k < p->nr_vals; k++)
    {
        const slp_val_info_struct * v = p->vals + k;

        if (v->kind == SLP_VAL_INS)
            fprintf(out, "    %s v%ld;\n", _c_type(v->type), (long) k);
        else if (v->kind == SLP_VAL_CONST)
        {
            uint64_t w = (v->type == SLP_MAIN) ? ((const ulong *) p->cst)[v->aux] : p->cst64[v->aux];

            fprintf(out, "    const %s v%ld = (%s) UINT64_C(0x%llx);\n", _c_type(v->type), (long) k,
                    _c_type(v->type), (unsigned long long) w);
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
                _c_indent(out, depth);
                fprintf(out, "return (slp_c_ret) { ");
                for (k = 0; k < 2; k++)
                {
                    if (s[k] == SLP_NONE)
                        fputs("0", out);
                    else
                        fprintf(out, "(uint64_t) v%u", (unsigned) s[k]);
                    fputs(k == 0 ? ", " : " };\n", out);
                }
                ended = 1;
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
                fprintf(out, "{ unsigned __int128 t = (unsigned __int128) v%u * v%u; "
                        "v%u = (uint64_t) t; v%u = (uint64_t) (t >> 64); }\n",
                        (unsigned) s[0], (unsigned) s[1], (unsigned) r, (unsigned) (r + 1));
                break;

            case SLP_OP_ADC:
            case SLP_OP_SBB:
                _c_indent(out, depth);
                fprintf(out, "{ unsigned long long c; v%u = __builtin_%scll(v%u, v%u, v%u, &c); v%u = c; }\n",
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
                if (!_c_expr(e, sizeof(e), op, type, a, b, c))
                {
                    flint_free(fi);
                    return -1;
                }
                _c_indent(out, depth);
                fprintf(out, "v%u = %s;\n", (unsigned) r, e);
        }
    }

    if (!ended)
        fputs("    return (slp_c_ret) { 0, 0 };\n", out);
    fputs("}\n", out);

    /* the boxed entry */
    fprintf(out, "\nvoid %s_boxed(uint64_t * ret, void * const * args)\n{\n", name);
    fprintf(out, "    slp_c_ret r = %s(", name);
    for (k = 0; k < p->nr_args; k++)
    {
        const slp_arg_struct * a = p->args + k;

        if (k > 0)
            fputs(", ", out);
        if (a->is_array)
            fprintf(out, "(%s *) args[%ld]", _c_type(p->arrs[a->idx].type), (long) k);
        else if (p->vals[a->idx].type == SLP_CARRY)
            fprintf(out, "(uint64_t) (*(const int *) args[%ld] != 0)", (long) k);
        else
            fprintf(out, "*(const %s *) args[%ld]", _c_type(p->vals[a->idx].type), (long) k);
    }
    fputs(");\n", out);
    fputs("    if (ret != 0) { ret[0] = r.r0; ret[1] = r.r1; }\n}\n", out);

    flint_free(fi);
    return 0;
}

#endif

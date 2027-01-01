/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <inttypes.h>
#include <stdio.h>
#include "gr.h"
#include "slp.h"

/* Writing pieces ************************************************************/

static int
_write_fmt_i64(gr_stream_t out, int64_t x)
{
    char buf[32];
    snprintf(buf, sizeof(buf), "%" PRId64, x);
    return gr_stream_write(out, buf);
}

static int
_write_fmt_u64(gr_stream_t out, uint64_t x)
{
    char buf[32];
    snprintf(buf, sizeof(buf), "%" PRIu64, x);
    return gr_stream_write(out, buf);
}

/* Values are written in hexadecimal, all with the same width. */
static int
_write_val(gr_stream_t out, slp_srcptr p, int width, slp_val v)
{
    char buf[32];

    if (v == SLP_NONE)
        return gr_stream_write(out, "%none");

    if ((slong) v >= p->nr_vals)
        snprintf(buf, sizeof(buf), "%%?%" PRIx32, v);
    else
        snprintf(buf, sizeof(buf), "%%%0*" PRIx32, width, v);

    return gr_stream_write(out, buf);
}

static int
_write_arr(gr_stream_t out, slp_srcptr p, slp_arr a)
{
    char buf[32];

    if ((slong) a >= p->nr_arrs)
        snprintf(buf, sizeof(buf), "@?%" PRIu32, a);
    else
        snprintf(buf, sizeof(buf), "@%" PRIu32, a);

    return gr_stream_write(out, buf);
}

static int
_write_func(gr_stream_t out, slp_srcptr p, slp_func f)
{
    char buf[32];

    snprintf(buf, sizeof(buf), (p->funcs == NULL || (slong) f >= p->funcs->nr) ? "$?%" PRIu32 : "$%" PRIu32, f);
    return gr_stream_write(out, buf);
}

static int
_write_type(gr_stream_t out, uint8_t type)
{
    char buf[32];

    switch (type)
    {
        case SLP_Z64:   return gr_stream_write(out, "z64");
        case SLP_CARRY: return gr_stream_write(out, "carry");
        case SLP_MAIN:  return gr_stream_write(out, "main");
        default:
            snprintf(buf, sizeof(buf), "<type %d>", (int) type);
            return gr_stream_write(out, buf);
    }
}

/* Writes the values v[0], ..., v[nr - 1] separated by commas. */
static int
_write_vals(gr_stream_t out, slp_srcptr p, int width,
        const uint32_t * v, slong nr)
{
    int status = GR_SUCCESS;
    slong ix;

    for (ix = 0; ix < nr; ix++)
    {
        if (ix != 0)
            status |= gr_stream_write(out, ", ");
        status |= _write_val(out, p, width, v[ix]);
    }

    return status;
}

/* Writes v where it is defined: with its lanes, if it has several. */
static int
_write_def(gr_stream_t out, slp_srcptr p, int width, slp_val v)
{
    char buf[32];
    int status = _write_val(out, p, width, v);

    if ((slong) v < p->nr_vals && p->vals[v].lanes != 1)
    {
        snprintf(buf, sizeof(buf), "<%d>", (int) p->vals[v].lanes);
        status |= gr_stream_write(out, buf);
    }

    return status;
}

/* Writes the outputs of ins followed by " = ", if it has any. */
static int
_write_outs(gr_stream_t out, slp_srcptr p, int width, slp_ins_srcptr ins)
{
    int status = GR_SUCCESS;
    slong ix;

    if (ins->nr_out == 0)
        return status;

    for (ix = 0; ix < ins->nr_out; ix++)
    {
        if (ix != 0)
            status |= gr_stream_write(out, ", ");
        status |= _write_def(out, p, width, ins->out0 + ix);
    }

    return status | gr_stream_write(out, " = ");
}

/* Writes "[%i + off]" for an index value and a signed offset slot. */
static int
_write_index(gr_stream_t out, slp_srcptr p, int width,
        slp_val i, uint32_t off)
{
    int64_t x = (int32_t) off;
    int status;

    status = gr_stream_write(out, "[");
    status |= _write_val(out, p, width, i);
    status |= gr_stream_write(out, (x < 0) ? " - " : " + ");
    status |= _write_fmt_i64(out, (x < 0) ? -x : x);
    return status | gr_stream_write(out, "]");
}

static int
_write_indent(gr_stream_t out, slong depth)
{
    int status = GR_SUCCESS;
    slong ix;

    for (ix = 0; ix <= depth; ix++)
        status |= gr_stream_write(out, "    ");

    return status;
}

/* Program parts *************************************************************/

/* Number of hexadecimal digits needed for the largest value id. */
static int
_val_width(slp_srcptr p)
{
    int width = 1;
    ulong max = (p->nr_vals > 1) ? p->nr_vals - 1 : 0;

    while (max >= 16)
    {
        max /= 16;
        width++;
    }

    return width;
}

/* The word and form of an argument, if it is not as the ring has it. */
static int
_write_word(gr_stream_t out, slp_arg_srcptr arg)
{
    int status = GR_SUCCESS;

    if (arg->word != 0)
    {
        status |= gr_stream_write(out, " as u");
        status |= gr_stream_write_si(out, arg->word);
    }
    if (arg->form == SLP_FORM_MONTGOMERY)
        status |= gr_stream_write(out, " as montgomery");
    return status;
}

static int
_write_signature(gr_stream_t out, slp_srcptr p, int width)
{
    static const char * kinds[] = { "input", "output", "inplace" };
    int status;
    slong ix;

    status = gr_stream_write(out, "fn ");
    if (p->func != SLP_NONE)
    {
        status |= _write_func(out, p, p->func);
        status |= gr_stream_write(out, " ");
    }
    status |= gr_stream_write(out, "(");

    for (ix = 0; ix < p->nr_args; ix++)
    {
        slp_arg_srcptr arg = p->args + ix;

        if (ix != 0)
            status |= gr_stream_write(out, ", ");

        if (!arg->is_array)
        {
            status |= _write_val(out, p, width, arg->idx);
            status |= gr_stream_write(out, ": ");
            if ((slong) arg->idx < p->nr_vals)
                status |= _write_type(out, p->vals[arg->idx].type);
            else
                status |= gr_stream_write(out, "?");
            status |= _write_word(out, arg);
        }
        else if ((slong) arg->idx >= p->nr_arrs)
        {
            status |= _write_arr(out, p, arg->idx);
            status |= gr_stream_write(out, ": ?");
        }
        else
        {
            slp_arr_info_srcptr arr = p->arrs + arg->idx;

            status |= _write_arr(out, p, arg->idx);
            status |= gr_stream_write(out, ": ");
            status |= gr_stream_write(out, (arr->kind <= SLP_ARR_INPLACE) ? kinds[arr->kind] : "<kind ?>");
            status |= gr_stream_write(out, " ");
            status |= _write_type(out, arr->type);
            status |= _write_word(out, arg);
            status |= gr_stream_write(out, "[");
            if (arr->len == SLP_NONE)
                status |= gr_stream_write(out, "?");
            else
                status |= _write_val(out, p, width, arr->len);
            if (arr->times != SLP_NONE)
            {
                status |= gr_stream_write(out, " * ");
                status |= _write_val(out, p, width, arr->times);
            }
            status |= gr_stream_write(out, "]");
        }
    }

    return status | gr_stream_write(out, ")\n");
}

static int
_write_constants(gr_stream_t out, slp_srcptr p, int width)
{
    int status = GR_SUCCESS;
    slong ix;

    for (ix = 0; ix < p->nr_vals; ix++)
    {
        slp_val_info_srcptr v = p->vals + ix;

        if (v->kind != SLP_VAL_CONST)
            continue;

        status |= _write_indent(out, 0);
        status |= _write_val(out, p, width, ix);
        status |= gr_stream_write(out, " = const ");
        status |= _write_type(out, v->type);
        status |= gr_stream_write(out, " ");

        if (v->type == SLP_MAIN)
        {
            if ((slong) v->aux < p->nr_cst)
                status |= gr_write(out, GR_ENTRY(p->cst, v->aux, p->ctx->sizeof_elem), p->ctx);
            else
                status |= gr_stream_write(out, "?");
        }
        else if ((slong) v->aux >= p->nr_cst64)
            status |= gr_stream_write(out, "?");
        else if (v->type == SLP_Z64)
            status |= _write_fmt_i64(out, (int64_t) p->cst64[v->aux]);
        else
            status |= _write_fmt_u64(out, p->cst64[v->aux]);

        status |= gr_stream_write(out, "\n");
    }

    return status;
}

/* Instructions **************************************************************/

/* Returns the operand slots of ins, or NULL if they are out of range. */
static const uint32_t *
_slots(slp_srcptr p, slp_ins_srcptr ins, slong nr_slots)
{
    if (nr_slots <= 4)
        return ins->in;

    if ((slong) ins->in[0] + nr_slots > p->nr_ext)
        return NULL;

    return p->ext + ins->in[0];
}

/* For a LOOP_BEGIN, DO_BEGIN or IF, match[ix] is the index of the
 * instruction closing it; for a LOOP_END, DO_END, ELSE or FI, it is the
 * index of the instruction opening it.  Otherwise, or if there is none, it is -1. */
static void
_match_blocks(slong * match, slp_srcptr p)
{
    slong * stack = flint_malloc(FLINT_MAX(p->nr_ins, 1) * sizeof(slong));
    char * has_else = flint_malloc(FLINT_MAX(p->nr_ins, 1));
    slong ix, top, depth = 0;

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        uint16_t op = p->ins[ix].op;

        match[ix] = -1;
        top = (depth > 0) ? stack[depth - 1] : -1;

        if (op == SLP_OP_LOOP_BEGIN || op == SLP_OP_DO_BEGIN || op == SLP_OP_IF)
        {
            has_else[depth] = 0;
            stack[depth++] = ix;
        }
        else if (top < 0)
        {
            continue;
        }
        else if ((op == SLP_OP_LOOP_END && p->ins[top].op == SLP_OP_LOOP_BEGIN)
                || (op == SLP_OP_DO_END && p->ins[top].op == SLP_OP_DO_BEGIN)
                || (op == SLP_OP_FI && p->ins[top].op == SLP_OP_IF))
        {
            depth--;
            match[ix] = top;
            match[top] = ix;
        }
        else if (op == SLP_OP_ELSE && p->ins[top].op == SLP_OP_IF
                && !has_else[depth - 1])
        {
            has_else[depth - 1] = 1;
            match[ix] = top;
        }
    }

    flint_free(has_else);
    flint_free(stack);
}

static int
_write_loop_begin(gr_stream_t out, slp_srcptr p, int width,
        slp_ins_srcptr ins, const uint32_t * s, slong end, slong depth)
{
    slong nr_prop = ins->nr_in - 1, ix;
    int status = _write_indent(out, depth);

    if (end >= 0 && p->ins[end].nr_out != 0)
    {
        status |= _write_outs(out, p, width, p->ins + end);
    }

    status |= gr_stream_write(out, "for ");
    status |= _write_val(out, p, width, ins->out0);
    status |= gr_stream_write(out, " in 0..");
    status |= _write_val(out, p, width, s[0]);
    status |= gr_stream_write(out, " (min ");
    status |= _write_fmt_i64(out, (int32_t) s[1 + nr_prop]);
    status |= gr_stream_write(out, ", mult ");
    status |= _write_fmt_i64(out, (int32_t) s[2 + nr_prop]);
    if (ins->flags & SLP_INS_INDEPENDENT)
        status |= gr_stream_write(out, ", independent");
    if (_slp_loop_expected(ins) != 0)
    {
        char buf[32];

        snprintf(buf, sizeof(buf), ", expect %.12g", _slp_loop_expected(ins));
        status |= gr_stream_write(out, buf);
    }
    status |= gr_stream_write(out, ")");

    if (nr_prop > 0)
    {
        status |= gr_stream_write(out, " propagate (");
        for (ix = 0; ix < nr_prop; ix++)
        {
            if (ix != 0)
                status |= gr_stream_write(out, ", ");
            status |= _write_def(out, p, width, ins->out0 + 1 + ix);
            status |= gr_stream_write(out, " = ");
            status |= _write_val(out, p, width, s[1 + ix]);
        }
        status |= gr_stream_write(out, ")");
    }

    if (end < 0)
        status |= gr_stream_write(out, "  # not closed");

    status |= gr_stream_write(out, "\n");
    status |= _write_indent(out, depth);
    return status | gr_stream_write(out, "{\n");
}

static int
_write_loop_end(gr_stream_t out, slp_srcptr p, int width,
        slp_ins_srcptr ins, const uint32_t * s, slong begin, slong depth)
{
    slong nr_prop = ins->nr_in;
    int status = GR_SUCCESS;

    if (nr_prop > 0)
    {
        status |= _write_indent(out, depth + 1);
        status |= gr_stream_write(out, "next ");
        status |= _write_vals(out, p, width, s, nr_prop);
        status |= gr_stream_write(out, "\n");
    }

    status |= _write_indent(out, depth);
    status |= gr_stream_write(out, "}");

    if (begin < 0)
    {
        status |= gr_stream_write(out, "  # no matching for");
    }
    else if (s[nr_prop] != p->ins[begin].out0)
    {
        status |= gr_stream_write(out, "  # closes ");
        status |= _write_val(out, p, width, s[nr_prop]);
    }

    return status | gr_stream_write(out, "\n");
}

static int
_write_do_begin(gr_stream_t out, slp_srcptr p, int width,
        slp_ins_srcptr ins, const uint32_t * s, slong end, slong depth)
{
    slong nr_prop = ins->nr_in, ix;
    int status = _write_indent(out, depth);

    if (end >= 0 && p->ins[end].nr_out != 0)
        status |= _write_outs(out, p, width, p->ins + end);

    status |= gr_stream_write(out, "do");

    if (nr_prop > 0)
    {
        status |= gr_stream_write(out, " propagate (");
        for (ix = 0; ix < nr_prop; ix++)
        {
            if (ix != 0)
                status |= gr_stream_write(out, ", ");
            status |= _write_def(out, p, width, ins->out0 + ix);
            status |= gr_stream_write(out, " = ");
            status |= _write_val(out, p, width, s[ix]);
        }
        status |= gr_stream_write(out, ")");
    }

    if (end < 0)
        status |= gr_stream_write(out, "  # not closed");

    status |= gr_stream_write(out, "\n");
    status |= _write_indent(out, depth);
    return status | gr_stream_write(out, "{\n");
}

static int
_write_do_end(gr_stream_t out, slp_srcptr p, int width,
        slp_ins_srcptr ins, const uint32_t * s, slong begin, slong depth)
{
    slong nr_prop = ins->nr_in - 1;
    int status = GR_SUCCESS;

    if (nr_prop > 0)
    {
        status |= _write_indent(out, depth + 1);
        status |= gr_stream_write(out, "next ");
        status |= _write_vals(out, p, width, s + 1, nr_prop);
        status |= gr_stream_write(out, "\n");
    }

    status |= _write_indent(out, depth);
    status |= gr_stream_write(out, "} while ");
    status |= _write_val(out, p, width, s[0]);

    if (begin < 0)
    {
        status |= gr_stream_write(out, "  # no matching do");
    }
    else if (s[1 + nr_prop] != (uint32_t) begin)
    {
        char buf[64];
        snprintf(buf, sizeof(buf), "  # closes instruction %" PRIu32, s[1 + nr_prop]);
        status |= gr_stream_write(out, buf);
    }

    return status | gr_stream_write(out, "\n");
}

static int
_write_if(gr_stream_t out, slp_srcptr p, int width,
        slp_ins_srcptr ins, const uint32_t * s, slong end, slong depth)
{
    int status = _write_indent(out, depth);

    if (end >= 0 && p->ins[end].nr_out != 0)
        status |= _write_outs(out, p, width, p->ins + end);

    status |= gr_stream_write(out, "if ");
    status |= _write_val(out, p, width, s[0]);

    /* (how often it is taken) */
    if (ins->flags != 0)
    {
        char buf[32];

        snprintf(buf, sizeof(buf), " prob %.3f", ins->flags / 256.0);
        status |= gr_stream_write(out, buf);
    }

    if (end < 0)
        status |= gr_stream_write(out, "  # not closed");

    status |= gr_stream_write(out, "\n");
    status |= _write_indent(out, depth);
    return status | gr_stream_write(out, "{\n");
}

/* Writes the yield of an if arm and the closing brace, and for an ELSE the
 * "else {" opening the next arm.  begin is the matching IF, or -1. */
static int
_write_if_close(gr_stream_t out, slp_srcptr p, int width,
        slp_ins_srcptr ins, const uint32_t * s, slong begin, slong depth)
{
    slong nr_res = ins->nr_in;
    int status = GR_SUCCESS;

    if (nr_res > 0)
    {
        status |= _write_indent(out, depth + 1);
        status |= gr_stream_write(out, "yield ");
        status |= _write_vals(out, p, width, s, nr_res);
        status |= gr_stream_write(out, "\n");
    }

    status |= _write_indent(out, depth);
    status |= gr_stream_write(out, "}");

    if (begin < 0)
    {
        status |= gr_stream_write(out, "  # no matching if");
    }
    else if (s[nr_res] != (uint32_t) begin)
    {
        char buf[64];
        snprintf(buf, sizeof(buf), "  # closes instruction %" PRIu32, s[nr_res]);
        status |= gr_stream_write(out, buf);
    }

    if (ins->op == SLP_OP_ELSE)
    {
        status |= gr_stream_write(out, "\n");
        status |= _write_indent(out, depth);
        status |= gr_stream_write(out, "else\n");
        status |= _write_indent(out, depth);
        status |= gr_stream_write(out, "{");
    }

    return status | gr_stream_write(out, "\n");
}

static int
_write_ins(gr_stream_t out, slp_srcptr p, int width,
        slp_ins_srcptr ins, const uint32_t * s, slong depth)
{
    slp_op_info_srcptr info = slp_op_info + ins->op;
    int status = _write_indent(out, depth);

    switch (ins->op)
    {
        case SLP_OP_LOAD:
        case SLP_OP_LOAD_IF:
        case SLP_OP_STORE:
        case SLP_OP_STORE_IF:
        {
            int i = _slp_op_index((slp_op_t) ins->op);

            if (i == 0)
                status |= _write_outs(out, p, width, ins);
            status |= gr_stream_write(out, info->name);
            status |= gr_stream_write(out, " ");
            status |= _write_arr(out, p, s[ins->nr_in]);
            status |= _write_index(out, p, width, s[i], s[ins->nr_in + 1]);
            if (i == 1)
            {
                status |= gr_stream_write(out, ", ");
                status |= _write_val(out, p, width, s[0]);
            }
            /* the condition */
            if (ins->nr_in == i + 2)
            {
                status |= gr_stream_write(out, " if ");
                status |= _write_val(out, p, width, s[i + 1]);
            }
            break;
        }

        case SLP_OP_INSERT:
        case SLP_OP_EXTRACT:
        {
            char buf[32];

            status |= _write_outs(out, p, width, ins);
            status |= gr_stream_write(out, info->name);
            status |= gr_stream_write(out, " ");
            status |= _write_val(out, p, width, s[0]);
            snprintf(buf, sizeof(buf), "[%" PRIu32 "]", s[ins->nr_in]);
            status |= gr_stream_write(out, buf);
            if (ins->op == SLP_OP_INSERT)
            {
                status |= gr_stream_write(out, ", ");
                status |= _write_val(out, p, width, s[1]);
            }
            break;
        }

        case SLP_OP_PERM:
        {
            slong l, nr = p->vals[ins->out0].lanes;
            char buf[32];

            status |= _write_outs(out, p, width, ins);
            status |= gr_stream_write(out, "perm ");
            status |= _write_val(out, p, width, s[0]);
            for (l = 0; l < nr && (slong) s[1] + l < p->nr_perm; l++)
            {
                snprintf(buf, sizeof(buf), "%s%d", (l == 0) ? "[" : " ", (int) p->perm[s[1] + l]);
                status |= gr_stream_write(out, buf);
            }
            status |= gr_stream_write(out, (l == nr) ? "]" : "?");
            break;
        }

        case SLP_OP_RETURN:
            status |= gr_stream_write(out, "return ");
            status |= _write_vals(out, p, width, s,
                    (ins->nr_in == 2 && s[1] == SLP_NONE) ? 1 : ins->nr_in);
            break;

        case SLP_OP_CALL:
            status |= _write_outs(out, p, width, ins);
            status |= gr_stream_write(out, "call ");
            status |= _write_func(out, p, s[ins->nr_in]);
            if (ins->nr_in != 0)
            {
                status |= gr_stream_write(out, " ");
                status |= _write_vals(out, p, width, s, ins->nr_in);
            }
            break;

        default:
            status |= _write_outs(out, p, width, ins);
            status |= gr_stream_write(out, info->name);
            if (ins->flags & SLP_INS_EXACT)
                status |= gr_stream_write(out, "!");
            if (ins->nr_in != 0)
            {
                status |= gr_stream_write(out, " ");
                status |= _write_vals(out, p, width, s, ins->nr_in);
            }
    }

    return status | gr_stream_write(out, "\n");
}

/* Writes an instruction that cannot be decoded. */
static int
_write_bad_ins(gr_stream_t out, slp_srcptr p, int width,
        slp_ins_srcptr ins, const char * what, slong depth)
{
    char buf[64];
    int status = _write_indent(out, depth);

    status |= _write_outs(out, p, width, ins);
    snprintf(buf, sizeof(buf), "<%s %d>\n", what, (int) ins->op);
    return status | gr_stream_write(out, buf);
}

/* Main functions ************************************************************/

int
slp_write(gr_stream_t out, const slp_t p)
{
    int width = _val_width(p);
    int status = GR_SUCCESS;
    slong * match;
    slong ix, depth = 0;

    if (p->funcs != NULL && p->func == SLP_NONE)
        for (ix = 0; ix < p->funcs->nr; ix++)
        {
            status |= slp_write(out, p->funcs->body[ix]);
            status |= gr_stream_write(out, "\n");
        }

    status |= _write_signature(out, p, width);
    status |= _write_constants(out, p, width);

    match = flint_malloc(FLINT_MAX(p->nr_ins, 1) * sizeof(slong));
    _match_blocks(match, p);

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s;

        if (ins->op >= SLP_OP_COUNT)
        {
            status |= _write_bad_ins(out, p, width, ins, "op", depth);
            continue;
        }

        s = _slots(p, ins, ins->nr_in + slp_op_nr_imm((slp_op_t) ins->op));
        if (s == NULL)
        {
            status |= _write_bad_ins(out, p, width, ins, "bad ext for op", depth);
            continue;
        }

        if (ins->op == SLP_OP_LOOP_BEGIN)
        {
            status |= _write_loop_begin(out, p, width, ins, s, match[ix], depth);
            depth++;
        }
        else if (ins->op == SLP_OP_DO_BEGIN)
        {
            status |= _write_do_begin(out, p, width, ins, s, match[ix], depth);
            depth++;
        }
        else if (ins->op == SLP_OP_IF)
        {
            status |= _write_if(out, p, width, ins, s, match[ix], depth);
            depth++;
        }
        else if (ins->op == SLP_OP_ELSE)
        {
            status |= _write_if_close(out, p, width, ins, s, match[ix],
                                      depth - (match[ix] >= 0));
        }
        else if (ins->op == SLP_OP_FI)
        {
            if (match[ix] >= 0)
                depth--;
            status |= _write_if_close(out, p, width, ins, s, match[ix], depth);
        }
        else if (ins->op == SLP_OP_LOOP_END)
        {
            if (match[ix] >= 0)
                depth--;
            status |= _write_loop_end(out, p, width, ins, s, match[ix], depth);
        }
        else if (ins->op == SLP_OP_DO_END)
        {
            if (match[ix] >= 0)
                depth--;
            status |= _write_do_end(out, p, width, ins, s, match[ix], depth);
        }
        else
        {
            status |= _write_ins(out, p, width, ins, s, depth);
        }
    }

    flint_free(match);
    return status;
}

int
slp_fprint(FILE * fp, const slp_t p)
{
    gr_stream_t out;
    gr_stream_init_file(out, fp);
    return slp_write(out, p);
}

int
slp_print(const slp_t p)
{
    return slp_fprint(stdout, p);
}

int
slp_get_str(char ** s, const slp_t p)
{
    gr_stream_t out;
    int status;
    gr_stream_init_str(out);
    status = slp_write(out, p);
    *s = out->s;
    return status;
}

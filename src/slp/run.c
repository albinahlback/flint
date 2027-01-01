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
#include "longlong.h"
#include "ulong_extras.h"
#include "gr.h"
#include "mpn_mod.h"
#include "slp.h"

/* The interpreter first decodes p into one slp_dins_struct per instruction,
 * resolving what does not change while running: the slots, the jump
 * targets, and the class that decides how the operands are stored.  The
 * class and the op are fused into one code, so that running an instruction
 * is a single switch.
 *
 * Arithmetic has the class of its first operand: CLS_Z64, CLS_CARRY,
 * CLS_LIMB (MAIN over the limb ring of width 64), CLS_UINT (of width 8, 16
 * or 32), CLS_FLOAT (MAIN over a float ring) or CLS_MAIN.  LOAD and STORE
 * have CLS_Z64, CLS_LIMB, CLS_UINT, CLS_FLOAT or CLS_MAIN after the type
 * of the array.  MOVE and SEL
 * have CLS_WORD if the value is a word, else CLS_MAIN.
 *
 * LOOP_END, DO_END, ELSE and FI copy a list of values out of their block:
 * they have CLS_WORD if all of these are words; else CLS_SWAP if every MAIN
 * value among them is defined inside the block and occurs once in the list,
 * so that it is dead after the copy and may be swapped instead, and no word
 * among them is a carried value, which the copy may overwrite before
 * reading it; else CLS_MAIN.  A SEAM has CLS_WORD if its values are
 * words, else CLS_MAIN, and a LOOP_BEGIN has CLS_WORD if its loop has
 * SEAMs.  Everything else has CLS_NONE.
 *
 * Each function has values of its own, set up at its first call and used by
 * all later ones, as none is called while it runs. */

enum { CLS_NONE, CLS_WORD, CLS_Z64, CLS_CARRY, CLS_LIMB, CLS_UINT, CLS_FLOAT, CLS_MAIN, CLS_SWAP };

#define CODE(cls, op) ((cls) * SLP_OP_COUNT + (op))

/* The code of all ops from LOAD on with a value of several lanes. */
#define CODE_LANES CODE(CLS_NONE, SLP_OP_BROADCAST)

typedef struct
{
    uint16_t code;
    uint8_t op;
    uint8_t nr_in;
    slp_val r;              /* the first output */
    uint32_t aux;           /* see _decode */
    int32_t jump;           /* see _decode */
    const uint32_t * s;     /* the slots */
}
slp_dins_struct;

STATIC_ASSERT((CLS_SWAP + 1) * SLP_OP_COUNT <= UINT16_MAX + 1);

/* For checking the loops said to have independent iterations, in debug
 * mode: how an element of an array was last accessed in a loop of these
 * open at some depth (counting only these). */
typedef struct
{
    uint64_t run;           /* which run of a loop, from 1 on */
    int64_t iter;           /* the iteration, or -1 if several read it */
    int64_t written;
}
_touch_struct;

typedef struct
{
    slong depth;            /* the loops open */
    slp_val * index;        /* by depth: the index of the loop, */
    uint64_t * run;         /* and which run of a loop this is, */
    uint64_t nr_run;        /* of these so far */
    _touch_struct ** touch; /* by depth nr_arrs + array: its elements, or
                               NULL before any access */
    slong nr_touch;
}
_indep_struct;

/* Z64 and CARRY values, and MAIN values over the limb ring (below 2^w) or a
 * float ring (as the bits of the double, or of the float in the low half),
 * are stored as words in w; other MAIN values in the gr vector m.  Both are
 * indexed by value, and by lane: lane l of value v is at v + l nr_vals. */
typedef struct slp_runner
{
    slp_srcptr p;
    struct slp_runner * main;   /* that of the program */
    struct slp_runner * func;   /* of the program: those of its functions, with
                                   p = NULL before the first call; or NULL */
    const uint32_t * ret;       /* the slots of the RETURN that ended it */
    gr_ctx_struct * ctx;
    slong sz;
    int limb;               /* over the limb ring, its width w, else 0 */
    uint64_t mask;          /* 2^w - 1 */
    int flt;                /* over a float ring, its width (32 or 64),
                               else 0 */
    uint64_t * w;
    gr_ptr m;
    void ** base;           /* per array: its first entry */
    ulong form[2][MPN_MOD_MAX_LIMBS];   /* see _slp_form_scale, if an array is in
                                           Montgomery's form */
    int64_t * trip;         /* per LOOP_BEGIN: its trip count */
    slp_dins_struct * dins; /* per instruction */
    uint64_t * tw;          /* temporaries for parallel copies */
    gr_ptr tm;
    _indep_struct * ind;    /* or NULL, if nothing is to be checked */
    char * mem;             /* what slp_run allocated: the block of the
                               above, */
    int on_heap;            /* if not on its stack, */
    slong nr_gr;            /* beginning with this many ring elements */
    slong lanes;            /* the most lanes of a value */
}
slp_runner;

#define W(v) (R->w[v])
#define M(v) GR_ENTRY(R->m, (v), R->sz)
#define TM(k) GR_ENTRY(R->tm, (k), R->sz)
#define LANE(v, l) ((slong) (v) + (l) * R->p->nr_vals)

static void
_indep_free(_indep_struct * d)
{
    slong k;

    if (d == NULL)
        return;
    for (k = 0; k < d->nr_touch; k++)
        flint_free(d->touch[k]);
    flint_free(d->touch);
    flint_free(d->index);
    flint_free(d->run);
    flint_free(d);
}

/* Frees what slp_run allocated for R, */
static void
_clear_one(slp_runner * R)
{
    _indep_free(R->ind);
    if (R->nr_gr != 0)
        _gr_vec_clear((gr_ptr) R->mem, R->nr_gr, R->ctx);
    if (R->on_heap)
        flint_free(R->mem);
}

/* and for the program and all of its functions. */
static void
_clear(slp_runner * R)
{
    slong f;

    R = R->main;
    if (R->func != NULL)
    {
        for (f = 0; f < R->p->funcs->nr; f++)
            if (R->func[f].p != NULL)
                _clear_one(R->func + f);
        flint_free(R->func);
    }
    _clear_one(R);
}

/* (the throw may be caught) */
FLINT_NORETURN static void
_fail(slp_runner * R, slong ix, const char * what)
{
    slp_func f = R->p->func;

    _clear(R);
    if (f != SLP_NONE)
        flint_throw(FLINT_ERROR, "slp_run: function %wd, instruction %wd: %s\n", (slong) f, ix, what);
    flint_throw(FLINT_ERROR, "slp_run: instruction %wd: %s\n", ix, what);
}

/* Functions taking debug are inlined with it constant, so that CHECK costs
 * nothing when it is 0. */
#define CHECK(cond, what) do { if (debug && !(cond)) _fail(R, ix, what); } while (0)

/* Whether the word w is that of an element of sz bytes. */
static int
_fits(uint64_t w, slong sz)
{
    return sz == 8 || (w >> (8 * sz)) == 0;
}

static int
_is_word(const slp_runner * R, slp_val v)
{
    return R->p->vals[v].type != SLP_MAIN || R->limb || R->flt;
}

/* Lane l of v is at v + l nr_vals (see LANE). */
static int
_copy(slp_runner * R, slp_val dst, slp_val src)
{
    slong l;
    int status = GR_SUCCESS;

    if (R->lanes == 1)
    {
        if (!_is_word(R, dst))
            return gr_set(M(dst), M(src), R->ctx);
        W(dst) = W(src);
        return GR_SUCCESS;
    }

    if (_is_word(R, dst))
    {
        for (l = 0; l < R->p->vals[dst].lanes; l++)
            W(LANE(dst, l)) = W(LANE(src, l));
        return GR_SUCCESS;
    }

    for (l = 0; l < R->p->vals[dst].lanes; l++)
        status |= gr_set(M(LANE(dst, l)), M(LANE(src, l)), R->ctx);
    return status;
}

static void
_swap(slp_runner * R, slp_val dst, slp_val src)
{
    slong l, lanes = (R->lanes == 1) ? 1 : R->p->vals[dst].lanes;

    for (l = 0; l < lanes; l++)
    {
        if (_is_word(R, dst))
            W(LANE(dst, l)) = W(LANE(src, l));
        else
            gr_swap(M(LANE(dst, l)), M(LANE(src, l)), R->ctx);
    }
}

/* Sets dst + k = src[k] for k < len, where the ranges do not overlap. */
static int
_copy_list(slp_runner * R, slp_val dst, const uint32_t * src, slong len)
{
    slong k;
    int status = GR_SUCCESS;

    for (k = 0; k < len; k++)
        status |= _copy(R, dst + k, src[k]);

    return status;
}

/* Swaps dst + k and src[k] for k < len, where the ranges do not overlap. */
static void
_swap_list(slp_runner * R, slp_val dst, const uint32_t * src, slong len)
{
    slong k;

    for (k = 0; k < len; k++)
        _swap(R, dst + k, src[k]);
}

/* Swaps dst + k and src + k for k < len, where the ranges do not overlap. */
static void
_swap_range(slp_runner * R, slp_val dst, slp_val src, slong len)
{
    slong k;

    for (k = 0; k < len; k++)
        _swap(R, dst + k, src + k);
}

/* Sets dst + k = src[k] for k < len, where dst and src may overlap. */
static int
_parallel_copy(slp_runner * R, slp_val dst, const uint32_t * src, slong len)
{
    slong k, l, t = 0;
    int status = GR_SUCCESS;

    for (k = 0; k < len; k++)
        for (l = 0; l < R->p->vals[dst + k].lanes; l++, t++)
        {
            if (_is_word(R, dst + k))
                R->tw[t] = W(LANE(src[k], l));
            else
                status |= gr_set(TM(t), M(LANE(src[k], l)), R->ctx);
        }

    t = 0;
    for (k = 0; k < len; k++)
        for (l = 0; l < R->p->vals[dst + k].lanes; l++, t++)
        {
            if (_is_word(R, dst + k))
                W(LANE(dst + k, l)) = R->tw[t];
            else
                gr_swap(M(LANE(dst + k, l)), TM(t), R->ctx);
        }

    return status;
}

/* Setup *********************************************************************/

static int
_cls(const slp_runner * R, slp_type_t t)
{
    return (t == SLP_Z64) ? CLS_Z64 : (t == SLP_CARRY) ? CLS_CARRY
         : (R->limb == 64) ? CLS_LIMB : R->limb ? CLS_UINT : R->flt ? CLS_FLOAT : CLS_MAIN;
}

/* The class of a list of values src[k], k < len, copied out of the block
 * strictly between instructions lo and hi (see above). */
static int
_list_cls(const slp_runner * R, const uint32_t * src, slong len, slong lo, slong hi)
{
    slp_srcptr p = R->p;
    slong j, k;
    int cls = CLS_WORD, carried = 0;

    for (k = 0; k < len; k++)
    {
        slp_val_info_srcptr v = p->vals + src[k];

        if (v->lanes > 1)
            return CLS_MAIN;

        /* the copy for CLS_SWAP is not parallel for words */
        if (_is_word(R, src[k]))
        {
            carried |= (v->kind == SLP_VAL_INS && (slong) v->aux == lo);
            continue;
        }

        if (v->kind != SLP_VAL_INS || (slong) v->aux <= lo || (slong) v->aux >= hi)
            return CLS_MAIN;

        for (j = 0; j < k; j++)
            if (src[j] == src[k])
                return CLS_MAIN;

        cls = CLS_SWAP;
    }

    return (cls == CLS_SWAP && carried) ? CLS_MAIN : cls;
}

/* Decodes p.  Besides the class, this sets
 *
 *      LOOP_BEGIN:  jump = its LOOP_END, aux = the first result, or its
 *                   first SEAM if it has SEAMs (its results are then
 *                   those of its LOOP_END)
 *      LOOP_END:    jump = its LOOP_BEGIN, aux = the index
 *      SEAM:        jump = the next SEAM of its loop, or -1, aux = the
 *                   first carried value
 *      DO_END:      jump = its DO_BEGIN, aux = the first carried value
 *      IF:          jump = its ELSE, or its FI if there is none
 *      ELSE:        jump = its FI, aux = the first result
 *      LOAD, STORE, LOAD_IF, STORE_IF: aux = the array
 *      CODE_LANES:  jump = the class the op has on scalars
 *
 * The stack has room for nr_ins entries. */
static void
_decode(slp_runner * R, int64_t * stack)
{
    slp_srcptr p = R->p;
    slong ix, k, depth = 0;

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        slp_dins_struct * d = R->dins + ix;
        slp_op_t op = (slp_op_t) ins->op;
        const uint32_t * s;
        int cls = CLS_NONE;
        slong top;

        s = (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];

        d->op = op;
        d->nr_in = ins->nr_in;
        d->r = ins->out0;
        d->s = s;
        d->aux = 0;
        d->jump = -1;

        switch (op)
        {
            case SLP_OP_RETURN:
            case SLP_OP_CALL:
            case SLP_OP_ASSUME:
                break;
            case SLP_OP_LOOP_BEGIN:
            case SLP_OP_DO_BEGIN:
            case SLP_OP_IF:
                stack[depth++] = ix;
                break;
            case SLP_OP_DO_END:
                top = stack[--depth];
                d->jump = top;
                d->aux = p->ins[top].out0;
                cls = _list_cls(R, s + 1, ins->nr_in - 1, top, ix);
                break;
            case SLP_OP_ELSE:
                top = stack[depth - 1];
                R->dins[top].jump = ix;
                cls = _list_cls(R, s, ins->nr_in, top, ix);
                break;
            case SLP_OP_LOOP_END:
                top = stack[--depth];
                d->jump = top;
                d->aux = p->ins[top].out0;
                R->dins[top].jump = ix;
                if (R->dins[top].code == CODE(CLS_NONE, SLP_OP_LOOP_BEGIN))
                    R->dins[top].aux = ins->out0;
                cls = _list_cls(R, s, ins->nr_in, top, ix);
                break;
            /* (the jump of the LOOP_BEGIN is its last SEAM so far, until
               its LOOP_END) */
            case SLP_OP_SEAM:
                top = stack[depth - 1];
                if (R->dins[top].code == CODE(CLS_NONE, SLP_OP_LOOP_BEGIN))
                {
                    R->dins[top].code = CODE(CLS_WORD, SLP_OP_LOOP_BEGIN);
                    R->dins[top].aux = ix;
                }
                else
                    R->dins[R->dins[top].jump].jump = ix;
                R->dins[top].jump = ix;
                d->aux = p->ins[top].out0 + 1;
                cls = CLS_WORD;
                for (k = 0; k < ins->nr_in; k++)
                    if (!_is_word(R, ins->out0 + k) || p->vals[ins->out0 + k].lanes > 1)
                        cls = CLS_MAIN;
                break;
            case SLP_OP_FI:
                top = stack[--depth];
                if (R->dins[top].jump >= 0)
                {
                    slong e = R->dins[top].jump;

                    R->dins[e].jump = ix;
                    R->dins[e].aux = ins->out0;
                    cls = _list_cls(R, s, ins->nr_in, e, ix);
                }
                else
                {
                    R->dins[top].jump = ix;
                    cls = _list_cls(R, s, ins->nr_in, top, ix);
                }
                break;
            case SLP_OP_LOAD:
            case SLP_OP_STORE:
            case SLP_OP_LOAD_IF:
            case SLP_OP_STORE_IF:
            {
                slp_arr arr = s[ins->nr_in];

                d->aux = arr;
                cls = _cls(R, (slp_type_t) p->arrs[arr].type);
                break;
            }
            case SLP_OP_MOVE:
            case SLP_OP_SEL:
                cls = _is_word(R, ins->out0) ? CLS_WORD : CLS_MAIN;
                break;
            case SLP_OP_SET_Z64:
            case SLP_OP_SET_BITS:
                cls = _cls(R, SLP_MAIN);
                break;
            default:
                cls = _cls(R, (slp_type_t) p->vals[s[0]].type);
        }

        d->code = CODE(cls, op);

        if (op == SLP_OP_LOAD_IF || op == SLP_OP_STORE_IF || op == SLP_OP_BITS
                || (R->lanes > 1 && (op >= SLP_OP_BROADCAST
                || (op >= SLP_OP_MOVE && p->vals[ins->out0].lanes > 1)
                || (op == SLP_OP_LOAD && p->vals[ins->out0].lanes > 1)
                || (op == SLP_OP_STORE && p->vals[s[0]].lanes > 1))))
        {
            d->code = CODE_LANES;
            d->jump = cls;
        }
    }
}

/* Copies the arguments into their slots. */
static int
_load_args(slp_runner * R, void * const * args, int debug)
{
    slp_srcptr p = R->p;
    slong ix;
    int status = GR_SUCCESS;

    for (ix = 0; ix < p->nr_args; ix++)
    {
        slp_arg_srcptr a = p->args + ix;
        slp_val v;

        if (a->is_array)
            continue;

        v = a->idx;
        switch (p->vals[v].type)
        {
            case SLP_Z64:
                W(v) = (uint64_t) *(const int64_t *) args[ix];
                break;
            case SLP_CARRY:
                if (debug && (unsigned int) *(const int *) args[ix] > 1)
                    flint_throw(FLINT_ERROR, "slp_run: carry argument %wd is not 0 or 1\n", ix);
                W(v) = (*(const int *) args[ix] != 0);
                break;
            default:
                if (R->limb || R->flt)
                    W(v) = _slp_word_get(args[ix], _slp_arg_size(p, ix));
                else
                    status |= gr_set(M(v), args[ix], R->ctx);
        }
    }

    return status;
}

/* Copies the constants into their slots, where nothing writes. */
static int
_load_constants(slp_runner * R)
{
    slp_srcptr p = R->p;
    slong ix;
    int status = GR_SUCCESS;

    for (ix = 0; ix < p->nr_vals; ix++)
    {
        slp_val_info_srcptr v = p->vals + ix;

        if (v->kind != SLP_VAL_CONST)
            continue;

        if (v->type != SLP_MAIN)
            W(ix) = p->cst64[v->aux];
        else if (R->limb || R->flt)
            W(ix) = _slp_word_get(GR_ENTRY(p->cst, v->aux, R->sz), R->sz);
        else
            status |= gr_set(M(ix), GR_ENTRY(p->cst, v->aux, R->sz), R->ctx);
    }

    return status;
}

/* Z64 ***********************************************************************/

static int _add_ovf(int64_t a, int64_t b) { return (b > 0) ? (a > INT64_MAX - b) : (a < INT64_MIN - b); }
static int _sub_ovf(int64_t a, int64_t b) { return (b < 0) ? (a > INT64_MAX + b) : (a < INT64_MIN + b); }

static int
_mul_ovf(int64_t a, int64_t b)
{
    int64_t r;

    if (a == 0 || b == 0)
        return 0;
    if (a == -1)
        return b == INT64_MIN;
    if (b == -1)
        return a == INT64_MIN;

    r = (int64_t) ((uint64_t) a * (uint64_t) b);
    return r / b != a;
}

/* floor(a / 2^k) */
static int64_t _sar(int64_t a, int k) { return (a >= 0) ? (a >> k) : ~(~a >> k); }

/* The word ops are inlined with op constant. */

#define Z64_OPS(X) \
    X(ADD) X(SUB) X(NEG) X(MUL) X(SQR) X(MUL_2EXP) X(DIV_2EXP) X(NOT) X(AND) \
    X(OR) X(XOR) X(MIN) X(MAX) X(EQ) X(NE) X(LT) X(LE) X(DIV) X(REM) X(DIVREM)

FLINT_FORCE_INLINE void
_op_z64(slp_runner * R, slong ix, slp_op_t op, const uint32_t * s, slp_val r, int debug)
{
    int64_t a = (int64_t) W(s[0]);
    int64_t b = (slp_op_info[op].nr_in >= 2) ? (int64_t) W(s[1]) : 0;
    uint64_t ua = (uint64_t) a, ub = (uint64_t) b;

    switch (op)
    {
        case SLP_OP_ADD: CHECK(!_add_ovf(a, b), "z64 overflow"); W(r) = ua + ub; break;
        case SLP_OP_SUB: CHECK(!_sub_ovf(a, b), "z64 overflow"); W(r) = ua - ub; break;
        case SLP_OP_NEG: CHECK(a != INT64_MIN, "z64 overflow"); W(r) = -ua; break;
        case SLP_OP_MUL: CHECK(!_mul_ovf(a, b), "z64 overflow"); W(r) = ua * ub; break;
        case SLP_OP_SQR: CHECK(!_mul_ovf(a, a), "z64 overflow"); W(r) = ua * ua; break;
        case SLP_OP_MUL_2EXP:
            CHECK(b >= 0 && b < 64, "shift count out of range");
            W(r) = ua << (b & 63);
            CHECK(_sar((int64_t) W(r), (int) b) == a, "z64 overflow");
            break;
        case SLP_OP_DIV_2EXP:
            CHECK(b >= 0 && b < 64, "shift count out of range");
            W(r) = (uint64_t) _sar(a, (int) (b & 63));
            break;
        case SLP_OP_NOT: W(r) = ~ua; break;
        case SLP_OP_AND: W(r) = ua & ub; break;
        case SLP_OP_OR:  W(r) = ua | ub; break;
        case SLP_OP_XOR: W(r) = ua ^ ub; break;
        case SLP_OP_MIN: W(r) = (uint64_t) FLINT_MIN(a, b); break;
        case SLP_OP_MAX: W(r) = (uint64_t) FLINT_MAX(a, b); break;
        case SLP_OP_EQ:  W(r) = (a == b); break;
        case SLP_OP_NE:  W(r) = (a != b); break;
        case SLP_OP_LT:  W(r) = (a < b); break;
        case SLP_OP_LE:  W(r) = (a <= b); break;
        case SLP_OP_DIV:
        case SLP_OP_REM:
        case SLP_OP_DIVREM:
            CHECK(b != 0, "division by zero");
            CHECK(a != INT64_MIN || b != -1, "z64 overflow");
            if (op != SLP_OP_REM) W(r) = (uint64_t) (a / b);
            if (op == SLP_OP_REM) W(r) = (uint64_t) (a % b);
            if (op == SLP_OP_DIVREM) W(r + 1) = (uint64_t) (a % b);
            break;
        default:
            flint_throw(FLINT_ERROR, "slp_run: bad z64 op %d\n", (int) op);
    }
}

/* CARRY *********************************************************************/

#define CARRY_OPS(X) X(NOT) X(AND) X(OR) X(XOR) X(EQ) X(NE)

FLINT_FORCE_INLINE void
_op_carry(slp_runner * R, slp_op_t op, const uint32_t * s, slp_val r)
{
    uint64_t a = W(s[0]);
    uint64_t b = (slp_op_info[op].nr_in >= 2) ? W(s[1]) : 0;

    switch (op)
    {
        case SLP_OP_NOT: W(r) = a ^ 1; break;
        case SLP_OP_AND: W(r) = a & b; break;
        case SLP_OP_OR:  W(r) = a | b; break;
        case SLP_OP_XOR: W(r) = a ^ b; break;
        case SLP_OP_EQ:  W(r) = (a == b); break;
        case SLP_OP_NE:  W(r) = (a != b); break;
        default:
            flint_throw(FLINT_ERROR, "slp_run: bad carry op %d\n", (int) op);
    }
}

/* Limbs *********************************************************************/

#define UINT_OPS(X) \
    X(ADD) X(SUB) X(NEG) X(MUL) X(MULLO) X(SQR) X(FMA) X(MULHI) X(MULFULL) \
    X(MUL_2EXP) X(DIV_2EXP) X(NOT) X(AND) X(OR) X(XOR) X(MIN) X(MAX) X(CLZ) \
    X(EQ) X(NE) X(LT) X(LE) X(ADC) X(SBB) X(DIV) X(REM) X(DIVREM) X(INV) \
    X(ROTL) X(ROTR) X(SET_Z64) X(GET_Z64) X(CTZ) X(POPCNT)

#define LIMB_OPS(X) UINT_OPS(X) X(DIVREM_PREINV) X(UDIVREM_2BY1) X(MADD52LO) X(MADD52HI)

/* a rotated left by k mod w, for a below 2^w */
static ulong
_rotate(ulong a, int64_t k, int w, ulong mask)
{
    int j = (int) ((uint64_t) k % (uint64_t) w);

    return (j == 0) ? a : ((a << j) | (a >> (w - j))) & mask;
}

/* the number of ones of a, by sums of 2, 4, 8 and then all bits */
static ulong
_popcnt(ulong a)
{
    a = a - ((a >> 1) & UWORD_MAX / 3);
    a = (a & UWORD_MAX / 5) + ((a >> 2) & UWORD_MAX / 5);
    a = (a + (a >> 4)) & UWORD_MAX / 17;
    return (a * (UWORD_MAX / 255)) >> (FLINT_BITS - 8);
}

/* As _op_limb, over the limb ring of width w = R->limb < 64: values below
 * 2^w kept so, products (below 2^(2w)) split at bit w. */
static int
_op_uint(slp_runner * R, slong ix, slp_op_t op, const uint32_t * s, slp_val r, int debug)
{
    slong nr_in = slp_op_info[op].nr_in;
    int w = R->limb;
    ulong m = R->mask;
    ulong a = W(s[0]);
    ulong b = (nr_in >= 2) ? W(s[1]) : 0;
    ulong c = (nr_in >= 3) ? W(s[2]) : 0;
    ulong t;

    switch (op)
    {
        case SLP_OP_ADD:   W(r) = (a + b) & m; break;
        case SLP_OP_SUB:   W(r) = (a - b) & m; break;
        case SLP_OP_NEG:   W(r) = (-a) & m; break;
        case SLP_OP_MUL:
        case SLP_OP_MULLO: W(r) = (a * b) & m; break;
        case SLP_OP_SQR:   W(r) = (a * a) & m; break;
        case SLP_OP_FMA:   W(r) = (a * b + c) & m; break;
        case SLP_OP_MULHI: W(r) = (a * b) >> w; break;
        case SLP_OP_MULFULL:
            t = a * b;
            W(r) = t & m;
            W(r + 1) = t >> w;
            break;
        case SLP_OP_MUL_2EXP:
            CHECK((int64_t) b >= 0, "negative shift count");
            W(r) = (b < (ulong) w) ? (a << b) & m : 0;
            break;
        case SLP_OP_DIV_2EXP:
            CHECK((int64_t) b >= 0, "negative shift count");
            W(r) = (b < (ulong) w) ? a >> b : 0;
            break;
        case SLP_OP_ROTL: W(r) = _rotate(a, (int64_t) b, w, m); break;
        case SLP_OP_ROTR: W(r) = _rotate(a, -(int64_t) ((uint64_t) b % (uint64_t) w), w, m); break;
        /* (a Z64, and a limb below 2^w) */
        case SLP_OP_SET_Z64: W(r) = a & m; break;
        case SLP_OP_GET_Z64: W(r) = a; break;
        case SLP_OP_NOT: W(r) = ~a & m; break;
        case SLP_OP_AND: W(r) = a & b; break;
        case SLP_OP_OR:  W(r) = a | b; break;
        case SLP_OP_XOR: W(r) = a ^ b; break;
        case SLP_OP_MIN: W(r) = FLINT_MIN(a, b); break;
        case SLP_OP_MAX: W(r) = FLINT_MAX(a, b); break;
        case SLP_OP_CLZ: W(r) = (a == 0) ? (ulong) w : (ulong) (flint_clz(a) - (FLINT_BITS - w)); break;
        case SLP_OP_CTZ: W(r) = (a == 0) ? (ulong) w : (ulong) flint_ctz(a); break;
        case SLP_OP_POPCNT: W(r) = _popcnt(a); break;
        case SLP_OP_EQ:  W(r) = (a == b); break;
        case SLP_OP_NE:  W(r) = (a != b); break;
        case SLP_OP_LT:  W(r) = (a < b); break;
        case SLP_OP_LE:  W(r) = (a <= b); break;
        case SLP_OP_ADC:
            /* c is a carry */
            t = a + b + c;
            W(r) = t & m;
            W(r + 1) = t >> w;
            break;
        case SLP_OP_SBB:
            t = a - b - c;
            W(r) = t & m;
            W(r + 1) = (t >> w) != 0;
            break;
        case SLP_OP_DIV:
        case SLP_OP_REM:
        case SLP_OP_DIVREM:
            CHECK(b != 0, "division by zero");
            if (op != SLP_OP_REM) W(r) = a / b;
            if (op == SLP_OP_REM) W(r) = a % b;
            if (op == SLP_OP_DIVREM) W(r + 1) = a % b;
            break;
        case SLP_OP_INV:
            if (!(a & 1))
                return GR_DOMAIN;
            W(r) = n_binvert(a) & m;
            break;
        default:
            flint_throw(FLINT_ERROR, "slp_run: bad narrow limb op %d\n", (int) op);
    }

    return GR_SUCCESS;
}

FLINT_FORCE_INLINE int
_op_limb(slp_runner * R, slong ix, slp_op_t op, const uint32_t * s, slp_val r, int debug)
{
    slong nr_in = slp_op_info[op].nr_in;
    ulong a = W(s[0]);
    ulong b = (nr_in >= 2) ? W(s[1]) : 0;
    ulong c = (nr_in >= 3) ? W(s[2]) : 0;
    ulong hi, lo;

    switch (op)
    {
        case SLP_OP_ADD:   W(r) = a + b; break;
        case SLP_OP_SUB:   W(r) = a - b; break;
        case SLP_OP_NEG:   W(r) = -a; break;
        case SLP_OP_MUL:
        case SLP_OP_MULLO: W(r) = a * b; break;
        case SLP_OP_SQR:   W(r) = a * a; break;
        case SLP_OP_FMA:   W(r) = a * b + c; break;
        case SLP_OP_MULHI: umul_ppmm(hi, lo, a, b); W(r) = hi; break;
        /* (a' b' 2^12, or with 2^24 its high limb, a' b' / 2^40) */
        case SLP_OP_MADD52LO: W(r) = c + ((a * b) << 12 >> 12); break;
        case SLP_OP_MADD52HI: umul_ppmm(hi, lo, a << 12, b << 12); W(r) = c + (hi >> 12); break;
        case SLP_OP_MULFULL:
            umul_ppmm(hi, lo, a, b);
            W(r) = lo;
            W(r + 1) = hi;
            break;
        case SLP_OP_MUL_2EXP:
            CHECK((int64_t) W(s[1]) >= 0, "negative shift count");
            W(r) = (W(s[1]) < FLINT_BITS) ? a << W(s[1]) : 0;
            break;
        case SLP_OP_DIV_2EXP:
            CHECK((int64_t) W(s[1]) >= 0, "negative shift count");
            W(r) = (W(s[1]) < FLINT_BITS) ? a >> W(s[1]) : 0;
            break;
        case SLP_OP_ROTL: W(r) = _rotate(a, (int64_t) b, FLINT_BITS, UWORD_MAX); break;
        case SLP_OP_ROTR: W(r) = _rotate(a, -(int64_t) (b % FLINT_BITS), FLINT_BITS, UWORD_MAX); break;
        case SLP_OP_SET_Z64:
        case SLP_OP_GET_Z64: W(r) = a; break;
        case SLP_OP_NOT: W(r) = ~a; break;
        case SLP_OP_AND: W(r) = a & b; break;
        case SLP_OP_OR:  W(r) = a | b; break;
        case SLP_OP_XOR: W(r) = a ^ b; break;
        case SLP_OP_MIN: W(r) = FLINT_MIN(a, b); break;
        case SLP_OP_MAX: W(r) = FLINT_MAX(a, b); break;
        case SLP_OP_CLZ: W(r) = (a == 0) ? FLINT_BITS : flint_clz(a); break;
        case SLP_OP_CTZ: W(r) = (a == 0) ? FLINT_BITS : flint_ctz(a); break;
        case SLP_OP_POPCNT: W(r) = _popcnt(a); break;
        case SLP_OP_EQ:  W(r) = (a == b); break;
        case SLP_OP_NE:  W(r) = (a != b); break;
        case SLP_OP_LT:  W(r) = (a < b); break;
        case SLP_OP_LE:  W(r) = (a <= b); break;
        case SLP_OP_ADC:
            /* c is a carry */
            hi = 0;
            add_ssaaaa(hi, lo, 0, a, 0, b);
            add_ssaaaa(hi, lo, hi, lo, 0, c);
            W(r) = lo;
            W(r + 1) = hi;
            break;
        case SLP_OP_SBB:
            hi = 0;
            sub_ddmmss(hi, lo, 0, a, 0, b);
            sub_ddmmss(hi, lo, hi, lo, 0, c);
            W(r) = lo;
            W(r + 1) = (hi != 0);
            break;
        case SLP_OP_DIV:
        case SLP_OP_REM:
        case SLP_OP_DIVREM:
            CHECK(b != 0, "division by zero");
            if (op != SLP_OP_REM) W(r) = a / b;
            if (op == SLP_OP_REM) W(r) = a % b;
            if (op == SLP_OP_DIVREM) W(r + 1) = a % b;
            break;
        case SLP_OP_DIVREM_PREINV:
            CHECK(b != 0, "division by zero");
            CHECK(c == n_preinvert_limb(b), "binv is not n_preinvert_limb(b)");
            W(r + 1) = n_divrem2_preinv(&lo, a, b, c);
            W(r) = lo;
            break;
        case SLP_OP_UDIVREM_2BY1:
        {
            ulong d = W(s[2]), dinv = W(s[3]), q, rem;

            CHECK((d >> (FLINT_BITS - 1)) != 0, "divisor not normalised");
            CHECK(a < d, "high limb not below the divisor");
            CHECK(dinv == n_preinvert_limb(d), "dinv is not n_preinvert_limb(d)");
            udiv_qrnnd_preinv(q, rem, a, b, d, dinv);
            W(r) = q;
            W(r + 1) = rem;
            break;
        }
        case SLP_OP_INV:
            if (!(a & 1))
                return GR_DOMAIN;
            W(r) = n_binvert(a);
            break;
        default:
            flint_throw(FLINT_ERROR, "slp_run: bad limb op %d\n", (int) op);
    }

    return GR_SUCCESS;
}

/* Floats ********************************************************************/

/* Each op computes one rounded result from doubles held in memory, so no
 * multiply and add can be contracted into an fma. */

static double _dbl(uint64_t w) { double x; memcpy(&x, &w, sizeof(x)); return x; }
static uint64_t _bits(double x) { uint64_t w; memcpy(&w, &x, sizeof(w)); return w; }

/* the same for floats, in the low half of a word */
static float _flt(uint64_t w) { float x; uint32_t u = (uint32_t) w; memcpy(&x, &u, sizeof(x)); return x; }
static uint64_t _bits32(float x) { uint32_t u; memcpy(&u, &x, sizeof(u)); return u; }

/* IEEE 754-2019 minimum and maximum */
static double
_fmin(double a, double b)
{
    if (a != a || b != b) return a + b;
    if (a != b) return (a < b) ? a : b;
    return signbit(a) ? a : b;
}

static double
_fmax(double a, double b)
{
    if (a != a || b != b) return a + b;
    if (a != b) return (a > b) ? a : b;
    return signbit(a) ? b : a;
}

/* 2^k for k >= 2200 overflows (or underflows, for 2^-k) every nonzero
 * double, so larger counts are clamped there. */
#define FLOAT_MAX_2EXP 2200

#define FLOAT_OPS(X) \
    X(ADD) X(SUB) X(NEG) X(MUL) X(SQR) X(FMA) X(MUL_2EXP) X(DIV_2EXP) X(MIN) \
    X(MAX) X(EQ) X(NE) X(LT) X(LE) X(DIV) X(INV) X(ABS) X(SQRT) X(SET_Z64) \
    X(GET_Z64) X(ROUND) X(FLOOR) X(CEIL) X(GET_BITS) X(SET_BITS) \
    X(FROM_WORD) X(TO_WORD)

/* Whether GET_Z64 is defined on a: it rounds toward zero into
 * [-2^63, 2^63), with no NaN.  (-2^63 - 1 is no double.) */
static int _float_z64_ok(double a) { return a >= -0x1p63 && a < 0x1p63; }

/* Whether a is an integer in [0, 2^52), as TO_WORD takes it. */
static int _float_word_ok(double a) { return a >= 0 && a < 0x1p52 && a == floor(a); }

/* a b + c rounded once to a float.  The product is exact in a double; the
 * sum, rounded to odd in a double (by its error, from TwoSum), rounds to
 * the float that the exact sum does, as a double has more than 24 + 2
 * bits.  (A double holds the products and sums of floats without overflow
 * or underflow, but for inf and NaN, which the sum gets as fma does.) */
static float
_fmaf(float a, float b, float c)
{
    double p = (double) a * (double) b, s = p + (double) c, t, e;
    uint64_t w;

    if (!isfinite(s))
        return (float) s;

    t = s - p;
    e = (p - (s - t)) + ((double) c - t);
    w = _bits(s);
    if (e != 0 && (w & 1) == 0)
        w += ((e > 0) == (s > 0)) ? 1 : -1;

    return (float) _dbl(w);
}

/* As _op_double, for floats.  Each op on doubles of floats rounds as one on
 * floats would, rounded to float after (as a double has 2 * 24 + 2 bits
 * or more, for add, sub, mul, div and sqrt; the others are exact in a
 * double), but for FMA and SET_Z64. */
static void
_op_float32(slp_runner * R, slong ix, slp_op_t op, const uint32_t * s, slp_val r, int debug)
{
    slong nr_in = slp_op_info[op].nr_in;
    float fa = _flt(W(s[0]));
    double a = fa;
    double b = (nr_in >= 2 && op != SLP_OP_MUL_2EXP && op != SLP_OP_DIV_2EXP) ? (double) _flt(W(s[1])) : 0;
    int64_t k;

    switch (op)
    {
        case SLP_OP_ADD: W(r) = _bits32((float) (a + b)); break;
        case SLP_OP_SUB: W(r) = _bits32((float) (a - b)); break;
        case SLP_OP_NEG: W(r) = W(s[0]) ^ UINT32_C(0x80000000); break;
        case SLP_OP_MUL: W(r) = _bits32((float) (a * b)); break;
        case SLP_OP_SQR: W(r) = _bits32((float) (a * a)); break;
        case SLP_OP_FMA: W(r) = _bits32(_fmaf(fa, _flt(W(s[1])), _flt(W(s[2])))); break;
        case SLP_OP_MUL_2EXP:
        case SLP_OP_DIV_2EXP:
            k = (int64_t) W(s[1]);
            CHECK(k >= 0, "negative shift count");
            k = FLINT_MIN(k, FLOAT_MAX_2EXP);
            W(r) = _bits32((float) ldexp(a, (op == SLP_OP_MUL_2EXP) ? (int) k : -(int) k));
            break;
        case SLP_OP_MIN: W(r) = _bits32((float) _fmin(a, b)); break;
        case SLP_OP_MAX: W(r) = _bits32((float) _fmax(a, b)); break;
        case SLP_OP_EQ:  W(r) = (a == b); break;
        case SLP_OP_NE:  W(r) = (a != b); break;
        case SLP_OP_LT:  W(r) = (a < b); break;
        case SLP_OP_LE:  W(r) = (a <= b); break;
        case SLP_OP_DIV: W(r) = _bits32((float) (a / b)); break;
        case SLP_OP_INV: W(r) = _bits32((float) (1.0 / a)); break;
        case SLP_OP_ABS: W(r) = W(s[0]) & UINT32_C(0x7fffffff); break;
        case SLP_OP_SQRT: W(r) = _bits32((float) sqrt(a)); break;
        case SLP_OP_ROUND: W(r) = _bits32((float) rint(a)); break;
        case SLP_OP_FLOOR: W(r) = _bits32((float) floor(a)); break;
        case SLP_OP_CEIL: W(r) = _bits32((float) ceil(a)); break;
        case SLP_OP_GET_BITS:
        case SLP_OP_SET_BITS: W(r) = (uint32_t) W(s[0]); break;
        case SLP_OP_SET_Z64: W(r) = _bits32((float) (int64_t) W(s[0])); break;
        case SLP_OP_GET_Z64:
            CHECK(_float_z64_ok(a), "float not in the range of Z64");
            W(r) = _float_z64_ok(a) ? (uint64_t) (int64_t) a : UINT64_C(1) << 63;
            break;
        default:
            flint_throw(FLINT_ERROR, "slp_run: bad float op %d\n", (int) op);
    }
}

FLINT_FORCE_INLINE void
_op_double(slp_runner * R, slong ix, slp_op_t op, const uint32_t * s, slp_val r, int debug)
{
    slong nr_in = slp_op_info[op].nr_in;
    double a = _dbl(W(s[0]));
    double b = (nr_in >= 2) ? _dbl(W(s[1])) : 0;
    double c = (nr_in >= 3) ? _dbl(W(s[2])) : 0;
    int64_t k;

    switch (op)
    {
        case SLP_OP_ADD: W(r) = _bits(a + b); break;
        case SLP_OP_SUB: W(r) = _bits(a - b); break;
        case SLP_OP_NEG: W(r) = _bits(-a); break;
        case SLP_OP_MUL: W(r) = _bits(a * b); break;
        case SLP_OP_SQR: W(r) = _bits(a * a); break;
        case SLP_OP_FMA: W(r) = _bits(fma(a, b, c)); break;
        case SLP_OP_MUL_2EXP:
        case SLP_OP_DIV_2EXP:
            k = (int64_t) W(s[1]);
            CHECK(k >= 0, "negative shift count");
            k = FLINT_MIN(k, FLOAT_MAX_2EXP);
            W(r) = _bits(ldexp(a, (op == SLP_OP_MUL_2EXP) ? (int) k : -(int) k));
            break;
        case SLP_OP_MIN: W(r) = _bits(_fmin(a, b)); break;
        case SLP_OP_MAX: W(r) = _bits(_fmax(a, b)); break;
        case SLP_OP_EQ:  W(r) = (a == b); break;
        case SLP_OP_NE:  W(r) = (a != b); break;
        case SLP_OP_LT:  W(r) = (a < b); break;
        case SLP_OP_LE:  W(r) = (a <= b); break;
        case SLP_OP_DIV: W(r) = _bits(a / b); break;
        case SLP_OP_INV: W(r) = _bits(1.0 / a); break;
        case SLP_OP_ABS: W(r) = W(s[0]) & ~(UINT64_C(1) << 63); break;
        case SLP_OP_SQRT: W(r) = _bits(sqrt(a)); break;
        /* (rint rounds as the mode is, to nearest) */
        case SLP_OP_ROUND: W(r) = _bits(rint(a)); break;
        case SLP_OP_FLOOR: W(r) = _bits(floor(a)); break;
        case SLP_OP_CEIL: W(r) = _bits(ceil(a)); break;
        case SLP_OP_GET_BITS:
        case SLP_OP_SET_BITS: W(r) = W(s[0]); break;
        case SLP_OP_SET_Z64: W(r) = _bits((double) (int64_t) W(s[0])); break;
        case SLP_OP_GET_Z64:
            CHECK(_float_z64_ok(a), "double not in the range of Z64");
            /* (a C conversion out of range is undefined) */
            W(r) = _float_z64_ok(a) ? (uint64_t) (int64_t) a : UINT64_C(1) << 63;
            break;
        case SLP_OP_FROM_WORD:
            CHECK(W(s[0]) >> 52 == 0, "bits of a double not an integer below 2^52");
            W(r) = _bits((double) W(s[0]));
            break;
        case SLP_OP_TO_WORD:
            CHECK(_float_word_ok(a), "double not an integer in [0, 2^52)");
            W(r) = _float_word_ok(a) ? (uint64_t) a : 0;
            break;
        default:
            flint_throw(FLINT_ERROR, "slp_run: bad float op %d\n", (int) op);
    }
}

FLINT_FORCE_INLINE void
_op_float(slp_runner * R, slong ix, slp_op_t op, const uint32_t * s, slp_val r, int debug)
{
    if (R->flt == 32)
        _op_float32(R, ix, op, s, r, debug);
    else
        _op_double(R, ix, op, s, r, debug);
}

/* Other MAIN values *********************************************************/

/* A returned value as a word: they are words but over Z/nZ, whose elements
 * are of one limb */
FLINT_FORCE_INLINE uint64_t
_ret_word(const slp_runner * R, slp_val v)
{
    if (R->m != NULL && R->p->vals[v].type == SLP_MAIN)
        return _slp_word_get(M(v), R->sz);
    return W(v);
}

static int
_op_main(slp_runner * R, slong ix, slp_op_t op, const uint32_t * s, slp_val r, int debug)
{
    gr_ctx_struct * ctx = R->ctx;
    slong nr_in = slp_op_info[op].nr_in;
    gr_srcptr a = M(s[0]);
    gr_srcptr b = (nr_in >= 2) ? M(s[1]) : NULL;
    int status = GR_SUCCESS, cmp;
    truth_t t;

    switch (op)
    {
        case SLP_OP_ADD: return gr_add(M(r), a, b, ctx);
        case SLP_OP_SUB: return gr_sub(M(r), a, b, ctx);
        case SLP_OP_NEG: return gr_neg(M(r), a, ctx);
        case SLP_OP_MUL: return gr_mul(M(r), a, b, ctx);
        case SLP_OP_SQR: return gr_sqr(M(r), a, ctx);
        case SLP_OP_FMA:
            status |= gr_set(M(r), M(s[2]), ctx);
            return status | gr_addmul(M(r), a, b, ctx);
        case SLP_OP_MUL_2EXP:
        case SLP_OP_DIV_2EXP:
        {
            int64_t k = (int64_t) W(s[1]);

            CHECK(k >= 0, "negative shift count");
            if (k > WORD_MAX)
                return GR_UNABLE;
            return gr_mul_2exp_si(M(r), a, (op == SLP_OP_MUL_2EXP) ? (slong) k : -(slong) k, ctx);
        }
        case SLP_OP_EQ:
        case SLP_OP_NE:
            t = gr_equal(a, b, ctx);
            if (t == T_UNKNOWN)
                return GR_UNABLE;
            W(r) = ((t == T_TRUE) == (op == SLP_OP_EQ));
            return GR_SUCCESS;
        case SLP_OP_LT:
        case SLP_OP_LE:
        case SLP_OP_MIN:
        case SLP_OP_MAX:
            status = gr_cmp(&cmp, a, b, ctx);
            if (status != GR_SUCCESS)
                return status;
            if (op == SLP_OP_LT) W(r) = (cmp < 0);
            else if (op == SLP_OP_LE) W(r) = (cmp <= 0);
            else if (op == SLP_OP_MIN) return gr_set(M(r), (cmp <= 0) ? a : b, ctx);
            else return gr_set(M(r), (cmp >= 0) ? a : b, ctx);
            return GR_SUCCESS;
        case SLP_OP_DIV: return gr_euclidean_div(M(r), a, b, ctx);
        case SLP_OP_REM: return gr_euclidean_rem(M(r), a, b, ctx);
        case SLP_OP_DIVREM: return gr_euclidean_divrem(M(r), M(r + 1), a, b, ctx);
        case SLP_OP_INV: return gr_inv(M(r), a, ctx);
        default:
            flint_throw(FLINT_ERROR, "slp_run: bad main op %d\n", (int) op);
    }
}

/* Running *******************************************************************/

/* The number of elements of arr. */
static int64_t
_arr_len(const slp_runner * R, slp_arr arr)
{
    slp_arr_info_srcptr a = R->p->arrs + arr;

    return (int64_t) W(a->len) * ((a->times != SLP_NONE) ? (int64_t) W(a->times) : 1);
}

static _indep_struct *
_indep_new(slp_srcptr p)
{
    _indep_struct * d;
    slong ix, nr = 0;

    for (ix = 0; ix < p->nr_ins; ix++)
        nr += (p->ins[ix].op == SLP_OP_LOOP_BEGIN && (p->ins[ix].flags & SLP_INS_INDEPENDENT));
    if (nr == 0)
        return NULL;

    d = flint_malloc(sizeof(_indep_struct));
    d->depth = 0;
    d->nr_run = 0;
    d->index = flint_malloc(nr * sizeof(slp_val));
    d->run = flint_malloc(nr * sizeof(uint64_t));
    d->nr_touch = nr * p->nr_arrs;
    d->touch = flint_calloc(FLINT_MAX(d->nr_touch, 1), sizeof(_touch_struct *));
    return d;
}

/* Instruction ix accesses entry k of arr: checks that no other iteration of
 * the loops open wrote it, and if it is written, that none accessed it. */
static void
_touch(slp_runner * R, slong ix, slp_arr arr, slong k, int write)
{
    _indep_struct * d = R->ind;
    slong j;

    if (R->p->arrs[arr].kind == SLP_ARR_INPUT)
        return;

    for (j = 0; j < d->depth; j++)
    {
        _touch_struct ** v = d->touch + j * R->p->nr_arrs + arr, * t;
        int64_t iter = (int64_t) W(d->index[j]);

        if (*v == NULL)
            *v = flint_calloc(_arr_len(R, arr), sizeof(_touch_struct));
        t = *v + k;

        if (t->run != d->run[j])
        {
            t->run = d->run[j];
            t->iter = iter;
            t->written = write;
        }
        else if (t->iter == iter)
            t->written |= write;
        else if (write || t->written)
            _fail(R, ix, "loop iterations not independent");
        else
            t->iter = -1;
    }
}

/* The index of the entry of arr at position W(i) + off, to be read or
 * written. */
FLINT_FORCE_INLINE slong
_entry(slp_runner * R, slong ix, slp_arr arr, slp_val i, int64_t off, int write, int debug)
{
    int64_t k = (int64_t) W(i) + off;

    CHECK(k >= 0 && k < _arr_len(R, arr), "array index out of range");
    if (debug && R->ind != NULL)
        _touch(R, ix, arr, (slong) k, write);
    return (slong) k;
}

/* The MAIN element at x, of sz bytes, to and from the value v: elements of Z/nZ may
 * be of fewer bytes than the ring has. */
static int
_load_main(const slp_runner * R, gr_ptr v, gr_srcptr x, slong sz, slp_arr arr)
{
    if (R->p->args[R->p->arrs[arr].arg].form != SLP_FORM_PLAIN)
        return gr_mul(v, x, R->form[1], R->ctx);
    if (sz == R->sz)
        return gr_set(v, x, R->ctx);
    _slp_word_set(v, _slp_word_get(x, sz), R->sz);
    return GR_SUCCESS;
}

static int
_store_main(const slp_runner * R, gr_ptr x, gr_srcptr v, slong sz, slp_arr arr)
{
    if (R->p->args[R->p->arrs[arr].arg].form != SLP_FORM_PLAIN)
        return gr_mul(x, v, R->form[0], R->ctx);
    if (sz == R->sz)
        return gr_set(x, v, R->ctx);
    _slp_word_set(x, _slp_word_get(v, R->sz), sz);
    return GR_SUCCESS;
}

/* op, from MOVE to SET_BITS, of class cls, on scalars.  R need not be of a
 * program. */
static int
_op(slp_runner * R, slong ix, slp_op_t op, int cls, const uint32_t * s, slp_val r, int debug)
{
    slong k;

    if (op == SLP_OP_MOVE || op == SLP_OP_SEL)
    {
        k = (op == SLP_OP_MOVE) ? s[0] : (W(s[0]) ? s[1] : s[2]);
        if (cls == CLS_MAIN)
            return gr_set(M(r), M(k), R->ctx);
        W(r) = W(k);
        return GR_SUCCESS;
    }

    switch (cls)
    {
        case CLS_Z64: _op_z64(R, ix, op, s, r, debug); return GR_SUCCESS;
        case CLS_CARRY: _op_carry(R, op, s, r); return GR_SUCCESS;
        case CLS_LIMB: return _op_limb(R, ix, op, s, r, debug);
        case CLS_UINT: return _op_uint(R, ix, op, s, r, debug);
        case CLS_FLOAT: _op_float(R, ix, op, s, r, debug); return GR_SUCCESS;
        default: return _op_main(R, ix, op, s, r, debug);
    }
}

/* Instruction ix, of CODE_LANES. */
FLINT_STATIC_NOINLINE int
_run_lanes(slp_runner * R, slong ix, int debug)
{
    slp_srcptr p = R->p;
    const slp_dins_struct * d = R->dins + ix;
    const uint32_t * s = d->s;
    slp_op_t op = (slp_op_t) d->op;
    int at = _slp_op_index(op);
    slp_val r = d->r, v = (at == 1) ? s[0] : r;
    slong lanes = p->vals[v].lanes, l, k;
    int word = _is_word(R, v), status = GR_SUCCESS;

#define SET(dst, src) \
    do { \
        if (word) W(dst) = W(src); \
        else status |= gr_set(M(dst), M(src), R->ctx); \
    } while (0)

    switch (op)
    {
        case SLP_OP_LOAD:
        case SLP_OP_STORE:
        case SLP_OP_LOAD_IF:
        case SLP_OP_STORE_IF:
        {
            int store = at, cond = (op == SLP_OP_LOAD_IF || op == SLP_OP_STORE_IF);
            slp_val c = cond ? s[at + 1] : SLP_NONE;
            int32_t off = (int32_t) s[d->nr_in + 1];
            slong sz = (p->vals[v].type == SLP_Z64) ? 8 : _slp_arg_size(R->p, R->p->arrs[d->aux].arg);

            for (l = 0; l < lanes; l++)
            {
                gr_ptr x;

                if (cond && !W((p->vals[c].lanes == 1) ? c : LANE(c, l)))
                {
                    if (!store && word) W(LANE(v, l)) = 0;
                    else if (!store) status |= gr_zero(M(LANE(v, l)), R->ctx);
                    continue;
                }

                k = _entry(R, ix, d->aux, s[at], (int64_t) off + l, store, debug);
                x = GR_ENTRY(R->base[d->aux], k, sz);

                CHECK(!word || !store || _fits(W(LANE(v, l)), sz), "stored value too wide");
                if (word && store) _slp_word_set(x, W(LANE(v, l)), sz);
                else if (word) W(LANE(v, l)) = _slp_word_get(x, sz);
                else if (store) status |= _store_main(R, x, M(LANE(v, l)), sz, d->aux);
                else status |= _load_main(R, M(LANE(v, l)), x, sz, d->aux);
            }
            break;
        }

        case SLP_OP_BROADCAST:
            for (l = 0; l < lanes; l++)
                SET(LANE(r, l), s[0]);
            break;

        case SLP_OP_INSERT:
            for (l = 0; l < lanes; l++)
                SET(LANE(r, l), (l == (slong) s[2]) ? (slong) s[1] : LANE(s[0], l));
            break;

        case SLP_OP_EXTRACT:
            SET(r, LANE(s[0], (slong) s[1]));
            break;

        case SLP_OP_PERM:
            for (l = 0; l < lanes; l++)
                SET(LANE(r, l), LANE(s[0], (slong) p->perm[s[1] + l]));
            break;

        case SLP_OP_BITS:
        {
            uint64_t n = W(s[0]);

            for (l = 0; l < lanes; l++)
                W(LANE(r, l)) = (n >> l) & 1;
            break;
        }

        case SLP_OP_ANY:
        {
            ulong any = 0;

            for (l = 0; l < p->vals[s[0]].lanes; l++)
                any |= W(LANE(s[0], l));
            W(r) = any;
            break;
        }

        /* with lane l in the place of lane 0 */
        default:
        {
            uint64_t * w = R->w;
            gr_ptr m = R->m;

            /* (a count for all lanes, which is a word) */
            if ((slp_op_info[op].flags & SLP_OP_SHIFT) && p->vals[s[1]].lanes == 1)
                for (l = 1; l < lanes; l++)
                    W(LANE(s[1], l)) = W(s[1]);

            for (l = 0; l < lanes && status == GR_SUCCESS; l++)
            {
                R->w = w + l * p->nr_vals;
                if (m != NULL)
                    R->m = GR_ENTRY(m, l * p->nr_vals, R->sz);
                status = _op(R, ix, op, d->jump, s, r, debug);
            }
            R->w = w;
            R->m = m;
        }
    }

#undef SET

    return status;
}

FLINT_STATIC_NOINLINE int _call(slp_runner * R, slong ix, const uint32_t * s, slp_val r, int debug);

/* Runs the decoded program from instruction 0.  Only the cases that may
 * fail check the status, through TRY. */
#define TRY(expr) do { int _st = (expr); if (_st != GR_SUCCESS) return _st; } while (0)

FLINT_FORCE_INLINE int
_run(uint64_t * ret, slp_runner * R, int debug)
{
    const slp_dins_struct * dins = R->dins;
    const slong nr_ins = R->p->nr_ins;
    slong ix = 0, k, sz;

    while (ix < nr_ins)
    {
        const slp_dins_struct * d = dins + ix;
        const uint32_t * s = d->s;
        slp_val r = d->r;
        slong nr_in = d->nr_in;

        switch (d->code)
        {
            /* control */

            case CODE(CLS_NONE, SLP_OP_RETURN):
                if (ret != NULL && s[0] != SLP_NONE) ret[0] = _ret_word(R, s[0]);
                if (ret != NULL && s[1] != SLP_NONE) ret[1] = _ret_word(R, s[1]);
                R->ret = s;
                return GR_SUCCESS;

            case CODE(CLS_NONE, SLP_OP_CALL):
                TRY(_call(R, ix, s, r, debug));
                ix++;
                break;

            case CODE(CLS_NONE, SLP_OP_LOOP_BEGIN):
            {
                int64_t n = (int64_t) W(s[0]);
                int32_t min = (int32_t) s[nr_in], mult = (int32_t) s[nr_in + 1];

                CHECK(n >= min, "trip count below min");
                CHECK(n % mult == 0, "trip count not a multiple of mult");

                R->trip[ix] = n;
                W(r) = 0;
                TRY(_copy_list(R, r + 1, s + 1, nr_in - 1));

                if (n > 0)
                {
                    if (debug && (R->p->ins[ix].flags & SLP_INS_INDEPENDENT))
                    {
                        R->ind->index[R->ind->depth] = r;
                        R->ind->run[R->ind->depth++] = ++R->ind->nr_run;
                    }
                    ix++;
                }
                else
                {
                    _swap_range(R, d->aux, r + 1, nr_in - 1);
                    ix = d->jump + 1;
                }
                break;
            }

            /* a loop of u copies (see SLP_OP_SEAM): its first run
               starts after SEAM e */
            case CODE(CLS_WORD, SLP_OP_LOOP_BEGIN):
            {
                int64_t n = (int64_t) W(s[0]), u = 1, e;
                int32_t min = (int32_t) s[nr_in], mult = (int32_t) s[nr_in + 1];
                slong seam;

                CHECK(n >= min, "trip count below min");
                CHECK(n % mult == 0, "trip count not a multiple of mult");

                for (seam = d->aux; seam >= 0; seam = dins[seam].jump)
                    u++;
                W(r) = 0;
                TRY(_copy_list(R, r + 1, s + 1, nr_in - 1));

                if (n > 0)
                {
                    R->trip[ix] = n / u + (n % u != 0);
                    e = (u - n % u) % u;
                    if (e == 0)
                    {
                        ix++;
                    }
                    else
                    {
                        for (seam = d->aux; --e > 0; seam = dins[seam].jump)
                            ;
                        for (k = 0; k < nr_in - 1; k++)
                            TRY(_copy(R, dins[seam].r + k, r + 1 + k));
                        ix = seam + 1;
                    }
                }
                else
                {
                    _swap_range(R, dins[d->jump].r, r + 1, nr_in - 1);
                    ix = d->jump + 1;
                }
                break;
            }

            case CODE(CLS_WORD, SLP_OP_SEAM):
                for (k = 0; k < nr_in; k++)
                    W(r + k) = W(s[k]);
                ix++;
                break;

            case CODE(CLS_MAIN, SLP_OP_SEAM):
                TRY(_copy_list(R, r, s, nr_in));
                ix++;
                break;

            case CODE(CLS_WORD, SLP_OP_LOOP_END):
            {
                slp_val index = d->aux;

                if (nr_in == 1)
                {
                    W(index + 1) = W(s[0]);
                }
                else
                {
                    for (k = 0; k < nr_in; k++)
                        R->tw[k] = W(s[k]);
                    for (k = 0; k < nr_in; k++)
                        W(index + 1 + k) = R->tw[k];
                }

                if ((int64_t) ++W(index) < R->trip[d->jump])
                {
                    ix = d->jump + 1;
                }
                else
                {
                    if (debug && (R->p->ins[d->jump].flags & SLP_INS_INDEPENDENT))
                        R->ind->depth--;
                    for (k = 0; k < nr_in; k++)
                        W(r + k) = W(index + 1 + k);
                    ix++;
                }
                break;
            }

            /* The carried values are dead after the loop, so the results
               are swapped out of them. */
            case CODE(CLS_MAIN, SLP_OP_LOOP_END):
            case CODE(CLS_SWAP, SLP_OP_LOOP_END):
            {
                slp_val index = d->aux;

                if (d->code == CODE(CLS_SWAP, SLP_OP_LOOP_END))
                    _swap_list(R, index + 1, s, nr_in);
                else
                    TRY(_parallel_copy(R, index + 1, s, nr_in));

                if ((int64_t) ++W(index) < R->trip[d->jump])
                {
                    ix = d->jump + 1;
                }
                else
                {
                    if (debug && (R->p->ins[d->jump].flags & SLP_INS_INDEPENDENT))
                        R->ind->depth--;
                    _swap_range(R, r, index + 1, nr_in);
                    ix++;
                }
                break;
            }

            case CODE(CLS_NONE, SLP_OP_DO_BEGIN):
                TRY(_copy_list(R, r, s, nr_in));
                ix++;
                break;

            /* c is read before the carried values change, as it may be one
               of them. */
            case CODE(CLS_WORD, SLP_OP_DO_END):
            {
                slp_val first = d->aux;
                int c = (W(s[0]) != 0);

                for (k = 1; k < nr_in; k++)
                    R->tw[k] = W(s[k]);
                for (k = 1; k < nr_in; k++)
                    W(first + k - 1) = R->tw[k];

                if (c)
                {
                    ix = d->jump + 1;
                }
                else
                {
                    for (k = 1; k < nr_in; k++)
                        W(r + k - 1) = W(first + k - 1);
                    ix++;
                }
                break;
            }

            case CODE(CLS_MAIN, SLP_OP_DO_END):
            case CODE(CLS_SWAP, SLP_OP_DO_END):
            {
                slp_val first = d->aux;
                int c = (W(s[0]) != 0);

                if (d->code == CODE(CLS_SWAP, SLP_OP_DO_END))
                    _swap_list(R, first, s + 1, nr_in - 1);
                else
                    TRY(_parallel_copy(R, first, s + 1, nr_in - 1));

                if (c)
                {
                    ix = d->jump + 1;
                }
                else
                {
                    _swap_range(R, r, first, nr_in - 1);
                    ix++;
                }
                break;
            }

            case CODE(CLS_NONE, SLP_OP_IF):
                ix = W(s[0]) ? ix + 1 : d->jump + 1;
                break;

            /* ELSE ends the then arm. */
            case CODE(CLS_WORD, SLP_OP_ELSE):
                for (k = 0; k < nr_in; k++)
                    W(d->aux + k) = W(s[k]);
                ix = d->jump + 1;
                break;

            case CODE(CLS_SWAP, SLP_OP_ELSE):
                _swap_list(R, d->aux, s, nr_in);
                ix = d->jump + 1;
                break;

            case CODE(CLS_MAIN, SLP_OP_ELSE):
                TRY(_copy_list(R, d->aux, s, nr_in));
                ix = d->jump + 1;
                break;

            case CODE(CLS_WORD, SLP_OP_FI):
                for (k = 0; k < nr_in; k++)
                    W(r + k) = W(s[k]);
                ix++;
                break;

            case CODE(CLS_SWAP, SLP_OP_FI):
                _swap_list(R, r, s, nr_in);
                ix++;
                break;

            case CODE(CLS_MAIN, SLP_OP_FI):
                TRY(_copy_list(R, r, s, nr_in));
                ix++;
                break;

            /* memory */

            case CODE(CLS_Z64, SLP_OP_LOAD):
                k = _entry(R, ix, d->aux, s[0], (int32_t) s[2], 0, debug);
                W(r) = (uint64_t) ((const int64_t *) R->base[s[1]])[k];
                ix++;
                break;

            case CODE(CLS_LIMB, SLP_OP_LOAD):
                k = _entry(R, ix, d->aux, s[0], (int32_t) s[2], 0, debug);
                sz = _slp_arg_size(R->p, R->p->arrs[d->aux].arg);
                W(r) = _slp_word_get((const char *) R->base[s[1]] + k * sz, sz);
                ix++;
                break;

            case CODE(CLS_FLOAT, SLP_OP_LOAD):
            case CODE(CLS_UINT, SLP_OP_LOAD):
                k = _entry(R, ix, d->aux, s[0], (int32_t) s[2], 0, debug);
                sz = _slp_arg_size(R->p, R->p->arrs[d->aux].arg);
                W(r) = _slp_word_get((const char *) R->base[s[1]] + k * sz, sz);
                ix++;
                break;

            case CODE(CLS_MAIN, SLP_OP_LOAD):
                k = _entry(R, ix, d->aux, s[0], (int32_t) s[2], 0, debug);
                sz = _slp_arg_size(R->p, R->p->arrs[d->aux].arg);
                TRY(_load_main(R, M(r), GR_ENTRY(R->base[s[1]], k, sz), sz, d->aux));
                ix++;
                break;

            case CODE(CLS_Z64, SLP_OP_STORE):
                k = _entry(R, ix, d->aux, s[1], (int32_t) s[3], 1, debug);
                ((int64_t *) R->base[s[2]])[k] = (int64_t) W(s[0]);
                ix++;
                break;

            case CODE(CLS_LIMB, SLP_OP_STORE):
                k = _entry(R, ix, d->aux, s[1], (int32_t) s[3], 1, debug);
                sz = _slp_arg_size(R->p, R->p->arrs[d->aux].arg);
                CHECK(_fits(W(s[0]), sz), "stored value too wide");
                _slp_word_set((char *) R->base[s[2]] + k * sz, W(s[0]), sz);
                ix++;
                break;

            case CODE(CLS_FLOAT, SLP_OP_STORE):
            case CODE(CLS_UINT, SLP_OP_STORE):
                k = _entry(R, ix, d->aux, s[1], (int32_t) s[3], 1, debug);
                sz = _slp_arg_size(R->p, R->p->arrs[d->aux].arg);
                CHECK(_fits(W(s[0]), sz), "stored value too wide");
                _slp_word_set((char *) R->base[s[2]] + k * sz, W(s[0]), sz);
                ix++;
                break;

            case CODE(CLS_MAIN, SLP_OP_STORE):
                k = _entry(R, ix, d->aux, s[1], (int32_t) s[3], 1, debug);
                sz = _slp_arg_size(R->p, R->p->arrs[d->aux].arg);
                TRY(_store_main(R, GR_ENTRY(R->base[s[2]], k, sz), M(s[0]), sz, d->aux));
                ix++;
                break;

            case CODE(CLS_NONE, SLP_OP_ASSUME):
                CHECK(W(s[0]) != 0, "false assumption");
                ix++;
                break;

            case CODE_LANES:
                TRY(_run_lanes(R, ix, debug));
                ix++;
                break;

            /* move and select */

            case CODE(CLS_WORD, SLP_OP_MOVE):
                W(r) = W(s[0]);
                ix++;
                break;

            case CODE(CLS_WORD, SLP_OP_SEL):
                W(r) = W(s[0]) ? W(s[1]) : W(s[2]);
                ix++;
                break;

            case CODE(CLS_MAIN, SLP_OP_MOVE):
                TRY(gr_set(M(r), M(s[0]), R->ctx));
                ix++;
                break;

            case CODE(CLS_MAIN, SLP_OP_SEL):
                TRY(gr_set(M(r), M(W(s[0]) ? s[1] : s[2]), R->ctx));
                ix++;
                break;

            /* arithmetic */

#define Z64_CASE(o) \
            case CODE(CLS_Z64, SLP_OP_ ## o): \
                _op_z64(R, ix, SLP_OP_ ## o, s, r, debug); \
                ix++; \
                break;
#define CARRY_CASE(o) \
            case CODE(CLS_CARRY, SLP_OP_ ## o): \
                _op_carry(R, SLP_OP_ ## o, s, r); \
                ix++; \
                break;
#define LIMB_CASE(o) \
            case CODE(CLS_LIMB, SLP_OP_ ## o): \
                TRY(_op_limb(R, ix, SLP_OP_ ## o, s, r, debug)); \
                ix++; \
                break;
#define UINT_CASE(o) \
            case CODE(CLS_UINT, SLP_OP_ ## o): \
                TRY(_op_uint(R, ix, SLP_OP_ ## o, s, r, debug)); \
                ix++; \
                break;
#define FLOAT_CASE(o) \
            case CODE(CLS_FLOAT, SLP_OP_ ## o): \
                _op_float(R, ix, SLP_OP_ ## o, s, r, debug); \
                ix++; \
                break;

            Z64_OPS(Z64_CASE)
            CARRY_OPS(CARRY_CASE)
            LIMB_OPS(LIMB_CASE)
            UINT_OPS(UINT_CASE)
            FLOAT_OPS(FLOAT_CASE)

#undef Z64_CASE
#undef CARRY_CASE
#undef LIMB_CASE
#undef UINT_CASE
#undef FLOAT_CASE

            default:
                if (d->code / SLP_OP_COUNT != CLS_MAIN || d->op < SLP_OP_ADD)
                    flint_throw(FLINT_ERROR, "slp_run: bad op %d\n", (int) d->op);
                TRY(_op_main(R, ix, (slp_op_t) d->op, s, r, debug));
                ix++;
        }
    }

    return GR_SUCCESS;
}

#undef TRY

/* Not inlined into slp_run, so that the setup does not compete for
   registers with the loop. */
FLINT_STATIC_NOINLINE int _run_fast(uint64_t * ret, slp_runner * R) { return _run(ret, R, 0); }
FLINT_STATIC_NOINLINE int _run_debug(uint64_t * ret, slp_runner * R) { return _run(ret, R, 1); }

/* Sets R up to run p, the program of main or one of its functions, but for
 * its arguments, in the size bytes at stack if that is enough. */
static int
_setup(slp_runner * R, slp_srcptr p, slp_runner * main, uint64_t * stack, slong size, int debug)
{
    slong ix, nr_tmp = 1, nr_main = 0, nr_ins = FLINT_MAX(p->nr_ins, 1);
    slong lanes = 1, nr_vals;
    slong gr_bytes, bytes;
    char * mem;

    R->p = p;
    R->main = main;
    R->func = NULL;
    R->ret = NULL;
    R->ctx = p->ctx;
    R->sz = p->ctx->sizeof_elem;
    R->limb = _slp_ctx_limb(p->ctx);
    R->mask = (R->limb == 64) ? UWORD_MAX : (UWORD(1) << R->limb) - 1;
    R->flt = _slp_ctx_float(p->ctx);
    R->ind = debug ? _indep_new(p) : NULL;

    for (ix = 0; ix < p->nr_args; ix++)
        if (p->args[ix].form != SLP_FORM_PLAIN)
        {
            _slp_form_scale(R->form[0], R->ctx, 0);
            _slp_form_scale(R->form[1], R->ctx, 1);
            break;
        }

    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == SLP_OP_LOOP_END || p->ins[ix].op == SLP_OP_DO_END)
            nr_tmp = FLINT_MAX(nr_tmp, p->ins[ix].nr_in);

    for (ix = 0; ix < p->nr_vals; ix++)
        lanes = FLINT_MAX(lanes, p->vals[ix].lanes);
    R->lanes = lanes;
    nr_vals = lanes * p->nr_vals;
    nr_tmp *= lanes;

    if (!R->limb && !R->flt)
        for (ix = 0; ix < p->nr_vals && nr_main == 0; ix++)
            nr_main = (p->vals[ix].type == SLP_MAIN);

    /* One block: the MAIN values and their temporaries as a gr vector,
       unless there are none, then the words, ordered by decreasing
       alignment.  The stack for _decode shares its room with trip, which
       is only written while running. */
    gr_bytes = nr_main ? (nr_vals + nr_tmp) * R->sz : 0;
    gr_bytes = (gr_bytes + 7) & ~(slong) 7;
    bytes = gr_bytes
          + (nr_vals + nr_tmp + nr_ins) * sizeof(uint64_t)
          + p->nr_arrs * sizeof(void *)
          + nr_ins * sizeof(slp_dins_struct);
    mem = (bytes <= size) ? (char *) stack : flint_malloc(bytes);

    R->mem = mem;
    R->on_heap = (mem != (char *) stack);
    R->nr_gr = nr_main ? nr_vals + nr_tmp : 0;
    R->m = nr_main ? (gr_ptr) mem : NULL;
    R->tm = nr_main ? GR_ENTRY(R->m, nr_vals, R->sz) : NULL;
    R->w = (uint64_t *) (mem + gr_bytes);
    R->tw = R->w + nr_vals;
    R->trip = (int64_t *) (R->tw + nr_tmp);
    R->base = (void **) (R->trip + nr_ins);
    R->dins = (slp_dins_struct *) (R->base + p->nr_arrs);

    if (nr_main)
        _gr_vec_init(R->m, nr_vals + nr_tmp, R->ctx);

    _decode(R, R->trip);
    return _load_constants(R);
}

/* Runs instruction ix of R, a CALL of slots s and first result r.  (Not
 * inlined, as it would take registers from _run.) */
FLINT_STATIC_NOINLINE int
_call(slp_runner * R, slong ix, const uint32_t * s, slp_val r, int debug)
{
    slp_ins_srcptr ins = R->p->ins + ix;
    slp_runner * G = R->main->func + s[ins->nr_in];
    slong k;
    int status = GR_SUCCESS;

    if (G->p == NULL)
        status = _setup(G, R->p->funcs->body[s[ins->nr_in]], R->main, NULL, 0, debug);

    for (k = 0; k < ins->nr_in; k++)
    {
        slp_val v = G->p->args[k].idx;

        if (_is_word(R, s[k]))
            G->w[v] = W(s[k]);
        else
            status |= gr_set(GR_ENTRY(G->m, v, R->sz), M(s[k]), R->ctx);
    }

    if (status == GR_SUCCESS)
        status = debug ? _run_debug(NULL, G) : _run_fast(NULL, G);

    for (k = 0; k < ins->nr_out && status == GR_SUCCESS; k++)
    {
        if (_is_word(R, r + k))
            W(r + k) = G->w[G->ret[k]];
        else
            status = gr_set(M(r + k), GR_ENTRY(G->m, G->ret[k], R->sz), R->ctx);
    }

    return status;
}

/* Programs whose scratch fits in this many bytes run without allocating
   (if they call no functions). */
#define SLP_RUN_STACK 2048

int
slp_run(uint64_t * ret, const slp_t p, void * const * args, int flags)
{
    slp_runner R;
    slong ix;
    int debug = (flags & SLP_RUN_DEBUG) != 0;
    int status;
    uint64_t stack[SLP_RUN_STACK / sizeof(uint64_t)];

    if (p->func != SLP_NONE)
        flint_throw(FLINT_ERROR, "slp_run: the body of a function, not a program\n");

    if (debug)
    {
        slong where;
        int code = slp_verify(&where, p);

        if (code != SLP_SUCCESS)
            flint_throw(FLINT_ERROR, "slp_run: invalid program (error %d at %wd)\n", code, where);
    }

    status = _setup(&R, p, &R, stack, SLP_RUN_STACK, debug);
    if (p->funcs != NULL && p->funcs->nr != 0)
        R.func = flint_calloc(p->funcs->nr, sizeof(slp_runner));

    for (ix = 0; ix < p->nr_arrs; ix++)
        R.base[ix] = args[p->arrs[ix].arg];

    status |= _load_args(&R, args, debug);
    if (status == GR_SUCCESS)
        status = debug ? _run_debug(ret, &R) : _run_fast(ret, &R);

    _clear(&R);

    return status;
}

/* Evaluation of one op ******************************************************/

/* Whether op of class cls (over a float ring of width flt, if any) is
 * defined on the words x (the words among its
 * operands); these are the conditions checked by CHECK above. */
static int
_defined(slp_op_t op, int cls, int flt, const uint64_t * x)
{
    int64_t a = (int64_t) x[0], b = (int64_t) x[1];

    if (cls == CLS_Z64)
    {
        switch (op)
        {
            case SLP_OP_ADD: return !_add_ovf(a, b);
            case SLP_OP_SUB: return !_sub_ovf(a, b);
            case SLP_OP_NEG: return a != INT64_MIN;
            case SLP_OP_MUL: return !_mul_ovf(a, b);
            case SLP_OP_SQR: return !_mul_ovf(a, a);
            case SLP_OP_MUL_2EXP:
                return b >= 0 && b < 64 && _sar((int64_t) (x[0] << b), (int) b) == a;
            case SLP_OP_DIV_2EXP: return b >= 0 && b < 64;
            case SLP_OP_DIV:
            case SLP_OP_REM:
            case SLP_OP_DIVREM: return b != 0 && (a != INT64_MIN || b != -1);
            default: return 1;
        }
    }

    if (cls == CLS_LIMB || cls == CLS_UINT)
    {
        switch (op)
        {
            case SLP_OP_MUL_2EXP:
            case SLP_OP_DIV_2EXP: return b >= 0;
            case SLP_OP_DIV:
            case SLP_OP_REM:
            case SLP_OP_DIVREM: return x[1] != 0;
            case SLP_OP_DIVREM_PREINV: return x[1] != 0 && x[2] == n_preinvert_limb(x[1]);
            case SLP_OP_UDIVREM_2BY1:
                return (x[2] >> (FLINT_BITS - 1)) != 0 && x[0] < x[2]
                    && x[3] == n_preinvert_limb(x[2]);
            default: return 1;
        }
    }

    /* the shift count is the only word */
    if ((cls == CLS_MAIN || cls == CLS_FLOAT) && (op == SLP_OP_MUL_2EXP || op == SLP_OP_DIV_2EXP))
        return b >= 0;

    if (cls == CLS_FLOAT && op == SLP_OP_GET_Z64)
        return _float_z64_ok((flt == 32) ? (double) _flt(x[0]) : _dbl(x[0]));
    if (op == SLP_OP_FROM_WORD)
        return x[0] >> 52 == 0;
    if (op == SLP_OP_TO_WORD)
        return _float_word_ok(_dbl(x[0]));

    return 1;
}

int
_slp_eval(void * const * out, slp_op_t op, const uint8_t * type,
        const void * const * in, gr_ctx_t ctx)
{
    slp_runner runner, * R = &runner;
    slong nr_in = slp_op_info[op].nr_in, nr_out = slp_op_info[op].nr_out, k;
    uint64_t w[8] = { 0 };
    uint32_t s[4] = { 0, 1, 2, 3 };
    slp_val r = nr_in;
    int cls, status = GR_SUCCESS, nr_main = 0;

    if (op < SLP_OP_MOVE || op >= SLP_OP_BROADCAST)
        flint_throw(FLINT_ERROR, "_slp_eval: bad op %d\n", (int) op);

    R->ctx = ctx;
    R->sz = ctx->sizeof_elem;
    R->limb = _slp_ctx_limb(ctx);
    R->mask = (R->limb == 64) ? UWORD_MAX : (UWORD(1) << R->limb) - 1;
    R->flt = _slp_ctx_float(ctx);
    R->w = w;
    R->m = NULL;

#define IS_WORD(t) ((t) != SLP_MAIN || R->limb || R->flt)

    for (k = 0; k < nr_in + nr_out; k++)
        nr_main |= !IS_WORD(type[k]);

    if (nr_main)
        R->m = gr_heap_init_vec(8, ctx);

    for (k = 0; k < nr_in; k++)
    {
        if (type[k] == SLP_MAIN && IS_WORD(type[k])) w[k] = _slp_word_get(in[k], R->sz);
        else if (IS_WORD(type[k])) memcpy(w + k, in[k], sizeof(uint64_t));
        else status |= gr_set(M(k), in[k], ctx);
    }

    if (op == SLP_OP_MOVE || op == SLP_OP_SEL)
        cls = IS_WORD(type[nr_in]) ? CLS_WORD : CLS_MAIN;
    else if (op == SLP_OP_SET_Z64 || op == SLP_OP_SET_BITS)
        cls = _cls(R, SLP_MAIN);
    else
        cls = _cls(R, (slp_type_t) type[0]);

    if (status != GR_SUCCESS || !_defined(op, cls, R->flt, w))
        status = GR_UNABLE;
    else
        status = _op(R, 0, op, cls, s, r, 0);

    for (k = 0; k < nr_out && status == GR_SUCCESS; k++)
    {
        if (type[nr_in + k] == SLP_MAIN && IS_WORD(type[nr_in + k]))
            _slp_word_set(out[k], w[r + k], R->sz);
        else if (IS_WORD(type[nr_in + k])) memcpy(out[k], w + r + k, sizeof(uint64_t));
        else status = gr_set(out[k], M(r + k), ctx);
    }

#undef IS_WORD

    if (nr_main)
        gr_heap_clear_vec(R->m, 8, ctx);

    return status;
}

#undef W
#undef M
#undef TM
#undef CHECK
#undef CODE
#undef LANE
#undef CODE_LANES

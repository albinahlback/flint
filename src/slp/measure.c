/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

/* for clock_gettime and nanosleep */
#if defined(__linux__) && !defined(_POSIX_C_SOURCE)
# define _POSIX_C_SOURCE 200809L
#endif

#if defined(_WIN32)
# include <windows.h>
#else
# include <time.h>
#endif
#include <limits.h>
#include <string.h>
#include "gr.h"
#include "dfloat.h"
#include "jit.h"

/* The costs of ops (see _slp_cost), measured on the host.
 *
 * What is timed are loops that the back end makes, of programs that no pass
 * has simplified, and without removing what is not used.  So a loop can have
 * any number of an op on the same operands, none waiting for another, which
 * gives the cycles that each takes of the units; and a chain of them, each
 * on the result of the last, gives the latency.  An op that is several
 * instructions is timed as such.  The clock is a chain of additions of words,
 * of a cycle each, timed next to every loop.
 *
 * An op of one instruction that takes 1/n cycles is said to have n units,
 * and one that takes n >= 1 cycles, one unit for n cycles, or if n is nearer to a
 * half, two for 2 n.  (Whether it is two too where n is whole cannot be seen, and makes
 * no difference.)  Then
 * every two ops are timed together, as many of each as fill their units for
 * as long.  How much longer that takes than either alone tells how many
 * units they share.  Last, sets of units are chosen, op by op, that share as
 * many as was seen.  An op of several instructions gets the set of the op
 * that it slows down the most. */

/* The ops *******************************************************************/

/* in the order in which their sets are chosen, those of the first kind (on
   Z64) before those on floats; an op whose chain has another op in it comes
   after that */
typedef struct
{
    uint8_t op;
    uint8_t fl;                 /* 1: on (or of) floats; 2: on limbs of 32 bits, or
                                   64, timed only as vectors; 3: on scalar limbs of
                                   64 bits; 0: neither */
    uint8_t vec;                /* 0: always of scalars; 1: of scalars or
                                   vectors; 2: only if there are vectors; 3: only
                                   if the target has it on vectors */
    uint8_t word;               /* the bits of the elements in memory of a load or
                                   store of limbs of 32 bits, or 0 if 32; 32 for a
                                   product of limbs of 64 bits that are below 2^32 */
}
_op_struct;

static const _op_struct _ops[] = {
    { SLP_OP_ADD, 0, 0 }, { SLP_OP_MUL, 0, 0 }, { SLP_OP_MUL_2EXP, 0, 0 },
    { SLP_OP_DIV, 0, 0 }, { SLP_OP_REM, 0, 0 }, { SLP_OP_SEL, 0, 0 },
    { SLP_OP_LT, 0, 0 }, { SLP_OP_MIN, 0, 0 }, { SLP_OP_MAX, 0, 0 },
    { SLP_OP_LOAD, 0, 0 }, { SLP_OP_STORE, 0, 0 },
    { SLP_OP_ADD, 1, 1 }, { SLP_OP_MUL, 1, 1 }, { SLP_OP_FMA, 1, 1 },
    { SLP_OP_DIV, 1, 1 }, { SLP_OP_INV, 1, 1 }, { SLP_OP_SQRT, 1, 1 },
    { SLP_OP_NEG, 1, 1 }, { SLP_OP_ABS, 1, 1 }, { SLP_OP_ROUND, 1, 1 },
    { SLP_OP_FROM_WORD, 1, 1 }, { SLP_OP_TO_WORD, 1, 1 },
    { SLP_OP_SEL, 1, 1 }, { SLP_OP_LT, 1, 1 },
    { SLP_OP_GET_BITS, 0, 0 }, { SLP_OP_SET_BITS, 1, 0 },
    { SLP_OP_GET_Z64, 0, 0 }, { SLP_OP_SET_Z64, 1, 0 },
    { SLP_OP_LOAD, 1, 1 }, { SLP_OP_STORE, 1, 1 },
    { SLP_OP_BROADCAST, 1, 2 }, { SLP_OP_EXTRACT, 1, 2 }, { SLP_OP_INSERT, 1, 2 }, { SLP_OP_PERM, 1, 2 },
    { SLP_OP_MIN, 1, 1 }, { SLP_OP_MAX, 1, 1 }, { SLP_OP_MUL_2EXP, 1, 1 },
    { SLP_OP_BITS, 1, 3 }, { SLP_OP_LOAD_IF, 1, 3 }, { SLP_OP_STORE_IF, 1, 3 },
    { SLP_OP_ADD, 2, 1 }, { SLP_OP_MUL, 2, 1 }, { SLP_OP_MUL_2EXP, 2, 1 },
    { SLP_OP_ROTL, 2, 1 }, { SLP_OP_MIN, 2, 1 }, { SLP_OP_XOR, 2, 1 },
    { SLP_OP_SEL, 2, 1 }, { SLP_OP_EQ, 2, 1 }, { SLP_OP_LT, 2, 1 },
    { SLP_OP_NEG, 2, 1 }, { SLP_OP_NOT, 2, 1 }, { SLP_OP_FMA, 2, 1 },
    { SLP_OP_BROADCAST, 2, 2 }, { SLP_OP_EXTRACT, 2, 2 }, { SLP_OP_INSERT, 2, 2 }, { SLP_OP_PERM, 2, 2 },
    { SLP_OP_LOAD, 2, 1 }, { SLP_OP_STORE, 2, 1 },
    { SLP_OP_BITS, 2, 3 }, { SLP_OP_LOAD_IF, 2, 3 }, { SLP_OP_STORE_IF, 2, 3 },
    { SLP_OP_MULHI, 2, 1 }, { SLP_OP_MULFULL, 2, 1 },
    { SLP_OP_ADC, 2, 1 },
    /* (after those of 32 bits, which _find is to find) */
    { SLP_OP_LOAD, 2, 1, 16 }, { SLP_OP_STORE, 2, 1, 16 },
    { SLP_OP_LOAD, 2, 1, 8 }, { SLP_OP_STORE, 2, 1, 8 },
    { SLP_OP_LOAD_IF, 2, 3, 16 }, { SLP_OP_STORE_IF, 2, 3, 16 },
    { SLP_OP_LOAD_IF, 2, 3, 8 }, { SLP_OP_STORE_IF, 2, 3, 8 },
    /* (only of limbs of 64 bits) */
    { SLP_OP_SQR, 2, 3 }, { SLP_OP_MUL, 2, 3, 32 }, { SLP_OP_MADD52LO, 2, 3 }, { SLP_OP_MADD52HI, 2, 3 },
    { SLP_OP_FMA, 3, 0 }, { SLP_OP_ROTL, 3, 0 }, { SLP_OP_MULFULL, 3, 0 }
};

/* the most units taken to do the same op, more than any machine has, as the
   sets are of 32 */
#define MAX_UNITS 12

#define NR_OPS ((int) (sizeof(_ops) / sizeof(_ops[0])))

/* ops taken to cost what another does */
static const struct { uint8_t op, as; } _same[] = {
    { SLP_OP_SUB, SLP_OP_ADD }, { SLP_OP_SQR, SLP_OP_MUL }, { SLP_OP_DIVREM, SLP_OP_REM },
    { SLP_OP_EQ, SLP_OP_LT }, { SLP_OP_NE, SLP_OP_LT }, { SLP_OP_LE, SLP_OP_LT },
    { SLP_OP_FLOOR, SLP_OP_ROUND }, { SLP_OP_CEIL, SLP_OP_ROUND },
    { SLP_OP_DIV_2EXP, SLP_OP_MUL_2EXP }
};

/* ... and on vectors of limbs */
static const struct { uint8_t op, as; } _same_limb[] = {
    { SLP_OP_SUB, SLP_OP_ADD }, { SLP_OP_SQR, SLP_OP_MUL }, { SLP_OP_MULLO, SLP_OP_MUL }, { SLP_OP_SBB, SLP_OP_ADC },
    { SLP_OP_DIV_2EXP, SLP_OP_MUL_2EXP }, { SLP_OP_ROTR, SLP_OP_ROTL }, { SLP_OP_MAX, SLP_OP_MIN },
    { SLP_OP_NE, SLP_OP_EQ }, { SLP_OP_LE, SLP_OP_LT }, { SLP_OP_AND, SLP_OP_XOR }, { SLP_OP_OR, SLP_OP_XOR }
};

/* ... and on scalar limbs of 64 bits (an ADC as another op that reads the flags) */
static const struct { uint8_t op, as; } _same_word[] = {
    { SLP_OP_MULLO, SLP_OP_MUL }, { SLP_OP_MULHI, SLP_OP_MULFULL }, { SLP_OP_ROTR, SLP_OP_ROTL },
    { SLP_OP_ADC, SLP_OP_SEL }, { SLP_OP_SBB, SLP_OP_SEL }
};

static const _op_struct *
_find(int op, int fl)
{
    int k;

    for (k = 0; _ops[k].op != op || _ops[k].fl != fl; k++)
        ;
    return _ops + k;
}

/* Whether d is an op of the ring of floats of fl bits, or of limbs of so many if fl
 * is 0, or on words. */
static int
_in_ring(const _op_struct * d, int fl, int limb)
{
    /* (of limbs of 64 bits no elements that are narrower: see isel) */
    if (d->word != 0 && (d->word == 32) != (limb == 64))
        return 0;
    if (d->fl == 3)
        return limb == 64;
    /* (that of 32 bits is as a MUL) */
    if (d->op == SLP_OP_SQR && limb != 64)
        return 0;
    if (slp_op_info[d->op].flags & SLP_OP_FLOAT64)
        return fl == 64;
    /* (from floats to words) */
    if (d->op == SLP_OP_GET_BITS || d->op == SLP_OP_GET_Z64)
        return fl != 0;
    return d->fl == 0 || (d->fl == 2) == (fl == 0);
}

/* Loops *********************************************************************/

/* The bytes of the arrays that loops load from and store to, and the most
 * ops in a loop. */
#define MEM 16384
#define MAX_BODY 160
#define CHAIN 16

/* The most values that a loop updates in turn, enough for an fma to wait for
 * none on four units with a latency of 3 cycles, or two with 5. */
#define MAX_ACC 12

/* The loads in a cycle of them. */
#define CYCLE 128

/* Where that of narrower elements begins, and the bits that these are shifted
 * by, as they are too small for an index. */
#define NARROW_AT 2048
#define NARROW_SHIFT 4

typedef struct
{
    slp_compiler_ptr c;
    const slp_target_struct * t;
    gr_ctx_struct * ctx;
    int w;                      /* lanes of the values */
    char * mem;                 /* five arrays of MEM bytes */
    slp_code_t clock;           /* CHAIN additions, one after the other, */
    int64_t nr_clock;           /* and the iterations it is timed for */
    slp_code_t mixed;           /* a mix of ops on floats */
    double full;                /* its cycles at full speed */
    int nr_rests;               /* how often to rest still */
    int steady;                 /* whether all was timed at full speed */
    slong nr;                   /* the instructions of the last loop made */

    /* in the program being made */
    slp_arr a, b, z;            /* floats loaded, floats stored, words */
    slp_arr narrow[2];          /* elements of 16 bits, and of 8, for limbs */
    slp_val i;                  /* the index 0 */
    slp_val x[3], s[3], k[3];   /* values, scalars and words, not known */
    slp_val h[2], low;          /* x[0] and x[1] mod 2^32, and 2^32 - 1, if on vectors
                                   of limbs of 64 bits */
    slp_val f[3];               /* conditions, on words, scalars and values
                                   (the first two made in the loop, once, as
                                   they may be flags) */
    slp_val bits;               /* a condition by a BITS, if on vectors */
    slp_val three, shift;
    slp_val acc[MAX_ACC];       /* values that the loop passes on, and those that
                                   there are for an op that is to be on one */
    int nr_acc, next;
    slong at[2];                /* what the next load and store are of */
}
_slp_measure_loop_struct;

typedef _slp_measure_loop_struct loop_struct;

static double
_now(void)
{
#if defined(_WIN32)
    LARGE_INTEGER t, f;

    QueryPerformanceCounter(&t);
    QueryPerformanceFrequency(&f);
    return (double) t.QuadPart / (double) f.QuadPart;
#else
    struct timespec t;

#if defined(__APPLE__)
    /* (the other counts microseconds) */
    clock_gettime(CLOCK_UPTIME_RAW, &t);
#else
    clock_gettime(CLOCK_MONOTONIC, &t);
#endif
    return (double) t.tv_sec + 1e-9 * (double) t.tv_nsec;
#endif
}

/* Whether the target has op on vectors. */
static int
_on_vectors(const loop_struct * o, int op)
{
    int fl = _slp_ctx_float(o->ctx), limb = _slp_ctx_limb(o->ctx);

    return _slp_backend(o->t->arch)->lanes(o->t, fl, limb, (slp_op_t) op) > 1;
}

/* The lanes of the values that d is on: one where the target does not have it
 * on vectors. */
static int
_width(const loop_struct * o, const _op_struct * d)
{
    if (d->vec == 0 || (d->vec == 1 && d->op != SLP_OP_LOAD && d->op != SLP_OP_STORE && !_on_vectors(o, d->op)))
        return 1;
    return o->w;
}

/* Whether d mostly takes the place of its operand (so that on others a copy
 * would be timed too). */
static int
_updates(const _op_struct * d)
{
    return (d->op == SLP_OP_FMA && d->fl != 3) || d->op == SLP_OP_INSERT || d->op == SLP_OP_MADD52LO || d->op == SLP_OP_MADD52HI;
}

/* The halves of v of w lanes exchanged, as the first step of a sum of them does. */
static slp_val
_halves(slp_t p, slp_val v, int w)
{
    uint8_t ix[64];
    int k;

    for (k = 0; k < w; k++)
        ix[k] = (uint8_t) (k ^ (w / 2));
    return slp_perm(p, v, ix, w);
}

/* The instructions that a MULFULL of scalars is timed with. */
#define SUMS 2

/* The op d in p, on the values that are there. */
static void
_put(loop_struct * o, slp_t p, const _op_struct * d)
{
    int w = _width(o, d);
    const slp_val * x = !d->fl ? o->k : (w > 1) ? o->x : o->s;
    slp_val f = !d->fl ? o->f[0] : (w > 1) ? o->f[2] : o->f[1];
    /* (one after the other, as in most programs: a machine may do more of
       those at once.  No pass makes pairs of them here.) */
    int32_t at = (int32_t) (w * (o->at[d->op == SLP_OP_STORE || d->op == SLP_OP_STORE_IF]++ % 32));
    slp_val * u = o->acc, lo, hi, carry;
    slp_arr in = d->word ? o->narrow[d->word == 8] : d->fl ? o->a : o->z;
    slp_arr out = d->word ? o->narrow[d->word == 8] : d->fl ? o->b : o->z;
    int32_t to = at + ((d->fl && !d->word) ? 0 : 600);

    if (d->fl == 3 && d->op == SLP_OP_FMA)
    {
        slp_fma(p, x[0], x[1], x[2]);
        return;
    }
    if (d->fl == 3 && d->op == SLP_OP_MULFULL)
    {
        /* with SUMS more ops, as it is made for: a Zen 4 starts a mulx every 1.26
           cycles, but with these it takes two */
        slp_mulfull(p, &lo, &hi, x[0], x[1]);
        slp_adc(p, &lo, &carry, lo, x[2], slp_const_carry(p, 0));
        slp_adc(p, &hi, &carry, hi, x[1], carry);
        return;
    }
    if (_updates(d))
        u += o->next++ % o->nr_acc;

    switch (d->op)
    {
        case SLP_OP_ADD: slp_add(p, x[0], x[1]); break;
        case SLP_OP_MUL: (void) (d->word ? slp_mul(p, o->h[0], o->h[1]) : slp_mul(p, x[0], x[1])); break;
        case SLP_OP_SQR: slp_sqr(p, x[0]); break;
        case SLP_OP_MADD52LO: *u = _slp_madd52lo(p, x[0], x[1], *u); break;
        case SLP_OP_MADD52HI: *u = _slp_madd52hi(p, x[0], x[1], *u); break;
        case SLP_OP_FMA: *u = slp_fma(p, x[0], x[1], *u); break;
        case SLP_OP_DIV: slp_div(p, x[0], x[1]); break;
        case SLP_OP_REM: slp_rem(p, x[0], x[1]); break;
        case SLP_OP_INV: slp_inv(p, x[0]); break;
        case SLP_OP_SQRT: slp_sqrt(p, x[0]); break;
        case SLP_OP_MIN: slp_min(p, x[0], x[1]); break;
        case SLP_OP_MAX: slp_max(p, x[0], x[1]); break;
        case SLP_OP_NEG: slp_neg(p, x[0]); break;
        case SLP_OP_ABS: slp_abs(p, x[0]); break;
        case SLP_OP_ROUND: slp_round(p, x[0]); break;
        case SLP_OP_FROM_WORD: _slp_from_word(p, x[0]); break;
        case SLP_OP_TO_WORD: _slp_to_word(p, x[0]); break;
        case SLP_OP_MUL_2EXP: slp_mul_2exp(p, x[0], (d->fl == 1) ? o->k[2] : o->three); break;
        case SLP_OP_ROTL: slp_rotl(p, x[0], o->three); break;
        case SLP_OP_MULHI: slp_mulhi(p, x[0], x[1]); break;
        case SLP_OP_MULFULL: slp_mulfull(p, &lo, &hi, x[0], x[1]); break;
        case SLP_OP_ADC: slp_adc(p, &lo, &hi, x[0], x[1], f); break;
        case SLP_OP_XOR: slp_xor(p, x[0], x[1]); break;
        case SLP_OP_NOT: slp_not(p, x[0]); break;
        case SLP_OP_EQ: slp_eq(p, x[0], x[1]); break;
        case SLP_OP_SEL: slp_sel(p, f, x[0], x[1]); break;
        case SLP_OP_LT: slp_lt(p, x[0], x[1]); break;
        case SLP_OP_LOAD: slp_load_lanes(p, in, o->i, at, w); break;
        case SLP_OP_STORE: slp_store(p, out, o->i, to, x[0]); break;
        case SLP_OP_BITS: slp_bits(p, o->k[0], w); break;
        case SLP_OP_LOAD_IF: slp_load_if(p, in, o->i, at, o->bits, w); break;
        case SLP_OP_STORE_IF: slp_store_if(p, out, o->i, to, o->bits, x[0]); break;
        case SLP_OP_SET_Z64: slp_set_z64(p, o->k[0]); break;
        case SLP_OP_GET_Z64: slp_get_z64(p, o->s[0]); break;
        case SLP_OP_SET_BITS: slp_set_bits(p, o->k[0]); break;
        case SLP_OP_GET_BITS: slp_get_bits(p, o->s[0]); break;
        case SLP_OP_BROADCAST: slp_broadcast(p, o->s[0], w); break;
        case SLP_OP_EXTRACT: slp_extract(p, x[0], w - 1); break;
        case SLP_OP_PERM: _halves(p, x[0], w); break;
        default: *u = slp_insert(p, *u, w - 1, o->s[0]);
    }
}

/* The op d in p on v, then what makes of its result a value as v, which is
 * returned; _latency takes away what else than d there is. */
static slp_val
_link(loop_struct * o, slp_t p, const _op_struct * d, slp_val v)
{
    int w = _width(o, d);
    const slp_val * x = !d->fl ? o->k : (w > 1) ? o->x : o->s;
    slp_val f = !d->fl ? o->f[0] : (w > 1) ? o->f[2] : o->f[1], lo, hi;

    switch (d->op)
    {
        case SLP_OP_ADD: return slp_add(p, v, x[1]);
        case SLP_OP_MUL: return d->word ? slp_mul(p, slp_and(p, v, o->low), o->h[1]) : slp_mul(p, v, x[1]);
        case SLP_OP_SQR: return slp_sqr(p, v);
        case SLP_OP_MADD52LO: return _slp_madd52lo(p, x[0], x[1], v);
        case SLP_OP_MADD52HI: return _slp_madd52hi(p, x[0], x[1], v);
        case SLP_OP_FMA: return slp_fma(p, x[0], x[1], v);
        /* (x / v and v by turns) */
        case SLP_OP_DIV: return slp_div(p, x[0], v);
        case SLP_OP_REM: return slp_or(p, slp_rem(p, x[0], v), x[1]);
        case SLP_OP_INV: return slp_inv(p, v);
        case SLP_OP_SQRT: return slp_sqrt(p, slp_mul(p, v, x[0]));
        case SLP_OP_MIN: return slp_min(p, v, x[1]);
        case SLP_OP_MAX: return slp_max(p, v, x[1]);
        case SLP_OP_NEG: return slp_neg(p, v);
        case SLP_OP_ABS: return slp_abs(p, v);
        case SLP_OP_ROUND: return slp_round(p, v);
        case SLP_OP_FROM_WORD: case SLP_OP_TO_WORD: return _slp_from_word(p, _slp_to_word(p, v));
        case SLP_OP_MUL_2EXP: return slp_mul_2exp(p, v, (d->fl == 1) ? o->k[2] : o->three);
        case SLP_OP_ROTL: return slp_rotl(p, v, o->three);
        case SLP_OP_MULHI: return slp_mulhi(p, v, x[1]);
        case SLP_OP_MULFULL: slp_mulfull(p, &lo, &hi, v, x[1]); return hi;
        case SLP_OP_ADC: slp_adc(p, &lo, &hi, v, x[1], f); return lo;
        case SLP_OP_XOR: return slp_xor(p, v, x[1]);
        case SLP_OP_NOT: return slp_not(p, v);
        case SLP_OP_EQ: return slp_sel(p, slp_eq(p, v, x[1]), x[0], x[2]);
        case SLP_OP_SEL: return slp_sel(p, f, v, x[1]);
        case SLP_OP_LT: return slp_sel(p, slp_lt(p, v, x[1]), x[0], x[2]);
        case SLP_OP_BITS:
            v = slp_sel(p, slp_bits(p, v, w), x[0], x[1]);
            v = slp_extract(p, v, (d->fl == 2) ? w - 1 : 0);
            return (d->fl == 2) ? slp_get_z64(p, v) : slp_get_bits(p, v);
        case SLP_OP_LOAD:
        case SLP_OP_LOAD_IF:
            /* (each word loaded is where the next is, in an order that the
               processor should not guess) */
            if (!d->fl)
                return slp_load(p, o->z, v, 0);
            if (d->word)
            {
                slp_arr in = o->narrow[d->word == 8];

                v = (d->op == SLP_OP_LOAD) ? slp_load_lanes(p, in, v, NARROW_AT, w)
                    : slp_load_if(p, in, v, NARROW_AT, o->bits, w);
                return slp_mul_2exp(p, slp_get_z64(p, slp_extract(p, v, w - 1)), o->shift);
            }
            v = (d->op == SLP_OP_LOAD) ? slp_load_lanes(p, o->a, v, 512, w)
                : slp_load_if(p, o->a, v, 512, o->bits, w);
            if (w > 1)
                v = slp_extract(p, v, (d->fl == 2) ? w - 1 : 0);
            return (d->fl == 2) ? slp_get_z64(p, v) : slp_get_bits(p, v);
        case SLP_OP_SET_Z64: case SLP_OP_GET_Z64: return slp_set_z64(p, slp_get_z64(p, v));
        case SLP_OP_SET_BITS: case SLP_OP_GET_BITS: return slp_set_bits(p, slp_get_bits(p, v));
        case SLP_OP_BROADCAST: case SLP_OP_EXTRACT: return slp_broadcast(p, slp_extract(p, v, w - 1), w);
        case SLP_OP_PERM: return _halves(p, v, w);
        default: return slp_insert(p, v, w - 1, o->s[0]);
    }
}

/* Removes the copies of one value that nothing uses.  (Isel leaves some for
 * _slp_mir_dce, as to rdx for a mulx whose factor is copied before the loop
 * instead, which would keep others from it.  That would remove all that is to be
 * timed.) */
static void
_dead_copies(slp_mir_ptr m, slp_arena_ptr a)
{
    uint8_t * used = _slp_arena_alloc(a, FLINT_MAX(m->nr_vreg, 1));
    slong ix, k, j;

    memset(used, 0, m->nr_vreg);
    for (ix = 0; ix < m->nr_ins; ix++)
        for (k = 0; k < m->ins[ix].nr_use; k++)
            used[m->opnd[m->ins[ix].opnd + m->ins[ix].nr_def + k]] = 1;
    for (ix = j = 0; ix < m->nr_ins; ix++)
        if (m->ins[ix].op != SLP_MIR_COPY || m->ins[ix].nr_def != 1 || used[m->opnd[m->ins[ix].opnd]])
            m->ins[j++] = m->ins[ix];
    m->nr_ins = j;
}

/* Compiles p as it is, and sets o->nr to its instructions.  Returns
 * SLP_SUCCESS, or as slp_compile does. */
static int
_compile(loop_struct * o, slp_code_t f, const slp_t p)
{
    slp_compiler_ptr c = o->c;
    const slp_backend_struct * B = _slp_backend(o->t->arch);
    size_t boxed;
    slong k;
    int status;

    _slp_arena_reset(&c->arena);
    _slp_mir_reset(&c->mir, o->t->arch);
    c->mir.features = o->t->features;
    c->mir.model = o->t->model;
    status = B->isel(&c->mir, p, o->t, &c->arena);
    if (status == SLP_SUCCESS)
    {
        _dead_copies(&c->mir, &c->arena);
        status = _slp_flags(&c->mir, &c->arena);
    }
    /* (copies are left out, as those of programs mostly go away) */
    o->nr = 0;
    for (k = 0; k < c->mir.nr_ins; k++)
    {
        unsigned op = c->mir.ins[k].op;

        o->nr += (op >= SLP_MIR_TARGET);
        /* (it is two for the machine) */
        if (o->t->arch == SLP_ARCH_X86_64)
            o->nr += (op == X86M_MULX || op == X86M_MULXM);
    }
    if (status == SLP_SUCCESS)
        status = _slp_regalloc(&c->mir, &c->arena);
    if (status != SLP_SUCCESS)
        return status;

    c->code.len = 0;
    B->emit(&c->code, &c->mir, &c->arena);
    boxed = B->boxed(&c->code, p, 0);
    return _slp_code_set(f, c->code.data, c->code.len, (slong) boxed);
}

/* Compiles into f a loop of n[0] times op d[0] and n[1] times op d[1] (if n[1]
 * is not 0), mixed evenly; or if chain, of a chain of CHAIN times d[0]. */
static int
_make(loop_struct * o, slp_code_t f, const _op_struct * const * d, const int * n, int chain)
{
    slp_t p;
    slp_val m, len, u = SLP_NONE;
    slp_loop l;
    slong k;
    int status, done[2] = { 0, 0 }, limb = _slp_ctx_limb(o->ctx);

    slp_init(p, o->ctx);
    slp_fit_length(p, 100 + 6 * MAX_BODY, 100 + 6 * MAX_BODY, 40);
    o->a = slp_input(p, SLP_MAIN);
    o->b = slp_output(p, SLP_MAIN);
    o->z = slp_inplace(p, SLP_Z64);
    m = slp_scalar(p, SLP_Z64);
    o->narrow[0] = o->narrow[1] = o->a;
    for (k = 0; k < 2 && limb == 32; k++)
    {
        o->narrow[k] = slp_inplace(p, SLP_MAIN);
        p->args[p->arrs[o->narrow[k]].arg].word = k ? 8 : 16;
    }
    len = slp_const_z64(p, MEM / ((_slp_ctx_float(o->ctx) == 64 || limb == 64) ? 8 : 4));
    slp_arr_len(p, o->a, len);
    slp_arr_len(p, o->b, len);
    slp_arr_len(p, o->z, slp_const_z64(p, MEM / 8));
    for (k = 0; k < 2 && limb == 32; k++)
        slp_arr_len(p, o->narrow[k], slp_const_z64(p, MEM / (k ? 1 : 2)));
    o->i = slp_const_z64(p, 0);
    o->three = slp_const_z64(p, 3);
    o->shift = slp_const_z64(p, NARROW_SHIFT);
    o->at[0] = o->at[1] = 0;
    o->next = o->nr_acc = 0;
    /* (a STORE_IF has 5 operands there) */
    slp_fit_length(p, 100 + 6 * MAX_BODY, 100 + 6 * MAX_BODY, 40 + 5 * MAX_BODY);
    for (k = 0; k < 3; k++)
    {
        o->k[k] = slp_load(p, o->z, o->i, (int32_t) (512 + k));
        o->s[k] = slp_load(p, o->a, o->i, (int32_t) (256 + 16 * k));
        o->x[k] = (o->w > 1) ? slp_load_lanes(p, o->a, o->i, (int32_t) (256 + 16 * k), o->w) : o->s[k];
    }
    if (o->w > 1 && limb == 64)
    {
        ulong m = UINT32_MAX;

        o->low = slp_broadcast(p, slp_const_main(p, &m), o->w);
        for (k = 0; k < 2; k++)
            o->h[k] = slp_and(p, o->x[k], o->low);
    }
    /* (which only those that are on a condition use, at no cost to others) */
    if (o->w > 1 && _on_vectors(o, SLP_OP_BITS))
        o->bits = slp_bits(p, o->k[0], o->w);
    if (o->w > 1)
        /* (not by <, which is a mask that is negated on x86-64: an ADC then
           has to turn it back) */
        o->f[2] = slp_le(p, o->x[0], o->x[1]);

    if (chain)
    {
        int idx = (d[0]->op == SLP_OP_LOAD || d[0]->op == SLP_OP_LOAD_IF || d[0]->op == SLP_OP_BITS);

        u = (idx || (!d[0]->fl && d[0]->op != SLP_OP_GET_Z64 && d[0]->op != SLP_OP_GET_BITS))
            ? o->k[idx ? 2 : 0] : (_width(o, d[0]) > 1) ? o->x[2] : o->s[2];
    }

    else if (_updates(d[0]) || _updates(d[1]))
    {
        o->nr_acc = (_slp_backend(o->t->arch)->machine(o->t)->nr_fregs < 16) ? 9 : MAX_ACC;
        for (k = 0; k < o->nr_acc; k++)
            o->acc[k] = (o->w > 1) ? o->x[1] : o->s[1];
    }

    l = slp_loop_begin(p, m, 1, 1, chain ? 1 : o->nr_acc, chain ? &u : o->acc);
    for (k = 0; k < o->nr_acc; k++)
        o->acc[k] = slp_loop_carried(l, k);
    for (k = 0; k < 2; k++)
        if (d[k]->op == SLP_OP_SEL && _width(o, d[k]) == 1)
            o->f[d[k]->fl] = d[k]->fl ? slp_lt(p, o->s[0], o->s[1]) : slp_lt(p, o->k[0], o->k[1]);
    if (chain)
    {
        u = slp_loop_carried(l, 0);
        for (k = 0; k < CHAIN; k++)
            u = _link(o, p, d[0], u);
    }
    else
        for (k = 0; k < n[0] + n[1]; k++)
        {
            int j = ((slong) (done[0] + 1) * n[1] > (slong) (done[1] + 1) * n[0]);

            if (done[j] == n[j])
                j = 1 - j;
            _put(o, p, d[j]);
            done[j]++;
        }
    slp_loop_end(p, l, chain ? &u : o->acc, chain ? &u : o->acc);
    for (k = 0; k < o->nr_acc; k++)
        slp_store(p, o->b, o->i, (int32_t) (600 + 16 * k), o->acc[k]);
    if (chain && p->vals[u].type == SLP_MAIN)
        slp_store(p, o->b, o->i, 512, u);
    else if (chain)
        slp_store(p, o->z, o->i, 1000, u);
    FLINT_ASSERT(slp_verify(NULL, p) == SLP_SUCCESS);

    status = _compile(o, f, p);
    slp_clear(p);
    return status;
}

/* The seconds that n iterations of f take. */
static double
_seconds(const loop_struct * o, const slp_code_t f, int64_t n)
{
    void * args[6];
    double t;

    args[0] = o->mem;
    args[1] = o->mem + MEM;
    args[2] = o->mem + 2 * MEM;
    args[3] = &n;
    args[4] = o->mem + 3 * MEM;
    args[5] = o->mem + 4 * MEM;
    t = _now();
    ((void (*)(void *, void **)) f->boxed)(NULL, args);
    return _now() - t;
}

/* The least of the seconds that n iterations of f take, of a few times. */
static double
_least(const loop_struct * o, const slp_code_t f, int64_t n, int times)
{
    double t = 1e30;

    for (; times > 0; times--)
    {
        double s = _seconds(o, f, n);

        t = FLINT_MIN(t, s);
    }
    return t;
}

/* The iterations of f that take some TIME seconds, which is much more than
 * reading the time does, and mostly less than until something interrupts. */
#define TIME 1e-5

static int64_t
_count(const loop_struct * o, const slp_code_t f)
{
    int64_t n = 16;

    while (n < (INT64_C(1) << 30) && _least(o, f, n, 3) < TIME)
        n *= 2;
    return n;
}

/* The cycles of an iteration of f: the first quartile of some times of f (as
 * most that goes wrong takes time), each over that of the clock just before
 * and after it, as the frequency may change at any time.  Where the middle
 * half of them do not agree, as something else ran, all are taken again, a few
 * times, and those that agree best kept. */
#define TIMES 16

static double
_ratio(const loop_struct * o, const slp_code_t f)
{
    int64_t n = _count(o, f);
    double r = 0, spread = 1e30;
    int k, j, tries;

    for (tries = 0; tries < 5 && spread > 0.02; tries++)
    {
        double s[TIMES], c = _seconds(o, o->clock, o->nr_clock), e;

        for (k = 0; k < TIMES; k++)
        {
            double t = _seconds(o, f, n), c1 = _seconds(o, o->clock, o->nr_clock);

            t = 2 * t / (c + c1);
            c = c1;
            for (j = k; j > 0 && s[j - 1] > t; j--)
                s[j] = s[j - 1];
            s[j] = t;
        }
        e = s[3 * TIMES / 4] / s[TIMES / 4] - 1;
        if (e < spread)
        {
            spread = e;
            r = s[TIMES / 4] * CHAIN * (double) o->nr_clock / (double) n;
        }
    }
    return r;
}

/* Lets the processor rest for a second, and then speed up again.  Not on
 * Apple's, which let a thread go on on a slow core after that. */
static void
_rest(const loop_struct * o)
{
    double s;

#if defined(_WIN32)
    Sleep(1000);
#elif !defined(__APPLE__)
    struct timespec t = { 1, 0 };

    nanosleep(&t, NULL);
#endif
    s = _now();
    while (_now() - s < 0.05)
        (void) _seconds(o, o->clock, 1000);
}

/* How far the mix may be from its time at full speed.  (Apple's change their
 * frequency so often that times are off by some percent; the slow cores take a
 * third longer.  A Xeon takes 4% longer at times, which no rest changes.) */
#if defined(__APPLE__)
# define SLOWER 0.15
#else
# define SLOWER 0.06
#endif

/* The cycles of an iteration of f at full speed.  The clock alone does not
 * show whether it is: after half a second of work a Zen 4 raises its frequency,
 * and then starts as few as half as many ops on floats a cycle, until it had
 * some rest.  So the mix is timed after f, and if it took longer than it
 * should, f is timed again after a rest. */
static double
_cycles(loop_struct * o, const slp_code_t f)
{
    while (1)
    {
        double r = _ratio(o, f), s = _ratio(o, o->mixed);

        if (s < (1 - SLOWER) * o->full)
        {
            /* what was taken for full speed was not */
            o->full = s;
            o->steady = 0;
        }
        if (s < (1 + SLOWER) * o->full)
            return r;
        if (o->nr_rests == 0)
        {
            o->steady = 0;
            return r;
        }
        o->nr_rests--;
        _rest(o);
    }
}

/* Sets t to the cycles of n[0] times op d[0] and n[1] times op d[1], as those
 * of a loop of twice as many less those of one of these, so that what the
 * loop takes does not count, and nr to their instructions.  *most becomes the
 * instructions a cycle of the longer loop, if those are more. */
static int
_mix(double * t, int * nr, double * most, loop_struct * o, const _op_struct * const * d, const int * n)
{
    slp_code_t f[2];
    double s[2];
    int k, status = SLP_SUCCESS, m[2] = { 0, 0 };

    slp_code_init(f[0]);
    slp_code_init(f[1]);
    *nr = 0;
    for (k = 0; k < 2 && status == SLP_SUCCESS; k++)
    {
        m[0] += n[0];
        m[1] += n[1];
        status = _make(o, f[k], d, m, 0);
        *nr = (int) o->nr - *nr;
    }
    if (status == SLP_SUCCESS)
    {
        /* (the longer takes about twice as long, but if something else ran,
           or the thread moved to another core) */
        k = 0;
        do
        {
            s[0] = _cycles(o, f[0]);
            s[1] = _cycles(o, f[1]);
        }
        while (s[1] < 1.25 * s[0] && ++k < 4);
        *t = (k < 4) ? s[1] - s[0] : s[1] / 2;
        /* (the longer loop has the instructions twice) */
        *most = FLINT_MAX(*most, 2 * *nr / s[1]);
    }
    slp_code_clear(f[0]);
    slp_code_clear(f[1]);
    return status;
}

/* Sets t to the cycles of a chain of op d[0]. */
static int
_chain(double * t, loop_struct * o, const _op_struct * const * d)
{
    static const int n[2] = { 0, 0 };
    slp_code_t f;
    int status;

    slp_code_init(f);
    status = _make(o, f, d, n, 1);
    if (status == SLP_SUCCESS)
        *t = _cycles(o, f);
    slp_code_clear(f);
    return status;
}

/* Units *********************************************************************/

/* Two ops timed together. */
typedef struct
{
    uint8_t n[2];               /* how many of each */
    double nr;                  /* instructions, */
    double t;                   /* cycles */
}
pair_struct;

/* What was measured of an op. */
typedef struct
{
    int ok;                     /* whether it could be */
    int nr;                     /* instructions */
    double time;                /* cycles of its units, */
    double latency;
    int nr_unit;                /* how many those are, for ops of one */
    int use;                    /* instruction, and the cycles in one */
    uint32_t units;             /* the set chosen */
}
found_struct;

/* Sets the units of an op of one instruction, and its cycles in one, by its time. */
static void
_set_use(found_struct * r)
{
    double t = r->time, one = floor(t + 0.5), two = floor(2 * t + 0.5) / 2;

    r->nr_unit = (int) FLINT_MAX(1, FLINT_MIN(1 / t, MAX_UNITS) + 0.5);
    r->use = (int) FLINT_MAX(1, one);
    if (t > 1 && fabs(one - t) > fabs(two - t) + 0.1 * t)
    {
        r->nr_unit = 2;
        r->use = (int) (2 * two);
    }
}

/* The number of units in a set. */
static int
_nr_units(uint32_t u)
{
    int n = 0;

    for (; u != 0; u &= u - 1)
        n++;
    return n;
}

/* The cycles for ops that take a cycles of any of m units, and others that
 * take b cycles of any of n, j units being in both sets, if it takes c to
 * issue them. */
static double
_together(double a, int m, double b, int n, int j, double c)
{
    double t = FLINT_MAX(a / m, b / n);

    t = FLINT_MAX(t, (a + b) / (m + n - j));
    return FLINT_MAX(t, c);
}

/* The units that ops x and y, of one instruction each, share, for which the
 * cycles they would take together are nearest to those that they do.  Where
 * that is all the same, as the machine cannot issue more, the fewest. */
static int
_shared(const found_struct * x, const found_struct * y, const pair_struct * q, int issue)
{
    double a = (double) q->n[0] * x->use, b = (double) q->n[1] * y->use, best = 1e30;
    int j, r = 0;

    for (j = 0; j <= FLINT_MIN(x->nr_unit, y->nr_unit); j++)
    {
        double t = fabs(_together(a, x->nr_unit, b, y->nr_unit, j, q->nr / issue) - q->t);

        if (t < best - 1e-6)
        {
            best = t;
            r = j;
        }
    }
    return r;
}

/* Whether ops x and y, of as many units, take together what they do one after
 * the other, and that is not for the machine to issue them.  Then these are
 * the same units, whatever other pairs say (as an op may get in the way of
 * others by more than its units: a Zen 4 has the third operand of some FMAs
 * read by the units of additions). */
static int
_same_units(const found_struct * x, const found_struct * y, const pair_struct * q, int issue)
{
    double t = (double) (q->n[0] * x->use + q->n[1] * y->use) / x->nr_unit;

    return x->nr_unit == y->nr_unit && q->t > 0.95 * t && t > 1.2 * q->nr / issue;
}

typedef struct
{
    uint32_t group[33];         /* units that the sets so far do not tell
                                   apart, the last those of none */
    int nr_group;
    const uint32_t * set;       /* the sets so far, */
    const int * share;          /* and how many units to share with each */
    int nr;
    uint32_t best;
    int error;
}
search_struct;

/* Tries for a set all ways to add n units to u from groups g on. */
static void
_search(search_struct * s, int g, int n, uint32_t u)
{
    uint32_t left;
    int k, e = 0;

    if (n == 0)
    {
        for (k = 0; k < s->nr; k++)
        {
            int d = _nr_units(u & s->set[k]) - s->share[k];

            e += d * d;
        }
        if (e < s->error)
        {
            s->error = e;
            s->best = u;
        }
        return;
    }
    if (g == s->nr_group)
        return;

    _search(s, g + 1, n, u);
    for (left = s->group[g]; left != 0 && n > 0; n--)
    {
        u |= left & -left;
        left &= left - 1;
        _search(s, g + 1, n - 1, u);
    }
}

/* A set of n units sharing share[k] with set[k], for all k < nr, as nearly as
 * there is one. */
static uint32_t
_choose(const uint32_t * set, const int * share, int nr, int n)
{
    search_struct s;
    uint32_t all = 0;
    int k, j;

    s.set = set;
    s.share = share;
    s.nr = nr;
    s.nr_group = 0;
    s.best = 0;
    s.error = INT_MAX;
    for (k = 0; k < nr; k++)
        all |= set[k];
    for (k = 0; k < 32; k++)
    {
        uint32_t b = UINT32_C(1) << k;

        if (!(all & b))
            continue;
        /* with the first unit in the same sets, or alone */
        for (j = 0; j < s.nr_group; j++)
        {
            uint32_t c = s.group[j] & -s.group[j];
            int i;

            for (i = 0; i < nr && !(set[i] & b) == !(set[i] & c); i++)
                ;
            if (i == nr)
                break;
        }
        if (j == s.nr_group)
            s.group[s.nr_group++] = 0;
        s.group[j] |= b;
    }
    if (~all != 0)
        s.group[s.nr_group++] = ~all;
    _search(&s, 0, n, 0);
    return s.best;
}

/* The routine ***************************************************************/

/* Measures op k of _ops alone: its instructions, time and latency. */
static int
_alone(found_struct * r, double * most, loop_struct * o, int k)
{
    const _op_struct * d[2];
    int n[2] = { 48, 0 }, j, nr;
    double t;

    d[0] = d[1] = _ops + k;
    r[k].ok = 0;
    if ((_ops[k].vec >= 2 && o->w == 1) || (_ops[k].vec == 3 && !_on_vectors(o, _ops[k].op)))
        return SLP_SUCCESS;
    j = _mix(&t, &nr, most, o, d, n);
    if (j != SLP_SUCCESS)
        return j;
    r[k].ok = 1;
    r[k].nr = (int) FLINT_MAX(1, (nr + n[0] / 2) / n[0] - ((_ops[k].fl == 3 && _ops[k].op == SLP_OP_MULFULL) ? SUMS : 0));
    r[k].time = t / n[0];

    r[k].latency = 1;
    if (_ops[k].op == SLP_OP_STORE || _ops[k].op == SLP_OP_STORE_IF)
        return SLP_SUCCESS;
    j = _chain(&t, o, d);
    r[k].latency = t / CHAIN;
    return j;
}

/* The latency of op of _ops, on what fl says, measured before. */
static double
_known(const found_struct * r, int op, int fl)
{
    r += _find(op, fl) - _ops;
    return r->ok ? r->latency : 0;
}

/* Takes away from the latency of op k that of what else its chain has. */
static void
_latency(found_struct * r, int k)
{
    double t = r[k].latency;
    int fl = _ops[k].fl;

    switch (_ops[k].op)
    {
        case SLP_OP_REM: t -= 1; break;
        case SLP_OP_SQRT: t -= _known(r, SLP_OP_MUL, 1); break;
        case SLP_OP_EQ:
        case SLP_OP_LT: t -= _known(r, SLP_OP_SEL, fl); break;
        case SLP_OP_BITS: t -= _known(r, SLP_OP_SEL, fl);
            /* fall through */
        case SLP_OP_LOAD: case SLP_OP_LOAD_IF:
            /* (and the shift) */
            t -= _ops[k].word ? _known(r, SLP_OP_MUL_2EXP, 0) : 0;
            t -= (fl == 2) ? _known(r, SLP_OP_EXTRACT, 2) : fl ? _known(r, SLP_OP_GET_BITS, 0) : 0;
            break;
        /* (there and back) */
        case SLP_OP_BROADCAST: case SLP_OP_EXTRACT:
        case SLP_OP_FROM_WORD: case SLP_OP_TO_WORD:
        case SLP_OP_GET_BITS: case SLP_OP_SET_BITS:
        case SLP_OP_GET_Z64: case SLP_OP_SET_Z64: t /= 2; break;
        default: break;
    }
    r[k].latency = FLINT_MAX(t, 0);
}

/* The time that two ops are to take, each in units of its own, and how many
 * of each that is. */
static void
_balance(int * n, const found_struct * x, const found_struct * y)
{
    double m = FLINT_MAX(x->time, y->time), c;

    /* (as many times that as there is room for) */
    c = m * (x->nr / x->time + y->nr / y->time);
    if (c < 64)
        m *= floor(64 / c);
    n[0] = (int) FLINT_MAX(1, FLINT_MIN(floor(m / x->time + 0.5), MAX_BODY / 4));
    n[1] = (int) FLINT_MAX(1, FLINT_MIN(floor(m / y->time + 0.5), MAX_BODY / 4));
}

/* Sets the units of all ops, and *issue, by the times of pairs, and the most
 * instructions a cycle seen before; or if done, only of those on MAIN, as
 * those of words are set. */
static int
_units(found_struct * r, int * issue, double most, loop_struct * o, int done)
{
    pair_struct * q = flint_malloc(NR_OPS * NR_OPS * sizeof(pair_struct));
    uint32_t set[NR_OPS], bit[32], old = 0;
    int share[NR_OPS], n[2], j, k, i, nr, status = SLP_SUCCESS;

    for (k = 0; k < NR_OPS && status == SLP_SUCCESS; k++)
        for (j = 0; j < k && status == SLP_SUCCESS; j++)
        {
            pair_struct * u = q + k * NR_OPS + j;
            const _op_struct * d[2];

            if (!r[k].ok || !r[j].ok || (r[k].nr > 1 && r[j].nr > 1) || (done && !_ops[k].fl && !_ops[j].fl))
                continue;
            d[0] = _ops + k;
            d[1] = _ops + j;
            _balance(n, r + k, r + j);
            u->n[0] = (uint8_t) n[0];
            u->n[1] = (uint8_t) n[1];
            status = _mix(&u->t, &i, &most, o, d, n);
            u->nr = i;
        }
    *issue = (int) (most + 0.5);

    /* the ops of one instruction */
    for (k = 0; k < NR_OPS && status == SLP_SUCCESS; k++)
    {
        if (!r[k].ok || r[k].nr > 1 || (done && !_ops[k].fl))
            continue;
        for (j = nr = 0; j < k; j++)
            if (r[j].ok && r[j].nr == 1)
            {
                if (_same_units(r + k, r + j, q + k * NR_OPS + j, *issue))
                    break;
                set[nr] = r[j].units;
                share[nr++] = _shared(r + k, r + j, q + k * NR_OPS + j, *issue);
            }
        r[k].units = (j < k) ? r[j].units : _choose(set, share, nr, r[k].nr_unit);
    }

    /* the others: the set, of those there are, by which the times with each
       of these are explained best */
    for (k = 0; k < NR_OPS && status == SLP_SUCCESS; k++)
    {
        double best = 1e30;

        if (!r[k].ok || r[k].nr == 1 || (done && !_ops[k].fl))
            continue;
        for (j = 0; j < NR_OPS; j++)
        {
            double e = 0;

            if (!r[j].ok || r[j].nr > 1)
                continue;
            for (i = 0; i < NR_OPS; i++)
                if (r[i].ok && r[i].nr == 1)
                {
                    const pair_struct * u = q + FLINT_MAX(i, k) * NR_OPS + FLINT_MIN(i, k);
                    double s = _together(u->n[i > k] * r[k].time * r[j].nr_unit, r[j].nr_unit,
                            (double) u->n[i < k] * r[i].use, r[i].nr_unit,
                            _nr_units(r[i].units & r[j].units), u->nr / *issue);

                    s = (s - u->t) / u->t;
                    e += s * s;
                }
            if (e < best - 1e-6)
            {
                best = e;
                r[k].units = r[j].units;
            }
        }
        r[k].use = (int) FLINT_MAX(1, r[k].time * _nr_units(r[k].units) + 0.5);
    }

    /* (that of MULFULL is with sums, by other units) */
    k = (int) (_find(SLP_OP_MULFULL, 3) - _ops);
    if (r[k].ok && status == SLP_SUCCESS)
    {
        r[k].units = r[_find(SLP_OP_MUL, 0) - _ops].units;
        r[k].use = (int) FLINT_MAX(1, r[k].time * _nr_units(r[k].units) + 0.5);
    }

    /* the units by the order in which ops need them */
    for (k = nr = 0; k < NR_OPS && !done; k++)
        for (; (old & r[k].units) != r[k].units; nr++)
        {
            bit[nr] = (r[k].units & ~old) & -(r[k].units & ~old);
            old |= bit[nr];
        }
    for (k = 0; k < NR_OPS && !done; k++)
    {
        uint32_t s = 0;

        for (j = 0; j < nr; j++)
            if (r[k].units & bit[j])
                s |= UINT32_C(1) << j;
        r[k].units = s;
    }

    flint_free(q);
    return status;
}

static int
_byte(double x)
{
    return (int) FLINT_MIN(x + 0.5, 255);
}

/* Measures over floats of fl bits, or limbs of so many if fl is 0.  If first is not
 * NULL, it is what was found for doubles, and r begins with a copy of it: then
 * words are as there, and so are the units of floats. */
static int
_ring(slp_measure_struct * m, loop_struct * o, int fl, int limb, const found_struct * first, found_struct * r)
{
    gr_ctx_t ctx;
    int n[2] = { 0, 0 }, k, j, col = (fl == 32) ? 1 : 2, issue = 0, sz = fl + limb, status = SLP_SUCCESS;
    const _op_struct * d[2] = { _ops, _ops };
    /* (additions and products of floats) */
    const _op_struct * e2[2] = { _find(SLP_OP_ADD, fl ? 1 : 2), _find(SLP_OP_MUL, fl ? 1 : 2) };
    int next[CYCLE], n2[2] = { 32, 32 };
    uint32_t x = 1;
    double most = 1;

    if (limb == 64)
        gr_ctx_init_limb(ctx);
    else if (limb == 32)
        gr_ctx_init_uint(ctx, 32);
    else if (fl == 32)
        gr_ctx_init_ffloat(ctx);
    else
        GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
    o->ctx = ctx;
    o->w = (m->lanes == 1) ? 1 : m->lanes * 64 / sz;

    /* the arrays: zeros, and values whose products and quotients stay
       near 1 */
    memset(o->mem, 0, 5 * MEM);
    for (k = 0; k < 48; k++)
    {
        static const double v[3] = { 1.6180339887498949, 1.0000000000000002, 0.57721566490153286 };

        if (sz == 32) ((float *) o->mem)[256 + k] = (float) v[k / 16] + (k / 16 == 1) * 1e-7f;
        else ((double *) o->mem)[256 + k] = v[k / 16];
    }
    ((int64_t *) (o->mem + 2 * MEM))[512] = INT64_C(1234567890123);
    ((int64_t *) (o->mem + 2 * MEM))[513] = 1234567;

    /* the cycles that loads follow, in words of z, and in floats of a from 512
       on, whose bits are such words (for each lane 0, or of limbs for all) */
    for (k = 0; k < CYCLE; k++)
        next[k] = k;
    for (k = CYCLE - 1; k > 0; k--)
    {
        x = 69069 * x + 1;
        j = (int) ((x >> 16) % (uint32_t) k);
        FLINT_SWAP(int, next[k], next[j]);
    }
    for (k = 0; k < CYCLE; k++)
    {
        ((int64_t *) (o->mem + 2 * MEM))[k] = next[k];
        if (sz == 32)
            for (j = 0; j < (fl ? 1 : o->w); j++)
                ((uint32_t *) o->mem)[512 + o->w * k + j] = (uint32_t) (o->w * next[k]);
        else
            for (j = 0; j < (fl ? 1 : o->w); j++)
                ((uint64_t *) o->mem)[512 + o->w * k + j] = (uint64_t) (o->w * next[k]);
        for (j = 0; j < (1 << NARROW_SHIFT); j++)
        {
            ((uint16_t *) (o->mem + 3 * MEM))[NARROW_AT + (k << NARROW_SHIFT) + j] = (uint16_t) next[k];
            ((uint8_t *) (o->mem + 4 * MEM))[NARROW_AT + (k << NARROW_SHIFT) + j] = (uint8_t) next[k];
        }
    }

    status = _make(o, o->clock, d, n, 1);
    if (status == SLP_SUCCESS)
        status = _make(o, o->mixed, e2, n2, 0);
    if (status == SLP_SUCCESS)
    {
        double s;

        if (o->nr_rests > 0)
            _rest(o);
        o->nr_clock = _count(o, o->clock);
        s = _least(o, o->clock, o->nr_clock, 10);
        m->ghz = 1e-9 * CHAIN * (double) o->nr_clock / s;
        o->full = _ratio(o, o->mixed);
    }

    for (k = 0; k < NR_OPS && status == SLP_SUCCESS; k++)
        if (!_in_ring(_ops + k, fl, limb))
            r[k].ok = 0;
        /* (of limbs of 64 bits only what the target has on vectors, and products of
           halves if it tells them from others) */
        else if (limb == 64 && _ops[k].fl == 2 && (_width(o, _ops + k) == 1
                    || (_ops[k].word && m->mach.half.nr == 0)))
            r[k].ok = 0;
        else if (first == NULL || _ops[k].fl)
        {
            status = _alone(r, &most, o, k);
            if (r[k].ok)
                _set_use(r + k);
        }
    for (k = 0; k < NR_OPS; k++)
        if (r[k].ok && (first == NULL || _ops[k].fl))
            _latency(r, k);

    if (status == SLP_SUCCESS && (first == NULL || fl == 0))
    {
        status = _units(r, &issue, most, o, first != NULL);
        m->mach.issue = (uint8_t) FLINT_MAX(issue, m->mach.issue * (first != NULL));
    }

    for (k = 0; k < NR_OPS && status == SLP_SUCCESS; k++)
        if (r[k].ok && (first == NULL || _ops[k].fl))
        {
            int c = (_ops[k].fl == 3) ? 0 : (limb == 64) ? 4 : (fl == 0) ? 3 : _ops[k].fl ? col : 0;
            slp_op_cost_struct * e = (_ops[k].fl == 3) ? m->cost[_ops[k].op] : (limb == 64) ? m->limb64 + _ops[k].op : (fl == 0) ? m->limb + _ops[k].op
                : m->cost[_ops[k].op] + c;

            if (first != NULL && fl != 0)
            {
                r[k].units = first[k].units;
                r[k].use = (int) FLINT_MAX(1, r[k].time * _nr_units(r[k].units) + 0.5);
            }
            if (_ops[k].word == 32)
            {
                e = &m->half;
                m->half_time = r[k].time;
                m->half_latency = r[k].latency;
            }
            else if (_ops[k].word)
            {
                int i = _slp_narrow_op((slp_op_t) _ops[k].op);

                e = m->narrow[i] + (_ops[k].word == 8);
                m->narrow_time[i][_ops[k].word == 8] = r[k].time;
                m->narrow_latency[i][_ops[k].word == 8] = r[k].latency;
            }
            else
            {
                m->time[_ops[k].op][c] = r[k].time;
                m->latency[_ops[k].op][c] = r[k].latency;
            }
            e->nr = (uint8_t) FLINT_MIN(r[k].nr, 255);
            e->use = (uint8_t) FLINT_MIN(r[k].use, 255);
            e->latency = (uint8_t) FLINT_MAX(1, _byte(r[k].latency));
            e->units = r[k].units;
        }
    for (j = 0; j < (int) (sizeof(_same_limb) / sizeof(_same_limb[0])) && fl == 0; j++)
    {
        slp_op_cost_struct * e = (limb == 64) ? m->limb64 : m->limb;
        int c = (limb == 64) ? 4 : 3;

        if (limb == 64 && _same_limb[j].op == SLP_OP_SQR)
            continue;
        e[_same_limb[j].op] = e[_same_limb[j].as];
        m->time[_same_limb[j].op][c] = m->time[_same_limb[j].as][c];
        m->latency[_same_limb[j].op][c] = m->latency[_same_limb[j].as][c];
    }
    for (j = 0; j < (int) (sizeof(_same_word) / sizeof(_same_word[0])) && limb == 64; j++)
    {
        int op = _same_word[j].op, as = _same_word[j].as;

        /* (one instruction makes both halves, as mulx, or each its own, as a MUL) */
        if (op == SLP_OP_MULHI && m->cost[as][0].nr > 1 && o->t->arch != SLP_ARCH_X86_64)
            as = SLP_OP_MUL;
        m->cost[op][0] = m->cost[as][0];
        m->time[op][0] = m->time[as][0];
        m->latency[op][0] = m->latency[as][0];
    }
    for (j = 0; j < (int) (sizeof(_same) / sizeof(_same[0])) && fl != 0; j++)
        for (k = (first == NULL) ? 0 : col; k <= col; k++)
        {
            m->cost[_same[j].op][k] = m->cost[_same[j].as][k];
            m->time[_same[j].op][k] = m->time[_same[j].as][k];
            m->latency[_same[j].op][k] = m->latency[_same[j].as][k];
        }

    gr_ctx_clear(ctx);
    return status;
}

int
_slp_measure(slp_measure_struct * m, slp_compiler_t c, const slp_target_struct * t, int vectors, int rests)
{
    const slp_backend_struct * B = _slp_backend(t->arch);
    found_struct * r;
    loop_struct o;
    char * mem;
    int k, status;

    memset(m, 0, sizeof(slp_measure_struct));
    if (B == NULL || B->isel == NULL || t->arch != c->host.arch || (t->features & ~c->host.features)
            || B->lanes(t, 64, 0, SLP_OP_BROADCAST) == 1)
        return SLP_ERR_UNSUPPORTED;

    m->lanes = vectors ? B->lanes(t, 64, 0, SLP_OP_BROADCAST) : 1;
    m->mach = *B->machine(t);
    m->mach.vcost = NULL;
    m->mach.narrow = NULL;
    m->mach.vcost64 = NULL;

    o.c = c;
    o.t = t;
    mem = flint_malloc(5 * MEM + 64);
    o.mem = mem + (64 - (uintptr_t) mem % 64) % 64;
    slp_code_init(o.clock);
    slp_code_init(o.mixed);
    r = flint_calloc(2 * NR_OPS, sizeof(found_struct));

    /* (again if full speed was faster than it seemed at first) */
    o.nr_rests = rests;
    for (k = 0; k < 3; k++)
    {
        o.steady = 1;
        status = _ring(m, &o, 64, 0, NULL, r);
        if (status != SLP_SUCCESS)
            break;
        if (!o.steady && o.nr_rests > 0 && k < 2)
            continue;
        memcpy(r + NR_OPS, r, NR_OPS * sizeof(found_struct));
        status = _ring(m, &o, 32, 0, r, r + NR_OPS);
        if (status == SLP_SUCCESS && m->lanes > 1 && B->lanes(t, 0, 32, SLP_OP_BROADCAST) > 1)
        {
            memcpy(r + NR_OPS, r, NR_OPS * sizeof(found_struct));
            status = _ring(m, &o, 0, 32, r, r + NR_OPS);
        }
        if (status == SLP_SUCCESS && m->lanes > 1 && B->lanes(t, 0, 64, SLP_OP_BROADCAST) > 1)
        {
            memcpy(r + NR_OPS, r, NR_OPS * sizeof(found_struct));
            status = _ring(m, &o, 0, 64, r, r + NR_OPS);
        }
        if (status != SLP_SUCCESS || o.steady || o.nr_rests == 0)
            break;
    }
    m->steady = o.steady;

    /* (of an op that is not there: as an addition) */
    for (k = 0; k < 3; k++)
        m->mach.rest[k] = m->cost[SLP_OP_ADD][k];
    m->mach.cost = (const slp_op_cost_struct (*)[3]) m->cost;

    slp_code_clear(o.clock);
    slp_code_clear(o.mixed);
    flint_free(mem);
    flint_free(r);
    return status;
}

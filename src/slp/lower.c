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
#include "ulong_extras.h"
#include "mpn_extras.h"
#include "nmod.h"
#include "gr.h"
#include "slp.h"
#include "jit.h"

/* Programs over Z/nZ are turned into programs over the limb ring, with the
 * same instructions but for the arithmetic of MAIN values, which are kept in
 * [0, n).  The limbs are of W = 64 or 32 bits, of which n has b; elements of
 * 32 bits may be computed with in limbs of 64, and are then zero-extended when
 * read (see slp_arg_struct).  n is known
 * here, and so chooses how products are reduced; x below is a product a b, or
 * a b + c, of values in [0, n), so x <= n^2 - n:
 *
 *  - RED_MASK, for n = 2^k: x mod 2^W, masked.
 *
 *  - RED_LEMIRE: with c = ceil(2^W / n) and e = c n - 2^W, where
 *    0 <= e < n, let x = q n + r.  Then c x = q 2^W + (r 2^W + e x) / n, so
 *    that if e x < 2^W, the last term is less than 2^W, and n times it is
 *    r 2^W + e x, of high limb r: x mod n is mulhi(c x mod 2^W, n), exactly
 *    (Lemire, Kaser and Kurz, Faster remainder by direct computation).  As
 *    e is known, the condition is checked for n itself; it always holds for
 *    n^3 < 2^W, so for n <= 2642245, or 1625 for W = 32.
 *
 *  - RED_WORD, for other n < 2^(W / 2), where x is one limb: Barrett's
 *    reduction, as NMOD_RED.
 *
 *  - RED_BOUNDED, for other n < 2^(W - 2), and for W = 32 most n < 2^31:
 *    Barrett's, of two limbs.  With B = floor(2^(W - 1 + b) / n), rho the
 *    remainder of that, x = t 2^s + l with l < 2^s, and t < 2^W, the quotient
 *    is floor(t B / 2^(W - 1 + b - s)), and what it leaves is less than
 *    n + l + t rho / 2^(W - 1 + b - s).
 *
 *    For s = b - 2, where x < 2^(b + W - 2), the last two terms are less
 *    than n / 2 each: one correction does (as NMOD_RED2_BOUNDED).  For
 *    s = b - 1, x may be twice as great, and be a product of 31 bits by 31;
 *    then the terms may come to more than n, but not to 2 n, so that two
 *    corrections do, if the remainder is less than 2^W.  As n and the most x
 *    may be are known, so is which it is (see _barrett2_ok).  So are products of
 *    63 bits by 63 for W = 64, where most n >= 2^62 do, but only vectors take it.
 *
 *  - RED_FULL, for other n: the division of Moller and Granlund, by
 *    n 2^norm, written out for W = 32 and for vectors.
 *
 * Products by a constant w have cheaper ways, for n not a power of 2:
 *
 *  - with c = ceil(w 2^W / n) and e = c n - w 2^W < n, a w mod n is
 *    mulhi(c a mod 2^W, n) if e a < 2^W for all a < n, by the argument
 *    above: always for n < 2^(W / 2);
 *
 *  - for other n < 2^(W - 1), Shoup's product.
 *
 * On vectors of limbs of 64 bits with products of 52 bits by 52 (AVX-512 IFMA), and n >
 * 2^32 of b <= 51 bits, products can be reduced in limbs of 52 bits (see _ifma_ok).
 * With s one of b - 2 and b - 1, v = floor(2^(52 + s) / n) < 2^52 and rho what that
 * leaves, let P = a b and t = floor(P / 2^s) < 2^52: the high part of the product of a
 * 2^i and b 2^j, for i + j = 52 - s.  The quotient is the high part q of t v, and
 * P + c - q n is less than n + (2^s - 1) + t rho / 2^52 + c.  It is made mod 2^52, as
 * the low parts of a b, with c added, and of q (2^52 - n).  If it is known to be at most
 * 2^52, 2 n or 4 n, that and one correction, or two, do.  For a constant w, the
 * quotient is the high part of a floor(w 2^52 / n), and a w - q n is less than 2 n.  So are
 * sums with products, below, kept as L + H 2^52: a product adds its low part to L and its
 * high one to H, which fit limbs for some 2^12 of them.  Where such a sum is less than
 * 2^(52 + s) it is reduced as a product is, with t = H 2^(52 - s) + floor(L / 2^s), else H
 * (2^52 mod n) is first, to less than 2 n, and added to L.
 *
 * a mod n for a < 2 n is by a subtraction and its borrow, or for W = 32 and for
 * vectors the least of a and a - n mod 2^W.  Where vectors have no least of two limbs
 * of 64 bits, but can select by the top bit of one, that of a - n says which it is,
 * for n < 2^63 (signs).  For n of W bits, where a may not fit a
 * limb, sums are made as a - (n - b), by its borrow.
 *
 * Sums are reduced late.  A sum with a product in it, whose one use is as a
 * term of another sum of its block, is kept as it is, in 1 to 3 limbs, or 4
 * for W = 32 (a wide value), with a bound, known here, of what it may be; the sum at the
 * end is reduced once, in the way that is cheapest for its bound.  x - y is
 * x + (m - y), for a multiple m of n not less than y may be.
 *
 * So is a value carried by a counted loop that does nothing with it but to
 * add terms (the values from it to the next one being its chain): with t
 * the most the terms of an iteration may be, it is at most n - 1 + t times
 * the trip count, or the most an ASSUME before the loop, in its block or one
 * around it, says that is by comparing it with a constant, or 2^63 - 1.  If
 * this is below 2^192, or 2^128 for W = 32, it is carried in as many limbs as it takes, and the
 * result of the loop is reduced.  For W = 32 and n < 2^31, a chain that would
 * take more than 2 limbs is instead kept below n 2^W, in 2: with a term of at
 * most n 2^W added, its high limb is less than 2 n, and is reduced.  What is carried in
 * two limbs of 64 bits is said to carry nothing out of them by an ASSUME, which lets
 * the target add to it by two chains (see unroll.c).
 *
 * Values of one limb may be left a few times n too: such a value is less than k n, for a
 * k known here (o->mult), and what it is mod n is as it should be.  This is where every use
 * takes such: a term of a sum of one limb, a factor of a product alone, or a value carried
 * by a loop that again is only used so (then less than 2 n, which its next value is
 * made).  x + y is less than (j + k) n, x - y is x + (k n - y), and what a quotient that may
 * be one too small leaves is less than 2 n, with no correction.  Where a sum may not
 * fit a limb, or a product not be reduced as those of [0, n) are, its operands are
 * first brought below 2 n or n, by subtracting multiples of n where these fit, or a
 * quotient.  So the butterflies of a transform get one correction each, not three (as
 * Harvey's), and Horner's rule none in its loop.  It takes n < 2^(W - 2), and is not done
 * where it does not leave fewer corrections in all, counted before anything is made.
 *
 * Sums of more limbs, in columns or halves too, take such terms as far as each has room: its limit L
 * is how many times what it is for values in [0, n) it may be, taking no more limbs, columns no
 * more carries, and the reduction no more instructions (or a few, after a loop).  A
 * product of values below j n and k n does for j k <= L, and another term below k n for k <= L.
 * A term too great is reduced for good where it is made in the same block, and else
 * before that.  What such a sum is reduced to may be left below 2 n or 3 n as well.
 *
 * On vectors of limbs of 64 bits that have only products of halves of them, a sum of
 * two products or more, for n < 2^62 and outside such chains, is kept in columns
 * instead: as c0 + c1 2^r + c2 2^(2 r) + ..., where r is half the bits of n, or 24 if
 * that is more.  A product of x0 + x1 2^r and y0 + y1 2^r adds x0 y0, x0 y1 + x1 y0 and
 * x1 y1 to them.  These are below 2^62, or 2^63 for the sum, so that carries, from bit r
 * of a column to the next one, are needed only every few terms, where the bound of a
 * column says so, and to make limbs of them in the end.
 *
 * On such vectors a chain with products in it is, for every n >= 2^32, a chain of
 * halves: x y = p0 + p1 2^32 + p2 2^64, where p1 is the sum of two products of halves.
 * The columns p0, p1 and p2 of an iteration are each added up, as far as the sum t is
 * sure to fit a limb, and then t is added to one sum mod 2^64, L, and t >> 32 to
 * another, H.  With less than 2^31 such t, the sum of their low halves is
 * L - H 2^32, exactly, so that nothing needs a carry in the loop.  H is left out where
 * L does not overflow.  What is subtracted is x (n - y).  If the loop is not known to
 * run seldom enough (or with products of 52 bits, some 2^12 times), it is made one of
 * blocks of 2^k iterations,
 *
 *     loop ((len - 1) >> k) + 1: with b = i << k,
 *         loop min(len - b, 2^k): with j = b + l, body at j
 *
 * with the sums reduced after each; k is at least MIN_PIECE where that leaves out an H.
 * Chains without products are such too, of one column, and those with products for n <
 * 2^32, whose p1 and p2 are 0: where what they add up may not fit a limb, L for blocks of
 * 2^12 iterations or more, or else L and H, take less than two limbs with a carry.
 *
 * For 2^32 < n < 2^50, not a power of 2, a program can be one over doubles instead
 * (_lower_doubles), for vectors: values are integers in [0, n) all the same, but
 * held as doubles.  In memory they are words, made doubles after a load and words
 * before a store (FROM_WORD and TO_WORD), and scalars given or returned are words too.
 *
 * With u = 2^-53, let h be a product a b rounded.  Then h - a b is a double, exactly, and is
 * made by an fma.  So a value is kept as h, if it has a product, and a sum l of integers that is
 * below 2^53, so exact too.  The quotient q of x = h + l is (h + l) m rounded to an integer, for m = 1 / n
 * rounded.  With the sum, m and the product rounded, that is x / n times 1 + e before, for |e| <
 * 4 u, so that |x - q n| <= n / 2 + 4 u |x|: less than n for |x| <= n^2 - n, and one
 * correction does, by its sign.  h - q n = x - q n - l is an integer, and made
 * exactly by an fma if it is below 2^53.  Where l is small enough, h alone gives q.
 *
 * Sums are reduced late here too.  The sum of two values with an h has that of one of them
 * reduced first, by its own quotient, but not corrected: it is then a term of l, of
 * absolute value less than about 3 n / 4.  The bounds of l are known, and l is taken mod n
 * where it could get too great.  A chain is a sum l alone, to which each iteration adds its
 * terms, reduced so; it is mod n after 2^k iterations, in a loop of blocks as above, where
 * k is 2 or 3 for n near 2^50.
 *
 * For n = 2^k, the ring ops need nothing reduced: values are any limbs that
 * are right mod n, masked only where they are used otherwise.
 *
 * Where the lanes of a sum of one limb, or of a chain in halves, are added up after the loop
 * (see _sum_end of widen.c), they are so before it is reduced, if that fits: then one register
 * is, and not one for each of the loop.  A loop of blocks carries only that register.
 *
 * Functions are lowered as programs are, and what they are given and return is reduced.  (Not over
 * doubles, which are for vectors.)
 *
 * Values of several lanes are lowered as scalars are, with the constants
 * broadcast.  (A loop over instances is widened before it is lowered.) */

#define RED_MASK    0
#define RED_LEMIRE  1
#define RED_WORD    2
#define RED_BOUNDED 3
#define RED_FULL    4

/* Bounds are integers of NR_BOUND words of 64 bits, below 2^192 where they
 * are used, or 2^128 for W = 32. */
#define NR_BOUND 4
#define MAX_WIDE 4

/* The most values that one of p carried by a loop is carried as: a wide value, or L
 * and H of three columns. */
#define MAX_CARRIED 6

/* Sums in halves: of loops cut into blocks of 2^k iterations, the least k to leave
 * an H out for (it saves 2 instructions an iteration, for some 60 a block), and the
 * least of all. */
#define MIN_PIECE 12
#define MIN_PIECE_ANY 6

/* More than any op here takes: the most is less than 10 instructions for
 * the terms, 4 for their sum, and 70 to reduce 4 limbs (by a reduction of a
 * limb and three of two, of 20 at most), each of at most two values and three
 * constants, that are broadcast if there are several lanes. */
#define NR_ROOM_INS 360
#define NR_ROOM_VALS 720

/* A value not reduced, of nr limbs, and at most bound; if fold, that of a
 * chain whose high limb is kept below n.  Or in nr columns, at most col[k] each. */
typedef struct
{
    ulong bound[NR_BOUND];
    ulong col[MAX_WIDE];
    slp_val limb[MAX_WIDE];
    int nr;
    int fold;
}
_wide_struct;

/* A fact learnt: the most val was known to be before it. */
typedef struct
{
    slp_val val;
    int64_t most;
}
_fact_struct;

/* A value carried by a loop that only adds to it: the most added in an
 * iteration. */
typedef struct
{
    ulong inc[NR_BOUND];
    ulong most[NR_BOUND];       /* the most it may be in all, if carried, for values
                                   that are reduced */
    ulong term;                 /* and an op adds, if fold */
    int fits;                   /* whether it does in inc */
    int fold;                   /* whether each term is at most n 2^W (W = 32) */
    int carried;                /* whether it is carried so */
}
_acc_struct;

/* A value over doubles that is not reduced: h, a product a b rounded, if has_h, and l, a
 * sum of integers, if has_l, each subtracted if sub_h or sub_l; and what h was rounded by,
 * e, if has_e (only with has_h), which the quotient does not wait for.  What l stands for is in
 * [-neg, pos], and the quotient of h by n is about f m, for the value f of q. */
typedef struct
{
    slp_val h, l, e, f;
    double m;
    ulong neg, pos;
    char has_h, sub_h, has_l, sub_l, has_e, sub_e;
}
_dbl_struct;

/* A chain in halves, or over doubles, carried as lo[0].  Column k is of weight 2^(32 k). */
typedef struct
{
    /* of an iteration: */
    ulong inc[NR_BOUND];        /* the most it adds, */
    ulong most[3][2];           /* and to each column, */
    ulong nr[3];                /* in so many t */
    int products;               /* and how many products (of 52 bits: from two on they
                                   are first added up by themselves, in t52, as
                                   the sums then wait for an addition alone) */
    int fits;                   /* whether that is all right */
    int folds;                  /* how many lanes are added up before it is reduced */
    slp_val base;               /* of blocks: what is reduced of those before, or SLP_NONE */
    /* while being made: t, and the most it may be (none if 0) */
    slp_val t[3];
    ulong b[3];
    slp_val t52[2];
    /* the sums, SLP_NONE if left out */
    slp_val lo[3], hi[3];
    int has_lo[3], has_hi[3];
    ulong trip;                 /* the most iterations until it is reduced, times folds */
    ulong k;                    /* what it is made of is less than k n */
    /* over doubles: the terms of an iteration, the most they are, and what the loop leaves */
    _dbl_struct sum, left;
    ulong add;
}
_halved_struct;

/* A loop made one of blocks of 2^k iterations: the two. */
typedef struct
{
    int k;
    slp_loop outer, inner;
}
_piece_struct;

typedef struct
{
    slp_ptr q;
    slp_srcptr p;
    slp_val * map;          /* values of p -> values of q */
    uint32_t * ins;         /* instructions of p that begin blocks -> of q */
    int w;                  /* the bits W of a limb */
    int lanes;              /* of the values being made */
    ulong top;              /* 2^W - 1 */
    ulong n;
    int norm;               /* W less the bits of n */
    ulong ninv;             /* floor((2^(2 W) - 1) / (n 2^norm)) - 2^W */
    int red;                /* RED_* */
    int dbl;                /* whether values are doubles: q is over these */
    int signs;              /* whether to select by top bits */
    int ifma;               /* whether to reduce products of vectors in 52 bits */
    int radix;              /* r of the columns, or 0 if there are none */
    int halves;             /* whether to have chains in halves, */
    int piece;              /* and of at most 2^piece iterations if not 0 (to test) */
    int max_wide;           /* the most limbs of a wide value */
    ulong kmax;             /* the most k for values below k n to fit, or 0 if all
                               values of one limb are to be reduced; */
    double corr, weight;    /* and the corrections counted, each as so many */
    slp_val nv;             /* n, or SLP_NONE before its first use */
    slp_arena_ptr ar;

    /* by value of p */
    _wide_struct ** wide;   /* if it is not reduced, else NULL */
    _acc_struct ** acc;     /* of the values of a chain, else NULL */
    _halved_struct ** halved;   /* of the values of a chain in halves, and those that
                               are only terms of it, else NULL; if halves */
    _dbl_struct ** late;    /* over doubles: if it is not reduced, else NULL */
    ulong * mult;           /* it is less than mult n, if kmax is not 0, */
    uint8_t * loose;        /* and whether that may be more than n */
    ulong * limit;          /* of a sum that is not of one limb, or a term of it: how
                               many times what they are for reduced values its terms
                               may be, if kmax is not 0 */
    struct { slp_val val, map; ulong mult; } saved[3];  /* values reduced for an op alone */
    int nr_saved;
    int again;              /* whether o->loose has changed while counting */
    uint32_t * use;         /* the instruction of its last use */
    uint8_t * slot;         /* the operand it is there */
    uint8_t * nr_use;       /* its uses, 3 if more */
    uint8_t * other;        /* whether a use is not by a ring op */
    uint8_t * cols;         /* whether what it is wide in, or summed in to be
                               reduced, is columns, if radix is not 0 */
    uint8_t * gone;         /* by instruction of p: whether it is not to be made, as it adds
                               up lanes that already are; NULL over doubles */
    int64_t * most;         /* of a Z64: the most it is known to be here */

    /* by instruction of p: the one that began the block it is in */
    uint32_t * block;
    _piece_struct ** pieces;    /* by LOOP_BEGIN: if it is cut, else NULL; if halves */
    ulong * stack;          /* room for the terms of a sum; if halves */

    /* the facts that hold here, in the order learnt */
    _fact_struct * fact;
    slong nr_facts;
    slong * mark;           /* by instruction that begins a block: their
                               number there */
}
slp_lower_struct;

/* Building *******************************************************************/

/* The scalar v in o->lanes lanes. */
static slp_val
_lanes(slp_lower_struct * o, slp_val v)
{
    if (o->lanes == 1)
        return v;
    slp_fit_length(o->q, 1, 1, 0);
    return slp_broadcast(o->q, v, o->lanes);
}

static slp_val
_scalar(slp_lower_struct * o, ulong x)
{
    uint64_t c;

    FLINT_ASSERT(x <= o->top);
    if (o->dbl)
    {
        double d = (double) x;

        return slp_const_main(o->q, &d);
    }
    _slp_word_set(&c, x, o->w / 8);
    return slp_const_main(o->q, &c);
}

static slp_val
_limb(slp_lower_struct * o, ulong x)
{
    return _lanes(o, _scalar(o, x));
}

/* No carry */
static slp_val
_zero(slp_lower_struct * o)
{
    return _lanes(o, slp_const_carry(o->q, 0));
}

static slp_val
_n(slp_lower_struct * o)
{
    if (o->nv == SLP_NONE)
        o->nv = _scalar(o, o->n);
    return _lanes(o, o->nv);
}

static slp_val
_shl(slp_lower_struct * o, slp_val a, int k)
{
    return (k == 0) ? a : slp_mul_2exp(o->q, a, slp_const_z64(o->q, k));
}

static slp_val
_shr(slp_lower_struct * o, slp_val a, int k)
{
    return (k == 0) ? a : slp_div_2exp(o->q, a, slp_const_z64(o->q, k));
}

static slp_val
_mask(slp_lower_struct * o, slp_val a)
{
    return slp_and(o->q, a, _limb(o, o->n - 1));
}

/* a if the top bit of d is set, else b, for vectors of limbs of 64 bits */
static slp_val
_sel_top(slp_lower_struct * o, slp_val d, slp_val a, slp_val b)
{
    return slp_sel(o->q, slp_lt(o->q, d, _limb(o, UWORD(1) << 63)), b, a);
}

/* a - m if a >= m, or else a (with signs, for m and a - m at most 2^63) */
static slp_val
_correct_by(slp_lower_struct * o, slp_val a, slp_val m)
{
    slp_val d, borrow;

    if (o->signs && o->lanes > 1)
    {
        d = slp_sub(o->q, a, m);
        return _sel_top(o, d, a, d);
    }

    if (o->w < 64 || o->lanes > 1)
        return slp_min(o->q, a, slp_sub(o->q, a, m));

    slp_sbb(o->q, &d, &borrow, a, m, _zero(o));
    return slp_sel(o->q, borrow, a, d);
}

/* a mod n for a < 2n */
static slp_val
_correct(slp_lower_struct * o, slp_val a)
{
    return _correct_by(o, a, _n(o));
}

static slp_val
_add(slp_lower_struct * o, slp_val a, slp_val b)
{
    slp_ptr q = o->q;
    slp_val d, borrow;

    if (o->norm != 0)
        return _correct(o, slp_add(q, a, b));

    /* a + b may be 2^W or more: a - (n - b), if not negative */
    slp_sbb(q, &d, &borrow, a, slp_sub(q, _n(o), b), _zero(o));
    return slp_sel(q, borrow, slp_add(q, a, b), d);
}

static slp_val
_sub(slp_lower_struct * o, slp_val a, slp_val b)
{
    slp_ptr q = o->q;
    slp_val d, borrow;

    /* (a - b < n, or it is 2^W less something below n, and so at least n) */
    if ((o->w < 64 || o->lanes > 1) && o->norm != 0)
    {
        slp_val e;

        d = slp_sub(q, a, b);
        e = slp_add(q, d, _n(o));
        return (o->signs && o->lanes > 1) ? _sel_top(o, d, e, d) : slp_min(q, d, e);
    }

    slp_sbb(q, &d, &borrow, a, b, _zero(o));
    return slp_sel(q, borrow, slp_add(q, d, _n(o)), d);
}

static slp_val
_neg(slp_lower_struct * o, slp_val a)
{
    slp_ptr q = o->q;
    slp_val zero;

    zero = _limb(o, 0);
    return slp_sel(q, slp_eq(q, a, zero), zero, slp_sub(q, _n(o), a));
}

/* Barrett's inverse B (n is no power of 2) */
static ulong
_barrett(const slp_lower_struct * o)
{
    return (o->ninv >> 1) | (UWORD(1) << (o->w - 1));
}

/* The reductions of the head of the file: of a limb, where c as there does
 * for what it may be; of any limb, for n < 2^(W - 1); */
static slp_val
_lemire(slp_lower_struct * o, slp_val x)
{
    return slp_mulhi(o->q, slp_mul(o->q, x, _limb(o, o->top / o->n + 1)), _n(o));
}

static slp_val
_barrett1_rest(slp_lower_struct * o, slp_val x)
{
    slp_ptr q = o->q;
    slp_val t = _shr(o, slp_mulhi(q, x, _limb(o, _barrett(o))), o->w - 1 - o->norm);

    return slp_sub(q, x, slp_mul(q, t, _n(o)));
}

static slp_val
_barrett1(slp_lower_struct * o, slp_val x)
{
    return _correct(o, _barrett1_rest(o, x));
}

/* n^2 - n, the most a b + c may be */
static void
_bound_square(ulong * r, ulong n)
{
    umul_ppmm(r[1], r[0], n, n - 1);
    r[2] = r[3] = 0;
}

/* The corrections that _barrett2 takes for two limbs of at most b, setting s
 * to its shift, or 0 if it does not do for them. */
static int
_barrett2_ok(int * s, const slp_lower_struct * o, const ulong * b)
{
    ulong rho, t, e;
    int bits = o->w - o->norm, bits_b;

    if (o->norm < 1 || bits < 3)
        return 0;

    bits_b = (b[1] != 0) ? 64 + (int) FLINT_BIT_COUNT(b[1]) : (int) FLINT_BIT_COUNT(b[0]);
    *s = bits - 2;
    if (bits_b <= bits + o->w - 2)
        return 1;

    if (o->w == 64)
    {
        ulong n = o->n, e1, e0;

        /* e, of two limbs: 2^64 times the most of the last two terms, less than
           2^(63 + bits) */
        if (o->lanes == 1 || b[2] != 0 || b[3] != 0 || (b[1] >> (bits - 1)) != 0)
            return 0;
        *s = bits - 1;
        t = (b[1] << (64 - *s)) | (b[0] >> *s);
        rho = -(_barrett(o) * n);
        umul_ppmm(e1, e0, t, rho);
        e1 += (UWORD(1) << *s) - 1;
        if (e1 < n || (e1 == n && e0 == 0))
            return 1;
        /* (2^64 - n, that n more than it is less than 2^64) */
        return (e1 < -n && e1 < 2 * n) ? 2 : 0;
    }

    if ((b[0] >> (bits - 1)) > o->top)
        return 0;

    /* e: 2^32 times the most of the last two terms, less than 2^63 */
    *s = bits - 1;
    t = b[0] >> *s;
    rho = (UWORD(1) << (31 + bits)) - _barrett(o) * o->n;
    e = (((UWORD(1) << *s) - 1) << 32) + t * rho;
    if (e <= (o->n << 32))
        return 1;
    /* n more than that at most 2^32 */
    return (e <= -(o->n << 32)) ? 2 : 0;
}

/* of two limbs, with s and the corrections nr of _barrett2_ok, first without these; */
static slp_val
_barrett2_rest(slp_lower_struct * o, slp_val hi, slp_val lo, int s)
{
    slp_ptr q = o->q;
    slp_val x, t;

    /* the bits from s on, less than 2^W */
    x = slp_or(q, _shl(o, hi, o->w - s), _shr(o, lo, s));
    t = _shr(o, slp_mulhi(q, x, _limb(o, _barrett(o))), o->w - 1 - o->norm - s);
    return slp_sub(q, lo, slp_mul(q, t, _n(o)));
}

static slp_val
_barrett2(slp_lower_struct * o, slp_val hi, slp_val lo, int s, int nr)
{
    slp_ptr q = o->q;
    slp_val x = _barrett2_rest(o, hi, lo, s);

    /* (x may be n + 2^63 or more, so that the top bit does not say) */
    if (nr == 2)
        x = (o->w == 64) ? slp_min(q, x, slp_sub(q, x, _n(o))) : _correct(o, x);
    return _correct(o, x);
}

/* and 2^-norm times the remainder by 2^norm n, for hi < 2^norm n. */
static slp_val
_divide(slp_lower_struct * o, slp_val hi, slp_val lo)
{
    slp_ptr q = o->q;
    slp_val m = _limb(o, o->n << o->norm), v = _limb(o, o->ninv), t, r;

    if (o->w == 64 && o->lanes == 1)
        slp_udivrem_2by1(q, &t, &r, hi, lo, m, v);
    else
    {
        slp_val t0, carry;

        /* (its quotient t + 1 is one too great if what it leaves is more
           than t0, or else may be one too small) */
        slp_mulfull(q, &t0, &t, hi, v);
        slp_adc(q, &t0, &carry, t0, lo, _zero(o));
        slp_adc(q, &t, &carry, t, hi, carry);
        t = slp_add(q, t, _limb(o, 1));
        r = slp_sub(q, lo, slp_mul(q, t, m));
        r = slp_sel(q, slp_lt(q, t0, r), slp_add(q, r, m), r);
        r = slp_min(q, r, slp_sub(q, r, m));
    }
    return _shr(o, r, o->norm);
}

/* Sets v = floor(2^(52 + s) / n), for n > 2^s, and most to what x - q n is at most, or one
 * more, for x less than (t + 1) 2^s + c and t < 2^52; returns the corrections that takes, or
 * 0 if it may not fit 52 bits or be 4 n or more. */
static int
_ifma_fit(ulong * v, ulong * most, ulong n, int s, ulong t, ulong c)
{
    int norm = flint_clz(n);
    ulong p1, p0, rho;

    udiv_qrnnd(*v, rho, UWORD(1) << (s - 12 + norm), UWORD(0), n << norm);
    umul_ppmm(p1, p0, t, rho >> norm);
    *most = n + (UWORD(1) << s) + ((p1 << 12) | (p0 >> 52)) + c;
    if (*most > (UWORD(1) << 52) || *most > 4 * n)
        return 0;
    return (*most <= 2 * n) ? 1 : 2;
}

/* Products in 52 bits: the corrections that a b + c takes, for a, b < n and at most c
 * added, with s and v of the head of the file, or 0 if these do not do. */
static int
_ifma_ok(int * s, ulong * v, ulong n, ulong c)
{
    int bits = FLINT_BIT_COUNT(n), k, nr, best = 0;

    if (n <= UINT32_MAX || bits > 51 || (n & (n - 1)) == 0)
        return 0;

    for (k = bits - 2; k < bits; k++)
    {
        ulong p1, p0, most, q;

        /* (a 2^i and b 2^j are to be below 2^52) */
        if (2 * bits - k > 52)
            continue;
        umul_ppmm(p1, p0, n - 1, n - 1);
        nr = _ifma_fit(&q, &most, n, k, (p1 << (64 - k)) | (p0 >> k), c);
        if (nr != 0 && (best == 0 || nr < best))
        {
            best = nr;
            *s = k;
            *v = q;
        }
    }
    return best;
}

int
_slp_lower_has_ifma(ulong n)
{
    int s;
    ulong v;

    return _ifma_ok(&s, &v, n, 0) != 0;
}

/* lo - x n mod 2^52, which is less than 2 n, or if nr = 2 than 4 n, mod n; or that itself if
 * nr = 0 */
static slp_val
_ifma_rest(slp_lower_struct * o, slp_val lo, slp_val x, int nr)
{
    slp_ptr q = o->q;

    x = _slp_madd52lo(q, x, _limb(o, (UWORD(1) << 52) - o->n), lo);
    x = slp_and(q, x, _limb(o, (UWORD(1) << 52) - 1));
    if (nr == 0)
        return x;
    if (nr == 2)
        x = slp_min(q, x, slp_sub(q, x, _limb(o, 2 * o->n)));
    return slp_min(q, x, slp_sub(q, x, _n(o)));
}

/* a b + c mod n; a b if c is SLP_NONE */
static slp_val
_ifma_muladd(slp_lower_struct * o, slp_val a, slp_val b, slp_val c)
{
    slp_ptr q = o->q;
    slp_val zero, t, lo;
    int s, nr;
    ulong v;

    nr = _ifma_ok(&s, &v, o->n, (c == SLP_NONE) ? 0 : o->n - 1);
    if (nr == 0)
        return _add(o, _ifma_muladd(o, a, b, SLP_NONE), c);

    zero = _limb(o, 0);
    /* (i = j where that can be, for one shift in a square) */
    t = _shl(o, a, (52 - s) / 2);
    t = _slp_madd52hi(q, t, ((52 - s) % 2 == 0 && a == b) ? t : _shl(o, b, (53 - s) / 2), zero);
    t = _slp_madd52hi(q, t, _limb(o, v), zero);
    lo = _slp_madd52lo(q, a, b, (c == SLP_NONE) ? zero : c);
    return _ifma_rest(o, lo, t, nr);
}

/* a w + c mod n for w < n; a w if c is SLP_NONE */
static slp_val
_ifma_mul_const(slp_lower_struct * o, slp_val a, ulong w, slp_val c)
{
    slp_ptr q = o->q;
    slp_val zero = _limb(o, 0), lo, t;

    /* (n + n + n - 1 has to fit 52 bits, with c) */
    if (c != SLP_NONE && 3 * o->n > (UWORD(1) << 52))
        return _add(o, _ifma_mul_const(o, a, w, SLP_NONE), c);

    t = _slp_madd52hi(q, a, _limb(o, n_mulmod_precomp_shoup(w, o->n) >> 12), zero);
    lo = _slp_madd52lo(q, a, _limb(o, w), (c == SLP_NONE) ? zero : c);
    return _ifma_rest(o, lo, t, (c == SLP_NONE) ? 1 : 2);
}

/* x mod n, for x at most b; or if reduced = 0, something that is x mod n and at most
 * 2^52 - 1, for b >= n */
static slp_val
_ifma_word(slp_lower_struct * o, slp_val x, ulong b, int reduced)
{
    int s = FLINT_BIT_COUNT(o->n) - 2, nr;
    ulong v, most;

    if (b < o->n)
        return x;
    if (reduced && b < 2 * o->n)
        return _correct(o, x);

    nr = _ifma_fit(&v, &most, o->n, s, b >> s, 0);
    FLINT_ASSERT(nr != 0);
    return _ifma_rest(o, x, _slp_madd52hi(o->q, _shr(o, x, s), _limb(o, v), _limb(o, 0)), reduced ? nr : 0);
}

/* l + h 2^52 mod n, for l and h at most bl and bh, and the sum at most b */
static slp_val
_ifma_reduce(slp_lower_struct * o, slp_val l, ulong bl, slp_val h, ulong bh, const ulong * b)
{
    slp_ptr q = o->q;
    ulong n = o->n, m = (UWORD(1) << 52) - 1, v, most, w;
    slp_val t, u;
    int bits = FLINT_BIT_COUNT(n), k, nr, s = 0, best = 0;

    FLINT_ASSERT(b[2] == 0);
    if (bh == 0)
        return _ifma_word(o, l, bl, 1);

    /* by one quotient, if floor(x / 2^s) < 2^52 */
    for (k = bits - 2; k < bits; k++)
    {
        ulong x = (b[1] << (64 - k)) | (b[0] >> k);

        if ((b[1] >> k) != 0 || x > m)
            continue;
        nr = _ifma_fit(&v, &most, n, k, x, 0);
        if (nr != 0 && (best == 0 || nr < best))
        {
            best = nr;
            s = k;
        }
    }
    if (best != 0)
    {
        _ifma_fit(&v, &most, n, s, 0, 0);
        t = slp_add(q, _shl(o, h, 52 - s), _shr(o, l, s));
        return _ifma_rest(o, l, _slp_madd52hi(q, t, _limb(o, v), _limb(o, 0)), best);
    }

    /* or h (2^52 mod n) first, less than 2 n, for h < 2^52 */
    if (bl > UWORD_MAX - 2 * n)
    {
        h = slp_add(q, h, _shr(o, l, 52));
        bh += bl >> 52;
        l = slp_and(q, l, _limb(o, m));
        bl = m;
    }
    if (bh > m)
        h = _ifma_word(o, h, bh, 0);
    w = (UWORD(1) << 52) % n;
    t = _slp_madd52hi(q, h, _limb(o, n_mulmod_precomp_shoup(w, n) >> 12), _limb(o, 0));
    u = _slp_madd52lo(q, h, _limb(o, w), _limb(o, 0));
    u = _ifma_rest(o, u, t, 0);
    return _ifma_word(o, slp_add(q, l, u), bl + 2 * n - 1, 1);
}

/* a b + c mod n; a b if c is SLP_NONE */
static slp_val
_muladd(slp_lower_struct * o, slp_val a, slp_val b, slp_val c)
{
    slp_ptr q = o->q;
    int norm = o->norm, s, nr;
    ulong most[NR_BOUND];
    slp_val x, hi, lo;

    if (o->ifma && o->lanes > 1)
        return _ifma_muladd(o, a, b, c);
    if (o->red <= RED_WORD)
    {
        x = (c == SLP_NONE) ? slp_mul(q, a, b) : slp_fma(q, a, b, c);
        return (o->red == RED_LEMIRE) ? _lemire(o, x) : _barrett1(o, x);
    }

    /* (scalars have a division that is faster) */
    _bound_square(most, o->n);
    nr = (o->red == RED_FULL && o->lanes == 1) ? 0 : _barrett2_ok(&s, o, most);

    /* (for a division, the product times 2^norm: it is less than n 2^norm
       times 2^W) */
    if (nr == 0)
    {
        b = _shl(o, b, norm);
        if (c != SLP_NONE)
            c = _shl(o, c, norm);
    }

    slp_mulfull(q, &lo, &hi, a, b);
    if (c != SLP_NONE)
    {
        slp_val carry;

        slp_adc(q, &lo, &carry, lo, c, _zero(o));
        slp_adc(q, &hi, &carry, hi, _limb(o, 0), carry);
    }

    if (nr == 0)
        return _divide(o, hi, lo);
    return _barrett2(o, hi, lo, s, nr);
}

/* The high limb of x y, for limbs x and y. */
static ulong
_mulhi(const slp_lower_struct * o, ulong x, ulong y)
{
    return (o->w == 64) ? n_mulhi(x, y) : (x * y) >> 32;
}

/* a w mod n for w < n */
static slp_val
_mul_const(slp_lower_struct * o, slp_val a, ulong w)
{
    slp_ptr q = o->q;
    ulong n = o->n, c, e;

    if (o->ifma && o->lanes > 1)
        return _ifma_mul_const(o, a, w, SLP_NONE);
    if (o->norm != 0)
    {
        /* w 2^W = c n + r, with r < n */
        c = (o->w == 64) ? n_mulmod_precomp_shoup(w, n) : (w << 32) / n;
        e = -(c * n) & o->top;
        e = (e == 0) ? 0 : n - e;

        if (_mulhi(o, e, n - 1) == 0)
            return slp_mulhi(q, slp_mul(q, a, _limb(o, c + (e != 0))), _n(o));

        return _correct(o, slp_sub(q, slp_mul(q, a, _limb(o, w)),
                    slp_mul(q, slp_mulhi(q, a, _limb(o, c)), _n(o))));
    }

    return _muladd(o, a, _limb(o, w), SLP_NONE);
}

/* Whether _lemire does for limbs up to x. */
static int
_lemire_ok(const slp_lower_struct * o, ulong x)
{
    /* c n = 2^W + e */
    return _mulhi(o, ((o->top / o->n + 1) * o->n) & o->top, x) == 0;
}

static void
_choose(slp_lower_struct * o)
{
    ulong n = o->n, most[NR_BOUND];
    int s;

    _bound_square(most, n);
    if ((n & (n - 1)) == 0)
        o->red = RED_MASK;
    else if (n < (UWORD(1) << (o->w / 2)))
        o->red = _lemire_ok(o, n * n - n) ? RED_LEMIRE : RED_WORD;
    else
        o->red = (o->w == 64 ? o->norm >= 2 : _barrett2_ok(&s, o, most) != 0) ? RED_BOUNDED : RED_FULL;
}

/* Wide values ****************************************************************/

static void
_bound_set_ui(ulong * r, ulong x)
{
    r[0] = x;
    r[1] = r[2] = r[3] = 0;
}

/* Limb i of a bound. */
static ulong
_bound_limb(const slp_lower_struct * o, const ulong * x, int i)
{
    return (o->w == 64) ? x[i] : (x[i / 2] >> (32 * (i % 2))) & o->top;
}

/* The limbs of a bound (1 of 0). */
static int
_bound_size(const slp_lower_struct * o, const ulong * x)
{
    int n = NR_BOUND * (64 / o->w);

    while (n > 1 && _bound_limb(o, x, n - 1) == 0)
        n--;
    return n;
}

/* The least multiple of n above x: m of the head of the file for y <= x. */
static void
_bound_above(ulong * r, const ulong * x, ulong n)
{
    ulong t[NR_BOUND];

    mpn_divrem_1(t, 0, x, NR_BOUND, n);
    mpn_add_1(t, t, NR_BOUND, 1);
    mpn_mul_1(r, t, NR_BOUND, n);
}

/* Sets r to the limbs of x from i on. */
static void
_bound_shift(ulong * r, const slp_lower_struct * o, const ulong * x, int i)
{
    int k, nr = NR_BOUND * (64 / o->w);

    _bound_set_ui(r, 0);
    for (k = 0; k + i < nr; k++)
    {
        if (o->w == 64)
            r[k] = x[k + i];
        else
            r[k / 2] |= _bound_limb(o, x, k + i) << (32 * (k % 2));
    }
}

/* a mod n, for a <= b */
static slp_val
_reduce1(slp_lower_struct * o, slp_val a, ulong b)
{
    ulong n = o->n;

    if (b < n)
        return a;
    /* (always so for n >= 2^(W - 1)) */
    if (b - n < n)
        return _correct(o, a);
    return _lemire_ok(o, b) ? _lemire(o, a) : _barrett1(o, a);
}

/* The value of nr limbs a, at most b, mod n. */
static slp_val
_reduce(slp_lower_struct * o, const slp_val * a, int nr, const ulong * b)
{
    int norm = o->norm, s, nr_corr;
    slp_val hi, lo;

    if (nr == 1)
        return _reduce1(o, a[0], b[0]);

    /* the highest two first, and then what is left of them with the next */
    if (nr > 2)
    {
        slp_val t[2];
        ulong bt[NR_BOUND];

        _bound_shift(bt, o, b, nr - 2);
        t[1] = _reduce(o, a + nr - 2, 2, bt);
        for (nr -= 2; nr > 0; nr--)
        {
            t[0] = a[nr - 1];
            _bound_set_ui(bt, 0);
            /* n 2^W - 1 */
            if (o->w == 64)
            {
                bt[0] = UWORD_MAX;
                bt[1] = o->n - 1;
            }
            else
                bt[0] = (o->n << 32) - 1;
            t[1] = _reduce(o, t, 2, bt);
        }
        return t[1];
    }

    if ((nr_corr = _barrett2_ok(&s, o, b)) != 0)
        return _barrett2(o, a[1], a[0], s, nr_corr);

    hi = _reduce1(o, a[1], _bound_limb(o, b, 1));
    lo = a[0];
    if (norm != 0)
    {
        hi = slp_or(o->q, _shl(o, hi, norm), _shr(o, lo, o->w - norm));
        lo = _shl(o, lo, norm);
    }
    return _divide(o, hi, lo);
}

/* r = x + y, in the r->nr limbs that it fits in; returns what is carried out of them,
 * which is 0, or SLP_NONE if they are one */
static slp_val
_wide_add(slp_lower_struct * o, _wide_struct * r, const _wide_struct * x, const _wide_struct * y)
{
    slp_ptr q = o->q;
    slp_val carry;
    int i;

    if (r->nr == 1)
    {
        r->limb[0] = slp_add(q, x->limb[0], y->limb[0]);
        return SLP_NONE;
    }
    carry = _zero(o);

    for (i = 0; i < r->nr; i++)
    {
        slp_val a = (i < x->nr) ? x->limb[i] : _limb(o, 0);
        slp_val b = (i < y->nr) ? y->limb[i] : _limb(o, 0);

        slp_adc(q, r->limb + i, &carry, a, b, carry);
    }
    return carry;
}

/* r = m - y for the constant m, also setting the bound of r to m */
static void
_wide_negate(slp_lower_struct * o, _wide_struct * r, const _wide_struct * y)
{
    slp_ptr q = o->q;
    slp_val borrow;
    int i;

    _bound_above(r->bound, y->bound, o->n);
    r->nr = _bound_size(o, r->bound);

    if (r->nr == 1)
    {
        r->limb[0] = slp_sub(q, _limb(o, r->bound[0]), y->limb[0]);
        return;
    }
    borrow = _zero(o);

    for (i = 0; i < r->nr; i++)
    {
        slp_val b = (i < y->nr) ? y->limb[i] : _limb(o, 0);

        slp_sbb(q, r->limb + i, &borrow, _limb(o, _bound_limb(o, r->bound, i)), b, borrow);
    }
}

/* The pass *******************************************************************/

static const uint32_t *
_slots(slp_srcptr p, slp_ins_srcptr ins)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
}

/* The scalar that v of p is in every lane, if it is made by a BROADCAST, or
 * v. */
static slp_val
_same(slp_srcptr p, slp_val v)
{
    if (p->vals[v].kind == SLP_VAL_INS && p->ins[p->vals[v].aux].op == SLP_OP_BROADCAST)
        return p->ins[p->vals[v].aux].in[0];
    return v;
}

/* Whether v of p is constant, the same in all lanes. */
static int
_is_const(slp_srcptr p, slp_val v)
{
    return p->vals[_same(p, v)].kind == SLP_VAL_CONST;
}

/* What it is then, for a MAIN value. */
static ulong
_const(const slp_lower_struct * o, slp_val v)
{
    slong sz = o->p->ctx->sizeof_elem;

    return _slp_word_get(GR_ENTRY(o->p->cst, o->p->vals[_same(o->p, v)].aux, sz), sz);
}

static slp_val
_map(slp_lower_struct * o, uint32_t v)
{
    slp_val_info_srcptr info;

    if (v == SLP_NONE || o->map[v] != SLP_NONE)
        return (v == SLP_NONE) ? SLP_NONE : o->map[v];

    info = o->p->vals + v;
    FLINT_ASSERT(info->kind == SLP_VAL_CONST);

    if (info->type == SLP_Z64)
        o->map[v] = slp_const_z64(o->q, (int64_t) o->p->cst64[info->aux]);
    else if (info->type == SLP_CARRY)
        o->map[v] = slp_const_carry(o->q, (int) o->p->cst64[info->aux]);
    else
        o->map[v] = _scalar(o, _const(o, v));

    return o->map[v];
}

static void
_signature(slp_lower_struct * o)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slong k;

    for (k = 0; k < p->nr_args; k++)
    {
        slp_arg_srcptr g = p->args + k;

        if (g->is_array)
        {
            slp_arr_info_srcptr arr = p->arrs + g->idx;

            if (arr->kind == SLP_ARR_INPUT) slp_input(q, (slp_type_t) arr->type);
            else if (arr->kind == SLP_ARR_OUTPUT) slp_output(q, (slp_type_t) arr->type);
            else slp_inplace(q, (slp_type_t) arr->type);
        }
        else
            o->map[g->idx] = slp_scalar(q, (o->dbl && p->vals[g->idx].type == SLP_MAIN) ? SLP_Z64
                    : (slp_type_t) p->vals[g->idx].type);
        /* (what a function is given is reduced, in a whole limb) */
        if (o->dbl || p->func != SLP_NONE)
            continue;

        /* (in memory as they were, which may be narrower than the limbs; scalars
           of more bits have those of a limb as their low ones) */
        if (g->word != 0)
            q->args[k].word = (g->word < o->w) ? g->word : 0;
        else if (_slp_ctx_nmod(p->ctx) < o->w
                && (g->is_array ? p->arrs[g->idx].type : p->vals[g->idx].type) == SLP_MAIN)
            q->args[k].word = (uint8_t) _slp_ctx_nmod(p->ctx);
    }
    _slp_copy_perms(q, p);

    for (k = 0; k < p->nr_arrs; k++)
    {
        slp_arr_len(q, k, _map(o, p->arrs[k].len));
        if (p->arrs[k].times != SLP_NONE)
            slp_arr_times(q, k, _map(o, p->arrs[k].times));
    }
}

/* Copies instruction ix, t having room for its slots. */
static void
_copy(slp_lower_struct * o, slong ix, uint32_t * t)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slp_ins_srcptr ins = p->ins + ix;
    const uint32_t * s = _slots(p, ins);
    slong nr = slp_ins_nr_slots(ins), k;
    uint32_t * u;
    slp_ins_ptr out;

    /* (constants reserve their own space) */
    for (k = 0; k < ins->nr_in; k++)
        t[k] = _map(o, s[k]);
    for (; k < nr; k++)
        t[k] = s[k];

    /* the immediate of what goes on with a block or ends it is the index of
       the loop, or the instruction that began it */
    if (ins->op == SLP_OP_LOOP_END || ins->op == SLP_OP_SEAM)
        t[ins->nr_in] = o->map[s[ins->nr_in]];
    else if (ins->op == SLP_OP_DO_END || ins->op == SLP_OP_ELSE || ins->op == SLP_OP_FI)
        t[ins->nr_in] = o->ins[s[ins->nr_in]];

    slp_fit_length(q, 1, ins->nr_out, (nr > 4) ? nr : 0);
    out = q->ins + q->nr_ins;
    out->op = ins->op;
    out->flags = ins->flags;
    out->nr_in = ins->nr_in;
    out->nr_out = ins->nr_out;
    out->out0 = (ins->nr_out == 0) ? SLP_NONE : (uint32_t) q->nr_vals;

    u = _slp_ins_alloc_slots(q, out, nr);
    for (k = 0; k < nr; k++)
        u[k] = t[k];

    for (k = 0; k < ins->nr_out; k++)
    {
        slp_val_info_ptr info = q->vals + q->nr_vals;

        info->type = p->vals[ins->out0 + k].type;
        info->kind = SLP_VAL_INS;
        info->lanes = p->vals[ins->out0 + k].lanes;
        info->aux = q->nr_ins;
        o->map[ins->out0 + k] = q->nr_vals++;
    }

    o->ins[ix] = q->nr_ins++;
}

/* Sets w to the element 2^k, or 2^-k if inv, for a constant k; returns 0
 * if there is none. */
static int
_power_of_2(ulong * w, const slp_lower_struct * o, slp_val k, int inv)
{
    slp_srcptr p = o->p;
    gr_ctx_struct * ctx = p->ctx;
    int64_t e;
    uint64_t x;

    k = _same(p, k);
    if (p->vals[k].kind != SLP_VAL_CONST)
        return 0;

    e = (int64_t) p->cst64[p->vals[k].aux];
    if (e < 0 || e > WORD_MAX)
        return 0;

    if (gr_one(&x, ctx) != GR_SUCCESS
            || gr_mul_2exp_si(&x, &x, inv ? -(slong) e : (slong) e, ctx) != GR_SUCCESS)
        return 0;
    *w = _slp_word_get(&x, ctx->sizeof_elem);
    return 1;
}

/* Analysis *******************************************************************/

/* The begin of what an instruction ends or goes on with. */
static uint32_t
_begin(slp_srcptr p, slp_ins_srcptr ins)
{
    uint32_t b = _slots(p, ins)[ins->nr_in];

    return (ins->op == SLP_OP_LOOP_END) ? p->vals[b].aux : b;
}

/* Whether ins is a ring op on MAIN values that is lowered here. */
static int
_is_ring(slp_srcptr p, slp_ins_srcptr ins)
{
    switch (ins->op)
    {
        case SLP_OP_ADD:
        case SLP_OP_SUB:
        case SLP_OP_NEG:
        case SLP_OP_MUL:
        case SLP_OP_SQR:
        case SLP_OP_FMA:
        case SLP_OP_MUL_2EXP:
            return p->vals[ins->in[0]].type == SLP_MAIN;
        default:
            return 0;
    }
}

/* Whether v is used once, as a term of a sum in the block it is made in,
 * that instruction block began. */
static int
_is_term(const slp_lower_struct * o, slp_val v, uint32_t block)
{
    slp_ins_srcptr use;

    if (o->nr_use[v] != 1 || o->other[v] || o->block[o->use[v]] != block)
        return 0;

    use = o->p->ins + o->use[v];
    return use->op == SLP_OP_ADD || use->op == SLP_OP_SUB
        || (use->op == SLP_OP_FMA && o->slot[v] == 2);
}

/* Whether v may be left as it is made, not reduced. */
static int
_is_lazy(const slp_lower_struct * o, slp_val v, uint32_t block)
{
    return (o->red == RED_MASK) ? !o->other[v] : _is_term(o, v, block);
}

static _wide_struct *
_wide_new(slp_lower_struct * o, const ulong * bound)
{
    _wide_struct * w = _slp_arena_alloc(o->ar, sizeof(_wide_struct));

    mpn_copyi(w->bound, bound, NR_BOUND);
    w->nr = (o->red == RED_MASK) ? 1 : _bound_size(o, bound);
    w->fold = 0;
    FLINT_ASSERT(w->nr <= o->max_wide);
    return w;
}

static void
_uses(slp_lower_struct * o)
{
    slp_srcptr p = o->p;
    uint32_t block = SLP_NONE;
    slong ix, k;

    for (k = 0; k < p->nr_vals; k++)
    {
        o->nr_use[k] = 0;
        o->other[k] = 0;
        o->wide[k] = NULL;
        o->acc[k] = NULL;
        o->most[k] = INT64_MAX;
    }

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);
        int ring = _is_ring(p, ins);

        for (k = 0; k < ins->nr_in; k++)
        {
            if (s[k] == SLP_NONE)
                continue;
            o->nr_use[s[k]] = FLINT_MIN(o->nr_use[s[k]] + 1, 3);
            o->use[s[k]] = ix;
            o->slot[s[k]] = k;
            o->other[s[k]] |= !ring;
        }

        switch (ins->op)
        {
            case SLP_OP_LOOP_BEGIN:
            case SLP_OP_DO_BEGIN:
            case SLP_OP_IF:
                o->block[ix] = block;
                block = ix;
                break;
            case SLP_OP_ELSE:
                o->block[ix] = o->block[_begin(p, ins)];
                block = ix;
                break;
            case SLP_OP_LOOP_END:
            case SLP_OP_DO_END:
            case SLP_OP_FI:
                block = o->block[_begin(p, ins)];
                o->block[ix] = block;
                break;
            default:
                o->block[ix] = block;
        }
    }
}

/* Whether v of p is one value in all lanes, 0. */
static int
_is_zeros(const slp_lower_struct * o, slp_val v)
{
    slp_srcptr p = o->p;

    if (p->vals[v].kind != SLP_VAL_INS || p->ins[p->vals[v].aux].op != SLP_OP_BROADCAST)
        return 0;
    v = p->ins[p->vals[v].aux].in[0];
    return p->vals[v].type == SLP_MAIN && _is_const(p, v) && _const(o, v) == 0;
}

/* The value that is the sum of all of the lanes of v, or the last of these: where the only
 * uses of v are its two halves, by PERMs, that are only added to each other, and so on for
 * their sum, all in the block that v is made in, by instruction ix; or v.  If gone, these
 * instructions are marked, as not to be made. */
static slp_val
_folded(slp_lower_struct * o, slp_val v, slong ix, int gone)
{
    slp_srcptr p = o->p;
    uint32_t block = o->block[ix];
    slong k, j, at[2];

    for ( ; ; )
    {
        int w = p->vals[v].lanes / 2, nr = 0, seen = 0;
        slp_ins_srcptr add;

        if (w == 0 || 2 * w != p->vals[v].lanes || o->nr_use[v] != 2 || o->block[o->use[v]] != block)
            return v;
        for (k = ix + 1; k <= (slong) o->use[v]; k++)
        {
            slp_ins_srcptr ins = p->ins + k;
            const uint8_t * lane;

            if (ins->op != SLP_OP_PERM || ins->in[0] != v)
                continue;
            if (p->vals[ins->out0].lanes != w || o->nr_use[ins->out0] != 1)
                return v;
            lane = p->perm + ins->in[1];
            for (j = 1; j < w; j++)
                if (lane[j] != lane[0] + j)
                    return v;
            if (lane[0] % w != 0)
                return v;
            seen |= 1 << (lane[0] / w);
            at[nr++] = k;
        }
        if (nr != 2 || seen != 3)
            return v;
        k = o->use[p->ins[at[0]].out0];
        add = p->ins + k;
        if (add->op != SLP_OP_ADD || k != (slong) o->use[p->ins[at[1]].out0] || o->block[k] != block)
            return v;
        if (gone)
            o->gone[at[0]] = o->gone[at[1]] = o->gone[k] = 1;
        v = add->out0;
        ix = k;
    }
}

/* How many lanes of what the loop that instruction ix ends leaves as result k are added
 * up right after it, for each that is left, if it is 0 before it. */
static int
_folds(slp_lower_struct * o, slong ix, slong k)
{
    slp_srcptr p = o->p;
    slp_ins_srcptr ins = p->ins + ix;
    slp_val r = ins->out0 + k;

    if (o->gone == NULL || p->vals[r].type != SLP_MAIN || !_is_zeros(o, _slots(p, p->ins + _begin(p, ins))[1 + k]))
        return 1;
    return p->vals[r].lanes / p->vals[_folded(o, r, ix, 0)].lanes;
}

/* The next value of a chain after v, in the loop that ix begins, or
 * SLP_NONE if v is not used as the values of one are. */
static slp_val
_chain_next(const slp_lower_struct * o, slp_val v, slong ix)
{
    slp_ins_srcptr use;

    if (!_is_term(o, v, ix))
        return SLP_NONE;
    use = o->p->ins + o->use[v];
    if (use->op == SLP_OP_SUB && o->slot[v] == 1)
        return SLP_NONE;
    return use->out0;
}

/* Marks the chains of the loop that ix begins: none if it has SEAMs, as its count is then
 * that of its copies, and a SEAM is of as many values as p carries. */
static void
_find_chains(slp_lower_struct * o, slong ix)
{
    slp_srcptr p = o->p;
    slp_ins_srcptr ins = p->ins + ix;
    slong k;

    for (k = ix + 1; p->ins[k].op != SLP_OP_LOOP_END || _begin(p, p->ins + k) != (uint32_t) ix; k++)
        if (p->ins[k].op == SLP_OP_SEAM && o->block[k] == (uint32_t) ix)
            return;

    for (k = 0; k + 1 < ins->nr_out; k++)
    {
        slp_val c = ins->out0 + 1 + k, v, w;
        _acc_struct * acc;
        slp_ins_srcptr use;

        if (p->vals[c].type != SLP_MAIN)
            continue;

        for (v = c; (w = _chain_next(o, v, ix)) != SLP_NONE; v = w)
            ;

        /* up to the next value of c */
        if (v == c || o->nr_use[v] != 1 || o->slot[v] != k)
            continue;
        use = p->ins + o->use[v];
        if (use->op != SLP_OP_LOOP_END || _begin(p, use) != (uint32_t) ix)
            continue;

        acc = _slp_arena_alloc(o->ar, sizeof(_acc_struct));
        _bound_set_ui(acc->inc, 0);
        acc->fits = 1;
        acc->term = 0;
        acc->carried = 0;
        acc->fold = (o->w == 32 && o->norm >= 1);
        for (v = c; v != SLP_NONE; v = _chain_next(o, v, ix))
            o->acc[v] = acc;
    }
}

/* Learns that a <= b, or a < b if strict, for b constant. */
static void
_learn_most(slp_lower_struct * o, slp_val a, slp_val b, int strict)
{
    slp_srcptr p = o->p;
    int64_t c;

    if (p->vals[b].kind != SLP_VAL_CONST || p->vals[b].type != SLP_Z64
            || p->vals[a].kind == SLP_VAL_CONST)
        return;

    c = (int64_t) p->cst64[p->vals[b].aux];
    if (strict && c != INT64_MIN)
        c--;
    if (c >= o->most[a])
        return;

    o->fact[o->nr_facts].val = a;
    o->fact[o->nr_facts++].most = o->most[a];
    o->most[a] = c;
}

/* The most the Z64 v is known to be here, from what x is if it is x >> k; and
 * x & c is at most c >= 0.  (Loops cut into pieces run so often, see cut.c.) */
static int64_t
_most(const slp_lower_struct * o, slp_val v)
{
    slp_srcptr p = o->p;
    int64_t m = INT64_MAX;
    uint64_t sh = 0;

    for ( ; ; )
    {
        slp_val_info_srcptr info = p->vals + v;
        slp_ins_srcptr ins = p->ins + info->aux;
        uint64_t c;

        if (info->kind == SLP_VAL_CONST)
            return FLINT_MIN(m, (int64_t) p->cst64[info->aux] >> sh);
        m = FLINT_MIN(m, o->most[v] >> sh);
        if (info->kind != SLP_VAL_INS || (ins->op != SLP_OP_DIV_2EXP && ins->op != SLP_OP_AND)
                || p->vals[ins->in[1]].kind != SLP_VAL_CONST)
            return m;
        c = p->cst64[p->vals[ins->in[1]].aux];
        if (ins->op == SLP_OP_AND)
            return ((int64_t) c < 0) ? m : FLINT_MIN(m, (int64_t) c >> sh);
        if (c > 63 - sh)
            return m;
        sh += c;
        v = ins->in[0];
    }
}

/* Learns what the CARRY value v being 1 says of the most a Z64 may be. */
static void
_learn(slp_lower_struct * o, slp_val v)
{
    slp_srcptr p = o->p;
    slp_ins_srcptr ins;
    int neg = 0;

    for ( ; ; v = ins->in[0], neg = !neg)
    {
        if (p->vals[v].kind != SLP_VAL_INS)
            return;
        ins = p->ins + p->vals[v].aux;
        if (ins->op != SLP_OP_NOT)
            break;
    }

    if (ins->op == SLP_OP_LE || ins->op == SLP_OP_LT)
    {
        /* (not a <= b is b < a, and not a < b is b <= a) */
        if (neg)
            _learn_most(o, ins->in[1], ins->in[0], ins->op == SLP_OP_LE);
        else
            _learn_most(o, ins->in[0], ins->in[1], ins->op == SLP_OP_LT);
    }
    else if (ins->op == (neg ? SLP_OP_NE : SLP_OP_EQ))
    {
        _learn_most(o, ins->in[0], ins->in[1], 0);
        _learn_most(o, ins->in[1], ins->in[0], 0);
    }
}

/* Forgets all facts but the first nr. */
static void
_forget(slp_lower_struct * o, slong nr)
{
    while (o->nr_facts > nr)
    {
        o->nr_facts--;
        o->most[o->fact[o->nr_facts].val] = o->fact[o->nr_facts].most;
    }
}

/* The facts at instruction ix: those learnt in a block (or a copy, before
 * a SEAM, that may not be run) are forgotten where it ends. */
static void
_facts(slp_lower_struct * o, slong ix)
{
    slp_ins_srcptr ins = o->p->ins + ix;

    switch (ins->op)
    {
        case SLP_OP_LOOP_BEGIN:
        case SLP_OP_DO_BEGIN:
        case SLP_OP_IF:
            o->mark[ix] = o->nr_facts;
            break;
        case SLP_OP_ELSE:
            _forget(o, o->mark[_begin(o->p, ins)]);
            o->mark[ix] = o->nr_facts;
            break;
        case SLP_OP_LOOP_END:
        case SLP_OP_DO_END:
        case SLP_OP_FI:
            _forget(o, o->mark[_begin(o->p, ins)]);
            break;
        case SLP_OP_SEAM:
            _forget(o, o->mark[o->block[ix]]);
            break;
        case SLP_OP_ASSUME:
            _learn(o, ins->in[0]);
            break;
        default:
            break;
    }
}

/* Chains in halves ***********************************************************/

/* Adds t of column k to the sums, or if o->q is not being made yet (make = 0),
 * counts it. */
static void
_halved_flush(slp_lower_struct * o, _halved_struct * h, int k, int make)
{
    slp_ptr q = o->q;

    if (h->b[k] == 0)
        return;
    if (make)
    {
        h->lo[k] = slp_add(q, h->lo[k], h->t[k]);
        if (h->has_hi[k])
            h->hi[k] = slp_add(q, h->hi[k], _shr(o, h->t[k], 32));
    }
    else
    {
        add_ssaaaa(h->most[k][1], h->most[k][0], h->most[k][1], h->most[k][0], 0, h->b[k]);
        h->nr[k]++;
    }
    h->b[k] = 0;
}

/* Adds v, at most b, to column k. */
static void
_halved_add(slp_lower_struct * o, _halved_struct * h, int k, slp_val v, ulong b, int make)
{
    if (b > UWORD_MAX - h->b[k])
        _halved_flush(o, h, k, make);
    if (make && b != 0)
        h->t[k] = (h->b[k] == 0) ? v : slp_add(o->q, h->t[k], v);
    h->b[k] += b;
}

/* v of p, not wide, is less than so many times n. */
static ulong
_mult(const slp_lower_struct * o, slp_val v)
{
    return (o->kmax != 0) ? o->mult[v] : 1;
}

static slp_val _below(slp_lower_struct * o, slp_val a, ulong * k, ulong t, int make);

/* The value of q for v, or k n - v if neg, where v is to be less than k n. */
static slp_val
_halved_map(slp_lower_struct * o, slp_val v, ulong k, int neg)
{
    ulong m = _mult(o, v);
    slp_val x = _map(o, v);

    /* (seldom: see _loose_sum) */
    if (m > k)
        x = _below(o, x, &m, k, 1);
    return neg ? slp_sub(o->q, (k == 1) ? _n(o) : _limb(o, k * o->n), x) : x;
}

/* The operand v of p, less than k n, or k n - v if neg, by halves, and the most they may be;
 * returns the most it may be itself. */
static ulong
_halved_operand(slp_lower_struct * o, slp_val * x, ulong * b, slp_val v, ulong k, int neg, int make)
{
    ulong most = k * o->n - !neg;

    x[0] = x[1] = SLP_NONE;
    if (_is_const(o->p, v))
    {
        most = _const(o, v);
        if (neg && most != 0)
            most = o->n - most;
        b[0] = most & UINT32_MAX;
        b[1] = most >> 32;
        if (make)
        {
            x[0] = _limb(o, b[0]);
            x[1] = _limb(o, b[1]);
        }
        return most;
    }

    b[0] = FLINT_MIN(most, UINT32_MAX);
    b[1] = most >> 32;
    if (make && b[1] == 0)
        x[0] = _halved_map(o, v, k, neg);
    else if (make)
    {
        v = _halved_map(o, v, k, neg);
        x[0] = slp_and(o->q, v, _limb(o, UINT32_MAX));
        x[1] = _shr(o, v, 32);
    }
    return most;
}

/* A product of 52 bits by 52, x y or if neg x (n - y), for x and y of p: its operands,
 * if make, and the most it may be, its low half and its high one. */
static void
_ifma_operands(slp_lower_struct * o, slp_val * a, ulong * b, ulong * bl, ulong * bh, slp_val x, slp_val y,
        int neg, int make)
{
    ulong c[2];
    slp_val v[2];
    int k;

    if (neg && _is_const(o->p, x))
        FLINT_SWAP(slp_val, x, y);

    v[0] = x;
    v[1] = y;
    for (k = 0; k < 2; k++)
    {
        int minus = (neg && k == 1), is = _is_const(o->p, v[k]);

        c[k] = is ? _const(o, v[k]) : o->n - !minus;
        if (is && minus)
            c[k] = (c[k] == 0) ? 0 : o->n - c[k];
        if (make)
            a[k] = !minus ? _map(o, v[k]) : is ? _limb(o, c[k]) : slp_sub(o->q, _n(o), _map(o, v[k]));
    }
    _bound_set_ui(b, 0);
    umul_ppmm(b[1], b[0], c[0], c[1]);
    *bh = (b[1] << 12) | (b[0] >> 52);
    *bl = (*bh != 0) ? (UWORD(1) << 52) - 1 : b[0];
}

/* Adds x y to h, or -x y if neg, for x and y of p. */
static void
_halved_product(slp_lower_struct * o, _halved_struct * h, slp_val x, slp_val y, int neg, int make)
{
    slp_val a[2], b[2];
    ulong ab[2], bb[2], m[NR_BOUND], ma, mb;
    int i, j, twice = (x == y && !neg);

    if (o->ifma)
    {
        slp_val * s = (h->products > 1) ? h->t52 : h->lo;
        ulong bl, bh;

        _ifma_operands(o, a, m, &bl, &bh, x, y, neg, make);
        if (make)
        {
            s[0] = _slp_madd52lo(o->q, a[0], a[1], (s[0] == SLP_NONE) ? _limb(o, 0) : s[0]);
            s[1] = _slp_madd52hi(o->q, a[0], a[1], (s[1] == SLP_NONE) ? _limb(o, 0) : s[1]);
            return;
        }
        h->fits &= (mpn_add_n(h->inc, h->inc, m, NR_BOUND) == 0);
        h->products++;
        add_ssaaaa(h->most[0][1], h->most[0][0], h->most[0][1], h->most[0][0], 0, bl);
        add_ssaaaa(h->most[1][1], h->most[1][0], h->most[1][1], h->most[1][0], 0, bh);
        h->nr[0] = h->nr[1] = 1;
        return;
    }

    if (neg && _is_const(o->p, x))
        FLINT_SWAP(slp_val, x, y);

    ma = _halved_operand(o, a, ab, x, h->k, 0, make);
    if (twice)
    {
        b[0] = a[0], b[1] = a[1];
        bb[0] = ab[0], bb[1] = ab[1];
        mb = ma;
    }
    else
        mb = _halved_operand(o, b, bb, y, h->k, neg, make);

    if (!make)
    {
        _bound_set_ui(m, 0);
        umul_ppmm(m[1], m[0], ma, mb);
        h->fits &= (mpn_add_n(h->inc, h->inc, m, NR_BOUND) == 0);
        h->products++;
    }

    for (i = 0; i < 2; i++)
        for (j = twice ? i : 0; j < 2; j++)
        {
            ulong most = ab[i] * bb[j];
            slp_val v = (make && most != 0) ? slp_mul(o->q, a[i], b[j]) : SLP_NONE;

            if (most == 0)
                continue;
            if (twice && i != j && most <= UWORD_MAX / 2)
            {
                if (make)
                    v = _shl(o, v, 1);
                most *= 2;
            }
            else if (twice && i != j)
                _halved_add(o, h, i + j, v, most, make);
            _halved_add(o, h, i + j, v, most, make);
        }
}

/* Whether v is the sum of terms of its own that a chain may take instead. */
static int
_halved_opens(const slp_lower_struct * o, slp_val v)
{
    return o->wide[v] != NULL && o->p->vals[v].kind == SLP_VAL_INS && _is_ring(o->p, o->p->ins + o->p->vals[v].aux);
}

/* Adds what ins, an op of the chain h, adds to it. */
static void
_halved_terms(slp_lower_struct * o, _halved_struct * h, slp_ins_srcptr ins, int make)
{
    slp_srcptr p = o->p;
    ulong * stack = o->stack;
    slong nr = 0;
    int first = 1;

    /* (each is 2 v, or 2 v + 1 if it is subtracted) */
    for ( ; ; )
    {
        const uint32_t * s = ins->in;
        int neg = 0, k;
        slp_val v;

        if (make)
            slp_fit_length(o->q, NR_ROOM_INS, NR_ROOM_VALS, 0);

        if (!first)
        {
            if (nr == 0)
                break;
            v = (slp_val) (stack[--nr] >> 1);
            neg = (int) (stack[nr] & 1);

            /* (in the second pass, those opened in the first are marked) */
            if (make ? (o->halved[v] == NULL) : !_halved_opens(o, v))
            {
                ulong most = h->k * o->n - !neg;

                if (make)
                    v = _halved_map(o, v, h->k, neg);
                else
                    h->fits &= (mpn_add_1(h->inc, h->inc, NR_BOUND, most) == 0);
                _halved_add(o, h, 0, v, most, make);
                continue;
            }
            ins = p->ins + p->vals[v].aux;
            s = ins->in;
        }

        switch (ins->op)
        {
            case SLP_OP_ADD:
            case SLP_OP_SUB:
                for (k = 1; k >= 0; k--)
                    if (!first || o->acc[s[k]] == NULL)
                        stack[nr++] = 2 * (ulong) s[k] + (neg ^ (k == 1 && ins->op == SLP_OP_SUB));
                break;
            default:
                FLINT_ASSERT(ins->op == SLP_OP_MUL || ins->op == SLP_OP_SQR || ins->op == SLP_OP_FMA);
                _halved_product(o, h, s[0], s[(ins->op == SLP_OP_SQR) ? 0 : 1], neg, make);
                if (ins->op == SLP_OP_FMA && !first)
                    stack[nr++] = 2 * (ulong) s[2] + neg;
        }
        first = 0;
    }
}

/* The most iterations that a chain h may be summed over for the sums of low halves to
 * be right, if it has all H; or of 52 bits, for the two sums to fit limbs. */
static ulong
_halved_trip(const slp_lower_struct * o, const _halved_struct * h)
{
    ulong nr = FLINT_MAX(h->nr[0], FLINT_MAX(h->nr[1], h->nr[2]));

    if (o->ifma)
    {
        ulong lo = (UWORD_MAX - (o->n - 1)) / FLINT_MAX(h->most[0][0], 1);

        return (h->most[0][1] != 0 || h->most[1][1] != 0) ? 0
            : FLINT_MIN(lo, UWORD_MAX / FLINT_MAX(h->most[1][0], 1));
    }
    return ((UWORD(1) << 31) - 1) / FLINT_MAX(nr, 1);
}

/* Whether L of column k does not overflow in trip iterations (with room for _col_add). */
static int
_halved_low(const slp_lower_struct * o, const _halved_struct * h, int k, ulong trip)
{
    ulong hi, lo, x = (k == 0) ? o->n - 1 : 0;

    if (h->most[k][1] != 0)
        return 0;
    umul_ppmm(hi, lo, h->most[k][0], trip);
    return hi == 0 && x <= UWORD_MAX - UINT32_MAX && lo <= UWORD_MAX - UINT32_MAX - x;
}

/* Whether what the chain h adds up in trip iterations, and starts with, fits a limb. */
static int
_halved_fits(const slp_lower_struct * o, const _halved_struct * h, ulong trip)
{
    ulong b[NR_BOUND];

    return mpn_mul_1(b, h->inc, NR_BOUND, trip) == 0 && mpn_add_1(b, b, NR_BOUND, o->n - 1) == 0
        && _bound_size(o, b) == 1;
}

/* The most k from MIN_PIECE to m (or less, if there is less to reduce, as lanes are added up)
 * for L of all columns to do for 2^k iterations, or for as many of them as it can, the first
 * ones first; m if for none. */
static int
_halved_piece(const slp_lower_struct * o, const _halved_struct * h, int m)
{
    int j, i, least = MIN_PIECE - FLINT_CLOG2((ulong) h->folds);

    for (j = 0; j < 3 && !o->ifma; j++)
    {
        for (i = m; i >= least && !_halved_low(o, h, j, (ulong) h->folds << i); i--) ;
        if (i >= least)
            m = i;
    }
    return m;
}

/* Decides which chains of the loop from b to ix, that runs trip times at most, are in
 * halves, and whether it is cut for them. */
static void
_halved_chains(slp_lower_struct * o, slong b, slong ix, ulong trip)
{
    slp_srcptr p = o->p;
    slp_ins_srcptr begin = p->ins + b;
    slong nr = begin->nr_out - 1, k;
    int piece = 0, any = 0, j;

    for (k = 0; k < nr; k++)
    {
        slp_val c = begin->out0 + 1 + k, v;
        _halved_struct * h;
        ulong most;

        if (o->acc[c] == NULL || p->vals[c].lanes == 1)
            continue;

        h = _slp_arena_alloc(o->ar, sizeof(_halved_struct));
        memset(h, 0, sizeof(_halved_struct));
        h->fits = 1;
        h->k = 1;
        for (v = c; (v = _chain_next(o, v, b)) != SLP_NONE; )
            _halved_terms(o, h, p->ins + p->vals[v].aux, 0);
        for (j = 0; j < 3; j++)
            _halved_flush(o, h, j, 0);

        most = _halved_trip(o, h);
        h->folds = _folds(o, ix, k);
        if (trip <= most && trip > most / (ulong) h->folds)
            h->folds = 1;
        most /= (ulong) h->folds;
        if (!h->fits || most < (UWORD(1) << MIN_PIECE_ANY))
            continue;
        if (o->n <= UINT32_MAX || h->products == 0)
        {
            /* (a sum of limbs, which needs nothing else if it fits one.  If not, it is cut
               for that alone too, as an H takes more than all there is) */
            if (_halved_fits(o, h, trip))
                continue;
            j = _halved_piece(o, h, FLINT_BIT_COUNT(most) - 1);
            if (_halved_low(o, h, 0, (ulong) h->folds << j))
                most = UWORD(1) << j;
            else if (h->nr[0] > 1 || o->red == RED_FULL)
                /* (these gain from some 500 iterations on only, and lose a fourth at 128) */
                continue;
        }

        if (trip > most || (o->piece != 0 && trip >> o->piece != 0))
        {
            int m = FLINT_BIT_COUNT(most) - 1;

            m = _halved_piece(o, h, m);
            /* (room for terms of up to 4 n, or products of up to 2 n by 2 n, see _limit_halved;
               those of 52 bits take none) */
            if (!o->ifma)
                m = FLINT_MAX(m - 2, FLINT_MIN(m, MIN_PIECE - (int) FLINT_CLOG2((ulong) h->folds)));
            if (o->piece != 0)
                m = FLINT_MIN(m, o->piece);
            piece = (piece == 0) ? m : FLINT_MIN(piece, m);
        }
        o->halved[c] = h;
        any = 1;
    }
    if (!any)
        return;

    if (piece != 0)
    {
        o->pieces[b] = _slp_arena_alloc(o->ar, sizeof(_piece_struct));
        o->pieces[b]->k = piece;
        trip = UWORD(1) << piece;
    }

    for (k = 0; k < nr; k++)
    {
        slp_val c = begin->out0 + 1 + k, v;
        _halved_struct * h = o->halved[c];

        if (h == NULL)
            continue;
        h->trip = trip * (ulong) h->folds;
        for (j = 0; j < 3; j++)
        {
            h->has_lo[j] = (j == 0 || h->nr[j] != 0);
            h->has_hi[j] = !o->ifma && h->has_lo[j] && !_halved_low(o, h, j, h->trip);
        }
        for (v = c; (v = _chain_next(o, v, b)) != SLP_NONE; )
            o->halved[v] = h;
    }

    /* the terms, from the last: those a chain takes, or that such a term is of */
    for (k = ix - 1; k > b; k--)
    {
        slp_ins_srcptr ins = p->ins + k;
        slp_val v = ins->out0;

        if (o->block[k] != (uint32_t) b)
            continue;
        if (_is_ring(p, ins))
        {
            if (o->wide[v] != NULL)
                o->halved[v] = o->halved[p->ins[o->use[v]].out0];
        }
        else
            /* (what inner loops leave) */
            for (j = 0; j < ins->nr_out && ins->op == SLP_OP_LOOP_END; j++)
                if (o->wide[v + j] != NULL && o->halved[p->ins[o->use[v + j]].out0] != NULL)
                    o->wide[v + j] = NULL;
    }
}

/* Decides which chains of the loop that instruction ix ends to carry
 * unreduced, now that what they add is known. */
static void
_end_chains(slp_lower_struct * o, slong ix)
{
    slp_srcptr p = o->p;
    slp_ins_srcptr ins = p->ins + ix;
    uint32_t b = _begin(p, ins);
    slp_ins_srcptr begin = p->ins + b;
    slp_val nv = _slots(p, begin)[0];
    slong k, nr_slots = ins->nr_in;
    ulong trip = (ulong) FLINT_MAX(_most(o, nv), 0);

    if (o->halves)
    {
        _halved_chains(o, b, ix, trip);
        for (k = 0; k < ins->nr_in; k++)
            if (o->halved[begin->out0 + 1 + k] != NULL)
                nr_slots += MAX_CARRIED - 1;
    }

    for (k = 0; k < ins->nr_in; k++)
    {
        slp_val c = begin->out0 + 1 + k, v;
        _acc_struct * acc = o->acc[c];
        ulong bound[NR_BOUND];
        _wide_struct * w;
        int fold = 0;

        if (acc == NULL || (o->halves && o->halved[c] != NULL))
            continue;

        _bound_set_ui(bound, 0);
        if (o->red != RED_MASK)
        {
            int fits = acc->fits && mpn_mul_1(bound, acc->inc, NR_BOUND, trip) == 0
                    && mpn_add_1(bound, bound, NR_BOUND, o->n - 1) == 0;

            if (acc->fold && (!fits || _bound_size(o, bound) > 2))
            {
                fold = 1;
                _bound_set_ui(bound, (o->n << 32) - 1);
            }
            else if (!fits || _bound_size(o, bound) > o->max_wide)
                continue;
        }

        /* (records have at most 255 operands, those of LOOP_BEGIN one more
           than the carried values) */
        w = _wide_new(o, bound);
        if (nr_slots + w->nr - 1 > 250)
            continue;
        nr_slots += w->nr - 1;
        acc->carried = 1;
        mpn_copyi(acc->most, bound, NR_BOUND);

        for (v = c; v != SLP_NONE; v = _chain_next(o, v, b))
        {
            o->wide[v] = _wide_new(o, bound);
            o->wide[v]->fold = fold;
        }
        /* (the result only with room for sums of 2^31 such: a program has
           no more terms) */
        if (_is_lazy(o, ins->out0 + k, o->block[ix])
                && (o->w == 64 ? bound[2] >> 32 : bound[1] >> 32) == 0)
            o->wide[ins->out0 + k] = _wide_new(o, bound);
    }
}

static const ulong *
_bound_of(const slp_lower_struct * o, slp_val v, const ulong * reduced)
{
    return (o->wide[v] != NULL) ? o->wide[v]->bound : reduced;
}

/* Sets b to the most a product may be. */
static void
_bound_product(ulong * b, const slp_lower_struct * o, slp_val x, slp_val y)
{
    slp_srcptr p = o->p;
    ulong w;

    if (_is_const(p, x))
        FLINT_SWAP(slp_val, x, y);
    w = _is_const(p, y) ? _const(o, y) : _mult(o, y) * o->n - 1;

    _bound_set_ui(b, 0);
    umul_ppmm(b[1], b[0], _mult(o, x) * o->n - 1, w);
}

/* Sets o->cols: sums of two products or more, but those that chains or what loops
 * leave are in.  Of 52 bits, of one or more, but at most 4096, for two columns to do. */
static void
_columns(slp_lower_struct * o)
{
    slp_srcptr p = o->p;
    int32_t * nr = _slp_arena_alloc(o->ar, FLINT_MAX(p->nr_vals, 1) * sizeof(int32_t));
    slong ix, k;

    for (k = 0; k < p->nr_vals; k++)
    {
        /* (never enough, if not made by a ring op) */
        nr[k] = (o->wide[k] == NULL) ? 0 : INT32_MIN / 2;
        o->cols[k] = 0;
    }
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;

        if (!_is_ring(p, ins))
            continue;
        if (o->acc[ins->out0] != NULL && (o->wide[ins->out0] != NULL || o->halved[ins->out0] != NULL))
            continue;
        nr[ins->out0] = (ins->op == SLP_OP_MUL || ins->op == SLP_OP_SQR || ins->op == SLP_OP_FMA);
        for (k = 0; k < ins->nr_in; k++)
            if (o->wide[ins->in[k]] != NULL)
                nr[ins->out0] = FLINT_MAX(nr[ins->out0] + nr[ins->in[k]], INT32_MIN / 2);
    }
    /* (all terms as the sum they are of) */
    for (ix = p->nr_ins - 1; ix >= 0; ix--)
    {
        slp_ins_srcptr ins = p->ins + ix;
        slp_val v = ins->out0;

        if (!_is_ring(p, ins) || (o->acc[v] != NULL && (o->wide[v] != NULL || o->halved[v] != NULL)))
            continue;
        o->cols[v] = (o->wide[v] != NULL) ? o->cols[p->ins[o->use[v]].out0]
            : (nr[v] >= (o->ifma ? 1 : 2) && (!o->ifma || nr[v] <= 4096) && p->vals[v].lanes > 1);
    }
}

/* Sets o->wide for the values not to be reduced. */
static void
_analyse(slp_lower_struct * o)
{
    slp_srcptr p = o->p;
    ulong reduced[NR_BOUND];
    slong ix;
    int k;

    _bound_set_ui(reduced, o->n - 1);
    _uses(o);

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = ins->in;
        ulong term[2][NR_BOUND], sum[NR_BOUND];
        int wide;

        _facts(o, ix);
        if (ins->op == SLP_OP_LOOP_BEGIN)
            _find_chains(o, ix);
        else if (ins->op == SLP_OP_LOOP_END)
            _end_chains(o, ix);

        if (!_is_ring(p, ins))
            continue;

        if (o->red == RED_MASK)
        {
            if (!o->other[ins->out0])
                o->wide[ins->out0] = _wide_new(o, reduced);
            continue;
        }

        _bound_set_ui(term[0], 0);
        _bound_set_ui(term[1], 0);

        switch (ins->op)
        {
            case SLP_OP_MUL:
            case SLP_OP_SQR:
            case SLP_OP_FMA:
                _bound_product(term[0], o, s[0], s[(ins->op == SLP_OP_SQR) ? 0 : 1]);
                if (ins->op == SLP_OP_FMA)
                    mpn_copyi(term[1], _bound_of(o, s[2], reduced), NR_BOUND);
                wide = 1;
                break;

            case SLP_OP_ADD:
            case SLP_OP_SUB:
                /* where the sum ends with it, a product alone with a term that
                   is reduced is reduced first where that costs less: if it
                   is by a constant, or subtracted (but where sums are of
                   products of 52 bits) */
                for (k = 0; k < 2 && !_is_term(o, ins->out0, o->block[ix]); k++)
                {
                    slp_val x = s[k], y = s[1 - k];
                    slp_ins_srcptr d;

                    if (o->wide[x] == NULL || o->wide[y] != NULL || o->acc[y] != NULL)
                        continue;
                    d = p->ins + p->vals[x].aux;
                    if ((d->op == SLP_OP_MUL && (_is_const(p, d->in[0]) || _is_const(p, d->in[1])))
                            || (ins->op == SLP_OP_SUB && k == 1 && !(o->ifma && p->vals[x].lanes > 1)
                                && (d->op == SLP_OP_MUL || d->op == SLP_OP_SQR)))
                        o->wide[x] = NULL;
                }
                wide = (o->wide[s[0]] != NULL || o->wide[s[1]] != NULL);
                mpn_copyi(term[0], _bound_of(o, s[0], reduced), NR_BOUND);
                if (ins->op == SLP_OP_ADD)
                    mpn_copyi(term[1], _bound_of(o, s[1], reduced), NR_BOUND);
                else
                    _bound_above(term[1], _bound_of(o, s[1], reduced), o->n);
                break;

            default:
                continue;
        }

        /* (a sum of less than 2^64 terms, outside chains) */
        mpn_add_n(sum, term[0], term[1], NR_BOUND);
        if (wide && _is_term(o, ins->out0, o->block[ix]))
            o->wide[ins->out0] = _wide_new(o, sum);

        /* what a chain adds: the term that is not of it */
        if (o->acc[ins->out0] != NULL)
        {
            _acc_struct * acc = o->acc[ins->out0];

            k = (ins->op == SLP_OP_FMA || o->acc[s[0]] != acc) ? 0 : 1;
            if (mpn_add_n(acc->inc, acc->inc, term[k], NR_BOUND) != 0)
                acc->fits = 0;
            if (o->w == 64 || _bound_size(o, term[k]) > 2 || term[k][0] > (o->n << 32))
                acc->fold = 0;
            acc->term = FLINT_MAX(acc->term, term[k][0]);
        }
    }
}

/* Values below a multiple of n ************************************************/

/* Whether ins makes a value of one limb out of such, by _loose_op if o->kmax is not 0. */
static int
_is_plain(const slp_lower_struct * o, slp_ins_srcptr ins)
{
    const uint32_t * s = ins->in;

    if (!_is_ring(o->p, ins) && !(ins->op == SLP_OP_DIV_2EXP && o->p->vals[s[0]].type == SLP_MAIN))
        return 0;
    if (o->wide[ins->out0] != NULL || (o->halves && o->halved[ins->out0] != NULL))
        return 0;
    return (ins->op != SLP_OP_ADD && ins->op != SLP_OP_SUB && ins->op != SLP_OP_FMA)
        || (o->wide[s[ins->nr_in - 1]] == NULL && o->wide[s[0]] == NULL);
}

/* In what follows q is only added to if make: else the corrections are counted, and k set as it
 * is then.  Values a are less than k n. */

/* a, brought below t n; t is 1 or more */
static slp_val
_below(slp_lower_struct * o, slp_val a, ulong * k, ulong t, int make)
{
    ulong j;
    int nr = 0;

    if (*k <= t)
        return a;

    /* the subtractions of multiples of n this takes, or a quotient, which is as much
       work as two or three, but as 5 or more where products are of vectors of 64 bits */
    for (j = *k; j > t; j = j - j / 2)
        nr++;
    if (nr > ((o->w == 64 && o->lanes > 1) ? 5 : 2))
    {
        int exact = _lemire_ok(o, *k * o->n - 1);

        if (make)
            a = exact ? _lemire(o, a) : _barrett1_rest(o, a);
        o->corr += 2 * o->weight;
        *k = exact ? 1 : 2;
        return _below(o, a, k, t, make);
    }

    for ( ; *k > t; *k -= j)
    {
        j = *k / 2;
        if (make)
            a = _correct_by(o, a, _limb(o, j * o->n));
        o->corr += o->weight;
    }
    return a;
}

/* a and b brought below as many times n as it takes for these to be kmax at most in all */
static void
_below_sum(slp_lower_struct * o, slp_val * a, ulong * ka, slp_val * b, ulong * kb, int make)
{
    if (*ka + *kb <= o->kmax)
        return;
    /* (to 2 n, or the greater one alone to what the other leaves, if that is no less) */
    if (*ka >= *kb)
        *a = _below(o, *a, ka, (*kb + 2 <= o->kmax) ? o->kmax - *kb : 2, make);
    else
        *b = _below(o, *b, kb, (*ka + 2 <= o->kmax) ? o->kmax - *ka : 2, make);
    if (*ka + *kb > o->kmax)
    {
        *a = _below(o, *a, ka, 2, make);
        *b = _below(o, *b, kb, 2, make);
    }
}

/* a b, or a b + c if kc is not 0, for a and b of which no one is constant */
static slp_val
_loose_muladd(slp_lower_struct * o, slp_val * pa, ulong * pka, slp_val * pb, ulong * pkb, slp_val * pc, ulong * pkc,
        ulong * k, int make)
{
    slp_ptr q = o->q;
    slp_val a = *pa, b = *pb, c = *pc;
    ulong ka = *pka, kb = *pkb, kc = *pkc;
    int square = (a == b), s, nr;
    ulong most[NR_BOUND], t[NR_BOUND];
    slp_val x = SLP_NONE, hi, lo;

    /* as they are, if what reduces the product can do that, or else less */
    for ( ; ; )
    {
        ulong * m;

        _bound_set_ui(t, 0);
        umul_ppmm(t[1], t[0], ka * o->n - 1, kb * o->n - 1);
        _bound_set_ui(most, (kc == 0) ? 0 : kc * o->n - 1);
        mpn_add_n(most, most, t, NR_BOUND);

        if (o->red == RED_BOUNDED)
            nr = _barrett2_ok(&s, o, most);
        else
            nr = (most[1] == 0 && most[0] <= o->top && (o->red == RED_WORD || _lemire_ok(o, most[0])));
        if (nr != 0)
            break;
        if (ka == 1 && kb == 1)
        {
            FLINT_ASSERT(kc > 1);
            c = _below(o, c, &kc, 1, make);
            continue;
        }

        m = (ka >= kb) ? &ka : &kb;
        if (m == &ka)
            a = _below(o, a, &ka, (ka > 2) ? 2 : 1, make);
        else
            b = _below(o, b, &kb, (kb > 2) ? 2 : 1, make);
        if (square)
        {
            b = a;
            kb = ka;
        }
    }

    *pa = a, *pb = b, *pc = c;
    *pka = ka, *pkb = kb, *pkc = kc;
    *k = (o->red == RED_LEMIRE) ? 1 : 1 + nr;
    if (!make)
        return SLP_NONE;
    if (o->red != RED_BOUNDED)
    {
        x = (kc == 0) ? slp_mul(q, a, b) : slp_fma(q, a, b, c);
        return (o->red == RED_LEMIRE) ? _lemire(o, x) : _barrett1_rest(o, x);
    }
    slp_mulfull(q, &lo, &hi, a, b);
    if (kc != 0)
    {
        slp_val carry;

        slp_adc(q, &lo, &carry, lo, c, _zero(o));
        slp_adc(q, &hi, &carry, hi, _limb(o, 0), carry);
    }
    return _barrett2_rest(o, hi, lo, s);
}

/* a w, for w < n */
static slp_val
_loose_mul_const(slp_lower_struct * o, slp_val a, ulong ka, ulong w, ulong * k, int make)
{
    slp_ptr q = o->q;
    ulong n = o->n, c, e;

    /* (see _mul_const; e is less than n) */
    c = (o->w == 64) ? n_mulmod_precomp_shoup(w, n) : (w << 32) / n;
    e = -(c * n) & o->top;
    e = (e == 0) ? 0 : n - e;

    if (_mulhi(o, e, ka * n - 1) == 0)
    {
        *k = 1;
        return make ? slp_mulhi(q, slp_mul(q, a, _limb(o, c + (e != 0))), _n(o)) : SLP_NONE;
    }

    /* (for any limb a) */
    *k = 2;
    return make ? slp_sub(q, slp_mul(q, a, _limb(o, w)), slp_mul(q, slp_mulhi(q, a, _limb(o, c)), _n(o))) : SLP_NONE;
}

/* The instruction that began the block that v is made in, or SLP_NONE - 1 if it is no
 * instruction that makes it. */
static uint32_t
_block_of(const slp_lower_struct * o, slp_val v)
{
    slp_val_info_srcptr info = o->p->vals + v;
    int op;

    if (info->kind != SLP_VAL_INS)
        return SLP_NONE - 1;
    op = o->p->ins[info->aux].op;
    return (op == SLP_OP_LOOP_BEGIN || op == SLP_OP_DO_BEGIN) ? info->aux : o->block[info->aux];
}

/* Has v of p, that instruction ix takes as a, less than k n, be that from there on, if it is
 * of the same block.  If not it is better reduced where it is made, which is
 * noted when counting; returns 0 then.  So is a difference that is reduced anyway, as that takes
 * fewer instructions at once. */
static int
_keep(slp_lower_struct * o, slong ix, slp_val v, slp_val a, ulong k, int make)
{
    if (k >= o->mult[v])
        return 1;
    if (!make && k == 1 && o->loose[v] && o->p->vals[v].kind == SLP_VAL_INS
            && (o->p->ins[o->p->vals[v].aux].op == SLP_OP_SUB || o->p->ins[o->p->vals[v].aux].op == SLP_OP_NEG))
    {
        o->loose[v] = 0;
        o->again = 1;
    }
    if (_block_of(o, v) != o->block[ix])
    {
        if (!make && o->loose[v])
        {
            o->loose[v] = 0;
            o->again = 1;
        }
        return 0;
    }
    if (make)
        o->map[v] = a;
    o->mult[v] = k;
    return 1;
}

/* The value that ins, for which _is_plain, makes; or SLP_NONE, with nothing made, if it is
 * a division by a power of 2 that there is none for. */
static slp_val
_loose_op(slp_lower_struct * o, slp_ins_srcptr ins, int make)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    const uint32_t * s = ins->in;
    slp_val r = ins->out0, a = SLP_NONE, b = SLP_NONE, c = SLP_NONE, x = SLP_NONE;
    ulong k = 1, ka = o->mult[s[0]], kb = 0, kc = 0, w;
    slong ix = ins - p->ins;

    o->lanes = p->vals[r].lanes;
    if (make)
        a = _map(o, s[0]);
    if (ins->op == SLP_OP_ADD || ins->op == SLP_OP_SUB || ins->op == SLP_OP_MUL || ins->op == SLP_OP_FMA)
    {
        kb = o->mult[s[1]];
        if (make)
            b = _map(o, s[1]);
    }

    switch (ins->op)
    {
        case SLP_OP_ADD:
        case SLP_OP_SUB:
            /* (fewer instructions) */
            if (ins->op == SLP_OP_SUB && !o->loose[r] && ka == 1 && kb == 1)
            {
                /* (three instructions, of which the borrow of the first is one; else
                   two, and those of a correction, which are three) */
                o->corr += 2 * o->weight / 3;
                x = make ? _sub(o, a, b) : SLP_NONE;
                break;
            }
            if (s[0] == s[1])
            {
                a = _below(o, a, &ka, o->kmax / 2, make);
                b = a;
                kb = ka;
            }
            else
                _below_sum(o, &a, &ka, &b, &kb, make);
            k = ka + kb;
            if (ins->op == SLP_OP_SUB)
                o->corr += o->weight / 3;
            if (make)
                x = slp_add(q, a, (ins->op == SLP_OP_ADD) ? b : slp_sub(q, _limb(o, kb * o->n), b));
            break;

        case SLP_OP_NEG:
            if (!o->loose[r] || ka == o->kmax)
            {
                a = _below(o, a, &ka, 1, make);
                o->corr += o->weight;
                x = make ? _neg(o, a) : SLP_NONE;
                break;
            }
            /* (it may be k n) */
            k = ka + 1;
            x = make ? slp_sub(q, _limb(o, ka * o->n), a) : SLP_NONE;
            break;

        case SLP_OP_MUL:
        case SLP_OP_SQR:
        case SLP_OP_FMA:
            if (ins->op == SLP_OP_MUL && (_is_const(p, s[0]) || _is_const(p, s[1])))
            {
                int j = _is_const(p, s[1]);

                x = _loose_mul_const(o, j ? a : b, j ? ka : kb, _const(o, s[j]), &k, make);
                break;
            }
            if (ins->op == SLP_OP_SQR || s[0] == s[1])
            {
                b = a;
                kb = ka;
            }
            else if (!make)
                b = SLP_NONE - 1;   /* (not a) */
            if (ins->op == SLP_OP_FMA)
            {
                kc = o->mult[s[2]];
                c = make ? _map(o, s[2]) : SLP_NONE;
            }
            x = _loose_muladd(o, &a, &ka, &b, &kb, &c, &kc, &k, make);
            break;

        default:
            if (!_power_of_2(&w, o, s[1], ins->op == SLP_OP_DIV_2EXP))
                return SLP_NONE;
            x = _loose_mul_const(o, a, ka, w, &k, make);
    }

    _keep(o, ix, s[0], a, ka, make);
    if (kb != 0 && ins->op != SLP_OP_SQR)
        _keep(o, ix, s[1], b, kb, make);
    if (kc != 0)
        _keep(o, ix, s[2], c, kc, make);

    if (!o->loose[r])
        x = _below(o, x, &k, 1, make);
    FLINT_ASSERT(k <= o->kmax);
    o->mult[r] = k;
    return x;
}

/* Sums that are not of one limb, of terms below multiples of n *****************/

/* Whether ins is an op of such a sum, or its end; and whether it is one in columns. */
static int
_is_sum(const slp_lower_struct * o, slp_ins_srcptr ins)
{
    return _is_ring(o->p, ins) && !_is_plain(o, ins);
}

static int
_in_cols(const slp_lower_struct * o, slp_ins_srcptr ins)
{
    return o->radix != 0 && o->cols[ins->out0];
}

/* Sets r to no less than what a sum of at most b may be, if its terms are up to k times what
 * they were taken to be: products j n times j' n for j j' <= k, not (n - 1)^2, and others
 * k n, not n - 1, which for n >= 32 is less than 9 / 8 of k times these.  Returns 0 if this
 * does not fit. */
static int
_bound_scale(ulong * r, const ulong * b, ulong k)
{
    ulong t[NR_BOUND];

    if (k == 1)
    {
        mpn_copyi(r, b, NR_BOUND);
        return 1;
    }
    mpn_rshift(t, b, NR_BOUND, 3);
    return mpn_add_n(t, t, b, NR_BOUND) == 0 && mpn_add_1(t, t, NR_BOUND, 1) == 0
        && mpn_mul_1(r, t, NR_BOUND, k) == 0;
}

/* The instructions, about, that _reduce takes. */
static int
_reduce_cost(const slp_lower_struct * o, int nr, const ulong * b)
{
    ulong t[NR_BOUND];
    int s, k;

    if (nr == 1)
        return (b[0] < o->n) ? 0 : (b[0] - o->n < o->n) ? 3 : _lemire_ok(o, b[0]) ? 2 : 7;
    if (nr > 2)
    {
        int c;

        _bound_shift(t, o, b, nr - 2);
        c = _reduce_cost(o, 2, t);
        _bound_set_ui(t, 0);
        if (o->w == 64)
        {
            t[0] = UWORD_MAX;
            t[1] = o->n - 1;
        }
        else
            t[0] = (o->n << 32) - 1;
        return c + (nr - 2) * _reduce_cost(o, 2, t);
    }
    if ((k = _barrett2_ok(&s, o, b)) != 0)
        return 7 + 3 * k;
    _bound_set_ui(t, _bound_limb(o, b, 1));
    return _reduce_cost(o, 1, t) + 20;
}

/* The instructions more that the reduction of a sum may take after a loop, for corrections
 * left out in it: those of about four. */
#define LOOP_REDUCE 12

/* How many times what they were taken to be, most or a power of 2, the terms of a sum of at
 * most b may be for it to take nr limbs, and if reduce is not negative, at most so many more
 * instructions to reduce it. */
static ulong
_limit(const slp_lower_struct * o, const ulong * b, int nr, int reduce, ulong most)
{
    ulong k, t[NR_BOUND];
    int c = (reduce >= 0) ? _reduce_cost(o, nr, b) + reduce : 0;

    if (o->n < 32)
        return 1;
    for (k = 1; k < most; k = FLINT_MIN(2 * k, most))
        if (!_bound_scale(t, b, FLINT_MIN(2 * k, most)) || _bound_size(o, t) > nr
                || (reduce >= 0 && _reduce_cost(o, nr, t) > c))
            break;
    return k;
}

/* Sets b to the most that the sum that ins makes may be. */
static void
_sum_bound(ulong * b, const slp_lower_struct * o, slp_ins_srcptr ins)
{
    const uint32_t * s = ins->in;
    ulong t[2][NR_BOUND];
    int k, nr = 0, first = 0;

    if (ins->op == SLP_OP_MUL || ins->op == SLP_OP_SQR || ins->op == SLP_OP_FMA)
    {
        _bound_product(t[nr++], o, s[0], s[(ins->op == SLP_OP_SQR) ? 0 : 1]);
        first = 2;
    }
    for (k = first; k < ins->nr_in; k++)
    {
        ulong x[NR_BOUND];

        _bound_set_ui(x, _mult(o, s[k]) * o->n - 1);
        if (ins->op == SLP_OP_SUB && k == 1)
            _bound_above(t[nr++], _bound_of(o, s[k], x), o->n);
        else
            mpn_copyi(t[nr++], _bound_of(o, s[k], x), NR_BOUND);
    }
    if (nr == 1)
        mpn_copyi(b, t[0], NR_BOUND);
    else
        mpn_add_n(b, t[0], t[1], NR_BOUND);
}

/* The same of a sum in columns, at most b, that is to need no more carries: about, with
 * the products taken to be all there is, and room left for what subtracting adds. */
static ulong
_limit_cols(const slp_lower_struct * o, const ulong * b, ulong most)
{
    double n = (double) o->n, x = (double) b[2] * 18446744073709551616.0 * 18446744073709551616.0
        + (double) b[1] * 18446744073709551616.0 + (double) b[0];

    /* (the middle column) */
    x = (x / (n * n) + 1) * 2 * ldexp(1, o->radix) * (double) ((o->n >> o->radix) + 1);
    while (most > 1 && x * (double) most > ldexp(1, 62))
        most /= 2;
    return most;
}

/* Lets what the chain h of the loop that instruction b begins is made of be up to k n, for k
 * at most most, if the loop is the same then. */
static void
_limit_halved(slp_lower_struct * o, _halved_struct * h, slong b, slp_val c, ulong most)
{
    _halved_struct x;
    ulong t[NR_BOUND], u[NR_BOUND], k;
    slp_val v;
    int j, ok, more = 0;

    _bound_set_ui(t, 0);
    mpn_mul_1(t, h->inc, NR_BOUND, h->trip);
    for (k = most; ; k /= 2)
    {
        /* (with more to reduce it only for sums of two) */
        if (k == 1 && !more && most > 1)
        {
            more = LOOP_REDUCE;
            k = 2;
        }
        x = *h;
        memset(x.inc, 0, sizeof(x.inc));
        memset(x.most, 0, sizeof(x.most));
        memset(x.nr, 0, sizeof(x.nr));
        memset(x.b, 0, sizeof(x.b));
        x.products = 0;
        x.fits = 1;
        x.k = k;
        for (v = c; (v = _chain_next(o, v, (uint32_t) b)) != SLP_NONE; )
            _halved_terms(o, &x, o->p->ins + o->p->vals[v].aux, 0);
        for (j = 0; j < 3; j++)
            _halved_flush(o, &x, j, 0);

        ok = x.fits && h->trip <= _halved_trip(o, &x) && mpn_mul_1(u, x.inc, NR_BOUND, h->trip) == 0
            && _bound_size(o, u) <= FLINT_MAX(_bound_size(o, t), 2)
            && _reduce_cost(o, _bound_size(o, u), u) <= _reduce_cost(o, _bound_size(o, t), t) + more;
        for (j = 0; j < 3; j++)
            ok &= (x.nr[j] == h->nr[j] && (h->has_hi[j] || !h->has_lo[j] || _halved_low(o, &x, j, h->trip)));
        if (ok || k == 1)
        {
            *h = x;
            return;
        }
    }
}

/* Sets o->limit, to most at most, and the bounds of chains by it. */
static void
_limits(slp_lower_struct * o, ulong most)
{
    slp_srcptr p = o->p;
    slong ix, k;

    for (k = 0; k < p->nr_vals; k++)
        o->limit[k] = most;

    for (ix = p->nr_ins - 1; ix >= 0; ix--)
    {
        slp_ins_srcptr ins = p->ins + ix;
        ulong b[NR_BOUND], x;

        if (ins->op == SLP_OP_LOOP_END)
        {
            uint32_t at = _begin(p, ins);

            for (k = 0; k < ins->nr_in; k++)
            {
                slp_val c = p->ins[at].out0 + 1 + k, r = ins->out0 + k, v;
                _wide_struct * w = o->wide[c];

                o->lanes = p->vals[c].lanes;
                if (o->halves && o->halved[c] != NULL)
                {
                    _limit_halved(o, o->halved[c], at, c, FLINT_MIN(most, FLINT_MIN(o->kmax, 4)));
                    continue;
                }
                if (w == NULL || p->vals[c].type != SLP_MAIN)
                    continue;
                if (w->fold)
                {
                    for (x = most; x > 1; x /= 2)
                    {
                        _bound_set_ui(b, o->acc[c]->term);
                        if (o->n >= 32 && _bound_scale(b, b, x) && b[1] == 0 && b[0] <= (o->n << 32))
                            break;
                    }
                }
                else
                {
                    x = _limit(o, o->acc[c]->most, w->nr, (o->wide[r] == NULL) ? 0 : -1, o->limit[r]);
                    /* (as much as a product of two sums of two takes, not all there is room for) */
                    if (x < 4 && o->wide[r] == NULL)
                        x = _limit(o, o->acc[c]->most, w->nr, LOOP_REDUCE, FLINT_MIN(o->limit[r], 4));
                    _bound_scale(b, o->acc[c]->most, x);
                    if (o->wide[r] != NULL)
                        mpn_copyi(o->wide[r]->bound, b, NR_BOUND);
                    for (v = c; v != SLP_NONE; v = _chain_next(o, v, at))
                        mpn_copyi(o->wide[v]->bound, b, NR_BOUND);
                }
                for (v = c; v != SLP_NONE; v = _chain_next(o, v, at))
                    o->limit[v] = x;
            }
            continue;
        }

        if (!_is_sum(o, ins) || (o->halves && o->halved[ins->out0] != NULL))
            continue;
        o->lanes = p->vals[ins->out0].lanes;
        x = o->limit[ins->out0];
        if (o->wide[ins->out0] == NULL)
        {
            _sum_bound(b, o, ins);
            x = _limit(o, b, _bound_size(o, b), 0, x);
            if (_in_cols(o, ins))
                x = _limit_cols(o, b, x);
            o->limit[ins->out0] = x;
        }
        for (k = 0; k < ins->nr_in; k++)
        {
            slp_val v = ins->in[k];

            /* (a chain has its own) */
            if (o->wide[v] != NULL && !(o->acc[v] != NULL && o->acc[v]->carried))
                o->limit[v] = _limit(o, o->wide[v]->bound, o->wide[v]->nr, -1, x);
        }
    }
}

/* Brings v of p below t n for instruction ix, for it alone if it can not stay so. */
static void
_bring(slp_lower_struct * o, slong ix, slp_val v, ulong t, int make)
{
    ulong k = o->mult[v], old = k;
    slp_val a;

    if (k <= t)
        return;
    a = _below(o, make ? _map(o, v) : SLP_NONE, &k, t, make);
    if (!_keep(o, ix, v, a, k, make))
    {
        FLINT_ASSERT(o->nr_saved < 3);
        o->saved[o->nr_saved].val = v;
        o->saved[o->nr_saved].map = o->map[v];
        o->saved[o->nr_saved++].mult = old;
        if (make)
            o->map[v] = a;
        o->mult[v] = k;
    }
}

/* The value a of nr limbs, at most b, brought below k n, with the corrections that takes
 * left out if loose. */
static slp_val
_loose_reduce(slp_lower_struct * o, const slp_val * a, int nr, const ulong * b, int loose, ulong * k, int make)
{
    slp_val x = make ? a[0] : SLP_NONE;
    int s, j;

    *k = 1;
    if (nr == 1)
    {
        if (b[0] < o->n)
            return x;
        if (b[0] - o->n < o->n)
            *k = 2;
        else if (_lemire_ok(o, b[0]))
            return make ? _lemire(o, x) : SLP_NONE;
        else
        {
            *k = 2;
            x = make ? _barrett1_rest(o, x) : SLP_NONE;
        }
    }
    else if (nr == 2 && (j = _barrett2_ok(&s, o, b)) != 0)
    {
        *k = 1 + j;
        /* (two corrections are not _below) */
        if (!loose)
        {
            o->corr += j * o->weight;
            *k = 1;
            return make ? _barrett2(o, a[1], a[0], s, j) : SLP_NONE;
        }
        x = make ? _barrett2_rest(o, a[1], a[0], s) : SLP_NONE;
    }
    else
        return make ? _reduce(o, a, nr, b) : SLP_NONE;
    return loose ? x : _below(o, x, k, 1, make);
}

/* Brings what ins, for which _is_sum, takes below the multiples of n it may, and sets the
 * bound of what it makes.  If not make, also sets the k of what it is reduced to. */
static void
_loose_sum(slp_lower_struct * o, slp_ins_srcptr ins, int make)
{
    slp_srcptr p = o->p;
    const uint32_t * s = ins->in;
    slp_val r = ins->out0;
    slong ix = ins - p->ins, k, first = 0;
    ulong limit = o->limit[r], b[NR_BOUND];

    o->lanes = p->vals[r].lanes;
    o->nr_saved = 0;
    if (o->halves && o->halved[r] != NULL)
    {
        /* (here, as products are not in the order of p there) */
        for (k = 0; k < ins->nr_in; k++)
            if (o->wide[s[k]] == NULL && o->halved[s[k]] == NULL)
            {
                _bring(o, ix, s[k], o->halved[r]->k, make);
                /* (_halved_map does it else) */
                if (o->nr_saved != 0)
                {
                    o->map[s[k]] = o->saved[0].map;
                    o->mult[s[k]] = o->saved[0].mult;
                    o->nr_saved = 0;
                }
            }
        return;
    }

    if (ins->op == SLP_OP_MUL || ins->op == SLP_OP_SQR || ins->op == SLP_OP_FMA)
    {
        slp_val x = s[0], y = s[(ins->op == SLP_OP_SQR) ? 0 : 1];
        ulong kx = o->mult[x], ky = o->mult[y], t;

        if (kx * ky > 1)
        {
            /* (of as many limbs as for reduced values; and in columns, with high halves
               of 31 bits) */
            o->mult[x] = o->mult[y] = 1;
            _bound_product(b, o, x, y);
            o->mult[x] = kx;
            o->mult[y] = ky;
            limit = _limit(o, b, _bound_size(o, b), -1, limit);
            if (_in_cols(o, ins))
            {
                t = (UWORD(1) << (o->radix + 31)) / o->n;
                _bring(o, ix, x, t, make);
                _bring(o, ix, y, t, make);
            }
            while (o->mult[x] * o->mult[y] > limit)
            {
                if (x == y)
                    _bring(o, ix, x, n_sqrt(limit), make);
                else if (o->mult[x] >= o->mult[y])
                    _bring(o, ix, x, FLINT_MAX(limit / o->mult[y], 1), make);
                else
                    _bring(o, ix, y, FLINT_MAX(limit / o->mult[x], 1), make);
            }
            limit = o->limit[r];
        }
        first = 2;
    }
    for (k = first; k < ins->nr_in; k++)
        if (o->wide[s[k]] == NULL)
            _bring(o, ix, s[k], limit, make);

    _sum_bound(b, o, ins);
    if (o->wide[r] != NULL)
    {
        if (o->acc[r] == NULL || !o->acc[r]->carried)
            mpn_copyi(o->wide[r]->bound, b, NR_BOUND);
    }
    else if (!make && !_in_cols(o, ins))
        _loose_reduce(o, NULL, _bound_size(o, b), b, o->loose[r], o->mult + r, 0);
}

/* What _loose_sum reduced for one op alone, as it was. */
static void
_loose_restore(slp_lower_struct * o)
{
    while (o->nr_saved > 0)
    {
        o->nr_saved--;
        o->map[o->saved[o->nr_saved].val] = o->saved[o->nr_saved].map;
        o->mult[o->saved[o->nr_saved].val] = o->saved[o->nr_saved].mult;
    }
}

/* The k of the values that instruction ix of p makes, and the corrections that takes, those
 * of a loop as 16 times as many as if after it; nothing is made. */
static void
_loose_count(slp_lower_struct * o, slong ix)
{
    slp_srcptr p = o->p;
    slp_ins_srcptr ins = p->ins + ix;
    const uint32_t * s = _slots(p, ins);
    slong nr, k;
    ulong m;

    if (_is_plain(o, ins))
        _loose_op(o, ins, 0);
    else if (_is_sum(o, ins))
    {
        _loose_sum(o, ins, 0);
        _loose_restore(o);
    }
    else if (ins->op == SLP_OP_LOOP_BEGIN)
        for (k = 0; k + 1 < ins->nr_out; k++)
        {
            slp_val c = ins->out0 + 1 + k;

            if (p->vals[c].type != SLP_MAIN)
                continue;
            m = o->mult[s[1 + k]];
            o->lanes = p->vals[c].lanes;
            _below(o, SLP_NONE, &m, 1 + o->loose[c], 0);
            o->mult[c] = 1 + o->loose[c];
        }
    else if (ins->op == SLP_OP_LOOP_END)
        for (k = 0, nr = ins->nr_in; k < nr; k++)
        {
            slp_val c = p->ins[_begin(p, ins)].out0 + 1 + k, v = ins->out0 + k;

            if (p->vals[c].type != SLP_MAIN)
                continue;
            o->lanes = p->vals[c].lanes;
            if (o->wide[c] != NULL)
            {
                o->weight /= 16;
                if (o->wide[v] == NULL)
                    _loose_reduce(o, NULL, o->wide[c]->nr, o->wide[c]->bound, o->loose[v], o->mult + v, 0);
                o->weight *= 16;
                continue;
            }
            m = o->mult[s[k]];
            _below(o, SLP_NONE, &m, 1 + o->loose[c], 0);
            m = 1 + o->loose[c];
            o->weight /= 16;
            _below(o, SLP_NONE, &m, 1 + o->loose[v], 0);
            o->weight *= 16;
            o->mult[v] = m;
        }

    if (ins->op == SLP_OP_LOOP_BEGIN || ins->op == SLP_OP_DO_BEGIN)
        o->weight *= 16;
    else if (ins->op == SLP_OP_LOOP_END || ins->op == SLP_OP_DO_END)
        o->weight /= 16;
}

/* The corrections that p takes for o->loose, counted so. */
static double
_loose_total(slp_lower_struct * o)
{
    slong ix, k;

    for (k = 0; k < o->p->nr_vals; k++)
        o->mult[k] = 1;
    o->corr = 0;
    o->weight = 1;
    for (ix = 0; ix < o->p->nr_ins; ix++)
        _loose_count(o, ix);
    return o->corr;
}

/* Sets o->loose, and o->kmax to 0 if that has no use. */
static void
_loose_analyse(slp_lower_struct * o)
{
    slp_srcptr p = o->p;
    slong ix, k;
    int change, any, round, vec = 0;
    double x;

    for (k = 0; k < p->nr_vals && o->signs; k++)
        vec |= (p->vals[k].lanes > 1);
    /* (less than 2^63 where the top bit is to say what is less) */
    o->kmax = (vec ? o->top / 2 : o->top) / o->n;
    if (o->red == RED_MASK || o->red == RED_FULL || o->ifma || o->kmax < 4)
    {
        o->kmax = 0;
        return;
    }
    /* (no sums of so many terms are of use, and k n + n fits) */
    o->kmax = FLINT_MIN(o->kmax - 1, UWORD(1) << 20);
    o->kmax = FLINT_MAX(o->kmax, 4);

    for (k = 0; k < p->nr_vals; k++)
        o->loose[k] = 0;
    any = 0;
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;

        if (_is_plain(o, ins))
            o->loose[ins->out0] = any = 1;
        else if (_is_sum(o, ins))
        {
            o->loose[ins->out0] = (o->wide[ins->out0] == NULL && !(o->halves && o->halved[ins->out0] != NULL)
                    && !_in_cols(o, ins));
            any |= o->loose[ins->out0];
        }
        else if (ins->op == SLP_OP_LOOP_BEGIN || ins->op == SLP_OP_LOOP_END)
            for (k = (ins->op == SLP_OP_LOOP_BEGIN); k < ins->nr_out; k++)
            {
                slp_val v = ins->out0 + k;

                o->loose[v] = (p->vals[v].type == SLP_MAIN && o->wide[v] == NULL
                        && !(o->halves && o->halved[v] != NULL));
            }
    }
    if (!any)
    {
        o->kmax = 0;
        return;
    }

    /* (what a loop carries may only be so if all its uses take that, its next values
       among them, that of another one at times; after some rounds nothing carried is) */
    round = 0;
    do
    {
        change = 0;
        for (ix = p->nr_ins - 1; ix >= 0; ix--)
        {
            slp_ins_srcptr ins = p->ins + ix;
            const uint32_t * s = _slots(p, ins);
            slp_val c = SLP_NONE;

            if (_is_plain(o, ins) || _is_sum(o, ins))
                continue;
            if (ins->op == SLP_OP_LOOP_BEGIN)
                c = ins->out0;      /* (of the operand before the first) */
            else if (ins->op == SLP_OP_LOOP_END || ins->op == SLP_OP_SEAM)
                c = p->ins[p->vals[s[ins->nr_in]].aux].out0 + 1;

            for (k = 0; k < ins->nr_in; k++)
            {
                if (ins->op == SLP_OP_SEAM || (round == 4 && ins->op == SLP_OP_LOOP_BEGIN))
                {
                    change |= o->loose[c + k];
                    o->loose[c + k] = 0;
                }
                if (s[k] != SLP_NONE && o->loose[s[k]] && (c == SLP_NONE || !o->loose[c + k]))
                {
                    o->loose[s[k]] = 0;
                    change = 1;
                }
            }
        }
        round = FLINT_MIN(round + 1, 4);
    }
    while (change);

    /* (a value that would be reduced in a block in that it is made in is not to be one;
       if that takes many rounds, some are) */
    for (k = 0; k < p->nr_vals; k++)
        o->mult[k] = 1;
    _limits(o, UWORD(1) << 10);
    for (round = 0; round < 8; round++)
    {
        o->again = 0;
        x = _loose_total(o);
        if (!o->again)
            break;
    }
    for (k = 0, any = 0; k < p->nr_vals; k++)
        any |= o->loose[k];
    if (any)
    {
        double y;
        uint8_t * loose = o->loose;

        o->loose = _slp_arena_alloc(o->ar, p->nr_vals);
        memset(o->loose, 0, p->nr_vals);
        y = _loose_total(o);
        any = (x < y);
        if (!any)
        {
            /* (the bounds as they were) */
            _limits(o, 1);
            _loose_total(o);
        }
        o->loose = loose;
    }
    else
    {
        _limits(o, 1);
        _loose_total(o);
    }
    for (k = 0; k < p->nr_vals; k++)
        o->mult[k] = 1;
    if (!any)
        o->kmax = 0;
}

/* Lowering *******************************************************************/

/* v as a wide value: its own, or w set to it. */
static const _wide_struct *
_operand(slp_lower_struct * o, slp_val v, _wide_struct * w)
{
    if (o->wide[v] != NULL)
        return o->wide[v];

    _bound_set_ui(w->bound, _mult(o, v) * o->n - 1);
    w->nr = 1;
    w->limb[0] = _map(o, v);
    return w;
}

static void _col_add(slp_lower_struct * o, _wide_struct * w, int k, slp_val v, ulong b);

/* The carry of column k into the next. */
static void
_col_carry(slp_lower_struct * o, _wide_struct * w, int k)
{
    ulong m = (UWORD(1) << o->radix) - 1, b = w->col[k];
    slp_val v = w->limb[k];

    if (b <= m)
        return;
    w->limb[k] = slp_and(o->q, v, _limb(o, m));
    w->col[k] = m;
    _col_add(o, w, k + 1, _shr(o, v, o->radix), b >> o->radix);
}

/* Adds v, at most b, to column k. */
static void
_col_add(slp_lower_struct * o, _wide_struct * w, int k, slp_val v, ulong b)
{
    FLINT_ASSERT(k < MAX_WIDE && b <= UWORD_MAX - ((UWORD(1) << o->radix) - 1));

    for ( ; w->nr <= k; w->nr++)
        w->col[w->nr] = 0;
    if (w->col[k] == 0)
    {
        w->limb[k] = v;
        w->col[k] = b;
        return;
    }
    if (w->col[k] > UWORD_MAX - b)
        _col_carry(o, w, k);
    w->limb[k] = slp_add(o->q, w->limb[k], v);
    w->col[k] += b;
}

/* Adds y, whose columns may be carried. */
static void
_cols_add(slp_lower_struct * o, _wide_struct * w, _wide_struct * y)
{
    int k;

    for (k = 0; k < y->nr; k++)
    {
        if (y->col[k] == 0)
            continue;
        if (y->col[k] > UWORD_MAX - ((UWORD(1) << o->radix) - 1))
            _col_carry(o, y, k);
        _col_add(o, w, k, y->limb[k], y->col[k]);
    }
    mpn_add_n(w->bound, w->bound, y->bound, NR_BOUND);
}

/* w = m - w for a multiple m of n, whose columns are no less than those of w. */
static void
_cols_negate(slp_lower_struct * o, _wide_struct * w)
{
    ulong m = (UWORD(1) << o->radix) - 1, t = 0, p[NR_BOUND];
    int k;

    /* (a multiple of n less than 2^(2 r) is what is added to the most they may be) */
    for (k = 0; k < 2; k++)
    {
        for ( ; w->nr <= k; w->nr++)
            w->col[w->nr] = 0;
        if (w->col[k] > UWORD_MAX - m)
            _col_carry(o, w, k);
    }
    for (k = w->nr - 1; k >= 0; k--)
        t = n_addmod(n_mulmod2(t, m + 1, o->n), w->col[k] % o->n, o->n);
    t = (t == 0) ? 0 : o->n - t;

    _bound_set_ui(w->bound, 0);
    for (k = w->nr - 1; k >= 0; k--)
    {
        int zero = (w->col[k] == 0);
        slp_val c;

        w->col[k] += (k == 0) ? (t & m) : (k == 1) ? (t >> o->radix) : 0;
        c = _limb(o, w->col[k]);
        w->limb[k] = zero ? c : slp_sub(o->q, c, w->limb[k]);

        mpn_lshift(p, w->bound, NR_BOUND, o->radix);
        mpn_add_1(w->bound, p, NR_BOUND, w->col[k]);
    }
}

/* The halves of the operand v of a product, and the most they may be.  (The high one
 * is below 2^32, which the mask, that takes nothing, says: see _slp_half_products.) */
static void
_halves(slp_lower_struct * o, slp_val * h, ulong * b, slp_val v)
{
    ulong m = (UWORD(1) << o->radix) - 1;

    if (_is_const(o->p, v))
    {
        ulong c = _const(o, v);

        b[0] = c & m;
        b[1] = c >> o->radix;
        h[0] = _limb(o, b[0]);
        h[1] = _limb(o, b[1]);
        return;
    }
    b[0] = m;
    b[1] = (_mult(o, v) * o->n - 1) >> o->radix;
    FLINT_ASSERT(b[1] <= UINT32_MAX / 2);
    v = _map(o, v);
    h[0] = slp_and(o->q, v, _limb(o, m));
    h[1] = slp_and(o->q, _shr(o, v, o->radix), _limb(o, UINT32_MAX));
}

/* w = x y, for x and y of p. */
static void
_cols_product(slp_lower_struct * o, _wide_struct * w, slp_val x, slp_val y)
{
    slp_val a[2], b[2];
    ulong ab[2], bb[2];
    int i, j;

    _halves(o, a, ab, x);
    if (x == y)
    {
        b[0] = a[0], b[1] = a[1];
        bb[0] = ab[0], bb[1] = ab[1];
    }
    else
        _halves(o, b, bb, y);

    w->nr = 0;
    _bound_product(w->bound, o, x, y);
    for (i = 0; i < 2; i++)
        for (j = (x == y) ? i : 0; j < 2; j++)
        {
            int twice = (x == y && i != j);

            if (ab[i] != 0 && bb[j] != 0)
                _col_add(o, w, i + j, _shl(o, slp_mul(o->q, a[i], b[j]), twice), (ab[i] * bb[j]) << twice);
        }
}

/* w = v of p, in columns. */
static void
_cols_operand(slp_lower_struct * o, _wide_struct * w, slp_val v)
{
    if (o->wide[v] != NULL)
    {
        *w = *o->wide[v];
        return;
    }
    _bound_set_ui(w->bound, _mult(o, v) * o->n - 1);
    w->nr = 0;
    _col_add(o, w, 0, _map(o, v), w->bound[0]);
}

/* Adds x y to w, or -x y if neg, by products of 52 bits, for x and y of p. */
static void
_ifma_add_product(slp_lower_struct * o, _wide_struct * w, slp_val x, slp_val y, int neg)
{
    slp_val a[2];
    ulong m[NR_BOUND], b[2];
    int k;

    _ifma_operands(o, a, m, b, b + 1, x, y, neg, 1);
    for (k = 0; k < 2; k++)
    {
        slp_val c;

        for ( ; w->nr <= k; w->nr++)
            w->col[w->nr] = 0;
        if (b[k] == 0)
            continue;
        /* (_cols_add, by which all but products come, leaves room for one) */
        FLINT_ASSERT(w->col[k] <= UWORD_MAX - b[k]);
        c = (w->col[k] == 0) ? _limb(o, 0) : w->limb[k];
        w->limb[k] = (k == 0) ? _slp_madd52lo(o->q, a[0], a[1], c) : _slp_madd52hi(o->q, a[0], a[1], c);
        w->col[k] += b[k];
    }
    mpn_add_n(w->bound, w->bound, m, NR_BOUND);
}

/* Whether v of p is a product left for the sum it is a term of to make. */
static int
_ifma_waits(const slp_lower_struct * o, slp_val v)
{
    return o->wide[v] != NULL && o->wide[v]->nr == 0;
}

/* Adds v of p to w, or -v if neg. */
static void
_ifma_add_term(slp_lower_struct * o, _wide_struct * w, slp_val v, int neg)
{
    _wide_struct y;

    if (_ifma_waits(o, v))
    {
        slp_ins_srcptr d = o->p->ins + o->p->vals[v].aux;

        _ifma_add_product(o, w, d->in[0], d->in[(d->op == SLP_OP_SQR) ? 0 : 1], neg);
        return;
    }
    if (o->wide[v] != NULL)
    {
        y = *o->wide[v];
        if (neg)
            _cols_negate(o, &y);
    }
    else
    {
        _bound_set_ui(y.bound, o->n - !neg);
        y.nr = 0;
        _col_add(o, &y, 0, neg ? slp_sub(o->q, _n(o), _map(o, v)) : _map(o, v), o->n - !neg);
    }
    _cols_add(o, w, &y);
}

/* w mod n */
static slp_val
_cols_reduce(slp_lower_struct * o, _wide_struct * w)
{
    slp_ptr q = o->q;
    int r = o->radix, k, nr;
    slp_val c[MAX_WIDE], x[3];

    if (o->ifma)
    {
        FLINT_ASSERT(w->nr <= 2);
        for (k = 0; k < 2; k++)
        {
            for ( ; w->nr <= k; w->nr++)
                w->col[w->nr] = 0;
            if (w->col[k] == 0)
                w->limb[k] = _limb(o, 0);
        }
        return _ifma_reduce(o, w->limb[0], w->col[0], w->limb[1], w->col[1], w->bound);
    }

    for (k = 0; k < MAX_WIDE; k++)
        c[k] = SLP_NONE;

    /* the low limb needs no carries, */
    for (k = 0; k < w->nr && k * r < 64; k++)
        if (w->col[k] != 0)
            c[0] = (c[0] == SLP_NONE) ? _shl(o, w->limb[k], k * r) : slp_add(q, c[0], _shl(o, w->limb[k], k * r));
    x[0] = (c[0] == SLP_NONE) ? _limb(o, 0) : c[0];
    nr = _bound_size(o, w->bound);
    if (nr == 1)
        return _reduce(o, x, 1, w->bound);

    /* the others are of the columns from 2 on, as 2 r < 64 < 3 r */
    for (k = 0; k < 2 && k < w->nr; k++)
    {
        ulong b = w->col[k] >> r;

        if (b != 0)
            _col_add(o, w, k + 1, _shr(o, w->limb[k], r), b);
    }
    if (w->nr > 3)
        _col_carry(o, w, 2);
    x[1] = (w->nr > 2) ? _shr(o, w->limb[2], 64 - 2 * r) : _limb(o, 0);
    if (w->nr > 3)
    {
        x[1] = slp_add(q, x[1], _shl(o, w->limb[3], 3 * r - 64));
        x[2] = _shr(o, w->limb[3], 128 - 3 * r);
    }
    else
        x[2] = _limb(o, 0);
    return _reduce(o, x, nr, w->bound);
}

/* A sum, or a term of one, in columns. */
static void
_lower_cols(slp_lower_struct * o, slp_ins_srcptr ins)
{
    const uint32_t * s = ins->in;
    _wide_struct w, y;

    if (o->ifma)
    {
        _bound_set_ui(w.bound, 0);
        w.nr = 0;
        if (ins->op == SLP_OP_ADD || ins->op == SLP_OP_SUB)
        {
            /* (products last, as they are added to what there is) */
            int k = _ifma_waits(o, s[0]);

            _ifma_add_term(o, &w, s[k], k == 1 && ins->op == SLP_OP_SUB);
            _ifma_add_term(o, &w, s[1 - k], k == 0 && ins->op == SLP_OP_SUB);
        }
        else if (ins->op == SLP_OP_FMA)
        {
            _ifma_add_term(o, &w, s[2], 0);
            _ifma_add_product(o, &w, s[0], s[1], 0);
        }
        /* (else a product, which waits) */
    }
    else if (ins->op == SLP_OP_ADD || ins->op == SLP_OP_SUB)
    {
        _cols_operand(o, &w, s[0]);
        _cols_operand(o, &y, s[1]);
        if (ins->op == SLP_OP_SUB)
            _cols_negate(o, &y);
        _cols_add(o, &w, &y);
    }
    else
    {
        _cols_product(o, &w, s[0], s[(ins->op == SLP_OP_SQR) ? 0 : 1]);
        if (ins->op == SLP_OP_FMA)
        {
            _cols_operand(o, &y, s[2]);
            _cols_add(o, &w, &y);
        }
    }

    w.fold = 0;
    if (o->wide[ins->out0] != NULL)
        *o->wide[ins->out0] = w;
    else
        o->map[ins->out0] = _cols_reduce(o, &w);
}

/* Doubles ********************************************************************/

int
_slp_lower_has_doubles(ulong n)
{
    return n > UINT32_MAX && n < (UWORD(1) << 50) && (n & (n - 1)) != 0;
}

static slp_val
_double(slp_lower_struct * o, double x)
{
    return _lanes(o, slp_const_main(o->q, &x));
}

/* The most |l| may be in a _dbl_struct: with r = x - q n of the head of the file, h - q n is r less
 * what l stands for, and is to fit 53 bits. */
static ulong
_dbl_limit(const slp_lower_struct * o)
{
    return (UWORD(1) << 53) - 2 * o->n;
}

/* The most |x - q n| is, for |x| at most (n - 1)^2 + b, where q is what x times a rounded 1 / n
 * is rounded to, x being rounded before (each making it x times 1 + e, |e| <= u): twice it is at most
 * n + x 2^-50 + 1/4; or if x is not, n + x 2^-51 + 1/4. */
static ulong
_dbl_rest(const slp_lower_struct * o, ulong b, int rounded)
{
    int s = rounded ? 50 : 51;
    ulong hi, lo;

    umul_ppmm(hi, lo, o->n - 1, o->n - 1);
    add_ssaaaa(hi, lo, hi, lo, UWORD(0), b);
    add_ssaaaa(hi, lo, hi, lo, UWORD(0), UWORD(1) << (s - 2));
    return (o->n + ((hi << (64 - s)) | (lo >> s))) / 2;
}

/* The most an exact product differs from what it is rounded to. */
static ulong
_dbl_error(const slp_lower_struct * o)
{
    int bits = 2 * FLINT_BIT_COUNT(o->n);

    return (bits <= 53) ? 0 : UWORD(1) << (bits - 54);
}

/* The most |l + e| may be. */
static ulong
_dbl_most(const slp_lower_struct * o, const _dbl_struct * x)
{
    return FLINT_MAX(x->neg, x->pos) + (x->has_e ? _dbl_error(o) : 0);
}

/* x of no terms */
static void
_dbl_zero(_dbl_struct * x)
{
    x->has_h = x->sub_h = x->sub_l = x->has_l = x->has_e = x->sub_e = 0;
    x->h = x->l = x->e = x->f = SLP_NONE;
    x->neg = x->pos = 0;
    x->m = 0;
}

/* In what follows q is only added to if make: else the bounds alone are set, as they are then. */

/* v - round(f m) n */
static slp_val
_dbl_minus(slp_lower_struct * o, slp_val v, slp_val f, double m)
{
    slp_ptr q = o->q;

    return slp_fma(q, slp_neg(q, slp_round(q, slp_mul(q, f, _double(o, m)))), _n(o), v);
}

/* Adds v to l, or subtracts it if sub, where that is in [-neg, pos]. */
static void
_dbl_term(slp_lower_struct * o, _dbl_struct * x, slp_val v, int sub, ulong neg, ulong pos, int make)
{
    if (!x->has_l)
    {
        x->l = v;
        x->sub_l = sub;
        x->has_l = 1;
    }
    else if (make)
        x->l = (x->sub_l == sub) ? slp_add(o->q, x->l, v) : slp_sub(o->q, x->l, v);
    x->neg += neg;
    x->pos += pos;
    FLINT_ASSERT(_dbl_most(o, x) <= _dbl_limit(o));
}

/* e made a part of l */
static void
_dbl_exact(slp_lower_struct * o, _dbl_struct * x, int make)
{
    if (!x->has_e)
        return;
    x->has_e = 0;
    _dbl_term(o, x, x->e, x->sub_e, _dbl_error(o), _dbl_error(o), make);
}

/* l made less than n / 2 + 3 */
static void
_dbl_small(slp_lower_struct * o, _dbl_struct * x, int make)
{
    _dbl_exact(o, x, make);
    if (make)
        x->l = _dbl_minus(o, x->l, x->l, 1.0 / (double) o->n);
    x->neg = x->pos = o->n / 2 + 2;
}

/* h made a part of l */
static void
_dbl_low(slp_lower_struct * o, _dbl_struct * x, int make)
{
    ulong b = _dbl_rest(o, 0, 0) + _dbl_error(o);

    if (!x->has_h)
        return;
    if (_dbl_most(o, x) + b > _dbl_limit(o))
        _dbl_small(o, x, make);
    _dbl_exact(o, x, make);
    x->has_h = 0;
    _dbl_term(o, x, make ? _dbl_minus(o, x->h, x->f, x->m) : SLP_NONE, x->sub_h, b, b, make);
}

/* Adds y to x, or subtracts it if sub; y is changed. */
static void
_dbl_add(slp_lower_struct * o, _dbl_struct * x, _dbl_struct * y, int sub, int make)
{
    if (x->has_h && y->has_h)
        _dbl_low(o, y, make);
    if (y->has_h)
    {
        /* (with what y was rounded by l may be too much, though not without) */
        if (_dbl_most(o, x) + (y->has_e ? _dbl_error(o) : 0) > _dbl_limit(o))
            _dbl_small(o, x, make);
        x->has_h = 1;
        x->h = y->h;
        x->f = y->f;
        x->m = y->m;
        x->sub_h = y->sub_h ^ sub;
        x->has_e = y->has_e;
        x->e = y->e;
        x->sub_e = y->sub_e ^ sub;
        y->has_e = 0;
    }
    if (_dbl_most(o, x) + _dbl_most(o, y) > _dbl_limit(o))
        _dbl_small(o, (_dbl_most(o, x) > _dbl_most(o, y)) ? x : y, make);
    if (_dbl_most(o, x) + _dbl_most(o, y) > _dbl_limit(o))
        _dbl_small(o, (_dbl_most(o, x) > _dbl_most(o, y)) ? x : y, make);
    if (y->has_l)
        _dbl_term(o, x, y->l, y->sub_l ^ sub, sub ? y->pos : y->neg,
            sub ? y->neg : y->pos, make);
}

/* v of p */
static void
_dbl_operand(slp_lower_struct * o, _dbl_struct * x, slp_val v, int make)
{
    if (o->late[v] != NULL)
    {
        *x = *o->late[v];
        return;
    }
    _dbl_zero(x);
    _dbl_term(o, x, make ? _map(o, v) : SLP_NONE, 0, 0, o->n - 1, make);
}

/* a b of p, or a w if b is SLP_NONE.  (What is left of it is h - a b, one instruction on
 * every target.) */
static void
_dbl_product(slp_lower_struct * o, _dbl_struct * x, slp_val a, slp_val b, ulong w, int make)
{
    slp_ptr q = o->q;

    _dbl_zero(x);
    x->has_h = x->has_e = x->sub_e = 1;
    if (make)
    {
        int cst = (b == SLP_NONE);

        if (!cst && _is_const(o->p, a))
            FLINT_SWAP(slp_val, a, b);
        if (!cst && _is_const(o->p, b))
        {
            w = _const(o, b);
            cst = 1;
        }
        a = _map(o, a);
        b = (b == SLP_NONE) ? _limb(o, w) : _map(o, b);
        x->h = (a == b) ? slp_sqr(q, a) : slp_mul(q, a, b);
        x->f = cst ? a : x->h;
        x->m = (cst ? (double) w : 1.0) / (double) o->n;
        x->e = slp_fma(q, slp_neg(q, a), b, x->h);
    }
}

/* x mod n */
static slp_val
_dbl_reduce(slp_lower_struct * o, _dbl_struct * x)
{
    slp_ptr q = o->q;
    ulong n = o->n;
    slp_val zero, l;
    int k, sub_l;

    if (x->has_h)
    {
        ulong b = _dbl_rest(o, 0, 0) + _dbl_error(o);

        if (x->has_l && _dbl_most(o, x) + b >= n)
        {
            /* with l in the quotient, less what of it does not fit */
            if (_dbl_rest(o, _dbl_most(o, x), 1) >= n)
                _dbl_small(o, x, 1);
            b = _dbl_rest(o, _dbl_most(o, x), 1);
            /* (e is added first for fewer registers) */
            l = x->l;
            sub_l = x->sub_l;
            _dbl_exact(o, x, 1);
            x->f = (x->sub_h == sub_l) ? slp_add(q, x->h, l) : slp_sub(q, x->h, l);
            x->m = 1.0 / (double) n;
        }
        else
            b += _dbl_most(o, x);
        FLINT_ASSERT(b < n);
        _dbl_exact(o, x, 1);
        x->has_h = 0;
        x->neg = x->pos = 0;
        _dbl_term(o, x, _dbl_minus(o, x->h, x->f, x->m), x->sub_h, b, b, 1);
    }

    /* now l is in [-neg, pos]: less k n, in [-n, n), or that by a quotient */
    if (x->neg == 0 && x->pos < n && !x->sub_l)
        return x->l;
    k = (x->pos < n) ? 0 : (int) ((x->pos - n) / n + 1);
    if (x->neg + (ulong) k * n > n)
        _dbl_small(o, x, 1);
    else if (k != 0)
    {
        slp_val c = _double(o, (x->sub_l ? -1.0 : 1.0) * (double) k * (double) n);

        x->l = x->sub_l ? slp_sub(q, c, x->l) : slp_sub(q, x->l, c);
        x->sub_l = 0;
    }
    /* (by an AND and no blend, which can take more) */
    zero = _double(o, 0.0);
    if (x->sub_l)
        return slp_sub(q, slp_sel(q, slp_lt(q, zero, x->l), _n(o), zero), x->l);
    return slp_add(q, x->l, slp_sel(q, slp_lt(q, x->l, zero), _n(o), zero));
}

/* The terms that a chain h adds in an iteration as one, h->sum.l, at most h->add, small enough
 * for 4 iterations or more. */
static void
_dbl_iteration(slp_lower_struct * o, _halved_struct * h, int make)
{
    _dbl_low(o, &h->sum, make);
    if (_dbl_most(o, &h->sum) > (_dbl_limit(o) - o->n) / 4)
        _dbl_small(o, &h->sum, make);
    h->add = FLINT_MAX(_dbl_most(o, &h->sum), 1);
}

/* A ring op, or a product by the constant w if ins has a count; returns 0 if it is of a
 * chain, whose sum has it then, else sets x to what it is. */
static int
_dbl_op(slp_lower_struct * o, _dbl_struct * x, slp_ins_srcptr ins, ulong w, int make)
{
    const uint32_t * s = ins->in;
    _halved_struct * h = o->halved[ins->out0];
    _dbl_struct y;
    int k;

    switch (ins->op)
    {
        case SLP_OP_ADD:
        case SLP_OP_SUB:
            if (h != NULL)
            {
                k = (o->halved[s[0]] == h) ? 1 : 0;
                _dbl_operand(o, &y, s[k], make);
                _dbl_add(o, &h->sum, &y, ins->op == SLP_OP_SUB, make);
                return 0;
            }
            _dbl_operand(o, x, s[0], make);
            _dbl_operand(o, &y, s[1], make);
            _dbl_add(o, x, &y, ins->op == SLP_OP_SUB, make);
            return 1;

        case SLP_OP_NEG:
            _dbl_zero(x);
            _dbl_operand(o, &y, s[0], make);
            _dbl_add(o, x, &y, 1, make);
            return 1;

        case SLP_OP_MUL:
        case SLP_OP_SQR:
        case SLP_OP_FMA:
            _dbl_product(o, x, s[0], s[(ins->op == SLP_OP_SQR) ? 0 : 1], 0, make);
            if (h != NULL)
            {
                _dbl_add(o, &h->sum, x, 0, make);
                return 0;
            }
            if (ins->op == SLP_OP_FMA)
            {
                _dbl_operand(o, &y, s[2], make);
                _dbl_add(o, x, &y, 0, make);
            }
            return 1;

        default:
            _dbl_product(o, x, s[0], SLP_NONE, w, make);
            return 1;
    }
}

/* Whether ins is an op that _dbl_op does. */
static int
_dbl_does(slp_srcptr p, slp_ins_srcptr ins)
{
    return _is_ring(p, ins) || (ins->op == SLP_OP_DIV_2EXP && p->vals[ins->in[0]].type == SLP_MAIN);
}

/* The chains of the loop from b to ix, now that what they add is known: carried as one
 * value, of n - 1 at most at first, over as many iterations as it fits. */
static void
_dbl_chains(slp_lower_struct * o, slong b, slong ix)
{
    slp_srcptr p = o->p;
    slp_ins_srcptr begin = p->ins + b;
    ulong trip = (ulong) FLINT_MAX(_most(o, _slots(p, begin)[0]), 0), most = UWORD_MAX;
    slong nr = begin->nr_out - 1, k;

    for (k = 0; k < nr; k++)
        if (o->halved[begin->out0 + 1 + k] != NULL)
        {
            _halved_struct * h = o->halved[begin->out0 + 1 + k];

            _dbl_iteration(o, h, 0);
            most = FLINT_MIN(most, (_dbl_limit(o) - o->n) / h->add);
        }
    if (trip > most)
    {
        o->pieces[b] = _slp_arena_alloc(o->ar, sizeof(_piece_struct));
        o->pieces[b]->k = FLINT_MIN(FLINT_BIT_COUNT(most) - 1, 30);
        trip = UWORD(1) << o->pieces[b]->k;
    }

    for (k = 0; k < nr; k++)
    {
        _halved_struct * h = o->halved[begin->out0 + 1 + k];
        slp_val v = p->ins[ix].out0 + k;

        if (h == NULL)
            continue;
        h->trip = trip;
        /* (what it leaves; after each block it is made less than n / 2 + 3) */
        _dbl_zero(&h->left);
        h->left.has_l = 1;
        h->left.neg = h->left.pos = o->n - 1 + ((o->pieces[b] != NULL) ? 0 : trip * h->add);
        if (_is_term(o, v, o->block[ix]))
        {
            o->late[v] = _slp_arena_alloc(o->ar, sizeof(_dbl_struct));
            *o->late[v] = h->left;
        }
    }
}

/* Sets o->late for the values not to be reduced, and o->halved for chains. */
static void
_dbl_analyse(slp_lower_struct * o)
{
    slp_srcptr p = o->p;
    slong ix, k;

    _uses(o);
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        slp_val r = ins->out0;
        _dbl_struct x;

        _facts(o, ix);
        if (ins->op == SLP_OP_LOOP_BEGIN)
        {
            _find_chains(o, ix);
            for (k = 0; k + 1 < ins->nr_out; k++)
            {
                slp_val c = r + 1 + k, v;
                _halved_struct * h;

                if (o->acc[c] == NULL)
                    continue;
                h = _slp_arena_alloc(o->ar, sizeof(_halved_struct));
                memset(h, 0, sizeof(_halved_struct));
                h->has_lo[0] = 1;
                _dbl_zero(&h->sum);
                for (v = c; v != SLP_NONE; v = _chain_next(o, v, ix))
                    o->halved[v] = h;
            }
        }
        else if (ins->op == SLP_OP_LOOP_END)
            _dbl_chains(o, _begin(p, ins), ix);
        else if (_dbl_does(p, ins) && _dbl_op(o, &x, ins, 0, 0) && _is_term(o, r, o->block[ix]))
        {
            o->late[r] = _slp_arena_alloc(o->ar, sizeof(_dbl_struct));
            *o->late[r] = x;
        }
    }
}

/* Loops **********************************************************************/

/* The values that h is carried in, to s, or set to those of s; returns how many. */
static slong
_halved_get(slp_val * s, const _halved_struct * h)
{
    slong n = 0;
    int k;

    for (k = 0; k < 3; k++)
    {
        if (h->has_lo[k])
            s[n++] = h->lo[k];
        if (h->has_hi[k])
            s[n++] = h->hi[k];
    }
    return n;
}

static slong
_halved_set(_halved_struct * h, const slp_val * s)
{
    slong n = 0;
    int k;

    for (k = 0; k < 3; k++)
    {
        if (h->has_lo[k])
            h->lo[k] = s[n++];
        if (h->has_hi[k])
            h->hi[k] = s[n++];
    }
    return n;
}

/* h as it is where the loop begins with v. */
static void
_halved_start(slp_lower_struct * o, _halved_struct * h, slp_val v)
{
    int k;

    if (o->dbl)
    {
        h->lo[0] = v;
        _dbl_zero(&h->sum);
        return;
    }
    for (k = 0; k < 3; k++)
        h->lo[k] = h->hi[k] = _limb(o, 0);
    h->lo[0] = v;
    h->t52[0] = h->t52[1] = SLP_NONE;
    if (h->has_hi[0])
        h->hi[0] = _shr(o, v, 32);
}

/* The sums of folds lanes of x each. */
static slp_val
_fold(slp_lower_struct * o, slp_val x, int folds)
{
    int w = o->q->vals[x].lanes, j;
    uint8_t lane[2][256];

    for ( ; folds > 1; folds /= 2)
    {
        slp_val y;

        w /= 2;
        for (j = 0; j < w; j++)
        {
            lane[0][j] = (uint8_t) j;
            lane[1][j] = (uint8_t) (w + j);
        }
        slp_fit_length(o->q, 3, 3, 0);
        y = slp_perm(o->q, x, lane[0], w);
        x = slp_add(o->q, y, slp_perm(o->q, x, lane[1], w));
    }
    return x;
}

/* h mod n, where the loop ends, and of blocks with what it was before; the lanes that are
 * added up after the loop already are. */
static slp_val
_halved_reduce(slp_lower_struct * o, _halved_struct * h)
{
    _wide_struct w;
    int radix = o->radix, k;
    slp_val r;

    for (k = 0; k < 3 && h->folds > 1; k++)
    {
        if (h->has_lo[k])
            h->lo[k] = _fold(o, h->lo[k], h->folds);
        if (h->has_hi[k])
            h->hi[k] = _fold(o, h->hi[k], h->folds);
    }
    o->lanes /= h->folds;
    slp_fit_length(o->q, NR_ROOM_INS, NR_ROOM_VALS, 0);
    if (h->base != SLP_NONE)
    {
        h->lo[0] = slp_add(o->q, h->lo[0], h->base);
        if (h->has_hi[0])
            h->hi[0] = slp_add(o->q, h->hi[0], _shr(o, h->base, 32));
    }
    /* (what was not made: it is 0 in as many lanes) */
    if (o->ifma && h->folds > 1 && !h->has_lo[1])
        h->lo[1] = _limb(o, 0);

    w.nr = 0;
    w.fold = 0;
    mpn_mul_1(w.bound, h->inc, NR_BOUND, h->trip);
    mpn_add_1(w.bound, w.bound, NR_BOUND, o->n - 1);

    if (h->products == 0 && !h->has_hi[0])
        return _reduce(o, h->lo, 1, w.bound);
    if (o->ifma)
        return _ifma_reduce(o, h->lo[0], h->most[0][0] * h->trip + o->n - 1, h->lo[1],
            h->most[1][0] * h->trip, w.bound);

    o->radix = 32;
    for (k = 0; k < 3; k++)
    {
        ulong x = (k == 0) ? o->n - 1 : 0;

        if (!h->has_lo[k])
            continue;
        FLINT_ASSERT(h->has_hi[k] || _halved_low(o, h, k, h->trip));
        if (h->has_hi[k])
        {
            /* (less than 2^31 terms below 2^32) */
            ulong b = (h->nr[k] * h->trip + 1) * UINT32_MAX;

            _col_add(o, &w, k, slp_sub(o->q, h->lo[k], _shl(o, h->hi[k], 32)), b);
            _col_add(o, &w, k + 1, h->hi[k], b);
        }
        else
            _col_add(o, &w, k, h->lo[k], h->most[k][0] * h->trip + x);
    }
    r = _cols_reduce(o, &w);
    o->radix = radix;
    return r;
}

/* A sum with operands or a result not reduced. */
static void
_lower_sum(slp_lower_struct * o, slp_ins_srcptr ins)
{
    slp_ptr q = o->q;
    const uint32_t * s = ins->in;
    _wide_struct t[3], * r;
    const _wide_struct * x, * y = NULL;

    if (o->radix != 0 && o->cols[ins->out0])
    {
        _lower_cols(o, ins);
        return;
    }

    if (ins->op == SLP_OP_ADD || ins->op == SLP_OP_SUB)
    {
        x = _operand(o, s[0], t);
        y = _operand(o, s[1], t + 1);
        if (ins->op == SLP_OP_SUB)
        {
            _wide_negate(o, t + 2, y);
            y = t + 2;
        }
    }
    else
    {
        slp_val a = _map(o, s[0]), b = (ins->op == SLP_OP_SQR) ? a : _map(o, s[1]);

        _bound_product(t[0].bound, o, s[0], s[(ins->op == SLP_OP_SQR) ? 0 : 1]);
        t[0].nr = _bound_size(o, t[0].bound);
        if (t[0].nr == 1)
            t[0].limb[0] = slp_mul(q, a, b);
        else
            slp_mulfull(q, t[0].limb, t[0].limb + 1, a, b);
        x = t;
        if (ins->op == SLP_OP_FMA)
            y = _operand(o, s[2], t + 1);
    }

    r = o->wide[ins->out0];

    /* (a product alone, not reduced) */
    if (y == NULL)
    {
        int i;

        for (i = 0; i < r->nr; i++)
            r->limb[i] = (i < x->nr) ? x->limb[i] : _limb(o, 0);
        return;
    }

    if (r != NULL)
    {
        slp_val carry = _wide_add(o, r, x, y);

        /* (for _slp_unroll, of what a loop carries in two limbs of 64 bits) */
        if (o->acc[ins->out0] != NULL && r->nr == 2 && !r->fold && o->w == 64 && o->lanes == 1)
            slp_assume(q, slp_not(q, carry));
        if (r->fold)
            r->limb[1] = _correct(o, r->limb[1]);
    }
    else
    {
        _wide_struct u;

        mpn_add_n(u.bound, x->bound, y->bound, NR_BOUND);
        u.nr = _bound_size(o, u.bound);
        _wide_add(o, &u, x, y);
        if (o->kmax != 0)
            o->map[ins->out0] = _loose_reduce(o, u.limb, u.nr, u.bound, o->loose[ins->out0], o->mult + ins->out0, 1);
        else
            o->map[ins->out0] = _reduce(o, u.limb, u.nr, u.bound);
    }
}

/* A ring op for n = 2^k. */
static int
_lower_mask(slp_lower_struct * o, slp_ins_srcptr ins)
{
    slp_ptr q = o->q;
    slp_val a[3], r;
    ulong w;
    int k;

    for (k = 0; k < ins->nr_in && k < 3; k++)
        a[k] = (o->wide[ins->in[k]] != NULL) ? o->wide[ins->in[k]]->limb[0] : _map(o, ins->in[k]);

    switch (ins->op)
    {
        case SLP_OP_ADD: r = slp_add(q, a[0], a[1]); break;
        case SLP_OP_SUB: r = slp_sub(q, a[0], a[1]); break;
        case SLP_OP_NEG: r = slp_neg(q, a[0]); break;
        case SLP_OP_MUL: r = slp_mul(q, a[0], a[1]); break;
        case SLP_OP_SQR: r = slp_mul(q, a[0], a[0]); break;
        case SLP_OP_FMA: r = slp_fma(q, a[0], a[1], a[2]); break;
        default:
            if (!_power_of_2(&w, o, ins->in[1], 0))
                return SLP_ERR_UNSUPPORTED;
            r = slp_mul(q, a[0], _limb(o, w));
    }

    if (o->wide[ins->out0] != NULL)
        o->wide[ins->out0]->limb[0] = r;
    else
        o->map[ins->out0] = _mask(o, r);
    return SLP_SUCCESS;
}

/* What value k that the loop at begin carries is, where it is carried or left, from the
 * values s of q; returns how many it takes.  where is the value of p it is then. */
static slong
_carried(slp_lower_struct * o, slp_ins_srcptr begin, slong k, slp_val where, const slp_val * s)
{
    slp_val c = begin->out0 + 1 + k;
    const _wide_struct * w = o->wide[c];
    int i;

    if (o->halves && o->halved[c] != NULL && where == c)
        return _halved_set(o->halved[c], s);
    if (o->dbl && o->halved[c] != NULL)
    {
        _dbl_struct x = o->halved[c]->left;

        slp_fit_length(o->q, NR_ROOM_INS, NR_ROOM_VALS, 0);
        o->lanes = o->p->vals[where].lanes;
        x.l = s[0];
        if (o->late[where] != NULL)
            *o->late[where] = x;
        else
            o->map[where] = _dbl_reduce(o, &x);
        return 1;
    }
    if (w == NULL)
    {
        o->map[where] = s[0];
        if (o->kmax != 0 && o->p->vals[where].type == SLP_MAIN)
        {
            /* (what it is below as it is carried) */
            ulong m = 1 + o->loose[c];

            slp_fit_length(o->q, NR_ROOM_INS, NR_ROOM_VALS, 0);
            o->lanes = o->p->vals[where].lanes;
            o->map[where] = _below(o, s[0], &m, 1 + o->loose[where], 1);
            o->mult[where] = m;
        }
        return 1;
    }

    if (o->wide[where] != NULL)
        for (i = 0; i < w->nr; i++)
            o->wide[where]->limb[i] = s[i];
    else
    {
        slp_fit_length(o->q, NR_ROOM_INS, NR_ROOM_VALS, 0);
        o->lanes = o->p->vals[where].lanes;
        if (o->kmax != 0)
            o->map[where] = _loose_reduce(o, s, w->nr, w->bound, o->loose[where], o->mult + where, 1);
        else
            o->map[where] = (o->red == RED_MASK) ? _mask(o, s[0]) : _reduce(o, s, w->nr, w->bound);
    }
    return w->nr;
}

/* The loop of n values t that is the LOOP_BEGIN ins, of len iterations. */
static slp_loop
_begin_loop(slp_lower_struct * o, slp_ins_srcptr ins, slp_val len, int32_t min, int32_t mult, slong n, const slp_val * t)
{
    slp_loop l;

    slp_fit_length(o->q, 1, 1 + n, 3 + n);
    l = slp_loop_begin(o->q, len, min, mult, n, t);
    o->q->ins[o->q->nr_ins - 1].flags = ins->flags;
    return l;
}

/* A LOOP_BEGIN, the wide values it carries as their limbs, or sums if they are in
 * halves, the others as they are; t and u have room for the operands. */
static void
_lower_loop_begin(slp_lower_struct * o, slong ix, slp_val * t, slp_val * u)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slp_ins_srcptr ins = p->ins + ix;
    const uint32_t * s = _slots(p, ins);
    slong nr = ins->nr_out - 1, k, m, n = 0;
    int32_t min = (int32_t) s[ins->nr_in], mult = (int32_t) s[ins->nr_in + 1];
    _piece_struct * c = o->halves ? o->pieces[ix] : NULL;
    slp_val len, base = SLP_NONE;
    slp_loop l;
    int i;

    for (k = 0; k < nr; k++)
    {
        const _wide_struct * w = o->wide[ins->out0 + 1 + k];

        slp_fit_length(q, NR_ROOM_INS, NR_ROOM_VALS, 0);
        o->lanes = p->vals[ins->out0 + 1 + k].lanes;
        if (c != NULL && o->halved[ins->out0 + 1 + k] != NULL && o->halved[ins->out0 + 1 + k]->folds > 1)
        {
            /* (it is 0) */
            o->lanes /= o->halved[ins->out0 + 1 + k]->folds;
            t[n++] = _limb(o, 0);
            continue;
        }
        t[n] = _map(o, s[1 + k]);
        if (o->kmax != 0 && p->vals[s[1 + k]].type == SLP_MAIN)
        {
            ulong m = o->mult[s[1 + k]];

            t[n] = _below(o, t[n], &m, 1 + o->loose[ins->out0 + 1 + k], 1);
        }
        n++;
        for (i = 1; w != NULL && i < w->nr; i++)
            t[n++] = _limb(o, 0);
    }
    len = _map(o, s[0]);

    if (c != NULL)
    {
        slp_val log = slp_const_z64(q, c->k), size = slp_const_z64(q, INT64_C(1) << c->k), one = slp_const_z64(q, 1);
        double x = _slp_loop_expected(ins);

        slp_fit_length(q, 8, 8, 0);
        c->outer = _begin_loop(o, ins, slp_add(q, slp_div_2exp(q, slp_sub(q, len, one), log), one),
            min > 0, 1, n, t);
        q->ins[q->nr_ins - 1].flags = 0;
        slp_loop_expect(q, c->outer, FLINT_MAX(1, x / ldexp(1.0, c->k)));
        slp_fit_length(q, 8, 8, 0);
        base = slp_mul_2exp(q, slp_loop_index(c->outer), log);
        len = slp_min(q, slp_sub(q, len, base), size);
        for (k = 0; k < n; k++)
            t[k] = slp_loop_carried(c->outer, k);
        /* (each block is of one iteration or more) */
        min = 1;
        mult = FLINT_MIN(mult & -mult, INT32_C(1) << FLINT_MIN(c->k, 30));
    }

    for (k = 0, m = 0, n = 0; k < nr; k++)
    {
        const _wide_struct * w = o->wide[ins->out0 + 1 + k];
        _halved_struct * h = o->halves ? o->halved[ins->out0 + 1 + k] : NULL;

        if (h != NULL)
        {
            slp_fit_length(q, NR_ROOM_INS, NR_ROOM_VALS, 0);
            o->lanes = p->vals[ins->out0 + 1 + k].lanes;
            /* (of blocks, what is reduced is of fewer lanes, and added after each) */
            h->base = (c != NULL && h->folds > 1) ? t[m] : SLP_NONE;
            _halved_start(o, h, (h->base == SLP_NONE) ? t[m] : _limb(o, 0));
            m++;
            n += _halved_get(u + n, h);
        }
        else
            for (i = 0; i < ((w == NULL) ? 1 : w->nr); i++)
                u[n++] = t[m++];
    }

    l = _begin_loop(o, ins, len, min, mult, n, u);
    o->ins[ix] = q->nr_ins - 1;
    if (c != NULL)
    {
        c->inner = l;
        if (_slp_loop_expected(ins) > ldexp(1.0, c->k))
            slp_loop_expect(q, l, ldexp(1.0, c->k));
    }
    slp_fit_length(q, 1, 1, 0);
    o->map[ins->out0] = (c == NULL) ? l.index : slp_add(q, slp_loop_index(l), base);
    for (k = 0; k < n; k++)
        u[k] = slp_loop_carried(l, k);
    for (k = 0, n = 0; k < nr; k++)
        n += _carried(o, ins, k, ins->out0 + 1 + k, u + n);
}

/* The LOOP_END of such a loop. */
static void
_lower_loop_end(slp_lower_struct * o, slong ix, slp_val * t, slp_val * u)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slp_ins_srcptr ins = p->ins + ix, begin = p->ins + _begin(p, ins);
    const uint32_t * s = _slots(p, ins);
    slong nr = begin->nr_out - 1, k, m, n = 0;
    _piece_struct * c = o->halves ? o->pieces[_begin(p, ins)] : NULL;
    slp_loop l;
    int i;

    for (k = 0; k < nr; k++)
    {
        const _wide_struct * w = o->wide[begin->out0 + 1 + k];
        _halved_struct * h = o->halves ? o->halved[begin->out0 + 1 + k] : NULL;

        o->lanes = p->vals[begin->out0 + 1 + k].lanes;
        if (h != NULL)
        {
            slp_fit_length(q, NR_ROOM_INS, NR_ROOM_VALS, 0);
            if (o->dbl)
            {
                _dbl_iteration(o, h, 1);
                t[n++] = h->sum.sub_l ? slp_sub(q, h->lo[0], h->sum.l) : slp_add(q, h->lo[0], h->sum.l);
                continue;
            }
            for (i = 0; i < 3; i++)
                _halved_flush(o, h, i, 1);
            for (i = 0; i < 2 && h->t52[0] != SLP_NONE; i++)
                h->lo[i] = slp_add(q, h->lo[i], h->t52[i]);
            n += _halved_get(t + n, h);
        }
        else if (w == NULL)
        {
            t[n] = _map(o, s[k]);
            if (o->kmax != 0 && p->vals[s[k]].type == SLP_MAIN)
            {
                ulong m = o->mult[s[k]];

                slp_fit_length(q, NR_ROOM_INS, NR_ROOM_VALS, 0);
                t[n] = _below(o, t[n], &m, 1 + o->loose[begin->out0 + 1 + k], 1);
            }
            n++;
        }
        else
            for (i = 0; i < w->nr; i++)
                t[n++] = o->wide[s[k]]->limb[i];
    }

    if (c != NULL)
        l = c->inner;
    else
    {
        l.index = o->map[begin->out0];
        l.nr_carried = n;
    }
    slp_fit_length(q, 1, n, 1 + n);
    slp_loop_end(q, l, t, u);

    for (k = 0, m = 0, n = 0; k < nr; k++)
    {
        const _wide_struct * w = o->wide[begin->out0 + 1 + k];
        _halved_struct * h = o->halves ? o->halved[begin->out0 + 1 + k] : NULL;

        if (h != NULL)
        {
            slp_fit_length(q, NR_ROOM_INS, NR_ROOM_VALS, 0);
            o->lanes = p->vals[begin->out0 + 1 + k].lanes;
            m += _halved_set(h, u + m);
            if (o->dbl)
            {
                _dbl_struct x = h->left;

                x.l = h->lo[0];
                if (c != NULL)
                    _dbl_small(o, &x, 1);
                t[n++] = x.l;
            }
            else
                t[n++] = _halved_reduce(o, h);
        }
        else
            for (i = 0; i < ((w == NULL) ? 1 : w->nr); i++)
                t[n++] = u[m++];
    }
    if (c != NULL)
    {
        slp_fit_length(q, 1, n, 1 + n);
        slp_loop_end(q, c->outer, t, t);
    }
    o->ins[ix] = q->nr_ins - 1;

    for (k = 0, n = 0; k < nr; k++)
    {
        slp_val c0 = begin->out0 + 1 + k, r = ins->out0 + k;
        const _wide_struct * w = o->wide[c0];
        ulong b[NR_BOUND];
        int folds;

        if (o->halves && o->halved[c0] != NULL && o->halved[c0]->folds > 1)
            r = _folded(o, r, ix, 1);
        else if (w != NULL && w->nr == 1 && o->wide[r] == NULL && (folds = _folds(o, ix, k)) > 1
                && (o->red == RED_MASK || (mpn_mul_1(b, w->bound, NR_BOUND, folds) == 0 && _bound_size(o, b) == 1)))
        {
            /* (one limb is added up as it is too) */
            slp_val x = _fold(o, t[n++], folds);

            r = _folded(o, r, ix, 1);
            slp_fit_length(q, NR_ROOM_INS, NR_ROOM_VALS, 0);
            o->lanes = p->vals[r].lanes;
            if (o->kmax != 0)
                o->map[r] = _loose_reduce(o, &x, 1, b, o->loose[r], o->mult + r, 1);
            else
                o->map[r] = (o->red == RED_MASK) ? _mask(o, x) : _reduce(o, &x, 1, b);
            continue;
        }
        n += _carried(o, begin, k, r, t + n);
    }
}

/* Programs over doubles ******************************************************/

/* Instruction ix, not on the ring: MAIN values that it stores or returns as words (raw[v]
 * is that of v, if it was loaded), and those that it loads made doubles. */
static void
_dbl_copy(slp_lower_struct * o, slong ix, uint32_t * t, slp_val * raw)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slp_ins_srcptr ins = p->ins + ix;
    const uint32_t * s = _slots(p, ins);
    int store = (ins->op == SLP_OP_STORE || ins->op == SLP_OP_STORE_IF), ret = (ins->op == SLP_OP_RETURN), k;
    slp_val old[2] = { SLP_NONE, SLP_NONE }, word[2];

    for (k = 0; k < ins->nr_in && k < (ret ? 2 : store); k++)
        if (s[k] != SLP_NONE && p->vals[s[k]].type == SLP_MAIN)
        {
            slp_fit_length(q, 4, 4, 0);
            old[k] = _map(o, s[k]);
            if (ret)
                word[k] = slp_get_z64(q, old[k]);
            else
                word[k] = (raw[s[k]] != SLP_NONE) ? raw[s[k]] : _slp_to_word(q, old[k]);
        }
    for (k = 0; k < 2; k++)
        if (old[k] != SLP_NONE)
            o->map[s[k]] = word[k];
    _copy(o, ix, t);
    for (k = 0; k < 2; k++)
        if (old[k] != SLP_NONE)
            o->map[s[k]] = old[k];

    if ((ins->op == SLP_OP_LOAD || ins->op == SLP_OP_LOAD_IF) && p->vals[ins->out0].type == SLP_MAIN)
    {
        slp_fit_length(q, 1, 1, 0);
        raw[ins->out0] = o->map[ins->out0];
        o->map[ins->out0] = _slp_from_word(q, raw[ins->out0]);
    }
}

/* _slp_lower_nmod for q over doubles */
static int
_lower_doubles(slp_t q, const slp_t p, slp_arena_ptr ar)
{
    slp_lower_struct o;
    slp_val * raw;
    slong ix, k, nr_slots = 4;
    uint32_t * t, * u;

    FLINT_ASSERT(_slp_ctx_nmod(p->ctx) == 64);
    if (!_slp_lower_has_doubles(NMOD_CTX(p->ctx).n) || (p->funcs != NULL && p->funcs->nr != 0))
        return SLP_ERR_UNSUPPORTED;

    memset(&o, 0, sizeof(o));
    o.q = q;
    o.p = p;
    o.w = 64;
    o.lanes = 1;
    o.top = UWORD_MAX;
    o.n = NMOD_CTX(p->ctx).n;
    o.norm = flint_clz(o.n);
    o.nv = SLP_NONE;
    o.dbl = o.halves = 1;
    o.gone = NULL;
    o.ar = ar;
    for (ix = 0; ix < p->nr_ins; ix++)
        nr_slots = FLINT_MAX(nr_slots, slp_ins_nr_slots(p->ins + ix));
    t = _slp_arena_alloc(ar, nr_slots * sizeof(uint32_t));
    u = _slp_arena_alloc(ar, nr_slots * sizeof(uint32_t));
    o.map = _slp_arena_alloc(ar, p->nr_vals * sizeof(slp_val));
    raw = _slp_arena_alloc(ar, p->nr_vals * sizeof(slp_val));
    o.ins = _slp_arena_alloc(ar, p->nr_ins * sizeof(uint32_t));
    o.wide = _slp_arena_alloc(ar, p->nr_vals * sizeof(_wide_struct *));
    o.acc = _slp_arena_alloc(ar, p->nr_vals * sizeof(_acc_struct *));
    o.late = _slp_arena_alloc(ar, p->nr_vals * sizeof(_dbl_struct *));
    o.halved = _slp_arena_alloc(ar, p->nr_vals * sizeof(_halved_struct *));
    o.use = _slp_arena_alloc(ar, p->nr_vals * sizeof(uint32_t));
    o.slot = _slp_arena_alloc(ar, p->nr_vals);
    o.nr_use = _slp_arena_alloc(ar, p->nr_vals);
    o.other = _slp_arena_alloc(ar, p->nr_vals);
    o.most = _slp_arena_alloc(ar, p->nr_vals * sizeof(int64_t));
    o.block = _slp_arena_alloc(ar, p->nr_ins * sizeof(uint32_t));
    o.fact = _slp_arena_alloc(ar, p->nr_ins * sizeof(_fact_struct));
    o.mark = _slp_arena_alloc(ar, p->nr_ins * sizeof(slong));
    o.pieces = _slp_arena_alloc(ar, p->nr_ins * sizeof(_piece_struct *));
    for (k = 0; k < p->nr_vals; k++)
    {
        o.map[k] = raw[k] = SLP_NONE;
        o.late[k] = NULL;
        o.halved[k] = NULL;
    }
    for (ix = 0; ix < p->nr_ins; ix++)
        o.pieces[ix] = NULL;
    _dbl_analyse(&o);

    slp_fit_length(q, 2 * p->nr_ins, 2 * p->nr_vals, p->nr_ext);
    _signature(&o);
    slp_fit_length(q, p->nr_args, p->nr_args, 0);
    for (k = 0; k < p->nr_args; k++)
        if (!p->args[k].is_array && p->vals[p->args[k].idx].type == SLP_MAIN)
            o.map[p->args[k].idx] = slp_set_z64(q, o.map[p->args[k].idx]);

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = ins->in;
        _dbl_struct x;
        ulong w = 0;

        if (ins->op == SLP_OP_LOOP_BEGIN)
        {
            _lower_loop_begin(&o, ix, t, u);
            continue;
        }
        if (ins->op == SLP_OP_LOOP_END)
        {
            _lower_loop_end(&o, ix, t, u);
            continue;
        }
        if (!_dbl_does(p, ins))
        {
            /* (no INV and no divisions, which may fail, and no SET_Z64) */
            if (ins->op == SLP_OP_SET_Z64 || (ins->op >= SLP_OP_ADD && ins->op < SLP_OP_BROADCAST
                    && p->vals[s[0]].type == SLP_MAIN && ins->op != SLP_OP_EQ && ins->op != SLP_OP_NE))
                return SLP_ERR_UNSUPPORTED;
            _dbl_copy(&o, ix, t, raw);
            continue;
        }

        if ((ins->op == SLP_OP_MUL_2EXP || ins->op == SLP_OP_DIV_2EXP)
                && !_power_of_2(&w, &o, s[1], ins->op == SLP_OP_DIV_2EXP))
            return SLP_ERR_UNSUPPORTED;
        /* (constants take of the same room) */
        slp_fit_length(q, NR_ROOM_INS, NR_ROOM_VALS, 0);
        o.lanes = p->vals[s[0]].lanes;
        if (!_dbl_op(&o, &x, ins, w, 1))
            continue;
        if (o.late[ins->out0] != NULL)
            *o.late[ins->out0] = x;
        else
            o.map[ins->out0] = _dbl_reduce(&o, &x);
    }

    return SLP_SUCCESS;
}

/* _slp_lower_nmod for q on limbs and p alone, a program or the body of a function */
static int
_lower_limbs(slp_t q, const slp_t p, int how, slp_arena_ptr ar)
{
    slp_lower_struct o;
    slong ix, k, nr_slots = 4, nr_vals = p->nr_vals;
    uint32_t * t, * u;

    /* (the arguments of q are those of p) */
    FLINT_ASSERT(_slp_ctx_nmod(p->ctx) != 0);
    FLINT_ASSERT(_slp_ctx_limb(q->ctx) == 64 || _slp_ctx_limb(q->ctx) == _slp_ctx_nmod(p->ctx)
            || (_slp_ctx_limb(q->ctx) == 32 && NMOD_CTX(p->ctx).n <= UINT32_MAX));
#if FLINT_WANT_ASSERT
    for (k = 0; k < p->nr_arrs; k++)
        FLINT_ASSERT(p->arrs[k].type != SLP_MAIN || 8 * _slp_arg_size(p, p->arrs[k].arg) <= _slp_ctx_limb(q->ctx));
#endif

    o.q = q;
    o.p = p;
    o.w = _slp_ctx_limb(q->ctx);
    o.lanes = 1;
    o.dbl = 0;
    o.kmax = 0;
    o.top = UWORD_MAX >> (64 - o.w);
    o.n = NMOD_CTX(p->ctx).n;
    o.norm = o.w - FLINT_BIT_COUNT(o.n);
    o.ninv = NMOD_CTX(p->ctx).ninv >> (64 - o.w);
    o.max_wide = (o.w == 64) ? 3 : 4;
    o.nv = SLP_NONE;
    o.signs = ((how & SLP_LOWER_SIGNS) && o.w == 64 && o.norm != 0);
    o.ifma = ((how & SLP_LOWER_IFMA) && o.w == 64 && _slp_lower_has_ifma(o.n));
    o.halves = ((how & SLP_LOWER_HALVES) && o.w == 64 && (o.n & (o.n - 1)) != 0) || o.ifma;
    o.radix = o.ifma ? 52 : (o.halves && o.n > UINT32_MAX && o.norm >= 2) ? FLINT_MAX((65 - o.norm) / 2, 24) : 0;
    o.piece = (how >> 8) & 31;
    o.halved = NULL;
    o.pieces = NULL;
    o.ar = ar;
    _choose(&o);

    for (ix = 0; ix < p->nr_ins; ix++)
        nr_slots = FLINT_MAX(nr_slots, slp_ins_nr_slots(p->ins + ix));

    o.map = _slp_arena_alloc(ar, p->nr_vals * sizeof(slp_val));
    o.ins = _slp_arena_alloc(ar, p->nr_ins * sizeof(uint32_t));
    /* (a value carried may take MAX_CARRIED of them) */
    t = _slp_arena_alloc(ar, MAX_CARRIED * nr_slots * sizeof(uint32_t));
    u = _slp_arena_alloc(ar, MAX_CARRIED * nr_slots * sizeof(uint32_t));
    o.wide = _slp_arena_alloc(ar, nr_vals * sizeof(_wide_struct *));
    o.acc = _slp_arena_alloc(ar, nr_vals * sizeof(_acc_struct *));
    o.use = _slp_arena_alloc(ar, nr_vals * sizeof(uint32_t));
    o.slot = _slp_arena_alloc(ar, nr_vals);
    o.nr_use = _slp_arena_alloc(ar, nr_vals);
    o.other = _slp_arena_alloc(ar, nr_vals);
    o.most = _slp_arena_alloc(ar, nr_vals * sizeof(int64_t));
    o.block = _slp_arena_alloc(ar, p->nr_ins * sizeof(uint32_t));
    /* (an instruction teaches one at most, one side being a constant) */
    o.fact = _slp_arena_alloc(ar, p->nr_ins * sizeof(_fact_struct));
    o.mark = _slp_arena_alloc(ar, p->nr_ins * sizeof(slong));
    o.nr_facts = 0;
    o.gone = _slp_arena_alloc(ar, FLINT_MAX(p->nr_ins, 1));
    memset(o.gone, 0, p->nr_ins);
    if (o.halves)
    {
        o.halved = _slp_arena_alloc(ar, FLINT_MAX(nr_vals, 1) * sizeof(_halved_struct *));
        o.pieces = _slp_arena_alloc(ar, FLINT_MAX(p->nr_ins, 1) * sizeof(_piece_struct *));
        o.stack = _slp_arena_alloc(ar, (nr_vals + 2) * sizeof(ulong));
        for (k = 0; k < nr_vals; k++)
            o.halved[k] = NULL;
        for (ix = 0; ix < p->nr_ins; ix++)
            o.pieces[ix] = NULL;
    }
    _analyse(&o);
    if (o.radix != 0)
    {
        o.cols = _slp_arena_alloc(ar, FLINT_MAX(nr_vals, 1));
        _columns(&o);
    }
    o.mult = _slp_arena_alloc(ar, FLINT_MAX(nr_vals, 1) * sizeof(ulong));
    o.loose = _slp_arena_alloc(ar, FLINT_MAX(nr_vals, 1));
    o.limit = _slp_arena_alloc(ar, FLINT_MAX(nr_vals, 1) * sizeof(ulong));
    o.nr_saved = o.again = 0;
    _loose_analyse(&o);

    for (k = 0; k < p->nr_vals; k++)
        o.map[k] = SLP_NONE;

    slp_fit_length(q, 2 * p->nr_ins, 2 * p->nr_vals, p->nr_ext);
    _signature(&o);

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = ins->in;
        slp_val a, b;

        if (o.gone[ix])
            continue;
        if (ins->op == SLP_OP_LOOP_BEGIN)
        {
            _lower_loop_begin(&o, ix, t, u);
            continue;
        }
        if (ins->op == SLP_OP_LOOP_END)
        {
            _lower_loop_end(&o, ix, t, u);
            continue;
        }

        /* the ops that depend on the ring have MAIN operands first */
        if (ins->op < SLP_OP_ADD || ins->op >= SLP_OP_BROADCAST || p->vals[s[0]].type != SLP_MAIN)
        {
            /* (or make one from a Z64, which is not defined over Z/nZ) */
            if (ins->op == SLP_OP_SET_Z64)
                return SLP_ERR_UNSUPPORTED;
            _copy(&o, ix, t);
            continue;
        }

        /* (constants take of the same room) */
        slp_fit_length(q, NR_ROOM_INS, NR_ROOM_VALS, 0);
        o.lanes = p->vals[s[0]].lanes;

        if (o.kmax != 0 && _is_plain(&o, ins))
        {
            a = _loose_op(&o, ins, 1);
            if (a == SLP_NONE)
                return SLP_ERR_UNSUPPORTED;
            o.map[ins->out0] = a;
            continue;
        }

        if (o.kmax != 0 && _is_sum(&o, ins))
            _loose_sum(&o, ins, 1);

        if (_is_ring(p, ins))
        {
            if (o.halves && o.halved[ins->out0] != NULL)
            {
                /* (its terms are made with it) */
                if (o.acc[ins->out0] != NULL)
                    _halved_terms(&o, o.halved[ins->out0], ins, 1);
                continue;
            }
            if (o.red == RED_MASK)
            {
                if (_lower_mask(&o, ins) != SLP_SUCCESS)
                    return SLP_ERR_UNSUPPORTED;
                continue;
            }
            if (o.wide[ins->out0] != NULL
                    || ((ins->op == SLP_OP_ADD || ins->op == SLP_OP_SUB || ins->op == SLP_OP_FMA)
                        && (o.wide[s[ins->nr_in - 1]] != NULL || o.wide[s[0]] != NULL)))
            {
                _lower_sum(&o, ins);
                if (o.kmax != 0)
                    _loose_restore(&o);
                continue;
            }
        }

        switch (ins->op)
        {
            case SLP_OP_EQ:
            case SLP_OP_NE:
                _copy(&o, ix, t);
                continue;

            case SLP_OP_ADD:
                a = _map(&o, s[0]);
                a = _add(&o, a, _map(&o, s[1]));
                break;

            case SLP_OP_SUB:
                a = _map(&o, s[0]);
                a = _sub(&o, a, _map(&o, s[1]));
                break;

            case SLP_OP_NEG:
                a = _neg(&o, _map(&o, s[0]));
                break;

            case SLP_OP_MUL:
                if (_is_const(p, s[1]))
                    a = _mul_const(&o, _map(&o, s[0]), _const(&o, s[1]));
                else if (_is_const(p, s[0]))
                    a = _mul_const(&o, _map(&o, s[1]), _const(&o, s[0]));
                else
                    a = _muladd(&o, _map(&o, s[0]), _map(&o, s[1]), SLP_NONE);
                break;

            case SLP_OP_SQR:
                a = _map(&o, s[0]);
                a = _muladd(&o, a, a, SLP_NONE);
                break;

            case SLP_OP_FMA:
                a = _map(&o, s[0]);
                b = _map(&o, s[1]);
                if (o.ifma && o.lanes > 1 && (_is_const(p, s[0]) || _is_const(p, s[1])))
                {
                    int k1 = _is_const(p, s[1]);

                    a = _ifma_mul_const(&o, k1 ? a : b, _const(&o, s[k1]), _map(&o, s[2]));
                    break;
                }
                a = _muladd(&o, a, b, _map(&o, s[2]));
                break;

            case SLP_OP_MUL_2EXP:
            case SLP_OP_DIV_2EXP:
            {
                ulong w;

                if (!_power_of_2(&w, &o, s[1], ins->op == SLP_OP_DIV_2EXP))
                    return SLP_ERR_UNSUPPORTED;
                a = _map(&o, s[0]);
                /* (n = 2^k has 2^-i for i = 0 alone, or n = 1) */
                if (o.red != RED_MASK)
                    a = _mul_const(&o, a, w);
                break;
            }

            /* INV and the divisions, which may fail */
            default:
                return SLP_ERR_UNSUPPORTED;
        }

        o.map[ins->out0] = a;
    }

    return SLP_SUCCESS;
}

int
_slp_lower_nmod(slp_t q, const slp_t p, int how, slp_arena_ptr ar)
{
    slong nr = (p->funcs == NULL) ? 0 : p->funcs->nr, f;
    int status;

    if (_slp_ctx_float(q->ctx) == 64)
        return _lower_doubles(q, p, ar);

    /* (functions keep their numbers) */
    for (f = 0; f < nr; f++)
    {
        status = _lower_limbs(slp_func_body(q, slp_func_new(q)), p->funcs->body[f], how, ar);
        if (status != SLP_SUCCESS)
            return status;
    }
    return _lower_limbs(q, p, how, ar);
}

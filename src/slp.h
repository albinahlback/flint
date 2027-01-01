/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#ifndef SLP_H
#define SLP_H

#ifdef SLP_INLINES_C
#define SLP_INLINE
#else
#define SLP_INLINE static inline
#endif

#include <stdint.h>
#include <string.h>
#include "flint.h"
#include "gr_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Types *********************************************************************/

/* NOTE: gr_which_structure should be preferred over introducing a new type
 * slp_type_t, possibly renaming it to `gr_structure`. */
typedef enum
{
    SLP_Z64,        /* signed 64-bit: indices, counters */
    SLP_CARRY,      /* 1-bit flag */
    SLP_MAIN,       /* element of the program's gr context */
    SLP_TYPE_COUNT,
    SLP_TYPE_NONE = 0xff
}
slp_type_t;

/* Status codes **************************************************************/

#define SLP_SUCCESS             0
#define SLP_ERR_HANDLE          1   /* invalid or undefined value or array, or
                                       a function that may not be called */
#define SLP_ERR_TYPE            2   /* type mismatch, or op not available for
                                       the context */
#define SLP_ERR_SCOPE           3   /* value used outside the block defining it */
#define SLP_ERR_LOOP            4   /* bad loop or if nesting, or loop parameters */
#define SLP_ERR_ARRAY           5   /* bad array use (length, kind, index) */
#define SLP_ERR_RANGE           6   /* immediate out of range */
#define SLP_ERR_ARG             7   /* bad argument declaration */
#define SLP_ERR_FORMAT          8   /* malformed instruction record */
#define SLP_ERR_UNSUPPORTED     9
#define SLP_ERR_RETURN          10  /* bad return placement or signature */
#define SLP_ERR_LANES           11  /* values of different lanes, or a lane
                                       that is not there */
#define SLP_ERR_BUSY            12  /* the machine did not run steadily enough
                                       to be measured */

/* Operations ****************************************************************/

/* The operand slots of an instruction are its nr_in value inputs followed by
 * slp_op_nr_imm(op) immediates.  Arguments and constants are not
 * instructions; they live in the value table.
 *
 * Z64 follows C: overflow is undefined, DIV rounds towards zero and REM has
 * the sign of the dividend.
 *
 * MUL_2EXP and DIV_2EXP take a Z64 count k >= 0.  For Z64, k < 64 and
 * DIV_2EXP rounds towards minus infinity (an arithmetic right shift).  Over
 * the limb ring they are logical shifts, giving 0 for k >= w (its width);
 * for other MAIN, they act as gr_mul_2exp_si with k and -k.  ROTL and ROTR
 * rotate a limb by a Z64 count k taken mod w (any k).
 *
 * DIV, REM and DIVREM on MAIN are Euclidean division (gr_euclidean_div and
 * so on); over the limb ring, unsigned division.  CLZ and CTZ count the
 * leading and the trailing zeros of a limb (of 0, w), and POPCNT its ones.
 *
 * Over the limb rings, SET_Z64 is k mod 2^w, and GET_Z64 the bits of a limb
 * as a Z64 (of 64 bits, two's complement: a limb >= 2^63 is negative); over
 * a float ring, see below; over others they are not defined.
 *
 * UDIVREM_2BY1 divides the two-limb hi * 2^64 + lo by d, where d is
 * normalised (its top bit is set), hi < d and dinv = n_preinvert_limb(d).
 *
 * MADD52LO and MADD52HI, over limbs of 64 bits, take the product of a mod 2^52
 * and b mod 2^52, below 2^104, and add its low 52 bits, or its high 52 bits,
 * to c (mod 2^64, as ADD).  The compiler makes them, for arithmetic modulo n,
 * where the processor has them; there is no function here to append them.
 *
 * INV over the limb ring is the inverse modulo 2^w of an odd limb.  slp_run
 * fails with GR_DOMAIN on an even one, for which compiled code, that has no
 * way to fail, gives an unspecified limb.
 *
 * ASSUME states that its CARRY operand is 1 whenever it is reached: it is
 * undefined behaviour otherwise.  It computes nothing, but passes may use
 * the fact after it, in its block and the blocks inside (in a loop, for
 * each iteration; in an arm of an if, on that arm).  An ASSUME of the
 * constant 0 marks code that is never reached.
 *
 * SEAM splits the body of a counted loop into copies, to be entered in the
 * middle (it is made by unrolling, after which slp_compile does nothing
 * to the program that a SEAM would change: slp_compile rejects a program
 * that has SEAMs, and slp_compiler_optimize must not be given one).  A
 * loop whose body has s SEAMs, not inside its ifs or inner loops, is of u
 * = s + 1 copies, and its count n is of copies: it runs ceil(n / u) times,
 * its index counting the runs, and the first run starts after SEAM e = (u
 * - n mod u) mod u (the top if e is 0), whose results are then the carried
 * values.  Otherwise a SEAM passes its operands through, as its results.
 * Its operands are as many as the carried values, of their types; a value
 * made in a copy is only seen in that copy (as from one arm of an if to
 * the next).  min and mult are of n.
 *
 * Over Z/nZ (gr_ctx_init_nmod) with n of up to 64 bits, MAIN values are
 * elements of the ring, held as the integers in [0, n), and a program may
 * return them.  slp_compile makes code for this n only.  It has no code for
 * what may fail, INV and the divisions, nor for MUL_2EXP and DIV_2EXP by
 * counts that are not constant (SLP_ERR_UNSUPPORTED), unless they are
 * folded.
 *
 * Over Z/nZ with n of k > 1 limbs (gr_ctx_init_mpn_mod), slp_compile makes
 * code for this n too, that takes a scalar MAIN argument as k limbs, each an
 * argument, the lowest first.  (So does the boxed entry, whose args[] then has
 * a pointer to each of them.)  Values can not be returned, only stored, and
 * there is no code for what has none over other Z/nZ.
 *
 * A value has one lane (a scalar) or more, each holding an element of its
 * type.  Arguments and constants are scalars, and so are the conditions of
 * IF, DO_END and ASSUME, trip counts, the indices of loops, of loads and of
 * stores, and what is returned.  Ops from MOVE on, but for the last six,
 * act on each lane by itself: all their operands have the same number of
 * lanes, which their results get (SEL then selects by lane).  But the count
 * of a shift or rotation (the ops flagged SLP_OP_SHIFT) may also be a scalar,
 * for all lanes.  Values carried by loops and the results of ifs
 * may have any number.  A LOAD or STORE of W lanes accesses W consecutive
 * elements, lane 0 that of the index.  BROADCAST puts a scalar in all
 * lanes, INSERT replaces one lane, EXTRACT reads one, and ANY says whether
 * any is 1; their operand or result that is not a scalar has at least 2
 * lanes.  PERM moves lanes: its result has 2 to 64, of the type of its
 * operand, which may have another number of lanes; lane l is a copy of the
 * lane of the operand that byte l of its permutation says (so not each needs
 * to be used, or only once).  BITS makes CARRYs, 1 to 64, of the bits of a
 * scalar Z64: with n = 2^k - 1 those that are 1 in the first k lanes only.
 *
 * CALL does what the body of function func does on its arguments (see
 * "Functions" below), and its results are what that returns: it is the same
 * as if the body were there in its place.
 *
 * LOAD_IF and STORE_IF are LOAD and STORE under a condition c, which has as
 * many lanes as the value, or is a scalar, for all of them.  In a lane where c
 * is 0, a LOAD_IF gives 0 and a STORE_IF stores nothing, and the element is not
 * accessed: the array need not have it.
 *
 * Limbs are MAIN values over the limb ring: Z/2^w Z of width w = 64
 * (gr_ctx_init_limb) or 8, 16 or 32 (gr_ctx_init_uint), all called the
 * limb ring here, their ops (products, carries, shifts, CLZ) taken at
 * width w, the high half of a product being its bits from w on.  Ops
 * flagged SLP_OP_LIMB in slp_op_info act on MAIN values only over the
 * limb ring, those flagged SLP_OP_LIMB64 only over that of width 64; ops
 * flagged SLP_OP_ORDERED (comparing unsigned over the limb ring) only
 * over the limb ring or an ordered ring.
 *
 * Doubles are MAIN values over a float ring: dfloat with n = 1, real and
 * not a ball (gr_ctx_init_dfloat(ctx, 1, 0)); and floats over ffloat
 * (gr_ctx_init_ffloat), the same in single precision, for which double
 * below means float.  Over a float ring only ops flagged SLP_OP_FLOAT act
 * on MAIN, and they follow IEEE 754 binary64 (binary32) with rounding to
 * nearest, not the gr methods of the ring: nothing fails, x / 0
 * and INV of 0 are infinities, and a comparison with a NaN is false (NE
 * true), with -0 = +0.  DIV is the rounded quotient, SQR is x * x, FMA
 * rounds once, and MUL_2EXP and DIV_2EXP multiply by 2^k and 2^-k, rounding
 * once (ldexp).  MIN and MAX are IEEE 754-2019 minimum and maximum: a NaN
 * if either operand is one, and -0 < +0.  ABS clears the sign, and SQRT is
 * the rounded square root (of -0, -0; of x < 0, a NaN).  SET_Z64 rounds a
 * Z64 to the nearest double, and GET_Z64 rounds a double toward zero to a
 * Z64: undefined for a NaN or a result outside [-2^63, 2^63).  ROUND, FLOOR
 * and CEIL give an integer as a double: the nearest, ties to even, that
 * below and that above, with the sign of the operand if it is 0.  GET_BITS
 * is the representation of a double as a Z64 (of a float, in [0, 2^32)), and
 * SET_BITS the double of the representation a (the float of a mod 2^32).
 * FROM_WORD and TO_WORD, over doubles alone, are for arrays of integers of 64
 * bits: a loaded element, which stands for the double of its bits, is made the
 * number it is, and back.  Both are undefined unless the integer is in [0, 2^52)
 * (or -0, taken as 0).  The compiler makes them, and there are no functions
 * to append them.
 * Which NaN a result is (sign and payload) is unspecified, and so are the
 * GET_BITS of a NaN.  Values are stored as
 * doubles (floats), in arrays too.  Ops flagged SLP_OP_FLOAT_ONLY act on MAIN only
 * over a float ring. */
typedef enum
{
    SLP_OP_RETURN,          /* in: v1, v2 (SLP_NONE if absent), and in the
                               body of a function maybe more */
    SLP_OP_CALL,            /* in: arg...       imm: func
                             * -> what it returns */
    SLP_OP_LOOP_BEGIN,      /* in: n, init...   imm: min, mult
                             * out: index, carried... */
    SLP_OP_LOOP_END,        /* in: next...      imm: loop (its index value)
                             * out: result... */
    SLP_OP_SEAM,            /* in: state...     imm: loop (its index value)
                             * out: state... */
    SLP_OP_DO_BEGIN,        /* in: init...
                             * out: carried... */
    SLP_OP_DO_END,          /* in: c, next...   imm: do (its instruction)
                             * out: result... */
    SLP_OP_IF,              /* in: c */
    SLP_OP_ELSE,            /* in: yield...     imm: if (its instruction) */
    SLP_OP_FI,              /* in: yield...     imm: if (its instruction)
                             * out: result... */

    SLP_OP_LOAD,            /* in: i            imm: arr, off */
    SLP_OP_STORE,           /* in: v, i         imm: arr, off */
    SLP_OP_LOAD_IF,         /* in: i, c         imm: arr, off */
    SLP_OP_STORE_IF,        /* in: v, i, c      imm: arr, off */
    SLP_OP_ASSUME,          /* in: c */

    SLP_OP_MOVE,            /* (x) -> x */
    SLP_OP_SEL,             /* in: c, a, b */

    SLP_OP_ADD,
    SLP_OP_SUB,
    SLP_OP_NEG,
    SLP_OP_MUL,             /* (a, b) -> a * b */
    SLP_OP_MULLO,           /* (a, b) -> low half of the product */
    SLP_OP_MULHI,           /* (a, b) -> high half of the product */
    SLP_OP_MULFULL,         /* (a, b) -> (lo, hi) */
    SLP_OP_FMA,             /* (a, b, c) -> a * b + c */
    SLP_OP_SQR,
    SLP_OP_MUL_2EXP,        /* (a, k) -> a * 2^k */
    SLP_OP_DIV_2EXP,        /* (a, k) -> a / 2^k */
    SLP_OP_NOT,
    SLP_OP_AND,
    SLP_OP_OR,
    SLP_OP_XOR,
    SLP_OP_MIN,
    SLP_OP_MAX,
    SLP_OP_CLZ,
    SLP_OP_EQ,              /* (a, b) -> carry = (a == b) */
    SLP_OP_NE,              /* (a, b) -> carry = (a != b) */
    SLP_OP_LT,              /* (a, b) -> carry = (a < b) */
    SLP_OP_LE,              /* (a, b) -> carry = (a <= b) */
    SLP_OP_ADC,             /* (a, b, cin) -> (s, cout) */
    SLP_OP_SBB,             /* (a, b, bin) -> (d, bout) */
    SLP_OP_DIV,             /* (a, b) -> q */
    SLP_OP_REM,             /* (a, b) -> r */
    SLP_OP_DIVREM,          /* (a, b) -> (q, r) */
    SLP_OP_DIVREM_PREINV,   /* (a, b, binv) -> (q, r) */
    SLP_OP_UDIVREM_2BY1,    /* (hi, lo, d, dinv) -> (q, r) */
    SLP_OP_INV,             /* (a) -> a^-1 */
    SLP_OP_ABS,             /* (a) -> |a| */
    SLP_OP_SQRT,            /* (a) -> square root of a */
    SLP_OP_SET_Z64,         /* (Z64 a) -> a as MAIN */
    SLP_OP_GET_Z64,         /* (a) -> a as Z64 */
    SLP_OP_ROTL,            /* (a, k) -> a rotated left by k mod w */
    SLP_OP_ROTR,            /* (a, k) -> a rotated right by k mod w */
    SLP_OP_CTZ,
    SLP_OP_POPCNT,
    SLP_OP_MADD52LO,        /* (a, b, c) -> c + (a' b' mod 2^52), with a' =
                             * a mod 2^52 and b' = b mod 2^52 */
    SLP_OP_MADD52HI,        /* (a, b, c) -> c + floor(a' b' / 2^52) */
    SLP_OP_ROUND,           /* (a) -> a to the nearest integer, ties to even */
    SLP_OP_FLOOR,
    SLP_OP_CEIL,
    SLP_OP_GET_BITS,        /* (a) -> the bits of the float a as Z64 */
    SLP_OP_SET_BITS,        /* (Z64 a) -> the float of bits a */
    SLP_OP_FROM_WORD,       /* (a) -> the double equal to the integer whose 64
                             * bits are those of a */
    SLP_OP_TO_WORD,         /* (a) -> the double whose bits are the integer a */

    SLP_OP_BROADCAST,       /* (a) -> a in every lane */
    SLP_OP_INSERT,          /* (v, a)           imm: lane
                             * -> v with a in this lane */
    SLP_OP_EXTRACT,         /* (v)              imm: lane
                             * -> this lane of v */
    SLP_OP_ANY,             /* (CARRY v) -> 1 if any lane of v is 1, else 0 */
    SLP_OP_PERM,            /* (v)              imm: offset in perm
                             * -> lane l is lane perm[offset + l] of v */
    SLP_OP_BITS,            /* (Z64 n) -> lane l is bit l of n, as CARRY */

    SLP_OP_COUNT
}
slp_op_t;

/* Instruction records *******************************************************/

/* A 24-byte record.  The outputs are out0, ..., out0 + nr_out - 1.  If the
 * operand slots fit in in[], they are stored there; otherwise all of them
 * are stored contiguously in the program's ext array, starting at
 * ext[in[0]].  flags are 0 but for ops from MOVE on, which may have
 * SLP_INS_EXACT or relaxations (SLP_INS_RELAX), LOOP_BEGIN, which may
 * have SLP_INS_INDEPENDENT, and whose other bits are a number, how often it
 * is expected to run (see slp_loop_expect), LOAD and STORE, which may have
 * SLP_INS_EXISTS, and IF, whose flags are a number, how often it is taken
 * (see slp_if_prob). */
typedef struct
{
    uint8_t op;
    uint8_t flags;
    uint8_t nr_in;
    uint8_t nr_out;
    uint32_t out0;
    uint32_t in[4];
}
slp_ins_struct;

typedef slp_ins_struct * slp_ins_ptr;
typedef const slp_ins_struct * slp_ins_srcptr;

/* The instruction is computed as written, whatever relaxations of
 * floating-point semantics the compile options allow (see slp_opts_struct):
 * nothing that would change its result, such as reassociating it or
 * contracting it into an FMA, is done to it.  It is meant for error-free
 * transforms (TwoSum, Dekker products) in multi-word float arithmetic.
 * Without relaxations it changes nothing. */
#define SLP_INS_EXACT   1

/* Relaxations of IEEE 754 semantics that the compiler may (but need not)
 * apply to the instruction, as the bits SLP_FP_* of slp_opts_struct.fp,
 * one place up (SLP_INS_FINITE is SLP_FP_FINITE << 1, ...): slp_compile
 * gives every instruction on doubles without SLP_INS_EXACT those of its
 * options, and its passes read them here.  Not with SLP_INS_EXACT;
 * slp_run ignores them. */
#define SLP_INS_FINITE          2
#define SLP_INS_NO_SIGNED_ZEROS 4
#define SLP_INS_REASSOC         8
#define SLP_INS_RECIP           16
#define SLP_INS_CONTRACT        32
#define SLP_INS_RELAX           62      /* all of them */

/* On a LOOP_BEGIN: no iteration of the loop accesses an element of an array
 * that another iteration (of the same run of the loop) writes, so that as
 * far as memory goes, iterations may be computed side by side.  It says
 * nothing of the carried values: those that are sums (see _slp_sums) may be
 * added up in another order all the same.  It is undefined behaviour if this does
 * not hold.  Passes may read it instead of proving it, and may drop it. Not
 * for a loop with SEAMs. */
#define SLP_INS_INDEPENDENT     128

/* On a LOAD or STORE: whenever the body of the innermost loop around it runs
 * (or p, if there is none), the array has the element, and its index can be
 * computed without overflow, whichever arms of the ifs around it are taken.
 * It is found by _slp_exists, and kept from slp_batch to _slp_widen, as the
 * indices of a batch are harder to bound. */
#define SLP_INS_EXISTS          128

#define SLP_NONE ((uint32_t) UINT32_MAX)

typedef uint32_t slp_val;
typedef uint32_t slp_arr;
typedef uint32_t slp_func;

/* Value table ***************************************************************/

typedef enum
{
    SLP_VAL_INS,        /* output of an instruction */
    SLP_VAL_ARG,        /* scalar argument */
    SLP_VAL_CONST       /* constant */
}
slp_val_kind_t;

/* aux: INS: index of the defining instruction
 *      ARG: argument index
 *      CONST of type Z64 or CARRY: index into cst64
 *      CONST of type MAIN: index into cst */
typedef struct
{
    uint8_t type;
    uint8_t kind;
    uint16_t lanes;     /* >= 1 */
    uint32_t aux;
}
slp_val_info_struct;

typedef slp_val_info_struct * slp_val_info_ptr;
typedef const slp_val_info_struct * slp_val_info_srcptr;

/* Arrays and arguments ******************************************************/

typedef enum
{
    SLP_ARR_INPUT,
    SLP_ARR_OUTPUT,
    SLP_ARR_INPLACE
}
slp_arr_kind_t;

typedef struct
{
    uint8_t kind;       /* slp_arr_kind_t */
    uint8_t type;       /* element type */
    uint16_t _unused;
    uint32_t arg;       /* argument index */
    slp_val len;        /* Z64 value, SLP_NONE until set */
    slp_val times;      /* Z64 value, or SLP_NONE for 1: there are len times
                           as many elements */
}
slp_arr_info_struct;

typedef slp_arr_info_struct * slp_arr_info_ptr;
typedef const slp_arr_info_struct * slp_arr_info_srcptr;

/* How a residue a is held in memory: as it is, or as a 2^(64 k) mod n. */
typedef enum
{
    SLP_FORM_PLAIN,
    SLP_FORM_MONTGOMERY
}
slp_form_t;

/* Arguments in ABI order.  idx is the value (scalar) or the array index.
 *
 * Over the limb ring of width w, MAIN arguments may be narrower in memory
 * than the limbs computed with: if word is not 0, it is 8, 16 or 32, less
 * than w, and the elements are of so many bits (and a scalar is passed as an
 * integer of these).  Those read are zero-extended, and it is undefined
 * behaviour to store a value not below 2^word.  This is made by
 * _slp_lower_nmod.
 *
 * Over Z/nZ, arrays of MAIN elements may be so too, with word less than the
 * width of the elements of the ring, and n <= 2^word, so that all fit.
 * What the program does is the same.  The builders set word to 0; see
 * slp_arr_word.
 *
 * Over Z/nZ with n of k > 1 limbs, n odd, arrays of MAIN elements may be in
 * Montgomery's form, with form SLP_FORM_MONTGOMERY.  What the program does is
 * the same, for the residues that the elements stand for.  The builders set
 * form to SLP_FORM_PLAIN; slp_batch and slp_compile_plan set it as the layouts
 * of the plan say. */
typedef struct
{
    uint8_t is_array;
    uint8_t word;
    uint8_t form;       /* slp_form_t */
    uint8_t _unused;
    uint32_t idx;
}
slp_arg_struct;

typedef slp_arg_struct * slp_arg_ptr;
typedef const slp_arg_struct * slp_arg_srcptr;

/* Loops and ifs *************************************************************/

/* Handle returned by slp_loop_begin.  Carried value k is index + 1 + k. */
typedef struct
{
    slp_val index;
    uint32_t nr_carried;
}
slp_loop;

/* Handle returned by slp_do_begin.  begin is the index of the DO_BEGIN
 * instruction; carried value k is first + k. */
typedef struct
{
    uint32_t begin;
    uint32_t nr_carried;
    slp_val first;
}
slp_do;

/* Handle returned by slp_if.  begin is the index of the IF instruction. */
typedef struct
{
    uint32_t begin;
    uint32_t nr_res;
}
slp_cond;

/* Programs ******************************************************************/

struct slp_struct;

/* The functions of a program, by slp_func (see "Functions" below).  A body
 * stays where it is when others are added. */
typedef struct
{
    struct slp_struct ** body;
    slong nr;
    slong alloc;
}
slp_funcs_struct;

typedef slp_funcs_struct * slp_funcs_ptr;

typedef struct slp_struct
{
    slp_ins_ptr ins;            /* instruction records */
    slong nr_ins;
    slong alloc_ins;

    uint32_t * ext;             /* operand slots not fitting in a record */
    slong nr_ext;
    slong alloc_ext;

    slp_val_info_ptr vals;      /* value table */
    slong nr_vals;
    slong alloc_vals;

    slp_arr_info_ptr arrs;      /* array table */
    slong nr_arrs;
    slong alloc_arrs;

    slp_arg_ptr args;           /* argument table, ABI order */
    slong nr_args;
    slong alloc_args;

    uint64_t * cst64;           /* Z64 and CARRY constants */
    slong nr_cst64;
    slong alloc_cst64;

    /* what PERMs do: byte l from the offset of one on is the lane of its
       operand, in bits 0 to 5, that lane l of its result is (bits 6 and 7
       are 0).  PERMs that do the same have the same offset. */
    uint8_t * perm;
    slong nr_perm;
    slong alloc_perm;

    gr_ptr cst;                 /* MAIN constants, a gr vector */
    slong nr_cst;
    slong alloc_cst;
    slong sz_cst;               /* the element size cst was allocated for */

    slp_funcs_ptr funcs;        /* functions, maybe NULL if there are none; those
                                   of a body are those of its program */
    slp_func func;              /* which of them this is the body of, or
                                   SLP_NONE for a program, which owns them */

    gr_ctx_struct * ctx;

    uint8_t ins_flags;          /* flags of the instructions the builders
                                   append (see slp_exact_begin) */
}
slp_struct;

typedef slp_struct slp_t[1];
typedef slp_struct * slp_ptr;
typedef const slp_struct * slp_srcptr;

/* Targets *******************************************************************/

/* What code is generated for: an architecture, the optional features of
 * it that may be used, and the microarchitecture, for costs. */
typedef enum
{
    SLP_ARCH_UNKNOWN,           /* not supported by the JIT */
    SLP_ARCH_ARM64,
    SLP_ARCH_X86_64
}
slp_arch_t;

/* Feature bits.  Each architecture has its own; a bit implies the bits of
 * the features it extends (AVX2 implies AVX, SVE2 implies SVE, ...), and an
 * x86 vector feature is only set if the OS saves its registers. */
#define SLP_X86_POPCNT      (UINT64_C(1) << 0)
#define SLP_X86_LZCNT       (UINT64_C(1) << 1)
#define SLP_X86_BMI1        (UINT64_C(1) << 2)
#define SLP_X86_BMI2        (UINT64_C(1) << 3)  /* mulx, shlx, ... */
#define SLP_X86_ADX         (UINT64_C(1) << 4)  /* adcx, adox */
#define SLP_X86_AVX         (UINT64_C(1) << 5)
#define SLP_X86_AVX2        (UINT64_C(1) << 6)
#define SLP_X86_FMA         (UINT64_C(1) << 7)
#define SLP_X86_AVX512F     (UINT64_C(1) << 8)
#define SLP_X86_AVX512DQ    (UINT64_C(1) << 9)
#define SLP_X86_AVX512BW    (UINT64_C(1) << 10)
#define SLP_X86_AVX512VL    (UINT64_C(1) << 11)
#define SLP_X86_AVX512IFMA  (UINT64_C(1) << 12)

#define SLP_ARM64_LSE       (UINT64_C(1) << 0)  /* atomics */
#define SLP_ARM64_CSSC      (UINT64_C(1) << 1)  /* umin, umax, ctz, cnt, abs on GPRs */
#define SLP_ARM64_SVE       (UINT64_C(1) << 2)
#define SLP_ARM64_SVE2      (UINT64_C(1) << 3)

typedef enum
{
    SLP_MODEL_GENERIC,          /* no tuning for a microarchitecture */
    SLP_MODEL_ZEN4,             /* AMD Zen 4 (x86-64) */
    SLP_MODEL_GOLDEN_COVE,      /* Intel Sapphire and Emerald Rapids (x86-64) */
    SLP_MODEL_INTEL             /* another of Intel: only its costs without AVX-512
                                   are taken to be those of Golden Cove */
}
slp_model_t;

typedef struct
{
    slp_arch_t arch;
    uint64_t features;
    slp_model_t model;
    int vector_bits;            /* of SVE vectors, 0 without SVE; for x86-64,
                                   of the vectors to use: 256, or 512 with
                                   AVX-512, or 0 for what is best on the
                                   model (512 on Golden Cove, else 256), or
                                   for the program where slp_plan can tell */
}
slp_target_struct;

typedef slp_target_struct slp_target_t[1];

/* Sets t to the machine this runs on, as detected at run time.  An
 * architecture the JIT does not support gives SLP_ARCH_UNKNOWN, and a
 * feature that cannot be detected on this system is taken as absent. */
void slp_target_host(slp_target_t t);

/* Prints the architecture and features of t, e.g. "arm64 lse cssc". */
void slp_target_print(const slp_target_t t);

/* Compilation options *******************************************************/

/* Relaxations of IEEE 754 semantics for doubles that the compiler may (but
 * need not) apply, in slp_opts_struct.fp.  They are the one exception to
 * options not changing what a program computes: with any of them, results
 * may differ from those of slp_run, which is always strict.  Instructions
 * with SLP_INS_EXACT are never relaxed.  A relaxation of a few
 * instructions together (a contraction, or a reassociated sum) is made
 * only if all of them allow it. */
#define SLP_FP_FINITE       1   /* assume no operand or result is a NaN or
                                   an infinity */
#define SLP_FP_NO_SIGNED_ZEROS 2 /* -0 and +0 may be taken for each other */
#define SLP_FP_REASSOC      4   /* reassociate and distribute ADD, SUB and
                                   MUL as if they were exact, and add up the
                                   products of FMAs in another order */
#define SLP_FP_RECIP        8   /* x / y as x * (1 / y) */
#define SLP_FP_CONTRACT     16  /* a * b + c as one FMA */

/* What the code is to be best at.  A single instance is computed at least
 * latency on general registers in many cases where many instances take the
 * least time each by SIMD, maybe by another algorithm, on data laid out for
 * it (see slp_layout_struct).  (Read by slp_plan only.) */
typedef enum
{
    SLP_OBJECTIVE_DEFAULT,      /* throughput for a batch, else latency */
    SLP_OBJECTIVE_LATENCY,      /* the time of one call */
    SLP_OBJECTIVE_THROUGHPUT    /* the time per instance, over many (many
                                   more than there are lanes) */
}
slp_objective_t;

/* What becomes of the functions of a program (see "Functions" below). */
typedef enum
{
    SLP_CALLS_DEFAULT,          /* those are called for which that is estimated to be
                                   faster, where it is supported (see below): the program
                                   is compiled in several ways */
    SLP_CALLS_NEVER,            /* their code is put in place of each call */
    SLP_CALLS_ALWAYS            /* they are called, where that is supported: over
                                   the limb rings and Z/nZ, in programs with no
                                   values of several lanes, and by a plan that has
                                   one lane (else as above) */
}
slp_calls_t;

typedef struct
{
    const slp_target_struct * target;   /* NULL for the host */
    uint32_t fp;                        /* SLP_FP_*: 0 for strict IEEE */
    slp_objective_t objective;
    slp_calls_t calls;
}
slp_opts_struct;

typedef const slp_opts_struct * slp_opts_srcptr;

/* Layouts *******************************************************************/

typedef enum
{
    SLP_WORD_UINT,
    SLP_WORD_FLOAT
}
slp_word_t;

/* How an array of a batch, of len elements for each of m instances, lies in
 * memory: in blocks of W = lanes instances, interleaved word by word.  An
 * element is D = nr_words words, and word d of element i of instance j is
 * word
 *
 *     (((j / W) * len + i) * D + d) * W + j % W
 *
 * of the array.  The last block is whole too, its lanes from m on being
 * padding: slp_pack fills them with copies of the last instance, on which
 * the program is defined as it is on that, and they are unspecified in
 * outputs.
 * If shared, there is one copy, which all instances read, and W = 1.
 *
 * If radix is 0, an element is as the ring has it: one word (an int64_t for
 * Z64), or over Z/nZ with n of k > 1 limbs, these, the lowest first, with D = k (and then
 * slp_plan only takes W = 1).  Or over Z/nZ it is one word that is an unsigned integer in [0, n) of
 * fewer bits than the ring has, 8, 16 or 32, if n is at most 2^word.  Otherwise it is the sum of its words, the digits, times 2^(radix
 * d), where the digits are below 2^digit, and need not be below 2^radix.
 * (Not supported yet.)
 *
 * With form SLP_FORM_MONTGOMERY, for Z/nZ with n of k > 1 limbs, n odd, what is
 * in memory for the element a is a 2^(64 k) mod n: slp_pack and slp_unpack
 * convert. */
typedef struct
{
    uint8_t kind;           /* slp_word_t */
    uint8_t word;           /* bits of a word in memory: 8, 16, 32 or 64 */
    uint8_t radix;          /* bits of a digit, or 0 */
    uint8_t digit;          /* bits a digit may take (>= radix), or 0 */
    uint16_t lanes;         /* W >= 1 */
    uint8_t shared;
    uint8_t form;           /* slp_form_t */
    uint32_t nr_words;      /* D >= 1 */
}
slp_layout_struct;

typedef slp_layout_struct slp_layout_t[1];
typedef slp_layout_struct * slp_layout_ptr;
typedef const slp_layout_struct * slp_layout_srcptr;

/* Sets l to the layout with the given lanes, not shared, whose elements are
 * as the ring has them (type MAIN), or int64_t (type Z64; ctx may then be
 * NULL).  With 1 lane, the instances are consecutive.  Returns SLP_SUCCESS,
 * or SLP_ERR_UNSUPPORTED if the elements are no words (see slp_layout_struct). */
int slp_layout_native(slp_layout_t l, slp_type_t type, gr_ctx_struct * ctx, int lanes);

int slp_layout_equal(const slp_layout_t l1, const slp_layout_t l2);

/* The size in bytes of an array of len elements for m instances.  Arrays may
 * be at any address, but code with vectors is faster on those aligned to 64
 * bytes (as by flint_aligned_alloc). */
size_t slp_layout_size(const slp_layout_t l, slong len, slong m);

/* Sets the array r, of layout l, to that whose element i of instance j is
 * element j * stride + i of x, for i < len and j < m, and its padding to
 * instance m - 1.  If l is shared, only instance 0 is read.  ctx is the ring
 * of the elements, or NULL for Z64.  The elements of x are as the ring has
 * them, whatever the word and form of l.  r and x must not overlap. */
void slp_pack(void * r, const slp_layout_t l, gr_srcptr x, slong stride, slong len, slong m,
        gr_ctx_struct * ctx);

/* The other way, leaving the other elements of x as they are.  If l is
 * shared, only instance 0 is written. */
void slp_unpack(gr_ptr x, slong stride, const void * r, const slp_layout_t l, slong len, slong m,
        gr_ctx_struct * ctx);

/* Op information ************************************************************/

#define SLP_VARIABLE 0xff

#define SLP_TYPE_MASK(t) (UWORD(1) << (t))

#define SLP_OP_LIMB     1   /* on MAIN, only over the limb ring */
#define SLP_OP_ORDERED  2   /* on MAIN, only over the limb ring or an
                               ordered ring */
#define SLP_OP_FLOAT    4   /* on MAIN, also over a float ring (others are
                               not, whatever their other flags) */
#define SLP_OP_FLOAT_ONLY 8 /* on MAIN, only over a float ring */
#define SLP_OP_LIMB64   16  /* on MAIN, only over the limb ring of width 64 */
#define SLP_OP_FLOAT64  64  /* on MAIN, only over the ring of doubles */
#define SLP_OP_SHIFT    32  /* the second operand is a count, which may be a
                               scalar where the first has several lanes */

/* The width in bits of the floats of ctx if it is a float ring (see the
 * semantics above), else 0. */
int _slp_ctx_float(gr_ctx_t ctx);

/* The width w of ctx if it is the limb ring (Z/2^w Z), else 0. */
int _slp_ctx_limb(const gr_ctx_t ctx);

/* The width in bits of the elements of ctx if it is Z/nZ with elements of a
 * word, in [0, n): 64 (gr_ctx_init_nmod) or 32 (gr_ctx_init_nmod32); else 0.
 * (The programs are the same: only n and the arrays in memory matter.) */
int _slp_ctx_nmod(const gr_ctx_t ctx);

/* The limbs of the elements of ctx if it is Z/nZ with n of several limbs
 * (gr_ctx_init_mpn_mod), in [0, n); else 0. */
int _slp_ctx_mpn_mod(const gr_ctx_t ctx);

/* Gives the arguments of q, declared as those of p are, their words and forms. */
void _slp_copy_words(slp_t q, const slp_t p);

/* The offset in p->perm of the nr bytes ix, put there if they are not. */
uint32_t _slp_perm_add(slp_t p, const uint8_t * ix, int nr);

/* Gives q, which has none, the permutations of p, at the same offsets. */
void _slp_copy_perms(slp_t q, const slp_t p);

/* The kinds of permutations ix of nr lanes that every target with vectors has
 * for a register: lane l is lane l; or l + k mod nr; or l xor k, for k a power
 * of two (if this is also a rotation, it is said to be that). */
enum { SLP_PERM_ANY, SLP_PERM_SAME, SLP_PERM_ROTATE, SLP_PERM_EXCHANGE };
int _slp_perm_kind(int * k, const uint8_t * ix, int nr);

/* Whether the elements of ctx, Z/nZ, can be in memory in word bits, 8, 16 or
 * 32, fewer than the ring has; 0 for other rings. */
int _slp_word_fits(const gr_ctx_t ctx, int word);

/* Whether elements of ctx can be in Montgomery's form. */
int _slp_form_fits(const gr_ctx_t ctx);

/* Sets c, of such a ring, to what an element is multiplied by to be in that
 * form, or if back, to be plain again. */
void _slp_form_scale(gr_ptr c, gr_ctx_t ctx, int back);

/* The size in bytes of a MAIN argument k of p, or of its elements. */
SLP_INLINE int _slp_arg_size(const slp_struct * p, slong k)
{
    return (p->args[k].word != 0) ? p->args[k].word / 8 : (int) p->ctx->sizeof_elem;
}

/* Whether the doubles with bits x and y are the same result: equal bits, or
 * both NaN (whose sign and payload are unspecified). */
SLP_INLINE int _slp_float_same(uint64_t x, uint64_t y)
{
    const uint64_t abs = UINT64_C(0x7fffffffffffffff), inf = UINT64_C(0x7ff0000000000000);

    return x == y || ((x & abs) > inf && (y & abs) > inf);
}

/* As _slp_float_same, for floats of width bits (32 or 64), those of 32
 * bits in the low half of x and y. */
SLP_INLINE int _slp_float_same_n(uint64_t x, uint64_t y, int bits)
{
    if (bits == 64)
        return _slp_float_same(x, y);
    return x == y || ((x & 0x7fffffff) > 0x7f800000 && (y & 0x7fffffff) > 0x7f800000);
}

/* A MAIN value held in a word, from an element of sz bytes (8; 4 for a
 * float, in the low half; 1, 2 or 4 for a narrow limb, zero-extended), and
 * back. */
SLP_INLINE uint64_t _slp_word_get(const void * x, slong sz)
{
    uint64_t w;
    uint32_t u;
    uint16_t h;

    if (sz == 4)
    {
        memcpy(&u, x, 4);
        return u;
    }
    if (sz == 2)
    {
        memcpy(&h, x, 2);
        return h;
    }
    if (sz == 1)
        return *(const unsigned char *) x;
    memcpy(&w, x, 8);
    return w;
}

SLP_INLINE void _slp_word_set(void * x, uint64_t w, slong sz)
{
    uint32_t u = (uint32_t) w;
    uint16_t h = (uint16_t) w;

    if (sz == 4)
        memcpy(x, &u, 4);
    else if (sz == 2)
        memcpy(x, &h, 2);
    else if (sz == 1)
        *(unsigned char *) x = (unsigned char) w;
    else
        memcpy(x, &w, 8);
}

/* types is the set (as SLP_TYPE_MASK bits) of types T the op may act on.
 * Operands fixed to CARRY or Z64 (carry-in, selector, index, trip count)
 * are not part of T; the verifier checks them per op. */
typedef struct
{
    const char * name;
    uint8_t nr_imm;         /* number of immediate slots */
    uint8_t nr_in;
    uint8_t nr_out;
    uint8_t types;
    uint8_t flags;          /* SLP_OP_LIMB, SLP_OP_ORDERED, SLP_OP_FLOAT,
                               SLP_OP_FLOAT_ONLY, SLP_OP_LIMB64, SLP_OP_SHIFT,
                               SLP_OP_FLOAT64 */
}
slp_op_info_struct;

typedef const slp_op_info_struct * slp_op_info_srcptr;

FLINT_DLL extern const slp_op_info_struct slp_op_info[SLP_OP_COUNT];

SLP_INLINE slong slp_op_nr_imm(slp_op_t op) { return slp_op_info[op].nr_imm; }

/* The operand of a LOAD, STORE, LOAD_IF or STORE_IF that is the index, or -1 for
 * other ops.  (The array and the offset are the immediates.) */
SLP_INLINE int _slp_op_index(slp_op_t op)
{
    if (op == SLP_OP_LOAD || op == SLP_OP_LOAD_IF)
        return 0;
    return (op == SLP_OP_STORE || op == SLP_OP_STORE_IF) ? 1 : -1;
}

SLP_INLINE slong slp_ins_nr_slots(slp_ins_srcptr ins)
{
    return ins->nr_in + slp_op_nr_imm((slp_op_t) ins->op);
}

SLP_INLINE uint32_t * slp_ins_slots(slp_t p, slp_ins_ptr ins)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
}

SLP_INLINE uint32_t slp_ins_get_slot(const slp_t p, slp_ins_srcptr ins, slong k)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in[k] : p->ext[ins->in[0] + k];
}

/* Reserves nr_slots operand slots for ins, appending to ext if they do not
 * fit in the record.  Does not check for space in ext. */
SLP_INLINE uint32_t * _slp_ins_alloc_slots(slp_t p, slp_ins_ptr ins, slong nr_slots)
{
    uint32_t * s;

    if (nr_slots <= 4)
        return ins->in;

    ins->in[0] = p->nr_ext;
    s = p->ext + p->nr_ext;
    p->nr_ext += nr_slots;
    return s;
}

/* Memory management *********************************************************/

/* The program refers to ctx without copying it, so ctx must outlive p. */
void slp_init(slp_t p, gr_ctx_t ctx);
void slp_clear(slp_t p);

/* Ensures room for nr_ins more instructions, nr_vals more values and nr_ext
 * more ext slots.  Throws if a count would exceed the 32-bit ids. */
void slp_fit_length(slp_t p, slong nr_ins, slong nr_vals, slong nr_ext);

/* As slp_fit_length, for the tables filled by the declaration functions. */
void _slp_fit_tables(slp_t p, slong nr_args, slong nr_arrs, slong nr_cst64, slong nr_cst);

/* Empties p, keeping its allocations, for a program over ctx, without
 * functions if p is no body of one.  The old context must still exist if p
 * has MAIN constants. */
void _slp_reset(slp_t p, gr_ctx_t ctx);

/* Arguments *****************************************************************/

/* Arguments appear in the signature in the order they are declared.  These
 * reserve their own space.  Distinct array arguments must not overlap: an
 * array that is both read and written is one in-place array. */
slp_val slp_scalar(slp_t p, slp_type_t type);
slp_arr slp_input(slp_t p, slp_type_t type);
slp_arr slp_output(slp_t p, slp_type_t type);
slp_arr slp_inplace(slp_t p, slp_type_t type);

/* Sets the number of elements of arr to the Z64 value len.  Every array must
 * be given a length. */
void slp_arr_len(slp_t p, slp_arr arr, slp_val len);

/* Makes the number of elements of arr len * times, for a Z64 value times
 * that is an argument or a constant, as len must be (or 1, for SLP_NONE). */
void slp_arr_times(slp_t p, slp_arr arr, slp_val times);

/* Says that the elements of arr, of type MAIN over Z/nZ, are in memory as
 * unsigned integers of word bits, 8, 16, 32 or 64, in [0, n), where n <= 2^word,
 * and word is at most the width of the elements of the ring (which it is if
 * nothing is said).  Scalars are always as the ring has them.  Returns
 * SLP_SUCCESS, or SLP_ERR_ARG, with p as it was, if arr or word is not such. */
int slp_arr_word(slp_t p, slp_arr arr, int word);

/* Constants *****************************************************************/

/* These reserve their own space.  slp_const_main copies c. */
slp_val slp_const_z64(slp_t p, int64_t c);
slp_val slp_const_carry(slp_t p, int c);
slp_val slp_const_main(slp_t p, gr_srcptr c);

/* Functions *****************************************************************/

/* Code that a program p has in several places can be a function of it, so
 * that the compiler may have it once in memory, and jump there and back:
 *
 *     f = slp_func_new(p);
 *     g = slp_func_body(p, f);
 *     x = slp_scalar(g, SLP_MAIN);
 *     ... slp_fit_length(g, ...), and code in g that computes y ...
 *     slp_return_n(g, y, nr);
 *     ...
 *     slp_call(p, res, f, args);
 *
 * The body g is a program over the ring of p, whose arguments are scalars,
 * and which may have loops and ifs.  It sees no values of p but those it is
 * given.  It may return any number of values, up to 255, by slp_return_n.
 * It belongs to p, and is not to be cleared.
 *
 * A body may call the functions of p made before its own (by slp_call with g
 * for p), so that none calls itself.  All of them are made by
 * slp_func_new(p), not from a body.
 *
 * What a program computes does not depend on what is in functions: the
 * compiler may always put the body in place of a call. */
slp_func slp_func_new(slp_t p);

/* p is the program, or the body of any of its functions. */
SLP_INLINE struct slp_struct * slp_func_body(const slp_t p, slp_func f) { return p->funcs->body[f]; }

/* Appends a call of f, whose body must be complete, to p, a program or a
 * later body.  args are as many values as f has arguments, and res (if not
 * NULL) is set to as many as it returns.  Uses 1 + (the number of arguments)
 * operand slots, and as many values as f returns. */
void slp_call(slp_t p, slp_val * res, slp_func f, const slp_val * args);

/* Sets v (if not NULL) to the values that the last RETURN of p has, and
 * returns how many.  (All that a valid program has return the same types.) */
slong _slp_returned(const uint32_t ** v, const slp_t p);

/* Sets q, which must be empty, over the ring of p, and not p, to the program
 * p with the bodies of functions in place of all calls, and so without
 * functions.  RETURNs in ifs of a body become results of ifs.  Returns
 * SLP_SUCCESS, or SLP_ERR_UNSUPPORTED if such an if would have more than 255
 * results; q is then only good for being cleared or reset. */
int slp_inline(slp_t q, const slp_t p);

/* Whether p, or if it is a program one of its functions, has an op. */
int _slp_has_op(const slp_t p, slp_op_t op);

/* Input and output **********************************************************/

/* Writes p as text, after its functions if it is a program (and not the body
 * of one).  Also works on invalid programs: bad ids, opcodes and
 * loop nesting are printed as such instead of being followed. */
int slp_write(gr_stream_t out, const slp_t p);
#ifdef FLINT_HAVE_FILE
int slp_fprint(FILE * fp, const slp_t p);
#endif
int slp_print(const slp_t p);
int slp_get_str(char ** s, const slp_t p);

/* Verification **************************************************************/

/* Returns SLP_SUCCESS if p is a valid program and an SLP_ERR_* code
 * otherwise.  If where is not NULL, it is set to the index of the offending
 * instruction, or to -1 if the error is in the argument, array or value
 * tables, or to -2 - f if it is in function f (slp_verify on the body of f
 * then says where).  The functions that p may call are verified first.
 *
 * Besides types and scopes, it checks that a RETURN is not inside a loop,
 * that all RETURNs give the same number and types of values, and that a
 * program returning values returns on every path.  A block returns if it
 * ends with a RETURN, or with an IF whose two arms both return; nothing may
 * follow in a block that returns.  Division by zero, Z64 overflow, out-of-range shift
 * counts and array indices are not checked: they are undefined behaviour. */
int slp_verify(slong * where, const slp_t p);

/* Interpretation ************************************************************/

#define SLP_RUN_DEBUG 1

/* Runs p, which must be valid (see slp_verify), and a program, not the body
 * of a function.  args[k] points to argument
 * k, in the order of declaration: for a scalar, to an int64_t (Z64), an int
 * (CARRY, 0 or 1) or an element of the context (MAIN); for an array, to its
 * first entry, of type int64_t (Z64) or an element of the context (MAIN).
 * Returned values are written to ret[0] and ret[1] (Z64 as two's
 * complement, CARRY as 0 or 1, limbs and
 * elements of Z/nZ as they are, doubles as their bits and
 * floats as theirs in the low 32 bits), unless ret is NULL.
 *
 * Returns GR_SUCCESS, or the status of a failing MAIN operation, in which
 * case the outputs are unspecified.  With SLP_RUN_DEBUG, p is verified first
 * and undefined behaviour (array index out of range, a trip count violating
 * its loop facts, division by zero, Z64 overflow, a bad shift count, an
 * operand violating a precondition, a false ASSUME, iterations not
 * independent in a loop said to have them so) throws, naming the
 * instruction, and the function it is in, if any. */
int slp_run(uint64_t * ret, const slp_t p, void * const * args, int flags);

/* Evaluates op (MOVE to SET_BITS) on scalars as slp_run does.  type gives the types of its
 * operands, then of its outputs.  in[k] points to operand k, and out[k] to
 * where output k is written: a uint64_t for Z64 (as two's complement),
 * CARRY (0 or 1) and limbs, else an initialised element of ctx.  Returns
 * GR_SUCCESS, the status of a failing op, or GR_UNABLE if the op is
 * undefined on these operands. */
int _slp_eval(void * const * out, slp_op_t op, const uint8_t * type,
        const void * const * in, gr_ctx_t ctx);

/* Passes ********************************************************************/

/* Passes set q to a program with the same signature as p that behaves the
 * same where p succeeds, on any arguments.  q may be p.  Values are
 * renumbered.  Functions of p, which is not the body of one itself, are done each
 * by itself, and stay, called or not, with the arguments and results they have.
 *
 * slp_dce removes code whose results are not used: instructions besides
 * stores and returns, and loops and ifs containing neither and with unused
 * results, as well as unused carried values of loops and results of ifs.
 * As the status of what is removed does not count, p may fail where q
 * succeeds; and a removed do loop may not have terminated. */
void slp_dce(slp_t q, const slp_t p);

/* slp_simplify folds instructions whose operands are constants (unless
 * undefined or failing on them), applies identities such as x + 0 = x and
 * x - x = 0, turns products by 2^k into shifts (and over the limb ring,
 * quotients into shifts and remainders into masks), and merges an instruction with an earlier one with the same op
 * and operands that is visible from it, that is, not inside a loop or an if
 * arm that has ended.  The operands of commutative ops are put in a
 * canonical order, with constants second.  Instructions whose operands are
 * defined outside a loop are moved out of it, where that cannot make them
 * fail or be undefined (see licm.c).  Loops and ifs are kept as they are;
 * what becomes unused is left to slp_dce. */
void slp_simplify(slp_t q, const slp_t p);

/* Machine IR ****************************************************************/

/* The program as machine instructions of one target, on virtual registers.
 * An instruction has nr_def operands it defines, then nr_use it uses, all
 * virtual registers, at opnd[ins->opnd]; flags are virtual registers too,
 * of their own class.  op is a pseudo op (SLP_MIR_*) or an op of the
 * target; cc is a condition code, imm an immediate and aux a label, as the
 * op says.  single marks an op on floats, or a load or store of one, of
 * single precision (4 bytes); else ops on floats are on doubles, and loads
 * and stores move words.  width, if not 0, is the bits of a load or store
 * of an integer (8, 16 or 32), or of an op on words done in its 32-bit
 * form (32, where the target has one).  vec, if not 0, is the bytes of the
 * vectors of floats that an op of x86-64 is on, or that a load or store
 * moves.  A virtual register gets a register of its class (reg) from
 * register assignment, or before. */
typedef struct
{
    uint16_t op;
    uint8_t nr_def;
    uint8_t nr_use;
    uint8_t cc;
    uint8_t single;
    uint8_t width;
    uint8_t vec;
    uint32_t opnd;
    uint32_t aux;
    int64_t imm;
}
slp_mins_struct;

typedef slp_mins_struct * slp_mins_ptr;
typedef const slp_mins_struct * slp_mins_srcptr;

typedef struct
{
    uint8_t cls;                /* SLP_RC_* */
    uint8_t reg;                /* SLP_NOREG until assigned */
    uint8_t pref;               /* preferred register, or SLP_NOREG */
    uint8_t flags;              /* SLP_VREG_* */
    uint8_t cc;                 /* of flags: the condition that is its value,
                                   or SLP_NOCC */
    uint32_t spill;             /* stack slot, or SLP_NONE */
}
slp_vreg_struct;

typedef struct
{
    slp_arch_t arch;
    uint64_t features;          /* of the target, that the code may use */
    slp_model_t model;          /* of the target, that the code is tuned for */
    slp_mins_struct * ins;
    slong nr_ins;
    slong alloc_ins;
    uint32_t * opnd;
    slong nr_opnd;
    slong alloc_opnd;
    slp_vreg_struct * vreg;
    slong nr_vreg;
    slong alloc_vreg;
    slong nr_label;
    slong nr_slot;              /* stack slots of spilled registers */
    int wide;                   /* the slots that a vector takes */
    /* (see "Calls" in jit.h) */
    const struct slp_iface_struct * iface;  /* of the functions called */
    struct slp_iface_struct * self; /* if it is a function: its own; else NULL */
    slong nr_out;               /* words at the bottom of the frame, for the
                                   functions called */
    uint32_t sp;                /* the stack pointer, if instructions of a function
                                   may read arguments from memory; else SLP_NONE */
}
slp_mir_struct;

typedef slp_mir_struct * slp_mir_ptr;
typedef const slp_mir_struct * slp_mir_srcptr;

/* Bytes of machine code being written. */
typedef struct
{
    uint8_t * data;
    size_t len;
    size_t alloc;
}
slp_buf_struct;

typedef slp_buf_struct * slp_buf_ptr;

/* Compilation ***************************************************************/

/* Scratch memory: allocation bumps a pointer, and a reset releases
 * everything at once.  Blocks added when the arena runs out are merged into
 * one at the next reset, so that a reused arena settles on a single block. */
typedef struct
{
    char * base;
    size_t used;
    size_t alloc;
    size_t used_old;            /* in old */
    void ** old;                /* blocks filled since the last reset */
    slong nr_old;
    slong alloc_old;
}
slp_arena_struct;

typedef slp_arena_struct * slp_arena_ptr;

void _slp_arena_init(slp_arena_ptr a);
void _slp_arena_clear(slp_arena_ptr a);
void _slp_arena_reset(slp_arena_ptr a);

/* Returns n bytes aligned to 16, uninitialised. */
void * _slp_arena_alloc(slp_arena_ptr a, size_t n);

/* _slp_arena_release makes room again for what was allocated since _slp_arena_mark returned mark, which
 * is then no longer there: for work done many times between two resets. */
typedef struct
{
    slong nr_old;
    size_t used;
}
slp_arena_mark_struct;

slp_arena_mark_struct _slp_arena_mark(slp_arena_ptr a);
void _slp_arena_release(slp_arena_ptr a, slp_arena_mark_struct mark);

/* State reused from one compilation to the next. */
typedef struct
{
    slp_arena_struct arena;     /* reset at the start of each compilation */
    slp_struct work;            /* the program being transformed */
    slp_struct tmp;             /* the output of a pass, before work */
    slp_struct alt;             /* work done in another way */
    slp_struct zn;              /* work over Z/nZ, before it is lowered in several ways, */
    slp_struct low;             /* and after the best so far */
    slp_struct base;            /* work before its loops are widened, */
    slp_struct best;            /* and as widened in the best way so far */
    slp_struct one;             /* and not widened, but lowered and split */
    slp_mir_struct mir;
    slp_buf_struct code;        /* the machine code of the last compilation */
    slp_buf_struct fcode;       /* that of its functions, before it is put after
                                   that of the program */
    slp_buf_struct bcode;       /* the best of several ways to compile a program */
    slp_arena_struct farena;    /* what is kept while functions are compiled */
    slong nr_func;              /* the functions in code that are called */
    int redc;                   /* whether residues of several limbs were last put in
                                   Montgomery's form */
    double turns;               /* the time estimated for the last program with iterations
                                   in turns (see _slp_compiler_widen), by that
                                   without, or 1 if they are not */
    slp_target_struct host;     /* detected at init */
    struct slp_costs_struct * costs;    /* measured of it, or NULL */
    double cache[2];            /* the bytes of its caches of levels 2 and 3, */
    int caches;                 /* if this is 1; 0 if not yet asked for, -1
                                   if not known */
    gr_ctx_t limb;              /* the limb ring, of work and tmp once a
                                   program over Z/nZ has been lowered ... */
    gr_ctx_t limb32;            /* ... that of 32 bits, if its elements are, */
    gr_ctx_t dbl;               /* ... or that of doubles, if they are faster */
}
slp_compiler_struct;

typedef slp_compiler_struct slp_compiler_t[1];
typedef slp_compiler_struct * slp_compiler_ptr;

void slp_compiler_init(slp_compiler_t c);
void slp_compiler_clear(slp_compiler_t c);

/* Measures what ops cost on the host, which c then uses in place of the tables
 * that there are for some models (Zen 4, Golden Cove and Apple M4), for
 * choosing vectors and lanes for the host: what others make of the same
 * program may differ.  This takes some 10 to 60 seconds, in which nothing else
 * should run.  It is never done if not asked for.  Returns SLP_SUCCESS; or,
 * leaving c as it was, SLP_ERR_UNSUPPORTED if there is no JIT with vectors for
 * the host, or SLP_ERR_BUSY if the machine did not run steadily. */
int slp_compiler_measure(slp_compiler_t c);

#ifdef FLINT_HAVE_FILE
/* Writes what slp_compiler_measure found to fp, as lines of text, or reads it
 * from there, for other compilers on the same machine.  Returns SLP_SUCCESS;
 * SLP_ERR_UNSUPPORTED if c has nothing measured to write, the processor is not
 * recognised, or what is read is of another one, of other features of it, or
 * by another version; or SLP_ERR_FORMAT if it is not what was written, or
 * writing failed.  Reading leaves c as it was if it fails. */
int slp_compiler_fprint_costs(FILE * fp, const slp_compiler_t c);
int slp_compiler_fread_costs(slp_compiler_t c, FILE * fp);
#endif

/* Sets c->work to p optimised: for now, slp_simplify then slp_dce.  c->work refers
 * to the context of p, which must exist until the next call, or until
 * slp_compiler_clear if c->work has MAIN constants.  p must be valid; builds
 * with assertions check this with slp_verify, and check the output of
 * each pass likewise. */
void slp_compiler_optimize(slp_compiler_t c, const slp_t p);

/* As slp_compiler_optimize, with the relaxations fp (SLP_FP_*) for
 * _slp_simplify; with any, it runs both passes twice, as what simplify
 * makes of the relaxations may leave loops in the second round. */
void _slp_compiler_optimize(slp_compiler_t c, const slp_t p, uint32_t fp);

/* As slp_inline, but the functions f of p with keep[f] not 0 (none, if keep is
 * NULL) stay, in their order, and so do the calls of them.  Each of them then has one
 * RETURN, its last instruction (of no values, if it returns none).  Scratch memory
 * comes from a. */
int _slp_inline(slp_t q, const slp_t p, const uint8_t * keep, slp_arena_ptr a);

/* As slp_dce, with scratch memory from a.  q must be empty and not p. */
void _slp_dce(slp_t q, const slp_t p, slp_arena_ptr a);

/* As slp_simplify, with scratch memory from a, and with the relaxations fp
 * (SLP_FP_*) of the instructions on doubles that are not exact: they get
 * them as flags, and simplify applies what they allow (see simplify.c).
 * q must be empty and not p. */
void _slp_simplify(slp_t q, const slp_t p, uint32_t fp, slp_arena_ptr a);

/* Sets q, which must be empty and over the limb ring of width W, to p, over
 * Z/nZ with elements of W bits (see _slp_ctx_nmod), or of 32 where W = 64, or
 * of 64 where W = 32 if n is less than 2^32 and no array of p has elements of
 * more than 32, its arithmetic written out on limbs (see
 * lower.c), with scratch memory from a.  how says what suits vectors of limbs of 64 bits
 * of the target: with SLP_LOWER_SIGNS to select by their top bits, for n < 2^63, instead
 * of by MINs, and with SLP_LOWER_HALVES to sum products of halves of them (for tests
 * also with SLP_LOWER_PIECE(k), 0 < k < 32, to do so over at most 2^k iterations of a
 * loop), and with SLP_LOWER_IFMA to reduce products of them by MADD52LO and MADD52HI,
 * if n is such that _slp_lower_has_ifma(n).  q may also be over the ring of doubles, if n is
 * such that _slp_lower_has_doubles(n), and how does not matter then: values are doubles, but
 * in memory they are words, and so are scalar arguments and what is returned (Z64).
 * The arguments, arrays and returned
 * values of q are those of p, as words, of the size they have in p.  Returns
 * SLP_SUCCESS, or SLP_ERR_UNSUPPORTED for an op that has no such form, with q then
 * only good for being cleared or reset. */
#define SLP_LOWER_SIGNS     1
#define SLP_LOWER_HALVES    2
#define SLP_LOWER_IFMA      4
#define SLP_LOWER_PIECE(k)  ((k) << 8)
int _slp_lower_nmod(slp_t q, const slp_t p, int how, slp_arena_ptr a);
int _slp_lower_has_ifma(ulong n);

/* Whether p, over Z/nZ and with products on vectors, is surely best lowered to products
 * of 52 bits, of which a register holds w: the others are then not tried, as that takes
 * most of the time to compile.  In loops, on whole registers, these were never estimated
 * to take over 11% longer than by limbs or 3% than by doubles, nor seen to be slower.
 * But doubles are cheaper to have fewer lanes of, and have fewer constants, that matter
 * outside loops; and where vectors are put together from elements, all are tried. */
int _slp_ifma_best(const slp_t p, int w);
int _slp_lower_has_doubles(ulong n);

/* The limb ring, held by c, that p, over Z/nZ, is lowered to if vectors are
 * used, or if it has values of several lanes, while else it is lowered to limbs
 * of 64 bits: that of 32 bits if n is less than 2^32 and the elements of all
 * arrays have at most these (see slp_arr_word). */
gr_ctx_struct * _slp_compiler_limb(slp_compiler_t c, const slp_t p);

/* The instructions of a program to move out of loops (see licm.c).  Those
 * moved to just before the LOOP_BEGIN, DO_BEGIN or IF ix are, in order,
 * link[ix], link[link[ix]], ... up to SLP_NONE; moved[i] is set for those
 * moved.  Both are NULL if the program has no loops. */
typedef struct
{
    uint32_t * link;
    char * moved;
}
slp_licm_struct;

typedef slp_licm_struct * slp_licm_ptr;
typedef const slp_licm_struct * slp_licm_srcptr;

/* Sets h to the moves for p, with memory from a, and returns their
 * number. */
slong _slp_licm(slp_licm_ptr h, const slp_t p, slp_arena_ptr a);

/* Whether the instruction ins of p, not a control op, LOAD, STORE or ASSUME,
 * with operands s, may run where it does not in p: it neither fails nor is
 * undefined, whatever its operands (see licm.c).  limb and flt say whether
 * the ring is the limb ring, or a float ring. */
int _slp_safe(slp_srcptr p, slp_ins_srcptr ins, const uint32_t * s, int limb, int flt);

/* Sets q to p with its short straight loops unrolled (see unroll.c), which
 * slp_compile does after slp_compiler_optimize, and returns how many were;
 * if none, q is left empty.  The target keeps at most carries carries in
 * its flags around a loop (at least 1), and a short loop keeping more than
 * one there is unrolled wide times (4 or 8), for what its end costs.  A
 * loop may be made one entered between its copies if the target can
 * enter one so and its copies need at most budget registers (0: never).
 * With turns, two such chains, each with its carry in the flags, add in turns to a sum
 * of two words that carries nothing out.
 * Scratch memory comes from a.  q must be empty and not p. */
slong _slp_unroll(slp_t q, const slp_t p, int carries, int wide, int budget, int turns, slp_arena_ptr a);

/* Sets q to p with its carry networks summed again in chains (see
 * columns.c), for a target that keeps carries apart (as _slp_unroll),
 * which slp_compile does after _slp_unroll, and returns how many were; if
 * none, q is left empty.  Scratch memory comes from a.  q must be empty
 * and not p. */
slong _slp_columns(slp_t q, const slp_t p, int carries, slp_arena_ptr a);

/* Sets r[ix], for each instruction ix of p, to whether it is a LOAD or
 * STORE in an arm of an if for which what SLP_INS_EXISTS says is seen to
 * hold (see exists.c), and returns how many are.  Scratch memory comes from
 * a. */
slong _slp_exists(uint8_t * r, const slp_t p, slp_arena_ptr a);

/* Whether x and y of p are seen to be the same Z64: the same value, or
 * computed in the same way. */
int _slp_same(slp_srcptr p, slp_val x, slp_val y);

/* Whether each value carried by the loop from the LOOP_BEGIN begin of p to the
 * LOOP_END end is a sum, one that is only updated by an op that may be regrouped
 * (see sums.c), which op[k] is then set to: ADD, MUL, MIN, MAX, AND, OR or XOR.
 * So it is if the loop carries nothing.  Scratch memory comes from a. */
int _slp_sums(uint8_t * op, const slp_t p, slong begin, slong end, slp_arena_ptr a);

/* Sets q to p with its loops whose iterations are said to be independent and
 * which carry nothing but sums (see _slp_sums), but for those that _slp_widen
 * takes as they are, cut into loops of w = 2, 4, ..., 64 iterations, that it
 * does take, and a rest, that first into such of v < w (a power of 2, or 0:
 * not) iterations (see cut.c), and returns how many were; if none, q is left
 * empty.  The last rest is a loop that runs as often as there are iterations left
 * (SLP_REST_SINGLE), or, where it can be, one of as many as before for _slp_widen, of
 * which only those do anything (SLP_REST_MASKED), or this but if there were fewer
 * from the start and there are sums (SLP_REST_AFTER).  With SLP_REST_SCALARS, for lanes that are
 * made scalars after, the last rest is as the first of these, loops of a constant count above w are cut too, and
 * the loads and stores may be of any elements.  A loop of which it is not
 * known how often it runs (see slp_loop_expect) is taken to run SLP_TRIPS times if
 * few = 0; else it is done as it was if it turns out to run fewer than few times,
 * and sums in pieces of v < w, if not 0, unless it runs many times.  Of nested loops only the innermost that can be is, and only if it loads or
 * stores consecutive elements.  Scratch memory comes from a.  q must be empty and
 * not p. */
enum { SLP_REST_SINGLE, SLP_REST_MASKED, SLP_REST_AFTER, SLP_REST_SCALARS };

slong _slp_cut(slp_t q, const slp_t p, int w, int v, int masks, int few, slp_arena_ptr a);

/* Sets q to p with its loops of a constant count from 2 to 64, whose
 * iterations are said to be independent and which carry nothing but sums, replaced
 * by their bodies on values of as many lanes, where all lanes take the same
 * way through it, but for ifs that SELs can take the place of (see widen.c),
 * and returns how many were; if none, q is left empty.  Elements that a lane
 * does not store to may be written back as they were.  Of nested loops only
 * the outermost that can be is.  An arm of an if that SELs take the place of
 * is only run if any lane takes it where guard, an array for the
 * instructions of p, or NULL for all 0, is not 0 at the IF (for the then
 * arm) or ELSE that it is after: it is then how often one does, as the
 * flags of an IF have it.  This is to be done after slp_simplify, and
 * followed by it, which merges what is made more than once.  Sums are kept in
 * lanes, also by the loops around that only pass them on, and then added up
 * by PERMs of at most reg lanes, as a register of the target holds, or by
 * EXTRACTs if reg is 1.  With masks, loads and stores in arms may be LOAD_IFs
 * and STORE_IFs.  Scratch memory comes from a.  q must be empty and not p. */
slong _slp_widen(slp_t q, const slp_t p, const uint8_t * guard, int reg, int masks, slp_arena_ptr a);

/* Sets q to p with each value of several lanes split into values that a
 * register holds (see split.c): for op, lanes[op] is the number of lanes
 * of MAIN for which the target has it, or 1, and lanes[SLP_OP_BROADCAST]
 * that of its registers; if it is lanes[SLP_OP_SEL] too, the target also has
 * vectors of as many CARRYs.  A shift is one by the same count in all
 * lanes, and a PERM one that rotates or exchanges lanes (see _slp_perm_kind).
 * An op the target does not have is done on the lanes one by one.
 * Returns SLP_SUCCESS, or SLP_ERR_UNSUPPORTED if a loop or if would pass on
 * too many values, or an offset is too large.  Scratch memory comes from a.
 * q must be empty and not p. */
int _slp_split(slp_t q, const slp_t p, const uint8_t * lanes, slp_arena_ptr a);

/* Of c->work, optimised (by _slp_compiler_optimize), makes the program that
 * registers of the target t can hold: widens its loops, those of n
 * iterations cut by _slp_cut into pieces of the W found best, if that is
 * estimated to take less time than scalars, for Z/nZ those of 64 bits,
 * and if t has registers of several lanes of its ring, then lowers it if it is
 * over Z/nZ (see _slp_lower_nmod and _slp_compiler_limb), and splits the
 * values of several lanes.  Returns SLP_SUCCESS, or as those do.
 *
 * Over Z/nZ with n of several limbs nothing has vectors, but iterations may be done
 * W = 2 or 4 in turns (see _slp_compiler_turns), if that is estimated to take less time. */
int _slp_compiler_widen(slp_compiler_t c, const slp_target_struct * t, uint32_t fp);

/* Sets c->work to p, optimised (and not c->work), with the iterations of its loops that are independent done
 * w = 2, 4, ... at once, by an op of each in turns, on scalars, and those left one by one (or as many at once
 * if their count is known).  Returns 0 if there is no such loop, and c->work is then undefined. */
int _slp_compiler_turns(slp_compiler_t c, const slp_t p, int w, uint32_t fp);

/* Compiled code *************************************************************/

/* Machine code in memory of its own, which is executable but never writable
 * at the same time.  entry follows the platform calling convention, with
 * the arguments of the program in order (a double as a double, a float as
 * a float, the others as words), returning one value as its type and two
 * as a struct of them; boxed is called as
 * boxed(ret, args), with ret and args as for slp_run.  Both are NULL until
 * code is set. */
typedef struct
{
    void * base;                /* the mapping */
    size_t size;
    void * entry;
    void * boxed;
}
slp_code_struct;

typedef slp_code_struct slp_code_t[1];
typedef slp_code_struct * slp_code_ptr;

void slp_code_init(slp_code_t f);
void slp_code_clear(slp_code_t f);

/* Replaces the code of f by the len bytes at code, with entry at its start
 * and boxed at offset boxed (or NULL if boxed is negative).  Returns
 * SLP_SUCCESS, or SLP_ERR_UNSUPPORTED if executable memory cannot be had
 * on this system, in which case f is left empty. */
int _slp_code_set(slp_code_t f, const void * code, size_t len, slong boxed);

/* Compiles p into f, for the target of opts (which may be NULL), or the
 * host.  Returns SLP_SUCCESS, or SLP_ERR_UNSUPPORTED if p, its ring or the
 * target is not supported (yet), in which case f is left as it was.  The
 * code is also left in c->code, with the native entry at offset 0; for a
 * target that is not the host, only there, and f is left as it was.  p
 * must be valid; the compiled code has no checks, so it is undefined what
 * it does where slp_run in debug mode would fail.  The context of p must
 * exist as long as for slp_compiler_optimize; f does not need it. */
int slp_compile(slp_code_t f, slp_compiler_t c, const slp_t p, slp_opts_srcptr opts);

/* Plans *********************************************************************/

/* How a program is to be compiled, for one instance or for a batch of many,
 * and the layouts of its data that this takes.  The caller says what it
 * wants by slp_plan_share and slp_plan_fix, slp_plan chooses the rest, and
 * the data is laid out as args and ret then say.
 *
 * Of a batch, a scalar that varies is an array of one element an instance,
 * and so is a returned value; a shared one is passed as it is, whatever its
 * layout.  A CARRY that varies or is returned is laid out as the Z64 0 or
 * 1. */
typedef struct
{
    slp_layout_ptr args;        /* by argument, in the order declared */
    uint8_t * fixed;            /* ... whether the caller chose its layout */
    slong nr_args;
    int word;                   /* as slp_plan_word was given, or 0 */
    double expect;              /* as slp_plan_expect was given, or 0 */
    slp_layout_struct ret[2];   /* of the returned values */
    int nr_ret;
    int batch;
    int lanes;                  /* the instances computed at once; the
                                   number of a batch must be a multiple */
    uint32_t fp;                /* as in the options, */
    slp_objective_t objective;  /* but never DEFAULT, */
    slp_calls_t calls;          /* as in the options, */
    slp_target_struct target;   /* and never NULL */
}
slp_plan_struct;

typedef slp_plan_struct slp_plan_t[1];
typedef slp_plan_struct * slp_plan_ptr;
typedef const slp_plan_struct * slp_plan_srcptr;

/* Inits plan for p, for a batch if batch is not 0.  Of a batch, the Z64
 * scalars start as shared, and all else as varying. */
void slp_plan_init(slp_plan_t plan, const slp_t p, int batch);
void slp_plan_clear(slp_plan_t plan);

/* Says whether argument k is the same for all instances of the batch.  An
 * array that is written cannot be.  Undoes slp_plan_fix. */
void slp_plan_share(slp_plan_t plan, slong k, int shared);

/* Asks for elements of word bits, 8, 16, 32 or 64, in memory for all MAIN
 * arrays that are not fixed, those of scalars that vary and of the values
 * returned by a batch included.  Fewer bits than the ring has are for Z/nZ, if
 * n is at most 2^word, and are often faster for arrays larger than the caches,
 * but mostly slower for smaller ones.
 *
 * If word is 0, as at first, the elements of an array are as slp_arr_word said,
 * and slp_plan chooses for the others: as the ring has them, but over Z/nZ fewer
 * bits, if n fits, where that is estimated to be faster.  So 32 bits where the ring
 * has 64 and there are vectors for 32 only; and otherwise where the arrays are
 * so large that memory is what the time goes to.  This last it only does if it knows how large they are: by
 * lengths that are constants, or counts of loops of which slp_loop_expect
 * said how often they run, and of a batch by slp_plan_expect.  For the host this goes
 * by the caches of the cores that the calling thread may run on when c first plans
 * such, the smallest if they differ: so the layouts may be others on another
 * machine, or if the thread is bound to other cores. */
void slp_plan_word(slp_plan_t plan, int word);

/* Says that a batch is of about m instances, or if m is 0, as at first, that
 * this is not known, and then that they are many.  It is only used to choose
 * between ways of doing the same (see slp_loop_expect), such as how many lanes
 * to have: the last block is whole, so that many are slow for few instances. */
void slp_plan_expect(slp_plan_t plan, double m);

/* Fixes the layout of argument k to l, shared or not as l is; or to that of
 * p, with the instances one after the other, shared or not as it was. */
void slp_plan_fix(slp_plan_t plan, slong k, const slp_layout_t l);
void slp_plan_fix_native(slp_plan_t plan, slong k);

/* Chooses what is not fixed in plan, which must be of p, for the options
 * opts (which may be NULL).  May be called again, for other options.  The
 * lanes are those of the layouts fixed that are not shared, which must
 * agree.  If there are none, they are chosen for the least time an instance
 * (or for all those that slp_plan_expect said)
 * that is estimated for the program of slp_batch on the target (see
 * cost.c), from 1 and the first few powers of 2 times the lanes of a
 * register: more than those of one let several instances be done at once
 * where each waits for its own results.  They are 1 if the target has no
 * vectors for the ring, or the objective is latency.  Over Z/nZ with n of
 * several limbs, n odd, the arrays that nothing was said of are in Montgomery's
 * form if that is estimated to be faster, not counting what slp_pack and
 * slp_unpack take to convert.  The lanes are chosen as if
 * functions were in place of their calls, and if there is one, the form with
 * them called, but with SLP_CALLS_NEVER.  If the vector_bits of
 * the target are 0, and which vectors are best on its model depends on the
 * program (Zen 4, or a host with AVX-512 that was measured), those of 512 bits are chosen unless they are estimated to be
 * slower by more than a little, and the choice is set in plan->target.
 * Returns SLP_SUCCESS, or
 *
 *   - SLP_ERR_ARG if plan is not of p, or a layout is not valid for its
 *     argument (0 lanes, of words it cannot have, shared with more than one
 *     lane, or shared though written), or the elements cannot have the word
 *     asked for;
 *   - SLP_ERR_UNSUPPORTED if there is no JIT for the target, the ring is
 *     not one of words, or of Z/nZ with n of several limbs, a length varies, layouts fixed
 *     have different lanes, or several where n has several limbs, or one has digits, or a form
 *     that is not for the ring;
 *
 * and then the layouts are unspecified, but what was asked for is kept. */
int slp_plan(slp_plan_t plan, slp_compiler_t c, const slp_t p, slp_opts_srcptr opts);

/* Sets q, which must be empty, over the ring of p, and not p, to the program
 * doing p for each of m instances, with the data laid out as plan has it,
 * after slp_plan gave SLP_SUCCESS for p, for a batch.  The arguments of q
 * are those of p, with input arrays for scalars that vary, then an output
 * array for each value that p returns, and then m, a Z64 >= 0 that the lanes
 * W of plan divide.  The words of the arrays are those of plan, whatever
 * those of p, and so are their forms.  q is
 *
 *     for b in 0..m/W: for l in 0..W: p, with element i of an array that
 *         varies, of len elements, being element (b len + i) W + l
 *
 * (without the inner loop if W = 1), and these loops are said to have
 * independent iterations.  Returns SLP_SUCCESS, SLP_ERR_ARG if
 * plan is not one for a batch of p, or SLP_ERR_UNSUPPORTED if p has a RETURN
 * other than as its last instruction, or SEAMs; q is then only good for
 * being cleared or reset.  The functions of p are put in place of their calls
 * first (see slp_inline) if W > 1 or the options of the plan had
 * SLP_CALLS_NEVER, and else q has them too. */
int slp_batch(slp_t q, const slp_t p, const slp_plan_t plan);

/* Compiles p into f as slp_compile does, but as plan, from slp_plan, says:
 * for its target and options, with arrays of the words and forms it says, and if it
 * is for a batch, the program of slp_batch. */
int slp_compile_plan(slp_code_t f, slp_compiler_t c, const slp_t p, const slp_plan_t plan);

/* Random programs ***********************************************************/

/* Presets for slp_randtest_opts_init. */
#define SLP_RAND_STRAIGHT   0   /* no control flow */
#define SLP_RAND_LOOP       1   /* one loop with carried values */
#define SLP_RAND_NEST       2   /* nested loops */
#define SLP_RAND_BRANCHY    3   /* ifs, yields and early returns */
#define SLP_RAND_MIXED      4

/* Weights are relative; a weight of 0 disables.  w_op weights the
 * instructions MOVE to SET_BITS, and the constructs LOAD, STORE, LOOP_BEGIN (a
 * for loop), DO_BEGIN (a do loop), IF (an if), ELSE (an if with an else
 * arm), RETURN (an early return) and CALL (where there are functions to
 * call).  w_type weights the type of the first
 * operand.  Ops that may fail or whose results may grow without bound over
 * the ring (such as DIV_2EXP over Z or INV over a ring that is not a field)
 * are never generated, whatever their weight. */
typedef struct
{
    slong nr_ins;               /* target number of instructions, approximate */
    int max_depth;              /* nesting of loops and ifs */
    int nr_scalars;             /* scalar arguments, besides sizes */
    int nr_arrays;              /* array arguments */
    int max_carried;            /* carried values of a loop */
    int max_res;                /* results of an if */
    int nr_ret;                 /* values returned, or -1 for random */
    int nr_funcs;               /* functions, at first 0 */
    int64_t max_n;              /* largest size argument */
    slong max_bits;             /* over Z: bound on the bits of MAIN values */
    uint16_t w_op[SLP_OP_COUNT];
    uint16_t w_type[SLP_TYPE_COUNT];
    uint16_t locality;          /* per mille of operands taken from the most
                                   recent values instead of from all */
    uint16_t edge;              /* per mille of constants and inputs taken
                                   from a set of edge values */
    uint16_t exact;             /* per mille of instructions MOVE to SET_BITS
                                   with SLP_INS_EXACT */
}
slp_randtest_opts_struct;

typedef slp_randtest_opts_struct * slp_randtest_opts_ptr;
typedef const slp_randtest_opts_struct * slp_randtest_opts_srcptr;

/* The values an argument, or the entries of an array argument, may take. */
#define SLP_RAND_ARG_ANY    0   /* CARRY, or MAIN over a finite ring */
#define SLP_RAND_ARG_RANGE  1   /* Z64 in [lo, hi] */
#define SLP_RAND_ARG_SIZE   2   /* Z64 in [lo, hi] and divisible by mult */
#define SLP_RAND_ARG_BITS   3   /* MAIN over Z with absolute value < 2^hi */
#define SLP_RAND_ARG_DERIVED 4  /* Z64 equal to argument base plus lo */

typedef struct
{
    uint8_t kind;
    uint8_t _unused[3];
    int32_t mult;
    uint32_t base;
    uint32_t _unused1;
    int64_t lo;
    int64_t hi;
}
slp_randtest_arg_struct;

typedef slp_randtest_arg_struct * slp_randtest_arg_ptr;
typedef const slp_randtest_arg_struct * slp_randtest_arg_srcptr;

/* What a random program may be given: for each argument, in ABI order. */
typedef struct
{
    slp_randtest_arg_struct * args;
    slong nr_args;
    slong alloc_args;
    uint16_t edge;
}
slp_randtest_spec_struct;

typedef slp_randtest_spec_struct slp_randtest_spec_t[1];

/* Arguments for slp_run: ptr[k] points to argument k. */
typedef struct
{
    void ** ptr;
    slong * len;                /* per argument: length of an array, or 0 */
    uint8_t * type;
    uint8_t * is_array;
    uint8_t * word;             /* of the elements of an array, as in slp_arg_struct */
    slong nr_args;
    gr_ctx_struct * ctx;
}
slp_randtest_args_struct;

typedef slp_randtest_args_struct slp_randtest_args_t[1];

void slp_randtest_opts_init(slp_randtest_opts_ptr o, gr_ctx_t ctx, int preset);

void slp_randtest_spec_init(slp_randtest_spec_t spec);
void slp_randtest_spec_clear(slp_randtest_spec_t spec);

/* Sets p to a random valid program over its context, and spec to the
 * arguments it may be given.  Whatever arguments satisfy spec, the program
 * has no undefined behaviour and no MAIN operation fails: the generator
 * inserts guards (masks, selects) where needed.  Its functions, if o asks for
 * any, are random too, may call earlier ones, and need not all be called; how
 * much is done in calls is bounded, however they are nested.  The ring must be the limb
 * ring, Z, finite or a float ring.  p and spec keep their allocations, and
 * are grown to the bounds below at most once. */
void slp_randtest(slp_t p, slp_randtest_spec_t spec, flint_rand_t state,
        slp_randtest_opts_srcptr o);

/* Upper bounds on the instructions, values, ext slots and arguments of a
 * program from slp_randtest with options o, without its functions. */
void _slp_randtest_bounds(slong * nr_ins, slong * nr_vals, slong * nr_ext,
        slong * nr_args, slp_randtest_opts_srcptr o);

void slp_randtest_args_init(slp_randtest_args_t a, const slp_t p);
void slp_randtest_args_clear(slp_randtest_args_t a);

/* Draws arguments for p satisfying spec, with array lengths given by the
 * drawn sizes.  Output arrays are filled too, with arbitrary values. */
void slp_randtest_args_rand(slp_randtest_args_t a, const slp_t p,
        const slp_randtest_spec_t spec, flint_rand_t state);

/* Sets b to a copy of a; both must have been initialised for programs with
 * the same signature. */
void slp_randtest_args_set(slp_randtest_args_t b, const slp_randtest_args_t a);

/* Whether a and b hold the same arguments, array lengths included. */
int slp_randtest_args_equal(const slp_randtest_args_t a, const slp_randtest_args_t b);

void slp_randtest_args_print(const slp_randtest_args_t a);

/* Runs p and q, which must have the same signature, nr times on arguments
 * drawn for spec, in debug mode.  Returns 1 if both succeed every time,
 * returning the same values and leaving the same arguments (so the same
 * output and in-place arrays), and 0 otherwise. */
int slp_randtest_equivalent(const slp_t p, const slp_t q,
        const slp_randtest_spec_t spec, flint_rand_t state, slong nr);

/* Samplers shared with the generator. */
int64_t _slp_randtest_z64(flint_rand_t state, int64_t lo, int64_t hi, int edge);
int64_t _slp_randtest_size(flint_rand_t state, int64_t lo, int64_t hi, int32_t mult, int edge);
void _slp_randtest_main(gr_ptr x, flint_rand_t state, gr_ctx_t ctx, slong bits, int edge);

/* A modulus from 1 on, often close to a bound where the reductions of
 * _slp_lower_nmod change. */
ulong _slp_randtest_modulus(flint_rand_t state);

/* Initialises ctx to Z/nZ for a random n, a prime at times, with elements of
 * 64 or 32 bits (where the programs over it can be compiled). */
void _slp_randtest_nmod(gr_ctx_t ctx, flint_rand_t state);

/* Gives arrays of p, if over Z/nZ, random words that they may have. */
void _slp_randtest_words(slp_t p, flint_rand_t state);

/* Instructions **************************************************************/

/* These do not check for space; the caller must ensure that ins, vals and
 * (for loops and ifs) ext are large enough. */

#define SLP_OP1(opcode, otype)            \
    slp_ins_ptr ins = p->ins + p->nr_ins; \
    slp_val r = p->nr_vals;               \
                                          \
    ins->op = opcode;                     \
    ins->flags = p->ins_flags;            \
    ins->nr_in = 1;                       \
    ins->nr_out = 1;                      \
    ins->out0 = r;                        \
    ins->in[0] = a;                       \
                                          \
    p->vals[r].type = otype;              \
    p->vals[r].kind = SLP_VAL_INS;        \
    p->vals[r].lanes = p->vals[a].lanes;  \
    p->vals[r].aux = p->nr_ins;           \
                                          \
    p->nr_ins++;                          \
    p->nr_vals++;                         \
    return r

#define SLP_OP2(opcode, otype)            \
    slp_ins_ptr ins = p->ins + p->nr_ins; \
    slp_val r = p->nr_vals;               \
                                          \
    ins->op = opcode;                     \
    ins->flags = p->ins_flags;            \
    ins->nr_in = 2;                       \
    ins->nr_out = 1;                      \
    ins->out0 = r;                        \
    ins->in[0] = a;                       \
    ins->in[1] = b;                       \
                                          \
    p->vals[r].type = otype;              \
    p->vals[r].kind = SLP_VAL_INS;        \
    p->vals[r].lanes = p->vals[a].lanes;  \
    p->vals[r].aux = p->nr_ins;           \
                                          \
    p->nr_ins++;                          \
    p->nr_vals++;                         \
    return r

#define SLP_OP3(opcode, otype)            \
    slp_ins_ptr ins = p->ins + p->nr_ins; \
    slp_val r = p->nr_vals;               \
                                          \
    ins->op = opcode;                     \
    ins->flags = p->ins_flags;            \
    ins->nr_in = 3;                       \
    ins->nr_out = 1;                      \
    ins->out0 = r;                        \
    ins->in[0] = a;                       \
    ins->in[1] = b;                       \
    ins->in[2] = c;                       \
                                          \
    p->vals[r].type = otype;              \
    p->vals[r].kind = SLP_VAL_INS;        \
    p->vals[r].lanes = p->vals[a].lanes;  \
    p->vals[r].aux = p->nr_ins;           \
                                          \
    p->nr_ins++;                          \
    p->nr_vals++;                         \
    return r

#define SLP_OP2_2(opcode, otype0, otype1) \
    slp_ins_ptr ins = p->ins + p->nr_ins; \
    slp_val r = p->nr_vals;               \
                                          \
    ins->op = opcode;                     \
    ins->flags = p->ins_flags;            \
    ins->nr_in = 2;                       \
    ins->nr_out = 2;                      \
    ins->out0 = r;                        \
    ins->in[0] = a;                       \
    ins->in[1] = b;                       \
                                          \
    p->vals[r].type = otype0;             \
    p->vals[r].kind = SLP_VAL_INS;        \
    p->vals[r].lanes = p->vals[a].lanes;  \
    p->vals[r].aux = p->nr_ins;           \
    p->vals[r + 1].type = otype1;         \
    p->vals[r + 1].kind = SLP_VAL_INS;    \
    p->vals[r + 1].lanes = p->vals[a].lanes; \
    p->vals[r + 1].aux = p->nr_ins;       \
                                          \
    p->nr_ins++;                          \
    p->nr_vals += 2;                      \
                                          \
    if (r0 != NULL) *r0 = r;              \
    if (r1 != NULL) *r1 = r + 1

#define SLP_OP3_2(opcode, otype0, otype1) \
    slp_ins_ptr ins = p->ins + p->nr_ins; \
    slp_val r = p->nr_vals;               \
                                          \
    ins->op = opcode;                     \
    ins->flags = p->ins_flags;            \
    ins->nr_in = 3;                       \
    ins->nr_out = 2;                      \
    ins->out0 = r;                        \
    ins->in[0] = a;                       \
    ins->in[1] = b;                       \
    ins->in[2] = c;                       \
                                          \
    p->vals[r].type = otype0;             \
    p->vals[r].kind = SLP_VAL_INS;        \
    p->vals[r].lanes = p->vals[a].lanes;  \
    p->vals[r].aux = p->nr_ins;           \
    p->vals[r + 1].type = otype1;         \
    p->vals[r + 1].kind = SLP_VAL_INS;    \
    p->vals[r + 1].lanes = p->vals[a].lanes; \
    p->vals[r + 1].aux = p->nr_ins;       \
                                          \
    p->nr_ins++;                          \
    p->nr_vals += 2;                      \
                                          \
    if (r0 != NULL) *r0 = r;              \
    if (r1 != NULL) *r1 = r + 1

SLP_INLINE slp_val slp_move(slp_t p, slp_val a) { SLP_OP1(SLP_OP_MOVE, p->vals[a].type); }
SLP_INLINE slp_val slp_neg (slp_t p, slp_val a) { SLP_OP1(SLP_OP_NEG,  p->vals[a].type); }
SLP_INLINE slp_val slp_sqr (slp_t p, slp_val a) { SLP_OP1(SLP_OP_SQR,  p->vals[a].type); }
SLP_INLINE slp_val slp_not (slp_t p, slp_val a) { SLP_OP1(SLP_OP_NOT,  p->vals[a].type); }
SLP_INLINE slp_val slp_clz (slp_t p, slp_val a) { SLP_OP1(SLP_OP_CLZ,  p->vals[a].type); }
SLP_INLINE slp_val slp_ctz (slp_t p, slp_val a) { SLP_OP1(SLP_OP_CTZ,  p->vals[a].type); }
SLP_INLINE slp_val slp_popcnt(slp_t p, slp_val a) { SLP_OP1(SLP_OP_POPCNT, p->vals[a].type); }
SLP_INLINE slp_val slp_inv (slp_t p, slp_val a) { SLP_OP1(SLP_OP_INV,  p->vals[a].type); }
SLP_INLINE slp_val slp_abs (slp_t p, slp_val a) { SLP_OP1(SLP_OP_ABS,  p->vals[a].type); }
SLP_INLINE slp_val slp_sqrt(slp_t p, slp_val a) { SLP_OP1(SLP_OP_SQRT, p->vals[a].type); }
SLP_INLINE slp_val slp_round(slp_t p, slp_val a) { SLP_OP1(SLP_OP_ROUND, p->vals[a].type); }
SLP_INLINE slp_val slp_floor(slp_t p, slp_val a) { SLP_OP1(SLP_OP_FLOOR, p->vals[a].type); }
SLP_INLINE slp_val slp_ceil(slp_t p, slp_val a) { SLP_OP1(SLP_OP_CEIL, p->vals[a].type); }
SLP_INLINE slp_val slp_set_z64(slp_t p, slp_val a) { SLP_OP1(SLP_OP_SET_Z64, SLP_MAIN); }
SLP_INLINE slp_val slp_get_z64(slp_t p, slp_val a) { SLP_OP1(SLP_OP_GET_Z64, SLP_Z64); }
SLP_INLINE slp_val slp_get_bits(slp_t p, slp_val a) { SLP_OP1(SLP_OP_GET_BITS, SLP_Z64); }
SLP_INLINE slp_val slp_set_bits(slp_t p, slp_val a) { SLP_OP1(SLP_OP_SET_BITS, SLP_MAIN); }

SLP_INLINE slp_val slp_add  (slp_t p, slp_val a, slp_val b) { SLP_OP2(SLP_OP_ADD,   p->vals[a].type); }
SLP_INLINE slp_val slp_sub  (slp_t p, slp_val a, slp_val b) { SLP_OP2(SLP_OP_SUB,   p->vals[a].type); }
SLP_INLINE slp_val slp_mul  (slp_t p, slp_val a, slp_val b) { SLP_OP2(SLP_OP_MUL,   p->vals[a].type); }
SLP_INLINE slp_val slp_mullo(slp_t p, slp_val a, slp_val b) { SLP_OP2(SLP_OP_MULLO, p->vals[a].type); }
SLP_INLINE slp_val slp_mulhi(slp_t p, slp_val a, slp_val b) { SLP_OP2(SLP_OP_MULHI, p->vals[a].type); }
SLP_INLINE slp_val slp_and  (slp_t p, slp_val a, slp_val b) { SLP_OP2(SLP_OP_AND,   p->vals[a].type); }
SLP_INLINE slp_val slp_or   (slp_t p, slp_val a, slp_val b) { SLP_OP2(SLP_OP_OR,    p->vals[a].type); }
SLP_INLINE slp_val slp_xor  (slp_t p, slp_val a, slp_val b) { SLP_OP2(SLP_OP_XOR,   p->vals[a].type); }
SLP_INLINE slp_val slp_min  (slp_t p, slp_val a, slp_val b) { SLP_OP2(SLP_OP_MIN,   p->vals[a].type); }
SLP_INLINE slp_val slp_max  (slp_t p, slp_val a, slp_val b) { SLP_OP2(SLP_OP_MAX,   p->vals[a].type); }
SLP_INLINE slp_val slp_eq   (slp_t p, slp_val a, slp_val b) { SLP_OP2(SLP_OP_EQ,    SLP_CARRY);       }
SLP_INLINE slp_val slp_ne   (slp_t p, slp_val a, slp_val b) { SLP_OP2(SLP_OP_NE,    SLP_CARRY);       }
SLP_INLINE slp_val slp_lt   (slp_t p, slp_val a, slp_val b) { SLP_OP2(SLP_OP_LT,    SLP_CARRY);       }
SLP_INLINE slp_val slp_le   (slp_t p, slp_val a, slp_val b) { SLP_OP2(SLP_OP_LE,    SLP_CARRY);       }
SLP_INLINE slp_val slp_gt   (slp_t p, slp_val a, slp_val b) { return slp_lt(p, b, a);                 }
SLP_INLINE slp_val slp_ge   (slp_t p, slp_val a, slp_val b) { return slp_le(p, b, a);                 }
SLP_INLINE slp_val slp_div  (slp_t p, slp_val a, slp_val b) { SLP_OP2(SLP_OP_DIV,   p->vals[a].type); }
SLP_INLINE slp_val slp_rem  (slp_t p, slp_val a, slp_val b) { SLP_OP2(SLP_OP_REM,   p->vals[a].type); }

SLP_INLINE slp_val slp_mul_2exp(slp_t p, slp_val a, slp_val b) { SLP_OP2(SLP_OP_MUL_2EXP, p->vals[a].type); }
SLP_INLINE slp_val slp_rotl(slp_t p, slp_val a, slp_val b) { SLP_OP2(SLP_OP_ROTL, p->vals[a].type); }
SLP_INLINE slp_val slp_rotr(slp_t p, slp_val a, slp_val b) { SLP_OP2(SLP_OP_ROTR, p->vals[a].type); }
SLP_INLINE slp_val slp_div_2exp(slp_t p, slp_val a, slp_val b) { SLP_OP2(SLP_OP_DIV_2EXP, p->vals[a].type); }

SLP_INLINE slp_val slp_sel(slp_t p, slp_val a, slp_val b, slp_val c) { SLP_OP3(SLP_OP_SEL, p->vals[b].type); }
SLP_INLINE slp_val slp_fma(slp_t p, slp_val a, slp_val b, slp_val c) { SLP_OP3(SLP_OP_FMA, p->vals[a].type); }

SLP_INLINE void slp_mulfull(slp_t p, slp_val * r0, slp_val * r1, slp_val a, slp_val b) { SLP_OP2_2(SLP_OP_MULFULL, p->vals[a].type, p->vals[a].type); }
SLP_INLINE void slp_divrem (slp_t p, slp_val * r0, slp_val * r1, slp_val a, slp_val b) { SLP_OP2_2(SLP_OP_DIVREM,  p->vals[a].type, p->vals[a].type); }

SLP_INLINE void slp_adc          (slp_t p, slp_val * r0, slp_val * r1, slp_val a, slp_val b, slp_val c) { SLP_OP3_2(SLP_OP_ADC,           p->vals[a].type, SLP_CARRY);       }
SLP_INLINE void slp_sbb          (slp_t p, slp_val * r0, slp_val * r1, slp_val a, slp_val b, slp_val c) { SLP_OP3_2(SLP_OP_SBB,           p->vals[a].type, SLP_CARRY);       }
SLP_INLINE void slp_divrem_preinv(slp_t p, slp_val * r0, slp_val * r1, slp_val a, slp_val b, slp_val c) { SLP_OP3_2(SLP_OP_DIVREM_PREINV, p->vals[a].type, p->vals[a].type); }

SLP_INLINE void
slp_udivrem_2by1(slp_t p, slp_val * r0, slp_val * r1, slp_val hi, slp_val lo, slp_val d, slp_val dinv)
{
    slp_ins_ptr ins = p->ins + p->nr_ins;
    slp_val r = p->nr_vals;
    slong k;

    ins->op = SLP_OP_UDIVREM_2BY1;
    ins->flags = p->ins_flags;
    ins->nr_in = 4;
    ins->nr_out = 2;
    ins->out0 = r;
    ins->in[0] = hi;
    ins->in[1] = lo;
    ins->in[2] = d;
    ins->in[3] = dinv;

    for (k = 0; k < 2; k++)
    {
        p->vals[r + k].type = p->vals[hi].type;
        p->vals[r + k].kind = SLP_VAL_INS;
        p->vals[r + k].lanes = p->vals[hi].lanes;
        p->vals[r + k].aux = p->nr_ins;
    }

    p->nr_ins++;
    p->nr_vals += 2;

    if (r0 != NULL) *r0 = r;
    if (r1 != NULL) *r1 = r + 1;
}

#undef SLP_OP1
#undef SLP_OP2
#undef SLP_OP3
#undef SLP_OP2_2
#undef SLP_OP3_2

/* a in every one of lanes >= 2 lanes, for a scalar a. */
SLP_INLINE slp_val slp_broadcast(slp_t p, slp_val a, int lanes)
{
    slp_ins_ptr ins = p->ins + p->nr_ins;
    slp_val r = p->nr_vals;

    ins->op = SLP_OP_BROADCAST;
    ins->flags = 0;
    ins->nr_in = 1;
    ins->nr_out = 1;
    ins->out0 = r;
    ins->in[0] = a;

    p->vals[r].type = p->vals[a].type;
    p->vals[r].kind = SLP_VAL_INS;
    p->vals[r].lanes = lanes;
    p->vals[r].aux = p->nr_ins;

    p->nr_ins++;
    p->nr_vals++;
    return r;
}

/* v with the scalar a in the given lane. */
SLP_INLINE slp_val slp_insert(slp_t p, slp_val v, int lane, slp_val a)
{
    slp_ins_ptr ins = p->ins + p->nr_ins;
    slp_val r = p->nr_vals;

    ins->op = SLP_OP_INSERT;
    ins->flags = 0;
    ins->nr_in = 2;
    ins->nr_out = 1;
    ins->out0 = r;
    ins->in[0] = v;
    ins->in[1] = a;
    ins->in[2] = lane;

    p->vals[r].type = p->vals[v].type;
    p->vals[r].kind = SLP_VAL_INS;
    p->vals[r].lanes = p->vals[v].lanes;
    p->vals[r].aux = p->nr_ins;

    p->nr_ins++;
    p->nr_vals++;
    return r;
}

/* The given lane of v, as a scalar. */
SLP_INLINE slp_val slp_extract(slp_t p, slp_val v, int lane)
{
    slp_ins_ptr ins = p->ins + p->nr_ins;
    slp_val r = p->nr_vals;

    ins->op = SLP_OP_EXTRACT;
    ins->flags = 0;
    ins->nr_in = 1;
    ins->nr_out = 1;
    ins->out0 = r;
    ins->in[0] = v;
    ins->in[1] = lane;

    p->vals[r].type = p->vals[v].type;
    p->vals[r].kind = SLP_VAL_INS;
    p->vals[r].lanes = 1;
    p->vals[r].aux = p->nr_ins;

    p->nr_ins++;
    p->nr_vals++;
    return r;
}

/* A value of 2 <= lanes <= 64 lanes, of which lane l is lane ix[l] of a.  (Makes
 * room for ix, but not for the instruction.) */
slp_val slp_perm(slp_t p, slp_val a, const uint8_t * ix, int lanes);

/* Whether any lane of the CARRY v is 1, as a scalar. */
SLP_INLINE slp_val slp_any(slp_t p, slp_val v)
{
    slp_ins_ptr ins = p->ins + p->nr_ins;
    slp_val r = p->nr_vals;

    ins->op = SLP_OP_ANY;
    ins->flags = 0;
    ins->nr_in = 1;
    ins->nr_out = 1;
    ins->out0 = r;
    ins->in[0] = v;

    p->vals[r].type = SLP_CARRY;
    p->vals[r].kind = SLP_VAL_INS;
    p->vals[r].lanes = 1;
    p->vals[r].aux = p->nr_ins;

    p->nr_ins++;
    p->nr_vals++;
    return r;
}

/* The CARRYs of 1 <= lanes <= 64 lanes that are the lowest bits of the Z64 n. */
SLP_INLINE slp_val slp_bits(slp_t p, slp_val n, int lanes)
{
    slp_ins_ptr ins = p->ins + p->nr_ins;
    slp_val r = p->nr_vals;

    ins->op = SLP_OP_BITS;
    ins->flags = 0;
    ins->nr_in = 1;
    ins->nr_out = 1;
    ins->out0 = r;
    ins->in[0] = n;

    p->vals[r].type = SLP_CARRY;
    p->vals[r].kind = SLP_VAL_INS;
    p->vals[r].lanes = lanes;
    p->vals[r].aux = p->nr_ins;

    p->nr_ins++;
    p->nr_vals++;
    return r;
}

/* The elements i + off, ..., i + off + lanes - 1 of arr, one in each
 * lane. */
SLP_INLINE slp_val slp_load_lanes(slp_t p, slp_arr arr, slp_val i, int32_t off, int lanes)
{
    slp_ins_ptr ins = p->ins + p->nr_ins;
    slp_val r = p->nr_vals;

    ins->op = SLP_OP_LOAD;
    ins->flags = 0;
    ins->nr_in = 1;
    ins->nr_out = 1;
    ins->out0 = r;
    ins->in[0] = i;
    ins->in[1] = arr;
    ins->in[2] = off;

    p->vals[r].type = p->arrs[arr].type;
    p->vals[r].kind = SLP_VAL_INS;
    p->vals[r].lanes = lanes;
    p->vals[r].aux = p->nr_ins;

    p->nr_ins++;
    p->nr_vals++;
    return r;
}

SLP_INLINE slp_val slp_load(slp_t p, slp_arr arr, slp_val i, int32_t off)
{
    return slp_load_lanes(p, arr, i, off, 1);
}

/* Stores v, of W lanes, to the elements i + off, ..., i + off + W - 1. */
SLP_INLINE void slp_store(slp_t p, slp_arr arr, slp_val i, int32_t off, slp_val v)
{
    slp_ins_ptr ins = p->ins + p->nr_ins;

    ins->op = SLP_OP_STORE;
    ins->flags = 0;
    ins->nr_in = 2;
    ins->nr_out = 0;
    ins->out0 = SLP_NONE;
    ins->in[0] = v;
    ins->in[1] = i;
    ins->in[2] = arr;
    ins->in[3] = off;

    p->nr_ins++;
}

/* As slp_load_lanes where c, of so many lanes or one, is 1, and 0 elsewhere. */
SLP_INLINE slp_val slp_load_if(slp_t p, slp_arr arr, slp_val i, int32_t off, slp_val c, int lanes)
{
    slp_ins_ptr ins = p->ins + p->nr_ins;
    slp_val r = p->nr_vals;

    ins->op = SLP_OP_LOAD_IF;
    ins->flags = 0;
    ins->nr_in = 2;
    ins->nr_out = 1;
    ins->out0 = r;
    ins->in[0] = i;
    ins->in[1] = c;
    ins->in[2] = arr;
    ins->in[3] = off;

    p->vals[r].type = p->arrs[arr].type;
    p->vals[r].kind = SLP_VAL_INS;
    p->vals[r].lanes = lanes;
    p->vals[r].aux = p->nr_ins;

    p->nr_ins++;
    p->nr_vals++;
    return r;
}

/* As slp_store where c, of as many lanes as v or one, is 1.  (Takes 5 words of
 * ext, for which there must be room.) */
SLP_INLINE void slp_store_if(slp_t p, slp_arr arr, slp_val i, int32_t off, slp_val c, slp_val v)
{
    slp_ins_ptr ins = p->ins + p->nr_ins;
    uint32_t * s;

    ins->op = SLP_OP_STORE_IF;
    ins->flags = 0;
    ins->nr_in = 3;
    ins->nr_out = 0;
    ins->out0 = SLP_NONE;
    s = _slp_ins_alloc_slots(p, ins, 5);
    s[0] = v;
    s[1] = i;
    s[2] = c;
    s[3] = arr;
    s[4] = off;

    p->nr_ins++;
}

/* Assumes that the CARRY value c is 1 from here on (see ASSUME). */
SLP_INLINE void slp_assume(slp_t p, slp_val c)
{
    slp_ins_ptr ins = p->ins + p->nr_ins;

    ins->op = SLP_OP_ASSUME;
    ins->flags = 0;
    ins->nr_in = 1;
    ins->nr_out = 0;
    ins->out0 = SLP_NONE;
    ins->in[0] = c;

    p->nr_ins++;
}

/* The ops MOVE to SET_BITS appended after slp_exact_begin(p) and before
 * slp_exact_end(p) get SLP_INS_EXACT. */
SLP_INLINE void slp_exact_begin(slp_t p) { p->ins_flags |= SLP_INS_EXACT; }
SLP_INLINE void slp_exact_end(slp_t p) { p->ins_flags &= ~SLP_INS_EXACT; }

SLP_INLINE void slp_return(slp_t p, slp_val a)
{
    slp_ins_ptr ins = p->ins + p->nr_ins;

    ins->op = SLP_OP_RETURN;
    ins->flags = 0;
    ins->nr_in = 2;
    ins->nr_out = 0;
    ins->out0 = SLP_NONE;
    ins->in[0] = a;
    ins->in[1] = SLP_NONE;

    p->nr_ins++;
}

SLP_INLINE void slp_return2(slp_t p, slp_val a, slp_val b)
{
    slp_ins_ptr ins = p->ins + p->nr_ins;

    ins->op = SLP_OP_RETURN;
    ins->flags = 0;
    ins->nr_in = 2;
    ins->nr_out = 0;
    ins->out0 = SLP_NONE;
    ins->in[0] = a;
    ins->in[1] = b;

    p->nr_ins++;
}

/* Returns the nr values v, at most 255.  More than 2 only in the body of a
 * function.  Uses nr operand slots. */
SLP_INLINE void slp_return_n(slp_t p, const slp_val * v, slong nr)
{
    slp_ins_ptr ins = p->ins + p->nr_ins;
    uint32_t * s;
    slong k;

    ins->op = SLP_OP_RETURN;
    ins->flags = 0;
    ins->nr_in = FLINT_MAX(nr, 2);
    ins->nr_out = 0;
    ins->out0 = SLP_NONE;

    s = _slp_ins_alloc_slots(p, ins, FLINT_MAX(nr, 2));
    for (k = 0; k < nr; k++)
        s[k] = v[k];
    for (; k < 2; k++)
        s[k] = SLP_NONE;

    p->nr_ins++;
}

/* The index runs over 0, 1, ..., n - 1, where n >= min >= 0 and mult >= 1
 * divides n (with min = 0, the loop may run no times: its results are
 * then the initial values).
 *
 * Where n is known to be at most a constant c, saying so before the loop,
 *
 *     slp_assume(p, slp_le(p, n, slp_const_z64(p, c)));
 *
 * may make it faster: over Z/nZ, sums of so many products may fit in fewer
 * limbs before they are reduced.  It must then hold: with more iterations,
 * the sums may be wrong.
 *
 * Uses 3 + nr_carried operand slots. */
SLP_INLINE slp_loop
slp_loop_begin(slp_t p, slp_val n, int32_t min, int32_t mult,
        slong nr_carried, const slp_val * init)
{
    slp_ins_ptr ins = p->ins + p->nr_ins;
    slp_val r = p->nr_vals;
    uint32_t * s;
    slp_loop l;
    slong k;

    ins->op = SLP_OP_LOOP_BEGIN;
    ins->flags = 0;
    ins->nr_in = 1 + nr_carried;
    ins->nr_out = 1 + nr_carried;
    ins->out0 = r;

    s = _slp_ins_alloc_slots(p, ins, 3 + nr_carried);
    s[0] = n;
    for (k = 0; k < nr_carried; k++)
        s[1 + k] = init[k];
    s[1 + nr_carried] = min;
    s[2 + nr_carried] = mult;

    p->vals[r].type = SLP_Z64;
    p->vals[r].kind = SLP_VAL_INS;
    p->vals[r].lanes = 1;
    p->vals[r].aux = p->nr_ins;

    for (k = 0; k < nr_carried; k++)
    {
        p->vals[r + 1 + k].type = p->vals[init[k]].type;
        p->vals[r + 1 + k].kind = SLP_VAL_INS;
        p->vals[r + 1 + k].lanes = p->vals[init[k]].lanes;
        p->vals[r + 1 + k].aux = p->nr_ins;
    }

    p->nr_ins++;
    p->nr_vals += 1 + nr_carried;

    l.index = r;
    l.nr_carried = nr_carried;
    return l;
}

SLP_INLINE slp_val slp_loop_index(slp_loop l) { return l.index; }

/* Says that the iterations of l are independent (see SLP_INS_INDEPENDENT),
 * after slp_loop_begin.  slp_compile may then compute several at once in vectors,
 * if l carries nothing but sums, products and the like (see sums.c), where it
 * takes that to be faster: for a count that is not
 * a constant, for the one that slp_loop_expect says, as a loop that runs less
 * often than a vector has lanes is slower so. */
SLP_INLINE void slp_loop_independent(slp_t p, slp_loop l)
{
    p->ins[p->vals[l.index].aux].flags |= SLP_INS_INDEPENDENT;
}

/* Says that l runs about n times (on average, if it is come to more than
 * once), after slp_loop_begin.  It is only used to choose between ways of doing
 * the same, such as how many iterations to compute at once in vectors, so that
 * code is no less right if it is wrong.  If nothing is said, and the count is
 * no constant, vectors are used from as many iterations on as they are estimated to
 * be worth it for, and more of them at once if there are many; else 64 is assumed.
 *
 * It is kept as a number k in the lower bits of the flags of the LOOP_BEGIN, 0
 * if nothing is known, that stands for _slp_expect_value(k): up to 64 with 8 steps
 * an octave, so that integers up to 16 are exact, and others to 1/16 at worst;
 * then with 4 up to 1024, and 2 up to 3 * 2^32, as which all above are kept. */
SLP_INLINE double
_slp_expect_value(int k)
{
    if (k == 0)
        return 0;
    if (k <= 64)
        return (8 + k % 8) * (double) (1 << (k / 8)) / 32;
    if (k <= 80)
        return (4 + k % 4) * (double) (1 << ((k - 64) / 4)) * 16;
    return (2 + k % 2) * (double) (1 << ((k - 80) / 2)) * 512;
}

SLP_INLINE void
slp_loop_expect(slp_t p, slp_loop l, double n)
{
    slp_ins_ptr ins = p->ins + p->vals[l.index].aux;
    int k = 1;

    /* (the nearest, by ratio) */
    while (n > 0 && k < SLP_INS_INDEPENDENT - 1
            && n * n >= _slp_expect_value(k) * _slp_expect_value(k + 1))
        k++;
    ins->flags = (uint8_t) ((ins->flags & SLP_INS_INDEPENDENT) | k);
}

/* What slp_loop_expect said of the LOOP_BEGIN ins, as kept, or 0. */
SLP_INLINE double
_slp_loop_expected(slp_ins_srcptr ins)
{
    return _slp_expect_value(ins->flags & (SLP_INS_INDEPENDENT - 1));
}

SLP_INLINE slp_val slp_loop_carried(slp_loop l, slong k) { return l.index + 1 + k; }

/* next[k] is the value of carried value k for the next iteration; res[k]
 * (if res is not NULL) is set to its value after the last iteration.  Uses
 * 1 + nr_carried operand slots. */
SLP_INLINE void
slp_loop_end(slp_t p, slp_loop l, const slp_val * next, slp_val * res)
{
    slp_ins_ptr ins = p->ins + p->nr_ins;
    slong nr_carried = l.nr_carried;
    slp_val r = (nr_carried != 0) ? p->nr_vals : SLP_NONE;
    uint32_t * s;
    slong k;

    ins->op = SLP_OP_LOOP_END;
    ins->flags = 0;
    ins->nr_in = nr_carried;
    ins->nr_out = nr_carried;
    ins->out0 = r;

    s = _slp_ins_alloc_slots(p, ins, 1 + nr_carried);
    for (k = 0; k < nr_carried; k++)
        s[k] = next[k];
    s[nr_carried] = l.index;

    for (k = 0; k < nr_carried; k++)
    {
        p->vals[r + k].type = p->vals[l.index + 1 + k].type;
        p->vals[r + k].kind = SLP_VAL_INS;
        p->vals[r + k].lanes = p->vals[l.index + 1 + k].lanes;
        p->vals[r + k].aux = p->nr_ins;

        if (res != NULL) res[k] = r + k;
    }

    p->nr_ins++;
    p->nr_vals += nr_carried;
}

/* A SEAM of l (see SLP_OP_SEAM) between the copies of its body, of the
 * state of the copy before (as many values as l carries); res[k] (if res
 * is not NULL) is set to value k of the state of the copies after.  Uses
 * 1 + nr_carried operand slots. */
SLP_INLINE void
slp_seam(slp_t p, slp_loop l, const slp_val * state, slp_val * res)
{
    slp_ins_ptr ins = p->ins + p->nr_ins;
    slong nr_carried = l.nr_carried;
    slp_val r = (nr_carried != 0) ? p->nr_vals : SLP_NONE;
    uint32_t * s;
    slong k;

    ins->op = SLP_OP_SEAM;
    ins->flags = 0;
    ins->nr_in = nr_carried;
    ins->nr_out = nr_carried;
    ins->out0 = r;

    s = _slp_ins_alloc_slots(p, ins, 1 + nr_carried);
    for (k = 0; k < nr_carried; k++)
        s[k] = state[k];
    s[nr_carried] = l.index;

    for (k = 0; k < nr_carried; k++)
    {
        p->vals[r + k].type = p->vals[l.index + 1 + k].type;
        p->vals[r + k].kind = SLP_VAL_INS;
        p->vals[r + k].lanes = p->vals[l.index + 1 + k].lanes;
        p->vals[r + k].aux = p->nr_ins;

        if (res != NULL) res[k] = r + k;
    }

    p->nr_ins++;
    p->nr_vals += nr_carried;
}

/* A loop testing its condition at the end, as do { ... } while (c) in C:
 *
 *     h = slp_do_begin(p, nr_carried, init);
 *     ... body, computing c and next ...
 *     slp_do_end(p, h, c, next, res);
 *
 * The body runs at least once.  At its end, the carried values are set to
 * next, and the body runs again if c is true; otherwise res[k] (if res is
 * not NULL) is set to the last value of carried value k.  The loop need
 * not terminate.  Uses nr_carried operand slots. */
SLP_INLINE slp_do
slp_do_begin(slp_t p, slong nr_carried, const slp_val * init)
{
    slp_ins_ptr ins = p->ins + p->nr_ins;
    slp_val r = (nr_carried != 0) ? p->nr_vals : SLP_NONE;
    uint32_t * s;
    slp_do h;
    slong k;

    ins->op = SLP_OP_DO_BEGIN;
    ins->flags = 0;
    ins->nr_in = nr_carried;
    ins->nr_out = nr_carried;
    ins->out0 = r;

    s = _slp_ins_alloc_slots(p, ins, nr_carried);
    for (k = 0; k < nr_carried; k++)
        s[k] = init[k];

    for (k = 0; k < nr_carried; k++)
    {
        p->vals[r + k].type = p->vals[init[k]].type;
        p->vals[r + k].kind = SLP_VAL_INS;
        p->vals[r + k].lanes = p->vals[init[k]].lanes;
        p->vals[r + k].aux = p->nr_ins;
    }

    h.begin = p->nr_ins;
    h.nr_carried = nr_carried;
    h.first = r;

    p->nr_ins++;
    p->nr_vals += nr_carried;
    return h;
}

SLP_INLINE slp_val slp_do_carried(slp_do h, slong k) { return h.first + k; }

/* Uses 2 + nr_carried operand slots. */
SLP_INLINE void
slp_do_end(slp_t p, slp_do h, slp_val c, const slp_val * next, slp_val * res)
{
    slp_ins_ptr ins = p->ins + p->nr_ins;
    slong nr_carried = h.nr_carried;
    slp_val r = (nr_carried != 0) ? p->nr_vals : SLP_NONE;
    uint32_t * s;
    slong k;

    ins->op = SLP_OP_DO_END;
    ins->flags = 0;
    ins->nr_in = 1 + nr_carried;
    ins->nr_out = nr_carried;
    ins->out0 = r;

    s = _slp_ins_alloc_slots(p, ins, 2 + nr_carried);
    s[0] = c;
    for (k = 0; k < nr_carried; k++)
        s[1 + k] = next[k];
    s[1 + nr_carried] = h.begin;

    for (k = 0; k < nr_carried; k++)
    {
        p->vals[r + k].type = p->vals[h.first + k].type;
        p->vals[r + k].kind = SLP_VAL_INS;
        p->vals[r + k].lanes = p->vals[h.first + k].lanes;
        p->vals[r + k].aux = p->nr_ins;

        if (res != NULL) res[k] = r + k;
    }

    p->nr_ins++;
    p->nr_vals += nr_carried;
}

/* An if with nr_res results:
 *
 *     h = slp_if(p, c, nr_res);
 *     ... then arm ...
 *     slp_else(p, h, yield_then);
 *     ... else arm ...
 *     slp_fi(p, h, yield_else, res);
 *
 * res[k] is yield_then[k] if c is true and yield_else[k] otherwise.  The
 * else arm may be left out (no call to slp_else) only if nr_res is 0. */
SLP_INLINE slp_cond
slp_if(slp_t p, slp_val c, slong nr_res)
{
    slp_ins_ptr ins = p->ins + p->nr_ins;
    slp_cond h;

    ins->op = SLP_OP_IF;
    ins->flags = 0;
    ins->nr_in = 1;
    ins->nr_out = 0;
    ins->out0 = SLP_NONE;
    ins->in[0] = c;

    h.begin = p->nr_ins;
    h.nr_res = nr_res;

    p->nr_ins++;
    return h;
}

/* Says that c is true in about the share x, from 0 to 1, of the times that
 * the if is come to, after slp_if.  In a batch, this is of each instance by
 * itself.  It is only used to choose between ways of doing the same, so that
 * code is no less right if it is wrong.  It is kept in 1/256, from 1 to 255,
 * as the flags of the IF, which are 0 if nothing is known. */
SLP_INLINE void
slp_if_prob(slp_t p, slp_cond h, double x)
{
    int k = (int) (256 * x + 0.5);

    p->ins[h.begin].flags = (uint8_t) FLINT_MAX(1, FLINT_MIN(k, 255));
}

/* Uses 1 + nr_res operand slots. */
SLP_INLINE void
slp_else(slp_t p, slp_cond h, const slp_val * yield)
{
    slp_ins_ptr ins = p->ins + p->nr_ins;
    slong nr_res = h.nr_res;
    uint32_t * s;
    slong k;

    ins->op = SLP_OP_ELSE;
    ins->flags = 0;
    ins->nr_in = nr_res;
    ins->nr_out = 0;
    ins->out0 = SLP_NONE;

    s = _slp_ins_alloc_slots(p, ins, 1 + nr_res);
    for (k = 0; k < nr_res; k++)
        s[k] = yield[k];
    s[nr_res] = h.begin;

    p->nr_ins++;
}

/* Uses 1 + nr_res operand slots. */
SLP_INLINE void
slp_fi(slp_t p, slp_cond h, const slp_val * yield, slp_val * res)
{
    slp_ins_ptr ins = p->ins + p->nr_ins;
    slong nr_res = h.nr_res;
    slp_val r = (nr_res != 0) ? p->nr_vals : SLP_NONE;
    uint32_t * s;
    slong k;

    ins->op = SLP_OP_FI;
    ins->flags = 0;
    ins->nr_in = nr_res;
    ins->nr_out = nr_res;
    ins->out0 = r;

    s = _slp_ins_alloc_slots(p, ins, 1 + nr_res);
    for (k = 0; k < nr_res; k++)
        s[k] = yield[k];
    s[nr_res] = h.begin;

    for (k = 0; k < nr_res; k++)
    {
        p->vals[r + k].type = p->vals[yield[k]].type;
        p->vals[r + k].kind = SLP_VAL_INS;
        p->vals[r + k].lanes = p->vals[yield[k]].lanes;
        p->vals[r + k].aux = p->nr_ins;

        if (res != NULL) res[k] = r + k;
    }

    p->nr_ins++;
    p->nr_vals += nr_res;
}

#ifdef __cplusplus
}
#endif

#endif

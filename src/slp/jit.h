/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#ifndef SLP_JIT_H
#define SLP_JIT_H

/* The parts of the JIT shared by its passes and targets.  Nothing here
 * depends on the host: code for any target can be made on any host. */

#include <string.h>
#include "slp.h"
#include "arm64.h"

/* Code buffer ***************************************************************/

/* Ensures room for n more bytes. */
void _slp_buf_grow(slp_buf_ptr b, size_t n);

static inline void
_slp_buf_fit(slp_buf_ptr b, size_t n)
{
    if (b->alloc - b->len < n)
        _slp_buf_grow(b, n);
}

/* Machine code is little-endian.  Fields are written with memcpy, which is
 * a single store on hosts that allow unaligned ones (x86 and arm64 do), and
 * byte-swapped only on big-endian hosts. */
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
# define SLP_LE32(x) __builtin_bswap32(x)
# define SLP_LE64(x) __builtin_bswap64(x)
#else
# define SLP_LE32(x) (x)
# define SLP_LE64(x) (x)
#endif

/* These need room, from _slp_buf_fit. */
static inline void
_slp_put8(slp_buf_ptr b, uint8_t x)
{
    b->data[b->len++] = x;
}

static inline void
_slp_put32(slp_buf_ptr b, uint32_t x)
{
    x = SLP_LE32(x);
    memcpy(b->data + b->len, &x, 4);
    b->len += 4;
}

static inline void
_slp_put64(slp_buf_ptr b, uint64_t x)
{
    x = SLP_LE64(x);
    memcpy(b->data + b->len, &x, 8);
    b->len += 8;
}

static inline uint32_t
_slp_get32(const slp_buf_struct * b, size_t off)
{
    uint32_t x;

    memcpy(&x, b->data + off, 4);
    return SLP_LE32(x);
}

static inline void
_slp_set32(slp_buf_ptr b, size_t off, uint32_t x)
{
    x = SLP_LE32(x);
    memcpy(b->data + off, &x, 4);
}

/* Machine IR ****************************************************************/

/* Register classes.  The registers of SLP_RC_FPR (floating point) are
   numbered from SLP_FPR0, those of SLP_RC_GPR below 32. */
#define SLP_RC_GPR      0
#define SLP_RC_FLAGS    1
#define SLP_RC_FPR      2

#define SLP_FPR0        32

#define SLP_NOREG       UINT8_C(0xff)

/* Flags (a virtual register of class SLP_RC_FLAGS) that are a CARRY value
   have the condition, of the target, that is that value; others, read
   only by the instruction after their def (as a compare for a select),
   have none. */
#define SLP_NOCC        UINT8_C(0xff)

/* At most this many arguments are compiled for arm64: the boxed entry
   loads them from offsets below 32768, and passes those from 8 on in an
   area below 2^24 bytes. */
#define SLP_A64_MAX_ARGS 4000

/* Flags of a virtual register. */
#define SLP_VREG_TEMP   1       /* made by spilling, live around one instruction */
#define SLP_VREG_ZERO   2       /* the zero register of the target, read only:
                                   its reg is given by isel, and it has no
                                   live range */
#define SLP_VREG_EVICT  4       /* left without a register by _slp_assign, to
                                   be spilled */
#define SLP_VREG_REMAT  8       /* defined once, by a load (of one def and one
                                   use, its base, with no index) of a word
                                   of an input array, which nothing writes,
                                   so that _slp_spill may load it again
                                   where its base is */
#define SLP_VREG_WIDE   16      /* a vector, of 8 m->wide bytes: where it is
                                   copied, all of them are, and it is spilled
                                   to m->wide slots, the first a multiple of
                                   that */

/* Pseudo ops, for every target; the ops of a target follow. */
typedef enum
{
    SLP_MIR_ARG,                /* def: an argument, where imm says (as
                                   the target numbers them) */
    SLP_MIR_RET,                /* use: the returned words (0, 1 or 2); of a
                                   function, see "Calls" */
    SLP_MIR_LABEL,              /* label aux */
    SLP_MIR_COPY,               /* def k = use k, for all k at once; an
                                   operand may be in a stack slot */
    SLP_MIR_SPILL,              /* use: stored to slot imm (and the next) */
    SLP_MIR_RELOAD,             /* def: loaded from slot imm (and the next) */
    SLP_MIR_CALL,               /* function aux is called (see "Calls") */
    SLP_MIR_OUT_STORE,          /* use: stored to word imm for a function called */
    SLP_MIR_OUT_LOAD,           /* def: loaded from word imm, after the call */
    SLP_MIR_IN_LOAD,            /* def, which may be in a slot: argument imm of the
                                   function, loaded from its word (by
                                   _slp_iface_set: word imm) */
    SLP_MIR_IN_STORE,           /* use: a result stored to word imm */
    SLP_MIR_TARGET              /* the first op of a target */
}
slp_mir_pseudo_t;

/* What an op is, for the passes that do not know the target. */
#define SLP_MOP_LOAD        1
#define SLP_MOP_STORE       2
#define SLP_MOP_BRANCH      4   /* to label aux */
#define SLP_MOP_TIED        8   /* def 0 is in the register of use 0 */
#define SLP_MOP_VARIABLE    16  /* nr_use is given by the instruction */
#define SLP_MOP_JUMP        32  /* a branch always taken */
#define SLP_MOP_FLAGS       64  /* has a flags operand (a target op that
                                   writes the flags defines them, unless
                                   SLP_MOP_CLOBBER) */
#define SLP_MOP_CLOBBER     128 /* writes the flags, which it does not
                                   define (no value is left in them) */
#define SLP_MOP_CC          256 /* reads its flags as the condition cc of
                                   the instruction */
#define SLP_MOP_CARRY       512 /* reads its flags as a carry (into an add
                                   or subtract with carry) */
#define SLP_MOP_KEEPCARRY   1024    /* defines flags, but leaves the carry
                                   flag: flags live there whose condition
                                   is one of a carry stay live */
#define SLP_MOP_INDEXED     2048    /* a load or store at base + index */
#define SLP_MOP_PAIR        4096    /* a load or store of two words */
#define SLP_MOP_ONLYCARRY   8192    /* writes only the carry flag */
#define SLP_MOP_ONLYOVER    16384   /* writes only the overflow flag */
#define SLP_MOP_FOLDED      32768   /* a load of the word at [use 1 + imm],
                                   which is its base, into the op (as
                                   _slp_x86_fold makes them), instead of
                                   the register use 1 of the op it was */
#define SLP_MOP_COMMUTES    65536   /* does the same with uses 0 and 1 swapped */

/* The aux of a load or store (SLP_MOP_LOAD, SLP_MOP_STORE) is 1 + the array
 * of the program it accesses, or 0 if that is not known. */
static inline slong
_slp_mins_arr(const slp_mins_struct * x)
{
    return (slong) x->aux - 1;
}

/* The flags, as groups that ops write apart: the carry flag, the overflow
 * flag (on targets with ops writing only one of the two), and the rest. */
#define SLP_FLAGS_CARRY     1
#define SLP_FLAGS_OVER      2
#define SLP_FLAGS_REST      4
#define SLP_FLAGS_ALL       7

typedef struct
{
    const char * name;
    uint32_t base;              /* the word with all fields zero */
    uint8_t fmt;                /* how operands go in it, by target */
    uint8_t nr_def;
    uint8_t nr_use;
    uint32_t flags;             /* SLP_MOP_* */
}
slp_mop_info_struct;

/* What an instruction of the IR takes: nr machine instructions, for use
 * cycles in all of the execution units in the set units (a bit each), any of
 * which will do, their result being there after latency cycles; and besides,
 * more cycles in those of the set also, if that is not 0. */
typedef struct
{
    uint8_t nr;
    uint8_t use;
    uint8_t latency;
    uint32_t units;
    uint32_t also;
    uint8_t more;
}
slp_op_cost_struct;

/* The ops between vectors of limbs of 32 bits and narrower elements in memory:
 * 0 to 3, or -1 if op is no load or store. */
static inline int
_slp_narrow_op(slp_op_t op)
{
    return (op == SLP_OP_LOAD) ? 0 : (op == SLP_OP_STORE) ? 1
        : (op == SLP_OP_LOAD_IF) ? 2 : (op == SLP_OP_STORE_IF) ? 3 : -1;
}

/* A cache, or the memory: what arrays of more than size bytes in all are taken
 * from and put back to, by loops over all of them, and how many bytes a
 * cycle of arrays that are read, and of those that are written (whether read too
 * or not). */
typedef struct
{
    double size;
    double read;
    double write;
}
slp_memory_struct;

/* The levels that a machine has of these, at most. */
#define SLP_MEMORIES 2

/* A machine, as far as _slp_cost knows it. */
typedef struct
{
    uint8_t issue;                      /* instructions a cycle */
    uint8_t nr_fregs;                   /* registers for floats and vectors */
    uint8_t nr_regs;                    /* general registers, for words */
    uint8_t branch;                     /* cycles without issue for an if */
    uint8_t miss[2];                    /* cycles lost by a mispredicted if, until
                                           it is known too, on scalars and by
                                           an ANY */
    uint8_t call;                       /* cycles between two calls of a function
                                           that does nothing */
    uint16_t exits;                     /* the most iterations of a loop in a loop
                                           whose end is predicted */
    int window;                         /* instructions in flight, */
    int words;                          /* and of them, those on words but for
                                           loads and stores, or 0 if any number */
    int pointers;                       /* whether to count the adds by which a loop
                                           moves on the pointers to its arrays: not (0),
                                           as part of its loads and stores (1), one for
                                           each array, or as instructions (2), one for
                                           each index into each array */
    /* The cost of an op, not a control op, on Z64 (0), or on floats (1) or
       doubles (2): cost[op], or where its nr is 0 (not given), rest.  For a
       vector that a register holds, first vcost[op], unless vcost is NULL. */
    slp_op_cost_struct rest[3];
    const slp_op_cost_struct (* cost)[3];
    const slp_op_cost_struct (* vcost)[3];
    int pairs;                          /* whether products of vectors of limbs
                                           of 32 bits are kept as _slp_pairs has
                                           them */
    int masks;                          /* whether an op on vectors and a SEL by
                                           BITS of what it gives are one op */
    /* The cost of a MIN or MAX of floats that are no NaNs, and where the sign of 0
       does not matter, on scalars (0) and vectors (1), or nr = 0: as of others. */
    slp_op_cost_struct minmax[2];
    /* The cost of a load or store (see _slp_narrow_op) of a vector of limbs of 32
       bits whose elements in memory are of 16 bits (0) or 8 (1), or where nr is 0,
       or this is NULL: as of elements of 32. */
    const slp_op_cost_struct (* narrow)[2];
    int halves;                         /* whether products of two such vectors take
                                           elements of 16 bits as they are loaded */
    /* By size; the first are the caches that code is never slowed down by, which
       are left out.  (Not seen by _slp_cost, but by _slp_memory_cost.) */
    slp_memory_struct memory[SLP_MEMORIES];
    /* By op, for a vector of limbs of 64 bits: where its nr is 0, or if this is
       NULL, as of limbs of 32. */
    const slp_op_cost_struct * vcost64;
    int signs;                          /* whether a SEL of such vectors can go by their
                                           top bits (see _slp_top_tests), and MINs of
                                           them are dear */
    slp_op_cost_struct half;            /* of a product of two such vectors below 2^32
                                           (see _slp_half_products), if its nr is not 0 */
    double crowd;                       /* what a product of words takes more than a cycle
                                           of the units that it shares with other ops,
                                           where these are looked at together */
    int gather;                         /* whether vectors are put together from scalars
                                           at once (see _slp_gathers), by one op as a PERM
                                           less than they have lanes */
    int saved;                          /* the instructions by which a condition that a SEL
                                           of scalars reads is kept, if other flags are
                                           written before that */
    int body;                           /* the instructions, as _slp_cost counts them, of
                                           a loop that the instruction cache holds, or 0
                                           if not known, */
    double fetch;                       /* and the cycles that each takes at least in a
                                           loop of more */
    int copies;                         /* whether an op on words writes over an operand, which
                                           is copied before that if it is still needed */
    double enter;                       /* cycles lost by each run of a loop in a loop, and
                                           twice of one that is unrolled in a call: to set
                                           up its pointers, enter it, and leave it, in
                                           which units for words are busy */
    double queue;                       /* if not 0: a loop body takes (x^q + y^q)^(1/q) cycles,
                                           for this q, x for its units and y for its longest chain,
                                           and not the greater of them: where they are about
                                           the same, what is in the chain waits for units too */
}
slp_machine_struct;

/* Calls (call.c) ************************************************************/

/* The functions that a program calls are compiled before it, each after those it
 * calls, so that what each does with the registers is known where it is called.  The
 * code of a function has an interface of its own:
 *
 *   - An argument is in a register, that which _slp_assign gave it, or in a word of
 *     an area at the bottom of the caller's frame, just above that of the function,
 *     which loads it where it is used: an argument for which no register is left is
 *     never stored by the function (see SLP_MIR_IN_LOAD in spill.c).
 *   - A result is in the register that it was in at the end, if it is one of those
 *     that _slp_ifaces finds best to have there, or else in a word of the area.
 *     Words of results and of arguments are not shared, and the function only writes those
 *     of results, so that the caller may keep a value in that of an argument
 *     (see _slp_share_slots).
 *   - No register is saved.  Those the function writes, and the functions that it
 *     calls, are in clobber, and are defs of the CALL, so that values live across it
 *     are in others, or in slots.
 *
 * In the MIR of a function, argument k is the def of an ARG with imm = 64 + k, at the
 * top, and the last instruction is a RET, which uses first the return address, if
 * that is in a register on the target (then ARG with its number as imm defines it), and
 * then the results in registers.
 *
 * The caller stores the arguments in words (OUT_STORE), copies the others to registers given
 * before (pinned) by one parallel COPY, and after the CALL, which uses those and defines the
 * registers with results and all others written, copies the results from their registers
 * and loads the others (OUT_LOAD). */
typedef struct slp_iface_struct
{
    slong nr_in;
    slong nr_out;
    uint32_t * in;              /* of each argument: its register, 64 + its word, or
                                   SLP_NONE if it is not used */
    uint32_t * out;             /* of each result, likewise; while the function is
                                   compiled, a number below 64 is that of the use of RET */
    uint64_t clobber;           /* the registers written, a bit each */
    slong nr_word;              /* the words of the area */
    size_t at;                  /* where the code starts, among that of the functions */
    double calls;               /* how often it is called, estimated; 0 if never */
}
slp_iface_struct;

/* The code of functions starts at multiples of this (that of x86-64 has labels at
 * multiples of 64). */
#define SLP_FUNC_ALIGN(arch) ((arch) == SLP_ARCH_X86_64 ? 64 : 16)

/* At most this many slots and words for calls in the frame of a function. */
#define SLP_FUNC_SLOTS 3000

/* The interfaces of the functions of p, with all that is known before they are compiled:
 * where they return their results, at most nr_reg of them in registers.  These are the ones that
 * callers use the soonest after their calls (calls in loops counting for more), and of
 * those used as soon, the ones that the function makes last.  With memory from a. */
slp_iface_struct * _slp_ifaces(const slp_t p, slong nr_reg, slp_arena_ptr a);

/* Makes words for the functions called the slots of values that are passed in them, or returned, where
 * that saves moves (share.c): slot m->nr_slot + w is word w.  m has registers.  Returns the number of
 * instructions saved. */
slong _slp_share_slots(slp_mir_ptr m, slp_arena_ptr a);

/* What is executed of machine code (trace.c): its loops and calls, in order, where they are in
 * its bytes, and how many instructions it executes itself, loops as often as they run. */
typedef struct
{
    int kind;
    uint32_t f;                 /* the function called */
    slong at;
    double trips;               /* at the end of a loop: how often it runs */
}
slp_trace_event_struct;

typedef struct
{
    slp_trace_event_struct * ev;
    slong nr;
    double nr_ins;
    slong len;
}
slp_trace_struct;

/* Sets T to that of m, with registers, made of p, of len bytes, with memory from a.  Returns 0 if its
 * loops are not those of p. */
int _slp_trace(slp_trace_struct * T, const slp_mir_struct * m, const slp_t p, size_t len, slp_arena_ptr a);

/* An estimate of the time of a program T for t, in instructions, for comparing ways to compile one
 * program, with its functions func, of the interfaces I, in the code after it; or -1 if it is too long to
 * go through. */
double _slp_trace_time(const slp_trace_struct * T, const slp_trace_struct * func, const slp_iface_struct * I,
        const slp_target_struct * t, slp_arena_ptr a);

/* Sets size to the bytes of code that the caches nearest to the instruction units of t hold, the
 * smaller first, or 0 if there is none that is known to matter, and miss to what a byte of code takes that is not
 * there, in instructions. */
void _slp_code_caches(double size[2], double miss[2], const slp_target_struct * t);

/* Instruction selection of these.  _slp_isel_params, for the top of a function of n arguments,
 * sets v[k] to the register of argument k, and returns that of the return address, or
 * SLP_NONE.  _slp_isel_return ends it, with lr that, and v[k] the register of result k, which is not
 * read if m->self->out[k] is SLP_NONE, and s[k] the value that it is.  _slp_isel_call calls function f with the arguments in v (not
 * read if they are not used), and sets res[k] to the register of each result that has one;
 * res may be v. */
uint32_t _slp_isel_params(slp_mir_ptr m, uint32_t * v, slong n);
void _slp_isel_return(slp_mir_ptr m, uint32_t lr, const uint32_t * v, const uint32_t * s);
void _slp_isel_call(slp_mir_ptr m, uint32_t f, uint32_t * res, const uint32_t * v);

/* Whether the instruction x of m is the def of an argument of a function. */
static inline int
_slp_is_param(const slp_mir_struct * m, const slp_mins_struct * x)
{
    return x->op == SLP_MIR_ARG && m->self != NULL && x->imm >= 64;
}

/* Sets the rest of m->self but at, from the registers given to m, and the words of the arguments
 * loaded.  Returns SLP_SUCCESS, or SLP_ERR_UNSUPPORTED if the frame is too large. */
int _slp_iface_set(slp_mir_ptr m, slp_arena_ptr a);

/* What the passes that are not of a target need of it. */
typedef struct
{
    const slp_mop_info_struct * mop;    /* the ops, from SLP_MIR_TARGET */
    unsigned end;                       /* the op after the last */
    const uint8_t * regs;               /* the general registers that may be
                                           given, in the order they are tried */
    slong nr_regs;
    const uint8_t * fregs;              /* ... the floating-point ones (from
                                           SLP_FPR0), or NULL if none */
    slong nr_fregs;
    slong nr_fregs_base;                /* ... of which the first are given
                                           unless the features of m have */
    uint64_t wide_fregs;                /* ... all of these (0 for all) */
    const char * const * reg_name;      /* of the registers, general and
                                           floating-point */
    const char * const * cond_name;     /* of the conditions */
    unsigned home;                      /* the op rd; f, cc: rd = 1 if the
                                           condition cc of the flags f holds,
                                           else 0, writing no flags */
    int cc_ne;                          /* the condition that a register is
                                           not 0 after test (its negation is
                                           cc_ne ^ 1, as for every condition) */
    int cc_carry;                       /* the condition of a carry out of an
                                           add (or its negation) */
    int cc_over;                        /* the condition of an overflow (or its
                                           negation), if ops write the
                                           overflow flag alone; else -1 */
    /* If op defines the flags besides what else it does, the op doing the
       rest, which defines none (and takes the same operands but those);
       else 0. */
    unsigned (* no_flags)(unsigned op);
    /* If op, defining the flags, has a form that writes only those of them
       that it defines (as adcx for adc), with the same operands, which the
       features of m allow, that op; else 0. */
    unsigned (* narrow)(const slp_mir_struct * m, unsigned op);
    /* Appends to m an instruction making new flags whose condition cc is
       g, a register 0 or 1, and returns them; cc is one of the conditions
       of a carry, or cc_ne or its negation. */
    uint32_t (* test)(slp_mir_ptr m, uint32_t g, int cc);
    /* Appends to m instructions setting g = 1 - h, for h 0 or 1, which
       write no flags. */
    void (* negate)(slp_mir_ptr m, uint32_t g, uint32_t h);
    /* The most carries that code for t keeps in its flags around a loop
       (at least 1). */
    int (* carries)(const slp_target_struct * t);
    /* How many copies to make of a short loop body that keeps more than
       one carry in its flags (4 or 8), for code for t. */
    int (* wide)(const slp_target_struct * t);
    /* The registers a loop entered between its copies (made of SEAMs) may
       need at most, for code for t, or 0 if the target enters none. */
    int (* enters)(const slp_target_struct * t);
    /* The lanes that a register has of MAIN over a ring that is floats of
       fl bits, or limbs of limb bits (the other 0), for code for t, if it
       has vectors of them on which op is an instruction or a few (for
       BROADCAST: if it has them at all); else 1.  If it has SEL, it also has
       vectors of as many CARRYs, and on those what ops there are; what a
       compare is asked for is one of MAIN. */
    int (* lanes)(const slp_target_struct * t, int fl, int limb, slp_op_t op);
    /* The machine that code for t is tuned for (NULL if there is none, for
       a target without vectors). */
    const slp_machine_struct * (* machine)(const slp_target_struct * t);
    /* Whether t leaves it open if vectors are of 256 or 512 bits, has both,
       and its machine has the costs of each and is not always best with one,
       so that slp_plan should compare them (NULL if never). */
    int (* two_widths)(const slp_target_struct * t);
    /* Instruction selection (NULL if there is none yet), emission and the
       boxed entry, as _slp_arm64_isel, _slp_arm64_emit and
       _slp_arm64_boxed. */
    int (* isel)(slp_mir_ptr m, const slp_t p, const slp_target_struct * t, slp_arena_ptr a);
    /* Loads folded into the instructions that use them, after _slp_mir_dce
       and before _slp_flags (NULL if there is no such pass), as
       _slp_x86_fold. */
    void (* fold)(slp_mir_ptr m, slp_arena_ptr a);
    /* Peephole rewrites after _slp_flags, before register allocation
       (NULL if there are none), as _slp_x86_peep. */
    void (* peep)(slp_mir_ptr m, slp_arena_ptr a);
    /* If op has a form that reads its last register use (use 1) from
       memory instead, at [base + imm], with base in its place, that op;
       else 0 (NULL if there is none), as _slp_x86_folded. */
    unsigned (* folded)(unsigned op);
    /* Whether op, rd; imm, makes rd from its immediate alone and writes
       nothing else, so that _slp_spill may make it again where it is used
       rather than give it a slot (NULL if no op does). */
    int (* constant)(unsigned op);
    /* Whether op makes its one def from its register uses (and imm, aux)
       alone, in one ALU op, reading and writing nothing else (no flags, no
       memory, no def tied to a use), so that _slp_spill may make it again
       where it is used, while its uses are live, rather than give it a
       slot (NULL if no op does). */
    int (* remake)(unsigned op);
    void (* emit)(slp_buf_ptr b, const slp_mir_struct * m, slp_arena_ptr a);
    size_t (* boxed)(slp_buf_ptr b, const slp_t p, size_t entry);
}
slp_backend_struct;

/* The back end of the JIT for arch, or NULL if there is none. */
const slp_backend_struct * _slp_backend(slp_arch_t arch);

/* The groups of flags (SLP_FLAGS_*) whose value the flags f of m are: the
 * carry flag for a condition of a carry, the overflow flag for one of an
 * overflow, else all. */
unsigned _slp_flags_read(const slp_mir_struct * m, uint32_t f);

/* The groups of flags that the target op of m writes, if it writes any
 * (as it defines flags, or clobbers them). */
unsigned _slp_flags_written(const slp_mir_struct * m, unsigned op);

/* Shared instruction selection (isel.c) *************************************/

/* A pointer of a loop: to the elements of array arr at index addr (a
 * value of p), starting at element x (or 0 if SLP_NONE), stepped by step
 * bytes an iteration, in register reg (made by the target).  If dup is
 * not -1, the pointer dup before it is of the same array, start and step
 * (at another value of p for the same index, as each copy of a loop
 * entered between its copies makes its own), so that it may be the same
 * register. */
typedef struct
{
    slp_val addr;
    slp_val x;
    slong arr;
    uint32_t reg;
    int64_t step;
    slong dup;
}
slp_ptr_struct;

/* Scratch for finding the pointers of the loops of a program p, and
 * skip: for each instruction of p, whether the pointers make it. */
typedef struct
{
    uint8_t * role;             /* value of p -> its part in an address (0 if none) */
    slp_val * ax;               /* ... the value x added to it, or SLP_NONE */
    int64_t * astep;            /* ... its step in elements */
    char * skip;
}
slp_ptr_scan_struct;

/* The size in bytes of an element of array arr of p in memory: 4 for
 * floats, w / 8 for limbs of width w (or of the word of the argument) or
 * elements of Z/nZ of that width, else 8. */
static inline int
_slp_elem_size(const slp_t p, slong arr)
{
    return (p->arrs[arr].type != SLP_MAIN) ? 8 : (_slp_ctx_float(p->ctx) == 32) ? 4
         : (p->args[p->arrs[arr].arg].word != 0) ? p->args[p->arrs[arr].arg].word / 8
         : (_slp_ctx_limb(p->ctx) != 0) ? _slp_ctx_limb(p->ctx) / 8
         : (_slp_ctx_nmod(p->ctx) != 0) ? _slp_ctx_nmod(p->ctx) / 8 : 8;
}

/* The word of an argument (see slp_arg_struct) whose MAIN elements are laid out as l: 0 if they are as
 * the ring has them. */
static inline uint8_t
_slp_layout_word(slp_layout_srcptr l, const gr_ctx_struct * ctx)
{
    return (l->word < 8 * ctx->sizeof_elem / l->nr_words) ? l->word : 0;
}

/* Whether any array of p is in Montgomery's form. */
static inline int
_slp_has_form(const slp_struct * p)
{
    slong k;

    for (k = 0; k < p->nr_args; k++)
        if (p->args[k].form != SLP_FORM_PLAIN)
            return 1;
    return 0;
}

/* The bits that a scalar argument k of p is passed in, if it is a limb of less
 * than 64, whose upper bits the caller may leave as they are; else 0. */
static inline int
_slp_arg_narrow(const slp_t p, slong k)
{
    int w = _slp_ctx_limb(p->ctx);

    if (p->args[k].is_array || p->vals[p->args[k].idx].type != SLP_MAIN || w == 0)
        return 0;
    if (p->args[k].word != 0)
        return p->args[k].word;
    return (w < 64) ? w : 0;
}

/* The s with 2^s that size. */
static inline int
_slp_elem_shift(const slp_t p, slong arr)
{
    int sz = _slp_elem_size(p, arr);

    return (sz == 8) ? 3 : (sz == 4) ? 2 : sz - 1;
}

/* The size in bytes of what the load or store x moves (each, if a pair): of a
 * vector, with a width, that of as many elements of it as there are lanes of 32
 * bits. */
#define _SLP_MINS_SIZE(x) ((x)->vec ? ((x)->width ? (x)->vec / (32 / (x)->width) : (x)->vec) \
                           : (x)->width ? (x)->width / 8 : (x)->single ? 4 : 8)

void _slp_isel_scan_init(slp_ptr_scan_struct * S, const slp_t p, slp_arena_ptr a);

/* Whether the loop at LOOP_BEGIN ix of p reaches its arrays through
 * pointers.  It does if its body is straight (no loop or if, but maybe
 * SEAMs) and its index k is only used in addresses: as the index of a
 * load or store, or in k << s (0 <= s < 8) or k c (a constant c, 1 <= c <= 128),
 * which is c for 2^s below, or x + k or x + (k << s) with
 * x from before the loop, which are only used as such indices, at offsets
 * of lo to hi elements.  Then *pt is set to the *nr_pt pointers, one for
 * each array and address, starting at the element x of the array (or 0),
 * stepped by 2^s elements an iteration, without registers (in the order
 * of their first accesses, with dup set), and the instructions making the
 * addresses are marked in S->skip. */
int _slp_isel_pointers(slp_ptr_struct ** pt, slong * nr_pt, slp_ptr_scan_struct * S,
        const slp_t p, slong ix, int32_t lo, int32_t hi, slp_arena_ptr a);

/* The pointer of the nr_pt pt to the elements of arr at index addr, or
 * NULL. */
const slp_ptr_struct * _slp_isel_ptr_of(const slp_ptr_struct * pt, slong nr_pt,
        slong arr, slp_val addr);

/* Whether one of the n bytes from byte o1 on from base b1 (of array a1, or
 * -1 if not known) may be among those the memory access z of m, of array
 * a2, touches.  Distinct arrays do not overlap. */
int _slp_isel_may_alias(const slp_mir_struct * m, slong a1, uint32_t b1, int64_t o1, int n,
        const slp_mins_struct * z, slong a2);

/* Makes the next values of the nr carried registers c of a loop, whose
 * body starts at instruction top of m, in c where it can.  The next values
 * are in the registers v (SLP_NONE for a constant); v[k] is set to c[k]
 * for those made in c.  The body reads them from in, or c if in is NULL
 * (in a loop entered between its copies, a copy may read a value from
 * another register than the next copy). */
void _slp_isel_coalesce(slp_mir_ptr m, slong top, const uint32_t * in, const uint32_t * c,
        uint32_t * v, slong nr);

/* What an ADC or SBB ins of p on vectors of limbs of 32 bits takes: x + y or
 * x - y (x and y being its operands, in the order that is best) with no carry
 * in; with a carry in, for y = 0; for y less than 2^32 - 1, so that the carry can
 * be added to it; or for any y. */
enum { SLP_CARRY_NONE, SLP_CARRY_ZERO, SLP_CARRY_NEAR, SLP_CARRY_ANY };
int _slp_carry_kind(slp_val * x, slp_val * y, const slp_t p, slp_ins_srcptr ins);

/* Sets top[ix] for each LT of p that is x < 2^63 for vectors x of limbs of 64 bits and
 * that only SELs of such vectors use, so that where these go by the top bit of each
 * lane, as vblendvpd does, they can go by x itself.  Returns 0 if there are none. */
int _slp_top_tests(uint8_t * top, const slp_t p);

/* Sets half[ix] to 1 for each MUL ix of p of vectors of limbs of 64 bits whose operands
 * are seen to be below 2^32, so that it is one product of 32 bits by 32, and to 2 for
 * each AND with 2^32 - 1 that only these use: as they read no more than the low halves,
 * they can read what it is of (see _slp_half_of).  Returns 0 if there are none. */
int _slp_half_products(uint8_t * half, const slp_t p);

/* Finds the vectors of p put together from scalars: by a chain of INSERTs of MAIN values in
 * a straight run, each used by the next alone, that set every lane, or at least half
 * of them, in a BROADCAST.  Sets gather[ix] to SLP_GATHER_END for the last INSERT of each,
 * SLP_GATHER_PART for the others, and for a BROADCAST that only such chains use, else 0.
 * Returns 0 if there are none. */
enum { SLP_GATHER_NONE, SLP_GATHER_PART, SLP_GATHER_END };
int _slp_gathers(uint8_t * gather, const slp_t p, slp_arena_ptr a);

/* Sets x[l], for each lane l, to the scalar there of what INSERT ix, a
 * SLP_GATHER_END, makes. */
void _slp_gather_lanes(slp_val * x, const slp_t p, slong ix);

/* Sets lane[v] for each limb v of p that a LOAD makes, of an element as large as it is,
 * and that only goes into lanes, by INSERTs and BROADCASTs: so that it may be loaded
 * into a register for vectors.  Else sets it to 0. */
void _slp_lane_loads(uint8_t * lane, const slp_t p);
slp_val _slp_half_of(const slp_t p, slp_val v);

/* Append a FROM_WORD or TO_WORD to p, over doubles.  They are not for users either. */
FLINT_FORCE_INLINE slp_val
_slp_from_word(slp_t p, slp_val a)
{
    slp_val r = slp_round(p, a);

    p->ins[p->nr_ins - 1].op = SLP_OP_FROM_WORD;
    return r;
}

FLINT_FORCE_INLINE slp_val
_slp_to_word(slp_t p, slp_val a)
{
    slp_val r = slp_round(p, a);

    p->ins[p->nr_ins - 1].op = SLP_OP_TO_WORD;
    return r;
}

/* Append a MADD52LO or MADD52HI to p, over limbs of 64 bits, as slp_fma does an FMA:
 * c plus the low, or high, 52 bits of the product of a mod 2^52 and b mod 2^52.  They are
 * not for users: only with AVX-512 IFMA, and on vectors, are they one instruction (see
 * the lanes of the target), and else a product, shifts and a sum. */
FLINT_FORCE_INLINE slp_val
_slp_madd52lo(slp_t p, slp_val a, slp_val b, slp_val c)
{
    slp_val r = slp_fma(p, a, b, c);

    p->ins[p->nr_ins - 1].op = SLP_OP_MADD52LO;
    return r;
}

FLINT_FORCE_INLINE slp_val
_slp_madd52hi(slp_t p, slp_val a, slp_val b, slp_val c)
{
    slp_val r = slp_fma(p, a, b, c);

    p->ins[p->nr_ins - 1].op = SLP_OP_MADD52HI;
    return r;
}

/* A product of vectors of limbs of 32 bits is made on x86-64 as two vectors of
 * 64-bit products, and joining those into its high and low halves takes four
 * instructions.  These ops on a pair of halves can work on the numbers
 * instead, so that the halves may not be needed:
 *
 *   - SUM: a + b, by an ADC with no carry in (SKIP) and one of its carry whose
 *     own is not used, where one of the pairs is a product or made of one, and
 *     the other too, or a limb and 0, or carried by a loop;
 *   - MIN: min(hi, hi - c), of the high halves alone, for a constant c, as in the
 *     sums that _slp_lower_nmod keeps below n 2^32;
 *   - SHIFT: hi 2^(32 - c) + lo / 2^c, a factor of another product;
 *   - a loop (without SEAMs) carrying the halves of such a pair. */
enum { SLP_PAIR_NONE, SLP_PAIR_SKIP, SLP_PAIR_SUM, SLP_PAIR_MIN, SLP_PAIR_SHIFT };

typedef struct
{
    uint8_t kind;
    slp_val a[2], b[2];         /* the operands, low and high */
    uint64_t c;
}
slp_pair_op_struct;

typedef struct
{
    slp_pair_op_struct * op;    /* for each instruction */
    slp_val * lo;               /* high half of a pair -> the low one, others ->
                                   SLP_NONE */
    slp_val * next;             /* low half carried by a loop in a pair -> the
                                   high one */
    uint32_t * nr_use;          /* value -> its uses, */
    uint32_t * nr_mul;          /* ... and those by MULFULL and MULHI */
}
slp_pairs_struct;

/* Finds the pairs of p; returns 0 if p has no products of vectors. */
int _slp_pairs(slp_pairs_struct * x, const slp_t p, slp_arena_ptr a);

/* Whether v of p is 0 in all lanes, made by a BROADCAST. */
int _slp_zero_lanes(const slp_t p, slp_val v);

/* Reorders the instructions of m from top, a straight body without pairs,
 * so that one value in a group of flags is used up before the next is made
 * there where possible.  The nr_cin flags cin are live at top, and the nr
 * flags or registers out after the body. */
void _slp_isel_schedule(slp_mir_ptr m, slong top, const uint32_t * cin, slong nr_cin,
        const uint32_t * out, slong nr, slp_arena_ptr a);

/* Moves the constants made in a loop out of it: the instructions of m
 * from top on, the code of a loop (with that setting it up) and of the
 * loops in it, that make a value from immediates alone in more than one
 * instruction, by an op that the hook constant takes and then pure ops
 * (see isel.c) of those, are put at top, once for each value.
 * vtop is the number of virtual registers at top. */
void _slp_isel_hoist(slp_mir_ptr m, slong top, slong vtop, slp_arena_ptr a);

/* Replaces constants that m makes in straight-line code, by several instructions or a wide
 * immediate, by the same ones made not long before. */
void _slp_isel_constants(slp_mir_ptr m, slp_arena_ptr a);

/* Scheduling (sched.c) ******************************************************/

/* The dependency graph of nr instructions: the successors of instruction i
 * (those that must stay after it) are succ[first[i]] ... succ[first[i + 1]
 * - 1], and its predecessors pred[pfirst[i]] ... pred[pfirst[i + 1] - 1],
 * an edge given more than once where it is due more than once. */
typedef struct
{
    slong nr;
    slong * first;
    slong * succ;
    slong * pfirst;
    slong * pred;
}
slp_dag_struct;

/* Sets D to the dependency graph of the n instructions of m from top, with
 * instruction top as 0 (see sched.c), and returns 1; or returns 0 if they
 * are not a straight run, of target ops without branches or a variable
 * number of operands, and copies. */
int _slp_dag(slp_dag_struct * D, const slp_mir_struct * m, slong top, slong n, slp_arena_ptr a);

/* The values in the flags, by group: cur[g] for the group 2^g (or
 * SLP_NONE).  Sets cur to the nr flags f being live. */
void _slp_sched_start(const slp_mir_struct * m, uint32_t * cur, const uint32_t * f, slong nr);

/* Whether x writes flags in cur that are still needed after it: by left[v]
 * uses of v, of which x has some.  An op that clobbers the flags, defining
 * none, writes them only if clob. */
int _slp_sched_clobbers(const slp_mir_struct * m, const slp_mins_struct * x, int clob,
        const uint32_t * cur, const slong * left);

/* Sets cur to the flags after x (with clob as for _slp_sched_clobbers). */
void _slp_sched_written(const slp_mir_struct * m, const slp_mins_struct * x, int clob, uint32_t * cur);

/* Reorders the instructions of each straight run of m outside loops so
 * that fewer values are live at once, for fewer spills (see sched.c); for
 * after B->fold, before _slp_flags. */
void _slp_sched(slp_mir_ptr m, slp_arena_ptr a);

void _slp_mir_init(slp_mir_ptr m);
void _slp_mir_clear(slp_mir_ptr m);

/* Empties m, keeping its memory, for code for arch (with no features). */
void _slp_mir_reset(slp_mir_ptr m, slp_arch_t arch);

/* The descriptor of op for the target of m. */
const slp_mop_info_struct * _slp_mop_info(const slp_mir_struct * m, unsigned op);

/* A step of a parallel copy, as _slp_pcopy_order makes them: dst = src, or
 * the exchange of dst and src. */
typedef struct
{
    uint32_t dst;
    uint32_t src;
    int swap;
}
slp_move_struct;

/* Orders the parallel copy of src[k] to dst[k] for all k < n at once (the
 * dst distinct; locations, as the caller numbers them) as steps one after
 * the other, written to out, and returns their number (at most 2n).  A
 * move is made once its destination is read by no other move left; what
 * is left then is cycles, each broken by exchanges if tmp is SLP_NONE or it is of
 * at most longest locations, else by moving one destination to the location tmp first,
 * from where it is then read.  Copies to themselves are dropped.  Changes dst and src. */
slong _slp_pcopy_order(slp_move_struct * out, uint32_t * dst, uint32_t * src, slong n, uint32_t tmp, slong longest);

/* A new virtual register of class cls. */
uint32_t _slp_mir_vreg(slp_mir_ptr m, int cls);

/* A new label. */
static inline uint32_t
_slp_mir_label(slp_mir_ptr m)
{
    return (uint32_t) m->nr_label++;
}

/* Ensures room for n instructions. */
void _slp_mir_fit_ins(slp_mir_ptr m, slong n);

/* Appends op with operands defs then uses (nr_def + nr_use of them), and
 * returns it with cc, aux and imm zero. */
slp_mins_ptr _slp_mir_add(slp_mir_ptr m, unsigned op, slong nr_def, slong nr_use, const uint32_t * opnd);

void _slp_mir_print(const slp_mir_struct * m);

/* Writes the text of the arm64 instruction w to s, of n bytes, as LLVM
 * prints it (branch targets are offsets from w).  Returns 1, or 0 and
 * ".inst 0x..." if w is not an instruction the encoder of arm64.h makes
 * (or one of a few more). */
int _slp_arm64_disasm(char * s, size_t n, uint32_t w);

/* Writes the text of the x86-64 instruction at code, of at most len bytes,
 * to s, of n bytes, as LLVM prints it in Intel syntax (branch targets are
 * offsets from its end), and returns its length.  If it is not an
 * instruction the encoder of x86.h makes, writes ".byte 0x..." for its
 * first byte and returns 1 (0 if len is 0). */
size_t _slp_x86_disasm(char * s, size_t n, const uint8_t * code, size_t len);

/* Prints the len bytes of code for arch, an instruction a line. */
void _slp_code_print(const void * code, size_t len, slp_arch_t arch);

/* Removes the instructions of m whose defs are all unused, besides stores,
 * branches, labels and returns, and the parts of parallel copies whose
 * defs are unused, and so on, as removing one may leave more unused.
 * Scratch memory comes from a. */
void _slp_mir_dce(slp_mir_ptr m, slp_arena_ptr a);

/* Keeps values in the flags where nothing writes the flags between their
 * defs and uses, and elsewhere moves them to general registers: an
 * instruction that writes the flags (defines flags) ends what other flags
 * are live there, which are then set to a general register after each def
 * and made again from it before each use.  Liveness is exact here, on the
 * paths of the code, as a value carried in the flags by a loop is not live
 * between its use and the def of its next.  Also, an instruction whose
 * flags are unused becomes one that does not set them.  Returns
 * SLP_SUCCESS, or SLP_ERR_UNSUPPORTED if flags with no condition would
 * have to be moved.  Scratch memory comes from a. */
int _slp_flags(slp_mir_ptr m, slp_arena_ptr a);

/* Register allocation is three passes: _slp_live finds the live ranges,
 * _slp_spill puts values in stack slots until the registers suffice, and
 * _slp_assign gives the registers. */

/* The registers of class cls (SLP_RC_GPR or SLP_RC_FPR) that may be given
 * for arch with the features, in the order they are tried (as its back end
 * has them); returns their number. */
slong _slp_regs(const uint8_t ** order, slp_arch_t arch, uint64_t features, int cls);

/* Live ranges, in the order of the instructions: virtual register v is
 * live from start[v], its first def, to end[v], its last def or use, or the
 * branch back of a loop it is live around (defined before the loop, and
 * live in it).  A register defined in several places (a value carried by a
 * loop, or the result of an if) has one range, from its first def on.
 * start[v] = end[v] = -1 for registers in a stack slot, or of no
 * instruction. */
typedef struct
{
    slong * start;
    slong * end;
}
slp_live_struct;

typedef slp_live_struct * slp_live_ptr;

/* Sets L to the live ranges of the virtual registers of m, with arrays
 * from a. */
void _slp_live(slp_live_ptr L, const slp_mir_struct * m, slp_arena_ptr a);

/* Puts virtual registers of m in stack slots, and rewrites m for them, so
 * that at no instruction more values need registers than there are:
 * a spilled value is stored to its slot after each def and loaded into a
 * new (temporary) register before each instruction using it, but a
 * parallel copy reads and writes slots itself.  Updates L, which must be
 * the live ranges of m, to those of the new m.  The values spilled are
 * chosen where there are too many, by least cost (their defs and uses,
 * weighted by 8 to the depth of the loops they are in) per instruction of
 * their live ranges left.  Returns SLP_SUCCESS, or SLP_ERR_UNSUPPORTED if
 * that needs too many slots, or an instruction needs too many registers by
 * itself. */
int _slp_spill(slp_mir_ptr m, slp_live_ptr L, slp_arena_ptr a);

/* Puts the virtual registers of m marked SLP_VREG_EVICT in stack slots,
 * clearing the mark, and rewrites m and L as _slp_spill does.  Returns
 * SLP_SUCCESS, or SLP_ERR_UNSUPPORTED if that needs too many slots. */
int _slp_spill_evicted(slp_mir_ptr m, slp_live_ptr L, slp_arena_ptr a);

/* Returned by _slp_assign when it has marked values to spill. */
#define SLP_ASSIGN_EVICT (-1)

/* Gives every virtual register of m without one a register, in the order
 * of the instructions, keeping it for its live range in L.  Registers
 * already given (pinned) are kept, and their ranges kept clear of other
 * values; a def tied to a use gets its register, and a preferred register
 * (or a copy's source's) is taken if free.  Pinned ranges of one register
 * must not meet.  After _slp_spill, there are enough registers, but those
 * free for a value may all be pinned within its range: then it is marked
 * SLP_VREG_EVICT, and if any is, the registers not pinned are taken back
 * and SLP_ASSIGN_EVICT returned.  Else returns SLP_SUCCESS, or
 * SLP_ERR_UNSUPPORTED if a register is missing for a pinned range, or for a
 * temporary of _slp_spill with nothing else left there to be spilled. */
int _slp_assign(slp_mir_ptr m, const slp_live_struct * L, slp_arena_ptr a);

/* Allocates the registers of m: _slp_live, _slp_spill, then _slp_assign,
 * spilling what it evicts and assigning again, until all is assigned.  Returns
 * SLP_SUCCESS or SLP_ERR_UNSUPPORTED. */
int _slp_regalloc(slp_mir_ptr m, slp_arena_ptr a);

/* The copies that _slp_unroll makes of the body of the loop at instruction ix of p,
 * for a target that keeps no carries in its flags around a loop. */
int _slp_unroll_copies(const slp_t p, slong ix);

/* How often a loop is taken to run if nothing is known of it. */
#define SLP_TRIPS 64

/* How often the loop that instruction ix of p begins is taken to run. */
static inline double
_slp_loop_trips(const slp_struct * p, slong ix)
{
    slp_ins_srcptr ins = p->ins + ix;
    const uint32_t * s = (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];

    if (ins->op == SLP_OP_LOOP_BEGIN && p->vals[s[0]].kind == SLP_VAL_CONST)
        return (double) (int64_t) p->cst64[p->vals[s[0]].aux];
    if (ins->op == SLP_OP_LOOP_BEGIN && _slp_loop_expected(ins) != 0)
        return _slp_loop_expected(ins);
    return SLP_TRIPS;
}

/* Says of the loops of p of which it is not known how often they run that this is
 * SLP_TRIPS times, as is assumed, for comparing what programs made of p take: a loop
 * that is cut into vectors is else taken to run SLP_TRIPS_FAR times. */
void _slp_say_trips(slp_t p);

/* The same for a loop that is cut (see _slp_cut) with code for few iterations and for
 * many, of which the latter is then chosen. */
#define SLP_TRIPS_FAR 512

/* An estimate of the cycles that p takes on the machine mach (see cost.c),
 * for comparing programs.  p must have no SEAMs, and values of no more lanes
 * than a register has.  Scratch memory comes from a. */
double _slp_cost(const slp_t p, const slp_machine_struct * mach, slp_arena_ptr a);

/* As this, with the functions of p as often as they are called. */
double _slp_cost_all(slp_compiler_t c, const slp_t p, const slp_machine_struct * mach);

/* Sets c->work to p, which has calls, optimised and on limbs, as it is before machine code is
 * made with its functions called; or returns SLP_ERR_UNSUPPORTED if p must have their bodies in place
 * of the calls.  Only those functions stay of which keep is not 0, or all if it is NULL.  If trips, loops are said to run as often as _slp_say_trips does. */
int _slp_compiler_lower_calls(slp_compiler_t c, const slp_target_struct * t, const slp_t p, const uint8_t * keep,
        uint32_t fp, int trips);

/* Gives q, which has none, the functions of p, at the same indices. */
int _slp_copy_funcs(slp_t q, const slp_t p, slp_arena_ptr a);

/* Whether code by the plan may call the functions of a program. */
static inline int
_slp_plan_calls(const slp_plan_struct * plan)
{
    return plan->calls != SLP_CALLS_NEVER && plan->lanes == 1;
}

/* What an estimate for Montgomery's form, with n of k limbs, is multiplied by before it is compared with one
 * without. */
double _slp_redc_margin(const slp_target_struct * t, slong k);

/* An estimate of the cycles for getting the bytes of arrays that are read, and
 * those of arrays that are written, once, where all that is gone over again
 * and again is size bytes; or 0 if they stay in the first caches.  A program takes
 * about the longer of this and _slp_cost. */
double _slp_memory_cost(const slp_memory_struct * memory, double size, double read, double write);

/* Sets size to the bytes of the caches of levels 2 and 3 of the host, 0 for one
 * that is not there: the least of those that the cores have which this thread may run on, or
 * of the fast ones on Apple.  Returns 0 if they are not known. */
int _slp_host_caches(double size[2]);

/* Sets memory to that of the machine t, of SLP_MEMORIES levels, with the sizes of the
 * caches of the host if t is that, which c reads when they are first asked for. */
void _slp_compiler_memory(slp_memory_struct * memory, slp_compiler_t c, const slp_target_struct * t);

/* Sets r to p with the words that plan has for its arrays, sharing all but its
 * arguments with p; to be undone by flint_free(r->args). */
void _slp_plan_words(slp_ptr r, const slp_t p, const slp_plan_struct * plan);

/* As _slp_cost, with what it takes to call code for p: jumps, that those of its loops
 * wait for, but not the rest of what it does. */
double _slp_call_cost(const slp_t p, const slp_machine_struct * mach, slp_arena_ptr a);

/* Sets guard[ix], for each IF and ELSE ix of p in a loop that _slp_widen may
 * widen, where it is better on the machine mach to run the arm after it only
 * if a lane takes it (see cost.c), to how often one does, in 1/256 (from 1 to
 * 255), and to 0 for all other instructions.
 * lanes[op] is how many lanes of a vector register the target does op on.
 * Scratch memory comes from a. */
void _slp_guards(uint8_t * guard, const slp_t p, const slp_machine_struct * mach,
        const uint8_t * lanes, slp_arena_ptr a);

/* The machine that this runs on, as _slp_measure found it.  mach is as those
 * of the targets, its table being cost (so that the struct may not be moved
 * or copied without setting mach.cost again); time and latency are what
 * cost was rounded from: the cycles between two results of an op, and those
 * until a result is there.  Vectors of limbs of 32 bits are apart from words,
 * in limb, and column 3 of time and latency; and their loads and stores of
 * narrower elements, as in slp_machine_struct, in narrow.  Those of limbs of 64 bits
 * are in limb64, for the ops that there are on them, and column 4 (and what scalar
 * limbs have besides words, with the words, if there are vectors), and products of two
 * such below 2^32 in half, if the target has them. */
typedef struct
{
    slp_machine_struct mach;
    slp_op_cost_struct cost[SLP_OP_COUNT][3];
    slp_op_cost_struct limb[SLP_OP_COUNT];
    slp_op_cost_struct limb64[SLP_OP_COUNT];
    slp_op_cost_struct half;
    double time[SLP_OP_COUNT][5];
    double latency[SLP_OP_COUNT][5];
    double half_time;
    double half_latency;
    slp_op_cost_struct narrow[4][2];
    double narrow_time[4][2];
    double narrow_latency[4][2];
    double ghz;                 /* the clock, roughly */
    int lanes;                  /* of the doubles measured */
    int steady;                 /* whether all was timed at full speed; if not,
                                   not to be trusted */
}
slp_measure_struct;

/* Measures the costs of ops in code for the target t (see measure.c), whose
 * features the host must have: of floats and doubles, scalars, or if vectors
 * is not 0, vectors, also of limbs of 32 bits and of 64, and of words with them.  It
 * runs for a few seconds, in which nothing else should, and on a machine with cores of several kinds,
 * measures the one that it runs on.  Where the machine slows down on the way,
 * it rests for a second and goes on, at most rests times (0 for a quick look;
 * 30 are plenty).  Not measured are the registers, the window and the
 * branches, which are left as t has them, and divisions of two limbs by one.
 * Returns SLP_SUCCESS, or SLP_ERR_UNSUPPORTED if t has no vectors of floats,
 * is not the host, or no code can be run. */
int _slp_measure(slp_measure_struct * m, slp_compiler_t c, const slp_target_struct * t, int vectors, int rests);

/* What a compiler has measured of its host, by each of the nr sizes of vectors
 * that it has: cost, vcost, vcost64 and narrow are the tables of mach; and what a
 * product of halves costs (nr = 0: not known). */
typedef struct slp_costs_struct
{
    int nr;
    int bits[2];
    int issue[2];
    slp_machine_struct mach[2];
    slp_op_cost_struct cost[2][SLP_OP_COUNT][3];
    slp_op_cost_struct vcost[2][SLP_OP_COUNT][3];
    slp_op_cost_struct vcost64[2][SLP_OP_COUNT];
    slp_op_cost_struct half[2];
    slp_op_cost_struct narrow[2][4][2];
}
slp_costs_struct;

/* As slp_compiler_measure, with at most rests rests for each _slp_measure; if
 * that is 0, what is found is taken though it may be off. */
int _slp_compiler_measure(slp_compiler_t c, int rests);

/* The machine that code for t is tuned for: as measured, if c has that and t
 * is its host (with vectors of any size), else as the back end has it. */
const slp_machine_struct * _slp_compiler_machine(const slp_compiler_t c, const slp_target_struct * t);

/* Whether slp_plan should compare vectors of 256 and 512 bits for t. */
int _slp_compiler_two_widths(const slp_compiler_t c, const slp_target_struct * t);

/* Sets s to what tells the model of the processor from others, without blanks.
 * Returns 0 if that is not known. */
#define SLP_CPU_ID 64
int _slp_cpu_id(char s[SLP_CPU_ID]);

/* What code for a processor of some model should heed, as measured, one bit for
 * each.  Passes ask for these and not for the model, so that another model is one
 * more row of the table in target.c. */
#define SLP_TUNE_ONES_WAIT  1   /* vpternlogd of a register with itself, as all
                                   ones, waits for what was in it */
#define SLP_TUNE_MASK_WAITS 2   /* vpmovm2d (and, it is taken, vpmovm2q) waits for
                                   what was in the register it writes */
#define SLP_TUNE_ADCX_BY_MULX 4 /* adcx rather than adc beside a mulx (see
                                   fold_x86.c) */
#define SLP_TUNE_SHIFT_OF_ADD 8 /* a shift takes longer if its count or value was
                                   made by a 64-bit add or lea of a constant from
                                   -1024 to 1023, not by a 32-bit one */
#define SLP_TUNE_TURNS      16  /* products are added to a sum of two words by two
                                   chains in turns, in CF and OF (see unroll.c) */
#define SLP_TUNE_SLOTS_1K   32  /* a load from the stack is taken to be of what was last
                                   stored at the same offset modulo 1024, and starts
                                   over if that is wrong (see _give_slots) */

/* Those of model. */
unsigned _slp_tune(slp_model_t model);

/* arm64 *********************************************************************/

/* The ops, with their operands as defs; uses.  A flags operand f is a
 * virtual register of class SLP_RC_FLAGS, for NZCV.  The loads and stores
 * (with their pairs and post-index forms) move the register of their
 * data, rt (and rt2), which is a general or a floating-point one, the
 * same for both of a pair.  imm holds immediates:
 * an offset in bytes, a shift as (kind << 8 | amount), a count, a 16-bit
 * value with (hw << 16), or a bitmask immediate, as the format says. */
typedef enum
{
    /* rd; rn, rm, with imm the shift of rm */
    A64M_ADD = SLP_MIR_TARGET, A64M_SUB, A64M_AND, A64M_ORR, A64M_EOR,
    A64M_BIC, A64M_ORN, A64M_EON,
    A64M_ADDS, A64M_SUBS, A64M_ANDS,       /* rd, f; rn, rm */
    A64M_CMP,                               /* f; rn, rm */
    /* rd; rn, rm */
    A64M_UDIV, A64M_SDIV, A64M_LSLV, A64M_LSRV, A64M_ASRV, A64M_RORV,
    A64M_UMULH, A64M_SMULH, A64M_MUL,
    A64M_ADC, A64M_SBC,                     /* rd; rn, rm, f */
    A64M_ADCS, A64M_SBCS,                   /* rd, f; rn, rm, f */
    A64M_MADD, A64M_MSUB,                   /* rd; rn, rm, ra */
    A64M_CLZ, A64M_RBIT,                    /* rd; rn */
    A64M_CTZ, A64M_CNT,                     /* rd; rn (with CSSC) */
    /* rd; rn, with imm the value: 0 <= imm < 4096, or a multiple of 4096
       below 2^24 */
    A64M_ADDI, A64M_SUBI,
    A64M_ADDSI, A64M_SUBSI,                 /* rd, f; rn */
    A64M_CMPI,                              /* f; rn */
    A64M_ANDI, A64M_ORRI, A64M_EORI,        /* rd; rn, imm a bitmask immediate */
    A64M_ANDSI,                             /* rd, f; rn */
    A64M_MOVZ, A64M_MOVN,                   /* rd; with imm = value | hw << 16 */
    A64M_MOVK,                              /* rd; rd (tied) */
    A64M_LSLI, A64M_LSRI, A64M_ASRI,        /* rd; rn, imm the count */
    A64M_EXTR,                              /* rd; rn, rm, imm the lsb */
    A64M_UBFX,                              /* rd; rn, imm = lsb | bits << 8 */
    A64M_CSEL, A64M_CSINC, A64M_CSINV, A64M_CSNEG,  /* rd; rn, rm, f, cc */
    A64M_CSET, A64M_CSETM,                  /* rd; f, cc */
    A64M_LDR,                               /* rt; rn, imm the offset */
    A64M_LDRX,                              /* rt; rn, rm: [rn + 8 rm] */
    A64M_STR,                               /* ; rt, rn, imm the offset */
    A64M_STRX,                              /* ; rt, rn, rm: [rn + 8 rm] */
    A64M_B,                                 /* aux the label */
    A64M_BCOND,                             /* ; f, cc, aux */
    A64M_CBZ, A64M_CBNZ,                    /* ; rt, aux */
    /* with the zero register as an operand */
    A64M_NEG,                               /* rd; rm: 0 - rm */
    A64M_MVN,                               /* rd; rm: ~rm */
    A64M_CMPZ,                              /* f; rm: cmp xzr, rm */
    A64M_CMNZ,                              /* f; rm: cmn xzr, rm */
    A64M_CSELZ,                             /* rd; rn, f, cc: cc ? rn : 0 */
    A64M_MOVI,                              /* rd; imm a bitmask immediate */
    A64M_LDP,                               /* rt, rt2; rn, imm the offset */
    A64M_STP,                               /* ; rt, rt2, rn, imm the offset */
    /* post-index: [rn], then rn += imm (rn tied, the first def) */
    A64M_LDRPOST,                           /* rn, rt; rn, imm */
    A64M_STRPOST,                           /* rn; rn, rt, imm */
    A64M_LDPPOST,                           /* rn, rt, rt2; rn, imm */
    A64M_STPPOST,                           /* rn; rn, rt, rt2, imm */
    /* doubles, in floating-point registers (dd, dn, ...); floats (sd, sn,
       ..., and wd, wn for xd, xn) if single */
    A64M_FADD, A64M_FSUB, A64M_FMUL, A64M_FDIV, /* dd; dn, dm */
    A64M_FMAX, A64M_FMIN,                   /* dd; dn, dm (IEEE 754-2019) */
    A64M_FMADD,                             /* dd; dn, dm, da: da + dn dm */
    A64M_FMSUB, A64M_FNMADD, A64M_FNMSUB,   /* da - dn dm, -da - dn dm, -da + dn dm */
    A64M_FMOV, A64M_FABS, A64M_FNEG, A64M_FSQRT,    /* dd; dn */
    A64M_FRINTN, A64M_FRINTP, A64M_FRINTM,  /* dd; dn: to nearest, up, down */
    A64M_UCVTF, A64M_FCVTZU,                /* dd; dn: of the integer that its bits are,
                                               and to it, toward zero */
    A64M_SCVTF,                             /* dd; xn */
    A64M_FCVTZS,                            /* xd; dn */
    A64M_FMOVDX,                            /* dd; xn: the bits */
    A64M_FMOVXD,                            /* xd; dn: the bits */
    A64M_FCMP,                              /* f; dn, dm */
    A64M_FCSEL,                             /* dd; dn, dm, f, cc */
    A64M_FMOVI,                             /* dd; imm the imm8 of fmov */
    /* on each double of a vector register v (or each float, if single) */
    A64M_VFADD, A64M_VFSUB, A64M_VFMUL, A64M_VFDIV, /* vd; vn, vm */
    A64M_VFMAX, A64M_VFMIN,                 /* vd; vn, vm */
    A64M_VFMLA, A64M_VFMLS,                 /* vd; vd, vn, vm: vd +- vn vm */
    A64M_VFABS, A64M_VFNEG, A64M_VFSQRT,    /* vd; vn */
    A64M_VFRINTN, A64M_VFRINTP, A64M_VFRINTM,   /* vd; vn */
    A64M_VUCVTF, A64M_VFCVTZU,              /* vd; vn: as A64M_UCVTF, A64M_FCVTZU */
    A64M_VFMOVI,                            /* vd; imm the imm8 of fmov */
    A64M_VDUP,                              /* vd; vn: its lane imm in all */
    A64M_VGET,                              /* dd; vn: its lane imm */
    A64M_VINS,                              /* vd; vd, dn: with dn in lane imm */
    A64M_VFCMEQ, A64M_VFCMGE, A64M_VFCMGT,  /* vd; vn, vm: all ones in the
                                               lanes where it holds, else 0 */
    A64M_VDUPX,                             /* vd; xn: in all lanes */
    A64M_VGETX,                             /* xd; vn: its lane imm */
    A64M_VINSX,                             /* vd; vd, xn: with xn in lane imm */
    A64M_FZERO,                             /* dd: +0 (movi), all of vd */
    /* on the bytes of dn */
    A64M_CNTB,                              /* dd; dn: the ones of each */
    A64M_ADDVB,                             /* dd; dn: their sum mod 2^8 */
    /* on the bits of a vector register */
    A64M_VAND, A64M_VORR, A64M_VEOR,        /* vd; vn, vm */
    A64M_VNOT,                              /* vd; vn */
    A64M_VBSL,                              /* vd; vd, vn, vm: vd ? vn : vm */
    /* on the four words of a vector register, or its two of 64 bits if the width is
       64 (not the products, uzp, umax and umin) */
    A64M_VADD, A64M_VSUB, A64M_VMUL,        /* vd; vn, vm */
    A64M_VUMULL, A64M_VUMULL2,              /* vd; vn, vm: the products, of 64 bits,
                                               of words 0 and 1, or 2 and 3 */
    A64M_VUZP1, A64M_VUZP2,                 /* vd; vn, vm: the even words of vn and
                                               then vm, or the odd ones */
    A64M_VMLA,                              /* vd; vd, vn, vm: vd + vn vm */
    A64M_VUMAX, A64M_VUMIN,                 /* vd; vn, vm */
    A64M_VCMEQ, A64M_VCMHI, A64M_VCMHS,     /* vd; vn, vm: as A64M_VFCMEQ */
    A64M_VUSHL,                             /* vd; vn, vm: vn 2^vm, the counts
                                               signed */
    A64M_VNEG,                              /* vd; vn */
    A64M_VREV32,                            /* vd; vn: rotated by 16 */
    A64M_VREV64,                            /* vd; vn: words 0 and 1, and 2 and 3,
                                               exchanged */
    A64M_VEXT,                              /* vd; vn, vm, imm: the bytes from imm
                                               < 16 on of vn and then vm */
    A64M_VSHL, A64M_VUSHR,                  /* vd; vn, imm the count */
    A64M_VSRI,                              /* vd; vd, vn, imm: vn >> imm below
                                               the top imm bits of vd */
    /* between the elements of a narrow array and the words of a vector register */
    A64M_VUXTLB, A64M_VUXTLH,               /* vd; dn: its bytes as halves, or the
                                               halves as words */
    A64M_VXTNH, A64M_VXTNW,                 /* dd; vn: the low bytes of its halves,
                                               or the low halves of its words */
    A64M_VUMULLH,                           /* vd; dn, dm: the products, of 32 bits,
                                               of their halves */
    A64M_VUMLALH,                           /* vd; vd, dn, dm: vd + these */
    A64M_END
}
a64_mop_t;

/* The compare that, from a register g that is 0 or 1, makes flags whose
 * condition cc (A64_HS, A64_LO, A64_NE or A64_EQ) is g: cmp g, #imm
 * (A64M_CMPI) or cmp xzr, g (A64M_CMPZ). */
static inline unsigned
_slp_a64_test(int cc, int64_t * imm)
{
    *imm = (cc == A64_NE) ? 0 : 1;
    FLINT_ASSERT(cc == A64_HS || cc == A64_LO || cc == A64_NE || cc == A64_EQ);
    return (cc == A64_LO) ? A64M_CMPZ : A64M_CMPI;
}

/* If op, of arm64, sets the flags besides what else it does, the op doing
 * the rest, which defines no flags (and takes the same operands but
 * those); else 0. */
unsigned _slp_arm64_no_flags(unsigned op);

/* Appends to m, which must be empty, the machine code of p on virtual
 * registers, with arguments 0 to 7 in x0 to x7, for the target t (of arm64).
 * The MAIN values of p must be limbs or floats (doubles or floats).  Returns
 * SLP_SUCCESS, or SLP_ERR_UNSUPPORTED if p has what is not supported.
 * Scratch memory comes from a. */
int _slp_arm64_isel(slp_mir_ptr m, const slp_t p, const slp_target_struct * t, slp_arena_ptr a);

/* Appends the machine code of m, whose registers are assigned, to b.
 * Registers x18 and x29 must not be used, and arguments 0 to 7 must be in
 * x0 to x7; returned words are moved to x0 and x1.  Callee-saved registers
 * that are used are saved.  Labels and branches are resolved.  Scratch
 * memory comes from a. */
void _slp_arm64_emit(slp_buf_ptr b, const slp_mir_struct * m, slp_arena_ptr a);

/* Appends to b the boxed entry for p, which calls the native entry at
 * offset entry of b, and returns its offset. */
size_t _slp_arm64_boxed(slp_buf_ptr b, const slp_t p, size_t entry);

/* x86-64 *******************************************************************/

/* The bytes of the vectors in code for the target t of x86-64 (with AVX2 and
 * FMA): of ymm registers, or, if t has AVX-512, of zmm registers where it asks
 * for vectors of 512 bits, or for none and its model is best with them. */
int _slp_x86_vec(const slp_target_struct * t);

/* The ops, with their operands as defs; uses.  Most are two-address: their
 * first def is tied to their first use (SLP_MOP_TIED), and most write the
 * flags, which those named with an S define, as on arm64, and the others
 * clobber.  Operands that must be in a certain register (pinned by isel)
 * are named after it.  imm holds an immediate (sign-extended from 32 bits
 * but for MOVI), or a displacement.  An op of a width (see slp_mins_struct)
 * is of that operand size: 32 bits for any op of 64, 8 or 16 bits for the
 * rotations; a load of a width zero-extends. */
typedef enum
{
    /* rd; rd, rs */
    X86M_ADD = SLP_MIR_TARGET, X86M_SUB, X86M_AND, X86M_OR, X86M_XOR, X86M_IMUL,
    X86M_ADDS, X86M_SUBS, X86M_ANDS,        /* rd, f; rd, rs */
    X86M_ADC, X86M_SBB,                     /* rd; rd, rs, f */
    X86M_ADCS, X86M_SBBS,                   /* rd, f; rd, rs, f */
    X86M_ADCX, X86M_ADOX,                   /* rd, f; rd, rs, f: adc in CF
                                               alone, in OF alone (ADX) */
    X86M_CMP, X86M_TEST,                    /* f; ra, rb (ra - rb, ra & rb) */
    /* rd; rd, imm */
    X86M_ADDI, X86M_SUBI, X86M_ANDI, X86M_ORI, X86M_XORI,
    X86M_ADDSI, X86M_SUBSI,                 /* rd, f; rd, imm */
    X86M_CMPI, X86M_TESTI,                  /* f; ra, imm */
    X86M_BTI,                               /* f; ra, imm: CF = bit imm of ra */
    X86M_CLC,                               /* f: CF = 0, alone */
    X86M_ZERO,                              /* rd, f: 0, by xor rd, rd (CF =
                                               OF = 0), from _slp_x86_peep */
    X86M_IMULI,                             /* rd; rs, imm (not tied) */
    X86M_SHLI, X86M_SHRI, X86M_SARI,        /* rd; rd, imm the count */
    X86M_ROLI, X86M_RORI,
    X86M_SHL, X86M_SHR, X86M_SAR,           /* rd; rd, rcx */
    X86M_ROL, X86M_ROR,
    X86M_SHLDI, X86M_SHRDI,                 /* rd; rd, rs, imm the count */
    X86M_NEG, X86M_NOT,                     /* rd; rd (not writes no flags) */
    X86M_NEGS,                              /* rd, f; rd (CF = rd != 0) */
    X86M_DECS,                              /* rd, f; rd (leaves CF) */
    X86M_MUL,                               /* rax, rdx; rax, rs: the full product */
    X86M_DIV, X86M_IDIV,                    /* rax, rdx; rax, rdx, rs: q, r of rdx:rax / rs */
    X86M_CQO,                               /* rdx; rax: the sign of rax (no flags) */
    X86M_LZCNT, X86M_TZCNT, X86M_POPCNT,    /* rd; rs */
    X86M_BSR, X86M_BSF,                     /* rd; rs (undefined for 0) */
    X86M_MULX,                              /* rd, rd2; rdx, rs: (hi, lo), no flags */
    X86M_SHLX, X86M_SHRX, X86M_SARX,        /* rd; rs, rc: rs shifted by rc, no flags */
    X86M_ANDN,                              /* rd; ra, rb: ~ra & rb */
    X86M_RORX,                              /* rd; rs, imm: rs rotated right by
                                               imm, no flags (BMI2) */
    /* no flags written */
    X86M_MOVI,                              /* rd; imm (any 64 bits) */
    X86M_MOVZX,                             /* rd; rs: the low width bits of rs
                                               (movzx, or mov of 32 bits) */
    X86M_LEA,                               /* rd; rb, imm: rb + imm */
    X86M_LEAX,                              /* rd; rb, ri, imm: rb + 2^aux ri + imm */
    X86M_LEAS,                              /* rd; ri, imm: 2^aux ri + imm */
    X86M_LOAD,                              /* rd; rb, imm: [rb + imm] */
    X86M_LOADX,                             /* rd; rb, ri, imm: [rb + 8 ri + imm] */
    X86M_STORE,                             /* ; rs, rb, imm */
    X86M_STOREX,                            /* ; rs, rb, ri, imm */
    X86M_SETCC,                             /* rd; f, cc: 0 or 1 (setcc, movzx) */
    X86M_CMOV,                              /* rd; rd, rs, f, cc: rs if cc */
    X86M_JMP,                               /* aux the label */
    X86M_JCC,                               /* ; f, cc, aux */
    X86M_JRCXNZ,                            /* ; rcx, aux: to aux if rcx is not 0
                                               (jrcxz over a jmp), reading no flags */
    /* the ops above with their last register use [rb + imm] instead, from
       _slp_x86_fold */
    X86M_ADDM, X86M_SUBM, X86M_ANDM, X86M_ORM, X86M_XORM, X86M_IMULM,
    X86M_ADDSM, X86M_SUBSM,                 /* rd, f; rd, rb */
    X86M_ADCM, X86M_SBBM,                   /* rd; rd, rb, f */
    X86M_ADCSM, X86M_SBBSM,                 /* rd, f; rd, rb, f */
    X86M_ADCXM, X86M_ADOXM,                 /* rd, f; rd, rb, f */
    X86M_CMPM,                              /* f; ra, rb */
    X86M_MULXM,                             /* rd, rd2; rdx, rb */
    /* adc and sbb of an immediate (sign-extended 32 bits), from
       _slp_x86_peep */
    X86M_ADCI, X86M_SBBI,                   /* rd; rd, f, imm */
    X86M_ADCSI, X86M_SBBSI,                 /* rd, f; rd, f, imm */
    /* the entry of a loop between its copies, by stubs that start at the
       labels L, L + 1, ..., L + imm - 1 (L its aux): the emitter pads them
       to one size S, so that stub j is at L + j S */
    X86M_LEARIP,                            /* rd; aux: the address of label aux */
    X86M_STRIDE,                            /* rd; rs: -rs S (imul, clobbering
                                               the flags), for the stubs at aux */
    X86M_JMPR,                              /* ; rs: to the address rs, which is
                                               a stub at label aux or after */
    /* doubles, in xmm registers (fd, fa, fb), by scalar AVX and FMA; or
       floats, by the ss (ps) forms, if single (see x86_single) */
    X86M_VADDSD, X86M_VSUBSD, X86M_VMULSD,  /* fd; fa, fb */
    X86M_VDIVSD, X86M_VMINSD, X86M_VMAXSD,  /* (fb if unordered or both 0) */
    X86M_VANDPD, X86M_VORPD, X86M_VXORPD,   /* fd; fa, fb: of the bits */
    X86M_VSQRTSD,                           /* fd; fa */
    X86M_VROUNDSD,                          /* fd; fa: to an integer, imm how
                                               (X86_ROUND_...) */
    X86M_VCVTUQQ2PD, X86M_VCVTTPD2UQQ,      /* fd; fa: of the integer that its bits are,
                                               and to it, toward 0 (AVX-512) */
    X86M_VFMADD,                            /* fd; fd, fa, fb: fd + fa fb, rounded
                                               once (vfmadd231sd) */
    X86M_VFMSUB, X86M_VFNMADD, X86M_VFNMSUB, /* fa fb - fd, -fa fb + fd, -fa fb - fd */
    X86M_VCMPSD,                            /* fd; fa, fb: all ones if predicate
                                               imm holds, else 0 */
    X86M_VUCOMISD,                          /* f; fa, fb: as cmp for unsigned
                                               words, or ZF, PF, CF if unordered */
    X86M_VCVTSI2SD,                         /* fd; rs: to nearest */
    X86M_VCVTTSD2SI,                        /* rd; fa: toward 0 */
    X86M_VMOVQ_XR, X86M_VMOVQ_RX,           /* fd; rs and rd; fa: the bits */
    X86M_VZERO, X86M_VSIGN, X86M_VNOSIGN,   /* fd: +0, the sign bit, all but it */
    X86M_VLOAD,                             /* fd; rb, imm: fd = [rb + imm] */
    X86M_VLOADX,                            /* fd; rb, ri, imm */
    X86M_VSTORE,                            /* ; fs, rb, imm */
    X86M_VSTOREX,                           /* ; fs, rb, ri, imm */
    /* of vectors, by k1 (AVX-512): the lanes l with bit l of rc set; a load gives
       0 in the others */
    X86M_VLOADK,                            /* fd; rb, rc, imm */
    X86M_VLOADXK,                           /* fd; rb, ri, rc, imm */
    X86M_VSTOREK,                           /* ; fs, rb, rc, imm */
    X86M_VSTOREXK,                          /* ; fs, rb, ri, rc, imm */
    /* with AVX-512 (SLP_X86_EVEX), using k1 */
    X86M_VSCALEFSD,                         /* fd; fa, fb: fa 2^floor(fb) */
    X86M_VCMPK,                             /* rd; fa, fb: 1 if predicate imm
                                               holds, else 0 */
    X86M_VSELK,                             /* fd; fd, fa, rc: fa if rc (0 or 1),
                                               else fd */
    X86M_VNANK,                             /* fd; fd, fa, fb: fa + fb (a NaN) if
                                               they are unordered, else fd */
    /* of vectors (ymm, or xmm where said), all with vec */
    X86M_VBCAST,                            /* fd; fa: the float fa in every lane */
    X86M_VLOW,                              /* fd; fa: its lane 0, a float */
    X86M_VHIGH,                             /* fd (xmm); fa, imm: its 128 bits imm (> 0) */
    X86M_VLANE,                             /* fd (xmm); fa, imm: the low half with
                                               its lanes chosen by imm */
    X86M_VUNPCKS, X86M_VUNPCKD,             /* fd; fa, fb (xmm, without vec): fa[0],
                                               fb[0], fa[1], fb[1] of 32 bits; fa[0],
                                               fb[0] of 64 */
    X86M_VINSERT,                           /* fd; fa, fb, imm: fa, with the xmm fb for
                                               its 128 bits imm (> 0) */
    X86M_VBLEND,                            /* fd; fa, fb, imm: lane l of fb if bit l
                                               of imm is set, else of fa (AVX2) */
    X86M_VBCASTK,                           /* fd; fd, fa, rc: the float fa in the
                                               lanes l with bit l of rc set, by k1
                                               (AVX-512) */
    X86M_VMOVK,                             /* fd; fd, fa, rc: the same of the lanes
                                               of the vector fa */
    X86M_VMERGE,                            /* fd; fd, fa, fb, rc, aux: ... of what the
                                               op aux gives, fa op fb, or fd + fa fb
                                               for vfmadd (and its likes) */
    X86M_VONES,                             /* fd: all ones */
    X86M_VBLENDV,                           /* fd; fm, fa, fb: the lanes of fa where
                                               the mask fm is set, else of fb (AVX2) */
    X86M_VBSL,                              /* fd; fd, fa, fb: the bits of fa where those
                                               of fd are set, else of fb (AVX-512) */
    X86M_VPTEST,                            /* f; fa, fb: ZF if fa & fb = 0, CF if
                                               ~fa & fb = 0 (AVX2) */
    X86M_VTESTK,                            /* f; fa, imm: ZF if no lane of fa is
                                               not 0, or with imm = 1 if none is 0,
                                               by k1 (AVX-512) */
    X86M_VMASKK,                            /* fd; rc: all ones in the lanes l with bit
                                               l of rc set, else 0, by k1 (AVX-512) */
    X86M_VBITSK,                            /* rd; fa, imm: bit l set if lane l of fa is
                                               not 0, or with imm = 1 if it is 0, by k1
                                               (AVX-512) */
    /* of vectors of limbs of 32 bits, or of 64 if not single (see x86_quad; the
       product then only with AVX-512), all with vec */
    X86M_VPADDD, X86M_VPSUBD, X86M_VPMULLD, /* fd; fa, fb */
    X86M_VPMINUD, X86M_VPMAXUD,             /* (unsigned) */
    X86M_VPSLLDX, X86M_VPSRLDX,             /* fd; fa, fb: by the low 64 bits of fb,
                                               which from 32 on give 0 */
    X86M_VPSLLD, X86M_VPSRLD,               /* fd; fa, imm: by imm < 32 */
    X86M_VPSRAD,                            /* ... signed */
    X86M_VPROLD,                            /* fd; fa, imm: rotated (AVX-512) */
    X86M_VPROLVD, X86M_VPRORVD,             /* fd; fa, fb: by the lanes of fb, mod 32
                                               (AVX-512) */
    X86M_VPCMPUD,                           /* fd; fa, fb: all ones where predicate
                                               imm holds (X86_CMPU_...), else 0;
                                               without AVX-512, only EQ */
    X86M_VPCMPGTQ,                          /* fd; fa, fb: all ones where fa > fb, as
                                               signed lanes of 64 bits, else 0 (not
                                               with AVX-512) */
    X86M_VPMULUDQ,                          /* fd; fa, fb: the products, of 64 bits,
                                               of the even lanes */
    X86M_VPMADD52LUQ, X86M_VPMADD52HUQ,     /* fd; fd, fa, fb: fd plus the low 52 bits,
                                               or the high ones, of the products of
                                               the low 52 bits of lanes of 64 bits
                                               (AVX-512 IFMA) */
    X86M_VPADDQ,                            /* fd; fa, fb: sums of 64 bits */
    X86M_VPSRLQ,                            /* fd; fa, imm: lanes of 64 bits by imm < 64 */
    X86M_VMOVSHDUP, X86M_VMOVSLDUP,         /* fd; fa: each odd lane also in the even
                                               one before it, or the converse */
    X86M_VPICK,                             /* fd; fd, fm, fb: the bits of fd where those
                                               of fm are set, else of fb (AVX-512) */
    X86M_VTERNLOG,                          /* fd; fd, fa, fb, imm: each bit is bit
                                               4 d + 2 a + b of imm (AVX-512) */
    /* moves of lanes: fd; fa, imm: lane l is that of bits 2 l and 2 l + 1 of
       imm, of the same 256 bits, or of the same 128 bits */
    X86M_VPERMPD, X86M_VPERMILPS,
    X86M_VPERMILPD,                         /* fd; fa, imm: of bit l, of the same
                                               128 bits */
    X86M_VALIGND, X86M_VALIGNQ,             /* fd; fa, fb, imm: the lanes from imm on
                                               of fb and then fa (AVX-512) */
    X86M_VPALIGNR,                          /* fd; fa, fb, imm: the bytes from imm on
                                               of fb and then fa, in each 128 bits
                                               (not with AVX-512) */
    /* between the lanes of 32 bits of a vector, of vec bytes, and as many elements of
       width bits, 8 or 16, in memory */
    X86M_VLOADW,                            /* fd; rb, imm: zero-extended */
    X86M_VLOADWX,                           /* fd; rb, ri, imm */
    X86M_VSTOREN,                           /* ; fs, rb, imm: the low bits of each
                                               (AVX-512) */
    X86M_VSTORENX,                          /* ; fs, rb, ri, imm */
    X86M_VLOADWK, X86M_VLOADWXK,            /* the same by k1, as X86M_VLOADK, ... */
    X86M_VSTORENK, X86M_VSTORENXK,
    X86M_VSTOREL,                           /* ; fs, rb, imm: the low bytes of fs, in
                                               which they are already */
    X86M_VSTORELX,                          /* ; fs, rb, ri, imm */
    X86M_VPACKUSDW, X86M_VPACKUSWB,         /* fd; fa, fb: of xmm registers, the lanes of
                                               32 bits (16) of fa, then fb, in half as
                                               many bits, which they must fit */
    X86M_END
}
x86_mop_t;

/* If op, of x86-64, defines the flags, the op that only clobbers them
 * (taking the same operands but those); else 0. */
unsigned _slp_x86_no_flags(unsigned op);

/* If op, of x86-64, defines the flags, the op writing only those it
 * defines (adcx for adcs, with ADX among the features of m); else 0. */
unsigned _slp_x86_narrow(const slp_mir_struct * m, unsigned op);

/* Whether m is tuned to have adcx for the adds with carry of a straight
 * run with a mulx (as _slp_x86_fold makes them). */
int _slp_x86_adcx_by_mulx(const slp_mir_struct * m);

/* The register of argument k < 6 of the native entry (SysV). */
unsigned _slp_x86_arg_reg(slong k);

/* At most this many arguments are compiled for x86-64. */
#define SLP_X86_MAX_ARGS 4000

/* The features of AVX-512 that the floats use: xmm16 to xmm31, mask
   registers, vscalefsd and vscalefss (F); EVEX vmovaps, vpsllq, vpslld,
   vpternlogd (VL); EVEX vandpd, vorpd, vxorpd and their ps forms (DQ) */
#define SLP_X86_EVEX (SLP_X86_AVX512F | SLP_X86_AVX512VL | SLP_X86_AVX512DQ)

/* Appends to m, which must be empty, the machine code of p on virtual
 * registers, with arguments 0 to 5 in their registers, for the target t
 * of x86-64, whose features it may use (none if t is NULL).  The MAIN
 * values of p must be limbs, or floats (doubles or floats) with AVX2 and
 * FMA.  Returns SLP_SUCCESS, or SLP_ERR_UNSUPPORTED if p has what is not
 * supported.  Scratch memory comes from a. */
int _slp_x86_isel(slp_mir_ptr m, const slp_t p, const slp_target_struct * t, slp_arena_ptr a);

/* Appends the machine code of m, whose registers are assigned, to b, as a
 * function of the SysV ABI: arguments 0 to 5 must be in their registers
 * (_slp_x86_arg_reg); returned words are moved to rax and rdx.
 * Callee-saved registers that are used are saved; rsp must not be used,
 * nor xmm14 and xmm15, which copies through stack slots use.  Labels and
 * branches are resolved.  Scratch memory comes from a. */
void _slp_x86_emit(slp_buf_ptr b, const slp_mir_struct * m, slp_arena_ptr a);

/* Folds a load into the one instruction that uses it, as its operand in
 * memory, where the instruction has that form and the word cannot change
 * in between (on Zen 4 with ADX, first making adcx the adds with carry of
 * runs with a mulx); for after _slp_mir_dce, before _slp_flags. */
void _slp_x86_fold(slp_mir_ptr m, slp_arena_ptr a);

/* Folds a constant into the one instruction that uses it, as an
 * immediate, and makes a zero whose OF is read by xor, removing a clc
 * after it; for after _slp_flags. */
void _slp_x86_peep(slp_mir_ptr m, slp_arena_ptr a);

/* The op that reads its last register use (use 1) from memory instead, or
 * 0. */
unsigned _slp_x86_folded(unsigned op);

/* Appends to b the boxed entry for p, which calls the native entry at
 * offset entry of b, and returns its offset. */
size_t _slp_x86_boxed(slp_buf_ptr b, const slp_t p, size_t entry);

/* Integers of several limbs (see words.c) ***********************************/

/* An integer in [-neg, pos], held in limbs mod 2^(64 nr), the least first.  neg and
 * pos are of as many limbs as said, the last not 0 (none for 0). */
typedef struct
{
    slong nr;                   /* >= 1 */
    slp_val * limb;             /* scalars over the limb ring */
    ulong * neg, * pos;
    slong neg_nr, pos_nr;
}
slp_words_struct;

typedef struct
{
    slp_ptr q;                  /* the program made, over limbs of 64 bits */
    slp_arena_ptr a;            /* for all that a slp_words_struct points to */
    slp_val zero, none;         /* the limb and the carry 0 */
}
slp_words_ctx_struct;

void _slp_words_init(slp_words_ctx_struct * o, slp_ptr q, slp_arena_ptr a);

/* The least nr that the range of x fits, in two's complement if neg is not 0. */
slong _slp_words_size(const slp_words_struct * x);

/* Sets r to the integer of these limbs (all are copied), or to the constant x >= 0. */
void _slp_words_set(slp_words_struct * r, slp_words_ctx_struct * o, const slp_val * limb, slong nr,
        nn_srcptr neg, slong neg_nr, nn_srcptr pos, slong pos_nr);
void _slp_words_const(slp_words_struct * r, slp_words_ctx_struct * o, nn_srcptr x, slong nr);

/* Appends instructions to q for m >= 1 limbs of x + y, x - y, -x, x y and x^2, or for as
 * many as the range of the result needs, if m = 0.  An operand of
 * less than m limbs must fit in those it has.  r may be an operand. */
void _slp_words_add(slp_words_struct * r, slp_words_ctx_struct * o, const slp_words_struct * x, const slp_words_struct * y, slong m);
void _slp_words_sub(slp_words_struct * r, slp_words_ctx_struct * o, const slp_words_struct * x, const slp_words_struct * y, slong m);
void _slp_words_neg(slp_words_struct * r, slp_words_ctx_struct * o, const slp_words_struct * x, slong m);
void _slp_words_mul(slp_words_struct * r, slp_words_ctx_struct * o, const slp_words_struct * x, const slp_words_struct * y, slong m);
void _slp_words_sqr(slp_words_struct * r, slp_words_ctx_struct * o, const slp_words_struct * x, slong m);

/* The same for x 2^k and floor(x / 2^k), k >= 0.  The latter takes m limbs of x from the one
 * of bit k on, and one more if k is not a multiple of 64. */
void _slp_words_shl(slp_words_struct * r, slp_words_ctx_struct * o, const slp_words_struct * x, slong k, slong m);
void _slp_words_shr(slp_words_struct * r, slp_words_ctx_struct * o, const slp_words_struct * x, slong k, slong m);

/* The same for floor(x y / 2^(64 k)), or 1 less, for x, y >= 0 that fit their limbs: the
 * precise high product at limb k - 1, that is the products x_i y_j with i + j >= k - 1 and the
 * high words of those with i + j = k - 2.  Its lowest limb goes to guard, if not NULL.
 * With e the value returned, r and the guard below it are together at most e less than
 * floor(x y / 2^(64 (k - 1))), so that r is right if guard < 2^64 - e, which fails for about
 * one in 2^64 / e.  e = 0 for k <= 2. */
slong _slp_words_mulhi(slp_words_struct * r, slp_val * guard, slp_words_ctx_struct * o, const slp_words_struct * x,
        const slp_words_struct * y, slong k, slong m);

/* The same for (x + u n) / 2^(64 k), Montgomery's reduction, for odd n > 1 of at most k limbs, with
 * u in [0, 2^(64 k)) for which that is an integer.  x must fit its limbs, and may be negative. */
void _slp_words_redc(slp_words_struct * r, slp_words_ctx_struct * o, const slp_words_struct * x, nn_srcptr n, slong k, slong m);

/* The same for x - y if x >= y, else x, for x >= 0 that fits its limbs, and the constant
 * y > 0. */
void _slp_words_correct(slp_words_struct * r, slp_words_ctx_struct * o, const slp_words_struct * x, nn_srcptr y, slong yn, slong m);

/* The same for x - y if x >= y, else x - y + n, for x, y >= 0 that fit their limbs, and the
 * constant n > 0 of at most m limbs, with y <= n. */
void _slp_words_submod(slp_words_struct * r, slp_words_ctx_struct * o, const slp_words_struct * x, const slp_words_struct * y,
        nn_srcptr n, slong nn, slong m);

/* Minimum cuts (see flow.c), with memory from a, for at most max_edges edges, from u to v of
 * capacity cap >= 0.  The sum of the capacities cut must be less than WORD_MAX. */
typedef struct
{
    slong nr_nodes, nr_edges, max_edges;
    slong * head;               /* by node: an edge from it, or -1 */
    slong * to, * next, * cap;  /* by edge */
    slp_arena_ptr a;
}
slp_flow_struct;

void _slp_flow_init(slp_flow_struct * f, slong nr_nodes, slong max_edges, slp_arena_ptr a);
void _slp_flow_edge(slp_flow_struct * f, slong u, slong v, slong cap);

/* The least sum of the capacities of edges from the side of s to the other, that of t, and
 * that side for each node (1 if with s): of all that are least, the smallest with s.  Uses up the
 * capacities. */
slong _slp_flow_cut(uint8_t * side, slp_flow_struct * f, slong s, slong t);

/* Sets q, which must be empty and over the ring of limbs of 64 bits, to p, over
 * Z/nZ with n of k > 1 limbs (see _slp_ctx_mpn_mod), with scratch memory from a (see
 * lower_mpn.c).  An array of len elements is one of k len limbs, and a scalar
 * argument is k of them, the lowest first.  So are the arguments and results of functions,
 * which must all fit (see below).  flags is a sum of
 *
 *   - SLP_MPN_CALLS: there may be functions for reductions, before those of p, which else keep their
 *     numbers;
 *   - SLP_MPN_REDC: residues are held in Montgomery's form, but not in memory or as arguments of p
 *     itself, unless these are so: only for odd n, and needed if any array is in that form.
 *
 * Returns SLP_SUCCESS, or SLP_ERR_UNSUPPORTED for
 * what has no such form, with q then only good for being cleared or reset. */
#define SLP_MPN_CALLS 1
#define SLP_MPN_REDC 2
int _slp_lower_mpn_mod(slp_t q, const slp_t p, int flags, slp_arena_ptr a);

/* Whether the arguments of the function g over such a ring, as limbs, and its results, are no more
 * than a CALL may have. */
int _slp_lower_mpn_fits(const slp_t g);

#endif

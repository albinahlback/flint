/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <string.h>
#include "jit.h"
#include "x86.h"

/* Machine ops ***************************************************************/

/* How operands go into the instruction. */
enum
{
    F_ALU,                      /* rd; rd, rs: op rd, rs (the MR form) */
    F_RM,                       /* rd; rd, rs: op rd, rs (the RM form) */
    F_CMP,                      /* f; ra, rb: op ra, rb */
    F_ALUI,                     /* rd; rd, imm */
    F_CMPI,                     /* f; ra, imm */
    F_BT,                       /* f; ra, imm */
    F_CLC,                      /* f */
    F_ZERO,                     /* rd, f: xor rd, rd (32-bit) */
    F_IMULI,                    /* rd; rs, imm */
    F_SHI,                      /* rd; rd, imm */
    F_SHCL,                     /* rd; rd, rcx */
    F_SHD,                      /* rd; rd, rs, imm */
    F_UNARY,                    /* rd; rd */
    F_MUL,                      /* rax, rdx; rax, rs */
    F_DIV,                      /* rax, rdx; rax, rdx, rs */
    F_CQO,                      /* rdx; rax */
    F_BIT,                      /* rd; rs: op rd, rs */
    F_MULX,                     /* rd, rd2; rdx, rs */
    F_SHX,                      /* rd; rs, rc */
    F_ANDN,                     /* rd; ra, rb */
    F_MOVI,                     /* rd; imm */
    F_LEA,                      /* rd; rb, imm */
    F_LEAX,                     /* rd; rb, ri, imm, aux the scale */
    F_LEAS,                     /* rd; ri, imm, aux the scale */
    F_LOAD,                     /* rd; rb, imm */
    F_LOADX,                    /* rd; rb, ri, imm */
    F_STORE,                    /* ; rs, rb, imm */
    F_STOREX,                   /* ; rs, rb, ri, imm */
    F_SETCC,                    /* rd; f, cc */
    F_CMOV,                     /* rd; rd, rs, f, cc */
    F_JMP,                      /* aux */
    F_JCC,                      /* ; f, cc, aux */
    F_JRCX,                     /* ; rcx, aux */
    F_RMEM,                     /* rd; rd, rb, imm: op rd, [rb + imm] */
    F_CMPM,                     /* f; ra, rb, imm: op ra, [rb + imm] */
    F_MULXM,                    /* rd, rd2; rdx, rb, imm */
    F_LEARIP,                   /* rd; aux */
    F_STRIDE,                   /* rd; rs, aux, imm */
    F_JMPR                      /* ; rs */
};

#define LD SLP_MOP_LOAD
#define FO (SLP_MOP_LOAD | SLP_MOP_FOLDED)
#define ST SLP_MOP_STORE
#define BR SLP_MOP_BRANCH
#define FL SLP_MOP_FLAGS
#define TI SLP_MOP_TIED
#define CL SLP_MOP_CLOBBER
#define CC SLP_MOP_CC
#define CA SLP_MOP_CARRY

const slp_mop_info_struct _slp_x86_mop_info[] = {
    { "add",   X86_ADD,   F_ALU,   1, 2, TI | CL },
    { "sub",   X86_SUB,   F_ALU,   1, 2, TI | CL },
    { "and",   X86_AND,   F_ALU,   1, 2, TI | CL },
    { "or",    X86_OR,    F_ALU,   1, 2, TI | CL },
    { "xor",   X86_XOR,   F_ALU,   1, 2, TI | CL },
    { "imul",  X86_IMUL,  F_RM,    1, 2, TI | CL },
    { "adds",  X86_ADD,   F_ALU,   2, 2, TI | FL },
    { "subs",  X86_SUB,   F_ALU,   2, 2, TI | FL },
    { "ands",  X86_AND,   F_ALU,   2, 2, TI | FL },
    { "adc",   X86_ADC,   F_ALU,   1, 3, TI | FL | CL | CA },
    { "sbb",   X86_SBB,   F_ALU,   1, 3, TI | FL | CL | CA },
    { "adcs",  X86_ADC,   F_ALU,   2, 3, TI | FL | CA },
    { "sbbs",  X86_SBB,   F_ALU,   2, 3, TI | FL | CA },
    { "adcx",  X86_ADCX,  F_RM,    2, 3, TI | FL | CA | SLP_MOP_ONLYCARRY },
    { "adox",  X86_ADOX,  F_RM,    2, 3, TI | FL | CA | SLP_MOP_ONLYOVER },
    { "cmp",   X86_CMP,   F_CMP,   1, 2, FL },
    { "test",  X86_TEST,  F_CMP,   1, 2, FL },
    { "addi",  X86_ADDI,  F_ALUI,  1, 1, TI | CL },
    { "subi",  X86_SUBI,  F_ALUI,  1, 1, TI | CL },
    { "andi",  X86_ANDI,  F_ALUI,  1, 1, TI | CL },
    { "ori",   X86_ORI,   F_ALUI,  1, 1, TI | CL },
    { "xori",  X86_XORI,  F_ALUI,  1, 1, TI | CL },
    { "addsi", X86_ADDI,  F_ALUI,  2, 1, TI | FL },
    { "subsi", X86_SUBI,  F_ALUI,  2, 1, TI | FL },
    { "cmpi",  X86_CMPI,  F_CMPI,  1, 1, FL },
    { "testi", X86_TESTI, F_CMPI,  1, 1, FL },
    { "bti",   X86_BTI,   F_BT,    1, 1, FL },
    { "clc",   0,         F_CLC,   1, 0, FL | SLP_MOP_ONLYCARRY },
    { "zero",  X86_OP(0, 0, 0x31, 0), F_ZERO, 2, 0, FL },
    { "imuli", 0,         F_IMULI, 1, 1, CL },
    { "shli",  X86_SHLI,  F_SHI,   1, 1, TI | CL },
    { "shri",  X86_SHRI,  F_SHI,   1, 1, TI | CL },
    { "sari",  X86_SARI,  F_SHI,   1, 1, TI | CL },
    { "shl",   X86_SHL_CL, F_SHCL, 1, 2, TI | CL },
    { "shr",   X86_SHR_CL, F_SHCL, 1, 2, TI | CL },
    { "sar",   X86_SAR_CL, F_SHCL, 1, 2, TI | CL },
    { "shldi", X86_SHLD,  F_SHD,   1, 2, TI | CL },
    { "shrdi", X86_SHRD,  F_SHD,   1, 2, TI | CL },
    { "neg",   X86_NEG,   F_UNARY, 1, 1, TI | CL },
    { "not",   X86_NOT,   F_UNARY, 1, 1, TI },
    { "negs",  X86_NEG,   F_UNARY, 2, 1, TI | FL },
    { "decs",  X86_DEC,   F_UNARY, 2, 1, TI | FL | SLP_MOP_KEEPCARRY },
    { "mul",   X86_MUL,   F_MUL,   2, 2, TI | CL },
    { "div",   X86_DIV,   F_DIV,   2, 3, TI | CL },
    { "idiv",  X86_IDIV,  F_DIV,   2, 3, TI | CL },
    { "cqo",   0,         F_CQO,   1, 1, 0 },
    { "lzcnt", X86_LZCNT, F_BIT,   1, 1, CL },
    { "tzcnt", X86_TZCNT, F_BIT,   1, 1, CL },
    { "bsr",   X86_BSR,   F_BIT,   1, 1, CL },
    { "mulx",  X86_MULX,  F_MULX,  2, 2, 0 },
    { "shlx",  X86_SHLX,  F_SHX,   1, 2, 0 },
    { "shrx",  X86_SHRX,  F_SHX,   1, 2, 0 },
    { "sarx",  X86_SARX,  F_SHX,   1, 2, 0 },
    { "andn",  X86_ANDN,  F_ANDN,  1, 2, CL },
    { "movi",  0,         F_MOVI,  1, 0, 0 },
    { "lea",   X86_LEA,   F_LEA,   1, 1, 0 },
    { "leax",  X86_LEA,   F_LEAX,  1, 2, 0 },
    { "leas",  X86_LEA,   F_LEAS,  1, 1, 0 },
    { "load",  X86_LOAD,  F_LOAD,  1, 1, LD },
    { "loadx", X86_LOAD,  F_LOADX, 1, 2, LD | SLP_MOP_INDEXED },
    { "store", X86_MOV,   F_STORE, 0, 2, ST },
    { "storex", X86_MOV,  F_STOREX, 0, 3, ST | SLP_MOP_INDEXED },
    { "setcc", 0,         F_SETCC, 1, 1, FL | CC },
    { "cmov",  0,         F_CMOV,  1, 3, TI | FL | CC },
    { "jmp",   0,         F_JMP,   0, 0, BR | SLP_MOP_JUMP },
    { "jcc",   0,         F_JCC,   0, 1, BR | FL | CC },
    { "jrcxnz", 0,        F_JRCX,  0, 1, BR },
    { "addm",  X86_ADD_RM, F_RMEM, 1, 2, TI | CL | FO },
    { "subm",  X86_SUB_RM, F_RMEM, 1, 2, TI | CL | FO },
    { "andm",  X86_AND_RM, F_RMEM, 1, 2, TI | CL | FO },
    { "orm",   X86_OR_RM,  F_RMEM, 1, 2, TI | CL | FO },
    { "xorm",  X86_XOR_RM, F_RMEM, 1, 2, TI | CL | FO },
    { "imulm", X86_IMUL,  F_RMEM,  1, 2, TI | CL | FO },
    { "addsm", X86_ADD_RM, F_RMEM, 2, 2, TI | FL | FO },
    { "subsm", X86_SUB_RM, F_RMEM, 2, 2, TI | FL | FO },
    { "adcm",  X86_ADC_RM, F_RMEM, 1, 3, TI | FL | CL | CA | FO },
    { "sbbm",  X86_SBB_RM, F_RMEM, 1, 3, TI | FL | CL | CA | FO },
    { "adcsm", X86_ADC_RM, F_RMEM, 2, 3, TI | FL | CA | FO },
    { "sbbsm", X86_SBB_RM, F_RMEM, 2, 3, TI | FL | CA | FO },
    { "adcxm", X86_ADCX,  F_RMEM,  2, 3, TI | FL | CA | SLP_MOP_ONLYCARRY | FO },
    { "adoxm", X86_ADOX,  F_RMEM,  2, 3, TI | FL | CA | SLP_MOP_ONLYOVER | FO },
    { "cmpm",  X86_CMP_RM, F_CMPM, 1, 2, FL | FO },
    { "mulxm", X86_MULX,  F_MULXM, 2, 2, FO },
    { "adci",  X86_ADCI,  F_ALUI,  1, 2, TI | FL | CL | CA },
    { "sbbi",  X86_SBBI,  F_ALUI,  1, 2, TI | FL | CL | CA },
    { "adcsi", X86_ADCI,  F_ALUI,  2, 2, TI | FL | CA },
    { "sbbsi", X86_SBBI,  F_ALUI,  2, 2, TI | FL | CA },
    { "learip", 0,        F_LEARIP, 1, 0, 0 },
    { "stride", 0,        F_STRIDE, 1, 1, CL },
    { "jmpr",  0,         F_JMPR,  0, 1, BR | SLP_MOP_JUMP },
};

#undef LD
#undef FO
#undef ST
#undef BR
#undef FL
#undef TI
#undef CL
#undef CC
#undef CA

/* (one entry per op) */
STATIC_ASSERT(sizeof(_slp_x86_mop_info) / sizeof(_slp_x86_mop_info[0])
              == X86M_END - SLP_MIR_TARGET);

unsigned
_slp_x86_no_flags(unsigned op)
{
    switch (op)
    {
        case X86M_ADDS: return X86M_ADD;
        case X86M_SUBS: return X86M_SUB;
        case X86M_ANDS: return X86M_AND;
        case X86M_ADCS: return X86M_ADC;
        case X86M_SBBS: return X86M_SBB;
        case X86M_ADDSI: return X86M_ADDI;
        case X86M_SUBSI: return X86M_SUBI;
        case X86M_NEGS: return X86M_NEG;
        case X86M_ADCSI: return X86M_ADCI;
        case X86M_SBBSI: return X86M_SBBI;
        case X86M_ADDSM: return X86M_ADDM;
        case X86M_SUBSM: return X86M_SUBM;
        case X86M_ADCSM: return X86M_ADCM;
        case X86M_SBBSM: return X86M_SBBM;
        default: return 0;
    }
}

unsigned
_slp_x86_narrow(const slp_mir_struct * m, unsigned op)
{
    if (!(m->features & SLP_X86_ADX))
        return 0;
    return (op == X86M_ADCS) ? X86M_ADCX : (op == X86M_ADCSM) ? X86M_ADCXM : 0;
}

/* The registers of the arguments, of the SysV ABI. */
static const uint8_t _args[6] = { X86_RDI, X86_RSI, X86_RDX, X86_RCX, X86_R8, X86_R9 };

unsigned
_slp_x86_arg_reg(slong k)
{
    FLINT_ASSERT(k >= 0 && k < 6);
    return _args[k];
}

/* (rax, rcx and rdx late, as isel pins them; rsp never) */
static const uint8_t _gpr[] = {
    X86_R8, X86_R9, X86_R10, X86_R11, X86_RSI, X86_RDI, X86_RCX, X86_RDX, X86_RAX,
    X86_RBX, X86_RBP, X86_R12, X86_R13, X86_R14, X86_R15
};

static const char * const _reg_name[16] = {
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"
};

static const char * const _cond_name[16] = {
    "o", "no", "b", "ae", "e", "ne", "be", "a",
    "s", "ns", "p", "np", "l", "ge", "le", "g"
};

/* bt g, 0 for b (CF = g); cmp g, 1 for ae and e; test g, g for ne; for
   o and no, g + 2^63 - 1 (OF = g) */
static uint32_t
_test(slp_mir_ptr m, uint32_t g, int cc)
{
    uint32_t f = _slp_mir_vreg(m, SLP_RC_FLAGS), o[4];

    m->vreg[f].cc = (uint8_t) cc;
    o[0] = f;
    o[1] = o[2] = g;
    switch (cc)
    {
        case X86_B: _slp_mir_add(m, X86M_BTI, 1, 1, o)->imm = 0; break;
        case X86_AE: case X86_E: _slp_mir_add(m, X86M_CMPI, 1, 1, o)->imm = 1; break;
        case X86_O: case X86_NO:
            o[0] = _slp_mir_vreg(m, SLP_RC_GPR);
            _slp_mir_add(m, X86M_MOVI, 1, 0, o)->imm = INT64_MAX;
            o[2] = o[0];
            o[0] = _slp_mir_vreg(m, SLP_RC_GPR);
            o[1] = g;
            _slp_mir_add(m, SLP_MIR_COPY, 1, 1, o);
            o[3] = o[2];
            o[2] = o[0];
            o[0] = _slp_mir_vreg(m, SLP_RC_GPR);
            o[1] = f;
            _slp_mir_add(m, X86M_ADDS, 2, 2, o);
            break;
        default:
            FLINT_ASSERT(cc == X86_NE);
            _slp_mir_add(m, X86M_TEST, 1, 2, o);
    }
    return f;
}

/* g = ~h + 2 = 1 - h, by not (on a copy, as it is tied) and lea */
static void
_negate(slp_mir_ptr m, uint32_t g, uint32_t h)
{
    uint32_t t = _slp_mir_vreg(m, SLP_RC_GPR), u = _slp_mir_vreg(m, SLP_RC_GPR), o[2];

    o[0] = t;
    o[1] = h;
    _slp_mir_add(m, SLP_MIR_COPY, 1, 1, o);
    o[0] = u;
    o[1] = t;
    _slp_mir_add(m, X86M_NOT, 1, 1, o);
    o[0] = g;
    o[1] = u;
    _slp_mir_add(m, X86M_LEA, 1, 1, o)->imm = 2;
}

/* two with ADX (in CF and OF), else one */
static int
_carries(const slp_target_struct * t)
{
    return (t != NULL && (t->features & SLP_X86_ADX)) ? 2 : 1;
}

/* eight, as such a loop ends by lea rcx, [cnt - 1]; jrcxz; jmp, which is
   slow (on Zen 4, mpn_addmul_1 takes 0.19 cycles a limb more with four
   copies than with eight, as GMP has) */
static int
_wide(const slp_target_struct * t)
{
    (void) t;
    return 8;
}

/* (two of the 15 registers left for the entry and what the estimate of
   _slp_unroll misses) */
static int
_enters(const slp_target_struct * t)
{
    (void) t;
    return 13;
}

static int
_constant(unsigned op)
{
    return op == X86M_MOVI;
}

/* (the others are tied, or write the flags, as andn) */
static int
_remake(unsigned op)
{
    return op == X86M_LEA || op == X86M_LEAX || op == X86M_LEAS
        || op == X86M_SHLX || op == X86M_SHRX || op == X86M_SARX;
}

const slp_backend_struct _slp_x86_backend = {
    _slp_x86_mop_info, X86M_END, _gpr, sizeof(_gpr), NULL, 0, _reg_name, _cond_name,
    X86M_SETCC, X86_NE, X86_B, X86_O, _slp_x86_no_flags, _slp_x86_narrow, _test, _negate,
    _carries, _wide, _enters, _slp_x86_isel, _slp_x86_fold, _slp_x86_peep, _slp_x86_folded,
    _constant, _remake, _slp_x86_emit, _slp_x86_boxed
};

/* Emission ******************************************************************/

/* The callee-saved registers, in the order they are pushed. */
static const uint8_t _saved[] = { X86_RBX, X86_RBP, X86_R12, X86_R13, X86_R14, X86_R15 };

/* xmm registers for copies through slots: a cycle broken, and a move from
   slot to slot */
#define _XMM_CYCLE 15
#define _XMM_MOVE 14

typedef struct
{
    slp_buf_ptr b;
    const slp_mir_struct * m;
    uint8_t save[6];            /* the callee-saved registers used */
    int nr_save;
    unsigned frame;             /* bytes of the slots, below the saved
                                   registers */
}
x86_emit_struct;

/* where the next instruction goes */
#define AT(b) ((b)->data + (b)->len)

/* Slot k. */
static x86_mem
_slot(const x86_emit_struct * e, slong k)
{
    FLINT_ASSERT(k >= 0 && k < e->m->nr_slot);
    return x86_addr(X86_RSP, X86_NOREG, 0, (int32_t) (8 * k));
}

/* The register of operand k of x, a GPR or flags. */
static unsigned
_reg(const x86_emit_struct * e, slp_mins_srcptr x, slong k)
{
    const slp_vreg_struct * v = e->m->vreg + e->m->opnd[x->opnd + k];

    FLINT_ASSERT(v->reg != SLP_NOREG);
    FLINT_ASSERT(v->cls != SLP_RC_GPR || (v->reg < 16 && v->reg != X86_RSP));
    return v->reg;
}

static void
_epilogue(x86_emit_struct * e)
{
    slp_buf_ptr b = e->b;
    int k;

    if (e->frame != 0)
        b->len += x86_ri(AT(b), X86_ADDI, X86_RSP, (int32_t) e->frame);
    for (k = e->nr_save - 1; k >= 0; k--)
        b->len += x86_pop(AT(b), e->save[k]);
    b->len += x86_ret(AT(b));
}

/* d = s, registers */
static void
_mov(slp_buf_ptr b, unsigned d, unsigned s)
{
    b->len += x86_rr(AT(b), X86_MOV, s, d);
}

/* Moves the returned words, in r0 and r1 (or -1), to rax and rdx. */
static void
_ret_moves(slp_buf_ptr b, int r0, int r1)
{
    if (r1 < 0)
    {
        if (r0 >= 0 && r0 != X86_RAX)
            _mov(b, X86_RAX, r0);
    }
    else if (r0 == X86_RDX && r1 == X86_RAX)
        b->len += x86_xchg(AT(b), X86_RAX, X86_RDX);
    else if (r1 == X86_RAX)
    {
        /* rax is read for rdx before it is written */
        _mov(b, X86_RDX, X86_RAX);
        _mov(b, X86_RAX, r0);
    }
    else
    {
        if (r0 != X86_RAX)
            _mov(b, X86_RAX, r0);
        if (r1 != X86_RDX)
            _mov(b, X86_RDX, r1);
    }
}

/* Sets register dst[k] to what src[k] holds, for all k at once, with each
 * cycle broken by xchg (which leaves the flags alone). */
static void
_parallel_copy(slp_buf_ptr b, uint32_t * dst, uint32_t * src, slong n)
{
    slp_move_struct mv[512];
    slong k, nr = _slp_pcopy_order(mv, dst, src, n, SLP_NONE);

    for (k = 0; k < nr; k++)
    {
        if (mv[k].swap)
            b->len += x86_xchg(AT(b), mv[k].dst, mv[k].src);
        else
            _mov(b, mv[k].dst, mv[k].src);
    }
}

/* A location of a copy: a register below 16, xmm15 (for breaking cycles)
 * as _LOC_C, or slot k as 32 + k. */
#define _LOC_C 16

static uint32_t
_loc(const x86_emit_struct * e, slp_mins_srcptr x, slong k)
{
    const slp_vreg_struct * v = e->m->vreg + e->m->opnd[x->opnd + k];

    if (v->spill != SLP_NONE)
        return 32 + v->spill;
    return _reg(e, x, k);
}

/* d = s, for locations; from slot to slot through xmm14 */
static void
_move(const x86_emit_struct * e, uint32_t d, uint32_t s)
{
    slp_buf_ptr b = e->b;

    FLINT_ASSERT(d != s);
    if (d < _LOC_C)
    {
        if (s < _LOC_C)
            _mov(b, d, s);
        else if (s == _LOC_C)
            b->len += x86_rr(AT(b), X86_MOVQ_RX, _XMM_CYCLE, d);
        else
            b->len += x86_rm(AT(b), X86_LOAD, d, _slot(e, s - 32));
    }
    else if (d == _LOC_C)
    {
        if (s < _LOC_C)
            b->len += x86_rr(AT(b), X86_MOVQ_XR, _XMM_CYCLE, s);
        else
            b->len += x86_rm(AT(b), X86_MOVQ_XM, _XMM_CYCLE, _slot(e, s - 32));
    }
    else
    {
        if (s < _LOC_C)
            b->len += x86_rm(AT(b), X86_MOV, s, _slot(e, d - 32));
        else if (s == _LOC_C)
            b->len += x86_rm(AT(b), X86_MOVQ_MX, _XMM_CYCLE, _slot(e, d - 32));
        else
        {
            b->len += x86_rm(AT(b), X86_MOVQ_XM, _XMM_MOVE, _slot(e, s - 32));
            b->len += x86_rm(AT(b), X86_MOVQ_MX, _XMM_MOVE, _slot(e, d - 32));
        }
    }
}

/* Whether the pair k of the copy x is of flags (to the flags: nothing to
 * do). */
static int
_is_flags(const x86_emit_struct * e, slp_mins_srcptr x, slong k)
{
    const slp_mir_struct * m = e->m;
    int f = (m->vreg[m->opnd[x->opnd + k]].cls == SLP_RC_FLAGS);

    FLINT_ASSERT(f == (m->vreg[m->opnd[x->opnd + x->nr_def + k]].cls == SLP_RC_FLAGS));
    return f;
}

/* Whether an operand of x is in a slot. */
static int
_has_slot(const x86_emit_struct * e, slp_mins_srcptr x)
{
    slong k;

    for (k = 0; k < x->nr_def + x->nr_use; k++)
        if (e->m->vreg[e->m->opnd[x->opnd + k]].spill != SLP_NONE)
            return 1;
    return 0;
}

/* A parallel copy whose operands may be in slots.  As _parallel_copy, but
 * a cycle is broken by saving the location of one move in xmm15, and
 * reading it from there; xmm15 is free again once that cycle is done,
 * before any other is broken. */
static void
_copy_mem(const x86_emit_struct * e, slp_mins_srcptr x)
{
    uint32_t dst[256], src[256];
    slp_move_struct mv[512];
    slong n = x->nr_use, i, k;

    FLINT_ASSERT(x->nr_def == n);
    _slp_buf_fit(e->b, 20 * (size_t) n + 64);

    for (i = k = 0; i < n; i++)
    {
        if (_is_flags(e, x, i))
            continue;
        dst[k] = _loc(e, x, i);
        src[k] = _loc(e, x, x->nr_def + i);
        k++;
    }

    n = _slp_pcopy_order(mv, dst, src, k, _LOC_C);
    for (k = 0; k < n; k++)
        _move(e, mv[k].dst, mv[k].src);
}

/* Pads the u stubs of the entry of a loop, whose first starts at label L
 * of m (its offset in label[]), the others at L + 1, ..., where the last
 * starts now (at the end of b), to one size S, by nops at their ends,
 * moving them (and the nr_fix branches to resolve, at fix_at, that are in
 * them), so that stub j is at L + j S; the stride at offset at of b (the
 * end of its imul) is set to -S. */
static void
_pad_stubs(slp_buf_ptr b, size_t * label, uint32_t L, slong u, size_t at,
        size_t * fix_at, slong nr_fix)
{
    size_t p0 = label[L], S = 0, end = b->len, z, q;
    slong j, k;

    for (j = 0; j + 1 < u; j++)
    {
        z = ((j + 2 < u) ? label[L + j + 1] : end) - label[L + j];
        S = FLINT_MAX(S, z);
    }
    FLINT_ASSERT(S <= INT32_MAX);

    _slp_buf_fit(b, p0 + (u - 1) * S - end + 64);
    for (k = 0; k < nr_fix; k++)
        for (j = 0; j + 1 < u; j++)
            if (fix_at[k] > label[L + j] && fix_at[k] <= ((j + 2 < u) ? label[L + j + 1] : end))
            {
                fix_at[k] += p0 + j * S - label[L + j];
                break;
            }
    for (j = u - 2; j >= 0; j--)
    {
        z = ((j + 2 < u) ? label[L + j + 1] : end) - label[L + j];
        q = p0 + j * S;
        memmove(b->data + q, b->data + label[L + j], z);
        x86_nops(b->data + q + z, (unsigned) (S - z));
    }
    for (j = 0; j < u; j++)
        label[L + j] = p0 + j * S;
    b->len = p0 + (u - 1) * S;
    _slp_set32(b, at - 4, (uint32_t) -(int32_t) S);
}

/* calm[ix]: 1 if instruction ix of m is in its first block (before any
 * label or branch) and no value in the flags is live across it (from the
 * first def of a vreg of flags to its last use), else 0: there a zero is
 * made by xor r, r, which the core renames (on Zen 4 and Golden Cove taking
 * no ALU, as mov r, 0 does) and is shorter, rather than mov r, 0. */
static char *
_calm(const slp_mir_struct * m, slp_arena_ptr a)
{
    slong n = m->nr_ins, ix, j, live = 0;
    slong * end = _slp_arena_alloc(a, FLINT_MAX(m->nr_vreg, 1) * sizeof(slong));
    slong * dies = _slp_arena_alloc(a, (n + 1) * sizeof(slong));
    char * calm = _slp_arena_alloc(a, FLINT_MAX(n, 1)), * seen;

    seen = _slp_arena_alloc(a, FLINT_MAX(m->nr_vreg, 1));
    dies[n] = 0;
    for (j = 0; j < m->nr_vreg; j++)
    {
        end[j] = -1;
        seen[j] = 0;
    }
    for (ix = 0; ix < n; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;

        calm[ix] = 0;
        dies[ix] = 0;
        for (j = x->nr_def; j < x->nr_def + x->nr_use; j++)
            end[m->opnd[x->opnd + j]] = ix;
    }

    for (ix = 0; ix < n; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;

        if (x->op == SLP_MIR_LABEL || (x->op >= SLP_MIR_TARGET
                && (_slp_mop_info(m, x->op)->flags & SLP_MOP_BRANCH)))
            break;
        live -= dies[ix];
        calm[ix] = (live == 0);
        for (j = 0; j < x->nr_def; j++)
        {
            uint32_t v = m->opnd[x->opnd + j];

            if (m->vreg[v].cls == SLP_RC_FLAGS && !seen[v] && end[v] > ix)
            {
                /* (live up to its last use, after which it dies) */
                seen[v] = 1;
                live++;
                dies[end[v] + 1]++;
            }
        }
    }
    return calm;
}

void
_slp_x86_emit(slp_buf_ptr b, const slp_mir_struct * m, slp_arena_ptr a)
{
    x86_emit_struct e;
    size_t * label, * fix_at, stride_at = 0;
    slong * fix_ins, nr_fix = 0, ix, k, stride_u = 0;
    uint32_t used = 0, stride_l = 0;
    char * calm;

    FLINT_ASSERT(m->arch == SLP_ARCH_X86_64);

    e.b = b;
    e.m = m;

    /* the callee-saved registers to save */
    for (k = 0; k < m->nr_vreg; k++)
        if (m->vreg[k].cls == SLP_RC_GPR && m->vreg[k].reg != SLP_NOREG)
            used |= UINT32_C(1) << m->vreg[k].reg;
    e.nr_save = 0;
    for (k = 0; k < (slong) sizeof(_saved); k++)
        if ((used >> _saved[k]) & 1)
            e.save[e.nr_save++] = _saved[k];
    e.frame = 8 * (unsigned) m->nr_slot;

    calm = _calm(m, a);
    label = _slp_arena_alloc(a, FLINT_MAX(m->nr_label, 1) * sizeof(size_t));
    fix_at = _slp_arena_alloc(a, FLINT_MAX(m->nr_ins, 1) * sizeof(size_t));
    fix_ins = _slp_arena_alloc(a, FLINT_MAX(m->nr_ins, 1) * sizeof(slong));
    for (k = 0; k < m->nr_label; k++)
        label[k] = SIZE_MAX;

    /* the prologue */
    _slp_buf_fit(b, 32);
    for (k = 0; k < e.nr_save; k++)
        b->len += x86_push(AT(b), e.save[k]);
    if (e.frame != 0)
        b->len += x86_ri(AT(b), X86_SUBI, X86_RSP, (int32_t) e.frame);

    for (ix = 0; ix < m->nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;
        const slp_mop_info_struct * info;
        uint8_t * s;

        /* the longest besides copies: return moves and an epilogue */
        _slp_buf_fit(b, 64);

        switch (x->op)
        {
            case SLP_MIR_ARG:
                /* arguments from 6 on were passed on the stack, above the
                   return address */
                if (x->imm < 6)
                    FLINT_ASSERT(_reg(&e, x, 0) == _args[x->imm]);
                else
                    b->len += x86_rm(AT(b), X86_LOAD, _reg(&e, x, 0),
                            x86_addr(X86_RSP, X86_NOREG, 0,
                                (int32_t) (e.frame + 8 * e.nr_save + 8 + 8 * (x->imm - 6))));
                continue;
            case SLP_MIR_RET:
                FLINT_ASSERT(x->nr_use <= 2);
                _ret_moves(b, (x->nr_use >= 1) ? (int) _reg(&e, x, 0) : -1,
                              (x->nr_use >= 2) ? (int) _reg(&e, x, 1) : -1);
                _epilogue(&e);
                continue;
            case SLP_MIR_LABEL:
                /* (the last stub of the entry of a loop) */
                if (stride_u != 0 && x->aux == stride_l + stride_u - 1)
                {
                    _pad_stubs(b, label, stride_l, stride_u, stride_at, fix_at, nr_fix);
                    stride_u = 0;
                }
                label[x->aux] = b->len;
                continue;
            case SLP_MIR_SPILL:
                b->len += x86_rm(AT(b), X86_MOV, _reg(&e, x, 0), _slot(&e, x->imm));
                continue;
            case SLP_MIR_RELOAD:
                b->len += x86_rm(AT(b), X86_LOAD, _reg(&e, x, 0), _slot(&e, x->imm));
                continue;
            case SLP_MIR_COPY:
                if (_has_slot(&e, x))
                {
                    _copy_mem(&e, x);
                    continue;
                }
            {
                uint32_t dst[256], src[256];
                slong n = 0;

                FLINT_ASSERT(x->nr_def == x->nr_use);
                _slp_buf_fit(b, 3 * (size_t) x->nr_def + 64);
                for (k = 0; k < x->nr_def; k++)
                    if (!_is_flags(&e, x, k))
                    {
                        dst[n] = _reg(&e, x, k);
                        src[n] = _reg(&e, x, x->nr_def + k);
                        n++;
                    }
#if FLINT_WANT_ASSERT
                {
                    uint32_t seen = 0;

                    for (k = 0; k < n; k++)
                    {
                        FLINT_ASSERT(!((seen >> dst[k]) & 1));
                        seen |= UINT32_C(1) << dst[k];
                    }
                }
#endif
                _parallel_copy(b, dst, src, n);
                continue;
            }
        }

        info = _slp_mop_info(m, x->op);
        FLINT_ASSERT(x->nr_def == info->nr_def && x->nr_use == info->nr_use);
        FLINT_ASSERT(!(info->flags & SLP_MOP_TIED) || _reg(&e, x, 0) == _reg(&e, x, x->nr_def));

        /* registers by position: D(k) the defs, U(k) the uses */
#define D(k) _reg(&e, x, (k))
#define U(k) _reg(&e, x, x->nr_def + (k))
#define IMM32 ((int32_t) x->imm)

        FLINT_ASSERT(info->fmt == F_MOVI || x->imm == IMM32);
        s = AT(b);

        switch (info->fmt)
        {
            case F_ALU:   b->len += x86_rr(s, info->base, U(1), D(0)); break;
            case F_RM:    b->len += x86_rr(s, info->base, D(0), U(1)); break;
            case F_CMP:   b->len += x86_rr(s, info->base, U(1), U(0)); break;
            case F_ALUI:  b->len += x86_ri(s, info->base, D(0), IMM32); break;
            case F_CMPI:  b->len += x86_ri(s, info->base, U(0), IMM32); break;
            case F_BT:    b->len += x86_ri8(s, info->base, U(0), (unsigned) x->imm); break;
            case F_CLC:   b->len += x86_clc(s); break;
            case F_ZERO:  b->len += x86_rr(s, info->base, D(0), D(0)); break;
            case F_IMULI: b->len += x86_imul_ri(s, D(0), U(0), IMM32); break;
            case F_SHI:   b->len += x86_ri8(s, info->base, D(0), (unsigned) x->imm); break;
            case F_SHCL:
                FLINT_ASSERT(U(1) == X86_RCX);
                b->len += x86_r(s, info->base, D(0));
                break;
            case F_SHD:   b->len += x86_rri8(s, info->base, D(0), U(1), (unsigned) x->imm); break;
            case F_UNARY: b->len += x86_r(s, info->base, D(0)); break;
            case F_MUL:
                FLINT_ASSERT(D(0) == X86_RAX && D(1) == X86_RDX);
                b->len += x86_r(s, info->base, U(1));
                break;
            case F_DIV:
                FLINT_ASSERT(D(0) == X86_RAX && D(1) == X86_RDX && U(1) == X86_RDX);
                b->len += x86_r(s, info->base, U(2));
                break;
            case F_CQO:
                FLINT_ASSERT(D(0) == X86_RDX && U(0) == X86_RAX);
                b->len += x86_cqo(s);
                break;
            case F_BIT:   b->len += x86_rr(s, info->base, D(0), U(0)); break;
            case F_MULX:
                FLINT_ASSERT(U(0) == X86_RDX && D(0) != D(1));
                b->len += x86_vex(s, info->base, D(0), D(1), U(1));
                break;
            case F_SHX:   b->len += x86_vex(s, info->base, D(0), U(1), U(0)); break;
            case F_ANDN:  b->len += x86_vex(s, info->base, D(0), U(0), U(1)); break;
            case F_MOVI:
                if (x->imm == 0 && calm[ix])
                    b->len += x86_rr(s, X86_OP(0, 0, 0x31, 0), D(0), D(0));
                else
                    b->len += x86_mov_ri(s, D(0), (uint64_t) x->imm);
                break;
            case F_LEA:
                b->len += x86_rm(s, info->base, D(0), x86_addr(U(0), X86_NOREG, 0, IMM32));
                break;
            case F_LEAX:
                b->len += x86_rm(s, info->base, D(0), x86_addr(U(0), U(1), x->aux, IMM32));
                break;
            case F_LEAS:
                b->len += x86_rm(s, info->base, D(0), x86_addr(X86_NOREG, U(0), x->aux, IMM32));
                break;
            case F_LOAD:
                b->len += x86_rm(s, info->base, D(0), x86_addr(U(0), X86_NOREG, 0, IMM32));
                break;
            case F_LOADX:
                b->len += x86_rm(s, info->base, D(0), x86_addr(U(0), U(1), 3, IMM32));
                break;
            case F_STORE:
                b->len += x86_rm(s, info->base, U(0), x86_addr(U(1), X86_NOREG, 0, IMM32));
                break;
            case F_STOREX:
                b->len += x86_rm(s, info->base, U(0), x86_addr(U(1), U(2), 3, IMM32));
                break;
            case F_SETCC:
                b->len += x86_setcc(s, (x86_cond_t) x->cc, D(0));
                b->len += x86_rr(AT(b), X86_MOVZX8, D(0), D(0));
                break;
            case F_CMOV:  b->len += x86_cmov(s, (x86_cond_t) x->cc, D(0), U(1)); break;
            case F_RMEM:
                b->len += x86_rm(s, info->base, D(0), x86_addr(U(1), X86_NOREG, 0, IMM32));
                break;
            case F_CMPM:
                b->len += x86_rm(s, info->base, U(0), x86_addr(U(1), X86_NOREG, 0, IMM32));
                break;
            case F_MULXM:
                FLINT_ASSERT(U(0) == X86_RDX && D(0) != D(1));
                b->len += x86_vex_m(s, info->base, D(0), D(1), x86_addr(U(1), X86_NOREG, 0, IMM32));
                break;
            case F_LEARIP:
                b->len += x86_lea_rip(s, D(0), 0);
                fix_at[nr_fix] = b->len;
                fix_ins[nr_fix++] = ix;
                break;
            case F_STRIDE:
                FLINT_ASSERT(stride_u == 0 && x->imm >= 2);
                b->len += x86_imul_ri32(s, D(0), U(0), 0);
                stride_at = b->len;
                stride_l = x->aux;
                stride_u = x->imm;
                break;
            case F_JMPR:  b->len += x86_jmp_r(s, U(0)); break;
            case F_JMP:
            case F_JCC:
            case F_JRCX:
                /* a branch, its offset set below (jrcxz over the jmp) */
                FLINT_ASSERT(info->fmt != F_JRCX || U(0) == X86_RCX);
                if (info->fmt == F_JRCX)
                    b->len += x86_jrcxz(s, 5);
                s = AT(b);
                b->len += (info->fmt == F_JCC) ? x86_jcc(s, (x86_cond_t) x->cc, 0) : x86_jmp(s, 0);
                fix_at[nr_fix] = b->len;
                fix_ins[nr_fix++] = ix;
                break;
            default:
                FLINT_UNREACHABLE;
        }

#undef D
#undef U
#undef IMM32
    }

    /* (offsets from the end of the branch, or lea, in its last four bytes) */
    FLINT_ASSERT(stride_u == 0);
    for (k = 0; k < nr_fix; k++)
    {
        slp_mins_srcptr x = m->ins + fix_ins[k];

        FLINT_ASSERT(label[x->aux] != SIZE_MAX);
        _slp_set32(b, fix_at[k] - 4, (uint32_t) ((int64_t) label[x->aux] - (int64_t) fix_at[k]));
    }
}

/* The boxed entry ***********************************************************/

/* The number of words p returns: those of its RETURN instructions, which
 * all have the same. */
static int
_nr_ret(const slp_t p)
{
    slong ix;

    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == SLP_OP_RETURN)
            return (p->ins[ix].in[0] != SLP_NONE) + (p->ins[ix].in[1] != SLP_NONE);

    return 0;
}

/* boxed(ret, args): keeps ret and args in rbx and r12, puts the arguments
 * where the native entry takes them (from 6 on in an area at rsp, aligned
 * to 16 at the call), calls it, and stores what it returns at ret.  A
 * CARRY argument is an int, taken as 1 if not 0, as by slp_run. */
size_t
_slp_x86_boxed(slp_buf_ptr b, const slp_t p, size_t entry)
{
    slong k, n = p->nr_args;
    /* (after the return address and two pushes, rsp is 8 mod 16) */
    int32_t stack = 8 * (int32_t) FLINT_MAX(n - 6, 0);
    int nr_ret = _nr_ret(p);
    size_t start;

    FLINT_ASSERT(n <= SLP_X86_MAX_ARGS);
    if (stack % 16 == 0)
        stack += 8;

    _slp_buf_fit(b, 64 + 48 * (size_t) n);
    start = b->len;

    b->len += x86_push(AT(b), X86_RBX);
    b->len += x86_push(AT(b), X86_R12);
    _mov(b, X86_RBX, X86_RDI);
    _mov(b, X86_R12, X86_RSI);
    b->len += x86_ri(AT(b), X86_SUBI, X86_RSP, stack);

    /* from the last argument down, so that those in registers are set
       last; those on the stack through rax */
    for (k = n - 1; k >= 0; k--)
    {
        slp_arg_srcptr g = p->args + k;
        unsigned r = (k < 6) ? _args[k] : X86_RAX;
        x86_mem at = x86_addr(X86_R12, X86_NOREG, 0, (int32_t) (8 * k));

        if (g->is_array)
            b->len += x86_rm(AT(b), X86_LOAD, r, at);
        else
        {
            b->len += x86_rm(AT(b), X86_LOAD, X86_R10, at);
            if (p->vals[g->idx].type == SLP_CARRY)
            {
                b->len += x86_rm(AT(b), X86_LOAD32, X86_R10, x86_addr(X86_R10, X86_NOREG, 0, 0));
                b->len += x86_rr(AT(b), X86_XOR, r, r);
                b->len += x86_rr(AT(b), X86_TEST, X86_R10, X86_R10);
                b->len += x86_setcc(AT(b), X86_NE, r);
            }
            else
                b->len += x86_rm(AT(b), X86_LOAD, r, x86_addr(X86_R10, X86_NOREG, 0, 0));
        }

        if (k >= 6)
            b->len += x86_rm(AT(b), X86_MOV, X86_RAX,
                    x86_addr(X86_RSP, X86_NOREG, 0, (int32_t) (8 * (k - 6))));
    }

    b->len += x86_call(AT(b), 0);
    _slp_set32(b, b->len - 4, (uint32_t) ((int64_t) entry - (int64_t) b->len));

    b->len += x86_ri(AT(b), X86_ADDI, X86_RSP, stack);
    if (nr_ret >= 1)
        b->len += x86_rm(AT(b), X86_MOV, X86_RAX, x86_addr(X86_RBX, X86_NOREG, 0, 0));
    if (nr_ret == 2)
        b->len += x86_rm(AT(b), X86_MOV, X86_RDX, x86_addr(X86_RBX, X86_NOREG, 0, 8));

    b->len += x86_pop(AT(b), X86_R12);
    b->len += x86_pop(AT(b), X86_RBX);
    b->len += x86_ret(AT(b));

    return start;
}

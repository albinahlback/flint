/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "jit.h"

/* Machine ops ***************************************************************/

/* How operands go into the word. */
enum
{
    F_RRRS,                     /* rd; rn, rm, imm the shift (flags def after rd) */
    F_CMP,                      /* f; rn, rm, into xzr */
    F_RRR,                      /* rd; rn, rm (flags use after) */
    F_MUL,                      /* rd; rn, rm, with ra = xzr */
    F_RRRR,                     /* rd; rn, rm, ra */
    F_RR,                       /* rd; rn */
    F_ADDI,                     /* rd; rn, imm */
    F_CMPI,                     /* f; rn, imm, into xzr */
    F_LOGI,                     /* rd; rn, imm a bitmask */
    F_MOVW,                     /* rd; imm = value | hw << 16 */
    F_LSLI, F_LSRI, F_ASRI,     /* rd; rn, imm the count */
    F_EXTR,                     /* rd; rn, rm, imm the lsb */
    F_UBFX,                     /* rd; rn, imm = lsb | bits << 8 */
    F_CSEL,                     /* rd; rn, rm, f, cc */
    F_CSET,                     /* rd; f, cc */
    F_LD,                       /* rt; rn, imm */
    F_LDX,                      /* rt; rn, rm */
    F_ST,                       /* ; rt, rn, imm */
    F_STX,                      /* ; rt, rn, rm */
    F_B,                        /* aux */
    F_BCOND,                    /* ; f, cc, aux */
    F_CB,                       /* ; rt, aux */
    F_NEG,                      /* rd; rm, with rn = xzr */
    F_CMPZ,                     /* f; rm, into xzr from xzr */
    F_CSELZ,                    /* rd; rn, f, cc, with rm = xzr */
    F_MOVI,                     /* rd; imm, with rn = xzr */
    F_LDP,                      /* rt, rt2; rn, imm */
    F_STP,                      /* ; rt, rt2, rn, imm */
    F_LDPOST,                   /* rn, rt; rn, imm */
    F_STPOST,                   /* rn; rn, rt, imm */
    F_LDPPOST,                  /* rn, rt, rt2; rn, imm */
    F_STPPOST,                  /* rn; rn, rt, rt2, imm */
    F_FCMP,                     /* f; dn, dm */
    F_FMOVI,                    /* dd; imm the imm8 */
    F_FZERO,                    /* dd */
    F_VTIED,                    /* vd; vd, vn, vm */
    F_VMOVI,                    /* vd; imm the imm8 */
    F_VDUP, F_VGET,             /* vd, or dd; vn, imm the lane */
    F_VINS,                     /* vd; vd, dn, imm the lane */
    F_VDUPX, F_VGETX,           /* vd; xn, and xd; vn, imm the lane */
    F_VINSX,                    /* vd; vd, xn, imm the lane */
    F_VSHI,                     /* vd; vn, imm the count */
    F_VSRI,                     /* vd; vd, vn, imm the count */
    F_VEXT                      /* vd; vn, vm, imm in bytes */
};

#define LD SLP_MOP_LOAD
#define ST SLP_MOP_STORE
#define BR SLP_MOP_BRANCH
#define FL SLP_MOP_FLAGS
#define CC SLP_MOP_CC
#define CA SLP_MOP_CARRY

const slp_mop_info_struct _slp_arm64_mop_info[] = {
    { "add",   A64_ADD,   F_RRRS, 1, 2, 0 },
    { "sub",   A64_SUB,   F_RRRS, 1, 2, 0 },
    { "and",   A64_AND,   F_RRRS, 1, 2, 0 },
    { "orr",   A64_ORR,   F_RRRS, 1, 2, 0 },
    { "eor",   A64_EOR,   F_RRRS, 1, 2, 0 },
    { "bic",   A64_BIC,   F_RRRS, 1, 2, 0 },
    { "orn",   A64_ORN,   F_RRRS, 1, 2, 0 },
    { "eon",   A64_EON,   F_RRRS, 1, 2, 0 },
    { "adds",  A64_ADDS,  F_RRRS, 2, 2, FL },
    { "subs",  A64_SUBS,  F_RRRS, 2, 2, FL },
    { "ands",  A64_ANDS,  F_RRRS, 2, 2, FL },
    { "cmp",   A64_SUBS,  F_CMP,  1, 2, FL },
    { "udiv",  A64_UDIV,  F_RRR,  1, 2, 0 },
    { "sdiv",  A64_SDIV,  F_RRR,  1, 2, 0 },
    { "lslv",  A64_LSLV,  F_RRR,  1, 2, 0 },
    { "lsrv",  A64_LSRV,  F_RRR,  1, 2, 0 },
    { "asrv",  A64_ASRV,  F_RRR,  1, 2, 0 },
    { "rorv",  A64_RORV,  F_RRR,  1, 2, 0 },
    { "umulh", A64_UMULH, F_RRR,  1, 2, 0 },
    { "smulh", A64_SMULH, F_RRR,  1, 2, 0 },
    { "mul",   A64_MADD,  F_MUL,  1, 2, 0 },
    { "adc",   A64_ADC,   F_RRR,  1, 3, FL | CA },
    { "sbc",   A64_SBC,   F_RRR,  1, 3, FL | CA },
    { "adcs",  A64_ADCS,  F_RRR,  2, 3, FL | CA },
    { "sbcs",  A64_SBCS,  F_RRR,  2, 3, FL | CA },
    { "madd",  A64_MADD,  F_RRRR, 1, 3, 0 },
    { "msub",  A64_MSUB,  F_RRRR, 1, 3, 0 },
    { "clz",   A64_CLZ,   F_RR,   1, 1, 0 },
    { "rbit",  A64_RBIT,  F_RR,   1, 1, 0 },
    { "ctz",   A64_CTZ,   F_RR,   1, 1, 0 },
    { "cnt",   A64_CNT,   F_RR,   1, 1, 0 },
    { "addi",  A64_ADDI,  F_ADDI, 1, 1, 0 },
    { "subi",  A64_SUBI,  F_ADDI, 1, 1, 0 },
    { "addsi", A64_ADDSI, F_ADDI, 2, 1, FL },
    { "subsi", A64_SUBSI, F_ADDI, 2, 1, FL },
    { "cmpi",  A64_SUBSI, F_CMPI, 1, 1, FL },
    { "andi",  A64_ANDI,  F_LOGI, 1, 1, 0 },
    { "orri",  A64_ORRI,  F_LOGI, 1, 1, 0 },
    { "eori",  A64_EORI,  F_LOGI, 1, 1, 0 },
    { "andsi", A64_ANDSI, F_LOGI, 2, 1, FL },
    { "movz",  A64_MOVZ,  F_MOVW, 1, 0, 0 },
    { "movn",  A64_MOVN,  F_MOVW, 1, 0, 0 },
    { "movk",  A64_MOVK,  F_MOVW, 1, 1, SLP_MOP_TIED },
    { "lsli",  A64_UBFM,  F_LSLI, 1, 1, 0 },
    { "lsri",  A64_UBFM,  F_LSRI, 1, 1, 0 },
    { "asri",  A64_SBFM,  F_ASRI, 1, 1, 0 },
    { "extr",  A64_EXTR,  F_EXTR, 1, 2, 0 },
    { "ubfx",  A64_UBFM,  F_UBFX, 1, 1, 0 },
    { "csel",  A64_CSEL,  F_CSEL, 1, 3, FL | CC },
    { "csinc", A64_CSINC, F_CSEL, 1, 3, FL | CC },
    { "csinv", A64_CSINV, F_CSEL, 1, 3, FL | CC },
    { "csneg", A64_CSNEG, F_CSEL, 1, 3, FL | CC },
    { "cset",  A64_CSINC, F_CSET, 1, 1, FL | CC },
    { "csetm", A64_CSINV, F_CSET, 1, 1, FL | CC },
    { "ldr",   A64_LDR,   F_LD,   1, 1, LD },
    { "ldrx",  A64_LDRR,  F_LDX,  1, 2, LD | SLP_MOP_INDEXED },
    { "str",   A64_STR,   F_ST,   0, 2, ST },
    { "strx",  A64_STRR,  F_STX,  0, 3, ST | SLP_MOP_INDEXED },
    { "b",     A64_B,     F_B,    0, 0, BR | SLP_MOP_JUMP },
    { "b.",    A64_BCOND, F_BCOND, 0, 1, BR | FL | CC },
    { "cbz",   A64_CBZ,   F_CB,   0, 1, BR },
    { "cbnz",  A64_CBNZ,  F_CB,   0, 1, BR },
    { "neg",   A64_SUB,   F_NEG,  1, 1, 0 },
    { "mvn",   A64_ORN,   F_NEG,  1, 1, 0 },
    { "cmpz",  A64_SUBS,  F_CMPZ, 1, 1, FL },
    { "cmnz",  A64_ADDS,  F_CMPZ, 1, 1, FL },
    { "cselz", A64_CSEL,  F_CSELZ, 1, 2, FL | CC },
    { "movi",  A64_ORRI,  F_MOVI, 1, 0, 0 },
    { "ldp",   A64_LDP,   F_LDP,  2, 1, LD | SLP_MOP_PAIR },
    { "stp",   A64_STP,   F_STP,  0, 3, ST | SLP_MOP_PAIR },
    { "ldrpost", A64_LDR_POST, F_LDPOST, 2, 1, LD | SLP_MOP_TIED },
    { "strpost", A64_STR_POST, F_STPOST, 1, 2, ST | SLP_MOP_TIED },
    { "ldppost", A64_LDP_POST, F_LDPPOST, 3, 1, LD | SLP_MOP_TIED | SLP_MOP_PAIR },
    { "stppost", A64_STP_POST, F_STPPOST, 1, 3, ST | SLP_MOP_TIED | SLP_MOP_PAIR },
    { "fadd",  A64_FADD,  F_RRR,  1, 2, 0 },
    { "fsub",  A64_FSUB,  F_RRR,  1, 2, 0 },
    { "fmul",  A64_FMUL,  F_RRR,  1, 2, 0 },
    { "fdiv",  A64_FDIV,  F_RRR,  1, 2, 0 },
    { "fmax",  A64_FMAX,  F_RRR,  1, 2, 0 },
    { "fmin",  A64_FMIN,  F_RRR,  1, 2, 0 },
    { "fmadd", A64_FMADD, F_RRRR, 1, 3, 0 },
    { "fmsub", A64_FMSUB, F_RRRR, 1, 3, 0 },
    { "fnmadd", A64_FNMADD, F_RRRR, 1, 3, 0 },
    { "fnmsub", A64_FNMSUB, F_RRRR, 1, 3, 0 },
    { "fmov",  A64_FMOV,  F_RR,   1, 1, 0 },
    { "fabs",  A64_FABS,  F_RR,   1, 1, 0 },
    { "fneg",  A64_FNEG,  F_RR,   1, 1, 0 },
    { "fsqrt", A64_FSQRT, F_RR,   1, 1, 0 },
    { "frintn", A64_FRINTN, F_RR, 1, 1, 0 },
    { "frintp", A64_FRINTP, F_RR, 1, 1, 0 },
    { "frintm", A64_FRINTM, F_RR, 1, 1, 0 },
    { "ucvtf", A64_UCVTF, F_RR,   1, 1, 0 },
    { "fcvtzu", A64_FCVTZU, F_RR, 1, 1, 0 },
    { "scvtf", A64_SCVTF, F_RR,   1, 1, 0 },
    { "fcvtzs", A64_FCVTZS, F_RR, 1, 1, 0 },
    { "fmovdx", A64_FMOV_DX, F_RR, 1, 1, 0 },
    { "fmovxd", A64_FMOV_XD, F_RR, 1, 1, 0 },
    { "fcmp",  A64_FCMP,  F_FCMP, 1, 2, FL },
    { "fcsel", A64_FCSEL, F_CSEL, 1, 3, FL | CC },
    { "fmovi", A64_FMOVI, F_FMOVI, 1, 0, 0 },
    { "fadd.2d", A64_VFADD, F_RRR, 1, 2, 0 },
    { "fsub.2d", A64_VFSUB, F_RRR, 1, 2, 0 },
    { "fmul.2d", A64_VFMUL, F_RRR, 1, 2, 0 },
    { "fdiv.2d", A64_VFDIV, F_RRR, 1, 2, 0 },
    { "fmax.2d", A64_VFMAX, F_RRR, 1, 2, 0 },
    { "fmin.2d", A64_VFMIN, F_RRR, 1, 2, 0 },
    { "fmla.2d", A64_VFMLA, F_VTIED, 1, 3, SLP_MOP_TIED },
    { "fmls.2d", A64_VFMLS, F_VTIED, 1, 3, SLP_MOP_TIED },
    { "fabs.2d", A64_VFABS, F_RR, 1, 1, 0 },
    { "fneg.2d", A64_VFNEG, F_RR, 1, 1, 0 },
    { "fsqrt.2d", A64_VFSQRT, F_RR, 1, 1, 0 },
    { "frintn.2d", A64_VFRINTN, F_RR, 1, 1, 0 },
    { "frintp.2d", A64_VFRINTP, F_RR, 1, 1, 0 },
    { "frintm.2d", A64_VFRINTM, F_RR, 1, 1, 0 },
    { "ucvtf.2d", A64_VUCVTF, F_RR, 1, 1, 0 },
    { "fcvtzu.2d", A64_VFCVTZU, F_RR, 1, 1, 0 },
    { "fmovi.2d", 0,       F_VMOVI, 1, 0, 0 },
    { "dup.2d", 0,         F_VDUP, 1, 1, 0 },
    { "get.2d", 0,         F_VGET, 1, 1, 0 },
    { "ins.2d", 0,         F_VINS, 1, 2, SLP_MOP_TIED },
    { "fcmeq.2d", A64_VFCMEQ, F_RRR, 1, 2, 0 },
    { "fcmge.2d", A64_VFCMGE, F_RRR, 1, 2, 0 },
    { "fcmgt.2d", A64_VFCMGT, F_RRR, 1, 2, 0 },
    { "dupx.2d", 0,        F_VDUPX, 1, 1, 0 },
    { "getx.2d", 0,        F_VGETX, 1, 1, 0 },
    { "insx.2d", 0,        F_VINSX, 1, 2, SLP_MOP_TIED },
    { "fzero", A64_MOVI0, F_FZERO, 1, 0, 0 },
    { "cntb",  A64_CNT_8B, F_RR,  1, 1, 0 },
    { "addvb", A64_ADDV_8B, F_RR, 1, 1, 0 },
    { "and.16b", A64_VAND, F_RRR, 1, 2, 0 },
    { "orr.16b", A64_VORR, F_RRR, 1, 2, 0 },
    { "eor.16b", A64_VEOR, F_RRR, 1, 2, 0 },
    { "not.16b", A64_VNOT, F_RR, 1, 1, 0 },
    { "bsl.16b", A64_VBSL, F_VTIED, 1, 3, SLP_MOP_TIED },
    { "add.4s", A64_VADD,  F_RRR, 1, 2, 0 },
    { "sub.4s", A64_VSUB,  F_RRR, 1, 2, 0 },
    { "mul.4s", A64_VMUL,  F_RRR, 1, 2, 0 },
    { "umull.2d", A64_VUMULL, F_RRR, 1, 2, 0 },
    { "umull2.2d", A64_VUMULL2, F_RRR, 1, 2, 0 },
    { "uzp1.4s", A64_VUZP1, F_RRR, 1, 2, 0 },
    { "uzp2.4s", A64_VUZP2, F_RRR, 1, 2, 0 },
    { "mla.4s", A64_VMLA,  F_VTIED, 1, 3, SLP_MOP_TIED },
    { "umax.4s", A64_VUMAX, F_RRR, 1, 2, 0 },
    { "umin.4s", A64_VUMIN, F_RRR, 1, 2, 0 },
    { "cmeq.4s", A64_VCMEQ, F_RRR, 1, 2, 0 },
    { "cmhi.4s", A64_VCMHI, F_RRR, 1, 2, 0 },
    { "cmhs.4s", A64_VCMHS, F_RRR, 1, 2, 0 },
    { "ushl.4s", A64_VUSHL, F_RRR, 1, 2, 0 },
    { "neg.4s", A64_VNEG,  F_RR,  1, 1, 0 },
    { "rev32.8h", A64_VREV32, F_RR, 1, 1, 0 },
    { "rev64.4s", A64_VREV64, F_RR, 1, 1, 0 },
    { "ext.16b", A64_VEXT, F_VEXT, 1, 2, 0 },
    { "shl.4s", A64_VSHL,  F_VSHI, 1, 1, 0 },
    { "ushr.4s", A64_VUSHR, F_VSHI, 1, 1, 0 },
    { "sri.4s", A64_VSRI,  F_VSRI, 1, 2, SLP_MOP_TIED },
    { "uxtl.8h", A64_VUXTL_8B, F_RR, 1, 1, 0 },
    { "uxtl.4s", A64_VUXTL_4H, F_RR, 1, 1, 0 },
    { "xtn.8b", A64_VXTN_8H, F_RR, 1, 1, 0 },
    { "xtn.4h", A64_VXTN_4S, F_RR, 1, 1, 0 },
    { "umull.4s", A64_VUMULL_4H, F_RRR, 1, 2, 0 },
    { "umlal.4s", A64_VUMLAL_4H, F_VTIED, 1, 3, SLP_MOP_TIED },
};

#undef LD
#undef ST
#undef BR
#undef FL
#undef CC
#undef CA

/* (one entry per op) */
STATIC_ASSERT(sizeof(_slp_arm64_mop_info) / sizeof(_slp_arm64_mop_info[0])
              == A64M_END - SLP_MIR_TARGET);

unsigned
_slp_arm64_no_flags(unsigned op)
{
    switch (op)
    {
        case A64M_ADDS: return A64M_ADD;
        case A64M_SUBS: return A64M_SUB;
        case A64M_ANDS: return A64M_AND;
        case A64M_ADCS: return A64M_ADC;
        case A64M_SBCS: return A64M_SBC;
        case A64M_ADDSI: return A64M_ADDI;
        case A64M_SUBSI: return A64M_SUBI;
        case A64M_ANDSI: return A64M_ANDI;
        default: return 0;
    }
}

/* (x0 to x17 first, as the caller saves them) */
static const uint8_t _gpr[] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 30
};

/* (d0 to d7 and d16 to d29 first, as the caller saves them; d30 and d31
   are for copies, see _copy_mem) */
static const uint8_t _fpr[] = {
    32, 33, 34, 35, 36, 37, 38, 39, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57,
    58, 59, 60, 61, 40, 41, 42, 43, 44, 45, 46, 47
};

static const char * const _reg_name[64] = {
    "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10",
    "x11", "x12", "x13", "x14", "x15", "x16", "x17", "x18", "x19", "x20",
    "x21", "x22", "x23", "x24", "x25", "x26", "x27", "x28", "x29", "x30",
    "xzr",
    "d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8", "d9", "d10",
    "d11", "d12", "d13", "d14", "d15", "d16", "d17", "d18", "d19", "d20",
    "d21", "d22", "d23", "d24", "d25", "d26", "d27", "d28", "d29", "d30",
    "d31"
};

static const char * const _cond_name[16] = {
    "eq", "ne", "hs", "lo", "mi", "pl", "vs", "vc",
    "hi", "ls", "ge", "lt", "gt", "le", "al", "nv"
};

static uint32_t
_test(slp_mir_ptr m, uint32_t g, int cc)
{
    uint32_t f = _slp_mir_vreg(m, SLP_RC_FLAGS), o[2];
    int64_t imm;
    unsigned op = _slp_a64_test(cc, &imm);

    m->vreg[f].cc = (uint8_t) cc;
    o[0] = f;
    o[1] = g;
    _slp_mir_add(m, op, 1, 1, o)->imm = imm;
    return f;
}

static void
_negate(slp_mir_ptr m, uint32_t g, uint32_t h)
{
    uint32_t o[2];

    o[0] = g;
    o[1] = h;
    _slp_mir_add(m, A64M_EORI, 1, 1, o)->imm = 1;
}

/* one, in C */
static int
_carries(const slp_target_struct * t)
{
    (void) t;
    return 1;
}

/* (never asked: one carry is kept in the flags) */
static int
_wide(const slp_target_struct * t)
{
    (void) t;
    return 4;
}

/* none (its rest loop is cheap: see unroll.c) */
static int
_enters(const slp_target_struct * t)
{
    (void) t;
    return 0;
}

/* two doubles or limbs of 64 bits, or four floats or limbs of 32 bits; shifts by a
   scalar (there are no products of 64 bits) */
static int
_lanes(const slp_target_struct * t, int fl, int limb, slp_op_t op)
{
    (void) t;

    if (limb == 32 || limb == 64)
        switch (op)
        {
            case SLP_OP_MUL: case SLP_OP_MULLO: case SLP_OP_SQR: case SLP_OP_FMA:
            case SLP_OP_MULHI: case SLP_OP_MULFULL:
                return (limb == 32) ? 4 : 1;
            case SLP_OP_BROADCAST:
            case SLP_OP_ADD: case SLP_OP_SUB: case SLP_OP_NEG:
            case SLP_OP_ADC: case SLP_OP_SBB:
            case SLP_OP_MUL_2EXP: case SLP_OP_DIV_2EXP: case SLP_OP_ROTL: case SLP_OP_ROTR:
            case SLP_OP_MIN: case SLP_OP_MAX:
            case SLP_OP_SEL: case SLP_OP_EQ: case SLP_OP_NE: case SLP_OP_LT: case SLP_OP_LE:
            case SLP_OP_NOT: case SLP_OP_AND: case SLP_OP_OR: case SLP_OP_XOR: case SLP_OP_ANY:
            case SLP_OP_PERM:
                return 128 / limb;
            default:
                return 1;
        }
    if (fl == 0)
        return 1;
    switch (op)
    {
        case SLP_OP_BROADCAST:
        case SLP_OP_ADD: case SLP_OP_SUB: case SLP_OP_MUL: case SLP_OP_SQR:
        case SLP_OP_FMA: case SLP_OP_DIV: case SLP_OP_INV:
        case SLP_OP_MIN: case SLP_OP_MAX: case SLP_OP_NEG: case SLP_OP_ABS:
        case SLP_OP_SQRT: case SLP_OP_ROUND: case SLP_OP_FLOOR: case SLP_OP_CEIL:
        case SLP_OP_FROM_WORD: case SLP_OP_TO_WORD:
        case SLP_OP_SEL: case SLP_OP_EQ: case SLP_OP_NE: case SLP_OP_LT: case SLP_OP_LE:
        case SLP_OP_NOT: case SLP_OP_AND: case SLP_OP_OR: case SLP_OP_XOR: case SLP_OP_ANY:
        case SLP_OP_PERM:
            return 128 / fl;
        default:
            return 1;
    }
}

/* Of the Apple M4 (its performance cores), measured by short loops of one
 * instruction, or of two kinds, to see which units they share; scalars and
 * vectors take the same.  One unit both loads and stores.  The window is that
 * of the floating-point schedulers rather than all there may be in flight,
 * and an if costs what one on random data was measured to, at least.  The end
 * of an inner loop was mispredicted from 40 iterations on, at first now and
 * then, and always from about 60.  Chains of 3 to 8 products mod n overlapped as if
 * 170 instructions on words were in flight at once.  Loops of products of words
 * took 1.3 times as long by loads that move on their pointers as by offsets.  Loops of
 * m products of words and n - m additions, none waiting for another, took n / 8 + 0.07 m
 * cycles (n = 33 to 49, m = 8 to 16), as if a product took 1.55 cycles of the eight
 * units.  (Used
 * for all of arm64, until there are tables of others, or measurements at run
 * time.) */
#define M4_INT     0x00ff
#define M4_FLAGS   0x000f     /* flags, csel */
#define M4_MUL     0x0070
#define M4_DIV     0x0080
#define M4_FP      0x0f00
#define M4_FMOV    0x0c00     /* to a general register, fcmp */
#define M4_FDIV    0x0800     /* and square roots */
#define M4_LOAD    0x7000     /* and moves from general registers */
#define M4_STORE   0xc000

static const slp_op_cost_struct _m4_cost[SLP_OP_COUNT][3] = {
    [SLP_OP_LOAD] = { { 1, 1, 4, M4_LOAD }, { 1, 1, 4, M4_LOAD }, { 1, 1, 4, M4_LOAD } },
    [SLP_OP_STORE] = { { 1, 1, 1, M4_STORE }, { 1, 1, 1, M4_STORE }, { 1, 1, 1, M4_STORE } },
    [SLP_OP_MUL] = { { 1, 1, 3, M4_MUL }, { 1, 1, 3, M4_FP }, { 1, 1, 3, M4_FP } },
    [SLP_OP_SQR] = { { 1, 1, 3, M4_MUL }, { 1, 1, 3, M4_FP }, { 1, 1, 3, M4_FP } },
    [SLP_OP_FMA] = { { 1, 1, 3, M4_MUL }, { 1, 1, 3, M4_FP }, { 1, 1, 3, M4_FP } },
    [SLP_OP_MULLO] = { { 1, 1, 3, M4_MUL }, { 0 }, { 0 } },
    [SLP_OP_MULHI] = { { 1, 1, 3, M4_MUL }, { 0 }, { 0 } },
    [SLP_OP_MULFULL] = { { 2, 2, 3, M4_MUL }, { 0 }, { 0 } },
    [SLP_OP_ADC] = { { 1, 1, 1, M4_FLAGS }, { 0 }, { 0 } },
    [SLP_OP_SBB] = { { 1, 1, 1, M4_FLAGS }, { 0 }, { 0 } },
    [SLP_OP_SEL] = { { 1, 1, 1, M4_FLAGS }, { 0 }, { 0 } },
    /* (a compare and a csel) */
    [SLP_OP_MIN] = { { 2, 2, 2, M4_FLAGS }, { 0 }, { 0 } },
    [SLP_OP_MAX] = { { 2, 2, 2, M4_FLAGS }, { 0 }, { 0 } },
    [SLP_OP_EQ] = { { 1, 1, 1, M4_FLAGS }, { 0 }, { 0 } },
    [SLP_OP_NE] = { { 1, 1, 1, M4_FLAGS }, { 0 }, { 0 } },
    [SLP_OP_LT] = { { 1, 1, 1, M4_FLAGS }, { 0 }, { 0 } },
    [SLP_OP_LE] = { { 1, 1, 1, M4_FLAGS }, { 0 }, { 0 } },
    [SLP_OP_ROUND] = { { 0 }, { 1, 1, 3, M4_FP }, { 1, 1, 3, M4_FP } },
    [SLP_OP_FLOOR] = { { 0 }, { 1, 1, 3, M4_FP }, { 1, 1, 3, M4_FP } },
    [SLP_OP_CEIL] = { { 0 }, { 1, 1, 3, M4_FP }, { 1, 1, 3, M4_FP } },
    [SLP_OP_FROM_WORD] = { { 0 }, { 0 }, { 1, 1, 3, M4_FP } },
    [SLP_OP_TO_WORD] = { { 0 }, { 0 }, { 1, 1, 3, M4_FP } },
    [SLP_OP_DIV] = { { 1, 2, 7, M4_DIV }, { 1, 1, 8, M4_FDIV }, { 1, 1, 10, M4_FDIV } },
    [SLP_OP_INV] = { { 1, 2, 7, M4_DIV }, { 1, 1, 8, M4_FDIV }, { 1, 1, 10, M4_FDIV } },
    [SLP_OP_REM] = { { 2, 2, 10, M4_DIV }, { 0 }, { 0 } },
    [SLP_OP_DIVREM] = { { 2, 2, 10, M4_DIV }, { 0 }, { 0 } },
    /* (three products among them; without those for the quotient, which the arithmetic of
       Z/nZ does not use) */
    [SLP_OP_UDIVREM_2BY1] = { { 11, 8, 13, M4_INT, M4_MUL, 3 }, { 0 }, { 0 } },
    [SLP_OP_SQRT] = { { 0 }, { 1, 2, 10, M4_FDIV }, { 1, 2, 13, M4_FDIV } },
    /* by several instructions, on both sides */
    [SLP_OP_MUL_2EXP] = { { 0 }, { 8, 4, 10, M4_FP }, { 8, 4, 10, M4_FP } },
    [SLP_OP_DIV_2EXP] = { { 0 }, { 8, 4, 10, M4_FP }, { 8, 4, 10, M4_FP } },
    /* to or from the general registers (fcvtzs takes two of M4_FP) */
    [SLP_OP_SET_Z64] = { { 0 }, { 1, 1, 8, M4_FP, M4_LOAD, 1 }, { 1, 1, 8, M4_FP, M4_LOAD, 1 } },
    [SLP_OP_SET_BITS] = { { 0 }, { 1, 1, 5, M4_LOAD }, { 1, 1, 5, M4_LOAD } },
    [SLP_OP_GET_Z64] = { { 1, 2, 8, M4_FP }, { 0 }, { 0 } },
    [SLP_OP_GET_BITS] = { { 1, 1, 5, M4_FMOV }, { 0 }, { 0 } },
};

/* Vectors of limbs of 32 bits (those of floats cost what floats do). */
static const slp_op_cost_struct _m4_vcost[SLP_OP_COUNT][3] = {
    [SLP_OP_LOAD] = { { 1, 1, 4, M4_LOAD } },
    [SLP_OP_STORE] = { { 1, 1, 1, M4_STORE } },
    [SLP_OP_MOVE] = { { 1, 1, 2, M4_FP } },
    [SLP_OP_ADD] = { { 1, 1, 2, M4_FP } },
    [SLP_OP_SUB] = { { 1, 1, 2, M4_FP } },
    [SLP_OP_NEG] = { { 1, 1, 2, M4_FP } },
    [SLP_OP_MUL] = { { 1, 1, 3, M4_FP } },
    [SLP_OP_MULLO] = { { 1, 1, 3, M4_FP } },
    [SLP_OP_ADC] = { { 5, 5, 4, M4_FP } },
    [SLP_OP_SBB] = { { 5, 5, 4, M4_FP } },
    [SLP_OP_MULHI] = { { 3, 3, 5, M4_FP } },
    [SLP_OP_MULFULL] = { { 4, 4, 5, M4_FP } },
    [SLP_OP_SQR] = { { 1, 1, 3, M4_FP } },
    [SLP_OP_FMA] = { { 1, 1, 3, M4_FP } },
    [SLP_OP_MUL_2EXP] = { { 1, 1, 2, M4_FP } },
    [SLP_OP_DIV_2EXP] = { { 1, 1, 2, M4_FP } },
    /* (by a constant; by 16 it is one) */
    [SLP_OP_ROTL] = { { 2, 2, 4, M4_FP } },
    [SLP_OP_ROTR] = { { 2, 2, 4, M4_FP } },
    [SLP_OP_MIN] = { { 1, 1, 2, M4_FP } },
    [SLP_OP_MAX] = { { 1, 1, 2, M4_FP } },
    [SLP_OP_SEL] = { { 1, 1, 2, M4_FP } },
    [SLP_OP_EQ] = { { 1, 1, 2, M4_FP } },
    [SLP_OP_NE] = { { 1, 1, 2, M4_FP } },
    [SLP_OP_LT] = { { 1, 1, 2, M4_FP } },
    [SLP_OP_LE] = { { 1, 1, 2, M4_FP } },
    [SLP_OP_NOT] = { { 1, 1, 2, M4_FP } },
    [SLP_OP_AND] = { { 1, 1, 2, M4_FP } },
    [SLP_OP_OR] = { { 1, 1, 2, M4_FP } },
    [SLP_OP_XOR] = { { 1, 1, 2, M4_FP } },
    [SLP_OP_PERM] = { { 1, 1, 2, M4_FP } },
    /* to and from the general registers (n of dup or ins and m additions of vectors
       take (n + m) / 4 cycles, and n of them alone n / 3; fmov takes no unit of M4_FP) */
    [SLP_OP_BROADCAST] = { { 1, 1, 6, M4_LOAD, M4_FP, 1 } },
    [SLP_OP_INSERT] = { { 1, 1, 6, M4_LOAD, M4_FP, 1 } },
    [SLP_OP_EXTRACT] = { { 1, 1, 6, M4_FMOV } },
    [SLP_OP_ANY] = { { 4, 2, 8, M4_FMOV } },
};

/* Of limbs of 64 bits, what differs: by a compare and a bsl. */
static const slp_op_cost_struct _m4_vcost64[SLP_OP_COUNT] = {
    [SLP_OP_MIN] = { 2, 2, 4, M4_FP },
    [SLP_OP_MAX] = { 2, 2, 4, M4_FP },
};

/* Of vectors of limbs from and to elements of 16 bits, and of 8: with one ushll
 * or xtn, and with two. */
static const slp_op_cost_struct _m4_narrow[4][2] = {
    { { 2, 1, 6, M4_FP }, { 3, 2, 7, M4_FP } },
    { { 2, 1, 1, M4_STORE }, { 3, 2, 1, M4_FP } }
};

#define MIB 1048576.0

static const slp_machine_struct *
_machine(const slp_target_struct * t)
{
    static const slp_machine_struct m4 = {
        10, 31, 28, 2, { 24, 40 }, 2, 40, 300, 170, 1,
        { { 1, 1, 1, M4_INT }, { 1, 1, 2, M4_FP }, { 1, 1, 2, M4_FP } },
        _m4_cost, _m4_vcost, 0, 0, { { 0 }, { 0 } }, _m4_narrow, 1,
        /* (hardly slower than the caches) */
        { { 16 * MIB, 28, 28 } }, _m4_vcost64, 0, { 0 }, 0.55,
        /* (sums as those for x86-64, see there, which were estimated well for n = 64
           without this only as long as each copy of a loop had an end of its own) */
        .enter = 4
    };

    (void) t;
    return &m4;
}

static int
_constant(unsigned op)
{
    return op == A64M_MOVZ || op == A64M_MOVN || op == A64M_MOVI
        || op == A64M_FMOVI || op == A64M_VFMOVI || op == A64M_FZERO;
}

/* (not the multiplies and divides, which take longer than a reload) */
static int
_remake(unsigned op)
{
    switch (op)
    {
        case A64M_ADD: case A64M_SUB: case A64M_AND: case A64M_ORR: case A64M_EOR:
        case A64M_BIC: case A64M_ORN: case A64M_EON:
        case A64M_LSLV: case A64M_LSRV: case A64M_ASRV: case A64M_RORV:
        case A64M_CLZ: case A64M_RBIT: case A64M_CTZ: case A64M_CNT:
        case A64M_ADDI: case A64M_SUBI: case A64M_ANDI: case A64M_ORRI: case A64M_EORI:
        case A64M_LSLI: case A64M_LSRI: case A64M_ASRI: case A64M_EXTR: case A64M_UBFX:
        case A64M_NEG: case A64M_MVN:
            return 1;
        default:
            return 0;
    }
}

const slp_backend_struct _slp_arm64_backend = {
    _slp_arm64_mop_info, A64M_END, _gpr, sizeof(_gpr), _fpr, sizeof(_fpr), sizeof(_fpr), 0, _reg_name, _cond_name,
    A64M_CSET, A64_NE, A64_HS, -1, _slp_arm64_no_flags, NULL, _test, _negate,
    _carries, _wide, _enters, _lanes, _machine, NULL, _slp_arm64_isel, NULL, NULL, NULL, _constant, _remake,
    _slp_arm64_emit, _slp_arm64_boxed
};

/* Emission ******************************************************************/

/* The callee-saved registers, in the order they are saved: the general
 * ones, then d8 to d15 (of which the callee saves the low 64 bits). */
static const uint8_t _saved[] = { 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 30,
                                  40, 41, 42, 43, 44, 45, 46, 47 };

typedef struct
{
    slp_buf_ptr b;
    const slp_mir_struct * m;
    uint8_t save[19];           /* the callee-saved registers used */
    int nr_save;
    int slot0;                  /* the slots start at this word of the frame,
                                   an even one if some are of 16 bytes */
    int far;                    /* the word of the frame that keeps x16 or x17
                                   while it addresses a slot (see _slot_far),
                                   or -1 if all are in reach */
    int out;                    /* words for the functions called, below the
                                   saved registers (even) */
    unsigned frame;             /* bytes below the incoming sp: those, the saved
                                   registers, then the slots */
}
a64_emit_struct;

/* The offset from sp of slot k. */
static unsigned
_slot(const a64_emit_struct * e, slong k)
{
    FLINT_ASSERT(k >= 0 && k < e->m->nr_slot + e->m->nr_out);
    /* (a word for the functions called: see _slp_share_slots) */
    if (k >= e->m->nr_slot)
        return 8 * (unsigned) (k - e->m->nr_slot);
    return 8 * (unsigned) (e->slot0 + k);
}

/* ldr rt, [sp, #off], for off a multiple of 8 below 2^24: past what one
 * load reaches, through rt, as rt = sp + (off rounded down to 4096). */
static void
_ldr_sp(slp_buf_ptr b, unsigned rt, unsigned off)
{
    FLINT_ASSERT(off % 8 == 0 && off < (1u << 24) && rt != A64_SP);
    if (off < 32768)
        _slp_put32(b, a64_ldst(A64_LDR, rt, A64_SP, off));
    else
    {
        _slp_put32(b, a64_addsub_imm(A64_ADDI, rt, A64_SP, off >> 12, 1));
        _slp_put32(b, a64_ldst(A64_LDR, rt, rt, off & 0xfff));
    }
}

/* sp -= frame, or sp += frame.  Going down, one word in each 4096 bytes is
 * stored to, in order, so that a stack that is too small ends in its guard
 * page, not past it.  (No argument is in x16.) */
static void
_sp_adjust(slp_buf_ptr b, unsigned frame, int down)
{
    uint32_t op = down ? A64_SUBI : A64_ADDI;

    FLINT_ASSERT(frame < (1u << 24));
    if (down && frame >> 12)
    {
        _slp_put32(b, a64_mov_imm(A64_MOVZ, 16, frame >> 12, 0));
        _slp_put32(b, a64_addsub_imm(A64_SUBI, A64_SP, A64_SP, 1, 1));
        _slp_put32(b, a64_ldst(A64_STR, A64_ZR, A64_SP, 0));
        _slp_put32(b, a64_addsub_imm(A64_SUBI, 16, 16, 1, 0));
        _slp_put32(b, a64_cb(A64_CBNZ, 16, -12));
        frame &= 0xfff;
    }
    if (frame >> 12)
        _slp_put32(b, a64_addsub_imm(op, A64_SP, A64_SP, frame >> 12, 1));
    if (frame & 0xfff)
        _slp_put32(b, a64_addsub_imm(op, A64_SP, A64_SP, frame & 0xfff, 0));
}

/* The register of operand k of x: a GPR (below 32), an FPR (from
 * SLP_FPR0) or flags. */
static unsigned
_reg(const a64_emit_struct * e, slp_mins_srcptr x, slong k)
{
    const slp_vreg_struct * v = e->m->vreg + e->m->opnd[x->opnd + k];

    FLINT_ASSERT(v->reg != SLP_NOREG);
    FLINT_ASSERT(v->cls != SLP_RC_GPR || (v->reg < 31 && v->reg != 18 && v->reg != 29)
                 || (v->reg == A64_ZR && (v->flags & SLP_VREG_ZERO)));
    FLINT_ASSERT(v->cls != SLP_RC_FPR || (v->reg >= SLP_FPR0 && v->reg < SLP_FPR0 + 30));
    return v->reg;
}

/* Whether register r is an FPR. */
#define _IS_F(r) ((r) >= SLP_FPR0 && (r) < SLP_FPR0 + 32)

/* The form of the load or store word w (of x registers, with its offset
 * in units of the size moved) for 32 bits if single (w registers), and for
 * SIMD&FP registers if r is an FPR (d, or s if single). */
static uint32_t
_ldst_form(uint32_t w, unsigned r, int single)
{
    int pair = ((w & 0x3a000000) == 0x28000000);

    /* (size 11 to 10; a pair: opc 10 to 00) */
    if (single)
        w &= pair ? ~UINT32_C(0x80000000) : ~UINT32_C(0x40000000);
    if (!_IS_F(r))
        return w;
    /* (a pair of d: opc 10 to 01) */
    if (pair && !single)
        return (w & ~UINT32_C(0xc0000000)) | UINT32_C(0x44000000);
    return w | UINT32_C(1) << 26;
}

#define _ldst_d(w, r) _ldst_form(w, r, 0)

/* The same w for q registers. */
static uint32_t
_ldst_q(uint32_t w)
{
    if ((w & 0x3a000000) == 0x28000000)
        return w | UINT32_C(1) << 26;
    return (w & ~UINT32_C(0xc0000000)) | UINT32_C(1) << 26 | UINT32_C(1) << 23;
}

/* Stores (or loads) the callee-saved registers. */
static void
_save(a64_emit_struct * e, int load)
{
    slp_buf_ptr b = e->b;
    int k;

    for (k = 0; k < e->nr_save; )
    {
        unsigned r = e->save[k];

        if (k + 1 < e->nr_save && _IS_F(e->save[k + 1]) == _IS_F(r))
        {
            _slp_put32(b, _ldst_d(a64_ldst_pair(load ? A64_LDP : A64_STP, r & 31,
                        e->save[k + 1] & 31, A64_SP, 8 * k), r));
            k += 2;
        }
        else
        {
            _slp_put32(b, _ldst_d(a64_ldst(load ? A64_LDR : A64_STR, r & 31, A64_SP, 8 * k), r));
            k += 1;
        }
    }
}

/* (the words for the functions called are below what sp is while registers are
 * saved, to be in reach) */
static void
_prologue(a64_emit_struct * e)
{
    _sp_adjust(e->b, e->frame - 8 * e->out, 1);
    _save(e, 0);
    if (e->out != 0)
        _sp_adjust(e->b, 8 * e->out, 1);
}

static void
_epilogue(a64_emit_struct * e)
{
    if (e->out != 0)
        _sp_adjust(e->b, 8 * e->out, 0);
    _save(e, 1);
    _sp_adjust(e->b, e->frame - 8 * e->out, 0);
    _slp_put32(e->b, a64_ret());
}

/* As _sp_adjust down, for a function, in whose arguments x16 may be. */
static void
_func_prologue(a64_emit_struct * e)
{
    unsigned frame = e->frame;

    FLINT_ASSERT(frame < 32768);
    for (; frame >= 4096; frame -= 4096)
    {
        _slp_put32(e->b, a64_addsub_imm(A64_SUBI, A64_SP, A64_SP, 1, 1));
        _slp_put32(e->b, a64_ldst(A64_STR, A64_ZR, A64_SP, 0));
    }
    if (frame != 0)
        _slp_put32(e->b, a64_addsub_imm(A64_SUBI, A64_SP, A64_SP, frame, 0));
}

/* rd = rn, for both GPRs or both FPRs (then 16 bytes, if wide) */
static uint32_t
_mov(unsigned d, unsigned n, int wide)
{
    if (wide && _IS_F(d))
        return a64_vmov(d & 31, n & 31);
    return _IS_F(d) ? a64_rr(A64_FMOV, d & 31, n & 31) : a64_mov(d, n);
}

/* Moves the returned values, in r0 and r1 (or -1), to x0 and x1 (or to d0
 * and d1, if they are FPRs; both are of one class).  Only they are live,
 * so x16 (d31) is free for a swap. */
static void
_ret_moves(slp_buf_ptr b, int r0, int r1)
{
    unsigned z = (r0 >= 0 && _IS_F(r0)) ? SLP_FPR0 : 0, t = z ? SLP_FPR0 + 31 : 16;

    FLINT_ASSERT(r1 < 0 || _IS_F(r1) == (z != 0));
    if (r1 < 0)
    {
        if (r0 >= 0 && (unsigned) r0 != z)
            _slp_put32(b, _mov(z, r0, 0));
    }
    else if ((unsigned) r0 == z + 1 && (unsigned) r1 == z)
    {
        _slp_put32(b, _mov(t, z, 0));
        _slp_put32(b, _mov(z, z + 1, 0));
        _slp_put32(b, _mov(z + 1, t, 0));
    }
    else if ((unsigned) r1 == z)
    {
        /* r0 is read for r1 before it is written */
        _slp_put32(b, _mov(z + 1, z, 0));
        if ((unsigned) r0 != z)
            _slp_put32(b, _mov(z, r0, 0));
    }
    else
    {
        if ((unsigned) r0 != z)
            _slp_put32(b, _mov(z, r0, 0));
        if ((unsigned) r1 != z + 1)
            _slp_put32(b, _mov(z + 1, r1, 0));
    }
}

/* Sets register dst[k] to what src[k] holds, for all k at once, with each
 * cycle broken by swapping two registers with three EORs (which leave the
 * flags alone), or if it is longer than LONG, by d30, in fewer instructions. */
#define LONG 4
static void
_parallel_copy(slp_buf_ptr b, uint32_t * dst, uint32_t * src, slong n)
{
    slp_move_struct mv[512];
    slong k, nr = _slp_pcopy_order(mv, dst, src, n, SLP_FPR0 + 30, LONG);

    for (k = 0; k < nr; k++)
    {
        unsigned d = mv[k].dst, r = mv[k].src;

        if (_IS_F(d))
            _slp_put32(b, a64_rr(A64_FMOV_DX, d & 31, r));
        else if (_IS_F(r))
            _slp_put32(b, a64_rr(A64_FMOV_XD, d, r & 31));
        else if (!mv[k].swap)
            _slp_put32(b, a64_mov(d, r));
        else
        {
            _slp_put32(b, a64_rrrs(A64_EOR, d, d, r, A64_LSL, 0));
            _slp_put32(b, a64_rrrs(A64_EOR, r, r, d, A64_LSL, 0));
            _slp_put32(b, a64_rrrs(A64_EOR, d, d, r, A64_LSL, 0));
        }
    }
}

/* A location of a copy: a register (a GPR below 31, an FPR from
 * SLP_FPR0, d30 among them as _LOC_C for breaking cycles), or slot k as
 * 64 + k, with _LOC_W if it is of 16 bytes (the two of k and k + 1). */
#define _LOC_C (SLP_FPR0 + 30)
#define _LOC_S 64
#define _LOC_W (UINT32_C(1) << 24)

static uint32_t
_loc(const a64_emit_struct * e, slp_mins_srcptr x, slong k)
{
    const slp_vreg_struct * v = e->m->vreg + e->m->opnd[x->opnd + k];

    if (v->spill != SLP_NONE)
        return (_LOC_S + v->spill) | ((v->flags & SLP_VREG_WIDE) ? _LOC_W : 0);
    return _reg(e, x, k);
}

/* Loads (or stores) register r, a GPR or an FPR, from (to) slot k, or if q
 * 16 bytes of an FPR from (to) slots k and k + 1.  Past what an offset
 * reaches, the slot is addressed by a register: that loaded, if it is a GPR,
 * or x16 (or x17, to store x16), kept in the frame meanwhile, as all may hold
 * values. */
static void
_slot_ldst(const a64_emit_struct * e, int load, unsigned r, slong k, int q)
{
    slp_buf_ptr b = e->b;
    unsigned off = _slot(e, k), n = A64_SP, t = (load && !_IS_F(r)) ? r : (r == 16) ? 17 : 16;
    int far = (off >= 4096 * (q ? 16 : 8));

    _slp_buf_fit(b, 4 * 4);
    if (far)
    {
        FLINT_ASSERT(e->far >= 0);
        if (t != r)
            _slp_put32(b, a64_ldst(A64_STR, t, A64_SP, 8 * e->far));
        _slp_put32(b, a64_addsub_imm(A64_ADDI, t, A64_SP, off >> 12, 1));
        n = t;
        off &= 0xfff;
    }
    if (q)
        _slp_put32(b, a64_ldst_q(load ? A64_LDRQ : A64_STRQ, r & 31, n, off));
    else
        _slp_put32(b, _ldst_d(a64_ldst(load ? A64_LDR : A64_STR, r & 31, n, off), r));
    if (far && t != r)
        _slp_put32(b, a64_ldst(A64_LDR, t, A64_SP, 8 * e->far));
}

/* d = s, for locations; from slot to slot through d31.  Between a slot and
 * a register or another slot, what is moved is of the size of the slot;
 * from an FPR to another, 16 bytes if wide. */
static void
_move(const a64_emit_struct * e, uint32_t d, uint32_t s, int wide)
{
    slp_buf_ptr b = e->b;

    FLINT_ASSERT(d != s);
    if ((d | s) & _LOC_W)
    {
        unsigned f = (s < _LOC_S) ? s : (d < _LOC_S) ? d : SLP_FPR0 + 31;

        FLINT_ASSERT(_IS_F(f));
        FLINT_ASSERT(s < _LOC_S || d < _LOC_S || (d & s & _LOC_W));
        if (s >= _LOC_S)
            _slot_ldst(e, 1, f, (slong) (s & ~_LOC_W) - _LOC_S, 1);
        if (d >= _LOC_S)
            _slot_ldst(e, 0, f, (slong) (d & ~_LOC_W) - _LOC_S, 1);
    }
    else if (s >= _LOC_S && d >= _LOC_S)
    {
        _slot_ldst(e, 1, SLP_FPR0 + 31, s - _LOC_S, 0);
        _slot_ldst(e, 0, SLP_FPR0 + 31, d - _LOC_S, 0);
    }
    else if (s >= _LOC_S)
        _slot_ldst(e, 1, d, s - _LOC_S, 0);
    else if (d >= _LOC_S)
        _slot_ldst(e, 0, s, d - _LOC_S, 0);
    else if (_IS_F(d) == _IS_F(s))
        _slp_put32(b, _mov(d, s, wide));
    else if (_IS_F(d))
        _slp_put32(b, a64_rr(A64_FMOV_DX, d & 31, s));
    else
        _slp_put32(b, a64_rr(A64_FMOV_XD, d, s & 31));
}

/* Whether the pair k of the copy x is of flags (to the flags: nothing to
 * do). */
static int
_is_flags(const a64_emit_struct * e, slp_mins_srcptr x, slong k)
{
    const slp_mir_struct * m = e->m;
    int f = (m->vreg[m->opnd[x->opnd + k]].cls == SLP_RC_FLAGS);

    FLINT_ASSERT(f == (m->vreg[m->opnd[x->opnd + x->nr_def + k]].cls == SLP_RC_FLAGS));
    return f;
}

/* Whether operand k of x is of 16 bytes. */
static int
_is_wide(const a64_emit_struct * e, slp_mins_srcptr x, slong k)
{
    return (e->m->vreg[e->m->opnd[x->opnd + k]].flags & SLP_VREG_WIDE) != 0;
}

/* Whether an operand of the copy x is in a slot or an FPR. */
static int
_has_slot(const a64_emit_struct * e, slp_mins_srcptr x)
{
    slong k;

    for (k = 0; k < x->nr_def + x->nr_use; k++)
    {
        const slp_vreg_struct * v = e->m->vreg + e->m->opnd[x->opnd + k];

        if (v->spill != SLP_NONE || v->cls == SLP_RC_FPR)
            return 1;
    }
    return 0;
}

/* A parallel copy whose operands may be in slots or FPRs.  As _parallel_copy, but
 * a cycle is broken by saving the location of one move in d30, and
 * reading it from there; d30 is free again once that cycle is done,
 * before any other is broken.  Moves from slot to slot go through d31.
 * (d30 and d31 are caller-saved, and not given to values.) */
static void
_copy_mem(const a64_emit_struct * e, slp_mins_srcptr x)
{
    uint32_t dst[256], src[256];
    slp_move_struct mv[512];
    slong n = x->nr_use, i, k;
    int wide = 0;

    FLINT_ASSERT(x->nr_def == n);
    for (i = k = 0; i < n; i++)
    {
        if (_is_flags(e, x, i))
            continue;
        dst[k] = _loc(e, x, i);
        src[k] = _loc(e, x, x->nr_def + i);
        k++;
        /* (a register may hold one of 8 bytes, and get one of 16) */
        FLINT_ASSERT(_is_wide(e, x, i) == _is_wide(e, x, x->nr_def + i));
        wide |= _is_wide(e, x, i);
    }

    n = _slp_pcopy_order(mv, dst, src, k, _LOC_C, 0);
    for (k = 0; k < n; k++)
    {
        _slp_buf_fit(e->b, 4);
        _move(e, mv[k].dst, mv[k].src, wide);
    }
}

/* rd = rn +- imm, with imm below 2^24 as the op says */
static uint32_t
_addi(uint32_t op, unsigned rd, unsigned rn, int64_t imm)
{
    FLINT_ASSERT(imm >= 0 && (imm < 4096 || (imm % 4096 == 0 && imm < (1 << 24))));
    return (imm < 4096) ? a64_addsub_imm(op, rd, rn, imm, 0)
                        : a64_addsub_imm(op, rd, rn, imm / 4096, 1);
}

/* ldr or str rt, [rn + off], of sz bytes (8, or fewer to be made so by
 * _ldst_form or a64_ldst_size) */
static uint32_t
_ldst(uint32_t scaled, uint32_t unscaled, unsigned rt, unsigned rn, int64_t off, int sz)
{
    if (off >= 0 && off % sz == 0 && off < 4096 * sz)
        return a64_rr(scaled, rt, rn) | (uint32_t) (off / sz) << 10;
    return a64_ldst_unscaled(unscaled, rt, rn, off);
}

/* ldp or stp rt, rt2 with [rn + off], of sz bytes each (as _ldst) */
static uint32_t
_pair(uint32_t op, unsigned rt, unsigned rt2, unsigned rn, int64_t off, int sz)
{
    FLINT_ASSERT(off % sz == 0 && off >= -64 * sz && off < 64 * sz);
    return a64_rr(op, rt, rn) | a64_reg(rt2) << 10 | ((uint32_t) (off / sz) & 0x7f) << 15;
}

#if FLINT_WANT_ASSERT
/* Whether op has a 32-bit form that the emitter makes (for width 32). */
static int
_w_form(unsigned op)
{
    switch (op)
    {
        case A64M_ADD: case A64M_SUB: case A64M_ADDS: case A64M_SUBS: case A64M_CMP:
        case A64M_LSLV: case A64M_LSRV: case A64M_RORV: case A64M_MUL:
        case A64M_ADC: case A64M_SBC: case A64M_ADCS: case A64M_SBCS:
        case A64M_MADD: case A64M_MSUB: case A64M_CLZ: case A64M_RBIT: case A64M_CTZ:
        case A64M_ADDI: case A64M_SUBI: case A64M_ADDSI: case A64M_SUBSI: case A64M_CMPI:
        case A64M_LSLI: case A64M_LSRI: case A64M_EXTR: case A64M_NEG: case A64M_MVN:
            return 1;
        default:
            return 0;
    }
}
#endif

#if FLINT_WANT_ASSERT
/* Whether op, on the words of vectors, has a form for lanes of 64 bits. */
static int
_d_form(unsigned op)
{
    switch (op)
    {
        case A64M_VADD: case A64M_VSUB: case A64M_VCMEQ: case A64M_VCMHI: case A64M_VCMHS:
        case A64M_VUSHL: case A64M_VNEG: case A64M_VSHL: case A64M_VUSHR: case A64M_VSRI:
            return 1;
        default:
            return 0;
    }
}
#endif

/* The word of the branch x at offset at, to offset to. */
static uint32_t
_branch(const a64_emit_struct * e, slp_mins_srcptr x, size_t at, size_t to)
{
    int64_t off = (int64_t) to - (int64_t) at;

    switch (x->op)
    {
        case A64M_B: return a64_b(A64_B, off);
        case A64M_BCOND: return a64_bcond((a64_cond_t) x->cc, off);
        case A64M_CBZ: return a64_cb(A64_CBZ, _reg(e, x, 0), off);
        default: return a64_cb(A64_CBNZ, _reg(e, x, 0), off);
    }
}

void
_slp_arm64_emit(slp_buf_ptr b, const slp_mir_struct * m, slp_arena_ptr a)
{
    a64_emit_struct e;
    size_t * label;
    slong * fix_at, * fix_ins, nr_fix = 0, ix, k;
    uint64_t used = 0;

    FLINT_ASSERT(m->arch == SLP_ARCH_ARM64);
    FLINT_ASSERT(b->len % 4 == 0);

    e.b = b;
    e.m = m;

    /* the callee-saved registers to save */
    for (k = 0; k < m->nr_vreg; k++)
        if (m->vreg[k].cls != SLP_RC_FLAGS && m->vreg[k].reg != SLP_NOREG
                && !(m->vreg[k].flags & SLP_VREG_ZERO))
            used |= UINT64_C(1) << m->vreg[k].reg;
    e.nr_save = 0;
    for (k = 0; k < (slong) sizeof(_saved); k++)
        if ((used >> _saved[k]) & 1)
            e.save[e.nr_save++] = _saved[k];
    /* (a function saves none) */
    if (m->self != NULL)
        e.nr_save = 0;
    e.out = (int) (m->nr_out + (m->nr_out & 1));
    e.slot0 = e.out + e.nr_save;
    e.far = -1;
    if (8 * (e.slot0 + 2 + m->nr_slot) > 32768)
        e.far = e.slot0++;
    if (e.slot0 % 2 != 0)
        for (k = 0; k < m->nr_vreg; k++)
            if (m->vreg[k].spill != SLP_NONE && (m->vreg[k].flags & SLP_VREG_WIDE))
            {
                e.slot0++;
                break;
            }
    e.frame = 16 * ((e.slot0 + m->nr_slot + 1) / 2);

    label = _slp_arena_alloc(a, FLINT_MAX(m->nr_label, 1) * sizeof(size_t));
    fix_at = _slp_arena_alloc(a, FLINT_MAX(m->nr_ins, 1) * sizeof(slong));
    fix_ins = _slp_arena_alloc(a, FLINT_MAX(m->nr_ins, 1) * sizeof(slong));
    for (k = 0; k < m->nr_label; k++)
        label[k] = SIZE_MAX;

    /* the prologue */
    _slp_buf_fit(b, 4 * 32);

    if (m->self != NULL)
        _func_prologue(&e);
    else
        _prologue(&e);

    for (ix = 0; ix < m->nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;
        const slp_mop_info_struct * info;
        int sz = _SLP_MINS_SIZE(x);
        uint32_t w;

        /* the longest besides copies: return moves and an epilogue */
        _slp_buf_fit(b, 4 * 24);

        switch (x->op)
        {
            case SLP_MIR_ARG:
                /* in a register (imm, or that given, in a function), or
                   passed on the stack (in its word imm - 64), to a GPR */
                if (_slp_is_param(m, x))
                    ;
                else if (x->imm < 64)
                    FLINT_ASSERT(_reg(&e, x, 0) == (unsigned) x->imm);
                else
                    _ldr_sp(b, _reg(&e, x, 0), e.frame + 8 * (x->imm - 64));
                continue;
            case SLP_MIR_RET:
                if (m->self != NULL)
                {
                    _sp_adjust(b, e.frame, 0);
                    _slp_put32(b, a64_br(A64_RET, _reg(&e, x, 0)));
                    continue;
                }
                FLINT_ASSERT(x->nr_use <= 2);
                _ret_moves(b, (x->nr_use >= 1) ? (int) _reg(&e, x, 0) : -1,
                              (x->nr_use >= 2) ? (int) _reg(&e, x, 1) : -1);
                _epilogue(&e);
                continue;
            case SLP_MIR_LABEL:
                label[x->aux] = b->len;
                continue;
            case SLP_MIR_SPILL:
                k = _reg(&e, x, 0);
                _slot_ldst(&e, 0, k, x->imm, _is_wide(&e, x, 0));
                continue;
            case SLP_MIR_RELOAD:
                k = _reg(&e, x, 0);
                _slot_ldst(&e, 1, k, x->imm, _is_wide(&e, x, 0));
                continue;
            case SLP_MIR_CALL:
                fix_at[nr_fix] = b->len;
                fix_ins[nr_fix++] = ix;
                _slp_put32(b, A64_NOP);
                continue;
            case SLP_MIR_OUT_STORE:
            case SLP_MIR_OUT_LOAD:
                _slp_put32(b, a64_ldst(x->op == SLP_MIR_OUT_LOAD ? A64_LDR : A64_STR,
                            _reg(&e, x, 0), A64_SP, 8 * x->imm));
                continue;
            case SLP_MIR_IN_STORE:
                _slp_put32(b, a64_ldst(A64_STR, _reg(&e, x, 0), A64_SP, e.frame + 8 * x->imm));
                continue;
            case SLP_MIR_IN_LOAD:
            {
                const slp_vreg_struct * v = m->vreg + m->opnd[x->opnd];
                unsigned r = (v->spill != SLP_NONE) ? SLP_FPR0 + 31 : _reg(&e, x, 0);

                _slp_put32(b, _ldst_d(a64_ldst(A64_LDR, r & 31, A64_SP, e.frame + 8 * x->imm), r));
                if (v->spill != SLP_NONE)
                    _slot_ldst(&e, 0, r, v->spill, 0);
                continue;
            }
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
                _slp_buf_fit(b, 4 * (3 * (size_t) x->nr_def + 12));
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

        /* registers by position: d the first def, u the uses (an FPR by its
           number in its file) */
#define D (_reg(&e, x, 0) & 31)
#define U(k) (_reg(&e, x, x->nr_def + (k)) & 31)

        switch (info->fmt)
        {
            case F_RRRS: w = a64_rrrs(info->base, D, U(0), U(1), (a64_shift_t) (x->imm >> 8), x->imm & 0xff); break;
            case F_CMP:  w = a64_rrr(info->base, A64_ZR, U(0), U(1)); break;
            case F_RRR:  w = a64_rrr(info->base, D, U(0), U(1)); break;
            case F_MUL:  w = a64_rrrr(info->base, D, U(0), U(1), A64_ZR); break;
            case F_RRRR: w = a64_rrrr(info->base, D, U(0), U(1), U(2)); break;
            case F_RR:   w = a64_rr(info->base, D, U(0)); break;
            case F_ADDI: w = _addi(info->base, D, U(0), x->imm); break;
            case F_CMPI: w = _addi(info->base, A64_ZR, U(0), x->imm); break;
            case F_LOGI: w = a64_logical_imm(info->base, D, U(0), (uint64_t) x->imm); break;
            case F_MOVW:
                FLINT_ASSERT(!(info->flags & SLP_MOP_TIED) || D == U(0));
                w = a64_mov_imm(info->base, D, x->imm & 0xffff, (x->imm >> 16) & 3);
                break;
            case F_LSLI: w = (x->width == 32) ? a64_lsl_w(D, U(0), x->imm) : a64_lsl(D, U(0), x->imm); break;
            case F_LSRI: w = (x->width == 32) ? a64_lsr_w(D, U(0), x->imm) : a64_lsr(D, U(0), x->imm); break;
            case F_ASRI: w = a64_asr(D, U(0), x->imm); break;
            case F_UBFX:
                FLINT_ASSERT((x->imm & 0xff) + (x->imm >> 8) <= 64 && (x->imm >> 8) >= 1);
                w = a64_bfm(A64_UBFM, D, U(0), x->imm & 0xff, (x->imm & 0xff) + (x->imm >> 8) - 1);
                break;
            case F_EXTR: w = (x->width == 32) ? a64_extr_w(D, U(0), U(1), x->imm) : a64_extr(D, U(0), U(1), x->imm); break;
            case F_CSEL: w = a64_csel(info->base, D, U(0), U(1), (a64_cond_t) x->cc); break;
            case F_FCMP: w = a64_rrr(info->base, 0, U(0), U(1)); break;
            case F_FMOVI: w = a64_fmov_imm(D, (int) x->imm); break;
            case F_FZERO: w = info->base | D; break;
            case F_VTIED:
                FLINT_ASSERT(D == U(0));
                w = a64_rrr(info->base, D, U(1), U(2));
                break;
            case F_VMOVI: w = a64_vfmov_imm(D, (int) x->imm, x->single); break;
            case F_VDUP: w = a64_vdup(D, U(0), (unsigned) x->imm, x->single ? 4 : 8); break;
            case F_VGET: w = a64_vget(D, U(0), (unsigned) x->imm, x->single ? 4 : 8); break;
            case F_VINS:
                FLINT_ASSERT(D == U(0));
                w = a64_vins(D, (unsigned) x->imm, U(1), 0, x->single ? 4 : 8);
                break;
            case F_VDUPX: w = a64_vdupx(D, U(0), x->single ? 4 : 8); break;
            case F_VGETX: w = a64_vgetx(D, U(0), (unsigned) x->imm, x->single ? 4 : 8); break;
            case F_VINSX:
                FLINT_ASSERT(D == U(0));
                w = a64_vinsx(D, (unsigned) x->imm, U(1), x->single ? 4 : 8);
                break;
            case F_VSHI:
                w = ((x->width == 64) ? a64_vshift_2d : a64_vshift)(info->base, D, U(0), (unsigned) x->imm);
                break;
            case F_VEXT: w = a64_vext(D, U(0), U(1), (unsigned) x->imm); break;
            case F_VSRI:
                FLINT_ASSERT(D == U(0));
                w = ((x->width == 64) ? a64_vshift_2d : a64_vshift)(info->base, D, U(1), (unsigned) x->imm);
                break;
            case F_CSET: w = a64_csel(info->base, D, A64_ZR, A64_ZR, A64_INVERT((a64_cond_t) x->cc)); break;
            case F_LD:   w = _ldst(A64_LDR, A64_LDUR, D, U(0), x->imm, sz); break;
            case F_LDX:  w = a64_ldst_reg(info->base, D, U(0), U(1), 1); break;
            case F_ST:   w = _ldst(A64_STR, A64_STUR, U(0), U(1), x->imm, sz); break;
            case F_STX:  w = a64_ldst_reg(info->base, U(0), U(1), U(2), 1); break;
            case F_NEG:  w = a64_rrr(info->base, D, A64_ZR, U(0)); break;
            case F_CMPZ: w = a64_rrr(info->base, A64_ZR, A64_ZR, U(0)); break;
            case F_CSELZ: w = a64_csel(info->base, D, U(0), A64_ZR, (a64_cond_t) x->cc); break;
            case F_MOVI: w = a64_logical_imm(info->base, D, A64_ZR, (uint64_t) x->imm); break;
            case F_LDP:
                FLINT_ASSERT(_reg(&e, x, 0) != _reg(&e, x, 1));
                w = _pair(info->base, D, _reg(&e, x, 1) & 31, U(0), x->imm, sz);
                break;
            case F_STP:  w = _pair(info->base, U(0), U(1), U(2), x->imm, sz); break;
            case F_LDPOST:
                FLINT_ASSERT(D == U(0) && _reg(&e, x, 1) != D);
                w = a64_ldst_post(info->base, _reg(&e, x, 1) & 31, D, (int) x->imm);
                break;
            case F_STPOST:
                FLINT_ASSERT(D == U(0) && _reg(&e, x, 2) != _reg(&e, x, 0));
                w = a64_ldst_post(info->base, U(1), D, (int) x->imm);
                break;
            case F_LDPPOST:
                FLINT_ASSERT(D == U(0) && _reg(&e, x, 1) != D && _reg(&e, x, 2) != D
                             && _reg(&e, x, 1) != _reg(&e, x, 2));
                w = _pair(info->base, _reg(&e, x, 1) & 31, _reg(&e, x, 2) & 31, D, x->imm, sz);
                break;
            case F_STPPOST:
                FLINT_ASSERT(D == U(0) && _reg(&e, x, 2) != _reg(&e, x, 0) && _reg(&e, x, 3) != _reg(&e, x, 0));
                w = _pair(info->base, U(1), U(2), D, x->imm, sz);
                break;
            default:
                /* a branch, resolved below */
                fix_at[nr_fix] = b->len;
                fix_ins[nr_fix++] = ix;
                w = A64_NOP;
        }

        /* (a load or store of FPRs, or of 32 bits, or of a byte or half
           of a GPR) */
        if ((info->flags & (SLP_MOP_LOAD | SLP_MOP_STORE)) != 0)
        {
            slong k0 = (info->flags & SLP_MOP_LOAD) ? ((info->flags & SLP_MOP_TIED) ? 1 : 0)
                                                     : x->nr_def + ((info->flags & SLP_MOP_TIED) ? 1 : 0);

            FLINT_ASSERT(!(info->flags & SLP_MOP_PAIR)
                         || _IS_F(_reg(&e, x, k0)) == _IS_F(_reg(&e, x, k0 + 1)));
            if (x->width == 8 || x->width == 16)
            {
                FLINT_ASSERT(!(info->flags & SLP_MOP_PAIR) && !_IS_F(_reg(&e, x, k0)));
                w = a64_ldst_size(w, x->width / 8);
            }
            else if (x->width == 128)
            {
                FLINT_ASSERT(_IS_F(_reg(&e, x, k0)) && !(info->flags & SLP_MOP_INDEXED));
                w = _ldst_q(w);
            }
            else
                w = _ldst_form(w, _reg(&e, x, k0), x->single || x->width == 32);
        }
        /* (the 32-bit form of an op on words) */
        else if (x->width == 32)
        {
            FLINT_ASSERT(_w_form(x->op));
            w &= ~A64_SF;
        }
        /* (an op on lanes of 64 bits, but for the shifts by immediates, made above) */
        else if (x->width == 64)
        {
            FLINT_ASSERT(_d_form(x->op));
            if (info->fmt != F_VSHI && info->fmt != F_VSRI)
                w |= A64_VD;
        }
        /* (an op on floats: the single-precision form, which for fmov
           between registers moves a w register) */
        else if (x->single)
        {
            FLINT_ASSERT(x->op >= A64M_FADD && x->op <= A64M_FZERO);
            if (x->op != A64M_FZERO)
                w &= ~A64_SINGLE;
            if (x->op == A64M_FMOVDX || x->op == A64M_FMOVXD)
                w &= ~(UINT32_C(1) << 31);
        }

#undef D
#undef U

        _slp_put32(b, w);
    }

    /* (the functions are before each other in one buffer, which goes after the code of
       the program) */
    if (m->iface != NULL)
    {
        _slp_buf_fit(b, SLP_FUNC_ALIGN(m->arch));
        while (b->len % SLP_FUNC_ALIGN(m->arch) != 0)
            _slp_put32(b, A64_NOP);
    }

    for (k = 0; k < nr_fix; k++)
    {
        slp_mins_srcptr x = m->ins + fix_ins[k];

        if (x->op == SLP_MIR_CALL)
        {
            size_t to = m->iface[x->aux].at + (m->self != NULL ? 0 : b->len);

            _slp_set32(b, fix_at[k], a64_b(A64_BL, (int64_t) to - (int64_t) fix_at[k]));
            continue;
        }

        FLINT_ASSERT(label[x->aux] != SIZE_MAX);
        _slp_set32(b, fix_at[k], _branch(&e, x, fix_at[k], label[x->aux]));
    }
}

/* The boxed entry ***********************************************************/

/* The number of words p returns: those of its RETURN instructions, which
 * all have the same; *fl is set if they are all floats (returned in d0
 * and d1, or s0 and s1). */
static int
_nr_ret(const slp_t p, int * fl)
{
    int fp = (_slp_ctx_float(p->ctx) != 0);
    slong ix;

    *fl = 0;
    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == SLP_OP_RETURN)
        {
            slp_val a = p->ins[ix].in[0], b = p->ins[ix].in[1];
            int n = (a != SLP_NONE) + (b != SLP_NONE);

            *fl = fp && n != 0 && (a == SLP_NONE || p->vals[a].type == SLP_MAIN)
                         && (b == SLP_NONE || p->vals[b].type == SLP_MAIN);
            return n;
        }

    return 0;
}

/* boxed(ret, args): keeps ret and args in x19 and x20, puts the arguments
 * where the native entry takes them (as AAPCS64: words in x0 to x7,
 * doubles in d0 to d7 (floats in s0 to s7), and the others in an area at
 * sp, a word each), calls it, and stores what it returns at ret (a float
 * as its bits, zero-extended).  A CARRY argument is an int, taken as 1 if
 * not 0, as by slp_run; a narrow limb is loaded at its size. */
size_t
_slp_arm64_boxed(slp_buf_ptr b, const slp_t p, size_t entry)
{
    slong k, n = p->nr_args, nx = 0, nd = 0, nst = 0;
    unsigned stack;
    int fl, nr_ret = _nr_ret(p, &fl);
    int fp = (_slp_ctx_float(p->ctx) != 0), single = (_slp_ctx_float(p->ctx) == 32);
    unsigned * loc;
    size_t start;

    FLINT_ASSERT(b->len % 4 == 0 && n <= SLP_A64_MAX_ARGS);

    /* where each argument goes: x (below 32), d (from 32) or stack word
       (from 64) */
    loc = flint_malloc(FLINT_MAX(n, 1) * sizeof(unsigned));
    for (k = 0; k < n; k++)
    {
        slp_arg_srcptr g = p->args + k;
        int isf = fp && !g->is_array && p->vals[g->idx].type == SLP_MAIN;
        slong * c = isf ? &nd : &nx;

        if (*c < 8)
            loc[k] = (unsigned) (*c)++ + (isf ? 32 : 0);
        else
            loc[k] = 64 + (unsigned) nst++;
    }
    stack = 16 * (((unsigned) nst + 1) / 2);

    _slp_buf_fit(b, 4 * (16 + 4 * (size_t) n));
    start = b->len;

    _slp_put32(b, a64_ldst_pair(A64_STP_PRE, 29, 30, A64_SP, -32));
    _slp_put32(b, a64_addsub_imm(A64_ADDI, 29, A64_SP, 0, 0));
    _slp_put32(b, a64_ldst_pair(A64_STP, 19, 20, A64_SP, 16));
    _slp_put32(b, a64_mov(19, 0));
    _slp_put32(b, a64_mov(20, 1));
    _sp_adjust(b, stack, 1);

    /* from the last argument down, so that x0, ... are set last */
    for (k = n - 1; k >= 0; k--)
    {
        slp_arg_srcptr g = p->args + k;
        unsigned l = loc[k], r = (l < 32) ? l : 9;

        if (g->is_array)
            _slp_put32(b, a64_ldst(A64_LDR, r, 20, 8 * k));
        else
        {
            _slp_put32(b, a64_ldst(A64_LDR, 10, 20, 8 * k));
            if (p->vals[g->idx].type == SLP_CARRY)
            {
                _slp_put32(b, a64_ldr_w(r, 10, 0));
                _slp_put32(b, a64_cmp_imm(r, 0));
                _slp_put32(b, a64_cset(r, A64_NE));
            }
            else if (l >= 32 && l < 64)
                _slp_put32(b, a64_ldst(single ? A64_LDRS : A64_LDRD, l - 32, 10, 0));
            else if (single && p->vals[g->idx].type == SLP_MAIN)
                _slp_put32(b, a64_ldr_w(r, 10, 0));
            else if (_slp_arg_narrow(p, k) != 0)
                _slp_put32(b, a64_ldst_size(a64_ldst(A64_LDR, r, 10, 0), _slp_arg_narrow(p, k) / 8));
            else
                _slp_put32(b, a64_ldst(A64_LDR, r, 10, 0));
        }

        if (l >= 64)
            _slp_put32(b, a64_ldst(A64_STR, 9, A64_SP, 8 * (l - 64)));
    }
    flint_free(loc);

    _slp_put32(b, a64_b(A64_BL, (int64_t) entry - (int64_t) b->len));

    _sp_adjust(b, stack, 0);
    for (k = 0; k < nr_ret; k++)
    {
        /* (the bits of a float, by a w register, as the upper half of its
           d register may be anything) */
        if (fl && single)
        {
            _slp_put32(b, a64_rr(A64_FMOV_WS, 9, (unsigned) k));
            _slp_put32(b, a64_ldst(A64_STR, 9, 19, 8 * k));
        }
        else
            _slp_put32(b, a64_ldst(fl ? A64_STRD : A64_STR, (unsigned) k, 19, 8 * k));
    }

    _slp_put32(b, a64_ldst_pair(A64_LDP, 19, 20, A64_SP, 16));
    _slp_put32(b, a64_ldst_pair(A64_LDP_POST, 29, 30, A64_SP, 32));
    _slp_put32(b, a64_ret());

    return start;
}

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
    F_RORX,                     /* rd; rs, imm */
    F_MOVZX,                    /* rd; rs, of a width */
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
    F_JMPR,                     /* ; rs */
    /* doubles: fd, fa, fb are xmm registers */
    F_VRRR,                     /* fd; fa, fb: op fd, fa, fb */
    F_VSQRT,                    /* fd; fa: op fd, fa, fa */
    F_VROUND,                   /* fd; fa, imm: op fd, fa, fa, imm */
    F_VFMA,                     /* fd; fd, fa, fb: op fd, fa, fb */
    F_VCMP,                     /* fd; fa, fb, imm: op fd, fa, fb, imm; or for
                                   zmm registers, or any from 16 on, op k1,
                                   fa, fb, imm; vpmovm2q fd, k1 */
    F_VUCOM,                    /* f; fa, fb */
    F_VCVTSI,                   /* fd; rs: vxorps fd, fd, fd; op fd, fd, rs */
    F_VCVTSD,                   /* rd; fa */
    F_VMOVXR,                   /* fd; rs */
    F_VMOVRX,                   /* rd; fa */
    F_VZERO,                    /* fd: vxorps fd, fd, fd */
    F_VMASK,                    /* fd: vpcmpeqd fd, fd, fd; op fd, fd, imm */
    F_VLOAD,                    /* fd; rb, imm */
    F_VLOADX,                   /* fd; rb, ri, imm */
    F_VSTORE,                   /* ; fs, rb, imm */
    F_VSTOREX,                  /* ; fs, rb, ri, imm */
    F_VLOADK,                   /* fd; rb, rc, imm: kmovw k1, rc; op fd {k1} {z} */
    F_VLOADXK,                  /* fd; rb, ri, rc, imm */
    F_VSTOREK,                  /* ; fs, rb, rc, imm: kmovw k1, rc; op {k1}, fs */
    F_VSTOREXK,                 /* ; fs, rb, ri, rc, imm */
    F_VCMPK,                    /* rd; fa, fb, imm: vcmpsd k1, fa, fb, imm;
                                   kmovw rd, k1 */
    F_VSELK,                    /* fd; fd, fa, rc: kmovw k1, rc; vmovsd fd
                                   {k1}, fd, fa */
    F_VNANK,                    /* fd; fd, fa, fb: vcmpunordsd k1, fa, fb;
                                   op fd {k1}, fa, fb */
    F_VRR,                      /* fd; fa: op fd, fa */
    F_VLOW,                     /* fd; fa: vmovaps fd, fa of xmm registers */
    F_VHIGH,                    /* fd; fa, imm: op fd, fa, imm, fd in rm */
    F_VLANE,                    /* fd; fa, imm: op fd, fa, imm */
    F_VBCASTK,                  /* fd; fd, fa, rc: kmovw k1, rc; op fd {k1}, fa */
    F_VMERGE,                   /* fd; fd, fa, fb, rc: kmovw k1, rc; op fd {k1},
                                   fa, fb */
    F_VONES,                    /* fd: vpcmpeqd fd, fd, fd */
    F_VBLENDV,                  /* fd; fm, fa, fb: op fd, fb, fa, fm */
    F_VTERN,                    /* fd; fd, fa, fb: op fd, fa, fb, 0xca */
    F_VPTEST,                   /* f; fa, fb: op fa, fb */
    F_VSHI,                     /* fd; fa, imm: op fd, fa, imm */
    F_VPCMP,                    /* fd; fa, fb, imm: vpcmpeqd fd, fa, fb; or for zmm
                                   registers, or any from 16 on, vpcmpud k1, fa, fb,
                                   imm; vpmovm2d fd, k1 */
    F_VTESTK,                   /* f; fa, imm: vptestmq k1, fa, fa, or with imm = 1
                                   vptestnmq; kortestw k1, k1 */
    F_VMASKK,                   /* fd; rc: kmovw k1, rc; op fd, k1 */
    F_VBITSK                    /* rd; fa, imm: as F_VTESTK, but kmovw rd, k1 */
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
#define CO SLP_MOP_COMMUTES

const slp_mop_info_struct _slp_x86_mop_info[] = {
    { "add",   X86_ADD,   F_ALU,   1, 2, TI | CO | CL },
    { "sub",   X86_SUB,   F_ALU,   1, 2, TI | CL },
    { "and",   X86_AND,   F_ALU,   1, 2, TI | CO | CL },
    { "or",    X86_OR,    F_ALU,   1, 2, TI | CO | CL },
    { "xor",   X86_XOR,   F_ALU,   1, 2, TI | CO | CL },
    { "imul",  X86_IMUL,  F_RM,    1, 2, TI | CO | CL },
    { "adds",  X86_ADD,   F_ALU,   2, 2, TI | CO | FL },
    { "subs",  X86_SUB,   F_ALU,   2, 2, TI | FL },
    { "ands",  X86_AND,   F_ALU,   2, 2, TI | CO | FL },
    { "adc",   X86_ADC,   F_ALU,   1, 3, TI | CO | FL | CL | CA },
    { "sbb",   X86_SBB,   F_ALU,   1, 3, TI | FL | CL | CA },
    { "adcs",  X86_ADC,   F_ALU,   2, 3, TI | CO | FL | CA },
    { "sbbs",  X86_SBB,   F_ALU,   2, 3, TI | FL | CA },
    { "adcx",  X86_ADCX,  F_RM,    2, 3, TI | CO | FL | CA | SLP_MOP_ONLYCARRY },
    { "adox",  X86_ADOX,  F_RM,    2, 3, TI | CO | FL | CA | SLP_MOP_ONLYOVER },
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
    { "roli",  X86_ROLI,  F_SHI,   1, 1, TI | CL },
    { "rori",  X86_RORI,  F_SHI,   1, 1, TI | CL },
    { "shl",   X86_SHL_CL, F_SHCL, 1, 2, TI | CL },
    { "shr",   X86_SHR_CL, F_SHCL, 1, 2, TI | CL },
    { "sar",   X86_SAR_CL, F_SHCL, 1, 2, TI | CL },
    { "rol",   X86_ROL_CL, F_SHCL, 1, 2, TI | CL },
    { "ror",   X86_ROR_CL, F_SHCL, 1, 2, TI | CL },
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
    { "popcnt", X86_POPCNT, F_BIT, 1, 1, CL },
    { "bsr",   X86_BSR,   F_BIT,   1, 1, CL },
    { "bsf",   X86_BSF,   F_BIT,   1, 1, CL },
    { "mulx",  X86_MULX,  F_MULX,  2, 2, 0 },
    { "shlx",  X86_SHLX,  F_SHX,   1, 2, 0 },
    { "shrx",  X86_SHRX,  F_SHX,   1, 2, 0 },
    { "sarx",  X86_SARX,  F_SHX,   1, 2, 0 },
    { "andn",  X86_ANDN,  F_ANDN,  1, 2, CL },
    { "rorx",  X86_RORX,  F_RORX,  1, 1, 0 },
    { "movi",  0,         F_MOVI,  1, 0, 0 },
    { "movzx", 0,         F_MOVZX, 1, 1, 0 },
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
    { "vaddsd", X86_VADDSD, F_VRRR, 1, 2, 0 },
    { "vsubsd", X86_VSUBSD, F_VRRR, 1, 2, 0 },
    { "vmulsd", X86_VMULSD, F_VRRR, 1, 2, 0 },
    { "vdivsd", X86_VDIVSD, F_VRRR, 1, 2, 0 },
    { "vminsd", X86_VMINSD, F_VRRR, 1, 2, 0 },
    { "vmaxsd", X86_VMAXSD, F_VRRR, 1, 2, 0 },
    { "vandpd", X86_VANDPD, F_VRRR, 1, 2, 0 },
    { "vorpd",  X86_VORPD,  F_VRRR, 1, 2, 0 },
    { "vxorpd", X86_VXORPD, F_VRRR, 1, 2, 0 },
    { "vsqrtsd", X86_VSQRTSD, F_VSQRT, 1, 1, 0 },
    { "vroundsd", X86_VROUNDSD, F_VROUND, 1, 1, 0 },
    { "vcvtuqq2pd", X86_VCVTUQQ2PD, F_VRR, 1, 1, 0 },
    { "vcvttpd2uqq", X86_VCVTTPD2UQQ, F_VRR, 1, 1, 0 },
    { "vfmadd", X86_VFMADD231SD, F_VFMA, 1, 3, TI },
    { "vfmsub", X86_VFMSUB231SD, F_VFMA, 1, 3, TI },
    { "vfnmadd", X86_VFNMADD231SD, F_VFMA, 1, 3, TI },
    { "vfnmsub", X86_VFNMSUB231SD, F_VFMA, 1, 3, TI },
    { "vcmpsd", X86_VCMPSD, F_VCMP, 1, 2, 0 },
    { "vucomisd", X86_VUCOMISD, F_VUCOM, 1, 2, FL },
    { "vcvtsi2sd", X86_VCVTSI2SD, F_VCVTSI, 1, 1, 0 },
    { "vcvttsd2si", X86_VCVTTSD2SI, F_VCVTSD, 1, 1, 0 },
    { "vmovqxr", X86_VMOVQ_XR, F_VMOVXR, 1, 1, 0 },
    { "vmovqrx", X86_VMOVQ_RX, F_VMOVRX, 1, 1, 0 },
    { "vzero",  X86_VXORPS, F_VZERO, 1, 0, 0 },
    { "vsign",  X86_VPSLLQ, F_VMASK, 1, 0, 0 },
    { "vnosign", X86_VPSRLQ, F_VMASK, 1, 0, 0 },
    { "vload",  X86_VMOVSD_XM, F_VLOAD, 1, 1, LD },
    { "vloadx", X86_VMOVSD_XM, F_VLOADX, 1, 2, LD | SLP_MOP_INDEXED },
    { "vstore", X86_VMOVSD_MX, F_VSTORE, 0, 2, ST },
    { "vstorex", X86_VMOVSD_MX, F_VSTOREX, 0, 3, ST | SLP_MOP_INDEXED },
    { "vloadk", X86_VMOVSD_XM, F_VLOADK, 1, 2, LD },
    { "vloadxk", X86_VMOVSD_XM, F_VLOADXK, 1, 3, LD | SLP_MOP_INDEXED },
    { "vstorek", X86_VMOVSD_MX, F_VSTOREK, 0, 3, ST },
    { "vstorexk", X86_VMOVSD_MX, F_VSTOREXK, 0, 4, ST | SLP_MOP_INDEXED },
    { "vscalefsd", X86_VSCALEFSD, F_VRRR, 1, 2, 0 },
    { "vcmpk",  X86_VCMPSD_K, F_VCMPK, 1, 2, 0 },
    { "vselk",  X86_VMOVSD_RR, F_VSELK, 1, 3, TI },
    { "vnank",  X86_VADDSD, F_VNANK, 1, 3, TI },
    { "vbcast", X86_VBROADCASTSD, F_VRR, 1, 1, 0 },
    { "vlow",   X86_VMOVAPS, F_VLOW, 1, 1, 0 },
    { "vhigh",  X86_VEXTRACTF128, F_VHIGH, 1, 1, 0 },
    { "vlane",  X86_VPERMILPD, F_VLANE, 1, 1, 0 },
    { "vunpcklps", X86_VUNPCKLPS, F_VRRR, 1, 2, 0 },
    { "vunpcklpd", X86_VUNPCKLPD, F_VRRR, 1, 2, 0 },
    { "vinsert", X86_VINSERTF128, F_VCMP, 1, 2, 0 },
    { "vblend", X86_VBLENDPD, F_VCMP, 1, 2, 0 },
    { "vbcastk", X86_VBROADCASTSD, F_VBCASTK, 1, 3, TI },
    { "vmovk",  X86_VMOVSD_XM, F_VBCASTK, 1, 3, TI },
    { "vmerge", 0, F_VMERGE, 1, 4, TI },
    { "vones",  X86_VPCMPEQD, F_VONES, 1, 0, 0 },
    { "vblendv", X86_VBLENDVPD, F_VBLENDV, 1, 3, 0 },
    { "vbsl",   X86_VPTERNLOGD, F_VTERN, 1, 3, TI },
    { "vptest", X86_VPTEST, F_VPTEST, 1, 2, FL },
    { "vtestk", X86_VPTESTMQ, F_VTESTK, 1, 1, FL },
    { "vmaskk", X86_VPMOVM2Q, F_VMASKK, 1, 1, 0 },
    { "vbitsk", X86_VPTESTMQ, F_VBITSK, 1, 1, 0 },
    { "vpaddd", X86_VPADDD, F_VRRR, 1, 2, 0 },
    { "vpsubd", X86_VPSUBD, F_VRRR, 1, 2, 0 },
    { "vpmulld", X86_VPMULLD, F_VRRR, 1, 2, 0 },
    { "vpminud", X86_VPMINUD, F_VRRR, 1, 2, 0 },
    { "vpmaxud", X86_VPMAXUD, F_VRRR, 1, 2, 0 },
    { "vpslldx", X86_VPSLLDX, F_VRRR, 1, 2, 0 },
    { "vpsrldx", X86_VPSRLDX, F_VRRR, 1, 2, 0 },
    { "vpslld", X86_VPSLLD, F_VSHI, 1, 1, 0 },
    { "vpsrld", X86_VPSRLD, F_VSHI, 1, 1, 0 },
    { "vpsrad", X86_VPSRAD, F_VSHI, 1, 1, 0 },
    { "vprold", X86_VPROLD, F_VSHI, 1, 1, 0 },
    { "vprolvd", X86_VPROLVD, F_VRRR, 1, 2, 0 },
    { "vprorvd", X86_VPRORVD, F_VRRR, 1, 2, 0 },
    { "vpcmpud", X86_VPCMPEQD_Y, F_VPCMP, 1, 2, 0 },
    { "vpcmpgtq", X86_VPCMPGTQ, F_VRRR, 1, 2, 0 },
    { "vpmuludq", X86_VPMULUDQ, F_VRRR, 1, 2, 0 },
    { "vpmadd52luq", X86_VPMADD52LUQ, F_VFMA, 1, 3, TI },
    { "vpmadd52huq", X86_VPMADD52HUQ, F_VFMA, 1, 3, TI },
    { "vpaddq", X86_VPADDQ, F_VRRR, 1, 2, 0 },
    { "vpsrlq", X86_VPSRLQ | X86_L256, F_VSHI, 1, 1, 0 },
    { "vmovshdup", X86_VMOVSHDUP, F_VRR, 1, 1, 0 },
    { "vmovsldup", X86_VMOVSLDUP, F_VRR, 1, 1, 0 },
    { "vpick",  X86_VPTERNLOGD | X86_SINGLE | X86_L256, F_VTERN, 1, 3, TI },
    { "vternlog", X86_VPTERNLOGD | X86_SINGLE | X86_L256, F_VTERN, 1, 3, TI },
    { "vpermpd", X86_VPERMPD, F_VLANE, 1, 1, 0 },
    { "vpermilps", X86_VPERMILPS_Y, F_VLANE, 1, 1, 0 },
    { "vpermilpd", X86_VPERMILPD_Y, F_VLANE, 1, 1, 0 },
    { "valignd", X86_VALIGND, F_VCMP, 1, 2, 0 },
    { "valignq", X86_VALIGNQ, F_VCMP, 1, 2, 0 },
    { "vpalignr", X86_VPALIGNR, F_VCMP, 1, 2, 0 },
    { "vloadw", X86_VPMOVZXWD, F_VLOAD, 1, 1, LD },
    { "vloadwx", X86_VPMOVZXWD, F_VLOADX, 1, 2, LD | SLP_MOP_INDEXED },
    { "vstoren", X86_VPMOVDW, F_VSTORE, 0, 2, ST },
    { "vstorenx", X86_VPMOVDW, F_VSTOREX, 0, 3, ST | SLP_MOP_INDEXED },
    { "vloadwk", X86_VPMOVZXWD, F_VLOADK, 1, 2, LD },
    { "vloadwxk", X86_VPMOVZXWD, F_VLOADXK, 1, 3, LD | SLP_MOP_INDEXED },
    { "vstorenk", X86_VPMOVDW, F_VSTOREK, 0, 3, ST },
    { "vstorenxk", X86_VPMOVDW, F_VSTOREXK, 0, 4, ST | SLP_MOP_INDEXED },
    { "vstorel", X86_VMOVUPS_MX, F_VSTORE, 0, 2, ST },
    { "vstorelx", X86_VMOVUPS_MX, F_VSTOREX, 0, 3, ST | SLP_MOP_INDEXED },
    { "vpackusdw", X86_VPACKUSDW, F_VRRR, 1, 2, 0 },
    { "vpackuswb", X86_VPACKUSWB, F_VRRR, 1, 2, 0 },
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

/* xmm0 to xmm13 (xmm14 and xmm15 are for copies through slots), from
   those of arguments and results up, as none is saved by the callee; then,
   with AVX-512, xmm16 to xmm31 (whose ops are longer, by EVEX) */
static const uint8_t _fpr[] = {
    SLP_FPR0 + 0, SLP_FPR0 + 1, SLP_FPR0 + 2, SLP_FPR0 + 3, SLP_FPR0 + 4,
    SLP_FPR0 + 5, SLP_FPR0 + 6, SLP_FPR0 + 7, SLP_FPR0 + 8, SLP_FPR0 + 9,
    SLP_FPR0 + 10, SLP_FPR0 + 11, SLP_FPR0 + 12, SLP_FPR0 + 13,
    SLP_FPR0 + 16, SLP_FPR0 + 17, SLP_FPR0 + 18, SLP_FPR0 + 19, SLP_FPR0 + 20,
    SLP_FPR0 + 21, SLP_FPR0 + 22, SLP_FPR0 + 23, SLP_FPR0 + 24, SLP_FPR0 + 25,
    SLP_FPR0 + 26, SLP_FPR0 + 27, SLP_FPR0 + 28, SLP_FPR0 + 29, SLP_FPR0 + 30,
    SLP_FPR0 + 31
};

static const char * const _reg_name[64] = {
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
    "", "", "", "", "", "", "", "", "", "", "", "", "", "", "", "",
    "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
    "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
    "xmm16", "xmm17", "xmm18", "xmm19", "xmm20", "xmm21", "xmm22", "xmm23",
    "xmm24", "xmm25", "xmm26", "xmm27", "xmm28", "xmm29", "xmm30", "xmm31"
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

#define _FEATURES_FP (SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA)

/* (by default, 512 bits only where the units are as wide: Zen 4 does such
   instructions in two halves, which seldom gains anything) */
int
_slp_x86_vec(const slp_target_struct * t)
{
    int bits;

    if (t == NULL || (t->features & SLP_X86_EVEX) != SLP_X86_EVEX)
        return 32;
    bits = (t->vector_bits != 0) ? t->vector_bits : (t->model == SLP_MODEL_GOLDEN_COVE) ? 512 : 256;
    return (bits == 512) ? 64 : 32;
}

/* four doubles or limbs of 64 bits, or eight floats or limbs of 32 bits, in ymm
   registers, or twice as many in zmm registers, and as many lanes of the masks that
   compares make; shifts by a scalar */
static int
_lanes(const slp_target_struct * t, int fl, int limb, slp_op_t op)
{
    if (t == NULL || (t->features & _FEATURES_FP) != _FEATURES_FP)
        return 1;
    if (limb == 32 || limb == 64)
        switch (op)
        {
            case SLP_OP_BROADCAST:
            case SLP_OP_ADD: case SLP_OP_SUB: case SLP_OP_NEG: case SLP_OP_MUL:
            case SLP_OP_MULLO: case SLP_OP_SQR: case SLP_OP_FMA:
            case SLP_OP_MULHI: case SLP_OP_MULFULL: case SLP_OP_ADC: case SLP_OP_SBB:
            case SLP_OP_MUL_2EXP: case SLP_OP_DIV_2EXP: case SLP_OP_ROTL: case SLP_OP_ROTR:
            case SLP_OP_MIN: case SLP_OP_MAX:
            case SLP_OP_SEL: case SLP_OP_EQ: case SLP_OP_NE: case SLP_OP_LT: case SLP_OP_LE:
            case SLP_OP_NOT: case SLP_OP_AND: case SLP_OP_OR: case SLP_OP_XOR: case SLP_OP_ANY:
            case SLP_OP_PERM:
                return 8 * _slp_x86_vec(t) / limb;
            case SLP_OP_MADD52LO: case SLP_OP_MADD52HI:
                return (limb == 64 && (t->features & SLP_X86_EVEX) == SLP_X86_EVEX
                            && (t->features & SLP_X86_AVX512IFMA)) ? _slp_x86_vec(t) / 8 : 1;
            /* (by mask registers) */
            case SLP_OP_BITS: case SLP_OP_LOAD_IF: case SLP_OP_STORE_IF:
                return ((t->features & SLP_X86_EVEX) == SLP_X86_EVEX) ? 8 * _slp_x86_vec(t) / limb : 1;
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
            return 8 * _slp_x86_vec(t) / fl;
        case SLP_OP_BITS: case SLP_OP_LOAD_IF: case SLP_OP_STORE_IF:
            return ((t->features & SLP_X86_EVEX) == SLP_X86_EVEX) ? 8 * _slp_x86_vec(t) / fl : 1;
        default:
            return 1;
    }
}

/* The costs of ops, from what _slp_measure found (p-cost), scalars and vectors
 * of 256 bits first, and vectors that take otherwise after that.  An op that
 * is of several instructions, or that keeps two units busy, has the units
 * that it was seen to slow others down in. */

/* Of Zen 4.  Two of the four floating-point units add, the others multiply.
 * (Used for all of x86-64 that has no tables, unless its costs are measured at run
 * time.) */
#define Z4_INT     0x000f
#define Z4_CMOV    0x0009
#define Z4_SHIFT   0x0006
#define Z4_MUL     0x0002
#define Z4_DIV     0x0004
#define Z4_FP      0x00f0     /* bitwise ops */
#define Z4_FMUL    0x0030     /* and blends */
#define Z4_FADD    0x00c0     /* min, compares, rounding, conversions */
#define Z4_SHUF    0x0060     /* between lanes */
#define Z4_IN      0x0080     /* moves from general registers */
#define Z4_OUT     0x1000     /* moves to general registers */
#define Z4_FDIV    0x0100     /* and square roots */
#define Z4_LOAD    0x0e00
#define Z4_VLOAD   0x0600     /* to vector registers */
#define Z4_STORE   0x0c00
#define Z4_VSTORE  0x0800

static const slp_op_cost_struct _zen4_cost[SLP_OP_COUNT][3] = {
    [SLP_OP_LOAD] = { { 1, 1, 4, Z4_LOAD }, { 1, 1, 7, Z4_VLOAD }, { 1, 1, 7, Z4_VLOAD } },
    [SLP_OP_STORE] = { { 1, 1, 1, Z4_STORE }, { 1, 1, 1, Z4_VSTORE }, { 1, 1, 1, Z4_VSTORE } },
    /* (words: see ZEN4_CROWD) */
    [SLP_OP_MUL] = { { 1, 1, 3, Z4_MUL, Z4_INT, 1 }, { 1, 1, 3, Z4_FMUL }, { 1, 1, 3, Z4_FMUL } },
    [SLP_OP_SQR] = { { 1, 1, 3, Z4_MUL, Z4_INT, 1 }, { 1, 1, 3, Z4_FMUL }, { 1, 1, 3, Z4_FMUL } },
    [SLP_OP_MULLO] = { { 1, 1, 3, Z4_MUL, Z4_INT, 1 }, { 0 }, { 0 } },
    /* (alone 1.26 cycles each, but with the sums and reductions they are made for
       2: a mulx, add, adc and adc take 2.05, or 1.87 if unrolled) */
    [SLP_OP_MULHI] = { { 2, 2, 3, Z4_MUL }, { 0 }, { 0 } },
    [SLP_OP_MULFULL] = { { 2, 2, 3, Z4_MUL }, { 0 }, { 0 } },
    [SLP_OP_FMA] = { { 2, 1, 4, Z4_MUL }, { 1, 1, 4, Z4_FMUL }, { 1, 1, 4, Z4_FMUL } },
    [SLP_OP_DIV] = { { 1, 7, 12, Z4_DIV }, { 1, 3, 11, Z4_FDIV }, { 1, 5, 13, Z4_FDIV } },
    [SLP_OP_INV] = { { 1, 7, 12, Z4_DIV }, { 1, 3, 11, Z4_FDIV }, { 1, 5, 13, Z4_FDIV } },
    [SLP_OP_REM] = { { 1, 7, 12, Z4_DIV }, { 0 }, { 0 } },
    [SLP_OP_DIVREM] = { { 1, 7, 12, Z4_DIV }, { 0 }, { 0 } },
    /* (13, and the moves, where the quotient is not used, as in the arithmetic of Z/nZ) */
    [SLP_OP_UDIVREM_2BY1] = { { 16, 13, 16, Z4_INT }, { 0 }, { 0 } },
    /* (with AVX-512, else two instructions) */
    [SLP_OP_FROM_WORD] = { { 0 }, { 0 }, { 1, 1, 3, Z4_FADD } },
    [SLP_OP_TO_WORD] = { { 0 }, { 0 }, { 1, 1, 3, Z4_FADD } },
    [SLP_OP_SQRT] = { { 0 }, { 1, 5, 15, Z4_FDIV }, { 1, 8, 21, Z4_FDIV } },
    /* made as IEEE 754-2019 has them */
    /* (of words, a compare and a cmov) */
    [SLP_OP_MIN] = { { 2, 1, 2, Z4_CMOV }, { 3, 2, 3, Z4_FADD }, { 3, 2, 3, Z4_FADD } },
    [SLP_OP_MAX] = { { 2, 1, 2, Z4_CMOV }, { 4, 3, 7, Z4_FADD }, { 4, 3, 7, Z4_FADD } },
    /* by several instructions, on both sides (AVX-512 has one, below) */
    [SLP_OP_MUL_2EXP] = { { 1, 1, 1, Z4_SHIFT }, { 8, 4, 12, Z4_FMUL }, { 8, 4, 12, Z4_FMUL } },
    [SLP_OP_DIV_2EXP] = { { 1, 1, 1, Z4_SHIFT }, { 8, 4, 12, Z4_FMUL }, { 8, 4, 12, Z4_FMUL } },
    [SLP_OP_ROTL] = { { 1, 1, 1, Z4_SHIFT }, { 0 }, { 0 } },
    [SLP_OP_ROTR] = { { 1, 1, 1, Z4_SHIFT }, { 0 }, { 0 } },
    /* (with the constant, that each makes for itself) */
    [SLP_OP_NEG] = { { 0 }, { 2, 3, 1, Z4_FP }, { 2, 3, 1, Z4_FP } },
    [SLP_OP_ABS] = { { 0 }, { 2, 3, 1, Z4_FP }, { 2, 3, 1, Z4_FP } },
    [SLP_OP_BROADCAST] = { { 0 }, { 1, 1, 2, Z4_SHUF }, { 1, 1, 2, Z4_SHUF } },
    [SLP_OP_EXTRACT] = { { 0 }, { 2, 1, 3, Z4_SHUF }, { 2, 1, 3, Z4_SHUF } },
    [SLP_OP_PERM] = { { 0 }, { 1, 1, 4, Z4_SHUF }, { 1, 1, 4, Z4_SHUF } },
    [SLP_OP_INSERT] = { { 0 }, { 2, 1, 3, Z4_SHUF }, { 2, 1, 3, Z4_SHUF } },
    /* to or from the general registers */
    [SLP_OP_SET_Z64] = { { 0 }, { 2, 1, 6, Z4_IN }, { 2, 1, 6, Z4_IN } },
    [SLP_OP_SET_BITS] = { { 0 }, { 1, 1, 3, Z4_IN }, { 1, 1, 3, Z4_IN } },
    [SLP_OP_GET_Z64] = { { 2, 1, 6, Z4_OUT }, { 0 }, { 0 } },
    [SLP_OP_GET_BITS] = { { 1, 1, 3, Z4_OUT }, { 0 }, { 0 } },
    /* (of vectors; of scalars the flags are there later) */
    [SLP_OP_EQ] = { { 1, 1, 1, Z4_INT }, { 1, 1, 2, Z4_FADD }, { 1, 1, 2, Z4_FADD } },
    [SLP_OP_NE] = { { 1, 1, 1, Z4_INT }, { 1, 1, 2, Z4_FADD }, { 1, 1, 2, Z4_FADD } },
    [SLP_OP_LT] = { { 1, 1, 1, Z4_INT }, { 1, 1, 2, Z4_FADD }, { 1, 1, 2, Z4_FADD } },
    [SLP_OP_LE] = { { 1, 1, 1, Z4_INT }, { 1, 1, 2, Z4_FADD }, { 1, 1, 2, Z4_FADD } },
    /* (a scalar by a cmov, on general registers, or by a mask register) */
    [SLP_OP_SEL] = { { 1, 1, 1, Z4_CMOV }, { 2, 2, 2, Z4_IN }, { 2, 2, 2, Z4_IN } },
};

static const slp_op_cost_struct _zen4_ymm_cost[SLP_OP_COUNT][3] = {
    [SLP_OP_FROM_WORD] = { { 0 }, { 0 }, { 2, 1, 4, Z4_FADD } },
    [SLP_OP_TO_WORD] = { { 0 }, { 0 }, { 2, 1, 4, Z4_FADD } },
    [SLP_OP_SEL] = { { 1, 1, 1, Z4_FMUL }, { 1, 1, 1, Z4_FMUL }, { 1, 1, 1, Z4_FMUL } },
    /* (only of limbs) */
    [SLP_OP_LOAD] = { { 1, 1, 7, Z4_VLOAD } },
    [SLP_OP_STORE] = { { 1, 1, 1, Z4_VSTORE } },
    [SLP_OP_ADD] = { { 1, 1, 1, Z4_FP } },
    [SLP_OP_SUB] = { { 1, 1, 1, Z4_FP } },
    [SLP_OP_AND] = { { 1, 1, 1, Z4_FP } },
    [SLP_OP_OR] = { { 1, 1, 1, Z4_FP } },
    [SLP_OP_XOR] = { { 1, 1, 1, Z4_FP } },
    [SLP_OP_NEG] = { { 2, 1, 1, Z4_FP } },
    [SLP_OP_NOT] = { { 2, 2, 1, Z4_FP } },
    [SLP_OP_MUL] = { { 1, 1, 3, Z4_FMUL } },
    [SLP_OP_MULLO] = { { 1, 1, 3, Z4_FMUL } },
    [SLP_OP_ADC] = { { 7, 7, 4, Z4_FP } },
    [SLP_OP_SBB] = { { 7, 7, 4, Z4_FP } },
    [SLP_OP_MULHI] = { { 6, 6, 5, Z4_FP } },
    [SLP_OP_MULFULL] = { { 8, 8, 6, Z4_FP } },
    [SLP_OP_SQR] = { { 1, 1, 3, Z4_FMUL } },
    [SLP_OP_FMA] = { { 2, 1, 4, Z4_FMUL } },
    [SLP_OP_MUL_2EXP] = { { 1, 1, 1, Z4_SHUF } },
    [SLP_OP_DIV_2EXP] = { { 1, 1, 1, Z4_SHUF } },
    [SLP_OP_ROTL] = { { 3, 2, 2, Z4_SHUF } },
    [SLP_OP_ROTR] = { { 3, 2, 2, Z4_SHUF } },
    [SLP_OP_MIN] = { { 1, 1, 1, Z4_FP } },
    [SLP_OP_MAX] = { { 1, 1, 1, Z4_FP } },
    [SLP_OP_EQ] = { { 1, 1, 1, Z4_FP } },
    [SLP_OP_NE] = { { 1, 1, 1, Z4_FP } },
    [SLP_OP_LT] = { { 2, 2, 2, Z4_FP } },
    [SLP_OP_LE] = { { 2, 2, 2, Z4_FP } },
    [SLP_OP_BROADCAST] = { { 2, 1, 4, Z4_IN } },
    [SLP_OP_EXTRACT] = { { 3, 1, 5, Z4_OUT } },
    [SLP_OP_PERM] = { { 1, 1, 4, Z4_SHUF } },
    [SLP_OP_INSERT] = { { 3, 1, 5, Z4_IN } },
};

/* With AVX-512: a SEL by vpternlogd, on a copy of the mask, and an INSERT by a
 * mask register: a cycle for the move from a general register, and another
 * that loops with these were measured to take. */
static const slp_op_cost_struct _zen4_evex_cost[SLP_OP_COUNT][3] = {
    [SLP_OP_SEL] = { { 2, 1, 1, Z4_FP }, { 2, 1, 1, Z4_FP }, { 2, 1, 1, Z4_FP } },
    [SLP_OP_INSERT] = { { 4, 2, 5, Z4_IN }, { 3, 2, 3, Z4_IN }, { 3, 2, 3, Z4_IN } },
    [SLP_OP_MUL_2EXP] = { { 1, 1, 1, Z4_SHUF }, { 2, 4, 3, Z4_FADD }, { 2, 4, 3, Z4_FADD } },
    [SLP_OP_DIV_2EXP] = { { 1, 1, 1, Z4_SHUF }, { 2, 4, 3, Z4_FADD }, { 2, 4, 3, Z4_FADD } },
    /* (only of limbs) */
    [SLP_OP_LOAD] = { { 1, 1, 7, Z4_VLOAD } },
    [SLP_OP_STORE] = { { 1, 1, 1, Z4_VSTORE } },
    [SLP_OP_ADD] = { { 1, 1, 1, Z4_FP } },
    [SLP_OP_SUB] = { { 1, 1, 1, Z4_FP } },
    [SLP_OP_AND] = { { 1, 1, 1, Z4_FP } },
    [SLP_OP_OR] = { { 1, 1, 1, Z4_FP } },
    [SLP_OP_XOR] = { { 1, 1, 1, Z4_FP } },
    [SLP_OP_NEG] = { { 2, 1, 1, Z4_FP } },
    [SLP_OP_NOT] = { { 2, 2, 1, Z4_FP } },
    [SLP_OP_MUL] = { { 1, 1, 3, Z4_FMUL } },
    [SLP_OP_MULLO] = { { 1, 1, 3, Z4_FMUL } },
    [SLP_OP_ADC] = { { 4, 4, 3, Z4_FP } },
    [SLP_OP_SBB] = { { 4, 4, 3, Z4_FP } },
    [SLP_OP_MULHI] = { { 6, 6, 5, Z4_FP } },
    [SLP_OP_MULFULL] = { { 8, 8, 6, Z4_FP } },
    [SLP_OP_SQR] = { { 1, 1, 3, Z4_FMUL } },
    [SLP_OP_FMA] = { { 2, 1, 4, Z4_FMUL } },
    [SLP_OP_ROTL] = { { 1, 1, 2, Z4_SHUF } },
    [SLP_OP_ROTR] = { { 1, 1, 2, Z4_SHUF } },
    [SLP_OP_MIN] = { { 1, 1, 1, Z4_FP } },
    [SLP_OP_MAX] = { { 1, 1, 1, Z4_FP } },
    [SLP_OP_EQ] = { { 1, 1, 1, Z4_FP } },
    [SLP_OP_NE] = { { 1, 1, 1, Z4_FP } },
    [SLP_OP_LT] = { { 2, 2, 2, Z4_FP } },
    [SLP_OP_LE] = { { 2, 2, 2, Z4_FP } },
    [SLP_OP_BROADCAST] = { { 2, 1, 4, Z4_IN } },
    [SLP_OP_EXTRACT] = { { 3, 1, 5, Z4_OUT } },
    [SLP_OP_PERM] = { { 1, 1, 4, Z4_SHUF } },
    /* (each with a move to a mask register) */
    [SLP_OP_BITS] = { { 2, 1, 6, Z4_IN }, { 2, 1, 6, Z4_IN }, { 2, 1, 6, Z4_IN } },
    [SLP_OP_LOAD_IF] = { { 2, 1, 8, Z4_IN }, { 2, 1, 8, Z4_IN }, { 2, 1, 8, Z4_IN } },
    [SLP_OP_STORE_IF] = { { 2, 1, 1, Z4_VSTORE }, { 2, 1, 1, Z4_VSTORE }, { 2, 1, 1, Z4_VSTORE } },
};

/* Vectors of 512 bits, in two halves, by the same units one after the other. */
static const slp_op_cost_struct _zen4_zmm_cost[SLP_OP_COUNT][3] = {
    [SLP_OP_LOAD] = { { 1, 2, 8, Z4_VLOAD }, { 1, 2, 8, Z4_VLOAD }, { 1, 2, 8, Z4_VLOAD } },
    [SLP_OP_STORE] = { { 1, 2, 1, Z4_VSTORE }, { 1, 2, 1, Z4_VSTORE }, { 1, 2, 1, Z4_VSTORE } },
    [SLP_OP_ADD] = { { 1, 2, 1, Z4_FP }, { 1, 2, 3, Z4_FADD }, { 1, 2, 3, Z4_FADD } },
    [SLP_OP_SUB] = { { 1, 2, 1, Z4_FP }, { 1, 2, 3, Z4_FADD }, { 1, 2, 3, Z4_FADD } },
    [SLP_OP_ROUND] = { { 0 }, { 1, 2, 3, Z4_FADD }, { 1, 2, 3, Z4_FADD } },
    [SLP_OP_FLOOR] = { { 0 }, { 1, 2, 3, Z4_FADD }, { 1, 2, 3, Z4_FADD } },
    [SLP_OP_CEIL] = { { 0 }, { 1, 2, 3, Z4_FADD }, { 1, 2, 3, Z4_FADD } },
    [SLP_OP_FROM_WORD] = { { 0 }, { 0 }, { 1, 2, 3, Z4_FADD } },
    [SLP_OP_TO_WORD] = { { 0 }, { 0 }, { 1, 2, 3, Z4_FADD } },
    [SLP_OP_MUL] = { { 1, 2, 3, Z4_FMUL }, { 1, 2, 3, Z4_FMUL }, { 1, 2, 3, Z4_FMUL } },
    [SLP_OP_SQR] = { { 1, 2, 3, Z4_FMUL }, { 1, 2, 3, Z4_FMUL }, { 1, 2, 3, Z4_FMUL } },
    [SLP_OP_FMA] = { { 2, 2, 4, Z4_FMUL }, { 1, 2, 4, Z4_FMUL }, { 1, 2, 4, Z4_FMUL } },
    [SLP_OP_DIV] = { { 0 }, { 1, 6, 11, Z4_FDIV }, { 1, 9, 13, Z4_FDIV } },
    [SLP_OP_INV] = { { 0 }, { 1, 6, 11, Z4_FDIV }, { 1, 9, 13, Z4_FDIV } },
    [SLP_OP_SQRT] = { { 0 }, { 1, 10, 15, Z4_FDIV }, { 1, 16, 21, Z4_FDIV } },
    [SLP_OP_MIN] = { { 1, 2, 1, Z4_FP }, { 3, 4, 3, Z4_FADD }, { 3, 4, 3, Z4_FADD } },
    [SLP_OP_MAX] = { { 1, 2, 1, Z4_FP }, { 4, 6, 8, Z4_FADD }, { 4, 6, 8, Z4_FADD } },
    [SLP_OP_MUL_2EXP] = { { 1, 2, 1, Z4_SHUF }, { 2, 4, 3, Z4_FADD }, { 2, 4, 3, Z4_FADD } },
    [SLP_OP_DIV_2EXP] = { { 1, 2, 1, Z4_SHUF }, { 2, 4, 3, Z4_FADD }, { 2, 4, 3, Z4_FADD } },
    [SLP_OP_NEG] = { { 2, 2, 1, Z4_FP }, { 2, 6, 2, Z4_FADD }, { 2, 6, 2, Z4_FADD } },
    [SLP_OP_ABS] = { { 0 }, { 2, 6, 2, Z4_FADD }, { 2, 6, 2, Z4_FADD } },
    [SLP_OP_BROADCAST] = { { 2, 2, 4, Z4_IN }, { 1, 2, 3, Z4_SHUF }, { 1, 2, 3, Z4_SHUF } },
    [SLP_OP_EXTRACT] = { { 3, 1, 5, Z4_OUT }, { 2, 3, 3, Z4_SHUF }, { 2, 3, 3, Z4_SHUF } },
    [SLP_OP_PERM] = { { 1, 2, 4, Z4_SHUF }, { 1, 2, 4, Z4_SHUF }, { 1, 2, 4, Z4_SHUF } },
    [SLP_OP_INSERT] = { { 4, 2, 5, Z4_IN }, { 3, 2, 3, Z4_IN }, { 3, 2, 3, Z4_IN } },
    /* (a mask register, and vpmovm2q) */
    [SLP_OP_EQ] = { { 2, 3, 6, Z4_FADD }, { 2, 3, 5, Z4_FADD }, { 2, 3, 5, Z4_FADD } },
    [SLP_OP_NE] = { { 2, 3, 6, Z4_FADD }, { 2, 3, 5, Z4_FADD }, { 2, 3, 5, Z4_FADD } },
    [SLP_OP_LT] = { { 2, 3, 6, Z4_FADD }, { 2, 3, 5, Z4_FADD }, { 2, 3, 5, Z4_FADD } },
    [SLP_OP_LE] = { { 2, 3, 6, Z4_FADD }, { 2, 3, 5, Z4_FADD }, { 2, 3, 5, Z4_FADD } },
    [SLP_OP_SEL] = { { 2, 2, 1, Z4_FP }, { 2, 4, 1, Z4_FP }, { 2, 4, 1, Z4_FP } },
    [SLP_OP_AND] = { { 1, 2, 1, Z4_FP }, { 1, 2, 1, Z4_FP }, { 1, 2, 1, Z4_FP } },
    [SLP_OP_OR] = { { 1, 2, 1, Z4_FP }, { 1, 2, 1, Z4_FP }, { 1, 2, 1, Z4_FP } },
    [SLP_OP_XOR] = { { 1, 2, 1, Z4_FP }, { 1, 2, 1, Z4_FP }, { 1, 2, 1, Z4_FP } },
    [SLP_OP_NOT] = { { 2, 8, 2, Z4_FP }, { 1, 2, 1, Z4_FP }, { 1, 2, 1, Z4_FP } },
    /* (only of limbs) */
    [SLP_OP_MULLO] = { { 1, 2, 3, Z4_FMUL } },
    [SLP_OP_ADC] = { { 4, 8, 3, Z4_FP } },
    [SLP_OP_SBB] = { { 4, 8, 3, Z4_FP } },
    [SLP_OP_MULHI] = { { 6, 12, 6, Z4_FP } },
    [SLP_OP_MULFULL] = { { 8, 15, 8, Z4_FP } },
    [SLP_OP_ROTL] = { { 1, 2, 2, Z4_SHUF } },
    [SLP_OP_ROTR] = { { 1, 2, 2, Z4_SHUF } },
    /* (each with a move to a mask register) */
    [SLP_OP_BITS] = { { 2, 1, 6, Z4_IN }, { 2, 1, 6, Z4_IN }, { 2, 1, 6, Z4_IN } },
    [SLP_OP_LOAD_IF] = { { 2, 2, 9, Z4_VLOAD }, { 2, 2, 9, Z4_VLOAD }, { 2, 2, 9, Z4_VLOAD } },
    [SLP_OP_STORE_IF] = { { 2, 2, 1, Z4_VSTORE }, { 2, 2, 1, Z4_VSTORE }, { 2, 2, 1, Z4_VSTORE } },
};

/* Of Golden Cove and Raptor Cove, as servers have them (measured on a Xeon
 * Gold 6538Y+).  The units are its ports 0, 1, 5, 6 and 10, and those for
 * memory; the two dividers are none of them. */
#define GC_P0      0x0001     /* moves to general registers */
#define GC_P1      0x0002
#define GC_P5      0x0004     /* moves from general registers, shuffles */
#define GC_CMOV    0x0009
#define GC_SHIFT   0x000b
#define GC_INT     0x001f
#define GC_FMUL    0x0003     /* and compares */
#define GC_FADD    0x0006
#define GC_FP      0x0007     /* bitwise ops and blends */
#define GC_ZFP     0x0005     /* all on 512 bits */
#define GC_LOAD    0x00e0
#define GC_ZLOAD   0x0060
#define GC_STORE   0x0300
#define GC_ZSTORE  0x0100
#define GC_FDIV    0x0400     /* and square roots */

static const slp_op_cost_struct _gc_cost[SLP_OP_COUNT][3] = {
    [SLP_OP_LOAD] = { { 1, 1, 5, GC_LOAD }, { 1, 1, 7, GC_LOAD }, { 1, 1, 7, GC_LOAD } },
    [SLP_OP_STORE] = { { 1, 1, 1, GC_STORE }, { 1, 1, 1, GC_STORE }, { 1, 1, 1, GC_STORE } },
    [SLP_OP_MUL] = { { 1, 1, 3, GC_P1 }, { 1, 1, 4, GC_FMUL }, { 1, 1, 4, GC_FMUL } },
    [SLP_OP_SQR] = { { 1, 1, 3, GC_P1 }, { 1, 1, 4, GC_FMUL }, { 1, 1, 4, GC_FMUL } },
    [SLP_OP_MULLO] = { { 1, 1, 3, GC_P1 }, { 0 }, { 0 } },
    /* (the second by port 5) */
    [SLP_OP_MULHI] = { { 2, 1, 3, GC_P1 }, { 0 }, { 0 } },
    [SLP_OP_MULFULL] = { { 2, 1, 3, GC_P1 }, { 0 }, { 0 } },
    [SLP_OP_FMA] = { { 2, 1, 4, GC_P1 }, { 1, 1, 4, GC_FMUL }, { 1, 1, 4, GC_FMUL } },
    [SLP_OP_DIV] = { { 2, 10, 15, GC_P1 }, { 1, 3, 11, GC_FDIV }, { 1, 4, 14, GC_FDIV } },
    [SLP_OP_INV] = { { 2, 10, 15, GC_P1 }, { 1, 3, 11, GC_FDIV }, { 1, 4, 14, GC_FDIV } },
    [SLP_OP_REM] = { { 2, 10, 18, GC_P1 }, { 0 }, { 0 } },
    [SLP_OP_DIVREM] = { { 2, 10, 18, GC_P1 }, { 0 }, { 0 } },
    /* (13, and the moves, where the quotient is not used, as in the arithmetic of Z/nZ) */
    [SLP_OP_UDIVREM_2BY1] = { { 16, 13, 16, GC_INT }, { 0 }, { 0 } },
    [SLP_OP_SQRT] = { { 0 }, { 1, 3, 12, GC_FDIV }, { 1, 6, 18, GC_FDIV } },
    /* (on both units) */
    [SLP_OP_ROUND] = { { 0 }, { 1, 2, 8, GC_FMUL }, { 1, 2, 8, GC_FMUL } },
    [SLP_OP_FLOOR] = { { 0 }, { 1, 2, 8, GC_FMUL }, { 1, 2, 8, GC_FMUL } },
    [SLP_OP_CEIL] = { { 0 }, { 1, 2, 8, GC_FMUL }, { 1, 2, 8, GC_FMUL } },
    /* (of words, a compare and a cmov) */
    [SLP_OP_MIN] = { { 2, 1, 2, GC_CMOV }, { 3, 3, 5, GC_FP }, { 3, 3, 5, GC_FP } },
    [SLP_OP_MAX] = { { 2, 1, 2, GC_CMOV }, { 4, 5, 9, GC_FP }, { 4, 5, 9, GC_FP } },
    [SLP_OP_MUL_2EXP] = { { 1, 1, 1, GC_SHIFT }, { 2, 4, 4, GC_FMUL }, { 2, 2, 4, GC_FMUL } },
    [SLP_OP_DIV_2EXP] = { { 1, 1, 1, GC_SHIFT }, { 2, 4, 4, GC_FMUL }, { 2, 2, 4, GC_FMUL } },
    [SLP_OP_ROTL] = { { 1, 1, 1, GC_CMOV }, { 0 }, { 0 } },
    [SLP_OP_ROTR] = { { 1, 1, 1, GC_CMOV }, { 0 }, { 0 } },
    [SLP_OP_ADC] = { { 1, 1, 1, GC_CMOV }, { 0 }, { 0 } },
    [SLP_OP_SBB] = { { 1, 1, 1, GC_CMOV }, { 0 }, { 0 } },
    [SLP_OP_NEG] = { { 0 }, { 2, 3, 1, GC_FP }, { 2, 3, 1, GC_FP } },
    [SLP_OP_ABS] = { { 0 }, { 2, 3, 1, GC_FP }, { 2, 3, 1, GC_FP } },
    /* (with AVX-512, else two instructions) */
    [SLP_OP_FROM_WORD] = { { 0 }, { 0 }, { 1, 1, 4, GC_FMUL } },
    [SLP_OP_TO_WORD] = { { 0 }, { 0 }, { 1, 1, 4, GC_FMUL } },
    [SLP_OP_BROADCAST] = { { 0 }, { 1, 1, 3, GC_P5 }, { 1, 1, 3, GC_P5 } },
    [SLP_OP_EXTRACT] = { { 0 }, { 2, 2, 3, GC_P5 }, { 2, 2, 3, GC_P5 } },
    [SLP_OP_PERM] = { { 0 }, { 1, 1, 3, GC_P5 }, { 1, 1, 3, GC_P5 } },
    [SLP_OP_INSERT] = { { 0 }, { 2, 2, 3, GC_P5 }, { 2, 2, 3, GC_P5 } },
    [SLP_OP_SET_Z64] = { { 0 }, { 1, 2, 7, GC_P5 }, { 1, 1, 6, GC_P5 } },
    [SLP_OP_SET_BITS] = { { 0 }, { 1, 1, 2, GC_P5 }, { 1, 1, 2, GC_P5 } },
    [SLP_OP_GET_Z64] = { { 1, 1, 6, GC_P0 }, { 0 }, { 0 } },
    [SLP_OP_GET_BITS] = { { 1, 1, 2, GC_P0 }, { 0 }, { 0 } },
    [SLP_OP_EQ] = { { 1, 1, 1, GC_INT }, { 1, 1, 6, GC_P0 }, { 1, 1, 6, GC_P0 } },
    [SLP_OP_NE] = { { 1, 1, 1, GC_INT }, { 1, 1, 6, GC_P0 }, { 1, 1, 6, GC_P0 } },
    [SLP_OP_LT] = { { 1, 1, 1, GC_INT }, { 1, 1, 6, GC_P0 }, { 1, 1, 6, GC_P0 } },
    [SLP_OP_LE] = { { 1, 1, 1, GC_INT }, { 1, 1, 6, GC_P0 }, { 1, 1, 6, GC_P0 } },
    /* (a scalar by a mask register) */
    [SLP_OP_SEL] = { { 1, 1, 1, GC_CMOV }, { 2, 4, 2, GC_CMOV }, { 2, 4, 2, GC_CMOV } },
};

static const slp_op_cost_struct _gc_ymm_cost[SLP_OP_COUNT][3] = {
    [SLP_OP_DIV] = { { 0 }, { 1, 5, 11, GC_FDIV }, { 1, 8, 14, GC_FDIV } },
    [SLP_OP_INV] = { { 0 }, { 1, 5, 11, GC_FDIV }, { 1, 8, 14, GC_FDIV } },
    [SLP_OP_SQRT] = { { 0 }, { 1, 6, 12, GC_FDIV }, { 1, 12, 18, GC_FDIV } },
    [SLP_OP_EQ] = { { 1, 1, 1, GC_FMUL }, { 2, 1, 5, GC_FMUL }, { 2, 1, 5, GC_FMUL } },
    [SLP_OP_NE] = { { 1, 1, 1, GC_FMUL }, { 2, 1, 5, GC_FMUL }, { 2, 1, 5, GC_FMUL } },
    [SLP_OP_LT] = { { 2, 2, 2, GC_FMUL }, { 2, 1, 5, GC_FMUL }, { 2, 1, 5, GC_FMUL } },
    [SLP_OP_LE] = { { 2, 2, 2, GC_FMUL }, { 2, 1, 5, GC_FMUL }, { 2, 1, 5, GC_FMUL } },
    [SLP_OP_SEL] = { { 2, 1, 1, GC_FP }, { 1, 1, 2, GC_FP }, { 1, 1, 2, GC_FP } },
    /* (only of limbs) */
    [SLP_OP_LOAD] = { { 1, 1, 7, GC_LOAD } },
    [SLP_OP_STORE] = { { 1, 1, 1, GC_STORE } },
    [SLP_OP_ADD] = { { 1, 1, 1, GC_FP } },
    [SLP_OP_SUB] = { { 1, 1, 1, GC_FP } },
    [SLP_OP_AND] = { { 1, 1, 1, GC_FP } },
    [SLP_OP_OR] = { { 1, 1, 1, GC_FP } },
    [SLP_OP_XOR] = { { 1, 1, 1, GC_FP } },
    [SLP_OP_NEG] = { { 2, 1, 1, GC_FP } },
    [SLP_OP_NOT] = { { 2, 2, 1, GC_FP } },
    [SLP_OP_MUL] = { { 1, 1, 10, GC_P0 } },
    [SLP_OP_MULLO] = { { 1, 1, 10, GC_P0 } },
    [SLP_OP_ADC] = { { 4, 4, 3, GC_FP } },
    [SLP_OP_SBB] = { { 4, 4, 3, GC_FP } },
    [SLP_OP_MULHI] = { { 6, 6, 8, GC_FP } },
    [SLP_OP_MULFULL] = { { 8, 8, 8, GC_FP } },
    [SLP_OP_SQR] = { { 1, 1, 10, GC_P0 } },
    [SLP_OP_FMA] = { { 2, 1, 11, GC_P0 } },
    [SLP_OP_MUL_2EXP] = { { 1, 1, 1, GC_FMUL } },
    [SLP_OP_DIV_2EXP] = { { 1, 1, 1, GC_FMUL } },
    [SLP_OP_ROTL] = { { 1, 1, 1, GC_FMUL } },
    [SLP_OP_ROTR] = { { 1, 1, 1, GC_FMUL } },
    [SLP_OP_MIN] = { { 1, 1, 1, GC_FMUL } },
    [SLP_OP_MAX] = { { 1, 1, 1, GC_FMUL } },
    [SLP_OP_BROADCAST] = { { 2, 2, 5, GC_P5 } },
    [SLP_OP_EXTRACT] = { { 3, 2, 5, GC_P5 } },
    [SLP_OP_PERM] = { { 1, 1, 3, GC_P5 } },
    [SLP_OP_INSERT] = { { 4, 3, 5, GC_P5 } },
    /* (each with a move to a mask register, which takes the longest) */
    [SLP_OP_BITS] = { { 2, 1, 3, GC_P5 }, { 2, 1, 3, GC_P5 }, { 2, 1, 3, GC_P5 } },
    [SLP_OP_LOAD_IF] = { { 2, 1, 8, GC_P5 }, { 2, 1, 8, GC_P5 }, { 2, 1, 8, GC_P5 } },
    [SLP_OP_STORE_IF] = { { 2, 1, 1, GC_P5 }, { 2, 1, 1, GC_P5 }, { 2, 1, 1, GC_P5 } },
};

/* The same without AVX-512, for other processors of Intel too: a blend is three
 * instructions, and floats are scaled by many.  (Measured on that Xeon, with these
 * instructions alone.  Scalars are taken to be as with AVX-512.) */
static const slp_op_cost_struct _gc_avx2_cost[SLP_OP_COUNT][3] = {
    [SLP_OP_FROM_WORD] = { { 0 }, { 0 }, { 2, 1, 4, GC_FMUL } },
    [SLP_OP_TO_WORD] = { { 0 }, { 0 }, { 2, 1, 4, GC_FMUL } },
    [SLP_OP_DIV] = { { 0 }, { 1, 5, 11, GC_FDIV }, { 1, 8, 14, GC_FDIV } },
    [SLP_OP_INV] = { { 0 }, { 1, 5, 11, GC_FDIV }, { 1, 8, 14, GC_FDIV } },
    [SLP_OP_SQRT] = { { 0 }, { 1, 6, 12, GC_FDIV }, { 1, 12, 18, GC_FDIV } },
    [SLP_OP_EQ] = { { 1, 1, 1, GC_FMUL }, { 1, 1, 5, GC_FMUL }, { 1, 1, 5, GC_FMUL } },
    [SLP_OP_NE] = { { 1, 1, 1, GC_FMUL }, { 1, 1, 5, GC_FMUL }, { 1, 1, 5, GC_FMUL } },
    [SLP_OP_LT] = { { 2, 2, 2, GC_FMUL }, { 1, 1, 5, GC_FMUL }, { 1, 1, 5, GC_FMUL } },
    [SLP_OP_LE] = { { 2, 2, 2, GC_FMUL }, { 1, 1, 5, GC_FMUL }, { 1, 1, 5, GC_FMUL } },
    [SLP_OP_SEL] = { { 3, 3, 3, GC_FP }, { 3, 3, 3, GC_FP }, { 3, 3, 3, GC_FP } },
    /* (only of limbs) */
    [SLP_OP_LOAD] = { { 1, 1, 7, GC_LOAD } },
    [SLP_OP_STORE] = { { 1, 1, 1, GC_STORE } },
    [SLP_OP_ADD] = { { 1, 1, 1, GC_FP } },
    [SLP_OP_SUB] = { { 1, 1, 1, GC_FP } },
    [SLP_OP_AND] = { { 1, 1, 1, GC_FP } },
    [SLP_OP_OR] = { { 1, 1, 1, GC_FP } },
    [SLP_OP_XOR] = { { 1, 1, 1, GC_FP } },
    [SLP_OP_NEG] = { { 2, 1, 1, GC_FP } },
    [SLP_OP_NOT] = { { 2, 2, 1, GC_FP } },
    [SLP_OP_MUL] = { { 1, 1, 10, GC_P0 } },
    [SLP_OP_MULLO] = { { 1, 1, 10, GC_P0 } },
    [SLP_OP_ADC] = { { 7, 7, 4, GC_FP } },
    [SLP_OP_SBB] = { { 7, 7, 4, GC_FP } },
    [SLP_OP_MULHI] = { { 6, 6, 8, GC_FP } },
    [SLP_OP_MULFULL] = { { 8, 8, 8, GC_FP } },
    [SLP_OP_SQR] = { { 1, 1, 10, GC_P0 } },
    [SLP_OP_FMA] = { { 2, 1, 11, GC_P0 } },
    [SLP_OP_MUL_2EXP] = { { 1, 1, 1, GC_FMUL }, { 21, 13, 12, GC_FMUL }, { 21, 13, 12, GC_FMUL } },
    [SLP_OP_DIV_2EXP] = { { 1, 1, 1, GC_FMUL }, { 21, 13, 12, GC_FMUL }, { 21, 13, 12, GC_FMUL } },
    [SLP_OP_ROTL] = { { 3, 2, 2, GC_FMUL } },
    [SLP_OP_ROTR] = { { 3, 2, 2, GC_FMUL } },
    [SLP_OP_MIN] = { { 1, 1, 1, GC_FMUL } },
    [SLP_OP_MAX] = { { 1, 1, 1, GC_FMUL } },
    [SLP_OP_BROADCAST] = { { 2, 2, 5, GC_P5 } },
    [SLP_OP_EXTRACT] = { { 3, 2, 5, GC_P5 } },
    [SLP_OP_PERM] = { { 1, 1, 3, GC_P5 } },
    [SLP_OP_INSERT] = { { 3, 2, 5, GC_P5 } },
};

static const slp_op_cost_struct _gc_zmm_cost[SLP_OP_COUNT][3] = {
    [SLP_OP_LOAD] = { { 1, 1, 7, GC_ZLOAD }, { 1, 1, 7, GC_ZLOAD }, { 1, 1, 7, GC_ZLOAD } },
    [SLP_OP_STORE] = { { 1, 1, 1, GC_ZSTORE }, { 1, 1, 1, GC_ZSTORE }, { 1, 1, 1, GC_ZSTORE } },
    [SLP_OP_ADD] = { { 1, 1, 1, GC_ZFP }, { 1, 1, 4, GC_ZFP }, { 1, 1, 4, GC_ZFP } },
    [SLP_OP_SUB] = { { 1, 1, 1, GC_ZFP }, { 1, 1, 4, GC_ZFP }, { 1, 1, 4, GC_ZFP } },
    [SLP_OP_MUL] = { { 1, 1, 11, GC_P0 }, { 1, 1, 4, GC_ZFP }, { 1, 1, 4, GC_ZFP } },
    [SLP_OP_SQR] = { { 1, 1, 11, GC_P0 }, { 1, 1, 4, GC_ZFP }, { 1, 1, 4, GC_ZFP } },
    [SLP_OP_FMA] = { { 2, 3, 12, GC_ZFP }, { 1, 1, 4, GC_ZFP }, { 1, 1, 4, GC_ZFP } },
    [SLP_OP_DIV] = { { 0 }, { 1, 10, 17, GC_FDIV }, { 1, 16, 23, GC_FDIV } },
    [SLP_OP_INV] = { { 0 }, { 1, 10, 17, GC_FDIV }, { 1, 16, 23, GC_FDIV } },
    [SLP_OP_SQRT] = { { 0 }, { 1, 12, 20, GC_FDIV }, { 1, 24, 32, GC_FDIV } },
    [SLP_OP_ROUND] = { { 0 }, { 1, 2, 8, GC_ZFP }, { 1, 2, 8, GC_ZFP } },
    [SLP_OP_FLOOR] = { { 0 }, { 1, 2, 8, GC_ZFP }, { 1, 2, 8, GC_ZFP } },
    [SLP_OP_CEIL] = { { 0 }, { 1, 2, 8, GC_ZFP }, { 1, 2, 8, GC_ZFP } },
    [SLP_OP_FROM_WORD] = { { 0 }, { 0 }, { 1, 1, 4, GC_ZFP } },
    [SLP_OP_TO_WORD] = { { 0 }, { 0 }, { 1, 1, 4, GC_ZFP } },
    [SLP_OP_MIN] = { { 1, 1, 1, GC_P0 }, { 3, 3, 8, GC_ZFP }, { 3, 3, 8, GC_ZFP } },
    [SLP_OP_MAX] = { { 1, 1, 1, GC_P0 }, { 4, 5, 12, GC_ZFP }, { 4, 5, 12, GC_ZFP } },
    [SLP_OP_MUL_2EXP] = { { 1, 1, 1, GC_P0 }, { 2, 4, 4, GC_ZFP }, { 2, 2, 4, GC_ZFP } },
    [SLP_OP_DIV_2EXP] = { { 1, 1, 1, GC_P0 }, { 2, 4, 4, GC_ZFP }, { 2, 2, 4, GC_ZFP } },
    [SLP_OP_NEG] = { { 2, 1, 1, GC_ZFP }, { 2, 3, 2, GC_P5 }, { 2, 3, 2, GC_P5 } },
    [SLP_OP_ABS] = { { 0 }, { 2, 3, 2, GC_P5 }, { 2, 3, 2, GC_P5 } },
    [SLP_OP_EQ] = { { 2, 2, 4, GC_P5 }, { 2, 2, 4, GC_P5 }, { 2, 2, 4, GC_P5 } },
    [SLP_OP_NE] = { { 2, 2, 4, GC_P5 }, { 2, 2, 4, GC_P5 }, { 2, 2, 4, GC_P5 } },
    [SLP_OP_LT] = { { 2, 2, 4, GC_P5 }, { 2, 2, 4, GC_P5 }, { 2, 2, 4, GC_P5 } },
    [SLP_OP_LE] = { { 2, 2, 4, GC_P5 }, { 2, 2, 4, GC_P5 }, { 2, 2, 4, GC_P5 } },
    [SLP_OP_SEL] = { { 2, 1, 1, GC_ZFP }, { 1, 1, 1, GC_ZFP }, { 1, 1, 1, GC_ZFP } },
    [SLP_OP_AND] = { { 1, 1, 1, GC_ZFP }, { 1, 1, 1, GC_ZFP }, { 1, 1, 1, GC_ZFP } },
    [SLP_OP_OR] = { { 1, 1, 1, GC_ZFP }, { 1, 1, 1, GC_ZFP }, { 1, 1, 1, GC_ZFP } },
    [SLP_OP_XOR] = { { 1, 1, 1, GC_ZFP }, { 1, 1, 1, GC_ZFP }, { 1, 1, 1, GC_ZFP } },
    [SLP_OP_NOT] = { { 2, 2, 1, GC_P5 }, { 1, 1, 1, GC_ZFP }, { 1, 1, 1, GC_ZFP } },
    /* (only of limbs) */
    [SLP_OP_MULLO] = { { 1, 1, 11, GC_P0 } },
    [SLP_OP_ADC] = { { 4, 4, 3, GC_ZFP } },
    [SLP_OP_SBB] = { { 4, 4, 3, GC_ZFP } },
    [SLP_OP_MULHI] = { { 6, 6, 10, GC_ZFP } },
    [SLP_OP_MULFULL] = { { 8, 8, 10, GC_ZFP } },
    [SLP_OP_ROTL] = { { 1, 1, 1, GC_P0 } },
    [SLP_OP_ROTR] = { { 1, 1, 1, GC_P0 } },
    [SLP_OP_BROADCAST] = { { 2, 2, 5, GC_P5 } },
    [SLP_OP_EXTRACT] = { { 3, 2, 5, GC_P5 } },
    [SLP_OP_PERM] = { { 1, 1, 3, GC_P5 } },
    [SLP_OP_INSERT] = { { 4, 3, 5, GC_P5 } },
    /* (each with a move to a mask register, which takes the longest) */
    [SLP_OP_BITS] = { { 2, 1, 3, GC_P5 }, { 2, 1, 3, GC_P5 }, { 2, 1, 3, GC_P5 } },
    [SLP_OP_LOAD_IF] = { { 2, 1, 8, GC_P5 }, { 2, 1, 8, GC_P5 }, { 2, 1, 8, GC_P5 } },
    [SLP_OP_STORE_IF] = { { 2, 1, 1, GC_P5 }, { 2, 1, 1, GC_P5 }, { 2, 1, 1, GC_P5 } },
};

/* Of limbs of 64 bits, what differs: vpcmpeqq, vpcmpgtq, vpminuq and vpmaxuq take a
 * cycle longer, by half of the units.  Without AVX-512 compares are signed, and so take
 * two flips of the top bit too, by a mask made for each in two instructions, and min and
 * max a compare and a blend.  Products are
 * by those of halves (whose shifts are counted, though those of constants are made
 * before a loop), but for the low ones with AVX-512. */
static const slp_op_cost_struct _zen4_ymm_cost64[SLP_OP_COUNT] = {
    [SLP_OP_EQ] = { 1, 1, 2, Z4_FADD },
    [SLP_OP_NE] = { 1, 1, 2, Z4_FADD },
    [SLP_OP_LT] = { 5, 5, 4, Z4_FP },
    [SLP_OP_LE] = { 5, 5, 4, Z4_FP },
    [SLP_OP_MIN] = { 6, 6, 5, Z4_FP },
    [SLP_OP_MAX] = { 6, 6, 5, Z4_FP },
    [SLP_OP_ADC] = { 13, 13, 7, Z4_FP },
    [SLP_OP_SBB] = { 13, 13, 7, Z4_FP },
    [SLP_OP_MUL] = { 8, 8, 7, Z4_FP },
    [SLP_OP_MULLO] = { 8, 8, 7, Z4_FP },
    [SLP_OP_SQR] = { 5, 5, 6, Z4_FP },
    [SLP_OP_FMA] = { 9, 9, 8, Z4_FP },
    [SLP_OP_MULHI] = { 13, 13, 9, Z4_FP },
    [SLP_OP_MULFULL] = { 15, 15, 10, Z4_FP },
};

static const slp_op_cost_struct _zen4_evex_cost64[SLP_OP_COUNT] = {
    [SLP_OP_EQ] = { 1, 1, 2, Z4_FADD },
    [SLP_OP_NE] = { 1, 1, 2, Z4_FADD },
    [SLP_OP_LT] = { 2, 2, 4, Z4_FADD },
    [SLP_OP_LE] = { 2, 2, 4, Z4_FADD },
    [SLP_OP_MIN] = { 1, 1, 2, Z4_FADD },
    [SLP_OP_MAX] = { 1, 1, 2, Z4_FADD },
    [SLP_OP_MULHI] = { 13, 13, 9, Z4_FP },
    [SLP_OP_MULFULL] = { 16, 15, 10, Z4_FP },
    [SLP_OP_MADD52LO] = { 1, 1, 4, Z4_FMUL },
    [SLP_OP_MADD52HI] = { 1, 1, 4, Z4_FMUL },
};

static const slp_op_cost_struct _zen4_zmm_cost64[SLP_OP_COUNT] = {
    [SLP_OP_MIN] = { 1, 2, 2, Z4_FADD },
    [SLP_OP_MAX] = { 1, 2, 2, Z4_FADD },
    [SLP_OP_MULHI] = { 13, 26, 9, Z4_FP },
    [SLP_OP_MULFULL] = { 16, 30, 10, Z4_FP },
    [SLP_OP_MADD52LO] = { 1, 2, 4, Z4_FMUL },
    [SLP_OP_MADD52HI] = { 1, 2, 4, Z4_FMUL },
};

/* (vpminuq and vpmaxuq take three cycles, by one port, and vpmullq 15 and is three
   instructions, of 256 or 512 bits) */
static const slp_op_cost_struct _gc_ymm_cost64[SLP_OP_COUNT] = {
    [SLP_OP_LT] = { 2, 2, 4, GC_FMUL },
    [SLP_OP_LE] = { 2, 2, 4, GC_FMUL },
    [SLP_OP_MIN] = { 1, 1, 3, GC_P0 },
    [SLP_OP_MAX] = { 1, 1, 3, GC_P0 },
    [SLP_OP_MUL] = { 3, 3, 15, GC_FMUL },
    [SLP_OP_MULLO] = { 3, 3, 15, GC_FMUL },
    [SLP_OP_SQR] = { 3, 3, 15, GC_FMUL },
    [SLP_OP_FMA] = { 4, 4, 16, GC_FP },
    [SLP_OP_MULHI] = { 13, 13, 11, GC_FP },
    [SLP_OP_MULFULL] = { 16, 15, 12, GC_FP },
    [SLP_OP_MADD52LO] = { 1, 1, 4, GC_FMUL },
    [SLP_OP_MADD52HI] = { 1, 1, 4, GC_FMUL },
};

static const slp_op_cost_struct _gc_avx2_cost64[SLP_OP_COUNT] = {
    [SLP_OP_LT] = { 5, 5, 5, GC_FP },
    [SLP_OP_LE] = { 5, 5, 5, GC_FP },
    [SLP_OP_MIN] = { 8, 8, 8, GC_FP },
    [SLP_OP_MAX] = { 8, 8, 8, GC_FP },
    [SLP_OP_ADC] = { 13, 13, 8, GC_FP },
    [SLP_OP_SBB] = { 13, 13, 8, GC_FP },
    [SLP_OP_MUL] = { 8, 8, 9, GC_FP },
    [SLP_OP_MULLO] = { 8, 8, 9, GC_FP },
    [SLP_OP_SQR] = { 5, 5, 8, GC_FP },
    [SLP_OP_FMA] = { 9, 9, 10, GC_FP },
    [SLP_OP_MULHI] = { 13, 13, 11, GC_FP },
    [SLP_OP_MULFULL] = { 15, 15, 12, GC_FP },
};

static const slp_op_cost_struct _gc_zmm_cost64[SLP_OP_COUNT] = {
    [SLP_OP_MIN] = { 1, 1, 3, GC_P0 },
    [SLP_OP_MAX] = { 1, 1, 3, GC_P0 },
    [SLP_OP_MUL] = { 3, 3, 15, GC_ZFP },
    [SLP_OP_MULLO] = { 3, 3, 15, GC_ZFP },
    [SLP_OP_SQR] = { 3, 3, 15, GC_ZFP },
    [SLP_OP_FMA] = { 4, 4, 16, GC_ZFP },
    [SLP_OP_MULHI] = { 13, 13, 11, GC_ZFP },
    [SLP_OP_MULFULL] = { 16, 15, 12, GC_ZFP },
    [SLP_OP_MADD52LO] = { 1, 1, 4, GC_ZFP },
    [SLP_OP_MADD52HI] = { 1, 1, 4, GC_ZFP },
};

/* Loads, stores, and these by a mask, of vectors of limbs from and to elements of
 * 16 bits, and of 8 (the latencies longer than those of whole vectors by as much
 * as was measured): shuffles, and without AVX-512, stores by two or three of them. */
static const slp_op_cost_struct _zen4_narrow[4][2] = {
    { { 1, 1, 9, Z4_SHUF }, { 1, 1, 9, Z4_SHUF } },
    { { 3, 2, 1, Z4_SHUF }, { 4, 4, 1, Z4_SHUF } }
};

static const slp_op_cost_struct _zen4_evex_narrow[4][2] = {
    { { 1, 1, 9, Z4_SHUF }, { 1, 1, 9, Z4_SHUF } },
    { { 1, 1, 1, Z4_VSTORE }, { 1, 1, 1, Z4_VSTORE } },
    /* (each with a move to a mask register) */
    { { 2, 1, 9, Z4_IN }, { 2, 1, 9, Z4_IN } },
    { { 2, 1, 1, Z4_VSTORE }, { 2, 1, 1, Z4_VSTORE } }
};

/* (the stores take half as long as those of whole vectors) */
static const slp_op_cost_struct _zen4_zmm_narrow[4][2] = {
    { { 1, 2, 11, Z4_SHUF }, { 1, 2, 11, Z4_SHUF } },
    { { 1, 2, 1, Z4_SHUF }, { 1, 2, 1, Z4_SHUF } },
    { { 2, 2, 11, Z4_SHUF }, { 2, 2, 11, Z4_SHUF } },
    { { 2, 2, 1, Z4_SHUF }, { 2, 2, 1, Z4_SHUF } }
};

/* (the moves to mask registers are by the same port) */
static const slp_op_cost_struct _gc_narrow[4][2] = {
    { { 1, 1, 9, GC_P5 }, { 1, 1, 9, GC_P5 } },
    { { 1, 1, 1, GC_P5 }, { 1, 1, 1, GC_P5 } },
    { { 2, 2, 9, GC_P5 }, { 2, 2, 9, GC_P5 } },
    { { 2, 2, 1, GC_P5 }, { 2, 2, 1, GC_P5 } }
};

static const slp_op_cost_struct _gc_avx2_narrow[4][2] = {
    { { 1, 1, 9, GC_P5 }, { 1, 1, 9, GC_P5 } },
    { { 3, 2, 1, GC_P5 }, { 4, 3, 1, GC_P5 } }
};

static const slp_op_cost_struct _gc_zmm_narrow[4][2] = {
    { { 1, 1, 9, GC_P5 }, { 1, 1, 9, GC_P5 } },
    { { 1, 2, 1, GC_P5 }, { 1, 2, 1, GC_P5 } },
    { { 2, 2, 9, GC_P5 }, { 2, 2, 9, GC_P5 } },
    { { 2, 3, 1, GC_P5 }, { 2, 3, 1, GC_P5 } }
};

/* (the window and what an if costs that is predicted were not measured) */
#define ZEN4_REST { { 1, 1, 1, Z4_INT }, { 1, 1, 3, Z4_FADD }, { 1, 1, 3, Z4_FADD } }
#define GC_REST { { 1, 1, 1, GC_INT }, { 1, 1, 2, GC_FADD }, { 1, 1, 2, GC_FADD } }

/* (vminpd and its likes alone, of up to 256 bits) */
#define ZEN4_MIN { 1, 1, 2, Z4_FADD }
#define GC_MIN { 1, 1, 4, GC_FMUL }

/* (vpmuludq of up to 256 bits) */
#define ZEN4_HALF { 1, 1, 3, Z4_FMUL }
#define GC_HALF { 1, 1, 5, GC_FMUL }

/* The third cache and the memory, by loops of one thread over arrays of 2^11 to 2^26
 * elements of Z/nZ of 8, 16 and 32 bits (2026-12-26), on a 7950X3D and a Xeon
 * 6538Y+.  (Zen 4 has mostly 32 MB of the third cache for 8 cores, that one 96 for
 * half of its cores.  Its rate is that of the hardware: loops reached 24, but were
 * then partly held up by what they do themselves.) */
#define MIB 1048576.0
#define ZEN4_MEMORY { { 1 * MIB, 32, 32 }, { 32 * MIB, 9.5, 4.7 } }
#define GC_MEMORY { { 2 * MIB, 6.4, 6.4 }, { 60 * MIB, 4.3, 4.3 } }

/* (Loops of 31 KB run as fast as short ones, 4.5 instructions a cycle, those of 35 KB
 * and more at 2.4, of 6.6 bytes each; _slp_cost counts six of seven of these.) */
#define ZEN4_BODY 4300, 0.48

/* (Sums of n products, squares of differences or elements of Z/nZ, one after the other, n
 * from 8 to 128, 2026-12-28: this fits best on both.  Without it, and the copies of
 * registers, such took up to a third longer than estimated for n = 32.) */
#define X86_ENTER 6

/* (Loops of imul or mulx, add, adc and lea on Zen 4: of the four units for words, an imul
 * takes about 2.1 cycles in all, or 3.4 where carries are added up as well, and a mulx
 * from 4.4 to 5.  One more cycle of any unit for an imul is in the table.) */
#define ZEN4_CROWD 1

static const slp_machine_struct *
_machine(const slp_target_struct * t)
{
    static const slp_machine_struct zen4 = { 6, 14, 14, 2, { 33, 40 }, 8, 320, 200, 0, 2,
        ZEN4_REST, _zen4_cost, _zen4_ymm_cost, 1, 0, { ZEN4_MIN, ZEN4_MIN }, _zen4_narrow, 0, ZEN4_MEMORY,
        _zen4_ymm_cost64, 1, ZEN4_HALF, ZEN4_CROWD, 1, 3, ZEN4_BODY, 1, X86_ENTER };
    static const slp_machine_struct zen4_evex = { 6, 30, 14, 2, { 33, 40 }, 8, 320, 200, 0, 2,
        ZEN4_REST, _zen4_cost, _zen4_evex_cost, 1, 1, { ZEN4_MIN, ZEN4_MIN }, _zen4_evex_narrow, 0, ZEN4_MEMORY,
        _zen4_evex_cost64, 0, ZEN4_HALF, ZEN4_CROWD, 1, 3, ZEN4_BODY, 1, X86_ENTER };
    static const slp_machine_struct zen4_zmm = { 6, 30, 14, 2, { 33, 40 }, 8, 320, 200, 0, 2,
        ZEN4_REST, _zen4_cost, _zen4_zmm_cost, 1, 1, { ZEN4_MIN, { 1, 2, 2, Z4_FADD } },
        _zen4_zmm_narrow, 0, ZEN4_MEMORY, _zen4_zmm_cost64, 0, { 1, 2, 3, Z4_FMUL }, ZEN4_CROWD, 1, 3, ZEN4_BODY, 1, X86_ENTER };
    static const slp_machine_struct gc = { 6, 30, 14, 2, { 27, 40 }, 7, 128, 300, 0, 2,
        GC_REST, _gc_cost, _gc_ymm_cost, 1, 1, { GC_MIN, GC_MIN }, _gc_narrow, 0, GC_MEMORY,
        _gc_ymm_cost64, 0, GC_HALF, 0, 1, 3, 0, 0, 1, X86_ENTER };
    static const slp_machine_struct gc_avx2 = { 6, 14, 14, 2, { 27, 40 }, 7, 128, 300, 0, 2,
        GC_REST, _gc_cost, _gc_avx2_cost, 1, 0, { GC_MIN, GC_MIN }, _gc_avx2_narrow, 0, GC_MEMORY,
        _gc_avx2_cost64, 1, GC_HALF, 0, 1, 3, 0, 0, 1, X86_ENTER };
    static const slp_machine_struct gc_zmm = { 6, 30, 14, 2, { 27, 40 }, 7, 128, 300, 0, 2,
        GC_REST, _gc_cost, _gc_zmm_cost, 1, 1, { GC_MIN, { 1, 1, 4, GC_ZFP } }, _gc_zmm_narrow, 0, GC_MEMORY,
        _gc_zmm_cost64, 0, { 1, 1, 5, GC_ZFP }, 0, 1, 3, 0, 0, 1, X86_ENTER };
    int zmm = (_slp_x86_vec(t) == 64);

    if (t != NULL && (t->features & SLP_X86_EVEX) != SLP_X86_EVEX
            && (t->model == SLP_MODEL_GOLDEN_COVE || t->model == SLP_MODEL_INTEL))
        return &gc_avx2;
    if (t == NULL || (t->features & SLP_X86_EVEX) != SLP_X86_EVEX)
        return &zen4;
    if (t->model == SLP_MODEL_GOLDEN_COVE)
        return zmm ? &gc_zmm : &gc;
    return (zmm && t->model == SLP_MODEL_ZEN4) ? &zen4_zmm : &zen4_evex;
}

/* (on Golden Cove 512 bits are nearly always best; of other models, the costs
   with them are not known) */
static int
_two_widths(const slp_target_struct * t)
{
    return (t->features & SLP_X86_EVEX) == SLP_X86_EVEX && t->vector_bits == 0
        && t->model == SLP_MODEL_ZEN4;
}

static int
_constant(unsigned op)
{
    return op == X86M_MOVI || op == X86M_VZERO || op == X86M_VSIGN || op == X86M_VNOSIGN
        || op == X86M_VONES;
}

/* (the others are tied, or write the flags, as andn) */
static int
_remake(unsigned op)
{
    return op == X86M_LEA || op == X86M_LEAX || op == X86M_LEAS
        || op == X86M_SHLX || op == X86M_SHRX || op == X86M_SARX
        || op == X86M_RORX || op == X86M_MOVZX;
}

const slp_backend_struct _slp_x86_backend = {
    _slp_x86_mop_info, X86M_END, _gpr, sizeof(_gpr), _fpr, sizeof(_fpr), 14, SLP_X86_EVEX, _reg_name, _cond_name,
    X86M_SETCC, X86_NE, X86_B, X86_O, _slp_x86_no_flags, _slp_x86_narrow, _test, _negate,
    _carries, _wide, _enters, _lanes, _machine, _two_widths, _slp_x86_isel, _slp_x86_fold, _slp_x86_peep, _slp_x86_folded,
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
    unsigned frame;             /* bytes of the words for the functions
                                   called (at rsp), and of the slots after
                                   them, below the saved registers */
    unsigned align;             /* what rsp is made a multiple of, if vectors
                                   are in slots, else 0; then the rsp before
                                   that is kept above the slots, and above it
                                   is a word of scratch */
    int vex;                    /* xmm registers are moved by VEX (AVX)
                                   ops, as the program has doubles */
    int ymm;                    /* some are ymm registers, */
    int zmm;                    /* ... or zmm registers, not ymm */
    unsigned k1;                /* the register k1 was last set from, and has
                                   the low bits of, or X86_NOREG */
}
x86_emit_struct;

/* where the next instruction goes */
#define AT(b) ((b)->data + (b)->len)

/* Appends kmovw k1, r, if k1 is not that already. */
static void
_kmov(x86_emit_struct * e, unsigned r)
{
    if (e->k1 != r)
        e->b->len += x86_vex(AT(e->b), X86_KMOVW_KR, 1, 0, r);
    e->k1 = r;
}

/* The op on ymm registers, or on zmm registers, of one on xmm registers. */
static uint32_t
_packed(uint32_t op, int single, int zmm)
{
    op = x86_packed(op, single);
    return zmm ? x86_zmm(op) : op;
}

/* Appends all ones in xmm register d, or in a vector of vec bytes: by vpternlogd,
 * which may wait for what was in d, unless that is made 0 before. */
static void
_ones(x86_emit_struct * e, unsigned d, int vec)
{
    slp_buf_ptr b = e->b;

    if ((vec == 64 || d >= 16) && (_slp_tune(e->m->model) & SLP_TUNE_ONES_WAIT))
        b->len += x86_vx(AT(b), X86_VXORPS, d, d, d);
    b->len += (vec == 64) ? x86_vones_z(AT(b), d) : (vec != 0) ? x86_vones_y(AT(b), d) : x86_vones(AT(b), d);
}

/* Appends all ones in the lanes of vector d (of vec bytes, and lanes of 32 bits if
 * single) that k1 has set, else 0.  This too may wait for what was in d. */
static void
_mask_lanes(x86_emit_struct * e, unsigned d, int single, int vec)
{
    slp_buf_ptr b = e->b;
    uint32_t op = single ? x86_sized(X86_VPMOVM2Q, 32) : X86_VPMOVM2Q;

    if (_slp_tune(e->m->model) & SLP_TUNE_MASK_WAITS)
        b->len += x86_vx(AT(b), X86_VXORPS, d, d, d);
    b->len += x86_evex(AT(b), (vec == 64) ? x86_zmm(op) : op, d, 0, 1, 0);
}

/* Slot k. */
static x86_mem
_slot(const x86_emit_struct * e, slong k)
{
    FLINT_ASSERT(k >= 0 && k < e->m->nr_slot + e->m->nr_out);
    /* (a word for the functions called: see _slp_share_slots) */
    if (k >= e->m->nr_slot)
        return x86_addr(X86_RSP, X86_NOREG, 0, (int32_t) (8 * (k - e->m->nr_slot)));
    return x86_addr(X86_RSP, X86_NOREG, 0, (int32_t) (8 * (e->m->nr_out + k)));
}

/* Word k of the area for a function: that of the caller, in a function, above
 * the return address, or that at rsp, for those called. */
static x86_mem
_in_word(const x86_emit_struct * e, slong k)
{
    return x86_addr(X86_RSP, X86_NOREG, 0, (int32_t) (e->frame + 8 + 8 * k));
}

static x86_mem
_out_word(slong k)
{
    return x86_addr(X86_RSP, X86_NOREG, 0, (int32_t) (8 * k));
}

/* The register of operand k of x: a GPR, flags, or an xmm register (its
 * number, from 0). */
static unsigned
_reg(const x86_emit_struct * e, slp_mins_srcptr x, slong k)
{
    const slp_vreg_struct * v = e->m->vreg + e->m->opnd[x->opnd + k];

    FLINT_ASSERT(v->reg != SLP_NOREG);
    FLINT_ASSERT(v->cls != SLP_RC_GPR || (v->reg < 16 && (v->reg != X86_RSP || (v->flags & SLP_VREG_ZERO))));
    FLINT_ASSERT(v->cls != SLP_RC_FPR || (v->reg >= SLP_FPR0 && v->reg < SLP_FPR0 + 32));
    return (v->cls == SLP_RC_FPR) ? v->reg - SLP_FPR0 : v->reg;
}

/* Whether operand k of x is an xmm register. */
static int
_is_x(const x86_emit_struct * e, slp_mins_srcptr x, slong k)
{
    return e->m->vreg[e->m->opnd[x->opnd + k]].cls == SLP_RC_FPR;
}

/* rsp -= n.  One word in each _STEP bytes is stored to, in order, so that a
 * stack that is too small ends in its guard page, not past it: _STEP is a page
 * less what rsp may be aligned down by, and more.  (No argument is in r11.) */
#define _STEP 3968
static void
_rsp_down(slp_buf_ptr b, unsigned n)
{
    if (n >= _STEP)
    {
        size_t at;

        b->len += x86_mov_ri(AT(b), X86_R11, n / _STEP);
        at = b->len;
        b->len += x86_ri(AT(b), X86_SUBI, X86_RSP, _STEP);
        b->len += x86_rm(AT(b), X86_MOV, X86_R11, x86_addr(X86_RSP, X86_NOREG, 0, 0));
        b->len += x86_ri(AT(b), X86_SUBI, X86_R11, 1);
        b->len += x86_jcc8(AT(b), X86_NE, (int32_t) at - (int32_t) (b->len + 2));
        n %= _STEP;
    }
    if (n != 0)
        b->len += x86_ri(AT(b), X86_SUBI, X86_RSP, (int32_t) n);
}

/* The same for a function, in which any register may hold an argument. */
static void
_func_down(slp_buf_ptr b, unsigned n)
{
    FLINT_ASSERT(n <= 8 * SLP_FUNC_SLOTS);
    for (; n >= _STEP; n -= _STEP)
    {
        b->len += x86_ri(AT(b), X86_SUBI, X86_RSP, _STEP);
        b->len += x86_rm(AT(b), X86_MOV, X86_R11, x86_addr(X86_RSP, X86_NOREG, 0, 0));
    }
    if (n != 0)
        b->len += x86_ri(AT(b), X86_SUBI, X86_RSP, (int32_t) n);
}

static void
_epilogue(x86_emit_struct * e)
{
    slp_buf_ptr b = e->b;
    int k;

    if (e->align != 0)
        b->len += x86_rm(AT(b), X86_LOAD, X86_RSP, x86_addr(X86_RSP, X86_NOREG, 0, (int32_t) e->frame));
    else if (e->frame != 0)
        b->len += x86_ri(AT(b), X86_ADDI, X86_RSP, (int32_t) e->frame);
    for (k = e->nr_save - 1; k >= 0; k--)
        b->len += x86_pop(AT(b), e->save[k]);
    /* (what is returned is in the low halves) */
    if (e->ymm)
        b->len += x86_vzeroupper(AT(b));
    b->len += x86_ret(AT(b));
}

/* d = s, registers */
static void
_mov(slp_buf_ptr b, unsigned d, unsigned s)
{
    b->len += x86_rr(AT(b), X86_MOV, s, d);
}

/* xmm d = xmm s */
static void
_movx(slp_buf_ptr b, unsigned d, unsigned s)
{
    b->len += x86_vmovaps_x(AT(b), d, s);
}

/* Moves the returned doubles, in xmm r0 and r1 (or -1), to xmm0 and
 * xmm1. */
static void
_ret_movesx(slp_buf_ptr b, int r0, int r1)
{
    if (r1 < 0)
    {
        if (r0 > 0)
            _movx(b, 0, r0);
    }
    else if (r0 == 1 && r1 == 0)
    {
        _movx(b, _XMM_CYCLE, 0);
        _movx(b, 0, 1);
        _movx(b, 1, _XMM_CYCLE);
    }
    else if (r1 == 0)
    {
        _movx(b, 1, 0);
        _movx(b, 0, r0);
    }
    else
    {
        if (r0 != 0)
            _movx(b, 0, r0);
        if (r1 != 1)
            _movx(b, 1, r1);
    }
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

/* A location of a copy: a GPR below 16, xmm register k as SLP_FPR0 + k
 * (xmm15, for breaking cycles, as _LOC_C), or slot k as _LOC_S + k, with
 * _LOC_W added if it and those after it hold a vector. */
#define _LOC_C (SLP_FPR0 + _XMM_CYCLE)
#define _LOC_S 64
#define _LOC_W (UINT32_C(1) << 24)

static uint32_t
_loc(const x86_emit_struct * e, slp_mins_srcptr x, slong k)
{
    const slp_vreg_struct * v = e->m->vreg + e->m->opnd[x->opnd + k];

    if (v->spill != SLP_NONE)
        return (_LOC_S + v->spill) | ((v->flags & SLP_VREG_WIDE) ? _LOC_W : 0);
    (void) _reg(e, x, k);
    return v->reg;
}

/* xmm x = [m], or [m] = xmm x (VEX ops if e->vex) */
static void
_ldx(const x86_emit_struct * e, unsigned x, x86_mem m)
{
    slp_buf_ptr b = e->b;

    if (e->vex)
        b->len += x86_vx_m(AT(b), X86_VMOVSD_XM, x, 0, m);
    else
        b->len += x86_rm(AT(b), X86_MOVQ_XM, x, m);
}

static void
_stx(const x86_emit_struct * e, unsigned x, x86_mem m)
{
    slp_buf_ptr b = e->b;

    if (e->vex)
        b->len += x86_vx_m(AT(b), X86_VMOVSD_MX, x, 0, m);
    else
        b->len += x86_rm(AT(b), X86_MOVQ_MX, x, m);
}

/* ymm x = [m], or [m] = ymm x (zmm if e->zmm) */
static void
_ldy(const x86_emit_struct * e, unsigned x, x86_mem m)
{
    e->b->len += x86_vx_m(AT(e->b), _packed(X86_VMOVSD_XM, 0, e->zmm), x, 0, m);
}

static void
_sty(const x86_emit_struct * e, unsigned x, x86_mem m)
{
    e->b->len += x86_vx_m(AT(e->b), _packed(X86_VMOVSD_MX, 0, e->zmm), x, 0, m);
}

/* d = s, for locations; from slot to slot through xmm14.  Between a slot and
 * a register or another slot, what is moved is of the size of the slot; from
 * an xmm register to another, all of the ymm (or zmm) register if wide. */
static void
_move(const x86_emit_struct * e, uint32_t d, uint32_t s, int wide)
{
    slp_buf_ptr b = e->b;

    FLINT_ASSERT(d != s);
    if ((d | s) & _LOC_W)
    {
        unsigned x = ((s < _LOC_S) ? s : (d < _LOC_S) ? d : SLP_FPR0 + _XMM_MOVE) - SLP_FPR0;

        FLINT_ASSERT(x < 32);
        FLINT_ASSERT(s < _LOC_S || d < _LOC_S || (d & s & _LOC_W));
        if (s >= _LOC_S)
            _ldy(e, x, _slot(e, (slong) (s & ~_LOC_W) - _LOC_S));
        if (d >= _LOC_S)
            _sty(e, x, _slot(e, (slong) (d & ~_LOC_W) - _LOC_S));
    }
    else if (d < SLP_FPR0)
    {
        if (s < SLP_FPR0)
            _mov(b, d, s);
        else if (s < _LOC_S)
            b->len += e->vex ? x86_vx(AT(b), X86_VMOVQ_RX, s - SLP_FPR0, 0, d)
                             : x86_rr(AT(b), X86_MOVQ_RX, s - SLP_FPR0, d);
        else
            b->len += x86_rm(AT(b), X86_LOAD, d, _slot(e, s - _LOC_S));
    }
    else if (d < _LOC_S)
    {
        if (s < SLP_FPR0)
            b->len += e->vex ? x86_vx(AT(b), X86_VMOVQ_XR, d - SLP_FPR0, 0, s)
                             : x86_rr(AT(b), X86_MOVQ_XR, d - SLP_FPR0, s);
        else if (s < _LOC_S)
        {
            FLINT_ASSERT(e->vex);
            if (wide && e->zmm)
                b->len += x86_vmovaps_z(AT(b), d - SLP_FPR0, s - SLP_FPR0);
            else if (wide)
                b->len += x86_vmovaps_y(AT(b), d - SLP_FPR0, s - SLP_FPR0);
            else
                _movx(b, d - SLP_FPR0, s - SLP_FPR0);
        }
        else
            _ldx(e, d - SLP_FPR0, _slot(e, s - _LOC_S));
    }
    else
    {
        if (s < SLP_FPR0)
            b->len += x86_rm(AT(b), X86_MOV, s, _slot(e, d - _LOC_S));
        else if (s < _LOC_S)
            _stx(e, s - SLP_FPR0, _slot(e, d - _LOC_S));
        else
        {
            _ldx(e, _XMM_MOVE, _slot(e, s - _LOC_S));
            _stx(e, _XMM_MOVE, _slot(e, d - _LOC_S));
        }
    }
}

/* Sets register dst[k] to what src[k] holds, for all k at once, with each
 * cycle broken by xchg (which leaves the flags alone), or if it is longer than
 * LONG, by xmm15, in fewer uops. */
#define LONG 4
static void
_parallel_copy(const x86_emit_struct * e, uint32_t * dst, uint32_t * src, slong n)
{
    slp_move_struct mv[512];
    slong k, nr = _slp_pcopy_order(mv, dst, src, n, _LOC_C, LONG);

    for (k = 0; k < nr; k++)
    {
        if (mv[k].swap)
            e->b->len += x86_xchg(AT(e->b), mv[k].dst, mv[k].src);
        else
            _move(e, mv[k].dst, mv[k].src, 0);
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

/* Whether operand k of x is a vector. */
static int
_is_wide(const x86_emit_struct * e, slp_mins_srcptr x, slong k)
{
    return (e->m->vreg[e->m->opnd[x->opnd + k]].flags & SLP_VREG_WIDE) != 0;
}

/* Loads word k of the arguments passed on the stack into operand 0 of x. */
static void
_stack_arg(x86_emit_struct * e, slp_mins_srcptr x, slong k)
{
    slp_buf_ptr b = e->b;
    x86_mem old = x86_addr(X86_RSP, X86_NOREG, 0, (int32_t) e->frame);
    x86_mem tmp = x86_addr(X86_RSP, X86_NOREG, 0, (int32_t) e->frame + 8);
    /* (above the return address and the saved registers) */
    int32_t at = (int32_t) (8 * e->nr_save + 8 + 8 * k);
    unsigned d = _reg(e, x, 0);
    int fl = _is_x(e, x, 0);

    if (e->align == 0)
    {
        x86_mem w = x86_addr(X86_RSP, X86_NOREG, 0, (int32_t) e->frame + at);

        if (fl)
            _ldx(e, d, w);
        else
            b->len += x86_rm(AT(b), X86_LOAD, d, w);
        return;
    }

    /* by the old rsp, in d, or in rax, which may hold an argument by now */
    if (fl)
        b->len += x86_rm(AT(b), X86_MOV, X86_RAX, tmp);
    b->len += x86_rm(AT(b), X86_LOAD, fl ? X86_RAX : d, old);
    if (fl)
    {
        _ldx(e, d, x86_addr(X86_RAX, X86_NOREG, 0, at));
        b->len += x86_rm(AT(b), X86_LOAD, X86_RAX, tmp);
    }
    else
        b->len += x86_rm(AT(b), X86_LOAD, d, x86_addr(d, X86_NOREG, 0, at));
}

/* Whether an operand of x is in a slot, or an xmm register (which xchg
 * does not swap). */
static int
_has_slot(const x86_emit_struct * e, slp_mins_srcptr x)
{
    slong k;

    for (k = 0; k < x->nr_def + x->nr_use; k++)
        if (e->m->vreg[e->m->opnd[x->opnd + k]].spill != SLP_NONE || _is_x(e, x, k))
            return 1;
    return 0;
}

/* A parallel copy whose operands may be in slots or xmm registers.  As
 * _parallel_copy, but a cycle is broken by saving the location of one
 * move in xmm15, and reading it from there; xmm15 is free again once that cycle is done,
 * before any other is broken. */
static void
_copy_mem(const x86_emit_struct * e, slp_mins_srcptr x)
{
    uint32_t dst[256], src[256];
    slp_move_struct mv[512];
    slong n = x->nr_use, i, k;
    int wide = 0;

    FLINT_ASSERT(x->nr_def == n);
    _slp_buf_fit(e->b, 24 * (size_t) n + 64);

    for (i = k = 0; i < n; i++)
    {
        if (_is_flags(e, x, i))
            continue;
        dst[k] = _loc(e, x, i);
        src[k] = _loc(e, x, x->nr_def + i);
        k++;
        FLINT_ASSERT(_is_wide(e, x, i) == _is_wide(e, x, x->nr_def + i));
        wide |= _is_wide(e, x, i);
    }

    n = _slp_pcopy_order(mv, dst, src, k, _LOC_C, 0);
    for (k = 0; k < n; k++)
        _move(e, mv[k].dst, mv[k].src, wide);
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

/* What is reached by jumps alone starts at a multiple of this many bytes from the
 * start of the code, which is that of a page (_slp_code_set), and so of a line of
 * the caches: the nops before it are never run.  Not so for the tops of loops, or
 * labels that what is before runs into, where they are run and gain nothing (see
 * "Alignment" in applications.md). */
#define JOIN_ALIGN 64

/* Whether the instruction ix of m is a label that nothing runs into. */
static int
_only_jumped_to(const slp_mir_struct * m, slong ix)
{
    unsigned op = (ix > 0) ? m->ins[ix - 1].op : SLP_MIR_LABEL;

    return m->ins[ix].op == SLP_MIR_LABEL
        && (op == SLP_MIR_RET || (op >= SLP_MIR_TARGET && _slp_mop_info(m, op)->fmt == F_JMP));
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
    e.vex = e.ymm = 0;
    e.align = 0;
    e.k1 = X86_NOREG;
    for (k = 0; k < m->nr_vreg; k++)
        if (m->vreg[k].cls == SLP_RC_FPR)
        {
            e.vex = 1;
            e.ymm |= (m->vreg[k].flags & SLP_VREG_WIDE) != 0;
            if ((m->vreg[k].flags & SLP_VREG_WIDE) && m->vreg[k].spill != SLP_NONE)
                e.align = 8 * (unsigned) m->wide;
        }
    e.zmm = (m->wide == 8);

    /* the callee-saved registers to save */
    for (k = 0; k < m->nr_vreg; k++)
        if (m->vreg[k].cls == SLP_RC_GPR && m->vreg[k].reg != SLP_NOREG)
            used |= UINT32_C(1) << m->vreg[k].reg;
    e.nr_save = 0;
    for (k = 0; k < (slong) sizeof(_saved); k++)
        if ((used >> _saved[k]) & 1)
            e.save[e.nr_save++] = _saved[k];
    /* (a function saves none) */
    if (m->self != NULL)
        e.nr_save = 0;
    e.frame = 8 * (unsigned) (m->nr_out + m->nr_slot);
    FLINT_ASSERT(e.align == 0 || m->nr_out == 0);

    calm = _calm(m, a);
    label = _slp_arena_alloc(a, FLINT_MAX(m->nr_label, 1) * sizeof(size_t));
    fix_at = _slp_arena_alloc(a, FLINT_MAX(m->nr_ins, 1) * sizeof(size_t));
    fix_ins = _slp_arena_alloc(a, FLINT_MAX(m->nr_ins, 1) * sizeof(slong));
    for (k = 0; k < m->nr_label; k++)
        label[k] = SIZE_MAX;

    /* the prologue */
    _slp_buf_fit(b, 256);
    for (k = 0; k < e.nr_save; k++)
        b->len += x86_push(AT(b), e.save[k]);
    if (e.align != 0)
    {
        /* (rax holds no argument) */
        _mov(b, X86_RAX, X86_RSP);
        _rsp_down(b, e.frame + 16);
        b->len += x86_ri(AT(b), X86_ANDI, X86_RSP, -(int32_t) e.align);
        b->len += x86_rm(AT(b), X86_MOV, X86_RAX, x86_addr(X86_RSP, X86_NOREG, 0, (int32_t) e.frame));
    }
    else if (m->self != NULL)
        _func_down(b, e.frame);
    else
        _rsp_down(b, e.frame);

    for (ix = 0; ix < m->nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;
        const slp_mop_info_struct * info;
        uint32_t op, base;
        unsigned mop;
        unsigned sc;
        uint8_t * s;

        /* the longest besides copies: return moves and an epilogue */
        _slp_buf_fit(b, 64);

        /* (what the last one wrote may be what k1 was set from; and it may have
           come from elsewhere) */
        if (ix > 0)
            for (k = 0; k < x[-1].nr_def; k++)
                if (m->vreg[m->opnd[x[-1].opnd + k]].reg == e.k1)
                    e.k1 = X86_NOREG;
        if (x->op == SLP_MIR_LABEL || x->op == SLP_MIR_CALL)
            e.k1 = X86_NOREG;

        switch (x->op)
        {
            case SLP_MIR_ARG:
                /* in register _args[imm] if imm < 6, in xmm imm - 32 if
                   that is from 0 to 7, else in word imm - 64 of those
                   passed on the stack, above the return address; or
                   in a function, in the register given */
                if (_slp_is_param(m, x))
                    ;
                else if (x->imm < 6)
                    FLINT_ASSERT(!_is_x(&e, x, 0) && _reg(&e, x, 0) == _args[x->imm]);
                else if (x->imm < 64)
                    FLINT_ASSERT(_is_x(&e, x, 0) && _reg(&e, x, 0) == x->imm - SLP_FPR0);
                else
                    _stack_arg(&e, x, (slong) (x->imm - 64));
                continue;
            case SLP_MIR_RET:
            {
                /* (words to rax and rdx, doubles to xmm0 and xmm1, each
                   in order) */
                int r[2] = { -1, -1 }, f[2] = { -1, -1 }, nr = 0, nf = 0;

                if (m->self != NULL)
                {
                    if (e.frame != 0)
                        b->len += x86_ri(AT(b), X86_ADDI, X86_RSP, (int32_t) e.frame);
                    b->len += x86_ret(AT(b));
                    continue;
                }
                FLINT_ASSERT(x->nr_use <= 2);
                for (k = 0; k < x->nr_use; k++)
                    if (_is_x(&e, x, k))
                        f[nf++] = (int) _reg(&e, x, k);
                    else
                        r[nr++] = (int) _reg(&e, x, k);
                _ret_moves(b, r[0], r[1]);
                _ret_movesx(b, f[0], f[1]);
                _epilogue(&e);
                continue;
            }
            case SLP_MIR_LABEL:
                /* (the last stub of the entry of a loop) */
                if (stride_u != 0 && x->aux == stride_l + stride_u - 1)
                {
                    _pad_stubs(b, label, stride_l, stride_u, stride_at, fix_at, nr_fix);
                    stride_u = 0;
                }
                /* (the stubs are where the jump to them expects them) */
                else if (stride_u == 0 && _only_jumped_to(m, ix) && b->len % JOIN_ALIGN != 0)
                    b->len += x86_nops(AT(b), JOIN_ALIGN - (unsigned) (b->len % JOIN_ALIGN));
                label[x->aux] = b->len;
                continue;
            case SLP_MIR_SPILL:
                if (_is_wide(&e, x, 0))
                    _sty(&e, _reg(&e, x, 0), _slot(&e, x->imm));
                else if (_is_x(&e, x, 0))
                    _stx(&e, _reg(&e, x, 0), _slot(&e, x->imm));
                else
                    b->len += x86_rm(AT(b), X86_MOV, _reg(&e, x, 0), _slot(&e, x->imm));
                continue;
            case SLP_MIR_RELOAD:
                if (_is_wide(&e, x, 0))
                    _ldy(&e, _reg(&e, x, 0), _slot(&e, x->imm));
                else if (_is_x(&e, x, 0))
                    _ldx(&e, _reg(&e, x, 0), _slot(&e, x->imm));
                else
                    b->len += x86_rm(AT(b), X86_LOAD, _reg(&e, x, 0), _slot(&e, x->imm));
                continue;
            case SLP_MIR_CALL:
                b->len += x86_call(AT(b), 0);
                fix_at[nr_fix] = b->len;
                fix_ins[nr_fix++] = ix;
                continue;
            case SLP_MIR_OUT_STORE:
                b->len += x86_rm(AT(b), X86_MOV, _reg(&e, x, 0), _out_word(x->imm));
                continue;
            case SLP_MIR_OUT_LOAD:
                b->len += x86_rm(AT(b), X86_LOAD, _reg(&e, x, 0), _out_word(x->imm));
                continue;
            case SLP_MIR_IN_STORE:
                b->len += x86_rm(AT(b), X86_MOV, _reg(&e, x, 0), _in_word(&e, x->imm));
                continue;
            case SLP_MIR_IN_LOAD:
            {
                const slp_vreg_struct * v = m->vreg + m->opnd[x->opnd];

                if (v->spill == SLP_NONE)
                    b->len += x86_rm(AT(b), X86_LOAD, _reg(&e, x, 0), _in_word(&e, x->imm));
                else
                {
                    _ldx(&e, _XMM_MOVE, _in_word(&e, x->imm));
                    _stx(&e, _XMM_MOVE, _slot(&e, v->spill));
                }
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
                _parallel_copy(&e, dst, src, n);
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
        mop = (x->op == X86M_VMERGE) ? (unsigned) x->aux : x->op;
        base = _slp_mop_info(m, mop)->base;

        /* (an op on floats, and the scale of their index, from those of
           doubles; of a width, at its operand size, or a load of it
           zero-extended, and the scale of its index) */
        if (x->op == X86M_VZERO || x->op == X86M_VLOW || x->op == X86M_VONES
                || x->op == X86M_VPTEST || x->op == X86M_VTESTK || x->op == X86M_VMASKK || x->op == X86M_VBITSK)
            op = info->base;
        else if (mop >= X86M_VPADDD && mop < X86M_END)
        {
            FLINT_ASSERT(x->vec != 0);
            op = (!x->single && mop <= X86M_VPCMPUD) ? x86_quad(base) : base;
            FLINT_ASSERT(!(op & X86_EVEX) || (m->features & SLP_X86_EVEX) == SLP_X86_EVEX);
            if (x->vec == 64)
                op = x86_zmm(op);
        }
        else if (x->vec != 0)
            op = _packed(base, x->single, x->vec == 64);
        else
            op = x->single ? x86_single(info->base) : info->base;
        sc = x->single ? 2 : 3;
        if (x->width != 0)
        {
            FLINT_ASSERT(!x->single);
            sc = (x->width == 8) ? 0 : (x->width == 16) ? 1 : 2;
            if (x->vec != 0)
            {
                /* (vectors of elements of 16 bits, or 8) */
                FLINT_ASSERT(mop >= X86M_VLOADW && mop <= X86M_VSTORELX && sc < 2);
                if (mop >= X86M_VSTOREL)
                {
                    FLINT_ASSERT(x->vec == 32 && U(0) < 16);
                    op = (sc == 0) ? X86_VMOVSD_MX : X86_VMOVUPS_MX;
                }
                else if (sc == 0)
                    op -= X86_VPMOVZXWD - X86_VPMOVZXBD;
            }
            else if (info->fmt == F_LOAD || info->fmt == F_LOADX)
                op = (x->width == 8) ? X86_MOVZX8 : (x->width == 16) ? X86_MOVZX16 : X86_LOAD32;
            /* (movzx and imul by an immediate make theirs) */
            else if (info->fmt != F_MOVZX && info->fmt != F_IMULI)
                op = x86_sized(op, x->width);
        }

        switch (info->fmt)
        {
            case F_ALU:   b->len += x86_rr(s, op, U(1), D(0)); break;
            case F_RM:    b->len += x86_rr(s, op, D(0), U(1)); break;
            case F_CMP:   b->len += x86_rr(s, op, U(1), U(0)); break;
            case F_ALUI:  b->len += x86_ri(s, op, D(0), IMM32); break;
            case F_CMPI:  b->len += x86_ri(s, op, U(0), IMM32); break;
            case F_BT:    b->len += x86_ri8(s, op, U(0), (unsigned) x->imm); break;
            case F_CLC:   b->len += x86_clc(s); break;
            case F_ZERO:  b->len += x86_rr(s, op, D(0), D(0)); break;
            case F_IMULI: b->len += x86_imul_ri_w(s, D(0), U(0), IMM32, x->width != 32); break;
            case F_SHI:   b->len += x86_ri8(s, op, D(0), (unsigned) x->imm); break;
            case F_SHCL:
                FLINT_ASSERT(U(1) == X86_RCX);
                b->len += x86_r(s, op, D(0));
                break;
            case F_SHD:   b->len += x86_rri8(s, op, D(0), U(1), (unsigned) x->imm); break;
            case F_UNARY: b->len += x86_r(s, op, D(0)); break;
            case F_MUL:
                FLINT_ASSERT(D(0) == X86_RAX && D(1) == X86_RDX);
                b->len += x86_r(s, op, U(1));
                break;
            case F_DIV:
                FLINT_ASSERT(D(0) == X86_RAX && D(1) == X86_RDX && U(1) == X86_RDX);
                b->len += x86_r(s, op, U(2));
                break;
            case F_CQO:
                FLINT_ASSERT(D(0) == X86_RDX && U(0) == X86_RAX);
                b->len += x86_cqo(s);
                break;
            case F_BIT:   b->len += x86_rr(s, op, D(0), U(0)); break;
            case F_MULX:
                FLINT_ASSERT(U(0) == X86_RDX && D(0) != D(1));
                b->len += x86_vex(s, op, D(0), D(1), U(1));
                break;
            case F_SHX:   b->len += x86_vex(s, op, D(0), U(1), U(0)); break;
            case F_ANDN:  b->len += x86_vex(s, op, D(0), U(0), U(1)); break;
            case F_RORX:  b->len += x86_vex_i8(s, op, D(0), U(0), (unsigned) x->imm); break;
            case F_MOVZX:
                /* (mov r32 as LLVM takes it, op rm, reg) */
                if (x->width == 32)
                    b->len += x86_rr(s, X86_OP(0, 0, 0x89, 0), U(0), D(0));
                else
                    b->len += x86_rr(s, (x->width == 8) ? X86_MOVZX8 : X86_MOVZX16, D(0), U(0));
                break;
            case F_MOVI:
                if (x->imm == 0 && calm[ix])
                    b->len += x86_rr(s, X86_OP(0, 0, 0x31, 0), D(0), D(0));
                else
                    b->len += x86_mov_ri(s, D(0), (uint64_t) x->imm);
                break;
            case F_LEA:
                b->len += x86_rm(s, op, D(0), x86_addr(U(0), X86_NOREG, 0, IMM32));
                break;
            case F_LEAX:
                b->len += x86_rm(s, op, D(0), x86_addr(U(0), U(1), x->aux, IMM32));
                break;
            case F_LEAS:
                b->len += x86_rm(s, op, D(0), x86_addr(X86_NOREG, U(0), x->aux, IMM32));
                break;
            case F_LOAD:
                b->len += x86_rm(s, op, D(0), x86_addr(U(0), X86_NOREG, 0, IMM32));
                break;
            case F_LOADX:
                b->len += x86_rm(s, op, D(0), x86_addr(U(0), U(1), sc, IMM32));
                break;
            case F_STORE:
                b->len += x86_rm(s, op, U(0), x86_addr(U(1), X86_NOREG, 0, IMM32));
                break;
            case F_STOREX:
                b->len += x86_rm(s, op, U(0), x86_addr(U(1), U(2), sc, IMM32));
                break;
            case F_SETCC:
                b->len += x86_setcc(s, (x86_cond_t) x->cc, D(0));
                b->len += x86_rr(AT(b), X86_MOVZX8, D(0), D(0));
                break;
            case F_CMOV:  b->len += x86_cmov(s, (x86_cond_t) x->cc, D(0), U(1)); break;
            case F_RMEM:
                b->len += x86_rm(s, op, D(0), x86_addr(U(1), X86_NOREG, 0, IMM32));
                break;
            case F_CMPM:
                b->len += x86_rm(s, op, U(0), x86_addr(U(1), X86_NOREG, 0, IMM32));
                break;
            case F_MULXM:
                FLINT_ASSERT(U(0) == X86_RDX && D(0) != D(1));
                b->len += x86_vex_m(s, op, D(0), D(1), x86_addr(U(1), X86_NOREG, 0, IMM32));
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
            case F_VRRR:  b->len += x86_vx(s, op, D(0), U(0), U(1)); break;
            case F_VSQRT: b->len += x86_vx(s, op, D(0), x->vec ? 0 : U(0), U(0)); break;
            case F_VROUND:
                b->len += x86_vx_i8(s, op, D(0), x->vec ? 0 : U(0), U(0), (unsigned) x->imm);
                break;
            case F_VFMA:  b->len += x86_vx(s, op, D(0), U(1), U(2)); break;
            case F_VCMP:
                if (x->op == X86M_VCMPSD && (x->vec == 64 || (D(0) | U(0) | U(1)) >= 16))
                {
                    FLINT_ASSERT(x->vec != 0);
                    e.k1 = X86_NOREG;
                    b->len += x86_vx_i8(s, _packed(X86_VCMPSD_K, x->single, x->vec == 64), 1,
                                        U(0), U(1), (unsigned) x->imm);
                    _mask_lanes(&e, D(0), x->single, x->vec);
                    break;
                }
                b->len += x86_vx_i8(s, op, D(0), U(0), U(1), (unsigned) x->imm);
                break;
            case F_VSHI:  b->len += x86_vx_shift(s, op, D(0), U(0), (unsigned) x->imm); break;
            case F_VPCMP:
                if (x->vec != 64 && (D(0) | U(0) | U(1)) < 16)
                {
                    FLINT_ASSERT(x->imm == X86_CMPU_EQ);
                    b->len += x86_vex(s, op, D(0), U(0), U(1));
                    break;
                }
                e.k1 = X86_NOREG;
                op = x->single ? X86_VPCMPUD : x86_quad(X86_VPCMPUD);
                b->len += x86_vx_i8(s, (x->vec == 64) ? x86_zmm(op) : op, 1, U(0), U(1), (unsigned) x->imm);
                _mask_lanes(&e, D(0), x->single, x->vec);
                break;
            case F_VUCOM: b->len += x86_vx(s, op, U(0), 0, U(1)); break;
            case F_VCVTSI:
                b->len += x86_vx(s, X86_VXORPS, D(0), D(0), D(0));
                b->len += x86_vx(AT(b), op, D(0), D(0), U(0));
                break;
            case F_VCVTSD: b->len += x86_vx(s, op, D(0), 0, U(0)); break;
            case F_VMOVXR: b->len += x86_vx(s, op, D(0), 0, U(0)); break;
            case F_VMOVRX: b->len += x86_vx(s, op, U(0), 0, D(0)); break;
            case F_VZERO: b->len += x86_vx(s, op, D(0), D(0), D(0)); break;
            case F_VMASK:
                _ones(&e, D(0), x->vec);
                b->len += x86_vx_shift(AT(b), op, D(0), D(0),
                        (x->op == X86M_VSIGN) ? (x->single ? 31 : 63) : 1);
                break;
            case F_VLOAD:
                b->len += x86_vx_m(s, op, D(0), 0, x86_addr(U(0), X86_NOREG, 0, IMM32));
                break;
            case F_VLOADX:
                b->len += x86_vx_m(s, op, D(0), 0, x86_addr(U(0), U(1), sc, IMM32));
                break;
            case F_VSTORE:
                b->len += x86_vx_m(s, op, U(0), 0, x86_addr(U(1), X86_NOREG, 0, IMM32));
                break;
            case F_VSTOREX:
                b->len += x86_vx_m(s, op, U(0), 0, x86_addr(U(1), U(2), sc, IMM32));
                break;
            case F_VLOADK:
            case F_VLOADXK:
                FLINT_ASSERT(x->vec != 0);
                k = (info->fmt == F_VLOADXK);
                _kmov(&e, U(1 + k));
                b->len += x86_evex_mk(AT(b), op, D(0), x86_addr(U(0), k ? U(1) : X86_NOREG, k ? sc : 0, IMM32), 1, 1);
                break;
            case F_VSTOREK:
            case F_VSTOREXK:
                FLINT_ASSERT(x->vec != 0);
                k = (info->fmt == F_VSTOREXK);
                _kmov(&e, U(2 + k));
                b->len += x86_evex_mk(AT(b), op, U(0), x86_addr(U(1), k ? U(2) : X86_NOREG, k ? sc : 0, IMM32), 1, 0);
                break;
            case F_VCMPK:
                e.k1 = X86_NOREG;
                /* (vcmpsd into k1 clears its other bits) */
                b->len += x86_vx_i8(s, op, 1, U(0), U(1), (unsigned) x->imm);
                b->len += x86_vex(AT(b), X86_KMOVW_RK, D(0), 0, 1);
                break;
            case F_VSELK:
                _kmov(&e, U(2));
                b->len += x86_evex(AT(b), op, D(0), D(0), U(1), 1);
                break;
            case F_VNANK:
                e.k1 = X86_NOREG;
                b->len += x86_vx_i8(s, x->vec ? _packed(X86_VCMPSD_K, x->single, x->vec == 64)
                        : x->single ? x86_single(X86_VCMPSD_K) : X86_VCMPSD_K,
                        1, U(1), U(2), X86_CMP_UNORD_Q);
                b->len += x86_evex(AT(b), op, D(0), U(1), U(2), 1);
                break;
            case F_VRR:   b->len += x86_vx(s, op, D(0), 0, U(0)); break;
            case F_VLOW:
                if (D(0) != U(0))
                    _movx(b, D(0), U(0));
                break;
            case F_VHIGH: b->len += x86_vx_i8(s, op, U(0), 0, D(0), (unsigned) x->imm); break;
            case F_VLANE: b->len += x86_vx_i8(s, op, D(0), 0, U(0), (unsigned) x->imm); break;
            case F_VBCASTK:
                _kmov(&e, U(2));
                b->len += x86_evex(AT(b), op, D(0), 0, U(1), 1);
                break;
            case F_VMERGE:
                FLINT_ASSERT(x->vec != 0);
                _kmov(&e, U(3));
                b->len += x86_evex(AT(b), op, D(0), U(1), U(2), 1);
                break;
            case F_VONES: _ones(&e, D(0), x->vec); break;
            case F_VBLENDV:
                FLINT_ASSERT(x->vec != 0 && (D(0) | U(0) | U(1) | U(2)) < 16);
                b->len += x86_vx_i8(s, op, D(0), U(2), U(1), U(0) << 4);
                break;
            case F_VTERN:
                FLINT_ASSERT(x->vec != 0);
                b->len += x86_vx_i8(s, op, D(0), U(1), U(2), (x->op == X86M_VTERNLOG) ? (unsigned) x->imm
                                    : (x->op == X86M_VPICK) ? 0xe2 : 0xca);
                break;
            case F_VPTEST:
                FLINT_ASSERT(x->vec == 32 && (U(0) | U(1)) < 16);
                b->len += x86_vex(s, op, U(0), 0, U(1));
                break;
            case F_VMASKK:
                FLINT_ASSERT(x->vec != 0);
                _kmov(&e, U(0));
                _mask_lanes(&e, D(0), x->single, x->vec);
                break;
            case F_VTESTK:
            case F_VBITSK:
                FLINT_ASSERT(x->vec != 0);
                e.k1 = X86_NOREG;
                if (x->imm)
                    op = X86_VPTESTNMQ;
                if (x->single)
                    op = x86_sized(op, 32);
                b->len += x86_evex(s, (x->vec == 64) ? x86_zmm(op) : op, 1, U(0), U(0), 0);
                if (info->fmt == F_VBITSK)
                    b->len += x86_vex(AT(b), X86_KMOVW_RK, D(0), 0, 1);
                else
                    b->len += x86_vex(AT(b), X86_KORTESTW, 1, 0, 1);
                break;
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
    /* (the functions are in one buffer, which goes after the code of the program) */
    if (m->iface != NULL && b->len % SLP_FUNC_ALIGN(m->arch) != 0)
    {
        unsigned n = SLP_FUNC_ALIGN(m->arch) - (unsigned) (b->len % SLP_FUNC_ALIGN(m->arch));

        _slp_buf_fit(b, n);
        b->len += x86_nops(AT(b), n);
    }
    for (k = 0; k < nr_fix; k++)
    {
        slp_mins_srcptr x = m->ins + fix_ins[k];

        if (x->op == SLP_MIR_CALL)
        {
            size_t to = m->iface[x->aux].at + (m->self != NULL ? 0 : b->len);

            _slp_set32(b, fix_at[k] - 4, (uint32_t) ((int64_t) to - (int64_t) fix_at[k]));
            continue;
        }

        FLINT_ASSERT(label[x->aux] != SIZE_MAX);
        _slp_set32(b, fix_at[k] - 4, (uint32_t) ((int64_t) label[x->aux] - (int64_t) fix_at[k]));
    }
}

/* The boxed entry ***********************************************************/

/* The number of values p returns: those of its RETURN instructions,
 * which all have the same; fl[k] is set if value k of them is a
 * double. */
static int
_nr_ret(const slp_t p, int * fl)
{
    int fp = (_slp_ctx_float(p->ctx) != 0), n = 0, k;
    slong ix;

    fl[0] = fl[1] = 0;
    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == SLP_OP_RETURN)
        {
            for (k = 0; k < 2; k++)
                if (p->ins[ix].in[k] != SLP_NONE)
                    fl[n++] = fp && p->vals[p->ins[ix].in[k]].type == SLP_MAIN;
            return n;
        }

    return 0;
}

/* boxed(ret, args): keeps ret and args in rbx and r12, puts the arguments
 * where the native entry takes them (as SysV: the first six words in rdi,
 * rsi, rdx, rcx, r8 and r9, the first eight doubles in xmm0 to xmm7, and
 * the others in an area at rsp, aligned to 16 at the call, a word each in
 * order), calls it, and stores what it returns at ret (words from rax and
 * rdx, doubles from xmm0 and xmm1, each in order).  A CARRY argument is an
 * int, taken as 1 if not 0, as by slp_run.  Floats are as doubles, of 4
 * bytes, and returned as words, zero-extended, and so are limbs of fewer
 * than 64 bits, of their size. */
size_t
_slp_x86_boxed(slp_buf_ptr b, const slp_t p, size_t entry)
{
    slong k, n = p->nr_args, nx = 0, nd = 0, nst = 0;
    int32_t stack;
    int fl[2], nr_ret = _nr_ret(p, fl), fp = (_slp_ctx_float(p->ctx) != 0);
    int single = (_slp_ctx_float(p->ctx) == 32);
    int32_t * loc = flint_malloc(FLINT_MAX(n, 1) * sizeof(int32_t));
    size_t start;

    FLINT_ASSERT(n <= SLP_X86_MAX_ARGS);

    /* (loc: a GPR below 16, xmm k as SLP_FPR0 + k, stack word k as 64 + k) */
    for (k = 0; k < n; k++)
    {
        int isf = fp && !p->args[k].is_array && p->vals[p->args[k].idx].type == SLP_MAIN;

        if (isf && nd < 8)
            loc[k] = SLP_FPR0 + (int32_t) nd++;
        else if (!isf && nx < 6)
            loc[k] = _args[nx++];
        else
            loc[k] = 64 + (int32_t) nst++;
    }

    /* (after the return address and two pushes, rsp is 8 mod 16) */
    stack = 8 * (int32_t) nst;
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
        unsigned r = (loc[k] < 16) ? (unsigned) loc[k] : X86_RAX;
        x86_mem at = x86_addr(X86_R12, X86_NOREG, 0, (int32_t) (8 * k));
        x86_mem v = x86_addr(X86_R10, X86_NOREG, 0, 0);
        int narrow = _slp_arg_narrow(p, k);

        if (g->is_array)
            b->len += x86_rm(AT(b), X86_LOAD, r, at);
        else
        {
            b->len += x86_rm(AT(b), X86_LOAD, X86_R10, at);
            if (p->vals[g->idx].type == SLP_CARRY)
            {
                b->len += x86_rm(AT(b), X86_LOAD32, X86_R10, v);
                b->len += x86_rr(AT(b), X86_XOR, r, r);
                b->len += x86_rr(AT(b), X86_TEST, X86_R10, X86_R10);
                b->len += x86_setcc(AT(b), X86_NE, r);
            }
            else if (loc[k] >= SLP_FPR0 && loc[k] < 64)
                b->len += x86_vex_m(AT(b), single ? x86_single(X86_VMOVSD_XM) : X86_VMOVSD_XM,
                        loc[k] - SLP_FPR0, 0, v);
            else if (single && p->vals[g->idx].type == SLP_MAIN)
                b->len += x86_rm(AT(b), X86_LOAD32, r, v);
            else if (narrow != 0)
                b->len += x86_rm(AT(b), (narrow == 8) ? X86_MOVZX8 : (narrow == 16) ? X86_MOVZX16
                                        : X86_LOAD32, r, v);
            else
                b->len += x86_rm(AT(b), X86_LOAD, r, v);
        }

        if (loc[k] >= 64)
            b->len += x86_rm(AT(b), X86_MOV, X86_RAX,
                    x86_addr(X86_RSP, X86_NOREG, 0, (int32_t) (8 * (loc[k] - 64))));
    }
    flint_free(loc);

    b->len += x86_call(AT(b), 0);
    _slp_set32(b, b->len - 4, (uint32_t) ((int64_t) entry - (int64_t) b->len));

    b->len += x86_ri(AT(b), X86_ADDI, X86_RSP, stack);
    for (k = nx = nd = 0; k < nr_ret; k++)
    {
        x86_mem at = x86_addr(X86_RBX, X86_NOREG, 0, (int32_t) (8 * k));

        if (fl[k] && single)
        {
            b->len += x86_vex(AT(b), x86_single(X86_VMOVQ_RX), (unsigned) nd++, 0, X86_R10);
            b->len += x86_rm(AT(b), X86_MOV, X86_R10, at);
        }
        else if (fl[k])
            b->len += x86_vex_m(AT(b), X86_VMOVSD_MX, (unsigned) nd++, 0, at);
        else
            b->len += x86_rm(AT(b), X86_MOV, (nx++ == 0) ? X86_RAX : X86_RDX, at);
    }

    b->len += x86_pop(AT(b), X86_R12);
    b->len += x86_pop(AT(b), X86_RBX);
    b->len += x86_ret(AT(b));

    return start;
}

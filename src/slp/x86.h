/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#ifndef SLP_X86_H
#define SLP_X86_H

/* Encoding of x86-64 instructions, on 64-bit general registers unless said
 * otherwise.  Each function writes one instruction at s, which must have
 * room for X86_MAX_LEN bytes, and returns its length; operands must be in
 * range (asserted).  Where there is a choice, the encoding is the one LLVM's
 * assembler picks.
 *
 * Registers are numbered 0 to 15, rax to r15 (and xmm0 to xmm15 where an
 * operand is an xmm register).  An op is given by a descriptor (X86_OP),
 * with the extension of the ModRM byte for ops that have one (X86_EXT);
 * x86_sized gives it at operand sizes below 64 bits. */

#include <stdint.h>
#include "flint.h"

#define X86_MAX_LEN 15

enum
{
    X86_RAX, X86_RCX, X86_RDX, X86_RBX, X86_RSP, X86_RBP, X86_RSI, X86_RDI,
    X86_R8, X86_R9, X86_R10, X86_R11, X86_R12, X86_R13, X86_R14, X86_R15
};

/* no register (as the index or base of an address) */
#define X86_NOREG 0xff

/* Condition codes, and how they read after cmp a, b (unsigned, signed). */
typedef enum
{
    X86_O, X86_NO,
    X86_B, X86_AE,              /* a < b, a >= b unsigned; carry set, clear */
    X86_E, X86_NE,
    X86_BE, X86_A,              /* a <= b, a > b unsigned */
    X86_S, X86_NS, X86_P, X86_NP,
    X86_L, X86_GE, X86_LE, X86_G
}
x86_cond_t;

/* the negation of a condition */
#define X86_INVERT(c) ((x86_cond_t) ((c) ^ 1))

/* Descriptors ***************************************************************/

/* The op with mandatory prefix pp (0: none, 1: 66, 2: F3, 3: F2), opcode
 * map (0: one byte, 1: 0F, 2: 0F 38, 3: 0F 3A), last opcode byte opc, and
 * REX.W (or VEX.W) w. */
#define X86_OP(pp, map, opc, w) ((uint32_t) (opc) | (uint32_t) (map) << 8 \
                                 | (uint32_t) (pp) << 10 | (uint32_t) (w) << 12)

#define X86_BYTE        (UINT32_C(1) << 13)     /* rm is a byte register */
#define X86_VEX         (UINT32_C(1) << 14)     /* VEX-encoded, with L = 0 */
#define X86_EVEX        (UINT32_C(1) << 15)     /* EVEX-encoded only, with L'L = 0 */
#define X86_EXT(n)      ((uint32_t) (n) << 16)  /* the reg field of ModRM */
#define X86_SINGLE      (UINT32_C(1) << 19)     /* of floats (x86_single): EVEX.W is
                                                   VEX.W, operands in memory 4 bytes */
#define X86_BREG        (UINT32_C(1) << 20)     /* reg is a byte register */
#define X86_L256        (UINT32_C(1) << 21)     /* VEX.L, or EVEX.L'L = 1: of ymm registers,
                                                   operands in memory 32 bytes */
#define X86_L512        (UINT32_C(1) << 22)     /* EVEX.L'L = 2: of zmm registers (EVEX only,
                                                   if the op has a VEX form too), operands
                                                   in memory 64 bytes */

#define _X86_OPC(op)    ((op) & 0xff)
#define _X86_MAP(op)    (((op) >> 8) & 3)
#define _X86_PP(op)     (((op) >> 10) & 3)
#define _X86_W(op)      (((op) >> 12) & 1)
#define _X86_REG(op)    (((op) >> 16) & 7)
#define _X86_L(op)      (((op) >> 21) & 3)      /* (in VEX 0 or 1) */

/* op rm, reg, in x86_rr and x86_rm: rm is written */
#define X86_ADD     X86_OP(0, 0, 0x01, 1)
#define X86_OR      X86_OP(0, 0, 0x09, 1)
#define X86_ADC     X86_OP(0, 0, 0x11, 1)
#define X86_SBB     X86_OP(0, 0, 0x19, 1)
#define X86_AND     X86_OP(0, 0, 0x21, 1)
#define X86_SUB     X86_OP(0, 0, 0x29, 1)
#define X86_XOR     X86_OP(0, 0, 0x31, 1)
#define X86_CMP     X86_OP(0, 0, 0x39, 1)
#define X86_TEST    X86_OP(0, 0, 0x85, 1)
#define X86_MOV     X86_OP(0, 0, 0x89, 1)   /* also a store to memory */
#define X86_XCHG    X86_OP(0, 0, 0x87, 1)
#define X86_SHLD    X86_OP(0, 1, 0xa5, 1)   /* by cl; with an imm8, x86_rri8 */
#define X86_SHRD    X86_OP(0, 1, 0xad, 1)

/* op reg, rm: reg is written (for the ops above, only with rm in memory,
   as LLVM takes the form above for two registers) */
#define X86_ADD_RM  X86_OP(0, 0, 0x03, 1)
#define X86_OR_RM   X86_OP(0, 0, 0x0b, 1)
#define X86_ADC_RM  X86_OP(0, 0, 0x13, 1)
#define X86_SBB_RM  X86_OP(0, 0, 0x1b, 1)
#define X86_AND_RM  X86_OP(0, 0, 0x23, 1)
#define X86_SUB_RM  X86_OP(0, 0, 0x2b, 1)
#define X86_XOR_RM  X86_OP(0, 0, 0x33, 1)
#define X86_CMP_RM  X86_OP(0, 0, 0x3b, 1)
#define X86_LOAD    X86_OP(0, 0, 0x8b, 1)   /* mov reg, rm */
#define X86_LEA     X86_OP(0, 0, 0x8d, 1)   /* memory rm only */
#define X86_IMUL    X86_OP(0, 1, 0xaf, 1)   /* reg *= rm, low half */
#define X86_CMOV    X86_OP(0, 1, 0x40, 1)   /* plus the condition, in x86_cmov */
#define X86_BSR     X86_OP(0, 1, 0xbd, 1)
#define X86_BSF     X86_OP(0, 1, 0xbc, 1)
#define X86_LZCNT   X86_OP(2, 1, 0xbd, 1)   /* LZCNT */
#define X86_TZCNT   X86_OP(2, 1, 0xbc, 1)   /* BMI1 */
#define X86_POPCNT  X86_OP(2, 1, 0xb8, 1)   /* POPCNT */
#define X86_ADCX    X86_OP(1, 2, 0xf6, 1)   /* ADX: reg += rm + CF, only CF */
#define X86_ADOX    X86_OP(2, 2, 0xf6, 1)   /* ADX: reg += rm + OF, only OF */
#define X86_MOVZX8  (X86_OP(0, 1, 0xb6, 0) | X86_BYTE)  /* reg (32 bits) = rm (8 bits) */
#define X86_MOVZX16 X86_OP(0, 1, 0xb7, 0)   /* reg (32 bits) = rm (16 bits) */
#define X86_MOVQ_XR X86_OP(1, 1, 0x6e, 1)   /* movq xmm reg, rm (register rm) */
#define X86_MOVQ_RX X86_OP(1, 1, 0x7e, 1)   /* movq rm, xmm reg (register rm) */

/* with rm in memory only */
#define X86_LOAD32  X86_OP(0, 0, 0x8b, 0)   /* mov reg (32 bits, zero-extended), dword [rm] */
#define X86_MOVQ_XM X86_OP(2, 1, 0x7e, 0)   /* movq xmm reg, qword [rm] */
#define X86_MOVQ_MX X86_OP(1, 1, 0xd6, 0)   /* movq qword [rm], xmm reg */

/* op rm, in x86_r and x86_m */
#define X86_NOT     (X86_OP(0, 0, 0xf7, 1) | X86_EXT(2))
#define X86_NEG     (X86_OP(0, 0, 0xf7, 1) | X86_EXT(3))
#define X86_MUL     (X86_OP(0, 0, 0xf7, 1) | X86_EXT(4))  /* rdx:rax = rax rm */
#define X86_IMUL1   (X86_OP(0, 0, 0xf7, 1) | X86_EXT(5))  /* signed */
#define X86_DIV     (X86_OP(0, 0, 0xf7, 1) | X86_EXT(6))  /* rdx:rax / rm -> rax, rdx */
#define X86_IDIV    (X86_OP(0, 0, 0xf7, 1) | X86_EXT(7))
#define X86_INC     (X86_OP(0, 0, 0xff, 1) | X86_EXT(0))  /* leaves CF */
#define X86_DEC     (X86_OP(0, 0, 0xff, 1) | X86_EXT(1))  /* leaves CF */
#define X86_CALL    (X86_OP(0, 0, 0xff, 0) | X86_EXT(2))
#define X86_JMPR    (X86_OP(0, 0, 0xff, 0) | X86_EXT(4))
#define X86_ROL_CL  (X86_OP(0, 0, 0xd3, 1) | X86_EXT(0))
#define X86_ROR_CL  (X86_OP(0, 0, 0xd3, 1) | X86_EXT(1))
#define X86_SHL_CL  (X86_OP(0, 0, 0xd3, 1) | X86_EXT(4))
#define X86_SHR_CL  (X86_OP(0, 0, 0xd3, 1) | X86_EXT(5))
#define X86_SAR_CL  (X86_OP(0, 0, 0xd3, 1) | X86_EXT(7))
#define X86_SETCC   (X86_OP(0, 1, 0x90, 0) | X86_BYTE)    /* plus the condition, in x86_setcc */

/* op rm, imm, in x86_ri: with an imm32 sign-extended, or an imm8 if it
   fits (but for test) */
#define X86_ADDI    (X86_OP(0, 0, 0x81, 1) | X86_EXT(0))
#define X86_ORI     (X86_OP(0, 0, 0x81, 1) | X86_EXT(1))
#define X86_ADCI    (X86_OP(0, 0, 0x81, 1) | X86_EXT(2))
#define X86_SBBI    (X86_OP(0, 0, 0x81, 1) | X86_EXT(3))
#define X86_ANDI    (X86_OP(0, 0, 0x81, 1) | X86_EXT(4))
#define X86_SUBI    (X86_OP(0, 0, 0x81, 1) | X86_EXT(5))
#define X86_XORI    (X86_OP(0, 0, 0x81, 1) | X86_EXT(6))
#define X86_CMPI    (X86_OP(0, 0, 0x81, 1) | X86_EXT(7))
#define X86_TESTI   (X86_OP(0, 0, 0xf7, 1) | X86_EXT(0))

/* op rm, imm8, in x86_ri8: shifts (by 1 in their own form) and bit tests */
#define X86_ROLI    (X86_OP(0, 0, 0xc1, 1) | X86_EXT(0))
#define X86_RORI    (X86_OP(0, 0, 0xc1, 1) | X86_EXT(1))
#define X86_SHLI    (X86_OP(0, 0, 0xc1, 1) | X86_EXT(4))
#define X86_SHRI    (X86_OP(0, 0, 0xc1, 1) | X86_EXT(5))
#define X86_SARI    (X86_OP(0, 0, 0xc1, 1) | X86_EXT(7))
#define X86_BTI     (X86_OP(0, 1, 0xba, 1) | X86_EXT(4))  /* CF = bit imm of rm */

/* VEX, in x86_vex: op reg, vvvv, rm */
#define X86_MULX    (X86_OP(3, 2, 0xf6, 1) | X86_VEX)     /* BMI2: reg:vvvv = rdx rm, no flags */
#define X86_SHLX    (X86_OP(1, 2, 0xf7, 1) | X86_VEX)     /* BMI2: reg = rm << vvvv, no flags */
#define X86_SHRX    (X86_OP(3, 2, 0xf7, 1) | X86_VEX)
#define X86_SARX    (X86_OP(2, 2, 0xf7, 1) | X86_VEX)
#define X86_ANDN    (X86_OP(0, 2, 0xf2, 1) | X86_VEX)     /* BMI1: reg = ~vvvv & rm */
#define X86_RORX    (X86_OP(3, 3, 0xf0, 1) | X86_VEX)     /* BMI2: with an imm8, x86_vex_i8 */

/* Scalar doubles (AVX, FMA), in x86_vex and x86_vex_m: op reg, vvvv, rm,
   with reg = vvvv op rm in the low double (and the high one of vvvv) */
#define X86_VADDSD  (X86_OP(3, 1, 0x58, 0) | X86_VEX)
#define X86_VMULSD  (X86_OP(3, 1, 0x59, 0) | X86_VEX)
#define X86_VSUBSD  (X86_OP(3, 1, 0x5c, 0) | X86_VEX)
#define X86_VMINSD  (X86_OP(3, 1, 0x5d, 0) | X86_VEX)     /* rm if unordered or both 0 */
#define X86_VDIVSD  (X86_OP(3, 1, 0x5e, 0) | X86_VEX)
#define X86_VMAXSD  (X86_OP(3, 1, 0x5f, 0) | X86_VEX)     /* rm if unordered or both 0 */
#define X86_VSQRTSD (X86_OP(3, 1, 0x51, 0) | X86_VEX)     /* of rm */
#define X86_VANDPD  (X86_OP(1, 1, 0x54, 0) | X86_VEX)     /* bitwise, both doubles */
#define X86_VORPD   (X86_OP(1, 1, 0x56, 0) | X86_VEX)
#define X86_VXORPD  (X86_OP(1, 1, 0x57, 0) | X86_VEX)
#define X86_VXORPS  (X86_OP(0, 1, 0x57, 0) | X86_VEX)     /* (the zero idiom) */
#define X86_VPCMPEQD (X86_OP(1, 1, 0x76, 0) | X86_VEX)    /* (with itself: all ones) */
#define X86_VFMADD231SD (X86_OP(1, 2, 0xb9, 1) | X86_VEX) /* reg = reg + vvvv rm, rounded once */
#define X86_VFMSUB231SD (X86_OP(1, 2, 0xbb, 1) | X86_VEX) /* reg = vvvv rm - reg */
#define X86_VFNMADD231SD (X86_OP(1, 2, 0xbd, 1) | X86_VEX) /* reg = -vvvv rm + reg */
#define X86_VFNMSUB231SD (X86_OP(1, 2, 0xbf, 1) | X86_VEX) /* reg = -vvvv rm - reg */
#define X86_VCVTSI2SD (X86_OP(3, 1, 0x2a, 1) | X86_VEX)   /* reg = rm (a GPR), to nearest */
#define X86_VMOVSD_XM (X86_OP(3, 1, 0x10, 0) | X86_VEX)   /* reg = [m], vvvv 0 */
#define X86_VMOVSD_MX (X86_OP(3, 1, 0x11, 0) | X86_VEX)   /* [m] = reg, vvvv 0 */
/* with vvvv 0 and rm a register: */
#define X86_VCVTTSD2SI (X86_OP(3, 1, 0x2c, 1) | X86_VEX)  /* reg (a GPR) = rm, toward 0 */
#define X86_VUCOMISD (X86_OP(1, 1, 0x2e, 0) | X86_VEX)    /* flags: ZF, PF, CF = 1 if
                                                             unordered; reg < rm CF, = ZF */
#define X86_VMOVQ_XR (X86_OP(1, 1, 0x6e, 1) | X86_VEX)    /* xmm reg = rm (a GPR) */
#define X86_VMOVQ_RX (X86_OP(1, 1, 0x7e, 1) | X86_VEX)    /* rm (a GPR) = xmm reg */
#define X86_VMOVAPS (X86_OP(0, 1, 0x28, 0) | X86_VEX)     /* in x86_vmovaps */
/* with an imm8: vcmpsd reg, vvvv, rm, predicate (x86_vex_rri8); shifts of
   both words of rm into vvvv (x86_vex_shift) */
#define X86_VCMPSD  (X86_OP(3, 1, 0xc2, 0) | X86_VEX)
#define X86_VROUNDSD (X86_OP(1, 3, 0x0b, 0) | X86_VEX)    /* of rm, to an integer by imm8;
                                                             in EVEX vrndscalesd, the same
                                                             for imm8 < 16 */
/* (of whole registers, in EVEX alone, with vvvv 0) */
#define X86_VCVTUQQ2PD (X86_OP(2, 1, 0x7a, 1) | X86_EVEX) /* reg = the integers that the lanes of
                                                             rm are, as doubles, */
#define X86_VCVTTPD2UQQ (X86_OP(1, 1, 0x78, 1) | X86_EVEX)        /* and back, toward 0 */
#define X86_VPSLLQ  (X86_OP(1, 1, 0x73, 0) | X86_VEX | X86_EXT(6))
#define X86_VPSRLQ  (X86_OP(1, 1, 0x73, 0) | X86_VEX | X86_EXT(2))

/* Vectors (AVX2): the packed forms of the above are given by x86_packed,
   the others are */
#define X86_VBROADCASTSD (X86_OP(1, 2, 0x19, 0) | X86_VEX | X86_L256)   /* ymm reg = xmm rm */
#define X86_VEXTRACTF128 (X86_OP(1, 3, 0x19, 0) | X86_VEX | X86_L256)   /* xmm rm = the 128 bits
                                                               imm8 of ymm reg (in EVEX
                                                               vextractf64x2) */
#define X86_VINSERTF128 (X86_OP(1, 3, 0x18, 0) | X86_VEX | X86_L256)    /* ymm reg = vvvv, with
                                                               xmm rm for its 128 bits imm8
                                                               (in EVEX vinsertf64x2) */
#define X86_VUNPCKLPD (X86_OP(1, 1, 0x14, 0) | X86_VEX)     /* xmm reg = lane 0 of vvvv, of rm */
#define X86_VUNPCKLPS (X86_OP(0, 1, 0x14, 0) | X86_VEX)     /* ... lanes 0, 0, 1, 1 of vvvv,
                                                               rm, vvvv, rm, of 32 bits */
#define X86_VPERMILPD (X86_OP(1, 3, 0x05, 0) | X86_VEX)     /* xmm reg = the lanes of rm chosen
                                                               by imm8 */
#define X86_VBLENDPD (X86_OP(1, 3, 0x0d, 0) | X86_VEX | X86_L256)       /* reg = rm in the lanes
                                                               set in imm8, else vvvv (VEX only) */

#define X86_VPTEST (X86_OP(1, 2, 0x17, 0) | X86_VEX | X86_L256) /* flags: ZF = 1 if reg & rm is 0,
                                                             CF = 1 if ~reg & rm is (VEX only) */
#define X86_VBLENDVPD (X86_OP(1, 3, 0x4b, 0) | X86_VEX | X86_L256)      /* reg = rm in the lanes
                                                               whose sign bit is set in the
                                                               register imm8 / 16, else vvvv
                                                               (VEX only) */

/* the predicates of vpcmpud */
#define X86_CMPU_EQ 0
#define X86_CMPU_LT 1
#define X86_CMPU_LE 2
#define X86_CMPU_NE 4

/* Vectors of limbs of 32 bits (AVX2), in x86_vx: reg = vvvv op rm in every
   lane, of ymm registers, or of zmm registers by x86_zmm */
#define _X86_VP(map, opc) (X86_OP(1, map, opc, 0) | X86_SINGLE | X86_L256)
#define X86_VPADDD  (_X86_VP(1, 0xfe) | X86_VEX)
#define X86_VPSUBD  (_X86_VP(1, 0xfa) | X86_VEX)
#define X86_VPMULLD (_X86_VP(2, 0x40) | X86_VEX)          /* (the low half) */
#define X86_VPMINUD (_X86_VP(2, 0x3b) | X86_VEX)
#define X86_VPMAXUD (_X86_VP(2, 0x3f) | X86_VEX)
#define X86_VPCMPEQD_Y (_X86_VP(1, 0x76) | X86_VEX)       /* all ones or 0 (VEX only) */
#define X86_VPSLLDX (_X86_VP(1, 0xf2) | X86_VEX)          /* all by the low 64 bits of xmm rm */
#define X86_VPSRLDX (_X86_VP(1, 0xd2) | X86_VEX)          /* (which from 32 on give 0) */
#define X86_VPMULUDQ (X86_OP(1, 1, 0xf4, 0) | X86_VEX | X86_L256)       /* the products, of 64
                                                               bits, of the even lanes */
#define X86_VPMADD52LUQ (X86_OP(1, 2, 0xb4, 1) | X86_EVEX | X86_L256)    /* reg += the low 52 bits
                                                               of the products of the low
                                                               52 bits of each lane of 64 */
#define X86_VPMADD52HUQ (X86_OP(1, 2, 0xb5, 1) | X86_EVEX | X86_L256)    /* ... or the high 52
                                                               (AVX-512 IFMA) */
#define X86_VPADDQ  (X86_OP(1, 1, 0xd4, 0) | X86_VEX | X86_L256)        /* sums of 64 bits */
#define X86_VMOVSHDUP (X86_OP(2, 1, 0x16, 0) | X86_VEX | X86_SINGLE | X86_L256)      /* reg = rm, each
                                                               odd lane also in the even one
                                                               before it, */
#define X86_VMOVSLDUP (X86_OP(2, 1, 0x12, 0) | X86_VEX | X86_SINGLE | X86_L256)      /* or the
                                                               converse */
/* loads of elements of 16 bits (or 8), zero-extended to lanes of 32, and stores of
   the low bits of the lanes to such (AVX-512), with vvvv 0 */
#define X86_VPMOVZXWD (_X86_VP(2, 0x33) | X86_VEX)
#define X86_VPMOVZXBD (_X86_VP(2, 0x31) | X86_VEX)
#define X86_VPMOVDW (X86_OP(2, 2, 0x33, 0) | X86_EVEX | X86_SINGLE | X86_L256)
#define X86_VPMOVDB (X86_OP(2, 2, 0x31, 0) | X86_EVEX | X86_SINGLE | X86_L256)
/* of xmm registers (VEX only): the lanes of vvvv, then rm, in half as many bits, those
   above its most (signed, below 0) made that (0); and a store of 16 bytes */
#define X86_VPACKUSDW (X86_OP(1, 2, 0x2b, 0) | X86_VEX)
#define X86_VPACKUSWB (X86_OP(1, 1, 0x67, 0) | X86_VEX)
#define X86_VMOVUPS_MX (X86_OP(0, 1, 0x11, 0) | X86_VEX)
/* moves of lanes, by an imm8 (x86_vx_i8, with vvvv 0): lane l of reg is that of
   rm in bits 2 l and 2 l + 1, of the same 256 bits, or 128; or in bit l, of the
   same 128 bits */
#define X86_VPERMPD (X86_OP(1, 3, 0x01, 1) | X86_VEX | X86_L256)
#define X86_VPERMILPS_Y (X86_OP(1, 3, 0x04, 0) | X86_VEX | X86_SINGLE | X86_L256)
#define X86_VPERMILPD_Y (X86_OP(1, 3, 0x05, 0) | X86_VEX | X86_L256)
/* the lanes from imm8 on of rm and then vvvv (AVX-512); and the bytes, in each
   128 bits (VEX only) */
#define X86_VALIGND (X86_OP(1, 3, 0x03, 0) | X86_EVEX | X86_SINGLE | X86_L256)
#define X86_VALIGNQ (X86_OP(1, 3, 0x03, 1) | X86_EVEX | X86_L256)
#define X86_VPALIGNR (X86_OP(1, 3, 0x0f, 0) | X86_VEX | X86_L256)
/* by an imm8 below 32 (x86_vx_shift): vvvv = rm shifted */
#define X86_VPSLLD  (_X86_VP(1, 0x72) | X86_VEX | X86_EXT(6))
#define X86_VPSRLD  (_X86_VP(1, 0x72) | X86_VEX | X86_EXT(2))
#define X86_VPSRAD  (_X86_VP(1, 0x72) | X86_VEX | X86_EXT(4))         /* (signed) */
/* ... and with AVX-512: a rotation; those by the lanes of rm, mod 32; and
   with an imm8 (X86_CMPU_...), the lanes for which vvvv and rm compare as
   it says, into k reg */
#define X86_VPROLD  (_X86_VP(1, 0x72) | X86_EVEX | X86_EXT(1))
#define X86_VPROLVD (_X86_VP(2, 0x15) | X86_EVEX)
#define X86_VPRORVD (_X86_VP(2, 0x14) | X86_EVEX)
#define X86_VPCMPUD (_X86_VP(3, 0x1e) | X86_EVEX)

/* reg = all ones where vvvv > rm as signed lanes of 64 bits, else 0 (VEX only) */
#define X86_VPCMPGTQ (X86_OP(1, 2, 0x37, 0) | X86_VEX | X86_L256)

/* AVX-512 (F), in x86_evex and x86_evex_m: as the
   above, with xmm0 to xmm31 and the mask register aaa (0 for none) */
#define X86_VSCALEFSD (X86_OP(1, 2, 0x2d, 1) | X86_EVEX)  /* reg = vvvv 2^floor(rm) */
#define X86_VPTERNLOGD (X86_OP(1, 3, 0x25, 0) | X86_EVEX) /* with an imm8: the truth
                                                             table (255: all ones; 0xca:
                                                             bitwise reg ? vvvv : rm; 0xe2, 0xd4,
                                                             0x8e, 0x10 and 0x08,
                                                             see _carries;
                                                             0xe2:
                                                             vvvv ? reg : rm) */
#define X86_VMOVSD_RR (X86_OP(3, 1, 0x10, 1) | X86_EVEX)  /* reg = rm (low), vvvv
                                                             (high): under a mask */
#define X86_VCMPSD_K (X86_OP(3, 1, 0xc2, 1) | X86_EVEX)   /* with an imm8: as vcmpsd,
                                                             into bit 0 of k reg */
#define X86_VPMOVM2Q (X86_OP(2, 2, 0x38, 1) | X86_EVEX | X86_L256)      /* ymm reg = all ones in the
                                                               lanes set in the mask register
                                                               rm, else 0 (DQ) */
#define X86_VPTESTMQ (X86_OP(1, 2, 0x27, 1) | X86_EVEX | X86_L256)      /* k reg = the lanes where
                                                               vvvv & rm is not 0 */
#define X86_VPTESTNMQ (X86_OP(2, 2, 0x27, 1) | X86_EVEX | X86_L256)     /* and those where it is */
/* mask registers, in x86_vex (VEX, L = 0): reg the k register or GPR (32
   bits) written, rm the other */
#define X86_KMOVW_KR (X86_OP(0, 1, 0x92, 0) | X86_VEX)
#define X86_KMOVW_RK (X86_OP(0, 1, 0x93, 0) | X86_VEX)
#define X86_KORTESTW (X86_OP(0, 1, 0x98, 0) | X86_VEX)      /* ZF = 1 if reg | rm is 0, of k
                                                               registers */

/* predicates of vcmpsd */
#define X86_CMP_EQ_OQ   0
#define X86_CMP_UNORD_Q 3
#define X86_CMP_NEQ_UQ  4
#define X86_CMP_LT_OQ   17
#define X86_CMP_LE_OQ   18

/* how vroundsd rounds (raising no inexact exception) */
#define X86_ROUND_NEAREST 8     /* ties to even */
#define X86_ROUND_DOWN    9
#define X86_ROUND_UP      10

/* A memory operand [base + 2^scale index + disp]; base and index may be
 * X86_NOREG, index may not be rsp. */
typedef struct
{
    uint8_t base;
    uint8_t index;
    uint8_t scale;
    uint8_t _unused;
    int32_t disp;
}
x86_mem;

static inline x86_mem
x86_addr(unsigned base, unsigned index, unsigned scale, int32_t disp)
{
    x86_mem m;

    FLINT_ASSERT(base < 16 || base == X86_NOREG);
    FLINT_ASSERT((index < 16 && index != X86_RSP) || index == X86_NOREG);
    FLINT_ASSERT(scale < 4);
    m.base = base;
    m.index = index;
    m.scale = scale;
    m._unused = 0;
    m.disp = disp;
    return m;
}

/* Fields ********************************************************************/

static inline int
_x86_fits8(int64_t x)
{
    return x >= -128 && x <= 127;
}

static inline unsigned
_x86_put32(uint8_t * s, uint32_t x)
{
    s[0] = x;
    s[1] = x >> 8;
    s[2] = x >> 16;
    s[3] = x >> 24;
    return 4;
}

/* The legacy prefix, REX (if needed, or forced) and opcode of op, with the
 * high bits of the registers in the reg, index and base fields. */
static inline unsigned
_x86_head(uint8_t * s, uint32_t op, unsigned reg, unsigned index, unsigned base, int force)
{
    static const uint8_t pfx[4] = { 0, 0x66, 0xf3, 0xf2 };
    unsigned n = 0, rex;

    rex = _X86_W(op) << 3 | ((reg >> 3) & 1) << 2 | ((index >> 3) & 1) << 1 | ((base >> 3) & 1);

    if (_X86_PP(op) != 0)
        s[n++] = pfx[_X86_PP(op)];
    if (rex != 0 || force)
        s[n++] = 0x40 | rex;
    if (_X86_MAP(op) != 0)
        s[n++] = 0x0f;
    if (_X86_MAP(op) == 2)
        s[n++] = 0x38;
    else if (_X86_MAP(op) == 3)
        s[n++] = 0x3a;
    s[n++] = _X86_OPC(op);
    return n;
}

/* ModRM, SIB and displacement for reg and the memory operand m, with an
 * 8-bit displacement in units of N bytes (1, or for EVEX, the size of the
 * operand). */
static inline unsigned
_x86_modmem_n(uint8_t * s, unsigned reg, const x86_mem * m, int32_t N)
{
    unsigned n = 0, base = m->base & 7, mod;
    int sib = (m->index != X86_NOREG || m->base == X86_NOREG || base == X86_RSP);

    if (m->base == X86_NOREG)
        mod = 0;
    else if (m->disp == 0 && base != X86_RBP)
        mod = 0;
    else
        mod = (m->disp % N == 0 && _x86_fits8(m->disp / N)) ? 1 : 2;

    s[n++] = mod << 6 | (reg & 7) << 3 | (sib ? 4 : base);
    if (sib)
        s[n++] = m->scale << 6 | ((m->index == X86_NOREG) ? 4 : (m->index & 7)) << 3
                | ((m->base == X86_NOREG) ? 5 : base);

    if (mod == 1)
        s[n++] = (uint8_t) (m->disp / N);
    else if (mod == 2 || m->base == X86_NOREG)
        n += _x86_put32(s + n, (uint32_t) m->disp);

    return n;
}

static inline unsigned
_x86_modmem(uint8_t * s, unsigned reg, const x86_mem * m)
{
    return _x86_modmem_n(s, reg, m, 1);
}

/* Formats *******************************************************************/

/* op with ModRM fields reg and rm, both registers. */
static inline unsigned
x86_rr(uint8_t * s, uint32_t op, unsigned reg, unsigned rm)
{
    unsigned n;

    FLINT_ASSERT(reg < 16 && rm < 16 && !(op & X86_VEX));
    n = _x86_head(s, op, reg, 0, rm, ((op & X86_BYTE) && rm >= 4 && rm < 8)
                                     || ((op & X86_BREG) && reg >= 4 && reg < 8));
    s[n++] = 0xc0 | (reg & 7) << 3 | (rm & 7);
    return n;
}

/* op with ModRM fields reg and the memory operand m (a byte, for an op of
 * a byte rm). */
static inline unsigned
x86_rm(uint8_t * s, uint32_t op, unsigned reg, x86_mem m)
{
    unsigned n;

    FLINT_ASSERT(reg < 16 && !(op & X86_VEX));
    n = _x86_head(s, op, reg, (m.index == X86_NOREG) ? 0 : m.index,
                  (m.base == X86_NOREG) ? 0 : m.base, (op & X86_BREG) && reg >= 4 && reg < 8);
    return n + _x86_modmem(s + n, reg, &m);
}

/* op rm, for an op with an extension. */
static inline unsigned
x86_r(uint8_t * s, uint32_t op, unsigned rm)
{
    return x86_rr(s, op, _X86_REG(op), rm);
}

static inline unsigned
x86_m(uint8_t * s, uint32_t op, x86_mem m)
{
    return x86_rm(s, op, _X86_REG(op), m);
}

/* op rm, imm: imm8 if it fits and op has that form, else imm32, both
 * sign-extended. */
static inline unsigned
x86_ri(uint8_t * s, uint32_t op, unsigned rm, int32_t imm)
{
    unsigned n;

    if (_X86_OPC(op) == 0x81 && _x86_fits8(imm))
    {
        n = x86_r(s, (op & ~UINT32_C(0xff)) | 0x83, rm);
        s[n++] = (uint8_t) imm;
        return n;
    }

    n = x86_r(s, op, rm);
    return n + _x86_put32(s + n, (uint32_t) imm);
}

/* op rm, imm8, for shifts (by 1 without the imm8) and bit tests. */
static inline unsigned
x86_ri8(uint8_t * s, uint32_t op, unsigned rm, unsigned imm)
{
    unsigned n;

    FLINT_ASSERT(imm < 64);
    if ((_X86_OPC(op) == 0xc1 || _X86_OPC(op) == 0xc0) && imm == 1)
        return x86_r(s, op + 0x10, rm);

    n = x86_r(s, op, rm);
    s[n++] = (uint8_t) imm;
    return n;
}

/* op rm, reg, imm8: shld and shrd by an immediate. */
static inline unsigned
x86_rri8(uint8_t * s, uint32_t op, unsigned rm, unsigned reg, unsigned imm)
{
    unsigned n;

    FLINT_ASSERT(op == X86_SHLD || op == X86_SHRD);
    FLINT_ASSERT(imm < 64);
    n = x86_rr(s, op - 1, reg, rm);
    s[n++] = (uint8_t) imm;
    return n;
}

/* imul reg, rm, imm: the low half of rm imm, sign-extended imm (of 64-bit
 * operands, or with w 0, of 32). */
static inline unsigned
x86_imul_ri_w(uint8_t * s, unsigned reg, unsigned rm, int32_t imm, unsigned w)
{
    unsigned n;

    if (_x86_fits8(imm))
    {
        n = x86_rr(s, X86_OP(0, 0, 0x6b, w), reg, rm);
        s[n++] = (uint8_t) imm;
        return n;
    }

    n = x86_rr(s, X86_OP(0, 0, 0x69, w), reg, rm);
    return n + _x86_put32(s + n, (uint32_t) imm);
}

static inline unsigned
x86_imul_ri(uint8_t * s, unsigned reg, unsigned rm, int32_t imm)
{
    return x86_imul_ri_w(s, reg, rm, imm, 1);
}

/* The two-byte VEX of op, if it has one with the high bits of index and
 * base 0 (as LLVM takes it), with reg and vvvv; else 0. */
static inline unsigned
_x86_vex2(uint8_t * s, uint32_t op, unsigned reg, unsigned vvvv, unsigned index, unsigned base)
{
    if (_X86_MAP(op) != 1 || _X86_W(op) || (index & 8) || (base & 8))
        return 0;
    s[0] = 0xc5;
    s[1] = (uint8_t) ((~reg & 8) << 4 | (~vvvv & 15) << 3 | _X86_L(op) << 2 | _X86_PP(op));
    s[2] = _X86_OPC(op);
    return 3;
}

/* VEX op reg, vvvv, rm (all registers). */
static inline unsigned
x86_vex(uint8_t * s, uint32_t op, unsigned reg, unsigned vvvv, unsigned rm)
{
    unsigned n;

    FLINT_ASSERT((op & X86_VEX) && reg < 16 && vvvv < 16 && rm < 16);
    FLINT_ASSERT(_X86_MAP(op) != 0);

    if ((n = _x86_vex2(s, op, reg, vvvv, 0, rm)) != 0)
    {
        s[n++] = 0xc0 | (reg & 7) << 3 | (rm & 7);
        return n;
    }

    s[0] = 0xc4;
    s[1] = (uint8_t) ((~reg & 8) << 4 | 1 << 6 | (~rm & 8) << 2 | _X86_MAP(op));
    s[2] = (uint8_t) (_X86_W(op) << 7 | (~vvvv & 15) << 3 | _X86_L(op) << 2 | _X86_PP(op));
    s[3] = _X86_OPC(op);
    s[4] = 0xc0 | (reg & 7) << 3 | (rm & 7);
    return 5;
}

/* VEX op reg, vvvv, m (m in memory). */
static inline unsigned
x86_vex_m(uint8_t * s, uint32_t op, unsigned reg, unsigned vvvv, x86_mem m)
{
    unsigned index = (m.index == X86_NOREG) ? 0 : m.index;
    unsigned base = (m.base == X86_NOREG) ? 0 : m.base;
    unsigned n;

    FLINT_ASSERT((op & X86_VEX) && reg < 16 && vvvv < 16);
    FLINT_ASSERT(_X86_MAP(op) != 0);

    if ((n = _x86_vex2(s, op, reg, vvvv, index, base)) != 0)
        return n + _x86_modmem(s + n, reg, &m);

    s[0] = 0xc4;
    s[1] = (uint8_t) ((~reg & 8) << 4 | (~index & 8) << 3 | (~base & 8) << 2 | _X86_MAP(op));
    s[2] = (uint8_t) (_X86_W(op) << 7 | (~vvvv & 15) << 3 | _X86_L(op) << 2 | _X86_PP(op));
    s[3] = _X86_OPC(op);
    return 4 + _x86_modmem(s + 4, reg, &m);
}

/* VEX op reg, rm, imm8 (rorx). */
static inline unsigned
x86_vex_i8(uint8_t * s, uint32_t op, unsigned reg, unsigned rm, unsigned imm)
{
    unsigned n = x86_vex(s, op, reg, 0, rm);

    FLINT_ASSERT(imm < 64);
    s[n++] = (uint8_t) imm;
    return n;
}

/* VEX op reg, vvvv, rm, imm8 (vcmpsd). */
static inline unsigned
x86_vex_rri8(uint8_t * s, uint32_t op, unsigned reg, unsigned vvvv, unsigned rm, unsigned imm)
{
    unsigned n = x86_vex(s, op, reg, vvvv, rm);

    FLINT_ASSERT(imm < 256);
    s[n++] = (uint8_t) imm;
    return n;
}

/* vpsllq or vpsrlq d, a, imm: both words of the xmm register a shifted
 * into d (in vvvv). */
static inline unsigned
x86_vex_shift(uint8_t * s, uint32_t op, unsigned d, unsigned a, unsigned imm)
{
    unsigned n = x86_vex(s, op, _X86_REG(op), d, a);

    FLINT_ASSERT(imm < 64);
    s[n++] = (uint8_t) imm;
    return n;
}

/* vmovaps d, a (xmm registers): from the store form where that has a
 * shorter VEX, as LLVM makes it. */
static inline unsigned
x86_vmovaps(uint8_t * s, unsigned d, unsigned a)
{
    if (a >= 8 && d < 8)
        return x86_vex(s, X86_VMOVAPS + 1, a, 0, d);
    return x86_vex(s, X86_VMOVAPS, d, 0, a);
}

/* The op on floats of an op on doubles above (a 32-bit mov of a 64-bit
 * one): vaddss of vaddsd, vandps of vandpd, vmovd of vmovq, vpslld of
 * vpsllq, vroundss of vroundsd, the W 0 forms of FMA and vscalefsd; vcvtsi2ss and vcvttss2si keep
 * W 1, for 64-bit GPRs.  Those of neither (vxorps, vmovaps) are kept. */
static inline uint32_t
x86_single(uint32_t op)
{
    unsigned opc = _X86_OPC(op), pp = _X86_PP(op), map = _X86_MAP(op);
    uint32_t w = X86_OP(0, 0, 0, 1);

    if (map == 0)
        return op & ~w;
    if (map == 1 && opc == 0x73)                        /* vpsllq, vpsrlq */
        return (op & ~0xffu) | 0x72 | X86_SINGLE;
    if (map == 1 && (opc == 0x6e || opc == 0x7e))       /* vmovq */
        return (op & ~w) | X86_SINGLE;
    if (map == 1 && pp == 3 && (opc == 0x2a || opc == 0x2c))
        return (op & ~X86_OP(1, 0, 0, 0)) | X86_SINGLE;
    if (map == 1 && pp == 3)                            /* sd -> ss */
        return (op & ~(X86_OP(1, 0, 0, 0) | w)) | X86_SINGLE;
    if (map == 1 && pp == 1)                            /* pd -> ps */
    {
        FLINT_ASSERT(opc == 0x54 || opc == 0x56 || opc == 0x57 || opc == 0x2e);
        return (op & ~X86_OP(3, 0, 0, 0)) | X86_SINGLE;
    }
    if (map == 2)                                       /* FMA, vscalef */
        return (op & ~w) | X86_SINGLE;
    if (map == 3)                                       /* vroundsd */
    {
        FLINT_ASSERT(opc == 0x0b);
        return ((op & ~0xffu) | 0x0a) | X86_SINGLE;
    }
    FLINT_ASSERT(map == 1 && pp == 0);
    return op | X86_SINGLE;
}

/* The op on ymm registers of a scalar op on doubles above, or on floats
 * with single: vaddpd or vaddps of vaddsd, vmovupd or vmovups of vmovsd, the
 * packed FMAs of the scalar ones, and so on; the bitwise ops and shifts of
 * whole registers; and the ops on vectors for doubles, for floats if single.
 * (A packed vsqrt or vround has no operand vvvv.) */
static inline uint32_t
x86_packed(uint32_t op, int single)
{
    unsigned opc = _X86_OPC(op), pp = _X86_PP(op), map = _X86_MAP(op);
    const uint32_t w = X86_OP(0, 0, 0, 1);

    FLINT_ASSERT(op & (X86_VEX | X86_EVEX));
    if (single)
        op = (op & ~w) | X86_SINGLE;

    if (map == 3)
    {
        /* (vroundpd, vblendpd and vblendvpd, each one after that of floats,
           and vpermilpd, of an xmm register) */
        if (opc == 0x0b)
            return (op & ~0xffu) | (single ? 0x08 : 0x09) | X86_L256;
        if (opc == 0x0d || opc == 0x05 || opc == 0x4b)
            return op - (single != 0);
        if (opc == 0x25)                                /* vpternlogd */
            return op | X86_L256;
        FLINT_ASSERT(opc == 0x19 || opc == 0x18);       /* vextractf128, vinsertf128 */
        return op;
    }
    if (map == 2 && opc == 0x19)                        /* vbroadcastsd */
        return op - (single != 0);
    if (map == 2)                                       /* FMA, vscalef */
        return (op - 1) | X86_L256;
    FLINT_ASSERT(map == 1);
    if (opc == 0x7a || opc == 0x78)                     /* vcvtuqq2pd, vcvttpd2uqq */
    {
        FLINT_ASSERT(!single);
        return op | X86_L256;
    }
    if (opc == 0x73)                                    /* vpsllq, vpsrlq */
        return (op - (single != 0)) | X86_L256;
    FLINT_ASSERT(pp == 3 || (pp == 1 && (opc == 0x54 || opc == 0x56 || opc == 0x57)));
    (void) pp;
    /* (the prefix of pd is 66, and ps has none) */
    return (op & ~X86_OP(3, 0, 0, 0)) | X86_OP(single ? 0 : 1, 0, 0, 0) | X86_L256;
}

/* The op on lanes of 64 bits of an op above on limbs of 32 (X86_VPADDD to X86_VPCMPUD,
 * but for X86_VPMULUDQ and on), of ymm registers: vpaddq of vpaddd, and so on.  Those
 * with no form for AVX2 (vpminuq, vpmaxuq, vpsraq and vpmullq) are made EVEX ops. */
static inline uint32_t
x86_quad(uint32_t op)
{
    unsigned opc = _X86_OPC(op), map = _X86_MAP(op), to = opc;
    int evex = 0;

    FLINT_ASSERT((op & X86_SINGLE) && _X86_PP(op) == 1);
    if (map == 1)
        switch (opc)
        {
            case 0xfe: to = 0xd4; break;                /* vpaddq */
            case 0xfa: to = 0xfb; break;                /* vpsubq */
            case 0xf2: to = 0xf3; break;                /* vpsllq, by an xmm register */
            case 0xd2: to = 0xd3; break;                /* vpsrlq */
            case 0x76:                                  /* vpcmpeqq */
                return X86_OP(1, 2, 0x29, 0) | X86_VEX | X86_L256;
            default:
                FLINT_ASSERT(opc == 0x72);
                if (_X86_REG(op) == 6 || _X86_REG(op) == 2)
                    to = 0x73;                          /* vpsllq, vpsrlq */
                else
                    evex = 1;                           /* vpsraq, vprolq */
        }
    else
    {
        FLINT_ASSERT(map == 2 ? (opc == 0x3b || opc == 0x3f || opc == 0x15 || opc == 0x14
                         || opc == 0x40)
                     : (map == 3 && opc == 0x1e));
        evex = 1;
    }
    op = (op & ~(0xffu | X86_SINGLE)) | to;
    return evex ? (op & ~X86_VEX) | X86_EVEX | X86_OP(0, 0, 0, 1) : op;
}

/* The op on zmm registers of an op of x86_packed on ymm registers (an op on
 * xmm registers is kept). */
static inline uint32_t
x86_zmm(uint32_t op)
{
    return (op & X86_L256) ? (op & ~X86_L256) | X86_L512 : op;
}

/* The op, of 64-bit operands (REX.W or VEX.W 1), at an operand size of
 * bits: 32 (W 0); 16 (and the prefix 66), for an op with no prefix and no
 * VEX; 8, for the shifts c1 and d3 and the store 89, by their byte forms
 * (c0, d2, 88). */
static inline uint32_t
x86_sized(uint32_t op, unsigned bits)
{
    const uint32_t w = X86_OP(0, 0, 0, 1);
    unsigned opc = _X86_OPC(op);

    FLINT_ASSERT(bits == 8 || bits == 16 || bits == 32 || bits == 64);
    FLINT_ASSERT(bits == 64 || _X86_W(op));
    if (bits == 64)
        return op;
    op &= ~w;
    if (bits == 16)
    {
        FLINT_ASSERT(_X86_PP(op) == 0 && !(op & (X86_VEX | X86_EVEX)));
        return op | X86_OP(1, 0, 0, 0);
    }
    if (bits == 8)
    {
        FLINT_ASSERT(_X86_MAP(op) == 0 && !(op & (X86_VEX | X86_EVEX))
                     && (opc == 0xc1 || opc == 0xd3 || opc == 0x89));
        return (op - 1) | ((opc == 0x89) ? X86_BREG : X86_BYTE);
    }
    return op;
}

/* The EVEX op of a VEX op of the doubles above: W 1 but for those of
 * singles (pp 0: vxorps, vmovaps), as for doubles and 64-bit GPRs, and
 * but for ops of floats, whose W stays.  (Not of vpcmpeqd or vcmpsd,
 * whose EVEX forms write a mask register.) */
static inline uint32_t
x86_evex_of(uint32_t op)
{
    if (op & X86_EVEX)
        return op;
    FLINT_ASSERT((op & X86_VEX) && _X86_OPC(op) != 0x76 && _X86_OPC(op) != 0xc2);
    if (op & X86_SINGLE)
        return (op & ~X86_VEX) | X86_EVEX;
    return (op & ~(X86_VEX | X86_OP(0, 0, 0, 1))) | X86_EVEX | X86_OP(0, 0, 0, _X86_PP(op) != 0);
}

/* The EVEX prefix of op, for reg, vvvv (0 to 31), the high bits x of the
 * index (or of rm, a register) and b of the base (or rm), and the mask
 * register aaa. */
static inline unsigned
_x86_evex_head(uint8_t * s, uint32_t op, unsigned reg, unsigned vvvv, unsigned x, unsigned b,
        unsigned aaa)
{
    FLINT_ASSERT((op & X86_EVEX) && _X86_MAP(op) != 0 && reg < 32 && vvvv < 32 && aaa < 8);
    s[0] = 0x62;
    s[1] = (uint8_t) ((~reg & 8) << 4 | (~x & 1) << 6 | (~b & 1) << 5 | (~reg & 16) | _X86_MAP(op));
    s[2] = (uint8_t) (_X86_W(op) << 7 | (~vvvv & 15) << 3 | 4 | _X86_PP(op));
    s[3] = (uint8_t) (_X86_L(op) << 5 | (~vvvv & 16) >> 1 | aaa);
    s[4] = _X86_OPC(op);
    return 5;
}

/* EVEX op reg, vvvv, rm (registers: xmm, or a GPR or k where op takes
 * one), under the mask aaa. */
static inline unsigned
x86_evex(uint8_t * s, uint32_t op, unsigned reg, unsigned vvvv, unsigned rm, unsigned aaa)
{
    unsigned n;

    FLINT_ASSERT(rm < 32);
    n = _x86_evex_head(s, x86_evex_of(op), reg, vvvv, rm >> 4, rm >> 3, aaa);
    s[n++] = 0xc0 | (reg & 7) << 3 | (rm & 7);
    return n;
}

/* The bytes of the operand in memory of an EVEX op: 8, 4 for X86_SINGLE, 32 for
 * X86_L256 or 64 for X86_L512, and a half or quarter of these for elements of 16 or
 * 8 bits (vpmovzxwd, vpmovdw; vpmovzxbd, vpmovdb). */
static inline int
_x86_evex_bytes(uint32_t op)
{
    int n = (op & X86_L512) ? 64 : (op & X86_L256) ? 32 : (op & X86_SINGLE) ? 4 : 8;

    if (_X86_MAP(op) == 2 && (_X86_OPC(op) == 0x33 || _X86_OPC(op) == 0x31))
        n /= (_X86_OPC(op) == 0x33) ? 2 : 4;
    return n;
}

/* EVEX op reg, vvvv, [m]. */
static inline unsigned
x86_evex_m(uint8_t * s, uint32_t op, unsigned reg, unsigned vvvv, x86_mem m)
{
    unsigned index = (m.index == X86_NOREG) ? 0 : m.index;
    unsigned base = (m.base == X86_NOREG) ? 0 : m.base;
    unsigned n = _x86_evex_head(s, x86_evex_of(op), reg, vvvv, index >> 3, base >> 3, 0);

    return n + _x86_modmem_n(s + n, reg, &m, _x86_evex_bytes(op));
}

/* EVEX op reg, [m] of vectors, only of the lanes set in the mask register k: a
 * store leaves the other lanes in memory as they are, a load (zero = 1) sets
 * them to 0.  Lanes that are not set are not accessed, and never fault. */
static inline unsigned
x86_evex_mk(uint8_t * s, uint32_t op, unsigned reg, x86_mem m, unsigned k, int zero)
{
    unsigned n = x86_evex_m(s, op, reg, 0, m);

    FLINT_ASSERT((op & (X86_L256 | X86_L512)) && k > 0 && k < 8);
    s[3] |= (uint8_t) ((zero != 0) << 7 | k);
    return n;
}

/* op reg, vvvv, rm of doubles: by VEX if it has one and all are below 16
 * (as LLVM makes it), else by EVEX. */
static inline unsigned
x86_vx(uint8_t * s, uint32_t op, unsigned reg, unsigned vvvv, unsigned rm)
{
    if (!(op & (X86_EVEX | X86_L512)) && reg < 16 && vvvv < 16 && rm < 16)
        return x86_vex(s, op, reg, vvvv, rm);
    return x86_evex(s, op, reg, vvvv, rm, 0);
}

static inline unsigned
x86_vx_m(uint8_t * s, uint32_t op, unsigned reg, unsigned vvvv, x86_mem m)
{
    if (!(op & (X86_EVEX | X86_L512)) && reg < 16 && vvvv < 16)
        return x86_vex_m(s, op, reg, vvvv, m);
    return x86_evex_m(s, op, reg, vvvv, m);
}

/* x86_vx with an imm8 */
static inline unsigned
x86_vx_i8(uint8_t * s, uint32_t op, unsigned reg, unsigned vvvv, unsigned rm, unsigned imm)
{
    unsigned n = x86_vx(s, op, reg, vvvv, rm);

    FLINT_ASSERT(imm < 256);
    s[n++] = (uint8_t) imm;
    return n;
}

/* x86_vex_shift, of xmm0 to xmm31 */
static inline unsigned
x86_vx_shift(uint8_t * s, uint32_t op, unsigned d, unsigned a, unsigned imm)
{
    FLINT_ASSERT(imm < 64);
    return x86_vx_i8(s, op, _X86_REG(op), d, a, imm);
}

/* vmovaps d, a, of xmm0 to xmm31 */
static inline unsigned
x86_vmovaps_x(uint8_t * s, unsigned d, unsigned a)
{
    if (d < 16 && a < 16)
        return x86_vmovaps(s, d, a);
    return x86_evex(s, X86_VMOVAPS, d, 0, a, 0);
}

/* all ones in xmm d: vpcmpeqd d, d, d, or for d from 16 on, vpternlogd */
static inline unsigned
x86_vones(uint8_t * s, unsigned d)
{
    if (d < 16)
        return x86_vex(s, X86_VPCMPEQD, d, d, d);
    return x86_vx_i8(s, X86_VPTERNLOGD, d, d, d, 255);
}

/* the same of ymm registers */
static inline unsigned
x86_vmovaps_y(uint8_t * s, unsigned d, unsigned a)
{
    if (d < 16 && a < 16)
        return (a >= 8 && d < 8) ? x86_vex(s, (X86_VMOVAPS + 1) | X86_L256, a, 0, d)
                                 : x86_vex(s, X86_VMOVAPS | X86_L256, d, 0, a);
    return x86_evex(s, X86_VMOVAPS | X86_L256, d, 0, a, 0);
}

static inline unsigned
x86_vones_y(uint8_t * s, unsigned d)
{
    if (d < 16)
        return x86_vex(s, X86_VPCMPEQD | X86_L256, d, d, d);
    return x86_vx_i8(s, X86_VPTERNLOGD | X86_L256, d, d, d, 255);
}

/* and of zmm registers */
static inline unsigned
x86_vmovaps_z(uint8_t * s, unsigned d, unsigned a)
{
    return x86_evex(s, X86_VMOVAPS | X86_L512, d, 0, a, 0);
}

static inline unsigned
x86_vones_z(uint8_t * s, unsigned d)
{
    return x86_vx_i8(s, X86_VPTERNLOGD | X86_L512, d, d, d, 255);
}

/* Instructions **************************************************************/

/* vzeroupper: the high halves of all ymm registers 0, without which code
 * with legacy SSE ops after is slow. */
static inline unsigned
x86_vzeroupper(uint8_t * s)
{
    s[0] = 0xc5;
    s[1] = 0xf8;
    s[2] = 0x77;
    return 3;
}

/* mov r, imm: mov r32, imm32 if it fits in 32 bits unsigned (which
 * zero-extends), mov r, imm32 sign-extended if it fits that way, else
 * movabs. */
static inline unsigned
x86_mov_ri(uint8_t * s, unsigned r, uint64_t imm)
{
    unsigned n = 0, k;

    FLINT_ASSERT(r < 16);

    if (imm <= UINT32_MAX)
    {
        if (r >= 8)
            s[n++] = 0x41;
        s[n++] = 0xb8 | (r & 7);
        return n + _x86_put32(s + n, (uint32_t) imm);
    }

    if ((int64_t) imm >= INT32_MIN && (int64_t) imm <= INT32_MAX)
    {
        n = x86_rr(s, X86_OP(0, 0, 0xc7, 1), 0, r);
        return n + _x86_put32(s + n, (uint32_t) imm);
    }

    s[n++] = 0x48 | ((r >> 3) & 1);
    s[n++] = 0xb8 | (r & 7);
    for (k = 0; k < 8; k++)
        s[n++] = (uint8_t) (imm >> (8 * k));
    return n;
}

/* xchg a, b (a != b), in the short form if one is rax. */
static inline unsigned
x86_xchg(uint8_t * s, unsigned a, unsigned b)
{
    FLINT_ASSERT(a != b);

    if (b == X86_RAX)
    {
        b = a;
        a = X86_RAX;
    }

    if (a == X86_RAX && b != X86_RAX)
    {
        s[0] = 0x48 | ((b >> 3) & 1);
        s[1] = 0x90 | (b & 7);
        return 2;
    }

    return x86_rr(s, X86_XCHG, a, b);
}

/* setcc r (its low byte; the rest is kept). */
static inline unsigned
x86_setcc(uint8_t * s, x86_cond_t cc, unsigned r)
{
    return x86_rr(s, X86_SETCC + cc, 0, r);
}

/* cmovcc reg, rm: reg = rm if cc. */
static inline unsigned
x86_cmov(uint8_t * s, x86_cond_t cc, unsigned reg, unsigned rm)
{
    return x86_rr(s, X86_CMOV + cc, reg, rm);
}

/* Branches to rel bytes after the end of the instruction. */
static inline unsigned
x86_jcc(uint8_t * s, x86_cond_t cc, int32_t rel)
{
    s[0] = 0x0f;
    s[1] = 0x80 | cc;
    return 2 + _x86_put32(s + 2, (uint32_t) rel);
}

static inline unsigned
x86_jcc8(uint8_t * s, x86_cond_t cc, int32_t rel)
{
    FLINT_ASSERT(_x86_fits8(rel));
    s[0] = 0x70 | cc;
    s[1] = (uint8_t) rel;
    return 2;
}

static inline unsigned
x86_jmp(uint8_t * s, int32_t rel)
{
    s[0] = 0xe9;
    return 1 + _x86_put32(s + 1, (uint32_t) rel);
}

static inline unsigned
x86_jmp8(uint8_t * s, int32_t rel)
{
    FLINT_ASSERT(_x86_fits8(rel));
    s[0] = 0xeb;
    s[1] = (uint8_t) rel;
    return 2;
}

/* jrcxz: branches if rcx is 0, reading no flags. */
static inline unsigned
x86_jrcxz(uint8_t * s, int32_t rel)
{
    FLINT_ASSERT(_x86_fits8(rel));
    s[0] = 0xe3;
    s[1] = (uint8_t) rel;
    return 2;
}

/* clc: CF = 0, writing no other flag. */
static inline unsigned
x86_clc(uint8_t * s)
{
    s[0] = 0xf8;
    return 1;
}

static inline unsigned
x86_call(uint8_t * s, int32_t rel)
{
    s[0] = 0xe8;
    return 1 + _x86_put32(s + 1, (uint32_t) rel);
}

static inline unsigned
x86_push(uint8_t * s, unsigned r)
{
    unsigned n = 0;

    FLINT_ASSERT(r < 16);
    if (r >= 8)
        s[n++] = 0x41;
    s[n++] = 0x50 | (r & 7);
    return n;
}

static inline unsigned
x86_pop(uint8_t * s, unsigned r)
{
    unsigned n = 0;

    FLINT_ASSERT(r < 16);
    if (r >= 8)
        s[n++] = 0x41;
    s[n++] = 0x58 | (r & 7);
    return n;
}

/* cqo: rdx = the sign of rax, for idiv */
static inline unsigned
x86_cqo(uint8_t * s)
{
    s[0] = 0x48;
    s[1] = 0x99;
    return 2;
}

static inline unsigned
x86_ret(uint8_t * s)
{
    s[0] = 0xc3;
    return 1;
}

static inline unsigned
x86_nop(uint8_t * s)
{
    s[0] = 0x90;
    return 1;
}

/* lea reg, [rip + disp]: the address disp bytes after the instruction. */
static inline unsigned
x86_lea_rip(uint8_t * s, unsigned reg, int32_t disp)
{
    FLINT_ASSERT(reg < 16);
    s[0] = 0x48 | ((reg >> 3) & 1) << 2;
    s[1] = 0x8d;
    s[2] = (reg & 7) << 3 | 5;
    return 3 + _x86_put32(s + 3, (uint32_t) disp);
}

/* imul reg, rm, imm with an imm32 always, for an imm set after (in the
 * last four bytes). */
static inline unsigned
x86_imul_ri32(uint8_t * s, unsigned reg, unsigned rm, int32_t imm)
{
    unsigned n = x86_rr(s, X86_OP(0, 0, 0x69, 1), reg, rm);

    return n + _x86_put32(s + n, (uint32_t) imm);
}

/* jmp r: to the address in r. */
static inline unsigned
x86_jmp_r(uint8_t * s, unsigned r)
{
    unsigned n = 0;

    FLINT_ASSERT(r < 16);
    if (r >= 8)
        s[n++] = 0x41;
    s[n++] = 0xff;
    s[n++] = 0xe0 | (r & 7);
    return n;
}

/* A nop of n bytes, 1 or 3 to 9 (nop, or nop dword or word ptr [rax], [rax
 * + disp], [rax + rax + disp] with a disp8 or disp32 of 0). */
static inline unsigned
x86_nop_n(uint8_t * s, unsigned n)
{
    static const uint8_t nop[10][9] = {
        { 0 }, { 0x90 }, { 0 },
        { 0x0f, 0x1f, 0x00 },
        { 0x0f, 0x1f, 0x40, 0x00 },
        { 0x0f, 0x1f, 0x44, 0x00, 0x00 },
        { 0x66, 0x0f, 0x1f, 0x44, 0x00, 0x00 },
        { 0x0f, 0x1f, 0x80, 0x00, 0x00, 0x00, 0x00 },
        { 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00 },
        { 0x66, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00 }
    };
    unsigned k;

    FLINT_ASSERT(n >= 1 && n <= 9 && n != 2);
    for (k = 0; k < n; k++)
        s[k] = nop[n][k];
    return n;
}

/* Nops of n bytes in all, as few as may be. */
static inline unsigned
x86_nops(uint8_t * s, unsigned n)
{
    unsigned k = 0, m;

    while (k < n)
    {
        m = n - k;
        m = (m > 9) ? ((m == 11) ? 8 : 9) : (m == 2) ? 1 : m;
        k += x86_nop_n(s + k, m);
    }
    return n;
}

#endif

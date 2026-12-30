/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "gr.h"
#include "dfloat.h"
#include "mpn_mod.h"
#include "slp.h"

#define Z SLP_TYPE_MASK(SLP_Z64)
#define C SLP_TYPE_MASK(SLP_CARRY)
#define M SLP_TYPE_MASK(SLP_MAIN)
#define V SLP_VARIABLE
#define L SLP_OP_LIMB
#define O SLP_OP_ORDERED
#define F SLP_OP_FLOAT
#define FO (SLP_OP_FLOAT | SLP_OP_FLOAT_ONLY)
#define L64 (SLP_OP_LIMB | SLP_OP_LIMB64)
#define S SLP_OP_SHIFT

/* (ops are a byte of the record) */
STATIC_ASSERT(SLP_OP_COUNT <= 256);

const slp_op_info_struct slp_op_info[SLP_OP_COUNT] =
{
    /*                        name           imm in out types      flags */
    [SLP_OP_RETURN]        = {"return",        0, 2, 0, Z | C | M, L | F},
    [SLP_OP_CALL]          = {"call",          1, V, V, Z | C | M, F},
    [SLP_OP_LOOP_BEGIN]    = {"loop_begin",    2, V, V, Z | C | M, F},
    [SLP_OP_LOOP_END]      = {"loop_end",      1, V, V, Z | C | M, F},
    [SLP_OP_SEAM]          = {"seam",          1, V, V, Z | C | M, F},
    [SLP_OP_DO_BEGIN]      = {"do_begin",      0, V, V, Z | C | M, F},
    [SLP_OP_DO_END]        = {"do_end",        1, V, V, Z | C | M, F},
    [SLP_OP_IF]            = {"if",            0, 1, 0, C,         0},
    [SLP_OP_ELSE]          = {"else",          1, V, 0, Z | C | M, F},
    [SLP_OP_FI]            = {"fi",            1, V, V, Z | C | M, F},

    [SLP_OP_LOAD]          = {"load",          2, 1, 1, Z | M,     F},
    [SLP_OP_STORE]         = {"store",         2, 2, 0, Z | M,     F},
    [SLP_OP_LOAD_IF]       = {"load_if",       2, 2, 1, Z | M,     F},
    [SLP_OP_STORE_IF]      = {"store_if",      2, 3, 0, Z | M,     F},
    [SLP_OP_ASSUME]        = {"assume",        0, 1, 0, C,         0},

    [SLP_OP_MOVE]          = {"move",          0, 1, 1, Z | C | M, F},
    [SLP_OP_SEL]           = {"sel",           0, 3, 1, Z | C | M, F},

    [SLP_OP_ADD]           = {"add",           0, 2, 1, Z | M,     F},
    [SLP_OP_SUB]           = {"sub",           0, 2, 1, Z | M,     F},
    [SLP_OP_NEG]           = {"neg",           0, 1, 1, Z | M,     F},
    [SLP_OP_MUL]           = {"mul",           0, 2, 1, Z | M,     F},
    [SLP_OP_MULLO]         = {"mullo",         0, 2, 1, M,         L},
    [SLP_OP_MULHI]         = {"mulhi",         0, 2, 1, M,         L},
    [SLP_OP_MULFULL]       = {"mulfull",       0, 2, 2, M,         L},
    [SLP_OP_FMA]           = {"fma",           0, 3, 1, M,         F},
    [SLP_OP_SQR]           = {"sqr",           0, 1, 1, Z | M,     F},
    [SLP_OP_MUL_2EXP]      = {"mul_2exp",      0, 2, 1, Z | M,     F | S},
    [SLP_OP_DIV_2EXP]      = {"div_2exp",      0, 2, 1, Z | M,     F | S},
    [SLP_OP_NOT]           = {"not",           0, 1, 1, Z | C | M, L},
    [SLP_OP_AND]           = {"and",           0, 2, 1, Z | C | M, L},
    [SLP_OP_OR]            = {"or",            0, 2, 1, Z | C | M, L},
    [SLP_OP_XOR]           = {"xor",           0, 2, 1, Z | C | M, L},
    [SLP_OP_MIN]           = {"min",           0, 2, 1, Z | M,     O | F},
    [SLP_OP_MAX]           = {"max",           0, 2, 1, Z | M,     O | F},
    [SLP_OP_CLZ]           = {"clz",           0, 1, 1, M,         L},
    [SLP_OP_EQ]            = {"eq",            0, 2, 1, Z | C | M, F},
    [SLP_OP_NE]            = {"ne",            0, 2, 1, Z | C | M, F},
    [SLP_OP_LT]            = {"lt",            0, 2, 1, Z | M,     O | F},
    [SLP_OP_LE]            = {"le",            0, 2, 1, Z | M,     O | F},
    [SLP_OP_ADC]           = {"adc",           0, 3, 2, M,         L},
    [SLP_OP_SBB]           = {"sbb",           0, 3, 2, M,         L},
    [SLP_OP_DIV]           = {"div",           0, 2, 1, Z | M,     F},
    [SLP_OP_REM]           = {"rem",           0, 2, 1, Z | M,     0},
    [SLP_OP_DIVREM]        = {"divrem",        0, 2, 2, Z | M,     0},
    [SLP_OP_DIVREM_PREINV] = {"divrem_preinv", 0, 3, 2, M,         L64},
    [SLP_OP_UDIVREM_2BY1]  = {"udivrem_2by1",  0, 4, 2, M,         L64},
    [SLP_OP_INV]           = {"inv",           0, 1, 1, M,         F},
    [SLP_OP_ABS]           = {"abs",           0, 1, 1, M,         FO},
    [SLP_OP_SQRT]          = {"sqrt",          0, 1, 1, M,         FO},
    [SLP_OP_SET_Z64]       = {"set_z64",       0, 1, 1, M,         L | F},
    [SLP_OP_GET_Z64]       = {"get_z64",       0, 1, 1, M,         L | F},
    [SLP_OP_ROTL]          = {"rotl",          0, 2, 1, M,         L | S},
    [SLP_OP_ROTR]          = {"rotr",          0, 2, 1, M,         L | S},
    [SLP_OP_CTZ]           = {"ctz",           0, 1, 1, M,         L},
    [SLP_OP_POPCNT]        = {"popcnt",        0, 1, 1, M,         L},
    [SLP_OP_MADD52LO]      = {"madd52lo",      0, 3, 1, M,         L64},
    [SLP_OP_MADD52HI]      = {"madd52hi",      0, 3, 1, M,         L64},
    [SLP_OP_ROUND]         = {"round",         0, 1, 1, M,         FO},
    [SLP_OP_FLOOR]         = {"floor",         0, 1, 1, M,         FO},
    [SLP_OP_CEIL]          = {"ceil",          0, 1, 1, M,         FO},
    [SLP_OP_GET_BITS]      = {"get_bits",      0, 1, 1, M,         FO},
    [SLP_OP_SET_BITS]      = {"set_bits",      0, 1, 1, M,         FO},
    [SLP_OP_FROM_WORD]     = {"from_word",     0, 1, 1, M,         FO | SLP_OP_FLOAT64},
    [SLP_OP_TO_WORD]       = {"to_word",       0, 1, 1, M,         FO | SLP_OP_FLOAT64},

    [SLP_OP_BROADCAST]     = {"broadcast",     0, 1, 1, Z | C | M, F},
    [SLP_OP_INSERT]        = {"insert",        1, 2, 1, Z | C | M, F},
    [SLP_OP_EXTRACT]       = {"extract",       1, 1, 1, Z | C | M, F},
    [SLP_OP_ANY]           = {"any",           0, 1, 1, C,         0},
    [SLP_OP_PERM]          = {"perm",          1, 1, 1, Z | C | M, F},
    [SLP_OP_BITS]          = {"bits",          0, 1, 1, Z,         0},
};

int
_slp_ctx_limb(const gr_ctx_t ctx)
{
    return (ctx->which_ring == GR_CTX_LIMB) ? 8 * (int) ctx->sizeof_elem : 0;
}

int
_slp_ctx_nmod(const gr_ctx_t ctx)
{
    if (FLINT_BITS != 64 || (ctx->which_ring != GR_CTX_NMOD && ctx->which_ring != GR_CTX_NMOD32))
        return 0;
    return 8 * (int) ctx->sizeof_elem;
}

int
_slp_ctx_mpn_mod(const gr_ctx_t ctx)
{
    if (FLINT_BITS != 64 || ctx->which_ring != GR_CTX_MPN_MOD)
        return 0;
    return (int) MPN_MOD_CTX_NLIMBS(ctx);
}

int
_slp_ctx_float(gr_ctx_t ctx)
{
    if (ctx->which_ring == GR_CTX_DFLOAT && DFLOAT_CTX_N(ctx) == 1
            && !DFLOAT_CTX_BALL(ctx) && !DFLOAT_CTX_COMPLEX(ctx))
        return 64;

    if (ctx->which_ring == GR_CTX_FFLOAT)
        return 32;

    return 0;
}

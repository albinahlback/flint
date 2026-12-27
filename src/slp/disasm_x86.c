/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <stdio.h>
#include <stdarg.h>
#include "jit.h"
#include "x86.h"

/* A disassembler for the x86-64 instructions the encoder (x86.h) makes, in
 * the forms it makes them: 64-bit operands, or 32 bits (for the ALU ops,
 * shifts, unary ops, imul, lea, adcx and adox, lzcnt, mov, the BMI ops),
 * 16 or 8 (for shifts and rotations, stores, and movzx; 8 for setcc), of
 * doubles or floats (single precision) or vectors of them of 256 or 512 bits (and
 * what takes 128 bits from those), at most one legacy
 * prefix, a VEX (of two bytes or three) or EVEX, and rip-relative
 * addresses for lea alone.  The text is LLVM's in Intel syntax (as llvm-mc
 * --disassemble --output-asm-variant=1 prints it, with single spaces,
 * without its comments), so that the two can be compared.  Branch targets are offsets
 * from the end of the instruction. */

static const char * _r64[16] = {
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"
};

static const char * _r32[16] = {
    "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi",
    "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d"
};

static const char * _r16[16] = {
    "ax", "cx", "dx", "bx", "sp", "bp", "si", "di",
    "r8w", "r9w", "r10w", "r11w", "r12w", "r13w", "r14w", "r15w"
};

/* with a REX prefix */
static const char * _r8[16] = {
    "al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil",
    "r8b", "r9b", "r10b", "r11b", "r12b", "r13b", "r14b", "r15b"
};

static const char * _cond[16] = {
    "o", "no", "b", "ae", "e", "ne", "be", "a",
    "s", "ns", "p", "np", "l", "ge", "le", "g"
};

static const char * _alu[8] = { "add", "or", "adc", "sbb", "and", "sub", "xor", "cmp" };

/* The instruction being decoded. */
typedef struct
{
    const uint8_t * c;
    size_t len;
    size_t k;               /* bytes read */
    int ok;                 /* 0 once something is not in the subset */
    unsigned pp;            /* 0, 1 (66), 2 (F3), 3 (F2) */
    unsigned rex;           /* the REX byte, or 0 */
    unsigned w;
    /* ModRM */
    unsigned mod, reg, rm;  /* reg and rm extended; rm the base if mod < 3 */
    int rip;                /* the address is rip-relative ... */
    int lea;                /* ... of a lea, which may have one */
    int32_t n8;             /* the unit of an 8-bit displacement (the bytes
                               of the operand for EVEX, else 1) */
    x86_mem m;
    char mem[64];           /* the memory operand, without its size */
}
_dis;

static unsigned
_byte(_dis * d)
{
    if (d->k >= d->len)
    {
        d->ok = 0;
        return 0;
    }
    return d->c[d->k++];
}

static int32_t
_imm32(_dis * d)
{
    uint32_t x = 0;
    int k;

    for (k = 0; k < 4; k++)
        x |= (uint32_t) _byte(d) << (8 * k);
    return (int32_t) x;
}

static int32_t
_imm8(_dis * d)
{
    return (int8_t) _byte(d);
}

/* Reads ModRM and what follows it, with rx and bx the high bits of reg
 * and of rm or the base. */
static void
_modrm(_dis * d, unsigned rx, unsigned xx, unsigned bx)
{
    unsigned b = _byte(d), base, index;
    int32_t disp = 0;
    char * s = d->mem;
    size_t n = sizeof(d->mem), k = 0;

    d->mod = b >> 6;
    d->reg = ((b >> 3) & 7) | rx << 3;
    d->rm = (b & 7) | bx << 3;
    if (d->mod == 3)
        return;

    base = d->rm;
    index = X86_NOREG;
    d->m.scale = 0;
    if ((b & 7) == 4)
    {
        unsigned sib = _byte(d);

        d->m.scale = sib >> 6;
        index = ((sib >> 3) & 7) | xx << 3;
        if (index == X86_RSP)
            index = X86_NOREG;
        base = (sib & 7) | bx << 3;
        if ((sib & 7) == 5 && d->mod == 0)
            base = X86_NOREG;
        /* (the encoder makes no index only for a base of rsp or r12, or
           none, and then no scale) */
        if (index == X86_NOREG && (d->m.scale != 0 || (base != X86_NOREG && (base & 7) != 4)))
            d->ok = 0;
    }
    else if ((b & 7) == 5 && d->mod == 0)
    {
        disp = _imm32(d);
        d->rip = 1;
        d->m.base = d->m.index = X86_NOREG;
        d->m.disp = disp;
        if (disp < 0)
            snprintf(s, n, "[rip - %lld]", -(long long) disp);
        else
            snprintf(s, n, "[rip + %d]", (int) disp);
        return;
    }

    if (d->mod == 1)
        disp = _imm8(d) * d->n8;
    else if (d->mod == 2 || base == X86_NOREG)
        disp = _imm32(d);

    d->m.base = base;
    d->m.index = index;
    d->m.disp = disp;

    k += snprintf(s + k, n - k, "[");
    if (base != X86_NOREG)
        k += snprintf(s + k, n - k, "%s", _r64[base]);
    if (index != X86_NOREG)
    {
        if (base != X86_NOREG)
            k += snprintf(s + k, n - k, " + ");
        if (d->m.scale != 0 || base == X86_NOREG)
            k += snprintf(s + k, n - k, "%d*", 1 << d->m.scale);
        k += snprintf(s + k, n - k, "%s", _r64[index]);
    }
    if (base == X86_NOREG && index == X86_NOREG)
        k += snprintf(s + k, n - k, "%d", (int) disp);
    else if (disp > 0)
        k += snprintf(s + k, n - k, " + %d", (int) disp);
    else if (disp < 0)
        k += snprintf(s + k, n - k, " - %lld", -(long long) disp);
    snprintf(s + k, n - k, "]");
}

/* Register r of sz bits (a byte register as with a REX prefix). */
static const char *
_reg(unsigned r, unsigned sz)
{
    return (sz == 64) ? _r64[r] : (sz == 32) ? _r32[r] : (sz == 16) ? _r16[r] : _r8[r];
}

/* The rm operand of sz bits: a register, or memory. */
static const char *
_rms(_dis * d, char * buf, size_t n, unsigned sz)
{
    if (d->mod == 3)
        return _reg(d->rm, sz);
    snprintf(buf, n, "%s ptr %s", (sz == 64) ? "qword" : (sz == 32) ? "dword"
                                  : (sz == 16) ? "word" : "byte", d->mem);
    return buf;
}

/* The rm operand: a 64-bit register, or a qword in memory. */
static const char *
_rm(_dis * d, char * buf, size_t n)
{
    return _rms(d, buf, n, 64);
}

/* Whether the byte registers r (of reg) and q (of rm), either 16 for none, are
 * named as the encoder makes them: with a REX prefix only if one of them
 * needs it (spl to dil, r8b on). */
static int
_byte_regs(const _dis * d, unsigned r, unsigned q)
{
    int low = (r >= 4 && r < 8) || (q >= 4 && q < 8);

    return d->rex == 0 ? ((r < 4 || r == 16) && (q < 4 || q == 16)) : (d->rex != 0x40 || low);
}

static void
_out(char * s, size_t n, const char * fmt, ...)
{
    va_list ap;

    va_start(ap, fmt);
    vsnprintf(s, n, fmt, ap);
    va_end(ap);
}

/* Decodes one-byte-map ops; returns 0 if op is not one. */
static int
_map0(_dis * d, char * s, size_t n, unsigned op)
{
    char b[80];
    unsigned rx = (d->rex >> 2) & 1, xx = (d->rex >> 1) & 1, bx = d->rex & 1, r;
    unsigned sz = d->w ? 64 : (d->pp == 1) ? 16 : 32;

    /* op rm, reg and op reg, rm (of 64 or 32 bits) */
    if (op < 0x40 && ((op & 7) == 1 || (op & 7) == 3) && d->pp == 0)
    {
        _modrm(d, rx, xx, bx);
        if (op & 2) _out(s, n, "%s %s, %s", _alu[op >> 3], _reg(d->reg, sz), _rms(d, b, sizeof(b), sz));
        else _out(s, n, "%s %s, %s", _alu[op >> 3], _rms(d, b, sizeof(b), sz), _reg(d->reg, sz));
        return 1;
    }

    /* mov byte ptr m, r8 */
    if (op == 0x88 && !d->w && d->pp == 0)
    {
        _modrm(d, rx, xx, bx);
        if (d->mod == 3 || !_byte_regs(d, d->reg, 16))
            d->ok = 0;
        _out(s, n, "mov byte ptr %s, %s", d->mem, _r8[d->reg]);
        return 1;
    }

    /* mov word ptr m, r16 */
    if (op == 0x89 && !d->w && d->pp == 1)
    {
        _modrm(d, rx, xx, bx);
        if (d->mod == 3)
            d->ok = 0;
        _out(s, n, "mov word ptr %s, %s", d->mem, _r16[d->reg]);
        return 1;
    }

    /* shifts and rotations, of 64, 32, 16 or 8 bits (c0, d0, d2) */
    if ((op == 0xc1 || op == 0xd1 || op == 0xd3 || op == 0xc0 || op == 0xd0 || op == 0xd2)
            && d->pp <= 1 && !(d->pp == 1 && (d->w || !(op & 1))))
    {
        static const char * sh[8] = { "rol", "ror", NULL, NULL, "shl", "shr", NULL, "sar" };
        unsigned c, z = (op & 1) ? sz : 8;
        const char * name;

        _modrm(d, 0, xx, bx);
        name = sh[d->reg & 7] ? sh[d->reg & 7] : "?";
        if (sh[d->reg & 7] == NULL || d->mod != 3 || (z == 8 && (d->w || !_byte_regs(d, 16, d->rm))))
            d->ok = 0;
        if ((op & 0xfe) == 0xd0)
            _out(s, n, "%s %s", name, _reg(d->rm, z));
        else if ((op & 0xfe) == 0xd2)
            _out(s, n, "%s %s, cl", name, _reg(d->rm, z));
        else
        {
            c = _byte(d);
            if (c == 1 || c >= z)
                d->ok = 0;
            _out(s, n, "%s %s, %u", name, _reg(d->rm, z), c);
        }
        return 1;
    }

    /* (of 16 bits, only the above, and none of the ops below has a prefix) */
    if (d->pp != 0)
        return 0;

    switch (op)
    {
        case 0x85: case 0x89: case 0x8b: case 0x87: case 0x8d:
            if ((op == 0x8b || op == 0x89 || op == 0x8d) && !d->w && d->pp == 0)
            {
                /* (of 32 bits: mov from memory or a register, to memory, lea) */
                _modrm(d, rx, xx, bx);
                if (d->mod == 3 && op != 0x89)
                    d->ok = 0;
                if (op == 0x8b)
                    _out(s, n, "mov %s, dword ptr %s", _r32[d->reg], d->mem);
                else if (op == 0x89)
                    _out(s, n, "mov %s, %s", _rms(d, b, sizeof(b), 32), _r32[d->reg]);
                else
                    _out(s, n, "lea %s, %s", _r32[d->reg], d->mem);
                d->lea = (op == 0x8d);
                return 1;
            }
            if (!d->w || d->pp != 0)
                return 0;
            _modrm(d, rx, xx, bx);
            if (op == 0x85) _out(s, n, "test %s, %s", _rm(d, b, sizeof(b)), _r64[d->reg]);
            else if (op == 0x89) _out(s, n, "mov %s, %s", _rm(d, b, sizeof(b)), _r64[d->reg]);
            else if (op == 0x8b) _out(s, n, "mov %s, %s", _r64[d->reg], _rm(d, b, sizeof(b)));
            else if (op == 0x87)
            {
                if (d->mod != 3 || d->reg == d->rm || d->reg == X86_RAX || d->rm == X86_RAX)
                    d->ok = 0;
                _out(s, n, "xchg %s, %s", _r64[d->reg], _r64[d->rm]);
            }
            else
            {
                if (d->mod == 3)
                    d->ok = 0;
                d->lea = 1;
                _out(s, n, "lea %s, %s", _r64[d->reg], d->mem);
            }
            return 1;

        case 0x81: case 0x83:
            _modrm(d, 0, xx, bx);
        {
            int32_t x = (op == 0x83) ? _imm8(d) : _imm32(d);

            /* (the encoder takes imm8 when it fits; LLVM prints an imm32 of
               32 bits unsigned) */
            if (op == 0x81 && x >= -128 && x <= 127)
                d->ok = 0;
            if (op == 0x81 && sz == 32)
                _out(s, n, "%s %s, %u", _alu[d->reg], _rms(d, b, sizeof(b), sz), (unsigned) x);
            else
                _out(s, n, "%s %s, %d", _alu[d->reg], _rms(d, b, sizeof(b), sz), (int) x);
            return 1;
        }

        case 0xf7:
        {
            static const char * g3[8] = { "test", NULL, "not", "neg", "mul", "imul", "div", "idiv" };

            _modrm(d, 0, xx, bx);
            if (g3[d->reg & 7] == NULL)
                d->ok = 0;
            else if ((d->reg & 7) == 0 && sz == 32)
                _out(s, n, "test %s, %u", _rms(d, b, sizeof(b), sz), (unsigned) _imm32(d));
            else if ((d->reg & 7) == 0)
                _out(s, n, "test %s, %d", _rms(d, b, sizeof(b), sz), (int) _imm32(d));
            else
                _out(s, n, "%s %s", g3[d->reg & 7], _rms(d, b, sizeof(b), sz));
            return 1;
        }

        case 0xff:
            if (d->pp != 0)
                return 0;
            _modrm(d, 0, xx, bx);
            if ((d->reg & 7) <= 1 && d->w)
                _out(s, n, "%s %s", (d->reg & 7) ? "dec" : "inc", _rm(d, b, sizeof(b)));
            else if (((d->reg & 7) == 2 || (d->reg & 7) == 4) && !d->w && d->mod == 3)
                _out(s, n, "%s %s", ((d->reg & 7) == 2) ? "call" : "jmp", _r64[d->rm]);
            else
                d->ok = 0;
            return 1;

        case 0x69: case 0x6b:
            _modrm(d, rx, xx, bx);
            if (d->mod != 3)
                d->ok = 0;
        {
            /* (with an imm32 that would fit in an imm8 too, for a stride
               set after) */
            int32_t x = (op == 0x6b) ? _imm8(d) : _imm32(d);

            if (op == 0x69 && sz == 32)
                _out(s, n, "imul %s, %s, %u", _reg(d->reg, sz), _reg(d->rm, sz), (unsigned) x);
            else
                _out(s, n, "imul %s, %s, %d", _reg(d->reg, sz), _reg(d->rm, sz), (int) x);
            return 1;
        }

        case 0xc7:
            if (!d->w || d->pp != 0)
                return 0;
            _modrm(d, 0, xx, bx);
        {
            int32_t x;

            if (d->reg != 0 || d->mod != 3)
                d->ok = 0;
            x = _imm32(d);
            /* (the encoder takes mov r32 for x >= 0) */
            if (x >= 0)
                d->ok = 0;
            _out(s, n, "mov %s, %d", _r64[d->rm], (int) x);
            return 1;
        }

        case 0x99:
            if (!d->w || d->pp != 0 || d->rex != 0x48)
                return 0;
            _out(s, n, "cqo");
            return 1;

        case 0xc3:
        case 0x90:
            /* (xchg rax, r8 below) */
            if (op == 0x90 && d->rex == 0x49)
                break;
            if (d->rex != 0 || d->pp != 0)
                return 0;
            _out(s, n, (op == 0xc3) ? "ret" : "nop");
            return 1;

        default:
            break;
    }

    if (d->pp != 0)
        return 0;

    if (op >= 0xb8 && op < 0xc0
            && (d->w ? (d->rex & ~1u) == 0x48 : (d->rex == 0 || d->rex == 0x41)))
    {
        r = (op & 7) | bx << 3;
        if (!d->w)
            _out(s, n, "mov %s, %u", _r32[r], (unsigned) _imm32(d));
        else
        {
            uint64_t x = 0;
            int k;

            for (k = 0; k < 8; k++)
                x |= (uint64_t) _byte(d) << (8 * k);
            /* (the encoder takes the shorter forms when they fit) */
            if ((int64_t) x >= INT32_MIN && (int64_t) x <= UINT32_MAX)
                d->ok = 0;
            _out(s, n, "movabs %s, %lld", _r64[r], (long long) x);
        }
        return 1;
    }

    if (op > 0x90 && op < 0x98 && d->w && (d->rex & ~1u) == 0x48)
    {
        _out(s, n, "xchg rax, %s", _r64[(op & 7) | bx << 3]);
        return 1;
    }
    if (op == 0x90 && d->rex == 0x49)
    {
        _out(s, n, "xchg rax, r8");
        return 1;
    }

    if ((op & 0xf0) == 0x50 && (d->rex == 0 || d->rex == 0x41))
    {
        _out(s, n, "%s %s", (op & 8) ? "pop" : "push", _r64[(op & 7) | bx << 3]);
        return 1;
    }

    if (d->rex != 0)
        return 0;

    if ((op & 0xf0) == 0x70 || op == 0xeb)
    {
        int32_t rel = _imm8(d);

        if (op == 0xeb) _out(s, n, "jmp %d", (int) rel);
        else _out(s, n, "j%s %d", _cond[op & 15], (int) rel);
        return 1;
    }
    if (op == 0xe9 || op == 0xe8)
    {
        _out(s, n, "%s %d", (op == 0xe9) ? "jmp" : "call", (int) _imm32(d));
        return 1;
    }
    if (op == 0xe3)
    {
        _out(s, n, "jrcxz %d", (int) _imm8(d));
        return 1;
    }
    if (op == 0xf8)
    {
        _out(s, n, "clc");
        return 1;
    }

    return 0;
}

/* Decodes 0F-map ops (and 0F 38 for adcx and adox); returns 0 if op is not
 * one. */
static int
_map1(_dis * d, char * s, size_t n, unsigned op)
{
    char b[80];
    unsigned rx = (d->rex >> 2) & 1, xx = (d->rex >> 1) & 1, bx = d->rex & 1;

    if (op == 0x38)
    {
        unsigned sz = d->w ? 64 : 32;

        op = _byte(d);
        if (op != 0xf6 || (d->pp != 1 && d->pp != 2))
            return 0;
        _modrm(d, rx, xx, bx);
        _out(s, n, "%s %s, %s", (d->pp == 1) ? "adcx" : "adox", _reg(d->reg, sz), _rms(d, b, sizeof(b), sz));
        return 1;
    }

    if ((op & 0xf0) == 0x80 && d->rex == 0 && d->pp == 0)
    {
        _out(s, n, "j%s %d", _cond[op & 15], (int) _imm32(d));
        return 1;
    }

    if ((op & 0xf0) == 0x90 && !d->w && d->pp == 0)
    {
        _modrm(d, rx, xx, bx);
        if (d->mod != 3 || d->reg != 0 || (d->rm >= 4 && d->rm < 8 && d->rex == 0)
                || (d->rex != 0 && !(d->rm >= 4 && d->rm < 8) && d->rex != 0x41))
            d->ok = 0;
        _out(s, n, "set%s %s", _cond[op & 15], _r8[d->rm]);
        return 1;
    }

    if ((op & 0xf0) == 0x40 && d->w && d->pp == 0)
    {
        _modrm(d, rx, xx, bx);
        _out(s, n, "cmov%s %s, %s", _cond[op & 15], _r64[d->reg], _rm(d, b, sizeof(b)));
        return 1;
    }

    /* nop dword (or word) ptr m, of padding */
    if (op == 0x1f && !d->w && d->rex == 0 && d->pp <= 1)
    {
        _modrm(d, 0, 0, 0);
        if (d->mod == 3 || d->reg != 0 || d->rip)
            d->ok = 0;
        _out(s, n, "nop %s ptr %s", d->pp ? "word" : "dword", d->mem);
        return 1;
    }

    switch (op)
    {
        case 0xaf: case 0xbd: case 0xbc: case 0xb8:
        {
            const char * name;
            unsigned sz = d->w ? 64 : 32;

            if (op == 0xaf && d->pp == 0) name = "imul";
            else if (op == 0xbd) name = (d->pp == 0) ? "bsr" : (d->pp == 2) ? "lzcnt" : NULL;
            else if (op == 0xbc) name = (d->pp == 0) ? "bsf" : (d->pp == 2) ? "tzcnt" : NULL;
            else name = (op == 0xb8 && d->pp == 2) ? "popcnt" : NULL;
            if (name == NULL)
                return 0;
            _modrm(d, rx, xx, bx);
            _out(s, n, "%s %s, %s", name, _reg(d->reg, sz), _rms(d, b, sizeof(b), sz));
            return 1;
        }

        case 0xb6: case 0xb7:
            /* movzx r32 of a register, or memory, of 8 or 16 bits */
            if (d->w || d->pp != 0)
                return 0;
            _modrm(d, rx, xx, bx);
            if (op == 0xb6 && d->mod == 3 && !_byte_regs(d, 16, d->rm))
                d->ok = 0;
            if (d->mod != 3 && d->rex == 0x40)
                d->ok = 0;
            _out(s, n, "movzx %s, %s", _r32[d->reg], _rms(d, b, sizeof(b), (op == 0xb6) ? 8 : 16));
            return 1;

        case 0xa4: case 0xac: case 0xa5: case 0xad:
            if (!d->w || d->pp != 0)
                return 0;
            _modrm(d, rx, xx, bx);
            if (d->mod != 3)
                d->ok = 0;
            if (op & 1)
                _out(s, n, "%s %s, %s, cl", (op < 0xa8) ? "shld" : "shrd", _r64[d->rm], _r64[d->reg]);
            else
            {
                unsigned c = _byte(d);

                if (c >= 64)
                    d->ok = 0;
                _out(s, n, "%s %s, %s, %u", (op < 0xa8) ? "shld" : "shrd", _r64[d->rm], _r64[d->reg], c);
            }
            return 1;

        case 0xba:
        {
            unsigned c;

            if (!d->w || d->pp != 0)
                return 0;
            _modrm(d, 0, xx, bx);
            c = _byte(d);
            if (d->reg != 4 || d->mod != 3 || c >= 64)
                d->ok = 0;
            _out(s, n, "bt %s, %u", _r64[d->rm], c);
            return 1;
        }

        case 0x7e: case 0xd6:
            /* movq between xmm and memory */
            if (d->w || d->pp != ((op == 0x7e) ? 2 : 1))
            {
                if (op == 0xd6)
                    return 0;
            }
            else
            {
                _modrm(d, rx, xx, bx);
                if (d->mod == 3)
                    d->ok = 0;
                if (op == 0x7e) _out(s, n, "movq xmm%u, qword ptr %s", d->reg, d->mem);
                else _out(s, n, "movq qword ptr %s, xmm%u", d->mem, d->reg);
                return 1;
            }
            /* fall through */
        case 0x6e:
            if (!d->w || d->pp != 1)
                return 0;
            _modrm(d, rx, xx, bx);
            if (d->mod != 3)
                d->ok = 0;
            if (op == 0x6e) _out(s, n, "movq xmm%u, %s", d->reg, _r64[d->rm]);
            else _out(s, n, "movq %s, xmm%u", _r64[d->rm], d->reg);
            return 1;

        default:
            return 0;
    }
}

/* vfmadd231, ... by bits 1 and 2 of the opcode (0xb9, 0xbb, 0xbd, 0xbf) */
static const char * _fma_name[4] = { "vfmadd231", "vfmsub231", "vfnmadd231", "vfnmsub231" };

/* vaddsd, ... by the opcode less 0x58 */
static const char * _arith_name[8] = { "vadd", "vmul", "", "", "vsub", "vmin", "vdiv", "vmax" };

/* the suffix of scalar ops on floats f (1) or doubles */
#define _SX(f) ((f) ? "ss" : "sd")

static const char * _xmm[32] = {
    "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
    "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
    "xmm16", "xmm17", "xmm18", "xmm19", "xmm20", "xmm21", "xmm22", "xmm23",
    "xmm24", "xmm25", "xmm26", "xmm27", "xmm28", "xmm29", "xmm30", "xmm31"
};

static const char * _ymm[32] = {
    "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
    "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15",
    "ymm16", "ymm17", "ymm18", "ymm19", "ymm20", "ymm21", "ymm22", "ymm23",
    "ymm24", "ymm25", "ymm26", "ymm27", "ymm28", "ymm29", "ymm30", "ymm31"
};

static const char * _zmm[32] = {
    "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7",
    "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15",
    "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23",
    "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31"
};

/* the predicates of vcmpsd, as LLVM names them */
static const char * _vcmp[8] = { "eq", "lt", "le", "unord", "neq", "nlt", "nle", "ord" };

/* those of vcmppd: also the quiet lt and le (17, 18) */
static const char *
_vcmpp(_dis * d, unsigned imm)
{
    if (imm >= 8 && imm != 17 && imm != 18)
        d->ok = 0;
    return (imm == 17) ? "lt_oq" : (imm == 18) ? "le_oq" : _vcmp[imm & 7];
}

/* The rm operand as an xmm register or a qword in memory (a dword, of a
 * float f). */
static const char *
_xm(_dis * d, char * buf, size_t n, int f)
{
    if (d->mod == 3)
        return _xmm[d->rm];
    snprintf(buf, n, "%s ptr %s", f ? "dword" : "qword", d->mem);
    return buf;
}

/* An op on vectors of 256 bits, or 512 (zmm), after its ModRM: of a VEX prefix,
 * or EVEX (evex), with the mask k (" {k1}", " {k1} {z}", or empty); returns 0 if
 * it is not one.  f: of floats.  Only the moves, the arithmetic ops, vsqrtpd and
 * the FMAs read or write memory, and only the arithmetic ops, those on bits, the
 * FMAs, those on limbs but for shifts, the broadcasts and the moves are under a
 * mask, of which loads, and nothing else, set the other lanes to 0. */
static int
_vec_op(_dis * d, char * s, size_t n, int evex, int zmm, unsigned map, unsigned pp, unsigned w, unsigned op,
        unsigned reg, unsigned vvvv, unsigned rm, const char * k)
{
    int mem = (d->mod != 3), f, arith, fma, mov;
    const char * sx, * const * r = zmm ? _zmm : _ymm;
    char b[80];
    unsigned imm;

    if (map == 2 && pp == 2 && evex && op == 0x38)
    {
        if (mem || k[0] != 0 || vvvv != 0 || rm >= 8)
            return 0;
        _out(s, n, "vpmovm2%s %s, k%u", w ? "q" : "d", r[reg], rm);
        return 1;
    }
    if (map == 2 && (pp == 1 || pp == 2) && evex && op == 0x27)
    {
        if (mem || k[0] != 0 || reg >= 8)
            return 0;
        _out(s, n, "vptest%sm%s k%u, %s, %s", (pp == 2) ? "n" : "", w ? "q" : "d", reg, r[vvvv], r[rm]);
        return 1;
    }
    if (map == 2 && pp == 1 && !evex && op == 0x17)
    {
        if (mem || w || vvvv != 0)
            return 0;
        _out(s, n, "vptest %s, %s", r[reg], r[rm]);
        return 1;
    }

    /* between lanes of 32 bits and elements of 16 (or 8) in memory */
    if (map == 2 && mem && (op == 0x33 || op == 0x31) && (pp == 1 || (pp == 2 && evex)))
    {
        const char * sz = (op == 0x33) ? (zmm ? "ymmword" : "xmmword") : (zmm ? "xmmword" : "qword");

        if (w || vvvv != 0 || (k[0] != 0 && (pp == 1) != (strchr(k, 'z') != NULL)))
            return 0;
        if (pp == 1)
            _out(s, n, "vpmovzx%cd %s%s, %s ptr %s", (op == 0x33) ? 'w' : 'b', r[reg], k, sz, d->mem);
        else
            _out(s, n, "vpmovd%c %s ptr %s%s, %s", (op == 0x33) ? 'w' : 'b', sz, d->mem, k, r[reg]);
        return 1;
    }

    /* limbs of 32 bits */
    if (pp == 1 && !w && !mem && strchr(k, 'z') == NULL)
    {
        const char * name = NULL;

        if (map == 1)
            name = (op == 0xfe) ? "vpaddd" : (op == 0xfa) ? "vpsubd" : (op == 0xf2) ? "vpslld"
                 : (op == 0xd2) ? "vpsrld" : NULL;
        else if (map == 2)
            name = (op == 0x40) ? "vpmulld" : (op == 0x3b) ? "vpminud" : (op == 0x3f) ? "vpmaxud"
                 : (evex && op == 0x15) ? "vprolvd" : (evex && op == 0x14) ? "vprorvd" : NULL;
        if (k[0] != 0 && ((map == 1 && (op == 0xf2 || op == 0xd2)) || (map == 2 && (op == 0x15 || op == 0x14))))
            return 0;
        if (name != NULL)
        {
            _out(s, n, "%s %s%s, %s, %s", name, r[reg], k, r[vvvv],
                 (map == 1 && (op == 0xf2 || op == 0xd2)) ? _xmm[rm] : r[rm]);
            return 1;
        }
        if (map == 1 && evex && op == 0x72 && reg == 1 && k[0] == 0)
        {
            imm = _byte(d);
            if (imm >= 32)
                d->ok = 0;
            _out(s, n, "vprold %s, %s, %u", r[vvvv], r[rm], imm);
            return 1;
        }
        if (map == 3 && evex && op == 0x1e && reg < 8 && k[0] == 0)
        {
            imm = _byte(d);
            if (imm > 2 && imm != 4)
                d->ok = 0;
            _out(s, n, "vpcmp%sud k%u, %s, %s", _vcmp[imm & 7], reg, r[vvvv], r[rm]);
            return 1;
        }
    }

    /* limbs of 64 bits (W is 1 with EVEX) */
    if (pp == 1 && w == (unsigned) evex && !mem && strchr(k, 'z') == NULL)
    {
        const char * name = NULL;
        int count = (map == 1 && (op == 0xf3 || op == 0xd3));

        if (map == 1)
            name = (op == 0xd4) ? "vpaddq" : (op == 0xfb) ? "vpsubq" : (op == 0xf3) ? "vpsllq"
                 : (op == 0xd3) ? "vpsrlq" : NULL;
        else if (map == 2 && evex)
            name = (op == 0x3b) ? "vpminuq" : (op == 0x3f) ? "vpmaxuq" : (op == 0x15) ? "vprolvq"
                 : (op == 0x14) ? "vprorvq" : (op == 0x40) ? "vpmullq"
                 : (op == 0xb4) ? "vpmadd52luq" : (op == 0xb5) ? "vpmadd52huq" : NULL;
        else if (map == 2)
            name = (op == 0x29) ? "vpcmpeqq" : (op == 0x37) ? "vpcmpgtq" : NULL;
        if (k[0] != 0 && (count || (map == 2 && (op == 0x15 || op == 0x14))))
            return 0;
        if (name != NULL)
        {
            _out(s, n, "%s %s%s, %s, %s", name, r[reg], k, r[vvvv], count ? _xmm[rm] : r[rm]);
            return 1;
        }
        if (map == 1 && evex && op == 0x72 && (reg == 1 || reg == 4) && k[0] == 0)
        {
            imm = _byte(d);
            if (imm >= 64)
                d->ok = 0;
            _out(s, n, "%s %s, %s, %u", (reg == 1) ? "vprolq" : "vpsraq", r[vvvv], r[rm], imm);
            return 1;
        }
        if (map == 3 && evex && op == 0x1e && reg < 8 && k[0] == 0)
        {
            imm = _byte(d);
            if (imm > 2 && imm != 4)
                d->ok = 0;
            _out(s, n, "vpcmp%suq k%u, %s, %s", _vcmp[imm & 7], reg, r[vvvv], r[rm]);
            return 1;
        }
    }
    if (map == 1 && pp == 1 && op == 0xf4 && w == (unsigned) evex && !mem && k[0] == 0)
    {
        _out(s, n, "vpmuludq %s, %s, %s", r[reg], r[vvvv], r[rm]);
        return 1;
    }
    if (map == 1 && evex && w && !mem && k[0] == 0 && vvvv == 0 && ((pp == 2 && op == 0x7a) || (pp == 1 && op == 0x78)))
    {
        _out(s, n, "%s %s, %s", (op == 0x7a) ? "vcvtuqq2pd" : "vcvttpd2uqq", r[reg], r[rm]);
        return 1;
    }
    if (map == 1 && pp == 2 && (op == 0x12 || op == 0x16) && !w && !mem && k[0] == 0 && vvvv == 0)
    {
        _out(s, n, "vmovs%cdup %s, %s", (op == 0x16) ? 'h' : 'l', r[reg], r[rm]);
        return 1;
    }

    /* moves of lanes, by an imm8 */
    if (map == 3 && pp == 1 && !mem && k[0] == 0 && vvvv == 0
            && ((op == 0x01 && w) || (op == 0x04 && !w) || (op == 0x05 && w == (unsigned) evex)))
    {
        imm = _byte(d);
        if (op == 0x05 && imm >= (zmm ? 256u : 16u))
            d->ok = 0;
        _out(s, n, "%s %s, %s, %u", (op == 0x01) ? "vpermpd" : (op == 0x04) ? "vpermilps" : "vpermilpd",
             r[reg], r[rm], imm);
        return 1;
    }
    if (map == 3 && pp == 1 && !mem && k[0] == 0 && ((op == 0x03 && evex) || (op == 0x0f && !evex && !w)))
    {
        imm = _byte(d);
        if (imm >= (evex ? (zmm ? 16u : 8u) >> w : 32u))
            d->ok = 0;
        _out(s, n, "%s %s, %s, %s, %u", !evex ? "vpalignr" : w ? "valignq" : "valignd", r[reg], r[vvvv],
             r[rm], imm);
        return 1;
    }

    if (map == 3 && pp == 1 && !mem && k[0] == 0 && op == 0x18 && w == (unsigned) evex)
    {
        imm = _byte(d);
        if (imm >= (zmm ? 4u : 2u))
            d->ok = 0;
        _out(s, n, "%s %s, %s, %s, %u", evex ? "vinsertf64x2" : "vinsertf128", r[reg], r[vvvv], _xmm[rm], imm);
        return 1;
    }

    /* W is that of the size of the lanes for the FMAs, and with EVEX for all
       (vpternlogd as one on floats); else it is 0 */
    f = (map == 1) ? (pp == 0 || op == 0x72) : (!(op & 1) || (map == 3 && op == 0x25));
    fma = (map == 2 && pp == 1 && (op & 0xf9) == 0xb8);
    if (fma || (evex && ((map == 3 && op == 0x19) || (map == 2 && op == 0x2c))))
        f = !w;
    else if (w != (unsigned) (evex && !f))
        return 0;
    sx = f ? "ps" : "pd";

    arith = (map == 1 && pp <= 1 && op >= 0x58 && op <= 0x5f && op != 0x5a && op != 0x5b);
    mov = (map == 1 && pp <= 1 && (op == 0x10 || op == 0x11));
    if (mem && !arith && !fma && !mov && !(map == 1 && pp <= 1 && op == 0x51))
        return 0;
    /* (a move of registers only under a mask) */
    if (mov && !mem && (op != 0x10 || k[0] == 0 || strchr(k, 'z') != NULL || vvvv != 0))
        return 0;
    if (k[0] != 0 && !mov
            && (mem || strchr(k, 'z') != NULL
                || !(arith || fma || (map == 1 && (op == 0x54 || op == 0x56 || op == 0x57))
                    || (map == 2 && (op == 0x18 || op == 0x19)))))
        return 0;
    if (k[0] != 0 && mov && mem && (op == 0x10) != (strchr(k, 'z') != NULL))
        return 0;
    if (mem)
        snprintf(b, sizeof(b), "%s ptr %s", zmm ? "zmmword" : "ymmword", d->mem);
    else
        snprintf(b, sizeof(b), "%s", r[rm]);

    if (arith)
        _out(s, n, "%s%s %s%s, %s, %s", _arith_name[op - 0x58], sx, r[reg], k, r[vvvv], b);
    else if (fma)
        _out(s, n, "%s%s %s%s, %s, %s", _fma_name[(op >> 1) & 3], sx, r[reg], k, r[vvvv], b);
    else if (map == 1 && pp <= 1 && (op == 0x54 || op == 0x56 || op == 0x57))
        _out(s, n, "%s%s %s%s, %s, %s", (op == 0x54) ? "vand" : (op == 0x56) ? "vor" : "vxor", sx,
             r[reg], k, r[vvvv], b);
    else if (map == 1 && pp == 1 && !evex && op == 0x76)
        _out(s, n, "vpcmpeqd %s, %s, %s", r[reg], r[vvvv], b);
    else if (map == 1 && pp == 1 && (op == 0x72 || op == 0x73) && (reg == 6 || reg == 2 || (reg == 4 && f)))
    {
        imm = _byte(d);
        if (imm >= (f ? 32u : 64u))
            d->ok = 0;
        _out(s, n, "%s%s %s, %s, %u", (reg == 6) ? "vpsll" : (reg == 4) ? "vpsra" : "vpsrl", f ? "d" : "q", r[vvvv], b, imm);
    }
    else if (map == 1 && pp <= 1 && op == 0xc2 && (!evex || reg < 8))
    {
        char t[8];

        imm = _byte(d);
        snprintf(t, sizeof(t), "k%u", reg);
        _out(s, n, "vcmp%s%s %s, %s, %s", _vcmpp(d, imm), sx, evex ? t : r[reg], r[vvvv], b);
    }
    else if (map == 3 && pp == 1 && !evex && (op == 0x0c || op == 0x0d))
    {
        imm = _byte(d);
        if (imm >= (f ? 256u : 16u))
            d->ok = 0;
        _out(s, n, "vblend%s %s, %s, %s, %u", sx, r[reg], r[vvvv], b, imm);
    }
    else if (map == 2 && pp == 1 && evex && op == 0x2c)
        _out(s, n, "vscalef%s %s, %s, %s", f ? "ps" : "pd", r[reg], r[vvvv], b);
    else if (map == 3 && pp == 1 && evex && op == 0x25)
    {
        imm = _byte(d);
        if (imm != 255 && imm != 0xca && imm != 0xe2 && imm != 0xd4 && imm != 0x8e
                    && imm != 0x10 && imm != 0x08)
            d->ok = 0;
        _out(s, n, "vpternlogd %s, %s, %s, %u", r[reg], r[vvvv], b, imm);
    }
    else if (map == 3 && pp == 1 && !evex && (op == 0x4a || op == 0x4b))
    {
        /* (the mask in the high half of an imm8) */
        imm = _byte(d);
        if (imm & 15)
            d->ok = 0;
        _out(s, n, "vblendv%s %s, %s, %s, %s", sx, r[reg], r[vvvv], b, r[imm >> 4]);
    }
    else if (vvvv != 0)
        return 0;
    /* (with vvvv 0) */
    else if (mov && op == 0x10)
        _out(s, n, "vmovu%s %s%s, %s", sx, r[reg], k, b);
    else if (mov && mem)
        _out(s, n, "vmovu%s %s%s, %s", sx, b, k, r[reg]);
    else if (map == 1 && pp <= 1 && op == 0x51)
        _out(s, n, "vsqrt%s %s, %s", sx, r[reg], b);
    else if (map == 1 && pp == 0 && (op == 0x28 || (op == 0x29 && !evex)))
        _out(s, n, "vmovaps %s, %s", r[(op == 0x28) ? reg : rm], r[(op == 0x28) ? rm : reg]);
    else if (map == 2 && pp == 1 && (op == 0x18 || op == 0x19))
        _out(s, n, "vbroadcasts%s %s%s, %s", f ? "s" : "d", r[reg], k, _xmm[rm]);
    else if (map == 3 && pp == 1 && (op == 0x08 || op == 0x09))
    {
        imm = _byte(d);
        if (imm >= 16)
            d->ok = 0;
        _out(s, n, "%s%s %s, %s, %u", evex ? "vrndscale" : "vround", sx, r[reg], b, imm);
    }
    else if (map == 3 && pp == 1 && op == 0x19)
    {
        imm = _byte(d);
        if (imm >= (zmm ? 4u : 2u))
            d->ok = 0;
        _out(s, n, "%s %s, %s, %u", !evex ? "vextractf128" : f ? "vextractf32x4" : "vextractf64x2",
             _xmm[rm], r[reg], imm);
    }
    else
        return 0;

    return 1;
}

/* Decodes a VEX op, after C4 (three bytes) or C5 (two, with map 1 and
 * W 0); returns 0 if it is not one.  Of the scalar ops on floats only the
 * arithmetic ones, vfmadd231sd (ss) and vmovsd (ss) read or write memory. */
static int
_vex(_dis * d, char * s, size_t n, int two)
{
    unsigned b1 = _byte(d), b2 = two ? b1 : _byte(d), op = _byte(d);
    unsigned map = two ? 1 : b1 & 31, w = two ? 0 : b2 >> 7;
    unsigned vvvv = (~b2 >> 3) & 15, pp = b2 & 3, imm;
    unsigned rx = (~b1 >> 7) & 1, xx = two ? 0 : (~b1 >> 6) & 1, bx = two ? 0 : (~b1 >> 5) & 1;
    int mem, sc, f;
    char b[80];

    if (!d->ok)
        return 0;
    if (two && b1 == 0xf8 && op == 0x77)
    {
        _out(s, n, "vzeroupper");
        return 1;
    }

    /* sc: of the scalar ops of map 1 (F2 sd, F3 ss), f of floats */
    sc = (map == 1 && (pp == 3 || pp == 2));
    f = (pp == 2);

    _modrm(d, rx, xx, bx);
    if (d->mod == 3 && xx)
        return 0;
    mem = (d->mod != 3);
    if (b2 & 4)
        return _vec_op(d, s, n, 0, 0, map, pp, w, op, d->reg, vvvv, d->rm, "");

    /* the general registers (BMI1, BMI2), of 64 bits (W 1) or 32 */
    if (map == 2 && op == 0xf6 && pp == 3 && w)
        _out(s, n, "mulx %s, %s, %s", _r64[d->reg], _r64[vvvv], _rm(d, b, sizeof(b)));
    else if (map == 1 && pp == 0 && !w && op == 0x11 && mem && vvvv == 0)
        _out(s, n, "vmovups xmmword ptr %s, %s", d->mem, _xmm[d->reg]);
    else if (pp == 1 && !w && !mem && ((map == 2 && op == 0x2b) || (map == 1 && op == 0x67)))
        _out(s, n, "vpackus%s %s, %s, %s", (map == 2) ? "dw" : "wb", _xmm[d->reg], _xmm[vvvv], _xmm[d->rm]);
    else if (mem && !(sc && (op == 0x10 || op == 0x11 || op == 0x51
                || (op >= 0x58 && op <= 0x5f && op != 0x5a && op != 0x5b)) && !w)
            && !(map == 2 && pp == 1 && (op & 0xf9) == 0xb9))
        return 0;
    else if (map == 2 && op == 0xf7 && pp != 0)
        _out(s, n, "%s %s, %s, %s", (pp == 1) ? "shlx" : (pp == 3) ? "shrx" : "sarx",
                _reg(d->reg, w ? 64 : 32), _reg(d->rm, w ? 64 : 32), _reg(vvvv, w ? 64 : 32));
    else if (map == 2 && op == 0xf2 && pp == 0)
        _out(s, n, "andn %s, %s, %s", _reg(d->reg, w ? 64 : 32), _reg(vvvv, w ? 64 : 32),
                _reg(d->rm, w ? 64 : 32));
    else if (map == 3 && op == 0xf0 && pp == 3 && vvvv == 0)
    {
        imm = _byte(d);
        if (imm == 0 || imm >= (w ? 64u : 32u))
            d->ok = 0;
        _out(s, n, "rorx %s, %s, %u", _reg(d->reg, w ? 64 : 32), _reg(d->rm, w ? 64 : 32), imm);
    }
    /* (vvvv the same register, as the encoder has it, or another) */
    else if (map == 3 && (op == 0x0a || op == 0x0b) && pp == 1 && !w)
    {
        imm = _byte(d);
        if (imm >= 16)
            d->ok = 0;
        _out(s, n, "vrounds%s %s, %s, %s, %u", (op == 0x0b) ? "d" : "s", _xmm[d->reg], _xmm[vvvv],
             _xmm[d->rm], imm);
    }
    /* scalar floats */
    else if (sc && !w && op >= 0x58 && op <= 0x5f && op != 0x5a && op != 0x5b)
        _out(s, n, "%s%s %s, %s, %s", _arith_name[op - 0x58], _SX(f), _xmm[d->reg], _xmm[vvvv],
             _xm(d, b, sizeof(b), f));
    else if (sc && !w && op == 0x51)
        _out(s, n, "vsqrt%s %s, %s, %s", _SX(f), _xmm[d->reg], _xmm[vvvv], _xm(d, b, sizeof(b), f));
    else if (map == 2 && pp == 1 && (op & 0xf9) == 0xb9)
        _out(s, n, "%s%s %s, %s, %s", _fma_name[(op >> 1) & 3], _SX(!w), _xmm[d->reg], _xmm[vvvv],
             _xm(d, b, sizeof(b), !w));
    else if (sc && !w && (op == 0x10 || op == 0x11) && mem && vvvv == 0)
    {
        if (op == 0x10)
            _out(s, n, "vmov%s %s, %s ptr %s", _SX(f), _xmm[d->reg], f ? "dword" : "qword", d->mem);
        else
            _out(s, n, "vmov%s %s ptr %s, %s", _SX(f), f ? "dword" : "qword", d->mem, _xmm[d->reg]);
    }
    else if (map == 1 && !w && ((pp == 1 && (op == 0x54 || op == 0x56 || op == 0x57 || op == 0x76))
                || (pp == 0 && (op == 0x54 || op == 0x56 || op == 0x57))))
        _out(s, n, "%s%s %s, %s, %s", (op == 0x54) ? "vand" : (op == 0x56) ? "vor"
                : (op == 0x76) ? "vpcmpeqd" : "vxor", (op == 0x76) ? "" : pp ? "pd" : "ps",
                _xmm[d->reg], _xmm[vvvv], _xmm[d->rm]);
    else if (map == 1 && !w && pp <= 1 && op == 0x14)
        _out(s, n, "vunpcklp%s %s, %s, %s", pp ? "d" : "s", _xmm[d->reg], _xmm[vvvv], _xmm[d->rm]);
    else if (map == 1 && pp == 1 && !w && (op == 0x73 || op == 0x72) && (d->reg == 6 || d->reg == 2))
    {
        imm = _byte(d);
        if (imm >= ((op == 0x73) ? 64u : 32u))
            d->ok = 0;
        _out(s, n, "%s%s %s, %s, %u", (d->reg == 6) ? "vpsll" : "vpsrl", (op == 0x73) ? "q" : "d",
                _xmm[vvvv], _xmm[d->rm], imm);
    }
    else if (sc && !w && op == 0xc2)
    {
        imm = _byte(d);
        if (imm >= 8)
            d->ok = 0;
        _out(s, n, "vcmp%s%s %s, %s, %s", _vcmp[imm & 7], _SX(f), _xmm[d->reg], _xmm[vvvv], _xmm[d->rm]);
    }
    else if (sc && w && op == 0x2a)
        _out(s, n, "vcvtsi2%s %s, %s, %s", _SX(f), _xmm[d->reg], _xmm[vvvv], _r64[d->rm]);
    else if (vvvv != 0)
        return 0;
    /* (with vvvv 0) */
    else if (sc && w && op == 0x2c)
        _out(s, n, "vcvtt%s2si %s, %s", _SX(f), _r64[d->reg], _xmm[d->rm]);
    else if (map == 1 && (pp == 1 || pp == 0) && !w && op == 0x2e)
        _out(s, n, "vucomis%s %s, %s", pp ? "d" : "s", _xmm[d->reg], _xmm[d->rm]);
    else if (map == 1 && pp == 1 && op == 0x6e)
        _out(s, n, "vmov%s %s, %s", w ? "q" : "d", _xmm[d->reg], (w ? _r64 : _r32)[d->rm]);
    else if (map == 1 && pp == 1 && op == 0x7e)
        _out(s, n, "vmov%s %s, %s", w ? "q" : "d", (w ? _r64 : _r32)[d->rm], _xmm[d->reg]);
    else if (map == 1 && pp == 0 && !w && (op == 0x92 || op == 0x93) && !mem)
    {
        if (op == 0x92 && d->reg < 8)
            _out(s, n, "kmovw k%u, %s", d->reg, _r32[d->rm]);
        else if (op == 0x93 && d->rm < 8)
            _out(s, n, "kmovw %s, k%u", _r32[d->reg], d->rm);
        else
            return 0;
    }
    else if (map == 1 && pp == 0 && !w && op == 0x98 && !mem && d->reg < 8 && d->rm < 8)
        _out(s, n, "kortestw k%u, k%u", d->reg, d->rm);
    else if (map == 3 && pp == 1 && !w && (op == 0x04 || op == 0x05))
    {
        imm = _byte(d);
        if (imm >= ((op == 0x05) ? 4u : 256u))
            d->ok = 0;
        _out(s, n, "vpermilp%s %s, %s, %u", (op == 0x05) ? "d" : "s", _xmm[d->reg], _xmm[d->rm], imm);
    }
    else if (map == 1 && pp == 0 && !w && (op == 0x28 || op == 0x29))
        _out(s, n, "vmovaps %s, %s", _xmm[(op == 0x28) ? d->reg : d->rm], _xmm[(op == 0x28) ? d->rm : d->reg]);
    else
        return 0;

    return 1;
}

/* Decodes an EVEX op, after 62, of the doubles or floats (with L'L 0, or 1 or
 * 2 for vectors, and no broadcast, rounding or zeroing); returns 0 if it is
 * not one.  Of the scalar ones only vmovsd and vaddsd (ss) are under a mask
 * (of registers), and vmovsd, the arithmetic ops and vfmadd231sd (ss) read
 * or write memory. */
static int
_evex(_dis * d, char * s, size_t n)
{
    unsigned p0 = _byte(d), p1 = _byte(d), p2 = _byte(d), op = _byte(d);
    unsigned map = p0 & 3, w = p1 >> 7, pp = p1 & 3, aaa = p2 & 7, imm;
    unsigned rx = (~p0 >> 7) & 1, xx = (~p0 >> 6) & 1, bx = (~p0 >> 5) & 1, r4 = (~p0 >> 4) & 1;
    unsigned vvvv = ((~p1 >> 3) & 15) | ((~p2 >> 3) & 1) << 4, reg, rm;
    int mem, arith, sc, f;
    char b[80], k[12];

    /* (zeroing only of vectors, under a mask) */
    if ((p2 & 0x80) && ((p2 & 0x60) == 0 || aaa == 0))
        return 0;
    if (!d->ok || (p0 & 12) || map == 0 || !(p1 & 4) || (p2 & 0x10) || (p2 & 0x60) == 0x60)
        return 0;

    /* sc: of the scalar ops of map 1, F2 sd with W 1 or F3 ss with W 0 (f) */
    sc = (map == 1 && ((pp == 3 && w) || (pp == 2 && !w)));
    f = (pp == 2);
    if (map == 2 && pp == 1)
        f = !w;
    d->n8 = (p2 & 0x40) ? 64 : (p2 & 0x20) ? 32 : f ? 4 : 8;
    if ((p2 & 0x60) && map == 2 && (op == 0x33 || op == 0x31))
        d->n8 /= (op == 0x33) ? 2 : 4;
    _modrm(d, rx, xx, bx);
    mem = (d->mod != 3);
    reg = d->reg | r4 << 4;
    rm = mem ? 0 : (d->rm | xx << 4);
    k[0] = 0;
    if (aaa != 0)
        snprintf(k, sizeof(k), " {k%u}%s", aaa, (p2 & 0x80) ? " {z}" : "");
    if (p2 & 0x60)
        return _vec_op(d, s, n, 1, (p2 & 0x40) != 0, map, pp, w, op, reg, vvvv, rm, k);

    arith = (sc && (op == 0x51 || (op >= 0x58 && op <= 0x5f && op != 0x5a && op != 0x5b)))
         || (map == 2 && pp == 1 && (op & 0xf9) == 0xb9);
    if ((mem && !arith && !(sc && (op == 0x10 || op == 0x11)))
            || (aaa != 0 && !(sc && (op == 0x10 || op == 0x58) && !mem)))
        return 0;
    if (mem)
        snprintf(b, sizeof(b), "%s ptr %s", f ? "dword" : "qword", d->mem);

    if (arith && map == 1 && op != 0x51)
        _out(s, n, "%s%s %s%s, %s, %s", _arith_name[op - 0x58], _SX(f), _xmm[reg], k, _xmm[vvvv],
                mem ? b : _xmm[rm]);
    else if (arith)
        _out(s, n, "%s%s %s, %s, %s", (map == 2) ? _fma_name[(op >> 1) & 3] : "vsqrt", _SX(f),
                _xmm[reg], _xmm[vvvv], mem ? b : _xmm[rm]);
    else if (sc && (op == 0x10 || op == 0x11) && mem && vvvv == 0)
    {
        if (op == 0x10)
            _out(s, n, "vmov%s %s, %s", _SX(f), _xmm[reg], b);
        else
            _out(s, n, "vmov%s %s, %s", _SX(f), b, _xmm[reg]);
    }
    else if (sc && op == 0x10 && !mem && aaa != 0)
        _out(s, n, "vmov%s %s%s, %s, %s", _SX(f), _xmm[reg], k, _xmm[vvvv], _xmm[rm]);
    else if (map == 1 && ((pp == 1 && w) || (pp == 0 && !w)) && (op == 0x54 || op == 0x56 || op == 0x57))
        _out(s, n, "%s%s %s, %s, %s", (op == 0x54) ? "vand" : (op == 0x56) ? "vor" : "vxor",
                pp ? "pd" : "ps", _xmm[reg], _xmm[vvvv], _xmm[rm]);
    else if (map == 1 && pp <= 1 && w == pp && op == 0x14)
        _out(s, n, "vunpcklp%s %s, %s, %s", pp ? "d" : "s", _xmm[reg], _xmm[vvvv], _xmm[rm]);
    else if (map == 1 && w && !mem && vvvv == 0 && ((pp == 2 && op == 0x7a) || (pp == 1 && op == 0x78)))
        _out(s, n, "%s %s, %s", (op == 0x7a) ? "vcvtuqq2pd" : "vcvttpd2uqq", _xmm[reg], _xmm[rm]);
    else if (map == 1 && pp == 1 && ((op == 0x73 && w) || (op == 0x72 && !w)) && (reg == 6 || reg == 2))
    {
        imm = _byte(d);
        if (imm >= ((op == 0x73) ? 64u : 32u))
            d->ok = 0;
        _out(s, n, "%s%s %s, %s, %u", (reg == 6) ? "vpsll" : "vpsrl", (op == 0x73) ? "q" : "d",
                _xmm[vvvv], _xmm[rm], imm);
    }
    else if (sc && op == 0xc2 && reg < 8)
    {
        imm = _byte(d);
        if (imm >= 8)
            d->ok = 0;
        _out(s, n, "vcmp%s%s k%u, %s, %s", _vcmp[imm & 7], _SX(f), reg, _xmm[vvvv], _xmm[rm]);
    }
    else if (map == 1 && (pp == 3 || pp == 2) && w && op == 0x2a && rm < 16)
        _out(s, n, "vcvtsi2%s %s, %s, %s", _SX(pp == 2), _xmm[reg], _xmm[vvvv], _r64[rm]);
    else if (map == 2 && pp == 1 && op == 0x2d)
        _out(s, n, "vscalef%s %s, %s, %s", _SX(!w), _xmm[reg], _xmm[vvvv], _xmm[rm]);
    else if (map == 3 && pp == 1 && op == (w ? 0x0bu : 0x0au))
    {
        imm = _byte(d);
        if (imm >= 16)
            d->ok = 0;
        _out(s, n, "vrndscales%s %s, %s, %s, %u", w ? "d" : "s", _xmm[reg], _xmm[vvvv], _xmm[rm], imm);
    }
    else if (map == 3 && pp == 1 && !w && op == 0x25)
    {
        imm = _byte(d);
        if (imm != 255)
            d->ok = 0;
        _out(s, n, "vpternlogd %s, %s, %s, %u", _xmm[reg], _xmm[vvvv], _xmm[rm], imm);
    }
    else if (vvvv != 0)
        return 0;
    /* (with vvvv 0) */
    else if (map == 1 && (pp == 3 || pp == 2) && w && op == 0x2c && reg < 16)
        _out(s, n, "vcvtt%s2si %s, %s", _SX(pp == 2), _r64[reg], _xmm[rm]);
    else if (map == 1 && ((pp == 1 && w) || (pp == 0 && !w)) && op == 0x2e)
        _out(s, n, "vucomis%s %s, %s", pp ? "d" : "s", _xmm[reg], _xmm[rm]);
    else if (map == 1 && pp == 1 && op == 0x6e && rm < 16)
        _out(s, n, "vmov%s %s, %s", w ? "q" : "d", _xmm[reg], (w ? _r64 : _r32)[rm]);
    else if (map == 1 && pp == 1 && op == 0x7e && rm < 16)
        _out(s, n, "vmov%s %s, %s", w ? "q" : "d", (w ? _r64 : _r32)[rm], _xmm[reg]);
    else if (map == 3 && pp == 1 && op == (w ? 0x05u : 0x04u))
    {
        imm = _byte(d);
        if (imm >= (w ? 4u : 256u))
            d->ok = 0;
        _out(s, n, "vpermilp%s %s, %s, %u", w ? "d" : "s", _xmm[reg], _xmm[rm], imm);
    }
    else if (map == 1 && pp == 0 && !w && op == 0x28)
        _out(s, n, "vmovaps %s, %s", _xmm[reg], _xmm[rm]);
    else
        return 0;

    return 1;
}

size_t
_slp_x86_disasm(char * s, size_t n, const uint8_t * code, size_t len)
{
    _dis d;
    unsigned op;
    int found;

    d.c = code;
    d.len = len;
    d.k = 0;
    d.ok = 1;
    d.pp = 0;
    d.rex = 0;
    d.mod = 3;
    d.rip = d.lea = 0;
    d.n8 = 1;

    op = _byte(&d);
    if (op == 0x66 || op == 0xf3 || op == 0xf2)
    {
        d.pp = (op == 0x66) ? 1 : (op == 0xf3) ? 2 : 3;
        op = _byte(&d);
    }
    if ((op & 0xf0) == 0x40)
    {
        d.rex = op;
        op = _byte(&d);
    }
    d.w = (d.rex >> 3) & 1;

    if ((op == 0xc4 || op == 0xc5) && d.pp == 0 && d.rex == 0)
        found = _vex(&d, s, n, op == 0xc5);
    else if (op == 0x62 && d.pp == 0 && d.rex == 0)
        found = _evex(&d, s, n);
    else if (op == 0x0f)
        found = _map1(&d, s, n, _byte(&d));
    else
        found = _map0(&d, s, n, op);

    if (d.rip && !d.lea)
        d.ok = 0;
    if (!found || !d.ok)
    {
        _out(s, n, ".byte 0x%02x", (len > 0) ? code[0] : 0);
        return (len > 0) ? 1 : 0;
    }

    return d.k;
}

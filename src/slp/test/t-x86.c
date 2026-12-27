/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <string.h>
#include "test_helpers.h"
#include "slp.h"
#include "../jit.h"
#include "../x86.h"

/* The bytes of LLVM's assembler (llvm-mc -triple=x86_64, Intel syntax) for
 * each, and their text as LLVM disassembles them (llvm-mc --disassemble
 * --output-asm-variant=1, LLVM 22, with single spaces); branches have
 * offsets from their end. */
static const struct { uint8_t len; uint8_t ref[15]; const char * as; } _x86_golden[] = {
    { 3, { 0x48, 0x01, 0xd8 }, "add rax, rbx" },
    { 3, { 0x49, 0x09, 0xc8 }, "or r8, rcx" },
    { 3, { 0x4c, 0x11, 0xfa }, "adc rdx, r15" },
    { 3, { 0x4d, 0x19, 0xec }, "sbb r12, r13" },
    { 3, { 0x48, 0x21, 0xec }, "and rsp, rbp" },
    { 3, { 0x48, 0x29, 0xfe }, "sub rsi, rdi" },
    { 3, { 0x4d, 0x31, 0xce }, "xor r14, r9" },
    { 3, { 0x4d, 0x39, 0xda }, "cmp r10, r11" },
    { 3, { 0x48, 0x85, 0xc0 }, "test rax, rax" },
    { 3, { 0x4c, 0x89, 0xe3 }, "mov rbx, r12" },
    { 4, { 0x4d, 0x0f, 0xaf, 0xdc }, "imul r11, r12" },
    { 4, { 0x48, 0x0f, 0xbd, 0xc7 }, "bsr rax, rdi" },
    { 4, { 0x48, 0x0f, 0xbc, 0xf1 }, "bsf rsi, rcx" },
    { 5, { 0xf3, 0x4d, 0x0f, 0xbd, 0xc1 }, "lzcnt r8, r9" },
    { 5, { 0xf3, 0x49, 0x0f, 0xbc, 0xd6 }, "tzcnt rdx, r14" },
    { 5, { 0xf3, 0x4c, 0x0f, 0xb8, 0xfb }, "popcnt r15, rbx" },
    { 6, { 0x66, 0x48, 0x0f, 0x38, 0xf6, 0xc3 }, "adcx rax, rbx" },
    { 6, { 0xf3, 0x4d, 0x0f, 0x38, 0xf6, 0xc1 }, "adox r8, r9" },
    { 4, { 0x40, 0x0f, 0xb6, 0xc6 }, "movzx eax, sil" },
    { 4, { 0x44, 0x0f, 0xb6, 0xcb }, "movzx r9d, bl" },
    { 4, { 0x41, 0x0f, 0xb6, 0xd4 }, "movzx edx, r12b" },
    { 5, { 0x66, 0x4c, 0x0f, 0x6e, 0xf8 }, "movq xmm15, rax" },
    { 5, { 0x66, 0x49, 0x0f, 0x7e, 0xdb }, "movq r11, xmm3" },
    { 3, { 0x8b, 0x43, 0x08 }, "mov eax, dword ptr [rbx + 8]" },
    { 3, { 0x45, 0x8b, 0x12 }, "mov r10d, dword ptr [r10]" },
    { 7, { 0xf3, 0x44, 0x0f, 0x7e, 0x7c, 0x24, 0x08 }, "movq xmm15, qword ptr [rsp + 8]" },
    { 4, { 0xf3, 0x0f, 0x7e, 0x00 }, "movq xmm0, qword ptr [rax]" },
    { 7, { 0x66, 0x44, 0x0f, 0xd6, 0x7c, 0x24, 0x08 }, "movq qword ptr [rsp + 8], xmm15" },
    { 6, { 0x66, 0x41, 0x0f, 0xd6, 0x1c, 0x24 }, "movq qword ptr [r12], xmm3" },
    { 5, { 0xe8, 0x10, 0x00, 0x00, 0x00 }, "call 16" },
    { 3, { 0x48, 0x8b, 0x10 }, "mov rdx, qword ptr [rax]" },
    { 3, { 0x4c, 0x89, 0x08 }, "mov qword ptr [rax], r9" },
    { 4, { 0x48, 0x8b, 0x7d, 0x00 }, "mov rdi, qword ptr [rbp]" },
    { 4, { 0x4c, 0x89, 0x75, 0x00 }, "mov qword ptr [rbp], r14" },
    { 4, { 0x4d, 0x8b, 0x65, 0x00 }, "mov r12, qword ptr [r13]" },
    { 4, { 0x49, 0x89, 0x5d, 0x00 }, "mov qword ptr [r13], rbx" },
    { 4, { 0x48, 0x8b, 0x0c, 0x24 }, "mov rcx, qword ptr [rsp]" },
    { 4, { 0x4c, 0x89, 0x04, 0x24 }, "mov qword ptr [rsp], r8" },
    { 5, { 0x49, 0x8b, 0x74, 0x24, 0x08 }, "mov rsi, qword ptr [r12 + 8]" },
    { 5, { 0x4d, 0x89, 0x6c, 0x24, 0x08 }, "mov qword ptr [r12 + 8], r13" },
    { 8, { 0x4c, 0x8b, 0x9c, 0xcb, 0x00, 0x10, 0x00, 0x00 }, "mov r11, qword ptr [rbx + 8*rcx + 4096]" },
    { 8, { 0x48, 0x89, 0x94, 0xcb, 0x00, 0x10, 0x00, 0x00 }, "mov qword ptr [rbx + 8*rcx + 4096], rdx" },
    { 8, { 0x48, 0x8b, 0x04, 0xcd, 0x00, 0x00, 0x00, 0x00 }, "mov rax, qword ptr [8*rcx]" },
    { 8, { 0x48, 0x89, 0x3c, 0xcd, 0x00, 0x00, 0x00, 0x00 }, "mov qword ptr [8*rcx], rdi" },
    { 5, { 0x48, 0x8b, 0x6c, 0xac, 0x80 }, "mov rbp, qword ptr [rsp + 4*rbp - 128]" },
    { 5, { 0x4c, 0x89, 0x64, 0xac, 0x80 }, "mov qword ptr [rsp + 4*rbp - 128], r12" },
    { 5, { 0x4f, 0x8b, 0x54, 0x65, 0x7f }, "mov r10, qword ptr [r13 + 2*r12 + 127]" },
    { 5, { 0x4b, 0x89, 0x4c, 0x65, 0x7f }, "mov qword ptr [r13 + 2*r12 + 127], rcx" },
    { 7, { 0x4c, 0x8b, 0xbf, 0x7f, 0xff, 0xff, 0xff }, "mov r15, qword ptr [rdi - 129]" },
    { 7, { 0x48, 0x89, 0xb7, 0x7f, 0xff, 0xff, 0xff }, "mov qword ptr [rdi - 129], rsi" },
    { 8, { 0x48, 0x8b, 0x24, 0x25, 0x00, 0x10, 0x00, 0x00 }, "mov rsp, qword ptr [4096]" },
    { 8, { 0x4c, 0x89, 0x1c, 0x25, 0x00, 0x10, 0x00, 0x00 }, "mov qword ptr [4096], r11" },
    { 5, { 0x4f, 0x8b, 0x4c, 0x38, 0xf8 }, "mov r9, qword ptr [r8 + r15 - 8]" },
    { 5, { 0x4b, 0x89, 0x44, 0x38, 0xf8 }, "mov qword ptr [r8 + r15 - 8], rax" },
    { 5, { 0x4e, 0x8d, 0x54, 0xce, 0x10 }, "lea r10, [rsi + 8*r9 + 16]" },
    { 5, { 0x4a, 0x03, 0x5c, 0xce, 0x10 }, "add rbx, qword ptr [rsi + 8*r9 + 16]" },
    { 5, { 0x4e, 0x11, 0x74, 0xce, 0x10 }, "adc qword ptr [rsi + 8*r9 + 16], r14" },
    { 5, { 0x4a, 0xf7, 0x64, 0xce, 0x10 }, "mul qword ptr [rsi + 8*r9 + 16]" },
    { 5, { 0x4a, 0x0b, 0x4c, 0xce, 0x10 }, "or rcx, qword ptr [rsi + 8*r9 + 16]" },
    { 5, { 0x4e, 0x13, 0x4c, 0xce, 0x10 }, "adc r9, qword ptr [rsi + 8*r9 + 16]" },
    { 5, { 0x4a, 0x1b, 0x5c, 0xce, 0x10 }, "sbb rbx, qword ptr [rsi + 8*r9 + 16]" },
    { 5, { 0x4e, 0x23, 0x7c, 0xce, 0x10 }, "and r15, qword ptr [rsi + 8*r9 + 16]" },
    { 5, { 0x4e, 0x2b, 0x6c, 0xce, 0x10 }, "sub r13, qword ptr [rsi + 8*r9 + 16]" },
    { 5, { 0x4a, 0x33, 0x64, 0xce, 0x10 }, "xor rsp, qword ptr [rsi + 8*r9 + 16]" },
    { 5, { 0x4a, 0x3b, 0x44, 0xce, 0x10 }, "cmp rax, qword ptr [rsi + 8*r9 + 16]" },
    { 6, { 0x4e, 0x0f, 0xaf, 0x5c, 0xce, 0x10 }, "imul r11, qword ptr [rsi + 8*r9 + 16]" },
    { 8, { 0x66, 0x4a, 0x0f, 0x38, 0xf6, 0x54, 0xce, 0x10 }, "adcx rdx, qword ptr [rsi + 8*r9 + 16]" },
    { 8, { 0xf3, 0x4e, 0x0f, 0x38, 0xf6, 0x44, 0xce, 0x10 }, "adox r8, qword ptr [rsi + 8*r9 + 16]" },
    { 3, { 0x48, 0xf7, 0xd0 }, "not rax" },
    { 3, { 0x49, 0xf7, 0xd9 }, "neg r9" },
    { 3, { 0x48, 0xf7, 0xe3 }, "mul rbx" },
    { 3, { 0x48, 0xf7, 0xec }, "imul rsp" },
    { 3, { 0x49, 0xf7, 0xf6 }, "div r14" },
    { 3, { 0x48, 0xf7, 0xff }, "idiv rdi" },
    { 3, { 0x49, 0xff, 0xc0 }, "inc r8" },
    { 3, { 0x48, 0xff, 0xc9 }, "dec rcx" },
    { 3, { 0x41, 0xff, 0xd3 }, "call r11" },
    { 2, { 0xff, 0xe2 }, "jmp rdx" },
    { 3, { 0x48, 0xd3, 0xc5 }, "rol rbp, cl" },
    { 3, { 0x48, 0xd3, 0xce }, "ror rsi, cl" },
    { 3, { 0x49, 0xd3, 0xe4 }, "shl r12, cl" },
    { 3, { 0x49, 0xd3, 0xed }, "shr r13, cl" },
    { 3, { 0x49, 0xd3, 0xff }, "sar r15, cl" },
    { 4, { 0x48, 0x83, 0xc0, 0x01 }, "add rax, 1" },
    { 4, { 0x49, 0x83, 0xc9, 0x80 }, "or r9, -128" },
    { 4, { 0x48, 0x83, 0xd3, 0x7f }, "adc rbx, 127" },
    { 7, { 0x49, 0x81, 0xdc, 0x80, 0x00, 0x00, 0x00 }, "sbb r12, 128" },
    { 7, { 0x48, 0x81, 0xe4, 0x7f, 0xff, 0xff, 0xff }, "and rsp, -129" },
    { 7, { 0x48, 0x81, 0xed, 0xff, 0xff, 0xff, 0x7f }, "sub rbp, 2147483647" },
    { 4, { 0x49, 0x83, 0xf5, 0xff }, "xor r13, -1" },
    { 7, { 0x49, 0x81, 0xfa, 0x00, 0x00, 0x00, 0x80 }, "cmp r10, -2147483648" },
    { 7, { 0x48, 0xf7, 0xc2, 0x01, 0x00, 0x00, 0x00 }, "test rdx, 1" },
    { 7, { 0x49, 0xf7, 0xc7, 0xff, 0xff, 0xff, 0xff }, "test r15, -1" },
    { 3, { 0x48, 0xd1, 0xe0 }, "shl rax" },
    { 4, { 0x49, 0xc1, 0xe0, 0x3f }, "shl r8, 63" },
    { 3, { 0x48, 0xd1, 0xeb }, "shr rbx" },
    { 4, { 0x49, 0xc1, 0xec, 0x20 }, "shr r12, 32" },
    { 4, { 0x48, 0xc1, 0xff, 0x05 }, "sar rdi, 5" },
    { 3, { 0x49, 0xd1, 0xc5 }, "rol r13" },
    { 4, { 0x49, 0xc1, 0xce, 0x11 }, "ror r14, 17" },
    { 5, { 0x48, 0x0f, 0xba, 0xe0, 0x00 }, "bt rax, 0" },
    { 5, { 0x49, 0x0f, 0xba, 0xe3, 0x3f }, "bt r11, 63" },
    { 5, { 0x4c, 0x0f, 0xa4, 0xc8, 0x0d }, "shld rax, r9, 13" },
    { 5, { 0x49, 0x0f, 0xac, 0xdc, 0x3f }, "shrd r12, rbx, 63" },
    { 4, { 0x49, 0x0f, 0xa5, 0xd0 }, "shld r8, rdx, cl" },
    { 4, { 0x4c, 0x0f, 0xad, 0xfe }, "shrd rsi, r15, cl" },
    { 4, { 0x48, 0x6b, 0xc3, 0x64 }, "imul rax, rbx, 100" },
    { 7, { 0x4d, 0x69, 0xec, 0x18, 0xfc, 0xff, 0xff }, "imul r13, r12, -1000" },
    { 5, { 0xc4, 0x42, 0xb3, 0xf6, 0xc2 }, "mulx r8, r9, r10" },
    { 5, { 0xc4, 0xe2, 0xe3, 0xf6, 0xc1 }, "mulx rax, rbx, rcx" },
    { 6, { 0xc4, 0x62, 0xbb, 0xf6, 0x4e, 0x08 }, "mulx r9, r8, qword ptr [rsi + 8]" },
    { 7, { 0xc4, 0x82, 0xe3, 0xf6, 0x44, 0xcc, 0xf8 }, "mulx rax, rbx, qword ptr [r12 + 8*r9 - 8]" },
    { 6, { 0xc4, 0x62, 0xeb, 0xf6, 0x7d, 0x00 }, "mulx r15, rdx, qword ptr [rbp]" },
    { 5, { 0xc4, 0xe2, 0xf1, 0xf7, 0xc3 }, "shlx rax, rbx, rcx" },
    { 5, { 0xc4, 0x42, 0x8b, 0xf7, 0xfd }, "shrx r15, r13, r14" },
    { 5, { 0xc4, 0xe2, 0xa2, 0xf7, 0xd4 }, "sarx rdx, rsp, r11" },
    { 5, { 0xc4, 0x62, 0xc8, 0xf2, 0xcf }, "andn r9, rsi, rdi" },
    { 6, { 0xc4, 0x63, 0xfb, 0xf0, 0xd5, 0x07 }, "rorx r10, rbp, 7" },
    { 5, { 0xb8, 0x00, 0x00, 0x00, 0x00 }, "mov eax, 0" },
    { 6, { 0x41, 0xb9, 0xff, 0xff, 0xff, 0xff }, "mov r9d, 4294967295" },
    { 10, { 0x48, 0xbb, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00 }, "movabs rbx, 4294967296" },
    { 7, { 0x49, 0xc7, 0xc4, 0xff, 0xff, 0xff, 0xff }, "mov r12, -1" },
    { 7, { 0x48, 0xc7, 0xc5, 0x00, 0x00, 0x00, 0x80 }, "mov rbp, -2147483648" },
    { 10, { 0x49, 0xbf, 0xf0, 0xde, 0xbc, 0x9a, 0x78, 0x56, 0x34, 0x12 }, "movabs r15, 1311768467463790320" },
    { 2, { 0x48, 0x93 }, "xchg rax, rbx" },
    { 2, { 0x49, 0x91 }, "xchg rax, r9" },
    { 2, { 0x49, 0x90 }, "xchg rax, r8" },
    { 3, { 0x48, 0x87, 0xd9 }, "xchg rbx, rcx" },
    { 3, { 0x4d, 0x87, 0xe7 }, "xchg r12, r15" },
    { 3, { 0x0f, 0x92, 0xc0 }, "setb al" },
    { 4, { 0x40, 0x0f, 0x93, 0xc6 }, "setae sil" },
    { 4, { 0x40, 0x0f, 0x94, 0xc7 }, "sete dil" },
    { 4, { 0x40, 0x0f, 0x95, 0xc4 }, "setne spl" },
    { 4, { 0x41, 0x0f, 0x9c, 0xc0 }, "setl r8b" },
    { 4, { 0x41, 0x0f, 0x9f, 0xc7 }, "setg r15b" },
    { 3, { 0x0f, 0x90, 0xc3 }, "seto bl" },
    { 4, { 0x48, 0x0f, 0x42, 0xc1 }, "cmovb rax, rcx" },
    { 4, { 0x4d, 0x0f, 0x47, 0xcc }, "cmova r9, r12" },
    { 4, { 0x48, 0x0f, 0x4d, 0xec }, "cmovge rbp, rsp" },
    { 1, { 0x50 }, "push rax" },
    { 1, { 0x58 }, "pop rax" },
    { 1, { 0x55 }, "push rbp" },
    { 1, { 0x5d }, "pop rbp" },
    { 2, { 0x41, 0x50 }, "push r8" },
    { 2, { 0x41, 0x58 }, "pop r8" },
    { 2, { 0x41, 0x57 }, "push r15" },
    { 2, { 0x41, 0x5f }, "pop r15" },
    { 2, { 0x48, 0x99 }, "cqo" },
    { 1, { 0xc3 }, "ret" },
    { 1, { 0x90 }, "nop" },
    { 6, { 0x0f, 0x85, 0xfa, 0xff, 0xff, 0xff }, "jne -6" },
    { 6, { 0x0f, 0x82, 0x78, 0x56, 0x34, 0x12 }, "jb 305419896" },
    { 2, { 0x73, 0x80 }, "jae -128" },
    { 5, { 0xe9, 0x00, 0x00, 0x00, 0x00 }, "jmp 0" },
    { 2, { 0xeb, 0x7f }, "jmp 127" },
    { 2, { 0xe3, 0x05 }, "jrcxz 5" },
    { 2, { 0xe3, 0xfb }, "jrcxz -5" },
    { 1, { 0xf8 }, "clc" },
    { 2, { 0x31, 0xc9 }, "xor ecx, ecx" },
    { 3, { 0x45, 0x31, 0xdb }, "xor r11d, r11d" },
    { 7, { 0x48, 0x8d, 0x05, 0x10, 0x00, 0x00, 0x00 }, "lea rax, [rip + 16]" },
    { 7, { 0x4c, 0x8d, 0x1d, 0xf0, 0xff, 0xff, 0xff }, "lea r11, [rip - 16]" },
    { 7, { 0x48, 0x69, 0xc1, 0x13, 0x00, 0x00, 0x00 }, "imul rax, rcx, 19" },
    { 7, { 0x4d, 0x69, 0xd8, 0x05, 0x00, 0x00, 0x00 }, "imul r11, r8, 5" },
    { 3, { 0x41, 0xff, 0xe3 }, "jmp r11" },
    { 2, { 0xff, 0xe0 }, "jmp rax" },
    { 1, { 0x90 }, "nop" },
    { 3, { 0x0f, 0x1f, 0x00 }, "nop dword ptr [rax]" },
    { 4, { 0x0f, 0x1f, 0x40, 0x00 }, "nop dword ptr [rax]" },
    { 5, { 0x0f, 0x1f, 0x44, 0x00, 0x00 }, "nop dword ptr [rax + rax]" },
    { 6, { 0x66, 0x0f, 0x1f, 0x44, 0x00, 0x00 }, "nop word ptr [rax + rax]" },
    { 7, { 0x0f, 0x1f, 0x80, 0x00, 0x00, 0x00, 0x00 }, "nop dword ptr [rax]" },
    { 8, { 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00 }, "nop dword ptr [rax + rax]" },
    { 9, { 0x66, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00 }, "nop word ptr [rax + rax]" },
    /* scalar doubles (AVX, FMA) */
    { 4, { 0xc5, 0xf3, 0x58, 0xc2 }, "vaddsd xmm0, xmm1, xmm2" },
    { 4, { 0xc5, 0xb3, 0x59, 0xdc }, "vmulsd xmm3, xmm9, xmm4" },
    { 4, { 0xc5, 0x53, 0x5c, 0xd6 }, "vsubsd xmm10, xmm5, xmm6" },
    { 5, { 0xc4, 0xc1, 0x3b, 0x5d, 0xfd }, "vminsd xmm7, xmm8, xmm13" },
    { 5, { 0xc4, 0x41, 0x0b, 0x5e, 0xfc }, "vdivsd xmm15, xmm14, xmm12" },
    { 5, { 0xc4, 0xc1, 0x6b, 0x5f, 0xd3 }, "vmaxsd xmm2, xmm2, xmm11" },
    { 4, { 0xc5, 0xe9, 0x54, 0xcb }, "vandpd xmm1, xmm2, xmm3" },
    { 5, { 0xc4, 0x41, 0x29, 0x56, 0xcb }, "vorpd xmm9, xmm10, xmm11" },
    { 4, { 0xc5, 0x99, 0x57, 0xe5 }, "vxorpd xmm4, xmm12, xmm5" },
    { 4, { 0xc5, 0xc8, 0x57, 0xf6 }, "vxorps xmm6, xmm6, xmm6" },
    { 5, { 0xc4, 0x41, 0x39, 0x76, 0xc0 }, "vpcmpeqd xmm8, xmm8, xmm8" },
    { 5, { 0xc4, 0xe2, 0xf1, 0xb9, 0xc2 }, "vfmadd231sd xmm0, xmm1, xmm2" },
    { 5, { 0xc4, 0x42, 0x99, 0xb9, 0xce }, "vfmadd231sd xmm9, xmm12, xmm14" },
    { 5, { 0xc4, 0xe2, 0xf1, 0xbb, 0xc2 }, "vfmsub231sd xmm0, xmm1, xmm2" },
    { 5, { 0xc4, 0x42, 0x99, 0xbd, 0xce }, "vfnmadd231sd xmm9, xmm12, xmm14" },
    { 6, { 0xc4, 0xe2, 0xd9, 0xbf, 0x58, 0x08 }, "vfnmsub231sd xmm3, xmm4, qword ptr [rax + 8]" },
    { 4, { 0xc5, 0xe3, 0x51, 0xdb }, "vsqrtsd xmm3, xmm3, xmm3" },
    { 5, { 0xc4, 0x41, 0x23, 0x51, 0xdb }, "vsqrtsd xmm11, xmm11, xmm11" },
    { 5, { 0xc4, 0xe1, 0xfb, 0x2a, 0xc7 }, "vcvtsi2sd xmm0, xmm0, rdi" },
    { 5, { 0xc4, 0x41, 0x9b, 0x2a, 0xe1 }, "vcvtsi2sd xmm12, xmm12, r9" },
    { 5, { 0xc4, 0xe1, 0xfb, 0x2c, 0xc1 }, "vcvttsd2si rax, xmm1" },
    { 5, { 0xc4, 0x41, 0xfb, 0x2c, 0xd1 }, "vcvttsd2si r10, xmm9" },
    { 4, { 0xc5, 0xf9, 0x2e, 0xd3 }, "vucomisd xmm2, xmm3" },
    { 5, { 0xc4, 0x41, 0x79, 0x2e, 0xd5 }, "vucomisd xmm10, xmm13" },
    { 5, { 0xc4, 0xe1, 0xf9, 0x6e, 0xc1 }, "vmovq xmm0, rcx" },
    { 5, { 0xc4, 0x41, 0xf9, 0x6e, 0xf4 }, "vmovq xmm14, r12" },
    { 5, { 0xc4, 0xe1, 0xf9, 0x7e, 0xea }, "vmovq rdx, xmm5" },
    { 5, { 0xc4, 0x41, 0xf9, 0x7e, 0xdf }, "vmovq r15, xmm11" },
    { 4, { 0xc5, 0xf8, 0x28, 0xca }, "vmovaps xmm1, xmm2" },
    { 4, { 0xc5, 0x78, 0x28, 0xcb }, "vmovaps xmm9, xmm3" },
    { 4, { 0xc5, 0x78, 0x29, 0xe4 }, "vmovaps xmm4, xmm12" },
    { 5, { 0xc4, 0x41, 0x78, 0x28, 0xd7 }, "vmovaps xmm10, xmm15" },
    { 5, { 0xc5, 0xeb, 0xc2, 0xcb, 0x00 }, "vcmpeqsd xmm1, xmm2, xmm3" },
    { 6, { 0xc4, 0x41, 0x33, 0xc2, 0xc4, 0x03 }, "vcmpunordsd xmm8, xmm9, xmm12" },
    { 5, { 0xc5, 0xfb, 0xc2, 0xc5, 0x04 }, "vcmpneqsd xmm0, xmm0, xmm5" },
    { 5, { 0xc5, 0xe1, 0x73, 0xf3, 0x3f }, "vpsllq xmm3, xmm3, 63" },
    { 6, { 0xc4, 0xc1, 0x21, 0x73, 0xd5, 0x01 }, "vpsrlq xmm11, xmm13, 1" },
    { 4, { 0xc5, 0xfb, 0x10, 0x07 }, "vmovsd xmm0, qword ptr [rdi]" },
    { 4, { 0xc5, 0xfb, 0x11, 0x07 }, "vmovsd qword ptr [rdi], xmm0" },
    { 6, { 0xc5, 0x7b, 0x10, 0x4c, 0x24, 0x10 }, "vmovsd xmm9, qword ptr [rsp + 16]" },
    { 6, { 0xc5, 0x7b, 0x11, 0x4c, 0x24, 0x10 }, "vmovsd qword ptr [rsp + 16], xmm9" },
    { 7, { 0xc4, 0xc1, 0x7b, 0x10, 0x5c, 0x24, 0xf8 }, "vmovsd xmm3, qword ptr [r12 - 8]" },
    { 7, { 0xc4, 0xc1, 0x7b, 0x11, 0x5c, 0x24, 0xf8 }, "vmovsd qword ptr [r12 - 8], xmm3" },
    { 6, { 0xc5, 0x7b, 0x10, 0x6c, 0xc8, 0x18 }, "vmovsd xmm13, qword ptr [rax + 8*rcx + 24]" },
    { 6, { 0xc5, 0x7b, 0x11, 0x6c, 0xc8, 0x18 }, "vmovsd qword ptr [rax + 8*rcx + 24], xmm13" },
    { 6, { 0xc4, 0xa1, 0x7b, 0x10, 0x14, 0xde }, "vmovsd xmm2, qword ptr [rsi + 8*r11]" },
    { 6, { 0xc4, 0xa1, 0x7b, 0x11, 0x14, 0xde }, "vmovsd qword ptr [rsi + 8*r11], xmm2" },
    { 9, { 0xc4, 0xc1, 0x7b, 0x10, 0xbd, 0x00, 0x04, 0x00, 0x00 }, "vmovsd xmm7, qword ptr [r13 + 1024]" },
    { 9, { 0xc4, 0xc1, 0x7b, 0x11, 0xbd, 0x00, 0x04, 0x00, 0x00 }, "vmovsd qword ptr [r13 + 1024], xmm7" },
    { 5, { 0xc5, 0xeb, 0x58, 0x4f, 0x08 }, "vaddsd xmm1, xmm2, qword ptr [rdi + 8]" },
    { 5, { 0xc4, 0x41, 0x23, 0x59, 0x11 }, "vmulsd xmm10, xmm11, qword ptr [r9]" },
    /* AVX-512: xmm16 to xmm31, masks, and ops of their own (EVEX) */
    { 6, { 0x62, 0xe1, 0xf7, 0x08, 0x58, 0xc2 }, "vaddsd xmm16, xmm1, xmm2" },
    { 6, { 0x62, 0xf1, 0xf7, 0x00, 0x58, 0xca }, "vaddsd xmm1, xmm17, xmm2" },
    { 6, { 0x62, 0x91, 0xef, 0x08, 0x58, 0xcf }, "vaddsd xmm1, xmm2, xmm31" },
    { 6, { 0x62, 0x01, 0xb7, 0x00, 0x58, 0xc2 }, "vaddsd xmm24, xmm25, xmm26" },
    { 4, { 0xc5, 0xf3, 0x58, 0xc2 }, "vaddsd xmm0, xmm1, xmm2" },
    { 6, { 0x62, 0xa1, 0xe7, 0x00, 0x5c, 0xd4 }, "vsubsd xmm18, xmm19, xmm20" },
    { 6, { 0x62, 0x51, 0xdf, 0x00, 0x59, 0xca }, "vmulsd xmm9, xmm20, xmm10" },
    { 6, { 0x62, 0x01, 0xe7, 0x08, 0x5e, 0xdc }, "vdivsd xmm27, xmm3, xmm28" },
    { 6, { 0x62, 0xa1, 0xcf, 0x00, 0x5d, 0xef }, "vminsd xmm21, xmm22, xmm23" },
    { 6, { 0x62, 0xf1, 0x97, 0x00, 0x5f, 0xee }, "vmaxsd xmm5, xmm29, xmm6" },
    { 6, { 0x62, 0xa1, 0xdf, 0x00, 0x51, 0xe4 }, "vsqrtsd xmm20, xmm20, xmm20" },
    { 6, { 0x62, 0xe1, 0xf5, 0x08, 0x54, 0xc2 }, "vandpd xmm16, xmm1, xmm2" },
    { 6, { 0x62, 0xb1, 0xe5, 0x08, 0x57, 0xda }, "vxorpd xmm3, xmm3, xmm18" },
    { 6, { 0x62, 0x01, 0x95, 0x00, 0x56, 0xf4 }, "vorpd xmm30, xmm29, xmm28" },
    { 6, { 0x62, 0xa1, 0x74, 0x00, 0x57, 0xc9 }, "vxorps xmm17, xmm17, xmm17" },
    { 6, { 0x62, 0xa2, 0xf5, 0x00, 0xb9, 0xc2 }, "vfmadd231sd xmm16, xmm17, xmm18" },
    { 6, { 0x62, 0xa2, 0xf5, 0x00, 0xbb, 0xc2 }, "vfmsub231sd xmm16, xmm17, xmm18" },
    { 6, { 0x62, 0x82, 0xf5, 0x08, 0xbd, 0xe6 }, "vfnmadd231sd xmm20, xmm1, xmm30" },
    { 8, { 0x62, 0xe2, 0xf5, 0x00, 0xbf, 0x44, 0x24, 0x08 }, "vfnmsub231sd xmm16, xmm17, qword ptr [rsp + 64]" },
    { 6, { 0x62, 0xe1, 0xdf, 0x00, 0x2a, 0xe7 }, "vcvtsi2sd xmm20, xmm20, rdi" },
    { 6, { 0x62, 0xc1, 0xdf, 0x00, 0x2a, 0xe4 }, "vcvtsi2sd xmm20, xmm20, r12" },
    { 6, { 0x62, 0xb1, 0xff, 0x08, 0x2c, 0xc5 }, "vcvttsd2si rax, xmm21" },
    { 6, { 0x62, 0x11, 0xff, 0x08, 0x2c, 0xdf }, "vcvttsd2si r11, xmm31" },
    { 6, { 0x62, 0xe1, 0xfd, 0x08, 0x2e, 0xc1 }, "vucomisd xmm16, xmm1" },
    { 6, { 0x62, 0x91, 0xfd, 0x08, 0x2e, 0xd1 }, "vucomisd xmm2, xmm25" },
    { 6, { 0x62, 0xe1, 0xfd, 0x08, 0x6e, 0xc1 }, "vmovq xmm16, rcx" },
    { 6, { 0x62, 0xc1, 0xfd, 0x08, 0x7e, 0xf9 }, "vmovq r9, xmm23" },
    { 6, { 0x62, 0xe1, 0x7c, 0x08, 0x28, 0xc1 }, "vmovaps xmm16, xmm1" },
    { 6, { 0x62, 0xb1, 0x7c, 0x08, 0x28, 0xc8 }, "vmovaps xmm1, xmm16" },
    { 6, { 0x62, 0x11, 0x7c, 0x08, 0x28, 0xc0 }, "vmovaps xmm8, xmm24" },
    { 4, { 0xc5, 0x78, 0x29, 0xe4 }, "vmovaps xmm4, xmm12" },
    { 6, { 0x62, 0xe1, 0xff, 0x08, 0x10, 0x07 }, "vmovsd xmm16, qword ptr [rdi]" },
    { 8, { 0x62, 0xe1, 0xff, 0x08, 0x11, 0x4c, 0x24, 0x02 }, "vmovsd qword ptr [rsp + 16], xmm17" },
    { 8, { 0x62, 0xe1, 0xff, 0x08, 0x10, 0x54, 0x24, 0x7f }, "vmovsd xmm18, qword ptr [rsp + 1016]" },
    { 11, { 0x62, 0xe1, 0xff, 0x08, 0x10, 0x94, 0x24, 0x00, 0x04, 0x00, 0x00 }, "vmovsd xmm18, qword ptr [rsp + 1024]" },
    { 8, { 0x62, 0xe1, 0xff, 0x08, 0x10, 0x54, 0x24, 0x80 }, "vmovsd xmm18, qword ptr [rsp - 1024]" },
    { 11, { 0x62, 0xc1, 0xff, 0x08, 0x10, 0x9c, 0x24, 0x04, 0x00, 0x00, 0x00 }, "vmovsd xmm19, qword ptr [r12 + 4]" },
    { 8, { 0x62, 0xa1, 0xff, 0x08, 0x10, 0x5c, 0xd8, 0x03 }, "vmovsd xmm19, qword ptr [rax + 8*r11 + 24]" },
    { 7, { 0x62, 0x41, 0xff, 0x08, 0x11, 0x4d, 0x00 }, "vmovsd qword ptr [r13], xmm25" },
    { 6, { 0xc5, 0xfb, 0x10, 0x5c, 0x24, 0x08 }, "vmovsd xmm3, qword ptr [rsp + 8]" },
    { 6, { 0x62, 0xe1, 0xf7, 0x09, 0x10, 0xc2 }, "vmovsd xmm16 {k1}, xmm1, xmm2" },
    { 6, { 0x62, 0xf1, 0xe7, 0x09, 0x10, 0xdc }, "vmovsd xmm3 {k1}, xmm3, xmm4" },
    { 7, { 0x62, 0xf1, 0xf7, 0x08, 0xc2, 0xca, 0x00 }, "vcmpeqsd k1, xmm1, xmm2" },
    { 7, { 0x62, 0xf1, 0xf7, 0x00, 0xc2, 0xca, 0x04 }, "vcmpneqsd k1, xmm17, xmm2" },
    { 6, { 0x62, 0xf1, 0xf7, 0x01, 0x58, 0xdc }, "vaddsd xmm3 {k1}, xmm17, xmm4" },
    { 7, { 0x62, 0xf1, 0xdf, 0x00, 0xc2, 0xcb, 0x03 }, "vcmpunordsd k1, xmm20, xmm3" },
    { 6, { 0x62, 0xf2, 0xed, 0x08, 0x2d, 0xcb }, "vscalefsd xmm1, xmm2, xmm3" },
    { 6, { 0x62, 0xc2, 0xd5, 0x00, 0x2d, 0xe1 }, "vscalefsd xmm20, xmm21, xmm9" },
    { 7, { 0x62, 0xa3, 0x7d, 0x00, 0x25, 0xc0, 0xff }, "vpternlogd xmm16, xmm16, xmm16, 255" },
    { 4, { 0xc5, 0xe1, 0x76, 0xdb }, "vpcmpeqd xmm3, xmm3, xmm3" },
    { 7, { 0x62, 0xb1, 0xfd, 0x00, 0x73, 0xf0, 0x3f }, "vpsllq xmm16, xmm16, 63" },
    { 7, { 0x62, 0xb1, 0xd5, 0x00, 0x73, 0xd6, 0x01 }, "vpsrlq xmm21, xmm22, 1" },
    { 5, { 0xc5, 0xd1, 0x73, 0xd5, 0x01 }, "vpsrlq xmm5, xmm5, 1" },
    { 4, { 0xc5, 0xf8, 0x92, 0xc8 }, "kmovw k1, eax" },
    { 5, { 0xc4, 0xc1, 0x78, 0x92, 0xca }, "kmovw k1, r10d" },
    { 4, { 0xc5, 0xf8, 0x93, 0xc1 }, "kmovw eax, k1" },
    { 4, { 0xc5, 0x78, 0x93, 0xc9 }, "kmovw r9d, k1" },
    /* floats (single precision), of x86_single */
    { 4, { 0xc5, 0xf2, 0x58, 0xc2 }, "vaddss xmm0, xmm1, xmm2" },
    { 4, { 0xc5, 0xb2, 0x59, 0xdc }, "vmulss xmm3, xmm9, xmm4" },
    { 4, { 0xc5, 0x52, 0x5c, 0xd6 }, "vsubss xmm10, xmm5, xmm6" },
    { 5, { 0xc4, 0xc1, 0x3a, 0x5d, 0xfd }, "vminss xmm7, xmm8, xmm13" },
    { 5, { 0xc4, 0x41, 0x0a, 0x5e, 0xfc }, "vdivss xmm15, xmm14, xmm12" },
    { 5, { 0xc4, 0xc1, 0x6a, 0x5f, 0xd3 }, "vmaxss xmm2, xmm2, xmm11" },
    { 4, { 0xc5, 0xe8, 0x54, 0xcb }, "vandps xmm1, xmm2, xmm3" },
    { 5, { 0xc4, 0x41, 0x28, 0x56, 0xcb }, "vorps xmm9, xmm10, xmm11" },
    { 4, { 0xc5, 0x98, 0x57, 0xe5 }, "vxorps xmm4, xmm12, xmm5" },
    { 5, { 0xc4, 0xe2, 0x71, 0xb9, 0xc2 }, "vfmadd231ss xmm0, xmm1, xmm2" },
    { 5, { 0xc4, 0x42, 0x19, 0xbb, 0xce }, "vfmsub231ss xmm9, xmm12, xmm14" },
    { 5, { 0xc4, 0x42, 0x19, 0xbd, 0xce }, "vfnmadd231ss xmm9, xmm12, xmm14" },
    { 6, { 0xc4, 0xe2, 0x59, 0xbf, 0x58, 0x08 }, "vfnmsub231ss xmm3, xmm4, dword ptr [rax + 8]" },
    { 5, { 0xc4, 0x41, 0x22, 0x51, 0xdb }, "vsqrtss xmm11, xmm11, xmm11" },
    { 5, { 0xc4, 0xe1, 0xfa, 0x2a, 0xc7 }, "vcvtsi2ss xmm0, xmm0, rdi" },
    { 5, { 0xc4, 0x41, 0x9a, 0x2a, 0xe1 }, "vcvtsi2ss xmm12, xmm12, r9" },
    { 5, { 0xc4, 0xe1, 0xfa, 0x2c, 0xc1 }, "vcvttss2si rax, xmm1" },
    { 5, { 0xc4, 0x41, 0xfa, 0x2c, 0xd1 }, "vcvttss2si r10, xmm9" },
    { 4, { 0xc5, 0xf8, 0x2e, 0xd3 }, "vucomiss xmm2, xmm3" },
    { 5, { 0xc4, 0x41, 0x78, 0x2e, 0xd5 }, "vucomiss xmm10, xmm13" },
    { 4, { 0xc5, 0xf9, 0x6e, 0xc1 }, "vmovd xmm0, ecx" },
    { 5, { 0xc4, 0x41, 0x79, 0x6e, 0xf4 }, "vmovd xmm14, r12d" },
    { 4, { 0xc5, 0xf9, 0x7e, 0xea }, "vmovd edx, xmm5" },
    { 5, { 0xc4, 0x41, 0x79, 0x7e, 0xdf }, "vmovd r15d, xmm11" },
    { 5, { 0xc5, 0xea, 0xc2, 0xcb, 0x00 }, "vcmpeqss xmm1, xmm2, xmm3" },
    { 6, { 0xc4, 0x41, 0x32, 0xc2, 0xc4, 0x03 }, "vcmpunordss xmm8, xmm9, xmm12" },
    { 5, { 0xc5, 0xe1, 0x72, 0xf3, 0x1f }, "vpslld xmm3, xmm3, 31" },
    { 6, { 0xc4, 0xc1, 0x21, 0x72, 0xd5, 0x01 }, "vpsrld xmm11, xmm13, 1" },
    { 4, { 0xc5, 0xfa, 0x10, 0x07 }, "vmovss xmm0, dword ptr [rdi]" },
    { 4, { 0xc5, 0xfa, 0x11, 0x07 }, "vmovss dword ptr [rdi], xmm0" },
    { 6, { 0xc5, 0x7a, 0x10, 0x6c, 0x88, 0x18 }, "vmovss xmm13, dword ptr [rax + 4*rcx + 24]" },
    { 6, { 0xc4, 0xa1, 0x7a, 0x11, 0x14, 0x9e }, "vmovss dword ptr [rsi + 4*r11], xmm2" },
    { 5, { 0xc5, 0xea, 0x58, 0x4f, 0x04 }, "vaddss xmm1, xmm2, dword ptr [rdi + 4]" },
    { 4, { 0x89, 0x54, 0x88, 0x08 }, "mov dword ptr [rax + 4*rcx + 8], edx" },
    { 4, { 0x45, 0x89, 0x0c, 0x24 }, "mov dword ptr [r12], r9d" },
    { 6, { 0x62, 0xe1, 0x76, 0x08, 0x58, 0xc2 }, "vaddss xmm16, xmm1, xmm2" },
    { 6, { 0x62, 0x01, 0x36, 0x00, 0x58, 0xc2 }, "vaddss xmm24, xmm25, xmm26" },
    { 6, { 0x62, 0x51, 0x5e, 0x00, 0x59, 0xca }, "vmulss xmm9, xmm20, xmm10" },
    { 6, { 0x62, 0xa1, 0x5e, 0x00, 0x51, 0xe4 }, "vsqrtss xmm20, xmm20, xmm20" },
    { 6, { 0x62, 0xe1, 0x74, 0x08, 0x54, 0xc2 }, "vandps xmm16, xmm1, xmm2" },
    { 6, { 0x62, 0xb1, 0x64, 0x08, 0x57, 0xda }, "vxorps xmm3, xmm3, xmm18" },
    { 6, { 0x62, 0x01, 0x14, 0x00, 0x56, 0xf4 }, "vorps xmm30, xmm29, xmm28" },
    { 6, { 0x62, 0xa2, 0x75, 0x00, 0xb9, 0xc2 }, "vfmadd231ss xmm16, xmm17, xmm18" },
    { 8, { 0x62, 0xe2, 0x75, 0x00, 0xbf, 0x44, 0x24, 0x10 }, "vfnmsub231ss xmm16, xmm17, dword ptr [rsp + 64]" },
    { 6, { 0x62, 0xe1, 0xde, 0x00, 0x2a, 0xe7 }, "vcvtsi2ss xmm20, xmm20, rdi" },
    { 6, { 0x62, 0x11, 0xfe, 0x08, 0x2c, 0xdf }, "vcvttss2si r11, xmm31" },
    { 6, { 0x62, 0xe1, 0x7c, 0x08, 0x2e, 0xc1 }, "vucomiss xmm16, xmm1" },
    { 6, { 0x62, 0xe1, 0x7d, 0x08, 0x6e, 0xc1 }, "vmovd xmm16, ecx" },
    { 6, { 0x62, 0xc1, 0x7d, 0x08, 0x7e, 0xf9 }, "vmovd r9d, xmm23" },
    { 6, { 0x62, 0xe1, 0x7e, 0x08, 0x10, 0x07 }, "vmovss xmm16, dword ptr [rdi]" },
    { 8, { 0x62, 0xe1, 0x7e, 0x08, 0x11, 0x4c, 0x24, 0x04 }, "vmovss dword ptr [rsp + 16], xmm17" },
    { 8, { 0x62, 0xe1, 0x7e, 0x08, 0x10, 0x54, 0x24, 0x7f }, "vmovss xmm18, dword ptr [rsp + 508]" },
    { 11, { 0x62, 0xe1, 0x7e, 0x08, 0x10, 0x94, 0x24, 0x00, 0x02, 0x00, 0x00 }, "vmovss xmm18, dword ptr [rsp + 512]" },
    { 6, { 0x62, 0xe1, 0x76, 0x09, 0x10, 0xc2 }, "vmovss xmm16 {k1}, xmm1, xmm2" },
    { 7, { 0x62, 0xf1, 0x76, 0x08, 0xc2, 0xca, 0x00 }, "vcmpeqss k1, xmm1, xmm2" },
    { 7, { 0x62, 0xf1, 0x5e, 0x00, 0xc2, 0xcb, 0x03 }, "vcmpunordss k1, xmm20, xmm3" },
    { 6, { 0x62, 0xf1, 0x76, 0x01, 0x58, 0xdc }, "vaddss xmm3 {k1}, xmm17, xmm4" },
    { 6, { 0x62, 0xf2, 0x6d, 0x08, 0x2d, 0xcb }, "vscalefss xmm1, xmm2, xmm3" },
    { 6, { 0x62, 0xc2, 0x55, 0x00, 0x2d, 0xe1 }, "vscalefss xmm20, xmm21, xmm9" },
    { 7, { 0x62, 0xb1, 0x7d, 0x00, 0x72, 0xf0, 0x1f }, "vpslld xmm16, xmm16, 31" },
    { 7, { 0x62, 0xb1, 0x55, 0x00, 0x72, 0xd6, 0x01 }, "vpsrld xmm21, xmm22, 1" },
    /* of narrow limbs: 32-bit operands, rotations of 16 and 8 bits, movzx,
       stores of bytes and words */
    { 2, { 0x01, 0xd8 }, "add eax, ebx" },
    { 3, { 0x45, 0x29, 0xca }, "sub r10d, r9d" },
    { 2, { 0x11, 0xca }, "adc edx, ecx" },
    { 3, { 0x44, 0x19, 0xfe }, "sbb esi, r15d" },
    { 4, { 0x41, 0x0f, 0xaf, 0xc0 }, "imul eax, r8d" },
    { 6, { 0x66, 0x44, 0x0f, 0x38, 0xf6, 0xdb }, "adcx r11d, ebx" },
    { 6, { 0xf3, 0x41, 0x0f, 0x38, 0xf6, 0xd4 }, "adox edx, r12d" },
    { 3, { 0x03, 0x47, 0x08 }, "add eax, dword ptr [rdi + 8]" },
    { 5, { 0x44, 0x13, 0x4c, 0x8e, 0xfc }, "adc r9d, dword ptr [rsi + 4*rcx - 4]" },
    { 3, { 0x83, 0xc1, 0xff }, "add ecx, -1" },
    { 7, { 0x41, 0x81, 0xe5, 0x00, 0x00, 0x00, 0x80 }, "and r13d, 2147483648" },
    { 3, { 0xc1, 0xe0, 0x07 }, "shl eax, 7" },
    { 3, { 0x41, 0xd1, 0xc6 }, "rol r14d" },
    { 4, { 0x66, 0xc1, 0xce, 0x09 }, "ror si, 9" },
    { 4, { 0x66, 0x41, 0xd1, 0xc0 }, "rol r8w" },
    { 3, { 0xc0, 0xc0, 0x03 }, "rol al, 3" },
    { 4, { 0x40, 0xc0, 0xcf, 0x05 }, "ror dil, 5" },
    { 3, { 0x41, 0xd0, 0xc4 }, "rol r12b" },
    { 4, { 0x48, 0xc1, 0xc3, 0x0d }, "rol rbx, 13" },
    { 2, { 0xd3, 0xc5 }, "rol ebp, cl" },
    { 3, { 0x66, 0xd3, 0xca }, "ror dx, cl" },
    { 3, { 0x40, 0xd2, 0xc4 }, "rol spl, cl" },
    { 3, { 0x49, 0xd3, 0xc9 }, "ror r9, cl" },
    { 3, { 0x41, 0xd3, 0xe9 }, "shr r9d, cl" },
    { 2, { 0xf7, 0xdb }, "neg ebx" },
    { 3, { 0x41, 0xf7, 0xd2 }, "not r10d" },
    { 3, { 0x6b, 0xca, 0x64 }, "imul ecx, edx, 100" },
    { 7, { 0x44, 0x69, 0xc0, 0x60, 0x79, 0xfe, 0xff }, "imul r8d, eax, 4294867296" },
    { 3, { 0x8d, 0x04, 0x37 }, "lea eax, [rdi + rsi]" },
    { 4, { 0x44, 0x8d, 0x5b, 0xf9 }, "lea r11d, [rbx - 7]" },
    { 2, { 0x89, 0xf0 }, "mov eax, esi" },
    { 4, { 0x40, 0x0f, 0xb6, 0xc7 }, "movzx eax, dil" },
    { 4, { 0x44, 0x0f, 0xb7, 0xd3 }, "movzx r10d, bx" },
    { 4, { 0x0f, 0xb6, 0x77, 0x03 }, "movzx esi, byte ptr [rdi + 3]" },
    { 5, { 0x45, 0x0f, 0xb7, 0x0c, 0x4c }, "movzx r9d, word ptr [r12 + 2*rcx]" },
    { 3, { 0x40, 0x88, 0x30 }, "mov byte ptr [rax], sil" },
    { 4, { 0x41, 0x88, 0x48, 0x01 }, "mov byte ptr [r8 + 1], cl" },
    { 6, { 0x66, 0x44, 0x89, 0x5c, 0x24, 0x10 }, "mov word ptr [rsp + 16], r11w" },
    { 5, { 0xf3, 0x41, 0x0f, 0xbd, 0xc7 }, "lzcnt eax, r15d" },
    { 5, { 0xc4, 0xe2, 0x71, 0xf7, 0xc2 }, "shlx eax, edx, ecx" },
    { 5, { 0xc4, 0x42, 0x2b, 0xf7, 0xcb }, "shrx r9d, r11d, r10d" },
    { 6, { 0xc4, 0xc3, 0x7b, 0xf0, 0xdd, 0x19 }, "rorx ebx, r13d, 25" },
    { 6, { 0xc4, 0xe3, 0xfb, 0xf0, 0xc1, 0x03 }, "rorx rax, rcx, 3" },
    { 6, { 0xc4, 0xe3, 0x69, 0x0b, 0xca, 0x08 }, "vroundsd xmm1, xmm2, xmm2, 8" },
    { 6, { 0xc4, 0x43, 0x19, 0x0b, 0xcc, 0x09 }, "vroundsd xmm9, xmm12, xmm12, 9" },
    { 7, { 0x62, 0xe3, 0xe5, 0x08, 0x0b, 0xc3, 0x0a }, "vrndscalesd xmm16, xmm3, xmm3, 10" },
    { 7, { 0x62, 0xa3, 0xd5, 0x00, 0x0b, 0xe5, 0x08 }, "vrndscalesd xmm20, xmm21, xmm21, 8" },
    { 6, { 0xc4, 0xe3, 0x69, 0x0a, 0xca, 0x08 }, "vroundss xmm1, xmm2, xmm2, 8" },
    { 6, { 0xc4, 0x43, 0x19, 0x0a, 0xcc, 0x09 }, "vroundss xmm9, xmm12, xmm12, 9" },
    { 7, { 0x62, 0xe3, 0x65, 0x08, 0x0a, 0xc3, 0x0a }, "vrndscaless xmm16, xmm3, xmm3, 10" },
    { 7, { 0x62, 0xa3, 0x55, 0x00, 0x0a, 0xe5, 0x08 }, "vrndscaless xmm20, xmm21, xmm21, 8" },
    { 5, { 0xf3, 0x41, 0x0f, 0xbc, 0xc7 }, "tzcnt eax, r15d" },
    /* vectors of 256 bits (ymm), and what takes 128 bits of them */
    { 4, { 0xc5, 0xed, 0x58, 0xcb }, "vaddpd ymm1, ymm2, ymm3" },
    { 4, { 0xc5, 0x1c, 0x58, 0xcb }, "vaddps ymm9, ymm12, ymm3" },
    { 4, { 0xc5, 0xed, 0x5c, 0xcb }, "vsubpd ymm1, ymm2, ymm3" },
    { 4, { 0xc5, 0x1c, 0x5c, 0xcb }, "vsubps ymm9, ymm12, ymm3" },
    { 4, { 0xc5, 0xed, 0x59, 0xcb }, "vmulpd ymm1, ymm2, ymm3" },
    { 4, { 0xc5, 0x1c, 0x59, 0xcb }, "vmulps ymm9, ymm12, ymm3" },
    { 4, { 0xc5, 0xed, 0x5e, 0xcb }, "vdivpd ymm1, ymm2, ymm3" },
    { 4, { 0xc5, 0x1c, 0x5e, 0xcb }, "vdivps ymm9, ymm12, ymm3" },
    { 4, { 0xc5, 0xed, 0x5d, 0xcb }, "vminpd ymm1, ymm2, ymm3" },
    { 4, { 0xc5, 0x1c, 0x5d, 0xcb }, "vminps ymm9, ymm12, ymm3" },
    { 4, { 0xc5, 0xed, 0x5f, 0xcb }, "vmaxpd ymm1, ymm2, ymm3" },
    { 4, { 0xc5, 0x1c, 0x5f, 0xcb }, "vmaxps ymm9, ymm12, ymm3" },
    { 6, { 0x62, 0xe1, 0xf5, 0x28, 0x58, 0xc2 }, "vaddpd ymm16, ymm1, ymm2" },
    { 6, { 0x62, 0x91, 0x74, 0x20, 0x59, 0xdf }, "vmulps ymm3, ymm17, ymm31" },
    { 4, { 0xc5, 0xfd, 0x51, 0xdc }, "vsqrtpd ymm3, ymm4" },
    { 6, { 0x62, 0xe1, 0x7c, 0x28, 0x51, 0xe4 }, "vsqrtps ymm20, ymm4" },
    { 4, { 0xc5, 0xed, 0x54, 0xcb }, "vandpd ymm1, ymm2, ymm3" },
    { 4, { 0xc5, 0xec, 0x56, 0xcb }, "vorps ymm1, ymm2, ymm3" },
    { 6, { 0x62, 0xe1, 0xed, 0x28, 0x57, 0xd3 }, "vxorpd ymm18, ymm2, ymm3" },
    { 5, { 0xc4, 0xe2, 0xed, 0xb8, 0xcb }, "vfmadd231pd ymm1, ymm2, ymm3" },
    { 6, { 0x62, 0xb2, 0x1d, 0x28, 0xb8, 0xcb }, "vfmadd231ps ymm1, ymm12, ymm19" },
    { 5, { 0xc4, 0xe2, 0xed, 0xba, 0xcb }, "vfmsub231pd ymm1, ymm2, ymm3" },
    { 6, { 0x62, 0xb2, 0x1d, 0x28, 0xba, 0xcb }, "vfmsub231ps ymm1, ymm12, ymm19" },
    { 5, { 0xc4, 0xe2, 0xed, 0xbc, 0xcb }, "vfnmadd231pd ymm1, ymm2, ymm3" },
    { 6, { 0x62, 0xb2, 0x1d, 0x28, 0xbc, 0xcb }, "vfnmadd231ps ymm1, ymm12, ymm19" },
    { 5, { 0xc4, 0xe2, 0xed, 0xbe, 0xcb }, "vfnmsub231pd ymm1, ymm2, ymm3" },
    { 6, { 0x62, 0xb2, 0x1d, 0x28, 0xbe, 0xcb }, "vfnmsub231ps ymm1, ymm12, ymm19" },
    { 6, { 0x62, 0xf2, 0xed, 0x28, 0x2c, 0xcb }, "vscalefpd ymm1, ymm2, ymm3" },
    { 6, { 0x62, 0xf2, 0x6d, 0x28, 0x2c, 0xcb }, "vscalefps ymm1, ymm2, ymm3" },
    { 5, { 0xc5, 0xfd, 0x10, 0x7f, 0x20 }, "vmovupd ymm7, ymmword ptr [rdi + 32]" },
    { 7, { 0xc4, 0x01, 0x7c, 0x11, 0x64, 0x91, 0xc0 }, "vmovups ymmword ptr [r9 + 4*r10 - 64], ymm12" },
    { 8, { 0x62, 0xe1, 0x7c, 0x28, 0x10, 0x4c, 0x24, 0x7f }, "vmovups ymm17, ymmword ptr [rsp + 4064]" },
    { 11, { 0x62, 0xe1, 0xfd, 0x28, 0x11, 0x8c, 0x24, 0x00, 0x10, 0x00, 0x00 }, "vmovupd ymmword ptr [rsp + 4096], ymm17" },
    { 11, { 0x62, 0xe1, 0xfd, 0x28, 0x11, 0x8c, 0x24, 0x30, 0x00, 0x00, 0x00 }, "vmovupd ymmword ptr [rsp + 48], ymm17" },
    { 4, { 0xc5, 0xed, 0x58, 0x08 }, "vaddpd ymm1, ymm2, ymmword ptr [rax]" },
    { 6, { 0xc4, 0xe3, 0x7d, 0x09, 0xca, 0x09 }, "vroundpd ymm1, ymm2, 9" },
    { 6, { 0xc4, 0xe3, 0x7d, 0x08, 0xca, 0x0a }, "vroundps ymm1, ymm2, 10" },
    { 7, { 0x62, 0xe3, 0xfd, 0x28, 0x09, 0xc2, 0x08 }, "vrndscalepd ymm16, ymm2, 8" },
    { 7, { 0x62, 0xe3, 0x7d, 0x28, 0x08, 0xc2, 0x09 }, "vrndscaleps ymm16, ymm2, 9" },
    { 5, { 0xc5, 0xed, 0xc2, 0xcb, 0x03 }, "vcmpunordpd ymm1, ymm2, ymm3" },
    { 7, { 0x62, 0xb1, 0x6c, 0x28, 0xc2, 0xcb, 0x03 }, "vcmpunordps k1, ymm2, ymm19" },
    { 5, { 0xc4, 0xc2, 0x7d, 0x19, 0xe1 }, "vbroadcastsd ymm4, xmm9" },
    { 6, { 0x62, 0x42, 0xfd, 0x28, 0x19, 0xc1 }, "vbroadcastsd ymm24, xmm9" },
    { 6, { 0xc4, 0xe3, 0x6d, 0x0d, 0xcb, 0x02 }, "vblendpd ymm1, ymm2, ymm3, 2" },
    { 6, { 0xc4, 0xe3, 0x79, 0x05, 0xcb, 0x01 }, "vpermilpd xmm1, xmm3, 1" },
    { 7, { 0x62, 0xb3, 0xfd, 0x08, 0x05, 0xcf, 0x01 }, "vpermilpd xmm1, xmm23, 1" },
    { 6, { 0x62, 0xf2, 0xfd, 0x29, 0x19, 0xee }, "vbroadcastsd ymm5 {k1}, xmm6" },
    { 6, { 0x62, 0xf1, 0xcd, 0x29, 0x58, 0xef }, "vaddpd ymm5 {k1}, ymm6, ymm7" },
    { 5, { 0xc4, 0xc2, 0x7d, 0x18, 0xe1 }, "vbroadcastss ymm4, xmm9" },
    { 6, { 0x62, 0x42, 0x7d, 0x28, 0x18, 0xc1 }, "vbroadcastss ymm24, xmm9" },
    { 6, { 0xc4, 0xe3, 0x6d, 0x0c, 0xcb, 0x05 }, "vblendps ymm1, ymm2, ymm3, 5" },
    { 6, { 0xc4, 0xe3, 0x79, 0x04, 0xcb, 0x01 }, "vpermilps xmm1, xmm3, 1" },
    { 7, { 0x62, 0xb3, 0x7d, 0x08, 0x04, 0xcf, 0x01 }, "vpermilps xmm1, xmm23, 1" },
    { 6, { 0x62, 0xf2, 0x7d, 0x29, 0x18, 0xee }, "vbroadcastss ymm5 {k1}, xmm6" },
    { 6, { 0x62, 0xf1, 0x4c, 0x29, 0x58, 0xef }, "vaddps ymm5 {k1}, ymm6, ymm7" },
    { 6, { 0xc4, 0xe3, 0x7d, 0x19, 0xdc, 0x01 }, "vextractf128 xmm4, ymm3, 1" },
    { 7, { 0x62, 0xe3, 0xfd, 0x28, 0x19, 0xdc, 0x01 }, "vextractf64x2 xmm4, ymm19, 1" },
    { 7, { 0x62, 0xb3, 0x7d, 0x28, 0x19, 0xdc, 0x01 }, "vextractf32x4 xmm20, ymm3, 1" },
    { 4, { 0xc5, 0xe9, 0x14, 0xcb }, "vunpcklpd xmm1, xmm2, xmm3" },
    { 5, { 0xc4, 0x41, 0x19, 0x14, 0xcb }, "vunpcklpd xmm9, xmm12, xmm11" },
    { 6, { 0x62, 0x81, 0xed, 0x08, 0x14, 0xce }, "vunpcklpd xmm17, xmm2, xmm30" },
    { 4, { 0xc5, 0xe8, 0x14, 0xcb }, "vunpcklps xmm1, xmm2, xmm3" },
    { 6, { 0x62, 0xf1, 0x34, 0x00, 0x14, 0xe6 }, "vunpcklps xmm4, xmm25, xmm6" },
    { 6, { 0xc4, 0xe3, 0x6d, 0x18, 0xcb, 0x01 }, "vinsertf128 ymm1, ymm2, xmm3, 1" },
    { 6, { 0xc4, 0x43, 0x1d, 0x18, 0xcb, 0x01 }, "vinsertf128 ymm9, ymm12, xmm11, 1" },
    { 7, { 0x62, 0xe3, 0xed, 0x28, 0x18, 0xcb, 0x01 }, "vinsertf64x2 ymm17, ymm2, xmm3, 1" },
    { 7, { 0x62, 0xf3, 0xed, 0x48, 0x18, 0xcb, 0x03 }, "vinsertf64x2 zmm1, zmm2, xmm3, 3" },
    { 7, { 0x62, 0xa3, 0xd5, 0x40, 0x18, 0xe6, 0x02 }, "vinsertf64x2 zmm20, zmm21, xmm22, 2" },
    { 5, { 0xc5, 0xf5, 0x73, 0xf1, 0x3f }, "vpsllq ymm1, ymm1, 63" },
    { 7, { 0x62, 0xb1, 0x55, 0x20, 0x72, 0xd5, 0x01 }, "vpsrld ymm21, ymm21, 1" },
    { 4, { 0xc5, 0xfc, 0x28, 0xca }, "vmovaps ymm1, ymm2" },
    { 4, { 0xc5, 0x7c, 0x29, 0xe4 }, "vmovaps ymm4, ymm12" },
    { 6, { 0x62, 0x11, 0x7c, 0x28, 0x28, 0xc0 }, "vmovaps ymm8, ymm24" },
    { 4, { 0xc5, 0xe5, 0x76, 0xdb }, "vpcmpeqd ymm3, ymm3, ymm3" },
    { 7, { 0x62, 0xa3, 0x7d, 0x20, 0x25, 0xc0, 0xff }, "vpternlogd ymm16, ymm16, ymm16, 255" },
    { 3, { 0xc5, 0xf8, 0x77 }, "vzeroupper" },
    { 5, { 0xc5, 0xed, 0xc2, 0xcb, 0x11 }, "vcmplt_oqpd ymm1, ymm2, ymm3" },
    { 5, { 0xc5, 0x1c, 0xc2, 0xcb, 0x12 }, "vcmple_oqps ymm9, ymm12, ymm3" },
    { 7, { 0x62, 0xf1, 0xed, 0x20, 0xc2, 0xcb, 0x12 }, "vcmple_oqpd k1, ymm18, ymm3" },
    { 6, { 0xc4, 0xe3, 0x6d, 0x4b, 0xcb, 0x40 }, "vblendvpd ymm1, ymm2, ymm3, ymm4" },
    { 6, { 0xc4, 0x43, 0x6d, 0x4a, 0xcd, 0xf0 }, "vblendvps ymm9, ymm2, ymm13, ymm15" },
    { 7, { 0x62, 0xf3, 0x6d, 0x28, 0x25, 0xcb, 0xca }, "vpternlogd ymm1, ymm2, ymm3, 202" },
    { 7, { 0x62, 0xc3, 0x0d, 0x20, 0x25, 0xc9, 0xca }, "vpternlogd ymm17, ymm30, ymm9, 202" },
    { 6, { 0x62, 0xe2, 0xfe, 0x28, 0x38, 0xd9 }, "vpmovm2q ymm19, k1" },
    { 6, { 0x62, 0xf2, 0x7e, 0x28, 0x38, 0xd9 }, "vpmovm2d ymm3, k1" },
    { 6, { 0x62, 0xf1, 0xed, 0x48, 0x58, 0xcb }, "vaddpd zmm1, zmm2, zmm3" },
    { 6, { 0x62, 0x81, 0x6c, 0x48, 0x59, 0xce }, "vmulps zmm17, zmm2, zmm30" },
    { 6, { 0x62, 0xf1, 0xed, 0x48, 0x57, 0xcb }, "vxorpd zmm1, zmm2, zmm3" },
    { 6, { 0x62, 0xf1, 0x6c, 0x48, 0x54, 0xcb }, "vandps zmm1, zmm2, zmm3" },
    { 6, { 0x62, 0xf1, 0xfd, 0x48, 0x51, 0xdc }, "vsqrtpd zmm3, zmm4" },
    { 6, { 0x62, 0xf2, 0xed, 0x48, 0xb8, 0xcb }, "vfmadd231pd zmm1, zmm2, zmm3" },
    { 6, { 0x62, 0xb2, 0x1d, 0x48, 0xbe, 0xcb }, "vfnmsub231ps zmm1, zmm12, zmm19" },
    { 6, { 0x62, 0xf2, 0xed, 0x48, 0x2c, 0xcb }, "vscalefpd zmm1, zmm2, zmm3" },
    { 7, { 0x62, 0xf1, 0xfd, 0x48, 0x10, 0x7f, 0x01 }, "vmovupd zmm7, zmmword ptr [rdi + 64]" },
    { 8, { 0x62, 0xe1, 0x7c, 0x48, 0x11, 0x4c, 0x24, 0x7f }, "vmovups zmmword ptr [rsp + 8128], zmm17" },
    { 11, { 0x62, 0xf1, 0xfd, 0x48, 0x11, 0x9c, 0x24, 0x00, 0x20, 0x00, 0x00 }, "vmovupd zmmword ptr [rsp + 8192], zmm3" },
    { 11, { 0x62, 0xf1, 0xfd, 0x48, 0x10, 0x9c, 0x24, 0x20, 0x00, 0x00, 0x00 }, "vmovupd zmm3, zmmword ptr [rsp + 32]" },
    { 7, { 0x62, 0xf3, 0xfd, 0x48, 0x09, 0xca, 0x09 }, "vrndscalepd zmm1, zmm2, 9" },
    { 7, { 0x62, 0xe3, 0x7d, 0x48, 0x08, 0xc2, 0x08 }, "vrndscaleps zmm16, zmm2, 8" },
    { 7, { 0x62, 0xf1, 0xed, 0x48, 0xc2, 0xcb, 0x11 }, "vcmplt_oqpd k1, zmm2, zmm3" },
    { 7, { 0x62, 0xb1, 0x6c, 0x48, 0xc2, 0xcb, 0x00 }, "vcmpeqps k1, zmm2, zmm19" },
    { 7, { 0x62, 0xf3, 0x6d, 0x48, 0x25, 0xcb, 0xca }, "vpternlogd zmm1, zmm2, zmm3, 202" },
    { 6, { 0x62, 0xd2, 0xfd, 0x48, 0x19, 0xe1 }, "vbroadcastsd zmm4, xmm9" },
    { 6, { 0x62, 0xd2, 0x7d, 0x48, 0x18, 0xe1 }, "vbroadcastss zmm4, xmm9" },
    { 6, { 0x62, 0xf2, 0xfd, 0x49, 0x19, 0xee }, "vbroadcastsd zmm5 {k1}, xmm6" },
    { 6, { 0x62, 0xf1, 0x4c, 0x49, 0x58, 0xef }, "vaddps zmm5 {k1}, zmm6, zmm7" },
    { 7, { 0x62, 0xf3, 0xfd, 0x48, 0x19, 0xdc, 0x03 }, "vextractf64x2 xmm4, zmm3, 3" },
    { 7, { 0x62, 0xe3, 0x7d, 0x48, 0x19, 0xdc, 0x02 }, "vextractf32x4 xmm4, zmm19, 2" },
    { 6, { 0xc4, 0xe3, 0x79, 0x05, 0xcb, 0x01 }, "vpermilpd xmm1, xmm3, 1" },
    { 7, { 0x62, 0xf1, 0xf5, 0x48, 0x73, 0xf1, 0x3f }, "vpsllq zmm1, zmm1, 63" },
    { 7, { 0x62, 0xb1, 0x55, 0x40, 0x72, 0xd5, 0x01 }, "vpsrld zmm21, zmm21, 1" },
    { 6, { 0x62, 0xd1, 0x7c, 0x48, 0x28, 0xe4 }, "vmovaps zmm4, zmm12" },
    { 7, { 0x62, 0xa3, 0x7d, 0x40, 0x25, 0xc0, 0xff }, "vpternlogd zmm16, zmm16, zmm16, 255" },
    { 6, { 0x62, 0xf2, 0xfe, 0x48, 0x38, 0xd9 }, "vpmovm2q zmm3, k1" },
    { 6, { 0x62, 0xe2, 0x7e, 0x48, 0x38, 0xd9 }, "vpmovm2d zmm19, k1" },
    { 5, { 0xc4, 0xe2, 0x7d, 0x17, 0xca }, "vptest ymm1, ymm2" },
    { 5, { 0xc4, 0x42, 0x7d, 0x17, 0xce }, "vptest ymm9, ymm14" },
    { 6, { 0x62, 0xf2, 0xed, 0x28, 0x27, 0xca }, "vptestmq k1, ymm2, ymm2" },
    { 6, { 0x62, 0xb2, 0x65, 0x20, 0x27, 0xcb }, "vptestmd k1, ymm19, ymm19" },
    { 6, { 0x62, 0x92, 0x8e, 0x20, 0x27, 0xce }, "vptestnmq k1, ymm30, ymm30" },
    { 6, { 0x62, 0xf2, 0x66, 0x28, 0x27, 0xcb }, "vptestnmd k1, ymm3, ymm3" },
    { 6, { 0x62, 0xb2, 0xf5, 0x40, 0x27, 0xc9 }, "vptestmq k1, zmm17, zmm17" },
    { 6, { 0x62, 0xf2, 0x6e, 0x48, 0x27, 0xca }, "vptestnmd k1, zmm2, zmm2" },
    { 4, { 0xc5, 0xf8, 0x98, 0xc9 }, "kortestw k1, k1" },
    { 4, { 0xc5, 0xed, 0xfe, 0xcb }, "vpaddd ymm1, ymm2, ymm3" },
    { 5, { 0xc4, 0x41, 0x1d, 0xfe, 0xcb }, "vpaddd ymm9, ymm12, ymm11" },
    { 6, { 0x62, 0x81, 0x6d, 0x28, 0xfe, 0xce }, "vpaddd ymm17, ymm2, ymm30" },
    { 6, { 0x62, 0xf1, 0x6d, 0x48, 0xfe, 0xcb }, "vpaddd zmm1, zmm2, zmm3" },
    { 5, { 0xc4, 0xc1, 0x6d, 0xfa, 0xcd }, "vpsubd ymm1, ymm2, ymm13" },
    { 6, { 0x62, 0x61, 0x6d, 0x48, 0xfa, 0xc3 }, "vpsubd zmm24, zmm2, zmm3" },
    { 5, { 0xc4, 0xe2, 0x6d, 0x40, 0xcb }, "vpmulld ymm1, ymm2, ymm3" },
    { 6, { 0x62, 0xf2, 0x6d, 0x20, 0x40, 0xcb }, "vpmulld ymm1, ymm18, ymm3" },
    { 6, { 0x62, 0x52, 0x35, 0x48, 0x40, 0xc2 }, "vpmulld zmm8, zmm9, zmm10" },
    { 5, { 0xc4, 0xe2, 0x55, 0x3b, 0xe6 }, "vpminud ymm4, ymm5, ymm6" },
    { 6, { 0x62, 0x92, 0x55, 0x48, 0x3b, 0xe2 }, "vpminud zmm4, zmm5, zmm26" },
    { 5, { 0xc4, 0x62, 0x55, 0x3f, 0xf6 }, "vpmaxud ymm14, ymm5, ymm6" },
    { 6, { 0x62, 0xf2, 0x35, 0x20, 0x3f, 0xe6 }, "vpmaxud ymm4, ymm25, ymm6" },
    { 4, { 0xc5, 0xd5, 0x76, 0xe6 }, "vpcmpeqd ymm4, ymm5, ymm6" },
    { 4, { 0xc5, 0xed, 0xf2, 0xcb }, "vpslld ymm1, ymm2, xmm3" },
    { 6, { 0x62, 0xb1, 0x6d, 0x28, 0xf2, 0xcb }, "vpslld ymm1, ymm2, xmm19" },
    { 6, { 0x62, 0xf1, 0x6d, 0x48, 0xf2, 0xcb }, "vpslld zmm1, zmm2, xmm3" },
    { 5, { 0xc4, 0xc1, 0x1d, 0xd2, 0xcd }, "vpsrld ymm1, ymm12, xmm13" },
    { 6, { 0x62, 0xe1, 0x6d, 0x48, 0xd2, 0xeb }, "vpsrld zmm21, zmm2, xmm3" },
    { 5, { 0xc5, 0xf5, 0x72, 0xf2, 0x1f }, "vpslld ymm1, ymm2, 31" },
    { 7, { 0x62, 0xb1, 0x25, 0x28, 0x72, 0xf6, 0x07 }, "vpslld ymm11, ymm22, 7" },
    { 7, { 0x62, 0xf1, 0x75, 0x48, 0x72, 0xf2, 0x01 }, "vpslld zmm1, zmm2, 1" },
    { 6, { 0xc4, 0xc1, 0x2d, 0x72, 0xd4, 0x14 }, "vpsrld ymm10, ymm12, 20" },
    { 7, { 0x62, 0x91, 0x75, 0x48, 0x72, 0xd7, 0x01 }, "vpsrld zmm1, zmm31, 1" },
    { 7, { 0x62, 0xf1, 0x75, 0x28, 0x72, 0xca, 0x10 }, "vprold ymm1, ymm2, 16" },
    { 7, { 0x62, 0xd1, 0x65, 0x40, 0x72, 0xcc, 0x1f }, "vprold zmm19, zmm12, 31" },
    { 6, { 0x62, 0xf2, 0x6d, 0x28, 0x15, 0xcb }, "vprolvd ymm1, ymm2, ymm3" },
    { 6, { 0x62, 0xf2, 0x4d, 0x40, 0x15, 0xcb }, "vprolvd zmm1, zmm22, zmm3" },
    { 6, { 0x62, 0x72, 0x6d, 0x28, 0x14, 0xdb }, "vprorvd ymm11, ymm2, ymm3" },
    { 6, { 0x62, 0xb2, 0x6d, 0x48, 0x14, 0xcf }, "vprorvd zmm1, zmm2, zmm23" },
    { 7, { 0x62, 0xf3, 0x6d, 0x28, 0x1e, 0xcb, 0x00 }, "vpcmpequd k1, ymm2, ymm3" },
    { 7, { 0x62, 0xf3, 0x4d, 0x20, 0x1e, 0xcb, 0x01 }, "vpcmpltud k1, ymm22, ymm3" },
    { 7, { 0x62, 0xf3, 0x6d, 0x48, 0x1e, 0xcb, 0x02 }, "vpcmpleud k1, zmm2, zmm3" },
    { 7, { 0x62, 0xd3, 0x6d, 0x48, 0x1e, 0xcd, 0x04 }, "vpcmpnequd k1, zmm2, zmm13" },
    { 4, { 0xc5, 0xed, 0xf4, 0xcb }, "vpmuludq ymm1, ymm2, ymm3" },
    { 5, { 0xc4, 0x41, 0x1d, 0xf4, 0xcb }, "vpmuludq ymm9, ymm12, ymm11" },
    { 6, { 0x62, 0xe1, 0xed, 0x28, 0xf4, 0xcb }, "vpmuludq ymm17, ymm2, ymm3" },
    { 6, { 0x62, 0xf1, 0xcd, 0x40, 0xf4, 0xcb }, "vpmuludq zmm1, zmm22, zmm3" },
    { 6, { 0x62, 0xf1, 0xfe, 0x08, 0x7a, 0xca }, "vcvtuqq2pd xmm1, xmm2" },
    { 6, { 0x62, 0x81, 0xfe, 0x08, 0x7a, 0xce }, "vcvtuqq2pd xmm17, xmm30" },
    { 6, { 0x62, 0x31, 0xfd, 0x08, 0x78, 0xca }, "vcvttpd2uqq xmm9, xmm18" },
    { 6, { 0x62, 0xf1, 0xfe, 0x28, 0x7a, 0xca }, "vcvtuqq2pd ymm1, ymm2" },
    { 6, { 0x62, 0xc1, 0xfe, 0x28, 0x7a, 0xe3 }, "vcvtuqq2pd ymm20, ymm11" },
    { 6, { 0x62, 0x11, 0xfd, 0x28, 0x78, 0xcf }, "vcvttpd2uqq ymm9, ymm31" },
    { 6, { 0x62, 0x11, 0xfe, 0x48, 0x7a, 0xc6 }, "vcvtuqq2pd zmm8, zmm30" },
    { 6, { 0x62, 0xe1, 0xfd, 0x48, 0x78, 0xcb }, "vcvttpd2uqq zmm17, zmm3" },
    { 6, { 0x62, 0xf2, 0xed, 0x28, 0xb4, 0xcb }, "vpmadd52luq ymm1, ymm2, ymm3" },
    { 6, { 0x62, 0x52, 0x9d, 0x28, 0xb5, 0xcb }, "vpmadd52huq ymm9, ymm12, ymm11" },
    { 6, { 0x62, 0x12, 0xed, 0x40, 0xb4, 0xc6 }, "vpmadd52luq zmm8, zmm18, zmm30" },
    { 6, { 0x62, 0xe2, 0xcd, 0x40, 0xb5, 0xcb }, "vpmadd52huq zmm17, zmm22, zmm3" },
    { 6, { 0x62, 0xf2, 0xcd, 0x41, 0xb4, 0xcb }, "vpmadd52luq zmm1 {k1}, zmm22, zmm3" },
    { 6, { 0x62, 0x52, 0xed, 0x29, 0xb5, 0xcd }, "vpmadd52huq ymm9 {k1}, ymm2, ymm13" },
    { 4, { 0xc5, 0xfe, 0x16, 0xca }, "vmovshdup ymm1, ymm2" },
    { 6, { 0x62, 0xb1, 0x7e, 0x28, 0x16, 0xca }, "vmovshdup ymm1, ymm18" },
    { 6, { 0x62, 0x61, 0x7e, 0x48, 0x16, 0xfa }, "vmovshdup zmm31, zmm2" },
    { 5, { 0xc4, 0x41, 0x7e, 0x12, 0xd4 }, "vmovsldup ymm10, ymm12" },
    { 6, { 0x62, 0xf1, 0x7e, 0x48, 0x12, 0xca }, "vmovsldup zmm1, zmm2" },
    { 7, { 0x62, 0xf3, 0x6d, 0x48, 0x25, 0xcb, 0xe2 }, "vpternlogd zmm1, zmm2, zmm3, 226" },
    { 5, { 0xc5, 0xf5, 0x72, 0xe2, 0x1f }, "vpsrad ymm1, ymm2, 31" },
    { 7, { 0x62, 0xf1, 0x55, 0x20, 0x72, 0xe2, 0x07 }, "vpsrad ymm21, ymm2, 7" },
    { 7, { 0x62, 0xd1, 0x25, 0x48, 0x72, 0xe4, 0x1f }, "vpsrad zmm11, zmm12, 31" },
    { 7, { 0x62, 0xf3, 0x6d, 0x48, 0x25, 0xcb, 0xd4 }, "vpternlogd zmm1, zmm2, zmm3, 212" },
    { 7, { 0x62, 0xe3, 0x6d, 0x28, 0x25, 0xcb, 0x8e }, "vpternlogd ymm17, ymm2, ymm3, 142" },
    { 4, { 0xc5, 0xed, 0xd4, 0xcb }, "vpaddq ymm1, ymm2, ymm3" },
    { 5, { 0xc4, 0x41, 0x1d, 0xd4, 0xcb }, "vpaddq ymm9, ymm12, ymm11" },
    { 6, { 0x62, 0xe1, 0xed, 0x28, 0xd4, 0xcb }, "vpaddq ymm17, ymm2, ymm3" },
    { 6, { 0x62, 0xf1, 0xcd, 0x40, 0xd4, 0xcb }, "vpaddq zmm1, zmm22, zmm3" },
    { 5, { 0xc5, 0xf5, 0x73, 0xd2, 0x20 }, "vpsrlq ymm1, ymm2, 32" },
    { 7, { 0x62, 0xf1, 0xd5, 0x20, 0x73, 0xd2, 0x07 }, "vpsrlq ymm21, ymm2, 7" },
    { 7, { 0x62, 0xd1, 0xa5, 0x48, 0x73, 0xd4, 0x1d }, "vpsrlq zmm11, zmm12, 29" },
    { 4, { 0xc5, 0xed, 0xfb, 0xcb }, "vpsubq ymm1, ymm2, ymm3" },
    { 6, { 0x62, 0xf1, 0xcd, 0x40, 0xfb, 0xcb }, "vpsubq zmm1, zmm22, zmm3" },
    { 4, { 0xc5, 0xed, 0xf3, 0xcb }, "vpsllq ymm1, ymm2, xmm3" },
    { 6, { 0x62, 0xb1, 0xed, 0x48, 0xf3, 0xcb }, "vpsllq zmm1, zmm2, xmm19" },
    { 5, { 0xc4, 0x41, 0x1d, 0xd3, 0xcb }, "vpsrlq ymm9, ymm12, xmm11" },
    { 7, { 0x62, 0xf1, 0xf5, 0x48, 0x73, 0xf2, 0x3f }, "vpsllq zmm1, zmm2, 63" },
    { 6, { 0x62, 0xf2, 0xd5, 0x28, 0x3b, 0xe6 }, "vpminuq ymm4, ymm5, ymm6" },
    { 6, { 0x62, 0x92, 0xd5, 0x48, 0x3b, 0xe2 }, "vpminuq zmm4, zmm5, zmm26" },
    { 6, { 0x62, 0xe2, 0xd5, 0x28, 0x3f, 0xe6 }, "vpmaxuq ymm20, ymm5, ymm6" },
    { 5, { 0xc4, 0xe2, 0x55, 0x29, 0xe6 }, "vpcmpeqq ymm4, ymm5, ymm6" },
    { 5, { 0xc4, 0x42, 0x1d, 0x29, 0xcb }, "vpcmpeqq ymm9, ymm12, ymm11" },
    { 5, { 0xc4, 0xe2, 0x55, 0x37, 0xe6 }, "vpcmpgtq ymm4, ymm5, ymm6" },
    { 5, { 0xc4, 0x42, 0x1d, 0x37, 0xcb }, "vpcmpgtq ymm9, ymm12, ymm11" },
    { 7, { 0x62, 0xf1, 0xf5, 0x28, 0x72, 0xe2, 0x3f }, "vpsraq ymm1, ymm2, 63" },
    { 7, { 0x62, 0xd1, 0xe5, 0x40, 0x72, 0xe4, 0x3f }, "vpsraq zmm19, zmm12, 63" },
    { 7, { 0x62, 0xf1, 0xf5, 0x28, 0x72, 0xca, 0x20 }, "vprolq ymm1, ymm2, 32" },
    { 7, { 0x62, 0xd1, 0xe5, 0x40, 0x72, 0xcc, 0x3f }, "vprolq zmm19, zmm12, 63" },
    { 6, { 0x62, 0xf2, 0xed, 0x28, 0x15, 0xcb }, "vprolvq ymm1, ymm2, ymm3" },
    { 6, { 0x62, 0xb2, 0xed, 0x48, 0x14, 0xcb }, "vprorvq zmm1, zmm2, zmm19" },
    { 7, { 0x62, 0xf3, 0xed, 0x28, 0x1e, 0xcb, 0x00 }, "vpcmpequq k1, ymm2, ymm3" },
    { 7, { 0x62, 0xf3, 0xed, 0x48, 0x1e, 0xcb, 0x01 }, "vpcmpltuq k1, zmm2, zmm3" },
    { 6, { 0x62, 0xf1, 0xed, 0x29, 0xfb, 0xcb }, "vpsubq ymm1 {k1}, ymm2, ymm3" },
    { 6, { 0x62, 0xf1, 0xed, 0x49, 0xd4, 0xcb }, "vpaddq zmm1 {k1}, zmm2, zmm3" },
    { 6, { 0x62, 0xf2, 0xed, 0x29, 0x3b, 0xcb }, "vpminuq ymm1 {k1}, ymm2, ymm3" },
    { 6, { 0xc4, 0xe3, 0xfd, 0x01, 0xca, 0x4e }, "vpermpd ymm1, ymm2, 78" },
    { 7, { 0x62, 0xc3, 0xfd, 0x28, 0x01, 0xec, 0x39 }, "vpermpd ymm21, ymm12, 57" },
    { 7, { 0x62, 0xb3, 0xfd, 0x48, 0x01, 0xce, 0x4e }, "vpermpd zmm1, zmm22, 78" },
    { 6, { 0xc4, 0xe3, 0x7d, 0x04, 0xca, 0xb1 }, "vpermilps ymm1, ymm2, 177" },
    { 6, { 0xc4, 0x43, 0x7d, 0x04, 0xcc, 0x4e }, "vpermilps ymm9, ymm12, 78" },
    { 7, { 0x62, 0xb3, 0x7d, 0x28, 0x04, 0xca, 0xb1 }, "vpermilps ymm1, ymm18, 177" },
    { 7, { 0x62, 0xf3, 0x7d, 0x48, 0x04, 0xca, 0x4e }, "vpermilps zmm1, zmm2, 78" },
    { 6, { 0xc4, 0xe3, 0x7d, 0x05, 0xca, 0x05 }, "vpermilpd ymm1, ymm2, 5" },
    { 7, { 0x62, 0x73, 0xfd, 0x48, 0x05, 0xda, 0x55 }, "vpermilpd zmm11, zmm2, 85" },
    { 7, { 0x62, 0xf3, 0x6d, 0x28, 0x03, 0xcb, 0x03 }, "valignd ymm1, ymm2, ymm3, 3" },
    { 7, { 0x62, 0xf3, 0x4d, 0x40, 0x03, 0xcb, 0x0f }, "valignd zmm1, zmm22, zmm3, 15" },
    { 7, { 0x62, 0xf3, 0xed, 0x28, 0x03, 0xcb, 0x01 }, "valignq ymm1, ymm2, ymm3, 1" },
    { 7, { 0x62, 0xe3, 0xed, 0x48, 0x03, 0xcb, 0x07 }, "valignq zmm17, zmm2, zmm3, 7" },
    { 6, { 0xc4, 0xe3, 0x6d, 0x0f, 0xcb, 0x04 }, "vpalignr ymm1, ymm2, ymm3, 4" },
    { 6, { 0xc4, 0x43, 0x1d, 0x0f, 0xcb, 0x0c }, "vpalignr ymm9, ymm12, ymm11, 12" },
    /* moves under a mask */
    { 6, { 0x62, 0xf1, 0x7c, 0xa9, 0x10, 0x1f }, "vmovups ymm3 {k1} {z}, ymmword ptr [rdi]" },
    { 8, { 0x62, 0xe1, 0xfd, 0xa9, 0x10, 0x64, 0xc8, 0x02 }, "vmovupd ymm20 {k1} {z}, ymmword ptr [rax + 8*rcx + 64]" },
    { 8, { 0x62, 0xb1, 0x7c, 0xc9, 0x10, 0x5c, 0x8f, 0xfe }, "vmovups zmm3 {k1} {z}, zmmword ptr [rdi + 4*r9 - 128]" },
    { 11, { 0x62, 0x41, 0xfd, 0xc9, 0x10, 0xbc, 0x24, 0x08, 0x00, 0x00, 0x00 }, "vmovupd zmm31 {k1} {z}, zmmword ptr [r12 + 8]" },
    { 7, { 0x62, 0xf1, 0x7c, 0x29, 0x11, 0x5e, 0x01 }, "vmovups ymmword ptr [rsi + 32] {k1}, ymm3" },
    { 7, { 0x62, 0xa1, 0xfd, 0x29, 0x11, 0x0c, 0xde }, "vmovupd ymmword ptr [rsi + 8*r11] {k1}, ymm17" },
    { 8, { 0x62, 0x51, 0x7c, 0x49, 0x11, 0x4c, 0x95, 0x00 }, "vmovups zmmword ptr [r13 + 4*rdx] {k1}, zmm9" },
    { 8, { 0x62, 0xf1, 0xfd, 0x49, 0x11, 0x54, 0x24, 0x08 }, "vmovupd zmmword ptr [rsp + 512] {k1}, zmm2" },
    { 6, { 0x62, 0xf1, 0x7c, 0x49, 0x10, 0xee }, "vmovups zmm5 {k1}, zmm6" },
    { 6, { 0x62, 0xc1, 0xfd, 0x29, 0x10, 0xe6 }, "vmovupd ymm20 {k1}, ymm14" },
    { 6, { 0x62, 0x91, 0xfd, 0x49, 0x10, 0xde }, "vmovupd zmm3 {k1}, zmm30" },
    { 6, { 0x62, 0xd1, 0x7c, 0x29, 0x10, 0xc9 }, "vmovups ymm1 {k1}, ymm9" },
    { 6, { 0x62, 0xf1, 0xed, 0x49, 0x5c, 0xcb }, "vsubpd zmm1 {k1}, zmm2, zmm3" },
    { 6, { 0x62, 0xf1, 0x4c, 0x21, 0x59, 0xcb }, "vmulps ymm1 {k1}, ymm22, ymm3" },
    { 6, { 0x62, 0xf1, 0x6c, 0x49, 0x5e, 0xcb }, "vdivps zmm1 {k1}, zmm2, zmm3" },
    { 6, { 0x62, 0xe1, 0xed, 0x29, 0x5d, 0xcb }, "vminpd ymm17 {k1}, ymm2, ymm3" },
    { 6, { 0x62, 0xf1, 0x6c, 0x49, 0x5f, 0xcb }, "vmaxps zmm1 {k1}, zmm2, zmm3" },
    { 6, { 0x62, 0xf1, 0xed, 0x49, 0x54, 0xcb }, "vandpd zmm1 {k1}, zmm2, zmm3" },
    { 6, { 0x62, 0xf1, 0x6c, 0x29, 0x56, 0xcb }, "vorps ymm1 {k1}, ymm2, ymm3" },
    { 6, { 0x62, 0x91, 0x6c, 0x49, 0x57, 0xce }, "vxorps zmm1 {k1}, zmm2, zmm30" },
    { 6, { 0x62, 0xf2, 0x6d, 0x49, 0xb8, 0xcb }, "vfmadd231ps zmm1 {k1}, zmm2, zmm3" },
    { 6, { 0x62, 0xf2, 0xed, 0x29, 0xba, 0xcb }, "vfmsub231pd ymm1 {k1}, ymm2, ymm3" },
    { 6, { 0x62, 0x52, 0xed, 0x49, 0xbc, 0xcd }, "vfnmadd231pd zmm9 {k1}, zmm2, zmm13" },
    { 6, { 0x62, 0xf2, 0x6d, 0x29, 0xbe, 0xcb }, "vfnmsub231ps ymm1 {k1}, ymm2, ymm3" },
    { 6, { 0x62, 0xf1, 0x6d, 0x29, 0xfe, 0xcb }, "vpaddd ymm1 {k1}, ymm2, ymm3" },
    { 6, { 0x62, 0xf1, 0x6d, 0x49, 0xfa, 0xcb }, "vpsubd zmm1 {k1}, zmm2, zmm3" },
    { 6, { 0x62, 0xf2, 0x4d, 0x41, 0x40, 0xcb }, "vpmulld zmm1 {k1}, zmm22, zmm3" },
    { 6, { 0x62, 0xf2, 0xed, 0x20, 0x40, 0xcb }, "vpmullq ymm1, ymm18, ymm3" },
    { 6, { 0x62, 0x52, 0xb5, 0x48, 0x40, 0xc2 }, "vpmullq zmm8, zmm9, zmm10" },
    { 6, { 0x62, 0xf2, 0xcd, 0x41, 0x40, 0xcb }, "vpmullq zmm1 {k1}, zmm22, zmm3" },
    { 6, { 0x62, 0xf2, 0x6d, 0x29, 0x3b, 0xcb }, "vpminud ymm1 {k1}, ymm2, ymm3" },
    { 6, { 0x62, 0x62, 0x6d, 0x49, 0x3f, 0xfb }, "vpmaxud zmm31 {k1}, zmm2, zmm3" },
    { 6, { 0xc4, 0xe2, 0x7d, 0x33, 0x4f, 0x10 }, "vpmovzxwd ymm1, xmmword ptr [rdi + 16]" },
    { 7, { 0xc4, 0x42, 0x7d, 0x31, 0x4c, 0x0c, 0x08 }, "vpmovzxbd ymm9, qword ptr [r12 + rcx + 8]" },
    { 8, { 0x62, 0xe2, 0x7d, 0x28, 0x33, 0x4c, 0x4f, 0x01 }, "vpmovzxwd ymm17, xmmword ptr [rdi + 2*rcx + 16]" },
    { 10, { 0x62, 0xe2, 0x7d, 0x28, 0x31, 0xae, 0x04, 0x00, 0x00, 0x00 }, "vpmovzxbd ymm21, qword ptr [rsi + 4]" },
    { 7, { 0x62, 0xf2, 0x7d, 0x48, 0x33, 0x58, 0xfe }, "vpmovzxwd zmm3, ymmword ptr [rax - 64]" },
    { 8, { 0x62, 0x02, 0x7d, 0x48, 0x31, 0x74, 0x0d, 0x03 }, "vpmovzxbd zmm30, xmmword ptr [r13 + r9 + 48]" },
    { 7, { 0x62, 0xf2, 0x7e, 0x28, 0x33, 0x4f, 0x02 }, "vpmovdw xmmword ptr [rdi + 32], ymm1" },
    { 8, { 0x62, 0xe2, 0x7e, 0x28, 0x31, 0x54, 0x17, 0x01 }, "vpmovdb qword ptr [rdi + rdx + 8], ymm18" },
    { 11, { 0x62, 0x62, 0x7e, 0x48, 0x33, 0x8c, 0x24, 0x28, 0x00, 0x00, 0x00 }, "vpmovdw ymmword ptr [rsp + 40], zmm25" },
    { 7, { 0x62, 0xd2, 0x7e, 0x48, 0x31, 0x50, 0x7f }, "vpmovdb xmmword ptr [r8 + 2032], zmm2" },
    { 5, { 0xc4, 0xe2, 0x69, 0x2b, 0xcb }, "vpackusdw xmm1, xmm2, xmm3" },
    { 5, { 0xc4, 0x42, 0x19, 0x2b, 0xcb }, "vpackusdw xmm9, xmm12, xmm11" },
    { 4, { 0xc5, 0xe9, 0x67, 0xcb }, "vpackuswb xmm1, xmm2, xmm3" },
    { 5, { 0xc4, 0x41, 0x19, 0x67, 0xcb }, "vpackuswb xmm9, xmm12, xmm11" },
    { 5, { 0xc5, 0xf8, 0x11, 0x5e, 0x10 }, "vmovups xmmword ptr [rsi + 16], xmm3" },
    { 6, { 0xc4, 0x01, 0x78, 0x11, 0x24, 0x5a }, "vmovups xmmword ptr [r10 + 2*r11], xmm12" },
    { 7, { 0x62, 0xf2, 0x7d, 0xa9, 0x33, 0x5f, 0x01 }, "vpmovzxwd ymm3 {k1} {z}, xmmword ptr [rdi + 16]" },
    { 11, { 0x62, 0xe2, 0x7d, 0xc9, 0x31, 0xa4, 0x08, 0x18, 0x00, 0x00, 0x00 }, "vpmovzxbd zmm20 {k1} {z}, xmmword ptr [rax + rcx + 24]" },
    { 8, { 0x62, 0xa2, 0x7e, 0x29, 0x31, 0x4c, 0x1e, 0x01 }, "vpmovdb qword ptr [rsi + r11 + 8] {k1}, ymm17" },
    { 8, { 0x62, 0xf2, 0x7e, 0x49, 0x33, 0x54, 0x24, 0x01 }, "vpmovdw ymmword ptr [rsp + 32] {k1}, zmm2" },
};

static void
_x86_encode(uint8_t * out, unsigned * len)
{
    slong n = 0;
    unsigned k;
    uint8_t * s;

    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_ADD, X86_RBX, X86_RAX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_OR, X86_RCX, X86_R8);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_ADC, X86_R15, X86_RDX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_SBB, X86_R13, X86_R12);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_AND, X86_RBP, X86_RSP);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_SUB, X86_RDI, X86_RSI);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_XOR, X86_R9, X86_R14);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_CMP, X86_R11, X86_R10);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_TEST, X86_RAX, X86_RAX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_MOV, X86_R12, X86_RBX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_IMUL, X86_R11, X86_R12);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_BSR, X86_RAX, X86_RDI);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_BSF, X86_RSI, X86_RCX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_LZCNT, X86_R8, X86_R9);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_TZCNT, X86_RDX, X86_R14);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_POPCNT, X86_R15, X86_RBX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_ADCX, X86_RAX, X86_RBX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_ADOX, X86_R8, X86_R9);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_MOVZX8, X86_RAX, X86_RSI);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_MOVZX8, X86_R9, X86_RBX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_MOVZX8, X86_RDX, X86_R12);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_MOVQ_XR, 15, X86_RAX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_MOVQ_RX, 3, X86_R11);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_LOAD32, X86_RAX, x86_addr(X86_RBX, X86_NOREG, 0, 8));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_LOAD32, X86_R10, x86_addr(X86_R10, X86_NOREG, 0, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_MOVQ_XM, 15, x86_addr(X86_RSP, X86_NOREG, 0, 8));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_MOVQ_XM, 0, x86_addr(X86_RAX, X86_NOREG, 0, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_MOVQ_MX, 15, x86_addr(X86_RSP, X86_NOREG, 0, 8));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_MOVQ_MX, 3, x86_addr(X86_R12, X86_NOREG, 0, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_call(s, 16);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_LOAD, X86_RDX, x86_addr(X86_RAX, X86_NOREG, 0, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_MOV, X86_R9, x86_addr(X86_RAX, X86_NOREG, 0, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_LOAD, X86_RDI, x86_addr(X86_RBP, X86_NOREG, 0, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_MOV, X86_R14, x86_addr(X86_RBP, X86_NOREG, 0, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_LOAD, X86_R12, x86_addr(X86_R13, X86_NOREG, 0, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_MOV, X86_RBX, x86_addr(X86_R13, X86_NOREG, 0, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_LOAD, X86_RCX, x86_addr(X86_RSP, X86_NOREG, 0, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_MOV, X86_R8, x86_addr(X86_RSP, X86_NOREG, 0, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_LOAD, X86_RSI, x86_addr(X86_R12, X86_NOREG, 0, 8));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_MOV, X86_R13, x86_addr(X86_R12, X86_NOREG, 0, 8));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_LOAD, X86_R11, x86_addr(X86_RBX, X86_RCX, 3, 4096));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_MOV, X86_RDX, x86_addr(X86_RBX, X86_RCX, 3, 4096));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_LOAD, X86_RAX, x86_addr(X86_NOREG, X86_RCX, 3, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_MOV, X86_RDI, x86_addr(X86_NOREG, X86_RCX, 3, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_LOAD, X86_RBP, x86_addr(X86_RSP, X86_RBP, 2, -128));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_MOV, X86_R12, x86_addr(X86_RSP, X86_RBP, 2, -128));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_LOAD, X86_R10, x86_addr(X86_R13, X86_R12, 1, 127));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_MOV, X86_RCX, x86_addr(X86_R13, X86_R12, 1, 127));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_LOAD, X86_R15, x86_addr(X86_RDI, X86_NOREG, 0, -129));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_MOV, X86_RSI, x86_addr(X86_RDI, X86_NOREG, 0, -129));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_LOAD, X86_RSP, x86_addr(X86_NOREG, X86_NOREG, 0, 4096));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_MOV, X86_R11, x86_addr(X86_NOREG, X86_NOREG, 0, 4096));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_LOAD, X86_R9, x86_addr(X86_R8, X86_R15, 0, -8));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_MOV, X86_RAX, x86_addr(X86_R8, X86_R15, 0, -8));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_LEA, X86_R10, x86_addr(X86_RSI, X86_R9, 3, 16));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_ADD_RM, X86_RBX, x86_addr(X86_RSI, X86_R9, 3, 16));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_ADC, X86_R14, x86_addr(X86_RSI, X86_R9, 3, 16));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_m(s, X86_MUL, x86_addr(X86_RSI, X86_R9, 3, 16));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_OR_RM, X86_RCX, x86_addr(X86_RSI, X86_R9, 3, 16));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_ADC_RM, X86_R9, x86_addr(X86_RSI, X86_R9, 3, 16));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_SBB_RM, X86_RBX, x86_addr(X86_RSI, X86_R9, 3, 16));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_AND_RM, X86_R15, x86_addr(X86_RSI, X86_R9, 3, 16));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_SUB_RM, X86_R13, x86_addr(X86_RSI, X86_R9, 3, 16));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_XOR_RM, X86_RSP, x86_addr(X86_RSI, X86_R9, 3, 16));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_CMP_RM, X86_RAX, x86_addr(X86_RSI, X86_R9, 3, 16));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_IMUL, X86_R11, x86_addr(X86_RSI, X86_R9, 3, 16));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_ADCX, X86_RDX, x86_addr(X86_RSI, X86_R9, 3, 16));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_ADOX, X86_R8, x86_addr(X86_RSI, X86_R9, 3, 16));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_r(s, X86_NOT, X86_RAX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_r(s, X86_NEG, X86_R9);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_r(s, X86_MUL, X86_RBX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_r(s, X86_IMUL1, X86_RSP);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_r(s, X86_DIV, X86_R14);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_r(s, X86_IDIV, X86_RDI);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_r(s, X86_INC, X86_R8);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_r(s, X86_DEC, X86_RCX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_r(s, X86_CALL, X86_R11);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_r(s, X86_JMPR, X86_RDX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_r(s, X86_ROL_CL, X86_RBP);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_r(s, X86_ROR_CL, X86_RSI);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_r(s, X86_SHL_CL, X86_R12);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_r(s, X86_SHR_CL, X86_R13);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_r(s, X86_SAR_CL, X86_R15);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri(s, X86_ADDI, X86_RAX, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri(s, X86_ORI, X86_R9, -128);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri(s, X86_ADCI, X86_RBX, 127);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri(s, X86_SBBI, X86_R12, 128);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri(s, X86_ANDI, X86_RSP, -129);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri(s, X86_SUBI, X86_RBP, 2147483647);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri(s, X86_XORI, X86_R13, -1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri(s, X86_CMPI, X86_R10, -2147483648);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri(s, X86_TESTI, X86_RDX, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri(s, X86_TESTI, X86_R15, -1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri8(s, X86_SHLI, X86_RAX, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri8(s, X86_SHLI, X86_R8, 63);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri8(s, X86_SHRI, X86_RBX, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri8(s, X86_SHRI, X86_R12, 32);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri8(s, X86_SARI, X86_RDI, 5);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri8(s, X86_ROLI, X86_R13, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri8(s, X86_RORI, X86_R14, 17);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri8(s, X86_BTI, X86_RAX, 0);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri8(s, X86_BTI, X86_R11, 63);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rri8(s, X86_SHLD, X86_RAX, X86_R9, 13);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rri8(s, X86_SHRD, X86_R12, X86_RBX, 63);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_SHLD, X86_RDX, X86_R8);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_SHRD, X86_R15, X86_RSI);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_imul_ri(s, X86_RAX, X86_RBX, 100);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_imul_ri(s, X86_R13, X86_R12, -1000);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_MULX, X86_R8, X86_R9, X86_R10);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_MULX, X86_RAX, X86_RBX, X86_RCX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_m(s, X86_MULX, X86_R9, X86_R8, x86_addr(X86_RSI, X86_NOREG, 0, 8));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_m(s, X86_MULX, X86_RAX, X86_RBX, x86_addr(X86_R12, X86_R9, 3, -8));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_m(s, X86_MULX, X86_R15, X86_RDX, x86_addr(X86_RBP, X86_NOREG, 0, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_SHLX, X86_RAX, X86_RCX, X86_RBX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_SHRX, X86_R15, X86_R14, X86_R13);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_SARX, X86_RDX, X86_R11, X86_RSP);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_ANDN, X86_R9, X86_RSI, X86_RDI);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_i8(s, X86_RORX, X86_R10, X86_RBP, 7);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_mov_ri(s, X86_RAX, UINT64_C(0x0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_mov_ri(s, X86_R9, UINT64_C(0xffffffff));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_mov_ri(s, X86_RBX, UINT64_C(0x100000000));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_mov_ri(s, X86_R12, UINT64_C(0xffffffffffffffff));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_mov_ri(s, X86_RBP, UINT64_C(0xffffffff80000000));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_mov_ri(s, X86_R15, UINT64_C(0x123456789abcdef0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_xchg(s, X86_RAX, X86_RBX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_xchg(s, X86_R9, X86_RAX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_xchg(s, X86_R8, X86_RAX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_xchg(s, X86_RBX, X86_RCX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_xchg(s, X86_R12, X86_R15);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_setcc(s, X86_B, X86_RAX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_setcc(s, X86_AE, X86_RSI);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_setcc(s, X86_E, X86_RDI);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_setcc(s, X86_NE, X86_RSP);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_setcc(s, X86_L, X86_R8);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_setcc(s, X86_G, X86_R15);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_setcc(s, X86_O, X86_RBX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_cmov(s, X86_B, X86_RAX, X86_RCX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_cmov(s, X86_A, X86_R9, X86_R12);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_cmov(s, X86_GE, X86_RBP, X86_RSP);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_push(s, X86_RAX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_pop(s, X86_RAX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_push(s, X86_RBP);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_pop(s, X86_RBP);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_push(s, X86_R8);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_pop(s, X86_R8);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_push(s, X86_R15);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_pop(s, X86_R15);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_cqo(s);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ret(s);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_nop(s);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_jcc(s, X86_NE, -6);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_jcc(s, X86_B, 0x12345678);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_jcc8(s, X86_AE, -128);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_jmp(s, 0);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_jmp8(s, 127);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_jrcxz(s, 5);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_jrcxz(s, -5);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_clc(s);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_OP(0, 0, 0x31, 0), X86_RCX, X86_RCX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_OP(0, 0, 0x31, 0), X86_R11, X86_R11);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_lea_rip(s, X86_RAX, 16);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_lea_rip(s, X86_R11, -16);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_imul_ri32(s, X86_RAX, X86_RCX, 19);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_imul_ri32(s, X86_R11, X86_R8, 5);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_jmp_r(s, X86_R11);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_jmp_r(s, X86_RAX);
    for (k = 1; k <= 9; k++)
        if (k != 2)
        {
            s = out + X86_MAX_LEN * n;
            len[n++] = x86_nop_n(s, k);
        }
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VADDSD, 0, 1, 2);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VMULSD, 3, 9, 4);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VSUBSD, 10, 5, 6);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VMINSD, 7, 8, 13);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VDIVSD, 15, 14, 12);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VMAXSD, 2, 2, 11);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VANDPD, 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VORPD, 9, 10, 11);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VXORPD, 4, 12, 5);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VXORPS, 6, 6, 6);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VPCMPEQD, 8, 8, 8);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VFMADD231SD, 0, 1, 2);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VFMADD231SD, 9, 12, 14);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VFMSUB231SD, 0, 1, 2);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VFNMADD231SD, 9, 12, 14);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_m(s, X86_VFNMSUB231SD, 3, 4, x86_addr(X86_RAX, X86_NOREG, 0, 8));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VSQRTSD, 3, 3, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VSQRTSD, 11, 11, 11);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VCVTSI2SD, 0, 0, X86_RDI);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VCVTSI2SD, 12, 12, X86_R9);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VCVTTSD2SI, X86_RAX, 0, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VCVTTSD2SI, X86_R10, 0, 9);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VUCOMISD, 2, 0, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VUCOMISD, 10, 0, 13);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VMOVQ_XR, 0, 0, X86_RCX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VMOVQ_XR, 14, 0, X86_R12);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VMOVQ_RX, 5, 0, X86_RDX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VMOVQ_RX, 11, 0, X86_R15);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vmovaps(s, 1, 2);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vmovaps(s, 9, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vmovaps(s, 4, 12);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vmovaps(s, 10, 15);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_rri8(s, X86_VCMPSD, 1, 2, 3, X86_CMP_EQ_OQ);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_rri8(s, X86_VCMPSD, 8, 9, 12, X86_CMP_UNORD_Q);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_rri8(s, X86_VCMPSD, 0, 0, 5, X86_CMP_NEQ_UQ);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_shift(s, X86_VPSLLQ, 3, 3, 63);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_shift(s, X86_VPSRLQ, 11, 13, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_m(s, X86_VMOVSD_XM, 0, 0, x86_addr(X86_RDI, X86_NOREG, 0, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_m(s, X86_VMOVSD_MX, 0, 0, x86_addr(X86_RDI, X86_NOREG, 0, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_m(s, X86_VMOVSD_XM, 9, 0, x86_addr(X86_RSP, X86_NOREG, 0, 16));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_m(s, X86_VMOVSD_MX, 9, 0, x86_addr(X86_RSP, X86_NOREG, 0, 16));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_m(s, X86_VMOVSD_XM, 3, 0, x86_addr(X86_R12, X86_NOREG, 0, -8));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_m(s, X86_VMOVSD_MX, 3, 0, x86_addr(X86_R12, X86_NOREG, 0, -8));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_m(s, X86_VMOVSD_XM, 13, 0, x86_addr(X86_RAX, X86_RCX, 3, 24));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_m(s, X86_VMOVSD_MX, 13, 0, x86_addr(X86_RAX, X86_RCX, 3, 24));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_m(s, X86_VMOVSD_XM, 2, 0, x86_addr(X86_RSI, X86_R11, 3, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_m(s, X86_VMOVSD_MX, 2, 0, x86_addr(X86_RSI, X86_R11, 3, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_m(s, X86_VMOVSD_XM, 7, 0, x86_addr(X86_R13, X86_NOREG, 0, 1024));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_m(s, X86_VMOVSD_MX, 7, 0, x86_addr(X86_R13, X86_NOREG, 0, 1024));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_m(s, X86_VADDSD, 1, 2, x86_addr(X86_RDI, X86_NOREG, 0, 8));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_m(s, X86_VMULSD, 10, 11, x86_addr(X86_R9, X86_NOREG, 0, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VADDSD, 16, 1, 2);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VADDSD, 1, 17, 2);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VADDSD, 1, 2, 31);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VADDSD, 24, 25, 26);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VADDSD, 0, 1, 2);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VSUBSD, 18, 19, 20);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VMULSD, 9, 20, 10);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VDIVSD, 27, 3, 28);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VMINSD, 21, 22, 23);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VMAXSD, 5, 29, 6);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VSQRTSD, 20, 20, 20);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VANDPD, 16, 1, 2);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VXORPD, 3, 3, 18);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VORPD, 30, 29, 28);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VXORPS, 17, 17, 17);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VFMADD231SD, 16, 17, 18);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VFMSUB231SD, 16, 17, 18);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VFNMADD231SD, 20, 1, 30);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, X86_VFNMSUB231SD, 16, 17, x86_addr(X86_RSP, X86_NOREG, 0, 64));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VCVTSI2SD, 20, 20, X86_RDI);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VCVTSI2SD, 20, 20, X86_R12);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VCVTTSD2SI, X86_RAX, 0, 21);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VCVTTSD2SI, X86_R11, 0, 31);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VUCOMISD, 16, 0, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VUCOMISD, 2, 0, 25);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VMOVQ_XR, 16, 0, X86_RCX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VMOVQ_RX, 23, 0, X86_R9);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vmovaps_x(s, 16, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vmovaps_x(s, 1, 16);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vmovaps_x(s, 8, 24);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vmovaps_x(s, 4, 12);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, X86_VMOVSD_XM, 16, 0, x86_addr(X86_RDI, X86_NOREG, 0, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, X86_VMOVSD_MX, 17, 0, x86_addr(X86_RSP, X86_NOREG, 0, 16));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, X86_VMOVSD_XM, 18, 0, x86_addr(X86_RSP, X86_NOREG, 0, 1016));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, X86_VMOVSD_XM, 18, 0, x86_addr(X86_RSP, X86_NOREG, 0, 1024));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, X86_VMOVSD_XM, 18, 0, x86_addr(X86_RSP, X86_NOREG, 0, -1024));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, X86_VMOVSD_XM, 19, 0, x86_addr(X86_R12, X86_NOREG, 0, 4));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, X86_VMOVSD_XM, 19, 0, x86_addr(X86_RAX, X86_R11, 3, 24));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, X86_VMOVSD_MX, 25, 0, x86_addr(X86_R13, X86_NOREG, 0, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, X86_VMOVSD_XM, 3, 0, x86_addr(X86_RSP, X86_NOREG, 0, 8));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, X86_VMOVSD_RR, 16, 1, 2, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, X86_VMOVSD_RR, 3, 3, 4, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, X86_VCMPSD_K, 1, 1, 2, X86_CMP_EQ_OQ);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, X86_VCMPSD_K, 1, 17, 2, X86_CMP_NEQ_UQ);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, X86_VADDSD, 3, 17, 4, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, X86_VCMPSD_K, 1, 20, 3, X86_CMP_UNORD_Q);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VSCALEFSD, 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VSCALEFSD, 20, 21, 9);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vones(s, 16);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vones(s, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, X86_VPSLLQ, 16, 16, 63);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, X86_VPSRLQ, 21, 22, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, X86_VPSRLQ, 5, 5, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_KMOVW_KR, 1, 0, X86_RAX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_KMOVW_KR, 1, 0, X86_R10);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_KMOVW_RK, X86_RAX, 0, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_KMOVW_RK, X86_R9, 0, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VADDSD), 0, 1, 2);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VMULSD), 3, 9, 4);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VSUBSD), 10, 5, 6);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VMINSD), 7, 8, 13);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VDIVSD), 15, 14, 12);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VMAXSD), 2, 2, 11);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VANDPD), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VORPD), 9, 10, 11);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VXORPD), 4, 12, 5);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VFMADD231SD), 0, 1, 2);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VFMSUB231SD), 9, 12, 14);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VFNMADD231SD), 9, 12, 14);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, x86_single(X86_VFNMSUB231SD), 3, 4, x86_addr(X86_RAX, X86_NOREG, 0, 8));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VSQRTSD), 11, 11, 11);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VCVTSI2SD), 0, 0, X86_RDI);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VCVTSI2SD), 12, 12, X86_R9);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VCVTTSD2SI), X86_RAX, 0, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VCVTTSD2SI), X86_R10, 0, 9);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VUCOMISD), 2, 0, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VUCOMISD), 10, 0, 13);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VMOVQ_XR), 0, 0, X86_RCX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VMOVQ_XR), 14, 0, X86_R12);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VMOVQ_RX), 5, 0, X86_RDX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VMOVQ_RX), 11, 0, X86_R15);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_single(X86_VCMPSD), 1, 2, 3, X86_CMP_EQ_OQ);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_single(X86_VCMPSD), 8, 9, 12, X86_CMP_UNORD_Q);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, x86_single(X86_VPSLLQ), 3, 3, 31);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, x86_single(X86_VPSRLQ), 11, 13, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, x86_single(X86_VMOVSD_XM), 0, 0, x86_addr(X86_RDI, X86_NOREG, 0, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, x86_single(X86_VMOVSD_MX), 0, 0, x86_addr(X86_RDI, X86_NOREG, 0, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, x86_single(X86_VMOVSD_XM), 13, 0, x86_addr(X86_RAX, X86_RCX, 2, 24));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, x86_single(X86_VMOVSD_MX), 2, 0, x86_addr(X86_RSI, X86_R11, 2, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, x86_single(X86_VADDSD), 1, 2, x86_addr(X86_RDI, X86_NOREG, 0, 4));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, x86_single(X86_MOV), X86_RDX, x86_addr(X86_RAX, X86_RCX, 2, 8));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, x86_single(X86_MOV), X86_R9, x86_addr(X86_R12, X86_NOREG, 0, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VADDSD), 16, 1, 2);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VADDSD), 24, 25, 26);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VMULSD), 9, 20, 10);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VSQRTSD), 20, 20, 20);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VANDPD), 16, 1, 2);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VXORPD), 3, 3, 18);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VORPD), 30, 29, 28);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VFMADD231SD), 16, 17, 18);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, x86_single(X86_VFNMSUB231SD), 16, 17, x86_addr(X86_RSP, X86_NOREG, 0, 64));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VCVTSI2SD), 20, 20, X86_RDI);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VCVTTSD2SI), X86_R11, 0, 31);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VUCOMISD), 16, 0, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VMOVQ_XR), 16, 0, X86_RCX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VMOVQ_RX), 23, 0, X86_R9);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, x86_single(X86_VMOVSD_XM), 16, 0, x86_addr(X86_RDI, X86_NOREG, 0, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, x86_single(X86_VMOVSD_MX), 17, 0, x86_addr(X86_RSP, X86_NOREG, 0, 16));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, x86_single(X86_VMOVSD_XM), 18, 0, x86_addr(X86_RSP, X86_NOREG, 0, 508));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, x86_single(X86_VMOVSD_XM), 18, 0, x86_addr(X86_RSP, X86_NOREG, 0, 512));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_single(X86_VMOVSD_RR), 16, 1, 2, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_single(X86_VCMPSD_K), 1, 1, 2, X86_CMP_EQ_OQ);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_single(X86_VCMPSD_K), 1, 20, 3, X86_CMP_UNORD_Q);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_single(X86_VADDSD), 3, 17, 4, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VSCALEFSD), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_single(X86_VSCALEFSD), 20, 21, 9);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, x86_single(X86_VPSLLQ), 16, 16, 31);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, x86_single(X86_VPSRLQ), 21, 22, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, x86_sized(X86_ADD, 32), X86_RBX, X86_RAX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, x86_sized(X86_SUB, 32), X86_R9, X86_R10);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, x86_sized(X86_ADC, 32), X86_RCX, X86_RDX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, x86_sized(X86_SBB, 32), X86_R15, X86_RSI);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, x86_sized(X86_IMUL, 32), X86_RAX, X86_R8);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, x86_sized(X86_ADCX, 32), X86_R11, X86_RBX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, x86_sized(X86_ADOX, 32), X86_RDX, X86_R12);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, x86_sized(X86_ADD_RM, 32), X86_RAX, x86_addr(X86_RDI, X86_NOREG, 0, 8));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, x86_sized(X86_ADC_RM, 32), X86_R9, x86_addr(X86_RSI, X86_RCX, 2, -4));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri(s, x86_sized(X86_ADDI, 32), X86_RCX, -1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri(s, x86_sized(X86_ANDI, 32), X86_R13, INT32_MIN);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri8(s, x86_sized(X86_SHLI, 32), X86_RAX, 7);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri8(s, x86_sized(X86_ROLI, 32), X86_R14, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri8(s, x86_sized(X86_RORI, 16), X86_RSI, 9);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri8(s, x86_sized(X86_ROLI, 16), X86_R8, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri8(s, x86_sized(X86_ROLI, 8), X86_RAX, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri8(s, x86_sized(X86_RORI, 8), X86_RDI, 5);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri8(s, x86_sized(X86_ROLI, 8), X86_R12, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_ri8(s, X86_ROLI, X86_RBX, 13);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_r(s, x86_sized(X86_ROL_CL, 32), X86_RBP);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_r(s, x86_sized(X86_ROR_CL, 16), X86_RDX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_r(s, x86_sized(X86_ROL_CL, 8), X86_RSP);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_r(s, X86_ROR_CL, X86_R9);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_r(s, x86_sized(X86_SHR_CL, 32), X86_R9);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_r(s, x86_sized(X86_NEG, 32), X86_RBX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_r(s, x86_sized(X86_NOT, 32), X86_R10);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_imul_ri_w(s, X86_RCX, X86_RDX, 100, 0);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_imul_ri_w(s, X86_R8, X86_RAX, -100000, 0);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, x86_sized(X86_LEA, 32), X86_RAX, x86_addr(X86_RDI, X86_RSI, 0, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, x86_sized(X86_LEA, 32), X86_R11, x86_addr(X86_RBX, X86_NOREG, 0, -7));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_OP(0, 0, 0x89, 0), X86_RSI, X86_RAX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_MOVZX8, X86_RAX, X86_RDI);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, X86_MOVZX16, X86_R10, X86_RBX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_MOVZX8, X86_RSI, x86_addr(X86_RDI, X86_NOREG, 0, 3));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, X86_MOVZX16, X86_R9, x86_addr(X86_R12, X86_RCX, 1, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, x86_sized(X86_MOV, 8), X86_RSI, x86_addr(X86_RAX, X86_NOREG, 0, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, x86_sized(X86_MOV, 8), X86_RCX, x86_addr(X86_R8, X86_NOREG, 0, 1));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rm(s, x86_sized(X86_MOV, 16), X86_R11, x86_addr(X86_RSP, X86_NOREG, 0, 16));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, x86_sized(X86_LZCNT, 32), X86_RAX, X86_R15);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, x86_sized(X86_SHLX, 32), X86_RAX, X86_RCX, X86_RDX);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, x86_sized(X86_SHRX, 32), X86_R9, X86_R10, X86_R11);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_i8(s, x86_sized(X86_RORX, 32), X86_RBX, X86_R13, 25);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex_i8(s, X86_RORX, X86_RAX, X86_RCX, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, X86_VROUNDSD, 1, 2, 2, X86_ROUND_NEAREST);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, X86_VROUNDSD, 9, 12, 12, X86_ROUND_DOWN);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, X86_VROUNDSD, 16, 3, 3, X86_ROUND_UP);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, X86_VROUNDSD, 20, 21, 21, X86_ROUND_NEAREST);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_single(X86_VROUNDSD), 1, 2, 2, X86_ROUND_NEAREST);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_single(X86_VROUNDSD), 9, 12, 12, X86_ROUND_DOWN);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_single(X86_VROUNDSD), 16, 3, 3, X86_ROUND_UP);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_single(X86_VROUNDSD), 20, 21, 21, X86_ROUND_NEAREST);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_rr(s, x86_sized(X86_TZCNT, 32), X86_RAX, X86_R15);

    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VADDSD, 0), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VADDSD, 1), 9, 12, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VSUBSD, 0), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VSUBSD, 1), 9, 12, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VMULSD, 0), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VMULSD, 1), 9, 12, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VDIVSD, 0), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VDIVSD, 1), 9, 12, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VMINSD, 0), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VMINSD, 1), 9, 12, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VMAXSD, 0), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VMAXSD, 1), 9, 12, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VADDSD, 0), 16, 1, 2);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VMULSD, 1), 3, 17, 31);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VSQRTSD, 0), 3, 0, 4);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VSQRTSD, 1), 20, 0, 4);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VANDPD, 0), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VORPD, 1), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VXORPD, 0), 18, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VFMADD231SD, 0), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VFMADD231SD, 1), 1, 12, 19);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VFMSUB231SD, 0), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VFMSUB231SD, 1), 1, 12, 19);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VFNMADD231SD, 0), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VFNMADD231SD, 1), 1, 12, 19);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VFNMSUB231SD, 0), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VFNMSUB231SD, 1), 1, 12, 19);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VSCALEFSD, 0), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VSCALEFSD, 1), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, x86_packed(X86_VMOVSD_XM, 0), 7, 0, x86_addr(X86_RDI, X86_NOREG, 0, 32));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, x86_packed(X86_VMOVSD_MX, 1), 12, 0, x86_addr(X86_R9, X86_R10, 2, -64));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, x86_packed(X86_VMOVSD_XM, 1), 17, 0, x86_addr(X86_RSP, X86_NOREG, 0, 4064));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, x86_packed(X86_VMOVSD_MX, 0), 17, 0, x86_addr(X86_RSP, X86_NOREG, 0, 4096));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, x86_packed(X86_VMOVSD_MX, 0), 17, 0, x86_addr(X86_RSP, X86_NOREG, 0, 48));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, x86_packed(X86_VADDSD, 0), 1, 2, x86_addr(X86_RAX, X86_NOREG, 0, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_packed(X86_VROUNDSD, 0), 1, 0, 2, X86_ROUND_DOWN);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_packed(X86_VROUNDSD, 1), 1, 0, 2, X86_ROUND_UP);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_packed(X86_VROUNDSD, 0), 16, 0, 2, X86_ROUND_NEAREST);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_packed(X86_VROUNDSD, 1), 16, 0, 2, X86_ROUND_DOWN);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_packed(X86_VCMPSD, 0), 1, 2, 3, X86_CMP_UNORD_Q);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_packed(X86_VCMPSD_K, 1), 1, 2, 19, X86_CMP_UNORD_Q);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VBROADCASTSD, 0), 4, 0, 9);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VBROADCASTSD, 0), 24, 0, 9);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_packed(X86_VBLENDPD, 0), 1, 2, 3, 2);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_packed(X86_VPERMILPD, 0), 1, 0, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_packed(X86_VPERMILPD, 0), 1, 0, 23, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_evex_of(x86_packed(X86_VBROADCASTSD, 0)), 5, 0, 6, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_evex_of(x86_packed(X86_VADDSD, 0)), 5, 6, 7, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VBROADCASTSD, 1), 4, 0, 9);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VBROADCASTSD, 1), 24, 0, 9);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_packed(X86_VBLENDPD, 1), 1, 2, 3, 5);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_packed(X86_VPERMILPD, 1), 1, 0, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_packed(X86_VPERMILPD, 1), 1, 0, 23, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_evex_of(x86_packed(X86_VBROADCASTSD, 1)), 5, 0, 6, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_evex_of(x86_packed(X86_VADDSD, 1)), 5, 6, 7, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_packed(X86_VEXTRACTF128, 0), 3, 0, 4, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_packed(X86_VEXTRACTF128, 0), 19, 0, 4, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_packed(X86_VEXTRACTF128, 1), 3, 0, 20, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VUNPCKLPD, 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VUNPCKLPD, 9, 12, 11);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VUNPCKLPD, 17, 2, 30);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VUNPCKLPS, 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VUNPCKLPS, 4, 25, 6);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_packed(X86_VINSERTF128, 0), 1, 2, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_packed(X86_VINSERTF128, 0), 9, 12, 11, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_packed(X86_VINSERTF128, 0), 17, 2, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_zmm(x86_packed(X86_VINSERTF128, 0)), 1, 2, 3, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_zmm(x86_packed(X86_VINSERTF128, 0)), 20, 21, 22, 2);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, x86_packed(X86_VPSLLQ, 0), 1, 1, 63);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, x86_packed(X86_VPSRLQ, 1), 21, 21, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vmovaps_y(s, 1, 2);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vmovaps_y(s, 4, 12);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vmovaps_y(s, 8, 24);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vones_y(s, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vones_y(s, 16);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vzeroupper(s);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_packed(X86_VCMPSD, 0), 1, 2, 3, X86_CMP_LT_OQ);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_packed(X86_VCMPSD, 1), 9, 12, 3, X86_CMP_LE_OQ);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_packed(X86_VCMPSD_K, 0), 1, 18, 3, X86_CMP_LE_OQ);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_packed(X86_VBLENDVPD, 0), 1, 2, 3, 4 << 4);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_packed(X86_VBLENDVPD, 1), 9, 2, 13, 15 << 4);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_packed(X86_VPTERNLOGD, 0), 1, 2, 3, 0xca);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_packed(X86_VPTERNLOGD, 1), 17, 30, 9, 0xca);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, X86_VPMOVM2Q, 19, 0, 1, 0);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_sized(X86_VPMOVM2Q, 32), 3, 0, 1, 0);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(x86_packed(X86_VADDSD, 0)), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(x86_packed(X86_VMULSD, 1)), 17, 2, 30);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(x86_packed(X86_VXORPD, 0)), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(x86_packed(X86_VANDPD, 1)), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(x86_packed(X86_VSQRTSD, 0)), 3, 0, 4);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(x86_packed(X86_VFMADD231SD, 0)), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(x86_packed(X86_VFNMSUB231SD, 1)), 1, 12, 19);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(x86_packed(X86_VSCALEFSD, 0)), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, x86_zmm(x86_packed(X86_VMOVSD_XM, 0)), 7, 0, x86_addr(X86_RDI, X86_NOREG, 0, 64));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, x86_zmm(x86_packed(X86_VMOVSD_MX, 1)), 17, 0, x86_addr(X86_RSP, X86_NOREG, 0, 8128));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, x86_zmm(x86_packed(X86_VMOVSD_MX, 0)), 3, 0, x86_addr(X86_RSP, X86_NOREG, 0, 8192));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, x86_zmm(x86_packed(X86_VMOVSD_XM, 0)), 3, 0, x86_addr(X86_RSP, X86_NOREG, 0, 32));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_zmm(x86_packed(X86_VROUNDSD, 0)), 1, 0, 2, X86_ROUND_DOWN);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_zmm(x86_packed(X86_VROUNDSD, 1)), 16, 0, 2, X86_ROUND_NEAREST);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_zmm(x86_packed(X86_VCMPSD_K, 0)), 1, 2, 3, X86_CMP_LT_OQ);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_zmm(x86_packed(X86_VCMPSD_K, 1)), 1, 2, 19, X86_CMP_EQ_OQ);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_zmm(x86_packed(X86_VPTERNLOGD, 0)), 1, 2, 3, 0xca);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(x86_packed(X86_VBROADCASTSD, 0)), 4, 0, 9);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(x86_packed(X86_VBROADCASTSD, 1)), 4, 0, 9);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_evex_of(x86_zmm(x86_packed(X86_VBROADCASTSD, 0))), 5, 0, 6, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_evex_of(x86_zmm(x86_packed(X86_VADDSD, 1))), 5, 6, 7, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_zmm(x86_packed(X86_VEXTRACTF128, 0)), 3, 0, 4, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_zmm(x86_packed(X86_VEXTRACTF128, 1)), 19, 0, 4, 2);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_zmm(x86_packed(X86_VPERMILPD, 0)), 1, 0, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, x86_zmm(x86_packed(X86_VPSLLQ, 0)), 1, 1, 63);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, x86_zmm(x86_packed(X86_VPSRLQ, 1)), 21, 21, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vmovaps_z(s, 4, 12);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vones_z(s, 16);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_zmm(X86_VPMOVM2Q), 3, 0, 1, 0);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_zmm(x86_sized(X86_VPMOVM2Q, 32)), 19, 0, 1, 0);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VPTEST, 1, 0, 2);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VPTEST, 9, 0, 14);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, X86_VPTESTMQ, 1, 2, 2, 0);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_sized(X86_VPTESTMQ, 32), 1, 19, 19, 0);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, X86_VPTESTNMQ, 1, 30, 30, 0);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_sized(X86_VPTESTNMQ, 32), 1, 3, 3, 0);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_zmm(X86_VPTESTMQ), 1, 17, 17, 0);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_zmm(x86_sized(X86_VPTESTNMQ, 32)), 1, 2, 2, 0);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_KORTESTW, 1, 0, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPADDD, 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPADDD, 9, 12, 11);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPADDD, 17, 2, 30);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(X86_VPADDD), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPSUBD, 1, 2, 13);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(X86_VPSUBD), 24, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPMULLD, 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPMULLD, 1, 18, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(X86_VPMULLD), 8, 9, 10);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPMINUD, 4, 5, 6);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(X86_VPMINUD), 4, 5, 26);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPMAXUD, 14, 5, 6);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPMAXUD, 4, 25, 6);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vex(s, X86_VPCMPEQD_Y, 4, 5, 6);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPSLLDX, 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPSLLDX, 1, 2, 19);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(X86_VPSLLDX), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPSRLDX, 1, 12, 13);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(X86_VPSRLDX), 21, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, X86_VPSLLD, 1, 2, 31);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, X86_VPSLLD, 11, 22, 7);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, x86_zmm(X86_VPSLLD), 1, 2, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, X86_VPSRLD, 10, 12, 20);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, x86_zmm(X86_VPSRLD), 1, 31, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, X86_VPROLD, 1, 2, 16);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, x86_zmm(X86_VPROLD), 19, 12, 31);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPROLVD, 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(X86_VPROLVD), 1, 22, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPRORVD, 11, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(X86_VPRORVD), 1, 2, 23);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, X86_VPCMPUD, 1, 2, 3, X86_CMPU_EQ);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, X86_VPCMPUD, 1, 22, 3, X86_CMPU_LT);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_zmm(X86_VPCMPUD), 1, 2, 3, X86_CMPU_LE);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_zmm(X86_VPCMPUD), 1, 2, 13, X86_CMPU_NE);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPMULUDQ, 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPMULUDQ, 9, 12, 11);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPMULUDQ, 17, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(X86_VPMULUDQ), 1, 22, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VCVTUQQ2PD, 1, 0, 2);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VCVTUQQ2PD, 17, 0, 30);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VCVTTPD2UQQ, 9, 0, 18);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VCVTUQQ2PD, 0), 1, 0, 2);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VCVTUQQ2PD, 0), 20, 0, 11);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_packed(X86_VCVTTPD2UQQ, 0), 9, 0, 31);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(x86_packed(X86_VCVTUQQ2PD, 0)), 8, 0, 30);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(x86_packed(X86_VCVTTPD2UQQ, 0)), 17, 0, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPMADD52LUQ, 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPMADD52HUQ, 9, 12, 11);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(X86_VPMADD52LUQ), 8, 18, 30);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(X86_VPMADD52HUQ), 17, 22, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_zmm(X86_VPMADD52LUQ), 1, 22, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, X86_VPMADD52HUQ, 9, 2, 13, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VMOVSHDUP, 1, 0, 2);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VMOVSHDUP, 1, 0, 18);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(X86_VMOVSHDUP), 31, 0, 2);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VMOVSLDUP, 10, 0, 12);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(X86_VMOVSLDUP), 1, 0, 2);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_zmm(X86_VPTERNLOGD | X86_SINGLE | X86_L256), 1, 2, 3, 0xe2);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, X86_VPSRAD, 1, 2, 31);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, X86_VPSRAD, 21, 2, 7);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, x86_zmm(X86_VPSRAD), 11, 12, 31);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_zmm(X86_VPTERNLOGD | X86_SINGLE | X86_L256), 1, 2, 3, 0xd4);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, X86_VPTERNLOGD | X86_SINGLE | X86_L256, 17, 2, 3, 0x8e);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPADDQ, 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPADDQ, 9, 12, 11);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPADDQ, 17, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(X86_VPADDQ), 1, 22, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, X86_VPSRLQ | X86_L256, 1, 2, 32);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, X86_VPSRLQ | X86_L256, 21, 2, 7);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, x86_zmm(X86_VPSRLQ | X86_L256), 11, 12, 29);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_quad(X86_VPSUBD), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(x86_quad(X86_VPSUBD)), 1, 22, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_quad(X86_VPSLLDX), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(x86_quad(X86_VPSLLDX)), 1, 2, 19);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_quad(X86_VPSRLDX), 9, 12, 11);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, x86_zmm(x86_quad(X86_VPSLLD)), 1, 2, 63);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_quad(X86_VPMINUD), 4, 5, 6);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(x86_quad(X86_VPMINUD)), 4, 5, 26);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_quad(X86_VPMAXUD), 20, 5, 6);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_quad(X86_VPCMPEQD_Y), 4, 5, 6);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_quad(X86_VPCMPEQD_Y), 9, 12, 11);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPCMPGTQ, 4, 5, 6);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPCMPGTQ, 9, 12, 11);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, x86_quad(X86_VPSRAD), 1, 2, 63);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, x86_zmm(x86_quad(X86_VPSRAD)), 19, 12, 63);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, x86_quad(X86_VPROLD), 1, 2, 32);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_shift(s, x86_zmm(x86_quad(X86_VPROLD)), 19, 12, 63);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_quad(X86_VPROLVD), 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(x86_quad(X86_VPRORVD)), 1, 2, 19);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_quad(X86_VPCMPUD), 1, 2, 3, X86_CMPU_EQ);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_zmm(x86_quad(X86_VPCMPUD)), 1, 2, 3, X86_CMPU_LT);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_quad(X86_VPSUBD), 1, 2, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_zmm(x86_quad(X86_VPADDD)), 1, 2, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_quad(X86_VPMINUD), 1, 2, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, X86_VPERMPD, 1, 0, 2, 78);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, X86_VPERMPD, 21, 0, 12, 57);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_zmm(X86_VPERMPD), 1, 0, 22, 78);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, X86_VPERMILPS_Y, 1, 0, 2, 177);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, X86_VPERMILPS_Y, 9, 0, 12, 78);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, X86_VPERMILPS_Y, 1, 0, 18, 177);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_zmm(X86_VPERMILPS_Y), 1, 0, 2, 78);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, X86_VPERMILPD_Y, 1, 0, 2, 5);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_zmm(X86_VPERMILPD_Y), 11, 0, 2, 85);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, X86_VALIGND, 1, 2, 3, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_zmm(X86_VALIGND), 1, 22, 3, 15);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, X86_VALIGNQ, 1, 2, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, x86_zmm(X86_VALIGNQ), 17, 2, 3, 7);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, X86_VPALIGNR, 1, 2, 3, 4);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_i8(s, X86_VPALIGNR, 9, 12, 11, 12);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex_mk(s, x86_packed(X86_VMOVSD_XM, 1), 3, x86_addr(X86_RDI, X86_NOREG, 0, 0), 1, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex_mk(s, x86_packed(X86_VMOVSD_XM, 0), 20, x86_addr(X86_RAX, X86_RCX, 3, 64), 1, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex_mk(s, x86_zmm(x86_packed(X86_VMOVSD_XM, 1)), 3, x86_addr(X86_RDI, X86_R9, 2, -128), 1, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex_mk(s, x86_zmm(x86_packed(X86_VMOVSD_XM, 0)), 31, x86_addr(X86_R12, X86_NOREG, 0, 8), 1, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex_mk(s, x86_packed(X86_VMOVSD_MX, 1), 3, x86_addr(X86_RSI, X86_NOREG, 0, 32), 1, 0);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex_mk(s, x86_packed(X86_VMOVSD_MX, 0), 17, x86_addr(X86_RSI, X86_R11, 3, 0), 1, 0);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex_mk(s, x86_zmm(x86_packed(X86_VMOVSD_MX, 1)), 9, x86_addr(X86_R13, X86_RDX, 2, 0), 1, 0);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex_mk(s, x86_zmm(x86_packed(X86_VMOVSD_MX, 0)), 2, x86_addr(X86_RSP, X86_NOREG, 0, 512), 1, 0);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_zmm(x86_packed(X86_VMOVSD_XM, 1)), 5, 0, 6, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_packed(X86_VMOVSD_XM, 0), 20, 0, 14, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_zmm(x86_packed(X86_VMOVSD_XM, 0)), 3, 0, 30, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_packed(X86_VMOVSD_XM, 1), 1, 0, 9, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_zmm(x86_packed(X86_VSUBSD, 0)), 1, 2, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_packed(X86_VMULSD, 1), 1, 22, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_zmm(x86_packed(X86_VDIVSD, 1)), 1, 2, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_packed(X86_VMINSD, 0), 17, 2, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_zmm(x86_packed(X86_VMAXSD, 1)), 1, 2, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_zmm(x86_packed(X86_VANDPD, 0)), 1, 2, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_packed(X86_VORPD, 1), 1, 2, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_zmm(x86_packed(X86_VXORPD, 1)), 1, 2, 30, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_zmm(x86_packed(X86_VFMADD231SD, 1)), 1, 2, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_packed(X86_VFMSUB231SD, 0), 1, 2, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_zmm(x86_packed(X86_VFNMADD231SD, 0)), 9, 2, 13, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_packed(X86_VFNMSUB231SD, 1), 1, 2, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, X86_VPADDD, 1, 2, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_zmm(X86_VPSUBD), 1, 2, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_zmm(X86_VPMULLD), 1, 22, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_quad(X86_VPMULLD), 1, 18, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, x86_zmm(x86_quad(X86_VPMULLD)), 8, 9, 10);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_zmm(x86_quad(X86_VPMULLD)), 1, 22, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, X86_VPMINUD, 1, 2, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex(s, x86_zmm(X86_VPMAXUD), 31, 2, 3, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, X86_VPMOVZXWD, 1, 0, x86_addr(X86_RDI, X86_NOREG, 0, 16));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, X86_VPMOVZXBD, 9, 0, x86_addr(X86_R12, X86_RCX, 0, 8));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, X86_VPMOVZXWD, 17, 0, x86_addr(X86_RDI, X86_RCX, 1, 16));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, X86_VPMOVZXBD, 21, 0, x86_addr(X86_RSI, X86_NOREG, 0, 4));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, x86_zmm(X86_VPMOVZXWD), 3, 0, x86_addr(X86_RAX, X86_NOREG, 0, -64));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, x86_zmm(X86_VPMOVZXBD), 30, 0, x86_addr(X86_R13, X86_R9, 0, 48));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, X86_VPMOVDW, 1, 0, x86_addr(X86_RDI, X86_NOREG, 0, 32));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, X86_VPMOVDB, 18, 0, x86_addr(X86_RDI, X86_RDX, 0, 8));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, x86_zmm(X86_VPMOVDW), 25, 0, x86_addr(X86_RSP, X86_NOREG, 0, 40));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, x86_zmm(X86_VPMOVDB), 2, 0, x86_addr(X86_R8, X86_NOREG, 0, 2032));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPACKUSDW, 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPACKUSDW, 9, 12, 11);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPACKUSWB, 1, 2, 3);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx(s, X86_VPACKUSWB, 9, 12, 11);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, X86_VMOVUPS_MX, 3, 0, x86_addr(X86_RSI, X86_NOREG, 0, 16));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_vx_m(s, X86_VMOVUPS_MX, 12, 0, x86_addr(X86_R10, X86_R11, 1, 0));
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex_mk(s, X86_VPMOVZXWD, 3, x86_addr(X86_RDI, X86_NOREG, 0, 16), 1, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex_mk(s, x86_zmm(X86_VPMOVZXBD), 20, x86_addr(X86_RAX, X86_RCX, 0, 24), 1, 1);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex_mk(s, X86_VPMOVDB, 17, x86_addr(X86_RSI, X86_R11, 0, 8), 1, 0);
    s = out + X86_MAX_LEN * n;
    len[n++] = x86_evex_mk(s, x86_zmm(X86_VPMOVDW), 2, x86_addr(X86_RSP, X86_NOREG, 0, 32), 1, 0);
}

#define NR_GOLDEN (sizeof(_x86_golden) / sizeof(_x86_golden[0]))

/* Bytes the disassembler must not take, as the encoder does not make them:
 * other operand sizes (16 bits but for shifts and stores, 8 but for those,
 * movzx and setcc), byte registers named with a REX they do not need, other forms of what it makes (longer immediates
 * but for imul, a shift by 1 with an imm8, xchg rax), ops outside the subset (rcl, bts,
 * shlx from memory), rip-relative addresses but of lea, riz addresses, ah, extra prefixes,
 * and a few LLVM rejects (lea of a register, bad VEX fields); and of the
 * doubles and floats, other widths, memory forms and fields. */
static const struct { uint8_t len; uint8_t c[15]; } _x86_reject[] = {
    { 2, { 0x8b, 0xc1 } },                          /* mov eax, ecx */
    { 4, { 0xf3, 0x0f, 0x7e, 0xc1 } },              /* movq xmm0, xmm1 */
    { 4, { 0x66, 0x0f, 0xd6, 0xc1 } },              /* movq xmm1, xmm0 */
    { 4, { 0x66, 0x0f, 0x7e, 0x00 } },              /* movd dword ptr [rax], xmm0 */
    { 5, { 0xf3, 0x48, 0x0f, 0x7e, 0x00 } },        /* REX.W */
    { 7, { 0x48, 0x81, 0xc0, 0x05, 0x00, 0x00, 0x00 } },
    { 7, { 0x48, 0xc7, 0xc0, 0x05, 0x00, 0x00, 0x00 } },
    { 10, { 0x48, 0xb8, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 } },
    { 4, { 0x48, 0xc1, 0xe0, 0x01 } },
    { 4, { 0x48, 0xc1, 0xd0, 0x03 } },
    { 3, { 0x48, 0xd3, 0xd0 } },
    { 7, { 0x48, 0xf7, 0xc8, 0x01, 0x00, 0x00, 0x00 } },
    { 7, { 0x48, 0x8b, 0x05, 0x00, 0x00, 0x00, 0x00 } },    /* mov rax, [rip] */
    { 3, { 0x0f, 0x1f, 0xc0 } },                    /* nop eax */
    { 4, { 0x48, 0x0f, 0x1f, 0x00 } },              /* nop qword ptr [rax] */
    { 3, { 0x0f, 0x1f, 0x08 } },                    /* (reg 1) */
    { 7, { 0x0f, 0x1f, 0x05, 0x00, 0x00, 0x00, 0x00 } },    /* nop [rip] */
    { 3, { 0x48, 0xff, 0xe0 } },                    /* jmp rax with REX.W */
    { 4, { 0x48, 0x8b, 0x04, 0x60 } },
    { 3, { 0x0f, 0x92, 0xc4 } },
    { 3, { 0x0f, 0xb6, 0xc4 } },
    { 2, { 0x48, 0x90 } },
    { 3, { 0x48, 0x87, 0xc0 } },
    { 3, { 0x48, 0x87, 0xd8 } },
    { 3, { 0x66, 0x01, 0xd8 } },
    { 5, { 0x66, 0x66, 0x48, 0x01, 0xd8 } },
    { 2, { 0x48, 0x50 } },
    { 7, { 0x48, 0x0f, 0x85, 0x00, 0x00, 0x00, 0x00 } },
    { 5, { 0xc4, 0x42, 0xb7, 0xf6, 0xc2 } },
    { 5, { 0xc4, 0x42, 0xb1, 0xf7, 0x02 } },      /* shlx r8, [r10], r9 */
    { 6, { 0xc4, 0x43, 0xf3, 0xf0, 0xc2, 0x07 } },
    { 5, { 0xc4, 0x42, 0x33, 0xf6, 0xc2 } },
    { 5, { 0x48, 0x0f, 0xba, 0xe8, 0x03 } },
    { 3, { 0x48, 0xff, 0x20 } },
    { 3, { 0x0f, 0x92, 0xc8 } },
    { 4, { 0x48, 0x0f, 0x92, 0xc0 } },
    { 8, { 0x48, 0x0f, 0xaf, 0x05, 0x00, 0x00, 0x00, 0x00 } },
    { 5, { 0xf2, 0x48, 0x0f, 0xbd, 0xc0 } },
    { 4, { 0x48, 0x0f, 0xb6, 0xc0 } },
    { 5, { 0x66, 0x48, 0x0f, 0x6e, 0x00 } },
    { 3, { 0x48, 0x8d, 0xc0 } },
    { 2, { 0x48, 0xc3 } },
    { 2, { 0x41, 0x90 } },
    { 4, { 0xc5, 0xf7, 0x58, 0xc2 } },            /* L 1 */
    { 6, { 0xc4, 0xe3, 0x69, 0x0b, 0x08, 0x08 } }, /* vroundsd from memory */
    { 6, { 0xc4, 0xe3, 0x69, 0x0b, 0xca, 0x18 } }, /* ... by an imm8 past 15 */
    { 4, { 0xc5, 0xe8, 0x54, 0x0b } },            /* vandps from memory */
    { 4, { 0xc5, 0xe9, 0x54, 0x0b } },            /* vandpd from memory */
    { 4, { 0xc5, 0xfb, 0x10, 0xc1 } },            /* vmovsd of registers */
    { 4, { 0xc5, 0xf3, 0x10, 0x07 } },            /* (vvvv) */
    { 5, { 0xc4, 0xe1, 0x7b, 0x2c, 0xc1 } },      /* vcvttsd2si eax */
    { 4, { 0xc5, 0xf9, 0x2e, 0x13 } },            /* vucomisd from memory */
    { 5, { 0xc5, 0xeb, 0xc2, 0xcb, 0x08 } },      /* vcmpeq_uqsd */
    { 5, { 0xc5, 0xe1, 0x73, 0xe3, 0x3f } },      /* (reg 4) */
    { 5, { 0xc5, 0xe1, 0x73, 0xf3, 0x40 } },      /* shift by 64 */
    { 4, { 0xc5, 0xf9, 0x6e, 0x01 } },            /* vmovd from memory */
    { 5, { 0xc4, 0xe1, 0x7a, 0x2c, 0xc1 } },      /* vcvttss2si eax */
    { 5, { 0xc5, 0xe1, 0x72, 0xf3, 0x20 } },      /* vpslld by 32 */
    { 4, { 0xc5, 0xfa, 0x10, 0xc1 } },            /* vmovss of registers */
    { 4, { 0xc5, 0xf8, 0x2e, 0x13 } },            /* vucomiss from memory */
    { 5, { 0xc4, 0xe1, 0xf9, 0x6e, 0x01 } },      /* vmovq from memory */
    { 5, { 0xc4, 0xe1, 0xf8, 0x28, 0xca } },      /* (W 1) */
    { 5, { 0xc4, 0xa1, 0x7b, 0x58, 0xc2 } },      /* (X with a register) */
    { 8, { 0xc5, 0xfb, 0x10, 0x05, 0x00, 0x00, 0x00, 0x00 } },  /* vmovsd [rip] */
    { 6, { 0x62, 0xe1, 0xf7, 0x09, 0x5c, 0xc2 } },  /* vsubsd under a mask */
    { 6, { 0x62, 0xe1, 0x76, 0x09, 0x5c, 0xc2 } },  /* vsubss under a mask */
    { 6, { 0x62, 0xe1, 0xf6, 0x08, 0x58, 0xc2 } },  /* (vaddss with W 1) */
    { 6, { 0x62, 0xe1, 0x77, 0x08, 0x58, 0xc2 } },  /* (vaddsd with W 0) */
    { 6, { 0x62, 0xf2, 0xed, 0x08, 0x2d, 0x0b } },  /* vscalefsd from memory */
    { 6, { 0x62, 0xe1, 0xf7, 0x89, 0x10, 0xc2 } },  /* vmovsd, zeroing */
    { 6, { 0x62, 0xe1, 0xf7, 0x08, 0x10, 0xc2 } },  /* vmovsd of registers, no mask */
    { 6, { 0x62, 0xe1, 0xf7, 0x18, 0x58, 0xc2 } },  /* rounding */
    { 6, { 0x62, 0xe1, 0xf7, 0x28, 0x58, 0xc2 } },  /* (L'L 1) */
    { 7, { 0x62, 0xa3, 0x7d, 0x00, 0x25, 0xc0, 0x96 } },  /* vpternlogd 0x96 */
    { 7, { 0x62, 0xf1, 0xf7, 0x08, 0xc2, 0xca, 0x08 } },  /* vcmpeq_uqsd k1 */
    { 6, { 0x62, 0xf1, 0x75, 0x08, 0x76, 0xc2 } },  /* vpcmpeqd k0 */
    { 5, { 0xc5, 0xed, 0xc2, 0xcb, 0x10 } },        /* vcmpeq_ospd */
    { 5, { 0xc5, 0xeb, 0xc2, 0xcb, 0x11 } },        /* vcmplt_oqsd */
    { 6, { 0xc4, 0xe3, 0x6d, 0x4b, 0xcb, 0x41 } },  /* vblendvpd, low bits of the imm8 */
    { 6, { 0xc4, 0xe3, 0xed, 0x4b, 0xcb, 0x40 } },  /* (W 1) */
    { 7, { 0x62, 0xf3, 0x6d, 0x28, 0x25, 0xcb, 0x96 } },    /* vpternlogd ymm, 0x96 */
    { 6, { 0x62, 0xe2, 0xfe, 0x08, 0x38, 0xd9 } },  /* vpmovm2q xmm */
    { 5, { 0xc4, 0xe2, 0x79, 0x17, 0xca } },  /* vptest xmm1, xmm2 */
    { 6, { 0x62, 0xf2, 0xed, 0x08, 0x27, 0xca } },  /* vptestmq k1, xmm2, xmm2 */
    { 5, { 0xc4, 0xe1, 0xf8, 0x98, 0xc9 } },  /* kortestq k1, k1 */
    { 6, { 0x62, 0xf1, 0xed, 0x68, 0x58, 0xcb } },  /* vaddpd, L'L 3 */
    { 7, { 0x62, 0xf3, 0xfd, 0x48, 0x19, 0xdc, 0x04 } },    /* vextractf64x2 from zmm, 4 */
    { 7, { 0x62, 0xf3, 0xed, 0x48, 0x18, 0xcb, 0x04 } },    /* vinsertf64x2 into zmm, 4 */
    { 6, { 0xc4, 0xe3, 0x6d, 0x18, 0xcb, 0x02 } },  /* vinsertf128, 2 */
    { 6, { 0x62, 0xf1, 0x6d, 0x08, 0x14, 0xcb } },  /* vunpcklpd, W 0 */
    { 6, { 0x62, 0xc2, 0xfe, 0x28, 0x38, 0xd9 } },  /* (k1 with a high bit) */
    { 10, { 0x62, 0xe1, 0xff, 0x08, 0x10, 0x05, 0x00, 0x00, 0x00, 0x00 } },  /* vmovsd [rip] */
    { 6, { 0x62, 0xe1, 0xf5, 0x08, 0x54, 0x02 } },  /* vandpd from memory */
    { 5, { 0xc4, 0xe1, 0xf8, 0x92, 0xc8 } },      /* kmovq k1, rax */
    { 5, { 0xc5, 0xed, 0x72, 0xf2, 0x20 } },    /* vpslld ymm by 32 */
    { 4, { 0xc5, 0xed, 0xfe, 0x0b } },    /* vpaddd from memory */
    { 4, { 0xc5, 0xe9, 0xfe, 0xcb } },    /* vpaddd xmm */
    { 5, { 0xc4, 0xe1, 0xed, 0xfe, 0xcb } },    /* (W 1) */
    { 6, { 0x62, 0xf1, 0x6d, 0xa9, 0xfe, 0xcb } },    /* vpaddd under a mask, zeroing */
    { 6, { 0x62, 0xf1, 0xed, 0x29, 0xf4, 0xcb } },    /* vpmuludq under a mask */
    { 6, { 0x62, 0xf1, 0x7e, 0x28, 0x7a, 0xca } },    /* vcvtudq2ps */
    { 6, { 0x62, 0xf1, 0xfe, 0x29, 0x7a, 0xca } },    /* vcvtuqq2pd under a mask */
    { 6, { 0x62, 0xf1, 0xee, 0x28, 0x7a, 0xca } },    /* (vvvv not 0) */
    { 6, { 0x62, 0xf1, 0xfd, 0x28, 0x78, 0x0a } },    /* vcvttpd2uqq from memory */
    { 6, { 0x62, 0xf1, 0xfd, 0x09, 0x78, 0xca } },    /* (of xmm registers, under a mask) */
    { 6, { 0x62, 0xf2, 0xed, 0xc9, 0xb4, 0xcb } },    /* vpmadd52luq under a mask, zeroing */
    { 6, { 0x62, 0xf2, 0xed, 0x28, 0xb4, 0x08 } },    /* vpmadd52luq from memory */
    { 6, { 0x62, 0xf2, 0x6d, 0x28, 0xb4, 0xcb } },    /* (W 0) */
    { 6, { 0x62, 0xf2, 0x6d, 0x29, 0x15, 0xcb } },    /* vprolvd under a mask */
    { 6, { 0x62, 0xf2, 0x6d, 0xa9, 0xb8, 0xcb } },    /* vfmadd231ps under a mask, zeroing */
    { 7, { 0x62, 0xf3, 0x6d, 0x28, 0x1e, 0xcb, 0x05 } },    /* vpcmpnltud */
    { 7, { 0x62, 0xf1, 0x75, 0x28, 0x72, 0xca, 0x20 } },    /* vprold by 32 */
    { 7, { 0x62, 0xf1, 0x75, 0x28, 0x72, 0xc2, 0x07 } },    /* vprord */
    { 6, { 0x62, 0xf2, 0xed, 0x29, 0x15, 0xcb } },    /* vprolvq under a mask */
    { 7, { 0x62, 0xf1, 0xf5, 0x28, 0x72, 0xca, 0x40 } },    /* vprolq by 64 */
    { 5, { 0xc4, 0xe2, 0x55, 0x39, 0xe6 } },    /* vpminsd */
    { 5, { 0xc4, 0xe2, 0xd5, 0x37, 0xe6 } },    /* vpcmpgtq with W 1 */
    { 6, { 0x62, 0xf1, 0x7c, 0x29, 0x10, 0x1f } },    /* vmovups ymm3 {k1}, [rdi], not zeroing */
    { 6, { 0x62, 0xf1, 0x7c, 0xa9, 0x11, 0x1f } },    /* (a store, zeroing) */
    { 6, { 0x62, 0xf1, 0x7c, 0xa8, 0x10, 0x1f } },    /* (zeroing without a mask) */
    { 6, { 0x62, 0xf1, 0x7c, 0x89, 0x10, 0x1f } },    /* vmovups xmm3 {k1} {z}, [rdi] */
    { 6, { 0x62, 0xf1, 0x7c, 0xa9, 0x10, 0xda } },    /* ... of registers */
    { 6, { 0x62, 0xf1, 0xed, 0xa9, 0x58, 0xd9 } },    /* vaddpd ymm3 {k1} {z}, ymm2, ymm1 */
    /* (near the forms of narrow limbs) */
    { 3, { 0x66, 0x89, 0xd8 } },                    /* mov ax, bx */
    { 2, { 0x88, 0xd8 } },                          /* mov al, bl */
    { 3, { 0x40, 0x88, 0x00 } },                    /* (REX not needed) */
    { 2, { 0x88, 0x20 } },                          /* mov byte ptr [rax], ah */
    { 3, { 0xc0, 0xc4, 0x03 } },                    /* rol ah, 3 */
    { 4, { 0x66, 0xc0, 0xc0, 0x03 } },
    { 3, { 0xc0, 0xc0, 0x08 } },                    /* rol al, 8 */
    { 3, { 0xc1, 0xc0, 0x20 } },                    /* rol eax, 32 */
    { 6, { 0xc4, 0xe3, 0x7b, 0xf0, 0xc1, 0x00 } },  /* rorx eax, ecx, 0 */
    { 4, { 0x40, 0x0f, 0xb6, 0x00 } },
    { 4, { 0x66, 0x0f, 0xb7, 0xc0 } },              /* movzx ax, ax */
    { 7, { 0x0f, 0xb7, 0x05, 0x00, 0x00, 0x00, 0x00 } },    /* [rip] */
    { 4, { 0x48, 0x0f, 0xb7, 0xc0 } },              /* movzx rax, ax */
    { 3, { 0x66, 0xf7, 0xd8 } },                    /* neg ax */
    { 3, { 0x40, 0x88, 0xc0 } },                    /* mov al, al */
};

/* Whether vxorps xmm1, xmm1, xmm1 comes before op, of a vector of vec bytes in
 * register 1, in code for model. */
static int
_x86_breaks(unsigned op, int vec, slp_model_t model)
{
    static const uint8_t zero[] = { 0xc5, 0xf0, 0x57, 0xc9 };
    slp_mir_struct m;
    slp_buf_struct b = { NULL, 0, 0 };
    slp_arena_struct a;
    uint32_t d, g;
    slp_mins_ptr x;
    size_t k;
    int res = 0;

    _slp_mir_init(&m);
    _slp_arena_init(&a);
    _slp_mir_reset(&m, SLP_ARCH_X86_64);
    m.model = model;
    d = _slp_mir_vreg(&m, SLP_RC_FPR);
    g = _slp_mir_vreg(&m, SLP_RC_GPR);
    m.vreg[d].reg = SLP_FPR0 + 1;
    m.vreg[g].reg = X86_RCX;
    x = _slp_mir_add(&m, op, 1, op == X86M_VMASKK, (const uint32_t []) { d, g });
    x->vec = (uint8_t) vec;
    x->single = 1;
    _slp_x86_emit(&b, &m, &a);
    for (k = 0; k + sizeof(zero) <= b.len; k++)
        res |= (memcmp(b.data + k, zero, sizeof(zero)) == 0);
    _slp_arena_clear(&a);
    flint_free(b.data);
    _slp_mir_clear(&m);
    return res;
}

/* Labels that only jumps reach are at multiples of 64 bytes, after nops; others
 * are where they fall:  t = 7; L2: jmp L1; L0: ret t; L1: jmp L0. */
static int
_x86_aligns(void)
{
    slp_mir_struct m;
    slp_buf_struct b = { NULL, 0, 0 };
    slp_arena_struct a;
    uint32_t t, l[3];
    int k, ok;

    _slp_mir_init(&m);
    _slp_arena_init(&a);
    _slp_mir_reset(&m, SLP_ARCH_X86_64);
    t = _slp_mir_vreg(&m, SLP_RC_GPR);
    m.vreg[t].reg = X86_RAX;
    for (k = 0; k < 3; k++)
        l[k] = _slp_mir_label(&m);
    _slp_mir_add(&m, X86M_MOVI, 1, 0, (const uint32_t []) { t })->imm = 7;
    _slp_mir_add(&m, SLP_MIR_LABEL, 0, 0, NULL)->aux = l[2];
    _slp_mir_add(&m, X86M_JMP, 0, 0, NULL)->aux = l[1];
    _slp_mir_add(&m, SLP_MIR_LABEL, 0, 0, NULL)->aux = l[0];
    _slp_mir_add(&m, SLP_MIR_RET, 0, 1, (const uint32_t []) { t });
    _slp_mir_add(&m, SLP_MIR_LABEL, 0, 0, NULL)->aux = l[1];
    _slp_mir_add(&m, X86M_JMP, 0, 0, NULL)->aux = l[0];
    _slp_x86_emit(&b, &m, &a);

    /* mov eax, 7; jmp + 118; ...; ret; ...; jmp - 69 */
    ok = (b.len == 133 && b.data[0] == 0xb8 && b.data[5] == 0xe9 && b.data[6] == 118 && b.data[64] == 0xc3
            && b.data[128] == 0xe9 && b.data[129] == (uint8_t) -69 && b.data[132] == 0xff);
    /* (one instruction after the other, all of them known) */
    for (k = 0; ok && k < (int) b.len;)
    {
        char s[96];

        k += (int) _slp_x86_disasm(s, sizeof(s), b.data + k, b.len - k);
        ok = (strncmp(s, ".byte", 5) != 0);
    }
    _slp_arena_clear(&a);
    flint_free(b.data);
    _slp_mir_clear(&m);
    return ok;
}

TEST_FUNCTION_START(slp_x86, state)
{
    uint8_t out[X86_MAX_LEN * NR_GOLDEN];
    unsigned len[NR_GOLDEN];
    slong i;

    memset(out, 0, sizeof(out));
    _x86_encode(out, len);

    /* what waits for the register it writes does so for 0, on the models where it
       would wait (not vpcmpeqd, of ymm registers) */
    for (i = 0; i < 3; i++)
    {
        static const slp_model_t models[] = { SLP_MODEL_GENERIC, SLP_MODEL_ZEN4, SLP_MODEL_GOLDEN_COVE };

        if (_x86_breaks(X86M_VONES, 64, models[i]) != 1 || _x86_breaks(X86M_VONES, 32, models[i]) != 0
                || _x86_breaks(X86M_VMASKK, 64, models[i]) != (models[i] != SLP_MODEL_ZEN4)
                || _x86_breaks(X86M_VMASKK, 32, models[i]) != (models[i] != SLP_MODEL_ZEN4))
            TEST_FUNCTION_FAIL("false dependencies, model %d\n", (int) models[i]);
    }

    if (!_x86_aligns())
        TEST_FUNCTION_FAIL("labels after jumps not aligned\n");

    for (i = 0; i < (slong) NR_GOLDEN; i++)
        if (len[i] != _x86_golden[i].len
                || memcmp(out + X86_MAX_LEN * i, _x86_golden[i].ref, len[i]) != 0)
        {
            unsigned k;

            flint_printf("%s: got", _x86_golden[i].as);
            for (k = 0; k < len[i]; k++)
                flint_printf(" %02x", (unsigned) out[X86_MAX_LEN * i + k]);
            flint_printf(", expected");
            for (k = 0; k < _x86_golden[i].len; k++)
                flint_printf(" %02x", (unsigned) _x86_golden[i].ref[k]);
            TEST_FUNCTION_FAIL("\n");
        }

    /* the disassembler gives LLVM's text, and reads all of it */
    for (i = 0; i < (slong) NR_GOLDEN; i++)
    {
        char t[96];
        size_t m = _slp_x86_disasm(t, sizeof(t), _x86_golden[i].ref, _x86_golden[i].len);

        if (m != _x86_golden[i].len || strcmp(t, _x86_golden[i].as) != 0)
            TEST_FUNCTION_FAIL("disassembled %s as %s (%wd bytes)\n", _x86_golden[i].as, t, (slong) m);

        /* nor more than there is */
        if (_slp_x86_disasm(t, sizeof(t), _x86_golden[i].ref, _x86_golden[i].len - 1)
                    != (_x86_golden[i].len > 1) || strncmp(t, ".byte", 5) != 0)
            TEST_FUNCTION_FAIL("%s decoded from %d bytes\n", _x86_golden[i].as, _x86_golden[i].len - 1);
    }

    for (i = 0; i < (slong) (sizeof(_x86_reject) / sizeof(_x86_reject[0])); i++)
    {
        char t[96];
        size_t m = _slp_x86_disasm(t, sizeof(t), _x86_reject[i].c, _x86_reject[i].len);

        if (m != 1 || strncmp(t, ".byte", 5) != 0)
            TEST_FUNCTION_FAIL("reject %wd taken as %s\n", i, t);
    }

    TEST_FUNCTION_END(state);
}

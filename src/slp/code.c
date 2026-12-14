/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <string.h>
#include "slp.h"

/* Executable memory is mapped writable or executable, never both:
 *
 *  - on macOS on arm64, as MAP_JIT, whose writability is switched per
 *    thread by pthread_jit_write_protect_np;
 *  - on other POSIX systems, by mprotect between writes;
 *  - on Windows, by VirtualProtect.
 *
 * After writing, the instruction cache is made to see the new code. */

#if defined(_WIN32)
# include <windows.h>
# define SLP_CODE_WINDOWS 1
#elif defined(__unix__) || defined(__APPLE__)
# include <sys/mman.h>
# include <unistd.h>
# define SLP_CODE_POSIX 1
# if defined(__APPLE__) && defined(__aarch64__)
#  include <pthread.h>
#  include <libkern/OSCacheControl.h>
#  define SLP_CODE_MAP_JIT 1
# endif
#endif

static size_t
_page_size(void)
{
#if defined(SLP_CODE_WINDOWS)
    SYSTEM_INFO info;

    GetSystemInfo(&info);
    return info.dwPageSize;
#elif defined(SLP_CODE_POSIX)
    long n = sysconf(_SC_PAGESIZE);

    return (n > 0) ? (size_t) n : 4096;
#else
    return 4096;
#endif
}

/* Maps size bytes, writable; NULL on failure. */
static void *
_map(size_t size)
{
#if defined(SLP_CODE_WINDOWS)
    return VirtualAlloc(NULL, size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#elif defined(SLP_CODE_MAP_JIT)
    void * x = mmap(NULL, size, PROT_READ | PROT_WRITE | PROT_EXEC,
                    MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);

    return (x == MAP_FAILED) ? NULL : x;
#elif defined(SLP_CODE_POSIX)
    void * x = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);

    return (x == MAP_FAILED) ? NULL : x;
#else
    (void) size;
    return NULL;
#endif
}

static void
_unmap(void * x, size_t size)
{
#if defined(SLP_CODE_WINDOWS)
    (void) size;
    VirtualFree(x, 0, MEM_RELEASE);
#elif defined(SLP_CODE_POSIX)
    munmap(x, size);
#else
    (void) x;
    (void) size;
#endif
}

/* Makes the mapping writable (w = 1) or executable (w = 0); returns 0 on
 * failure. */
static int
_protect(void * x, size_t size, int w)
{
#if defined(SLP_CODE_WINDOWS)
    DWORD old;

    return VirtualProtect(x, size, w ? PAGE_READWRITE : PAGE_EXECUTE_READ, &old) != 0;
#elif defined(SLP_CODE_MAP_JIT)
    (void) x;
    (void) size;
    pthread_jit_write_protect_np(!w);
    return 1;
#elif defined(SLP_CODE_POSIX)
    return mprotect(x, size, w ? (PROT_READ | PROT_WRITE) : (PROT_READ | PROT_EXEC)) == 0;
#else
    (void) x;
    (void) size;
    (void) w;
    return 0;
#endif
}

static void
_flush(void * x, size_t len)
{
#if defined(SLP_CODE_WINDOWS)
    FlushInstructionCache(GetCurrentProcess(), x, len);
#elif defined(SLP_CODE_MAP_JIT)
    sys_icache_invalidate(x, len);
#elif defined(__GNUC__)
    __builtin___clear_cache((char *) x, (char *) x + len);
#else
    (void) x;
    (void) len;
#endif
}

void
slp_code_init(slp_code_t f)
{
    f->base = NULL;
    f->size = 0;
    f->entry = NULL;
    f->boxed = NULL;
}

void
slp_code_clear(slp_code_t f)
{
    if (f->base != NULL)
        _unmap(f->base, f->size);
    slp_code_init(f);
}

int
_slp_code_set(slp_code_t f, const void * code, size_t len, slong boxed)
{
    size_t page = _page_size();
    size_t size = (FLINT_MAX(len, 1) + page - 1) / page * page;

    f->entry = NULL;
    f->boxed = NULL;

    /* a mapping that is large enough is reused */
    if (f->base == NULL || f->size < size)
    {
        slp_code_clear(f);
        f->base = _map(size);
        if (f->base == NULL)
            return SLP_ERR_UNSUPPORTED;
        f->size = size;
    }

    if (!_protect(f->base, f->size, 1))
        goto fail;
    memcpy(f->base, code, len);
    if (!_protect(f->base, f->size, 0))
        goto fail;
    _flush(f->base, len);

    f->entry = f->base;
    f->boxed = (boxed < 0) ? NULL : (char *) f->base + boxed;
    return SLP_SUCCESS;

fail:
    slp_code_clear(f);
    return SLP_ERR_UNSUPPORTED;
}

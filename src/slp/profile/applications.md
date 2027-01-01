# Applications to benchmark the slp JIT on

A catalog of real-world kernels to measure the JIT against: by domain,
with what to compare with and what bounds the time from below, so that a
C compiler's code is never taken as the target.  p-bench (p-bench.c) runs
those already built; the others are to be added, in the order of the
plan at the end.

Status, in each table:

- **now**: expressible in slp as it is (Z64, CARRY, limbs, doubles and
  floats, Z/nZ, loops, DO, IF, SEL, functions), on both backends unless noted.
  Batches and loops marked independent get vectors, where the ring has them; a
  straight-line program of one instance is done by scalars;
- **needs X**: waits for the compiler feature X (collected in "Compiler
  features these need" below);
- **in p-bench**: built and timed already.

## Bounds

A kernel's time is bounded below by the largest of:

1. **Resource bound**: the operations the best known algorithm must do
   (not those some compiled code does), by unit class, each divided by
   the throughput of that class; and all of them divided by the issue
   width.  For example, a Montgomery product of n limbs by CIOS takes
   2n^2 + n full products.
2. **Recurrence bound**: the longest dependency chain the algorithm
   carries from one iteration (or call, for latency) to the next, times
   its latencies.  Examples: Horner's rule of degree d takes d FMA
   latencies, a carry chain one adc latency per limb, and mod_1 by a
   preinverse a multiply-add chain per limb.
3. **Memory bound**: loads and stores per element over the ports'
   throughput (all kernels here fit in L1 unless said).

The bound is the largest of these on each machine. We report measured
time as a fraction of it. Where a relaxation (SLP_FP_*) allows a faster
algorithm, there are two bounds: the strict one, and the relaxed one
(e.g. Estrin's scheme in place of Horner's, under SLP_FP_REASSOC).

The algorithms named are not always the best for given parameters and
machines (many kernels want algorithms specialised to both); choosing
them is not the point here, but a bound is only as good as its
algorithm, and should name it.

For kernels that vectorize, the scalar bound is not the machine's bound.
Both are given: the JIT has vectors only for batches and for loops marked
independent, and elsewhere a C compiler that vectorizes may legitimately beat it.
Under strict
IEEE no C compiler may reassociate a floating-point reduction, so the
fair comparisons are:
- strict slp against clang/gcc -O3;
- relaxed slp against -O3 with the matching -ffast-math pieces
  (-ffp-contract=fast, -fassociative-math, ...).

Two numbers would make this automatic in p-bench (to add):
- the problem's bound, given with each kernel as op counts and chain
  lengths;
- the bound of the code the JIT made, counted from its MIR, which
  separates a poor schedule from a poor instruction choice.

Machine parameters (scalar), to confirm by microbenchmark before use
where marked published:

| | Apple M4 (P-core) | Zen 4 (ifma) | Golden Cove class (odefix) |
|---|---|---|---|
| 64x64 multiplies | 3/cy, any mix of mul/umulh (measured); lat 3 (published) | mulx ~1/cy (measured 1.1 ticks), mul 0.9, imul 0.8 | 1/cy (published) |
| carry ops | flag-setting adds ~4/cy (measured); one carry flag | adc lat 1 | adc/adcx/adox on ports 0 and 6 only (measured) |
| integer ops | ~6/cy in all (measured) | 6-wide dispatch | issue 6 uops/cy (measured) |
| FP FMA | 4/cy (published); lat: fadd 2, fmul 3, fma 3 (measured) | 2/cy on 2 pipes, fadd on 2 others (published); lat: fadd 3, fmul 3, fma 4 (measured) | 2/cy, lat 4 (published) |
| loads / stores | 3 / 2 per cy (published, Firestorm) | 3 / 2 per cy (published) | 3 / 2 per cy (published) |

On M4 a limb product (mul + umulh) costs at least 2/3 cy, and a kernel's
resource bound is max(muls/3, flag ops/4, all ops/6).

## 1. Multiple-precision integers (limbs)

Domains: bignum arithmetic (FLINT, GMP), computer algebra, cryptography,
zero-knowledge provers.  Hand-written assembly is the reference
throughout, and C compilers are typically well behind it.

| Kernel | Where it is used | Reference | Bound's dominant term | Status |
|---|---|---|---|---|
| add_n, sub_n, mul_1(c), addmul_1(c), dot, horner, mul/sqr/mullo/mulhi/sqrlo/sqrhi of 1..16 limbs | everything above | GMP, FLINT asm | carry chain (x86 adc lat 1/limb), products | in p-bench |
| submul_1 | division, gcd | GMP | as addmul_1 | in p-bench (two forms) |
| addmul_2, mul_basecase rows by 2 | GMP's mul_basecase on most CPUs | GMP | n^2 products; half the loads/stores of addmul_1 rows | in p-bench (addmul_2) |
| lshift, rshift, addlsh1_n, rsh1add_n | division normalisation, sqrt, Toom interpolation | GMP | shift units (M4: units 5/6, extr unit 6 only, on M1) | in p-bench (lshift) |
| cnd_add_n, cnd_sub_n, cnd_swap | constant-time crypto (mpn_sec_*) | GMP, OpenSSL | carry chain | now |
| divrem_1 / mod_1 by a preinverse (Möller–Granlund) | radix conversion, divisibility, multi-modular | GMP, FLINT | recurrence: ~2 mul latencies + adds per limb | in p-bench (by mulfull) |
| mod_1s_4p (several limbs per step) | as above, long operands | GMP | products, as the chain is broken | now |
| divexact_1, bdiv_q_1 (Hensel) | exact division, gcd cofactors | GMP | recurrence: mul + sub latency per limb | in p-bench (divexact_1, d odd) |
| redc_1, Montgomery multiply of 4, 6, 8, 12 limbs (CIOS, FIOS) | P-256, secp256k1, BN254 (4), BLS12-381 (6), RSA/DH (16..64) | blst and mcl (asm), fiat-crypto (C, the clang/gcc case), OpenSSL | 2n^2 + n products | in p-bench (BLS12-381 r and p, 4 and 6 limbs, against blst) |
| 2^255 - 19 field mul/sqr, radix 2^64 and 2^51 | X25519, Ed25519 | OpenSSL asm, donna/ref10 C | ~n^2 products + reduction | in p-bench (radix 2^64) |
| P-256 Solinas reduction | ECDSA | OpenSSL ecp_nistz256 asm | adds/carries | now |
| Poly1305 block (130 bits mod 2^130 - 5) | TLS, WireGuard | OpenSSL scalar asm | ~6 products per 16 bytes | in p-bench (one block at a time) |
| sumdiff_n; butterflies mod 2^(64n) + 1 | Schönhage–Strassen (FLINT fft) | FLINT | carry chains | now |
| gcd_11, gcd_22 (binary), hgcd2 / Lehmer step | gcd, gcdext, rational reconstruction | GMP, FLINT hgcd2 | recurrence of a data-dependent loop | now |
| get_str basecase (divide by 10^19 per limb) | printing | GMP | as mod_1 | now |
| n_sqrt, n_cbrt, isqrt of 2 limbs | perfect powers, factoring | FLINT | sqrt latency + correction | now |
| nfixed dot products (signed fixed point of n limbs) | nfloat/arb matrix products | FLINT nfloat | n products per term | now |

## 2. Word-size modular arithmetic (Z/pZ, p < 2^64)

Domains: polynomial and matrix arithmetic over finite fields (FLINT nmod,
n_fft), multi-modular algorithms (CRT), primality and factoring, FHE,
zero-knowledge proof systems.  They can be written over Z/nZ
(gr_ctx_init_nmod and the like, and gr_ctx_init_mpn_mod for n of several
limbs), with the reductions left to the compiler, or as explicit Z64 or limb
formulas.

| Kernel | Where it is used | Reference | Bound's dominant term | Status |
|---|---|---|---|---|
| scalar times vector: Barrett (n_mulmod2_preinv), Shoup (fixed multiplier), Montgomery | nmod_vec, nmod_poly | FLINT `_nmod_vec_scalar_mul_nmod(_shoup)` | 2-3 high products per element | in p-bench (Shoup, against FLINT) |
| dot product with delayed reduction (1, 2 or 3 limbs of accumulator by p's size) | nmod_mat, nmod_poly | FLINT `_nmod_vec_dot` (with its AVX2 variants) | 1 product per element (scalar) | in p-bench (2 and 3 limbs, and over Z/nZ by scalars and vectors, against FLINT) |
| NTT butterflies (Harvey's lazy reduction, Shoup twiddles), radix 2 and 4; straight-line NTT of 16..64 | n_fft, nmod_poly mul, FHE (SEAL, OpenFHE, Intel HEXL), ZK | FLINT n_fft, HEXL (AVX-512) | 1 Shoup product per butterfly | in p-bench (a radix-2 layer's loop) |
| Goldilocks (2^64 - 2^32 + 1) mul and NTT | Plonky2 and other provers | plonky2 (Rust) | 1 full product + special reduction | in p-bench (mul) |
| BabyBear, KoalaBear, Mersenne-31 mul and NTT (31-bit, Montgomery 32-bit) | Plonky3, SP1, RISC Zero | Plonky3 (NEON, AVX2, AVX-512) | one 32x32 product per element | in p-bench over Z/nZ for n = 998244353, on vectors (b_zmul30, b_zntt30); Plonky3 is not compared with |
| n_powmod, strong probable-prime test, BPSW for 64-bit n | n_is_prime, n_factor | FLINT ulong_extras | recurrence: 64 x (mulmod latency) | in p-bench (n_powmod, against FLINT) |
| ECM stage 1 (Montgomery ladder mod n of 1-2 limbs) | n_factor_ecm, fmpz_factor_ecm | FLINT | recurrence per ladder step, throughput across curves | now |
| n_invmod, n_gcdinv | everything modular | FLINT | data-dependent loop | now |
| Horner mod p, schoolbook polynomial mul with delayed reduction, multipoint evaluation leaves | nmod_poly | FLINT | 1 product per term | now |
| CRT of 2-3 primes | multi-modular, fft_small | FLINT | few products per word | now |
| small nmod_mat blocks, matrix-vector mod p | linear algebra, Gröbner bases (msolve) | FLINT, msolve (AVX2) | n^3 products | in p-bench (4 x 4) |

## 3. Floating point used for exact arithmetic

Domains: FFT-based integer and polynomial multiplication, exact linear
algebra over small primes, the floating-point side of modular arithmetic.

| Kernel | Where it is used | Reference | Bound's dominant term | Status |
|---|---|---|---|---|
| sd_fft butterflies: doubles mod p ~ 2^50, mulmod by FMA (q = round(a b p^-1), r = fma(a, b, -q p)) | fft_small: fmpz/nmod_poly/mpn mul | FLINT fft_small (hand-vectorised, machine_vectors) | FMAs per butterfly | now |
| dot mod p in doubles (p < 2^26, exact sums, then one reduction) | FFLAS-FFPACK, nmod_vec dot_u52 | FLINT dot_u52, FFLAS | 1 FMA per element | now |
| complex double FFT for integer multiplication | mpn_mul_complex | FLINT mpn_extras | FFT flop count | now |
| exact integer matrix products in doubles | fmpz_mat via d_mat | FLINT | n^3 FMAs | now |
| LLL size reduction with double Gram–Schmidt | fmpz_lll | FLINT d_lll | FMAs | now |

## 4. Floating point (IEEE doubles and floats)

Domains: numerical linear algebra, elementary functions, accurate
summation, computational geometry, signal processing, simulation,
finance, graphics, machine learning.

| Kernel | Where it is used | Reference | Bound's dominant term | Status |
|---|---|---|---|---|
| dot, axpy, scaled nrm2, gemv | BLAS 1/2 | OpenBLAS, BLIS | FMA throughput (scalar) or memory | dot in p-bench |
| GEMM micro-kernel (mr x nr block of FMAs) | BLAS 3, ML | BLIS/OpenBLAS asm micro-kernels | FMA throughput | now |
| polynomial evaluation: Horner vs Estrin, degree 6..20 | libm kernels (CORE-MATH, SLEEF, musl) | clang/gcc of the same C | strict: d FMA latencies; relaxed: ~log2 d of them | in p-bench (degree 15) |
| exp, log, sin/cos in full: range reduction, table, polynomial | libm | CORE-MATH, glibc | ~a few FMA latencies + table load | now |
| TwoSum, FastTwoSum, TwoProd (FMA); Kahan and Neumaier sums; Sum2, Dot2 (Ogita–Rump–Oishi); compensated Horner | accurate numerics; a test of the exact bit, since -ffast-math breaks them | the same C under clang/gcc -O3 | flops; recurrence of the running sum | Dot2, compensated Horner in p-bench |
| double-double and quad-double add/mul/div/sqrt, dd dot and Horner | high-precision numerics | QD, CAMPARY | flops per operation | dd mul in p-bench |
| orient2d/3d, incircle, insphere (filter, then exact expansions) | CGAL, Delaunay meshing | Shewchuk's predicates.c | flops of the filter | orient2d's filter in p-bench (IF for the exact stage) |
| complex FFT codelets of 4..64 points (straight-line) | FFTW, signal processing | FFTW's genfft scalar codelets compiled by clang/gcc; FFTW's SIMD codelets | genfft's operation counts | radix-2 8 and 16 points in p-bench (genfft's split radix to add) |
| stencils (2D 5-point, 3D 7-point), FIR filters | PDE solvers, DSP | the same C | FMAs or memory | now |
| biquad IIR, Goertzel | DSP | the same C | recurrence: 2 FMA latencies per sample | now |
| N-body forces (1/sqrt r^2), with relaxed approximate reciprocal sqrt | astrophysics, molecular dynamics | the same C | sqrt/div throughput | now (strict); needs an approximate rsqrt op relaxed |
| SpMV in CSR (indirect loads) | sparse linear algebra | MKL, the same C | memory | now |
| Black–Scholes | finance | the same C with libm | exp/log/erf | in p-bench (b_bschol) |
| interval and ball arithmetic (radius updates rounded up) | arb/mag, validated numerics | FLINT mag, arb | flops + rounding | now by nextafter on the bits; needs directed rounding to match |
| fixed ODE steps (RK4 on Lorenz etc.), forward-mode AD (dual numbers, Taylor jets) of a fixed expression | ODEs, optimisation | the same C | flops | now |
| small MLP layer (gemv + ReLU = max) in floats | ML inference | the same C, oneDNN | FMAs | now; needs float16/bfloat16 for those |
| 4x4 transforms, quaternions, 3x3 SVD by Jacobi rotations | graphics, robotics | the same C | flops | now |
| de Casteljau / de Boor evaluation, Newton polishing of polynomial roots | CAD, root finding | the same C | recurrence of FMAs | now |

## 5. Fixed-point arithmetic

Domains: embedded DSP and audio codecs, multi-limb fixed point in
arbitrary-precision libraries.

| Kernel | Where it is used | Reference | Bound's dominant term | Status |
|---|---|---|---|---|
| Q15/Q31 FIR, biquad, FFT | CMSIS-DSP, audio codecs (Opus, AAC fixed-point builds) | CMSIS-DSP (NEON) | multiply-accumulates | needs saturating and rounding-doubling ops (sqrdmulh), and vectors of 16-bit limbs |
| CORDIC sin/cos/atan | embedded, FPGAs | the same C | recurrence: shift-add per bit | now |
| multi-limb fixed point: nfixed dots, arb's Taylor series kernels in limbs | nfloat, arb exp/sin | FLINT | products per term | now |
| fixed-point Newton reciprocal and rsqrt (n_preinvert_limb, recip_small) | division, sqrt | FLINT, GMP | recurrence of products | now |

## 6. Extensions: fields, polynomials, matrices, series, curves

Domains: pairing-based and elliptic-curve cryptography, finite fields of
small degree, computer algebra over the base rings above.  These are
large straight-line programs: good stress tests for register allocation
and scheduling.

| Kernel | Where it is used | Reference | Bound's dominant term | Status |
|---|---|---|---|---|
| F_p^2, F_p^6, F_p^12 mul/sqr, cyclotomic squaring, Frobenius over 4- and 6-limb Montgomery fields | BN254, BLS12-381 pairings | blst, mcl | base-field products (Karatsuba counts) x Montgomery bound | in p-bench (F_p^2 and F_p^12 mul of BLS12-381, on limbs and over mpn_mod, against blst) |
| elliptic-curve point add/double (Jacobian, projective; EFD formulas), Montgomery ladder | ECDSA, X25519, MSM in ZK, ECM factoring | blst, OpenSSL, FLINT ECM | field products per EFD counts | in p-bench (G1 doubling, on limbs and over mpn_mod, against blst) |
| fq_nmod multiply (polynomial mul + reduction mod the defining polynomial), degree 2..16 | finite fields of prime power order | FLINT fq_nmod | d^2 (or Karatsuba) word products + reduction | in p-bench (d = 4, 8, against FLINT) |
| GF(2^8) arithmetic by tables (Reed–Solomon encoding) | storage, coding theory | ISA-L | table loads | now (limbs of 8 bits); needs table lookups in vectors (pshufb/tbl) to compete |
| polynomial mul of fixed degree (schoolbook, Karatsuba d = 4..32) over Z/p, doubles, limbs; division by a monic polynomial; Taylor shift | nmod_poly, fmpz_poly, arb_poly basecases | FLINT | products | now |
| fixed n x n matrix products (n = 2..8), determinants (Bareiss over Z, LU over floats), 4x4 inverse, 3x3 symmetric eigenvalues | linear algebra, graphics | FLINT, Eigen fixed-size | n^3 products | in p-bench (4 x 4 products over Z/p and doubles) |
| truncated power series inverse, exp, log by Newton, fixed length | gr_series, nmod_poly | FLINT | products | now |
| quadratic fields, Gaussian integers of a word | nf_elem, fmpzi | FLINT | products | now |
| Hensel lifting mod p^k of a word | padic, factoring | FLINT | products | now |

## 7. Integers and bits (Z64)

Domains: hashing, random number generation, symmetric cryptography,
sorting, encoding, game search.

| Kernel | Where it is used | Reference | Bound's dominant term | Status |
|---|---|---|---|---|
| SipHash-2-4, xxHash64/XXH3 scalar, wyhash, MurmurHash3 finaliser | hash tables, networking | the same C (wyhash, xxHash) | ARX recurrence per round | in p-bench (SipHash) |
| splitmix64, xoshiro256**, PCG64 (128-bit LCG), Philox4x32-10, Threefry | Monte Carlo | the same C | recurrence of the state update | in p-bench (xoshiro256**, PCG64) |
| Keccak-f[1600] | SHA-3, SHAKE | XKCP (asm) | ~ 25 lanes x 24 rounds of xor/andn/rotate | in p-bench |
| SHA-512, BLAKE2b (64-bit) | hashing | OpenSSL asm | ARX per round | now |
| ChaCha20, SHA-256, BLAKE2s, BLAKE3 (32-bit lanes) | TLS, hashing | OpenSSL asm | ARX per round | in p-bench (ChaCha20, SHA-256; batches of both on vectors); needs SHA instructions to compete for one message |
| AES, GHASH, CRC32 | TLS, storage | OpenSSL, zlib-ng | the instructions | needs AES/PMULL/PCLMUL/CRC instructions |
| sorting networks of 4..32 elements, median of k (branchless min/max), on Z64 and doubles | sorting, image filters | the same C, vectorised networks | comparators x (min + max) | in p-bench (16 limbs) |
| prefix sums, delta decoding | databases, compression | the same C | recurrence: 1 add per element | now |
| division by constants (multiply-high magic numbers) | everywhere | libdivide | 1 high product + shifts | in p-bench (by 7) |
| magic-bitboard move generation (mul, shift, table load) | chess engines (Stockfish) | the same C | products and loads | now |
| varint/LEB128 decode, base64 encode/decode | protobuf, serialisation | simdutf, the same C | bytes per cycle | now (limbs of 8 bits); needs vectors of these to compete |
| popcount-based kernels (Hamming distance, bit-sliced logic) | similarity search, bioinformatics | the same C | popcount throughput | now |
| Morton (Z-order) encoding | spatial indexing | the same C with pdep | pdep | needs pdep/pext (or slow shift networks now) |

## Compiler features these need

### Next

What is open as of 2027-01-01 after functions and iterations in turns, the first
of these first:

1. **The estimates with what was learnt from iterations in turns**: the three changes
   made for these (the window, chains that wait for units too, and the rate of
   instructions from outside the first cache; see "Iterations in turns") are used for that
   choice alone.  They may make the choice between scalars and vectors, and of W, better
   too.
2. **Zen 4**: iterations in turns, functions, and the choice which of them are called are not
   timed there.  Until they are, the constants for iterations in turns are those of Golden Cove.
3. **Inputs that a function leaves intact** given back as further results, so that the caller need
   not save them, or load them again, after the call.
4. **Functions of more than 254 arguments or results**, which are now put in place of their
   calls.  Not urgent, as most have fewer (see "functions" below).

Only if a kernel needs them: versions of a function that do several iterations of the loop
that calls it, by scalars and then by vectors, and W = 3 for iterations in turns.

### By feature

The features the kernels marked "needs" wait for, with the kernels each one opens up:

- **SIMD lanes** (NEON/SVE, AVX2/AVX-512): every vectorisable table entry
  above: dot, gemv, GEMM, NTT, sd_fft, CMSIS, 32-bit fields, ML.  (Done for doubles,
  floats, and limbs of 32 and 64 bits, and so for Z/nZ with n of one limb: NEON, and 256
  bits on x86-64, or 512 on Golden Cove, on Zen 4 where a plan estimates that to be better, or if
  the target asks for them (vector_bits); see "SIMD and batching: what is left" below.)
- **narrow integer types and arrays (8, 16, 32 bits)**: 31-bit fields,
  Q15/Q31, ChaCha/SHA-256/BLAKE3, byte codecs, GF(2^8).  (Done: limbs of
  8, 16 and 32 bits, one width a program, and their arrays; those of 8 and 16 have no vectors.)
- **bit operations**: pdep/pext (rotations, ctz and popcount
  done; andn and bic are never made, see below).
- **casts between a float and its bits; round to nearest, floor, ceil**:
  libm functions, sd_fft's mulmod, nextafter.  (Done.)
- **directed rounding modes**: interval and ball arithmetic.
- **fixed-point ops**: saturating add/sub, rounding doubling high
  multiply, rounding shifts.
- **approximate reciprocal and rsqrt (relaxed)**: N-body, graphics.
- **carry-less multiply, AES, SHA, CRC instructions**: GHASH, AES-GCM,
  CRC32, binary fields.
- **float16 and bfloat16**: ML inference.
- **divisions and remainders chosen by the divisor** (see "Division by
  divisor" below): divisions by constants, divrem_1 and mod_1, a modular
  ring's reductions.
- **a modular ring as MAIN** (Z/pZ, with mulmod and lazy reduction built
  in): section 2 written as ring arithmetic, and extensions of it.  (Done, for n
  of one limb and of several.)
- **calls**: kernels that use libm or each other.  (Done for functions of the
  program itself, see "functions" below; not for code from elsewhere.)

Found by the kernels in p-bench, in code the compiler can already make
(not yet done):

- **interleaving the copies of an unrolled loop**: they are scheduled one
  after the other, so a body that is one long dependency chain (strict
  Horner, compensated Horner: 75 to 90 cycles an element) overlaps only
  as far as the out-of-order window reaches.  dhorner takes 9.2 cycles
  an element on M4 against its scalar bound of 7.5 (Zen 4: 22.2 against
  7.5), comphorn 47 against 37.5 (Zen 4: 93 against 52.5).  Done only over Z/nZ with n of
  several limbs, for independent loops (see "Iterations in turns" below).
- **several accumulators for a relaxed reduction**: done, by vectors, for
  loops marked independent (see "Sums across lanes" below), which ddot_r is
  not: it takes 1.7 cycles an element on M4 against 0.37 for clang.
- **delayed reduction recognised**: done for programs over Z/nZ, for n < 2^(W - 2) on
  limbs of W bits (2026-12-28, see "Values below multiples of n" below).  For n of
  several limbs (mpn_mod): done for sums in one block and those carried by loops
  (see "Residues of several limbs" below).
- **reassociation that weighs throughput** (dmat_r, see "Extension
  kernels in p-bench").
- **variable shift counts tested once**, **subtractions in product carry
  chains**, **selects or branches for rare corrections** (see "Limb loops
  of step 4 in p-bench").
- **x86 loop ends by dec and jnz** on Zen 4, where a loop with a mulx ends by jrcxz even if
  no flags live across the back edge, and the order of products there (see "nmod
  kernels in p-bench").
- **large blocks as subroutines**: all lanes of a block of a fixed layout are done in
  one body, which for W = 64 may be larger than the instruction cache (see
  "Batch kernels in p-bench").  Find the subroutines that are of most use, such that the
  code fits in the cache: functions are only those that the user marks, and are put in place of
  their calls in programs with values of several lanes.
- **functions** (see "Functions" in slp.h), marked by the user for now, in steps: (1) the IR, and
  their code in place of each call: done; (2) calls, over the limb rings: done
  (SLP_CALLS_ALWAYS); (3, done: 9407 -> 5460 cycles) F_p^12 on limbs timed on Golden Cove;
  (4) programs over Z/nZ, with the ranges of arguments and results for each function; (5) the choice
  between calls and code in place, by the instructions executed and the code that misses the
  caches (trace.c, SLP_CALLS_DEFAULT), and words for calls used as the slots of values (share.c): done; (6a) several
  iterations of a loop without calls in turns, over Z/nZ with n of several limbs: done (see "Iterations in
  turns" below); (6b), only if a kernel needs it, for a function called in a loop, versions of it
  that do several iterations: first of scalars, interleaved, then of vectors, with the function
  itself for the rest; then other representations of its arguments and results (digits of another
  radix), each chosen once for all calls.  Floats, in FPRs, can come at any time.
  Of 168 products in towers over Z/nZ, with various functions marked (2027-01-01), the code chosen takes on average
  0.97 of the better of no calls and all calls on Golden Cove and 0.99 on the M4 (no calls: 1.12 and
  1.14; all calls: 1.06 and 1.14).  It is 1.3 on the M4 where both ways have about 500 KB of code: what a
  miss takes there is not a constant.  Zen 4 is not timed.  Compiling takes 1.3 to 1.4 times as long as without
  calls on average, and up to 4 times.
  Words as slots (share.c) then save 1.5 % of the time on Golden Cove where they change the code, 7 % at best (F_p^12 over
  n of 6 limbs with F_p^2 and F_p^6 products called: 7025 -> 6870 cycles), and 1 % on the M4.  Programs and functions
  with loops or ifs are left out.
  To do: an argument in a register that the function does not write, or that it only moves, is
  still saved by the caller, or loaded again, if it is needed after the call.  It could be one
  more result of the call.
  To do: a sum that a loop carries, given to a function in the loop, bars that argument from
  being wide in all calls.
  To do, not urgent: calls with more than 254 arguments or results, counted in limbs over
  Z/nZ with n of several limbs.  The counts nr_in and nr_out of an instruction are bytes, and so
  such functions are put in place of their calls (_slp_lower_mpn_fits).
- **one-limb sums in several registers**, added at the end (zdot21_m, see
  "Programs over Z/nZ in p-bench"): done only by vectors, of 32-bit limbs.
- **constants of straight-line code**: made once since 2026-12-29 (_slp_isel_constants), if by
  two instructions or more, or of 64 bits on x86-64, with no label or end of a loop
  between.  mat_nmod 4 0.80 of the time on M4 and 0.88 on Zen 4, fq_mul 8 0.84 on M4, dfft 16
  0.73 on Zen 4.  zmul62 takes 1.12 on Zen 4 in p-bench, but the same as before when its
  loop is timed alone: not explained.  On x86-64 a constant spilled is made again; a slot
  instead gave shorter code, and no gain.
- **andn and bic from not and and**, and **fewer spills of many live
  values on x86**, the pointers to arrays among them (keccak, see
  "Integer kernels in p-bench").

For choosing between ways of doing the same (radices, SIMD or general
registers, the divisions below), for an objective of latency or of
throughput:

- **costs measured at run time**: we cannot have tables for every model, nor
  for those to come.  slp_compiler_measure (costs.c) measures the host by loops
  that the JIT makes, scalars and each size of vectors, if it is asked to, and
  the compiler then goes by that for its host; slp_compiler_fprint_costs and
  slp_compiler_fread_costs keep it in a file (`p-cost save FILE`, and
  `SLP_BENCH_COSTS=FILE` for p-bench).  Without that: the tables, and the
  generic one for models that have none.  Takes 5 seconds on the M4, 25 on the Xeon
  and 53 on Zen 4, with vectors of limbs of 32 and 64 bits (2026-12-27).  For the 7 float batch kernels slp_plan then chose as by the
  tables, or as well, but for b_bschol (3% slower on the M4) and, after one of
  two measurements on Zen 4, b_bschol and b_raytri (17% and 18%, vectors of 256
  bits).  This is with the fewest lanes estimated within 5% of the best; with
  10%, b_lorenz and b_biquad got half the lanes on the Xeon, and were 36% and
  25% slower.  Not measured:
  divisions of two limbs by one, the window, the registers and the cost of a
  branch.  The units of scalars and those of vectors are measured apart, and
  may not be numbered alike.  An op that keeps two units busy at once (rounding
  on the Xeon) is taken to need one.
- **a better cost model** (cost.c), by more precise figures or by a better
  scheme.  The W it chose, against the best one, for some 70 kernels in
  doubles and floats, half of them with ifs (2026-12-23): 3% slower on
  average on the M4; on Zen 4 3% and 4% (vectors of 256 and 512 bits), and
  7% with AVX2 alone (with the table before the present one); on a Xeon Gold
  6538Y+ 9% and 11%.  (Measured before slp_if_prob and before ifs on
  scalars were charged for mispredicted branches, which changed little on
  these.)  Known to be off:
  - how likely a condition is: the arms of an if count half each, and one
    is run only if a lane takes it (ANY, _slp_guards) where that pays off on
    average over all probabilities, from 20 cycles on.  4 divisions of
    doubles in 5% of the iterations then take 0.24 (Zen 4) and 0.19 (Xeon)
    of what they did with vectors of 256 bits, but on the Xeon with 512
    bits still 1.3 times as long as scalars do; and an arm of 20 cycles
    that some lane takes half of the time, at random, takes up to about
    twice as long as if always run.  slp_if_prob says how likely it is, and
    this is then weighed by it, the lanes taken to be independent.
    Still missing: a profile to get it from, and lanes that go the same way
    more often than by chance;
  - mispredicted branches: 40 cycles for an if by an ANY, and 24 (M4), 33
    (Zen 4) and 27 (Xeon) for one on scalars, with the wait for what it
    depends on.  An if of which nothing is said is taken to be mispredicted a
    quarter of the time, unless its condition stays the same in the loop: too
    often for data that the machine can predict, and too rarely for random
    data where it is taken half of the time;
  - divisions on the M4: for 4 divisions of doubles in an if, W = 2 is
    chosen, with 2.7 to 2.8 cycles an element, where W = 16 takes 2.0 to 2.2
    (with the arm always run).  The estimates are within 10% of each other,
    and the least W of such is taken (not looked into);
  - on the Xeon with 512 bits, 4 divisions and a store in an arm taken 5% of
    the time take 4.9 cycles an element with W = 8, chosen, and 4.0 as
    scalars; on Zen 4 with 512 bits, a hint of 20% makes 4 divisions take
    1.18 times as long as without one;
  - 16 registers of doubles on the M4 take up to 1.31 times as long with such
    an if as without, even where it is always taken (not looked into; such a
    W is not chosen);
  - a sum of squares of 32 terms, then a square root, on Zen 4 with AVX2
    alone (up to 1.9 times slower; not looked into);
  - ops of several instructions count on one set of units, not on each;
  - programs with more live values than registers on the Xeon (up to 1.3
    times slower);
  - a limit on an op that is not its units' (vucomisd: any of two, but one
    a cycle);
  - Intel models other than Sapphire and Emerald Rapids have no table of their own, and
    get Golden Cove's without AVX-512, and Zen 4's with it.
- **which x86 vectors to use by default**: 512 bits on Golden Cove, 256
  elsewhere, Zen 4 among them, which does 512 in two halves.  With 512, 54
  kernels in doubles and floats were 10% (arrays aligned to 64 bytes) and
  18% (not aligned) faster on Zen 4 and 29% and 23% on the Xeon, by the
  geometric mean, and at worst 1.2 times slower.  Older Intel models, which
  may lower their clock for them, were not measured.

### SIMD and batching: what is left

Done (2026-12-23): batches of doubles and floats in AoSoA layout (slp_plan,
slp_batch), the lanes in vectors of NEON, AVX2 or AVX-512 (_slp_widen,
_slp_split), ifs that lanes take differently as SELs, arms skipped if no lane
takes them, W chosen by cost.c.  Loose threads, besides those of the cost
model above:

- **vectors of integers**: limbs of 32 bits are in vectors, but for CLZ,
  CTZ, POPCNT and divisions, and limbs of 64 bits (2026-12-26) but for these, and for
  products on arm64; Z64 and limbs of 8 and 16 bits are done lane by lane, so batches of them
  gain nothing from SIMD.  Programs over Z/nZ are lowered to limbs once widened: to
  those of 32 bits if n is less than 2^32 and the elements of all arrays have at most
  32 bits in memory, of the ring of 64 bits too, else to those of 64.
- **the width of the elements of Z/nZ**: it should not matter whether a
  program is over nmod, nmod32, nmod16 or nmod8: only the modulus should have
  to be given.  Whether elements are padded, to leave room for sums reduced
  late, or packed, for more lanes, is then for the compiler to choose, by
  the layouts of the arguments.  In memory, elements may have 8, 16 or 32 bits
  if n fits (2026-12-25), but the caller has to say so (slp_arr_word, or
  slp_plan_word and slp_plan_fix for a plan), or slp_plan chooses it, if it knows
  how large the arrays are, and for the ring of 64 bits also takes 32 if that is
  estimated to be faster, as vectors mostly are (2026-12-26, see "The width chosen"
  below).  So for a plan nmod and nmod32 are the same, if n is less than 2^32, but for
  how scalars are passed and what slp_plan_word(plan, 0) falls back to; slp_compile
  takes elements as the ring has them, unless slp_arr_word is said.  Scalars
  are computed with in 64 bits in any case.  lower.c takes n and
  the width of a limb, and has the reductions for limbs of 64 and 32 bits
  (nmod and nmod32), the latter all by ops that vectors have.
- **limbs of 64 bits**: products are made of four of 32 by 32 bits on x86-64 (low ones
  by vpmullq with AVX-512), and lane by lane on arm64, where that takes less time (a
  full one 1.45 cycles a lane on the M4, for 2.08 by pieces).  For n near 2^62 and on
  scalars are reduced by UDIVREM_2BY1, and vectors by Barrett's reduction with two
  corrections, or that division written out where these do not do, as for n > 2^63.
  Sums of two products or more for n < 2^62 are kept in columns of products of halves
  of them (see lower.c).  Where a loop carries sums with products, they are of halves for
  every n, each column in a sum mod 2^64 and one of high halves, with no carries: 16
  operations a product for n < 2^63, or 18.  A loop not known to run less than about 2^31
  times is cut into blocks, reduced one by one.  In straight-line sums for greater n the
  products are still made whole.

  With AVX-512 IFMA and n of 33 to 50 bits, and many of 51, vectors are also lowered with
  products of 52 bits (vpmadd52luq and vpmadd52huq, see lower.c), and the one of the two
  estimated to take less time is kept.  Since 2026-12-27 the others are not even tried for
  products in loops on whole registers, if no lanes are put in or taken out there
  (_slp_ifma_best): the kernels are as fast by p-bench (but zdot50_v for n = 256 on the
  Xeon, 0.52 for 0.48, though its code is the same), and compile times are 0.39 to 0.52 of
  what they were for zdot50_v, b_zmul50 and b_zaxpy50, and 0.8 to 0.9 for other batches.
  Doubles are still tried where vectors are put together from single elements.  Sums of
  products of 52 bits, of a loop too, are two words, of the
  low halves and of the high ones: 2 operations a product, and a reduction every 2^11
  iterations.

  For 2^32 < n < 2^50, programs with products of vectors are lowered to doubles too
  (_lower_doubles), as another of these ways: elements are words in memory, made doubles after
  each load.  Each product has a quotient of its own, but a sum of them,
  of a loop too, is only corrected at its end (or after every 2^k iterations).

  Cycles an instance by p-bench (2026-12-27; b_zadd60 and so on: 4 sums, products or
  fmas, a dot product of 4 terms, a polynomial of 4 coefficients, 7 sums and a
  product, and b_zdotn a dot product of 32 terms by a loop of any length; n = 2^60 - 93, 2^63 - 25 and the first prime above 2^63), for one lane ->
  as slp_plan chooses:

  | | Zen 4: 60 | 63 | 64 | Golden Cove: 60 | 63 | 64 |
  |---|---|---|---|---|---|---|
  | b_zadd | 6.16 -> 1.34 | 6.20 -> 1.34 | 7.75 -> 1.95 | 6.11 -> 0.99 | 6.11 -> 0.98 | 6.78 -> 1.52 |
  | b_zmul | 20.1 -> 11.6 | 25.2 -> 11.2 | 23.0 -> 14.7 | 14.9 -> 11.0 | 19.8 -> 10.9 | 16.6 -> 13.8 |
  | b_zaxpy | 24.8 -> 13.4 | 29.1 -> 13.0 | 26.3 -> 16.8 | 16.8 -> 12.6 | 23.2 -> 12.4 | 19.0 -> 15.5 |
  | b_zdot | 11.3 -> 5.5 | 14.4 -> 9.4 | 16.8 -> 12.6 | 7.7 -> 5.3 | 10.4 | 13.5 |
  | b_zeval | 22.4 -> 13.1 | 17.7 -> 12.7 | 21.8 -> 17.2 | 16.9 -> 12.7 | 15.9 -> 12.5 | 19.8 -> 16.1 |
  | b_zdotn | 101 -> 44.7 | 100 -> 44.7 | 98.5 -> 46.1 | 79.5 -> 43.9 | 79.5 -> 43.1 | 78.2 -> 44.3 |
  | b_zsum | 15.3 -> 5.9 | 17.5 -> 5.8 | 16.4 -> 9.0 | 12.6 -> 5.3 | 13.9 -> 5.2 | 14.1 -> 7.2 |

  For the first prime above 2^49, one lane -> before products of 52 bits -> with them:

  | | Zen 4 | Golden Cove |
  |---|---|---|
  | b_zmul50 | 20.5 -> 11.7 -> 3.0 | 14.9 -> 11.1 -> 2.4 |
  | b_zaxpy50 | 25.1 -> 13.5 -> 3.6 | 16.8 -> 12.6 -> 2.9 |
  | b_zeval50 | 10.4 -> 13.1 -> 3.1 | 16.9 -> 12.8 -> 2.6 |
  | b_zsum50 | 15.6 -> 5.9 -> 2.8 | 12.7 -> 5.3 -> 2.4 |
  | b_zdot50 | 11.5 -> 5.5 -> 2.0 | 7.7 -> 5.3 -> 1.3 |
  | b_zdotn50 | 111 -> 31 -> 17.1 | 80 -> 28.4 -> 11.2 |
  | zdot50_v, 256 terms | 1.20 -> 0.61 | 1.58 -> 0.44 |
  | zdot50_v, 16 terms | 2.96 -> 3.54 | 2.5 -> 1.69 |

  (zdot50_v by term; _nmod_vec_dot takes 0.46 and 0.29, or 3.3 and 2.4.  On Zen 4 the 16
  terms are 4 iterations, of a loop chosen for the 64 that were assumed;
  see "Loops of unknown length" for the times since.)

  By doubles, for the same prime, before -> now, without AVX-512 (SLP_BENCH_AVX2) and on the
  M4; with AVX-512 IFMA the products of 52 bits are still taken:

  | | Zen 4 | Golden Cove | M4 |
  |---|---|---|---|
  | b_zmul50 | 15.8 -> 6.1 | 14.9 -> 6.1 | 7.7 -> 5.9 |
  | b_zaxpy50 | 19.3 -> 7.9 | 16.8 -> 7.6 | 9.2 -> 6.8 |
  | b_zeval50 | 16.5 -> 5.7 | 16.9 -> 6.1 | 11.3 -> 6.4 |
  | b_zsum50 | 8.5 -> 4.7 | 10.9 -> 4.6 | 8.0 -> 4.8 |
  | b_zdot50 | 7.2 -> 5.7 | 7.7 -> 5.2 | 5.2 |
  | b_zdotn50 | 43 -> 40 | 42 | 57 -> 43 |

  (On the M4 the first two were left to scalars until 2026-12-27.  These were thought to be
  faster than they are: beside a product of words the other integer ops do not get to
  use all of the eight units, see crowd in slp_machine_struct.)

  Without AVX-512 products of greater n gain on Zen 4 alone, for n < 2^63 (b_zmul60
  20.2 -> 15.8, b_zmul63 25.5 -> 15.4, b_zdot60 11.3 -> 7.2, b_zaxpy60 24.8 -> 19.3, b_zeval60
  22.4 -> 16.5), and for loops of products for every n (b_zdotn60 110 -> 63.5); on Golden Cove,
  whose costs without it are those of all other processors of Intel too, scalar products
  are chosen, and sums gain (b_zadd60 6.11 -> 2.07).  There a mod n for a < 2 n < 2^64 is
  chosen by the sign of a - n (a blend), as a min takes six instructions.  On the M4
  b_zdot63 is by scalars too (6.4; by lanes 6.8).  Of the 44 batches there the lanes chosen are
  within 10 % of the fastest, but for b_zsum50 (17 %), b_chol (15 %), b_zeval50 (13 %) and
  b_zdotn50 (12 %).  Loops over one array (zmul62 and so on) are not marked
  independent, and so are scalar, but for zdot50_v to zdot64_v (see "Loops of unknown
  length"; without AVX-512 they are left to scalars on Golden Cove, but for zdot50_v).

  There, without AVX-512, b_zdotn60 was by scalars until 2026-12-27 (79.5; 63.0 by 4 lanes).
  Not the estimate of 4 lanes was too high (these are for n = 64, p-bench has n = 32),
  but that of scalars too low.  Their loop had 4 copies of registers in 13 instructions,
  as values carried by loops were only updated in place where they are vectors (now 73.2);
  and not counted were the second instruction of a mulx and the steps of the pointers
  into the arrays.  With these counted 8 lanes are chosen (63.3), and b_zdotn64 goes from 71.3
  to 66.4, b_zdot64 with AVX-512 from 13.4 to 12.6.  For a given W the choice between scalars
  and vectors is better too, before and after:

  | | W | Zen 4 | AVX2 alone | Xeon | AVX2 alone |
  |---|---|---|---|---|---|
  | b_zdotn50 | 1 | - | - | 73.5 / 56.3 | 73.6 / 69.3 |
  | b_zsum64 | 2 | 27.5 / 19.1 | 27.8 / 19.0 | - | - |
  | b_zaxpy60 | 2 | - | - | 20.8 / 18.6 | 23.5 / 18.6 |
  | b_zmul64 | 4 | - | - | 23.1 / 17.6 | - |
  | b_zaxpy60 | 64 | - | 35.7 / 24.3 | - | - |
  | b_zeval64 | 64 | - | 36.3 / 22.2 | - | - |

  Two things more were not seen, and are now.  Where a few instances are worked on side by
  side by scalars, a condition that a SEL reads is kept in a register while that of the next
  is made, by three instructions.  And all lanes of a block of a fixed layout are done in
  one body, which for W = 64 may be of more than the 32 KB of the instruction cache: Zen 4
  does 4.5 instructions a cycle up to there, and 2.4 from there on (not known for the Xeon).
  Measured at run time too (slp_compiler_measure, 2026-12-27), as are products of scalar
  limbs, with the sums they are made for: they were taken for additions, so that scalars
  were chosen too often.  Of 14 kernels (zdot50_v to zdot64_v, and batches mod n of 50 and
  60 bits) the code is then as fast as by the tables, within 6%, but for:

  | | by the tables | measured |
  |---|---|---|
  | b_zmul50, M4 | 7.46 | 6.06 |
  | b_zaxpy50, M4 | 9.12 | 7.65 |
  | zdot50_v 256, Golden Cove | 0.48 | 0.52 |
  | b_zsum50, Golden Cove | 2.40 | 3.08 |
  | b_zadd60, Zen 4 | 1.35 | 1.65 |

  Elements of less than 64 bits beside others
  of 64 are loaded and stored one by one.
- **batches of few instances**: slp_plan_expect says how many there are, and the
  lanes are then chosen for that many, the padding of the last block counted
  (2026-12-26).  One instance mod 998244353 by Horner's rule (4 steps): 13 ns for
  22 on Zen 4, 15 for 38 on Golden Cove, 14 for 33 on the M4.  At 40 and 100
  instances it was 2 to 14 % slower in three of 36 cases, 6 and 12 % faster in
  two, and else as before.
- **layouts of another radix**: a layout can describe digits (radix 2^52 for
  IFMA), but slp_plan refuses it.  Needs the conversions in and out, the
  arithmetic on digits, and the choice between it and full limbs.
- **vectorizing a program of one instance**: a loop of length n marked
  independent is cut into pieces of W and a rest (2026-12-24, see "Loops of one
  instance" and "The rest of a loop" below).  Isomorphic straight-line ops are not packed either (left out on purpose for
  now): FFT codelets, dmat.
- **sums across lanes** (done 2026-12-24, see below): not of Z64, nor through do
  loops or SELs, nor Horner's rule.
- **the rest of a loop** cut into pieces: up to V - 1 iterations one by one,
  for V the lanes of a register (more are in vectors of V, see "The rest of a
  loop" below).  With AVX-512 these are one more piece under a mask, where the body has no
  loops and accesses consecutive elements; NEON and AVX2 have no such masks.
- **sums of two and three limbs on x86**: the moves that the code of a scalar dot
  product had are gone (2026-12-27: values carried by loops are updated in place), which
  made dot 4% and nm_dot2 7% slower on the Xeon for n = 256.  Nothing is wrong with
  the code: with nops for the moves it takes as long as before, and each port gets as
  many instructions with the moves as without.  So it is when they run that differs, perhaps
  as ports are given to instructions as they are issued, by their place in the cycle (see
  uiCA, arXiv 2107.14210); that was not shown.  The chain of carries (one step a
  product) has no slack for any delay.  So the copies of an unrolled loop add up their
  products first, and only that to the sum (2026-12-28, see unroll.c), which takes as many
  instructions.  Cycles a product for n = 256, before and after:

  | | M4 | Zen 4 | Xeon |
  |---|---|---|---|
  | dot | 0.79 / 0.79 | 1.83 / 1.78 | 1.67 / 1.47 |
  | nm_dot2 | 0.81 / 0.81 | 1.89 / 1.84 | 1.74 / 1.55 |
  | nm_dot3 | 1.34 / 1.09 | 2.22 / 2.20 | 1.61 / 1.55 |

  With it, an adc of a constant in a loop stays an adc on Zen 4 (submul_1 4% faster, but
  poly1305 3% slower).  Sums of two words of which an ASSUME says that they do not
  overflow are, on Zen 4, instead added to by adcx and adox in turns, for even and odd
  products (nm_dot2 from 1.87 to 1.58 for n = 256, and from 2.55 to 2.33 for n = 16).  On the
  Xeon that takes 1.66, against 1.54, as such a loop cannot end by dec and jnz.  Sums
  that programs over Z/nZ are lowered to say so where the length is known to be small
  enough for two limbs (zdot50_m from 1.86 to 1.59 on Zen 4 for n = 256, and from 2.52 to 2.37
  for n = 16), as it also is in the loops over what vectors leave.
- **the mark of independence proved**, instead of only trusted
  (slp_loop_independent; slp_run checks it when debugging), at least in
  simple cases.
- **what keeps a loop on scalars**: loops inside of arms, do loops and trip
  counts that differ between lanes, and stores in one arm only to an array
  that cannot be loaded from (OUTPUT) or whose element is not seen to be
  there.  slp_batch refuses SEAMs, early RETURNs and values that have several
  lanes already.
- **how often an if is taken**: slp_if_prob says it by hand.  It does not say
  how well it can be predicted (sorted data), and there is no profile to get
  either from.
- **the code**: fmla by element and ld1r on arm64; SVE; gathers for loads at
  addresses that are not consecutive.
- **what the batch kernels show** (see "Batch kernels in p-bench"): code for
  many lanes that does not fit in registers.

## Residues of several limbs

How integers mod n of k > 1 limbs are held and reduced is several choices, that mostly
do not depend on each other.  First (started 2026-12-28) those marked *now*; the
others are to do.

- **range**: in memory [0, n), *now*.  While computing, any range that is known,
  with a sign too, so that spare top bits of n are used where there are some, *now*.
  To do: values in memory below 2 n or 4 n, or in (-n, n), if the caller allows it.
- **form**: x itself, or Montgomery's, x 2^(64 k) mod n, for odd n, inside of programs,
  and as the layout of arrays (slp_plan, converted by slp_pack and slp_unpack), each
  where it is estimated to be faster, *now*.  The choice of slp_plan, for 240 programs with
  n of 2 to 8 limbs (chains of products, and products and sums in F_p^2), took 0.2% longer
  than the better form on the M4 on average and under 0.1% on Golden Cove, where arrays that
  are always plain take 13% and 25% longer.
- **digits**: limbs of 64 bits, *now*.  To do: digits of 51 or 52 bits with room for
  carries, for products by IFMA and for vectors.
- **reduction**, by the kind of n:
  - any n: Barrett's, *now*;
  - n = 2^b: the low bits, *now*;
  - odd n: Montgomery's, after a product or a sum of them, *now* (_slp_words_redc);
    interleaved with a single product, to do;
  - n = 2^b - c, c small (2^255 - 19, 2^130 - 5): the high part times c is added to the
    low one, twice; b need not be a multiple of 64;
  - sparse n (the primes of NIST, secp256k1, Goldilocks' likes 2^448 - 2^224 - 1): the
    high limbs are added and subtracted at the places that n says;
  - n whose top or bottom limb is 2^64 - 1 or 1 (P-256, BLS12-381's r): products of the
    general ways that become shifts or nothing;
  - n = n1 n2, or n of many small factors: by residues.

Done (2026-12-28, lower_mpn.c): products and sums stay unreduced while all that uses them
are sums; which do is a minimum cut.  So do sums carried by loops of any length, a limb
longer if need be.  Left:

- sums as factors, (a + b)(c + d), not corrected where n has spare bits: in F_p^12 of
  BLS12-381 84 of the 97 corrections are of such sums (blst makes 48 for its factors),
  and up to 8 p fits in 6 limbs;
- wide values through ifs (a sum under a condition), and through SEL;
- products by a small constant or 2^k as terms, by shifts;
- F_p^12 on Zen 4 takes 8570 cycles, blst's 7040 (as many instructions).  It took 10600: a
  load by the same base register as a store before it, at an offset that differs by a multiple of
  1024, starts over, some 24 to 40 cycles, up to 600 instructions later at least.  Slots are now
  chosen for that (SLP_TUNE_SLOTS_1K, _give_slots in spill.c).  Of what is left, some 470 are
  the 12 reductions: 107 cycles each by Barrett (the product modulo n less the product),
  68 for blst's by Montgomery.  Loads and stores of arrays can meet in the same way,
  which nothing looks for.
- F_p^12 is one block of 131 KB, which no instruction cache of x86 holds.  On Golden Cove
  (perf, 2026-12-30) it takes 9500 to 10000 cycles, blst's 5900: all of its uops are decoded
  anew (none of blst's), and 59% of the issue slots are empty for want of uops (3% of
  blst's).  Copies of the F_p^2 product one after another take 343 cycles each up to 26 KB,
  531 from 53 KB on.  So blocks that occur often should be subroutines there, as they now can be
  (next item).  On Zen 4 this is not measured: products alone take 53 cycles each up to 213 KB of code, but F_p^12 ran at
  15.5 to 15.9 bytes a cycle in all four versions timed, whatever their arithmetic, so its
  sums and moves may be held up by it.  38% of the bytes are moves to and from the
  stack, 7.7 bytes each, and 9% are the limbs of p, 10 bytes each.
- With functions (SLP_CALLS_ALWAYS, 2026-12-31), F_p^12 written on limbs with sums left
  unreduced and 12 reductions of Montgomery's.  M is the unreduced F_p^2 product (called 18
  times), R the reduction (12), W the unreduced F_p^6 product (3, itself calling M).  Cycles,
  bytes of code, and uops that Golden Cove decodes anew:

  | functions | Golden Cove | code | decoded | M4 | code |
  |-----------|------|------|------|------|------|
  | none | 9407 | 120443 | 91% | 3581 | 85224 |
  | M | 6382 | 66280 | 71% | 3304 | 40128 |
  | R | 8351 | 99112 | | 4045 | 82720 |
  | W | 7822 | 66216 | | 3851 | 45952 |
  | M, R | 6125 | 51432 | 57% | 3304 | 25696 |
  | M, W | 6832 | 51176 | | 3559 | 32080 |
  | M, R, W | 5460 | 36328 | 37% | 3536 | 18864 |
  | blst | 5912 | | 0% | 3926 | |

  With all three, 7% more instructions are executed than with none.  The M4, whose cache holds
  all of them, gains 8% by M; R alone costs it 13%, W alone 8%, and W besides M and R 7%.
  Not timed: Zen 4.  Which functions are called is since chosen by estimate (SLP_CALLS_DEFAULT, see
  "functions" above).
- The same product over gr_ctx_init_mpn_mod, with only M and W marked.  The compiler finds
  that their results are to stay unreduced (lower_mpn.c, one cut for all functions), makes
  12 reductions, by Barrett's, and where there are calls a function R of these.  Cycles and
  bytes; "in place" is without R:

  | functions | Golden Cove, in place | with R | code | M4, in place | with R | code |
  |-----------|------|------|------|------|------|------|
  | none | 10105 | | 129441 | 3955 | | 93336 |
  | M | 7353 | 6805 | 53352 | 3803 | 3424 | 26528 |
  | W | 9001 | 8360 | 53352 | 4326 | 3926 | 34016 |
  | M, W | 7470 | 6430 | 37224 | 4007 | 3659 | 19136 |

  On Golden Cove, M, W and R execute 1700 instructions more than with Montgomery's reduction
  above, about 140 for each reduction.  Programs with no marked functions get no R.

  Arguments may be wide too, for all calls of a function or none.  With the sums and
  differences in F_p^2 and the products by u + 1 marked as well (besides M; Golden Cove, M4):
  9735 cycles if one function also makes the sums that are factors, as these must be
  reduced and so all are, and 7385, 3817 with those apart, which is slower than in place
  (6793, 3415): too little work for a call.

  Over Z/nZ with n of one limb, what functions are given and return is always reduced.  The
  same program there, in cycles (Golden Cove, M4), for n of 41, 63 and 64 bits:

      in place     367, 172    565, 249    607, 303
      M            397, 220    472, 262    525, 315
      W            399, 210    478, 250    547, 318
      M and W      440, 255    501, 270    553, 330

  The code in place is 4 to 11 KB, so it fits the instruction caches.  Why calls gain on
  Golden Cove for the two larger n is not known; they run more instructions there.

Montgomery's (2026-12-29), all residues taken to be in that form, against Barrett's, for
BLS12-381's p, cycles:

|        | M4, Barrett | M4, Montgomery | Zen 4, Barrett | Zen 4, Montgomery |
|--------|------|------|------|------|
| product | 70 | 71 | 151 | 125 |
| F_p^2 product | 206 | 231 | 417 | 384 |
| F_p^12 product | 3870 | 3740 | 8580 | 8280 |

On Zen 4 a reduction of 6 limbs alone takes 65 (blst's 68), and a product and that 127
(blst's 123).  Three things in the code of such rows, all of 2026-12-29:

- rows of the reduction took 3 additions a product until they were summed as networks of
  their own (_levels in columns.c);
- their two chains are made in turns (adcx, adox) only if both add to words there: the
  words of a sum go before a row of products that starts in the same column (86 -> 65);
- the top limb of a product mod 2^(64 m) is added by ADC, as by ADD no network was found
  in all of the low product.

The product in F_p^12 of BLS12-381 over mpn_mod by slp_plan, with functions called
(SLP_CALLS_ALWAYS), in cycles (2027-01-01).  The form in bold is the one that slp_plan chose;
with arrays in Montgomery's, they are those of blst, with the same results:

| functions | Golden Cove plain | Montgomery | M4 plain | Montgomery |
|---|---|---|---|---|
| none (inlined) | 10104 | **9953** | **3922** | 3803 |
| products in F_p^2 | 6795 | **6497** | **3408** | 3483 |
| products in F_p^2 and F_p^6 | 6435 | **6121** | **3609** | 3746 |
| blst | | 5924 | | 3926 |

By hand on limbs, with reductions and sums as one likes, it is 5460 and 3304.  Which functions there
are is up to the caller; which of them are called, the compiler now chooses if it is not told.

Still to do, of these and of Montgomery's form:

- a word that is not 0 taken as a carry is cmp, setne, movzx, bt on x86 (in fe25519), where
  neg or add r, -1 does it;
- to measure: copies of a block of code, up to more than 32 KB of them, on Zen 4 with sums
  and moves in the block, not products alone; the chains in turns on the Xeon, where only
  F_p^12 was timed; and why zmul62 takes 12% longer on Zen 4 in p-bench since constants are
  made once, but not when its loop is timed alone.

After modular arithmetic, on the same integers (words.c), each with a design first: exact
integers of bounded size, fixed point, floats.  A high product there is precise from limb
k - 1 on, and that limb tells if the ones above it are sure to be right; if not, which is
rare, the full product is made.  That branch is not written: Barrett's does not need it.

Chains left alone put in turns by twos, whatever their products, was tried: 128 bits' F_p^12
1131 -> 1388, others a few percent either way.  The factor in rdx changes at each step then.

A way to reduce says what range it takes, what range it leaves, and what it is
estimated to cost; the pass picks among those that n allows.  Measured before starting
(limb programs, BLS12-381's p, cycles, M4 and Zen 4): a product by CIOS 77, 165; product
and REDC 90, 183; product and Barrett 90, 165; F_p^2 with every sum reduced 293, 559, with
2 reductions 207, 392; F_p^12 7100, 15900, with 12 Montgomery reductions 3830, 10240, with
12 of Barrett's 3940, 10280.

### Iterations in turns

A loop over Z/nZ with n of several limbs has no vectors, but where its iterations are independent, two or four
of them may be done in turns (_slp_compiler_turns): a product in each, then the next in each.  A chain of products
leaves most of the machine idle, as each waits for the one before.  A batch is such a loop, so slp_plan gains
without a change of layout.  Cycles an instance of a batch of 64 (2027-01-01), and the time of W = 2 and 4 by that of
W = 1; in bold what slp_compile chooses:

| n | instance | M4, W = 1 | 2 | 4 | Golden Cove, W = 1 | 2 | 4 |
|---|---|---|---|---|---|---|---|
| 2 limbs | 1 product | **7** | 1.20 | 1.06 | **11** | 1.11 | 1.08 |
| | 4, one after the other | 57 | 0.77 | **0.53** | 68 | 0.88 | **0.70** |
| | 16 | 350 | 0.57 | **0.34** | 394 | 0.63 | **0.49** |
| | 64 | 1591 | 0.53 | **0.30** | 1694 | **0.59** | 0.62 |
| 3 limbs | 4 | 110 | 0.72 | **0.59** | 149 | 0.73 | **0.66** |
| | 16 | 562 | 0.58 | **0.45** | 662 | **0.67** | 0.61 |
| | 64 | 2341 | 0.56 | **0.42** | **2708** | 0.87 | 0.85 |
| 4 limbs | 4 | 174 | 0.73 | **0.70** | 232 | 0.77 | **0.75** |
| | 16 | 781 | 0.64 | **0.58** | 957 | **0.75** | 1.15 |
| | 64 | 3303 | 0.62 | **0.54** | **3863** | 1.21 | 1.13 |
| | product in F_p^12 | **2073** | 1.10 | 3.11 | **5312** | 1.11 | 1.18 |
| 6 limbs | 4 | 302 | **0.89** | 0.93 | 438 | **0.92** | 0.92 |
| | 16 | 1278 | **0.80** | 0.83 | **1780** | 1.42 | 1.41 |
| | 64 | 5232 | **0.77** | 1.79 | **9217** | 1.10 | 1.09 |

It gains where products wait for each other, and not where there is enough to do in one iteration already, as in
extensions, nor where the code of W iterations is not in the first cache any more (32 KB, 192 KB on the M4).  The
choice (_turns_cost) is by the estimate of cost.c with three changes, found here: about 100 instructions wait at a
time; a chain that takes about as long as the units need waits for these too, which adds up to 30 %; and outside
the first cache instructions come at 12 (Golden Cove) and 8.5 (M4) bytes a cycle.  Over 208 loops on Golden
Cove what it chooses takes 4 % longer than the best, where W = 1 takes 23 %, and over 115 on the M4 0.3 % and
57 %.  At worst it took 1.2 times as long as W = 1: 5 iterations of 8 products of 6 limbs on Golden Cove, where the
code for W = 2 and that for the one left over are just too large together.

Left: W = 3; Zen 4, which was not measured; whether the three changes make the other estimates better too; and loops
that call functions, whose iterations are done one by one.  (Versions of functions for several iterations would do
for these, if a kernel needs it.)

## Division by divisor

No one algorithm for quotients and remainders is the best for every
divisor, and the compiler should choose by what is known of the divisor
and by what is asked for.  Now it does so only for powers of 2 (shifts
and masks); every other DIV, REM and DIVREM is the machine's division, a
constant divisor's too, and UDIVREM_2BY1 is Moller and Granlund's.  (Programs over Z/nZ have
their own choice of reductions, by the size of n: lower.c, lower_mpn.c.)
Candidates, to be measured on each machine:

| Divisor | Asked for | Algorithm |
|---|---|---|
| constant | quotient | a high product by a rounded-up inverse and a shift, with a fix-up for some divisors [GM, W]; or by a rounded-down one, as a multiply-add [R]; the least precision that is enough is in [LBK] |
| constant, or used many times | remainder alone | directly, without the quotient: the fractional part of n / d, a low product, times d, a high product [LKK].  Its fraction needs about w + log2(d) bits: one word for limbs of 32 bits or less, but two for those of 64 |
| constant, or used many times | whether d divides n | a compare of that fractional part [LKK]; or for odd d, of n times the inverse of d modulo 2^w (INV) [GM] |
| any, known to divide n | quotient | for d = 2^k d', d' odd: a product by the inverse of d' modulo 2^w (INV), and a shift |
| used many times, two limbs by one | both | by a preinverse, with corrections [MG], by selects or by branches (see divrem_1 below) |
| used many times, n of many limbs | remainder alone | folding by powers of 2^64 modulo d, one reduction at the end, as GMP's mod_1 functions do |
| used once | any | the machine's division: an inverse costs one itself |

Things that decide between them: whether d is normalised or how many bits
it has to spare (fewer corrections, or none until the end), the width of
the limbs, the range of n where it is known (less precision is enough),
and on the machine, the cost of its division against a high product.
Quotients by a divisor known only when run, but used many times, need the
inverse made before the loop.

- [GM] Granlund and Montgomery, Division by invariant integers using
  multiplication, PLDI 1994.
- [W] Warren, Hacker's Delight, chapter 10.
- [R] Robison, N-bit unsigned division via N-bit multiply-add, ARITH 2005.
- [MG] Moller and Granlund, Improved division by invariant integers, IEEE
  Transactions on Computers 60, 2011.
- [LKK] Lemire, Kaser and Kurz, Faster remainder by direct computation,
  Software: Practice and Experience 49, 2019 (arXiv 1902.01961).
- [LBK] Lemire, Bartlett and Kaser, Integer division by constants: optimal
  bounds, Heliyon 7, 2021 (arXiv 2012.12369).

## Float kernels in p-bench

As built (p-bench.c), each per element of its output (dot: of its
inputs; fft: per call), d for doubles and s for floats, _r with every
SLP_FP_* relaxation (and the C compilers' matching options):

| Kernel | Ops per element (FP) | Bound, scalar (M4; Zen 4) | Bound with SIMD (M4 2 doubles; Zen 4 8) |
|---|---|---|---|
| ddot, sdot: left-to-right sum of products | 1 mul, 1 add | recurrence: 1 fadd lat, 2; 3 | the same (strict order) |
| ddot_r, sdot_r | 1 FMA | tput 0.25; 0.5 | tput 0.13; 0.06 (doubles) |
| dhorner: degree 15, mul then add | 15 mul, 15 add | tput 7.5; 7.5 | 3.75; 0.94 |
| dhorner_r (contracted) | 15 FMA | tput 3.75; 7.5 | 1.9; 0.94 |
| destrin_r, sestrin_r (contracted) | 15 FMA, 3 squares | tput 4.5; 9 | 2.25 (floats 1.1); 1.1 (floats 0.56) |
| destrin: degree 15 | 15 mul + 3 squares, 15 add | tput 8.25; 9 | 4.1; 1.1 |
| dot2 (Ogita–Rump–Oishi) | 1 mul, 1 FMA, 8 add/sub | tput 2.5; 4 (adds on 2 pipes); recurrence 1 fadd lat | the same (strict order) |
| comphorn: degree 15, compensated | per coefficient 1 mul, 2 FMA, 7 add/sub: 150 | tput 37.5; 52.5 | 19; 6.6 |
| ddmul: double-double product (sloppy) | 1 mul, 3 FMA, 3 add/sub; 4 loads, 2 stores | tput 1.75; 2 | 0.9; 0.25 |
| dfft, sfft: radix 2, 8 and 16 points | 16 points as built: 40 mul, 148 add/sub, 7 neg; by genfft's n1_16: 24 mul, 144 add | per call, by genfft: tput 42; 72 (adds on 2 pipes) | pairs (re, im): 21; 9 to 18 |
| orient2d: Shewchuk's filter, then det or 0 | 5 sub, 3 mul, 1 add, 3 abs, 1 cmp, 1 sel | tput ~3.5; ~3.5 | 1.75; 0.44 |

The resource bounds count FP ops only, over 4 pipes on M4; on Zen 4,
FMA and mul go over 2 pipes and add over 2 others.  On M4, independent
calls of a loop kernel overlap in the out-of-order window, so a
reduction's time per element in the first columns of p-bench can fall
below its recurrence bound.  Its "lat" columns (each call waiting for
the one before) give the time of a single call.

What they showed first (2026-12-21; M4, cycles per element at n = 256):

- **Constants were rebuilt in loops** (fixed by _slp_isel_hoist): both
  backends made every float constant inside the loop body at each use,
  mov + 3 movk + fmov on arm64, movabs + vmovq on x86.  Made once before
  the loop, M4 / Zen 4: dhorner 12.5 -> 9.2 / 29.7 -> 22.2, dhorner_r
  8.4 -> 4.1 / 15.7 -> 10.2, destrin_r 8.7 -> 4.5 / 15.7 -> 9.5 (bounds
  4.5 / 9).  What is left of strict Horner and comphorn is latency: an
  element is a chain of 75 to 90 cycles, and the copies of an unrolled
  body are scheduled one after the other, not interleaved, so the
  out-of-order window overlaps only a few elements.
- **No SIMD** for a loop of one instance (since then batches have it, and loops marked
  independent, which these are not): clang and
  gcc vectorize the elementwise loops (Horner, Estrin, ddmul, orient2d) 2
  doubles wide on M4 and 4 to 8 on Zen 4.
- **Relaxed reductions keep one accumulator**: ddot_r takes 1.7
  (lat 3.3) against 0.37 (lat 0.6), since the JIT does not split a
  loop-carried sum into several under SLP_FP_REASSOC (since done, for loops marked
  independent: see "Sums across lanes").
- Near parity: strict ddot and sdot (lat 2.5 against 2.3, bound 2),
  dot2 (3.1 against 3.0, bound 2.5), ddmul (2.3 against 2.0 to 2.2,
  bound 1.75), and the 16-point FFT (56 against 51 to 52; its radix-2
  algorithm does 195 ops, 49 cycles on 4 pipes, against genfft's 42).
  orient2d takes 3.8 against 2.7, which clang gets by vectorizing.  On
  Zen 4, clang's 16-point FFT (57) is below the scalar bound (72): it
  pairs re and im in SIMD.

## Field kernels in p-bench

As built (p-bench.c), per call (poly1305: per block); references outside
FLINT where p-bench is given them (blst, by SLP_BENCH_BLST):

| Kernel | Algorithm | Products | Bound, scalar (M4; Zen 4) |
|---|---|---|---|
| mont_fr, mont_fp: Montgomery a b / 2^(64n) mod q, fully reduced, for BLS12-381's r (n = 4) and p (n = 6) | CIOS without the carry word (gnark's, for q's top limb below 2^63 - 1), then q subtracted unless that borrows | 2n^2 full, n low | multiplier: 22.7, 50; 40, 86 (mulx ~1.1 a cycle); a call's latency: n (low product + full product + adds) ~ 8n; 10n |
| fe25519: a b mod 2^255 - 19, below 2^256 | 4 x 4 limbs by rows, high half times 38 folded in, then the word out times 38 | 16 full, 5 by 38 | multiplier: ~14; ~23 |
| poly1305: h = (h + m + 2^128) r mod 2^130 - 5 per block, partly reduced | OpenSSL's 64-bit C: r1 / 4 folded in as s1 = r1 + r1 / 4 | 4 full, 2 low | recurrence ~13 a block on both (the block's chain from h back to h) |

The scalar Poly1305 here is latency-bound by its algorithm: one block at
a time.  OpenSSL's vector code (and a scalar one could) takes 2 to 4
blocks at once with r^2 to r^4, leaving the resource bound of ~3.3
cycles a block on M4.

Measured (2026-12-22; M4 / Zen 4, cycles; lat: a call waiting for the one
before):

| Kernel | JIT | clang | gcc | blst |
|---|---|---|---|---|
| mont_fr | 36.6 (lat 66) / 77.2 (lat 83) | 35.3 / 73.5 | 35.3 / 84.6 | 29.5 (lat 60) / 63.7 (lat 71) |
| mont_fp | 79.4 (lat 105) / 170 | 79.5 / 162 | 79.5 / 177 | 61.0 (lat 87) / 124 |
| fe25519 | 16.9 / 37.0 | 22.9 / 44.8 | 23.0 / 69.2 | |
| poly1305 (n = 256) | 15.4 / 18.8 | 14.3 / 16.1 | 14.3 / 26.2 | |

The JIT is at clang on M4 for Montgomery and 5 to 8% behind it
elsewhere; on Zen 4, 5 to 17% behind clang.  blst's asm is 1.2 to 1.4
times as fast as either on both machines: the target here.  All are
well above the multiplier bound, which the products' additions (two to
three flag-writing adds a product, one carry chain a flag) and, for a
single call, the CIOS recurrence keep out of reach; a sharper bound would
count those (see "Two numbers would make this automatic", above).

## nmod kernels in p-bench

Loops, per element (nm_powmod: per bit of the exponent); p of 62 bits
(nm_dot2: 50 bits), its inputs below it (ntt_bfly's below 4p):

| Kernel | Algorithm | Bound, scalar (M4; Zen 4) |
|---|---|---|
| nm_shoup: c a[i] mod p | Shoup's product (c' = floor(c 2^64 / p)): one high product, two low, a conditional subtraction | 3 products: 1; 3 |
| nm_dot2, nm_dot3: the sum of a[i] b[i] mod p | summed in 2 (p of 50 bits) or 3 limbs, reduced once at the end (n_ll_mod_preinv) | 1 full product: 0.67; 1 (and the carry chain, 1 a limb summed) |
| ntt_bfly: (x + w y, x - w y + 2p) | Harvey's lazy butterfly, twiddles from a table with their Shoup quotients | 3 products, ~12 ops: 2; 3 |
| goldilocks: a[i] b[i] mod 2^64 - 2^32 + 1 | plonky2's reduce128 (partly reduced) | 1 full product, ~11 ops: 1.8; ~2 |
| nm_powmod: a^(p - 2) mod p (an inverse) | right to left, values kept times 2^norm, the product by the bits made without a branch (n_powmod_ui_preinv's, which branches) | recurrence: one modular product's latency a bit, ~18; ~20 |

Measured (2026-12-22; M4 / Zen 4, cycles; n = 256):

| Kernel | JIT | clang | gcc | FLINT |
|---|---|---|---|---|
| nm_shoup | 1.43 / 4.59 | 1.69 / 2.54 | 1.71 / 3.03 | 1.95 / 2.63 |
| nm_dot2 | 0.86 / 2.00 | 1.35 / 2.09 | 1.41 / 2.18 | 0.89 / 0.54 |
| nm_dot3 | 1.38 / 2.37 | 1.41 / 2.37 | 1.39 / 7.17 | 1.01 / 1.10 |
| ntt_bfly | 2.78 / 6.59 | 2.55 / 4.14 | 2.41 / 5.55 | |
| goldilocks | 2.27 / 5.14 | 2.43 / 4.47 | 2.57 / 5.14 | |
| nm_powmod | 19.7 / 25.8 | 19.3 / 24.6 | 19.3 / 20.6 | 18.9 / 20.0 |

On M4 the JIT is at the bounds or close, ahead of clang on the Shoup
product and the 2-limb dot.  Found:

- **x86 loop ends**: on Zen 4 the JIT ends loops with a mulx by lea, jrcxz and jmp,
  which leave the flags alone; where none are live across the back edge
  (all of these), dec and jnz would do.  In-process on Zen 4, the
  nm_shoup loop takes 3.98 cycles an element as the JIT makes it, 3.54
  with dec and jnz.
- **Zen 4 and three products an element** (nm_shoup, ntt_bfly): gcc's
  loop of one element runs at the bound, 3.06 cycles; the JIT's (two
  elements an iteration) 3.5 even with dec and jnz, and gcc's own loop
  unrolled by two 4.5.  How the products of the copies are ordered seems
  to decide it; not understood yet.  The scalar dots there take 2.0 to 2.4
  cycles an element against the bound of 1, the JIT's as the C
  compilers'.
- **FLINT's algorithms win where they differ**: its 3-limb dot (1.01 on
  M4) sums the high halves apart and carries rarely, where the kernel
  here carries at every element (1.38); on Zen 4 its dots use AVX-512
  IFMA for p of 50 bits (0.54) and clang vectorises the Shoup product by
  vpmullq (2.54).
- **powmod**: at FLINT on M4, as FLINT's and the C compilers' on Zen 4
  (20 a bit) but for the JIT, 25.8: to look at with the x86 schedule.

## Programs over Z/nZ in p-bench

The kernels above write their reductions out on limbs; these are programs
over gr_ctx_init_nmod, with one op for each product or sum, and the
compiler chooses the reductions (lower.c).  The number in the name is the
bits of n, a prime: 21, 32, 50, 62 or 64, n (and c) being known when
compiling; those ending in _m assume at most 2^20 terms.  The C is printed from the program lowered to limbs.  Per
element, or per call for zmat and zfq; n = 256:

| Kernel | Reduction chosen | Products | Bound, scalar (M4; Zen 4) |
|---|---|---|---|
| zmul32: a[i] b[i] | Barrett, one word | 3 | 1; 3 |
| zmul62 | Barrett, two limbs | 1 full, 2 | 1.33; 3 |
| zmul64 | UDIVREM_2BY1 | 2 full, 1 | 1.67; 3 |
| zscal32: c a[i] | Lemire's remainder | 2 | 0.67; 2 |
| zscal62 | Shoup | 3 | 1; 3 |
| zscal64 | as zmul64 | | |
| zaxpy32, zaxpy62: r[i] + c a[i] | as zscal, and a conditional subtraction | 2; 3 | 0.67, 1; 2, 3 |
| zdot21_m | summed in 1 limb | 1 | 0.33; 1 |
| zdot21, zdot32 | summed in 2 limbs | 1 | 0.33; 1 |
| zdot50_m | summed in 2 limbs | 1 full | 0.67; 1 |
| zdot50, zdot62, zdot64 | summed in 3 limbs | 1 full | 0.67; 1 |
| zeval: Horner, x known when running | as zmul, of s x + c[i] | as zmul | recurrence: the latency of one step |
| zmat50 (4 x 4) | 16 sums of 2 limbs | 64 full, 32 | 53; 96 |
| zfq50, d = 4 and 8 | sums of 2 limbs | as fq_mul | as fq_mul |

Measured (2026-12-22; M4 / Zen 4, cycles):

| Kernel | JIT | clang | gcc | FLINT |
|---|---|---|---|---|
| zmul32 | 1.71 / 4.87 | 2.25 / 3.33 | 2.80 / 3.14 | 1.25 / 0.78 |
| zmul62 | 2.32 / 5.23 | 2.65 / 5.27 | 3.03 / 5.96 | 3.51 / 2.26 |
| zmul64 | 2.46 / 5.63 | (13.1 / 12.4) | (6.2 / 12.3) | 3.57 / 5.76 |
| zscal32 | 0.67 / 2.37 | 1.14 / 1.96 | 1.14 / 2.05 | 1.01 / 0.58 |
| zscal62 | 1.12 / 4.27 | 1.52 / 3.10 | 2.44 / 3.10 | 1.79 / 1.12 |
| zscal64 | 2.37 / 5.70 | (13.1 / 11.8) | (6.2 / 11.8) | 2.13 / 4.43 |
| zaxpy32 | 1.03 / 3.28 | 1.52 / 2.24 | 13.8 / 16.5 | 1.52 / 0.79 |
| zaxpy62 | 1.76 / 5.85 | 2.14 / 4.18 | 13.9 / 19.2 | 2.44 / 1.32 |
| zdot21 | 1.09 / 1.47 | 1.10 / 1.13 | 1.22 / 2.00 | 0.58 / 0.36 |
| zdot21_m | 0.90 / 1.01 | 0.56 / 0.28 | 1.14 / 0.28 | 0.58 / 0.30 |
| zdot32 | 1.07 / 1.56 | 1.12 / 1.18 | 1.28 / 2.07 | 0.92 / 0.48 |
| zdot50 | 1.38 / 2.24 | 1.51 / 2.34 | 2.36 / 4.07 | 0.92 / 0.47 |
| zdot50_m | 0.86 / 1.89 | 1.51 / 1.95 | 1.32 / 2.67 | 0.92 / 0.46 |
| zdot62 | 1.40 / 2.26 | 1.53 / 2.32 | 2.41 / 4.05 | 1.01 / 1.07 |
| zdot64 | 1.36 / 2.27 | 1.68 / 2.31 | 2.45 / 5.05 | 1.45 / 1.09 |
| zeval32 | 13.3 / 14.9 | 13.3 / 14.3 | 14.4 / 14.2 | 2.07 / 2.54 |
| zeval62 | 16.5 / 18.4 | 15.5 / 17.8 | 14.8 / 17.2 | 2.41 / 4.64 |
| zeval64 | 18.6 / 19.1 | (37.6 / 22.4) | (32.4 / 24.7) | 3.80 / 5.54 |
| zmat50 | 72 / 155 | 64 / 162 | 77 / 178 | 180 / 289 |
| zfq50, d = 4 | 28.3 / 64 | 24.0 / 59 | 30.4 / 65 | 123 / 207 |
| zfq50, d = 8 | 78 / 185 | 77 / 186 | 94 / 208 | 244 / 313 |

(In brackets: the C divides an unsigned __int128 by n, the emitter not
using the inverse that UDIVREM_2BY1 is given, so that these say nothing
of the C compilers.)  Found:

- **n known when compiling pays**: straight-line code is faster than the
  same written by hand on limbs with FLINT's reduction (mat_nmod 108 /
  220, fq_mul 47 / 95 and 117 / 258 in the same runs), its Barrett
  reductions having one correction and no normalisation.  On M4 the
  element-wise loops beat FLINT but for zmul32 and zscal64, and zscal32 is
  at its bound.
- **the most terms a sum has** decides its limbs, and is not known from a
  loop alone: zdot50 sums in 3 limbs, the count being anything below 2^63.
  An ASSUME that it is at most a constant tells (zdot50_m, zdot21_m): 2
  limbs are enough for nearly 2^30 terms of 50 bits, and 1 for nearly
  2^24 of 21.  zdot50_m is then as nm_dot2, which takes it for granted.
- **one-limb sums**: zdot21_m is one chain of adds, a cycle each; clang
  sums in several registers, with SIMD.
- **UDIVREM_2BY1 by div on x86** (since changed): with div, zmul64 took
  12.4 cycles on Zen 4, zscal64 11.8 and zeval64 23.2; by the inverse,
  5.63, 5.70 and 19.1, zmul64 as FLINT's.  Short chains of divisions
  lost by it, 8 to 15% (against FLINT's times in the same runs): zdot64
  of 16 terms, with two, and zeval64 of 16 terms; not looked into.
- **products by a constant for n of 64 bits** go through UDIVREM_2BY1;
  FLINT is faster on both machines (1.8 to 2.1, 4.4).
- **Horner is one long recurrence**, and FLINT evaluates in blocks
  (powers of x, several terms for each reduction), 4 to 7 times faster.
  That is another algorithm, for the program to state.
- **Zen 4, n of 62 bits or less**: FLINT is 2 to 6 times faster on every
  loop but zeval, which is below what one multiplier allows for most of
  them: SIMD.  (Since then loops marked independent, as zdot50_v, get vectors too: see "Loops
  of unknown length".)
- **scalar loops on Zen 4**: clang's zmul32, zscal32, zscal62 and zaxpy
  take 0.65 to 0.85 of the JIT's time, as nm_shoup above.
- gcc's zaxpy takes 14 to 19 cycles on both machines; not looked into.

### Values below multiples of n

Since 2026-12-28 values of one limb may be left below k n, for a k known when compiling
(_loose_analyse in lower.c), where all that uses them takes that: sums, products, and
what loops carry.  A correction is made only where a sum may not fit, or a product not be reduced as it
is, or in the end.  It is for n < 2^(W - 2) (2^61 or so for vectors that select by the top bit),
and only where it leaves fewer corrections, so that other programs are as before.
Harvey's lazy butterfly comes out of the plain one, and Horner's rule has no
correction in its loop.  Cycles before -> now, for one lane and as slp_plan chooses, and for zeval of
an element (n = 256; the bits are those of n):

| | M4 | Zen 4 | Xeon |
|---|---|---|---|
| zeval32 | 13.3 -> 11.2 | 14.9 -> 12.9 | 14.5 -> 12.4 |
| zeval50, 60, 62 | 16.5 -> 14.5 | 18.5 -> 16.3 | 17.8 -> 15.7 |
| b_zeval (32), one lane | 93 -> 70 | 32.6 -> 27.9 | 35.4 -> 33.0 |
| b_zeval, chosen | 48.9 -> 39.3 | 23.8 -> 21.2 | 26.5 -> 24.8 |
| b_zeval30, chosen | 22.8 -> 19.6 | 12.4 -> 10.5 | 12.5 -> 11.1 |
| b_zntt30, one lane | 35.8 -> 28.8 | 93 -> 99 | 66 -> 66 |
| b_zntt30, chosen | 20.9 -> 19.4 | 13.1 -> 12.6 | 13.9 -> 12.1 |
| b_zsum60, chosen | 8.0 -> 4.6 | 5.9 -> 4.1 | 5.3 -> 3.8 |

Worse, where one lane is not chosen: b_zntt30 by that on Zen 4, and b_zeval on the Xeon
without AVX-512 (69 -> 100) (not looked into).

b_zsum50 on the M4 was at first worse too (4.8 -> 5.3), 16 lanes in limbs being estimated
to take 3.4.  Moves from general registers into vectors (ins, dup) take a unit for
loads and one for vectors there, and only the first was counted; the cost of an op now has a
second set of units (2026-12-28), also for scvtf, and for the products in
UDIVREM_2BY1.  One lane is chosen now (5.0; the best, 2 lanes of doubles, takes 4.8).
Lost by it on the M4: b_zmul63 (11.1 -> 11.4) and b_zaxpy63 (12.5 -> 13.8), where one lane and
vectors with their products by lanes are now estimated to take the same (9.5 and 11.0), and vectors
are the faster.  What is not seen there is how evenly the M4 gives instructions to its units: the
reduction of UDIVREM_2BY1 by itself took 1.7 to 2.6 cycles, by its registers
and what was around it.

Sums of several limbs, in columns or in halves take terms below multiples of n too (also
2026-12-28), where that needs no more limbs or carries, and no dearer reduction.  Kernels for it:
zdist, the sum of (a[i] - b[i])^2, and zstr, a product of 4 x 4 matrices by one step of
Strassen's algorithm, whose factors are sums; cycles before -> now, the second three for a
batch as slp_plan chooses:

| | M4 | Zen 4 | Xeon |
|---|---|---|---|
| zdist50, zdist60 (n = 256) | 1.65 -> 1.30, 1.73 -> 1.36 | 3.21 -> 2.93, 3.27 -> 3.03 | 2.35 -> 2.13, 2.35 -> 2.13 |
| zstr50 | 137 -> 106 | 266 -> 237 | 225 -> 180 |
| zstr60 | 137 -> 134 | 278 -> 285 | 226 -> 225 |
| b_zdist50 | 58 -> 55 | 17.2 -> 16.9 | 13.4 -> 13.6 |
| b_zdist60 | 80 -> 55 | 51.4 -> 42.9 | 47.4 -> 43.5 |
| b_zstr50 | 116 -> 89 | 44.5 -> 45.2 | 37 -> 37 |

For n of 60 bits a sum of two products has no room.  By zstr50 a Strassen step costs more than it
saves still (zmat50 takes 70, on the M4).

The loops of a batch by one lane read their arrays at b + i, for instance b / n, and were not
unrolled for that, which cost.c did not see: b_zdist50 by one lane took 73 cycles on the M4, and
was chosen before two lanes, of 58.  They are unrolled now (in the table for the M4): b_zdist50
and b_zdist60 take 55 there, b_zdotn60 46 and not 56, and b_zdotn50 is by 16 lanes, 38 and not 42.
On x86-64 this gains from some 64 iterations on, and is about even at 32: b_zdotn60 by one lane
takes 264 -> 230 for n = 128 on the Xeon, and is no faster on Zen 4. Batches are by 8 lanes or
more there, as before. Estimates are for loops that run 64 times: compare them with times for such
n, not with those of p-bench for n = 32. And where one lane was cut into vectors, its estimate was
up to 8 times too high, for loops of 512. Those for scalars on x86-64 were too low, by up to a
third for n = 32 and a fifth for 64, as what each run of an inner loop takes to set up, enter and
leave was not seen, nor copies of registers before ops that write over an operand; now they are
mostly within a tenth. On Zen 4 a product of words also keeps the other units for words busy, for
two to four cycles (ZEN4_CROWD): loops with only products, or only carries, take 1.0 cycles per
element, with both 1.5. b_zstr30 on the M4 is by one lane and not 4, as these are estimated to be
near each other (59 and 56).

A single loop has the same set-up, twice, with the call, if it is unrolled. Vectors are taken
there from as many iterations on as is estimated to be worth it, where n is not known (_least):
for sums, sums of products and of squares of differences modulo 30, 50, 60 and 64 bits, of 4 to
256 elements, taking the slower of the two loses 1.3% on average on Zen 4 and 0.5% on the Xeon (it
was 3.2% and 1.1%). (With sums in blocks, below, those modulo 30 bits go to vectors from 4 on on
Zen 4, near where they are faster; on the Xeon short sums may go to them too early, as those of
one array of 50 bits, at 16 elements 25 cycles and not 16.) Fewer iterations than a register has
lanes are by scalars for all sums over Z/nZ. On the cores with V-cache of a Ryzen 9 7950X3D (0 to
7 and 16 to 23), loops of vectors take up to twice the cycles after integer code, until some 30 to
300 ms of vectors have lowered the clock from 5.2 to 4.9 GHz; on its other cores they always take
what llvm-mca says, within a tenth. Time vectors on the latter. (To compare, take the least of
many runs over a minute, and calibrate the clock only after the core has been busy for some time.)

Sums over Z/nZ of more elements than are known to fit a word (from 128 on, where n is not known)
are by vectors in blocks of 2^12 iterations or more, for which one word does, or else as L and H
(see "Sums in halves" in lower.c), and not in two limbs with carries. So are sums of products for
n < 2^32. For sums of x + y of 2048 elements on Zen 4, ns: 50 bits 217 to 140, 30 bits 201 to 110,
60 bits 220 to 145; of products of 30 bits 204 to 145; on the Xeon 202 to 145, 202 to 93, 202 to
146 and 272 to 217. Sums of 64 bits stay in two limbs, as L and H gain there from some 500
elements on only.

The lanes of a sum of one word, or of L and H, are added up before they are reduced, so that one
register is, and not each of the two or four of a piece. For sums of x + y of 128 elements that
is, ns: 30 bits on Zen 4 16.0 to 12.1, on the Xeon 21.5 to 11.9; 50 bits on Zen 4 20.6 to 18.0;
and of products of 50 bits, on Zen 4 19.3 to 16.3, on the Xeon for 256 elements 30.2 to 24.5.

Blocks are of a fourth of the iterations that would fit, if that is still 2^12 or more (counting
the lanes added up), so that a term x + y needs no correction in them (2026-12-28). For sums of
x + y modulo 50 bits, ns, with four registers on Zen 4: 128 elements 18.6 to 12.7, 512 41 to 33,
2048 137 to 106; on the Xeon 17.0 to 12.4, 46.7 to 42.6 and 143 to 93. (It was thought that on
Zen 4 four registers are no faster than one, and the estimates wrong. They are faster, by what is
estimated.)

Left: from 128 elements on, the sum by four registers is reduced before the pieces of one
register add to it, and what these leave is again, one after the other: some 2 ns on Zen 4 at
128 to 200 elements. It would have to be left as it is through the if around that loop.

Left: values that pass through ifs and SELs are reduced first; so are terms of sums over doubles
and by products of 52 bits; and sums in columns are reduced to less than n.

## Limb loops of step 4 in p-bench

Per limb; d of 62 bits (FLINT's normalisation by shifts in divrem_1),
odd in divexact_1; the reference for addmul_2 is two mpn_addmul_1, as GMP
does not export its own:

| Kernel | Bound (M4; Zen 4) |
|---|---|
| submul_1 (s = lo + h, rp - s, both carries into the next h), submul_1c (the carry and the borrow chained across limbs, as GMP's) | 1 full product: 0.67; 1 (GMP: 1.19; 2.54) |
| addmul_2 | 2 full products: 1.33; 2 |
| lshift by a count unknown when compiling | a load, a store, 3 ops: 0.5; 0.75 |
| divrem_1 (Moller-Granlund, the corrections by selects) | recurrence: high product, adds, low product, two corrections: ~13; ~14 (~10 with the corrections branches) |
| divexact_1 (Hensel) | recurrence: sub, low product, high product, add: 8; ~9 |

Measured (2026-12-22; M4 / Zen 4, cycles; n = 256):

| Kernel | JIT | clang | gcc | GMP or FLINT |
|---|---|---|---|---|
| submul_1 | 4.88 / 3.29 | 4.93 / 3.36 | 4.93 / 3.28 | 1.19 / 2.56 |
| submul_1c | 1.53 / 4.31 | 2.59 / 3.87 | 2.65 / 5.28 | 1.19 / 2.54 |
| addmul_2 | 2.75 / 3.76 | 3.14 / 4.85 | 3.16 / 10.95 | 2.41 / 4.98 |
| lshift | 1.07 / 2.31 | 0.51 / 0.30 | 0.51 / 1.73 | 0.58 / 1.47 |
| divrem_1 | 13.2 / 15.6 | 14.7 / 14.0 | 14.8 / 10.3 | 13.7 / 13.2 |
| divexact_1 | 7.55 / 8.27 | 7.56 / 8.17 | 7.56 / 8.17 | 7.39 / 7.42 |

The recurrences (divrem_1 on M4, divexact_1) are at their bounds and at
GMP's and FLINT's; addmul_2 beats two addmul_1 on Zen 4.  Found:

- **variable shift counts**: slp's shifts give 0 from a count of 64 on,
  which arm64 makes by a cmp and a csel after every shift (x86 likewise):
  6 ops a limb in lshift instead of 3.  clang unswitches the loop on the
  test, which does not change in it; the JIT would need the count's range
  (range analysis, with layout switching below) or to test it once
  outside the loop.
- **subtractions in the carry chains of products**: written as
  addmul_1 is (s = lo + h, then rp - s), submul_1 runs at 4.9 cycles a
  limb on M4 for the JIT and the C compilers alike, where addmul_1 so
  written takes 1.2 (its additions are reassociated into columns, the
  subtraction not).  With the borrow chained (submul_1c) the JIT takes
  1.53 on M4 (GMP 1.19) but 4.31 on Zen 4, where the first form is the
  faster (3.29; GMP 2.54).
- **rare corrections by selects or branches**: divrem_1's two
  corrections are selects in slp, on the recurrence: 15.6 on Zen 4 where
  gcc, branching on them (they are rare, so predicted), takes 10.3.  On
  M4 the selects are the faster (13.2 against clang's branches, 14.7).
  The kernel could choose by target with slp's ifs, or the JIT turn
  selects on a recurrence into branches where a target's selects cost.

## Extension kernels in p-bench

Per call.  The fields of BLS12-381 in blst's tower and Montgomery form,
products by Karatsuba at each level and every sum reduced; F_p^d by
FLINT's modulus for p of 50 bits, the product's coefficients and the
reduction's multiples summed in two limbs, reduced once each; matrices
row by row, sums from k = 0:

| Kernel | Products | Bound, scalar (M4; Zen 4) |
|---|---|---|
| fp2_mul | 3 products of F_p (6 limbs) | 150; 260 (multiplier) |
| fp12_mul | 54 products of F_p, ~130 sums | 2700; 4650 (blst reduces lazily: fewer reductions) |
| g1_dbl (dbl-2009-l) | 2 products, 5 squares of F_p | 350; 600 (squares as products) |
| fq_mul, d = 4 and 8 | d^2 + the modulus's terms x (d - 1) full products, 2d - 1 reductions | ~20, ~65; ~33, ~100 |
| mat_nmod (4 x 4) | 64 full products, 16 reductions | 59; 112 |
| dmat, dmat_r (4 x 4) | 64 mul and 48 add; 64 fma relaxed | 28, 16; 32, 32 (SIMD: 2 or 4 lanes less) |

Measured (2026-12-22; M4 / Zen 4, cycles):

| Kernel | JIT | clang | gcc | blst or FLINT |
|---|---|---|---|---|
| fp2_mul | 297 / 542 | 278 / 485 | 275 / 581 | 211 / 350 |
| fp12_mul | 7019 / 15479 | 6071 / 12187 | 5917 / 16024 | 3941 / 6832 |
| g1_dbl | 739 / 1209 | 692 / 1087 | 690 / 1352 | 628 / 1042 |
| fq_mul, d = 4 | 46.8 / 91 | 36.8 / 100 | 36.6 / 79 | 119 / 200 |
| fq_mul, d = 8 | 117 / 257 | 99 / 352 | 101 / 266 | 251 / 295 |
| mat_nmod | 104 / 218 | 87 / 371 | 87 / 191 | |
| dmat | 29.5 / 38.2 | 15.5 / 21.8 | 14.4 / 17.2 | |
| dmat_r | 24.4 / 33.8 | 9.4 / 15.9 | 10.1 / 15.1 | |

Compiling fp12_mul (some 60000 instructions) takes the JIT 0.19 s on M4
(0.44 s on Zen 4), the C compilers 6 to 8 s (21 s).  The fields'
kernels are within 5 to 25% of the C compilers; blst is 1.5 to 2.3 times
as fast at F_p^12, by lazy reduction (an algorithm the kernel could
use), and 1.1 to 1.4 times elsewhere.  (Over mpn_mod the compiler reduces late by
itself, and with functions called F_p^12 takes 1.03 of blst's time on Golden Cove and 0.87 on
the M4: see "Residues of several limbs".)  FLINT's fq_nmod_mul is 1.2 to 2.5 times slower than any of the straight-line versions.  Found:

- **constants of straight-line code**: mat_nmod's code makes 64-bit
  constants (the inverse, p shifted) at each use, 176 movk for 16
  entries on M4; fq_mul likewise.  This, not the FFT codelets, makes the
  item of making them once (above) matter.  (Done 2026-12-29.)
- **reassociation against throughput**: under SLP_FP_REASSOC each 4-term
  sum of dmat_r becomes a tree (2 fmul, 2 fmadd, 1 fadd) where a chain of
  fmadd is 4 ops; with 16 independent sums there is no latency to win.
- **SIMD**: the C compilers' 4 x 4 products of doubles are vectorised
  (twice as fast); the JIT is at the scalar bound for dmat.

## Kernels over n of several limbs, and with functions, in p-bench

`p-bench mm`, or by name.  Each has a row for every version: the JIT's code for plain arrays and for those in
Montgomery's form (* the one that slp_plan chooses), with no functions called and with all, the C compilers' for the
program lowered to limbs (functions as static functions of C, which they inline or not), FLINT's functions, blst's
where its fields are the same, and for F_p^12 a program written by hand on limbs.  All are checked against slp_run.

The bound (_mm_bounds) is for the algorithm named: schoolbook products and squares, Montgomery's reduction, one for
each sum of products; over the multipliers, the additions with carry (not on Zen 4) and the issue width.  Loads,
stores, moves and corrections of sums are not counted.  The latency of a reduced product is at least three multiplications, a carry
through its limbs and a select.

| Kernel | Operations (products, squares, reductions) |
|---|---|
| mm_mul, mm_sqr | 1, 0, 1; 0, 1, 1 |
| mm_vmul, mm_vpow (32 independent elements; x^65537) | for each 1, 0, 1; 1, 16, 17 |
| mm_dot (32 terms) | 32, 0, 1 |
| mm_inv (x^(n - 2) by digits of 4 bits; functions x^16 y and x^16) | by n: some bits / 4, bits, and their sum |
| mm_fp2; mm_dbl (dbl-2009-l) | 3, 0, 2; 2, 5, 6 |
| mm_fp12 (functions: products in F_p^2 and F_p^6) | 54, 0, 12 |

Cycles by call, or by element for mm_v* and mm_dot (2027-01-01; Apple clang 21 and gcc 16 on the M4, clang 23 and gcc 16
on Golden Cove).  In bold the form slp_plan chose, which the C has too:

M4:

| Kernel | bits | bound | JIT, plain | Montgomery | clang | gcc | FLINT | blst |
|---|---|---|---|---|---|---|---|---|
| mm_mul | 127 | 6.0 | 11.7 | **8.3** | 8.4 | 12.4 | 19.0 | |
| | 255 | 22.7 | 42.6 | **34.8** | 38.5 | 61.5 | 114 | 32.2 |
| | 381 | 50.0 | 69.4 | **73.9** | 85.0 | 124 | 138 | 59.3 |
| mm_sqr | 381 | 40.7 | 61.3 | **61.3** | 68.4 | 131 | 131 | 62.4 |
| mm_vmul | 381 | 50.0 | 68.0 | **71.3** | 84.7 | 122 | 190 | 65.2 |
| mm_vpow | 127 | 91.3 | 137 | **125** | 372 | 484 | 1121 | |
| | 255 | 326 | 514 | **494** | 728 | 1306 | 2144 | 914 |
| | 381 | 700 | 1058 | **1064** | 1406 | 2264 | 3051 | 1347 |
| mm_dot | 255 | 11.0 | **12.9** | 13.2 | 18.2 | 20.4 | 24.1 | |
| | 381 | 24.8 | **28.0** | 28.0 | 41.7 | 51.8 | 39.7 | |
| mm_inv | 255 | 6373 | 16298 | **16273** | 16767 | 25751 | 2398 | 3853 |
| | 381 | 20540 | **38880** | 42235 | 49448 | 57168 | 3444 | 6864 |
| mm_fp2 | 381 | 128 | **197** | 211 | 254 | 328 | 496 | 214 |
| mm_dbl | 381 | 290 | 557 | **553** | 572 | 1001 | 1175 | 649 |
| mm_fp12 | 63 | 100 | 318 | | 908 | 712 | 386 | |
| | 381 | 1876 | **3348** | 3528 | 5395 | 6290 | 11178 | 3969 |

Golden Cove:

| Kernel | bits | bound | JIT, plain | Montgomery | clang | gcc | FLINT | blst |
|---|---|---|---|---|---|---|---|---|
| mm_mul | 127 | 10.0 | 17.8 | **12.5** | 13.7 | 19.1 | 26.9 | |
| | 255 | 36.0 | 82.4 | **52.2** | 62.5 | 87.2 | 110 | 52.5 |
| | 381 | 78.0 | 140 | **110** | 117 | 168 | 188 | 106 |
| mm_sqr | 381 | 63.0 | 113 | **92.6** | 94.8 | 141 | 181 | 106 |
| mm_vmul | 381 | 78.0 | 171 | **110** | 327 | 166 | 197 | 110 |
| mm_vpow | 127 | 154 | 218 | **201** | 702 | 745 | 1034 | |
| | 255 | 516 | 829 | **737** | 2042 | 1642 | 1829 | 1197 |
| | 381 | 1086 | 2015 | **1816** | 4892 | 3368 | 2812 | 2108 |
| mm_dot | 255 | 16.6 | 24.0 | **23.1** | 29.6 | 34.1 | 32.1 | |
| | 381 | 37.3 | 56.1 | **54.8** | 71.6 | 73.9 | 60.9 | |
| mm_inv | 255 | 10146 | 20246 | **20136** | 24572 | 33225 | 2691 | 5560 |
| | 381 | 32025 | 54139 | **54184** | 56547 | 87639 | 3965 | 9308 |
| mm_fp2 | 381 | 192 | 408 | **343** | 360 | 487 | 679 | 332 |
| mm_dbl | 381 | 442 | 1044 | **803** | 818 | 1177 | 1633 | 983 |
| mm_fp12 | 63 | 200 | 575 | | 668 | 607 | 699 | |
| | 381 | 3180 | 6310 | **6014** | 6909 | 8198 | 16204 | 5917 |

- **functions**: for 381 bits, with none called, mm_fp12 takes 3868 (M4) and 9993 (Golden Cove), in 94 and 128 KB of
  code, and mm_inv 73488 and 70926, in 690 and 900 KB: 1.9 and 1.3 times as long as with the calls that the compiler chose.
  What it chose is within 2% of the better of none and all, or faster than both (mm_fp12 on the M4, two of three called).
- **by hand** F_p^12 takes 3230 and 5318, 4% and 12% less than what the compiler makes of the program over Z/nZ.
- **inverses** are much faster by a gcd, as FLINT and blst do: mm_inv is there as a long chain with calls, not as a way to
  invert.
- **mm_vpow** is where iterations in turns show: blst and the C compilers do one element after the other.
- **slp_plan** takes Montgomery's form for mm_mul and mm_vmul of 381 bits on the M4, 5 to 6% slower than plain.
- clang takes three times as long for an element of mm_vmul on Golden Cove as for a product alone (not looked into).
- What is left above the bound is least for mm_dot on the M4 (1.1 to 1.2 for 255 and 381 bits), and most where products wait
  for each other (mm_inv) and in F_p^12 (1.8 and 1.9).

The M4 changes its clock between 3.3 and 4.5 GHz at any time, which moved all figures by up to 30% from one run to the next
while it was measured once at the start; p-bench now does so before and after each timing of a kernel (not yet of a batch), and runs
agree to about 3% for the larger ones.  Not timed: Zen 4.

## Integer kernels in p-bench

Per call, or per word for siphash, xoshiro, pcg64 and udiv7.  ChaCha20
and SHA-256 over limbs of 32 bits, the others of 64; each against the
same in plain C, which is first checked on a known answer (RFC 7539's
block, SHA-256 of "abc", SipHash's vectors, Keccak-f of 0; PCG64 has
none).  The chains count every add, xor, rotation, shift and logical op
as 1 cycle (from a simulation of the dependencies), products as 3; the
throughput takes 6 integer ops a cycle on M4 and 4 on Zen 4, products 3
and 1:

| Kernel | Operations | Bound (M4; Zen 4) |
|---|---|---|
| chacha (20 rounds) | 976, chain 241 | 241; 244 |
| sha256 (a block) | ~2180 (with bic or andn), chain ~320 | 363; 544 (SHA instructions: far less) |
| siphash (2-4) | 30, chain 9 | 9; 9 |
| xoshiro (256**) | ~11, chain 2 | 2; 2.75 |
| pcg64 (XSL RR 128/64) | 4 products, chain a product and an add | 4; 4 |
| keccak (f[1600]) | ~3120 (with bic or andn), chain 252 | 520; 780 |
| sort16 (Batcher, 63 comparators, 10 deep) | 3 or 4 a comparator | 32; 63 |
| udiv7 (a high product and 3 or 4 ops) | | 0.67; 1.25 (to confirm) |

Measured (2026-12-22; M4 / Zen 4, cycles):

| Kernel | JIT | clang | gcc | C reference |
|---|---|---|---|---|
| chacha | 253 / 356 | 247 / 353 | 260 / 380 | 249 / 364 |
| sha256 | 592 / 773 | 469 / 645 | 440 / 671 | 957 / 2112 |
| siphash | 10.1 / 11.6 | 10.7 / 9.4 | 10.8 / 9.7 | 10.5 / 9.4 |
| xoshiro | 2.7 / 3.5 | 2.9 / 3.4 | 3.0 / 3.5 | 8.8 / 5.2 |
| pcg64 | 6.2 / 6.6 | 6.2 / 6.2 | 4.2 / 4.9 | 12.3 / 6.7 |
| keccak | 579 / 2544 | 545 / 994 | 859 / 1344 | 700 / 1237 |
| sort16 | 66 / 82 | 50 / 73 | 50 / 64 | 77 / 80 |
| udiv7 | 0.94 / 2.48 | 0.90 / 2.58 | 1.38 / 2.60 | 1.41 / 2.37 |

ChaCha (on M4), siphash and xoshiro are at their chains.  Found:

- **keccak on x86**: 3.3 times its bound, and 2.6 times clang's time.
  25 lanes do not fit in 16 registers, but the JIT spills about 1.7
  times as many accesses as clang (a frame of 7.9 KB, the pointer to the
  state among the values spilled), and makes chi's not and and two
  instructions where clang and gcc make one andn (600 of them); it also
  takes 9.4 ms to compile (2.2 ms on M4).
- **pcg64**: gcc's code is at the chain of the low half (a product and
  an add); the JIT's carried chain is about 2 cycles longer.
- **sha256 and sort16**: 15 to 35% slower than the C compilers on both.
- **udiv7 on Zen 4**: every version takes twice the bound, which assumes
  a high product a cycle: to confirm by microbenchmark.

## Batch kernels in p-bench

Programs of one instance, done for a batch (p-bench batch), by the W that
slp_plan chooses and by every other:

| Kernel | Where it is used | What it tries |
|---|---|---|
| b_mat4: 4 x 4 product, doubles | graphics, robotics | straight-line FMAs, more values than registers |
| b_fft: 16 complex points, floats | signal processing | the same, long, with constants |
| b_chol: solve A x = b, A 6 x 6 positive definite, doubles | Kalman filters, finite elements, batched LAPACK | square roots, divisions, long dependencies |
| b_lorenz: 32 steps of RK4 for Lorenz's system, each with its own rho, doubles | ensembles of ODEs, parameter sweeps | a loop in the instance with a carried state, a scalar that varies |
| b_biquad: 2 second-order sections on 32 samples, floats | audio of many channels | a loop over arrays, shared coefficients, state updated in place |
| b_raytri: a ray against triangles (Moller-Trumbore), floats | ray tracing, collisions | nested ifs, a shared ray, a returned value |
| b_bschol: Black-Scholes call and put, doubles | finance (PARSEC) | exp and log by the bits of doubles: Z64 ops between vector ops |
| b_chacha: ChaCha20 blocks, 32-bit limbs | stream ciphers | integers only: vectors of 32-bit limbs |
| b_zeval: a polynomial of 16 terms at many points, mod a 32-bit prime | multipoint evaluation, coding theory | Z/nZ (on vectors only since the tables below) |

The programs new here are checked against independent C (doubles, libm),
the others as elsewhere in p-bench.

M4, cycles per instance (2026-12-23; Apple clang and gcc 16, on instances one
after the other, "AoS", and on Wc interleaved, "AoSoA"):

| Kernel | W | JIT | JIT, W = 1 | JIT, best (W) | clang AoS | gcc AoS | clang AoSoA | gcc AoSoA |
|---|---|---|---|---|---|---|---|---|
| b_mat4 | 2 | 10.7 | 16.2 | 10.7 (2) | 9.0 | 17.7 | 16.3 | 17.8 |
| b_fft | 4 | 12.5 | 43.5 | 12.5 (4) | 42.4 | 26.8 | 50.5 | 12.6 |
| b_chol | 8 | 43.7 | 51.5 | 33.4 (2) | 45.7 | 38.6 | 25.5 | 32.0 |
| b_lorenz | 4 | 485 | 1287 | 424 (16) | 1258 | 662 | 1257 | 659 |
| b_biquad | 8 | 54.8 | 214 | 52.3 (16) | 216 | 221 | 213 | 222 |
| b_raytri | 4 | 4.5 | 36.9 | 4.4 (8) | 6.9 | 31.6 | 25.9 | 31.9 |
| b_bschol | 8 | 27.5 | 53.9 | 27.5 (8) | 36.1 | 48.9 | 35.1 | 48.9 |
| b_chacha | 1 | 248 | 248 | 248 (1) | 247 | 145 | 153 (16) | 138 (16) |
| b_zeval | 1 | 93.7 | 93.7 | 93.4 (64) | 88.5 | 106 | 89.1 (8) | 108 (8) |

Zen 4 (ifma; clang 18, gcc 14) and Emerald Rapids (odefix; gcc 13), the same
day, the C columns the best of the compilers.  The JIT uses 256 bits; on Zen
4 the compilers took 512 in the entries marked *, on the Xeon never:

| Kernel | Zen 4: W | JIT | JIT, best (W) | C AoS | C AoSoA | Xeon: W | JIT | JIT, best (W) | C AoS | C AoSoA |
|---|---|---|---|---|---|---|---|---|---|---|
| b_mat4 | 4 | 7.4 | 7.4 (4) | 14.0* | 7.1 | 4 | 8.0 | 8.0 (4) | 16.0 | 8.0 |
| b_fft | 8 | 9.8 | 9.8 (8) | 38.1* | 7.2 | 8 | 9.6 | 9.6 (8) | 79.0 | 8.1 |
| b_chol | 16 | 36.3 | 36.3 (16) | 65.2* | 19.7* | 16 | 38.0 | 35.7 (4) | 104 | 34.2 |
| b_lorenz | 8 | 286 | 235 (16) | 180* | 178* | 8 | 298 | 257 (16) | 1946 | 1897 |
| b_biquad | 16 | 24.5 | 23.4 (32) | 332 | 333 | 16 | 30.9 | 24.4 (32) | 283 | 288 |
| b_raytri | 8 | 3.0 | 2.9 (16) | 12.5* | 2.2 | 8 | 6.1 | 4.5 (32) | 58.6 | 61.4 |
| b_bschol | 8 | 31.9 | 31.9 (8) | 22.0* | 16.6* | 16 | 34.0 | 34.0 (16) | 117 | 28.4 |
| b_chacha | 1 | 309 | 306 (16) | 50.3* | 34.6* | 1 | 350 | 336 (32) | 84.3 | 50.1 |
| b_zeval | 1 | 126 | 122 (32) | 115 | 115 | 1 | 135 | 135 (1) | 114 | 115 |

(One of three runs on Zen 4 had b_lorenz at 444 and b_fft at 13.7: the
throttling of its floating-point units.)

With vectors of 512 bits (SLP_BENCH_BITS=512; since then the default on the
Xeon, where the table above has 256), the JIT's code for
the W chosen, two runs each (b_chacha and b_zeval had no vectors then):

| Kernel | Zen 4: 256 bits | 512 (W) | best W | Xeon: 256 bits | 512 (W) | best W |
|---|---|---|---|---|---|---|
| b_mat4 | 7.3, 7.9 | 8.4, 8.0 (8) | | 8.0 | 5.8, 5.9 (8) | |
| b_fft | 9.7, 9.9 | 11.9, 11.2 (16) | | 10.6, 9.6 | 6.7, 6.6 (16) | |
| b_chol | 33.4, 34.3 | 52.3, 51.8 (16) | 28.5 (8) | 38.8, 40.5 | 36.1, 36.2 (16) | 34.7 (8) |
| b_lorenz | 290, 294 | 193, 202 (8) | | 298 | 169 (16) | |
| b_biquad | 24.5, 25.2 | 17.4, 26.0 (32) | | 30.9 | 16.9 (32) | 15.7 (64) |
| b_raytri | 3.0, 3.2 | 2.5, 2.6 (16) | | 6.1 | 5.8 (16) | 3.3 (32) |
| b_bschol | 31.9, 32.3 | 25.9, 26.5 (8) | | 35.2 | 32.1 (16) | |

On the Xeon they are better for all; on Zen 4, whose units are 256 bits wide,
for the loops, b_raytri and b_bschol, but not for b_mat4 and b_fft, nor for
b_chol by the W chosen (16, 1.8 times as slow as 8).

- **Loops in the instance** are where a batch gains most over C: of b_biquad
  no compiler vectorizes the loop over the lanes, and the JIT is 3.9 times as
  fast on M4, 14 on Zen 4 and 9 on the Xeon.  Of b_lorenz gcc 14 and 16 do,
  clang and gcc 13 do not: on Zen 4 gcc is then faster (512 bits).
- **b_chol**: on M4 the W chosen takes 31% longer than the best, and clang's
  code for the same 8 lanes takes 25.5 against 43.7.  With 8 lanes each value
  is 4 registers there, so spills are the first thing to look at, both in the
  code and in what cost.c takes them to cost (since done).  On Zen 4 C takes 0.54 of the
  JIT's time, but with 512 bits; on the Xeon, with 256, 0.90.
- **b_lorenz**: 14 to 22% lost by the choice of W on all three: cost.c did
  not see what 16 lanes gain in a loop that waits for its own results.  On
  the Xeon b_biquad and b_raytri lose 27 and 37% too, where 32 lanes are best.
- **b_mat4**: on M4 clang does better by vectorizing inside of one instance
  (rows by broadcast elements), which needs no other layout: 9.0, about the 8
  that 64 FMAs take on 4 units of 2 lanes.
- **b_bschol**: the Z64 ops of exp and log are done lane by lane.  Slower than
  C on x86, by 1.2 with vectors as wide (Xeon) and by 1.9 against 512 bits.
- **b_chacha**: the most to gain by vectors of integers: C takes 0.56 of the
  JIT's time on M4, 0.14 on the Xeon and 0.11 on Zen 4.  Since then there are
  vectors of 32-bit limbs, and with the W chosen a block takes 107 cycles on
  the M4 (W = 8), 41 on Zen 4 and 33.5 on the Xeon (W = 16, 512 bits), for 248,
  343 and 335 with W = 1; C with vectors written by hand takes 95, 39 and 33.
  cost.c counts the general registers too since then, but still takes W = 1
  for 249 and 232 on x86-64, too little; likely for the copies that
  instructions of two operands need (not verified).  For b_zeval no compiler
  finds any.
- **high halves and full products of 32-bit limbs** (MULHI, MULFULL) in
  vectors, for Z/nZ to come: two widening products and their halves put
  together.  Cycles a vector, as measured (MULHI / MULFULL): M4 0.75 / 1.0
  (4 lanes); Zen 4 1.5 / 2.0 (8 lanes) and 3.0 / 3.6 (16); the Xeon 1.9 / 2.6
  and 3.1 / 4.2.  (Z/nZ uses them since.)
- **sums and differences with carries of 32-bit limbs** (ADC, SBB) in vectors,
  for the same: the carries are masks, found by compares, or with AVX-512 by a
  vpternlogd and a shift.  Cycles a vector, as measured: M4 1.25; Zen 4 1.0 (8
  lanes) and 2.0 (16); the Xeon 1.33 and 1.9.  Less if there is no carry in, or
  if an operand is the high half of a product, but not with AVX-512, where only
  the first saves an instruction.  AVX2 alone is not measured, only counted.
- **b_sha256** (a block, added later; 512 bits on x86-64, C as above):

  | | W | JIT | JIT, W = 1 | JIT, best (W) | C AoS | C AoSoA |
  |---|---|---|---|---|---|---|
  | M4 | 8 | 228 | 590 | 211 (16) | 265 | 265 |
  | Zen 4 | 16 | 95 | 719 | 88 (32) | 78 | 68 |
  | Xeon (gcc only) | 16 | 84 | 724 | 84 (16) | 101 | 88 |

  On Zen 4 C is faster, by 1.4: not looked into.
- **Z/nZ on 32-bit elements** (b_z...30: n = 998244353; b_zdot16: n = 65521).
  An instance is one element of a product or of rp += c ap, a dot product of
  32 terms, a polynomial of 16 at a point, or a transform of length 16.
  Cycles an instance, with the W chosen, with W = 1, and the best of clang and
  gcc (on Zen 4 and the Xeon clang 23.1.7 and gcc 16.2.0), for the instances
  one after the other or interleaved:

  | | M4: JIT (W) | W = 1 | C | Zen 4: JIT (W) | W = 1 | C | Xeon: JIT (W) | W = 1 | C |
  |---|---|---|---|---|---|---|---|---|---|
  | b_zmul30 | 0.94 (16) | 2.56 | 0.82 | 0.63 (32) | 7.22 | 1.42 | 0.58 (32) | 4.33 | 1.45 |
  | b_zaxpy30 | 1.15 (16) | 2.75 | 1.51 | 0.74 (16) | 6.49 | 1.59 | 0.68 (32) | 4.82 | 1.82 |
  | b_zdot30 | 21.4 (16) | 94.0 | 91.9 | 14.6 (16) | 132 | 141 | 12.4 (16) | 142 | 124 |
  | b_zdot16 | 15.0 (16) | 90.8 | 68.9 | 11.4 (16) | 122 | 127 | 10.7 (16) | 131 | 96.7 |
  | b_zeval30 | 23.2 (32) | 198 | 144 | 12.6 (64) | 242 | 74.1 | 12.9 (64) | 236 | 87.6 |
  | b_zntt30 | 21.8 (4) | 61.2 | 19.8 | 13.1 (16) | 143 | 12.6 | 13.9 (16) | 117 | 16.6 |

  (W = 1 was then computed on limbs of 32 bits; see "The width of elements in
  memory" for limbs of 64.)  The W chosen is
  within 1.16 of the best on all batch kernels, but for the dot products on
  the Xeon with 512 bits (about 1.05 to 1.2, varying by run).  Those
  lose in proportion to their length, so it is not a branch: an iteration has
  a chain of 3 cycles and needs 5 of the two ports, and takes 6.5, but only 5.3
  a vector with two vectors.  (Taking the p-norm of the two in cost.c for the
  greater, p = 2, 3, 4, was no better on the whole, and chose b_biquad 1.27
  times too slow on Zen 4 at 512 bits with p = 2.)  A dot product of any length
  is carried in 2 limbs, the high one kept below n.  On x86-64 the 64-bit products of the even and
  the odd lanes stay two vectors through such sums, and through the shift of
  a reduction (see _slp_pairs), and are joined into limbs only where
  those are used.  cost.c counts this so (t-cost.c compares it with the code),
  which made b_zeval30 choose the best W, not one 1.22 times slower.
- Spilled values whose ranges do not meet share a slot, and a frame may be of up to
  8 MiB (SLP_MAX_SLOTS), so that many lanes of a large program are slow, not refused:
  64 lanes of b_bschol take 65.8 cycles an instance on the Xeon, against 31.2 for 16.
- The register allocator gives up only if one instruction needs more registers than there
  are (that isel does not make).  Of 240000 random programs none evicted values in more than
  two rounds, or had no register for a temporary (t-assign.c makes such a case).

### The width of elements in memory

Elements of Z/nZ of 32 bits are computed with in limbs of 64 bits by scalar
code (2026-12-24): loads zero-extend, and the elements stay packed in memory.
Vectors stay on limbs of 32, and cost.c chooses between the two.  W = 1,
cycles an instance, before and after:

| | M4 | after | Zen 4 | after | Xeon | after |
|---|---|---|---|---|---|---|
| b_zmul30 | 2.50 | 1.51 | 7.22 | 4.60 | 4.33 | 3.02 |
| b_zaxpy30 | 2.75 | 1.55 | 6.49 | 4.64 | 4.82 | 3.03 |
| b_zdot30 | 93.7 | 44.8 | 132 | 84.4 | 142 | 69.4 |
| b_zdot16 | 91.1 | 43.0 | 122 | 78.5 | 131 | 69.3 |
| b_zeval30 | 198 | 91.1 | 242 | 167 | 236 | 122 |
| b_zntt30 | 61.0 | 35.9 | 143 | 91.5 | 117 | 66.2 |

p-memory runs loops over Z/nZ (r = a b, y = c x + y, a . b, and Horner's rule) on
arrays in the first cache (2^10 elements) and larger, to 2^25, which no cache
holds; one thread.  Cycles an element (2026-12-26), by the bits of the elements / of
the limbs, or of the elements where the iterations are marked as independent
(vec).  A star is the width that slp_plan chooses, where there are several.  (Zen 4
with a rest of 30 ms before each timing, -r 30: without, its clock goes up
and down by a tenth, and two runs did not agree.)

n = 998244353:

| | elements | M4: 64/64 | 32/64 | 32/32 | vec 32 | Zen 4: 64/64 | 32/64 | 32/32 | vec 32 | Xeon: 64/64 | 32/64 | 32/32 | vec 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mul | 2^10 | 1.5 | 1.4 | 2.37 | 0.92 | 4.72 | 4.38 | 7.04 | 0.6 | 3.01 | 3 | 4.37 | 0.65 |
| | 2^18 | 1.53 | 1.47 | 2.54 | 0.95 | 4.92 | 4.99 | 7.18 | 0.68 | 3.84 | 3 | 4.36 | 1.77 |
| | 2^22 | 1.55 | 1.5 | 2.62 | 0.96 | 5.3 | 5.45 | 7.16 | 0.65 | 6.17 | 3.24 | 4.39 | 1.66 |
| | 2^25 | 1.63 | 1.5 | 2.55 | 0.97 | 5.95 | 5.59 | 7.23 | 1.95 | 6.39 | 3.57 | 4.6 | 2.73 |
| axpy | 2^10 | 1.58 | 1.53 | 2.75 | 1.15 | 4.65 | 4.63 | 6.32 | 0.7 | 3.03 | 3.02 | 4.84 | 0.73 |
| | 2^18 | 1.69 | 1.47 | 2.58 | 1.16 | 5.34 | 4.81 | 6.97 | 0.87 | 3.03 | 3.01 | 4.82 | 0.83 |
| | 2^22 | 1.71 | 1.62 | 2.8 | 1.16 | 5.07 | 4.62 | 6.35 | 0.7 | 4.91 | 3.3 | 4.83 | 1.11 |
| | 2^25 | 1.84 | 1.62 | 2.75 | 1.16 | 5.84 | 5.17 | 6.99 | 1.49 | 5.51 | 3.45 | 5 | 2.22 |
| dot | 2^10 | 1.05 | 1.05 | 3.98 | 0.7 | 1.7 | 1.67 | 4.33 | 0.44 | 1.45 | 1.61 | 5.11 | 0.38 |
| | 2^18 | 1.07 | 1.03 | 4.03 | 0.63 | 1.83 | 1.74 | 4.53 | 0.44 | 2.33 | 1.59 | 5.15 | 0.58 |
| | 2^22 | 1.08 | 1.06 | 4.05 | 0.63 | 2.02 | 1.67 | 4.36 | 0.35 | 4.07 | 2.31 | 5.15 | 1.07 |
| | 2^25 | 1.13 | 1.04 | 4.03 | 0.63 | 2.04 | 1.77 | 4.54 | 0.82 | 4.62 | 2.58 | 5.25 | 1.98 |
| eval | 2^10 | 13.9 | 13.9 | 20.1 | | 14.9 | 14.9 | 18.9 | | 14.9 | 14.8 | 21 | |
| | 2^25 | 14.1 | 14.1 | 20.3 | | 15 | 15 | 18.9 | | 15 | 15 | 21.1 | |

n = 65521:

| | elements | M4: 64/64 | 32/64 | 16/64 | vec 32 | vec 16 | Zen 4: 64/64 | 32/64 | 16/64 | vec 32 | vec 16 | Xeon: 64/64 | 32/64 | 16/64 | vec 32 | vec 16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mul | 2^10 | 1.09 | 1.08 | 1.06 | 0.57* | 0.63 | 3.48 | 3.02 | 3.01 | 0.43* | 0.59 | 3 | 3 | 3 | 0.44* | 0.6 |
| | 2^18 | 1.12 | 1.11 | 1.1 | 0.57* | 0.64 | 3.66 | 3.31 | 3.16 | 0.51* | 0.61 | 3.85 | 2.99 | 2.99 | 1.55 | 0.59* |
| | 2^22 | 1.13 | 1.12 | 1.11 | 0.58* | 0.64 | 4.65 | 3.03 | 3.01 | 0.5* | 0.62 | 5.93 | 3.27 | 3.04 | 1.64 | 1.18* |
| | 2^25 | 1.15 | 1.17 | 1.16 | 0.55* | 0.65 | 4.96 | 4.11 | 3.82 | 1.91 | 1.13* | 6.26 | 3.48 | 3.06 | 2.65 | 1.51* |
| axpy | 2^10 | 1.13 | 1.11 | 1.04 | 0.53* | 0.76 | 3.01 | 3.01 | 3.03 | 0.47* | 0.61 | 3.01 | 3.01 | 3.01 | 0.48* | 0.62 |
| | 2^18 | 1.17 | 1.11 | 1.05 | 0.54* | 0.75 | 3.83 | 3.5 | 3.25 | 0.6* | 0.64 | 3.02 | 3 | 2.99 | 0.74 | 0.61* |
| | 2^22 | 1.18 | 1.13 | 1.12 | 0.58* | 0.76 | 3.4 | 3.01 | 3 | 0.47* | 0.61 | 4.58 | 3.34 | 3.03 | 1.11 | 0.72* |
| | 2^25 | 1.26 | 1.21 | 1.14 | 0.59* | 0.76 | 4.52 | 3.76 | 3.85 | 1.34 | 0.89* | 5.33 | 3.39 | 3.04 | 2.2 | 1.19* |
| dot | 2^10 | 1.05 | 1.05 | 1.05 | 0.51* | 0.5 | 1.64 | 1.66 | 1.6 | 0.35* | 0.41 | 1.44 | 1.61 | 1.61 | 0.36* | 0.42 |
| | 2^18 | 1.07 | 1.04 | 1.04 | 0.41* | 0.4 | 1.88 | 1.78 | 1.72 | 0.38* | 0.37 | 2.44 | 1.59 | 1.58 | 0.54 | 0.34* |
| | 2^22 | 1.07 | 1.06 | 1.05 | 0.41* | 0.41 | 2.14 | 1.67 | 1.67 | 0.31* | 0.34 | 4.49 | 2.5 | 1.71 | 1.04 | 0.63* |
| | 2^25 | 1.09 | 1.02 | 1.04 | 0.41* | 0.41 | 2.04 | 1.77 | 1.72 | 0.83 | 0.47* | 4.71 | 2.6 | 1.77 | 1.86 | 1.08* |
| eval | 2^10 | 9.9 | 9.9 | 9.91 | | | 10.9 | 10.9 | 10.9 | | | 10.8 | 10.8 | 10.8 | | |
| | 2^25 | 10.1 | 10.1 | 10.1 | | | 11 | 11 | 11 | | | 11.1 | 11 | 11 | | |

n = 251:

| | elements | M4: vec 32 | vec 16 | vec 8 | Zen 4: vec 32 | vec 16 | vec 8 | Xeon: vec 32 | vec 16 | vec 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| mul | 2^10 | 0.32* | 0.38 | 0.57 | 0.29* | 0.45 | 0.44 | 0.3* | 0.47 | 0.47 |
| | 2^18 | 0.37* | 0.38 | 0.57 | 0.44 | 0.46* | 0.44 | 1.51 | 0.49* | 0.46 |
| | 2^22 | 0.41 | 0.38* | 0.57 | 0.52 | 0.47* | 0.44 | 1.61 | 1.16 | 0.74* |
| | 2^25 | 0.43 | 0.39* | 0.58 | 1.86 | 1.06 | 0.67* | 2.73 | 1.49 | 0.69* |
| axpy | 2^10 | 0.32* | 0.51 | 0.69 | 0.32* | 0.45 | 0.45 | 0.4* | 0.49 | 0.49 |
| | 2^18 | 0.31* | 0.51 | 0.69 | 0.46* | 0.48 | 0.46 | 0.62 | 0.48* | 0.47 |
| | 2^22 | 0.34* | 0.51 | 0.69 | 0.37* | 0.45 | 0.45 | 1.09 | 0.68 | 0.66* |
| | 2^25 | 0.35* | 0.51 | 0.7 | 1.31 | 0.81 | 0.62* | 2.12 | 1.19 | 0.66* |
| dot | 2^10 | 0.49* | 0.48 | 0.56 | 0.35* | 0.4 | 0.4 | 0.36* | 0.43 | 0.39 |
| | 2^18 | 0.41* | 0.4 | 0.5 | 0.4* | 0.37 | 0.33 | 0.57 | 0.34* | 0.34 |
| | 2^22 | 0.41* | 0.41 | 0.5 | 0.31* | 0.34 | 0.33 | 1.05 | 0.64 | 0.58* |
| | 2^25 | 0.41* | 0.41 | 0.51 | 0.93 | 0.62 | 0.53* | 1.94 | 1.13 | 0.5* |

Padding to 64 bits in memory gains little in the first cache (at most 11 percent,
the dot product on the Xeon, probably for the loads no longer folded into the
products; on Zen 4 it is even up to 1.4 times slower), and loses out of it where the
memory is the bound: on the Xeon up to 1.9 times.

Elements of 16 bits, against 32, both on vectors: on the M4 never faster by more
than a tenth, and mostly slower.  On Zen 4 and the Xeon slower in the first cache,
by up to 1.6 times, and faster at 2^25, by 1.5 to 1.9 times; on the Xeon already at
2^18, out of its second cache, by up to 3 times.  Those of 8 bits are up to 4 times
as fast as those of 32 at 2^25 on the Xeon, and 2.8 on Zen 4.  On scalars
16 bits against 32 hardly matter but on the Xeon at 2^25 (up to 1.5 times).

The width chosen is within 2 percent of the best on the M4 and 7 on Zen 4 and the
Xeon, but 21 for the dot product mod 251 at 2^18 on Zen 4, where two later runs had
all three widths within 3 percent.  Near where a cache ends it is worse: see "The width
chosen".

cost.c at first took such scalars to be faster than they are, and chose them for
the dot products with W = 4 fixed on the M4 (45 cycles, vectors 32).  Not
seen were (2026-12-24):

- that a machine goes back to the beginning of a loop once a cycle at most,
  also where the inner loops of several iterations overlap (an inner loop of 64
  whose body takes no longer: 1.05 to 1.34 cycles an iteration);
- that the end of an inner loop is mispredicted from some count on: about 40 on
  the M4, 350 on Zen 4, 150 on Golden Cove, for 20 to 40 cycles.  (Loops of
  unknown length are taken to be of 64, so that only the M4 pays this for them);
- that MIN and MAX of words are a compare and a select, of 2 cycles, not 1.

The dot product modulo 998244353 of 64 terms on the M4, cycles an instance:

| W | before | after | time |
|---|---|---|---|
| 1 | 47.0 | 89.0 | 82.7 |
| 2 | 53.3 | 89.5 | 88.7 |
| 4 | 54.3 (scalars) | 75.7 (vectors) | 91 (scalars), 66.9 (vectors) |

From about 180 terms on scalars are faster for W = 4, which a program can say
by slp_loop_expect (a loop of unknown length is else taken to be of 64).  The
choice then changes at about 90, so that between these it is up to 30 percent
slower than the other.  (The times of p-bench are
for 32 terms, the estimates for 64: they are not to be compared but for the
order.)  The W that slp_plan chooses are as before on all three machines.

Left: elements of 8 and
16 bits have no ring that is compiled yet, but a word (slp_arg_struct) may be
of these too.

#### The width chosen

Loops r = a b, y = c x + y, a . b and the sum of a, mod 251 and 65521 (nmod32), on
2^11 to 2^26 elements of 8, 16 and 32 bits (2026-12-26, one thread): the time is
the longer of that of the arithmetic (cost.c) and that of getting the arrays
to and from where they are, bytes over a rate by level, those of arrays written
counted once:

| | from | read, bytes a cycle | written |
|---|---|---|---|
| Zen 4 (7950X3D), third cache | 1 MB | 32 (24 seen) | 32 |
| memory | 32 MB (96 on half of its cores) | 9.5 | 4.7 |
| Xeon 6538Y+, third cache | 2 MB | 6.4 | 6.4 |
| memory | 60 MB | 4.3 | 4.3 |
| M4, memory | 16 MB | 28 | 28 |

slp_plan so chooses, of the loops above, widths that take 1, 2 and 0.2 percent more
than the best on the M4, Zen 4 and the Xeon, on average.  Batches, which the
rates were not made from: cycles an instance with elements of 32 bits, and with
those chosen (bits), for 2^20 instances:

| | M4: 32 | chosen | Zen 4: 32 | chosen | Xeon: 32 | chosen |
|---|---|---|---|---|---|---|
| r += a b, 4 elements, mod 251 | 3.42 | 1.79 (16) | 7.47 | 3.05 (16) | 12.2 | 2.71 (8) |
| 4 coefficients by Horner's rule, mod 251 | 1.06 | 1.06 (32) | 3.25 | 3.25 (32) | 6.01 | 1.85 (8) |
| 2 x 2 matrix by vector, mod 251 | 1.12 | 1.01 (16) | 3.85 | 1.62 (16) | 5.70 | 1.75 (8) |
| r += a b, mod 65521 | 2.41 | 2.41 (32) | 7.30 | 3.07 (16) | 9.46 | 4.68 (16) |
| Horner, mod 65521 | 2.05 | 2.05 (32) | 3.67 | 3.67 (32) | 6.35 | 3.07 (16) |
| matrix by vector, mod 65521 | 2.19 | 2.19 (32) | 4.28 | 2.15 (16) | 6.82 | 3.24 (16) |

(The 3.42 of the M4 is probably noise: with 2^23 instances it is 1.96.)  For 2^10 and
2^14 instances the width stays 32.  Not seen: arrays gone over several times by one
call, and other threads that use the same cache or memory.

Where the caches end is asked of the system if the target is the host (2026-12-26;
_slp_host_caches in target.c), once for each compiler, which takes from 0.1 to 3 ms;
the sizes in the table above are for other targets.  If the cores that the thread may run on
differ, the smallest counts: the 7950X3D has 96 MB for half of its cores and 32 for the
others, so 96 only if the thread is bound to the former, and 32 else, as it may
move.  To take 32 for 96 cost up to 1.24 times at 2^22; now the choices there are
within 7 percent of the best.  Where the arrays take from a half to all of the third
cache, it is less clear: on Zen 4 up to 1.6 times slower than the best (r = a b mod 251,
2^23 elements), as part of them is then no longer in the cache.  (p-memory first
timed a single pass for more than 2^18 elements, after those of other widths had put
the arrays out of the caches; it now goes over them once before, up to 2^24.)

### The choice of W

The tables above are from before cost.c was changed (2026-12-23) by what
p-bench lanes shows, the estimate for each W beside the time:

- iterations overlap in the window also if one does not fit in it as a whole
  (see _overlap);
- loads and stores for want of registers are counted by going through the
  program with a file of registers, that puts in memory what is used last.
  Before, each value made while more were live than there are registers was
  charged a store and a load, often far more than the code has;
- a NEG that only FMAs read is free.

Time by the W chosen over that by the best W (and the W chosen), one run each
before and after; they vary by some percent between runs:

| Kernel | M4 | after | Zen 4, 256 bits | after | Xeon, 512 bits | after |
|---|---|---|---|---|---|---|
| b_mat4 | 1.00 (2) | 1.00 (2) | 1.00 (4) | 1.00 (4) | 1.00 (8) | 1.00 (8) |
| b_fft | 1.00 (4) | 1.00 (4) | 1.00 (8) | 1.00 (8) | 1.00 (16) | 1.00 (16) |
| b_chol | 1.30 (8) | 1.11 (16) | 1.02 (16) | 1.00 (16) | 1.03 (16) | 1.00 (8) |
| b_lorenz | 1.16 (4) | 1.02 (8) | 1.02 (8) | 1.00 (16) | 1.00 (16) | 1.11 (32) |
| b_biquad | 1.05 (8) | 1.00 (16) | 1.04 (16) | 1.00 (32) | 1.09 (32) | 1.00 or 1.8 to 2.5 (64) |
| b_raytri | 1.01 (4) | 1.00 (4) | 1.03 (8) | 1.06 (8) | 1.63 (16) | 1.13 (16) |
| b_bschol | 1.00 (8) | 1.00 (8) | 1.00 (8) | 1.01 (16) | 1.00 (16) | 1.12 (8) |

That b_biquad with 64 lanes took 15.7 cycles in some processes and 31 to 42 in
others was for vectors spilled across cache lines: x86-64 code with vectors in
slots now aligns rsp to their size.  The time after that over the time before,
by the same W (Xeon: the lower of two runs; Zen 4: by the time of W = 1 of the
same run, as its clock varies, the median of three):

| Kernel | Zen 4, 256 bits (W) | Zen 4, 512 bits (W) | Xeon, 512 bits (W) |
|---|---|---|---|
| b_chol | 0.85 (16) | 0.78 (8) | 1.00 (8) |
| b_lorenz | 0.78 (16) | 0.61 (16) | 0.65 (32) |
| b_biquad | 0.93 (32) | | 0.86, or 0.4 against the slow runs (64) |
| b_bschol | 0.95 (16) | | 1.00 (8) |

### Loops of one instance

A loop of n independent iterations is cut into pieces of W = V, 2V or 4V, for V
the lanes of a register, and a rest of scalars (cut.c); cost.c chooses, for the
length that slp_loop_expect says, or 64 (2026-12-24).  Cycles a call, scalars
and what is chosen if nothing is said (W: 4 or 8 on the M4, 8 on Zen 4, 16 on the
Xeon), for r = a b, r += a b and a cubic polynomial at a[i], modulo 998244353:

| | n | M4 | after | Zen 4 | after | Xeon | after |
|---|---|---|---|---|---|---|---|
| mul | 7 | 11.5 | 12.2 | 45 | 50 | 24 | 40 |
| | 15 | 23.7 | 17.3 | 85 | 54 | 56 | 78 |
| | 16 | 25.5 | 17.0 | 72 | 21 | 60 | 15 |
| | 64 | 102 | 59 | 266 | 70 | 219 | 42 |
| | 1000 | 1616 | 927 | 4119 | 1073 | 3014 | 700 |
| axpy | 7 | 18 | 37 | 37 | 51 | 26 | 45 |
| | 64 | 113 | 83 | 324 | 82 | 202 | 50 |
| | 1000 | 1804 | 1152 | 5876 | 1184 | 3031 | 820 |
| cubic | 7 | 42 | 100 | 91 | 150 | 71 | 153 |
| | 15 | 87 | 103 | 194 | 158 | 150 | 325 |
| | 64 | 366 | 284 | 815 | 192 | 629 | 170 |
| | 1000 | 5738 | 4435 | 12790 | 3040 | 9809 | 2920 |

So a rest costs up to 2.4 times what scalars do, as it is on limbs of 32 bits;
saying that n is small keeps the scalars.  Compiling such a loop takes 2 to 4 times
as long, up to 0.12 ms, as each W is tried.

Batches of a fixed layout with W = 1 are loops of m instances, and get vectors
so too: b_lorenz 1287 to 430 cycles (M4), 1725 to 387 (Zen 4), 1652 to 240 (Xeon);
b_zeval30 91 to 31, 157 to 20 and 122 to 27.

There the lanes of a vector lie apart in memory.  On x86-64 they were put in one by one, a
limb by way of a general register, and each under a mask with AVX-512.  Since 2026-12-27
they are loaded into xmm registers and joined by pairs, 7 instructions for 4 lanes of 64
bits (_slp_gathers), and cost.c knows this, and that each lane needs a pointer into each
array, which is loaded and stored where there are more than registers.  Cycles an instance
for W = 1 (p-bench lanes), before and after; "-" where the code is of scalars as before:

| | Zen 4 | AVX2 alone | Xeon | AVX2 alone |
|---|---|---|---|---|
| b_zeval50 | 10.2 / 4.2 | 9.4 / 8.0 | 8.9 / 4.4 | 9.6 / 8.4 |
| b_zdot50 | 11.2 / 4.9 | 14.0 / 11.8 | - | - |
| b_zsum50 | 15.2 / 5.8 | 24.7 / 8.6 | - | - |
| b_zdotn50 | 108 / 43 | 118 / 62 | - | - |
| b_zeval60 | 22.0 / 11.1 | - | - | - |
| b_zdot60 | 11.1 / 8.2 | 16.9 / 10.5 | - | - |
| b_zsum60 | 15.0 / 7.4 | 15.1 / 8.7 | - | - |
| b_zdotn60 | 106 / 80 | - | - | - |
| b_zeval64 | 22.4 / 14.0 | - | - | - |
| b_zsum64 | 16.1 / 8.9 | - | - | - |
| b_zdot30 | 79 / 56 | 78 / 55 | - | - |
| b_raytri | 15.0 / 8.2 | 11.3 / 9.5 | 20.6 / 11.0 | 13.8 / 12.3 |

For this cost.c learnt that what follows a loop does not wait for it to end (it
had put 48 cycles too much on the pieces and the rest); and for the M4, that
only about 170 instructions on words are in flight, and that moving on the pointers
takes units from products.

### Sums across lanes

Loops of one instance that carry sums (sums.c) keep them in the lanes, and add
these up after the last piece (2026-12-24).  Cycles at n = 1000, scalars and
the W chosen for that n; those of floats with SLP_FP_REASSOC, but max:

| | M4 | after | Zen 4 | after | Xeon | after |
|---|---|---|---|---|---|---|
| nmod32 dot | 1041 | 679 | 1910 | 569 | 1628 | 431 |
| nmod32 sum | 1026 | 462 | 1194 | 365 | 1287 | 250 |
| uint32 xor | 896 | 101 | 898 | 131 | 965 | 86 |
| float dot | 2501 | 202 | 3503 | 197 | 3722 | 169 |
| double dot | 2515 | 390 | 3518 | 376 | 3724 | 215 |
| double sum | 1735 | 260 | 2633 | 222 | 1842 | 153 |
| double max | 1633 | 217 | 5409 | 537 | 8954 | 502 |

For this,

- cost.c takes a call to overlap with the next as the iterations of a loop do.
  Before, it waited for the adding up (60 to 80 cycles for nmod32), of which
  little is seen from outside, and kept short sums on scalars;
- if n < W, the pieces are jumped over with what is before and after them.

The time by the W chosen over that by the best W, on average over 14 loops of
one instance (9 of them sums) and n = 1, 3, 7, 16, 31, 64, 100, 300 and 1000:

| | M4 | after | Zen 4 | after | Xeon | after |
|---|---|---|---|---|---|---|
| n said by slp_loop_expect | 1.11 | 1.10 | 1.12 | 1.09 | 1.11 | 1.10 |
| nothing said (64 taken) | 1.21 | 1.19 | 1.23 | 1.12 | 1.37 | 1.21 |

W up to 8V changes these by at most 0.01, either way, so 4V stays the most.

### The rest of a loop

What pieces of W = 2V or 4V leave is cut again into pieces of V, the lanes of a
register, and only what those leave is done one by one (cut.c, 2026-12-24).  The
lanes of a sum go from the first pieces into the second, and are added up once.
Pieces of V / 2 after these gained nothing.

A wrong W now costs less, so a larger one is taken even if it is estimated to be
5% slower (MORE in compiler.c; before, only if 5% faster), but vectors only if
they are estimated to be 5% faster than scalars.  The time by the W chosen over
that by the best, as in "Sums across lanes", of the code before and after:

| | M4 | after | Zen 4 | after | Xeon | after |
|---|---|---|---|---|---|---|
| n said by slp_loop_expect | 1.11 | 1.09 | 1.12 | 1.07 | 1.13 | 1.08 |
| nothing said (64 taken) | 1.24 | 1.14 | 1.17 | 1.12 | 1.27 | 1.21 |
| the same, n >= 300 | 1.19 | 1.10 | 1.28 | 1.07 | 1.38 | 1.15 |

For n < V calls take up to 5 cycles more on x86, if nothing is said.  Compiling
a marked loop takes 10 to 35% longer (at most 0.09 ms on the M4).

Loops of a constant count of 65 or more were not always done by vectors: where
there were 2 to 64 pieces, _slp_widen took the loop over the pieces instead of
those of a piece.

With AVX-512, LOAD_IF, STORE_IF and BITS of the lanes of a register are masked
moves and moves to a mask register, so what pieces of V leave can be one more
piece, under a condition, and is where the body has no loops and accesses
consecutive elements (cut.c, widen.c).  Elsewhere they are split into ifs.

For fewer than V iterations in all, a sum then sets up and adds up lanes for
little.  Where that is dear, as over Z/nZ, these are done one by one, and only what
whole pieces leave is under a mask (SLP_REST_AFTER): if V - 1 iterations are
estimated to take more than 1.5 times as long by vectors (DEAR in compiler.c; twice, until
the steps of pointers were counted for scalars too, 2026-12-27).  Cycles
per call with the rest one by one, and as now, for W = V, the default width of each
(8 lanes of 32 bits on Zen 4, 16 on the Xeon), medians over four offsets of the
code; for n the same in all calls, and for n at random:

| | 1 | 7 | 15 | 31 | 300 | 1-7 | 8-15 | 16-31 |
|---|---|---|---|---|---|---|---|---|
| float dot, Zen 4 | 9, 11 | 20, 11 | 22, 12 | 26, 16 | 98, 88 | 18, 11 | 19, 12 | 23, 16 |
| uint32 xor, Zen 4 | 9, 10 | 16, 10 | 17, 11 | 20, 13 | 72, 58 | 16, 11 | 17, 11 | 21, 15 |
| nmod32 add, Zen 4 | 10, 10 | 24, 10 | 28, 12 | 33, 19 | 151, 144 | 18, 9 | 19, 12 | 23, 16 |
| nmod32 dot, Zen 4 | 13, 11 | 29, 29 | 48, 39 | 58, 49 | 202, 187 | 23, 27 | 44, 44 | 52, 52 |
| nmod32 sum, Zen 4 | 10, 11 | 20, 23 | 35, 27 | 42, 34 | 140, 136 | 17, 19 | 30, 25 | 36, 29 |
| float dot, Xeon | 10, 11 | 21, 11 | 33, 11 | 38, 12 | 76, 46 | 28, 11 | 49, 11 | 46, 13 |
| uint32 xor, Xeon | 10, 10 | 19, 10 | 38, 10 | 32, 11 | 52, 31 | 30, 9 | 43, 9 | 37, 12 |
| nmod32 add, Xeon | 9, 11 | 23, 10 | 41, 11 | 42, 11 | 72, 52 | 32, 10 | 54, 10 | 48, 12 |
| nmod32 dot, Xeon | 15, 12 | 29, 32 | 48, 64 | 87, 65 | 183, 178 | 33, 36 | 60, 66 | 81, 63 |
| nmod32 sum, Xeon | 9, 10 | 20, 25 | 27, 50 | 65, 39 | 109, 103 | 31, 35 | 50, 54 | 59, 38 |

With n the same the end of a scalar loop is predicted, so that this flatters what
is done one by one: at random a mask gains from n = 1 on for most.  On the Xeon
the dot and sum over Z/nZ are slower than before for n from 8 to 15: by 4 to 6
cycles at random, but by 16 and 23 for n = 15 in all calls (why is not known, as
the scalar loop is the same).  Under a mask the sum would take 35 for all n < 16.  By hand a float dot
takes 8 cycles for n = 15 on Zen 4, 7 on the Xeon.

Loops expected to run 8 times or less are not unrolled (UNROLL_FEW in unroll.c):
with n at random the jump into the copies is mispredicted as well as the end.  For
n from 1 to 7 the nmod32 dot took 43 cycles with the copies, 27 without (Zen 4).

A load, store or SEL under bits takes one instruction, after one kmovw for all
that use the same bits (x86.c keeps track of what k1 has).  Left: an op and the
SEL after it in one instruction, a cycle less for each step of a sum.

### 256 or 512 bits

With vector_bits = 0, slp_plan estimates both on Zen 4, and takes 512 bits
unless that is above 1.1 of the time with 256 (WIDER in plan.c).  On Golden
Cove it takes 512 without comparing.  The time of what a rule chooses over that
of the better width, measured on the float kernels above and sums of 8, 32 and
128 products, on average (and at worst):

| | 512 unless above 1.1 | 512 if below 0.99 | always 256 | always 512 |
|---|---|---|---|---|
| Zen 4 | 1.004 (1.04) | 1.05 (1.24, b_biquad) | 1.09 (1.35) | 1.02 (1.16, b_fft) |
| Xeon | 1.002 (1.03) | 1.00 (1.00) | 1.38 (1.77) | 1.002 (1.03) |

(1.1 was picked on these kernels.)  On Zen 4 the estimates are the same for
most, as each half of a vector takes a unit for a cycle, but the times are not:
with 512 bits half as many instructions do the work, and more values are in
registers.  Comparing makes slp_plan take twice as long.  Other models with
AVX-512 have no costs for 512 bits, and get 256.

What is left: where most values are in memory the estimates
are too low, by 2 and more.  slp_plan takes up to twice as long as before for
these kernels (0.1 to 0.8 ms on M4).

### An op and its SEL in one

A SEL by bits of what an op gives, which nothing else reads, is one op under a mask
(vmerge, _merge in fold_x86.c): vfmadd231ps z1 {k1}, z3, z4 for a copy, the FMA and a
masked move.  Not so for ops on lanes of 64 bits under a mask for lanes of 32
(vpmuludq, vpaddq), for the max of doubles, which is several ops, and with AVX2,
which has no such masks.  Latencies in a chain, in cycles, for ymm (zmm is alike):

| | op, masked move (Zen 4) | one op | op, masked move (Golden Cove) | one op |
|---|---|---|---|---|
| vaddpd | 4 | 3 | 4 | 3 |
| vmulpd | 4 | 3 | 6.4 | 4 |
| vfmadd231pd | 5 | 4 | 6.4 | 4 |
| vxorps, vpaddd, vpminud | 2 | 1 | 2 | 1 |

A loop does this once, in its rest, so that little is gained: 0 to 0.5 cycles a call
on Zen 4 (medians of 7 rounds, old and new code in turn).  On the Xeon uint32 xor and
the sum of doubles took 1 cycle more for n < 32; but with the same op put in the old
code, and a nop for the 6 bytes saved, nothing is slower and the sum of doubles takes
278 cycles before, 266 after for n = 1000.  So that cycle is due to where the code after
it is placed.

The cost model counts the two as one (_masked in cost.c; 2026-12-25), as often as
_merge makes them so in all random programs and 14 kernels.  For these, with 12 trip
counts expected and 6 targets, 10 of 1008 choices change.  Cycles a call, before and
after, for the n expected in all calls, n within half of it, and n from 1 to twice it:

| | n | same n | near | 1 to 2 n |
|---|---|---|---|---|
| Zen 4, 256, uint32 xor | 5 | 12.2, 8.4 | 14.5, 8.4 | 14.7, 10.2 |
| Zen 4, 512, double sum | 8 | 9.7, 10.3 | 10.9, 11.6 | 11.0, 11.6 |
| Zen 4, 512, double sum | 12 | 11.1, 11.7 | 11.8, 12.3 | 12.2, 12.6 |
| Zen 4, 512, double sum | 15 | 11.4, 12.0 | 12.5, 12.8 | 13.5, 13.7 |
| Zen 4, 512, float dot | 100 | 28.3, 27.6 | 27.9, 28.0 | 27.8, 27.7 |
| Xeon, 512, double sum | 15 | 10.3, 13.0 | 13.2, 15.1 | 13.4, 14.5 |
| Xeon, 512, uint32 xor | 100 | 16.5, 16.0 | 24.4, 26.6 | 18.6, 20.0 |
| Xeon, 512, float dot | not said | 20.0, 20.0 | 24.2, 23.4 | 19.7, 19.4 |

(On the Xeon 5% of the times of code that is the same differ by 14% or more.)  The sums of
doubles are close calls: the larger W is estimated at 5% more, which MORE in compiler.c
allows.  The estimates are not nearer to the times on the whole: these are 1.4 to 1.7
times as long, and spread about that as much as before.

### Short loops, and the call

A scalar loop of n iterations that jumps are what limits takes n cycles on top of what a
call of an empty function takes: 8 + n on Zen 4 (for n = 3 to 24, exactly), 2 + n on the
M4, and on the Xeon about 7 + n, or 2 + 2 n where the body is more than 8 (see below).
Vectors for n <= 8 take 9 to 10 cycles on Zen 4 and 8 to 10 on the Xeon in all: their work
is done while the call is.  So the cost model has a call as that many jumps, on top of
those of loops but not of the units (_slp_call_cost), to choose between scalars and
vectors.  Between vectors and for the rests the call is left out: with it all W that are
done by then are the same, and the largest was taken, up to 20% slower on Zen 4.

MIN and MAX of floats that are no NaNs, where the sign of 0 does not matter, are one
vminpd, not three or four instructions, and are counted so (minmax of the machine): 2
cycles in the units of adds on Zen 4, and 4 in those of multiplies on Golden Cove.  This
alone made what is chosen for six kernels of them slower (by 4% and 8% on the average of
those that changed, on Zen 4 with 256 and the Xeon with 512 bits), as scalars were taken
for n <= 5.

Both together, on 16 kernels, each with 15 trip counts expected (2 to 400, or none), n that
in all calls, within half of it, and 1 to twice it (2026-12-25):

| | changed | mean of those | from scalars |
|---|---|---|---|
| Zen 4, 256 | 34 of 240 | -10% | 21, -14% |
| Zen 4, 512 | 37 of 240 | -15% | 27, -15% |
| Xeon, 512 | 41 of 240 | -37% | 31, -40% |
| Xeon, 256 | 42 of 240 | -26% | 22, -38% |

E.g. nmod32 add for n = 5 on the Xeon: 17 cycles before, 8 after, and 29 and 9 if n varies.
Slower are the max of doubles on the Xeon with 256 bits (n = 6 to 31, by 12 to 32%), and
axpy for n = 2 to 5 if each call updates the same array: what a masked store has written is
then loaded by the next call before it is in the cache, which takes 24 to 37 cycles.  With
an array for each call the vectors take 9 (doubles), as long as scalars or less.

### Loops of unknown length

If slp_loop_expect says nothing, 64 iterations were assumed, and a dot of 16 terms could
take 1.6 times as long as by scalars.  Now such a loop gets code for every n (2026-12-27):
as it was for n < T, for the T from which on vectors are estimated to gain (_least in
compiler.c); pieces of one register from there on; and for sums, which add up lanes at the
end, those of 2 or 4 registers only from n = 8 W on.  W is chosen for 512 iterations.
Cycles a term by p-bench, before and after:

| | n | Zen 4 | after | without AVX-512 | after | Xeon | after | without AVX-512 | after |
|---|---|---|---|---|---|---|---|---|---|
| zdot50_v | 16 | 3.45 | 1.48 | 3.38 | 2.52 | 1.69 | 2.00 | 3.89 | 1.94 |
| | 256 | 0.59 | 0.62 | 1.10 | 1.08 | 0.46 | 0.48 | 1.25 | 1.28 |
| zdot62_v | 16 | 4.90 | 2.74 | 3.10 | 3.28 | 2.50 | 2.60 | 2.50 | 2.50 |
| | 256 | 1.42 | 1.37 | 2.28 | 1.59 | 1.58 | 1.45 | 1.58 | 1.59 |
| zdot64_v | 16 | 5.12 | 3.04 | 2.89 | 3.27 | 2.41 | 2.56 | 2.40 | 2.44 |
| | 256 | 1.46 | 1.45 | 2.20 | 1.59 | 1.57 | 1.49 | 1.57 | 1.57 |

Sums of one array without AVX-512 were left to scalars, as each was thought to wait for the
carry out of the one before, by a compare; only the count of carries does.  Since 2026-12-27:

| n = 256 | Zen 4 | after | Xeon | after |
|---|---|---|---|---|
| zsum50_v | 1.21 | 0.69 | 1.11 | 0.72 |
| zsum62_v | 1.21 | 0.68 | 1.11 | 0.72 |
| zsum64_v | 1.20 | 0.75 | 1.11 | 0.81 |

(For n = 16 they take 1.0 for 1.6 mod n of 50 bits, and up to 8% longer than before of 62
and 64.)  Dots mod n of 60 bits or more are rightly left to scalars on the Xeon then:
4 lanes, when forced, were slower for n = 1000.

On the M4 these change by 4% at most.  Loops of which something is said, and batches, are
as before.  To compile a loop of unknown length takes 1.1 to 2.1 times as long.

### Reading instructions, and which W for short loops

Why some scalar loops take 2 cycles an iteration on the Xeon: instructions come from the
uop cache at most 8 at once (9 on Zen 4), and none after a jump together with those before
it.  A loop of k instructions (dec and jne are one) takes the larger of k / 6 and k / 8
(k / 9) rounded up: 1 cycle for 6, 1.33 for 8, 2 for 9 to 12, 3 for 17.  x[i] = min(max(a[i],
b[i]), b[i]) is 9, as three are lea for the pointers, so 2 cycles, and 1.5 on Zen 4.

This was tried in the cost model (2026-12-25), with the lea, with the copies made by
unrolling sharing them, and with what entering between copies takes (6 cycles on Zen 4, 3
on the Xeon).  The estimates of simple scalar loops became better, but not what is chosen,
so it was left out.  Without the unrolling the estimates are much worse: most scalar loops
are unrolled, and then do not see this.

What did cost time was W for loops of fewer iterations than W: all W are estimated to take
the same, and the largest was taken, as it may be up to 5% slower (MORE in compiler.c).  Now
it may only if a loop is expected to run W times.  Kernels, trip counts and n as above:

| | changed | mean of those | worst |
|---|---|---|---|
| Zen 4, 256 | 0 of 240 | | |
| Zen 4, 512 | 25 of 240 | -8% | +1% |
| Xeon, 512 | 62 of 240 | -14% | +10% |
| Xeon, 256 | 26 of 240 | -17% | 0% |

E.g. the max of doubles for n = 3 on the Xeon takes 8 cycles, not 10, and 9 not 21 if n
varies.  +10% is a float dot for n about 31.  Against the best of W = 1, 2 and 4 registers,
both ways to do the rests, and scalars, what is chosen for all kernels is slower by 2% on
Zen 4, and by 4% (512 bits) and 6% (256) on the Xeon; it was 8% there.

### Alignment

The code of a kernel starts where a page does (_slp_code_set), so that what is where
is known when it is made.  By how many bytes the code is moved, or what is in it
before, changes the times by several percent, for single kernels and n by 10 to 40%.
Of what can be aligned with nops, for 9 loops (as in the table of "The rest of a
loop"), scalar and as chosen, for n = 1, 7, 15, 31, 100, 1000 and four ranges of n at
random, the geometric mean of the times against those with nothing aligned
(2026-12-24):

| | Zen 4, 256 | scalar | Xeon, 512 | scalar |
|---|---|---|---|---|
| tops of loops, to 32 | -0.3% | -0.5% | -0.4% | -0.7% |
| tops of loops, to 64 | +1.4% | -1.4% | +0.1% | -2.8% |
| what only jumps reach, to 32 | -0.1% | -0.9% | -3.3% | -0.7% |
| what only jumps reach, to 64 | -1.2% | -1.6% | -3.2% | -3.6% |
| both, to 64 | -0.4% | -1.4% | -3.5% | -3.5% |

(All labels, to 64: scalar code took 11% longer on Zen 4, 20% on the Xeon, by the nops
run on the way.)  So what only jumps reach, as the exit of a loop after the jump over
it, is at a multiple of 64 (JOIN_ALIGN in x86.c): its nops are never run.  Most is
gained for few iterations, on the Xeon 4 to 7% for n < 32.  Timed again, before and
after in turn: -3.6% on Zen 4, -3.7% on the Xeon, as chosen, -2.5% and -3.5% for scalars
(-0.5% and -2.0% on Zen 4 with 512 bits).  The nmod32 add on the Xeon for n = 1 took 12.0
cycles, now 8.2; the sum of doubles for n = 15 11.5, now 9.0.  Single times still get
worse, on the Xeon the nmod32 sum for n from 1 to 15 at random by 15%, and the sum of
doubles for n = 100 by 17%; the worst seen in the first timings was +41%, on Zen 4 with
512 bits, for n from 1 to 15 at random.
On 63 kernels and sizes of p-bench, most with one loop and n from 16 on, the mean did
not change (by 0.3% at most), nor did any get worse by more than 2% or so.  The code
of the 9 loops gets 100 bytes longer (of 500), and 45 (of 300) for scalars.  Not tried
on arm64.

Is less than 64 enough?  With all that only jumps reach at one offset from a multiple
of 64, against offset 0, for the same n <= 31 in all calls (9 loops, each with the
entry at 4 offsets; standard errors of 1 to 4%, and 0 against itself differs by up to
1.3%; 2026-12-25):

| | 8 | 16 | 24 | 32 | 40 | 48 | 56 | not aligned |
|---|---|---|---|---|---|---|---|---|
| Zen 4, 256 | -0.1% | 1.3% | 3.2% | 4.3% | 4.1% | 4.3% | 4.1% | 2.4% |
| Zen 4, scalar | -1.0% | 1.6% | 3.1% | 4.0% | 3.8% | 3.2% | 3.4% | 1.8% |
| Xeon, 512 | 0.6% | 4.9% | 1.6% | 3.6% | 6.0% | 9.1% | 6.7% | 7.2% |
| Xeon, scalar | 0.7% | 4.2% | 8.7% | 8.3% | 7.3% | 6.5% | 5.6% | 6.5% |

So it is not: a multiple of 32 is at offset 32 half of the time.  The first 8 bytes of
the 64 are as good as 0.  For n >= 100 all are within 3%.  Of a jump alone to a few
ops, on Zen 4 it takes a cycle more once they reach into one more line of 64 bytes, so
that what counts seems to be how much of the target is in its first line.

Short branches (2 bytes for 5 or 6, where the label is near) were tried and dropped:
the times of the 9 loops change by -0.3% (Zen 4), -0.2% (Xeon) and 0.8% (Zen 4 with 512
bits), within what moving code does.  The code gets 6% shorter on Zen 4 (720 to 677
bytes with the boxed entry), but 1% on the Xeon (700 to 693), and not at all for
scalars: the nops to the next multiple of 64 take up most of what is saved.

Nops only where the target does not fit in what is left of its line (up to its first
branch or label, or its first 48 bytes if that is longer) give back part of the gain.
Against nops always, with short branches, for the same n <= 31 in all calls (standard
errors in parentheses; 2026-12-25), and bytes of code without the boxed entry:

| | never | first 48 bytes fit | all fits | always |
|---|---|---|---|---|
| Zen 4, 256 | 3.2% (0.6), 500 | 1.1% (0.3), 538 | 1.2% (0.3), 544 | 0, 615 |
| Zen 4, scalar | 3.6% (1.0), 290 | 0.2% (0.3), 311 | 0.3% (0.3), 330 | 0, 353 |
| Xeon, 512 | 4.9% (2.0), 485 | 2.6% (1.3), 525 | 2.1% (1.4), 553 | 0, 600 |
| Xeon, scalar | 6.6% (2.3), 289 | 2.5% (0.4), 311 | 2.7% (0.5), 329 | 0, 352 |

So the nops are always put in.

### Quirks of single instructions

What a processor does unlike others with one instruction is a flag of its model
(SLP_TUNE_... in jit.h, the table in target.c), which the pass concerned asks for
in place of the model.  Measured on Zen 4 (ifma) and Golden Cove (odefix),
2026-12-24, in cycles, each followed by four additions that wait for it:

| | Zen 4 | Golden Cove |
|---|---|---|
| vpternlogd r, r, r, 255 (all ones) | 13 | 15.5 |
| the same after vpxor r, r, r | 4 | 2.5 |
| vpmovm2d r, k1 | 4 | 15 |

So these wait for the old value of r, though they do not depend on it, and calls
or iterations that need not wait for each other then did: on the Xeon a float dot
of n = 1000 in 512 bits took 312 cycles, and 204 with the vpxor.  None of
vpermpd, vpermilps, valignq, vpmulld, vpmuludq, vmovshdup, vscalefps, vrndscaleps,
vprolvd, vextractf64x4, popcnt, lzcnt, tzcnt, rorx, shlx and mulx did so on either.

On Golden Cove a 64-bit add, sub, inc, dec or lea of a constant from -1024 to 1023
costs nothing before an addition, xor or product, but it and a shift of what it
gives (as the count or the value; shlx, shrx, sarx, shl, rorx, bts, bzhi) take 3
cycles, not 2.  A 32-bit one does not, nor does a larger constant.  So it is made one
of 32 bits where only shifts read it, and only its low 32 bits
(SLP_TUNE_SHIFT_OF_ADD, _shift_of_add in fold_x86.c).  Cycles per iteration on the
Xeon, each iteration waiting for the last: x >> (k + 1) 8.0 before, 7.0 now; the
double 2^k as (k + 1023) << 52 9.0 before, 8.0 now.  On Zen 4 the width makes no
difference.  exp gains nothing, as 2^k is made beside a longer polynomial.  Where
something else reads the sum too it is left (a mov between would also do, for one
more instruction).

mulx, adcx and adox: a mov rdx, rdx before the mulxs of a row makes some products
faster, as if a second mulx by the same rdx were slow.  It is no property of rdx.
In rows with the sum in registers (medians over 8 offsets of the code), 4 x 4
limbs on Zen 4 took 25.8 cycles, 24.1 with a mov of any register to itself before
each mulx but the first, and 25.6 with a nop there; 8 x 8 did not change.  On
Golden Cove 8 x 8 took 90.6, and 85 with one such mov after the first mulx, or with
a nop; but 96 with mov rdi, rdi before each.  So it depends on the kernel and the
place, probably by how instructions are grouped or spread over the units (not
shown), and is no flag.  Whether our kernels meet it has not been checked; the
code we make probably avoids it now.  To try when a product is slower than its
bounds: such a mov or a nop, always with both as controls.

## Plan

Kernels to add to p-bench first, each with its bounds: one or two from
every domain that is expressible now, picked where C compilers are known
to lose or where strict IEEE matters.

1. (Done.) Floats in p-bench's C emitter (emit_c.h), then: dot, Horner
   and Estrin (strict and relaxed), Dot2 and compensated Horner,
   double-double mul, a 16-point complex FFT codelet, orient2d.
2. (Done, against blst.) Montgomery multiplication of 4 and 6 limbs, and
   the 2^255 - 19 field mul, against fiat-crypto's C and blst/OpenSSL asm;
   Poly1305 blocks.  Not yet as references: fiat-crypto, which has no
   code for BLS12-381's fields ready (its generator would make it), and
   OpenSSL, which exports neither its x25519 field product nor its
   Poly1305 blocks (they would be taken from its source).
3. (Done, against FLINT.) nmod: Shoup scalar times vector,
   delayed-reduction dot, a lazy NTT butterfly loop, Goldilocks mul,
   n_powmod (latency), and programs over Z/nZ; sd_fft butterflies,
   which rounding now allows, are still to do.
4. (Done, against GMP and FLINT.) divrem_1 by a preinverse, divexact_1,
   submul_1, addmul_2, lshift.
5. (Done, against blst and FLINT.) Extensions: F_p^2 and F_p^12 mul over
   BLS12-381, point doubling, fq_nmod mul of degree 4 and 8, 4x4 matrix
   products over Z/p and doubles.
6. (Done, against plain C.) Integers: ChaCha20 and SHA-256 over limbs of
   32 bits, SipHash, xoshiro256**, PCG64, Keccak-f, a 16-element sorting
   network, division by a constant.
7. (Done.) Batches: see "Batch kernels in p-bench".
8. (Done, against blst, FLINT and a program by hand.) Programs over Z/nZ with n of several limbs, and with functions: see
   "Kernels over n of several limbs, and with functions, in p-bench".

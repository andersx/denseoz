# DenseOz

Fast double-precision linear algebra on GPUs with slow native FP64, such as GeForce cards.

NVIDIA's cuBLAS can emulate FP64 matrix products on the tensor cores (the Ozaki scheme). On an
RTX 5070 Ti that makes `dgemm` about 15 times faster than native FP64, with equal or better accuracy.
But most other routines gain little or nothing from it. DenseOz rebuilds them from emulated matrix
products:

| Function | Replaces | Computes |
|---|---|---|
| `DsymmOz` | `cublasDsymm` | symmetric matrix times matrix |
| `Dsyr2kOz` | `cublasDsyr2k` | symmetric rank-2k update |
| `DtrmmOz` | `cublasDtrmm` | triangular matrix times matrix |
| `DpotrfOz` | `cusolverDnXpotrf` | Cholesky factorization |
| `DpotrsOz` | `cusolverDnXpotrs` | solve from a Cholesky factor |
| `DtrtriOz` | `cusolverDnXtrtri` | triangular inverse |
| `DpotriOz` | `cusolverDnDpotri` | inverse from a Cholesky factor |

## Speed

TFLOPS on an RTX 5070 Ti (driver 620, cuBLAS 13.11). "NVIDIA emulated" is the stock routine with
cuBLAS/cuSOLVER's own FP64 emulation switched on. The products and the solve use 4096 right-hand
sides (or k = 4096).

<!-- table: python3 bench/table.py -->
| Function | n | Native | NVIDIA emulated | DenseOz automatic | DenseOz 55 bits |
|---|---|---|---|---|---|
| `DsymmOz` | 4,096 | 0.63 | 0.65 | 8.1 | 13.9 |
| `DsymmOz` | 16,384 | 0.66 | 0.66 | 8.0 | 13.7 |
| `DsymmOz` | 24,576 | 0.65 | 0.66 | 8.6 | 15.0 |
| `Dsyr2kOz` | 4,096 | 0.74 | 0.74 | 8.8 | 14.0 |
| `Dsyr2kOz` | 16,384 | 0.75 | 0.76 | 9.0 | 14.3 |
| `Dsyr2kOz` | 24,576 | 0.75 | 2.0 | 9.3 | 15.2 |
| `DtrmmOz` | 4,096 | 0.60 | 0.65 | 3.8 | 6.8 |
| `DtrmmOz` | 16,384 | 0.65 | 0.66 | 6.3 | 10.9 |
| `DtrmmOz` | 24,576 | 0.66 | 0.67 | 7.3 | 12.9 |
| `DpotrfOz` | 4,096 | 0.61 | 0.61 | 0.92 | 1.1 |
| `DpotrfOz` | 16,384 | 0.66 | 1.6 | 4.5 | 6.4 |
| `DpotrfOz` | 24,576 | 0.65 | 2.2 | 6.1 | 9.1 |
| `DpotrsOz` | 4,096 | 0.58 | 1.4 | 3.0 | 4.8 |
| `DpotrsOz` | 16,384 | 0.64 | 3.8 | 5.6 | 9.4 |
| `DpotrsOz` | 24,576 | 0.65 | 1.2 | 6.9 | 11.4 |
| `DtrtriOz` | 4,096 | 0.41 | 0.34 | 1.0 | 1.4 |
| `DtrtriOz` | 16,384 | 0.58 | 0.96 | 4.2 | 6.7 |
| `DtrtriOz` | 24,576 | 0.61 | 1.1 | 5.4 | 8.8 |
| `DpotriOz` | 4,096 | 0.47 | 0.52 | 1.4 | 2.2 |
| `DpotriOz` | 16,384 | 0.61 | 1.2 | 4.8 | 8.0 |
| `DpotriOz` | 24,576 | 0.62 | 1.4 | 5.9 | 10.0 |
<!-- end -->

Made with `bench/run_bench.sh`; all timings, memory use and errors, also for 63 bits, are in
[bench/results.csv](bench/results.csv).

Extra memory: the emulation needs a workspace of 1 GiB up to n = 16384 and 2 GiB above, plus
0.1-0.5 GB of scratch. Inverses are computed in place.

For small problems the native routines are faster, and DenseOz calls them instead: for example
Cholesky below n = 3072, and products with fewer than about 100 right-hand sides.

## Precision

- **Automatic (default):** cuBLAS picks the number of bits for every product from the data. Errors
  are similar to or smaller than those of native FP64, also for badly scaled matrices.
- **Fixed, e.g. 55 bits:** faster, but only accurate for well-scaled data. The bits are relative to the
  largest element of each row and column, so small elements lose digits. On well-scaled test matrices
  the largest componentwise errors were around 1e-14, but 1e-12 for `DpotriOz`, against 1e-15 for
  native FP64. On matrices scaled over 8 orders of magnitude they rose to about 1e-6. Check on your
  own data first.

## C and C++

```c
#include <denseoz.h>

denseozHandle_t h;
denseozCreate(&h);
int info;
DpotrfOz(h, CUBLAS_FILL_MODE_LOWER, n, A, lda, &info, NULL);         // A = L * L^T
DpotrsOz(h, CUBLAS_FILL_MODE_LOWER, n, nrhs, A, lda, B, ldb, NULL);  // solve A * X = B

denseozOpts_t opts;                                                  // optional settings
denseozOptsDefault(&opts);
opts.mantissa_bits = 55;
DsymmOz(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, m, n, &alpha, A, lda, B, ldb, &beta, C, ldc, &opts);
denseozDestroy(h);
```

The arguments follow cuBLAS: column-major device matrices, scalars and `info` on the host. Only the
triangle you name is read or written. Calls return when the GPU is done. The handle keeps its
workspace between calls; `denseozReleaseCache` frees it. See [denseoz.h](include/denseoz.h).

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build
./run_tests.sh          # about 1.5 minutes; "./run_tests.sh quick" takes seconds
```

## Python (PyTorch)

```python
import torch, denseoz as oz

oz.dpotrf_oz(A)                              # in place, lower triangle
X = oz.dpotrs_oz(A, B)                       # solves in place in B
C = oz.dsymm_oz(S, B)                        # S @ B, using only the lower triangle of S
oz.set_mantissa_bits(55)                     # for all later calls, or mantissa_bits=55 per call
```

Tensors are ordinary row-major `float64` CUDA tensors; transposes and sub-matrix views also work.
PyTorch must be built for CUDA 13.4 or later, because it brings its own cuBLAS:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu135
pip install .
pytest python_tests
```

## Requirements and limits

- CUDA 13.4 or later (cuBLAS 13.7). Older versions give an error rather than run slowly.
- Double precision, real matrices only.
- Tested on one card only, an RTX 5070 Ti. GPUs with fast native FP64 will gain much less, if anything.

## Quirks of cuSOLVER 13.11 that DenseOz works around

- `potrf` with the lower triangle reports a failure at every 64th row one position late. If the last
  pivot of such a matrix fails, it reports success and leaves a NaN in the factor.
- `trtri` for a unit triangle overwrites the diagonal.

## Origin

The engine comes from [cuRFP](https://github.com/andersx/curfp), which has the same routines for
matrices in RFP (packed) format. The Cholesky algorithm follows OSLA
([doi:10.1109/TPDS.2026.3692274](https://doi.org/10.1109/TPDS.2026.3692274)). MIT license.

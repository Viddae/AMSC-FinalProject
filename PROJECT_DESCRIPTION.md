# Project Description and Review Notes

## High-level overview
This project implements and benchmarks iterative Krylov solvers for linear systems in both shared-memory (OpenMP) and distributed-memory (MPI) settings. It covers dense and sparse matrices, includes a parallel matrix abstraction for MPI, and adds a sparse approximate inverse (SPAI) preconditioner to improve convergence on large sparse systems. The codebase targets HPC usage and includes example drivers and test scripts for local and cluster execution.

The main algorithms included are:
- Conjugate Gradient (CG) for SPD systems.
- BiCGSTAB and restarted GMRES(m) for general (non-symmetric) systems.
- A parallel SPAI preconditioner to reduce iteration counts on sparse problems.

## Repository structure
- `include/`: Core library headers (solvers, matrix abstractions, MPI utilities, preconditioner).
- `src/`: Driver programs and build system.
- `data/`: Matrix Market test matrices (`nos3.mtx` for SPD, `cavity01.mtx` for non-SPD).
- `*.pdf`: Background material on iterative methods and preconditioning.

### Key headers
- `include/Matrix.hpp`: Dense matrix class with OpenMP-enabled mat-vec.
- `include/PMatrix.hpp`: MPI-enabled dense matrix wrapper with parallel mat-vec.
- `include/PMatrixSparse.hpp`: MPI row-partitioned sparse matrix wrapper (Eigen backend).
- `include/cg.hpp`, `include/cg_parallel.hpp`: CG solver (serial and MPI-friendly variants).
- `include/bicgstab.hpp`, `include/bicgstab_parallel.hpp`: BiCGSTAB solver (serial and MPI-friendly variants).
- `include/gmres.hpp`, `include/gmres_parallel.hpp`, `include/gmres_util.hpp`: Restarted GMRES(m) and utilities.
- `include/ParallelPreconditioner.hpp`: Parallel SPAI preconditioner that constructs and replicates the approximate inverse.
- `include/MM_readers.hpp`: Matrix Market reading utilities (note: similar code exists in drivers).

### Main drivers (`src/`)
- `src/main_cg_dense.cpp`: Dense CG with OpenMP mat-vec; reports residual, error, runtime.
- `src/main_matrix.cpp`: Dense matrix test (fill + mat-vec).
- `src/main_cg_pmatrix.cpp`: MPI dense CG using `PMatrix`.
- `src/main_cg_pmatrix_sparse.cpp`: Sparse CG/PCG with `PMatrixSparse` on Matrix Market input.
- `src/main_iterative_dense.cpp`: Dense CG vs BiCGSTAB vs GMRES(m) comparison.
- `src/main_iterative_pmatrix.cpp`: MPI dense comparison of CG/BiCGSTAB/GMRES(m).
- `src/main_iterative_pmatrix_sparse.cpp`: MPI sparse comparison of CG/BiCGSTAB/GMRES(m).
- `src/main_iterative_pmatrix_sparse_merged.cpp`: MPI sparse comparison with and without SPAI.
- `src/Makefile`: Build scripts for all executables.

## Build and run
From the project root:

```bash
cd src
make
```

This builds all drivers listed above. Typical runs use `mpirun` for MPI programs and `OMP_NUM_THREADS` for OpenMP threads.

## Data and inputs
- `data/nos3.mtx`: Sparse SPD matrix.
- `data/cavity01.mtx`: Sparse non-SPD matrix.

Matrix Market input is read on rank 0, broadcast to all ranks, then used to create the distributed `PMatrixSparse` representation.

## Notable design choices
- **Eigen backend:** Sparse and dense vectors/matrices for solver kernels.
- **MPI row partitioning:** `PMatrixSparse` splits rows across ranks and uses `MPI_Allgatherv` to assemble global results.
- **Replicated preconditioner:** SPAI builds a sparse approximate inverse and replicates it on all ranks for simplicity.
- **Driver-oriented validation:** Most correctness checks are in main programs (residuals, iteration counts, error vs. known solution).

## Potential coding errors and flaws
These are issues that may not break all runs but can cause instability, incorrect results, or scalability bottlenecks:

1) **Breakdown safeguards are incomplete in Krylov solvers.**
   - `include/cg.hpp`, `include/cg_parallel.hpp`: no check for `p.dot(q) == 0` (division in `alpha`), nor for `rho == 0` in preconditioned CG.
   - `include/bicgstab.hpp`: `alpha = rho_1 / dot(rtilde, v)` and `omega = dot(t, s) / dot(t, t)` lack zero checks. A zero denominator will produce NaNs and silent failure.
   - `include/gmres.hpp`: uses `H(i+1, i)` to normalize `v[i+1]` without checking for zero (Arnoldi breakdown). Also `beta` can be zero after a restart, leading to `v[0] = r / beta`.

2) **Error computation can divide by zero.**
   - `include/cg.hpp`, `include/cg_parallel.hpp`: error is computed as `||x - x_exact|| / ||x_exact||`. If `x_exact` is the zero vector, this is undefined.

3) **Preconditioner representation may be too memory-intensive.**
   - `include/ParallelPreconditioner.hpp`: the SPAI matrix `M_` is fully replicated on all ranks after construction. This is easy to use but can be prohibitively large for realistic sparse systems.

4) **Matrix distribution requires full matrix on every rank.**
   - `src/main_cg_pmatrix_sparse.cpp` and `src/main_iterative_pmatrix_sparse.cpp` broadcast all triplets to all ranks and build a full `Eigen::SparseMatrix` on each rank before extracting local rows. This simplifies setup but scales poorly in memory and startup time.

5) **`PMatrixSparse::setup` does not clear state for reuse.**
   - `include/PMatrixSparse.hpp`: `localTriplets` is not cleared at the beginning of `setup`. Reusing the same object for multiple matrices would append stale triplets.

6) **Duplicated Matrix Market readers.**
   - `src/main_cg_pmatrix_sparse.cpp` and `src/main_iterative_pmatrix_sparse.cpp` implement almost the same reader. This increases maintenance risk and makes bug fixes harder to propagate.

## Suggested improvements
- Guard error computation when `||x_exact|| == 0` (report absolute error or skip).
- Factor Matrix Market parsing into a single reusable utility (e.g., in `include/MM_readers.hpp`) and use it in all drivers.
- Avoid full matrix replication for large sparse problems by distributing triplets or reading per-rank partitions directly.
- Consider a distributed preconditioner application (apply `M` in parts) instead of replicating `M_` on all ranks.
- Clear internal buffers like `localTriplets` in `PMatrixSparse::setup` to make the class reusable.


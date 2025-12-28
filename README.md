# MatVet-CG
Matrix vector and conjugate gradient

## Files

- **cg.hpp** – Template implementation of the Conjugate Gradient (CG) method.
- **cg_parallel.hpp** – Parallel template implementation of the Conjugate Gradient (CG) method.
- **Matrix.hpp** – Dense matrix class (`apsc::LinearAlgebra::Matrix`) from the professor’s examples, with OpenMP-ready matrix–vector product.
- **PMatrix.hpp** – Class template that represents a full parallel matrix and is able to perform matrix-vector multiplication in parallel in an MPI environment. This header include other header files: `Matrix.hpp`, `mpi_utils.hpp` and `partitioner.hpp`.
- **PMatrixSparse.hpp** – Parallel sparse matrix wrapper based on `Eigen::SparseMatrix<double, RowMajor>`; it provides a PMatrix-like interface and parallel matrix–vector product using MPI.
- **ParallelPreconditioner.hpp** – Computes a sparse approximate inverse of a `Eigen::SparseMatrix<double, RowMajor>` A using the SPAI Algorithm, and saves it in all the MPI ranks.
- **src/main_cg_dense.cpp** – Solves a random SPD system `Ax = b` with CG using the dense `Matrix` and an identity preconditioner, and prints residual, relative error and elapsed time. Before launching the executable, set the environment variable `OMP_NUM_THREADS` to the desired number of threads for the computation.
- **src/main_matrix.cpp** – Simple test for `Matrix.hpp` (`fillRandom()` and matrix–vector product).
- **src/main_cg_pmatrix.cpp** – Solves a random SPD system `Ax = b` with CG using the class `PMatrix` and an identity preconditioner, and prints residual, relative error and elapsed time. To calculate the vector `b` we used again the class `PMatrix` able to perform the mat-vect multiplication in parallel with MPI.
- **src/main_cg_pmatrix_sparse.cpp** – Solves an SPD system `Ax = b` with CG using `PMatrixSparse` (based on `Eigen::SparseMatrix`) as the parallel matrix; the matrix is read from the Matrix Market file `data/nos3.mtx` and the test uses `x* = 1` and `b = A x*`.
- **data/nos3.mtx** – Sparse SPD matrix in Matrix Market format used as test matrix for the sparse parallel example.
- **src/Makefile** – Builds the examples using `g++`, `mpic++`, C++17, OpenMP (`-fopenmp`) and Eigen.

## Project overview

The project is organised according to the three objectives (hands-on) of the assignment:

- **Hands-on 1 – Dense CG with OpenMP**

  Uses the full dense matrix class and OpenMP for the matrix–vector product.

  Files:
  - `cg.hpp`
  - `Matrix.hpp`
  - `src/main_cg_dense.cpp`
  - `src/main_matrix.cpp`

- **Hands-on 2 – Parallel dense CG with PMatrix (MPI + OpenMP)**

  Extends the dense CG implementation to a distributed-memory setting with MPI using `PMatrix`.

  Files:
  - `PMatrix.hpp`
  - `src/main_cg_pmatrix.cpp`

- **Hands-on 3 – Parallel sparse CG with PMatrixSparse (MPI + Eigen)**

  Reimplements the parallel matrix using a sparse Eigen matrix and tests the CG solver on a real SPD matrix from Matrix Market using Identity Preconditioner.
  Can download other matrices from Matrix Market using, from the project root, the commands:

  ```bash
  cd data
  wget <direct-download-link>
  gunzip <matrix-name.mtx.gz>
  ```


  Files:
  - `PMatrixSparse.hpp`
  - `data/nos3.mtx`
  - `src/main_cg_pmatrix_sparse.cpp`

- **Exam Project – Parallel sparse CG with PMatrixSparse and Parallel Preconditioner (MPI + Eigen)**

Computes a sparse aproximate inverse preconditioner and tests parallel CG solver on a real SPD matrix from Matrix Market. For the report of the project, with a in-depth description, view this link `.......`. 

  Files:
  - `PMatrixSparse.hpp`
  - `ParallelPreconditioner.hpp`
  - `cg_parallel.hpp`
  - `data/nos3.mtx`
  - `src/main_cg_pmatrix_sparse.cpp`


The `src/Makefile` is shared by all hands-on and compiles every executable.

## Testing environment
All tests were executed on a local machine equipped with **4 CPU**

## Build

From the project root:

```bash
cd src
make
 ```

This creates four executables:

- `main_cg_dense`
- `main_matrix`
- `main_cg_pmatrix`
- `main_cg_pmatrix_sparse`

### Conjugate Gradient OpenMP dense test (4 Threads)
```bash
export OMP_NUM_THREADS=4
./main_cg_dense
 ```

### Matrix example
```bash
./main_matrix
 ```

### Conjugate Gradient MPI + OpenMP dense test (4 Processes + 1 Thread)
```bash
export OMP_NUM_THREADS=1
mpirun -np 4 ./main_cg_pmatrix
 ```

### Conjugate Gradient MPI + Eigen sparse test (4 Processes + nos3.mtx)
```bash
mpirun -np 4 ./main_cg_pmatrix_sparse nos3.mtx
 ```

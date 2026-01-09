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
- **src/main_cg_pmatrix_sparse.cpp** – Solves an SPD system `Ax = b` with CG and PCG using `PMatrixSparse` (based on `Eigen::SparseMatrix`) as the parallel matrix; the matrix is read from the Matrix Market file `data/nos3.mtx` and the test uses `x* = 1` and `b = A x*`.
- **data/nos3.mtx** – Sparse SPD matrix in Matrix Market format used as test matrix for the sparse parallel example.
- **src/Makefile** – Builds the examples using `g++`, `mpic++`, C++17, OpenMP (`-fopenmp`) and Eigen.

## Hands-on overview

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

  Reimplements the parallel matrix using a sparse Eigen matrix and tests the CG solver on a real SPD matrix from Matrix Market.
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

The `src/Makefile` is shared by all hands-on and compiles every executable.


## Point 2: Parallel sparse CG with PMatrixSparse and Parallel Preconditioner (MPI + Eigen)

Computes a sparse aproximate inverse parallel preconditioner and solve, using CG and a symmetric matrix from Matrix Market, the preconditioned system in MPI environment. 
Can download other matrices from Matrix Market using, from the project root, the commands:

  ```bash
  cd data
  wget <direct-download-link>
  gunzip <matrix-name.mtx.gz>
  ```
The project is structured into:

### Computing the SPAI preconditioner
The Sparse Approximate Inverse algorithm has been implemented in the `ParallelSPAI` class. 

File:
   - `ParallelPreconditioner.hpp`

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

### Point 2

The repository can be copied into the cluster with, on local PC:

```bash
scp -r AMSC-FinalProject username@....:/work/username/
 ```

and for update it the following command is used on local PC:

```bash
rsync -av --delete AMSC-FinalProject/\username@....:work/username/AMSC-FinalProject/
 ```

### Test 2.1 and Test 2.2 Preconditioned and unpreconditioned Conjugate Gradient MPI + Eigen sparse test 

- **Local machine (4 Processes + nos3.mtx)**

```bash
mpirun -np 4 ./main_cg_pmatrix_sparse nos3.mtx
 ```

- **HPC cluster (8 Processes + nos3.mtx)**

In `username@login`

```bash
. /etc/profile.d/pbs.sh
qsub -I -q cpu -l select=1:ncpus=8:mpiprocs=8
 ```

In `username@cpuXX`

```bash
cd /work/$(whoami)/AMSC-FinalProject/src
make
mpirun -np 8 ./main_cg_pmatrix_sparse nos3.mtx
 ```

Both configurations, CG and PCG, reach similar final residuals and relative errors. The use of preconditioning leads to a clear reduction in the number of iterations required for convergence. This improvement translates into a lower computational cost.

### Test 2.3 Changing the maximum sparsity pattern 

`max_nnz` in `main_cg_pmatrix_sparse.cpp` is set equal to 10, 20, 30, 40, 60, 80

- **Local machine (4 Processes + nos3.mtx)**

For each different `max_nnz` 

```bash
mpirun -np 4 ./main_cg_pmatrix_sparse nos3.mtx
 ```

- **HPC cluster (8 Processes + nos3.mtx)**

For each different `max_nnz`

In `username@login`

```bash
. /etc/profile.d/pbs.sh
qsub -I -q cpu -l select=1:ncpus=8:mpiprocs=8
 ```

In `username@cpuXX`

```bash
cd /work/$(whoami)/AMSC-FinalProject/src
make
mpirun -np 8 ./main_cg_pmatrix_sparse nos3.mtx
 ```

A very sparse preconditioner is computationally cheap but does not lead to a significant improvement in convergence, whereas an excessively dense preconditioner becomes too expensive to compute. The optimal preconditioner lies between these two extremes.

### Test 2.4 Strong scalability test and SpeedUp

- **HPC cluster (nos3.mtx)**

In `username@login`

```bash
. /etc/profile.d/pbs.sh
qsub -I -q cpu -l select=1:ncpus=28:mpiprocs=28
 ```

In `username@cpuXX`

```bash
cd /work/$(whoami)/AMSC-FinalProject/src
make
mpirun -np 1 ./main_cg_pmatrix_sparse nos3.mtx
mpirun -np 2 ./main_cg_pmatrix_sparse nos3.mtx
mpirun -np 4 ./main_cg_pmatrix_sparse nos3.mtx
mpirun -np 8 ./main_cg_pmatrix_sparse nos3.mtx
mpirun -np 12 ./main_cg_pmatrix_sparse nos3.mtx
mpirun -np 16 ./main_cg_pmatrix_sparse nos3.mtx
mpirun -np 20 ./main_cg_pmatrix_sparse nos3.mtx
mpirun -np 24 ./main_cg_pmatrix_sparse nos3.mtx
mpirun -np 28 ./main_cg_pmatrix_sparse nos3.mtx
 ```

The construction of SPAI exhibits good strong scalability up to a moderate number of MPI processes, while the SpeedUp tends to saturate for larger process counts due to communication and synchronization overheads for a fixed problem size. 

## Cleaning commands

To delete all binary files run, from the project root:

```bash
cd src
make clean
make distclean
 ```

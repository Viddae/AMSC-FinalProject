# MatVet-CG
Parallel Matrix-Vector Multiplication, Linear System and Iterative Solvers

## Files
### include/
  - **cg.hpp** – Template implementation of the Conjugate Gradient (CG) method.
  - **cg_parallel.hpp** – Parallel template implementation of the Conjugate Gradient (CG) method.
  - **bicgstab.hpp** – Template implementation of the BiCGSTAB method.
  - **bicgstab_parallel.hpp** - Parallel template implementation of the BiCGSTAB method.
  - **gmres.hpp** – Template implementation of the GMRES(m) method.
  - **gmres_parallel.hpp** - Parallel template implementation of the GMRES(m) method.
  - **gmres_util.hpp** – Utility functions used by GMRES(m).
  - **Matrix.hpp** – Dense matrix class (`apsc::LinearAlgebra::Matrix`) from the professor’s examples, with OpenMP-ready matrix–vector product.
  - **PMatrix.hpp** – Class template that represents a full parallel matrix and is able to perform matrix-vector multiplication in parallel in an MPI environment. This header include other header files: `Matrix.hpp`, `mpi_utils.hpp` and `partitioner.hpp`.
  - **PMatrixSparse.hpp** – Parallel sparse matrix wrapper based on `Eigen::SparseMatrix<double, RowMajor>`; it provides a PMatrix-like interface and parallel matrix–vector product using MPI.
  - **ParallelPreconditioner.hpp** – Computes a sparse approximate inverse of a `Eigen::SparseMatrix<double, RowMajor>` A using the SPAI Algorithm, and saves it in all the MPI ranks. The tolerance and the max_nnz are set equal to 1e-08 and 40 respectively.  

### src/
  - **main_cg_dense.cpp** – Solves a random SPD system `Ax = b` with CG using the dense `Matrix` and an identity preconditioner, and prints residual, relative error and elapsed time. Before launching the executable, set the environment variable `OMP_NUM_THREADS` to the desired number of threads for the computation.
  - **main_matrix.cpp** – Simple test for `Matrix.hpp` (`fillRandom()` and matrix–vector product).
  - **main_cg_pmatrix.cpp** – Solves a random SPD system `Ax = b` with CG using the class `PMatrix` and an identity preconditioner, and prints residual, relative error and elapsed time. To calculate the vector `b` we used again the class `PMatrix` able to perform the mat-vect multiplication in parallel with MPI.
  - **main_cg_pmatrix_sparse.cpp** – Solves an SPD system `Ax = b` with Preconditioned and unpreconditioned CG using `PMatrixSparse` (based on `Eigen::SparseMatrix`) as the parallel matrix; the matrix is read from the Matrix Market file `data/nos3.mtx` and the test uses `x* = 1` and `b = A x*`.
  - **main_iterative_dense.cpp** – Compares CG, BiCGSTAB and restarted GMRES(m) on the same dense SPD system (same matrix, rhs and initial guess) and reports: flag, iterations, final residual, runtime and relative error.
  - **main_iterative_pmatrix.cpp** – Compares CG, BiCGSTAB and restarted GMRES(m) using the distributed dense matrix `PMatrix` (MPI). Optional runtime parameters: system size `n` and GMRES restart `m`.
  - **main_iterative_pmatrix_sparse_merged.cpp** – Compares, Preconditioned and not Preconditioned, CG, BiCGSTAB and restarted GMRES(m) using the distributed sparse matrix `PMatrixSparse` (MPI + Eigen). The matrix is read from a Matrix Market file (default `nos3.mtx`); optional runtime parameter: GMRES restart `m`.
  - **Makefile** – Compiles every executable using `g++`, `mpic++`, C++17, OpenMP (`-fopenmp`) and Eigen.

  ### data/
  - **nos3.mtx** – Sparse SPD matrix in Matrix Market format used as test matrix for the sparse parallel solution of a linear system with Krylov solvers.
  - **cavity01.mtx** - Sparse non-SPD matrix in Matrix Market format used as test for the sparse parallel solution of a linear system with Krylov solvers.


## Hands-on overview

The project is organised according to the three objectives (hands-on) of the assignment:

- **Hands-on 1 – Dense CG with OpenMP**

  Uses the full dense matrix class and OpenMP for the matrix–vector product.

  Files:
  - `include/cg.hpp`
  - `include/Matrix.hpp`
  - `src/main_cg_dense.cpp`
  - `src/main_matrix.cpp`

- **Hands-on 2 – Parallel dense CG with PMatrix (MPI + OpenMP)**

  Extends the dense CG implementation to a distributed-memory setting with MPI using `PMatrix`.

  Files:
  - `include/PMatrix.hpp`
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
  - `include/PMatrixSparse.hpp`
  - `data/nos3.mtx`
  - `src/main_cg_pmatrix_sparse.cpp`


## Point 1: Extending beyond CG: BiCGSTAB and GMRES

Adds Krylov solvers that work also for general (non necessarily SPD) matrices, and compares CG vs BiCGSTAB vs restarted GMRES(m) in the same experimental setup.
Headers:
- `include/bicgstab.hpp`
- `include/gmres.hpp`
- `include/gmres_util.hpp`

The assessment is structured into:

### Objective 1 
Dense case with the custom `Matrix` class and OpenMP mat-vect.

File:
  - `src/main_iterative_dense.cpp`

### Objective 2 
Dense MPI case with `PMatrix` class.

File:
  - `src/main_iterative_pmatrix.cpp`

### Objective 3
Sparse MPI case with PMatrixSparse and Matrix Market input.

File:
  - `src/main_iterative_pmatrix_sparse.cpp`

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
   - `include/ParallelPreconditioner.hpp`
  
### Numerical tests
`main_cg_pmatrix_sparse.cpp` is modified to test the Preconditioned CG and compare the results with the unpreconditioned one.

Files:
  - `include/cg_parallel.hpp`
  - `data/nos3.mtx`
  - `src/main_cg_pmatrix_sparse.cpp`

## Parallel SPAI Preconditioner on Krylov solvers

Solves a linear system with CG, BiCGSTAB and GMRES(m). Compares the results with and without the SPAI preconditioner. 

Files:
  - `include/bicgstab_parallel.hpp`
  - `include/gmres_parallel.hpp`
  - `src/main_iterative_pmatrix_sparse_merged.cpp`

## Testing environment
All tests can be executed on a local machine or a HPC cluster, with different number of CPUs and threads/processes.

## Build

From the project root:

```bash
cd src
make
 ```

This creates eight executables:

- `main_cg_dense`
- `main_matrix`
- `main_cg_pmatrix`
- `main_cg_pmatrix_sparse`
- `main_iterative_dense`
- `main_iterative_pmatrix`
- `main_iterative_pmatrix_sparse`
- `main_iterative_pmatrix_sparse_merged`

## Tests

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

### Preconditioned and unpreconditioned Conjugate Gradient MPI + Eigen sparse test (4 Processes + nos3.mtx)
```bash
mpirun -np 4 ./main_cg_pmatrix_sparse nos3.mtx
 ```
Both configurations reach similar final residuals and relative errors. The use of preconditioning leads to a clear reduction in the number of iterations required for convergence. This improvement translates into a lower computational cost.

### Point 1

#### Running on the HPC cluster (PBS + Spack)

The tests were executed on the HPC cluster through an interactive PBS job. 

```bash
source /etc/profile.d/pbs.sh
qsub -I -q cpu -l select=1:ncpus=4:mpiprocs=4 -l walltime=00:30:00

source /software/spack/share/spack/setup-env.sh
spack load gcc@15.2.0
spack load openmpi@5.0.8

cd ~/AMSC-FinalProject/src
make clean
make -j 4
 ```

### Test 1.1 Krylov solvers OpenMP dense test (4 Threads)
```bash
export OMP_NUM_THREADS=4
./main_iterative_dense

export OMP_NUM_THREADS=1; ./main_iterative_dense
export OMP_NUM_THREADS=2; ./main_iterative_dense
export OMP_NUM_THREADS=4; ./main_iterative_dense
 ```
All methods converge to the prescribed tolerance, with relative errors in the range 1e-06/1e-05.

### Test 1.2 Krylov solvers MPI + OpenMP dense test (1-4 Processes + 1 Thread)
```bash
export OMP_NUM_THREADS=1

mpirun --hostfile "$PBS_NODEFILE" -np 1 ./main_iterative_pmatrix 2000 50
mpirun --hostfile "$PBS_NODEFILE" -np 2 ./main_iterative_pmatrix 2000 50
mpirun --hostfile "$PBS_NODEFILE" -np 3 ./main_iterative_pmatrix 2000 50
mpirun --hostfile "$PBS_NODEFILE" -np 4 ./main_iterative_pmatrix 2000 50
 ```
All methods converge to the prescribed tolerance. CG is more accurate, this is expected on SPD problems, since CG exploits symmetry and has stronger optimality properties, whereas BiCGSTAB and GMRES are general-purpose methods.

### Test 1.3 Krylov solvers MPI + Eigen sparse SPD test (1-4 Processes + nos3.mtx)
```bash
export OMP_NUM_THREADS=1

mpirun --hostfile "$PBS_NODEFILE" -np 1 ./main_iterative_pmatrix_sparse ../data/nos3.mtx 50
mpirun --hostfile "$PBS_NODEFILE" -np 2 ./main_iterative_pmatrix_sparse ../data/nos3.mtx 50
mpirun --hostfile "$PBS_NODEFILE" -np 3 ./main_iterative_pmatrix_sparse ../data/nos3.mtx 50
mpirun --hostfile "$PBS_NODEFILE" -np 4 ./main_iterative_pmatrix_sparse ../data/nos3.mtx 50
 ```
Since the matrix nos3.mtx is SPD, CG is the method that best matches the problem structure and it achieves the smallest solution error. BiCGSTAB and GMRES converge as well, but with larger solution errors.

### Test 1.4
```bash
export OMP_NUM_THREADS=1

mpirun --hostfile "$PBS_NODEFILE" -np 4 ./main_iterative_pmatrix_sparse ../data/nos3.mtx 10
mpirun --hostfile "$PBS_NODEFILE" -np 4 ./main_iterative_pmatrix_sparse ../data/nos3.mtx 20
mpirun --hostfile "$PBS_NODEFILE" -np 4 ./main_iterative_pmatrix_sparse ../data/nos3.mtx 50
mpirun --hostfile "$PBS_NODEFILE" -np 4 ./main_iterative_pmatrix_sparse ../data/nos3.mtx 100
 ```
With np=4 on nos3.mtx, GMRES(m) converges only for larger restarts (m=50,100), while m=10,20 fail to reach the tolerance within max_iter=5000.

### Test 1.5 Krylov solvers MPI + Eigen sparse non SPD test (4 Processes + cavity01.mtx) 
```bash
export OMP_NUM_THREADS=1

mpirun --hostfile "$PBS_NODEFILE" -np 4 ./main_iterative_pmatrix_sparse cavity01.mtx 10
mpirun --hostfile "$PBS_NODEFILE" -np 4 ./main_iterative_pmatrix_sparse cavity01.mtx 20
mpirun --hostfile "$PBS_NODEFILE" -np 4 ./main_iterative_pmatrix_sparse cavity01.mtx 50
mpirun --hostfile "$PBS_NODEFILE" -np 4 ./main_iterative_pmatrix_sparse cavity01.mtx 100
mpirun --hostfile "$PBS_NODEFILE" -np 4 ./main_iterative_pmatrix_sparse cavity01.mtx 200
 ```
CG fails to converge because the SPD assumption are violated, and the final result remains large. In contrast, BiCGSTAB converges rapidly achieving the smallest error among the methods. Restarted GMRES also converges, but requires more iterations.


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

### Merged Tests: SPAI Preconditioned and unpreconditioned Krylov solvers MPI + Eigen SPD sparse test
Repeat Test 1.3, Test 1.4 and Test 1.5 with main_iterative_pmatrix_sparse_merged

This merged driver provides a single, consistent setup to evaluate how preconditioning affects convergence and time-to-solution across the whole solver suite under identical MPI settings.

Merged Test 1.3 : On nos3.mtx with np=4 and m=50, SPAI reduces iterations for all solvers (CG 263→79, BiCGSTAB 214→64, GMRES 3003→179) and gives the largest time gain for GMRES while keeping the same tolerance.

Merged Test 1.4 : With SPAI, GMRES(m) converges for all tested restarts (m=10,20,50,100), whereas without preconditioning m=10,20 fail; larger m mainly improves efficiency (fewer iterations and lower time).

Merged Test 1.5 : On the non-SPD matrix cavity01.mtx with np=4, CG fails both with and without SPAI, while BiCGSTAB and GMRES converge and SPAI reduces iterations (197→87 and 1263→192, respectively).


## Cleaning commands

To delete all binary files run, from the project root:

```bash
cd src
make clean
make distclean
 ```

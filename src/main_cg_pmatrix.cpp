#include <iostream>
#include <vector>
#include <Eigen/Dense>
#include <mpi.h>

#include "../cg.hpp"
#include "../Matrix.hpp"
#include "../PMatrix.hpp"

// ============================================================================
// Operator to use the Matrix class with Eigen::VectorXd (dense version)
// (same structure as in main_cg_dense.cpp)
// ============================================================================
namespace apsc::LinearAlgebra
{
  Eigen::VectorXd
  operator*(Matrix<double, ORDERING::ROWMAJOR> const &A,
            Eigen::VectorXd const                    &v)
  {
    // Conversion: Eigen::VectorXd -> std::vector<double>
    std::vector<double> v_std(v.data(), v.data() + v.size());

    // Operator* already defined in the Matrix class (with OpenMP)
    auto tmp = A * v_std;

    // Conversion: std::vector<double> -> Eigen::VectorXd
    Eigen::VectorXd res(v.size());
    for (int i = 0; i < v.size(); ++i)
      res[i] = tmp[static_cast<std::size_t>(i)];

    return res;
  }
} // namespace apsc::LinearAlgebra

// ============================================================================
// Operator to use the PMatrix class with Eigen::VectorXd (parallel mat-vec with MPI)
//
// NOTE: CG sees the matrix as a const Matrix &A. The product() method 
// of PMatrix is not const, so here we use a controlled const_cast:
// product() only modifies the internal buffer localProduct, not the global matrix,
// so it is logically “const” from the algorithm’s point of view.
// ============================================================================
namespace apsc
{
  template <class BaseMatrix>
  Eigen::VectorXd
  operator*(PMatrix<BaseMatrix> const &A,
            Eigen::VectorXd const      &v)
  {
    using Scalar = typename PMatrix<BaseMatrix>::Scalar;

    // 1) Conversion: Eigen::VectorXd -> std::vector<Scalar>
    std::vector<Scalar> x(static_cast<std::size_t>(v.size()));
    for (int i = 0; i < v.size(); ++i)
      x[static_cast<std::size_t>(i)] = static_cast<Scalar>(v[i]);

    // 2) Parallel product A * x: all processes call product(...).
    //    Since product is not const, the const qualifier must be removed from A
    auto &A_nc = const_cast<PMatrix<BaseMatrix> &>(A);
    A_nc.product(x);

    // 3) The complete result A*x is gathered on all processes
    std::vector<Scalar> tmp;
    A_nc.AllCollectGlobal(tmp);

    // 4) Conversion: std::vector<Scalar> -> Eigen::VectorXd
    Eigen::VectorXd res(static_cast<int>(tmp.size()));
    for (std::size_t i = 0; i < tmp.size(); ++i)
      res[static_cast<int>(i)] = static_cast<double>(tmp[i]);

    return res;
  }
} // namespace apsc

// ============================================================================
// Identity Preconditioner: M^{-1} r = r
// ============================================================================
struct IdentityPreconditioner
{
  template <class VectorType>
  VectorType solve(const VectorType &r) const
  {
    return r;
  }
};

// ============================================================================
// main
// ============================================================================
int
main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);

  MPI_Comm comm = MPI_COMM_WORLD;
  int      rank = 0;
  int      size = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);

  using apsc::PMatrix;
  using apsc::LinearAlgebra::Matrix;
  using apsc::LinearAlgebra::ORDERING;

  using BaseMatrix     = Matrix<double, ORDERING::ROWMAJOR>;
  using ParallelMatrix = PMatrix<BaseMatrix>;
  using Vector         = Eigen::VectorXd;

  // Size of the system
  const std::size_t n = 100;

  // ==========================================================================
  // 1) A dense SPD matrix M = R^T R + alpha * I is constructed
  //    ONLY on process 0 (the manager)
  // ==========================================================================
  BaseMatrix M; // Empty by default on the other ranks

  if (rank == 0)
  {
    // Random dense matrix R
    BaseMatrix R(n, n);
    R.fillRandom();

    M.resize(n, n);
    const double alpha = 1.0;

    for (std::size_t i = 0; i < n; ++i)
    {
      for (std::size_t j = i; j < n; ++j)
      {
        double s = 0.0;
        for (std::size_t k = 0; k < n; ++k)
        {
          // entry (i,j) of R^T R: sum over k of R(k,i) * R(k,j)
          s += R(k, i) * R(k, j);
        }
        if (i == j)
        {
          // Adding alpha only in the diagonal
          s += alpha;
        }
        M(i, j) = s;
        if (i != j)
        {
          // Symmetry
          M(j, i) = s;
        }
      }
    }
  }

  // ==========================================================================
  // 2) The parallel matrix A is created from M.
  //    All processes call setup, but only rank 0 has a non-empty M.
  // ==========================================================================
  ParallelMatrix A;
  A.setup(M, comm);

  // ==========================================================================
  // 3) Using x_exact = vector with all one entries and computing b = A * x_exact
  //    (A is a PMatrix; the product is performed in parallel through operator*(PMatrix, Vector))
  // ==========================================================================
  Vector x_exact = Vector::Ones(static_cast<int>(n)); 

  MPI_Barrier(comm);
  double t0 = MPI_Wtime();

  // b = A * x_exact: all processes call this function,
  // which internally uses PMatrix::product + PMatrix::AllCollectGlobal.
  Vector b = A * x_exact;

  MPI_Barrier(comm);
  double t1 = MPI_Wtime();

  if(rank == 0)
    std::cout << "Time of MatVet multiplication to find b = " << (t1 - t0) << " seconds\n";

  // Initial guess x = 0 (identical on all processes)
  Vector x = Vector::Zero(static_cast<int>(n));
  std::vector<double> error;

  int    max_iter = 1000;
  double tol      = 1.0e-8;

  error.reserve(max_iter + 1);

  MPI_Barrier(comm);
  double t2 = MPI_Wtime();

  // ==========================================================================
  // 4) The Conjugate Gradient is invoked with the identity preconditioner,
  //    using the parallel matrix A (PMatrix).
  //    All processes must call CG, since it uses MPI internally.
  // ==========================================================================
  int flag = LinearAlgebra::CG(A, x, b, x_exact, IdentityPreconditioner{}, max_iter, tol, error);

  MPI_Barrier(comm);
  double t3 = MPI_Wtime();

  // Results are printed only on process 0.
  if (rank == 0)
  {
    std::cout << "MPI size = " << size << "\n";
    std::cout << "CG (PMatrix, fillRandom + SPD) ended with flag = " << flag
              << "\n";
    std::cout << "Number of iterations = " << max_iter << "\n";
    std::cout << "Final relative residual = " << tol << "\n";
    std::cout << "Time of CG = " << (t3 - t2) << " seconds\n";

    double rel_error = (x - x_exact).norm() / x_exact.norm();
    std::cout << "Relative error of the solution = " << rel_error << "\n";
  }

  MPI_Finalize();
  return 0;
}


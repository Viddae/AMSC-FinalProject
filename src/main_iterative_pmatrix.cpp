#include <iostream>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include <Eigen/Dense>
#include <mpi.h>

#include "../cg.hpp"
#include "../bicgstab.hpp"
#include "../gmres.hpp"

#include "../Matrix.hpp"
#include "../PMatrix.hpp"

// ============================================================================
// Operator to use the Matrix class with Eigen::VectorXd (dense version)
// ============================================================================
namespace apsc::LinearAlgebra
{
  Eigen::VectorXd
  operator*(Matrix<double, ORDERING::ROWMAJOR> const &A,
            Eigen::VectorXd const                    &v)
  {
    // Eigen::VectorXd -> std::vector<double>
    std::vector<double> v_std(v.data(), v.data() + v.size());

    // Matrix product (OpenMP inside Matrix)
    auto tmp = A * v_std;

    // std::vector<double> -> Eigen::VectorXd
    Eigen::VectorXd res(v.size());
    for (int i = 0; i < v.size(); ++i)
      res[i] = tmp[static_cast<std::size_t>(i)];

    return res;
  }
} // namespace apsc::LinearAlgebra

// ============================================================================
// Operator to use the PMatrix class with Eigen::VectorXd (parallel mat-vec with MPI)
//
// NOTE: CG / BiCGStab / GMRES see the matrix as const Matrix& A.
// PMatrix::product is not const, so we do a controlled const_cast.
// product() only modifies internal buffers (localProduct), not the global matrix.
// ============================================================================
namespace apsc
{
  template <class BaseMatrix>
  Eigen::VectorXd
  operator*(PMatrix<BaseMatrix> const &A,
            Eigen::VectorXd const      &v)
  {
    using Scalar = typename PMatrix<BaseMatrix>::Scalar;

    // 1) Eigen::VectorXd -> std::vector<Scalar>
    std::vector<Scalar> x(static_cast<std::size_t>(v.size()));
    for (int i = 0; i < v.size(); ++i)
      x[static_cast<std::size_t>(i)] = static_cast<Scalar>(v[i]);

    // 2) Parallel local product
    auto &A_nc = const_cast<PMatrix<BaseMatrix> &>(A);
    A_nc.product(x);

    // 3) Gather full result on all ranks
    std::vector<Scalar> tmp;
    A_nc.AllCollectGlobal(tmp);

    // 4) std::vector<Scalar> -> Eigen::VectorXd
    Eigen::VectorXd res(static_cast<int>(tmp.size()));
    for (std::size_t i = 0; i < tmp.size(); ++i)
      res[static_cast<int>(i)] = static_cast<double>(tmp[i]);

    return res;
  }
} // namespace apsc

// ============================================================================
// Identity preconditioner: M^{-1} r = r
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
int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);

  MPI_Comm comm = MPI_COMM_WORLD;
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);

  using apsc::PMatrix;
  using apsc::LinearAlgebra::Matrix;
  using apsc::LinearAlgebra::ORDERING;

  using BaseMatrix     = Matrix<double, ORDERING::ROWMAJOR>;
  using ParallelMatrix = PMatrix<BaseMatrix>;
  using Vector         = Eigen::VectorXd;

  // Optional runtime parameters:
  //   argv[1] = n (default 100)
  //   argv[2] = gmres_restart (default 50)
  std::size_t n = 100;
  int gmres_restart = 50;

  if (rank == 0)
  {
    if (argc >= 2)
    {
      long long tmpn = std::atoll(argv[1]);
      if (tmpn > 0) n = static_cast<std::size_t>(tmpn);
    }
    if (argc >= 3)
    {
      int tmpr = std::atoi(argv[2]);
      if (tmpr > 0) gmres_restart = tmpr;
    }
  }

  // Broadcast parameters
  std::size_t n_bcast = n;
  MPI_Bcast(&n_bcast, 1, MPI_UNSIGNED_LONG_LONG, 0, comm);
  n = n_bcast;

  MPI_Bcast(&gmres_restart, 1, MPI_INT, 0, comm);
  gmres_restart = std::max(1, std::min(gmres_restart, static_cast<int>(n)));

  // ==========================================================================
  // 1) Build a dense SPD matrix ONLY on rank 0: M = R^T R + alpha I
  // ==========================================================================
  BaseMatrix M; // empty on non-manager ranks

  if (rank == 0)
  {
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
          s += R(k, i) * R(k, j);

        if (i == j) s += alpha;

        M(i, j) = s;
        if (i != j) M(j, i) = s;
      }
    }
  }

  // ==========================================================================
  // 2) Parallel matrix setup
  // ==========================================================================
  ParallelMatrix A;
  A.setup(M, comm);

  // ==========================================================================
  // 3) Build b = A * x_exact with x_exact = ones
  // ==========================================================================
  Vector x_exact = Vector::Ones(static_cast<int>(n));

  MPI_Barrier(comm);
  double tb0 = MPI_Wtime();
  Vector b = A * x_exact;
  MPI_Barrier(comm);
  double tb1 = MPI_Wtime();

  if (rank == 0)
  {
    std::cout << "MPI size = " << size << "\n";
    std::cout << "System size n = " << n << "\n";
    std::cout << "Time of MatVec to build b = " << (tb1 - tb0) << " seconds\n";
  }

  // Common solver settings
  const int    max_iter_init = 1000;
  const double tol_init      = 1.0e-8;

  // ==========================================================================
  // 4A) CG
  // ==========================================================================
  {
    Vector x = Vector::Zero(static_cast<int>(n));
    int max_iter = max_iter_init;
    double tol = tol_init;

    MPI_Barrier(comm);
    double t0 = MPI_Wtime();

    int flag = LinearAlgebra::CG(A, x, b, IdentityPreconditioner{}, max_iter, tol);

    MPI_Barrier(comm);
    double t1 = MPI_Wtime();

    if (rank == 0)
    {
      std::cout << "\nCG ended with flag = " << flag << "\n";
      std::cout << "Number of iterations = " << max_iter << "\n";
      std::cout << "Final relative residual = " << tol << "\n";
      std::cout << "Time of CG = " << (t1 - t0) << " seconds\n";

      double rel_error = (x - x_exact).norm() / x_exact.norm();
      std::cout << "Relative error of the solution = " << rel_error << "\n";
    }
  }

  // ==========================================================================
  // 4B) BiCGStab
  // ==========================================================================
  {
    Vector x = Vector::Zero(static_cast<int>(n));
    int max_iter = max_iter_init;
    double tol = tol_init;

    MPI_Barrier(comm);
    double t0 = MPI_Wtime();

    int flag = LinearAlgebra::BiCGSTAB(A, x, b, IdentityPreconditioner{}, max_iter, tol);

    MPI_Barrier(comm);
    double t1 = MPI_Wtime();

    if (rank == 0)
    {
      std::cout << "\nBiCGStab ended with flag = " << flag << "\n";
      std::cout << "Number of iterations = " << max_iter << "\n";
      std::cout << "Final relative residual = " << tol << "\n";
      std::cout << "Time of BiCGStab = " << (t1 - t0) << " seconds\n";

      double rel_error = (x - x_exact).norm() / x_exact.norm();
      std::cout << "Relative error of the solution = " << rel_error << "\n";
    }
  }

  // ==========================================================================
  // 4C) GMRES(m) with restart
  // ==========================================================================
  {
    Vector x = Vector::Zero(static_cast<int>(n));
    int max_iter = max_iter_init;
    double tol = tol_init;

    int m = gmres_restart; // GMRES wants int&

    MPI_Barrier(comm);
    double t0 = MPI_Wtime();

    int flag = LinearAlgebra::GMRES(A, x, b, IdentityPreconditioner{}, m, max_iter, tol);

    MPI_Barrier(comm);
    double t1 = MPI_Wtime();

    if (rank == 0)
    {
      std::cout << "\nGMRES(m) ended with flag = " << flag << "\n";
      std::cout << "Restart m = " << gmres_restart << "\n";
      std::cout << "Number of iterations = " << max_iter << "\n";
      std::cout << "Final relative residual = " << tol << "\n";
      std::cout << "Time of GMRES = " << (t1 - t0) << " seconds\n";

      double rel_error = (x - x_exact).norm() / x_exact.norm();
      std::cout << "Relative error of the solution = " << rel_error << "\n";
    }
  }

  MPI_Finalize();
  return 0;
}

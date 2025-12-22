#include <Eigen/Dense>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <vector>

#include "../Matrix.hpp"
#include "../cg.hpp"
#include "../bicgstab.hpp"
#include "../gmres.hpp"

// Bridge operator: Matrix (std::vector) <-> Eigen::VectorXd
namespace apsc::LinearAlgebra
{
  Eigen::VectorXd
  operator*(Matrix<double, ORDERING::ROWMAJOR> const &A,
            Eigen::VectorXd const                    &v)
  {
    std::vector<double> v_std(v.data(), v.data() + v.size());
    auto               tmp = A * v_std;

    Eigen::VectorXd res(v.size());
    for(int i = 0; i < v.size(); ++i)
      res[i] = tmp[static_cast<std::size_t>(i)];
    return res;
  }
}

// Identity preconditioner
struct IdentityPreconditioner
{
  template <class VectorType>
  VectorType solve(const VectorType &r) const
  {
    return r;
  }
};

struct Result
{
  int    flag = -1;
  int    iters = 0;
  double final_res = 0.0;
  double time_s = 0.0;
  double rel_error = 0.0;
};

static void print_row(const std::string &name, const Result &r)
{
  std::cout << std::left << std::setw(10) << name
            << " flag=" << std::setw(2) << r.flag
            << " iters=" << std::setw(5) << r.iters
            << " res=" << std::scientific << std::setprecision(3) << r.final_res
            << " time=" << std::fixed << std::setprecision(6) << r.time_s
            << " rel_err=" << std::scientific << std::setprecision(3) << r.rel_error
            << "\n";
}

int main()
{
  using Vector = Eigen::VectorXd;
  using Matrix =
    apsc::LinearAlgebra::Matrix<double, apsc::LinearAlgebra::ORDERING::ROWMAJOR>;

  const std::size_t n = 100;
  const double      alpha = 1.0;

  // Same setup for a fair comparison
  const int    max_iter_in = 1000;
  const double tol_in      = 1e-8;
  const int    m_in        = 30; // GMRES restart

  // 1) Random dense matrix R
  Matrix R(n, n);
  R.fillRandom();

  // 2) SPD matrix A = R^T R + alpha I
  Matrix A(n, n);
  for(std::size_t i = 0; i < n; ++i)
    {
      for(std::size_t j = i; j < n; ++j)
        {
          double s = 0.0;
          for(std::size_t k = 0; k < n; ++k)
            s += R(k, i) * R(k, j);

          if(i == j)
            s += alpha;

          A(i, j) = s;
          if(i != j)
            A(j, i) = s;
        }
    }

  // 3) Exact solution and rhs
  Vector x_exact = Vector::Ones(static_cast<int>(n));

  double t0 = omp_get_wtime();
  Vector b  = A * x_exact;
  double t1 = omp_get_wtime();

  std::cout << "n = " << n << ", alpha = " << alpha << "\n";
  std::cout << "max_iter = " << max_iter_in << ", tol = " << tol_in << "\n";
  std::cout << "GMRES restart m = " << m_in << "\n";
  std::cout << "Time of MatVec multiplication to find b = " << (t1 - t0)
            << " seconds\n\n";

  IdentityPreconditioner M;

  // Common x0 (fair comparison)
  Vector x0 = Vector::Zero(static_cast<int>(n));

  // CG
  Result cg;
  {
    Vector x = x0;
    int    max_iter = max_iter_in;
    double tol      = tol_in;

    double ts = omp_get_wtime();
    cg.flag = LinearAlgebra::CG(A, x, b, M, max_iter, tol);
    double te = omp_get_wtime();

    cg.iters     = max_iter; // updated by CG
    cg.final_res = tol;      // updated by CG
    cg.time_s    = te - ts;
    cg.rel_error = (x - x_exact).norm() / x_exact.norm();
  }

  // BiCGSTAB
  Result bicg;
  {
    Vector x = x0;
    int    max_iter = max_iter_in;
    double tol      = tol_in;

    double ts = omp_get_wtime();
    bicg.flag = LinearAlgebra::BiCGSTAB(A, x, b, M, max_iter, tol);
    double te = omp_get_wtime();

    bicg.iters     = max_iter; // now correct thanks to the patched header
    bicg.final_res = tol;
    bicg.time_s    = te - ts;
    bicg.rel_error = (x - x_exact).norm() / x_exact.norm();
  }

  // GMRES 
  Result gmres;
  {
    Vector x = x0;
    int    m        = m_in;
    int    max_iter = max_iter_in;
    double tol      = tol_in;

    double ts = omp_get_wtime();
    gmres.flag = LinearAlgebra::GMRES(A, x, b, M, m, max_iter, tol);
    double te = omp_get_wtime();

    gmres.iters     = max_iter; // updated by GMRES
    gmres.final_res = tol;      // updated by GMRES
    gmres.time_s    = te - ts;
    gmres.rel_error = (x - x_exact).norm() / x_exact.norm();
  }

  std::cout << "Results:\n";
  print_row("CG", cg);
  print_row("BiCGSTAB", bicg);
  print_row("GMRES", gmres);

  return 0;
}

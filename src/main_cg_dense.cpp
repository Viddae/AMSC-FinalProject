#include <iostream>
#include <vector>
#include <Eigen/Dense>
#include <omp.h>

#include "../cg.hpp"
#include "../Matrix.hpp"

// Operator to use the Matrix with Eigen::VectorXd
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
    for(int i = 0; i < v.size(); ++i)
      res[i] = tmp[static_cast<std::size_t>(i)];

    return res;
  }
}

// Identity Preconditioner: M^{-1} r = r
struct IdentityPreconditioner
{
  template <class VectorType>
  VectorType solve(const VectorType &r) const
  {
    return r;
  }
};

int main()
{
  using Vector = Eigen::VectorXd;
  using Matrix =
    apsc::LinearAlgebra::Matrix<double, apsc::LinearAlgebra::ORDERING::ROWMAJOR>;

  const std::size_t n = 100; // size of the system (It can be changed)

  // 1) Creation of a RANDOM matrix using fillRandom()
  Matrix R(n, n);
  R.fillRandom(); // Dense matrix with random numbers

  // 2) Construction of a SPD matrix using the symmetry: A = R^T R + alpha * I 
  Matrix A(n, n);
  const double alpha = 1.0;
  for(std::size_t i = 0; i < n; ++i)
    {
      for(std::size_t j = i; j < n; ++j)
        {
          double s = 0.0;
          for(std::size_t k = 0; k < n; ++k)
            {
              // entry (i,j) of R^T R: sum over k of R(k,i) * R(k,j)
              s += R(k, i) * R(k, j);
            }
          if(i==j){
            // Adding alpha only in the diagonal
            s += alpha;
          }
          A(i, j) = s;
          if(i != j){
            // Symmetry
            A(j,i) = s;
          }
        }
    }


  // 3) Using x_exact = vector with all one entries and computing b = A * x_exact
  Vector x_exact = Vector::Ones(static_cast<int>(n)); 

  double t0 = omp_get_wtime();
  Vector b       = A * x_exact;  // Using the bridge operator* 
  double t1 = omp_get_wtime();

  std::cout << "Time of MatVet multiplication to find b = " << (t1 - t0) << " seconds\n";

  Vector x       = Vector::Zero(static_cast<int>(n)); // Initial guess x = 0
  std::vector<double> error;

  int    max_iter = 1000;
  double tol      = 1e-8;

  error.reserve(max_iter + 1);

  // 4) Conjugate Gradient with Identity Preconditioner
  double t2 = omp_get_wtime();
  int flag = LinearAlgebra::CG(A, x, b, x_exact, IdentityPreconditioner{}, max_iter, tol, error);
  double t3 = omp_get_wtime();

  std::cout << "CG (Matrix.hpp, fillRandom + SPD) ended with flag = " << flag
            << "\n";
  std::cout << "Number of iterations = " << max_iter << "\n";
  std::cout << "Final relative residual = " << tol << "\n";
  std::cout << "Time of CG = " << (t3 - t2) << " seconds\n";

  double rel_error = (x - x_exact).norm() / x_exact.norm();
  std::cout << "Relative error of the solution = " << rel_error << "\n";

  return 0;
}

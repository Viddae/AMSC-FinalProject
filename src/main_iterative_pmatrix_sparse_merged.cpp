#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <set>
#include <array>
#include <cctype>
#include <algorithm>
#include <cstdlib>

#include <mpi.h>
#include <Eigen/Sparse>
#include <Eigen/Dense>

#include "cg.hpp"
#include "bicgstab.hpp"
#include "bicgstab_parallel.hpp"
#include "gmres_parallel.hpp"
#include "gmres.hpp"
#include "cg_parallel.hpp"

#include "PMatrixSparse.hpp"
#include "ParallelPreconditioner.hpp"


// Identity preconditioner: M^{-1} r = r
struct IdentityPreconditioner
{
  template <class VectorType>
  VectorType solve(const VectorType &r) const
  {
    return r;
  }
};

// Comparator for deterministic ordering of sparse entries
struct TripletLess
{
  bool operator()(const Eigen::Triplet<double> &a,
                  const Eigen::Triplet<double> &b) const
  {
    if (a.row() != b.row()) return a.row() < b.row();
    if (a.col() != b.col()) return a.col() < b.col();
    return a.value() < b.value();
  }
};

// Read Matrix Market on rank 0 and broadcast sparse entries to all ranks.
template <typename Comparator>
bool readMatrixMarket(const std::string &filename,
                      Eigen::SparseMatrix<double, Eigen::RowMajor> &A,
                      std::multiset<Eigen::Triplet<double>, Comparator> &orderedTriplets,
                      MPI_Comm comm)
{
  int rank = 0;
  MPI_Comm_rank(comm, &rank);

  int success_int = 1;
  bool symmetric = false;

  std::string line;
  int nrows = 0;
  int ncols = 0;
  int nnz   = 0;

  // Read on rank 0, then broadcast as (rowIdx, colIdx, valIdx)
  std::vector<Eigen::Triplet<double>> trips;
  std::vector<int> rowIdx;
  std::vector<int> colIdx;
  std::vector<double> valIdx;

  if (rank == 0)
  {
    std::ifstream in(filename);
    if (!in)
    {
      std::cerr << "Error: cannot open Matrix Market file " << filename << "\n";
      success_int = 0;
    }

    // 1) Header parsing (detect symmetric)
    if (success_int)
    {
      if (!std::getline(in, line))
      {
        std::cerr << "Error: empty Matrix Market file\n";
        success_int = 0;
      }
    }

    if (success_int)
    {
      if (line.rfind("%%MatrixMarket", 0) != 0)
      {
        std::cerr << "Error: not a Matrix Market file\n";
        success_int = 0;
      }
      else
      {
        std::string lower = line;
        for (char &c : lower)
          c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (lower.find("symmetric") != std::string::npos)
          symmetric = true;
      }
    }

    // 2) Skip comment lines and read dimensions
    if (success_int)
    {
      while (std::getline(in, line))
      {
        if (!line.empty() && line[0] != '%')
          break;
      }
      if (!in)
      {
        std::cerr << "Error: missing matrix size line\n";
        success_int = 0;
      }
    }

    if (success_int)
    {
      std::istringstream iss(line);
      if (!(iss >> nrows >> ncols >> nnz))
      {
        std::cerr << "Error: cannot read matrix dimensions\n";
        success_int = 0;
      }
    }

    // 3) Read triplets (convert 1-based to 0-based; duplicate symmetric part if needed)
    if (success_int)
    {
      trips.reserve(static_cast<std::size_t>(symmetric ? 2 * nnz : nnz));

      int    i   = 0;
      int    j   = 0;
      double val = 0.0;

      for (int k = 0; k < nnz; ++k)
      {
        if (!(in >> i >> j >> val))
        {
          std::cerr << "Error: cannot read entry " << k << "\n";
          success_int = 0;
          break;
        }

        const int row = i - 1; // 1-based -> 0-based
        const int col = j - 1;

        trips.emplace_back(row, col, val);
        if (symmetric && row != col)
          trips.emplace_back(col, row, val);
      }
    }

    // 4) Pack triplets into POD arrays for MPI_Bcast
    if (success_int)
    {
      rowIdx.resize(trips.size());
      colIdx.resize(trips.size());
      valIdx.resize(trips.size());

      for (std::size_t idx = 0; idx < trips.size(); ++idx)
      {
        rowIdx[idx] = trips[idx].row();
        colIdx[idx] = trips[idx].col();
        valIdx[idx] = trips[idx].value();
      }
    }
  }

  // Broadcast read success
  MPI_Bcast(&success_int, 1, MPI_INT, 0, comm);
  if (!success_int) return false;

  // Broadcast matrix metadata: rows, cols, totalTriplets
  std::array<int, 3> meta = {nrows, ncols, static_cast<int>(rowIdx.size())};
  MPI_Bcast(meta.data(), 3, MPI_INT, 0, comm);

  nrows = meta[0];
  ncols = meta[1];
  const int totalTriplets = meta[2];

  // Broadcast triplet arrays to all ranks
  rowIdx.resize(totalTriplets);
  colIdx.resize(totalTriplets);
  valIdx.resize(totalTriplets);

  MPI_Bcast(rowIdx.data(), totalTriplets, MPI_INT,    0, comm);
  MPI_Bcast(colIdx.data(), totalTriplets, MPI_INT,    0, comm);
  MPI_Bcast(valIdx.data(), totalTriplets, MPI_DOUBLE, 0, comm);

  // Rebuild triplets on non-root ranks
  if (rank != 0)
  {
    trips.resize(static_cast<std::size_t>(totalTriplets));
    for (int idx = 0; idx < totalTriplets; ++idx)
      trips[idx] = Eigen::Triplet<double>(rowIdx[idx], colIdx[idx], valIdx[idx]);
  }

  // Fill ordered triplets
  for (int idx = 0; idx < totalTriplets; ++idx)
    orderedTriplets.insert(Eigen::Triplet<double>(rowIdx[idx], colIdx[idx], valIdx[idx]));

  // Build Eigen sparse matrix
  A.resize(nrows, ncols);
  A.setFromTriplets(trips.begin(), trips.end());
  A.makeCompressed();

  return true;
}

static std::string resolve_path(const std::string &arg)
{
  if (arg.find('/') != std::string::npos) return arg;
  return std::string("../data/") + arg;
}

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);

  MPI_Comm comm = MPI_COMM_WORLD;
  int rank = 0, size = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);

  static constexpr int manager = 0;

  // Runtime options:
  std::string mtx_name = "nos3.mtx";
  int gmres_restart = 50;

  if (rank == manager)
  {
    if (argc >= 2) mtx_name = argv[1];
    if (argc >= 3)
    {
      int tmp = std::atoi(argv[2]);
      if (tmp > 0) gmres_restart = tmp;
    }
  }

  // Broadcast gmres_restart and the filename to all ranks
  MPI_Bcast(&gmres_restart, 1, MPI_INT, manager, comm);

  int name_len = 0;
  if (rank == manager) name_len = static_cast<int>(mtx_name.size());
  MPI_Bcast(&name_len, 1, MPI_INT, manager, comm);

  if (rank != manager) mtx_name.resize(static_cast<std::size_t>(name_len));
  MPI_Bcast(mtx_name.data(), name_len, MPI_CHAR, manager, comm);

  const std::string filename = resolve_path(mtx_name);

  using SparseMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor>;
  using Vector       = Eigen::VectorXd;
  using Set          = std::multiset<Eigen::Triplet<double>, TripletLess>;

  SparseMatrix A_sp;
  Set orderedTriplets;

  // Read matrix on rank 0 and broadcast
  int ok_int = 1;
  MPI_Barrier(comm);
  double t_read0 = MPI_Wtime();

  if (!readMatrixMarket(filename, A_sp, orderedTriplets, comm))
    ok_int = 0;

  MPI_Barrier(comm);
  double t_read1 = MPI_Wtime();

  MPI_Bcast(&ok_int, 1, MPI_INT, manager, comm);
  if (!ok_int)
  {
    if (rank == manager) std::cerr << "Failed to load matrix from " << filename << "\n";
    MPI_Finalize();
    return 0;
  }

  // Safety check
  if (rank == manager)
  {
    if (A_sp.rows() != A_sp.cols())
    {
      std::cerr << "Error: matrix is not square (" << A_sp.rows() << " x " << A_sp.cols() << ")\n";
      ok_int = 0;
    }
  }
  MPI_Bcast(&ok_int, 1, MPI_INT, manager, comm);
  if (!ok_int)
  {
    MPI_Finalize();
    return 0;
  }

  const int n = static_cast<int>(A_sp.rows());
  gmres_restart = std::max(1, std::min(gmres_restart, n));

  if (rank == manager)
  {
    std::cout << "MPI size = " << size << "\n";
    std::cout << "Loaded matrix " << mtx_name << " from " << filename << "\n";
    std::cout << "Size = " << n << " x " << n << ", nnz = " << A_sp.nonZeros() << "\n";
    std::cout << "Time to read+broadcast = " << (t_read1 - t_read0) << " seconds\n";
    std::cout << "GMRES restart m = " << gmres_restart << "\n";
  }


  //Creating the preconditioner M 
  SparseMatrix M;
  SparseMatrix M_sp;
  Set M_triplets;
  Set M_sp_triplets;

  apsc::ParallelSPAI spai;
  int max_nnz = 40;
  double tolerance = 1.0e-8;

  spai.parallel_preconditioner(A_sp, MPI_COMM_WORLD, max_nnz, tolerance);

  M = spai.get_M();

  //The use of CG requires a symmetrized preconditioner M_sp
  M_sp = 0.5 * (M + SparseMatrix(M.transpose()));

  //Only rank 0 set the triplets for the setup (M_sp for CG)
  if(rank == manager)
  {
    for(int i = 0; i < M_sp.outerSize(); ++i)
      for(SparseMatrix::InnerIterator it(M_sp, i); it; ++it)
        M_sp_triplets.emplace(it.row(), it.col(), it.value());
  }

 //Only rank 0 set the triplets for the setup (M for GMRES and BiCGStab)
  if(rank == manager)
  {
    for(int i = 0; i < M.outerSize(); ++i)
      for(SparseMatrix::InnerIterator it(M, i); it; ++it)
        M_triplets.emplace(it.row(), it.col(), it.value());
  }

  if(rank == manager)
  {
    const int m = static_cast<int>(M_sp.rows());
    std::cout << "Created symmetric preconditioner of size " << m << " x " << m
              << " with " << M_sp.nonZeros() << " non-zeros\n\n";
  }

  if(rank == manager)
  {
    const int m = static_cast<int>(M.rows());
    std::cout << "Created preconditioner of size " << m << " x " << m
              << " with " << M.nonZeros() << " non-zeros\n\n";
  }

  // Build the distributed sparse matrix wrapper
  apsc::PMatrixSparse A_par;

  MPI_Barrier(comm);
  double t_setup0 = MPI_Wtime();

  A_par.setup(A_sp, comm, orderedTriplets);

  MPI_Barrier(comm);
  double t_setup1 = MPI_Wtime();

  if (rank == manager)
    std::cout << "Time of PMatrixSparse setup = " << (t_setup1 - t_setup0) << " seconds\n";

  //Build parallel sparse preconditioner matrix wrapper (base = Eigen::SparseMatrix)
  apsc::PMatrixSparse M_sp_par;
  apsc::PMatrixSparse M_par;

  M_sp_par.setup(M_sp, comm, M_sp_triplets);
  M_par.setup(M, comm, M_triplets);

  // Define a known solution x_exact = 1 and compute b = A*x_exact (parallel MatVec)
  Vector x_exact = Vector::Ones(n);

  MPI_Barrier(comm);
  double tb0 = MPI_Wtime();
  Vector b = A_par * x_exact;
  MPI_Barrier(comm);
  double tb1 = MPI_Wtime();

  if (rank == manager)
    std::cout << "Time of MatVec to build b = " << (tb1 - tb0) << " seconds\n";

  // Common stopping parameters
  const int    max_iter_init = 5000;
  const double tol_init      = 1.0e-8;

  auto compute_quality = [&](const Vector &x, double &rel_res, double &rel_err)
  {
    Vector Ax = A_par * x;     // MPI collective inside
    Vector r  = b - Ax;
    rel_res   = r.norm() / b.norm();
    rel_err   = (x - x_exact).norm() / x_exact.norm();
  };

  // CG
  {
    Vector x = Vector::Zero(n);
    int max_iter = max_iter_init;
    double tol = tol_init;
    std::vector<double> error;
    error.reserve(max_iter + 1);

    MPI_Barrier(comm);
    double t0 = MPI_Wtime();

    int flag = LinearAlgebra::CG(A_par, x, b, x_exact, IdentityPreconditioner{}, max_iter, tol, error);

    MPI_Barrier(comm);
    double t1 = MPI_Wtime();

    double rel_res = 0.0, rel_err = 0.0;
    compute_quality(x, rel_res, rel_err);

    if (rank == manager)
    {
      std::cout << "\nCG with Identity preconditioner ended with flag = " << flag << "\n";
      std::cout << "Number of iterations = " << max_iter << "\n";
      std::cout << "Final relative residual (solver) = " << tol << "\n";
      std::cout << "Time of CG = " << (t1 - t0) << " seconds\n";
      std::cout << "Check: ||b-Ax||/||b|| = " << rel_res << "\n";
      std::cout << "Relative error vs x_exact = " << rel_err << "\n";
    }

    int iter_difference = max_iter;
    x = Vector::Zero(n);
    max_iter = max_iter_init;
    tol = tol_init;
    error.clear();

    MPI_Barrier(comm);
    t0 = MPI_Wtime();

    flag = LinearAlgebra::CG_Parallel(A_par, x, b, x_exact, M_sp_par, max_iter, tol, error);

    MPI_Barrier(comm);
    t1 = MPI_Wtime();

    double rel_res2 = 0.0, rel_err2 = 0.0;
    compute_quality(x, rel_res2, rel_err2);

    if (rank == manager)
    {
      std::cout << "\nCG with Parallel preconditioner ended with flag = " << flag << "\n";
      std::cout << "Number of iterations = " << max_iter << "\n";
      std::cout << "Final relative residual (solver) = " << tol << "\n";
      std::cout << "Time of CG = " << (t1 - t0) << " seconds\n";
      std::cout << "Check: ||b-Ax||/||b|| = " << rel_res2 << "\n";
      std::cout << "Relative error vs x_exact = " << rel_err2 << "\n";
    }

    iter_difference = iter_difference - max_iter;

    if (rank == manager)
    {
      std::cout << "\nIteration difference between CG with Identity and Parallel preconditioner: " << iter_difference << "\n";
    }
  }

  // BiCGStab
  {
    Vector x = Vector::Zero(n);
    int max_iter = max_iter_init;
    double tol = tol_init;

    MPI_Barrier(comm);
    double t0 = MPI_Wtime();

    int flag = LinearAlgebra::BiCGSTAB(A_par, x, b, IdentityPreconditioner{}, max_iter, tol);

    MPI_Barrier(comm);
    double t1 = MPI_Wtime();

    double rel_res = 0.0, rel_err = 0.0;
    compute_quality(x, rel_res, rel_err);

    if (rank == manager)
    {
      std::cout << "\nBiCGStab with Identity preconditioner ended with flag = " << flag << "\n";
      std::cout << "Number of iterations = " << max_iter << "\n";
      std::cout << "Final relative residual (solver) = " << tol << "\n";
      std::cout << "Time of BiCGStab = " << (t1 - t0) << " seconds\n";
      std::cout << "Check: ||b-Ax||/||b|| = " << rel_res << "\n";
      std::cout << "Relative error vs x_exact = " << rel_err << "\n";
    }

    int iter_difference = max_iter;
    x = Vector::Zero(n);
    max_iter = max_iter_init;
    tol = tol_init;

    MPI_Barrier(comm);
    t0 = MPI_Wtime();

    flag = LinearAlgebra::BiCGSTAB_Parallel(A_par, x, b, M_par, max_iter, tol);

    MPI_Barrier(comm);
    t1 = MPI_Wtime();

    double rel_res2 = 0.0, rel_err2 = 0.0;
    compute_quality(x, rel_res2, rel_err2);

    if (rank == manager)
    {
      std::cout << "\nBiCGStab with Parallel preconditioner ended with flag = " << flag << "\n";
      std::cout << "Number of iterations = " << max_iter << "\n";
      std::cout << "Final relative residual (solver) = " << tol << "\n";
      std::cout << "Time of BiCGStab = " << (t1 - t0) << " seconds\n";
      std::cout << "Check: ||b-Ax||/||b|| = " << rel_res2 << "\n";
      std::cout << "Relative error vs x_exact = " << rel_err2 << "\n";
    }

    iter_difference = iter_difference - max_iter;

    if (rank == manager)
    {
      std::cout << "\nIteration difference between BiCGStab with Identity and Parallel preconditioner: " << iter_difference << "\n";
    }
  }

  // GMRES(m)
  {
    Vector x = Vector::Zero(n);
    int max_iter = max_iter_init;
    double tol = tol_init;
    int m = gmres_restart;

    MPI_Barrier(comm);
    double t0 = MPI_Wtime();

    int flag = LinearAlgebra::GMRES(A_par, x, b, IdentityPreconditioner{}, m, max_iter, tol);

    MPI_Barrier(comm);
    double t1 = MPI_Wtime();

    double rel_res = 0.0, rel_err = 0.0;
    compute_quality(x, rel_res, rel_err);

    if (rank == manager)
    {
      std::cout << "\nGMRES(m) with Identity preconditioner ended with flag = " << flag << "\n";
      std::cout << "Restart m = " << gmres_restart << "\n";
      std::cout << "Number of iterations = " << max_iter << "\n";
      std::cout << "Final relative residual (solver) = " << tol << "\n";
      std::cout << "Time of GMRES = " << (t1 - t0) << " seconds\n";
      std::cout << "Check: ||b-Ax||/||b|| = " << rel_res << "\n";
      std::cout << "Relative error vs x_exact = " << rel_err << "\n";
    }

    int iter_difference = max_iter;
    x = Vector::Zero(n);
    max_iter = max_iter_init;
    tol = tol_init;
    m = gmres_restart;

    MPI_Barrier(comm);
    t0 = MPI_Wtime();

    flag = LinearAlgebra::GMRES_Parallel(A_par, x, b, M_par, m, max_iter, tol);

    MPI_Barrier(comm);
    t1 = MPI_Wtime();

    double rel_res2 = 0.0, rel_err2 = 0.0;
    compute_quality(x, rel_res2, rel_err2);

    if (rank == manager)
    {
      std::cout << "\nGMRES(m) with Parallel preconditioner ended with flag = " << flag << "\n";
      std::cout << "Restart m = " << gmres_restart << "\n";
      std::cout << "Number of iterations = " << max_iter << "\n";
      std::cout << "Final relative residual (solver) = " << tol << "\n";
      std::cout << "Time of GMRES = " << (t1 - t0) << " seconds\n";
      std::cout << "Check: ||b-Ax||/||b|| = " << rel_res2 << "\n";
      std::cout << "Relative error vs x_exact = " << rel_err2 << "\n";
    }

    iter_difference = iter_difference - max_iter;

    if (rank == manager)
    {
      std::cout << "\nIteration difference between GMRES with Identity and Parallel preconditioner: " << iter_difference << "\n";
    }

  }

  MPI_Finalize();
  return 0;
}

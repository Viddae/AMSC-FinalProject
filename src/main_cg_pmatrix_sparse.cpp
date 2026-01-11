#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <set>
#include <cctype>

#include <mpi.h>
#include <Eigen/Sparse>
#include <Eigen/Dense>

#include "cg_parallel.hpp"
#include "cg.hpp"
//#include "../Matrix.hpp"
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

// Read a real sparse matrix from a Matrix Market file (*.mtx) into an Eigen::SparseMatrix, and a mapping of its entries as triplets
// Supports "coordinate" format, "real" field, and "general" or "symmetric" symmetry.
template <typename Comparator>
bool readMatrixMarket(const std::string &filename,
                      Eigen::SparseMatrix<double, Eigen::RowMajor> &A, 
                      std::multiset<Eigen::Triplet<double>, Comparator> &orderedTriplets,
                      MPI_Comm comm)
{
  int rank;
  MPI_Comm_rank(comm, &rank);

  bool success = true;    // flag to indicate if there was an error at any point
  
  // initializations
  std::string line;
  int nrows = 0;    // number of rows of the matrix
  int ncols = 0;    // number of columns of the matrix
  int nnz   = 0;    // number of non-zero entries
  bool symmetric = false;

  std::vector<Eigen::Triplet<double>> trips;    // triplets to create the sparse matrix
  // indexes and values for broadcasting
  std::vector<int> rowIdx;  
  std::vector<int> colIdx;
  std::vector<double> valIdx;

  // only rank 0 will read the matrix and then it will broadcast the triplets to the others
  // to do so it needs to broadcast separately the sizes and the triplet data
  // NOTE: This broadcasts the full matrix to all ranks, which does not scale in memory.
  if (rank == 0)
  {
    std::ifstream in(filename);
    if (!in)
    {
      std::cerr << "Error: cannot open Matrix Market file " << filename << std::endl;
      success = false;
    }

    if (success)
    {
      // Read banner line
      if (!std::getline(in, line))
      {
        std::cerr << "Error: empty Matrix Market file\n";
        success = false;
      }
    }

    if (success)
    {
      if (line.rfind("%%MatrixMarket", 0) != 0)
      {
        std::cerr << "Error: not a Matrix Market file\n";
        success = false;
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

    if (success)
    {
      // Skip comment lines
      while (std::getline(in, line))
      {
        if (!line.empty() && line[0] != '%')
          break;
      }
      if (!in)
      {
        std::cerr << "Error: missing matrix size line\n";
        success = false;
      }
    }

    if (success)
    {
      // Size line: nrows ncols nnz
      std::istringstream iss(line);
      if (!(iss >> nrows >> ncols >> nnz))
      {
        std::cerr << "Error: cannot read matrix dimensions\n";
        success = false;
      }
    }

    if (success)
    {
      // read entries and fill triplets vector
      trips.reserve(static_cast<std::size_t>(symmetric ? 2 * nnz : nnz));

      int    i   = 0;
      int    j   = 0;
      double val = 0.0;

      for (int k = 0; k < nnz; ++k)
      {
        if (!(in >> i >> j >> val))
        {
          std::cerr << "Error: cannot read entry " << k << "\n";
          success = false;
          break;
        }
        if (!success)
          break;
        // convert from 1-based to 0-based
        int row = i - 1;
        int col = j - 1;
        trips.emplace_back(row, col, val);
        if (symmetric && row != col)
        {
          trips.emplace_back(col, row, val);
        }
      }
    }

    if (success)
    {
      // fill the index and value vectors for broadcasting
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

  // broadcast if there was an error
  MPI_Bcast(&success, 1, MPI_CXX_BOOL, 0, comm);

  if (!success)
  {
    return false;
  }

  // broadcast matrix dimensions and number of triplets
  std::array<int, 3> dimensions = {nrows, ncols, static_cast<int>(trips.size())};
  MPI_Bcast(dimensions.data(), 3, MPI_INT, 0, comm);

  nrows = dimensions[0];
  ncols = dimensions[1];
  const int totalTriplets = dimensions[2];

  rowIdx.resize(totalTriplets);
  colIdx.resize(totalTriplets);
  valIdx.resize(totalTriplets);

  MPI_Bcast(rowIdx.data(), totalTriplets, MPI_INT, 0, comm);
  MPI_Bcast(colIdx.data(), totalTriplets, MPI_INT, 0, comm);
  MPI_Bcast(valIdx.data(), totalTriplets, MPI_DOUBLE, 0, comm);

  // fill the triplets for ranks different from 0
  if (rank != 0)
  {
    trips.resize(static_cast<std::size_t>(totalTriplets));
    for (int idx = 0; idx < totalTriplets; ++idx)
    {
      trips.emplace_back(Eigen::Triplet<double>(rowIdx[idx], colIdx[idx], valIdx[idx]));
    }
  }

  // fill the ordered triplets multiset
  for (int idx = 0; idx < totalTriplets; ++idx)
  {
    orderedTriplets.insert(Eigen::Triplet<double>(rowIdx[idx], colIdx[idx], valIdx[idx]));
  }

  A.resize(nrows, ncols);
  A.setFromTriplets(trips.begin(), trips.end());
  A.makeCompressed();

  return true;
}

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);

  static constexpr int manager = 0; // rank 0 operates as manager

  auto tripletLess = [](const Eigen::Triplet<double> &a, const Eigen::Triplet<double> &b) {
    return a.row() < b.row();
  };

  MPI_Comm comm = MPI_COMM_WORLD;
  int      rank = 0;
  int      size = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);

  using SparseMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor>;
  using Vector       = Eigen::VectorXd;
  using Set = std::multiset<Eigen::Triplet<double>, decltype(tripletLess)>;

  SparseMatrix A_sp;
  Set orderedTriplets(tripletLess);

  bool success = true; // flag to indicate if there was an error

  if (rank == manager) 
  {
    if (argc != 2) 
    {
        std::cerr << "Usage: mpirun -np <num_procs> " << argv[0] << " <matrix_file.mtx>\n";
        success = false;
    }
  }
    
  // broadcast the status to all
  MPI_Bcast(&success, 1, MPI_CXX_BOOL, manager, MPI_COMM_WORLD);
    
  // all ranks must finalize
  if (!success) 
  {
    MPI_Finalize();
    return 0;
  }

  std::string filename = "../data/" + std::string(argv[1]);

  // rank 0 reads the matrix and broadcasts entries to the others
  if (!readMatrixMarket(filename, A_sp, orderedTriplets, comm))
  {
    if (rank == manager)
      std::cerr << "Failed to load matrix from " << filename << "\n";
    success = false;
  }

  // broadcast the status to all
  MPI_Bcast(&success, 1, MPI_CXX_BOOL, manager, MPI_COMM_WORLD);

  // all ranks must finalize
  if (!success) 
  {
    MPI_Finalize();
    return 0;
  }

  if (rank == manager)
  {
    if (A_sp.rows() != A_sp.cols())
    {
      std::cerr << "Error: matrix is not square\n";
      success = false;
    }
  }

  // broadcast the status to all
  MPI_Bcast(&success, 1, MPI_CXX_BOOL, manager, MPI_COMM_WORLD);
    
  // all ranks must finalize
  if (!success) 
  {
    MPI_Finalize();
    return 0;
  }

  const int n = static_cast<int>(A_sp.rows());
  if (rank == manager)
  {
    std::cout << "Loaded sparse matrix " << std::string(argv[1]) << " of size " << n << " x " << n
              << " with " << A_sp.nonZeros() << " non-zeros\n";
  }

  //Creating the preconditioner M 
  SparseMatrix M;
  SparseMatrix M_sp;
  Set M_triplets(tripletLess);

  apsc::ParallelSPAI spai;
  int max_nnz = 40;
  double tolerance = 1.0e-8;

  MPI_Barrier(comm);
  double t6 = MPI_Wtime();

  spai.parallel_preconditioner(A_sp, MPI_COMM_WORLD, max_nnz, tolerance);

  MPI_Barrier(comm);
  double t7 = MPI_Wtime();

  M = spai.get_M();

  //The use of CG requires a symmetrized preconditioner M_sp
  M_sp = 0.5 * (M + SparseMatrix(M.transpose()));

  //Only rank 0 set the triplets for the setup
  if(rank == manager)
  {
    for(int i = 0; i < M_sp.outerSize(); ++i)
      for(SparseMatrix::InnerIterator it(M_sp, i); it; ++it)
        M_triplets.emplace(it.row(), it.col(), it.value());
  }
  

  if(rank == manager)
  {
    const int m = static_cast<int>(M_sp.rows());
    std::cout << "Created preconditioner of size " << m << " x " << m
              << " with " << M_sp.nonZeros() << " non-zeros in " << (t7 - t6) << " seconds\n";
  }

  // Build parallel sparse matrix wrapper (base = Eigen::SparseMatrix)
  apsc::PMatrixSparse A_par;

  //MPI_Barrier(comm);
  //double t0 = MPI_Wtime();

  A_par.setup(A_sp, comm, orderedTriplets);

  //MPI_Barrier(comm);
  //double t1 = MPI_Wtime();

  //Build parallel sparse preconditioner matrix wrapper (base = Eigen::SparseMatrix)
  apsc::PMatrixSparse M_par;

  M_par.setup(M_sp, comm, M_triplets);


  //if (rank == 0)
  //  std::cout << "Time of PMatrixSparse setup = " << (t1 - t0) << " seconds\n";

  // Exact solution x* = [1, ..., 1]^T
  Vector x_exact = Vector::Ones(static_cast<int>(n));

  //MPI_Barrier(comm);
  //double t2 = MPI_Wtime();

  // Right-hand side b = A * x_exact (parallel mat-vec)
  Vector b = A_par * x_exact;
  
  //MPI_Barrier(comm);
  //double t3 = MPI_Wtime();

  //if (rank == 0)
  //  std::cout << "Time of multiplication = " << (t3 - t2) << " seconds\n";  

  auto compute_quality = [&](const Vector &x, double &rel_res, double &rel_err)
  {
    Vector Ax = A_par * x;     // MPI collective inside
    Vector r  = b - Ax;
    rel_res   = r.norm() / b.norm();
    rel_err   = (x - x_exact).norm() / x_exact.norm();
  };

  Vector x = Vector::Zero(n);
  int max_iter = 500;
  double tol = 1.0e-8;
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
  max_iter = 500;
  tol = 1.0e-8;
  error.clear();

  MPI_Barrier(comm);
  t0 = MPI_Wtime();

  flag = LinearAlgebra::CG_Parallel(A_par, x, b, x_exact, M_par, max_iter, tol, error);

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

  if(rank == manager)
  {
    std::ofstream file("preconditioned_cg_error.csv");
    file << "iteration, error\n";

    for(std::size_t i = 0; i < error.size(); ++i)
    file << i << ", " << error[i] << "\n";

    file.close();
  }

  iter_difference = iter_difference - max_iter;

  if (rank == manager)
  {
    std::cout << "\nIteration difference between CG with Identity and Parallel preconditioner: " << iter_difference << "\n";
  }

  MPI_Finalize();
  return 0;
}

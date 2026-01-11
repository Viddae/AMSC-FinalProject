#ifndef APSC_PMATRIX_SPARSE_HPP
#define APSC_PMATRIX_SPARSE_HPP

#include <iostream>
#include <vector>
#include "mpi_utils.hpp"   // for mpi_typeof()
#include <mpi.h>
#include <Eigen/Sparse>
#include <Eigen/Dense>

namespace apsc
{
// Parallel sparse matrix wrapper based on Eigen::SparseMatrix + MPI row partition
class PMatrixSparse
{
public:
  using Scalar       = double;
  using SparseMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor>;

  static constexpr int manager = 0; // rank 0 operates as manager

protected:
  SparseMatrix localMatrix;        // local sparse matrix (only rows handled by this rank)
  MPI_Comm     comm_;              // communicator
  int          rank_;     // MPI rank
  int          size_;     // MPI size
  int          nrows_;    // global rows used to separate the local rows
  int          ncols_;    // global cols used to resize
  int          rowStart_; // first row handled by this rank
  int          rowEnd_;   // one past the last row handled by this rank
  mutable Eigen::VectorXd localProduct; // local result of mat-vec
  mutable Eigen::VectorXd globalProduct; // global result of mat-vec
  std::vector<Eigen::Triplet<double>> localTriplets;  // vector of triplets used to create the local matrix
  std::vector<int> localRows;    // vector containing number of local rows per rank
  MPI_Datatype MPI_Scalar_Type = mpi_typeof(Scalar{});  // type of Scalar to get the corresponding MPI_Datatype

  public:
  /*!
   * The managing process (rank 0) partitions the rows of the global matrix
   *
   * @param A The global matrix
   * @param comm The MPI communicator
   * @param orderedTriplets The global matrix entries as triplets, ordered by rows, to be usable with all kinds of .mtx files ordering
   *
   * This is not the only way to create a parallel matrix. Alternatively,
   * all processes may directly build the local matrix, for instance reading
   * from a file. In this case, for the setup we need just the number of rows
   * and columns of the global matrix
   */
  template <typename Comparator>
  void setup(const SparseMatrix &A, MPI_Comm comm, const std::multiset<Eigen::Triplet<double>, Comparator> &orderedTriplets)
  {
    // NOTE: localTriplets is not cleared here; reusing the object will append stale entries.
    comm_ = comm;
    MPI_Comm_rank(comm_, &rank_);
    MPI_Comm_size(comm_, &size_);

    localRows.resize(size_);

    nrows_  = static_cast<int>(A.rows());
    ncols_  = static_cast<int>(A.cols());

    const int NNZ = static_cast<int>(orderedTriplets.size());           // total number of non-zeros
    const double targetNNZPerRank = static_cast<double>(NNZ) / size_;   // target non-zeros per rank

    // the rank 0 process will partition the rows of the global matrix
    if(rank_ == manager)
    {
      // count non-zeros per row by looping over the triplets and filling nnzPerRow by adding 1 for each element in that row
      std::vector<int> nnzPerRow(nrows_, 0);
      for (const auto& triplet : orderedTriplets)
      {
        nnzPerRow[triplet.row()]++;
      }
      
      // partition both rows and non-zeros
      int rankIndex = 0;
      int currentNNZ = 0;
      int countForThisRank = 0;
      int rowsForThisRank = 0;
      
      // loop over all rows
      for (int row = 0; row < nrows_; ++row)
      {

        int nnzThisRow = nnzPerRow[row];    // get number of non-zeros in this row
        
        // check if we should move to the next rank
        bool moveToNextRank = false;
        // if we are not at the last rank and and this rank has some rows assigned
        if (rankIndex < size_ - 1 && rowsForThisRank > 0)
        {
          double nextRankTarget = targetNNZPerRank * (rankIndex + 1);   // target non-zeros for the next rank
          // if adding this row exceeds the target for the next rank, move to next rank
          if (currentNNZ + nnzThisRow > nextRankTarget)
          {
            moveToNextRank = true;
          }
        }
        
        // move to next rank assigning the current row counts and resetting the counters
        if (moveToNextRank)
        {
          localRows[rankIndex] = rowsForThisRank;
          
          ++rankIndex;
          countForThisRank = 0;
          rowsForThisRank = 0;
        }
        
        // add this rows NNZ to current count for this rank and total count of non-zeros, and increment row count for this rank
        countForThisRank += nnzThisRow;
        currentNNZ += nnzThisRow;
        ++rowsForThisRank;
      }
      
      // complete last rank
      if (rankIndex < size_)
      {
        localRows[rankIndex] = rowsForThisRank;
        ++rankIndex;
      }
      
      // complete eventual empty ranks
      while (rankIndex < size_)
      {
        localRows[rankIndex] = 0;
        ++rankIndex;
      }
    }

    MPI_Bcast(localRows.data(), size_, MPI_INT, manager, comm_);    // broadcast the row distribution vector to all ranks

    // calculate rowStart_ and rowEnd_ based on the actual localRows distribution
    rowStart_ = 0;
    for (int i = 0; i < rank_; ++i)
    {
      rowStart_ += localRows[i];
    }
    rowEnd_ = rowStart_ + localRows[rank_];
    
    // get the local rows from the full matrix
    // this loops over all rows of the global matrix and the non-zeros in the rows assigned to this rank
    // for a total of NNZ/ranks + global rows
    // this is usually faster than looping over all triplets since NNZ >> rows
    for (int k = 0; k < A.outerSize(); ++k) 
    {
      if (k >= rowStart_ && k < rowEnd_)
      {
        for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(A, k); it; ++it)
        {
          int localRow = it.row() - rowStart_;    // local row index
          localTriplets.emplace_back(localRow, it.col(), it.value());
        }
      }
    }
    // build the local sparse matrix
    localMatrix.resize(localRows[rank_], ncols_);
    localMatrix.setFromTriplets(localTriplets.begin(), localTriplets.end());
    localMatrix.makeCompressed();
  }

  /*!
   * Performs the local matrix times vector product.
   *
   * @param x A global vector
   */
  Eigen::VectorXd matvec(const Eigen::VectorXd &x) const
  {
    // local product, by accessing the ranks localMatrix
    this->localProduct = this->localMatrix * x;

    // global result buffer
    globalProduct.resize(nrows_);
    
    // calculate the displaments of the rows for gathering
    std::vector<int> vecDisplacements(size_);
    vecDisplacements[0] = 0;

    for(int i = 1; i < size_; ++i)
    {
      vecDisplacements[i] = vecDisplacements[i-1] + localRows[i-1];
    }
    
    // all ranks participate and receive the full result
    MPI_Allgatherv(localProduct.data(), localProduct.size(), MPI_Scalar_Type, 
                   globalProduct.data(), localRows.data(), vecDisplacements.data(),
                   MPI_Scalar_Type, comm_);
    
    return globalProduct;
  }
};

// Free function operator* used by CG: y = A * x
inline Eigen::VectorXd
operator*(PMatrixSparse const &A, Eigen::VectorXd const &x)
{
  return A.matvec(x);
}

} // namespace apsc

#endif // APSC_PMATRIX_SPARSE_HPP

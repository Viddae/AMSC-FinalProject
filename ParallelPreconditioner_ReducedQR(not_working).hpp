#ifndef APSC_PARALLEL_PRECONDITIONER_SPAI_HPP
#define APSC_PARALLEL_PRECONDITIONER_SPAI_HPP

//*****************************************************************
// SPAI Algorithm (Sparse Aproximate Inverse)
//
// SPAI computes a sparse approximate inverse of A
//
// Each column m_k of M approximates the solution of:
//
// min || A*m_k - e_k ||_2
//
// The resulting preconditioner matrix M is replicated on all MPI ranks
// and can be used in subsequent parallel linear solver
//
//*****************************************************************

#include <Eigen/Sparse>
#include <mpi.h>
#include <vector>
#include <Eigen/Dense>
#include <algorithm>

namespace apsc
{

    class ParallelSPAI
    {
    public:
        using Scalar = double;
        using SparseMatrix = Eigen::SparseMatrix<Scalar, Eigen::RowMajor>;
        using Vector = Eigen::VectorXd;

    protected:
        SparseMatrix M_; // Preconditioner matrix

        MPI_Comm comm_; // Communicator
        int rank_;      // MPI rank
        int size_;      // MPI size

        int nrows_; // Global rows
        int ncols_; // Global cols

    public:
        /*!
         * Assembling the preconditioner
         *
         * @param A The Global Matrix of the system that we want to precondition
         * @param comm The MPI Communicator
         * @param max_nnz_ Set the maximum sparsity pattern of the preconditioner
         * @param tolerance_ Tolerance for the residual in SPAI Algorithm
         *
         */
        void parallel_preconditioner(const SparseMatrix &A_, MPI_Comm comm, int max_nnz_, double tolerance_)
        {
            comm_ = comm;
            MPI_Comm_rank(comm_, &rank_);
            MPI_Comm_size(comm_, &size_);

            nrows_ = static_cast<int>(A_.rows());
            ncols_ = static_cast<int>(A_.cols());

            // Column-major copy of A
            Eigen::SparseMatrix<Scalar, Eigen::ColMajor> Acol = A_;

            // Precompute column lists and norms to avoid repeated coeff lookups, likely every rank checks for all the columns
            std::vector<std::vector<int>> col_rows(ncols_);    // Rows with nonzero entries for each column
            std::vector<std::vector<Scalar>> col_vals(ncols_); // Nonzero values for those rows
            std::vector<Scalar> col_norm2(ncols_, 0.0);        // Squared 2-norm of each column

            for (int j = 0; j < ncols_; ++j)
            {
                for (Eigen::SparseMatrix<Scalar, Eigen::ColMajor>::InnerIterator it(Acol, j); it; ++it)
                {
                    col_rows[j].emplace_back(it.row());
                    col_vals[j].emplace_back(it.value());
                    col_norm2[j] += it.value() * it.value();
                }
            }

            Eigen::HouseholderQR<Eigen::MatrixXd> qr; // reused solver object (unpivoted)

            // row to position in I_k (filled per-iteration), faster than std::find
            std::vector<int> rowToPos(nrows_, -1);

            Vector local_residual(nrows_); // r_k = A * m_k - e_k
            Vector m_k(nrows_);            // k-th column of the preconditioner

            // Triplets used to assemble the sparse matrix M
            std::vector<Eigen::Triplet<Scalar>> M_triplets;

            //*****************************************************************
            //
            // Each MPI process builds a subset of the columns of M
            // (distribution of columns among ranks)
            //
            //*****************************************************************

            for (int k = rank_; k < ncols_; k += size_)
            {
                // Set of column indices defining the current sparsity pattern of m_k
                std::vector<int> J_k; // Indices of nonzeros in m_k
                std::vector<int> I_k; // Indices of rows corresponding to nonzeros in m_k
                J_k.emplace_back(k);  // Diagonal entry

                std::vector<char> in_J_k(ncols_, 0); // Marker to find quickly if a column is in J_k
                in_J_k[k] = 1;
                std::vector<char> in_I_k(nrows_, 0); // Marker to find quickly if a row is in I_k

                // Extract the row indices corresponding to nonzeros in column k of Acol
                for (Eigen::SparseMatrix<Scalar, Eigen::ColMajor>::InnerIterator it(Acol, k); it; ++it)
                {
                    I_k.emplace_back(it.row());
                    in_I_k[it.row()] = 1;
                }

                // Ensure I_k contains at least the diagonal entry
                if (!in_I_k[k])
                {
                    I_k.emplace_back(k);
                    in_I_k[k] = 1;
                }

                // Initial approximation of m_k (Diagonal)
                m_k.setZero();
                Scalar A_kk = Acol.coeff(k, k);
                if (A_kk != 0)
                    m_k(k) = 1.0 / A_kk;

                local_residual.setZero();
                Scalar res_norm2 = 0.0;

                for (int i : I_k)
                {
                    Scalar val = m_k(k) * Acol.coeff(i, k);
                    if (i == k)
                        val -= 1.0;
                    // Initial residual r_k
                    local_residual(i) = val;

                    // Compute || r_k ||_2^2 only on the rows in I_k
                    res_norm2 += local_residual(i) * local_residual(i);
                }

                //*****************************************************************
                // SPAI Algorithm (Sparse Aproximate Inverse)
                //
                // Iterating until the residual norm is small enough
                // or the maximum number of nonzeros is reached
                //
                //*****************************************************************

                //Create flag to check if it's the first iteration
                bool first_iteration = true;

                //Create the Q and R matrices for QR update
                Eigen::MatrixXd Qold;
                Eigen::MatrixXd Rold;
                Eigen::VectorXd c_target;

                //Previous sizes of the least-squares problem
                int old_nRowsI = 0;
                int old_nColsJ = 0;

                while (res_norm2 > tolerance_ * tolerance_ && J_k.size() < static_cast<std::size_t>(max_nnz_))
                {
                    // Find the index i_max corresponding to the largest residual entry
                    int i_max = 0;
                    Scalar max_val = 0.0;

                    // Scan only the rows in I_k to find the maximum residual entry, because others are zero
                    for (int i : I_k)
                    {
                        Scalar val = std::abs(local_residual(i));
                        if (val > max_val)
                        {
                            max_val = val;
                            i_max = i;
                        }
                    }

                    // Column index for the best column to add to the sparsity pattern
                    int new_col = -1;

                    Scalar rho_j = res_norm2; // best_rho initialized to current residual norm

                    // Scan all columns of A corresponding to nonzeros in row i_max
                    for (SparseMatrix::InnerIterator it(A_, i_max); it; ++it)
                    {
                        int j = it.col();

                        // Skip column already in sparsity pattern
                        if (in_J_k[j])
                            continue;

                        // Use references to precomputed data for better readability
                        const auto &cRow = col_rows[j];  // reference rows with nonzeros in column j
                        const auto &cVals = col_vals[j]; // corresponding nonzero values
                        Scalar den = col_norm2[j];       // squared 2-norm of column j

                        if (den <= 0.0)
                            continue;

                        // Compute r_k^T * A(:,j) restricted to rows in I_k
                        Scalar num = 0.0;
                        for (std::size_t t = 0; t < cRow.size(); ++t)
                        {
                            int row = cRow[t];

                            // These rows have 0 in A(:,j)
                            if (!in_I_k[row])
                                continue;

                            num += local_residual(row) * cVals[t]; // r_k^T * A(:,j)
                        }

                        // best_rho_j = res_norm2 - (num*num)/den
                        Scalar best_rho_j = res_norm2 - (num * num) / den;
                        if (best_rho_j < rho_j)
                        {
                            rho_j = best_rho_j;
                            new_col = j;
                        }
                    }

                    // If no column improves the residual -> stop
                    if (new_col == -1)
                        break;
                    else
                    {
                        // Add the new column to the sparsity pattern
                        J_k.emplace_back(new_col);
                        in_J_k[new_col] = 1;
                    }

                    // Update the set I_k adding the rows corresponding to nonzeros in column new_col of Acol
                    for (Eigen::SparseMatrix<Scalar, Eigen::ColMajor>::InnerIterator it(Acol, new_col); it; ++it)
                    {
                        int row = it.row();
                        if (!in_I_k[row])
                        {
                            I_k.emplace_back(row);
                            in_I_k[row] = 1;
                        }
                    }

                    //*****************************************************************
                    //
                    // Build the matrix C = A(I_k, J_k) and solve the least-squares problem
                    // min || A(I_k, J_k)*x - e_I_k ||_2
                    //
                    //*****************************************************************

                    if (first_iteration)
                    {
                        // Build C = A(I_k, J_k) using cached column data and the row->position map
                        std::size_t nRowsI = I_k.size();
                        std::size_t nColsJ = J_k.size();

                        // Allocate small working buffers sized to the current subproblem.
                        Eigen::MatrixXd C(static_cast<int>(nRowsI), static_cast<int>(nColsJ));
                        C.setZero();

                        // Fill rowToPos map for quick lookup
                        for (std::size_t idx = 0; idx < nRowsI; ++idx)
                            rowToPos[I_k[idx]] = static_cast<int>(idx); // map row index to position in I_k

                        for (std::size_t c = 0; c < nColsJ; ++c)
                        {
                            int col = J_k[c];
                            const auto &cRow = col_rows[col];
                            const auto &cVals = col_vals[col];

                            for (std::size_t r = 0; r < cRow.size(); ++r)
                            {
                                int row = cRow[r];
                                int pos = rowToPos[row];
                                if (pos != -1)
                                    C(pos, static_cast<int>(c)) = cVals[r];
                            }
                        }

                        // Build e_I_k in a right-hand-side vector sized to nRowsI
                        Eigen::VectorXd ebuf(static_cast<int>(nRowsI));
                        ebuf.setZero();
                        for (std::size_t r = 0; r < nRowsI; ++r)
                            ebuf(static_cast<int>(r)) = (I_k[r] == k ? 1.0 : 0.0);

                        // Solve with QR solver
                        qr.compute(C);

                        //Extract the upper triangular R matrix
                        Rold = qr.matrixQR().block(0, 0, static_cast<int>(nColsJ), static_cast<int>(nColsJ)).triangularView<Eigen::Upper>();
                        
                        //Extract Q matrix
                        Qold = qr.householderQ();

                        //Initialize c_target
                        c_target = Qold.transpose() * ebuf;

                        old_nRowsI = static_cast<int>(nRowsI);
                        old_nColsJ = static_cast<int>(nColsJ);

                        // Solve the least-squares problem
                        Eigen::VectorXd x = Rold.triangularView<Eigen::Upper>().solve(c_target.head(nColsJ));

                        // Update m_k
                        m_k.setZero();
                        for (std::size_t c = 0; c < nColsJ; ++c)
                            m_k(J_k[c]) = x(static_cast<int>(c));

                        // Update the residual r_k = A * m_k - e_k restricted to I_k using cached columns
                        // reuse ebuf as accumulator for A(I_k, :) * m_k
                        ebuf.setZero();
                        for (std::size_t c = 0; c < nColsJ; ++c)
                        {
                            int col = J_k[c];
                            const auto &cRow = col_rows[col];
                            const auto &cVals = col_vals[col];
                            Scalar m_j = m_k(col);
                            for (std::size_t r = 0; r < cRow.size(); ++r)
                            {
                                int row = cRow[r];
                                int pos = rowToPos[row];
                                if (pos != -1)
                                    ebuf(pos) += cVals[r] * m_j; // now ebuf contains the left side of the residual
                            }
                        }

                        // Write back local_residual for rows in I_k
                        res_norm2 = 0.0;
                        for (std::size_t r = 0; r < nRowsI; ++r)
                        {
                            int row = I_k[r];
                            local_residual(row) = ebuf(static_cast<int>(r)) - (row == k ? 1.0 : 0.0);
                            res_norm2 += local_residual(row) * local_residual(row);
                        }

                        first_iteration = false;
                    }
                    else
                    {
                        //Get the new sizes for I_k and J_k
                        std::size_t nRowsI = I_k.size();
                        std::size_t nColsJ = J_k.size();

                        //Update rowToPos map for quick lookup
                        for (std::size_t idx = old_nRowsI; idx < nRowsI; ++idx)
                            rowToPos[I_k[idx]] = static_cast<int>(idx); // map row index to position in I_k

                        //Add new rows to Qold
                        Eigen::MatrixXd Qnew = Eigen::MatrixXd::Identity(nRowsI, nRowsI);   //Start from identity
                        Qnew.topLeftCorner(old_nRowsI, old_nRowsI) = Qold; //Copy old Q into Qnew
                        
                        //Create the new top and bottom part of A
                        Eigen::VectorXd a_newCol = Eigen::VectorXd::Zero(old_nRowsI);
                        Eigen::VectorXd a_newRow = Eigen::VectorXd::Zero(nRowsI - old_nRowsI);

                        //Fill a_newCol and a_newRow
                        for (Eigen::SparseMatrix<Scalar, Eigen::ColMajor>::InnerIterator it(Acol, J_k.back()); it; ++it)
                        {
                            int row = it.row();
                            int pos = rowToPos[row];
                            if (pos != -1)
                            {
                                if (pos < old_nRowsI)
                                    a_newCol(pos) = it.value();
                                else
                                    a_newRow(pos - old_nRowsI) = it.value();
                            }
                        }

                        //Create B1 = Qold^T * a_newCol
                        Eigen::VectorXd B1 = Qold.transpose() * a_newCol;

                        Scalar r_new_diag = 0.0;

                        if (static_cast<int>(nRowsI) > old_nRowsI)
                        {
                            //Factorize the new rows
                            Eigen::HouseholderQR<Eigen::MatrixXd> qr_update(a_newRow); 

                            r_new_diag = qr_update.matrixQR()(0,0);
                            
                            Eigen::MatrixXd Q_newRows = qr_update.householderQ(); 

                            //Update Qnew
                            Qnew.bottomRightCorner(nRowsI - old_nRowsI, nRowsI - old_nRowsI) = Q_newRows;

                            //Build e_I_k in a right-hand-side vector sized to nRowsI - old_nRowsI
                            Eigen::VectorXd e_new_part = Eigen::VectorXd::Zero(nRowsI - old_nRowsI);
                            for (std::size_t i = 0; i < nRowsI - old_nRowsI; ++i)
                                e_new_part(static_cast<int>(i)) = (I_k[i + old_nRowsI] == k ? 1.0 : 0.0);

                            //Get the new piece of the right-hand side = Q_newRows^T * e_new_part
                            Eigen::VectorXd c_new = qr_update.householderQ().transpose() * e_new_part;

                            //Append c_new to c_target
                            c_target.conservativeResize(nRowsI);
                            c_target.tail(nRowsI - old_nRowsI) = c_new;
                        } 
                        else
                        {
                            //No new rows added, just compute r_new_diag
                            r_new_diag = 0.0;
                        }

                        //Update Rold
                        Eigen::MatrixXd Rnew = Eigen::MatrixXd::Zero(nColsJ, nColsJ);

                        Rnew.topLeftCorner(old_nColsJ, old_nColsJ) = Rold;                  //Copy old R into Rnew

                        Rnew.block(0, old_nColsJ, old_nColsJ, 1) = B1.head(old_nColsJ);     //New column except diagonal

                        Rnew(old_nColsJ, old_nColsJ) = r_new_diag;                          //New diagonal entry

                        //Solve the updated least-squares problem
                        Eigen::VectorXd x = Rnew.triangularView<Eigen::Upper>().solve(c_target.head(nColsJ));

                        // Update m_k  
                        m_k.setZero();
                        for (std::size_t c = 0; c < nColsJ; ++c)
                            m_k(J_k[c]) = x(static_cast<int>(c));

                        // Update the residual r_k = A * m_k - e_k restricted to I_k using cached columns
                        // Create a new vector as accumulator for A(I_k, :) * m_k
                        Eigen::VectorXd acc = Eigen::VectorXd::Zero(nRowsI);
                        for (std::size_t c = 0; c < nColsJ; ++c)
                        {
                            int col = J_k[c];
                            const auto &cRow = col_rows[col];
                            const auto &cVals = col_vals[col];
                            Scalar m_j = m_k(col);

                            for (std::size_t r = 0; r < cRow.size(); ++r)
                            {
                                int row = cRow[r];
                                int pos = rowToPos[row];
                                if (pos != -1)
                                    acc(pos) += cVals[r] * m_j; // acc contains the left side of the residual
                            }
                        }

                        // Write back local_residual for rows in I_k
                        res_norm2 = 0.0;
                        for (std::size_t r = 0; r < nRowsI; ++r)
                        {
                            int row = I_k[r];
                            local_residual(row) = acc(static_cast<int>(r)) - (row == k ? 1.0 : 0.0);
                            res_norm2 += local_residual(row) * local_residual(row);
                        }

                        //Update states for next iteration
                        Qold = Qnew;
                        Rold = Rnew;
                        old_nRowsI = static_cast<int>(nRowsI);
                        old_nColsJ = static_cast<int>(nColsJ);

                    }
                }

                // Store the nnz entries of column k in triplet format
                for (int j : J_k)
                {
                    const Scalar val = m_k(j);
                    if (val != 0.0)
                        M_triplets.emplace_back(j, k, val);
                }
                
                // Reset rowToPos
                for (int i : I_k) 
                    rowToPos[i] = -1;
            }

            // Local storage of triplet data
            std::vector<int> rows, cols;
            std::vector<Scalar> values;

            // Extract row indices, column indices and values from local triplets
            for (const auto &t : M_triplets)
            {
                rows.emplace_back(t.row());
                cols.emplace_back(t.col());
                values.emplace_back(t.value());
            }

            // Number of nnz owned by the current MPI process
            int local_nnz = static_cast<int>(rows.size());

            // Array containing the number of nnz contributed by each rank
            std::vector<int> recv_counts;
            recv_counts.resize(size_);

            // Gather the number of local nnz from all MPI processes
            MPI_Allgather(&local_nnz, 1, MPI_INT, recv_counts.data(), 1, MPI_INT, comm_);

            // Compute displacement for MPI_Allgatherv and total number of nnz
            std::vector<int> displacement;
            int total_nnz = 0;

            displacement.resize(size_);
            displacement[0] = 0;
            for (int p = 0; p < size_; ++p)
            {
                if (p > 0)
                    displacement[p] = displacement[p - 1] + recv_counts[p - 1];

                total_nnz += recv_counts[p];
            }

            // Allocate global arrays for rows, columns, and values
            std::vector<int> rows_all, cols_all;
            std::vector<Scalar> values_all;

            rows_all.resize(total_nnz);
            cols_all.resize(total_nnz);
            values_all.resize(total_nnz);

            // Gather all triplet components from all MPI processes
            MPI_Allgatherv(rows.data(), local_nnz, MPI_INT,
                           rows_all.data(),
                           recv_counts.data(),
                           displacement.data(), MPI_INT,
                           comm_);

            MPI_Allgatherv(cols.data(), local_nnz, MPI_INT,
                           cols_all.data(),
                           recv_counts.data(),
                           displacement.data(), MPI_INT,
                           comm_);

            MPI_Allgatherv(values.data(), local_nnz, MPI_DOUBLE,
                           values_all.data(),
                           recv_counts.data(),
                           displacement.data(), MPI_DOUBLE,
                           comm_);

            // Reconstruct the global triplet list from gathered data
            std::vector<Eigen::Triplet<Scalar>> all_triplets;
            all_triplets.reserve(static_cast<std::size_t>(total_nnz));

            for (int i = 0; i < total_nnz; ++i)
                all_triplets.emplace_back(rows_all[i], cols_all[i], values_all[i]);

            // Assemble the global sparse preconditioner matrix M
            //(replicated on all processes)

            M_.resize(nrows_, ncols_);
            M_.setFromTriplets(all_triplets.begin(), all_triplets.end());
            M_.makeCompressed();
        }

        /*!
         * Return a constant reference to the SPAI preconditioner matrix
         *
         * @return Constant reference to the sparse preconditioner
         *
         */

        const SparseMatrix &get_M() const
        {
            return M_;
        }
    };
} // namespace apsc

#endif // APSC_PARALLEL_PRECONDITIONER_SPAI_HPP

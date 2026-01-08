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
#include <cmath>


namespace apsc
{

class ParallelSPAI
{
    public:

        using Scalar = double;
        using SparseMatrix = Eigen::SparseMatrix<Scalar, Eigen::RowMajor>;
        using Vector = Eigen::VectorXd;

    protected:

        SparseMatrix M_; //Preconditioner matrix

        MPI_Comm comm_; //Communicator
        int rank_; // MPI rank
        int size_; // MPI size

        int nrows_; //Global rows
        int ncols_; //Global cols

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

            //Column-major copy of A
            Eigen::SparseMatrix<Scalar, Eigen::ColMajor> Acol = A_;

            /*
            //Setting the initial sparsity pattern as Diagonal
            std::vector<Eigen::Triplet<Scalar>> triplets;

            //Initialize M with the inverse of the diagonal of A
            for( int j = 0 ; j < ncols_; ++j)
            {
                Scalar A_jj = Acol.coeff(j,j);
                if(A_jj != 0)
                    triplets.emplace_back(j, j, 1.0 / A_jj);
            }

            M_.resize(nrows_, ncols_);
            M_.setFromTriplets(triplets.begin(), triplets.end());
            M_.makeCompressed();

            */

            Vector local_residual(nrows_);  // r_k = A * m_k - e_k
            Vector m_k(nrows_);             // k-th column of the preconditioner
            //Vector e_k(nrows_);             // Canonical basis vector e_k

            // Triplets used to assemble the sparse matrix M
            std::vector<Eigen::Triplet<Scalar>> M_triplets;

            //*****************************************************************
            //
            // Each MPI process builds a subset of the columns of M 
            // (distribution of columns among ranks)
            //
            //*****************************************************************

            for( int k = rank_; k < ncols_; k += size_)
            {
                //Set of column indices defining the current sparsity pattern of m_k
                std::vector<int> J_k;   // Indices of nonzeros in m_k
                std::vector<int> I_k;   // Indices of rows corresponding to nonzeros in m_k
                J_k.emplace_back(k);    // Diagonal entry

                std::vector<char> in_J_k(ncols_, 0); //Marker to find quickly if a column is in J_k
                in_J_k[k] = 1;
                std::vector<char> in_I_k(nrows_, 0); //Marker to find quickly if a row is in I_k

                //Extract the row indices corresponding to nonzeros in column k of Acol
                for(Eigen::SparseMatrix<Scalar, Eigen::ColMajor>::InnerIterator it(Acol, k); it; ++it)
                {
                    I_k.emplace_back(it.row());
                    in_I_k[it.row()] = 1;
                }

                //Ensure I_k contains at least the diagonal entry
                if (!in_I_k[k])
                {
                    I_k.emplace_back(k);
                    in_I_k[k] = 1;
                }

                //Canonical basis vector
                //e_k.setZero();
                //e_k(k) = 1.0;

                //Initial approximation of m_k (Diagonal)
                m_k.setZero();
                Scalar A_kk = Acol.coeff(k,k);
                if(A_kk != 0)
                    m_k(k) = 1.0 / A_kk;

                local_residual.setZero();
                Scalar res_norm2 = 0.0;

                for(int i : I_k)
                {
                    Scalar val = m_k(k) * Acol.coeff(i,k);
                    if(i == k)
                        val -= 1.0;
                    //Initial residual r_k
                    local_residual(i) = val;

                    //Compute || r_k ||_2^2 only on the rows in I_k
                    res_norm2 += local_residual(i) * local_residual(i);
                }

                //*****************************************************************
                // SPAI Algorithm (Sparse Aproximate Inverse)
                //
                // Iterating until the residual norm is small enough
                // or the maximum number of nonzeros is reached
                //
                //*****************************************************************

                while(res_norm2 > tolerance_*tolerance_ && J_k.size() < static_cast<std::size_t>(max_nnz_))
                {
                    //Find the index i_max corresponding to the largest residual entry
                    int i_max = 0;
                    Scalar max_val = 0.0;

                    //Scan only the rows in I_k to find the maximum residual entry, because others are zero
                    for(int i : I_k)
                    {
                        Scalar val = std::abs(local_residual(i));   
                        if(val > max_val)
                        {
                            max_val = val;
                            i_max = i;
                        }
                    }

                    //Column index for the best column to add to the sparsity pattern
                    int new_col = -1;

                    Scalar rho_j = res_norm2;   // best_rho initialized to current residual norm

                    //Scan all columns of A corresponding to nonzeros in row i_max
                    for(SparseMatrix::InnerIterator it(A_, i_max); it; ++it)
                    {
                        int j = it.col();

                        //Skip column already in sparsity pattern
                        if(in_J_k[j])
                            continue;

                        Scalar num = 0.0;           // numerator for mu_j calculation
                        Scalar den = 0.0;           // denominator for mu_j calculation

                        //Compute r_k^T * A(:,j) and || A(:,j) ||_2^2 restricted to rows in I_k
                        for (Eigen::SparseMatrix<Scalar, Eigen::ColMajor>::InnerIterator it2(Acol, j); it2; ++it2)
                        {
                            int row = it2.row();

                            //These rows have 0 in A(:,j)
                            if (!in_I_k[row])
                                continue;

                            //Calculate contributions of rows
                            num += local_residual(row) * it2.value();   // r_k^T * A(:,j)
                            den += it2.value() * it2.value();           // || A(:,j) ||_2^2
                        }

                        if (den > 0.0)
                        {
                            //best_rho_j = res_norm2 - (num*num)/den
                            Scalar best_rho_j = res_norm2 - (num * num) / den;
                            if (best_rho_j < rho_j)
                            {
                                rho_j = best_rho_j;
                                new_col = j;
                            }
                        }
                    }

                    //If no column improves the residual -> stop
                    if(new_col == -1)
                        break;
                    else
                    {
                        //Add the new column to the sparsity pattern
                        J_k.emplace_back(new_col);
                        in_J_k[new_col] = 1;
                    }

                    //Update the set I_k adding the rows corresponding to nonzeros in column new_col of Acol
                    for (Eigen::SparseMatrix<Scalar, Eigen::ColMajor>::InnerIterator it(Acol, new_col); it; ++it)
                    {
                        int row = it.row();
                        if(!in_I_k[row])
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
                    
                    Eigen::MatrixXd C(I_k.size(), J_k.size());

                    for(std::size_t c = 0; c < J_k.size(); ++c)
                    {
                        int col = J_k[c];
                        for( std::size_t r = 0; r < I_k.size(); ++r)
                        {
                            int row = I_k[r];
                            C(r,c) = Acol.coeff(row,col);
                        }
                    }

                    Vector e_I_k(I_k.size());
                    for( std::size_t r = 0; r < I_k.size(); ++r)
                    {
                        int row = I_k[r];
                        e_I_k(r) = (row == k ? 1.0 : 0.0); //e_k(row);
                    }

                    //Solve the problem using QR factorization || C*x - e_I_k ||_2 where x is the vector of nonzeros of m_k
                    Vector x = C.colPivHouseholderQr().solve(e_I_k);

                    //Update m_k
                    m_k.setZero();
                    for( std::size_t c = 0; c < J_k.size(); ++c)
                        m_k(J_k[c]) = x(c);

                    //Update the residual, r_k = A * m_k - e_k;
                    for (int i : I_k)
                    {
                        Scalar sum = 0.0;
                        for (int j : J_k)
                            sum += Acol.coeff(i, j) * m_k(j);

                        local_residual(i) = sum - (i==k ? 1.0 : 0.0);
                    }

                    //Recompute || r_k ||_2^2 only on the rows in I_k
                    res_norm2 = 0.0;
                    for(int i : I_k)
                        res_norm2 += local_residual(i) * local_residual(i);
                }

                //Store the nnz entries of column k in triplet format
                /*for( int i = 0; i < nrows_; ++i)
                {
                    if(m_k(i) != 0.0)
                        M_triplets.emplace_back(i, k, m_k(i));
                }*/
                for (int j : J_k)
                {
                    const Scalar val = m_k(j);
                    if (val != 0.0)
                        M_triplets.emplace_back(j, k, val);
                }
            }

            //Local storage of triplet data
            std::vector<int> rows, cols;
            std::vector<Scalar> values;

            //Extract row indices, column indices and values from local triplets
            for(const auto &t : M_triplets)
            {
                rows.emplace_back(t.row());
                cols.emplace_back(t.col());
                values.emplace_back(t.value());
            }

            //Number of nnz owned by the current MPI process
            int local_nnz = static_cast<int>(rows.size());

            //Array containing the number of nnz contributed by each rank
            std::vector<int> recv_counts;
            recv_counts.resize(size_);

            //Gather the number of local nnz from all MPI processes
            MPI_Allgather(&local_nnz, 1, MPI_INT, recv_counts.data(), 1, MPI_INT, comm_);

            //Compute displacement for MPI_Allgatherv and total number of nnz
            std::vector<int> displacement;
            int total_nnz = 0;
            
            displacement.resize(size_);
            displacement[0] = 0;
            for(int p = 0; p < size_; ++p)
            {
                if(p > 0)
                    displacement[p] = displacement[p-1] + recv_counts[p-1];

                total_nnz += recv_counts[p];
            }

            //Allocate global arrays for rows, columns, and values
            std::vector<int> rows_all, cols_all;
            std::vector<Scalar> values_all;
            
            rows_all.resize(total_nnz);
            cols_all.resize(total_nnz);
            values_all.resize(total_nnz);           

            //Gather all triplet components from all MPI processes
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
            
            //Reconstruct the global triplet list from gathered data
            std::vector<Eigen::Triplet<Scalar>> all_triplets;
            all_triplets.reserve(static_cast<std::size_t>(total_nnz));

            for(int i = 0; i < total_nnz; ++i)
                all_triplets.emplace_back(rows_all[i], cols_all[i], values_all[i]);

            //Assemble the global sparse preconditioner matrix M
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

#endif
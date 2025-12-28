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

            //Setting the initial sparsity pattern as Diagonal
            std::vector<Eigen::Triplet<Scalar>> triplets;

            for( int j = 0 ; j < ncols_; ++j)
            {
                Scalar a_jj = A_.coeff(j,j);
                if(a_jj != 0)
                    triplets.emplace_back(j, j, 1.0 / a_jj);
            }

            M_.resize(nrows_, ncols_);
            M_.setFromTriplets(triplets.begin(), triplets.end());
            M_.makeCompressed();

            Vector local_residual(nrows_); //r_k = A * m_k - e_k
            Vector m_k(nrows_); // k-th column of the preconditioner
            Vector e_k(nrows_); // Canonical basis vector e_k

            //Triplets used to assemble the sparse matrix M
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
                std::vector<int> J_k;
                J_k.emplace_back(k); // Diagonal entry

                //Canonical basis vector
                e_k.setZero();
                e_k(k) = 1.0;

                //Initial approximation of m_k
                m_k = M_.coeff(k,k) * e_k;
                
                //Initial residual r_k
                local_residual = A_ * m_k - e_k;

                //*****************************************************************
                // SPAI Algorithm (Sparse Aproximate Inverse)
                //
                // Iterating until the residual norm is small enough
                // or the maximum number of nonzeros is reached
                //
                //*****************************************************************

                while(local_residual.norm() > tolerance_ && J_k.size() < static_cast<std::size_t>(max_nnz_))
                {
                    //Find the index i_max corresponding to the largest residual entry

                    int i_max = 0;
                    Scalar max_val = 0.0;

                    for( int i = 0; i < nrows_; ++i)
                    {
                        Scalar val = std::abs(local_residual(i));
                        if(val > max_val)
                        {
                            max_val = val;
                            i_max = i;
                        }
                    }

                    int new_col = -1;
                    
                    //Squared norm of the current residual 
                    Scalar r2 = local_residual.squaredNorm();
                    Scalar rho_j = r2;

                    //Scan all columns j such that A(i_max, j) != 0

                    for(SparseMatrix::InnerIterator it(A_, i_max); it; ++it)
                    {
                        int j = it.col();

                        //Skip column already in sparsity pattern
                        if(std::find(J_k.begin(), J_k.end(), j) != J_k.end())
                            continue;

                        Scalar best_rho_j = 0.0;
                        Scalar mu_j;
                        Vector col_j(nrows_);

                        for( int i = 0; i < nrows_; ++i)
                        {
                            col_j(i) = A_.coeff(i,j); 
                        }

                        //Compute the optimal rho_j
                        if(col_j.squaredNorm() != 0)
                        {
                            mu_j = - (local_residual.dot(col_j))/(col_j.squaredNorm());
                            best_rho_j = (r2) + (mu_j * local_residual.dot(col_j));
                        }

                        //Select the column providing the largest residual reduction
                        if(best_rho_j < rho_j)
                        {
                            rho_j = best_rho_j;
                            new_col = j;
                        }
                    }

                    //If no column improves the residual -> stop
                    if(new_col == -1)
                        break;
                    else
                        J_k.emplace_back(new_col);

                    //*****************************************************************
                    //
                    // Build the matrix C = A(:, J_k) and solve the least-squares problem
                    // min || A(:, J_k)*x - e_k ||_2
                    //
                    //*****************************************************************
                    
                    Eigen::MatrixXd C(nrows_, J_k.size());

                    for(std::size_t c = 0; c < J_k.size(); ++c)
                    {
                        int j = J_k[c];
                        for( int i = 0; i < nrows_; ++i)
                            C(i,c) = A_.coeff(i,j);
                    }

                    //Solve the problem using QR factorization
                    Vector x = C.colPivHouseholderQr().solve(e_k);

                    //Update m_k
                    m_k.setZero();
                    for( std::size_t c = 0; c < J_k.size(); ++c)
                        m_k(J_k[c]) = x(c);

                    //Update the residual
                    local_residual = A_ * m_k - e_k;


                }

                //Store the nnz entries of column k in triplet format
                for( int i = 0; i < nrows_; ++i)
                {
                    if(m_k(i) != 0.0)
                        M_triplets.emplace_back(i, k, m_k(i));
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

}

#endif
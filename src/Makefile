CXX      ?= g++
CXXFLAGS ?= -std=c++17 -fopenmp

MPICXX      ?= mpic++
MPICXXFLAGS ?= -std=c++17 -fopenmp

# -I.  per gli header nella cartella corrente (src)
# -I.. per cg.hpp, Matrix.hpp, PMatrix*.hpp nella cartella superiore
# -I/usr/include/eigen3 per Eigen
CPPFLAGS ?= -O3 -Wall -pedantic -I. -I.. -I/usr/include/eigen3

LDLIBS   ?=
RM       ?= rm -f

EXEC = main_cg_dense main_matrix main_cg_pmatrix main_cg_pmatrix_sparse \
       main_iterative_dense main_iterative_pmatrix main_iterative_pmatrix_sparse \
       main_iterative_dense_merged main_iterative_pmatrix_merged main_iterative_pmatrix_sparse_merged

all: $(EXEC)

# --- Compile rules ---

main_cg_dense.o: main_cg_dense.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

main_matrix.o: main_matrix.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

main_cg_pmatrix.o: main_cg_pmatrix.cpp
	$(MPICXX) $(CPPFLAGS) $(MPICXXFLAGS) -c $< -o $@

main_cg_pmatrix_sparse.o: main_cg_pmatrix_sparse.cpp
	$(MPICXX) $(CPPFLAGS) $(MPICXXFLAGS) -c $< -o $@

main_iterative_dense.o: main_iterative_dense.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

main_iterative_pmatrix.o: main_iterative_pmatrix.cpp
	$(MPICXX) $(CPPFLAGS) $(MPICXXFLAGS) -c $< -o $@

main_iterative_pmatrix_sparse.o: main_iterative_pmatrix_sparse.cpp
	$(MPICXX) $(CPPFLAGS) $(MPICXXFLAGS) -c $< -o $@

main_iterative_dense_merged.o: main_iterative_dense_merged.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

main_iterative_pmatrix_merged.o: main_iterative_pmatrix_merged.cpp
	$(MPICXX) $(CPPFLAGS) $(MPICXXFLAGS) -c $< -o $@

main_iterative_pmatrix_sparse_merged.o: main_iterative_pmatrix_sparse_merged.cpp
	$(MPICXX) $(CPPFLAGS) $(MPICXXFLAGS) -c $< -o $@

# --- Link rules ---

main_cg_dense: main_cg_dense.o
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ $(LDLIBS) -o $@

main_matrix: main_matrix.o
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ $(LDLIBS) -o $@

main_cg_pmatrix: main_cg_pmatrix.o
	$(MPICXX) $(CPPFLAGS) $(MPICXXFLAGS) $^ $(LDLIBS) -o $@

main_cg_pmatrix_sparse: main_cg_pmatrix_sparse.o
	$(MPICXX) $(CPPFLAGS) $(MPICXXFLAGS) $^ $(LDLIBS) -o $@

main_iterative_dense: main_iterative_dense.o
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ $(LDLIBS) -o $@

main_iterative_pmatrix: main_iterative_pmatrix.o
	$(MPICXX) $(CPPFLAGS) $(MPICXXFLAGS) $^ $(LDLIBS) -o $@

main_iterative_pmatrix_sparse: main_iterative_pmatrix_sparse.o
	$(MPICXX) $(CPPFLAGS) $(MPICXXFLAGS) $^ $(LDLIBS) -o $@

main_iterative_dense_merged: main_iterative_dense_merged.o
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ $(LDLIBS) -o $@

main_iterative_pmatrix_merged: main_iterative_pmatrix_merged.o
	$(MPICXX) $(CPPFLAGS) $(MPICXXFLAGS) $^ $(LDLIBS) -o $@

main_iterative_pmatrix_sparse_merged: main_iterative_pmatrix_sparse_merged.o
	$(MPICXX) $(CPPFLAGS) $(MPICXXFLAGS) $^ $(LDLIBS) -o $@

clean:
	$(RM) *.o

distclean: clean
	$(RM) $(EXEC)

.PHONY: all clean distclean

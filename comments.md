- You have reused many codes from the examples and modified some. This is good, no need to reinvent the weel, but put more emphasis on the SPAI code, which is the most orignal one
- You could hae reorganised the solvers into a class
- A bit too much in the mains, with code repetition. You could have enucleated some parts in functions to be reused.
- Maybe you could have compared with more standard preconditioners already available in the Eigen lirary, like ILU and incomplete Chowleski. Even if not paralllel you could have
discussed their performance in terms of iteration reductions compared to SPAI.
- You have decided to use std::vector for the vectors instead of Eigen::VectorXd. I do not know why, but converting back and forth from std::vector and Eigen::VectorXd is expensive and useless. You could have used Eigen::map.
- Why no benchmarking against Eigin solvers and preconditionsres.




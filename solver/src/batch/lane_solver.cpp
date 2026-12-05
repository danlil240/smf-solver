// The lane solver for SMF_BATCH_LANES lanes and the instruction set of SMF_BATCH_TARGET_*. CMake compiles this file
// once for each pair, and instruction_set.cpp picks one at run time.
#include "batch/lane_solver.hpp"

template std::unique_ptr<smf::batch::LaneWorker> smf::batch::SMF_BATCH_ISA::make_lane_worker_of<SMF_BATCH_LANES>(
    const Model &, const CondensedKkt &, const Options &);

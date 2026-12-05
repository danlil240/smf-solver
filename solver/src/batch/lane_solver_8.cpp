#include "batch/lane_solver.hpp"

template std::unique_ptr<smf::batch::LaneWorker> smf::batch::make_lane_worker_of<8>(const Model &, const CondensedKkt &,
                                                                                    const Options &);

// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Which network worker holds which expert (NetGroup::assign): a plan is scored by the time the slowest worker of each
// layer is expected to take, with every worker's round trip and its own speeds, its GPU's apart from its CPU's.
#pragma once

#include <cstdint>
#include <vector>

namespace strata::core {

/// One place a worker computes in: its GPU's experts or its RAM's.  Places of one worker run beside each other.
struct SplitPool {
    int worker = 0;
    uint64_t room = 0;       ///< bytes of experts it takes
    double fixed_ms = 0;     ///< a request with any of its experts: the round trip and the worker's own fixed part
    double ms = 1;           ///< each expert more
};

/// An expert to place, in the order most used first.  `picks`: how often a token is expected to route to it.
struct SplitItem {
    int32_t layer = 0, expert = 0;
    uint64_t bytes = 0;
    double picks = 0;
    uint32_t held = 0;       ///< bit w: worker w has it in its memory already
    double cost = 1;         ///< its time against that of the experts the places' `ms` are of (a draft layer's are larger)
};

struct SplitPlan {
    std::vector<int32_t> worker;   ///< an item's worker, -1: none has the room
    double wait_ms = 0;            ///< the expected wait for the workers, a token
    uint64_t moved = 0;            ///< bytes the workers do not hold yet
    const char* rule = "";
};

/// The expected picks a token of each of a layer's experts from its place in the layer's ranking, (r+1)^-0.8 as the
/// split prediction has it (rank_counted_profile), `used` in all.  Index: the place.
std::vector<double> split_rank_picks(int64_t n_expert, int64_t used);

/// The expected wait of `worker` (an item's worker, -1: left out) a token.  A worker's GPU takes its most used first.
double split_wait(const std::vector<SplitItem>& items, const std::vector<int32_t>& worker,
                  const std::vector<SplitPool>& pools, int64_t n_layers);

/// The best of: every expert where it would end first; the same with the least used ones on the slowest places; and
/// what the workers hold already, which is kept unless another plan saves more than `keep_ms` a token and kKeepMsGib
/// more for each GiB it has the workers load: 20 GiB take them two minutes, which 1 ms a token earns back in 100,000.
inline constexpr double kKeepMsGib = 0.05;
SplitPlan split_plan(const std::vector<SplitItem>& items, const std::vector<SplitPool>& pools, int64_t n_layers,
                     double keep_ms);

/// A place's speed from the replies it alone computed: ms = fixed + experts * each, by least squares.
struct SplitSpeed {
    double n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    void add(double experts, double ms) { n += 1; sx += experts; sy += ms; sxx += experts * experts; sxy += experts * ms; }
    /// False with too few replies, or no spread in them to tell the two parts apart.
    bool fit(double& fixed_ms, double& each_ms) const;
};

}  // namespace strata::core

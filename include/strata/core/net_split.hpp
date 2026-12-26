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

/// XESTRATA_NET_LEND=OWN,EACH,FIXED, in ms: the host's time for an expert, the time of the workers of parts for a routed
/// entry, and theirs before the first.  Set numbers and not measured ones: who computes a row changes its last digits, and
/// the same picks are to give the same rows.
struct LendCost {
    double own = 0, each = 0, fixed = 0;   ///< own 0: off
};
bool parse_lend(const char* text, LendCost& cost);   ///< false: not three numbers, the first two above 0

/// Who computes a routed entry of the CPU's in a layer.
enum class LendAt : uint8_t {
    Other,    ///< neither side below
    Own,      ///< the host, the only one that holds it
    Both,     ///< the host, and the workers of parts hold a second copy
    Parts,    ///< the workers of parts
    Lent,     ///< lend_entries: was Both, the workers of parts compute it
};
/// The host's experts with a second copy go to the workers of parts, those with the fewest entries first, as long as the
/// layer (the later of the two sides) then ends sooner.  All entries of an expert go together.
void lend_entries(const int32_t* experts, std::vector<LendAt>& at, const LendCost& cost);

}  // namespace strata::core

// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// The network workers' split: see include/strata/core/net_split.hpp.
#include "strata/core/net_split.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace strata::core {
namespace {

/// Whether worker `w` has the item already (`held` has a bit for the first 32).
bool holds(const SplitItem& it, int64_t w) { return w >= 0 && w < 32 && (it.held >> w & 1u) != 0; }

/// E[the last place's end] of a layer: the picks each place gets are taken as Poisson with mean `load`.
double layer_wait(const std::vector<SplitPool>& pools, const double* load) {
    constexpr double kStep = 0.02, kEnd = 12.0;
    double wait = 0;
    std::vector<double> term(pools.size()), sum(pools.size());
    std::vector<int> n(pools.size(), 0);
    for (size_t p = 0; p < pools.size(); ++p) sum[p] = term[p] = std::exp(-load[p]);
    for (double t = kStep / 2; t < kEnd; t += kStep) {
        double done = 1;
        for (size_t p = 0; p < pools.size(); ++p) {
            if (load[p] <= 0) continue;
            while (pools[p].fixed_ms + (n[p] + 1) * pools[p].ms <= t && n[p] < 64) {
                ++n[p];
                term[p] *= load[p] / n[p];
                sum[p] += term[p];
            }
            done *= std::min(1.0, sum[p]);
        }
        if (done > 1 - 1e-6) break;
        wait += (1 - done) * kStep;
    }
    return wait;
}

/// Each expert, the most used first, to the place where it would end first.  `room` is what is left of the places.
void end_first(const std::vector<SplitItem>& items, const std::vector<size_t>& order, const std::vector<SplitPool>& pools,
               const std::vector<uint8_t>& use, std::vector<uint64_t>& room, std::vector<double>& load, int64_t n_layers,
               std::vector<int32_t>& place) {
    const size_t P = pools.size();
    // the least used ones that only one place has the room for count as its load from the start
    uint64_t all = 0, bytes = 0;
    for (size_t p = 0; p < P; ++p) if (use[p]) all += room[p];
    for (size_t i : order) bytes += items[i].bytes;
    std::vector<int32_t> ahead(items.size(), -1);
    for (size_t p = 0; p < P; ++p) {
        if (!use[p] || bytes <= all - room[p]) continue;
        uint64_t must = std::min(room[p], bytes - (all - room[p]));
        for (size_t k = order.size(); k > 0 && must > 0; --k) {
            const SplitItem& it = items[order[k - 1]];
            if (ahead[order[k - 1]] >= 0) continue;
            ahead[order[k - 1]] = (int32_t) p;
            load[(size_t) it.layer * P + p] += it.picks * it.cost;
            must -= std::min(must, it.bytes);
        }
    }
    (void) n_layers;
    for (size_t i : order) {
        const SplitItem& it = items[i];
        double* const at = load.data() + (size_t) it.layer * P;
        if (ahead[i] >= 0) at[ahead[i]] -= it.picks * it.cost;
        int best = -1;
        double end = 0;
        for (size_t p = 0; p < P; ++p) {
            if (!use[p] || room[p] < it.bytes) continue;
            const double e = pools[p].fixed_ms + (at[p] + it.picks * it.cost) * pools[p].ms;
            if (best < 0 || e < end - 1e-9) { best = (int) p; end = e; }
        }
        if (best < 0) continue;
        place[i] = best;
        at[best] += it.picks * it.cost;
        room[(size_t) best] -= it.bytes;
    }
}

/// The places of a split by worker: a worker's first place (its GPU) takes its most used experts.
std::vector<int32_t> places_of(const std::vector<SplitItem>& items, const std::vector<int32_t>& worker,
                               const std::vector<SplitPool>& pools) {
    std::vector<uint64_t> room;
    for (const SplitPool& p : pools) room.push_back(p.room);
    std::vector<int32_t> place(items.size(), -1);
    for (size_t i = 0; i < items.size(); ++i)
        for (size_t p = 0; p < pools.size() && worker[i] >= 0; ++p)
            if (pools[p].worker == worker[i] && room[p] >= items[i].bytes) {
                place[i] = (int32_t) p;
                room[p] -= items[i].bytes;
                break;
            }
    return place;
}

}  // namespace

std::vector<double> split_rank_picks(int64_t n_expert, int64_t used) {
    std::vector<double> w((size_t) std::max<int64_t>(0, n_expert));
    double sum = 0;
    for (size_t r = 0; r < w.size(); ++r) sum += w[r] = std::pow((double) r + 1.0, -0.8);
    // (an expert is picked at most once a token: the first places' surplus goes to the others)
    double left = (double) used, rest = sum;
    for (double& x : w) {
        const double p = rest > 0 ? std::min(1.0, left * x / rest) : 0.0;
        rest -= x;
        left -= p;
        x = p;
    }
    return w;
}

double split_wait(const std::vector<SplitItem>& items, const std::vector<int32_t>& worker,
                  const std::vector<SplitPool>& pools, int64_t n_layers) {
    const std::vector<int32_t> place = places_of(items, worker, pools);
    std::vector<double> load((size_t) n_layers * pools.size(), 0.0);
    for (size_t i = 0; i < items.size(); ++i)
        if (place[i] >= 0) load[(size_t) items[i].layer * pools.size() + (size_t) place[i]] += items[i].picks * items[i].cost;
    double wait = 0;
    for (int64_t l = 0; l < n_layers; ++l) wait += layer_wait(pools, load.data() + (size_t) l * pools.size());
    return wait;
}

SplitPlan split_plan(const std::vector<SplitItem>& items, const std::vector<SplitPool>& pools, int64_t n_layers,
                     double keep_ms) {
    const size_t P = pools.size();
    std::vector<size_t> slow(P);
    std::iota(slow.begin(), slow.end(), 0);
    std::stable_sort(slow.begin(), slow.end(), [&](size_t a, size_t b) { return pools[a].ms > pools[b].ms; });
    std::vector<uint64_t> full;
    for (const SplitPool& p : pools) full.push_back(p.room);

    const auto finish = [&](std::vector<int32_t> worker, const char* rule) {
        SplitPlan plan;
        plan.rule = rule;
        plan.wait_ms = split_wait(items, worker, pools, n_layers);
        for (size_t i = 0; i < items.size(); ++i)
            if (worker[i] >= 0 && !holds(items[i], worker[i])) plan.moved += items[i].bytes;
        plan.worker = std::move(worker);
        return plan;
    };
    const auto to_worker = [&](const std::vector<int32_t>& place) {
        std::vector<int32_t> w(place.size(), -1);
        for (size_t i = 0; i < place.size(); ++i) if (place[i] >= 0) w[i] = pools[(size_t) place[i]].worker;
        return w;
    };

    SplitPlan best;
    for (size_t cold = 0; cold < std::max<size_t>(1, P); ++cold) {   // the `cold` slowest places take the least used
        std::vector<int32_t> place(items.size(), -1);
        std::vector<uint64_t> room = full;
        std::vector<double> load((size_t) n_layers * P, 0.0);
        std::vector<uint8_t> use(P, 1);
        for (size_t k = 0; k < cold; ++k) use[slow[k]] = 0;
        size_t end = items.size();
        for (bool any = cold > 0; any && end > 0;) {   // round robin, so places of one speed get as many
            any = false;
            for (size_t k = 0; k < cold && end > 0; ++k) {
                const size_t p = slow[k];
                const SplitItem& it = items[end - 1];
                if (room[p] < it.bytes) continue;
                place[--end] = (int32_t) p;
                room[p] -= it.bytes;
                load[(size_t) it.layer * P + p] += it.picks * it.cost;
                any = true;
            }
        }
        std::vector<size_t> order(end);
        std::iota(order.begin(), order.end(), 0);
        end_first(items, order, pools, use, room, load, n_layers, place);
        SplitPlan plan = finish(to_worker(place), cold == 0 ? "each where it ends first" : "the least used on the slowest");
        if (cold == 0 || plan.wait_ms < best.wait_ms - 1e-9) best = std::move(plan);
    }

    // what is held already, with only the experts nobody holds placed anew
    if (std::any_of(items.begin(), items.end(), [](const SplitItem& i) { return i.held != 0; })) {
        std::vector<uint64_t> room;   // by worker
        for (const SplitPool& p : pools) {
            if ((size_t) p.worker >= room.size()) room.resize((size_t) p.worker + 1, 0);
            room[(size_t) p.worker] += p.room;
        }
        std::vector<int32_t> worker(items.size(), -1);
        for (size_t i = 0; i < items.size(); ++i)
            for (size_t w = 0; w < room.size(); ++w)
                if (holds(items[i], (int64_t) w) && room[w] >= items[i].bytes) {
                    worker[i] = (int32_t) w;
                    room[w] -= items[i].bytes;
                    break;
                }
        for (size_t i = 0; i < items.size(); ++i) {   // the others: the best plan's worker, else the one with most room
            if (worker[i] >= 0) continue;
            int32_t w = best.worker[i];
            if (w < 0 || room[(size_t) w] < items[i].bytes)
                w = (int32_t) (std::max_element(room.begin(), room.end()) - room.begin());
            if (room[(size_t) w] < items[i].bytes) continue;
            worker[i] = w;
            room[(size_t) w] -= items[i].bytes;
        }
        SplitPlan held = finish(std::move(worker), "what the workers hold already");
        const auto placed = [](const SplitPlan& p) { return std::count_if(p.worker.begin(), p.worker.end(), [](int32_t w) { return w >= 0; }); };
        const double less = held.moved < best.moved ? (double) (best.moved - held.moved) / 1073741824.0 : 0.0;
        if (held.wait_ms <= best.wait_ms + keep_ms + kKeepMsGib * less && placed(held) >= placed(best)) best = std::move(held);
    }
    return best;
}

bool SplitSpeed::fit(double& fixed_ms, double& each_ms) const {
    if (n < 200) return false;
    const double var = n * sxx - sx * sx;
    if (var <= 1e-3 * n * n) return false;
    double each = (n * sxy - sx * sy) / var, fixed = (sy - each * sx) / n;
    if (!(each > 0)) return false;
    if (fixed < 0) {   // a line through the origin
        fixed = 0;
        each = sxy / sxx;
    }
    fixed_ms = fixed;
    each_ms = each;
    return true;
}

bool parse_lend(const char* text, LendCost& cost) {
    LendCost c;
    int end = 0;
    if (std::sscanf(text, "%lf,%lf,%lf%n", &c.own, &c.each, &c.fixed, &end) != 3 || text[end] != '\0') return false;
    if (!(c.own > 0 && c.each > 0 && c.fixed >= 0 && std::isfinite(c.own + c.each + c.fixed))) return false;
    cost = c;
    return true;
}

void lend_entries(const int32_t* experts, std::vector<LendAt>& at, const LendCost& cost) {
    struct Own { int32_t expert, rows; bool both; };
    static thread_local std::vector<Own> own;
    own.clear();
    int64_t there = 0;
    for (size_t i = 0; i < at.size(); ++i) {
        if (at[i] == LendAt::Parts) ++there;
        if (at[i] != LendAt::Own && at[i] != LendAt::Both) continue;
        const auto same = std::find_if(own.begin(), own.end(), [&](const Own& o) { return o.expert == experts[i]; });
        if (same != own.end()) ++same->rows;
        else own.push_back({experts[i], 1, at[i] == LendAt::Both});
    }
    const auto time = [&](const Own& o) { return cost.own * (1 + 0.2 * (o.rows - 1)); };   // a second row costs a fifth
    const auto parts = [&](int64_t entries) { return entries > 0 ? cost.fixed + cost.each * (double) entries : 0.0; };
    double here = 0;
    for (const Own& o : own) here += time(o);
    std::stable_sort(own.begin(), own.end(), [](const Own& a, const Own& b) { return a.rows < b.rows; });
    for (const Own& o : own) {
        if (!o.both) continue;
        if (std::max(here - time(o), parts(there + o.rows)) >= std::max(here, parts(there)) - 0.01) break;
        here -= time(o);
        there += o.rows;
        for (size_t i = 0; i < at.size(); ++i)
            if (at[i] == LendAt::Both && experts[i] == o.expert) at[i] = LendAt::Lent;
    }
}

}  // namespace strata::core

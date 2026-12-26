// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// net_split_test - the network workers' split (net_split.hpp): the room is kept to, the least used go to the slowest
// place, a round trip counts, what is held stays unless moving it pays, and a fitted speed is the one put in.
#include "strata/core/net_split.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace sc = strata::core;
static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++failures; }
}

int main() {
    const std::vector<double> by = sc::split_rank_picks(512, 10);
    double sum = 0, most = 0;
    for (double p : by) { sum += p; most = std::max(most, p); }
    check(std::abs(sum - 10) < 1e-6 && most <= 1.0, "ten picks in all, at most one of each expert");
    const std::vector<double> few = sc::split_rank_picks(8, 8);
    check(std::all_of(few.begin(), few.end(), [](double p) { return std::abs(p - 1) < 1e-9; }), "every expert used: one pick each");

    constexpr int L = 4, E = 64, kLocal = 8;
    const std::vector<double> p64 = sc::split_rank_picks(E, 10);
    std::vector<sc::SplitItem> items;
    for (int e = kLocal; e < E; ++e)
        for (int l = 0; l < L; ++l) items.push_back({l, e, 100, p64[(size_t) e], 0});
    const auto bytes_on = [&](const sc::SplitPlan& p, int w) {
        uint64_t b = 0;
        for (size_t i = 0; i < items.size(); ++i) if (p.worker[i] == w) b += items[i].bytes;
        return b;
    };
    const uint64_t all = items.size() * 100;
    // worker 0: a GPU and RAM; 1: fast; 2: slow
    std::vector<sc::SplitPool> pools = {{0, 4000, 0.3, 0.1}, {0, 2000, 0.3, 0.5}, {1, all, 0.3, 0.28}, {2, 4000, 0.4, 0.7}};
    const sc::SplitPlan plan = sc::split_plan(items, pools, L, 0.3);
    check(std::all_of(plan.worker.begin(), plan.worker.end(), [](int32_t w) { return w >= 0; }), "all placed");
    check(bytes_on(plan, 0) <= 6000 && bytes_on(plan, 2) <= 4000, "within the workers' room");
    check(std::abs(plan.wait_ms - sc::split_wait(items, plan.worker, pools, L)) < 1e-9, "the wait it says is the plan's");
    double hot0 = 0, n0 = 0, hot2 = 0, n2 = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        if (plan.worker[i] == 0) { hot0 += items[i].picks; ++n0; }
        if (plan.worker[i] == 2) { hot2 += items[i].picks; ++n2; }
    }
    check(n0 > 0 && (n2 == 0 || hot0 / n0 > hot2 / n2), "the slow worker's are used less than the fast one's");
    std::vector<int32_t> other(items.size(), 1);
    check(plan.wait_ms <= sc::split_wait(items, other, pools, L) + 1e-9, "no worse than all on one worker");

    // too little room: what is left out is the least used
    std::vector<sc::SplitPool> tight = {{0, 3000, 0.3, 0.2}, {1, 3000, 0.3, 0.3}};
    const sc::SplitPlan part = sc::split_plan(items, tight, L, 0.3);
    check(bytes_on(part, 0) <= 3000 && bytes_on(part, 1) <= 3000 && bytes_on(part, -1) == all - 6000, "the room is all used, not more");

    // a longer round trip alone moves work away
    std::vector<sc::SplitPool> near = {{0, all, 0.2, 0.3}, {1, all, 0.2, 0.3}}, far = {{0, all, 0.2, 0.3}, {1, all, 2.0, 0.3}};
    check(bytes_on(sc::split_plan(items, far, L, 0), 1) < bytes_on(sc::split_plan(items, near, L, 0), 1), "the round trip counts");

    // a layer whose experts take twice as long is waited for longer, on the same workers
    auto large = items;
    for (auto& it : large) if (it.layer == 0) it.cost = 2.1;
    check(sc::split_wait(large, plan.worker, pools, L) > plan.wait_ms + 0.1, "the larger experts' time counts");

    // held already: a plan as good stays where it is, a much better one moves
    for (size_t i = 0; i < items.size(); ++i) items[i].held = 1u << plan.worker[i];
    const sc::SplitPlan again = sc::split_plan(items, pools, L, 0.3);
    check(again.worker == plan.worker && again.moved == 0, "the same workers again: nothing to load");
    std::vector<sc::SplitPool> wobble = pools;
    for (size_t p = 0; p < wobble.size(); ++p) wobble[p].ms *= p % 2 == 0 ? 1.03 : 0.97;
    check(sc::split_plan(items, wobble, L, 0.3).moved == 0, "speeds off by a little: nothing to load");
    for (auto& it : items) it.held = 1u << 2;   // all on the slow one, with room for them
    pools[3].room = all;
    const sc::SplitPlan moved = sc::split_plan(items, pools, L, 0.3);
    check(moved.moved > 0 && moved.wait_ms < sc::split_wait(items, std::vector<int32_t>(items.size(), 2), pools, L) - 0.3,
          "a plan that saves more is loaded");

    // the same choice with experts of 5 MiB (1.2 GiB in all): little to load does not hold back a plan that pays
    auto big = items;
    auto wide = pools;
    for (auto& it : big) it.bytes = 5ull << 20;
    for (auto& p : wide) p.room = p.room / 100 * (5ull << 20);
    check(sc::split_plan(big, wide, L, 0.3).moved > 0, "a plan that saves much is loaded, a GiB or not");
    for (auto& it : big) it.bytes = 5ull << 30;   // .. and 1.2 TiB for the same gain are not
    for (auto& p : wide) p.room = p.room << 10;
    check(sc::split_plan(big, wide, L, 0.3).moved == 0, "too much to load for what it saves: left as it is");

    sc::SplitSpeed s;
    double fixed = -1, each = -1;
    check(!s.fit(fixed, each) && fixed == -1 && each == -1, "no replies: no speed, and nothing written");
    for (int i = 0; i < 600; ++i) s.add(1 + i % 4, 0.05 + 0.28 * (1 + i % 4) + (i % 2 ? 0.01 : -0.01));
    check(s.fit(fixed, each) && std::abs(fixed - 0.05) < 0.02 && std::abs(each - 0.28) < 0.01, "the speed put in comes out");
    sc::SplitSpeed one;
    for (int i = 0; i < 600; ++i) one.add(1, 0.3);
    check(!one.fit(fixed, each), "one expert every time: the two parts cannot be told apart");

    // the host's experts lent to the workers of parts
    sc::LendCost lend;
    check(sc::parse_lend("0.082,0.058,0.33", lend) && lend.own == 0.082 && lend.each == 0.058 && lend.fixed == 0.33, "three times");
    for (const char* bad : {"", "0", "0.1,0.1", "0.1,0.1,0.3,1", "0.1,0.1,0.3x", "0,0.1,0.3", "0.1,-1,0.3", "0.1,0.1,-0.3", "nan,0.1,0.3", "0.1,inf,0.3"})
        check(!sc::parse_lend(bad, lend) && lend.own == 0.082, "not three times: refused, nothing written");
    using At = sc::LendAt;
    const auto lent = [&](const std::vector<int32_t>& e, std::vector<At> at) { sc::lend_entries(e.data(), at, lend); return at; };
    const std::vector<int32_t> ids = {1, 2, 3, 4, 5, 6, 7, 8, 1, 9};
    std::vector<At> all_own(ids.size(), At::Both);
    all_own[9] = At::Parts;
    const auto some = lent(ids, all_own);
    check(some[0] == At::Both && some[8] == At::Both && some[9] == At::Parts, "the expert with two entries stays longest");
    check(std::count(some.begin(), some.end(), At::Lent) == 2, "8 experts here (0.67 ms), one there (0.39): two go (0.51 / 0.50)");
    check(lent(ids, all_own) == some, "the same picks, the same choice");
    check(lent({1, 2}, {At::Both, At::Both}) == std::vector<At>({At::Both, At::Both}), "a short layer waits for no one");
    std::vector<At> only(ids.size(), At::Own);
    check(lent(ids, only) == only, "no second copy: nothing goes");
    std::vector<At> busy(ids.size(), At::Parts);
    busy[0] = At::Both;
    check(lent({1, 2, 3, 4, 5, 6, 7, 8, 10, 9}, busy) == busy, "the workers end last already: nothing goes");
    const auto pair = lent({1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6}, std::vector<At>(12, At::Both));
    for (size_t i = 0; i < pair.size(); i += 2) check(pair[i] == pair[i + 1], "an expert's entries go together");
    check(lent({}, {}).empty(), "no entries");

    std::printf(failures == 0 ? "net_split_test: PASS\n" : "net_split_test: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}

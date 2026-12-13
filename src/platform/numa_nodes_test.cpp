// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// The memory nodes (include/strata/platform/numa_nodes.hpp) on made-up hosts: no host with several nodes needed.
#include "strata/platform/numa_nodes.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>

using namespace strata::platform::numa;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

static void put(const std::filesystem::path& p, const std::string& text) {
    std::filesystem::create_directories(p.parent_path());
    std::ofstream(p) << text << "\n";
}

int main() {
    using V = std::vector<int>;
    CHECK(parse_list("0-3,8,10-11") == (V{0, 1, 2, 3, 8, 10, 11}));
    CHECK(parse_list("5") == V{5});
    CHECK(parse_list("").empty());
    CHECK(parse_list("x").empty());
    CHECK(parse_list("2,") == V{2});
    CHECK(parse_list("3-1").empty());
    CHECK(parse_list("0-99999999999999999999").empty());

    const std::filesystem::path root = std::filesystem::temp_directory_path() / "icarus_numa_nodes_test";
    std::filesystem::remove_all(root);
    CHECK(read_nodes(root.string()).empty());   // no such folder: no nodes
    // two sockets with SMT siblings, a third node of memory alone (CXL) and a fourth of CPUs alone
    put(root / "online", "0-3");
    put(root / "has_memory", "0-2");
    put(root / "node0" / "cpulist", "0-3,8-11");
    put(root / "node1" / "cpulist", "4-7,12-15");
    put(root / "node2" / "cpulist", "");
    put(root / "node3" / "cpulist", "16-17");
    const std::vector<Node> nodes = read_nodes(root.string());
    CHECK(nodes.size() == 4 && memory_nodes(nodes) == 3);
    CHECK(nodes.size() == 4 && nodes[1].id == 1 && nodes[1].cpus == (V{4, 5, 6, 7, 12, 13, 14, 15}));
    CHECK(nodes.size() == 4 && nodes[2].cpus.empty() && nodes[2].memory && !nodes[3].memory);
    std::filesystem::remove_all(root);

    // the pool's cores (one a physical core, without the host's): any first few of them are on both sockets
    CHECK(spread({1, 2, 3, 4, 5, 6, 7}, nodes) == (V{1, 4, 2, 5, 3, 6, 7}));
    CHECK(spread({1, 2, 4, 16, 40}, nodes) == (V{1, 4, 16, 2, 40}));   // a CPU of no node comes last
    CHECK(spread({3, 2, 1}, nodes) == (V{3, 2, 1}));                   // one node: the order stays
    CHECK(spread({2, 1}, {}) == (V{2, 1}));
    CHECK(spread({}, nodes).empty());

    if (memory_nodes(read_nodes()) < 2) CHECK(!spread_on() && apply().empty());   // this host: nothing to do
    if (failed) return 1;
    std::printf("numa_nodes_test: ok\n");
    return 0;
}

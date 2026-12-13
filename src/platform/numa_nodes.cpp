// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/platform/numa_nodes.cpp - see include/strata/platform/numa_nodes.hpp.
#include "strata/platform/numa_nodes.hpp"

#include "strata/platform/env.hpp"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <fstream>

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace strata::platform::numa {
namespace {

std::string first_line(const std::string& path) {
    std::ifstream f(path);
    std::string s;
    std::getline(f, s);
    return s;
}

const std::vector<Node>& host_nodes() {
    static const std::vector<Node> nodes = read_nodes();
    return nodes;
}

}  // namespace

std::vector<int> parse_list(const std::string& text) {
    constexpr long kMost = 65536;     // more than any kernel's CPU or node count
    std::vector<int> out;
    const char* p = text.c_str();
    auto number = [&p](long& v) {
        if (*p < '0' || *p > '9') return false;
        char* end = nullptr;
        errno = 0;
        v = std::strtol(p, &end, 10);
        p = end;
        return errno == 0 && v < kMost;
    };
    for (;;) {
        long a = 0;
        if (!number(a)) return out;
        long b = a;
        if (*p == '-') {
            ++p;
            if (!number(b) || b < a) return out;
        }
        for (long v = a; v <= b; ++v) out.push_back((int) v);
        if (*p != ',') return out;
        ++p;
    }
}

std::vector<Node> read_nodes(const std::string& root) {
    std::vector<Node> nodes;
    const std::vector<int> with_memory = parse_list(first_line(root + "/has_memory"));
    for (const int id : parse_list(first_line(root + "/online"))) {
        Node n;
        n.id = id;
        n.cpus = parse_list(first_line(root + "/node" + std::to_string(id) + "/cpulist"));
        n.memory = with_memory.empty() || std::find(with_memory.begin(), with_memory.end(), id) != with_memory.end();
        nodes.push_back(std::move(n));
    }
    return nodes;
}

size_t memory_nodes(const std::vector<Node>& nodes) {
    return (size_t) std::count_if(nodes.begin(), nodes.end(), [](const Node& n) { return n.memory; });
}

std::vector<int> spread(const std::vector<int>& cores, const std::vector<Node>& nodes) {
    std::vector<std::vector<int>> of(nodes.size() + 1);
    for (const int c : cores) {
        size_t i = 0;
        while (i < nodes.size() && std::find(nodes[i].cpus.begin(), nodes[i].cpus.end(), c) == nodes[i].cpus.end()) ++i;
        of[i].push_back(c);
    }
    const std::vector<int> rest = std::move(of.back());
    of.pop_back();
    if (std::count_if(of.begin(), of.end(), [](const std::vector<int>& v) { return !v.empty(); }) < 2) return cores;
    std::vector<int> out;
    out.reserve(cores.size());
    for (size_t k = 0; out.size() + rest.size() < cores.size(); ++k)
        for (const std::vector<int>& v : of)
            if (k < v.size()) out.push_back(v[k]);
    out.insert(out.end(), rest.begin(), rest.end());
    return out;
}

bool spread_on() {
    static const bool on = [] {
        const char* v = strata::env_get("NUMA");
        return v != nullptr && std::strcmp(v, "spread") == 0 && memory_nodes(host_nodes()) > 1;
    }();
    return on;
}

std::string apply() {
    const std::vector<Node>& nodes = host_nodes();
    const size_t n = memory_nodes(nodes);
    if (n < 2) return "";
    const std::string head = "icarus: numa: " + std::to_string(n) + " memory nodes";
    if (!spread_on())
        return head + ": XESTRATA_NUMA=spread places the CPU workers and the memory over all of them (off by default)";
#if defined(__linux__) && defined(SYS_set_mempolicy) && defined(SYS_get_mempolicy)
    constexpr int kDefault = 0, kInterleave = 3;   // MPOL_*
    constexpr size_t kBits = sizeof(unsigned long) * CHAR_BIT;
    int mode = -1;
    if (syscall(SYS_get_mempolicy, &mode, nullptr, 0ul, nullptr, 0ul) != 0) mode = -1;
    if (mode != kDefault) return head + ": the CPU workers alternate between them; the memory keeps the policy it was given";
    int top = 0;
    for (const Node& x : nodes) top = std::max(top, x.id);
    std::vector<unsigned long> mask((size_t) top / kBits + 1, 0ul);
    for (const Node& x : nodes)
        if (x.memory) mask[(size_t) x.id / kBits] |= 1ul << ((size_t) x.id % kBits);
    // the kernel reads one bit less than it is told
    if (syscall(SYS_set_mempolicy, kInterleave, mask.data(), (unsigned long) (mask.size() * kBits + 1)) != 0)
        return head + ": the CPU workers alternate between them; the memory could not be interleaved (" +
               std::strerror(errno) + ")";
    return head + ": the CPU workers alternate between them and the memory is interleaved over them";
#else
    return head + ": the CPU workers alternate between them";
#endif
}

}  // namespace strata::platform::numa

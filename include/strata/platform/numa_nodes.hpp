// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/platform/numa_nodes.hpp - the machine's memory nodes, and the expert pool over several of them.
//
// A host with several memory nodes (two sockets, or one whose memory channels are divided: NPS2/NPS4, SNC) gives a
// thread its own node's channels at full speed and the others' over a link.  The pool computes an expert's rows on
// whichever worker is free, so no expert has a node of its own, and the default placement fills one node's cores and,
// by first touch, one node's memory first: the other nodes' channels idle.  XESTRATA_NUMA=spread alternates the
// workers between the nodes, so any number of them draws on every node's channels, and interleaves the process's
// memory over the nodes, so an expert's bytes come from all of them.  Each worker stays pinned to one core, hence to one
// node.  Neither changes a computed value.
//
// Off by default: not measured on a host with several nodes.  Such a host gets a line at the start that names the
// setting.  With one node nothing is done.
#pragma once

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace strata::platform::numa {

struct Node {
    int id = 0;
    std::vector<int> cpus;
    bool memory = true;   ///< it has RAM of its own (a node of CPUs alone holds no pages)
};

/// "0-3,8,10-11" (the kernel's list format) as numbers; what does not parse ends the list.
std::vector<int> parse_list(const std::string& text);
/// The nodes the kernel reports under `root`, by number; empty when it reports none (not Linux, no sysfs).
std::vector<Node> read_nodes(const std::string& root = "/sys/devices/system/node");
/// The nodes that have RAM.
size_t memory_nodes(const std::vector<Node>& nodes);
/// `cores` taken from the nodes in turn, each node's in their order; a core of no node comes last.  With fewer than two
/// nodes among them, `cores` as it is.
std::vector<int> spread(const std::vector<int>& cores, const std::vector<Node>& nodes);
/// XESTRATA_NUMA=spread on a host with several memory nodes.  Read once a process.
bool spread_on();
/// Before any thread starts and anything is allocated: interleaves the calling thread's memory (and that of the threads
/// it starts) over the nodes when spread_on(), unless a policy was chosen already (numactl).  The line to log, empty on
/// one node.
std::string apply();

}  // namespace strata::platform::numa

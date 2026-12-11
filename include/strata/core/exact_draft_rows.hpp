// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/exact_draft_rows.hpp - under XESTRATA_EXACT=1, the draft rows held before the expert cache is
// sized are the widest window's, whatever --spec asks.
//
// The VRAM expert cache takes what is free after the draft layer and its buffers.  Those scale with --spec: the
// Qwen3.8-Flash-Next engine's MTP draft layer is loaded for min(--spec, 8) rows (its logits, its prompt and step
// graphs), the plain engine keeps --spec - 1 copies of each recurrent state.  So --spec 2, 3 and 4 gave the cache a
// slot or one a layer more or less (Qwen4-35B-A3B Q4_K_M on an RX 9070 XT: 5807, 5806, 5806 slots; Ornith-1.5 alone:
// 46, 45, 44 a layer), an expert moved between the GPU and the CPU, and a K-quant expert, which the two round
// differently, changed the text.  The verify windows themselves are row-exact (records w17 T02).  Under EXACT the rows
// held are the widest any --spec of this run can take, so every --spec sizes the same cache; the drafts a window takes
// stay --spec's (MtpDrafter::set_max_drafts, the plain engine's n_mtp_).  Default mode keeps --spec's rows: no slot is
// given up there.
//
// Drafting off is not aligned: the draft layer itself is not loaded then (Qwen4-35B-A3B: 297 MiB of weights and
// 281 MiB of head and logits; Ornith-1.5: its MTP layer, 486 MiB with its copies), so its cache stays larger.
#pragma once

#include "strata/kernels/window_limits.hpp"

#include <algorithm>

namespace strata::core {

/// The rows the Qwen3.8-Flash-Next engine's MTP draft layer is loaded for (generate.cpp): --pipeline-windows 2 and
/// EXACT take the narrow window's 8 (the draft layer's kernels are the narrow window's), else --spec's, at most 8.
inline int mtp_draft_rows(int spec, int pipeline_windows, bool exact) {
    const int narrow = strata::kernels::kVerifyNarrowT;
    return pipeline_windows >= 2 || exact ? narrow : std::min(spec, narrow);
}

/// The recurrent-state copies the plain engine allocates at load (plain_model.cpp): the MTP layer's drafts (n_mtp)
/// and a lookup's (lookup: 0 or the widest window's drafts); under EXACT, with an MTP layer, the widest window's.
inline int plain_snapshot_rows(int n_mtp, int lookup, int widest, bool mtp_layer, bool exact) {
    return std::max(mtp_layer && exact ? std::max(n_mtp, widest) : n_mtp, lookup);
}

}  // namespace strata::core

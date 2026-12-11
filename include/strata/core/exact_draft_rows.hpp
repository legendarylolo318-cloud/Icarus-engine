// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/exact_draft_rows.hpp - under XESTRATA_EXACT=1, the Qwen3.8-Flash-Next engine's MTP draft layer
// holds the narrow window's rows before the expert cache is sized, whatever --spec asks.
//
// The VRAM expert cache takes what is free after the draft layer and its buffers, and the draft layer was loaded for
// min(--spec, 8) rows (its logits, its prompt and step graphs).  So --spec 2, 3 and 4 gave the cache a slot more or
// less (Qwen4-35B-A3B Q4_K_M on an RX 9070 XT: 5807, 5800, 5806 slots), an expert moved between the GPU and the CPU,
// and a K-quant expert, which the two round differently, changed the text.  That engine's verify windows are row-exact
// at equal placement (measured 2026-12-10).  Under EXACT the layer is loaded for 8 rows, so every --spec sizes the same
// cache; the drafts a window takes stay --spec's (MtpDrafter::set_max_drafts).  Default mode keeps --spec's rows: no
// slot is given up there.
//
// Drafting off is not aligned: the draft layer is not loaded then (Qwen4-35B-A3B: 300 MiB of weights and 287 MiB of
// head and logits), so its cache stays larger.
//
// The plain engine is left as it is: its --spec - 1 recurrent-state copies move its tier too (Ornith-1.5: 45, 45, 44
// slots a layer at --spec 2, 3, 4), but its windows are not row-exact by width, so the same tier did not give the same
// text, and the widest window's copies cost EXACT decode about 8% (Ornith-1.5 on an RX 9070 XT, 2026-12-10).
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

}  // namespace strata::core

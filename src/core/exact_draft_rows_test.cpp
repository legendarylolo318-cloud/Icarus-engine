// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/exact_draft_rows_test.cpp - under XESTRATA_EXACT=1 every --spec loads the MTP draft layer for the same rows
// before the expert cache is sized, so it gets the same slots; default mode keeps --spec's own rows (exact_draft_rows.hpp).
#include "strata/core/exact_draft_rows.hpp"
#include "strata/kernels/window_limits.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// a cache sized from what the draft rows leave of a card's free memory, as generate.cpp does: 12 GiB free, each
// held row 1.1 MiB (the draft logits) or 150 MiB (a heavier draft layer's), slots of 2.3 MB
int64_t slots_after(int64_t rows, int64_t row_bytes) {
    const int64_t free_b = 12ll << 30, blob = 2300000;
    return (free_b - rows * row_bytes) / blob;
}
}  // namespace

int main() {
    std::printf("exact_draft_rows_test\n");
    namespace c = strata::core;
    const int narrow = strata::kernels::kVerifyNarrowT, wide = strata::kernels::kWindowMaxT;

    // the Qwen3.8-Flash-Next engine's draft layer: --spec 1..16, --pipeline-windows 0 and 1
    for (int pw : {0, 1}) {
        bool same = true, as_before = true;
        const int64_t ref = slots_after(c::mtp_draft_rows(1, pw, true), 1153434);
        for (int spec = 1; spec <= wide; ++spec) {
            same = same && c::mtp_draft_rows(spec, pw, true) == narrow &&
                   slots_after(c::mtp_draft_rows(spec, pw, true), 1153434) == ref;
            as_before = as_before && c::mtp_draft_rows(spec, pw, false) == std::min(spec, narrow);
        }
        check(same, pw == 0 ? "MTP rows, EXACT: one count and one cache for --spec 1..16"
                            : "MTP rows, EXACT, --pipeline-windows 1: one count and one cache for --spec 1..16");
        check(as_before, pw == 0 ? "MTP rows, default: min(--spec, 8), as before"
                                 : "MTP rows, default, --pipeline-windows 1: min(--spec, 8), as before");
    }
    {
        bool narrow_always = true;
        for (int spec = 1; spec <= wide; ++spec)
            for (bool exact : {false, true}) narrow_always = narrow_always && c::mtp_draft_rows(spec, 2, exact) == narrow;
        check(narrow_always, "MTP rows, --pipeline-windows 2: the narrow window's, either mode");
    }

    // the window the default mode sizes differs by --spec (the reason for the rule): the model above shows it
    check(slots_after(c::mtp_draft_rows(2, 0, false), 157286400) != slots_after(c::mtp_draft_rows(4, 0, false), 157286400),
          "default mode: --spec 2 and 4 size different caches (what EXACT removes)");

    if (g_fail != 0) {
        std::printf("exact_draft_rows_test: %d failed\n", g_fail);
        return 1;
    }
    std::printf("exact_draft_rows_test: ok\n");
    return 0;
}

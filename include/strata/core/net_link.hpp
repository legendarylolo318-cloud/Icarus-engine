// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// What the LAN links (the expert link, net_experts.hpp; the image link, net_frame.hpp) share in their headers.

namespace strata::core::net {

/// The host's measure of a link: a round trip's time and the bulk rate.
struct LinkSpeed { double rtt_ms = 0, mb_s = 0; };

}  // namespace strata::core::net

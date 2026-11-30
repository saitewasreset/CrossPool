#pragma once

/// \file xpool/devkit/timeline/digest.hpp
/// \brief Allocation-free SHA-256 for exact immutable artifact bytes.

#include <array>
#include <cstddef>
#include <span>

namespace xpool::devkit::timeline {

/// SHA-256 digest in canonical byte order over exactly the supplied bytes.
/// Input remains stable during this bounded-memory operation; metadata callers
/// include its UTF-8 final newline. Uses FIPS 180-4 sections 5 and 6.2, with no
/// mutable global state or third-party runtime initialization.
/// \throws CollectionError with resource_budget for input beyond SHA-256's
/// representable bit length.
std::array<std::byte, 32> sha256(std::span<const std::byte> bytes);

} // namespace xpool::devkit::timeline

// toolboxes/image/src/io/deflate.hpp
//
// In-tree RFC 1951 Deflate/Inflate, RFC 1950 ZLIB wrapper, and
// CRC-32 / Adler-32 checksums. Zero external dependencies.
//
// Forwards to shared ops/deflate.hpp implementation.

#pragma once

#include <numkit/sys/deflate.hpp>

namespace numkit::image {

using sys::crc32;
using sys::adler32;
using sys::inflateRaw;
using sys::deflateRaw;
using sys::zlibDecompress;
using sys::zlibCompress;

} // namespace numkit::image

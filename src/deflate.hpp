// modules/image/src/deflate.hpp
//
// In-tree RFC 1951 Deflate/Inflate, RFC 1950 ZLIB wrapper, and
// CRC-32 / Adler-32 checksums over keel::compress.

#pragma once

#include <keel/array.h>
#include <keel/compress.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/error.hpp>

namespace numkit::image {

namespace detail {

[[noreturn]] inline void throwCompressError(const keel::Error &err, keel::StringRef fn)
{
    switch (err.code) {
        case keel::ErrorCode::EndOfFile:
            throw Error("deflate: unexpected end of stream",
                        0, 0, fn, "", "numkit:deflate:truncated");
        case keel::ErrorCode::OutOfRange:
            throw Error("deflate: decompressed output exceeds maximum allowed size",
                        0, 0, fn, "", "numkit:deflate:outputTooLarge");
        case keel::ErrorCode::NotSupported:
            throw Error("zlib: unsupported compression options",
                        0, 0, fn, "", "numkit:zlib:unsupported");
        default:
            throw Error("deflate: invalid or corrupted Deflate bitstream",
                        0, 0, fn, "", "numkit:deflate:corrupted");
    }
}

} // namespace detail

[[nodiscard]] inline keel::u32 crc32(const keel::u8 *data, keel::usize len) noexcept
{
    return keel::compress::crc32(keel::ByteRef(data, len));
}

[[nodiscard]] inline keel::u32 adler32(const keel::u8 *data, keel::usize len) noexcept
{
    return keel::compress::adler32(keel::ByteRef(data, len));
}

[[nodiscard]] inline keel::Array<keel::u8> inflateRaw(
    const keel::u8 *src, keel::usize len,
    keel::usize expectedSizeHint = 0u,
    keel::usize maxOutputBytes = keel::compress::kDefaultMaxDecompressBytes,
    keel::Allocator *alloc = nullptr)
{
    keel::compress::InflateOptions opts;
    opts.expected_size_hint = expectedSizeHint;
    opts.max_output_bytes = maxOutputBytes;
    auto res = keel::compress::inflate_raw(keel::ByteRef(src, len), opts, alloc);
    if (!res) detail::throwCompressError(res.error(), "inflateRaw");
    return keel::move(res.value());
}

[[nodiscard]] inline keel::Array<keel::u8> deflateRaw(
    const keel::u8 *src, keel::usize len,
    keel::i32 level = 6,
    keel::Allocator *alloc = nullptr)
{
    return keel::compress::deflate_raw(keel::ByteRef(src, len), level, alloc);
}

[[nodiscard]] inline keel::Array<keel::u8> zlibDecompress(
    const keel::u8 *src, keel::usize len,
    keel::usize expectedSizeHint = 0u,
    keel::usize maxOutputBytes = keel::compress::kDefaultMaxDecompressBytes,
    keel::Allocator *alloc = nullptr)
{
    keel::compress::InflateOptions opts;
    opts.expected_size_hint = expectedSizeHint;
    opts.max_output_bytes = maxOutputBytes;
    auto res = keel::compress::zlib_decompress(keel::ByteRef(src, len), opts, alloc);
    if (!res) detail::throwCompressError(res.error(), "zlibDecompress");
    return keel::move(res.value());
}

[[nodiscard]] inline keel::Array<keel::u8> zlibCompress(
    const keel::u8 *src, keel::usize len,
    keel::i32 level = 6,
    keel::Allocator *alloc = nullptr)
{
    return keel::compress::zlib_compress(keel::ByteRef(src, len), level, alloc);
}

} // namespace numkit::image

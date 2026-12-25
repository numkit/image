// toolboxes/image/src/webp_codec.hpp
//
// In-tree WebP (.webp) decoder and lossless VP8L encoder backed by keel::imagefile.

#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/string.h>
#include <numkit/image.hpp>
#include <numkit/value/value.hpp>

namespace numkit::image {

/// Decode a WebP image from an in-memory byte buffer.
/// @return HxWx3 uint8 (RGB) or HxWx4 uint8 (RGBA).
NUMKIT_IMAGE_API Value readWebp(const keel::u8 *data, keel::usize len,
                                keel::Allocator *mr = nullptr);

struct WebpImreadResult {
    Value image;
    Value map;
    Value alpha;
};

/// Three-output WebP decoder (`[A, map, transparency] = imread(...)`) splitting alpha into `alpha`.
NUMKIT_IMAGE_API WebpImreadResult readWebpForImread(const keel::u8 *data, keel::usize len,
                                                    keel::Allocator *mr = nullptr);

/// Encode an image Value to lossless VP8L WebP bytes.
/// @param A Image (HxW grayscale, HxWx3 RGB, or HxWx4 RGBA uint8).
NUMKIT_IMAGE_API keel::String writeWebpToBytes(const Value &A);

/// Encode an image Value (optionally with an explicit 2-D `alpha` matrix) to lossless VP8L WebP bytes.
NUMKIT_IMAGE_API keel::String writeWebpExToBytes(const Value &A, const Value &alpha);

/// Inspect a WebP header without decoding all pixels.
NUMKIT_IMAGE_API bool peekWebp(const keel::u8 *data, keel::usize len,
                               keel::u32 &W, keel::u32 &H,
                               keel::u16 &bitsPerSample, keel::u16 &channels);

} // namespace numkit::image

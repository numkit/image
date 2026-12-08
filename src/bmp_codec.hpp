// toolboxes/image/src/io/bmp_codec.hpp
//
// In-tree Windows Bitmap (.bmp) decoder and encoder. Zero external dependencies.

#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/string.h>
#include <numkit/image.hpp>
#include <numkit/value/value.hpp>

namespace numkit::image {

/// Decode a BMP image from an in-memory byte buffer.
/// @return HÃ—W uint8 (grayscale) or HÃ—WÃ—3/4 uint8 (truecolor RGB/RGBA).
NUMKIT_IMAGE_API Value readBmp(const keel::u8 *data, keel::usize len,
                               keel::Allocator *mr = nullptr);

/// Encode an image Value to BMP format bytes.
/// @param A Image (HÃ—W grayscale, HÃ—WÃ—3 RGB, or HÃ—WÃ—4 RGBA uint8).
NUMKIT_IMAGE_API keel::String writeBmpToBytes(const Value &A);

/// Inspect a BMP header without decoding all pixels.
NUMKIT_IMAGE_API bool peekBmp(const keel::u8 *data, keel::usize len,
                              keel::u32 &W, keel::u32 &H,
                              keel::u16 &bitsPerSample, keel::u16 &channels);

} // namespace numkit::image

// toolboxes/image/src/io/jpeg_codec.hpp
//
// In-tree Baseline JPEG (.jpg, .jpeg) decoder and encoder.
// Zero external dependencies.

#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/string.h>
#include <numkit/image.hpp>
#include <numkit/value/value.hpp>

namespace numkit::image {

/// Decode a JPEG image from an in-memory byte buffer.
/// @return HÃ—W uint8 (grayscale) or HÃ—WÃ—3 uint8 (truecolor RGB).
NUMKIT_IMAGE_API Value readJpeg(const keel::u8 *data, keel::usize len,
                                keel::Allocator *mr = nullptr);

/// Encode an image Value to JPEG format bytes.
/// @param A        Image (uint8; HÃ—W grayscale or HÃ—WÃ—3 RGB).
/// @param quality  Quality level (1..100, default 90).
NUMKIT_IMAGE_API keel::String writeJpegToBytes(const Value &A, keel::i32 quality = 90);

/// Inspect a JPEG header without decoding pixels.
NUMKIT_IMAGE_API bool peekJpeg(const keel::u8 *data, keel::usize len,
                               keel::u32 &W, keel::u32 &H,
                               keel::u16 &bitsPerSample, keel::u16 &channels);

} // namespace numkit::image

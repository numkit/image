// toolboxes/image/src/io/io_detail.hpp
//
// Private (src-only) declarations shared inside modules/image/src. NOT part of
// the public image API — both native disk I/O and the VFS-backed imread
// entry funnel pixel decoding through imreadFromBytes().
#pragma once

#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/utf8.h>
#include <numkit/value/value.hpp>
namespace numkit::image {

// Lower-cased file extension (without the dot), or "" if none. Used by both
// the native and VFS imread/imwrite paths to dispatch on format.
inline keel::String lowerExt(keel::StringRef pathRef) {
    auto dot = pathRef.rfind('.');
    if (dot == keel::kInvalidIndex) return {};
    keel::String e = keel::String::from(pathRef.substr(dot + 1));
    e.to_ascii_lower_in_place();
    return e;
}

// True if the byte buffer carries a TIFF magic header (II*. or MM.*, classic
// or BigTIFF).
bool isTiffBytes(keel::StringRef b);

// Decode an image from in-memory bytes â€” the single place pixels are produced.
Value imreadFromBytes(keel::StringRef bytes, keel::Allocator *mr);

} // namespace numkit::image

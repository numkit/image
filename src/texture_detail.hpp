// modules/image/src/texture/texture_detail.hpp
//
// Private (src-only) GrayLimits helpers shared inside modules/image/src.
// NOT part of the public image API.
#pragma once

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/core.h>
#include "type_gates.hpp"
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::image {

// Data-range limits = [min(I(:)) max(I(:))] over the actual pixel values.
inline void data_gray_limits(const Value &I, keel::f64 &lo, keel::f64 &hi)
{
    const keel::usize n = I.numel();
    if (n == 0u) {
        lo = 0.0;
        hi = 1.0;
        return;
    }
    keel::ArenaTemp scratch = keel::get_scratch();
    const auto dv = coerce::viewDouble(I, scratch);
    const auto mm = keel::minmax_element(dv.data(), dv.data() + dv.size());
    lo = *mm.min;
    hi = *mm.max;
}

// Default GrayLimits:
//   uint8 -> [0, 255], uint16 -> [0, 65535], int16 -> [-32768, 32767],
//   logical -> [0, 1], single/double -> [min(I), max(I)].
inline void default_gray_limits(const Value &I, keel::f64 &lo, keel::f64 &hi)
{
    if (I.isLogical()) {
        lo = 0.0;
        hi = 1.0;
        return;
    }
    if (internal::isStdImageIntClass(I.type()) && tryIntTypeRange(I.type(), lo, hi))
        return;
    data_gray_limits(I, lo, hi);
}

} // namespace numkit::image

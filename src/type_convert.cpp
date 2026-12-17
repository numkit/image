// toolboxes/image/src/type_convert/type_convert.cpp

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/format.h>
#include <stem/image.h>
#include <keel/memory.h>
#include <keel/array.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/utf8.h>
#include <keel/vmath.h>
#include <numkit/image.hpp>
#include "type_gates.hpp"

#include "image_internal.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>
#include <keel/tuple.h>

namespace numkit::image {

namespace {

// Convert to DOUBLE or SINGLE in [0, 1] using SIMD fast-paths for standard classes.
template <typename Float>
Value to_float_impl(const Value &x, ValueType target, keel::Allocator *mr) {
    const keel::usize n = x.numel();
    Value out = x.isScalar() ? Value::matrix(1, 1, target, mr)
                             : Value::forDimsUninit(x.dims(), target, mr);
    if (n == 0u) return out;

    const ValueType xt = x.type();
    if (!x.isComplex()) {
        if constexpr (keel::IsSame<Float, keel::f64>) {
            keel::f64 *od = out.dataMut<keel::f64>();
            if (xt == ValueType::DOUBLE) {
                keel::copy_n(x.data<keel::f64>(), n, od);
                return out;
            }
            if (xt == ValueType::SINGLE) {
                keel::vmath::convert(x.data<keel::f32>(), od, n);
                return out;
            }
            if (xt == ValueType::UINT8) {
                keel::vmath::u8_to_unit_f64(x.data<keel::u8>(), od, n);
                return out;
            }
            if (xt == ValueType::UINT16) {
                keel::vmath::u16_to_unit_f64(x.data<keel::u16>(), od, n);
                return out;
            }
            if (xt == ValueType::INT16) {
                keel::vmath::i16_to_unit_f64(x.data<keel::i16>(), od, n);
                return out;
            }
            if (xt == ValueType::LOGICAL) {
                keel::vmath::logical_to_float(x.logicalSpan().data(), od, n);
                return out;
            }
        } else {
            keel::f32 *od = out.dataMut<keel::f32>();
            if (xt == ValueType::DOUBLE) {
                keel::vmath::convert(x.data<keel::f64>(), od, n);
                return out;
            }
            if (xt == ValueType::SINGLE) {
                keel::copy_n(x.data<keel::f32>(), n, od);
                return out;
            }
            if (xt == ValueType::UINT8) {
                stem::image::u8_to_unit_f32(keel::ArrayRef<keel::u8>(x.data<keel::u8>(), n),
                                            keel::MutArrayRef<keel::f32>(od, n));
                return out;
            }
            if (xt == ValueType::UINT16) {
                stem::image::u16_to_unit_f32(keel::ArrayRef<keel::u16>(x.data<keel::u16>(), n),
                                             keel::MutArrayRef<keel::f32>(od, n));
                return out;
            }
            if (xt == ValueType::INT16) {
                stem::image::i16_to_unit_f32(keel::ArrayRef<keel::i16>(x.data<keel::i16>(), n),
                                             keel::MutArrayRef<keel::f32>(od, n));
                return out;
            }
            if (xt == ValueType::LOGICAL) {
                keel::vmath::logical_to_float(x.logicalSpan().data(), od, n);
                return out;
            }
        }
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    return fromBuffer(x.dims(), coerce::viewDouble(x, scratch), target, mr);
}

// Saturating float->int and bit-replicated/rescaled int->int conversions.
Value to_int_impl(const Value &x, ValueType target, keel::Allocator *mr) {
    const keel::usize n = x.numel();
    Value out = x.isScalar() ? Value::matrix(1, 1, target, mr)
                             : Value::forDimsUninit(x.dims(), target, mr);
    if (n == 0u) return out;

    const ValueType xt = x.type();
    if (isFloatType(xt) || xt == ValueType::LOGICAL) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto xv = coerce::viewDouble(x, scratch);
        if (target == ValueType::UINT8) {
            stem::image::unit_f64_to_u8(xv, keel::MutArrayRef<keel::u8>(out.dataMut<keel::u8>(), n));
        } else if (target == ValueType::UINT16) {
            stem::image::unit_f64_to_u16(xv, keel::MutArrayRef<keel::u16>(out.dataMut<keel::u16>(), n));
        } else {
            stem::image::unit_f64_to_i16(xv, keel::MutArrayRef<keel::i16>(out.dataMut<keel::i16>(), n));
        }
        return out;
    }

    if (xt == ValueType::UINT8) {
        const keel::ArrayRef<keel::u8> src(x.data<keel::u8>(), n);
        if (target == ValueType::UINT8) {
            keel::copy_n(src.data(), n, out.dataMut<keel::u8>());
        } else if (target == ValueType::UINT16) {
            stem::image::u8_to_u16_bitrep(src, keel::MutArrayRef<keel::u16>(out.dataMut<keel::u16>(), n));
        } else {
            stem::image::u8_to_i16_bitrep(src, keel::MutArrayRef<keel::i16>(out.dataMut<keel::i16>(), n));
        }
        return out;
    }
    if (xt == ValueType::UINT16) {
        const keel::ArrayRef<keel::u16> src(x.data<keel::u16>(), n);
        if (target == ValueType::UINT16) {
            keel::copy_n(src.data(), n, out.dataMut<keel::u16>());
        } else if (target == ValueType::UINT8) {
            stem::image::u16_to_u8_div257(src, keel::MutArrayRef<keel::u8>(out.dataMut<keel::u8>(), n));
        } else {
            stem::image::u16_to_i16_bias(src, keel::MutArrayRef<keel::i16>(out.dataMut<keel::i16>(), n));
        }
        return out;
    }
    if (xt == ValueType::INT16) {
        const keel::ArrayRef<keel::i16> src(x.data<keel::i16>(), n);
        if (target == ValueType::INT16) {
            keel::copy_n(src.data(), n, out.dataMut<keel::i16>());
        } else if (target == ValueType::UINT16) {
            stem::image::i16_to_u16_bias(src, keel::MutArrayRef<keel::u16>(out.dataMut<keel::u16>(), n));
        } else {
            stem::image::i16_to_u8_div257(src, keel::MutArrayRef<keel::u8>(out.dataMut<keel::u8>(), n));
        }
        return out;
    }
    throw Error("im2int: unsupported source class", 0, 0, "im2int", "",
                "numkit:im2int:badtype");
}

void checkRgb2grayArgs(const Value &x)
{
    const auto &d = x.dims();
    const bool isRgb3d = d.is3D() && d.pages() == 3u;
    const bool isCmap2d = !d.is3D() && d.cols() == 3u;
    if (!isRgb3d && !isCmap2d)
        throw Error("rgb2gray: input must be HxWx3 or Nx3 colormap", 0, 0, "rgb2gray", "",
                    "numkit:rgb2gray:size");
}

bool parseIndexedFlag(const Value &opt, keel::StringRef fn)
{
    if (opt.isUnset()) return false;
    if (!opt.isText()) {
        throw Error(keel::format("{}: option must be 'indexed'", fn),
                    0, 0, fn, "", keel::format("numkit:{}:flag", fn));
    }
    const keel::String s = opt.toString();
    if (s.equals_ignore_ascii_case("indexed")) return true;
    throw Error(keel::format("{}: unrecognized option '{}'", fn, s.as_ref()),
                0, 0, fn, "", keel::format("numkit:{}:flag", fn));
}

Value allocLike(const Value &x, ValueType target, keel::Allocator *mr)
{
    return x.isScalar() ? Value::matrix(1, 1, target, mr)
                        : Value::forDimsUninit(x.dims(), target, mr);
}

Value indexedToFloatImpl(const Value &x, ValueType target, keel::StringRef fn, keel::Allocator *mr)
{
    if (x.isComplex())
        throw Error(keel::format("{}: indexed image must be real", fn),
                    0, 0, fn, "", keel::format("numkit:{}:complex", fn));
    const ValueType xt = x.type();
    if (xt != ValueType::DOUBLE && xt != ValueType::SINGLE &&
        xt != ValueType::UINT8 && xt != ValueType::UINT16) {
        throw Error(keel::format("{}: indexed image must be double, single, uint8, or uint16", fn),
                    0, 0, fn, "", keel::format("numkit:{}:class", fn));
    }
    if (xt == target) return x;
    if (xt == ValueType::DOUBLE && target == ValueType::SINGLE)
        return fromBuffer(x.dims(), x.span<keel::f64>(), ValueType::SINGLE, mr);
    if (xt == ValueType::SINGLE && target == ValueType::DOUBLE)
        return fromBuffer(x.dims(), x.span<keel::f32>(), ValueType::DOUBLE, mr);

    const keel::usize n = x.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (target == ValueType::DOUBLE) {
        Value out = allocLike(x, ValueType::DOUBLE, mr);
        if (n == 0u) return out;
        if (xt == ValueType::UINT8)
            stem::image::indexed_u8_to_float(x.span<keel::u8>(), out.spanMut<keel::f64>());
        else
            stem::image::indexed_u16_to_float(x.span<keel::u16>(), out.spanMut<keel::f64>());
        return out;
    }
    if (n == 0u) return allocLike(x, ValueType::SINGLE, mr);
    keel::Array<keel::f64> tmp(n, scratch.allocator());
    if (xt == ValueType::UINT8)
        stem::image::indexed_u8_to_float(x.span<keel::u8>(), tmp.as_mut_ref());
    else
        stem::image::indexed_u16_to_float(x.span<keel::u16>(), tmp.as_mut_ref());
    return fromBuffer(x.dims(), tmp.as_ref(), ValueType::SINGLE, mr);
}

Value indexedToUintImpl(const Value &x, ValueType target, keel::StringRef fn, keel::Allocator *mr)
{
    if (x.isComplex())
        throw Error(keel::format("{}: indexed image must be real", fn),
                    0, 0, fn, "", keel::format("numkit:{}:complex", fn));
    const ValueType xt = x.type();
    if (xt != ValueType::DOUBLE && xt != ValueType::SINGLE &&
        xt != ValueType::UINT8 && xt != ValueType::UINT16) {
        throw Error(keel::format("{}: indexed image must be double, single, uint8, or uint16", fn),
                    0, 0, fn, "", keel::format("numkit:{}:class", fn));
    }
    if (xt == target) return x;
    Value out = allocLike(x, target, mr);
    const keel::usize n = x.numel();
    if (n == 0u) return out;

    if (xt == ValueType::UINT8 && target == ValueType::UINT16) {
        stem::image::indexed_u8_to_u16(x.span<keel::u8>(), out.spanMut<keel::u16>());
        return out;
    }
    if (xt == ValueType::UINT16 && target == ValueType::UINT8) {
        if (stem::image::indexed_u16_to_u8(x.span<keel::u16>(), out.spanMut<keel::u8>()).is_err())
            throw Error("im2uint8: indexed image values exceed 255", 0, 0, fn, "", "numkit:im2uint8:range");
        return out;
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    if (target == ValueType::UINT8) {
        if (stem::image::indexed_float_to_u8(xv, out.spanMut<keel::u8>()).is_err())
            throw Error("im2uint8: indexed image values must be in [1, 256]", 0, 0, fn, "", "numkit:im2uint8:range");
    } else {
        if (stem::image::indexed_float_to_u16(xv, out.spanMut<keel::u16>()).is_err())
            throw Error("im2uint16: indexed image values must be in [1, 65536]", 0, 0, fn, "", "numkit:im2uint16:range");
    }
    return out;
}

} // anonymous

namespace detail {

Value im2double(const Value &x, keel::Allocator *mr) {
    if (x.type() == ValueType::DOUBLE) return x;
    return to_float_impl<keel::f64>(x, ValueType::DOUBLE, mr);
}

Value im2single(const Value &x, keel::Allocator *mr) {
    if (x.type() == ValueType::SINGLE) return x;
    return to_float_impl<keel::f32>(x, ValueType::SINGLE, mr);
}

Value im2uint8(const Value &x, keel::Allocator *mr) {
    if (x.type() == ValueType::UINT8) return x;
    return to_int_impl(x, ValueType::UINT8, mr);
}

Value im2uint16(const Value &x, keel::Allocator *mr) {
    if (x.type() == ValueType::UINT16) return x;
    return to_int_impl(x, ValueType::UINT16, mr);
}

} // namespace detail

Value im2double(const Value &x, const Value &opt, keel::Allocator *mr)
{
    if (parseIndexedFlag(opt, "im2double"))
        return indexedToFloatImpl(x, ValueType::DOUBLE, "im2double", mr);
    return detail::im2double(x, mr);
}

Value im2single(const Value &x, const Value &opt, keel::Allocator *mr)
{
    if (parseIndexedFlag(opt, "im2single"))
        return indexedToFloatImpl(x, ValueType::SINGLE, "im2single", mr);
    return detail::im2single(x, mr);
}

Value im2uint8(const Value &x, const Value &opt, keel::Allocator *mr)
{
    if (parseIndexedFlag(opt, "im2uint8"))
        return indexedToUintImpl(x, ValueType::UINT8, "im2uint8", mr);
    return detail::im2uint8(x, mr);
}

Value im2uint16(const Value &x, const Value &opt, keel::Allocator *mr)
{
    if (parseIndexedFlag(opt, "im2uint16"))
        return indexedToUintImpl(x, ValueType::UINT16, "im2uint16", mr);
    return detail::im2uint16(x, mr);
}

Value im2int16(const Value &x, keel::Allocator *mr) {
    if (x.type() == ValueType::INT16) return x;
    return to_int_impl(x, ValueType::INT16, mr);
}

Value mat2gray(const Value &x, const Value &range, keel::Allocator *mr)
{
    keel::f64 lo = keel::Limits<keel::f64>::quiet_nan();
    keel::f64 hi = keel::Limits<keel::f64>::quiet_nan();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!range.isUnset() && !range.isEmpty()) {
        if (!range.isNumeric() || range.numel() != 2u)
            throw Error("mat2gray: range must be a 2-element numeric vector",
                        0, 0, "mat2gray", "", "numkit:mat2gray:size");
        const auto rv = coerce::viewDouble(range, scratch);
        lo = rv[0];
        hi = rv[1];
    }
    const keel::usize n = x.numel();
    Value out = x.isScalar() ? Value::matrix(1, 1, ValueType::DOUBLE, mr)
                             : Value::forDimsUninit(x.dims(), ValueType::DOUBLE, mr);
    if (n == 0u) return out;
    stem::image::mat2gray_f64(coerce::viewDouble(x, scratch), lo, hi,
                              keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), n));
    return out;
}

namespace detail {

Value rgb2gray(const Value &x, keel::Allocator *mr)
{
    checkRgb2grayArgs(x);
    const auto &d = x.dims();
    if (!d.is3D() && d.cols() == 3u) {
        const keel::usize N = d.rows();
        Value out = Value::matrix(N, 3u, ValueType::DOUBLE, mr);
        if (N == 0u) return out;
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const Value cmapD = (x.type() == ValueType::DOUBLE) ? x : detail::im2double(x, scratch.allocator());
        stem::image::cmap2gray_nx3(coerce::viewDouble(cmapD, scratch), N, out.spanMut<keel::f64>());
        return out;
    }
    const keel::usize H = d.rows(), W = d.cols();
    const keel::usize plane = H * W;
    Value out = Value::matrix(H, W, x.type(), mr);

    if (x.type() == ValueType::UINT8) {
        const keel::u8 *R = x.data<keel::u8>();
        keel::discard(stem::image::rgb_to_gray_planar(
            keel::ArrayRef<keel::u8>(R, plane),
            keel::ArrayRef<keel::u8>(R + plane, plane),
            keel::ArrayRef<keel::u8>(R + 2 * plane, plane),
            keel::MutArrayRef<keel::u8>(out.dataMut<keel::u8>(), plane)));
        return out;
    }
    if (x.type() == ValueType::DOUBLE) {
        const keel::f64 *R = x.data<keel::f64>();
        keel::discard(stem::image::rgb_to_gray_planar(
            keel::ArrayRef<keel::f64>(R, plane),
            keel::ArrayRef<keel::f64>(R + plane, plane),
            keel::ArrayRef<keel::f64>(R + 2 * plane, plane),
            keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), plane)));
        return out;
    }
    if (x.type() == ValueType::SINGLE) {
        const keel::f32 *R = x.data<keel::f32>();
        keel::discard(stem::image::rgb_to_gray_planar(
            keel::ArrayRef<keel::f32>(R, plane),
            keel::ArrayRef<keel::f32>(R + plane, plane),
            keel::ArrayRef<keel::f32>(R + 2 * plane, plane),
            keel::MutArrayRef<keel::f32>(out.dataMut<keel::f32>(), plane)));
        return out;
    }
    if (x.type() == ValueType::UINT16) {
        const keel::u16 *R = x.data<keel::u16>();
        keel::discard(stem::image::rgb_to_gray_planar(
            keel::ArrayRef<keel::u16>(R, plane),
            keel::ArrayRef<keel::u16>(R + plane, plane),
            keel::ArrayRef<keel::u16>(R + 2 * plane, plane),
            keel::MutArrayRef<keel::u16>(out.dataMut<keel::u16>(), plane)));
        return out;
    }
    if (x.type() == ValueType::INT16) {
        const keel::i16 *R = x.data<keel::i16>();
        keel::discard(stem::image::rgb_to_gray_planar(
            keel::ArrayRef<keel::i16>(R, plane),
            keel::ArrayRef<keel::i16>(R + plane, plane),
            keel::ArrayRef<keel::i16>(R + 2 * plane, plane),
            keel::MutArrayRef<keel::i16>(out.dataMut<keel::i16>(), plane)));
        return out;
    }

    throw Error("rgb2gray: unsupported class", 0, 0, "rgb2gray", "",
                "numkit:rgb2gray:badtype");
}

} // namespace detail

Value rgb2gray(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::unused(opts);
    return detail::rgb2gray(x, mr);
}

Value im2gray(const Value &x, keel::Allocator *mr) {
    const auto &d = x.dims();
    if (d.is3D() && d.pages() == 3) return detail::rgb2gray(x, mr);
    if (d.ndim() > 2u)
        throw Error("im2gray: multi-channel image must be M-by-N-by-3", 0, 0, "im2gray", "",
                    "numkit:im2gray:size");
    return x;  // already grayscale
}

namespace {

bool spatial_pages_eq(const Value &x, keel::usize want) {
    const auto &d = x.dims();
    if (d.is3D()) return d.pages() == want;
    return want == 1;
}

bool is_float_unit_image(const Value &x) {
    if (!isFloatType(x.type())) return false;
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    return stem::image::is_unit_range_nonempty_f64(coerce::viewDouble(x, scratch));
}

bool is_pos_int_float(const Value &x) {
    if (!isFloatType(x.type())) return false;
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    return stem::image::is_positive_integers_nonempty_f64(coerce::viewDouble(x, scratch));
}

bool all_zero_or_one(const Value &x) {
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    return stem::image::all_zero_or_one_f64(coerce::viewDouble(x, scratch));
}

inline Value bool_scalar(bool b, keel::Allocator *mr) {
    return Value::logicalScalar(b, mr);
}

void checkIptnum2ordinalArgs(keel::f64 n)
{
    if (!keel::is_finite(n) || n <= 0.0 || n != keel::floor(n))
        throw Error("iptnum2ordinal: num must be a real positive integer",
                    0, 0, "iptnum2ordinal", "", "numkit:iptnum2ordinal:n");
}

void checkImcastArgs(keel::StringRef type, keel::String &lo)
{
    lo = keel::String::from(type);
    lo.to_ascii_lower_in_place();
    if (lo != "double" && lo != "single" && lo != "uint8" &&
        lo != "uint16" && lo != "int16" && lo != "logical")
        throw Error("imcast: unsupported TYPE", 0, 0, "imcast", "",
                    "numkit:imcast:type");
}

} // anonymous

Value iptnum2ordinal(const Value &num, keel::Allocator *mr)
{
    const keel::f64 n = num.toScalar();
    checkIptnum2ordinalArgs(n);

    static constexpr keel::StringRef kWords[] = {
        "",         "first",      "second",   "third",
        "fourth",   "fifth",      "sixth",    "seventh",
        "eighth",   "ninth",      "tenth",    "eleventh",
        "twelfth",  "thirteenth", "fourteenth","fifteenth",
        "sixteenth","seventeenth","eighteenth","nineteenth",
        "twentieth"
    };

    const keel::i64 ll = keel::as<keel::i64>(n);
    keel::String s;
    if (ll >= 1 && ll <= 20) {
        s.assign(kWords[ll]);
    } else {
        s = keel::format("{}", ll);
        const char last = s.back();
        keel::StringRef suffix = "th";
        if      (last == '1') suffix = "st";
        else if (last == '2') suffix = "nd";
        else if (last == '3') suffix = "rd";
        s.append(suffix);
    }
    return Value::fromString(s, mr);
}

Value imcast(const Value &I, const Value &targetType, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::unused(opts);
    if (!targetType.isText())
        throw Error("imcast: TYPE must be a string",
                    0, 0, "imcast", "", "numkit:imcast:type");
    keel::String lo;
    checkImcastArgs(targetType.asStringRef(), lo);

    if (lo == mtypeName(I.type())) return I;

    if (lo == "double")  return detail::im2double(I, mr);
    if (lo == "single")  return detail::im2single(I, mr);
    if (lo == "uint8")   return detail::im2uint8(I, mr);
    if (lo == "uint16")  return detail::im2uint16(I, mr);
    if (lo == "int16")   return im2int16(I, mr);
    if (lo == "logical") {
        Value out = Value::forDims(I.dims(), ValueType::LOGICAL, mr);
        const keel::usize N = I.numel();
        if (N > 0u) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            stem::image::nonzero_nonnan_to_u8(
                coerce::viewDouble(I, scratch),
                keel::MutArrayRef<keel::u8>(out.logicalSpanMut().data(), N));
        }
        return out;
    }
    throw Error("imcast: unsupported TYPE", 0, 0, "imcast", "",
                "numkit:imcast:type");
}

namespace {

Value gray_colormap(keel::i32 n, keel::Allocator *mr)
{
    const keel::usize nu = keel::as<keel::usize>(keel::max(n, 0));
    Value map = Value::matrix(nu, 3, ValueType::DOUBLE, mr);
    stem::image::fill_gray_colormap(
        keel::MutArrayRef<keel::f64>(map.dataMut<keel::f64>(), 3u * nu), nu);
    return map;
}

void checkGray2indArgs(keel::i32 n)
{
    if (n < 1 || n > 65536)
        throw Error("gray2ind: N must be in [1, 65536]",
                    0, 0, "gray2ind", "", "numkit:gray2ind:n");
}

void checkInd2grayArgs(const Value &idx, const Value &map)
{
    const ValueType xt = idx.type();
    if (!(xt == ValueType::DOUBLE || xt == ValueType::SINGLE
          || xt == ValueType::UINT8 || xt == ValueType::UINT16
          || xt == ValueType::LOGICAL))
        internal::requireImageClass(idx, "ind2gray", "X", 1,
                                    internal::ImgClasses::DoubleOnly);
    internal::requireColormap(map, "ind2gray", 2);
    if (map.numel() == 0)
        throw Error("ind2gray: requires (X, MAP) with non-empty MAP",
                    0, 0, "ind2gray", "", "numkit:ind2gray:nargin");
    if (map.dims().cols() != 3 || map.dims().is3D())
        throw Error("ind2gray: MAP must be N-by-3",
                    0, 0, "ind2gray", "", "numkit:ind2gray:map");
    if (map.dims().rows() < 1)
        throw Error("ind2gray: MAP must have at least one row",
                    0, 0, "ind2gray", "", "numkit:ind2gray:emptyMap");
}

void checkInd2rgbArgs(const Value &idx, const Value &map)
{
    const ValueType xt = idx.type();
    if (!(xt == ValueType::DOUBLE || xt == ValueType::SINGLE
          || xt == ValueType::UINT8 || xt == ValueType::UINT16
          || xt == ValueType::INT16 || xt == ValueType::CHAR))
        internal::requireImageClass(idx, "ind2rgb", "X", 1,
                                    internal::ImgClasses::DoubleOnly);
    internal::requireRealKernelImage(map, "ind2rgb", "map", 2);
    if (map.type() != ValueType::DOUBLE)
        internal::requireImageClass(map, "ind2rgb", "map", 2,
                                    internal::ImgClasses::AnyNumericReal);
}

void checkGetrangefromclassArgs(const Value &I)
{
    const ValueType t = I.type();
    if (!isFloatType(t) && t != ValueType::LOGICAL && !internal::isStdImageIntClass(t))
        throw Error("getrangefromclass: unrecognized image class",
                    0, 0, "getrangefromclass", "",
                    "numkit:getrangefromclass:cls");
}

void checkIntlutArgs(const Value &A, const Value &LUT, keel::usize &expectedLen)
{
    const ValueType atype = A.type();
    const ValueType ltype = LUT.type();
    if (!internal::isStdImageIntClass(atype))
        throw Error("intlut: A must be uint8, uint16, or int16",
                    0, 0, "intlut", "", "numkit:intlut:atype");
    expectedLen = (atype == ValueType::UINT8) ? 256u : 65536u;
    if (!internal::isStdImageIntClass(ltype))
        throw Error("intlut: LUT must be uint8, uint16, or int16",
                    0, 0, "intlut", "", "numkit:intlut:luttype");
    if (LUT.numel() != expectedLen)
        throw Error("intlut: LUT length does not match input class range",
                    0, 0, "intlut", "", "numkit:intlut:lutsize");
}

} // anonymous

void gray2ind(const Value &I, const Value &nArg, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::i32 n = (I.type() == ValueType::LOGICAL) ? 2 : 64;
    if (!nArg.isUnset() && !nArg.isEmpty()) {
        const keel::f64 nv = argcheck::expectedReal(nArg, 2, "n", "gray2ind");
        keel::discard(argcheck::expectedInteger(nv, 2, "n", "gray2ind"));
        argcheck::expectedBetween(nv, 1, 65536, 2, "n", "gray2ind");
        n = keel::as<keel::i32>(nv);
    }
    checkGray2indArgs(n);

    const ValueType cls = I.type();
    if (!isFloatType(cls) && cls != ValueType::LOGICAL && !internal::isStdImageIntClass(cls))
        throw Error("gray2ind: unsupported class", 0, 0, "gray2ind", "", "numkit:gray2ind:cls");

    const keel::usize N = I.numel();
    const ValueType outT = (n <= 256) ? ValueType::UINT8 : ValueType::UINT16;
    Value out = Value::forDims(I.dims(), outT, mr);
    Value map = gray_colormap(n, mr);
    if (N == 0u) {
        if (!outs.empty()) outs[0] = keel::move(out);
        if (outs.size() > 1u) outs[1] = keel::move(map);
        return;
    }

    keel::f64 low = 0.0, hi = 1.0;
    if (tryIntTypeRange(cls, low, hi)) {
        // integer bounds populated directly
    } else {
        low = 0.0;
        hi = 1.0;
    }
    const keel::f64 scale = hi - low;
    const bool isFloat = isFloatType(cls);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto iv = coerce::viewDouble(I, scratch);
    const bool ok = (outT == ValueType::UINT8)
        ? stem::image::gray2ind_quantize_u8(
              iv, isFloat, low, scale, n, keel::MutArrayRef<keel::u8>(out.dataMut<keel::u8>(), N))
        : stem::image::gray2ind_quantize_u16(
              iv, isFloat, low, scale, n, keel::MutArrayRef<keel::u16>(out.dataMut<keel::u16>(), N));
    if (!ok)
        throw Error("gray2ind: float values must be in [0, 1]",
                    0, 0, "gray2ind", "", "numkit:gray2ind:range");
    if (!outs.empty()) outs[0] = keel::move(out);
    if (outs.size() > 1u) outs[1] = keel::move(map);
}

Value ind2gray(const Value &idx, const Value &mapIn, keel::Allocator *mr)
{
    const Value map = mapIn.isUnset() ? Value() : (mapIn.isEmpty() ? Value() : mapIn);
    checkInd2grayArgs(idx, map);
    Value idxUsed = (idx.type() == ValueType::LOGICAL)
        ? internal::coerceToDoubleImage(idx, mr) : Value(idx);
    const keel::usize M = map.dims().rows();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> graycm(M, 0.0, scratch.allocator());
    stem::image::colormap_to_gray(coerce::viewDouble(map, scratch), M, graycm.as_mut_ref());

    const auto &d = idxUsed.dims();
    const keel::usize N = idxUsed.numel();
    const ValueType outT = idxUsed.type();

    if (N == 0u) {
        if (outT != ValueType::DOUBLE && outT != ValueType::SINGLE &&
            outT != ValueType::UINT8 && outT != ValueType::UINT16 &&
            outT != ValueType::LOGICAL)
            throw Error("ind2gray: X must be double, single, uint8, uint16, or logical",
                        0, 0, "ind2gray", "", "numkit:ind2gray:cls");
        return Value::forDims(d, outT, mr);
    }

    if (outT == ValueType::DOUBLE) {
        Value out = Value::forDims(d, ValueType::DOUBLE, mr);
        stem::image::ind2gray_float(
            coerce::viewDouble(idxUsed, scratch), graycm.as_ref(),
            keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), N));
        return out;
    }
    if (outT == ValueType::SINGLE) {
        keel::Array<keel::f64> tmp(N, 0.0, scratch.allocator());
        stem::image::ind2gray_float(coerce::viewDouble(idxUsed, scratch), graycm.as_ref(), tmp.as_mut_ref());
        return fromBuffer(d, tmp.as_ref(), ValueType::SINGLE, mr);
    }
    if (outT == ValueType::UINT8) {
        Value out = Value::forDims(d, ValueType::UINT8, mr);
        stem::image::ind2gray_u8(
            keel::ArrayRef<keel::u8>(idx.data<keel::u8>(), N), graycm.as_ref(),
            keel::MutArrayRef<keel::u8>(out.dataMut<keel::u8>(), N));
        return out;
    }
    if (outT == ValueType::UINT16) {
        Value out = Value::forDims(d, ValueType::UINT16, mr);
        stem::image::ind2gray_u16(
            keel::ArrayRef<keel::u16>(idx.data<keel::u16>(), N), graycm.as_ref(),
            keel::MutArrayRef<keel::u16>(out.dataMut<keel::u16>(), N));
        return out;
    }
    if (outT == ValueType::LOGICAL) {
        Value out = Value::forDims(d, ValueType::UINT8, mr);
        stem::image::ind2gray_u8(
            keel::ArrayRef<keel::u8>(idx.logicalSpan().data(), N), graycm.as_ref(),
            keel::MutArrayRef<keel::u8>(out.dataMut<keel::u8>(), N));
        return out;
    }
    throw Error("ind2gray: X must be double, single, uint8, uint16, or logical",
                0, 0, "ind2gray", "", "numkit:ind2gray:cls");
}

Value ind2rgb(const Value &idx, const Value &map, keel::Allocator *mr)
{
    checkInd2rgbArgs(idx, map);
    Value rgbIdxC = (idx.type() == ValueType::CHAR)
        ? internal::coerceToDoubleImage(idx, mr) : Value(idx);
    Value rgbMapC = (map.type() != ValueType::DOUBLE)
        ? internal::coerceToDoubleImage(map, mr) : Value(map);
    if (rgbMapC.dims().cols() != 3)
        throw Error("ind2rgb: map must be N-by-3",
                    0, 0, "ind2rgb", "", "numkit:ind2rgb:map");
    const auto &d = rgbIdxC.dims();
    const keel::usize H = d.rows();
    const keel::usize W = d.cols();
    const keel::usize N = rgbIdxC.numel();
    const keel::usize M = rgbMapC.dims().rows();

    Value out = Value::matrix3d(H, W, 3, ValueType::DOUBLE, mr);
    if (N == 0u) return out;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const bool isFloatIdx = isFloatType(idx.type());
    stem::image::ind2rgb_planar(
        coerce::viewDouble(rgbIdxC, scratch), isFloatIdx,
        coerce::viewDouble(rgbMapC, scratch), M,
        keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), 3u * N));
    return out;
}

Value getrangefromclass(const Value &I, keel::Allocator *mr)
{
    checkGetrangefromclassArgs(I);
    keel::f64 lo = 0.0, hi = 1.0;
    if (!tryIntTypeRange(I.type(), lo, hi)) {
        lo = 0.0;
        hi = 1.0;
    }
    const keel::f64 bounds[2] = {lo, hi};
    return fromBuffer(Dims{1u, 2u}, keel::ArrayRef<keel::f64>(bounds, 2u),
                             ValueType::DOUBLE, mr);
}

Value isbw(const Value &BW, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::String mode = keel::String::from("logical");
    if (!opts.empty() && !opts[0].isEmpty()) {
        if (!opts[0].isText())
            throw Error("isbw: MODE must be a string",
                        0, 0, "isbw", "", "numkit:isbw:mode");
        mode = opts[0].toString();
    }
    if (!spatial_pages_eq(BW, 1)) return bool_scalar(false, mr);
    if (BW.numel() == 0)          return bool_scalar(false, mr);
    if (mode == "logical")
        return bool_scalar(BW.type() == ValueType::LOGICAL, mr);
    if (mode != "non-logical")
        throw Error("isbw: MODE must be 'logical' or 'non-logical'",
                    0, 0, "isbw", "", "numkit:isbw:mode");
    if (BW.type() == ValueType::LOGICAL) return bool_scalar(true, mr);
    if (internal::isStdImageIntClass(BW.type()) || isFloatType(BW.type()))
        return bool_scalar(all_zero_or_one(BW), mr);
    return bool_scalar(false, mr);
}

Value isgray(const Value &I, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::unused(opts);
    if (!spatial_pages_eq(I, 1)) return bool_scalar(false, mr);
    if (I.numel() == 0)          return bool_scalar(false, mr);
    if (internal::isStdImageIntClass(I.type())) return bool_scalar(true, mr);
    return bool_scalar(is_float_unit_image(I), mr);
}

Value isind(const Value &I, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::unused(opts);
    if (!spatial_pages_eq(I, 1)) return bool_scalar(false, mr);
    if (I.numel() == 0)          return bool_scalar(false, mr);
    if (I.type() == ValueType::UINT8 || I.type() == ValueType::UINT16)
        return bool_scalar(true, mr);
    return bool_scalar(is_pos_int_float(I), mr);
}

Value isrgb(const Value &I, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::unused(opts);
    if (!spatial_pages_eq(I, 3)) return bool_scalar(false, mr);
    if (I.numel() == 0)          return bool_scalar(false, mr);
    if (internal::isStdImageIntClass(I.type())) return bool_scalar(true, mr);
    return bool_scalar(is_float_unit_image(I), mr);
}

Value iscolormap(const Value &cmap, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::unused(opts);
    const auto &d = cmap.dims();
    if (d.is3D())                return bool_scalar(false, mr);
    if (d.cols() != 3)           return bool_scalar(false, mr);
    if (cmap.numel() == 0)       return bool_scalar(false, mr);
    if (!isFloatType(cmap.type())) return bool_scalar(false, mr);
    if (cmap.isComplex())        return bool_scalar(false, mr);
    return bool_scalar(true, mr);
}

Value intlut(const Value &A, const Value &LUT, keel::Allocator *mr)
{
    keel::usize expectedLen = 0;
    checkIntlutArgs(A, LUT, expectedLen);
    const ValueType ltype = LUT.type();
    const keel::usize N = A.numel();
    if (N == 0u) return Value::forDims(A.dims(), ltype, mr);

    const keel::i64 shift = (A.type() == ValueType::INT16) ? 32768 : 0;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> outVals(N, 0.0, scratch.allocator());
    stem::image::intlut_apply(coerce::viewDouble(A, scratch), shift,
                              coerce::viewDouble(LUT, scratch), outVals.as_mut_ref());
    return fromBuffer(A.dims(), outVals.as_ref(), ltype, mr);
}

} // namespace numkit::image

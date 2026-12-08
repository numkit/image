/// @file type_gates.hpp
/// @ingroup group_image
// src/type_gates.hpp
//
// Shared argument-validation gates for modules/image (boundary rule: raw
// arguments in, all message digestion here; call sites are one pass-through
// line). PRIVATE to image TUs — not part of the public library API.
//
// Rejection classes reference-probed against R2025b on 2026-09-18
// (build/probe12..13_image_ref.m, ~940 mirrored class probes). The
// reference's image toolbox takes a DIFFERENT class set per entry —
// imadjust's family rejects logical, medfilt2's accepts it, entropyfilt
// rejects int16 while stdfilt takes it, bwareafilt demands logical while
// bwareaopen takes every numeric class — so the gates are parameterized
// by a per-entry mask instead of one blanket rule. Complex arrays are
// rejected wherever the reference's validator says "expectedReal" (a
// complex-stored array with zero imaginary part is real to the
// reference; nk collapses +0i to real storage, so isComplex() is
// exactly the nonzero-imaginary test).

#pragma once

#include <keel/arena.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/vmath.h>

#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>   // mtypeName (got-clauses)

namespace numkit::image::internal {

/// @addtogroup group_image
/// @{

/// Per-entry accepted-class masks, each named after its probe family.
namespace ImgClasses {
inline constexpr keel::u32 DoubleOnly     = 1u << 0;   ///< houghpeaks H, imfilter kernel h
inline constexpr keel::u32 FloatOnly      = 1u << 1;   ///< tonemap HDR (double, single)
inline constexpr keel::u32 FloatInt       = 1u << 2;   ///< imadjust/imbinarize/... (logical rejected)
inline constexpr keel::u32 FloatIntLog    = 1u << 3;   ///< medfilt2/ordfilt2/... (logical accepted)
inline constexpr keel::u32 AnyNumericReal = 1u << 4;   ///< bw* family: every numeric class incl. logical
inline constexpr keel::u32 LogicalOnly    = 1u << 5;   ///< bwareafilt/bwpropfilt/bwdistgeodesic
inline constexpr keel::u32 FloatIntNoI16  = 1u << 6;   ///< entropyfilt (int16 rejected)
inline constexpr keel::u32 FloatIntNoLog  = 1u << 7;   ///< gradientweight/grayconnected (logical rejected)
}   // namespace ImgClasses

/// True when v's class is inside mask.
inline bool classAllowed(const Value &v, keel::u32 mask)
{
    const ValueType t = v.type();
    if (t == ValueType::DOUBLE)
        // every family takes double EXCEPT the logical-only entries
        // (bwareafilt / bwpropfilt / bwdistgeodesic — probed R2025b).
        return mask != ImgClasses::LogicalOnly;
    if (t == ValueType::SINGLE)
        return (mask & (ImgClasses::FloatOnly | ImgClasses::FloatInt
                        | ImgClasses::FloatIntLog | ImgClasses::FloatIntNoI16
                        | ImgClasses::FloatIntNoLog
                        | ImgClasses::AnyNumericReal)) != 0;
    if (t == ValueType::LOGICAL)
        return (mask & (ImgClasses::FloatIntLog | ImgClasses::FloatIntNoI16
                        | ImgClasses::AnyNumericReal
                        | ImgClasses::LogicalOnly)) != 0;
    if (isIntegerType(t)) {
        if (t == ValueType::INT16)
            return (mask & (ImgClasses::FloatInt | ImgClasses::FloatIntLog
                            | ImgClasses::FloatIntNoLog
                            | ImgClasses::AnyNumericReal)) != 0;
        return (mask & (ImgClasses::FloatInt | ImgClasses::FloatIntLog
                        | ImgClasses::FloatIntNoI16 | ImgClasses::FloatIntNoLog
                        | ImgClasses::AnyNumericReal)) != 0;
    }
    return false;
}

/// Human listing of a mask's classes (message text).
inline keel::StringRef describeClasses(keel::u32 mask)
{
    if (mask == ImgClasses::DoubleOnly)
        return "double";
    if (mask == ImgClasses::FloatOnly)
        return "double or single";
    if (mask == ImgClasses::LogicalOnly)
        return "logical";
    if (mask == ImgClasses::FloatIntNoI16)
        return "double, single, logical, uint8, uint16 (int16 rejected)";
    if (mask == ImgClasses::FloatIntNoLog)
        return "double, single, uint8, uint16, int16";
    if (mask == ImgClasses::FloatInt)
        return "double, single, uint8, uint16, int16";
    if (mask == ImgClasses::FloatIntLog)
        return "double, single, logical, uint8, uint16, int16";
    return "numeric";
}

/// @brief The workhorse gate: v must be a real matrix of one of the
/// entry's accepted classes. Wrong class → :inputType; complex →
/// :expectedReal (the reference's validator wording, probed per entry);
/// cell/string/struct/char always land in :inputType — char CODE-value
/// coercion is NOT an image contract anywhere in the probed set.
inline void requireImageClass(const Value &v, keel::StringRef fn,
                              keel::StringRef argName, keel::i32 argNum,
                              keel::u32 mask)
{
    const ValueType t = v.type();
    if (t == ValueType::COMPLEX) {
        throw Error(keel::format("{}: input {} ({}) must be real — "
                                 "complex images are rejected here (got a {} complex array).",
                                 fn, argNum, argName, v.shapeString()),
                    0, 0, fn, "",
                    keel::format("numkit:{}:expectedReal", fn));
    }
    if (!classAllowed(v, mask)) {
        throw Error(keel::format("{}: input {} ({}) must be one of: {} (got a {} {} array).",
                                 fn, argNum, argName, describeClasses(mask), v.shapeString(),
                                 mtypeName(t)),
                    0, 0, fn, "",
                    keel::format("numkit:{}:inputType", fn));
    }
}

/// @brief Complex-capable gate for the four kernel families whose
/// reference COMPUTES complex values (imfilter/roifilt2 kernels,
/// im2col, imnoise, immse): class check as above but complex input
/// passes the gate — the caller either supports it or raises its own
/// :complexUnsupported stub.
inline void requireImageClassAllowComplex(const Value &v, keel::StringRef fn,
                                          keel::StringRef argName, keel::i32 argNum,
                                          keel::u32 mask)
{
    if (v.type() == ValueType::COMPLEX)
        return;
    requireImageClass(v, fn, argName, argNum, mask);
}

/// @brief Complex-kernel stub (imfilter/roifilt2/imnoise): the
/// reference computes a complex result; this kernel is double-only, so
/// refuse instead of dropping imaginary parts
/// (bugs/opened/image/complex-kernels.md).
inline void requireRealKernelImage(const Value &v, keel::StringRef fn,
                                   keel::StringRef argName, keel::i32 argNum)
{
    if (v.type() != ValueType::COMPLEX)
        return;
    throw Error(keel::format("{}: input {} ({}) is complex — complex "
                             "kernels are not supported yet; the reference "
                             "computes a complex result here, so refusing beats "
                             "returning a wrong real one (got a {} complex array).",
                             fn, argNum, argName, v.shapeString()),
                0, 0, fn, "",
                keel::format("numkit:{}:complexUnsupported", fn));
}

/// @brief Nonempty gate (imadjust's auto stretchlim, entropyfilt):
/// the reference rejects empty images with expectedNonempty.
inline void requireNonemptyImage(const Value &v, keel::StringRef fn,
                                 keel::StringRef argName, keel::i32 argNum)
{
    if (v.numel() > 0)
        return;
    throw Error(keel::format("{}: input {} ({}) must be nonempty.",
                             fn, argNum, argName),
                0, 0, fn, "",
                keel::format("numkit:{}:expectedNonempty", fn));
}

/// @brief Real-valued check for DOUBLE-only auxiliary args (seeds,
/// P points, colors): complex → math:mustBeReal in the reference.
inline void requireRealDoubleArg(const Value &v, keel::StringRef fn,
                                 keel::StringRef argName, keel::i32 argNum)
{
    if (v.type() == ValueType::COMPLEX)
        throw Error(keel::format("{}: input {} ({}) must be real.",
                                 fn, argNum, argName),
                    0, 0, fn, "",
                    keel::format("numkit:{}:mustBeReal", fn));
    if (v.type() != ValueType::DOUBLE)
        throw Error(keel::format("{}: input {} ({}) must be double (got a {} array).",
                                 fn, argNum, argName, mtypeName(v.type())),
                    0, 0, fn, "",
                    keel::format("numkit:{}:inputType", fn));
}

/// @brief Colormap gate (label2rgb/ind2rgb/ind2gray map, imfuse):
/// double M×3, real. single/uint8 maps are rejected by the reference
/// (invalidMapType / badMapMatrix — probed R2025b).
inline void requireColormap(const Value &v, keel::StringRef fn,
                            keel::i32 argNum = 2)
{
    if (v.type() == ValueType::DOUBLE && !v.isComplex()
        && !v.dims().is3D() && v.dims().cols() == 3)
        return;
    throw Error(keel::format("{}: input {} (map) must be a real double M-by-3 colormap "
                             "(got a {} {} array).",
                             fn, argNum, v.shapeString(), mtypeName(v.type())),
                0, 0, fn, "",
                keel::format("numkit:{}:invalidColormap", fn));
}

/// @brief Same-class pair gate for the quality family (immse/psnr/
/// ssim/multissim): the reference requires class(A) == class(B)
/// (images:validate:differentClassMatrices).
inline void requireSameClassPair(const Value &A, const Value &B,
                                 keel::StringRef fn)
{
    if (A.type() == B.type())
        return;
    throw Error(keel::format("{}: A and B must have the same class (got {} and {}).",
                             fn, mtypeName(A.type()), mtypeName(B.type())),
                0, 0, fn, "",
                keel::format("numkit:{}:differentClass", fn));
}

/// @brief Packed-binary gate (bwunpack): BWP must be uint32
/// (the reference rejects even logical with invalidType — probed).
inline void requireUint32Packed(const Value &v, keel::StringRef fn)
{
    if (v.type() == ValueType::UINT32)
        return;
    throw Error(keel::format("{}: input 1 (BWP) must be uint32 (got a {} array).",
                             fn, mtypeName(v.type())),
                0, 0, fn, "",
                keel::format("numkit:{}:inputType", fn));
}

/// @brief Coerce a gated image (single / logical / integer / char when
/// the entry's contract allows code values, e.g. fsamp2) into a double
/// matrix of the same shape. Complex and non-coercible classes pass
/// through UNCHANGED so the caller's gate voices the rejection.
inline Value coerceToDoubleImage(const Value &v,
                                 keel::Allocator *mr = nullptr)
{
    const ValueType t = v.type();
    if (t == ValueType::DOUBLE || t == ValueType::COMPLEX)
        return v;
    if (t == ValueType::SINGLE || t == ValueType::LOGICAL
        || t == ValueType::CHAR || isIntegerType(t)) {
        Value out = Value::forDimsUninit(v.dims(), ValueType::DOUBLE, mr);
        v.copyAsDouble(out.doubleDataMut());
        return out;
    }
    return v;
}

/// @brief Binarise any real image to logical (nonzero → true) — the
/// bw* kernels' input view; used by the class-preserving wrappers.
inline Value coerceToLogicalImage(const Value &v,
                                  keel::Allocator *mr = nullptr)
{
    if (v.type() == ValueType::LOGICAL)
        return v;
    Value out = Value::forDimsUninit(v.dims(), ValueType::LOGICAL, mr);
    if (v.numel() > 0u)
        v.copyAsLogicalBytes(keel::MutArrayRef<keel::u8>(out.logicalDataMut(), v.numel()));
    return out;
}

/// @brief Cast a double result back to the input's class (the
/// class-preserving families: imhmax/imhmin/imimposemin, imclearborder,
/// imfill, imkeepborder, imfilter-on-logical, bwdist-to-single).
/// Saturating for integer classes (matches the reference's integer
/// image arithmetic); logical maps nonzero → true.
inline bool isStdImageIntClass(ValueType t) noexcept;

inline Value castResultToClass(const Value &result, ValueType target,
                               keel::Allocator *mr = nullptr)
{
    if (result.type() == target)
        return result;
    if (target == ValueType::DOUBLE || target == ValueType::SINGLE ||
        target == ValueType::LOGICAL || isStdImageIntClass(target)) {
        auto scratch = keel::get_scratch(mr);
        return Value::fromBuffer(result.dims(), result.viewDouble(scratch), target, mr);
    }
    return result;
}

/// True for `{UINT8, UINT16, INT16}`.
inline bool isStdImageIntClass(ValueType t) noexcept
{
    return t == ValueType::UINT8 || intBitWidth(t) == 16u;
}

/// Upper representable bound for integer image classes (`1.0` for floats/logical).
inline keel::f64 classPeakValue(ValueType t) noexcept
{
    keel::f64 lo = 0.0, hi = 1.0;
    return tryIntTypeRange(t, lo, hi) ? hi : 1.0;
}

/// Full dynamic range `hi - lo` for integer image classes (`1.0` for floats/logical).
inline keel::f64 classDynamicRange(ValueType t) noexcept
{
    keel::f64 lo = 0.0, hi = 1.0;
    return tryIntTypeRange(t, lo, hi) ? (hi - lo) : 1.0;
}

/// Compute `(scale, offset)` mapping `[lo, hi] -> [0, 1]` for 8/16-bit integer classes.
inline void classToUnitScaleOffset(ValueType t, keel::f64 &scale, keel::f64 &offset) noexcept
{
    keel::f64 lo = 0.0, hi = 1.0;
    const keel::usize bw = intBitWidth(t);
    if ((bw == 8u || bw == 16u) && tryIntTypeRange(t, lo, hi)) {
        scale = 1.0 / (hi - lo);
        offset = -lo;
        return;
    }
    scale = 1.0;
    offset = 0.0;
}

/// Compute `(scale, bias, loOut, hiOut)` mapping `[0, 1] -> [lo, hi]` for 8/16-bit integer classes.
inline void classFromUnitScaleClamp(ValueType t, keel::f64 &scale, keel::f64 &bias,
                                      keel::f64 &loOut, keel::f64 &hiOut) noexcept
{
    keel::f64 lo = 0.0, hi = 1.0;
    const keel::usize bw = intBitWidth(t);
    if ((bw == 8u || bw == 16u) && tryIntTypeRange(t, lo, hi)) {
        scale = hi - lo;
        bias = lo;
        loOut = lo;
        hiOut = hi;
        return;
    }
    scale = 1.0;
    bias = 0.0;
    loOut = -keel::Limits<keel::f64>::infinity();
    hiOut = keel::Limits<keel::f64>::infinity();
}

/// @} group_image

} // namespace numkit::image::internal

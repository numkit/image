// toolboxes/image/src/contrast/contrast.cpp
//
// Contrast enhancement, adaptive thresholding, multi-level Otsu, histogram
// matching, flat-field correction, and quantization — delegating numerical
// kernels to stem::image.

#include <keel/arena.h>
#include <keel/algo.h>
#include <keel/array.h>
#include <keel/core.h>
#include <stem/image.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/static_array.h>
#include <keel/string.h>
#include <keel/utf8.h>
#include <keel/vmath.h>

#include <numkit/image.hpp>
#include "type_gates.hpp"
#include "image_internal.hpp"

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

#include <keel/tuple.h>

namespace numkit::image {

namespace {

inline keel::i32 default_nbins(const Value &I)
{
    const ValueType t = I.type();
    if (t == ValueType::LOGICAL) return 2;
    if (t == ValueType::UINT8) return 256;
    if (t == ValueType::UINT16) return 65536;
    return 64;
}

Value unitBufferToImageClass(const Dims &dims, keel::ArrayRef<keel::f64> unit,
                             ValueType t, keel::Allocator *mr)
{
    if (isFloatType(t)) return fromBuffer(dims, unit, t, mr);
    if (!internal::isStdImageIntClass(t))
        throw Error("contrast: unsupported class", 0, 0, "contrast", "",
                    "numkit:contrast:badtype");
    const keel::usize n = unit.size();
    Value out = Value::forDimsUninit(dims, t, mr);
    if (n == 0u) return out;
    if (t == ValueType::UINT8) {
        stem::image::unit_f64_to_u8(unit, keel::MutArrayRef<keel::u8>(out.dataMut<keel::u8>(), n));
    } else if (t == ValueType::UINT16) {
        stem::image::unit_f64_to_u16(unit, keel::MutArrayRef<keel::u16>(out.dataMut<keel::u16>(), n));
    } else {
        stem::image::unit_f64_to_i16(unit, keel::MutArrayRef<keel::i16>(out.dataMut<keel::i16>(), n));
    }
    return out;
}

Value allocSameShape(const Value &I, ValueType t, keel::Allocator *mr)
{
    if (I.isScalar()) return Value::matrix(1, 1, t, mr);
    return Value::forDims(I.dims(), t, mr);
}

void classRange(ValueType t, keel::f64 &lo, keel::f64 &hi)
{
    if (tryIntTypeRange(t, lo, hi)) return;
    if (t == ValueType::CHAR) {
        lo = 0.0;
        hi = 65535.0;
        return;
    }
    lo = 0.0;
    hi = 1.0;
}

void checkAdapthisteqArgs(const Value &I, const detail::AdaptHistEqOptions &opts)
{
    if (opts.numTilesR < 2 || opts.numTilesC < 2)
        throw Error("adapthisteq: NumTiles must be >= 2 in each dimension",
                    0, 0, "adapthisteq", "", "numkit:adapthisteq:badTiles");
    if (!(opts.clipLimit >= 0.0 && opts.clipLimit <= 1.0))
        throw Error("adapthisteq: ClipLimit must be in [0, 1]",
                    0, 0, "adapthisteq", "", "numkit:adapthisteq:badClip");
    if (opts.nBins < 2)
        throw Error("adapthisteq: NBins must be >= 2",
                    0, 0, "adapthisteq", "", "numkit:adapthisteq:badBins");
    if (opts.distribution != "uniform" && opts.distribution != "rayleigh" &&
        opts.distribution != "exponential")
        throw Error("adapthisteq: Distribution must be 'uniform', 'rayleigh' or 'exponential'",
                    0, 0, "adapthisteq", "", "numkit:adapthisteq:badDistribution");
    if (opts.range != "full" && opts.range != "original")
        throw Error("adapthisteq: Range must be 'full' or 'original'",
                    0, 0, "adapthisteq", "", "numkit:adapthisteq:badRange");

    const Dims &d = I.dims();
    if (d.ndim() > 2 || (d.ndim() == 3 && d.pages() > 1))
        throw Error("adapthisteq: input must be a 2-D greyscale image",
                    0, 0, "adapthisteq", "", "numkit:adapthisteq:unsupportedShape");
    if (I.isComplex() || I.isCell() || I.isStruct() ||
        I.isString() || I.isFuncHandle())
        throw Error("adapthisteq: input must be a real numeric image",
                    0, 0, "adapthisteq", "", "numkit:adapthisteq:unsupportedShape");
    if (d.rows() == 0 || d.cols() == 0)
        throw Error("adapthisteq: input image is empty",
                    0, 0, "adapthisteq", "", "numkit:adapthisteq:unsupportedShape");
}

Value graysliceQuantize(const Value &I, keel::ArrayRef<keel::f64> thresh,
                        keel::usize n_levels, keel::Allocator *mr)
{
    const keel::usize N = I.numel();
    const ValueType outT = (n_levels < 256) ? ValueType::UINT8 : ValueType::DOUBLE;
    Value out = allocSameShape(I, outT, mr);
    if (N == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto ivs = coerce::viewDouble(I, scratch);
    if (outT == ValueType::UINT8) {
        stem::image::grayslice_quantize_u8(
            ivs, thresh, keel::MutArrayRef<keel::u8>(out.dataMut<keel::u8>(), N));
    } else {
        stem::image::grayslice_quantize_f64(
            ivs, thresh, keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), N));
    }
    return out;
}

keel::Tuple<Value, Value>
imhistCore(const Value &I, const Value &nOpt, keel::Allocator *mr)
{
    internal::requireImageClass(I, "imhist", "I", 1, internal::ImgClasses::FloatIntLog);
    if (!nOpt.isUnset() && !nOpt.isEmpty() && !nOpt.isScalar()) {
        const auto &dn = nOpt.dims();
        if (dn.is3D() || dn.cols() != 3u || !nOpt.isNumeric() || nOpt.isComplex())
            throw Error("imhist: second argument must be bin count scalar or Kx3 colormap",
                        0, 0, "imhist", "", "numkit:imhist:arg2");
        const keel::usize K = dn.rows();
        if (K == 0u || K > 65536u)
            throw Error("imhist: colormap must have 1 to 65536 rows",
                        0, 0, "imhist", "", "numkit:imhist:cmap");
        Value c = Value::matrix(K, 1u, ValueType::DOUBLE, mr);
        Value x = Value::matrix(K, 1u, ValueType::DOUBLE, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const bool isZeroBased = isIntegerType(I.type());
        keel::discard(stem::image::imhist_indexed(
            coerce::viewDouble(I, scratch), isZeroBased, K,
            keel::MutArrayRef<keel::f64>(c.dataMut<keel::f64>(), K),
            keel::MutArrayRef<keel::f64>(x.dataMut<keel::f64>(), K)));
        return keel::make_tuple(keel::move(c), keel::move(x));
    }

    keel::i32 n = default_nbins(I);
    if (!nOpt.isUnset() && !nOpt.isEmpty()) {
        if (!nOpt.isNumeric() || nOpt.isComplex() || nOpt.numel() != 1u)
            throw Error("imhist: N must be a positive integer scalar",
                        0, 0, "imhist", "", "numkit:imhist:n");
        const keel::f64 nv = nOpt.toScalar();
        if (!keel::is_finite(nv) || nv < 1.0 || nv != keel::floor(nv))
            throw Error("imhist: N must be a positive integer scalar",
                        0, 0, "imhist", "", "numkit:imhist:n");
        n = keel::as<keel::i32>(nv);
    }

    const keel::usize nu = keel::as<keel::usize>(n);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value Iu = detail::im2double(I, scratch.allocator());

    Value c = Value::matrix(nu, 1, ValueType::DOUBLE, mr);
    Value x = Value::matrix(nu, 1, ValueType::DOUBLE, mr);
    keel::f64 lo = 0.0, hi = 1.0;
    if (!internal::isStdImageIntClass(I.type()) || !tryIntTypeRange(I.type(), lo, hi)) {
        lo = 0.0;
        hi = 1.0;
    }
    stem::image::imhist_unit(
        keel::ArrayRef<keel::f64>(Iu.data<keel::f64>(), I.numel()), n, lo, hi,
        keel::MutArrayRef<keel::f64>(c.dataMut<keel::f64>(), nu),
        keel::MutArrayRef<keel::f64>(x.dataMut<keel::f64>(), nu));
    return keel::make_tuple(keel::move(c), keel::move(x));
}

Value stretchlimCore(const Value &I, keel::f64 low_tol, keel::f64 high_tol,
                     bool allowRgb, keel::Allocator *mr)
{
    internal::requireImageClass(I, "stretchlim", "I", 1, internal::ImgClasses::FloatInt);
    internal::requireNonemptyImage(I, "stretchlim", "I", 1);
    if (!keel::is_finite(low_tol) || !keel::is_finite(high_tol) ||
        low_tol < 0.0 || high_tol > 1.0 || low_tol >= high_tol)
        throw Error("stretchlim: tolerance must satisfy 0 <= low < high <= 1",
                    0, 0, "stretchlim", "", "numkit:stretchlim:tolRange");

    const auto &d = I.dims();
    const bool is_rgb = allowRgb && d.is3D() && d.pages() == 3u;
    const keel::usize plane = is_rgb ? (d.rows() * d.cols()) : I.numel();
    const keel::usize channels = is_rgb ? 3u : 1u;
    const keel::i32 nbins = (I.type() == ValueType::UINT8) ? 256 : 65536;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value Iu = detail::im2double(I, scratch.allocator());
    const keel::ArrayRef<keel::f64> unit(Iu.data<keel::f64>(), plane * channels);

    Value out = Value::matrix(2, channels, ValueType::DOUBLE, mr);
    keel::discard(stem::image::stretchlim_unit(
        keel::VolRef<keel::f64>(unit, plane, 1u, channels), nbins, low_tol, high_tol,
        keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), 2 * channels),
        scratch.allocator()));
    return out;
}

void parseAdjustBounds(const Value &v, keel::usize channels, keel::f64 lo[3], keel::f64 hi[3],
                       bool checkStrictOrder, const char *errSuffix, const char *fn)
{
    if (!v.isNumeric() || v.isComplex())
        throw Error(keel::format("{}: intensity bounds must be real numeric", fn),
                    0, 0, fn, "", keel::format("numkit:{}:{}", fn, errSuffix));
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    const auto vv = coerce::viewDouble(v, scratch);
    if (v.numel() == 2u) {
        if (!keel::is_finite(vv[0]) || !keel::is_finite(vv[1]) ||
            vv[0] < 0.0 || vv[0] > 1.0 || vv[1] < 0.0 || vv[1] > 1.0 ||
            (checkStrictOrder && vv[0] >= vv[1]))
            throw Error(keel::format("{}: bounds must lie in [0, 1] with low < high", fn),
                        0, 0, fn, "", keel::format("numkit:{}:{}", fn, errSuffix));
        keel::fill_n(lo, channels, vv[0]);
        keel::fill_n(hi, channels, vv[1]);
        return;
    }
    if (channels == 3u && v.dims().rows() == 2u && v.dims().cols() == 3u) {
        static constexpr keel::StaticArray<keel::usize, 3> kCh{0u, 1u, 2u};
        keel::for_each(keel::ArrayRef<keel::usize>(kCh.data(), 3u), [&](keel::usize c) {
            const keel::f64 a = vv[2u * c];
            const keel::f64 b = vv[2u * c + 1u];
            if (!keel::is_finite(a) || !keel::is_finite(b) ||
                a < 0.0 || a > 1.0 || b < 0.0 || b > 1.0 ||
                (checkStrictOrder && a >= b))
                throw Error(keel::format("{}: per-channel bounds must lie in [0, 1] with low < high", fn),
                            0, 0, fn, "", keel::format("numkit:{}:{}", fn, errSuffix));
            lo[c] = a;
            hi[c] = b;
        });
        return;
    }
    throw Error(keel::format("{}: bounds must be 2-element vector or 2x3 matrix", fn),
                0, 0, fn, "", keel::format("numkit:{}:{}", fn, errSuffix));
}

Value imadjustCore(const Value &I, const Value &lowHighIn, const Value &lowHighOut,
                   const Value &gammaVal, bool allowRgb, const char *fn, keel::Allocator *mr)
{
    internal::requireImageClass(I, fn, "I", 1, internal::ImgClasses::FloatInt);
    const auto &d = I.dims();
    const bool isRgb3d = allowRgb && d.is3D() && d.pages() == 3u;
    const bool has3ColArgs = (!lowHighIn.isUnset() && lowHighIn.dims().rows() == 2u && lowHighIn.dims().cols() == 3u) ||
                             (!lowHighOut.isUnset() && lowHighOut.dims().rows() == 2u && lowHighOut.dims().cols() == 3u) ||
                             (!gammaVal.isUnset() && gammaVal.numel() == 3u);
    const bool isCmap3Col = allowRgb && !d.is3D() && d.cols() == 3u && has3ColArgs;
    const keel::usize channels = (isRgb3d || isCmap3Col) ? 3u : 1u;

    keel::f64 lo_in[3]  = {0.0, 0.0, 0.0};
    keel::f64 hi_in[3]  = {1.0, 1.0, 1.0};
    keel::f64 lo_out[3] = {0.0, 0.0, 0.0};
    keel::f64 hi_out[3] = {1.0, 1.0, 1.0};
    keel::f64 gam[3]    = {1.0, 1.0, 1.0};

    if (lowHighIn.isUnset()) {
        Value lim = stretchlimCore(I, 0.01, 0.99, isRgb3d, mr);
        const keel::f64 *ld = lim.data<keel::f64>();
        if (isRgb3d && lim.dims().cols() == 3u) {
            lo_in[0] = ld[0]; hi_in[0] = ld[1];
            lo_in[1] = ld[2]; hi_in[1] = ld[3];
            lo_in[2] = ld[4]; hi_in[2] = ld[5];
        } else {
            keel::fill_n(lo_in, channels, ld[0]);
            keel::fill_n(hi_in, channels, ld[1]);
        }
    } else if (!lowHighIn.isEmpty()) {
        parseAdjustBounds(lowHighIn, channels, lo_in, hi_in, true, "inRange", fn);
    }

    if (!lowHighOut.isUnset() && !lowHighOut.isEmpty())
        parseAdjustBounds(lowHighOut, channels, lo_out, hi_out, false, "outRange", fn);

    if (!gammaVal.isUnset() && !gammaVal.isEmpty()) {
        if (!gammaVal.isNumeric() || gammaVal.isComplex())
            throw Error(keel::format("{}: gamma must be positive real", fn),
                        0, 0, fn, "", keel::format("numkit:{}:gammaType", fn));
        if (gammaVal.numel() == 1u) {
            const keel::f64 g = gammaVal.toScalar();
            if (!keel::is_finite(g) || g <= 0.0)
                throw Error(keel::format("{}: gamma must be positive", fn),
                            0, 0, fn, "", keel::format("numkit:{}:gammaRange", fn));
            keel::fill_n(gam, channels, g);
        } else if (channels == 3u && gammaVal.numel() == 3u) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const auto gv = coerce::viewDouble(gammaVal, scratch);
            static constexpr keel::StaticArray<keel::usize, 3> kCh{0u, 1u, 2u};
            keel::for_each(keel::ArrayRef<keel::usize>(kCh.data(), 3u), [&](keel::usize c) {
                if (!keel::is_finite(gv[c]) || gv[c] <= 0.0)
                    throw Error(keel::format("{}: gamma must be positive", fn),
                                0, 0, fn, "", keel::format("numkit:{}:gammaRange", fn));
                gam[c] = gv[c];
            });
        } else {
            throw Error(keel::format("{}: invalid gamma size", fn),
                        0, 0, fn, "", keel::format("numkit:{}:gammaShape", fn));
        }
    }

    const keel::usize N = I.numel();
    if (N == 0u) return allocSameShape(I, I.type(), mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value Iu = detail::im2double(I, scratch.allocator());
    keel::Array<keel::f64> out_u(N, 0.0, scratch.allocator());
    const keel::usize plane = N / channels;
    static constexpr keel::StaticArray<keel::usize, 3> kCh{0u, 1u, 2u};
    keel::for_each(keel::ArrayRef<keel::usize>(kCh.data(), channels), [&](keel::usize ch) {
        const keel::usize off = ch * plane;
        keel::discard(stem::image::imadjust_unit(
            {Iu.data<keel::f64>() + off, plane}, lo_in[ch], hi_in[ch], lo_out[ch], hi_out[ch], gam[ch],
            keel::MutArrayRef<keel::f64>(out_u.data() + off, plane)));
    });
    return unitBufferToImageClass(I.dims(), out_u.as_ref(), I.type(), mr);
}

} // anonymous

namespace detail {

Value imadjust(const Value &I, keel::f64 low_in, keel::f64 high_in,
               keel::f64 low_out, keel::f64 high_out, keel::f64 gamma,
               keel::Allocator *mr)
{
    internal::requireImageClass(I, "imadjust", "I", 1, internal::ImgClasses::FloatInt);
    if (keel::is_nan(low_in) || keel::is_nan(high_in)) {
        Value lim = stretchlimCore(I, 0.01, 0.99, true, mr);
        if (keel::is_nan(low_in))  low_in  = lim.data<keel::f64>()[0];
        if (keel::is_nan(high_in)) high_in = lim.data<keel::f64>()[1];
    }

    const keel::usize N = I.numel();
    if (N == 0u) return allocSameShape(I, I.type(), mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value Iu = detail::im2double(I, scratch.allocator());
    keel::Array<keel::f64> out_u(N, 0.0, scratch.allocator());
    keel::discard(stem::image::imadjust_unit({Iu.data<keel::f64>(), N}, low_in, high_in, low_out, high_out, gamma,
                                     out_u.as_mut_ref()));
    return unitBufferToImageClass(I.dims(), out_u.as_ref(), I.type(), mr);
}

} // namespace detail

namespace {

keel::Tuple<Value, Value>
histeqCore(const Value &I, const Value &arg2, const Value &arg3, keel::Allocator *mr)
{
    internal::requireImageClass(I, "histeq", "I", 1, internal::ImgClasses::FloatInt);
    const keel::i32 npts = (I.type() == ValueType::UINT16 || I.type() == ValueType::INT16) ? 65536 : 256;
    const keel::usize N = I.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    keel::Array<keel::f64> hgramBuf(scratch.allocator());
    if (arg2.isUnset() || arg2.isEmpty()) {
        hgramBuf.resize(64u, 1.0);
    } else if (arg2.numel() == 1u) {
        if (!arg2.isNumeric() || arg2.isComplex())
            throw Error("histeq: N must be an integer >= 2", 0, 0, "histeq", "", "numkit:histeq:n");
        const keel::f64 nv = arg2.toScalar();
        if (!keel::is_finite(nv) || nv < 2.0 || nv != keel::floor(nv))
            throw Error("histeq: N must be an integer >= 2", 0, 0, "histeq", "", "numkit:histeq:n");
        hgramBuf.resize(keel::as<keel::usize>(nv), 1.0);
    } else if (!arg2.dims().is3D() && (arg2.dims().rows() == 1u || arg2.dims().cols() == 1u)) {
        if (!arg2.isNumeric() || arg2.isComplex() || arg2.numel() < 2u)
            throw Error("histeq: hgram must be a non-negative real vector of length >= 2",
                        0, 0, "histeq", "", "numkit:histeq:hgram");
        const auto hv = coerce::viewDouble(arg2, scratch);
        hgramBuf.resize(hv.size(), 0.0);
        keel::copy_n(hv.data(), hv.size(), hgramBuf.data());
    } else if (!arg2.dims().is3D() && arg2.dims().cols() == 3u) {
        const keel::usize K = arg2.dims().rows();
        if (!arg2.isNumeric() || arg2.isComplex() || K < 1u)
            throw Error("histeq: colormap must be a Kx3 real numeric matrix with values in [0, 1]",
                        0, 0, "histeq", "", "numkit:histeq:badMap");
        const auto mv = coerce::viewDouble(arg2, scratch);
        keel::Array<keel::f64> oldY(K, 0.0, scratch.allocator());
        for (keel::usize k = 0u; k < K; ++k) {
            const keel::f64 r = mv[k];
            const keel::f64 g = mv[k + K];
            const keel::f64 b = mv[k + 2u * K];
            if (!keel::is_finite(r) || r < 0.0 || r > 1.0 ||
                !keel::is_finite(g) || g < 0.0 || g > 1.0 ||
                !keel::is_finite(b) || b < 0.0 || b > 1.0)
                throw Error("histeq: colormap entries must be finite in [0, 1]",
                            0, 0, "histeq", "", "numkit:histeq:badMap");
            const keel::f64 y = 0.2989360212937755 * r + 0.5870430744511212 * g + 0.1140209042551033 * b;
            oldY[k] = keel::clamp(y, 0.0, 1.0);
        }

        const keel::i32 cmapNpts = keel::as<keel::i32>(keel::max<keel::usize>(2u, K));
        if (!arg3.isUnset() && !arg3.isEmpty()) {
            if (!arg3.isNumeric() || arg3.isComplex() ||
                (arg3.dims().rows() != 1u && arg3.dims().cols() != 1u) || arg3.numel() < 2u)
                throw Error("histeq: hgram must be a vector of length >= 2",
                            0, 0, "histeq", "", "numkit:histeq:hgram");
            const auto hv = coerce::viewDouble(arg3, scratch);
            keel::f64 hsum = 0.0;
            hgramBuf.resize(hv.size(), 0.0);
            for (keel::usize i = 0u; i < hv.size(); ++i) {
                if (!keel::is_finite(hv[i]) || hv[i] < 0.0)
                    throw Error("histeq: hgram must be finite and non-negative",
                                0, 0, "histeq", "", "numkit:histeq:hgram");
                hgramBuf[i] = hv[i];
                hsum += hv[i];
            }
            if (!(hsum > 0.0))
                throw Error("histeq: hgram must have positive sum",
                            0, 0, "histeq", "", "numkit:histeq:hgram");
        } else {
            hgramBuf.resize(keel::as<keel::usize>(cmapNpts), 1.0);
        }

        const ValueType it = I.type();
        const bool isZeroBased = (it == ValueType::UINT8 || it == ValueType::UINT16 || it == ValueType::LOGICAL);
        const auto iv = coerce::viewDouble(I, scratch);
        keel::Array<keel::f64> pixY(N, 0.0, scratch.allocator());
        for (keel::usize i = 0u; i < N; ++i) {
            const keel::f64 raw = iv[i];
            if (keel::is_nan(raw)) {
                pixY[i] = oldY[0u];
                continue;
            }
            keel::i64 idx = isZeroBased
                ? keel::as<keel::i64>(keel::floor(raw))
                : (keel::as<keel::i64>(keel::floor(raw)) - keel::i64{1});
            if (idx < keel::i64{0}) idx = keel::i64{0};
            if (idx >= keel::as<keel::i64>(K)) idx = keel::as<keel::i64>(K) - keel::i64{1};
            pixY[i] = oldY[keel::as<keel::usize>(idx)];
        }

        keel::Array<keel::f64> eqPix(N, 0.0, scratch.allocator());
        Value T = Value::matrix(1u, keel::as<keel::usize>(cmapNpts), ValueType::DOUBLE, mr);
        keel::MutArrayRef<keel::f64> tMutRef(T.dataMut<keel::f64>(), keel::as<keel::usize>(cmapNpts));
        const auto err = stem::image::histeq_match_hgram(
            pixY.as_ref(), hgramBuf.as_ref(), cmapNpts,
            eqPix.as_mut_ref(), tMutRef, scratch.allocator());
        if (err.is_err())
            throw Error("histeq: hgram must be finite, non-negative, and have positive sum",
                        0, 0, "histeq", "", "numkit:histeq:hgram");

        Value newmap = Value::matrix(K, 3u, ValueType::DOUBLE, mr);
        keel::f64 *nm = newmap.dataMut<keel::f64>();
        const keel::f64 denomNpts = keel::as<keel::f64>(cmapNpts - 1);
        for (keel::usize k = 0u; k < K; ++k) {
            const keel::i32 lvl = (cmapNpts > 1)
                ? keel::clamp(keel::as<keel::i32>(keel::floor(oldY[k] * denomNpts)),
                              keel::i32{0}, cmapNpts - keel::i32{1})
                : keel::i32{0};
            const keel::f64 newY = tMutRef[keel::as<keel::usize>(lvl)];
            if (oldY[k] > 0.0) {
                const keel::f64 scale = newY / oldY[k];
                nm[k]          = keel::clamp(mv[k] * scale, 0.0, 1.0);
                nm[k + K]      = keel::clamp(mv[k + K] * scale, 0.0, 1.0);
                nm[k + 2u * K] = keel::clamp(mv[k + 2u * K] * scale, 0.0, 1.0);
            } else {
                const keel::f64 yClamped = keel::clamp(newY, 0.0, 1.0);
                nm[k]          = yClamped;
                nm[k + K]      = yClamped;
                nm[k + 2u * K] = yClamped;
            }
        }
        return keel::make_tuple(keel::move(newmap), keel::move(T));
    } else {
        throw Error("histeq: invalid second argument", 0, 0, "histeq", "", "numkit:histeq:arg2");
    }

    const Value Iu = detail::im2double(I, scratch.allocator());
    keel::Array<keel::f64> out_u(N, 0.0, scratch.allocator());
    Value T = Value::matrix(1u, keel::as<keel::usize>(npts), ValueType::DOUBLE, mr);
    const auto err = stem::image::histeq_match_hgram(
        {Iu.data<keel::f64>(), N}, hgramBuf.as_ref(), npts, out_u.as_mut_ref(),
        keel::MutArrayRef<keel::f64>(T.dataMut<keel::f64>(), keel::as<keel::usize>(npts)),
        scratch.allocator());
    if (err.is_err())
        throw Error("histeq: hgram must be finite, non-negative, and have positive sum",
                    0, 0, "histeq", "", "numkit:histeq:hgram");

    Value J = (N == 0u) ? allocSameShape(I, I.type(), mr)
                        : unitBufferToImageClass(I.dims(), out_u.as_ref(), I.type(), mr);
    return keel::make_tuple(keel::move(J), keel::move(T));
}

} // anonymous

namespace detail {

Value adapthisteq(const Value &I, const AdaptHistEqOptions &opts, keel::Allocator *mr)
{
    checkAdapthisteqArgs(I, opts);
    const auto &d = I.dims();
    const keel::usize H = d.rows();
    const keel::usize W = d.cols();
    const ValueType outType = I.type();

    const auto dist = (opts.distribution == "rayleigh")    ? stem::image::ClaheDistribution::Rayleigh
                    : (opts.distribution == "exponential") ? stem::image::ClaheDistribution::Exponential
                                                           : stem::image::ClaheDistribution::Uniform;
    const bool rangeOriginal = (opts.range == "original");

    keel::f64 classLo = 0.0, classHi = 1.0;
    classRange(outType, classLo, classHi);

    keel::ArenaTemp arena = keel::get_scratch(mr);
    const keel::MatRef<keel::f64> src = coerce::viewMatDouble(I, arena);
    keel::Array<keel::f64> outImg(H * W, 0.0, arena.allocator());

    stem::image::ClaheOptions claheOpts{};
    claheOpts.num_tiles_r = opts.numTilesR;
    claheOpts.num_tiles_c = opts.numTilesC;
    claheOpts.clip_limit = opts.clipLimit;
    claheOpts.nbins = opts.nBins;
    claheOpts.distribution = dist;
    claheOpts.alpha = opts.alpha;
    claheOpts.class_lo = classLo;
    claheOpts.class_hi = classHi;
    claheOpts.range_original = rangeOriginal;

    keel::discard(stem::image::clahe_2d(
        src, claheOpts,
        keel::MutMatRef<keel::f64>(outImg.as_mut_ref(), H, W),
        arena.allocator()));

    if (outType == ValueType::LOGICAL) {
        Value result = Value::matrix(H, W, ValueType::LOGICAL, mr);
        stem::image::threshold_ge_u8(
            outImg.as_ref(), 0.5,
            keel::MutArrayRef<keel::u8>(result.logicalSpanMut().data(), H * W));
        return result;
    }
    if (outType == ValueType::CHAR) {
        Value result = Value::matrix(H, W, ValueType::CHAR, mr);
        stem::image::clamp_round_to_char(
            outImg.as_ref(), classLo, classHi,
            keel::MutArrayRef<char>(result.dataMut<char>(), H * W));
        return result;
    }
    return fromBuffer(Dims{H, W}, outImg.as_ref(), outType, mr);
}

} // namespace detail

namespace {

keel::Tuple<Value, Value>
otsuthreshCore(const Value &counts_v, keel::Allocator *mr)
{
    const keel::usize L = counts_v.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto c = coerce::viewDouble(counts_v, scratch);
    const auto r = stem::image::otsu_threshold(c, scratch.allocator());
    if (r.is_err())
        throw Error("otsuthresh: histogram counts must be finite and non-negative",
                    0, 0, "otsuthresh", "", "numkit:otsuthresh:counts");
    const auto otsu = *r;
    const keel::f64 thresh = (L > 1) ? (otsu.bin_level / keel::as<keel::f64>(L - 1)) : 0.0;
    return keel::make_tuple(Value::scalar(thresh, mr), Value::scalar(otsu.effectiveness, mr));
}

keel::Tuple<Value, Value>
graythreshCore(const Value &I, keel::Allocator *mr)
{
    internal::requireImageClass(I, "graythresh", "I", 1, internal::ImgClasses::FloatInt);
    auto [counts, _] = imhistCore(I, Value::scalar(256.0), mr);
    return otsuthreshCore(counts, mr);
}

keel::Tuple<Value, Value>
multithreshCore(const Value &I, keel::i32 N, keel::Allocator *mr)
{
    internal::requireImageClass(I, "multithresh", "I", 1, internal::ImgClasses::FloatInt);
    if (N > 5)
        throw Error("multithresh: N > 5 not supported (exhaustive search would be too slow)",
                    0, 0, "multithresh", "", "numkit:multithresh:tooMany");
    if (N < 1) N = 1;

    const ValueType ty = I.type();
    const bool isInt = (ty == ValueType::LOGICAL || intBitWidth(ty) == 8u || intBitWidth(ty) == 16u);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto raw = coerce::viewDouble(I, scratch);

    keel::Array<keel::f64> t_buf(keel::as<keel::usize>(N), 0.0, scratch.allocator());
    const auto em_res = stem::image::multithresh_otsu(
        raw, N, isInt, t_buf.as_mut_ref(), scratch.allocator());
    const keel::f64 em = em_res.value_or(0.0);
    Value t_out = fromBuffer(Dims{1u, keel::as<keel::usize>(N)}, t_buf.as_ref(), ty, mr);
    return keel::make_tuple(keel::move(t_out), Value::scalar(em, mr));
}

Value imbinarizeScalarCore(const Value &I, keel::f64 thresh, keel::Allocator *mr)
{
    internal::requireImageClass(I, "imbinarize", "I", 1, internal::ImgClasses::FloatInt);
    const keel::usize N = I.numel();
    Value out = allocSameShape(I, ValueType::LOGICAL, mr);
    if (N == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value Iu = detail::im2double(I, scratch.allocator());
    stem::image::binarize_scalar_gt(
        keel::ArrayRef<keel::f64>(Iu.data<keel::f64>(), N), thresh,
        keel::MutArrayRef<keel::u8>(out.logicalSpanMut().data(), N));
    return out;
}

Value imbinarizeMatCore(const Value &I, const Value &T, keel::Allocator *mr)
{
    internal::requireImageClass(I, "imbinarize", "I", 1, internal::ImgClasses::FloatInt);
    if (T.numel() != I.numel())
        throw Error("imbinarize: per-pixel T must have the same number of elements as I",
                    0, 0, "imbinarize", "", "numkit:imbinarize:Tshape");
    const keel::usize N = I.numel();
    Value out = allocSameShape(I, ValueType::LOGICAL, mr);
    if (N == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value Iu = detail::im2double(I, scratch.allocator());
    stem::image::binarize_array_gt(
        keel::ArrayRef<keel::f64>(Iu.data<keel::f64>(), N), coerce::viewDouble(T, scratch),
        keel::MutArrayRef<keel::u8>(out.logicalSpanMut().data(), N));
    return out;
}

Value imquantizeCore(const Value &I, const Value &levels, keel::Allocator *mr)
{
    internal::requireImageClass(I, "imquantize", "I", 1, internal::ImgClasses::FloatInt);
    internal::requireImageClass(levels, "imquantize", "levels", 2, internal::ImgClasses::AnyNumericReal);
    const keel::usize Lcount = levels.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> lv(Lcount, 0.0, scratch.allocator());
    coerce::copyAsDouble(levels, lv.as_mut_ref());
    keel::sort(lv.begin(), lv.end());

    const keel::usize N = I.numel();
    Value out = allocSameShape(I, ValueType::DOUBLE, mr);
    if (N == 0u) return out;
    stem::image::imquantize_levels(
        coerce::viewDouble(I, scratch), lv.as_ref(),
        keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), N));
    return out;
}

Value imhistmatchCore(const Value &I, const Value &ref, keel::i32 nbins,
                      bool isPolynomial, bool allowRgb, Value *hgramOut, keel::Allocator *mr)
{
    const char *fn = allowRgb ? "imhistmatch" : "imhistmatchn";
    internal::requireImageClass(I, fn, "A", 1, internal::ImgClasses::FloatInt);
    internal::requireImageClass(ref, fn, "ref", 2, internal::ImgClasses::FloatInt);
    keel::unused(isPolynomial);

    if (nbins == 0) nbins = 64;
    if (nbins < 2)
        throw Error(keel::format("{}: N must be >= 2", fn), 0, 0, fn, "", keel::format("numkit:{}:nbins", fn));

    const auto &dI = I.dims();
    const auto &dR = ref.dims();
    const bool iRgb = allowRgb && dI.is3D() && dI.pages() == 3u;
    const bool rRgb = allowRgb && dR.is3D() && dR.pages() == 3u;
    const keel::usize channels = iRgb ? 3u : 1u;

    const keel::usize Ni = I.numel();
    const keel::usize Nr = ref.numel();
    if (Ni == 0u || Nr == 0u) {
        if (hgramOut) {
            *hgramOut = iRgb ? Value::matrix(keel::as<keel::usize>(nbins), 3u, ValueType::DOUBLE, mr)
                             : Value::matrix(1u, keel::as<keel::usize>(nbins), ValueType::DOUBLE, mr);
        }
        return Value::forDims(dI, I.type(), mr);
    }

    const ValueType itype = I.type();
    const keel::i32 npts = (intBitWidth(itype) == 16u) ? 65536
                         : (itype == ValueType::LOGICAL) ? 2 : 256;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value Iu = detail::im2double(I, scratch.allocator());
    const Value refU = detail::im2double(ref, scratch.allocator());
    keel::Array<keel::f64> out_u(Ni, 0.0, scratch.allocator());

    Value hg;
    if (hgramOut) {
        hg = iRgb ? Value::matrix(keel::as<keel::usize>(nbins), 3u, ValueType::DOUBLE, mr)
                  : Value::matrix(1u, keel::as<keel::usize>(nbins), ValueType::DOUBLE, mr);
    }

    const keel::usize iPlane = iRgb ? (dI.rows() * dI.cols()) : Ni;
    const keel::usize rPlane = rRgb ? (dR.rows() * dR.cols()) : Nr;
    const keel::usize nbU = keel::as<keel::usize>(nbins);
    static constexpr keel::StaticArray<keel::usize, 3> kCh{0u, 1u, 2u};
    keel::for_each(keel::ArrayRef<keel::usize>(kCh.data(), channels), [&](keel::usize ch) {
        const keel::usize iOff = ch * iPlane;
        const keel::usize rOff = rRgb ? (ch * rPlane) : 0u;
        keel::MutArrayRef<keel::f64> hgRef = hgramOut
            ? keel::MutArrayRef<keel::f64>(hg.dataMut<keel::f64>() + ch * nbU, nbU)
            : keel::MutArrayRef<keel::f64>{};
        keel::discard(stem::image::imhistmatch_unit(
            {Iu.data<keel::f64>() + iOff, iPlane}, {refU.data<keel::f64>() + rOff, rPlane},
            npts, nbins,
            keel::MutArrayRef<keel::f64>(out_u.data() + iOff, iPlane),
            hgRef, scratch.allocator()));
    });

    Value out = unitBufferToImageClass(dI, out_u.as_ref(), itype, mr);
    if (hgramOut) *hgramOut = keel::move(hg);
    return out;
}

Value adaptthreshCore(const Value &I, keel::f64 sensitivity,
                      keel::i32 nh_r, keel::i32 nh_c, keel::i32 nh_p,
                      stem::image::AdaptThreshStat stat, bool darkForeground,
                      keel::Allocator *mr)
{
    internal::requireImageClass(I, "adaptthresh", "I", 1, internal::ImgClasses::FloatInt);
    if (!keel::is_finite(sensitivity) || sensitivity < 0.0 || sensitivity > 1.0)
        throw Error("adaptthresh: sensitivity must be in [0, 1]",
                    0, 0, "adaptthresh", "", "numkit:adaptthresh:sens");

    const auto &d = I.dims();
    if (d.ndim() > 3u)
        throw Error("adaptthresh: input must be 2-D or 3-D",
                    0, 0, "adaptthresh", "", "numkit:adaptthresh:shape");
    const keel::usize H = d.rows();
    const keel::usize W = d.cols();
    const keel::usize P = d.is3D() ? d.pages() : 1u;
    Value T = Value::forDims(d, ValueType::DOUBLE, mr);
    if (H == 0u || W == 0u || P == 0u) return T;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value Iu = detail::im2double(I, scratch.allocator());
    const auto err = stem::image::adaptthresh_nd(
        keel::VolRef<keel::f64>({Iu.data<keel::f64>(), H * W * P}, H, W, P),
        sensitivity, nh_r, nh_c, nh_p, stat, darkForeground,
        keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(T.dataMut<keel::f64>(), H * W * P), H, W, P),
        scratch.allocator());
    if (err.is_err())
        throw Error("adaptthresh: invalid parameters", 0, 0, "adaptthresh", "", "numkit:adaptthresh:param");
    return T;
}

Value imflatfieldCore(const Value &I, keel::f64 sigma_r, keel::f64 sigma_c,
                      keel::i32 fsize_r, keel::i32 fsize_c,
                      const Value &mask, keel::Allocator *mr)
{
    internal::requireImageClass(I, "imflatfield", "I", 1, internal::ImgClasses::FloatInt);
    if (!keel::is_finite(sigma_r) || !(sigma_r > 0.0) ||
        !keel::is_finite(sigma_c) || !(sigma_c > 0.0))
        throw Error("imflatfield: sigma must be positive and finite",
                    0, 0, "imflatfield", "", "numkit:imflatfield:sigma");

    const ValueType classin = I.type();
    const auto &d = I.dims();
    const keel::usize H = d.rows();
    const keel::usize W = d.cols();
    const keel::usize pages = (d.ndim() > 2u) ? d.pages() : 1u;
    const keel::usize N = I.numel();

    if (mask.numel() > 0 && (mask.dims().rows() != H || mask.dims().cols() != W))
        throw Error("imflatfield: mask must match spatial dims of I",
                    0, 0, "imflatfield", "", "numkit:imflatfield:masksize");

    if (N == 0u)
        return Value::forDims(d, classin, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value Iu = detail::im2double(I, scratch.allocator());

    keel::Array<keel::u8> mask_u8 = (mask.numel() > 0u)
        ? coerce::toLogicalArray(mask, scratch.allocator())
        : keel::Array<keel::u8>(scratch.allocator());
    const keel::MatRef<keel::u8> mask_ref = mask_u8.empty()
                                                ? keel::MatRef<keel::u8>{}
                                                : keel::MatRef<keel::u8>(mask_u8.as_ref(), H, W);

    keel::Array<keel::f64> out_u(N, 0.0, scratch.allocator());
    const auto err = stem::image::flatfield_2d_ex(
        keel::VolRef<keel::f64>({Iu.data<keel::f64>(), N}, H, W, pages),
        sigma_r, sigma_c, fsize_r, fsize_c, mask_ref,
        keel::MutVolRef<keel::f64>(out_u.as_mut_ref(), H, W, pages), scratch.allocator());
    if (err.is_err())
        throw Error("imflatfield: invalid filter parameters", 0, 0, "imflatfield", "", "numkit:imflatfield:param");
    return unitBufferToImageClass(d, out_u.as_ref(), classin, mr);
}

Value wcodematCore(const Value &X, keel::i32 nb, keel::StringRef opt, keel::i32 absol, keel::Allocator *mr)
{
    if (nb < 1)
        throw Error("wcodemat: NB must be a positive integer",
                    0, 0, "wcodemat", "", "numkit:wcodemat:nb");

    keel::String lo = keel::String::from(opt);
    lo.to_ascii_lower_in_place();
    if (lo.empty()) lo.assign("mat");
    stem::image::WcodematMode mode = stem::image::WcodematMode::Mat;
    if (lo == "mat")      mode = stem::image::WcodematMode::Mat;
    else if (lo == "row") mode = stem::image::WcodematMode::Row;
    else if (lo == "col") mode = stem::image::WcodematMode::Col;
    else
        throw Error("wcodemat: opt must be 'mat', 'row', or 'col'",
                    0, 0, "wcodemat", "", "numkit:wcodemat:opt");

    const auto &d = X.dims();
    const keel::usize H = d.rows();
    const keel::usize W = d.cols();
    const keel::usize P = (d.ndim() > 2u) ? d.pages() : 1u;
    Value out = Value::forDims(d, ValueType::DOUBLE, mr);
    const keel::usize N = X.numel();
    if (N == 0u) return out;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(X, scratch);
    keel::MutArrayRef<keel::f64> od_ref(out.dataMut<keel::f64>(), N);
    keel::discard(stem::image::wcodemat(
        keel::VolRef<keel::f64>(xv, H, W, P), nb, mode, absol != 0,
        keel::MutVolRef<keel::f64>(od_ref, H, W, P)));
    stem::image::add_scalar(od_ref, 1.0);
    return out;
}

Value entropyCore(const Value &I, keel::i32 nbins, keel::Allocator *mr)
{
    internal::requireImageClass(I, "entropy", "I", 1, internal::ImgClasses::FloatIntLog);
    const bool isLogical = (I.type() == ValueType::LOGICAL);
    if (nbins <= 0) nbins = isLogical ? 2 : 256;

    Value Iu = isLogical ? I : detail::im2uint8(I, mr);
    auto [counts, _bins] = imhistCore(Iu, Value::scalar(keel::as<keel::f64>(nbins)), mr);
    const keel::f64 h = stem::image::shannon_entropy(
        keel::ArrayRef<keel::f64>(counts.data<keel::f64>(), keel::as<keel::usize>(nbins)));
    return Value::scalar(h, mr);
}

Value graysliceCountCore(const Value &I, keel::i32 N, keel::Allocator *mr)
{
    if (N < 1)
        throw Error("grayslice: N must be a positive integer",
                    0, 0, "grayslice", "", "numkit:grayslice:n");
    const ValueType ct = I.type();
    const bool isInt16 = (ct == ValueType::INT16);
    const bool isFloat = isFloatType(ct);
    const keel::f64 scale = internal::classDynamicRange(ct);
    const keel::f64 bias = isInt16 ? -32768.0 : 0.0;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> thresh(scratch.allocator());
    stem::image::grayslice_uniform_thresholds(N, isFloat, scale, bias, thresh);
    return graysliceQuantize(I, thresh.as_ref(), keel::as<keel::usize>(N), mr);
}

Value graysliceLevelsCore(const Value &I, keel::ArrayRef<keel::f64> levels, keel::Allocator *mr)
{
    const keel::usize M = levels.size();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> thresh(levels, scratch.allocator());
    keel::sort(thresh.begin(), thresh.end());
    return graysliceQuantize(I, thresh.as_ref(), M + 1u, mr);
}

} // anonymous

void imhist(const Value &I, const Value &nOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    auto [c, x] = imhistCore(I, nOpt, mr);
    if (!outs.empty()) outs[0] = keel::move(c);
    if (outs.size() >= 2u) outs[1] = keel::move(x);
}

namespace {

void parseHistmatchArgs(keel::ArrayRef<Value> opts, const char *fn,
                        keel::i32 &nbins, bool &isPolynomial)
{
    nbins = 64;
    isPolynomial = false;
    keel::usize nvStart = 0u;
    if (!opts.empty() && !opts[0].isText()) {
        if (!opts[0].isEmpty()) {
            if (!opts[0].isNumeric() || opts[0].isComplex() || opts[0].numel() != 1u)
                throw Error(keel::format("{}: N must be a positive integer scalar", fn),
                            0, 0, fn, "", keel::format("numkit:{}:nbins", fn));
            const keel::f64 nv = opts[0].toScalar();
            if (!keel::is_finite(nv) || nv < 2.0 || nv != keel::floor(nv))
                throw Error(keel::format("{}: N must be an integer >= 2", fn),
                            0, 0, fn, "", keel::format("numkit:{}:nbins", fn));
            nbins = keel::as<keel::i32>(nv);
        }
        nvStart = 1u;
    }
    if (opts.size() > nvStart) {
        argcheck::ArgParser ap(opts.slice(nvStart), fn, keel::as<keel::i32>(3u + nvStart));
        ap.forEachRawNvPair([&](keel::StringRef key, const Value &val) {
            if (!key.equals_ignore_ascii_case("method"))
                throw Error(keel::format("{}: unknown parameter '{}'", fn, key),
                            0, 0, fn, "", keel::format("numkit:{}:param", fn));
            if (!val.isText())
                throw Error(keel::format("{}: Method must be a string", fn),
                            0, 0, fn, "", keel::format("numkit:{}:method", fn));
            const keel::String m = val.toString();
            if (m.equals_ignore_ascii_case("uniform")) isPolynomial = false;
            else if (m.equals_ignore_ascii_case("polynomial")) isPolynomial = true;
            else
                throw Error(keel::format("{}: unrecognized Method '{}'", fn, m),
                            0, 0, fn, "", keel::format("numkit:{}:method", fn));
        });
    }
}

} // anonymous

void imhistmatch(const Value &A, const Value &ref, keel::ArrayRef<Value> opts,
                 keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 5u, "imhistmatch");
    keel::i32 nbins = 64;
    bool isPoly = false;
    parseHistmatchArgs(opts, "imhistmatch", nbins, isPoly);
    Value hgram;
    Value *hgp = (outs.size() >= 2u) ? &hgram : nullptr;
    Value res = imhistmatchCore(A, ref, nbins, isPoly, true, hgp, mr);
    if (!outs.empty()) outs[0] = keel::move(res);
    if (outs.size() >= 2u) outs[1] = keel::move(hgram);
}

void imhistmatchn(const Value &A, const Value &ref, keel::ArrayRef<Value> opts,
                  keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 5u, "imhistmatchn");
    keel::i32 nbins = 64;
    bool isPoly = false;
    parseHistmatchArgs(opts, "imhistmatchn", nbins, isPoly);
    Value hgram;
    Value *hgp = (outs.size() >= 2u) ? &hgram : nullptr;
    Value res = imhistmatchCore(A, ref, nbins, isPoly, false, hgp, mr);
    if (!outs.empty()) outs[0] = keel::move(res);
    if (outs.size() >= 2u) outs[1] = keel::move(hgram);
}

Value stretchlim(const Value &I, const Value &tol, keel::Allocator *mr)
{
    keel::f64 lo = 0.01, hi = 0.99;
    if (!tol.isUnset() && !tol.isEmpty()) {
        if (!tol.isNumeric() || tol.isComplex())
            throw Error("stretchlim: TOL must be a numeric scalar or 2-element vector",
                        0, 0, "stretchlim", "", "numkit:stretchlim:tolType");
        if (tol.numel() == 1u) {
            lo = tol.toScalar();
            hi = 1.0 - lo;
        } else if (tol.numel() == 2u) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const auto tv = coerce::viewDouble(tol, scratch);
            lo = tv[0];
            hi = tv[1];
        } else {
            throw Error("stretchlim: TOL must have 1 or 2 elements",
                        0, 0, "stretchlim", "", "numkit:stretchlim:tolSize");
        }
    }
    return stretchlimCore(I, lo, hi, true, mr);
}

Value imadjust(const Value &I, const Value &lowHighIn, const Value &lowHighOut,
               const Value &gammaVal, keel::Allocator *mr)
{
    return imadjustCore(I, lowHighIn, lowHighOut, gammaVal, true, "imadjust", mr);
}

Value imadjustn(const Value &V, const Value &lowHighIn, const Value &lowHighOut,
                const Value &gamma, keel::Allocator *mr)
{
    return imadjustCore(V, lowHighIn, lowHighOut, gamma, false, "imadjustn", mr);
}

void histeq(const Value &I, const Value &arg2, const Value &arg3,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    auto [J, T] = histeqCore(I, arg2, arg3, mr);
    if (!outs.empty()) outs[0] = keel::move(J);
    if (outs.size() >= 2u) outs[1] = keel::move(T);
}

Value adapthisteq(const Value &I, keel::ArrayRef<Value> optsArgs, keel::Allocator *mr)
{
    detail::AdaptHistEqOptions opts;
    argcheck::ArgParser ap(optsArgs, "adapthisteq", 2u);
    ap.forEachRawNvPair([&](keel::StringRef key, const Value &v) {
        if (key.equals_ignore_ascii_case("NumTiles")) {
            if (!v.isNumeric() || v.numel() < 2u)
                throw Error("adapthisteq: NumTiles must be a 2-element numeric vector",
                            0, 0, "adapthisteq", "", "numkit:adapthisteq:badNumTiles");
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const auto vv = coerce::viewDouble(v, scratch);
            opts.numTilesR = keel::as<keel::i32>(vv[0]);
            opts.numTilesC = keel::as<keel::i32>(vv[1]);
        } else if (key.equals_ignore_ascii_case("ClipLimit")) {
            opts.clipLimit = v.toScalar();
        } else if (key.equals_ignore_ascii_case("NBins")) {
            opts.nBins = keel::as<keel::i32>(v.toScalar());
        } else if (key.equals_ignore_ascii_case("Distribution")) {
            opts.distribution = v.toString();
        } else if (key.equals_ignore_ascii_case("Alpha")) {
            opts.alpha = v.toScalar();
        } else if (key.equals_ignore_ascii_case("Range")) {
            opts.range = v.toString();
        } else {
            throw Error(keel::format("adapthisteq: unknown NV-pair key '{}'", key),
                        0, 0, "adapthisteq", "", "numkit:adapthisteq:badNVKey");
        }
    }, "badNVName", "badNVKey");
    return detail::adapthisteq(I, opts, mr);
}

namespace {

keel::i32 parseOddPosInt(keel::f64 d, const char *name, const char *fn)
{
    if (!keel::is_finite(d) || d < 1.0 || d != keel::floor(d) ||
        (keel::as<keel::i64>(d) % 2) == 0) {
        throw Error(keel::format("{}: {} must be odd positive integer(s)", fn, name),
                    0, 0, fn, "", keel::format("numkit:{}:oddInt", fn));
    }
    return keel::as<keel::i32>(d);
}

} // anonymous

Value adaptthresh(const Value &I, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 10u, "adaptthresh");
    internal::requireImageClass(I, "adaptthresh", "I", 1, internal::ImgClasses::FloatInt);

    keel::usize nvStart = 0u;
    keel::f64 sens = 0.5;
    if (!opts.empty() && !opts[0].isText()) {
        if (!opts[0].isEmpty()) {
            if (!opts[0].isNumeric() || opts[0].isComplex() || opts[0].numel() != 1u)
                throw Error("adaptthresh: sensitivity must be a real scalar in [0, 1]",
                            0, 0, "adaptthresh", "", "numkit:adaptthresh:sens");
            sens = opts[0].toScalar();
        }
        nvStart = 1u;
    }

    keel::i32 nh_r = 0, nh_c = 0, nh_p = 0;
    bool dark = false;
    stem::image::AdaptThreshStat st = stem::image::AdaptThreshStat::Mean;
    if (opts.size() > nvStart) {
        argcheck::ArgParser ap(opts.slice(nvStart), "adaptthresh", keel::as<keel::i32>(2u + nvStart));
        ap.forEachRawNvPair([&](keel::StringRef key, const Value &v) {
            if (key.equals_ignore_ascii_case("neighborhoodsize")) {
                if (!v.isNumeric() || v.isComplex() || v.isEmpty())
                    throw Error("adaptthresh: NeighborhoodSize must be odd positive integer(s)",
                                0, 0, "adaptthresh", "", "numkit:adaptthresh:nh");
                if (v.numel() == 1u) {
                    const keel::i32 s = parseOddPosInt(v.toScalar(), "NeighborhoodSize", "adaptthresh");
                    nh_r = nh_c = nh_p = s;
                } else if (v.numel() == 2u) {
                    keel::ArenaTemp scratch = keel::get_scratch(mr);
                    const auto vv = coerce::viewDouble(v, scratch);
                    nh_r = parseOddPosInt(vv[0], "NeighborhoodSize", "adaptthresh");
                    nh_c = parseOddPosInt(vv[1], "NeighborhoodSize", "adaptthresh");
                    nh_p = 1;
                } else if (v.numel() == 3u) {
                    keel::ArenaTemp scratch = keel::get_scratch(mr);
                    const auto vv = coerce::viewDouble(v, scratch);
                    nh_r = parseOddPosInt(vv[0], "NeighborhoodSize", "adaptthresh");
                    nh_c = parseOddPosInt(vv[1], "NeighborhoodSize", "adaptthresh");
                    nh_p = parseOddPosInt(vv[2], "NeighborhoodSize", "adaptthresh");
                } else {
                    throw Error("adaptthresh: NeighborhoodSize must have 1, 2, or 3 elements",
                                0, 0, "adaptthresh", "", "numkit:adaptthresh:nh");
                }
            } else if (key.equals_ignore_ascii_case("foregroundpolarity")) {
                if (!v.isText())
                    throw Error("adaptthresh: ForegroundPolarity must be 'bright' or 'dark'",
                                0, 0, "adaptthresh", "", "numkit:adaptthresh:polarity");
                const keel::String s = v.toString();
                if (s.equals_ignore_ascii_case("bright")) dark = false;
                else if (s.equals_ignore_ascii_case("dark")) dark = true;
                else
                    throw Error("adaptthresh: ForegroundPolarity must be 'bright' or 'dark'",
                                0, 0, "adaptthresh", "", "numkit:adaptthresh:polarity");
            } else if (key.equals_ignore_ascii_case("statistic")) {
                if (!v.isText())
                    throw Error("adaptthresh: Statistic must be 'mean', 'median', or 'gaussian'",
                                0, 0, "adaptthresh", "", "numkit:adaptthresh:stat");
                const keel::String s = v.toString();
                if (s.equals_ignore_ascii_case("mean")) st = stem::image::AdaptThreshStat::Mean;
                else if (s.equals_ignore_ascii_case("median")) st = stem::image::AdaptThreshStat::Median;
                else if (s.equals_ignore_ascii_case("gaussian")) st = stem::image::AdaptThreshStat::Gaussian;
                else
                    throw Error("adaptthresh: Statistic must be 'mean', 'median', or 'gaussian'",
                                0, 0, "adaptthresh", "", "numkit:adaptthresh:stat");
            } else {
                throw Error(keel::format("adaptthresh: unknown parameter '{}'", key),
                            0, 0, "adaptthresh", "", "numkit:adaptthresh:param");
            }
        });
    }
    return adaptthreshCore(I, sens, nh_r, nh_c, nh_p, st, dark, mr);
}

Value imflatfield(const Value &I, const Value &sigmaVal, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 6u, "imflatfield");
    if (!sigmaVal.isNumeric() || sigmaVal.isComplex() || sigmaVal.isEmpty())
        throw Error("imflatfield: sigma must be positive real scalar or 2-vector",
                    0, 0, "imflatfield", "", "numkit:imflatfield:sigma");
    keel::f64 sr = 0.0, sc = 0.0;
    if (sigmaVal.numel() == 1u) {
        sr = sc = sigmaVal.toScalar();
    } else if (sigmaVal.numel() == 2u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto sv = coerce::viewDouble(sigmaVal, scratch);
        sr = sv[0];
        sc = sv[1];
    } else {
        throw Error("imflatfield: sigma must have 1 or 2 elements",
                    0, 0, "imflatfield", "", "numkit:imflatfield:sigma");
    }

    Value mask;
    keel::usize nvStart = 0u;
    if (!opts.empty() && !opts[0].isText()) {
        if (!opts[0].isEmpty()) mask = opts[0];
        nvStart = 1u;
    }

    keel::i32 fs_r = 0, fs_c = 0;
    if (opts.size() > nvStart) {
        argcheck::ArgParser ap(opts.slice(nvStart), "imflatfield", keel::as<keel::i32>(3u + nvStart));
        ap.forEachRawNvPair([&](keel::StringRef key, const Value &v) {
            if (!key.equals_ignore_ascii_case("filtersize"))
                throw Error(keel::format("imflatfield: unknown parameter '{}'", key),
                            0, 0, "imflatfield", "", "numkit:imflatfield:param");
            if (!v.isNumeric() || v.isComplex() || v.isEmpty())
                throw Error("imflatfield: FilterSize must be odd positive integer(s)",
                            0, 0, "imflatfield", "", "numkit:imflatfield:filtersize");
            if (v.numel() == 1u) {
                fs_r = fs_c = parseOddPosInt(v.toScalar(), "FilterSize", "imflatfield");
            } else if (v.numel() == 2u) {
                keel::ArenaTemp scratch = keel::get_scratch(mr);
                const auto vv = coerce::viewDouble(v, scratch);
                fs_r = parseOddPosInt(vv[0], "FilterSize", "imflatfield");
                fs_c = parseOddPosInt(vv[1], "FilterSize", "imflatfield");
            } else {
                throw Error("imflatfield: FilterSize must have 1 or 2 elements",
                            0, 0, "imflatfield", "", "numkit:imflatfield:filtersize");
            }
        });
    }
    return imflatfieldCore(I, sr, sc, fs_r, fs_c, mask, mr);
}

Value grayslice(const Value &I, const Value &n, keel::Allocator *mr)
{
    if (n.isEmpty()) return graysliceCountCore(I, 10, mr);
    if (n.numel() == 1u) {
        const keel::f64 nv = n.toScalar();
        if (nv >= 1.0) return graysliceCountCore(I, keel::as<keel::i32>(nv), mr);
        if (nv > 0.0) {
            const keel::f64 levels[1] = {nv};
            return graysliceLevelsCore(I, keel::ArrayRef<keel::f64>(levels, 1u), mr);
        }
        throw Error("grayslice: N must be a positive number",
                    0, 0, "grayslice", "", "numkit:grayslice:n");
    }
    if (n.numel() > 1u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        return graysliceLevelsCore(I, coerce::viewDouble(n, scratch), mr);
    }
    throw Error("grayslice: N must be scalar >= 1 or a vector",
                0, 0, "grayslice", "", "numkit:grayslice:nargin");
}

Value entropy(const Value &I, keel::Allocator *mr)
{
    return entropyCore(I, 0, mr);
}

Value wcodemat(const Value &X, const Value &nbVal, const Value &optVal,
               const Value &absolVal, keel::Allocator *mr)
{
    const keel::i32 nb = (!nbVal.isUnset() && !nbVal.isEmpty())
        ? keel::as<keel::i32>(argcheck::roundLength(nbVal, 2, "nb", "wcodemat")) : 16;
    keel::String opt = keel::String::from("mat");
    if (!optVal.isUnset() && !optVal.isEmpty()) {
        if (!optVal.isText())
            throw Error("wcodemat: opt must be a string",
                        0, 0, "wcodemat", "", "numkit:wcodemat:opt");
        opt = optVal.toString();
    }
    keel::i32 absol = 1;
    if (!absolVal.isUnset() && !absolVal.isEmpty()) {
        const keel::f64 av = argcheck::expectedReal(absolVal, 4, "absol", "wcodemat");
        argcheck::expectedFlag01(av, 4, "absol", "wcodemat");
        absol = keel::as<keel::i32>(av);
    }
    return wcodematCore(X, nb, opt.as_ref(), absol, mr);
}

Value im2bw(const Value &I, const Value &arg2, const Value &arg3, keel::Allocator *mr)
{
    keel::f64 level = 0.5;
    Value gray;
    if (!arg2.isUnset() && arg2.dims().ndim() == 2 && arg2.dims().cols() == 3
        && arg2.dims().rows() >= 1 && arg2.numel() > 1) {
        gray = ind2gray(I, arg2, mr);
        if (!arg3.isUnset() && !arg3.isEmpty())
            level = arg3.toScalar();
    } else {
        if (!arg2.isUnset() && !arg2.isEmpty())
            level = arg2.toScalar();
        if (I.dims().is3D() && I.dims().pages() == 3)
            gray = detail::rgb2gray(I, mr);
        else
            gray = I;
    }
    if (!keel::is_finite(level) || level < 0.0 || level > 1.0)
        throw Error("im2bw: threshold level must be in [0, 1]",
                    0, 0, "im2bw", "", "numkit:im2bw:level");
    return imbinarizeScalarCore(gray, level, mr);
}

void graythresh(const Value &I, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    auto [t, em] = graythreshCore(I, mr);
    if (!outs.empty()) outs[0] = keel::move(t);
    if (outs.size() >= 2u) outs[1] = keel::move(em);
}

void otsuthresh(const Value &counts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    auto [t, em] = otsuthreshCore(counts, mr);
    if (!outs.empty()) outs[0] = keel::move(t);
    if (outs.size() >= 2u) outs[1] = keel::move(em);
}

void multithresh(const Value &A, const Value &numThresh, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 N = (!numThresh.isUnset() && !numThresh.isEmpty())
                            ? keel::as<keel::i32>(numThresh.toScalar()) : 1;
    auto [t, em] = multithreshCore(A, N, mr);
    if (!outs.empty()) outs[0] = keel::move(t);
    if (outs.size() >= 2u) outs[1] = keel::move(em);
}

Value imbinarize(const Value &I, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 6u, "imbinarize");
    if (!opts.empty() && opts[0].isText()) {
        keel::String m = opts[0].toString();
        m.to_ascii_lower_in_place();
        if (m == "global") {
            auto [t, em] = graythreshCore(I, mr);
            keel::unused(em);
            return imbinarizeScalarCore(I, t.toScalar(), mr);
        }
        if (m == "adaptive") {
            keel::f64 sens = 0.5;
            keel::String polarity = keel::String::from("bright");
            argcheck::ArgParser ap(opts.slice(1u), "imbinarize", 3u);
            ap.forEachRawNvPair([&](keel::StringRef raw, const Value &val) {
                keel::String nm = keel::String::from(raw);
                nm.to_ascii_lower_in_place();
                if (nm == "sensitivity") sens = val.toScalar();
                else if (nm == "foregroundpolarity") {
                    polarity = val.toString();
                    polarity.to_ascii_lower_in_place();
                } else {
                    throw Error(keel::format("imbinarize: unknown option '{}'", raw),
                                0, 0, "imbinarize", "", "numkit:imbinarize:opt");
                }
            }, "nv", "nv");
            if (polarity != "bright" && polarity != "dark")
                throw Error("imbinarize: ForegroundPolarity must be 'bright' or 'dark'",
                            0, 0, "imbinarize", "", "numkit:imbinarize:polarity");
            Value T = adaptthreshCore(I, sens, 0, 0, 0,
                                      stem::image::AdaptThreshStat::Mean,
                                      polarity == "dark", mr);
            return imbinarizeMatCore(I, T, mr);
        }
        throw Error("imbinarize: method must be 'global' or 'adaptive'",
                    0, 0, "imbinarize", "", "numkit:imbinarize:method");
    }

    if (!opts.empty() && !opts[0].isEmpty()) {
        if (opts[0].numel() == 1u)
            return imbinarizeScalarCore(I, opts[0].toScalar(), mr);
        return imbinarizeMatCore(I, opts[0], mr);
    }
    auto [t, em] = graythreshCore(I, mr);
    keel::unused(em);
    return imbinarizeScalarCore(I, t.toScalar(), mr);
}

void imquantize(const Value &A, const Value &levels, const Value &values,
                keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    Value idx = imquantizeCore(A, levels, mr);
    if (!values.isUnset() && !values.isEmpty()) {
        const keel::usize Lcount = levels.numel();
        if (values.numel() != Lcount + 1u)
            throw Error("imquantize: values must have numel(levels)+1 elements",
                        0, 0, "imquantize", "", "numkit:imquantize:values");
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto valRef = coerce::viewDouble(values, scratch);
        keel::Array<keel::f64> qbuf(idx.numel(), 0.0, scratch.allocator());
        keel::transform(idx.span<keel::f64>(), [&](keel::f64 iv) noexcept {
            return valRef[keel::as<keel::usize>(iv) - 1u];
        }, qbuf.as_mut_ref());
        Value quant = fromBuffer(idx.dims(), qbuf.as_ref(), values.type(), mr);
        if (!outs.empty()) outs[0] = keel::move(quant);
        if (outs.size() >= 2u) outs[1] = keel::move(idx);
    } else {
        if (outs.size() >= 2u) {
            outs[0] = idx;
            outs[1] = keel::move(idx);
        } else if (!outs.empty()) {
            outs[0] = keel::move(idx);
        }
    }
}

} // namespace numkit::image

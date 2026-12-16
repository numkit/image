// toolboxes/image/src/quality/quality.cpp
//
// Thin Value/argcheck wrappers delegating immse, psnr, ssim, multissim,
// multissim3, mean2, std2, and corr2 to keel::vmath and stem::image.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/vmath.h>
#include <stem/image.h>
#include <numkit/image.hpp>
#include "type_gates.hpp"
#include <numkit/value/arg_parser.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::image {

namespace {

keel::f64 class_peak(ValueType t) {
    return internal::classPeakValue(t);
}

keel::f64 class_dynamic_range(ValueType t) {
    return internal::classDynamicRange(t);
}

keel::f64 sum_squared_error(const Value &A, const Value &B) {
    const keel::usize N = A.numel();
    if (N == 0) return 0.0;
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    if (A.isComplex() || B.isComplex()) {
        return keel::vmath::sum_sq_diff(coerce::viewComplex(A, scratch).data(),
                                        coerce::viewComplex(B, scratch).data(), N);
    }
    return keel::vmath::sum_sq_diff(coerce::viewDouble(A, scratch).data(),
                                    coerce::viewDouble(B, scratch).data(), N);
}

void checkImmseArgs(const Value &A, const Value &B) {
    internal::requireImageClassAllowComplex(A, "immse", "A", 1,
                                            internal::ImgClasses::FloatInt);
    internal::requireImageClassAllowComplex(B, "immse", "B", 2,
                                            internal::ImgClasses::FloatInt);
    const auto eff = [](const Value &v) {
        if (v.type() == ValueType::COMPLEX) return ValueType::DOUBLE;
        if (v.type() == ValueType::COMPLEX_SINGLE) return ValueType::SINGLE;
        return v.type();
    };
    if (eff(A) != eff(B)) {
        throw Error(keel::format("immse: A and B must have the same class (got {} and {}).",
                                 mtypeName(A.type()), mtypeName(B.type())),
                    0, 0, "immse", "", "numkit:immse:differentClass");
    }
    if (A.numel() != B.numel())
        throw Error("immse: A and B must have the same number of elements",
                    0, 0, "immse", "", "numkit:immse:size");
}

void checkPsnrArgs(const Value &A, const Value &B) {
    internal::requireImageClass(A, "psnr", "A", 1, internal::ImgClasses::FloatInt);
    internal::requireImageClass(B, "psnr", "B", 2, internal::ImgClasses::FloatInt);
    internal::requireSameClassPair(A, B, "psnr");
    if (A.numel() != B.numel())
        throw Error("psnr: A and B must have the same number of elements",
                    0, 0, "psnr", "", "numkit:psnr:size");
}

void checkSsimArgs(const Value &A, const Value &B) {
    internal::requireImageClass(A, "ssim", "A", 1, internal::ImgClasses::FloatInt);
    internal::requireImageClass(B, "ssim", "B", 2, internal::ImgClasses::FloatInt);
    internal::requireSameClassPair(A, B, "ssim");
    if (A.dims() != B.dims())
        throw Error("ssim: A and ref must have the same size",
                    0, 0, "ssim", "", "numkit:ssim:size");
}

void checkCorr2Args(const Value &A, const Value &B) {
    if (B.numel() != A.numel())
        throw Error("corr2: A and B must have the same number of elements",
                    0, 0, "corr2", "", "numkit:corr2:size");
}

keel::Array<keel::f64> promote_msssim_buf(const Value &V, keel::Allocator *alloc) {
    const keel::usize n = V.numel();
    keel::Array<keel::f64> out = coerce::toDoubleArray(V, alloc);
    if (V.type() == ValueType::INT16) {
        const keel::f64 bias = 32768.0;
        keel::vmath::broadcast_2d_colmajor<keel::f64>(
            keel::vmath::BinaryOp::Add, out.data(), n, 1u, &bias, 1u, 1u, out.data(), n, 1u);
    }
    return out;
}

Value cast_score_value(keel::f64 v, ValueType originalClass, keel::Allocator *mr) {
    if (originalClass == ValueType::DOUBLE) return Value::scalar(v, mr);
    const keel::f32 vf = keel::as<keel::f32>(v);
    return fromBuffer(Dims{1, 1}, keel::ArrayRef<keel::f32>(&vf, 1),
                             ValueType::SINGLE, mr);
}

void validate_scale_weights(keel::ArrayRef<keel::f64> sw, keel::i32 num_scales, keel::StringRef fn) {
    const keel::i32 err = stem::image::validate_scale_weights(sw, num_scales);
    if (err == 1)
        throw Error(keel::format("{}: length(ScaleWeights) must equal NumScales", fn),
                    0, 0, fn, "", keel::format("numkit:{}:swLen", fn));
    if (err == 2)
        throw Error(keel::format("{}: ScaleWeights must be non-negative", fn),
                    0, 0, fn, "", keel::format("numkit:{}:swNeg", fn));
    if (err == 3)
        throw Error(keel::format("{}: ScaleWeights must have at least one positive element", fn),
                    0, 0, fn, "", keel::format("numkit:{}:swZero", fn));
}

struct MultiSsimOpts {
    keel::i32 num_scales = 5;
    keel::Array<keel::f64> scale_weights;
    keel::f64 sigma = 1.5;
    keel::f64 dynamic_range = -1.0;
};

MultiSsimOpts parseMultiSsimOpts(keel::StringRef fn, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    MultiSsimOpts parsed;
    parsed.scale_weights = keel::Array<keel::f64>(mr);
    argcheck::ArgParser ap(opts, fn, 3);
    ap.forEachRawNvPair([&](keel::StringRef key, const Value &val,
                            keel::i32 /*keyPos*/, keel::i32 valPos) {
        if (key.equals_ignore_ascii_case("numscales")) {
            parsed.num_scales = argcheck::expectedPositiveInteger(
                argcheck::expectedReal(val, valPos, "NumScales", fn),
                valPos, "NumScales", fn);
        } else if (key.equals_ignore_ascii_case("scaleweights")) {
            parsed.scale_weights = coerce::toDoubleArray(val, mr);
        } else if (key.equals_ignore_ascii_case("sigma")) {
            parsed.sigma = val.toScalar();
        } else if (key.equals_ignore_ascii_case("dynamicrange")) {
            parsed.dynamic_range = val.toScalar();
        } else {
            throw Error(keel::format("{}: unknown option '{}'", fn, key),
                        0, 0, fn, "", keel::format("numkit:{}:unknownNv", fn));
        }
    }, "badNv", "badNv");
    return parsed;
}

Value packQualityMapsCell(keel::ArrayRef<Value> qmaps, keel::Allocator *mr)
{
    Value cell = cells::create(1u, qmaps.size(), mr);
    if (!qmaps.empty()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::usize> idx(qmaps.size(), scratch.allocator());
        keel::iota(idx.as_mut_ref(), keel::usize{0u});
        keel::for_each(idx.as_ref(), [&](keel::usize k) {
            cells::atMut(cell, k) = qmaps[k];
        });
    }
    return cell;
}

void psnrCompute(const Value &A, const Value &B, const Value &peakval,
                 keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    checkPsnrArgs(A, B);
    keel::f64 peak = class_peak(A.type());
    if (!peakval.isUnset() && !peakval.isEmpty()) {
        if (!peakval.isNumeric() || peakval.isComplex() || peakval.numel() != 1u)
            throw Error("psnr: PEAKVAL must be a positive real numeric scalar",
                        0, 0, "psnr", "", "numkit:psnr:invalidPeakval");
        peak = peakval.toScalar();
        if (!keel::is_finite(peak) || !(peak > 0.0))
            throw Error("psnr: PEAKVAL must be finite and positive",
                        0, 0, "psnr", "", "numkit:psnr:invalidPeakval");
    }

    const keel::usize n = A.numel();
    if (n == 0u) {
        outs[0] = Value::scalar(keel::Limits<keel::f64>::infinity(), mr);
        if (outs.size() >= 2u) outs[1] = Value::scalar(keel::kNaN, mr);
        return;
    }

    const keel::f64 mse = sum_squared_error(A, B) / keel::f64(n);
    const keel::f64 peaksnr = (mse == 0.0)
        ? keel::Limits<keel::f64>::infinity()
        : (10.0 * keel::log10(peak * peak / mse));
    outs[0] = Value::scalar(peaksnr, mr);

    if (outs.size() >= 2u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto bv = coerce::viewDouble(B, scratch);
        const keel::f64 refPow = keel::vmath::dot(bv.data(), bv.data(), n) / keel::f64(n);
        keel::f64 snr = 0.0;
        if (mse == 0.0) {
            snr = (refPow == 0.0) ? keel::kNaN : keel::Limits<keel::f64>::infinity();
        } else if (refPow == 0.0) {
            snr = -keel::Limits<keel::f64>::infinity();
        } else {
            snr = 10.0 * keel::log10(refPow / mse);
        }
        outs[1] = Value::scalar(snr, mr);
    }
}

void ssimCompute(const Value &A, const Value &B, keel::ArrayRef<Value> opts,
                 keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    checkSsimArgs(A, B);

    stem::image::SsimOptions sopts{};
    sopts.dynamic_range = class_dynamic_range(A.type());

    argcheck::ArgParser ap(opts, "ssim", 3);
    ap.forEachRawNvPair([&](keel::StringRef key, const Value &val,
                            keel::i32 /*kp*/, keel::i32 vp) {
        if (key.equals_ignore_ascii_case("radius")) {
            const keel::f64 r = argcheck::expectedReal(val, vp, "Radius", "ssim");
            if (!keel::is_finite(r) || !(r > 0.0))
                throw Error("ssim: Radius must be positive and finite",
                            0, 0, "ssim", "", "numkit:ssim:radius");
            sopts.radius = r;
        } else if (key.equals_ignore_ascii_case("dynamicrange")) {
            const keel::f64 dr = argcheck::expectedReal(val, vp, "DynamicRange", "ssim");
            if (!keel::is_finite(dr) || !(dr > 0.0))
                throw Error("ssim: DynamicRange must be positive and finite",
                            0, 0, "ssim", "", "numkit:ssim:dynamicRange");
            sopts.dynamic_range = dr;
        } else if (key.equals_ignore_ascii_case("exponents")) {
            if (!val.isNumeric() || val.isComplex() || val.numel() != 3u)
                throw Error("ssim: Exponents must be a 3-element non-negative numeric vector",
                            0, 0, "ssim", "", "numkit:ssim:exponents");
            keel::ArenaTemp sc = keel::get_scratch(mr);
            const auto ev = coerce::viewDouble(val, sc);
            if (!keel::all_of(ev, [](keel::f64 x) noexcept { return keel::is_finite(x) && x >= 0.0; }))
                throw Error("ssim: Exponents must be non-negative and finite",
                            0, 0, "ssim", "", "numkit:ssim:exponents");
            sopts.exponents[0] = ev[0];
            sopts.exponents[1] = ev[1];
            sopts.exponents[2] = ev[2];
        } else if (key.equals_ignore_ascii_case("regularizationconstants")) {
            if (!val.isNumeric() || val.isComplex() || val.numel() != 3u)
                throw Error("ssim: RegularizationConstants must be a 3-element non-negative numeric vector",
                            0, 0, "ssim", "", "numkit:ssim:regConst");
            keel::ArenaTemp sc = keel::get_scratch(mr);
            const auto rv = coerce::viewDouble(val, sc);
            if (!keel::all_of(rv, [](keel::f64 x) noexcept { return keel::is_finite(x) && x >= 0.0; }))
                throw Error("ssim: RegularizationConstants must be non-negative and finite",
                            0, 0, "ssim", "", "numkit:ssim:regConst");
            sopts.use_custom_consts = true;
            sopts.reg[0] = rv[0];
            sopts.reg[1] = rv[1];
            sopts.reg[2] = rv[2];
        } else {
            throw Error(keel::format("ssim: unknown option '{}'", key),
                        0, 0, "ssim", "", "numkit:ssim:unknownNv");
        }
    }, "badNv", "badNv");

    const keel::usize H = A.dims().rows();
    const keel::usize W = A.dims().cols();
    const bool is3d = (A.dims().ndims() >= 3 && A.dims().dim(2) > 1u);
    const keel::usize D = is3d ? A.dims().dim(2) : 1u;
    const ValueType outClass = (A.type() == ValueType::SINGLE) ? ValueType::SINGLE : ValueType::DOUBLE;

    if (A.numel() == 0u || H == 0u || W == 0u || D == 0u) {
        outs[0] = (outClass == ValueType::SINGLE) ? cast_score_value(1.0, ValueType::SINGLE, mr)
                                                  : Value::scalar(1.0, mr);
        if (outs.size() >= 2u) outs[1] = Value::forDims(A.dims(), outClass, mr);
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto Ad = promote_msssim_buf(A, scratch.allocator());
    auto Bd = promote_msssim_buf(B, scratch.allocator());

    const bool wantMap = outs.size() >= 2u;
    Value mapDbl = wantMap ? Value::forDimsUninit(A.dims(), ValueType::DOUBLE, mr) : Value();
    keel::MutVolRef<keel::f64> mapRef = wantMap
        ? keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(mapDbl.dataMut<keel::f64>(), A.numel()), H, W, D)
        : keel::MutVolRef<keel::f64>();

    const auto res = stem::image::ssim_nd(
        keel::VolRef<keel::f64>(Ad.as_ref(), H, W, D),
        keel::VolRef<keel::f64>(Bd.as_ref(), H, W, D),
        is3d, sopts, mapRef, scratch.allocator());
    const keel::f64 val = res.value_or(keel::kNaN);

    outs[0] = (outClass == ValueType::SINGLE) ? cast_score_value(val, ValueType::SINGLE, mr)
                                              : Value::scalar(val, mr);
    if (wantMap) {
        if (outClass == ValueType::DOUBLE) {
            outs[1] = keel::move(mapDbl);
        } else {
            outs[1] = fromBuffer(A.dims(), mapDbl.span<keel::f64>(), ValueType::SINGLE, mr);
        }
    }
}

Value multissimCompute(const Value &A, const Value &Iref,
                       keel::i32 num_scales,
                       keel::ArrayRef<keel::f64> scale_weights_in,
                       keel::f64 sigma, keel::f64 dynamic_range_in,
                       keel::Array<Value> *quality_maps_out,
                       keel::Allocator *mr)
{
    internal::requireImageClass(A, "multissim", "A", 1, internal::ImgClasses::FloatInt);
    internal::requireImageClass(Iref, "multissim", "ref", 2, internal::ImgClasses::FloatInt);
    internal::requireSameClassPair(A, Iref, "multissim");
    if (A.dims().rows() != Iref.dims().rows() || A.dims().cols() != Iref.dims().cols())
        throw Error("multissim: I and Iref must have the same size",
                    0, 0, "multissim", "", "numkit:multissim:size");
    if (num_scales < 1)
        throw Error("multissim: NumScales must be a positive integer",
                    0, 0, "multissim", "", "numkit:multissim:numScales");
    if (!keel::is_finite(sigma) || sigma <= 0.0)
        throw Error("multissim: Sigma must be a positive scalar",
                    0, 0, "multissim", "", "numkit:multissim:sigma");

    const keel::usize H = A.dims().rows();
    const keel::usize W = A.dims().cols();
    if (!stem::image::multissim_dims_ok(H, W, 1u, num_scales, false))
        throw Error(keel::format("multissim: image too small for NumScales={}", num_scales),
                    0, 0, "multissim", "", "numkit:multissim:tooSmall");
    validate_scale_weights(scale_weights_in, num_scales, "multissim");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f64 L = (dynamic_range_in > 0.0) ? dynamic_range_in : class_dynamic_range(A.type());

    if (A.type() == ValueType::DOUBLE) {
        auto Ad = promote_msssim_buf(A, scratch.allocator());
        auto Bd = promote_msssim_buf(Iref, scratch.allocator());
        keel::Array<stem::image::MultiSsimScaleMap2D> maps(scratch.allocator());
        const auto score_res = stem::image::multissim_2d(
            keel::MatRef<keel::f64>(Ad.as_ref(), H, W),
            keel::MatRef<keel::f64>(Bd.as_ref(), H, W),
            num_scales, scale_weights_in, sigma, L,
            quality_maps_out ? &maps : nullptr, scratch.allocator());
        if (quality_maps_out) {
            quality_maps_out->clear();
            quality_maps_out->reserve(maps.size());
            keel::for_each(maps.as_ref(), [&](const stem::image::MultiSsimScaleMap2D &m) {
                quality_maps_out->push_back(
                    fromBuffer(Dims{m.height, m.width}, m.data.as_ref(), ValueType::DOUBLE, mr));
            });
        }
        return cast_score_value(score_res.value_or(keel::kNaN), A.type(), mr);
    }

    auto toF32Buf = [&](const Value &V) {
        keel::Array<keel::f32> out(V.numel(), 0.0f, scratch.allocator());
        const keel::f32 bias = (V.type() == ValueType::INT16) ? 32768.0f : 0.0f;
        keel::transform(coerce::viewDouble(V, scratch),
                        [bias](keel::f64 v) noexcept { return keel::as<keel::f32>(v) + bias; },
                        out.as_mut_ref());
        return out;
    };
    auto Af = toF32Buf(A);
    auto Bf = toF32Buf(Iref);
    keel::Array<stem::image::MultiSsimScaleMap2DF32> maps(scratch.allocator());
    const auto score_res = stem::image::multissim_2d_f32(
        keel::MatRef<keel::f32>(Af.as_ref(), H, W),
        keel::MatRef<keel::f32>(Bf.as_ref(), H, W),
        num_scales, scale_weights_in, sigma, L,
        quality_maps_out ? &maps : nullptr, scratch.allocator());
    if (quality_maps_out) {
        quality_maps_out->clear();
        quality_maps_out->reserve(maps.size());
        keel::for_each(maps.as_ref(), [&](const stem::image::MultiSsimScaleMap2DF32 &m) {
            quality_maps_out->push_back(
                fromBuffer(Dims{m.height, m.width}, m.data.as_ref(), ValueType::SINGLE, mr));
        });
    }
    return cast_score_value(keel::as<keel::f64>(score_res.value_or(keel::as<keel::f32>(keel::kNaN))),
                            A.type(), mr);
}

Value multissim3Compute(const Value &V, const Value &Vref,
                        keel::i32 num_scales,
                        keel::ArrayRef<keel::f64> scale_weights_in,
                        keel::f64 sigma, keel::f64 dynamic_range_in,
                        keel::Array<Value> *quality_maps_out,
                        keel::Allocator *mr)
{
    internal::requireImageClass(V, "multissim3", "V", 1, internal::ImgClasses::FloatInt);
    internal::requireImageClass(Vref, "multissim3", "ref", 2, internal::ImgClasses::FloatInt);
    internal::requireSameClassPair(V, Vref, "multissim3");
    if (V.dims().rows() != Vref.dims().rows() || V.dims().cols() != Vref.dims().cols()
        || V.dims().pages() != Vref.dims().pages())
        throw Error("multissim3: V and Vref must have the same size",
                    0, 0, "multissim3", "", "numkit:multissim3:size");
    if (num_scales < 1)
        throw Error("multissim3: NumScales must be a positive integer",
                    0, 0, "multissim3", "", "numkit:multissim3:numScales");
    if (!keel::is_finite(sigma) || sigma <= 0.0)
        throw Error("multissim3: Sigma must be a positive scalar",
                    0, 0, "multissim3", "", "numkit:multissim3:sigma");

    const keel::usize H = V.dims().rows();
    const keel::usize W = V.dims().cols();
    const keel::usize D = (V.dims().ndim() > 2u) ? V.dims().pages() : 1u;
    if (!stem::image::multissim_dims_ok(H, W, D, num_scales, true))
        throw Error(keel::format("multissim3: volume too small for NumScales={}", num_scales),
                    0, 0, "multissim3", "", "numkit:multissim3:tooSmall");
    validate_scale_weights(scale_weights_in, num_scales, "multissim3");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto Ad = promote_msssim_buf(V, scratch.allocator());
    auto Bd = promote_msssim_buf(Vref, scratch.allocator());
    const keel::f64 L = (dynamic_range_in > 0.0) ? dynamic_range_in : class_dynamic_range(V.type());

    keel::Array<stem::image::MultiSsimScaleMap3D> maps(scratch.allocator());
    const auto score_res = stem::image::multissim_3d(
        keel::VolRef<keel::f64>(Ad.as_ref(), H, W, D),
        keel::VolRef<keel::f64>(Bd.as_ref(), H, W, D),
        num_scales, scale_weights_in, sigma, L,
        quality_maps_out ? &maps : nullptr, scratch.allocator());

    if (quality_maps_out) {
        quality_maps_out->clear();
        quality_maps_out->reserve(maps.size());
        keel::for_each(maps.as_ref(), [&](const stem::image::MultiSsimScaleMap3D &m) {
            const Dims dm = (m.depth == 1) ? Dims{m.height, m.width}
                                           : Dims{m.height, m.width, m.depth};
            quality_maps_out->push_back(
                fromBuffer(dm, m.data.as_ref(), ValueType::DOUBLE, mr));
        });
    }
    return cast_score_value(score_res.value_or(keel::kNaN), V.type(), mr);
}

} // namespace

Value immse(const Value &A, const Value &B, keel::Allocator *mr) {
    checkImmseArgs(A, B);
    const keel::f64 mse = (A.numel() > 0)
                        ? sum_squared_error(A, B) / keel::f64(A.numel())
                        : 0.0;
    return Value::scalar(mse, mr);
}

void psnr(const Value &A, const Value &ref, const Value &peakval,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr) {
    psnrCompute(A, ref, peakval, outs, mr);
}

void ssim(const Value &A, const Value &ref, keel::ArrayRef<Value> opts,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr) {
    ssimCompute(A, ref, opts, outs, mr);
}

Value mean2(const Value &I, keel::Allocator *mr) {
    if (I.numel() == 0) return Value::scalar(keel::kNaN, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    return Value::scalar(stem::image::mean2(coerce::viewDouble(I, scratch)), mr);
}

Value std2(const Value &I, keel::Allocator *mr) {
    if (I.numel() == 0) return Value::scalar(keel::kNaN, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    return Value::scalar(stem::image::std2(coerce::viewDouble(I, scratch)), mr);
}

Value corr2(const Value &A, const Value &B, keel::Allocator *mr) {
    checkCorr2Args(A, B);
    if (A.numel() == 0) return Value::scalar(keel::kNaN, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    return Value::scalar(stem::image::corr2(coerce::viewDouble(A, scratch), coerce::viewDouble(B, scratch)), mr);
}

void multissim(const Value &A, const Value &ref, keel::ArrayRef<Value> opts,
               keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const MultiSsimOpts parsed = parseMultiSsimOpts("multissim", opts, mr);
    keel::Array<Value> qmaps(mr);
    const bool wantMaps = outs.size() >= 2u;
    Value score = multissimCompute(A, ref, parsed.num_scales, parsed.scale_weights.as_ref(),
                                   parsed.sigma, parsed.dynamic_range,
                                   wantMaps ? &qmaps : nullptr, mr);
    if (!outs.empty()) {
        outs[0] = keel::move(score);
    }
    if (wantMaps) {
        outs[1] = packQualityMapsCell(qmaps.as_ref(), mr);
    }
}

void multissim3(const Value &A, const Value &ref, keel::ArrayRef<Value> opts,
                keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const MultiSsimOpts parsed = parseMultiSsimOpts("multissim3", opts, mr);
    keel::Array<Value> qmaps(mr);
    const bool wantMaps = outs.size() >= 2u;
    Value score = multissim3Compute(A, ref, parsed.num_scales, parsed.scale_weights.as_ref(),
                                    parsed.sigma, parsed.dynamic_range,
                                    wantMaps ? &qmaps : nullptr, mr);
    if (!outs.empty()) {
        outs[0] = keel::move(score);
    }
    if (wantMaps) {
        outs[1] = packQualityMapsCell(qmaps.as_ref(), mr);
    }
}

} // namespace numkit::image

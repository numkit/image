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
#include <numkit/image/internal/type_gates.hpp>
#include <numkit/image/quality/quality.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::image {

namespace {

keel::f64 class_peak(ValueType t) {
    switch (t) {
        case ValueType::UINT8:  return 255.0;
        case ValueType::UINT16: return 65535.0;
        case ValueType::INT16:  return 32767.0;
        default:                return 1.0;
    }
}

keel::f64 class_dynamic_range(ValueType t) {
    switch (t) {
        case ValueType::UINT8:  return 255.0;
        case ValueType::UINT16: return 65535.0;
        case ValueType::INT16:  return 65535.0;
        default:                return 1.0;
    }
}

keel::f64 sum_squared_error(const Value &A, const Value &B) {
    const keel::usize N = A.numel();
    if (N == 0) return 0.0;
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    if (A.isComplex() || B.isComplex()) {
        return keel::vmath::sum_sq_diff(A.viewComplex(scratch).data(),
                                        B.viewComplex(scratch).data(), N);
    }
    return keel::vmath::sum_sq_diff(A.viewDouble(scratch).data(),
                                    B.viewDouble(scratch).data(), N);
}

void immse_argcheck(const Value &A, const Value &B) {
    internal::requireImageClassAllowComplex(A, "immse", "A", 1,
                                            internal::ImgClasses::FloatInt);
    internal::requireImageClassAllowComplex(B, "immse", "B", 2,
                                            internal::ImgClasses::FloatInt);
    const auto eff = [](const Value &v) {
        return v.type() == ValueType::COMPLEX ? ValueType::DOUBLE : v.type();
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

void psnr_argcheck(const Value &A, const Value &B) {
    internal::requireImageClass(A, "psnr", "A", 1, internal::ImgClasses::FloatInt);
    internal::requireImageClass(B, "psnr", "B", 2, internal::ImgClasses::FloatInt);
    internal::requireSameClassPair(A, B, "psnr");
    if (A.numel() != B.numel())
        throw Error("psnr: A and B must have the same number of elements",
                    0, 0, "psnr", "", "numkit:psnr:size");
}

void ssim_argcheck(const Value &A, const Value &B) {
    internal::requireImageClass(A, "ssim", "A", 1, internal::ImgClasses::FloatInt);
    internal::requireImageClass(B, "ssim", "B", 2, internal::ImgClasses::FloatInt);
    internal::requireSameClassPair(A, B, "ssim");
    if (A.numel() != B.numel())
        throw Error("ssim: A and B must have the same number of elements",
                    0, 0, "ssim", "", "numkit:ssim:size");
}

void corr2_argcheck(const Value &A, const Value &B) {
    if (B.numel() != A.numel())
        throw Error("corr2: A and B must have the same number of elements",
                    0, 0, "corr2", "", "numkit:corr2:size");
}

keel::Array<keel::f64> promote_msssim_buf(const Value &V, keel::Allocator *alloc) {
    const keel::usize n = V.numel();
    keel::Array<keel::f64> out(n, 0.0, alloc);
    V.copyAsDouble(out.as_mut_ref());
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
    return Value::fromBuffer(Dims{1, 1}, keel::ArrayRef<keel::f32>(&vf, 1),
                             ValueType::SINGLE, mr);
}

void validate_scale_weights(keel::ArrayRef<keel::f64> sw, keel::i32 num_scales, const char *fn) {
    if (sw.empty()) return;
    if (keel::as<keel::i32>(sw.size()) != num_scales)
        throw Error(keel::format("{}: length(ScaleWeights) must equal NumScales", fn),
                    0, 0, fn, "", keel::format("numkit:{}:swLen", fn));
    keel::f64 swsum = 0.0;
    for (keel::f64 v : sw) {
        if (v < 0.0)
            throw Error(keel::format("{}: ScaleWeights must be non-negative", fn),
                        0, 0, fn, "", keel::format("numkit:{}:swNeg", fn));
        swsum += v;
    }
    if (swsum <= 0.0)
        throw Error(keel::format("{}: ScaleWeights must have at least one positive element", fn),
                    0, 0, fn, "", keel::format("numkit:{}:swZero", fn));
}

} // namespace

Value immse(const Value &A, const Value &B, keel::Allocator *mr) {
    immse_argcheck(A, B);
    const keel::f64 mse = (A.numel() > 0)
                        ? sum_squared_error(A, B) / keel::f64(A.numel())
                        : 0.0;
    return Value::scalar(mse, mr);
}

Value psnr(const Value &A, const Value &B, keel::f64 peak, keel::Allocator *mr) {
    psnr_argcheck(A, B);
    if (keel::is_nan(peak)) peak = class_peak(A.type());
    if (A.numel() == 0) return Value::scalar(keel::Limits<keel::f64>::infinity(), mr);
    const keel::f64 mse = sum_squared_error(A, B) / keel::f64(A.numel());
    if (mse == 0.0) return Value::scalar(keel::Limits<keel::f64>::infinity(), mr);
    const keel::f64 db = 10.0 * keel::log10(peak * peak / mse);
    return Value::scalar(db, mr);
}

Value ssim(const Value &A, const Value &B, keel::Allocator *mr) {
    ssim_argcheck(A, B);
    const keel::usize H = A.dims().rows();
    const keel::usize W = A.dims().cols();
    if (H == 0 || W == 0) return Value::scalar(1.0, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto unit = [&](const Value &X) {
        keel::Array<keel::f64> out(X.numel(), 0.0, scratch.allocator());
        X.copyAsDouble(out.as_mut_ref());
        const keel::f64 inv_peak = 1.0 / class_peak(X.type());
        if (inv_peak != 1.0) {
            for (keel::f64 &v : out) v *= inv_peak;
        }
        return out;
    };
    auto Au = unit(A), Bu = unit(B);
    const auto res = stem::image::ssim(
        keel::MatRef<keel::f64>(Au.as_ref(), H, W),
        keel::MatRef<keel::f64>(Bu.as_ref(), H, W),
        1.0, scratch.allocator());
    return Value::scalar(res.value_or(keel::kNaN), mr);
}

Value mean2(const Value &A, keel::Allocator *mr) {
    if (A.numel() == 0) return Value::scalar(keel::kNaN, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    return Value::scalar(stem::image::mean2(A.viewDouble(scratch)), mr);
}

Value std2(const Value &A, keel::Allocator *mr) {
    if (A.numel() == 0) return Value::scalar(keel::kNaN, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    return Value::scalar(stem::image::std2(A.viewDouble(scratch)), mr);
}

Value multissim(const Value &A, const Value &Iref,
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
    {
        keel::usize h = H, w = W;
        for (keel::i32 i = 1; i < num_scales; ++i) {
            if (h <= 1 || w <= 1)
                throw Error(keel::format("multissim: image too small for NumScales={}", num_scales),
                            0, 0, "multissim", "", "numkit:multissim:tooSmall");
            h = (h + 1) / 2;
            w = (w + 1) / 2;
        }
    }
    validate_scale_weights(scale_weights_in, num_scales, "multissim");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto Ad = promote_msssim_buf(A, scratch.allocator());
    auto Bd = promote_msssim_buf(Iref, scratch.allocator());
    const keel::f64 L = (dynamic_range_in > 0.0) ? dynamic_range_in : class_dynamic_range(A.type());

    keel::Array<stem::image::MultiSsimScaleMap2D> maps(scratch.allocator());
    const auto score_res = stem::image::multissim_2d(
        keel::MatRef<keel::f64>(Ad.as_ref(), H, W),
        keel::MatRef<keel::f64>(Bd.as_ref(), H, W),
        num_scales, scale_weights_in, sigma, L,
        quality_maps_out ? &maps : nullptr, scratch.allocator());

    if (quality_maps_out) {
        quality_maps_out->clear();
        quality_maps_out->reserve(maps.size());
        for (const auto &m : maps) {
            quality_maps_out->push_back(
                Value::fromBuffer(Dims{m.height, m.width}, m.data.as_ref(), ValueType::DOUBLE, mr));
        }
    }
    return cast_score_value(score_res.value_or(keel::kNaN), A.type(), mr);
}

Value multissim3(const Value &V, const Value &Vref,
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
    const keel::usize D = V.dims().is3D() ? V.dims().pages() : 1;
    {
        keel::usize h = H, w = W, d = D;
        for (keel::i32 i = 1; i < num_scales; ++i) {
            if (h <= 1 || w <= 1 || d <= 1)
                throw Error(keel::format("multissim3: volume too small for NumScales={}", num_scales),
                            0, 0, "multissim3", "", "numkit:multissim3:tooSmall");
            h = (h + 1) / 2;
            w = (w + 1) / 2;
            d = (d + 1) / 2;
        }
    }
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
        for (const auto &m : maps) {
            const Dims dm = (m.depth == 1) ? Dims{m.height, m.width}
                                           : Dims{m.height, m.width, m.depth};
            quality_maps_out->push_back(
                Value::fromBuffer(dm, m.data.as_ref(), ValueType::DOUBLE, mr));
        }
    }
    return cast_score_value(score_res.value_or(keel::kNaN), V.type(), mr);
}

Value corr2(const Value &A, const Value &B, keel::Allocator *mr) {
    corr2_argcheck(A, B);
    if (A.numel() == 0) return Value::scalar(keel::kNaN, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    return Value::scalar(stem::image::corr2(A.viewDouble(scratch), B.viewDouble(scratch)), mr);
}

} // namespace numkit::image

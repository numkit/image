// modules/image/src/filter/filter.cpp
//
// Core image filtering and kernel generation wrappers delegating to stem::image.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/random.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/tuple.h>
#include <numkit/image.hpp>
#include "type_gates.hpp"
#include <numkit/sys/rng_context.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <stem/image.h>
#include "image_internal.hpp"

namespace numkit::image {

namespace {

inline stem::image::PadMode toStemPad(detail::PadMode m) noexcept
{
    switch (m) {
        case detail::PadMode::Constant:  return stem::image::PadMode::Constant;
        case detail::PadMode::Replicate: return stem::image::PadMode::Replicate;
        case detail::PadMode::Symmetric: return stem::image::PadMode::Symmetric;
        case detail::PadMode::Circular:  return stem::image::PadMode::Circular;
    }
    return stem::image::PadMode::Constant;
}

Value matDouble(keel::ArrayRef<keel::f64> v, keel::usize rows, keel::usize cols,
                keel::Allocator *mr)
{
    Value out = Value::matrix(rows, cols, ValueType::DOUBLE, mr);
    if (!v.empty())
        keel::copy_n(v.data(), v.size(), out.doubleDataMut());
    return out;
}

Value fromUnitDouble(const Dims &dims, keel::ArrayRef<keel::f64> unitOut,
                     ValueType target, keel::Allocator *mr)
{
    const keel::usize n = dims.numel();
    if (target == ValueType::DOUBLE || target == ValueType::SINGLE)
        return Value::fromBuffer(dims, unitOut, target, mr);
    if (target == ValueType::UINT8) {
        Value out = Value::forDims(dims, ValueType::UINT8, mr);
        if (n > 0u) stem::image::unit_f64_to_u8(unitOut, out.asMutArrayRef<keel::u8>());
        return out;
    }
    if (target == ValueType::UINT16) {
        Value out = Value::forDims(dims, ValueType::UINT16, mr);
        if (n > 0u) stem::image::unit_f64_to_u16(unitOut, out.asMutArrayRef<keel::u16>());
        return out;
    }
    if (target == ValueType::INT16) {
        Value out = Value::forDims(dims, ValueType::INT16, mr);
        if (n > 0u) stem::image::unit_f64_to_i16(unitOut, out.asMutArrayRef<keel::i16>());
        return out;
    }
    if (target == ValueType::LOGICAL) {
        Value out = Value::forDims(dims, ValueType::LOGICAL, mr);
        if (n > 0u)
            stem::image::threshold_ge_u8(
                unitOut, 0.5, keel::MutArrayRef<keel::u8>(out.logicalDataMut(), n));
        return out;
    }
    return Value::fromBuffer(dims, unitOut, ValueType::DOUBLE, mr);
}

void checkPadarrayArgs(const Value &x)
{
    const ValueType t = x.type();
    if (x.numel() > 0u && !x.isLogical() && t != ValueType::DOUBLE &&
        t != ValueType::SINGLE && !internal::isStdImageIntClass(t))
        throw Error("padarray: unsupported class", 0, 0, "padarray", "",
                    "numkit:padarray:badtype");
}

void checkFspecialArgs(keel::StringRef type)
{
    if (type != "average" && type != "gaussian" && type != "laplacian" &&
        type != "log" && type != "sobel" && type != "prewitt" &&
        type != "disk" && type != "unsharp" && type != "motion")
        throw Error(keel::format("fspecial: unknown filter type '{}'", type),
                    0, 0, "fspecial", "", "numkit:fspecial:badtype");
}

void checkImfilterArgs(const Value &I, const Value &h)
{
    internal::requireImageClassAllowComplex(I, "imfilter", "I", 1,
                                            internal::ImgClasses::FloatIntLog);
    internal::requireImageClassAllowComplex(h, "imfilter", "h", 2,
                                            internal::ImgClasses::DoubleOnly);
}

void checkImboxfiltArgs(const Value &I)
{
    internal::requireImageClass(I, "imboxfilt", "I", 1,
                                internal::ImgClasses::FloatInt);
}

void checkIntegralBoxFilterArgs(const Value &I, keel::i32 fH, keel::i32 fW)
{
    if (fH <= 0 || fW <= 0)
        throw Error("integralBoxFilter: filterSize must be positive",
                    0, 0, "integralBoxFilter", "", "numkit:integralBoxFilter:badSize");
    if ((fH & 1) == 0 || (fW & 1) == 0)
        throw Error("integralBoxFilter: filterSize must be odd",
                    0, 0, "integralBoxFilter", "", "numkit:integralBoxFilter:notOdd");

    const auto &d = I.dims();
    if (d.ndim() > 3)
        throw Error("integralBoxFilter: input must be 2-D or 3-D integral image",
                    0, 0, "integralBoxFilter", "", "numkit:integralBoxFilter:rank");

    const keel::usize H1 = d.rows();
    const keel::usize W1 = d.cols();
    if (H1 < 1u || W1 < 1u)
        throw Error("integralBoxFilter: integral image must be at least (1+1) x (1+1)",
                    0, 0, "integralBoxFilter", "", "numkit:integralBoxFilter:tiny");
    const keel::usize H = H1 - 1u;
    const keel::usize W = W1 - 1u;
    if (keel::as<keel::usize>(fH) > H || keel::as<keel::usize>(fW) > W)
        throw Error("integralBoxFilter: filter size too large for integral image",
                    0, 0, "integralBoxFilter", "", "numkit:integralBoxFilter:tooLarge");
}

void checkIntegralBoxFilter3Args(const Value &I, keel::i32 fH, keel::i32 fW, keel::i32 fP)
{
    if (fH <= 0 || fW <= 0 || fP <= 0)
        throw Error("integralBoxFilter3: filterSize must be positive",
                    0, 0, "integralBoxFilter3", "", "numkit:integralBoxFilter3:badSize");
    if ((fH & 1) == 0 || (fW & 1) == 0 || (fP & 1) == 0)
        throw Error("integralBoxFilter3: Expected filterSize to be odd.",
                    0, 0, "integralBoxFilter3", "", "numkit:integralBoxFilter3:notOdd");

    const auto &d = I.dims();
    if (d.ndim() > 3)
        throw Error("integralBoxFilter3: input must be a 3-D integral volume",
                    0, 0, "integralBoxFilter3", "", "numkit:integralBoxFilter3:rank");
    const keel::usize H1 = d.rows();
    const keel::usize W1 = d.cols();
    const keel::usize D1 = d.is3D() ? d.pages() : 1u;
    if (H1 < 2u || W1 < 2u || D1 < 2u)
        throw Error("integralBoxFilter3: integral volume must be at least (1+1)^3",
                    0, 0, "integralBoxFilter3", "", "numkit:integralBoxFilter3:tiny");
    const keel::usize H = H1 - 1u;
    const keel::usize W = W1 - 1u;
    const keel::usize D = D1 - 1u;
    if (keel::as<keel::usize>(fH) > H || keel::as<keel::usize>(fW) > W
        || keel::as<keel::usize>(fP) > D)
        throw Error("integralBoxFilter3: Filter size is too large for integral image.",
                    0, 0, "integralBoxFilter3", "", "numkit:integralBoxFilter3:tooLarge");
}

void checkMedfilt2Args(const Value &I)
{
    internal::requireImageClass(I, "medfilt2", "I", 1,
                                internal::ImgClasses::FloatIntLog);
}

void checkImsharpenArgs(const Value &I, keel::f64 threshold)
{
    internal::requireImageClass(I, "imsharpen", "I", 1,
                                internal::ImgClasses::FloatInt);
    if (!(threshold >= 0.0 && threshold <= 1.0))
        throw Error("imsharpen: threshold must be in [0, 1]",
                    0, 0, "imsharpen", "", "numkit:imsharpen:threshold");
}

void checkImnoiseArgs(const Value &I, keel::StringRef mode)
{
    internal::requireImageClassAllowComplex(I, "imnoise", "I", 1,
                                            internal::ImgClasses::FloatInt);
    if (mode != "gaussian" && mode != "salt & pepper" && mode != "salt&pepper" &&
        mode != "speckle" && mode != "poisson" && mode != "localvar")
        throw Error(keel::format("imnoise: unknown mode '{}'", mode),
                    0, 0, "imnoise", "", "numkit:imnoise:mode");
}

void checkImsmoothArgs(const Value &I, keel::StringRef name, keel::f64 sigma)
{
    internal::requireImageClass(I, "imsmooth", "I", 1,
                                internal::ImgClasses::FloatIntLog);
    if (!name.equals_ignore_ascii_case("gaussian"))
        throw Error("imsmooth: only 'Gaussian' mode is implemented",
                    0, 0, "imsmooth", "", "numkit:imsmooth:mode");
    if (!(sigma > 0.0))
        throw Error("imsmooth: sigma must be positive",
                    0, 0, "imsmooth", "", "numkit:imsmooth:sigma");
}

void checkConvmtx2Args(const Value &h, keel::i32 m, keel::i32 n)
{
    if (h.dims().is3D())
        throw Error("convmtx2: kernel must be 2-D",
                    0, 0, "convmtx2", "", "numkit:convmtx2:dims");
    if (m <= 0 || n <= 0)
        throw Error("convmtx2: m, n must be positive integers",
                    0, 0, "convmtx2", "", "numkit:convmtx2:size");
}

void checkMedfilt3Args(const Value &V, keel::i32 M, keel::i32 N, keel::i32 P)
{
    internal::requireImageClass(V, "medfilt3", "A", 1,
                                internal::ImgClasses::FloatIntLog);
    const keel::i32 m = (M <= 0) ? 3 : M;
    const keel::i32 n = (N <= 0) ? 3 : N;
    const keel::i32 p = (P <= 0) ? 3 : P;
    if (m % 2 == 0 || n % 2 == 0 || p % 2 == 0)
        throw Error("medfilt3: filter sizes must be odd",
                    0, 0, "medfilt3", "", "numkit:medfilt3:size");
}

detail::PadMode parsePadMode(const Value &v, keel::f64 &padValue)
{
    padValue = 0.0;
    if (v.isText()) {
        const keel::String s = v.toString();
        if (s == "replicate") return detail::PadMode::Replicate;
        if (s == "symmetric") return detail::PadMode::Symmetric;
        if (s == "circular")  return detail::PadMode::Circular;
    }
    if (v.numel() == 1u)
        padValue = v.toScalar();
    return detail::PadMode::Constant;
}

Value imnoiseCore(::numkit::sys::RngContext &rng, const Value &I, keel::StringRef mode,
                  const Value &p1, const Value &p2, keel::Allocator *mr)
{
    checkImnoiseArgs(I, mode);
    const ValueType T = I.type();
    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    const keel::usize N = I.numel();

    if (I.isComplex()) {
        if (mode == "salt & pepper" || mode == "salt&pepper") {
            const keel::f64 d = (p1.numel() > 0u) ? p1.toScalar() : 0.05;
            Value out = Value::matrix(H, W, ValueType::COMPLEX, mr);
            if (N > 0u) {
                keel::ArenaTemp scratch = keel::get_scratch(mr);
                keel::Array<keel::f64> uniforms(N, scratch.allocator());
                rng.fillUniform(uniforms.as_mut_ref());
                stem::image::imnoise_salt_pepper_c64(
                    I.asArrayRef<keel::c64>(), d, uniforms.as_ref(),
                    out.asMutArrayRef<keel::c64>());
            }
            return out;
        }
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        Value Ir = Value::matrix(H, W, ValueType::DOUBLE, scratch.allocator());
        if (N > 0u)
            stem::image::complex_extract_real(I.asArrayRef<keel::c64>(), Ir.asMutArrayRef<keel::f64>());
        Value Jr = imnoiseCore(rng, Ir, mode, p1, p2, scratch.allocator());
        Value out = Value::matrix(H, W, ValueType::COMPLEX, mr);
        if (N > 0u)
            stem::image::complex_replace_real(
                Jr.asArrayRef<keel::f64>(), I.asArrayRef<keel::c64>(),
                out.asMutArrayRef<keel::c64>());
        return out;
    }

    if (mode == "localvar" && p1.numel() != N)
        throw Error("imnoise('localvar', V): V must match I in size",
                    0, 0, "imnoise", "", "numkit:imnoise:localvar");

    if (N == 0u) return Value::matrix(H, W, T, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value Iu;
    keel::ArrayRef<keel::f64> unitIn;
    if (T == ValueType::DOUBLE) {
        unitIn = I.asArrayRef<keel::f64>();
    } else if (T == ValueType::SINGLE) {
        unitIn = I.viewDouble(scratch);
    } else {
        Iu = detail::im2double(I, scratch.allocator());
        unitIn = Iu.asArrayRef<keel::f64>();
    }

    keel::Array<keel::f64> unitOut(N, 0.0, scratch.allocator());
    if (mode == "gaussian") {
        const keel::f64 m = (p1.numel() > 0u) ? p1.toScalar() : 0.0;
        const keel::f64 v = (p2.numel() > 0u) ? p2.toScalar() : 0.01;
        const keel::f64 sigma = keel::sqrt(keel::max(v, 0.0));
        keel::Array<keel::f64> noise(N, scratch.allocator());
        rng.fillNormal(noise.as_mut_ref(), sigma);
        stem::image::imnoise_gaussian_unit(unitIn, m, noise.as_ref(), unitOut.as_mut_ref());
    } else if (mode == "salt & pepper" || mode == "salt&pepper") {
        const keel::f64 d = (p1.numel() > 0u) ? p1.toScalar() : 0.05;
        keel::Array<keel::f64> u(N, scratch.allocator());
        rng.fillUniform(u.as_mut_ref());
        stem::image::imnoise_salt_pepper_unit(unitIn, d, u.as_ref(), unitOut.as_mut_ref());
    } else if (mode == "speckle") {
        const keel::f64 v = (p1.numel() > 0u) ? p1.toScalar() : 0.04;
        const keel::f64 sigma = keel::sqrt(keel::max(v, 0.0));
        keel::Array<keel::f64> noise(N, scratch.allocator());
        rng.fillNormal(noise.as_mut_ref(), sigma);
        stem::image::imnoise_speckle_unit(unitIn, noise.as_ref(), unitOut.as_mut_ref());
    } else if (mode == "poisson") {
        const keel::f64 scale = (T == ValueType::UINT8)
            ? 255.0
            : ((T == ValueType::UINT16) ? 65535.0 : 1e12);
        keel::transform(unitIn, [&](keel::f64 x) {
            const keel::f64 mean = keel::max(x * scale, 0.0);
            return keel::as<keel::f64>(keel::random::poisson_u64(rng, mean)) / scale;
        }, unitOut.as_mut_ref());
        stem::image::scale_clamp_f64(unitOut.as_ref(), 1.0, 0.0, 0.0, 1.0, unitOut.as_mut_ref());
    } else if (mode == "localvar") {
        keel::Array<keel::f64> stdNorm(N, scratch.allocator());
        rng.fillNormal(stdNorm.as_mut_ref(), 1.0);
        stem::image::imnoise_localvar_unit(
            unitIn, p1.viewDouble(scratch), stdNorm.as_ref(), unitOut.as_mut_ref());
    } else {
        throw Error(keel::format("imnoise: unknown mode '{}'", mode),
                    0, 0, "imnoise", "", "numkit:imnoise:mode");
    }
    return fromUnitDouble(Dims(H, W), unitOut.as_ref(), T, mr);
}

Value imgaussfiltCore(const Value &I, keel::f64 sigma, keel::i32 filterSize, keel::Allocator *mr)
{
    if (filterSize <= 0) {
        filterSize = 2 * keel::as<keel::i32>(keel::ceil(2.0 * sigma)) + 1;
        if (filterSize < 3) filterSize = 3;
    }
    if (filterSize % 2 == 0) filterSize += 1;

    if (I.dims().is3D() || sigma <= 0.0) {
        const keel::f64 p[3] = {keel::as<keel::f64>(filterSize),
                                keel::as<keel::f64>(filterSize), sigma};
        return detail::imfilter(I, detail::fspecial("gaussian", keel::ArrayRef<keel::f64>(p, 3u), mr),
                                detail::PadMode::Replicate, 0.0, false, false, mr);
    }

    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    const keel::usize N = H * W;
    if (N == 0u) return Value::matrix(H, W, I.type(), mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (I.type() == ValueType::DOUBLE) {
        Value out = Value::matrix(H, W, ValueType::DOUBLE, mr);
        (void)stem::image::gaussian_filter_2d(
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(I.doubleData(), N), H, W),
            sigma, filterSize, false,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), N), H, W),
            scratch.allocator());
        return out;
    }

    const keel::MatRef<keel::f64> srcRef = I.viewMatDouble(scratch);
    keel::Array<keel::f64> dstF(N, scratch.allocator());
    (void)stem::image::gaussian_filter_2d(
        srcRef, sigma, filterSize, false,
        keel::MutMatRef<keel::f64>(dstF.as_mut_ref(), H, W), scratch.allocator());
    return detail::fromDoubleBufferStdClass(Dims(H, W), dstF.as_ref(), I.type(), mr);
}

Value imsharpenCore(const Value &I, keel::f64 radius, keel::f64 amount, keel::f64 threshold,
                    keel::Allocator *mr)
{
    checkImsharpenArgs(I, threshold);
    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    const keel::usize N = H * W;
    if (N == 0u) return Value::matrix(H, W, I.type(), mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (I.type() == ValueType::DOUBLE && !I.isComplex()) {
        Value out = Value::matrix(H, W, ValueType::DOUBLE, mr);
        (void)stem::image::imsharpen_2d(
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(I.doubleData(), N), H, W), radius,
            amount, threshold,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), N), H, W),
            scratch.allocator());
        return out;
    }

    const keel::MatRef<keel::f64> srcRef = I.viewMatDouble(scratch);
    keel::Array<keel::f64> dstF(N, scratch.allocator());
    (void)stem::image::imsharpen_2d(
        srcRef, radius, amount, threshold,
        keel::MutMatRef<keel::f64>(dstF.as_mut_ref(), H, W), scratch.allocator());
    return detail::fromDoubleBufferStdClass(Dims(H, W), dstF.as_ref(), I.type(), mr);
}

Value medfilt2Core(const Value &I, keel::i32 rows, keel::i32 cols, keel::Allocator *mr)
{
    checkMedfilt2Args(I);
    if (I.type() == ValueType::LOGICAL)
        return internal::castResultToClass(
            medfilt2Core(internal::coerceToDoubleImage(I, mr), rows, cols, mr),
            ValueType::LOGICAL, mr);

    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    const keel::usize N = H * W;
    if (N == 0u) return Value::matrix(H, W, I.type(), mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (I.type() == ValueType::UINT8) {
        Value out = Value::matrix(H, W, ValueType::UINT8, mr);
        (void)stem::image::medfilt2(
            keel::MatRef<keel::u8>(I.asArrayRef<keel::u8>(), H, W), rows, cols,
            keel::MutMatRef<keel::u8>(out.asMutArrayRef<keel::u8>(), H, W),
            scratch.allocator());
        return out;
    }
    if (I.type() == ValueType::DOUBLE) {
        Value out = Value::matrix(H, W, ValueType::DOUBLE, mr);
        (void)stem::image::medfilt2(
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(I.doubleData(), N), H, W), rows, cols,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), N), H, W),
            scratch.allocator());
        return out;
    }

    const keel::MatRef<keel::f64> srcF = I.viewMatDouble(scratch);
    keel::Array<keel::f64> dstF(N, scratch.allocator());
    (void)stem::image::medfilt2(
        srcF, rows, cols,
        keel::MutMatRef<keel::f64>(dstF.as_mut_ref(), H, W),
        scratch.allocator());
    return detail::fromDoubleBufferStdClass(Dims(H, W), dstF.as_ref(), I.type(), mr);
}

Value medfilt3Core(const Value &V, keel::i32 M, keel::i32 N, keel::i32 P, keel::Allocator *mr)
{
    checkMedfilt3Args(V, M, N, P);
    if (V.type() == ValueType::LOGICAL)
        return internal::castResultToClass(
            medfilt3Core(internal::coerceToDoubleImage(V, mr), M, N, P, mr),
            ValueType::LOGICAL, mr);

    const ValueType cls = V.type();
    const keel::usize H = V.dims().rows();
    const keel::usize W = V.dims().cols();
    const keel::usize D = V.dims().is3D() ? V.dims().pages() : 1u;
    const keel::usize total = H * W * D;
    const Dims dimsOut = (D > 1u) ? Dims(H, W, D) : Dims(H, W);
    if (total == 0u) return Value::forDims(dimsOut, cls, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto srcF = V.viewDouble(scratch);

    if (cls == ValueType::DOUBLE) {
        Value out = Value::forDims(dimsOut, ValueType::DOUBLE, mr);
        (void)stem::image::medfilt3(
            keel::VolRef<keel::f64>(srcF, H, W, D), M, N, P,
            keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), total), H, W, D),
            scratch.allocator());
        return out;
    }

    keel::Array<keel::f64> dstF(total, scratch.allocator());
    (void)stem::image::medfilt3(
        keel::VolRef<keel::f64>(srcF, H, W, D), M, N, P,
        keel::MutVolRef<keel::f64>(dstF.as_mut_ref(), H, W, D),
        scratch.allocator());
    return detail::fromDoubleBufferStdClass(dimsOut, dstF.as_ref(), cls, mr);
}

} // anonymous

namespace detail {

Value fromDoubleBufferStdClass(const Dims &dims, keel::ArrayRef<keel::f64> data,
                               ValueType target, keel::Allocator *mr)
{
    if (target != ValueType::DOUBLE && target != ValueType::SINGLE &&
        target != ValueType::LOGICAL && !internal::isStdImageIntClass(target))
        throw Error("imfilter: unsupported class", 0, 0, "imfilter", "",
                    "numkit:imfilter:badtype");
    return Value::fromBuffer(dims, data, target, mr);
}

Value fromDoubleBufferWideClass(const Dims &dims, keel::ArrayRef<keel::f64> data,
                                ValueType target, keel::Allocator *mr)
{
    if (target == ValueType::LOGICAL) {
        Value out = Value::forDims(dims, ValueType::LOGICAL, mr);
        if (!data.empty())
            stem::image::threshold_ge_u8(
                data, 0.5, keel::MutArrayRef<keel::u8>(out.logicalDataMut(), dims.numel()));
        return out;
    }
    if (target == ValueType::DOUBLE || target == ValueType::SINGLE ||
        target == ValueType::UINT8 || target == ValueType::UINT16 ||
        target == ValueType::UINT32 || target == ValueType::INT8 ||
        target == ValueType::INT16 || target == ValueType::INT32)
        return Value::fromBuffer(dims, data, target, mr);
    return Value::fromBuffer(dims, data, ValueType::DOUBLE, mr);
}

Value padarray(const Value &x, keel::ArrayRef<keel::i32> padsize, PadMode mode,
               keel::f64 padValue, keel::StringRef direction, keel::Allocator *mr)
{
    checkPadarrayArgs(x);
    const auto &d = x.dims();
    const keel::usize H = d.rows();
    const keel::usize W = d.cols();
    const keel::usize P = d.is3D() ? d.pages() : 1u;

    const keel::i32 padR = padsize.size() >= 1u ? padsize[0] : 0;
    const keel::i32 padC = padsize.size() >= 2u ? padsize[1] : 0;
    const keel::i32 padP = padsize.size() >= 3u ? padsize[2] : 0;

    const bool pre  = (direction == "pre");
    const bool post = (direction == "post");
    const bool both = !pre && !post;

    const keel::i32 prR = both ? padR : (pre ? padR : 0);
    const keel::i32 poR = both ? padR : (post ? padR : 0);
    const keel::i32 prC = both ? padC : (pre ? padC : 0);
    const keel::i32 poC = both ? padC : (post ? padC : 0);
    const keel::i32 prP = both ? padP : (pre ? padP : 0);
    const keel::i32 poP = both ? padP : (post ? padP : 0);

    const keel::usize H2 = H + keel::as<keel::usize>(prR + poR);
    const keel::usize W2 = W + keel::as<keel::usize>(prC + poC);
    const keel::usize P2 = P + keel::as<keel::usize>(prP + poP);
    const Dims dimsOut = (P2 == 1u) ? Dims(H2, W2) : Dims(H2, W2, P2);

    if (H2 == 0u || W2 == 0u || P2 == 0u)
        return Value::forDims(dimsOut, x.type(), mr);

    const keel::usize nIn = H * W * P;
    const keel::usize nOut = H2 * W2 * P2;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (nIn == 0u) {
        if (mode == PadMode::Constant && padValue != 0.0) {
            if (x.type() == ValueType::DOUBLE) {
                Value out = Value::forDims(dimsOut, ValueType::DOUBLE, mr);
                keel::fill(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), nOut), padValue);
                return out;
            }
            keel::Array<keel::f64> fillF(nOut, padValue, scratch.allocator());
            return fromDoubleBufferStdClass(dimsOut, fillF.as_ref(), x.type(), mr);
        }
        return Value::forDims(dimsOut, x.type(), mr);
    }

    const auto srcF = x.viewDouble(scratch);
    if (x.type() == ValueType::DOUBLE) {
        Value out = Value::forDims(dimsOut, ValueType::DOUBLE, mr);
        (void)stem::image::padarray(
            keel::VolRef<keel::f64>(srcF, H, W, P),
            prR, poR, prC, poC, prP, poP,
            toStemPad(mode), padValue,
            keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), nOut), H2, W2, P2));
        return out;
    }

    keel::Array<keel::f64> dstF(nOut, scratch.allocator());
    (void)stem::image::padarray(
        keel::VolRef<keel::f64>(srcF, H, W, P),
        prR, poR, prC, poC, prP, poP,
        toStemPad(mode), padValue,
        keel::MutVolRef<keel::f64>(dstF.as_mut_ref(), H2, W2, P2));
    return fromDoubleBufferStdClass(dimsOut, dstF.as_ref(), x.type(), mr);
}

Value fspecial(keel::StringRef type, keel::ArrayRef<keel::f64> params, keel::Allocator *mr)
{
    checkFspecialArgs(type);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Result<stem::image::Kernel2D> kr = keel::ErrorCode::InvalidArgument;

    if (type == "average") {
        const keel::i32 rows = params.size() >= 1u ? keel::as<keel::i32>(params[0]) : 3;
        const keel::i32 cols = params.size() >= 2u ? keel::as<keel::i32>(params[1]) : rows;
        kr = stem::image::fspecial_average(rows, cols, scratch.allocator());
    } else if (type == "gaussian") {
        const keel::i32 rows = params.size() >= 1u ? keel::as<keel::i32>(params[0]) : 3;
        const keel::i32 cols = params.size() >= 2u ? keel::as<keel::i32>(params[1]) : rows;
        const keel::f64 sigma = params.size() >= 3u ? params[2] : 0.5;
        if (sigma <= 0.0)
            throw Error("fspecial: sigma must be positive",
                        0, 0, "fspecial", "", "numkit:fspecial:sigma");
        kr = stem::image::fspecial_gaussian(rows, cols, sigma, scratch.allocator());
    } else if (type == "laplacian") {
        const keel::f64 alpha = params.size() >= 1u ? params[0] : 0.2;
        kr = stem::image::fspecial_laplacian(alpha, scratch.allocator());
    } else if (type == "log") {
        const keel::i32 rows = params.size() >= 1u ? keel::as<keel::i32>(params[0]) : 5;
        const keel::i32 cols = params.size() >= 2u ? keel::as<keel::i32>(params[1]) : rows;
        const keel::f64 sigma = params.size() >= 3u ? params[2] : 0.5;
        kr = stem::image::fspecial_log(rows, cols, sigma, scratch.allocator());
    } else if (type == "sobel") {
        kr = stem::image::fspecial_sobel(scratch.allocator());
    } else if (type == "prewitt") {
        kr = stem::image::fspecial_prewitt(scratch.allocator());
    } else if (type == "disk") {
        const keel::f64 radius = params.size() >= 1u ? params[0] : 5.0;
        if (radius <= 0.0)
            throw Error("fspecial: radius must be positive",
                        0, 0, "fspecial", "", "numkit:fspecial:radius");
        kr = stem::image::fspecial_disk(radius, scratch.allocator());
    } else if (type == "unsharp") {
        const keel::f64 alpha = params.size() >= 1u ? params[0] : 0.2;
        if (!(alpha >= 0.0 && alpha <= 1.0))
            throw Error("fspecial: unsharp alpha must be in [0, 1]",
                        0, 0, "fspecial", "", "numkit:fspecial:alpha");
        kr = stem::image::fspecial_unsharp(alpha, scratch.allocator());
    } else if (type == "motion") {
        const keel::f64 len   = params.size() >= 1u ? params[0] : 9.0;
        const keel::f64 theta = params.size() >= 2u ? params[1] : 0.0;
        kr = stem::image::fspecial_motion(len, theta, scratch.allocator());
    }
    if (!kr.is_ok()) return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    return matDouble(kr->data.as_ref(), kr->rows, kr->cols, mr);
}

Value imfilter(const Value &I, const Value &h, PadMode boundary, keel::f64 padValue, bool full,
               bool flipKernel, keel::Allocator *mr)
{
    checkImfilterArgs(I, h);
    if (I.isComplex() || h.isComplex()) {
        auto extractParts = [&](const Value &V, Value &reOut, Value &imOut) {
            const auto &d = V.dims();
            const keel::usize n = V.numel();
            reOut = Value::matrix(d.rows(), d.cols(), ValueType::DOUBLE, mr);
            imOut = Value::matrix(d.rows(), d.cols(), ValueType::DOUBLE, mr);
            if (n == 0u) return;
            if (V.isComplex()) {
                const auto src = V.asArrayRef<keel::c64>();
                stem::image::complex_extract_real(src, reOut.asMutArrayRef<keel::f64>());
                stem::image::complex_extract_imag(src, imOut.asMutArrayRef<keel::f64>());
            } else {
                keel::ArenaTemp scratch = keel::get_scratch(mr);
                const auto vd = V.viewDouble(scratch);
                keel::copy_n(vd.data(), n, reOut.doubleDataMut());
            }
        };
        Value Ir, Ii, hr, hi;
        extractParts(I, Ir, Ii);
        extractParts(h, hr, hi);
        Value rr = imfilter(Ir, hr, boundary, padValue, full, flipKernel, mr);
        const keel::usize outH = rr.dims().rows();
        const keel::usize outW = rr.dims().cols();
        Value ri = h.isComplex() ? imfilter(Ir, hi, boundary, padValue, full, flipKernel, mr)
                                 : Value::matrix(outH, outW, ValueType::DOUBLE, mr);
        Value ir = I.isComplex() ? imfilter(Ii, hr, boundary, 0.0, full, flipKernel, mr)
                                 : Value::matrix(outH, outW, ValueType::DOUBLE, mr);
        Value ii = (I.isComplex() && h.isComplex())
            ? imfilter(Ii, hi, boundary, 0.0, full, flipKernel, mr)
            : Value::matrix(outH, outW, ValueType::DOUBLE, mr);
        Value out = Value::matrix(outH, outW, ValueType::COMPLEX, mr);
        if (outH * outW > 0u) {
            stem::image::complex_combine_conv(
                rr.asArrayRef<keel::f64>(), ri.asArrayRef<keel::f64>(),
                ir.asArrayRef<keel::f64>(), ii.asArrayRef<keel::f64>(),
                out.asMutArrayRef<keel::c64>());
        }
        return out;
    }
    if (I.type() == ValueType::LOGICAL)
        return internal::castResultToClass(
            imfilter(internal::coerceToDoubleImage(I, mr), h, boundary,
                     padValue, full, flipKernel, mr),
            ValueType::LOGICAL, mr);

    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    const keel::usize kH = h.dims().rows();
    const keel::usize kW = h.dims().cols();
    const keel::usize outH = full ? (H + kH - 1u) : H;
    const keel::usize outW = full ? (W + kW - 1u) : W;

    if (outH == 0u || outW == 0u || H == 0u || W == 0u || kH == 0u || kW == 0u)
        return Value::matrix(outH, outW, I.type(), mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::MatRef<keel::f64> kref = h.viewMatDouble(scratch);

    stem::image::ImfilterOptions opts{};
    opts.boundary = toStemPad(boundary);
    opts.pad_value = padValue;
    opts.full = full;
    opts.flip_kernel = flipKernel;

    if (I.type() == ValueType::DOUBLE) {
        Value out = Value::matrix(outH, outW, ValueType::DOUBLE, mr);
        (void)stem::image::imfilter_2d(
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(I.doubleData(), H * W), H, W),
            kref, opts,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), outH * outW), outH, outW));
        return out;
    }

    const keel::MatRef<keel::f64> srcRef = I.viewMatDouble(scratch);
    keel::Array<keel::f64> dstF(outH * outW, scratch.allocator());
    (void)stem::image::imfilter_2d(
        srcRef, kref, opts,
        keel::MutMatRef<keel::f64>(dstF.as_mut_ref(), outH, outW));
    return fromDoubleBufferStdClass(Dims(outH, outW), dstF.as_ref(), I.type(), mr);
}

} // namespace detail

Value padarray(const Value &A, const Value &padsize, const Value &methodOrPadval,
               const Value &direction, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto pv = padsize.viewDouble(scratch);
    keel::Array<keel::i32> ps(pv.size(), 0, scratch.allocator());
    keel::transform(pv, [](keel::f64 d) { return keel::as<keel::i32>(d); }, ps.as_mut_ref());

    detail::PadMode mode = detail::PadMode::Constant;
    keel::f64 padValue = 0.0;
    keel::String dirStr = keel::String::from("both", scratch.allocator());

    auto applyOpt = [&](const Value &a) {
        if (a.isUnset()) return;
        if (a.isText()) {
            keel::String s = a.toString();
            if (s == "pre" || s == "post" || s == "both")
                dirStr = keel::move(s);
            else
                mode = parsePadMode(a, padValue);
        } else {
            padValue = a.toScalar();
            mode = detail::PadMode::Constant;
        }
    };
    applyOpt(methodOrPadval);
    applyOpt(direction);

    return detail::padarray(A, ps.as_ref(), mode, padValue, dirStr.as_ref(), mr);
}

Value fspecial(const Value &type, const Value &p2, const Value &p3, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::String typeStr = keel::String::from("gaussian", scratch.allocator());
    if (!type.isUnset() && type.isText())
        typeStr = type.toString();

    keel::Array<keel::f64> params(scratch.allocator());
    if (typeStr == "motion") {
        if (!p2.isUnset() && !p2.isEmpty()) {
            if (!p2.isNumeric())
                throw Error("fspecial: motion length must be numeric",
                            0, 0, "fspecial", "", "numkit:fspecial:type");
            params.push_back(p2.viewDouble(scratch)[0]);
        }
        if (!p3.isUnset() && !p3.isEmpty()) {
            if (!p3.isNumeric())
                throw Error("fspecial: motion angle must be numeric",
                            0, 0, "fspecial", "", "numkit:fspecial:type");
            params.push_back(p3.viewDouble(scratch)[0]);
        }
    } else {
        if (!p2.isUnset() && !p2.isEmpty()) {
            if (!p2.isNumeric())
                throw Error("fspecial: filter parameter must be numeric",
                            0, 0, "fspecial", "", "numkit:fspecial:type");
            if (p2.numel() == 1u) {
                const keel::f64 sv = p2.toScalar();
                params.push_back(sv);
                params.push_back(sv);
            } else {
                keel::for_each(p2.viewDouble(scratch), [&](keel::f64 val) {
                    params.push_back(val);
                });
            }
        }
        if (!p3.isUnset() && p3.numel() == 1u)
            params.push_back(p3.toScalar());
    }

    return detail::fspecial(typeStr.as_ref(), params.as_ref(), mr);
}

Value imfilter(const Value &A, const Value &h, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 5u, "imfilter");
    detail::PadMode boundary = detail::PadMode::Constant;
    keel::f64 padValue = 0.0;
    bool full = false;
    bool flipKernel = false;

    keel::for_each(opts, [&](const Value &a) {
        if (a.isText()) {
            keel::String s = a.toString();
            s.to_ascii_lower_in_place();
            const keel::StringRef sr = s.as_ref();
            if      (sr.starts_with("rep"))  boundary = detail::PadMode::Replicate;
            else if (sr.starts_with("sym"))  boundary = detail::PadMode::Symmetric;
            else if (sr.starts_with("circ")) boundary = detail::PadMode::Circular;
            else if (sr.starts_with("full")) full = true;
            else if (sr.starts_with("same")) full = false;
            else if (sr.starts_with("conv")) flipKernel = true;
            else if (sr.starts_with("corr")) flipKernel = false;
        } else {
            padValue = a.toScalar();
            boundary = detail::PadMode::Constant;
        }
    });

    return detail::imfilter(A, h, boundary, padValue, full, flipKernel, mr);
}

Value imgaussfilt(const Value &A, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::f64 sigma = (!opts.empty() && !opts[0].isEmpty() && !opts[0].isText())
        ? opts[0].toScalar() : 0.5;
    const keel::usize nvStart = (!opts.empty() && !opts[0].isText()) ? 1u : 0u;
    keel::i32 fs = 0;
    bool foundFs = false;
    if (opts.size() > nvStart) {
        const auto tail = opts.slice(nvStart);
        keel::Array<keel::usize> idx(tail.size() > 0u ? tail.size() - 1u : 0u);
        keel::iota(idx.as_mut_ref(), keel::usize{0u});
        keel::for_each(idx.as_ref(), [&](keel::usize i) {
            if (!foundFs && tail[i].isText() && tail[i].toString() == "FilterSize") {
                fs = keel::as<keel::i32>(tail[i + 1u].toScalar());
                foundFs = true;
            }
        });
    }
    return imgaussfiltCore(A, sigma, fs, mr);
}

Value imboxfilt(const Value &A, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    checkImboxfiltArgs(A);
    keel::i32 filterSize = (!opts.empty() && !opts[0].isEmpty())
        ? keel::as<keel::i32>(opts[0].toScalar()) : 3;
    if (filterSize <= 0) filterSize = 3;
    if (filterSize % 2 == 0) filterSize += 1;
    if (A.dims().is3D()) {
        const keel::f64 p[2] = {keel::as<keel::f64>(filterSize),
                                keel::as<keel::f64>(filterSize)};
        return detail::imfilter(A, detail::fspecial("average", keel::ArrayRef<keel::f64>(p, 2u), mr),
                                detail::PadMode::Replicate, 0.0, false, false, mr);
    }

    const keel::usize H = A.dims().rows();
    const keel::usize W = A.dims().cols();
    const keel::usize N = H * W;
    if (N == 0u) return Value::matrix(H, W, A.type(), mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (A.type() == ValueType::UINT8) {
        Value out = Value::matrix(H, W, ValueType::UINT8, mr);
        (void)stem::image::box_filter_2d_replicate(
            keel::MatRef<keel::u8>(A.asArrayRef<keel::u8>(), H, W), filterSize,
            keel::MutMatRef<keel::u8>(out.asMutArrayRef<keel::u8>(), H, W),
            scratch.allocator());
        return out;
    }
    if (A.type() == ValueType::DOUBLE) {
        Value out = Value::matrix(H, W, ValueType::DOUBLE, mr);
        (void)stem::image::box_filter_2d_replicate(
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(A.doubleData(), N), H, W), filterSize,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), N), H, W),
            scratch.allocator());
        return out;
    }

    const keel::MatRef<keel::f64> srcRef = A.viewMatDouble(scratch);
    keel::Array<keel::f64> dstF(N, scratch.allocator());
    (void)stem::image::box_filter_2d_replicate(
        srcRef, filterSize,
        keel::MutMatRef<keel::f64>(dstF.as_mut_ref(), H, W), scratch.allocator());
    return detail::fromDoubleBufferStdClass(Dims(H, W), dstF.as_ref(), A.type(), mr);
}

Value integralBoxFilter(const Value &intA, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::i32 fH = 3, fW = 3;
    keel::usize nvStart = 0u;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!opts.empty() && !opts[0].isEmpty() && !opts[0].isText()) {
        const Value &fsArg = opts[0];
        if (!fsArg.isNumeric())
            throw Error("integralBoxFilter: filterSize must be a numeric scalar or 2-element vector",
                        0, 0, "integralBoxFilter", "", "numkit:integralBoxFilter:badSize");
        if (fsArg.numel() == 1u) {
            fH = fW = argcheck::expectedPositiveInteger(
                argcheck::expectedReal(fsArg, 2, "window", "integralBoxFilter"),
                2, "window", "integralBoxFilter");
        } else if (fsArg.numel() == 2u) {
            const auto fv = fsArg.viewDouble(scratch);
            fH = keel::as<keel::i32>(fv[0]);
            fW = keel::as<keel::i32>(fv[1]);
        } else {
            throw Error("integralBoxFilter: filterSize must be a scalar or 2-element vector",
                        0, 0, "integralBoxFilter", "", "numkit:integralBoxFilter:badSize");
        }
        nvStart = 1u;
    }

    keel::f64 normFactor = 1.0 / (keel::as<keel::f64>(fH) * keel::as<keel::f64>(fW));
    if (opts.size() > nvStart) {
        argcheck::ArgParser ap(opts.slice(nvStart), "integralBoxFilter",
                               keel::as<keel::i32>(2u + nvStart));
        ap.forEachRawNvPair([&](keel::StringRef key, const Value &val) {
            if (key.equals_ignore_ascii_case("normalizationfactor"))
                normFactor = val.toScalar();
            else
                throw Error(keel::format("integralBoxFilter: unknown name-value key '{}'", key),
                            0, 0, "integralBoxFilter", "", "numkit:integralBoxFilter:badNVKey");
        }, "badNVName", "badNVName");
    }

    checkIntegralBoxFilterArgs(intA, fH, fW);
    const auto &d = intA.dims();
    const keel::usize H1 = d.rows();
    const keel::usize W1 = d.cols();
    const keel::usize C = (d.ndim() == 3) ? d.pages() : 1u;
    const keel::usize outH = (H1 - 1u) - keel::as<keel::usize>(fH) + 1u;
    const keel::usize outW = (W1 - 1u) - keel::as<keel::usize>(fW) + 1u;

    Value out = (C == 1u) ? Value::matrix(outH, outW, ValueType::DOUBLE, mr)
                          : Value::matrix3d(outH, outW, C, ValueType::DOUBLE, mr);
    if (outH == 0u || outW == 0u || C == 0u) return out;

    const auto sat = intA.viewDouble(scratch);
    (void)stem::image::integral_box_filter_2d(
        keel::VolRef<keel::f64>(sat, H1, W1, C), fH, fW, normFactor,
        keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), outH * outW * C),
                                   outH, outW, C));
    return out;
}

Value integralBoxFilter3(const Value &intV, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::i32 fH = 3, fW = 3, fP = 3;
    keel::usize nvStart = 0u;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!opts.empty() && !opts[0].isEmpty() && !opts[0].isText()) {
        const Value &fsArg = opts[0];
        if (!fsArg.isNumeric())
            throw Error("integralBoxFilter3: filterSize must be a numeric scalar or 3-element vector",
                        0, 0, "integralBoxFilter3", "", "numkit:integralBoxFilter3:badSize");
        if (fsArg.numel() == 1u) {
            fH = fW = fP = argcheck::expectedPositiveInteger(
                argcheck::expectedReal(fsArg, 2, "window", "integralBoxFilter3"),
                2, "window", "integralBoxFilter3");
        } else if (fsArg.numel() == 3u) {
            const auto fv = fsArg.viewDouble(scratch);
            fH = keel::as<keel::i32>(fv[0]);
            fW = keel::as<keel::i32>(fv[1]);
            fP = keel::as<keel::i32>(fv[2]);
        } else {
            throw Error("integralBoxFilter3: filterSize must be a scalar or 3-element vector",
                        0, 0, "integralBoxFilter3", "", "numkit:integralBoxFilter3:badSize");
        }
        nvStart = 1u;
    }

    keel::f64 normFactor = 1.0 / (keel::as<keel::f64>(fH) * keel::as<keel::f64>(fW)
                                * keel::as<keel::f64>(fP));
    if (opts.size() > nvStart) {
        argcheck::ArgParser ap(opts.slice(nvStart), "integralBoxFilter3",
                               keel::as<keel::i32>(2u + nvStart));
        ap.forEachRawNvPair([&](keel::StringRef key, const Value &val) {
            if (key.equals_ignore_ascii_case("normalizationfactor"))
                normFactor = val.toScalar();
            else
                throw Error("integralBoxFilter3: unknown name-value key",
                            0, 0, "integralBoxFilter3", "", "numkit:integralBoxFilter3:badNVKey");
        }, "badNVName", "badNVName");
    }

    checkIntegralBoxFilter3Args(intV, fH, fW, fP);
    const auto &d = intV.dims();
    const keel::usize H1 = d.rows();
    const keel::usize W1 = d.cols();
    const keel::usize D1 = d.is3D() ? d.pages() : 1u;
    const keel::usize outH = (H1 - 1u) - keel::as<keel::usize>(fH) + 1u;
    const keel::usize outW = (W1 - 1u) - keel::as<keel::usize>(fW) + 1u;
    const keel::usize outD = (D1 - 1u) - keel::as<keel::usize>(fP) + 1u;

    Value out = (outD > 1u) ? Value::matrix3d(outH, outW, outD, ValueType::DOUBLE, mr)
                            : Value::matrix(outH, outW, ValueType::DOUBLE, mr);
    if (outH == 0u || outW == 0u || outD == 0u) return out;

    const auto sat = intV.viewDouble(scratch);
    (void)stem::image::integral_box_filter_3d(
        keel::VolRef<keel::f64>(sat, H1, W1, D1), fH, fW, fP, normFactor,
        keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), outH * outW * outD),
                                   outH, outW, outD));
    return out;
}

Value imboxfilt3(const Value &V, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::i32 fH = 3, fW = 3, fP = 3;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!opts.empty() && !opts[0].isEmpty()) {
        const Value &v = opts[0];
        if (!v.isNumeric())
            throw Error("imboxfilt3: filter size must be a numeric scalar or 3-element vector",
                        0, 0, "imboxfilt3", "", "numkit:imboxfilt3:badSize");
        if (v.numel() == 1u) {
            fH = fW = fP = keel::as<keel::i32>(v.toScalar());
        } else if (v.numel() >= 3u) {
            const auto vv = v.viewDouble(scratch);
            fH = keel::as<keel::i32>(vv[0]);
            fW = keel::as<keel::i32>(vv[1]);
            fP = keel::as<keel::i32>(vv[2]);
        } else {
            throw Error("imboxfilt3: filter size must be a numeric scalar or 3-element vector",
                        0, 0, "imboxfilt3", "", "numkit:imboxfilt3:badSize");
        }
    }

    internal::requireImageClass(V, "imboxfilt3", "A", 1, internal::ImgClasses::FloatInt);
    const ValueType cls = V.type();
    const keel::usize H = V.dims().rows();
    const keel::usize W = V.dims().cols();
    const keel::usize P = V.dims().is3D() ? V.dims().pages() : 1u;
    const keel::usize total = H * W * P;
    const Dims dimsOut = (P > 1u) ? Dims(H, W, P) : Dims(H, W);
    if (total == 0u) return Value::forDims(dimsOut, cls, mr);

    const auto srcF = V.viewDouble(scratch);
    if (cls == ValueType::DOUBLE) {
        Value out = Value::forDims(dimsOut, ValueType::DOUBLE, mr);
        (void)stem::image::imboxfilt3(
            keel::VolRef<keel::f64>(srcF, H, W, P), fH, fW, fP,
            keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), total), H, W, P),
            scratch.allocator());
        return out;
    }

    keel::Array<keel::f64> dstF(total, scratch.allocator());
    (void)stem::image::imboxfilt3(
        keel::VolRef<keel::f64>(srcF, H, W, P), fH, fW, fP,
        keel::MutVolRef<keel::f64>(dstF.as_mut_ref(), H, W, P),
        scratch.allocator());
    return detail::fromDoubleBufferStdClass(dimsOut, dstF.as_ref(), cls, mr);
}

Value convmtx2(const Value &h, const Value &mOrSz, const Value &nVal, keel::Allocator *mr)
{
    keel::i32 m = 0, n = 0;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!nVal.isUnset()) {
        m = argcheck::expectedPositiveInteger(
            argcheck::expectedReal(mOrSz, 2, "m", "convmtx2"), 2, "m", "convmtx2");
        n = argcheck::expectedPositiveInteger(
            argcheck::expectedReal(nVal, 3, "n", "convmtx2"), 3, "n", "convmtx2");
    } else {
        if (!mOrSz.isNumeric() || mOrSz.numel() != 2u)
            throw Error("convmtx2: 2nd arg must be a 2-element numeric vector or pair (m, n)",
                        0, 0, "convmtx2", "", "numkit:convmtx2:size");
        const auto vv = mOrSz.viewDouble(scratch);
        m = keel::as<keel::i32>(vv[0]);
        n = keel::as<keel::i32>(vv[1]);
    }

    checkConvmtx2Args(h, m, n);
    const keel::usize M = h.dims().rows();
    const keel::usize N = h.dims().cols();
    const keel::usize mu = keel::as<keel::usize>(m);
    const keel::usize nu = keel::as<keel::usize>(n);
    const keel::usize P = (mu + M - 1u) * (nu + N - 1u);
    const keel::usize Q = mu * nu;

    Value T = Value::matrix(P, Q, ValueType::DOUBLE, mr);
    if (P == 0u || Q == 0u || M == 0u || N == 0u) return T;

    const keel::MatRef<keel::f64> hF = h.viewMatDouble(scratch);
    (void)stem::image::convmtx2(
        hF, mu, nu,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(T.doubleDataMut(), P * Q), P, Q));
    return T;
}

void freqz2(const Value &h, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs,
            keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 4u, "freqz2");
    keel::usize M = 64u, N = 64u;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!opts.empty() && !opts[0].isEmpty()) {
        const Value &v = opts[0];
        if (!v.isNumeric())
            throw Error("freqz2: size argument must be numeric",
                        0, 0, "freqz2", "", "numkit:freqz2:badSize");
        if (v.numel() == 1u) {
            M = N = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
                argcheck::expectedReal(v, 2, "n", "freqz2"), 2, "n", "freqz2"));
        } else if (v.numel() >= 2u) {
            const auto vv = v.viewDouble(scratch);
            M = keel::as<keel::usize>(vv[0]);
            N = keel::as<keel::usize>(vv[1]);
        }
    }
    if (opts.size() >= 2u && !opts[1].isEmpty()) {
        N = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
            argcheck::expectedReal(opts[1], 3, "n", "freqz2"), 3, "n", "freqz2"));
    }

    if (h.dims().is3D())
        throw Error("freqz2: kernel must be 2-D", 0, 0, "freqz2", "", "numkit:freqz2:dims");
    if (M == 0u) M = 64u;
    if (N == 0u) N = 64u;

    Value f1V = Value::matrix(M, 1u, ValueType::DOUBLE, mr);
    Value f2V = Value::matrix(N, 1u, ValueType::DOUBLE, mr);
    Value HV  = Value::matrix(M, N, ValueType::COMPLEX, mr);

    const keel::MatRef<keel::f64> hF = h.viewMatDouble(scratch);
    (void)stem::image::freqz2_2d(
        hF,
        keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(HV.complexDataMut(), M * N), M, N),
        keel::MutArrayRef<keel::f64>(f1V.doubleDataMut(), M),
        keel::MutArrayRef<keel::f64>(f2V.doubleDataMut(), N),
        scratch.allocator());

    if (!outs.empty()) outs[0] = keel::move(HV);
    if (outs.size() > 1u) outs[1] = keel::move(f1V);
    if (outs.size() > 2u) outs[2] = keel::move(f2V);
}

Value imgaussfilt3(const Value &V, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::f64 sigH = 0.5, sigW = 0.5, sigP = 0.5;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!opts.empty() && !opts[0].isEmpty()) {
        const Value &v = opts[0];
        if (!v.isNumeric())
            throw Error("imgaussfilt3: sigma must be a numeric scalar or 3-element vector",
                        0, 0, "imgaussfilt3", "", "numkit:imgaussfilt3:badSigma");
        if (v.numel() == 1u) {
            sigH = sigW = sigP = v.toScalar();
        } else if (v.numel() >= 3u) {
            const auto vv = v.viewDouble(scratch);
            sigH = vv[0];
            sigW = vv[1];
            sigP = vv[2];
        } else {
            throw Error("imgaussfilt3: sigma must be a numeric scalar or 3-element vector",
                        0, 0, "imgaussfilt3", "", "numkit:imgaussfilt3:badSigma");
        }
    }

    internal::requireImageClass(V, "imgaussfilt3", "A", 1, internal::ImgClasses::FloatInt);
    const ValueType cls = V.type();
    const keel::usize H = V.dims().rows();
    const keel::usize W = V.dims().cols();
    const keel::usize P = V.dims().is3D() ? V.dims().pages() : 1u;
    const keel::usize total = H * W * P;
    const Dims dimsOut = (P > 1u) ? Dims(H, W, P) : Dims(H, W);
    if (total == 0u) return Value::forDims(dimsOut, cls, mr);

    const auto srcF = V.viewDouble(scratch);
    if (cls == ValueType::DOUBLE) {
        Value out = Value::forDims(dimsOut, ValueType::DOUBLE, mr);
        (void)stem::image::imgaussfilt3(
            keel::VolRef<keel::f64>(srcF, H, W, P), sigH, sigW, sigP,
            keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), total), H, W, P),
            scratch.allocator());
        return out;
    }

    keel::Array<keel::f64> dstF(total, scratch.allocator());
    (void)stem::image::imgaussfilt3(
        keel::VolRef<keel::f64>(srcF, H, W, P), sigH, sigW, sigP,
        keel::MutVolRef<keel::f64>(dstF.as_mut_ref(), H, W, P),
        scratch.allocator());
    return detail::fromDoubleBufferStdClass(dimsOut, dstF.as_ref(), cls, mr);
}

Value medfilt3(const Value &V, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::i32 M = 3, N = 3, P = 3;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!opts.empty() && !opts[0].isEmpty()) {
        const Value &v = opts[0];
        if (!v.isNumeric())
            throw Error("medfilt3: filter size must be a numeric scalar or 3-element vector",
                        0, 0, "medfilt3", "", "numkit:medfilt3:badSize");
        if (v.numel() == 1u) {
            M = N = P = argcheck::expectedPositiveInteger(
                argcheck::expectedReal(v, 2, "window", "medfilt3"), 2, "window", "medfilt3");
        } else if (v.numel() >= 3u) {
            const auto vv = v.viewDouble(scratch);
            M = keel::as<keel::i32>(vv[0]);
            N = keel::as<keel::i32>(vv[1]);
            P = keel::as<keel::i32>(vv[2]);
        } else {
            throw Error("medfilt3: filter size must be a numeric scalar or 3-element vector",
                        0, 0, "medfilt3", "", "numkit:medfilt3:badSize");
        }
    }
    return medfilt3Core(V, M, N, P, mr);
}

Value medfilt2(const Value &A, const Value &mn, const Value & /*padopt*/, keel::Allocator *mr)
{
    keel::i32 rows = 3, cols = 3;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!mn.isUnset() && !mn.isEmpty()) {
        if (!mn.isNumeric())
            throw Error("medfilt2: neighborhood size must be numeric",
                        0, 0, "medfilt2", "", "numkit:medfilt2:badSize");
        if (mn.numel() == 1u) {
            rows = cols = keel::as<keel::i32>(mn.toScalar());
        } else if (mn.numel() >= 2u) {
            const auto vv = mn.viewDouble(scratch);
            rows = keel::as<keel::i32>(vv[0]);
            cols = keel::as<keel::i32>(vv[1]);
        }
    }
    return medfilt2Core(A, rows, cols, mr);
}

Value imsharpen(const Value &A, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 7u, "imsharpen");
    keel::f64 radius = 1.0, amount = 0.8, threshold = 0.0;
    keel::usize nvStart = 0u;
    if (opts.size() >= 1u && !opts[0].isText()) {
        radius = opts[0].toScalar();
        nvStart = 1u;
        if (opts.size() >= 2u && !opts[1].isText()) {
            amount = opts[1].toScalar();
            nvStart = 2u;
            if (opts.size() >= 3u && !opts[2].isText()) {
                threshold = opts[2].toScalar();
                nvStart = 3u;
            }
        }
    }
    if (opts.size() > nvStart) {
        argcheck::ArgParser ap(opts.slice(nvStart), "imsharpen",
                               keel::as<keel::i32>(2u + nvStart));
        ap.forEachRawNvPair([&](keel::StringRef nm, const Value &val) {
            const keel::f64 v = val.toScalar();
            if (nm.equals_ignore_ascii_case("radius"))         radius = v;
            else if (nm.equals_ignore_ascii_case("amount"))    amount = v;
            else if (nm.equals_ignore_ascii_case("threshold")) threshold = v;
            else
                throw Error(keel::format("imsharpen: unknown option '{}'", nm),
                            0, 0, "imsharpen", "", "numkit:imsharpen:opt");
        }, "syntax", "nv");
    }
    return imsharpenCore(A, radius, amount, threshold, mr);
}

Value imnoise(const Value &I, const Value &type, const Value &p1, const Value &p2,
              sys::RngContext *rng, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::String modeStr = keel::String::from("gaussian", scratch.allocator());
    if (!type.isUnset()) {
        if (!type.isText())
            throw Error("imnoise: mode must be a string",
                        0, 0, "imnoise", "", "numkit:imnoise:mode");
        modeStr = type.toString();
    }
    sys::RngContext localRng;
    sys::RngContext &activeRng = rng ? *rng : localRng;
    return imnoiseCore(activeRng, I, modeStr.as_ref(), p1, p2, mr);
}

Value imsmooth(const Value &I, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::String name = keel::String::from("Gaussian", scratch.allocator());
    keel::f64 sigma = 0.5;
    if (!opts.empty() && !opts[0].isEmpty()) {
        if (opts[0].isText()) {
            name = opts[0].toString();
            if (opts.size() >= 2u && !opts[1].isEmpty())
                sigma = opts[1].toScalar();
        } else if (opts[0].numel() == 1u) {
            sigma = opts[0].toScalar();
        }
    }

    checkImsmoothArgs(I, name.as_ref(), sigma);
    const ValueType cls = I.type();
    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    const keel::usize P = I.dims().is3D() ? I.dims().pages() : 1u;
    const keel::usize plane = H * W;
    const Dims dimsOut = (P > 1u) ? Dims(H, W, P) : Dims(H, W);

    if (plane == 0u) return Value::forDims(dimsOut, cls, mr);

    const keel::i32 ksize = 2 * keel::as<keel::i32>(keel::ceil(3.0 * sigma)) + 1;
    const auto srcF = I.viewDouble(scratch);
    const keel::usize total = plane * P;

    if (cls == ValueType::DOUBLE) {
        Value out = Value::forDims(dimsOut, ValueType::DOUBLE, mr);
        stem::image::gaussian_filter_pages(
            keel::VolRef<keel::f64>(srcF, H, W, P), sigma, ksize, true,
            keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), total), H, W, P),
            scratch.allocator());
        return out;
    }

    keel::Array<keel::f64> dstF(total, scratch.allocator());
    stem::image::gaussian_filter_pages(
        keel::VolRef<keel::f64>(srcF, H, W, P), sigma, ksize, true,
        keel::MutVolRef<keel::f64>(dstF.as_mut_ref(), H, W, P), scratch.allocator());
    return detail::fromDoubleBufferStdClass(dimsOut, dstF.as_ref(), cls, mr);
}

} // namespace numkit::image

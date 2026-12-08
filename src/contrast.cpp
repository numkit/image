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

#include <keel/tuple.h>

namespace numkit::image {

namespace {

inline keel::i32 default_nbins(const Value &I)
{
    const ValueType t = I.type();
    if (t == ValueType::UINT8) return 256;
    if (t == ValueType::UINT16) return 65536;
    return 64;
}

Value unitBufferToImageClass(const Dims &dims, keel::ArrayRef<keel::f64> unit,
                             ValueType t, keel::Allocator *mr)
{
    if (isFloatType(t)) return Value::fromBuffer(dims, unit, t, mr);
    if (!internal::isStdImageIntClass(t))
        throw Error("contrast: unsupported class", 0, 0, "contrast", "",
                    "numkit:contrast:badtype");
    const keel::usize n = unit.size();
    Value out = Value::forDimsUninit(dims, t, mr);
    if (n == 0u) return out;
    if (t == ValueType::UINT8) {
        stem::image::unit_f64_to_u8(unit, keel::MutArrayRef<keel::u8>(out.uint8DataMut(), n));
    } else if (t == ValueType::UINT16) {
        stem::image::unit_f64_to_u16(unit, keel::MutArrayRef<keel::u16>(out.uint16DataMut(), n));
    } else {
        stem::image::unit_f64_to_i16(unit, keel::MutArrayRef<keel::i16>(out.int16DataMut(), n));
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
    const auto ivs = I.viewDouble(scratch);
    if (outT == ValueType::UINT8) {
        stem::image::grayslice_quantize_u8(
            ivs, thresh, keel::MutArrayRef<keel::u8>(out.uint8DataMut(), N));
    } else {
        stem::image::grayslice_quantize_f64(
            ivs, thresh, keel::MutArrayRef<keel::f64>(out.doubleDataMut(), N));
    }
    return out;
}

keel::Tuple<Value, Value>
imhistCore(const Value &I, keel::i32 n, keel::Allocator *mr)
{
    if (n <= 0) n = default_nbins(I);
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
        keel::ArrayRef<keel::f64>(Iu.doubleData(), I.numel()), n, lo, hi,
        keel::MutArrayRef<keel::f64>(c.doubleDataMut(), nu),
        keel::MutArrayRef<keel::f64>(x.doubleDataMut(), nu));
    return keel::make_tuple(keel::move(c), keel::move(x));
}

Value stretchlimCore(const Value &I, keel::f64 low_tol, keel::f64 high_tol, keel::Allocator *mr)
{
    internal::requireImageClass(I, "stretchlim", "I", 1, internal::ImgClasses::FloatInt);
    internal::requireNonemptyImage(I, "stretchlim", "I", 1);

    const auto &d = I.dims();
    const bool is_rgb = d.is3D() && d.pages() == 3;
    const keel::usize plane = d.is3D() ? d.rows() * d.cols() : I.numel();
    const keel::usize channels = is_rgb ? 3 : 1;
    const keel::i32 nbins = (I.type() == ValueType::UINT8) ? 256 : 65536;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value Iu = detail::im2double(I, scratch.allocator());
    const keel::ArrayRef<keel::f64> unit(Iu.doubleData(), plane * channels);

    Value out = Value::matrix(2, channels, ValueType::DOUBLE, mr);
    (void)stem::image::stretchlim_unit(
        keel::VolRef<keel::f64>(unit, plane, 1u, channels), nbins, low_tol, high_tol,
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), 2 * channels),
        scratch.allocator());
    return out;
}

} // anonymous

namespace detail {

Value imadjust(const Value &I, keel::f64 low_in, keel::f64 high_in,
               keel::f64 low_out, keel::f64 high_out, keel::f64 gamma,
               keel::Allocator *mr)
{
    internal::requireImageClass(I, "imadjust", "I", 1, internal::ImgClasses::FloatInt);
    if (keel::is_nan(low_in) || keel::is_nan(high_in)) {
        Value lim = stretchlimCore(I, 0.01, 0.99, mr);
        if (keel::is_nan(low_in))  low_in  = lim.doubleData()[0];
        if (keel::is_nan(high_in)) high_in = lim.doubleData()[1];
    }

    const keel::usize N = I.numel();
    if (N == 0u) return allocSameShape(I, I.type(), mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value Iu = detail::im2double(I, scratch.allocator());
    keel::Array<keel::f64> out_u(N, 0.0, scratch.allocator());
    (void)stem::image::imadjust_unit({Iu.doubleData(), N}, low_in, high_in, low_out, high_out, gamma,
                                     out_u.as_mut_ref());
    return unitBufferToImageClass(I.dims(), out_u.as_ref(), I.type(), mr);
}

} // namespace detail

namespace {

Value histeqCore(const Value &I, keel::i32 n, keel::Allocator *mr)
{
    if (n <= 0) n = 64;
    const keel::usize N = I.numel();
    if (N == 0u) return allocSameShape(I, I.type(), mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value Iu = detail::im2double(I, scratch.allocator());
    keel::Array<keel::f64> out_u(N, 0.0, scratch.allocator());
    (void)stem::image::histeq_unit({Iu.doubleData(), N}, n, out_u.as_mut_ref(), scratch.allocator());
    return unitBufferToImageClass(I.dims(), out_u.as_ref(), I.type(), mr);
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
    const keel::MatRef<keel::f64> src = I.viewMatDouble(arena);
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

    (void)stem::image::clahe_2d(
        src, claheOpts,
        keel::MutMatRef<keel::f64>(outImg.as_mut_ref(), H, W),
        arena.allocator());

    if (outType == ValueType::LOGICAL) {
        Value result = Value::matrix(H, W, ValueType::LOGICAL, mr);
        stem::image::threshold_ge_u8(
            outImg.as_ref(), 0.5,
            keel::MutArrayRef<keel::u8>(result.logicalDataMut(), H * W));
        return result;
    }
    if (outType == ValueType::CHAR) {
        Value result = Value::matrix(H, W, ValueType::CHAR, mr);
        stem::image::clamp_round_to_char(
            outImg.as_ref(), classLo, classHi,
            keel::MutArrayRef<char>(result.charDataMut(), H * W));
        return result;
    }
    return Value::fromBuffer(Dims{H, W}, outImg.as_ref(), outType, mr);
}

} // namespace detail

namespace {

keel::Tuple<Value, Value>
otsuthreshCore(const Value &counts_v, keel::Allocator *mr)
{
    const keel::usize L = counts_v.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto c = counts_v.viewDouble(scratch);
    const auto r = stem::image::otsu_threshold(c, scratch.allocator());
    const auto otsu = r.value_or(stem::image::OtsuResult{});
    const keel::f64 thresh = (L > 1) ? (otsu.bin_level / keel::as<keel::f64>(L - 1)) : 0.0;
    return keel::make_tuple(Value::scalar(thresh, mr), Value::scalar(otsu.effectiveness, mr));
}

keel::Tuple<Value, Value>
graythreshCore(const Value &I, keel::Allocator *mr)
{
    internal::requireImageClass(I, "graythresh", "I", 1, internal::ImgClasses::FloatInt);
    auto [counts, _] = imhistCore(I, 256, mr);
    return otsuthreshCore(counts, mr);
}

keel::Tuple<Value, Value>
multithreshCore(const Value &I, keel::i32 N, keel::Allocator *mr)
{
    if (N > 5)
        throw Error("multithresh: N > 5 not supported (exhaustive search would be too slow)",
                    0, 0, "multithresh", "", "numkit:multithresh:tooMany");
    if (N < 1) N = 1;

    const ValueType ty = I.type();
    const bool isInt = (ty == ValueType::LOGICAL || intBitWidth(ty) == 8u || intBitWidth(ty) == 16u);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto raw = I.viewDouble(scratch);

    Value t_out = Value::matrix(1, keel::as<keel::usize>(N), ValueType::DOUBLE, mr);
    const auto em_res = stem::image::multithresh_otsu(
        raw, N, isInt,
        keel::MutArrayRef<keel::f64>(t_out.doubleDataMut(), keel::as<keel::usize>(N)),
        scratch.allocator());
    const keel::f64 em = em_res.value_or(0.0);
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
        keel::ArrayRef<keel::f64>(Iu.doubleData(), N), thresh,
        keel::MutArrayRef<keel::u8>(out.logicalDataMut(), N));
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
        keel::ArrayRef<keel::f64>(Iu.doubleData(), N), T.viewDouble(scratch),
        keel::MutArrayRef<keel::u8>(out.logicalDataMut(), N));
    return out;
}

Value imquantizeCore(const Value &I, const Value &levels, keel::Allocator *mr)
{
    internal::requireImageClass(I, "imquantize", "I", 1, internal::ImgClasses::FloatInt);
    internal::requireImageClass(levels, "imquantize", "levels", 2, internal::ImgClasses::AnyNumericReal);
    const keel::usize Lcount = levels.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> lv(Lcount, 0.0, scratch.allocator());
    levels.copyAsDouble(lv.as_mut_ref());
    keel::sort(lv.begin(), lv.end());

    const keel::usize N = I.numel();
    Value out = allocSameShape(I, ValueType::DOUBLE, mr);
    if (N == 0u) return out;
    const Value Iu = detail::im2double(I, scratch.allocator());
    stem::image::imquantize_levels(
        keel::ArrayRef<keel::f64>(Iu.doubleData(), N), lv.as_ref(),
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), N));
    return out;
}

Value imhistmatchCore(const Value &I, const Value &ref, keel::i32 nbins,
                      Value *hgramOut, keel::Allocator *mr)
{
    if (nbins <= 0) nbins = 64;
    if (nbins < 2) nbins = 2;

    const keel::usize Ni = I.numel();
    const keel::usize Nr = ref.numel();
    if (Ni == 0 || Nr == 0) {
        if (hgramOut) *hgramOut = Value::matrix(1, keel::as<keel::usize>(nbins), ValueType::DOUBLE, mr);
        return Value::matrix(I.dims().rows(), I.dims().cols(), I.type(), mr);
    }

    const ValueType itype = I.type();
    const keel::i32 npts = (intBitWidth(itype) == 16u) ? 65536
                         : (itype == ValueType::LOGICAL) ? 2 : 256;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value Iu = detail::im2double(I, scratch.allocator());
    const Value refU = detail::im2double(ref, scratch.allocator());
    keel::Array<keel::f64> out_u(Ni, 0.0, scratch.allocator());

    Value hg;
    keel::MutArrayRef<keel::f64> hg_ref;
    if (hgramOut) {
        hg = Value::matrix(1, keel::as<keel::usize>(nbins), ValueType::DOUBLE, mr);
        hg_ref = keel::MutArrayRef<keel::f64>(hg.doubleDataMut(), keel::as<keel::usize>(nbins));
    }

    (void)stem::image::imhistmatch_unit({Iu.doubleData(), Ni}, {refU.doubleData(), Nr}, npts, nbins,
                                        out_u.as_mut_ref(), hg_ref, scratch.allocator());

    Value out = unitBufferToImageClass(I.dims(), out_u.as_ref(), itype, mr);
    if (hgramOut) *hgramOut = keel::move(hg);
    return out;
}

Value adaptthreshCore(const Value &I, keel::f64 sensitivity, keel::i32 neighborhood,
                      keel::StringRef statistic, keel::Allocator *mr)
{
    internal::requireImageClass(I, "adaptthresh", "I", 1, internal::ImgClasses::FloatInt);
    if (!(sensitivity >= 0.0 && sensitivity <= 1.0))
        throw Error("adaptthresh: sensitivity must be in [0, 1]",
                    0, 0, "adaptthresh", "", "numkit:adaptthresh:sens");

    const keel::StringRef s = statistic.empty() ? keel::StringRef("mean") : statistic;
    bool is_gauss = false;
    if (s.equals_ignore_ascii_case("mean") || s == "MEAN")             is_gauss = false;
    else if (s.equals_ignore_ascii_case("gaussian") || s == "GAUSSIAN") is_gauss = true;
    else
        throw Error("adaptthresh: statistic must be 'mean' or 'gaussian'",
                    0, 0, "adaptthresh", "", "numkit:adaptthresh:stat");

    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    Value T = Value::matrix(H, W, ValueType::DOUBLE, mr);
    if (H == 0 || W == 0) return T;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value Iu = detail::im2double(I, scratch.allocator());
    (void)stem::image::adaptthresh_2d(
        keel::MatRef<keel::f64>({Iu.doubleData(), H * W}, H, W), sensitivity, neighborhood, is_gauss,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(T.doubleDataMut(), H * W), H, W),
        scratch.allocator());
    return T;
}

Value imflatfieldCore(const Value &I, keel::f64 sigma, const Value &mask, keel::Allocator *mr)
{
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
        ? mask.toLogicalArray(scratch.allocator())
        : keel::Array<keel::u8>(scratch.allocator());
    const keel::MatRef<keel::u8> mask_ref = mask_u8.empty()
                                                ? keel::MatRef<keel::u8>{}
                                                : keel::MatRef<keel::u8>(mask_u8.as_ref(), H, W);

    keel::Array<keel::f64> out_u(N, 0.0, scratch.allocator());
    (void)stem::image::flatfield_2d(
        keel::VolRef<keel::f64>({Iu.doubleData(), N}, H, W, pages), sigma, mask_ref,
        keel::MutVolRef<keel::f64>(out_u.as_mut_ref(), H, W, pages), scratch.allocator());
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
    const auto xv = X.viewDouble(scratch);
    keel::MutArrayRef<keel::f64> od_ref(out.doubleDataMut(), N);
    (void)stem::image::wcodemat(
        keel::VolRef<keel::f64>(xv, H, W, P), nb, mode, absol != 0,
        keel::MutVolRef<keel::f64>(od_ref, H, W, P));
    stem::image::add_scalar(od_ref, 1.0);
    return out;
}

Value entropyCore(const Value &I, keel::i32 nbins, keel::Allocator *mr)
{
    const bool isLogical = (I.type() == ValueType::LOGICAL);
    if (nbins <= 0) nbins = isLogical ? 2 : 256;

    Value Iu = isLogical ? I : detail::im2uint8(I, mr);
    auto [counts, _bins] = imhistCore(Iu, nbins, mr);
    const keel::f64 h = stem::image::shannon_entropy(
        keel::ArrayRef<keel::f64>(counts.doubleData(), keel::as<keel::usize>(nbins)));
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
    const ValueType ct = I.type();
    const bool isFloat = isFloatType(ct);
    const keel::usize M = levels.size();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> thresh(levels, scratch.allocator());
    keel::sort(thresh.begin(), thresh.end());
    if (isFloat && I.numel() > 0u) {
        stem::image::clamp_thresholds_to_image_minmax(
            I.viewDouble(scratch), thresh.as_mut_ref());
    }
    return graysliceQuantize(I, thresh.as_ref(), M + 1u, mr);
}

} // anonymous

void imhist(const Value &I, const Value &nOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 n = (!nOpt.isUnset() && !nOpt.isEmpty()) ? keel::as<keel::i32>(nOpt.toScalar()) : 0;
    auto [c, x] = imhistCore(I, n, mr);
    if (!outs.empty()) outs[0] = keel::move(c);
    if (outs.size() >= 2u) outs[1] = keel::move(x);
}

void imhistmatch(const Value &A, const Value &ref, keel::ArrayRef<Value> opts,
                 keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 5u, "imhistmatch");
    const keel::i32 n = (!opts.empty() && !opts[0].isEmpty()) ? keel::as<keel::i32>(opts[0].toScalar()) : 0;
    Value hgram;
    Value *hgp = (outs.size() >= 2u) ? &hgram : nullptr;
    Value res = imhistmatchCore(A, ref, n, hgp, mr);
    if (!outs.empty()) outs[0] = keel::move(res);
    if (outs.size() >= 2u) outs[1] = keel::move(hgram);
}

void imhistmatchn(const Value &A, const Value &ref, keel::ArrayRef<Value> opts,
                  keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 5u, "imhistmatchn");
    imhistmatch(A, ref, opts, outs, mr);
}

Value stretchlim(const Value &I, const Value &tol, keel::Allocator *mr)
{
    keel::f64 lo = 0.01, hi = 0.99;
    if (!tol.isUnset() && !tol.isEmpty()) {
        if (!tol.isNumeric())
            throw Error("stretchlim: TOL must be a numeric scalar or 2-element vector",
                        0, 0, "stretchlim", "", "numkit:stretchlim:tolType");
        if (tol.numel() == 1u) {
            lo = tol.toScalar();
            hi = 1.0 - lo;
        } else if (tol.numel() >= 2u) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const auto tv = tol.viewDouble(scratch);
            lo = tv[0];
            hi = tv[1];
        }
    }
    return stretchlimCore(I, lo, hi, mr);
}

Value imadjust(const Value &I, const Value &lowHighIn, const Value &lowHighOut,
               const Value &gammaVal, keel::Allocator *mr)
{
    keel::f64 low_in  = keel::Limits<keel::f64>::quiet_nan();
    keel::f64 high_in = keel::Limits<keel::f64>::quiet_nan();
    keel::f64 low_out = 0.0;
    keel::f64 high_out = 1.0;
    keel::f64 gamma = 1.0;

    if (!lowHighIn.isUnset()) {
        if (lowHighIn.isEmpty()) {
            low_in  = 0.0;
            high_in = 1.0;
        } else if (!lowHighIn.isNumeric() || lowHighIn.numel() < 2u) {
            throw Error("imadjust: low_high_in must be empty or a 2-element numeric vector",
                        0, 0, "imadjust", "", "numkit:imadjust:inRange");
        } else {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const auto iv = lowHighIn.viewDouble(scratch);
            low_in  = iv[0];
            high_in = iv[1];
        }
    }
    if (!lowHighOut.isUnset() && !lowHighOut.isEmpty()) {
        if (!lowHighOut.isNumeric() || lowHighOut.numel() < 2u)
            throw Error("imadjust: low_high_out must be empty or a 2-element numeric vector",
                        0, 0, "imadjust", "", "numkit:imadjust:outRange");
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto ov = lowHighOut.viewDouble(scratch);
        low_out  = ov[0];
        high_out = ov[1];
    }
    if (!gammaVal.isUnset() && !gammaVal.isEmpty()) gamma = gammaVal.toScalar();

    return detail::imadjust(I, low_in, high_in, low_out, high_out, gamma, mr);
}

Value imadjustn(const Value &V, const Value &lowHighIn, const Value &lowHighOut,
                const Value &gamma, keel::Allocator *mr)
{
    return imadjust(V, lowHighIn, lowHighOut, gamma, mr);
}

Value histeq(const Value &I, const Value &arg2, const Value &/*arg3*/, keel::Allocator *mr)
{
    const keel::i32 n = (!arg2.isUnset() && !arg2.isEmpty()) ? keel::as<keel::i32>(arg2.toScalar()) : 64;
    return histeqCore(I, n, mr);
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
            const auto vv = v.viewDouble(scratch);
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

Value adaptthresh(const Value &I, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 8u, "adaptthresh");
    const keel::f64 sens = (!opts.empty() && !opts[0].isEmpty())
                        ? opts[0].toScalar() : 0.5;
    const keel::i32 nbh = (opts.size() >= 2u && !opts[1].isEmpty())
                        ? argcheck::expectedPositiveInteger(
                              argcheck::expectedReal(opts[1], 3, "nh_size", "adaptthresh"),
                              3, "nh_size", "adaptthresh") : 0;
    keel::String stat = keel::String::from("mean");
    if (opts.size() >= 3u && !opts[2].isEmpty()) {
        if (!opts[2].isText())
            throw Error("adaptthresh: statistic must be a string",
                        0, 0, "adaptthresh", "", "numkit:adaptthresh:type");
        stat = opts[2].toString();
    }
    return adaptthreshCore(I, sens, nbh, stat.as_ref(), mr);
}

Value imflatfield(const Value &I, const Value &sigmaVal, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 5u, "imflatfield");
    const keel::f64 sigma = sigmaVal.toScalar();
    Value mask;
    if (!opts.empty() && !opts[0].isEmpty()) mask = opts[0];
    return imflatfieldCore(I, sigma, mask, mr);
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
        return graysliceLevelsCore(I, n.viewDouble(scratch), mr);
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
            (void)em;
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
            if (polarity != "bright")
                throw Error("imbinarize: ForegroundPolarity 'dark' is not yet supported",
                            0, 0, "imbinarize", "", "numkit:imbinarize:polarity");
            Value T = adaptthreshCore(I, sens, 0, "mean", mr);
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
    (void)em;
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
        const auto valRef = values.viewDouble(scratch);
        Value quant = Value::forDims(idx.dims(), ValueType::DOUBLE, mr);
        keel::transform(idx.asArrayRef<keel::f64>(), [&](keel::f64 iv) noexcept {
            return valRef[keel::as<keel::usize>(iv) - 1u];
        }, quant.asMutArrayRef<keel::f64>());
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

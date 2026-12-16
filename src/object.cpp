// toolboxes/image/src/object/object.cpp
//
// Thin Value/argcheck wrappers delegating 2D/3D gradients, edge detection
// (Sobel/Prewitt/Roberts/LoG/ZeroCross/Canny), cornermetric/corner, Hough
// transform/peaks/lines, and imfindcircles to stem::image.

#include <keel/arena.h>
#include <keel/core.h>
#include <keel/algo.h>
#include <keel/format.h>
#include <stem/image.h>
#include <keel/memory.h>
#include <keel/array.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/utf8.h>
#include <keel/tuple.h>
#include <keel/math.h>

#include <numkit/image.hpp>
#include "type_gates.hpp"
#include "image_internal.hpp"

#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::image {

namespace {

keel::Array<keel::f64> extract_double(const Value &V, keel::Allocator *mr)
{
    return coerce::toDoubleArray(V, mr);
}

keel::Array<keel::u8> extract_bw(const Value &BW, keel::Allocator *mr)
{
    return coerce::toLogicalArray(BW, mr);
}

stem::image::GradientMethod parse_grad_method_2d(keel::StringRef method, keel::StringRef fn)
{
    if (method == "sobel")        return stem::image::GradientMethod::Sobel;
    if (method == "prewitt")      return stem::image::GradientMethod::Prewitt;
    if (method == "central")      return stem::image::GradientMethod::Central;
    if (method == "intermediate") return stem::image::GradientMethod::Intermediate;
    throw Error(keel::format("{}: unknown gradient method '{}'", fn, method),
                0, 0, fn, "", keel::format("numkit:{}:badMethod", fn));
}

Value zeros_like(const Value &V, ValueType t, keel::Allocator *mr)
{
    return Value::forDims(V.dims(), t, mr);
}

keel::String toLowerAscii(keel::StringRef s)
{
    keel::String out = keel::String::from(s);
    out.to_ascii_lower_in_place();
    return out;
}

void checkImfindcirclesArgs(const Value &A, keel::f64 rmin, keel::f64 rmax,
                            keel::StringRef object_polarity,
                            keel::StringRef method,
                            keel::f64 sensitivity,
                            keel::f64 edge_threshold)
{
    internal::requireImageClass(A, "imfindcircles", "A", 1, internal::ImgClasses::FloatIntLog);
    internal::requireNonemptyImage(A, "imfindcircles", "A", 1);
    const Dims &d = A.dims();
    if (d.ndim() > 3 || (d.is3D() && d.pages() != 3) || d.rows() <= 1 || d.cols() <= 1) {
        throw Error("imfindcircles: input 1 (A) must be a 2-D matrix "
                    "(both dimensions > 1) or an M-by-N-by-3 RGB image.",
                    0, 0, "imfindcircles", "", "numkit:imfindcircles:invalidInputImage");
    }
    if (!keel::is_finite(rmin) || !keel::is_finite(rmax) || !(rmin > 0.0) || !(rmax >= rmin)) {
        throw Error("imfindcircles: input 2 (radiusRange) must have "
                    "positive finite bounds with rmin <= rmax.",
                    0, 0, "imfindcircles", "", "numkit:imfindcircles:invalidRadiusRange");
    }
    if (rmin != rmax && (rmin != keel::floor(rmin) || rmax != keel::floor(rmax))) {
        throw Error("imfindcircles: 2-element radiusRange must contain positive integers.",
                    0, 0, "imfindcircles", "", "numkit:imfindcircles:expectedInteger");
    }
    const keel::String pol = toLowerAscii(object_polarity);
    if (pol != "bright" && pol != "dark") {
        throw Error(keel::format("imfindcircles: ObjectPolarity must be 'bright' or 'dark' (got '{}').",
                                 object_polarity),
                    0, 0, "imfindcircles", "", "numkit:imfindcircles:unrecognizedObjectPolarity");
    }
    const keel::String mth = toLowerAscii(method);
    if (mth != "phasecode" && mth != "twostage") {
        throw Error(keel::format("imfindcircles: Method must be 'PhaseCode' or 'TwoStage' (got '{}').",
                                 method),
                    0, 0, "imfindcircles", "", "numkit:imfindcircles:unrecognizedMethod");
    }
    if (!keel::is_finite(sensitivity) || sensitivity < 0.0 || sensitivity > 1.0) {
        throw Error("imfindcircles: Sensitivity must be a finite scalar in [0, 1].",
                    0, 0, "imfindcircles", "", "numkit:imfindcircles:outOfRangeSensitivity");
    }
    if (edge_threshold >= 0.0 || keel::is_nan(edge_threshold) || keel::is_inf(edge_threshold)) {
        if (!keel::is_finite(edge_threshold) || edge_threshold < 0.0 || edge_threshold > 1.0) {
            throw Error("imfindcircles: EdgeThreshold must be a finite scalar in [0, 1].",
                        0, 0, "imfindcircles", "", "numkit:imfindcircles:outOfRangeEdgeThreshold");
        }
    }
}

keel::Tuple<Value, Value>
imgradientxyCore(const Value &I, keel::StringRef method, keel::Allocator *mr)
{
    const auto gm = parse_grad_method_2d(method, "imgradientxy");
    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    Value Gx = Value::matrix(H, W, ValueType::DOUBLE, mr);
    Value Gy = Value::matrix(H, W, ValueType::DOUBLE, mr);
    if (H == 0 || W == 0) return keel::make_tuple(keel::move(Gx), keel::move(Gy));
    auto in = extract_double(I, mr);
    keel::discard(stem::image::imgradientxy_2d(
        keel::MatRef<keel::f64>(in.as_ref(), H, W), gm,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(Gx.dataMut<keel::f64>(), H * W), H, W),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(Gy.dataMut<keel::f64>(), H * W), H, W)));
    return keel::make_tuple(keel::move(Gx), keel::move(Gy));
}

keel::Tuple<Value, Value, Value>
imgradientxyzCore(const Value &V, keel::StringRef method, keel::Allocator *mr)
{
    if (!V.dims().is3D())
        throw Error("imgradientxyz: V must be 3-D",
                    0, 0, "imgradientxyz", "", "numkit:imgradientxyz:rank");
    stem::image::GradientMethod gm;
    if      (method == "sobel")        gm = stem::image::GradientMethod::Sobel;
    else if (method == "prewitt")      gm = stem::image::GradientMethod::Prewitt;
    else if (method == "central")      gm = stem::image::GradientMethod::Central;
    else if (method == "intermediate") gm = stem::image::GradientMethod::Intermediate;
    else
        throw Error("imgradientxyz: method must be 'sobel', 'prewitt', 'central', or 'intermediate'",
                    0, 0, "imgradientxyz", "", "numkit:imgradientxyz:method");

    const ValueType outT = (V.type() == ValueType::SINGLE) ? ValueType::SINGLE : ValueType::DOUBLE;
    const keel::usize H = V.dims().rows(), W = V.dims().cols(), D = V.dims().pages();
    const keel::usize N = H * W * D;
    Value Gx = Value::matrix3d(H, W, D, ValueType::DOUBLE, mr);
    Value Gy = Value::matrix3d(H, W, D, ValueType::DOUBLE, mr);
    Value Gz = Value::matrix3d(H, W, D, ValueType::DOUBLE, mr);
    if (N > 0) {
        auto in = extract_double(V, mr);
        keel::discard(stem::image::imgradientxyz_3d(
            keel::VolRef<keel::f64>(in.as_ref(), H, W, D), gm,
            keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(Gx.dataMut<keel::f64>(), N), H, W, D),
            keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(Gy.dataMut<keel::f64>(), N), H, W, D),
            keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(Gz.dataMut<keel::f64>(), N), H, W, D)));
    }

    if (outT == ValueType::SINGLE) {
        auto cast_single = [&](Value &G) {
            G = fromBuffer(Dims{H, W, D},
                                  keel::ArrayRef<keel::f64>(G.data<keel::f64>(), N),
                                  ValueType::SINGLE, mr);
        };
        cast_single(Gx); cast_single(Gy); cast_single(Gz);
    }
    return keel::make_tuple(keel::move(Gx), keel::move(Gy), keel::move(Gz));
}

keel::Tuple<Value, Value, Value>
imgradient3FromGradsCore(const Value &Gx, const Value &Gy, const Value &Gz, keel::Allocator *mr)
{
    if (Gx.dims().rows() != Gy.dims().rows() || Gx.dims().cols() != Gy.dims().cols()
        || Gx.dims().pages() != Gy.dims().pages() || Gx.dims().rows() != Gz.dims().rows()
        || Gx.dims().cols() != Gz.dims().cols() || Gx.dims().pages() != Gz.dims().pages())
        throw Error("imgradient3: Gx, Gy, Gz must have the same size",
                    0, 0, "imgradient3", "", "numkit:imgradient3:size");
    const keel::usize N = Gx.numel();
    const ValueType outT = (Gx.type() == ValueType::SINGLE || Gy.type() == ValueType::SINGLE
                            || Gz.type() == ValueType::SINGLE)
                               ? ValueType::SINGLE : ValueType::DOUBLE;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> mag(N, 0.0, scratch.allocator());
    keel::Array<keel::f64> az(N, 0.0, scratch.allocator());
    keel::Array<keel::f64> elev(N, 0.0, scratch.allocator());
    stem::image::gradient3_mag_az_elev(
        coerce::viewDouble(Gx, scratch), coerce::viewDouble(Gy, scratch), coerce::viewDouble(Gz, scratch),
        mag.as_mut_ref(), az.as_mut_ref(), elev.as_mut_ref());
    return keel::make_tuple(
        fromBuffer(Gx.dims(), mag.as_ref(), outT, mr),
        fromBuffer(Gx.dims(), az.as_ref(), outT, mr),
        fromBuffer(Gx.dims(), elev.as_ref(), outT, mr));
}

keel::Tuple<Value, Value, Value>
imgradient3Core(const Value &V, keel::StringRef method, keel::Allocator *mr)
{
    auto [Gx, Gy, Gz] = imgradientxyzCore(V, method, mr);
    return imgradient3FromGradsCore(Gx, Gy, Gz, mr);
}

keel::Tuple<Value, Value>
imgradientFromGradsCore(const Value &Gx, const Value &Gy, bool needDir, keel::Allocator *mr)
{
    if (!Gx.isNumeric() || !Gy.isNumeric() || Gx.isComplex() || Gy.isComplex() ||
        Gx.dims().is3D() || Gy.dims().is3D() ||
        Gx.dims().rows() != Gy.dims().rows() || Gx.dims().cols() != Gy.dims().cols())
        throw Error("imgradient: Gx and Gy must be real 2-D numeric arrays of the same size",
                    0, 0, "imgradient", "", "numkit:imgradient:size");
    const ValueType outT = (Gx.type() == ValueType::SINGLE || Gy.type() == ValueType::SINGLE)
        ? ValueType::SINGLE : ValueType::DOUBLE;
    const keel::usize N = Gx.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> mag(N, 0.0, scratch.allocator());
    keel::Array<keel::f64> dir(needDir ? N : 0u, 0.0, scratch.allocator());
    stem::image::gradient2_mag_dir(
        coerce::viewDouble(Gx, scratch), coerce::viewDouble(Gy, scratch),
        mag.as_mut_ref(), needDir ? dir.as_mut_ref() : keel::MutArrayRef<keel::f64>{});
    Value Gmag = fromBuffer(Gx.dims(), mag.as_ref(), outT, mr);
    Value Gdir = needDir ? fromBuffer(Gx.dims(), dir.as_ref(), outT, mr) : Value{};
    return keel::make_tuple(keel::move(Gmag), keel::move(Gdir));
}

keel::Tuple<Value, Value>
imgradientCore(const Value &I, keel::StringRef method, bool needDir, keel::Allocator *mr)
{
    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    if (method == "roberts") {
        Value Gmag = Value::matrix(H, W, ValueType::DOUBLE, mr);
        Value Gdir = needDir ? Value::matrix(H, W, ValueType::DOUBLE, mr) : Value{};
        if (H > 0u && W > 0u) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            keel::discard(stem::image::imgradient_roberts_2d(
                keel::MatRef<keel::f64>(coerce::viewDouble(I, scratch), H, W),
                keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(Gmag.dataMut<keel::f64>(), H * W), H, W),
                needDir ? keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(Gdir.dataMut<keel::f64>(), H * W), H, W)
                        : keel::MutMatRef<keel::f64>{}));
        }
        return keel::make_tuple(keel::move(Gmag), keel::move(Gdir));
    }
    const auto gm = parse_grad_method_2d(method, "imgradient");
    Value Gx = Value::matrix(H, W, ValueType::DOUBLE, mr);
    Value Gy = Value::matrix(H, W, ValueType::DOUBLE, mr);
    if (H > 0u && W > 0u) {
        auto in = extract_double(I, mr);
        keel::discard(stem::image::imgradientxy_2d(
            keel::MatRef<keel::f64>(in.as_ref(), H, W), gm,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(Gx.dataMut<keel::f64>(), H * W), H, W),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(Gy.dataMut<keel::f64>(), H * W), H, W)));
    }
    const keel::usize N = Gx.numel();
    Value Gmag = Value::matrix(H, W, ValueType::DOUBLE, mr);
    Value Gdir = needDir ? Value::matrix(H, W, ValueType::DOUBLE, mr) : Value{};
    stem::image::gradient2_mag_dir(
        keel::ArrayRef<keel::f64>(Gx.data<keel::f64>(), N),
        keel::ArrayRef<keel::f64>(Gy.data<keel::f64>(), N),
        keel::MutArrayRef<keel::f64>(Gmag.dataMut<keel::f64>(), N),
        needDir ? keel::MutArrayRef<keel::f64>(Gdir.dataMut<keel::f64>(), N) : keel::MutArrayRef<keel::f64>{});
    return keel::make_tuple(keel::move(Gmag), keel::move(Gdir));
}

struct EdgeOut {
    Value bw;
    Value thresh;
    Value gv;
    Value gh;
};

EdgeOut edgeCore(const Value &I, keel::ArrayRef<Value> opts, keel::usize nOut, keel::Allocator *mr)
{
    internal::requireImageClass(I, "edge", "I", 1, internal::ImgClasses::FloatIntLog);
    if (I.dims().is3D())
        throw Error("edge: I must be 2-D", 0, 0, "edge", "", "numkit:edge:dim");

    stem::image::EdgeOptions eopts;
    bool methodSet = false;
    bool dirSet = false;
    bool thinSet = false;
    bool sigmaSet = false;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::for_each(opts, [&](const Value &arg) {
        if (arg.isText()) {
            const keel::String s = toLowerAscii(arg.toString());
            if (!methodSet) {
                if (s == "sobel")            eopts.method = stem::image::EdgeMethod::Sobel;
                else if (s == "prewitt")     eopts.method = stem::image::EdgeMethod::Prewitt;
                else if (s == "roberts")     eopts.method = stem::image::EdgeMethod::Roberts;
                else if (s == "log")         eopts.method = stem::image::EdgeMethod::Log;
                else if (s == "zerocross")   eopts.method = stem::image::EdgeMethod::ZeroCross;
                else if (s == "canny")       eopts.method = stem::image::EdgeMethod::Canny;
                else if (s == "approxcanny") eopts.method = stem::image::EdgeMethod::ApproxCanny;
                else if (s == "both" || s == "horizontal" || s == "vertical") {
                    methodSet = true;
                    dirSet = true;
                    eopts.direction = (s == "horizontal") ? stem::image::EdgeDirection::Horizontal
                                    : ((s == "vertical") ? stem::image::EdgeDirection::Vertical
                                                         : stem::image::EdgeDirection::Both);
                    return;
                } else if (s == "thinning" || s == "nothinning") {
                    methodSet = true;
                    thinSet = true;
                    eopts.thinning = (s == "thinning");
                    return;
                } else {
                    throw Error(keel::format("edge: unknown method or option '{}'", arg.toString()),
                                0, 0, "edge", "", "numkit:edge:method");
                }
                methodSet = true;
                return;
            }
            if ((eopts.method == stem::image::EdgeMethod::Sobel ||
                 eopts.method == stem::image::EdgeMethod::Prewitt ||
                 eopts.method == stem::image::EdgeMethod::Roberts) &&
                !dirSet && (s == "both" || s == "horizontal" || s == "vertical")) {
                dirSet = true;
                eopts.direction = (s == "horizontal") ? stem::image::EdgeDirection::Horizontal
                                : ((s == "vertical") ? stem::image::EdgeDirection::Vertical
                                                     : stem::image::EdgeDirection::Both);
                return;
            }
            if ((eopts.method == stem::image::EdgeMethod::Sobel ||
                 eopts.method == stem::image::EdgeMethod::Prewitt ||
                 eopts.method == stem::image::EdgeMethod::Roberts) &&
                !thinSet && (s == "thinning" || s == "nothinning")) {
                thinSet = true;
                eopts.thinning = (s == "thinning");
                return;
            }
            throw Error(keel::format("edge: invalid option '{}'", arg.toString()),
                        0, 0, "edge", "", "numkit:edge:option");
        }

        if (!arg.isNumeric() || arg.isComplex())
            throw Error("edge: numeric threshold or sigma expected",
                        0, 0, "edge", "", "numkit:edge:badArg");

        if (arg.isEmpty()) {
            methodSet = true;
            if (!eopts.thresh_specified) {
                eopts.thresh_specified = false;
            }
            return;
        }
        methodSet = true;
        const bool supportsSigma = (eopts.method == stem::image::EdgeMethod::Log ||
                                    eopts.method == stem::image::EdgeMethod::Canny ||
                                    eopts.method == stem::image::EdgeMethod::ApproxCanny);
        if (!eopts.thresh_specified) {
            eopts.thresh_specified = true;
            if (arg.numel() == 1u) {
                eopts.thresh_lo = arg.toScalar();
            } else if (arg.numel() == 2u) {
                if (eopts.method != stem::image::EdgeMethod::Canny &&
                    eopts.method != stem::image::EdgeMethod::ApproxCanny)
                    throw Error("edge: two-element threshold vector only supported for Canny",
                                0, 0, "edge", "", "numkit:edge:threshVec");
                const auto tv = coerce::viewDouble(arg, scratch);
                eopts.thresh_lo = tv[0];
                eopts.thresh_hi = tv[1];
                if (eopts.thresh_lo > eopts.thresh_hi || eopts.thresh_lo < 0.0 || eopts.thresh_hi >= 1.0)
                    throw Error("edge: Canny thresholds must satisfy 0 <= lo <= hi < 1",
                                0, 0, "edge", "", "numkit:edge:threshRange");
            } else {
                throw Error("edge: threshold must be scalar or 2-element vector",
                            0, 0, "edge", "", "numkit:edge:threshLen");
            }
        } else if (supportsSigma && !sigmaSet && arg.numel() == 1u) {
            sigmaSet = true;
            eopts.sigma = arg.toScalar();
            if (!keel::is_finite(eopts.sigma) || !(eopts.sigma > 0.0))
                throw Error("edge: sigma must be a positive scalar",
                            0, 0, "edge", "", "numkit:edge:sigma");
        } else {
            throw Error("edge: too many numeric arguments",
                        0, 0, "edge", "", "numkit:edge:nargin");
        }
    });

    const bool supportsGrads = (eopts.method == stem::image::EdgeMethod::Sobel ||
                                eopts.method == stem::image::EdgeMethod::Prewitt ||
                                eopts.method == stem::image::EdgeMethod::Roberts);
    if (nOut > (supportsGrads ? 4u : 2u))
        throw Error("edge: too many output arguments for selected method",
                    0, 0, "edge", "", "numkit:edge:nargout");

    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    EdgeOut res;
    res.bw = Value::matrix(H, W, ValueType::LOGICAL, mr);
    if (H == 0u || W == 0u) {
        if (nOut >= 2u) res.thresh = Value::scalar(0.0, mr);
        if (nOut >= 3u) res.gv = Value::matrix(H, W, ValueType::DOUBLE, mr);
        if (nOut >= 4u) res.gh = Value::matrix(H, W, ValueType::DOUBLE, mr);
        return res;
    }

    const keel::usize N = H * W;
    Value IdStore;
    keel::ArrayRef<keel::f64> idRef;
    if (eopts.method == stem::image::EdgeMethod::ApproxCanny) {
        idRef = coerce::viewDouble(I, scratch);
    } else {
        IdStore = detail::im2double(I, scratch.allocator());
        idRef = keel::ArrayRef<keel::f64>(IdStore.data<keel::f64>(), N);
    }
    keel::MutMatRef<keel::u8> out_ref(keel::MutArrayRef<keel::u8>(res.bw.logicalSpanMut().data(), N), H, W);
    keel::MutMatRef<keel::f64> gvRef, ghRef;
    const ValueType gradT = (I.type() == ValueType::SINGLE) ? ValueType::SINGLE : ValueType::DOUBLE;
    keel::Array<keel::f64> gvBuf(nOut >= 3u ? N : 0u, scratch.allocator());
    keel::Array<keel::f64> ghBuf(nOut >= 4u ? N : 0u, scratch.allocator());
    if (nOut >= 3u) gvRef = keel::MutMatRef<keel::f64>(gvBuf.as_mut_ref(), H, W);
    if (nOut >= 4u) ghRef = keel::MutMatRef<keel::f64>(ghBuf.as_mut_ref(), H, W);

    keel::f64 usedLo = 0.0, usedHi = 0.0;
    keel::discard(stem::image::edge_2d_ex(
        keel::MatRef<keel::f64>(idRef, H, W),
        eopts, out_ref, usedLo, usedHi, gvRef, ghRef, scratch.allocator()));

    if (nOut >= 2u) {
        if (eopts.method == stem::image::EdgeMethod::Canny ||
            eopts.method == stem::image::EdgeMethod::ApproxCanny) {
            res.thresh = Value::matrix(1u, 2u, ValueType::DOUBLE, mr);
            res.thresh.dataMut<keel::f64>()[0] = usedLo;
            res.thresh.dataMut<keel::f64>()[1] = usedHi;
        } else {
            res.thresh = Value::scalar(usedLo, mr);
        }
    }
    if (nOut >= 3u) res.gv = fromBuffer(Dims(H, W), gvBuf.as_ref(), gradT, mr);
    if (nOut >= 4u) res.gh = fromBuffer(Dims(H, W), ghBuf.as_ref(), gradT, mr);
    return res;
}

Value cornermetricCore(const Value &I, keel::StringRef method,
                       keel::f64 sensitivity_factor, const Value &filter_coef,
                       keel::Allocator *mr)
{
    internal::requireImageClass(I, "cornermetric", "I", 1, internal::ImgClasses::FloatIntLog);
    if (I.dims().is3D())
        throw Error("cornermetric: I must be 2-D",
                    0, 0, "cornermetric", "", "numkit:cornermetric:dim");
    if (method != "Harris" && method != "MinimumEigenvalue")
        throw Error("cornermetric: METHOD must be 'Harris' or 'MinimumEigenvalue'",
                    0, 0, "cornermetric", "", "numkit:cornermetric:method");
    if (method == "Harris" && (!(sensitivity_factor > 0.0) || !(sensitivity_factor < 0.25)))
        throw Error("cornermetric: SensitivityFactor must be in (0, 0.25)",
                    0, 0, "cornermetric", "", "numkit:cornermetric:k");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::ArrayRef<keel::f64> fcoef;
    if (filter_coef.numel() > 0) {
        if (filter_coef.numel() < 3 || (filter_coef.numel() % 2) == 0)
            throw Error("cornermetric: FilterCoefficients length must be odd and ≥ 3",
                        0, 0, "cornermetric", "", "numkit:cornermetric:filter");
        fcoef = coerce::viewDouble(filter_coef, scratch);
    }

    Value Id = detail::im2double(I, scratch.allocator());
    const keel::usize H = Id.dims().rows(), W = Id.dims().cols();
    if (H < 3 || W < 3)
        throw Error("cornermetric: image too small (need ≥ 3x3)",
                    0, 0, "cornermetric", "", "numkit:cornermetric:tooSmall");

    Value out = Value::matrix(H, W, ValueType::DOUBLE, mr);
    const auto cm = (method == "Harris") ? stem::image::CornerMethod::Harris
                                         : stem::image::CornerMethod::MinimumEigenvalue;
    keel::discard(stem::image::cornermetric_2d(
        keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(Id.data<keel::f64>(), H * W), H, W),
        cm, sensitivity_factor, fcoef,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), H * W), H, W),
        scratch.allocator()));
    return out;
}

Value cornerCore(const Value &I, keel::StringRef method, keel::i32 maxN,
                 keel::f64 quality_level, keel::f64 sensitivity,
                 const Value &filter_coef, keel::Allocator *mr)
{
    internal::requireImageClass(I, "corner", "I", 1, internal::ImgClasses::FloatIntLog);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value Cm = cornermetricCore(I, method, sensitivity, filter_coef, scratch.allocator());
    const keel::usize M = Cm.dims().rows(), N = Cm.dims().cols();
    auto peaks_res = stem::image::corner_peaks_2d(
        keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(Cm.data<keel::f64>(), M * N), M, N),
        maxN, quality_level, scratch.allocator());
    keel::Array<stem::image::BoundaryPoint> peaks = peaks_res.is_ok()
                                                        ? keel::move(*peaks_res)
                                                        : keel::Array<stem::image::BoundaryPoint>(scratch.allocator());

    const keel::usize K = peaks.size();
    Value out = Value::matrix(K, 2, ValueType::DOUBLE, mr);
    stem::image::unpack_boundary_points_1based(
        peaks.as_ref(), /*col_first=*/true,
        keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), 2u * K));
    return out;
}

void houghCore(const Value &BW, keel::f64 rho_res, const Value &theta_deg,
               Value &H_out, Value &T_out, Value &R_out, keel::Allocator *mr)
{
    if (BW.dims().is3D())
        throw Error("hough: BW must be 2-D", 0, 0, "hough", "", "numkit:hough:dim");
    if (!(rho_res > 0.0) || !keel::is_finite(rho_res))
        throw Error("hough: RhoResolution must be a positive scalar",
                    0, 0, "hough", "", "numkit:hough:rho");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> theta(scratch.allocator());
    if (!stem::image::build_or_validate_hough_theta(coerce::viewDouble(theta_deg, scratch), theta))
        throw Error("hough: Theta values must lie in [-90, 90)",
                    0, 0, "hough", "", "numkit:hough:theta");

    auto bw = extract_bw(BW, scratch.allocator());
    auto hres = stem::image::hough_2d(
        keel::MatRef<keel::u8>(bw.as_ref(), BW.dims().rows(), BW.dims().cols()),
        rho_res, theta.as_ref(), scratch.allocator());
    stem::image::HoughResult hr = hres.is_ok() ? keel::move(*hres) : stem::image::HoughResult(scratch.allocator());

    const keel::usize nrho = hr.rho.size(), ntheta = theta.size();
    H_out = Value::matrix(nrho, ntheta, ValueType::DOUBLE, mr);
    if (!hr.accumulator.empty())
        keel::copy_n(hr.accumulator.data(), hr.accumulator.size(), H_out.dataMut<keel::f64>());
    T_out = fromBuffer(Dims{1u, ntheta}, theta.as_ref(), ValueType::DOUBLE, mr);
    R_out = fromBuffer(Dims{1u, nrho}, hr.rho.as_ref(), ValueType::DOUBLE, mr);
}

Value houghpeaksCore(const Value &H, keel::usize numpeaks, keel::f64 threshold,
                     keel::usize nhoodRho, keel::usize nhoodTheta,
                     const Value &theta_deg, keel::Allocator *mr)
{
    internal::requireImageClass(H, "houghpeaks", "H", 1, internal::ImgClasses::DoubleOnly);
    if (H.dims().is3D())
        throw Error("houghpeaks: H must be 2-D", 0, 0, "houghpeaks", "", "numkit:houghpeaks:dim");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto theta = (theta_deg.numel() > 0u) ? coerce::viewDouble(theta_deg, scratch)
                                                : keel::ArrayRef<keel::f64>{};

    auto peaks_res = stem::image::houghpeaks_2d(
        keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(H.data<keel::f64>(), H.numel()),
                                H.dims().rows(), H.dims().cols()),
        numpeaks, threshold, nhoodRho, nhoodTheta, theta, scratch.allocator());
    keel::Array<stem::image::BoundaryPoint> peaks = peaks_res.is_ok()
                                                        ? keel::move(*peaks_res)
                                                        : keel::Array<stem::image::BoundaryPoint>(scratch.allocator());

    const keel::usize nP = peaks.size();
    Value P = Value::matrix(nP, 2, ValueType::DOUBLE, mr);
    stem::image::unpack_boundary_points_1based(
        peaks.as_ref(), /*col_first=*/false,
        keel::MutArrayRef<keel::f64>(P.dataMut<keel::f64>(), 2u * nP));
    return P;
}

Value houghlinesCore(const Value &BW, const Value &theta_deg, const Value &rho, const Value &peaks,
                     keel::f64 fillgap, keel::f64 minlength, keel::Allocator *mr)
{
    internal::requireImageClass(BW, "houghlines", "BW", 1, internal::ImgClasses::AnyNumericReal);
    if (BW.dims().is3D())
        throw Error("houghlines: BW must be 2-D", 0, 0, "houghlines", "", "numkit:houghlines:dim");
    if (!(fillgap > 0.0) || !keel::is_finite(fillgap))
        throw Error("houghlines: FillGap must be positive",
                    0, 0, "houghlines", "", "numkit:houghlines:fillgap");
    if (!(minlength > 0.0) || !keel::is_finite(minlength))
        throw Error("houghlines: MinLength must be positive",
                    0, 0, "houghlines", "", "numkit:houghlines:minlength");
    if (rho.numel() < 2 || theta_deg.numel() == 0)
        throw Error("houghlines: rho/theta vectors too small",
                    0, 0, "houghlines", "", "numkit:houghlines:vec");
    if (peaks.dims().cols() != 2 || peaks.dims().is3D())
        throw Error("houghlines: PEAKS must be P × 2",
                    0, 0, "houghlines", "", "numkit:houghlines:peaks");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto bw = extract_bw(BW, scratch.allocator());
    const auto th = coerce::viewDouble(theta_deg, scratch);
    const auto rh = coerce::viewDouble(rho, scratch);
    const keel::usize nPeaks = peaks.dims().rows();
    keel::Array<stem::image::BoundaryPoint> p0(nPeaks, scratch.allocator());
    stem::image::pack_boundary_points_1based(coerce::viewDouble(peaks, scratch), nPeaks, p0.as_mut_ref());

    auto segs_res = stem::image::houghlines_2d(
        keel::MatRef<keel::u8>(bw.as_ref(), BW.dims().rows(), BW.dims().cols()),
        th, rh, p0.as_ref(), fillgap, minlength, scratch.allocator());
    keel::Array<stem::image::HoughLine> segs = segs_res.is_ok()
                                                   ? keel::move(*segs_res)
                                                   : keel::Array<stem::image::HoughLine>(scratch.allocator());

    const keel::usize nL = segs.size();
    if (nL == 0) return structs::createArray(1, 0, mr);
    Value out = structs::createArray(1, nL, mr);
    keel::usize i = 0u;
    keel::for_each(segs.as_ref(), [&](const stem::image::HoughLine &seg) {
        Value p1 = Value::matrix(1, 2, ValueType::DOUBLE, mr);
        p1.dataMut<keel::f64>()[0] = seg.p1x + 1.0;
        p1.dataMut<keel::f64>()[1] = seg.p1y + 1.0;
        Value p2 = Value::matrix(1, 2, ValueType::DOUBLE, mr);
        p2.dataMut<keel::f64>()[0] = seg.p2x + 1.0;
        p2.dataMut<keel::f64>()[1] = seg.p2y + 1.0;
        structs::setField(out, i, "point1", p1);
        structs::setField(out, i, "point2", p2);
        structs::setField(out, i, "theta", Value::scalar(seg.theta, mr));
        structs::setField(out, i, "rho",   Value::scalar(seg.rho,   mr));
        ++i;
    });
    return out;
}

struct FindCirclesOut {
    Value centers;
    Value radii;
    Value metric;
};

FindCirclesOut
imfindcirclesCore(const Value &A, keel::f64 rmin, keel::f64 rmax,
                  keel::StringRef object_polarity, keel::StringRef method,
                  keel::f64 sensitivity, keel::f64 edge_threshold, keel::Allocator *mr)
{
    checkImfindcirclesArgs(A, rmin, rmax, object_polarity, method, sensitivity, edge_threshold);
    auto emptyResult = [&]() -> FindCirclesOut {
        return {Value::matrix(0, 0, ValueType::DOUBLE, mr),
                Value::matrix(0, 0, ValueType::DOUBLE, mr),
                Value::matrix(0, 0, ValueType::DOUBLE, mr)};
    };
    if (A.numel() == 0) return emptyResult();

    // Match reference grayscale conversion before calling stem::image::imfindcircles_2d.
    Value G;
    if (A.dims().is3D()) {
        G = detail::rgb2gray(A, mr);
        if (isIntegerType(G.type())) G = detail::im2single(G, mr);
    } else if (A.type() == ValueType::LOGICAL) {
        Value As = detail::im2single(A, mr);
        const keel::f64 gParams[3] = {5.0, 5.0, 1.5};
        Value gaussFilt = detail::fspecial("gaussian", keel::ArrayRef<keel::f64>(gParams, 3u), mr);
        G = detail::imfilter(As, gaussFilt, detail::PadMode::Replicate, 0.0, false, false, mr);
    } else if (isIntegerType(A.type())) {
        G = detail::im2single(A, mr);
    } else {
        G = A;
    }

    const bool useSingle = (G.type() == ValueType::SINGLE);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto gbuf = coerce::viewDouble(G, scratch);
    stem::image::FindCirclesOptions opts{};
    opts.polarity = (toLowerAscii(object_polarity) == "bright")
                        ? stem::image::CirclePolarity::Bright
                        : stem::image::CirclePolarity::Dark;
    opts.method = (toLowerAscii(method) == "phasecode")
                      ? stem::image::CircleMethod::PhaseCode
                      : stem::image::CircleMethod::TwoStage;
    opts.sensitivity = sensitivity;
    opts.edge_threshold = edge_threshold;
    opts.use_single_grad = useSingle;

    auto circles_res = stem::image::imfindcircles_2d(
        keel::MatRef<keel::f64>(gbuf, G.dims().rows(), G.dims().cols()),
        rmin, rmax, opts, scratch.allocator());
    if (!circles_res.is_ok() || circles_res->empty()) return emptyResult();
    const auto &circles = *circles_res;

    const keel::usize K = circles.size();
    Value centersOut = Value::matrix(K, 2, ValueType::DOUBLE, mr);
    Value radiiOut   = Value::matrix(K, 1, ValueType::DOUBLE, mr);
    Value metricOut  = Value::matrix(K, 1, ValueType::DOUBLE, mr);
    stem::image::unpack_circles_1based(
        circles.as_ref(),
        keel::MutArrayRef<keel::f64>(centersOut.dataMut<keel::f64>(), 2u * K),
        keel::MutArrayRef<keel::f64>(radiiOut.dataMut<keel::f64>(), K),
        keel::MutArrayRef<keel::f64>(metricOut.dataMut<keel::f64>(), K));
    return {keel::move(centersOut), keel::move(radiiOut), keel::move(metricOut)};
}

keel::String parseMethodOpt(const Value &v, keel::StringRef def)
{
    if (!v.isUnset() && v.isText()) {
        keel::String s = v.toString();
        s.to_ascii_lower_in_place();
        return s;
    }
    return keel::String::from(def);
}

} // anonymous

void imgradientxy(const Value &I, const Value &method, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const auto m = parseMethodOpt(method, "sobel");
    auto [Gx, Gy] = imgradientxyCore(I, m.as_ref(), mr);
    if (!outs.empty()) outs[0] = keel::move(Gx);
    if (outs.size() >= 2u) outs[1] = keel::move(Gy);
}

void imgradient(const Value &I, const Value &method, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const bool needDir = (outs.size() >= 2u);
    if (!method.isUnset() && !method.isEmpty() && !method.isText()) {
        auto [Gmag, Gdir] = imgradientFromGradsCore(I, method, needDir, mr);
        if (!outs.empty()) outs[0] = keel::move(Gmag);
        if (outs.size() >= 2u) outs[1] = keel::move(Gdir);
        return;
    }
    const auto m = parseMethodOpt(method, "sobel");
    auto [Gmag, Gdir] = imgradientCore(I, m.as_ref(), needDir, mr);
    if (!outs.empty()) outs[0] = keel::move(Gmag);
    if (outs.size() >= 2u) outs[1] = keel::move(Gdir);
}

void imgradientxyz(const Value &I, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const auto m = opts.empty() ? keel::String::from("sobel") : parseMethodOpt(opts[0], "sobel");
    auto [Gx, Gy, Gz] = imgradientxyzCore(I, m.as_ref(), mr);
    if (!outs.empty()) outs[0] = keel::move(Gx);
    if (outs.size() >= 2u) outs[1] = keel::move(Gy);
    if (outs.size() >= 3u) outs[2] = keel::move(Gz);
}

void imgradient3(const Value &in1, const Value &in2, const Value &in3,
                 keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!in2.isUnset() && !in3.isUnset()
        && !in1.isText() && !in2.isText() && !in3.isText()
        && in1.dims().is3D() && in2.dims().is3D() && in3.dims().is3D()) {
        auto [Gmag, Gaz, Gelev] = imgradient3FromGradsCore(in1, in2, in3, mr);
        if (!outs.empty()) outs[0] = keel::move(Gmag);
        if (outs.size() >= 2u) outs[1] = keel::move(Gaz);
        if (outs.size() >= 3u) outs[2] = keel::move(Gelev);
        return;
    }
    const auto m = parseMethodOpt(in2, "sobel");
    auto [Gmag, Gaz, Gelev] = imgradient3Core(in1, m.as_ref(), mr);
    if (!outs.empty()) outs[0] = keel::move(Gmag);
    if (outs.size() >= 2u) outs[1] = keel::move(Gaz);
    if (outs.size() >= 3u) outs[2] = keel::move(Gelev);
}

void edge(const Value &I, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 6u, "edge");
    const keel::usize nOut = keel::max(keel::usize{1u}, outs.size());
    auto res = edgeCore(I, opts, nOut, mr);
    if (!outs.empty()) outs[0] = keel::move(res.bw);
    if (outs.size() >= 2u) outs[1] = keel::move(res.thresh);
    if (outs.size() >= 3u) outs[2] = keel::move(res.gv);
    if (outs.size() >= 4u) outs[3] = keel::move(res.gh);
}

Value cornermetric(const Value &I, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::String method = keel::String::from("Harris");
    keel::f64 sensitivity = 0.04;
    Value filter_coef;

    keel::usize optStart = 0u;
    if (optStart < opts.size() && opts[optStart].isText()) {
        keel::String m = opts[optStart].toString();
        keel::String mlo = toLowerAscii(m.as_ref());
        if (m == "Harris" || m == "MinimumEigenvalue") {
            method = keel::move(m);
            ++optStart;
        } else if (mlo == "sensitivityfactor" || mlo == "filtercoefficients") {
            // Leave for NV parsing below.
        } else {
            throw Error(keel::format("cornermetric: METHOD must be 'Harris' or 'MinimumEigenvalue' (got '{}')", m),
                        0, 0, "cornermetric", "", "numkit:cornermetric:method");
        }
    }
    argcheck::ArgParser ap(opts.slice(optStart), "cornermetric", 2u + optStart);
    ap.forEachRawNvPair([&](keel::StringRef name, const Value &val) {
        const keel::String nlo = toLowerAscii(name);
        if (nlo == "filtercoefficients") filter_coef = val;
        else if (nlo == "sensitivityfactor") sensitivity = val.toScalar();
        else {
            throw Error(keel::format("cornermetric: unknown option '{}'", name),
                        0, 0, "cornermetric", "", "numkit:cornermetric:unknownNv");
        }
    }, "badNv", "badNv");

    return cornermetricCore(I, method.as_ref(), sensitivity, filter_coef, mr);
}

Value corner(const Value &I, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::String method = keel::String::from("Harris");
    keel::i32 maxN = 200;
    keel::f64 quality = 0.01;
    keel::f64 sensitivity = 0.04;
    Value filter_coef;

    keel::usize optStart = 0u;
    if (optStart < opts.size() && opts[optStart].isText()) {
        keel::String m = opts[optStart].toString();
        if (m == "Harris" || m == "MinimumEigenvalue") {
            method = keel::move(m);
            ++optStart;
        }
    }
    if (optStart < opts.size() && !opts[optStart].isText() && opts[optStart].numel() == 1u) {
        maxN = argcheck::expectedPositiveInteger(
            argcheck::expectedReal(opts[optStart], keel::as<keel::i32>(2u + optStart), "MaxNumCorners", "corner"),
            keel::as<keel::i32>(2u + optStart), "MaxNumCorners", "corner");
        ++optStart;
    }
    argcheck::ArgParser ap(opts.slice(optStart), "corner", 2u + optStart);
    ap.forEachRawNvPair([&](keel::StringRef name, const Value &val) {
        const keel::String nlo = toLowerAscii(name);
        if (nlo == "qualitylevel") quality = val.toScalar();
        else if (nlo == "sensitivityfactor") sensitivity = val.toScalar();
        else if (nlo == "filtercoefficients") filter_coef = val;
        else {
            throw Error(keel::format("corner: unknown option '{}'", name),
                        0, 0, "corner", "", "numkit:corner:unknownNv");
        }
    }, "badNv", "badNv");

    return cornerCore(I, method.as_ref(), maxN, quality, sensitivity, filter_coef, mr);
}

void hough(const Value &BW, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 5u, "hough");
    keel::f64 rho_res = 1.0;
    Value theta_deg;

    argcheck::ArgParser ap(opts, "hough", 2u);
    ap.forEachRawNvPair([&](keel::StringRef name, const Value &val) {
        const keel::String nlo = toLowerAscii(name);
        if (nlo.starts_with("rhor")) {
            rho_res = val.toScalar();
        } else if (nlo == "theta") {
            theta_deg = val;
        } else if (nlo.starts_with("thetar")) {
            const keel::f64 tr = val.toScalar();
            const keel::i32 n = keel::as<keel::i32>(keel::ceil(90.0 / tr));
            const keel::f64 step = 90.0 / keel::as<keel::f64>(n);
            const keel::usize len = keel::as<keel::usize>(2 * n);
            theta_deg = Value::matrix(1u, len, ValueType::DOUBLE, mr);
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            keel::Array<keel::i32> kIdx(len, scratch.allocator());
            keel::iota(kIdx.as_mut_ref(), -n);
            keel::transform(kIdx.as_ref(), [&](keel::i32 k) noexcept {
                return keel::as<keel::f64>(k) * step;
            }, theta_deg.spanMut<keel::f64>());
        } else {
            throw Error(keel::format("hough: unknown option '{}'", name),
                        0, 0, "hough", "", "numkit:hough:unknownNv");
        }
    }, "badNv", "badNv");

    Value H, T, R;
    houghCore(BW, rho_res, theta_deg, H, T, R, mr);
    if (!outs.empty()) outs[0] = keel::move(H);
    if (outs.size() >= 2u) outs[1] = keel::move(T);
    if (outs.size() >= 3u) outs[2] = keel::move(R);
}

Value houghpeaks(const Value &H, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 8u, "houghpeaks");
    keel::usize numpeaks = 1u;
    keel::f64 threshold = -1.0;
    keel::usize nhoodRho = 0u, nhoodTheta = 0u;
    Value theta_deg;

    keel::usize optStart = 0u;
    if (optStart < opts.size() && !opts[optStart].isText()) {
        const keel::f64 npd = opts[optStart].toScalar();
        if (!(npd > 0.0) || npd != keel::floor(npd))
            throw Error("houghpeaks: NUMPEAKS must be a positive integer",
                        0, 0, "houghpeaks", "", "numkit:houghpeaks:numpeaks");
        numpeaks = keel::as<keel::usize>(npd);
        ++optStart;
    }
    argcheck::ArgParser ap(opts.slice(optStart), "houghpeaks", 2u + optStart);
    ap.forEachRawNvPair([&](keel::StringRef name, const Value &v) {
        const keel::String nlo = toLowerAscii(name);
        if (nlo == "threshold") {
            threshold = v.toScalar();
            if (!(threshold >= 0.0))
                throw Error("houghpeaks: Threshold must be non-negative",
                            0, 0, "houghpeaks", "", "numkit:houghpeaks:threshold");
        } else if (nlo == "nhoodsize") {
            if (!v.isNumeric() || v.numel() != 2u)
                throw Error("houghpeaks: NHoodSize must be a 2-elem numeric vector",
                            0, 0, "houghpeaks", "", "numkit:houghpeaks:nhoodSize");
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const auto vv = coerce::viewDouble(v, scratch);
            const keel::f64 a = vv[0], b = vv[1];
            if (!(a > 0.0) || !(b > 0.0) || a != keel::floor(a) || b != keel::floor(b)
                || keel::as<keel::i32>(a) % 2 == 0 || keel::as<keel::i32>(b) % 2 == 0)
                throw Error("houghpeaks: NHoodSize elements must be positive odd integers",
                            0, 0, "houghpeaks", "", "numkit:houghpeaks:nhoodOdd");
            nhoodRho = keel::as<keel::usize>(a);
            nhoodTheta = keel::as<keel::usize>(b);
        } else if (nlo == "theta") {
            theta_deg = v;
        } else {
            throw Error(keel::format("houghpeaks: unknown option '{}'", name),
                        0, 0, "houghpeaks", "", "numkit:houghpeaks:unknownNv");
        }
    }, "badNv", "badNv");

    return houghpeaksCore(H, numpeaks, threshold, nhoodRho, nhoodTheta, theta_deg, mr);
}

Value houghlines(const Value &BW, const Value &theta, const Value &rho,
                 const Value &peaks, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(4u + opts.size(), 4u, 8u, "houghlines");
    keel::f64 fillgap = 20.0;
    keel::f64 minlength = 40.0;
    argcheck::ArgParser ap(opts, "houghlines", 5u);
    ap.forEachRawNvPair([&](keel::StringRef name, const Value &val) {
        const keel::String nlo = toLowerAscii(name);
        if (nlo == "fillgap") fillgap = val.toScalar();
        else if (nlo == "minlength") minlength = val.toScalar();
        else {
            throw Error(keel::format("houghlines: unknown option '{}'", name),
                        0, 0, "houghlines", "", "numkit:houghlines:unknownNv");
        }
    }, "badNv", "badNv");

    return houghlinesCore(BW, theta, rho, peaks, fillgap, minlength, mr);
}

void imfindcircles(const Value &A, const Value &radiusRange, keel::ArrayRef<Value> opts,
                   keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 10u, "imfindcircles");
    if (radiusRange.isEmpty() || !radiusRange.isNumeric() || radiusRange.isComplex() || radiusRange.numel() > 2u) {
        throw Error("imfindcircles: input 2 (radiusRange) must be a 1- or 2-element real positive numeric vector.",
                    0, 0, "imfindcircles", "", "numkit:imfindcircles:invalidRadiusRange");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto rv = coerce::viewDouble(radiusRange, scratch);
    const keel::f64 rmin = rv[0];
    const keel::f64 rmax = (radiusRange.numel() == 2u) ? rv[1] : rmin;

    keel::String object_polarity = keel::String::from("bright");
    keel::String method = keel::String::from("PhaseCode");
    keel::f64 sensitivity = 0.85;
    keel::f64 edge_threshold = -1.0;

    auto matchPrefix = [](keel::StringRef full, keel::StringRef cand) noexcept {
        return !cand.empty() && cand.size() <= full.size()
            && full.substr(0u, cand.size()).equals_ignore_ascii_case(cand);
    };

    argcheck::ArgParser ap(opts, "imfindcircles", 3u);
    ap.forEachRawNvPair([&](keel::StringRef name, const Value &val) {
        if (matchPrefix("objectpolarity", name)) {
            if (!val.isText())
                throw Error("imfindcircles: ObjectPolarity must be a string.",
                            0, 0, "imfindcircles", "", "numkit:imfindcircles:badObjectPolarity");
            object_polarity = val.toString();
        } else if (matchPrefix("method", name)) {
            if (!val.isText())
                throw Error("imfindcircles: Method must be a string.",
                            0, 0, "imfindcircles", "", "numkit:imfindcircles:badMethod");
            method = val.toString();
        } else if (matchPrefix("sensitivity", name)) {
            if (val.numel() != 1u || !val.isNumeric() || val.isComplex())
                throw Error("imfindcircles: Sensitivity must be a real numeric scalar.",
                            0, 0, "imfindcircles", "", "numkit:imfindcircles:badSensitivity");
            sensitivity = val.toScalar();
        } else if (matchPrefix("edgethreshold", name)) {
            if (val.isEmpty()) {
                edge_threshold = -1.0;
            } else if (val.numel() == 1u && val.isNumeric() && !val.isComplex()) {
                edge_threshold = val.toScalar();
            } else {
                throw Error("imfindcircles: EdgeThreshold must be a real numeric scalar or [].",
                            0, 0, "imfindcircles", "", "numkit:imfindcircles:badEdgeThreshold");
            }
        } else {
            throw Error(keel::format("imfindcircles: unrecognized parameter name '{}'.", name),
                        0, 0, "imfindcircles", "", "numkit:imfindcircles:unknownOption");
        }
    }, "badNvName", "unpairedNv");

    auto res = imfindcirclesCore(A, rmin, rmax, object_polarity.as_ref(), method.as_ref(),
                                 sensitivity, edge_threshold, mr);
    if (!outs.empty()) outs[0] = keel::move(res.centers);
    if (outs.size() >= 2u) outs[1] = keel::move(res.radii);
    if (outs.size() >= 3u) outs[2] = keel::move(res.metric);
}

} // namespace numkit::image

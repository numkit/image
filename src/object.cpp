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

namespace numkit::image {

namespace {

keel::Array<keel::f64> extract_double(const Value &V, keel::Allocator *mr)
{
    return V.toDoubleArray(mr);
}

keel::Array<keel::u8> extract_bw(const Value &BW, keel::Allocator *mr)
{
    return BW.toLogicalArray(mr);
}

stem::image::GradientMethod parse_grad_method_2d(keel::StringRef method)
{
    if (method == "prewitt")      return stem::image::GradientMethod::Prewitt;
    if (method == "central")      return stem::image::GradientMethod::Central;
    if (method == "intermediate") return stem::image::GradientMethod::Intermediate;
    return stem::image::GradientMethod::Sobel;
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
    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    Value Gx = Value::matrix(H, W, ValueType::DOUBLE, mr);
    Value Gy = Value::matrix(H, W, ValueType::DOUBLE, mr);
    if (H == 0 || W == 0) return keel::make_tuple(keel::move(Gx), keel::move(Gy));
    auto in = extract_double(I, mr);
    (void)stem::image::imgradientxy_2d(
        keel::MatRef<keel::f64>(in.as_ref(), H, W), parse_grad_method_2d(method),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(Gx.doubleDataMut(), H * W), H, W),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(Gy.doubleDataMut(), H * W), H, W));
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
        (void)stem::image::imgradientxyz_3d(
            keel::VolRef<keel::f64>(in.as_ref(), H, W, D), gm,
            keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(Gx.doubleDataMut(), N), H, W, D),
            keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(Gy.doubleDataMut(), N), H, W, D),
            keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(Gz.doubleDataMut(), N), H, W, D));
    }

    if (outT == ValueType::SINGLE) {
        auto cast_single = [&](Value &G) {
            G = Value::fromBuffer(Dims{H, W, D},
                                  keel::ArrayRef<keel::f64>(G.doubleData(), N),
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
        Gx.viewDouble(scratch), Gy.viewDouble(scratch), Gz.viewDouble(scratch),
        mag.as_mut_ref(), az.as_mut_ref(), elev.as_mut_ref());
    return keel::make_tuple(
        Value::fromBuffer(Gx.dims(), mag.as_ref(), outT, mr),
        Value::fromBuffer(Gx.dims(), az.as_ref(), outT, mr),
        Value::fromBuffer(Gx.dims(), elev.as_ref(), outT, mr));
}

keel::Tuple<Value, Value, Value>
imgradient3Core(const Value &V, keel::StringRef method, keel::Allocator *mr)
{
    auto [Gx, Gy, Gz] = imgradientxyzCore(V, method, mr);
    return imgradient3FromGradsCore(Gx, Gy, Gz, mr);
}

keel::Tuple<Value, Value>
imgradientCore(const Value &I, keel::StringRef method, keel::Allocator *mr)
{
    auto [Gx, Gy] = imgradientxyCore(I, method, mr);
    const keel::usize N = Gx.numel();
    Value Gmag = Value::matrix(Gx.dims().rows(), Gx.dims().cols(), ValueType::DOUBLE, mr);
    Value Gdir = Value::matrix(Gx.dims().rows(), Gx.dims().cols(), ValueType::DOUBLE, mr);
    stem::image::gradient2_mag_dir(
        keel::ArrayRef<keel::f64>(Gx.doubleData(), N),
        keel::ArrayRef<keel::f64>(Gy.doubleData(), N),
        keel::MutArrayRef<keel::f64>(Gmag.doubleDataMut(), N),
        keel::MutArrayRef<keel::f64>(Gdir.doubleDataMut(), N));
    return keel::make_tuple(keel::move(Gmag), keel::move(Gdir));
}

Value imgradientMagCore(const Value &I, keel::StringRef method, keel::Allocator *mr)
{
    auto [Gx, Gy] = imgradientxyCore(I, method, mr);
    const keel::usize N = Gx.numel();
    Value Gmag = Value::matrix(Gx.dims().rows(), Gx.dims().cols(), ValueType::DOUBLE, mr);
    stem::image::gradient2_mag_dir(
        keel::ArrayRef<keel::f64>(Gx.doubleData(), N),
        keel::ArrayRef<keel::f64>(Gy.doubleData(), N),
        keel::MutArrayRef<keel::f64>(Gmag.doubleDataMut(), N), {});
    return Gmag;
}

Value edgeCore(const Value &I, keel::StringRef methodRaw, keel::f64 thresh_lo, keel::f64 /*thresh_hi*/,
               keel::Allocator *mr)
{
    keel::String method = toLowerAscii(methodRaw);
    stem::image::EdgeMethod em = stem::image::EdgeMethod::Sobel;
    if      (method == "prewitt")   em = stem::image::EdgeMethod::Prewitt;
    else if (method == "roberts")   em = stem::image::EdgeMethod::Roberts;
    else if (method == "log")       em = stem::image::EdgeMethod::Log;
    else if (method == "zerocross") em = stem::image::EdgeMethod::ZeroCross;
    else if (method == "canny")     em = stem::image::EdgeMethod::Canny;

    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    Value out = Value::matrix(H, W, ValueType::LOGICAL, mr);
    if (H == 0 || W == 0) return out;
    keel::MutMatRef<keel::u8> out_ref(keel::MutArrayRef<keel::u8>(out.logicalDataMut(), H * W), H, W);
    if (I.type() == ValueType::UINT8) {
        (void)stem::image::edge_2d(
            keel::MatRef<keel::u8>(keel::ArrayRef<keel::u8>(I.uint8Data(), H * W), H, W),
            em, thresh_lo, out_ref, mr);
        return out;
    }
    if (I.type() == ValueType::DOUBLE) {
        (void)stem::image::edge_2d(
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(I.doubleData(), H * W), H, W),
            em, thresh_lo, out_ref, mr);
        return out;
    }
    auto in = extract_double(I, mr);
    (void)stem::image::edge_2d(
        keel::MatRef<keel::f64>(in.as_ref(), H, W), em, thresh_lo, out_ref, mr);
    return out;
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
        fcoef = filter_coef.viewDouble(scratch);
    }

    Value Id = detail::im2double(I, scratch.allocator());
    const keel::usize H = Id.dims().rows(), W = Id.dims().cols();
    if (H < 3 || W < 3)
        throw Error("cornermetric: image too small (need ≥ 3x3)",
                    0, 0, "cornermetric", "", "numkit:cornermetric:tooSmall");

    Value out = Value::matrix(H, W, ValueType::DOUBLE, mr);
    const auto cm = (method == "Harris") ? stem::image::CornerMethod::Harris
                                         : stem::image::CornerMethod::MinimumEigenvalue;
    (void)stem::image::cornermetric_2d(
        keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(Id.doubleData(), H * W), H, W),
        cm, sensitivity_factor, fcoef,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), H * W), H, W),
        scratch.allocator());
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
        keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(Cm.doubleData(), M * N), M, N),
        maxN, quality_level, scratch.allocator());
    keel::Array<stem::image::BoundaryPoint> peaks = peaks_res.is_ok()
                                                        ? keel::move(*peaks_res)
                                                        : keel::Array<stem::image::BoundaryPoint>(scratch.allocator());

    const keel::usize K = peaks.size();
    Value out = Value::matrix(K, 2, ValueType::DOUBLE, mr);
    stem::image::unpack_boundary_points_1based(
        peaks.as_ref(), /*col_first=*/true,
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), 2u * K));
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
    if (!stem::image::build_or_validate_hough_theta(theta_deg.viewDouble(scratch), theta))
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
        keel::copy_n(hr.accumulator.data(), hr.accumulator.size(), H_out.doubleDataMut());
    T_out = Value::fromBuffer(Dims{1u, ntheta}, theta.as_ref(), ValueType::DOUBLE, mr);
    R_out = Value::fromBuffer(Dims{1u, nrho}, hr.rho.as_ref(), ValueType::DOUBLE, mr);
}

Value houghpeaksCore(const Value &H, keel::usize numpeaks, keel::f64 threshold,
                     keel::usize nhoodRho, keel::usize nhoodTheta,
                     const Value &theta_deg, keel::Allocator *mr)
{
    internal::requireImageClass(H, "houghpeaks", "H", 1, internal::ImgClasses::DoubleOnly);
    if (H.dims().is3D())
        throw Error("houghpeaks: H must be 2-D", 0, 0, "houghpeaks", "", "numkit:houghpeaks:dim");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto theta = (theta_deg.numel() > 0u) ? theta_deg.viewDouble(scratch)
                                                : keel::ArrayRef<keel::f64>{};

    auto peaks_res = stem::image::houghpeaks_2d(
        keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(H.doubleData(), H.numel()),
                                H.dims().rows(), H.dims().cols()),
        numpeaks, threshold, nhoodRho, nhoodTheta, theta, scratch.allocator());
    keel::Array<stem::image::BoundaryPoint> peaks = peaks_res.is_ok()
                                                        ? keel::move(*peaks_res)
                                                        : keel::Array<stem::image::BoundaryPoint>(scratch.allocator());

    const keel::usize nP = peaks.size();
    Value P = Value::matrix(nP, 2, ValueType::DOUBLE, mr);
    stem::image::unpack_boundary_points_1based(
        peaks.as_ref(), /*col_first=*/false,
        keel::MutArrayRef<keel::f64>(P.doubleDataMut(), 2u * nP));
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
    const auto th = theta_deg.viewDouble(scratch);
    const auto rh = rho.viewDouble(scratch);
    const keel::usize nPeaks = peaks.dims().rows();
    keel::Array<stem::image::BoundaryPoint> p0(nPeaks, scratch.allocator());
    stem::image::pack_boundary_points_1based(peaks.viewDouble(scratch), nPeaks, p0.as_mut_ref());

    auto segs_res = stem::image::houghlines_2d(
        keel::MatRef<keel::u8>(bw.as_ref(), BW.dims().rows(), BW.dims().cols()),
        th, rh, p0.as_ref(), fillgap, minlength, scratch.allocator());
    keel::Array<stem::image::HoughLine> segs = segs_res.is_ok()
                                                   ? keel::move(*segs_res)
                                                   : keel::Array<stem::image::HoughLine>(scratch.allocator());

    const keel::usize nL = segs.size();
    if (nL == 0) return Value::structArray(1, 0, mr);
    Value out = Value::structArray(1, nL, mr);
    keel::usize i = 0u;
    keel::for_each(segs.as_ref(), [&](const stem::image::HoughLine &seg) {
        Value p1 = Value::matrix(1, 2, ValueType::DOUBLE, mr);
        p1.doubleDataMut()[0] = seg.p1x + 1.0;
        p1.doubleDataMut()[1] = seg.p1y + 1.0;
        Value p2 = Value::matrix(1, 2, ValueType::DOUBLE, mr);
        p2.doubleDataMut()[0] = seg.p2x + 1.0;
        p2.doubleDataMut()[1] = seg.p2y + 1.0;
        out.setField(i, "point1", p1);
        out.setField(i, "point2", p2);
        out.setField(i, "theta", Value::scalar(seg.theta, mr));
        out.setField(i, "rho",   Value::scalar(seg.rho,   mr));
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
    const auto gbuf = G.viewDouble(scratch);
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
        keel::MutArrayRef<keel::f64>(centersOut.doubleDataMut(), 2u * K),
        keel::MutArrayRef<keel::f64>(radiiOut.doubleDataMut(), K),
        keel::MutArrayRef<keel::f64>(metricOut.doubleDataMut(), K));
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
    const auto m = parseMethodOpt(method, "sobel");
    if (outs.size() >= 2u) {
        auto [Gmag, Gdir] = imgradientCore(I, m.as_ref(), mr);
        outs[0] = keel::move(Gmag);
        outs[1] = keel::move(Gdir);
    } else if (!outs.empty()) {
        outs[0] = imgradientMagCore(I, m.as_ref(), mr);
    }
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

Value edge(const Value &I, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 5u, "edge");
    const auto m = opts.empty() ? keel::String::from("sobel") : parseMethodOpt(opts[0], "sobel");
    keel::f64 t_lo = keel::kNaN, t_hi = keel::kNaN;
    if (opts.size() >= 2u && !opts[1].isEmpty() && !opts[1].isText()) {
        const Value &v = opts[1];
        if (!v.isNumeric())
            throw Error("edge: threshold must be numeric",
                        0, 0, "edge", "", "numkit:edge:thresh");
        if (v.numel() == 1u) {
            t_lo = v.toScalar();
        } else if (v.numel() >= 2u) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const auto vv = v.viewDouble(scratch);
            t_lo = vv[0];
            t_hi = vv[1];
        }
    }
    return edgeCore(I, m.as_ref(), t_lo, t_hi, mr);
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
            }, theta_deg.asMutArrayRef<keel::f64>());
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
            const auto vv = v.viewDouble(scratch);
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
    const auto rv = radiusRange.viewDouble(scratch);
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

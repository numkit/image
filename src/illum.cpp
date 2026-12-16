// toolboxes/image/src/color/illum.cpp
//
// Illumination estimation (illumwhite / illumgray / illumpca) and perceptual
// color difference (imcolordiff), delegating numerical kernels to stem::image.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <stem/image.h>

#include <numkit/image.hpp>
#include "image_internal.hpp"

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::image {

namespace {

void validate_image_and_mask(const Value &A, const Value &mask,
                             keel::usize &H, keel::usize &W,
                             keel::Array<keel::u8> &maskFlat,
                             keel::Allocator *alloc,
                             keel::StringRef fn)
{
    if (!A.dims().is3D() || A.dims().pages() != 3)
        throw Error(keel::format("{}: input must be H×W×3", fn),
                    0, 0, fn, "", "numkit:image:shape");
    H = A.dims().rows();
    W = A.dims().cols();
    if (mask.isEmpty()) {
        maskFlat.clear();
        return;
    }
    const auto &md = mask.dims();
    if (md.rows() != H || md.cols() != W || md.pages() > 1)
        throw Error(keel::format("{}: Mask must be H×W matching the image", fn),
                    0, 0, fn, "", "numkit:image:maskShape");
    maskFlat = coerce::toLogicalArray(mask, alloc);
}

keel::usize count_selected(keel::usize npix, keel::ArrayRef<keel::u8> mask)
{
    if (mask.empty()) return npix;
    return stem::image::count_nonzero_u8(mask);
}

Value make_row3(stem::image::Color3 c, keel::Allocator *mr)
{
    Value out = Value::matrix(1, 3, ValueType::DOUBLE, mr);
    out.dataMut<keel::f64>()[0] = c.c0;
    out.dataMut<keel::f64>()[1] = c.c1;
    out.dataMut<keel::f64>()[2] = c.c2;
    return out;
}

void parse_illum_nv(argcheck::ArgParser &ap, bool allow_norm, Value &mask,
                    keel::f64 &norm_exp, keel::StringRef fn)
{
    ap.forEachRawNvPair([&](keel::StringRef name, const Value &val) {
        if (name.equals_ignore_ascii_case("mask")) {
            mask = val;
        } else if (allow_norm && name.equals_ignore_ascii_case("norm")) {
            norm_exp = val.toScalar();
        } else {
            throw Error(keel::format("{}: unknown option '{}'", fn, name),
                        0, 0, fn, "", "numkit:image:unknownNvArg");
        }
    }, "badNvArg", "unpairedNv");
}

Value illumwhite_compute(const Value &A, keel::f64 P, const Value &mask,
                         keel::Allocator *mr)
{
    if (P < 0.0 || P >= 100.0)
        throw Error("illumwhite: percentile must satisfy 0 <= P < 100",
                    0, 0, "illumwhite", "", "numkit:illumwhite:percentile");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::usize H = 0, W = 0;
    keel::Array<keel::u8> maskFlat(scratch.allocator());
    validate_image_and_mask(A, mask, H, W, maskFlat, scratch.allocator(), "illumwhite");
    if (H == 0 || W == 0)
        throw Error("illumwhite: image is empty",
                    0, 0, "illumwhite", "", "numkit:illumwhite:empty");
    const keel::usize npix = H * W;
    if (count_selected(npix, maskFlat.as_ref()) == 0)
        throw Error("illumwhite: no pixels selected by Mask",
                    0, 0, "illumwhite", "", "numkit:illumwhite:emptyMask");

    const Value aD = (A.type() == ValueType::DOUBLE) ? A : detail::im2double(A, scratch.allocator());
    const auto av = coerce::viewDouble(aD, scratch);
    const auto res = stem::image::illumwhite_planar(
        av.slice(0u, npix), av.slice(npix, npix), av.slice(2u * npix, npix),
        maskFlat.as_ref(), P, scratch.allocator());
    return make_row3(res.value_or(stem::image::Color3{}), mr);
}

Value illumgray_compute(const Value &A, keel::ArrayRef<keel::f64> P,
                        const Value &mask, keel::f64 norm_exp,
                        keel::Allocator *mr)
{
    keel::f64 p_lo = 1.0, p_hi = 1.0;
    if (P.size() == 1) {
        p_lo = P[0]; p_hi = P[0];
    } else if (P.size() == 2) {
        p_lo = P[0]; p_hi = P[1];
    } else if (!P.empty()) {
        throw Error("illumgray: percentile must be scalar or 2-vector",
                    0, 0, "illumgray", "", "numkit:illumgray:percentile");
    }
    if (p_lo < 0.0 || p_lo >= 100.0 || p_hi < 0.0 || p_hi >= 100.0
        || p_lo + p_hi > 100.0)
        throw Error("illumgray: percentiles must satisfy 0 <= P < 100 and "
                    "p_lo + p_hi <= 100",
                    0, 0, "illumgray", "", "numkit:illumgray:percentile");
    if (!(norm_exp > 0.0))
        throw Error("illumgray: Norm must be a positive scalar",
                    0, 0, "illumgray", "", "numkit:illumgray:norm");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::usize H = 0, W = 0;
    keel::Array<keel::u8> maskFlat(scratch.allocator());
    validate_image_and_mask(A, mask, H, W, maskFlat, scratch.allocator(), "illumgray");
    if (H == 0 || W == 0)
        throw Error("illumgray: image is empty",
                    0, 0, "illumgray", "", "numkit:illumgray:empty");
    const keel::usize npix = H * W;
    const keel::usize nsel = count_selected(npix, maskFlat.as_ref());
    if (nsel == 0)
        throw Error("illumgray: no pixels selected by Mask",
                    0, 0, "illumgray", "", "numkit:illumgray:emptyMask");
    const keel::usize k_lo = keel::as<keel::usize>(keel::floor(p_lo * 0.01 * keel::as<keel::f64>(nsel)));
    const keel::usize k_hi = keel::as<keel::usize>(keel::floor(p_hi * 0.01 * keel::as<keel::f64>(nsel)));
    if (k_lo + k_hi >= nsel)
        throw Error("illumgray: percentiles trim all pixels",
                    0, 0, "illumgray", "", "numkit:illumgray:emptyTrim");

    const Value aD = (A.type() == ValueType::DOUBLE) ? A : detail::im2double(A, scratch.allocator());
    const auto av = coerce::viewDouble(aD, scratch);
    const auto res = stem::image::illumgray_planar(
        av.slice(0u, npix), av.slice(npix, npix), av.slice(2u * npix, npix),
        maskFlat.as_ref(), p_lo, p_hi, norm_exp, scratch.allocator());
    return make_row3(res.value_or(stem::image::Color3{}), mr);
}

Value illumpca_compute(const Value &A, keel::f64 P, const Value &mask,
                       keel::Allocator *mr)
{
    if (!(P > 0.0) || P > 50.0)
        throw Error("illumpca: percentage must satisfy 0 < P <= 50",
                    0, 0, "illumpca", "", "numkit:illumpca:percentage");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::usize H = 0, W = 0;
    keel::Array<keel::u8> maskFlat(scratch.allocator());
    validate_image_and_mask(A, mask, H, W, maskFlat, scratch.allocator(), "illumpca");
    if (H == 0 || W == 0)
        throw Error("illumpca: image is empty",
                    0, 0, "illumpca", "", "numkit:illumpca:empty");
    const keel::usize npix = H * W;
    if (count_selected(npix, maskFlat.as_ref()) == 0)
        throw Error("illumpca: no pixels selected by Mask",
                    0, 0, "illumpca", "", "numkit:illumpca:emptyMask");

    if (A.type() == ValueType::SINGLE) {
        const keel::f32 *sp = A.data<keel::f32>();
        const auto res = stem::image::illumpca_planar_f32(
            keel::ArrayRef<keel::f32>(sp, npix),
            keel::ArrayRef<keel::f32>(sp + npix, npix),
            keel::ArrayRef<keel::f32>(sp + 2u * npix, npix),
            maskFlat.as_ref(), P, scratch.allocator());
        if (!res.is_ok())
            throw Error("illumpca: image contains Inf or NaN",
                        0, 0, "illumpca", "", "numkit:illumpca:nonfinite");
        return make_row3(*res, mr);
    }
    const Value aD = detail::im2double(A, scratch.allocator());
    const auto av = coerce::viewDouble(aD, scratch);
    const auto res = stem::image::illumpca_planar(
        av.slice(0u, npix), av.slice(npix, npix), av.slice(2u * npix, npix),
        maskFlat.as_ref(), P, scratch.allocator());
    if (!res.is_ok())
        throw Error("illumpca: image contains Inf or NaN",
                    0, 0, "illumpca", "", "numkit:illumpca:nonfinite");
    return make_row3(*res, mr);
}

Value imcolordiff_compute(const Value &I1, const Value &I2,
                          keel::StringRef standard, bool is_input_lab,
                          keel::f64 kL, keel::f64 kC, keel::f64 kH,
                          keel::f64 K1, keel::f64 K2, keel::Allocator *mr)
{
    const bool is_2000 = standard.equals_ignore_ascii_case("ciede2000") ||
                         standard.equals_ignore_ascii_case("cie2000");
    if (!is_2000 && !standard.equals_ignore_ascii_case("cie94"))
        throw Error("imcolordiff: Standard must be 'CIE94' or 'CIEDE2000'",
                    0, 0, "imcolordiff", "", "numkit:imcolordiff:standard");
    if (!(kL > 0.0) || !(kC > 0.0) || !(kH > 0.0)
        || !(K1 > 0.0) || !(K2 > 0.0))
        throw Error("imcolordiff: kL, kC, kH, K1, K2 must all be positive",
                    0, 0, "imcolordiff", "", "numkit:imcolordiff:weights");

    const auto &d1 = I1.dims();
    const auto &d2 = I2.dims();
    keel::usize out_h = 0, out_w = 0;
    if (!d1.is3D() && !d2.is3D()) {
        if (d1.cols() != 3 || d2.cols() != 3 || d1.rows() != d2.rows())
            throw Error("imcolordiff: c-by-3 inputs must have matching rows",
                        0, 0, "imcolordiff", "", "numkit:imcolordiff:size");
        out_h = d1.rows();
        out_w = 1;
    } else if (d1.is3D() && d2.is3D()) {
        if (d1.pages() != 3 || d2.pages() != 3
            || d1.rows() != d2.rows() || d1.cols() != d2.cols())
            throw Error("imcolordiff: H-by-W-by-3 inputs must match in size",
                        0, 0, "imcolordiff", "", "numkit:imcolordiff:size");
        out_h = d1.rows();
        out_w = d1.cols();
    } else {
        throw Error("imcolordiff: I1 and I2 must both be c-by-3 or H-by-W-by-3",
                    0, 0, "imcolordiff", "", "numkit:imcolordiff:size");
    }

    const bool to_double = (I1.type() == ValueType::DOUBLE)
                        || (I2.type() == ValueType::DOUBLE);
    Value A = to_double ? detail::im2double(I1, mr) : detail::im2single(I1, mr);
    Value B = to_double ? detail::im2double(I2, mr) : detail::im2single(I2, mr);
    if (!is_input_lab) {
        A = detail::rgb2lab(A, mr);
        B = detail::rgb2lab(B, mr);
    }

    const keel::usize N = out_h * out_w;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto av = coerce::viewDouble(A, scratch);
    const auto bv = coerce::viewDouble(B, scratch);

    keel::Array<keel::f64> diff(N, 0.0, scratch.allocator());
    const auto std_enum = is_2000 ? stem::image::ColorDiffStandard::Ciede2000
                                  : stem::image::ColorDiffStandard::Cie94;
    keel::discard(stem::image::colordiff_lab_planar(
        av.slice(0u, N), av.slice(N, N), av.slice(2u * N, N),
        bv.slice(0u, N), bv.slice(N, N), bv.slice(2u * N, N),
        std_enum, kL, kC, kH, K1, K2, diff.as_mut_ref()));

    return fromBuffer(Dims{out_h, out_w}, diff.as_ref(),
                             to_double ? ValueType::DOUBLE : ValueType::SINGLE, mr);
}

} // anonymous

Value illumwhite(const Value &A, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 4u, "illumwhite");
    keel::f64 P = 1.0;
    argcheck::ArgParser ap(opts, "illumwhite", 2u);
    if (const Value *pVal = ap.consumePositionalNonText(); pVal)
        P = pVal->toScalar();
    Value mask = Value::Empty;
    keel::f64 dummy_norm = 1.0;
    parse_illum_nv(ap, false, mask, dummy_norm, "illumwhite");
    return illumwhite_compute(A, P, mask, mr);
}

Value illumpca(const Value &A, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 4u, "illumpca");
    keel::f64 P = 3.5;
    argcheck::ArgParser ap(opts, "illumpca", 2u);
    if (const Value *pVal = ap.consumePositionalNonText(); pVal)
        P = pVal->toScalar();
    Value mask = Value::Empty;
    keel::f64 dummy_norm = 1.0;
    parse_illum_nv(ap, false, mask, dummy_norm, "illumpca");
    return illumpca_compute(A, P, mask, mr);
}

Value illumgray(const Value &A, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 6u, "illumgray");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> P(scratch.allocator());
    argcheck::ArgParser ap(opts, "illumgray", 2u);
    if (const Value *pVal = ap.consumePositionalNonText(); pVal) {
        if (!pVal->isNumeric())
            throw Error("illumgray: percentile must be a numeric scalar or 2-vector",
                        0, 0, "illumgray", "", "numkit:illumgray:percentile");
        const keel::usize n = pVal->numel();
        if (n == 1u) {
            P.push_back(pVal->toScalar());
        } else if (n == 2u) {
            const auto pv = coerce::viewDouble(*pVal, scratch);
            P.push_back(pv[0]);
            P.push_back(pv[1]);
        } else if (n != 0u) {
            throw Error("illumgray: percentile must be scalar or 2-vector",
                        0, 0, "illumgray", "", "numkit:illumgray:percentile");
        }
    }
    Value mask = Value::Empty;
    keel::f64 norm_exp = 1.0;
    parse_illum_nv(ap, true, mask, norm_exp, "illumgray");
    return illumgray_compute(A, P.as_ref(), mask, norm_exp, mr);
}

Value imcolordiff(const Value &I1, const Value &I2, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::String standard = keel::String::from("CIE94");
    bool is_input_lab = false;
    keel::f64 kL = 1.0, kC = 1.0, kH = 1.0, K1 = 0.045, K2 = 0.015;
    argcheck::ArgParser ap(opts, "imcolordiff", 3u);
    ap.forEachRawNvPair([&](keel::StringRef name, const Value &val) {
        if      (name.equals_ignore_ascii_case("standard"))   standard     = val.toString();
        else if (name.equals_ignore_ascii_case("isinputlab")) is_input_lab = (val.toScalar() != 0.0);
        else if (name.equals_ignore_ascii_case("kl"))         kL = val.toScalar();
        else if (name.equals_ignore_ascii_case("kc"))         kC = val.toScalar();
        else if (name.equals_ignore_ascii_case("kh"))         kH = val.toScalar();
        else if (name.equals_ignore_ascii_case("k1"))         K1 = val.toScalar();
        else if (name.equals_ignore_ascii_case("k2"))         K2 = val.toScalar();
        else
            throw Error(keel::format("imcolordiff: unknown option '{}'", name),
                        0, 0, "imcolordiff", "", "numkit:imcolordiff:unknownNv");
    }, "badNvArg", "unpaired");
    return imcolordiff_compute(I1, I2, standard.as_ref(), is_input_lab, kL, kC, kH, K1, K2, mr);
}

} // namespace numkit::image

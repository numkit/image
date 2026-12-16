// toolboxes/image/src/color/color.cpp
//
// Colour-space conversions. Portable scalar implementation; SIMD
// optimisation deferred to a later phase.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/algo.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/math.h>
#include <keel/ref.h>
#include <stem/image.h>
#include <keel/string.h>
#include <numkit/image.hpp>
#include "type_gates.hpp"
#include "image_internal.hpp"

#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

#include <keel/static_array.h>


namespace numkit::image {

Value lab2double(const Value &lab, keel::Allocator *mr);
Value xyz2double(const Value &xyz, keel::ArrayRef<Value> opts, keel::Allocator *mr);

namespace {

// Detect input layout: returns (H, W, P) where P is 3, and a triple of
// strides (s_pix, s_chan) so that x[pix_idx, chan] = data[pix_idx*s_pix
// + chan*s_chan]. Supports H×W×3 (s_pix=1, s_chan=H*W) and N×3 colormap
// (s_pix=1, s_chan=N).
struct Layout {
    keel::usize H, W, npix, s_pix, s_chan;
    bool is_3d;
};

Layout detect_layout(const Value &x, keel::StringRef fn) {
    const auto &d = x.dims();
    Layout lay{};
    if (d.is3D() && d.pages() == 3) {
        lay.H = d.rows(); lay.W = d.cols();
        lay.npix = lay.H * lay.W;
        lay.s_pix = 1;
        lay.s_chan = lay.npix;
        lay.is_3d = true;
    } else if (!d.is3D() && d.cols() == 3) {
        lay.H = d.rows(); lay.W = 1;
        lay.npix = d.rows();
        lay.s_pix = 1;
        lay.s_chan = lay.npix;
        lay.is_3d = false;
    } else {
        throw Error(keel::format("{}: input must be H×W×3 or N×3", fn),
                    0, 0, fn, "", keel::format("numkit:{}:size", fn));
    }
    return lay;
}

Value alloc_out_double(const Layout &lay, keel::Allocator *mr) {
    if (lay.is_3d) return Value::matrix3d(lay.H, lay.W, 3, ValueType::DOUBLE, mr);
    return Value::matrix(lay.H, 3, ValueType::DOUBLE, mr);
}

template <typename PlanarFn>
Value planar_transform_unit(const Value &x, keel::StringRef fn, PlanarFn planar_fn,
                            keel::Allocator *mr) {
    auto lay = detect_layout(x, fn);
    Value out = alloc_out_double(lay, mr);
    if (lay.npix == 0) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value u = detail::im2double(x, scratch.allocator());
    const keel::f64 *ud = u.data<keel::f64>();
    keel::f64 *od = out.dataMut<keel::f64>();
    const keel::usize n = lay.npix;
    keel::discard(planar_fn(keel::ArrayRef<keel::f64>(ud + 0 * n, n),
                    keel::ArrayRef<keel::f64>(ud + 1 * n, n),
                    keel::ArrayRef<keel::f64>(ud + 2 * n, n),
                    keel::MutArrayRef<keel::f64>(od + 0 * n, n),
                    keel::MutArrayRef<keel::f64>(od + 1 * n, n),
                    keel::MutArrayRef<keel::f64>(od + 2 * n, n)));
    return out;
}

template <typename PlanarFn>
Value planar_transform_raw(const Value &x, keel::StringRef fn, PlanarFn planar_fn,
                           keel::Allocator *mr) {
    auto lay = detect_layout(x, fn);
    Value out = alloc_out_double(lay, mr);
    if (lay.npix == 0) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    keel::f64 *od = out.dataMut<keel::f64>();
    const keel::usize n = lay.npix;
    keel::discard(planar_fn(xv.slice(0 * n, n), xv.slice(1 * n, n), xv.slice(2 * n, n),
                    keel::MutArrayRef<keel::f64>(od + 0 * n, n),
                    keel::MutArrayRef<keel::f64>(od + 1 * n, n),
                    keel::MutArrayRef<keel::f64>(od + 2 * n, n)));
    return out;
}

void checkColorLayoutArgs(const Value &x, keel::StringRef fn) {
    keel::discard(detect_layout(x, fn));
}

Value finalize_class(const Value &res01, ValueType cls, keel::Allocator *mr) {
    if (cls == ValueType::DOUBLE) return res01;
    if (cls == ValueType::SINGLE)
        return fromBuffer(res01.dims(), res01.span<keel::f64>(), ValueType::SINGLE, mr);
    if (cls == ValueType::UINT8)  return detail::im2uint8(res01, mr);
    if (cls == ValueType::UINT16) return detail::im2uint16(res01, mr);
    if (cls == ValueType::INT16)  return im2int16(res01, mr);
    return res01;
}

Value build_colormap_value(stem::image::ColormapKind kind, keel::i32 n, keel::Allocator *mr) {
    if (n <= 0) return Value::matrix(0, 3, ValueType::DOUBLE, mr);
    const keel::usize nu = keel::as<keel::usize>(n);
    Value out = Value::matrix(nu, 3, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::discard(stem::image::generate_colormap(
        kind,
        keel::MutMatRef<keel::f64>(out.spanMut<keel::f64>(), nu, 3u),
        scratch.allocator()));
    return out;
}

enum class CieInputKind : keel::u8 {
    RgbUnit = 0u,
    XyzRaw,
    LabRaw
};

struct CieOpts {
    stem::image::RgbColorSpace cs = stem::image::RgbColorSpace::Srgb;
    keel::f64 wp[3] = {0.95047, 1.0, 1.08883}; // D65 default
    bool hasOutType = false;
    ValueType outType = ValueType::DOUBLE;
};

stem::image::RgbColorSpace parseColorSpaceOpt(const Value &v, keel::StringRef fn,
                                              bool allowLinearRgb, bool allowProPhoto)
{
    if (!v.isText())
        throw Error(keel::format("{}: ColorSpace must be a string", fn),
                    0, 0, fn, "", keel::format("numkit:{}:colorspace", fn));
    const keel::String s = v.toString();
    if (s.equals_ignore_ascii_case("srgb")) return stem::image::RgbColorSpace::Srgb;
    if (s.equals_ignore_ascii_case("adobe-rgb-1998")) return stem::image::RgbColorSpace::AdobeRgb1998;
    if (allowProPhoto && s.equals_ignore_ascii_case("prophoto-rgb")) return stem::image::RgbColorSpace::ProPhotoRgb;
    if (allowLinearRgb && s.equals_ignore_ascii_case("linear-rgb")) return stem::image::RgbColorSpace::LinearRgb;
    throw Error(keel::format("{}: invalid ColorSpace '{}'", fn, s.as_ref()),
                0, 0, fn, "", keel::format("numkit:{}:colorspace", fn));
}

bool lookupNamedWhitepoint(keel::StringRef illum, keel::f64 wp[3])
{
    if (illum.equals_ignore_ascii_case("a"))   { wp[0] = 1.0985; wp[1] = 1.0; wp[2] = 0.3558; return true; }
    if (illum.equals_ignore_ascii_case("c"))   { wp[0] = 0.9807; wp[1] = 1.0; wp[2] = 1.1823; return true; }
    if (illum.equals_ignore_ascii_case("d50")) { wp[0] = 0.96419865576090109; wp[1] = 1.0; wp[2] = 0.82511648321920425; return true; }
    if (illum.equals_ignore_ascii_case("d55")) { wp[0] = 0.9568; wp[1] = 1.0; wp[2] = 0.9214; return true; }
    if (illum.equals_ignore_ascii_case("d65")) { wp[0] = 0.95047; wp[1] = 1.0; wp[2] = 1.08883; return true; }
    if (illum.equals_ignore_ascii_case("e"))   { wp[0] = 1.0; wp[1] = 1.0; wp[2] = 1.0; return true; }
    if (illum.empty() || illum.equals_ignore_ascii_case("icc")) {
        wp[0] = 0.96420288085938; wp[1] = 1.0; wp[2] = 0.82489013671875;
        return true;
    }
    return false;
}

void parseWhitepointVal(const Value &v, keel::StringRef fn, keel::f64 wp[3])
{
    if (v.isText()) {
        const keel::String s = v.toString();
        if (!s.empty() && lookupNamedWhitepoint(s.as_ref(), wp)) return;
        throw Error(keel::format("{}: invalid WhitePoint '{}'", fn, s.as_ref()),
                    0, 0, fn, "", keel::format("numkit:{}:whitepoint", fn));
    }
    if (!v.isNumeric() || v.isComplex() || v.numel() != 3u)
        throw Error(keel::format("{}: WhitePoint must be a name or 3-element numeric vector", fn),
                    0, 0, fn, "", keel::format("numkit:{}:whitepoint", fn));
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    const auto wv = coerce::viewDouble(v, scratch);
    if (!keel::is_finite(wv[0]) || !keel::is_finite(wv[1]) || !keel::is_finite(wv[2]) ||
        wv[0] <= 0.0 || wv[1] <= 0.0 || wv[2] <= 0.0) {
        throw Error(keel::format("{}: WhitePoint must be finite and positive", fn),
                    0, 0, fn, "", keel::format("numkit:{}:whitepoint", fn));
    }
    wp[0] = wv[0]; wp[1] = wv[1]; wp[2] = wv[2];
}

ValueType parseOutputTypeOpt(const Value &v, keel::StringRef fn)
{
    if (!v.isText())
        throw Error(keel::format("{}: OutputType must be a string", fn),
                    0, 0, fn, "", keel::format("numkit:{}:outputtype", fn));
    const keel::String s = v.toString();
    if (s.equals_ignore_ascii_case("double")) return ValueType::DOUBLE;
    if (s.equals_ignore_ascii_case("single")) return ValueType::SINGLE;
    if (s.equals_ignore_ascii_case("uint8"))  return ValueType::UINT8;
    if (s.equals_ignore_ascii_case("uint16")) return ValueType::UINT16;
    throw Error(keel::format("{}: invalid OutputType '{}'", fn, s.as_ref()),
                0, 0, fn, "", keel::format("numkit:{}:outputtype", fn));
}

CieOpts parseCieOpts(keel::ArrayRef<Value> opts, keel::StringRef fn,
                     bool allowColorSpace, bool allowWhitePoint,
                     bool allowOutputType, bool allowLinearRgb, bool allowProPhoto)
{
    CieOpts res;
    if (opts.empty()) return res;
    argcheck::ArgParser ap(opts, fn, 2);
    ap.forEachRawNvPair([&](keel::StringRef key, const Value &val) {
        if (allowColorSpace && key.equals_ignore_ascii_case("colorspace")) {
            res.cs = parseColorSpaceOpt(val, fn, allowLinearRgb, allowProPhoto);
        } else if (allowWhitePoint && key.equals_ignore_ascii_case("whitepoint")) {
            parseWhitepointVal(val, fn, res.wp);
        } else if (allowOutputType && key.equals_ignore_ascii_case("outputtype")) {
            res.hasOutType = true;
            res.outType = parseOutputTypeOpt(val, fn);
        } else {
            throw Error(keel::format("{}: unrecognized parameter '{}'", fn, key),
                        0, 0, fn, "", keel::format("numkit:{}:param", fn));
        }
    });
    return res;
}

template <typename Fn>
Value runCiePlanarTransform(const Value &x, keel::StringRef fn, CieInputKind kind,
                            const CieOpts &cfg, Fn &&kernel, keel::Allocator *mr)
{
    if (!x.isNumeric() || x.isComplex())
        throw Error(keel::format("{}: input must be a real numeric array", fn),
                    0, 0, fn, "", keel::format("numkit:{}:type", fn));
    auto lay = detect_layout(x, fn);
    const ValueType outType = cfg.hasOutType
        ? cfg.outType
        : ((x.type() == ValueType::SINGLE) ? ValueType::SINGLE : ValueType::DOUBLE);

    if (lay.npix == 0u) {
        Value emptyD = alloc_out_double(lay, mr);
        return finalize_class(emptyD, outType, mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value inD;
    if (kind == CieInputKind::RgbUnit) {
        inD = (x.type() == ValueType::DOUBLE) ? x : detail::im2double(x, scratch.allocator());
    } else if (kind == CieInputKind::LabRaw) {
        if (x.type() == ValueType::DOUBLE) inD = x;
        else if (x.type() == ValueType::UINT8 || x.type() == ValueType::UINT16)
            inD = lab2double(x, scratch.allocator());
        else
            inD = fromBuffer(x.dims(), coerce::viewDouble(x, scratch), ValueType::DOUBLE, scratch.allocator());
    } else {
        if (x.type() == ValueType::DOUBLE) inD = x;
        else if (x.type() == ValueType::UINT16)
            inD = xyz2double(x, {}, scratch.allocator());
        else
            inD = fromBuffer(x.dims(), coerce::viewDouble(x, scratch), ValueType::DOUBLE, scratch.allocator());
    }

    Value outD = alloc_out_double(lay, scratch.allocator());
    const keel::f64 *id = inD.data<keel::f64>();
    keel::f64 *od = outD.dataMut<keel::f64>();
    const keel::usize n = lay.npix;
    keel::discard(kernel(
        keel::ArrayRef<keel::f64>(id + 0u * n, n),
        keel::ArrayRef<keel::f64>(id + 1u * n, n),
        keel::ArrayRef<keel::f64>(id + 2u * n, n),
        keel::MutArrayRef<keel::f64>(od + 0u * n, n),
        keel::MutArrayRef<keel::f64>(od + 1u * n, n),
        keel::MutArrayRef<keel::f64>(od + 2u * n, n)));

    if (outType == ValueType::DOUBLE) {
        Value out = alloc_out_double(lay, mr);
        keel::copy_n(od, 3u * n, out.dataMut<keel::f64>());
        return out;
    }
    return finalize_class(outD, outType, mr);
}

} // anonymous

namespace detail {

Value rgb2lab(const Value &x, keel::Allocator *mr) {
    CieOpts cfg;
    return runCiePlanarTransform(
        x, "rgb2lab", CieInputKind::RgbUnit, cfg,
        [&](keel::ArrayRef<keel::f64> r, keel::ArrayRef<keel::f64> g, keel::ArrayRef<keel::f64> b,
            keel::MutArrayRef<keel::f64> l, keel::MutArrayRef<keel::f64> a, keel::MutArrayRef<keel::f64> b2) {
            return stem::image::rgb_to_lab_planar_ex(r, g, b, cfg.cs, cfg.wp, l, a, b2);
        }, mr);
}

Value lab2rgb(const Value &x, keel::Allocator *mr) {
    CieOpts cfg;
    return runCiePlanarTransform(
        x, "lab2rgb", CieInputKind::LabRaw, cfg,
        [&](keel::ArrayRef<keel::f64> l, keel::ArrayRef<keel::f64> a, keel::ArrayRef<keel::f64> b,
            keel::MutArrayRef<keel::f64> r, keel::MutArrayRef<keel::f64> g, keel::MutArrayRef<keel::f64> b2) {
            return stem::image::lab_to_rgb_planar_ex(l, a, b, cfg.cs, cfg.wp, r, g, b2);
        }, mr);
}

} // namespace detail

namespace {

keel::i32 parseColormapLen(const Value &n, keel::StringRef fn) {
    if (n.isUnset() || n.isEmpty()) return 256;
    if (n.numel() != 1u)
        throw Error(keel::format("{}: N must be a scalar integer", fn),
                    0, 0, fn, "", keel::format("numkit:{}:n", fn));
    const keel::f64 d = n.toScalar();
    if (!keel::is_finite(d) || d != keel::floor(d))
        throw Error(keel::format("{}: N must be a scalar integer", fn),
                    0, 0, fn, "", keel::format("numkit:{}:n", fn));
    return keel::as<keel::i32>(d);
}

} // anonymous

Value rgb2hsv(const Value &x, keel::ArrayRef<Value> /*opts*/, keel::Allocator *mr) {
    Value outD = planar_transform_unit(x, "rgb2hsv", stem::image::rgb_to_hsv_planar, mr);
    if (x.type() == ValueType::SINGLE)
        return fromBuffer(outD.dims(), outD.span<keel::f64>(), ValueType::SINGLE, mr);
    return outD;
}

Value hsv2rgb(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr) {
    argcheck::checkNargin(1u + opts.size(), 1u, 3u, "hsv2rgb");
    Value outD = planar_transform_raw(x, "hsv2rgb", stem::image::hsv_to_rgb_planar, mr);
    if (x.type() == ValueType::SINGLE)
        return fromBuffer(outD.dims(), outD.span<keel::f64>(), ValueType::SINGLE, mr);
    return outD;
}

Value rgb2ntsc(const Value &x, keel::Allocator *mr) {
    return planar_transform_unit(x, "rgb2ntsc", stem::image::rgb_to_ntsc_planar, mr);
}

Value ntsc2rgb(const Value &x, keel::Allocator *mr) {
    return planar_transform_raw(x, "ntsc2rgb", stem::image::ntsc_to_rgb_planar, mr);
}

Value rgb2ycbcr(const Value &x, keel::Allocator *mr) {
    Value res = planar_transform_unit(x, "rgb2ycbcr", stem::image::rgb_to_ycbcr_planar, mr);
    return finalize_class(res, x.type(), mr);
}

Value ycbcr2rgb(const Value &x, keel::Allocator *mr) {
    checkColorLayoutArgs(x, "ycbcr2rgb");
    const ValueType cls = x.type();
    const bool isInt = (cls == ValueType::UINT8 || cls == ValueType::UINT16
                        || cls == ValueType::INT16);
    Value src = isInt ? detail::im2double(x, mr) : x;
    Value res = planar_transform_raw(src, "ycbcr2rgb", stem::image::ycbcr_to_rgb_planar, mr);
    return finalize_class(res, cls, mr);
}

Value rgb2xyz(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr) {
    argcheck::checkNargin(1u + opts.size(), 1u, 5u, "rgb2xyz");
    const CieOpts cfg = parseCieOpts(opts, "rgb2xyz", true, true, false, true, true);
    return runCiePlanarTransform(
        x, "rgb2xyz", CieInputKind::RgbUnit, cfg,
        [&](keel::ArrayRef<keel::f64> r, keel::ArrayRef<keel::f64> g, keel::ArrayRef<keel::f64> b,
            keel::MutArrayRef<keel::f64> ox, keel::MutArrayRef<keel::f64> oy, keel::MutArrayRef<keel::f64> oz) {
            return stem::image::rgb_to_xyz_planar_ex(r, g, b, cfg.cs, cfg.wp, ox, oy, oz);
        }, mr);
}

Value xyz2rgb(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr) {
    argcheck::checkNargin(1u + opts.size(), 1u, 7u, "xyz2rgb");
    const CieOpts cfg = parseCieOpts(opts, "xyz2rgb", true, true, true, true, true);
    return runCiePlanarTransform(
        x, "xyz2rgb", CieInputKind::XyzRaw, cfg,
        [&](keel::ArrayRef<keel::f64> ix, keel::ArrayRef<keel::f64> iy, keel::ArrayRef<keel::f64> iz,
            keel::MutArrayRef<keel::f64> r, keel::MutArrayRef<keel::f64> g, keel::MutArrayRef<keel::f64> b) {
            return stem::image::xyz_to_rgb_planar_ex(ix, iy, iz, cfg.cs, cfg.wp, r, g, b);
        }, mr);
}

Value xyz2lab(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr) {
    argcheck::checkNargin(1u + opts.size(), 1u, 3u, "xyz2lab");
    const CieOpts cfg = parseCieOpts(opts, "xyz2lab", false, true, false, false, false);
    return runCiePlanarTransform(
        x, "xyz2lab", CieInputKind::XyzRaw, cfg,
        [&](keel::ArrayRef<keel::f64> ix, keel::ArrayRef<keel::f64> iy, keel::ArrayRef<keel::f64> iz,
            keel::MutArrayRef<keel::f64> l, keel::MutArrayRef<keel::f64> a, keel::MutArrayRef<keel::f64> b) {
            return stem::image::xyz_to_lab_planar_ex(ix, iy, iz, cfg.wp, l, a, b);
        }, mr);
}

Value lab2xyz(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr) {
    argcheck::checkNargin(1u + opts.size(), 1u, 3u, "lab2xyz");
    const CieOpts cfg = parseCieOpts(opts, "lab2xyz", false, true, false, false, false);
    return runCiePlanarTransform(
        x, "lab2xyz", CieInputKind::LabRaw, cfg,
        [&](keel::ArrayRef<keel::f64> l, keel::ArrayRef<keel::f64> a, keel::ArrayRef<keel::f64> b,
            keel::MutArrayRef<keel::f64> ox, keel::MutArrayRef<keel::f64> oy, keel::MutArrayRef<keel::f64> oz) {
            return stem::image::lab_to_xyz_planar_ex(l, a, b, cfg.wp, ox, oy, oz);
        }, mr);
}

Value rgb2lab(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr) {
    argcheck::checkNargin(1u + opts.size(), 1u, 5u, "rgb2lab");
    const CieOpts cfg = parseCieOpts(opts, "rgb2lab", true, true, false, true, true);
    return runCiePlanarTransform(
        x, "rgb2lab", CieInputKind::RgbUnit, cfg,
        [&](keel::ArrayRef<keel::f64> r, keel::ArrayRef<keel::f64> g, keel::ArrayRef<keel::f64> b,
            keel::MutArrayRef<keel::f64> l, keel::MutArrayRef<keel::f64> a, keel::MutArrayRef<keel::f64> b2) {
            return stem::image::rgb_to_lab_planar_ex(r, g, b, cfg.cs, cfg.wp, l, a, b2);
        }, mr);
}

Value lab2rgb(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr) {
    argcheck::checkNargin(1u + opts.size(), 1u, 7u, "lab2rgb");
    const CieOpts cfg = parseCieOpts(opts, "lab2rgb", true, true, true, true, true);
    return runCiePlanarTransform(
        x, "lab2rgb", CieInputKind::LabRaw, cfg,
        [&](keel::ArrayRef<keel::f64> l, keel::ArrayRef<keel::f64> a, keel::ArrayRef<keel::f64> b,
            keel::MutArrayRef<keel::f64> r, keel::MutArrayRef<keel::f64> g, keel::MutArrayRef<keel::f64> b2) {
            return stem::image::lab_to_rgb_planar_ex(l, a, b, cfg.cs, cfg.wp, r, g, b2);
        }, mr);
}

// ════════════════════════════════════════════════════════════════════
// imsplit — split H×W×P → P planes of H×W
// ════════════════════════════════════════════════════════════════════
//
// NK packs an H×W×P volume column-major across all three dims:
// element (r, c, p) sits at linear offset p·H·W + c·H + r. Splitting
// is therefore a contiguous H·W slice per channel — no transpose, no
// stride trickery.

void imsplit(const Value &I, keel::ArrayRef<Value> /*opts*/,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    const auto &d = I.dims();
    const keel::usize H = d.rows();
    const keel::usize W = d.cols();
    const keel::usize P = d.is3D() ? d.pages() : 1u;
    if (outs.size() > P)
        throw Error(keel::format("imsplit: requested {} outputs for a {}-channel image", outs.size(), P),
                    0, 0, "imsplit", "", "numkit:imsplit:tooManyOutputs");
    const keel::usize M = keel::min(outs.size(), P);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> pIdxs(M, scratch.allocator());
    keel::iota(pIdxs.as_mut_ref(), keel::usize{0u});
    keel::for_each(pIdxs.as_ref(), [&](keel::usize p) {
        outs[p] = makeSliceView(I, Dims(H, W), p * H * W, mr);
    });
}

namespace {

// Normalise an RGB-vector argument to an N×3 row-of-triplets layout.
// Accepts 3-element vectors of any orientation (1×3, 3×1, or 3-D
// linear) and N×3 matrices. Returns the data flattened into a
// keel::Array<f64> of length 3*N (row-major: per-colour triple
// stored consecutively).
keel::Array<keel::f64> rgb_rows(const Value &v, keel::StringRef name) {
    const auto &d = v.dims();
    const keel::usize H = d.rows();
    const keel::usize W = d.cols();
    if (v.numel() == 3) {
        return coerce::toDoubleArray(v);
    }
    if (W != 3)
        throw Error(keel::format("{} must be a 3-element or N-by-3 array", name),
                    0, 0, "colorangle", "", "numkit:colorangle:shape");
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    keel::Array<keel::f64> out(3 * H);
    stem::image::transpose_nx3_cm_to_rm_f64(coerce::viewDouble(v, scratch), H, out.as_mut_ref());
    return out;
}

} // anonymous

namespace {

// Detect LAB layout: Mx3 colormap or MxNx3 image. Returns (npix, plane)
// where plane is the per-channel stride (npix == plane). Throws on
// other shapes.
struct LabLayout {
    keel::usize H, W, npix;
    bool is_3d;
};

LabLayout detect_lab_layout(const Value &v, keel::StringRef fn) {
    const auto &d = v.dims();
    LabLayout L{};
    if (d.is3D() && d.pages() == 3) {
        L.H = d.rows(); L.W = d.cols();
        L.npix = L.H * L.W;
        L.is_3d = true;
    } else if (!d.is3D() && d.cols() == 3) {
        L.H = d.rows(); L.W = 1;
        L.npix = d.rows();
        L.is_3d = false;
    } else {
        throw Error(keel::format("{}: LAB must be Mx3 or MxNx3", fn),
                    0, 0, fn, "", keel::format("numkit:{}:size", fn));
    }
    return L;
}

void checkLabLayoutArgs(const Value &lab, keel::StringRef fn)
{
    keel::discard(detect_lab_layout(lab, fn));
    const ValueType vt = lab.type();
    if (vt != ValueType::DOUBLE && vt != ValueType::SINGLE &&
        vt != ValueType::UINT8 && vt != ValueType::UINT16) {
        throw Error(keel::format("{}: unsupported LAB class", fn),
                    0, 0, fn, "", keel::format("numkit:{}:cls", fn));
    }
}

} // anonymous

Value lab2double(const Value &lab, keel::Allocator *mr)
{
    if (lab.type() == ValueType::DOUBLE) return lab;
    checkLabLayoutArgs(lab, "lab2double");
    auto L = detect_lab_layout(lab, "lab2double");
    if (lab.type() == ValueType::SINGLE)
        return fromBuffer(lab.dims(), lab.span<keel::f32>(), ValueType::DOUBLE, mr);

    Value out = L.is_3d
        ? Value::matrix3d(L.H, L.W, 3, ValueType::DOUBLE, mr)
        : Value::matrix(L.H, 3, ValueType::DOUBLE, mr);
    if (lab.type() == ValueType::UINT8) {
        stem::image::lab_u8_to_f64_planar(
            lab.span<keel::u8>(), L.npix, out.spanMut<keel::f64>());
    } else {
        stem::image::lab_u16_to_f64_planar(
            lab.span<keel::u16>(), L.npix, out.spanMut<keel::f64>());
    }
    return out;
}

Value lab2single(const Value &lab, keel::ArrayRef<Value> /*opts*/, keel::Allocator *mr)
{
    if (lab.type() == ValueType::SINGLE) return lab;
    checkLabLayoutArgs(lab, "lab2double");
    Value asDouble = lab2double(lab, mr);
    return fromBuffer(asDouble.dims(),
                             asDouble.span<keel::f64>(),
                             ValueType::SINGLE, mr);
}

Value lab2uint8(const Value &lab, keel::Allocator *mr)
{
    if (lab.type() == ValueType::UINT8) return lab;
    checkLabLayoutArgs(lab, "lab2uint8");
    auto L = detect_lab_layout(lab, "lab2uint8");
    Value out = L.is_3d
        ? Value::matrix3d(L.H, L.W, 3, ValueType::UINT8, mr)
        : Value::matrix(L.H, 3, ValueType::UINT8, mr);
    if (lab.type() == ValueType::UINT16) {
        stem::image::lab_u16_to_u8(lab.span<keel::u16>(), out.spanMut<keel::u8>());
    } else {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        stem::image::lab_f64_to_u8_planar(
            coerce::viewDouble(lab, scratch), L.npix, out.spanMut<keel::u8>());
    }
    return out;
}

Value lab2uint16(const Value &lab, keel::Allocator *mr)
{
    if (lab.type() == ValueType::UINT16) return lab;
    checkLabLayoutArgs(lab, "lab2uint16");
    auto L = detect_lab_layout(lab, "lab2uint16");
    Value out = L.is_3d
        ? Value::matrix3d(L.H, L.W, 3, ValueType::UINT16, mr)
        : Value::matrix(L.H, 3, ValueType::UINT16, mr);
    if (lab.type() == ValueType::UINT8) {
        stem::image::lab_u8_to_u16(lab.span<keel::u8>(), out.spanMut<keel::u16>());
    } else {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        stem::image::lab_f64_to_u16_planar(
            coerce::viewDouble(lab, scratch), L.npix, out.spanMut<keel::u16>());
    }
    return out;
}

namespace {

void checkColorgradientArgs(const Value &C, const Value &w, keel::i32 n)
{
    internal::requireImageClass(C, "colorgradient", "C", 1,
                                internal::ImgClasses::AnyNumericReal);
    if (C.dims().cols() != 3)
        throw Error("colorgradient: C must be K-by-3",
                    0, 0, "colorgradient", "", "numkit:colorgradient:C");
    const keel::i32 K = keel::as<keel::i32>(C.dims().rows());
    if (K < 2)
        throw Error("colorgradient: C must have at least 2 rows",
                    0, 0, "colorgradient", "", "numkit:colorgradient:rows");
    if (n < 2)
        throw Error("colorgradient: n must be >= 2",
                    0, 0, "colorgradient", "", "numkit:colorgradient:n");
    if (w.numel() != 0 && keel::as<keel::i32>(w.numel()) != K - 1)
        throw Error("colorgradient: must have one weight per interval",
                    0, 0, "colorgradient", "", "numkit:colorgradient:w");
}

void checkWavelength2rgbArgs(keel::f64 gamma, keel::StringRef out_class)
{
    if (!(gamma >= 0.0 && gamma <= 1.0))
        throw Error("wavelength2rgb: gamma must be in [0, 1]",
                    0, 0, "wavelength2rgb", "", "numkit:wavelength2rgb:gamma");
    if (!out_class.empty() &&
        !out_class.equals_ignore_ascii_case("double") &&
        !out_class.equals_ignore_ascii_case("single") &&
        !out_class.equals_ignore_ascii_case("uint8") &&
        !out_class.equals_ignore_ascii_case("uint16") &&
        !out_class.equals_ignore_ascii_case("int16"))
        throw Error("wavelength2rgb: unsupported class",
                    0, 0, "wavelength2rgb", "", "numkit:wavelength2rgb:cls");
}

void checkXyz2doubleArgs(const Value &xyz)
{
    const auto &d = xyz.dims();
    const bool ok_2d = !d.is3D() && d.cols() == 3;
    const bool ok_3d = d.is3D() && d.pages() == 3;
    if (!ok_2d && !ok_3d)
        throw Error("xyz2double: input must be M-by-3 or H-by-W-by-3",
                    0, 0, "xyz2double", "", "numkit:xyz2double:size");
    const ValueType t = xyz.type();
    if (t != ValueType::DOUBLE && t != ValueType::UINT16)
        throw Error("xyz2double: input must be uint16 or double",
                    0, 0, "xyz2double", "", "numkit:xyz2double:type");
}

void checkContrastArgs(const Value &x, keel::i32 m)
{
    if (m < 2)
        throw Error("contrast: M must be >= 2",
                    0, 0, "contrast", "", "numkit:contrast:m");
    const keel::usize Nx = x.numel();
    if (Nx == 0)
        throw Error("contrast: input image must be non-empty",
                    0, 0, "contrast", "", "numkit:contrast:empty");
}

void checkBrightenArgs(const Value &map, keel::f64 beta)
{
    if (!(beta > -1.0 && beta < 1.0))
        throw Error("brighten: BETA must be a scalar in the range (-1, 1)",
                    0, 0, "brighten", "", "numkit:brighten:beta");
    const auto &d = map.dims();
    if (d.is3D() || d.cols() != 3)
        throw Error("brighten: input must be an N-by-3 colormap",
                    0, 0, "brighten", "", "numkit:brighten:shape");
}

void checkXyz2uint16Args(const Value &xyz)
{
    const auto &d = xyz.dims();
    const bool ok_2d = !d.is3D() && d.cols() == 3;
    const bool ok_3d = d.is3D() && d.pages() == 3;
    if (!ok_2d && !ok_3d)
        throw Error("xyz2uint16: input must be M-by-3 or H-by-W-by-3",
                    0, 0, "xyz2uint16", "", "numkit:xyz2uint16:size");
    const ValueType t = xyz.type();
    if (t != ValueType::DOUBLE && t != ValueType::UINT16)
        throw Error("xyz2uint16: input must be uint16 or double",
                    0, 0, "xyz2uint16", "", "numkit:xyz2uint16:type");
}

void checkDeltaEArgs(const Value &I1, const Value &I2)
{
    const auto &d1 = I1.dims();
    const auto &d2 = I2.dims();
    if (!d1.is3D() && !d2.is3D()) {
        if (d1.cols() != 3 || d2.cols() != 3 ||
            d1.rows() != d2.rows())
            throw Error("deltaE: M-by-3 inputs must agree in row count",
                        0, 0, "deltaE", "", "numkit:deltaE:size");
    } else if (d1.is3D() && d2.is3D()) {
        if (d1.pages() != 3 || d2.pages() != 3 ||
            d1.rows() != d2.rows() || d1.cols() != d2.cols())
            throw Error("deltaE: H-by-W-by-3 inputs must agree in size",
                        0, 0, "deltaE", "", "numkit:deltaE:size");
    } else {
        throw Error("deltaE: I1 and I2 must both be M-by-3 or H-by-W-by-3",
                    0, 0, "deltaE", "", "numkit:deltaE:size");
    }
}

void checkWhitepointArgs(keel::StringRef illuminant)
{
    if (!illuminant.empty() &&
        !illuminant.equals_ignore_ascii_case("a") &&
        !illuminant.equals_ignore_ascii_case("c") &&
        !illuminant.equals_ignore_ascii_case("d50") &&
        !illuminant.equals_ignore_ascii_case("d55") &&
        !illuminant.equals_ignore_ascii_case("d65") &&
        !illuminant.equals_ignore_ascii_case("e") &&
        !illuminant.equals_ignore_ascii_case("icc"))
        throw Error(keel::format("whitepoint: unsupported illuminant '{}' "
                                 "(use a, c, d50, d55, d65, e, or icc)",
                                 illuminant),
                    0, 0, "whitepoint", "", "numkit:whitepoint:illum");
}

void checkCmap2grayArgs(const Value &cmap)
{
    const auto &d = cmap.dims();
    if (d.is3D() || d.cols() != 3 || d.rows() < 1)
        throw Error("cmap2gray: CMAP must be an N-by-3 colormap",
                    0, 0, "cmap2gray", "", "numkit:cmap2gray:shape");
}

void checkLabel2rgbArgs(const Value &L, const Value &cmap,
                        const Value &background)
{
    internal::requireImageClass(L, "label2rgb", "L", 1,
                                internal::ImgClasses::AnyNumericReal);
    if (!cmap.isEmpty() && !cmap.isText())
        internal::requireColormap(cmap, "label2rgb", 2);
    const auto &dL = L.dims();
    if (dL.is3D() && dL.pages() != 1)
        throw Error("label2rgb: L must be a 2-D labelled image",
                    0, 0, "label2rgb", "", "numkit:label2rgb:dims");

    if (cmap.dims().cols() != 3)
        throw Error("label2rgb: CMAP must be N-by-3",
                    0, 0, "label2rgb", "", "numkit:label2rgb:cmap");

    if (background.numel() != 3 && background.numel() != 0)
        throw Error("label2rgb: background must be a 3-element RGB triplet",
                    0, 0, "label2rgb", "", "numkit:label2rgb:bg");
}

} // anonymous

Value colorgradient(const Value &C, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value w;
    keel::i32 n = 64;
    if (!opts.empty() && !opts[0].isEmpty()) {
        if (opts[0].numel() == 1u) {
            n = argcheck::expectedPositiveInteger(
                argcheck::expectedReal(opts[0], 2, "n", "colorgradient"), 2, "n", "colorgradient");
        } else {
            w = opts[0];
        }
    }
    if (opts.size() >= 2u && !opts[1].isEmpty()) {
        n = argcheck::expectedPositiveInteger(
            argcheck::expectedReal(opts[1], 3, "n", "colorgradient"), 3, "n", "colorgradient");
    }
    checkColorgradientArgs(C, w, n);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> wref = (w.numel() == 0u) ? keel::ArrayRef<keel::f64>{}
                                                             : coerce::viewDouble(w, scratch);
    Value map = Value::matrix(keel::as<keel::usize>(n), 3, ValueType::DOUBLE, mr);
    stem::image::colorgradient_interp(
        coerce::viewDouble(C, scratch), C.dims().rows(), wref, n,
        map.spanMut<keel::f64>(), scratch.allocator());
    return map;
}

Value wavelength2rgb(const Value &wavelength, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::String out_class = keel::String::from("double");
    keel::f64 gamma = 0.8;
    if (!opts.empty() && !opts[0].isEmpty()) {
        if (!opts[0].isText())
            throw Error("wavelength2rgb: class must be a string",
                        0, 0, "wavelength2rgb", "", "numkit:wavelength2rgb:cls");
        out_class = opts[0].toString();
    }
    if (opts.size() >= 2u && !opts[1].isEmpty()) gamma = opts[1].toScalar();

    checkWavelength2rgbArgs(gamma, out_class.as_ref());
    const auto &d = wavelength.dims();
    const keel::usize N = wavelength.numel();
    if (N == 0)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);

    Value out = (N == 1) ? Value::matrix(1, 3, ValueType::DOUBLE, mr)
                         : Value::matrix3d(d.rows(), d.cols(), 3, ValueType::DOUBLE, mr);
    const keel::usize plane = (N == 1) ? 1 : N;
    keel::f64 *od = out.dataMut<keel::f64>();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::discard(stem::image::wavelength_to_rgb_planar(
        coerce::viewDouble(wavelength, scratch), gamma,
        keel::MutArrayRef<keel::f64>(od + 0 * plane, N),
        keel::MutArrayRef<keel::f64>(od + 1 * plane, N),
        keel::MutArrayRef<keel::f64>(od + 2 * plane, N)));

    const keel::StringRef clsRef = out_class.as_ref();
    if (clsRef.empty() || clsRef.equals_ignore_ascii_case("double")) return out;
    if (clsRef.equals_ignore_ascii_case("single")) return detail::im2single(out, mr);
    if (clsRef.equals_ignore_ascii_case("uint8"))  return detail::im2uint8(out, mr);
    if (clsRef.equals_ignore_ascii_case("uint16")) return detail::im2uint16(out, mr);
    if (clsRef.equals_ignore_ascii_case("int16"))  return im2int16(out, mr);
    throw Error("wavelength2rgb: unsupported class",
                0, 0, "wavelength2rgb", "", "numkit:wavelength2rgb:cls");
}

Value colorangle(const Value &rgb1, const Value &rgb2, keel::ArrayRef<Value> /*opts*/, keel::Allocator *mr)
{
    const auto a = rgb_rows(rgb1, "RGB1");
    const auto b = rgb_rows(rgb2, "RGB2");
    const keel::usize Na = a.size() / 3;
    const keel::usize Nb = b.size() / 3;
    if (Na != Nb && Na != 1 && Nb != 1)
        throw Error("colorangle: RGB1 and RGB2 must broadcast (N or 1)",
                    0, 0, "colorangle", "", "numkit:colorangle:size");
    const keel::usize N = keel::max(Na, Nb);
    Value out = Value::matrix(N, 1, ValueType::DOUBLE, mr);
    if (N > 0) {
        keel::discard(stem::image::colorangle_rgb(
            a.as_ref(), b.as_ref(),
            keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), N)));
    }
    return out;
}

Value gray  (const Value &n, keel::Allocator *mr) { return build_colormap_value(stem::image::ColormapKind::Gray,   parseColormapLen(n, "gray"),   mr); }
Value hot   (const Value &n, keel::Allocator *mr) { return build_colormap_value(stem::image::ColormapKind::Hot,    parseColormapLen(n, "hot"),    mr); }
Value cool  (const Value &n, keel::Allocator *mr) { return build_colormap_value(stem::image::ColormapKind::Cool,   parseColormapLen(n, "cool"),   mr); }
Value spring(const Value &n, keel::Allocator *mr) { return build_colormap_value(stem::image::ColormapKind::Spring, parseColormapLen(n, "spring"), mr); }
Value summer(const Value &n, keel::Allocator *mr) { return build_colormap_value(stem::image::ColormapKind::Summer, parseColormapLen(n, "summer"), mr); }
Value autumn(const Value &n, keel::Allocator *mr) { return build_colormap_value(stem::image::ColormapKind::Autumn, parseColormapLen(n, "autumn"), mr); }
Value winter(const Value &n, keel::Allocator *mr) { return build_colormap_value(stem::image::ColormapKind::Winter, parseColormapLen(n, "winter"), mr); }
Value copper(const Value &n, keel::Allocator *mr) { return build_colormap_value(stem::image::ColormapKind::Copper, parseColormapLen(n, "copper"), mr); }
Value pink  (const Value &n, keel::Allocator *mr) { return build_colormap_value(stem::image::ColormapKind::Pink,   parseColormapLen(n, "pink"),   mr); }
Value hsv   (const Value &n, keel::Allocator *mr) { return build_colormap_value(stem::image::ColormapKind::Hsv,    parseColormapLen(n, "hsv"),    mr); }
Value flag  (const Value &n, keel::Allocator *mr) { return build_colormap_value(stem::image::ColormapKind::Flag,   parseColormapLen(n, "flag"),   mr); }
Value prism (const Value &n, keel::Allocator *mr) { return build_colormap_value(stem::image::ColormapKind::Prism,  parseColormapLen(n, "prism"),  mr); }
Value lines (const Value &n, keel::Allocator *mr) { return build_colormap_value(stem::image::ColormapKind::Lines,  parseColormapLen(n, "lines"),  mr); }
Value bone  (const Value &n, keel::Allocator *mr) { return build_colormap_value(stem::image::ColormapKind::Bone,   parseColormapLen(n, "bone"),   mr); }

Value runLinTransform(const Value &A, keel::StringRef fn, bool toLinear,
                      keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 5u, fn);
    if (!A.isNumeric() || A.isComplex())
        throw Error(keel::format("{}: input must be a real numeric array", fn),
                    0, 0, fn, "", keel::format("numkit:{}:type", fn));
    const CieOpts cfg = parseCieOpts(opts, fn, true, false, true, false, true);
    const ValueType outType = cfg.hasOutType ? cfg.outType : A.type();
    const keel::usize N = A.numel();
    if (N == 0u) return finalize_class(Value::forDimsUninit(A.dims(), ValueType::DOUBLE, mr), outType, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const bool fromDouble = (A.type() == ValueType::DOUBLE);
    const Value inD = fromDouble
        ? A
        : fromBuffer(A.dims(), detail::im2single(A, scratch.allocator()).span<keel::f32>(),
                            ValueType::DOUBLE, scratch.allocator());
    Value outD = Value::forDimsUninit(A.dims(), ValueType::DOUBLE, scratch.allocator());
    if (toLinear) {
        keel::discard(stem::image::rgb_to_lin_planar_ex(
            keel::ArrayRef<keel::f64>(inD.data<keel::f64>(), N), cfg.cs,
            keel::MutArrayRef<keel::f64>(outD.dataMut<keel::f64>(), N)));
    } else {
        keel::discard(stem::image::lin_to_rgb_planar_ex(
            keel::ArrayRef<keel::f64>(inD.data<keel::f64>(), N), cfg.cs,
            keel::MutArrayRef<keel::f64>(outD.dataMut<keel::f64>(), N)));
    }
    if (!fromDouble && outType == ValueType::DOUBLE) {
        Value outS = fromBuffer(A.dims(), outD.span<keel::f64>(), ValueType::SINGLE, scratch.allocator());
        return fromBuffer(A.dims(), outS.span<keel::f32>(), ValueType::DOUBLE, mr);
    }
    if (outType == ValueType::DOUBLE) {
        Value out = Value::forDimsUninit(A.dims(), ValueType::DOUBLE, mr);
        keel::copy_n(outD.data<keel::f64>(), N, out.dataMut<keel::f64>());
        return out;
    }
    return finalize_class(outD, outType, mr);
}

Value rgb2lin(const Value &A, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runLinTransform(A, "rgb2lin", true, opts, mr);
}

Value xyz2double(const Value &xyz, keel::ArrayRef<Value> /*opts*/, keel::Allocator *mr)
{
    checkXyz2doubleArgs(xyz);
    if (xyz.type() == ValueType::DOUBLE) return xyz;
    const auto &d = xyz.dims();
    Value out = d.is3D()
        ? Value::matrix3d(d.rows(), d.cols(), d.pages(), ValueType::DOUBLE, mr)
        : Value::matrix(d.rows(), d.cols(), ValueType::DOUBLE, mr);
    stem::image::xyz_u16_to_f64(xyz.span<keel::u16>(), out.spanMut<keel::f64>());
    return out;
}

Value contrast(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::i32 m = 64;
    if (!opts.empty() && !opts[0].isEmpty()) {
        const keel::f64 d = opts[0].toScalar();
        if (!keel::is_finite(d) || d < 2.0)
            throw Error("contrast: M must be a finite scalar >= 2",
                        0, 0, "contrast", "", "numkit:contrast:m");
        m = keel::as<keel::i32>(d);
    }
    checkContrastArgs(x, m);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> cm(scratch.allocator());
    keel::usize outRows = 0u;
    if (stem::image::contrast_gray_colormap(
            coerce::viewDouble(x, scratch), m, cm, outRows, scratch.allocator()) != 0) {
        throw Error("contrast: image must have non-zero intensity range",
                    0, 0, "contrast", "", "numkit:contrast:flat");
    }
    if (outRows == 0u) return Value::matrix(0, 3, ValueType::DOUBLE, mr);
    return fromBuffer(Dims(outRows, 3u), cm.as_ref(), ValueType::DOUBLE, mr);
}

Value brighten(const Value &map, const Value &b, keel::ArrayRef<Value> /*opts*/, keel::Allocator *mr)
{
    const keel::f64 beta = b.toScalar();
    checkBrightenArgs(map, beta);
    const keel::f64 gamma = (beta > 0.0) ? (1.0 - beta) : (1.0 / (1.0 + beta));
    Value out = Value::matrix(map.dims().rows(), 3, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    stem::image::brighten_pow(coerce::viewDouble(map, scratch), gamma, out.spanMut<keel::f64>());
    return out;
}

Value xyz2uint16(const Value &xyz, keel::ArrayRef<Value> /*opts*/, keel::Allocator *mr)
{
    checkXyz2uint16Args(xyz);
    if (xyz.type() == ValueType::UINT16) return xyz;
    const auto &d = xyz.dims();
    Value out = d.is3D()
        ? Value::matrix3d(d.rows(), d.cols(), d.pages(), ValueType::UINT16, mr)
        : Value::matrix(d.rows(), d.cols(), ValueType::UINT16, mr);
    stem::image::xyz_f64_to_u16(xyz.span<keel::f64>(), out.spanMut<keel::u16>());
    return out;
}

Value deltaE(const Value &I1, const Value &I2, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    checkDeltaEArgs(I1, I2);
    if (!I1.isNumeric() || I1.isComplex() || !I2.isNumeric() || I2.isComplex())
        throw Error("deltaE: inputs must be real numeric arrays",
                    0, 0, "deltaE", "", "numkit:deltaE:type");
    bool is_input_lab = false;
    if (!opts.empty()) {
        argcheck::ArgParser ap(opts, "deltaE", 3);
        ap.forEachRawNvPair([&](keel::StringRef key, const Value &val) {
            if (!key.equals_ignore_ascii_case("isinputlab"))
                throw Error(keel::format("deltaE: unrecognized parameter '{}'", key),
                            0, 0, "deltaE", "", "numkit:deltaE:param");
            if (val.numel() != 1u || val.isComplex() || (!val.isLogical() && !val.isNumeric()))
                throw Error("deltaE: 'isInputLab' must be a logical scalar",
                            0, 0, "deltaE", "", "numkit:deltaE:isInputLab");
            const keel::f64 s = val.toScalar();
            if (s != 0.0 && s != 1.0)
                throw Error("deltaE: 'isInputLab' must be 0 or 1",
                            0, 0, "deltaE", "", "numkit:deltaE:isInputLab");
            is_input_lab = (s == 1.0);
        });
    }

    const auto &d1 = I1.dims();
    const keel::usize out_h = d1.rows();
    const keel::usize out_w = d1.is3D() ? d1.cols() : 1u;
    const bool to_double = (I1.type() == ValueType::DOUBLE) || (I2.type() == ValueType::DOUBLE);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value A, B;
    if (is_input_lab) {
        A = (I1.type() == ValueType::UINT8 || I1.type() == ValueType::UINT16) ? lab2double(I1, scratch.allocator()) : I1;
        B = (I2.type() == ValueType::UINT8 || I2.type() == ValueType::UINT16) ? lab2double(I2, scratch.allocator()) : I2;
    } else {
        A = detail::rgb2lab(to_double ? detail::im2double(I1, scratch.allocator()) : detail::im2single(I1, scratch.allocator()), scratch.allocator());
        B = detail::rgb2lab(to_double ? detail::im2double(I2, scratch.allocator()) : detail::im2single(I2, scratch.allocator()), scratch.allocator());
    }

    Value outD = Value::matrix(out_h, out_w, ValueType::DOUBLE, mr);
    const keel::usize plane = out_h * out_w;
    if (plane > 0u) {
        stem::image::delta_e_cie76_planar(
            coerce::viewDouble(A, scratch), coerce::viewDouble(B, scratch), plane,
            outD.spanMut<keel::f64>());
    }
    return to_double
               ? outD
               : fromBuffer(Dims(out_h, out_w), outD.span<keel::f64>(), ValueType::SINGLE, mr);
}

Value whitepoint(keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::String illum = keel::String::from("icc");
    if (!opts.empty() && !opts[0].isEmpty()) {
        if (!opts[0].isText())
            throw Error("whitepoint: illuminant must be a string",
                        0, 0, "whitepoint", "", "numkit:whitepoint:type");
        illum = opts[0].toString();
    }
    const keel::StringRef illuminant = illum.as_ref();
    checkWhitepointArgs(illuminant);

    keel::f64 X = 0.0, Y = 0.0, Z = 0.0;
    if (illuminant.equals_ignore_ascii_case("a"))        { X = 1.0985; Y = 1.0; Z = 0.3558; }
    else if (illuminant.equals_ignore_ascii_case("c"))   { X = 0.9807; Y = 1.0; Z = 1.1823; }
    else if (illuminant.equals_ignore_ascii_case("d50")) { X = 0.96419865576090109; Y = 1.0;
                                                           Z = 0.82511648321920425; }
    else if (illuminant.equals_ignore_ascii_case("d55")) { X = 0.9568; Y = 1.0; Z = 0.9214; }
    else if (illuminant.equals_ignore_ascii_case("d65")) { X = 0.95047; Y = 1.0; Z = 1.08883; }
    else if (illuminant.equals_ignore_ascii_case("e"))   { X = 1.0; Y = 1.0; Z = 1.0; }
    else if (illuminant.empty() || illuminant.equals_ignore_ascii_case("icc"))
                                                         { X = 0.96420288085938; Y = 1.0;
                                                           Z = 0.82489013671875; }

    Value out = Value::matrix(1, 3, ValueType::DOUBLE, mr);
    keel::f64 *od = out.dataMut<keel::f64>();
    od[0] = X; od[1] = Y; od[2] = Z;
    return out;
}

Value lin2rgb(const Value &A, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runLinTransform(A, "lin2rgb", false, opts, mr);
}

Value white(const Value &n, keel::Allocator *mr)
{
    return build_colormap_value(stem::image::ColormapKind::White, parseColormapLen(n, "white"), mr);
}

Value cmap2gray(const Value &cmap, keel::Allocator *mr)
{
    checkCmap2grayArgs(cmap);
    const keel::usize N = cmap.dims().rows();
    Value out = Value::matrix(N, 3, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    stem::image::cmap2gray_nx3(coerce::viewDouble(cmap, scratch), N, out.spanMut<keel::f64>());
    return out;
}

namespace detail {

Value label2rgbCore(const Value &L, const Value &cmap, const Value &background, keel::Allocator *mr)
{
    checkLabel2rgbArgs(L, cmap, background);
    const auto &dL = L.dims();
    const keel::usize H = dL.rows();
    const keel::usize W = dL.cols();
    const keel::usize N = cmap.dims().rows();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::f64 bg[3] = {1.0, 1.0, 1.0};
    if (background.numel() == 3) {
        const auto bgv = coerce::viewDouble(background, scratch);
        bg[0] = bgv[0];
        bg[1] = bgv[1];
        bg[2] = bgv[2];
    }

    Value out = Value::matrix3d(H, W, 3, ValueType::UINT8, mr);
    if (H == 0 || W == 0) return out;
    const keel::i32 rc = stem::image::label2rgb_planar_u8(
        coerce::viewDouble(L, scratch), H * W,
        coerce::viewDouble(cmap, scratch), N,
        keel::ArrayRef<keel::f64>(bg, 3u),
        out.spanMut<keel::u8>());
    if (rc == 1)
        throw Error("label2rgb: L must be non-negative integer-valued",
                    0, 0, "label2rgb", "", "numkit:label2rgb:value");
    if (rc == 2)
        throw Error("label2rgb: CMAP has fewer rows than max label",
                    0, 0, "label2rgb", "", "numkit:label2rgb:short");
    return out;
}

} // namespace detail

} // namespace numkit::image

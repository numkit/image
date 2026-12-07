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
#include <stem/image.h>
#include <keel/string.h>
#include <numkit/image/color/color.hpp>
#include <numkit/image/internal/type_gates.hpp>
#include <numkit/image/type_convert/type_convert.hpp>

#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

#include <keel/static_array.h>


namespace numkit::image {

namespace {

// Detect input layout: returns (H, W, P) where P is 3, and a triple of
// strides (s_pix, s_chan) so that x[pix_idx, chan] = data[pix_idx*s_pix
// + chan*s_chan]. Supports H×W×3 (s_pix=1, s_chan=H*W) and N×3 colormap
// (s_pix=1, s_chan=N).
struct Layout {
    keel::usize H, W, npix, s_pix, s_chan;
    bool is_3d;
};

Layout detect_layout(const Value &x, const char *fn) {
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
Value planar_transform_unit(const Value &x, const char *fn, PlanarFn planar_fn,
                            keel::Allocator *mr) {
    auto lay = detect_layout(x, fn);
    Value out = alloc_out_double(lay, mr);
    if (lay.npix == 0) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value u = im2double(x, scratch.allocator());
    const keel::f64 *ud = u.doubleData();
    keel::f64 *od = out.doubleDataMut();
    const keel::usize n = lay.npix;
    (void)planar_fn(keel::ArrayRef<keel::f64>(ud + 0 * n, n),
                    keel::ArrayRef<keel::f64>(ud + 1 * n, n),
                    keel::ArrayRef<keel::f64>(ud + 2 * n, n),
                    keel::MutArrayRef<keel::f64>(od + 0 * n, n),
                    keel::MutArrayRef<keel::f64>(od + 1 * n, n),
                    keel::MutArrayRef<keel::f64>(od + 2 * n, n));
    return out;
}

template <typename PlanarFn>
Value planar_transform_raw(const Value &x, const char *fn, PlanarFn planar_fn,
                           keel::Allocator *mr) {
    auto lay = detect_layout(x, fn);
    Value out = alloc_out_double(lay, mr);
    if (lay.npix == 0) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    keel::f64 *od = out.doubleDataMut();
    const keel::usize n = lay.npix;
    (void)planar_fn(xv.slice(0 * n, n), xv.slice(1 * n, n), xv.slice(2 * n, n),
                    keel::MutArrayRef<keel::f64>(od + 0 * n, n),
                    keel::MutArrayRef<keel::f64>(od + 1 * n, n),
                    keel::MutArrayRef<keel::f64>(od + 2 * n, n));
    return out;
}

Value finalize_class(const Value &res01, ValueType cls, keel::Allocator *mr) {
    switch (cls) {
        case ValueType::DOUBLE: return res01;
        case ValueType::SINGLE: return Value::fromBuffer(res01.dims(),
                                    keel::ArrayRef<keel::f64>(res01.doubleData(), res01.numel()),
                                    ValueType::SINGLE, mr);
        case ValueType::UINT8:  return im2uint8(res01, mr);
        case ValueType::UINT16: return im2uint16(res01, mr);
        case ValueType::INT16:  return im2int16(res01, mr);
        default:                return res01;
    }
}

Value build_colormap_value(stem::image::ColormapKind kind, keel::i32 n, keel::Allocator *mr) {
    if (n <= 0) return Value::matrix(0, 3, ValueType::DOUBLE, mr);
    const keel::usize nu = keel::as<keel::usize>(n);
    Value out = Value::matrix(nu, 3, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    (void)stem::image::generate_colormap(
        kind,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), 3 * nu), nu, 3u),
        scratch.allocator());
    return out;
}

void color_layout_argcheck(const Value &x, const char *fn) {
    (void)detect_layout(x, fn);
}

} // anonymous

Value rgb2hsv(const Value &x, keel::Allocator *mr) {
    return planar_transform_unit(x, "rgb2hsv", stem::image::rgb_to_hsv_planar, mr);
}

Value hsv2rgb(const Value &x, keel::Allocator *mr) {
    return planar_transform_raw(x, "hsv2rgb", stem::image::hsv_to_rgb_planar, mr);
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
    color_layout_argcheck(x, "ycbcr2rgb");
    const ValueType cls = x.type();
    const bool isInt = (cls == ValueType::UINT8 || cls == ValueType::UINT16
                        || cls == ValueType::INT16);
    Value src = isInt ? im2double(x, mr) : x;
    Value res = planar_transform_raw(src, "ycbcr2rgb", stem::image::ycbcr_to_rgb_planar, mr);
    return finalize_class(res, cls, mr);
}

Value rgb2xyz(const Value &x, keel::Allocator *mr) {
    return planar_transform_unit(x, "rgb2xyz", stem::image::rgb_to_xyz_planar, mr);
}

Value xyz2rgb(const Value &x, keel::Allocator *mr) {
    return planar_transform_raw(x, "xyz2rgb", stem::image::xyz_to_rgb_planar, mr);
}

Value xyz2lab(const Value &x, keel::Allocator *mr) {
    return planar_transform_raw(x, "xyz2lab", stem::image::xyz_to_lab_planar, mr);
}

Value lab2xyz(const Value &x, keel::Allocator *mr) {
    return planar_transform_raw(x, "lab2xyz", stem::image::lab_to_xyz_planar, mr);
}

Value rgb2lab(const Value &x, keel::Allocator *mr) {
    return planar_transform_unit(x, "rgb2xyz", stem::image::rgb_to_lab_planar, mr);
}

Value lab2rgb(const Value &x, keel::Allocator *mr) {
    return planar_transform_raw(x, "lab2xyz", stem::image::lab_to_rgb_planar, mr);
}

// ════════════════════════════════════════════════════════════════════
// imsplit — split H×W×P → P planes of H×W
// ════════════════════════════════════════════════════════════════════
//
// NK packs an H×W×P volume column-major across all three dims:
// element (r, c, p) sits at linear offset p·H·W + c·H + r. Splitting
// is therefore a contiguous H·W copy per channel — no transpose, no
// stride trickery.

namespace {

inline void copy_plane(const Value &src, keel::usize plane,
                       keel::usize H, keel::usize W, Value &dst)
{
    const keel::usize N = H * W;
    const keel::usize off = plane * N;
    const ValueType T = src.type();
    switch (T) {
        case ValueType::DOUBLE:
            keel::copy_n(src.doubleData() + off, N, dst.doubleDataMut());
            break;
        case ValueType::SINGLE:
            keel::copy_n(src.singleData() + off, N, dst.singleDataMut());
            break;
        case ValueType::UINT8:
            keel::mem_copy(dst.uint8DataMut(),
                        src.uint8Data() + off, N);
            break;
        case ValueType::UINT16:
            keel::copy_n(src.uint16Data() + off, N, dst.uint16DataMut());
            break;
        case ValueType::INT16:
            keel::copy_n(src.int16Data() + off, N, dst.int16DataMut());
            break;
        case ValueType::LOGICAL:
            keel::mem_copy(dst.logicalDataMut(),
                        src.logicalData() + off, N);
            break;
        default:
            // Generic fallback — re-read elements.
            for (keel::usize i = 0; i < N; ++i) {
                const keel::f64 v = src.elemAsDouble(off + i);
                dst.doubleDataMut()[i] = v;
            }
    }
}

} // anonymous

void imsplit(const Value &I, keel::Array<Value> &planes, keel::Allocator *mr)
{
    const auto &d = I.dims();
    const keel::usize H = d.rows();
    const keel::usize W = d.cols();
    const keel::usize P = d.is3D() ? d.pages() : 1;
    planes.clear();
    planes.reserve(P);
    for (keel::usize p = 0; p < P; ++p) {
        Value plane = Value::matrix(H, W, I.type(), mr);
        copy_plane(I, p, H, W, plane);
        planes.push_back(keel::move(plane));
    }
}

namespace {

// Normalise an RGB-vector argument to an N×3 row-of-triplets layout.
// Accepts 3-element vectors of any orientation (1×3, 3×1, or 3-D
// linear) and N×3 matrices. Returns the data flattened into a
// keel::Array<double> of length 3*N (row-major: per-colour triple
// stored consecutively).
keel::Array<keel::f64> rgb_rows(const Value &v, const char *name) {
    const auto &d = v.dims();
    const keel::usize H = d.rows();
    const keel::usize W = d.cols();
    if (v.numel() == 3) {
        keel::Array<keel::f64> out(3);
        for (keel::usize i = 0; i < 3; ++i) out[i] = v.elemAsDouble(i);
        return out;
    }
    if (W != 3)
        throw Error(keel::format("{} must be a 3-element or N-by-3 array", name),
                    0, 0, "colorangle", "", "numkit:colorangle:shape");
    keel::Array<keel::f64> out(3 * H);
    for (keel::usize r = 0; r < H; ++r)
        for (keel::usize c = 0; c < 3; ++c)
            // col-major source: idx = c*H + r → row-major dest: r*3 + c.
            out[r * 3 + c] = v.elemAsDouble(c * H + r);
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

LabLayout detect_lab_layout(const Value &v, const char *fn) {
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

template <typename T>
Value lab_alloc_int(const LabLayout &L, ValueType cls, keel::Allocator *mr)
{
    return L.is_3d ? Value::matrix3d(L.H, L.W, 3, cls, mr)
                   : Value::matrix(L.H, 3, cls, mr);
}

// Per-pixel channel reader / writer in the same layout as detect_lab_layout.
inline keel::usize lab_idx(const LabLayout &L, keel::usize pix, keel::usize ch) {
    return pix + ch * L.npix;
}

void lab_layout_argcheck(const Value &lab, const char *fn)
{
    (void)detect_lab_layout(lab, fn);
    switch (lab.type()) {
        case ValueType::DOUBLE:
        case ValueType::SINGLE:
        case ValueType::UINT8:
        case ValueType::UINT16:
            break;
        default:
            throw Error(keel::format("{}: unsupported LAB class", fn),
                        0, 0, fn, "", keel::format("numkit:{}:cls", fn));
    }
}

} // anonymous

Value lab2double(const Value &lab, keel::Allocator *mr)
{
    if (lab.type() == ValueType::DOUBLE) return lab;
    lab_layout_argcheck(lab, "lab2double");
    auto L = detect_lab_layout(lab, "lab2double");
    Value out = L.is_3d
        ? Value::matrix3d(L.H, L.W, 3, ValueType::DOUBLE, mr)
        : Value::matrix(L.H, 3, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();

    for (keel::usize p = 0; p < L.npix; ++p) {
        const keel::f64 l_ = lab.elemAsDouble(lab_idx(L, p, 0));
        const keel::f64 a_ = lab.elemAsDouble(lab_idx(L, p, 1));
        const keel::f64 b_ = lab.elemAsDouble(lab_idx(L, p, 2));
        keel::f64 L_, a, b;
        switch (lab.type()) {
            case ValueType::UINT8:
                L_ = l_ * (100.0 / 255.0);
                a  = a_ - 128.0;
                b  = b_ - 128.0;
                break;
            case ValueType::UINT16:
                L_ = l_ * (100.0 / 65280.0);
                a  = a_ * (255.0 / 65280.0) - 128.0;
                b  = b_ * (255.0 / 65280.0) - 128.0;
                break;
            case ValueType::SINGLE:
                L_ = l_; a = a_; b = b_;
                break;
            default:
                throw Error("lab2double: unsupported LAB class",
                            0, 0, "lab2double", "", "numkit:lab2double:cls");
        }
        od[lab_idx(L, p, 0)] = L_;
        od[lab_idx(L, p, 1)] = a;
        od[lab_idx(L, p, 2)] = b;
    }
    return out;
}

Value lab2single(const Value &lab, keel::Allocator *mr)
{
    if (lab.type() == ValueType::SINGLE) return lab;
    lab_layout_argcheck(lab, "lab2double");
    Value asDouble = lab2double(lab, mr);
    return Value::fromBuffer(asDouble.dims(),
                             keel::ArrayRef<keel::f64>(asDouble.doubleData(), asDouble.numel()),
                             ValueType::SINGLE, mr);
}

Value lab2uint8(const Value &lab, keel::Allocator *mr)
{
    if (lab.type() == ValueType::UINT8) return lab;
    lab_layout_argcheck(lab, "lab2uint8");
    auto L = detect_lab_layout(lab, "lab2uint8");
    Value out = L.is_3d
        ? Value::matrix3d(L.H, L.W, 3, ValueType::UINT8, mr)
        : Value::matrix(L.H, 3, ValueType::UINT8, mr);
    keel::u8 *od = out.uint8DataMut();

    for (keel::usize p = 0; p < L.npix; ++p) {
        for (keel::usize ch = 0; ch < 3; ++ch) {
            const keel::f64 v = lab.elemAsDouble(lab_idx(L, p, ch));
            keel::f64 w;
            switch (lab.type()) {
                case ValueType::SINGLE:
                case ValueType::DOUBLE: {
                    if (keel::is_nan(v)) { w = 255.0; break; }
                    // MATLAB-compat: (v * 255) / 100 (exact for integer L)
                    // vs v * (255/100) where 255/100 = 2.5499… in double
                    // — half-cases (e.g. L=50 → 127.5) round to 128 only
                    // with the multiply-first form.
                    w = (ch == 0) ? (v * 255.0) / 100.0
                                  : v + 128.0;
                    break;
                }
                case ValueType::UINT16:
                    w = v / 256.0;
                    break;
                default:
                    throw Error("lab2uint8: unsupported LAB class",
                                0, 0, "lab2uint8", "", "numkit:lab2uint8:cls");
            }
            if (w < 0)   w = 0;
            if (w > 255) w = 255;
            od[lab_idx(L, p, ch)] = keel::as<keel::u8>(keel::round_i64(w));
        }
    }
    return out;
}

Value lab2uint16(const Value &lab, keel::Allocator *mr)
{
    if (lab.type() == ValueType::UINT16) return lab;
    lab_layout_argcheck(lab, "lab2uint16");
    auto L = detect_lab_layout(lab, "lab2uint16");
    Value out = L.is_3d
        ? Value::matrix3d(L.H, L.W, 3, ValueType::UINT16, mr)
        : Value::matrix(L.H, 3, ValueType::UINT16, mr);
    keel::u16 *od = out.uint16DataMut();

    for (keel::usize p = 0; p < L.npix; ++p) {
        for (keel::usize ch = 0; ch < 3; ++ch) {
            const keel::f64 v = lab.elemAsDouble(lab_idx(L, p, ch));
            keel::f64 w;
            switch (lab.type()) {
                case ValueType::SINGLE:
                case ValueType::DOUBLE: {
                    if (keel::is_nan(v)) { w = 65535.0; break; }
                    // MATLAB-compat: multiply first to keep integer L
                    // exact (v * 65280 / 100). Same fix as lab2uint8.
                    // For a/b: 65280/255 = 256 exact, so order doesn't
                    // matter — kept as-is.
                    w = (ch == 0) ? (v * 65280.0) / 100.0
                                  : (v + 128.0) * (65280.0 / 255.0);
                    break;
                }
                case ValueType::UINT8:
                    w = v * 256.0;
                    break;
                default:
                    throw Error("lab2uint16: unsupported LAB class",
                                0, 0, "lab2uint16", "", "numkit:lab2uint16:cls");
            }
            if (w < 0)     w = 0;
            if (w > 65535) w = 65535;
            od[lab_idx(L, p, ch)] = keel::as<keel::u16>(keel::round_i64(w));
        }
    }
    return out;
}

namespace {

void colorgradient_argcheck(const Value &C, const Value &w, keel::i32 n)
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

void wavelength2rgb_argcheck(keel::f64 gamma, keel::StringRef out_class)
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

void xyz2double_argcheck(const Value &xyz)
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

void contrast_argcheck(const Value &x, keel::i32 m)
{
    if (m < 2)
        throw Error("contrast: M must be >= 2",
                    0, 0, "contrast", "", "numkit:contrast:m");
    const keel::usize Nx = x.numel();
    if (Nx == 0)
        throw Error("contrast: input image must be non-empty",
                    0, 0, "contrast", "", "numkit:contrast:empty");
}

void brighten_argcheck(const Value &map, keel::f64 beta)
{
    if (!(beta > -1.0 && beta < 1.0))
        throw Error("brighten: BETA must be a scalar in the range (-1, 1)",
                    0, 0, "brighten", "", "numkit:brighten:beta");
    const auto &d = map.dims();
    if (d.is3D() || d.cols() != 3)
        throw Error("brighten: input must be an N-by-3 colormap",
                    0, 0, "brighten", "", "numkit:brighten:shape");
}

void xyz2uint16_argcheck(const Value &xyz)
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

void deltaE_argcheck(const Value &I1, const Value &I2)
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

void whitepoint_argcheck(keel::StringRef illuminant)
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

void cmap2gray_argcheck(const Value &cmap)
{
    const auto &d = cmap.dims();
    if (d.is3D() || d.cols() != 3 || d.rows() < 1)
        throw Error("cmap2gray: CMAP must be an N-by-3 colormap",
                    0, 0, "cmap2gray", "", "numkit:cmap2gray:shape");
}

void label2rgb_argcheck(const Value &L, const Value &cmap,
                        const Value &background)
{
    internal::requireImageClass(L, "label2rgb", "L", 1,
                                internal::ImgClasses::AnyNumericReal);
    if (!cmap.isEmpty() && !cmap.isChar() && !cmap.isString())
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

Value colorgradient(const Value &C, const Value &w, keel::i32 n, keel::Allocator *mr)
{
    colorgradient_argcheck(C, w, n);
    // colorgradient is reference-absent (Octave image package API) —
    // the nk-defined contract takes real numeric colours.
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

    keel::Array<keel::f64> wv;
    wv.reserve(K - 1);
    if (w.numel() == 0) {
        wv.resize(K - 1, 1.0);
    } else {
        if (keel::as<keel::i32>(w.numel()) != K - 1)
            throw Error("colorgradient: must have one weight per interval",
                        0, 0, "colorgradient", "", "numkit:colorgradient:w");
        for (keel::usize i = 0; i < w.numel(); ++i)
            wv.push_back(w.elemAsDouble(i));
    }

    keel::f64 total = 0.0;
    for (keel::f64 x : wv) total += x;
    if (total == 0.0) total = 1.0;
    keel::Array<keel::i32> wpos(K, 0);
    keel::f64 acc = 0.0;
    wpos[0] = 1;
    for (keel::i32 i = 0; i < K - 1; ++i) {
        acc += wv[(keel::usize)i];
        wpos[(keel::usize)(i + 1)] = keel::as<keel::i32>(
            1 + keel::round_i64((n - 1) * acc / total));
    }

    Value map = Value::matrix(keel::as<keel::usize>(n), 3,
                              ValueType::DOUBLE, mr);
    keel::f64 *md = map.doubleDataMut();

    auto Cval = [&](keel::i32 r, keel::i32 c) {
        return C.elemAsDouble(keel::as<keel::usize>(c) * (keel::usize)K + (keel::usize)r);
    };

    for (keel::i32 i = 0; i < K - 1; ++i) {
        const keel::i32 p0 = wpos[(keel::usize)i];
        const keel::i32 p1 = wpos[(keel::usize)(i + 1)];
        if (p0 == p1) continue;
        const keel::i32 len = p1 - p0 + 1;
        for (keel::i32 ch = 0; ch < 3; ++ch) {
            const keel::f64 a = Cval(i,     ch);
            const keel::f64 b = Cval(i + 1, ch);
            for (keel::i32 k = 0; k < len; ++k) {
                const keel::f64 t = (len == 1) ? 0.0 :
                                 keel::as<keel::f64>(k) / (len - 1);
                md[(keel::usize)ch * (keel::usize)n + (keel::usize)(p0 - 1 + k)] =
                    a + t * (b - a);
            }
        }
    }
    return map;
}

Value wavelength2rgb(const Value &wavelength, keel::StringRef out_class, keel::f64 gamma, keel::Allocator *mr)
{
    wavelength2rgb_argcheck(gamma, out_class);
    const auto &d = wavelength.dims();
    const keel::usize N = wavelength.numel();
    if (N == 0)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);

    Value out = (N == 1) ? Value::matrix(1, 3, ValueType::DOUBLE, mr)
                         : Value::matrix3d(d.rows(), d.cols(), 3, ValueType::DOUBLE, mr);
    const keel::usize plane = (N == 1) ? 1 : N;
    keel::f64 *od = out.doubleDataMut();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    (void)stem::image::wavelength_to_rgb_planar(
        wavelength.viewDouble(scratch), gamma,
        keel::MutArrayRef<keel::f64>(od + 0 * plane, N),
        keel::MutArrayRef<keel::f64>(od + 1 * plane, N),
        keel::MutArrayRef<keel::f64>(od + 2 * plane, N));

    if (out_class.empty() || out_class.equals_ignore_ascii_case("double")) return out;
    if (out_class.equals_ignore_ascii_case("single")) return im2single(out, mr);
    if (out_class.equals_ignore_ascii_case("uint8"))  return im2uint8(out, mr);
    if (out_class.equals_ignore_ascii_case("uint16")) return im2uint16(out, mr);
    if (out_class.equals_ignore_ascii_case("int16"))  return im2int16(out, mr);
    throw Error("wavelength2rgb: unsupported class",
                0, 0, "wavelength2rgb", "", "numkit:wavelength2rgb:cls");
}

Value colorangle(const Value &rgb1, const Value &rgb2, keel::Allocator *mr)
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
        (void)stem::image::colorangle_rgb(
            a.as_ref(), b.as_ref(),
            keel::MutArrayRef<keel::f64>(out.doubleDataMut(), N));
    }
    return out;
}

Value gray_cmap(keel::i32 n, keel::Allocator *mr)   { return build_colormap_value(stem::image::ColormapKind::Gray, n, mr); }
Value hot_cmap(keel::i32 n, keel::Allocator *mr)    { return build_colormap_value(stem::image::ColormapKind::Hot, n, mr); }
Value cool_cmap(keel::i32 n, keel::Allocator *mr)   { return build_colormap_value(stem::image::ColormapKind::Cool, n, mr); }
Value spring_cmap(keel::i32 n, keel::Allocator *mr) { return build_colormap_value(stem::image::ColormapKind::Spring, n, mr); }
Value summer_cmap(keel::i32 n, keel::Allocator *mr) { return build_colormap_value(stem::image::ColormapKind::Summer, n, mr); }
Value autumn_cmap(keel::i32 n, keel::Allocator *mr) { return build_colormap_value(stem::image::ColormapKind::Autumn, n, mr); }
Value winter_cmap(keel::i32 n, keel::Allocator *mr) { return build_colormap_value(stem::image::ColormapKind::Winter, n, mr); }
Value copper_cmap(keel::i32 n, keel::Allocator *mr) { return build_colormap_value(stem::image::ColormapKind::Copper, n, mr); }
Value pink_cmap(keel::i32 n, keel::Allocator *mr)   { return build_colormap_value(stem::image::ColormapKind::Pink, n, mr); }
Value hsv_cmap(keel::i32 n, keel::Allocator *mr)    { return build_colormap_value(stem::image::ColormapKind::Hsv, n, mr); }
Value flag_cmap(keel::i32 n, keel::Allocator *mr)   { return build_colormap_value(stem::image::ColormapKind::Flag, n, mr); }
Value prism_cmap(keel::i32 n, keel::Allocator *mr)  { return build_colormap_value(stem::image::ColormapKind::Prism, n, mr); }
Value lines_cmap(keel::i32 n, keel::Allocator *mr)  { return build_colormap_value(stem::image::ColormapKind::Lines, n, mr); }
Value bone_cmap(keel::i32 n, keel::Allocator *mr)   { return build_colormap_value(stem::image::ColormapKind::Bone, n, mr); }

Value rgb2lin(const Value &A, keel::Allocator *mr)
{
    Value in = (A.type() == ValueType::DOUBLE || A.type() == ValueType::SINGLE)
                   ? A : im2single(A, mr);
    Value out = Value::forDims(in.dims(), in.type(), mr);
    const keel::usize N = in.numel();
    if (in.type() == ValueType::DOUBLE) {
        (void)stem::image::srgb_to_linear_signed(
            keel::ArrayRef<keel::f64>(in.doubleData(), N),
            keel::MutArrayRef<keel::f64>(out.doubleDataMut(), N));
    } else {
        (void)stem::image::srgb_to_linear_signed(
            keel::ArrayRef<keel::f32>(in.singleData(), N),
            keel::MutArrayRef<keel::f32>(out.singleDataMut(), N));
    }
    return out;
}

Value xyz2double(const Value &xyz, keel::Allocator *mr)
{
    xyz2double_argcheck(xyz);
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

    Value out = ok_3d
        ? Value::matrix3d(d.rows(), d.cols(), d.pages(), ValueType::DOUBLE, mr)
        : Value::matrix(d.rows(), d.cols(), ValueType::DOUBLE, mr);
    const keel::usize N = xyz.numel();
    keel::f64 *od = out.doubleDataMut();
    if (t == ValueType::DOUBLE) {
        const keel::f64 *id = xyz.doubleData();
        for (keel::usize i = 0; i < N; ++i) od[i] = id[i];
    } else {
        // ICC: uint16 32768 ↔ 1.0 → divide by 32768.
        const keel::u16 *id = xyz.uint16Data();
        constexpr keel::f64 inv32768 = 1.0 / 32768.0;
        for (keel::usize i = 0; i < N; ++i)
            od[i] = keel::as<keel::f64>(id[i]) * inv32768;
    }
    return out;
}

Value contrast(const Value &x, keel::i32 m, keel::Allocator *mr)
{
    contrast_argcheck(x, m);
    if (m < 2)
        throw Error("contrast: M must be >= 2",
                    0, 0, "contrast", "", "numkit:contrast:m");
    const keel::usize Nx = x.numel();
    if (Nx == 0)
        throw Error("contrast: input image must be non-empty",
                    0, 0, "contrast", "", "numkit:contrast:empty");

    keel::f64 xmin = x.elemAsDouble(0), xmax = xmin;
    for (keel::usize i = 1; i < Nx; ++i) {
        const keel::f64 v = x.elemAsDouble(i);
        if (v < xmin) xmin = v;
        if (v > xmax) xmax = v;
    }
    const keel::f64 range = xmax - xmin;
    // MATLAB rounds (m-1)*(x-xmin)/range. With xmin == xmax, div by zero —
    // MATLAB yields NaN map; we throw to keep output well-defined.
    if (!(range > 0.0))
        throw Error("contrast: image must have non-zero intensity range",
                    0, 0, "contrast", "", "numkit:contrast:flat");

    keel::Array<keel::f64> sorted;
    sorted.reserve(Nx + keel::as<keel::usize>(m + 1));
    const keel::f64 inv_range = 1.0 / range;
    for (keel::usize i = 0; i < Nx; ++i) {
        const keel::f64 v = x.elemAsDouble(i);
        sorted.push_back(keel::round((m - 1) * (v - xmin) * inv_range));
    }
    for (keel::i32 k = 0; k <= m; ++k)
        sorted.push_back(keel::as<keel::f64>(k));
    keel::sort(sorted.begin(), sorted.end());

    // f = 1-based positions where sorted[i+1] != sorted[i].
    keel::Array<keel::f64> f;
    f.reserve(m);
    for (keel::usize i = 0; i + 1 < sorted.size(); ++i)
        if (sorted[i + 1] != sorted[i])
            f.push_back(keel::as<keel::f64>(i + 1));
    if (f.empty())
        return Value::matrix(0, 3, ValueType::DOUBLE, mr);
    const keel::f64 fmax = f.back();  // sorted, last is max
    const keel::usize N = f.size();
    Value out = Value::matrix(N, 3, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    for (keel::usize i = 0; i < N; ++i) {
        const keel::f64 v = f[i] / fmax;
        od[0 * N + i] = v;
        od[1 * N + i] = v;
        od[2 * N + i] = v;
    }
    return out;
}

Value brighten(const Value &map, keel::f64 beta, keel::Allocator *mr)
{
    brighten_argcheck(map, beta);
    if (!(beta > -1.0 && beta < 1.0))
        throw Error("brighten: BETA must be a scalar in the range (-1, 1)",
                    0, 0, "brighten", "", "numkit:brighten:beta");
    const keel::f64 gamma = (beta > 0.0) ? (1.0 - beta) : (1.0 / (1.0 + beta));
    const auto &d = map.dims();
    if (d.is3D() || d.cols() != 3)
        throw Error("brighten: input must be an N-by-3 colormap",
                    0, 0, "brighten", "", "numkit:brighten:shape");
    const keel::usize N = map.numel();
    Value out = Value::matrix(d.rows(), 3, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    for (keel::usize i = 0; i < N; ++i) {
        const keel::f64 v = map.elemAsDouble(i);
        od[i] = keel::pow(v, gamma);
    }
    return out;
}

Value xyz2uint16(const Value &xyz, keel::Allocator *mr)
{
    xyz2uint16_argcheck(xyz);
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

    Value out = ok_3d
        ? Value::matrix3d(d.rows(), d.cols(), d.pages(), ValueType::UINT16, mr)
        : Value::matrix(d.rows(), d.cols(), ValueType::UINT16, mr);
    const keel::usize N = xyz.numel();
    keel::u16 *od = out.uint16DataMut();
    if (t == ValueType::UINT16) {
        const keel::u16 *id = xyz.uint16Data();
        for (keel::usize i = 0; i < N; ++i) od[i] = id[i];
    } else {
        const keel::f64 *id = xyz.doubleData();
        for (keel::usize i = 0; i < N; ++i) {
            const keel::f64 v = id[i] * 32768.0;
            keel::i64 r = (v <= 0.0) ? 0L : keel::round_i64(v);
            if (r < 0L) r = 0L;
            if (r > 65535L) r = 65535L;
            od[i] = keel::as<keel::u16>(r);
        }
    }
    return out;
}

Value deltaE(const Value &I1, const Value &I2, bool isInputLab, keel::Allocator *mr)
{
    deltaE_argcheck(I1, I2);
    const auto &d1 = I1.dims();
    const auto &d2 = I2.dims();

    // Determine output shape based on input dims.
    keel::usize out_h, out_w;
    if (!d1.is3D() && !d2.is3D()) {
        if (d1.cols() != 3 || d2.cols() != 3 ||
            d1.rows() != d2.rows())
            throw Error("deltaE: M-by-3 inputs must agree in row count",
                        0, 0, "deltaE", "", "numkit:deltaE:size");
        out_h = d1.rows();
        out_w = 1;
    } else if (d1.is3D() && d2.is3D()) {
        if (d1.pages() != 3 || d2.pages() != 3 ||
            d1.rows() != d2.rows() || d1.cols() != d2.cols())
            throw Error("deltaE: H-by-W-by-3 inputs must agree in size",
                        0, 0, "deltaE", "", "numkit:deltaE:size");
        out_h = d1.rows();
        out_w = d1.cols();
    } else {
        throw Error("deltaE: I1 and I2 must both be M-by-3 or H-by-W-by-3",
                    0, 0, "deltaE", "", "numkit:deltaE:size");
    }

    // Class promotion: double if either is double, else single.
    const bool to_double = (I1.type() == ValueType::DOUBLE) ||
                           (I2.type() == ValueType::DOUBLE);
    Value A = to_double ? im2double(I1, mr) : im2single(I1, mr);
    Value B = to_double ? im2double(I2, mr) : im2single(I2, mr);
    if (!isInputLab) {
        A = rgb2lab(A, mr);
        B = rgb2lab(B, mr);
    }

    Value out = Value::matrix(out_h, out_w,
                              to_double ? ValueType::DOUBLE : ValueType::SINGLE,
                              mr);
    const keel::usize plane = out_h * out_w;
    for (keel::usize i = 0; i < plane; ++i) {
        const keel::f64 l1 = A.elemAsDouble(0 * plane + i);
        const keel::f64 a1 = A.elemAsDouble(1 * plane + i);
        const keel::f64 b1 = A.elemAsDouble(2 * plane + i);
        const keel::f64 l2 = B.elemAsDouble(0 * plane + i);
        const keel::f64 a2 = B.elemAsDouble(1 * plane + i);
        const keel::f64 b2 = B.elemAsDouble(2 * plane + i);
        const keel::f64 dl = l1 - l2, da = a1 - a2, db = b1 - b2;
        const keel::f64 v = keel::sqrt(dl*dl + da*da + db*db);
        if (to_double) out.doubleDataMut()[i] = v;
        else           out.singleDataMut()[i] = keel::as<keel::f32>(v);
    }
    return out;
}

Value whitepoint(keel::StringRef illuminant, keel::Allocator *mr)
{
    whitepoint_argcheck(illuminant);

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
    else
        throw Error(keel::format("whitepoint: unsupported illuminant '{}' "
                                 "(use a, c, d50, d55, d65, e, or icc)",
                                 illuminant),
                    0, 0, "whitepoint", "", "numkit:whitepoint:illum");

    Value out = Value::matrix(1, 3, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    od[0] = X; od[1] = Y; od[2] = Z;
    return out;
}

Value lin2rgb(const Value &A, keel::Allocator *mr)
{
    Value in = (A.type() == ValueType::DOUBLE || A.type() == ValueType::SINGLE)
                   ? A : im2single(A, mr);
    Value out = Value::forDims(in.dims(), in.type(), mr);
    const keel::usize N = in.numel();
    if (in.type() == ValueType::DOUBLE) {
        (void)stem::image::linear_to_srgb_signed(
            keel::ArrayRef<keel::f64>(in.doubleData(), N),
            keel::MutArrayRef<keel::f64>(out.doubleDataMut(), N));
    } else {
        (void)stem::image::linear_to_srgb_signed(
            keel::ArrayRef<keel::f32>(in.singleData(), N),
            keel::MutArrayRef<keel::f32>(out.singleDataMut(), N));
    }
    return out;
}

Value white_cmap(keel::i32 n, keel::Allocator *mr)
{
    return build_colormap_value(stem::image::ColormapKind::White, n, mr);
}

Value cmap2gray(const Value &cmap, keel::Allocator *mr)
{
    cmap2gray_argcheck(cmap);
    const auto &d = cmap.dims();
    if (d.is3D() || d.cols() != 3 || d.rows() < 1)
        throw Error("cmap2gray: CMAP must be an N-by-3 colormap",
                    0, 0, "cmap2gray", "", "numkit:cmap2gray:shape");
    const keel::usize N = d.rows();
    Value out = Value::matrix(N, 3, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    // MATLAB R2020b+ derives Y from inv(YIQ→RGB) — first row of inv
    // matrix [1 0.956 0.621; 1 -0.272 -0.647; 1 -1.106 1.703]. Full
    // double-precision (matches MATLAB's runtime `inv` to 1 ULP):
    // [0.29893602129377539, 0.58704307445112136, 0.11402090425510331].
    // Output is N×3 with the same grayscale value replicated across
    // R/G/B, clipped to [0, 1].
    constexpr keel::f64 Cr = 0.29893602129377539;
    constexpr keel::f64 Cg = 0.58704307445112136;
    constexpr keel::f64 Cb = 0.11402090425510331;
    for (keel::usize i = 0; i < N; ++i) {
        const keel::f64 r = cmap.elemAsDouble(0 * N + i);
        const keel::f64 g = cmap.elemAsDouble(1 * N + i);
        const keel::f64 b = cmap.elemAsDouble(2 * N + i);
        keel::f64 y = Cr * r + Cg * g + Cb * b;
        if (y < 0.0) y = 0.0;
        if (y > 1.0) y = 1.0;
        od[0 * N + i] = y;
        od[1 * N + i] = y;
        od[2 * N + i] = y;
    }
    return out;
}

Value label2rgb(const Value &L, const Value &cmap, const Value &background, keel::Allocator *mr)
{
    label2rgb_argcheck(L, cmap, background);
    internal::requireImageClass(L, "label2rgb", "L", 1,
                                internal::ImgClasses::AnyNumericReal);
    if (!cmap.isEmpty() && !cmap.isChar() && !cmap.isString())
        internal::requireColormap(cmap, "label2rgb", 2);
    const auto &dL = L.dims();
    const keel::usize H = dL.rows();
    const keel::usize W = dL.cols();
    if (dL.is3D() && dL.pages() != 1)
        throw Error("label2rgb: L must be a 2-D labelled image",
                    0, 0, "label2rgb", "", "numkit:label2rgb:dims");

    if (cmap.dims().cols() != 3)
        throw Error("label2rgb: CMAP must be N-by-3",
                    0, 0, "label2rgb", "", "numkit:label2rgb:cmap");
    const keel::usize N = cmap.dims().rows();

    keel::f64 bg[3] = {1.0, 1.0, 1.0};
    if (background.numel() == 3) {
        bg[0] = background.elemAsDouble(0);
        bg[1] = background.elemAsDouble(1);
        bg[2] = background.elemAsDouble(2);
    } else if (background.numel() != 0)
        throw Error("label2rgb: background must be a 3-element RGB triplet",
                    0, 0, "label2rgb", "", "numkit:label2rgb:bg");

    Value out = Value::matrix3d(H, W, 3, ValueType::UINT8, mr);
    if (H == 0 || W == 0) return out;
    keel::u8 *od = out.uint8DataMut();
    const keel::usize plane = H * W;
    const keel::f64 *cd = cmap.doubleData();

    auto sat = [](keel::f64 v) -> keel::u8 {
        v = keel::round(v * 255.0);
        if (v < 0)   v = 0;
        if (v > 255) v = 255;
        return keel::as<keel::u8>(v);
    };

    for (keel::usize i = 0; i < plane; ++i) {
        const keel::f64 lv = L.elemAsDouble(i);
        const keel::i64 lab = keel::as<keel::i64>(lv);
        if (lv < 0 || lab != keel::as<keel::i64>(lv))
            throw Error("label2rgb: L must be non-negative integer-valued",
                        0, 0, "label2rgb", "", "numkit:label2rgb:value");
        if (lab == 0) {
            od[0 * plane + i] = sat(bg[0]);
            od[1 * plane + i] = sat(bg[1]);
            od[2 * plane + i] = sat(bg[2]);
        } else {
            const keel::usize row = keel::as<keel::usize>(lab) - 1;
            if (row >= N)
                throw Error("label2rgb: CMAP has fewer rows than max label",
                            0, 0, "label2rgb", "", "numkit:label2rgb:short");
            // cmap is N×3 column-major: idx[row, ch] = ch * N + row.
            od[0 * plane + i] = sat(cd[0 * N + row]);
            od[1 * plane + i] = sat(cd[1 * N + row]);
            od[2 * plane + i] = sat(cd[2 * N + row]);
        }
    }
    return out;
}

} // namespace numkit::image

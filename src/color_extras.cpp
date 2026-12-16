// toolboxes/image/src/color/color_extras.cpp
//
// Image Toolbox color-conversion extras.

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/math.h>
#include <keel/format.h>
#include <stem/image.h>
#include <keel/memory.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/string.h>
#include <keel/utf8.h>
#include <numkit/image.hpp>
#include "type_gates.hpp"
#include "image_internal.hpp"

#include <numkit/sys/rng_context.hpp>
#include <numkit/value/value_factory.hpp>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/transform.hpp>
#include <numkit/value/coercions.hpp>

#include <keel/static_array.h>

namespace numkit::image {

namespace {

void checkRgb2lightnessArgs(const Value &RGB)
{
    const ValueType t0 = RGB.type();
    if (!(t0 == ValueType::DOUBLE || t0 == ValueType::SINGLE
          || t0 == ValueType::UINT8 || t0 == ValueType::UINT16) || RGB.isComplex())
        internal::requireImageClass(RGB, "rgb2lightness", "RGB", 1,
                                    internal::ImgClasses::FloatOnly);
    if (!RGB.dims().is3D() || RGB.dims().pages() != 3)
        throw Error("rgb2lightness: input must be H×W×3",
                    0, 0, "rgb2lightness", "", "numkit:rgb2lightness:Shape");
}

void checkRgb2indInmapArgs(const Value &RGB, const Value &cmap)
{
    if (!RGB.dims().is3D() || RGB.dims().pages() != 3)
        throw Error("rgb2ind: input must be H×W×3",
                    0, 0, "rgb2ind", "", "numkit:rgb2ind:Shape");
    if (cmap.dims().is3D() || cmap.dims().cols() != 3)
        throw Error("rgb2ind: colormap must be K×3",
                    0, 0, "rgb2ind", "", "numkit:rgb2ind:CmapShape");
}

void checkRgbwide2ycbcrArgs(const Value &RGB, keel::i32 bits_per_sample)
{
    if (bits_per_sample != 10 && bits_per_sample != 12)
        throw Error("rgbwide2ycbcr: BPS must be 10 or 12",
                    0, 0, "rgbwide2ycbcr", "", "numkit:rgbwide2ycbcr:bps");
    if (RGB.type() != ValueType::UINT16)
        throw Error("rgbwide2ycbcr: RGB must be UINT16",
                    0, 0, "rgbwide2ycbcr", "", "numkit:rgbwide2ycbcr:class");

    const auto &d = RGB.dims();
    if (d.is3D()) {
        if (d.pages() != 3)
            throw Error("rgbwide2ycbcr: H×W×3 image expected",
                        0, 0, "rgbwide2ycbcr", "", "numkit:rgbwide2ycbcr:shape");
    } else {
        if (d.cols() != 3)
            throw Error("rgbwide2ycbcr: p×3 colour list expected",
                        0, 0, "rgbwide2ycbcr", "", "numkit:rgbwide2ycbcr:shape");
    }
}

void checkCmuniqueXmArgs(const Value &MAP)
{
    if (MAP.dims().cols() != 3 || MAP.dims().is3D())
        throw Error("cmunique: MAP must be N×3",
                    0, 0, "cmunique", "", "numkit:cmunique:map");
}

void checkCmuniqueRgbArgs(const Value &RGB)
{
    if (!RGB.dims().is3D() || RGB.dims().pages() != 3)
        throw Error("cmunique: RGB must be H×W×3",
                    0, 0, "cmunique", "", "numkit:cmunique:rgb");
}

void checkCmuniqueIArgs(const Value &I)
{
    if (I.dims().ndims() > 2)
        throw Error("cmunique: I must be a 2-D intensity image",
                    0, 0, "cmunique", "", "numkit:cmunique:i");
}

void checkYcbcr2rgbwideArgs(const Value &YCBCR, keel::i32 bits_per_sample)
{
    if (bits_per_sample != 10 && bits_per_sample != 12)
        throw Error("ycbcr2rgbwide: BPS must be 10 or 12",
                    0, 0, "ycbcr2rgbwide", "", "numkit:ycbcr2rgbwide:bps");
    if (YCBCR.type() != ValueType::UINT16)
        throw Error("ycbcr2rgbwide: YCBCR must be UINT16",
                    0, 0, "ycbcr2rgbwide", "", "numkit:ycbcr2rgbwide:class");

    const auto &d = YCBCR.dims();
    if (d.is3D()) {
        if (d.pages() != 3)
            throw Error("ycbcr2rgbwide: H×W×3 image expected",
                        0, 0, "ycbcr2rgbwide", "", "numkit:ycbcr2rgbwide:shape");
    } else {
        if (d.cols() != 3)
            throw Error("ycbcr2rgbwide: p×3 colour list expected",
                        0, 0, "ycbcr2rgbwide", "", "numkit:ycbcr2rgbwide:shape");
    }
}

Value cmunique_to_double(const Value &v, keel::Allocator *mr)
{
    const ValueType vt = v.type();
    if (vt != ValueType::UINT8 && vt != ValueType::UINT16 &&
        vt != ValueType::DOUBLE && vt != ValueType::SINGLE)
        throw Error("cmunique: unsupported image class",
                    0, 0, "cmunique", "", "numkit:cmunique:cls");
    return (vt == ValueType::DOUBLE) ? v : detail::im2double(v, mr);
}

keel::Pair<Value, Value>
cmunique_core_idx0(keel::ArrayRef<keel::usize> idx_in, keel::usize H, keel::usize W,
                   keel::ArrayRef<keel::f64> map_in, keel::usize M,
                   keel::Allocator *mr)
{
    const keel::usize N = idx_in.size();
    keel::Array<keel::usize> idx_out(N, mr);
    auto cmap_res = stem::image::colormap_unique(
        idx_in,
        (M > 0u) ? map_in.slice(0u, M) : keel::ArrayRef<keel::f64>{},
        (M > 0u) ? map_in.slice(M, M) : keel::ArrayRef<keel::f64>{},
        (M > 0u) ? map_in.slice(2u * M, M) : keel::ArrayRef<keel::f64>{},
        idx_out.as_mut_ref(), mr);
    stem::image::PlanarColormap cmap_u = cmap_res.is_ok()
                                             ? keel::move(*cmap_res)
                                             : stem::image::PlanarColormap(mr);

    const keel::usize nmap2 = cmap_u.r.size();
    const keel::usize max_c = stem::image::max_plus_one_usize(idx_out.as_ref());
    const bool to_uint8 = (max_c <= 256u);

    Value Y = to_uint8
        ? fromBuffer(Dims(H, W), idx_out.as_ref(), ValueType::UINT8, mr)
        : numkit::fromIndices0Based(Dims(H, W), idx_out.as_ref(), mr);

    Value newmap = Value::matrix(nmap2, 3, ValueType::DOUBLE, mr);
    keel::f64 *np = newmap.dataMut<keel::f64>();
    if (nmap2 > 0) {
        keel::copy_n(cmap_u.r.data(), nmap2, np);
        keel::copy_n(cmap_u.g.data(), nmap2, np + nmap2);
        keel::copy_n(cmap_u.b.data(), nmap2, np + 2 * nmap2);
    }
    return {keel::move(Y), keel::move(newmap)};
}

stem::image::WideColorSpace parse_wide_cs(keel::i32 bits_per_sample, keel::StringRef color_space,
                                          keel::StringRef linearization, keel::StringRef fn)
{
    const bool is_bt2020 = (color_space.equals_ignore_ascii_case("bt.2020")
                            || color_space.equals_ignore_ascii_case("bt2020"));
    const bool is_bt2100 = (color_space.equals_ignore_ascii_case("bt.2100")
                            || color_space.equals_ignore_ascii_case("bt2100"));
    if (!is_bt2020 && !is_bt2100)
        throw Error(keel::format("{}: ColorSpace must be 'BT.2020' or 'BT.2100'", fn),
                    0, 0, fn, "", keel::format("numkit:{}:cs", fn));
    if (bits_per_sample != 10 && bits_per_sample != 12)
        throw Error(keel::format("{}: bits_per_sample must be 10 or 12", fn),
                    0, 0, fn, "", "numkit:rgbwide2xyz:bps");
    if (is_bt2020) return stem::image::WideColorSpace::Bt2020;
    return linearization.equals_ignore_ascii_case("hlg")
               ? stem::image::WideColorSpace::Bt2100Hlg
               : stem::image::WideColorSpace::Bt2100Pq;
}

inline keel::usize channels_of(const Value &I)
{
    return I.dims().is3D() ? I.dims().pages() : 1u;
}

Value pad_zeros(const Value &I, keel::usize outH, keel::usize outW, keel::Allocator *mr)
{
    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    const keel::usize C = channels_of(I);
    if (H == outH && W == outW) return I;
    const Dims outDims = (C == 1u) ? Dims(outH, outW) : Dims(outH, outW, C);
    return transformByElemWidthToDims(I, outDims, mr, [&](auto src, auto dst) {
        stem::image::pad_zeros_3d(src, H, W, C, outH, outW, dst);
    });
}

Value scale_grayscale_image(const Value &I, keel::Allocator *mr)
{
    if (I.isLogical()) return I;
    const keel::usize N = I.numel();
    Value out = (I.dims().is3D())
        ? Value::matrix3d(I.dims().rows(), I.dims().cols(),
                          I.dims().pages(), ValueType::SINGLE, mr)
        : Value::matrix(I.dims().rows(), I.dims().cols(), ValueType::SINGLE, mr);
    if (N == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    stem::image::scale_f64_to_unit_f32(coerce::viewDouble(I, scratch), out.spanMut<keel::f32>());
    return out;
}

void scale_two_grayscale_images(Value &A, Value &B, keel::Allocator *mr)
{
    Value outA = (A.dims().is3D())
        ? Value::matrix3d(A.dims().rows(), A.dims().cols(),
                          A.dims().pages(), ValueType::SINGLE, mr)
        : Value::matrix(A.dims().rows(), A.dims().cols(), ValueType::SINGLE, mr);
    Value outB = (B.dims().is3D())
        ? Value::matrix3d(B.dims().rows(), B.dims().cols(),
                          B.dims().pages(), ValueType::SINGLE, mr)
        : Value::matrix(B.dims().rows(), B.dims().cols(), ValueType::SINGLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    stem::image::scale_two_f64_to_unit_f32(
        coerce::viewDouble(A, scratch), coerce::viewDouble(B, scratch),
        outA.spanMut<keel::f32>(), outB.spanMut<keel::f32>());
    A = keel::move(outA);
    B = keel::move(outB);
}

void make_similar(Value &A, Value &B, keel::StringRef scaling, keel::Allocator *mr)
{
    const bool aIsRGB = A.dims().is3D();
    const bool bIsRGB = B.dims().is3D();
    if (!aIsRGB && !bIsRGB) {
        if (scaling == "joint") {
            scale_two_grayscale_images(A, B, mr);
        } else if (scaling == "independent") {
            A = scale_grayscale_image(A, mr);
            B = scale_grayscale_image(B, mr);
        }
        A = detail::im2uint8(A, mr);
        B = detail::im2uint8(B, mr);
    } else if (aIsRGB && bIsRGB) {
        A = detail::im2uint8(A, mr);
        B = detail::im2uint8(B, mr);
    } else if (aIsRGB && !bIsRGB) {
        if (scaling != "none") B = scale_grayscale_image(B, mr);
        Value Bg = detail::im2uint8(B, mr);
        const keel::usize H = Bg.dims().rows();
        const keel::usize W = Bg.dims().cols();
        Value Brep = Value::matrix3d(H, W, 3, ValueType::UINT8, mr);
        stem::image::replicate_plane_3x_u8(Bg.span<keel::u8>(), Brep.spanMut<keel::u8>());
        B = keel::move(Brep);
        A = detail::im2uint8(A, mr);
    } else {
        if (scaling != "none") A = scale_grayscale_image(A, mr);
        Value Ag = detail::im2uint8(A, mr);
        const keel::usize H = Ag.dims().rows();
        const keel::usize W = Ag.dims().cols();
        Value Arep = Value::matrix3d(H, W, 3, ValueType::UINT8, mr);
        stem::image::replicate_plane_3x_u8(Ag.span<keel::u8>(), Arep.spanMut<keel::u8>());
        A = keel::move(Arep);
        B = detail::im2uint8(B, mr);
    }
}

void checkImfuseArgs(keel::StringRef method, keel::StringRef scaling, const Value &channels)
{
    if (method != "falsecolor" && method != "blend" && method != "diff" &&
        method != "checkerboard" && method != "montage")
        throw Error(keel::format("imfuse: unknown METHOD '{}' "
                                 "(allowed: falsecolor / blend / diff / "
                                 "checkerboard / montage)", method),
                    0, 0, "imfuse", "", "numkit:imfuse:method");
    if (scaling != "independent" && scaling != "joint" && scaling != "none")
        throw Error(keel::format("imfuse: unknown SCALING '{}'", scaling),
                    0, 0, "imfuse", "", "numkit:imfuse:scaling");
    if (method == "falsecolor" && channels.numel() == 3) {
        keel::ArenaTemp scratch = keel::get_scratch(nullptr);
        keel::StaticArray<keel::i32, 3> ch{};
        if (!stem::image::parse_imfuse_channels(coerce::viewDouble(channels, scratch), ch.as_mut_ref()))
            throw Error("imfuse: ColorChannels values must be 0, 1, or 2",
                        0, 0, "imfuse", "", "numkit:imfuse:channels");
    }
}

void checkTonemapArgs(const Value &HDR, keel::f64 lremap_lo, keel::f64 lremap_hi,
                      keel::f64 saturation, keel::i32 ntilesR, keel::i32 ntilesC)
{
    internal::requireImageClass(HDR, "tonemap", "HDR", 1,
                                internal::ImgClasses::FloatOnly);
    if (!(lremap_lo >= 0.0 && lremap_lo <= 1.0
       && lremap_hi >= 0.0 && lremap_hi <= 1.0
       && lremap_lo < lremap_hi))
        throw Error("tonemap: AdjustLightness must satisfy "
                    "0 <= lo < hi <= 1",
                    0, 0, "tonemap", "", "numkit:tonemap:adjust");
    if (!(saturation >= 0))
        throw Error("tonemap: AdjustSaturation must be non-negative",
                    0, 0, "tonemap", "", "numkit:tonemap:sat");
    if (ntilesR < 2 || ntilesC < 2)
        throw Error("tonemap: NumberOfTiles values must be >= 2",
                    0, 0, "tonemap", "", "numkit:tonemap:tiles");
    if (HDR.dims().is3D() && HDR.dims().pages() != 3)
        throw Error("tonemap: HDR must be H×W or H×W×3",
                    0, 0, "tonemap", "", "numkit:tonemap:shape");
}

Value build_named_cmap(stem::image::ColormapKind kind, keel::i32 m, keel::Allocator *mr)
{
    if (m < 1) m = 1;
    const keel::usize mu = keel::as<keel::usize>(m);
    Value out = Value::matrix(mu, 3, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::discard(stem::image::generate_colormap(
        kind,
        keel::MutMatRef<keel::f64>(out.spanMut<keel::f64>(), mu, 3u),
        scratch.allocator()));
    return out;
}

Value shuffle_cmap_default_seed(const Value &cmap, keel::Allocator *mr)
{
    const keel::usize N = cmap.dims().rows();
    Value out = Value::matrix(N, 3, ValueType::DOUBLE, mr);
    if (N == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> uniforms(N, 0.0, scratch.allocator());
    sys::RngContext::fillRes53Seeded(0u, uniforms.as_mut_ref());
    stem::image::permute_cmap_by_uniforms(
        cmap.span<keel::f64>(), N, uniforms.as_ref(),
        out.spanMut<keel::f64>(), scratch.allocator());
    return out;
}

Value greedy_graph_coloring(keel::ArrayRef<keel::i32> labs, keel::usize H, keel::usize W,
                            const Value &cmap, keel::Allocator *mr)
{
    const keel::usize N = cmap.dims().rows();
    const keel::f64 *cd = cmap.data<keel::f64>();
    auto res = stem::image::greedy_graph_coloring_2d(
        keel::MatRef<keel::i32>(labs, H, W),
        keel::ArrayRef<keel::f64>(cd, N),
        keel::ArrayRef<keel::f64>(cd + N, N),
        keel::ArrayRef<keel::f64>(cd + 2 * N, N), mr);

    Value out = Value::matrix(N, 3, ValueType::DOUBLE, mr);
    keel::f64 *od = out.dataMut<keel::f64>();
    if (res.is_ok() && N > 0) {
        keel::copy_n(res->r.data(), N, od);
        keel::copy_n(res->g.data(), N, od + N);
        keel::copy_n(res->b.data(), N, od + 2 * N);
    }
    return out;
}

void checkLabeloverlayArgs(const Value &A_in, const Value &L_in, keel::f64 transparency)
{
    const auto &dA = A_in.dims();
    const keel::usize H = dA.rows();
    const keel::usize W = dA.cols();
    if (H == 0 || W == 0)
        throw Error("labeloverlay: A must be nonempty",
                    0, 0, "labeloverlay", "", "numkit:labeloverlay:emptyA");
    const bool isRGB = dA.is3D() && dA.pages() == 3;
    const bool isGray = !dA.is3D() || (dA.is3D() && dA.pages() == 1);
    if (!isRGB && !isGray)
        throw Error("labeloverlay: A must be grayscale (H×W) or RGB (H×W×3)",
                    0, 0, "labeloverlay", "", "numkit:labeloverlay:shapeA");

    const auto &dL = L_in.dims();
    if (dL.is3D() && dL.pages() != 1)
        throw Error("labeloverlay: L must be 2-D",
                    0, 0, "labeloverlay", "", "numkit:labeloverlay:shapeL");
    if (dL.rows() != H || dL.cols() != W)
        throw Error("labeloverlay: size(L) must match size(A,1:2)",
                    0, 0, "labeloverlay", "", "numkit:labeloverlay:sizeMismatch");

    if (!keel::is_finite(transparency) || transparency < 0 || transparency > 1)
        throw Error("labeloverlay: Transparency must be in [0, 1]",
                    0, 0, "labeloverlay", "",
                    "numkit:labeloverlay:transparency");
}

} // anonymous

Value rgb2lightnessCore(const Value &RGB, keel::Allocator *mr)
{
    checkRgb2lightnessArgs(RGB);
    Value lab = detail::rgb2lab(RGB, mr);
    const keel::usize H = lab.dims().rows();
    const keel::usize W = lab.dims().cols();
    const ValueType outT = (RGB.type() == ValueType::DOUBLE) ? ValueType::DOUBLE : ValueType::SINGLE;
    if (H == 0 || W == 0) return Value::matrix(H, W, outT, mr);
    if (lab.type() == ValueType::SINGLE)
        return fromBuffer(Dims(H, W), lab.span<keel::f32>().slice(0u, H * W), outT, mr);
    return fromBuffer(Dims(H, W), lab.span<keel::f64>().slice(0u, H * W), outT, mr);
}

keel::Pair<Value, Value>
rgb2indCore(const Value &RGB, const Value &in2, bool dither, keel::Allocator *mr)
{
    if (!RGB.isNumeric() || RGB.isComplex())
        throw Error("rgb2ind: RGB must be a real numeric HxWx3 image",
                    0, 0, "rgb2ind", "", "numkit:rgb2ind:Type");
    if (!RGB.dims().is3D() || RGB.dims().pages() != 3u)
        throw Error("rgb2ind: input must be HxWx3",
                    0, 0, "rgb2ind", "", "numkit:rgb2ind:Shape");
    if (!in2.isNumeric() || in2.isComplex())
        throw Error("rgb2ind: second argument must be Q, tol, or a Kx3 colormap",
                    0, 0, "rgb2ind", "", "numkit:rgb2ind:In2Type");

    const keel::usize H = RGB.dims().rows();
    const keel::usize W = RGB.dims().cols();
    const keel::usize HW = H * W;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value rgbD = (RGB.type() == ValueType::DOUBLE)
        ? RGB
        : detail::im2double(RGB, scratch.allocator());
    const auto pix = coerce::viewDouble(rgbD, scratch);

    if (in2.numel() == 1u) {
        const keel::f64 v = in2.toScalar();
        if (!keel::is_finite(v) || v <= 0.0)
            throw Error("rgb2ind: Q or tol must be positive and finite",
                        0, 0, "rgb2ind", "", "numkit:rgb2ind:Range");

        const bool isTol = (v < 1.0);
        if (!isTol && (v != keel::floor(v) || v > 65536.0))
            throw Error("rgb2ind: Q must be an integer in [1, 65536]",
                        0, 0, "rgb2ind", "", "numkit:rgb2ind:BadQ");

        keel::Array<keel::u32> out_idx(HW, scratch.allocator());
        keel::Array<keel::f64> mapBuf(scratch.allocator());
        keel::Result<keel::usize> res = isTol
            ? stem::image::rgb2ind_uniform_tol(
                  (HW > 0u) ? pix.slice(0u, HW) : keel::ArrayRef<keel::f64>{},
                  (HW > 0u) ? pix.slice(HW, HW) : keel::ArrayRef<keel::f64>{},
                  (HW > 0u) ? pix.slice(2u * HW, HW) : keel::ArrayRef<keel::f64>{},
                  H, W, v, dither, out_idx.as_mut_ref(), mapBuf, scratch.allocator())
            : stem::image::rgb2ind_minvar_quant(
                  (HW > 0u) ? pix.slice(0u, HW) : keel::ArrayRef<keel::f64>{},
                  (HW > 0u) ? pix.slice(HW, HW) : keel::ArrayRef<keel::f64>{},
                  (HW > 0u) ? pix.slice(2u * HW, HW) : keel::ArrayRef<keel::f64>{},
                  H, W, keel::as<keel::usize>(v), dither, out_idx.as_mut_ref(), mapBuf, scratch.allocator());
        if (res.is_err())
            throw Error("rgb2ind: color quantization failed", 0, 0, "rgb2ind", "", "numkit:rgb2ind:Quant");

        const keel::usize K = *res;
        const ValueType idxT = (K <= 256u) ? ValueType::UINT8 : ValueType::UINT16;
        Value outMap = Value::matrix(K, 3u, ValueType::DOUBLE, mr);
        if (K > 0u) keel::copy_n(mapBuf.data(), 3u * K, outMap.dataMut<keel::f64>());
        Value outX = (HW == 0u) ? Value::matrix(H, W, idxT, mr)
                                : fromBuffer(Dims(H, W), out_idx.as_ref(), idxT, mr);
        return {outX, outMap};
    }

    checkRgb2indInmapArgs(RGB, in2);
    const keel::usize K = in2.dims().rows();
    if (K == 0u || K > 65536u)
        throw Error("rgb2ind: colormap must have 1 to 65536 entries",
                    0, 0, "rgb2ind", "", "numkit:rgb2ind:CmapSize");
    const Value cmapD = (in2.type() == ValueType::DOUBLE) ? in2 : detail::im2double(in2, mr);
    const Value cmapOut = (in2.type() == ValueType::DOUBLE) ? in2 : cmapD;
    const ValueType idxT = (K <= 256u) ? ValueType::UINT8 : ValueType::UINT16;
    if (HW == 0u) return {Value::matrix(H, W, idxT, mr), cmapOut};

    const auto cm = coerce::viewDouble(cmapD, scratch);
    keel::Array<keel::u32> out_idx(HW, scratch.allocator());
    if (stem::image::rgb2ind_map(
            pix.slice(0u, HW), pix.slice(HW, HW), pix.slice(2u * HW, HW),
            H, W,
            cm.slice(0u, K), cm.slice(K, K), cm.slice(2u * K, K),
            dither, out_idx.as_mut_ref(), scratch.allocator()).is_err())
        throw Error("rgb2ind: palette mapping failed", 0, 0, "rgb2ind", "", "numkit:rgb2ind:Map");

    return {fromBuffer(Dims(H, W), out_idx.as_ref(), idxT, mr), cmapOut};
}

keel::Pair<Value, Value>
rgb2indInmapCore(const Value &RGB, const Value &cmap, keel::Allocator *mr)
{
    return rgb2indCore(RGB, cmap, false, mr);
}

Value rgbwide2ycbcrCore(const Value &RGB, keel::i32 bits_per_sample, keel::Allocator *mr)
{
    checkRgbwide2ycbcrArgs(RGB, bits_per_sample);
    const auto &d = RGB.dims();
    const bool is_image = d.is3D();
    const keel::usize H = d.rows();
    const keel::usize W = is_image ? d.cols() : 1;
    const keel::usize N = H * W;

    Value out = is_image ? Value::matrix3d(H, W, 3, ValueType::UINT16, mr)
                         : Value::matrix(H, 3, ValueType::UINT16, mr);
    const keel::u16 *src = RGB.data<keel::u16>();
    keel::u16 *dst = out.dataMut<keel::u16>();
    const keel::usize n = is_image ? N : H;
    keel::discard(stem::image::rgbwide_to_ycbcr_planar(
        keel::ArrayRef<keel::u16>(src, n),
        keel::ArrayRef<keel::u16>(src + n, n),
        keel::ArrayRef<keel::u16>(src + 2 * n, n),
        bits_per_sample,
        keel::MutArrayRef<keel::u16>(dst, n),
        keel::MutArrayRef<keel::u16>(dst + n, n),
        keel::MutArrayRef<keel::u16>(dst + 2 * n, n)));
    return out;
}

keel::Pair<Value, Value>
cmuniqueXmCore(const Value &X, const Value &MAP, keel::Allocator *mr)
{
    checkCmuniqueXmArgs(MAP);
    const keel::usize M = MAP.dims().rows();
    const keel::usize H = X.dims().rows();
    const keel::usize W = X.dims().cols();
    const keel::usize N = X.numel();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> idx_in(N, scratch.allocator());
    const bool isInt = (X.type() == ValueType::UINT8 || X.type() == ValueType::UINT16);
    stem::image::cmunique_prep_indices_0based(coerce::viewDouble(X, scratch), isInt, idx_in.as_mut_ref());
    return cmunique_core_idx0(idx_in.as_ref(), H, W, coerce::viewDouble(MAP, scratch), M, mr);
}

keel::Pair<Value, Value>
cmuniqueRgbCore(const Value &RGB, keel::Allocator *mr)
{
    checkCmuniqueRgbArgs(RGB);
    const keel::usize H = RGB.dims().rows();
    const keel::usize W = RGB.dims().cols();
    const keel::usize N = H * W;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value rgbD = cmunique_to_double(RGB, scratch.allocator());
    keel::Array<keel::usize> idx(N, scratch.allocator());
    keel::iota(idx.as_mut_ref(), keel::usize{0u});
    return cmunique_core_idx0(idx.as_ref(), H, W, rgbD.span<keel::f64>(), N, mr);
}

keel::Pair<Value, Value>
cmuniqueICore(const Value &I, keel::Allocator *mr)
{
    checkCmuniqueIArgs(I);
    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    const keel::usize N = H * W;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Value idD = cmunique_to_double(I, scratch.allocator());
    keel::Array<keel::f64> map_in(3 * N, scratch.allocator());
    stem::image::replicate_gray_to_3planes(idD.span<keel::f64>(), map_in.as_mut_ref());
    keel::Array<keel::usize> idx(N, scratch.allocator());
    keel::iota(idx.as_mut_ref(), keel::usize{0u});
    return cmunique_core_idx0(idx.as_ref(), H, W, map_in.as_ref(), N, mr);
}

Value ycbcr2rgbwideCore(const Value &YCBCR, keel::i32 bits_per_sample, keel::Allocator *mr)
{
    checkYcbcr2rgbwideArgs(YCBCR, bits_per_sample);
    const auto &d = YCBCR.dims();
    const bool is_image = d.is3D();
    const keel::usize H = d.rows();
    const keel::usize W = is_image ? d.cols() : 1;
    const keel::usize n = is_image ? (H * W) : H;

    Value out = is_image ? Value::matrix3d(H, W, 3, ValueType::UINT16, mr)
                         : Value::matrix(H, 3, ValueType::UINT16, mr);
    const keel::u16 *src = YCBCR.data<keel::u16>();
    keel::u16 *dst = out.dataMut<keel::u16>();
    keel::discard(stem::image::ycbcr_to_rgbwide_planar(
        keel::ArrayRef<keel::u16>(src, n),
        keel::ArrayRef<keel::u16>(src + n, n),
        keel::ArrayRef<keel::u16>(src + 2 * n, n),
        bits_per_sample,
        keel::MutArrayRef<keel::u16>(dst, n),
        keel::MutArrayRef<keel::u16>(dst + n, n),
        keel::MutArrayRef<keel::u16>(dst + 2 * n, n)));
    return out;
}

Value rgbwide2xyzCore(const Value &RGB, keel::i32 bits_per_sample,
                      keel::StringRef color_space, keel::StringRef linearization,
                      keel::Allocator *mr)
{
    const auto cs = parse_wide_cs(bits_per_sample, color_space, linearization, "rgbwide2xyz");
    const auto &d = RGB.dims();
    if (d.is3D() && d.pages() != 3)
        throw Error("rgbwide2xyz: RGB must be Nx3 or HxWx3",
                    0, 0, "rgbwide2xyz", "", "numkit:rgbwide2xyz:shape");
    const keel::usize H = d.rows(), W = d.cols();
    const bool is_image = d.is3D();
    const keel::usize Np = is_image ? (H * W) : H;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto in = coerce::viewDouble(RGB, scratch);

    Value out = is_image ? Value::matrix3d(H, W, 3, ValueType::DOUBLE, mr)
                         : Value::matrix(H, 3, ValueType::DOUBLE, mr);
    keel::f64 *od = out.dataMut<keel::f64>();
    keel::discard(stem::image::rgbwide_to_xyz_planar(
        in.slice(0u, Np), in.slice(Np, Np), in.slice(2u * Np, Np),
        bits_per_sample, cs,
        keel::MutArrayRef<keel::f64>(od, Np),
        keel::MutArrayRef<keel::f64>(od + Np, Np),
        keel::MutArrayRef<keel::f64>(od + 2 * Np, Np)));
    return out;
}

Value xyz2rgbwideCore(const Value &XYZ, keel::i32 bits_per_sample,
                      keel::StringRef color_space, keel::StringRef linearization,
                      keel::Allocator *mr)
{
    const auto cs = parse_wide_cs(bits_per_sample, color_space, linearization, "xyz2rgbwide");
    const auto &d = XYZ.dims();
    if (d.is3D() && d.pages() != 3)
        throw Error("xyz2rgbwide: XYZ must be Nx3 or HxWx3",
                    0, 0, "xyz2rgbwide", "", "numkit:xyz2rgbwide:shape");
    const keel::usize H = d.rows(), W = d.cols();
    const bool is_image = d.is3D();
    const keel::usize Np = is_image ? (H * W) : H;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto in = coerce::viewDouble(XYZ, scratch);

    Value out = is_image ? Value::matrix3d(H, W, 3, ValueType::UINT16, mr)
                         : Value::matrix(H, 3, ValueType::UINT16, mr);
    keel::u16 *od = out.dataMut<keel::u16>();
    keel::discard(stem::image::xyz_to_rgbwide_planar(
        in.slice(0u, Np), in.slice(Np, Np), in.slice(2u * Np, Np),
        bits_per_sample, cs,
        keel::MutArrayRef<keel::u16>(od, Np),
        keel::MutArrayRef<keel::u16>(od + Np, Np),
        keel::MutArrayRef<keel::u16>(od + 2 * Np, Np)));
    return out;
}

namespace {

Value imfuseCore(const Value &Ain, const Value &Bin,
                 keel::StringRef method,
                 keel::StringRef scaling,
                 const Value &channels,
                 keel::Allocator *mr)
{
    checkImfuseArgs(method, scaling, channels);

    const keel::usize Ha = Ain.dims().rows(), Wa = Ain.dims().cols();
    const keel::usize Hb = Bin.dims().rows(), Wb = Bin.dims().cols();

    Value A, B;
    if (method == "montage") {
        const keel::usize H = keel::max(Ha, Hb);
        A = pad_zeros(Ain, H, Wa, mr);
        B = pad_zeros(Bin, H, Wb, mr);
    } else {
        const keel::usize H = keel::max(Ha, Hb);
        const keel::usize W = keel::max(Wa, Wb);
        A = pad_zeros(Ain, H, W, mr);
        B = pad_zeros(Bin, H, W, mr);
    }

    if (method == "falsecolor") {
        if (A.dims().is3D()) A = detail::rgb2gray(A, mr);
        if (B.dims().is3D()) B = detail::rgb2gray(B, mr);
        if (scaling == "joint")            scale_two_grayscale_images(A, B, mr);
        else if (scaling == "independent") {
            A = scale_grayscale_image(A, mr);
            B = scale_grayscale_image(B, mr);
        }
        A = detail::im2uint8(A, mr);
        B = detail::im2uint8(B, mr);
        keel::StaticArray<keel::i32, 3> ch{2, 1, 2};
        if (channels.numel() == 3) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            keel::discard(stem::image::parse_imfuse_channels(coerce::viewDouble(channels, scratch), ch.as_mut_ref()));
        }
        const keel::usize H = A.dims().rows();
        const keel::usize W = A.dims().cols();
        Value R = Value::matrix3d(H, W, 3, ValueType::UINT8, mr);
        stem::image::imfuse_falsecolor_u8(
            A.span<keel::u8>(), B.span<keel::u8>(), ch.as_ref(),
            R.spanMut<keel::u8>());
        return R;
    }

    if (method == "blend") {
        make_similar(A, B, scaling, mr);
        const keel::usize H = A.dims().rows();
        const keel::usize W = A.dims().cols();
        const keel::usize C = channels_of(A);
        Value R = (C == 1)
            ? Value::matrix(H, W, ValueType::UINT8, mr)
            : Value::matrix3d(H, W, C, ValueType::UINT8, mr);
        stem::image::imfuse_blend_u8(
            A.span<keel::u8>(), B.span<keel::u8>(), R.spanMut<keel::u8>());
        return R;
    }

    if (method == "diff") {
        if (A.dims().is3D()) A = detail::rgb2gray(A, mr);
        if (B.dims().is3D()) B = detail::rgb2gray(B, mr);
        if (scaling == "joint")            scale_two_grayscale_images(A, B, mr);
        else if (scaling == "independent") {
            A = scale_grayscale_image(A, mr);
            B = scale_grayscale_image(B, mr);
        }
        const keel::usize H = A.dims().rows();
        const keel::usize W = A.dims().cols();
        Value diff = Value::matrix(H, W, ValueType::SINGLE, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        stem::image::abs_diff_f64_to_f32(
            coerce::viewDouble(A, scratch), coerce::viewDouble(B, scratch), diff.spanMut<keel::f32>());
        diff = scale_grayscale_image(diff, mr);
        return detail::im2uint8(diff, mr);
    }

    if (method == "checkerboard") {
        make_similar(A, B, scaling, mr);
        const keel::usize H = A.dims().rows();
        const keel::usize W = A.dims().cols();
        const keel::usize C = channels_of(A);
        Value base = Value::matrix(16, 16, ValueType::LOGICAL, mr);
        stem::image::fill_checkerboard_16x16_u8(keel::MutArrayRef<keel::u8>(base.logicalSpanMut().data(), 256u));
        Value mask = detail::imresize(base, H, W, "nearest", mr);
        Value R = (C == 1)
            ? Value::matrix(H, W, ValueType::UINT8, mr)
            : Value::matrix3d(H, W, C, ValueType::UINT8, mr);
        stem::image::imfuse_select_mask_u8(
            A.span<keel::u8>(), B.span<keel::u8>(),
            keel::ArrayRef<keel::u8>(mask.logicalSpan().data(), H * W), H * W, C,
            R.spanMut<keel::u8>());
        return R;
    }

    make_similar(A, B, scaling, mr);
    const keel::usize H = A.dims().rows();
    const keel::usize WAa = A.dims().cols();
    const keel::usize WBb = B.dims().cols();
    const keel::usize C = channels_of(A);
    const keel::usize Wt = WAa + WBb;
    Value R = (C == 1)
        ? Value::matrix(H, Wt, ValueType::UINT8, mr)
        : Value::matrix3d(H, Wt, C, ValueType::UINT8, mr);
    stem::image::imfuse_montage_u8(
        A.span<keel::u8>(), WAa, B.span<keel::u8>(), WBb, H, C,
        R.spanMut<keel::u8>());
    return R;
}

Value tonemapCore(const Value &HDR,
                  keel::f64 lremap_lo, keel::f64 lremap_hi,
                  keel::f64 saturation,
                  keel::i32 ntilesR, keel::i32 ntilesC,
                  keel::Allocator *mr)
{
    checkTonemapArgs(HDR, lremap_lo, lremap_hi, saturation, ntilesR, ntilesC);
    if (HDR.type() == ValueType::SINGLE) {
        Value Hd = internal::coerceToDoubleImage(HDR, mr);
        return tonemapCore(Hd, lremap_lo, lremap_hi, saturation, ntilesR, ntilesC, mr);
    }

    const keel::usize H = HDR.dims().rows();
    const keel::usize W = HDR.dims().cols();
    const bool isRGB = HDR.dims().is3D();
    const keel::usize C = isRGB ? 3u : 1u;
    const keel::usize plane = H * W;
    const keel::usize Ntot = plane * C;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> data(Ntot, 0.0, scratch.allocator());
    const keel::i32 normRes = stem::image::tonemap_log_normalize(coerce::viewDouble(HDR, scratch), data.as_mut_ref());
    if (normRes < 0)
        throw Error("tonemap: HDR must be non-negative",
                    0, 0, "tonemap", "", "numkit:tonemap:negative");
    if (normRes == 0) {
        return isRGB ? Value::matrix3d(H, W, 3, ValueType::UINT8, mr)
                     : Value::matrix(H, W, ValueType::UINT8, mr);
    }

    detail::AdaptHistEqOptions opts;
    opts.numTilesR = ntilesR;
    opts.numTilesC = ntilesC;

    if (!isRGB) {
        Value G = fromBuffer(Dims(H, W), data.as_ref(), ValueType::DOUBLE, mr);
        G = detail::adapthisteq(G, opts, mr);
        G = detail::imadjust(G, lremap_lo, lremap_hi, 0.0, 1.0, 1.0, mr);
        return detail::im2uint8(G, mr);
    }

    Value RGB = fromBuffer(Dims(H, W, 3u), data.as_ref(), ValueType::DOUBLE, mr);
    Value Lab = detail::rgb2lab(RGB, mr);
    Value Lplane = fromBuffer(
        Dims(H, W), Lab.span<keel::f64>().slice(0u, plane), ValueType::DOUBLE, mr);
    stem::image::scale_inplace_f64(Lplane.spanMut<keel::f64>(), 0.01);
    Lplane = detail::adapthisteq(Lplane, opts, mr);
    Lplane = detail::imadjust(Lplane, lremap_lo, lremap_hi, 0.0, 1.0, 1.0, mr);
    stem::image::tonemap_recombine_lab(
        coerce::viewDouble(Lplane, scratch), saturation, plane, Lab.spanMut<keel::f64>());
    Value rgb_out = detail::lab2rgb(Lab, mr);
    return detail::im2uint8(rgb_out, mr);
}

Value jet_colormap(keel::i32 m, keel::Allocator *mr)
{
    return build_named_cmap(stem::image::ColormapKind::Jet, m, mr);
}

Value resolve_named_colormap(keel::StringRef name, keel::i32 N, keel::Allocator *mr)
{
    if (name.equals_ignore_ascii_case("jet"))    return build_named_cmap(stem::image::ColormapKind::Jet, N, mr);
    if (name.equals_ignore_ascii_case("hsv"))    return build_named_cmap(stem::image::ColormapKind::Hsv, N, mr);
    if (name.equals_ignore_ascii_case("parula")) return build_named_cmap(stem::image::ColormapKind::Parula, N, mr);
    if (name.equals_ignore_ascii_case("gray") ||
        name.equals_ignore_ascii_case("grey"))   return build_named_cmap(stem::image::ColormapKind::Gray, N, mr);
    if (name.equals_ignore_ascii_case("hot"))    return build_named_cmap(stem::image::ColormapKind::Hot, N, mr);
    if (name.equals_ignore_ascii_case("cool"))   return build_named_cmap(stem::image::ColormapKind::Cool, N, mr);
    if (name.equals_ignore_ascii_case("bone"))   return build_named_cmap(stem::image::ColormapKind::Bone, N, mr);
    throw Error(keel::format("labeloverlay: unsupported colormap name '{}' "
                             "(supported: jet, hsv, parula, gray, hot, cool, bone)",
                             name),
                0, 0, "labeloverlay", "", "numkit:labeloverlay:cmapName");
}

keel::String lower(keel::StringRef s)
{
    keel::String lo = keel::String::from(s);
    lo.to_ascii_lower_in_place();
    return lo;
}

bool parseColorSpec(keel::StringRef name, keel::f64 rgb[3]); // forward within anonymous fallback -> moved to detail below

} // namespace

namespace detail {

bool parseColorSpec(keel::StringRef name, keel::f64 rgb[3])
{
    keel::String lo = keel::String::from(name);
    lo.to_ascii_lower_in_place();
    auto set = [&](keel::f64 r, keel::f64 g, keel::f64 b) {
        rgb[0] = r; rgb[1] = g; rgb[2] = b; return true;
    };
    if (lo == "y" || lo == "yellow")  return set(1, 1, 0);
    if (lo == "m" || lo == "magenta") return set(1, 0, 1);
    if (lo == "c" || lo == "cyan")    return set(0, 1, 1);
    if (lo == "r" || lo == "red")     return set(1, 0, 0);
    if (lo == "g" || lo == "green")   return set(0, 1, 0);
    if (lo == "b" || lo == "blue")    return set(0, 0, 1);
    if (lo == "w" || lo == "white")   return set(1, 1, 1);
    if (lo == "k" || lo == "black")   return set(0, 0, 0);
    return false;
}

} // namespace detail

namespace {

Value labeloverlayCore(const Value &A_in, const Value &L_in,
                       const Value &colormap,
                       keel::StringRef color_assignment,
                       const Value &included_labels,
                       keel::f64 transparency,
                       keel::Allocator *mr)
{
    checkLabeloverlayArgs(A_in, L_in, transparency);
    const auto &dA = A_in.dims();
    const keel::usize H = dA.rows();
    const keel::usize W = dA.cols();
    const bool isRGB = dA.is3D() && dA.pages() == 3;
    const keel::usize plane = H * W;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> labels(plane, 0, scratch.allocator());
    keel::i32 maxLabel = 0;
    if (!stem::image::extract_nonneg_int_labels(coerce::viewDouble(L_in, scratch), labels.as_mut_ref(), maxLabel))
        throw Error("labeloverlay: L must be non-negative integer-valued",
                    0, 0, "labeloverlay", "", "numkit:labeloverlay:badL");
    const keel::i32 totalLabels = maxLabel + 1;
    const keel::f64 alphaVal = 1.0 - transparency;

    Value cmap;
    bool cmap_was_string = false;
    if (colormap.isEmpty()) {
        cmap = jet_colormap(totalLabels, mr);
        cmap_was_string = true;
    } else if (colormap.isText()) {
        cmap = resolve_named_colormap(colormap.toString(), totalLabels, mr);
        cmap_was_string = true;
    } else {
        if (colormap.dims().cols() != 3 || colormap.dims().is3D())
            throw Error("labeloverlay: Colormap must be an Nx3 numeric array",
                        0, 0, "labeloverlay", "",
                        "numkit:labeloverlay:cmapShape");
        cmap = fromBuffer(
            Dims(colormap.dims().rows(), 3u), coerce::viewDouble(colormap, scratch), ValueType::DOUBLE, mr);
    }

    keel::String ca = lower(color_assignment.empty() ? keel::StringRef("auto")
                                                     : color_assignment);
    if (ca == "auto") {
        ca.assign(cmap_was_string ? "shuffle" : "noshuffle");
    } else if (ca != "shuffle" && ca != "noshuffle"
               && ca != "contrasting-neighbors") {
        throw Error("labeloverlay: ColorAssignment must be auto / shuffle / "
                    "noshuffle / contrasting-neighbors",
                    0, 0, "labeloverlay", "",
                    "numkit:labeloverlay:colorAssignment");
    }

    if (ca == "shuffle") {
        cmap = shuffle_cmap_default_seed(cmap, mr);
    } else if (ca == "contrasting-neighbors") {
        cmap = greedy_graph_coloring(labels.as_ref(), H, W, cmap, mr);
    }

    keel::Array<keel::i32> included(scratch.allocator());
    const keel::ArrayRef<keel::f64> incRef = included_labels.isEmpty()
                                                 ? keel::ArrayRef<keel::f64>{}
                                                 : coerce::viewDouble(included_labels, scratch);
    const keel::i32 incRc = stem::image::parse_labeloverlay_included(
        incRef, included_labels.isEmpty(), maxLabel, included);
    if (incRc == 1)
        throw Error("labeloverlay: IncludedLabels must be non-negative integers",
                    0, 0, "labeloverlay", "", "numkit:labeloverlay:includedBad");
    if (incRc == 2)
        throw Error("labeloverlay: IncludedLabels exceeds max label",
                    0, 0, "labeloverlay", "", "numkit:labeloverlay:includedRange");

    if (included.empty()) {
        return detail::im2uint8(A_in, mr);
    }
    if (keel::as<keel::i32>(cmap.dims().rows()) < keel::as<keel::i32>(included.size()))
        throw Error("labeloverlay: Colormap has fewer rows than the number "
                    "of labels",
                    0, 0, "labeloverlay", "",
                    "numkit:labeloverlay:cmapTooSmall");

    const Value Au = (A_in.type() == ValueType::DOUBLE)
                         ? A_in
                         : detail::im2double(A_in, scratch.allocator());
    Value out = Value::matrix3d(H, W, 3, ValueType::UINT8, mr);
    stem::image::labeloverlay_blend_u8(
        Au.span<keel::f64>(), plane, isRGB, labels.as_ref(),
        cmap.span<keel::f64>(), cmap.dims().rows(), included.as_ref(),
        alphaVal, out.spanMut<keel::u8>(), scratch.allocator());
    return out;
}

} // anonymous

Value rgb2lightness(const Value &x, keel::ArrayRef<Value> /*opts*/, keel::Allocator *mr)
{
    return rgb2lightnessCore(x, mr);
}

void rgb2ind(const Value &RGB, const Value &in2, const Value &ditherOpt,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    bool dither = true;
    if (!ditherOpt.isUnset()) {
        if (!ditherOpt.isText())
            throw Error("rgb2ind: dithering option must be 'dither' or 'nodither'",
                        0, 0, "rgb2ind", "", "numkit:rgb2ind:BadOpt");
        const keel::String s = ditherOpt.toString();
        if (s.equals_ignore_ascii_case("dither"))
            dither = true;
        else if (s.equals_ignore_ascii_case("nodither"))
            dither = false;
        else
            throw Error("rgb2ind: dithering arg must be 'dither' or 'nodither'",
                        0, 0, "rgb2ind", "", "numkit:rgb2ind:BadOpt");
    }
    auto [X, cmap] = rgb2indCore(RGB, in2, dither, mr);
    if (!outs.empty()) outs[0] = keel::move(X);
    if (outs.size() >= 2u) outs[1] = keel::move(cmap);
}

Value rgbwide2ycbcr(const Value &a, const Value &b, keel::ArrayRef<Value> /*opts*/, keel::Allocator *mr)
{
    const keel::i32 bps = argcheck::expectedOneOf(
        argcheck::expectedReal(b, 2, "bps", "rgbwide2ycbcr"),
        {8, 10, 12, 16}, 2, "bps", "rgbwide2ycbcr");
    return rgbwide2ycbcrCore(a, bps, mr);
}

Value ycbcr2rgbwide(const Value &a, const Value &b, keel::ArrayRef<Value> /*opts*/, keel::Allocator *mr)
{
    const keel::i32 bps = argcheck::expectedOneOf(
        argcheck::expectedReal(b, 2, "bps", "ycbcr2rgbwide"),
        {8, 10, 12, 16}, 2, "bps", "ycbcr2rgbwide");
    return ycbcr2rgbwideCore(a, bps, mr);
}

Value rgbwide2xyz(const Value &a, const Value &b, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const keel::i32 bps = argcheck::expectedOneOf(
        argcheck::expectedReal(b, 2, "bps", "rgbwide2xyz"),
        {8, 10, 12, 16}, 2, "bps", "rgbwide2xyz");
    keel::String cs = keel::String::from("BT.2020");
    keel::String lin = keel::String::from("PQ");
    argcheck::ArgParser ap(opts, "rgbwide2xyz", 3u);
    ap.forEachRawNvPair([&](keel::StringRef name, const Value &val) {
        if (name.equals_ignore_ascii_case("colorspace")) cs = val.toString();
        else if (name.equals_ignore_ascii_case("linearizationfcn")) lin = val.toString();
        else if (name.equals_ignore_ascii_case("whitepoint")) { }
        else {
            throw Error(keel::format("rgbwide2xyz: unknown option '{}'", name),
                        0, 0, "rgbwide2xyz", "", "numkit:rgbwide2xyz:unknownNv");
        }
    }, "badNv", "unpairedNv");
    return rgbwide2xyzCore(a, bps, cs.as_ref(), lin.as_ref(), mr);
}

Value xyz2rgbwide(const Value &a, const Value &b, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const keel::i32 bps = argcheck::expectedOneOf(
        argcheck::expectedReal(b, 2, "bps", "xyz2rgbwide"),
        {8, 10, 12, 16}, 2, "bps", "xyz2rgbwide");
    keel::String cs = keel::String::from("BT.2020");
    keel::String lin = keel::String::from("PQ");
    argcheck::ArgParser ap(opts, "xyz2rgbwide", 3u);
    ap.forEachRawNvPair([&](keel::StringRef name, const Value &val) {
        if (name.equals_ignore_ascii_case("colorspace")) cs = val.toString();
        else if (name.equals_ignore_ascii_case("linearizationfcn")) lin = val.toString();
        else if (name.equals_ignore_ascii_case("whitepoint")) { }
        else {
            throw Error(keel::format("xyz2rgbwide: unknown option '{}'", name),
                        0, 0, "xyz2rgbwide", "", "numkit:xyz2rgbwide:unknownNv");
        }
    }, "badNv", "unpairedNv");
    return xyz2rgbwideCore(a, bps, cs.as_ref(), lin.as_ref(), mr);
}

void cmunique(const Value &in1, const Value &in2, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::Pair<Value, Value> result;
    if (!in2.isUnset()) {
        result = cmuniqueXmCore(in1, in2, mr);
    } else {
        const auto &d = in1.dims();
        if (d.is3D() && d.pages() == 3)
            result = cmuniqueRgbCore(in1, mr);
        else
            result = cmuniqueICore(in1, mr);
    }
    if (!outs.empty()) outs[0] = keel::move(result.first);
    if (outs.size() >= 2u) outs[1] = keel::move(result.second);
}

Value imfuse(const Value &A, const Value &B, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::String method = keel::String::from("falsecolor");
    keel::String scaling = keel::String::from("independent");
    Value channels;

    keel::usize optStart = 0u;
    if (optStart < opts.size() && opts[optStart].isText()) {
        keel::String m = opts[optStart].toString();
        static constexpr keel::StaticArray<keel::StringRef, 5> mset{
            "falsecolor", "blend", "diff", "checkerboard", "montage"};
        const bool is_method = keel::any_of(mset, [&](keel::StringRef mm) noexcept { return m == mm; });
        const bool is_nv = m.as_ref().equals_ignore_ascii_case("scaling") ||
                           m.as_ref().equals_ignore_ascii_case("colorchannels");
        if (is_method) {
            method = keel::move(m);
            ++optStart;
        } else if (!is_nv) {
            throw Error(keel::format("imfuse: unknown METHOD '{}' (allowed: "
                                     "falsecolor / blend / diff / checkerboard / montage)", m),
                        0, 0, "imfuse", "", "numkit:imfuse:method");
        }
    }
    argcheck::ArgParser ap(opts.slice(optStart), "imfuse", 3u + optStart);
    ap.forEachRawNvPair([&](keel::StringRef name, const Value &val) {
        if (name.equals_ignore_ascii_case("scaling")) {
            scaling = lower(val.toString());
        } else if (name.equals_ignore_ascii_case("colorchannels")) {
            if (val.isText()) {
                keel::String s = val.toString();
                channels = Value::matrix(1, 3, ValueType::DOUBLE, mr);
                if (s.as_ref().equals_ignore_ascii_case("red-cyan")) {
                    channels.dataMut<keel::f64>()[0] = 1;
                    channels.dataMut<keel::f64>()[1] = 2;
                    channels.dataMut<keel::f64>()[2] = 2;
                } else if (s.as_ref().equals_ignore_ascii_case("green-magenta")) {
                    channels.dataMut<keel::f64>()[0] = 2;
                    channels.dataMut<keel::f64>()[1] = 1;
                    channels.dataMut<keel::f64>()[2] = 2;
                } else {
                    throw Error(keel::format("imfuse: unknown ColorChannels '{}'", s),
                                0, 0, "imfuse", "", "numkit:imfuse:channels");
                }
            } else {
                channels = val;
            }
        } else {
            throw Error(keel::format("imfuse: unknown option '{}'", name),
                        0, 0, "imfuse", "", "numkit:imfuse:unknownNv");
        }
    }, "badNvArg", "unpairedNv");

    return imfuseCore(A, B, method.as_ref(), scaling.as_ref(), channels, mr);
}

Value tonemap(const Value &HDR, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::f64 lo = 0.0, hi = 1.0;
    keel::f64 saturation = 1.0;
    keel::i32 ntilesR = 4, ntilesC = 4;

    argcheck::ArgParser ap(opts, "tonemap", 2u);
    ap.forEachRawNvPair([&](keel::StringRef nref, const Value &v, keel::i32 /*kp*/, keel::i32 vp) {
        if (nref.equals_ignore_ascii_case("adjustlightness")) {
            if (!v.isNumeric() || v.numel() != 2)
                throw Error("tonemap: AdjustLightness must be a 2-element numeric vector [lo hi]",
                            0, 0, "tonemap", "", "numkit:tonemap:adjustLen");
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const auto vv = coerce::viewDouble(v, scratch);
            lo = vv[0];
            hi = vv[1];
        } else if (nref.equals_ignore_ascii_case("adjustsaturation")) {
            saturation = v.toScalar();
        } else if (nref.equals_ignore_ascii_case("numberoftiles")) {
            if (!v.isNumeric())
                throw Error("tonemap: NumberOfTiles must be a numeric scalar or 2-element vector",
                            0, 0, "tonemap", "", "numkit:tonemap:tilesLen");
            if (v.numel() == 1) {
                ntilesR = ntilesC = argcheck::expectedPositiveInteger(
                    argcheck::expectedReal(v, vp, "NumberOfTiles", "tonemap"),
                    vp, "NumberOfTiles", "tonemap");
            } else if (v.numel() == 2) {
                keel::ArenaTemp scratch = keel::get_scratch(mr);
                const auto vv = coerce::viewDouble(v, scratch);
                ntilesR = keel::as<keel::i32>(vv[0]);
                ntilesC = keel::as<keel::i32>(vv[1]);
            } else {
                throw Error("tonemap: NumberOfTiles must be a scalar or 2-element vector",
                            0, 0, "tonemap", "", "numkit:tonemap:tilesLen");
            }
        } else {
            throw Error(keel::format("tonemap: unknown option '{}'", nref),
                        0, 0, "tonemap", "", "numkit:tonemap:unknownNv");
        }
    }, "badNv", "unpairedNv");

    return tonemapCore(HDR, lo, hi, saturation, ntilesR, ntilesC, mr);
}

Value labeloverlay(const Value &A_in, const Value &L_in, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value cmap;
    keel::String ca = keel::String::from("auto");
    Value included;
    keel::f64 transparency = 0.5;

    argcheck::ArgParser ap(opts, "labeloverlay", 3u);
    ap.forEachRawNvPair([&](keel::StringRef nref, const Value &val) {
        if (nref.equals_ignore_ascii_case("colormap")) cmap = val;
        else if (nref.equals_ignore_ascii_case("colorassignment")) ca = val.toString();
        else if (nref.equals_ignore_ascii_case("includedlabels")) included = val;
        else if (nref.equals_ignore_ascii_case("transparency")) transparency = val.toScalar();
        else {
            throw Error(keel::format("labeloverlay: unknown option '{}'", nref),
                        0, 0, "labeloverlay", "", "numkit:labeloverlay:unknownNv");
        }
    }, "badNv", "unpairedNv");

    return labeloverlayCore(A_in, L_in, cmap, ca.as_ref(), included, transparency, mr);
}

Value label2rgb(const Value &L, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 6u, "label2rgb");
    internal::requireImageClass(L, "label2rgb", "L", 1, internal::ImgClasses::AnyNumericReal);
    if (L.numel() == 0u)
        throw Error("label2rgb: L must be nonempty.",
                    0, 0, "label2rgb", "", "numkit:label2rgb:empty");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> optIdx(opts.size(), 0u, scratch.allocator());
    keel::iota(optIdx, keel::usize{0});
    const keel::usize nvPos = keel::find_if(optIdx, [&](keel::usize i) {
        return i >= 3u ||
               (opts[i].isText() && opts[i].toString().as_ref().equals_ignore_ascii_case("OutputFormat"));
    });
    const keel::usize nvStart = (nvPos == keel::kInvalidIndex) ? opts.size() : nvPos;

    const Value map       = (nvStart >= 1u) ? opts[0] : Value();
    const Value zerocolor = (nvStart >= 2u) ? opts[1] : Value();
    const Value order     = (nvStart >= 3u) ? opts[2] : Value();

    bool outputTriplets = false;
    if (opts.size() > nvStart) {
        argcheck::ArgParser ap(opts.slice(nvStart), "label2rgb", keel::as<keel::i32>(2u + nvStart));
        ap.forEachRawNvPair([&](keel::StringRef name, const Value &val) {
            if (name.equals_ignore_ascii_case("OutputFormat")) {
                if (!val.isText())
                    throw Error("label2rgb: OutputFormat must be 'image' or 'triplets'",
                                0, 0, "label2rgb", "", "numkit:label2rgb:badOutputFormat");
                const keel::String fmt = lower(val.toString());
                if (fmt == "triplets") outputTriplets = true;
                else if (fmt == "image") outputTriplets = false;
                else throw Error("label2rgb: OutputFormat must be 'image' or 'triplets'",
                                 0, 0, "label2rgb", "", "numkit:label2rgb:badOutputFormat");
            } else {
                throw Error(keel::format("label2rgb: unknown parameter '{}'", name),
                            0, 0, "label2rgb", "", "numkit:label2rgb:badNV");
            }
        }, "badNv", "unpairedNv");
    }

    const auto lv = coerce::viewDouble(L, scratch);
    const keel::f64 maxVal = keel::accumulate(lv, 0.0, [](keel::f64 acc, keel::f64 v) noexcept {
        return (keel::is_finite(v) && v > acc) ? v : acc;
    });
    const keel::i32 maxLabel = keel::as<keel::i32>(maxVal);
    const keel::i32 numregion = (maxLabel < 1) ? 1 : maxLabel;

    Value cmap;
    if (map.isUnset() || map.isEmpty())
        cmap = jet_colormap(numregion, mr);
    else if (map.isText())
        cmap = resolve_named_colormap(map.toString(), numregion, mr);
    else
        cmap = map;

    if (!order.isUnset() && order.isText()) {
        const keel::String ord = lower(order.toString());
        if (ord == "shuffle")
            throw Error("label2rgb: order 'shuffle' is not yet supported "
                        "(requires the reference swb2712 random stream)",
                        0, 0, "label2rgb", "", "numkit:label2rgb:shuffleUnsupported");
        if (ord != "noshuffle")
            throw Error("label2rgb: order must be 'noshuffle' or 'shuffle'",
                        0, 0, "label2rgb", "", "numkit:label2rgb:order");
    }

    Value bg;
    if (!zerocolor.isUnset() && !zerocolor.isEmpty()) {
        if (zerocolor.isText()) {
            keel::f64 rgb[3];
            keel::String zc = zerocolor.toString();
            if (!detail::parseColorSpec(zc.as_ref(), rgb))
                throw Error(keel::format("label2rgb: invalid zerocolor string '{}'", zc),
                            0, 0, "label2rgb", "", "numkit:label2rgb:zerocolor");
            bg = Value::matrix(1, 3, ValueType::DOUBLE, mr);
            keel::f64 *bd = bg.dataMut<keel::f64>();
            bd[0] = rgb[0]; bd[1] = rgb[1]; bd[2] = rgb[2];
        } else {
            internal::requireImageClass(zerocolor, "label2rgb", "zerocolor", 3,
                                        internal::ImgClasses::AnyNumericReal);
            bg = zerocolor;
        }
    }

    Value rgbImg = detail::label2rgbCore(L, cmap, bg, mr);
    if (!outputTriplets) return rgbImg;

    const keel::usize nPix = L.dims().rows() * L.dims().cols();
    return fromBuffer(Dims(nPix, 3u), rgbImg.span<keel::u8>(), ValueType::UINT8, mr);
}

} // namespace numkit::image

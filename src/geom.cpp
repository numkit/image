// toolboxes/image/src/geom/geom.cpp
//
// Geometric transforms (imresize, imresize3, imcrop, imcrop3, imrotate,
// imtranslate, axes2pix, impyramid), delegating numerical kernels to stem::image.

#include <keel/arena.h>
#include <keel/math.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <stem/image.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/image.hpp>
#include "type_gates.hpp"
#include "image_internal.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/transform.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>


namespace numkit::image {

namespace {

struct Shape { keel::usize H, W, C; };

Shape geomImageShape(const Value &A)
{
    const auto &d = A.dims();
    Shape s{};
    s.H = d.rows();
    s.W = d.cols();
    if (A.numel() == s.H * s.W)          s.C = 1;
    else if (A.numel() == s.H * s.W * 3) s.C = 3;
    else if (A.numel() == s.H * s.W * 4) s.C = 4;
    else
        throw Error("image geom: input must be H×W or H×W×{1,3,4}",
                    0, 0, "geom", "", "numkit:image:geom:shape");
    return s;
}

Dims outDimsFor(keel::usize H, keel::usize W, keel::usize C)
{
    return (C == 1u) ? Dims{H, W} : Dims{H, W, C};
}

Value makeOut(keel::usize H, keel::usize W, keel::usize C, ValueType t, keel::Allocator *mr)
{
    return Value::forDims(outDimsFor(H, W, C), t, mr);
}

bool methodIsNearest(keel::StringRef m)
{
    return m.is_one_of_ignore_ascii_case({"nearest", "near", "n"});
}

stem::image::ResizeKernel parseResize2Kernel(keel::StringRef m)
{
    if (methodIsNearest(m)) return stem::image::ResizeKernel::Nearest;
    if (m.equals_ignore_ascii_case("box"))
        return stem::image::ResizeKernel::Box;
    if (m.is_one_of_ignore_ascii_case({"bilinear", "linear", "triangle"}))
        return stem::image::ResizeKernel::Triangle;
    if (m.is_one_of_ignore_ascii_case({"bicubic", "cubic"}))
        return stem::image::ResizeKernel::Cubic;
    if (m.equals_ignore_ascii_case("lanczos2"))
        return stem::image::ResizeKernel::Lanczos2;
    if (m.equals_ignore_ascii_case("lanczos3"))
        return stem::image::ResizeKernel::Lanczos3;
    throw Error(keel::format("imresize: unknown interpolation method '{}'", m),
                0, 0, "imresize", "", "numkit:imresize:method");
}

stem::image::ResizeKernel parseResize3Kernel(keel::StringRef m)
{
    if (m.equals_ignore_ascii_case("nearest"))                                  return stem::image::ResizeKernel::Nearest;
    if (m.equals_ignore_ascii_case("box"))                                      return stem::image::ResizeKernel::Box;
    if (m.is_one_of_ignore_ascii_case({"triangle", "linear", "bilinear"}))      return stem::image::ResizeKernel::Triangle;
    if (m.is_one_of_ignore_ascii_case({"cubic", "bicubic"}))                    return stem::image::ResizeKernel::Cubic;
    if (m.equals_ignore_ascii_case("lanczos2"))                                 return stem::image::ResizeKernel::Lanczos2;
    if (m.equals_ignore_ascii_case("lanczos3"))                                 return stem::image::ResizeKernel::Lanczos3;
    throw Error(keel::format("imresize3: unknown method '{}'", m),
                0, 0, "imresize3", "", "numkit:imresize3:method");
}

void checkImresizeScale(keel::f64 scale)
{
    if (!(scale > 0.0))
        throw Error("imresize: scale must be > 0",
                    0, 0, "imresize", "", "numkit:imresize:scale");
}

void checkImcrop3Args(const Value &V, const Value &cuboid)
{
    if (cuboid.numel() != 6)
        throw Error("imcrop3: CUBOID must be a 6-element vector "
                    "[XMIN YMIN ZMIN WIDTH HEIGHT DEPTH]",
                    0, 0, "imcrop3", "", "numkit:imcrop3:cuboid");
    if (V.dims().ndims() < 3)
        throw Error("imcrop3: V must be at least 3-D",
                    0, 0, "imcrop3", "", "numkit:imcrop3:rank");
}

void checkAxes2pixArgs(const Value &ext)
{
    internal::requireImageClassAllowComplex(ext, "axes2pix", "EXTENT", 2,
                                            internal::ImgClasses::FloatOnly);
    if (ext.numel() < 1)
        throw Error("axes2pix: EXTENT must be a non-empty vector",
                    0, 0, "axes2pix", "", "numkit:axes2pix:extent");
}

void checkImpyramidArgs(keel::StringRef type, bool &reduce_out)
{
    if      (type.equals_ignore_ascii_case("reduce")) reduce_out = true;
    else if (type.equals_ignore_ascii_case("expand")) reduce_out = false;
    else throw Error("impyramid: type must be 'reduce' or 'expand'",
                     0, 0, "impyramid", "", "numkit:impyramid:type");
}

void checkImresize3Args(const Value &V)
{
    const auto &dims = V.dims();
    if (dims.ndims() < 2)
        throw Error("imresize3: V must be a 3-D volume",
                    0, 0, "imresize3", "", "numkit:imresize3:rank");
    const keel::usize inR = dims.dim(0);
    const keel::usize inC = (dims.ndims() >= 2) ? dims.dim(1) : 1;
    const keel::usize inD = (dims.ndims() >= 3) ? dims.dim(2) : 1;
    if (V.numel() != inR * inC * inD)
        throw Error("imresize3: V must be a 3-D numeric volume",
                    0, 0, "imresize3", "", "numkit:imresize3:shape");
}

void checkImresize3Scale(keel::f64 scale)
{
    if (!(scale > 0.0))
        throw Error("imresize3: scale must be > 0",
                    0, 0, "imresize3", "", "numkit:imresize3:scale");
}

} // anonymous

namespace detail {

Value imresize(const Value &A, keel::usize outH, keel::usize outW, keel::StringRef method, keel::Allocator *mr)
{
    if (A.isEmpty())
        throw Error("imresize: input image A must be nonempty",
                    0, 0, "imresize", "", "numkit:imresize:emptyInput");
    const Shape s = geomImageShape(A);
    const ValueType t = A.type();
    if (outH == 0 || outW == 0) return makeOut(outH, outW, s.C, t, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> out_buf(outH * outW * s.C, 0.0, scratch.allocator());
    stem::image::Resize2DOptions opts{};
    opts.scale_y = keel::as<keel::f64>(outH) / keel::as<keel::f64>(s.H);
    opts.scale_x = keel::as<keel::f64>(outW) / keel::as<keel::f64>(s.W);
    opts.kernel = parseResize2Kernel(method);
    opts.antialias = true;
    opts.quantize_intermediate = tryIntTypeRange(t, opts.quantize_min, opts.quantize_max);
    keel::discard(stem::image::resize_2d(
        keel::VolRef<keel::f64>(coerce::viewDouble(A, scratch), s.H, s.W, s.C), opts,
        keel::MutVolRef<keel::f64>(out_buf.as_mut_ref(), outH, outW, s.C),
        scratch.allocator()));
    return fromDoubleBufferWideClass(outDimsFor(outH, outW, s.C), out_buf.as_ref(), t, mr);
}

} // namespace detail

namespace {

Value imresizeCore(const Value &A, keel::usize outH, keel::usize outW, keel::f64 scaleY,
                   keel::f64 scaleX, keel::StringRef method, bool antialias,
                   bool quantizeInt, keel::Allocator *mr)
{
    if (A.isEmpty())
        throw Error("imresize: input image A must be nonempty",
                    0, 0, "imresize", "", "numkit:imresize:emptyInput");
    const Shape s = geomImageShape(A);
    const ValueType t = A.type();
    if (outH == 0 || outW == 0) return makeOut(outH, outW, s.C, t, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> out_buf(outH * outW * s.C, 0.0, scratch.allocator());
    stem::image::Resize2DOptions opts{};
    opts.scale_y = scaleY;
    opts.scale_x = scaleX;
    opts.kernel = parseResize2Kernel(method);
    opts.antialias = antialias;
    if (quantizeInt) {
        opts.quantize_intermediate = tryIntTypeRange(t, opts.quantize_min, opts.quantize_max);
    }
    keel::discard(stem::image::resize_2d(
        keel::VolRef<keel::f64>(coerce::viewDouble(A, scratch), s.H, s.W, s.C), opts,
        keel::MutVolRef<keel::f64>(out_buf.as_mut_ref(), outH, outW, s.C),
        scratch.allocator()));
    return detail::fromDoubleBufferWideClass(outDimsFor(outH, outW, s.C), out_buf.as_ref(), t, mr);
}

Value imcropWindow(const Value &A, keel::f64 x1, keel::f64 x2, keel::f64 y1, keel::f64 y2,
                   keel::Allocator *mr)
{
    const Shape s = geomImageShape(A);
    const ValueType t = A.type();
    if (s.H == 0u || s.W == 0u) return makeOut(0u, 0u, s.C, t, mr);

    const keel::i64 c1 = keel::max<keel::i64>(keel::round_i64(keel::min(x1, x2)), 1);
    const keel::i64 c2 = keel::min<keel::i64>(keel::round_i64(keel::max(x1, x2)), keel::as<keel::i64>(s.W));
    const keel::i64 r1 = keel::max<keel::i64>(keel::round_i64(keel::min(y1, y2)), 1);
    const keel::i64 r2 = keel::min<keel::i64>(keel::round_i64(keel::max(y1, y2)), keel::as<keel::i64>(s.H));
    if (c1 > c2 || r1 > r2) return makeOut(0u, 0u, s.C, t, mr);

    const keel::usize hu = keel::as<keel::usize>(r2 - r1 + 1);
    const keel::usize wu = keel::as<keel::usize>(c2 - c1 + 1);
    const keel::usize y0u = keel::as<keel::usize>(r1 - 1);
    const keel::usize x0u = keel::as<keel::usize>(c1 - 1);
    return transformByElemWidthToDims(
        A, outDimsFor(hu, wu, s.C), mr, [&](auto src, auto dst) {
            stem::image::crop_4d(src, s.H, s.W, s.C, 1u, y0u, x0u, 0u, hu, wu, s.C, dst);
        });
}

Value imcrop3Core(const Value &V, const Value &cuboid, keel::Allocator *mr)
{
    checkImcrop3Args(V, cuboid);

    const auto &dV = V.dims();
    const keel::i32 nd = dV.ndims();
    const keel::usize H = dV.dim(0);
    const keel::usize W = dV.dim(1);
    const keel::usize D = dV.dim(2);
    const keel::usize T = (nd >= 4) ? dV.dim(3) : 1;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto cv = coerce::viewDouble(cuboid, scratch);
    auto rd = [&](keel::usize k) {
        return keel::as<keel::i64>(keel::round_i64(cv[k]));
    };
    const keel::i64 xmin = rd(0);
    const keel::i64 ymin = rd(1);
    const keel::i64 zmin = rd(2);
    const keel::i64 xmax = keel::as<keel::i64>(keel::round_i64(cv[0] + cv[3]));
    const keel::i64 ymax = keel::as<keel::i64>(keel::round_i64(cv[1] + cv[4]));
    const keel::i64 zmax = keel::as<keel::i64>(keel::round_i64(cv[2] + cv[5]));

    auto in_range = [](keel::i64 lo, keel::i64 hi, keel::usize N) {
        return lo >= 1 && lo <= keel::as<keel::i64>(N)
            && hi >= 1 && hi <= keel::as<keel::i64>(N) && lo <= hi;
    };
    if (!in_range(xmin, xmax, W) || !in_range(ymin, ymax, H) || !in_range(zmin, zmax, D))
        throw Error("imcrop3: cuboid is out of bounds of the input "
                    "volume — lower bound must be >= 1 and upper "
                    "bound must not exceed the image size",
                    0, 0, "imcrop3", "", "numkit:imcrop3:cropCuboidOutofBounds");

    if ((!V.isNumeric() && !V.isLogical()) || V.isComplex())
        throw Error("imcrop3: unsupported class for V",
                    0, 0, "imcrop3", "", "numkit:imcrop3:cls");

    const keel::usize outH = keel::as<keel::usize>(ymax - ymin + 1);
    const keel::usize outW = keel::as<keel::usize>(xmax - xmin + 1);
    const keel::usize outD = keel::as<keel::usize>(zmax - zmin + 1);
    const keel::usize dims4[4] = {outH, outW, outD, T};
    const Dims outDims = (T == 1u)
        ? ((outD == 1u) ? Dims{outH, outW} : Dims{outH, outW, outD})
        : Dims(dims4, 4);

    const keel::usize y0 = keel::as<keel::usize>(ymin - 1);
    const keel::usize x0 = keel::as<keel::usize>(xmin - 1);
    const keel::usize z0 = keel::as<keel::usize>(zmin - 1);
    return transformByElemWidthToDims(V, outDims, mr, [&](auto src, auto dst) {
        stem::image::crop_4d(src, H, W, D, T, y0, x0, z0, outH, outW, outD, dst);
    });
}

stem::image::RotateInterp parseRotateInterp(keel::StringRef m, keel::StringRef fn = "imrotate",
                                             keel::StringRef errId = "numkit:imrotate:method")
{
    if (methodIsNearest(m)) return stem::image::RotateInterp::Nearest;
    if (m.is_one_of_ignore_ascii_case({"bilinear", "linear", "bil"}))
        return stem::image::RotateInterp::Bilinear;
    if (m.is_one_of_ignore_ascii_case({"bicubic", "cubic", "bic"}))
        return stem::image::RotateInterp::Bicubic;
    throw Error(keel::format("{}: unknown interpolation method '{}'", fn, m),
                0, 0, fn, "", errId);
}

Value imrotateCore(const Value &A, keel::f64 angle, keel::StringRef method, keel::StringRef bbox, keel::Allocator *mr)
{
    const Shape s = geomImageShape(A);
    const ValueType t = A.type();
    const auto interp = parseRotateInterp(method, "imrotate", "numkit:imrotate:method");
    bool isCrop = false;
    if (bbox.equals_ignore_ascii_case("crop")) isCrop = true;
    else if (!bbox.equals_ignore_ascii_case("loose"))
        throw Error(keel::format("imrotate: unknown bounding box option '{}'", bbox),
                    0, 0, "imrotate", "", "numkit:imrotate:bbox");

    const auto outDims = stem::image::rotate_2d_dims(s.H, s.W, angle, isCrop);
    const keel::usize outH = outDims.height;
    const keel::usize outW = outDims.width;
    if (s.H == 0 || s.W == 0 || outH == 0 || outW == 0)
        return makeOut(outH, outW, s.C, t, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> out_buf(outH * outW * s.C, 0.0, scratch.allocator());
    keel::discard(stem::image::rotate_2d(
        keel::VolRef<keel::f64>(coerce::viewDouble(A, scratch), s.H, s.W, s.C), angle, interp, isCrop,
        keel::MutVolRef<keel::f64>(out_buf.as_mut_ref(), outH, outW, s.C)));
    return fromBuffer(outDimsFor(outH, outW, s.C), out_buf.as_ref(), t, mr);
}

Value imtranslate2dCore(const Value &A, keel::f64 dx, keel::f64 dy, stem::image::RotateInterp interp,
                        bool fullView, keel::ArrayRef<keel::f64> fillValues, keel::Allocator *mr)
{
    const Shape s = geomImageShape(A);
    const ValueType t = A.type();
    if (!fillValues.empty() && fillValues.size() != 1u && fillValues.size() != s.C)
        throw Error("imtranslate: FillValues must be a scalar or have length equal to number of channels",
                    0, 0, "imtranslate", "", "numkit:imtranslate:fillValues");
    const auto dims = stem::image::translate_2d_dims(s.H, s.W, dx, dy, fullView);
    if (s.H == 0 || s.W == 0 || dims.height == 0 || dims.width == 0)
        return makeOut(dims.height, dims.width, s.C, t, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> out_buf(dims.height * dims.width * s.C, 0.0, scratch.allocator());
    stem::image::Translate2DOptions topts{};
    topts.dx = dx;
    topts.dy = dy;
    topts.interp = interp;
    topts.full_view = fullView;
    topts.fill_values = fillValues;
    keel::discard(stem::image::translate_2d(
        keel::VolRef<keel::f64>(coerce::viewDouble(A, scratch), s.H, s.W, s.C), topts,
        keel::MutVolRef<keel::f64>(out_buf.as_mut_ref(), dims.height, dims.width, s.C)));
    return detail::fromDoubleBufferWideClass(outDimsFor(dims.height, dims.width, s.C),
                                             out_buf.as_ref(), t, mr);
}

Value imtranslate3dCore(const Value &V, keel::f64 dx, keel::f64 dy, keel::f64 dz,
                        stem::image::RotateInterp interp, bool fullView,
                        keel::f64 fillVal, keel::Allocator *mr)
{
    const auto &d = V.dims();
    const keel::usize H = d.dim(0);
    const keel::usize W = (d.ndims() >= 2) ? d.dim(1) : 1u;
    const keel::usize D = (d.ndims() >= 3) ? d.dim(2) : 1u;
    const ValueType t = V.type();
    const auto outD = stem::image::translate_3d_dims(H, W, D, dx, dy, dz, fullView);
    if (H == 0 || W == 0 || D == 0 || outD.height == 0 || outD.width == 0 || outD.depth == 0)
        return Value::matrix3d(outD.height, outD.width, outD.depth, t, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> out_buf(outD.height * outD.width * outD.depth, 0.0, scratch.allocator());
    stem::image::Translate3DOptions topts{};
    topts.dx = dx;
    topts.dy = dy;
    topts.dz = dz;
    topts.interp = interp;
    topts.full_view = fullView;
    topts.fill_value = fillVal;
    keel::discard(stem::image::translate_3d(
        keel::VolRef<keel::f64>(coerce::viewDouble(V, scratch), H, W, D), topts,
        keel::MutVolRef<keel::f64>(out_buf.as_mut_ref(), outD.height, outD.width, outD.depth)));
    return detail::fromDoubleBufferWideClass(
        Dims{outD.height, outD.width, outD.depth}, out_buf.as_ref(), t, mr);
}

} // anonymous

namespace detail {

Value axes2pix(keel::f64 n, const Value &extent, const Value &axesCoord, keel::Allocator *mr)
{
    Value extentCoerced;
    const Value *extP = &extent;
    if (extent.type() == ValueType::CHAR) {
        extentCoerced = internal::coerceToDoubleImage(extent, mr);
        extP = &extentCoerced;
    }
    const Value &ext = *extP;
    checkAxes2pixArgs(ext);

    const auto &d = axesCoord.dims();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (ext.isComplex() || axesCoord.isComplex()) {
        const auto ev = coerce::viewComplex(ext, scratch);
        Value out = Value::forDimsUninit(d, ValueType::COMPLEX, mr);
        stem::image::axes2pix_complex(
            n, ev.front(), ev.back(), coerce::viewComplex(axesCoord, scratch),
            keel::MutArrayRef<keel::c64>(out.dataMut<keel::c64>(), axesCoord.numel()));
        return out;
    }

    const auto ev = coerce::viewDouble(ext, scratch);
    Value out = Value::forDims(d, ValueType::DOUBLE, mr);
    if (axesCoord.numel() == 0u)
        return internal::castResultToClass(out, ext.type(), mr);

    stem::image::axes2pix_real(
        n, ev.front(), ev.back(), coerce::viewDouble(axesCoord, scratch),
        keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), axesCoord.numel()));
    return internal::castResultToClass(out, ext.type(), mr);
}

} // namespace detail

namespace {

Value impyramidCore(const Value &A, keel::StringRef type, keel::Allocator *mr)
{
    const Shape s = geomImageShape(A);
    bool reduce = false;
    checkImpyramidArgs(type, reduce);
    const ValueType t = A.type();

    const keel::usize Hout = reduce ? (s.H + 1) / 2 : (s.H ? 2 * s.H - 1 : 0);
    const keel::usize Wout = reduce ? (s.W + 1) / 2 : (s.W ? 2 * s.W - 1 : 0);
    if (s.H == 0 || s.W == 0 || Hout == 0 || Wout == 0)
        return makeOut(Hout, Wout, s.C, t, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> out_buf(Hout * Wout * s.C, 0.0, scratch.allocator());
    const auto av = coerce::viewDouble(A, scratch);
    stem::image::PyramidOptions popts{};
    popts.quantize_intermediate = tryIntTypeRange(t, popts.quantize_min, popts.quantize_max);
    if (reduce) {
        keel::discard(stem::image::pyramid_reduce_2d(
            keel::VolRef<keel::f64>(av, s.H, s.W, s.C), popts,
            keel::MutVolRef<keel::f64>(out_buf.as_mut_ref(), Hout, Wout, s.C),
            scratch.allocator()));
    } else {
        keel::discard(stem::image::pyramid_expand_2d(
            keel::VolRef<keel::f64>(av, s.H, s.W, s.C), popts,
            keel::MutVolRef<keel::f64>(out_buf.as_mut_ref(), Hout, Wout, s.C),
            scratch.allocator()));
    }
    return detail::fromDoubleBufferWideClass(outDimsFor(Hout, Wout, s.C), out_buf.as_ref(), t, mr);
}

Value imresize3Core(const Value &V,
                    keel::usize outR, keel::usize outC, keel::usize outD,
                    keel::f64 scaleY, keel::f64 scaleX, keel::f64 scaleZ,
                    keel::StringRef method, bool antialias,
                    keel::Allocator *mr)
{
    checkImresize3Args(V);
    const auto &dims = V.dims();
    const keel::usize inR = dims.dim(0);
    const keel::usize inC = (dims.ndims() >= 2) ? dims.dim(1) : 1;
    const keel::usize inD = (dims.ndims() >= 3) ? dims.dim(2) : 1;

    const ValueType T = V.type();
    if (inR == 0 || inC == 0 || inD == 0 || outR == 0 || outC == 0 || outD == 0)
        return Value::matrix3d(outR, outC, outD, T, mr);

    const auto k = parseResize3Kernel(method);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> out_buf(outR * outC * outD, 0.0, scratch.allocator());
    stem::image::Resize3DOptions opts{};
    opts.scale_y = scaleY;
    opts.scale_x = scaleX;
    opts.scale_z = scaleZ;
    opts.kernel = k;
    opts.antialias = antialias;
    opts.quantize_intermediate = tryIntTypeRange(T, opts.quantize_min, opts.quantize_max);
    keel::discard(stem::image::resize_3d(
        keel::VolRef<keel::f64>(coerce::viewDouble(V, scratch), inR, inC, inD), opts,
        keel::MutVolRef<keel::f64>(out_buf.as_mut_ref(), outR, outC, outD),
        scratch.allocator()));
    return fromBuffer(Dims{outR, outC, outD}, out_buf.as_ref(), T, mr);
}

Value imrotate3Core(const Value &V, keel::f64 angle_deg,
                    keel::f64 Wx, keel::f64 Wy, keel::f64 Wz,
                    keel::StringRef method, keel::StringRef bbox,
                    keel::f64 fill, keel::Allocator *mr)
{
    const auto &dims = V.dims();
    if (dims.ndims() < 2)
        throw Error("imrotate3: V must be a 3-D volume",
                    0, 0, "imrotate3", "", "numkit:imrotate3:rank");
    const keel::usize H = dims.dim(0);
    const keel::usize W = dims.dim(1);
    const keel::usize D = (dims.ndims() >= 3) ? dims.dim(2) : 1;
    if (V.numel() != H * W * D)
        throw Error("imrotate3: V must be a 3-D numeric volume",
                    0, 0, "imrotate3", "", "numkit:imrotate3:shape");

    const keel::f64 norm = keel::sqrt(Wx * Wx + Wy * Wy + Wz * Wz);
    if (norm < 1e-15 || !keel::is_finite(norm))
        throw Error("imrotate3: rotation axis must be non-zero",
                    0, 0, "imrotate3", "", "numkit:imrotate3:axis");

    bool crop = false;
    if (bbox.equals_ignore_ascii_case("crop")) crop = true;
    else if (!(bbox.empty() || bbox.equals_ignore_ascii_case("loose")))
        throw Error("imrotate3: bbox must be 'loose' or 'crop'",
                    0, 0, "imrotate3", "", "numkit:imrotate3:bbox");

    stem::image::RotateInterp interp = stem::image::RotateInterp::Bilinear;
    if (method.equals_ignore_ascii_case("nearest")) interp = stem::image::RotateInterp::Nearest;
    else if (method.is_one_of_ignore_ascii_case({"linear", "bilinear"})) interp = stem::image::RotateInterp::Bilinear;
    else if (method.equals_ignore_ascii_case("cubic")) interp = stem::image::RotateInterp::Bicubic;
    else
        throw Error("imrotate3: method must be 'nearest', 'linear', or 'cubic'",
                    0, 0, "imrotate3", "", "numkit:imrotate3:method");

    const auto outDims = stem::image::imrotate3_output_dims(H, W, D, angle_deg, Wx, Wy, Wz, crop);
    const ValueType T = V.type();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> out_buf(outDims.height * outDims.width * outDims.depth, 0.0, scratch.allocator());
    keel::discard(stem::image::imrotate3_resample(
        keel::VolRef<keel::f64>(coerce::viewDouble(V, scratch), H, W, D),
        angle_deg, Wx, Wy, Wz, interp, fill,
        keel::MutVolRef<keel::f64>(out_buf.as_mut_ref(), outDims.height, outDims.width, outDims.depth)));
    const Dims d = (outDims.depth == 1u)
        ? Dims{outDims.height, outDims.width}
        : Dims{outDims.height, outDims.width, outDims.depth};
    return fromBuffer(d, out_buf.as_ref(), T, mr);
}

keel::String geomText(const Value &v)
{
    if (!v.isText())
        throw Error("image geom: expected a string argument",
                    0, 0, "geom", "", "numkit:image:geom:type");
    return v.toString();
}

} // anonymous

void imresize(const Value &in1, const Value &in2, keel::ArrayRef<Value> opts,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    const bool isIndexed =
        in2.isNumeric() && !in2.isComplex() && in2.dims().ndims() == 2 &&
        in2.dims().cols() == 3 && !opts.empty();
    if (!isIndexed && outs.size() > 1u)
        throw Error("imresize: too many output arguments for non-indexed image",
                    0, 0, "imresize", "", "numkit:imresize:tooManyOutputs");

    const Value &cmap = isIndexed ? in2 : Value();
    Value scaleOrSize = isIndexed ? opts[0] : in2;
    keel::ArrayRef<Value> rem = isIndexed ? opts.slice(1) : opts;

    if (isIndexed) internal::requireColormap(cmap, "imresize", 2);

    keel::String method = keel::String::from("bicubic");
    bool antialias = true;
    keel::String cmapMode = keel::String::from("optimized");
    bool dither = true;

    keel::usize optStart = 0u;
    if (optStart < rem.size() && !rem[optStart].isEmpty() && rem[optStart].isText()) {
        keel::String s = rem[optStart].toString();
        const bool isNvKey = s.is_one_of_ignore_ascii_case(
            {"antialiasing", "method", "outputsize", "scale", "colormap", "dither"});
        if (!isNvKey) {
            method = keel::move(s);
            ++optStart;
        }
    }

    argcheck::ArgParser ap(rem.slice(optStart), "imresize", isIndexed ? 4u + optStart : 3u + optStart);
    ap.forEachRawNvPair([&](keel::StringRef name, const Value &val) {
        if (name.equals_ignore_ascii_case("antialiasing")) {
            antialias = (val.toScalar() != 0.0);
        } else if (name.equals_ignore_ascii_case("method")) {
            method = geomText(val);
        } else if (name.equals_ignore_ascii_case("colormap")) {
            keel::String cm = geomText(val);
            if (!cm.is_one_of_ignore_ascii_case({"optimized", "original"}))
                throw Error("imresize: Colormap must be 'optimized' or 'original'",
                            0, 0, "imresize", "", "numkit:imresize:colormap");
            cmapMode = keel::move(cm);
        } else if (name.equals_ignore_ascii_case("dither")) {
            if (val.isText()) {
                const keel::String ds = val.toString();
                if (ds.equals_ignore_ascii_case("dither")) dither = true;
                else if (ds.equals_ignore_ascii_case("nodither")) dither = false;
                else throw Error("imresize: Dither must be true/false or 'dither'/'nodither'",
                                 0, 0, "imresize", "", "numkit:imresize:dither");
            } else {
                dither = (val.toScalar() != 0.0);
            }
        } else if (name.equals_ignore_ascii_case("outputsize") || name.equals_ignore_ascii_case("scale")) {
            scaleOrSize = val;
        } else {
            throw Error(keel::format("imresize: unknown parameter '{}'", name),
                        0, 0, "imresize", "", "numkit:imresize:nv");
        }
    }, "badNv", "unpairedNv");

    if (in1.isEmpty())
        throw Error("imresize: input image A must be nonempty",
                    0, 0, "imresize", "", "numkit:imresize:emptyInput");
    const Shape s = geomImageShape(in1);

    if (!scaleOrSize.isNumeric() || scaleOrSize.isComplex())
        throw Error("imresize: 2nd arg must be a numeric scalar scale or a 2-element [outH outW]",
                    0, 0, "imresize", "", "numkit:imresize:size");

    keel::usize outH = 0u, outW = 0u;
    keel::f64 scaleY = 0.0, scaleX = 0.0;
    if (scaleOrSize.numel() == 1u) {
        const keel::f64 sc = scaleOrSize.toScalar();
        checkImresizeScale(sc);
        if (!keel::is_finite(sc))
            throw Error("imresize: scale must be finite and positive",
                        0, 0, "imresize", "", "numkit:imresize:scale");
        outH = keel::max<keel::usize>(1u, keel::as<keel::usize>(keel::ceil(sc * keel::as<keel::f64>(s.H))));
        outW = keel::max<keel::usize>(1u, keel::as<keel::usize>(keel::ceil(sc * keel::as<keel::f64>(s.W))));
        scaleY = scaleX = sc;
    } else if (scaleOrSize.numel() == 2u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto sv = coerce::viewDouble(scaleOrSize, scratch);
        const keel::f64 r = sv[0];
        const keel::f64 c = sv[1];
        const bool rNan = keel::is_nan(r);
        const bool cNan = keel::is_nan(c);
        if ((rNan && cNan) ||
            (!rNan && (!keel::is_finite(r) || r <= 0.0)) ||
            (!cNan && (!keel::is_finite(c) || c <= 0.0)))
            throw Error("imresize: target output size must have positive finite dimensions (at most one NaN)",
                        0, 0, "imresize", "", "numkit:imresize:size");
        if (rNan) {
            outW = keel::max<keel::usize>(1u, keel::as<keel::usize>(keel::ceil(c)));
            outH = keel::max<keel::usize>(1u, keel::as<keel::usize>(keel::round(
                c * keel::as<keel::f64>(s.H) / keel::as<keel::f64>(s.W))));
        } else if (cNan) {
            outH = keel::max<keel::usize>(1u, keel::as<keel::usize>(keel::ceil(r)));
            outW = keel::max<keel::usize>(1u, keel::as<keel::usize>(keel::round(
                r * keel::as<keel::f64>(s.W) / keel::as<keel::f64>(s.H))));
        } else {
            outH = keel::max<keel::usize>(1u, keel::as<keel::usize>(keel::ceil(r)));
            outW = keel::max<keel::usize>(1u, keel::as<keel::usize>(keel::ceil(c)));
        }
        scaleY = keel::as<keel::f64>(outH) / keel::as<keel::f64>(s.H);
        scaleX = keel::as<keel::f64>(outW) / keel::as<keel::f64>(s.W);
    } else {
        throw Error("imresize: 2nd arg must be a scalar scale or a 2-element [outH outW]",
                    0, 0, "imresize", "", "numkit:imresize:size");
    }

    if (!isIndexed) {
        outs[0] = imresizeCore(in1, outH, outW, scaleY, scaleX, method.as_ref(), antialias, true, mr);
        return;
    }

    const stem::image::ResizeKernel k = parseResize2Kernel(method.as_ref());
    if (k == stem::image::ResizeKernel::Nearest) {
        outs[0] = imresizeCore(in1, outH, outW, scaleY, scaleX, method.as_ref(), antialias, false, mr);
        if (outs.size() >= 2u) outs[1] = cmap;
        return;
    }

    Value rgb = ind2rgb(in1, cmap, mr);
    Value rgbResized = imresizeCore(rgb, outH, outW, scaleY, scaleX, method.as_ref(), antialias, false, mr);
    keel::transform(keel::ArrayRef<keel::f64>(rgbResized.data<keel::f64>(), rgbResized.numel()),
                    [](keel::f64 v) noexcept {
                        if (!keel::is_finite(v)) return 0.0;
                        return keel::min(1.0, keel::max(0.0, v));
                    },
                    keel::MutArrayRef<keel::f64>(rgbResized.dataMut<keel::f64>(), rgbResized.numel()));
    Value cmapArg = cmapMode.equals_ignore_ascii_case("original")
        ? cmap
        : Value::scalar(keel::as<keel::f64>(cmap.dims().rows()), mr);
    Value ditherArg = Value::fromString(dither ? "dither" : "nodither", mr);
    Value pair[2];
    rgb2ind(rgbResized, cmapArg, ditherArg, keel::MutArrayRef<Value>(pair, 2u), mr);
    outs[0] = keel::move(pair[0]);
    if (outs.size() >= 2u) outs[1] = keel::move(pair[1]);
}

Value imresize3(const Value &V, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 2u, "imresize3");
    keel::String method = keel::String::from("cubic");
    bool antialiasSet = false;
    bool antialias = true;
    bool haveScaleNum = false;
    keel::f64 scaleScalar = 1.0;
    keel::Array<keel::f64> scaleVec3;
    bool haveSize3 = false;
    keel::usize outRows = 0u, outCols = 0u, outDeps = 0u;

    keel::usize optStart = 0u;
    if (optStart < opts.size() && !opts[optStart].isEmpty() && !opts[optStart].isText()) {
        const Value &s = opts[optStart];
        if (!s.isNumeric())
            throw Error("imresize3: 2nd arg must be a numeric scalar scale or [numrows numcols numplanes]",
                        0, 0, "imresize3", "", "numkit:imresize3:size");
        if (s.numel() == 1u) {
            haveScaleNum = true;
            scaleScalar = s.toScalar();
        } else if (s.numel() == 3u) {
            haveSize3 = true;
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const auto sv = coerce::viewDouble(s, scratch);
            outRows = keel::as<keel::usize>(sv[0]);
            outCols = keel::as<keel::usize>(sv[1]);
            outDeps = keel::as<keel::usize>(sv[2]);
        } else {
            throw Error("imresize3: 2nd arg must be scalar scale or [numrows numcols numplanes]",
                        0, 0, "imresize3", "", "numkit:imresize3:size");
        }
        ++optStart;
    }
    if (optStart < opts.size() && opts[optStart].isText()) {
        keel::String s = opts[optStart].toString();
        const bool isNV = s.is_one_of_ignore_ascii_case({"antialiasing", "method", "outputsize", "scale"});
        if (!isNV) {
            method = keel::move(s);
            ++optStart;
        }
    }
    argcheck::ArgParser ap(opts.slice(optStart), "imresize3", 2u + optStart);
    ap.forEachRawNvPair([&](keel::StringRef name, const Value &val) {
        if (name.equals_ignore_ascii_case("antialiasing")) {
            antialiasSet = true;
            antialias = (val.toScalar() != 0.0);
        } else if (name.equals_ignore_ascii_case("method")) {
            method = geomText(val);
        } else if (name.equals_ignore_ascii_case("outputsize")) {
            if (!val.isNumeric() || val.numel() != 3u)
                throw Error("imresize3: OutputSize must be a 3-element numeric vector",
                            0, 0, "imresize3", "", "numkit:imresize3:size");
            haveSize3 = true;
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const auto vv = coerce::viewDouble(val, scratch);
            outRows = keel::as<keel::usize>(vv[0]);
            outCols = keel::as<keel::usize>(vv[1]);
            outDeps = keel::as<keel::usize>(vv[2]);
        } else if (name.equals_ignore_ascii_case("scale")) {
            if (!val.isNumeric())
                throw Error("imresize3: Scale must be a positive numeric scalar or a 3-element vector",
                            0, 0, "imresize3", "", "numkit:imresize3:scaleNV");
            if (val.numel() == 1u) {
                haveScaleNum = true;
                scaleScalar = val.toScalar();
            } else if (val.numel() == 3u) {
                keel::ArenaTemp scratch = keel::get_scratch(mr);
                const auto vv = coerce::viewDouble(val, scratch);
                const keel::f64 sv[3] = {vv[0], vv[1], vv[2]};
                scaleVec3.assign(keel::ArrayRef<keel::f64>(sv, 3u));
            } else {
                throw Error("imresize3: Scale must be a positive number or a 3-element vector",
                            0, 0, "imresize3", "", "numkit:imresize3:scaleNV");
            }
        } else {
            throw Error(keel::format("imresize3: unknown name-value parameter '{}'", name),
                        0, 0, "imresize3", "", "numkit:imresize3:nv");
        }
    }, "type", "nv");

    const auto &d = V.dims();
    const keel::usize inR = d.dim(0);
    const keel::usize inC = (d.ndims() >= 2) ? d.dim(1) : 1;
    const keel::usize inD = (d.ndims() >= 3) ? d.dim(2) : 1;
    if (!haveSize3) {
        keel::f64 sR = 1.0, sC = 1.0, sD = 1.0;
        if (!scaleVec3.empty()) {
            sR = scaleVec3[0]; sC = scaleVec3[1]; sD = scaleVec3[2];
        } else if (haveScaleNum) {
            sR = sC = sD = scaleScalar;
        } else {
            throw Error("imresize3: must specify scale, size, or Scale/OutputSize NV",
                        0, 0, "imresize3", "", "numkit:imresize3:noSize");
        }
        if (!(sR > 0.0 && sC > 0.0 && sD > 0.0))
            throw Error("imresize3: scale factors must be > 0",
                        0, 0, "imresize3", "", "numkit:imresize3:scale");
        outRows = keel::as<keel::usize>(keel::round(sR * keel::f64(inR)));
        outCols = keel::as<keel::usize>(keel::round(sC * keel::f64(inC)));
        outDeps = keel::as<keel::usize>(keel::round(sD * keel::f64(inD)));
    }

    keel::f64 scY = 1.0, scX = 1.0, scZ = 1.0;
    if (haveSize3 && scaleVec3.empty() && !haveScaleNum) {
        scY = keel::f64(outRows) / keel::f64(inR ? inR : 1);
        scX = keel::f64(outCols) / keel::f64(inC ? inC : 1);
        scZ = keel::f64(outDeps) / keel::f64(inD ? inD : 1);
    } else if (!scaleVec3.empty()) {
        scY = scaleVec3[0]; scX = scaleVec3[1]; scZ = scaleVec3[2];
    } else {
        scY = scX = scZ = scaleScalar;
    }

    if (!antialiasSet)
        antialias = (outRows < inR) || (outCols < inC) || (outDeps < inD);

    return imresize3Core(V, outRows, outCols, outDeps, scY, scX, scZ, method.as_ref(), antialias, mr);
}

void imcrop(const Value &in1, const Value &in2, keel::ArrayRef<Value> opts,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    argcheck::checkNargin(2u + opts.size(), 2u, 5u, "imcrop");
    const keel::usize n = 2u + opts.size();

    const Value *imgP = nullptr;
    const Value *rectP = nullptr;
    const Value *worldXP = nullptr;
    const Value *worldYP = nullptr;
    if (n == 2u) {
        imgP = &in1;
        rectP = &in2;
    } else if (n == 3u) {
        imgP = &in1;
        internal::requireColormap(in2, "imcrop", 2);
        rectP = &opts[0];
    } else if (n == 4u) {
        worldXP = &in1;
        worldYP = &in2;
        imgP = &opts[0];
        rectP = &opts[1];
    } else {
        worldXP = &in1;
        worldYP = &in2;
        imgP = &opts[0];
        internal::requireColormap(opts[1], "imcrop", 4);
        rectP = &opts[2];
    }

    const Value &A = *imgP;
    const Value &rect = *rectP;
    if (!rect.isNumeric() || rect.isComplex() || rect.numel() != 4u)
        throw Error("imcrop: rect must be a numeric vector with 4 elements",
                    0, 0, "imcrop", "", "numkit:imcrop:rect");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto rv = coerce::viewDouble(rect, scratch);
    const Shape s = geomImageShape(A);

    keel::f64 x1 = rv[0], x2 = rv[0] + rv[2];
    keel::f64 y1 = rv[1], y2 = rv[1] + rv[3];
    keel::f64 xOut0 = 1.0, xOut1 = keel::as<keel::f64>(s.W);
    keel::f64 yOut0 = 1.0, yOut1 = keel::as<keel::f64>(s.H);

    if (worldXP != nullptr) {
        checkAxes2pixArgs(*worldXP);
        checkAxes2pixArgs(*worldYP);
        const auto xv = coerce::viewDouble(*worldXP, scratch);
        const auto yv = coerce::viewDouble(*worldYP, scratch);
        xOut0 = xv.front(); xOut1 = xv.back();
        yOut0 = yv.front(); yOut1 = yv.back();
        const keel::f64 wxIn[2] = {x1, x2};
        const keel::f64 wyIn[2] = {y1, y2};
        keel::f64 pxOut[2] = {0.0, 0.0};
        keel::f64 pyOut[2] = {0.0, 0.0};
        stem::image::axes2pix_real(keel::as<keel::f64>(s.W), xOut0, xOut1,
                                   keel::ArrayRef<keel::f64>(wxIn, 2u),
                                   keel::MutArrayRef<keel::f64>(pxOut, 2u));
        stem::image::axes2pix_real(keel::as<keel::f64>(s.H), yOut0, yOut1,
                                   keel::ArrayRef<keel::f64>(wyIn, 2u),
                                   keel::MutArrayRef<keel::f64>(pyOut, 2u));
        x1 = pxOut[0]; x2 = pxOut[1];
        y1 = pyOut[0]; y2 = pyOut[1];
    }

    Value cropped = imcropWindow(A, x1, x2, y1, y2, mr);
    auto makeSpan = [&](keel::f64 a, keel::f64 b) {
        Value v = Value::matrix(1, 2, ValueType::DOUBLE, mr);
        v.dataMut<keel::f64>()[0] = a;
        v.dataMut<keel::f64>()[1] = b;
        return v;
    };
    auto makeRectOut = [&]() {
        Value v = Value::matrix(1, 4, ValueType::DOUBLE, mr);
        v.dataMut<keel::f64>()[0] = rv[0];
        v.dataMut<keel::f64>()[1] = rv[1];
        v.dataMut<keel::f64>()[2] = rv[2];
        v.dataMut<keel::f64>()[3] = rv[3];
        return v;
    };

    if (outs.size() == 1u) {
        outs[0] = keel::move(cropped);
    } else if (outs.size() == 2u) {
        outs[0] = keel::move(cropped);
        outs[1] = makeRectOut();
    } else if (outs.size() == 3u) {
        outs[0] = makeSpan(xOut0, xOut1);
        outs[1] = makeSpan(yOut0, yOut1);
        outs[2] = keel::move(cropped);
    } else {
        outs[0] = makeSpan(xOut0, xOut1);
        outs[1] = makeSpan(yOut0, yOut1);
        outs[2] = keel::move(cropped);
        outs[3] = makeRectOut();
    }
}

Value imcrop3(const Value &V, const Value &cuboid, keel::Allocator *mr)
{
    return imcrop3Core(V, cuboid, mr);
}

Value imrotate(const Value &A, const Value &angle, const Value &arg3,
               const Value &arg4, keel::Allocator *mr)
{
    keel::String method = keel::String::from("nearest");
    keel::String bbox = keel::String::from("loose");
    if (!arg3.isUnset() && !arg3.isEmpty()) {
        keel::String s3 = geomText(arg3);
        if (s3.is_one_of_ignore_ascii_case({"loose", "crop"})) {
            bbox = keel::move(s3);
        } else {
            method = keel::move(s3);
            if (!arg4.isUnset() && !arg4.isEmpty()) bbox = geomText(arg4);
        }
    }
    return imrotateCore(A, angle.toScalar(), method.as_ref(), bbox.as_ref(), mr);
}

Value imrotate3(const Value &V, const Value &angleVal, const Value &W,
                keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(3u + opts.size(), 3u, 7u, "imrotate3");
    const keel::f64 angle = angleVal.toScalar();
    if (!W.isNumeric() || W.numel() != 3u)
        throw Error("imrotate3: axis W must be a 3-element numeric vector",
                    0, 0, "imrotate3", "", "numkit:imrotate3:axis");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto wv = coerce::viewDouble(W, scratch);
    const keel::f64 Wx = wv[0], Wy = wv[1], Wz = wv[2];

    keel::String method = keel::String::from("linear");
    keel::String bbox = keel::String::from("loose");
    keel::f64 fill = 0.0;

    keel::usize optStart = 0u;
    if (optStart < opts.size() && opts[optStart].isText()) {
        keel::String s = opts[optStart].toString();
        if (!s.equals_ignore_ascii_case("fillvalues")) {
            method = keel::move(s);
            ++optStart;
        }
    }
    if (optStart < opts.size() && opts[optStart].isText()) {
        keel::String s = opts[optStart].toString();
        if (!s.equals_ignore_ascii_case("fillvalues")) {
            bbox = keel::move(s);
            ++optStart;
        }
    }
    argcheck::ArgParser ap(opts.slice(optStart), "imrotate3", 4u + optStart);
    ap.forEachRawNvPair([&](keel::StringRef name, const Value &val) {
        if (name.equals_ignore_ascii_case("fillvalues")) {
            fill = val.toScalar();
        } else {
            throw Error(keel::format("imrotate3: unknown name-value parameter '{}'", name),
                        0, 0, "imrotate3", "", "numkit:imrotate3:nv");
        }
    }, "type", "nv");

    return imrotate3Core(V, angle, Wx, Wy, Wz, method.as_ref(), bbox.as_ref(), fill, mr);
}

Value imtranslate(const Value &A, const Value &translation, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const bool is3dVol = A.dims().ndims() >= 3 && A.dims().dim(2) > 1u;
    const keel::usize nT = translation.numel();
    if (!translation.isNumeric() || translation.isComplex() ||
        (!is3dVol && nT != 2u) || (is3dVol && nT != 2u && nT != 3u))
        throw Error("imtranslate: translation vector must match image dimensionality",
                    0, 0, "imtranslate", "", "numkit:imtranslate:vec");

    keel::String method = keel::String::from("linear");
    bool fullView = false;
    keel::Array<keel::f64> fillValues;

    keel::usize optStart = 0u;
    if (optStart < opts.size() && !opts[optStart].isEmpty() && opts[optStart].isText()) {
        keel::String s = opts[optStart].toString();
        if (!s.is_one_of_ignore_ascii_case({"outputview", "fillvalues"})) {
            method = keel::move(s);
            ++optStart;
        }
    }
    const auto interp = parseRotateInterp(method.as_ref(), "imtranslate", "numkit:imtranslate:method");

    argcheck::ArgParser ap(opts.slice(optStart), "imtranslate", 3u + optStart);
    ap.forEachRawNvPair([&](keel::StringRef name, const Value &val) {
        if (name.equals_ignore_ascii_case("outputview")) {
            const keel::String ov = geomText(val);
            if (ov.equals_ignore_ascii_case("full")) fullView = true;
            else if (ov.equals_ignore_ascii_case("same")) fullView = false;
            else throw Error("imtranslate: OutputView must be 'same' or 'full'",
                             0, 0, "imtranslate", "", "numkit:imtranslate:outputView");
        } else if (name.equals_ignore_ascii_case("fillvalues")) {
            if (!val.isNumeric() || val.isComplex() || val.isEmpty())
                throw Error("imtranslate: FillValues must be a nonempty real numeric scalar or vector",
                            0, 0, "imtranslate", "", "numkit:imtranslate:fillValues");
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            fillValues.assign(coerce::viewDouble(val, scratch));
        } else {
            throw Error(keel::format("imtranslate: unknown parameter '{}'", name),
                        0, 0, "imtranslate", "", "numkit:imtranslate:nv");
        }
    }, "badNv", "unpairedNv");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto tv = coerce::viewDouble(translation, scratch);
    if (nT == 3u) {
        if (fillValues.size() > 1u)
            throw Error("imtranslate: FillValues must be scalar for 3-D volume translation",
                        0, 0, "imtranslate", "", "numkit:imtranslate:fillValues");
        const keel::f64 fv = fillValues.empty() ? 0.0 : fillValues[0];
        return imtranslate3dCore(A, tv[0], tv[1], tv[2], interp, fullView, fv, mr);
    }
    return imtranslate2dCore(A, tv[0], tv[1], interp, fullView, fillValues.as_ref(), mr);
}

Value impyramid(const Value &A, const Value &direction, keel::Allocator *mr)
{
    return impyramidCore(A, geomText(direction).as_ref(), mr);
}

Value axes2pix(const Value &n, const Value &extent, const Value &axesCoord, keel::Allocator *mr)
{
    return detail::axes2pix(n.toScalar(), extent, axesCoord, mr);
}

} // namespace numkit::image

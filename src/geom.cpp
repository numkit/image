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
    if (m.equals_ignore_ascii_case("lanczos2"))
        return stem::image::ResizeKernel::Lanczos2;
    if (m.equals_ignore_ascii_case("lanczos3"))
        return stem::image::ResizeKernel::Lanczos3;
    return stem::image::ResizeKernel::Cubic;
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
    (void)stem::image::resize_2d(
        keel::VolRef<keel::f64>(A.viewDouble(scratch), s.H, s.W, s.C), opts,
        keel::MutVolRef<keel::f64>(out_buf.as_mut_ref(), outH, outW, s.C),
        scratch.allocator());
    return Value::fromBuffer(outDimsFor(outH, outW, s.C), out_buf.as_ref(), t, mr);
}

} // namespace detail

namespace {

Value imresizeScaleCore(const Value &A, keel::f64 scale, keel::StringRef method, keel::Allocator *mr)
{
    if (A.isEmpty())
        throw Error("imresize: input image A must be nonempty",
                    0, 0, "imresize", "", "numkit:imresize:emptyInput");
    const Shape s = geomImageShape(A);
    checkImresizeScale(scale);
    if (!keel::is_finite(scale))
        throw Error("imresize: scale must be finite and positive",
                    0, 0, "imresize", "", "numkit:imresize:scale");
    const keel::usize outH = keel::as<keel::usize>(keel::round(scale * keel::as<keel::f64>(s.H)));
    const keel::usize outW = keel::as<keel::usize>(keel::round(scale * keel::as<keel::f64>(s.W)));
    const ValueType t = A.type();
    if (outH == 0 || outW == 0) return makeOut(outH, outW, s.C, t, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> out_buf(outH * outW * s.C, 0.0, scratch.allocator());
    stem::image::Resize2DOptions opts{};
    opts.scale_y = scale;
    opts.scale_x = scale;
    opts.kernel = parseResize2Kernel(method);
    opts.antialias = true;
    (void)stem::image::resize_2d(
        keel::VolRef<keel::f64>(A.viewDouble(scratch), s.H, s.W, s.C), opts,
        keel::MutVolRef<keel::f64>(out_buf.as_mut_ref(), outH, outW, s.C),
        scratch.allocator());
    return Value::fromBuffer(outDimsFor(outH, outW, s.C), out_buf.as_ref(), t, mr);
}

Value imcropCore(const Value &A, keel::f64 xmin, keel::f64 ymin, keel::f64 width, keel::f64 height, keel::Allocator *mr)
{
    const Shape s = geomImageShape(A);
    const ValueType t = A.type();
    keel::i32 x0 = keel::max(keel::as<keel::i32>(keel::round(xmin)) - 1, 0);
    keel::i32 y0 = keel::max(keel::as<keel::i32>(keel::round(ymin)) - 1, 0);
    keel::i32 w  = keel::max(keel::as<keel::i32>(keel::round(width))  + 1, 1);
    keel::i32 h  = keel::max(keel::as<keel::i32>(keel::round(height)) + 1, 1);
    if (x0 + w > keel::as<keel::i32>(s.W)) w = keel::as<keel::i32>(s.W) - x0;
    if (y0 + h > keel::as<keel::i32>(s.H)) h = keel::as<keel::i32>(s.H) - y0;
    if (w <= 0 || h <= 0)
        return makeOut(0, 0, s.C, t, mr);

    const keel::usize hu = keel::as<keel::usize>(h);
    const keel::usize wu = keel::as<keel::usize>(w);
    const keel::usize y0u = keel::as<keel::usize>(y0);
    const keel::usize x0u = keel::as<keel::usize>(x0);
    return Value::transformByElemWidthToDims(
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
    const auto cv = cuboid.viewDouble(scratch);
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
    return Value::transformByElemWidthToDims(V, outDims, mr, [&](auto src, auto dst) {
        stem::image::crop_4d(src, H, W, D, T, y0, x0, z0, outH, outW, outD, dst);
    });
}

stem::image::RotateInterp parseRotateInterp(keel::StringRef m)
{
    if (methodIsNearest(m)) return stem::image::RotateInterp::Nearest;
    if (m.is_one_of_ignore_ascii_case({"bicubic", "cubic"}))
        return stem::image::RotateInterp::Bicubic;
    return stem::image::RotateInterp::Bilinear;
}

Value imrotateCore(const Value &A, keel::f64 angle, keel::StringRef method, keel::StringRef bbox, keel::Allocator *mr)
{
    const Shape s = geomImageShape(A);
    const ValueType t = A.type();
    const auto interp = parseRotateInterp(method);
    const bool isCrop = bbox.equals_ignore_ascii_case("crop");

    const auto outDims = stem::image::rotate_2d_dims(s.H, s.W, angle, isCrop);
    const keel::usize outH = outDims.height;
    const keel::usize outW = outDims.width;
    if (s.H == 0 || s.W == 0 || outH == 0 || outW == 0)
        return makeOut(outH, outW, s.C, t, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> out_buf(outH * outW * s.C, 0.0, scratch.allocator());
    (void)stem::image::rotate_2d(
        keel::VolRef<keel::f64>(A.viewDouble(scratch), s.H, s.W, s.C), angle, interp, isCrop,
        keel::MutVolRef<keel::f64>(out_buf.as_mut_ref(), outH, outW, s.C));
    return Value::fromBuffer(outDimsFor(outH, outW, s.C), out_buf.as_ref(), t, mr);
}

Value imtranslateCore(const Value &A, keel::f64 dx, keel::f64 dy, keel::Allocator *mr)
{
    const Shape s = geomImageShape(A);
    const ValueType t = A.type();
    if (s.H == 0 || s.W == 0) return makeOut(s.H, s.W, s.C, t, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> out_buf(s.H * s.W * s.C, 0.0, scratch.allocator());
    (void)stem::image::translate_2d(
        keel::VolRef<keel::f64>(A.viewDouble(scratch), s.H, s.W, s.C), dx, dy,
        keel::MutVolRef<keel::f64>(out_buf.as_mut_ref(), s.H, s.W, s.C));
    return Value::fromBuffer(outDimsFor(s.H, s.W, s.C), out_buf.as_ref(), t, mr);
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
        const auto ev = ext.viewComplex(scratch);
        Value out = Value::forDimsUninit(d, ValueType::COMPLEX, mr);
        stem::image::axes2pix_complex(
            n, ev.front(), ev.back(), axesCoord.viewComplex(scratch),
            keel::MutArrayRef<keel::c64>(out.complexDataMut(), axesCoord.numel()));
        return out;
    }

    const auto ev = ext.viewDouble(scratch);
    Value out = Value::forDims(d, ValueType::DOUBLE, mr);
    if (axesCoord.numel() == 0u)
        return internal::castResultToClass(out, ext.type(), mr);

    stem::image::axes2pix_real(
        n, ev.front(), ev.back(), axesCoord.viewDouble(scratch),
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), axesCoord.numel()));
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
    const auto av = A.viewDouble(scratch);
    if (reduce) {
        (void)stem::image::pyramid_reduce_2d(
            keel::VolRef<keel::f64>(av, s.H, s.W, s.C),
            keel::MutVolRef<keel::f64>(out_buf.as_mut_ref(), Hout, Wout, s.C),
            scratch.allocator());
    } else {
        (void)stem::image::pyramid_expand_2d(
            keel::VolRef<keel::f64>(av, s.H, s.W, s.C),
            keel::MutVolRef<keel::f64>(out_buf.as_mut_ref(), Hout, Wout, s.C),
            scratch.allocator());
    }
    return Value::fromBuffer(outDimsFor(Hout, Wout, s.C), out_buf.as_ref(), t, mr);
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
    (void)stem::image::resize_3d(
        keel::VolRef<keel::f64>(V.viewDouble(scratch), inR, inC, inD), opts,
        keel::MutVolRef<keel::f64>(out_buf.as_mut_ref(), outR, outC, outD),
        scratch.allocator());
    return Value::fromBuffer(Dims{outR, outC, outD}, out_buf.as_ref(), T, mr);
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
    (void)stem::image::imrotate3_resample(
        keel::VolRef<keel::f64>(V.viewDouble(scratch), H, W, D),
        angle_deg, Wx, Wy, Wz, interp, fill,
        keel::MutVolRef<keel::f64>(out_buf.as_mut_ref(), outDims.height, outDims.width, outDims.depth));
    const Dims d = (outDims.depth == 1u)
        ? Dims{outDims.height, outDims.width}
        : Dims{outDims.height, outDims.width, outDims.depth};
    return Value::fromBuffer(d, out_buf.as_ref(), T, mr);
}

keel::String geomText(const Value &v)
{
    if (!v.isText())
        throw Error("image geom: expected a string argument",
                    0, 0, "geom", "", "numkit:image:geom:type");
    return v.toString();
}

} // anonymous

Value imresize(const Value &A, const Value &scaleOrSize, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::String method = keel::String::from("bicubic");
    if (!opts.empty() && !opts[0].isEmpty()) method = geomText(opts[0]);
    if (!scaleOrSize.isNumeric())
        throw Error("imresize: 2nd arg must be a numeric scalar scale or a 2-element [outH outW]",
                    0, 0, "imresize", "", "numkit:imresize:size");
    if (scaleOrSize.numel() == 1u)
        return imresizeScaleCore(A, scaleOrSize.toScalar(), method.as_ref(), mr);
    if (scaleOrSize.numel() == 2u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto sv = scaleOrSize.viewDouble(scratch);
        return detail::imresize(A, keel::as<keel::usize>(sv[0]), keel::as<keel::usize>(sv[1]), method.as_ref(), mr);
    }
    throw Error("imresize: 2nd arg must be a scalar scale or a 2-element [outH outW]",
                0, 0, "imresize", "", "numkit:imresize:size");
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
            const auto sv = s.viewDouble(scratch);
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
            const auto vv = val.viewDouble(scratch);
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
                const auto vv = val.viewDouble(scratch);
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

Value imcrop(const Value &A, const Value &rect, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 5u, "imcrop");
    if (!rect.isNumeric() || rect.numel() < 4u)
        throw Error("imcrop: rect must be a numeric vector with 4 elements",
                    0, 0, "imcrop", "", "numkit:imcrop:rect");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto rv = rect.viewDouble(scratch);
    return imcropCore(A, rv[0], rv[1], rv[2], rv[3], mr);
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
    const auto wv = W.viewDouble(scratch);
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

Value imtranslate(const Value &A, const Value &translation, keel::ArrayRef<Value> /*opts*/, keel::Allocator *mr)
{
    if (!translation.isNumeric() || translation.numel() < 2u)
        throw Error("imtranslate: vector must be a numeric vector with 2 elements",
                    0, 0, "imtranslate", "", "numkit:imtranslate:vec");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto tv = translation.viewDouble(scratch);
    return imtranslateCore(A, tv[0], tv[1], mr);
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

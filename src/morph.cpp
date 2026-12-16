// modules/image/src/morph/morph.cpp
//
// Thin Value/argcheck wrappers for mathematical morphology delegating to stem::image.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/image.hpp>
#include "image_internal.hpp"
#include "type_gates.hpp"
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>
#include <stem/image.h>

namespace numkit::image {

namespace {

keel::f64 classMinValue(ValueType vt) noexcept
{
    keel::f64 lo = 0.0, hi = 1.0;
    if (tryIntTypeRange(vt, lo, hi)) return lo;
    return (vt == ValueType::DOUBLE || vt == ValueType::SINGLE)
        ? -keel::Limits<keel::f64>::infinity()
        : 0.0;
}

Dims makeImgDims(keel::usize rows, keel::usize cols, keel::usize pages) noexcept
{
    return (pages > 1u) ? Dims(rows, cols, pages) : Dims(rows, cols);
}

Value packLogicalNhood(keel::ArrayRef<keel::u8> maskCol, keel::usize rows, keel::usize cols,
                       keel::usize pages, keel::Allocator *mr)
{
    return fromBuffer(makeImgDims(rows, cols, pages), maskCol, ValueType::LOGICAL, mr);
}

Value diamondCross(keel::Allocator *mr)
{
    static constexpr keel::u8 kPat[9] = {0u, 1u, 0u, 1u, 1u, 1u, 0u, 1u, 0u};
    return fromBuffer(Dims(3u, 3u), keel::ArrayRef<keel::u8>(kPat, 9u),
                             ValueType::LOGICAL, mr);
}

void checkStrelArgs(keel::StringRef shape, const Value &arbitraryNhood)
{
    if (shape == "arbitrary" || shape.empty()) {
        if (arbitraryNhood.numel() == 0u ||
            (!arbitraryNhood.isNumeric() && !arbitraryNhood.isLogical()))
            throw Error("strel('arbitrary', NHOOD): valid numeric/logical NHOOD required",
                        0, 0, "strel", "", "numkit:strel:nargin");
    } else if (shape != "square" && shape != "rectangle" && shape != "diamond" &&
               shape != "disk" && shape != "line" && shape != "octagon" &&
               shape != "sphere" && shape != "cube" && shape != "cuboid") {
        throw Error(keel::format("strel: unknown shape '{}'", shape), 0, 0, "strel", "",
                    "numkit:strel:badshape");
    }
}

struct SEColMajor {
    keel::usize rows = 0u;
    keel::usize cols = 0u;
    keel::usize pages = 1u;
    keel::ArrayRef<keel::u8> mask;
};

void unpackSEList(const Value &SE, keel::StringRef fn, keel::Array<SEColMajor> &out,
                  keel::ArenaTemp &scratch)
{
    auto pushNhood = [&](const Value &nhood) {
        if (!nhood.isNumeric() && !nhood.isLogical())
            throw Error(keel::format("{}: structuring element neighborhood must be numeric or logical", fn),
                        0, 0, fn, "", keel::format("numkit:{}:badSE", fn));
        SEColMajor s{};
        s.rows = nhood.dims().rows();
        s.cols = nhood.dims().cols();
        s.pages = nhood.dims().is3D() ? nhood.dims().pages() : 1u;
        s.mask = coerce::viewLogicalBytes(nhood, scratch);
        out.push_back(s);
    };

    if (SE.isObject()) {
        if (objects::classNameRef(SE) != "strel")
            throw Error(keel::format("{}: expected strel object", fn),
                        0, 0, fn, "", keel::format("numkit:{}:badSE", fn));
        const keel::usize K = objects::count(SE);
        if (K == 0u)
            throw Error(keel::format("{}: strel array cannot be empty", fn),
                        0, 0, fn, "", keel::format("numkit:{}:badSE", fn));
        keel::Array<keel::usize> idxs(K, 0u, scratch.allocator());
        keel::iota(idxs, keel::usize{0});
        keel::for_each(idxs, [&](keel::usize k) {
            const ObjectState *st = objects::stateAt(SE, k);
            if (!st)
                throw Error(keel::format("{}: corrupt strel object", fn),
                            0, 0, fn, "", keel::format("numkit:{}:badSE", fn));
            const auto it = st->props.find(keel::StringRef("Neighborhood"));
            if (it == st->props.end())
                throw Error(keel::format("{}: strel object missing Neighborhood", fn),
                            0, 0, fn, "", keel::format("numkit:{}:badSE", fn));
            pushNhood((*it).value);
        });
        return;
    }

    if (SE.isStruct() && SE.numel() >= 1u) {
        const auto &fields = structs::arrayElem(SE, 0u);
        const Value *v = fields.get("Neighborhood");
        if (!v)
            throw Error(keel::format("{}: struct structuring element missing Neighborhood", fn),
                        0, 0, fn, "", keel::format("numkit:{}:badSE", fn));
        pushNhood(*v);
        return;
    }

    if (SE.isNumeric() || SE.isLogical()) {
        pushNhood(SE);
        return;
    }

    throw Error(keel::format("{}: invalid structuring element argument", fn),
                0, 0, fn, "", keel::format("numkit:{}:badSE", fn));
}

struct MorphOpts {
    bool fullShape = false;
    bool isPacked = false;
    bool hasM = false;
    keel::usize packedM = 0u;
};

MorphOpts parseMorphOpts(const Value &opt1, const Value &opt2, const Value &opt3,
                         keel::StringRef fn)
{
    MorphOpts mo;
    const Value opts[3] = {opt1, opt2, opt3};
    keel::for_each(keel::ArrayRef<Value>(opts, 3u), [&](const Value &v) {
        if (v.isUnset() || v.isEmpty()) return;
        if (v.isText()) {
            keel::String lo = v.toString();
            lo.to_ascii_lower_in_place();
            if      (lo == "full")      mo.fullShape = true;
            else if (lo == "same")      mo.fullShape = false;
            else if (lo == "ispacked")  mo.isPacked = true;
            else if (lo == "notpacked") mo.isPacked = false;
            else throw Error(keel::format("{}: unknown option '{}'", fn, v.toString()),
                             0, 0, fn, "", keel::format("numkit:{}:badOpt", fn));
        } else if (v.isNumeric() && v.numel() == 1u) {
            const keel::f64 rd = argcheck::expectedReal(v, 4, "M", fn);
            argcheck::expectedNonNegative(rd, 4, "M", fn);
            const keel::i32 mv = argcheck::expectedInteger(rd, 4, "M", fn);
            mo.hasM = true;
            mo.packedM = keel::as<keel::usize>(mv);
        } else {
            throw Error(keel::format("{}: invalid trailing option", fn),
                        0, 0, fn, "", keel::format("numkit:{}:badOpt", fn));
        }
    });
    return mo;
}

template <bool IsErode>
Value morphStep(const Value &I, const SEColMajor &se, bool fullShape, keel::Allocator *mr)
{
    const ValueType vt = I.type();
    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    const keel::usize D = I.dims().is3D() ? I.dims().pages() : 1u;
    if (H == 0u || W == 0u || D == 0u) return Value::forDims(I.dims(), vt, mr);

    const bool useNd = fullShape || (D > 1u) || (se.pages > 1u);
    const keel::usize outH = fullShape ? (H + se.rows - 1u) : H;
    const keel::usize outW = fullShape ? (W + se.cols - 1u) : W;
    const keel::usize outD = fullShape ? (D + se.pages - 1u) : keel::max(D, se.pages);
    const Dims outDims = makeImgDims(outH, outW, outD);
    const keel::usize outN = outH * outW * outD;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::VolRef<keel::u8> seVol(se.mask, se.rows, se.cols, se.pages);
    const keel::MatRef<keel::u8> seMat(se.mask, se.rows, se.cols);

    if (I.isLogical()) {
        Value out = Value::forDims(outDims, ValueType::LOGICAL, mr);
        const keel::usize inN = I.numel();
        if (useNd) {
            const keel::VolRef<keel::u8> srcRef(keel::ArrayRef<keel::u8>(I.logicalSpan().data(), inN), H, W, D);
            const keel::MutVolRef<keel::u8> dstRef(keel::MutArrayRef<keel::u8>(out.logicalSpanMut().data(), outN), outH, outW, outD);
            keel::discard(IsErode
                ? stem::image::morph_erode_binary_nd(srcRef, seVol, fullShape, dstRef)
                : stem::image::morph_dilate_binary_nd(srcRef, seVol, fullShape, dstRef));
        } else {
            const keel::MatRef<keel::u8> srcRef(keel::ArrayRef<keel::u8>(I.logicalSpan().data(), inN), H, W);
            const keel::MutMatRef<keel::u8> dstRef(keel::MutArrayRef<keel::u8>(out.logicalSpanMut().data(), outN), outH, outW);
            keel::discard(IsErode
                ? stem::image::morph_erode_binary(srcRef, seMat, dstRef, scratch.allocator())
                : stem::image::morph_dilate_binary(srcRef, seMat, dstRef, scratch.allocator()));
        }
        return out;
    }

    if (vt == ValueType::UINT8) {
        Value out = Value::forDims(outDims, ValueType::UINT8, mr);
        if (useNd) {
            const keel::VolRef<keel::u8> srcRef(I.span<keel::u8>(), H, W, D);
            const keel::MutVolRef<keel::u8> dstRef(out.spanMut<keel::u8>(), outH, outW, outD);
            keel::discard(IsErode
                ? stem::image::morph_erode_nd(srcRef, seVol, fullShape, dstRef)
                : stem::image::morph_dilate_nd(srcRef, seVol, fullShape, dstRef));
        } else {
            const keel::MatRef<keel::u8> srcRef(I.span<keel::u8>(), H, W);
            const keel::MutMatRef<keel::u8> dstRef(out.spanMut<keel::u8>(), outH, outW);
            keel::discard(IsErode
                ? stem::image::morph_erode(srcRef, seMat, dstRef, scratch.allocator())
                : stem::image::morph_dilate(srcRef, seMat, dstRef, scratch.allocator()));
        }
        return out;
    }

    keel::Array<keel::f64> dstF(outN, scratch.allocator());
    if (useNd) {
        const keel::VolRef<keel::f64> srcRef(coerce::viewDouble(I, scratch), H, W, D);
        const keel::MutVolRef<keel::f64> dstRef(dstF.as_mut_ref(), outH, outW, outD);
        keel::discard(IsErode
            ? stem::image::morph_erode_nd(srcRef, seVol, fullShape, dstRef)
            : stem::image::morph_dilate_nd(srcRef, seVol, fullShape, dstRef));
    } else {
        const keel::MatRef<keel::f64> srcRef = coerce::viewMatDouble(I, scratch);
        const keel::MutMatRef<keel::f64> dstRef(dstF.as_mut_ref(), outH, outW);
        keel::discard(IsErode
            ? stem::image::morph_erode(srcRef, seMat, dstRef)
            : stem::image::morph_dilate(srcRef, seMat, dstRef));
    }
    return fromBuffer(outDims, dstF.as_ref(), vt, mr);
}

template <bool IsErode>
Value morphOp(const Value &I, const Value &SE, const MorphOpts &mo, keel::StringRef fn,
              keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<SEColMajor> ses(scratch.allocator());
    unpackSEList(SE, fn, ses, scratch);

    if (mo.isPacked) {
        if (I.type() != ValueType::UINT32 || I.dims().is3D())
            throw Error(keel::format("{}: packed input must be a 2-D uint32 matrix", fn),
                        0, 0, fn, "", keel::format("numkit:{}:badtype", fn));
        constexpr keel::usize kBits = 32u;
        const keel::usize pH = I.dims().rows();
        const keel::usize W = I.dims().cols();
        const keel::usize M = mo.hasM ? mo.packedM : (pH * kBits);
        if (M > pH * kBits)
            throw Error(keel::format("{}: unpacked row count M exceeds packed height", fn),
                        0, 0, fn, "", keel::format("numkit:{}:badM", fn));
        Value unp = Value::matrix(M, W, ValueType::LOGICAL, mr);
        if (M > 0u && W > 0u) {
            keel::discard(stem::image::bwunpack_2d(
                keel::MatRef<keel::u32>(I.span<keel::u32>(), pH, W),
                keel::MutMatRef<keel::u8>(keel::MutArrayRef<keel::u8>(unp.logicalSpanMut().data(), M * W), M, W)));
        }
        keel::for_each(ses, [&](const SEColMajor &se) {
            unp = morphStep<IsErode>(unp, se, mo.fullShape, mr);
        });
        const keel::usize fH = unp.dims().rows();
        const keel::usize fW = unp.dims().cols();
        const keel::usize outPH = (fH + kBits - 1u) / kBits;
        Value out = Value::matrix(outPH, fW, ValueType::UINT32, mr);
        if (fH > 0u && fW > 0u) {
            keel::discard(stem::image::bwpack_2d(
                keel::MatRef<keel::u8>(coerce::viewLogicalBytes(unp, scratch), fH, fW),
                keel::MutMatRef<keel::u32>(out.spanMut<keel::u32>(), outPH, fW)));
        }
        return out;
    }

    const ValueType vt = I.type();
    if (vt != ValueType::DOUBLE && vt != ValueType::SINGLE && vt != ValueType::LOGICAL &&
        !internal::isStdImageIntClass(vt)) {
        throw Error("morph: unsupported class", 0, 0, "morph", "", "numkit:morph:badtype");
    }

    Value cur = I;
    keel::for_each(ses, [&](const SEColMajor &se) {
        cur = morphStep<IsErode>(cur, se, mo.fullShape, mr);
    });
    return cur;
}

Value tophatSubtract(const Value &lhs, const Value &rhs, keel::Allocator *mr)
{
    const keel::usize N = lhs.numel();
    if (N == 0u) return Value::forDims(lhs.dims(), lhs.type(), mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> diff(N, scratch.allocator());
    stem::image::imarith_binary(
        stem::image::ArithOp::Subtract,
        coerce::viewDouble(lhs, scratch), coerce::viewDouble(rhs, scratch), diff.as_mut_ref());
    return fromBuffer(lhs.dims(), diff.as_ref(), lhs.type(), mr);
}

Value strelCore(keel::StringRef shape, keel::ArrayRef<keel::f64> params,
                const Value &arbitraryNhood, keel::Allocator *mr)
{
    checkStrelArgs(shape, arbitraryNhood);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value nhood;
    keel::f64 dimVal = 2.0;

    if (shape != "arbitrary" && !shape.empty()) {
        keel::Result<stem::image::StrelMask> sr = keel::ErrorCode::InvalidArgument;
        if (shape == "square") {
            const keel::i32 N = params.empty() ? 3 : keel::as<keel::i32>(params[0]);
            sr = stem::image::strel_square(N, scratch.allocator());
        } else if (shape == "rectangle") {
            const keel::i32 r = params.size() >= 1u ? keel::as<keel::i32>(params[0]) : 3;
            const keel::i32 c = params.size() >= 2u ? keel::as<keel::i32>(params[1]) : r;
            sr = stem::image::strel_rect(r, c, scratch.allocator());
        } else if (shape == "diamond") {
            const keel::i32 r = params.empty() ? 1 : keel::as<keel::i32>(params[0]);
            sr = stem::image::strel_diamond(r, scratch.allocator());
        } else if (shape == "disk") {
            const keel::f64 r = params.empty() ? 5.0 : params[0];
            const keel::i32 n = params.size() >= 2u ? keel::as<keel::i32>(params[1]) : 4;
            sr = stem::image::strel_disk(r, n, scratch.allocator());
        } else if (shape == "line") {
            const keel::f64 len = params.size() >= 1u ? params[0] : 3.0;
            const keel::f64 th  = params.size() >= 2u ? params[1] : 0.0;
            sr = stem::image::strel_line(len, th, scratch.allocator());
        } else if (shape == "octagon") {
            const keel::f64 r = params.empty() ? 0.0 : params[0];
            if (params.empty() || !keel::is_finite(r) || r < 0.0 ||
                keel::floor(r) != r || (keel::as<keel::i32>(r) % 3) != 0)
                throw Error("strel('octagon', R): R must be a non-negative multiple of 3",
                            0, 0, "strel", "", "numkit:strel:badRadius");
            sr = stem::image::strel_octagon(keel::as<keel::i32>(r), scratch.allocator());
        } else if (shape == "sphere") {
            const keel::f64 r = params.empty() ? 1.0 : params[0];
            if (!keel::is_finite(r) || r < 0.0 || keel::floor(r) != r)
                throw Error("strel('sphere', R): R must be a non-negative integer",
                            0, 0, "strel", "", "numkit:strel:badRadius");
            dimVal = 3.0;
            sr = stem::image::strel_sphere(keel::as<keel::i32>(r), scratch.allocator());
        } else if (shape == "cube") {
            const keel::f64 w = params.empty() ? 3.0 : params[0];
            if (!keel::is_finite(w) || w < 0.0 || keel::floor(w) != w)
                throw Error("strel('cube', W): W must be a non-negative integer",
                            0, 0, "strel", "", "numkit:strel:badWidth");
            dimVal = 3.0;
            sr = stem::image::strel_cube(keel::as<keel::i32>(w), scratch.allocator());
        } else {
            if (params.size() != 3u)
                throw Error("strel('cuboid', [M N P]): requires a 3-element size vector",
                            0, 0, "strel", "", "numkit:strel:badSize");
            dimVal = 3.0;
            sr = stem::image::strel_cuboid(keel::as<keel::i32>(params[0]),
                                           keel::as<keel::i32>(params[1]),
                                           keel::as<keel::i32>(params[2]), scratch.allocator());
        }
        if (sr.is_err())
            throw Error("strel: invalid shape parameters", 0, 0, "strel", "", "numkit:strel:badParams");
        nhood = packLogicalNhood(sr->mask.as_ref(), sr->rows, sr->cols, sr->pages, mr);
    } else {
        const auto &d = arbitraryNhood.dims();
        const keel::usize pages = d.is3D() ? d.pages() : 1u;
        if (d.is3D() && pages > 1u) dimVal = 3.0;
        nhood = packLogicalNhood(coerce::viewLogicalBytes(arbitraryNhood, scratch), d.rows(), d.cols(), pages, mr);
    }

    keel::Allocator *objAlloc = mr ? mr : keel::default_allocator();
    auto st = keel::make_arc_in<ObjectState>(objAlloc, objAlloc);
    st->className = keel::String("strel", objAlloc);
    st->props.put(keel::String("Neighborhood", objAlloc), keel::move(nhood));
    st->props.put(keel::String("Dimensionality", objAlloc), Value::scalar(dimVal, objAlloc));
    return objects::create("strel", keel::move(st), /*isHandle=*/false, objAlloc);
}

Value imreconstructCore(const Value &marker, const Value &mask, keel::i32 conn, keel::Allocator *mr)
{
    internal::requireImageClass(marker, "imreconstruct", "marker", 1,
                                internal::ImgClasses::AnyNumericReal);
    internal::requireImageClass(mask, "imreconstruct", "mask", 2,
                                internal::ImgClasses::AnyNumericReal);
    if (marker.type() != mask.type())
        throw Error(keel::format("imreconstruct: marker and mask must have the same "
                                 "class (got {} and {}).",
                                 mtypeName(marker.type()), mtypeName(mask.type())),
                    0, 0, "imreconstruct", "", "numkit:imreconstruct:notSameClass");
    const bool is3d = marker.dims().is3D();
    if (mask.dims().is3D() != is3d ||
        mask.dims().rows() != marker.dims().rows() ||
        mask.dims().cols() != marker.dims().cols() ||
        (is3d && mask.dims().pages() != marker.dims().pages()))
        throw Error("imreconstruct: marker and mask must have the same shape",
                    0, 0, "imreconstruct", "", "numkit:imreconstruct:shape");

    const keel::usize H = marker.dims().rows();
    const keel::usize W = marker.dims().cols();
    const keel::usize D = is3d ? marker.dims().pages() : 1u;
    const keel::usize N = marker.numel();
    const ValueType srcT = marker.type();
    if (N == 0u) return Value::forDims(marker.dims(), srcT, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> reconF(N, scratch.allocator());
    if (is3d) {
        keel::discard(stem::image::imreconstruct_3d(
            keel::VolRef<keel::f64>(coerce::viewDouble(marker, scratch), H, W, D),
            keel::VolRef<keel::f64>(coerce::viewDouble(mask, scratch), H, W, D), conn,
            keel::MutVolRef<keel::f64>(reconF.as_mut_ref(), H, W, D), scratch.allocator()));
    } else {
        keel::discard(stem::image::imreconstruct(
            coerce::viewMatDouble(marker, scratch), coerce::viewMatDouble(mask, scratch), conn,
            keel::MutMatRef<keel::f64>(reconF.as_mut_ref(), H, W), scratch.allocator()));
    }
    return fromBuffer(marker.dims(), reconF.as_ref(), srcT, mr);
}

Value imregionalmaxCore(const Value &I, keel::i32 conn, keel::Allocator *mr)
{
    internal::requireImageClass(I, "imregionalmax", "I", 1, internal::ImgClasses::AnyNumericReal);
    const bool is3d = I.dims().is3D();
    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    const keel::usize D = is3d ? I.dims().pages() : 1u;
    const keel::usize N = I.numel();
    Value out = Value::forDims(I.dims(), ValueType::LOGICAL, mr);
    if (N == 0u) return out;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (is3d) {
        keel::discard(stem::image::imregionalmax_3d(
            keel::VolRef<keel::f64>(coerce::viewDouble(I, scratch), H, W, D), conn,
            keel::MutVolRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalSpanMut().data(), N), H, W, D),
            scratch.allocator()));
    } else {
        keel::discard(stem::image::imregionalmax_2d(
            coerce::viewMatDouble(I, scratch), conn,
            keel::MutMatRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalSpanMut().data(), N), H, W),
            scratch.allocator()));
    }
    return out;
}

Value imregionalminCore(const Value &I, keel::i32 conn, keel::Allocator *mr)
{
    internal::requireImageClass(I, "imregionalmin", "I", 1, internal::ImgClasses::AnyNumericReal);
    const bool is3d = I.dims().is3D();
    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    const keel::usize D = is3d ? I.dims().pages() : 1u;
    const keel::usize N = I.numel();
    Value out = Value::forDims(I.dims(), ValueType::LOGICAL, mr);
    if (N == 0u) return out;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (is3d) {
        keel::discard(stem::image::imregionalmin_3d(
            keel::VolRef<keel::f64>(coerce::viewDouble(I, scratch), H, W, D), conn,
            keel::MutVolRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalSpanMut().data(), N), H, W, D),
            scratch.allocator()));
    } else {
        keel::discard(stem::image::imregionalmin_2d(
            coerce::viewMatDouble(I, scratch), conn,
            keel::MutMatRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalSpanMut().data(), N), H, W),
            scratch.allocator()));
    }
    return out;
}

Value imhmaxCore(const Value &I, keel::f64 h, keel::i32 conn, keel::Allocator *mr)
{
    internal::requireImageClass(I, "imhmax", "I", 1, internal::ImgClasses::FloatInt);
    if (!(h >= 0.0))
        throw Error("imhmax: h must be >= 0", 0, 0, "imhmax", "", "numkit:imhmax:h");
    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    const keel::usize N = I.numel();
    if (N == 0u) return Value::matrix(H, W, I.type(), mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value J = Value::matrix(H, W, ValueType::DOUBLE, mr);
    keel::discard(stem::image::imhmax_2d(
        coerce::viewMatDouble(I, scratch), h, conn,
        keel::MutMatRef<keel::f64>(J.spanMut<keel::f64>(), H, W),
        scratch.allocator()));
    return internal::castResultToClass(J, I.type(), mr);
}

Value imhminCore(const Value &I, keel::f64 h, keel::i32 conn, keel::Allocator *mr)
{
    internal::requireImageClass(I, "imhmin", "I", 1, internal::ImgClasses::FloatInt);
    if (!(h >= 0.0))
        throw Error("imhmin: h must be >= 0", 0, 0, "imhmin", "", "numkit:imhmin:h");
    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    const keel::usize N = I.numel();
    if (N == 0u) return Value::matrix(H, W, I.type(), mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value J = Value::matrix(H, W, ValueType::DOUBLE, mr);
    keel::discard(stem::image::imhmin_2d(
        coerce::viewMatDouble(I, scratch), h, conn,
        keel::MutMatRef<keel::f64>(J.spanMut<keel::f64>(), H, W),
        scratch.allocator()));
    return internal::castResultToClass(J, I.type(), mr);
}

Value imclearborderCore(const Value &BW, keel::i32 conn, keel::Allocator *mr)
{
    internal::requireImageClass(BW, "imclearborder", "BW", 1, internal::ImgClasses::FloatIntLog);
    const bool is3d = BW.dims().is3D();
    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    const keel::usize D = is3d ? BW.dims().pages() : 1u;
    const keel::usize N = BW.numel();
    if (N == 0u) return Value::forDims(BW.dims(), BW.type(), mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (BW.type() == ValueType::LOGICAL) {
        Value out = Value::forDims(BW.dims(), ValueType::LOGICAL, mr);
        keel::discard(stem::image::imclearborder_nd(
            keel::VolRef<keel::u8>(coerce::viewLogicalBytes(BW, scratch), H, W, D), conn,
            keel::MutVolRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalSpanMut().data(), N), H, W, D),
            scratch.allocator()));
        return out;
    }

    keel::Array<keel::f64> dstF(N, 0.0, scratch.allocator());
    keel::discard(stem::image::imclearborder_nd(
        keel::VolRef<keel::f64>(coerce::viewDouble(BW, scratch), H, W, D), conn,
        classMinValue(BW.type()),
        keel::MutVolRef<keel::f64>(dstF.as_mut_ref(), H, W, D), scratch.allocator()));
    return fromBuffer(BW.dims(), dstF.as_ref(), BW.type(), mr);
}

Value imkeepborderCore(const Value &BW, keel::i32 conn, keel::u32 borderMask, keel::Allocator *mr)
{
    internal::requireImageClass(BW, "imkeepborder", "BW", 1, internal::ImgClasses::FloatIntLog);
    const bool is3d = BW.dims().is3D();
    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    const keel::usize D = is3d ? BW.dims().pages() : 1u;
    const keel::usize N = BW.numel();
    if (N == 0u) return Value::forDims(BW.dims(), BW.type(), mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (BW.type() == ValueType::LOGICAL) {
        Value out = Value::forDims(BW.dims(), ValueType::LOGICAL, mr);
        keel::discard(stem::image::imkeepborder_nd(
            keel::VolRef<keel::u8>(coerce::viewLogicalBytes(BW, scratch), H, W, D), conn, borderMask,
            keel::MutVolRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalSpanMut().data(), N), H, W, D),
            scratch.allocator()));
        return out;
    }

    keel::Array<keel::f64> dstF(N, 0.0, scratch.allocator());
    keel::discard(stem::image::imkeepborder_nd(
        keel::VolRef<keel::f64>(coerce::viewDouble(BW, scratch), H, W, D), conn, borderMask,
        classMinValue(BW.type()),
        keel::MutVolRef<keel::f64>(dstF.as_mut_ref(), H, W, D), scratch.allocator()));
    return fromBuffer(BW.dims(), dstF.as_ref(), BW.type(), mr);
}

stem::image::Bwmorph3Op parseBwmorph3Op(const Value &V, keel::StringRef op)
{
    stem::image::Bwmorph3Op parsed = stem::image::Bwmorph3Op::Branchpoints;
    if      (op == "branchpoints") parsed = stem::image::Bwmorph3Op::Branchpoints;
    else if (op == "clean")        parsed = stem::image::Bwmorph3Op::Clean;
    else if (op == "endpoints")    parsed = stem::image::Bwmorph3Op::Endpoints;
    else if (op == "fill")         parsed = stem::image::Bwmorph3Op::Fill;
    else if (op == "majority")     parsed = stem::image::Bwmorph3Op::Majority;
    else if (op == "remove")       parsed = stem::image::Bwmorph3Op::Remove;
    else throw Error(keel::format("bwmorph3: unknown operation '{}'", op),
                     0, 0, "bwmorph3", "", "numkit:bwmorph3:badOp");

    if (V.dims().ndim() > 3)
        throw Error("bwmorph3: input must be a 2-D or 3-D array",
                    0, 0, "bwmorph3", "", "numkit:bwmorph3:rank");
    return parsed;
}

stem::image::BwmorphOp parseBwmorphOp(const Value &BW, keel::StringRef op)
{
    internal::requireImageClass(BW, "bwmorph", "BW", 1, internal::ImgClasses::AnyNumericReal);
    if (BW.dims().ndim() > 2 || BW.dims().is3D())
        throw Error("bwmorph: input must be a 2-D binary image",
                    0, 0, "bwmorph", "", "numkit:bwmorph:unsupportedShape");

    if (op == "dilate")                   return stem::image::BwmorphOp::Dilate;
    if (op == "erode")                    return stem::image::BwmorphOp::Erode;
    if (op == "bridge")                   return stem::image::BwmorphOp::Bridge;
    if (op == "clean")                    return stem::image::BwmorphOp::Clean;
    if (op == "diag")                     return stem::image::BwmorphOp::Diag;
    if (op == "endpoints")                return stem::image::BwmorphOp::Endpoints;
    if (op == "fatten")                   return stem::image::BwmorphOp::Fatten;
    if (op == "fill")                     return stem::image::BwmorphOp::Fill;
    if (op == "hbreak")                   return stem::image::BwmorphOp::Hbreak;
    if (op == "majority")                 return stem::image::BwmorphOp::Majority;
    if (op == "perim4")                   return stem::image::BwmorphOp::Perim4;
    if (op == "perim8")                   return stem::image::BwmorphOp::Perim8;
    if (op == "remove")                   return stem::image::BwmorphOp::Remove;
    if (op == "open")                     return stem::image::BwmorphOp::Open;
    if (op == "close")                    return stem::image::BwmorphOp::Close;
    if (op == "bothat")                   return stem::image::BwmorphOp::Bothat;
    if (op == "tophat")                   return stem::image::BwmorphOp::Tophat;
    if (op == "thin")                     return stem::image::BwmorphOp::Thin;
    if (op == "skeleton" || op == "skel") return stem::image::BwmorphOp::Skel;
    if (op == "shrink")                   return stem::image::BwmorphOp::Shrink;
    if (op == "spur")                     return stem::image::BwmorphOp::Spur;
    if (op == "thicken")                  return stem::image::BwmorphOp::Thicken;
    if (op == "branchpoints")             return stem::image::BwmorphOp::Branchpoints;

    throw Error(keel::format("bwmorph: unknown operation '{}'", op),
                0, 0, "bwmorph", "", "numkit:bwmorph:badOp");
}

keel::i32 nameToDir8(keel::StringRef s)
{
    if (s == "N")  return 0;
    if (s == "NE") return 1;
    if (s == "E")  return 2;
    if (s == "SE") return 3;
    if (s == "S")  return 4;
    if (s == "SW") return 5;
    if (s == "W")  return 6;
    if (s == "NW") return 7;
    return -1;
}

keel::i32 nameToDir4(keel::StringRef s)
{
    if (s == "N") return 0;
    if (s == "E") return 1;
    if (s == "S") return 2;
    if (s == "W") return 3;
    return -1;
}

keel::i32 parseConnArg(const Value &v, keel::i32 pos, keel::StringRef fn, keel::i32 defVal)
{
    if (v.isUnset() || v.isEmpty()) return defVal;
    return argcheck::expectedOneOf(
        argcheck::expectedReal(v, pos, "conn", fn), {4, 8}, pos, "conn", fn);
}

keel::i32 parseConnNdArg(const Value &v, bool is3d, keel::i32 pos, keel::StringRef fn, keel::i32 defVal)
{
    if (v.isUnset() || v.isEmpty()) return defVal;
    if (is3d) {
        return argcheck::expectedOneOf(
            argcheck::expectedReal(v, pos, "conn", fn), {6, 18, 26}, pos, "conn", fn);
    }
    return argcheck::expectedOneOf(
        argcheck::expectedReal(v, pos, "conn", fn), {4, 8}, pos, "conn", fn);
}

keel::u32 parseBordersValue(const Value &val, bool is3d)
{
    keel::u32 mask = 0u;
    auto addName = [&](keel::StringRef raw) {
        keel::String s = keel::String::from(raw);
        s.to_ascii_lower_in_place();
        if      (s == "all")    mask |= 0x3Fu;
        else if (s == "top")    mask |= 1u;
        else if (s == "bottom") mask |= 2u;
        else if (s == "left")   mask |= 4u;
        else if (s == "right")  mask |= 8u;
        else if (s == "front" && is3d) mask |= 16u;
        else if (s == "back"  && is3d) mask |= 32u;
        else throw Error(keel::format("imkeepborder: invalid border '{}'", raw),
                         0, 0, "imkeepborder", "", "numkit:imkeepborder:badBorder");
    };

    if (val.isChar()) {
        addName(val.toString().as_ref());
    } else if (val.isString()) {
        keel::ArenaTemp scratch = keel::get_scratch(nullptr);
        const keel::usize n = val.numel();
        if (n == 0u)
            throw Error("imkeepborder: Borders must not be empty",
                        0, 0, "imkeepborder", "", "numkit:imkeepborder:badBorder");
        keel::Array<keel::usize> idx(n, 0u, scratch.allocator());
        keel::iota(idx, keel::usize{0});
        keel::for_each(idx, [&](keel::usize i) { addName(strings::elemRef(val, i)); });
    } else if (val.isCell()) {
        const auto cells = cells::items(val).as_ref();
        if (cells.empty())
            throw Error("imkeepborder: Borders must not be empty",
                        0, 0, "imkeepborder", "", "numkit:imkeepborder:badBorder");
        keel::for_each(cells, [&](const Value &c) {
            if (!c.isText())
                throw Error("imkeepborder: Borders entries must be strings",
                            0, 0, "imkeepborder", "", "numkit:imkeepborder:badBorder");
            addName(c.toString().as_ref());
        });
    } else {
        throw Error("imkeepborder: Borders must be a string or cell array of border names",
                    0, 0, "imkeepborder", "", "numkit:imkeepborder:badBorder");
    }
    return mask;
}

} // anonymous

Value strel(const Value &shape, const Value &p1, const Value &p2, const Value &p3,
            keel::Allocator *mr)
{
    if (shape.isUnset()) {
        const keel::f64 dflt = 3.0;
        return strelCore("square", keel::ArrayRef<keel::f64>(&dflt, 1u), Value(), mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!shape.isText()) {
        return strelCore("arbitrary", {}, shape, mr);
    }

    keel::String shapeStr = shape.toString();
    shapeStr.to_ascii_lower_in_place();
    keel::Array<keel::f64> params(scratch.allocator());
    Value arbitrary;

    auto consume = [&](const Value &a) {
        if (a.isUnset() || a.isText()) return;
        if (shapeStr == "arbitrary") {
            arbitrary = a;
            return;
        }
        keel::for_each(coerce::viewDouble(a, scratch), [&](keel::f64 v) { params.push_back(v); });
    };
    consume(p1);
    consume(p2);
    consume(p3);

    return strelCore(shapeStr.as_ref(), params.as_ref(), arbitrary, mr);
}

Value imerode(const Value &A, const Value &se, const Value &opt1,
              const Value &opt2, const Value &opt3, keel::Allocator *mr)
{
    return morphOp<true>(A, se, parseMorphOpts(opt1, opt2, opt3, "imerode"), "imerode", mr);
}

Value imdilate(const Value &A, const Value &se, const Value &opt1,
               const Value &opt2, const Value &opt3, keel::Allocator *mr)
{
    return morphOp<false>(A, se, parseMorphOpts(opt1, opt2, opt3, "imdilate"), "imdilate", mr);
}

Value imopen(const Value &A, const Value &se, keel::Allocator *mr)
{
    return imdilate(imerode(A, se, Value(), Value(), Value(), mr), se,
                    Value(), Value(), Value(), mr);
}

Value imclose(const Value &A, const Value &se, keel::Allocator *mr)
{
    const ValueType vt = A.type();
    if (vt != ValueType::DOUBLE && vt != ValueType::SINGLE && vt != ValueType::LOGICAL &&
        !internal::isStdImageIntClass(vt)) {
        throw Error("imclose: unsupported class", 0, 0, "imclose", "", "numkit:imclose:badtype");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<SEColMajor> ses(scratch.allocator());
    unpackSEList(se, "imclose", ses, scratch);

    const keel::usize H = A.dims().rows();
    const keel::usize W = A.dims().cols();
    const keel::usize D = A.dims().is3D() ? A.dims().pages() : 1u;
    const keel::usize N = A.numel();
    if (N == 0u) return Value::forDims(A.dims(), vt, mr);

    if (ses.size() > 1u) {
        Value cur = A;
        keel::for_each(ses, [&](const SEColMajor &s) {
            Value nh = packLogicalNhood(s.mask, s.rows, s.cols, s.pages, mr);
            cur = imclose(cur, nh, mr);
        });
        return cur;
    }

    const SEColMajor &s = ses[0];
    const keel::VolRef<keel::u8> seVol(s.mask, s.rows, s.cols, s.pages);
    if (A.isLogical()) {
        Value out = Value::forDims(A.dims(), ValueType::LOGICAL, mr);
        keel::discard(stem::image::morph_close_binary_nd(
            keel::VolRef<keel::u8>(keel::ArrayRef<keel::u8>(A.logicalSpan().data(), N), H, W, D),
            seVol,
            keel::MutVolRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalSpanMut().data(), N), H, W, D),
            scratch.allocator()));
        return out;
    }
    if (vt == ValueType::UINT8) {
        Value out = Value::forDims(A.dims(), ValueType::UINT8, mr);
        keel::discard(stem::image::morph_close_nd(
            keel::VolRef<keel::u8>(A.span<keel::u8>(), H, W, D),
            seVol, keel::u8{0},
            keel::MutVolRef<keel::u8>(out.spanMut<keel::u8>(), H, W, D),
            scratch.allocator()));
        return out;
    }
    keel::Array<keel::f64> dstF(N, scratch.allocator());
    keel::discard(stem::image::morph_close_nd(
        keel::VolRef<keel::f64>(coerce::viewDouble(A, scratch), H, W, D),
        seVol, classMinValue(vt),
        keel::MutVolRef<keel::f64>(dstF.as_mut_ref(), H, W, D),
        scratch.allocator()));
    return fromBuffer(A.dims(), dstF.as_ref(), vt, mr);
}

Value imreconstruct(const Value &marker, const Value &mask, const Value &conn, keel::Allocator *mr)
{
    const bool is3d = marker.dims().is3D();
    return imreconstructCore(marker, mask,
                             parseConnNdArg(conn, is3d, 3, "imreconstruct", is3d ? 26 : 8), mr);
}

Value imfill(const Value &BW, const Value &locationsOrHoles, const Value &conn, keel::Allocator *mr)
{
    internal::requireImageClass(BW, "imfill", "BW", 1, internal::ImgClasses::FloatIntLog);
    const bool is3d = BW.dims().is3D();
    keel::i32 c = parseConnNdArg(conn, is3d, 3, "imfill", is3d ? 6 : 4);
    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    const keel::usize D = is3d ? BW.dims().pages() : 1u;
    const keel::usize N = BW.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (locationsOrHoles.isText()) {
        keel::String mode = locationsOrHoles.toString();
        mode.to_ascii_lower_in_place();
        if (mode != "holes")
            throw Error("imfill: mode string must be 'holes'",
                        0, 0, "imfill", "", "numkit:imfill:mode");
        if (BW.type() != ValueType::LOGICAL) {
            if (N == 0u) return Value::forDims(BW.dims(), BW.type(), mr);
            Value J = Value::forDims(BW.dims(), ValueType::DOUBLE, mr);
            if (is3d) {
                keel::discard(stem::image::imfill_holes_3d(
                    keel::VolRef<keel::f64>(coerce::viewDouble(BW, scratch), H, W, D), c,
                    keel::MutVolRef<keel::f64>(J.spanMut<keel::f64>(), H, W, D),
                    scratch.allocator()));
            } else {
                keel::discard(stem::image::imfill_holes(
                    coerce::viewMatDouble(BW, scratch), c,
                    keel::MutMatRef<keel::f64>(J.spanMut<keel::f64>(), H, W),
                    scratch.allocator()));
            }
            return internal::castResultToClass(J, BW.type(), mr);
        }

        Value out = Value::forDims(BW.dims(), ValueType::LOGICAL, mr);
        if (N == 0u) return out;
        if (is3d) {
            keel::discard(stem::image::imfill_holes_3d(
                keel::VolRef<keel::u8>(coerce::viewLogicalBytes(BW, scratch), H, W, D), c,
                keel::MutVolRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalSpanMut().data(), N), H, W, D),
                scratch.allocator()));
        } else {
            keel::discard(stem::image::imfill_holes(
                keel::MatRef<keel::u8>(coerce::viewLogicalBytes(BW, scratch), H, W), c,
                keel::MutMatRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalSpanMut().data(), N), H, W),
                scratch.allocator()));
        }
        return out;
    }

    if (!locationsOrHoles.isNumeric())
        throw Error("imfill: locations must be 'holes' or numeric coordinates/indices",
                    0, 0, "imfill", "", "numkit:imfill:mode");

    Value out = Value::forDims(BW.dims(), ValueType::LOGICAL, mr);
    if (N == 0u) return out;
    const auto locV = coerce::viewDouble(locationsOrHoles, scratch);
    const keel::usize lR = locationsOrHoles.dims().rows();
    const keel::usize lC = locationsOrHoles.dims().cols();
    const keel::usize nd = is3d ? 3u : 2u;
    keel::Array<keel::usize> seeds(scratch.allocator());

    if (lC == nd) {
        keel::Array<keel::usize> idx(lR, 0u, scratch.allocator());
        keel::iota(idx, keel::usize{0});
        seeds.resize(lR);
        keel::transform(idx, [&](keel::usize k) -> keel::usize {
            const keel::f64 rf = locV[k];
            const keel::f64 cf = locV[lR + k];
            const keel::f64 pf = is3d ? locV[2u * lR + k] : 1.0;
            if (!keel::is_finite(rf) || !keel::is_finite(cf) || !keel::is_finite(pf) ||
                rf < 1.0 || rf > keel::as<keel::f64>(H) || keel::floor(rf) != rf ||
                cf < 1.0 || cf > keel::as<keel::f64>(W) || keel::floor(cf) != cf ||
                pf < 1.0 || pf > keel::as<keel::f64>(D) || keel::floor(pf) != pf)
                throw Error("imfill: location subscript out of bounds",
                            0, 0, "imfill", "", "numkit:imfill:badLocations");
            const keel::usize r0 = keel::as<keel::usize>(rf) - 1u;
            const keel::usize c0 = keel::as<keel::usize>(cf) - 1u;
            const keel::usize p0 = keel::as<keel::usize>(pf) - 1u;
            return p0 * (H * W) + c0 * H + r0;
        }, seeds);
    } else if (lC == 1u || lR == 1u) {
        seeds.resize(locV.size());
        keel::transform(locV, [&](keel::f64 lf) -> keel::usize {
            if (!keel::is_finite(lf) || lf < 1.0 || lf > keel::as<keel::f64>(N) || keel::floor(lf) != lf)
                throw Error("imfill: linear seed index out of bounds",
                            0, 0, "imfill", "", "numkit:imfill:badLocations");
            return keel::as<keel::usize>(lf) - 1u;
        }, seeds);
    } else {
        throw Error("imfill: locations must be a linear index vector or P-by-ndims subscript matrix",
                    0, 0, "imfill", "", "numkit:imfill:badLocations");
    }

    keel::discard(stem::image::imfill_seeds(
        keel::VolRef<keel::u8>(coerce::viewLogicalBytes(BW, scratch), H, W, D),
        seeds.as_ref(), c,
        keel::MutVolRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalSpanMut().data(), N), H, W, D),
        scratch.allocator()));
    return out;
}

Value imregionalmax(const Value &I, const Value &conn, keel::Allocator *mr)
{
    const bool is3d = I.dims().is3D();
    return imregionalmaxCore(I, parseConnNdArg(conn, is3d, 2, "imregionalmax", is3d ? 26 : 8), mr);
}

Value imregionalmin(const Value &I, const Value &conn, keel::Allocator *mr)
{
    const bool is3d = I.dims().is3D();
    return imregionalminCore(I, parseConnNdArg(conn, is3d, 2, "imregionalmin", is3d ? 26 : 8), mr);
}

Value imhmax(const Value &I, const Value &h, const Value &conn, keel::Allocator *mr)
{
    return imhmaxCore(I, h.toScalar(), parseConnArg(conn, 3, "imhmax", 8), mr);
}

Value imhmin(const Value &I, const Value &h, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const keel::f64 hVal = h.toScalar();
    const keel::i32 c = opts.empty() ? 8 : parseConnArg(opts[0], 3, "imhmin", 8);
    return imhminCore(I, hVal, c, mr);
}

Value imextendedmax(const Value &I, const Value &h, const Value &conn, keel::Allocator *mr)
{
    const keel::i32 c = parseConnArg(conn, 3, "imextendedmax", 8);
    return imregionalmaxCore(imhmaxCore(I, h.toScalar(), c, mr), c, mr);
}

Value imextendedmin(const Value &I, const Value &h, const Value &conn, keel::Allocator *mr)
{
    const keel::i32 c = parseConnArg(conn, 3, "imextendedmin", 8);
    return imregionalminCore(imhminCore(I, h.toScalar(), c, mr), c, mr);
}

Value imimposemin(const Value &I, const Value &BW, const Value &conn, keel::Allocator *mr)
{
    const keel::i32 c = parseConnArg(conn, 3, "imimposemin", 8);
    internal::requireImageClass(I, "imimposemin", "I", 1, internal::ImgClasses::FloatInt);
    if (BW.dims().rows() != I.dims().rows() || BW.dims().cols() != I.dims().cols())
        throw Error("imimposemin: I and BW must have the same shape",
                    0, 0, "imimposemin", "", "numkit:imimposemin:shape");

    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    const keel::usize N = I.numel();
    if (N == 0u) return Value::matrix(H, W, I.type(), mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const bool isFloat = (I.type() == ValueType::DOUBLE || I.type() == ValueType::SINGLE);
    Value J = Value::matrix(H, W, ValueType::DOUBLE, mr);
    keel::discard(stem::image::imimposemin_2d(
        coerce::viewMatDouble(I, scratch),
        keel::MatRef<keel::u8>(coerce::viewLogicalBytes(BW, scratch), H, W), isFloat, c,
        keel::MutMatRef<keel::f64>(J.spanMut<keel::f64>(), H, W),
        scratch.allocator()));
    return internal::castResultToClass(J, I.type(), mr);
}

Value imclearborder(const Value &I, const Value &conn, keel::Allocator *mr)
{
    const bool is3d = I.dims().is3D();
    return imclearborderCore(I, parseConnNdArg(conn, is3d, 2, "imclearborder", is3d ? 26 : 8), mr);
}

Value imkeepborder(const Value &I, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const bool is3d = I.dims().is3D();
    keel::i32 c = is3d ? 26 : 8;
    keel::u32 borderMask = 0x3Fu;
    keel::usize nvStart = 0u;
    if (!opts.empty() && !opts[0].isText()) {
        c = parseConnNdArg(opts[0], is3d, 2, "imkeepborder", c);
        nvStart = 1u;
    }
    if (opts.size() > nvStart) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        argcheck::ArgParser ap(opts.slice(nvStart), "imkeepborder",
                               keel::as<keel::i32>(2u + nvStart));
        ap.forEachRawNvPair([&](keel::StringRef name, const Value &val) {
            keel::String nlo = keel::String::from(name, scratch.allocator());
            nlo.to_ascii_lower_in_place();
            if (nlo == "borders") {
                borderMask = parseBordersValue(val, is3d);
            } else {
                throw Error(keel::format("imkeepborder: unknown option '{}'", name),
                            0, 0, "imkeepborder", "", "numkit:imkeepborder:unknownNv");
            }
        }, "badNv", "unpaired");
    }
    return imkeepborderCore(I, c, borderMask, mr);
}

Value imtophat(const Value &I, const Value &se, keel::Allocator *mr)
{
    return tophatSubtract(I, imopen(I, se, mr), mr);
}

Value imbothat(const Value &I, const Value &se, keel::Allocator *mr)
{
    return tophatSubtract(imclose(I, se, mr), I, mr);
}

Value mmgradm(const Value &I, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    internal::requireImageClass(I, "mmgradm", "I", 1, internal::ImgClasses::FloatIntLog);
    const Value seDil = (opts.size() >= 1u) ? opts[0] : diamondCross(mr);
    const Value seEro = (opts.size() >= 2u) ? opts[1] : diamondCross(mr);
    const bool dilEmpty = seDil.numel() == 0u;
    const bool eroEmpty = seEro.numel() == 0u;

    Value dilated = dilEmpty ? Value{} : imdilate(I, seDil, Value(), Value(), Value(), mr);
    Value eroded  = eroEmpty ? Value{} : imerode(I, seEro, Value(), Value(), Value(), mr);

    const keel::usize N = I.numel();
    if (N == 0u) return Value::forDims(I.dims(), I.type(), mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (I.type() == ValueType::LOGICAL) {
        Value out = Value::forDims(I.dims(), ValueType::LOGICAL, mr);
        keel::MutArrayRef<keel::u8> od(out.logicalSpanMut().data(), N);
        if (dilEmpty && !eroEmpty) {
            stem::image::logical_not_u8(coerce::viewLogicalBytes(eroded, scratch), od);
        } else if (!dilEmpty && eroEmpty) {
            const auto dRef = coerce::viewLogicalBytes(dilated, scratch);
            keel::copy_n(dRef.data(), keel::min(od.size(), dRef.size()), od.data());
        } else if (!dilEmpty && !eroEmpty) {
            stem::image::logical_and_not_u8(
                coerce::viewLogicalBytes(dilated, scratch), coerce::viewLogicalBytes(eroded, scratch), od);
        }
        return out;
    }

    keel::Array<keel::f64> diff(N, 0.0, scratch.allocator());
    const keel::ArrayRef<keel::f64> dRef = dilEmpty ? keel::ArrayRef<keel::f64>{} : coerce::viewDouble(dilated, scratch);
    const keel::ArrayRef<keel::f64> eRef = eroEmpty ? keel::ArrayRef<keel::f64>{} : coerce::viewDouble(eroded, scratch);
    stem::image::mmgradm_diff_f64(dRef, eRef, diff.as_mut_ref());
    return fromBuffer(I.dims(), diff.as_ref(), I.type(), mr);
}

Value bwpack(const Value &BW, keel::Allocator *mr)
{
    internal::requireImageClass(BW, "bwpack", "BW", 1, internal::ImgClasses::AnyNumericReal);
    if (BW.dims().is3D())
        throw Error("bwpack: BW must be a 2-D image", 0, 0, "bwpack", "", "numkit:bwpack:dim");
    constexpr keel::usize kClassBits = 32u;
    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    const keel::usize outH = (H + kClassBits - 1u) / kClassBits;
    Value out = Value::matrix(outH, W, ValueType::UINT32, mr);
    if (outH == 0u || W == 0u) return out;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::discard(stem::image::bwpack_2d(
        keel::MatRef<keel::u8>(coerce::viewLogicalBytes(BW, scratch), H, W),
        keel::MutMatRef<keel::u32>(out.spanMut<keel::u32>(), outH, W)));
    return out;
}

Value bwunpack(const Value &BWP, const Value &MVal, keel::Allocator *mr)
{
    keel::usize M = (!MVal.isUnset() && !MVal.isEmpty())
        ? keel::as<keel::usize>(argcheck::expectedPositiveInteger(
              argcheck::expectedReal(MVal, 2, "M", "bwunpack"), 2, "M", "bwunpack"))
        : keel::as<keel::usize>(-1);

    internal::requireUint32Packed(BWP, "bwunpack");
    constexpr keel::usize kClassBits = 32u;
    const keel::usize pH = BWP.dims().rows();
    const keel::usize W  = BWP.dims().cols();
    if (M == keel::as<keel::usize>(-1)) M = pH * kClassBits;
    if (M > pH * kClassBits)
        throw Error("bwunpack: M exceeds packed-row capacity", 0, 0, "bwunpack", "", "numkit:bwunpack:M");

    Value out = Value::matrix(M, W, ValueType::LOGICAL, mr);
    if (M == 0u || W == 0u) return out;

    keel::discard(stem::image::bwunpack_2d(
        keel::MatRef<keel::u32>(BWP.span<keel::u32>(), pH, W),
        keel::MutMatRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalSpanMut().data(), M * W), M, W)));
    return out;
}

namespace {

Value bwlookupCore(const Value &BW, const Value &lut, bool allowLogicalOut, keel::Allocator *mr)
{
    const keel::StringRef fn = allowLogicalOut ? "applylut" : "bwlookup";
    internal::requireImageClass(BW, fn, "BW", 1, internal::ImgClasses::AnyNumericReal);
    keel::usize n = 0u;
    const keel::i32 status = stem::image::validate_applylut_length(lut.numel(), n);
    if (status == 1)
        throw Error(keel::format("{}: LUT must be non-empty", fn), 0, 0, fn, "", keel::format("numkit:{}:lutsize", fn));
    if (status == 2)
        throw Error(keel::format("{}: LUT length must be 2^(n*n)", fn), 0, 0, fn, "", keel::format("numkit:{}:lutsize", fn));
    if (status == 3)
        throw Error(keel::format("{}: LUT length not 2^(n*n) for any integer n", fn),
                    0, 0, fn, "", keel::format("numkit:{}:lutshape", fn));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto lutV = coerce::viewDouble(lut, scratch);
    ValueType outType = lut.type();
    if (allowLogicalOut) {
        const bool isBinary = lut.isLogical() ||
            keel::all_of(lutV, [](keel::f64 v) { return v == 0.0 || v == 1.0; });
        if (isBinary) outType = ValueType::LOGICAL;
    }

    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    const keel::usize N = H * W;
    if (N == 0u) return Value::matrix(H, W, outType, mr);

    keel::Array<keel::f64> outF(N, scratch.allocator());
    keel::discard(stem::image::bwlookup_nxn(
        keel::MatRef<keel::u8>(coerce::viewLogicalBytes(BW, scratch), H, W),
        lutV, n,
        keel::MutMatRef<keel::f64>(outF.as_mut_ref(), H, W)));
    return fromBuffer(Dims(H, W), outF.as_ref(), outType, mr);
}

} // anonymous

Value applylut(const Value &BW, const Value &lut, keel::Allocator *mr)
{
    return bwlookupCore(BW, lut, true, mr);
}

Value bwlookup(const Value &BW, const Value &lut, keel::Allocator *mr)
{
    const keel::usize n = lut.numel();
    if (n != 16u && n != 512u)
        throw Error("bwlookup: Expected LUT (argument 2) to have 16 or 512 elements.",
                    0, 0, "bwlookup", "", "numkit:bwlookup:lutsize");
    return bwlookupCore(BW, lut, false, mr);
}

Value makelut(const Value &fun, const Value &nVal, keel::ArrayRef<Value> opts,
              PluginContext *ctx, keel::Allocator *mr)
{
    const keel::i32 n = argcheck::expectedOneOf(
        argcheck::expectedReal(nVal, 2, "n", "makelut"), {2, 3}, 2, "n", "makelut");
    PluginContext::requireContext(ctx, "makelut", mr);

    const keel::i32 nq = n * n;
    const keel::usize N = keel::usize{1} << nq;
    Value lut = Value::matrix(N, 1u, ValueType::DOUBLE, mr);
    keel::f64 *ld = lut.dataMut<keel::f64>();

    Value nh = Value::matrix(keel::as<keel::usize>(n), keel::as<keel::usize>(n),
                             ValueType::LOGICAL, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> ks(N, scratch.allocator());
    keel::iota(ks.as_mut_ref(), keel::usize{0u});
    keel::for_each(ks.as_ref(), [&](keel::usize k) {
        stem::image::makelut_fill_neighborhood(
            k, nq, keel::MutArrayRef<keel::u8>(nh.logicalSpanMut().data(), nh.numel()));
        const auto res = ctx->callFunctionHandleWithExtra(fun, nh, opts, 1u);
        if (res.empty() || res[0].numel() != 1u)
            throw Error("makelut: fun must return a scalar",
                        0, 0, "makelut", "", "numkit:makelut:funScalar");
        ld[k] = res[0].toScalar();
    });
    return lut;
}

Value bwmorph3(const Value &V, const Value &operation, keel::ArrayRef<Value> /*opts*/,
               keel::Allocator *mr)
{
    if (!operation.isText())
        throw Error("bwmorph3: requires (V, operation)",
                    0, 0, "bwmorph3", "", "numkit:bwmorph3:nargin");
    const keel::String op = operation.toString();
    const stem::image::Bwmorph3Op kOp = parseBwmorph3Op(V, op.as_ref());

    const auto &d = V.dims();
    const keel::usize H = d.rows();
    const keel::usize W = d.cols();
    const keel::usize P = d.is3D() ? d.pages() : 1u;
    const keel::usize N = H * W * P;

    Value out = (P > 1u) ? Value::matrix3d(H, W, P, ValueType::LOGICAL, mr)
                         : Value::matrix(H, W, ValueType::LOGICAL, mr);
    if (N == 0u) return out;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::discard(stem::image::bwmorph3_3d(
        keel::VolRef<keel::u8>(coerce::viewLogicalBytes(V, scratch), H, W, P), kOp,
        keel::MutVolRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalSpanMut().data(), N), H, W, P)));
    return out;
}

Value bwhitmiss(const Value &BW, const Value &se1OrInterval, const Value &se2Arg,
                keel::Allocator *mr)
{
    internal::requireImageClass(BW, "bwhitmiss", "BW", 1, internal::ImgClasses::AnyNumericReal);
    Value se1 = se1OrInterval;
    Value se2 = se2Arg;
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (se2.isUnset()) {
        const keel::usize r = se1OrInterval.dims().rows();
        const keel::usize c = se1OrInterval.dims().cols();
        const keel::usize ivN = r * c;
        se1 = Value::matrix(r, c, ValueType::LOGICAL, mr);
        se2 = Value::matrix(r, c, ValueType::LOGICAL, mr);
        if (ivN > 0u) {
            const auto ivd = coerce::viewDouble(se1OrInterval, scratch);
            const keel::f64 posOne = 1.0;
            const keel::f64 negOne = -1.0;
            stem::image::roicolor_values(
                ivd, keel::ArrayRef<keel::f64>(&posOne, 1u),
                keel::MutArrayRef<keel::u8>(se1.logicalSpanMut().data(), ivN));
            stem::image::roicolor_values(
                ivd, keel::ArrayRef<keel::f64>(&negOne, 1u),
                keel::MutArrayRef<keel::u8>(se2.logicalSpanMut().data(), ivN));
        }
    }

    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    Value out = Value::matrix(H, W, ValueType::LOGICAL, mr);
    if (H == 0u || W == 0u) return out;

    Value e1 = imerode(BW, se1, Value(), Value(), Value(), mr);
    Value notBW = Value::matrix(H, W, ValueType::LOGICAL, mr);
    stem::image::logical_not_u8(
        coerce::viewLogicalBytes(BW, scratch), keel::MutArrayRef<keel::u8>(notBW.logicalSpanMut().data(), H * W));
    Value e2 = imerode(notBW, se2, Value(), Value(), Value(), mr);
    stem::image::logical_and_u8(
        coerce::viewLogicalBytes(e1, scratch), coerce::viewLogicalBytes(e2, scratch),
        keel::MutArrayRef<keel::u8>(out.logicalSpanMut().data(), H * W));
    return out;
}

Value bwmorph(const Value &BW, const Value &operation, const Value &nArg, keel::Allocator *mr)
{
    if (!operation.isText())
        throw Error("bwmorph: op must be a string", 0, 0, "bwmorph", "", "numkit:bwmorph:badOp");
    keel::String op = operation.toString();
    op.to_ascii_lower_in_place();
    if (op == "skel") op.assign("skeleton");

    keel::i32 n = 1;
    if (!nArg.isUnset() && !nArg.isEmpty()) {
        const keel::f64 v = nArg.toScalar();
        n = keel::is_inf(v) ? -1 : keel::as<keel::i32>(v);
    }

    const stem::image::BwmorphOp kOp = parseBwmorphOp(BW, op.as_ref());
    const keel::usize R = BW.dims().rows();
    const keel::usize C = BW.dims().cols();
    const keel::usize N = R * C;
    Value out = Value::matrix(R, C, ValueType::LOGICAL, mr);
    if (N == 0u) return out;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::discard(stem::image::bwmorph_2d(
        keel::MatRef<keel::u8>(coerce::viewLogicalBytes(BW, scratch), R, C), kOp, n,
        keel::MutMatRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalSpanMut().data(), N), R, C),
        scratch.allocator()));
    return out;
}

Value bwtraceboundary(const Value &BW, const Value &P, const Value &fstepArg,
                      const Value &connArg, const Value &nArg, const Value &dirArg,
                      keel::Allocator *mr)
{
    if (!fstepArg.isText())
        throw Error("bwtraceboundary: FSTEP must be a string",
                    0, 0, "bwtraceboundary", "", "numkit:bwtraceboundary:fstep");
    keel::String fstep = fstepArg.toString();
    fstep.to_ascii_upper_in_place();

    const keel::i32 conn = parseConnArg(connArg, 4, "bwtraceboundary", 8);
    keel::usize mMax = keel::Limits<keel::usize>::kMax;
    if (!nArg.isUnset() && !nArg.isEmpty()) {
        const keel::f64 v = nArg.toScalar();
        if (!keel::is_inf(v)) {
            if (!(v > 0.0))
                throw Error("bwtraceboundary: N must be positive or Inf",
                            0, 0, "bwtraceboundary", "", "numkit:bwtraceboundary:n");
            mMax = keel::as<keel::usize>(v);
        }
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::String dir = keel::String::from("clockwise", scratch.allocator());
    if (!dirArg.isUnset() && !dirArg.isEmpty()) {
        if (!dirArg.isText())
            throw Error("bwtraceboundary: DIR must be a string",
                        0, 0, "bwtraceboundary", "", "numkit:bwtraceboundary:dirArg");
        dir = dirArg.toString();
        dir.to_ascii_lower_in_place();
    }

    internal::requireImageClass(BW, "bwtraceboundary", "BW", 1, internal::ImgClasses::AnyNumericReal);
    internal::requireRealDoubleArg(P, "bwtraceboundary", "P", 2);
    if (BW.dims().is3D())
        throw Error("bwtraceboundary: BW must be 2-D", 0, 0, "bwtraceboundary", "", "numkit:bwtraceboundary:dim");
    if (conn != 4 && conn != 8)
        throw Error("bwtraceboundary: CONN must be 4 or 8", 0, 0, "bwtraceboundary", "", "numkit:bwtraceboundary:conn");
    if (P.numel() != 2u)
        throw Error("bwtraceboundary: P must be a 2-element vector",
                    0, 0, "bwtraceboundary", "", "numkit:bwtraceboundary:p");
    if (dir != "clockwise" && dir != "counterclockwise")
        throw Error("bwtraceboundary: DIR must be 'clockwise' or 'counterclockwise'",
                    0, 0, "bwtraceboundary", "", "numkit:bwtraceboundary:dir");

    const keel::usize M = BW.dims().rows();
    const keel::usize N = BW.dims().cols();
    const keel::f64 *pd = P.data<keel::f64>();
    const keel::i64 pr = keel::as<keel::i64>(pd[0]) - 1;
    const keel::i64 pc = keel::as<keel::i64>(pd[1]) - 1;
    if (pr < 0 || pc < 0 || keel::as<keel::usize>(pr) >= M || keel::as<keel::usize>(pc) >= N)
        throw Error("bwtraceboundary: P out of bounds",
                    0, 0, "bwtraceboundary", "", "numkit:bwtraceboundary:pbounds");

    const keel::usize k = keel::as<keel::usize>(pc) * M + keel::as<keel::usize>(pr);
    const auto bwU8 = coerce::viewLogicalBytes(BW, scratch);
    if (bwU8[k] == 0u)
        throw Error("bwtraceboundary: P must be a foreground pixel",
                    0, 0, "bwtraceboundary", "", "numkit:bwtraceboundary:pfg");

    const keel::i32 fidx = (conn == 8) ? nameToDir8(fstep.as_ref()) : nameToDir4(fstep.as_ref());
    if (fidx < 0)
        throw Error("bwtraceboundary: invalid FSTEP for given CONN",
                    0, 0, "bwtraceboundary", "", "numkit:bwtraceboundary:fstep");

    auto ptsRes = stem::image::bwtraceboundary_2d(
        keel::MatRef<keel::u8>(bwU8, M, N), pr, pc, fidx, conn, mMax,
        dir == "clockwise", scratch.allocator());
    keel::Array<stem::image::BoundaryPoint> pts = ptsRes.is_ok()
        ? keel::move(*ptsRes)
        : keel::Array<stem::image::BoundaryPoint>(scratch.allocator());

    const keel::usize Q = pts.size();
    Value out = Value::matrix(Q, 2u, ValueType::DOUBLE, mr);
    if (Q > 0u)
        stem::image::unpack_boundary_points_1based(pts.as_ref(), false, out.spanMut<keel::f64>());
    return out;
}

namespace detail {

void registerStrelClass(PluginContext &ctx)
{
    keel::Allocator *clsAlloc = ctx.allocator() ? ctx.allocator() : keel::default_allocator();
    BuiltinClass cls;
    cls.name = keel::String("strel", clsAlloc);
    cls.propNames.push_back(keel::String("Neighborhood", clsAlloc));
    cls.propNames.push_back(keel::String("Dimensionality", clsAlloc));

    cls.construct = [](keel::ArrayRef<Value> args, CallContext &c) -> Value {
        keel::Allocator *a = c.engine ? c.engine->allocator() : keel::default_allocator();
        const Value v0 = (args.size() > 0u) ? args[0] : Value();
        const Value v1 = (args.size() > 1u) ? args[1] : Value();
        const Value v2 = (args.size() > 2u) ? args[2] : Value();
        const Value v3 = (args.size() > 3u) ? args[3] : Value();
        return strel(v0, v1, v2, v3, a);
    };
    cls.propGet = [](const Value &self, keel::StringRef name, Value &out, CallContext &c) -> bool {
        keel::unused(c);
        if (!self.isObject() || !objects::stateConst(self)) return false;
        const auto &props = objects::stateConst(self)->props;
        const auto it = props.find(name);
        if (it == props.end()) return false;
        out = (*it).value;
        return true;
    };
    ctx.registerClass(keel::move(cls));
}

} // namespace detail

} // namespace numkit::image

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
#include "type_gates.hpp"
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <stem/image.h>

namespace numkit::image {

namespace {

inline Value maskImageByLogical(const Value &I, const Value &mask, keel::Allocator *mr)
{
    Value Id = internal::coerceToDoubleImage(I, mr);
    if (Id.numel() > 0u) {
        stem::image::mask_zero_where_false(
            Id.asMutArrayRef<keel::f64>(),
            keel::ArrayRef<keel::u8>(mask.logicalData(), mask.numel()));
    }
    return internal::castResultToClass(Id, I.type(), mr);
}

Value packLogicalCol(keel::ArrayRef<keel::u8> maskCol, keel::usize rows, keel::usize cols,
                     keel::Allocator *mr)
{
    return Value::fromBuffer(Dims(rows, cols), maskCol, ValueType::LOGICAL, mr);
}

Value diamondCross(keel::Allocator *mr)
{
    static constexpr keel::u8 kPat[9] = {0u, 1u, 0u, 1u, 1u, 1u, 0u, 1u, 0u};
    return Value::fromBuffer(Dims(3u, 3u), keel::ArrayRef<keel::u8>(kPat, 9u),
                             ValueType::LOGICAL, mr);
}

void checkStrelArgs(keel::StringRef shape, const Value &arbitraryNhood)
{
    if (shape == "arbitrary" || shape.empty()) {
        if (arbitraryNhood.numel() == 0u)
            throw Error("strel('arbitrary', NHOOD): NHOOD missing",
                        0, 0, "strel", "", "numkit:strel:nargin");
    } else if (shape != "square" && shape != "rectangle" &&
               shape != "diamond" && shape != "disk" && shape != "line") {
        throw Error(keel::format("strel: unknown shape '{}'", shape), 0, 0, "strel", "",
                    "numkit:strel:badshape");
    }
}

struct SEColMajor {
    keel::usize rows = 0u;
    keel::usize cols = 0u;
    keel::ArrayRef<keel::u8> mask;
};

SEColMajor unpackSE(const Value &SE, keel::ArenaTemp &scratch)
{
    const Value *nhood = &SE;
    if (SE.isStruct() && SE.numel() >= 1u) {
        const auto &fields = SE.structArrayElem(0u);
        if (const Value *v = fields.get("Neighborhood")) nhood = v;
    }
    SEColMajor s{};
    s.rows = nhood->dims().rows();
    s.cols = nhood->dims().cols();
    s.mask = nhood->viewLogicalBytes(scratch);
    return s;
}

template <bool IsErode>
Value morphOp(const Value &I, const Value &SE, keel::Allocator *mr)
{
    const ValueType vt = I.type();
    if (vt != ValueType::DOUBLE && vt != ValueType::SINGLE && vt != ValueType::LOGICAL &&
        !internal::isStdImageIntClass(vt)) {
        throw Error("morph: unsupported class", 0, 0, "morph", "", "numkit:morph:badtype");
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const SEColMajor se = unpackSE(SE, scratch);
    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    if (H == 0u || W == 0u) return Value::matrix(H, W, vt, mr);

    const keel::MatRef<keel::u8> seRef(se.mask, se.rows, se.cols);
    if (I.isLogical()) {
        Value out = Value::matrix(H, W, ValueType::LOGICAL, mr);
        const keel::usize n = H * W;
        const keel::MatRef<keel::u8> srcRef(keel::ArrayRef<keel::u8>(I.logicalData(), n), H, W);
        const keel::MutMatRef<keel::u8> dstRef(keel::MutArrayRef<keel::u8>(out.logicalDataMut(), n), H, W);
        if constexpr (IsErode) {
            (void)stem::image::morph_erode_binary(srcRef, seRef, dstRef, scratch.allocator());
        } else {
            (void)stem::image::morph_dilate_binary(srcRef, seRef, dstRef, scratch.allocator());
        }
        return out;
    }

    if (vt == ValueType::UINT8) {
        Value out = Value::matrix(H, W, ValueType::UINT8, mr);
        const keel::MatRef<keel::u8> srcRef(I.asArrayRef<keel::u8>(), H, W);
        const keel::MutMatRef<keel::u8> dstRef(out.asMutArrayRef<keel::u8>(), H, W);
        if constexpr (IsErode) {
            (void)stem::image::morph_erode(srcRef, seRef, dstRef, scratch.allocator());
        } else {
            (void)stem::image::morph_dilate(srcRef, seRef, dstRef, scratch.allocator());
        }
        return out;
    }

    const keel::usize n = H * W;
    keel::Array<keel::f64> dstF(n, scratch.allocator());
    const keel::MatRef<keel::f64> srcRef = I.viewMatDouble(scratch);
    const keel::MutMatRef<keel::f64> dstRef(dstF.as_mut_ref(), H, W);
    if constexpr (IsErode) {
        (void)stem::image::morph_erode(srcRef, seRef, dstRef);
    } else {
        (void)stem::image::morph_dilate(srcRef, seRef, dstRef);
    }
    return Value::fromBuffer(Dims(H, W), dstF.as_ref(), vt, mr);
}

Value tophatSubtract(const Value &lhs, const Value &rhs, keel::Allocator *mr)
{
    const keel::usize N = lhs.numel();
    if (N == 0u) return Value::forDims(lhs.dims(), lhs.type(), mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> diff(N, scratch.allocator());
    stem::image::imarith_binary(
        stem::image::ArithOp::Subtract,
        lhs.viewDouble(scratch), rhs.viewDouble(scratch), diff.as_mut_ref());
    return Value::fromBuffer(lhs.dims(), diff.as_ref(), lhs.type(), mr);
}

Value strelCore(keel::StringRef shape, keel::ArrayRef<keel::f64> params,
                const Value &arbitraryNhood, keel::Allocator *mr)
{
    checkStrelArgs(shape, arbitraryNhood);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value nhood;

    if (shape == "square" || shape == "rectangle" || shape == "diamond" ||
        shape == "disk" || shape == "line") {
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
        } else {
            const keel::f64 len = params.size() >= 1u ? params[0] : 3.0;
            const keel::f64 th  = params.size() >= 2u ? params[1] : 0.0;
            sr = stem::image::strel_line(len, th, scratch.allocator());
        }
        nhood = sr.is_ok()
            ? packLogicalCol(sr->mask.as_ref(), sr->rows, sr->cols, mr)
            : Value::matrix(0u, 0u, ValueType::LOGICAL, mr);
    } else {
        const auto &d = arbitraryNhood.dims();
        nhood = packLogicalCol(arbitraryNhood.viewLogicalBytes(scratch), d.rows(), d.cols(), mr);
    }

    auto se = Value::structArray(1u, 1u, mr);
    auto &el = se.structArrayElem(0u);
    el.put(keel::String::from("Neighborhood"), keel::move(nhood));
    el.put(keel::String::from("Dimensionality"), Value::scalar(2.0, mr));
    return se;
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
    if (mask.dims().rows() != marker.dims().rows() || mask.dims().cols() != marker.dims().cols())
        throw Error("imreconstruct: marker and mask must have the same shape",
                    0, 0, "imreconstruct", "", "numkit:imreconstruct:shape");
    if (conn != 4) conn = 8;

    const keel::usize H = marker.dims().rows();
    const keel::usize W = marker.dims().cols();
    const keel::usize N = marker.numel();
    const ValueType srcT = marker.type();
    if (N == 0u) return Value::matrix(H, W, srcT, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> reconF(N, scratch.allocator());
    (void)stem::image::imreconstruct(
        marker.viewMatDouble(scratch), mask.viewMatDouble(scratch), conn,
        keel::MutMatRef<keel::f64>(reconF.as_mut_ref(), H, W), scratch.allocator());
    return Value::fromBuffer(Dims(H, W), reconF.as_ref(), srcT, mr);
}

Value imregionalmaxCore(const Value &I, keel::i32 conn, keel::Allocator *mr)
{
    internal::requireImageClass(I, "imregionalmax", "I", 1, internal::ImgClasses::AnyNumericReal);
    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    const keel::usize N = I.numel();
    Value out = Value::matrix(H, W, ValueType::LOGICAL, mr);
    if (N == 0u) return out;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    (void)stem::image::imregionalmax_2d(
        I.viewMatDouble(scratch), conn,
        keel::MutMatRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalDataMut(), N), H, W),
        scratch.allocator());
    return out;
}

Value imregionalminCore(const Value &I, keel::i32 conn, keel::Allocator *mr)
{
    internal::requireImageClass(I, "imregionalmin", "I", 1, internal::ImgClasses::AnyNumericReal);
    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    const keel::usize N = I.numel();
    Value out = Value::matrix(H, W, ValueType::LOGICAL, mr);
    if (N == 0u) return out;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    (void)stem::image::imregionalmin_2d(
        I.viewMatDouble(scratch), conn,
        keel::MutMatRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalDataMut(), N), H, W),
        scratch.allocator());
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
    (void)stem::image::imhmax_2d(
        I.viewMatDouble(scratch), h, conn,
        keel::MutMatRef<keel::f64>(J.asMutArrayRef<keel::f64>(), H, W),
        scratch.allocator());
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
    (void)stem::image::imhmin_2d(
        I.viewMatDouble(scratch), h, conn,
        keel::MutMatRef<keel::f64>(J.asMutArrayRef<keel::f64>(), H, W),
        scratch.allocator());
    return internal::castResultToClass(J, I.type(), mr);
}

Value imclearborderCore(const Value &BW, keel::i32 conn, keel::Allocator *mr)
{
    internal::requireImageClass(BW, "imclearborder", "BW", 1, internal::ImgClasses::FloatIntLog);
    if (BW.type() != ValueType::LOGICAL)
        return maskImageByLogical(BW, imclearborderCore(internal::coerceToLogicalImage(BW, mr), conn, mr), mr);
    if (conn != 4) conn = 8;
    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    const keel::usize N = H * W;
    Value out = Value::matrix(H, W, ValueType::LOGICAL, mr);
    if (N == 0u) return out;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    (void)stem::image::imclearborder_binary(
        keel::MatRef<keel::u8>(BW.viewLogicalBytes(scratch), H, W), conn,
        keel::MutMatRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalDataMut(), N), H, W),
        scratch.allocator());
    return out;
}

Value imkeepborderCore(const Value &BW, keel::i32 conn, keel::Allocator *mr)
{
    internal::requireImageClass(BW, "imkeepborder", "BW", 1, internal::ImgClasses::FloatIntLog);
    if (BW.type() != ValueType::LOGICAL)
        return maskImageByLogical(BW, imkeepborderCore(internal::coerceToLogicalImage(BW, mr), conn, mr), mr);
    if (conn != 4) conn = 8;
    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    const keel::usize N = H * W;
    Value out = Value::matrix(H, W, ValueType::LOGICAL, mr);
    if (N == 0u) return out;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    (void)stem::image::imkeepborder_binary(
        keel::MatRef<keel::u8>(BW.viewLogicalBytes(scratch), H, W), conn,
        keel::MutMatRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalDataMut(), N), H, W),
        scratch.allocator());
    return out;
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

} // anonymous

Value strel(const Value &shape, const Value &p1, const Value &p2, const Value &p3,
            keel::Allocator *mr)
{
    if (shape.isUnset()) {
        const keel::f64 dflt = 3.0;
        return strelCore("square", keel::ArrayRef<keel::f64>(&dflt, 1u), Value(), mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::String shapeStr = shape.isText() ? shape.toString() : keel::String::from("square", scratch.allocator());
    keel::Array<keel::f64> params(scratch.allocator());
    Value arbitrary;

    auto consume = [&](const Value &a) {
        if (a.isUnset() || a.isText()) return;
        if (shapeStr == "arbitrary") {
            arbitrary = a;
            return;
        }
        keel::for_each(a.viewDouble(scratch), [&](keel::f64 v) { params.push_back(v); });
    };
    consume(p1);
    consume(p2);
    consume(p3);

    return strelCore(shapeStr.as_ref(), params.as_ref(), arbitrary, mr);
}

Value imerode(const Value &A, const Value &se, const Value & /*opt1*/,
              const Value & /*opt2*/, const Value & /*opt3*/, keel::Allocator *mr)
{
    return morphOp<true>(A, se, mr);
}

Value imdilate(const Value &A, const Value &se, const Value & /*opt1*/,
               const Value & /*opt2*/, const Value & /*opt3*/, keel::Allocator *mr)
{
    return morphOp<false>(A, se, mr);
}

Value imopen(const Value &A, const Value &se, keel::Allocator *mr)
{
    return imdilate(imerode(A, se, Value(), Value(), Value(), mr), se,
                    Value(), Value(), Value(), mr);
}

Value imclose(const Value &A, const Value &se, keel::Allocator *mr)
{
    return imerode(imdilate(A, se, Value(), Value(), Value(), mr), se,
                   Value(), Value(), Value(), mr);
}

Value imreconstruct(const Value &marker, const Value &mask, const Value &conn, keel::Allocator *mr)
{
    return imreconstructCore(marker, mask, parseConnArg(conn, 3, "imreconstruct", 8), mr);
}

Value imfill(const Value &BW, const Value &locationsOrHoles, const Value &conn, keel::Allocator *mr)
{
    if (!locationsOrHoles.isText())
        throw Error("imfill: only the 'holes' mode is implemented",
                    0, 0, "imfill", "", "numkit:imfill:mode");
    const keel::String mode = locationsOrHoles.toString();
    if (mode != "holes" && mode != "Holes" && mode != "HOLES")
        throw Error("imfill: only 'holes' mode is implemented (seed-list mode not yet supported)",
                    0, 0, "imfill", "", "numkit:imfill:mode");

    keel::i32 c = parseConnArg(conn, 3, "imfill", 4);
    internal::requireImageClass(BW, "imfill", "BW", 1, internal::ImgClasses::FloatIntLog);
    if (c != 4) c = 8;

    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    const keel::usize N = H * W;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (BW.type() != ValueType::LOGICAL) {
        if (N == 0u) return Value::matrix(H, W, BW.type(), mr);
        Value J = Value::matrix(H, W, ValueType::DOUBLE, mr);
        (void)stem::image::imfill_holes(
            BW.viewMatDouble(scratch), c,
            keel::MutMatRef<keel::f64>(J.asMutArrayRef<keel::f64>(), H, W),
            scratch.allocator());
        return internal::castResultToClass(J, BW.type(), mr);
    }

    Value out = Value::matrix(H, W, ValueType::LOGICAL, mr);
    if (N == 0u) return out;
    (void)stem::image::imfill_holes(
        keel::MatRef<keel::u8>(BW.viewLogicalBytes(scratch), H, W), c,
        keel::MutMatRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalDataMut(), N), H, W),
        scratch.allocator());
    return out;
}

Value imregionalmax(const Value &I, const Value &conn, keel::Allocator *mr)
{
    return imregionalmaxCore(I, parseConnArg(conn, 2, "imregionalmax", 8), mr);
}

Value imregionalmin(const Value &I, const Value &conn, keel::Allocator *mr)
{
    return imregionalminCore(I, parseConnArg(conn, 2, "imregionalmin", 8), mr);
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
    (void)stem::image::imimposemin_2d(
        I.viewMatDouble(scratch),
        keel::MatRef<keel::u8>(BW.viewLogicalBytes(scratch), H, W), isFloat, c,
        keel::MutMatRef<keel::f64>(J.asMutArrayRef<keel::f64>(), H, W),
        scratch.allocator());
    return internal::castResultToClass(J, I.type(), mr);
}

Value imclearborder(const Value &I, const Value &conn, keel::Allocator *mr)
{
    return imclearborderCore(I, parseConnArg(conn, 2, "imclearborder", 8), mr);
}

Value imkeepborder(const Value &I, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const keel::i32 c = opts.empty() ? 8 : parseConnArg(opts[0], 2, "imkeepborder", 8);
    return imkeepborderCore(I, c, mr);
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
        keel::MutArrayRef<keel::u8> od(out.logicalDataMut(), N);
        if (dilEmpty && !eroEmpty) {
            stem::image::logical_not_u8(eroded.viewLogicalBytes(scratch), od);
        } else if (!dilEmpty && eroEmpty) {
            const auto dRef = dilated.viewLogicalBytes(scratch);
            keel::copy_n(dRef.data(), keel::min(od.size(), dRef.size()), od.data());
        } else if (!dilEmpty && !eroEmpty) {
            stem::image::logical_and_not_u8(
                dilated.viewLogicalBytes(scratch), eroded.viewLogicalBytes(scratch), od);
        }
        return out;
    }

    keel::Array<keel::f64> diff(N, 0.0, scratch.allocator());
    const keel::ArrayRef<keel::f64> dRef = dilEmpty ? keel::ArrayRef<keel::f64>{} : dilated.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> eRef = eroEmpty ? keel::ArrayRef<keel::f64>{} : eroded.viewDouble(scratch);
    stem::image::mmgradm_diff_f64(dRef, eRef, diff.as_mut_ref());
    return Value::fromBuffer(I.dims(), diff.as_ref(), I.type(), mr);
}

Value bwpack(const Value &BW, keel::Allocator *mr)
{
    internal::requireImageClass(BW, "bwpack", "BW", 1, internal::ImgClasses::AnyNumericReal);
    constexpr keel::usize kClassBits = 32u;
    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    const keel::usize outH = (H + kClassBits - 1u) / kClassBits;
    Value out = Value::matrix(outH, W, ValueType::UINT32, mr);
    if (outH == 0u || W == 0u) return out;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    (void)stem::image::bwpack_2d(
        keel::MatRef<keel::u8>(BW.viewLogicalBytes(scratch), H, W),
        keel::MutMatRef<keel::u32>(out.asMutArrayRef<keel::u32>(), outH, W));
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

    (void)stem::image::bwunpack_2d(
        keel::MatRef<keel::u32>(BWP.asArrayRef<keel::u32>(), pH, W),
        keel::MutMatRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalDataMut(), M * W), M, W));
    return out;
}

Value applylut(const Value &BW, const Value &lut, keel::Allocator *mr)
{
    internal::requireImageClass(BW, "applylut", "BW", 1, internal::ImgClasses::AnyNumericReal);
    keel::usize n = 0u;
    const keel::i32 status = stem::image::validate_applylut_length(lut.numel(), n);
    if (status == 1)
        throw Error("applylut: LUT must be non-empty", 0, 0, "applylut", "", "numkit:applylut:lutsize");
    if (status == 2)
        throw Error("applylut: LUT length must be 2^(n*n)", 0, 0, "applylut", "", "numkit:applylut:lutsize");
    if (status == 3)
        throw Error("applylut: LUT length not 2^(n*n) for any integer n",
                    0, 0, "applylut", "", "numkit:applylut:lutshape");

    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    const keel::usize N = H * W;
    if (N == 0u) return Value::matrix(H, W, lut.type(), mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> outF(N, scratch.allocator());
    (void)stem::image::bwlookup_nxn(
        keel::MatRef<keel::u8>(BW.viewLogicalBytes(scratch), H, W),
        lut.viewDouble(scratch), n,
        keel::MutMatRef<keel::f64>(outF.as_mut_ref(), H, W));
    return Value::fromBuffer(Dims(H, W), outF.as_ref(), lut.type(), mr);
}

Value bwlookup(const Value &BW, const Value &lut, keel::Allocator *mr)
{
    const keel::usize n = lut.numel();
    if (n != 16u && n != 512u)
        throw Error("bwlookup: Expected LUT (argument 2) to have 16 or 512 elements.",
                    0, 0, "bwlookup", "", "numkit:bwlookup:lutsize");
    return applylut(BW, lut, mr);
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
    keel::f64 *ld = lut.doubleDataMut();

    Value nh = Value::matrix(keel::as<keel::usize>(n), keel::as<keel::usize>(n),
                             ValueType::LOGICAL, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> ks(N, scratch.allocator());
    keel::iota(ks.as_mut_ref(), keel::usize{0u});
    keel::for_each(ks.as_ref(), [&](keel::usize k) {
        stem::image::makelut_fill_neighborhood(
            k, nq, keel::MutArrayRef<keel::u8>(nh.logicalDataMut(), nh.numel()));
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
    (void)stem::image::bwmorph3_3d(
        keel::VolRef<keel::u8>(V.viewLogicalBytes(scratch), H, W, P), kOp,
        keel::MutVolRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalDataMut(), N), H, W, P));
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
            const auto ivd = se1OrInterval.viewDouble(scratch);
            const keel::f64 posOne = 1.0;
            const keel::f64 negOne = -1.0;
            stem::image::roicolor_values(
                ivd, keel::ArrayRef<keel::f64>(&posOne, 1u),
                keel::MutArrayRef<keel::u8>(se1.logicalDataMut(), ivN));
            stem::image::roicolor_values(
                ivd, keel::ArrayRef<keel::f64>(&negOne, 1u),
                keel::MutArrayRef<keel::u8>(se2.logicalDataMut(), ivN));
        }
    }

    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    Value out = Value::matrix(H, W, ValueType::LOGICAL, mr);
    if (H == 0u || W == 0u) return out;

    Value e1 = imerode(BW, se1, Value(), Value(), Value(), mr);
    Value notBW = Value::matrix(H, W, ValueType::LOGICAL, mr);
    stem::image::logical_not_u8(
        BW.viewLogicalBytes(scratch), keel::MutArrayRef<keel::u8>(notBW.logicalDataMut(), H * W));
    Value e2 = imerode(notBW, se2, Value(), Value(), Value(), mr);
    stem::image::logical_and_u8(
        e1.viewLogicalBytes(scratch), e2.viewLogicalBytes(scratch),
        keel::MutArrayRef<keel::u8>(out.logicalDataMut(), H * W));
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
    (void)stem::image::bwmorph_2d(
        keel::MatRef<keel::u8>(BW.viewLogicalBytes(scratch), R, C), kOp, n,
        keel::MutMatRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalDataMut(), N), R, C),
        scratch.allocator());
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
    const keel::f64 *pd = P.doubleData();
    const keel::i64 pr = keel::as<keel::i64>(pd[0]) - 1;
    const keel::i64 pc = keel::as<keel::i64>(pd[1]) - 1;
    if (pr < 0 || pc < 0 || keel::as<keel::usize>(pr) >= M || keel::as<keel::usize>(pc) >= N)
        throw Error("bwtraceboundary: P out of bounds",
                    0, 0, "bwtraceboundary", "", "numkit:bwtraceboundary:pbounds");

    const keel::usize k = keel::as<keel::usize>(pc) * M + keel::as<keel::usize>(pr);
    const auto bwU8 = BW.viewLogicalBytes(scratch);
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
        stem::image::unpack_boundary_points_1based(pts.as_ref(), false, out.asMutArrayRef<keel::f64>());
    return out;
}

} // namespace numkit::image

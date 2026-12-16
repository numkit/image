// modules/image/src/segment/segment.cpp
//
// Thin Value/argcheck wrappers delegating image segmentation and similarity metrics
// to stem::image.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/static_array.h>
#include <numkit/image.hpp>
#include "type_gates.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/coercions.hpp>
#include <stem/image.h>
#include "image_internal.hpp"

namespace numkit::image {

namespace {

void requireSameShape(const Value &A, const Value &B, keel::StringRef fn)
{
    if (A.numel() != B.numel() || A.dims().rows() != B.dims().rows()
        || A.dims().cols() != B.dims().cols())
        throw Error(keel::format("{}: inputs must have the same shape", fn),
                    0, 0, fn, "", "numkit:image:segment:shape");
}

stem::image::GeodesicMetric parseGeodesicMetric(keel::StringRef method, keel::StringRef fn)
{
    if (method == "cityblock")       return stem::image::GeodesicMetric::Cityblock;
    if (method == "chessboard")      return stem::image::GeodesicMetric::Chessboard;
    if (method == "quasi-euclidean") return stem::image::GeodesicMetric::QuasiEuclidean;
    throw Error(keel::format("{}: METHOD must be 'cityblock', 'chessboard', or 'quasi-euclidean'",
                             fn),
                0, 0, fn, "", keel::format("numkit:{}:method", fn));
}

Value buildSeedVec(const Value &img, const Value &arg2, const Value &arg3, const Value &arg4,
                   keel::String &methodOut, keel::StringRef fn, keel::StringRef arg2Name,
                   keel::ArenaTemp &scratch, keel::Allocator *mr)
{
    methodOut = keel::String::from("chessboard", scratch.allocator());
    keel::usize nPos = 2u;
    if (!arg4.isUnset()) {
        if (arg4.isText()) {
            methodOut = arg4.toString();
            methodOut.to_ascii_lower_in_place();
            nPos = 3u;
        } else {
            throw Error(keel::format("{}: too many positional arguments", fn),
                        0, 0, fn, "", keel::format("numkit:{}:nargin", fn));
        }
    } else if (!arg3.isUnset()) {
        if (arg3.isText()) {
            methodOut = arg3.toString();
            methodOut.to_ascii_lower_in_place();
            nPos = 2u;
        } else {
            nPos = 3u;
        }
    }

    if (!arg2.isEmpty() && arg2.type() != ValueType::LOGICAL)
        internal::requireRealDoubleArg(arg2, fn, arg2Name, 2);

    const keel::usize H = img.dims().rows();
    const keel::usize W = img.dims().cols();
    if (nPos == 2u) {
        if (arg2.isLogical()) {
            if (arg2.numel() != H * W)
                throw Error(keel::format("{}: MASK must be the same size as input", fn),
                            0, 0, fn, "", keel::format("numkit:{}:maskSize", fn));
            keel::Array<keel::f64> idx(scratch.allocator());
            stem::image::nonzero_indices_1based(coerce::viewLogicalBytes(arg2, scratch), idx);
            return fromBuffer(Dims{idx.size(), 1u}, idx.as_ref(), ValueType::DOUBLE, mr);
        }
        return fromBuffer(Dims{arg2.numel(), 1u}, coerce::viewDouble(arg2, scratch),
                                 ValueType::DOUBLE, mr);
    }

    const Value &C = arg2;
    const Value &R = arg3;
    if (C.numel() != R.numel())
        throw Error(keel::format("{}: C and R must have equal length", fn),
                    0, 0, fn, "", keel::format("numkit:{}:cr", fn));

    keel::Array<keel::f64> idx(C.numel(), 0.0, scratch.allocator());
    if (!stem::image::coords_2d_to_linear_1based_checked(
            coerce::viewDouble(C, scratch), coerce::viewDouble(R, scratch), H, W, idx.as_mut_ref())) {
        throw Error(keel::format("{}: (C, R) out of bounds", fn),
                    0, 0, fn, "", keel::format("numkit:{}:crBounds", fn));
    }
    return fromBuffer(Dims{idx.size(), 1u}, idx.as_ref(), ValueType::DOUBLE, mr);
}

Value graydiffweightCore(const Value &I, keel::f64 refGrayVal,
                         keel::f64 rolloffFactor, keel::f64 cutoff, keel::Allocator *mr)
{
    if (!(rolloffFactor > 0.0))
        throw Error("graydiffweight: RolloffFactor must be positive",
                    0, 0, "graydiffweight", "", "numkit:graydiffweight:rolloff");
    if (!(cutoff >= 0.0))
        throw Error("graydiffweight: GrayDifferenceCutoff must be non-negative",
                    0, 0, "graydiffweight", "", "numkit:graydiffweight:cutoff");

    const ValueType outT = (I.type() == ValueType::SINGLE) ? ValueType::SINGLE : ValueType::DOUBLE;
    const auto &d = I.dims();
    const keel::usize N = I.numel();
    if (N == 0u) return Value::forDims(d, outT, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> wbuf(N, 0.0, scratch.allocator());
    keel::discard(stem::image::graydiffweight(coerce::viewDouble(I, scratch), refGrayVal, rolloffFactor, cutoff,
                                      wbuf.as_mut_ref()));
    return fromBuffer(d, wbuf.as_ref(), outT, mr);
}

Value gradientweightCore(const Value &I, keel::f64 sigmaX, keel::f64 sigmaY, keel::f64 sigmaZ,
                         keel::f64 rolloffFactor, keel::f64 weightCutoff, keel::Allocator *mr)
{
    internal::requireImageClass(I, "gradientweight", "I", 1, internal::ImgClasses::FloatIntNoLog);
    if (!(sigmaX > 0.0) || !keel::is_finite(sigmaX)
        || !(sigmaY > 0.0) || !keel::is_finite(sigmaY)
        || !(sigmaZ > 0.0) || !keel::is_finite(sigmaZ))
        throw Error("gradientweight: sigma must be positive and finite",
                    0, 0, "gradientweight", "", "numkit:gradientweight:sigma");
    if (!(rolloffFactor > 0.0) || !keel::is_finite(rolloffFactor))
        throw Error("gradientweight: RolloffFactor must be positive and finite",
                    0, 0, "gradientweight", "", "numkit:gradientweight:rolloff");
    if (!(weightCutoff >= 1e-3 && weightCutoff <= 1.0))
        throw Error("gradientweight: WeightCutoff must be in [1e-3, 1]",
                    0, 0, "gradientweight", "", "numkit:gradientweight:cutoff");

    const ValueType outT = (I.type() == ValueType::SINGLE) ? ValueType::SINGLE : ValueType::DOUBLE;
    const bool is3d = I.dims().is3D();
    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    const keel::usize D = is3d ? I.dims().pages() : 1u;
    const keel::usize N = I.numel();
    if (N == 0u) return Value::forDims(I.dims(), outT, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> wbuf(N, 0.0, scratch.allocator());
    if (is3d) {
        keel::discard(stem::image::gradientweight_3d(
            keel::VolRef<keel::f64>(coerce::viewDouble(I, scratch), H, W, D),
            sigmaX, sigmaY, sigmaZ, rolloffFactor, weightCutoff,
            keel::MutVolRef<keel::f64>(wbuf.as_mut_ref(), H, W, D), scratch.allocator()));
    } else {
        keel::discard(stem::image::gradientweight_2d(
            coerce::viewMatDouble(I, scratch), sigmaX, sigmaY,
            rolloffFactor, weightCutoff, keel::MutMatRef<keel::f64>(wbuf.as_mut_ref(), H, W),
            scratch.allocator()));
    }
    return fromBuffer(I.dims(), wbuf.as_ref(), outT, mr);
}

Value regionfillCore(const Value &I, const Value &mask, keel::Allocator *mr)
{
    internal::requireImageClass(I, "regionfill", "I", 1, internal::ImgClasses::FloatInt);
    if (I.dims().is3D())
        throw Error("regionfill: I must be 2-D", 0, 0, "regionfill", "", "numkit:regionfill:mustBe2D");
    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    if (H < 3u || W < 3u)
        throw Error("regionfill: I must be at least 3x3",
                    0, 0, "regionfill", "", "numkit:regionfill:mustBeLargerThan2by2");
    if (mask.dims().rows() != H || mask.dims().cols() != W || mask.dims().is3D())
        throw Error("regionfill: MASK must be 2-D and the same size as I",
                    0, 0, "regionfill", "", "numkit:regionfill:mustBeSameSizeAsI");

    const keel::usize N = H * W;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!mask.isLogical() && !stem::image::all_non_nan(coerce::viewDouble(mask, scratch)))
        throw Error("regionfill: MASK cannot contain NaN",
                    0, 0, "regionfill", "", "numkit:regionfill:maskNaN");
    const auto M = coerce::viewLogicalBytes(mask, scratch);
    const auto idata = coerce::viewDouble(I, scratch);
    keel::Array<keel::f64> jout(N, 0.0, scratch.allocator());
    keel::discard(stem::image::regionfill_2d(
        keel::MatRef<keel::f64>(idata, H, W),
        keel::MatRef<keel::u8>(M, H, W),
        keel::MutMatRef<keel::f64>(jout.as_mut_ref(), H, W), scratch.allocator()));
    return fromBuffer(Dims{H, W}, jout.as_ref(), I.type(), mr);
}

Value poly2maskCore(const Value &X, const Value &Y, keel::usize M, keel::usize N, keel::Allocator *mr)
{
    if (X.numel() != Y.numel())
        throw Error("poly2mask: X and Y must have the same length",
                    0, 0, "poly2mask", "", "numkit:poly2mask:vectorSizeMismatch");
    Value BW = Value::matrix(M, N, ValueType::LOGICAL, mr);
    if (X.numel() == 0u || M == 0u || N == 0u) return BW;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto vx = coerce::toDoubleArray(X, scratch.allocator());
    auto vy = coerce::toDoubleArray(Y, scratch.allocator());
    stem::image::add_scalar(vx.as_mut_ref(), -1.0);
    stem::image::add_scalar(vy.as_mut_ref(), -1.0);
    keel::discard(stem::image::poly2mask_2d(
        vx.as_ref(), vy.as_ref(),
        keel::MutMatRef<keel::u8>(keel::MutArrayRef<keel::u8>(BW.logicalSpanMut().data(), M * N), M, N),
        scratch.allocator()));
    return BW;
}

Value roipolyCore(keel::f64 xdataLo, keel::f64 xdataHi,
                  keel::f64 ydataLo, keel::f64 ydataHi,
                  keel::usize M, keel::usize N,
                  const Value &xi, const Value &yi, keel::Allocator *mr)
{
    if (xi.numel() != yi.numel())
        throw Error("roipoly: xi and yi must have the same length",
                    0, 0, "roipoly", "", "numkit:roipoly:xiyiMustBeSameLength");
    const keel::usize n0 = xi.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xc = coerce::toDoubleArray(xi, scratch.allocator());
    auto yc = coerce::toDoubleArray(yi, scratch.allocator());
    if (n0 > 0u && (xc.front() != xc.back() || yc.front() != yc.back())) {
        xc.push_back(xc.front());
        yc.push_back(yc.front());
    }
    const keel::f64 xExtBuf[2] = {xdataLo, xdataHi};
    const keel::f64 yExtBuf[2] = {ydataLo, ydataHi};
    Value xExt = fromBuffer(Dims{1u, 2u}, keel::ArrayRef<keel::f64>(xExtBuf, 2u),
                                   ValueType::DOUBLE, scratch.allocator());
    Value yExt = fromBuffer(Dims{1u, 2u}, keel::ArrayRef<keel::f64>(yExtBuf, 2u),
                                   ValueType::DOUBLE, scratch.allocator());
    Value xClosed = fromBuffer(Dims{xc.size(), 1u}, xc.as_ref(),
                                      ValueType::DOUBLE, scratch.allocator());
    Value yClosed = fromBuffer(Dims{yc.size(), 1u}, yc.as_ref(),
                                      ValueType::DOUBLE, scratch.allocator());
    Value roix = detail::axes2pix(keel::as<keel::f64>(N), xExt, xClosed, scratch.allocator());
    Value roiy = detail::axes2pix(keel::as<keel::f64>(M), yExt, yClosed, scratch.allocator());
    return poly2maskCore(roix, roiy, M, N, mr);
}

} // anonymous

Value dice(const Value &BW1, const Value &BW2, keel::ArrayRef<Value> /*opts*/, keel::Allocator *mr)
{
    requireSameShape(BW1, BW2, "dice");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!BW1.isLogical() && !BW2.isLogical()) {
        internal::requireImageClass(BW1, "dice", "L1", 1, internal::ImgClasses::AnyNumericReal);
        internal::requireImageClass(BW2, "dice", "L2", 2, internal::ImgClasses::AnyNumericReal);
        if (BW1.numel() == 0u) return Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
        const auto res = stem::image::dice_multilabel(
            coerce::viewDouble(BW1, scratch), coerce::viewDouble(BW2, scratch), scratch.allocator());
        if (!res.is_ok()) return Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
        return fromBuffer(Dims(res->size(), 1u), res->as_ref(), ValueType::DOUBLE, mr);
    }
    const auto res = stem::image::dice_coeff(coerce::viewLogicalBytes(BW1, scratch),
                                             coerce::viewLogicalBytes(BW2, scratch));
    return Value::scalar(res.value_or(keel::kNaN), mr);
}

Value jaccard(const Value &BW1, const Value &BW2, keel::ArrayRef<Value> /*opts*/, keel::Allocator *mr)
{
    requireSameShape(BW1, BW2, "jaccard");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!BW1.isLogical() && !BW2.isLogical()) {
        internal::requireImageClass(BW1, "jaccard", "L1", 1, internal::ImgClasses::AnyNumericReal);
        internal::requireImageClass(BW2, "jaccard", "L2", 2, internal::ImgClasses::AnyNumericReal);
        if (BW1.numel() == 0u) return Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
        const auto res = stem::image::jaccard_multilabel(
            coerce::viewDouble(BW1, scratch), coerce::viewDouble(BW2, scratch), scratch.allocator());
        if (!res.is_ok()) return Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
        return fromBuffer(Dims(res->size(), 1u), res->as_ref(), ValueType::DOUBLE, mr);
    }
    const auto res = stem::image::jaccard_index(coerce::viewLogicalBytes(BW1, scratch),
                                                coerce::viewLogicalBytes(BW2, scratch));
    return Value::scalar(res.value_or(keel::kNaN), mr);
}

Value boundarymask(const Value &L, const Value &connArg, keel::Allocator *mr)
{
    const keel::i32 conn = (!connArg.isUnset() && !connArg.isEmpty())
        ? argcheck::expectedOneOf(
              argcheck::expectedReal(connArg, 2, "conn", "boundarymask"),
              {4, 8}, 2, "conn", "boundarymask")
        : 8;

    internal::requireImageClass(L, "boundarymask", "L", 1, internal::ImgClasses::AnyNumericReal);
    const keel::usize H = L.dims().rows();
    const keel::usize W = L.dims().cols();
    Value out = Value::matrix(H, W, ValueType::LOGICAL, mr);
    if (H == 0u || W == 0u) return out;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> labs(H * W, scratch.allocator());
    stem::image::round_to_i32(coerce::viewDouble(L, scratch), labs.as_mut_ref());
    keel::discard(stem::image::boundarymask_2d(
        keel::MatRef<keel::i32>(labs.as_ref(), H, W), conn,
        keel::MutMatRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalSpanMut().data(), H * W), H, W)));
    return out;
}

Value label2idx(const Value &L, keel::ArrayRef<Value> /*opts*/, keel::Allocator *mr)
{
    if (L.isLogical())
        throw Error("label2idx: L must be a numeric label matrix, not logical",
                    0, 0, "label2idx", "", "numkit:label2idx:inputType");
    internal::requireImageClass(L, "label2idx", "L", 1, internal::ImgClasses::AnyNumericReal);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> indices(scratch.allocator());
    keel::Array<keel::usize> offsets(scratch.allocator());
    const keel::usize maxLab = stem::image::label2idx_csr(
        coerce::viewDouble(L, scratch), indices, offsets, scratch.allocator());
    Value cell = cells::create(1u, maxLab, mr);
    if (maxLab == 0u) return cell;

    keel::usize k = 0u;
    keel::for_each(cells::itemsMut(cell).as_mut_ref(), [&](Value &slot) {
        const keel::usize beg = offsets[k];
        const keel::usize cnt = offsets[k + 1u] - beg;
        slot = fromBuffer(Dims{cnt, 1u}, indices.as_ref().slice(beg, cnt),
                                 ValueType::DOUBLE, mr);
        ++k;
    });
    return cell;
}

Value grayconnected(const Value &I, const Value &rowArg, const Value &colArg,
                    keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const keel::i32 row = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(rowArg, 2, "row", "grayconnected"), 2, "row", "grayconnected");
    const keel::i32 col = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(colArg, 3, "col", "grayconnected"), 3, "col", "grayconnected");
    const keel::f64 tolIn = (!opts.empty() && !opts[0].isEmpty()) ? opts[0].toScalar() : -1.0;

    internal::requireImageClass(I, "grayconnected", "I", 1, internal::ImgClasses::FloatIntNoLog);
    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    Value out = Value::matrix(H, W, ValueType::LOGICAL, mr);
    if (H == 0u || W == 0u) return out;

    const keel::i32 r0 = row - 1;
    const keel::i32 c0 = col - 1;
    if (r0 < 0 || r0 >= keel::as<keel::i32>(H) || c0 < 0 || c0 >= keel::as<keel::i32>(W))
        throw Error("grayconnected: seed out of bounds",
                    0, 0, "grayconnected", "", "numkit:grayconnected:seed");

    keel::f64 tol = tolIn;
    if (tol < 0.0) {
        const keel::usize bw = intBitWidth(I.type());
        if (bw == 8u)       tol = 32.0;
        else if (bw == 16u) tol = 32.0 * 256.0;
        else                tol = 0.125;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::discard(stem::image::grayconnected_2d(
        coerce::viewMatDouble(I, scratch), r0, c0, tol,
        keel::MutMatRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalSpanMut().data(), H * W), H, W),
        mr));
    return out;
}

Value graydiffweight(const Value &I, const Value &refOrMaskOrC,
                     keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 8u, "graydiffweight");
    const auto &d = I.dims();
    const keel::usize N = I.numel();
    const keel::usize H = d.rows();
    const keel::usize W = d.cols();
    const keel::usize P = d.is3D() ? d.pages() : 1u;

    keel::f64 refGrayVal = 0.0;
    keel::usize nvStart = 0u;
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    const bool a1Str = refOrMaskOrC.isText();
    if (!a1Str && refOrMaskOrC.isLogical()) {
        if (refOrMaskOrC.numel() != N)
            throw Error("graydiffweight: MASK must match I in shape",
                        0, 0, "graydiffweight", "", "numkit:graydiffweight:mask");
        const auto maskBytes = coerce::viewLogicalBytes(refOrMaskOrC, scratch);
        if (stem::image::count_nonzero_u8(maskBytes) == 0u)
            throw Error("graydiffweight: MASK must contain at least one true",
                        0, 0, "graydiffweight", "", "numkit:graydiffweight:emptyMask");
        refGrayVal = stem::image::masked_mean_f64(coerce::viewDouble(I, scratch), maskBytes);
        nvStart = 0u;
    } else if (!a1Str && refOrMaskOrC.numel() == 1u && (opts.empty() || opts[0].isText())) {
        refGrayVal = refOrMaskOrC.toScalar();
        nvStart = 0u;
    } else if (!a1Str && !opts.empty() && !opts[0].isText()) {
        const Value &C = refOrMaskOrC;
        const Value &R = opts[0];
        const bool hasP = (opts.size() >= 2u && !opts[1].isText());
        const Value *Pi = hasP ? &opts[1] : nullptr;
        if (C.numel() != R.numel() || (Pi && Pi->numel() != C.numel()))
            throw Error("graydiffweight: C, R [, P] must have equal length",
                        0, 0, "graydiffweight", "", "numkit:graydiffweight:crp");
        const auto iv = coerce::viewDouble(I, scratch);
        const bool ok = stem::image::coords_3d_mean_1based_checked(
            keel::VolRef<keel::f64>(iv, H, W, P),
            coerce::viewDouble(C, scratch), coerce::viewDouble(R, scratch),
            Pi ? coerce::viewDouble(*Pi, scratch) : keel::ArrayRef<keel::f64>{},
            refGrayVal);
        if (!ok)
            throw Error("graydiffweight: (C, R [, P]) index out of range",
                        0, 0, "graydiffweight", "", "numkit:graydiffweight:idx");
        nvStart = hasP ? 2u : 1u;
    } else {
        throw Error("graydiffweight: 2nd argument must be a numeric "
                    "scalar, a logical MASK, or numeric C [, R [, P]]",
                    0, 0, "graydiffweight", "", "numkit:graydiffweight:arg2");
    }

    keel::f64 rolloff = 0.5;
    keel::f64 cutoff  = keel::Limits<keel::f64>::infinity();
    if (opts.size() > nvStart) {
        argcheck::ArgParser ap(opts.slice(nvStart), "graydiffweight",
                               keel::as<keel::i32>(3u + nvStart));
        ap.forEachRawNvPair([&](keel::StringRef name, const Value &val) {
            keel::String nlo = keel::String::from(name, scratch.allocator());
            nlo.to_ascii_lower_in_place();
            if (nlo.starts_with("roll"))
                rolloff = val.toScalar();
            else if (nlo.starts_with("gray"))
                cutoff = val.toScalar();
            else
                throw Error(keel::format("graydiffweight: unknown option '{}'", name),
                            0, 0, "graydiffweight", "", "numkit:graydiffweight:unknownNv");
        }, "badNvArg", "unpaired");
    }

    return graydiffweightCore(I, refGrayVal, rolloff, cutoff, mr);
}

Value gradientweight(const Value &I, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 6u, "gradientweight");
    const bool is3d = I.dims().is3D();
    keel::f64 sigmaX = 1.5, sigmaY = 1.5, sigmaZ = 1.5;
    keel::f64 rolloff = 3.0;
    keel::f64 cutoff  = 0.25;

    keel::usize nvStart = 0u;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!opts.empty() && !opts[0].isText()) {
        const Value &s = opts[0];
        if (!s.isNumeric())
            throw Error("gradientweight: sigma must be a numeric scalar or vector",
                        0, 0, "gradientweight", "", "numkit:gradientweight:sigmaSize");
        if (s.numel() == 1u) {
            sigmaX = sigmaY = sigmaZ = s.toScalar();
        } else if (!is3d && s.numel() == 2u) {
            const auto sv = coerce::viewDouble(s, scratch);
            sigmaX = sv[0];
            sigmaY = sv[1];
        } else if (is3d && s.numel() == 3u) {
            const auto sv = coerce::viewDouble(s, scratch);
            sigmaX = sv[0];
            sigmaY = sv[1];
            sigmaZ = sv[2];
        } else {
            throw Error("gradientweight: invalid sigma vector length for image dimensionality",
                        0, 0, "gradientweight", "", "numkit:gradientweight:sigmaSize");
        }
        nvStart = 1u;
    }

    if (opts.size() > nvStart) {
        argcheck::ArgParser ap(opts.slice(nvStart), "gradientweight",
                               keel::as<keel::i32>(2u + nvStart));
        ap.forEachRawNvPair([&](keel::StringRef name, const Value &val) {
            keel::String nlo = keel::String::from(name, scratch.allocator());
            nlo.to_ascii_lower_in_place();
            if (nlo.starts_with("roll"))
                rolloff = val.toScalar();
            else if (nlo.starts_with("weight") || nlo.starts_with("cut"))
                cutoff = val.toScalar();
            else
                throw Error(keel::format("gradientweight: unknown option '{}'", name),
                            0, 0, "gradientweight", "", "numkit:gradientweight:unknownNv");
        }, "badNvArg", "unpaired");
    }

    return gradientweightCore(I, sigmaX, sigmaY, sigmaZ, rolloff, cutoff, mr);
}

Value regionfill(const Value &I, const Value &maskOrX, const Value &Y, keel::Allocator *mr)
{
    if (Y.isUnset())
        return regionfillCore(I, maskOrX, mr);
    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    Value mask = poly2maskCore(maskOrX, Y, H, W, mr);
    return regionfillCore(I, mask, mr);
}

Value poly2mask(const Value &x, const Value &y, const Value &mVal, const Value &nVal,
                keel::Allocator *mr)
{
    const keel::f64 Md = mVal.toScalar();
    const keel::f64 Nd = nVal.toScalar();
    if (!keel::is_finite(Md) || !keel::is_finite(Nd)
        || Md < 0.0 || Nd < 0.0 || Md != keel::floor(Md) || Nd != keel::floor(Nd))
        throw Error("poly2mask: M and N must be non-negative integers",
                    0, 0, "poly2mask", "", "numkit:poly2mask:mn");
    return poly2maskCore(x, y, keel::as<keel::usize>(Md), keel::as<keel::usize>(Nd), mr);
}

Value reducepoly(const Value &P, const Value &toleranceArg, keel::Allocator *mr)
{
    const keel::f64 tolerance = (!toleranceArg.isUnset() && !toleranceArg.isEmpty())
        ? toleranceArg.toScalar() : 0.001;
    const auto &d = P.dims();
    if (d.ndim() > 2 || (d.cols() != 2u && P.numel() != 0u))
        throw Error("reducepoly: P must be an n-by-2 matrix",
                    0, 0, "reducepoly", "", "numkit:reducepoly:shape");
    if (tolerance < 0.0 || tolerance > 1.0)
        throw Error("reducepoly: tolerance must be in [0, 1]",
                    0, 0, "reducepoly", "", "numkit:reducepoly:tol");

    const keel::usize n = d.rows();
    const ValueType cls = P.type();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (n <= 1u) {
        if (n == 0u) return Value::matrix(0u, 0u, cls, mr);
        return fromBuffer(Dims{1u, 2u}, coerce::viewDouble(P, scratch), cls, mr);
    }

    const auto pv = coerce::viewDouble(P, scratch);
    keel::Result<keel::Array<keel::i32>> keepRes = keel::ErrorCode::InvalidArgument;
    if (cls == ValueType::DOUBLE) {
        keepRes = stem::image::reducepoly(
            pv.slice(0u, n), pv.slice(n, n), tolerance, scratch.allocator());
    } else {
        const auto pvf = coerce::toSingleArray(P, scratch.allocator());
        keepRes = stem::image::reducepoly(
            pvf.as_ref().slice(0u, n), pvf.as_ref().slice(n, n), tolerance, scratch.allocator());
    }
    const keel::Array<keel::i32> keep = keepRes.is_ok()
        ? keel::move(*keepRes)
        : keel::Array<keel::i32>(scratch.allocator());

    const keel::usize m = keep.size();
    keel::Array<keel::f64> outBuf(2u * m, 0.0, scratch.allocator());
    stem::image::gather_rows_2col(pv, n, keep.as_ref(), outBuf.as_mut_ref());
    return fromBuffer(Dims{m, 2u}, outBuf.as_ref(), cls, mr);
}

void roipoly(const Value &arg1, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs,
             keel::Allocator *mr)
{
    const keel::usize nargs = 1u + opts.size();
    argcheck::checkNargin(nargs, 1u, 6u, "roipoly");
    if (nargs < 3u)
        throw Error("roipoly: interactive forms not supported; use "
                    "(A, xi, yi) | (M, N, xi, yi) | (x, y, A, xi, yi) "
                    "| (x, y, M, N, xi, yi)",
                    0, 0, "roipoly", "", "numkit:roipoly:nargin");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto extent = [&](const Value &v, keel::f64 dfltLo, keel::f64 dfltHi,
                      keel::f64 &lo, keel::f64 &hi) {
        if (v.numel() == 0u) {
            lo = dfltLo;
            hi = dfltHi;
        } else if (v.numel() == 1u) {
            lo = hi = v.toScalar();
        } else {
            const auto vv = coerce::viewDouble(v, scratch);
            lo = vv[0];
            hi = vv[vv.size() - 1u];
        }
    };

    keel::f64 xlo = 0.0, xhi = 0.0, ylo = 0.0, yhi = 0.0;
    keel::usize M = 0u, N = 0u;
    Value xi, yi;

    switch (nargs) {
        case 3u: {
            M = arg1.dims().rows();
            N = arg1.dims().cols();
            xlo = 1.0; xhi = keel::as<keel::f64>(N);
            ylo = 1.0; yhi = keel::as<keel::f64>(M);
            xi = opts[0];
            yi = opts[1];
            break;
        }
        case 4u: {
            const keel::f64 Md = arg1.toScalar();
            const keel::f64 Nd = opts[0].toScalar();
            if (Md < 0.0 || Nd < 0.0 || Md != keel::floor(Md) || Nd != keel::floor(Nd))
                throw Error("roipoly: M and N must be non-negative integers",
                            0, 0, "roipoly", "", "numkit:roipoly:mn");
            M = keel::as<keel::usize>(Md);
            N = keel::as<keel::usize>(Nd);
            xlo = 1.0; xhi = keel::as<keel::f64>(N);
            ylo = 1.0; yhi = keel::as<keel::f64>(M);
            xi = opts[1];
            yi = opts[2];
            break;
        }
        case 5u: {
            const Value &A = opts[1];
            M = A.dims().rows();
            N = A.dims().cols();
            extent(arg1,    1.0, keel::as<keel::f64>(N), xlo, xhi);
            extent(opts[0], 1.0, keel::as<keel::f64>(M), ylo, yhi);
            xi = opts[2];
            yi = opts[3];
            break;
        }
        case 6u: {
            const keel::f64 Md = opts[1].toScalar();
            const keel::f64 Nd = opts[2].toScalar();
            if (Md < 0.0 || Nd < 0.0 || Md != keel::floor(Md) || Nd != keel::floor(Nd))
                throw Error("roipoly: M and N must be non-negative integers",
                            0, 0, "roipoly", "", "numkit:roipoly:mn");
            M = keel::as<keel::usize>(Md);
            N = keel::as<keel::usize>(Nd);
            extent(arg1,    1.0, keel::as<keel::f64>(N), xlo, xhi);
            extent(opts[0], 1.0, keel::as<keel::f64>(M), ylo, yhi);
            xi = opts[3];
            yi = opts[4];
            break;
        }
        default: break;
    }

    Value BW = roipolyCore(xlo, xhi, ylo, yhi, M, N, xi, yi, mr);
    const keel::usize nout = outs.size();
    if (nout <= 1u) {
        if (nout == 1u) outs[0] = keel::move(BW);
        return;
    }

    auto xc = coerce::toDoubleArray(xi, scratch.allocator());
    auto yc = coerce::toDoubleArray(yi, scratch.allocator());
    if (!xc.empty() && (xc.front() != xc.back() || yc.front() != yc.back())) {
        xc.push_back(xc.front());
        yc.push_back(yc.front());
    }
    Value xiOut = fromBuffer(Dims{xc.size(), 1u}, xc.as_ref(), ValueType::DOUBLE, mr);
    Value yiOut = fromBuffer(Dims{yc.size(), 1u}, yc.as_ref(), ValueType::DOUBLE, mr);
    const keel::f64 xExt[2] = {xlo, xhi};
    const keel::f64 yExt[2] = {ylo, yhi};
    Value xDataOut = fromBuffer(Dims{1u, 2u}, keel::ArrayRef<keel::f64>(xExt, 2u),
                                       ValueType::DOUBLE, mr);
    Value yDataOut = fromBuffer(Dims{1u, 2u}, keel::ArrayRef<keel::f64>(yExt, 2u),
                                       ValueType::DOUBLE, mr);

    switch (nout) {
        case 2u: outs[0] = keel::move(BW); outs[1] = keel::move(xiOut); break;
        case 3u: outs[0] = keel::move(BW); outs[1] = keel::move(xiOut);
                 outs[2] = keel::move(yiOut); break;
        case 4u: outs[0] = keel::move(xDataOut); outs[1] = keel::move(yDataOut);
                 outs[2] = keel::move(BW); outs[3] = keel::move(xiOut); break;
        case 5u: outs[0] = keel::move(xDataOut); outs[1] = keel::move(yDataOut);
                 outs[2] = keel::move(BW); outs[3] = keel::move(xiOut);
                 outs[4] = keel::move(yiOut); break;
        default:
            throw Error("roipoly: too many output arguments (max 5)",
                        0, 0, "roipoly", "", "numkit:roipoly:tooManyOutputs");
    }
}

Value graydist(const Value &A, const Value &arg2, const Value &arg3, const Value &arg4,
               keel::Allocator *mr)
{
    internal::requireImageClass(A, "graydist", "A", 1, internal::ImgClasses::AnyNumericReal);
    if (A.dims().is3D())
        throw Error("graydist: I must be 2-D", 0, 0, "graydist", "", "numkit:graydist:dim");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::String method;
    Value seeds = buildSeedVec(A, arg2, arg3, arg4, method, "graydist", "IND", scratch, mr);
    const auto metric = parseGeodesicMetric(method.as_ref(), "graydist");

    if (!seeds.isEmpty())
        internal::requireRealDoubleArg(seeds, "graydist", "IND", 2);

    const keel::usize H = A.dims().rows();
    const keel::usize W = A.dims().cols();
    const keel::usize N = H * W;
    const ValueType outT = (A.type() == ValueType::DOUBLE) ? ValueType::DOUBLE : ValueType::SINGLE;

    keel::Array<keel::usize> sidx(scratch.allocator());
    const keel::i32 err = stem::image::parse_seed_indices_1based(
        coerce::viewDouble(seeds, scratch), N, sidx);
    if (err == 1)
        throw Error("graydist: seed indices must be positive integers",
                    0, 0, "graydist", "", "numkit:graydist:seed");
    if (err == 2)
        throw Error("graydist: seed index out of bounds",
                    0, 0, "graydist", "", "numkit:graydist:seedOOB");

    if (N == 0u) return Value::matrix(H, W, outT, mr);

    const auto idata = coerce::viewDouble(A, scratch);
    keel::Array<keel::f64> dist(N, 0.0, scratch.allocator());
    keel::discard(stem::image::graydist_2d(
        keel::MatRef<keel::f64>(idata, H, W), sidx.as_ref(), metric,
        keel::MutMatRef<keel::f64>(dist.as_mut_ref(), H, W), scratch.allocator()));
    return fromBuffer(Dims{H, W}, dist.as_ref(), outT, mr);
}

Value bwdistgeodesic(const Value &BW, const Value &arg2, const Value &arg3, const Value &arg4,
                     keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::String method;
    Value seeds = buildSeedVec(BW, arg2, arg3, arg4, method,
                               "bwdistgeodesic", "seedlocs", scratch, mr);

    internal::requireImageClass(BW, "bwdistgeodesic", "BW", 1, internal::ImgClasses::LogicalOnly);
    if (BW.dims().is3D())
        throw Error("bwdistgeodesic: BW must be 2-D", 0, 0, "bwdistgeodesic", "", "numkit:bwdistgeodesic:dim");
    const auto metric = parseGeodesicMetric(method.as_ref(), "bwdistgeodesic");

    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    const keel::usize N = H * W;
    if (N == 0u) return Value::matrix(H, W, ValueType::SINGLE, mr);

    keel::Array<keel::usize> sidx(scratch.allocator());
    const keel::i32 err = stem::image::parse_seed_indices_1based(
        coerce::viewDouble(seeds, scratch), N, sidx);
    if (err == 1)
        throw Error("bwdistgeodesic: seed indices must be positive integers",
                    0, 0, "bwdistgeodesic", "", "numkit:bwdistgeodesic:seed");
    if (err == 2)
        throw Error("bwdistgeodesic: seed index out of bounds",
                    0, 0, "bwdistgeodesic", "", "numkit:bwdistgeodesic:seedOOB");

    const auto mask = coerce::viewLogicalBytes(BW, scratch);
    keel::Array<keel::f64> dist(N, 0.0, scratch.allocator());
    keel::discard(stem::image::bwdistgeodesic_2d(
        keel::MatRef<keel::u8>(mask, H, W), sidx.as_ref(), metric,
        keel::MutMatRef<keel::f64>(dist.as_mut_ref(), H, W), scratch.allocator()));
    return fromBuffer(Dims{H, W}, dist.as_ref(), ValueType::SINGLE, mr);
}

Value imoverlay(const Value &A, const Value &BW, const Value &color, keel::Allocator *mr)
{
    internal::requireImageClass(A, "imoverlay", "A", 1, internal::ImgClasses::FloatIntLog);
    internal::requireImageClass(BW, "imoverlay", "BW", 2, internal::ImgClasses::AnyNumericReal);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::ArrayRef<keel::f64> colorRef;
    keel::f64 rgbSpec[3] = {0.0, 0.0, 0.0};
    if (color.isText()) {
        const keel::String cs = color.toString();
        if (!detail::parseColorSpec(cs.as_ref(), rgbSpec))
            throw Error(keel::format("imoverlay: unknown color string '{}'", cs),
                        0, 0, "imoverlay", "", "numkit:imoverlay:badColor");
        colorRef = keel::ArrayRef<keel::f64>(rgbSpec, 3u);
    } else {
        internal::requireImageClass(color, "imoverlay", "color", 3, internal::ImgClasses::AnyNumericReal);
        if (color.numel() != 3u)
            throw Error("imoverlay: color must be a 1x3 RGB triple",
                        0, 0, "imoverlay", "", "numkit:imoverlay:color");
        colorRef = coerce::viewDouble(color, scratch);
    }

    const keel::usize H = A.dims().rows();
    const keel::usize W = A.dims().cols();
    if (BW.dims().rows() != H || BW.dims().cols() != W)
        throw Error("imoverlay: BW must match the H x W of I",
                    0, 0, "imoverlay", "", "numkit:imoverlay:shape");

    bool isRGB = false;
    if (A.numel() == H * W) isRGB = false;
    else if (A.numel() == H * W * 3u) isRGB = true;
    else
        throw Error("imoverlay: I must be H x W or H x W x 3",
                    0, 0, "imoverlay", "", "numkit:imoverlay:shape");

    const ValueType srcT = A.type();
    const keel::usize bwBits = intBitWidth(srcT);
    keel::f64 scale = 255.0;
    keel::f64 offset = 0.0;
    if (bwBits == 8u) {
        scale = 1.0;
    } else if (bwBits == 16u) {
        scale = 1.0 / 257.0;
        offset = isSignedIntegerType(srcT) ? 32768.0 : 0.0;
    }

    Value out = Value::matrix3d(H, W, 3u, ValueType::UINT8, mr);
    stem::image::imoverlay_u8(
        coerce::viewDouble(A, scratch), H, W, isRGB, scale, offset,
        coerce::viewLogicalBytes(BW, scratch), colorRef,
        keel::MutArrayRef<keel::u8>(out.dataMut<keel::u8>(), H * W * 3u));
    return out;
}

Value watershed(const Value &A, const Value &connArg, keel::Allocator *mr)
{
    const keel::i32 conn = (!connArg.isUnset() && !connArg.isEmpty())
        ? argcheck::expectedOneOf(
              argcheck::expectedReal(connArg, 2, "conn", "watershed"),
              {4, 8}, 2, "conn", "watershed")
        : 8;

    internal::requireImageClass(A, "watershed", "A", 1, internal::ImgClasses::AnyNumericReal);
    if (A.dims().is3D())
        throw Error("watershed: input 1 (A) must be a 2-D matrix.",
                    0, 0, "watershed", "", "numkit:watershed:expected2D");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!stem::image::all_non_nan(coerce::viewDouble(A, scratch)))
        throw Error("watershed: input 1 (A) must be non-NaN (got NaN).",
                    0, 0, "watershed", "", "numkit:watershed:expectedNonNaN");

    const keel::usize H = A.dims().rows();
    const keel::usize W = A.dims().cols();
    const keel::usize N = H * W;
    if (N == 0u) return Value::matrix(H, W, ValueType::UINT8, mr);

    keel::Array<keel::i32> L(N, 0, scratch.allocator());
    const auto nbRes = stem::image::watershed_2d(
        coerce::viewMatDouble(A, scratch), conn,
        keel::MutMatRef<keel::i32>(L.as_mut_ref(), H, W), scratch.allocator());
    const keel::u32 numBasins = (nbRes.is_ok() && *nbRes > 0)
        ? keel::as<keel::u32>(*nbRes) : 0u;

    const ValueType outCls = (numBasins <= 255u)   ? ValueType::UINT8
                           : (numBasins <= 65535u) ? ValueType::UINT16
                                                   : ValueType::UINT32;
    return fromBuffer(Dims{H, W}, L.as_ref(), outCls, mr);
}

} // namespace numkit::image

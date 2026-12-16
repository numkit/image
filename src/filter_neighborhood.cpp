// modules/image/src/filter/filter_neighborhood.cpp
//
// Neighbourhood, adaptive, PDE, frequency/Gabor, NLM, and callback image filters.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/tuple.h>
#include <numkit/image.hpp>
#include "type_gates.hpp"
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/transform.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/coercions.hpp>
#include <stem/image.h>
#include "image_internal.hpp"

namespace numkit::image {

namespace {

inline stem::image::PadMode toStemPad(detail::PadMode m) noexcept
{
    switch (m) {
        case detail::PadMode::Constant:  return stem::image::PadMode::Constant;
        case detail::PadMode::Replicate: return stem::image::PadMode::Replicate;
        case detail::PadMode::Symmetric: return stem::image::PadMode::Symmetric;
        case detail::PadMode::Circular:  return stem::image::PadMode::Circular;
    }
    return stem::image::PadMode::Constant;
}

keel::Array<keel::u8> unpackDomain3(const Value &domain, bool is3dVol,
                                    keel::usize &domH, keel::usize &domW, keel::usize &domD,
                                    keel::StringRef fn, keel::Allocator *alloc)
{
    if (domain.numel() == 0u) {
        domH = 3u;
        domW = 3u;
        domD = is3dVol ? 3u : 1u;
        return keel::Array<keel::u8>(domH * domW * domD, keel::u8{1}, alloc);
    }
    const auto &dd = domain.dims();
    if (dd.ndim() > 3u)
        throw Error(keel::format("{}: nhood must be 2-D or 3-D", fn),
                    0, 0, fn, "", keel::format("numkit:{}:evenNhood", fn));
    domH = dd.rows();
    domW = dd.cols();
    domD = dd.is3D() ? dd.pages() : 1u;
    if ((domH & 1u) == 0u || (domW & 1u) == 0u || (domD & 1u) == 0u)
        throw Error(keel::format("{}: nhood dimensions must be odd integers", fn),
                    0, 0, fn, "", keel::format("numkit:{}:evenNhood", fn));
    const keel::usize n = domH * domW * domD;
    keel::Array<keel::u8> out(n, keel::u8{0}, alloc);
    coerce::copyAsLogicalBytes(domain, out.as_mut_ref());
    return out;
}

keel::Array<keel::u8> unpackDomain(const Value &domain, keel::usize defaultSz,
                                   keel::usize &domH, keel::usize &domW,
                                   keel::StringRef fn, keel::Allocator *alloc)
{
    if (domain.numel() == 0u) {
        domH = defaultSz;
        domW = defaultSz;
        return keel::Array<keel::u8>(domH * domW, keel::u8{1}, alloc);
    }
    if (domain.dims().ndim() > 2u)
        throw Error(keel::format("{}: nhood must be 2-D", fn),
                    0, 0, fn, "", keel::format("numkit:{}:evenNhood", fn));
    domH = domain.dims().rows();
    domW = domain.dims().cols();
    if ((domH & 1u) == 0u || (domW & 1u) == 0u)
        throw Error(keel::format("{}: nhood dimensions must be odd integers", fn),
                    0, 0, fn, "", keel::format("numkit:{}:evenNhood", fn));
    const keel::usize n = domH * domW;
    keel::Array<keel::u8> out(n, keel::u8{0}, alloc);
    coerce::copyAsLogicalBytes(domain, out.as_mut_ref());
    return out;
}

stem::image::PadMode checkModefiltArgs(const Value &A, keel::i32 fH, keel::i32 fW, keel::i32 fD,
                                       keel::StringRef padopt)
{
    const bool is3D = (fD > 0);
    if (fH <= 0 || fW <= 0 || (is3D && fD <= 0))
        throw Error("modefilt: filter size must be positive",
                    0, 0, "modefilt", "", "numkit:modefilt:badSize");
    if ((fH & 1) == 0 || (fW & 1) == 0 || (is3D && (fD & 1) == 0))
        throw Error("modefilt: filter size must be odd",
                    0, 0, "modefilt", "", "numkit:modefilt:notOdd");

    stem::image::PadMode pm = stem::image::PadMode::Symmetric;
    if (padopt.empty() || padopt == "symmetric") pm = stem::image::PadMode::Symmetric;
    else if (padopt == "replicate")              pm = stem::image::PadMode::Replicate;
    else if (padopt == "zeros" || padopt == "zero") pm = stem::image::PadMode::Constant;
    else throw Error("modefilt: padopt must be 'symmetric', 'replicate', or 'zeros'",
                     0, 0, "modefilt", "", "numkit:modefilt:badPad");

    const auto &d = A.dims();
    if (d.ndim() > 3 || (!is3D && d.ndim() > 2))
        throw Error("modefilt: input rank does not match filter rank",
                    0, 0, "modefilt", "", "numkit:modefilt:rank");
    return pm;
}

Value modefiltImpl(const Value &A, keel::i32 fH, keel::i32 fW, keel::i32 fD,
                   keel::StringRef padopt, keel::Allocator *mr)
{
    const stem::image::PadMode pm = checkModefiltArgs(A, fH, fW, fD, padopt);
    const bool is3D = (fD > 0);
    const auto &d = A.dims();
    const keel::usize H = d.rows();
    const keel::usize W = d.cols();
    const keel::usize D = is3D ? (d.is3D() ? d.pages() : 1u) : 1u;
    const keel::usize N = H * W * D;
    const ValueType vt = A.type();
    const Dims outDims = is3D ? Dims(H, W, D) : Dims(H, W);

    if (N == 0u) return Value::forDims(outDims, vt, mr);

    if (vt == ValueType::UINT8) {
        Value out = Value::forDims(outDims, ValueType::UINT8, mr);
        keel::discard(stem::image::modefilt(
            keel::VolRef<keel::u8>(A.span<keel::u8>(), H, W, D), fH, fW, fD, pm,
            keel::MutVolRef<keel::u8>(out.spanMut<keel::u8>(), H, W, D)));
        return out;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (vt == ValueType::LOGICAL) {
        Value out = Value::forDims(outDims, ValueType::LOGICAL, mr);
        const auto srcU8 = coerce::viewLogicalBytes(A, scratch);
        keel::discard(stem::image::modefilt(
            keel::VolRef<keel::u8>(srcU8, H, W, D), fH, fW, fD, pm,
            keel::MutVolRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalSpanMut().data(), N), H, W, D)));
        return out;
    }

    const auto srcF = coerce::viewDouble(A, scratch);
    keel::Array<keel::f64> dstF(N, scratch.allocator());
    keel::discard(stem::image::modefilt(
        keel::VolRef<keel::f64>(srcF, H, W, D), fH, fW, fD, pm,
        keel::MutVolRef<keel::f64>(dstF.as_mut_ref(), H, W, D),
        scratch.allocator()));
    return fromBuffer(outDims, dstF.as_ref(), vt, mr);
}

Value roifilt2Combine(const Value &I, const Value &filtRes, const Value &BW,
                      keel::Allocator *mr)
{
    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    if (BW.dims().rows() != H || BW.dims().cols() != W)
        throw Error("roifilt2: I and BW must be the same size",
                    0, 0, "roifilt2", "", "numkit:roifilt2:imageMaskSizeMismatch");
    if (filtRes.dims().rows() != H || filtRes.dims().cols() != W)
        throw Error("roifilt2: filtered result size mismatch",
                    0, 0, "roifilt2", "", "numkit:roifilt2:imageSizeMismatch");

    const keel::usize N = H * W;
    if (filtRes.isComplex() || I.isComplex()) {
        Value out = Value::matrix(H, W, ValueType::COMPLEX, mr);
        if (N > 0u) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            stem::image::select_by_mask_c64(
                coerce::viewComplex(I, scratch), coerce::viewComplex(filtRes, scratch),
                coerce::viewLogicalBytes(BW, scratch), out.spanMut<keel::c64>());
        }
        return out;
    }

    const ValueType cls = filtRes.type();
    if (N == 0u) return Value::matrix(H, W, cls, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> tmp(N, scratch.allocator());
    stem::image::select_by_mask_f64(
        coerce::viewDouble(I, scratch), coerce::viewDouble(filtRes, scratch),
        coerce::viewLogicalBytes(BW, scratch), tmp.as_mut_ref());
    return fromBuffer(Dims(H, W), tmp.as_ref(), cls, mr);
}

Value ordfilt2Core(const Value &A, keel::i32 nth, const Value &domain, const Value &S,
                   detail::PadMode boundary, keel::f64 padValue, keel::Allocator *mr)
{
    internal::requireImageClass(A, "ordfilt2", "A", 1, internal::ImgClasses::FloatIntLog);
    internal::requireImageClass(domain, "ordfilt2", "domain", 3,
                                internal::ImgClasses::AnyNumericReal);
    if (A.type() == ValueType::LOGICAL)
        return internal::castResultToClass(
            ordfilt2Core(internal::coerceToDoubleImage(A, mr), nth, domain, S,
                         boundary, padValue, mr),
            ValueType::LOGICAL, mr);

    const keel::usize H = A.dims().rows();
    const keel::usize W = A.dims().cols();
    const keel::usize N = H * W;
    if (N == 0u) return Value::matrix(H, W, A.type(), mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize kH = domain.dims().rows();
    const keel::usize kW = domain.dims().cols();
    const keel::usize domN = kH * kW;
    const keel::ArrayRef<keel::u8> dom = coerce::viewLogicalBytes(domain, scratch);
    const keel::i32 M = keel::as<keel::i32>(stem::image::count_nonzero_u8(dom));
    if (M == 0) return Value::matrix(H, W, A.type(), mr);
    if (nth < 1 || nth > M)
        throw Error("ordfilt2: nth-order index out of range",
                    0, 0, "ordfilt2", "", "numkit:ordfilt2:nth");

    const keel::ArrayRef<keel::f64> sRef = (S.numel() == domN)
        ? coerce::viewDouble(S, scratch)
        : keel::ArrayRef<keel::f64>{};
    const keel::MatRef<keel::f64> srcF = coerce::viewMatDouble(A, scratch);
    const keel::MatRef<keel::u8> domRef(dom, kH, kW);

    if (A.type() == ValueType::DOUBLE) {
        Value out = Value::matrix(H, W, ValueType::DOUBLE, mr);
        keel::discard(stem::image::ordfilt2_2d(
            srcF, nth - 1, domRef, sRef,
            toStemPad(boundary), padValue,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), N), H, W),
            scratch.allocator()));
        return out;
    }

    keel::Array<keel::f64> dstF(N, scratch.allocator());
    keel::discard(stem::image::ordfilt2_2d(
        srcF, nth - 1, domRef, sRef,
        toStemPad(boundary), padValue,
        keel::MutMatRef<keel::f64>(dstF.as_mut_ref(), H, W), scratch.allocator()));
    return detail::fromDoubleBufferStdClass(Dims(H, W), dstF.as_ref(), A.type(), mr);
}

Value fromFunScalarBuffer(const Dims &dims, keel::ArrayRef<keel::f64> buf,
                          ValueType outT, keel::Allocator *mr)
{
    if (outT == ValueType::LOGICAL) {
        Value out = Value::forDims(dims, ValueType::LOGICAL, mr);
        if (!buf.empty())
            stem::image::nonzero_nonnan_to_u8(
                buf, keel::MutArrayRef<keel::u8>(out.logicalSpanMut().data(), dims.numel()));
        return out;
    }
    if (outT == ValueType::DOUBLE || outT == ValueType::SINGLE ||
        outT == ValueType::LOGICAL || isIntegerType(outT))
        return fromBuffer(dims, buf, outT, mr);
    throw Error("nlfilter: unsupported fun output class",
                0, 0, "nlfilter", "", "numkit:nlfilter:outCls");
}

} // anonymous

Value modefilt(const Value &A, const Value &nhoodOrPadopt, const Value &padoptArg,
               keel::Allocator *mr)
{
    const bool input3D = (A.dims().ndim() == 3);
    keel::i32 fH = 3, fW = 3, fD = input3D ? 3 : 0;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::String padopt = keel::String::from("symmetric", scratch.allocator());

    if (!nhoodOrPadopt.isUnset() && !nhoodOrPadopt.isEmpty()) {
        if (nhoodOrPadopt.isText()) {
            padopt = nhoodOrPadopt.toString();
        } else {
            if (!nhoodOrPadopt.isNumeric())
                throw Error("modefilt: filter size must be numeric",
                            0, 0, "modefilt", "", "numkit:modefilt:badSize");
            if (nhoodOrPadopt.numel() == 1u) {
                fH = fW = argcheck::expectedPositiveInteger(
                    argcheck::expectedReal(nhoodOrPadopt, 2, "window", "modefilt"),
                    2, "window", "modefilt");
                if (input3D) fD = fH;
            } else if (nhoodOrPadopt.numel() == 2u) {
                const auto nv = coerce::viewDouble(nhoodOrPadopt, scratch);
                fH = keel::as<keel::i32>(nv[0]);
                fW = keel::as<keel::i32>(nv[1]);
                if (input3D) fD = 1;
            } else if (nhoodOrPadopt.numel() >= 3u) {
                const auto nv = coerce::viewDouble(nhoodOrPadopt, scratch);
                fH = keel::as<keel::i32>(nv[0]);
                fW = keel::as<keel::i32>(nv[1]);
                fD = keel::as<keel::i32>(nv[2]);
            }
        }
    }
    if (!padoptArg.isUnset() && !padoptArg.isEmpty()) {
        if (padoptArg.isText())
            padopt = padoptArg.toString();
        else
            throw Error("modefilt: padopt must be a string",
                        0, 0, "modefilt", "", "numkit:modefilt:badPad");
    }

    return modefiltImpl(A, fH, fW, input3D ? fD : 0, padopt.as_ref(), mr);
}

Value roifilt2(const Value &arg1, const Value &arg2, const Value &arg3,
               keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    if (arg3.isFuncHandle() || arg3.isText()) {
        if (arg1.dims().ndim() > 2)
            throw Error("roifilt2: I must be a 2-D image",
                        0, 0, "roifilt2", "", "numkit:roifilt2:imageMustBe2D");
        PluginContext::requireContext(ctx, "roifilt2", mr);
        const auto res = ctx->callFunctionHandleWithExtra(arg3, arg1, opts, 1u);
        Value filtRes = res.empty() ? Value{} : res[0];
        return roifilt2Combine(arg1, filtRes, arg2, mr);
    }

    internal::requireImageClassAllowComplex(arg2, "roifilt2", "I", 2,
                                            internal::ImgClasses::FloatInt);
    internal::requireImageClassAllowComplex(arg1, "roifilt2", "h", 1,
                                            internal::ImgClasses::DoubleOnly);
    if (arg2.dims().ndim() > 2)
        throw Error("roifilt2: I must be a 2-D image",
                    0, 0, "roifilt2", "", "numkit:roifilt2:imageMustBe2D");
    Value filtFull = detail::imfilter(arg2, arg1, detail::PadMode::Constant, 0.0, false, false, mr);
    return roifilt2Combine(arg2, filtFull, arg3, mr);
}

Value imguidedfilter(const Value &A, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 6u, "imguidedfilter");
    Value GIn;
    keel::i32 nhood = 5;
    keel::f64 epsIn = -1.0;

    keel::usize nvStart = 0u;
    if (!opts.empty() && !opts[0].isText()) {
        GIn = opts[0];
        nvStart = 1u;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (opts.size() > nvStart) {
        argcheck::ArgParser ap(opts.slice(nvStart), "imguidedfilter",
                               keel::as<keel::i32>(2u + nvStart));
        ap.forEachRawNvPair([&](keel::StringRef name, const Value &v,
                                keel::i32 /*kp*/, keel::i32 valPos) {
            if (name.equals_ignore_ascii_case("neighborhoodsize")) {
                if (!v.isNumeric())
                    throw Error("imguidedfilter: NeighborhoodSize must be a "
                                "numeric scalar or 2-element vector",
                                0, 0, "imguidedfilter", "",
                                "numkit:imguidedfilter:nhoodSize");
                if (v.numel() == 1u) {
                    nhood = argcheck::expectedPositiveInteger(
                        argcheck::expectedReal(v, valPos, "Neighborhood", "imguidedfilter"),
                        valPos, "Neighborhood", "imguidedfilter");
                } else if (v.numel() == 2u) {
                    const auto vv = coerce::viewDouble(v, scratch);
                    const keel::i32 n0 = keel::as<keel::i32>(vv[0]);
                    const keel::i32 n1 = keel::as<keel::i32>(vv[1]);
                    if (n0 != n1)
                        throw Error("imguidedfilter: non-square NeighborhoodSize "
                                    "not yet supported",
                                    0, 0, "imguidedfilter", "",
                                    "numkit:imguidedfilter:nhoodNonsq");
                    nhood = n0;
                } else {
                    throw Error("imguidedfilter: NeighborhoodSize must be a "
                                "scalar or 2-element vector",
                                0, 0, "imguidedfilter", "",
                                "numkit:imguidedfilter:nhoodSize");
                }
            } else if (name.equals_ignore_ascii_case("degreeofsmoothing")) {
                epsIn = v.toScalar();
                if (!(epsIn > 0.0) || !keel::is_finite(epsIn))
                    throw Error("imguidedfilter: DegreeOfSmoothing must be a "
                                "positive finite scalar",
                                0, 0, "imguidedfilter", "",
                                "numkit:imguidedfilter:dos");
            } else {
                throw Error(keel::format("imguidedfilter: unknown option '{}'", name),
                            0, 0, "imguidedfilter", "",
                            "numkit:imguidedfilter:unknownNv");
            }
        }, "badNv", "badNv");
    }

    internal::requireImageClass(A, "imguidedfilter", "A", 1, internal::ImgClasses::FloatIntLog);
    if (A.dims().is3D())
        throw Error("imguidedfilter: A must be 2-D",
                    0, 0, "imguidedfilter", "", "numkit:imguidedfilter:dim");
    if (nhood < 1 || (nhood % 2) == 0)
        throw Error("imguidedfilter: NeighborhoodSize must be positive odd integer",
                    0, 0, "imguidedfilter", "", "numkit:imguidedfilter:nhood");

    const keel::usize H = A.dims().rows();
    const keel::usize W = A.dims().cols();
    if (H == 0u || W == 0u) return A;

    const Value &G = (GIn.numel() == 0u) ? A : GIn;
    if (G.dims().rows() != H || G.dims().cols() != W || G.dims().is3D())
        throw Error("imguidedfilter: G must be the same H x W as A "
                    "(RGB guidance not yet supported)",
                    0, 0, "imguidedfilter", "", "numkit:imguidedfilter:gshape");

    keel::f64 eps = epsIn;
    if (eps < 0.0) {
        const keel::f64 range = internal::classDynamicRange(A.type());
        eps = 0.01 * range * range;
    }

    const keel::usize N = H * W;
    const keel::MatRef<keel::f64> adRef = coerce::viewMatDouble(A, scratch);
    const keel::MatRef<keel::f64> gdRef = coerce::viewMatDouble(G, scratch);

    const ValueType outT = A.type();
    if (outT == ValueType::DOUBLE) {
        Value out = Value::matrix(H, W, ValueType::DOUBLE, mr);
        keel::discard(stem::image::guided_filter_gray(
            adRef, gdRef, nhood, eps,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), N), H, W),
            scratch.allocator()));
        return out;
    }

    keel::Array<keel::f64> bd(N, scratch.allocator());
    keel::discard(stem::image::guided_filter_gray(
        adRef, gdRef, nhood, eps,
        keel::MutMatRef<keel::f64>(bd.as_mut_ref(), H, W), scratch.allocator()));
    return detail::fromDoubleBufferWideClass(Dims(H, W), bd.as_ref(), outT, mr);
}

Value imdiffusefilt(const Value &I, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value thresh;
    keel::usize NIn = 0u;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::String connectivity = keel::String::from("maximal", scratch.allocator());
    keel::String conduction   = keel::String::from("exponential", scratch.allocator());

    if (!opts.empty()) {
        argcheck::ArgParser ap(opts, "imdiffusefilt", 2);
        ap.forEachRawNvPair([&](keel::StringRef name, const Value &val) {
            if (name.equals_ignore_ascii_case("gradientthreshold")) {
                thresh = val;
            } else if (name.equals_ignore_ascii_case("numberofiterations")) {
                const keel::f64 v = val.toScalar();
                if (!(v > 0.0) || v != keel::floor(v))
                    throw Error("imdiffusefilt: NumberOfIterations must be a positive integer",
                                0, 0, "imdiffusefilt", "", "numkit:imdiffusefilt:n");
                NIn = keel::as<keel::usize>(v);
            } else if (name.equals_ignore_ascii_case("connectivity")) {
                connectivity = val.toString();
                connectivity.to_ascii_lower_in_place();
            } else if (name.equals_ignore_ascii_case("conductionmethod")) {
                conduction = val.toString();
                conduction.to_ascii_lower_in_place();
            } else {
                throw Error(keel::format("imdiffusefilt: unknown option '{}'", name),
                            0, 0, "imdiffusefilt", "", "numkit:imdiffusefilt:unknownNv");
            }
        }, "badNv", "badNv");
    }

    internal::requireImageClass(I, "imdiffusefilt", "I", 1, internal::ImgClasses::FloatInt);
    if (I.dims().ndim() > 3)
        throw Error("imdiffusefilt: input must be 2-D or 3-D",
                    0, 0, "imdiffusefilt", "", "numkit:imdiffusefilt:dim");
    if (connectivity != "maximal" && connectivity != "minimal")
        throw Error("imdiffusefilt: Connectivity must be 'maximal' or 'minimal'",
                    0, 0, "imdiffusefilt", "", "numkit:imdiffusefilt:conn");
    if (conduction != "exponential" && conduction != "quadratic")
        throw Error("imdiffusefilt: ConductionMethod must be 'exponential' or 'quadratic'",
                    0, 0, "imdiffusefilt", "", "numkit:imdiffusefilt:cond");

    const keel::usize M = I.dims().rows();
    const keel::usize W = I.dims().cols();
    const bool is3d = I.dims().is3D() && I.dims().pages() > 1u;
    const keel::usize D = is3d ? I.dims().pages() : 1u;
    if (M == 0u || W == 0u || D == 0u) return I;

    const ValueType inT = I.type();
    keel::Array<keel::f64> threshVec(scratch.allocator());
    if (thresh.numel() == 0u) {
        threshVec.push_back(0.1 * internal::classDynamicRange(inT));
    } else {
        const auto tv = coerce::viewDouble(thresh, scratch);
        if (!stem::image::all_positive_finite_f64(tv))
            throw Error("imdiffusefilt: GradientThreshold must be a positive finite scalar or vector",
                        0, 0, "imdiffusefilt", "", "numkit:imdiffusefilt:thresh");
        threshVec.resize(tv.size());
        keel::copy_n(tv.data(), tv.size(), threshVec.data());
    }

    keel::usize N = NIn;
    if (N == 0u)
        N = (threshVec.size() == 1u) ? 5u : threshVec.size();
    if (threshVec.size() == 1u) {
        threshVec.resize(N, threshVec[0]);
    } else if (threshVec.size() != N) {
        throw Error("imdiffusefilt: numel(GradientThreshold) must equal NumberOfIterations",
                    0, 0, "imdiffusefilt", "", "numkit:imdiffusefilt:threshLen");
    }

    const keel::usize Npix = M * W * D;
    const Dims outDims = is3d ? Dims(M, W, D) : Dims(M, W);
    const auto srcF = coerce::viewDouble(I, scratch);
    const bool isMax = (connectivity == "maximal");
    const bool isExp = (conduction == "exponential");

    if (inT == ValueType::DOUBLE) {
        Value out = is3d ? Value::matrix3d(M, W, D, ValueType::DOUBLE, mr)
                         : Value::matrix(M, W, ValueType::DOUBLE, mr);
        keel::MutArrayRef<keel::f64> outRef(out.dataMut<keel::f64>(), Npix);
        if (is3d) {
            keel::discard(stem::image::imdiffusefilt_3d(
                keel::VolRef<keel::f64>(srcF, M, W, D), threshVec.as_ref(), isMax, isExp,
                keel::MutVolRef<keel::f64>(outRef, M, W, D), scratch.allocator()));
        } else {
            keel::discard(stem::image::imdiffusefilt_2d(
                keel::MatRef<keel::f64>(srcF, M, W), threshVec.as_ref(), isMax, isExp,
                keel::MutMatRef<keel::f64>(outRef, M, W), scratch.allocator()));
        }
        return out;
    }

    keel::Array<keel::f64> dstF(Npix, scratch.allocator());
    if (is3d) {
        keel::discard(stem::image::imdiffusefilt_3d(
            keel::VolRef<keel::f64>(srcF, M, W, D), threshVec.as_ref(), isMax, isExp,
            keel::MutVolRef<keel::f64>(dstF.as_mut_ref(), M, W, D), scratch.allocator()));
    } else {
        keel::discard(stem::image::imdiffusefilt_2d(
            keel::MatRef<keel::f64>(srcF, M, W), threshVec.as_ref(), isMax, isExp,
            keel::MutMatRef<keel::f64>(dstF.as_mut_ref(), M, W), scratch.allocator()));
    }
    return detail::fromDoubleBufferWideClass(outDims, dstF.as_ref(), inT, mr);
}

void imgaborfilt(const Value &A, const Value &wavelengthOrBank,
                 keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (A.dims().is3D())
        throw Error("imgaborfilt: A must be 2-D", 0, 0, "imgaborfilt", "", "numkit:imgaborfilt:dim");

    const keel::usize M = A.dims().rows();
    const keel::usize N = A.dims().cols();
    const keel::usize total = M * N;
    const ValueType outT = (A.type() == ValueType::SINGLE) ? ValueType::SINGLE : ValueType::DOUBLE;
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (wavelengthOrBank.isObject() && objects::classNameRef(wavelengthOrBank) == "gabor") {
        if (!opts.empty())
            throw Error("imgaborfilt: unexpected extra arguments with gabor filter bank",
                        0, 0, "imgaborfilt", "", "numkit:imgaborfilt:nargin");
        const keel::usize K = objects::count(wavelengthOrBank);
        if (K == 0u)
            throw Error("imgaborfilt: gabor bank must not be empty",
                        0, 0, "imgaborfilt", "", "numkit:imgaborfilt:emptyBank");

        keel::Array<keel::f64> wls(K, 0.0, scratch.allocator());
        keel::Array<keel::f64> oris(K, 0.0, scratch.allocator());
        keel::Array<keel::f64> sfbs(K, 0.0, scratch.allocator());
        keel::Array<keel::f64> ars(K, 0.0, scratch.allocator());
        keel::Array<keel::usize> idxArr(K, 0u, scratch.allocator());
        keel::iota(idxArr, keel::usize{0});
        keel::for_each(idxArr, [&](keel::usize k) {
            const ObjectState *st = objects::stateAt(wavelengthOrBank, k);
            if (!st) throw Error("imgaborfilt: invalid gabor object", 0, 0, "imgaborfilt", "", "numkit:imgaborfilt:badObj");
            const auto findScalar = [&](keel::StringRef key) -> keel::f64 {
                const auto it = st->props.find(key);
                if (it == st->props.end())
                    throw Error("imgaborfilt: corrupt gabor object", 0, 0, "imgaborfilt", "", "numkit:imgaborfilt:badObj");
                return (*it).value.toScalar();
            };
            wls[k] = findScalar(keel::StringRef("Wavelength"));
            oris[k] = findScalar(keel::StringRef("Orientation"));
            sfbs[k] = findScalar(keel::StringRef("SpatialFrequencyBandwidth"));
            ars[k] = findScalar(keel::StringRef("SpatialAspectRatio"));
        });

        const Dims outDims = (K == 1u) ? Dims(M, N) : Dims(M, N, K);
        const keel::usize nOut = total * K;
        const bool needPhase = (outs.size() >= 2u);
        Value magOut, phaseOut;
        if (total == 0u) {
            magOut = Value::forDims(outDims, outT, mr);
            if (needPhase) phaseOut = Value::forDims(outDims, outT, mr);
        } else {
            const keel::MatRef<keel::f64> srcF = coerce::viewMatDouble(A, scratch);
            if (outT == ValueType::DOUBLE) {
                magOut = Value::forDims(outDims, ValueType::DOUBLE, mr);
                keel::MutVolRef<keel::f64> magRef(keel::MutArrayRef<keel::f64>(magOut.dataMut<keel::f64>(), nOut), M, N, K);
                keel::MutVolRef<keel::f64> phsRef;
                if (needPhase) {
                    phaseOut = Value::forDims(outDims, ValueType::DOUBLE, mr);
                    phsRef = keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(phaseOut.dataMut<keel::f64>(), nOut), M, N, K);
                }
                keel::discard(stem::image::imgaborfilt_bank_2d(
                    srcF, wls.as_ref(), oris.as_ref(), sfbs.as_ref(), ars.as_ref(),
                    magRef, phsRef, scratch.allocator()));
            } else {
                keel::Array<keel::f64> magF(nOut, scratch.allocator());
                keel::Array<keel::f64> phsF(needPhase ? nOut : 0u, scratch.allocator());
                keel::MutVolRef<keel::f64> magRef(magF.as_mut_ref(), M, N, K);
                keel::MutVolRef<keel::f64> phsRef = needPhase
                    ? keel::MutVolRef<keel::f64>(phsF.as_mut_ref(), M, N, K)
                    : keel::MutVolRef<keel::f64>{};
                keel::discard(stem::image::imgaborfilt_bank_2d(
                    srcF, wls.as_ref(), oris.as_ref(), sfbs.as_ref(), ars.as_ref(),
                    magRef, phsRef, scratch.allocator()));
                magOut = fromBuffer(outDims, magF.as_ref(), ValueType::SINGLE, mr);
                if (needPhase) phaseOut = fromBuffer(outDims, phsF.as_ref(), ValueType::SINGLE, mr);
            }
        }
        if (!outs.empty()) outs[0] = keel::move(magOut);
        if (outs.size() >= 2u) outs[1] = keel::move(phaseOut);
        return;
    }

    if (opts.empty())
        throw Error("imgaborfilt: expected orientation argument",
                    0, 0, "imgaborfilt", "", "numkit:imgaborfilt:nargin");
    const keel::f64 wavelength = wavelengthOrBank.toScalar();
    const keel::f64 orientation = opts[0].toScalar();
    keel::f64 sfb = 1.0;
    keel::f64 aspect = 0.5;

    if (opts.size() > 1u) {
        argcheck::ArgParser ap(opts.slice(1u), "imgaborfilt", 4);
        ap.forEachRawNvPair([&](keel::StringRef name, const Value &val) {
            if (name.equals_ignore_ascii_case("spatialfrequencybandwidth"))
                sfb = val.toScalar();
            else if (name.equals_ignore_ascii_case("spatialaspectratio"))
                aspect = val.toScalar();
            else
                throw Error(keel::format("imgaborfilt: unknown option '{}'", name),
                            0, 0, "imgaborfilt", "", "numkit:imgaborfilt:unknownNv");
        }, "badNv", "badNv");
    }

    if (!(wavelength >= 2.0))
        throw Error("imgaborfilt: wavelength must be >= 2",
                    0, 0, "imgaborfilt", "", "numkit:imgaborfilt:wavelength");
    if (!(sfb > 0.0))
        throw Error("imgaborfilt: SpatialFrequencyBandwidth must be > 0",
                    0, 0, "imgaborfilt", "", "numkit:imgaborfilt:sfb");
    if (!(aspect > 0.0))
        throw Error("imgaborfilt: SpatialAspectRatio must be > 0",
                    0, 0, "imgaborfilt", "", "numkit:imgaborfilt:aspect");

    Value magOut, phaseOut;
    if (total == 0u) {
        magOut = Value::matrix(M, N, outT, mr);
        phaseOut = Value::matrix(M, N, outT, mr);
    } else {
        const keel::MatRef<keel::f64> srcF = coerce::viewMatDouble(A, scratch);
        if (outT == ValueType::DOUBLE) {
            magOut = Value::matrix(M, N, ValueType::DOUBLE, mr);
            phaseOut = Value::matrix(M, N, ValueType::DOUBLE, mr);
            keel::discard(stem::image::imgaborfilt_2d(
                srcF, wavelength, orientation, sfb, aspect,
                keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(magOut.dataMut<keel::f64>(), total), M, N),
                keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(phaseOut.dataMut<keel::f64>(), total), M, N),
                scratch.allocator()));
        } else {
            keel::Array<keel::f64> magF(total, scratch.allocator());
            keel::Array<keel::f64> phaseF(total, scratch.allocator());
            keel::discard(stem::image::imgaborfilt_2d(
                srcF, wavelength, orientation, sfb, aspect,
                keel::MutMatRef<keel::f64>(magF.as_mut_ref(), M, N),
                keel::MutMatRef<keel::f64>(phaseF.as_mut_ref(), M, N),
                scratch.allocator()));
            magOut   = fromBuffer(Dims(M, N), magF.as_ref(), ValueType::SINGLE, mr);
            phaseOut = fromBuffer(Dims(M, N), phaseF.as_ref(), ValueType::SINGLE, mr);
        }
    }

    if (!outs.empty()) outs[0] = keel::move(magOut);
    if (outs.size() >= 2u) outs[1] = keel::move(phaseOut);
}

void imnlmfilt(const Value &A, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs,
               keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 7u, "imnlmfilt");
    keel::f64 dos = -1.0;
    keel::i32 swsize = 21;
    keel::i32 cwsize = 5;

    if (!opts.empty()) {
        argcheck::ArgParser ap(opts, "imnlmfilt", 2);
        ap.forEachRawNvPair([&](keel::StringRef name, const Value &val,
                                keel::i32 /*kp*/, keel::i32 valPos) {
            if (name.equals_ignore_ascii_case("degreeofsmoothing")) {
                dos = val.toScalar();
                if (!(dos > 0.0))
                    throw Error("imnlmfilt: DegreeOfSmoothing must be positive",
                                0, 0, "imnlmfilt", "", "numkit:imnlmfilt:dos");
            } else if (name.equals_ignore_ascii_case("searchwindowsize")) {
                swsize = argcheck::expectedPositiveInteger(
                    argcheck::expectedReal(val, valPos, "SearchWindowSize", "imnlmfilt"),
                    valPos, "SearchWindowSize", "imnlmfilt");
            } else if (name.equals_ignore_ascii_case("comparisonwindowsize")) {
                cwsize = argcheck::expectedPositiveInteger(
                    argcheck::expectedReal(val, valPos, "ComparisonWindowSize", "imnlmfilt"),
                    valPos, "ComparisonWindowSize", "imnlmfilt");
            } else {
                throw Error(keel::format("imnlmfilt: unknown option '{}'", name),
                            0, 0, "imnlmfilt", "", "numkit:imnlmfilt:unknownNv");
            }
        }, "badNv", "badNv");
    }

    if (A.dims().is3D())
        throw Error("imnlmfilt: RGB / colour inputs not yet supported",
                    0, 0, "imnlmfilt", "", "numkit:imnlmfilt:dim");
    const keel::usize H = A.dims().rows();
    const keel::usize W = A.dims().cols();
    if (H < 21u || W < 21u)
        throw Error("imnlmfilt: image must be at least 21x21",
                    0, 0, "imnlmfilt", "", "numkit:imnlmfilt:size");
    if (swsize < 1 || (swsize % 2) == 0)
        throw Error("imnlmfilt: SearchWindowSize must be a positive odd integer",
                    0, 0, "imnlmfilt", "", "numkit:imnlmfilt:sws");
    if (cwsize < 1 || (cwsize % 2) == 0)
        throw Error("imnlmfilt: ComparisonWindowSize must be a positive odd integer",
                    0, 0, "imnlmfilt", "", "numkit:imnlmfilt:cws");
    if (cwsize > swsize)
        throw Error("imnlmfilt: ComparisonWindowSize must be <= SearchWindowSize",
                    0, 0, "imnlmfilt", "", "numkit:imnlmfilt:cwsTooLarge");
    if (keel::as<keel::usize>(swsize) > keel::min(H, W))
        throw Error("imnlmfilt: SearchWindowSize must be <= min(H, W)",
                    0, 0, "imnlmfilt", "", "numkit:imnlmfilt:swsTooLarge");

    const keel::usize N = H * W;
    const ValueType outT = A.type();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::MatRef<keel::f64> srcF = coerce::viewMatDouble(A, scratch);

    Value jOut;
    keel::f64 estOut = 0.0;
    if (outT == ValueType::DOUBLE) {
        jOut = Value::matrix(H, W, ValueType::DOUBLE, mr);
        const auto res = stem::image::imnlmfilt_2d(
            srcF, dos, swsize, cwsize,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(jOut.dataMut<keel::f64>(), N), H, W),
            scratch.allocator());
        estOut = res.value_or(0.0);
    } else {
        keel::Array<keel::f64> dstF(N, scratch.allocator());
        const auto res = stem::image::imnlmfilt_2d(
            srcF, dos, swsize, cwsize,
            keel::MutMatRef<keel::f64>(dstF.as_mut_ref(), H, W),
            scratch.allocator());
        estOut = res.value_or(0.0);
        jOut = detail::fromDoubleBufferWideClass(Dims(H, W), dstF.as_ref(), outT, mr);
    }

    if (!outs.empty()) outs[0] = keel::move(jOut);
    if (outs.size() >= 2u) outs[1] = Value::scalar(estOut, mr);
}

Value stdfilt(const Value &I, const Value &nhood, keel::Allocator *mr)
{
    internal::requireImageClass(I, "stdfilt", "I", 1, internal::ImgClasses::FloatIntLog);
    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    const bool is3d = I.dims().is3D() || (!nhood.isEmpty() && nhood.dims().is3D());
    const keel::usize P = I.dims().is3D() ? I.dims().pages() : 1u;
    const Dims dimsOut = is3d ? Dims(H, W, P) : Dims(H, W);
    const keel::usize N = H * W * P;
    Value out = Value::forDims(dimsOut, ValueType::DOUBLE, mr);
    if (N == 0u) return out;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::usize domH = 0u, domW = 0u, domD = 1u;
    keel::Array<keel::u8> dom = unpackDomain3(nhood, I.dims().is3D(), domH, domW, domD,
                                              "stdfilt", scratch.allocator());

    const auto srcF = coerce::viewDouble(I, scratch);
    if (is3d) {
        keel::discard(stem::image::stdfilt_3d(
            keel::VolRef<keel::f64>(srcF, H, W, P),
            keel::VolRef<keel::u8>(dom.as_ref(), domH, domW, domD),
            keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), N), H, W, P),
            scratch.allocator()));
    } else {
        keel::discard(stem::image::stdfilt_2d(
            keel::MatRef<keel::f64>(srcF, H, W),
            keel::MatRef<keel::u8>(dom.as_ref(), domH, domW),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), N), H, W),
            scratch.allocator()));
    }
    return out;
}

Value rangefilt(const Value &I, const Value &nhood, keel::Allocator *mr)
{
    internal::requireImageClass(I, "rangefilt", "I", 1, internal::ImgClasses::FloatIntLog);
    if (I.type() == ValueType::LOGICAL)
        return internal::castResultToClass(
            rangefilt(internal::coerceToDoubleImage(I, mr), nhood, mr),
            ValueType::LOGICAL, mr);

    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    const bool is3d = I.dims().is3D() || (!nhood.isEmpty() && nhood.dims().is3D());
    const keel::usize P = I.dims().is3D() ? I.dims().pages() : 1u;
    const Dims dimsOut = is3d ? Dims(H, W, P) : Dims(H, W);
    const keel::usize N = H * W * P;
    const ValueType outT = (I.type() == ValueType::INT16) ? ValueType::UINT16 : I.type();
    if (N == 0u) return Value::forDims(dimsOut, outT, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::usize domH = 0u, domW = 0u, domD = 1u;
    keel::Array<keel::u8> dom = unpackDomain3(nhood, I.dims().is3D(), domH, domW, domD,
                                              "rangefilt", scratch.allocator());
    const auto srcF = coerce::viewDouble(I, scratch);
    auto run = [&](keel::MutArrayRef<keel::f64> dstRef) {
        if (is3d) {
            keel::discard(stem::image::rangefilt_3d(
                keel::VolRef<keel::f64>(srcF, H, W, P),
                keel::VolRef<keel::u8>(dom.as_ref(), domH, domW, domD),
                keel::MutVolRef<keel::f64>(dstRef, H, W, P), scratch.allocator()));
        } else {
            keel::discard(stem::image::rangefilt_2d(
                keel::MatRef<keel::f64>(srcF, H, W),
                keel::MatRef<keel::u8>(dom.as_ref(), domH, domW),
                keel::MutMatRef<keel::f64>(dstRef, H, W), scratch.allocator()));
        }
    };

    if (outT == ValueType::DOUBLE) {
        Value out = Value::forDims(dimsOut, ValueType::DOUBLE, mr);
        run(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), N));
        return out;
    }

    keel::Array<keel::f64> dstF(N, scratch.allocator());
    run(dstF.as_mut_ref());
    return detail::fromDoubleBufferStdClass(dimsOut, dstF.as_ref(), outT, mr);
}

Value entropyfilt(const Value &I, const Value &nhood, keel::Allocator *mr)
{
    internal::requireImageClass(I, "entropyfilt", "I", 1, internal::ImgClasses::FloatIntNoI16);
    internal::requireNonemptyImage(I, "entropyfilt", "I", 1);
    const bool isLogical = (I.type() == ValueType::LOGICAL);
    const keel::i32 nbins = isLogical ? 2 : 256;
    Value Iu = (isLogical || I.type() == ValueType::UINT8) ? I : detail::im2uint8(I, mr);

    const keel::usize H = Iu.dims().rows();
    const keel::usize W = Iu.dims().cols();
    const keel::usize N = H * W;
    Value out = Value::matrix(H, W, ValueType::DOUBLE, mr);
    if (N == 0u) return out;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::usize domH = 0u, domW = 0u;
    keel::Array<keel::u8> dom = unpackDomain(nhood, 9u, domH, domW, "entropyfilt", scratch.allocator());

    const keel::u8 *src = isLogical ? Iu.logicalSpan().data() : Iu.data<keel::u8>();
    keel::discard(stem::image::entropyfilt_2d(
        keel::MatRef<keel::u8>(keel::ArrayRef<keel::u8>(src, N), H, W), nbins,
        keel::MatRef<keel::u8>(dom.as_ref(), domH, domW),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), N), H, W),
        scratch.allocator()));
    return out;
}

Value ordfilt2(const Value &A, const Value &orderVal, const Value &domainIn,
               const Value &sOrPadopt, const Value &padoptArg, keel::Allocator *mr)
{
    const keel::i32 nth = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(orderVal, 2, "order", "ordfilt2"), 2, "order", "ordfilt2");
    Value domain = domainIn;
    if (domain.numel() == 1u) {
        const keel::i32 n = argcheck::expectedPositiveInteger(
            argcheck::expectedReal(domain, 3, "domain", "ordfilt2"), 3, "domain", "ordfilt2");
        const keel::usize nn = keel::as<keel::usize>(n);
        domain = Value::matrix(nn, nn, ValueType::LOGICAL, mr);
        keel::fill(keel::MutArrayRef<keel::u8>(domain.logicalSpanMut().data(), nn * nn), keel::u8{1});
    }

    Value S;
    detail::PadMode pad = detail::PadMode::Constant;
    keel::f64 padValue = 0.0;
    auto parseOpt = [&](const Value &a) {
        if (a.isUnset() || a.isEmpty()) return;
        if (a.isText()) {
            const keel::String s = a.toString();
            if      (s == "replicate") pad = detail::PadMode::Replicate;
            else if (s == "symmetric") pad = detail::PadMode::Symmetric;
            else if (s == "circular")  pad = detail::PadMode::Circular;
            else throw Error("ordfilt2: unknown padding mode",
                             0, 0, "ordfilt2", "", "numkit:ordfilt2:pad");
        } else if (a.numel() == 1u) {
            pad = detail::PadMode::Constant;
            padValue = a.toScalar();
        } else if (a.dims().rows() == domain.dims().rows() &&
                   a.dims().cols() == domain.dims().cols()) {
            S = a;
        } else {
            throw Error("ordfilt2: unrecognized argument shape",
                        0, 0, "ordfilt2", "", "numkit:ordfilt2:arg");
        }
    };
    parseOpt(sOrPadopt);
    parseOpt(padoptArg);

    return ordfilt2Core(A, nth, domain, S, pad, padValue, mr);
}

void wiener2(const Value &I, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs,
             keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 4u, "wiener2");
    keel::usize nh = 3u, nw = 3u;
    keel::f64 noise = keel::kNaN;
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (!opts.empty() && !opts[0].isEmpty()) {
        if (!opts[0].isNumeric())
            throw Error("wiener2: neighborhood size or noise must be numeric",
                        0, 0, "wiener2", "", "numkit:wiener2:badArg");
        if (opts[0].numel() == 1u) {
            noise = opts[0].toScalar();
        } else if (opts[0].numel() >= 2u) {
            const auto nv = coerce::viewDouble(opts[0], scratch);
            nh = keel::as<keel::usize>(nv[0]);
            nw = keel::as<keel::usize>(nv[1]);
        }
    }
    if (opts.size() >= 2u && !opts[1].isEmpty())
        noise = opts[1].toScalar();

    if (I.dims().ndim() > 2u)
        throw Error("wiener2: input must be 2-D",
                    0, 0, "wiener2", "", "numkit:wiener2:expected2D");
    const ValueType cls = I.type();
    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    const keel::usize N = H * W;
    Value out;
    keel::f64 noiseOut = 0.0;

    if (N == 0u) {
        out = Value::matrix(H, W, cls, mr);
    } else {
        Value Id = (cls == ValueType::DOUBLE) ? I : detail::im2double(I, mr);
        if (Id.type() != ValueType::DOUBLE)
            Id = detail::im2double(Id, mr);

        Value outD = Value::matrix(H, W, ValueType::DOUBLE, mr);
        const auto noiseRes = stem::image::wiener2_2d(
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(Id.data<keel::f64>(), N), H, W), nh, nw, noise,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(outD.dataMut<keel::f64>(), N), H, W),
            scratch.allocator());
        noiseOut = noiseRes.value_or(0.0);

        if (cls == ValueType::DOUBLE)      out = keel::move(outD);
        else if (cls == ValueType::SINGLE) out = fromBuffer(Dims(H, W), outD.span<keel::f64>(), ValueType::SINGLE, mr);
        else if (cls == ValueType::UINT8)  out = detail::im2uint8(outD, mr);
        else if (cls == ValueType::UINT16) out = detail::im2uint16(outD, mr);
        else if (cls == ValueType::INT16)  out = im2int16(outD, mr);
        else                               out = keel::move(outD);
    }

    if (!outs.empty()) outs[0] = keel::move(out);
    if (outs.size() > 1u) outs[1] = Value::scalar(noiseOut, mr);
}

Value nlfilter(const Value &A, const Value &arg2, const Value &arg3,
               keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    bool indexed = false;
    const Value *nhPtr = &arg2;
    const Value *fnPtr = &arg3;
    keel::ArrayRef<Value> extra = opts;
    if (arg2.isText()) {
        const keel::String s = arg2.toString();
        if (!s.as_ref().equals_ignore_ascii_case("indexed"))
            throw Error(keel::format("nlfilter: unknown literal '{}' (expected 'indexed')", s),
                        0, 0, "nlfilter", "", "numkit:nlfilter:badLiteral");
        if (opts.empty())
            throw Error("nlfilter: requires (A, [m n], fun) or (A, 'indexed', [m n], fun)",
                        0, 0, "nlfilter", "", "numkit:nlfilter:nargin");
        indexed = true;
        nhPtr = &arg3;
        fnPtr = &opts[0];
        extra = opts.slice(1u);
    }

    const Value &nh = *nhPtr;
    const Value &fn = *fnPtr;
    if (!nh.isNumeric() || nh.numel() != 2u)
        throw Error("nlfilter: neighbourhood must be a 2-element numeric vector",
                    0, 0, "nlfilter", "", "numkit:nlfilter:nhood");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto nhv = coerce::viewDouble(nh, scratch);
    const keel::usize m = keel::as<keel::usize>(nhv[0]);
    const keel::usize n = keel::as<keel::usize>(nhv[1]);
    if (nhv[0] < 1.0 || nhv[1] < 1.0 || m < 1u || n < 1u)
        throw Error("nlfilter: neighbourhood size must be positive",
                    0, 0, "nlfilter", "", "numkit:nlfilter:nhood");
    if (!fn.isFuncHandle())
        throw Error("nlfilter: 3rd argument must be a function handle",
                    0, 0, "nlfilter", "", "numkit:nlfilter:fun");
    PluginContext::requireContext(ctx, "nlfilter", mr);

    const auto &dA = A.dims();
    if (dA.is3D())
        throw Error("nlfilter: A must be a 2-D image", 0, 0, "nlfilter", "", "numkit:nlfilter:rank");
    const keel::usize H = dA.rows();
    const keel::usize W = dA.cols();
    if (H == 0u || W == 0u) return Value::matrix(H, W, A.type(), mr);

    const ValueType inT = A.type();
    const keel::f64 padval = (indexed && (inT == ValueType::DOUBLE || inT == ValueType::SINGLE))
        ? 1.0 : 0.0;
    const keel::usize Hpad = H + m - 1u;
    const keel::usize Wpad = W + n - 1u;

    keel::Array<keel::f64> aa(Hpad * Wpad, padval, scratch.allocator());
    keel::discard(stem::image::pad_2d_offset_f64(
        coerce::viewMatDouble(A, scratch), (m - 1u) / 2u, (n - 1u) / 2u, padval,
        keel::MutMatRef<keel::f64>(aa.as_mut_ref(), Hpad, Wpad)));

    Value window = Value::matrix(m, n, ValueType::DOUBLE, mr);
    const keel::MatRef<keel::f64> aaRef(aa.as_ref(), Hpad, Wpad);
    const keel::MutMatRef<keel::f64> winRef(keel::MutArrayRef<keel::f64>(window.dataMut<keel::f64>(), m * n), m, n);

    keel::Array<keel::f64> outBuf(H * W, 0.0, scratch.allocator());
    ValueType outT = ValueType::DOUBLE;
    bool haveFirst = false;

    keel::Array<keel::usize> linIdx(H * W, scratch.allocator());
    keel::iota(linIdx.as_mut_ref(), keel::usize{0u});
    keel::for_each(linIdx.as_ref(), [&](keel::usize idx) {
        const keel::usize r = idx % H;
        const keel::usize c = idx / H;
        keel::discard(stem::image::extract_2d_window_f64(aaRef, r, c, winRef));
        const auto res = ctx->callFunctionHandleWithExtra(fn, window, extra, 1u);
        if (res.empty() || res[0].numel() != 1u)
            throw Error("nlfilter: fun must return a scalar",
                        0, 0, "nlfilter", "", "numkit:nlfilter:funScalar");
        if (!haveFirst) {
            outT = res[0].type();
            haveFirst = true;
        }
        outBuf[idx] = res[0].toScalar();
    });

    return fromFunScalarBuffer(Dims{H, W}, outBuf.as_ref(), outT, mr);
}

Value colfilt(const Value &A, const Value &arg2, const Value &arg3, const Value &arg4,
              keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<Value> tail(scratch.allocator());
    tail.reserve(3u + opts.size());
    tail.push_back(arg2);
    tail.push_back(arg3);
    tail.push_back(arg4);
    keel::for_each(opts, [&](const Value &v) { tail.push_back(v); });

    bool indexed = false;
    keel::usize k = 0u;
    if (tail[0].isText()) {
        const keel::String s = tail[0].toString();
        if (!s.as_ref().equals_ignore_ascii_case("indexed"))
            throw Error(keel::format("colfilt: unknown literal '{}' (expected 'indexed')", s),
                        0, 0, "colfilt", "", "numkit:colfilt:badLiteral");
        indexed = true;
        k = 1u;
    }
    if (k + 2u >= tail.size())
        throw Error("colfilt: requires (A, [m n], block_type, fun)",
                    0, 0, "colfilt", "", "numkit:colfilt:nargin");

    const Value &nh = tail[k];
    if (!nh.isNumeric() || nh.numel() != 2u)
        throw Error("colfilt: neighbourhood must be a 2-element numeric vector",
                    0, 0, "colfilt", "", "numkit:colfilt:nhood");
    const auto nhv = coerce::viewDouble(nh, scratch);
    const keel::usize m = keel::as<keel::usize>(nhv[0]);
    const keel::usize n = keel::as<keel::usize>(nhv[1]);
    if (nhv[0] < 1.0 || nhv[1] < 1.0 || m < 1u || n < 1u)
        throw Error("colfilt: block size must be positive",
                    0, 0, "colfilt", "", "numkit:colfilt:nhood");

    keel::usize bi = k + 1u;
    if (!tail[bi].isText() && tail[bi].numel() == 2u
        && (bi + 2u) < tail.size() && tail[bi + 1u].isText()) {
        bi = bi + 1u;
    }
    if (bi + 1u >= tail.size())
        throw Error("colfilt: missing block_type and/or fun argument",
                    0, 0, "colfilt", "", "numkit:colfilt:nargin");
    if (!tail[bi].isText())
        throw Error("colfilt: block_type must be 'sliding' or 'distinct'",
                    0, 0, "colfilt", "", "numkit:colfilt:blockType");

    keel::String blockType = tail[bi].toString();
    if (blockType.empty())
        throw Error("colfilt: block_type must be 'sliding' or 'distinct'",
                    0, 0, "colfilt", "", "numkit:colfilt:blockType");
    blockType.to_ascii_lower_in_place();
    const char first = blockType[0];
    if (first != 's' && first != 'd')
        throw Error("colfilt: block_type must be 'sliding' or 'distinct'",
                    0, 0, "colfilt", "", "numkit:colfilt:blockType");

    const Value &fn = tail[bi + 1u];
    if (!fn.isFuncHandle())
        throw Error("colfilt: fun must be a function handle",
                    0, 0, "colfilt", "", "numkit:colfilt:fun");
    PluginContext::requireContext(ctx, "colfilt", mr);
    const keel::ArrayRef<Value> extra = tail.as_ref().slice(bi + 2u);

    const auto &dA = A.dims();
    if (dA.is3D())
        throw Error("colfilt: A must be a 2-D image", 0, 0, "colfilt", "", "numkit:colfilt:rank");
    const keel::usize H = dA.rows();
    const keel::usize W = dA.cols();
    const ValueType inT = A.type();
    const keel::f64 padval = (indexed && (inT == ValueType::DOUBLE || inT == ValueType::SINGLE))
        ? 1.0 : 0.0;
    const keel::MatRef<keel::f64> srcMat = coerce::viewMatDouble(A, scratch);

    if (first == 's') {
        const keel::usize Hpad = H + m - 1u;
        const keel::usize Wpad = W + n - 1u;
        const keel::usize Ncol = H * W;

        keel::Array<keel::f64> aa(Hpad * Wpad, padval, scratch.allocator());
        keel::discard(stem::image::pad_2d_offset_f64(
            srcMat, (m - 1u) / 2u, (n - 1u) / 2u, padval,
            keel::MutMatRef<keel::f64>(aa.as_mut_ref(), Hpad, Wpad)));

        Value X = Value::matrix(m * n, Ncol, ValueType::DOUBLE, mr);
        if (m * n * Ncol > 0u)
            stem::image::im2col_sliding(aa.data(), X.dataMut<keel::f64>(), Hpad, Wpad, m, n);

        const auto res = ctx->callFunctionHandleWithExtra(fn, X, extra, 1u);
        if (res.empty() || res[0].numel() != Ncol)
            throw Error("colfilt: sliding fun must return a 1 x N row vector (one value per column)",
                        0, 0, "colfilt", "", "numkit:colfilt:funShape");
        const Value &r0 = res[0];
        const ValueType outT = r0.type();
        if (outT != ValueType::DOUBLE && outT != ValueType::SINGLE &&
            outT != ValueType::LOGICAL && !internal::isStdImageIntClass(outT) &&
            outT != ValueType::INT32)
            throw Error("colfilt: unsupported fun output class",
                        0, 0, "colfilt", "", "numkit:colfilt:outCls");
        return transformByElemWidthToDims(r0, Dims(H, W), mr, [](auto src, auto dst) {
            keel::copy_n(src.data(), keel::min(src.size(), dst.size()), dst.data());
        });
    }

    const keel::usize mpad = (H % m) ? (m - H % m) : 0u;
    const keel::usize npad = (W % n) ? (n - W % n) : 0u;
    const keel::usize Hpad = H + mpad;
    const keel::usize Wpad = W + npad;
    const keel::usize mblocks = Hpad / m;
    const keel::usize nblocks = Wpad / n;
    const keel::usize Ncol = mblocks * nblocks;

    keel::Array<keel::f64> aa(Hpad * Wpad, padval, scratch.allocator());
    keel::discard(stem::image::pad_2d_offset_f64(
        srcMat, 0u, 0u, padval,
        keel::MutMatRef<keel::f64>(aa.as_mut_ref(), Hpad, Wpad)));

    Value X = Value::matrix(m * n, Ncol, ValueType::DOUBLE, mr);
    if (m * n * Ncol > 0u)
        stem::image::im2col_distinct(aa.data(), X.dataMut<keel::f64>(), Hpad, Wpad, m, n);

    const auto res = ctx->callFunctionHandleWithExtra(fn, X, extra, 1u);
    if (res.empty() || res[0].numel() != m * n * Ncol)
        throw Error("colfilt: distinct fun must return a matrix of the same shape as its input (m*n x N)",
                    0, 0, "colfilt", "", "numkit:colfilt:funShape");
    const Value &r0 = res[0];
    const ValueType outT = r0.type();
    if (outT != ValueType::DOUBLE && outT != ValueType::SINGLE &&
        outT != ValueType::LOGICAL && !internal::isStdImageIntClass(outT) &&
        outT != ValueType::INT32)
        throw Error("colfilt: unsupported fun output class",
                    0, 0, "colfilt", "", "numkit:colfilt:outCls");

    return transformByElemWidthToDims(r0, Dims(H, W), mr, [&](auto src, auto dst) {
        stem::image::col2im_distinct(src.data(), dst.data(), H, W, m, n);
    });
}

Value im2col(const Value &A, const Value &blockSz, const Value &modeArg,
             const Value &padopt, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    bool indexed = false;
    const Value *blkPtr = &blockSz;
    const Value *modePtr = &modeArg;
    if (blockSz.isText()) {
        if (!blockSz.toString().as_ref().equals_ignore_ascii_case("indexed"))
            throw Error("im2col: expected 'indexed' or numeric block size",
                        0, 0, "im2col", "", "numkit:im2col:size");
        indexed = true;
        blkPtr = &modeArg;
        modePtr = &padopt;
    }

    const Value &blkVal = *blkPtr;
    if (!blkVal.isNumeric())
        throw Error("im2col: block size must be a numeric scalar or 2-vector",
                    0, 0, "im2col", "", "numkit:im2col:size");
    keel::i32 m = 0, n = 0;
    if (blkVal.numel() == 1u) {
        m = n = keel::as<keel::i32>(blkVal.toScalar());
    } else if (blkVal.numel() >= 2u) {
        const auto sv = coerce::viewDouble(blkVal, scratch);
        m = keel::as<keel::i32>(sv[0]);
        n = keel::as<keel::i32>(sv[1]);
    } else {
        throw Error("im2col: block size must be scalar or 2-vector",
                    0, 0, "im2col", "", "numkit:im2col:size");
    }

    keel::String modeStr = keel::String::from("sliding", scratch.allocator());
    if (!modePtr->isUnset() && !modePtr->isEmpty()) {
        if (!modePtr->isText())
            throw Error("im2col: block_type must be 'sliding' or 'distinct'",
                        0, 0, "im2col", "", "numkit:im2col:type");
        modeStr = modePtr->toString();
    }
    const keel::StringRef blockType = modeStr.as_ref();

    internal::requireImageClassAllowComplex(A, "im2col", "A", 1,
                                            internal::ImgClasses::FloatIntLog);
    if (m <= 0 || n <= 0)
        throw Error("im2col: block size must be positive", 0, 0, "im2col", "", "numkit:im2col:size");
    if (blockType != "sliding" && !blockType.empty() && blockType != "distinct")
        throw Error("im2col: block_type must be 'sliding' or 'distinct'",
                    0, 0, "im2col", "", "numkit:im2col:type");

    const keel::usize H = A.dims().rows();
    const keel::usize W = A.dims().cols();
    const ValueType T = A.type();
    const keel::usize mu = keel::as<keel::usize>(m);
    const keel::usize nu = keel::as<keel::usize>(n);
    const keel::usize outH = mu * nu;
    const bool sliding = (blockType == "sliding" || blockType.empty());
    const keel::usize outW = sliding
        ? ((mu > H || nu > W) ? 0u : (H - mu + 1u) * (W - nu + 1u))
        : (((H + mu - 1u) / mu) * ((W + nu - 1u) / nu));

    if (outH == 0u || outW == 0u)
        return Value::matrix(outH, 0u, ValueType::DOUBLE, mr);
    if (T != ValueType::COMPLEX && T != ValueType::COMPLEX_SINGLE && T != ValueType::DOUBLE &&
        T != ValueType::SINGLE && T != ValueType::LOGICAL && !internal::isStdImageIntClass(T))
        throw Error("im2col: unsupported class", 0, 0, "im2col", "", "numkit:im2col:badtype");

    const bool fillOne = indexed && !sliding && (T == ValueType::DOUBLE || T == ValueType::SINGLE);
    if (fillOne) {
        Value out = Value::matrix(outH, outW, T, mr);
        if (T == ValueType::DOUBLE) {
            keel::fill(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), outH * outW), 1.0);
            stem::image::im2col_distinct(A.data<keel::f64>(), out.dataMut<keel::f64>(), H, W, mu, nu);
        } else {
            keel::fill(keel::MutArrayRef<keel::f32>(out.dataMut<keel::f32>(), outH * outW), 1.0f);
            stem::image::im2col_distinct(A.data<keel::f32>(), out.dataMut<keel::f32>(), H, W, mu, nu);
        }
        return out;
    }
    return transformByElemWidthToDims(A, Dims(outH, outW), mr, [&](auto src, auto dst) {
        using Elem = typename decltype(dst)::value_type;
        if (sliding) {
            stem::image::im2col_sliding(src.data(), dst.data(), H, W, mu, nu);
        } else {
            keel::fill(dst, Elem{});
            stem::image::im2col_distinct(src.data(), dst.data(), H, W, mu, nu);
        }
    });
}

Value col2im(const Value &B, const Value &blockSz, const Value &matSz,
             keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!blockSz.isNumeric() || blockSz.numel() < 1u)
        throw Error("col2im: block size must be a non-empty numeric vector",
                    0, 0, "col2im", "", "numkit:col2im:size");
    const auto bv = coerce::viewDouble(blockSz, scratch);
    const keel::i32 m = keel::as<keel::i32>(bv[0]);
    const keel::i32 n = (bv.size() >= 2u) ? keel::as<keel::i32>(bv[1]) : m;

    if (!matSz.isNumeric() || matSz.numel() < 1u)
        throw Error("col2im: image size must be a non-empty numeric vector",
                    0, 0, "col2im", "", "numkit:col2im:size");
    const auto sv = coerce::viewDouble(matSz, scratch);
    const keel::i32 mm = keel::as<keel::i32>(sv[0]);
    const keel::i32 nn = (sv.size() >= 2u) ? keel::as<keel::i32>(sv[1]) : mm;

    keel::String modeStr = keel::String::from("sliding", scratch.allocator());
    if (!opts.empty() && opts[0].isText())
        modeStr = opts[0].toString();
    const keel::StringRef blockType = modeStr.as_ref();

    if (m <= 0 || n <= 0 || mm <= 0 || nn <= 0)
        throw Error("col2im: dimensions must be positive", 0, 0, "col2im", "", "numkit:col2im:size");
    if (blockType != "sliding" && !blockType.empty() && blockType != "distinct")
        throw Error("col2im: block_type must be 'sliding' or 'distinct'",
                    0, 0, "col2im", "", "numkit:col2im:type");

    const keel::usize MM = keel::as<keel::usize>(mm);
    const keel::usize NN = keel::as<keel::usize>(nn);
    const keel::usize mu = keel::as<keel::usize>(m);
    const keel::usize nu = keel::as<keel::usize>(n);
    const ValueType T = B.type();

    if (blockType == "sliding" || blockType.empty()) {
        if (mu > MM || nu > NN)
            throw Error("col2im(sliding): block larger than output image",
                        0, 0, "col2im", "", "numkit:col2im:size");
        const keel::usize Hp = MM - mu + 1u;
        const keel::usize Wp = NN - nu + 1u;
        if (B.numel() != Hp * Wp)
            throw Error("col2im(sliding): B size mismatch — expected 1 x (mm-m+1)*(nn-n+1)",
                        0, 0, "col2im", "", "numkit:col2im:nelems");
        if (T != ValueType::DOUBLE && T != ValueType::SINGLE &&
            T != ValueType::LOGICAL && !internal::isStdImageIntClass(T))
            throw Error("col2im: unsupported class", 0, 0, "col2im", "", "numkit:col2im:badtype");
        return transformByElemWidthToDims(B, Dims(Hp, Wp), mr, [](auto src, auto dst) {
            keel::copy_n(src.data(), src.size(), dst.data());
        });
    }

    const keel::usize Hb = (MM + mu - 1u) / mu;
    const keel::usize Wb = (NN + nu - 1u) / nu;
    const keel::usize expRows = mu * nu;
    const keel::usize expCols = Hb * Wb;
    if (B.dims().rows() != expRows || B.dims().cols() != expCols)
        throw Error("col2im(distinct): B shape mismatch — expected m*n x ceil(mm/m)*ceil(nn/n)",
                    0, 0, "col2im", "", "numkit:col2im:shape");

    if (MM == 0u || NN == 0u) return Value::matrix(MM, NN, T, mr);
    if (T != ValueType::DOUBLE && T != ValueType::SINGLE &&
        T != ValueType::LOGICAL && !internal::isStdImageIntClass(T))
        throw Error("col2im: unsupported class", 0, 0, "col2im", "", "numkit:col2im:badtype");

    return transformByElemWidthToDims(B, Dims(MM, NN), mr, [&](auto src, auto dst) {
        stem::image::col2im_distinct(src.data(), dst.data(), MM, NN, mu, nu);
    });
}

Value imbilatfilt(const Value &I, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    internal::requireImageClass(I, "imbilatfilt", "I", 1, internal::ImgClasses::FloatInt);
    if (I.dims().ndim() > 3 || (I.dims().is3D() && I.dims().pages() != 3u))
        throw Error("imbilatfilt: I must be 2-D grayscale or M x N x 3 RGB image",
                    0, 0, "imbilatfilt", "", "numkit:imbilatfilt:dim");

    const keel::f64 rng = internal::classDynamicRange(I.type());
    keel::f64 degreeOfSmoothing = 0.01 * rng * rng;
    keel::f64 spatialSigma = 1.0;
    keel::i32 nhoodSize = -1;
    stem::image::PadMode padMode = stem::image::PadMode::Replicate;
    keel::f64 padValue = 0.0;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    argcheck::ArgParser ap(opts, "imbilatfilt", 2);
    if (const Value *dosV = ap.consumePositionalNonText()) {
        if (!dosV->isEmpty()) degreeOfSmoothing = dosV->toScalar();
    }
    if (const Value *sigV = ap.consumePositionalNonText()) {
        if (!sigV->isEmpty()) spatialSigma = sigV->toScalar();
    }
    ap.forEachRawNvPair([&](keel::StringRef name, const Value &val,
                            keel::i32 /*kp*/, keel::i32 valPos) {
        if (name.equals_ignore_ascii_case("neighborhoodsize")) {
            if (!val.isNumeric() || val.isComplex())
                throw Error("imbilatfilt: NeighborhoodSize must be a positive odd integer",
                            0, 0, "imbilatfilt", "", "numkit:imbilatfilt:nhood");
            if (val.numel() == 1u) {
                nhoodSize = argcheck::expectedPositiveInteger(
                    argcheck::expectedReal(val, valPos, "NeighborhoodSize", "imbilatfilt"),
                    valPos, "NeighborhoodSize", "imbilatfilt");
            } else if (val.numel() == 2u) {
                const auto vv = coerce::viewDouble(val, scratch);
                const keel::i32 n0 = argcheck::expectedPositiveInteger(vv[0], valPos, "NeighborhoodSize", "imbilatfilt");
                const keel::i32 n1 = argcheck::expectedPositiveInteger(vv[1], valPos, "NeighborhoodSize", "imbilatfilt");
                if (n0 != n1)
                    throw Error("imbilatfilt: NeighborhoodSize must be scalar or [k k]",
                                0, 0, "imbilatfilt", "", "numkit:imbilatfilt:nhoodNonsq");
                nhoodSize = n0;
            } else {
                throw Error("imbilatfilt: NeighborhoodSize must be scalar or 2-element vector",
                            0, 0, "imbilatfilt", "", "numkit:imbilatfilt:nhood");
            }
            if ((nhoodSize % 2) == 0)
                throw Error("imbilatfilt: NeighborhoodSize must be odd",
                            0, 0, "imbilatfilt", "", "numkit:imbilatfilt:nhoodEven");
        } else if (name.equals_ignore_ascii_case("padding")) {
            if (val.isText()) {
                const keel::String ps = val.toString();
                if (ps.equals_ignore_ascii_case("replicate")) {
                    padMode = stem::image::PadMode::Replicate;
                } else if (ps.equals_ignore_ascii_case("symmetric")) {
                    padMode = stem::image::PadMode::Symmetric;
                } else {
                    throw Error("imbilatfilt: unsupported Padding string",
                                0, 0, "imbilatfilt", "", "numkit:imbilatfilt:badPad");
                }
            } else if (val.isNumeric() && !val.isComplex() && val.isScalar()) {
                padMode = stem::image::PadMode::Constant;
                padValue = val.toScalar();
            } else {
                throw Error("imbilatfilt: Padding must be scalar, 'replicate', or 'symmetric'",
                            0, 0, "imbilatfilt", "", "numkit:imbilatfilt:badPad");
            }
        } else {
            throw Error(keel::format("imbilatfilt: unknown option '{}'", name),
                        0, 0, "imbilatfilt", "", "numkit:imbilatfilt:unknownNv");
        }
    }, "badNv", "badNv");

    if (!keel::is_finite(degreeOfSmoothing) || !(degreeOfSmoothing > 0.0))
        throw Error("imbilatfilt: degreeOfSmoothing must be > 0",
                    0, 0, "imbilatfilt", "", "numkit:imbilatfilt:dos");
    if (!(spatialSigma > 0.0)) spatialSigma = 1.0;

    if (nhoodSize < 0) {
        const keel::i32 half = keel::max(1, keel::as<keel::i32>(keel::ceil(2.0 * spatialSigma)));
        nhoodSize = 2 * half + 1;
    }

    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    const bool isRgb = I.dims().is3D();
    const keel::usize N = I.numel();
    const Dims outDims = isRgb ? Dims(H, W, 3u) : Dims(H, W);
    if (N == 0u) return Value::forDims(outDims, I.type(), mr);

    if (keel::as<keel::usize>(nhoodSize) >= keel::min(H, W))
        throw Error(keel::format("imbilatfilt: NeighborhoodSize (window {}) "
                                 "must be smaller than the image (min dimension {}).",
                                 nhoodSize, keel::min(H, W)),
                    0, 0, "imbilatfilt", "", "numkit:imbilatfilt:nhoodTooBig");

    const auto srcF = coerce::viewDouble(I, scratch);
    if (I.type() == ValueType::DOUBLE) {
        Value out = Value::forDims(outDims, ValueType::DOUBLE, mr);
        keel::MutArrayRef<keel::f64> outRef(out.dataMut<keel::f64>(), N);
        if (isRgb) {
            keel::discard(stem::image::imbilatfilt_rgb_ex(
                keel::VolRef<keel::f64>(srcF, H, W, 3u), degreeOfSmoothing, spatialSigma,
                nhoodSize, padMode, padValue, keel::MutVolRef<keel::f64>(outRef, H, W, 3u),
                scratch.allocator()));
        } else {
            keel::discard(stem::image::imbilatfilt_2d_ex(
                keel::MatRef<keel::f64>(srcF, H, W), degreeOfSmoothing, spatialSigma,
                nhoodSize, padMode, padValue, keel::MutMatRef<keel::f64>(outRef, H, W),
                scratch.allocator()));
        }
        return out;
    }

    keel::Array<keel::f64> dstF(N, scratch.allocator());
    if (isRgb) {
        keel::discard(stem::image::imbilatfilt_rgb_ex(
            keel::VolRef<keel::f64>(srcF, H, W, 3u), degreeOfSmoothing, spatialSigma,
            nhoodSize, padMode, padValue, keel::MutVolRef<keel::f64>(dstF.as_mut_ref(), H, W, 3u),
            scratch.allocator()));
    } else {
        keel::discard(stem::image::imbilatfilt_2d_ex(
            keel::MatRef<keel::f64>(srcF, H, W), degreeOfSmoothing, spatialSigma,
            nhoodSize, padMode, padValue, keel::MutMatRef<keel::f64>(dstF.as_mut_ref(), H, W),
            scratch.allocator()));
    }
    return detail::fromDoubleBufferTruncClass(outDims, dstF.as_ref(), I.type(), mr);
}

} // namespace numkit::image

// toolboxes/image/src/texture/texture.cpp
//
// Texture Analysis — graycomatrix + graycoprops delegating to stem::image.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <stem/image.h>
#include <keel/memory.h>
#include <numkit/image.hpp>
#include <numkit/value/arg_parser.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>
#include "texture_detail.hpp"

namespace numkit::image {
namespace {

void graycomatrixCompute(const Value &I, keel::i32 numLevels, keel::ArrayRef<keel::i32> offR,
                         keel::ArrayRef<keel::i32> offC, keel::f64 gLow, keel::f64 gHigh,
                         bool symmetric, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (numLevels < 2)
        throw Error("graycomatrix: NumLevels must be >= 2",
                    0, 0, "graycomatrix", "", "numkit:graycomatrix:badLevels");
    const auto &d = I.dims();
    if (d.ndim() > 2)
        throw Error("graycomatrix: 2-D grayscale input only",
                    0, 0, "graycomatrix", "", "numkit:graycomatrix:unsupportedShape");
    if (gLow >= gHigh)
        throw Error("graycomatrix: GrayLimits[1] must exceed GrayLimits[0]",
                    0, 0, "graycomatrix", "", "numkit:graycomatrix:badLimits");

    const keel::usize R = d.rows();
    const keel::usize C = d.cols();
    const keel::usize nl = keel::as<keel::usize>(numLevels);
    const keel::usize noff = offR.size();
    const Dims gDims = (noff > 1u) ? Dims(nl, nl, noff) : Dims(nl, nl);
    Value G = Value::forDims(gDims, ValueType::DOUBLE, mr);
    const bool wantSI = (outs.size() >= 2u);
    Value SI = wantSI ? Value::matrix(R, C, ValueType::DOUBLE, mr) : Value();

    if (R > 0u && C > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::MutMatRef<keel::f64> siRef = wantSI
            ? keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(SI.dataMut<keel::f64>(), R * C), R, C)
            : keel::MutMatRef<keel::f64>{};
        keel::discard(stem::image::graycomatrix_multi(
            coerce::viewMatDouble(I, scratch), numLevels, offR, offC, gLow, gHigh, symmetric,
            keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(G.dataMut<keel::f64>(), nl * nl * noff), nl, nl, noff),
            siRef, scratch.allocator()));
    }
    if (!outs.empty()) outs[0] = keel::move(G);
    if (wantSI) outs[1] = keel::move(SI);
}

Value graycopropsCompute(const Value &G, const Value &p1, const Value &p2, const Value &p3,
                         keel::Allocator *mr)
{
    const auto &d = G.dims();
    if (d.rows() != d.cols() || d.rows() == 0)
        throw Error("graycoprops: GLCM must be square and non-empty",
                    0, 0, "graycoprops", "", "numkit:graycoprops:badShape");

    bool wCon = false, wCor = false, wEne = false, wHom = false;
    keel::Array<keel::String> reqOrder(mr);
    auto addProp = [&](keel::StringRef raw) {
        keel::String lo = keel::String::from(raw);
        lo.to_ascii_lower_in_place();
        auto pushUnique = [&](keel::StringRef canon, bool &flag) {
            if (!flag) {
                flag = true;
                reqOrder.push_back(keel::String::from(canon, mr));
            }
        };
        if      (lo == "all")         { pushUnique("Contrast", wCon); pushUnique("Correlation", wCor); pushUnique("Energy", wEne); pushUnique("Homogeneity", wHom); }
        else if (lo == "contrast")    pushUnique("Contrast", wCon);
        else if (lo == "correlation") pushUnique("Correlation", wCor);
        else if (lo == "energy")      pushUnique("Energy", wEne);
        else if (lo == "homogeneity") pushUnique("Homogeneity", wHom);
        else throw Error(keel::format("graycoprops: unknown property '{}'", raw),
                         0, 0, "graycoprops", "", "numkit:graycoprops:badProperty");
    };

    const Value args[3] = {p1, p2, p3};
    bool anyArg = false;
    keel::for_each(keel::ArrayRef<Value>(args, 3u), [&](const Value &a) {
        if (a.isUnset() || a.isEmpty()) return;
        anyArg = true;
        if (a.isChar()) {
            addProp(a.toString().as_ref());
        } else if (a.isString()) {
            keel::ArenaTemp sc = keel::get_scratch(mr);
            keel::Array<keel::usize> idxs(a.numel(), 0u, sc.allocator());
            keel::iota(idxs, keel::usize{0});
            keel::for_each(idxs, [&](keel::usize i) { addProp(strings::elemRef(a, i)); });
        } else if (a.isCell()) {
            keel::for_each(cells::items(a).as_ref(), [&](const Value &c) {
                if (!c.isText())
                    throw Error("graycoprops: property names must be strings",
                                0, 0, "graycoprops", "", "numkit:graycoprops:badProperty");
                addProp(c.toString().as_ref());
            });
        } else {
            throw Error("graycoprops: invalid property argument",
                        0, 0, "graycoprops", "", "numkit:graycoprops:badProperty");
        }
    });
    if (!anyArg) addProp("all");

    const keel::usize L = d.rows();
    const keel::usize P = d.is3D() ? d.pages() : 1u;
    const keel::usize sliceSz = L * L;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto gRef = coerce::viewDouble(G, scratch);

    Value out = structs::create(mr);
    Value vCon = Value::matrix(1u, P, ValueType::DOUBLE, mr);
    Value vCor = Value::matrix(1u, P, ValueType::DOUBLE, mr);
    Value vEne = Value::matrix(1u, P, ValueType::DOUBLE, mr);
    Value vHom = Value::matrix(1u, P, ValueType::DOUBLE, mr);

    keel::Array<keel::usize> pIdx(P, 0u, scratch.allocator());
    keel::iota(pIdx, keel::usize{0});
    keel::for_each(pIdx, [&](keel::usize k) {
        const auto res = stem::image::graycoprops(
            keel::MatRef<keel::f64>(gRef.slice(k * sliceSz, sliceSz), L, L));
        if (!res.is_ok())
            throw Error("graycoprops: GLCM has zero total mass",
                        0, 0, "graycoprops", "", "numkit:graycoprops:zeroSum");
        vCon.dataMut<keel::f64>()[k] = res->contrast;
        vCor.dataMut<keel::f64>()[k] = res->correlation;
        vEne.dataMut<keel::f64>()[k] = res->energy;
        vHom.dataMut<keel::f64>()[k] = res->homogeneity;
    });

    keel::for_each(reqOrder, [&](const keel::String &nm) {
        if      (nm == "Contrast")    structs::setField(out, 0u, "Contrast", vCon);
        else if (nm == "Correlation") structs::setField(out, 0u, "Correlation", vCor);
        else if (nm == "Energy")      structs::setField(out, 0u, "Energy", vEne);
        else if (nm == "Homogeneity") structs::setField(out, 0u, "Homogeneity", vHom);
    });
    return out;
}

} // namespace

void graycomatrix(const Value &I, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs,
                  keel::Allocator *mr)
{
    keel::i32 numLevels = (I.type() == ValueType::LOGICAL) ? 2 : 8;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> offR(1u, 0, scratch.allocator());
    keel::Array<keel::i32> offC(1u, 1, scratch.allocator());
    keel::f64 gLow = 0.0;
    keel::f64 gHigh = 0.0;
    bool limitsSet = false;
    bool symmetric = false;

    argcheck::ArgParser ap(opts, "graycomatrix", 2);
    ap.forEachRawNvPair([&](keel::StringRef key, const Value &v,
                            keel::i32 /*keyPos*/, keel::i32 valPos) {
        if (key.equals_ignore_ascii_case("NumLevels")) {
            numLevels = argcheck::expectedPositiveInteger(
                argcheck::expectedReal(v, valPos, "NumLevels", "graycomatrix"),
                valPos, "NumLevels", "graycomatrix");
        } else if (key.equals_ignore_ascii_case("Offset")) {
            if (!v.isNumeric() || v.dims().cols() != 2u || v.dims().rows() == 0u || v.dims().is3D()) {
                throw Error("graycomatrix: Offset must be a P-by-2 numeric matrix",
                            0, 0, "graycomatrix", "", "numkit:graycomatrix:badOffset");
            }
            const keel::usize P = v.dims().rows();
            const auto vd = coerce::viewDouble(v, scratch);
            offR.resize(P);
            offC.resize(P);
            keel::Array<keel::usize> pIdx(P, 0u, scratch.allocator());
            keel::iota(pIdx, keel::usize{0});
            keel::transform(pIdx, [&](keel::usize k) -> keel::i32 {
                return keel::as<keel::i32>(keel::round(vd[k]));
            }, offR);
            keel::transform(pIdx, [&](keel::usize k) -> keel::i32 {
                return keel::as<keel::i32>(keel::round(vd[P + k]));
            }, offC);
        } else if (key.equals_ignore_ascii_case("GrayLimits")) {
            if (v.isEmpty()) {
                data_gray_limits(I, gLow, gHigh);
                limitsSet = true;
            } else if (!v.isNumeric() || v.numel() < 2u) {
                throw Error("graycomatrix: GrayLimits must be a 2-element numeric vector",
                            0, 0, "graycomatrix", "", "numkit:graycomatrix:badLimits");
            } else {
                const auto vd = coerce::viewDouble(v, scratch);
                gLow = vd[0];
                gHigh = vd[1];
                limitsSet = true;
            }
        } else if (key.equals_ignore_ascii_case("Symmetric")) {
            symmetric = (v.toScalar() != 0.0);
        } else {
            throw Error(keel::format("graycomatrix: unknown NV-pair key '{}'", key),
                        0, 0, "graycomatrix", "", "numkit:graycomatrix:badNVKey");
        }
    }, "badNVName", "badNVName");

    if (!limitsSet) {
        default_gray_limits(I, gLow, gHigh);
    }
    graycomatrixCompute(I, numLevels, offR.as_ref(), offC.as_ref(), gLow, gHigh, symmetric, outs, mr);
}

Value graycoprops(const Value &G, const Value &p1, const Value &p2, const Value &p3, keel::Allocator *mr)
{
    return graycopropsCompute(G, p1, p2, p3, mr);
}

} // namespace numkit::image

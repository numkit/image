// toolboxes/image/src/texture/texture.cpp
//
// Texture Analysis — graycomatrix + graycoprops delegating to stem::image.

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
#include "texture_detail.hpp"

namespace numkit::image {
namespace {

Value graycomatrixCompute(const Value &I, keel::i32 numLevels, keel::i32 offR, keel::i32 offC,
                          keel::f64 gLow, keel::f64 gHigh, bool symmetric, keel::Allocator *mr)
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
    Value G = Value::matrix(nl, nl, ValueType::DOUBLE, mr);
    if (R == 0 || C == 0) return G;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    (void)stem::image::graycomatrix(
        I.viewMatDouble(scratch), numLevels, offR, offC, gLow, gHigh,
        symmetric,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(G.doubleDataMut(), nl * nl), nl, nl),
        scratch.allocator());
    return G;
}

Value graycopropsCompute(const Value &G, keel::Allocator *mr)
{
    const auto &d = G.dims();
    if (d.rows() != d.cols() || d.rows() == 0)
        throw Error("graycoprops: GLCM must be square and non-empty",
                    0, 0, "graycoprops", "", "numkit:graycoprops:badShape");

    const keel::usize L = d.rows();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto props_res = stem::image::graycoprops(keel::MatRef<keel::f64>(G.viewDouble(scratch), L, L));
    if (!props_res.is_ok())
        throw Error("graycoprops: GLCM has zero total mass",
                    0, 0, "graycoprops", "", "numkit:graycoprops:zeroSum");
    const auto &props = *props_res;

    Value out = Value::structure(mr);
    out.field("Contrast")    = Value::scalar(props.contrast, mr);
    out.field("Correlation") = Value::scalar(props.correlation, mr);
    out.field("Energy")      = Value::scalar(props.energy, mr);
    out.field("Homogeneity") = Value::scalar(props.homogeneity, mr);
    return out;
}

} // namespace

Value graycomatrix(const Value &I, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::i32 numLevels = (I.type() == ValueType::LOGICAL) ? 2 : 8;
    keel::i32 offR = 0;
    keel::i32 offC = 1;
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
            if (!v.isNumeric() || v.numel() < 2u) {
                throw Error("graycomatrix: Offset must be a 2-element numeric vector",
                            0, 0, "graycomatrix", "", "numkit:graycomatrix:badOffset");
            }
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const auto vd = v.viewDouble(scratch);
            offR = keel::as<keel::i32>(vd[0]);
            offC = keel::as<keel::i32>(vd[1]);
        } else if (key.equals_ignore_ascii_case("GrayLimits")) {
            if (v.isEmpty()) {
                data_gray_limits(I, gLow, gHigh);
                limitsSet = true;
            } else if (!v.isNumeric() || v.numel() < 2u) {
                throw Error("graycomatrix: GrayLimits must be a 2-element numeric vector",
                            0, 0, "graycomatrix", "", "numkit:graycomatrix:badLimits");
            } else {
                keel::ArenaTemp scratch = keel::get_scratch(mr);
                const auto vd = v.viewDouble(scratch);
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
    return graycomatrixCompute(I, numLevels, offR, offC, gLow, gHigh, symmetric, mr);
}

Value graycoprops(const Value &G, const Value &p1, const Value &p2, const Value &p3, keel::Allocator *mr)
{
    (void)p1;
    (void)p2;
    (void)p3;
    return graycopropsCompute(G, mr);
}

} // namespace numkit::image

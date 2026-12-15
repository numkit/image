// toolboxes/image/src/filter/imreducehaze.cpp
//
// Single-image dehazing via dark-channel prior, delegating numerical kernels
// to stem::image::dehaze.

#include <keel/arena.h>
#include <keel/algo.h>
#include <keel/math.h>
#include <keel/array.h>
#include <keel/core.h>
#include <stem/image.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/utf8.h>

#include <numkit/image.hpp>
#include "image_internal.hpp"
#include "type_gates.hpp"
#include <numkit/value/arg_parser.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>


namespace numkit::image {
namespace {

inline keel::String lower_str(keel::StringRef s)
{
    keel::String lo(s);
    lo.to_ascii_lower_in_place();
    return lo;
}

void to_single01_buf(const Value &A, keel::Array<keel::f32> &out, keel::Allocator *scratch)
{
    out.resize(A.numel());
    keel::ArenaTemp tmp = keel::get_scratch(scratch);
    keel::f64 scale = 1.0, offset = 0.0;
    internal::classToUnitScaleOffset(A.type(), scale, offset);
    stem::image::to_unit_f32(coerce::viewDouble(A, tmp), scale, offset, isFloatType(A.type()), out.as_mut_ref());
}

Value cast_back_f32(keel::ArrayRef<keel::f32> buf, const Dims &dims,
                    ValueType origClass, keel::Allocator *mr)
{
    if (origClass == ValueType::SINGLE) {
        Value out = Value::forDimsUninit(dims, ValueType::SINGLE, mr);
        stem::image::clamp01(buf, keel::MutArrayRef<keel::f32>(out.dataMut<keel::f32>(), buf.size()));
        return out;
    }
    if (origClass == ValueType::DOUBLE) {
        Value out = Value::forDimsUninit(dims, ValueType::DOUBLE, mr);
        stem::image::clamp01_to_f64(buf, keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), buf.size()));
        return out;
    }
    Value tmp = fromBuffer(dims, buf, ValueType::SINGLE, mr);
    if (origClass == ValueType::UINT16) return detail::im2uint16(tmp, mr);
    return detail::im2uint8(tmp, mr);
}

void checkImreducehazeArgs(const Value &I, keel::f64 amount,
                           keel::StringRef method,
                           keel::StringRef contrast_enhancement,
                           keel::f64 boost_amount,
                           keel::String &m_out, keel::String &ce_out,
                           bool &isRGB_out)
{
    if (!keel::is_finite(amount) || amount < 0.0 || amount > 1.0)
        throw Error("imreducehaze: amount must be in [0, 1]",
                    0, 0, "imreducehaze", "", "numkit:imreducehaze:amount");
    const auto &d = I.dims();
    if (d.rows() == 0 || d.cols() == 0)
        throw Error("imreducehaze: I must be non-empty",
                    0, 0, "imreducehaze", "", "numkit:imreducehaze:empty");
    const bool isRGB = (d.ndim() > 2u) && d.pages() == 3u;
    const bool isGray = (d.ndim() <= 2u) || d.pages() == 1u;
    if (!isRGB && !isGray)
        throw Error("imreducehaze: I must be H×W (grayscale) or H×W×3 (RGB)",
                    0, 0, "imreducehaze", "", "numkit:imreducehaze:shape");
    const ValueType origClass = I.type();
    if (origClass != ValueType::UINT8 && origClass != ValueType::UINT16
        && origClass != ValueType::SINGLE && origClass != ValueType::DOUBLE)
        throw Error("imreducehaze: I must be uint8 / uint16 / single / double",
                    0, 0, "imreducehaze", "", "numkit:imreducehaze:class");

    keel::String m = lower_str(method);
    if (m != "simpledcp" && m != "approxdcp")
        throw Error("imreducehaze: Method must be 'simpledcp' or 'approxdcp'",
                    0, 0, "imreducehaze", "", "numkit:imreducehaze:method");
    keel::String ce = lower_str(contrast_enhancement);
    if (ce != "global" && ce != "boost" && ce != "none")
        throw Error("imreducehaze: ContrastEnhancement must be 'global', "
                    "'boost', or 'none'",
                    0, 0, "imreducehaze", "",
                    "numkit:imreducehaze:contrastEnhancement");
    if (ce == "boost" && (boost_amount < 0.0 || boost_amount > 1.0
                          || !keel::is_finite(boost_amount)))
        throw Error("imreducehaze: BoostAmount must be in [0, 1]",
                    0, 0, "imreducehaze", "",
                    "numkit:imreducehaze:boostAmount");
    m_out = keel::move(m);
    ce_out = keel::move(ce);
    isRGB_out = isRGB;
}

Value imreducehazeCompute(const Value &I, keel::f64 amount,
                          keel::StringRef method,
                          const Value &atmospheric_light,
                          keel::StringRef contrast_enhancement,
                          keel::f64 boost_amount,
                          Value &t_out, Value &L_out,
                          keel::Allocator *mr)
{
    keel::String m, ce;
    bool isRGB = false;
    checkImreducehazeArgs(I, amount, method, contrast_enhancement, boost_amount,
                          m, ce, isRGB);
    const ValueType origClass = I.type();

    if (amount == 0.0) {
        t_out = Value::Empty;
        L_out = Value::Empty;
        return I;
    }

    const auto &d = I.dims();
    const keel::usize H = d.rows();
    const keel::usize W = d.cols();
    const keel::usize P = (d.ndim() > 2u) ? d.pages() : 1u;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f32> atm_override(scratch.allocator());
    if (!atmospheric_light.isEmpty()) {
        const keel::usize N = atmospheric_light.numel();
        if (isRGB && N != 3)
            throw Error("imreducehaze: AtmosphericLight must be a 3-element "
                        "vector for RGB input",
                        0, 0, "imreducehaze", "",
                        "numkit:imreducehaze:atmRGB");
        if (!isRGB && N != 1)
            throw Error("imreducehaze: AtmosphericLight must be a scalar for "
                        "grayscale input",
                        0, 0, "imreducehaze", "",
                        "numkit:imreducehaze:atmGray");
        atm_override.resize(P);
        coerce::copyAsSingle(atmospheric_light, atm_override.as_mut_ref());
    }

    keel::Array<keel::f32> in_buf(scratch.allocator());
    to_single01_buf(I, in_buf, scratch.allocator());
    keel::Array<keel::f32> out_buf(H * W * P, 0.0f, scratch.allocator());

    const auto dm = (m == "simpledcp") ? stem::image::DehazeMethod::SimpleDcp
                                       : stem::image::DehazeMethod::ApproxDcp;
    const auto dc = (ce == "global") ? stem::image::DehazeContrast::Global
                  : (ce == "boost")  ? stem::image::DehazeContrast::Boost
                                     : stem::image::DehazeContrast::None;

    stem::image::DehazeOptionsF32 opts{};
    opts.amount = keel::as<keel::f32>(amount);
    opts.method = dm;
    opts.atm_override = atm_override.as_ref();
    opts.contrast = dc;
    opts.boost_amount = keel::as<keel::f32>(boost_amount);

    keel::Array<keel::f32> t_buf(H * W, 0.0f, scratch.allocator());
    keel::Array<keel::f32> l_buf(P, 0.0f, scratch.allocator());

    keel::discard(stem::image::dehaze(
        keel::VolRef<keel::f32>(in_buf.as_ref(), H, W, P), opts,
        keel::MutVolRef<keel::f32>(out_buf.as_mut_ref(), H, W, P),
        keel::MutMatRef<keel::f32>(t_buf.as_mut_ref(), H, W),
        l_buf.as_mut_ref(),
        scratch.allocator()));

    t_out = fromBuffer(Dims{H, W}, t_buf.as_ref(), ValueType::DOUBLE, mr);
    L_out = fromBuffer(Dims{1, P}, l_buf.as_ref(), ValueType::DOUBLE, mr);

    return cast_back_f32(out_buf.as_ref(), d, origClass, mr);
}

} // namespace

void imreducehaze(const Value &I, keel::ArrayRef<Value> opts,
                  keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 10u, "imreducehaze");
    argcheck::ArgParser ap(opts, "imreducehaze", 2);

    keel::f64 amount = 1.0;
    if (const Value *a = ap.consumePositionalNonText()) {
        if (!a->isEmpty()) {
            if (!a->isScalar()) {
                throw Error("imreducehaze: amount must be a scalar",
                            0, 0, "imreducehaze", "", "numkit:imreducehaze:amount");
            }
            amount = a->toScalar();
        }
    }

    keel::String method = keel::String::from("simpledcp");
    Value atm = Value::Empty;
    keel::String ce = keel::String::from("global");
    keel::f64 boost = 0.1;
    bool boostExplicit = false;

    ap.forEachRawNvPair([&](keel::StringRef key, const Value &val) {
        if (key.equals_ignore_ascii_case("method")) {
            if (!argcheck::isTextScalar(val)) {
                throw Error("imreducehaze: Method must be a string",
                            0, 0, "imreducehaze", "", "numkit:imreducehaze:method");
            }
            method = val.toString();
        } else if (key.equals_ignore_ascii_case("atmosphericlight")) {
            atm = val;
        } else if (key.equals_ignore_ascii_case("contrastenhancement")) {
            if (!argcheck::isTextScalar(val)) {
                throw Error("imreducehaze: ContrastEnhancement must be a string",
                            0, 0, "imreducehaze", "", "numkit:imreducehaze:contrastEnhancement");
            }
            ce = val.toString();
        } else if (key.equals_ignore_ascii_case("boostamount")) {
            if (!val.isNumeric() || !val.isScalar()) {
                throw Error("imreducehaze: BoostAmount must be a scalar",
                            0, 0, "imreducehaze", "", "numkit:imreducehaze:boostAmount");
            }
            boost = val.toScalar();
            boostExplicit = true;
        } else {
            throw Error(keel::format("imreducehaze: unknown option '{}'", key),
                        0, 0, "imreducehaze", "", "numkit:imreducehaze:unknownNv");
        }
    }, "badNv", "badNv");

    if (boostExplicit && !ce.equals_ignore_ascii_case("boost")) {
        throw Error("imreducehaze: BoostAmount can only be specified when ContrastEnhancement is 'boost'",
                    0, 0, "imreducehaze", "", "numkit:imreducehaze:boostNotAllowed");
    }

    Value tOut, LOut;
    Value J = imreducehazeCompute(I, amount, method.as_ref(), atm,
                                  ce.as_ref(), boost, tOut, LOut, mr);
    if (!outs.empty()) {
        outs[0] = keel::move(J);
    }
    if (outs.size() >= 2u) {
        outs[1] = keel::move(tOut);
    }
    if (outs.size() >= 3u) {
        outs[2] = keel::move(LOut);
    }
}

} // namespace numkit::image

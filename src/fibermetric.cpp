// toolboxes/image/src/filter/fibermetric.cpp
//
// Multiscale Hessian-based vesselness filter (Frangi 1998),
// delegating 2D/3D Gaussian + Hessian eigenanalysis to stem::image.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <stem/image.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <numkit/image.hpp>
#include "type_gates.hpp"
#include <numkit/value/arg_parser.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::image {

namespace {

keel::f64 class_range(ValueType t)
{
    return internal::classDynamicRange(t);
}

Value fibermetricCompute(const Value &I, keel::ArrayRef<keel::f64> thickness_in,
                         keel::f64 structure_sensitivity, bool bright_polarity,
                         keel::Allocator *mr)
{
    const auto &d = I.dims();
    if (d.rows() < 2 || d.cols() < 2)
        throw Error("fibermetric: I must be 2-D or 3-D with all dims >= 2",
                    0, 0, "fibermetric", "", "numkit:fibermetric:shape");
    const bool is3d = d.is3D() && d.pages() > 1;
    if (is3d && d.pages() < 2)
        throw Error("fibermetric: 3-D input must have at least 2 slices",
                    0, 0, "fibermetric", "", "numkit:fibermetric:slices");

    static constexpr keel::f64 kDefaultThickness[6] = {4.0, 6.0, 8.0, 10.0, 12.0, 14.0};
    const keel::ArrayRef<keel::f64> thickness = thickness_in.empty()
        ? keel::ArrayRef<keel::f64>(kDefaultThickness, 6)
        : thickness_in;
    if (!stem::image::validate_positive_integers(thickness)) {
        throw Error("fibermetric: thickness must be a vector of positive integers",
                    0, 0, "fibermetric", "", "numkit:fibermetric:thickness");
    }

    keel::f64 c = structure_sensitivity;
    if (c <= 0.0) {
        c = (I.type() == ValueType::DOUBLE || I.type() == ValueType::SINGLE)
            ? 0.01
            : keel::round(0.01 * class_range(I.type()));
    }
    if (!keel::is_finite(c) || c <= 0.0)
        throw Error("fibermetric: StructureSensitivity must be > 0",
                    0, 0, "fibermetric", "", "numkit:fibermetric:sens");

    const keel::usize H = d.rows();
    const keel::usize W = d.cols();
    const keel::usize D = is3d ? d.pages() : 1u;
    const keel::usize N = H * W * D;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto in_buf = coerce::viewDouble(I, scratch);

    const ValueType outClass = (I.type() == ValueType::DOUBLE) ? ValueType::DOUBLE : ValueType::SINGLE;
    if (outClass == ValueType::DOUBLE) {
        Value out = is3d ? Value::matrix3d(H, W, D, ValueType::DOUBLE, mr)
                         : Value::matrix(H, W, ValueType::DOUBLE, mr);
        keel::MutArrayRef<keel::f64> od(out.dataMut<keel::f64>(), N);
        if (is3d) {
            keel::discard(stem::image::fibermetric_3d(
                keel::VolRef<keel::f64>(in_buf, H, W, D), thickness, c,
                bright_polarity, keel::MutVolRef<keel::f64>(od, H, W, D), scratch.allocator()));
        } else {
            keel::discard(stem::image::fibermetric_2d(
                keel::MatRef<keel::f64>(in_buf, H, W), thickness, c,
                bright_polarity, keel::MutMatRef<keel::f64>(od, H, W), scratch.allocator()));
        }
        return out;
    }

    keel::Array<keel::f64> out_buf(N, 0.0, scratch.allocator());
    if (is3d) {
        keel::discard(stem::image::fibermetric_3d(
            keel::VolRef<keel::f64>(in_buf, H, W, D), thickness, c,
            bright_polarity, keel::MutVolRef<keel::f64>(out_buf.as_mut_ref(), H, W, D),
            scratch.allocator()));
    } else {
        keel::discard(stem::image::fibermetric_2d(
            keel::MatRef<keel::f64>(in_buf, H, W), thickness, c,
            bright_polarity, keel::MutMatRef<keel::f64>(out_buf.as_mut_ref(), H, W),
            scratch.allocator()));
    }
    Dims outDims = is3d ? Dims{H, W, D} : Dims{H, W};
    return fromBuffer(outDims, out_buf.as_ref(), ValueType::SINGLE, mr);
}

} // namespace

Value fibermetric(const Value &I, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 6u, "fibermetric");
    argcheck::ArgParser ap(opts, "fibermetric", 2);

    keel::Array<keel::f64> thickness(mr);
    if (const Value *t = ap.consumePositionalNonText()) {
        if (!t->isEmpty()) {
            thickness = coerce::toDoubleArray(*t, mr);
        }
    }

    keel::f64 c = -1.0;
    bool bright = true;
    ap.forEachRawNvPair([&](keel::StringRef key, const Value &val) {
        if (key.equals_ignore_ascii_case("structuresensitivity")) {
            if (!val.isNumeric() || !val.isScalar()) {
                throw Error("fibermetric: StructureSensitivity must be a scalar",
                            0, 0, "fibermetric", "", "numkit:fibermetric:sens");
            }
            c = val.toScalar();
            if (!keel::is_finite(c) || c <= 0.0) {
                throw Error("fibermetric: StructureSensitivity must be > 0",
                            0, 0, "fibermetric", "", "numkit:fibermetric:sens");
            }
        } else if (key.equals_ignore_ascii_case("objectpolarity")) {
            if (!argcheck::isTextScalar(val)) {
                throw Error("fibermetric: ObjectPolarity must be 'bright' or 'dark'",
                            0, 0, "fibermetric", "", "numkit:fibermetric:polarity");
            }
            const keel::String pol = val.toString();
            if (pol.equals_ignore_ascii_case("bright")) {
                bright = true;
            } else if (pol.equals_ignore_ascii_case("dark")) {
                bright = false;
            } else {
                throw Error("fibermetric: ObjectPolarity must be 'bright' or 'dark'",
                            0, 0, "fibermetric", "", "numkit:fibermetric:polarity");
            }
        } else {
            throw Error(keel::format("fibermetric: unknown option '{}'", key),
                        0, 0, "fibermetric", "", "numkit:fibermetric:unknownNv");
        }
    }, "badNv", "badNv");

    return fibermetricCompute(I, thickness.as_ref(), c, bright, mr);
}

} // namespace numkit::image

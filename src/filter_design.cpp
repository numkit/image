// toolboxes/image/src/filter/filter_design.cpp
//
// 3-D filter kernel design (fspecial3) and 2-D windowed FIR design (fwind2),
// delegating numerical kernels to stem::image.

#include <keel/arena.h>
#include <keel/algo.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <stem/image.h>
#include <keel/memory.h>
#include <keel/string.h>
#include <numkit/image.hpp>

#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>


namespace numkit::image {

namespace {

struct Size3 { keel::usize H, W, P; };
struct Sig3 { keel::f64 sx, sy, sz; };

Size3 parseHsize(const Value &hsize)
{
    if (hsize.isEmpty() || hsize.isUnset()) return {5, 5, 5};
    if (hsize.isScalar()) {
        const keel::usize n = keel::as<keel::usize>(hsize.toScalar());
        return {n, n, n};
    }
    if (hsize.numel() == 3) {
        keel::ArenaTemp scratch = keel::get_scratch(nullptr);
        const auto v = hsize.viewDouble(scratch);
        return {keel::as<keel::usize>(v[0]), keel::as<keel::usize>(v[1]), keel::as<keel::usize>(v[2])};
    }
    throw Error("fspecial3: hsize must be scalar or 3-element vector",
                0, 0, "fspecial3", "", "numkit:fspecial3:BadHsize");
}

Sig3 parseSigma3(const Value &sig, keel::f64 defv = 1.0)
{
    if (sig.isEmpty() || sig.isUnset()) return {defv, defv, defv};
    if (sig.isScalar()) {
        const keel::f64 s = sig.toScalar();
        return {s, s, s};
    }
    if (sig.numel() == 3) {
        keel::ArenaTemp scratch = keel::get_scratch(nullptr);
        const auto v = sig.viewDouble(scratch);
        return {v[0], v[1], v[2]};
    }
    throw Error("fspecial3: sigma must be scalar or 3-element vector",
                0, 0, "fspecial3", "", "numkit:fspecial3:BadSigma");
}

Sig3 parseSemiaxes(const Value &v, keel::f64 defv = 5.0)
{
    if (v.isEmpty() || v.isUnset()) return {defv, defv, defv};
    if (v.isScalar()) {
        const keel::f64 a = v.toScalar();
        return {a, a, a};
    }
    if (v.numel() == 3) {
        keel::ArenaTemp scratch = keel::get_scratch(nullptr);
        const auto sv = v.viewDouble(scratch);
        return {sv[0], sv[1], sv[2]};
    }
    throw Error("fspecial3: semiaxes must be a scalar or 3-element vector",
                0, 0, "fspecial3", "", "numkit:fspecial3:BadSemiaxes");
}

} // namespace

Value fspecial3(const Value &type, const Value &a1, const Value &a2, keel::Allocator *mr)
{
    if (!type.isText())
        throw Error("fspecial3: first argument must be filter type string",
                    0, 0, "fspecial3", "", "numkit:fspecial3:BadType");
    const keel::String typeStr = type.toString();
    if (typeStr == "average") {
        const Size3 s = parseHsize(a1);
        Value out = Value::matrix3d(s.H, s.W, s.P, ValueType::DOUBLE, mr);
        (void)stem::image::fspecial3_average(
            keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), s.H * s.W * s.P),
                                       s.H, s.W, s.P));
        return out;
    }
    if (typeStr == "gaussian") {
        const Size3 s = parseHsize(a1);
        const Sig3 sg = parseSigma3(a2, 1.0);
        Value out = Value::matrix3d(s.H, s.W, s.P, ValueType::DOUBLE, mr);
        (void)stem::image::fspecial3_gaussian(
            sg.sx, sg.sy, sg.sz,
            keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), s.H * s.W * s.P),
                                       s.H, s.W, s.P));
        return out;
    }
    if (typeStr == "ellipsoid") {
        const Sig3 ax = parseSemiaxes(a1, 5.0);
        if (ax.sx <= 0.0 || ax.sy <= 0.0 || ax.sz <= 0.0)
            throw Error("fspecial3: ellipsoid semiaxes must be positive",
                        0, 0, "fspecial3", "", "numkit:fspecial3:BadSemiaxes");
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto k3_res = stem::image::fspecial3_ellipsoid(ax.sx, ax.sy, ax.sz, scratch.allocator());
        if (!k3_res.is_ok()) {
            return Value::matrix3d(0, 0, 0, ValueType::DOUBLE, mr);
        }
        Value out = Value::matrix3d(k3_res->height, k3_res->width, k3_res->depth, ValueType::DOUBLE, mr);
        keel::copy_n(k3_res->data.data(), k3_res->data.size(), out.doubleDataMut());
        return out;
    }
    if (typeStr == "laplacian") {
        const keel::f64 g1 = (!a1.isEmpty() && !a1.isUnset()) ? a1.toScalar() : 0.0;
        const keel::f64 g2 = (!a2.isEmpty() && !a2.isUnset()) ? a2.toScalar() : 0.0;
        if (g1 < 0.0)
            throw Error("fspecial3: Expected input number 2, GAMMA1, to be nonnegative.",
                        0, 0, "fspecial3", "", "numkit:fspecial3:BadGamma");
        if (g2 < 0.0)
            throw Error("fspecial3: Expected input number 3, GAMMA2, to be nonnegative.",
                        0, 0, "fspecial3", "", "numkit:fspecial3:BadGamma");
        if (g1 + g2 > 1.0)
            throw Error("fspecial3: GAMMA1 + GAMMA2 should be less than or equal to 1 and greater than 0.",
                        0, 0, "fspecial3", "", "numkit:fspecial3:BadGamma");
        Value out = Value::matrix3d(3, 3, 3, ValueType::DOUBLE, mr);
        (void)stem::image::fspecial3_laplacian(
            g1, g2, keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), 27u), 3u, 3u, 3u));
        return out;
    }
    if (typeStr == "log") {
        const Size3 s = parseHsize(a1);
        const Sig3 sg = parseSigma3(a2, 1.0);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        Value out = Value::matrix3d(s.H, s.W, s.P, ValueType::DOUBLE, mr);
        (void)stem::image::fspecial3_log(
            sg.sx, sg.sy, sg.sz,
            keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), s.H * s.W * s.P),
                                       s.H, s.W, s.P),
            scratch.allocator());
        return out;
    }
    if (typeStr == "sobel" || typeStr == "prewitt") {
        keel::String dir = keel::String::from("X");
        if (!a1.isEmpty() && !a1.isUnset() && a1.isText())
            dir = a1.toString();
        stem::image::Axis3D axis = stem::image::Axis3D::X;
        if (dir.equals_ignore_ascii_case("x")) axis = stem::image::Axis3D::X;
        else if (dir.equals_ignore_ascii_case("y")) axis = stem::image::Axis3D::Y;
        else if (dir.equals_ignore_ascii_case("z")) axis = stem::image::Axis3D::Z;
        else throw Error("fspecial3: direction must be 'X', 'Y', or 'Z'",
                         0, 0, "fspecial3", "", "numkit:fspecial3:BadDir");
        Value out = Value::matrix3d(3, 3, 3, ValueType::DOUBLE, mr);
        (void)stem::image::fspecial3_gradient(
            typeStr == "sobel", axis,
            keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), 27u), 3u, 3u, 3u));
        return out;
    }
    throw Error(keel::format("fspecial3: unsupported type '{}'", typeStr),
                0, 0, "fspecial3", "", "numkit:fspecial3:BadType");
}

Value gabor(keel::ArrayRef<Value> /*opts*/, keel::Allocator * /*mr*/)
{
    throw Error("gabor filter bank object (OOP) is not yet implemented — use imgaborfilt(A, wavelength, orientation) for single-filter Gabor filtering.",
                0, 0, "gabor", "", "numkit:gabor:NotImpl");
}

} // namespace numkit::image

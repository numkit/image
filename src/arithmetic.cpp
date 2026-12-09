// toolboxes/image/src/arithmetic/arithmetic.cpp
//
// Image arithmetic. Saturating element-wise operations for integer
// classes; pass-through for floating types. Output class = X's class.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/algo.h>
#include <keel/math.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/complex.h>
#include <keel/string.h>
#include <stem/image.h>
#include <numkit/image.hpp>
#include "type_gates.hpp"

#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>


namespace numkit::image {

namespace {

Value binop(const Value &x, const Value &y, stem::image::ArithOp op, keel::Allocator *mr) {
    const keel::usize n = keel::max(x.numel(), y.numel());
    const Dims &outDims = (x.isScalar() && !y.isScalar()) ? y.dims() : x.dims();
    if (n == 0u) return Value::forDims(outDims, x.type(), mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> acc(n, 0.0, scratch.allocator());
    stem::image::imarith_binary(op, x.viewDouble(scratch), y.viewDouble(scratch), acc.as_mut_ref());
    if (x.type() == ValueType::LOGICAL) {
        keel::Array<keel::u8> lbuf(n, 0u, scratch.allocator());
        stem::image::saturate_logical_u8(acc.as_ref(), lbuf.as_mut_ref());
        return Value::fromBuffer(outDims, lbuf.as_ref(), ValueType::LOGICAL, mr);
    }
    return Value::fromBuffer(outDims, acc.as_ref(), x.type(), mr);
}

Value unopComplement(const Value &x, keel::f64 cmax, keel::Allocator *mr) {
    const keel::usize n = x.numel();
    if (n == 0u) return Value::forDims(x.dims(), x.type(), mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> acc(n, 0.0, scratch.allocator());
    stem::image::imarith_complement(x.viewDouble(scratch), cmax, acc.as_mut_ref());
    if (x.type() == ValueType::LOGICAL) {
        keel::Array<keel::u8> lbuf(n, 0u, scratch.allocator());
        stem::image::saturate_logical_u8(acc.as_ref(), lbuf.as_mut_ref());
        return Value::fromBuffer(x.dims(), lbuf.as_ref(), ValueType::LOGICAL, mr);
    }
    return Value::fromBuffer(x.dims(), acc.as_ref(), x.type(), mr);
}

// Saturated max/min for X's class.
inline keel::f64 classMax(ValueType t) {
    return internal::classPeakValue(t);
}

void checkImarithClass(const Value &x)
{
    const ValueType t = x.type();
    if (!isFloatType(t) && t != ValueType::LOGICAL && !internal::isStdImageIntClass(t))
        throw Error("imarith: unsupported image class", 0, 0, "imarith", "",
                    "numkit:imarith:badtype");
}

void checkImlincombArgs(keel::ArrayRef<keel::f64> coefs,
                        keel::ArrayRef<Value> images,
                        ValueType output_class)
{
    if (coefs.size() != images.size() && coefs.size() != images.size() + 1)
        throw Error("imlincomb: number of coefficients must equal number of images "
                    "(optional one extra for the additive constant)",
                    0, 0, "imlincomb", "", "numkit:imlincomb:nargin");
    if (images.empty()) return;
    const keel::usize n = images[0].numel();
    if (keel::any_of(images, [&](const Value &xk) { return xk.numel() != n; }))
        throw Error("imlincomb: all images must have the same size",
                    0, 0, "imlincomb", "", "numkit:imlincomb:size");
    if (!isFloatType(output_class) && !internal::isStdImageIntClass(output_class))
        throw Error("imlincomb: unsupported output class",
                    0, 0, "imlincomb", "", "numkit:imlincomb:badtype");
}

void checkImapplymatrixArgs(const Value &M, const Value &x, ValueType output_class)
{
    internal::requireImageClassAllowComplex(M, "imapplymatrix", "M", 1,
                                internal::ImgClasses::AnyNumericReal);
    internal::requireImageClassAllowComplex(x, "imapplymatrix", "X", 2,
                                internal::ImgClasses::FloatInt);
    const auto &dx = x.dims();
    const keel::usize pages = (dx.ndim() > 2u) ? dx.pages() : 1u;
    const keel::usize Mcols = M.dims().cols();
    if (Mcols != pages)
        throw Error("imapplymatrix: matrix columns must match the third dimension of X",
                    0, 0, "imapplymatrix", "", "numkit:imapplymatrix:size");
    if (!isFloatType(output_class) && !internal::isStdImageIntClass(output_class) &&
        !((M.isComplex() || x.isComplex())
          && (output_class == ValueType::COMPLEX || output_class == ValueType::COMPLEX_SINGLE)))
        throw Error("imapplymatrix: unsupported output class",
                    0, 0, "imapplymatrix", "", "numkit:imapplymatrix:badtype");
}

ValueType classFromString(const Value &v)
{
    if (!v.isText())
        throw Error("imlincomb: output_class must be a string",
                    0, 0, "imlincomb", "", "numkit:imlincomb:badclass");
    const keel::String s = v.toString();
    if (s == "double")  return ValueType::DOUBLE;
    if (s == "single")  return ValueType::SINGLE;
    if (s == "uint8")   return ValueType::UINT8;
    if (s == "uint16")  return ValueType::UINT16;
    if (s == "int16")   return ValueType::INT16;
    if (s == "logical") return ValueType::LOGICAL;
    throw Error("imlincomb: unrecognised output_class", 0, 0, "imlincomb", "",
                "numkit:imlincomb:badclass");
}

Value imlincomb_compute(keel::ArrayRef<keel::f64> coefs, keel::ArrayRef<Value> images,
                        ValueType output_class, keel::Allocator *mr)
{
    checkImlincombArgs(coefs, images, output_class);
    if (images.empty()) return Value::scalar(0.0, mr);

    const Value &x0 = images[0];
    const keel::usize n = x0.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> acc(n, 0.0, scratch.allocator());

    keel::usize idx = 0u;
    keel::for_each(images, [&](const Value &xk) {
        stem::image::lincomb_accumulate(xk.viewDouble(scratch), coefs[idx++], acc.as_mut_ref());
    });
    const keel::f64 bias = (coefs.size() == images.size() + 1u) ? coefs.back() : 0.0;
    if (bias != 0.0) stem::image::add_scalar(acc.as_mut_ref(), bias);
    return Value::fromBuffer(x0.dims(), acc.as_ref(), output_class, mr);
}

} // anonymous

Value imadd(const Value &x, const Value &y, const Value &outclass, keel::Allocator *mr)
{
    (void)outclass;
    checkImarithClass(x);
    return binop(x, y, stem::image::ArithOp::Add, mr);
}

Value imsubtract(const Value &x, const Value &y, keel::Allocator *mr) {
    checkImarithClass(x);
    return binop(x, y, stem::image::ArithOp::Subtract, mr);
}

Value immultiply(const Value &x, const Value &y, keel::Allocator *mr) {
    checkImarithClass(x);
    return binop(x, y, stem::image::ArithOp::Multiply, mr);
}

Value imdivide(const Value &x, const Value &y, keel::Allocator *mr) {
    checkImarithClass(x);
    return binop(x, y, stem::image::ArithOp::Divide, mr);
}

Value imabsdiff(const Value &x, const Value &y, keel::Allocator *mr) {
    checkImarithClass(x);
    return binop(x, y, stem::image::ArithOp::AbsDiff, mr);
}

Value imcomplement(const Value &x, keel::Allocator *mr) {
    checkImarithClass(x);
    return unopComplement(x, classMax(x.type()), mr);
}

Value imlincomb(const Value &k1, const Value &a1, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::usize total = 2u + opts.size();
    ValueType out_class = ValueType::DOUBLE;
    const Value &last = opts.empty() ? a1 : opts.back();
    if (last.isText()) {
        out_class = classFromString(last);
        total -= 1u;
    } else {
        out_class = a1.type();
    }
    if ((total & 1u) == 1u && total < 3u)
        throw Error("imlincomb: arguments must come in (coef, image) pairs",
                    0, 0, "imlincomb", "", "numkit:imlincomb:nargin");

    const keel::usize rem = total - 2u;
    const keel::usize nExtraPairs = rem / 2u;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> coefs(scratch.allocator());
    keel::Array<Value> images(scratch.allocator());
    coefs.reserve(1u + nExtraPairs + (rem & 1u));
    images.reserve(1u + nExtraPairs);

    coefs.push_back(k1.toScalar());
    images.push_back(a1);

    if (nExtraPairs > 0u) {
        keel::Array<keel::usize> idx(nExtraPairs, scratch.allocator());
        keel::iota(idx.as_mut_ref(), keel::usize{0u});
        keel::for_each(idx.as_ref(), [&](keel::usize p) {
            coefs.push_back(opts[2u * p].toScalar());
            images.push_back(opts[2u * p + 1u]);
        });
    }
    if ((rem & 1u) == 1u)
        coefs.push_back(opts[rem - 1u].toScalar());

    return imlincomb_compute(coefs.as_ref(), images.as_ref(), out_class, mr);
}

Value imapplymatrix(const Value &m, const Value &x, const Value &outclass, keel::Allocator *mr)
{
    const ValueType output_class = (!outclass.isUnset() && !outclass.isEmpty() && outclass.isText())
        ? classFromString(outclass)
        : x.type();
    checkImapplymatrixArgs(m, x, output_class);
    const auto &dx = x.dims();
    const keel::usize Mrows = m.dims().rows();
    const keel::usize H = dx.rows();
    const keel::usize W = dx.cols();
    const keel::usize plane = H * W;
    const Dims outDims = (Mrows == 1u) ? Dims{H, W} : Dims{H, W, Mrows};

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (m.isComplex() || x.isComplex()) {
        Value out = Value::forDims(outDims, ValueType::COMPLEX, mr);
        stem::image::imapplymatrix_complex(
            m.viewMatComplex(scratch), x.viewComplex(scratch), plane,
            keel::MutArrayRef<keel::c64>(out.complexDataMut(), Mrows * plane));
        return out;
    }

    keel::Array<keel::f64> acc(Mrows * plane, 0.0, scratch.allocator());
    stem::image::imapplymatrix_real(m.viewMatDouble(scratch), x.viewDouble(scratch),
                                    plane, acc.as_mut_ref());
    return Value::fromBuffer(outDims, acc.as_ref(), output_class, mr);
}

} // namespace numkit::image

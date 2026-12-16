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
#include <keel/ref.h>
#include <keel/string.h>
#include <stem/image.h>
#include <numkit/image.hpp>
#include "type_gates.hpp"

#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>


namespace numkit::image {

namespace {

void checkImarithClass(const Value &x, keel::StringRef fn)
{
    const ValueType t = x.type();
    if (!isFloatType(t) && t != ValueType::LOGICAL && !internal::isStdImageIntClass(t))
        throw Error(keel::format("{}: unsupported image class", fn), 0, 0, fn, "",
                    keel::format("numkit:{}:badtype", fn));
}

ValueType classFromString(const Value &v, keel::StringRef fn)
{
    if (!v.isText())
        throw Error(keel::format("{}: output class must be a string", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badclass", fn));
    const keel::String s = v.toString();
    if (s.equals_ignore_ascii_case("double"))  return ValueType::DOUBLE;
    if (s.equals_ignore_ascii_case("single"))  return ValueType::SINGLE;
    if (s.equals_ignore_ascii_case("uint8"))   return ValueType::UINT8;
    if (s.equals_ignore_ascii_case("uint16"))  return ValueType::UINT16;
    if (s.equals_ignore_ascii_case("int16"))   return ValueType::INT16;
    if (s.equals_ignore_ascii_case("logical")) return ValueType::LOGICAL;
    throw Error(keel::format("{}: unrecognized output class '{}'", fn, s),
                0, 0, fn, "", keel::format("numkit:{}:badclass", fn));
}

Value binop(const Value &x, const Value &y, stem::image::ArithOp op,
            const Value &outClassOpt, keel::StringRef fn, keel::Allocator *mr)
{
    if ((!x.isNumeric() && !x.isLogical()) || x.isComplex() ||
        (!y.isNumeric() && !y.isLogical()) || y.isComplex())
        throw Error(keel::format("{}: inputs must be real numeric or logical", fn),
                    0, 0, fn, "", keel::format("numkit:{}:type", fn));
    checkImarithClass(x, fn);
    checkImarithClass(y, fn);

    const bool xs = x.isScalar();
    const bool ys = y.isScalar();
    if (op == stem::image::ArithOp::AbsDiff) {
        if (x.dims() != y.dims())
            throw Error("imabsdiff: inputs must be the same size",
                        0, 0, fn, "", "numkit:imabsdiff:sizeMismatch");
    } else if (!xs && !ys && x.dims() != y.dims()) {
        throw Error(keel::format("{}: non-scalar inputs must be the same size", fn),
                    0, 0, fn, "", keel::format("numkit:{}:sizeMismatch", fn));
    }

    ValueType defaultType = x.type();
    if (xs && !ys) {
        defaultType = y.type();
        const bool ok = (x.type() == ValueType::DOUBLE) || (x.type() == y.type()) ||
                        (op == stem::image::ArithOp::Multiply &&
                         (x.type() == ValueType::LOGICAL || y.type() == ValueType::LOGICAL));
        if (!ok)
            throw Error(keel::format("{}: scalar operand class incompatible with array", fn),
                        0, 0, fn, "", keel::format("numkit:{}:classMismatch", fn));
    } else if (ys && !xs) {
        defaultType = x.type();
        const bool ok = (y.type() == ValueType::DOUBLE) || (y.type() == x.type()) ||
                        (op == stem::image::ArithOp::Multiply &&
                         (x.type() == ValueType::LOGICAL || y.type() == ValueType::LOGICAL));
        if (!ok)
            throw Error(keel::format("{}: scalar operand class incompatible with array", fn),
                        0, 0, fn, "", keel::format("numkit:{}:classMismatch", fn));
    } else {
        if (x.type() == y.type()) {
            defaultType = x.type();
        } else if (op == stem::image::ArithOp::Multiply &&
                   (x.type() == ValueType::LOGICAL || y.type() == ValueType::LOGICAL)) {
            defaultType = (x.type() == ValueType::LOGICAL) ? y.type() : x.type();
        } else {
            throw Error(keel::format("{}: inputs must have the same class", fn),
                        0, 0, fn, "", keel::format("numkit:{}:classMismatch", fn));
        }
    }

    const ValueType outType = (!outClassOpt.isUnset() && !outClassOpt.isEmpty())
        ? classFromString(outClassOpt, fn)
        : defaultType;

    const keel::usize n = keel::max(x.numel(), y.numel());
    const Dims &outDims = (xs && !ys) ? y.dims() : x.dims();
    if (n == 0u) return Value::forDims(outDims, outType, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> acc(n, 0.0, scratch.allocator());
    stem::image::imarith_binary(op, coerce::viewDouble(x, scratch), coerce::viewDouble(y, scratch), acc.as_mut_ref());
    if (outType == ValueType::LOGICAL) {
        keel::Array<keel::u8> lbuf(n, 0u, scratch.allocator());
        stem::image::saturate_logical_u8(acc.as_ref(), lbuf.as_mut_ref());
        return fromBuffer(outDims, lbuf.as_ref(), ValueType::LOGICAL, mr);
    }
    return fromBuffer(outDims, acc.as_ref(), outType, mr);
}

Value unopComplement(const Value &x, keel::f64 cmax, keel::Allocator *mr) {
    const keel::usize n = x.numel();
    if (n == 0u) return Value::forDims(x.dims(), x.type(), mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> acc(n, 0.0, scratch.allocator());
    stem::image::imarith_complement(coerce::viewDouble(x, scratch), cmax, acc.as_mut_ref());
    if (x.type() == ValueType::LOGICAL) {
        keel::Array<keel::u8> lbuf(n, 0u, scratch.allocator());
        stem::image::saturate_logical_u8(acc.as_ref(), lbuf.as_mut_ref());
        return fromBuffer(x.dims(), lbuf.as_ref(), ValueType::LOGICAL, mr);
    }
    return fromBuffer(x.dims(), acc.as_ref(), x.type(), mr);
}

// Saturated complement anchor for X's class.
inline keel::f64 classMax(ValueType t) {
    if (t == ValueType::INT8 || t == ValueType::INT16 || t == ValueType::INT32)
        return -1.0;
    return internal::classPeakValue(t);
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
        stem::image::lincomb_accumulate(coerce::viewDouble(xk, scratch), coefs[idx++], acc.as_mut_ref());
    });
    const keel::f64 bias = (coefs.size() == images.size() + 1u) ? coefs.back() : 0.0;
    if (bias != 0.0) stem::image::add_scalar(acc.as_mut_ref(), bias);
    return fromBuffer(x0.dims(), acc.as_ref(), output_class, mr);
}

} // anonymous

Value imadd(const Value &x, const Value &y, const Value &outclass, keel::Allocator *mr)
{
    return binop(x, y, stem::image::ArithOp::Add, outclass, "imadd", mr);
}

Value imsubtract(const Value &x, const Value &y, keel::Allocator *mr) {
    return binop(x, y, stem::image::ArithOp::Subtract, Value(), "imsubtract", mr);
}

Value immultiply(const Value &x, const Value &y, keel::Allocator *mr) {
    return binop(x, y, stem::image::ArithOp::Multiply, Value(), "immultiply", mr);
}

Value imdivide(const Value &x, const Value &y, keel::Allocator *mr) {
    return binop(x, y, stem::image::ArithOp::Divide, Value(), "imdivide", mr);
}

Value imabsdiff(const Value &x, const Value &y, keel::Allocator *mr) {
    return binop(x, y, stem::image::ArithOp::AbsDiff, Value(), "imabsdiff", mr);
}

Value imcomplement(const Value &x, keel::Allocator *mr) {
    checkImarithClass(x, "imcomplement");
    return unopComplement(x, classMax(x.type()), mr);
}

Value imlincomb(const Value &k1, const Value &a1, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::usize total = 2u + opts.size();
    ValueType out_class = ValueType::DOUBLE;
    const Value &last = opts.empty() ? a1 : opts.back();
    if (last.isText()) {
        out_class = classFromString(last, "imlincomb");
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

Value imapplymatrix(const Value &m, const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 4u, "imapplymatrix");
    Value bias;
    ValueType output_class = x.type();
    if (opts.size() == 1u && !opts[0].isUnset() && !opts[0].isEmpty()) {
        if (opts[0].isText()) output_class = classFromString(opts[0], "imapplymatrix");
        else bias = opts[0];
    } else if (opts.size() == 2u) {
        if (!opts[0].isUnset() && !opts[0].isEmpty()) bias = opts[0];
        if (!opts[1].isUnset() && !opts[1].isEmpty()) output_class = classFromString(opts[1], "imapplymatrix");
    }

    checkImapplymatrixArgs(m, x, output_class);
    const auto &dx = x.dims();
    const keel::usize Mrows = m.dims().rows();
    const keel::usize H = dx.rows();
    const keel::usize W = dx.cols();
    const keel::usize plane = H * W;
    const Dims outDims = (Mrows == 1u) ? Dims{H, W} : Dims{H, W, Mrows};

    const bool hasBias = !bias.isUnset() && !bias.isEmpty();
    if (hasBias) {
        if (!bias.isNumeric())
            throw Error("imapplymatrix: offset vector must be numeric",
                        0, 0, "imapplymatrix", "", "numkit:imapplymatrix:biasType");
        if (bias.numel() != 1u && bias.numel() != Mrows)
            throw Error("imapplymatrix: offset length must be 1 or match rows of M",
                        0, 0, "imapplymatrix", "", "numkit:imapplymatrix:biasSize");
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (m.isComplex() || x.isComplex()) {
        Value out = Value::forDims(outDims, ValueType::COMPLEX, mr);
        keel::MutArrayRef<keel::c64> outRef(out.dataMut<keel::c64>(), Mrows * plane);
        stem::image::imapplymatrix_complex(coerce::viewMatComplex(m, scratch), coerce::viewComplex(x, scratch), plane, outRef);
        if (hasBias)
            stem::image::imapplymatrix_add_bias_complex(outRef, Mrows, plane, coerce::viewComplex(bias, scratch));
        return out;
    }

    keel::Array<keel::f64> acc(Mrows * plane, 0.0, scratch.allocator());
    stem::image::imapplymatrix_real(coerce::viewMatDouble(m, scratch), coerce::viewDouble(x, scratch),
                                    plane, acc.as_mut_ref());
    if (hasBias)
        stem::image::imapplymatrix_add_bias(acc.as_mut_ref(), Mrows, plane, coerce::viewDouble(bias, scratch));
    return fromBuffer(outDims, acc.as_ref(), output_class, mr);
}

} // namespace numkit::image

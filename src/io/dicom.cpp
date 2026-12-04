// modules/image/src/io/dicom.cpp
//
// Engine-free DICOM / DICONDE compute implementation backed by keel::dicom.

#include <keel/array.h>
#include <keel/bits.h>
#include <keel/core.h>
#include <keel/utf8.h>
#include <keel/format.h>
#include <keel/fs.h>
#include <keel/io.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/image/io/dicom.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

#include "keel/dicom.h"

namespace numkit::image {

namespace {

void isdicom_argcheck(keel::StringRef path)
{
    if (path.empty()) {
        throw Error("isdicom: filename must be a non-empty character vector or string scalar",
                    0, 0, "isdicom", "", "numkit:isdicom:emptyFilename");
    }
}

void dicominfo_argcheck(keel::StringRef filename)
{
    if (filename.empty()) {
        throw Error("dicominfo: filename must be a non-empty character vector or string scalar",
                    0, 0, "dicominfo", "", "numkit:dicominfo:emptyFilename");
    }
}

void dicomread_argcheck(keel::ByteRef bytes)
{
    if (bytes.empty()) {
        throw Error("dicomread: input file is empty or not a valid DICOM stream",
                    0, 0, "dicomread", "", "numkit:dicomread:notDICOM");
    }
}

void dicomwrite_argcheck(const Value &X)
{
    if (X.isEmpty()) {
        throw Error("dicomwrite: image array X must be non-empty",
                    0, 0, "dicomwrite", "", "numkit:dicomwrite:emptyImage");
    }
    if (X.isComplex() || (!X.isNumeric() && !X.isLogical())) {
        throw Error(keel::format("dicomwrite: image array X must be a real numeric or logical array (got {})",
                                 mtypeName(X.type())),
                    0, 0, "dicomwrite", "", "numkit:dicomwrite:invalidImageType");
    }
    const ValueType vt = X.type();
    if (vt == ValueType::UINT64 || vt == ValueType::INT64) {
        throw Error(keel::format("dicomwrite: 64-bit integer images are not supported by DICOM PixelData (got {})",
                                 mtypeName(X.type())),
                    0, 0, "dicomwrite", "", "numkit:dicomwrite:unsupportedBitDepth");
    }
    const Dims &d = X.dims();
    if (d.ndims() < 2 || d.ndims() > 4) {
        throw Error(keel::format("dicomwrite: image array X must have 2, 3, or 4 dimensions (got {}-D)",
                                 d.ndims()),
                    0, 0, "dicomwrite", "", "numkit:dicomwrite:invalidDims");
    }
    const keel::usize spp = d.dim(2);
    if (spp != 1u && spp != 3u) {
        throw Error(keel::format("dicomwrite: third dimension (samples per pixel) must be 1 or 3 (got {})",
                                 spp),
                    0, 0, "dicomwrite", "", "numkit:dicomwrite:invalidSamplesPerPixel");
    }
    const keel::usize rows = d.rows();
    const keel::usize cols = d.cols();
    if (rows == 0u || rows > 65535u || cols == 0u || cols > 65535u) {
        throw Error(keel::format("dicomwrite: image dimensions must be in 1..65535 (got {}x{})",
                                 rows, cols),
                    0, 0, "dicomwrite", "", "numkit:dicomwrite:dimensionsOutOfRange");
    }
}

void dicomwriteMetadata_argcheck(const Value &metadata)
{
    if (!metadata.isStruct() || metadata.numel() != 1u) {
        throw Error(keel::format("dicomwrite: metadata argument must be a 1x1 struct (got {} {})",
                                 argcheck::detail::dimsStr(metadata),
                                 mtypeName(metadata.type())),
                    0, 0, "dicomwrite", "", "numkit:dicomwrite:invalidMetadata");
    }
}

keel::u16 readU16(const keel::u8 *p, bool be) noexcept
{
    if (be) {
        return keel::as<keel::u16>((keel::as<keel::u16>(p[0]) << 8u) | keel::as<keel::u16>(p[1]));
    }
    return keel::as<keel::u16>(keel::as<keel::u16>(p[0]) | (keel::as<keel::u16>(p[1]) << 8u));
}

keel::u32 readU32(const keel::u8 *p, bool be) noexcept
{
    if (be) {
        return (keel::as<keel::u32>(p[0]) << 24u) |
               (keel::as<keel::u32>(p[1]) << 16u) |
               (keel::as<keel::u32>(p[2]) << 8u) |
               keel::as<keel::u32>(p[3]);
    }
    return keel::as<keel::u32>(p[0]) |
           (keel::as<keel::u32>(p[1]) << 8u) |
           (keel::as<keel::u32>(p[2]) << 16u) |
           (keel::as<keel::u32>(p[3]) << 24u);
}

keel::u64 readU64(const keel::u8 *p, bool be) noexcept
{
    if (be) {
        return (keel::as<keel::u64>(readU32(p, true)) << 32u) |
               keel::as<keel::u64>(readU32(p + 4u, true));
    }
    return keel::as<keel::u64>(readU32(p, false)) |
           (keel::as<keel::u64>(readU32(p + 4u, false)) << 32u);
}

char hexUpperDigit(keel::u8 nibble) noexcept
{
    return (nibble < 10u) ? keel::as<char>('0' + nibble) : keel::as<char>('A' + (nibble - 10u));
}

void appendHex4(keel::String &out, keel::u16 val)
{
    out.push_back(hexUpperDigit(keel::as<keel::u8>((val >> 12u) & 0xFu)));
    out.push_back(hexUpperDigit(keel::as<keel::u8>((val >> 8u) & 0xFu)));
    out.push_back(hexUpperDigit(keel::as<keel::u8>((val >> 4u) & 0xFu)));
    out.push_back(hexUpperDigit(keel::as<keel::u8>(val & 0xFu)));
}

keel::String makePrivateFieldName(keel::dicom::Tag tag, keel::Allocator *mr)
{
    keel::String s(mr);
    s.reserve(17u);
    s.append("Private_");
    appendHex4(s, tag.group);
    s.push_back('_');
    appendHex4(s, tag.element);
    return s;
}

bool parseHex4(keel::StringRef s, keel::u16 &out) noexcept
{
    if (s.size() != 4u) return false;
    keel::u16 acc = 0u;
    for (keel::usize i = 0u; i < 4u; ++i) {
        const char c = s[i];
        keel::u16 nib = 0u;
        if (c >= '0' && c <= '9') {
            nib = keel::as<keel::u16>(c - '0');
        } else if (c >= 'A' && c <= 'F') {
            nib = keel::as<keel::u16>(10 + (c - 'A'));
        } else if (c >= 'a' && c <= 'f') {
            nib = keel::as<keel::u16>(10 + (c - 'a'));
        } else {
            return false;
        }
        acc = keel::as<keel::u16>((acc << 4u) | nib);
    }
    out = acc;
    return true;
}

Value makeU16Scalar(keel::u16 v, keel::Allocator *mr)
{
    Value out = Value::matrixUninit(1u, 1u, ValueType::UINT16, mr);
    out.uint16DataMut()[0] = v;
    return out;
}

Value datasetToStruct(const keel::dicom::Dataset &ds, keel::Allocator *mr);

Value elementToValue(const keel::dicom::DataElement &elem, keel::Allocator *mr)
{
    using keel::dicom::Vr;
    const keel::ByteRef b = elem.value.as_ref();
    const bool be = elem.big_endian;

    switch (elem.vr) {
        case Vr::Sq: {
            Value sq = Value::structure(mr);
            const auto items = elem.items();
            for (keel::usize i = 0u; i < items.size(); ++i) {
                const keel::String itemName = keel::format("Item_{}", i + 1u);
                sq.field(itemName) = datasetToStruct(items[i], mr);
            }
            return sq;
        }
        case Vr::Us:
        case Vr::Ow: {
            const keel::usize n = b.size() / 2u;
            if (n == 0u) return Value::matrix(0u, 0u, ValueType::UINT16, mr);
            Value out = Value::matrixUninit(n, 1u, ValueType::UINT16, mr);
            keel::u16 *dst = out.uint16DataMut();
            for (keel::usize i = 0u; i < n; ++i) {
                dst[i] = readU16(b.data() + i * 2u, be);
            }
            return out;
        }
        case Vr::Ss: {
            const keel::usize n = b.size() / 2u;
            if (n == 0u) return Value::matrix(0u, 0u, ValueType::INT16, mr);
            Value out = Value::matrixUninit(n, 1u, ValueType::INT16, mr);
            keel::i16 *dst = out.int16DataMut();
            for (keel::usize i = 0u; i < n; ++i) {
                dst[i] = keel::as<keel::i16>(readU16(b.data() + i * 2u, be));
            }
            return out;
        }
        case Vr::Ul:
        case Vr::Ol: {
            const keel::usize n = b.size() / 4u;
            if (n == 0u) return Value::matrix(0u, 0u, ValueType::UINT32, mr);
            Value out = Value::matrixUninit(n, 1u, ValueType::UINT32, mr);
            keel::u32 *dst = out.uint32DataMut();
            for (keel::usize i = 0u; i < n; ++i) {
                dst[i] = readU32(b.data() + i * 4u, be);
            }
            return out;
        }
        case Vr::Sl: {
            const keel::usize n = b.size() / 4u;
            if (n == 0u) return Value::matrix(0u, 0u, ValueType::INT32, mr);
            Value out = Value::matrixUninit(n, 1u, ValueType::INT32, mr);
            keel::i32 *dst = out.int32DataMut();
            for (keel::usize i = 0u; i < n; ++i) {
                dst[i] = keel::as<keel::i32>(readU32(b.data() + i * 4u, be));
            }
            return out;
        }
        case Vr::Uv:
        case Vr::Ov: {
            const keel::usize n = b.size() / 8u;
            if (n == 0u) return Value::matrix(0u, 0u, ValueType::UINT64, mr);
            Value out = Value::matrixUninit(n, 1u, ValueType::UINT64, mr);
            keel::u64 *dst = out.uint64DataMut();
            for (keel::usize i = 0u; i < n; ++i) {
                dst[i] = readU64(b.data() + i * 8u, be);
            }
            return out;
        }
        case Vr::Sv: {
            const keel::usize n = b.size() / 8u;
            if (n == 0u) return Value::matrix(0u, 0u, ValueType::INT64, mr);
            Value out = Value::matrixUninit(n, 1u, ValueType::INT64, mr);
            keel::i64 *dst = out.int64DataMut();
            for (keel::usize i = 0u; i < n; ++i) {
                dst[i] = keel::as<keel::i64>(readU64(b.data() + i * 8u, be));
            }
            return out;
        }
        case Vr::Fl:
        case Vr::Of: {
            const keel::usize n = b.size() / 4u;
            if (n == 0u) return Value::matrix(0u, 0u, ValueType::SINGLE, mr);
            Value out = Value::matrixUninit(n, 1u, ValueType::SINGLE, mr);
            keel::f32 *dst = out.singleDataMut();
            for (keel::usize i = 0u; i < n; ++i) {
                const keel::u32 bits = readU32(b.data() + i * 4u, be);
                keel::f32 v = 0.0f;
                keel::mem_copy(&v, &bits, sizeof(keel::f32));
                dst[i] = v;
            }
            return out;
        }
        case Vr::Fd:
        case Vr::Od: {
            const keel::usize n = b.size() / 8u;
            if (n == 0u) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
            Value out = Value::matrixUninit(n, 1u, ValueType::DOUBLE, mr);
            keel::f64 *dst = out.doubleDataMut();
            for (keel::usize i = 0u; i < n; ++i) {
                const keel::u64 bits = readU64(b.data() + i * 8u, be);
                keel::f64 v = 0.0;
                keel::mem_copy(&v, &bits, sizeof(keel::f64));
                dst[i] = v;
            }
            return out;
        }
        case Vr::At: {
            const keel::usize pairs = b.size() / 4u;
            if (pairs == 0u) return Value::matrix(0u, 0u, ValueType::UINT16, mr);
            Value out = Value::matrixUninit(pairs * 2u, 1u, ValueType::UINT16, mr);
            keel::u16 *dst = out.uint16DataMut();
            for (keel::usize i = 0u; i < pairs; ++i) {
                dst[i * 2u] = readU16(b.data() + i * 4u, be);
                dst[i * 2u + 1u] = readU16(b.data() + i * 4u + 2u, be);
            }
            return out;
        }
        case Vr::Ds:
        case Vr::Is: {
            const keel::Array<keel::f64> vals = keel::dicom::element_to_f64_array(elem, mr);
            if (vals.empty()) return Value::Empty;
            if (vals.size() == 1u) return Value::scalar(vals[0], mr);
            Value out = Value::matrixUninit(vals.size(), 1u, ValueType::DOUBLE, mr);
            keel::mem_copy(out.doubleDataMut(), vals.data(), vals.size() * sizeof(keel::f64));
            return out;
        }
        case Vr::Ob:
        case Vr::Un:
        case Vr::Unknown: {
            if (b.empty()) return Value::matrix(0u, 0u, ValueType::UINT8, mr);
            Value out = Value::matrixUninit(b.size(), 1u, ValueType::UINT8, mr);
            keel::mem_copy(out.uint8DataMut(), b.data(), b.size());
            return out;
        }
        default: {
            const keel::String s = keel::dicom::element_to_string(elem, mr);
            return Value::fromString(s, mr);
        }
    }
}

void populateStructFromDataset(Value &st, const keel::dicom::Dataset &ds, keel::Allocator *mr)
{
    for (keel::usize i = 0u; i < ds.elements.size(); ++i) {
        const keel::dicom::DataElement &el = ds.elements[i];
        // Skip PixelData and group-length tags in metadata structs.
        if (el.tag == keel::dicom::Tag{0x7FE0u, 0x0010u} || el.tag.element == 0x0000u) {
            continue;
        }
        const keel::dicom::TagDictEntry *dict = keel::dicom::lookup_tag(el.tag);
        if (dict && !dict->keyword.empty()) {
            st.field(dict->keyword) = elementToValue(el, mr);
        } else {
            const keel::String privName = makePrivateFieldName(el.tag, mr);
            st.field(privName) = elementToValue(el, mr);
        }
    }
}

Value datasetToStruct(const keel::dicom::Dataset &ds, keel::Allocator *mr)
{
    Value st = Value::structure(mr);
    populateStructFromDataset(st, ds, mr);
    return st;
}

template <class T>
void transposeRowMajorToColMajor(const T *src,
                                 T *dst,
                                 keel::usize rows,
                                 keel::usize cols,
                                 keel::usize spp,
                                 keel::usize frames) noexcept
{
    if (spp == 1u && frames == 1u) {
        for (keel::usize r = 0u; r < rows; ++r) {
            const T *srcRow = src + r * cols;
            for (keel::usize c = 0u; c < cols; ++c) {
                dst[c * rows + r] = srcRow[c];
            }
        }
        return;
    }

    for (keel::usize f = 0u; f < frames; ++f) {
        for (keel::usize r = 0u; r < rows; ++r) {
            for (keel::usize c = 0u; c < cols; ++c) {
                const keel::usize srcBase = ((f * rows + r) * cols + c) * spp;
                for (keel::usize ch = 0u; ch < spp; ++ch) {
                    const keel::usize dstIdx = (((f * spp + ch) * cols + c) * rows) + r;
                    dst[dstIdx] = src[srcBase + ch];
                }
            }
        }
    }
}

Value pixelBufferToValue(const keel::dicom::PixelBuffer &pb, keel::Allocator *mr)
{
    if (pb.empty()) {
        return Value::Empty;
    }

    ValueType vt = ValueType::UINT16;
    switch (pb.sample_format) {
        case keel::dicom::SampleFormat::U8:  vt = ValueType::UINT8;  break;
        case keel::dicom::SampleFormat::I8:  vt = ValueType::INT8;   break;
        case keel::dicom::SampleFormat::U16: vt = ValueType::UINT16; break;
        case keel::dicom::SampleFormat::I16: vt = ValueType::INT16;  break;
        case keel::dicom::SampleFormat::U32: vt = ValueType::UINT32; break;
        case keel::dicom::SampleFormat::I32: vt = ValueType::INT32;  break;
    }

    const keel::usize rows = keel::as<keel::usize>(pb.rows);
    const keel::usize cols = keel::as<keel::usize>(pb.cols);
    const keel::usize spp = keel::as<keel::usize>(pb.samples_per_pixel);
    const keel::usize frames = keel::as<keel::usize>(pb.frames);

    Value out;
    if (frames > 1u) {
        const keel::usize dims[4] = {rows, cols, spp, frames};
        out = Value::matrixNDUninit(dims, 4, vt, mr);
    } else if (spp > 1u) {
        out = Value::matrix3dUninit(rows, cols, spp, vt, mr);
    } else {
        out = Value::matrixUninit(rows, cols, vt, mr);
    }

    switch (pb.sample_format) {
        case keel::dicom::SampleFormat::U8:
            transposeRowMajorToColMajor(
                pb.data.data(), out.uint8DataMut(), rows, cols, spp, frames);
            break;
        case keel::dicom::SampleFormat::I8:
            transposeRowMajorToColMajor(
                reinterpret_cast<const keel::i8 *>(pb.data.data()),
                out.int8DataMut(), rows, cols, spp, frames);
            break;
        case keel::dicom::SampleFormat::U16:
            transposeRowMajorToColMajor(
                reinterpret_cast<const keel::u16 *>(pb.data.data()),
                out.uint16DataMut(), rows, cols, spp, frames);
            break;
        case keel::dicom::SampleFormat::I16:
            transposeRowMajorToColMajor(
                reinterpret_cast<const keel::i16 *>(pb.data.data()),
                out.int16DataMut(), rows, cols, spp, frames);
            break;
        case keel::dicom::SampleFormat::U32:
            transposeRowMajorToColMajor(
                reinterpret_cast<const keel::u32 *>(pb.data.data()),
                out.uint32DataMut(), rows, cols, spp, frames);
            break;
        case keel::dicom::SampleFormat::I32:
            transposeRowMajorToColMajor(
                reinterpret_cast<const keel::i32 *>(pb.data.data()),
                out.int32DataMut(), rows, cols, spp, frames);
            break;
    }

    return out;
}

Value extractPaletteMap(const keel::dicom::Dataset &ds, keel::Allocator *mr)
{
    const auto photo = ds.get_string(keel::dicom::Tag{0x0028u, 0x0004u});
    if (!photo || *photo != "PALETTE COLOR") {
        return Value::Empty;
    }
    const keel::dicom::DataElement *rEl = ds.find(keel::dicom::Tag{0x0028u, 0x1201u});
    const keel::dicom::DataElement *gEl = ds.find(keel::dicom::Tag{0x0028u, 0x1202u});
    const keel::dicom::DataElement *bEl = ds.find(keel::dicom::Tag{0x0028u, 0x1203u});
    if (!rEl || !gEl || !bEl) {
        return Value::Empty;
    }
    const keel::usize n = keel::min(rEl->value.size(), keel::min(gEl->value.size(), bEl->value.size())) / 2u;
    if (n == 0u) {
        return Value::Empty;
    }

    keel::u16 bitsPerEntry = 16u;
    if (const keel::dicom::DataElement *desc = ds.find(keel::dicom::Tag{0x0028u, 0x1101u})) {
        if (desc->value.size() >= 6u) {
            const keel::u16 bpe = readU16(desc->value.data() + 4u, desc->big_endian);
            if (bpe == 8u || bpe == 16u) bitsPerEntry = bpe;
        }
    }
    const keel::f64 scale = (bitsPerEntry <= 8u) ? 255.0 : 65535.0;

    Value map = Value::matrixUninit(n, 3u, ValueType::DOUBLE, mr);
    keel::f64 *dst = map.doubleDataMut();
    for (keel::usize i = 0u; i < n; ++i) {
        const keel::u16 rv = readU16(rEl->value.data() + i * 2u, rEl->big_endian);
        const keel::u16 gv = readU16(gEl->value.data() + i * 2u, gEl->big_endian);
        const keel::u16 bv = readU16(bEl->value.data() + i * 2u, bEl->big_endian);
        dst[i] = keel::clamp(keel::as<keel::f64>(rv) / scale, 0.0, 1.0);
        dst[n + i] = keel::clamp(keel::as<keel::f64>(gv) / scale, 0.0, 1.0);
        dst[2u * n + i] = keel::clamp(keel::as<keel::f64>(bv) / scale, 0.0, 1.0);
    }
    return map;
}

template <class T>
void transposeColMajorToRowMajor(const T *src,
                                 T *dst,
                                 keel::usize rows,
                                 keel::usize cols,
                                 keel::usize spp,
                                 keel::usize frames) noexcept
{
    if (spp == 1u && frames == 1u) {
        for (keel::usize r = 0u; r < rows; ++r) {
            T *dstRow = dst + r * cols;
            for (keel::usize c = 0u; c < cols; ++c) {
                dstRow[c] = src[c * rows + r];
            }
        }
        return;
    }

    for (keel::usize f = 0u; f < frames; ++f) {
        for (keel::usize r = 0u; r < rows; ++r) {
            for (keel::usize c = 0u; c < cols; ++c) {
                const keel::usize dstBase = ((f * rows + r) * cols + c) * spp;
                for (keel::usize ch = 0u; ch < spp; ++ch) {
                    const keel::usize srcIdx = (((f * spp + ch) * cols + c) * rows) + r;
                    dst[dstBase + ch] = src[srcIdx];
                }
            }
        }
    }
}

keel::dicom::PixelBuffer valueToPixelBuffer(const Value &X, keel::u16 requestedBitsStored, keel::Allocator *mr)
{
    const Dims &d = X.dims();
    const keel::usize rows = d.rows();
    const keel::usize cols = d.cols();
    const keel::usize spp = d.dim(2);
    const keel::usize frames = d.dim(3);

    keel::dicom::PixelBuffer pb(mr);
    pb.rows = keel::as<keel::u32>(rows);
    pb.cols = keel::as<keel::u32>(cols);
    pb.samples_per_pixel = keel::as<keel::u16>(spp);
    pb.frames = keel::as<keel::u32>(frames);

    const keel::usize count = rows * cols * spp * frames;

    switch (X.type()) {
        case ValueType::LOGICAL: {
            pb.sample_format = keel::dicom::SampleFormat::U8;
            pb.bits_allocated = 8u;
            pb.bits_stored = (requestedBitsStored > 0u) ? requestedBitsStored : 1u;
            pb.data.resize(count);
            transposeColMajorToRowMajor(X.logicalData(), pb.data.data(), rows, cols, spp, frames);
            for (keel::usize i = 0u; i < count; ++i) {
                pb.data[i] = (pb.data[i] != 0u) ? keel::u8{1u} : keel::u8{0u};
            }
            break;
        }
        case ValueType::UINT8: {
            pb.sample_format = keel::dicom::SampleFormat::U8;
            pb.bits_allocated = 8u;
            pb.bits_stored = (requestedBitsStored > 0u) ? requestedBitsStored : 8u;
            pb.data.resize(count);
            transposeColMajorToRowMajor(X.uint8Data(), pb.data.data(), rows, cols, spp, frames);
            break;
        }
        case ValueType::INT8: {
            pb.sample_format = keel::dicom::SampleFormat::I8;
            pb.bits_allocated = 8u;
            pb.bits_stored = (requestedBitsStored > 0u) ? requestedBitsStored : 8u;
            pb.data.resize(count);
            transposeColMajorToRowMajor(
                X.int8Data(), reinterpret_cast<keel::i8 *>(pb.data.data()), rows, cols, spp, frames);
            break;
        }
        case ValueType::UINT16: {
            pb.sample_format = keel::dicom::SampleFormat::U16;
            pb.bits_allocated = 16u;
            pb.bits_stored = (requestedBitsStored > 0u) ? requestedBitsStored : 16u;
            pb.data.resize(count * 2u);
            transposeColMajorToRowMajor(
                X.uint16Data(), reinterpret_cast<keel::u16 *>(pb.data.data()), rows, cols, spp, frames);
            break;
        }
        case ValueType::INT16: {
            pb.sample_format = keel::dicom::SampleFormat::I16;
            pb.bits_allocated = 16u;
            pb.bits_stored = (requestedBitsStored > 0u) ? requestedBitsStored : 16u;
            pb.data.resize(count * 2u);
            transposeColMajorToRowMajor(
                X.int16Data(), reinterpret_cast<keel::i16 *>(pb.data.data()), rows, cols, spp, frames);
            break;
        }
        case ValueType::UINT32: {
            pb.sample_format = keel::dicom::SampleFormat::U32;
            pb.bits_allocated = 32u;
            pb.bits_stored = (requestedBitsStored > 0u) ? requestedBitsStored : 32u;
            pb.data.resize(count * 4u);
            transposeColMajorToRowMajor(
                X.uint32Data(), reinterpret_cast<keel::u32 *>(pb.data.data()), rows, cols, spp, frames);
            break;
        }
        case ValueType::INT32: {
            pb.sample_format = keel::dicom::SampleFormat::I32;
            pb.bits_allocated = 32u;
            pb.bits_stored = (requestedBitsStored > 0u) ? requestedBitsStored : 32u;
            pb.data.resize(count * 4u);
            transposeColMajorToRowMajor(
                X.int32Data(), reinterpret_cast<keel::i32 *>(pb.data.data()), rows, cols, spp, frames);
            break;
        }
        case ValueType::SINGLE: {
            pb.sample_format = keel::dicom::SampleFormat::U16;
            pb.bits_allocated = 16u;
            pb.bits_stored = (requestedBitsStored > 0u) ? requestedBitsStored : 16u;
            pb.data.resize(count * 2u);
            keel::u16 *dst = reinterpret_cast<keel::u16 *>(pb.data.data());
            const keel::f32 *src = X.singleData();
            for (keel::usize f = 0u; f < frames; ++f) {
                for (keel::usize r = 0u; r < rows; ++r) {
                    for (keel::usize c = 0u; c < cols; ++c) {
                        const keel::usize dstBase = ((f * rows + r) * cols + c) * spp;
                        for (keel::usize ch = 0u; ch < spp; ++ch) {
                            const keel::usize srcIdx = (((f * spp + ch) * cols + c) * rows) + r;
                            const keel::f64 v = keel::as<keel::f64>(src[srcIdx]);
                            const keel::f64 clamped = keel::is_nan(v) ? 0.0 : keel::clamp(v, 0.0, 1.0);
                            dst[dstBase + ch] = keel::as<keel::u16>(keel::round(clamped * 65535.0));
                        }
                    }
                }
            }
            break;
        }
        default: {
            pb.sample_format = keel::dicom::SampleFormat::U16;
            pb.bits_allocated = 16u;
            pb.bits_stored = (requestedBitsStored > 0u) ? requestedBitsStored : 16u;
            pb.data.resize(count * 2u);
            keel::u16 *dst = reinterpret_cast<keel::u16 *>(pb.data.data());
            const keel::f64 *src = X.doubleData();
            for (keel::usize f = 0u; f < frames; ++f) {
                for (keel::usize r = 0u; r < rows; ++r) {
                    for (keel::usize c = 0u; c < cols; ++c) {
                        const keel::usize dstBase = ((f * rows + r) * cols + c) * spp;
                        for (keel::usize ch = 0u; ch < spp; ++ch) {
                            const keel::usize srcIdx = (((f * spp + ch) * cols + c) * rows) + r;
                            const keel::f64 v = src[srcIdx];
                            const keel::f64 clamped = keel::is_nan(v) ? 0.0 : keel::clamp(v, 0.0, 1.0);
                            dst[dstBase + ch] = keel::as<keel::u16>(keel::round(clamped * 65535.0));
                        }
                    }
                }
            }
            break;
        }
    }

    return pb;
}

void applyMetadataStructToOptions(const Value &metadata,
                                  const DicomWriteParams &params,
                                  DicomWriteParams &merged,
                                  keel::Array<keel::dicom::DataElement> &extraElements,
                                  keel::Allocator *mr)
{
    auto strField = [&](keel::StringRef key) -> keel::String {
        if (metadata.hasField(key)) {
            const Value &v = metadata.field(key);
            if (v.isChar() || v.isString()) return v.toString(mr);
        }
        return keel::String(mr);
    };

    if (merged.modality.empty()) merged.modality = strField("Modality");
    if (merged.sopClassUid.empty()) merged.sopClassUid = strField("SOPClassUID");
    if (merged.photometricInterpretation.empty())
        merged.photometricInterpretation = strField("PhotometricInterpretation");
    if (merged.patientName.empty()) merged.patientName = strField("PatientName");
    if (merged.patientId.empty()) merged.patientId = strField("PatientID");
    if (merged.studyDescription.empty()) merged.studyDescription = strField("StudyDescription");
    if (merged.seriesDescription.empty()) merged.seriesDescription = strField("SeriesDescription");

    if (merged.bitsStored == 0u && metadata.hasField("BitsStored")) {
        const Value &v = metadata.field("BitsStored");
        if (v.isNumeric() && v.numel() == 1u) {
            const keel::f64 bs = v.toScalar();
            if (bs >= 1.0 && bs <= 32.0) merged.bitsStored = keel::as<keel::u16>(bs);
        }
    }

    if (merged.pixelSpacingRow <= 0.0 && metadata.hasField("PixelSpacing")) {
        const Value &v = metadata.field("PixelSpacing");
        if (v.isNumeric() && v.numel() >= 2u) {
            merged.pixelSpacingRow = v.elemAsDouble(0u);
            merged.pixelSpacingCol = v.elemAsDouble(1u);
        }
    }

    if (!merged.hasRescale && (metadata.hasField("RescaleSlope") || metadata.hasField("RescaleIntercept"))) {
        merged.hasRescale = true;
        if (metadata.hasField("RescaleSlope") && metadata.field("RescaleSlope").isNumeric() &&
            metadata.field("RescaleSlope").numel() >= 1u) {
            merged.rescaleSlope = metadata.field("RescaleSlope").elemAsDouble(0u);
        }
        if (metadata.hasField("RescaleIntercept") && metadata.field("RescaleIntercept").isNumeric() &&
            metadata.field("RescaleIntercept").numel() >= 1u) {
            merged.rescaleIntercept = metadata.field("RescaleIntercept").elemAsDouble(0u);
        }
    }

    if (!merged.hasWindow && (metadata.hasField("WindowCenter") || metadata.hasField("WindowWidth"))) {
        merged.hasWindow = true;
        if (metadata.hasField("WindowCenter") && metadata.field("WindowCenter").isNumeric() &&
            metadata.field("WindowCenter").numel() >= 1u) {
            merged.windowCenter = metadata.field("WindowCenter").elemAsDouble(0u);
        }
        if (metadata.hasField("WindowWidth") && metadata.field("WindowWidth").isNumeric() &&
            metadata.field("WindowWidth").numel() >= 1u) {
            merged.windowWidth = metadata.field("WindowWidth").elemAsDouble(0u);
        }
    }

    if (params.writePrivate) {
        const keel::Array<keel::String> names = metadata.fieldNamesInOrder(mr);
        for (keel::usize i = 0u; i < names.size(); ++i) {
            const keel::StringRef fn = names[i].as_ref();
            if (fn.size() == 17u && fn.starts_with("Private_") && fn[12] == '_') {
                keel::u16 grp = 0u;
                keel::u16 elm = 0u;
                if (parseHex4(fn.substr(8u, 4u), grp) && parseHex4(fn.substr(13u, 4u), elm)) {
                    const Value &v = metadata.field(fn);
                    keel::dicom::DataElement de(mr);
                    de.tag = keel::dicom::Tag{grp, elm};
                    if (v.isChar() || v.isString()) {
                        const keel::String s = v.toString(mr);
                        de.vr = (elm <= 0x00FFu) ? keel::dicom::Vr::Lo : keel::dicom::Vr::Ob;
                        de.value.resize(s.size());
                        if (!s.empty()) {
                            keel::mem_copy(de.value.data(), s.data(), s.size());
                        }
                        extraElements.push_back(keel::move(de));
                    } else if (v.type() == ValueType::UINT8 || v.type() == ValueType::INT8) {
                        de.vr = keel::dicom::Vr::Ob;
                        de.value.resize(v.numel());
                        if (v.numel() > 0u) {
                            keel::mem_copy(de.value.data(), v.rawData(), v.numel());
                        }
                        extraElements.push_back(keel::move(de));
                    }
                }
            }
        }
    }
}

keel::Array<keel::u8> encodeDicomImpl(const Value &X,
                                      const DicomWriteParams &params,
                                      keel::ArrayRef<keel::dicom::DataElement> extraElements,
                                      keel::Allocator *mr)
{
    const keel::dicom::PixelBuffer pb = valueToPixelBuffer(X, params.bitsStored, mr);
    keel::dicom::WriteOptions wopts;
    if (!params.modality.empty()) wopts.modality = params.modality.as_ref();
    if (!params.sopClassUid.empty()) wopts.sop_class_uid = params.sopClassUid.as_ref();
    if (!params.photometricInterpretation.empty())
        wopts.photometric_interpretation = params.photometricInterpretation.as_ref();
    if (!params.patientName.empty()) wopts.patient_name = params.patientName.as_ref();
    if (!params.patientId.empty()) wopts.patient_id = params.patientId.as_ref();
    if (!params.studyDescription.empty()) wopts.study_description = params.studyDescription.as_ref();
    if (!params.seriesDescription.empty()) wopts.series_description = params.seriesDescription.as_ref();
    wopts.bits_stored = pb.bits_stored;
    wopts.pixel_spacing_row = params.pixelSpacingRow;
    wopts.pixel_spacing_col = params.pixelSpacingCol;
    wopts.has_rescale = params.hasRescale;
    wopts.rescale_slope = params.rescaleSlope;
    wopts.rescale_intercept = params.rescaleIntercept;
    wopts.has_window = params.hasWindow;
    wopts.window_center = params.windowCenter;
    wopts.window_width = params.windowWidth;
    wopts.extra_elements = extraElements;

    auto enc = keel::dicom::encode_dicom(pb, wopts, mr);
    if (enc.is_err()) {
        throw Error("dicomwrite: failed to encode DICOM stream",
                    0, 0, "dicomwrite", "", "numkit:dicomwrite:encodeFailed");
    }
    return keel::move(enc.value());
}

} // namespace

bool isdicom(keel::ByteRef bytes)
{
    return keel::dicom::is_dicom_bytes(bytes);
}

bool isdicom(const keel::ByteReader &reader)
{
    const keel::u64 fileSz = reader.size();
    if (fileSz < 8u) return false;
    keel::u8 hdr[256];
    auto rd = reader.read_at(0u, keel::MutByteRef(hdr, sizeof(hdr)));
    if (rd.is_err() || rd.value() < 8u) return false;
    return keel::dicom::is_dicom_bytes(keel::ByteRef(hdr, rd.value()));
}

bool isdicom(keel::StringRef path)
{
    isdicom_argcheck(path);
    auto r = keel::FileReader::open(path);
    if (r.is_err()) {
        throw Error(keel::format("isdicom: unable to open file '{}' for reading", path),
                    0, 0, "isdicom", "", "numkit:isdicom:fileOpen");
    }
    return isdicom(r.value());
}

keel::String dicomuid(keel::Allocator *mr)
{
    return keel::dicom::generate_uid(mr);
}

Value dicominfoFromBytes(keel::ByteRef bytes,
                         keel::StringRef filename,
                         keel::Allocator *mr)
{
    dicominfo_argcheck(filename);
    keel::dicom::ReadOptions opts;
    opts.retain_pixel_data = false;
    auto docRes = keel::dicom::parse_dicom(bytes, opts, mr);
    if (docRes.is_err()) {
        throw Error(keel::format("dicominfo: '{}' is not a valid DICOM file", filename),
                    0, 0, "dicominfo", "", "numkit:dicominfo:notDICOM");
    }
    const keel::dicom::Document &doc = docRes.value();

    Value info = Value::structure(mr);
    info.field("Filename") = Value::fromString(filename, mr);
    info.field("FileModDate") = Value::fromString("", mr);
    info.field("FileSize") = Value::scalar(keel::as<keel::f64>(doc.file_size), mr);
    info.field("Format") = Value::fromString("DICOM", mr);
    info.field("FormatVersion") = Value::scalar(3.0, mr);

    const auto colsOpt = doc.dataset.get_u32(keel::dicom::Tag{0x0028u, 0x0011u});
    const auto rowsOpt = doc.dataset.get_u32(keel::dicom::Tag{0x0028u, 0x0010u});
    const auto bitsAllocOpt = doc.dataset.get_u32(keel::dicom::Tag{0x0028u, 0x0100u});
    const auto bitsStoredOpt = doc.dataset.get_u32(keel::dicom::Tag{0x0028u, 0x0101u});
    const auto sppOpt = doc.dataset.get_u32(keel::dicom::Tag{0x0028u, 0x0002u});
    const auto photoOpt = doc.dataset.get_string(keel::dicom::Tag{0x0028u, 0x0004u}, mr);

    info.field("Width") = colsOpt ? makeU16Scalar(keel::as<keel::u16>(*colsOpt), mr) : Value::Empty;
    info.field("Height") = rowsOpt ? makeU16Scalar(keel::as<keel::u16>(*rowsOpt), mr) : Value::Empty;
    if (bitsStoredOpt) {
        info.field("BitDepth") = makeU16Scalar(keel::as<keel::u16>(*bitsStoredOpt), mr);
    } else if (bitsAllocOpt) {
        info.field("BitDepth") = makeU16Scalar(keel::as<keel::u16>(*bitsAllocOpt), mr);
    } else {
        info.field("BitDepth") = Value::Empty;
    }

    keel::StringRef colorType = "";
    if (photoOpt) {
        if (*photoOpt == "MONOCHROME1" || *photoOpt == "MONOCHROME2") {
            colorType = "grayscale";
        } else if (*photoOpt == "PALETTE COLOR") {
            colorType = "indexed";
        } else if (*photoOpt == "RGB" || photoOpt->starts_with("YBR")) {
            colorType = "truecolor";
        }
    } else if (sppOpt) {
        if (*sppOpt == 1u) colorType = "grayscale";
        else if (*sppOpt >= 3u) colorType = "truecolor";
    }
    info.field("ColorType") = Value::fromString(colorType, mr);

    populateStructFromDataset(info, doc.meta, mr);
    populateStructFromDataset(info, doc.dataset, mr);
    return info;
}

Value dicominfo(keel::StringRef path, keel::Allocator *mr)
{
    dicominfo_argcheck(path);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto rawRes = keel::fs_read_file(path, scratch.allocator());
    if (rawRes.is_err()) {
        throw Error(keel::format("dicominfo: unable to open file '{}' for reading", path),
                    0, 0, "dicominfo", "", "numkit:dicominfo:fileOpen");
    }
    return dicominfoFromBytes(rawRes.value().as_ref(), path, mr);
}

keel::Pair<Value, Value> dicomreadWithMapFromBytes(keel::ByteRef bytes,
                                                   keel::Allocator *mr)
{
    dicomread_argcheck(bytes);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto docRes = keel::dicom::parse_dicom(bytes, keel::dicom::ReadOptions{}, scratch.allocator());
    if (docRes.is_err()) {
        throw Error("dicomread: input is not a valid DICOM stream",
                    0, 0, "dicomread", "", "numkit:dicomread:notDICOM");
    }
    auto pixRes = keel::dicom::decode_dicom_pixels(docRes.value(), scratch.allocator());
    if (pixRes.is_err()) {
        throw Error("dicomread: unsupported or corrupted DICOM pixel stream",
                    0, 0, "dicomread", "", "numkit:dicomread:decodeFailed");
    }
    Value img = pixelBufferToValue(pixRes.value(), mr);
    Value map = extractPaletteMap(docRes.value().dataset, mr);
    return {keel::move(img), keel::move(map)};
}

Value dicomreadFromBytes(keel::ByteRef bytes, keel::Allocator *mr)
{
    return dicomreadWithMapFromBytes(bytes, mr).first;
}

keel::Pair<Value, Value> dicomreadWithMap(keel::StringRef path, keel::Allocator *mr)
{
    if (path.empty()) {
        throw Error("dicomread: filename must be a non-empty character vector or string scalar",
                    0, 0, "dicomread", "", "numkit:dicomread:emptyFilename");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto rawRes = keel::fs_read_file(path, scratch.allocator());
    if (rawRes.is_err()) {
        throw Error(keel::format("dicomread: unable to open file '{}' for reading", path),
                    0, 0, "dicomread", "", "numkit:dicomread:fileOpen");
    }
    return dicomreadWithMapFromBytes(rawRes.value().as_ref(), mr);
}

Value dicomread(keel::StringRef path, keel::Allocator *mr)
{
    return dicomreadWithMap(path, mr).first;
}

keel::Array<keel::u8> dicomwriteToBytes(const Value &X,
                                        const DicomWriteParams &params,
                                        keel::Allocator *mr)
{
    dicomwrite_argcheck(X);
    return encodeDicomImpl(X, params, keel::ArrayRef<keel::dicom::DataElement>{}, mr);
}

keel::Array<keel::u8> dicomwriteToBytes(const Value &X,
                                        const Value &metadata,
                                        const DicomWriteParams &params,
                                        keel::Allocator *mr)
{
    dicomwrite_argcheck(X);
    dicomwriteMetadata_argcheck(metadata);
    DicomWriteParams merged = params.clone(mr);
    keel::Array<keel::dicom::DataElement> extraElements(mr);
    applyMetadataStructToOptions(metadata, params, merged, extraElements, mr);
    return encodeDicomImpl(X, merged, extraElements.as_ref(), mr);
}

void dicomwrite(const Value &X,
                keel::StringRef path,
                const DicomWriteParams &params,
                keel::Allocator *mr)
{
    if (path.empty()) {
        throw Error("dicomwrite: filename must be a non-empty character vector or string scalar",
                    0, 0, "dicomwrite", "", "numkit:dicomwrite:emptyFilename");
    }
    const keel::Array<keel::u8> bytes = dicomwriteToBytes(X, params, mr);
    if (keel::fs_write_file(path, bytes.as_ref()).is_err()) {
        throw Error(keel::format("dicomwrite: failed to write output file '{}'", path),
                    0, 0, "dicomwrite", "", "numkit:dicomwrite:fileOpen");
    }
}

void dicomwrite(const Value &X,
                keel::StringRef path,
                const Value &metadata,
                const DicomWriteParams &params,
                keel::Allocator *mr)
{
    if (path.empty()) {
        throw Error("dicomwrite: filename must be a non-empty character vector or string scalar",
                    0, 0, "dicomwrite", "", "numkit:dicomwrite:emptyFilename");
    }
    const keel::Array<keel::u8> bytes = dicomwriteToBytes(X, metadata, params, mr);
    if (keel::fs_write_file(path, bytes.as_ref()).is_err()) {
        throw Error(keel::format("dicomwrite: failed to write output file '{}'", path),
                    0, 0, "dicomwrite", "", "numkit:dicomwrite:fileOpen");
    }
}

} // namespace numkit::image

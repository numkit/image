// modules/image/src/io/dicom.cpp
//
// Engine-free DICOM / DICONDE compute implementation backed by keel::dicom.

#include <keel/algo.h>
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
#include <numkit/image.hpp>
#include <numkit/sys/fs_context.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/arg_parser.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>
#include <numkit/value/transform.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/struct_ops.hpp>
#include <stem/image.h>

#include "keel/dicom.h"

namespace numkit::image {

namespace {

struct DicomWriteParams {
    keel::String modality;
    keel::String sopClassUid;
    keel::String photometricInterpretation;
    keel::String patientName;
    keel::String patientId;
    keel::String studyDescription;
    keel::String seriesDescription;
    keel::u16 bitsStored = 0;
    keel::f64 pixelSpacingRow = 0.0;
    keel::f64 pixelSpacingCol = 0.0;
    bool hasRescale = false;
    keel::f64 rescaleSlope = 1.0;
    keel::f64 rescaleIntercept = 0.0;
    bool hasWindow = false;
    keel::f64 windowCenter = 0.0;
    keel::f64 windowWidth = 0.0;
    bool writePrivate = true;

    [[nodiscard]] DicomWriteParams clone(keel::Allocator *alloc = nullptr) const
    {
        DicomWriteParams cp;
        cp.modality = modality.clone(alloc);
        cp.sopClassUid = sopClassUid.clone(alloc);
        cp.photometricInterpretation = photometricInterpretation.clone(alloc);
        cp.patientName = patientName.clone(alloc);
        cp.patientId = patientId.clone(alloc);
        cp.studyDescription = studyDescription.clone(alloc);
        cp.seriesDescription = seriesDescription.clone(alloc);
        cp.bitsStored = bitsStored;
        cp.pixelSpacingRow = pixelSpacingRow;
        cp.pixelSpacingCol = pixelSpacingCol;
        cp.hasRescale = hasRescale;
        cp.rescaleSlope = rescaleSlope;
        cp.rescaleIntercept = rescaleIntercept;
        cp.hasWindow = hasWindow;
        cp.windowCenter = windowCenter;
        cp.windowWidth = windowWidth;
        cp.writePrivate = writePrivate;
        return cp;
    }
};

void checkIsdicomArgs(keel::StringRef path)
{
    if (path.empty()) {
        throw Error("isdicom: filename must be a non-empty character vector or string scalar",
                    0, 0, "isdicom", "", "numkit:isdicom:emptyFilename");
    }
}

void checkDicominfoArgs(keel::StringRef filename)
{
    if (filename.empty()) {
        throw Error("dicominfo: filename must be a non-empty character vector or string scalar",
                    0, 0, "dicominfo", "", "numkit:dicominfo:emptyFilename");
    }
}

void checkDicomreadArgs(keel::ByteRef bytes)
{
    if (bytes.empty()) {
        throw Error("dicomread: input file is empty or not a valid DICOM stream",
                    0, 0, "dicomread", "", "numkit:dicomread:notDICOM");
    }
}

void checkDicomwriteArgs(const Value &X)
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

void checkDicomwriteMetadataArgs(const Value &metadata)
{
    if (!metadata.isStruct() || metadata.numel() != 1u) {
        throw Error(keel::format("dicomwrite: metadata argument must be a 1x1 struct (got {} {})",
                                 metadata.dims().toString(),
                                 mtypeName(metadata.type())),
                    0, 0, "dicomwrite", "", "numkit:dicomwrite:invalidMetadata");
    }
}

Value makeU16Scalar(keel::u16 v, keel::Allocator *mr)
{
    return fromBuffer(Dims(1u, 1u), keel::ArrayRef<keel::u16>(&v, 1u), ValueType::UINT16, mr);
}

Value datasetToStruct(const keel::dicom::Dataset &ds, keel::Allocator *mr);

Value elementToValue(const keel::dicom::DataElement &elem, keel::Allocator *mr)
{
    using keel::dicom::Vr;
    const keel::ByteRef b = elem.value.as_ref();
    const bool be = elem.big_endian;

    switch (elem.vr) {
        case Vr::Sq: {
            Value sq = structs::create(mr);
            keel::usize itemIdx = 0u;
            keel::for_each(elem.items(), [&](const keel::dicom::Dataset &sub) {
                const keel::String itemName = keel::format("Item_{}", ++itemIdx);
                structs::fieldMut(sq, itemName) = datasetToStruct(sub, mr);
            });
            return sq;
        }
        case Vr::Us:
        case Vr::Ow: {
            const keel::usize n = b.size() / 2u;
            if (n == 0u) return Value::matrix(0u, 0u, ValueType::UINT16, mr);
            Value out = Value::matrixUninit(n, 1u, ValueType::UINT16, mr);
            stem::image::dicom_decode_u16(b, be, out.asMutArrayRef<keel::u16>());
            return out;
        }
        case Vr::Ss: {
            const keel::usize n = b.size() / 2u;
            if (n == 0u) return Value::matrix(0u, 0u, ValueType::INT16, mr);
            Value out = Value::matrixUninit(n, 1u, ValueType::INT16, mr);
            stem::image::dicom_decode_i16(b, be, out.asMutArrayRef<keel::i16>());
            return out;
        }
        case Vr::Ul:
        case Vr::Ol: {
            const keel::usize n = b.size() / 4u;
            if (n == 0u) return Value::matrix(0u, 0u, ValueType::UINT32, mr);
            Value out = Value::matrixUninit(n, 1u, ValueType::UINT32, mr);
            stem::image::dicom_decode_u32(b, be, out.asMutArrayRef<keel::u32>());
            return out;
        }
        case Vr::Sl: {
            const keel::usize n = b.size() / 4u;
            if (n == 0u) return Value::matrix(0u, 0u, ValueType::INT32, mr);
            Value out = Value::matrixUninit(n, 1u, ValueType::INT32, mr);
            stem::image::dicom_decode_i32(b, be, out.asMutArrayRef<keel::i32>());
            return out;
        }
        case Vr::Uv:
        case Vr::Ov: {
            const keel::usize n = b.size() / 8u;
            if (n == 0u) return Value::matrix(0u, 0u, ValueType::UINT64, mr);
            Value out = Value::matrixUninit(n, 1u, ValueType::UINT64, mr);
            stem::image::dicom_decode_u64(b, be, out.asMutArrayRef<keel::u64>());
            return out;
        }
        case Vr::Sv: {
            const keel::usize n = b.size() / 8u;
            if (n == 0u) return Value::matrix(0u, 0u, ValueType::INT64, mr);
            Value out = Value::matrixUninit(n, 1u, ValueType::INT64, mr);
            stem::image::dicom_decode_i64(b, be, out.asMutArrayRef<keel::i64>());
            return out;
        }
        case Vr::Fl:
        case Vr::Of: {
            const keel::usize n = b.size() / 4u;
            if (n == 0u) return Value::matrix(0u, 0u, ValueType::SINGLE, mr);
            Value out = Value::matrixUninit(n, 1u, ValueType::SINGLE, mr);
            stem::image::dicom_decode_f32(b, be, out.asMutArrayRef<keel::f32>());
            return out;
        }
        case Vr::Fd:
        case Vr::Od: {
            const keel::usize n = b.size() / 8u;
            if (n == 0u) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
            Value out = Value::matrixUninit(n, 1u, ValueType::DOUBLE, mr);
            stem::image::dicom_decode_f64(b, be, out.asMutArrayRef<keel::f64>());
            return out;
        }
        case Vr::At: {
            const keel::usize pairs = b.size() / 4u;
            if (pairs == 0u) return Value::matrix(0u, 0u, ValueType::UINT16, mr);
            Value out = Value::matrixUninit(pairs * 2u, 1u, ValueType::UINT16, mr);
            stem::image::dicom_decode_u16(b.slice(0u, pairs * 4u), be, out.asMutArrayRef<keel::u16>());
            return out;
        }
        case Vr::Ds:
        case Vr::Is: {
            const keel::Array<keel::f64> vals = keel::dicom::element_to_f64_array(elem, mr);
            if (vals.empty()) return Value::Empty;
            if (vals.size() == 1u) return Value::scalar(vals[0], mr);
            return fromCol(vals.as_ref(), mr);
        }
        case Vr::Ob:
        case Vr::Un:
        case Vr::Unknown: {
            if (b.empty()) return Value::matrix(0u, 0u, ValueType::UINT8, mr);
            return fromCol(b, mr);
        }
        default: {
            const keel::String s = keel::dicom::element_to_string(elem, mr);
            return Value::fromString(s, mr);
        }
    }
}

void populateStructFromDataset(Value &st, const keel::dicom::Dataset &ds, keel::Allocator *mr)
{
    keel::for_each(ds.elements, [&](const keel::dicom::DataElement &el) {
        // Skip PixelData and group-length tags in metadata structs.
        if (el.tag == keel::dicom::Tag{0x7FE0u, 0x0010u} || el.tag.element == 0x0000u) {
            return;
        }
        const keel::dicom::TagDictEntry *dict = keel::dicom::lookup_tag(el.tag);
        if (dict && !dict->keyword.empty()) {
            structs::fieldMut(st, dict->keyword) = elementToValue(el, mr);
        } else {
            const keel::String privName = stem::image::dicom_format_private_tag(el.tag.group, el.tag.element, mr);
            structs::fieldMut(st, privName) = elementToValue(el, mr);
        }
    });
}

Value datasetToStruct(const keel::dicom::Dataset &ds, keel::Allocator *mr)
{
    Value st = structs::create(mr);
    populateStructFromDataset(st, ds, mr);
    return st;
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

    const keel::ByteRef src = pb.data.as_ref();
    switch (pb.sample_format) {
        case keel::dicom::SampleFormat::U8:
            stem::image::dicom_interleaved_rm_to_planar_cm(
                src, rows, cols, spp, frames, out.asMutArrayRef<keel::u8>());
            break;
        case keel::dicom::SampleFormat::I8:
            stem::image::dicom_interleaved_rm_to_planar_cm(
                src, rows, cols, spp, frames, out.asMutArrayRef<keel::i8>());
            break;
        case keel::dicom::SampleFormat::U16:
            stem::image::dicom_interleaved_rm_to_planar_cm(
                src, rows, cols, spp, frames, out.asMutArrayRef<keel::u16>());
            break;
        case keel::dicom::SampleFormat::I16:
            stem::image::dicom_interleaved_rm_to_planar_cm(
                src, rows, cols, spp, frames, out.asMutArrayRef<keel::i16>());
            break;
        case keel::dicom::SampleFormat::U32:
            stem::image::dicom_interleaved_rm_to_planar_cm(
                src, rows, cols, spp, frames, out.asMutArrayRef<keel::u32>());
            break;
        case keel::dicom::SampleFormat::I32:
            stem::image::dicom_interleaved_rm_to_planar_cm(
                src, rows, cols, spp, frames, out.asMutArrayRef<keel::i32>());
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
        bitsPerEntry = stem::image::dicom_palette_bits_per_entry(desc->value.as_ref(), desc->big_endian);
    }
    const keel::f64 scale = (bitsPerEntry <= 8u) ? 255.0 : 65535.0;

    Value map = Value::matrixUninit(n, 3u, ValueType::DOUBLE, mr);
    stem::image::dicom_decode_palette_lut(
        rEl->value.as_ref(), rEl->big_endian,
        gEl->value.as_ref(), gEl->big_endian,
        bEl->value.as_ref(), bEl->big_endian,
        n, scale, map.asMutArrayRef<keel::f64>());
    return map;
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
    const ValueType vt = X.type();
    const keel::usize bw = intBitWidth(vt);
    const bool isSigned = isSignedIntegerType(vt);

    if (X.isLogical()) {
        pb.sample_format = keel::dicom::SampleFormat::U8;
        pb.bits_allocated = 8u;
        pb.bits_stored = (requestedBitsStored > 0u) ? requestedBitsStored : 1u;
        pb.data.resize(count);
        stem::image::dicom_planar_cm_logical_to_interleaved_rm(
            keel::ArrayRef<keel::u8>(X.logicalData(), count), rows, cols, spp, frames, pb.data.as_mut_ref());
    } else if (bw == 8u) {
        pb.sample_format = isSigned ? keel::dicom::SampleFormat::I8 : keel::dicom::SampleFormat::U8;
        pb.bits_allocated = 8u;
        pb.bits_stored = (requestedBitsStored > 0u) ? requestedBitsStored : 8u;
        pb.data.resize(count);
        if (isSigned) {
            stem::image::dicom_planar_cm_to_interleaved_rm(
                X.asArrayRef<keel::i8>(), rows, cols, spp, frames, pb.data.as_mut_ref());
        } else {
            stem::image::dicom_planar_cm_to_interleaved_rm(
                X.asArrayRef<keel::u8>(), rows, cols, spp, frames, pb.data.as_mut_ref());
        }
    } else if (bw == 16u) {
        pb.sample_format = isSigned ? keel::dicom::SampleFormat::I16 : keel::dicom::SampleFormat::U16;
        pb.bits_allocated = 16u;
        pb.bits_stored = (requestedBitsStored > 0u) ? requestedBitsStored : 16u;
        pb.data.resize(count * 2u);
        if (isSigned) {
            stem::image::dicom_planar_cm_to_interleaved_rm(
                X.asArrayRef<keel::i16>(), rows, cols, spp, frames, pb.data.as_mut_ref());
        } else {
            stem::image::dicom_planar_cm_to_interleaved_rm(
                X.asArrayRef<keel::u16>(), rows, cols, spp, frames, pb.data.as_mut_ref());
        }
    } else if (bw == 32u) {
        pb.sample_format = isSigned ? keel::dicom::SampleFormat::I32 : keel::dicom::SampleFormat::U32;
        pb.bits_allocated = 32u;
        pb.bits_stored = (requestedBitsStored > 0u) ? requestedBitsStored : 32u;
        pb.data.resize(count * 4u);
        if (isSigned) {
            stem::image::dicom_planar_cm_to_interleaved_rm(
                X.asArrayRef<keel::i32>(), rows, cols, spp, frames, pb.data.as_mut_ref());
        } else {
            stem::image::dicom_planar_cm_to_interleaved_rm(
                X.asArrayRef<keel::u32>(), rows, cols, spp, frames, pb.data.as_mut_ref());
        }
    } else {
        pb.sample_format = keel::dicom::SampleFormat::U16;
        pb.bits_allocated = 16u;
        pb.bits_stored = (requestedBitsStored > 0u) ? requestedBitsStored : 16u;
        pb.data.resize(count * 2u);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        stem::image::dicom_planar_cm_unit_f64_to_interleaved_rm_u16(
            X.viewDouble(scratch), rows, cols, spp, frames, pb.data.as_mut_ref());
    }

    return pb;
}

void applyMetadataStructToOptions(const Value &metadata,
                                  const DicomWriteParams &params,
                                  DicomWriteParams &merged,
                                  keel::Array<keel::dicom::DataElement> &extraElements,
                                  keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto strField = [&](keel::StringRef key) -> keel::String {
        if (structs::hasField(metadata, key)) {
            const Value &v = structs::field(metadata, key);
            if (v.isText()) return v.toString(mr);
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

    if (merged.bitsStored == 0u && structs::hasField(metadata, "BitsStored")) {
        const Value &v = structs::field(metadata, "BitsStored");
        if (v.isNumeric() && v.numel() == 1u) {
            const keel::f64 bs = v.toScalar();
            if (bs >= 1.0 && bs <= 32.0) merged.bitsStored = keel::as<keel::u16>(bs);
        }
    }

    if (merged.pixelSpacingRow <= 0.0 && structs::hasField(metadata, "PixelSpacing")) {
        const Value &v = structs::field(metadata, "PixelSpacing");
        if (v.isNumeric() && v.numel() >= 2u) {
            const auto ps = v.viewDouble(scratch);
            merged.pixelSpacingRow = ps[0];
            merged.pixelSpacingCol = ps[1];
        }
    }

    if (!merged.hasRescale && (structs::hasField(metadata, "RescaleSlope") || structs::hasField(metadata, "RescaleIntercept"))) {
        merged.hasRescale = true;
        if (structs::hasField(metadata, "RescaleSlope") && structs::field(metadata, "RescaleSlope").isNumeric() &&
            structs::field(metadata, "RescaleSlope").numel() >= 1u) {
            merged.rescaleSlope = structs::field(metadata, "RescaleSlope").viewDouble(scratch)[0];
        }
        if (structs::hasField(metadata, "RescaleIntercept") && structs::field(metadata, "RescaleIntercept").isNumeric() &&
            structs::field(metadata, "RescaleIntercept").numel() >= 1u) {
            merged.rescaleIntercept = structs::field(metadata, "RescaleIntercept").viewDouble(scratch)[0];
        }
    }

    if (!merged.hasWindow && (structs::hasField(metadata, "WindowCenter") || structs::hasField(metadata, "WindowWidth"))) {
        merged.hasWindow = true;
        if (structs::hasField(metadata, "WindowCenter") && structs::field(metadata, "WindowCenter").isNumeric() &&
            structs::field(metadata, "WindowCenter").numel() >= 1u) {
            merged.windowCenter = structs::field(metadata, "WindowCenter").viewDouble(scratch)[0];
        }
        if (structs::hasField(metadata, "WindowWidth") && structs::field(metadata, "WindowWidth").isNumeric() &&
            structs::field(metadata, "WindowWidth").numel() >= 1u) {
            merged.windowWidth = structs::field(metadata, "WindowWidth").viewDouble(scratch)[0];
        }
    }

    if (params.writePrivate) {
        const keel::Array<keel::String> names = structs::fieldNamesInOrder(metadata, mr);
        keel::for_each(names, [&](const keel::String &name) {
            const keel::StringRef fn = name.as_ref();
            keel::u16 grp = 0u;
            keel::u16 elm = 0u;
            if (!stem::image::dicom_parse_private_tag(fn, grp, elm)) return;
            const Value &v = structs::field(metadata, fn);
            keel::dicom::DataElement de(mr);
            de.tag = keel::dicom::Tag{grp, elm};
            if (v.isText()) {
                const keel::String s = v.toString(mr);
                de.vr = (elm <= 0x00FFu) ? keel::dicom::Vr::Lo : keel::dicom::Vr::Ob;
                de.value.resize(s.size());
                if (!s.empty()) {
                    keel::mem_copy(de.value.data(), s.data(), s.size());
                }
                extraElements.push_back(keel::move(de));
            } else if (v.type() == ValueType::UINT8) {
                de.vr = keel::dicom::Vr::Ob;
                de.value.resize(v.numel());
                if (v.numel() > 0u) {
                    keel::mem_copy(de.value.data(), v.uint8Data(), v.numel());
                }
                extraElements.push_back(keel::move(de));
            } else if (v.type() == ValueType::INT8) {
                de.vr = keel::dicom::Vr::Ob;
                de.value.resize(v.numel());
                if (v.numel() > 0u) {
                    keel::mem_copy(de.value.data(), v.int8Data(), v.numel());
                }
                extraElements.push_back(keel::move(de));
            }
        });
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

bool isdicomBytes(keel::ByteRef bytes)
{
    return keel::dicom::is_dicom_bytes(bytes);
}

bool isdicomStream(const keel::ByteReader &reader)
{
    const keel::u64 fileSz = reader.size();
    if (fileSz < 8u) return false;
    keel::u8 hdr[256];
    auto rd = reader.read_at(0u, keel::MutByteRef(hdr, sizeof(hdr)));
    if (rd.is_err() || rd.value() < 8u) return false;
    return isdicomBytes(keel::ByteRef(hdr, rd.value()));
}

Value dicominfoFromBytes(keel::ByteRef bytes,
                         keel::StringRef filename,
                         keel::Allocator *mr)
{
    checkDicominfoArgs(filename);
    keel::dicom::ReadOptions opts;
    opts.retain_pixel_data = false;
    auto docRes = keel::dicom::parse_dicom(bytes, opts, mr);
    if (docRes.is_err()) {
        throw Error(keel::format("dicominfo: '{}' is not a valid DICOM file", filename),
                    0, 0, "dicominfo", "", "numkit:dicominfo:notDICOM");
    }
    const keel::dicom::Document &doc = docRes.value();

    Value info = structs::create(mr);
    structs::fieldMut(info, "Filename") = Value::fromString(filename, mr);
    structs::fieldMut(info, "FileModDate") = Value::fromString("", mr);
    structs::fieldMut(info, "FileSize") = Value::scalar(keel::as<keel::f64>(doc.file_size), mr);
    structs::fieldMut(info, "Format") = Value::fromString("DICOM", mr);
    structs::fieldMut(info, "FormatVersion") = Value::scalar(3.0, mr);

    const auto colsOpt = doc.dataset.get_u32(keel::dicom::Tag{0x0028u, 0x0011u});
    const auto rowsOpt = doc.dataset.get_u32(keel::dicom::Tag{0x0028u, 0x0010u});
    const auto bitsAllocOpt = doc.dataset.get_u32(keel::dicom::Tag{0x0028u, 0x0100u});
    const auto bitsStoredOpt = doc.dataset.get_u32(keel::dicom::Tag{0x0028u, 0x0101u});
    const auto sppOpt = doc.dataset.get_u32(keel::dicom::Tag{0x0028u, 0x0002u});
    const auto photoOpt = doc.dataset.get_string(keel::dicom::Tag{0x0028u, 0x0004u}, mr);

    structs::fieldMut(info, "Width") = colsOpt ? makeU16Scalar(keel::as<keel::u16>(*colsOpt), mr) : Value::Empty;
    structs::fieldMut(info, "Height") = rowsOpt ? makeU16Scalar(keel::as<keel::u16>(*rowsOpt), mr) : Value::Empty;
    if (bitsStoredOpt) {
        structs::fieldMut(info, "BitDepth") = makeU16Scalar(keel::as<keel::u16>(*bitsStoredOpt), mr);
    } else if (bitsAllocOpt) {
        structs::fieldMut(info, "BitDepth") = makeU16Scalar(keel::as<keel::u16>(*bitsAllocOpt), mr);
    } else {
        structs::fieldMut(info, "BitDepth") = Value::Empty;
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
    structs::fieldMut(info, "ColorType") = Value::fromString(colorType, mr);

    populateStructFromDataset(info, doc.meta, mr);
    populateStructFromDataset(info, doc.dataset, mr);
    return info;
}

keel::Pair<Value, Value> dicomreadWithMapFromBytes(keel::ByteRef bytes,
                                                   keel::Allocator *mr)
{
    checkDicomreadArgs(bytes);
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

keel::Array<keel::u8> dicomwriteToBytes(const Value &X,
                                        const DicomWriteParams &params,
                                        keel::Allocator *mr)
{
    checkDicomwriteArgs(X);
    return encodeDicomImpl(X, params, keel::ArrayRef<keel::dicom::DataElement>{}, mr);
}

keel::Array<keel::u8> dicomwriteToBytes(const Value &X,
                                        const Value &metadata,
                                        const DicomWriteParams &params,
                                        keel::Allocator *mr)
{
    checkDicomwriteArgs(X);
    checkDicomwriteMetadataArgs(metadata);
    DicomWriteParams merged = params.clone(mr);
    keel::Array<keel::dicom::DataElement> extraElements(mr);
    applyMetadataStructToOptions(metadata, params, merged, extraElements, mr);
    return encodeDicomImpl(X, merged, extraElements.as_ref(), mr);
}

keel::String requireFilenameArg(const Value &v, keel::StringRef fn, keel::Allocator *mr)
{
    if (!argcheck::isTextScalar(v)) {
        throw Error(keel::format("{}: filename must be a character vector or string scalar (got {} {})",
                                 fn, v.dims().toString(), mtypeName(v.type())),
                    0, 0, fn, "", keel::format("numkit:{}:invalidFilename", fn));
    }
    keel::String s = v.toString(mr);
    if (s.empty()) {
        throw Error(keel::format("{}: filename must be non-empty", fn),
                    0, 0, fn, "", keel::format("numkit:{}:emptyFilename", fn));
    }
    return s;
}

FsContext::ResolvedPath resolveDicomPath(PluginContext *pctx, keel::StringRef path)
{
    return pctx ? pctx->resolvePath(path) : FsContext::defaultNative().resolvePath(path);
}

Value sliceDicomFrames(const Value &img, const Value &frameSpec, keel::Allocator *mr)
{
    if (argcheck::isTextScalar(frameSpec)) {
        const keel::String kw = frameSpec.toString(mr);
        if (kw.equals_ignore_ascii_case("all")) {
            return img;
        }
        throw Error(keel::format("dicomread: 'Frames' string option must be 'all' (got '{}')", kw),
                    0, 0, "dicomread", "", "numkit:dicomread:invalidFrames");
    }
    if (!frameSpec.isNumeric() || frameSpec.isComplex() || frameSpec.isEmpty()) {
        throw Error("dicomread: 'Frames' value must be a positive integer vector or 'all'",
                    0, 0, "dicomread", "", "numkit:dicomread:invalidFrames");
    }
    if (img.isEmpty()) {
        return img;
    }

    const Dims &d = img.dims();
    const keel::usize rows = d.rows();
    const keel::usize cols = d.cols();
    const keel::usize spp = d.dim(2);
    const keel::usize totalFrames = d.dim(3);
    const keel::usize reqCount = frameSpec.numel();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto fv = frameSpec.viewDouble(scratch);
    const keel::usize badIdx = keel::find_if(fv, [&](keel::f64 v) {
        return !keel::is_finite(v) || v < 1.0 || keel::floor(v) != v
            || keel::as<keel::usize>(v) > totalFrames;
    });
    if (badIdx != keel::kInvalidIndex) {
        throw Error(keel::format("dicomread: frame index {} out of bounds 1..{}",
                                 fv[badIdx], totalFrames),
                    0, 0, "dicomread", "", "numkit:dicomread:frameOutOfRange");
    }

    keel::Array<keel::usize> frameZeroIdx(reqCount, 0u, scratch.allocator());
    keel::transform(fv, [](keel::f64 v) {
        return keel::as<keel::usize>(v) - 1u;
    }, frameZeroIdx.as_mut_ref());

    const keel::usize d4[4] = {rows, cols, spp, reqCount};
    const Dims outDims = (reqCount == 1u)
        ? ((spp > 1u) ? Dims{rows, cols, spp} : Dims{rows, cols})
        : Dims(d4, 4);
    const keel::usize frameElems = rows * cols * spp;

    return transformByElemWidthToDims(img, outDims, mr, [&](auto src, auto dst) {
        keel::usize k = 0u;
        keel::for_each(frameZeroIdx.as_ref(), [&](keel::usize fIdx) {
            keel::copy_n(src.data() + fIdx * frameElems, frameElems, dst.data() + k * frameElems);
            ++k;
        });
    });
}

} // namespace

Value isdicom(const Value &filename, PluginContext *pctx, keel::Allocator *mr)
{
    const keel::String path = requireFilenameArg(filename, "isdicom", mr);
    auto rp = resolveDicomPath(pctx, path);
    if (!rp.fs || !rp.fs->exists(rp.path)) {
        throw Error(keel::format("isdicom: unable to open file '{}' — file not found", path),
                    0, 0, "isdicom", "", "numkit:isdicom:fileOpen");
    }
    auto reader = rp.fs->openRead(rp.path);
    return Value::logicalScalar(isdicomStream(*reader), mr);
}

Value dicomuid(keel::Allocator *mr)
{
    return Value::fromString(keel::dicom::generate_uid(mr), mr);
}

Value dicominfo(const Value &filename, keel::ArrayRef<Value> opts, PluginContext *pctx, keel::Allocator *mr)
{
    const keel::String path = requireFilenameArg(filename, "dicominfo", mr);
    if ((opts.size() & 1u) != 0u) {
        throw Error("dicominfo: optional arguments must be Name-Value pairs",
                    0, 0, "dicominfo", "", "numkit:dicominfo:invalidNVPairs");
    }
    argcheck::ArgParser ap(opts, "dicominfo", 2);
    ap.forEachRawNvPair([&](keel::StringRef key, const Value & /*val*/) {
        if (!key.equals_ignore_ascii_case("dictionary")
            && !key.equals_ignore_ascii_case("usedictionaryvr")
            && !key.equals_ignore_ascii_case("usevrheuristic")) {
            throw Error(keel::format("dicominfo: unknown parameter '{}'", key),
                        0, 0, "dicominfo", "", "numkit:dicominfo:unknownParameter");
        }
    }, "invalidNVName", "invalidNVPairs");

    auto rp = resolveDicomPath(pctx, path);
    if (!rp.fs || !rp.fs->exists(rp.path)) {
        throw Error(keel::format("dicominfo: unable to open file '{}' — file not found", path),
                    0, 0, "dicominfo", "", "numkit:dicominfo:fileOpen");
    }
    const keel::String bytes = rp.fs->readFileBytes(rp.path);
    const keel::ByteRef raw(reinterpret_cast<const keel::u8 *>(bytes.data()), bytes.size());
    return dicominfoFromBytes(raw, rp.path, mr);
}

void dicomread(const Value &filename, keel::ArrayRef<Value> opts, PluginContext *pctx,
               keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::String path(mr);
    if (filename.isStruct()) {
        if (filename.numel() != 1u || !structs::hasField(filename, "Filename")) {
            throw Error("dicomread: info struct must be a 1x1 struct with a 'Filename' field",
                        0, 0, "dicomread", "", "numkit:dicomread:invalidInfoStruct");
        }
        path = requireFilenameArg(structs::field(filename, "Filename"), "dicomread", mr);
    } else {
        path = requireFilenameArg(filename, "dicomread", mr);
    }

    if ((opts.size() & 1u) != 0u) {
        throw Error("dicomread: optional arguments must be Name-Value pairs",
                    0, 0, "dicomread", "", "numkit:dicomread:invalidNVPairs");
    }
    const Value *framesOpt = nullptr;
    argcheck::ArgParser ap(opts, "dicomread", 2);
    ap.forEachRawNvPair([&](keel::StringRef key, const Value &val) {
        if (key.equals_ignore_ascii_case("frames")) {
            framesOpt = &val;
        } else {
            throw Error(keel::format("dicomread: unknown parameter '{}'", key),
                        0, 0, "dicomread", "", "numkit:dicomread:unknownParameter");
        }
    }, "invalidNVName", "invalidNVPairs");

    auto rp = resolveDicomPath(pctx, path);
    if (!rp.fs || !rp.fs->exists(rp.path)) {
        throw Error(keel::format("dicomread: unable to open file '{}' — file not found", path),
                    0, 0, "dicomread", "", "numkit:dicomread:fileOpen");
    }
    const keel::String bytes = rp.fs->readFileBytes(rp.path);
    const keel::ByteRef raw(reinterpret_cast<const keel::u8 *>(bytes.data()), bytes.size());

    auto pair = dicomreadWithMapFromBytes(raw, mr);
    if (framesOpt) {
        pair.first = sliceDicomFrames(pair.first, *framesOpt, mr);
    }
    if (!outs.empty()) {
        outs[0] = keel::move(pair.first);
    }
    if (outs.size() >= 2u) {
        outs[1] = keel::move(pair.second);
    }
    if (outs.size() >= 3u) {
        outs[2] = Value::Empty;
    }
    if (outs.size() >= 4u) {
        outs[3] = Value::Empty;
    }
}

void dicomwrite(const Value &X, const Value &filename, keel::ArrayRef<Value> opts,
                PluginContext *pctx, keel::Allocator *mr)
{
    const keel::String path = requireFilenameArg(filename, "dicomwrite", mr);
    const bool hasMetadata = !opts.empty() && opts[0].isStruct();
    const keel::ArrayRef<Value> nvOpts = hasMetadata ? opts.slice(1u) : opts;

    if ((nvOpts.size() & 1u) != 0u) {
        throw Error("dicomwrite: optional arguments after filename/info must be Name-Value pairs",
                    0, 0, "dicomwrite", "", "numkit:dicomwrite:invalidNVPairs");
    }

    DicomWriteParams params;
    argcheck::ArgParser ap(nvOpts, "dicomwrite", hasMetadata ? 4 : 3);
    ap.forEachRawNvPair([&](keel::StringRef key, const Value &val) {
        keel::String lkey = keel::String::from(key, mr);
        lkey.to_ascii_lower_in_place();

        if (lkey == "modality") {
            params.modality = requireFilenameArg(val, "dicomwrite", mr);
        } else if (lkey == "sopclassuid" || lkey == "objecttype") {
            const keel::String v = requireFilenameArg(val, "dicomwrite", mr);
            keel::String vlo = v.clone(mr);
            vlo.to_ascii_lower_in_place();
            if (vlo == "secondary capture image storage") {
                params.sopClassUid = keel::String::from("1.2.840.10008.5.1.4.1.1.7", mr);
            } else if (vlo == "ct image storage") {
                params.sopClassUid = keel::String::from("1.2.840.10008.5.1.4.1.1.2", mr);
            } else if (vlo == "mr image storage") {
                params.sopClassUid = keel::String::from("1.2.840.10008.5.1.4.1.1.4", mr);
            } else if (vlo == "computed radiography image storage") {
                params.sopClassUid = keel::String::from("1.2.840.10008.5.1.4.1.1.1", mr);
            } else {
                params.sopClassUid = v.clone(mr);
            }
        } else if (lkey == "photometricinterpretation") {
            params.photometricInterpretation = requireFilenameArg(val, "dicomwrite", mr);
        } else if (lkey == "patientname") {
            params.patientName = val.toString(mr);
        } else if (lkey == "patientid") {
            params.patientId = val.toString(mr);
        } else if (lkey == "studydescription") {
            params.studyDescription = val.toString(mr);
        } else if (lkey == "seriesdescription") {
            params.seriesDescription = val.toString(mr);
        } else if (lkey == "writeprivate") {
            if ((!val.isLogical() && !val.isNumeric()) || val.numel() != 1u) {
                throw Error("dicomwrite: 'WritePrivate' must be a logical or numeric scalar",
                            0, 0, "dicomwrite", "", "numkit:dicomwrite:invalidWritePrivate");
            }
            params.writePrivate = val.toBool();
        } else if (lkey == "bitsstored") {
            if (!val.isNumeric() || val.numel() != 1u) {
                throw Error("dicomwrite: 'BitsStored' must be a positive integer scalar",
                            0, 0, "dicomwrite", "", "numkit:dicomwrite:invalidBitsStored");
            }
            const keel::f64 bs = val.toScalar();
            if (!keel::is_finite(bs) || bs < 1.0 || bs > 32.0 || keel::floor(bs) != bs) {
                throw Error("dicomwrite: 'BitsStored' must be an integer in 1..32",
                            0, 0, "dicomwrite", "", "numkit:dicomwrite:invalidBitsStored");
            }
            params.bitsStored = keel::as<keel::u16>(bs);
        } else if (lkey == "pixelspacing") {
            if (!val.isNumeric() || val.numel() != 2u) {
                throw Error("dicomwrite: 'PixelSpacing' must be a 2-element numeric vector",
                            0, 0, "dicomwrite", "", "numkit:dicomwrite:invalidPixelSpacing");
            }
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const auto vd = val.viewDouble(scratch);
            params.pixelSpacingRow = vd[0];
            params.pixelSpacingCol = vd[1];
        } else if (lkey == "rescaleslope") {
            if (!val.isNumeric() || val.numel() != 1u) {
                throw Error("dicomwrite: 'RescaleSlope' must be a numeric scalar",
                            0, 0, "dicomwrite", "", "numkit:dicomwrite:invalidRescale");
            }
            params.hasRescale = true;
            params.rescaleSlope = val.toScalar();
        } else if (lkey == "rescaleintercept") {
            if (!val.isNumeric() || val.numel() != 1u) {
                throw Error("dicomwrite: 'RescaleIntercept' must be a numeric scalar",
                            0, 0, "dicomwrite", "", "numkit:dicomwrite:invalidRescale");
            }
            params.hasRescale = true;
            params.rescaleIntercept = val.toScalar();
        } else if (lkey == "windowcenter") {
            if (!val.isNumeric() || val.numel() != 1u) {
                throw Error("dicomwrite: 'WindowCenter' must be a numeric scalar",
                            0, 0, "dicomwrite", "", "numkit:dicomwrite:invalidWindow");
            }
            params.hasWindow = true;
            params.windowCenter = val.toScalar();
        } else if (lkey == "windowwidth") {
            if (!val.isNumeric() || val.numel() != 1u) {
                throw Error("dicomwrite: 'WindowWidth' must be a numeric scalar",
                            0, 0, "dicomwrite", "", "numkit:dicomwrite:invalidWindow");
            }
            params.hasWindow = true;
            params.windowWidth = val.toScalar();
        } else if (lkey == "createmode" || lkey == "vr"
                   || lkey == "compressionmode" || lkey == "transfersyntax") {
            if (!argcheck::isTextScalar(val)) {
                throw Error(keel::format("dicomwrite: '{}' value must be a character vector or string scalar",
                                         key),
                            0, 0, "dicomwrite", "", "numkit:dicomwrite:invalidNVValue");
            }
        } else {
            throw Error(keel::format("dicomwrite: unknown parameter '{}'", key),
                        0, 0, "dicomwrite", "", "numkit:dicomwrite:unknownParameter");
        }
    }, "invalidNVName", "invalidNVPairs");

    auto rp = resolveDicomPath(pctx, path);
    if (!rp.fs) {
        throw Error(keel::format("dicomwrite: no filesystem available for '{}'", path),
                    0, 0, "dicomwrite", "", "numkit:dicomwrite:fileOpen");
    }

    const keel::Array<keel::u8> encoded =
        hasMetadata ? dicomwriteToBytes(X, opts[0], params, mr)
                    : dicomwriteToBytes(X, params, mr);
    rp.fs->writeFileBytes(
        rp.path,
        keel::StringRef(reinterpret_cast<const char *>(encoded.data()), encoded.size()));
}

} // namespace numkit::image

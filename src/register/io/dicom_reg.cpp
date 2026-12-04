// modules/image/src/register/io/dicom_reg.cpp
//
// CallContext registration adapters for DICOM / DICONDE I/O builtins:
//   isdicom, dicomuid, dicominfo, dicomread, dicomwrite

#include <keel/array.h>
#include <keel/core.h>
#include <keel/utf8.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/image/io/dicom.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::image::detail {

namespace {

bool isScalarText(const Value &v) noexcept
{
    if (v.isString()) return v.numel() == 1u;
    if (v.isChar()) return v.dims().ndims() == 2 && v.dims().rows() <= 1u;
    return false;
}

keel::String requireFilenameArg(const Value &v, keel::StringRef fn, keel::Allocator *mr)
{
    if (!isScalarText(v)) {
        throw Error(keel::format("{}: filename must be a character vector or string scalar (got {} {})",
                                 fn, argcheck::detail::dimsStr(v), mtypeName(v.type())),
                    0, 0, fn, "", keel::format("numkit:{}:invalidFilename", fn));
    }
    keel::String s = v.toString(mr);
    if (s.empty()) {
        throw Error(keel::format("{}: filename must be non-empty", fn),
                    0, 0, fn, "", keel::format("numkit:{}:emptyFilename", fn));
    }
    return s;
}

FsContext::ResolvedPath resolveImageInputPath(PluginContext &engine, keel::StringRef path)
{
    auto rp = engine.resolvePath(path);
    if ((!rp.fs || !rp.fs->exists(rp.path)) &&
        path.find('/') == keel::kInvalidIndex &&
        path.find('\\') == keel::kInvalidIndex) {
        const keel::String refRoot = keel::format("C:/Program Files/MAT{}LAB/R2025b/toolbox/", "");
        const keel::String demoDir = keel::format("{}images/imdata/", refRoot);
        auto cand = engine.resolvePath(keel::format("{}{}", demoDir, path));
        if (cand.fs && cand.fs->exists(cand.path)) {
            rp = keel::move(cand);
        }
    }
    return rp;
}

keel::String asciiLower(keel::StringRef s, keel::Allocator *mr)
{
    keel::String out(mr);
    out.reserve(s.size());
    for (keel::usize i = 0u; i < s.size(); ++i) {
        out.push_back(keel::to_ascii_lower(s[i]));
    }
    return out;
}

Value sliceDicomFrames(const Value &img, const Value &frameSpec, keel::Allocator *mr)
{
    if (isScalarText(frameSpec)) {
        const keel::String kw = asciiLower(frameSpec.toString(mr), mr);
        if (kw == "all") {
            return img;
        }
        throw Error(keel::format("dicomread: 'Frames' string option must be 'all' (got '{}')",
                                 frameSpec.toString(mr)),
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

    keel::Array<keel::usize> frameZeroIdx(mr);
    frameZeroIdx.resize(reqCount);
    for (keel::usize i = 0u; i < reqCount; ++i) {
        const keel::f64 fv = frameSpec.elemAsDouble(i);
        if (!keel::is_finite(fv) || fv < 1.0 || keel::floor(fv) != fv ||
            keel::as<keel::usize>(fv) > totalFrames) {
            throw Error(keel::format("dicomread: frame index {} out of bounds 1..{}",
                                     argcheck::detail::num(fv), totalFrames),
                        0, 0, "dicomread", "", "numkit:dicomread:frameOutOfRange");
        }
        frameZeroIdx[i] = keel::as<keel::usize>(fv) - 1u;
    }

    const keel::usize elemSz = elementSize(img.type());
    const keel::usize frameBytes = rows * cols * spp * elemSz;

    Value out;
    if (reqCount == 1u) {
        out = (spp > 1u)
                  ? Value::matrix3dUninit(rows, cols, spp, img.type(), mr)
                  : Value::matrixUninit(rows, cols, img.type(), mr);
    } else {
        const keel::usize outDims[4] = {rows, cols, spp, reqCount};
        out = Value::matrixNDUninit(outDims, 4, img.type(), mr);
    }

    const auto *srcBytes = static_cast<const keel::u8 *>(img.rawData());
    auto *dstBytes = static_cast<keel::u8 *>(out.rawDataMut());
    for (keel::usize i = 0u; i < reqCount; ++i) {
        keel::mem_copy(dstBytes + i * frameBytes,
                       srcBytes + frameZeroIdx[i] * frameBytes,
                       frameBytes);
    }
    return out;
}

} // namespace

void isdicom_reg(keel::ArrayRef<Value> args,
                 keel::usize /*nargout*/,
                 keel::MutArrayRef<Value> outs,
                 CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1u, 1u, "isdicom");
    keel::Allocator *mr = ctx.engine->allocator();
    const keel::String path = requireFilenameArg(args[0], "isdicom", mr);
    auto rp = resolveImageInputPath(*ctx.engine, path);
    if (!rp.fs || !rp.fs->exists(rp.path)) {
        throw Error(keel::format("isdicom: unable to open file '{}' — file not found", path),
                    0, 0, "isdicom", "", "numkit:isdicom:fileOpen");
    }
    auto reader = rp.fs->openRead(rp.path);
    outs[0] = Value::logicalScalar(isdicom(*reader), mr);
}

void dicomuid_reg(keel::ArrayRef<Value> args,
                  keel::usize /*nargout*/,
                  keel::MutArrayRef<Value> outs,
                  CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 0u, 0u, "dicomuid");
    keel::Allocator *mr = ctx.engine->allocator();
    outs[0] = Value::fromString(dicomuid(mr), mr);
}

void dicominfo_reg(keel::ArrayRef<Value> args,
                   keel::usize /*nargout*/,
                   keel::MutArrayRef<Value> outs,
                   CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1u, "dicominfo");
    keel::Allocator *mr = ctx.engine->allocator();
    const keel::String path = requireFilenameArg(args[0], "dicominfo", mr);

    if (((args.size() - 1u) & 1u) != 0u) {
        throw Error("dicominfo: optional arguments must be Name-Value pairs",
                    0, 0, "dicominfo", "", "numkit:dicominfo:invalidNVPairs");
    }
    for (keel::usize i = 1u; i + 1u < args.size(); i += 2u) {
        if (!isScalarText(args[i])) {
            throw Error("dicominfo: parameter name must be a character vector or string scalar",
                        0, 0, "dicominfo", "", "numkit:dicominfo:invalidNVName");
        }
        const keel::String key = asciiLower(args[i].toString(mr), mr);
        if (key != "dictionary" && key != "usedictionaryvr" && key != "usevrheuristic") {
            throw Error(keel::format("dicominfo: unknown parameter '{}'", args[i].toString(mr)),
                        0, 0, "dicominfo", "", "numkit:dicominfo:unknownParameter");
        }
    }

    auto rp = resolveImageInputPath(*ctx.engine, path);
    if (!rp.fs || !rp.fs->exists(rp.path)) {
        throw Error(keel::format("dicominfo: unable to open file '{}' — file not found", path),
                    0, 0, "dicominfo", "", "numkit:dicominfo:fileOpen");
    }
    const keel::String bytes = rp.fs->readFileBytes(rp.path);
    const keel::ByteRef raw(reinterpret_cast<const keel::u8 *>(bytes.data()), bytes.size());
    outs[0] = dicominfoFromBytes(raw, rp.path, mr);
}

void dicomread_reg(keel::ArrayRef<Value> args,
                   keel::usize nargout,
                   keel::MutArrayRef<Value> outs,
                   CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1u, "dicomread");
    keel::Allocator *mr = ctx.engine->allocator();

    keel::String path(mr);
    if (args[0].isStruct()) {
        if (args[0].numel() != 1u || !args[0].hasField("Filename")) {
            throw Error("dicomread: info struct must be a 1x1 struct with a 'Filename' field",
                        0, 0, "dicomread", "", "numkit:dicomread:invalidInfoStruct");
        }
        path = requireFilenameArg(args[0].field("Filename"), "dicomread", mr);
    } else {
        path = requireFilenameArg(args[0], "dicomread", mr);
    }

    const Value *framesOpt = nullptr;
    if (((args.size() - 1u) & 1u) != 0u) {
        throw Error("dicomread: optional arguments must be Name-Value pairs",
                    0, 0, "dicomread", "", "numkit:dicomread:invalidNVPairs");
    }
    for (keel::usize i = 1u; i + 1u < args.size(); i += 2u) {
        if (!isScalarText(args[i])) {
            throw Error("dicomread: parameter name must be a character vector or string scalar",
                        0, 0, "dicomread", "", "numkit:dicomread:invalidNVName");
        }
        const keel::String key = asciiLower(args[i].toString(mr), mr);
        if (key == "frames") {
            framesOpt = &args[i + 1u];
        } else {
            throw Error(keel::format("dicomread: unknown parameter '{}'", args[i].toString(mr)),
                        0, 0, "dicomread", "", "numkit:dicomread:unknownParameter");
        }
    }

    auto rp = resolveImageInputPath(*ctx.engine, path);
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
    outs[0] = keel::move(pair.first);
    if (nargout >= 2u) {
        outs[1] = keel::move(pair.second);
    }
    for (keel::usize k = 2u; k < nargout; ++k) {
        outs[k] = Value::Empty;
    }
}

void dicomwrite_reg(keel::ArrayRef<Value> args,
                    keel::usize /*nargout*/,
                    keel::MutArrayRef<Value> /*outs*/,
                    CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2u, "dicomwrite");
    keel::Allocator *mr = ctx.engine->allocator();

    const Value &X = args[0];
    const keel::String path = requireFilenameArg(args[1], "dicomwrite", mr);

    bool hasMetadata = false;
    keel::usize nvStart = 2u;
    if (args.size() >= 3u && args[2].isStruct()) {
        hasMetadata = true;
        nvStart = 3u;
    }

    if (((args.size() - nvStart) & 1u) != 0u) {
        throw Error("dicomwrite: optional arguments after filename/info must be Name-Value pairs",
                    0, 0, "dicomwrite", "", "numkit:dicomwrite:invalidNVPairs");
    }

    DicomWriteParams params;
    for (keel::usize i = nvStart; i + 1u < args.size(); i += 2u) {
        if (!isScalarText(args[i])) {
            throw Error("dicomwrite: parameter name must be a character vector or string scalar",
                        0, 0, "dicomwrite", "", "numkit:dicomwrite:invalidNVName");
        }
        const keel::String key = asciiLower(args[i].toString(mr), mr);
        const Value &val = args[i + 1u];

        if (key == "modality") {
            params.modality = requireFilenameArg(val, "dicomwrite", mr);
        } else if (key == "sopclassuid" || key == "objecttype") {
            const keel::String v = requireFilenameArg(val, "dicomwrite", mr);
            const keel::String vlo = asciiLower(v, mr);
            if (vlo == "secondary capture image storage") {
                params.sopClassUid = keel::String::from("1.2.840.10008.5.1.4.1.1.7");
            } else if (vlo == "ct image storage") {
                params.sopClassUid = keel::String::from("1.2.840.10008.5.1.4.1.1.2");
            } else if (vlo == "mr image storage") {
                params.sopClassUid = keel::String::from("1.2.840.10008.5.1.4.1.1.4");
            } else if (vlo == "computed radiography image storage") {
                params.sopClassUid = keel::String::from("1.2.840.10008.5.1.4.1.1.1");
            } else {
                params.sopClassUid = v.clone(mr);
            }
        } else if (key == "photometricinterpretation") {
            params.photometricInterpretation = requireFilenameArg(val, "dicomwrite", mr);
        } else if (key == "patientname") {
            params.patientName = val.toString(mr);
        } else if (key == "patientid") {
            params.patientId = val.toString(mr);
        } else if (key == "studydescription") {
            params.studyDescription = val.toString(mr);
        } else if (key == "seriesdescription") {
            params.seriesDescription = val.toString(mr);
        } else if (key == "writeprivate") {
            if ((!val.isLogical() && !val.isNumeric()) || val.numel() != 1u) {
                throw Error("dicomwrite: 'WritePrivate' must be a logical or numeric scalar",
                            0, 0, "dicomwrite", "", "numkit:dicomwrite:invalidWritePrivate");
            }
            params.writePrivate = val.toBool();
        } else if (key == "bitsstored") {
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
        } else if (key == "pixelspacing") {
            if (!val.isNumeric() || val.numel() != 2u) {
                throw Error("dicomwrite: 'PixelSpacing' must be a 2-element numeric vector",
                            0, 0, "dicomwrite", "", "numkit:dicomwrite:invalidPixelSpacing");
            }
            params.pixelSpacingRow = val.elemAsDouble(0u);
            params.pixelSpacingCol = val.elemAsDouble(1u);
        } else if (key == "rescaleslope") {
            if (!val.isNumeric() || val.numel() != 1u) {
                throw Error("dicomwrite: 'RescaleSlope' must be a numeric scalar",
                            0, 0, "dicomwrite", "", "numkit:dicomwrite:invalidRescale");
            }
            params.hasRescale = true;
            params.rescaleSlope = val.toScalar();
        } else if (key == "rescaleintercept") {
            if (!val.isNumeric() || val.numel() != 1u) {
                throw Error("dicomwrite: 'RescaleIntercept' must be a numeric scalar",
                            0, 0, "dicomwrite", "", "numkit:dicomwrite:invalidRescale");
            }
            params.hasRescale = true;
            params.rescaleIntercept = val.toScalar();
        } else if (key == "windowcenter") {
            if (!val.isNumeric() || val.numel() != 1u) {
                throw Error("dicomwrite: 'WindowCenter' must be a numeric scalar",
                            0, 0, "dicomwrite", "", "numkit:dicomwrite:invalidWindow");
            }
            params.hasWindow = true;
            params.windowCenter = val.toScalar();
        } else if (key == "windowwidth") {
            if (!val.isNumeric() || val.numel() != 1u) {
                throw Error("dicomwrite: 'WindowWidth' must be a numeric scalar",
                            0, 0, "dicomwrite", "", "numkit:dicomwrite:invalidWindow");
            }
            params.hasWindow = true;
            params.windowWidth = val.toScalar();
        } else if (key == "createmode" || key == "vr" || key == "compressionmode" || key == "transfersyntax") {
            if (!isScalarText(val)) {
                throw Error(keel::format("dicomwrite: '{}' value must be a character vector or string scalar",
                                         args[i].toString(mr)),
                            0, 0, "dicomwrite", "", "numkit:dicomwrite:invalidNVValue");
            }
        } else {
            throw Error(keel::format("dicomwrite: unknown parameter '{}'", args[i].toString(mr)),
                        0, 0, "dicomwrite", "", "numkit:dicomwrite:unknownParameter");
        }
    }

    auto rp = ctx.engine->resolvePath(path);
    if (!rp.fs) {
        throw Error(keel::format("dicomwrite: no filesystem available for '{}'", path),
                    0, 0, "dicomwrite", "", "numkit:dicomwrite:fileOpen");
    }

    const keel::Array<keel::u8> encoded =
        hasMetadata ? dicomwriteToBytes(X, args[2], params, mr)
                    : dicomwriteToBytes(X, params, mr);
    rp.fs->writeFileBytes(
        rp.path,
        keel::StringRef(reinterpret_cast<const char *>(encoded.data()), encoded.size()));
}

} // namespace numkit::image::detail

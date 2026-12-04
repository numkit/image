/// @file dicom.hpp
/// @ingroup group_image
// modules/image/include/numkit/image/io/dicom.hpp
//
// DICOM / DICONDE (ISO 12052 / NEMA PS3.5 & PS3.10) image & metadata I/O
// backed by keel::dicom.

#pragma once

#include <keel/array.h>
#include <keel/core.h>
#include <keel/io.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/tuple.h>
#include <numkit/value/value.hpp>

namespace numkit::image {

/// @addtogroup group_image
/// @{

/// Optional write parameters for `dicomwrite` / `dicomwriteToBytes`.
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

/// Test whether an in-memory buffer has a valid DICOM Part 10 or ACR-NEMA header.
bool isdicom(keel::ByteRef bytes);

/// Test whether a random-access stream has a valid DICOM Part 10 or ACR-NEMA header.
bool isdicom(const keel::ByteReader &reader);

/// Test whether a file on disk is a DICOM file (`tf = isdicom(filename)`).
/// Throws `numkit:isdicom:fileOpen` if the file cannot be opened.
bool isdicom(keel::StringRef path);

/// Generate a globally unique DICOM UID (`uid = dicomuid()`).
keel::String dicomuid(keel::Allocator *mr = nullptr);

/// Parse DICOM file metadata from already-loaded bytes into a `1x1 struct`.
Value dicominfoFromBytes(keel::ByteRef bytes,
                         keel::StringRef filename,
                         keel::Allocator *mr = nullptr);

/// Parse DICOM file metadata from disk (`info = dicominfo(filename)`).
Value dicominfo(keel::StringRef path,
                keel::Allocator *mr = nullptr);

/// Decode DICOM image pixels and optional palette colormap from in-memory bytes.
keel::Pair<Value, Value> dicomreadWithMapFromBytes(keel::ByteRef bytes,
                                                   keel::Allocator *mr = nullptr);

/// Decode DICOM image pixels from in-memory bytes.
Value dicomreadFromBytes(keel::ByteRef bytes,
                         keel::Allocator *mr = nullptr);

/// Decode DICOM image pixels and optional palette colormap from disk.
keel::Pair<Value, Value> dicomreadWithMap(keel::StringRef path,
                                          keel::Allocator *mr = nullptr);

/// Decode DICOM image pixels from disk (`X = dicomread(filename)`).
Value dicomread(keel::StringRef path,
                keel::Allocator *mr = nullptr);

/// Encode image array `X` into a Part 10 Explicit VR Little Endian DICOM byte stream.
keel::Array<keel::u8> dicomwriteToBytes(const Value &X,
                                        const DicomWriteParams &params = {},
                                        keel::Allocator *mr = nullptr);

/// Encode image array `X` with existing metadata struct fields into a DICOM byte stream.
keel::Array<keel::u8> dicomwriteToBytes(const Value &X,
                                        const Value &metadata,
                                        const DicomWriteParams &params = {},
                                        keel::Allocator *mr = nullptr);

/// Write image array `X` to a DICOM file on disk (`dicomwrite(X, filename)`).
void dicomwrite(const Value &X,
                keel::StringRef path,
                const DicomWriteParams &params = {},
                keel::Allocator *mr = nullptr);

/// Write image array `X` and metadata struct to a DICOM file on disk.
void dicomwrite(const Value &X,
                keel::StringRef path,
                const Value &metadata,
                const DicomWriteParams &params = {},
                keel::Allocator *mr = nullptr);

/// @}
} // namespace numkit::image

// modules/image/tests/dicom_test.cpp
//
// Dual-engine unit tests for DICOM / DICONDE builtins:
//   isdicom, dicomuid, dicominfo, dicomread, dicomwrite

#include "dual_engine_fixture.hpp"
#include <keel/fs.h>
#include <numkit/image/io/dicom.hpp>
#include <numkit/value/error.hpp>

using namespace m_test;

namespace {

class DicomTest : public DualEngineTest {};

TEST_P(DicomTest, DicomUidFormatAndUniqueness)
{
    const std::string u1 = evalString("dicomuid()");
    const std::string u2 = evalString("dicomuid()");
    EXPECT_NE(u1, u2);
    EXPECT_EQ(u1.substr(0, 5), "2.25.");
    EXPECT_LE(u1.size(), 64u);
    for (char c : u1) {
        EXPECT_TRUE((c >= '0' && c <= '9') || c == '.');
    }
    EXPECT_THROW(eval("dicomuid(1);"), numkit::Error);
}

TEST_P(DicomTest, GrayscaleUint16RoundtripAndInfo)
{
    eval("p = [tempname '.dcm'];");
    eval("X = uint16([100 200 300; 4000 5000 65535]);");
    eval("dicomwrite(X, p, 'Modality', 'DX', 'BitsStored', 16, 'PixelSpacing', [0.075 0.075], "
         "'WindowCenter', 2048, 'WindowWidth', 4096);");

    EXPECT_TRUE(evalBool("isdicom(p)"));
    eval("info = dicominfo(p);");
    EXPECT_EQ(evalString("info.Format"), "DICOM");
    EXPECT_EQ(evalString("info.ColorType"), "grayscale");
    EXPECT_EQ(evalString("info.Modality"), "DX");
    EXPECT_DOUBLE_EQ(evalScalar("double(info.Rows)"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("double(info.Columns)"), 3.0);
    EXPECT_DOUBLE_EQ(evalScalar("double(info.Width)"), 3.0);
    EXPECT_DOUBLE_EQ(evalScalar("double(info.Height)"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("double(info.BitsStored)"), 16.0);
    EXPECT_NEAR(evalScalar("info.PixelSpacing(1)"), 0.075, 1e-12);
    EXPECT_NEAR(evalScalar("info.PixelSpacing(2)"), 0.075, 1e-12);

    eval("Y1 = dicomread(p);");
    eval("Y2 = dicomread(info);");
    EXPECT_EQ(evalString("class(Y1)"), "uint16");
    EXPECT_TRUE(evalBool("isequal(X, Y1)"));
    EXPECT_TRUE(evalBool("isequal(X, Y2)"));

    eval("delete(p);");
}

TEST_P(DicomTest, SignedInt16AndRgbUint8Roundtrip)
{
    eval("p1 = [tempname '.dcm'];");
    eval("S = int16([-1024 0 512; -300 1023 2048]);");
    eval("dicomwrite(S, p1, 'Modality', 'CT', 'RescaleSlope', 1.0, 'RescaleIntercept', -1024.0);");
    eval("Sr = dicomread(p1);");
    EXPECT_EQ(evalString("class(Sr)"), "int16");
    EXPECT_TRUE(evalBool("isequal(S, Sr)"));
    eval("infoS = dicominfo(p1);");
    EXPECT_NEAR(evalScalar("infoS.RescaleIntercept"), -1024.0, 1e-12);
    eval("delete(p1);");

    eval("p2 = [tempname '.dcm'];");
    eval("RGB = zeros(3, 4, 3, 'uint8');");
    eval("RGB(:,:,1) = uint8([10 20 30 40; 50 60 70 80; 90 100 110 120]);");
    eval("RGB(:,:,2) = uint8(128);");
    eval("RGB(:,:,3) = uint8(250);");
    eval("dicomwrite(RGB, p2);");
    eval("[RGBr, map] = dicomread(p2);");
    EXPECT_EQ(evalString("class(RGBr)"), "uint8");
    EXPECT_TRUE(evalBool("isempty(map)"));
    EXPECT_TRUE(evalBool("isequal(RGB, RGBr)"));
    EXPECT_EQ(evalString("getfield(dicominfo(p2), 'ColorType')"), "truecolor");
    eval("delete(p2);");
}

TEST_P(DicomTest, MultiFrameAndPrivateTagMetadataRoundtrip)
{
    eval("p = [tempname '.dcm'];");
    eval("M = zeros(2, 3, 1, 3, 'uint16');");
    eval("M(:,:,1,1) = uint16([1 2 3; 4 5 6]);");
    eval("M(:,:,1,2) = uint16([10 20 30; 40 50 60]);");
    eval("M(:,:,1,3) = uint16([100 200 300; 400 500 600]);");
    eval("meta = struct('Modality', 'CR', 'Private_7001_0010', 'DICONDE_TEST', "
         "'Private_7001_1002', uint8([11; 22; 33; 44]));");
    eval("dicomwrite(M, p, meta);");

    eval("Mr = dicomread(p);");
    EXPECT_TRUE(evalBool("isequal(M, Mr)"));

    eval("F2 = dicomread(p, 'Frames', 2);");
    EXPECT_TRUE(evalBool("isequal(F2, M(:,:,1,2))"));

    eval("F13 = dicomread(p, 'Frames', [1 3]);");
    EXPECT_TRUE(evalBool("isequal(F13, M(:,:,:,[1 3]))"));

    eval("info = dicominfo(p);");
    EXPECT_TRUE(evalBool("isfield(info, 'Private_7001_1002')"));
    EXPECT_TRUE(evalBool("isequal(info.Private_7001_1002, uint8([11; 22; 33; 44]))"));
    eval("delete(p);");
}

TEST_P(DicomTest, NonDicomAndMissingFileValidation)
{
    eval("ptxt = [tempname '.txt'];");
    eval("fid = fopen(ptxt, 'wb'); fwrite(fid, uint8(1:200), 'uint8'); fclose(fid);");
    EXPECT_FALSE(evalBool("isdicom(ptxt)"));
    EXPECT_THROW(eval("dicominfo(ptxt);"), numkit::Error);
    EXPECT_THROW(eval("dicomread(ptxt);"), numkit::Error);
    eval("delete(ptxt);");

    EXPECT_THROW(eval("isdicom('nonexistent_dicom_file_xyz_999.dcm');"), numkit::Error);
    EXPECT_THROW(eval("dicomwrite([], 'out.dcm');"), numkit::Error);
    EXPECT_THROW(eval("dicomwrite(1+2i, 'out.dcm');"), numkit::Error);
}

INSTANTIATE_TEST_SUITE_P(Dual, DicomTest,
                         ::testing::Values(BackendParam::TreeWalker, BackendParam::VM),
                         backendName);

} // namespace

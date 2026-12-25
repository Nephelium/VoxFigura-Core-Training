"""Build isolated VTL 2.4 G2019 native DLL for VoxFigura M33 (REG + ASP_G/TILT + native SHIM, no VENT).

Strictly read-only on ${VOXFIGURA_VTL_SRC}; all extracted sources
and compiled artifacts live exclusively under experiments/m33_v2/outputs/native_m33/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import runpy
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parent
BASELINE = Path(os.environ.get("VOXFIGURA_VTL_SRC", "data/vtl_src"))
UPSTREAM = BASELINE / "resources" / "vocal_tract" / "sources"
SOURCE_SHA = "aa696bf4cf5c44cbd433304943aebb241e5ea3064b949daf5ea09f96567cff9b"


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def insert_once(file: Path, anchor: str, replacement: str) -> None:
    text = file.read_text(encoding="utf-8")
    count = text.count(anchor)
    if count != 1:
        raise RuntimeError(f"VTL 源码补丁锚点出现 {count} 次（期望唯一）: {file.name} -> {anchor!r}")
    file.write_text(text.replace(anchor, replacement, 1), encoding="utf-8")


def patch_m33_native(source: Path) -> None:
    # 1. GeometricGlottis2019.h: add native register thinning + orthogonal deterministic per-cycle SHIM
    gh = source / "GeometricGlottis2019.h"
    insert_once(gh, '#include "Glottis.h"', '#include "Glottis.h"\n#include <cstdint>')
    insert_once(
        gh,
        "  void calcGeometry();",
        """  void calcGeometry();
  void setM33Register(double value) { m33Register = value; }
  void setM33Shimmer(double shimmerPct, uint32_t seed, bool restart);
  double m33ShimmerFactor() const;""",
    )
    insert_once(
        gh,
        "  double phase;",
        """  double m33Register = 0.0;
  double m33Shimmer = 0.0;
  double m33PrevAmp = 1.0;
  double m33NextAmp = 1.0;
  uint32_t m33Seed = 1;
  uint32_t m33ShimmerState = 2;
  long long m33Cycle = 0;
  static uint32_t m33NextRand(uint32_t &state);
  void m33ResetRandom();
  double phase;""",
    )

    # 2. GeometricGlottis2019.cpp: apply register thickness, orthogonal per-cycle SHIM before DP, cycle advance
    gc = source / "GeometricGlottis2019.cpp"
    insert_once(
        gc,
        "  phase = 0.0;",
        "  phase = 0.0;\n  m33ResetRandom();",
    )
    insert_once(
        gc,
        "  double thickness = (staticParams[REST_THICKNESS].x * staticParams[REST_LENGTH].x) / length;",
        """  double thickness = (staticParams[REST_THICKNESS].x * staticParams[REST_LENGTH].x) / length;
  if (m33Register > 0.0) { thickness *= 1.0 - 0.32 * m33Register; }""",
    )
    insert_once(
        gc,
        "  amplitude *= relAmp;",
        """  amplitude *= relAmp;
  if (m33Shimmer > 0.0) { amplitude *= m33ShimmerFactor(); }""",
    )
    insert_once(
        gc,
        "  phase += F0*timeIncrement_s*2.0*M_PI;",
        """  phase += F0*timeIncrement_s*2.0*M_PI;
  if (m33Shimmer > 0.0)
  {
    const long long cycle = (long long)floor(phase / (2.0 * M_PI));
    while (m33Cycle < cycle)
    {
      ++m33Cycle;
      m33PrevAmp = m33NextAmp;
      const double u = 2.0 * (double)m33NextRand(m33ShimmerState) / 4294967295.0 - 1.0;
      m33NextAmp = 1.0 + 0.2 * (m33Shimmer / 100.0) * u;
    }
  }""",
    )
    with gc.open("a", encoding="utf-8") as out:
        out.write(
            """
// VoxFigura M33 native G2019 orthogonal per-cycle shimmer extension (GPL-3.0-or-later).
uint32_t GeometricGlottis2019::m33NextRand(uint32_t &state)
{
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

void GeometricGlottis2019::m33ResetRandom()
{
  m33ShimmerState = m33Seed ^ 0x85ebca6bu;
  if (!m33ShimmerState) { m33ShimmerState = 2; }
  m33Cycle = 0;
  m33PrevAmp = 1.0;
  if (m33Shimmer > 0.0)
  {
    const double u = 2.0 * (double)m33NextRand(m33ShimmerState) / 4294967295.0 - 1.0;
    m33NextAmp = 1.0 + 0.2 * (m33Shimmer / 100.0) * u;
  }
  else
  {
    m33NextAmp = 1.0;
  }
}

void GeometricGlottis2019::setM33Shimmer(double shimmerPct, uint32_t seed, bool restart)
{
  const bool needReset = restart || (seed != m33Seed);
  m33Shimmer = shimmerPct;
  m33Seed = seed;
  if (needReset)
  {
    m33ResetRandom();
  }
}

double GeometricGlottis2019::m33ShimmerFactor() const
{
  const double position = phase / (2.0 * M_PI);
  const double fraction = position - floor(position);
  const double weight = 0.5 - 0.5 * cos(M_PI * fraction);
  return m33PrevAmp + (m33NextAmp - m33PrevAmp) * weight;
}
"""
        )

    # 3. TdsModel.h / .cpp: native glottal aspiration strength & spectral tilt
    th = source / "TdsModel.h"
    insert_once(
        th,
        "  void calcNoiseSources();",
        """  void calcNoiseSources();
  double m33AspirationStrength = 0.0;
  double m33AspirationTilt = 0.0;

public:
  void setM33Aspiration(double strength, double tilt)
  {
    m33AspirationStrength = strength;
    m33AspirationTilt = tilt;
  }
private:""",
    )
    tc = source / "TdsModel.cpp"
    insert_once(
        tc,
        "      cons->gain = 0.2e-6;\n      cons->cutoffFreq = 1000.0;",
        """      cons->gain = 0.2e-6;
      cons->cutoffFreq = 1000.0;
      if (m33AspirationStrength > 0.0) { cons->gain *= 1.0 + 2.5 * m33AspirationStrength; }
      if (m33AspirationTilt != 0.0) { cons->cutoffFreq *= std::exp2(m33AspirationTilt); }""",
    )

    # 4. Synthesizer.h / .cpp: smooth M33 controls without VENT
    sh = source / "Synthesizer.h"
    insert_once(sh, "#include <vector>", "#include <vector>\n#include <cstdint>")
    insert_once(
        sh,
        "  void reset();",
        """  void reset();
  int setM33SourceControls(double reg, double strength, double tilt, double shimmerPct, uint32_t seed, bool restart);
  void getM33SourceState(double *output) const;""",
    )
    insert_once(
        sh,
        "  bool initialShapesSet{ false };",
        """  bool initialShapesSet{ false };
  double m33Target[4] = {};
  double m33Current[4] = {};
  uint32_t m33Seed = 1;
  bool m33Enabled = false;""",
    )
    sc = source / "Synthesizer.cpp"
    insert_once(sc, "#include <iomanip>", "#include <iomanip>\n#include <cmath>")
    insert_once(
        sc,
        "void Synthesizer::reset()\n{",
        """void Synthesizer::reset()
{
  for (int i = 0; i < 4; ++i) { m33Target[i] = m33Current[i] = 0.0; }
  m33Enabled = false;
  if (auto *model = dynamic_cast<GeometricGlottis2019*>(glottis))
  {
    model->setM33Register(0.0);
    model->setM33Shimmer(0.0, m33Seed, true);
  }
  if (tdsModel != nullptr) { tdsModel->setM33Aspiration(0.0, 0.0); }""",
    )
    insert_once(
        sc,
        "  glottis->calcGeometry();\n  glottis->getTubeData",
        """  if (m33Enabled)
  {
    const double alpha = 1.0 / (0.006 * (double)AUDIO_SAMPLING_RATE_HZ);
    for (int i = 0; i < 4; ++i) { m33Current[i] += alpha * (m33Target[i] - m33Current[i]); }
    auto *g19 = static_cast<GeometricGlottis2019*>(glottis);
    g19->setM33Register(m33Current[0]);
    g19->setM33Shimmer(m33Current[3], m33Seed, false);
    tdsModel->setM33Aspiration(m33Current[1], m33Current[2]);
  }
  glottis->calcGeometry();
  glottis->getTubeData""",
    )
    with sc.open("a", encoding="utf-8") as out:
        out.write(
            """
int Synthesizer::setM33SourceControls(double reg, double strength, double tilt, double shimmerPct, uint32_t seed, bool restart)
{
  auto *g19 = dynamic_cast<GeometricGlottis2019*>(glottis);
  if (!g19) { return 3; }
  if (!std::isfinite(reg) || !std::isfinite(strength) || !std::isfinite(tilt) || !std::isfinite(shimmerPct)
      || reg < 0.0 || reg > 1.0 || strength < 0.0 || strength > 1.0
      || tilt < -1.0 || tilt > 1.0 || shimmerPct < 0.0 || shimmerPct > 100.0) { return 2; }
  m33Target[0] = reg;
  m33Target[1] = strength;
  m33Target[2] = tilt;
  m33Target[3] = shimmerPct;
  m33Seed = seed;
  m33Enabled |= (reg != 0.0 || strength != 0.0 || tilt != 0.0 || shimmerPct != 0.0);
  if (restart)
  {
    m33Current[3] = shimmerPct;
    g19->setM33Shimmer(shimmerPct, seed, true);
  }
  return 0;
}

void Synthesizer::getM33SourceState(double *output) const
{
  for (int i = 0; i < 4; ++i) { output[i] = m33Current[i]; }
}
"""
        )

    # 5. VocalTractLabApi.h / .cpp: export C ABI (including single-call batch trajectory synthesis)
    api_h = source / "VocalTractLabApi.h"
    insert_once(
        api_h,
        "#ifdef __cplusplus\n} /* end extern \"C\" */",
        """// VoxFigura M33 isolated G2019 source extension (reg, asp_g, asp_tilt, shimmer_pct).
C_EXPORT int vtlSetM33SourceControls(double reg, double aspirationStrength, double aspirationTilt, double shimmerPct, unsigned int seed, int restart);
C_EXPORT int vtlGetM33SourceState(double *m33State);
C_EXPORT int vtlSynthesizeM33Batch(
  int numSteps, int samplesPerStep, int nTube,
  double *audioOut,
  const double *lengthsSeq,
  const double *areasSeq,
  const int *articulatorsSeq,
  const double *extrasSeq,
  const double *glottisSeq,
  const double *m33SrcSeq,
  unsigned int seed);
#ifdef __cplusplus
} /* end extern "C" */""",
    )
    with (source / "VocalTractLabApi.cpp").open("a", encoding="utf-8") as out:
        out.write(
            """
int vtlSetM33SourceControls(double reg, double aspirationStrength, double aspirationTilt, double shimmerPct, unsigned int seed, int restart)
{
  if (!vtlApiInitialized || !synthesizer) { return 1; }
  return synthesizer->setM33SourceControls(reg, aspirationStrength, aspirationTilt, shimmerPct, seed, restart != 0);
}

int vtlGetM33SourceState(double *state)
{
  if (!vtlApiInitialized || !synthesizer) { return 1; }
  if (!state) { return 2; }
  synthesizer->getM33SourceState(state);
  return 0;
}

int vtlSynthesizeM33Batch(
  int numSteps, int samplesPerStep, int nTube,
  double *audioOut,
  const double *lengthsSeq,
  const double *areasSeq,
  const int *articulatorsSeq,
  const double *extrasSeq,
  const double *glottisSeq,
  const double *m33SrcSeq,
  unsigned int seed)
{
  if (!vtlApiInitialized || !synthesizer) { return 1; }
  if (numSteps <= 0 || samplesPerStep <= 0 || nTube <= 0 || !audioOut
      || !lengthsSeq || !areasSeq || !articulatorsSeq || !extrasSeq || !glottisSeq || !m33SrcSeq) { return 2; }
  int rc = vtlResetTractSynthesis();
  if (rc != 0) { return rc; }
  double dummy = 0.0;
  for (int i = 0; i < numSteps; ++i)
  {
    const double *src = m33SrcSeq + (size_t)i * 4;
    rc = synthesizer->setM33SourceControls(src[0], src[1], src[2], src[3], seed, i == 0);
    if (rc != 0) { return 100 + rc; }
    double *lenPtr = const_cast<double*>(lengthsSeq + (size_t)i * nTube);
    double *areaPtr = const_cast<double*>(areasSeq + (size_t)i * nTube);
    int *artPtr = const_cast<int*>(articulatorsSeq + (size_t)i * nTube);
    const double *ext = extrasSeq + (size_t)i * 3;
    double *gPtr = const_cast<double*>(glottisSeq + (size_t)i * 10);
    if (i == 0)
    {
      rc = vtlSynthesisAddTube(0, &dummy, lenPtr, areaPtr, artPtr, ext[0], ext[1], ext[2], gPtr);
      if (rc != 0) { return 200 + rc; }
    }
    rc = vtlSynthesisAddTube(samplesPerStep, audioOut + (size_t)i * samplesPerStep,
                             lenPtr, areaPtr, artPtr, ext[0], ext[1], ext[2], gPtr);
    if (rc != 0) { return 300 + rc; }
  }
  return 0;
}
"""
        )


def build(destination: Path, *, force: bool = False) -> Path:
    allowed_root = (ROOT / "outputs").resolve()
    dest = destination.resolve()
    if not dest.is_relative_to(allowed_root):
        raise RuntimeError(f"原生实验 DLL 只能写入 {allowed_root} 之下，拒绝路径: {dest}")
    if dest.exists():
        if not force:
            dll = dest / "VocalTractLabM33.dll"
            if dll.is_file():
                print(f"Existing DLL found: {dll}")
                return dll
        shutil.rmtree(dest)
    source = dest / "source"
    source.mkdir(parents=True, exist_ok=False)

    archive = UPSTREAM / "VTL2.4-API-source.zip"
    perturbation = UPSTREAM / "m10_source_perturbation.py"
    if digest(archive) != SOURCE_SHA:
        raise RuntimeError("VTL 2.4 源码压缩包 SHA-256 与锁定基线不符")

    with zipfile.ZipFile(archive) as bundle:
        for name in bundle.namelist():
            p = PurePosixPath(name)
            if p.parent.as_posix() == "Developer/Sources" and p.suffix in {".cpp", ".h"}:
                (source / p.name).write_bytes(bundle.read(name))

    # Keep G2025 perturbation ABI intact too
    runpy.run_path(str(perturbation))["apply"](source)
    patch_m33_native(source)

    vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    vs = subprocess.check_output(
        [
            str(vswhere),
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ],
        text=True,
    ).strip()
    setup = Path(vs) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    if not setup.is_file():
        raise RuntimeError(f"找不到 MSVC x64 编译环境: {setup}")

    args = [
        "/nologo", "/LD", "/MP12", "/O2", "/Oi", "/Ot", "/GL", "/arch:AVX2",
        "/EHsc", "/std:c++14", "/DWIN32", "/D_USRDLL", "/D_USE_MATH_DEFINES", "/MD", "/Isource",
    ]
    args.extend(str(file.relative_to(dest)) for file in sorted(source.glob("*.cpp")))
    args += ["/FeVocalTractLabM33.dll", "/link", "/LTCG", "winmm.lib"]
    (dest / "build.rsp").write_text("\n".join(args), encoding="ascii")
    (dest / "build.cmd").write_text(f'@echo off\ncall "{setup}" >nul\ncl.exe @build.rsp\n', encoding="mbcs")

    with (dest / "build.log").open("wb") as logf:
        proc = subprocess.run(["cmd.exe", "/d", "/c", "build.cmd"], cwd=dest, stdout=logf, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        tail = (dest / "build.log").read_text(encoding="mbcs", errors="replace")[-2500:]
        raise RuntimeError(f"MSVC 编译失败 (rc={proc.returncode}):\n{tail}")

    binary = dest / "VocalTractLabM33.dll"
    report = {
        "source_archive_sha256": digest(archive),
        "ptb_perturbation_patch_sha256": digest(perturbation),
        "m33_builder_sha256": digest(Path(__file__)),
        "dll_sha256": digest(binary),
        "dll_path": str(binary),
        "scope": "VoxFigura M33 isolated G2019 native DLL (REG + ASP_G + ASP_TILT + orthogonal SHIM, no VENT)",
    }
    (dest / "build-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return binary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "native_m33")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    build(args.output_dir, force=args.force)


if __name__ == "__main__":
    main()

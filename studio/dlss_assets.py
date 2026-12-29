"""Optional, local Windows build of the 2600th video player's neural renderer."""

import configparser
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile

from .assets import MODELS, ROOT

SIZE = 768
HOME = MODELS / "dlss5"
RUNTIME = HOME / "neural-runtime"
EXE = RUNTIME / "FaceStudioNR.exe"
WORK = ROOT / ".work"
PLAYER = WORK / "dlss-player-030"
SDK = WORK / "dlss-sdk-030"
BUILD = WORK / "nr-compile"
REPO = "https://github.com/2600th/dlss5-video-player"
TAG = "dlss5-video-player-v0.30.0"
REV = "c8e510bdc06a4fac3e0c2d468776d04313d74b36"
SDK_REV = "a291cc7d2cc642a51566f3dfd5376f635cd1b284"
ZIP = WORK / f"{TAG}-win64.zip"
ZIP_SHA = "982d0b0c82cb8f6b749411e7f2498760833dd5fa6861b2a887d13b017da6a4da"
LOCK_SHA = "867a537e800d1a82d48ceb1fdccb3b0d611f971a70192adecc950f2b62e5b658"
PREFIX = "DLSSVideoPlayer-v0.30.0-upscaling-win64/"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(path):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != LOCK_SHA:
        raise RuntimeError("Unexpected DLSS 5 runtime lock.")
    return json.loads(data)["entries"]


def verify_modules(directory, entries):
    expected = {e["destination"].lower() for e in entries}
    for path in directory.rglob("*"):
        if (
            path.suffix.lower() in {".dll", ".addon", ".addon32", ".addon64", ".asi"}
            and path.relative_to(directory).as_posix().lower() not in expected
        ):
            raise RuntimeError(f"Unexpected module in the DLSS 5 runtime: {path.name}")
    for entry in entries:
        path = directory / entry["destination"]
        if path.stat().st_size != entry["size"] or digest(path) != entry["sha256"].lower():
            raise RuntimeError(f"DLSS 5 file failed verification: {path.name}")


def prepare():
    try:
        if digest(EXE) != (HOME / "helper.sha256").read_text().strip():
            raise RuntimeError("DLSS 5 helper changed. Run Setup DLSS 5.cmd.")
        verify_modules(RUNTIME, manifest(HOME / "runtime-lock.json"))
        # ReShade reads these paths before the helper's entry point.
        config = configparser.ConfigParser(interpolation=None)
        config.read_string((RUNTIME / "ReShade.ini").read_text(encoding="utf-8-sig"))
        nr_path = config.get("RenoDX.DLSS5", "NRRuntimePath", fallback="")
        if config.get("ADDON", "AddonPath") != "." or nr_path not in (
            "",
            "nvngx_dlssnr.dll",
            r"310.8.SF-v2\nvngx_dlssnr.dll",
        ):
            raise RuntimeError("Unexpected add-on path. Run Setup DLSS 5.cmd.")
    except (OSError, configparser.Error, UnicodeError) as error:
        raise RuntimeError("DLSS 5 is unavailable. Run Setup DLSS 5.cmd.") from error
    return EXE


def build():
    def run(*args):
        subprocess.run(args, check=True)

    if not PLAYER.exists():
        run(
            "git",
            "clone",
            "--depth",
            "1",
            "--branch",
            TAG,
            "--single-branch",
            REPO + ".git",
            PLAYER,
        )
    head = subprocess.check_output(["git", "-C", PLAYER, "rev-parse", "HEAD"], text=True)
    if head.strip() != REV:
        raise RuntimeError("Unexpected player version.")
    run("git", "-C", PLAYER, "diff", "--exit-code", "--quiet", "HEAD", "--")
    if not SDK.exists():
        run("git", "init", SDK)
        run("git", "-C", SDK, "remote", "add", "origin", "https://github.com/NVIDIA/DLSS.git")
        run("git", "-C", SDK, "config", "remote.origin.promisor", "true")
        run("git", "-C", SDK, "config", "remote.origin.partialclonefilter", "blob:none")
    lib = "lib/Windows_x86_64/x64/nvsdk_ngx_s.lib"
    if not (SDK / lib).is_file():
        run("git", "-C", SDK, "fetch", "--filter=blob:none", "--depth", "1", "origin", SDK_REV)
    run("git", "-C", SDK, "checkout", SDK_REV, "--", "include", lib)
    hook = (ROOT / "native/dlss/attach.cmake").as_posix()
    run(
        "cmake",
        "-S",
        PLAYER,
        "-B",
        BUILD,
        "-G",
        "Visual Studio 17 2022",
        "-A",
        "x64",
        f"-DCMAKE_PROJECT_DLSSVideoPlayer_INCLUDE={hook}",
        f"-DDLSS_SDK={SDK.as_posix()}",
        "-DBUILD_TESTING=OFF",
        "-DDLSS_VIDEO_PLAYER_IPO=OFF",
    )
    run(
        "cmake",
        "--build",
        BUILD,
        "--config",
        "Release",
        "--target",
        "FaceStudioNR",
        "--parallel",
        "1",
    )


def stage():
    if not ZIP.exists():
        partial = ZIP.with_suffix(".partial")
        subprocess.run(
            [
                "curl.exe",
                "--fail",
                "--location",
                "--retry",
                "2",
                "-o",
                partial,
                f"{REPO}/releases/download/{TAG}/{ZIP.name}",
            ],
            check=True,
        )
        if digest(partial) != ZIP_SHA:
            raise RuntimeError("DLSS 5 download failed verification.")
        partial.replace(ZIP)
    elif digest(ZIP) != ZIP_SHA:
        raise RuntimeError(f"Unexpected release archive. Review {ZIP}.")
    lock = PLAYER / "packaging/runtime-lock.json"
    entries = manifest(lock)
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP) as archive:
        files = ["LICENSE", "THIRD_PARTY.md", "EXPERIMENTAL_RUNTIME_NOTICE.txt"]
        files += [
            name.removeprefix(PREFIX)
            for name in archive.namelist()
            if name.startswith(PREFIX + "THIRD_PARTY_LICENSES/") and not name.endswith("/")
        ]
        files += ["neural-runtime/" + e["destination"] for e in entries]
        files += ["neural-runtime/ReShade.ini", "neural-runtime/ReShadePreset.ini"]
        for name in files:
            target = HOME / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(PREFIX + name) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    shutil.copyfile(lock, HOME / lock.name)
    shutil.copyfile(BUILD / "Release" / EXE.name, EXE)
    (HOME / "helper.sha256").write_text(digest(EXE))
    prepare()


if __name__ == "__main__":
    if sys.platform != "win32":
        raise SystemExit("This experimental renderer requires Windows x64.")
    print("Installing the community-modified, unsigned DLSS NR runtime from", REPO, TAG)
    WORK.mkdir(exist_ok=True)
    build()
    stage()
    print("Verified the local renderer. See", HOME / "EXPERIMENTAL_RUNTIME_NOTICE.txt")

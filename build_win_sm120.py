"""Fail-closed source verification and isolated Windows sm_120 build.

Only the standard library and git are required for source verification/tests.
No network access is needed for an existing, initialized source checkout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from enum import Enum
import zipfile
from email.parser import BytesParser

ROOT = Path(__file__).resolve().parent
UPSTREAM_URL = "https://github.com/Dao-AILab/flash-attention.git"
UPSTREAM_TAG = "v2.7.3"
UPSTREAM_COMMIT = "89c5a7dd4e6a8644575bd0c04a286f48c42763ec"
CUTLASS_COMMIT = "c506e16788cb08416a4a57e11a9067beeee29420"
CUTLASS_PATH = "csrc/cutlass"
PATCHES = (
    ("flash-attn-v2.7.3-win-sm120-opt.patch", "4d088dfb7f720315230a0cfd5356c7abbe7654653ac3cf964d379354a837aac5"),
    ("flash-attn-sm120-opt1-to-opt2.patch", "665d3c6dbeca100ec27b983a9b7e98d90c38dccc97a83868117943dbab41ca2e"),
    ("flash-attn-sm120-opt2-to-opt3.patch", "3d677538f3babdd9c9850c3a1cc6c68e2dee2bb3a720e017801db30bee3948c4"),
    ("flash-attn-sm120-opt3-window-fix.patch", "eaf2ac52e09725d8fede374be609593cd239b1c168532552090594f1a07c8800"),
    ("flash-attn-sm120-opt3-p5.patch", "77b27569c8361780b6021b66d6b1be9583f2aae6d2ec959c79d3dd67dac93bef"),
    ("flash-attn-sm120-opt3-to-opt4.patch", "1cbed6269703a1ed1bf3b813d225d66f7dcc4f70cdc2719e7e29b81eca111625"),
)
ALL_DIMS = (32, 64, 96, 128, 160, 192, 256)
TORCH_VERSION = "2.11.0+cu130"


class BuildError(RuntimeError):
    pass


class PatchState(str, Enum):
    UNAPPLIED = "unapplied"
    APPLIED = "applied"
    UNSAFE = "unsafe"
    AMBIGUOUS = "ambiguous"


@dataclass(frozen=True)
class Pins:
    upstream: str
    cutlass: str
    patch_hashes: tuple[str, ...]


PRODUCTION_PINS = Pins(UPSTREAM_COMMIT, CUTLASS_COMMIT, tuple(digest for _, digest in PATCHES))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verified_patch(original: Path, target: Path, expected: str) -> Path:
    # Snapshot the exact bytes once so a later change to the original cannot
    # change the checked/applied patch. Do not normalize CRLF or BOM silently.
    shutil.copyfile(original, target)
    actual = sha256(target)
    if actual != expected:
        raise BuildError(f"Patch SHA-256 mismatch: expected {expected}, got {actual}. "
                         f"Restore the original bytes of {original.name}.")
    return target.resolve()


def git_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    # Inherited repository/config overrides can redirect git to the wrong tree.
    config = {"GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM", "GIT_CONFIG_NOSYSTEM"}
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_") or k.upper() in config}
    env.update(GIT_TERMINAL_PROMPT="0", LC_ALL="C")
    if extra:
        env.update(extra)
    return env


def run(args, *, cwd=None, env=None, check=True, capture=True):
    args = [str(a) for a in args]
    result = subprocess.run(args, cwd=cwd, env=env, check=False,
                            stdout=subprocess.PIPE if capture else None,
                            stderr=subprocess.PIPE if capture else None,
                            text=True, encoding="utf-8", errors="replace")
    if check and result.returncode:
        details = "\n".join(x.strip() for x in (result.stdout, result.stderr) if x and x.strip())
        raise BuildError(f"Command failed ({result.returncode}): {subprocess.list2cmdline(args)}\n{details}")
    return result


def git(repo: Path | None, *args, check=True, extra_env=None):
    command = ["git", "-c", "core.longpaths=true", "-c", "core.hooksPath=" + os.devnull,
               "-c", "core.fsmonitor=false", "-c", "apply.ignoreWhitespace=no",
               "-c", "apply.whitespace=nowarn"]
    if repo is not None:
        command += ["-C", str(repo)]
    return run([*command, *args], env=git_env(extra_env), check=check)


def git_output(repo, *args):
    return git(repo, *args).stdout.strip()


def require_root(repo: Path, expected: str, label: str) -> None:
    if not repo.is_dir():
        raise BuildError(f"{label} directory does not exist: {repo}")
    top = Path(git_output(repo, "rev-parse", "--show-toplevel")).resolve()
    if top != repo.resolve():
        raise BuildError(f"{label} must be the root of its own Git checkout: {repo}; root={top}")
    actual = git_output(repo, "rev-parse", "--verify", "HEAD^{commit}")
    if actual != expected:
        raise BuildError(f"{label} HEAD mismatch: expected {expected}, got {actual}")
    if git_output(repo, "rev-parse", "--is-bare-repository") != "false":
        raise BuildError(f"{label} must be a non-bare working tree")


def check_patch_state(repo: Path, patch: Path) -> PatchState:
    forward = git(repo, "apply", "--check", str(patch), check=False)
    reverse = git(repo, "apply", "--reverse", "--check", str(patch), check=False)
    if forward.returncode == 0 and reverse.returncode != 0:
        return PatchState.UNAPPLIED
    if forward.returncode != 0 and reverse.returncode == 0:
        return PatchState.APPLIED
    if forward.returncode == 0 and reverse.returncode == 0:
        return PatchState.AMBIGUOUS
    print("Forward check:\n" + (forward.stderr or forward.stdout or "(no details)"), file=sys.stderr)
    print("Reverse check:\n" + (reverse.stderr or reverse.stdout or "(no details)"), file=sys.stderr)
    return PatchState.UNSAFE


def require_clean_index(repo: Path, label: str) -> None:
    # Deliberately reject staged patches: this script is not a source editor.
    # A fresh index below also avoids trusting assume-unchanged/sparse flags.
    result = git(repo, "diff", "--cached", "--no-ext-diff", "--quiet", "HEAD", "--", check=False)
    if result.returncode != 0:
        raise BuildError(f"{label} index is not clean against HEAD (or git diff failed). "
                         "Use a fresh checkout; no staged changes are permitted.")


def matching_prefix(repo: Path, patches: tuple[Path, ...], label: str) -> int:
    """Compare the checkout with HEAD and each complete prefix in a private Git index."""
    matches = []
    closest = None
    with tempfile.TemporaryDirectory(prefix="fa-index-") as temp:
        tmp = Path(temp)
        objects = tmp / "objects"
        objects.mkdir()
        original = git_output(repo, "rev-parse", "--path-format=absolute", "--git-path", "objects")
        extra = {"GIT_INDEX_FILE": str(tmp / "index"), "GIT_OBJECT_DIRECTORY": str(objects),
                 "GIT_ALTERNATE_OBJECT_DIRECTORIES": original}
        git(repo, "read-tree", "HEAD", extra_env=extra)
        for count in range(len(patches) + 1):
            if count:
                git(repo, "apply", "--cached", str(patches[count - 1]), extra_env=extra)
            changed = git(repo, "diff", "--no-ext-diff", "--ignore-submodules=all",
                          "--name-only", "--", extra_env=extra).stdout.splitlines()
            # Use the expected index here too: files created by an applied patch
            # are untracked in the caller's index, but belong to this prefix.
            other = git(repo, "ls-files", "--others", "--exclude-standard", extra_env=extra).stdout.splitlines()
            if not changed and not other:
                matches.append(count)
            differences = changed + other
            if closest is None or len(differences) < len(closest):
                closest = differences
    if not matches:
        details = ", ".join(closest[:10])
        raise BuildError(f"{label} differs from every complete patch state (tracked or untracked files): {details}")
    if len(matches) != 1:
        raise BuildError(f"{label} matches multiple patch states: {matches}")
    return matches[0]


def verify_cutlass(repo: Path, pins: Pins) -> None:
    entry = git_output(repo, "ls-tree", "HEAD", "--", CUTLASS_PATH)
    expected = f"160000 commit {pins.cutlass}\t{CUTLASS_PATH}"
    if entry != expected:
        raise BuildError(f"CUTLASS gitlink mismatch: expected {expected!r}, got {entry!r}")
    cutlass = repo / CUTLASS_PATH
    require_root(cutlass, pins.cutlass, "CUTLASS")
    require_clean_index(cutlass, "CUTLASS")
    matching_prefix(cutlass, (), "CUTLASS")
    if not (cutlass / "include/cutlass/cutlass.h").is_file():
        raise BuildError("CUTLASS header missing; initialize the pinned submodule")


def verify_source(repo: Path, patches: tuple[Path, ...], pins: Pins) -> int:
    require_root(repo, pins.upstream, "FlashAttention")
    if tuple(map(sha256, patches)) != pins.patch_hashes:
        raise BuildError("Patch SHA-256 mismatch")
    require_clean_index(repo, "FlashAttention")
    verify_cutlass(repo, pins)
    count = matching_prefix(repo, patches, "FlashAttention")
    boundaries = []
    if count:
        boundaries.append((patches[count - 1], PatchState.APPLIED))
    if count < len(patches):
        boundaries.append((patches[count], PatchState.UNAPPLIED))
    for patch, expected in boundaries:
        state = check_patch_state(repo, patch)
        if state != expected:
            raise BuildError(f"{patch.name}: patch state {state.value}; expected {expected.value}")
    return count


def resolve_source(source_dir: str | None, default_root: Path = ROOT) -> Path:
    if source_dir:
        # Explicit paths must exist; no silent clone into a user's path.
        repo = Path(source_dir).expanduser().resolve()
        if not repo.is_dir():
            raise BuildError(f"Explicit SourceDir does not exist: {repo}")
        return repo
    repo = (default_root / "flash-attention-src").resolve()
    if not repo.exists():
        print(f"Cloning upstream {UPSTREAM_TAG} into {repo}", flush=True)
        # Publish a fully cloned tree in one rename. A failed submodule fetch
        # can otherwise leave a default directory that every retry rejects.
        with tempfile.TemporaryDirectory(prefix="fa-clone-", dir=default_root) as td:
            checkout = Path(td) / "src"
            git(None, "clone", "--template=", "-c", "core.autocrlf=false", "--depth", "1",
                "--branch", UPSTREAM_TAG, "--recurse-submodules=" + CUTLASS_PATH,
                "--shallow-submodules", "--", UPSTREAM_URL, str(checkout))
            try:
                checkout.rename(repo)
            except OSError:
                if not repo.is_dir():
                    raise
                # Another builder finished first. Both callers verify that checkout.
    return repo


def clone_pinned(source: Path, destination: Path, commit: str) -> None:
    # No checkout of an untrusted worktree; copy only committed Git objects.
    # --no-local prevents hardlinks/borrowing and --depth 1 limits history.
    git(None, "clone", "--template=", "-c", "core.autocrlf=false", "-c", "core.longpaths=true",
        "--no-local", "--depth", "1", "--no-checkout", "--", str(source), str(destination))
    git(destination, "checkout", "--detach", commit)


def prepare_build_source(source: Path, destination: Path, patches: tuple[Path, ...], pins: Pins) -> None:
    clone_pinned(source, destination, pins.upstream)
    clone_pinned(source / CUTLASS_PATH, destination / CUTLASS_PATH, pins.cutlass)
    # Never copy working files, even when the caller already has a patched tree.
    # The disposable index tracks added files and enforces each intermediate preimage.
    for patch in patches:
        git(destination, "apply", "--index", str(patch))
    git(destination, "diff", "--exit-code", "--ignore-submodules=all", "--")
    for repo in (destination, destination / CUTLASS_PATH):
        if git_output(repo, "ls-files", "--others"):
            raise BuildError(f"Unexpected extra files in isolated build tree: {repo}")


def selection(value, allowed, label):
    try:
        values = tuple(sorted({int(item) for item in re.split("[;,]", value)}))
    except ValueError as exc:
        raise BuildError(f"Invalid {label}: {value}") from exc
    if not values or not set(values).issubset(allowed):
        raise BuildError(f"{label} must be selected from {allowed}")
    return values


def parse_options(args):
    dims = selection(args.head_dims, ALL_DIMS, "HeadDims")
    archs = selection(args.cuda_archs, (80, 90, 100, 120), "CudaArchs")
    torch_archs = ";".join(f"{a // 10}.{a % 10}" for a in archs)
    if args.torch_arch_list and set(re.split("[;, ]+", args.torch_arch_list.strip())) != set(torch_archs.split(";")):
        raise BuildError(f"TorchArchList must match CudaArchs ({torch_archs})")
    if not (1 <= args.max_jobs <= 128 and 1 <= args.nvcc_threads <= 128):
        raise BuildError("MaxJobs and NvccThreads must be between 1 and 128")
    prefix = "cu130.torch2.11.sm" + ".".join(map(str, archs)) + "."
    if dims == ALL_DIMS:
        flavor = "opt4"
    elif dims == (32,):
        flavor = "yolo32opt4"
    else:
        flavor = "hdim" + ".".join(map(str, dims)) + ".opt4"
    default = prefix + flavor + (".noptx" if args.no_ptx else "")
    local = args.local_version or default
    if not re.fullmatch(r"[a-z0-9]+(?:\.[a-z0-9]+)*", local):
        raise BuildError("LocalVersion must be a canonical lowercase PEP 440 local identifier")
    if (re.fullmatch(r"cu130\.torch2\.11\.sm[0-9.]+\.(?:hdim[0-9.]+\.)?(?:yolo32(?:opt[0-9]*)?|opt[0-9]*)(?:\.noptx)?", local)
            and local != default):
        raise BuildError(f"Reserved wheel label does not match this build; expected {default}")
    return dims, archs, torch_archs, local


def windows_environment() -> dict[str, str]:
    if sys.platform != "win32" or platform.python_implementation() != "CPython" or sys.version_info[:2] != (3, 11) or struct.calcsize("P") != 8 or platform.machine().lower() not in ("amd64", "x86_64"):
        raise BuildError("Build/preflight requires Windows x64 CPython 3.11")
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio/Installer/vswhere.exe"
    vs = run([vswhere, "-latest", "-products", "*", "-version", "[17.0,18.0)",
              "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath", "-utf8"]).stdout.strip()
    if not vs:
        raise BuildError("VS 2022 x64 C++ Build Tools not found")
    vcvars = Path(vs) / "VC/Auxiliary/Build/vcvars64.bat"
    if not vcvars.is_file() or any(c in str(vcvars) for c in '%!^\r\n"'):
        raise BuildError(f"Missing or unsupported vcvars64 path: {vcvars}")
    cmd = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/cmd.exe"
    # /u encodes the internal SET output as UTF-16LE, including Chinese paths.
    # Only the trusted VS batch path goes through cmd; Python/source/output
    # paths are passed to native subprocesses as argument arrays, not shell text.
    command = f'"{cmd}" /d /u /v:off /s /c "call "{vcvars}" >nul && set"'
    result = subprocess.run(command, executable=str(cmd), stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if result.returncode:
        raise BuildError(f"vcvars64 failed: exit {result.returncode}")
    env = {}
    for line in result.stdout.decode("utf-16le").splitlines():
        key, sep, value = line.partition("=")
        if sep and key:
            env[key.upper()] = value
    py_dir = Path(sys.executable).parent
    env["PATH"] = os.pathsep.join((str(py_dir), str(py_dir / "Scripts"), env.get("PATH", "")))
    # Prevent inherited switches from selecting ROCm, skipping compilation or
    # downloading an existing wheel. Remove Git/Python path redirections.
    for key in list(env):
        if (key.startswith(("GIT_", "PYTHON", "FLASH_ATTN_", "FLASH_ATTENTION_"))
                or key in {"CC", "CXX", "CUDAHOSTCXX", "CFLAGS", "CPPFLAGS", "CXXFLAGS", "LDFLAGS",
                           "CL", "_CL_", "LINK", "_LINK_", "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS",
                           "TORCH_EXTENSIONS_DIR", "NVCC_CCBIN", "CUDAARCHS"}):
            env.pop(key)
    env.update(DISTUTILS_USE_SDK="1", MSSdk="1", BUILD_TARGET="cuda",
               FLASH_ATTENTION_FORCE_BUILD="TRUE", FLASH_ATTENTION_SKIP_CUDA_BUILD="FALSE",
               FLASH_ATTENTION_FORCE_CXX11_ABI="FALSE", FLASH_ATTENTION_TRITON_AMD_ENABLE="FALSE",
               PYTHONNOUSERSITE="1")
    return env


def preflight(env: dict[str, str], temp: Path, archs: tuple[int, ...], include_ptx: bool) -> dict:
    probe = r'''
import json, sys, torch, setuptools, wheel, packaging
from importlib.metadata import version
from torch.utils.cpp_extension import CUDA_HOME, is_ninja_available
print(json.dumps(dict(python=sys.version, torch=str(torch.__version__), cuda=torch.version.cuda,
                      hip=torch.version.hip, cuda_home=CUDA_HOME, ninja_available=is_ninja_available(),
                      setuptools=version("setuptools"), wheel=version("wheel"), packaging=version("packaging"))))
'''
    p = run([sys.executable, "-I", "-c", probe], env=env)
    info = json.loads(p.stdout.strip().splitlines()[-1])
    if info["torch"] != TORCH_VERSION or info["cuda"] != "13.0" or info["hip"] is not None:
        raise BuildError(f"Expected PyTorch {TORCH_VERSION} (CUDA 13.0); got {info}")
    if not info["ninja_available"] or not info["cuda_home"]:
        raise BuildError("Ninja or PyTorch CUDA_HOME is unavailable")
    cuda_home = Path(info["cuda_home"]).resolve()
    nvcc = cuda_home / "bin/nvcc.exe"
    if not nvcc.is_file():
        raise BuildError(f"nvcc missing at the path used by PyTorch: {nvcc}")
    # Match torch's CUDA major. 13.3 is the documented reference toolchain;
    # other 13.x versions must pass the exact architecture/flag smoke compile.
    version = run([nvcc, "-V"], env=env).stdout
    match = re.search(r"release\s+(\d+)\.(\d+)", version)
    if not match or int(match.group(1)) != 13:
        raise BuildError(f"Expected CUDA Toolkit 13.x for torch cu130: {version}")
    if match.group(2) != "3":
        print("WARNING: CUDA Toolkit differs from documented 13.3 reference", file=sys.stderr)
    cl = shutil.which("cl.exe", path=env.get("PATH"))
    ninja = shutil.which("ninja.exe", path=env.get("PATH"))
    tool_dir = env.get("VCTOOLSINSTALLDIR")
    if not cl or not ninja or not tool_dir or env.get("VSCMD_ARG_TGT_ARCH", "").lower() != "x64":
        raise BuildError("MSVC x64 or Ninja not found after vcvars64")
    if not Path(cl).resolve().is_relative_to(Path(tool_dir).resolve()):
        raise BuildError(f"cl.exe does not belong to selected VS toolset: {cl}")
    cl_probe = run([cl], env=env, check=False)
    cl_text = cl_probe.stdout + cl_probe.stderr
    cl_version = re.search(r"\b(19)\.(\d+)\.\d+\b", cl_text)
    if not cl_version or int(cl_version.group(2)) < 44:
        raise BuildError(f"Expected MSVC 19.44+; got {cl_text}")
    # Compile (do not run) a trivial kernel. No CUDA driver/GPU is required.
    test = temp / "toolchain_probe.cu"
    test.write_text("__global__ void probe() {}\n", encoding="ascii")
    targets = [f"-gencode=arch=compute_{arch},code=sm_{arch}" for arch in archs]
    if include_ptx and 120 in archs:
        targets.append("-gencode=arch=compute_120,code=compute_120")
    run([nvcc, "-ccbin", str(Path(cl).parent), *targets, "--compress-mode=size",
         "-std=c++17", "-c", test, "-o", temp / "toolchain_probe.obj"], env=env)
    info.update(nvcc=version.strip(), msvc=cl_version.group(0), ninja=run([ninja, "--version"], env=env).stdout.strip(),
                python_executable=sys.executable, git=git_output(None, "--version"))
    # Make the toolchain selected by the probe explicit for the actual build.
    env["CUDA_HOME"] = env["CUDA_PATH"] = str(cuda_home)
    return info


def validate_wheel(path: Path, local: str) -> None:
    expected = f"flash_attn-2.7.3+{local}-cp311-cp311-win_amd64.whl"
    if path.name != expected:
        raise BuildError(f"Unexpected wheel filename: {path.name}; expected {expected}")
    with zipfile.ZipFile(path) as z:
        files = z.namelist()
        if len(files) != len(set(files)) or z.testzip() is not None:
            raise BuildError("Wheel ZIP has duplicate entries or invalid CRC")
        extension = "flash_attn_2_cuda.cp311-win_amd64.pyd"
        if extension not in files or not z.getinfo(extension).file_size:
            raise BuildError("Wheel is missing its CUDA extension")
        meta = [f for f in files if f.endswith(".dist-info/METADATA")]
        wheel = [f for f in files if f.endswith(".dist-info/WHEEL")]
        if len(meta) != 1 or len(wheel) != 1:
            raise BuildError("Missing or ambiguous wheel metadata")
        m = BytesParser().parsebytes(z.read(meta[0]))
        w = BytesParser().parsebytes(z.read(wheel[0]))
        expected_info = f"flash_attn-2.7.3+{local}.dist-info"
        if (meta[0] != expected_info + "/METADATA" or wheel[0] != expected_info + "/WHEEL"
                or re.sub("[-_.]+", "-", m.get("Name", "").lower()) != "flash-attn"
                or m.get("Version") != "2.7.3+" + local or w.get("Root-Is-Purelib", "").lower() != "false"
                or "cp311-cp311-win_amd64" not in w.get_all("Tag", [])):
            raise BuildError("Wheel metadata does not match the requested distribution, ABI or version")


def build(args, dims, archs, torch_archs, local, source, stage, source_prefix, toolchain, env):
    env.update(FLASH_ATTN_CUDA_ARCHS=";".join(map(str, archs)), TORCH_CUDA_ARCH_LIST=torch_archs,
               FLASH_ATTN_HEAD_DIMS=";".join(map(str, dims)),
               FLASH_ATTN_INCLUDE_PTX="0" if args.no_ptx else "1", FLASH_ATTN_LOCAL_VERSION=local,
               MAX_JOBS=str(args.max_jobs), NVCC_THREADS=str(args.nvcc_threads))
    dist = stage / "dist"
    print(f"Building {local}, head_dims={dims}, PTX={120 in archs and not args.no_ptx}", flush=True)
    # -I avoids Python environment/user-site redirects; setup.py still runs
    # with the active interpreter and its installed build dependencies.
    run([sys.executable, "-I", "-u", "setup.py", "bdist_wheel", "--dist-dir", str(dist)], cwd=stage, env=env, capture=False)
    wheels = list(dist.glob("*.whl"))
    if len(wheels) != 1:
        raise BuildError(f"Expected exactly one new wheel, found {len(wheels)}")
    validate_wheel(wheels[0], local)
    manifest = dict(upstream_commit=UPSTREAM_COMMIT, cutlass_commit=CUTLASS_COMMIT,
                    patches=[dict(name=name, sha256=h) for name, h in PATCHES],
                    source_dir=str(source), source_applied_patches=source_prefix, head_dims=list(dims),
                    cuda_archs=list(archs), torch_arch_list=torch_archs,
                    include_ptx=120 in archs and not args.no_ptx, max_jobs=args.max_jobs, nvcc_threads=args.nvcc_threads,
                    local_version=local, toolchain=toolchain,
                    wheel=wheels[0].name, wheel_sha256=sha256(wheels[0]))
    output_root = Path(args.output_dir).expanduser().resolve() if args.output_dir else ROOT / "dist"
    output_root.mkdir(parents=True, exist_ok=True)
    # The wheel is a published artifact. Inherit the chosen output directory's
    # access rules so a different Windows account can consume a builder's work.
    output = output_root / ("sm120-" + uuid.uuid4().hex)
    output.mkdir()
    try:
        shutil.copy2(wheels[0], output / wheels[0].name)
        if sha256(output / wheels[0].name) != manifest["wheel_sha256"]:
            raise BuildError("Copied wheel checksum mismatch")
        (output / "build-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    except BaseException:
        shutil.rmtree(output, ignore_errors=True)
        raise
    print(f"Verified wheel and manifest: {output}", flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir")
    p.add_argument("--head-dims", default=";".join(map(str, ALL_DIMS)))
    p.add_argument("--cuda-archs", default="120")
    p.add_argument("--torch-arch-list")
    p.add_argument("--local-version")
    p.add_argument("--max-jobs", type=int, default=3)
    p.add_argument("--nvcc-threads", type=int, default=1)
    p.add_argument("--no-ptx", action="store_true")
    p.add_argument("--output-dir")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--verify-only", action="store_true")
    modes.add_argument("--preflight-only", action="store_true")
    args = p.parse_args(argv)
    try:
        dims, archs, torch_archs, local = parse_options(args)
        git(None, "--version")
        if not args.verify_only:
            env = windows_environment()
        with tempfile.TemporaryDirectory(prefix="fa-sm120-") as td:
            temp = Path(td)
            patches = tuple(verified_patch(ROOT / name, temp / name, digest) for name, digest in PATCHES)
            source = resolve_source(args.source_dir, ROOT)
            count = verify_source(source, patches, PRODUCTION_PINS)
            print(f"Verified {source}: {count}/{len(patches)} patches applied, "
                  f"upstream={PRODUCTION_PINS.upstream}, CUTLASS={PRODUCTION_PINS.cutlass}", flush=True)
            stage = temp / "src"
            prepare_build_source(source, stage, patches, PRODUCTION_PINS)
            print("Applied complete patch chain in isolated checkout", flush=True)
            if args.verify_only:
                return 0
            toolchain = preflight(env, temp, archs, not args.no_ptx)
            print(json.dumps(toolchain, indent=2), flush=True)
            if args.preflight_only:
                return 0
            build(args, dims, archs, torch_archs, local, source, stage, count, toolchain, env)
        return 0
    except (BuildError, OSError, ValueError, zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())

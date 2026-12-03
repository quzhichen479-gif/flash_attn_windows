"""Offline tests of the production helper using actual temporary Git repositories.

Run from the repository root: python -m unittest discover -s tests -p test_build_win_sm120.py -v
No GPU, PyTorch, CUDA, PowerShell or network is required.
"""
import argparse
import contextlib
import io
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch as mock_patch
import zipfile

import build_win_sm120 as b


def cmd(repo, *args):
    return subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                           "-c", "core.autocrlf=false", "-c", "protocol.file.allow=always", "-C", str(repo), *args],
                          check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=b.git_env()).stdout


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


class SourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="fa-fixture-")
        cls.root = Path(cls.tmp.name)
        cutlass = cls.root / "cutlass-upstream"
        cutlass.mkdir()
        cmd(cutlass, "init")
        write(cutlass / "include/cutlass/cutlass.h", "// pinned header\n")
        cmd(cutlass, "add", ".")
        cmd(cutlass, "commit", "-m", "cutlass pinned")
        cls.cutlass_sha = cmd(cutlass, "rev-parse", "HEAD").decode().strip()
        write(cutlass / "include/cutlass/cutlass.h", "// wrong header\n")
        cmd(cutlass, "commit", "-am", "cutlass later")
        cls.wrong_cutlass = cmd(cutlass, "rev-parse", "HEAD").decode().strip()
        upstream = cls.root / "upstream"
        upstream.mkdir()
        cmd(upstream, "init")
        write(upstream / "setup.py", "before = 1\n")
        write(upstream / "kernel.h", "// baseline kernel\n")
        write(upstream / "unchanged.txt", "baseline unrelated\n")
        write(upstream / ".gitignore", "build/\ndist/\n")
        cmd(upstream, "submodule", "add", str(cutlass), b.CUTLASS_PATH)
        cmd(upstream / b.CUTLASS_PATH, "checkout", "--detach", cls.cutlass_sha)
        cmd(upstream, "add", ".")
        cmd(upstream, "commit", "-m", "upstream pinned")
        cls.upstream_sha = cmd(upstream, "rev-parse", "HEAD").decode().strip()
        write(upstream / "setup.py", "before = 2\n")
        write(upstream / "kernel.h", "// optimized kernel\n")
        cls.patch = cls.root / "step1.patch"
        cls.patch.write_bytes(cmd(upstream, "diff", "--binary", "--", "setup.py", "kernel.h"))
        cmd(upstream, "restore", "setup.py", "kernel.h")
        cls.upstream = upstream
        cls.pins = b.Pins(cls.upstream_sha, cls.cutlass_sha, (b.sha256(cls.patch),))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="case with spaces-", dir=self.root)
        self.addCleanup(self.temp.cleanup)
        self.case = Path(self.temp.name)
        self.source = self.case / "flash-attention-src"
        cmd(self.case, "clone", "--no-local", str(self.upstream), str(self.source))
        cmd(self.source, "submodule", "update", "--init", b.CUTLASS_PATH)
        self.assertEqual(b.git_output(self.source, "rev-parse", "HEAD"), self.pins.upstream)

    def verify(self):
        with contextlib.redirect_stderr(io.StringIO()):
            return b.verify_source(self.source, (self.patch,), self.pins)

    def apply(self):
        b.git(self.source, "apply", str(self.patch))

    def test_clean_forward(self):
        self.assertEqual(self.verify(), 0)

    def test_already_applied_reverse(self):
        self.apply()
        before = cmd(self.source, "diff", "--binary")
        self.assertEqual(self.verify(), 1)
        self.assertEqual(cmd(self.source, "diff", "--binary"), before)

    def test_partial_patch(self):
        b.git(self.source, "apply", "--include=setup.py", str(self.patch))
        self.assertEqual(b.check_patch_state(self.source, self.patch), b.PatchState.UNSAFE)
        with self.assertRaisesRegex(b.BuildError, "differs from every complete patch state"):
            self.verify()

    def test_conflicting_patch(self):
        write(self.source / "setup.py", "different source\n")
        with self.assertRaisesRegex(b.BuildError, "differs from every complete patch state"):
            self.verify()

    def test_applied_plus_unrelated_edit(self):
        self.apply()
        write(self.source / "unchanged.txt", "unrelated edit\n")
        self.assertEqual(b.check_patch_state(self.source, self.patch), b.PatchState.APPLIED)
        with self.assertRaisesRegex(b.BuildError, "unchanged.txt"):
            self.verify()

    def test_clean_patch_with_unrelated_edit(self):
        write(self.source / "unchanged.txt", "unrelated edit\n")
        self.assertEqual(b.check_patch_state(self.source, self.patch), b.PatchState.UNAPPLIED)
        with self.assertRaisesRegex(b.BuildError, "unchanged.txt"):
            self.verify()

    def test_staged_patch_rejected(self):
        self.apply()
        cmd(self.source, "add", "setup.py", "kernel.h")
        with self.assertRaisesRegex(b.BuildError, "index is not clean"):
            self.verify()

    def test_untracked_rejected(self):
        write(self.source / "extra.py", "unexpected\n")
        with self.assertRaisesRegex(b.BuildError, "untracked"):
            self.verify()

    def test_wrong_upstream_commit(self):
        cmd(self.source, "commit", "--allow-empty", "-m", "wrong upstream")
        with self.assertRaisesRegex(b.BuildError, "FlashAttention HEAD mismatch"):
            self.verify()

    def test_wrong_cutlass_commit(self):
        cmd(self.source / b.CUTLASS_PATH, "checkout", "--detach", self.wrong_cutlass)
        with self.assertRaisesRegex(b.BuildError, "CUTLASS HEAD mismatch"):
            self.verify()

    def test_uninitialized_cutlass(self):
        cmd(self.source, "submodule", "deinit", "-f", b.CUTLASS_PATH)
        with self.assertRaisesRegex(b.BuildError, "CUTLASS must be the root"):
            self.verify()

    def test_dirty_cutlass(self):
        write(self.source / b.CUTLASS_PATH / "include/cutlass/cutlass.h", "// dirty\n")
        with self.assertRaisesRegex(b.BuildError, "CUTLASS differs"):
            self.verify()

    def test_bad_gitlink(self):
        fake = b.Pins(self.pins.upstream, self.wrong_cutlass, self.pins.patch_hashes)
        with self.assertRaisesRegex(b.BuildError, "gitlink mismatch"):
            b.verify_source(self.source, (self.patch,), fake)

    def test_patch_checksum(self):
        invalid = self.case / "changed.patch"
        invalid.write_bytes(self.patch.read_bytes() + b"\n")
        with self.assertRaisesRegex(b.BuildError, "SHA-256 mismatch"):
            b.verify_source(self.source, (invalid,), self.pins)
        with self.assertRaisesRegex(b.BuildError, "SHA-256 mismatch"):
            b.verified_patch(invalid, self.case / "snapshot.patch", self.pins.patch_hashes)

    def test_non_root_and_missing_explicit_source(self):
        with self.assertRaisesRegex(b.BuildError, "must be the root"):
            b.verify_source(self.source / "csrc", (self.patch,), self.pins)
        with self.assertRaisesRegex(b.BuildError, "Explicit SourceDir does not exist"):
            b.resolve_source(str(self.case / "missing"), self.case)

    def test_interrupted_default_clone_is_retryable(self):
        fresh_root = self.case / "default"
        fresh_root.mkdir()
        def interrupted(repo, *args):
            worktree = Path(args[-1])
            write(worktree / "setup.py", "incomplete\n")
            raise b.BuildError("submodule fetch failed")
        with mock_patch.object(b, "git", side_effect=interrupted):
            with self.assertRaisesRegex(b.BuildError, "fetch failed"):
                b.resolve_source(None, fresh_root)
        self.assertEqual(list(fresh_root.iterdir()), [])

    def test_ignored_build_artifacts_not_copied(self):
        self.apply()
        write(self.source / "build/old.obj", "stale object\n")
        write(self.source / "dist/old.whl", "stale wheel\n")
        self.assertEqual(self.verify(), 1)
        stage = self.case / "isolated build"
        b.prepare_build_source(self.source, stage, (self.patch,), self.pins)
        self.assertEqual(b.git_output(stage, "show", ":setup.py"), "before = 2")
        self.assertFalse((stage / "build").exists())
        self.assertFalse((stage / "dist").exists())
        self.assertTrue((self.source / "build/old.obj").exists())

    def test_isolated_build_from_unapplied_source(self):
        stage = self.case / "isolated build"
        b.prepare_build_source(self.source, stage, (self.patch,), self.pins)
        self.assertEqual(self.verify(), 0)
        self.assertEqual(b.git_output(stage, "show", ":setup.py"), "before = 2")
        self.assertEqual((stage / "setup.py").read_bytes(), b"before = 2\n")

    def test_main_default_and_explicit_same_path(self):
        shutil.copyfile(self.patch, self.case / self.patch.name)
        with mock_patch.multiple(b, ROOT=self.case, PATCHES=((self.patch.name, self.pins.patch_hashes[0]),),
                                 PRODUCTION_PINS=self.pins), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(b.main(["--verify-only"]), 0)
            self.apply()
            self.assertEqual(b.main(["--source-dir", str(self.source), "--verify-only"]), 0)
            write(self.source / "unchanged.txt", "unexpected edit\n")
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(b.main(["--source-dir", str(self.source), "--verify-only"]), 1)
                self.assertIn("unchanged.txt", err.getvalue())
            self.assertIn("0/1 patches applied", out.getvalue())
            self.assertIn("1/1 patches applied", out.getvalue())

    def test_real_ambiguous_patch(self):
        # A hunk can match both versions at distinct offsets in one file.
        repo = self.case / "ambiguous repo"
        repo.mkdir()
        cmd(repo, "init")
        before = "start\na\nb\nc\nold\nd\ne\nf\nend\n"
        after = before.replace("old", "new")
        write(repo / "repeated.txt", before)
        cmd(repo, "add", "repeated.txt")
        cmd(repo, "commit", "-m", "baseline")
        write(repo / "repeated.txt", after)
        p = self.case / "ambiguous.patch"
        p.write_bytes(cmd(repo, "diff", "--", "repeated.txt"))
        write(repo / "repeated.txt", before + "separator\n" + after)
        self.assertEqual(b.check_patch_state(repo, p), b.PatchState.AMBIGUOUS)

    def test_ambiguous_two_successes_fail_closed(self):
        ok = subprocess.CompletedProcess([], 0, "", "")
        with mock_patch.object(b, "git", return_value=ok):
            self.assertEqual(b.check_patch_state(self.source, self.patch), b.PatchState.AMBIGUOUS)
        with mock_patch.object(b, "check_patch_state", return_value=b.PatchState.AMBIGUOUS):
            with self.assertRaisesRegex(b.BuildError, "patch state ambiguous"):
                self.verify()

    def test_detached_shallow_checkout(self):
        shallow = self.case / "shallow source"
        b.clone_pinned(self.source, shallow, self.pins.upstream)
        b.clone_pinned(self.source / b.CUTLASS_PATH, shallow / b.CUTLASS_PATH, self.pins.cutlass)
        self.assertEqual(b.git_output(shallow, "rev-parse", "--is-shallow-repository"), "true")
        self.assertEqual(b.verify_source(shallow, (self.patch,), self.pins), 0)
        stage = self.case / "stage from shallow"
        b.prepare_build_source(shallow, stage, (self.patch,), self.pins)
        self.assertEqual(b.git_output(stage, "show", ":setup.py"), "before = 2")

    def test_overlapping_chain_with_new_file_and_deletion(self):
        # Step 2 introduces a file that a later patch edits. None of these files
        # are staged in the user checkout; the build stage tracks them privately.
        # Generate all three fixture patches with identical LF normalization.
        # Verification below still uses the checkout's effective Git settings.
        cmd(self.source, "apply", str(self.patch))
        cmd(self.source, "add", "-u")
        write(self.source / "added.cu", "first kernel\n")
        cmd(self.source, "add", "--intent-to-add", "added.cu")
        second = self.case / "step2.patch"
        second.write_bytes(cmd(self.source, "diff", "--full-index"))
        cmd(self.source, "add", "added.cu")
        write(self.source / "added.cu", "new kernel\n")
        (self.source / "kernel.h").unlink()
        third = self.case / "step3.patch"
        third.write_bytes(cmd(self.source, "diff", "--full-index"))
        cmd(self.source, "reset", "--hard", "HEAD")  # disposable generated fixture only
        patches = (self.patch, second, third)
        pins = b.Pins(self.pins.upstream, self.pins.cutlass, tuple(map(b.sha256, patches)))
        for count in range(4):
            self.assertEqual(b.verify_source(self.source, patches, pins), count)
            if count < len(patches):
                b.git(self.source, "apply", str(patches[count]))
        stage = self.case / "isolated"
        b.prepare_build_source(self.source, stage, patches, pins)
        self.assertEqual((stage / "added.cu").read_bytes(), b"new kernel\n")
        self.assertFalse((stage / "kernel.h").exists())
        write(self.source / "added.cu", "unexpected\n")
        with self.assertRaisesRegex(b.BuildError, "added.cu"):
            b.verify_source(self.source, patches, pins)

    def test_crlf_worktree_with_git_autocrlf(self):
        global_config = self.case / "gitconfig"
        write(global_config, "[core]\n    autocrlf = true\n")
        with mock_patch.dict(os.environ, GIT_CONFIG_GLOBAL=str(global_config)):
            for name in ("setup.py", "kernel.h", "unchanged.txt"):
                f = self.source / name
                f.write_bytes(f.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
            self.assertEqual(self.verify(), 0)
            self.apply()
            self.assertEqual(self.verify(), 1)

    def test_assume_unchanged_does_not_hide_dirty_source(self):
        cmd(self.source, "update-index", "--assume-unchanged", "unchanged.txt")
        write(self.source / "unchanged.txt", "hidden modification\n")
        with self.assertRaisesRegex(b.BuildError, "unchanged.txt"):
            self.verify()

    def test_no_real_index_or_objects_modified(self):
        self.apply()
        git_dir = Path(b.git_output(self.source, "rev-parse", "--absolute-git-dir"))
        def snapshot():
            return {str(p.relative_to(git_dir)): b.sha256(p) for p in git_dir.rglob("*")
                    if p.is_file() and (p.name == "index" or "objects" in p.parts)}
        before = snapshot()
        self.assertEqual(self.verify(), 1)
        self.assertEqual(snapshot(), before)


class OptionAndWheelTests(unittest.TestCase):
    def opts(self, **overrides):
        params = dict(head_dims="32;64;96;128;160;192;256", cuda_archs="120", torch_arch_list="12.0",
                      max_jobs=4, nvcc_threads=1, local_version=None, no_ptx=False)
        params.update(overrides)
        return argparse.Namespace(**params)

    def test_label_and_dimensions(self):
        self.assertEqual(b.parse_options(self.opts())[-1], "cu130.torch2.11.sm120.opt4")
        self.assertEqual(b.parse_options(self.opts(head_dims="32"))[-1], "cu130.torch2.11.sm120.yolo32opt4")
        self.assertTrue(b.parse_options(self.opts(no_ptx=True))[-1].endswith(".noptx"))
        dims, archs, torch_archs, _ = b.parse_options(self.opts(
            head_dims="96,32;32", cuda_archs="120;80", torch_arch_list=None))
        self.assertEqual((dims, archs, torch_archs), ((32, 96), (80, 120), "8.0;12.0"))
        for changes in ({"head_dims": "80"}, {"cuda_archs": "75"}, {"torch_arch_list": "8.0"},
                        {"max_jobs": 0}, {"nvcc_threads": 129}, {"local_version": "cu130.torch2.11.sm120.opt2"},
                        {"head_dims": "32", "local_version": "cu130.torch2.11.sm120.opt4"}):
            with self.subTest(changes=changes), self.assertRaises(b.BuildError):
                b.parse_options(self.opts(**changes))

    def test_wheel_metadata_and_pyd(self):
        with tempfile.TemporaryDirectory() as tmp:
            local = "cu130.torch2.11.sm120.opt"
            wheel = Path(tmp) / f"flash_attn-2.7.3+{local}-cp311-cp311-win_amd64.whl"
            for include_pyd in (True, False):
                with zipfile.ZipFile(wheel, "w") as z:
                    info = f"flash_attn-2.7.3+{local}.dist-info"
                    z.writestr(info + "/METADATA", f"Name: flash-attn\nVersion: 2.7.3+{local}\n")
                    z.writestr(info + "/WHEEL", "Root-Is-Purelib: false\nTag: cp311-cp311-win_amd64\n")
                    if include_pyd:
                        z.writestr("flash_attn_2_cuda.cp311-win_amd64.pyd", b"synthetic fixture only")
                if include_pyd:
                    b.validate_wheel(wheel, local)
                else:
                    with self.assertRaisesRegex(b.BuildError, "missing its CUDA extension"):
                        b.validate_wheel(wheel, local)


if __name__ == "__main__":
    unittest.main()

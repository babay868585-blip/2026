"""Offline unit tests for RepoFS, ProjectMap, files tool, self-edits, and probe_fs."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from assistant_2026 import config
from assistant_2026.agent import Agent2026
from assistant_2026.fs import ProjectMap, RepoFS, RepoFSError, RepoPathError
from assistant_2026.healing import HealingRuntime, build_default_probes, probe_fs
from assistant_2026.instructions import AGENT_INSTRUCTIONS, compose_instructions
from assistant_2026.tools.files import FilesToolExecutor, pop_pending_fs_notices


class RepoFSAndProjectMapTests(unittest.IsolatedAsyncioTestCase):
    async def test_all_repofs_operations_and_edit_semantics(self) -> None:
        with tempfile.TemporaryDirectory(prefix="2026-fs-ops-") as tmp:
            root = Path(tmp)
            fs = RepoFS(root)

            await fs.mkdir("sub/dir")
            w = await fs.write("sub/dir/hello.txt", "alpha\nbeta\nbeta\ngamma\n")
            self.assertGreater(w["bytes_written"], 0)

            await fs.append("sub/dir/hello.txt", "delta\n")
            stat_res = await fs.stat("sub/dir/hello.txt")
            self.assertTrue(stat_res["exists"])
            self.assertEqual(stat_res["lines"], 5)

            # Line-ranged read
            r_part = await fs.read("sub/dir/hello.txt", start_line=2, end_line=4)
            self.assertIn("beta", r_part["content"])
            self.assertNotIn("alpha", r_part["content"])
            self.assertTrue(r_part["truncated"])

            # Edit fails on missing match
            with self.assertRaises(RepoFSError):
                await fs.edit("sub/dir/hello.txt", "nonexistent", "x")

            # Edit fails on ambiguous match unless replace_all=True
            with self.assertRaises(RepoFSError):
                await fs.edit("sub/dir/hello.txt", "beta", "BETA")

            ed_all = await fs.edit("sub/dir/hello.txt", "beta", "BETA", replace_all=True)
            self.assertEqual(ed_all["replacements"], 2)

            # List, tree, search, diff
            listed = await fs.list("sub/dir")
            self.assertEqual(listed[0]["name"], "hello.txt")
            tree_lines = await fs.tree(".")
            self.assertTrue(any("hello.txt" in ln for ln in tree_lines))
            hits = await fs.search("BETA", glob="*.txt")
            self.assertEqual(len(hits), 2)
            self.assertEqual(hits[0]["line"], 2)

            # Copy, move, diff between files, diff against backup, delete + recursive guard
            await fs.copy("sub/dir/hello.txt", "sub/copy.txt")
            await fs.move("sub/copy.txt", "sub/moved.txt")
            await fs.edit("sub/moved.txt", "alpha", "ALPHA")
            d_files = await fs.diff("sub/dir/hello.txt", "sub/moved.txt")
            self.assertIn("-alpha", d_files)
            self.assertIn("+ALPHA", d_files)

            # Binary guard & base64
            (root / "blob.bin").write_bytes(b"\x00\x01\x02PNG")
            bin_meta = await fs.read("blob.bin")
            self.assertTrue(bin_meta["is_binary"])
            self.assertIsNone(bin_meta["content"])
            bin_b64 = await fs.read("blob.bin", as_base64=True)
            self.assertEqual(bin_b64["encoding"], "base64")

            # Non-empty dir delete requires recursive=True
            with self.assertRaises(RepoFSError):
                await fs.delete("sub", recursive=False)
            await fs.delete("sub", recursive=True)
            self.assertFalse((root / "sub").exists())

            hist = await fs.history(limit=20)
            self.assertGreaterEqual(len(hist), 5)

    async def test_path_escapes_symlinks_and_git_writes_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="2026-fs-sec-") as tmp, tempfile.TemporaryDirectory(
            prefix="2026-outside-"
        ) as out_tmp:
            root = Path(tmp)
            outside = Path(out_tmp)
            (outside / "secret.txt").write_text("nope", encoding="utf-8")
            (root / ".git").mkdir()
            (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            os.symlink(outside / "secret.txt", root / "escape_link.txt")
            os.symlink(outside, root / "escape_dir")

            fs = RepoFS(root)
            for bad_path in (
                "../outside.txt",
                str(outside / "secret.txt"),
                "escape_link.txt",
                "escape_dir/new.txt",
            ):
                with self.assertRaises(RepoPathError):
                    await fs.read(bad_path)
                with self.assertRaises(RepoPathError):
                    await fs.write(bad_path, "pwn")

            for git_path in (".git/HEAD", ".git/hooks/pre-commit"):
                with self.assertRaises(RepoPathError):
                    await fs.write(git_path, "corrupt")
                with self.assertRaises(RepoPathError):
                    await fs.delete(git_path)

    async def test_backup_undo_including_gitignored_and_atomic_write_no_partial(self) -> None:
        with tempfile.TemporaryDirectory(prefix="2026-fs-undo-") as tmp:
            root = Path(tmp)
            (root / ".gitignore").write_text(".env.local\n", encoding="utf-8")
            env_file = root / ".env.local"
            env_file.write_text("MY_TOKEN=original_secret\n", encoding="utf-8")
            os.chmod(env_file, 0o600)

            fs = RepoFS(root)
            ov = await fs.write(".env.local", "MY_TOKEN=overwritten\n")
            self.assertEqual(env_file.read_text(encoding="utf-8"), "MY_TOKEN=overwritten\n")
            self.assertEqual(stat.S_IMODE(env_file.stat().st_mode), 0o600)

            # Undo overwrite restores exact original content & mode
            await fs.undo(ov["op_id"])
            self.assertEqual(env_file.read_text(encoding="utf-8"), "MY_TOKEN=original_secret\n")
            self.assertEqual(stat.S_IMODE(env_file.stat().st_mode), 0o600)

            # Delete & undo restores deleted file
            dl = await fs.delete(".env.local")
            self.assertFalse(env_file.exists())
            await fs.undo(dl["op_id"])
            self.assertEqual(env_file.read_text(encoding="utf-8"), "MY_TOKEN=original_secret\n")

            # Simulated failure during os.replace leaves original intact and no .tmp leftovers
            with mock.patch("assistant_2026.fs.repofs.os.replace", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    await fs.write(".env.local", "PARTIAL_BAD")
            self.assertEqual(env_file.read_text(encoding="utf-8"), "MY_TOKEN=original_secret\n")
            leftovers = [p.name for p in root.iterdir() if p.name.endswith(".tmp")]
            self.assertEqual(leftovers, [])

    async def test_trash_size_cap_oldest_first_and_audit_log_has_no_secrets(self) -> None:
        with tempfile.TemporaryDirectory(prefix="2026-fs-cap-") as tmp:
            root = Path(tmp)
            fs = RepoFS(root)
            secret_val = "ghp_NeverLogThisToken1234567890"
            await fs.write("a.txt", ("A" * 600_000) + f"\nGITHUB_TOKEN={secret_val}\n")

            # Cap ~ 0.6 MB so writing two large backups forces eviction of older backups
            with mock.patch.object(config, "FS_TRASH_MAX_MB", 0.6):
                op2 = await fs.write("a.txt", "B" * 600_000)
                time.sleep(0.02)
                op3 = await fs.write("a.txt", "C" * 600_000)

            backup_dirs = [d for d in fs.trash_dir.iterdir() if d.is_dir()]
            total_trash_bytes = sum(fs._dir_size_bytes(d) for d in backup_dirs)
            self.assertLessEqual(total_trash_bytes, int(0.6 * 1024 * 1024))
            self.assertFalse(any(d.name.endswith(op2["op_id"]) for d in backup_dirs))
            self.assertTrue(any(d.name.endswith(op3["op_id"]) for d in backup_dirs))

            audit_raw = fs.audit_path.read_text(encoding="utf-8")
            self.assertNotIn(secret_val, audit_raw)
            self.assertNotIn("AAAAAA", audit_raw)

    async def test_secret_masking_switch_on_and_off(self) -> None:
        with tempfile.TemporaryDirectory(prefix="2026-fs-mask-") as tmp:
            root = Path(tmp)
            fs = RepoFS(root)
            tok = "super_secret_token_987654"
            await fs.write(".env.local", f"GITHUB_TOKEN={tok}\nPUBLIC_NAME=2026\n")

            with mock.patch.object(config, "FS_REVEAL_SECRETS", False):
                r_masked = await fs.read(".env.local")
                self.assertIn("GITHUB_TOKEN=[REDACTED]", r_masked["content"])
                self.assertIn("PUBLIC_NAME=2026", r_masked["content"])
                self.assertNotIn(tok, r_masked["content"])

            with mock.patch.object(config, "FS_REVEAL_SECRETS", True):
                r_raw = await fs.read(".env.local")
                self.assertIn(f"GITHUB_TOKEN={tok}", r_raw["content"])

    async def test_full_rewrite_of_masked_secret_file_is_refused(self) -> None:
        with tempfile.TemporaryDirectory(prefix="2026-fs-maskwrite-") as tmp:
            root = Path(tmp)
            fs = RepoFS(root)
            executor = FilesToolExecutor(fs=fs, project_map=ProjectMap(root).rebuild())
            real_key = "AIzaSyFAKEFAKEFAKEFAKEFAKEFAKE12345"
            env_text = f"GEMINI_API_KEY={real_key}\nPUBLIC_NAME=2026\n"
            await fs.write(".env.local", env_text)
            env_file = root / ".env.local"

            with mock.patch.object(config, "FS_REVEAL_SECRETS", False):
                seen = (await fs.read(".env.local"))["content"]
                self.assertIn("GEMINI_API_KEY=[REDACTED]", seen)

                # The model reads the masked text and tries to write the whole file back.
                with self.assertRaises(RepoFSError) as ctx:
                    await fs.write(".env.local", seen + "NEW_FLAG=1\n")
                self.assertIn("edit or append", str(ctx.exception))
                self.assertEqual(env_file.read_text(encoding="utf-8"), env_text)

                # Same refusal through the voice tool, as a short plain message.
                out = await executor.execute(
                    action="write", path=".env.local", content=seen + "NEW_FLAG=1\n"
                )
                self.assertTrue(out.startswith("File error: Refused"))
                self.assertEqual(env_file.read_text(encoding="utf-8"), env_text)

                # edit and append keep the real secret untouched.
                await fs.edit(".env.local", "PUBLIC_NAME=2026", "PUBLIC_NAME=2027")
                await fs.append(".env.local", "NEW_FLAG=1\n")
                final = env_file.read_text(encoding="utf-8")
                self.assertIn(f"GEMINI_API_KEY={real_key}", final)
                self.assertIn("PUBLIC_NAME=2027", final)
                self.assertIn("NEW_FLAG=1", final)

                # Files without secrets, and new files, may still contain the marker text.
                await fs.write("notes.txt", "plain")
                await fs.write("notes.txt", "the value shows as [REDACTED] to the model")
                await fs.write("brand_new.txt", "[REDACTED] is fine in a new file")

            # With masking off the model sees real values, so a full rewrite is allowed.
            with mock.patch.object(config, "FS_REVEAL_SECRETS", True):
                await fs.write(".env.local", "GEMINI_API_KEY=[REDACTED]\n")

    async def test_backup_store_and_folders_containing_it_are_protected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="2026-fs-trashguard-") as tmp:
            root = Path(tmp)
            fs = RepoFS(root)
            (root / "data").mkdir()
            (root / "data" / "memory.db").write_bytes(b"db" * 500)
            await fs.write("a.txt", "v1")
            second = await fs.write("a.txt", "v2")
            backups_before = sorted(d.name for d in fs.trash_dir.iterdir())

            # Deleting the folder that contains the backup store is refused, not recursed.
            with self.assertRaises(RepoFSError) as ctx:
                await fs.delete("data", recursive=True)
            self.assertIn("contains the undo backup store", str(ctx.exception))
            self.assertTrue((root / "data" / "memory.db").exists())

            # The backup store itself, and anything inside it, cannot be changed.
            for coro in (
                fs.delete("data/fs_trash", recursive=True),
                fs.move("data", "data_old"),
                fs.move("a.txt", "data/fs_trash/stolen.txt"),
                fs.copy("a.txt", "data/fs_trash/copy.txt"),
                fs.write("data/fs_trash/x.txt", "x"),
                fs.append("data/fs_trash/x.txt", "x"),
                fs.edit(f"data/fs_trash/{backups_before[0]}/a.txt", "v1", "v9"),
            ):
                with self.assertRaises(RepoFSError):
                    await coro

            # Nothing was nested into itself and no backup was added, lost or changed.
            self.assertEqual(sorted(d.name for d in fs.trash_dir.iterdir()), backups_before)
            self.assertEqual(list(fs.trash_dir.rglob("fs_trash")), [])

            # Single files inside data/ can still be deleted, and undo still works.
            gone = await fs.delete("data/memory.db")
            self.assertFalse((root / "data" / "memory.db").exists())
            await fs.undo(gone["op_id"])
            self.assertEqual((root / "data" / "memory.db").read_bytes(), b"db" * 500)
            await fs.undo(second["op_id"])
            self.assertEqual((root / "a.txt").read_text(encoding="utf-8"), "v1")

            # The voice tool reports the refusal as a plain message and deletes nothing.
            executor = FilesToolExecutor(fs=fs, project_map=ProjectMap(root).rebuild())
            with mock.patch.object(config, "FS_CONFIRM_DESTRUCTIVE", False):
                out = await executor.execute(action="delete", path="data", recursive=True)
            self.assertTrue(out.startswith("File error: Refused"))
            self.assertTrue((root / "data").exists())

    async def test_concurrent_writes_serialized(self) -> None:
        with tempfile.TemporaryDirectory(prefix="2026-fs-conc-") as tmp:
            root = Path(tmp)
            fs = RepoFS(root)
            await fs.write("counter.txt", "")

            await asyncio.gather(
                *[fs.append("counter.txt", f"line-{i}\n") for i in range(12)]
            )
            content = (root / "counter.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(content), 12)

    async def test_project_map_tracks_mutations_and_respects_prompt_budget(self) -> None:
        with tempfile.TemporaryDirectory(prefix="2026-pmap-") as tmp:
            root = Path(tmp)
            (root / "app.py").write_text('"""Main app entry."""\n\nclass App:\n    pass\n', encoding="utf-8")
            (root / "tests").mkdir()
            (root / "tests" / "test_app.py").write_text("def test_one(): pass\n", encoding="utf-8")

            fs = RepoFS(root)
            pmap = ProjectMap(root).rebuild()
            executor = FilesToolExecutor(fs=fs, project_map=pmap)

            self.assertIn("app.py", pmap.entries)
            self.assertIn("App", pmap.entries["app.py"].symbols)
            self.assertEqual(pmap.entries["tests/test_app.py"].purpose, "test file")
            self.assertTrue((root / "PROJECT_MAP.md").exists())

            with mock.patch.object(config, "FS_CONFIRM_DESTRUCTIVE", False):
                await executor.execute(action="write", path="notes.txt", content="hello")
                self.assertIn("notes.txt", pmap.entries)
                await executor.execute(action="move", path="notes.txt", dest="moved.txt")
                self.assertNotIn("notes.txt", pmap.entries)
                self.assertIn("moved.txt", pmap.entries)
                await executor.execute(action="delete", path="moved.txt")
                self.assertNotIn("moved.txt", pmap.entries)

            compact = pmap.render_compact_prompt_block(max_chars=180)
            self.assertLessEqual(len(compact), 180)
            composed = compose_instructions("", map_block=compact)
            self.assertIn(AGENT_INSTRUCTIONS, composed)

    async def test_python_edit_auto_restore_force_and_tool_notices(self) -> None:
        with tempfile.TemporaryDirectory(prefix="2026-selfmod-") as tmp:
            root = Path(tmp)
            (root / "tools").mkdir()
            tool_file = root / "tools" / "demo.py"
            tool_file.write_text('"""Demo tool."""\n\ndef run():\n    return 1\n', encoding="utf-8")
            (root / "tests").mkdir()
            (root / "tests" / "test_demo.py").write_text(
                "import unittest\nfrom tools.demo import run\n"
                "class T(unittest.TestCase):\n    def test_r(self): self.assertEqual(run(), 1)\n",
                encoding="utf-8",
            )

            fs = RepoFS(root)
            pmap = ProjectMap(root).rebuild()
            notices_file = root / "data" / "fs_notices.jsonl"
            executor = FilesToolExecutor(fs=fs, project_map=pmap)

            with (
                mock.patch.object(config, "FS_NOTICES_LOG", notices_file),
                mock.patch.object(config, "FS_CONFIRM_DESTRUCTIVE", False),
            ):
                # Deliberately broken syntax -> auto-reverts!
                bad_res = await executor.execute(
                    action="edit",
                    path="tools/demo.py",
                    old="return 1",
                    new="return (1 +",
                )
                self.assertIn("Reverted tools/demo.py automatically", bad_res)
                self.assertEqual(tool_file.read_text(encoding="utf-8"), '"""Demo tool."""\n\ndef run():\n    return 1\n')

                # Failing unit test -> auto-reverts!
                test_fail_res = await executor.execute(
                    action="edit",
                    path="tools/demo.py",
                    old="return 1",
                    new="return 999",
                )
                self.assertIn("Reverted tools/demo.py automatically", test_fail_res)
                self.assertEqual(tool_file.read_text(encoding="utf-8"), '"""Demo tool."""\n\ndef run():\n    return 1\n')

                # force=True keeps edit even when test fails
                forced = await executor.execute(
                    action="edit",
                    path="tools/demo.py",
                    old="return 1",
                    new="return 2",
                    force=True,
                )
                self.assertIn("force=true", forced)
                self.assertIn("Restart 2026", forced)
                self.assertIn("return 2", tool_file.read_text(encoding="utf-8"))
                self.assertTrue(pmap.entries["tools/demo.py"].modified_this_session)
                notices = pop_pending_fs_notices()
                self.assertEqual(len(notices), 1)
                self.assertEqual(notices[0]["path"], "tools/demo.py")

    async def test_confirmation_flow_true_and_false_and_plain_voice_output(self) -> None:
        with tempfile.TemporaryDirectory(prefix="2026-fs-conf-") as tmp:
            root = Path(tmp)
            fs = RepoFS(root)
            pmap = ProjectMap(root).rebuild()
            executor = FilesToolExecutor(fs=fs, project_map=pmap)
            await fs.write("big.txt", "Z" * 100)
            await fs.write("other.txt", "hi")

            with (
                mock.patch.object(config, "FS_CONFIRM_DESTRUCTIVE", True),
                mock.patch.object(config, "FS_CONFIRM_BYTES", 50),
            ):
                # Large overwrite requires confirmation
                ask_ow = await executor.execute(action="write", path="big.txt", content="NEW")
                self.assertIn("confirm=true", ask_ow.lower())
                self.assertEqual(len((root / "big.txt").read_text(encoding="utf-8")), 100)

                ok_ow = await executor.execute(
                    action="write", path="big.txt", content="NEW", confirm=True
                )
                self.assertIn("Wrote", ok_ow)

                # Delete requires confirmation
                ask_del = await executor.execute(action="delete", path="other.txt")
                self.assertIn("confirm=true", ask_del.lower())
                self.assertTrue((root / "other.txt").exists())

                ok_del = await executor.execute(
                    action="delete", path="other.txt", confirm=True
                )
                self.assertIn("Deleted", ok_del)
                self.assertFalse((root / "other.txt").exists())

            # When FS_CONFIRM_DESTRUCTIVE=False everything runs immediately
            await fs.write("a.txt", "one")
            await fs.write("b.txt", "two")
            with mock.patch.object(config, "FS_CONFIRM_DESTRUCTIVE", False):
                mv_out = await executor.execute(action="move", path="a.txt", dest="b.txt")
                self.assertIn("Moved", mv_out)
                self.assertEqual((root / "b.txt").read_text(encoding="utf-8"), "one")

            # Tool outputs have no markdown syntax
            for act_kwargs in (
                {"action": "list"},
                {"action": "tree"},
                {"action": "stat", "path": "b.txt"},
                {"action": "map"},
                {"action": "history"},
            ):
                out = await executor.execute(**act_kwargs)
                self.assertNotIn("```", out)
                self.assertNotIn("**", out)
                self.assertNotIn("| :---", out)
                self.assertLessEqual(len(out), 2400)

    async def test_files_tool_registered_and_probe_fs_behavior(self) -> None:
        agent = Agent2026()
        tool_names = [getattr(t.info, "name", None) for t in agent.tools]
        self.assertIn("files", tool_names)

        with tempfile.TemporaryDirectory(prefix="2026-probe-fs-") as tmp:
            root = Path(tmp)
            self.assertTrue(await probe_fs(root))

        with mock.patch.object(config, "FS_ENABLED", True):
            self.assertIn("fs", build_default_probes(HealingRuntime()))
        with mock.patch.object(config, "FS_ENABLED", False):
            self.assertNotIn("fs", build_default_probes(HealingRuntime()))


if __name__ == "__main__":
    unittest.main()

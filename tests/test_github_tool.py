"""Hermetic tests for the GitHub account & project-upload tool."""

from __future__ import annotations

import base64
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from assistant_2026.agent import Agent2026
from assistant_2026.instructions import AGENT_INSTRUCTIONS
from assistant_2026.tools.github import GitHubClient, GitHubConfig, GitHubError, github


class GitHubConfigTests(unittest.TestCase):
    def test_missing_or_placeholder_token_raises(self) -> None:
        with mock.patch.dict(os.environ, {"GITHUB_TOKEN": "", "GH_TOKEN": ""}, clear=False):
            with self.assertRaises(GitHubError):
                GitHubConfig.from_env()

        with mock.patch.dict(os.environ, {"GITHUB_TOKEN": "your_github_pat_here"}, clear=False):
            with self.assertRaises(GitHubError):
                GitHubConfig.from_env()

    def test_slug_resolution(self) -> None:
        cfg = GitHubConfig(token="tok", owner="alice", repo="proj")
        self.assertEqual(cfg.resolve_slug(), "alice/proj")
        self.assertEqual(cfg.resolve_slug("other"), "alice/other")
        self.assertEqual(cfg.resolve_slug("bob/custom"), "bob/custom")


class GitHubClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_me_repos_and_repo_create(self) -> None:
        client = GitHubClient(GitHubConfig(token="secret-pat", owner="alice", repo="2026"))

        async def fake_request(method, path, *, params=None, json_body=None):
            if (method, path) == ("GET", "/user"):
                return {
                    "login": "alice",
                    "name": "Alice",
                    "html_url": "https://github.com/alice",
                    "public_repos": 2,
                    "total_private_repos": 1,
                }
            if (method, path) == ("GET", "/user/repos"):
                return [
                    {
                        "full_name": "alice/2026",
                        "private": False,
                        "default_branch": "main",
                        "html_url": "https://github.com/alice/2026",
                    }
                ]
            if (method, path) == ("POST", "/user/repos"):
                return {
                    "full_name": f"alice/{json_body['name']}",
                    "html_url": f"https://github.com/alice/{json_body['name']}",
                }
            raise AssertionError(f"Unexpected call: {method} {path}")

        with mock.patch.object(client, "request", side_effect=fake_request):
            me_out = await client.execute(action="me")
            self.assertIn("alice", me_out)
            self.assertNotIn("secret-pat", me_out)

            repos_out = await client.execute(action="repos")
            self.assertIn("alice/2026", repos_out)

            created_out = await client.execute(action="repo_create", name="new-repo", private=True)
            self.assertIn("alice/new-repo", created_out)

    async def test_file_read_write_issue_and_delete_guard(self) -> None:
        client = GitHubClient(GitHubConfig(token="secret-pat", owner="alice", repo="2026"))

        async def fake_request(method, path, *, params=None, json_body=None):
            if (method, path) == ("GET", "/repos/alice/2026"):
                return {"default_branch": "main"}
            if (method, path) == ("GET", "/repos/alice/2026/contents/README.md"):
                return {
                    "path": "README.md",
                    "sha": "abc123",
                    "encoding": "base64",
                    "content": base64.b64encode(b"# Hello 2026\n").decode("ascii"),
                }
            if (method, path) == ("GET", "/repos/alice/2026/contents/notes.txt"):
                raise GitHubError("Not Found", status=404)
            if (method, path) == ("PUT", "/repos/alice/2026/contents/notes.txt"):
                return {"commit": {"sha": "deadbeef1234"}}
            if (method, path) == ("POST", "/repos/alice/2026/issues"):
                return {"number": 7, "html_url": "https://github.com/alice/2026/issues/7"}
            raise AssertionError(f"Unexpected call: {method} {path}")

        with mock.patch.object(client, "request", side_effect=fake_request):
            read_out = await client.execute(action="file_read", path="README.md")
            self.assertIn("# Hello 2026", read_out)

            write_out = await client.execute(
                action="file_write", path="notes.txt", content="hi", message="add note"
            )
            self.assertIn("deadbeef", write_out)

            issue_out = await client.execute(
                action="issue_create", title="Test issue", body="Details"
            )
            self.assertIn("#7", issue_out)

            with self.assertRaises(GitHubError):
                await client.execute(action="repo_delete", confirm="wrong/repo")

    async def test_push_project_excludes_env_secrets_and_pushes_to_remote(self) -> None:
        with tempfile.TemporaryDirectory(prefix="2026-gh-push-") as tmp:
            base = Path(tmp)
            bare_remote = base / "remote.git"
            subprocess.run(["git", "init", "--bare", str(bare_remote)], check=True, capture_output=True)

            proj = base / "proj"
            proj.mkdir()
            (proj / "app.py").write_text("print('ok')\n", encoding="utf-8")
            # Intentionally create .env & .env.local WITHOUT .gitignore to verify tool guard
            (proj / ".env").write_text("SECRET=1\n", encoding="utf-8")
            (proj / ".env.local").write_text("GITHUB_TOKEN=secret\n", encoding="utf-8")

            client = GitHubClient(GitHubConfig(token="pat-secret", owner="alice", repo="proj"))

            async def fake_request(method, path, *, params=None, json_body=None):
                if (method, path) == ("GET", "/user"):
                    return {"login": "alice", "email": "alice@example.com"}
                if (method, path) == ("GET", "/repos/alice/proj"):
                    return {
                        "full_name": "alice/proj",
                        "default_branch": "main",
                        "html_url": "https://github.com/alice/proj",
                    }
                raise AssertionError(f"Unexpected API call: {method} {path}")

            orig_run_git = client._run_git

            async def local_remote_git(args, *, cwd, env=None):
                # Redirect origin URL to local bare repo while keeping the full push flow intact
                if args[:3] == ["remote", "add", "origin"] or args[:3] == ["remote", "set-url", "origin"]:
                    args = [*args[:3], str(bare_remote)]
                return await orig_run_git(args, cwd=cwd, env=env)

            with (
                mock.patch.object(client, "request", side_effect=fake_request),
                mock.patch.object(client, "_run_git", side_effect=local_remote_git),
            ):
                out = await client.push_project(repo="alice/proj", branch="main", project_dir=proj)

            self.assertIn("Pushed alice/proj", out)
            self.assertNotIn("pat-secret", out)

            # Verify bare remote has app.py and does NOT have .env or .env.local
            tree = subprocess.check_output(
                ["git", "--git-dir", str(bare_remote), "ls-tree", "-r", "--name-only", "main"],
                text=True,
            ).splitlines()
            self.assertIn("app.py", tree)
            self.assertNotIn(".env", tree)
            self.assertNotIn(".env.local", tree)

    async def test_agent_registers_github_and_instructions(self) -> None:
        agent = Agent2026()
        tool_names = [getattr(t.info, "name", None) for t in agent.tools]
        self.assertIn("github", tool_names)
        self.assertIn("consult_nvidia", tool_names)
        self.assertIn("push_project", AGENT_INSTRUCTIONS)
        self.assertIn("GitHub", AGENT_INSTRUCTIONS)

        with mock.patch(
            "assistant_2026.tools.github.GitHubClient.execute",
            new=mock.AsyncMock(return_value="GitHub user: alice"),
        ):
            res = await github(action="me")
        self.assertEqual(res, "GitHub user: alice")


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


class PatchError(RuntimeError):
    pass


def _run_git_apply(tvm_source: Path, patch: Path, *options: str) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory(prefix="tilelang-tvm-patch-git-") as git_dir:
        # Avoid stale textual submodule gitlinks in sdists redirecting Git repository discovery.
        env = os.environ.copy()
        env["GIT_DIR"] = git_dir
        env["GIT_WORK_TREE"] = str(tvm_source)
        return subprocess.run(
            ["git", "apply", "--no-index", *options, str(patch)],
            cwd=tvm_source,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )


def _source_file(tvm_source: Path, relative_path: str) -> Path:
    path = (tvm_source / relative_path).resolve()
    try:
        path.relative_to(tvm_source)
    except ValueError as err:
        raise PatchError(f"Patched file escapes the TVM source directory: {relative_path}") from err
    if not path.is_file():
        raise PatchError(f"Patched file does not exist: {path}")
    return path


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _patch_state(tvm_source: Path, entry: dict) -> str:
    states = set()
    for file_entry in entry["files"]:
        relative_path = file_entry["path"]
        path = _source_file(tvm_source, relative_path)
        actual = _digest(path)
        if actual == file_entry["before_sha256"]:
            states.add("unapplied")
        elif actual == file_entry["after_sha256"]:
            states.add("applied")
        elif entry.get("migration_path") and actual == file_entry.get("legacy_sha256"):
            states.add("legacy")
        else:
            raise PatchError(f"Unexpected content in {path}: sha256={actual}")
    if len(states) != 1:
        raise PatchError(f"{entry['id']} is partially applied: {sorted(states)}")
    return states.pop()


def _verify_commits(tvm_source: Path, commits: dict[str, str]) -> None:
    for relative_path, expected in commits.items():
        repo = (tvm_source / relative_path).resolve()
        if not (repo / ".git").exists():
            continue
        top_level = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--show-toplevel"],
            text=True,
            capture_output=True,
            check=False,
        )
        if top_level.returncode != 0 or Path(top_level.stdout.strip()).resolve() != repo:
            continue
        result = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            text=True,
            capture_output=True,
            check=False,
        )
        if result.returncode != 0:
            raise PatchError(f"Unable to resolve the commit for {repo}:\n{result.stderr.strip()}")
        actual = result.stdout.strip()
        if actual != expected:
            raise PatchError(f"Unexpected commit for {repo}: expected {expected}, found {actual}")


def _load_manifest(manifest: Path) -> tuple[dict[str, str], list[dict[str, str]]]:
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        raise PatchError(f"Unable to read {manifest}: {err}") from err
    if data.get("schema_version") != 1:
        raise PatchError(f"Unsupported patch manifest schema in {manifest}")
    commits = data.get("commits", {})
    patches = data.get("patches", [])
    if not isinstance(commits, dict) or not isinstance(patches, list) or not patches:
        raise PatchError(f"Invalid patch manifest content in {manifest}")
    for entry in patches:
        if not isinstance(entry, dict) or not entry.get("id") or not entry.get("path") or not entry.get("files"):
            raise PatchError(f"Invalid patch entry in {manifest}: {entry!r}")
        for file_entry in entry["files"]:
            if not file_entry.get("path") or not file_entry.get("before_sha256") or not file_entry.get("after_sha256"):
                raise PatchError(f"Invalid patched-file entry in {manifest}: {file_entry!r}")
    return commits, patches


def _resolve_patch(manifest: Path, relative_path: str) -> Path:
    root = manifest.parent.resolve()
    patch = (root / relative_path).resolve()
    try:
        patch.relative_to(root)
    except ValueError as err:
        raise PatchError(f"Patch path escapes the manifest directory: {relative_path}") from err
    if not patch.is_file():
        raise PatchError(f"Patch file does not exist: {patch}")
    return patch


def apply_patches(tvm_source: Path, manifest: Path) -> None:
    tvm_source = tvm_source.resolve()
    if not tvm_source.is_dir():
        raise PatchError(f"TVM source directory does not exist: {tvm_source}")
    commits, entries = _load_manifest(manifest)
    _verify_commits(tvm_source, commits)

    states = []
    for entry in entries:
        state = _patch_state(tvm_source, entry)
        path = entry["migration_path"] if state == "legacy" else entry["path"]
        states.append((entry, _resolve_patch(manifest, path), state))

    for entry, patch, state in states:
        if state != "applied":
            preflight = _run_git_apply(tvm_source, patch, "--check")
            if preflight.returncode != 0:
                raise PatchError(f"Preflight failed for {entry['id']}:\n{preflight.stderr.strip()}")

    for entry, patch, state in states:
        if state == "applied":
            print(f"Already applied: {entry['id']}")
            continue
        result = _run_git_apply(tvm_source, patch)
        if result.returncode != 0:
            raise PatchError(f"Failed to apply {entry['id']}:\n{result.stderr.strip()}")
        if _patch_state(tvm_source, entry) != "applied":
            raise PatchError(f"Post-apply hash verification failed for {entry['id']}")
        print(f"Applied: {entry['id']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply audited patches to a TVM source tree")
    parser.add_argument("--tvm-source", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    try:
        apply_patches(args.tvm_source, args.manifest)
    except (PatchError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

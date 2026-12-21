from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

HELPER = Path(__file__).resolve().parents[2] / "cmake" / "apply_tvm_patches.py"


def _write_file(root: Path, relative_path: str, content: str) -> None:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _file_entry(relative_path: str, before: str, after: str) -> dict[str, str]:
    return {
        "path": relative_path,
        "before_sha256": hashlib.sha256(before.encode()).hexdigest(),
        "after_sha256": hashlib.sha256(after.encode()).hexdigest(),
    }


def _entry(patch: str, files: list[dict[str, str]]) -> dict:
    return {"id": patch, "path": patch, "files": files}


def _make_patch(root: Path, name: str, changes: list[tuple[str, str, str]]) -> str:
    sections = []
    for relative_path, before, after in changes:
        sections.append(
            "\n".join(
                [
                    f"diff --git a/{relative_path} b/{relative_path}",
                    f"--- a/{relative_path}",
                    f"+++ b/{relative_path}",
                    "@@ -1 +1 @@",
                    f"-{before}",
                    f"+{after}",
                ]
            )
        )
    _write_file(root, name, "\n".join(sections) + "\n")
    return name


def _write_manifest(root: Path, patch_entries: list[dict]) -> Path:
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "commits": {},
                "patches": patch_entries,
            }
        ),
        encoding="utf-8",
    )
    return manifest


def _run_helper(source: Path, manifest: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(HELPER), "--tvm-source", str(source), "--manifest", str(manifest)],
        text=True,
        capture_output=True,
        check=False,
    )


def test_apply_is_idempotent_without_git(tmp_path: Path):
    source = tmp_path / "source"
    _write_file(source, "sample.txt", "before\n")
    patch = _make_patch(tmp_path, "change.patch", [("sample.txt", "before", "after")])
    manifest = _write_manifest(tmp_path, [_entry(patch, [_file_entry("sample.txt", "before\n", "after\n")])])

    first = _run_helper(source, manifest)
    assert first.returncode == 0, first.stderr
    assert (source / "sample.txt").read_text(encoding="utf-8") == "after\n"
    assert "Applied: change.patch" in first.stdout

    second = _run_helper(source, manifest)
    assert second.returncode == 0, second.stderr
    assert "Already applied: change.patch" in second.stdout
    assert (source / "sample.txt").read_text(encoding="utf-8") == "after\n"


def test_migrate_only_exact_legacy_content(tmp_path: Path):
    source = tmp_path / "source"
    patch = _make_patch(tmp_path, "change.patch", [("sample.txt", "before", "after")])
    migration = _make_patch(tmp_path, "upgrade.patch", [("sample.txt", "legacy", "after")])
    file_entry = _file_entry("sample.txt", "before\n", "after\n")
    file_entry["legacy_sha256"] = hashlib.sha256(b"legacy\n").hexdigest()
    entry = _entry(patch, [file_entry])
    entry["migration_path"] = migration
    manifest = _write_manifest(tmp_path, [entry])

    _write_file(source, "sample.txt", "legacy\nlocal edit\n")
    assert _run_helper(source, manifest).returncode != 0
    assert (source / "sample.txt").read_text(encoding="utf-8") == "legacy\nlocal edit\n"

    for initial in ("legacy\n", "before\n", "after\n"):
        _write_file(source, "sample.txt", initial)
        result = _run_helper(source, manifest)
        assert result.returncode == 0, result.stderr
        assert (source / "sample.txt").read_text(encoding="utf-8") == "after\n"


def test_additive_patch_is_not_reapplied(tmp_path: Path):
    source = tmp_path / "source"
    _write_file(source, "sample.txt", "before\ncontext\n")
    _write_file(
        tmp_path,
        "additive.patch",
        """diff --git a/sample.txt b/sample.txt
--- a/sample.txt
+++ b/sample.txt
@@ -1,2 +1,3 @@
 before
+added
 context
""",
    )
    manifest = _write_manifest(
        tmp_path,
        [_entry("additive.patch", [_file_entry("sample.txt", "before\ncontext\n", "before\nadded\ncontext\n")])],
    )

    first = _run_helper(source, manifest)
    assert first.returncode == 0, first.stderr
    second = _run_helper(source, manifest)
    assert second.returncode == 0, second.stderr

    assert "Already applied: additive.patch" in second.stdout
    assert (source / "sample.txt").read_text(encoding="utf-8") == "before\nadded\ncontext\n"


def test_preflight_failure_does_not_apply_earlier_patch(tmp_path: Path):
    source = tmp_path / "source"
    _write_file(source, "first.txt", "before\n")
    _write_file(source, "second.txt", "unexpected\n")
    first_patch = _make_patch(tmp_path, "first.patch", [("first.txt", "before", "after")])
    second_patch = _make_patch(tmp_path, "second.patch", [("second.txt", "before", "after")])
    manifest = _write_manifest(
        tmp_path,
        [
            _entry(first_patch, [_file_entry("first.txt", "before\n", "after\n")]),
            _entry(second_patch, [_file_entry("second.txt", "before\n", "after\n")]),
        ],
    )

    result = _run_helper(source, manifest)

    assert result.returncode != 0
    assert (source / "first.txt").read_text(encoding="utf-8") == "before\n"
    assert (source / "second.txt").read_text(encoding="utf-8") == "unexpected\n"


def test_partial_application_is_rejected(tmp_path: Path):
    source = tmp_path / "source"
    _write_file(source, "first.txt", "after\n")
    _write_file(source, "second.txt", "before\n")
    patch = _make_patch(
        tmp_path,
        "combined.patch",
        [("first.txt", "before", "after"), ("second.txt", "before", "after")],
    )
    manifest = _write_manifest(
        tmp_path,
        [
            _entry(
                patch,
                [
                    _file_entry("first.txt", "before\n", "after\n"),
                    _file_entry("second.txt", "before\n", "after\n"),
                ],
            )
        ],
    )

    result = _run_helper(source, manifest)

    assert result.returncode != 0
    assert "partially applied" in result.stderr
    assert (source / "first.txt").read_text(encoding="utf-8") == "after\n"
    assert (source / "second.txt").read_text(encoding="utf-8") == "before\n"


def test_gitlink_file_without_metadata_is_not_a_repository(tmp_path: Path):
    source = tmp_path / "source"
    _write_file(source, ".git", "gitdir: /nonexistent\n")
    _write_file(source, "sample.txt", "before\n")
    patch = _make_patch(tmp_path, "change.patch", [("sample.txt", "before", "after")])
    manifest = _write_manifest(tmp_path, [_entry(patch, [_file_entry("sample.txt", "before\n", "after\n")])])
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["commits"] = {".": "deadbeef"}
    manifest.write_text(json.dumps(data), encoding="utf-8")

    result = _run_helper(source, manifest)

    assert result.returncode == 0, result.stderr
    assert (source / "sample.txt").read_text(encoding="utf-8") == "after\n"
    assert (source / ".git").read_text(encoding="utf-8") == "gitdir: /nonexistent\n"


def test_unexpected_source_is_not_overwritten(tmp_path: Path):
    source = tmp_path / "source"
    _write_file(source, "sample.txt", "custom\n")
    patch = _make_patch(tmp_path, "change.patch", [("sample.txt", "before", "after")])
    manifest = _write_manifest(tmp_path, [_entry(patch, [_file_entry("sample.txt", "before\n", "after\n")])])

    result = _run_helper(source, manifest)

    assert result.returncode != 0
    assert (source / "sample.txt").read_text(encoding="utf-8") == "custom\n"

#!/usr/bin/env python3
"""GALENOS Phase 2 Shared Tamper-Binding, Fail-Closed Guards, and P7 Masking Helpers (v1.1).

Addresses static audit findings D8 (manifest + lib SHA binding, input SHA logging, strict holdout_label),
D9 (consistent P7 <10 masking without algebraic back-calculation), and A6 (explicit GateViolation instead of assert).
"""
from __future__ import annotations

import hashlib
import pathlib
import sys
from typing import Any, Dict, List, Sequence

ROOT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR / "lib"))
import galenos_3track_gates as gates  # noqa: E402


def require_true(cond: bool, msg: str) -> None:
    """Fail-closed invariant check that cannot be stripped by `python -O` / PYTHONOPTIMIZE (closes A6)."""
    if not cond:
        raise gates.GateViolation(msg)


def sha256_file(p: pathlib.Path) -> str:
    require_true(p.exists() and p.is_file(), f"M4 BLOCK: required file missing for SHA-256: {p}")
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_dir_files(d: pathlib.Path, rel_paths: Sequence[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for rel in sorted(rel_paths):
        out[rel] = sha256_file(d / rel)
    return out


def collect_required_code_hashes(root_dir: pathlib.Path, rel_paths: Sequence[str]) -> Dict[str, str]:
    """Hash every required code file; fail-closed if ANY file is missing (closes D8)."""
    out: Dict[str, str] = {}
    for rel in sorted(rel_paths):
        out[rel] = sha256_file(root_dir / rel)
    return out


def verify_sealed_manifest(
    root_dir: pathlib.Path,
    expected_manifest_sha256: str | None,
    required_rel_paths: Sequence[str],
) -> Dict[str, str]:
    """Verify SHA256SUMS_PRE_SEAL.txt SHA-256 AND every required script/lib/spec SHA-256 at runtime (closes D8)."""
    require_true(
        bool(expected_manifest_sha256) and len(str(expected_manifest_sha256).strip()) == 64,
        "M4 BLOCK: sealed_single_shot requires 64-hex --expected-manifest-sha256 matching SNAPSHOT",
    )
    manifest_p = root_dir / "SHA256SUMS_PRE_SEAL.txt"
    actual_manifest_sha = sha256_file(manifest_p)
    require_true(
        actual_manifest_sha == expected_manifest_sha256.strip().lower(),
        f"M4 BLOCK: manifest SHA mismatch actual={actual_manifest_sha} expected={expected_manifest_sha256}",
    )
    manifest_map: Dict[str, str] = {}
    for line in manifest_p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        require_true(len(parts) == 2, f"M4 BLOCK: malformed SHA256SUMS line: {line}")
        manifest_map[parts[1].strip()] = parts[0].strip().lower()

    verified: Dict[str, str] = {"SHA256SUMS_PRE_SEAL.txt": actual_manifest_sha}
    for rel in sorted(required_rel_paths):
        require_true(rel in manifest_map, f"M4 BLOCK: required code file {rel} missing from SHA256SUMS_PRE_SEAL.txt")
        actual = sha256_file(root_dir / rel)
        require_true(
            actual == manifest_map[rel],
            f"M4 BLOCK: runtime tamper mismatch on {rel}: actual={actual} expected={manifest_map[rel]}",
        )
        verified[rel] = actual
    return verified


def require_valid_holdout_label(mode: str, holdout_label: str) -> str:
    lbl = (holdout_label or "").strip()
    if mode == "sealed_single_shot":
        forbidden = {"", "DEV_DRY_RUN", "DEV_EXT_SHIFT_DRY_RUN", "DRY_RUN", "TEST"}
        require_true(
            lbl.upper() not in forbidden and len(lbl) >= 4,
            f"M4 BLOCK: sealed_single_shot requires explicit non-default --holdout-label (got {lbl!r})",
        )
    return lbl


def mask_p7(n: int) -> Any:
    iv = int(n)
    return "<10" if 0 < iv < 10 else iv


def is_masked(v: Any) -> bool:
    return v == "<10"

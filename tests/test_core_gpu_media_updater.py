"""Unit tests for GPU arbitration, fatal CUDA detection, media hashing, and self-updater."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

import bootstrap
from core.errors import FatalCudaError, is_fatal_cuda_error
from core.gpu import GpuCoordinator
from core.media import compute_media_fingerprint
from core.paths import WorkspacePaths
from core.updater import (
    PENDING_UPDATE_FILE,
    RELEASE_INDEX_NAME,
    RELEASE_INDEX_SCHEMA,
    RELEASE_MANIFEST_SCHEMA,
    UPDATE_MANIFEST_NAME,
    parse_strict_semver,
    validate_safe_relpath,
    verify_staged_manifest,
)


def test_fatal_cuda_error_catches_ggml_and_llama_native_failures() -> None:
    assert is_fatal_cuda_error(FatalCudaError("no gpu"))
    assert is_fatal_cuda_error(RuntimeError("Whisper encoder CUDA graph compute failed (status=-2)"))
    assert is_fatal_cuda_error(RuntimeError("llama_process(step) failed at pos=128 (rc=1)"))
    assert is_fatal_cuda_error(RuntimeError("llama_get_logits_ith(-1) returned NULL"))
    assert is_fatal_cuda_error(RuntimeError("CUDA out of memory creating llama_context"))
    assert not is_fatal_cuda_error(ValueError("ordinary json parse error"))


def test_gpu_coordinator_evicts_previous_owner_on_stage_switch() -> None:
    gpu = GpuCoordinator()
    evicted: list[str] = []
    gpu.register_evict_hook("asr", lambda: evicted.append("asr") or True)
    gpu.register_evict_hook("llm", lambda: evicted.append("llm") or True)

    with gpu.lease("asr"):
        assert gpu.status_snapshot()["owner"] == "asr"
        assert evicted == ["llm"]

    evicted.clear()
    with gpu.lease("llm"):
        with gpu.lease("llm"):
            snap = gpu.status_snapshot()
            assert snap["owner"] == "llm"
            assert snap["active_leases"] == 2
    assert evicted == ["asr"]


def test_media_fingerprint_distinguishes_different_file_sizes(tmp_path: Path) -> None:
    block = b"A" * (5 * 1024 * 1024)
    f1 = tmp_path / "v1.mp4"
    f2 = tmp_path / "v2.mp4"
    f1.write_bytes(block + b"X" * 1024 + block)
    f2.write_bytes(block + b"X" * 4096 + block)
    assert compute_media_fingerprint(f1) != compute_media_fingerprint(f2)


def test_semver_and_update_path_safety() -> None:
    assert parse_strict_semver("v1.2.3") == (1, 2, 3)
    assert parse_strict_semver("1.2.3-rc1") is None
    assert validate_safe_relpath("src/web/app.py") == "src/web/app.py"
    for bad in ("../outside.py", "config/config.json", "models/x.gguf", "CON.txt", "C:/abs.py"):
        with pytest.raises(ValueError):
            validate_safe_relpath(bad)


def test_bootstrap_dependency_fingerprint_ignores_project_version_bump(tmp_path: Path) -> None:
    def _write_pair(root: Path, ver: str) -> None:
        root.mkdir(parents=True, exist_ok=True)
        (root / "pyproject.toml").write_text(
            f'[project]\nname = "jav-sub"\nversion = "{ver}"\ndependencies = ["httpx"]\n',
            encoding="utf-8",
        )
        (root / "uv.lock").write_text(
            f'version = 1\n\n[[package]]\nname = "jav-sub"\nversion = "{ver}"\nsource = {{ virtual = "." }}\n'
            '[[package]]\nname = "httpx"\nversion = "0.28.0"\n',
            encoding="utf-8",
        )

    r1 = tmp_path / "v1"
    r2 = tmp_path / "v2"
    _write_pair(r1, "1.0.2")
    _write_pair(r2, "1.1.0")
    assert bootstrap.compute_dependency_fingerprint(r1) == bootstrap.compute_dependency_fingerprint(r2)


def test_staged_update_manifest_reverification_and_overlay(tmp_path: Path) -> None:
    install_root = WorkspacePaths(tmp_path / "install").root
    install_root.mkdir(parents=True)
    (install_root / "jav-sub.exe").write_bytes(b"old-exe")
    (install_root / "launcher.py").write_text("# old\n", encoding="utf-8")
    (install_root / "src" / "obsolete").mkdir(parents=True)
    (install_root / "src" / "obsolete" / "dead.py").write_text("x = 1\n", encoding="utf-8")
    (install_root / "config").mkdir()
    (install_root / "config" / "config.json").write_text('{"API_KEY":"keep-me"}', encoding="utf-8")

    payload_files: dict[str, bytes] = {
        "jav-sub.exe": b"new-exe-v110",
        "launcher.py": b"# new launcher\n",
        "pyproject.toml": b'[project]\nname = "jav-sub"\nversion = "1.1.0"\n',
        "uv.lock": b"version = 1\n",
        "src/core/paths.py": b"# paths\n",
    }
    index_bytes = json.dumps(
        {"schema": RELEASE_INDEX_SCHEMA, "files": sorted([*payload_files.keys(), RELEASE_INDEX_NAME])},
        indent=2,
    ).encode("utf-8")
    payload_files[RELEASE_INDEX_NAME] = index_bytes

    updates_dir = install_root / "tmp" / "updates"
    staged_dir = updates_dir / "staged"
    for rel, raw in payload_files.items():
        dst = staged_dir / Path(*rel.split("/"))
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(raw)

    manifest = {
        "schema": RELEASE_MANIFEST_SCHEMA,
        "git": {"commit": "abcdef123456", "dirty": False},
        "dist_root": "jav-sub",
        "files": [
            {
                "path": rel,
                "root": "dist",
                "category": "payload",
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
            for rel, raw in sorted(payload_files.items())
        ],
    }
    verified_list = verify_staged_manifest(staged_dir, manifest)
    assert "launcher.py" in verified_list

    man_bytes = json.dumps(manifest).encode("utf-8")
    (updates_dir / UPDATE_MANIFEST_NAME).write_bytes(man_bytes)
    (updates_dir / PENDING_UPDATE_FILE).write_text(
        json.dumps(
            {
                "schema": "pending_update_v2",
                "version": "1.1.0",
                "staged_dir": "staged",
                "manifest_file": UPDATE_MANIFEST_NAME,
                "manifest_sha256": hashlib.sha256(man_bytes).hexdigest(),
                "files": verified_list,
            }
        ),
        encoding="utf-8",
    )

    outcome = bootstrap.apply_pending_update_if_present(install_root)
    assert outcome == "applied"
    assert (install_root / "jav-sub.exe").read_bytes() == b"new-exe-v110"
    assert not (install_root / "src" / "obsolete" / "dead.py").exists()
    assert (install_root / "config" / "config.json").read_text(encoding="utf-8") == '{"API_KEY":"keep-me"}'
    assert any(install_root.glob("jav-sub.exe.old*"))
    bootstrap.cleanup_old_exe_backups(install_root)
    assert not any(install_root.glob("jav-sub.exe.old*"))


def test_bootstrap_help_succeeds_under_cp1252_stdout(monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import sys

    raw = io.BytesIO()
    cp1252_stream = io.TextIOWrapper(raw, encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", cp1252_stream)
    with pytest.raises(SystemExit) as exc_info:
        bootstrap.main(["--help"])
    assert exc_info.value.code == 0
    cp1252_stream.flush()
    assert "jav-sub" in raw.getvalue().decode("utf-8")


def test_asr_model_updater_paired_manifest_opt_in_dismiss_and_hf_precedence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import time

    import httpx

    from asr.cache import compute_asr_signature
    from asr.moss_spec import DEFAULT_ASR_MMPROJ_FILE, DEFAULT_ASR_MODEL_FILE, DEFAULT_ASR_MODEL_REPO
    from core import model_updater as mu_mod
    from core.hub import repo_dir_slug
    from core.settings import SettingsManager

    old_m = b"old-moss-decoder-bytes-v1"
    old_p = b"old-moss-mmproj-bytes-v1"
    bun_m = b"bundled-moss-decoder-bytes-v2"
    bun_p = b"bundled-moss-mmproj-bytes-v2"
    hf_m = b"hf-newer-moss-decoder-bytes-v3"
    # Note: hf_latest keeps bundled mmproj unchanged to verify single-file download & reuse!
    hf_p = bun_p

    sha = lambda b: hashlib.sha256(b).hexdigest()
    rev_bun = "a" * 40
    rev_hf = "b" * 40
    rev_bad = "c" * 40
    bad_m = b"incompatible-moss-decoder-v4"

    state_box: dict[str, object] = {"remote_rev": rev_hf, "remote_m": hf_m, "remote_p": hf_p, "downloads": []}

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == f"/api/models/{DEFAULT_ASR_MODEL_REPO}":
            rm = state_box["remote_m"]
            rp = state_box["remote_p"]
            assert isinstance(rm, bytes) and isinstance(rp, bytes)
            return httpx.Response(
                200,
                json={
                    "sha": state_box["remote_rev"],
                    "siblings": [
                        {"rfilename": DEFAULT_ASR_MODEL_FILE, "size": len(rm), "lfs": {"oid": sha(rm), "size": len(rm)}},
                        {"rfilename": DEFAULT_ASR_MMPROJ_FILE, "size": len(rp), "lfs": {"oid": sha(rp), "size": len(rp)}},
                    ],
                },
            )
        file_map = {
            f"/{DEFAULT_ASR_MODEL_REPO}/resolve/{rev_bun}/{DEFAULT_ASR_MODEL_FILE}": bun_m,
            f"/{DEFAULT_ASR_MODEL_REPO}/resolve/{rev_bun}/{DEFAULT_ASR_MMPROJ_FILE}": bun_p,
            f"/{DEFAULT_ASR_MODEL_REPO}/resolve/{rev_hf}/{DEFAULT_ASR_MODEL_FILE}": hf_m,
            f"/{DEFAULT_ASR_MODEL_REPO}/resolve/{rev_hf}/{DEFAULT_ASR_MMPROJ_FILE}": hf_p,
            f"/{DEFAULT_ASR_MODEL_REPO}/resolve/{rev_bad}/{DEFAULT_ASR_MODEL_FILE}": bad_m,
            f"/{DEFAULT_ASR_MODEL_REPO}/resolve/{rev_bad}/{DEFAULT_ASR_MMPROJ_FILE}": hf_p,
        }
        body = file_map.get(path)
        if body is None:
            return httpx.Response(404)
        downloads = state_box["downloads"]
        assert isinstance(downloads, list)
        downloads.append(path)
        return httpx.Response(200, content=body)

    transport = httpx.MockTransport(_mock_handler)
    monkeypatch.setattr(
        mu_mod,
        "build_sync_http_client",
        lambda *_a, **_kw: httpx.Client(transport=transport, follow_redirects=True),
    )

    bundled_spec = mu_mod.AsrModelTargetSpec(
        repo=DEFAULT_ASR_MODEL_REPO,
        revision=rev_bun,
        model_file=DEFAULT_ASR_MODEL_FILE,
        mmproj_file=DEFAULT_ASR_MMPROJ_FILE,
        model_sha256=sha(bun_m),
        mmproj_sha256=sha(bun_p),
        model_bytes=len(bun_m),
        mmproj_bytes=len(bun_p),
        source="bundled",
    )
    monkeypatch.setattr(mu_mod, "get_bundled_asr_spec", lambda: bundled_spec)
    monkeypatch.setattr(mu_mod, "ensure_llama_runtime", lambda *_a, **_kw: tmp_path / "rt")

    ws = WorkspacePaths(tmp_path / "model_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    settings.save({"HF_ENDPOINT": "https://hf.mock.local"})

    trial_calls: list[tuple[str, str]] = []
    evict_calls: list[int] = []
    fail_trial = {"enabled": False, "cancel_mgr": None}

    def _fake_trial(_rt: Path, m_p: Path, p_p: Path) -> None:
        trial_calls.append((m_p.name, p_p.name))
        if fail_trial["cancel_mgr"] is not None:
            fail_trial["cancel_mgr"].cancel_update()
            return
        if fail_trial["enabled"]:
            raise RuntimeError("incompatible GGUF dim")

    def _fake_evict() -> bool:
        evict_calls.append(1)
        return True

    # 0. When no local model exists yet, check_hf_latest result must survive a subsequent status(refresh=True).
    empty_mgr = mu_mod.AsrModelUpdateManager(
        ws, settings, evict_asr_worker=_fake_evict, trial_loader=_fake_trial
    )
    st_empty_check = empty_mgr.check_hf_latest()
    assert st_empty_check["can_update"] is True
    st_empty_refresh = empty_mgr.status(refresh=True, allow_compute_hash=True)
    assert st_empty_refresh["can_update"] is True and st_empty_refresh["target_revision"] == rev_hf

    # Malformed non-hex40 commit sha from an untrusted mirror must be rejected.
    state_box["remote_rev"] = "../../escape"
    st_bad_rev = empty_mgr.check_hf_latest()
    assert st_bad_rev["state"] == "error"
    state_box["remote_rev"] = rev_hf

    # 1. Seed legacy direct-dir old weights -> ready=True (old model still usable), update available.
    legacy_dir = ws.models_dir / repo_dir_slug(DEFAULT_ASR_MODEL_REPO)
    legacy_dir.mkdir(parents=True, exist_ok=True)
    (legacy_dir / DEFAULT_ASR_MODEL_FILE).write_bytes(old_m)
    (legacy_dir / DEFAULT_ASR_MMPROJ_FILE).write_bytes(old_p)

    mgr = mu_mod.AsrModelUpdateManager(
        ws, settings, evict_asr_worker=_fake_evict, trial_loader=_fake_trial
    )
    st1 = mgr.status(refresh=True, allow_compute_hash=True)
    assert st1["ready"] is True
    assert st1["update_available"] is True
    assert st1["show_sidebar_notice"] is True
    assert st1["changed_files"] == ["model", "mmproj"]

    old_pair = mu_mod.inspect_local_asr_pair(ws, settings.current())
    assert old_pair is not None
    old_sig = compute_asr_signature(
        settings.current(), model_sha256=old_pair.model_sha256, mmproj_sha256=old_pair.mmproj_sha256
    )

    # Dismissing hides sidebar notice for this exact hash pair.
    st_dis = mgr.dismiss_current_update()
    assert st_dis["dismissed"] is True
    assert st_dis["show_sidebar_notice"] is False

    # 2. Updating to bundled pair switches manifest atomically over legacy direct-dir files.
    mgr.start_update()
    deadline = time.monotonic() + 5.0
    while mgr.is_updating() and time.monotonic() < deadline:
        time.sleep(0.05)
    st2 = mgr.status()
    assert st2["state"] == "up_to_date", st2["message"]
    assert st2["active_matches_bundled"] is True
    assert trial_calls == []  # Bundled verified pair skips redundant GPU trial-load.

    bun_pair = mu_mod.inspect_local_asr_pair(ws, settings.current())
    assert bun_pair is not None
    assert bun_pair.model_sha256 == sha(bun_m)
    assert bun_pair.mmproj_sha256 == sha(bun_p)
    bun_sig = compute_asr_signature(
        settings.current(), model_sha256=bun_pair.model_sha256, mmproj_sha256=bun_pair.mmproj_sha256
    )
    assert bun_sig != old_sig

    # 3. Manual "Check HF Latest" finds single-file change (model only), downloads ONLY model,
    #    runs trial-load, persists hf_manual, and does NOT prompt to downgrade back to bundled on restart.
    downloads = state_box["downloads"]
    assert isinstance(downloads, list)
    downloads.clear()
    st_hf = mgr.check_hf_latest()
    assert st_hf["update_available"] is True
    assert st_hf["changed_files"] == ["model"]
    assert st_hf["download_bytes"] == len(hf_m)

    mgr.start_update()
    deadline = time.monotonic() + 5.0
    while mgr.is_updating() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert len(downloads) == 1
    assert downloads[0].endswith(DEFAULT_ASR_MODEL_FILE)
    assert len(trial_calls) == 1
    assert len(evict_calls) == 1  # Idle resident ASR worker must be evicted before GPU trial-load.

    # Simulate app restart: fresh manager must stay up_to_date without prompting to switch back to bundled A.
    mgr_restarted = mu_mod.AsrModelUpdateManager(
        ws, settings, evict_asr_worker=_fake_evict, trial_loader=_fake_trial
    )
    st_restart = mgr_restarted.status(refresh=True, allow_compute_hash=True)
    assert st_restart["ready"] is True
    assert st_restart["update_available"] is False
    assert st_restart["show_sidebar_notice"] is False
    assert st_restart["active_revision"] == rev_hf

    # 4a. Cancelling during trial-load must NOT switch the active manifest.
    state_box["remote_rev"] = rev_bad
    state_box["remote_m"] = bad_m
    fail_trial["cancel_mgr"] = mgr_restarted
    mgr_restarted.check_hf_latest()
    mgr_restarted.start_update()
    deadline = time.monotonic() + 5.0
    while mgr_restarted.is_updating() and time.monotonic() < deadline:
        time.sleep(0.05)
    fail_trial["cancel_mgr"] = None
    after_cancel = mu_mod.inspect_local_asr_pair(ws, settings.current())
    assert after_cancel is not None and after_cancel.model_sha256 == sha(hf_m)

    # 4b. Failed trial-load preserves previous active manifest untouched.
    fail_trial["enabled"] = True
    mgr_restarted.check_hf_latest()
    mgr_restarted.start_update()
    deadline = time.monotonic() + 5.0
    while mgr_restarted.is_updating() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert mgr_restarted.status()["state"] == "error"
    after_fail = mu_mod.inspect_local_asr_pair(ws, settings.current())
    assert after_fail is not None and after_fail.model_sha256 == sha(hf_m)

    # 5. Custom explicit model path disables update prompts.
    settings.save({"ASR_GGUF_PATH": str(legacy_dir / DEFAULT_ASR_MODEL_FILE)})
    st_custom = mgr_restarted.status(refresh=True, allow_compute_hash=True)
    assert st_custom["is_custom"] is True
    assert st_custom["update_available"] is False
    assert st_custom["show_sidebar_notice"] is False


def test_asr_model_background_hf_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    from asr.moss_spec import DEFAULT_ASR_MMPROJ_FILE, DEFAULT_ASR_MODEL_FILE, DEFAULT_ASR_MODEL_REPO
    from core import model_updater as mu_mod
    from core.hub import repo_dir_slug
    from core.settings import SettingsManager

    sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
    bun_m, bun_p = b"bundled-model-v1", b"bundled-mmproj-v1"
    hf_m = b"hf-newer-model-v2"
    rev_bun, rev_hf = "a" * 40, "b" * 40

    bundled_spec = mu_mod.AsrModelTargetSpec(
        repo=DEFAULT_ASR_MODEL_REPO,
        revision=rev_bun,
        model_file=DEFAULT_ASR_MODEL_FILE,
        mmproj_file=DEFAULT_ASR_MMPROJ_FILE,
        model_sha256=sha(bun_m),
        mmproj_sha256=sha(bun_p),
        model_bytes=len(bun_m),
        mmproj_bytes=len(bun_p),
        source="bundled",
    )
    hf_same_spec = mu_mod.AsrModelTargetSpec(
        repo=DEFAULT_ASR_MODEL_REPO,
        revision=rev_bun,
        model_file=DEFAULT_ASR_MODEL_FILE,
        mmproj_file=DEFAULT_ASR_MMPROJ_FILE,
        model_sha256=sha(bun_m),
        mmproj_sha256=sha(bun_p),
        model_bytes=len(bun_m),
        mmproj_bytes=len(bun_p),
        source="hf_latest",
    )
    hf_newer_spec = mu_mod.AsrModelTargetSpec(
        repo=DEFAULT_ASR_MODEL_REPO,
        revision=rev_hf,
        model_file=DEFAULT_ASR_MODEL_FILE,
        mmproj_file=DEFAULT_ASR_MMPROJ_FILE,
        model_sha256=sha(hf_m),
        mmproj_sha256=sha(bun_p),
        model_bytes=len(hf_m),
        mmproj_bytes=len(bun_p),
        source="hf_latest",
    )

    remote_box: dict[str, Any] = {"spec": hf_newer_spec, "error": None, "calls": 0}

    def _fake_fetch(*_a: Any, **_kw: Any) -> mu_mod.AsrModelTargetSpec:
        remote_box["calls"] += 1
        if remote_box["error"] is not None:
            raise remote_box["error"]
        return remote_box["spec"]

    monkeypatch.setattr(mu_mod, "get_bundled_asr_spec", lambda: bundled_spec)
    monkeypatch.setattr(mu_mod, "fetch_hf_asr_latest", _fake_fetch)

    ws = WorkspacePaths(tmp_path / "bg_model_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    mgr = mu_mod.AsrModelUpdateManager(ws, settings)

    # 1. No local weights yet -> skips remote HF call completely.
    st_empty = mgr.check_hf_latest(background=True)
    assert remote_box["calls"] == 0
    assert st_empty["state"] == "idle"

    # Seed local weights matching bundled spec.
    local_dir = ws.models_dir / repo_dir_slug(DEFAULT_ASR_MODEL_REPO)
    local_dir.mkdir(parents=True, exist_ok=True)
    (local_dir / DEFAULT_ASR_MODEL_FILE).write_bytes(bun_m)
    (local_dir / DEFAULT_ASR_MMPROJ_FILE).write_bytes(bun_p)
    st_local = mgr.status(refresh=True, allow_compute_hash=True)
    assert st_local["state"] == "up_to_date"
    assert st_local["source"] == "bundled"

    # 2. Auto-check disabled -> skips remote HF call completely.
    settings.save({"JAV_SUB_DISABLE_UPDATE_CHECK": "1"})
    st_disabled = mgr.check_hf_latest(background=True)
    assert remote_box["calls"] == 0
    assert st_disabled["state"] == "up_to_date"
    settings.save({"JAV_SUB_DISABLE_UPDATE_CHECK": "0"})

    # 3. Remote matches bundled -> leaves bundled status untouched.
    remote_box["spec"] = hf_same_spec
    st_same = mgr.check_hf_latest(background=True)
    assert remote_box["calls"] == 1
    assert st_same["state"] == "up_to_date"
    assert st_same["source"] == "bundled"

    # 4. Network error in background mode -> swallowed without entering error state.
    remote_box["error"] = RuntimeError("offline timeout")
    st_err = mgr.check_hf_latest(background=True)
    assert remote_box["calls"] == 2
    assert st_err["state"] == "up_to_date"
    remote_box["error"] = None

    # 5. Newer HF pair discovered via startup background refresh -> surfaces sidebar notice.
    remote_box["spec"] = hf_newer_spec
    mgr.start_background_refresh(check_remote=True)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        st_bg = mgr.status()
        if st_bg["source"] == "hf_latest" and st_bg["update_available"]:
            break
        time.sleep(0.02)
    st_bg = mgr.status()
    assert st_bg["state"] == "available"
    assert st_bg["source"] == "hf_latest"
    assert st_bg["update_available"] is True
    assert st_bg["show_sidebar_notice"] is True
    assert st_bg["changed_files"] == ["model"]
    assert "HF" in st_bg["notice_summary"]

    # 6. Dismiss is preserved across background re-checks and status(refresh=True),
    #    while an explicit manual check re-surfaces the notice.
    st_dismissed = mgr.dismiss_current_update()
    assert st_dismissed["show_sidebar_notice"] is False

    st_bg_again = mgr.check_hf_latest(background=True)
    assert st_bg_again["update_available"] is True
    assert st_bg_again["dismissed"] is True
    assert st_bg_again["show_sidebar_notice"] is False
    assert st_bg_again["can_update"] is True
    assert mgr.status(refresh=True, allow_compute_hash=True)["show_sidebar_notice"] is False

    st_manual = mgr.check_hf_latest()
    assert st_manual["update_available"] is True
    assert st_manual["show_sidebar_notice"] is True

    # 7. Concurrent local refresh started before HF discovery must not overwrite newer HF state.
    mgr_race = mu_mod.AsrModelUpdateManager(ws, settings)
    orig_inspect = mu_mod.inspect_local_asr_pair
    injected = {"done": False}

    def _race_inspect(*args: Any, **kwargs: Any) -> Any:
        pair = orig_inspect(*args, **kwargs)
        if not injected["done"]:
            injected["done"] = True
            mgr_race.check_hf_latest(background=True)
        return pair

    monkeypatch.setattr(mu_mod, "inspect_local_asr_pair", _race_inspect)
    st_stale = mgr_race.refresh_local_status(allow_compute_hash=True, emit=False)
    assert st_stale["source"] == "hf_latest"
    assert st_stale["update_available"] is True
    assert mgr_race.status()["source"] == "hf_latest"


def _make_mock_release_fixture(
    *,
    version: str = "1.2.0",
    bin_bytes: bytes = b"ffmpeg-v1-shared-dll",
    light_override_files: dict[str, bytes] | None = None,
    light_status: int = 200,
    corrupt_light_sha: bool = False,
    include_light_asset: bool = True,
) -> tuple[Any, str, list[str]]:
    import http.server
    import io
    import socket
    import threading
    import zipfile

    from core.updater import (
        UPDATE_ARCHIVE_NAME,
        UPDATE_LIGHT_ARCHIVE_NAME,
        UPDATE_LIGHT_SHA256_NAME,
        UPDATE_SHA256_NAME,
    )

    files: dict[str, bytes] = {
        "jav-sub.exe": f"exe-{version}".encode("utf-8"),
        "launcher.py": f"# launcher {version}\n".encode("utf-8"),
        "pyproject.toml": f'[project]\nname = "jav-sub"\nversion = "{version}"\n'.encode("utf-8"),
        "uv.lock": b"version = 1\n",
        "src/core/paths.py": f"# paths {version}\n".encode("utf-8"),
        "bin/ffmpeg.exe": bin_bytes,
    }
    files[RELEASE_INDEX_NAME] = json.dumps(
        {"schema": RELEASE_INDEX_SCHEMA, "files": sorted([*files.keys(), RELEASE_INDEX_NAME])}
    ).encode("utf-8")

    manifest_bytes = json.dumps(
        {
            "schema": RELEASE_MANIFEST_SCHEMA,
            "git": {"commit": "1234567890abcdef", "dirty": False},
            "dist_root": "jav-sub",
            "files": [
                {
                    "path": rel,
                    "root": "dist",
                    "category": "binary" if rel.endswith(".exe") else "payload",
                    "bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
                for rel, raw in sorted(files.items())
            ],
        }
    ).encode("utf-8")

    def _zip_dict(mapping: dict[str, bytes]) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for rel, raw in sorted(mapping.items()):
                zf.writestr(f"jav-sub/{rel}", raw)
        return buf.getvalue()

    full_zip = _zip_dict(files)
    full_sha = hashlib.sha256(full_zip).hexdigest()

    light_map = (
        light_override_files
        if light_override_files is not None
        else {k: v for k, v in files.items() if not k.startswith("bin/")}
    )
    light_zip = _zip_dict(light_map)
    light_sha = ("0" * 64) if corrupt_light_sha else hashlib.sha256(light_zip).hexdigest()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    base = f"http://127.0.0.1:{port}"

    assets: list[dict[str, Any]] = [
        {
            "name": UPDATE_ARCHIVE_NAME,
            "browser_download_url": f"{base}/{UPDATE_ARCHIVE_NAME}",
            "digest": f"sha256:{full_sha}",
        },
        {
            "name": UPDATE_SHA256_NAME,
            "browser_download_url": f"{base}/{UPDATE_SHA256_NAME}",
        },
        {
            "name": UPDATE_MANIFEST_NAME,
            "browser_download_url": f"{base}/{UPDATE_MANIFEST_NAME}",
        },
    ]
    if include_light_asset:
        assets.extend(
            [
                {
                    "name": UPDATE_LIGHT_ARCHIVE_NAME,
                    "browser_download_url": f"{base}/{UPDATE_LIGHT_ARCHIVE_NAME}",
                    "digest": f"sha256:{light_sha}",
                },
                {
                    "name": UPDATE_LIGHT_SHA256_NAME,
                    "browser_download_url": f"{base}/{UPDATE_LIGHT_SHA256_NAME}",
                },
            ]
        )

    rel_json = json.dumps(
        {
            "tag_name": f"v{version}",
            "draft": False,
            "prerelease": False,
            "html_url": f"{base}/release",
            "body": f"v{version}",
            "assets": assets,
        }
    ).encode("utf-8")

    routes: dict[str, tuple[int, str, bytes]] = {
        "/latest": (200, "application/json", rel_json),
        f"/{UPDATE_ARCHIVE_NAME}": (200, "application/zip", full_zip),
        f"/{UPDATE_SHA256_NAME}": (200, "text/plain", f"{full_sha}  {UPDATE_ARCHIVE_NAME}\n".encode("ascii")),
        f"/{UPDATE_LIGHT_ARCHIVE_NAME}": (
            light_status,
            "application/zip" if light_status == 200 else "text/plain",
            light_zip if light_status == 200 else b"missing",
        ),
        f"/{UPDATE_LIGHT_SHA256_NAME}": (
            200,
            "text/plain",
            f"{light_sha}  {UPDATE_LIGHT_ARCHIVE_NAME}\n".encode("ascii"),
        ),
        f"/{UPDATE_MANIFEST_NAME}": (200, "application/json", manifest_bytes),
    }
    requested: list[str] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            requested.append(self.path)
            hit = routes.get(self.path)
            if not hit:
                self.send_response(404)
                self.end_headers()
                return
            code, ctype, body = hit
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _fmt: str, *_a: Any) -> None:
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return (srv, f"{base}/latest", requested)


def _seed_install(root: Path, *, bin_bytes: bytes | None = b"ffmpeg-v1-shared-dll") -> WorkspacePaths:
    ws = WorkspacePaths(root)
    ws.ensure_runtime_dirs()
    (ws.root / "pyproject.toml").write_text('[project]\nname = "jav-sub"\nversion = "1.1.0"\n', encoding="utf-8")
    (ws.root / "jav-sub.exe").write_bytes(b"exe-1.1.0")
    (ws.root / "launcher.py").write_text("# old\n", encoding="utf-8")
    (ws.root / "src" / "core").mkdir(parents=True, exist_ok=True)
    (ws.root / "src" / "core" / "paths.py").write_text("# old\n", encoding="utf-8")
    (ws.root / "src" / "dead.py").write_text("# obsolete\n", encoding="utf-8")
    if bin_bytes is not None:
        (ws.root / "bin").mkdir(parents=True, exist_ok=True)
        (ws.root / "bin" / "ffmpeg.exe").write_bytes(bin_bytes)
    return ws


def test_lightweight_update_web_and_cli_paths_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import time

    from core.updater import UPDATE_ARCHIVE_NAME, UPDATE_LIGHT_ARCHIVE_NAME, UpdateManager

    def _run_web_upgrade(ws: WorkspacePaths, api_url: str) -> dict[str, Any]:
        mgr = UpdateManager(paths=ws, release_api_url=api_url)
        st = mgr.check_for_updates()
        assert st["update_available"] is True
        mgr.start_upgrade()
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            cur = mgr.status()
            if cur["state"] in ("ready", "error", "available"):
                return cur
            time.sleep(0.03)
        raise AssertionError(f"UpdateManager timed out: {mgr.status()}")

    # 1. Web UI happy path: matching bin/ uses jav-sub-update.zip only (no full zip fetch)
    #    and preserves local bin/ffmpeg.exe after hardlinked staging cleanup.
    srv, url, reqs = _make_mock_release_fixture()
    try:
        ws = _seed_install(tmp_path / "w_ok")
        st = _run_web_upgrade(ws, url)
        assert st["state"] == "ready", st
        assert f"/{UPDATE_LIGHT_ARCHIVE_NAME}" in reqs
        assert f"/{UPDATE_ARCHIVE_NAME}" not in reqs
        assert bootstrap.apply_pending_update_if_present(ws.root) == "applied"
        assert (ws.root / "bin" / "ffmpeg.exe").read_bytes() == b"ffmpeg-v1-shared-dll"
        assert (ws.root / "src" / "core" / "paths.py").read_text(encoding="utf-8") == "# paths 1.2.0\n"
        assert (ws.root / "jav-sub.exe").read_bytes() == b"exe-1.2.0"
        assert not (ws.root / "src" / "dead.py").exists()
    finally:
        srv.shutdown()

    # 2. Web UI: changed bin/ skips light archive and downloads full archive directly.
    srv, url, reqs = _make_mock_release_fixture(bin_bytes=b"ffmpeg-v2-upgraded")
    try:
        ws = _seed_install(tmp_path / "w_bin_diff", bin_bytes=b"ffmpeg-v1-old")
        st = _run_web_upgrade(ws, url)
        assert st["state"] == "ready", st
        assert f"/{UPDATE_LIGHT_ARCHIVE_NAME}" not in reqs
        assert f"/{UPDATE_ARCHIVE_NAME}" in reqs
        assert bootstrap.apply_pending_update_if_present(ws.root) == "applied"
        assert (ws.root / "bin" / "ffmpeg.exe").read_bytes() == b"ffmpeg-v2-upgraded"
    finally:
        srv.shutdown()

    # 3. Web UI: HTTP 404 on light archive falls back to full archive.
    srv, url, reqs = _make_mock_release_fixture(light_status=404)
    try:
        ws = _seed_install(tmp_path / "w_404")
        st = _run_web_upgrade(ws, url)
        assert st["state"] == "ready", st
        assert f"/{UPDATE_LIGHT_ARCHIVE_NAME}" in reqs
        assert f"/{UPDATE_ARCHIVE_NAME}" in reqs
    finally:
        srv.shutdown()

    # 4. Web UI: light archive missing a manifest-declared file falls back to full archive.
    srv, url, reqs = _make_mock_release_fixture(
        light_override_files={"launcher.py": b"# incomplete\n"}
    )
    try:
        ws = _seed_install(tmp_path / "w_mismatch")
        st = _run_web_upgrade(ws, url)
        assert st["state"] == "ready", st
        assert f"/{UPDATE_LIGHT_ARCHIVE_NAME}" in reqs
        assert f"/{UPDATE_ARCHIVE_NAME}" in reqs
    finally:
        srv.shutdown()

    # 5. Web UI: light archive SHA-256 mismatch aborts WITHOUT downloading full archive.
    srv, url, reqs = _make_mock_release_fixture(corrupt_light_sha=True)
    try:
        ws = _seed_install(tmp_path / "w_bad_sha")
        st = _run_web_upgrade(ws, url)
        assert st["state"] == "error"
        assert "SHA-256" in st["message"]
        assert f"/{UPDATE_LIGHT_ARCHIVE_NAME}" in reqs
        assert f"/{UPDATE_ARCHIVE_NAME}" not in reqs
    finally:
        srv.shutdown()

    # 6. CLI `--update` parity: happy light path, 404 fallback, mismatch fallback, and SHA-256 abort.
    srv, url, reqs = _make_mock_release_fixture()
    try:
        ws = _seed_install(tmp_path / "c_ok")
        monkeypatch.setattr(bootstrap, "GITHUB_LATEST_RELEASE_URL", url)
        assert bootstrap.run_cli_online_update(ws.root, yes=True) == 0
        assert f"/{UPDATE_LIGHT_ARCHIVE_NAME}" in reqs
        assert f"/{UPDATE_ARCHIVE_NAME}" not in reqs
        assert (ws.root / "bin" / "ffmpeg.exe").read_bytes() == b"ffmpeg-v1-shared-dll"
        assert (ws.root / "src" / "core" / "paths.py").read_text(encoding="utf-8") == "# paths 1.2.0\n"
    finally:
        srv.shutdown()

    srv, url, reqs = _make_mock_release_fixture(light_status=404)
    try:
        ws = _seed_install(tmp_path / "c_404")
        monkeypatch.setattr(bootstrap, "GITHUB_LATEST_RELEASE_URL", url)
        assert bootstrap.run_cli_online_update(ws.root, yes=True) == 0
        assert f"/{UPDATE_LIGHT_ARCHIVE_NAME}" in reqs
        assert f"/{UPDATE_ARCHIVE_NAME}" in reqs
    finally:
        srv.shutdown()

    srv, url, reqs = _make_mock_release_fixture(
        light_override_files={"launcher.py": b"# incomplete\n"}
    )
    try:
        ws = _seed_install(tmp_path / "c_mismatch")
        monkeypatch.setattr(bootstrap, "GITHUB_LATEST_RELEASE_URL", url)
        assert bootstrap.run_cli_online_update(ws.root, yes=True) == 0
        assert f"/{UPDATE_LIGHT_ARCHIVE_NAME}" in reqs
        assert f"/{UPDATE_ARCHIVE_NAME}" in reqs
    finally:
        srv.shutdown()

    srv, url, reqs = _make_mock_release_fixture(corrupt_light_sha=True)
    try:
        ws = _seed_install(tmp_path / "c_bad_sha")
        monkeypatch.setattr(bootstrap, "GITHUB_LATEST_RELEASE_URL", url)
        with pytest.raises(RuntimeError, match="SHA-256"):
            bootstrap.run_cli_online_update(ws.root, yes=True)
        assert f"/{UPDATE_LIGHT_ARCHIVE_NAME}" in reqs
        assert f"/{UPDATE_ARCHIVE_NAME}" not in reqs
    finally:
        srv.shutdown()

    # 7. CLI overlay failure midway MUST keep pending-update.json + staged files for recovery.
    srv, url, reqs = _make_mock_release_fixture()
    try:
        ws = _seed_install(tmp_path / "c_resume")
        monkeypatch.setattr(bootstrap, "GITHUB_LATEST_RELEASE_URL", url)
        real_write = bootstrap.write_bytes_atomic
        tripped = {"done": False}

        def _flaky_write(path: Path, data: bytes) -> None:
            if path.name == "uv.lock" and path.parent == ws.root and not tripped["done"]:
                tripped["done"] = True
                raise PermissionError("simulated lock on uv.lock")
            real_write(path, data)

        monkeypatch.setattr(bootstrap, "write_bytes_atomic", _flaky_write)
        with pytest.raises(PermissionError):
            bootstrap.run_cli_online_update(ws.root, yes=True)
        monkeypatch.setattr(bootstrap, "write_bytes_atomic", real_write)
        assert (ws.root / "tmp" / "updates" / PENDING_UPDATE_FILE).is_file()
        assert bootstrap.apply_pending_update_if_present(ws.root) == "applied"
        assert (ws.root / "jav-sub.exe").read_bytes() == b"exe-1.2.0"
    finally:
        srv.shutdown()

    # 8. Non-dict release-files.json inside light archive triggers clean fallback on both Web & CLI.
    srv, url, reqs = _make_mock_release_fixture(
        light_override_files={RELEASE_INDEX_NAME: b'["not-an-object"]'}
    )
    try:
        ws = _seed_install(tmp_path / "w_list_idx")
        st = _run_web_upgrade(ws, url)
        assert st["state"] == "ready", st
        assert f"/{UPDATE_ARCHIVE_NAME}" in reqs

        reqs.clear()
        ws_cli = _seed_install(tmp_path / "c_list_idx")
        monkeypatch.setattr(bootstrap, "GITHUB_LATEST_RELEASE_URL", url)
        assert bootstrap.run_cli_online_update(ws_cli.root, yes=True) == 0
        assert f"/{UPDATE_ARCHIVE_NAME}" in reqs
    finally:
        srv.shutdown()

    # 9. HTTP 200 empty .sha256 sidecar is rejected in CLI (not treated as missing 404).
    srv, url, _reqs = _make_mock_release_fixture()
    try:
        base_url = url.rsplit("/latest", 1)[0]
        orig_get = bootstrap.http_get_bytes
        monkeypatch.setattr(
            bootstrap,
            "http_get_bytes",
            lambda u, **kw: b"" if u.endswith(".sha256") else orig_get(u, **kw),
        )
        ws = _seed_install(tmp_path / "c_empty_sha")
        monkeypatch.setattr(bootstrap, "GITHUB_LATEST_RELEASE_URL", f"{base_url}/latest")
        with pytest.raises(RuntimeError, match=r"\.sha256"):
            bootstrap.run_cli_online_update(ws.root, yes=True)
    finally:
        srv.shutdown()


def test_asr_model_updater_check_race_does_not_clobber_update_or_newer_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    import time

    from asr.moss_spec import DEFAULT_ASR_MMPROJ_FILE, DEFAULT_ASR_MODEL_FILE, DEFAULT_ASR_MODEL_REPO
    from core import model_updater as mu_mod
    from core.settings import SettingsManager

    ws = WorkspacePaths(tmp_path / "mu_race_ws")
    ws.ensure_runtime_dirs()
    mgr = mu_mod.AsrModelUpdateManager(ws, SettingsManager(ws))

    def _spec(rev: str) -> mu_mod.AsrModelTargetSpec:
        return mu_mod.AsrModelTargetSpec(
            repo=DEFAULT_ASR_MODEL_REPO,
            revision=rev,
            model_file=DEFAULT_ASR_MODEL_FILE,
            mmproj_file=DEFAULT_ASR_MMPROJ_FILE,
            model_sha256="1" * 64,
            mmproj_sha256="2" * 64,
            model_bytes=10,
            mmproj_bytes=10,
            source="hf_latest",
        )

    monkeypatch.setattr(mu_mod, "get_bundled_asr_spec", lambda: _spec("a" * 40))
    monkeypatch.setattr(mu_mod, "inspect_local_asr_pair", lambda *_a, **_kw: None)

    # 1. A manual check timing out after start_update() must not reset downloading state or allow a second worker.
    check_entered = threading.Event()
    release_check = threading.Event()
    dl_entered = threading.Event()
    release_dl = threading.Event()
    dl_starts: list[int] = []

    def _slow_failing_fetch(*_a: Any, **_kw: Any) -> mu_mod.AsrModelTargetSpec:
        check_entered.set()
        release_check.wait(timeout=5.0)
        raise TimeoutError("stale check timed out")

    def _slow_download(*_a: Any, **_kw: Any) -> tuple[Path, Path]:
        dl_starts.append(1)
        dl_entered.set()
        release_dl.wait(timeout=5.0)
        raise mu_mod.JobCancelledError("stop")

    monkeypatch.setattr(mu_mod, "fetch_hf_asr_latest", _slow_failing_fetch)
    monkeypatch.setattr(mu_mod, "_download_and_stage_pair", _slow_download)

    t_chk = threading.Thread(target=mgr.check_hf_latest)
    t_chk.start()
    assert check_entered.wait(timeout=5.0)

    mgr.start_update()
    assert dl_entered.wait(timeout=5.0)

    release_check.set()
    t_chk.join(timeout=5.0)
    assert mgr.is_updating() is True
    assert mgr.status()["state"] == "downloading"
    mgr.start_update()
    assert dl_starts == [1]

    release_dl.set()
    deadline = time.monotonic() + 5.0
    while mgr.is_updating() and time.monotonic() < deadline:
        time.sleep(0.02)

    # 2. A slower earlier check completing after a newer check must not overwrite the newer revision.
    first_entered = threading.Event()
    release_first = threading.Event()
    call_idx = 0

    def _out_of_order_fetch(*_a: Any, **_kw: Any) -> mu_mod.AsrModelTargetSpec:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            first_entered.set()
            release_first.wait(timeout=5.0)
            return _spec("c" * 40)
        return _spec("d" * 40)

    monkeypatch.setattr(mu_mod, "fetch_hf_asr_latest", _out_of_order_fetch)
    t1 = threading.Thread(target=mgr.check_hf_latest)
    t1.start()
    assert first_entered.wait(timeout=5.0)
    mgr.check_hf_latest()
    assert mgr.status()["target_revision"] == "d" * 40
    release_first.set()
    t1.join(timeout=5.0)
    assert mgr.status()["target_revision"] == "d" * 40


def test_updater_rate_limit_redirect_fallback_and_friendly_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    from core import updater as upd_mod
    from core.hub import PINNED_LLAMACPP_ABI_TAG, PINNED_LLAMACPP_VERSION, format_network_error

    assert (PINNED_LLAMACPP_VERSION, PINNED_LLAMACPP_ABI_TAG) == ("v1.1.1", "b12977")

    ws = WorkspacePaths(tmp_path / "upd_rl_ws")
    ws.ensure_runtime_dirs()
    (ws.root / "pyproject.toml").write_text('[project]\nname = "jav-sub"\nversion = "1.1.4"\n', encoding="utf-8")

    api_url = "https://api.github.com/repos/seusz/jav-sub/releases/latest"
    latest_page = "https://github.com/seusz/jav-sub/releases/latest"
    scenario: dict[str, Any] = {"api_status": 403, "api_headers": {"x-ratelimit-remaining": "0"}, "api_body": "rate limit exceeded", "redirect_to": "https://github.com/seusz/jav-sub/releases/tag/v1.1.5", "page_hits": 0}

    def _handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if url == api_url:
            return httpx.Response(scenario["api_status"], headers=scenario["api_headers"], text=scenario["api_body"])
        if url == latest_page:
            scenario["page_hits"] += 1
            return httpx.Response(302, headers={"location": scenario["redirect_to"]})
        if url == scenario["redirect_to"]:
            return httpx.Response(200, text="<html>release</html>")
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    orig_client = httpx.Client
    monkeypatch.setattr(upd_mod.httpx, "Client", lambda **kw: orig_client(transport=transport, follow_redirects=kw.get("follow_redirects", True)))
    mgr = upd_mod.UpdateManager(ws, release_api_url=api_url, release_latest_page_url=latest_page)

    # 1. Rate-limited 403 falls back to releases/latest redirect and pins all fixed download assets to v1.1.5.
    st = mgr.check_for_updates()
    assert st["state"] == "available"
    assert st["update_available"] is True
    assert st["latest_version"] == "1.1.5"
    assert st["error_detail"] == ""
    assert st["html_url"] == "https://github.com/seusz/jav-sub/releases/tag/v1.1.5"
    assert st["download_url"].endswith("/releases/download/v1.1.5/jav-sub-windows-x64.zip")
    assert st["light_download_url"].endswith("/releases/download/v1.1.5/jav-sub-update.zip")
    assert st["manifest_url"].endswith("/releases/download/v1.1.5/release-manifest.json")
    assert scenario["page_hits"] == 1

    # 2. HTTP 429 also uses redirect fallback.
    scenario["api_status"], scenario["api_headers"], scenario["api_body"] = 429, {}, "too many requests"
    st429 = mgr.check_for_updates()
    assert st429["state"] == "available" and scenario["page_hits"] == 2

    # 3. Redirect outside this repository is rejected cleanly with friendly Chinese message + releases link + detail.
    mgr._state["html_url"] = ""
    scenario["api_status"], scenario["api_headers"], scenario["api_body"] = 403, {"retry-after": "60"}, "rate limit"
    scenario["redirect_to"] = "https://github.com/other/repo/releases/tag/v9.9.9"
    st_bad = mgr.check_for_updates()
    assert st_bad["state"] == "error"
    assert "请求过于频繁" in st_bad["message"]
    assert "developer.mozilla.org" not in st_bad["message"]
    assert "Fallback redirect failed" in st_bad["error_detail"]
    assert st_bad["html_url"] == upd_mod.GITHUB_RELEASES_PAGE_URL

    # 4. Plain 403 (no rate-limit header/body) does NOT attempt redirect fallback.
    hits_before = scenario["page_hits"]
    scenario["api_status"], scenario["api_headers"], scenario["api_body"] = 403, {}, "forbidden by proxy"
    st_plain = mgr.check_for_updates()
    assert scenario["page_hits"] == hits_before
    assert st_plain["state"] == "error" and "拒绝访问" in st_plain["message"]
    assert st_plain["error_detail"]

    # 5. Friendly timeout & proxy formatting.
    msg_to, det_to = format_network_error(httpx.ReadTimeout("timed out"), action="检查模型更新")
    msg_px, det_px = format_network_error(httpx.ProxyError("proxy refused"), action="检查更新")
    assert "超时" in msg_to and "ReadTimeout" in det_to
    assert "代理" in msg_px and "ProxyError" in det_px

    # 6. CLI online update blocks when state.db still holds paused/unfinished jobs.
    import bootstrap
    from core.store import JobStore, NewJobRequest

    cli_ws = WorkspacePaths(tmp_path / "cli_upd_paused")
    cli_ws.ensure_runtime_dirs()
    vid = tmp_path / "sample-a.mp4"
    vid.write_bytes(b"v")
    st_db = JobStore(cli_ws.web_db_path)
    try:
        st_db.submit_batch(
            [NewJobRequest(video_path=vid, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")],
            paused=True,
        )
    finally:
        st_db.close()
    assert bootstrap.run_cli_online_update(cli_ws.root, yes=True) == 1


def test_multitrack_audio_selection_prefers_japanese_main_track_and_maps_ffmpeg(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import subprocess
    import wave

    from core import media as media_mod
    from core.media import AudioStreamInfo, extract_audio_16k_wav, probe_media_info, select_preferred_japanese_audio_stream

    s_eng = AudioStreamInfo(stream_index=1, audio_ordinal=0, language="eng", title="English Dub", is_default=True)
    s_jpn_comm = AudioStreamInfo(stream_index=2, audio_ordinal=1, language="jpn", title="Director Commentary", is_comment=True)
    s_jpn_main = AudioStreamInfo(stream_index=3, audio_ordinal=2, language="jpn", title="Japanese 2.0", is_default=False)

    picked = select_preferred_japanese_audio_stream([s_eng, s_jpn_comm, s_jpn_main])
    assert picked == s_jpn_main

    # When no Japanese track exists, keep default non-commentary track.
    s_unk = AudioStreamInfo(stream_index=1, audio_ordinal=0, language="und", is_default=True)
    s_comm = AudioStreamInfo(stream_index=2, audio_ordinal=1, language="und", title="副音声")
    assert select_preferred_japanese_audio_stream([s_unk, s_comm]) == s_unk

    # Verify probe_media_info parses ffprobe JSON and selects track #1 (jpn).
    ffprobe_json = json.dumps(
        {
            "format": {"duration": "123.45"},
            "streams": [
                {"index": 0, "codec_type": "video", "codec_name": "h264"},
                {
                    "index": 1,
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "channels": 2,
                    "disposition": {"default": 1, "comment": 0},
                    "tags": {"language": "eng"},
                },
                {
                    "index": 2,
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "channels": 2,
                    "disposition": {"default": 0, "comment": 0},
                    "tags": {"language": "jpn", "title": "日本語"},
                },
            ],
        }
    )
    monkeypatch.setattr(media_mod, "find_media_tool", lambda name, _p=None: Path(f"C:/bin/{name}.exe"))
    monkeypatch.setattr(
        media_mod,
        "run_cancellable_command",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, stdout=ffprobe_json, stderr=""),
    )
    info = probe_media_info(tmp_path / "sample-a.mkv")
    assert info.duration_s == pytest.approx(123.45)
    assert len(info.audio_streams) == 2
    assert info.selected_audio is not None and info.selected_audio.audio_ordinal == 1

    # Verify extract_audio_16k_wav passes `-map 0:a:1` when `audio_stream_ordinal=1`.
    captured_cmd: list[str] = []

    def _fake_ffmpeg(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        captured_cmd.extend(cmd)
        out_p = Path(cmd[-1])
        with wave.open(str(out_p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00" * 1600)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(media_mod, "run_cancellable_command", _fake_ffmpeg)
    wav_out = tmp_path / "out.wav"
    extract_audio_16k_wav(tmp_path / "sample-a.mkv", wav_out, audio_stream_ordinal=1)
    assert wav_out.is_file()
    map_idx = captured_cmd.index("-map")
    assert captured_cmd[map_idx + 1] == "0:a:1"


def test_amd_vulkan_gpu_discovery_dxgi_normalization_and_error_classification(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from core import gpu as gpu_mod
    from core.errors import classify_job_error
    from core.settings import SettingsManager

    gib = 1024 * 1024 * 1024
    raw_dxgi = [
        # Integrated Ryzen iGPU listed first
        {
            "name": "AMD Radeon(TM) Graphics",
            "vendor_id": 0x1002,
            "flags": 0,
            "luid": (10, 0),
            "dedicated_bytes": int(0.5 * gib),
            "budget_bytes": int(0.45 * gib),
            "current_usage_bytes": 32 * 1024 * 1024,
        },
        # Discrete AMD GPU listed twice with identical LUID (multi-output)
        {
            "name": "AMD Radeon RX 7800 XT",
            "vendor_id": 0x1002,
            "flags": 0,
            "luid": (20, 0),
            "dedicated_bytes": 16 * gib,
            "budget_bytes": 15 * gib,
            "current_usage_bytes": 512 * 1024 * 1024,
        },
        {
            "name": "AMD Radeon RX 7800 XT",
            "vendor_id": 0x1002,
            "flags": 0,
            "luid": (20, 0),
            "dedicated_bytes": 16 * gib,
            "budget_bytes": 15 * gib,
            "current_usage_bytes": 512 * 1024 * 1024,
        },
        # Software render driver & zero-VRAM adapter must be filtered out
        {
            "name": "Microsoft Basic Render Driver",
            "vendor_id": 0x1414,
            "flags": 0x2,
            "luid": (30, 0),
            "dedicated_bytes": 0,
            "budget_bytes": 8 * gib,
            "current_usage_bytes": 0,
        },
        # Non-AMD discrete GPU (only visible when GPU_BACKEND=vulkan is forced)
        {
            "name": "Intel(R) Arc(TM) A770 Graphics",
            "vendor_id": 0x8086,
            "flags": 0,
            "luid": (40, 0),
            "dedicated_bytes": 16 * gib,
            "budget_bytes": 14 * gib,
            "current_usage_bytes": 0,
        },
    ]

    normalized = gpu_mod._normalize_dxgi_adapters(raw_dxgi)
    assert len(normalized) == 3
    assert all(a["name"] != "Microsoft Basic Render Driver" for a in normalized)

    monkeypatch.setattr(gpu_mod, "_enum_dxgi_hardware_adapters", lambda: normalized)
    amd_devs = gpu_mod.probe_amd_gpus()
    assert len(amd_devs) == 2
    assert amd_devs[0].name == "AMD Radeon RX 7800 XT"
    assert amd_devs[0].index == 0
    assert amd_devs[0].total_mb == 16384
    assert amd_devs[0].free_mb == 14848
    assert amd_devs[0].backend == "vulkan" and amd_devs[0].vendor == "amd"
    assert amd_devs[1].name == "AMD Radeon(TM) Graphics" and amd_devs[1].total_mb == 512

    ws = WorkspacePaths(tmp_path / "gpu_sel_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    snap_auto = settings.current()

    nv_card = gpu_mod.GpuDeviceInfo(index=0, name="RTX 4060 Ti", total_mb=8188, free_mb=7000, used_mb=1188)
    monkeypatch.setattr(gpu_mod, "probe_nvidia_gpus", lambda: [nv_card])
    assert gpu_mod.probe_gpus(snap_auto)[0].backend == "cuda"

    # Without NVIDIA GPUs, auto falls back to AMD Vulkan.
    monkeypatch.setattr(gpu_mod, "probe_nvidia_gpus", lambda: [])
    auto_amd = gpu_mod.probe_gpus(snap_auto)
    assert len(auto_amd) == 2 and auto_amd[0].name == "AMD Radeon RX 7800 XT"
    assert gpu_mod.require_cuda_gpu(min_physical_vram_mb=4096, snapshot=snap_auto).name == "AMD Radeon RX 7800 XT"

    # Forced cuda fails when no NVIDIA GPU is present even if AMD exists.
    snap_cuda = snap_auto.with_overrides(GPU_BACKEND="cuda")
    assert gpu_mod.probe_gpus(snap_cuda) == []
    with pytest.raises(FatalCudaError, match="NVIDIA CUDA"):
        gpu_mod.require_cuda_gpu(snapshot=snap_cuda)

    # Forced vulkan allows AMD (first) and other discrete DXGI adapters.
    snap_vk = snap_auto.with_overrides(GPU_BACKEND="vulkan")
    vk_forced = gpu_mod.probe_gpus(snap_vk)
    assert [d.name for d in vk_forced] == [
        "AMD Radeon RX 7800 XT",
        "AMD Radeon(TM) Graphics",
        "Intel(R) Arc(TM) A770 Graphics",
    ]

    # Vulkan fatal errors map cleanly to OUT_OF_MEMORY / CUDA_ERROR.
    oom_err = RuntimeError("ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory")
    assert is_fatal_cuda_error(oom_err)
    assert classify_job_error(oom_err)[0] == "OUT_OF_MEMORY"

    lost_err = RuntimeError("ggml_vulkan: vk::Queue::submit: ErrorDeviceLost")
    assert is_fatal_cuda_error(lost_err)
    assert classify_job_error(lost_err)[0] == "CUDA_ERROR"


def test_hub_vulkan_runtime_selection_legacy_cuda_compat_and_install(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import io
    import os
    import zipfile

    import httpx

    from core import hub as hub_mod
    from core.gpu import GpuDeviceInfo
    from core.settings import SettingsManager

    ws = WorkspacePaths(tmp_path / "hub_vk_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)

    # 1. Legacy CUDA install-meta.json (without `backend` key) stays ready for CUDA without re-download,
    #    while Vulkan backend detects `backend_mismatch`.
    rt_dir = ws.runtime_llama_dir
    rt_dir.mkdir(parents=True, exist_ok=True)
    server_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    (rt_dir / server_name).write_bytes(b"srv")
    for dll in ("ggml.dll", "ggml-base.dll", "ggml-cuda.dll", "llama.dll", "cublas64_12.dll"):
        (rt_dir / dll).write_bytes(b"dll")
    (rt_dir / "install-meta.json").write_text(
        json.dumps({"version": hub_mod.PINNED_LLAMACPP_VERSION, "tag": hub_mod.PINNED_LLAMACPP_ABI_TAG, "cudart_installed": True}),
        encoding="utf-8",
    )
    assert hub_mod._runtime_missing_reason(rt_dir, backend="cuda", require_ggml_dlls=True) is None
    if os.name == "nt":
        assert hub_mod._runtime_missing_reason(rt_dir, backend="vulkan", require_ggml_dlls=True) == "backend_mismatch"

    # 2. Strict discrete GPU filtering (single source of truth in core.gpu):
    #    IGPU with 32 GiB shared RAM must NOT beat 16 GiB discrete AMD GPU,
    #    and non-AMD discrete GPUs (e.g., Intel Arc) must be rejected when allow_non_amd_vulkan=False.
    from core import gpu as gpu_mod

    assert hub_mod.select_ggml_discrete_devices is gpu_mod.select_ggml_discrete_devices
    assert hub_mod.runtime_spec_for_backend("cuda").display_name == "CUDA"
    assert hub_mod.runtime_spec_for_backend("cuda").server_args == ()
    assert hub_mod.runtime_spec_for_backend("vulkan").display_name == "Vulkan"
    assert hub_mod.runtime_spec_for_backend("vulkan").server_args == ("-fa", "on", "-sm", "none")

    raw_ggml_devs = [
        {"name": "Vulkan0", "description": "AMD Radeon(TM) Graphics", "type": 3, "total_mb": 32768, "free_mb": 28000},
        {"name": "Vulkan1", "description": "AMD Radeon RX 7800 XT", "type": 1, "total_mb": 16368, "free_mb": 14800},
        {"name": "Vulkan2", "description": "Intel(R) Arc(TM) A770", "type": 1, "total_mb": 16384, "free_mb": 15000},
    ]
    sel_auto, primary_auto = gpu_mod.select_ggml_discrete_devices(
        raw_ggml_devs, backend="vulkan", allow_non_amd_vulkan=False
    )
    assert [d["name"] for d in sel_auto] == ["Vulkan1"]
    assert primary_auto == "Vulkan1"

    gpu_info = gpu_mod.ggml_device_to_gpu_info(sel_auto[0], index=0)
    assert gpu_info.runtime_name == "Vulkan1"
    assert gpu_info.memory_kind == "dedicated"
    assert gpu_info.backend == "vulkan" and gpu_info.vendor == "amd"
    assert gpu_info.total_mb == 16368 and gpu_info.free_mb == 14800 and gpu_info.used_mb == 1568

    # MOSS audio encoder reuses the exact same discrete selector (Intel Vulkan0 vs AMD Vulkan1).
    import types
    import asr.moss_ggml_engine as moss_mod

    fake_libs = types.SimpleNamespace(
        ggml_base=types.SimpleNamespace(
            ggml_backend_dev_init=lambda dev, _p: f"backend:{dev}",
            ggml_backend_get_default_buffer_type=lambda backend: f"buft:{backend}",
        ),
        ggml=types.SimpleNamespace(),
    )
    mixed_collected = [
        (
            {"name": "Vulkan0", "description": "Intel(R) Arc(TM) A770", "type": 1, "backend": "vulkan", "total_mb": 16384, "free_mb": 15000},
            "dev_intel",
        ),
        (
            {"name": "Vulkan1", "description": "AMD Radeon RX 7800 XT", "type": 1, "backend": "vulkan", "total_mb": 16368, "free_mb": 14800},
            "dev_amd",
        ),
    ]
    monkeypatch.setattr(moss_mod, "_collect_ggml_gpu_devices", lambda _libs: mixed_collected)
    monkeypatch.setattr(moss_mod.MossAudioEncoderGgml, "_load_mmproj_weights", lambda self: None)
    enc_auto = moss_mod.MossAudioEncoderGgml(fake_libs, tmp_path / "mmproj.gguf", allow_non_amd_vulkan=False)
    assert enc_auto.device_name == "Vulkan1" and enc_auto.gpu_dev == "dev_amd"

    monkeypatch.setattr(moss_mod, "_collect_ggml_gpu_devices", lambda _libs: [mixed_collected[0]])
    with pytest.raises(RuntimeError, match="ggml GPU 设备不可用"):
        moss_mod.MossAudioEncoderGgml(fake_libs, tmp_path / "mmproj.gguf", allow_non_amd_vulkan=False)
    enc_forced = moss_mod.MossAudioEncoderGgml(fake_libs, tmp_path / "mmproj.gguf", allow_non_amd_vulkan=True)
    assert enc_forced.device_name == "Vulkan0" and enc_forced.gpu_dev == "dev_intel"

    # Model updater default trial-load forwards `allow_non_amd_vulkan` according to `GPU_BACKEND`.
    from core import model_updater as mu_mod

    seen_trial_flags: list[bool] = []

    class _FakeTrialEngine:
        def __init__(self, **kw: Any) -> None:
            seen_trial_flags.append(bool(kw.get("allow_non_amd_vulkan", False)))

        def close(self) -> None:
            return None

    monkeypatch.setattr(moss_mod, "MossGgmlEngine", _FakeTrialEngine)
    upd_mgr = mu_mod.AsrModelUpdateManager(ws, settings)
    upd_mgr._default_trial_load(rt_dir, tmp_path / "m.gguf", tmp_path / "mmproj.gguf")
    settings.save({"GPU_BACKEND": "vulkan"})
    upd_mgr._default_trial_load(rt_dir, tmp_path / "m.gguf", tmp_path / "mmproj.gguf")
    settings.save({"GPU_BACKEND": "auto"})
    assert seen_trial_flags == [False, True]

    intel_only = [raw_ggml_devs[2]]
    assert hub_mod.select_ggml_discrete_devices(intel_only, backend="vulkan", allow_non_amd_vulkan=False) == ([], "")
    sel_forced, primary_forced = hub_mod.select_ggml_discrete_devices(
        intel_only, backend="vulkan", allow_non_amd_vulkan=True
    )
    assert [d["name"] for d in sel_forced] == ["Vulkan2"] and primary_forced == "Vulkan2"

    # IGPU-only system yields zero discrete GPUs.
    assert hub_mod.select_ggml_discrete_devices([raw_ggml_devs[0]], backend="vulkan", allow_non_amd_vulkan=True) == ([], "")

    # Text line parser also strictly rejects Intel-only output in auto mode.
    assert hub_mod.parse_llama_device_lines(
        ["  Vulkan0: Intel(R) Arc(TM) A770 (16384 MiB, 14000 MiB free)"],
        backend="vulkan",
        allow_non_amd_vulkan=False,
    ) == ([], "")

    # Non-zero exit code from either `--list-devices` or subprocess ggml probe must fail loudly even with stdout.
    import subprocess as sp_mod

    orig_run = hub_mod.subprocess.run
    monkeypatch.setattr(
        hub_mod.subprocess,
        "run",
        lambda cmd, **_kw: sp_mod.CompletedProcess(
            cmd,
            1,
            stdout=(
                "  Vulkan0: AMD Radeon RX 7800 XT (16368 MiB, 14800 MiB free)\n"
                f'{hub_mod.GGML_PROBE_JSON_PREFIX}{{"ok": true, "devices": []}}\n'
            ),
            stderr="crash",
        ),
    )
    with pytest.raises(FatalCudaError, match="异常退出"):
        hub_mod.probe_llama_gpu_devices(rt_dir / server_name, backend="vulkan")
    with pytest.raises(FatalCudaError, match="异常退出"):
        hub_mod.probe_ggml_discrete_gpus(rt_dir, backend="vulkan")
    monkeypatch.setattr(hub_mod.subprocess, "run", orig_run)

    # 3. Full mocked Vulkan install downloads only the single Vulkan zip (no cudart), probes discrete GPUs,
    #    and writes backend metadata without persisting stale `primary_device`.
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(server_name, b"vk-server")
        for dll in ("ggml.dll", "ggml-base.dll", "ggml-vulkan.dll", "llama.dll"):
            zf.writestr(dll, b"vk-dll")
    vk_zip_bytes = buf.getvalue()
    vk_zip_sha = hashlib.sha256(vk_zip_bytes).hexdigest()

    fake_vk_spec = hub_mod.PinnedRuntimeSpec(
        version=hub_mod.PINNED_LLAMACPP_VERSION,
        tag=hub_mod.PINNED_LLAMACPP_ABI_TAG,
        archive_name="llama-b12977-bin-win-vulkan-x64.zip",
        archive_url="https://mock.local/llama-b12977-bin-win-vulkan-x64.zip",
        archive_sha256=vk_zip_sha,
        cudart_name="",
        cudart_url="",
        cudart_sha256="",
        backend="vulkan",
        required_backend_dll=hub_mod.REQUIRED_VULKAN_DLL,
        size_hint="~37 MB",
    )
    monkeypatch.setattr(hub_mod, "PINNED_VULKAN_RUNTIME", fake_vk_spec)

    amd_gpu = GpuDeviceInfo(
        index=0,
        name="AMD Radeon RX 7800 XT",
        total_mb=16368,
        free_mb=14800,
        used_mb=1568,
        backend="vulkan",
        vendor="amd",
    )
    monkeypatch.setattr(hub_mod, "probe_gpus", lambda _snap=None: [amd_gpu])

    downloaded_urls: list[str] = []

    def _mock_handler(req: httpx.Request) -> httpx.Response:
        downloaded_urls.append(str(req.url))
        if str(req.url) == fake_vk_spec.archive_url:
            return httpx.Response(200, content=vk_zip_bytes, headers={"Content-Length": str(len(vk_zip_bytes))})
        return httpx.Response(404)

    monkeypatch.setattr(
        hub_mod,
        "build_sync_http_client",
        lambda *_a, **_kw: httpx.Client(transport=httpx.MockTransport(_mock_handler)),
    )
    monkeypatch.setattr(
        hub_mod,
        "probe_ggml_discrete_gpus",
        lambda _rt_dir, **_kw: (sel_auto, primary_auto),
    )

    snap = settings.current()
    installed_dir = hub_mod.ensure_llama_runtime(ws, snap, require_ggml_dlls=True)
    assert installed_dir == rt_dir
    assert downloaded_urls == [fake_vk_spec.archive_url]
    meta = json.loads((rt_dir / "install-meta.json").read_text(encoding="utf-8"))
    assert meta["backend"] == "vulkan"
    assert "primary_device" not in meta
    assert meta["devices"] == ["Vulkan1: AMD Radeon RX 7800 XT (16368 MiB, 14800 MiB free)"]
    assert meta["cudart_installed"] is False
    assert hub_mod.check_llama_runtime_ready(ws, snap) == (True, None)


def test_hub_cuda_variant_mismatch_forces_full_reinstall(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import io
    import os
    import zipfile

    import httpx

    from core import hub as hub_mod
    from core.gpu import GpuDeviceInfo
    from core.settings import SettingsManager

    ws = WorkspacePaths(tmp_path / "hub_cuda_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    rt_dir = ws.runtime_llama_dir
    rt_dir.mkdir(parents=True, exist_ok=True)
    server_name = "llama-server.exe" if os.name == "nt" else "llama-server"

    # 1. Stale runtime left over from the CUDA 13.5 variant of the same llama.cpp tag:
    #    install-meta has no `cuda_major`, and only cu13 DLLs are present.
    (rt_dir / server_name).write_bytes(b"old-srv")
    for dll in (
        "ggml.dll",
        "ggml-base.dll",
        "ggml-cuda.dll",
        "llama.dll",
        "cublas64_13.dll",
        "cublasLt64_13.dll",
        "cudart64_13.dll",
    ):
        (rt_dir / dll).write_bytes(b"old-dll")
    legacy_meta = {
        "version": hub_mod.PINNED_LLAMACPP_VERSION,
        "tag": hub_mod.PINNED_LLAMACPP_ABI_TAG,
        "backend": "cuda",
        "cudart_installed": True,
    }
    (rt_dir / "install-meta.json").write_text(json.dumps(legacy_meta), encoding="utf-8")
    if os.name == "nt":
        assert hub_mod._runtime_missing_reason(rt_dir, backend="cuda") == "cuda_variant_mismatch"
        assert hub_mod._runtime_missing_reason(rt_dir, backend="vulkan") == "backend_mismatch"

    # 2. Explicit metadata from another CUDA major is rejected on every platform.
    (rt_dir / "install-meta.json").write_text(
        json.dumps({**legacy_meta, "cuda_major": "13"}),
        encoding="utf-8",
    )
    assert hub_mod._runtime_missing_reason(rt_dir, backend="cuda") == "cuda_variant_mismatch"

    # 3. A mismatched variant must trigger a full reinstall (fresh archive + cudart),
    #    not an in-place cudart patch that would keep the old cu13 ggml-cuda.dll.
    core_buf = io.BytesIO()
    with zipfile.ZipFile(core_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(server_name, b"new-srv")
        for dll in ("ggml.dll", "ggml-base.dll", "ggml-cuda.dll", "llama.dll"):
            zf.writestr(dll, b"new-dll")
    core_bytes = core_buf.getvalue()

    cudart_buf = io.BytesIO()
    with zipfile.ZipFile(cudart_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for dll in ("cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll"):
            zf.writestr(dll, b"cu12-dll")
    cudart_bytes = cudart_buf.getvalue()

    fake_cuda_spec = hub_mod.PinnedRuntimeSpec(
        version=hub_mod.PINNED_LLAMACPP_VERSION,
        tag=hub_mod.PINNED_LLAMACPP_ABI_TAG,
        archive_name="llama-b12977-bin-win-cuda-12.4-x64.zip",
        archive_url="https://mock.local/llama-b12977-bin-win-cuda-12.4-x64.zip",
        archive_sha256=hashlib.sha256(core_bytes).hexdigest(),
        cudart_name="cudart-llama-bin-win-cuda-12.4-x64.zip",
        cudart_url="https://mock.local/cudart-llama-bin-win-cuda-12.4-x64.zip",
        cudart_sha256=hashlib.sha256(cudart_bytes).hexdigest(),
        backend="cuda",
        required_backend_dll=hub_mod.REQUIRED_CUDA_BACKEND_DLL,
    )
    monkeypatch.setattr(hub_mod, "PINNED_CUDA124_RUNTIME", fake_cuda_spec)

    cuda_gpu = GpuDeviceInfo(
        index=0,
        name="Tesla V100-SXM2-16GB",
        total_mb=16242,
        free_mb=15924,
        used_mb=318,
        backend="cuda",
        vendor="nvidia",
    )
    monkeypatch.setattr(hub_mod, "probe_gpus", lambda _snap=None: [cuda_gpu])

    downloaded_urls: list[str] = []

    def _mock_handler(req: httpx.Request) -> httpx.Response:
        downloaded_urls.append(str(req.url))
        if str(req.url) == fake_cuda_spec.archive_url:
            return httpx.Response(200, content=core_bytes, headers={"Content-Length": str(len(core_bytes))})
        if str(req.url) == fake_cuda_spec.cudart_url:
            return httpx.Response(200, content=cudart_bytes, headers={"Content-Length": str(len(cudart_bytes))})
        return httpx.Response(404)

    monkeypatch.setattr(
        hub_mod,
        "build_sync_http_client",
        lambda *_a, **_kw: httpx.Client(transport=httpx.MockTransport(_mock_handler)),
    )
    fake_devs = [
        {
            "name": "CUDA0",
            "description": "Tesla V100-SXM2-16GB",
            "type": 1,
            "backend": "cuda",
            "total_mb": 16242,
            "free_mb": 15924,
        }
    ]
    monkeypatch.setattr(hub_mod, "probe_ggml_discrete_gpus", lambda _rt_dir, **_kw: (fake_devs, "CUDA0"))

    installed = hub_mod.ensure_llama_runtime(ws, settings.current(), require_ggml_dlls=True)
    assert installed == rt_dir
    assert fake_cuda_spec.archive_url in downloaded_urls
    if os.name == "nt":
        assert fake_cuda_spec.cudart_url in downloaded_urls
        assert (rt_dir / "cublas64_12.dll").is_file()
        assert not (rt_dir / "cublas64_13.dll").exists()
        assert not (rt_dir / "cublasLt64_13.dll").exists()
        assert not (rt_dir / "cudart64_13.dll").exists()
    assert (rt_dir / "ggml-cuda.dll").read_bytes() == b"new-dll"
    meta = json.loads((rt_dir / "install-meta.json").read_text(encoding="utf-8"))
    assert meta["backend"] == "cuda"
    assert meta["cuda_major"] == "12"
    assert hub_mod._runtime_missing_reason(rt_dir, backend="cuda") is None


def test_download_progress_logger_xet_dual_progress_throttle_retry_cancel_and_bg_wait(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import logging
    import threading
    import types

    import httpx
    from huggingface_hub.utils._xet_progress_reporting import XetDownloadProgressReporter

    from core import hub as hub_mod
    from core import model_updater as mu_mod
    from core.errors import AppError, JobCancelledError
    from core.settings import SettingsManager

    # 1. Throttling rules: >= 5% step, >= 1s min interval, <= 30s slow heartbeat, no duplicate on idle.
    clock_now = [100.0]
    logs: list[str] = []
    mib = 1024 * 1024
    total_100 = 100 * mib
    pl = hub_mod.DownloadProgressLogger("本地翻译模型", logs.append, total_bytes=total_100, clock=lambda: clock_now[0])
    pl.emit_start(total_100)
    assert len(logs) == 1 and "100 MiB" in logs[0]

    # < 1s min interval suppresses even a 10% jump.
    clock_now[0] = 100.5
    pl.update(done_bytes=10 * mib, total_bytes=total_100)
    assert len(logs) == 1

    # >= 1s and >= 5% emits progress with percentage, size, and speed.
    clock_now[0] = 102.0
    pl.update(done_bytes=20 * mib, total_bytes=total_100)
    assert len(logs) == 2 and "20%" in logs[-1] and "20 MiB / 100 MiB" in logs[-1] and "MiB/s" in logs[-1]

    # < 5% jump within < 30s is suppressed.
    clock_now[0] = 110.0
    pl.update(done_bytes=22 * mib, total_bytes=total_100)
    assert len(logs) == 2

    # Slow download: after >= 30s with new bytes, emits heartbeat.
    clock_now[0] = 133.0
    pl.update(done_bytes=23 * mib, total_bytes=total_100)
    assert len(logs) == 3 and "23%" in logs[-1]

    # No new bytes after another 40s must NOT emit duplicate line.
    clock_now[0] = 175.0
    pl.update(done_bytes=23 * mib, total_bytes=total_100)
    assert len(logs) == 3

    # Near-completion (99.6%) must floor to 99%, never rounding up to 100% before completion/verification.
    clock_now[0] = 177.0
    pl.update(done_bytes=996 * 1024 * 1024, total_bytes=1000 * 1024 * 1024)
    assert "99%" in logs[-1] and "100%" not in logs[-1]

    # 2. Unknown total size + resume baseline.
    unk_logs: list[str] = []
    clock_now[0] = 200.0
    unk = hub_mod.DownloadProgressLogger("测试权重", unk_logs.append, clock=lambda: clock_now[0])
    unk.emit_start(0)
    clock_now[0] = 231.0
    unk.update(done_bytes=12 * mib, total_bytes=0)
    assert len(unk_logs) == 2 and "已下载 12 MiB" in unk_logs[-1]

    # 3. Real `XetDownloadProgressReporter` dual-progress sequence:
    #    transfer 30/100 -> bytes 50/100 + transfer 37/100 -> bytes 100/100 -> transfer 65/100
    #    must report 50% from file reconstruction, speed from network transfer, and never drop to 65%.
    xet_logs: list[str] = []
    clock_now[0] = 300.0
    xet_pl = hub_mod.DownloadProgressLogger("本地翻译模型", xet_logs.append, clock=lambda: clock_now[0])
    tqdm_cls = hub_mod._make_hf_progress_tqdm_class(xet_pl)
    with XetDownloadProgressReporter(
        reconstruction_desc="model: reconstructing",
        transfer_desc="model: downloading",
        total=total_100,
        log_level=logging.INFO,
        name="test.xet",
        tqdm_class=tqdm_cls,
    ) as reporter:
        assert reporter._aggregated is True
        clock_now[0] = 302.0
        reporter.update_progress(
            types.SimpleNamespace(
                total_bytes=total_100,
                total_bytes_completed=0,
                total_bytes_completion_rate=0.0,
                total_transfer_bytes_completed=30 * mib,
                total_transfer_bytes_completion_rate=15.0 * mib,
            )
        )
        clock_now[0] = 304.0
        reporter.update_progress(
            types.SimpleNamespace(
                total_bytes=total_100,
                total_bytes_completed=50 * mib,
                total_bytes_completion_rate=25.0 * mib,
                total_transfer_bytes_completed=37 * mib,
                total_transfer_bytes_completion_rate=10.0 * mib,
            )
        )
        clock_now[0] = 306.0
        reporter.update_progress(
            types.SimpleNamespace(
                total_bytes=total_100,
                total_bytes_completed=100 * mib,
                total_bytes_completion_rate=25.0 * mib,
                total_transfer_bytes_completed=37 * mib,
                total_transfer_bytes_completion_rate=0.0,
            )
        )
        clock_now[0] = 308.0
        reporter.update_progress(
            types.SimpleNamespace(
                total_bytes=total_100,
                total_bytes_completed=100 * mib,
                total_bytes_completion_rate=0.0,
                total_transfer_bytes_completed=65 * mib,
                total_transfer_bytes_completion_rate=14.0 * mib,
            )
        )
    xet_pl.emit_done(verified=False)
    assert xet_logs[0].startswith("正在下载本地翻译模型")
    assert any("50%" in line and "50 MiB / 100 MiB" in line for line in xet_logs)
    assert not any("65%" in line for line in xet_logs)
    assert xet_logs[-1] == "本地翻译模型下载完成"

    # Simultaneous first-tick Xet reconstruction (50 MiB) + smaller transfer (10 MiB) at t=2s:
    # must NOT display inflated 25.0 MiB/s reconstruction speed before transfer bytes arrive.
    sim_logs: list[str] = []
    clock_now[0] = 350.0
    sim_pl = hub_mod.DownloadProgressLogger("本地翻译模型", sim_logs.append, clock=lambda: clock_now[0])
    sim_cls = hub_mod._make_hf_progress_tqdm_class(sim_pl)
    with XetDownloadProgressReporter(
        reconstruction_desc="model: reconstructing",
        transfer_desc="model: downloading",
        total=total_100,
        log_level=logging.INFO,
        name="test.xet.sim",
        tqdm_class=sim_cls,
    ) as sim_rep:
        clock_now[0] = 352.0
        sim_rep.update_progress(
            types.SimpleNamespace(
                total_bytes=total_100,
                total_bytes_completed=50 * mib,
                total_bytes_completion_rate=25.0 * mib,
                total_transfer_bytes_completed=10 * mib,
                total_transfer_bytes_completion_rate=5.0 * mib,
            )
        )
        clock_now[0] = 354.0
        sim_rep.update_progress(
            types.SimpleNamespace(
                total_bytes=total_100,
                total_bytes_completed=60 * mib,
                total_bytes_completion_rate=5.0 * mib,
                total_transfer_bytes_completed=20 * mib,
                total_transfer_bytes_completion_rate=5.0 * mib,
            )
        )
    assert any("50%" in line and "MiB/s" not in line for line in sim_logs)
    assert any("60%" in line and "2.5 MiB/s" in line for line in sim_logs)
    assert not any("25.0 MiB/s" in line for line in sim_logs)

    # HTTP retry rewind via tqdm negative update emits a single retry line without backwards percentages.
    rw_logs: list[str] = []
    clock_now[0] = 400.0
    rw_pl = hub_mod.DownloadProgressLogger("本地翻译模型", rw_logs.append, clock=lambda: clock_now[0])
    rw_cls = hub_mod._make_hf_progress_tqdm_class(rw_pl)
    bar = rw_cls(total=total_100, initial=0)
    clock_now[0] = 402.0
    bar.update(40 * mib)
    bar.update_transfer(40 * mib)
    bar.update(-40 * mib)
    bar.update_transfer(-40 * mib)
    assert sum("正在重试" in line for line in rw_logs) == 1

    # 4. Cache hit in `resolve_gguf_files` produces ZERO download logs.
    ws = WorkspacePaths(tmp_path / "prog_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).current()
    cached_dir = ws.models_dir / hub_mod.repo_dir_slug("org/repo")
    cached_dir.mkdir(parents=True, exist_ok=True)
    (cached_dir / "model.gguf").write_bytes(b"cached-gguf")
    cache_logs: list[str] = []
    out_cached = hub_mod.resolve_gguf_files(
        ws,
        snap,
        "org/repo",
        ("model.gguf",),
        file_labels=("本地翻译模型",),
        on_status=cache_logs.append,
    )
    assert out_cached == [(cached_dir / "model.gguf").resolve()]
    assert cache_logs == []

    # Active download in `resolve_gguf_files` passes `tqdm_class` to `hf_hub_download`, reports completion,
    # and respects `cancel_event` immediately after download without falsely reporting completion.
    import huggingface_hub as hf_hub_mod

    dl_logs: list[str] = []
    dl_file = tmp_path / "downloaded-hymt.gguf"
    dl_file.write_bytes(b"GGUF-DATA")

    def _fake_hf_dl(**kw: Any) -> str:
        tcls = kw["tqdm_class"]
        with tcls(total=total_100, initial=0) as bar:
            bar.update(total_100)
        return str(dl_file)

    monkeypatch.setattr(hf_hub_mod, "hf_hub_download", _fake_hf_dl)
    out_dl = hub_mod.resolve_gguf_files(
        ws,
        snap,
        "org/new-repo",
        ("hymt.gguf",),
        file_labels=("本地翻译模型",),
        on_status=dl_logs.append,
    )
    assert out_dl == [dl_file.resolve()]
    assert dl_logs[0].startswith("正在下载本地翻译模型")
    assert dl_logs[-1] == "本地翻译模型下载完成"

    cancel_after_ev = threading.Event()
    cancel_after_logs: list[str] = []

    def _fake_hf_dl_cancel(**kw: Any) -> str:
        tcls = kw["tqdm_class"]
        with tcls(total=total_100, initial=0) as bar:
            cancel_after_ev.set()
            bar.update(10 * mib)
        return str(dl_file)

    monkeypatch.setattr(hf_hub_mod, "hf_hub_download", _fake_hf_dl_cancel)
    with pytest.raises(JobCancelledError):
        hub_mod.resolve_gguf_files(
            ws,
            snap,
            "org/cancel-repo",
            ("hymt.gguf",),
            file_labels=("本地翻译模型",),
            cancel_event=cancel_after_ev,
            on_status=cancel_after_logs.append,
        )
    assert not any("下载完成" in line for line in cancel_after_logs)

    # 5. `stream_download_verified`: retry emits on_retry and succeeds with verified done;
    #    hash mismatch and cancellation never report completion and cancellation never retries.
    payload = b"hello-verified-payload"
    payload_sha = hashlib.sha256(payload).hexdigest()
    attempts_seen = [0]

    def _retry_handler(_req: httpx.Request) -> httpx.Response:
        attempts_seen[0] += 1
        if attempts_seen[0] == 1:
            return httpx.Response(503)
        return httpx.Response(200, content=payload, headers={"Content-Length": str(len(payload))})

    monkeypatch.setattr(hub_mod.time, "sleep", lambda _s: None)
    retry_logs: list[str] = []
    with httpx.Client(transport=httpx.MockTransport(_retry_handler)) as client:
        hub_mod._download_verified_zip(
            client,
            "https://mock.local/runtime.zip",
            tmp_path / "rt.zip",
            payload_sha,
            label="Vulkan 推理引擎",
            on_status=retry_logs.append,
        )
    assert attempts_seen[0] == 2
    assert any("正在重试（第 2/3 次）" in line for line in retry_logs)
    assert retry_logs[-1] == "Vulkan 推理引擎下载完成，校验通过"

    bad_logs: list[str] = []
    with httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=b"corrupt"))
    ) as client:
        with pytest.raises(AppError) as exc_info:
            hub_mod._download_verified_zip(
                client,
                "https://mock.local/bad.zip",
                tmp_path / "bad.zip",
                payload_sha,
                label="Vulkan 推理引擎",
                on_status=bad_logs.append,
            )
    assert "SHA-256 校验不匹配" in str(exc_info.value)
    assert not any("下载完成" in line for line in bad_logs)

    cancel_ev = threading.Event()
    cancel_ev.set()
    cancel_logs: list[str] = []
    cancel_hits = [0]

    def _never_called(_r: httpx.Request) -> httpx.Response:
        cancel_hits[0] += 1
        return httpx.Response(200, content=payload)

    with httpx.Client(transport=httpx.MockTransport(_never_called)) as client:
        with pytest.raises(JobCancelledError):
            hub_mod._download_verified_zip(
                client,
                "https://mock.local/cancel.zip",
                tmp_path / "cancel.zip",
                payload_sha,
                label="Vulkan 推理引擎",
                cancel_event=cancel_ev,
                on_status=cancel_logs.append,
            )
    assert cancel_hits[0] == 0
    assert not any("正在重试" in line or "下载完成" in line for line in cancel_logs)

    # 6. `ensure_asr_model_pair` logs per-file start & verified completion without touching modal `on_progress`.
    asr_m = b"moss-main-bytes"
    asr_p = b"moss-proj-bytes"
    fake_spec = mu_mod.AsrModelTargetSpec(
        repo=mu_mod.DEFAULT_ASR_MODEL_REPO,
        revision="a" * 40,
        model_file=mu_mod.DEFAULT_ASR_MODEL_FILE,
        mmproj_file=mu_mod.DEFAULT_ASR_MMPROJ_FILE,
        model_sha256=hashlib.sha256(asr_m).hexdigest(),
        mmproj_sha256=hashlib.sha256(asr_p).hexdigest(),
        model_bytes=len(asr_m),
        mmproj_bytes=len(asr_p),
        source="bundled",
    )
    monkeypatch.setattr(mu_mod, "get_bundled_asr_spec", lambda: fake_spec)

    def _asr_http(req: httpx.Request) -> httpx.Response:
        body = asr_m if req.url.path.endswith(f"/{mu_mod.DEFAULT_ASR_MODEL_FILE}") else asr_p
        return httpx.Response(200, content=body, headers={"Content-Length": str(len(body))})

    monkeypatch.setattr(
        mu_mod,
        "build_sync_http_client",
        lambda *_a, **_kw: httpx.Client(transport=httpx.MockTransport(_asr_http)),
    )
    asr_logs: list[str] = []
    mu_mod.ensure_asr_model_pair(ws, snap, on_status=asr_logs.append)
    assert any("正在下载语音识别模型" in line for line in asr_logs)
    assert any("语音识别模型下载完成，校验通过" == line for line in asr_logs)
    assert any("正在下载音频投影模型" in line for line in asr_logs)
    assert any("音频投影模型下载完成，校验通过" == line for line in asr_logs)

    # 7. Background prefetch lock wait in `ensure_llama_runtime` emits the waiting message exactly once.
    bg_logs: list[str] = []
    bg_seen = threading.Event()
    rt_dir = ws.runtime_llama_dir
    rt_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(hub_mod, "_runtime_missing_reason", lambda *_a, **_kw: None)
    monkeypatch.setattr(hub_mod, "select_runtime_spec", lambda *_a, **_kw: (hub_mod.PINNED_VULKAN_RUNTIME, []))

    with hub_mod._RUNTIME_LOCK:
        hub_mod._RUNTIME_INSTALLING = True

    def _on_bg_status(msg: str) -> None:
        bg_logs.append(msg)
        bg_seen.set()

    def _release_once_waiting() -> None:
        bg_seen.wait(timeout=2.0)
        with hub_mod._RUNTIME_LOCK:
            hub_mod._RUNTIME_INSTALLING = False
            hub_mod._RUNTIME_LOCK.notify_all()

    t_rel = threading.Thread(target=_release_once_waiting, daemon=True)
    t_rel.start()
    try:
        got_dir = hub_mod.ensure_llama_runtime(ws, snap, on_status=_on_bg_status)
        assert got_dir == rt_dir
    finally:
        with hub_mod._RUNTIME_LOCK:
            hub_mod._RUNTIME_INSTALLING = False
            hub_mod._RUNTIME_LOCK.notify_all()
        t_rel.join(timeout=2.0)
    assert bg_logs == ["本地 Vulkan 推理运行库正在后台下载，等待准备完成..."]

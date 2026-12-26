"""Focused tests for ecosystem workstation qualification harness."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples" / "genesis_workstation_qualification.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location(
        "genesis_workstation_qualification", SCRIPT
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def qual():
    return _load_mod()


def test_profiles_define_expected_totals(qual):
    smoke = qual.PROFILES["smoke"]
    assert smoke["islands"] * smoke["pop_per_island"] == 32
    dev = qual.PROFILES["development"]
    assert dev["islands"] * dev["pop_per_island"] == 1_000
    ws = qual.PROFILES["workstation"]
    assert ws["islands"] * ws["pop_per_island"] == 10_000
    assert ws["measured_default"] is False
    assert ws["requires_allow_workstation"] is True


def test_hardware_report_keys(qual):
    info = qual.hardware_report()
    for key in (
        "platform",
        "python",
        "cpu",
        "cuda_available",
        "torch",
        "resource_module_available",
    ):
        assert key in info


def test_optional_resource_does_not_fail_benchmark(qual, tmp_path, monkeypatch):
    monkeypatch.setattr(qual, "_resource_mod", None)
    report = qual.run_qualification(
        "smoke",
        device="cpu",
        seed=22,
        checkpoint_dir=str(tmp_path / "ck_res"),
    )
    assert report["status"] == "completed", report.get("errors")
    assert report["peak_memory_mb"] is None
    assert report["peak_memory_available"] is False


def test_smoke_qualification_completes(qual, tmp_path):
    report = qual.run_qualification(
        "smoke",
        device="cpu",
        seed=7,
        checkpoint_dir=str(tmp_path / "ck"),
    )
    assert report["status"] == "completed", report.get("errors")
    assert report["measured"] is True
    assert report["scale_claim"] == "measured"
    for phase in (
        "initialization",
        "evolution",
        "migration",
        "observation",
        "checkpoint_write",
        "checkpoint_restore",
        "resume",
    ):
        assert report["phases"][phase]["ok"] is True, phase
    assert report["checkpoint"]["size_bytes"] > 0
    assert report["phases"]["checkpoint_write"]["validated"] is True
    assert report["phases"]["checkpoint_restore"]["identity_match"] is True
    assert (
        report["checkpoint"]["resume_generation"]
        == report["phases"]["evolution"]["generation"] + 1
    )
    assert report["observation"]["total_organisms"] == report["requested_total_organisms"]
    assert report["throughput"]["is_estimate"] is True
    assert report["throughput"]["confirmed_evaluations"] is None
    assert report["organisms_per_second_estimate"] > 0
    assert "initialization" in report["timings_s"]
    json.dumps(report)


def test_migration_timing_uses_real_boundary(qual, tmp_path):
    report = qual.run_qualification(
        "smoke",
        device="cpu",
        seed=9,
        checkpoint_dir=str(tmp_path / "ck_mig"),
    )
    assert report["status"] == "completed"
    assert report["migration"]["timing_boundary"] == "Ecosystem._migrate"
    assert report["migration"]["timed_calls"] >= 1
    assert report["migration"]["total_duration_s"] >= 0.0
    assert isinstance(report["migration"]["durations_s"], list)


def test_throughput_labeled_as_estimate(qual, tmp_path):
    report = qual.run_qualification(
        "smoke",
        device="cpu",
        seed=13,
        checkpoint_dir=str(tmp_path / "ck_tp"),
    )
    assert report["status"] == "completed"
    tp = report["throughput"]
    assert tp["is_estimate"] is True
    assert tp["confirmed_evaluations"] is None
    assert "estimate" in tp["metric"] or tp["is_estimate"]
    assert "not a confirmed" in tp["definition"].lower() or "not a confirmed" in tp["definition"]


def test_max_organisms_safeguard_skips(qual, tmp_path):
    report = qual.run_qualification(
        "smoke",
        device="cpu",
        seed=1,
        checkpoint_dir=str(tmp_path / "ck"),
        max_organisms=10,
    )
    assert report["status"] == "skipped"
    assert report["measured"] is False
    assert report["scale_claim"] == "target_only"
    assert "exceeds" in report["reason"]


def test_api_workstation_requires_allow(qual, tmp_path):
    denied = qual.run_qualification(
        "workstation",
        device="cpu",
        seed=2,
        checkpoint_dir=str(tmp_path / "ck_ws"),
        allow_workstation=False,
    )
    assert denied["status"] == "skipped"
    assert denied["measured"] is False
    assert "allow_workstation" in denied["reason"]


def test_checkpoint_resume_identity(qual, tmp_path):
    report = qual.run_qualification(
        "smoke",
        device="cpu",
        seed=11,
        checkpoint_dir=str(tmp_path / "ck2"),
    )
    assert report["status"] == "completed"
    ck_path = Path(report["checkpoint"]["write_path"])
    assert ck_path.exists()
    assert ck_path.stat().st_size > 0
    assert report["checkpoint"]["resume_organisms"] >= 1


def test_cli_smoke_exit_zero(qual, tmp_path):
    out = tmp_path / "report.json"
    code = qual.main(
        [
            "--profile",
            "smoke",
            "--device",
            "cpu",
            "--seed",
            "3",
            "--checkpoint-dir",
            str(tmp_path / "cli_ck"),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    data = json.loads(out.read_text())
    assert data["status"] == "completed"
    assert data["measured"] is True


def test_cli_workstation_requires_allow(qual, tmp_path):
    out = tmp_path / "ws.json"
    code = qual.main(
        [
            "--profile",
            "workstation",
            "--out",
            str(out),
        ]
    )
    assert code == 2
    data = json.loads(out.read_text())
    assert data["status"] == "skipped"
    assert data["measured"] is False
    assert data["scale_claim"] == "target_only"

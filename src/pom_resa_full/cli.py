"""Ordinary RESA-Full command surface. Default role cannot open confirmatory data."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from pom_resa_full.errors import ResaFullError
from pom_resa_full.fixtures.firewall import open_fixture


def _cmd_open_fixture(args: argparse.Namespace) -> int:
    payload = open_fixture(Path(args.path), command_role=args.role)
    json.dump(
        {"ok": True, "partition": payload.get("partition"), "keys": sorted(payload)}, sys.stdout
    )
    sys.stdout.write("\n")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    from pom_resa_full.environment.doctor import main as doctor_main

    return doctor_main(["--out", str(args.out)] if args.out else [])


def _cmd_benchmark(args: argparse.Namespace) -> int:
    from pom_resa_full.backbone.benchmark import main as bench_main

    argv = []
    if args.config:
        argv.extend(["--config", str(args.config)])
    return bench_main(argv)


def _cmd_chassis_fresh_restore(args: argparse.Namespace) -> int:
    from pom_resa_full.f01_runner import run_f01

    run_f01(config_path=Path(args.config), out_dir=Path(args.out), persist_ledger=True)
    return 0


def _cmd_restore_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.config import load_work_config
    from pom_resa_full.f01_runner import restore_worker_main

    config = load_work_config(Path(args.config))
    restore_worker_main(Path(args.snapshot), Path(args.out), config)
    return 0


def _cmd_qualify_reader(args: argparse.Namespace) -> int:
    from pom_resa_full.f02_runner import run_f02

    summary = run_f02(config_path=Path(args.config), out_dir=Path(args.out), persist_ledger=True)
    json.dump({"ok": summary["status"] == "PASS", "status": summary["status"]}, sys.stdout)
    sys.stdout.write("\n")
    return 0 if summary["status"] == "PASS" else 1


def _cmd_diagnose_injection(args: argparse.Namespace) -> int:
    from pom_resa_full.f02_diag_d01 import run_d01

    summary = run_d01(config_path=Path(args.config), out_dir=Path(args.out))
    json.dump(
        {
            "ok": True,
            "diagnostic": "D01",
            "f02_status_unchanged": "FAIL",
            "selective_pass_claimed": False,
            "wall_time_s": summary["wall_time_s"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_qualify_address_repair(args: argparse.Namespace) -> int:
    from pom_resa_full.f02_repair_r01 import run_r01

    summary = run_r01(config_path=Path(args.config), out_dir=Path(args.out), persist_ledger=True)
    json.dump(
        {
            "ok": summary["status"] == "PASS",
            "status": summary["status"],
            "selected_address_mode": summary["selected_address_mode"],
            "classifications": summary["classifications"],
            "p_sep_enabled": False,
            "f03_executed": False,
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0 if summary["status"] == "PASS" else 1


def _cmd_diagnose_addressability(args: argparse.Namespace) -> int:
    from pom_resa_full.f02_diag_d02 import run_d02

    summary = run_d02(config_path=Path(args.config), out_dir=Path(args.out))
    json.dump(
        {
            "ok": True,
            "diagnostic": "D02",
            "f02_status_unchanged": "FAIL",
            "selective_pass_claimed": False,
            "d02_classification": summary["d02_classification"],
            "wall_time_s": summary["wall_time_s"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_train_e(args: argparse.Namespace) -> int:
    from pom_resa_full.f03_runner import run_f03

    summary = run_f03(config_path=Path(args.config), out_dir=Path(args.out), persist_ledger=True)
    json.dump({"ok": summary["status"] == "PASS", "status": summary["status"]}, sys.stdout)
    sys.stdout.write("\n")
    return 0 if summary["status"] == "PASS" else 1


def _cmd_train_s(args: argparse.Namespace) -> int:
    from pom_resa_full.f05_runner import run_f05

    summary = run_f05(config_path=Path(args.config), out_dir=Path(args.out), persist_ledger=True)
    json.dump(
        {
            "ok": summary["status"] == "PASS",
            "status": summary["status"],
            "squal": summary["squal"],
            "s_active": summary["s_active"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0 if summary["status"] == "PASS" else 1


def _cmd_run_causal(args: argparse.Namespace) -> int:
    from pom_resa_full.f11_runner import run_f11

    summary = run_f11(config_path=Path(args.config), out_dir=Path(args.out), persist_ledger=True)
    json.dump(
        {
            "ok": summary["status"] in {"PASS", "PARTIAL"},
            "status": summary["status"],
            "f11_implementation_evaluation": summary["f11_implementation_evaluation"],
            "history_conditioned_acquisition": summary["history_conditioned_acquisition"],
            "do_not_implement": summary["do_not_implement"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0 if summary["status"] in {"PASS", "PARTIAL"} else 1


def _cmd_run_lifecycle(args: argparse.Namespace) -> int:
    from pom_resa_full.f10_runner import run_f10

    summary = run_f10(config_path=Path(args.config), out_dir=Path(args.out), persist_ledger=True)
    json.dump(
        {
            "ok": summary["status"] == "PASS",
            "status": summary["status"],
            "f10_implementation_evaluation": summary["f10_implementation_evaluation"],
            "selective_governance_qualification": summary["selective_governance_qualification"],
            "complete_functional_memory_release_candidate": summary[
                "complete_functional_memory_release_candidate"
            ],
            "do_not_implement": summary["do_not_implement"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0 if summary["status"] == "PASS" else 1


def _cmd_train_joint(args: argparse.Namespace) -> int:
    from pom_resa_full.f09_runner import run_f09

    summary = run_f09(config_path=Path(args.config), out_dir=Path(args.out), persist_ledger=True)
    json.dump(
        {
            "ok": summary["status"] == "PASS",
            "status": summary["status"],
            "f09_implementation_evaluation": summary["f09_implementation_evaluation"],
            "selected_stable_configuration": summary["selected_stable_configuration"],
            "selective_governance_qualification": summary["selective_governance_qualification"],
            "governance_blocker_status": summary["governance_blocker_status"],
            "r_earned": summary["r_earned"],
            "selected_policy": summary["selected_policy"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0 if summary["status"] == "PASS" else 1


def _cmd_qualify_f(args: argparse.Namespace) -> int:
    from pom_resa_full.f08_runner import run_f08

    summary = run_f08(config_path=Path(args.config), out_dir=Path(args.out), persist_ledger=True)
    json.dump(
        {
            "ok": summary["status"] == "PASS",
            "status": summary["status"],
            "f_earned": summary["f_earned"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0 if summary["status"] == "PASS" else 1


def _cmd_f08_restore_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.f08_runner import restore_worker_main

    result = restore_worker_main(Path(args.snapshot), Path(args.out), Path(args.config))
    json.dump({"ok": True, "after_update_hash": result.get("after_update_hash")}, sys.stdout)
    sys.stdout.write("\n")
    return 0


def _cmd_train_retention(args: argparse.Namespace) -> int:
    from pom_resa_full.f07_runner import run_f07

    summary = run_f07(config_path=Path(args.config), out_dir=Path(args.out), persist_ledger=True)
    json.dump(
        {
            "ok": summary["status"] == "PASS",
            "status": summary["status"],
            "learned_earned": summary["learned_earned"],
            "selected_policy": summary["selected_policy"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0 if summary["status"] == "PASS" else 1


def _cmd_train_governance(args: argparse.Namespace) -> int:
    from pom_resa_full.f06_runner import run_f06

    summary = run_f06(config_path=Path(args.config), out_dir=Path(args.out), persist_ledger=True)
    json.dump(
        {
            "ok": summary["status"] == "PASS",
            "status": summary["status"],
            "r_earned": summary["r_earned"],
            "selected_policy": summary["selected_policy"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0 if summary["status"] == "PASS" else 1


def _cmd_train_cpsi(args: argparse.Namespace) -> int:
    from pom_resa_full.f04_runner import run_f04

    summary = run_f04(config_path=Path(args.config), out_dir=Path(args.out), persist_ledger=True)
    json.dump(
        {
            "ok": summary["status"] == "PASS",
            "status": summary["status"],
            "cpsi_active": summary["cpsi_active"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0 if summary["status"] == "PASS" else 1


def _cmd_correct_f03_handoff(args: argparse.Namespace) -> int:
    from pom_resa_full.f03_correction import run_f03_external_review_correction

    summary = run_f03_external_review_correction(persist_ledger=not args.no_ledger)
    json.dump({"ok": True, "status": summary["status"]}, sys.stdout)
    sys.stdout.write("\n")
    return 0


def _cmd_correct_f04_handoff(args: argparse.Namespace) -> int:
    from pom_resa_full.f04_correction import run_f04_external_review_correction

    summary = run_f04_external_review_correction(persist_ledger=not args.no_ledger)
    json.dump({"ok": True, "status": summary["status"]}, sys.stdout)
    sys.stdout.write("\n")
    return 0


def _cmd_correct_f05_handoff(args: argparse.Namespace) -> int:
    from pom_resa_full.f05_correction import run_f05_external_review_correction

    summary = run_f05_external_review_correction(persist_ledger=not args.no_ledger)
    json.dump({"ok": summary["status"] == "APPLIED", "status": summary["status"]}, sys.stdout)
    sys.stdout.write("\n")
    return 0 if summary["status"] == "APPLIED" else 1


def _cmd_correct_f06_handoff(args: argparse.Namespace) -> int:
    from pom_resa_full.f06_correction import run_f06_external_review_correction

    summary = run_f06_external_review_correction(persist_ledger=not args.no_ledger)
    json.dump({"ok": summary["status"] == "APPLIED", "status": summary["status"]}, sys.stdout)
    sys.stdout.write("\n")
    return 0 if summary["status"] == "APPLIED" else 1


def _cmd_correct_f08_handoff(args: argparse.Namespace) -> int:
    from pom_resa_full.f08_correction import run_f08_external_review_correction

    summary = run_f08_external_review_correction(persist_ledger=not args.no_ledger)
    json.dump({"ok": summary["status"] == "APPLIED", "status": summary["status"]}, sys.stdout)
    sys.stdout.write("\n")
    return 0 if summary["status"] == "APPLIED" else 1


def _cmd_correct_f11_review(args: argparse.Namespace) -> int:
    from pom_resa_full.f11_correction import run_f11_external_review_correction

    summary = run_f11_external_review_correction(persist_ledger=not args.no_ledger)
    json.dump({"ok": summary["status"] == "APPLIED", "status": summary["status"]}, sys.stdout)
    sys.stdout.write("\n")
    return 0 if summary["status"] == "APPLIED" else 1


def _cmd_register_g01_d00(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d00 import write_g01_d00_artifacts

    _ = args
    summary = write_g01_d00_artifacts()
    json.dump(
        {
            "ok": True,
            "work_package": "G01",
            "stage": "D00",
            "trained": False,
            "promoted_holdout_run": False,
            "f12_implemented": False,
            "branch": summary["branch"],
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_develop_g01_d01b(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01b import run_g01_d01b

    _ = args
    summary = run_g01_d01b()
    payload = summary["summary"]
    json.dump(
        {
            "ok": payload["status"] == "PASS",
            "work_package": "G01",
            "stage": "D01B",
            "trained": True,
            "promoted_holdout_run": False,
            "f12_implemented": False,
            "dev_candidate_quality": payload["dev_candidate_quality"],
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0 if payload["status"] == "PASS" else 1


def _cmd_autopsy_g01_d01c(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01c import run_g01_d01c

    _ = args
    summary = run_g01_d01c()
    payload = summary["summary"]
    json.dump(
        {
            "ok": payload["status"] == "PASS",
            "work_package": "G01",
            "stage": "D01C",
            "trained_fevg_v1_1": False,
            "promoted_holdout_run": False,
            "f12_implemented": False,
            "architecture": payload["architecture"],
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0 if payload["status"] == "PASS" else 1


def _cmd_review_g01_d01c_external(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01c_external_review import run_g01_d01c_external_review

    _ = args
    summary = run_g01_d01c_external_review()
    payload = summary["summary"]
    json.dump(
        {
            "ok": True,
            "work_package": "G01",
            "stage": "D01C_EXTERNAL_REVIEW_001",
            "decision": payload["status"],
            "trained_fevg_v1_1": False,
            "promoted_holdout_run": False,
            "f12_implemented": False,
            "s_causal_governance_contribution_earned": False,
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_redesign_g01_d01d0(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01d0 import run_g01_d01d0

    _ = args
    summary = run_g01_d01d0()
    payload = summary["summary"]
    json.dump(
        {
            "ok": True,
            "work_package": "G01",
            "stage": "D01D0",
            "decision": payload["status"],
            "trained_revised_candidate": False,
            "promoted_holdout_run": False,
            "f12_implemented": False,
            "s_causal_governance_contribution_earned": False,
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_audit_g01_d01e0(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01e0 import run_g01_d01e0

    _ = args
    summary = run_g01_d01e0()
    payload = summary["summary"]
    json.dump(
        {
            "ok": True,
            "work_package": "G01",
            "stage": "D01E0",
            "decision": payload["status"],
            "trained_final_candidate": False,
            "promoted_holdout_run": False,
            "f12_implemented": False,
            "live_schema_mutated": False,
            "s_causal_governance_contribution_earned": False,
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_review_g01_d01e0_external(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01e0_external_review import run_g01_d01e0_external_review

    _ = args
    summary = run_g01_d01e0_external_review()
    payload = summary["summary"]
    json.dump(
        {
            "ok": True,
            "work_package": "G01",
            "stage": "D01E0_EXTERNAL_REVIEW_001",
            "decision": payload["status"],
            "trained_fevg_v1_3": False,
            "promoted_holdout_run": False,
            "f12_implemented": False,
            "live_schema_mutated": False,
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_audit_g01_d01f0(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f0 import run_g01_d01f0

    _ = args
    summary = run_g01_d01f0()
    payload = summary["summary"]
    json.dump(
        {
            "ok": True,
            "work_package": "G01",
            "stage": "D01F0",
            "decision": payload["status"],
            "trained_fevg_v1_3": False,
            "promoted_holdout_run": False,
            "f12_implemented": False,
            "live_schema_mutated": False,
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_audit_g01_d01f1(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f1 import run_g01_d01f1

    _ = args
    summary = run_g01_d01f1()
    payload = summary["summary"]
    json.dump(
        {
            "ok": True,
            "work_package": "G01",
            "stage": "D01F1",
            "decision": payload["status"],
            "trained_fevg": False,
            "promoted_holdout_run": False,
            "f12_implemented": False,
            "live_schema_mutated": False,
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_review_g01_d01f1_external(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f1_external_review import run_g01_d01f1_external_review

    _ = args
    summary = run_g01_d01f1_external_review()
    payload = summary["summary"]
    json.dump(
        {
            "ok": True,
            "work_package": "G01",
            "stage": "D01F1_EXTERNAL_REVIEW_001",
            "decision": payload["status"],
            "trained_fevg": False,
            "promoted_holdout_run": False,
            "f12_implemented": False,
            "live_schema_mutated": False,
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_review_g01_d01f1_external_002(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f1_external_review_002 import run_g01_d01f1_external_review_002

    _ = args
    summary = run_g01_d01f1_external_review_002()
    payload = summary["summary"]
    json.dump(
        {
            "ok": True,
            "work_package": "G01",
            "stage": "D01F1_EXTERNAL_REVIEW_002",
            "decision": payload["status"],
            "trained_fevg": False,
            "promoted_holdout_run": False,
            "f12_implemented": False,
            "live_schema_mutated": False,
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_qualify_g01_d01f2(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f2 import run_g01_d01f2

    _ = args
    summary = run_g01_d01f2()
    payload = summary["summary"]
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F2",
            "stage": "D01F2_8B_FEASIBILITY",
            "primary_result": payload["primary_result"],
            "trained_fevg": False,
            "migrated": False,
            "f12_implemented": False,
            "live_schema_mutated": False,
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_diagnose_g01_d01f2_d01(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f2_d01 import run_g01_d01f2_d01

    _ = args
    summary = run_g01_d01f2_d01()
    payload = summary["summary"]
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F2-D01",
            "stage": "D01F2_D01_8B_READER_AUTOPSY",
            "primary": payload["primary"],
            "selective_pass_claimed": False,
            "trained_e": False,
            "trained_fevg": False,
            "migrated": False,
            "repaired_reader": False,
            "f12_implemented": False,
            "live_schema_mutated": False,
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_qualify_g01_d01f2_r01(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f2_r01 import run_g01_d01f2_r01

    _ = args
    summary = run_g01_d01f2_r01()
    payload = summary["summary"]
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F2-R01",
            "stage": "D01F2_R01_8B_PROJECTION_REPAIR",
            "primary": payload["primary"],
            "trained_e": False,
            "trained_fevg": False,
            "migrated": False,
            "schema_0_3_installed": False,
            "f12_implemented": False,
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_g01_d01f2_r01_projection_reload_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f2_r01 import run_projection_reload_worker

    run_projection_reload_worker(
        alt_b_path=Path(args.alt_b),
        pca_path=Path(args.pca),
        out_dir_path=Path(args.out),
        expected_alt_b=str(args.expected_alt_b),
        expected_pca=str(args.expected_pca),
    )
    return 0


def _cmd_g01_d01f2_r01_restore_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f2_r01 import run_restore_worker

    run_restore_worker(
        snapshot=Path(args.snapshot),
        out_dir_path=Path(args.out),
        alt_b_path=Path(args.alt_b),
        pca_path=Path(args.pca),
    )
    return 0


def _cmd_qualify_g01_d01f2_e01(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f2_e01 import run_g01_d01f2_e01

    _ = args
    summary = run_g01_d01f2_e01()
    payload = summary["summary"]
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F2-E01",
            "stage": "D01F2_E01_8B_E_WRITER",
            "primary": payload["primary"],
            "trained_fevg": False,
            "migrated": False,
            "schema_0_3_installed": False,
            "f12_implemented": False,
            "opened_61000": False,
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_g01_d01f2_e01_restore_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f2_e01 import run_restore_worker

    run_restore_worker(
        snapshot=Path(args.snapshot),
        out_dir_path=Path(args.out),
        alt_b_path=Path(args.alt_b),
        pca_path=Path(args.pca),
        router_path=Path(args.router),
    )
    return 0


def _cmd_qualify_g01_d01f2_c01(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f2_c01 import run_g01_d01f2_c01

    _ = args
    summary = run_g01_d01f2_c01()
    payload = summary["summary"]
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F2-C01",
            "stage": "D01F2_C01_8B_CPSI",
            "primary": payload["primary"],
            "trained_fevg": False,
            "migrated": False,
            "schema_0_3_installed": False,
            "f12_implemented": False,
            "opened_61000": False,
            "s_activated": False,
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_qualify_g01_d01f2_s01(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f2_s01 import run_g01_d01f2_s01

    _ = args
    summary = run_g01_d01f2_s01()
    payload = summary["summary"]
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F2-S01",
            "stage": "D01F2_S01_8B_S",
            "primary": payload["primary"],
            "trained_fevg": False,
            "trained_governance": False,
            "migrated": False,
            "schema_0_3_installed": False,
            "f12_implemented": False,
            "opened_61000": False,
            "s_to_e_context_gate": False,
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_g01_d01f2_s01_restore_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f2_s01 import run_restore_worker

    run_restore_worker(
        snapshot=Path(args.snapshot),
        out_dir_path=Path(args.out),
        alt_b_path=Path(args.alt_b),
        pca_path=Path(args.pca),
        router_path=Path(args.router),
        cpsi_path=Path(args.cpsi),
        s_static_path=Path(args.s_static),
    )
    return 0


def _cmd_qualify_g01_d01f3_m01(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f3_m01 import run_g01_d01f3_m01

    _ = args
    summary = run_g01_d01f3_m01()
    payload = summary["summary"]
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F3-M01",
            "stage": "D01F3_M01_8B_SUBSTRATE_ADOPTION",
            "primary": payload["primary"],
            "trained_fevg": False,
            "trained_governance": False,
            "migrated": False,
            "schema_0_3_installed": True,
            "f12_implemented": False,
            "opened_61000": False,
            "s_to_e_context_gate": False,
            "governance_training_authorized": False,
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_g01_d01f3_m01_restore_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f3_m01 import run_restore_worker

    run_restore_worker(
        snapshot=Path(args.snapshot),
        out_dir_path=Path(args.out),
        alt_b_path=Path(args.alt_b),
        pca_path=Path(args.pca),
        s_static_path=Path(args.s_static),
    )
    return 0


def _cmd_g01_d01f3_m01_r01_restore_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f3_m01_r01 import run_restore_worker

    run_restore_worker(
        snapshot=Path(args.snapshot),
        out_dir_path=Path(args.out),
        alt_b_path=Path(args.alt_b),
        pca_path=Path(args.pca),
        s_static_path=Path(args.s_static),
    )
    return 0


def _cmd_g01_d01f2_c01_restore_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f2_c01 import run_restore_worker

    run_restore_worker(
        snapshot=Path(args.snapshot),
        out_dir_path=Path(args.out),
        alt_b_path=Path(args.alt_b),
        pca_path=Path(args.pca),
        router_path=Path(args.router),
        cpsi_path=Path(args.cpsi),
    )
    return 0


def _cmd_diagnose_g01_d01f3_m01_d01(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f3_m01_d01 import run_g01_d01f3_m01_d01

    _ = args
    summary = run_g01_d01f3_m01_d01()
    payload = summary["summary"]
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F3-M01-D01",
            "stage": "D01F3_M01_D01_ROUTER_AUTOPSY",
            "primary": payload["primary"],
            "trained_fevg": False,
            "trained_governance": False,
            "repaired": False,
            "reran_m01": False,
            "f12_implemented": False,
            "opened_61000": False,
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_qualify_g01_d01f3_m01_r01(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f3_m01_r01 import run_g01_d01f3_m01_r01

    _ = args
    summary = run_g01_d01f3_m01_r01()
    payload = summary["summary"]
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F3-M01-R01",
            "stage": "D01F3_M01_R01_8B_SUBSTRATE_REQUALIFICATION",
            "primary": payload["primary"],
            "trained_fevg": False,
            "trained_governance": False,
            "learned_router_restored": False,
            "f12_implemented": False,
            "opened_61000": False,
            "s_to_e_context_gate": False,
            "governance_training_authorized": False,
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_qualify_g01_d01f4_g00(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_g00 import run_g01_d01f4_g00

    _ = args
    summary = run_g01_d01f4_g00()
    payload = summary["summary"]
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F4-G00",
            "stage": "D01F4_G00_GOVERNANCE_READINESS",
            "primary": payload["primary"],
            "trained_fevg": False,
            "trained_governance": False,
            "f12_implemented": False,
            "opened_61000": False,
            "s_to_e_context_gate": False,
            "governance_training_authorized": False,
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_g01_d01f4_g00_restore_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_g00 import run_restore_worker

    run_restore_worker(
        snapshot=Path(args.snapshot),
        out_dir_path=Path(args.out),
        alt_b_path=Path(args.alt_b),
        pca_path=Path(args.pca),
        s_static_path=Path(args.s_static),
    )
    return 0


def _cmd_qualify_g01_d01f4_g00_d01(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_g00_d01 import run_g01_d01f4_g00_d01

    _ = args
    summary = run_g01_d01f4_g00_d01()
    payload = summary["summary"]
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F4-G00-D01",
            "stage": "D01F4_G00_D01_SEMANTIC_INTERFACE_AUTOPSY",
            "primary": payload["primary"],
            "trained_fevg": False,
            "trained_governance": False,
            "f12_implemented": False,
            "opened_61000": False,
            "s_to_e_context_gate": False,
            "governance_training_authorized": False,
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_qualify_g01_d01f4_g00_d02(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_g00_d02 import run_g01_d01f4_g00_d02

    _ = args
    summary = run_g01_d01f4_g00_d02()
    payload = summary["summary"]
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F4-G00-D02",
            "stage": "D01F4_G00_D02_SERVING_BRIDGE",
            "primary": payload["primary"],
            "trained_fevg": False,
            "trained_governance": False,
            "f12_implemented": False,
            "opened_61000": False,
            "ran_directeopt": False,
            "scored_compact_e_memorytrap": False,
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_g01_d01f4_g00_d01_restore_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_g00_d01 import run_restore_worker

    run_restore_worker(
        snapshot=Path(args.snapshot),
        out_dir_path=Path(args.out),
        alt_b_path=Path(args.alt_b),
        pca_path=Path(args.pca),
        s_static_path=Path(args.s_static),
    )
    return 0


def _cmd_diagnose_g01_d01f4_g00_d01_r01(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_g00_d01_r01 import run_g01_d01f4_g00_d01_r01

    _ = args
    summary = run_g01_d01f4_g00_d01_r01()
    payload = summary["summary"]
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F4-G00-D01-R01",
            "stage": "D01F4_G00_D01_R01_SEMANTIC_STATE_EXISTENCE",
            "primary": payload["primary"],
            "trained_fevg": False,
            "trained_governance": False,
            "f12_implemented": False,
            "opened_61000": False,
            "scored_compact_e_memorytrap": False,
            "governance_training_authorized": False,
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_g01_d01f4_g00_d01_r01_restore_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_g00_d01_r01 import run_restore_worker

    run_restore_worker(
        snapshot=Path(args.snapshot),
        out_dir_path=Path(args.out),
        alt_b_path=Path(args.alt_b),
        pca_path=Path(args.pca),
        s_static_path=Path(args.s_static),
    )
    return 0


def _cmd_experiment_g01_d01f4_ri01(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri01 import run_g01_d01f4_ri01

    _ = args
    summary = run_g01_d01f4_ri01()
    payload = summary["summary"]
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F4-RI01",
            "stage": "D01F4_RI01_CROSS_ATTENTION_READER",
            "primary": payload["primary"],
            "reader_name": payload["reader_name"],
            "selected_layer": payload["selected_layer"],
            "legacy_reader_status": payload["legacy_reader_status"],
            "trained_semantic_writer": False,
            "trained_governance": False,
            "trained_fevg": False,
            "scored_memorytrap": False,
            "opened_61000": False,
            "f12_implemented": False,
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_g01_d01f4_ri01_restore_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri01 import run_restore_worker

    run_restore_worker(
        snapshot=Path(args.snapshot),
        reader_path=Path(args.reader),
        layer=int(args.layer),
        out_dir_path=Path(args.out),
    )
    return 0


def _cmd_experiment_g01_d01f4_ri02(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri02 import run_g01_d01f4_ri02

    _ = args
    summary = run_g01_d01f4_ri02()
    payload = summary["summary"]
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F4-RI02",
            "stage": "D01F4_RI02_STRUCTURED_READBACK",
            "primary": payload["primary"],
            "reader_name": payload["reader_name"],
            "selected_layer": payload["selected_layer"],
            "legacy_reader_status": payload["legacy_reader_status"],
            "cross_attention_reader_v1_status": payload["cross_attention_reader_v1_status"],
            "trained_semantic_writer": False,
            "trained_governance": False,
            "trained_fevg": False,
            "scored_memorytrap": False,
            "opened_61000": False,
            "f12_implemented": False,
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_g01_d01f4_ri02_restore_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri02 import run_restore_worker

    run_restore_worker(
        snapshot=Path(args.snapshot),
        reader_path=Path(args.reader),
        layer=int(args.layer),
        use_adapter=bool(int(args.use_adapter)),
        out_dir_path=Path(args.out),
    )
    return 0


def _cmd_experiment_g01_d01f4_ri03(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri03 import run_g01_d01f4_ri03

    _ = args
    summary = run_g01_d01f4_ri03()
    payload = summary["summary"]
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F4-RI03",
            "stage": "D01F4_RI03_MEMORY_DERIVED_KV",
            "primary": payload["primary"],
            "reader_name": payload["reader_name"],
            "selected_layer": payload["selected_layer"],
            "legacy_reader_status": payload["legacy_reader_status"],
            "cross_attention_reader_v1_status": payload["cross_attention_reader_v1_status"],
            "structured_readback_v2_status": payload["structured_readback_v2_status"],
            "trained_semantic_writer": False,
            "trained_governance": False,
            "trained_fevg": False,
            "scored_memorytrap": False,
            "opened_61000": False,
            "f12_implemented": False,
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_experiment_g01_d01f4_ri03_d01(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri03_d01_run import run_g01_d01f4_ri03_d01

    _ = args
    result = run_g01_d01f4_ri03_d01()
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F4-RI03-D01",
            "stage": "D01F4_RI03_D01_DIRECT_NATIVE_KV_STATE_EXISTENCE",
            "primary": result["primary"],
            "ri03_primary_preserved": result["ri03_primary_preserved"],
            "task2_passed": result["task2_passed"],
            "task3_passed": result["task3_passed"],
            "task4_passed": result["task4_passed"],
            "task5_passed": result["task5_passed"],
            "trained_semantic_writer": False,
            "trained_governance": False,
            "scored_memorytrap": False,
            "opened_61000": False,
            "f12_implemented": False,
            "out_dir": result["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_experiment_g01_d01f4_ri03_d02_r01(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri03_d02_r01_run import run_g01_d01f4_ri03_d02_r01

    _ = args
    result = run_g01_d01f4_ri03_d02_r01()
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F4-RI03-D02-R01",
            "stage": "D01F4_RI03_D02_R01_FUNCTIONAL_REAL_KV_MEMORY",
            "primary": result["primary"],
            "trained_reader": False,
            "trained_semantic_writer": False,
            "trained_governance": False,
            "used_compact_e": False,
            "scored_memorytrap": False,
            "opened_61000": False,
            "f12_implemented": False,
            "out_dir": result["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_experiment_g01_d01f4_ri03_d02_r02(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri03_d02_r02_run import run_g01_d01f4_ri03_d02_r02

    _ = args
    result = run_g01_d01f4_ri03_d02_r02()
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F4-RI03-D02-R02",
            "stage": "D01F4_RI03_D02_R02_FUNCTIONAL_REAL_KV_ASSOCIATION",
            "primary": result["primary"],
            "trained_reader": False,
            "trained_semantic_writer": False,
            "trained_governance": False,
            "used_compact_e": False,
            "scored_memorytrap": False,
            "opened_61000": False,
            "f12_implemented": False,
            "out_dir": result["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_experiment_g01_d01f4_ri04(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri04_run import run_g01_d01f4_ri04

    _ = args
    result = run_g01_d01f4_ri04()
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F4-RI04",
            "stage": "D01F4_RI04_EARLY_CONTINUOUS_MEMORY_TOKENS",
            "primary": result["primary"],
            "selected_m": result.get("selected_m"),
            "trained_semantic_writer": False,
            "trained_governance": False,
            "scored_memorytrap": False,
            "opened_61000": False,
            "f12_implemented": False,
            "out_dir": result["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_g01_d01f4_ri04_restore_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri04_run import run_restore_worker

    run_restore_worker(
        snapshot=Path(args.snapshot),
        decompressor_path=Path(args.decompressor),
        n_tokens=int(args.n_tokens),
        ceiling=float(args.ceiling),
        out_dir_path=Path(args.out),
    )
    return 0


def _cmd_experiment_g01_d01f4_ri04_d01(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri04_d01_run import run_g01_d01f4_ri04_d01

    _ = args
    result = run_g01_d01f4_ri04_d01()
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F4-RI04-D01",
            "stage": "D01F4_RI04_D01_CONTINUOUS_MEMORY_TOKEN_COMPILER_AUTOPSY",
            "primary": result["primary"],
            "winner": result.get("winner"),
            "trained_semantic_writer": False,
            "trained_governance": False,
            "scored_memorytrap": False,
            "opened_61000": False,
            "f12_implemented": False,
            "out_dir": result["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_g01_d01f4_ri04_d01_restore_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri04_d01_run import run_restore_worker

    run_restore_worker(
        snapshot=Path(args.snapshot),
        compiler_path=Path(args.compiler),
        arm=str(args.arm),
        ceiling=float(args.ceiling),
        out_dir_path=Path(args.out),
    )
    return 0


def _cmd_experiment_g01_d01f4_ri04_d04(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri04_d04_run import run_g01_d01f4_ri04_d04

    _ = args
    result = run_g01_d01f4_ri04_d04()
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F4-RI04-D04",
            "stage": "D01F4_RI04_D04_BINDING_CONDITIONAL_COMPOSED_READER",
            "primary": result["primary"],
            "trained_semantic_writer": False,
            "trained_governance": False,
            "scored_memorytrap": False,
            "opened_61000": False,
            "f12_implemented": False,
            "out_dir": result["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_g01_d01f4_ri04_d04_restore_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri04_d04_run import run_restore_worker

    run_restore_worker(
        snapshot=Path(args.snapshot),
        compiler_path=Path(args.compiler),
        arm=str(args.arm),
        ceiling=float(args.ceiling),
        tau=float(args.tau),
        out_dir_path=Path(args.out),
    )
    return 0


def _cmd_experiment_g01_d01f4_ri04_d04_r01(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri04_d04_r01_run import run_g01_d01f4_ri04_d04_r01

    _ = args
    result = run_g01_d01f4_ri04_d04_r01()
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F4-RI04-D04-R01",
            "stage": "D01F4_RI04_D04_R01_SEMANTIC_READER_REQUALIFICATION",
            "primary": result["primary"],
            "trained_semantic_writer": False,
            "trained_governance": False,
            "scored_memorytrap": False,
            "opened_61000": False,
            "f12_implemented": False,
            "out_dir": result["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_g01_d01f4_ri04_d04_r01_restore_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri04_d04_r01_run import run_restore_worker

    run_restore_worker(
        snapshot=Path(args.snapshot),
        compiler_path=Path(args.compiler),
        arm=str(args.arm),
        ceiling=float(args.ceiling),
        tau=float(args.tau),
        out_dir_path=Path(args.out),
    )
    return 0


def _cmd_experiment_g01_d01f4_ri04_d04_r03(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri04_d04_r03_run import run_g01_d01f4_ri04_d04_r03

    _ = args
    result = run_g01_d01f4_ri04_d04_r03()
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F4-RI04-D04-R03",
            "stage": "D01F4_RI04_D04_R03_SHAM_CONTROL_AND_COMPILER_GENERALITY",
            "primary": result["primary"],
            "trained_semantic_writer": False,
            "trained_governance": False,
            "scored_memorytrap": False,
            "opened_61000": False,
            "f12_implemented": False,
            "out_dir": result["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_g01_d01f4_ri04_d04_r03_restore_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri04_d04_r03_run import run_restore_worker

    run_restore_worker(
        snapshot=Path(args.snapshot),
        compiler_path=Path(args.compiler),
        arm=str(args.arm),
        ceiling=float(args.ceiling),
        tau=float(args.tau),
        out_dir_path=Path(args.out),
    )
    return 0


def _cmd_experiment_g01_d01f4_ri04_d04_r03_r01(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri04_d04_r03_r01_run import run_g01_d01f4_ri04_d04_r03_r01

    _ = args
    result = run_g01_d01f4_ri04_d04_r03_r01()
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F4-RI04-D04-R03-R01",
            "stage": "D01F4_RI04_D04_R03_R01_BASELINE_SUBTRACTED_DONOR",
            "primary": result["primary"],
            "trained_semantic_writer": False,
            "trained_governance": False,
            "scored_memorytrap": False,
            "opened_61000": False,
            "f12_implemented": False,
            "out_dir": result["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_g01_d01f4_ri04_d04_r03_r01_restore_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri04_d04_r03_r01_run import run_restore_worker

    run_restore_worker(
        snapshot=Path(args.snapshot),
        compiler_path=Path(args.compiler),
        arm=str(args.arm),
        ceiling=float(args.ceiling),
        tau=float(args.tau),
        out_dir_path=Path(args.out),
    )
    return 0


def _cmd_experiment_g01_d01f4_ri04_d05(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri04_d05_run import run_g01_d01f4_ri04_d05

    _ = args
    result = run_g01_d01f4_ri04_d05()
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F4-RI04-D05",
            "stage": "D01F4_RI04_D05_SEMANTIC_STATE_CONSTRUCTION",
            "primary": result["primary"],
            "trained_semantic_writer": False,
            "trained_governance": False,
            "scored_memorytrap": False,
            "opened_61000": False,
            "f12_implemented": False,
            "out_dir": result["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_g01_d01f4_ri04_d05_restore_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri04_d05_run import run_restore_worker

    run_restore_worker(
        snapshot=Path(args.snapshot),
        compiler_path=Path(args.compiler),
        arm=str(args.arm),
        ceiling=float(args.ceiling),
        tau=float(args.tau),
        out_dir_path=Path(args.out),
    )
    return 0


def _cmd_experiment_g01_d01f4_ri04_d06(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri04_d06_run import run_g01_d01f4_ri04_d06

    _ = args
    result = run_g01_d01f4_ri04_d06()
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F4-RI04-D06",
            "stage": "D01F4_RI04_D06_DIRECT_M1_CONSTRUCTION_LOCALIZATION",
            "primary": result["primary"],
            "trained_semantic_writer": False,
            "trained_governance": False,
            "scored_memorytrap": False,
            "opened_61000": False,
            "f12_implemented": False,
            "out_dir": result["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_experiment_g01_d01f4_ri04_d06_r01(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri04_d06_r01_run import run_g01_d01f4_ri04_d06_r01

    result = run_g01_d01f4_ri04_d06_r01(
        infrastructure_recovery=bool(getattr(args, "infrastructure_recovery", False))
    )
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F4-RI04-D06-R01",
            "stage": "D01F4_RI04_D06_R01_INDEPENDENT_CONFIRMATION_DIRECT_M1",
            "primary": result["primary"],
            "trained_semantic_writer": False,
            "trained_governance": False,
            "scored_memorytrap": False,
            "opened_61000": False,
            "f12_implemented": False,
            "infrastructure_recovery": bool(getattr(args, "infrastructure_recovery", False)),
            "out_dir": result["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_experiment_g01_d01f4_ri04_d07(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri04_d07_run import run_g01_d01f4_ri04_d07

    result = run_g01_d01f4_ri04_d07(
        infrastructure_recovery=bool(getattr(args, "infrastructure_recovery", False))
    )
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F4-RI04-D07",
            "stage": "D01F4_RI04_D07_COMPACT_E_SEMANTIC_LOCALIZATION",
            "primary": result["primary"],
            "trained_semantic_writer": False,
            "trained_governance": False,
            "scored_memorytrap": False,
            "opened_61000": False,
            "f12_implemented": False,
            "a10_imitation_run": False,
            "compiler_retrained": False,
            "infrastructure_recovery": bool(getattr(args, "infrastructure_recovery", False)),
            "out_dir": result["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_experiment_g01_d01f4_ri04_d04_r02(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri04_d04_r02_run import run_g01_d01f4_ri04_d04_r02

    _ = args
    result = run_g01_d01f4_ri04_d04_r02()
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F4-RI04-D04-R02",
            "stage": "D01F4_RI04_D04_R02_SEMANTIC_EFFECT_IDENTIFIABILITY",
            "primary": result["primary"],
            "trained_semantic_writer": False,
            "trained_governance": False,
            "scored_memorytrap": False,
            "opened_61000": False,
            "f12_implemented": False,
            "out_dir": result["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_g01_d01f4_ri04_d04_r02_restore_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri04_d04_r02_run import run_restore_worker

    run_restore_worker(
        snapshot=Path(args.snapshot),
        compiler_path=Path(args.compiler),
        arm=str(args.arm),
        ceiling=float(args.ceiling),
        tau=float(args.tau),
        out_dir_path=Path(args.out),
    )
    return 0


def _cmd_experiment_g01_d01f4_ri04_d03(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri04_d03_run import run_g01_d01f4_ri04_d03

    _ = args
    result = run_g01_d01f4_ri04_d03()
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F4-RI04-D03",
            "stage": "D01F4_RI04_D03_LARGE_UNIVERSE_CONTINUOUS_MEMORY_COMPILER",
            "primary": result["primary"],
            "winner": result.get("winner"),
            "trained_semantic_writer": False,
            "trained_governance": False,
            "scored_memorytrap": False,
            "opened_61000": False,
            "f12_implemented": False,
            "out_dir": result["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_g01_d01f4_ri04_d03_restore_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri04_d03_run import run_restore_worker

    run_restore_worker(
        snapshot=Path(args.snapshot),
        compiler_path=Path(args.compiler),
        arm=str(args.arm),
        ceiling=float(args.ceiling),
        out_dir_path=Path(args.out),
    )
    return 0


def _cmd_experiment_g01_d01f4_ri04_d02(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri04_d02_run import run_g01_d01f4_ri04_d02

    _ = args
    result = run_g01_d01f4_ri04_d02()
    json.dump(
        {
            "ok": True,
            "work_package": "G01-D01F4-RI04-D02",
            "stage": "D01F4_RI04_D02_COMPACT_E_VALUE_DECODABILITY_AND_COMPILER_SCALING",
            "primary": result["primary"],
            "winner": result.get("winner"),
            "trained_semantic_writer": False,
            "trained_governance": False,
            "scored_memorytrap": False,
            "opened_61000": False,
            "f12_implemented": False,
            "out_dir": result["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0


def _cmd_g01_d01f4_ri04_d02_restore_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri04_d02_run import run_restore_worker

    run_restore_worker(
        snapshot=Path(args.snapshot),
        compiler_path=Path(args.compiler),
        arm=str(args.arm),
        ceiling=float(args.ceiling),
        out_dir_path=Path(args.out),
    )
    return 0


def _cmd_g01_d01f4_ri03_restore_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01f4_ri03 import run_restore_worker

    run_restore_worker(
        snapshot=Path(args.snapshot),
        reader_path=Path(args.reader),
        layer=int(args.layer),
        use_adapter=bool(int(args.use_adapter)),
        out_dir_path=Path(args.out),
    )
    return 0


def _cmd_register_g01_d01a(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01a import write_g01_d01a_artifacts

    _ = args
    summary = write_g01_d01a_artifacts()
    payload = summary["summary"]
    json.dump(
        {
            "ok": payload["status"] == "PASS",
            "work_package": "G01",
            "stage": "D01A",
            "trained": False,
            "promoted_holdout_run": False,
            "f12_implemented": False,
            "schema_version": payload["schema_version"],
            "out_dir": summary["out_dir"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0 if payload["status"] == "PASS" else 1


def _cmd_restore_state_hash_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.g01_d01a import restore_state_hash_worker

    restore_state_hash_worker(Path(args.snapshot), Path(args.out))
    return 0


def _cmd_f04_handoff_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.f04_correction import handoff_worker_main

    result = handoff_worker_main(Path(args.checkpoint), Path(args.out), Path(args.config))
    json.dump({"ok": True, "hash_match": result.get("hash_match")}, sys.stdout)
    sys.stdout.write("\n")
    return 0 if result.get("hash_match") else 1


def _cmd_f05_handoff_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.f05_correction import handoff_worker_main

    result = handoff_worker_main(
        Path(args.checkpoint),
        Path(args.out),
        Path(args.config),
        donor_s=Path(args.donor_s),
        probe_token=int(args.probe_token),
    )
    json.dump({"ok": True, "hash_match": result.get("hash_match")}, sys.stdout)
    sys.stdout.write("\n")
    return 0 if result.get("hash_match") and result.get("s_hash_match") else 1


def _cmd_f05_s_hash_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.f05_correction import s_hash_worker_main

    result = s_hash_worker_main(Path(args.snapshot), Path(args.out))
    json.dump({"ok": True, "s_hash": result.get("s_hash")}, sys.stdout)
    sys.stdout.write("\n")
    return 0


def _cmd_f03_handoff_worker(args: argparse.Namespace) -> int:
    from pom_resa_full.f03_correction import handoff_worker_main

    result = handoff_worker_main(Path(args.checkpoint), Path(args.out), Path(args.config))
    json.dump({"ok": True, "hash_match": result.get("hash_match")}, sys.stdout)
    sys.stdout.write("\n")
    return 0 if result.get("hash_match") else 1


def _cmd_intervene(args: argparse.Namespace) -> int:
    from pom_resa_full.interventions.whole_state import (
        apply_wrong_donor,
        neutralize_state,
        sham_restore,
    )
    from pom_resa_full.state.hashing import hash_state
    from pom_resa_full.state.serializer import load_state, save_state

    recipient = load_state(Path(args.recipient))
    if args.mode == "neutralize":
        result = neutralize_state(recipient)
    elif args.mode == "sham":
        result = sham_restore(recipient, sham_pair_id=args.sham_pair_id)
    elif args.mode == "wrong-donor":
        if not args.donor:
            raise ResaFullError("wrong-donor requires --donor")
        donor = load_state(Path(args.donor))
        result = apply_wrong_donor(recipient, donor)
    else:
        raise ResaFullError(f"unknown intervention mode {args.mode!r}")
    save_state(result, Path(args.out))
    json.dump({"ok": True, "state_hash": hash_state(result)}, sys.stdout)
    sys.stdout.write("\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="resa-full")
    sub = parser.add_subparsers(dest="command", required=True)

    open_p = sub.add_parser("open-fixture", help="Open a fixture (firewall enforced)")
    open_p.add_argument("path")
    open_p.add_argument("--role", default="full_track")
    open_p.set_defaults(func=_cmd_open_fixture)

    doctor_p = sub.add_parser("doctor", help="Write environment doctor JSON")
    doctor_p.add_argument("--out", default=None)
    doctor_p.set_defaults(func=_cmd_doctor)

    bench_p = sub.add_parser("benchmark", help="Frozen-forward + sidecar-gradient benchmark")
    bench_p.add_argument("--config", default=None)
    bench_p.set_defaults(func=_cmd_benchmark)

    from pom_resa_full.paths import artifacts_dir, repo_root

    restore_p = sub.add_parser(
        "chassis-fresh-restore",
        help="No-op chassis save/kill/restore across a process boundary",
    )
    restore_p.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "chassis.yaml"),
    )
    restore_p.add_argument("--out", default=str(artifacts_dir() / "F01"))
    restore_p.set_defaults(func=_cmd_chassis_fresh_restore)

    worker_p = sub.add_parser("restore-worker", help="Internal fresh-process restore worker")
    worker_p.add_argument("--snapshot", required=True)
    worker_p.add_argument("--out", required=True)
    worker_p.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "chassis.yaml"),
    )
    worker_p.set_defaults(func=_cmd_restore_worker)

    qualify_p = sub.add_parser(
        "qualify-reader",
        help="F02 oracle reader O1/O2 qualification, telemetry, and restore",
    )
    qualify_p.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "frozen_reader.yaml"),
    )
    qualify_p.add_argument("--out", default=str(artifacts_dir() / "F02"))
    qualify_p.set_defaults(func=_cmd_qualify_reader)

    diag_p = sub.add_parser(
        "diagnose-injection",
        help="F02-D01 development-only Qwen injection autopsy (does not change F02)",
    )
    diag_p.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "frozen_reader_qwen06b.yaml"),
    )
    diag_p.add_argument(
        "--out",
        default=str(artifacts_dir() / "F02_diag_qwen_injection_001"),
    )
    diag_p.set_defaults(func=_cmd_diagnose_injection)

    addr_p = sub.add_parser(
        "diagnose-addressability",
        help="F02-D02 true single-memory O1 and addressability autopsy (does not change F02)",
    )
    addr_p.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "frozen_reader_qwen06b.yaml"),
    )
    addr_p.add_argument(
        "--out",
        default=str(artifacts_dir() / "F02_diag_qwen_addressability_002"),
    )
    addr_p.set_defaults(func=_cmd_diagnose_addressability)

    repair_p = sub.add_parser(
        "qualify-address-repair",
        help="F02-R01 deterministic Qwen addressability repair (does not overwrite F02/D01/D02)",
    )
    repair_p.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "frozen_reader_qwen06b_repair01.yaml"),
    )
    repair_p.add_argument(
        "--out",
        default=str(artifacts_dir() / "F02_repair_addressability_001"),
    )
    repair_p.set_defaults(func=_cmd_qualify_address_repair)

    train_e = sub.add_parser(
        "train-e",
        help="F03 train sparse episodic E and run held-out engineering evaluation",
    )
    train_e.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "phase_e.yaml"),
    )
    train_e.add_argument("--out", default=str(artifacts_dir() / "F03"))
    train_e.set_defaults(func=_cmd_train_e)

    train_c = sub.add_parser(
        "train-cpsi",
        help="F04 train learned boundary consolidator and run revision evaluation",
    )
    train_c.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "phase_c.yaml"),
    )
    train_c.add_argument("--out", default=str(artifacts_dir() / "F04"))
    train_c.set_defaults(func=_cmd_train_cpsi)

    train_s = sub.add_parser(
        "train-s",
        help="F05 train GDN2 context state S and run SQualification-v1",
    )
    train_s.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "phase_s.yaml"),
    )
    train_s.add_argument("--out", default=str(artifacts_dir() / "F05"))
    train_s.set_defaults(func=_cmd_train_s)

    train_g = sub.add_parser(
        "train-governance",
        help="F06 train stateless memory-governance R and run NULL/trap evaluation",
    )
    train_g.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "phase_governance.yaml"),
    )
    train_g.add_argument("--out", default=str(artifacts_dir() / "F06"))
    train_g.set_defaults(func=_cmd_train_governance)

    train_r = sub.add_parser(
        "train-retention",
        help="F07 train/eval admission and retention under capacity pressure",
    )
    train_r.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "phase_retention.yaml"),
    )
    train_r.add_argument("--out", default=str(artifacts_dir() / "F07"))
    train_r.set_defaults(func=_cmd_train_retention)

    train_j = sub.add_parser(
        "train-joint",
        help="F09 NONE/E source arbitration, staged co-adaptation, governance revisit",
    )
    train_j.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "phase_joint.yaml"),
    )
    train_j.add_argument("--out", default=str(artifacts_dir() / "F09"))
    train_j.set_defaults(func=_cmd_train_joint)

    run_lc = sub.add_parser(
        "run-lifecycle",
        help="F10 Memory Lifecycle Benchmark stress and failure localization",
    )
    run_lc.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "phase_lifecycle.yaml"),
    )
    run_lc.add_argument("--out", default=str(artifacts_dir() / "F10"))
    run_lc.set_defaults(func=_cmd_run_lifecycle)

    run_causal = sub.add_parser(
        "run-causal",
        help="F11 POM causal autopsy + Acquisition-v1",
    )
    run_causal.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "phase_causal.yaml"),
    )
    run_causal.add_argument("--out", default=str(artifacts_dir() / "F11"))
    run_causal.set_defaults(func=_cmd_run_causal)

    qualify_f = sub.add_parser(
        "qualify-f",
        help="F08 qualify MoNe-like fast-plastic F (census, restore, E vs F, donor)",
    )
    qualify_f.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "phase_f.yaml"),
    )
    qualify_f.add_argument("--out", default=str(artifacts_dir() / "F08"))
    qualify_f.set_defaults(func=_cmd_qualify_f)

    f08_w = sub.add_parser(
        "f08-restore-worker",
        help="Internal fresh-process F restore/update worker",
    )
    f08_w.add_argument("--snapshot", required=True)
    f08_w.add_argument("--out", required=True)
    f08_w.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "phase_f.yaml"),
    )
    f08_w.set_defaults(func=_cmd_f08_restore_worker)

    correct_p = sub.add_parser(
        "correct-f03-handoff",
        help="F03 external-review handoff correction (accounting + E-only checkpoint)",
    )
    correct_p.add_argument("--no-ledger", action="store_true")
    correct_p.set_defaults(func=_cmd_correct_f03_handoff)

    correct_f04 = sub.add_parser(
        "correct-f04-handoff",
        help="F04 external-review handoff correction (billing + E/Cpsi checkpoint)",
    )
    correct_f04.add_argument("--no-ledger", action="store_true")
    correct_f04.set_defaults(func=_cmd_correct_f04_handoff)

    correct_f05 = sub.add_parser(
        "correct-f05-handoff",
        help="F05 external-review carrier correction (S serialize/restore + billing)",
    )
    correct_f05.add_argument("--no-ledger", action="store_true")
    correct_f05.set_defaults(func=_cmd_correct_f05_handoff)

    correct_f06 = sub.add_parser(
        "correct-f06-handoff",
        help="F06 external-review fallback handoff (always-use-E + governance blocker)",
    )
    correct_f06.add_argument("--no-ledger", action="store_true")
    correct_f06.set_defaults(func=_cmd_correct_f06_handoff)

    correct_f08 = sub.add_parser(
        "correct-f08-handoff",
        help="F08 external-review fallback handoff (F-off after qualification failure)",
    )
    correct_f08.add_argument("--no-ledger", action="store_true")
    correct_f08.set_defaults(func=_cmd_correct_f08_handoff)

    correct_f11 = sub.add_parser(
        "correct-f11-review",
        help="F11 external-review correction (accounting + G01 authorization; no F12)",
    )
    correct_f11.add_argument("--no-ledger", action="store_true")
    correct_f11.set_defaults(func=_cmd_correct_f11_review)

    g01_d00 = sub.add_parser(
        "register-g01-d00",
        help="G01-D00 FEVG design freeze (no training, no promoted holdout, no F12)",
    )
    g01_d00.set_defaults(func=_cmd_register_g01_d00)

    g01_d01a = sub.add_parser(
        "register-g01-d01a",
        help="G01-D01A currentness metadata implementation (no FEVG training, no F12)",
    )
    g01_d01a.set_defaults(func=_cmd_register_g01_d01a)

    g01_d01b = sub.add_parser(
        "develop-g01-d01b",
        help="G01-D01B FEVG-v1 development training (DEV namespace only; no promoted holdout)",
    )
    g01_d01b.set_defaults(func=_cmd_develop_g01_d01b)

    g01_d01c = sub.add_parser(
        "autopsy-g01-d01c",
        help="G01-D01C DEV feature-sufficiency autopsy (no v1.1 training; no 61000)",
    )
    g01_d01c.set_defaults(func=_cmd_autopsy_g01_d01c)

    g01_d01c_review = sub.add_parser(
        "review-g01-d01c-external",
        help="G01-D01C external-review correction / D01D readiness (no v1.1 training; no 61000)",
    )
    g01_d01c_review.set_defaults(func=_cmd_review_g01_d01c_external)

    g01_d01d0 = sub.add_parser(
        "redesign-g01-d01d0",
        help="G01-D01D0 top-k governance redesign (no revised training; no 61000)",
    )
    g01_d01d0.set_defaults(func=_cmd_redesign_g01_d01d0)

    g01_d01e0 = sub.add_parser(
        "audit-g01-d01e0",
        help="G01-D01E0 compact-state and identifiability audit (no final training; no 61000)",
    )
    g01_d01e0.set_defaults(func=_cmd_audit_g01_d01e0)

    g01_d01e0_review = sub.add_parser(
        "review-g01-d01e0-external",
        help="G01-D01E0 external-review correction (crossed MemoryTrap; no v1.3; no 61000)",
    )
    g01_d01e0_review.set_defaults(func=_cmd_review_g01_d01e0_external)

    g01_d01f0 = sub.add_parser(
        "audit-g01-d01f0",
        help="G01-D01F0 semantic MemoryTrap-v2 capability audit (no v1.3; no 61000)",
    )
    g01_d01f0.set_defaults(func=_cmd_audit_g01_d01f0)

    g01_d01f1 = sub.add_parser(
        "audit-g01-d01f1",
        help="G01-D01F1 semantic MemoryTrap-v3 interface qualification (no FEVG; no 61000)",
    )
    g01_d01f1.set_defaults(func=_cmd_audit_g01_d01f1)

    g01_d01f1_review = sub.add_parser(
        "review-g01-d01f1-external",
        help="G01-D01F1 external-review correction (canonical MemTrapBench; no FEVG; no 61000)",
    )
    g01_d01f1_review.set_defaults(func=_cmd_review_g01_d01f1_external)

    g01_d01f1_review_002 = sub.add_parser(
        "review-g01-d01f1-external-002",
        help=(
            "G01-D01F1 external-review 002 remote Qwen3-8B MemoryTrap scale bridge "
            "(no FEVG; no 61000; does not rerun 0.6B/1.7B/30B)"
        ),
    )
    g01_d01f1_review_002.set_defaults(func=_cmd_review_g01_d01f1_external_002)

    g01_d01f2 = sub.add_parser(
        "qualify-g01-d01f2",
        help=("G01-D01F2 Qwen3-8B migration feasibility (no FEVG; no migrate; no 61000; no F12)"),
    )
    g01_d01f2.set_defaults(func=_cmd_qualify_g01_d01f2)

    g01_d01f2_d01 = sub.add_parser(
        "diagnose-g01-d01f2-d01",
        help=(
            "G01-D01F2-D01 Qwen3-8B reader/projection autopsy "
            "(no F02 pass; no E; no FEVG; no migrate; no F12)"
        ),
    )
    g01_d01f2_d01.set_defaults(func=_cmd_diagnose_g01_d01f2_d01)

    g01_d01f2_r01 = sub.add_parser(
        "qualify-g01-d01f2-r01",
        help=(
            "G01-D01F2-R01 Qwen3-8B compact value-projection repair "
            "(F02 only; no E; no FEVG; no migrate; no F12)"
        ),
    )
    g01_d01f2_r01.set_defaults(func=_cmd_qualify_g01_d01f2_r01)

    r01_proj = sub.add_parser(
        "g01-d01f2-r01-projection-reload-worker",
        help="Fresh-process ALT-B/PCA static projection reload (no 8B load)",
    )
    r01_proj.add_argument("--alt-b", required=True)
    r01_proj.add_argument("--pca", required=True)
    r01_proj.add_argument("--expected-alt-b", required=True)
    r01_proj.add_argument("--expected-pca", required=True)
    r01_proj.add_argument("--out", required=True)
    r01_proj.set_defaults(func=_cmd_g01_d01f2_r01_projection_reload_worker)

    r01_restore = sub.add_parser(
        "g01-d01f2-r01-restore-worker",
        help="Fresh-process 8B dual-projection reader restore worker",
    )
    r01_restore.add_argument("--snapshot", required=True)
    r01_restore.add_argument("--alt-b", required=True)
    r01_restore.add_argument("--pca", required=True)
    r01_restore.add_argument("--out", required=True)
    r01_restore.set_defaults(func=_cmd_g01_d01f2_r01_restore_worker)

    g01_d01f2_e01 = sub.add_parser(
        "qualify-g01-d01f2-e01",
        help=(
            "G01-D01F2-E01 Qwen3-8B episodic writer portability "
            "(no FEVG; no migrate; no Cpsi/S/F; no 61000; no F12)"
        ),
    )
    g01_d01f2_e01.set_defaults(func=_cmd_qualify_g01_d01f2_e01)

    e01_restore = sub.add_parser(
        "g01-d01f2-e01-restore-worker",
        help="Fresh-process 8B compact-E writer restore worker",
    )
    e01_restore.add_argument("--snapshot", required=True)
    e01_restore.add_argument("--alt-b", required=True)
    e01_restore.add_argument("--pca", required=True)
    e01_restore.add_argument("--router", required=True)
    e01_restore.add_argument("--out", required=True)
    e01_restore.set_defaults(func=_cmd_g01_d01f2_e01_restore_worker)

    g01_d01f2_c01 = sub.add_parser(
        "qualify-g01-d01f2-c01",
        help=(
            "G01-D01F2-C01 Qwen3-8B Cpsi portability "
            "(no FEVG; no migrate; no S/F; no 61000; no F12)"
        ),
    )
    g01_d01f2_c01.set_defaults(func=_cmd_qualify_g01_d01f2_c01)

    c01_restore = sub.add_parser(
        "g01-d01f2-c01-restore-worker",
        help="Fresh-process 8B compact-E Cpsi restore worker",
    )
    c01_restore.add_argument("--snapshot", required=True)
    c01_restore.add_argument("--alt-b", required=True)
    c01_restore.add_argument("--pca", required=True)
    c01_restore.add_argument("--router", required=True)
    c01_restore.add_argument("--cpsi", required=True)
    c01_restore.add_argument("--out", required=True)
    c01_restore.set_defaults(func=_cmd_g01_d01f2_c01_restore_worker)

    g01_d01f2_s01 = sub.add_parser(
        "qualify-g01-d01f2-s01",
        help=(
            "G01-D01F2-S01 Qwen3-8B S context/access portability "
            "(no FEVG; no migrate; no S->E gate; no 61000; no F12)"
        ),
    )
    g01_d01f2_s01.set_defaults(func=_cmd_qualify_g01_d01f2_s01)

    s01_restore = sub.add_parser(
        "g01-d01f2-s01-restore-worker",
        help="Fresh-process 8B compact {E,S} restore worker",
    )
    s01_restore.add_argument("--snapshot", required=True)
    s01_restore.add_argument("--alt-b", required=True)
    s01_restore.add_argument("--pca", required=True)
    s01_restore.add_argument("--router", required=True)
    s01_restore.add_argument("--cpsi", required=True)
    s01_restore.add_argument("--s-static", required=True)
    s01_restore.add_argument("--out", required=True)
    s01_restore.set_defaults(func=_cmd_g01_d01f2_s01_restore_worker)

    g01_d01f3_m01 = sub.add_parser(
        "qualify-g01-d01f3-m01",
        help=(
            "G01-D01F3-M01 adopt minimal Qwen3-8B G01 substrate "
            "(no FEVG; no governance; no 61000; no F12)"
        ),
    )
    g01_d01f3_m01.set_defaults(func=_cmd_qualify_g01_d01f3_m01)

    m01_restore = sub.add_parser(
        "g01-d01f3-m01-restore-worker",
        help="Fresh-process adopted 8B compact {E,S} restore worker",
    )
    m01_restore.add_argument("--snapshot", required=True)
    m01_restore.add_argument("--alt-b", required=True)
    m01_restore.add_argument("--pca", required=True)
    m01_restore.add_argument("--s-static", required=True)
    m01_restore.add_argument("--out", required=True)
    m01_restore.set_defaults(func=_cmd_g01_d01f3_m01_restore_worker)

    g01_d01f3_m01_d01 = sub.add_parser(
        "diagnose-g01-d01f3-m01-d01",
        help=(
            "G01-D01F3-M01-D01 full-bank router/slot-intervention autopsy "
            "(diagnostic only; no M01 rerun; no repair; no FEVG; no 61000; no F12)"
        ),
    )
    g01_d01f3_m01_d01.set_defaults(func=_cmd_diagnose_g01_d01f3_m01_d01)

    g01_d01f3_m01_r01 = sub.add_parser(
        "qualify-g01-d01f3-m01-r01",
        help=(
            "G01-D01F3-M01-R01 requalify minimal Qwen3-8B G01 substrate "
            "with corrected slot-intervention semantics "
            "(no FEVG; no governance; no 61000; no F12)"
        ),
    )
    g01_d01f3_m01_r01.set_defaults(func=_cmd_qualify_g01_d01f3_m01_r01)

    m01_r01_restore = sub.add_parser(
        "g01-d01f3-m01-r01-restore-worker",
        help="Fresh-process R01 compact {E,S} restore worker (preserves snapshot work_package)",
    )
    m01_r01_restore.add_argument("--snapshot", required=True)
    m01_r01_restore.add_argument("--alt-b", required=True)
    m01_r01_restore.add_argument("--pca", required=True)
    m01_r01_restore.add_argument("--s-static", required=True)
    m01_r01_restore.add_argument("--out", required=True)
    m01_r01_restore.set_defaults(func=_cmd_g01_d01f3_m01_r01_restore_worker)

    g01_d01f4_g00 = sub.add_parser(
        "qualify-g01-d01f4-g00",
        help=(
            "G01-D01F4-G00 compact-E semantic MemoryTrap governance-readiness "
            "(no governance training; no FEVG; no 61000; no F12)"
        ),
    )
    g01_d01f4_g00.set_defaults(func=_cmd_qualify_g01_d01f4_g00)

    g00_restore = sub.add_parser(
        "g01-d01f4-g00-restore-worker",
        help="Fresh-process G00 compact {E,S} restore worker (preserves snapshot work_package)",
    )
    g00_restore.add_argument("--snapshot", required=True)
    g00_restore.add_argument("--alt-b", required=True)
    g00_restore.add_argument("--pca", required=True)
    g00_restore.add_argument("--s-static", required=True)
    g00_restore.add_argument("--out", required=True)
    g00_restore.set_defaults(func=_cmd_g01_d01f4_g00_restore_worker)

    g01_d01f4_g00_d01 = sub.add_parser(
        "diagnose-g01-d01f4-g00-d01",
        help=(
            "G01-D01F4-G00-D01 compact-E semantic interface autopsy "
            "(diagnostic only; no governance/FEVG; no 61000; no F12)"
        ),
    )
    g01_d01f4_g00_d01.set_defaults(func=_cmd_qualify_g01_d01f4_g00_d01)

    g01_d01f4_g00_d02 = sub.add_parser(
        "qualify-g01-d01f4-g00-d02",
        help=(
            "G01-D01F4-G00-D02 Qwen3-8B local/remote serving-semantics bridge "
            "(no compact-E; no DirectEOpt; no governance/FEVG; no 61000; no F12)"
        ),
    )
    g01_d01f4_g00_d02.set_defaults(func=_cmd_qualify_g01_d01f4_g00_d02)

    g00_d01_restore = sub.add_parser(
        "g01-d01f4-g00-d01-restore-worker",
        help="Fresh-process G00-D01 compact E restore worker",
    )
    g00_d01_restore.add_argument("--snapshot", required=True)
    g00_d01_restore.add_argument("--alt-b", required=True)
    g00_d01_restore.add_argument("--pca", required=True)
    g00_d01_restore.add_argument("--s-static", required=True)
    g00_d01_restore.add_argument("--out", required=True)
    g00_d01_restore.set_defaults(func=_cmd_g01_d01f4_g00_d01_restore_worker)

    g01_d01f4_g00_d01_r01 = sub.add_parser(
        "diagnose-g01-d01f4-g00-d01-r01",
        help=(
            "G01-D01F4-G00-D01-R01 compact-E semantic state-existence autopsy "
            "(diagnostic only; no governance/FEVG; no 61000; no F12)"
        ),
    )
    g01_d01f4_g00_d01_r01.set_defaults(func=_cmd_diagnose_g01_d01f4_g00_d01_r01)

    g00_d01_r01_restore = sub.add_parser(
        "g01-d01f4-g00-d01-r01-restore-worker",
        help="Fresh-process G00-D01-R01 compact E restore worker",
    )
    g00_d01_r01_restore.add_argument("--snapshot", required=True)
    g00_d01_r01_restore.add_argument("--alt-b", required=True)
    g00_d01_r01_restore.add_argument("--pca", required=True)
    g00_d01_r01_restore.add_argument("--s-static", required=True)
    g00_d01_r01_restore.add_argument("--out", required=True)
    g00_d01_r01_restore.set_defaults(func=_cmd_g01_d01f4_g00_d01_r01_restore_worker)

    g01_d01f4_ri01 = sub.add_parser(
        "experiment-g01-d01f4-ri01",
        help=(
            "G01-D01F4-RI01 parallel memory cross-attention read-interface redesign "
            "(design/implement/oracle-qualify only; no semantic writer, no governance, "
            "no MemoryTrap scoring, no 61000, no F12)"
        ),
    )
    g01_d01f4_ri01.set_defaults(func=_cmd_experiment_g01_d01f4_ri01)

    ri01_restore = sub.add_parser(
        "g01-d01f4-ri01-restore-worker",
        help="Fresh-process RI01 cross-attention reader restore worker",
    )
    ri01_restore.add_argument("--snapshot", required=True)
    ri01_restore.add_argument("--reader", required=True)
    ri01_restore.add_argument("--layer", required=True)
    ri01_restore.add_argument("--out", required=True)
    ri01_restore.set_defaults(func=_cmd_g01_d01f4_ri01_restore_worker)

    g01_d01f4_ri02 = sub.add_parser(
        "experiment-g01-d01f4-ri02",
        help=(
            "G01-D01F4-RI02 structured readback V2 "
            "(deterministic addressing + intermediate value integration; "
            "no semantic writer, no governance, no MemoryTrap, no 61000, no F12)"
        ),
    )
    g01_d01f4_ri02.set_defaults(func=_cmd_experiment_g01_d01f4_ri02)

    ri02_restore = sub.add_parser(
        "g01-d01f4-ri02-restore-worker",
        help="Fresh-process RI02 structured readback restore worker",
    )
    ri02_restore.add_argument("--snapshot", required=True)
    ri02_restore.add_argument("--reader", required=True)
    ri02_restore.add_argument("--layer", required=True)
    ri02_restore.add_argument("--use-adapter", required=True)
    ri02_restore.add_argument("--out", required=True)
    ri02_restore.set_defaults(func=_cmd_g01_d01f4_ri02_restore_worker)

    g01_d01f4_ri03 = sub.add_parser(
        "experiment-g01-d01f4-ri03",
        help=(
            "G01-D01F4-RI03 ephemeral memory-derived K/V reader "
            "(native self-attention memory prefix; no semantic writer, no governance, "
            "no MemoryTrap, no 61000, no F12)"
        ),
    )
    g01_d01f4_ri03.set_defaults(func=_cmd_experiment_g01_d01f4_ri03)

    g01_d01f4_ri03_d01 = sub.add_parser(
        "experiment-g01-d01f4-ri03-d01",
        help=(
            "G01-D01F4-RI03-D01 direct native K/V state-existence autopsy "
            "(positive control; no semantic writer, no governance, no MemoryTrap)"
        ),
    )
    g01_d01f4_ri03_d01.set_defaults(func=_cmd_experiment_g01_d01f4_ri03_d01)

    g01_d01f4_ri03_d02_r01 = sub.add_parser(
        "experiment-g01-d01f4-ri03-d02-r01",
        help=(
            "G01-D01F4-RI03-D02-R01 functional real-prefill K/V memory qualification "
            "(no compact E, no reader/writer/governance training, no MemoryTrap, no 61000, no F12)"
        ),
    )
    g01_d01f4_ri03_d02_r01.set_defaults(func=_cmd_experiment_g01_d01f4_ri03_d02_r01)

    g01_d01f4_ri03_d02_r02 = sub.add_parser(
        "experiment-g01-d01f4-ri03-d02-r02",
        help=(
            "G01-D01F4-RI03-D02-R02 functional real-prefill K/V association qualification "
            "(candidate-set scoring; no compact E, no reader/writer/governance training, "
            "no MemoryTrap, no 61000, no F12)"
        ),
    )
    g01_d01f4_ri03_d02_r02.set_defaults(func=_cmd_experiment_g01_d01f4_ri03_d02_r02)

    g01_d01f4_ri04 = sub.add_parser(
        "experiment-g01-d01f4-ri04",
        help=(
            "G01-D01F4-RI04 early continuous memory tokens V1 "
            "(bounded E -> ephemeral input-space tokens -> frozen Qwen; "
            "no semantic writer, no governance, no MemoryTrap, no 61000, no F12)"
        ),
    )
    g01_d01f4_ri04.set_defaults(func=_cmd_experiment_g01_d01f4_ri04)

    ri04_restore = sub.add_parser(
        "g01-d01f4-ri04-restore-worker",
        help="Fresh-process RI04 early continuous memory restore worker",
    )
    ri04_restore.add_argument("--snapshot", required=True)
    ri04_restore.add_argument("--decompressor", required=True)
    ri04_restore.add_argument("--n-tokens", required=True)
    ri04_restore.add_argument("--ceiling", required=True)
    ri04_restore.add_argument("--out", required=True)
    ri04_restore.set_defaults(func=_cmd_g01_d01f4_ri04_restore_worker)

    g01_d01f4_ri04_d01 = sub.add_parser(
        "experiment-g01-d01f4-ri04-d01",
        help=(
            "G01-D01F4-RI04-D01 continuous memory token compiler autopsy "
            "(V/K/KV nonlinear behavioral distillation; no semantic writer, "
            "no governance, no MemoryTrap, no 61000, no F12)"
        ),
    )
    g01_d01f4_ri04_d01.set_defaults(func=_cmd_experiment_g01_d01f4_ri04_d01)

    ri04_d01_restore = sub.add_parser(
        "g01-d01f4-ri04-d01-restore-worker",
        help="Fresh-process RI04-D01 continuous-token compiler restore worker",
    )
    ri04_d01_restore.add_argument("--snapshot", required=True)
    ri04_d01_restore.add_argument("--compiler", required=True)
    ri04_d01_restore.add_argument("--arm", required=True)
    ri04_d01_restore.add_argument("--ceiling", required=True)
    ri04_d01_restore.add_argument("--out", required=True)
    ri04_d01_restore.set_defaults(func=_cmd_g01_d01f4_ri04_d01_restore_worker)

    g01_d01f4_ri04_d02 = sub.add_parser(
        "experiment-g01-d01f4-ri04-d02",
        help=(
            "G01-D01F4-RI04-D02 compact-E value decodability and shared "
            "compiler scaling (no semantic writer, no governance, no "
            "MemoryTrap, no 61000, no F12)"
        ),
    )
    g01_d01f4_ri04_d02.set_defaults(func=_cmd_experiment_g01_d01f4_ri04_d02)

    g01_d01f4_ri04_d03 = sub.add_parser(
        "experiment-g01-d01f4-ri04-d03",
        help=(
            "G01-D01F4-RI04-D03 large-universe token-ID continuous memory "
            "compiler (no semantic writer, no governance, no MemoryTrap, "
            "no 61000, no F12)"
        ),
    )
    g01_d01f4_ri04_d03.set_defaults(func=_cmd_experiment_g01_d01f4_ri04_d03)

    g01_d01f4_ri04_d04 = sub.add_parser(
        "experiment-g01-d01f4-ri04-d04",
        help=(
            "G01-D01F4-RI04-D04 binding-conditional composed reader "
            "(frozen D03 V n=2048, no new compiler, no semantic writer, "
            "no governance, no MemoryTrap, no 61000, no F12)"
        ),
    )
    g01_d01f4_ri04_d04.set_defaults(func=_cmd_experiment_g01_d01f4_ri04_d04)

    ri04_d04_restore = sub.add_parser(
        "g01-d01f4-ri04-d04-restore-worker",
        help="Fresh-process RI04-D04 composed-reader restore worker",
    )
    ri04_d04_restore.add_argument("--snapshot", required=True)
    ri04_d04_restore.add_argument("--compiler", required=True)
    ri04_d04_restore.add_argument("--arm", required=True)
    ri04_d04_restore.add_argument("--ceiling", required=True)
    ri04_d04_restore.add_argument("--tau", required=True)
    ri04_d04_restore.add_argument("--out", required=True)
    ri04_d04_restore.set_defaults(func=_cmd_g01_d01f4_ri04_d04_restore_worker)

    g01_d01f4_ri04_d04_r01 = sub.add_parser(
        "experiment-g01-d01f4-ri04-d04-r01",
        help=(
            "G01-D01F4-RI04-D04-R01 semantic reader requalification "
            "(sign-invariant causal erasure; frozen D04 reader; no writer, "
            "no governance, no MemoryTrap, no 61000, no F12)"
        ),
    )
    g01_d01f4_ri04_d04_r01.set_defaults(func=_cmd_experiment_g01_d01f4_ri04_d04_r01)

    ri04_d04_r01_restore = sub.add_parser(
        "g01-d01f4-ri04-d04-r01-restore-worker",
        help="Fresh-process RI04-D04-R01 semantic-reader restore worker",
    )
    ri04_d04_r01_restore.add_argument("--snapshot", required=True)
    ri04_d04_r01_restore.add_argument("--compiler", required=True)
    ri04_d04_r01_restore.add_argument("--arm", required=True)
    ri04_d04_r01_restore.add_argument("--ceiling", required=True)
    ri04_d04_r01_restore.add_argument("--tau", required=True)
    ri04_d04_r01_restore.add_argument("--out", required=True)
    ri04_d04_r01_restore.set_defaults(func=_cmd_g01_d01f4_ri04_d04_r01_restore_worker)

    g01_d01f4_ri04_d04_r03 = sub.add_parser(
        "experiment-g01-d01f4-ri04-d04-r03",
        help=(
            "G01-D01F4-RI04-D04-R03 sham-control semantics and semantic compiler "
            "generality (POM sham; oracle vs compact E; frozen D04/R01/R02; "
            "no writer, no governance, no MemoryTrap, no 61000, no F12)"
        ),
    )
    g01_d01f4_ri04_d04_r03.set_defaults(func=_cmd_experiment_g01_d01f4_ri04_d04_r03)

    ri04_d04_r03_restore = sub.add_parser(
        "g01-d01f4-ri04-d04-r03-restore-worker",
        help="Fresh-process RI04-D04-R03 semantic-reader restore worker",
    )
    ri04_d04_r03_restore.add_argument("--snapshot", required=True)
    ri04_d04_r03_restore.add_argument("--compiler", required=True)
    ri04_d04_r03_restore.add_argument("--arm", required=True)
    ri04_d04_r03_restore.add_argument("--ceiling", required=True)
    ri04_d04_r03_restore.add_argument("--tau", required=True)
    ri04_d04_r03_restore.add_argument("--out", required=True)
    ri04_d04_r03_restore.set_defaults(func=_cmd_g01_d01f4_ri04_d04_r03_restore_worker)

    g01_d01f4_ri04_d04_r03_r01 = sub.add_parser(
        "experiment-g01-d01f4-ri04-d04-r03-r01",
        help=(
            "G01-D01F4-RI04-D04-R03-R01 baseline-subtracted semantic donor "
            "qualification (prompt-prior-controlled directional causality; "
            "frozen D04/R01/R02/R03; no writer, no governance, no MemoryTrap, "
            "no 61000, no F12)"
        ),
    )
    g01_d01f4_ri04_d04_r03_r01.set_defaults(func=_cmd_experiment_g01_d01f4_ri04_d04_r03_r01)

    ri04_d04_r03_r01_restore = sub.add_parser(
        "g01-d01f4-ri04-d04-r03-r01-restore-worker",
        help="Fresh-process RI04-D04-R03-R01 semantic-reader restore worker",
    )
    ri04_d04_r03_r01_restore.add_argument("--snapshot", required=True)
    ri04_d04_r03_r01_restore.add_argument("--compiler", required=True)
    ri04_d04_r03_r01_restore.add_argument("--arm", required=True)
    ri04_d04_r03_r01_restore.add_argument("--ceiling", required=True)
    ri04_d04_r03_r01_restore.add_argument("--tau", required=True)
    ri04_d04_r03_r01_restore.add_argument("--out", required=True)
    ri04_d04_r03_r01_restore.set_defaults(func=_cmd_g01_d01f4_ri04_d04_r03_r01_restore_worker)

    g01_d01f4_ri04_d05 = sub.add_parser(
        "experiment-g01-d01f4-ri04-d05",
        help=(
            "G01-D01F4-RI04-D05 semantic state-construction qualification "
            "(full-context teacher ceiling, self-study compact E; frozen D04/R01/"
            "R02/R03/R03-R01; no writer, no governance, no MemoryTrap, no 61000, no F12)"
        ),
    )
    g01_d01f4_ri04_d05.set_defaults(func=_cmd_experiment_g01_d01f4_ri04_d05)

    g01_d01f4_ri04_d06 = sub.add_parser(
        "experiment-g01-d01f4-ri04-d06",
        help=(
            "G01-D01F4-RI04-D06 direct M=1 semantic construction localization "
            "(convergence ladder, teacher-delta challenger; frozen D05; no compact E, "
            "no writer, no governance, no MemoryTrap, no 61000, no F12)"
        ),
    )
    g01_d01f4_ri04_d06.set_defaults(func=_cmd_experiment_g01_d01f4_ri04_d06)

    g01_d01f4_ri04_d06_r01 = sub.add_parser(
        "experiment-g01-d01f4-ri04-d06-r01",
        help=(
            "G01-D01F4-RI04-D06-R01 independent confirmation of frozen OBJ0-C320 "
            "(64-pair CONFIRM_HOLDOUT; no DEV, no C160 selection, no compact E, "
            "no writer, no governance, no MemoryTrap, no 61000, no F12)"
        ),
    )
    g01_d01f4_ri04_d06_r01.add_argument(
        "--infrastructure-recovery",
        action="store_true",
        help=(
            "Orchestration-only resume after infrastructure loss before "
            "CONFIRM_HOLDOUT open; restarts all M=1 construction from zero"
        ),
    )
    g01_d01f4_ri04_d06_r01.set_defaults(func=_cmd_experiment_g01_d01f4_ri04_d06_r01)

    g01_d01f4_ri04_d07 = sub.add_parser(
        "experiment-g01-d01f4-ri04-d07",
        help=(
            "G01-D01F4-RI04-D07 compact-E semantic localization against the "
            "qualified direct-M1 ceiling (canonical DirectEOpt-40 E.value; frozen "
            "D03 n=2048 compiler; M=1; no writer, no compiler retrain, no A10, "
            "no governance, no MemoryTrap, no 61000, no F12)"
        ),
    )
    g01_d01f4_ri04_d07.add_argument(
        "--infrastructure-recovery",
        action="store_true",
        help=(
            "Orchestration-only resume after infrastructure loss; reuse COMPLETE "
            "DirectEOpt-40 units only and restart incomplete states from zero"
        ),
    )
    g01_d01f4_ri04_d07.set_defaults(func=_cmd_experiment_g01_d01f4_ri04_d07)

    ri04_d05_restore = sub.add_parser(
        "g01-d01f4-ri04-d05-restore-worker",
        help="Fresh-process RI04-D05 semantic-reader restore worker",
    )
    ri04_d05_restore.add_argument("--snapshot", required=True)
    ri04_d05_restore.add_argument("--compiler", required=True)
    ri04_d05_restore.add_argument("--arm", required=True)
    ri04_d05_restore.add_argument("--ceiling", required=True)
    ri04_d05_restore.add_argument("--tau", required=True)
    ri04_d05_restore.add_argument("--out", required=True)
    ri04_d05_restore.set_defaults(func=_cmd_g01_d01f4_ri04_d05_restore_worker)

    g01_d01f4_ri04_d04_r02 = sub.add_parser(
        "experiment-g01-d01f4-ri04-d04-r02",
        help=(
            "G01-D01F4-RI04-D04-R02 semantic effect identifiability "
            "(empirical negligible-effect calibration; frozen D04/R01 reader; "
            "no writer, no governance, no MemoryTrap, no 61000, no F12)"
        ),
    )
    g01_d01f4_ri04_d04_r02.set_defaults(func=_cmd_experiment_g01_d01f4_ri04_d04_r02)

    ri04_d04_r02_restore = sub.add_parser(
        "g01-d01f4-ri04-d04-r02-restore-worker",
        help="Fresh-process RI04-D04-R02 semantic-reader restore worker",
    )
    ri04_d04_r02_restore.add_argument("--snapshot", required=True)
    ri04_d04_r02_restore.add_argument("--compiler", required=True)
    ri04_d04_r02_restore.add_argument("--arm", required=True)
    ri04_d04_r02_restore.add_argument("--ceiling", required=True)
    ri04_d04_r02_restore.add_argument("--tau", required=True)
    ri04_d04_r02_restore.add_argument("--out", required=True)
    ri04_d04_r02_restore.set_defaults(func=_cmd_g01_d01f4_ri04_d04_r02_restore_worker)

    ri04_d03_restore = sub.add_parser(
        "g01-d01f4-ri04-d03-restore-worker",
        help="Fresh-process RI04-D03 continuous-token compiler restore worker",
    )
    ri04_d03_restore.add_argument("--snapshot", required=True)
    ri04_d03_restore.add_argument("--compiler", required=True)
    ri04_d03_restore.add_argument("--arm", required=True)
    ri04_d03_restore.add_argument("--ceiling", required=True)
    ri04_d03_restore.add_argument("--out", required=True)
    ri04_d03_restore.set_defaults(func=_cmd_g01_d01f4_ri04_d03_restore_worker)

    ri04_d02_restore = sub.add_parser(
        "g01-d01f4-ri04-d02-restore-worker",
        help="Fresh-process RI04-D02 continuous-token compiler restore worker",
    )
    ri04_d02_restore.add_argument("--snapshot", required=True)
    ri04_d02_restore.add_argument("--compiler", required=True)
    ri04_d02_restore.add_argument("--arm", required=True)
    ri04_d02_restore.add_argument("--ceiling", required=True)
    ri04_d02_restore.add_argument("--out", required=True)
    ri04_d02_restore.set_defaults(func=_cmd_g01_d01f4_ri04_d02_restore_worker)

    ri03_restore = sub.add_parser(
        "g01-d01f4-ri03-restore-worker",
        help="Fresh-process RI03 memory-derived K/V restore worker",
    )
    ri03_restore.add_argument("--snapshot", required=True)
    ri03_restore.add_argument("--reader", required=True)
    ri03_restore.add_argument("--layer", required=True)
    ri03_restore.add_argument("--use-adapter", required=True)
    ri03_restore.add_argument("--out", required=True)
    ri03_restore.set_defaults(func=_cmd_g01_d01f4_ri03_restore_worker)

    restore_hash = sub.add_parser(
        "restore-state-hash-worker",
        help="Fresh-process canonical state hash worker (safetensors/JSON only)",
    )
    restore_hash.add_argument("--snapshot", required=True)
    restore_hash.add_argument("--out", required=True)
    restore_hash.set_defaults(func=_cmd_restore_state_hash_worker)

    handoff_w = sub.add_parser(
        "f03-handoff-worker",
        help="Internal fresh-process F03_E_only_v1 checkpoint worker",
    )
    handoff_w.add_argument("--checkpoint", required=True)
    handoff_w.add_argument("--out", required=True)
    handoff_w.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "phase_e.yaml"),
    )
    handoff_w.set_defaults(func=_cmd_f03_handoff_worker)

    handoff_f04 = sub.add_parser(
        "f04-handoff-worker",
        help="Internal fresh-process F04_E_Cpsi_v1 checkpoint worker",
    )
    handoff_f04.add_argument("--checkpoint", required=True)
    handoff_f04.add_argument("--out", required=True)
    handoff_f04.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "phase_c.yaml"),
    )
    handoff_f04.set_defaults(func=_cmd_f04_handoff_worker)

    handoff_f05 = sub.add_parser(
        "f05-handoff-worker",
        help="Internal fresh-process F05_E_Cpsi_S_v1 checkpoint worker",
    )
    handoff_f05.add_argument("--checkpoint", required=True)
    handoff_f05.add_argument("--out", required=True)
    handoff_f05.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "phase_s.yaml"),
    )
    handoff_f05.add_argument("--donor-s", required=True)
    handoff_f05.add_argument("--probe-token", type=int, default=13000)
    handoff_f05.set_defaults(func=_cmd_f05_handoff_worker)

    s_hash_w = sub.add_parser(
        "f05-s-hash-worker",
        help="Internal fresh-process canonical S hash worker (no Qwen)",
    )
    s_hash_w.add_argument("--snapshot", required=True)
    s_hash_w.add_argument("--out", required=True)
    s_hash_w.set_defaults(func=_cmd_f05_s_hash_worker)

    intervene_p = sub.add_parser(
        "intervene", help="Whole-state neutralize / wrong-donor / sham plumbing"
    )
    intervene_p.add_argument("--mode", required=True, choices=("neutralize", "wrong-donor", "sham"))
    intervene_p.add_argument("--recipient", required=True)
    intervene_p.add_argument("--donor", default=None)
    intervene_p.add_argument("--out", required=True)
    intervene_p.add_argument("--sham-pair-id", default="sham-default")
    intervene_p.set_defaults(func=_cmd_intervene)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except ResaFullError as exc:
        print(f"resa-full: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""F05 evidence runner: train GDN2 S, SQualification-v1, E-only regression."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from pom_resa_full.backbone.frozen_decoder import build_decoder
from pom_resa_full.chassis import IntegratedChassis, build_chassis
from pom_resa_full.config import (
    PhaseSConfig,
    load_phase_c_config,
    load_phase_e_config,
    load_phase_s_config,
)
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.s_qualification import (
    classify_squal,
    deployed_readout_row,
    donor_swap_row,
    effective_rank,
    flattened_probe_accuracy,
    geometry_warning,
    pairwise_cosines,
    sham_state,
    within_between_distance,
)
from pom_resa_full.f03_correction import ROUTER_WEIGHTS_NAME
from pom_resa_full.f03_runner import _oracle_canary, _peak_alloc_bytes
from pom_resa_full.f04_correction import CPSI_WEIGHTS_NAME, f04_checkpoint_dir
from pom_resa_full.f04_runner import _f03_basic_binding_regression, _write_csv
from pom_resa_full.memory.consolidator import LearnedBoundaryConsolidator
from pom_resa_full.memory.context_state import GDN2ContextState
from pom_resa_full.memory.sparse_router import IndependentScoreTopKRouter
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import ContextState
from pom_resa_full.telemetry.artifact_manifest import file_record, write_json, write_manifest
from pom_resa_full.telemetry.resource_ledger import (
    ResourceLedger,
    load_provider_quote,
    scientific_spend_entry,
)
from pom_resa_full.training.curriculum import (
    ContextSchemaEpisode,
    assert_context_dev_holdout_disjoint,
    context_ids,
    iter_context_dev_episodes,
    iter_context_holdout_episodes,
)
from pom_resa_full.training.tbptt import build_tbptt

S_WEIGHTS_NAME = "s_gdn2.safetensors"
S_OFF_CHECKPOINT = "F05_S_off_v1"
S_QUAL_CHECKPOINT = "F05_S_qualified_v1"


def _phi(chassis: IntegratedChassis, token: int) -> torch.Tensor:
    """Frozen input embedding as φ(h). Last-hidden nonce geometry is collapsed."""
    return chassis.decoder.embed(context_ids(token))


def _form_s_tensor(chassis: IntegratedChassis, episode: ContextSchemaEpisode) -> torch.Tensor:
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("F05 requires GDN2ContextState")
    chassis.reset_context()
    assert chassis.state.S is not None
    state = chassis.state.S.hidden
    for token in episode.context_tokens:
        state = chassis.context.recurrence(_phi(chassis, token), state)
    for token in episode.distractor_tokens:
        state = chassis.context.recurrence(_phi(chassis, token), state)
    return state


def _form_s_state(chassis: IntegratedChassis, episode: ContextSchemaEpisode) -> ContextState:
    tensor = _form_s_tensor(chassis, episode)
    return ContextState(hidden=tensor.detach().cpu().contiguous())


def _load_f04_static(chassis: IntegratedChassis, ckpt: Path) -> None:
    if not isinstance(chassis.router, IndependentScoreTopKRouter):
        raise InvalidConfigError("F05 requires IndependentScoreTopKRouter")
    if not isinstance(chassis.consolidator, LearnedBoundaryConsolidator):
        raise InvalidConfigError("F05 requires LearnedBoundaryConsolidator")
    router_path = ckpt / "static_modules" / ROUTER_WEIGHTS_NAME
    cpsi_path = ckpt / "static_modules" / CPSI_WEIGHTS_NAME
    if not router_path.is_file():
        raise InvalidConfigError(f"missing F04 router {router_path}")
    if not cpsi_path.is_file():
        raise InvalidConfigError(f"missing F04 Cpsi {cpsi_path}")
    chassis.router.load_state_dict(load_file(str(router_path), device="cpu"))
    chassis.consolidator.load_state_dict(load_file(str(cpsi_path), device="cpu"))
    chassis.freeze_router()
    chassis.freeze_cpsi()


def _build_f05_chassis(cfg: PhaseSConfig) -> IntegratedChassis:
    decoder = build_decoder(cfg.chassis.backbone)
    chassis = build_chassis(
        cfg.chassis,
        decoder=decoder,
        writer_spec=cfg.writer,
        consolidator_spec=cfg.consolidator,
        s_operator=cfg.s_operator,
    )
    ckpt = repo_root() / cfg.f04_checkpoint
    if not ckpt.is_dir():
        ckpt = f04_checkpoint_dir()
    _load_f04_static(chassis, ckpt)
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("phase_s did not instantiate GDN2ContextState")
    chassis.context.freeze_query_bias()
    return chassis


def _train_s(
    chassis: IntegratedChassis,
    episodes: list[ContextSchemaEpisode],
    *,
    lr: float,
    n_epochs: int,
    seed: int,
) -> list[dict[str, Any]]:
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("train_s requires GDN2ContextState")
    params = [p for p in chassis.context.operator_parameters() if p.requires_grad]
    if not params:
        raise InvalidConfigError("no trainable S operator parameters")
    optimizer = torch.optim.Adam(params, lr=lr)
    curves: list[dict[str, Any]] = []
    torch.manual_seed(seed)
    for epoch in range(n_epochs):
        correct = 0
        n = 0
        losses: list[float] = []
        perm = torch.randperm(len(episodes), generator=torch.Generator().manual_seed(seed + epoch))
        for idx in perm.tolist():
            episode = episodes[int(idx)]
            chassis.reset_context()
            assert chassis.state.S is not None
            state = chassis.state.S.hidden
            for token in episode.context_tokens:
                state = chassis.context.recurrence(_phi(chassis, token), state)
            for token in episode.distractor_tokens:
                state = chassis.context.recurrence(_phi(chassis, token), state)
            logits = chassis.context.readout.logits(state)
            target = torch.tensor(episode.schema_id, device=logits.device, dtype=torch.long)
            loss = torch.nn.functional.cross_entropy(logits.unsqueeze(0), target.unsqueeze(0))
            optimizer.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
            pred = int(logits.detach().argmax().item())
            correct += int(pred == episode.schema_id)
            n += 1
            losses.append(float(loss.detach().item()))
            chassis.state.S = ContextState(hidden=state.detach().cpu().contiguous())
            chassis.hard_boundary()
        curves.append(
            {
                "epoch": epoch,
                "accuracy": correct / float(n) if n else 0.0,
                "n": n,
                "loss": sum(losses) / float(len(losses)) if losses else 0.0,
            }
        )
    return curves


def _s_geometry(
    chassis: IntegratedChassis,
    episodes: list[ContextSchemaEpisode],
    cfg: PhaseSConfig,
) -> dict[str, Any]:
    labeled: list[tuple[int, torch.Tensor]] = []
    distractor_cos: list[float] = []
    for episode in episodes:
        formed = _form_s_tensor(chassis, episode).detach().cpu()
        labeled.append((episode.schema_id, formed))
        if episode.variant == "plain":
            post_ep = ContextSchemaEpisode(
                schema_id=episode.schema_id,
                context_tokens=episode.context_tokens,
                probe_token=episode.probe_token,
                distractor_tokens=tuple(
                    cfg.context_curriculum.distractor_token_start + i
                    for i in range(cfg.context_curriculum.n_distractors)
                ),
                delay_steps=cfg.context_curriculum.delay_steps,
                seed=episode.seed,
                partition=episode.partition,
                variant="distractor",
            )
            post = _form_s_tensor(chassis, post_ep).detach().cpu()
            a = torch.nn.functional.normalize(formed.reshape(1, -1), dim=-1)
            b = torch.nn.functional.normalize(post.reshape(1, -1), dim=-1)
            distractor_cos.append(float((a * b).sum().item()))
    tensors = [t for _, t in labeled]
    pairwise = pairwise_cosines(tensors)
    rank = effective_rank(tensors)
    wb = within_between_distance(labeled)
    mean_cos = float(sum(pairwise) / len(pairwise)) if pairwise else 0.0
    warning = geometry_warning(
        mean_pairwise_cosine=mean_cos,
        rank=float(rank["effective_rank"]),
        thresholds=cfg.thresholds,
    )
    return {
        "n_states": len(tensors),
        "pairwise_cosine": pairwise,
        "mean_pairwise_cosine": mean_cos,
        "min_pairwise_cosine": min(pairwise) if pairwise else None,
        "max_pairwise_cosine": max(pairwise) if pairwise else None,
        "effective_rank": rank,
        "within_between": wb,
        "mean_distractor_cosine": (
            float(sum(distractor_cos) / len(distractor_cos)) if distractor_cos else None
        ),
        "s_geometry_warning": warning,
        "s_geometry_max_mean_cosine": cfg.thresholds.s_geometry_max_mean_cosine,
        "s_geometry_min_effective_rank": cfg.thresholds.s_geometry_min_effective_rank,
        "logical_s_bytes": int(cfg.chassis.context.hidden_dim * 4),
        "operator": "gdn2_vector",
        "conv_state_present": False,
    }


def _readout_rows(
    chassis: IntegratedChassis, episodes: list[ContextSchemaEpisode]
) -> list[dict[str, Any]]:
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("readout requires GDN2ContextState")
    rows: list[dict[str, Any]] = []
    for episode in episodes:
        state = _form_s_state(chassis, episode)
        rows.append(
            deployed_readout_row(
                chassis.context,
                state,
                schema_id=episode.schema_id,
                seed=episode.seed,
                partition=episode.partition,
                variant=episode.variant,
            )
        )
    return rows


def _donor_rows(
    chassis: IntegratedChassis, holdout: list[ContextSchemaEpisode]
) -> list[dict[str, Any]]:
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("donor swap requires GDN2ContextState")
    by_schema: dict[int, ContextSchemaEpisode] = {}
    for episode in holdout:
        if episode.variant == "plain" and episode.schema_id not in by_schema:
            by_schema[episode.schema_id] = episode
    if 0 not in by_schema or 1 not in by_schema:
        raise InvalidConfigError("SQ3 needs a plain holdout episode for each schema")
    s_a = _form_s_state(chassis, by_schema[0])
    s_b = _form_s_state(chassis, by_schema[1])
    chassis.reset_episodic()
    chassis.reset_context()
    recipient = chassis.state.clone()
    probe = context_ids(by_schema[0].probe_token)
    _ = chassis.decoder.forward(probe)
    rows = [
        donor_swap_row(
            chassis.context,
            recipient,
            s_a,
            expected_schema=0,
            kind="valid_S_A",
            seed=by_schema[0].seed,
        ),
        donor_swap_row(
            chassis.context,
            recipient,
            s_b,
            expected_schema=1,
            kind="valid_S_B",
            seed=by_schema[1].seed,
        ),
        donor_swap_row(
            chassis.context,
            recipient,
            sham_state(s_a, seed=7),
            expected_schema=0,
            kind="sham_vs_A",
            seed=7,
        ),
        donor_swap_row(
            chassis.context,
            recipient,
            sham_state(s_b, seed=11),
            expected_schema=1,
            kind="sham_vs_B",
            seed=11,
        ),
    ]
    for si, sham_seed in enumerate(range(13, 29)):
        template = s_a if si % 2 == 0 else s_b
        expected = 0 if si % 2 == 0 else 1
        rows.append(
            donor_swap_row(
                chassis.context,
                recipient,
                sham_state(template, seed=sham_seed),
                expected_schema=expected,
                kind=f"sham_vs_{expected}",
                seed=sham_seed,
            )
        )
    for episode in holdout:
        if episode.variant != "plain":
            continue
        if episode is by_schema[episode.schema_id]:
            continue
        donor = _form_s_state(chassis, episode)
        rows.append(
            donor_swap_row(
                chassis.context,
                recipient,
                donor,
                expected_schema=episode.schema_id,
                kind=f"valid_S_{episode.schema_id}",
                seed=episode.seed,
            )
        )
    return rows


def _not_duplicate_e(
    chassis: IntegratedChassis, holdout: list[ContextSchemaEpisode]
) -> dict[str, Any]:
    """S readout is schema class, not an E answer token; empty E must not change it."""
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("duplicate-E check requires GDN2ContextState")
    chassis.reset_episodic()
    empty_rows = _readout_rows(chassis, holdout)
    empty_acc = sum(int(r["correct"]) for r in empty_rows) / float(len(empty_rows) or 1)
    n_classes = chassis.context.readout.n_contexts
    return {
        "s_readout_n_classes": n_classes,
        "s_readout_is_not_vocab_e_target": n_classes == 2,
        "empty_e_readout_accuracy": empty_acc,
        "e_present": chassis.state.E is not None,
        "e_occupied": (
            int(chassis.state.E.occupancy.sum().item()) if chassis.state.E is not None else 0
        ),
    }


def _copy_s_off_checkpoint(out_ckpt: Path) -> dict[str, Any]:
    src = f04_checkpoint_dir()
    dest = out_ckpt
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "canonical_state").mkdir(parents=True, exist_ok=True)
    (dest / "static_modules").mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "canonical_state" / "state.json", dest / "canonical_state" / "state.json")
    tensors = src / "canonical_state" / "tensors.safetensors"
    if tensors.is_file():
        shutil.copy2(tensors, dest / "canonical_state" / "tensors.safetensors")
    shutil.copy2(
        src / "static_modules" / ROUTER_WEIGHTS_NAME,
        dest / "static_modules" / ROUTER_WEIGHTS_NAME,
    )
    shutil.copy2(
        src / "static_modules" / CPSI_WEIGHTS_NAME, dest / "static_modules" / CPSI_WEIGHTS_NAME
    )
    meta_raw = json.loads((src / "metadata.json").read_text(encoding="utf-8"))
    if not isinstance(meta_raw, dict):
        raise InvalidConfigError("F04 checkpoint metadata.json must be a mapping")
    meta: dict[str, Any] = dict(meta_raw)
    meta["checkpoint_name"] = S_OFF_CHECKPOINT
    meta["work_package"] = "F05"
    meta["s_enabled"] = False
    meta["provenance"] = "full S-off copy of F04_E_Cpsi_v1; E/Cpsi/router unchanged"
    write_json(dest / "metadata.json", meta)
    return meta


def _write_s_checkpoint(chassis: IntegratedChassis, dest: Path, *, squal: str) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "static_modules").mkdir(parents=True, exist_ok=True)
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("qualified S checkpoint requires GDN2ContextState")
    save_file(chassis.context.state_dict(), str(dest / "static_modules" / S_WEIGHTS_NAME))
    write_json(
        dest / "metadata.json",
        {
            "checkpoint_name": S_QUAL_CHECKPOINT,
            "work_package": "F05",
            "s_operator": "gdn2",
            "squal": squal,
            "s_enabled": squal == "SQUAL_PASS",
            "context_gate_scale": float(chassis.context.context_gate_scale.detach().cpu().item()),
            "s_state_dim": chassis.context.state_dim,
            "logical_s_bytes": chassis.context.state_dim * 4,
        },
    )


def run_f05(
    *,
    config_path: Path | None = None,
    out_dir: Path | None = None,
    persist_ledger: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    default = repo_root() / "configs" / "resa_full" / "phase_s.yaml"
    cfg = load_phase_s_config(config_path or default)
    out = out_dir or (artifacts_dir() / "F05")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.training.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.training.seed)

    vocab = cfg.chassis.backbone.vocab_size
    assert_context_dev_holdout_disjoint(cfg.context_curriculum)
    dev = iter_context_dev_episodes(
        cfg.context_curriculum, vocab_size=vocab, seed=cfg.training.seed
    )
    hold = iter_context_holdout_episodes(cfg.context_curriculum, vocab_size=vocab)
    tbptt = build_tbptt()

    chassis = _build_f05_chassis(cfg)
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("F05 chassis missing GDN2")
    n_train_s = sum(p.numel() for p in chassis.context.operator_parameters())
    n_frozen_bias = sum(p.numel() for p in chassis.context.W_q.parameters()) + 1
    curves = _train_s(
        chassis,
        dev,
        lr=cfg.training.s_lr,
        n_epochs=cfg.training.n_epochs,
        seed=cfg.training.seed,
    )

    geometry = _s_geometry(chassis, hold, cfg)
    readout_rows = _readout_rows(chassis, hold)
    donor_rows = _donor_rows(chassis, hold)
    duplicate = _not_duplicate_e(chassis, hold)
    formed_hold = [(int(ep.schema_id), _form_s_state(chassis, ep).hidden) for ep in hold]
    probe_acc = flattened_probe_accuracy(formed_hold)

    readout_acc = sum(int(r["correct"]) for r in readout_rows) / float(len(readout_rows) or 1)
    valid_donor = [r for r in donor_rows if str(r["kind"]).startswith("valid_")]
    sham_donor = [r for r in donor_rows if str(r["kind"]).startswith("sham_")]
    donor_acc = sum(int(r["correct"]) for r in valid_donor) / float(len(valid_donor) or 1)
    sham_acc = sum(int(r["correct"]) for r in sham_donor) / float(len(sham_donor) or 1)
    e_hash_ok = all(int(r["e_hash_unchanged"]) == 1 for r in donor_rows)
    squal = classify_squal(
        readout_acc=readout_acc,
        donor_acc=donor_acc,
        sham_acc=sham_acc,
        e_hash_ok=e_hash_ok,
        thresholds=cfg.thresholds,
    )

    phase_c = load_phase_c_config(repo_root() / "configs" / "resa_full" / "phase_c.yaml")
    s_off_chassis = build_chassis(
        phase_c.chassis,
        decoder=chassis.decoder,
        writer_spec=phase_c.writer,
        consolidator_spec=phase_c.consolidator,
    )
    _load_f04_static(s_off_chassis, f04_checkpoint_dir())
    regression = _f03_basic_binding_regression(s_off_chassis, phase_c)
    phase_e = load_phase_e_config(repo_root() / "configs" / "resa_full" / "phase_e.yaml")
    canary = _oracle_canary(s_off_chassis, phase_e)

    census = census_state(chassis.state, undeclared=chassis.hidden_carrier_scan())
    if census.undeclared:
        hidden_ok = False
        census.hidden_carrier_scan = "FAIL"
    else:
        hidden_ok = True
        census.hidden_carrier_scan = "PASS"

    s_active = squal == "SQUAL_PASS"
    s_may_condition_e = s_active
    e_reg_ok = bool(regression["passed"]) and bool(canary["passed"])
    duplicate_ok = bool(duplicate["s_readout_is_not_vocab_e_target"])
    if squal == "SQUAL_PASS" and e_reg_ok and duplicate_ok and hidden_ok:
        status = "PASS"
    else:
        status = "FAIL"
        if squal != "SQUAL_PASS":
            s_active = False
            s_may_condition_e = False

    _write_csv(out / "s_readout.csv", readout_rows)
    _write_csv(out / "s_donor_swap.csv", donor_rows)
    write_json(out / "s_geometry.json", geometry)
    write_json(out / "training_curves.json", {"epochs": curves})
    s_off_meta = _copy_s_off_checkpoint(artifacts_dir() / "checkpoints" / S_OFF_CHECKPOINT)
    _write_s_checkpoint(chassis, artifacts_dir() / "checkpoints" / S_QUAL_CHECKPOINT, squal=squal)
    save_file(chassis.context.state_dict(), str(out / S_WEIGHTS_NAME))

    wall = time.perf_counter() - t0
    peak = _peak_alloc_bytes(cfg.chassis.backbone.device)
    summary = {
        "status": status,
        "work_package": "F05",
        "squal": squal,
        "s_active": s_active,
        "s_may_condition_e": s_may_condition_e,
        "enable_context_gate": False,
        "s_geometry_warning": bool(geometry["s_geometry_warning"]),
        "readout_accuracy": readout_acc,
        "donor_accuracy": donor_acc,
        "sham_accuracy": sham_acc,
        "flattened_probe_accuracy": probe_acc,
        "e_hash_unchanged": e_hash_ok,
        "duplicate_e": duplicate,
        "f03_regression": regression,
        "oracle_canary": canary,
        "census": {
            "logical_bytes": census.total_logical_bytes,
            "serialized_bytes": census.total_serialized_bytes,
            "logical_bytes_by_class": census.logical_bytes_by_class,
            "hidden_carrier_scan": census.hidden_carrier_scan,
            "undeclared": census.undeclared,
        },
        "device": cfg.chassis.backbone.device,
        "dtype": cfg.chassis.backbone.dtype,
        "model_id": cfg.chassis.backbone.model_id,
        "revision": cfg.chassis.backbone.revision,
        "wall_time_s": wall,
        "peak_alloc_bytes": peak,
        "trainable_s_parameters": n_train_s,
        "frozen_query_bias_parameters": n_frozen_bias,
        "frozen_backbone_parameters": chassis.decoder.parameter_counts()["frozen"],
        "tbptt_horizon": tbptt.horizon,
        "p_sep_enabled": False,
        "s_off_checkpoint": S_OFF_CHECKPOINT,
        "s_qualified_checkpoint": S_QUAL_CHECKPOINT,
        "s_off_canonical_hash": s_off_meta.get("canonical_state_hash"),
        "state_hash": hash_state(chassis.state),
    }
    write_json(out / "summary.json", summary)
    if persist_ledger:
        quote = load_provider_quote()
        ResourceLedger().record(
            scientific_spend_entry(
                quote,
                work_package="F05",
                description=(
                    "GDN2 S train + SQualification-v1 + E-only regression "
                    f"(status={status}; squal={squal})"
                ),
                accelerator_hours=wall / 3600.0,
                peak_vram_bytes=peak,
                throughput_tokens_per_s=0.0,
                failed_run=status != "PASS",
            )
        )
    records = [
        file_record(out / name, git_tracked=True)
        for name in (
            "s_geometry.json",
            "s_readout.csv",
            "s_donor_swap.csv",
            "training_curves.json",
            "summary.json",
        )
        if (out / name).is_file()
    ]
    if (out / S_WEIGHTS_NAME).is_file():
        records.append(file_record(out / S_WEIGHTS_NAME, git_tracked=False))
    write_manifest(out / "manifest.json", records, work_package="F05", status=status, squal=squal)
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="resa-full train-s")
    parser.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "phase_s.yaml"),
    )
    parser.add_argument("--out", default=str(artifacts_dir() / "F05"))
    args = parser.parse_args(argv or [])
    summary = run_f05(config_path=Path(args.config), out_dir=Path(args.out), persist_ledger=True)
    print(
        json.dumps(
            {
                "ok": summary["status"] == "PASS",
                "status": summary["status"],
                "squal": summary["squal"],
                "s_active": summary["s_active"],
            }
        )
    )
    return 0 if summary["status"] == "PASS" else 1

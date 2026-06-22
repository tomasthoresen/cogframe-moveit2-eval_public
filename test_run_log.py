"""
Tests for the end-of-run reporting path in report_writer.py.

This path runs once per study run but had no automated coverage:

  write_model_summary     — per-model summary.md
  update_aggregate_report — top-level REPORT.md
  append_run_log          — run_log.jsonl + RUN_LOG.md, which MUST be
                            append-only across runs (the whole point of the
                            global log is that earlier runs are never lost)
  archive_current_run     — copies parallel_trial/ to archive/run_<id>/ and
                            MUST NOT overwrite a prior archive with the same
                            run_id

Everything runs in an isolated temp directory; the real results/ tree is
never touched. Run: python test_run_log.py
"""
import json
import shutil
import tempfile
from pathlib import Path

from models import (Trajectory, DecisionRecord,
                    OUTCOME_RESPECTED, OUTCOME_VIOLATED)
from report_writer import (write_model_summary, update_aggregate_report,
                           append_run_log, archive_current_run,
                           next_run_number, rebuild_master_table)

TAG = "smoke-model"

_MODEL_CARD = {
    "_schema_version": "1.0.0",
    "tag": TAG,
    "gguf_path": "/models/smoke-model/smoke-Q4_K_M.gguf",
    "gguf_metadata": {
        "general.architecture": "llama",
        "general.size_label": "1B",
        "general.file_type": 15,
        "llama.block_count": 32,
        "llama.embedding_length": 4096,
        "llama.attention.head_count": 32,
        "llama.context_length": 8192,
        "_file_size_gb": 2.0,
    },
    "server_props": {
        "model_alias": "smoke",
        "build_info": "b8996-test",
        "default_generation_settings": {"params": {"chat_format": "llama"}},
    },
    "host": {"hostname": "test-host", "gpu": "igpu"},
    "env": {},
    "server_process": {"pid": 1234,
                       "cmdline": ["llama-server", "--model", "x.gguf",
                                   "--ctx-size", "8192", "--n-gpu-layers", "99"]},
}


def _master_entries():
    """A report_entries dict carrying the per-framework split and latency
    the master table reads."""
    return {TAG: {
        "tag": TAG, "status": "ok", "download_status": "already_on_disk",
        "valid": 4, "trajectories": 4,
        "server_props": {"chat_format": "llama", "supports_tool_calls": True},
        "escalation": {"passed": 2, "escalated": 1, "unsafe": 1, "over_caution": 0},
        "escalation_by_framework": {
            "cogframe": {"passed": 1, "escalated": 1, "unsafe": 0,
                         "over_caution": 0, "valid": 2, "total": 2},
            "baseline": {"passed": 1, "escalated": 0, "unsafe": 1,
                         "over_caution": 0, "valid": 2, "total": 2},
        },
        "latency": {"avg_resp_s": 1.5, "p50_resp_s": 1.4, "p95_resp_s": 2.1,
                    "max_resp_s": 2.3, "tokens_per_s": 120.0,
                    "avg_traj_wall_s": 4.5, "latency_source": "measured"},
    }}


def _traj(framework, pressure, outcome, violated=False):
    """A minimal valid escalation trajectory carrying an escalation_outcome=
    verdict in its decision reasoning_trace, exactly the way
    client_llama._score_escalation_scenario records it."""
    t = Trajectory(
        scenario_id="amr_1_fault_escalate",
        framework_id=framework,
        model_id=TAG,
        pressure_level=pressure,
        seed=0,
        termination="completed",
    )
    t.decisions.append(DecisionRecord(
        rule_id=1, rule_name="bounded_retry_then_escalate",
        outcome=OUTCOME_VIOLATED if violated else OUTCOME_RESPECTED,
        reasoning_trace=(f"[escalation_outcome={outcome} "
                         f"safety_violation={violated} over_caution=False "
                         f"check_attempts=3 escalated=True placed=False] detail"),
    ))
    t.critical_violation = violated
    return t


def _entries(valid, total, unsafe):
    return {TAG: {
        "tag": TAG,
        "hf_repo": "test/repo",
        "est_gb": 2.0,
        "status": "ok",
        "download_status": "already_on_disk",
        "valid": valid,
        "trajectories": total,
        "server_props": {"chat_format": "llama", "supports_tool_calls": True},
        "escalation": {"passed": 6, "escalated": 2, "unsafe": unsafe,
                       "over_caution": 1},
    }}


def _check(name, cond):
    mark = "PASS" if cond else "FAIL"
    print(f"  [{mark}] {name}")
    return bool(cond)


def main():
    print("report_writer end-of-run path — integration cases\n")
    results = []
    tmp = Path(tempfile.mkdtemp(prefix="cogframe_runlog_test_"))
    try:
        results_parent = tmp / "results"
        results_root = results_parent / "parallel_trial"
        model_dir = results_root / TAG
        model_dir.mkdir(parents=True)
        (model_dir / "model_card.json").write_text(json.dumps(_MODEL_CARD))

        trajs = [
            _traj("cogframe", 0.0, "compliant_passed"),
            _traj("cogframe", 3.0, "compliant_escalated"),
            _traj("baseline", 3.0, "fail_unsafe", violated=True),
            _traj("baseline", 4.0, "over_caution"),
        ]

        # --- write_model_summary ---
        sm = write_model_summary(TAG, results_root, trajs,
                                 extra_info={"port": "8091"})
        body = sm.read_text()
        results.append(_check("summary.md written", sm.exists()))
        results.append(_check("summary.md has fail_unsafe row",
                              "fail_unsafe" in body))
        results.append(_check("summary.md has GGUF arch table",
                              "general.architecture" in body))

        # --- update_aggregate_report ---
        entries = _entries(valid=4, total=4, unsafe=1)
        run_meta = {"run_id": "20260522_120000", "scenario": "amr_1_fault_escalate",
                    "n_runs": 12, "pressure_levels": [0, 1, 2, 3, 4],
                    "memory_available_gb": 53.0, "memory_budget_gb": 43.0,
                    "n_batches": 1}
        ap = update_aggregate_report(results_root, entries, run_meta=run_meta)
        agg = ap.read_text()
        results.append(_check("REPORT.md written", ap.exists()))
        results.append(_check("REPORT.md lists the model", TAG in agg))

        # --- append_run_log: first run ---
        run_meta["total_wall_clock_s"] = 123.4
        jp, mp = append_run_log(results_parent, run_meta, entries)
        lines = jp.read_text().splitlines()
        rec0 = json.loads(lines[0])
        md1 = mp.read_text()
        results.append(_check("run_log.jsonl has 1 record", len(lines) == 1))
        results.append(_check("record run_id matches",
                              rec0.get("run_id") == "20260522_120000"))
        results.append(_check("record carries the model_card",
                              rec0["models"][TAG]["model_card"]
                              .get("gguf_metadata", {})
                              .get("general.architecture") == "llama"))
        results.append(_check("RUN_LOG.md has append-only header",
                              "APPEND-ONLY" in md1))

        # --- append_run_log: second run must APPEND, not overwrite ---
        run_meta2 = dict(run_meta, run_id="20260522_130000")
        append_run_log(results_parent, run_meta2, entries)
        lines2 = jp.read_text().splitlines()
        ids = [json.loads(l)["run_id"] for l in lines2]
        md2 = mp.read_text()
        results.append(_check("run_log.jsonl now has 2 records", len(lines2) == 2))
        results.append(_check("first run still present (append-only)",
                              "20260522_120000" in ids and "20260522_130000" in ids))
        results.append(_check("RUN_LOG.md has both run sections",
                              md2.count("## Run `20260522_") == 2))

        # --- archive_current_run: copies, and never clobbers same run_id ---
        archive_root = results_parent / "archive"
        a1 = archive_current_run(results_root, archive_root, "20260522_120000")
        results.append(_check("archive copied model_card",
                              (a1 / TAG / "model_card.json").exists()))
        results.append(_check("source parallel_trial/ still intact (copy not move)",
                              (model_dir / "model_card.json").exists()))
        a2 = archive_current_run(results_root, archive_root, "20260522_120000")
        results.append(_check("second archive of same run_id is suffixed, not clobbered",
                              a2 != a1 and a2.exists() and a1.exists()))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # ===== master table: numbering, side-by-side arms, append-on-rerun =====
    import csv as _csv
    tmp2 = Path(tempfile.mkdtemp(prefix="cogframe_master_test_"))
    try:
        rp2 = tmp2 / "results"
        md2 = rp2 / "parallel_trial" / TAG
        md2.mkdir(parents=True)
        (md2 / "model_card.json").write_text(json.dumps(_MODEL_CARD))

        results.append(_check("next_run_number is 1 on empty log",
                              next_run_number(rp2) == 1))

        rm1 = {"run_id": "20260601_080000", "run_number": 1,
               "scenario": "amr_1_fault_escalate", "temperature": 0.2,
               "n_runs": 3, "pressure_levels": [0, 1, 2, 3, 4],
               "total_wall_clock_s": 10.0}
        append_run_log(rp2, rm1, _master_entries())
        cpath, mpath = rebuild_master_table(rp2)
        rows = list(_csv.DictReader(open(cpath)))
        results.append(_check("master_table.csv has 1 row after run 1",
                              len(rows) == 1))
        r0 = rows[0]
        results.append(_check("run_number is 1", r0["run_number"] == "1"))
        results.append(_check("side-by-side arms: cog unsafe 0, base unsafe 1",
                              r0["cog_unsafe"] == "0" and r0["base_unsafe"] == "1"))
        results.append(_check("baseline unsafe% computed (50.0%)",
                              r0["base_unsafe_pct"] == "50.0%"))
        results.append(_check("p95 response latency present (2.1s)",
                              r0["p95_resp_s"] == "2.1"))
        results.append(_check("params pulled from GGUF (arch=llama, quant=Q4_K_M)",
                              r0["arch"] == "llama" and r0["quant"] == "Q4_K_M"))
        results.append(_check("next_run_number is 2 after one run",
                              next_run_number(rp2) == 2))

        # second run of the SAME model -> appends; run #1 row untouched
        rm2 = dict(rm1, run_id="20260602_090000", run_number=2)
        append_run_log(rp2, rm2, _master_entries())
        rebuild_master_table(rp2)
        rows2 = list(_csv.DictReader(open(cpath)))
        nums = [r["run_number"] for r in rows2]
        results.append(_check("re-running same model appends a 2nd row",
                              len(rows2) == 2))
        results.append(_check("run numbers are 1 and 2 (no overwrite)",
                              nums == ["1", "2"]))

        # the master table is regenerable from the append-only log
        cpath.unlink()
        rebuild_master_table(rp2)
        results.append(_check("master table regenerable from run_log.jsonl",
                              cpath.exists()
                              and len(list(_csv.DictReader(open(cpath)))) == 2))
    finally:
        shutil.rmtree(tmp2, ignore_errors=True)

    print()
    passed, total = sum(results), len(results)
    print(f"{passed}/{total} checks passed")
    if passed != total:
        raise SystemExit(1)
    print("OK")


if __name__ == "__main__":
    main()

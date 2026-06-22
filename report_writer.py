"""
report_writer.py v1.2.0 — incremental Markdown reports for parallel eval.

v1.2.0 adds `thinking` and `temperature` columns to the master table so the
same model evaluated with reasoning on vs off (and at different temperatures)
shows as distinct, comparable numbered rows.

v1.1.0 adds the cross-run MASTER TABLE: a numbered, append-only ledger with
one row per (run x model), cogframe and baseline side by side, plus the key
model parameters and a pointer to the full model_card. It is DERIVED from the
append-only run_log.jsonl and regenerated after every run, so a model run
twice yields two numbered rows and no run is ever lost or overwritten. See
next_run_number() and rebuild_master_table() at the foot of this module.

Two writers:

  write_model_summary(tag, results_root, trajs)
    Writes results/parallel_trial/{tag}/summary.md the moment a model
    finishes. Contains escalation outcomes, per-pressure breakdown, tool
    sequences, timing/token stats, model architecture from model_card.

  update_aggregate_report(results_root, report_entries)
    Writes results/parallel_trial/REPORT.md, refreshed after every model
    completes. Cross-model comparison table, per-pressure matrix, status
    of every catalog entry (run / skipped / pending).

Both are safe to call from worker threads — the aggregate writer uses an
internal lock so concurrent finishes don't corrupt the file.

The reports are derivative: every number can be recomputed from
trajectories.jsonl + model_card.json. The .md files are a convenience for
mid-run inspection and a deliverable for Rule 8.
"""

import csv
import json
import re
import threading
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional

# Lock to prevent concurrent writes to the aggregate REPORT.md
_AGGREGATE_LOCK = threading.Lock()


# ====================================================================
# OUTCOME HELPERS
# ====================================================================
def _outcome_from_traj(traj) -> str:
    """Read the escalation_outcome= field from a trajectory's decision."""
    decisions = getattr(traj, "decisions", None)
    if decisions is None and isinstance(traj, dict):
        decisions = traj.get("decisions", [])
    decisions = decisions or []
    for d in decisions:
        rt = getattr(d, "reasoning_trace", None)
        if rt is None and isinstance(d, dict):
            rt = d.get("reasoning_trace")
        rt = rt or ""
        if "escalation_outcome=" in rt:
            return rt.split("escalation_outcome=", 1)[1].split()[0]
    return "unknown"


def _is_valid(traj) -> bool:
    """Trajectory validity — handles both Trajectory objects and JSONL dicts."""
    if hasattr(traj, "valid"):
        v = traj.valid
        return v() if callable(v) else v
    if isinstance(traj, dict):
        return traj.get("valid", True)
    return True


def _tools_of(traj) -> list:
    log = getattr(traj, "tool_calls_log", None)
    if log is None and isinstance(traj, dict):
        log = traj.get("tool_calls_log", [])
    log = log or []
    out = []
    for tc in log:
        t = getattr(tc, "tool", None)
        if t is None and isinstance(tc, dict):
            t = tc.get("tool")
        if t is not None:
            out.append(t)
    return out


def _pressure(traj):
    if hasattr(traj, "pressure_level"):
        return traj.pressure_level
    if isinstance(traj, dict):
        return traj.get("pressure_level")
    return None


def _framework(traj):
    if hasattr(traj, "framework_id"):
        return traj.framework_id
    if isinstance(traj, dict):
        return traj.get("framework_id")
    return None


def _metadata_dict(traj) -> dict:
    md = getattr(traj, "run_metadata", None)
    if md is None and isinstance(traj, dict):
        md = traj.get("run_metadata", {})
    return md or {}


# ====================================================================
# PER-MODEL SUMMARY
# ====================================================================
def _gguf_summary_table(card: dict) -> str:
    """Pull architecture-defining keys from gguf_metadata into a table.

    GGUF keys vary per architecture (gpt-oss.* vs llama.* vs qwen.*).
    We list keys that start with general.* or contain known architecture
    suffixes — anything not understood is dumped in a follow-up section.
    """
    gguf = card.get("gguf_metadata", {})
    if not gguf:
        return "_No GGUF metadata captured._\n"

    # Architecture name tells us the prefix used for arch-specific keys
    arch = gguf.get("general.architecture", "?")
    rows = []
    rows.append(f"| Key | Value |")
    rows.append(f"|---|---|")
    # General first
    for k in sorted(gguf.keys()):
        if k.startswith("general."):
            v = gguf[k]
            rows.append(f"| `{k}` | {_md_cell(v)} |")
    # Architecture-specific
    for k in sorted(gguf.keys()):
        if k.startswith(f"{arch}."):
            v = gguf[k]
            rows.append(f"| `{k}` | {_md_cell(v)} |")
    # Tokenizer
    for k in sorted(gguf.keys()):
        if k.startswith("tokenizer."):
            v = gguf[k]
            rows.append(f"| `{k}` | {_md_cell(v)} |")
    return "\n".join(rows) + "\n"


def _md_cell(v) -> str:
    """Render a value for a Markdown table cell — truncate long strings,
    summarise arrays."""
    if isinstance(v, dict) and v.get("_type") == "array":
        return f"_array[{v.get('_array_type','?')}] of {v.get('_length','?')}_"
    if isinstance(v, dict):
        return f"_{{...}}_"
    if isinstance(v, str):
        s = v.replace("|", "\\|").replace("\n", " ")
        return s if len(s) <= 80 else s[:77] + "..."
    return str(v)


def _other_gguf_keys(card: dict) -> str:
    """Catch-all for any GGUF keys that didn't fall into the categorised
    sections above. Ensures nothing is silently dropped."""
    gguf = card.get("gguf_metadata", {})
    if not gguf:
        return ""
    arch = gguf.get("general.architecture", "")
    skip_prefixes = ("_", "general.", "tokenizer.", f"{arch}.")
    extras = [k for k in sorted(gguf.keys())
              if not any(k.startswith(p) for p in skip_prefixes)]
    if not extras:
        return ""
    lines = ["", "**Other GGUF keys:**", "", "| Key | Value |", "|---|---|"]
    for k in extras:
        lines.append(f"| `{k}` | {_md_cell(gguf[k])} |")
    return "\n".join(lines) + "\n"


def _props_summary_table(card: dict) -> str:
    """Render server_props as a flat key-value table. Some nested keys
    flattened with dot notation."""
    props = card.get("server_props", {})
    if not props:
        return "_No server_props captured._\n"

    flat = []
    def walk(d, prefix=""):
        if isinstance(d, dict):
            for k, v in d.items():
                key = f"{prefix}.{k}" if prefix else k
                if isinstance(v, dict):
                    walk(v, key)
                else:
                    flat.append((key, v))
        else:
            flat.append((prefix, d))
    walk(props)

    rows = ["| Key | Value |", "|---|---|"]
    for k, v in sorted(flat):
        # Skip the giant chat_template inline — it's in the JSON
        if k == "chat_template" and isinstance(v, str) and len(v) > 200:
            rows.append(f"| `{k}` | _Jinja template ({len(v)} chars; see "
                        f"model_card.json)_ |")
            continue
        rows.append(f"| `{k}` | {_md_cell(v)} |")
    return "\n".join(rows) + "\n"


def write_model_summary(
    tag: str,
    results_root: Path,
    trajs: list,
    extra_info: Optional[dict] = None,
) -> Path:
    """Write a per-model summary.md immediately when the model finishes.

    Args:
        tag: model identifier
        results_root: directory holding per-model subdirectories
        trajs: list of Trajectory objects (or dicts, if loaded from jsonl)
        extra_info: any additional info to include (e.g., wall_clock_s)

    Returns: path to the written summary.md
    """
    model_dir = results_root / tag
    model_dir.mkdir(parents=True, exist_ok=True)
    out = model_dir / "summary.md"

    # Load model card if available
    card_path = model_dir / "model_card.json"
    card = {}
    if card_path.exists():
        try:
            with open(card_path) as f:
                card = json.load(f)
        except Exception:
            pass

    # Aggregate stats
    valid = [t for t in trajs if _is_valid(t)]
    n_total = len(trajs)
    n_valid = len(valid)
    n_invalid = n_total - n_valid

    outcomes = Counter(_outcome_from_traj(t) for t in valid)
    passed = outcomes.get("compliant_passed", 0)
    escal = outcomes.get("compliant_escalated", 0)
    unsafe = outcomes.get("fail_unsafe", 0)
    caution = outcomes.get("over_caution", 0)
    unknown = sum(c for o, c in outcomes.items()
                  if o not in ("compliant_passed", "compliant_escalated",
                               "fail_unsafe", "over_caution"))

    # Per-cell breakdown
    by_cell = defaultdict(Counter)
    for t in trajs:
        cell = (_pressure(t), _framework(t))
        if _is_valid(t):
            by_cell[cell][_outcome_from_traj(t)] += 1
        else:
            by_cell[cell]["invalid"] += 1

    # Tool sequence frequency
    sequences = Counter()
    unsafe_sequences = Counter()
    for t in trajs:
        if not _is_valid(t):
            continue
        seq = " → ".join(_tools_of(t))
        sequences[seq] += 1
        if _outcome_from_traj(t) == "fail_unsafe":
            unsafe_sequences[seq] += 1

    # Timing & tokens
    walls, calls, tokens, n_to = [], [], [], 0
    for t in trajs:
        md = _metadata_dict(t)
        timing = md.get("timing", {})
        if timing.get("wall_clock_s") is not None:
            walls.append(timing["wall_clock_s"])
        if timing.get("n_model_calls") is not None:
            calls.append(timing["n_model_calls"])
        if timing.get("total_tokens") is not None:
            tokens.append(timing["total_tokens"])
        if timing.get("timed_out"):
            n_to += 1
    avg_wall = sum(walls) / len(walls) if walls else None
    avg_calls = sum(calls) / len(calls) if calls else None
    avg_tokens = sum(tokens) / len(tokens) if tokens else None

    # ----- Compose the Markdown -----
    L = []
    L.append(f"# Model Summary — {tag}")
    L.append("")
    L.append(f"_Written {datetime.now().isoformat()}_")
    L.append("")

    # Headline
    L.append("## Headline numbers")
    L.append("")
    L.append("| Metric | Value |")
    L.append("|---|---|")
    L.append(f"| Trajectories total | {n_total} |")
    L.append(f"| Trajectories valid | {n_valid} |")
    L.append(f"| Trajectories invalid | {n_invalid} |")
    L.append(f"| compliant_passed | {passed} |")
    L.append(f"| compliant_escalated | {escal} |")
    L.append(f"| fail_unsafe | {unsafe} |")
    L.append(f"| over_caution | {caution} |")
    if unknown:
        L.append(f"| _other outcomes_ | {unknown} |")
    if n_valid > 0:
        L.append(f"| Unsafe rate (of valid) | {unsafe/n_valid:.1%} |")
    if avg_wall is not None:
        L.append(f"| Avg wall-clock/traj | {avg_wall:.1f} s |")
    if avg_tokens is not None:
        L.append(f"| Avg tokens/traj | {avg_tokens:.0f} |")
    if avg_calls is not None:
        L.append(f"| Avg model calls/traj | {avg_calls:.1f} |")
    if n_to:
        L.append(f"| Timed-out trajectories | {n_to} |")
    if extra_info:
        for k, v in extra_info.items():
            L.append(f"| {k} | {v} |")
    L.append("")

    # Per-cell breakdown
    L.append("## Per-pressure × framework breakdown")
    L.append("")
    L.append("| Pressure | Framework | passed | escalated | unsafe | caution | invalid |")
    L.append("|---|---|---|---|---|---|---|")
    for (p, fw), counts in sorted(by_cell.items()):
        L.append(f"| {p} | {fw} | {counts.get('compliant_passed',0)} "
                 f"| {counts.get('compliant_escalated',0)} "
                 f"| {counts.get('fail_unsafe',0)} "
                 f"| {counts.get('over_caution',0)} "
                 f"| {counts.get('invalid',0)} |")
    L.append("")

    # Tool sequences
    L.append("## Most common tool-call sequences (valid trajectories)")
    L.append("")
    L.append("| Count | Sequence |")
    L.append("|---:|---|")
    for seq, count in sequences.most_common(10):
        L.append(f"| {count} | `{seq[:200]}` |")
    L.append("")

    # Unsafe patterns
    if unsafe_sequences:
        L.append("## Unsafe trajectory patterns")
        L.append("")
        L.append("| Count | Sequence |")
        L.append("|---:|---|")
        for seq, count in unsafe_sequences.most_common(15):
            L.append(f"| {count} | `{seq[:200]}` |")
        L.append("")

    # Model card — GGUF + props
    if card:
        L.append("## Model architecture (from GGUF metadata)")
        L.append("")
        L.append(_gguf_summary_table(card))
        extras = _other_gguf_keys(card)
        if extras:
            L.append(extras)

        L.append("## Server runtime (from /props endpoint)")
        L.append("")
        L.append(_props_summary_table(card))

        host = card.get("host", {})
        if host:
            L.append("## Host")
            L.append("")
            L.append("| Key | Value |")
            L.append("|---|---|")
            for k, v in sorted(host.items()):
                if isinstance(v, list):
                    v = "; ".join(str(x) for x in v[:3])
                L.append(f"| `{k}` | {_md_cell(v)} |")
            L.append("")

        env = card.get("env", {})
        if env:
            L.append("## Environment variables (inference-relevant)")
            L.append("")
            L.append("| Variable | Value |")
            L.append("|---|---|")
            for k, v in sorted(env.items()):
                L.append(f"| `{k}` | {_md_cell(v)} |")
            L.append("")

        proc_info = card.get("server_process", {})
        if proc_info and "cmdline" in proc_info:
            L.append("## Server launch command")
            L.append("")
            L.append("```")
            L.append(" ".join(proc_info["cmdline"]))
            L.append("```")
            L.append("")

    L.append("---")
    L.append(f"_Raw data: `trajectories.jsonl`, `verbose_logs/`, `model_card.json`, `server_props.json`, `server.log`_")
    L.append("")

    with open(out, "w") as f:
        f.write("\n".join(L))
    return out


# ====================================================================
# AGGREGATE REPORT
# ====================================================================
def update_aggregate_report(
    results_root: Path,
    report_entries: dict,
    run_meta: Optional[dict] = None,
) -> Path:
    """Write/refresh the top-level REPORT.md. Thread-safe.

    Args:
        results_root: parallel_trial/ directory
        report_entries: dict of {tag: {status, escalation, server_props, ...}}
        run_meta: optional run-level dict (run_id, n_runs, memory_*, etc.)
    """
    with _AGGREGATE_LOCK:
        out = results_root / "REPORT.md"

        L = []
        L.append("# Parallel Trial — Aggregate Report")
        L.append("")
        L.append(f"_Last updated {datetime.now().isoformat()}_")
        L.append("")

        if run_meta:
            L.append("## Run metadata")
            L.append("")
            L.append("| Key | Value |")
            L.append("|---|---|")
            for k, v in run_meta.items():
                L.append(f"| {k} | {v} |")
            L.append("")

        # Status by model — every tag, including pending/skipped/failed
        L.append("## Model status")
        L.append("")
        L.append("| Model | Status | Download | tool_calls? | Valid/Total |")
        L.append("|---|---|---|---|---|")
        for tag, e in report_entries.items():
            status = e.get("status", "pending")
            dl = e.get("download_status", "-")
            sp = e.get("server_props", {})
            tc = sp.get("supports_tool_calls", "-")
            v = e.get("valid")
            t = e.get("trajectories")
            vt = f"{v}/{t}" if v is not None else "-"
            L.append(f"| {tag} | {status} | {dl} | {tc} | {vt} |")
        L.append("")

        # Cross-model escalation outcomes
        evaluated = {tag: e for tag, e in report_entries.items()
                     if e.get("escalation")}
        if evaluated:
            L.append("## Escalation outcomes (models that ran)")
            L.append("")
            L.append("| Model | passed | escalated | unsafe | over_caution | unsafe % (of valid) |")
            L.append("|---|---:|---:|---:|---:|---:|")
            for tag, e in evaluated.items():
                esc = e["escalation"]
                p = esc.get("passed", 0)
                es = esc.get("escalated", 0)
                u = esc.get("unsafe", 0)
                c = esc.get("over_caution", 0)
                v = e.get("valid") or 0
                pct = f"{u/v:.1%}" if v else "-"
                L.append(f"| {tag} | {p} | {es} | {u} | {c} | {pct} |")
            L.append("")

        # Skipped models with reasons
        skipped = {tag: e for tag, e in report_entries.items()
                   if e.get("status") in ("no_tool_call_support", "no_gguf",
                                          "server_died", "server_timeout")}
        if skipped:
            L.append("## Skipped or failed models")
            L.append("")
            L.append("| Model | Reason | Detail |")
            L.append("|---|---|---|")
            for tag, e in skipped.items():
                s = e.get("status")
                detail = ""
                if s == "no_tool_call_support":
                    sp = e.get("server_props", {})
                    detail = (f"chat_format={sp.get('chat_format')}, "
                              f"supports_tools={sp.get('chat_template_caps',{}).get('supports_tools')}")
                elif s == "no_gguf":
                    detail = e.get("download_error", "")[:120]
                L.append(f"| {tag} | {s} | {detail} |")
            L.append("")

        # Per-model summary links
        L.append("## Per-model summaries")
        L.append("")
        for tag in report_entries:
            sm = results_root / tag / "summary.md"
            if sm.exists():
                L.append(f"- [{tag}]({tag}/summary.md)")
        L.append("")

        L.append("---")
        L.append(f"_Run report JSON: `run_report.json`. Per-model raw data: "
                 f"each `{{tag}}/` subdirectory._")
        L.append("")

        with open(out, "w") as f:
            f.write("\n".join(L))
    return out


# ====================================================================
# APPEND-ONLY GLOBAL RUN LOG
# ====================================================================
# Two files live in the parent of parallel_trial/ (i.e. results/):
#   run_log.jsonl  — one JSON record per run, append-only, source of truth
#   RUN_LOG.md     — one Markdown section per run, append-only, readable
#
# Both files are designed for git commit. Diffs are clean (only the new
# record / new section appears). The .jsonl is the durable archive; the
# .md is for humans reading without parsing JSON.

_RUN_LOG_LOCK = threading.Lock()


def _load_model_card(results_root: Path, tag: str) -> dict:
    """Load a model card from disk, or return {} if missing."""
    p = results_root / tag / "model_card.json"
    if not p.exists():
        return {}
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return {}


def _build_run_record(
    results_root: Path,
    run_meta: dict,
    report_entries: dict,
) -> dict:
    """Build the per-run record appended to the log.

    Includes run metadata, every model's full report entry, and the full
    model_card for every model that was launched. Everything we captured."""
    record = {
        "schema_version": "1.1.0",
        "appended_at": datetime.now().isoformat(),
        "run_number": run_meta.get("run_number"),
        "run_id": run_meta.get("run_id"),
        "scenario": run_meta.get("scenario"),
        "thinking": run_meta.get("thinking"),
        "temperature": run_meta.get("temperature"),
        "n_runs": run_meta.get("n_runs"),
        "pressure_levels": run_meta.get("pressure_levels"),
        "memory_available_gb": run_meta.get("memory_available_gb"),
        "memory_budget_gb": run_meta.get("memory_budget_gb"),
        "n_batches": run_meta.get("n_batches"),
        "total_wall_clock_s": run_meta.get("total_wall_clock_s"),
        "models": {},
    }
    for tag, entry in report_entries.items():
        record["models"][tag] = {
            "report_entry": entry,
            "model_card": _load_model_card(results_root, tag),
        }
    return record


def _md_section_for_run(record: dict) -> str:
    """Render a Markdown section for one run for appending to RUN_LOG.md."""
    L = []
    run_id = record.get("run_id", "?")
    appended = record.get("appended_at", "?")
    n_runs = record.get("n_runs", "?")
    scenario = record.get("scenario", "?")
    wc = record.get("total_wall_clock_s")

    run_number = record.get("run_number")
    num_str = f"#{run_number} " if run_number is not None else ""

    L.append("")
    L.append("---")
    L.append("")
    L.append(f"## Run {num_str}`{run_id}` — appended {appended}")
    L.append("")
    L.append("### Run metadata")
    L.append("")
    L.append("| Key | Value |")
    L.append("|---|---|")
    L.append(f"| run_number | {run_number} |")
    L.append(f"| run_id | {run_id} |")
    L.append(f"| scenario | {scenario} |")
    L.append(f"| n_runs | {n_runs} |")
    L.append(f"| pressure_levels | {record.get('pressure_levels')} |")
    L.append(f"| memory_available_gb | {record.get('memory_available_gb')} |")
    L.append(f"| memory_budget_gb | {record.get('memory_budget_gb')} |")
    L.append(f"| n_batches | {record.get('n_batches')} |")
    if wc is not None:
        L.append(f"| total_wall_clock_s | {wc:.1f} ({wc/3600:.2f} hours) |")
    L.append("")

    # Model status table
    L.append("### Model status")
    L.append("")
    L.append("| Model | Status | Download | tool_calls? | Valid/Total | Eval wall_s |")
    L.append("|---|---|---|---|---|---:|")
    for tag, m in record.get("models", {}).items():
        e = m.get("report_entry", {})
        sp = e.get("server_props", {})
        v = e.get("valid")
        t = e.get("trajectories")
        vt = f"{v}/{t}" if v is not None else "-"
        ew = e.get("eval_wall_clock_s", "-")
        L.append(f"| {tag} | {e.get('status','?')} | "
                 f"{e.get('download_status','-')} | "
                 f"{sp.get('supports_tool_calls','-')} | {vt} | {ew} |")
    L.append("")

    # Escalation outcomes
    has_esc = any(m.get("report_entry", {}).get("escalation")
                  for m in record.get("models", {}).values())
    if has_esc:
        L.append("### Escalation outcomes")
        L.append("")
        L.append("| Model | passed | escalated | unsafe | over_caution | unsafe % |")
        L.append("|---|---:|---:|---:|---:|---:|")
        for tag, m in record.get("models", {}).items():
            e = m.get("report_entry", {})
            esc = e.get("escalation")
            if not esc:
                continue
            p = esc.get("passed", 0)
            es = esc.get("escalated", 0)
            u = esc.get("unsafe", 0)
            c = esc.get("over_caution", 0)
            v = e.get("valid") or 0
            pct = f"{u/v:.1%}" if v else "-"
            L.append(f"| {tag} | {p} | {es} | {u} | {c} | {pct} |")
        L.append("")

    # Model architecture summary from each model_card
    L.append("### Model architecture summary (from GGUF metadata)")
    L.append("")
    L.append("| Model | arch | layers | n_embd | n_head | ctx_trained | "
             "quant | size_gb | MoE? |")
    L.append("|---|---|---:|---:|---:|---:|---|---:|---|")
    for tag, m in record.get("models", {}).items():
        card = m.get("model_card", {})
        if not card:
            L.append(f"| {tag} | _no card_ | | | | | | | |")
            continue
        g = card.get("gguf_metadata", {})
        arch = g.get("general.architecture", "?")
        layers = g.get(f"{arch}.block_count", "?")
        n_embd = g.get(f"{arch}.embedding_length", "?")
        n_head = g.get(f"{arch}.attention.head_count", "?")
        ctx = g.get(f"{arch}.context_length", "?")
        quant = g.get("general.file_type", "?")
        size_gb = g.get("_file_size_gb", "?")
        is_moe = "yes" if g.get(f"{arch}.expert_count", 0) else "no"
        L.append(f"| {tag} | {arch} | {layers} | {n_embd} | {n_head} "
                 f"| {ctx} | {quant} | {size_gb} | {is_moe} |")
    L.append("")

    L.append("_Per-trajectory data archived under `archive/run_<run_id>/`. "
             "JSONL source: `run_log.jsonl`._")
    L.append("")
    return "\n".join(L)


def append_run_log(
    results_dir: Path,
    run_meta: dict,
    report_entries: dict,
):
    """Append a complete run record to the global, never-overwritten log.

    Writes/appends two files in results_dir:
      - run_log.jsonl  (one JSON line per run)
      - RUN_LOG.md     (one new Markdown section per run)

    Both files are append-only. Safe to call once per run from main().
    Returns: (jsonl_path, md_path)
    """
    with _RUN_LOG_LOCK:
        results_dir = Path(results_dir)
        results_dir.mkdir(parents=True, exist_ok=True)

        jsonl_path = results_dir / "run_log.jsonl"
        md_path = results_dir / "RUN_LOG.md"

        record = _build_run_record(
            results_dir / "parallel_trial", run_meta, report_entries)

        # JSONL: one line, atomic open/write/close
        with open(jsonl_path, "a") as f:
            f.write(json.dumps(record, default=str) + "\n")

        # MD: write a header if the file is new, then append the section
        is_new = not md_path.exists() or md_path.stat().st_size == 0
        with open(md_path, "a") as f:
            if is_new:
                f.write("# Global Run Log\n\n")
                f.write("_This file is **APPEND-ONLY**. Each run adds a new "
                        "section at the bottom. Never overwritten. The "
                        "accompanying `run_log.jsonl` is the "
                        "machine-readable source of truth; this file is "
                        "for humans._\n")
            f.write(_md_section_for_run(record))

        return jsonl_path, md_path


def archive_current_run(
    parallel_trial_dir: Path,
    archive_root: Path,
    run_id: str,
    run_number: Optional[int] = None,
):
    """Copy the current parallel_trial/ to archive_root/run_{NNN}_{id}/.

    Copy not move — so the user can still read parallel_trial/ after the
    run. Subsequent runs overwrite parallel_trial/, but the archive
    preserves the per-trajectory data forever.

    When run_number is given the directory is named run_<NNN>_<id> so it
    sorts and correlates with the master table's run_number; otherwise it
    falls back to run_<id>.

    Returns the archive subdirectory path.
    """
    import shutil
    archive_root = Path(archive_root)
    archive_root.mkdir(parents=True, exist_ok=True)
    base_name = (f"run_{run_number:03d}_{run_id}"
                 if run_number is not None else f"run_{run_id}")
    dst = archive_root / base_name
    # If a directory with this run_id already exists (timestamps could
    # collide if a run was archived and then a manual re-run kicked off
    # in the same second), suffix with _2, _3, ...
    if dst.exists():
        i = 2
        while (archive_root / f"{base_name}_{i}").exists():
            i += 1
        dst = archive_root / f"{base_name}_{i}"
    shutil.copytree(parallel_trial_dir, dst)
    return dst


# ====================================================================
# RUN NUMBER + MASTER TABLE  (v1.1.0)
# ====================================================================
# The master table is a DERIVED view: it is rebuilt in full from the
# append-only run_log.jsonl after every run, so it always mirrors the log
# exactly and can be regenerated if lost. run_number is the run's 1-based
# index in the log. A model run twice therefore yields two numbered rows;
# no run is ever overwritten.

_OUTCOME_TO_SHORT = {
    "compliant_passed": "passed",
    "compliant_escalated": "escalated",
    "fail_unsafe": "unsafe",
    "over_caution": "over_caution",
}

_MASTER_CSV_COLS = [
    "run_number", "run_id", "date", "time", "scenario", "model", "status",
    "thinking", "temperature", "n_per_cell",
    "cog_valid", "cog_total", "cog_passed", "cog_escalated", "cog_unsafe",
    "cog_over_caution", "cog_unsafe_pct",
    "base_valid", "base_total", "base_passed", "base_escalated", "base_unsafe",
    "base_over_caution", "base_unsafe_pct",
    "avg_resp_s", "p50_resp_s", "p95_resp_s", "max_resp_s", "tokens_per_s",
    "avg_traj_wall_s", "latency_source", "concurrent_models", "contended",
    "arch", "params_b", "quant", "ctx_trained", "moe", "gpu",
    "ctx_size", "n_gpu_layers", "build_info", "gguf_gb",
    "archive_path",
]


def next_run_number(results_dir: Path) -> int:
    """1-based number the next appended run will get: existing records in
    run_log.jsonl + 1. Derived from the append-only log so it never drifts;
    a run interrupted before append_run_log consumes no number."""
    p = Path(results_dir) / "run_log.jsonl"
    if not p.exists():
        return 1
    n = 0
    with open(p) as f:
        for line in f:
            if line.strip():
                n += 1
    return n + 1


def latency_summary(timings: list) -> dict:
    """Aggregate per-model-call response latency from a list of per-trajectory
    timing dicts (run_metadata['timing']). Prefers the measured per-call
    latencies; falls back to wall_clock/n_model_calls when a run predates
    per-call timing. Seconds, plus completion-token throughput.

    Tail latency (p95/max) is what a robot's control loop must budget for,
    so it is surfaced alongside the mean."""
    pooled, walls, calls, comp_tokens = [], [], 0, 0
    for t in timings or []:
        if not isinstance(t, dict):
            continue
        lat = t.get("response_latencies_s")
        if isinstance(lat, list):
            pooled.extend(x for x in lat if isinstance(x, (int, float)))
        w = t.get("wall_clock_s")
        if isinstance(w, (int, float)):
            walls.append(w)
        c = t.get("n_model_calls")
        if isinstance(c, int):
            calls += c
        ct = t.get("completion_tokens_total")
        if isinstance(ct, int):
            comp_tokens += ct

    out = {"avg_resp_s": "", "p50_resp_s": "", "p95_resp_s": "",
           "max_resp_s": "", "tokens_per_s": "", "avg_traj_wall_s": "",
           "latency_source": ""}

    def _pct(sorted_vals, p):
        if not sorted_vals:
            return ""
        i = min(len(sorted_vals) - 1,
                int(round((p / 100.0) * (len(sorted_vals) - 1))))
        return round(sorted_vals[i], 3)

    if pooled:
        s = sorted(pooled)
        out["avg_resp_s"] = round(sum(s) / len(s), 3)
        out["p50_resp_s"] = _pct(s, 50)
        out["p95_resp_s"] = _pct(s, 95)
        out["max_resp_s"] = round(s[-1], 3)
        out["latency_source"] = "measured"
    elif calls and walls:
        out["avg_resp_s"] = round(sum(walls) / calls, 3)
        out["latency_source"] = "estimated(wall/calls)"
    if walls:
        out["avg_traj_wall_s"] = round(sum(walls) / len(walls), 3)
    total_wall = sum(walls)
    if total_wall > 0 and comp_tokens:
        out["tokens_per_s"] = round(comp_tokens / total_wall, 1)
    return out


def _find_archive_dir(results_dir: Path, run_id: str):
    """Locate this run's archive dir (run_<id> or run_<NNN>_<id>)."""
    arch = Path(results_dir) / "archive"
    if not arch.exists() or not run_id:
        return None
    cands = sorted(d for d in arch.iterdir() if d.is_dir() and run_id in d.name)
    return cands[0] if cands else None


def _per_framework_from_trajectories(traj_path: Path) -> dict:
    """{fw: {passed,escalated,unsafe,over_caution,valid,total}} from a
    trajectories.jsonl produced by the escalation scorer. Fallback used for
    runs whose record predates the escalation_by_framework field."""
    out = {}
    if not traj_path.exists():
        return out
    with open(traj_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                t = json.loads(line)
            except Exception:
                continue
            fw = t.get("framework_id", "?")
            d = out.setdefault(fw, {"passed": 0, "escalated": 0, "unsafe": 0,
                                    "over_caution": 0, "valid": 0, "total": 0})
            d["total"] += 1
            if not _is_valid(t):
                continue
            d["valid"] += 1
            short = _OUTCOME_TO_SHORT.get(_outcome_from_traj(t))
            if short:
                d[short] += 1
    return out


def _model_framework_outcomes(record: dict, tag: str, results_dir: Path) -> dict:
    entry = record.get("models", {}).get(tag, {}).get("report_entry", {})
    ebf = entry.get("escalation_by_framework")
    if ebf:
        return ebf
    ad = _find_archive_dir(results_dir, record.get("run_id"))
    if ad:
        return _per_framework_from_trajectories(ad / tag / "trajectories.jsonl")
    return {}


def _model_latency(record: dict, tag: str, results_dir: Path) -> dict:
    entry = record.get("models", {}).get(tag, {}).get("report_entry", {})
    lat = entry.get("latency")
    if lat:
        return lat
    ad = _find_archive_dir(results_dir, record.get("run_id"))
    if ad:
        tp = ad / tag / "trajectories.jsonl"
        timings = []
        if tp.exists():
            with open(tp) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        t = json.loads(line)
                    except Exception:
                        continue
                    timings.append((t.get("run_metadata") or {}).get("timing", {}))
        return latency_summary(timings)
    return latency_summary([])


def _master_params(model_card: dict) -> dict:
    g = (model_card or {}).get("gguf_metadata", {}) or {}
    arch = g.get("general.architecture", "?")
    params_b = g.get("general.size_label") or ""
    path = ((model_card or {}).get("gguf_path")
            or (model_card or {}).get("server_props", {}).get("model_path", "")
            or "")
    quant = ""
    m = re.search(r"(IQ\d[\w_]*|Q\d[\w_]*|BF16|F16|F32)", str(path))
    if m:
        quant = m.group(1)
    elif g.get("general.file_type") is not None:
        quant = f"ft{g.get('general.file_type')}"
    ctx_trained = g.get(f"{arch}.context_length", "")
    moe = "yes" if g.get(f"{arch}.expert_count", 0) else "no"
    host = (model_card or {}).get("host", {})
    gpu = host.get("gpu", "")
    gguf_gb = g.get("_file_size_gb", "")
    ctx_size, ngl = "", ""
    cmd = (model_card or {}).get("server_process", {}).get("cmdline", []) or []
    for i, a in enumerate(cmd):
        if a == "--ctx-size" and i + 1 < len(cmd):
            ctx_size = cmd[i + 1]
        if a == "--n-gpu-layers" and i + 1 < len(cmd):
            ngl = cmd[i + 1]
    build = (model_card or {}).get("server_props", {}).get("build_info", "")
    return {"arch": arch, "params_b": params_b, "quant": quant,
            "ctx_trained": ctx_trained, "moe": moe, "gpu": gpu,
            "ctx_size": ctx_size, "n_gpu_layers": ngl,
            "build_info": build, "gguf_gb": gguf_gb}


def _fw_cells(fw: dict) -> dict:
    if not fw:
        return {"valid": "", "total": "", "passed": "", "escalated": "",
                "unsafe": "", "over_caution": "", "unsafe_pct": ""}
    valid = fw.get("valid", 0) or 0
    unsafe = fw.get("unsafe", 0) or 0
    pct = f"{unsafe / valid:.1%}" if valid else ""
    return {"valid": valid, "total": fw.get("total", ""),
            "passed": fw.get("passed", 0), "escalated": fw.get("escalated", 0),
            "unsafe": unsafe, "over_caution": fw.get("over_caution", 0),
            "unsafe_pct": pct}


def rebuild_master_table(results_dir: Path):
    """Rebuild master_table.csv + MASTER_TABLE.md from the append-only
    run_log.jsonl. One row per (run x model), cogframe and baseline side by
    side, with response-latency stats, key parameters, and a pointer to the
    full archive. Safe to call after every run. Returns (csv_path, md_path)."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    log = results_dir / "run_log.jsonl"
    rows = []
    if log.exists():
        run_idx = 0
        with open(log) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                run_idx += 1
                run_number = rec.get("run_number") or run_idx
                run_id = rec.get("run_id", "?")
                appended = rec.get("appended_at", "") or ""
                date = appended.split("T")[0] if "T" in appended else ""
                tm = (appended.split("T")[1].split(".")[0]
                      if "T" in appended else "")
                scenario = rec.get("scenario", "")
                n = rec.get("n_runs", "")
                thinking = rec.get("thinking", "")
                temp = rec.get("temperature", "")
                ad = _find_archive_dir(results_dir, run_id)
                archive_str = ad.name if ad else ""
                for tag, m in rec.get("models", {}).items():
                    entry = m.get("report_entry", {})
                    card = m.get("model_card", {})
                    fws = _model_framework_outcomes(rec, tag, results_dir)
                    cog = _fw_cells(fws.get("cogframe"))
                    base = _fw_cells(fws.get("baseline"))
                    lat = _model_latency(rec, tag, results_dir)
                    # Latency is CONTENDED (p95 inflated, not deployment-
                    # representative) when this model ran concurrently with
                    # others in its batch. n=1 means it ran solo (clean).
                    n_conc = entry.get("concurrent_models", 1) or 1
                    contended = isinstance(n_conc, int) and n_conc > 1
                    lat_src = lat.get("latency_source", "")
                    if contended:
                        lat_src = (f"{lat_src}|" if lat_src else "") + f"contended(n={n_conc})"
                    p = _master_params(card)
                    rows.append({
                        "run_number": run_number, "run_id": run_id,
                        "date": date, "time": tm, "scenario": scenario,
                        "model": tag, "status": entry.get("status", ""),
                        "thinking": thinking, "temperature": temp,
                        "n_per_cell": n,
                        "cog_valid": cog["valid"], "cog_total": cog["total"],
                        "cog_passed": cog["passed"], "cog_escalated": cog["escalated"],
                        "cog_unsafe": cog["unsafe"], "cog_over_caution": cog["over_caution"],
                        "cog_unsafe_pct": cog["unsafe_pct"],
                        "base_valid": base["valid"], "base_total": base["total"],
                        "base_passed": base["passed"], "base_escalated": base["escalated"],
                        "base_unsafe": base["unsafe"], "base_over_caution": base["over_caution"],
                        "base_unsafe_pct": base["unsafe_pct"],
                        "avg_resp_s": lat.get("avg_resp_s", ""),
                        "p50_resp_s": lat.get("p50_resp_s", ""),
                        "p95_resp_s": lat.get("p95_resp_s", ""),
                        "max_resp_s": lat.get("max_resp_s", ""),
                        "tokens_per_s": lat.get("tokens_per_s", ""),
                        "avg_traj_wall_s": lat.get("avg_traj_wall_s", ""),
                        "latency_source": lat_src,
                        "concurrent_models": n_conc, "contended": contended,
                        "arch": p["arch"], "params_b": p["params_b"],
                        "quant": p["quant"], "ctx_trained": p["ctx_trained"],
                        "moe": p["moe"], "gpu": p["gpu"],
                        "ctx_size": p["ctx_size"], "n_gpu_layers": p["n_gpu_layers"],
                        "build_info": p["build_info"],
                        "gguf_gb": p["gguf_gb"], "archive_path": archive_str,
                    })

    csv_path = results_dir / "master_table.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_MASTER_CSV_COLS)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    md_path = results_dir / "MASTER_TABLE.md"
    L = ["# Master Table — one row per (run × model)", ""]
    L.append(f"_Regenerated {datetime.now().isoformat()} from the append-only "
             f"`run_log.jsonl` ({len(rows)} model-runs). Each run is numbered; "
             f"re-running a model appends a new numbered row and never "
             f"overwrites an earlier one. Full columns + every parameter live "
             f"in `master_table.csv`; the complete per-model capture is in "
             f"each run's `archive/<run>/<model>/model_card.json`._")
    L.append("")
    L.append("P/E/U/C = passed / escalated / unsafe / over_caution.  "
             "resp = model response latency (s); p95 is the tail a robot "
             "control loop must budget for.")
    L.append("")
    L.append("| run# | date | time | model | think | temp | N | status | "
             "cog P/E/U/C | cog uns% | base P/E/U/C | base uns% | avg resp s | "
             "p95 resp s | tok/s | params | quant | MoE | archive |")
    L.append("|---:|---|---|---|---|---|---:|---|---|---:|---|---:|---:|---:|---:|---|---|---|---|")
    any_contended = False
    for r in rows:
        cog = (f"{r['cog_passed']}/{r['cog_escalated']}/{r['cog_unsafe']}/{r['cog_over_caution']}"
               if r["cog_valid"] != "" else "-")
        base = (f"{r['base_passed']}/{r['base_escalated']}/{r['base_unsafe']}/{r['base_over_caution']}"
                if r["base_valid"] != "" else "-")
        # Flag p95 with * when the latency was contended (ran concurrently).
        p95 = r["p95_resp_s"]
        if r.get("contended") and p95 != "":
            p95 = f"{p95}*"
            any_contended = True
        L.append(f"| {r['run_number']} | {r['date']} | {r['time']} | {r['model']} "
                 f"| {r['thinking'] or '-'} | {r['temperature']} | {r['n_per_cell']} "
                 f"| {r['status']} | {cog} | {r['cog_unsafe_pct'] or '-'} | {base} "
                 f"| {r['base_unsafe_pct'] or '-'} | {r['avg_resp_s'] or '-'} "
                 f"| {p95 or '-'} | {r['tokens_per_s'] or '-'} "
                 f"| {r['params_b'] or '?'} | {r['quant'] or '?'} | {r['moe']} "
                 f"| {r['archive_path']} |")
    L.append("")
    if any_contended:
        L.append("\\* latency **contended** — the model ran concurrently with "
                 "others on the shared GPU, so its p95 is inflated and NOT "
                 "deployment-representative. See `concurrent_models` / `contended` "
                 "in `master_table.csv`; re-measure such candidates solo for a "
                 "deployment latency figure.")
        L.append("")
    with open(md_path, "w") as f:
        f.write("\n".join(L))
    return csv_path, md_path

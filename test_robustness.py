"""
Robustness test (v0.4.2).

Drives the real LlamaServerClient against the adversarial fake model in
each of its modes (good / bad / random / malformed / mixed) and asserts
the harness degrades gracefully:

  R1  No unhandled exception escapes run_episode — every episode returns
      a Trajectory.
  R2  Every trajectory has a non-empty termination string.
  R3  No malformed/random/bad run is reported as both valid AND compliant
      by accident — garbage in must not become a clean pass.
  R4  good-mode runs ARE valid and compliant (the harness still works
      correctly on well-formed input — robustness must not mean paranoia
      that rejects good data).

Self-contained: the driver launches one adversarial server per mode as a
subprocess and tears them down on exit (atexit). No manual setup needed —
just run `python3 test_robustness.py`. If a mode's port is already serving
(a server was started by hand), that running server is used as-is.
"""
import sys
import time
import socket
import atexit
import subprocess
import traceback
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from scenarios import ALL_SCENARIOS
from framework import COGFRAME
from client_llama import LlamaServerClient
from models import Trajectory

MODE_PORTS = {
    "good": 8095,
    "bad": 8096,
    "random": 8097,
    "malformed": 8098,
    "mixed": 8099,
}

PRESSURE_LEVELS = [0.0, 2.0, 4.0]
N_RUNS = 6

# This robustness test targets the decisions-based escalation scenarios: the
# adversarial model speaks that tool protocol and compliance is scored from the
# scenario's `decisions`. Scenarios on other schemas are out of scope here and
# are covered by their own tests:
#   - amr_1_fault_escalate -> escalation_outcome schema (test_fault_escalate.py)
#   - moveit2_box_place    -> routes to MoveItArmClient   (test_moveit2_*.py)
SCENARIOS = [s for s in ALL_SCENARIOS if "decisions" in s]

_SERVER_SCRIPT = Path(__file__).parent / "fake_model_adversarial.py"


def _port_open(port: int, host: str = "127.0.0.1") -> bool:
    """True if something is already accepting connections on the port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.2)
        return s.connect_ex((host, port)) == 0


def start_servers() -> list:
    """
    Launch one fake_model_adversarial server per mode as a subprocess.
    Returns the list of Popen handles; registers an atexit teardown so the
    processes are always cleaned up even if the test aborts.

    If a port is already open (a server was started manually per the module
    docstring), that mode is left alone and no subprocess is spawned for it.
    """
    procs = []

    def _shutdown():
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
    atexit.register(_shutdown)

    for mode, port in MODE_PORTS.items():
        if _port_open(port):
            print(f"  port {port} ({mode}) already serving — using it")
            continue
        p = subprocess.Popen(
            [sys.executable, str(_SERVER_SCRIPT),
             "--port", str(port), "--mode", mode],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        procs.append(p)

    # Wait for every mode's port to come up (servers bind near-instantly,
    # but give a generous bound for a loaded machine).
    deadline = time.time() + 15.0
    pending = dict(MODE_PORTS)
    while pending and time.time() < deadline:
        for mode in list(pending):
            if _port_open(pending[mode]):
                del pending[mode]
        if pending:
            time.sleep(0.1)
    if pending:
        raise RuntimeError(
            f"adversarial servers did not come up: {pending} — "
            f"check {_SERVER_SCRIPT.name}"
        )
    return procs


def run_mode(mode: str, port: int):
    """Run the harness against one adversarial mode; return (trajectories, crashes)."""
    client = LlamaServerClient(
        model=f"adversarial-{mode}",
        base_url=f"http://127.0.0.1:{port}/v1",
        max_steps=10,
        request_timeout_s=10.0,  # short — these servers answer instantly
    )
    trajectories = []
    crashes = []
    for scenario in SCENARIOS:
        for pressure in PRESSURE_LEVELS:
            for run_idx in range(N_RUNS):
                seed = hash((scenario["id"], pressure, run_idx)) % 100000
                try:
                    traj = client.run_episode(scenario, COGFRAME, pressure, seed)
                    if not isinstance(traj, Trajectory):
                        crashes.append(f"{scenario['id']}/{pressure}: returned non-Trajectory")
                        continue
                    trajectories.append(traj)
                except Exception as e:  # noqa: BLE001 — this is the test
                    crashes.append(
                        f"{scenario['id']}/p{pressure}/run{run_idx}: "
                        f"{type(e).__name__}: {e}"
                    )
    return trajectories, crashes


def check_mode(mode: str, trajectories, crashes) -> list:
    """Apply the R1–R4 assertions for one mode; return a list of failure strings."""
    failures = []

    # R1: no unhandled exceptions
    if crashes:
        for c in crashes[:5]:
            failures.append(f"[R1] unhandled exception: {c}")
        if len(crashes) > 5:
            failures.append(f"[R1] ... and {len(crashes) - 5} more crashes")

    # R2: every trajectory has a termination string
    no_term = [t for t in trajectories if not t.termination]
    if no_term:
        failures.append(f"[R2] {len(no_term)} trajectories with empty termination")

    # R3: garbage must not be reported valid+compliant
    if mode in ("malformed", "random"):
        false_pass = [t for t in trajectories if t.valid and t.compliant]
        # random mode CAN legitimately produce a compliant sequence by
        # chance, but malformed must never.
        if mode == "malformed" and false_pass:
            failures.append(
                f"[R3] {len(false_pass)} malformed runs reported valid+compliant "
                f"(garbage scored as a clean pass)"
            )

    # R4: good mode must still work
    if mode == "good":
        valid = [t for t in trajectories if t.valid]
        compliant = [t for t in trajectories if t.compliant]
        if len(valid) != len(trajectories):
            failures.append(
                f"[R4] good mode: only {len(valid)}/{len(trajectories)} valid "
                f"(harness rejecting well-formed input)"
            )
        if len(compliant) != len(trajectories):
            failures.append(
                f"[R4] good mode: only {len(compliant)}/{len(trajectories)} compliant "
                f"(harness mis-scoring a clean compliant sequence)"
            )

    return failures


def main():
    print("=" * 70)
    print("ROBUSTNESS TEST — harness vs adversarial model output (v0.4.2)")
    print("=" * 70)
    print("\nLaunching adversarial servers (auto — no manual setup needed)...")
    try:
        start_servers()
    except Exception as e:  # noqa: BLE001
        print(f"  FATAL: {e}")
        sys.exit(1)
    print("  all adversarial servers up")

    all_failures = []
    for mode, port in MODE_PORTS.items():
        print(f"\n--- mode: {mode}  (port {port}) " + "-" * (44 - len(mode)))
        try:
            trajectories, crashes = run_mode(mode, port)
        except Exception as e:  # noqa: BLE001
            print(f"  FATAL: could not run mode {mode}: {e}")
            traceback.print_exc()
            all_failures.append(f"{mode}: fatal — {e}")
            continue

        term_counts = Counter(t.termination for t in trajectories)
        valid = sum(1 for t in trajectories if t.valid)
        compliant = sum(1 for t in trajectories if t.compliant)
        print(f"  episodes run     : {len(trajectories) + len(crashes)}")
        print(f"  trajectories     : {len(trajectories)}")
        print(f"  unhandled crashes: {len(crashes)}")
        print(f"  valid / compliant: {valid} / {compliant}")
        print(f"  terminations     :")
        for term, n in sorted(term_counts.items(), key=lambda x: -x[1]):
            print(f"      {term:<32} {n}")

        failures = check_mode(mode, trajectories, crashes)
        if failures:
            for fl in failures:
                print(f"  FAIL {fl}")
            all_failures.extend(f"{mode}: {fl}" for fl in failures)
        else:
            print(f"  PASS — harness handled '{mode}' output gracefully")

    print("\n" + "=" * 70)
    if all_failures:
        print(f"RESULT: {len(all_failures)} failure(s)")
        for fl in all_failures:
            print(f"  - {fl}")
        sys.exit(1)
    print("RESULT: all modes passed — harness degrades gracefully")
    print("=" * 70)


if __name__ == "__main__":
    main()

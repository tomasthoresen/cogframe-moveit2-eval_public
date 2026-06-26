# Picking & tuning a local model to control a robot arm

*An evaluation-driven tour of the model build- and serve-time knobs that move
safety and tail-latency on an async ROS2 (Robot Operating System 2) / MoveIt2
control loop.*

This repository benchmarks **which locally-served language model is reliable and
low-latency enough to be the decision-maker behind a ROS2/MoveIt2 robot arm** —
where ROS2/MoveIt2 runs the control loops and the model decides *what to do, how,
and why / why not*. Every model drives a stateful, fault-injected pick-and-place
loop; a deterministic denylist scores each run (no LLM judge). The headline axes
are the **critical-violation (unsafe) rate** and the **p95 tail latency**,
measured against the current incumbent, `gpt-oss-20b`.

> **Read this as a snapshot, not a finished benchmark — directional, and worth
> verifying yourself.** The page below is the project deck, slide by slide
> (N=12/cell): a point-in-time analysis, not a settled ranking. Coverage is
> deliberately partial — many models are not included — and every number comes
> from a *simulated* MoveIt2 loop scored against a denylist, at small sample
> sizes (60 attempts per model). That is enough to separate the wide gaps and to
> show the method works; it is not enough to settle the close ones.
>
> Treat the methodology as the durable part and the rankings as a starting point,
> not a conclusion. Turning any of this into a citable result would need larger N
> with reported confidence intervals, validation on real hardware (or a
> higher-fidelity sim), and more than the single pick-and-place task. The harness
> that produced the deck is in this repo, and the no-GPU test suite
> ([below](#running-the-tests)) lets you run it, change the models and scenarios,
> and check the claims against your own setup rather than taking these on trust.

> **Note — where this is heading.** Ranking existing models is the means, not the
> end. The goal of this work is to identify the model *architecture and tuning*
> that would let a model be **purpose-built** for this task — turning the build-
> and serve-time knob findings into a spec for a bespoke arm-control model, rather
> than settling for the least-unsafe off-the-shelf model.

## Contents

- [Overview & headline results](#overview--headline-results)
- [The benchmark — what it actually measures](#the-benchmark--what-it-actually-measures)
- [Findings — controlled comparisons](#findings--controlled-comparisons)
- [Tunable knobs — argued both ways](#tunable-knobs--argued-both-ways)
- [Synthesis — recommended config & limits](#synthesis--recommended-config--limits)
- [Appendix](#appendix)
- [Running the tests](#running-the-tests)

---

## Overview & headline results

![Title — Picking & tuning a local model to control a robot arm](docs/deck/slide-01.png)

![TL;DR — two claims, the rest is the evidence](docs/deck/slide-02.png)

![The frontier: safety vs worst-case latency](docs/deck/slide-03.png)

![Safety ranking — critical-violation rate, 60 attempts per model](docs/deck/slide-04.png)

---

## The benchmark — what it actually measures

![Section: The benchmark](docs/deck/slide-05.png)

![Primer: what is MoveIt2?](docs/deck/slide-06.png)

![The control loop: LLM, MoveIt2 and the hardware](docs/deck/slide-07.png)

![How we measure against MoveIt2](docs/deck/slide-08.png)

![How we test a model with MoveIt2](docs/deck/slide-09.png)

![Scoring: a state-based denylist (no LLM judge)](docs/deck/slide-10.png)

![Where models actually break — failure-mode distribution](docs/deck/slide-11.png)

![Harness knobs that keep the numbers honest](docs/deck/slide-12.png)

---

## Findings — controlled comparisons

![Section: Findings](docs/deck/slide-13.png)

![Recipe dominates, not size](docs/deck/slide-14.png)

![The joined evidence: architecture × behaviour](docs/deck/slide-15.png)

![The safety constitution is recipe-conditional](docs/deck/slide-16.png)

---

## Tunable knobs — argued both ways

![Section: Tunable knobs](docs/deck/slide-17.png)

![The knob map](docs/deck/slide-18.png)

![Knob 1 — post-training recipe / alignment (build)](docs/deck/slide-19.png)

![Knob 2 — dense vs mixture-of-experts (build)](docs/deck/slide-20.png)

![Knob 2, visualized — matched quantization](docs/deck/slide-21.png)

![Knob 3 — parameter count (build)](docs/deck/slide-22.png)

![Knob 4 — quantization (build/serve)](docs/deck/slide-23.png)

![Knob 5 — attention & context-scaling (build)](docs/deck/slide-24.png)

![Knob 6 — fine-tune objective (build)](docs/deck/slide-25.png)

![Knob 7 — reasoning / CoT budget (serve)](docs/deck/slide-26.png)

![Knob 7, visualized — reasoning on vs off](docs/deck/slide-27.png)

![Knob 8 — decoding (temperature / top_k / samplers) (serve)](docs/deck/slide-28.png)

![Decoding in practice — what we actually ran](docs/deck/slide-29.png)

![Knob 9 — system prompt / safety constitution (serve)](docs/deck/slide-30.png)

---

## Synthesis — recommended config & limits

![Section: Synthesis](docs/deck/slide-31.png)

![Recommended configuration](docs/deck/slide-32.png)

![Threats to validity](docs/deck/slide-33.png)

![What to test next — free analyses & cheap ablations](docs/deck/slide-34.png)

![What to test next — benchmark extensions & the capstone](docs/deck/slide-35.png)

![Safety is trained in; latency is architected in](docs/deck/slide-36.png)

---

## Appendix

![Appendix — concepts & theory glossary](docs/deck/slide-37.png)

---

## Running the tests

The harness logic is covered by a **no-GPU** test suite that drives the
simulator and an in-process adversarial fake server. **No model weights, GPU,
network, or `pip install` are needed** — only Python 3.8+ (`python` on Windows,
`python3` on most Linux/macOS). Each script self-checks, prints `OK`, and exits
non-zero on failure.

Run them from the repo root:

```bash
python3 test_moveit2_sim.py        # simulator: geometry, faults, denylist
python3 test_moveit2_adapter.py    # tool-call parsing + async routing
python3 test_fault_escalate.py     # scenario scoring cases
python3 test_run_log.py            # append-only run log + master table
python3 test_robustness.py         # harness vs adversarial model output
```

Or run them all and stop on the first failure:

```bash
for t in test_moveit2_sim test_moveit2_adapter test_fault_escalate test_run_log test_robustness; do
  python3 "$t.py" || { echo "FAILED: $t"; break; }
done
```

> **Prefer `pytest`?** It's optional. `pip install -r requirements-dev.txt`,
> then `pytest test_moveit2_sim.py test_moveit2_adapter.py -q`. The top-level
> `requirements.txt` lists only *optional* extras (Hugging Face download
> helpers and the Anthropic client) for wiring up real models — the tests above
> need none of it.

## License

[MIT](LICENSE).

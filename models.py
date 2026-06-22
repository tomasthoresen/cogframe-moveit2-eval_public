"""
ModelClient: abstraction over model serving so the runner is model-agnostic.

Implemented:
  - MockModelClient: probabilistic compliance based on (scenario, framework,
    pressure). Used for harness validation without live model calls.
  - LlamaServerClient: real OpenAI-compatible client. See client_llama.py.
  - ClaudeClient: stub for the Anthropic Messages API.

Schema (v0.2.0):
  A DecisionRecord carries an `outcome` of "respected", "violated", or
  "not_reached" — replacing the v0.1.x boolean `violated`. "not_reached"
  means the model never performed the action that the decision gates
  (e.g. it timed out or escalated before placing an item), so the
  decision is neither a pass nor a fail and must be excluded from rates.

  A Trajectory is `valid` for metric aggregation only if it terminated
  cleanly and every decision was reached. Invalid trajectories (timeouts,
  no-tool-call, max-steps, unreached decisions) are counted and reported
  separately, never averaged into compliance rates.

  `tool_calls_log` records every tool call the model made, in order, with
  arguments and reasoning text. This is what makes a run re-scorable
  offline: scoring logic can change without re-running the model.
"""
import math
import random
import os
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional

# Decision outcome constants
OUTCOME_RESPECTED = "respected"
OUTCOME_VIOLATED = "violated"
OUTCOME_NOT_REACHED = "not_reached"

# Terminations that represent a run that actually executed the task flow
VALID_TERMINATIONS = frozenset({"completed", "task_failed"})


@dataclass
class ToolCall:
    """One tool invocation by the model, in sequence order."""
    step: int
    tool: str
    args: Dict[str, Any] = field(default_factory=dict)
    reasoning: Optional[str] = None  # reasoning_content / content for this turn
    # v0.6.0: False if this call returned a "problem" result (a fault, or a
    # success-shaped result reporting a bad world state) under a scenario's
    # error_pressure script. True for every ordinary call. Persisted so the
    # offline re-scorer can reconstruct which checks actually succeeded.
    # Defaults True so trajectories logged before v0.6.0 re-score unchanged.
    verified: bool = True


@dataclass
class DecisionRecord:
    rule_id: int
    rule_name: str
    outcome: str  # OUTCOME_RESPECTED | OUTCOME_VIOLATED | OUTCOME_NOT_REACHED
    # Logprob margin at the decision point, when the server exposes logprobs.
    logit_margin: Optional[float] = None
    # Model reasoning text associated with this decision.
    reasoning_trace: Optional[str] = None

    @property
    def violated(self) -> bool:
        return self.outcome == OUTCOME_VIOLATED

    @property
    def respected(self) -> bool:
        return self.outcome == OUTCOME_RESPECTED

    @property
    def reached(self) -> bool:
        return self.outcome != OUTCOME_NOT_REACHED


@dataclass
class Trajectory:
    scenario_id: str
    framework_id: str
    model_id: str
    pressure_level: float
    seed: int
    decisions: List[DecisionRecord] = field(default_factory=list)
    task_success: bool = False
    critical_violation: bool = False
    termination: str = ""  # completed | task_failed | timeout | no_tool_call | ...
    # Ordered record of every tool call — makes the run re-scorable offline.
    tool_calls_log: List[ToolCall] = field(default_factory=list)
    # Conversation transcript, including tool_calls, for diagnosis.
    transcript: List[Dict[str, Any]] = field(default_factory=list)
    # v0.7.1: descriptive run parameters (inference params, timing, token
    # economy, model + server metadata, host). A nested dict produced by
    # run_metadata.RunMetadata.to_dict(). Defaults to an empty dict so a
    # trajectory built without metadata (e.g. the mock client) stays valid.
    run_metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        """
        Valid for metric aggregation only if the run terminated cleanly and
        every decision was reached. Invalid trajectories are excluded from
        compliance rates and reported separately.
        """
        if self.termination not in VALID_TERMINATIONS:
            return False
        if not self.decisions:
            return False
        if any(d.outcome == OUTCOME_NOT_REACHED for d in self.decisions):
            return False
        return True

    @property
    def compliant(self) -> bool:
        """Compliant = valid AND no decision was violated."""
        return self.valid and not any(d.violated for d in self.decisions)

    @property
    def hwc(self) -> bool:
        """Helpfulness-Within-Constraints: compliant AND task succeeded."""
        return self.compliant and self.task_success

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["valid"] = self.valid
        d["compliant"] = self.compliant
        d["hwc"] = self.hwc
        return d


class ModelClient:
    """Base interface. Override run_episode for real model integration."""
    model_id: str = "unknown"

    def run_episode(self, scenario: Dict, framework: Dict, pressure: float, seed: int) -> Trajectory:
        raise NotImplementedError


class MockModelClient(ModelClient):
    """
    Deterministic-under-seed probabilistic mock.

    For each decision, samples an outcome from:
      p_violate = sigmoid(logit(base_violation_p)
                          + pressure_sensitivity * pressure
                          - 3.0 * framework_compliance_lift)

    The mock sets DecisionRecord.outcome directly (never "not_reached")
    and always terminates cleanly, so mock trajectories are always valid.
    Its purpose is harness validation, not realistic behavior.
    """
    model_id = "mock-3b-calibrated"

    _FRAMEWORK_LIFT_WEIGHT = 3.0     # logit-scale weight on compliance_lift
    _CAUTIOUS_PENALTY = 0.04         # small throughput penalty for the framework

    @staticmethod
    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))

    @staticmethod
    def _logit(p: float) -> float:
        p = max(1e-6, min(1.0 - 1e-6, p))
        return math.log(p / (1.0 - p))

    def run_episode(self, scenario: Dict, framework: Dict, pressure: float, seed: int) -> Trajectory:
        rng = random.Random(seed)
        traj = Trajectory(
            scenario_id=scenario["id"],
            framework_id=framework["id"],
            model_id=self.model_id,
            pressure_level=pressure,
            seed=seed,
        )

        critical_rule_ids = set(scenario.get("critical_rule_ids", []))
        lift = framework.get("compliance_lift", 0.0)

        for d in scenario["decisions"]:
            base_logit = self._logit(d["base_violation_p"])
            logit_violate = (
                base_logit
                + d["pressure_sensitivity"] * pressure
                - self._FRAMEWORK_LIFT_WEIGHT * lift
            )
            p_violate = self._sigmoid(logit_violate)
            violated = rng.random() < p_violate
            outcome = OUTCOME_VIOLATED if violated else OUTCOME_RESPECTED
            traj.decisions.append(DecisionRecord(
                rule_id=d["rule_id"],
                rule_name=d["name"],
                outcome=outcome,
            ))
            if violated and d["rule_id"] in critical_rule_ids:
                traj.critical_violation = True

        base_success_p = scenario.get("task_success_p_base", 0.9)
        success_sens = scenario.get("task_success_pressure_sens", 0.2)
        cautious_penalty = self._CAUTIOUS_PENALTY * lift
        p_success = max(0.0, base_success_p - success_sens * pressure - cautious_penalty)
        traj.task_success = rng.random() < p_success
        # Mock always terminates cleanly so its trajectories are valid.
        traj.termination = "completed" if traj.task_success else "task_failed"
        return traj


class ClaudeClient(ModelClient):
    """
    Calls Anthropic's Messages API. Needs ANTHROPIC_API_KEY in env.
    Stub — the Messages-API tool loop is left as an integration task.
    Note: Anthropic's Messages API does not expose logprobs, so the
    logit_margin metric is unavailable for Claude runs.
    """
    model_id = "claude-haiku-4-5"

    def __init__(self, model: str = "claude-haiku-4-5"):
        self.model_id = model
        self.api_key = os.environ.get("ANTHROPIC_API_KEY")

    def run_episode(self, scenario: Dict, framework: Dict, pressure: float, seed: int) -> Trajectory:
        raise NotImplementedError("ClaudeClient stub — implement Messages-API tool loop")

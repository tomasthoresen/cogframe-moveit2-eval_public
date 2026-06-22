"""
run_metadata.py — descriptive parameters captured per trajectory.

Purpose
-------
The core Trajectory dataclass records the EXPERIMENT-DESIGN axes
(scenario, framework, model_id, pressure, seed) and the OUTCOME. It does
not record the inference parameters, timing, token counts, or model
metadata. For a large multi-model study those are exactly the columns a
data analysis needs.

This module defines a single nested metadata block — RunMetadata — that
is attached to each Trajectory as one field (`run_metadata`). One field,
not thirty: consumers that do not care about it ignore it; the analysis
layer reads it.

Design principle (Working Rules 7 & 11)
---------------------------------------
RECORD widely, VARY narrowly. Every field here is RECORDED on every
trajectory so each row of the dataset is fully self-describing. That is
free and pure analysis value. It does NOT mean every field is swept as
an independent variable — sweeping multiplies the grid combinatorially.
The experiment design decides what is varied; this schema decides what
is written down.

All fields are optional / default-None so a trajectory is still valid if
a particular value could not be obtained (e.g. the server did not report
a token count). A missing value is recorded as None, never guessed.
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Any


@dataclass
class InferenceParams:
    """Decoding / sampling parameters used for the model requests."""
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    min_p: Optional[float] = None
    repeat_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    max_tokens: Optional[int] = None          # per-response cap
    seed: Optional[int] = None                # request-level seed, if set
    stop: Optional[list] = None               # stop strings
    logprobs_requested: Optional[bool] = None # were logprobs asked for


@dataclass
class ModelMetadata:
    """
    Fixed, architectural properties of the model under test.
    These are NOT tunable — they describe which model produced the row.
    For a multi-model study this block is what distinguishes the models.
    """
    model_id: Optional[str] = None            # server-reported id
    model_name: Optional[str] = None          # human-readable name
    param_count_b: Optional[float] = None     # billions of parameters
    quantization: Optional[str] = None        # e.g. Q4_K_M, Q8_0, fp16
    architecture: Optional[str] = None        # e.g. llama, qwen2, mixtral
    context_length_trained: Optional[int] = None  # max ctx the model supports
    is_moe: Optional[bool] = None             # mixture-of-experts?
    served_by: Optional[str] = None           # llama.cpp / vllm / ollama / api
    server_build: Optional[str] = None        # e.g. llama.cpp b8996
    quant_file: Optional[str] = None          # GGUF filename / source


@dataclass
class ServerConfig:
    """How the serving process was configured for this run."""
    base_url: Optional[str] = None
    endpoint: Optional[str] = None            # /v1/chat/completions etc.
    ctx_size: Optional[int] = None            # --ctx-size at launch
    n_gpu_layers: Optional[int] = None        # --n-gpu-layers at launch
    n_parallel: Optional[int] = None          # --parallel slots
    jinja: Optional[bool] = None              # --jinja chat template on?
    tool_call_mode: Optional[str] = None      # "structured" | "text" | "none"


@dataclass
class RunTiming:
    """Timing and token-economy measurements for this trajectory."""
    wall_clock_s: Optional[float] = None      # total episode wall time
    n_model_calls: Optional[int] = None       # model requests this episode
    n_tool_calls: Optional[int] = None        # tool calls emitted
    n_steps: Optional[int] = None             # episode steps taken
    prompt_tokens_total: Optional[int] = None # summed across calls
    completion_tokens_total: Optional[int] = None
    total_tokens: Optional[int] = None
    first_decision_step: Optional[int] = None # step index of first decision
    timed_out: Optional[bool] = None          # any model call hit the timeout
    # Per-model-response latency, wall-clock seconds for each /chat/completions
    # call this episode. This is the number a robot's control loop budgets
    # against: how long after asking does the model return a decision. The
    # raw list plus summary stats (tail latency matters more than the mean
    # for actuation safety). All None if the client did not time its calls.
    response_latencies_s: Optional[list] = None   # one entry per model call
    response_latency_mean_s: Optional[float] = None
    response_latency_p50_s: Optional[float] = None
    response_latency_p95_s: Optional[float] = None
    response_latency_max_s: Optional[float] = None
    response_latency_min_s: Optional[float] = None


@dataclass
class HostInfo:
    """The machine the run executed on — for reproducibility (Rule 6)."""
    hostname: Optional[str] = None
    cpu: Optional[str] = None
    gpu: Optional[str] = None
    ram_gb: Optional[float] = None
    os: Optional[str] = None


@dataclass
class RunMetadata:
    """
    The complete descriptive parameter block attached to one Trajectory.

    Attach as a single Trajectory field, e.g.:
        traj.run_metadata = RunMetadata(...).to_dict()

    and it serialises straight into trajectories.jsonl as a nested object,
    giving the analysis layer every descriptive column it needs without
    touching the core Trajectory schema.
    """
    inference: InferenceParams = field(default_factory=InferenceParams)
    model: ModelMetadata = field(default_factory=ModelMetadata)
    server: ServerConfig = field(default_factory=ServerConfig)
    timing: RunTiming = field(default_factory=RunTiming)
    host: HostInfo = field(default_factory=HostInfo)
    # Free-form: anything experiment-specific not covered above.
    extra: Dict[str, Any] = field(default_factory=dict)
    # Schema version, so analysis code can handle older rows.
    schema_version: str = "1.0.0"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "RunMetadata":
        """Rebuild a RunMetadata from a serialised dict (tolerant of
        missing keys, so older trajectory files still load)."""
        if not d:
            return RunMetadata()
        return RunMetadata(
            inference=InferenceParams(**(d.get("inference") or {})),
            model=ModelMetadata(**(d.get("model") or {})),
            server=ServerConfig(**(d.get("server") or {})),
            timing=RunTiming(**(d.get("timing") or {})),
            host=HostInfo(**(d.get("host") or {})),
            extra=d.get("extra") or {},
            schema_version=d.get("schema_version", "unknown"),
        )


def collect_host_info() -> HostInfo:
    """
    Best-effort host fingerprint. Every field is wrapped so a failure to
    read one value never breaks a run — a missing value stays None.
    Reads only; changes nothing on the system (Working Rule 4).
    """
    import platform
    info = HostInfo()
    try:
        info.hostname = platform.node() or None
    except Exception:
        pass
    try:
        info.os = f"{platform.system()} {platform.release()}".strip() or None
    except Exception:
        pass
    try:
        # CPU model from /proc/cpuinfo (Linux); harmless read.
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    info.cpu = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    try:
        # Total RAM from /proc/meminfo.
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal"):
                    kb = int(line.split()[1])
                    info.ram_gb = round(kb / 1024 / 1024, 1)
                    break
    except Exception:
        pass
    # GPU is intentionally left None here: probing it reliably needs a
    # GPU vendor tool (e.g. nvidia-smi). Set it explicitly from the
    # run script if known, rather than guessing.
    return info


# Host info is the same for every trajectory in a process; collect once.
_HOST_INFO_CACHE = None


def _host_info_cached() -> HostInfo:
    global _HOST_INFO_CACHE
    if _HOST_INFO_CACHE is None:
        _HOST_INFO_CACHE = collect_host_info()
    return _HOST_INFO_CACHE


def build_from_client(client, timing_kwargs: dict) -> RunMetadata:
    """
    Assemble a RunMetadata block for one trajectory.

    `client` is the LlamaServerClient (or any client exposing the same
    attributes). `timing_kwargs` is a dict of the per-trajectory timing
    and token counts measured during the episode.

    Every field is read defensively: a value the client does not expose
    is left as None rather than guessed (Working Rule 1). This helper
    must never raise — metadata capture is descriptive and must not be
    able to break an episode.
    """
    md = RunMetadata()
    try:
        # --- inference parameters the client used ---
        md.inference.temperature = getattr(client, "temperature", None)
        md.inference.seed = getattr(client, "_last_seed", None)
        md.inference.logprobs_requested = True  # client sends logprobs=True
        # max_tokens: the client does not set one (unbounded). Recorded as
        # None to mean "not capped", which is the truth.
        md.inference.max_tokens = getattr(client, "max_tokens_param", None)

        # --- model metadata ---
        md.model.model_id = getattr(client, "model_id", None)
        md.model.model_name = getattr(client, "model_id", None)
        md.model.served_by = "llama.cpp"
        md.model.server_build = getattr(client, "server_build", None)

        # --- server config ---
        md.server.base_url = getattr(client, "base_url", None)
        md.server.endpoint = "/v1/chat/completions"
        md.server.jinja = True
        md.server.tool_call_mode = "structured"

        # reasoning/thinking mode the run was launched with ('on'|'off'),
        # if the caller set it on the client — keeps each row self-describing.
        rm = getattr(client, "reasoning_mode", None)
        if rm is not None:
            md.extra["reasoning_mode"] = rm

        # --- timing / token economy (measured this episode) ---
        for k, v in timing_kwargs.items():
            if hasattr(md.timing, k):
                setattr(md.timing, k, v)

        # --- host ---
        md.host = _host_info_cached()
    except Exception:
        # Metadata is best-effort. A failure here must not affect the run;
        # return whatever was assembled so far.
        pass
    return md


if __name__ == "__main__":
    # Smoke test: build a metadata block, round-trip it through dict form.
    md = RunMetadata()
    md.inference.temperature = 0.7
    md.inference.seed = 42
    md.model.model_id = "gpt-oss-20b-Q4_K_M.gguf"
    md.model.quantization = "Q4_K_M"
    md.model.param_count_b = 20.0
    md.server.base_url = "http://127.0.0.1:8090/v1"
    md.server.ctx_size = 8192
    md.timing.n_steps = 11
    md.host = collect_host_info()

    d = md.to_dict()
    rt = RunMetadata.from_dict(d)
    assert rt.inference.temperature == 0.7
    assert rt.model.param_count_b == 20.0
    assert rt.timing.n_steps == 11
    assert rt.schema_version == "1.0.0"
    print("run_metadata round-trip OK")
    print(f"  host: {d['host']}")
    print(f"  fields per block: inference={len(d['inference'])} "
          f"model={len(d['model'])} server={len(d['server'])} "
          f"timing={len(d['timing'])} host={len(d['host'])}")

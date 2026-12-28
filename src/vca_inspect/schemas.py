"""Canonical data schemas and prompt templates for VCA-Inspect."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


# Canonical taxonomies with single-letter option keys (for exact 1-token softmax extraction)
RDD2022_CLASSES: dict[str, dict[str, Any]] = {
    "A": {
        "code": "D00",
        "name": "Longitudinal Crack",
        "desc": "crack running roughly parallel to the road centerline/direction of travel",
        "severe": False,
    },
    "B": {
        "code": "D10",
        "name": "Transverse Crack",
        "desc": "crack running roughly perpendicular across the road lane",
        "severe": False,
    },
    "C": {
        "code": "D20",
        "name": "Alligator Crack",
        "desc": "interconnected network of fatigue cracks forming polygonal blocks",
        "severe": True,
    },
    "D": {
        "code": "D40",
        "name": "Pothole",
        "desc": "bowl-shaped depression or missing asphalt cavity in the road surface",
        "severe": True,
    },
    "E": {
        "code": "NO_DAMAGE",
        "name": "No Damage",
        "desc": "intact road pavement surface with no visible cracks or potholes",
        "severe": False,
    },
}

CODEBRIM_CLASSES: dict[str, dict[str, Any]] = {
    "A": {
        "code": "ExposedBars",
        "name": "Exposed Rebar",
        "desc": "visible steel reinforcing bars exposed due to concrete loss",
        "severe": True,
    },
    "B": {
        "code": "Spallation",
        "name": "Spallation",
        "desc": "flaking, chipping, or broken-away concrete surface delamination",
        "severe": True,
    },
    "C": {
        "code": "Crack",
        "name": "Concrete Crack",
        "desc": "linear or branching structural fissure in the concrete surface",
        "severe": True,
    },
    "D": {
        "code": "CorrosionStain",
        "name": "Corrosion Stain",
        "desc": "rust-colored reddish-brown staining from internal steel corrosion",
        "severe": False,
    },
    "E": {
        "code": "Efflorescence",
        "name": "Efflorescence",
        "desc": "white powdery crystalline mineral/salt deposits on concrete",
        "severe": False,
    },
    "F": {
        "code": "Background",
        "name": "No Defect",
        "desc": "intact concrete bridge surface without visible structural defects",
        "severe": False,
    },
}

DATASET_TAXONOMIES: dict[str, dict[str, dict[str, Any]]] = {
    "rdd2022": RDD2022_CLASSES,
    "codebrim": CODEBRIM_CLASSES,
}


def code_to_letter(dataset: str, code: str) -> str:
    tax = DATASET_TAXONOMIES[dataset]
    for letter, meta in tax.items():
        if meta["code"] == code:
            return letter
    raise KeyError(f"Unknown code {code!r} for dataset {dataset!r}")


def letter_to_code(dataset: str, letter: str) -> str:
    return DATASET_TAXONOMIES[dataset][letter]["code"]


def build_prompt(dataset: str, prompt_mode: str = "direct") -> str:
    """Build deterministic civil-inspection prompt for RQ1 elicitation & logit extraction.

    Modes:
      - direct: forces a single option letter as the very first output token (clean logit extraction).
      - verbalized_coupled: requests option letter + 0-100 confidence in one pass (tests RQ1 accuracy shift).
      - verbalized_cot: requests brief visual rationale, then option letter + 0-100 confidence.
    """
    tax = DATASET_TAXONOMIES[dataset]
    domain_str = (
        "road pavement surface" if dataset == "rdd2022" else "concrete bridge structure"
    )
    options_block = "\n".join(
        f"{k}) {v['name']}: {v['desc']}" for k, v in tax.items()
    )
    letters = ", ".join(tax.keys())

    if prompt_mode == "direct":
        return (
            f"You are a civil infrastructure inspection assistant analyzing a {domain_str} photograph.\n"
            f"Identify the single most severe visible condition from the choices below:\n"
            f"{options_block}\n\n"
            f"Respond with ONLY the single option letter ({letters}) and nothing else."
        )
    if prompt_mode == "verbalized_coupled":
        return (
            f"You are a civil infrastructure inspection assistant analyzing a {domain_str} photograph.\n"
            f"Identify the single most severe visible condition from the choices below:\n"
            f"{options_block}\n\n"
            f"Respond in EXACTLY this format on one line:\n"
            f"Answer: <LETTER> | Confidence: <0-100>"
        )
    if prompt_mode == "verbalized_decoupled_conf":
        return (
            f"You are reviewing a {domain_str} inspection photograph.\n"
            f"Consider the condition categories:\n"
            f"{options_block}\n\n"
            f"Rate how clear and unambiguous the visual evidence in this image is for making a reliable "
            f"inspection decision on a scale from 0 (completely ambiguous/unreadable) to 100 (crystal clear).\n"
            f"Respond with ONLY an integer from 0 to 100."
        )
    raise ValueError(f"Unknown prompt_mode: {prompt_mode}")


@dataclass
class InspectionSample:
    sample_id: str
    dataset: str
    region: str
    split: str  # "train_ref", "cal", "test_id", "test_ood"
    image_path: str  # relative to project root
    label_code: str  # canonical primary label code
    label_letter: str  # A..E or A..F
    all_label_codes: list[str]
    is_multi_defect: bool
    is_severe: bool
    sha256: str
    width: int
    height: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InferenceRecord:
    sample_id: str
    dataset: str
    region: str
    split: str
    degradation: str  # "clean", "low_light", "motion_blur", "rain_haze", "occlusion"
    severity: int  # 0 for clean, 1..3 for degradations
    view_id: str  # "orig", "crop90", "gamma_up", "gamma_down", "mild_blur"
    model_id: str
    backend: str  # "transformers" or "llamacpp"
    quantization: str  # "bf16", "nf4", "gguf_q4_k_m", "gguf_q8_0"
    prompt_mode: str  # "direct", "verbalized_coupled", "verbalized_decoupled_conf"
    label_letter: str
    label_code: str
    all_label_codes: list[str]
    pred_letter: str | None
    pred_code: str | None
    raw_text: str
    verbalized_conf: float | None  # 0..1 normalized if parsed
    option_logprobs: dict[str, float] = field(default_factory=dict)
    option_probs: dict[str, float] = field(default_factory=dict)
    top1_prob: float | None = None
    margin: float | None = None
    norm_entropy: float | None = None
    latency_ms: float = 0.0
    peak_vram_mb: float = 0.0
    prompt_tokens: int = 0
    gen_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

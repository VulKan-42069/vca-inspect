"""Unified local VLM inference runners for PyTorch/Transformers and llama.cpp GGUF.

Both backends emit identical `InferenceRecord` objects with exact option-letter
log-probabilities, parsed predictions, verbalized confidence (for RQ1),
latency_ms, and peak_vram_mb telemetry.
"""

from __future__ import annotations

import base64
import io
import math
import re
import time
from typing import Any, Sequence

import numpy as np
import requests
from PIL import Image

from .env_guard import enforce_project_caches
from .schemas import DATASET_TAXONOMIES, InferenceRecord, InspectionSample, build_prompt

enforce_project_caches()

_LETTER_RE = re.compile(r"\b([A-F])\b")
_ANSWER_CONF_RE = re.compile(
    r"Answer\s*[:\-]?\s*\(?([A-F])\)?.*?Confidence\s*[:\-]?\s*(\d{1,3})",
    re.IGNORECASE | re.DOTALL,
)
_INT_RE = re.compile(r"\b(100|[1-9]?\d)\b")


def parse_prediction_and_conf(
    raw_text: str,
    valid_letters: Sequence[str],
    prompt_mode: str,
) -> tuple[str | None, float | None]:
    txt = raw_text.strip()
    pred: str | None = None
    conf: float | None = None

    if prompt_mode == "verbalized_decoupled_conf":
        m_int = _INT_RE.search(txt)
        if m_int:
            conf = float(np.clip(int(m_int.group(1)), 0, 100)) / 100.0
        return None, conf

    if prompt_mode == "verbalized_coupled":
        m = _ANSWER_CONF_RE.search(txt)
        if m:
            cand = m.group(1).upper()
            if cand in valid_letters:
                pred = cand
            conf = float(np.clip(int(m.group(2)), 0, 100)) / 100.0
            return pred, conf
        # Fallback partial parse
        m_int = _INT_RE.search(txt)
        if m_int:
            conf = float(np.clip(int(m_int.group(1)), 0, 100)) / 100.0

    # Match standalone option letter only (never match 'E' inside 'The'!)
    m_let = _LETTER_RE.search(txt.upper())
    if m_let and m_let.group(1) in valid_letters:
        pred = m_let.group(1)
    return pred, conf


def _softmax_from_logprobs(option_logprobs: dict[str, float], letters: Sequence[str]) -> tuple[dict[str, float], float, float, float]:
    vals = np.array([option_logprobs[k] for k in letters], dtype=np.float64)
    shifted = vals - np.max(vals)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps)
    prob_dict = {k: float(p) for k, p in zip(letters, probs)}
    sorted_p = np.sort(probs)[::-1]
    top1 = float(sorted_p[0])
    margin = float(sorted_p[0] - (sorted_p[1] if len(sorted_p) > 1 else 0.0))
    norm_ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))) / math.log(max(len(letters), 2)))
    return prob_dict, top1, margin, norm_ent


def _resize_for_vlm(img: Image.Image, max_side: int = 768) -> Image.Image:
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) <= max_side:
        return rgb
    scale = max_side / float(max(w, h))
    return rgb.resize((max(32, int(round(w * scale))), max(32, int(round(h * scale)))), Image.Resampling.BICUBIC)


class TransformersVLMRunner:
    """Local PyTorch / Hugging Face Transformers runner with exact softmax logit extraction."""

    def __init__(
        self,
        model_id: str,
        quantization: str = "nf4",  # "bf16" or "nf4"
        max_image_side: int = 768,
        device: str = "cuda",
    ) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        self.model_id = model_id
        self.quantization = quantization
        self.max_image_side = max_image_side
        self.device = device

        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)

        load_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "device_map": "auto",
            "use_kernels": False,
        }
        if quantization == "nf4":
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            load_kwargs["dtype"] = torch.bfloat16
        elif quantization == "bf16":
            load_kwargs["dtype"] = torch.bfloat16
        else:
            raise ValueError(f"Unsupported quantization: {quantization}")

        self.model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)
        self.model.eval()

    def _option_token_ids(self, letters: Sequence[str]) -> dict[str, list[int]]:
        """Map each option letter to all single-token ID variants ('A', ' A')."""
        mapping: dict[str, list[int]] = {}
        for letter in letters:
            ids: set[int] = set()
            for variant in (letter, f" {letter}"):
                toks = self.tokenizer.encode(variant, add_special_tokens=False)
                if len(toks) == 1:
                    ids.add(int(toks[0]))
            mapping[letter] = sorted(ids)
        return mapping

    def infer(
        self,
        sample: InspectionSample,
        img: Image.Image,
        degradation: str = "clean",
        severity: int = 0,
        view_id: str = "orig",
        prompt_mode: str = "direct",
    ) -> InferenceRecord:
        import torch

        tax = DATASET_TAXONOMIES[sample.dataset]
        letters = list(tax.keys())
        prompt_text = build_prompt(sample.dataset, prompt_mode=prompt_mode)
        resized = _resize_for_vlm(img, self.max_image_side)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": resized},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]

        # Unified HF chat template handling (supports Qwen3-VL, Gemma 4, InternVL3.5-HF)
        try:
            inputs = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
        except TypeError:
            text_prompt = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = self.processor(text=[text_prompt], images=[resized], return_tensors="pt")

        inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        # Cast floating pixel inputs to model dtype where appropriate
        if "pixel_values" in inputs and inputs["pixel_values"].is_floating_point():
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

        max_new = 4 if prompt_mode == "direct" else (24 if prompt_mode == "verbalized_coupled" else 8)
        prompt_len = int(inputs["input_ids"].shape[-1])

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
            )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
        else:
            peak_vram_mb = 0.0
        latency_ms = (time.perf_counter() - t0) * 1000.0

        gen_ids = out.sequences[0, prompt_len:]
        raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        pred_letter, verb_conf = parse_prediction_and_conf(raw_text, letters, prompt_mode)

        # Extract exact option log-probabilities at the decision token step
        option_logprobs: dict[str, float] = {}
        option_probs: dict[str, float] = {}
        top1_prob = margin = norm_ent = None

        if prompt_mode != "verbalized_decoupled_conf" and out.scores:
            # Find which generated step emitted the predicted letter (step 0 for direct mode)
            target_step = 0
            if prompt_mode == "verbalized_coupled" and pred_letter is not None:
                cand_ids = set(self._option_token_ids([pred_letter])[pred_letter])
                for step_i, tok_id in enumerate(gen_ids.tolist()):
                    if tok_id in cand_ids:
                        target_step = step_i
                        break

            logits = out.scores[min(target_step, len(out.scores) - 1)][0].float()
            log_probs = torch.log_softmax(logits, dim=-1)
            opt_ids = self._option_token_ids(letters)
            for letter in letters:
                ids = opt_ids[letter]
                if not ids:
                    option_logprobs[letter] = -100.0
                elif len(ids) == 1:
                    option_logprobs[letter] = float(log_probs[ids[0]].item())
                else:
                    # LogSumExp over 'A' and ' A' token variants
                    option_logprobs[letter] = float(torch.logsumexp(log_probs[ids], dim=0).item())
            option_probs, top1_prob, margin, norm_ent = _softmax_from_logprobs(option_logprobs, letters)
            # In direct mode, align pred_letter with argmax over valid options if model emitted stray punctuation
            if pred_letter is None and prompt_mode == "direct":
                pred_letter = max(option_probs, key=option_probs.get)

        pred_code = tax[pred_letter]["code"] if pred_letter in tax else None
        return InferenceRecord(
            sample_id=sample.sample_id,
            dataset=sample.dataset,
            region=sample.region,
            split=sample.split,
            degradation=degradation,
            severity=severity,
            view_id=view_id,
            model_id=self.model_id,
            backend="transformers",
            quantization=self.quantization,
            prompt_mode=prompt_mode,
            label_letter=sample.label_letter,
            label_code=sample.label_code,
            all_label_codes=sample.all_label_codes,
            pred_letter=pred_letter,
            pred_code=pred_code,
            raw_text=raw_text,
            verbalized_conf=verb_conf,
            option_logprobs=option_logprobs,
            option_probs=option_probs,
            top1_prob=top1_prob,
            margin=margin,
            norm_entropy=norm_ent,
            latency_ms=latency_ms,
            peak_vram_mb=peak_vram_mb,
            prompt_tokens=prompt_len,
            gen_tokens=int(len(gen_ids)),
        )


class LlamaCppVLMRunner:
    """OpenAI-compatible `llama-server` GGUF vision runner with top-k logprobs extraction."""

    def __init__(
        self,
        model_id: str,
        quantization: str = "gguf_q4_k_m",
        base_url: str = "http://127.0.0.1:8090",
        max_image_side: int = 768,
        top_logprobs: int = 20,
    ) -> None:
        self.model_id = model_id
        self.quantization = quantization
        self.base_url = base_url.rstrip("/")
        self.max_image_side = max_image_side
        self.top_logprobs = top_logprobs
        self.session = requests.Session()

    def _encode_image_data_uri(self, img: Image.Image) -> str:
        resized = _resize_for_vlm(img, self.max_image_side)
        buf = io.BytesIO()
        resized.save(buf, format="JPEG", quality=92)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"

    def infer(
        self,
        sample: InspectionSample,
        img: Image.Image,
        degradation: str = "clean",
        severity: int = 0,
        view_id: str = "orig",
        prompt_mode: str = "direct",
    ) -> InferenceRecord:
        tax = DATASET_TAXONOMIES[sample.dataset]
        letters = list(tax.keys())
        prompt_text = build_prompt(sample.dataset, prompt_mode=prompt_mode)
        data_uri = self._encode_image_data_uri(img)

        max_tokens = 4 if prompt_mode == "direct" else (24 if prompt_mode == "verbalized_coupled" else 8)
        payload = {
            "model": self.model_id,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "logprobs": True,
            "top_logprobs": self.top_logprobs,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_uri}},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ],
        }

        t0 = time.perf_counter()
        resp = self.session.post(f"{self.base_url}/v1/chat/completions", json=payload, timeout=120)
        resp.raise_for_status()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        data = resp.json()

        choice = data["choices"][0]
        raw_text = (choice["message"].get("content") or "").strip()
        pred_letter, verb_conf = parse_prediction_and_conf(raw_text, letters, prompt_mode)
        usage = data.get("usage", {})

        option_logprobs: dict[str, float] = {}
        option_probs: dict[str, float] = {}
        top1_prob = margin = norm_ent = None

        lp_content = (choice.get("logprobs") or {}).get("content") or []
        if prompt_mode != "verbalized_decoupled_conf" and lp_content:
            # Find decision token step
            target_entry = lp_content[0]
            if prompt_mode == "verbalized_coupled" and pred_letter is not None:
                for entry in lp_content:
                    if entry.get("token", "").strip().upper() == pred_letter:
                        target_entry = entry
                        break
            top_lps = target_entry.get("top_logprobs") or []
            # Collect best logprob for each option letter (merging 'A' and ' A')
            found: dict[str, list[float]] = {k: [] for k in letters}
            min_seen = -15.0
            for cand in top_lps:
                lp = float(cand["logprob"])
                min_seen = min(min_seen, lp)
                tok = str(cand["token"]).strip().upper()
                if tok in found:
                    found[tok].append(lp)
            floor_lp = min_seen - 2.0
            for k in letters:
                if found[k]:
                    m = max(found[k])
                    option_logprobs[k] = m + math.log(sum(math.exp(x - m) for x in found[k]))
                else:
                    option_logprobs[k] = floor_lp
            option_probs, top1_prob, margin, norm_ent = _softmax_from_logprobs(option_logprobs, letters)
            if pred_letter is None and prompt_mode == "direct":
                pred_letter = max(option_probs, key=option_probs.get)

        pred_code = tax[pred_letter]["code"] if pred_letter in tax else None
        return InferenceRecord(
            sample_id=sample.sample_id,
            dataset=sample.dataset,
            region=sample.region,
            split=sample.split,
            degradation=degradation,
            severity=severity,
            view_id=view_id,
            model_id=self.model_id,
            backend="llamacpp",
            quantization=self.quantization,
            prompt_mode=prompt_mode,
            label_letter=sample.label_letter,
            label_code=sample.label_code,
            all_label_codes=sample.all_label_codes,
            pred_letter=pred_letter,
            pred_code=pred_code,
            raw_text=raw_text,
            verbalized_conf=verb_conf,
            option_logprobs=option_logprobs,
            option_probs=option_probs,
            top1_prob=top1_prob,
            margin=margin,
            norm_entropy=norm_ent,
            latency_ms=latency_ms,
            peak_vram_mb=0.0,  # measured externally via nvidia-smi for llama-server process
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            gen_tokens=int(usage.get("completion_tokens", 0)),
        )

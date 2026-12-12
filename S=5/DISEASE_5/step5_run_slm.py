"""
STEP 5 -- ANY language model validates SapBERT's Adaptive-S=5 DISEASE synonym/descendant
candidates. Rewritten to the same multi-model harness used by the gene and drug
pipelines in this project (one subfolder per model under results/models/<slug>/),
so disease can be benchmarked across all 18 SLMs the same way gene and drug are --
the original disease zip only ran a single hardcoded model (MedGemma).

What it mirrors:
  - Paper Fig 6 (p.7, p.18, caption p.34): each language model receives the
    encoder's adaptive candidate pool for a term, zero-shot, same prompt and
    fixed inference settings for every term and every model.
  - BioChirp-style validator input: category + term + closed candidate whitelist,
    greedy decoding, output parsed as a Python list, then every returned string
    is checked against the candidates so the model cannot invent terms.

Same for every model (so the comparison is fair):
  prompt file, chunk size (50), greedy decoding, candidate lists, scoring.
  Chunking is a BTP implementation choice: no candidate is dropped; all chunks
  are judged and their accepted terms are unioned.
Only the model changes. Per-model settings live in models.json (e.g. a reasoning
model may get more output tokens) and are saved with the results.

Run:  python3 step5_run_slm.py --model google/medgemma-4b-it
      python3 step5_run_slm.py --model google/medgemma-4b-it --max-diseases 1   (quick test)
      python3 step5_run_slm.py --model <any HF id> --dry-run                    (no model, tests the pipeline)
Re-running the same model continues where it stopped (use --fresh to restart).

Output: results/models/<model name>/slm_outputs.json
Memory: NVIDIA GPU with < 10 GB VRAM -> 4-bit automatically (needs bitsandbytes).
        Force with SLM_QUANT=4bit, or turn off with SLM_QUANT=none.
Works on Windows, Mac (MPS) and Linux.
"""

import argparse
import ast
import json
import os
import re
import sys
import time
from pathlib import Path

CATEGORY = "disease_name"
CHUNK_SIZE = 50
MAX_NEW_TOKENS = 1024
PROMPT_PATH = Path("prompts/validator_prompt.txt")
MODELS_JSON = Path("models.json")
SEED = 42


class ContextTooSmall(Exception):
    pass


def norm(s: str) -> str:
    return " ".join(s.strip().casefold().split())


def model_slug(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id.split("/")[-1])


def model_dir(model_id: str) -> Path:
    return Path("results") / "models" / model_slug(model_id)


def model_settings(model_id: str) -> dict:
    """Optional per-model overrides from models.json (else empty)."""
    if MODELS_JSON.exists():
        for m in json.load(open(MODELS_JSON))["models"]:
            if m["id"] == model_id:
                return m
    return {}


def build_prompt(template: str, query_term: str, candidates: list[str]) -> str:
    # str.replace (not .format) so braces inside disease names can't break it
    return (template.replace("{category}", CATEGORY)
                    .replace("{query_term}", query_term)
                    .replace("{candidate_list}", str(list(candidates))))


def parse_list(text: str) -> tuple[list[str], bool]:
    """Turn the model's reply into a list of strings. Returns (items, parsed_cleanly)."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S)   # reasoning models
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1]
    cleaned = re.sub(r"```(?:python|json)?", "", cleaned).strip()

    spans = []
    greedy = re.search(r"\[.*\]", cleaned, re.S)
    if greedy:
        spans.append(greedy.group(0))
    spans += list(reversed(re.findall(r"\[.*?\]", cleaned, re.S)))   # last list first
    for span in spans:
        for loader in (ast.literal_eval, json.loads):
            try:
                value = loader(span)
                if isinstance(value, list):
                    return [str(v) for v in value], True
            except Exception:
                pass
    # Fallback (e.g. the reply was cut off before "]"): grab any quoted strings.
    quoted = re.findall(r"'([^']*)'|\"([^\"]*)\"", cleaned)
    return [a or b for a, b in quoted], False


def keep_only_candidates(items: list[str], candidates: list[str]) -> tuple[list[str], int]:
    """Same idea as GitHub's _filter_and_dedup_against_candidates (case-insensitive)."""
    lookup = {norm(c): c for c in candidates}
    kept, seen, invented = [], set(), 0
    for item in items:
        key = norm(item)
        if key in lookup:
            if key not in seen:
                seen.add(key)
                kept.append(lookup[key])
        elif key:
            invented += 1
    return kept, invented


def peak_rss_gb() -> float:
    """Peak RAM used by this process, in GB. Works on Mac, Linux and Windows."""
    try:
        import resource  # Mac / Linux only
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss / 1e9 if sys.platform == "darwin" else rss / 1e6  # bytes on macOS, KB on Linux
    except ImportError:
        pass
    try:
        import psutil  # Windows
        mem = psutil.Process().memory_info()
        return getattr(mem, "peak_wset", mem.rss) / 1e9
    except Exception:
        return 0.0


def load_model(model_id: str, settings: dict):
    """Load any Hugging Face chat/instruct model. Returns a dict bundle."""
    import shutil
    import torch
    from transformers import (AutoConfig, AutoModelForCausalLM,
                              AutoModelForImageTextToText, AutoProcessor, AutoTokenizer)

    trust = bool(settings.get("trust_remote_code", False))
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=trust)
    archs = " ".join(getattr(cfg, "architectures", None) or [])
    is_vlm = "ConditionalGeneration" in archs or "ImageTextToText" in archs   # e.g. MedGemma, Qwen2.5-VL
    print(f"{model_id}: architecture {archs or 'unknown'} -> "
          f"{'image-text model (only text is used)' if is_vlm else 'text model'}")

    quant = os.environ.get("SLM_QUANT", "auto").lower()
    dtype = getattr(torch, os.environ.get("SLM_DTYPE", "bfloat16"))
    kwargs, device, label = {}, "cpu", ""

    if torch.cuda.is_available():
        device = "cuda"
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU: {torch.cuda.get_device_name(0)} ({vram:.1f} GB VRAM)")
        if quant == "4bit" or (quant == "auto" and vram < 10):
            try:
                import bitsandbytes  # noqa: F401
                from transformers import BitsAndBytesConfig
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
                kwargs["device_map"] = {"": 0}
                label = "4-bit NF4 quantized"
            except Exception as e:
                print(f"WARNING: 4-bit unavailable ({e}). Run: pip install -U bitsandbytes")
                if vram < 10:
                    print("WARNING: not enough VRAM for full precision -> falling back to CPU (slow).")
                    device = "cpu"
    elif torch.backends.mps.is_available():
        device = "mps"
    elif shutil.which("nvidia-smi"):
        print("WARNING: an NVIDIA GPU exists but this PyTorch cannot use it (CPU-only build).\n"
              "  Fix: pip uninstall -y torch && pip install torch --index-url https://download.pytorch.org/whl/cu124")

    if not label:
        label = str(dtype).replace("torch.", "")
    print(f"Loading on {device} ({label}) ...")
    t0 = time.perf_counter()
    proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=trust) if is_vlm \
        else AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust)
    auto_cls = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
    if "quantization_config" in kwargs:
        model = auto_cls.from_pretrained(model_id, trust_remote_code=trust, **kwargs).eval()
    else:
        model = auto_cls.from_pretrained(model_id, torch_dtype=dtype, trust_remote_code=trust).to(device).eval()
    print(f"Loaded in {time.perf_counter() - t0:.1f}s")

    ctx = None
    for c in (model.config, getattr(model.config, "text_config", None)):
        v = getattr(c, "max_position_embeddings", None)
        if v:
            ctx = int(v)
            break
    return {"model": model, "proc": proc, "is_vlm": is_vlm, "device": device,
            "precision": label, "ctx": ctx}


def run_chunk(bundle, prompt: str, max_new: int) -> tuple[str, float, int]:
    import torch

    model, proc, is_vlm = bundle["model"], bundle["proc"], bundle["is_vlm"]
    tok = getattr(proc, "tokenizer", proc)
    if getattr(tok, "chat_template", None) or getattr(proc, "chat_template", None):
        content = [{"type": "text", "text": prompt}] if is_vlm else prompt
        inputs = proc.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True,
            tokenize=True, return_dict=True, return_tensors="pt")
    else:  # base model without a chat template: plain text prompt
        inputs = tok(prompt + "\n\nOutput:\n", return_tensors="pt")
    if not is_vlm:
        inputs.pop("token_type_ids", None)
    inputs = inputs.to(model.device)

    input_len = inputs["input_ids"].shape[-1]
    if bundle["ctx"]:
        room = bundle["ctx"] - input_len
        if room < 256:
            raise ContextTooSmall(f"the prompt needs {input_len} tokens but the model's context "
                                  f"window is only {bundle['ctx']} tokens")
        max_new = min(max_new, room)

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    t0 = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id)
    if model.device.type == "mps":
        torch.mps.synchronize()
    elif model.device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    new_tokens = output[0][input_len:]
    return tok.decode(new_tokens, skip_special_tokens=True), elapsed, int(new_tokens.shape[-1])


def stub_chunk(prompt: str) -> tuple[str, float, int]:
    """--dry-run only: pretend to be a model (keeps every 2nd candidate)."""
    tail = prompt.split("Candidate whitelist:")[-1].strip()
    return str(ast.literal_eval(tail)[::2]), 0.01, 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Hugging Face model id, e.g. google/medgemma-4b-it")
    ap.add_argument("--max-diseases", type=int, default=None, help="only run the first N diseases (testing)")
    ap.add_argument("--fresh", action="store_true", help="ignore earlier partial results for this model")
    ap.add_argument("--dry-run", action="store_true", help="no model: tests the pipeline only")
    args = ap.parse_args()

    settings = model_settings(args.model)
    max_new = int(settings.get("max_new_tokens", MAX_NEW_TOKENS))
    out_dir = model_dir(args.model)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "slm_outputs.json"

    template = PROMPT_PATH.read_text()
    items = list(json.load(open("candidates_s5.json")).items())[: args.max_diseases]

    if args.dry_run:
        model_load_s = 0.0
        bundle = {"device": "dry-run", "precision": "none (dry run)"}
    else:
        try:
            from transformers import set_seed
            set_seed(SEED)
        except Exception:
            pass
        load_t0 = time.perf_counter()
        bundle = load_model(args.model, settings)
        model_load_s = time.perf_counter() - load_t0
    device = bundle["device"]

    load_mem = {"peak_rss_gb_after_load": round(peak_rss_gb(), 2)}
    if device == "cuda":
        import torch
        load_mem["cuda_alloc_gb_after_load"] = round(torch.cuda.memory_allocated() / 1e9, 2)
    elif device == "mps":
        import torch
        load_mem["mps_driver_gb_after_load"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)

    results = {"model": args.model, "device": device, "precision": bundle["precision"],
               "chunk_size": CHUNK_SIZE, "max_new_tokens": max_new, "seed": SEED,
               "model_load_s": round(model_load_s, 3),
               "prompt_file": str(PROMPT_PATH), "memory": load_mem, "diseases": {}}
    if out_path.exists() and not args.fresh:
        old = json.load(open(out_path))
        if old.get("model") == args.model and old.get("diseases"):
            results["diseases"] = old["diseases"]
            print(f"Resuming: {len(old['diseases'])} disease(s) already done.")

    for i, (query_name, d) in enumerate(items, 1):
        if query_name in results["diseases"]:
            continue
        canonical, candidates = d["canonical_name"], d["candidates"]
        accepted, raw, latency, n_tokens, parse_fail, invented = [], [], 0.0, 0, 0, 0
        n_chunks = -(-len(candidates) // CHUNK_SIZE)

        try:
            for start in range(0, len(candidates), CHUNK_SIZE):
                chunk = candidates[start:start + CHUNK_SIZE]
                print(f"   [{i:02d}/{len(items)}] {canonical}: chunk {start // CHUNK_SIZE + 1}/{n_chunks} "
                      f"({len(chunk)} candidates) ...", flush=True)
                prompt = build_prompt(template, canonical, chunk)
                reply, secs, toks = (stub_chunk(prompt) if args.dry_run
                                     else run_chunk(bundle, prompt, max_new))
                print(f"       done in {secs:.1f}s, {toks} tokens", flush=True)
                parsed, ok = parse_list(reply)
                kept, bad = keep_only_candidates(parsed, chunk)
                seen = {norm(a) for a in accepted}
                accepted.extend(k for k in kept if norm(k) not in seen)
                raw.append(reply)
                latency += secs
                n_tokens += toks
                parse_fail += (not ok)
                invented += bad
        except ContextTooSmall as e:
            msg = f"SKIPPED {args.model}: {e}. This prompt cannot be used with this model."
            print("\n" + msg)
            (out_dir / "SKIPPED.txt").write_text(msg + "\n")
            sys.exit(3)

        results["diseases"][query_name] = {
            "canonical_name": canonical,
            "n_candidates": len(candidates),
            "n_chunks": len(raw),
            "accepted": accepted,
            "latency_s": round(latency, 3),
            "output_tokens": n_tokens,
            "parse_failures": parse_fail,
            "invented_strings_removed": invented,
            "raw_outputs": raw,
        }
        print(f"[{i:02d}/{len(items)}] {canonical}: {len(candidates)} candidates -> "
              f"{len(accepted)} accepted | {latency:.1f}s | parse failures={parse_fail} | "
              f"invented removed={invented}")
        out_path.write_text(json.dumps(results, indent=2))  # save after every disease

    results["memory"]["peak_rss_gb_end"] = round(peak_rss_gb(), 2)
    if device == "cuda":
        import torch
        results["memory"]["cuda_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()

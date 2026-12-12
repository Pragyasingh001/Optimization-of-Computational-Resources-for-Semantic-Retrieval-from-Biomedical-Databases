"""
STEP 3 -- Rank the candidate pool for each drug with EACH of the three
shortlisted encoders (SapBERT, BioSyn, MedCPT-Query), at a given Kneedle
sensitivity S (default S=1, matching your original 3-encoder run).

Encoder checkpoints (confirmed from your own uploaded S=1 result metadata --
results/<n>_<Encoder>_results/encoder/encoder_summary.json "id" field):
  SapBERT      cambridgeltl/SapBERT-from-PubMedBERT-fulltext-mean-token
  BioSyn       dmis-lab/biosyn-sapbert-bc5cdr-disease
  MedCPT-Query ncbi/MedCPT-Query-Encoder

GT here = trade names + other synonyms (Open Targets, salt/formulation variants
merged in). Recall is also split into trade-name recall and other-synonym recall.
The query is embedded using the drug's ORIGINAL query string (e.g. "hydrocortisone"),
not Open Targets' canonical display name (e.g. "HYDROCORTISONE") -- matching your
uploaded candidates_S1.json, which carries both "prompt_term" (query string) and
"canonical_name" (Open Targets name) per drug.

Writes, for EACH encoder, in its own subfolder (matching your uploaded layout):
  results/1_SapBERT_results/encoder/candidates_S{S}.json
  results/1_SapBERT_results/encoder/encoder_summary.json
  results/2_BioSyn_results/encoder/...
  results/3_MedCPT-Query_results/encoder/...

Run:
    python3 step3_run_encoders.py                 (S=1, all 3 encoders)
    python3 step3_run_encoders.py --S 2            (any other S)
    python3 step3_run_encoders.py --only SapBERT   (just one encoder, for testing)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from kneed import KneeLocator
from transformers import AutoModel, AutoTokenizer

ENCODERS = [
    (1, "SapBERT", "cambridgeltl/SapBERT-from-PubMedBERT-fulltext-mean-token"),
    (2, "BioSyn", "dmis-lab/biosyn-sapbert-bc5cdr-disease"),
    (3, "MedCPT-Query", "ncbi/MedCPT-Query-Encoder"),
]


def norm(s: str) -> str:
    return " ".join(s.strip().casefold().split())


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Encoder:
    def __init__(self, model_name: str):
        self.device = pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                toks = self.tokenizer(
                    texts[i:i + batch_size], padding=True, truncation=True,
                    max_length=32, return_tensors="pt"
                ).to(self.device)
                hidden = self.model(**toks).last_hidden_state
                mask = toks["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                out.append(F.normalize(pooled, p=2, dim=1).cpu().numpy())
        return np.concatenate(out, axis=0)


def adaptive_s_cutoff(sorted_scores: np.ndarray, S: int) -> tuple[int, bool]:
    x = np.arange(1, len(sorted_scores) + 1)
    knee = KneeLocator(x, sorted_scores, curve="convex", direction="decreasing", S=S)
    if knee.knee is not None:
        return int(knee.knee), False
    return min(50, len(sorted_scores)), True


def score(retrieved: set, gt: set, trade: set, othersyn: set) -> dict:
    tp = retrieved & gt
    return {
        "precision": len(tp) / len(retrieved) if retrieved else 0.0,
        "recall": len(tp) / len(gt) if gt else 0.0,
        "trade_recall": len(retrieved & trade) / len(trade) if trade else float("nan"),
        "othersyn_recall": len(retrieved & othersyn) / len(othersyn) if othersyn else float("nan"),
    }


def run_one_encoder(idx: int, name_label: str, hf_id: str, S: int, ground_truth: dict, pool: list[str]):
    out_root = Path(f"results/{idx}_{name_label}_results/encoder")
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"\n=== [{idx}/3] {name_label} ({hf_id}) at S={S} ===")
    encoder = Encoder(hf_id)
    print(f"Embedding pool of {len(pool)} candidates on {encoder.device} ...")
    pool_emb = encoder.encode(pool)
    pool_norm = [norm(t) for t in pool]

    candidates_out, no_knee_count, ks, precisions, recalls, trade_recalls, othersyn_recalls = (
        {}, 0, [], [], [], [], [])

    for query_name, d in ground_truth.items():
        trade = {norm(t) for t in d["trade_names"]}
        othersyn = {norm(t) for t in d["synonyms"]} - trade
        gt = {norm(t) for t in d["gt_synonyms"]}
        query_keys = {norm(query_name), norm(d.get("canonical_name", ""))}

        sims = pool_emb @ encoder.encode([query_name])[0]
        order = [i for i in np.argsort(-sims) if pool_norm[i] not in query_keys]
        ranked_terms = [pool[i] for i in order]
        ranked_norm = [pool_norm[i] for i in order]
        ranked_scores = sims[order]

        k_adapt, no_knee = adaptive_s_cutoff(ranked_scores, S=S)
        no_knee_count += int(no_knee)
        s = score(set(ranked_norm[:k_adapt]), gt, trade, othersyn)
        ks.append(k_adapt)
        precisions.append(s["precision"]); recalls.append(s["recall"])
        trade_recalls.append(s["trade_recall"]); othersyn_recalls.append(s["othersyn_recall"])

        candidates_out[query_name] = {
            "canonical_name": d.get("canonical_name", query_name).upper(), "prompt_term": query_name,
            "encoder": name_label, "S": S, "adaptive_k": k_adapt, "no_knee": no_knee,
            "candidates": ranked_terms[:k_adapt],
        }
        print(f"  {query_name}: |GT|={len(gt)} adaptive_k={k_adapt} "
              f"recall={s['recall']:.3f} precision={s['precision']:.3f}")

    (out_root / f"candidates_S{S}.json").write_text(json.dumps(candidates_out, indent=2))
    summary = {
        "encoder": name_label, "id": hf_id, "S": S, "n_drugs": len(ground_truth),
        "precision": float(np.mean(precisions)), "recall": float(np.mean(recalls)),
        "f1": float(np.mean([2 * p * r / (p + r) if p + r else 0.0 for p, r in zip(precisions, recalls)])),
        "trade_recall": float(np.nanmean(trade_recalls)), "othersyn_recall": float(np.nanmean(othersyn_recalls)),
        "mean_k": float(np.mean(ks)), "median_k": float(np.median(ks)),
        "total_candidates": int(sum(ks)), "no_knee": no_knee_count,
        "pool_size": len(pool),
    }
    (out_root / "encoder_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved {out_root}/candidates_S{S}.json and encoder_summary.json")
    print(f"  mean precision={summary['precision']:.3f}  mean recall={summary['recall']:.3f}  "
          f"mean f1={summary['f1']:.3f}")

    del encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, default=1)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()

    ground_truth = json.load(open("ground_truth.json"))
    pool = json.load(open("candidate_pool.json"))
    print(f"Loaded {len(ground_truth)} drugs, {len(pool)} pool terms")

    encoders = [e for e in ENCODERS if args.only is None or e[1].lower() == args.only.lower()]
    if not encoders:
        raise SystemExit(f"No encoder matches --only {args.only!r}. Choices: {[e[1] for e in ENCODERS]}")

    for idx, name_label, hf_id in encoders:
        run_one_encoder(idx, name_label, hf_id, args.S, ground_truth, pool)

    print("\nAll encoders done. Next: python3 run_all_models.py --encoder-dir results/1_SapBERT_results "
          "(repeat for each of the 3 encoder folders), then step7 inside each, then step8_compare_encoders.py")


if __name__ == "__main__":
    main()

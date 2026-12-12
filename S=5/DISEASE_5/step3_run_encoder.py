"""
STEP 3 -- SapBERT ranks the candidate pool for each disease (paper Fig 5, p.18).

  - Model: cambridgeltl/SapBERT-from-PubMedBERT-fulltext-mean-token
    (the mean-pooled variant marked "active" in BioChirp's config/settings.py)
  - Cosine similarity between the disease name and every pool term
  - Fixed-k sweep: k = 25, 50, ..., 725            (p.18)
  - Adaptive-S: KneeLocator knee, S = 5            (p.18)
  - Scoring: exact match after ignoring case       (p.18)

GT here = direct synonyms + descendant terms (the query's own name is removed).
Recall is also split into synonym recall and descendant recall.

It also saves each disease's Adaptive-S=5 candidate list, because the paper
passes these "adaptive candidate pools" to the language model (Fig 6 caption, p.34).

Outputs:
  results/encoder_fixedk_sweep.csv
  results/encoder_s5.csv
  candidates_s5.json   <- input for step 5 (SLM)
"""

import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from kneed import KneeLocator
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext-mean-token"
FIXED_K_VALUES = list(range(25, 726, 25))
S_VALUE = 5


def norm(s: str) -> str:
    return " ".join(s.strip().casefold().split())


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class SapBERTEncoder:
    def __init__(self, model_name: str = MODEL_NAME):
        self.device = pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                toks = self.tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                                      max_length=32, return_tensors="pt").to(self.device)
                hidden = self.model(**toks).last_hidden_state
                mask = toks["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                out.append(F.normalize(pooled, p=2, dim=1).cpu().numpy())
        return np.concatenate(out, axis=0)


def adaptive_s_cutoff(sorted_scores: np.ndarray, S: int) -> int:
    x = np.arange(1, len(sorted_scores) + 1)
    knee = KneeLocator(x, sorted_scores, curve="convex", direction="decreasing", S=S)
    return int(knee.knee) if knee.knee is not None else min(50, len(sorted_scores))


def score(retrieved: set[str], gt: set[str], syn: set[str], desc: set[str]) -> dict:
    tp = retrieved & gt
    return {
        "precision": len(tp) / len(retrieved) if retrieved else 0.0,
        "recall": len(tp) / len(gt) if gt else 0.0,
        "recall_synonyms": len(retrieved & syn) / len(syn) if syn else float("nan"),
        "recall_descendants": len(retrieved & desc) / len(desc) if desc else float("nan"),
    }


def main():
    ground_truth = json.load(open("ground_truth.json"))
    pool = json.load(open("candidate_pool.json"))
    print(f"Loaded {len(ground_truth)} diseases, {len(pool)} pool terms")

    encoder = SapBERTEncoder()
    print(f"Embedding pool on {encoder.device} ...")
    pool_emb = encoder.encode(pool)
    pool_norm = [norm(t) for t in pool]

    fixedk_rows, s_rows, candidates_out = [], [], {}

    for query_name, d in ground_truth.items():
        canonical = d["canonical_name"]
        q = norm(canonical)
        syn = {norm(t) for t in d["synonyms"]} - {q}
        desc = {norm(t) for t in d["descendant_terms"]} - {q} - syn
        gt = syn | desc

        sims = pool_emb @ encoder.encode([canonical])[0]
        order = [i for i in np.argsort(-sims) if pool_norm[i] != q]  # drop the query itself
        ranked_terms = [pool[i] for i in order]
        ranked_norm = [pool_norm[i] for i in order]
        ranked_scores = sims[order]

        base = {"disease": canonical, "gt_size": len(gt),
                "n_synonyms": len(syn), "n_descendants": len(desc)}

        for k in FIXED_K_VALUES:
            fixedk_rows.append({**base, "k": k, **score(set(ranked_norm[:k]), gt, syn, desc)})

        k_adapt = adaptive_s_cutoff(ranked_scores, S=S_VALUE)
        s = score(set(ranked_norm[:k_adapt]), gt, syn, desc)
        s_rows.append({**base, "S": S_VALUE, "adaptive_k": k_adapt, **s})
        candidates_out[query_name] = {
            "canonical_name": canonical,
            "adaptive_k": k_adapt,
            "candidates": ranked_terms[:k_adapt],
        }
        print(f"{canonical}: |GT|={len(gt)} (syn={len(syn)}, desc={len(desc)})  "
              f"adaptive_k={k_adapt}  recall={s['recall']:.3f}  precision={s['precision']:.3f}")

    out = Path("results")
    out.mkdir(exist_ok=True)
    for name, rows in [("encoder_fixedk_sweep.csv", fixedk_rows), ("encoder_s5.csv", s_rows)]:
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    with open("candidates_s5.json", "w") as f:
        json.dump(candidates_out, f, indent=2)

    print("\nSaved results/encoder_fixedk_sweep.csv, results/encoder_s5.csv, candidates_s5.json")
    print(f"\nAverage recall @ S=5:    {np.mean([r['recall'] for r in s_rows]):.3f}  (paper SapBERT, diseases: 0.94, p.6)")
    print(f"Average precision @ S=5: {np.mean([r['precision'] for r in s_rows]):.3f}  (paper SapBERT: 0.40-0.42, p.6)")


if __name__ == "__main__":
    main()

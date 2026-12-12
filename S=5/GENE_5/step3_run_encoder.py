"""
STEP 3 -- SapBERT ranks the closed synonym universe for each gene.

Mirrors paper Fig. 5G/M/P and Methods:
  - SapBERT: cambridgeltl/SapBERT-from-PubMedBERT-fulltext-mean-token
  - cosine similarity between query gene symbol and every synonym candidate
  - fixed-k sweep k = 25, 50, ..., 725
  - Adaptive-S knee with S = 5
  - exact case-insensitive scoring against Open Targets gene synonym GT

Outputs:
  results/encoder_fixedk_sweep.csv
  results/encoder_s5.csv
  candidates_s5.json     <- shared input to every SLM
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
PAPER_SAPBERT_RECALL = 0.84
PAPER_SAPBERT_R = 0.49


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
                toks = self.tokenizer(
                    texts[i:i + batch_size], padding=True, truncation=True,
                    max_length=32, return_tensors="pt"
                ).to(self.device)
                hidden = self.model(**toks).last_hidden_state
                mask = toks["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                out.append(F.normalize(pooled, p=2, dim=1).cpu().numpy())
        return np.concatenate(out, axis=0)


def adaptive_s_cutoff(sorted_scores: np.ndarray, S: int) -> int:
    x = np.arange(1, len(sorted_scores) + 1)
    knee = KneeLocator(x, sorted_scores, curve="convex", direction="decreasing", S=S)
    return int(knee.knee) if knee.knee is not None else min(50, len(sorted_scores))


def score(retrieved: set[str], gt: set[str]) -> dict:
    tp = retrieved & gt
    p = len(tp) / len(retrieved) if retrieved else 0.0
    r = len(tp) / len(gt) if gt else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1}


def main():
    ground_truth = json.load(open("ground_truth.json"))
    pool = json.load(open("candidate_pool.json"))
    print(f"Loaded {len(ground_truth)} genes, {len(pool)} synonym candidates")

    encoder = SapBERTEncoder()
    print(f"Embedding pool on {encoder.device} ...")
    pool_emb = encoder.encode(pool)
    pool_norm = [norm(t) for t in pool]

    fixedk_rows, s_rows, candidates_out = [], [], {}

    for query_symbol, d in ground_truth.items():
        gt = {norm(t) for t in d["gt_synonyms"]}
        query_keys = {norm(query_symbol), norm(d.get("approved_symbol", ""))}

        sims = pool_emb @ encoder.encode([query_symbol])[0]
        order = [i for i in np.argsort(-sims) if pool_norm[i] not in query_keys]
        ranked_terms = [pool[i] for i in order]
        ranked_norm = [pool_norm[i] for i in order]
        ranked_scores = sims[order]

        base = {
            "gene": query_symbol,
            "ensembl_id": d.get("ensembl_id", ""),
            "approved_name": d.get("approved_name", ""),
            "gt_size": len(gt),
        }

        for k in FIXED_K_VALUES:
            fixedk_rows.append({**base, "k": k, **score(set(ranked_norm[:k]), gt)})

        k_adapt = adaptive_s_cutoff(ranked_scores, S=S_VALUE)
        metrics = score(set(ranked_norm[:k_adapt]), gt)
        s_rows.append({**base, "S": S_VALUE, "adaptive_k": k_adapt, **metrics})
        candidates_out[query_symbol] = {
            "query_symbol": query_symbol,
            "approved_name": d.get("approved_name", ""),
            "ensembl_id": d.get("ensembl_id", ""),
            "adaptive_k": k_adapt,
            "candidates": ranked_terms[:k_adapt],
        }
        print(
            f"{query_symbol:6s}: |GT|={len(gt):3d} adaptive_k={k_adapt:3d} "
            f"recall={metrics['recall']:.3f} precision={metrics['precision']:.3f}"
        )

    out = Path("results")
    out.mkdir(exist_ok=True)
    for name, rows in [
        ("encoder_fixedk_sweep.csv", fixedk_rows),
        ("encoder_s5.csv", s_rows),
    ]:
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    with open("candidates_s5.json", "w") as f:
        json.dump(candidates_out, f, indent=2)

    mean_r = float(np.mean([r["recall"] for r in s_rows]))
    mean_p = float(np.mean([r["precision"] for r in s_rows]))
    print("\nSaved results/encoder_fixedk_sweep.csv, results/encoder_s5.csv, candidates_s5.json")
    print(f"Average recall @ S=5:    {mean_r:.3f}  (paper SapBERT genes: ~{PAPER_SAPBERT_RECALL:.2f})")
    print(f"Average precision @ S=5: {mean_p:.3f}")
    print("Paper Fig. 5P reports SapBERT adaptive-count vs GT-size Pearson r = +0.49 for genes.")


if __name__ == "__main__":
    main()

"""
STEP 1 -- Ground truth for the full 25-gene project dataset, fetched LIVE from Open Targets.

Paper setup (Fig. 5D / Methods):
  - 25 genes: the full project dataset (same 25 genes used in the S=1 / S=2 runs)
  - curated Open Targets synonym sets are the reference ground truth
  - gene ground truth is SYNONYMS/ALIASES ONLY; there is no descendant expansion

Open Targets target fields used:
  symbolSynonyms { label }
  nameSynonyms   { label }

The approved symbol/name and Ensembl id are saved as metadata, but the benchmark GT is
ONLY the union of symbolSynonyms + nameSynonyms, matching BioChirp's evaluation helper
get_synonyms_by_symbol().

Output: ground_truth.json
"""

import json
import time
from typing import Iterable

import httpx

OT_URL = "https://api.platform.opentargets.org/api/v4/graphql"
MAX_RETRIES = 5
RETRY_BACKOFF_S = 3

# Exact 15 genes in paper Fig. 5D, in the same order shown there.
TARGET_GENES = [
    "ALK", "APOE", "APP", "BAX", "BRAF", "BRCA1", "BRCA2", "CDK1", "CFTR", "EGFR", "ERBB2", "ESR1", "EZH2", "GCK", "HIF1A", "JAK2", "KRAS", "MYC", "NR5A1", "PINK1", "PTEN", "SLC2A1", "TNF", "TP53", "VEGFA",
]

# |GT| printed in paper Fig. 5D (p.33).
PAPER_GT_SIZE = {
    "APP": 66,
    "KRAS": 36,
    "TNF": 28,
    "SLC2A1": 25,
    "NR5A1": 22,
    "HIF1A": 21,
    "BRCA1": 20,
    "GCK": 20,
    "EGFR": 19,
    "TP53": 16,
    "EZH2": 13,
    "CDK1": 12,
    "VEGFA": 12,
    "BAX": 12,
    "PINK1": 8,
}

SEARCH_QUERY = """
query SearchGene($q: String!) {
  search(queryString: $q, entityNames: ["target"], page: {index: 0, size: 5}) {
    hits {
      id
      object {
        ... on Target {
          approvedSymbol
          approvedName
          symbolSynonyms { label }
          nameSynonyms   { label }
        }
      }
    }
  }
}
"""


def norm(s: str) -> str:
    return " ".join(s.strip().casefold().split())


def dedup_casefold(items: Iterable[str]) -> list[str]:
    out, seen = [], set()
    for item in items:
        if not isinstance(item, str) or not item.strip():
            continue
        text = item.strip()
        key = norm(text)
        if key not in seen:
            seen.add(key)
            out.append(text)
    return out


def post(client: httpx.Client, query: str, variables: dict) -> dict:
    """POST GraphQL, retrying transient Open Targets errors."""
    last_exc = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = client.post(OT_URL, json={"query": query, "variables": variables})
            if resp.status_code in (400, 429, 502, 503, 504):
                raise httpx.HTTPStatusError(
                    f"{resp.status_code} from Open Targets", request=resp.request, response=resp
                )
            resp.raise_for_status()
            body = resp.json()
            if body.get("errors"):
                raise RuntimeError(f"GraphQL errors: {body['errors']}")
            return body["data"]
        except (httpx.HTTPStatusError, httpx.TransportError, RuntimeError) as e:
            last_exc = e
            wait = RETRY_BACKOFF_S * attempt
            print(f"    (attempt {attempt}/{MAX_RETRIES} failed: {e!r} -- retrying in {wait}s)")
            time.sleep(wait)
    raise last_exc


def main():
    results = {}
    with httpx.Client(timeout=60) as client:
        for i, symbol in enumerate(TARGET_GENES, 1):
            data = post(client, SEARCH_QUERY, {"q": symbol})
            hits = data.get("search", {}).get("hits", []) or []
            if not hits:
                raise ValueError(f"No Open Targets target hit for {symbol!r}")

            # Current BioChirp production code prefers an exact approved-symbol hit,
            # then falls back to the first Open Targets result. For these 15 canonical
            # symbols the exact hit should normally exist.
            exact = [
                h for h in hits
                if norm((h.get("object") or {}).get("approvedSymbol") or "") == norm(symbol)
            ]
            best = exact[0] if exact else hits[0]
            target = best.get("object") or {}

            approved_symbol = (target.get("approvedSymbol") or "").strip()
            approved_name = (target.get("approvedName") or "").strip()
            symbol_synonyms = dedup_casefold(
                s.get("label", "") for s in (target.get("symbolSynonyms") or []) if isinstance(s, dict)
            )
            name_synonyms = dedup_casefold(
                s.get("label", "") for s in (target.get("nameSynonyms") or []) if isinstance(s, dict)
            )
            gt_synonyms = dedup_casefold([*symbol_synonyms, *name_synonyms])

            results[symbol] = {
                "ensembl_id": best.get("id"),
                "approved_symbol": approved_symbol,
                "approved_name": approved_name,
                "symbol_synonyms": symbol_synonyms,
                "name_synonyms": name_synonyms,
                "gt_synonyms": gt_synonyms,
            }

            paper_n = PAPER_GT_SIZE.get(symbol)
            marker = "OK" if paper_n is not None and len(gt_synonyms) == paper_n else ("n/a" if paper_n is None else "DIFF")
            print(
                f"[{i:02d}/{len(TARGET_GENES)}] {symbol:6s} -> {best.get('id')} "
                f"({approved_symbol}: {approved_name}) | GT={len(gt_synonyms)} "
                f"paper={paper_n if paper_n is not None else 'n/a'} [{marker}]"
            )
            if approved_symbol and approved_symbol.upper() != symbol.upper():
                print("    WARNING: selected Open Targets hit is not the requested approved symbol.")
            time.sleep(0.2)

    with open("ground_truth.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nSaved ground_truth.json")
    print("\n--- Live Open Targets GT sizes vs paper Fig. 5D ---")
    print(f"{'gene':10s} {'paper':>6s} {'live GT':>8s} {'delta':>7s}")
    for symbol in TARGET_GENES:
        live = len(results[symbol]["gt_synonyms"])
        paper = PAPER_GT_SIZE.get(symbol)
        if paper is None:
            print(f"{symbol:10s} {'n/a':>6s} {live:8d} {'n/a':>7s}")
        else:
            print(f"{symbol:10s} {paper:6d} {live:8d} {live-paper:+7d}")
    print(
        "\nIMPORTANT: Open Targets is live. If counts differ from the paper, freeze this "
        "ground_truth.json and use the same file for every SLM; do not refetch between models."
    )


if __name__ == "__main__":
    main()

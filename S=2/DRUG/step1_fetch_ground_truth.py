"""
STEP 1 -- Ground truth for the full 25-drug project dataset, fetched LIVE from Open Targets.

Paper setup (Fig. 5C / Methods):
  - 25 drugs: the full project dataset (same 25 drugs used in the S=1 / S=2 runs)
  - curated Open Targets synonym sets are the reference ground truth
  - drug ground truth is SYNONYMS ONLY (generic/alternate names, trade names, codes);
    there is no descendant expansion

How the Open Targets drug record is built (mirrors BioChirp's OpenTargetsDrugFetcher in
app/services/synonyms/drug_synonyms.py):
  1. search the drug name (entity "drug"), take the exact-name hit, else the first hit
  2. read  name  synonyms  tradeNames  of that drug
  3. merge synonyms + tradeNames of its salt/formulation variants
     (hits whose name is "<drug> <salt suffix>", e.g. "... hydrochloride")
  4. the benchmark GT = tradeNames + synonyms (+ variants' tradeNames/synonyms),
     with the query drug name and Open Targets' canonical name REMOVED
     (the query itself is never a candidate, so it cannot be part of the GT either)

Only Open Targets is used. No hand-written lists, no other database.

Output: ground_truth.json
"""

import json
import time
from typing import Iterable

import httpx

OT_URL = "https://api.platform.opentargets.org/api/v4/graphql"
MAX_RETRIES = 5
RETRY_BACKOFF_S = 3

# Exact 14 drugs in paper Fig. 5C, in the same order shown there.
TARGET_DRUGS = [
    "acetaminophen", "albuterol", "amoxicillin", "aspirin", "atorvastatin", "ciprofloxacin", "clopidogrel", "colchicine", "diazepam", "hydrocortisone", "ibuprofen", "imatinib", "insulin", "iohexol", "ivermectin", "latanoprost", "levonorgestrel", "metformin", "methotrexate", "omeprazole", "prednisolone", "sildenafil", "simvastatin", "trastuzumab", "warfarin",
]

# |GT| printed in paper Fig. 5C.
PAPER_GT_SIZE = {
    "hydrocortisone": 114,
    "aspirin": 75,
    "levonorgestrel": 67,
    "ivermectin": 46,
    "diazepam": 43,
    "albuterol": 39,
    "methotrexate": 29,
    "prednisolone": 24,
    "simvastatin": 18,
    "omeprazole": 18,
    "iohexol": 17,
    "latanoprost": 15,
    "ciprofloxacin": 15,
    "colchicine": 15,
}

# Same salt/formulation suffix list as BioChirp's OpenTargetsDrugFetcher._SALT_SUFFIXES
SALT_SUFFIXES = {
    "hydrochloride", "hcl", "mesylate", "mesilate", "tosylate",
    "sulfate", "sulphate", "phosphate", "tartrate", "acetate",
    "maleate", "fumarate", "citrate", "succinate", "gluconate",
    "malate", "besylate", "bromide", "chloride", "sodium", "potassium",
    "calcium", "magnesium", "zinc", "lysinate", "dl-lysine", "lysine",
    "xr", "er", "sr", "la", "cr",
}

SEARCH_QUERY = """
query SearchDrug($q: String!, $index: Int!, $size: Int!) {
  search(queryString: $q, entityNames: ["drug"], page: {index: $index, size: $size}) {
    hits { id name }
  }
}
"""

DETAIL_QUERY = """
query GetDrugDetails($drugId: String!) {
  drug(chemblId: $drugId) {
    id name synonyms tradeNames
  }
}
"""


def norm(s: str) -> str:
    return " ".join(s.strip().casefold().split())


def dedup_casefold(items: Iterable[str]) -> list[str]:
    seen, out = set(), []
    for item in items:
        if not isinstance(item, str):
            continue
        item = item.strip()
        key = norm(item)
        if key and key not in seen:
            seen.add(key)
            out.append(item)
    return out


def post(client: httpx.Client, query: str, variables: dict) -> dict:
    last_exc = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = client.post(OT_URL, json={"query": query, "variables": variables})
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


_LABEL_FIELD = None


def _find_label_field(client: httpx.Client) -> str:
    """Open Targets changed synonyms/tradeNames from [String] to [DrugLabelAndSource {label, sources}].
    Ask the live schema which sub-field holds the text, so this keeps working."""
    global _LABEL_FIELD
    if _LABEL_FIELD:
        return _LABEL_FIELD
    q = '{__type(name:"DrugLabelAndSource"){fields{name}}}'
    names = []
    try:
        data = post(client, q, {})
        names = [f["name"] for f in (data.get("__type") or {}).get("fields", [])]
    except Exception:
        pass
    for cand in ("label", "name", "value", "text"):
        if cand in names:
            _LABEL_FIELD = cand
            break
    else:
        _LABEL_FIELD = "label"
    print(f"(Open Targets synonym text field: {_LABEL_FIELD!r}; schema fields seen: {names})")
    return _LABEL_FIELD


def _as_text_list(items) -> list[str]:
    out = []
    for it in items or []:
        if isinstance(it, str):
            out.append(it)
        elif isinstance(it, dict):
            v = it.get(_LABEL_FIELD) or it.get("label") or it.get("name")
            if isinstance(v, str):
                out.append(v)
    return out


def fetch_detail(client: httpx.Client, drug_id: str) -> dict:
    f = _find_label_field(client)
    q = ("query GetDrugDetails($drugId: String!) { drug(chemblId: $drugId) "
         "{ id name synonyms { %s } tradeNames { %s } } }" % (f, f))
    data = post(client, q, {"drugId": drug_id})
    d = data.get("drug") or {}
    if d:
        d["synonyms"] = _as_text_list(d.get("synonyms"))
        d["tradeNames"] = _as_text_list(d.get("tradeNames"))
    return d


def is_salt_variant(canonical: str, hit_name: str) -> bool:
    base, hn = canonical.lower().strip(), hit_name.lower().strip()
    if not base or not hn.startswith(base + " "):
        return False
    suffix = hn[len(base):].strip()
    return bool(suffix) and all(tok in SALT_SUFFIXES for tok in suffix.split())


def main():
    results = {}
    with httpx.Client(timeout=60) as client:
        for i, name in enumerate(TARGET_DRUGS, 1):
            data = post(client, SEARCH_QUERY, {"q": name, "index": 0, "size": 5})
            raw_hits = data.get("search", {}).get("hits", []) or []
            if not raw_hits:
                raise ValueError(f"No Open Targets drug hit for {name!r}")

            seen_ids, hits = set(), []
            for h in raw_hits:
                if h.get("id") and h["id"] not in seen_ids:
                    seen_ids.add(h["id"])
                    hits.append(h)

            exact = [h for h in hits if norm(h.get("name") or "") == norm(name)]
            best = exact[0] if exact else hits[0]
            info = fetch_detail(client, best["id"])
            if not info:
                raise ValueError(f"Open Targets returned no detail for {name!r} ({best['id']})")

            canonical = (info.get("name") or "").strip()
            trade_names = list(info.get("tradeNames") or [])
            synonyms = list(info.get("synonyms") or [])

            variant_hits = [h for h in hits if h["id"] != best["id"]
                            and is_salt_variant(canonical, h.get("name") or "")]
            variant_names = []
            for vh in variant_hits:
                vd = fetch_detail(client, vh["id"])
                trade_names.extend(vd.get("tradeNames") or [])
                synonyms.extend(vd.get("synonyms") or [])
                variant_names.append(vh.get("name"))

            drop = {norm(name), norm(canonical)}
            trade_names = [t for t in dedup_casefold(trade_names) if norm(t) not in drop]
            synonyms = [s for s in dedup_casefold(synonyms) if norm(s) not in drop]
            gt_synonyms = dedup_casefold([*trade_names, *synonyms])

            results[name] = {
                "chembl_id": best["id"],
                "canonical_name": canonical,
                "selected_hit_name": best.get("name"),
                "salt_variants_merged": variant_names,
                "trade_names": trade_names,
                "synonyms": synonyms,
                "gt_synonyms": gt_synonyms,
            }

            paper_n = PAPER_GT_SIZE.get(name)
            marker = "OK" if paper_n is not None and len(gt_synonyms) == paper_n else ("n/a" if paper_n is None else "DIFF")
            print(f"[{i:02d}/{len(TARGET_DRUGS)}] {name:15s} -> {best['id']} "
                  f"(Open Targets name: {canonical}) | GT={len(gt_synonyms)} "
                  f"paper={paper_n if paper_n is not None else 'n/a'} [{marker}]")
            if canonical and norm(canonical) != norm(name):
                print(f"    NOTE: Open Targets calls this drug {canonical!r}, not {name!r} "
                      "(normal for INN vs US names, e.g. albuterol/salbutamol). Check it is the right drug.")
            if variant_names:
                print(f"    merged salt variants: {variant_names}")
            time.sleep(0.2)

    with open("ground_truth.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nSaved ground_truth.json")
    print("\n--- Live Open Targets GT sizes vs paper Fig. 5C ---")
    print(f"{'drug':16s} {'paper':>6s} {'live GT':>8s} {'delta':>7s}")
    tot_live = tot_paper = 0
    for name in TARGET_DRUGS:
        live = len(results[name]["gt_synonyms"])
        paper = PAPER_GT_SIZE.get(name)
        tot_live += live
        if paper is None:
            print(f"{name:16s} {'n/a':>6s} {live:8d} {'n/a':>7s}")
        else:
            tot_paper += paper
            print(f"{name:16s} {paper:6d} {live:8d} {live-paper:+7d}")
    print(f"{'TOTAL':16s} {tot_paper:6d} {tot_live:8d} {tot_live-tot_paper:+7d}")
    print(
        "\nIMPORTANT: Open Targets is live. If counts differ from the paper, freeze this "
        "ground_truth.json and use the same file for every SLM; do not refetch between models."
    )


if __name__ == "__main__":
    main()

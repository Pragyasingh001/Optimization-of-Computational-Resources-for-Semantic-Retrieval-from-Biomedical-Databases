"""
STEP 1 -- Ground truth for the full 25-disease project dataset, fetched LIVE from Open Targets.

GT for each disease = direct synonyms + descendant names + descendant synonyms.

The fetch follows BioChirp's own code exactly
(opentarget_service/app/ontology.py -> get_disease_and_descendant_synonyms,
 and app/services/synonyms/disease_synonyms.py -> OpenTargetsDiseaseFetcher):
  1. search the disease name, take the top hit's ID
  2. get that disease's name + synonyms                (direct synonyms)
  3. get that disease's descendant IDs                  (flat list of child IDs)
  4. get every descendant's name + synonyms, 500 IDs per call

Synonyms and descendants are kept as SEPARATE labeled fields, so later steps
can report synonym recall and descendant recall separately. A term that is
both a direct synonym and a descendant term is labeled as a direct synonym.

At the end it prints your GT sizes next to the paper's Fig 5B sizes, so you
can see whether "synonyms only" or "synonyms + descendants" is closer to
what the paper used.

Output: ground_truth.json
"""

import json
import time

import httpx

OT_URL = "https://api.platform.opentargets.org/api/v4/graphql"
MAX_RETRIES = 5
RETRY_BACKOFF_S = 3
CHUNK_SIZE = 500  # same as BioChirp's ontology.py

TARGET_DISEASES = [
    "Alzheimer disease",
    "Parkinson disease",
    "asthma",
    "breast cancer",
    "chronic kidney disease",
    "chronic obstructive pulmonary disease",
    "colorectal cancer",
    "glaucoma",
    "heart failure",
    "hepatitis C",
    "idiopathic pulmonary fibrosis",
    "leishmaniasis",
    "major depressive disorder",
    "melanoma",
    "osteoarthritis",
    "pancreatic ductal adenocarcinoma",
    "prostate cancer",
    "psoriasis",
    "rheumatoid arthritis",
    "schizophrenia",
    "sickle cell disease",
    "systemic lupus erythematosus",
    "type 1 diabetes mellitus",
    "type 2 diabetes mellitus",
    "ulcerative colitis",
]

# |GT| per disease as printed in the paper, Fig 5B (p.33)
PAPER_GT_SIZE = {
    "glaucoma": 96, "chronic kidney disease": 84, "heart failure": 62,
    "psoriasis": 54, "multiple sclerosis": 47, "pancreatic ductal adenocarcinoma": 36,
    "osteoarthritis": 35, "systemic lupus erythematosus": 29, "leishmaniasis": 28,
    "major depressive disorder": 28, "sickle cell disease": 23,
    "type 1 diabetes mellitus": 20, "ulcerative colitis": 20,
    "idiopathic pulmonary fibrosis": 14,
}

SEARCH_QUERY = """
query Search($q: String!) {
  search(queryString: $q, entityNames: ["disease"], page: {index: 0, size: 1}) {
    hits { id name }
  }
}
"""

ROOT_QUERY = """
query Root($efoId: String!) {
  disease(efoId: $efoId) {
    name
    synonyms { terms }
    descendants
  }
}
"""

DESCENDANTS_META_QUERY = """
query Meta($ids: [String!]!) {
  diseases(efoIds: $ids) {
    id
    name
    synonyms { terms }
  }
}
"""


def post(client: httpx.Client, query: str, variables: dict) -> dict:
    """POST a GraphQL query, retrying transient Open Targets errors."""
    last_exc = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = client.post(OT_URL, json={"query": query, "variables": variables})
            if resp.status_code in (400, 502, 503, 504):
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


def terms_of(disease: dict) -> set[str]:
    """A disease's own name + every synonym term, from every synonym group."""
    terms = set()
    if disease.get("name"):
        terms.add(disease["name"].strip())
    for group in disease.get("synonyms") or []:
        for t in group.get("terms") or []:
            if isinstance(t, str) and t.strip():
                terms.add(t.strip())
    return terms


def main():
    results = {}
    with httpx.Client(timeout=60) as client:
        for i, query_name in enumerate(TARGET_DISEASES, 1):
            hits = post(client, SEARCH_QUERY, {"q": query_name})["search"]["hits"]
            if not hits:
                raise ValueError(f"No Open Targets hit for {query_name!r}")
            efo_id = hits[0]["id"]

            root = post(client, ROOT_QUERY, {"efoId": efo_id})["disease"]
            canonical_name = root["name"]
            direct_synonyms = terms_of(root)
            descendant_ids = root.get("descendants") or []

            descendant_terms = set()
            for start in range(0, len(descendant_ids), CHUNK_SIZE):
                chunk = descendant_ids[start:start + CHUNK_SIZE]
                for d in post(client, DESCENDANTS_META_QUERY, {"ids": chunk})["diseases"] or []:
                    if d:
                        descendant_terms |= terms_of(d)
                time.sleep(0.2)

            # A term that is also a direct synonym stays labeled as a synonym.
            descendant_terms -= direct_synonyms

            results[query_name] = {
                "efo_id": efo_id,
                "canonical_name": canonical_name,
                "synonyms": sorted(direct_synonyms),
                "descendant_ids": descendant_ids,
                "descendant_terms": sorted(descendant_terms),
                "gt_all": sorted(direct_synonyms | descendant_terms),
            }

            print(f"[{i:02d}/{len(TARGET_DISEASES)}] {query_name!r} -> {efo_id} ({canonical_name}) | "
                  f"synonyms={len(direct_synonyms)} descendants={len(descendant_ids)} ids / "
                  f"{len(descendant_terms)} terms")
            if query_name.split()[0].lower() not in canonical_name.lower():
                print("    ⚠ CHECK THIS ONE BY HAND -- canonical name looks different from the query.")
            time.sleep(0.2)

    with open("ground_truth.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved ground_truth.json")

    print("\n--- Your GT sizes vs the paper's Fig 5B |GT| ---")
    print(f"{'disease':35s} {'paper':>6s} {'syn only':>9s} {'syn+desc':>9s}")
    for name, d in results.items():
        print(f"{name:35s} {PAPER_GT_SIZE.get(name, 0):6d} "
              f"{len(d['synonyms']):9d} {len(d['gt_all']):9d}")
    print("(Sizes include the canonical name; the benchmark removes it before scoring.)")


if __name__ == "__main__":
    main()

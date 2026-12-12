"""
STEP 2 -- Build the candidate pool (no API calls).

Paper Fig 5A (p.33) calls the encoder benchmark a "closed-universe evaluation":
the encoder ranks only the terms of the diseases under evaluation, nothing
external. So the pool = every GT term (direct synonyms + descendant terms)
of all 14 diseases, merged. Each disease's terms act as distractors for the
other 13 diseases.

Terms that differ only in letter case are merged (scoring ignores case).

Output: candidate_pool.json -- a flat list of unique strings.
"""

import json


def norm(s: str) -> str:
    return " ".join(s.strip().casefold().split())


with open("ground_truth.json") as f:
    ground_truth = json.load(f)

pool, seen = [], set()
for data in ground_truth.values():
    for term in [data["canonical_name"], *data["gt_all"]]:
        key = norm(term)
        if key and key not in seen:
            seen.add(key)
            pool.append(term)

pool.sort(key=norm)
with open("candidate_pool.json", "w") as f:
    json.dump(pool, f, indent=2)

print(f"Pooled {len(ground_truth)} diseases -> {len(pool)} unique candidate terms")
print("Saved candidate_pool.json")

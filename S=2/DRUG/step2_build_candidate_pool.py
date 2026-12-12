"""
STEP 2 -- Build the paper-style CLOSED synonym universe for the 14 drugs.

Paper Fig. 5A calls this a closed-universe evaluation. The pool is the union of
all curated Open Targets drug synonym labels for the 14 benchmark drugs. A
synonym of one drug acts as a distractor for the other drugs.

No disease descendants and no outside vocabulary are added.
Case-only duplicates are merged because scoring is case-insensitive.

Output: candidate_pool.json
"""

import json


def norm(s: str) -> str:
    return " ".join(s.strip().casefold().split())


with open("ground_truth.json") as f:
    ground_truth = json.load(f)

pool, seen = [], set()
for data in ground_truth.values():
    for term in data["gt_synonyms"]:
        key = norm(term)
        if key and key not in seen:
            seen.add(key)
            pool.append(term)

pool.sort(key=norm)
with open("candidate_pool.json", "w") as f:
    json.dump(pool, f, indent=2)

print(f"Pooled {len(ground_truth)} drugs -> {len(pool)} unique synonym candidates")
print("Saved candidate_pool.json")

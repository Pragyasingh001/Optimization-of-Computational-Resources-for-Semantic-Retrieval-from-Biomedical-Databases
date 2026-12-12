"""
STEP 2 -- Build the paper-style CLOSED synonym universe for the 15 genes.

Paper Fig. 5A calls this a closed-universe evaluation. The pool is the union of
all curated Open Targets gene synonym labels for the 15 benchmark genes. A
synonym of one gene acts as a distractor for the other genes.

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

print(f"Pooled {len(ground_truth)} genes -> {len(pool)} unique synonym candidates")
print("Saved candidate_pool.json")

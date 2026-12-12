CURRENT CONFIGURATION: SapBERT, S=5, 25 disease entities, 16 SLMs.
The original notes below describe the historical paper benchmark; current entity lists are in step1_fetch_ground_truth.py and current model selection is in models.json. Ground truth is fetched live from Open Targets.

BTP Phase 2 -- Disease entity resolution: SapBERT encoder + MedGemma 4B IT validator

GT per disease = direct synonyms + descendant names + descendant synonyms,
fetched live from Open Targets (same 4 GraphQL calls BioChirp uses).

ONE-TIME SETUP
  pip install -r requirements.txt
  MedGemma is gated on Hugging Face:
    1. Open https://huggingface.co/google/medgemma-4b-it and accept the licence
    2. huggingface-cli login      (paste a read token from huggingface.co/settings/tokens)
  NVIDIA GPU (Windows/Linux): install the CUDA build of PyTorch, then check:
    pip uninstall -y torch
    pip install torch --index-url https://download.pytorch.org/whl/cu124
    python3 -c "import torch; print(torch.cuda.is_available())"      -> must say True
  With a small GPU (e.g. RTX 3050 4 GB) step 5 automatically loads MedGemma in
  4-bit (bitsandbytes, ~3 GB VRAM) -- report it as "4-bit quantized MedGemma".
  Force/skip with SLM_QUANT=4bit or SLM_QUANT=none.
  Memory: the model is ~8-9 GB in bfloat16. A Mac with 16 GB RAM is the
  practical minimum. If loading fails on Apple Silicon, try:
    SLM_DTYPE=float32 python3 step5_run_slm.py   (slower, needs more RAM)

RUN ORDER
  1. python3 step1_fetch_ground_truth.py
       -> ground_truth.json   (synonyms, descendant_terms, gt_all -- kept separate)
       Prints your GT sizes next to the paper's Fig 5B sizes. CHECK THIS TABLE:
       it shows whether "synonyms only" or "synonyms + descendants" is closer
       to the paper. Hand-check any line marked ⚠.

  2. python3 step2_build_candidate_pool.py
       -> candidate_pool.json  (all 14 diseases' GT terms merged; closed universe, Fig 5A)

  3. python3 step3_run_encoder.py
       -> results/encoder_fixedk_sweep.csv, results/encoder_s5.csv
       -> candidates_s5.json   (each disease's Adaptive-S=5 list -> input to the SLM)

  4. python3 step4_encoder_graphs.py
       -> results/graphs/encoder_graph1_recall_vs_k.png
       -> results/graphs/encoder_graph2_adaptive_k_vs_gt.png  (Pearson r, paper +0.83)

  5. python3 step5_run_slm.py --max-diseases 1     (quick test first)
     python3 step5_run_slm.py                      (all 14)
       -> results/slm_outputs.json  (accepted terms, raw replies, latency, memory)

  6. python3 step6_score_slm.py
       -> results/slm_scores.csv, results/slm_summary.json
       -> results/graphs/slm_graph1_precision_recall.png   (like Fig 6B)
       -> results/graphs/slm_graph2_per_disease.png
       -> results/graphs/slm_graph3_latency.png            (like Fig 6N)
       -> results/graphs/slm_graph4_syn_vs_desc_recall.png

WHAT FOLLOWS THE PAPER / GITHUB
  - 14 diseases, curated Open Targets terms, closed-universe pool      (p.18, Fig 5A)
  - SapBERT mean-token, fixed k 25-725, Adaptive-S with S=5            (p.18; config/settings.py)
  - Exact case-insensitive match scoring                               (p.18)
  - Adaptive candidate pools passed to the language model, zero-shot,
    same prompt and fixed settings for every term                      (Fig 6 caption, p.34)
  - Precision/recall before and after filtering, plus latency          (p.18)
  - Category + term + candidate list in one message, greedy decoding,
    output parsed as a Python list, returned strings checked against
    the candidates (model cannot add terms)                            (GitHub main.py)
  - Prompt rules = GitHub's semantic_match_agent.md rules
    (equivalent OR descendant kept; ancestor/sibling/other rejected)
  - Descendant fetch = same 4 GraphQL queries as GitHub ontology.py

YOUR OWN CHOICES (say these clearly if asked)
  - GT includes descendants: from the mentor's requirement and GitHub's
    disease synonym expander. Paper text says "curated Open Targets synonym
    sets"; step 1's table shows which version matches the paper's sizes.
  - Model: MedGemma 4B IT (paper tested 9 API LLMs, not this one).
  - Candidates sent in chunks of 50 (GitHub caps at 50; here nothing is
    dropped, every candidate is judged).
  - Memory instead of cost (local model, no per-token price).
  - Synonym recall vs descendant recall split (own analysis).

PAPER NUMBERS TO COMPARE AGAINST
  Encoder (SapBERT, diseases, p.6): recall 0.94, precision 0.40-0.42, r = 0.83
    (paper GT; your GT with descendants is larger, so numbers can differ)
  LLM filters (p.7, Fig 6): precision > 0.84 for every model; retained recall
    0.27-0.74 across models and entity types; median latency 0.77-9.9 s/term

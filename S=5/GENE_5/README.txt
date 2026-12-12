CURRENT CONFIGURATION: SapBERT, S=5, 25 gene entities, 16 SLMs.
The original notes below describe the historical paper benchmark; current entity lists are in step1_fetch_ground_truth.py and current model selection is in models.json. Ground truth is fetched live from Open Targets.

BTP GENE SLM BENCHMARK
======================
Paper-style gene entity resolution: SapBERT Adaptive-S=5 + multiple SLM validators.

THIS PACKAGE IS THE GENE VERSION OF THE DISEASE ZIP.
It keeps the same overall workflow and per-model result folders, but removes all
disease-descendant logic because the paper's gene experiment is synonym-only.

EXACT 15 PAPER GENES (Fig. 5D)
  APP, KRAS, TNF, SLC2A1, NR5A1, HIF1A, BRCA1, GCK, EGFR, TP53,
  EZH2, CDK1, VEGFA, BAX, PINK1

PAPER GROUND TRUTH
  Curated Open Targets gene synonym sets only:
    symbolSynonyms + nameSynonyms
  No descendants, no UniProt/HGNC/MyGene/NCBI union for evaluation GT.
  Exact case-insensitive match is used for scoring.

Paper Fig. 5D |GT| values:
  APP 66, KRAS 36, TNF 28, SLC2A1 25, NR5A1 22, HIF1A 21, BRCA1 20,
  GCK 20, EGFR 19, TP53 16, EZH2 13, CDK1 12, VEGFA 12, BAX 12, PINK1 8.

IMPORTANT ABOUT OPEN TARGETS
  The paper used Open Targets as the synonym reference, but Open Targets is a live
  resource and can change. Step 1 prints the live GT count beside the paper count.
  If any count differs, that is NOT automatically a coding error. Freeze the generated
  ground_truth.json and use the exact same file for all SLMs.

ONE-TIME SETUP
  pip install -r requirements.txt

  For gated Hugging Face models, accept the model licence and login first:
    huggingface-cli login

  NVIDIA GPU: install a CUDA PyTorch build and verify:
    python3 -c "import torch; print(torch.cuda.is_available())"

RUN ORDER
  1. python3 step1_fetch_ground_truth.py
       -> ground_truth.json
       -> fetches Open Targets symbolSynonyms + nameSynonyms for the exact 15 genes
       -> prints live GT counts vs paper Fig. 5D

  2. python3 step2_build_candidate_pool.py
       -> candidate_pool.json
       -> closed synonym universe across the 15 genes

  3. python3 step3_run_encoder.py
       -> results/encoder_fixedk_sweep.csv
       -> results/encoder_s5.csv
       -> candidates_s5.json
       Uses SapBERT, fixed k=25..725 and Adaptive-S=5.
       Paper comparison: SapBERT gene recall ~0.84; Fig. 5P r=+0.49.

  4. python3 step4_encoder_graphs.py
       -> results/graphs/encoder_graph1_recall_vs_k.png       (Fig. 5G style)
       -> results/graphs/encoder_graph2_adaptive_k_vs_gt.png  (Fig. 5M/P style)

  ONE SLM
  5. python3 step5_run_slm.py --model google/medgemma-4b-it
       Optional quick test: --max-genes 1
       -> results/models/medgemma-4b-it/slm_outputs.json
       Re-running resumes unless --fresh is used.

  6. python3 step6_score_slm.py --model google/medgemma-4b-it
       -> slm_scores.csv
       -> slm_summary.json
       -> 5 graphs in that model's graphs/ folder:
          1. precision-recall before/after, paper Fig. 6J style
          2. per-gene precision and recall
          3. latency distribution, paper Fig. 6N style
          4. recall distribution across 15 genes
          5. recall vs GT synonym-set size
       -> updates:
          results/all_models_tracker.csv
          results/all_models_per_gene.csv

  ALL MODELS
     python3 run_all_models.py
     python3 run_all_models.py --dry-run
     python3 run_all_models.py --only medgemma

  7. python3 step7_compare_all_models.py
       -> results/combined/final_summary.csv/.md
       -> results/combined/timing_summary.csv/.md
       -> combined_graph1_precision_recall_f1.png
       -> combined_graph2_latency.png
       -> combined_graph3_precision_vs_recall.png   (closest combined analogue of Fig. 6J)
       -> combined_graph4_recall_distribution.png
       -> combined_graph5_best_balance.png

  OR RUN EVERYTHING
     bash run_everything.sh

PROMPT / FAIRNESS
  prompts/validator_prompt.txt is frozen and used unchanged for every SLM.
  It is gene-specific and synonym-only: same gene aliases/names are accepted;
  other genes, family members and merely related biological entities are rejected.

  Every model receives the SAME:
    - 15 genes
    - ground_truth.json
    - SapBERT candidate lists
    - candidate chunks (50)
    - prompt
    - greedy decoding
    - exact case-insensitive scoring

  Paper Fig. 6 used fixed inference settings including temperature 0, seed 42 and
  max_tokens=1024. This package uses greedy decoding and max_new_tokens=1024 by
  default (unless models.json explicitly gives a model-specific override).

WHAT MATCHES THE PAPER
  - 15 exact genes from Fig. 5D
  - Open Targets curated synonym ground truth
  - closed-universe candidate retrieval
  - SapBERT
  - fixed-k 25..725
  - Adaptive-S=5
  - exact case-insensitive scoring
  - zero-shot SLM filtering of the adaptive candidate pool
  - precision/recall before and after filtering
  - latency
  - paper-style gene precision-recall comparison (Fig. 6J)

WHAT IS EXTRA FOR YOUR BTP
  - local biomedical SLMs instead of the paper's 9 API LLMs
  - F1 and memory/VRAM tracking
  - per-gene graphs and recall-distribution graphs
  - F1-vs-speed best-balance graph
  - parsing/invented-output checks

MODEL LIST
  models.json is copied from the disease benchmark so gene and disease runs use the
  same 18 intended SLM/control models. Entries marked CHECK/gated behave exactly as
  in the disease ZIP: failed/gated models are logged and the loop continues.

CURRENT CONFIGURATION: SapBERT, S=5, 25 drug entities, 16 SLMs.
The original notes below describe the historical paper benchmark; current entity lists are in step1_fetch_ground_truth.py and current model selection is in models.json. Ground truth is fetched live from Open Targets.

BTP -- DRUG entity resolution: SapBERT encoder -> small language model (SLM) validator
=====================================================================================

Same design as the disease and gene runs, set up for the 14 drugs of the BioChirp paper
(Fig. 5C), following the paper and the BioChirp GitHub code.

FLOW
  drug name -> SapBERT ranks a closed pool of drug synonyms -> Adaptive-S=5 keeps the
  candidate list -> an SLM (same prompt for every model) keeps only the names of the SAME
  drug -> output compared with the Open Targets reference -> precision / recall / F1 / latency

THE 14 DRUGS AND THEIR PAPER |GT| (Fig. 5C)
  hydrocortisone 114, aspirin 75, levonorgestrel 67, ivermectin 46, diazepam 43,
  albuterol 39, methotrexate 29, prednisolone 24, simvastatin 18, omeprazole 18,
  iohexol 17, latanoprost 15, ciprofloxacin 15, colchicine 15.

GROUND TRUTH
  Open Targets ONLY (drug name, synonyms, trade names, plus salt variants merged exactly as
  BioChirp's OpenTargetsDrugFetcher does). No hand-written lists. No descendants for drugs.
  The query drug name and Open Targets' own canonical name are removed from the GT because
  the query itself is never a candidate.
  Open Targets is a live resource. Step 1 prints the live count next to the paper count.
  If counts differ, that is not automatically an error. Freeze ground_truth.json and use the
  exact same file for all SLMs (do not run step 1 again between models).
  Albuterol is called "salbutamol" in Open Targets (INN): step 1 prints a NOTE for that.

POOL
  Closed universe (paper Fig. 5A): the union of the 14 drugs' reference synonyms. A synonym of
  one drug acts as a distractor for the other 13. Nothing else is added.

PROMPT
  prompts/validator_prompt.txt -- one fixed drug prompt, identical for every model.
  Its example (imatinib) is NOT one of the 14 test drugs, so it leaks no answers.
  The BioChirp GitHub prompt (resources/prompts/semantic_match_agent.md) is generic and takes
  the category "drug_name"; this is a drug-specific version of the same task.

ONE-TIME SETUP
  pip install -r requirements.txt
  huggingface-cli login            (or: hf auth login)   -- gated models need the licence accepted
  python3 -c "import torch; print(torch.cuda.is_available())"     -> must print True

RUN ORDER
  1. python3 step1_fetch_ground_truth.py        -> ground_truth.json  (check the DIFF table)
  2. python3 step2_build_candidate_pool.py      -> candidate_pool.json
  3. python3 step3_run_encoder.py               -> candidates_s5.json, encoder CSVs
  4. python3 step4_encoder_graphs.py            -> 2 encoder graphs
  5+6. python3 run_all_models.py                -> every model in models.json (step 5 + step 6)
       (re-run the same command to retry failed models; finished ones are skipped)
  7. python3 step7_compare_all_models.py        -> combined table + 5 combined graphs

  Or everything:  bash run_everything.sh

OUTPUTS
  results/encoder_s5.csv, encoder_fixedk_sweep.csv, graphs/encoder_graph1/2
  results/models/<model>/  slm_outputs.json, slm_scores.csv, slm_summary.json, graphs/ (5 graphs)
  results/combined/        final_summary.csv/.md, timing_summary.csv/.md, combined_graph1-5
  results/run_log.csv      read the LAST row of each model

PAPER REFERENCE NUMBERS FOR DRUGS
  SapBERT drug recall 0.68, precision 0.40-0.42, adaptive-count vs |GT| correlation r = 0.81.
  Hitting 0.9 recall needs 300-475 fixed candidates for drugs (hardest of the three types).
  Paper LLM filters: precision above 0.84, recall varies by model.

NOTES
  - Same 18 models as the disease/gene runs (models.json). BioMedLM is skipped automatically
    (1024-token context window is too small for this prompt).
  - The server run uses bfloat16 on a large GPU; GPUs under 10 GB use 4-bit automatically.

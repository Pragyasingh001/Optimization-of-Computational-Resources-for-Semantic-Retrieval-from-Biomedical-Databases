# Drug entity retrieval and SLM filtering (S=2, 3 encoders)

## Configuration

| Setting | Value |
| --- | --- |
| Dataset | 25 drug entities (defined in `step1_fetch_ground_truth.py`) |
| Ground truth | Open Targets: trade names and other synonyms (generic names, codes, salt/formulation-variant names merged in). The two are tracked separately (`trade_recall`, `othersyn_recall`). |
| Candidate pool | Closed universe of reference terms from the dataset |
| Encoders | 3, run independently per entity: `cambridgeltl/SapBERT-from-PubMedBERT-fulltext-mean-token` (SapBERT), `dmis-lab/biosyn-sapbert-bc5cdr-disease` (BioSyn), `ncbi/MedCPT-Query-Encoder` (MedCPT-Query) |
| Ranking | Cosine similarity of normalized mean-pooled embeddings |
| Adaptive cutoff | Kneedle, S=2; fallback to min(50, pool size) if no knee is detected |
| SLMs | 16, defined in `models.json`, run against each of the 3 encoders' candidates |
| Filtering | Fixed domain-specific prompt; 50 candidates per chunk, processed sequentially |
| Generation | Greedy decoding; seed 42; max new tokens 1024 (per-model overrides in `models.json`) |
| Model precision | BF16 by default; automatic 4-bit quantization on CUDA GPUs below 10 GB |
| Evaluation | Exact matching after case and whitespace normalization; precision, recall, F1, latency, memory and parsing diagnostics, per encoder |

## Setup

Use Python 3.10+ with a CUDA-compatible PyTorch installation and an NVIDIA GPU. Internet access is required for Open Targets and model downloads. Accept the licences for gated Hugging Face models before authentication.

From the directory containing the extracted folder:

```bash
cd DRUG
python3 -m pip install -r requirements.txt
hf auth login
python3 -c "import torch; print(torch.cuda.is_available())"
```

The CUDA check should print `True` for GPU execution.

## Run the complete experiment

```bash
bash run_everything.sh
```

Alternatively, run in the background:

```bash
nohup bash run_everything.sh > run.log 2>&1 &
tail -f run.log
```

To test the full pipeline without a GPU or real model downloads (stub models, synthetic timing):

```bash
DRY=1 bash run_everything.sh
```

## Source files and individual execution

Execute from the package directory in the following order. Each encoder has its own subfolder under `results/`, so steps 5–8 are repeated once per encoder.

| File | Command | Purpose |
| --- | --- | --- |
| `step1_fetch_ground_truth.py` | `python3 step1_fetch_ground_truth.py` | Fetch reference terms for all 25 drugs and save `ground_truth.json`. |
| `step2_build_candidate_pool.py` | `python3 step2_build_candidate_pool.py` | Merge reference terms into `candidate_pool.json`. |
| `step3_run_encoders.py` | `python3 step3_run_encoders.py --S 2` | Rank candidates with all 3 encoders, save `results/<n>_<Encoder>_results/encoder/candidates_S2.json` and `encoder_summary.json` for each. |
| `step5_run_slm.py` | `python3 step5_run_slm.py --encoder-dir results/1_SapBERT_results --model microsoft/MediPhi-MedCode` | Filter one encoder's candidates with one model; save raw and accepted outputs. |
| `step6_score_slm.py` | `python3 step6_score_slm.py --encoder-dir results/1_SapBERT_results --model microsoft/MediPhi-MedCode` | Score the same model against ground truth. |
| `run_all_models.py` | `python3 run_all_models.py --encoder-dir results/1_SapBERT_results` | Execute steps 5–6 for all 16 models, against one encoder (repeat for each of the 3 encoder folders). |
| `step7_compare_all_models.py` | `python3 step7_compare_all_models.py --encoder-dir results/1_SapBERT_results` | Generate that encoder's combined table (repeat for each of the 3 encoder folders). |
| `step8_compare_encoders.py` | `python3 step8_compare_encoders.py` | Compare all 3 encoders against each other, once all 3 have finished step 7. |
| `run_everything.sh` | `bash run_everything.sh` | Execute the complete pipeline: all 3 encoders, then all 16 models per encoder, then the cross-encoder comparison. |
| `models.json` | Configuration file | 16 model identifiers and model-specific generation settings. |
| `prompts/validator_prompt.txt` | Input file | Shared drug-specific validation prompt. |
| `requirements.txt` | `python3 -m pip install -r requirements.txt` | Install dependencies. |

To run only one model after encoder retrieval, against one encoder:

```bash
python3 run_all_models.py --encoder-dir results/1_SapBERT_results --only MediPhi-MedCode
python3 step7_compare_all_models.py --encoder-dir results/1_SapBERT_results
```

To run only one encoder (for testing step 3 alone):

```bash
python3 step3_run_encoders.py --S 2 --only SapBERT
```

## Output files

For each encoder (`results/1_SapBERT_results/`, `results/2_BioSyn_results/`, `results/3_MedCPT-Query_results/`):
- `encoder/candidates_S2.json`: ranked candidates and adaptive cutoff per drug.
- `encoder/encoder_summary.json`: that encoder's own precision/recall/F1 before any SLM filtering.
- `models/<model>/slm_outputs.json`: per-entity filtering outputs and inference diagnostics.
- `models/<model>/slm_scores.csv`: per-entity scores.
- `models/<model>/slm_summary.json`: aggregate model metrics, including the trade-name-vs-other-synonym preference test.
- `all_models_tracker.csv` / `all_models_per_drug.csv`: running tables across all finished models.
- `combined/final_summary.csv` (+ `.md`): that encoder's 16-model comparison, ranked by F1.

Across all 3 encoders:
- `results/encoder_comparison/`: precision/recall/F1/latency tables (model x encoder), `encoders_summary.csv` (each encoder alone, no SLM), `comparison_summary.md`, and 2 summary plots.

## Reproducibility

Retain `ground_truth.json`, `candidate_pool.json` and each encoder's `candidates_S2.json` for repeated model runs. Open Targets is a live resource, so a new fetch may change the reference data. The full runner reuses existing intermediate files and skips models with saved summaries; partial inference outputs can be resumed per encoder. Run test or dry-run experiments in a separate copy to avoid mixing test outputs with measured results. Check that all 25 entities, all 3 encoders and all 16 models have completed successfully before reporting aggregate results. Record GPU, software versions and actual precision settings when comparing latency and memory.

## Models

1. `microsoft/MediPhi-Instruct`
2. `microsoft/MediPhi-MedWiki`
3. `microsoft/MediPhi-PubMed`
4. `microsoft/MediPhi-MedCode`
5. `google/medgemma-4b-it`
6. `UCSC-VLAA/MedReason-8B`
7. `microsoft/MediPhi-Clinical`
8. `InfiX-ai/InfiMed-RL-3B`
9. `AdaptLLM/biomed-Qwen2.5-VL-3B-Instruct`
10. `InfiX-ai/InfiMed-SFT-3B`
11. `BioMistral/BioMistral-7B`
12. `m42-health/Llama3-Med42-8B`
13. `ncbi/Gene-R1`
14. `FreedomIntelligence/Apollo-2B`
15. `AdaptLLM/medicine-chat`
16. `Qwen/Qwen3-4B-Instruct-2507`

(BioMedLM and medgemma-1.5-4b-it are excluded from this 16-model list — see `models.json`'s `note` field.)

## Encoders

1. `cambridgeltl/SapBERT-from-PubMedBERT-fulltext-mean-token` (SapBERT)
2. `dmis-lab/biosyn-sapbert-bc5cdr-disease` (BioSyn)
3. `ncbi/MedCPT-Query-Encoder` (MedCPT-Query)

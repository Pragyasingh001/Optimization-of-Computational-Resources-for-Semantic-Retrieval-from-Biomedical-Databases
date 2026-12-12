# Disease entity retrieval and SLM filtering (S=5)

## Configuration

| Setting | Value |
| --- | --- |
| Dataset | 25 disease entities (defined in `step1_fetch_ground_truth.py`) |
| Ground truth | Open Targets: Direct disease synonyms, descendant names and descendant synonyms. Direct and descendant terms are tracked separately. |
| Candidate pool | Closed universe of reference terms from the dataset |
| Encoder | `cambridgeltl/SapBERT-from-PubMedBERT-fulltext-mean-token` |
| Ranking | Cosine similarity of normalized mean-pooled embeddings |
| Adaptive cutoff | Kneedle, S=5; fallback to min(50, pool size) if no knee is detected |
| Fixed-k encoder sweep | 25 to 725, step 25 |
| SLMs | 16, defined in `models.json` |
| Filtering | Fixed domain-specific prompt; 50 candidates per chunk, processed sequentially |
| Generation | Greedy decoding; seed 42; max new tokens 1024 (MedReason: 2048) |
| Model precision | BF16 by default; automatic 4-bit quantization on CUDA GPUs below 10 GB |
| Evaluation | Exact matching after case and whitespace normalization; precision, recall, F1, latency, memory and parsing diagnostics |

## Setup

Use Python 3.10+ with a CUDA-compatible PyTorch installation and an NVIDIA GPU. Internet access is required for Open Targets and model downloads. Accept the licences for gated Hugging Face models before authentication.

From the directory containing the extracted folder:

```bash
cd DISEASE_5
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

## Source files and individual execution

Execute from the package directory in the following order. Steps 5 and 6 are repeated for each model by `run_all_models.py`.

| File | Command | Purpose |
| --- | --- | --- |
| `step1_fetch_ground_truth.py` | `python3 step1_fetch_ground_truth.py` | Fetch reference terms and save `ground_truth.json`. |
| `step2_build_candidate_pool.py` | `python3 step2_build_candidate_pool.py` | Merge reference terms into `candidate_pool.json`. |
| `step3_run_encoder.py` | `python3 step3_run_encoder.py` | Rank candidates, evaluate fixed-k and adaptive retrieval, save `candidates_s5.json` and encoder CSVs. |
| `step4_encoder_graphs.py` | `python3 step4_encoder_graphs.py` | Generate encoder evaluation plots. |
| `step5_run_slm.py` | `python3 step5_run_slm.py --model microsoft/MediPhi-MedCode` | Filter candidates for one model; save raw and accepted outputs. |
| `step6_score_slm.py` | `python3 step6_score_slm.py --model microsoft/MediPhi-MedCode` | Score the same model against ground truth and generate plots. |
| `run_all_models.py` | `python3 run_all_models.py` | Execute steps 5–6 for all 16 models. |
| `step7_compare_all_models.py` | `python3 step7_compare_all_models.py` | Generate combined tables and comparison plots. |
| `run_everything.sh` | `bash run_everything.sh` | Execute the complete pipeline. |
| `models.json` | Configuration file | Model identifiers and model-specific generation settings. |
| `prompts/validator_prompt.txt` | Input file | Shared disease-specific validation prompt. |
| `requirements.txt` | `python3 -m pip install -r requirements.txt` | Install dependencies. |

To run only one model after encoder retrieval:

```bash
python3 run_all_models.py --only MediPhi-MedCode
python3 step7_compare_all_models.py
```

## Output files

- `results/encoder_s5.csv`: adaptive encoder baseline.
- `results/encoder_fixedk_sweep.csv`: fixed-k retrieval evaluation.
- `results/graphs/`: encoder plots.
- `results/models/<model>/slm_outputs.json`: per-entity filtering outputs and inference diagnostics.
- `results/models/<model>/slm_scores.csv`: per-entity scores.
- `results/models/<model>/slm_summary.json`: aggregate model metrics.
- `results/models/<model>/graphs/`: individual model plots.
- `results/combined/final_summary.csv` and `timing_summary.csv`: model comparisons and timing results; Markdown summaries and plots are also generated.
- `results/run_log.csv`: model execution status; inspect the latest status for each model.

## Reproducibility

Retain `ground_truth.json`, `candidate_pool.json` and `candidates_s5.json` for repeated model runs. Open Targets is a live resource, so a new fetch may change the reference data. The full runner reuses existing intermediate files and skips models with saved summaries; partial inference outputs can be resumed. Run test or dry-run experiments in a separate copy to avoid mixing test outputs with measured results. Check that all 25 entities and all 16 models have completed successfully before reporting aggregate results. Record GPU, software versions and actual precision settings when comparing latency and memory.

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

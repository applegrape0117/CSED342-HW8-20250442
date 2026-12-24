# Problem 3 — controlled refinement experiments

Unzip this archive in the repository root containing the completed baseline
model.py. Do not overwrite or modify model.py, train.py, evaluate.py, data.py,
sample.py, configs/small.json, or the provided dataset.

## Experiments

Each experiment keeps the official BPE-512 tokenizer, context length 128,
6 blocks, width 256, 8 heads, batch 16, 5,000 steps, seed 2026,
the original validation intervals, optimizer, and warmup/cosine schedule.
The learning-rate experiment changes only the peak rate; the dropout
experiment changes only the dropout probability. The combined variant
tests all changes together; it is not assumed to be better.

| Variant | Change compared with baseline | Parameters (calculated) |
| --- | --- | ---: |
| preln | LayerNorm before each sublayer, plus a final LayerNorm | 4,902,912 |
| rope | Rotary position encoding on Q/K instead of learned absolute embeddings | 4,869,632 |
| swiglu | Gated SiLU MLP, hidden size 680 instead of a 1024-wide GELU MLP | 4,892,128 |
| lr | Peak learning rate 0.0006 instead of 0.0003 | 4,902,400 |
| dropout | Dropout 0.05 instead of 0.10 | 4,902,400 |
| combined | All five changes | 4,859,872 |

The counts are computed for the exact architecture and tied embedding/head;
the smoke test verifies actual PyTorch parameter counts before training.
RoPE injects relative position information into attention, Pre-LN changes
the residual gradient path, and SwiGLU introduces a multiplicative gate.
These are hypotheses, not observed improvements.

## Run

Use the same working Python/CUDA environment as the baseline.
The automated runner works on Linux and Windows. From the repository root:

    python check_refinements.py
    python run_refinements.py --device cuda:0

The runner trains each model sequentially, not in parallel. Expect roughly
six baseline-length training runs, plus evaluations. It skips completed runs
after checking their saved configuration; a failed partial run must be renamed
before retrying so results are not silently overwritten. On finishing all
six, validation PPL determines which refinement receives a final test
evaluation and text sample; the test split is never used to choose a model.

To run one experiment at a time:

    python run_refinements.py --device cuda:0 --only preln
    python run_refinements.py --device cuda:0 --only rope
    python run_refinements.py --device cuda:0 --only swiglu
    python run_refinements.py --device cuda:0 --only lr
    python run_refinements.py --device cuda:0 --only dropout
    python run_refinements.py --device cuda:0 --only combined

For this manual route, commit and push each completed experiment separately.
Review the code before committing the shared infrastructure. After each
experiment, commit its training config, real result JSON, and best checkpoint
(e.g. configs/refinement/preln.json, refinement_results/preln.json,
runs/refine_preln/best.pt). Keep the actual commit history, not invented
intermediate work. Add an experiment-specific explanation if appropriate.
The original course README still needs its measured result table before
submission. Include acknowledgement of outside code assistance as required
by your course.

To rebuild the comparison without training new variants:

    python run_refinements.py --device cuda:0 --collect-only

Direct example (Linux shell only; variant is saved inside the checkpoint):

    HW8_VARIANT=preln python train.py --module model_refined --config configs/refinement/preln.json --out runs/refine_preln --device cuda:0
    python evaluate.py --checkpoint runs/refine_preln/best.pt --split val

The equivalent PowerShell selection is:
    $env:HW8_VARIANT = "preln"
    python train.py --module model_refined --config configs/refinement/preln.json --out runs/refine_preln --device cuda:0
    Remove-Item Env:HW8_VARIANT

## Outputs

- runs/refine_<variant>/best.pt (selected by validation)
- runs/refine_<variant>/history.json and summary.json
- refinement_results/<variant>.json
- refinement_results/comparison.csv and comparison.json
- refinement_results/best_refined_sample.txt (after all runs finish)

If local baseline evaluation files are available, they are used. Otherwise
the result table uses the baseline values supplied by the student:
validation PPL 8.193370960033855, test PPL 8.053846004921429,
4,902,400 parameters, best step 5,000. No refinement metrics are prefilled.
If the baseline wins, report that fact; don't substitute the test winner.

## References for the architecture choices

- Xiong et al., "On Layer Normalization in the Transformer Architecture", ICML 2020. https://proceedings.mlr.press/v119/xiong20b.html
- Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding", 2021 preprint. https://arxiv.org/abs/2104.09864
- Shazeer, "GLU Variants Improve Transformer", 2020 preprint. https://arxiv.org/abs/2002.05202

The implementation uses basic PyTorch tensor operations and layers; no
prebuilt attention or pretrained weights. Model checks and full training must
be run on a machine with PyTorch installed.

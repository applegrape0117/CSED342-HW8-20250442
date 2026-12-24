# CSED342 HW8 — Implementing a GPT Language Model

POSTECH | CSED342 Artificial Intelligence | Fall 2026  
Student ID: 20250442  
Assignment: [assign8.pdf](assign8.pdf)

This project implements a small decoder-only GPT model in PyTorch and trains it on the provided TinyStories BPE dataset. The baseline follows the architecture and training settings given in Problem 2. Six additional experiments were conducted for Problem 3.

## Results

| Model | Validation PPL ↓ | Test PPL ↓ | Parameters |
| :--- | ---: | ---: | ---: |
| Baseline (Problem 2) | 8.1934 | 8.0538 | 4,902,400 |
| Combined | 5.1007 | 5.0489 | 4,859,872 |

The combined model had the lowest validation perplexity among all seven models. Compared with the baseline, its validation PPL decreased by 37.75% and its test PPL decreased by 37.31%. It also has 42,528 fewer parameters. Both models remain below the 5 million parameter limit.

- Baseline checkpoint: [best.pt](runs/baseline/best.pt)
- Best refined checkpoint: [best.pt](runs/refine_combined/best.pt)
- Full results: [comparison.csv](refinement_results/comparison.csv) and [comparison.json](refinement_results/comparison.json)
- Final report (submission path): [report/final_report.pdf](report/final_report.pdf)

Perplexity (PPL) is the exponential of the mean next-token cross-entropy loss. Lower values indicate better prediction of the target tokens when evaluated on the same data and tokenizer.

## 1. Setup

Run commands from the repository root. The provided data and tokenizer are in `data/tinystories_bpe/`; no additional data preprocessing or tokenizer training is needed.

```bash
conda create -n hw8 python=3.12 -y
conda activate hw8
python -m pip install -r requirements.txt
```

For the course CSE cluster, use `python -m pip install -r requirements-cluster.txt` instead. Request the necessary GPU allocation before running the training commands.

| Setting | Value |
| :--- | :--- |
| Transformer blocks | 6 |
| Embedding dimension | 256 |
| Attention heads | 8 |
| Sequence length | 128 |
| BPE vocabulary size | 512 |
| Batch size | 16 |
| Training steps | 5,000 per model |
| Baseline peak learning rate | 0.0003 |
| Baseline dropout | 0.10 |
| Random seed | 2026 |

## 2. Baseline implementation (Problem 2 Part A)

The five required regions in `model.py` implement the following operations:

- **2a:** Scaled dot-product attention, causal masking, attention dropout and aggregation of value vectors.
- **2b:** Residual connections and LayerNorm after attention and the feed-forward network.
- **2c:** Token and learned positional embeddings, six Transformer blocks and vocabulary logits.
- **2d:** Cross-entropy loss between the logits and the aligned next-token targets.
- **2e:** Autoregressive text generation using the provided token selection helper.

The supplied data, model configuration and training scripts are retained. Attention is computed with basic tensor operations rather than a prebuilt attention module.

To run the baseline unit tests:

```bash
python -m unittest discover -s tests -v
```

## 3. Baseline training and evaluation (Problem 2 Part B)

The following commands reproduce the baseline experiment using the provided settings:

```bash
python train.py --out runs/baseline --device cuda:0
python evaluate.py --checkpoint runs/baseline/best.pt --split val
python evaluate.py --checkpoint runs/baseline/best.pt --split test
python sample.py --checkpoint runs/baseline/best.pt --prompt "Once upon a time"
```

Use `--device auto` if automatic device selection is preferred. Training selects the best checkpoint using validation NLL. For the recorded baseline run, the best checkpoint was selected at step 5,000.

### Baseline generated example

```text
Once upon a time there was a small girl named Lily. She loved to play outside in the water and trubck with her toyself.
One day, Lily went to the park with her mommy and said, "I am sorry, Lily. I'm sorry with you," said Lily.
```

This excerpt from the generated sample shows that the model learned simple storytelling patterns and common words, although some spelling errors and confusing dialogue remain.

## 4. Refinements (Problem 3)

The baseline `model.py` is unchanged for comparison. The refined model is implemented in `model_refined.py`, and its settings are defined in `model_refined_config.py` and `configs/refinement/`.

### Methods

| Experiment | Change from baseline |
| :--- | :--- |
| Pre-LN | Apply LayerNorm before each attention and MLP sublayer and add a final LayerNorm. |
| RoPE | Replace learned absolute position embeddings with rotary position encoding on query and key vectors. |
| SwiGLU | Replace the GELU MLP with a gated SiLU MLP with hidden size 680 to keep the parameter count comparable. |
| Learning rate | Increase the peak learning rate from 0.0003 to 0.0006. |
| Dropout | Reduce the dropout probability from 0.10 to 0.05. |
| Combined | Apply all five changes together. |

### Results

| Method | Validation PPL ↓ | Parameters | PPL reduction vs. baseline |
| :--- | ---: | ---: | ---: |
| Baseline (Problem 2) | 8.1934 | 4,902,400 | 0.00% |
| Pre-LN | 6.8759 | 4,902,912 | 16.08% |
| RoPE | 6.9664 | 4,869,632 | 14.98% |
| SwiGLU | 7.6133 | 4,892,128 | 7.08% |
| Learning rate | 6.1811 | 4,902,400 | 24.56% |
| Dropout | 7.8087 | 4,902,400 | 4.70% |
| Combined | 5.1007 | 4,859,872 | 37.75% |

All refinement runs used the same TinyStories data, BPE tokenizer, sequence length, batch size, seed and 5,000-step training budget. All six best checkpoints were selected at step 5,000. The test PPL was measured for the baseline and the combined model, which was selected based on validation PPL; no test PPL is reported for the other five variants.

Of the individual changes, increasing the learning rate gave the largest reduction in validation PPL (24.56%). Pre-LN and RoPE also improved the results, while SwiGLU and lower dropout produced smaller gains. The combined model performed best, but one run per configuration cannot establish how consistently each change improves performance across different seeds.

### Reproduce the refinement experiments

Run all six experiments sequentially:

```bash
python check_refinements.py
python run_refinements.py --device cuda:0
```

Or run an individual configuration:

```bash
python run_refinements.py --device cuda:0 --only preln
python run_refinements.py --device cuda:0 --only rope
python run_refinements.py --device cuda:0 --only swiglu
python run_refinements.py --device cuda:0 --only lr
python run_refinements.py --device cuda:0 --only dropout
python run_refinements.py --device cuda:0 --only combined
```

The runner uses the official training and evaluation scripts and stores each variant in its own `runs/refine_<variant>/` directory. It checks and skips completed runs, then compares the measured validation results.

To evaluate or generate text using the selected refined checkpoint:

```bash
python evaluate.py --checkpoint runs/refine_combined/best.pt --split val
python evaluate.py --checkpoint runs/refine_combined/best.pt --split test
python sample.py --checkpoint runs/refine_combined/best.pt --prompt "Once upon a time"
```

### Combined model generated example

```text
Once upon a time there was a girl called Daisy. Every day, Emily would go outside and explore the world. One day, she decided to go to the park to tell her mom. She saw a big ball and her mommy said, "Do you want to play with me?" 

Lily followed the ball to the balloon. She got into her pocket and got to work. 

So the flower st
```

The refined model produces mostly readable sentences and simple actions. However, character names still change unexpectedly (Daisy, Emily and Lily), and the story lacks consistent logical progression. Lower perplexity does not guarantee coherent long-form generation. The ending is incomplete, consistent with the configured generation length limit.

## 5. Submission

The required deliverables are the public GitHub repository URL and the final PDF report (deadline: December 26, 2026, 23:59 KST). The repository contains the baseline implementation, refinement implementation and settings, training and evaluation commands, and measured result tables. The final report should be stored at `report/final_report.pdf` and must be identical to the PDF submitted on PLMS. The checkpoint files are kept separately in the corresponding run directories.

## References

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017.
- Xiong et al., [On Layer Normalization in the Transformer Architecture](https://proceedings.mlr.press/v119/xiong20b.html), ICML 2020.
- Su et al., [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864), 2021.
- Shazeer, [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202), 2020.

AI-assisted tools were used to help implement the baseline and model refinements, automate the experiment workflow and prepare this README. The reported metrics are from the completed training and evaluation outputs, not estimated results.

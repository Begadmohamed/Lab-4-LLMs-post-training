# Lab 4: Code Generation and Guarding

Alexandria University, CSE: NLP (Assigned: Dec 15, 2026 | Due: Dec 24, 2026)

Post-training `Qwen/Qwen2-1.5B-Instruct` for Python code generation using 4-bit Q-LoRA SFT, followed by DPO alignment across multiple `beta` values to compare coding capability against safety guarding.

## Team and Work Division

| Phase | Member | ID | Scope | Depends On |
|---|---|---|---|---|
| Phase 1 | Abanoub | 8681 | Environment setup, shared `wandb`, SFT and DPO dataset preparation | None |
| Phase 2 | Omar | 8776 | Part I: 4-bit NF4 Q-LoRA SFT on `Qwen/Qwen2-1.5B-Instruct` | Phase 1 (SFT split) |
| Phase 3 | Begad | 8584 | Part II: DPO alignment sweep (`beta` = 0.1, 0.5, 0.8, 1.0) | Phase 1 (DPO split) and Phase 2 (SFT checkpoint) |
| Phase 4 | Hazem | 8621 | Evaluation prompt suite, SFT vs. DPO comparison, `wandb` plots, final analysis | Drafts prompts early; finalizes after Phases 2 and 3 |

## Datasets and Key Settings

- Base model: `Qwen/Qwen2-1.5B-Instruct` (4-bit NF4 via `bitsandbytes`)
- Stack: `transformers`, `peft`, `trl`, `bitsandbytes`, `wandb` (Google Colab T4 16GB or Kaggle)
- SFT dataset: `flytech/python-codes-25k` (> 2,000 samples, `max_length=1024`, completion-only loss, LoRA `r=16`, `all-linear`, `bs=1`, `grad_accum=4`, `lr=2e-4`, 1 epoch, `paged_adamw_8bit`, LR scheduler)
- DPO dataset: `jondurbin/truthy-dpo-v0.1` (>= 4,000 samples, `max_prompt_length=512`, `beta` in `{0.1, 0.5, 0.8, 1.0}`, `bs=1`, `grad_accum=4`, `lr=1e-5`, 3 epochs, `gradient_checkpointing=True`, LR scheduler)

## Files

- `Lab4_Code_Generation_and_Guarding.ipynb`: shared lab notebook skeleton organized by phase.

## Shared Conventions

- Log all runs to the same `wandb` project with clear run names (e.g., `sft-qwen-r16`, `dpo-beta-0.1`).
- Save processed dataset splits and model checkpoints to shared Drive or Kaggle storage after each phase.

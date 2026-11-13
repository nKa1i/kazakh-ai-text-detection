# Design Spec: Kazakh-FEVER Verifier Fix, Gated Morphological Fusion & Multi-Backbone Retraining (Improvement 1)

**Date:** 2026-11-13  
**Status:** Approved for Implementation Planning  
**Scope:** Option A Improvement 1 (Chapter 5 Kazakh-FEVER NLI Verifier — code, Kaggle Dual-T4 training/evaluation, verified checkpoints, reports; `thesis/chapters/` and `aist2026/` remain untouched until Sub-Project 5).

---

## 1. Root Causes Diagnosed

Investigation of the prior Sub-Project 4 evaluation (`data/fever_checkpoint_eval_v2.json`), Kaggle artifacts (`kaggle_runner/output/output/`), and November 13 Kaggle run logs (`kaggle_runner/logs/kazakh-gpu-runner-nb.log`) established four root causes behind the `33.33%` test accuracy (`30.52%` Macro-F1) of `output/best_ours_morpho_verifier.pt`:

1. **Premature Training Termination & Best-Epoch Collapse (`kaggle_runner/output/output/training_history.json`):**
   - Training over `638` claim-evidence pairs (`batch_size=16`, ~`40` steps/epoch) ran only `3` epochs, decaying `lr` to `0.0` by epoch 3. Model selection saved epoch 1 (`best_epoch=1`, `dev_macro_f1=39.44`), leaving the `768+16 -> 3` linear classifier near initialization (`89/141` predictions collapsed to `NOT_ENOUGH_INFO`).
2. **Kaggle Evaluation Wrapper Bug (`kaggle_runner/logs/kazakh-gpu-runner-nb.log`):**
   - Both `kaggle_runner/logs/kazakh-gpu-runner-nb.log` runs (`2026-09-26` / `2026-11-13`) crashed inside `evaluate_nli_test_suite` (`AttributeError: 'str' object has no attribute 'device'`) when invoking raw HuggingFace transformer models directly on `(claim, evidence)` strings without `PyTorchNLIWrapper`. Furthermore, the runner embedded an older `106`-article corpus rather than the current `152`-article `data/kazakh_knowledge_corpus.jsonl`.
3. **Architecture Scale Mismatch & Heuristic Bypass (`models/morpho_nli_verifier.py`):**
   - `MorphoNLIVerifier.forward()` concatenates raw `768-D` `[CLS]` representations directly with unnormalized `16-D` morphological features (`0.0–0.4` scale) into a single `nn.Linear(hidden_dim + morpho_dim, 3)`, letting `[CLS]` magnitude drown out strong empirical morphological predictors (`fst_overlap` train mean `0.490` SUPPORTED vs `0.342` REFUTES; `case_align` `0.429` vs `0.285`; `neg_mismatch` `0.069` vs `0.351`).
   - `MorphoNLIVerifier.predict_pair()` currently delegates unconditionally to `OfflineHeuristicNLIVerifier` rather than executing neural inference when weights are loaded.
4. **Off-by-One & Incomplete Ablation Indices (`models/morpho_nli_verifier.py:140-170`):**
   - `MorphologicalAffixExtractor.ABLATION_MODES` and `get_mask_indices_for_mode()` misaligned mask indices against `extract_features()` (`dims 0..15`), notably shifting `- Evidentials & Epistemic Modals` onto `dim 4` (`num_mismatch`), omitting `dim 9` (`fst_overlap`) and `dim 11` (`lex_fst_divergence`) from `- FST Root Analysis`, masking only `dim 2` for `- Negation Alignment`, and leaving `dim 9` (`fst_overlap`) unmasked inside `Surface Token Overlap Only`.

---

## 2. Design Component 1: Corrected 16-D Morphological Ablation Mapping

Update `MorphologicalAffixExtractor.ABLATION_MODES` and `get_mask_indices_for_mode()` identically in:
- `models/morpho_nli_verifier.py`
- `hf_space/models/morpho_nli_verifier.py` (maintaining byte-identical parity)
- `scripts/train_nli_verifier.py` (`ablation_configs` inside `run_morphological_ablation_study`)
- `scripts/evaluate_fever_checkpoint.py` (`CANONICAL_ABLATION_MODES` / `CORRECTED_ABLATION_MODES` / audit block)
- `kaggle_runner/train_nli_kernel.py`

### Corrected Mask Mapping Table

| Mode Name | Corrected Indices Masked | 16-D Feature Names Zeroed |
| :--- | :--- | :--- |
| `Ours (Full Morpho Cross-Encoder)` | `[]` | None (all `0..15` active) |
| `- Negation Alignment` | `[0, 1, 2]` | `neg_c`, `neg_e`, `neg_mismatch` |
| `- Temporal / Calendar Conflicts` | `[3]` | `temporal_conflict` |
| `- Evidentials & Epistemic Modals` | `[5, 6, 7, 8]` | `evid_c`, `evid_e`, `modal_nec`, `modal_poss` |
| `- FST Root Analysis` | `[9, 11, 12, 13]` | `fst_overlap`, `lex_fst_divergence`, `subj_match`, `case_align` |
| `Surface Token Overlap Only` | `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15]` | All dims except `dim 10` (`surf_overlap`) |

In addition, `scripts/evaluate_fever_checkpoint.py` retains `- Numeric Mismatch (dim 4)` (`[4]`) and `Text-Only (Zero Morpho Features)` (`list(range(16))`) in its extended ablation report, and documents the remediation of the legacy bug inside `upstream_ablation_index_audit`. Existing stale test expectations in `tests/test_train_nli_verifier.py`, `tests/test_package_nli_kaggle_kernel.py`, and `tests/test_subproject4_fever_eval.py` will be updated to enforce the corrected mapping and guard against regression.

---

## 3. Design Component 2: Dual-Mode `MorphoNLIVerifier` (`linear` + `gated_mlp`)

Preserve `fusion_mode="linear"` as the constructor default in `MorphoNLIVerifier` (`nn.Linear(hidden_dim + morpho_dim, num_classes)`) for full backward compatibility with unit tests (`_build_deterministic_dummy_model`) and existing linear checkpoints.

Add `fusion_mode="gated_mlp"` (`text_proj_dim=128`, `morpho_proj_dim=64` defaults):
- **Semantic Stream:** `text_norm = LayerNorm(hidden_dim)` -> `text_proj = Linear(hidden_dim, text_proj_dim)` -> `GELU` -> `Dropout(dropout_prob)` -> `text_post_norm = LayerNorm(text_proj_dim)` -> `h_proj`.
- **Morphological Stream (Ablation-Safe Normalization):**
  - `morpho_fc1 = Linear(morpho_dim, morpho_proj_dim)` -> `LayerNorm(morpho_proj_dim)` -> `GELU` -> `Dropout(dropout_prob)` -> `Linear(morpho_proj_dim, morpho_proj_dim)` -> `LayerNorm(morpho_proj_dim)` -> `GELU` -> `m_proj`.
  - Applying `LayerNorm` *after* the first linear projection rather than directly across the raw `16-D` vector ensures that zeroing masked feature `i` during ablation removes only column `i`'s linear contribution without distorting the mean/variance normalization of the remaining `15` unmasked features.
- **Gated Fusion & Classification Head:**
  - `gate = torch.sigmoid(gate_proj(torch.cat([h_proj, m_proj], dim=-1)))` (`gate_proj: Linear(text_proj_dim + morpho_proj_dim, morpho_proj_dim)`)
  - `fused = torch.cat([h_proj, gate * m_proj], dim=-1)`
  - `logits = self.classifier(self.dropout(fused))` where `self.classifier = nn.Linear(text_proj_dim + morpho_proj_dim, num_classes)`.

### Checkpoint Serialization, Cached `[CLS]` Evaluation & Neural `predict_pair()`
- Checkpoints (`.pt`) are saved strictly as pure `Tensor` `state_dict`s (`torch.load(..., weights_only=True)` compatible), paired with a `<checkpoint>.meta.json` sidecar containing `backbone_name`, `fusion_mode`, `hidden_dim`, `morpho_dim`, `text_proj_dim`, `morpho_proj_dim`, `best_epoch`, `best_dev_macro_f1`, `seed`, and `git_commit`.
- `load_morpho_verifier_checkpoint()` in `scripts/evaluate_fever_checkpoint.py` auto-detects `fusion_mode="gated_mlp"` vs `"linear"` from `state_dict` keys (`"gate_proj.weight" in ckpt_keys`) and `.meta.json`, constructs the matching `MorphoNLIVerifier`, performs strict key + shape verification, and computes ablation modes by reusing cached `h_cls` embeddings via `model.forward(h_cls=h_cls, morpho_features=morpho_tensor)` with `< 1e-6` drift vs full `forward()`.
- `MorphoNLIVerifier` tracks `_weights_loaded: bool` (set `True` when `load_morpho_verifier_checkpoint` succeeds or after PyTorch training) and optional `tokenizer`: when `_weights_loaded` and `encoder` and `tokenizer` are present, `predict_pair()` executes real PyTorch neural inference (matching `PyTorchNLIWrapper`) rather than bypassing to `OfflineHeuristicNLIVerifier`.

---

## 4. Design Component 3: Kaggle Dual-T4 Training, Benchmark Matrix & Honest Telemetry

### Clean Embedded Dataset Verification
Re-package `kaggle_runner/train_nli_kernel.py` via `scripts/package_nli_kaggle_kernel.py` directly from:
- `data/kazakh_fever_train.jsonl` (`638` rows: `SUPPORTED=274, REFUTES=154, NOT_ENOUGH_INFO=210`)
- `data/kazakh_fever_dev.jsonl` (`135` rows: `SUPPORTED=58, REFUTES=33, NOT_ENOUGH_INFO=44`)
- `data/kazakh_fever_test.jsonl` (`141` rows: `SUPPORTED=61, REFUTES=33, NOT_ENOUGH_INFO=47`)
- `data/kazakh_knowledge_corpus.jsonl` (`152` articles; `empty_ev=0`, `missing_art=0`)

### Benchmark Matrix (`seed=42`, `max_length=256`, `batch_size=16`)
Evaluate 7 real configurations on Kaggle Dual-T4 GPU (`dauletanekesh/kazakh-gpu-runner-nb`, `enable_internet: true`):
1. `mBERT-base` (`bert-base-multilingual-cased`, 12 epochs, FP16 AMP)
2. `XLM-RoBERTa-base` (`xlm-roberta-base`, 12 epochs, FP16 AMP)
3. `KazRoBERTa` (`kz-transformers/kaz-roberta-conversational`, 12 epochs, FP16 AMP)
4. `KazRoBERTa + Gated Morpho` (`kz-transformers/kaz-roberta-conversational`, `fusion_mode="gated_mlp"`, 12 epochs, FP16 AMP) — directly measures morphological gain on the Kazakh encoder
5. `mDeBERTa-v3-base-xnli (Zero-shot)` (`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, no Kazakh fine-tuning; label logits remapped explicitly using `model.config.label2id` `{entailment->SUPPORTED, contradiction->REFUTES, neutral->NOT_ENOUGH_INFO}`)
6. `mDeBERTa-v3-base-xnli (Fine-tuned)` (`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, 12 epochs, FP32 precision for DeBERTa-v3 stability on T4)
7. `Ours (mDeBERTa-v3-xnli + Gated Morpho)` (`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, `fusion_mode="gated_mlp"`, 12 epochs, FP32 precision)

### Optimization & Model Selection Protocol
- `epochs=12`, `lr_encoder=1.5e-5`, `lr_head=3e-4`, `weight_decay=0.01`, linear warmup (`15%` of total steps) + cosine LR schedule, gradient norm clipping (`1.0`), `label_smoothing=0.05`, and inverse class weights from `compute_class_weights(train_pairs)`.
- Select best checkpoint per fine-tuned model maximizing `dev_macro_f1` (tie-breaking on minimum `dev_loss`) restricted to `epoch >= 3` (falling back to all epochs only if `epochs < 3`).
- Every trained/evaluated PyTorch model is wrapped with `PyTorchNLIWrapper` (with optional `xnli_label_remap` for zero-shot XNLI) before `evaluate_nli_test_suite`, eliminating the `AttributeError: 'str' object has no attribute 'device'` failure.
- Persist:
  - `output/best_ours_morpho_verifier.pt` + `output/best_ours_morpho_verifier.meta.json` (the flagship best `Ours` checkpoint)
  - `output/kaz_roberta_morpho_verifier.pt` + `output/kaz_roberta_morpho_verifier.meta.json` (Kazakh backbone morpho checkpoint for side-by-side local CPU ablation verification)
  - `output/training_history.json` (real per-epoch telemetry for all fine-tuned runs)
  - `data/kaggle_nli_benchmark_v2_results.json` and `output/ablation_results.json`

### Local Verification & Dry-Run Integrity
- Pull Kaggle kernel outputs and verify both morpho checkpoints locally on CPU via `scripts/evaluate_fever_checkpoint.py`, updating `data/fever_checkpoint_eval_v2.json` and `docs/reports/2026-11-13-fever-checkpoint-eval-v2-report.md` (no `thesis/chapters/` edits).
- Clean up `--dry_run` in `scripts/train_nli_verifier.py` so dry-run mode clearly tags outputs as `"mode": "dry_run_scikit_or_heuristic"` and never writes synthetic `0.45/(ep+1)` loss curves as if they were PyTorch GPU history.
- Verify `hf_space/models/morpho_nli_verifier.py` byte parity and run the complete pytest/unittest test suite with zero failures and zero emojis in new/modified files.

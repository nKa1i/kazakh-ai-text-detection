# Kazakh-FEVER Verifier Fix, Gated Morphological Fusion & Multi-Backbone Retraining Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix the 16-D morphological ablation mask bug and Kaggle evaluation crash, add normalized/gated `gated_mlp` morphological fusion to `MorphoNLIVerifier`, retrain a 7-system Kazakh-FEVER NLI benchmark matrix on Kaggle Dual-T4 GPU (`seed=42`, `epochs=12`), pull checkpoints locally, verify on CPU with `< 1e-6` cached-`[CLS]` parity, and publish updated v2 evaluation reports.

**Architecture:** `MorphoNLIVerifier` retains `fusion_mode="linear"` as default for legacy/unit-test compatibility and adds `fusion_mode="gated_mlp"` (`LayerNorm` after first morphological linear layer so masking any dimension `i` to `0.0` does not shift active dimensions, followed by a learned sigmoid gate blending `128-D` semantic `[CLS]` and `64-D` morphological streams). Checkpoints remain pure `Tensor` `state_dict`s (`weights_only=True` safe) paired with `<ckpt>.meta.json` sidecars, while `kaggle_runner/train_nli_kernel.py` wraps all models in `PyTorchNLIWrapper` (including explicit XNLI label remapping for zero-shot `mDeBERTa-v3-base-xnli`) and runs FP32 on DeBERTa-v3 / FP16 AMP on BERT/RoBERTa.

**Tech Stack:** Python 3.12 (`C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe`), PyTorch, HuggingFace `transformers` (`bert-base-multilingual-cased`, `xlm-roberta-base`, `kz-transformers/kaz-roberta-conversational`, `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`), `kaggle` CLI (`dauletanekesh/kazakh-gpu-runner-nb`), `pytest`.

**Spec Reference:** `docs/superpowers/specs/2026-11-13-fever-verifier-improvement-design.md`

**Strict Constraints:**
- Never edit `thesis/chapters/` or `aist2026/` (deferred to Sub-Project 5).
- Keep `models/morpho_nli_verifier.py` and `hf_space/models/morpho_nli_verifier.py` byte-identical.
- Zero decorative emojis in code, logs, JSON artifacts, or Markdown reports.
- Never fabricate metrics; `--dry_run` must explicitly label outputs as dry-run / heuristic rather than GPU telemetry.

---

## File Map

| File | Role |
|---|---|
| `models/morpho_nli_verifier.py` | Fix `ABLATION_MODES` / `get_mask_indices_for_mode`, add `fusion_mode="gated_mlp"`, `classify_from_cached_cls`, `export_arch_config`, `_weights_loaded` + neural `predict_pair` |
| `hf_space/models/morpho_nli_verifier.py` | Byte-identical mirror of `models/morpho_nli_verifier.py` |
| `scripts/train_nli_verifier.py` | Pull ablation indices dynamically from `MorphologicalAffixExtractor.ABLATION_MODES`, add `xnli_label_remap` in `PyTorchNLIWrapper`, label `--dry_run` outputs cleanly |
| `scripts/evaluate_fever_checkpoint.py` | Auto-detect `linear` vs `gated_mlp` from `.pt` + `.meta.json` (and `"auto"` backbone resolution), invoke `model.forward(h_cls=..., morpho_features=...)` inside `_run_ablation_suite`, sync remediated `ABLATION_MODES` audit |
| `kaggle_runner/train_nli_kernel.py` | Sync fixed `MorphoNLIVerifier`/`ABLATION_MODES`, add `gated_mlp` + XNLI remap + FP32 DeBERTa-v3 handling + `PyTorchNLIWrapper` wrapping + 7-system 12-epoch benchmark + dual morpho `.pt` + `.meta.json` exports |
| `scripts/package_nli_kaggle_kernel.py` | Embed latest `train/dev/test` (`638/135/141`) and full `152`-article corpus cleanly |
| `tests/test_morpho_nli_verifier.py` | Regression tests for corrected mask indices, `gated_mlp` shapes, `< 1e-6` cached-`[CLS]` equivalence, ablation responsiveness, neural `predict_pair` |
| `tests/test_train_nli_verifier.py` | Update stale `[4,5,6,7]` / `[8,12,13]` expectations to `[5,6,7,8]` / `[9,11,12,13]` and add `xnli_label_remap` + dry-run tag tests |
| `tests/test_package_nli_kaggle_kernel.py` | Update stale `[4,5,6,7]` test and add kernel wrapper/XNLI/`gated_mlp` parity tests |
| `tests/test_subproject4_fever_eval.py` | Add `gated_mlp` + `.meta.json` auto-load + cached-`h_cls` `< 1e-6` parity test and remediated `CANONICAL_ABLATION_MODES` alignment test |
| `output/*`, `data/*`, `docs/reports/*` | Kaggle v3 outputs synced into `output/best_ours_morpho_verifier.pt` (+ `.meta.json`), `output/kaz_roberta_morpho_verifier.pt` (+ `.meta.json`), `output/training_history.json`, `data/kaggle_nli_benchmark_v2_results.json`, `data/fever_checkpoint_eval_v2.json`, and updated Markdown reports |

---

### Task 1: Fix `ABLATION_MODES`, Add `gated_mlp` Fusion & Neural `predict_pair` in `MorphoNLIVerifier` + Byte Parity in `hf_space/`

**Files:**
- Modify: `models/morpho_nli_verifier.py`
- Modify (byte-identical): `hf_space/models/morpho_nli_verifier.py`
- Modify: `tests/test_morpho_nli_verifier.py`

- [ ] **Step 1: Write failing unit tests in `tests/test_morpho_nli_verifier.py`**

Add tests covering:
1. `test_corrected_ablation_mode_indices`: verifies `MorphologicalAffixExtractor.ABLATION_MODES` and `get_mask_indices_for_mode` map:
   - `"- Negation Alignment"` -> `[0, 1, 2]`
   - `"- Temporal / Calendar Conflicts"` -> `[3]`
   - `"- Evidentials & Epistemic Modals"` -> `[5, 6, 7, 8]` (dim `4` `num_mismatch` remains UNMASKED!)
   - `"- FST Root Analysis"` -> `[9, 11, 12, 13]` (dim `8` `modal_poss` remains UNMASKED!)
   - `"Surface Token Overlap Only"` -> `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15]` (only `dim 10` remains active)
2. `test_gated_mlp_fusion_forward_and_cached_cls_parity`: instantiates `MorphoNLIVerifier(hidden_dim=16, morpho_dim=16, num_classes=3, dropout_prob=0.0, fusion_mode="gated_mlp", text_proj_dim=32, morpho_proj_dim=24)` in `eval()` mode; verifies `forward(h_cls=..., morpho_features=...)` matches `classify_from_cached_cls(h_cls, morpho_features)` to `< 1e-6`, outputs `(B, 3)` logits, and masking dim `9` alters logits ONLY cleanly without crashing.
3. `test_predict_pair_neural_vs_heuristic_fallback`: verifies untrained `MorphoNLIVerifier` falls back (`inference_mode="heuristic"`), while a `MorphoNLIVerifier` with `_weights_loaded = True`, mock encoder, and mock tokenizer returns neural logits/probabilities (`inference_mode="neural"`) and respects `mask_indices` / `ablation_mode`.

- [ ] **Step 2: Run test to verify failure**

Run:
```powershell
C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_morpho_nli_verifier.py -v
```
Expected: FAIL on new tests (`ABLATION_MODES` returns old indices; `fusion_mode` / `gated_mlp` unexpected keyword).

- [ ] **Step 3: Implement fixes in `models/morpho_nli_verifier.py` and mirror identically to `hf_space/models/morpho_nli_verifier.py`**

Key implementation details in `models/morpho_nli_verifier.py`:
- Fix `ABLATION_MODES` (`lines 140-149`) and `get_mask_indices_for_mode()` (`lines 152-170`) to `[0, 1, 2]`, `[3]`, `[5, 6, 7, 8]`, `[9, 11, 12, 13]`, `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15]`.
- Update `MorphoNLIVerifier.__init__`:
  - Add optional args `fusion_mode: str = "linear"`, `text_proj_dim: int = 128`, `morpho_proj_dim: int = 64`, `tokenizer: Optional[Any] = None`.
  - Track `self.fusion_mode = fusion_mode`, `self.text_proj_dim = int(text_proj_dim)`, `self.morpho_proj_dim = int(morpho_proj_dim)`, `self.tokenizer = tokenizer`, `self._weights_loaded = False`.
  - For `fusion_mode == "linear"` (default): keep `self.dropout = nn.Dropout(dropout_prob)` and `self.classifier = nn.Linear(self.hidden_dim + self.morpho_dim, self.num_classes)`.
  - For `fusion_mode == "gated_mlp"`:
    - `self.dropout = nn.Dropout(dropout_prob)`
    - `self.text_norm = nn.LayerNorm(self.hidden_dim)`
    - `self.text_proj = nn.Linear(self.hidden_dim, self.text_proj_dim)`
    - `self.text_post_norm = nn.LayerNorm(self.text_proj_dim)`
    - `self.morpho_fc1 = nn.Linear(self.morpho_dim, self.morpho_proj_dim)`
    - `self.morpho_norm1 = nn.LayerNorm(self.morpho_proj_dim)`
    - `self.morpho_fc2 = nn.Linear(self.morpho_proj_dim, self.morpho_proj_dim)`
    - `self.morpho_norm2 = nn.LayerNorm(self.morpho_proj_dim)`
    - `self.gate_proj = nn.Linear(self.text_proj_dim + self.morpho_proj_dim, self.morpho_proj_dim)`
    - `self.classifier = nn.Linear(self.text_proj_dim + self.morpho_proj_dim, self.num_classes)`
  - Raise `ValueError` for unknown `fusion_mode`.
- Add `classify_from_cached_cls(self, h_cls, morpho_features)`:
  - In `"linear"` mode: `fused = torch.cat([h_cls, morpho_features], dim=-1); return self.classifier(self.dropout(fused))`
  - In `"gated_mlp"` mode:
    - `h_proj = self.text_post_norm(self.dropout(F.gelu(self.text_proj(self.text_norm(h_cls)))))`
    - `m_hid = F.gelu(self.morpho_norm1(self.morpho_fc1(morpho_features)))`
    - `m_hid = self.dropout(m_hid)`
    - `m_proj = F.gelu(self.morpho_norm2(self.morpho_fc2(m_hid)))`
    - `gate = torch.sigmoid(self.gate_proj(torch.cat([h_proj, m_proj], dim=-1)))`
    - `fused = torch.cat([h_proj, gate * m_proj], dim=-1)`
    - `return self.classifier(self.dropout(fused))`
- In `forward(...)`: resolve `h_cls` (via `self.encoder` if `h_cls is None`), default `morpho_features` to zeros if None, and delegate to `self.classify_from_cached_cls(h_cls, morpho_features)`.
- Add `export_arch_config(self) -> Dict[str, Any]` returning architecture fields (`model_class`, `backbone_name`, `fusion_mode`, `hidden_dim`, `morpho_dim`, `num_classes`, `text_proj_dim`, `morpho_proj_dim`).
- Update `predict_pair(...)`: if `HAS_TORCH and self._weights_loaded and self.encoder is not None and self.tokenizer is not None`, tokenize `(claim, evidence)`, move tensors to model parameter device, compute `morpho_features` via `self.extractor.extract_features(claim, evidence, mask_indices=mask_indices, ablation_mode=ablation_mode)`, run `forward(...)`, apply softmax, and return `{"label": ..., "confidence": ..., "probabilities": ..., "features": ..., "inference_mode": "neural"}`. Otherwise keep `OfflineHeuristicNLIVerifier` fallback (`"inference_mode": "heuristic"` merged cleanly).
- Copy `models/morpho_nli_verifier.py` verbatim to `hf_space/models/morpho_nli_verifier.py` so both files stay byte-identical.

- [ ] **Step 4: Run tests to verify pass + parity**

Run:
```powershell
C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_morpho_nli_verifier.py tests/test_hf_space_bundle.py -v
```
Expected: All pass.

- [ ] **Step 5: Commit**

```powershell
git add models/morpho_nli_verifier.py hf_space/models/morpho_nli_verifier.py tests/test_morpho_nli_verifier.py
git commit -m "fix(nli): correct 16-D ablation mask indices, add gated_mlp fusion and neural predict_pair"
```

---

### Task 2: Update `scripts/train_nli_verifier.py`, `scripts/evaluate_fever_checkpoint.py`, and Associated Tests

**Files:**
- Modify: `scripts/train_nli_verifier.py`
- Modify: `scripts/evaluate_fever_checkpoint.py`
- Modify: `tests/test_train_nli_verifier.py`
- Modify: `tests/test_subproject4_fever_eval.py`

- [ ] **Step 1: Update/add failing tests in `tests/test_train_nli_verifier.py` and `tests/test_subproject4_fever_eval.py`**

- In `tests/test_train_nli_verifier.py` (`lines 725-739`): update expectations for `- Evidentials & Epistemic Modals` (`[5, 6, 7, 8]`, checking dim `4` unmasked if numerical cue present), `- FST Root Analysis` (`[9, 11, 12, 13]`, checking dim `8` unmasked when modal cue present), and `Surface Token Overlap Only` (`[0..9, 11..13]`, checking `dim 9 == 0.0` while `dim 10 > 0.0`).
- Also add tests in `tests/test_train_nli_verifier.py` for `PyTorchNLIWrapper` with `xnli_label_remap` (`{0: 0, 1: 2, 2: 1}` mapping HF `entailment/neutral/contradiction` to `SUPPORTED/REFUTES/NOT_ENOUGH_INFO`) and verifying `--dry_run` writes `"dry_run": True` / `"mode": "dry_run_scikit_or_heuristic"` cleanly.
- In `tests/test_subproject4_fever_eval.py`: update canonical assertion to align with the fixed `ABLATION_MODES` and add `test_evaluate_gated_mlp_checkpoint_with_meta_sidecar_and_cached_parity(tmp_path)`: builds a deterministic `MorphoNLIVerifier(..., fusion_mode="gated_mlp", text_proj_dim=20, morpho_proj_dim=12)`, saves pure Tensor `state_dict` to `.pt` + sibling `.meta.json`, calls `evaluate_fever_checkpoint(...)` with `model_override` / auto-constructed loader path, verifies auto-detection of `gated_mlp`, `< 1e-6` cached-`h_cls` parity across all canonical & corrected modes, and `checkpoint_verification["fusion_mode"] == "gated_mlp"`.

- [ ] **Step 2: Run targeted tests to confirm failure**

Run:
```powershell
C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_train_nli_verifier.py tests/test_subproject4_fever_eval.py -v
```
Expected: FAIL on updated ablation index checks and `gated_mlp` checkpoint evaluation test.

- [ ] **Step 3: Implement updates in `scripts/train_nli_verifier.py` and `scripts/evaluate_fever_checkpoint.py`**

In `scripts/train_nli_verifier.py`:
- In `PyTorchNLIWrapper.__init__` / `predict_pair`: accept optional `xnli_label_remap: Optional[Dict[int, int]] = None`; if provided and `pred_id in self.xnli_label_remap`, remap raw class id before looking up `ID_TO_LABEL`.
- In `run_morphological_ablation_study`: derive `ablation_configs` directly from `MorphologicalAffixExtractor.ABLATION_MODES` canonical keys (`["Ours (Full Morpho Cross-Encoder)", "- Negation Alignment", "- Temporal / Calendar Conflicts", "- Evidentials & Epistemic Modals", "- FST Root Analysis", "Surface Token Overlap Only"]`) so indices cannot drift from `models/morpho_nli_verifier.py`.
- In `main()`:
  - When `args.dry_run` is True, keep existing CLI contract (`models` key inside `--output_json`, `table2`, ablation outputs) while tagging `"dry_run": True`, `"mode": "dry_run_scikit_baseline"` in `--output_json` and `"dry_run": True` entries inside `history_records` instead of unlabeled synthetic loss metrics.

In `scripts/evaluate_fever_checkpoint.py`:
- Add sibling `.meta.json` resolver helper `_load_checkpoint_sidecar_meta(checkpoint_path)` checking `<ckpt>.meta.json` (and `<stem>.meta.json`).
- Update `DEFAULT_BACKBONE_NAME` compatibility: if `backbone_name in (None, "", "auto")`, read `backbone_name` from `.meta.json` (defaulting back to `"kz-transformers/kaz-roberta-conversational"`).
- Update `load_morpho_verifier_checkpoint(model, checkpoint_path)`:
  - Infer `fusion_mode` (`"gated_mlp"` if `"gate_proj.weight"` in `ckpt_keys` else `"linear"`) and validate match against `model`.
  - After strict `load_state_dict(..., strict=True)`, set `model._weights_loaded = True` and include `"fusion_mode"`, `"meta_sidecar"` in the returned dict.
- In `evaluate_fever_checkpoint`:
  - When `model_override is None` and `checkpoint_path` is provided, inspect `.pt` header/keys on CPU (`weights_only=True`) + `.meta.json` FIRST to determine `backbone_name`, `fusion_mode`, `text_proj_dim`, `morpho_proj_dim` (`ckpt["text_proj.weight"].shape[0]`, `ckpt["morpho_fc1.weight"].shape[0]`), initialize `MorphoNLIVerifier(..., fusion_mode=..., text_proj_dim=..., morpho_proj_dim=...)` cleanly with `AutoModel.from_config(cfg)`, then call `load_morpho_verifier_checkpoint(model, checkpoint_path)`.
- In `_run_ablation_suite(...)`: accept optional `model: Optional[Any] = None`; when `model is not None`, compute `logits = model.forward(h_cls=h_cls_dev, morpho_features=masked_morpho.to(clf_device)).detach().cpu()`; otherwise retain legacy `classifier(torch.cat(...))` fallback. Pass `model=model` from `evaluate_fever_checkpoint`.
- In `UPSTREAM_ABLATION_INDEX_AUDIT` / `render_fever_checkpoint_markdown`: keep required structural fields (`source_file`, `source_lines`, `feature_schema`, `discrepancies`) while recording `"remediated": True` (`2026-11-13`) and clarifying historical bug remediation in markdown section heading/note.

- [ ] **Step 4: Run targeted tests**

Run:
```powershell
C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_morpho_nli_verifier.py tests/test_train_nli_verifier.py tests/test_subproject4_fever_eval.py -v
```
Expected: All pass.

- [ ] **Step 5: Commit**

```powershell
git add scripts/train_nli_verifier.py scripts/evaluate_fever_checkpoint.py tests/test_train_nli_verifier.py tests/test_subproject4_fever_eval.py
git commit -m "fix(eval): support gated_mlp auto-load, XNLI remap, and corrected ablation suite parity"
```

---

### Task 3: Upgrade `kaggle_runner/train_nli_kernel.py`, Sync Tests & Package Fresh Kaggle Datasets

**Files:**
- Modify: `kaggle_runner/train_nli_kernel.py`
- Modify: `tests/test_package_nli_kaggle_kernel.py`

- [ ] **Step 1: Update/add failing tests in `tests/test_package_nli_kaggle_kernel.py`**

- Update line `490` test assertion from `[4, 5, 6, 7]` to `[5, 6, 7, 8]` and check `- FST Root Analysis` -> `[9, 11, 12, 13]` and `Surface Token Overlap Only` masks `dim 9`.
- Add test validating `kaggle_runner.train_nli_kernel` has:
  1. `MorphoNLIVerifier(..., fusion_mode="gated_mlp")` matching `models/morpho_nli_verifier.py`.
  2. `PyTorchNLIWrapper` wrapping AND `xnli_label_remap` helper (`{entailment -> 0, contradiction -> 1, neutral -> 2}` regardless of upstream XNLI ID ordering).
  3. Zero bare HF model calls inside `evaluate_nli_test_suite` / mock GPU pipeline test ensuring `'str' object has no attribute 'device'` cannot happen.

- [ ] **Step 2: Run test to verify failure**

Run:
```powershell
C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_package_nli_kaggle_kernel.py -v
```
Expected: FAIL on new XNLI / `gated_mlp` / corrected ablation tests.

- [ ] **Step 3: Implement self-contained kernel upgrade in `kaggle_runner/train_nli_kernel.py`**

Include cleanly in `kaggle_runner/train_nli_kernel.py`:
- Sync fixed `MorphologicalAffixExtractor.ABLATION_MODES`, `get_mask_indices_for_mode()`, and dual-mode `MorphoNLIVerifier` (`fusion_mode="linear" | "gated_mlp"`, `classify_from_cached_cls`, `export_arch_config`).
- Sync `PyTorchNLIWrapper` with `xnli_label_remap` support + `_build_xnli_label_remap(config_label2id)` helper mapping `"entailment" -> 0`, `"contradiction" -> 1`, `"neutral" -> 2` case-insensitively.
- Deterministic seed setup (`seed=42`) across `random`, `numpy`, `torch`, `torch.cuda.manual_seed_all`.
- Training & benchmark loop in `run_kernel_pipeline`:
  - Defaults: `epochs=12`, `batch_size=16`, `lr=1.5e-5`, `head_lr=3e-4`, `warmup_ratio=0.15`, `max_length=256`, `label_smoothing=0.05`, `max_grad_norm=1.0`, `min_best_epoch=3` (for `epochs >= 3`).
  - Helper `_train_single_model(...)`:
    - Builds optimizer with differential LRs (`lr_encoder=lr`, `lr_head=head_lr`), linear warmup + cosine LR decay (`get_cosine_schedule_with_warmup`).
    - Selects `use_amp = (device.type == "cuda") and ("deberta" not in backbone.lower())` (DeBERTa-v3 uses FP32 for T4 numerical stability; BERT/RoBERTa use `torch.amp.autocast('cuda')` + `GradScaler`).
    - Evaluates `dev_pairs` each epoch with inverse `class_weights`, tracks best state dict by `dev_macro_f1` (tie-break lowest `dev_loss`) restricted to `epoch >= min(min_best_epoch, epochs)`.
    - Restores best weights, wraps model cleanly with `PyTorchNLIWrapper(..., is_morpho=..., max_length=256)`.
  - Runs 7-system benchmark matrix when `not dry_run`:
    1. `mBERT-base` (`bert-base-multilingual-cased`, fine-tuned)
    2. `XLM-RoBERTa-base` (`xlm-roberta-base`, fine-tuned)
    3. `KazRoBERTa` (`kz-transformers/kaz-roberta-conversational`, fine-tuned)
    4. `KazRoBERTa + Gated Morpho` (`kz-transformers/kaz-roberta-conversational`, `fusion_mode="gated_mlp"`; saves `output/kaz_roberta_morpho_verifier.pt` + `.meta.json`)
    5. `mDeBERTa-v3-base-xnli (Zero-shot)` (`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` loaded via `AutoModelForSequenceClassification` and wrapped with `xnli_label_remap`)
    6. `mDeBERTa-v3-base-xnli (Fine-tuned)` (`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, fine-tuned FP32)
    7. `Ours (mDeBERTa-v3-xnli + Gated Morpho)` (`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, `fusion_mode="gated_mlp"`, fine-tuned FP32; saves `output/best_ours_morpho_verifier.pt` + `.meta.json`)
  - Also wraps `Ours (Hybrid + Morpho)` key alias or evaluates BOTH `Ours (mDeBERTa-v3-xnli + Gated Morpho)` and `KazRoBERTa + Gated Morpho` cleanly with GPU cached-`[CLS]` 16-D ablation sweeps (`ablation_results.json`, `kaz_roberta_ablation_results.json`), writing `output/verification_benchmark_results.json`, `output/training_history.json`, and `output/table2_verification_main_results.tex` + `output/table_ablation_results.tex`.
  - Saves lightweight backbone config + fast tokenizer (`use_fast=True`) under `output/ours_backbone_config/` and `output/kaz_backbone_config/` (`tokenizer.json`, `config.json`) so local Windows CPU verification via `scripts/evaluate_fever_checkpoint.py` works offline without requiring `sentencepiece` (`sentencepiece` is currently absent in local Python 3.12; install locally only if fast `tokenizer.json` fallback is unavailable).
  - Preserves `--dry_run` fast simulation path untouched for offline CI (`tests/test_package_nli_kaggle_kernel.py`).
- Package fresh `train/dev/test/corpus` data into `kaggle_runner/train_nli_kernel.py`:
  ```powershell
  C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe scripts/package_nli_kaggle_kernel.py --dry_run
  ```
  Wait: remember `scripts/package_nli_kaggle_kernel.py` ONLY updates `EMBEDDED_*_B64` when `dry_run=False`! Without `--push` and without `--dry_run`, it embeds the compressed fresh JSONLs cleanly WITHOUT pushing yet! Run without `--dry_run` and without `--push`:
  ```powershell
  C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe scripts/package_nli_kaggle_kernel.py
  ```

- [ ] **Step 4: Run tests to verify packaging + kernel tests pass**

Run:
```powershell
C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_package_nli_kaggle_kernel.py tests/test_morpho_nli_verifier.py tests/test_train_nli_verifier.py tests/test_subproject4_fever_eval.py tests/test_hf_space_bundle.py -v
```
And verify `kaggle_runner/train_nli_kernel.py --dry_run` runs cleanly in a temp dir.

- [ ] **Step 5: Commit**

```powershell
git add kaggle_runner/train_nli_kernel.py tests/test_package_nli_kaggle_kernel.py
git commit -m "feat(kaggle): upgrade NLI training kernel with 7-system benchmark, gated_mlp fusion, FP32 DeBERTa-v3 and fresh embedded data"
```

---

### Task 4: Execute on Kaggle Dual-T4 GPU, Pull Checkpoints, Verify on CPU & Publish Reports

**Files:**
- Modify / Create: `kaggle_runner/kernel-metadata.json` (ensure `code_file: train_nli_kernel.py`, `gpu_t4_x2`, `enable_internet: true`), `kaggle_runner/output_v3/*`, `output/best_ours_morpho_verifier.pt`, `output/best_ours_morpho_verifier.meta.json`, `output/kaz_roberta_morpho_verifier.pt`, `output/kaz_roberta_morpho_verifier.meta.json`, `output/training_history.json`, `output/ablation_results.json`, `data/kaggle_nli_benchmark_v2_results.json`, `data/fever_checkpoint_eval_v2.json`, `docs/reports/2026-11-13-fever-checkpoint-eval-v2-report.md`, `docs/reports/2026-11-13-kazakh-fever-retraining-report.md`

- [ ] **Step 1: Verify local tests pass cleanly before push, then push kernel to Kaggle Dual-T4 GPU**

```powershell
$env:PYTHONUTF8="1"
kaggle kernels push -p kaggle_runner
```
Check immediate push confirmation (`kaggle kernels status dauletanekesh/kazakh-gpu-runner-nb`), then schedule non-busy polling using `schedule` until status is `COMPLETE` (or inspect error logs immediately if `ERROR`).

- [ ] **Step 2: Pull Kaggle outputs to `kaggle_runner/output_v3/` and inspect log + JSON results**

```powershell
$env:PYTHONUTF8="1"
New-Item -ItemType Directory -Force kaggle_runner\output_v3
kaggle kernels output dauletanekesh/kazakh-gpu-runner-nb -p kaggle_runner\output_v3
```
Inspect `kaggle_runner\output_v3\kazakh-gpu-runner-nb.log`, `verification_benchmark_results.json`, `training_history.json`, `ablation_results.json`, `kaz_roberta_ablation_results.json`. Confirm zero crashes, converged training curves, non-collapsed confusion matrices, and valid pure-Tensor `.pt` checkpoints + `.meta.json` sidecars.

- [ ] **Step 3: Sync verified checkpoints/telemetry and run local CPU verification via `scripts/evaluate_fever_checkpoint.py`**

Copy:
- `best_ours_morpho_verifier.pt` & `.meta.json` -> `output/`
- `kaz_roberta_morpho_verifier.pt` & `.meta.json` -> `output/`
- `training_history.json` & `ablation_results.json` -> `output/`
- `verification_benchmark_results.json` -> `data/kaggle_nli_benchmark_v2_results.json`

Note on local CPU verification (`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`): local HF cache currently has only `kaz-roberta-conversational` and `sentencepiece` is not installed locally. Point `scripts/evaluate_fever_checkpoint.py --backbone` (or `.meta.json` `local_config_dir`) at the lightweight `output/ours_backbone_config/` (and `output/kaz_backbone_config/`) exported by Kaggle (if `AutoTokenizer` still requests `sentencepiece`, install `sentencepiece` in Python 3.12 first).

Run `scripts/evaluate_fever_checkpoint.py`:
- On `output/best_ours_morpho_verifier.pt` -> `data/fever_checkpoint_eval_v2.json` & `docs/reports/2026-11-13-fever-checkpoint-eval-v2-report.md`
- On `output/kaz_roberta_morpho_verifier.pt` -> `data/fever_kaz_roberta_morpho_eval_v2.json`
Write concise consolidated benchmark report `docs/reports/2026-11-13-kazakh-fever-retraining-report.md` (zero decorative emojis, zero edits to `thesis/chapters/` or `aist2026/`).

- [ ] **Step 4: Run complete repository test suite & final checks**

```powershell
C:\Users\Roza\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_morpho_nli_verifier.py tests/test_train_nli_verifier.py tests/test_package_nli_kaggle_kernel.py tests/test_subproject4_fever_eval.py tests/test_hf_space_bundle.py -v
```
And verify `git diff --name-only` touches zero files in `thesis/chapters/` or `aist2026/`, `models/morpho_nli_verifier.py` == `hf_space/models/morpho_nli_verifier.py`, and commit verified results cleanly (updating Option A todo checklist item 1 as `[x]`).

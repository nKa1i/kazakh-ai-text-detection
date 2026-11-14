"""
Kazakh Document Detector Facade.

Orchestrates multi-paragraph sliding window segmentation, batched dual-stream
morphological and semantic inference with defensive micro-batching, and
Top-K worst-chunk risk score aggregation.
"""

import json
import math
import os
import sys
import zlib
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    from src.models.kazakh_tokenizer import DeterministicKazakhTokenizer
except ImportError:
    try:
        from models.kazakh_tokenizer import DeterministicKazakhTokenizer
    except ImportError:
        try:
            from kazakh_tokenizer import DeterministicKazakhTokenizer
        except ImportError:
            DeterministicKazakhTokenizer = None

try:
    from models.stylometric_features import STYLOMETRIC_FEATURE_DIM, extract_stylometric_matrix
except ImportError:
    try:
        from stylometric_features import STYLOMETRIC_FEATURE_DIM, extract_stylometric_matrix
    except ImportError:
        STYLOMETRIC_FEATURE_DIM = 24
        extract_stylometric_matrix = None

try:
    import onnxruntime as ort
    HAS_ORT = True
except ImportError:
    ort = None
    HAS_ORT = False

try:
    from models.heuristic_detector import OfflineHeuristicDetector
except ImportError:
    try:
        from heuristic_detector import OfflineHeuristicDetector
    except ImportError:
        OfflineHeuristicDetector = None

try:
    from models.generator_profiler import MultiModelGeneratorProfiler
except ImportError:
    try:
        from generator_profiler import MultiModelGeneratorProfiler
    except ImportError:
        MultiModelGeneratorProfiler = None

try:
    from api.morpheme_tokenizer import MorphemeTokenizer
except ImportError:
    try:
        from morpheme_tokenizer import MorphemeTokenizer
    except ImportError:
        MorphemeTokenizer = None

try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    torch = None
    F = None
    HAS_TORCH = False

try:
    from kaz_mage.document import DocumentChunk, DocumentAnalysisResult
    from kaz_mage.chunker import SentencePreservingChunker
    from kaz_mage.aggregator import DocumentAggregator
except ImportError:
    import sys
    import os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from kaz_mage.document import DocumentChunk, DocumentAnalysisResult
    from kaz_mage.chunker import SentencePreservingChunker
    from kaz_mage.aggregator import DocumentAggregator


class DocumentDetector:
    """
    Production-grade document-level AI detector facade for Kazakh texts.

    Coordinates:
    1. Sentence-preserving window chunking via SentencePreservingChunker.
    2. Batched dual-stream inference with defensive micro-batching.
    3. Top-K worst-chunk risk score aggregation and 3-tier verdict classification.
    """

    def __init__(
        self,
        model: Any,
        raw_tokenizer: Optional[Any] = None,
        morpheme_tokenizer: Optional[Any] = None,
        calibrated_threshold: float = 0.9980,
        device: Optional[str] = None,
        max_words: int = 200,
        overlap_sentences: int = 1,
    ) -> None:
        """
        Initialize the DocumentDetector.

        Args:
            model: PyTorch model or callable detector (e.g. MorphoContrastiveDetector).
            raw_tokenizer: Contextual text tokenizer (HuggingFace AutoTokenizer or None).
            morpheme_tokenizer: FST morpheme tokenizer (MorphemeTokenizer or None).
            calibrated_threshold: Decision threshold for chunk-level classification (default: 0.9980).
            device: Computing device ('cpu', 'cuda', or None for auto-detection).
            max_words: Target word budget per sliding window chunk.
            overlap_sentences: Number of overlapping boundary sentences between chunks.
        """
        self.raw_tokenizer = raw_tokenizer
        self.morpheme_tokenizer = morpheme_tokenizer
        self.calibrated_threshold = float(calibrated_threshold)
        self.max_words = int(max_words)
        self.overlap_sentences = int(overlap_sentences)
        self.chunker = SentencePreservingChunker(
            max_words=self.max_words,
            overlap_sentences=self.overlap_sentences,
        )

        # Resolve device
        if device is not None:
            self.device = str(device)
        elif hasattr(model, "device"):
            self.device = str(getattr(model, "device"))
        elif HAS_TORCH and torch is not None and torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"

        self.model = model
        if hasattr(self.model, "to") and callable(self.model.to):
            try:
                res = self.model.to(self.device)
                if res is not None:
                    self.model = res
            except Exception:
                pass

        if hasattr(self.model, "eval") and callable(self.model.eval):
            try:
                self.model.eval()
            except Exception:
                pass

    def predict_document(
        self,
        text: str,
        top_k: int = 2,
        batch_size: int = 16,
    ) -> DocumentAnalysisResult:
        """
        Perform document-level inference across sliding window chunks.

        Args:
            text: Arbitrary length input document in Kazakh.
            top_k: Top-K worst chunk count configuration for pooling.
            batch_size: Maximum micro-batch size for model forward passes.

        Returns:
            DocumentAnalysisResult containing verdict, probabilities, and chunks breakdown.
        """
        aggregator = DocumentAggregator(
            calibrated_threshold=self.calibrated_threshold,
            top_k_cfg=top_k,
        )

        if not text or not text.strip():
            return aggregator.aggregate([], total_words=0, total_sentences=0)

        # Segment sentences & compute global totals
        sentences = self.chunker.split_sentences(text)
        total_sentences = len(sentences)
        total_words = len(text.split())

        chunks = self.chunker.chunk_document(text)
        if not chunks:
            return aggregator.aggregate([], total_words=total_words, total_sentences=total_sentences)

        effective_batch_size = max(1, int(batch_size))

        # Ensure model is in eval mode
        if hasattr(self.model, "eval") and callable(self.model.eval):
            try:
                self.model.eval()
            except Exception:
                pass

        no_grad_ctx = torch.no_grad() if (HAS_TORCH and torch is not None) else nullcontext()

        with no_grad_ctx:
            # Process in micro-batches
            for start_idx in range(0, len(chunks), effective_batch_size):
                batch_chunks = chunks[start_idx : start_idx + effective_batch_size]
                batch_texts = [c.text for c in batch_chunks]
                b = len(batch_texts)

                # 1. Prepare raw token ids & attention mask
                input_ids = None
                attention_mask = None

                if self.raw_tokenizer is not None:
                    try:
                        tokenized = self.raw_tokenizer(
                            batch_texts,
                            padding=True,
                            truncation=True,
                            max_length=512,
                            return_tensors="pt" if (HAS_TORCH and torch is not None) else None,
                        )
                        if isinstance(tokenized, dict) or hasattr(tokenized, "get"):
                            input_ids = tokenized.get("input_ids")
                            attention_mask = tokenized.get("attention_mask")
                        elif hasattr(tokenized, "input_ids"):
                            input_ids = tokenized.input_ids
                            attention_mask = getattr(tokenized, "attention_mask", None)
                        else:
                            input_ids = tokenized
                    except Exception:
                        tokenized = self.raw_tokenizer(batch_texts)
                        if isinstance(tokenized, dict) or hasattr(tokenized, "get"):
                            input_ids = tokenized.get("input_ids")
                            attention_mask = tokenized.get("attention_mask")
                        elif hasattr(tokenized, "input_ids"):
                            input_ids = tokenized.input_ids
                            attention_mask = getattr(tokenized, "attention_mask", None)
                        else:
                            input_ids = tokenized

                if input_ids is None:
                    if HAS_TORCH and torch is not None:
                        input_ids = torch.ones((b, 16), dtype=torch.long)
                        attention_mask = torch.ones((b, 16), dtype=torch.long)
                    else:
                        input_ids = [[1] * 16 for _ in range(b)]
                        attention_mask = [[1] * 16 for _ in range(b)]

                # Convert to tensors and place on device if torch is available
                if HAS_TORCH and torch is not None:
                    if not isinstance(input_ids, torch.Tensor):
                        try:
                            input_ids = torch.tensor(input_ids, dtype=torch.long)
                        except Exception:
                            pass
                    if attention_mask is not None and not isinstance(attention_mask, torch.Tensor):
                        try:
                            attention_mask = torch.tensor(attention_mask, dtype=torch.long)
                        except Exception:
                            pass
                    if attention_mask is None and isinstance(input_ids, torch.Tensor):
                        attention_mask = (input_ids != 0).long()

                    if self.device is not None:
                        if hasattr(input_ids, "to"):
                            input_ids = input_ids.to(self.device)
                        if hasattr(attention_mask, "to") and attention_mask is not None:
                            attention_mask = attention_mask.to(self.device)

                # 2. Prepare morpheme token ids
                morpheme_ids = None
                if self.morpheme_tokenizer is not None:
                    if hasattr(self.morpheme_tokenizer, "batch_encode"):
                        morpheme_ids = self.morpheme_tokenizer.batch_encode(batch_texts)
                    elif callable(self.morpheme_tokenizer):
                        morpheme_ids = self.morpheme_tokenizer(batch_texts)

                    if HAS_TORCH and torch is not None and not isinstance(morpheme_ids, torch.Tensor):
                        try:
                            morpheme_ids = torch.tensor(morpheme_ids, dtype=torch.long)
                        except Exception:
                            pass
                    if self.device is not None and hasattr(morpheme_ids, "to"):
                        morpheme_ids = morpheme_ids.to(self.device)
                elif hasattr(self.model, "morph_encoder"):
                    # Defensive fallback for dual-stream models expecting morpheme_ids
                    if HAS_TORCH and torch is not None:
                        seq_l = input_ids.shape[1] if hasattr(input_ids, "shape") and len(input_ids.shape) > 1 else 16
                        morpheme_ids = torch.zeros(
                            (b, seq_l),
                            dtype=torch.long,
                            device=self.device if self.device else None,
                        )
                    else:
                        morpheme_ids = [[0] * 16 for _ in range(b)]

                # 3. Model forward pass
                out = None
                try:
                    if morpheme_ids is not None:
                        out = self.model(input_ids, attention_mask=attention_mask, morpheme_ids=morpheme_ids)
                    else:
                        out = self.model(input_ids, attention_mask=attention_mask)
                except TypeError:
                    try:
                        if morpheme_ids is not None:
                            out = self.model(input_ids=input_ids, attention_mask=attention_mask, morpheme_ids=morpheme_ids)
                        else:
                            out = self.model(input_ids=input_ids, attention_mask=attention_mask)
                    except TypeError:
                        try:
                            out = self.model(input_ids, attention_mask, morpheme_ids)
                        except TypeError:
                            out = self.model(input_ids, attention_mask)

                # 4. Extract logits & gate
                if isinstance(out, dict):
                    logits = out.get("logits")
                    gate = out.get("gate")
                elif hasattr(out, "logits"):
                    logits = out.logits
                    gate = getattr(out, "gate", None)
                elif isinstance(out, (tuple, list)):
                    logits = out[0]
                    gate = out[1] if len(out) > 1 else None
                else:
                    logits = out
                    gate = None

                # 5. Compute ai_probability via softmax
                if HAS_TORCH and torch is not None and isinstance(logits, torch.Tensor):
                    if logits.ndim == 1:
                        logits = logits.unsqueeze(0)
                    probs = torch.softmax(logits, dim=-1)
                    if probs.shape[-1] >= 2:
                        ai_probs = probs[:, 1].detach().cpu().tolist()
                    else:
                        ai_probs = torch.sigmoid(logits).squeeze(-1).detach().cpu().tolist()
                    if isinstance(ai_probs, (float, int)):
                        ai_probs = [float(ai_probs)]
                else:
                    if hasattr(logits, "tolist"):
                        logits_list = logits.tolist()
                    elif isinstance(logits, (list, tuple)):
                        logits_list = list(logits)
                    else:
                        logits_list = [[0.0, 0.0] for _ in range(b)]

                    ai_probs = []
                    for row in logits_list:
                        if isinstance(row, (int, float)):
                            p = 1.0 / (1.0 + math.exp(-float(row)))
                            ai_probs.append(p)
                        elif isinstance(row, (list, tuple)) and len(row) >= 2:
                            m = max(float(row[0]), float(row[1]))
                            e0 = math.exp(float(row[0]) - m)
                            e1 = math.exp(float(row[1]) - m)
                            p = e1 / (e0 + e1) if (e0 + e1) > 0 else 0.5
                            ai_probs.append(p)
                        else:
                            ai_probs.append(0.0)

                # 6. Assign ai_probability and gate_value to chunks
                for j, chunk in enumerate(batch_chunks):
                    p_ai = float(ai_probs[j]) if j < len(ai_probs) else 0.0

                    g_val = 0.5
                    if gate is not None:
                        try:
                            if HAS_TORCH and torch is not None and isinstance(gate, torch.Tensor):
                                if j < gate.shape[0]:
                                    chunk_gate = gate[j]
                                    if chunk_gate.numel() > 1:
                                        g_val = float(chunk_gate.float().mean().item())
                                    else:
                                        g_val = float(chunk_gate.float().item())
                            elif isinstance(gate, (list, tuple)) and j < len(gate):
                                gj = gate[j]
                                if isinstance(gj, (list, tuple)) and len(gj) > 0:
                                    g_val = float(sum(gj) / len(gj))
                                elif isinstance(gj, (int, float)):
                                    g_val = float(gj)
                            elif isinstance(gate, (int, float)):
                                g_val = float(gate)
                        except Exception:
                            g_val = 0.5

                    chunk.ai_probability = p_ai
                    chunk.gate_value = g_val
                    chunk.is_ai = bool(p_ai >= self.calibrated_threshold)

        return aggregator.aggregate(
            chunks=chunks,
            total_words=total_words,
            total_sentences=total_sentences,
        )


class ONNXDualStreamDetector:
    """
    Production-grade CPU inference runner for Kazakh AI text detection using a unified ONNX graph.
    Automatically optimizes CPU threads, supports FP32 and dynamic INT8 quantized graphs,
    and falls back defensively to OfflineHeuristicDetector if models are missing or onnxruntime is absent.
    """

    DEFAULT_WEIGHT_PATHS = [
        "models/weights/model_quantized.onnx",
        "models/weights/model.onnx",
        "data/weights/model_quantized.onnx",
        "data/weights/model.onnx",
        "hf_space/models/weights/model_quantized.onnx",
        "hf_space/models/weights/model.onnx",
    ]

    def __init__(
        self,
        model_path: Optional[str] = None,
        raw_tokenizer: Optional[Any] = None,
        morpheme_tokenizer: Optional[Any] = None,
        calibrated_threshold: float = 0.9980,
        max_words: int = 200,
        overlap_sentences: int = 1,
        num_threads: int = 4,
        max_seq_len: Optional[int] = None,
        vocab_size: Optional[int] = None,
        morpheme_vocab_size: Optional[int] = None,
    ) -> None:
        self.calibrated_threshold = float(calibrated_threshold)
        self.max_words = int(max_words)
        self.overlap_sentences = int(overlap_sentences)
        self.num_threads = int(num_threads)
        user_max_seq_len = int(max_seq_len) if max_seq_len is not None else None
        resolved_max_seq_len = user_max_seq_len
        self.vocab_size = int(vocab_size) if vocab_size is not None else None
        self.morpheme_vocab_size = int(morpheme_vocab_size) if morpheme_vocab_size is not None else None
        self.ling_feat_dim: Optional[int] = None
        self.ling_feat_mean: Optional[List[float]] = None
        self.ling_feat_std: Optional[List[float]] = None

        self._last_inference_backend: str = "uninitialized"
        self._last_inference_error: Optional[str] = None

        self.chunker = SentencePreservingChunker(
            max_words=self.max_words,
            overlap_sentences=self.overlap_sentences,
        )
        self.aggregator = DocumentAggregator(
            calibrated_threshold=self.calibrated_threshold,
            top_k_cfg=2,
        )
        if MultiModelGeneratorProfiler is not None:
            self.profiler = MultiModelGeneratorProfiler()
        else:
            self.profiler = None

        if OfflineHeuristicDetector is not None:
            self.fallback_detector = OfflineHeuristicDetector(calibrated_threshold=self.calibrated_threshold)
        else:
            self.fallback_detector = None

        self.session = None
        self.resolved_model_path = None
        self.is_onnx_active = False

        resolved_path = self._resolve_model_path(model_path)
        if resolved_path and HAS_ORT and ort is not None:
            try:
                sess_options = ort.SessionOptions()
                sess_options.intra_op_num_threads = self.num_threads
                sess_options.inter_op_num_threads = 1
                sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self.session = ort.InferenceSession(
                    resolved_path,
                    sess_options=sess_options,
                    providers=["CPUExecutionProvider"],
                )
                self.resolved_model_path = resolved_path
                self.is_onnx_active = True
            except Exception:
                self.session = None
                self.is_onnx_active = False

        self.raw_tokenizer = raw_tokenizer
        self.morpheme_tokenizer = morpheme_tokenizer
        if self.morpheme_tokenizer is None and MorphemeTokenizer is not None:
            try:
                self.morpheme_tokenizer = MorphemeTokenizer()
            except Exception:
                self.morpheme_tokenizer = None

        # Auto-load model_config.json and vocab.json if present alongside resolved_path or default weights directory
        config_dir = None
        if resolved_path:
            config_dir = os.path.dirname(resolved_path)
        elif model_path is None:
            base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
            cand_dir = os.path.join(base_dir, "models", "weights")
            if os.path.isdir(cand_dir):
                config_dir = cand_dir

        if config_dir:
            cfg_path = os.path.join(config_dir, "model_config.json")
            if os.path.isfile(cfg_path):
                try:
                    with open(cfg_path, "r", encoding="utf-8") as f:
                        cfg = json.load(f)
                    if isinstance(cfg, dict):
                        if self.vocab_size is None and "vocab_size" in cfg:
                            self.vocab_size = int(cfg["vocab_size"])
                        if self.morpheme_vocab_size is None and "morpheme_vocab_size" in cfg:
                            self.morpheme_vocab_size = int(cfg["morpheme_vocab_size"])
                        if resolved_max_seq_len is None and "max_seq_len" in cfg:
                            resolved_max_seq_len = int(cfg["max_seq_len"])
                        if "ling_feat_dim" in cfg:
                            self.ling_feat_dim = int(cfg["ling_feat_dim"])
                        if "ling_feat_mean" in cfg:
                            self.ling_feat_mean = [float(x) for x in cfg["ling_feat_mean"]]
                        if "ling_feat_std" in cfg:
                            self.ling_feat_std = [float(x) for x in cfg["ling_feat_std"]]
                        if abs(self.calibrated_threshold - 0.9980) < 1e-6 and "calibrated_threshold" in cfg:
                            self.calibrated_threshold = float(cfg["calibrated_threshold"])
                            self.aggregator.calibrated_threshold = self.calibrated_threshold
                except Exception:
                    pass

            vocab_path = os.path.join(config_dir, "vocab.json")
            if self.raw_tokenizer is None and os.path.isfile(vocab_path) and DeterministicKazakhTokenizer is not None:
                try:
                    self.raw_tokenizer = DeterministicKazakhTokenizer.load(vocab_path)
                except Exception:
                    pass

        # If max_seq_len not specified by user or config, inspect ONNX input shape
        if self.session is not None:
            try:
                for inp in self.session.get_inputs():
                    if inp.name == "ling_feats" and self.ling_feat_dim is None:
                        if len(inp.shape) >= 2 and isinstance(inp.shape[1], int) and inp.shape[1] > 0:
                            self.ling_feat_dim = int(inp.shape[1])
                        else:
                            self.ling_feat_dim = STYLOMETRIC_FEATURE_DIM
            except Exception:
                pass

        if resolved_max_seq_len is None and self.session is not None:
            try:
                inputs = self.session.get_inputs()
                if inputs and len(inputs[0].shape) >= 2:
                    dim1 = inputs[0].shape[1]
                    if isinstance(dim1, int) and dim1 > 0:
                        resolved_max_seq_len = int(dim1)
            except Exception:
                pass

        if resolved_max_seq_len is None:
            resolved_max_seq_len = 256

        self.max_seq_len = int(resolved_max_seq_len)

    def _resolve_model_path(self, model_path: Optional[str]) -> Optional[str]:
        if model_path:
            if os.path.isfile(model_path):
                return os.path.abspath(model_path)
            return None

        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        for rel in self.DEFAULT_WEIGHT_PATHS:
            candidate = os.path.join(base_dir, rel)
            if os.path.isfile(candidate):
                return candidate
        return None

    def _tokenize_text(self, texts: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        b = len(texts)
        if self.raw_tokenizer is not None:
            try:
                tok = self.raw_tokenizer(
                    texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_seq_len,
                    return_tensors="np",
                )
                input_ids = np.array(tok["input_ids"], dtype=np.int64)
                attention_mask = np.array(tok["attention_mask"], dtype=np.int64)
                if input_ids.shape[1] < self.max_seq_len:
                    pad_width = self.max_seq_len - input_ids.shape[1]
                    input_ids = np.pad(input_ids, ((0, 0), (0, pad_width)), mode="constant", constant_values=0)
                    attention_mask = np.pad(attention_mask, ((0, 0), (0, pad_width)), mode="constant", constant_values=0)
                elif input_ids.shape[1] > self.max_seq_len:
                    input_ids = input_ids[:, : self.max_seq_len]
                    attention_mask = attention_mask[:, : self.max_seq_len]
                return input_ids, attention_mask
            except Exception:
                pass

        # Deterministic token ID projection fallback
        input_ids = np.ones((b, self.max_seq_len), dtype=np.int64)
        attention_mask = np.zeros((b, self.max_seq_len), dtype=np.int64)
        mod_base = max(10, (self.vocab_size - 4) if self.vocab_size is not None else 1000)
        for i, text in enumerate(texts):
            words = (text.split() if isinstance(text, str) else [])[: self.max_seq_len]
            for j, w in enumerate(words):
                crc = zlib.crc32(w.lower().encode("utf-8")) & 0xFFFFFFFF
                input_ids[i, j] = int(crc % mod_base) + 1
                attention_mask[i, j] = 1
        return input_ids, attention_mask

    def _tokenize_morph(self, texts: List[str], seq_len: int) -> np.ndarray:
        b = len(texts)
        morph_ids = None
        if self.morpheme_tokenizer is not None:
            try:
                res = self.morpheme_tokenizer.batch_encode(texts, max_length=seq_len)
                if hasattr(res, "numpy"):
                    morph_ids = res.numpy().astype(np.int64)
                elif hasattr(res, "data"):
                    morph_ids = np.array(res.data, dtype=np.int64)
                elif isinstance(res, (list, tuple)):
                    morph_ids = np.array(res, dtype=np.int64)
            except Exception:
                pass
        if morph_ids is None or len(morph_ids) == 0:
            return np.zeros((b, seq_len), dtype=np.int64)
        if morph_ids.shape[1] < seq_len:
            pad_width = seq_len - morph_ids.shape[1]
            morph_ids = np.pad(morph_ids, ((0, 0), (0, pad_width)), mode="constant", constant_values=0)
        elif morph_ids.shape[1] > seq_len:
            morph_ids = morph_ids[:, :seq_len]
        return morph_ids

    def _score_batch(self, texts: List[str]) -> List[Tuple[float, float]]:
        if not self.is_onnx_active or self.session is None:
            self._last_inference_backend = "heuristic_fallback" if self.fallback_detector is not None else "inactive"
            if self.fallback_detector is not None:
                return [self.fallback_detector._score_chunk(t) for t in texts]
            return [(0.0, 0.5) for _ in texts]

        input_ids, attention_mask = self._tokenize_text(texts)
        if self.vocab_size is not None:
            input_ids = np.clip(input_ids, 0, self.vocab_size - 1)
        seq_len = input_ids.shape[1]
        morph_ids = self._tokenize_morph(texts, seq_len)
        if self.morpheme_vocab_size is not None:
            morph_ids = np.clip(morph_ids, 0, self.morpheme_vocab_size - 1)

        expected_inputs = {inp.name for inp in self.session.get_inputs()}
        ort_inputs = {}
        if "input_ids" in expected_inputs:
            ort_inputs["input_ids"] = np.ascontiguousarray(input_ids, dtype=np.int64)
        if "attention_mask" in expected_inputs:
            ort_inputs["attention_mask"] = np.ascontiguousarray(attention_mask, dtype=np.int64)
        if "morph_ids" in expected_inputs:
            ort_inputs["morph_ids"] = np.ascontiguousarray(morph_ids, dtype=np.int64)
        if "ling_feats" in expected_inputs:
            dim = self.ling_feat_dim if self.ling_feat_dim is not None else STYLOMETRIC_FEATURE_DIM
            if extract_stylometric_matrix is not None:
                try:
                    fst_overlay = getattr(self.morpheme_tokenizer, "fst", None)
                    mat = extract_stylometric_matrix(
                        texts,
                        fst_overlay=fst_overlay,
                        mean=self.ling_feat_mean,
                        std=self.ling_feat_std,
                    )
                    ort_inputs["ling_feats"] = np.ascontiguousarray(mat, dtype=np.float32)
                except Exception:
                    ort_inputs["ling_feats"] = np.zeros((len(texts), dim), dtype=np.float32)
            else:
                ort_inputs["ling_feats"] = np.zeros((len(texts), dim), dtype=np.float32)

        try:
            ort_outs = self.session.run(None, ort_inputs)
            self._last_inference_backend = "onnx"
            self._last_inference_error = None
            ai_probs = ort_outs[0]
            gates = ort_outs[1] if len(ort_outs) > 1 else None

            results = []
            for j in range(len(texts)):
                p = float(ai_probs[j][0]) if (j < len(ai_probs) and hasattr(ai_probs[j], "__len__")) else float(ai_probs[j])
                p = max(0.0, min(1.0, p))
                if gates is not None and j < len(gates):
                    g = float(gates[j][0]) if hasattr(gates[j], "__len__") else float(gates[j])
                    g = max(0.0, min(1.0, g))
                else:
                    g = 0.5
                results.append((p, g))
            return results
        except Exception as exc:
            self._last_inference_error = str(exc)
            self._last_inference_backend = "heuristic_fallback" if self.fallback_detector is not None else "error"
            if self.fallback_detector is not None:
                return [self.fallback_detector._score_chunk(t) for t in texts]
            return [(0.0, 0.5) for _ in texts]

    def predict_document(
        self,
        text: str,
        top_k: int = 2,
        batch_size: int = 16,
    ) -> DocumentAnalysisResult:
        if not self.is_onnx_active or self.session is None:
            self._last_inference_backend = "heuristic_fallback" if self.fallback_detector is not None else "inactive"
            if self.fallback_detector is not None:
                return self.fallback_detector.predict_document(text)
            return self.aggregator.aggregate([], total_words=0, total_sentences=0)

        if not text or not text.strip():
            self._last_inference_backend = "heuristic_fallback" if self.fallback_detector is not None else "inactive"
            if self.fallback_detector is not None:
                return self.fallback_detector.predict_document(text)
            return self.aggregator.aggregate([], total_words=0, total_sentences=0)

        chunks = self.chunker.chunk_document(text)
        if not chunks:
            self._last_inference_backend = "heuristic_fallback" if self.fallback_detector is not None else "inactive"
            if self.fallback_detector is not None:
                return self.fallback_detector.predict_document(text)
            return self.aggregator.aggregate([], total_words=0, total_sentences=0)

        effective_batch_size = max(1, int(batch_size))
        for start_idx in range(0, len(chunks), effective_batch_size):
            batch_chunks = chunks[start_idx : start_idx + effective_batch_size]
            batch_texts = [c.text for c in batch_chunks]
            scores = self._score_batch(batch_texts)
            for chunk, (prob, gate) in zip(batch_chunks, scores):
                chunk.ai_probability = prob
                chunk.gate_value = gate
                chunk.is_ai = bool(prob >= self.calibrated_threshold)

        total_words = len(text.split())
        sentences = self.chunker.split_sentences(text)
        total_sentences = len(sentences)

        aggregator = DocumentAggregator(
            calibrated_threshold=self.calibrated_threshold,
            top_k_cfg=top_k,
        )
        result = aggregator.aggregate(
            chunks,
            total_words=total_words,
            total_sentences=total_sentences,
        )
        if self.profiler is not None:
            result.generator_profile = self.profiler.profile_document(
                text,
                ai_probability=result.document_ai_probability,
                verdict=result.verdict,
                human_threshold=self.calibrated_threshold,
            ).to_dict()
        return result

    def reload_lexicon(self, lexicon_path: Optional[str] = None) -> int:
        """
        Hot-reloads discovered FST roots across fallback_detector, morpheme_tokenizer, and profiler.
        """
        count = 0
        if self.fallback_detector is not None and hasattr(self.fallback_detector, "reload_lexicon"):
            count = self.fallback_detector.reload_lexicon(lexicon_path)
        if self.morpheme_tokenizer is not None and hasattr(self.morpheme_tokenizer, "fst"):
            fst_obj = self.morpheme_tokenizer.fst
            if hasattr(fst_obj, "reload_discovered_lexicon"):
                c_tok = fst_obj.reload_discovered_lexicon(lexicon_path)
                count = max(count, c_tok)
        if self.profiler is not None and hasattr(self.profiler, "fst"):
            if hasattr(self.profiler.fst, "reload_discovered_lexicon"):
                self.profiler.fst.reload_discovered_lexicon(lexicon_path)
        return count

    def predict(self, text: str) -> Dict[str, Any]:
        """Provides backward-compatible single-call dictionary response."""
        res = self.predict_document(text)
        return {
            "ai_probability": res.document_ai_probability,
            "verdict": res.verdict,
            "ai_content_ratio": res.ai_content_ratio,
            "generator_profile": res.generator_profile,
        }


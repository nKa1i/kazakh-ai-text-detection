# -*- coding: utf-8 -*-
import json
import os
import sys
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.models.kazakh_tokenizer import DeterministicKazakhTokenizer


def test_subword_compact_prevents_35_word_truncation_and_roundtrips(tmp_path):
    corpus = [
        "Қазақстан Республикасының мемлекеттік даму бағдарламасында білім және ғылым саласы маңызды рөл атқарады.",
        "Біз кеше Алматы қаласындағы жаңа мұражайға барып, тарихи жәдігерлерді тамашаладық.",
        "Заманауи цифрлық технологиялар экономикалық тиімділікті айтарлықтай арттырады және жаңа мүмкіндіктер ашады.",
        "Заңнамалық актілерге енгізілген өзгерістер ресми түрде жарияланды.",
        "Мемлекеттік даму бағдарламасы бүгінгі таңда маңызды рөл атқарады.",
        "Бүгінгі таңда мемлекеттік даму бағдарламасы маңызды реформалар мен өзгерістер әкеледі.",
    ]
    tok = DeterministicKazakhTokenizer(
        vocab_size=512,
        max_length=256,
        tokenizer_mode="subword_compact",
    )
    tok.fit_on_texts(corpus)

    assert tok.tokenizer_mode == "subword_compact"
    # Construct a 150-word Kazakh document (~5x longer than v1's ~30-word cutoff)
    long_doc = " ".join(["мемлекеттік даму бағдарламасы бүгінгі таңда маңызды"] * 25)
    assert len(long_doc.split()) == 150

    tail_sentinel = "соңғыбірегейтокенемес999"
    long_doc_with_tail = f"{long_doc} {tail_sentinel}"
    seq = tok.encode_text(long_doc_with_tail, max_length=256)
    assert seq[0] == tok.cls_token_id
    assert seq[-1] == tok.sep_token_id
    assert len(seq) <= 256
    # Verify tail words are NOT truncated before reaching 256 tokens
    base_seq = tok.encode_text(long_doc, max_length=256)
    assert seq != base_seq

    # Verify subwords are populated into vocab without being crowded out
    subwords = [k for k in tok.vocab if k.startswith("##")]
    assert len(subwords) > 0, "Subwords must be populated into vocab"

    vocab_path = tmp_path / "vocab_v2.json"
    tok.save(str(vocab_path))
    reloaded = DeterministicKazakhTokenizer.load(str(vocab_path))
    assert reloaded.tokenizer_mode == "subword_compact"
    assert reloaded.max_length == 256
    assert reloaded.vocab == tok.vocab
    assert reloaded.encode_text(long_doc_with_tail) == seq

    out_np = reloaded([long_doc_with_tail], max_length=256, return_tensors="np")
    assert out_np["input_ids"].shape == (1, 256)
    assert out_np["attention_mask"].shape == (1, 256)
    assert int(out_np["attention_mask"].sum()) == len(seq)
    assert np.all(out_np["input_ids"] >= 0)
    assert np.all(out_np["input_ids"] < reloaded.vocab_size)


def test_subwords_populated_without_singleton_crowding():
    small_corpus = ["алма өрік шие жүзім таңқурай"]
    small_tok = DeterministicKazakhTokenizer(vocab_size=64, tokenizer_mode="subword_compact")
    small_tok.fit_on_texts(small_corpus)
    # Verify subwords are populated even when a small corpus has fewer than word_budget repeated words
    subwords = [k for k in small_tok.vocab if k.startswith("##")]
    assert len(subwords) > 0, "Subwords must be populated into vocab without being crowded out by singletons"


def test_v1_tokenizer_backward_compatibility(tmp_path):
    legacy_payload = {
        "tokenizer_type": "DeterministicKazakhTokenizer",
        "vocab_size": 64,
        "max_length": 32,
        "vocab": {"<PAD>": 0, "<CLS>": 1, "<SEP>": 2, "<UNK>": 3, "қазақ": 4, "тілі": 5},
    }
    legacy_path = tmp_path / "legacy_vocab.json"
    legacy_path.write_text(json.dumps(legacy_payload, ensure_ascii=False), encoding="utf-8")
    loaded = DeterministicKazakhTokenizer.load(str(legacy_path))
    assert loaded.tokenizer_mode == "v1"
    ids = loaded.encode_text("қазақ тілі")
    assert 4 in ids and 5 in ids

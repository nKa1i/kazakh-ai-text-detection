# KazAI-Bench v2 Provenance, Isolation & Anti-Circularity Report

**Date:** 2026-11-12  
**Version:** KazAI-Bench v2.0  
**Scope:** Sub-Project 2 Remediation (Replacing Template & Duplicated Splits)

---

## 1. Split Quality & Anti-Circularity Gate Results

| Split Name | Total Records | Unique Records | Duplicate Rate | AI Marker Hit Rate | Human Marker Hit Rate | Unique 4-Gram Ratio | Circular Flag | Gate Passed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `cross_domain_5genre` | 500 | 500 | 0.00% | 0.80% | 6.40% | 0.9781 | `False` | **True** |
| `train` | 1,600 | 1,600 | 0.00% | 0.75% | 10.25% | 0.9849 | `False` | **True** |
| `test` | 400 | 400 | 0.00% | 1.50% | 11.00% | 0.9868 | `False` | **True** |

---

## 2. Cryptographic SHA-256 Split Isolation Matrix

| Split Comparison | Split A Unique Hashes | Split B Unique Hashes | Overlap Count | Strictly Isolated |
| :--- | ---: | ---: | ---: | :--- |
| `train_vs_test` | 1,600 | 400 | 0 | **True** |
| `train_vs_cross_domain` | 1,600 | 500 | 0 | **True** |
| `test_vs_cross_domain` | 400 | 500 | 0 | **True** |

---

## 3. Comparison vs. Legacy Benchmarks (Sub-Project 1 Baseline)

| Metric | Legacy `cross_domain_benchmark.json` | Legacy `train.csv` | **KazAI-Bench v2 (`cross_domain_5genre`)** | **KazAI-Bench v2 (`train`)** |
| :--- | ---: | ---: | ---: | ---: |
| Total Records | 500 | 8,848 | 500 | 1,600 |
| Unique Records | 500 | 156 | 500 | 1,600 |
| Duplicate Rate | 0.00% | 98.24% | 0.00% | 0.00% |
| AI Marker Hit Rate | 100.00% | 17.52% | 0.80% | 0.75% |
| Unique 4-Gram Ratio | 0.1916 | 0.0086 | 0.9781 | 0.9849 |

---

## 4. Genre Stratification & Zero Domain Confounding Matrix

| Genre | Test Human | Test AI | Train Human | Train AI | Per-Genre Balance |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `consumer_reviews` | 34 | 34 | 138 | 138 | **100.0% (Matched)** |
| `news` | 34 | 34 | 182 | 182 | **100.0% (Matched)** |
| `academic` | 33 | 33 | 181 | 181 | **100.0% (Matched)** |
| `official_legal` | 33 | 33 | 95 | 95 | **100.0% (Matched)** |
| `fiction_literature` | 33 | 33 | 181 | 181 | **100.0% (Matched)** |
| `social_casual` | 33 | 33 | 23 | 23 | **100.0% (Matched)** |

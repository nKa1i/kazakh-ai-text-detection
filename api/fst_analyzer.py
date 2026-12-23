# -*- coding: utf-8 -*-
"""
api/fst_analyzer.py: Thin re-export of canonical root 83-rule Kazakh FST analyzer.

Preserves backward compatibility for ``from api.fst_analyzer import ...`` and
standalone ``api/`` imports while keeping root ``fst_analyzer.py`` as the
single source of truth.
"""

import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from fst_analyzer import (  # noqa: E402, F401
    AdvancedKazakhFSTAnalyzer,
    COMMON_LOANWORD_ROOTS,
    analyze_and_segment,
    fst_analyzer,
)

__all__ = [
    "AdvancedKazakhFSTAnalyzer",
    "COMMON_LOANWORD_ROOTS",
    "analyze_and_segment",
    "fst_analyzer",
]

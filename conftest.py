"""Pytest configuration shared across the test suite.

Ensures the repository root (which holds ``model.py``, ``train.py``,
``configurator.py`` and the ``config/``/``data/`` dirs) is importable
regardless of where pytest is invoked from.
"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

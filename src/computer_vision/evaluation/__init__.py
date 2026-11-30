"""Evaluation of the frozen detector: metrics, intervals and domain shift.

Everything in this package reads files that training and
``scripts/evaluate_detector.py`` already wrote. Nothing here trains a model or
chooses a setting, so the evaluation notebook built on it cannot leak test or
unseen results into model selection.
"""

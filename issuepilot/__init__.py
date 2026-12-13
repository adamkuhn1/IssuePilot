"""IssuePilot: learned GitHub issue-type triage (bug / feature / question) with calibrated abstention.

Data:      repos.py (label mappings) -> collect.py -> text.py -> dataset.py
Analysis:  audit.py
Models:    baselines.py (TF-IDF + LR), model.py + train.py (DistilBERT), evaluate.py
Release:   release.py (thresholds on dev data, real-world evaluation), export.py (ONNX, verification, asset)
Serving:   predict.py (onnxruntime, no torch) -> action/triage.py (GitHub Action)
"""
__version__ = "2.1.0"

"""IssuePilot: research code for GitHub issue triage (issue type + priority).

The package is organised by pipeline stage:

    env          hardware detection, seeding, Colab/Drive/secrets helpers
    config       experiment + data configuration dataclasses
    repos        curated repository registry with verified label mappings
    taxonomy     label normalisation (issue type, priority, severity)
    github       GitHub REST client (pagination, rate limits, caching, resume)
    collect      resumable raw-data collection
    text         text cleaning / template stripping
    dedup        exact + near-duplicate removal
    dataset      processed-dataset construction and splits
    eda          exploratory statistics and plots
    baselines    majority / TF-IDF + linear models
    modeling     transformer encoder + task heads (multiclass / CORAL ordinal)
    training     training loop (AMP, accumulation, freezing strategies, LoRA, resume)
    metrics      classification, ordinal, calibration and selective-prediction metrics
    calibration  temperature scaling
    tracking     experiment registry on disk (skip completed runs)
    export       inference bundle, ONNX export, INT8 quantisation
    inference    standalone predictor
    benchmark    inference latency benchmarks
"""

__version__ = "0.1.0"

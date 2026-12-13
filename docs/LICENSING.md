# Licensing

| part | where | licence |
|---|---|---|
| IssuePilot source code (`issuepilot/`, `action/`, `scripts/`, `tests/`, notebooks, `archive/`) and documentation | this repository | [MIT](../LICENSE) |
| Model weights (`model.onnx` in the `model-v2.0.0` release asset) | GitHub release | Fine-tuned from [`distilbert-base-uncased`](https://huggingface.co/distilbert/distilbert-base-uncased), which is Apache-2.0. The fine-tuned weights are a derivative work and are distributed under **Apache-2.0**. |
| Tokenizer (`tokenizer.json` in the release asset) | GitHub release | Unchanged from `distilbert-base-uncased`, **Apache-2.0**. |
| Python dependencies | installed by `pip`, not redistributed | Each under its own licence. The Action installs onnxruntime (MIT), tokenizers, requests and huggingface-hub (Apache-2.0), numpy and protobuf (BSD-style), PyYAML (MIT), and their pinned transitive dependencies (`action/requirements.txt`). Training also uses torch, pandas and scikit-learn (BSD-style), and transformers and onnx (Apache-2.0). |
| Pinned third-party GitHub Actions (`actions/setup-python`) | referenced by commit SHA | MIT. |
| Evaluation data (`artifacts/realworld/`) | this repository | **Not covered by the MIT licence.** Titles, bodies and labels of 234 public issues from 11 open-source repositories (URLs included per issue). Copyright stays with the issue authors; the content is included only so the published evaluation can be reproduced, under GitHub's Terms of Service for public content. To have an issue removed, open an issue in this repository. |
| Training data | not distributed | 52,415 public issues from 27 repositories, collected through the GitHub REST API and kept on the author's Google Drive. Only aggregate statistics are published. |

The model learned from public issue text. It is a classifier that outputs one of three labels and does not
generate text, so it cannot reproduce that text.

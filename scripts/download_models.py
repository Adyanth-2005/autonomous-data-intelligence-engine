"""Download the optional GPU models into the local Hugging Face cache (one-time, ~2.8 GB).

    python scripts/download_models.py            # both models
    python scripts/download_models.py chronos    # only the forecaster

After this the system loads them with local_files_only=True, so it never
downloads anything at run time.
"""
from __future__ import annotations

import sys

from huggingface_hub import snapshot_download

MODELS = {
    "chronos": "amazon/chronos-2",
    "reranker": "BAAI/bge-reranker-v2-m3",
}
PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*", "sentencepiece*"]


def main(names: list[str]) -> None:
    for name in names or list(MODELS):
        repo = MODELS[name]
        path = snapshot_download(repo, allow_patterns=PATTERNS)
        print(f"{repo} -> {path}")


if __name__ == "__main__":
    main(sys.argv[1:])

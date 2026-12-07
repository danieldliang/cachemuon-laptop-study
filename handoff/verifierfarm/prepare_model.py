"""Fetch the public pinned GPT-2 Small snapshot for an offline GPU run."""
import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

SNAPSHOT_FILES = [
    "model.safetensors",
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "merges.txt",
    "vocab.json",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    pin = json.loads(Path(__file__).with_name("source.json").read_text())
    if not all((directory / name).is_file() for name in SNAPSHOT_FILES):
        snapshot_download(
            "openai-community/gpt2",
            revision=pin["gpt2_revision"],
            local_dir=str(directory),
            allow_patterns=SNAPSHOT_FILES,
        )
    with (directory / "model.safetensors").open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()
    if digest != pin["gpt2_weights_sha256"]:
        raise ValueError(f"Unexpected weights in {directory}; select the pinned GPT-2 snapshot")
    print(f"Verified pretrained GPT-2 Small at {directory}")


if __name__ == "__main__":
    main()

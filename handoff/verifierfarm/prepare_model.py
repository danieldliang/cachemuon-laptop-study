"""Fetch the public pinned GPT-2 Small snapshot for an offline GPU run."""
import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("directory", type=Path)
args = p.parse_args()
pin = json.loads(Path(__file__).with_name("source.json").read_text())
files = ["model.safetensors", "config.json", "generation_config.json", "tokenizer_config.json",
         "tokenizer.json", "merges.txt", "vocab.json"]
if not all((args.directory/f).is_file() for f in files):
    snapshot_download("openai-community/gpt2", revision=pin["gpt2_revision"], local_dir=str(args.directory),
                      allow_patterns=files)
with (args.directory/"model.safetensors").open("rb") as stream:
    if hashlib.file_digest(stream, "sha256").hexdigest() != pin["gpt2_weights_sha256"]:
        raise ValueError(f"Unexpected weights in {args.directory}; select the pinned GPT-2 snapshot")
print(f"Verified pretrained GPT-2 Small at {args.directory}")

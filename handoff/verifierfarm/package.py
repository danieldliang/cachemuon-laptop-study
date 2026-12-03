"""Build the partner handoff from an explicit list of code and experiment inputs."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("zip", type=Path)
args = p.parse_args()
assets = Path("handoff/verifierfarm")
paths = [Path(s) for s in ("verifierfarm_sft.py", "verifierfarm_grpo.py", "verifierfarm_state.py",
                            "audit_verifierfarm_rewards.py", "cachemuon/optimizers.py", "THIRD_PARTY.md",
                            "NANOGPT_LICENSE", "scripts/verifierfarm_h100.sh")]
paths += [assets/name for name in ("START_HERE.md", "source.json", "prepare_model.py", "make_rl_panel.py", "report.py", "package.py")]
paths += [f.relative_to(root) for f in (root/assets/"panels").glob("*.jsonl")]
paths += [f.relative_to(root) for f in (root/assets/"scaling_src").rglob("*")
          if f.is_file() and (f.suffix in (".py", ".jsonl") or f.name == "LICENSE")]
args.zip.parent.mkdir(exist_ok=True, parents=True)
with ZipFile(args.zip, "w", compression=ZIP_DEFLATED) as archive:
    sums = []
    for rel in sorted(paths):
        data = (root/rel).read_bytes()
        if rel.suffix == ".sh":
            data = data.replace(b"\r\n", b"\n")
        archive.writestr("cachemuon-h100/" + rel.as_posix(), data)
        sums.append(hashlib.sha256(data).hexdigest() + "  " + rel.as_posix())
    archive.writestr("cachemuon-h100/SHA256SUMS", "\n".join(sums) + "\n")
print(args.zip.resolve())

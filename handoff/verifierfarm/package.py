"""Bundle the VerifierFarm runner, panels and verifier source in a zip file."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "handoff/verifierfarm"


def handoff_files():
    paths = [
        ROOT / "verifierfarm_sft.py",
        ROOT / "verifierfarm_grpo.py",
        ROOT / "verifierfarm_state.py",
        ROOT / "audit_verifierfarm_rewards.py",
        ROOT / "cachemuon/optimizers.py",
        ROOT / "THIRD_PARTY.md",
        ROOT / "NANOGPT_LICENSE",
        ROOT / "scripts/verifierfarm_h100.sh",
        ASSETS / "START_HERE.md",
        ASSETS / "source.json",
        ASSETS / "prepare_model.py",
        ASSETS / "make_rl_panel.py",
        ASSETS / "report.py",
        ASSETS / "package.py",
    ]
    paths.extend((ASSETS / "panels").glob("*.jsonl"))
    for path in (ASSETS / "scaling_src").rglob("*"):
        if path.is_file() and (path.suffix in (".py", ".jsonl") or path.name == "LICENSE"):
            paths.append(path)
    return sorted(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    destination = parser.parse_args().zip
    destination.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        checksums = []
        for path in handoff_files():
            name = path.relative_to(ROOT).as_posix()
            data = path.read_bytes()
            if path.suffix == ".sh":
                data = data.replace(b"\r\n", b"\n")
            archive.writestr(f"cachemuon-h100/{name}", data)
            checksums.append(f"{hashlib.sha256(data).hexdigest()}  {name}")
        archive.writestr("cachemuon-h100/SHA256SUMS", "\n".join(checksums) + "\n")
    print(destination.resolve())


if __name__ == "__main__":
    main()

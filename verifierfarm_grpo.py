"""Matched single-GPU GRPO optimizer pilot on four VerifierFarm families."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from cachemuon import optimizers
from audit_verifierfarm_rewards import corrected
from verifierfarm_state import restore_log, save_snapshot


FAMILIES = ("arithmetic", "graph_navigation", "program_synthesis", "scheduling")
ARMS = ("adamw", "gram", "cache_async", "cache_sync")
SEED = 73109
PROMPTS_PER_BATCH = 4
DRAWS = 4
MAX_NEW = 32
EPOCHS = 2
CLIP = 0.2
KL = 0.03
ADAM_LR = 1e-5
MUON_LR = 1e-4
HERE = Path(__file__).resolve().parent


def write(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def stratified(rows, each, seed):
    """Shuffle within each family, then interleave one prompt from each."""
    rng = random.Random(seed)
    groups = []
    for family in FAMILIES:
        pool = [r for r in rows if r["family"] == family]
        rng.shuffle(pool)
        if len(pool) < each:
            raise ValueError(f"Only {len(pool)} {family} prompts for {each} requested")
        groups.append(pool[:each])
    return [row for group in zip(*groups) for row in group]


def sample(model, tokenizer, prompts, seed):
    eos = tokenizer.eos_token_id
    prefixes = [prompt for prompt in prompts for _ in range(DRAWS)]
    width = max(map(len, prefixes))
    padded = [[eos] * (width - len(prompt)) + prompt for prompt in prefixes]
    masks = [[0] * (width - len(prompt)) + [1] * len(prompt) for prompt in prefixes]
    ids = torch.tensor(padded, device="cuda")
    mask = torch.tensor(masks, device="cuda")
    torch.manual_seed(seed)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        seq = model.generate(input_ids=ids, attention_mask=mask, do_sample=True,
                             temperature=1., top_p=1., top_k=0, max_new_tokens=MAX_NEW,
                             pad_token_id=eos, eos_token_id=eos, use_cache=True)
    tokens = seq[:, width:].tolist()
    tokens = [answer[:answer.index(eos) + 1] if eos in answer else answer for answer in tokens]
    return prefixes, tokens, tokenizer.batch_decode(tokens, skip_special_tokens=True)


def pack(prefixes, answers, eos):
    """Right-pad each sequence and mark answer tokens in the shifted targets."""
    sequences = [prefix + answer for prefix, answer in zip(prefixes, answers)]
    width = max(map(len, sequences))
    padded = [seq + [eos] * (width - len(seq)) for seq in sequences]
    answer_masks = []
    for prefix, answer in zip(prefixes, answers):
        padding = width - len(prefix) - len(answer)
        answer_masks.append([False] * (len(prefix) - 1) + [True] * len(answer) + [False] * padding)
    return torch.tensor(padded, device="cuda"), torch.tensor(answer_masks, device="cuda", dtype=torch.bool)


def policy_logps(model, ids, selected):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=ids[:, :-1], use_cache=False).logits
        return -F.cross_entropy(out[selected].float(), ids[:, 1:][selected], reduction="none")


def rollouts(model, tok, rows, task, prefixes, seed):
    prompts = [prefixes[row["instance_id"]] for row in rows]
    sampled_prefixes, tokens, decoded = sample(model, tok, prompts, seed)
    records = []
    for i, row in enumerate(rows):
        start = i * DRAWS
        texts = decoded[start:start + DRAWS]
        scores = [task.reward_result({"verifier_farm": row}, text) for text in texts]
        records.append({
            "id": row["instance_id"], "family": row["family"], "texts": texts,
            "rewards": [float(score.reward) for score in scores],
            "gold": [bool(score.passed) for score in scores],
        })
    return sampled_prefixes, tokens, records


def evaluate(model, tok, rows, task, prefixes):
    output = []
    for start in range(0, len(rows), PROMPTS_PER_BATCH):
        batch = rows[start:start + PROMPTS_PER_BATCH]
        _, _, records = rollouts(model, tok, batch, task, prefixes, 190211 + start)
        output.extend(records)
    return output


def make_optimizers(arm, model):
    matrices, other = [], []
    for name, param in model.named_parameters():
        if param.ndim == 2 and (".layers." in name or name.startswith("transformer.h.")):
            matrices.append(param)
        else:
            other.append(param)
    assert matrices and other
    muon = None
    adam_params = model.parameters()
    if arm != "adamw":
        method = "gram" if arm == "gram" else "cache"
        muon = optimizers.Muon(matrices, method, gamma=5., lr=MUON_LR, momentum=.95,
                               weight_decay=0., async_gate=arm != "cache_sync")
        adam_params = other
    adamw = torch.optim.AdamW(adam_params, lr=ADAM_LR, betas=(.9, .95), weight_decay=0., fused=True)
    return muon, adamw


def train_arm(arm, model, ref, tok, train, test, task, prefixes, out, rollout_seed,
              checkpoint_batches=0, eval_every=0, save_final=False, selection=()):
    muon, adamw = make_optimizers(arm, model)
    metrics = []
    start_batch = 0
    log_length = 0
    progress = out / "resume.pt"
    rollout_log = out / "rollouts.jsonl"
    if progress.exists():
        state = torch.load(progress, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        adamw.load_state_dict(state["adamw"])
        if muon is not None:
            muon.load_state_dict(state["muon"])
        metrics, start_batch, log_length = state["metrics"], state["batches"], state["log_length"]
        del state
        print(f"{arm} resuming at update {len(metrics)}", flush=True)
    restore_log(rollout_log, log_length)
    for start in range(start_batch * PROMPTS_PER_BATCH, len(train), PROMPTS_PER_BATCH):
        stop = start + PROMPTS_PER_BATCH
        batch = start // PROMPTS_PER_BATCH + 1
        torch.cuda.synchronize()
        begin = time.perf_counter()
        prompts, answers, records = rollouts(model, tok, train[start:stop], task, prefixes,
                                            rollout_seed + start)
        with rollout_log.open("a") as f:
            f.write(json.dumps(records) + "\n")
        rewards = torch.tensor([r["rewards"] for r in records], device="cuda")
        scale = rewards.std(dim=1, keepdim=True, unbiased=False)
        advantages = (rewards - rewards.mean(dim=1, keepdim=True)) / (scale + 1e-4)
        ids, selected = pack(prompts, answers, tok.eos_token_id)
        lengths = selected.sum(dim=1)
        # Per-response token mean followed by a mean over all sampled responses.
        token_advantages = torch.repeat_interleave(advantages.flatten(), lengths)
        token_weights = torch.repeat_interleave(1. / (lengths * len(answers)), lengths)
        with torch.no_grad():
            old = policy_logps(model, ids, selected)
            reference = policy_logps(ref, ids, selected)
        for epoch in range(EPOCHS):
            model.zero_grad(set_to_none=True)
            current = policy_logps(model, ids, selected)
            ratio = (current - old).exp()
            clipped_ratio = ratio.clamp(1 - CLIP, 1 + CLIP)
            surrogate = torch.minimum(ratio * token_advantages, clipped_ratio * token_advantages)
            gap = reference - current
            kl = gap.expm1() - gap
            loss = ((-surrogate + KL * kl) * token_weights).sum()
            if not torch.isfinite(loss):
                raise ArithmeticError("Non-finite GRPO loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            torch.cuda.synchronize()
            opt_begin = time.perf_counter()
            if muon is not None:
                muon.step()
            adamw.step()
            torch.cuda.synchronize()
            optimizer_ms = (time.perf_counter() - opt_begin) * 1000
            outcomes = Counter()
            if muon is not None:
                for _, outcome, residual, _ in muon.log:
                    if residual is not None and not np.isfinite(residual):
                        raise ArithmeticError("Non-finite cache residual")
                    outcomes[outcome] += 1
            metrics.append({
                "update": len(metrics) + 1, "batch": batch, "epoch": epoch + 1,
                "grad_norm": norm.item(), "loss": loss.item(),
                "sampled_kl": (kl * token_weights).sum().item(),
                "clip_fraction": ((ratio - 1).abs() > CLIP).float().mean().item(),
                "reward": rewards.mean().item(), "informative_groups": (scale > 0).sum().item(),
                "optimizer_ms": optimizer_ms, "outcomes": dict(outcomes),
            })
        metrics[-1]["rollout_batch_seconds"] = time.perf_counter() - begin
        write(out / "metrics.json", metrics)
        if eval_every and len(metrics) % eval_every == 0 and stop < len(train):
            write(out / f"eval-{len(metrics):06d}.json", evaluate(model, tok, test, task, prefixes))
        if checkpoint_batches and (batch % checkpoint_batches == 0 or stop == len(train)):
            save_snapshot(progress, model=model.state_dict(), adamw=adamw.state_dict(),
                          muon=muon.state_dict() if muon is not None else None, metrics=metrics,
                          batches=batch, log_length=rollout_log.stat().st_size)
        if batch % 4 == 0:
            print(arm, "updates", len(metrics), "optimizer ms", round(optimizer_ms, 1), flush=True)
    if not all(torch.isfinite(p).all().item() for p in model.parameters()):
        raise ArithmeticError("Non-finite final weights")
    results = evaluate(model, tok, test, task, prefixes)
    if save_final:
        model.save_pretrained(out / "final", safe_serialization=True)
        tok.save_pretrained(out / "final")
    if selection:
        write(out / "selection.json", evaluate(model, tok, list(selection), task, prefixes))
    write(out / "heldout.json", results)
    return results, metrics


def parse_args():
    global ADAM_LR, MUON_LR
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scaling-repo", type=Path, required=True)
    ap.add_argument("--confirmation", type=Path, required=True)
    ap.add_argument("--drive", type=Path, help="Archive root for the legacy Pythia run.")
    ap.add_argument("--pretrained-gpt2", type=Path,
                    help="Verified local openai-community/gpt2 safetensors snapshot.")
    ap.add_argument("--sft-gpt2", type=Path, help="Task-SFT checkpoint produced by verifierfarm_sft.py.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batches", type=int, default=16)
    ap.add_argument("--extra-rl-panel", type=Path, help="Fresh disjoint RL examples after the 16 pilot batches.")
    ap.add_argument("--discovery", type=Path, help="Protect the SFT discovery panel from RL overlap.")
    ap.add_argument("--checkpoint-batches", type=int, default=0, help="Atomically save and resume every N rollout batches.")
    ap.add_argument("--eval-every", type=int, default=0, help="Evaluate every N optimizer updates, at batch boundaries.")
    ap.add_argument("--save-final", action="store_true")
    ap.add_argument("--arms", nargs="+", choices=ARMS, help="Run the listed optimizers.")
    ap.add_argument("--test-per-family", type=int, default=24)
    ap.add_argument("--eager-check", action="store_true")
    ap.add_argument("--rollout-seed", type=int, default=SEED)
    ap.add_argument("--arm-order", nargs="+", choices=ARMS)
    ap.add_argument("--families", nargs="+", choices=FAMILIES, default=list(FAMILIES),
                    help="Task families to train and evaluate on. Each rollout batch keeps four prompts.")
    ap.add_argument("--adam-lr", type=float, default=ADAM_LR)
    ap.add_argument("--muon-lr", type=float, default=MUON_LR)
    ap.add_argument("--selection-eval", action="store_true",
                    help="Also score the final policy on the discovery panel, for choosing settings.")
    args = ap.parse_args()
    if args.sft_gpt2 is not None and args.pretrained_gpt2 is None:
        ap.error("--sft-gpt2 requires the pinned --pretrained-gpt2 snapshot")
    if args.pretrained_gpt2 is None and args.drive is None:
        ap.error("provide --pretrained-gpt2 or a Pythia archive --drive")
    if (min(args.batches, args.test_per_family) < 1 or args.checkpoint_batches < 0
            or args.eval_every < 0 or args.eval_every % EPOCHS):
        ap.error("positive batch/panel sizes and a nonnegative, batch-aligned evaluation interval are required")
    if (args.extra_rl_panel or args.selection_eval) and not args.discovery:
        ap.error("provide --discovery with --extra-rl-panel or --selection-eval")
    args.families = tuple(family for family in FAMILIES if family in args.families)
    if args.batches * PROMPTS_PER_BATCH % len(args.families):
        ap.error("four prompts per batch must divide evenly among the families")
    ADAM_LR, MUON_LR = args.adam_lr, args.muon_lr
    expected = tuple(args.arms) if args.arms else ARMS
    if len(set(expected)) != len(expected):
        ap.error("duplicate optimizer in --arms")
    args.arm_order = args.arm_order or expected
    if sorted(args.arm_order) != sorted(expected):
        ap.error(f"--arm-order must contain each requested optimizer exactly once: {expected}")
    return args, expected


def revision(repo, fallback_key):
    if (repo / ".git").exists():
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    return json.loads((HERE / "handoff/verifierfarm/source.json").read_text())[fallback_key]


def main():
    args, expected = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.scaling_repo.resolve()))
    from tasks.verifier_farm import VerifierFarmTask
    train_file = args.scaling_repo / "experiments/rl_posttraining_proxy_research/protocol_v0/train.jsonl"
    train_task = VerifierFarmTask(train_file, shuffle_seed=None)
    test_task = VerifierFarmTask(args.confirmation, shuffle_seed=None)
    # Shuffle all four families first to reproduce the SFT reservation.
    def selected_families(rows):
        return [row for row in rows if row["family"] in args.families]

    per_family = args.batches * PROMPTS_PER_BATCH // len(args.families)
    pilot_count = min(per_family, 16) if args.extra_rl_panel else per_family
    reserved = selected_families(stratified(train_task.rows, pilot_count, SEED))
    train = list(reserved)
    discovery = VerifierFarmTask(args.discovery, shuffle_seed=None).rows if args.discovery else []
    if args.extra_rl_panel and per_family > pilot_count:
        extra = VerifierFarmTask(args.extra_rl_panel, shuffle_seed=None).rows
        reserved_rows = train_task.rows + test_task.rows + discovery
        for field in ("instance_id", "prompt"):
            values = {r[field] for r in extra}
            if len(values) != len(extra) or values & {r[field] for r in reserved_rows}:
                raise ValueError(f"RL extension contains duplicate or reserved {field}")
        train.extend(selected_families(stratified(extra, per_family - pilot_count, 12022026)))
    test = selected_families(stratified(test_task.rows, args.test_per_family, SEED + 1))
    selection = [corrected(row) for row in selected_families(discovery)] if args.selection_eval else []
    for field in ("instance_id", "prompt"):
        selection_values = {row[field] for row in selection}
        assert not selection_values & {row[field] for row in train_task.rows + test_task.rows}
    # The archived arithmetic keys use left-to-right evaluation. The prompts use normal precedence.
    arithmetic_keys_changed = {
        name: sum(corrected(row) != row for row in rows)
        for name, rows in (("train", train), ("test", test))
    }
    train = [corrected(r) for r in train]
    test = [corrected(r) for r in test]
    for field in ("instance_id", "prompt"):
        assert not {r[field] for r in train_task.rows} & {r[field] for r in test}
        assert len({r[field] for r in test}) == len(test)
    if args.pretrained_gpt2 is not None:
        base = args.pretrained_gpt2
        checkpoint = base / "model.safetensors"
        pretrained_sha = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
        if sha(checkpoint) != pretrained_sha:
            raise ValueError("GPT-2 pretrained weights do not match the pinned upstream SHA-256")
        initial = base
        model_label = "OpenAI GPT-2 Small (124,439,808 parameters), pretrained with no SFT"
        if args.sft_gpt2 is not None:
            initial = args.sft_gpt2
            metadata = json.loads((initial / "sft.json").read_text())
            checkpoint = initial / "model.safetensors"
            if metadata["upstream_sha256"] != pretrained_sha or sha(checkpoint) != metadata["checkpoint_sha256"]:
                raise ValueError("Task-SFT checkpoint provenance mismatch")
            if metadata["train_sha256"] != sha(train_file):
                raise ValueError("Training bank differs from the SFT source")
            if not {r["instance_id"] for r in reserved} <= set(metadata["excluded_rl_ids"]):
                raise ValueError("RL training prompts were not reserved during SFT")
            if set(metadata["sft_ids"]) & {r["instance_id"] for r in train+test}:
                raise ValueError("Task-SFT overlap with RL or evaluation prompts")
            model_label = f"OpenAI GPT-2 Small, full-parameter VerifierFarm SFT, {metadata['updates']} updates"
        original, loading = AutoModelForCausalLM.from_pretrained(
            initial, local_files_only=True, use_safetensors=True, dtype=torch.float32,
            attn_implementation="eager", output_loading_info=True)
        if loading["missing_keys"] or loading["mismatched_keys"] or loading["error_msgs"]:
            raise ValueError(f"Incomplete GPT-2 pretrained weights: {loading}")
        assert original.config.model_type == "gpt2" and original.config.n_layer == 12
        assert sum(p.numel() for p in original.parameters()) == 124439808
        weights = original.state_dict()
        del original
    else:
        archive = args.drive / "Scaling-RL/Pythia-70M"
        base = archive / "provenance/cell_00/models/pythia-70m"
        checkpoint = archive / "model-state/cell_00/chatsft_checkpoints/english_sft_pythia70_s50/model_000200.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        weights = {key.removeprefix("hf."): value for key, value in state.items()}
        del state
        model_label = "Pythia-70M VerifierFarm SFT-200, seed 50"
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    config = AutoConfig.from_pretrained(base, local_files_only=True)

    def fresh():
        net = AutoModelForCausalLM.from_config(config, attn_implementation="eager").float()
        net.load_state_dict(weights, strict=True)
        return net.cuda().eval()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(SEED)
    optimizers.COMPILE = not args.eager_check
    prefixes = {}
    for row in train + test + selection:
        prompt = f"Question:\n{row['prompt']}\nAnswer:\n"
        prefixes[row["instance_id"]] = [tok.eos_token_id] + tok.encode(prompt, add_special_tokens=False)
    design = dict(
        arms=args.arm_order, seed=args.rollout_seed, panel_seed=SEED,
        train_ids=[r["instance_id"] for r in train], test_ids=[r["instance_id"] for r in test],
        model_label=model_label, arithmetic_keys_changed=arithmetic_keys_changed,
        checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint),
        train_sha256=sha(train_file), test_sha256=sha(args.confirmation),
        runner_sha256=sha(Path(__file__)), optimizer_sha256=sha(HERE / "cachemuon/optimizers.py"),
        cachemuon_commit=revision(HERE, "cachemuon_base"),
        scaling_commit=revision(args.scaling_repo, "scaling_rl"),
        torch=torch.__version__, gpu=torch.cuda.get_device_name(), epochs=EPOCHS, draws=DRAWS,
        max_new=MAX_NEW, clip=CLIP, kl=KL, adam_lr=ADAM_LR, muon_lr=MUON_LR,
        gamma=5., compile_check=optimizers.COMPILE, primary="held-out gold passes / all sampled completions",
        timing="median optimizer update excluding first four; end-to-end median rollout batch excluding first two",
        rl_extension_sha256=sha(args.extra_rl_panel) if args.extra_rl_panel else None,
        discovery_sha256=sha(args.discovery) if args.discovery else None,
        checkpoint_batches=args.checkpoint_batches, eval_every=args.eval_every, save_final=args.save_final,
    )
    if args.families != FAMILIES or args.selection_eval:
        design.update(families=args.families, selection_ids=[row["instance_id"] for row in selection])
    design_path = args.out / "design.json"
    if design_path.exists() and json.loads(design_path.read_text()) != json.loads(json.dumps(design)):
        raise RuntimeError("Run design changed; choose a fresh output directory.")
    write(design_path, design)
    ref = fresh().requires_grad_(False)
    baseline = args.out / "common-start.json"
    if not baseline.exists():
        write(baseline, evaluate(ref, tok, test, test_task, prefixes))
    print("Common start evaluated", flush=True)
    results = {}
    for arm in args.arm_order:
        path = args.out / arm
        heldout = path / "heldout.json"
        if not heldout.exists():
            if path.exists() and not args.checkpoint_batches:
                raise FileExistsError(f"Incomplete arm at {path}; retain it and move it aside to retry.")
            path.mkdir(exist_ok=bool(args.checkpoint_batches))
            model = fresh()
            train_arm(arm, model, ref, tok, train, test, train_task, prefixes, path, args.rollout_seed,
                      args.checkpoint_batches, args.eval_every, args.save_final, selection)
            del model
            torch.cuda.empty_cache()
        results[arm] = json.loads(heldout.read_text())
    results["start"] = json.loads(baseline.read_text())
    for panel in results.values():
        assert [r["id"] for r in panel] == design["test_ids"]
        assert all(len(r["gold"]) == DRAWS for r in panel)
    first_rollouts = set()
    for arm in expected:
        with (args.out / arm / "rollouts.jsonl").open() as stream:
            first_rollouts.add(fingerprint(json.loads(stream.readline())))
    assert len(first_rollouts) == 1
    report = summarize(results, args.out, expected, len(test), args.batches, args.families)
    summary_path = args.out / "summary.json"
    write(summary_path, report)
    print(summary_path.read_text(), flush=True)


def summarize(results, out, arms, prompt_count, batch_count, families):
    scores = {arm: np.array([np.mean(row["gold"]) for row in rows]) for arm, rows in results.items()}
    rng = np.random.default_rng(8471)
    # Each bootstrap replicate uses the same prompts for all arms, sampled within family.
    family_count = len(families)
    samples = []
    for offset in range(family_count):
        positions = np.arange(offset, prompt_count, family_count)
        samples.append(rng.choice(positions, size=(10000, prompt_count // family_count), replace=True))
    sampled_prompts = np.concatenate(samples, axis=1)
    summary = {}
    for arm, rates in scores.items():
        entry = dict(passes=int(round(rates.sum() * DRAWS)), draws=prompt_count * DRAWS,
                     accuracy_pct=100 * rates.mean(),
                     family_pct={name: 100 * rates[i::family_count].mean() for i, name in enumerate(families)})
        if arm != "start":
            metrics = json.loads((out / arm / "metrics.json").read_text())
            assert len(metrics) == batch_count * EPOCHS
            checks = Counter()
            for update in metrics:
                checks += Counter(update["outcomes"])
            timed = metrics[4:] or metrics
            batch_times = [row["rollout_batch_seconds"] for row in timed if "rollout_batch_seconds" in row]
            entry.update(
                outcomes=dict(checks),
                optimizer_ms_median=statistics.median(row["optimizer_ms"] for row in timed),
                batch_s_median=statistics.median(batch_times),
                nonzero_gradient_updates=sum(row["grad_norm"] > 0 for row in metrics),
            )
        summary[arm] = entry
    comparisons = {}
    primary = "cache_async" if "cache_async" in arms else arms[0]
    comparators = [arm for arm in arms if arm != primary] + ["start"]
    for arm in comparators:
        diff = scores[primary] - scores[arm]
        interval = np.quantile(diff[sampled_prompts].mean(axis=1), [.025, .975])
        comparisons[arm] = dict(gain_pp=100 * diff.mean(), paired_prompt_ci95_pp=(100 * interval).tolist())
    report = {"arms": summary, primary + "_minus": comparisons}
    if "cache_async" in results and "cache_sync" in results:
        report["identical_sync_async_generations"] = results["cache_async"] == results["cache_sync"]
    return report


if __name__ == "__main__":
    main()

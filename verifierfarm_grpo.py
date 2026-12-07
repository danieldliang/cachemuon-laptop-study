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
    prefixes = [p for p in prompts for _ in range(DRAWS)]
    width = max(map(len, prefixes))
    ids = torch.tensor([[eos] * (width-len(p)) + p for p in prefixes], device="cuda")
    mask = torch.tensor([[0] * (width-len(p)) + [1] * len(p) for p in prefixes], device="cuda")
    torch.manual_seed(seed)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        seq = model.generate(input_ids=ids, attention_mask=mask, do_sample=True,
                             temperature=1., top_p=1., top_k=0, max_new_tokens=MAX_NEW,
                             pad_token_id=eos, eos_token_id=eos, use_cache=True)
    tokens = seq[:, width:].tolist()
    tokens = [r[:r.index(eos)+1] if eos in r else r for r in tokens]
    return prefixes, tokens, tokenizer.batch_decode(tokens, skip_special_tokens=True)


def pack(prefixes, answers, eos):
    sequences = [p + a for p, a in zip(prefixes, answers)]
    width = max(map(len, sequences))
    ids = torch.tensor([s + [eos] * (width - len(s)) for s in sequences], device="cuda")
    weights = torch.tensor([[0] * (len(p)-1) + [1] * len(a) + [0] * (width-len(p)-len(a))
                            for p, a in zip(prefixes, answers)], device="cuda", dtype=torch.bool)
    return ids, weights


def policy_logps(model, ids, selected):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=ids[:, :-1], use_cache=False).logits
        return -F.cross_entropy(out[selected].float(), ids[:, 1:][selected], reduction="none")


def rollouts(model, tok, rows, task, prefixes, seed):
    p, tokens, decoded = sample(model, tok, [prefixes[r["instance_id"]] for r in rows], seed)
    records = []
    for i, row in enumerate(rows):
        texts = decoded[i*DRAWS:(i+1)*DRAWS]
        scores = [task.reward_result({"verifier_farm": row}, t) for t in texts]
        records.append(dict(id=row["instance_id"], family=row["family"], texts=texts,
                            rewards=[float(s.reward) for s in scores], gold=[bool(s.passed) for s in scores]))
    return p, tokens, records


def evaluate(model, tok, rows, task, prefixes):
    output = []
    for i in range(0, len(rows), 4):
        _, _, records = rollouts(model, tok, rows[i:i+4], task, prefixes, 190211 + i)
        output.extend(records)
    return output


def train_arm(arm, model, ref, tok, train, test, task, prefixes, out, rollout_seed,
              checkpoint_batches=0, eval_every=0, save_final=False, selection=()):
    matrices, other = [], []
    for name, p in model.named_parameters():
        if p.ndim == 2 and (".layers." in name or name.startswith("transformer.h.")):
            matrices.append(p)
        else:
            other.append(p)
    assert matrices and other
    mu = None if arm == "adamw" else optimizers.Muon(
        matrices, "gram" if arm == "gram" else "cache", gamma=5., lr=MUON_LR,
        momentum=.95, weight_decay=0., async_gate=arm != "cache_sync")
    ad = torch.optim.AdamW(model.parameters() if mu is None else other, lr=ADAM_LR,
                           betas=(.9,.95), weight_decay=0., fused=True)
    metrics = []
    start_batch = 0
    log_length = 0
    progress = out/"resume.pt"
    if progress.exists():
        state = torch.load(progress, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        ad.load_state_dict(state["adamw"])
        if mu is not None:
            mu.load_state_dict(state["muon"])
        metrics, start_batch, log_length = state["metrics"], state["batches"], state["log_length"]
        del state
        print(f"{arm} resuming at update {len(metrics)}", flush=True)
    restore_log(out/"rollouts.jsonl", log_length)
    for i in range(start_batch*4, len(train), 4):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        p, a, records = rollouts(model, tok, train[i:i+4], task, prefixes, rollout_seed + i)
        with (out / "rollouts.jsonl").open("a") as f:
            f.write(json.dumps(records) + "\n")
        rewards = torch.tensor([r["rewards"] for r in records], device="cuda")
        scale = rewards.std(dim=1, keepdim=True, unbiased=False)
        advantages = (rewards - rewards.mean(dim=1, keepdim=True)) / (scale + 1e-4)
        ids, selected = pack(p, a, tok.eos_token_id)
        lengths = selected.sum(dim=1)
        # Per-response token mean followed by a mean over all sampled responses.
        adv = torch.repeat_interleave(advantages.flatten(), lengths)
        token_weights = torch.repeat_interleave(1. / (lengths * len(a)), lengths)
        with torch.no_grad():
            old = policy_logps(model, ids, selected)
            reference = policy_logps(ref, ids, selected)
        for epoch in range(EPOCHS):
            model.zero_grad(set_to_none=True)
            current = policy_logps(model, ids, selected)
            ratio = (current - old).exp()
            surrogate = torch.minimum(ratio * adv, ratio.clamp(1-CLIP, 1+CLIP) * adv)
            gap = reference - current
            kl = gap.expm1() - gap
            loss = ((-surrogate + KL * kl) * token_weights).sum()
            if not torch.isfinite(loss):
                raise ArithmeticError("Non-finite GRPO loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            torch.cuda.synchronize()
            opt_begin = time.perf_counter()
            if mu is not None:
                mu.step()
            ad.step()
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - opt_begin) * 1000
            if mu is not None and any(v is not None and not np.isfinite(v) for _,_,v,_ in mu.log):
                raise ArithmeticError("Non-finite cache residual")
            outcomes = Counter(x[1] for x in mu.log) if mu is not None else Counter()
            metrics.append(dict(update=len(metrics)+1, batch=i//4+1, epoch=epoch+1,
                                grad_norm=norm.item(), loss=loss.item(), sampled_kl=(kl*token_weights).sum().item(),
                                clip_fraction=((ratio-1).abs() > CLIP).float().mean().item(),
                                reward=rewards.mean().item(), informative_groups=(scale>0).sum().item(),
                                optimizer_ms=elapsed, outcomes=dict(outcomes)))
        metrics[-1]["rollout_batch_seconds"] = time.perf_counter() - begin
        write(out / "metrics.json", metrics)
        if eval_every and len(metrics) % eval_every == 0 and i+4 < len(train):
            write(out/f"eval-{len(metrics):06d}.json", evaluate(model, tok, test, task, prefixes))
        finished = i//4 + 1
        if checkpoint_batches and (finished % checkpoint_batches == 0 or i+4 == len(train)):
            save_snapshot(progress, model=model.state_dict(), adamw=ad.state_dict(),
                          muon=mu.state_dict() if mu is not None else None, metrics=metrics,
                          batches=finished, log_length=(out/"rollouts.jsonl").stat().st_size)
        if (i//4+1) % 4 == 0:
            print(arm, "updates", len(metrics), "optimizer ms", round(elapsed,1), flush=True)
    if not all(torch.isfinite(p).all().item() for p in model.parameters()):
        raise ArithmeticError("Non-finite final weights")
    results = evaluate(model, tok, test, task, prefixes)
    if save_final:
        model.save_pretrained(out/"final", safe_serialization=True)
        tok.save_pretrained(out/"final")
    if selection:
        write(out / "selection.json", evaluate(model, tok, list(selection), task, prefixes))
    write(out / "heldout.json", results)
    return results, metrics


def main():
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
    if min(args.batches, args.test_per_family) < 1 or args.checkpoint_batches < 0 or args.eval_every < 0 or args.eval_every % EPOCHS:
        ap.error("positive batch/panel sizes and a nonnegative, batch-aligned evaluation interval are required")
    if (args.extra_rl_panel or args.selection_eval) and not args.discovery:
        ap.error("provide --discovery with --extra-rl-panel or --selection-eval")
    kept = tuple(f for f in FAMILIES if f in args.families)
    if args.batches * 4 % len(kept):
        ap.error("four prompts per batch must divide evenly among the families")
    ADAM_LR, MUON_LR = args.adam_lr, args.muon_lr
    expected = tuple(args.arms) if args.arms else ARMS
    if len(set(expected)) != len(expected):
        ap.error("duplicate optimizer in --arms")
    args.arm_order = args.arm_order or expected
    if sorted(args.arm_order) != sorted(expected):
        ap.error(f"--arm-order must contain each requested optimizer exactly once: {expected}")
    args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.scaling_repo.resolve()))
    from tasks.verifier_farm import VerifierFarmTask
    train_file = args.scaling_repo / "experiments/rl_posttraining_proxy_research/protocol_v0/train.jsonl"
    train_task = VerifierFarmTask(train_file, shuffle_seed=None)
    test_task = VerifierFarmTask(args.confirmation, shuffle_seed=None)
    # Draw from all four families so the shuffles match the SFT reservation, then keep the requested ones.
    def keep(rows):
        return [r for r in rows if r["family"] in kept]
    per_family = args.batches * 4 // len(kept)
    original = min(per_family, 16) if args.extra_rl_panel else per_family
    reserved = keep(stratified(train_task.rows, original, SEED))
    train = list(reserved)
    discovery = VerifierFarmTask(args.discovery, shuffle_seed=None).rows if args.discovery else []
    if args.extra_rl_panel and per_family > original:
        extra = VerifierFarmTask(args.extra_rl_panel, shuffle_seed=None).rows
        for field in ("instance_id", "prompt"):
            values = {r[field] for r in extra}
            if len(values) != len(extra) or values & {r[field] for r in train_task.rows+test_task.rows+discovery}:
                raise ValueError(f"RL extension contains duplicate or reserved {field}")
        train.extend(keep(stratified(extra, per_family-original, 12022026)))
    test = keep(stratified(test_task.rows, args.test_per_family, SEED+1))
    selection = [corrected(r) for r in keep(discovery)] if args.selection_eval else []
    for field in ("instance_id", "prompt"):
        assert not {r[field] for r in selection} & {r[field] for r in train_task.rows+test_task.rows}
    # The archived generator folds its operators left-to-right, while the
    # displayed expressions have no parentheses. Score what the prompt says.
    arithmetic_keys_changed = {name:sum(corrected(r) != r for r in rows)
                               for name,rows in (("train",train),("test",test))}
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
        weights = {k.removeprefix("hf."): v for k,v in torch.load(checkpoint, map_location="cpu", weights_only=True).items()}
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
    prefixes = {r["instance_id"]: [tok.eos_token_id] + tok.encode("Question:\n" + r["prompt"] + "\nAnswer:\n", add_special_tokens=False) for r in train+test+selection}
    def revision(repo, fallback_key):
        if (repo/".git").exists():
            return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        return json.loads((HERE/"handoff/verifierfarm/source.json").read_text())[fallback_key]
    design = dict(arms=args.arm_order, seed=args.rollout_seed, panel_seed=SEED, train_ids=[r["instance_id"] for r in train], test_ids=[r["instance_id"] for r in test],
                  model_label=model_label, arithmetic_keys_changed=arithmetic_keys_changed,
                  checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint), train_sha256=sha(train_file), test_sha256=sha(args.confirmation),
                  runner_sha256=sha(Path(__file__)), optimizer_sha256=sha(HERE / "cachemuon/optimizers.py"),
                  cachemuon_commit=revision(HERE, "cachemuon_base"), scaling_commit=revision(args.scaling_repo, "scaling_rl"),
                  torch=torch.__version__, gpu=torch.cuda.get_device_name(), epochs=EPOCHS, draws=DRAWS, max_new=MAX_NEW,
                  clip=CLIP, kl=KL, adam_lr=ADAM_LR, muon_lr=MUON_LR, gamma=5., compile_check=optimizers.COMPILE,
                  primary="held-out gold passes / all sampled completions",
                  timing="median optimizer update excluding first four; end-to-end median rollout batch excluding first two")
    design.update(rl_extension_sha256=sha(args.extra_rl_panel) if args.extra_rl_panel else None,
                  discovery_sha256=sha(args.discovery) if args.discovery else None, checkpoint_batches=args.checkpoint_batches,
                  eval_every=args.eval_every, save_final=args.save_final)
    if kept != FAMILIES or args.selection_eval:
        design.update(families=kept, selection_ids=[r["instance_id"] for r in selection])
    if (args.out / "design.json").exists():
        if json.loads((args.out/"design.json").read_text()) != json.loads(json.dumps(design)):
            raise RuntimeError("Run design changed; choose a fresh output directory.")
    write(args.out / "design.json", design)
    ref = fresh().requires_grad_(False)
    baseline = args.out / "common-start.json"
    if not baseline.exists():
        write(baseline, evaluate(ref, tok, test, test_task, prefixes))
    print("Common start evaluated", flush=True)
    results = {}
    for arm in args.arm_order:
        path = args.out / arm
        if not (path/"heldout.json").exists():
            if path.exists() and not args.checkpoint_batches:
                raise FileExistsError(f"Incomplete arm at {path}; retain it and move it aside to retry.")
            path.mkdir(exist_ok=bool(args.checkpoint_batches))
            model = fresh()
            train_arm(arm, model, ref, tok, train, test, train_task, prefixes, path, args.rollout_seed,
                      args.checkpoint_batches, args.eval_every, args.save_final, selection)
            del model
            torch.cuda.empty_cache()
        results[arm] = json.loads((path/"heldout.json").read_text())
    results["start"] = json.loads(baseline.read_text())
    for panel in results.values():
        assert [r["id"] for r in panel] == design["test_ids"]
        assert all(len(r["gold"]) == DRAWS for r in panel)
    first_rollouts = [json.loads((args.out/arm/"rollouts.jsonl").read_text().splitlines()[0]) for arm in expected]
    assert len({fingerprint(r) for r in first_rollouts}) == 1
    scores = {k:np.array([np.mean(row["gold"]) for row in v]) for k,v in results.items()}
    rng = np.random.default_rng(8471)
    # Resample complete prompts within family, retaining pairing and all draws.
    idx = np.concatenate([rng.choice(np.arange(f,len(test),len(kept)), size=(10000,len(test)//len(kept)), replace=True)
                          for f in range(len(kept))], axis=1)
    summary = {}
    for arm, rates in scores.items():
        entry = dict(passes=int(round(rates.sum()*DRAWS)), draws=len(test)*DRAWS,
                     accuracy_pct=100*rates.mean(),
                     family_pct={f:100*rates[i::len(kept)].mean() for i,f in enumerate(kept)})
        if arm != "start":
            metrics = json.loads((args.out/arm/"metrics.json").read_text())
            assert len(metrics) == args.batches * EPOCHS
            checks = sum((Counter(x["outcomes"]) for x in metrics), Counter())
            timed = metrics[4:] or metrics
            entry.update(outcomes=dict(checks),
                         optimizer_ms_median=statistics.median(x["optimizer_ms"] for x in timed),
                         batch_s_median=statistics.median(x["rollout_batch_seconds"] for x in timed if "rollout_batch_seconds" in x),
                         nonzero_gradient_updates=sum(x["grad_norm"]>0 for x in metrics))
        summary[arm] = entry
    comparisons = {}
    primary = "cache_async" if "cache_async" in expected else expected[0]
    for b in (*[arm for arm in expected if arm != primary], "start"):
        diff = scores[primary] - scores[b]
        comparisons[b] = dict(gain_pp=100*diff.mean(), paired_prompt_ci95_pp=(100*np.quantile(diff[idx].mean(1),[.025,.975])).tolist())
    report = {"arms": summary, primary + "_minus": comparisons}
    if "cache_async" in results and "cache_sync" in results:
        report["identical_sync_async_generations"] = results["cache_async"] == results["cache_sync"]
    write(args.out/"summary.json", report)
    print((args.out/"summary.json").read_text(), flush=True)


if __name__ == "__main__":
    main()

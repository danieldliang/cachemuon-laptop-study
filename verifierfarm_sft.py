"""Full-parameter GPT-2 Small SFT on verifier-accepted answers before GRPO."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from audit_verifierfarm_rewards import corrected
from verifierfarm_grpo import SEED, pack, sha, stratified, write
from verifierfarm_state import check_design, restore_log, save_snapshot


UPSTREAM_SHA = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
SFT_SEED = 92817
BATCH = 16
EPOCHS = 3
MAX_LR = 5e-5


def select_demonstrations(training_rows, reserved_rows, per_family, seed):
    reserved_prompts = {row["prompt"] for row in reserved_rows}
    reserved_ids = {row["instance_id"] for row in reserved_rows}
    pool = [
        row for row in training_rows
        if row["prompt"] not in reserved_prompts and row["instance_id"] not in reserved_ids
    ]
    rows = stratified(pool, per_family, seed)
    for key in ("prompt", "instance_id"):
        assert len({row[key] for row in rows}) == len(rows)
    return rows


def learning_rate(step, updates):
    warmup_steps = min(10, updates)
    warmup = min(step / warmup_steps, 1.0)
    decay = 0.8 * max(step - 10, 0) / max(1, updates - 10)
    return MAX_LR * warmup * (1.0 - decay)


def answer_loss(model, examples, eos):
    prefixes, answers = zip(*examples)
    ids, answer_mask = pack(prefixes, answers, eos)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = model.transformer(input_ids=ids[:, :-1], use_cache=False).last_hidden_state
        logits = model.lm_head(hidden[answer_mask])
    targets = ids[:, 1:][answer_mask]
    return F.cross_entropy(logits.float(), targets), targets.numel()


@torch.no_grad()
def validation_nll(model, examples, eos):
    model.eval()
    total_loss = 0.
    total_tokens = 0
    for start in range(0, len(examples), BATCH):
        loss, tokens = answer_loss(model, examples[start:start + BATCH], eos)
        total_loss += loss.item() * tokens
        total_tokens += tokens
    return total_loss / total_tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "panels", "model", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH)
    parser.add_argument("--per-family", type=int, default=320)
    parser.add_argument("--seed", type=int, default=SFT_SEED)
    parser.add_argument("--resume", action="store_true", help="Resume from the last completed epoch.")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.per_family) < 1:
        parser.error("epochs, batch size and examples per family must be positive")
    sys.path.insert(0, str(args.repo))
    from experiments.rl_posttraining_proxy_research.verifier_farm import ALL_FAMILIES, VerifierInstance
    from tasks.verifier_farm import VerifierFarmTask
    if sha(args.model / "model.safetensors") != UPSTREAM_SHA:
        raise ValueError("Unexpected GPT-2 upstream weight digest")
    source = args.repo / "experiments/rl_posttraining_proxy_research/protocol_v0/train.jsonl"
    training = VerifierFarmTask(source, shuffle_seed=None)
    discovery = VerifierFarmTask(args.panels / "discovery.jsonl", shuffle_seed=None)
    confirmation = VerifierFarmTask(args.panels / "confirmation.jsonl", shuffle_seed=None)
    rl_rows = stratified(training.rows, 16, SEED)
    reserved = rl_rows + discovery.rows + confirmation.rows
    rows = select_demonstrations(training.rows, reserved, args.per_family, args.seed)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    eos = tok.eos_token_id

    def encode(row):
        row = corrected(row)
        instance = VerifierInstance(**row)
        family = ALL_FAMILIES[instance.family]
        solution = family.reference_solution(instance)
        if not solution or not family.gold(instance, solution).passed:
            raise ValueError(f"Invalid reference for {instance.instance_id}")
        prompt = f"Question:\n{row['prompt']}\nAnswer:\n"
        prefix = [eos] + tok.encode(prompt, add_special_tokens=False)
        answer = tok.encode(solution, add_special_tokens=False) + [eos]
        return prefix, answer

    train = [encode(r) for r in rows]
    dev = [encode(r) for r in discovery.rows]
    args.out.mkdir(parents=True, exist_ok=args.resume)
    design = dict(
        epochs=args.epochs, batch_size=args.batch_size, per_family=args.per_family, seed=args.seed,
        train_sha256=sha(source), discovery_sha256=sha(args.panels / "discovery.jsonl"),
        confirmation_sha256=sha(args.panels / "confirmation.jsonl"), upstream_sha256=UPSTREAM_SHA,
        torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), runner_sha256=sha(Path(__file__)),
    )
    check_design(args.out / "sft-design.json", design)
    summary_path = args.out / "sft.json"
    if summary_path.exists():
        completed = json.loads(summary_path.read_text())
        if sha(args.out / "model.safetensors") != completed["checkpoint_sha256"]:
            raise ValueError("Completed SFT checkpoint digest mismatch")
        print("Verified completed SFT checkpoint", flush=True)
        return
    torch.manual_seed(args.seed)
    model, info = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, use_safetensors=True, dtype=torch.float32,
        attn_implementation="eager", output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
        raise ValueError(f"Incomplete upstream weights: {info}")
    model = model.cuda()
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert parameters == 124_439_808
    assert max(len(prompt) + len(answer) for prompt, answer in train + dev) <= model.config.n_positions
    baseline = validation_nll(model, dev, eos)
    optimizer = torch.optim.AdamW(model.parameters(), lr=MAX_LR, betas=(.9, .95), weight_decay=.01, fused=True)
    batches_per_epoch = (len(train) + args.batch_size - 1) // args.batch_size
    updates = batches_per_epoch * args.epochs
    rng = random.Random(args.seed)
    step = 0
    epoch_start = 0
    log_path = args.out / "training.jsonl"
    resume_path = args.out / "sft-resume.pt"
    log_length = 0
    if resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.setstate(saved["shuffle_rng"])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        epoch_start, step, log_length = saved["epoch"], saved["step"], saved["log_length"]
        del saved
    restore_log(log_path, log_length)
    print(f"Starting {updates} updates on {len(train)} verified demonstrations; discovery NLL {baseline:.3f}", flush=True)
    with log_path.open("a") as log:
        for epoch in range(epoch_start, args.epochs):
            order = list(range(len(train)))
            rng.shuffle(order)
            model.train()
            for start in range(0, len(order), args.batch_size):
                step += 1
                lr = learning_rate(step, updates)
                optimizer.param_groups[0]["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                batch = [train[index] for index in order[start:start + args.batch_size]]
                loss, answer_tokens = answer_loss(model, batch, eos)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                metrics = dict(step=step, epoch=epoch + 1, learning_rate=lr, answer_tokens=answer_tokens,
                               token_nll=loss.item(), gradient_norm=norm.item())
                log.write(json.dumps(metrics, allow_nan=False) + "\n")
                if step % 20 == 0:
                    log.flush()
                    print(f"SFT {step}/{updates}, batch NLL {loss.item():.3f}", flush=True)
            if args.resume:
                log.flush()
                save_snapshot(
                    resume_path, model=model.state_dict(), optimizer=optimizer.state_dict(),
                    shuffle_rng=rng.getstate(), cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(), epoch=epoch + 1, step=step,
                    log_length=log_path.stat().st_size,
                )
    final_nll = validation_nll(model, dev, eos)
    assert step == updates
    model.save_pretrained(args.out, safe_serialization=True)
    tok.save_pretrained(args.out)
    training_info = dict(
        upstream_sha256=UPSTREAM_SHA, checkpoint_sha256=sha(args.out / "model.safetensors"),
        script_sha256=sha(Path(__file__)), train_sha256=sha(source), seed=args.seed,
        sft_ids=[r["instance_id"] for r in rows], excluded_rl_ids=[r["instance_id"] for r in rl_rows],
        discovery_ids=[r["instance_id"] for r in discovery.rows],
        confirmation_ids=[r["instance_id"] for r in confirmation.rows],
        family_counts=dict(Counter(r["family"] for r in rows)),
        corrected_sft_keys=sum(corrected(r) != r for r in rows),
        trainable_parameters=parameters, epochs=args.epochs, updates=step, batch_size=args.batch_size,
        max_lr=MAX_LR, discovery_nll_before=baseline, discovery_nll_after=final_nll,
    )
    write(summary_path, training_info)
    print(f"Saved final checkpoint, discovery NLL {baseline:.3f} -> {final_nll:.3f}", flush=True)


if __name__ == "__main__":
    main()

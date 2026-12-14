"""Học lại từ các lượt 4-1 sạch do chính checkpoint của nhóm tạo ra."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import math
from pathlib import Path
from unittest.mock import patch

from gym_super_mario_bros._roms import rom_path
import numpy as np
import torch

from mario_ppo.env import make_env
from mario_ppo.evaluate import load_model, run_episodes
from mario_ppo.model import ActorCritic
from mario_ppo.sprite_clearance import sprite_rows, sprite_tiles
from mario_ppo.wrappers import ACTION_SETS, XPosWrapFix
from scripts.audit_sprites import inspect_frames


LEVEL = "4-1"
NOOPS = range(31)
CASES = {42: (12, 16), 23: (2, 4, 10), 57: (19,), 101: (9,)}


def collect_source(args):
    checkpoint, seed, trials = args
    torch.set_num_threads(1)
    model, data = load_model(checkpoint)
    sequences = []
    reset_raw = XPosWrapFix.reset
    act_model = model.act

    def reset(env, **kwargs):
        sequences.append([])
        return reset_raw(env, **kwargs)

    def act(obs):
        result = act_model(obs)
        sequences[-1].append(int(result[0]))
        return result

    with torch.inference_mode(), patch.object(XPosWrapFix, "reset", reset), patch.object(model, "act", act):
        result = run_episodes(model, LEVEL, data["config"]["env"], episodes=max(trials), seed=seed)
    return [
        {"seed": seed, "trial": i, "origin_noop": result["noop_steps"][i-1], "actions": sequences[i-1]}
        for i in trials
    ]


def replay(env, actions, noop, *, collect=False, policy=None):
    rom = rom_path(False, "pixel")
    tile_bounds, tile_rows = sprite_tiles(rom), sprite_rows(rom)
    frames, images, moves = [], [], []
    step_raw = XPosWrapFix.step

    def step(raw, action):
        result = step_raw(raw, action)
        frames.append(raw.unwrapped.ram.copy())
        return result

    with patch.object(XPosWrapFix, "step", step):
        obs, latest = env.reset(seed=0)
        frames.append(env.unwrapped.ram.copy())
        for _ in range(noop):
            obs, _, terminated, truncated, latest = env.step(0)
            if terminated or truncated:
                break
        for index in range(3000 if policy else len(actions)):
            action = policy(obs) if policy else actions[index]
            if collect:
                images.append(np.asarray(obs).copy())
                moves.append(action)
            obs, _, terminated, truncated, latest = env.step(action)
            if terminated or truncated:
                break
        score = inspect_frames(np.asarray(frames), str(noop), bool(latest.get("flag_get", False)),
                               int(latest.get("coins", 0)), tile_bounds, tile_rows, 10)
    return score, images, moves


def inspect_route(task):
    config, route = task
    env = make_env(LEVEL, **dict(config, eval_mode=True))
    try:
        score = [replay(env, route["actions"], noop)[0] for noop in NOOPS]
    finally:
        env.close()
    return {**route, "measurements": score}


def collect_routes(checkpoint, out):
    _, data = load_model(checkpoint)
    with ProcessPoolExecutor(max_workers=7) as pool:
        groups = pool.map(collect_source, ((checkpoint, seed, trials) for seed, trials in CASES.items()))
        routes = [route for group in groups for route in group]
        tasks = [(data["config"]["env"], route) for route in routes]
        measured = list(pool.map(inspect_route, tasks))
    for route in measured:
        rows = route["measurements"]
        good = [int(r["trial"]) for r in rows if r["flag_get"] and not r["contact_frames"]]
        assert route["origin_noop"] in good, (route["seed"], route["trial"])
        print(route["seed"], route["trial"], "wins", sum(r["flag_get"] for r in rows),
              "clean", len(good), "noops", good, "score", max(r["score"] for r in rows), flush=True)
    out.write_text(json.dumps(measured), encoding="utf-8")


def choose_routes(routes, prefer_score=False, allow_stomp=False):
    proposals = {}
    contact_key = "unexpected_contact_frames" if allow_stomp else "contact_frames"
    for route in routes:
        good = [r for r in route["measurements"] if r["flag_get"] and r[contact_key] == 0]
        for row in good:
            noop = int(row["trial"])
            # Một đường đi dùng được ở nhiều pha xuất phát giúp giảm nhãn xung đột.
            rank = (len(good), row["min_gap"], row["score"]) if not prefer_score else (
                row["score"], len(good), row["min_gap"])
            if noop not in proposals or rank > proposals[noop][0]:
                delay = int(route.get("start_noop", noop)) - noop
                proposals[noop] = (rank, [0] * delay + list(route["actions"]))
    return {noop: actions for noop, (_, actions) in proposals.items()}


def fit(checkpoint, routes_file, out, epochs, lr, prefer_score, min_margin, action_set, allow_stomp,
        frame_stack=None):
    torch.manual_seed(41357)
    device = torch.device("cuda")
    model, data = load_model(checkpoint, device=device)
    current_actions = data["config"]["env"]["actions"]
    old_stack = data["config"]["env"]["frame_stack"]
    if frame_stack is not None and frame_stack > old_stack:
        expanded = ActorCritic(len(ACTION_SETS[current_actions]), in_channels=frame_stack,
                               **data["config"].get("model", {})).to(device)
        first = next(name for name, layer in expanded.named_modules() if isinstance(layer, torch.nn.Conv2d))
        key = f"{first}.weight"
        state = model.state_dict()
        weight = torch.zeros_like(expanded.state_dict()[key])
        weight[:, -old_stack:] = state[key]
        state[key] = weight
        expanded.load_state_dict(state)
        model = expanded
        data = deepcopy(data)
        data["config"]["env"]["frame_stack"] = frame_stack
    if action_set and action_set != current_actions:
        old, new = ACTION_SETS[current_actions], ACTION_SETS[action_set]
        policy = torch.nn.Linear(model.policy.in_features, len(new), device=device)
        with torch.no_grad():
            policy.weight.mul_(.01)
            policy.bias.fill_(-5.0)
            for old_index, action in enumerate(old):
                if action in new:
                    new_index = new.index(action)
                    policy.weight[new_index].copy_(model.policy.weight[old_index])
                    policy.bias[new_index].copy_(model.policy.bias[old_index])
        model.policy = policy
        data = deepcopy(data)
        data["config"]["env"]["actions"] = action_set
    choices = choose_routes(json.loads(routes_file.read_text()), prefer_score, allow_stomp)
    print("Training NOOP offsets", sorted(choices), flush=True)
    if not choices:
        raise RuntimeError("Chưa có lượt sạch để huấn luyện")
    env = make_env(LEVEL, **dict(data["config"]["env"], eval_mode=True))
    images, moves = [], []
    contact_key = "unexpected_contact_frames" if allow_stomp else "contact_frames"
    try:
        for noop, actions in choices.items():
            row, obs, labels = replay(env, actions, noop, collect=True)
            assert row["flag_get"] and not row[contact_key]
            images.extend(obs)
            moves.extend(labels)
    finally:
        env.close()
    x = torch.as_tensor(np.asarray(images), device=device)
    y = torch.as_tensor(moves, dtype=torch.long, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    milestones = sorted({min(6, epochs), min(14, epochs), epochs})
    hard = torch.empty(0, dtype=torch.long, device=device)
    for epoch in range(1, epochs + 1):
        model.train()
        failures, samples, loss_sum = 0, 0, 0.0
        rate = lr * (1 - .65 * (epoch - 1) / epochs)
        for group in opt.param_groups:
            group["lr"] = rate
        order = torch.randperm(len(y), device=device)
        if len(hard):
            extra = hard[torch.randint(len(hard), (min(len(y) // 3, len(hard) * 8),), device=device)]
            order = torch.cat((order, extra))
            order = order[torch.randperm(len(order), device=device)]
        for idx in order.split(192):
            logits, _ = model(x[idx])
            labels = y[idx, None]
            other = logits.scatter(1, labels, -torch.inf).amax(1)
            gap = logits.gather(1, labels)[:, 0] - other
            loss = torch.nn.functional.cross_entropy(logits, y[idx]) + .12 * (2.5 - gap).relu().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                samples += len(idx)
                failures += int((logits.argmax(1) != y[idx]).sum())
                loss_sum += float(loss) * len(idx)
        model.eval()
        with torch.inference_mode():
            gaps = []
            for chunk_x, chunk_y in zip(x.split(256), y.split(256)):
                logits, _ = model(chunk_x)
                labels = chunk_y[:, None]
                correct = logits.gather(1, labels)[:, 0]
                gaps.append(correct - logits.scatter(1, labels, -torch.inf).amax(1))
            gaps = torch.cat(gaps)
            hard = torch.nonzero(gaps < 1, as_tuple=True)[0]
            minimum_gap = float(gaps.min())
            disagreements = int((gaps <= 0).sum())
        fitted = minimum_gap >= min_margin and len(choices) == len(NOOPS)
        print(f"epoch {epoch} loss {loss_sum/samples:.5f} online {failures}/{samples} "
              f"fit {disagreements}/{len(y)} margin {minimum_gap:.3f}", flush=True)
        if epoch in milestones or minimum_gap > 0:
            weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            # Hiệu chỉnh độ sắc của phân phối bằng trọng số của lớp đầu ra.
            gain = max(20, math.ceil(20 / minimum_gap)) if minimum_gap > 0 else 12
            scales = (1.0, 3.0, 6.0, gain)
            for gain in scales:
                evaluated = {k: (v * gain if k in ("policy.weight", "policy.bias") else v)
                             for k, v in weights.items()}
                torch.save({"model": evaluated, "global_step": data["global_step"], "config": data["config"],
                            "clean_route_fit": {"epoch": epoch, "logit_scale": gain, "offsets": sorted(choices),
                                                "lr": lr, "score_priority": prefer_score,
                                                "logit_margin": minimum_gap, "disagreements": disagreements}},
                           out / f"epoch-{epoch:02d}-scale-{gain:g}.pt")
        if fitted:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--prefer-score", action="store_true")
    parser.add_argument("--min-margin", type=float, default=1.0)
    parser.add_argument("--action-set", choices=ACTION_SETS)
    parser.add_argument("--allow-lakitu-stomp", action="store_true")
    parser.add_argument("--frame-stack", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        if args.min_margin <= 0:
            parser.error("--min-margin phải lớn hơn 0")
        if args.frame_stack is not None and args.frame_stack < 1:
            parser.error("--frame-stack phải lớn hơn 0")
        fit(args.ckpt, args.routes, args.out, args.epochs, args.lr, args.prefer_score, args.min_margin,
            args.action_set, args.allow_lakitu_stomp, args.frame_stack)
    else:
        collect_routes(args.ckpt, args.routes)


if __name__ == "__main__":
    main()

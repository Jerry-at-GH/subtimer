import math

import numpy as np
import torch
from torch.nn import functional as F

from .kernels import add_boxes


def choose_batch(p, origins, odds, duration_ms, fine_weight=2.0):
    batch, routes, frames, _ = p.shape
    device = p.device
    weights = torch.as_tensor(odds, device=device, dtype=torch.float64).softmax(1)
    origin = torch.as_tensor(origins, device=device, dtype=torch.long) // 10
    grid = torch.arange(frames, device=device)
    locations = origin[..., None] + grid
    marginal = torch.stack((p.sum(3), p.sum(2)), dim=2)
    mass = marginal[:, :, 0].sum(-1)
    marginal = (marginal / mass[:, :, None, None]).double()
    strong = marginal > 1e-4
    active = torch.where(strong.any(-1, keepdim=True), strong, marginal > 1e-8)
    active &= (weights > 1e-6)[:, :, None, None]
    lo = torch.where(active, locations[:, :, None], 2**50).amin((1, 3)) - 25
    hi = torch.where(active, locations[:, :, None], -1).amax((1, 3)) + 25
    size = hi - lo + 1
    usable = ((size > 0) & (size <= 512)).all(1)
    ns, ne = size.masked_fill(~usable[:, None], 0).amax(0).tolist()
    if not ns:
        return [None] * batch
    weights = weights.masked_fill(weights <= 1e-12, 0.0)

    def offsets(axis, n):
        return lo[:, axis, None, None] - origin[:, :, None] + torch.arange(-20, n + 20, device=device)

    rows, cols = offsets(0, ns), offsets(1, ne)
    index = torch.arange(batch * routes, device=device).view(batch, routes, 1, 1)
    box = p.flatten(0, 1)[index, rows.clamp(0, frames - 1)[..., None], cols.clamp(0, frames - 1)[:, :, None]]
    box.masked_fill_(((rows < 0) | (rows >= frames))[..., None], 0)
    box.masked_fill_(((cols < 0) | (cols >= frames))[:, :, None], 0)
    mixed = (box.double() * (weights / mass)[:, :, None, None]).sum(1)
    prefix = torch.nn.functional.pad(mixed, (1, 0, 1, 0)).cumsum(1).cumsum(2)

    def rectangle(radius):
        a, b = 20 - radius, 21 + radius
        return (
            prefix[:, b : b + ns, b : b + ne]
            - prefix[:, a : a + ns, b : b + ne]
            - prefix[:, b : b + ns, a : a + ne]
            + prefix[:, a : a + ns, a : a + ne]
        ).clamp_min_(0)

    marginal /= marginal.sum(-1, keepdim=True)
    cdf = torch.nn.functional.pad(marginal.cumsum(-1), (1, 0))
    moment = torch.nn.functional.pad((marginal * locations[:, :, None]).cumsum(-1), (1, 0))
    actions = lo[..., None] + torch.arange(max(ns, ne), device=device)
    count = (actions[:, None] - origin[:, :, None, None] + 1).clamp_(0, frames)
    risk = (
        actions[:, None] * (2 * cdf.gather(-1, count) - 1) + moment[..., -1:] - 2 * moment.gather(-1, count)
    ).clamp_min_(0)
    risk = (weights[:, :, None, None] * risk).sum(1)
    utility = fine_weight * rectangle(5) + rectangle(20)
    utility -= (risk[:, 0, :ns, None] + risk[:, 1, None, :ne]) / 200
    start, end = actions[:, 0, :ns, None], actions[:, 1, None, :ne]
    legal = (
        (start <= hi[:, 0, None, None])
        & (end <= hi[:, 1, None, None])
        & (end - start >= 2)
        & (start >= 0)
        & (end * 10 <= duration_ms)
    )

    fits = ((start[:, None] >= origin[:, :, None, None]) & (end[:, None] < origin[:, :, None, None] + frames)).any(
        1
    )
    utility.masked_fill_(~(legal & fits & usable[:, None, None]), -torch.inf)
    peak = utility.amax((1, 2))
    ties = utility >= peak[:, None, None] - 1e-10
    selected = ties.flatten(1).to(torch.int8).argmax(1)
    spans = (lo + torch.stack((selected // ne, selected % ne), 1)) * 10
    spans.masked_fill_(~torch.isfinite(peak[:, None]), -1)
    return [None if a < 0 else [float(a), float(b)] for a, b in spans.tolist()]


def choose(components, baseline):
    logodds = np.array([c["logodds"] for c in components], np.float64)
    components = [c.copy() for c in components]
    device = components[0]["p"].device
    weight = torch.tensor(logodds, device=device).softmax(0)
    weights = weight.tolist()
    s_lo, s_hi = math.inf, -math.inf
    e_lo, e_hi = math.inf, -math.inf
    bounds = []
    for w_val, c in zip(weights, components):
        p_raw = c["p"]
        p_sum = p_raw.sum()
        c["p_sum"] = p_sum
        start_p = (p_raw.sum(1) / p_sum).double()
        end_p = (p_raw.sum(0) / p_sum).double()
        c["start_p"], c["end_p"] = start_p, end_p
        c["locations"] = c["origin"] + torch.arange(len(p_raw), device=device, dtype=torch.float64) * 10
        if w_val > 1e-6:
            support = torch.stack((start_p, end_p))
            strong = support > 1e-4
            active = torch.where(strong.any(1, keepdim=True), strong, support > 1e-8)
            positions = c["locations"]
            bounds.append(
                torch.stack(
                    (
                        torch.where(active, positions, torch.inf).amin(1),
                        torch.where(active, positions, -torch.inf).amax(1),
                    )
                )
            )
    if bounds:
        (s_lo, e_lo), (s_hi, e_hi) = torch.stack(
            (
                torch.stack([b[0] for b in bounds]).amin(0) - 250.0,
                torch.stack([b[1] for b in bounds]).amax(0) + 250.0,
            )
        ).tolist()
    use_bounds = math.isfinite(s_lo) and math.isfinite(e_lo)

    for w_val, c in zip(weights, components):
        if w_val <= 1e-12:
            c["prefix"] = None
            continue
        p_raw = c["p"]
        n = len(p_raw)
        cell = 10
        if use_bounds:
            r0 = max(0, math.floor((s_lo - 250.0 - c["origin"]) / cell))
            r1 = min(n, math.ceil((s_hi + 250.0 - c["origin"]) / cell) + 1)
            c0 = max(0, math.floor((e_lo - 250.0 - c["origin"]) / cell))
            c1 = min(n, math.ceil((e_hi + 250.0 - c["origin"]) / cell) + 1)
        else:
            r0, r1, c0, c1 = 0, n, 0, n
        if r1 <= r0 or c1 <= c0:
            c["prefix"] = torch.zeros((1, 1), device=device, dtype=torch.float64)
            c["pref_off"] = (0, 0)
        else:
            p_sub = p_raw[r0:r1, c0:c1].double()
            p_sub = p_sub / c["p_sum"].double()
            c["prefix"] = torch.nn.functional.pad(p_sub, (1, 0, 1, 0)).cumsum(0).cumsum(1)
            c["pref_off"] = (r0, c0)

    def error(probability, locations, actions):
        probability = probability / probability.sum()
        count = torch.searchsorted(locations, actions, right=True)
        cumulative = torch.cat((probability.new_zeros(1), probability.cumsum(0)))
        moment = torch.cat((probability.new_zeros(1), (probability * locations).cumsum(0)))
        return (actions * (2 * cumulative[count] - 1) + moment[-1] - 2 * moment[count]).clamp_min(0)

    best, selected = -np.inf, np.asarray(baseline, float)
    seen_action_grids = set()
    for anchor in components:
        size = len(anchor["p"])
        origin = anchor["origin"]
        s0 = max(0, math.ceil((s_lo - origin) / 10))
        s1 = min(size, math.floor((s_hi - origin) / 10) + 1)
        e0 = max(0, math.ceil((e_lo - origin) / 10))
        e1 = min(size, math.floor((e_hi - origin) / 10) + 1)
        key = (origin + s0 * 10, s1 - s0, origin + e0 * 10, e1 - e0)
        if s0 >= s1 or e0 >= e1 or key in seen_action_grids:
            continue
        seen_action_grids.add(key)
        start = torch.arange(s0, s1, device=device, dtype=torch.float64) * 10 + origin
        end = torch.arange(e0, e1, device=device, dtype=torch.float64) * 10 + origin
        ns, ne = len(start), len(end)
        utility = torch.zeros((ns, ne), device=device, dtype=torch.float64)
        mae_s, mae_e = torch.zeros_like(start), torch.zeros_like(end)
        for w, w_val, c in zip(weight, weights, components):
            if w_val <= 1e-12:
                continue
            r0, c0 = c["pref_off"]
            shift = (origin - c["origin"]) // 10
            add_boxes(utility, c["prefix"], w, s0 + shift - r0, e0 + shift - c0, 2.0)
            mae_s += w * error(c["start_p"], c["locations"], start)
            mae_e += w * error(c["end_p"], c["locations"], end)
        risk = mae_s[:, None] + mae_e[None]
        utility -= risk / 2000
        legal = (end[None] - start[:, None] >= 20) & (start[:, None] >= 0) & (end[None] <= anchor["duration_ms"])
        utility.masked_fill_(~legal, -torch.inf)
        maximum = utility.max()
        tied = utility >= maximum - 1e-10
        index = tied.reshape(-1).to(torch.int8).argmax().view(1)
        chosen = [utility.flatten().gather(0, index), start.gather(0, index // ne), end.gather(0, index % ne)]
        value, s, e = torch.cat(chosen).tolist()
        if not math.isfinite(value):
            continue
        if value > best + 1e-10:
            best, selected = value, np.array([s, e])
    return selected


def routes(base, origins, cue):
    spans = base[max(0, cue - 1) : cue + 2]
    selected = set()
    for start, end in spans:
        covering = np.flatnonzero((origins <= start) & (origins + 30000 >= end))
        if len(covering):
            selected.update(map(int, covering))
        else:
            midpoint = (start + end) / 2
            selected.add(int(np.abs(origins + 15000 - midpoint).argmin()))

    return sorted({k for index in selected for k in (index - 1, index, index + 1) if 0 <= k < len(origins)})


@torch.inference_mode()
def candidates(components, chosen, anchor):
    locations = {tuple(map(float, chosen))}
    device = components[0]["p"].device
    weights = torch.tensor([c["logodds"] for c in components], device=device, dtype=torch.float64).softmax(0)
    prepared = []
    for c in components:
        p = c["p"].double()
        p = p / p.sum()
        mass = F.avg_pool2d(p[None, None], (1, 11), 1, (0, 5), divisor_override=1)
        mass = F.avg_pool2d(mass, (11, 1), 1, (5, 0), divisor_override=1)[0, 0]
        size = len(p)
        searches = [(mass, 16, 0, 0)]
        pos = anchor - c["origin"]
        r, c0 = np.ceil((pos - 1200) / 10).astype(int).clip(0, size)
        stop, last = (np.floor((pos + 1200) / 10).astype(int) + 1).clip(0, size)
        if r < stop and c0 < last:
            searches.append((mass[r:stop, c0:last].clone(memory_format=torch.contiguous_format), 8, r, c0))
        for work, number, row, col in searches:
            for _ in range(number):
                maximum, index = work.flatten().max(0)
                if maximum <= 0:
                    break
                s, e = divmod(int(index), work.shape[1])
                span = (c["origin"] + int(s + row) * 10, c["origin"] + int(e + col) * 10)
                if span[1] - span[0] >= 20 and span[0] >= 0 and span[1] <= c["duration_ms"]:
                    locations.add(span)
                work[max(0, s - 30) : s + 31, max(0, e - 30) : e + 31] = 0
        prepared.append((F.pad(p, (1, 0, 1, 0)).cumsum(0).cumsum(1), c["origin"]))
    spans = np.asarray(sorted(locations), dtype=np.float64)
    actions = torch.tensor(spans, device=device, dtype=torch.float64)
    score = actions.new_zeros(len(actions))
    for weight, (prefix, origin) in zip(weights, prepared):
        coordinate = (actions - origin) / 10
        size = len(prefix) - 1
        lo = (coordinate - 5).ceil().long().clamp(0, size)
        hi = ((coordinate + 5).floor().long() + 1).clamp(0, size)
        mass = (
            prefix[hi[:, 0], hi[:, 1]]
            - prefix[lo[:, 0], hi[:, 1]]
            - prefix[hi[:, 0], lo[:, 1]]
            + prefix[lo[:, 0], lo[:, 1]]
        ).clamp_min(0)
        score += weight * mass
    return {"spans": spans, "log_mass": score.clamp_min(1e-15).log().cpu().numpy(), "anchor": anchor}


def solve(items, coarse):
    def penalty(residual):
        absolute = np.abs(residual)
        huber = np.where(absolute < 1, 0.5 * residual**2, absolute - 0.5)
        return -np.logaddexp(np.log(0.95) - huber, np.log(0.05))

    def unary(item):
        residual = (item["spans"] - item["anchor"]) / 1000
        return item["log_mass"] - 4 * penalty(residual).mean(1)

    scores = unary(items[0])
    backs = []
    centers = [i["spans"].mean(1) for i in items]
    coarse = coarse.mean(1)
    for i in range(1, len(items)):
        residual = ((centers[i][None] - centers[i - 1][:, None]) - (coarse[i] - coarse[i - 1])) / 1000
        transitions = scores[:, None] - penalty(residual)
        back = transitions.argmax(0)
        backs.append(back)
        scores = transitions[back, np.arange(len(back))] + unary(items[i])
    state = int(scores.argmax())
    states = [state]
    for back in reversed(backs):
        state = int(back[state])
        states.append(state)
    states.reverse()
    return [items[i]["spans"][state].tolist() for i, state in enumerate(states)]

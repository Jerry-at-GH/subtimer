import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _box(prefix, row, col, height, width, radius: tl.constexpr):
    a = tl.minimum(tl.maximum(row - radius, 0), height) * (width + 1)
    b = tl.minimum(tl.maximum(row + radius + 1, 0), height) * (width + 1)
    c = tl.minimum(tl.maximum(col - radius, 0), width)
    d = tl.minimum(tl.maximum(col + radius + 1, 0), width)
    return tl.maximum(
        0.0, tl.load(prefix + b + d) - tl.load(prefix + a + d) - tl.load(prefix + b + c) + tl.load(prefix + a + c)
    )


@triton.jit(do_not_specialize=["height", "width", "start", "end", "count", "cols"])
def _add_boxes(
    prefix, utility, weight, height, width, start, end, count, cols, fine: tl.constexpr, block: tl.constexpr
):
    i = tl.program_id(0) * block + tl.arange(0, block)
    row, col = start + i // cols, end + i % cols
    value = fine * _box(prefix, row, col, height, width, 5)
    value += _box(prefix, row, col, height, width, 20)
    previous = tl.load(utility + i, i < count, 0.0)
    tl.store(utility + i, previous + tl.load(weight) * value, i < count)


def add_boxes(utility, prefix, weight, start, end, fine):
    _add_boxes[(triton.cdiv(utility.numel(), 256),)](
        prefix,
        utility,
        weight,
        prefix.shape[0] - 1,
        prefix.shape[1] - 1,
        start,
        end,
        utility.numel(),
        utility.shape[1],
        fine,
        256,
        enable_fp_fusion=False,
    )


@triton.jit
def _span_scores(
    correlation,
    density,
    mean,
    spread,
    duration,
    scale,
    valid,
    delta,
    out,
    row_logz,
    frames: tl.constexpr,
    width: tl.constexpr,
):
    b, start = tl.program_id(0), tl.program_id(1)
    end = tl.arange(0, width)
    offset = (b * frames + start) * frames + end
    limit = tl.load(valid + b)
    legal = (end < limit) & (end < frames) & (end > start) & (start < limit)
    start_score = tl.load(density + (b * 2) * frames + start)
    end_score = tl.load(density + (b * 2 + 1) * frames + end, end < frames, 0)
    cross = tl.load(correlation + offset, end < frames, 0).to(tl.float32)
    score = (start_score + end_score) + cross
    length = tl.maximum(end - start, 0)
    log_length = tl.load(duration + length, end < frames, 0)
    residual = tl.div_rn(log_length - tl.load(mean + b), tl.load(spread + b))
    score = score + tl.load(scale) * (-0.5 * (residual * residual))
    shift = tl.load(delta + b * frames + end, end < frames, 0).to(tl.float32)
    legal = legal & ~(score < -5e8)
    has_span = tl.sum(legal.to(tl.int32), 0) > 0
    original = tl.where(legal, score, -float("inf"))
    shifted = original + shift
    max_base = tl.where(has_span, tl.max(original, 0), 0.0)
    max_shifted = tl.where(has_span, tl.max(shifted, 0), 0.0)

    original = tl.where(has_span, original, tl.where(end == 0, 0.0, -float("inf")))
    shifted = tl.where(has_span, shifted, original)
    logz_base = max_base + libdevice.log(tl.sum(libdevice.exp(original - max_base), 0))
    logz_shifted = max_shifted + libdevice.log(tl.sum(libdevice.exp(shifted - max_shifted), 0))
    correction = (shift - logz_shifted) + logz_base
    result = tl.where(legal, original + correction, -1e9)
    tl.store(out + offset, result, end < frames)

    checked = tl.where(tl.abs(logz_shifted) < float("inf"), logz_base, float("nan"))
    tl.store(row_logz + b * frames + start, tl.where(has_span, checked, -float("inf")))


def span_scores(correlation, parts, duration_scale, delta):
    batch, frames, _ = correlation.shape
    out = torch.empty(correlation.shape, device=correlation.device, dtype=torch.float32)
    row_logz = out.new_empty((batch, frames))
    duration = (torch.arange(frames, device=out.device) * 10).clamp_min_(10).float().log_()
    _span_scores[(batch, frames)](
        correlation.contiguous(),
        parts["density"].contiguous(),
        parts["mean"].contiguous(),
        parts["spread"].contiguous(),
        duration,
        duration_scale,
        parts["valid"].contiguous(),
        delta.contiguous(),
        out,
        row_logz,
        frames,
        triton.next_power_of_2(frames),
        enable_fp_fusion=False,
    )
    return out, row_logz.logsumexp(1)


@triton.jit
def _normalize(scores, logz, size: tl.constexpr, block: tl.constexpr):
    batch = tl.program_id(1)
    i = tl.program_id(0) * block + tl.arange(0, block)
    ptr = scores + batch * size + i
    value = tl.load(ptr, i < size, 0.0)
    tl.store(ptr, libdevice.exp(value - tl.load(logz + batch)), i < size)


def normalize_scores(scores, logz):
    size = scores.shape[1] * scores.shape[2]
    _normalize[(triton.cdiv(size, 1024), len(scores))](scores, logz, size, 1024)


@triton.jit
def _apply_vad(p, peaks, weights, frames: tl.constexpr):
    route = tl.program_id(1)
    row = tl.program_id(0) * 16 + tl.arange(0, 16)
    col = tl.load(peaks + route) - 20 + tl.arange(0, 64)
    active = (col >= 0) & (col < frames) & (tl.arange(0, 64) < 41)
    scale = tl.load(weights + route * 41 + tl.arange(0, 64), active, 1.0)
    ptr = p + (route * frames + row[:, None]) * frames + col[None, :]
    mask = (row[:, None] < frames) & active[None, :]
    tl.store(ptr, tl.load(ptr, mask, 0.0) * scale[None, :], mask)


def apply_vad(p, peaks, weights):
    _apply_vad[(triton.cdiv(p.shape[1], 16), len(p))](p, peaks, weights, p.shape[1])


NEGATIVE = -3.4e38


@triton.jit
def _advance(
    emissions,
    ids,
    before,
    after,
    forbidden,
    back,
    states,
    vocabulary: tl.constexpr,
    first,
    stop,
    origin,
    steps: tl.constexpr,
    width: tl.constexpr,
    negative: tl.constexpr,
):
    lane = tl.arange(0, width)

    index = tl.program_id(0) * (width - 2 * steps) + lane - 2 * steps
    valid = (index >= 0) & (index < states)
    write = valid & (lane >= 2 * steps)
    previous = tl.load(before + index, valid, other=negative)
    skip = tl.load(forbidden + index, valid, other=1)
    token = tl.load(ids + index, valid, other=0)
    for frame in range(first, stop):
        score = tl.load(emissions + frame.to(tl.int64) * vocabulary + token, valid, other=0)
        one = tl.gather(previous, tl.maximum(lane - 1, 0), 0)
        two = tl.gather(previous, tl.maximum(lane - 2, 0), 0)
        one = tl.where((lane >= 1) & (index >= 1), one, negative)
        two = tl.where((lane >= 2) & (index >= 2) & (~skip), two, negative)

        relative = tl.where(one > previous, 1, 0)
        best = tl.maximum(previous, one)
        relative = tl.where(two > best, 2, relative)
        best = tl.maximum(best, two)
        previous = best + score
        tl.store(back + (frame - origin).to(tl.int64) * states + index, relative, write)
    tl.store(after + index, previous, write)


@triton.jit(do_not_specialize=["state", "frames", "states"])
def _traceback(back, path, state, frames, states):
    for i in range(frames - 1):
        frame = frames - 1 - i
        tl.store(path + frame, state)
        state -= tl.load(back + (frame - 1).to(tl.int64) * states + state).to(tl.int32)
    tl.store(path, state)


def viterbi(emissions, ids, skip, batch):
    frames, vocabulary = emissions.shape
    states = ids.numel()
    previous = torch.full((states,), NEGATIVE, device=emissions.device)
    previous[:2] = emissions[0, ids[:2]]
    following = torch.empty_like(previous)
    if frames == 1:
        return previous, torch.tensor([1])
    count = min(frames - 1, max(1, batch * 128 * 1024**2 // states))
    block = torch.empty((count, states), dtype=torch.int8, device=emissions.device)
    on_device = count == frames - 1
    if not on_device:
        back = torch.empty((frames, states), dtype=torch.int8)

    steps = 64
    width = 512
    for origin in range(1, frames, count):
        end = min(origin + count, frames)
        for first in range(origin, end, steps):
            _advance[(triton.cdiv(states, width - 2 * steps),)](
                emissions,
                ids,
                previous,
                following,
                skip,
                block,
                states,
                vocabulary,
                first,
                min(first + steps, end),
                origin,
                steps,
                width,
                NEGATIVE,
                num_warps=4,
                enable_fp_fusion=False,
            )
            previous, following = following, previous
        if not on_device:
            back[origin:end].copy_(block[: end - origin])

    state = states - 2 + int(previous[-1] > previous[-2])
    if on_device:
        path = torch.empty(frames, dtype=torch.int64, device=emissions.device)
        _traceback[(1,)](block, path, state, frames, states, num_warps=1)
        return previous, path.cpu()
    path = torch.empty(frames, dtype=torch.int64)
    pointers, out = back.numpy(), path.numpy()
    out[-1] = state
    for frame in range(frames - 1, 0, -1):
        state -= int(pointers[frame, state])
        out[frame - 1] = state
    return previous, path

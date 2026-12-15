import math
import os
import re
import threading
import unicodedata
from collections import deque
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import batched, groupby
from pathlib import Path

import numpy as np
import sentencepiece
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from transformers import WhisperConfig, WhisperModel

from . import kernels
from .acoustic import (
    Acoustic,
    CueEvidence,
    align_words,
    prepare_text,
    recover_span,
    refine_audio,
)
from .decision import candidates, choose, choose_batch, routes, solve
from .model import Alignment

CACHE = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache"))
MODEL_DIR = Path(os.getenv("SUBTIMER_MODEL_DIR", CACHE / "subtimer/models")).expanduser() / "alignment"
OFFSET = np.array([320.0, 350.0])
PRIMARY_WEIGHT = 0.28
SECONDARY_WEIGHT = 0.16
MAX_TOKENS = 448
JAPANESE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
WORD = re.compile(r"[A-Za-z0-9ぁ-ゖァ-ヺー\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
TOKEN_TEXT = re.compile(r"[A-Za-z0-9\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")


def runs(lines):
    for _, group in groupby(range(len(lines)), lines.__getitem__):
        yield list(group)


def load():
    config = WhisperConfig(
        vocab_size=51896,
        d_model=1280,
        encoder_attention_heads=20,
        decoder_attention_heads=20,
        encoder_ffn_dim=5120,
        decoder_ffn_dim=5120,
        encoder_layers=32,
        decoder_layers=32,
        attn_implementation="sdpa",
    )
    with torch.device("meta"):
        speech = WhisperModel(config)
        encoder = speech.encoder
        model = Alignment(speech.decoder)
        primary, secondary = Acoustic(80), Acoustic(128)
    for name, module in [
        ("encoder", encoder),
        ("alignment", model),
        ("primary", primary),
        ("secondary", secondary),
    ]:
        module.load_state_dict(load_file(MODEL_DIR / f"{name}.safetensors"), assign=True)
        module.eval().requires_grad_(False)
    del primary.encoder.encode_positions
    secondary.encoder.encode_positions = type(secondary.encoder.encode_positions)(secondary.encoder.config)
    positions = torch.arange(159, -160, -1).float()[:, None] * torch.exp(
        torch.arange(0, 1024, 2).float() * (-math.log(10000) / 1024)
    )
    primary.register_buffer("positions", torch.stack((positions.sin(), positions.cos()), -1).reshape(1, 319, 1024))
    words = sentencepiece.SentencePieceProcessor(model_file=str(MODEL_DIR / "words.model"))
    tokens = Tokenizer.from_file(str(MODEL_DIR / "tokens.json"))
    mapping = {token: i for i, token in enumerate(model.token_ids.tolist())}
    return encoder, model, primary, secondary, words, tokens, mapping


def transcript(lines, words, tokens, mapping):
    def encode(text):
        return tokens.encode(text, add_special_tokens=False).ids

    prefix = [51880, 51881, 51882, 51883, 51884]
    suffix = [50258, 50266, 50359, 50363]

    def prompt(text):
        return prefix + encode(" <vtx> " + text.strip() + " <evtx>") + suffix

    ids, owners, boundaries = [len(mapping)], [-1], [0]
    pieces, supplied, errors = [], [], {}
    for index, line in enumerate(lines):
        target = []
        for word in TOKEN_TEXT.findall(line):
            for i in words.encode(word):
                if i in mapping:
                    piece = unicodedata.normalize("NFKC", words.id_to_piece(i))
                    target.append((mapping[i], bool(TOKEN_TEXT.search(piece))))
        pieces_i = encode(line)
        supplied_i = prompt(line)
        if len(pieces_i) + len(supplied_i) > MAX_TOKENS:
            errors[index] = "split"
        elif not any(ok for _, ok in target):
            errors[index] = "unsupported text at"
        for token, ok in target:
            ids.extend((token, len(mapping)))
            owners.extend((index if ok else -1, -1))
        boundaries.append(len(ids) - 1)
        pieces.append(pieces_i)
        supplied.append(supplied_i)
    queries = []
    newline = encode("\n")
    for group in runs(lines):
        start = max(0, group[0] - 1)
        stop = min(len(lines), group[-1] + 2)
        context = []
        starts = []
        for j in range(start, stop):
            if context:
                context.extend(newline)
            starts.append(len(context))
            context.extend(pieces[j])
        pre = prompt("\n".join(lines[start:stop])) if len(context) < MAX_TOKENS else []
        full = pre + context
        for j in group:
            if len(full) <= MAX_TOKENS and pre:
                queries.append((full, len(pre) - 1 + starts[j - start], len(pieces[j])))
            else:
                queries.append((supplied[j] + pieces[j], len(supplied[j]) - 1, len(pieces[j])))
    return queries, np.array(ids), np.array(owners), boundaries, errors


def route(router, hidden, duration, ids, owners, boundaries, batch):
    columns, states = np.unique(ids, return_inverse=True)
    device = hidden.device
    count = math.ceil(duration / 40)
    selected = torch.as_tensor(columns, device=device)
    lp = torch.empty((count, len(columns) + 1), device=device)
    w = (1 - (torch.arange(750, device=device) - 375).abs() / 375).clamp_min_(0.05)
    previous = previous_weights = None
    step = min(8, batch)
    for first in range(0, len(hidden), step):
        stop = min(first + step, len(hidden))
        start = 375 * first
        last = min(count, (stop + 1) * 375)
        end = 375 * stop if stop < len(hidden) else count
        x = hidden[first:stop, ::2].float()
        if stop == len(hidden):
            valid = count - (stop - 1) * 375
            if len(x) == 1:
                x = x[:, :valid]
            else:
                x[-1, valid:] = 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            probs = router(x).exp_()
        total = lp.new_zeros((last - start, len(router.ctc_bias)))
        weights = lp.new_zeros(last - start)
        if previous is not None:
            total[: len(previous)] = previous
            weights[: len(previous)] = previous_weights
        for j, p in enumerate(probs):
            i = 375 * j
            n = min(len(p), len(total) - i)
            total[i : i + n].add_(p[:n] * w[:n, None])
            weights[i : i + n].add_(w[:n])
        del probs, p
        n = end - start
        previous = total[n:].clone()
        previous_weights = weights[n:].clone()
        scores = total[:n].div_(weights[:n, None]).clamp_min_(1e-30).log_()
        scores.sub_(scores.logsumexp(1, keepdim=True))
        lp[start:end, :-1] = scores.index_select(1, selected)
        lp[start:end, -1] = scores[:, :-1].amax(1)
        del total, scores
    if not torch.isfinite(lp).all():
        raise FloatingPointError("nonfinite audio scores")
    labels = ids[1::2]
    required = len(labels) + int((labels[1:] == labels[:-1]).sum())
    factor = next((k for k in (1, 2, 4) if count * k >= required), None)
    if not factor:
        raise ValueError("transcript is too long for the audio")
    if factor > 1:
        lp = lp.repeat_interleave(factor, 0).div_(factor)
    lp[:, -1] = torch.maximum(lp[:, -2], lp[:, -1] - 0.25 / factor)
    skip = np.ones(len(ids), dtype=bool)
    skip[2:] = ids[2:] == ids[:-2]
    states[boundaries] = len(columns)
    final, path = kernels.viterbi(
        lp,
        torch.as_tensor(states, device=lp.device),
        torch.as_tensor(skip, device=lp.device),
        batch,
    )
    if float(final[int(path[-1])]) <= kernels.NEGATIVE / 2:
        raise ValueError("could not match the transcript to the audio")
    path = path.numpy()
    cues = len(boundaries) - 1
    frame_ms = 40 // factor
    assignment = owners[path]
    frames = np.flatnonzero(assignment >= 0)
    first = np.full(cues, len(assignment), dtype=np.int64)
    last = np.full(cues, -1, dtype=np.int64)
    np.minimum.at(first, assignment[frames], frames)
    np.maximum.at(last, assignment[frames], frames)
    return np.clip(np.column_stack((first * frame_ms, (last + 1) * frame_ms)).astype(float), 0, duration)


def acoustic_slices(origin, frames, evidence):
    if evidence.secondary is None:
        sources = ((PRIMARY_WEIGHT + SECONDARY_WEIGHT, evidence.primary),)
    else:
        sources = ((PRIMARY_WEIGHT, evidence.primary), (SECONDARY_WEIGHT, evidence.secondary))
    for weight, item in sources:
        offset = (int(origin) - int(item.origin_ms)) // 10
        row, col = item.start_offset - offset, item.end_offset - offset
        if row >= frames or col >= frames:
            continue
        sub = item.probabilities[max(0, -row) : frames - row, max(0, -col) : frames - col]
        mass = float(sub.astype(np.float32).sum())
        if mass < 0.05:
            continue
        yield max(0, row), max(0, col), sub, weight / mass


def _vad_weights(weights, origin, peak, evidence, frames):
    offset = int(evidence.primary.origin_ms - origin) // 10
    lo = max(0, peak - 20, offset)
    hi = min(frames, peak + 21, offset + 2 * len(evidence.vad_end) - 1)
    if hi > lo:
        ids = np.rint((np.arange(lo, hi) - offset) / 2).astype(np.int64)
        vad = (evidence.vad_end[ids].astype(np.float32) + 0.10) ** 0.25
        weights[lo - peak + 20 : hi - peak + 20] = vad / vad.mean()


def blend(p_model, origin, evidence: CueEvidence):
    T = p_model.shape[0]
    p_out = p_model.clone()
    for row, col, sub, scale in acoustic_slices(origin, T, evidence):
        sub_t = torch.as_tensor(sub, device=p_model.device, dtype=p_model.dtype)
        p_out[row : row + sub.shape[0], col : col + sub.shape[1]].add_(sub_t, alpha=scale)
    weights = np.ones(41, np.float32)
    peak = p_out.sum(0).argmax().view(1)
    _vad_weights(weights, origin, peak.item(), evidence, T)
    kernels.apply_vad(p_out[None], peak, torch.as_tensor(weights, device=p_out.device))
    return p_out.div_(p_out.sum())


def _blend_pairs(pairs, items):
    routes = len(pairs[0])
    raw = [c for pair in pairs for c in pair]
    p = torch.stack([c["p"] for c in raw])
    frames = p.shape[-1]
    best = [i * routes + max(range(routes), key=lambda j: pair[j]["logodds"]) for i, pair in enumerate(pairs)]
    peaks = torch.stack((p.sum(2).argmax(1), p.sum(1).argmax(1)), 1).tolist()
    covered, pieces, targets = [], [], []
    for i, (idx, item) in enumerate(zip(best, items)):
        start, end = peaks[idx]
        origin = raw[idx]["origin"]
        span = origin + start * 10, origin + max(start + 1, end) * 10
        use = item is not None and item.primary.covers(span)
        covered.append(use)
        if not use:
            continue
        for j in range(i * routes, (i + 1) * routes):
            for r, c, sub, scale in acoustic_slices(raw[j]["origin"], frames, item):
                pieces.append(sub.ravel())
                targets.append((p[j, r : r + sub.shape[0], c : c + sub.shape[1]], scale))
    if pieces:
        values = torch.as_tensor(np.concatenate(pieces), device=p.device, dtype=p.dtype)
        off = 0
        for target, scale in targets:
            target.add_(values[off : off + target.numel()].view_as(target), alpha=scale)
            off += target.numel()

    ends = p.sum(1).argmax(1)
    weights = np.ones((len(raw), 41), np.float32)
    for j, peak in enumerate(ends.tolist()):
        if covered[j // routes]:
            _vad_weights(weights[j], raw[j]["origin"], peak, items[j // routes], frames)
    kernels.apply_vad(p, ends, torch.as_tensor(weights, device=p.device))

    return p.unflatten(0, (len(pairs), routes)), covered


def best_span(raw_comps):
    best = max(raw_comps, key=lambda c: c["logodds"])
    p = best["p"]
    o = float(best["origin"])
    i, j = torch.stack((p.sum(1).argmax(), p.sum(0).argmax())).tolist()
    return o + i * 10, o + max(i + 1, j) * 10


@torch.inference_mode()
def score_pairs(model, hidden_all, mel_all, origins, dur, base, tokens, batch_size, pairs):
    order = sorted(pairs, key=lambda pair: len(tokens[pair[0]][0]))
    results = {}
    for b_pairs in batched(order, batch_size):
        cues, chunks = zip(*b_pairs)
        _, first, inverse = np.unique(chunks, return_index=True, return_inverse=True)
        indices = torch.as_tensor(chunks, device="cuda")
        hidden = hidden_all.index_select(0, indices)
        mel = mel_all.index_select(0, indices)
        valid = torch.tensor([min(1500, math.ceil((dur - origins[k]) / 20)) for k in chunks], device="cuda")
        token_rows = [tokens[c] for c in cues]
        prior = torch.as_tensor(
            np.stack([base[c] + OFFSET - origins[k] for c, k in b_pairs]).astype(np.float32), device="cuda"
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, null, logz = model(hidden, mel, token_rows, valid, prior, first, inverse)
        logodds_tensor = logz.float() - null.float()
        valid_scores = torch.isfinite(logz) & (logz > -5e8)
        logodds = torch.where(valid_scores, logodds_tensor, torch.nan).tolist()
        if not all(map(math.isfinite, logodds)):
            raise FloatingPointError("invalid alignment scores")

        kernels.normalize_scores(logits, logz)
        for bi, (cue, k) in enumerate(b_pairs):
            results[(cue, int(k))] = {
                "p": logits[bi],
                "origin": int(origins[k]),
                "logodds": logodds[bi],
                "duration_ms": dur,
            }
    return results


@torch.inference_mode()
def encode(pcm, encoder, filters, batch):
    origins = np.arange(0, max(1, len(pcm) / 16 - 15000), 15000, dtype=np.int64)
    hidden = torch.empty((len(origins), 1500, encoder.config.d_model), dtype=torch.float16, device="cuda")
    mels = torch.empty((len(origins), 3000, encoder.config.num_mel_bins), dtype=torch.float16, device="cuda")

    window = torch.hann_window(400, device="cuda")
    filters = filters.to("cuda")
    samples = torch.as_tensor(pcm, device="cuda")
    pad = int(origins[-1]) * 16 + 480000 - len(pcm)
    chunks = torch.nn.functional.pad(samples, (0, pad)).unfold(0, 480000, 240000)
    for start in range(0, len(origins), batch):
        rows = slice(start, start + batch)
        spectrum = torch.stft(chunks[rows], 400, 160, window=window, return_complex=True)
        log_mel = (filters @ spectrum[..., :-1].abs().square()).clamp_min_(1e-10).log10_()
        features = torch.maximum(log_mel, log_mel.amax((1, 2), keepdim=True) - 8)
        encoder_batch = ((features + 4) / 4).half()
        mels[rows] = encoder_batch.transpose(1, 2)
        hidden[rows] = encoder(encoder_batch).last_hidden_state

    return hidden, mels, origins


@torch.inference_mode()
def align(model, audio, lines, batch=32):
    if type(batch) is not int or batch < 1:
        raise ValueError("batch must be a positive integer")
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Sequence):
        raise TypeError("pass a sequence of spoken lines")
    if not lines:
        raise ValueError("include at least one spoken line")
    for i, line in enumerate(lines, 1):
        if not isinstance(line, str):
            raise TypeError(f"line {i} must be a string")
        if any(c in line for c in "\t\r\n") or not WORD.search(line):
            raise ValueError(f"expected one spoken line at line {i}")
        if not unicodedata.is_normalized("NFKC", line):
            raise ValueError(f"normalize line {i} to NFKC")
    if not isinstance(audio, np.ndarray) or audio.dtype != np.float32 or audio.ndim != 1 or len(audio) < 320 or not np.isfinite(audio).all():
        raise ValueError("expected at least 20 ms of finite mono 16 kHz float32 audio")
    audio = np.ascontiguousarray(audio)
    duration = len(audio) / 16
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    encoder, model, primary, secondary, words, tokens, mapping = model
    with ThreadPoolExecutor(2) as pool:
        pending = pool.submit(transcript, lines, words, tokens, mapping)
        readings = pool.submit(prepare_text, lines)
        for module in (encoder, model, primary, secondary):
            module.cuda()
        queries, target, owners, boundaries, errors = pending.result()
        acoustic_text = readings.result()
    for i, (_, reading, _) in enumerate(acoustic_text):
        if not reading["words"]:
            errors.setdefault(i, "unsupported text at")
    if errors:
        raise ValueError("; ".join(f"{errors[i]} line {i + 1}" for i in sorted(errors)))
    hidden, mel, origins = encode(audio, encoder, model.filters, batch)
    if batch == 1:
        encoder.cpu()
    base = route(model.router, hidden, duration, target, owners, boundaries, batch)
    spans, evidence = refine(
        model, primary, secondary, audio, hidden, mel, origins, duration, lines, base, queries, acoustic_text, batch
    )
    end_ms = math.floor(duration)
    spans = [(round(start), min(round(end), end_ms)) for start, end in spans]
    if any(not 0 <= start < end for start, end in spans):
        raise ValueError("could not match every line to the audio")
    word_spans = align_words(primary, audio, evidence, acoustic_text, spans, batch)
    output = []
    for line, (start, end), aligned in zip(lines, spans, word_spans):
        if aligned is None:
            spoken = [i for i, c in enumerate(line) if WORD.match(c)]
            aligned = [[spoken[0], spoken[-1] + 1, start, end]]
        output.append({"start": start, "end": end, "words": aligned})
    return output


def refine(
    model,
    primary_model,
    secondary_model,
    raw,
    hidden,
    mel,
    origins,
    duration,
    texts,
    base,
    query_tokens,
    acoustic_text,
    batch,
):
    base = np.clip(base - [370.0, 130.0], 0, duration)

    ready = threading.Condition()
    cancelled = threading.Event()
    evidence = {}
    torch.cuda.synchronize()

    def publish(items):
        with ready:
            evidence.update(items)
            ready.notify_all()

    def run_acoustic():
        with torch.cuda.stream(torch.cuda.Stream()):
            refine_audio(
                primary_model,
                secondary_model,
                raw,
                model.mel_filters,
                acoustic_text,
                base,
                batch=batch,
                publish=publish,
                cancelled=cancelled,
            )

    def cue_evidence(cue):
        if not JAPANESE.search(texts[cue]):
            return None
        with ready:
            ready.wait_for(lambda: cue in evidence or task.done())
            if task.done():
                task.result()
            return evidence[cue]

    with ThreadPoolExecutor(1) as pool:
        task = pool.submit(run_acoustic)
        task.add_done_callback(lambda _: publish(()))
        try:
            spans = score(model, hidden, mel, origins, duration, texts, base, cue_evidence, query_tokens, batch)
        except BaseException:
            cancelled.set()
            raise
        task.result()
        return spans, evidence


def _restrict_component(comp, window, *, start_only):
    lo, hi = window
    origin, step = comp["origin"], 10
    size = len(comp["p"])
    if start_only:
        first = max(0, math.ceil((lo - origin) / step))
        stop = min(size, math.floor((hi - origin) / step))
        if first >= size - 2 or stop <= 0:
            return None
    else:
        first = max(0, math.floor((lo - origin) / step))
        stop = min(size, math.ceil((hi - origin) / step))
        if stop - first < 2:
            return None
    p = comp["p"].clone()
    p[:first] = 0
    p[stop:] = 0
    if not start_only:
        p[:, :first] = 0
        p[:, stop:] = 0
    mass = p.sum().item()
    if mass > (0.005 if start_only else 1e-6):
        return {**comp, "p": p / mass, "logodds": comp["logodds"] + math.log(mass)}
    return None


def score(model, hidden, mel, origins, duration, texts, base, cue_evidence, tokens, batch):
    N = len(texts)
    keys = ["".join(TOKEN_TEXT.findall(text)) for text in texts]
    repeat_groups = [group for group in runs(keys) if len(group) > 1 and keys[group[0]]]
    repeat_cues = {i for g in repeat_groups for i in g}

    selected_list = []
    for cue, (start, end) in enumerate(base):
        selected = None
        if cue not in repeat_cues:
            left_gap = start - base[cue - 1, 1] if cue > 0 else 0
            right_gap = base[cue + 1, 0] - end if cue + 1 < N else 0
            if max(left_gap, right_gap, end - start) < 15000:
                distance = abs(origins + 15000 - (start + end) / 2)
                selected = sorted(distance.argsort(kind="stable")[:2].tolist())
        if selected is None:
            selected = routes(base, origins, cue)
        if cue not in repeat_cues and end - start < 2200 and (cue + 1 == N or base[cue + 1, 0] - start > 5000):
            selected = sorted({k for j in selected for k in (j, j + 1) if k < len(origins)})
        selected_list.append(selected)

    spans = [None] * N

    repeat_candidates = {}

    prefix_collisions = []
    retry_cues = []

    def finish(cue, comps, evidence, covered, span=None, *, constrained=False):
        if span is None:
            chosen = choose(comps, base[cue])
            span = chosen.tolist()
        if not constrained and cue in repeat_cues:
            repeat_candidates[cue] = candidates(comps, span, anchor=base[cue] + OFFSET)
            spans[cue] = span
            return

        if not constrained and evidence is not None:
            recovered = recover_span(span, evidence, covered=covered)
            if recovered is not None:
                span = recovered
        spans[cue] = span

    def decide(cue, raw, *, window=None, start_only=False):
        evidence = cue_evidence(cue)
        reference = best_span(raw) if window is None else (spans[cue] if start_only else window)
        covered = evidence is not None and evidence.primary.covers(reference)
        comps = []
        for original in raw:
            comp = original
            if covered:
                p = blend(original["p"], original["origin"], evidence)
                comp = {**original, "p": p}
            if window is not None:
                comp = _restrict_component(comp, window, start_only=start_only)
                if comp is None:
                    continue
            comps.append(comp)
        if comps:
            finish(cue, comps, evidence, covered, constrained=window is not None)

    def decide_pairs(cues, scored):
        pairs = [[scored[cue, k] for k in selected_list[cue]] for cue in cues]
        offsets = [[c["origin"] for c in pair] for pair in pairs]
        odds = [[c["logodds"] for c in pair] for pair in pairs]
        items = [cue_evidence(cue) for cue in cues]
        p, covered = _blend_pairs(pairs, items)
        choices = choose_batch(p, offsets, odds, duration)
        for i, (cue, span, evidence) in enumerate(zip(cues, choices, items, strict=True)):
            comps = None
            if span is None:
                comps = [dict(c, p=prob) for c, prob in zip(pairs[i], p[i])]
            finish(cue, comps, evidence, covered[i], span)

    def decide_block(c0, c1, scored):
        pending_pairs = {}
        for cue in range(c0, c1):
            raw_comps = [scored[(cue, int(k))] for k in selected_list[cue]]
            count = len(raw_comps)
            if cue not in repeat_cues and 1 <= count <= 4:
                group = pending_pairs.setdefault(count, [])
                group.append(cue)
                if len(group) >= min(24, 2 * batch) // count:
                    decide_pairs(group, scored)
                    group.clear()
            else:
                decide(cue, raw_comps)
            max_lo = max(c["logodds"] for c in raw_comps)
            if max_lo <= 0.0 and cue not in repeat_cues:
                expanded = sorted(
                    {k for j in selected_list[cue] for k in (j - 1, j, j + 1) if 0 <= k < len(origins)}
                )
                if expanded != selected_list[cue]:
                    retry_cues.append((cue, expanded, max_lo))
            if cue > 0:
                t_cur, t_prv = keys[cue], keys[cue - 1]
                if len(t_cur) >= 4 and t_cur != t_prv and t_cur[:4] == t_prv[:4]:
                    prefix_collisions.append(cue)
        for group in pending_pairs.values():
            if group:
                decide_pairs(group, scored)

    decision_stream = torch.cuda.Stream()

    def consume(c0, c1, scored, ready):
        with torch.inference_mode(), torch.cuda.stream(decision_stream):
            decision_stream.wait_event(ready)
            for comp in scored.values():
                comp["p"].record_stream(decision_stream)
            decide_block(c0, c1, scored)

    evaluate = partial(score_pairs, model, hidden, mel, origins, duration, base, tokens, 2 * batch)
    pending = deque()
    with ThreadPoolExecutor(max_workers=1) as pool:
        for c0 in range(0, N, batch):
            if len(pending) == 2:
                pending.popleft().result()
            c1 = min(N, c0 + batch)
            scored = evaluate((cue, k) for cue in range(c0, c1) for k in selected_list[cue])
            ready = torch.cuda.current_stream().record_event()
            pending.append(pool.submit(consume, c0, c1, scored, ready))
            del scored
        for future in pending:
            future.result()

    retry_size = max(1, batch // 2)
    for retry_group in batched(retry_cues, retry_size):
        r_scored = evaluate((cue, k) for cue, exp, _ in retry_group for k in exp)
        for cue, exp, prev_max_lo in retry_group:
            raw_e = [r_scored[(cue, int(k))] for k in exp]
            if max(c["logodds"] for c in raw_e) > prev_max_lo:
                decide(cue, raw_e)
        del raw_e, r_scored

    for group in repeat_groups:
        revised = solve(
            [repeat_candidates[i] for i in group],
            base[group],
        )
        for i, span in zip(group, revised):
            spans[i] = span

    for cue in prefix_collisions:
        prev_start, prev_end = spans[cue - 1][0], spans[cue - 1][1]
        if spans[cue][0] < prev_end - 250.0 and base[cue][0] >= prev_start + 400.0:
            expanded = sorted({k for j in selected_list[cue] for k in (j, j + 1) if k < len(origins)})
            f_scored = evaluate((cue, k) for k in expanded)
            decide(
                cue,
                [f_scored[cue, k] for k in expanded],
                window=(prev_end - 100.0, prev_end + 8000.0),
                start_only=True,
            )
            del f_scored

    for cue in range(N):
        lo = spans[cue - 1][0] - 1500.0 if cue > 0 else 0.0
        hi = spans[cue + 1][1] + 1500.0 if cue + 1 < N else float(duration)
        if hi <= lo + 200.0:
            continue
        if spans[cue][1] < lo or spans[cue][0] > hi:
            cov = np.flatnonzero((origins <= hi) & (origins + 30000 >= lo)).tolist()
            if not cov:
                continue
            r_scored = evaluate((cue, k) for k in cov)
            decide(cue, [r_scored[cue, k] for k in cov], window=(lo, hi))
            del r_scored

    return spans

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .kernels import span_scores


class Projection(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.empty(8, 1280))
        self.b = nn.Parameter(torch.empty(1280, 8))

    def forward(self, x):
        return self.base(x) + (x @ self.a.T @ self.b.T).to(x.dtype)


class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(1280)
        self.projection = nn.Sequential(nn.Linear(1280, 384), nn.GELU())
        self.temporal = nn.ModuleList(
            nn.Conv1d(384, 384, 3, padding=d, dilation=d, groups=384) for d in (2, 8, 32)
        )
        self.output = nn.Linear(384, 1280)
        self.register_buffer("ctc_weight", torch.empty(15082, 1280))
        self.register_buffer("ctc_bias", torch.empty(15082))

    def forward(self, hidden):
        x = self.projection(self.norm(hidden))
        for layer in self.temporal:
            x = x + F.gelu(layer(x.transpose(1, 2)).transpose(1, 2))
        x = self.output(x)
        with torch.autocast("cuda", enabled=False):
            return F.linear(x.float(), self.ctc_weight, self.ctc_bias).log_softmax(-1)


def upsample_twice(x):
    midpoint = (x[..., :-1] + x[..., 1:]) * 0.5
    odd = torch.cat((midpoint, x[..., -1:]), -1)
    return torch.stack((x, odd), -1).flatten(-2)


def anchor_bias(logits, prior, gate, mask):
    with torch.autocast("cuda", enabled=False):
        times = torch.arange(logits.shape[-1], device=logits.device) * 20
        distance = (prior[:, 0, None] - 500 - times).clamp_min(0) + (times - prior[:, 1, None] - 500).clamp_min(0)
        nearby = distance == 0
        probability = (logits.softmax(-1) * mask[:, None, :, None]).sum((1, 2)) / (logits.shape[1] * mask.sum(1))[
            :, None
        ]
        mass = (probability * nearby).sum(-1)
        evidence = ((mass + 1e-4) / (nearby.float().mean(-1) + 1e-4)).log().clamp(-8, 8)
        return -(distance / 500).clamp_max(4) * (1 + gate(evidence[:, None])).clamp(0, 1)


def conv_stack(inputs, outputs, *dilations):
    layers = []
    for d in dilations:
        layers.extend([nn.Conv1d(inputs, 128, 5, padding=2 * d, dilation=d), nn.GroupNorm(8, 128), nn.GELU()])
        inputs = 128
    return nn.Sequential(*layers, nn.Conv1d(inputs, outputs, 1))


class Boundary(nn.Module):
    def __init__(self):
        super().__init__()
        self.audio = nn.Sequential(nn.Conv1d(240, 128, 5, padding=4, dilation=2), nn.GroupNorm(8, 128), nn.GELU())
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(128, 128, 5, padding=2 * d, dilation=d, groups=128),
                nn.Conv1d(128, 128, 1),
                nn.GroupNorm(8, 128),
                nn.GELU(),
            )
            for d in (2, 4, 8)
        )
        self.roles = nn.Embedding(2, 128)
        self.query = nn.Sequential(nn.Linear(128, 128), nn.LayerNorm(128), nn.GELU())
        self.key = nn.Conv1d(128, 128, 1)
        self.score = nn.Sequential(nn.Conv1d(256, 64, 1), nn.GELU(), nn.Conv1d(64, 1, 1))
        self.conditional_end = nn.Sequential(nn.Conv1d(256, 64, 1), nn.GELU(), nn.Conv1d(64, 1, 1))
        self.span_projection = nn.Conv1d(256, 32, 1)
        self.coupling = nn.Parameter(torch.empty(32, 32))
        self.null = nn.Linear(512, 1)
        self.duration = nn.Linear(128, 2)
        self.duration_scale = nn.Parameter(torch.empty(()))
        self.prior_gate = nn.Linear(1, 1)
        self.bridge = conv_stack(208, 128, 1, 1)
        self.post_text_conv = conv_stack(256, 1, 1, 2)
        self.end_conv = conv_stack(418, 1, 1, 2, 4)
        self.edge_conv = conv_stack(501, 1, 1, 2, 4, 8)
        self.context_proj = nn.Sequential(
            nn.Conv1d(62, 128, 1), nn.GroupNorm(8, 128), nn.GELU(), nn.Conv1d(128, 128, 1)
        )

    def forward(self, features, query, valid, context):
        batch, _, frames = features.shape
        x = self.audio(features)
        roles = self.roles.weight
        x = (x[:, None] + roles[None, :, :, None]).flatten(0, 1)
        x = x + self.context_proj(context.float()).repeat_interleave(2, dim=0)
        for block in self.blocks:
            x = x + block(x)
        mel = features[:, 128:208].float()
        diff = mel - F.pad(mel[:, :, :-1], (1, 0))
        x = x + self.bridge(torch.cat((x, diff.repeat_interleave(2, dim=0)), 1))
        text = self.query(query).repeat_interleave(2, dim=0)
        attention = torch.bmm(self.key(x).transpose(1, 2), text.transpose(1, 2)).float() / math.sqrt(128)
        attended = torch.bmm(attention.softmax(-1).to(text.dtype), text).transpose(1, 2)
        joined = torch.cat((x, attended), 1)
        density = self.score(joined)[:, 0].float()
        density += 3 * torch.tanh(self.post_text_conv(joined)[:, 0].float() / 3)
        energy = mel.mean(1, keepdim=True)
        acoustic = torch.cat(
            (
                mel,
                diff.relu(),
                (-diff).relu(),
                energy,
                energy - F.pad(energy[:, :, :-1], (1, 0)),
                mel.std(1, keepdim=True),
            ),
            1,
        )
        mask = torch.arange(frames, device=valid.device)[None] < valid[:, None]

        def distribution(scores, mask):
            lp = scores.masked_fill(~mask, -1e9).log_softmax(-1)
            return lp.exp().masked_fill(~mask, 0)[:, None], (lp.clamp(-12, 0) / 12).masked_fill(~mask, -1)[:, None]

        edges = torch.cat(
            (
                joined.float(),
                acoustic.repeat_interleave(2, dim=0),
                *distribution(density, mask.repeat_interleave(2, dim=0)),
            ),
            1,
        )
        density = (density + 4 * torch.tanh(self.edge_conv(edges)[:, 0].float() / 4)).reshape(batch, 2, frames)
        embedding = self.span_projection(joined).float().reshape(batch, 2, 32, frames)
        joined = joined.reshape(batch, 2, 256, frames)
        end = joined[:, 1]
        inputs = torch.cat((end.float(), mel, diff, *distribution(density[:, 1], mask)), 1)
        delta = 2 * torch.tanh(self.conditional_end(end)[:, 0].float() / 2) + torch.tanh(
            self.end_conv(inputs)[:, 0].float()
        )
        mean, spread = self.duration(query[:, 2]).float().unbind(-1)
        pooled = joined.mean(1)
        null = self.null(torch.cat((pooled.mean(-1), pooled.amax(-1)), -1)).float()[:, 0] + 2 * math.log(frames)
        correlation = torch.einsum(
            "bci,cd,bdj->bij", embedding[:, 0], self.coupling.float(), embedding[:, 1]
        ) / math.sqrt(32)
        parts = {"density": density, "mean": mean, "spread": F.softplus(spread) + 0.2, "valid": valid}
        scores, logz = span_scores(correlation, parts, F.softplus(self.duration_scale), delta)
        return scores, null, logz


class Alignment(nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder
        for layer in decoder.layers:
            for attn, names in (
                (layer.self_attn, ("q_proj", "v_proj")),
                (layer.encoder_attn, ("q_proj", "k_proj", "v_proj", "out_proj")),
            ):
                for name in names:
                    setattr(attn, name, Projection(getattr(attn, name)))
        self.boundary = Boundary()
        self.router = Router()
        self.register_buffer("matrix", torch.empty(1280, 128))
        self.register_buffer("filters", torch.empty(80, 201))
        self.register_buffer("mel_filters", torch.empty(80, 201))
        self.register_buffer("token_ids", torch.empty(15081, dtype=torch.int32))
        self.heads = [(8, 8), (10, 3), (4, 11), (9, 18), (18, 14), (11, 16), (20, 16), (15, 4), (5, 16), (9, 16)]
        self.selected = {layer: [h for i, h in self.heads if i == layer] for layer, _ in self.heads}
        self.order = [(i, self.selected[i].index(h)) for i, h in self.heads]

    def capture(self, layer, module, q, k):
        batch = len(self.row_lengths)
        q = q * module.scaling
        q = q.reshape(batch, -1, module.num_heads, module.head_dim).transpose(1, 2)
        k = k.reshape(batch, -1, module.num_heads, module.head_dim).transpose(1, 2)
        selected = self.selected[layer]

        first, counts = self.capture_rows

        prev_starts, row_lens = self.capture_spans
        c_max = self.capture_span_width
        c_positions = torch.arange(c_max, device=q.device)
        slice_indices = (prev_starts[:, None] + c_positions[None]).clamp_max(q.shape[2] - 1)
        q_slice = q[:, selected].gather(
            2, slice_indices[:, None, :, None].expand(-1, len(selected), -1, module.head_dim)
        )
        logits_slice = (q_slice @ k[:, selected].transpose(-1, -2)).float()
        count_max = self.capture_cue_width + 1
        positions = torch.arange(count_max, device=q.device)
        cue_in_slice = (first - prev_starts)[:, None] + positions[None]
        cue_logits = logits_slice.gather(
            2,
            cue_in_slice.clamp_max(c_max - 1)[:, None, :, None].expand(
                -1, len(selected), -1, logits_slice.shape[-1]
            ),
        )
        cue_logits = (
            cue_logits
            + anchor_bias(
                cue_logits, self.active_prior, self.boundary.prior_gate, positions[None] < counts[:, None]
            )[:, None, None]
        )
        attention = cue_logits.softmax(-1)
        last = attention.gather(2, (counts - 1)[:, None, None, None].expand(-1, len(selected), 1, k.shape[2]))[
            :, :, 0
        ]
        mask = positions[None] < counts[:, None]
        mean = (attention * mask[:, None, :, None]).sum(2) / counts[:, None, None]
        self.captured[layer] = torch.stack((attention[:, :, 0], last, mean), 2)
        self.capture_context(layer, logits_slice.softmax(-1), attention, first, counts, prev_starts, row_lens)

    def capture_context(self, layer, attn_slice, attn_cue, firsts, counts, prev_starts, row_lens):
        device = attn_slice.device
        B, H, C, T = attn_slice.shape
        first, count = firsts, counts
        prev_start, row_len = prev_starts, row_lens
        rel_post = torch.minimum(first + count, row_len - 1) - first

        out = attn_slice.new_zeros((B, H, 6, T))
        out[:, :, 0] = attn_cue.gather(2, rel_post[:, None, None, None].expand(-1, H, 1, T))[:, :, 0]
        maxn = self.capture_post_width
        pos = torch.arange(maxn, device=device)
        legal = pos[None, :] <= rel_post[:, None]

        out[:, :, 1] = attn_cue[:, :, :maxn].masked_fill(~legal[:, None, :, None], 0.0).amax(dim=2)

        has_prev = first > prev_start
        prev_len = first - prev_start
        idx2 = (first - 1 - prev_start).clamp_min(0)
        ch2 = attn_slice.gather(2, idx2[:, None, None, None].expand(-1, H, 1, T))[:, :, 0]
        pos_c = torch.arange(C, device=device)
        prev_mask = pos_c[None, :] < prev_len[:, None]
        ch3 = (attn_slice * prev_mask[:, None, :, None]).sum(2) / prev_len.clamp_min(1)[:, None, None]

        next_start = first + count + 1 - prev_start
        next_end = row_len - prev_start
        has_next = first + count + 1 < row_len
        idx4 = next_start.clamp(0, C - 1)
        ch4 = attn_slice.gather(2, idx4[:, None, None, None].expand(-1, H, 1, T))[:, :, 0]
        next_len = next_end - next_start
        next_mask = (pos_c[None, :] >= next_start[:, None]) & (pos_c[None, :] < next_end[:, None])
        ch5 = (attn_slice * next_mask[:, None, :, None]).sum(2) / next_len.clamp_min(1)[:, None, None]

        out[:, :, 2] = torch.where(has_prev[:, None, None], ch2, out[:, :, 2])
        out[:, :, 3] = torch.where(has_prev[:, None, None], ch3, out[:, :, 3])
        out[:, :, 4] = torch.where(has_next[:, None, None], ch4, out[:, :, 4])
        out[:, :, 5] = torch.where(has_next[:, None, None], ch5, out[:, :, 5])
        self.captured_rich[layer] = out

    def forward(self, hidden, mel, token_rows, valid, prior, first_rows, chunk_rows):
        self.active_prior = prior
        self.row_lengths = [len(row[0]) for row in token_rows]
        maximum = max(self.row_lengths)
        ids = torch.tensor([row[0] + [0] * (maximum - len(row[0])) for row in token_rows], device=hidden.device)
        self.captured, self.captured_rich = {}, {}
        self.capture_rows = torch.tensor(
            [(first, count) for _, first, count in token_rows], device=hidden.device
        ).T
        self.capture_cue_width = max(count for _, _, count in token_rows)
        spans = [(tokens.index(50363), len(tokens)) for tokens, _, _ in token_rows]
        self.capture_spans = torch.tensor(spans, device=hidden.device).T
        self.capture_span_width = max(end - start for start, end in spans)
        self.capture_post_width = self.capture_cue_width + 1
        last_hidden = decode(self, ids, hidden, first_rows, chunk_rows)
        hidden = hidden.float()
        normalized = hidden / (hidden.square().mean(-1, keepdim=True) + 1e-6).sqrt()
        semantic = upsample_twice((normalized @ self.matrix).transpose(1, 2))
        valid = valid * 2
        frames = semantic.shape[-1]
        batch = len(token_rows)

        def ordered(values):
            return upsample_twice(
                torch.stack([values[layer][:, head] for layer, head in self.order], 1).flatten(1, 2)
            )

        summaries = ordered(self.captured)
        firsts, counts = self.capture_rows
        cmax = self.capture_cue_width
        pos = torch.arange(cmax, device=hidden.device)
        seq_len = last_hidden.shape[1]
        idx = (firsts[:, None] + pos[None]).clamp_max(seq_len - 1)
        width = last_hidden.shape[-1]
        ctx = last_hidden.gather(1, idx[:, :, None].expand(-1, -1, width)).float()
        mask = pos[None, :] < counts[:, None]
        ctxm = ctx * mask[:, :, None]
        three = torch.minimum(counts, torch.full_like(counts, 3))
        m0 = pos[None, :] < three[:, None]
        first_mean = (ctx * m0[:, :, None]).sum(1) / three.float()[:, None]
        start1 = (counts - 3).clamp_min(0)
        m1 = (pos[None, :] >= start1[:, None]) & mask
        last_mean = (ctx * m1[:, :, None]).sum(1) / three.float()[:, None]
        full_mean = ctxm.sum(1) / counts.float()[:, None]
        query = torch.stack((first_mean, last_mean, full_mean), 1)
        queries = (query / (query.square().mean(-1, keepdim=True) + 1e-6).sqrt()) @ self.matrix
        valid_ch = (torch.arange(frames, device=hidden.device)[None] < valid[:, None]).float()[:, None]
        lin = torch.linspace(-1, 1, frames, device=hidden.device)[None, None].expand(batch, 1, frames)
        features = torch.cat(
            (semantic, mel.transpose(1, 2), summaries.clamp_min(1e-8).log() / 8, valid_ch, lin), 1
        )
        rc = ordered(self.captured_rich)
        rc = torch.where(rc > 0, rc.clamp_min(1e-8).log() / 8, 0.0)
        start, end = self.capture_spans
        neighbors = (
            torch.stack((firsts > start, firsts + counts + 1 < end), 1).float()[:, :, None].expand(-1, -1, frames)
        )
        return self.boundary(features, queries, valid, torch.cat((rc, neighbors), 1))


def decode(model, ids, hidden, first_rows, chunk_rows):
    decoder = model.decoder
    batch, width = ids.shape
    device = ids.device
    lengths = np.asarray(model.row_lengths)
    offsets = np.r_[0, np.cumsum(lengths)]
    positions = np.arange(width)
    row, position = np.nonzero(positions < lengths[:, None])
    token_order = torch.as_tensor(row * width + position, device=device)
    to_padded = offsets[:-1, None] + np.minimum(positions, lengths[:, None] - 1)
    padded = torch.as_tensor(to_padded.ravel(), device=device)
    cu_text = torch.as_tensor(offsets, dtype=torch.int32, device=device)
    ids_flat = ids.flatten().index_select(0, token_order)
    position = torch.as_tensor(position, device=device)
    states = decoder.embed_tokens(ids_flat) + decoder.embed_positions.weight[position]

    key_frames, channels = hidden.shape[1:]
    heads = decoder.config.decoder_attention_heads
    head_dim = channels // heads
    unique = hidden.index_select(0, torch.as_tensor(first_rows, device=device)).bfloat16()
    chunks = len(first_rows)
    grouped_lengths = np.zeros(chunks, dtype=np.int32)
    np.add.at(grouped_lengths, chunk_rows, lengths)
    group_order = np.argsort(chunk_rows[row], kind="stable")
    group = torch.as_tensor(group_order, device=device)
    ungroup = torch.as_tensor(np.argsort(group_order), device=device)
    chunk_index = torch.as_tensor(chunk_rows, device=device)
    max_group = int(grouped_lengths.max())
    cu_group = torch.as_tensor(np.r_[0, grouped_lengths.cumsum()], dtype=torch.int32, device=device)
    cu_audio = torch.arange(0, (chunks + 1) * key_frames, key_frames, dtype=torch.int32, device=device)

    def attend(q, k, v, cu_query, cu_key, max_query, max_key, causal):
        return torch.ops.aten._flash_attention_forward(
            q.reshape(-1, heads, head_dim).bfloat16(),
            k.reshape(-1, heads, head_dim).bfloat16(),
            v.reshape(-1, heads, head_dim).bfloat16(),
            cu_query,
            cu_key,
            max_query,
            max_key,
            0.0,
            causal,
            False,
            scale=1.0,
        )[0].flatten(1)

    for index, layer in enumerate(decoder.layers):
        attn = layer.self_attn
        x = layer.self_attn_layer_norm(states)
        q = attn.q_proj(x) * attn.scaling
        update = attend(q, attn.k_proj(x), attn.v_proj(x), cu_text, cu_text, width, width, True)
        states = states + attn.out_proj(update)

        attn = layer.encoder_attn
        x = layer.encoder_attn_layer_norm(states)
        raw_q = attn.q_proj(x)
        q = (raw_q * attn.scaling).index_select(0, group)
        k, v = attn.k_proj(unique), attn.v_proj(unique)
        update = attend(q, k, v, cu_group, cu_audio, max_group, key_frames, False)
        states = states + attn.out_proj(update.index_select(0, ungroup))
        if index in model.selected:
            queries = raw_q.index_select(0, padded).reshape(batch, width, channels)
            model.capture(index, attn, queries, k.index_select(0, chunk_index))
        states = states + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(states))))

    return decoder.layer_norm(states).index_select(0, padded).reshape(batch, width, channels)

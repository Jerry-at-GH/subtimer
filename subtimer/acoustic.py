import math
import re
import unicodedata
from itertools import batched, pairwise
from typing import NamedTuple

import numpy as np
import pyopenjtalk
import torch
from torch import nn
from torch.nn import functional as F
from torchaudio.functional import forced_align
from transformers.utils.auto_docstring import HARDCODED_CONFIG_FOR_MODELS

HARDCODED_CONFIG_FOR_MODELS.setdefault("parakeet", "ParakeetEncoderConfig")
from transformers import ParakeetEncoder, ParakeetEncoderConfig

SR = 16000


def signal_features(x: torch.Tensor) -> torch.Tensor:
    hop, win = 160, 400
    device = x.device
    n = x.numel() // hop
    pad = F.pad(x[None], (win // 2, win // 2), mode="reflect")[0]
    frames = pad.unfold(0, win, hop)[:n]

    window = torch.as_tensor(np.hanning(win).astype(np.float32), device=device)
    values = torch.cat([_measure(block, window) for block in frames.split(65536)], dim=1)
    log_rms, low, mid, high, flatness, zcr, hnr, log_f0 = values

    def normalized(v):
        return (v - v.mean()) / (v.std(unbiased=False) + 1e-5)

    def delta(v):
        return torch.diff(v, prepend=v[:1])

    onset = delta(log_rms)
    return torch.stack(
        [
            normalized(log_rms),
            onset,
            onset.relu(),
            (-onset).relu(),
            normalized(low),
            normalized(mid),
            normalized(high),
            delta(low),
            delta(mid),
            delta(high),
            flatness,
            zcr,
            hnr,
            delta(hnr),
            log_f0,
            delta(log_f0) * (hnr > 0.25),
        ],
        dim=-1,
    ).clamp_(-10, 10)


def _measure(frames, window):
    rms = torch.sqrt((frames**2).mean(-1) + 1e-10)
    log_rms = torch.log(rms + 1e-5)
    spec = torch.fft.rfft(frames * window[None], n=512, dim=-1)
    power = spec.real**2 + spec.imag**2 + 1e-10

    def band(lo: int, hi: int):
        return torch.log(power[:, lo:hi].mean(-1) + 1e-10)

    p_sub = power[:, 3:240]
    flatness = torch.exp(torch.log(p_sub).mean(-1)) / (p_sub.mean(-1) + 1e-10)
    zcr = ((frames[:, 1:] * frames[:, :-1]) < 0).float().mean(-1)

    ac = torch.fft.irfft(power, n=512, dim=-1)[:, :201]
    ac_norm = ac[:, 32:201] / (ac[:, :1] + 1e-10)
    peak_idx = ac_norm.argmax(-1)
    hnr = torch.clamp(ac_norm.gather(1, peak_idx[:, None])[:, 0], 0.0, 1.0)
    voiced = (hnr > 0.25).float()
    log_f0 = torch.log(SR / (peak_idx + 32).float() / 200.0) * voiced
    return torch.stack([log_rms, band(3, 13), band(13, 80), band(80, 240), flatness, zcr, hnr, log_f0])


class Residual(nn.Module):
    def __init__(self, ch, dilation):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(8, ch),
            nn.GELU(),
            nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(8, ch),
        )

    def forward(self, x):
        return F.gelu(x + self.net(x))


PAUSES = re.compile(r"[\s♪♫♬♩★☆●○◆◇■□▲△▼▽※†‡→←↑↓「」『』【】《》〈〉（）()\[\]\"'`…・―—─－～~]+")
KANA = {
    c: i
    for i, c in enumerate(
        "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをんがぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽぁぃぅぇぉっゃゅょゎー",
        1,
    )
}
KANA.update({chr(ord(c) + 96): i for c, i in KANA.items() if c != "ー"})
PHONES = {
    p: i for i, p in enumerate(["A", "E", "I", "N", "O", "U", "a", "b", "by", "ch", "cl", "d", "dy", "e", "f", "g", "gy", "h", "hy", "i", "j", "k", "ky", "m", "my", "n", "ny", "o", "p", "py", "r", "ry", "s", "sh", "t", "ts", "ty", "u", "v", "w", "y", "z"], 1)
}
LETTERS = dict(
    zip(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        ["エー", "ビー", "シー", "ディー", "イー", "エフ", "ジー", "エイチ", "アイ", "ジェー", "ケー", "エル", "エム", "エヌ", "オー", "ピー", "キュー", "アール", "エス", "ティー", "ユー", "ブイ", "ダブリュー", "エックス", "ワイ", "ゼット"],
        strict=True,
    )
)


def kana_ids(text):
    text = unicodedata.normalize("NFKC", text.replace("’", ""))
    return [KANA[k] for c in text for k in LETTERS.get(c.upper(), c) if k in KANA]


def pronunciation(source, jtalk):
    spaced = PAUSES.sub(" ", source)
    text = spaced.strip(" 、。!?:;-")
    if not text:
        return {"phone": [], "kana": [], "words": []}
    words, morphs = pyopenjtalk.run_frontend_detailed(text, jtalk=jtalk)
    phones = jtalk.extract_phonemes(words)
    kana = []
    result = {"phone": [PHONES[p] for p in phones if p in PHONES], "kana": kana, "words": []}
    offset = spaced.index(text)
    cursor, spans = offset, []
    direct = spaced == source
    for word in words:
        surface = word["string"]
        ids = kana_ids(surface if word["pos"] == "記号" else word["pron"])
        if direct:
            surface = unicodedata.normalize("NFKC", surface)
            if not source.startswith(surface, cursor) or surface.isdigit() or word["pron"].startswith("ー"):
                direct = False
            else:
                if ids:
                    spans.append([cursor, cursor + len(surface), len(kana)])
                cursor += len(surface)
                while cursor < len(source) and source[cursor] == " ":
                    cursor += 1
        kana.extend(ids)
    if not kana:
        return result
    if direct and cursor == offset + len(text):
        result["words"] = spans
        return result
    try:
        mapping = pyopenjtalk.make_phoneme_mapping(words, morphs, caller_text=text, jtalk=jtalk)
    except (ValueError, RuntimeError):
        return result
    offsets = list(range(len(source) + 1))
    for match in reversed(list(PAUSES.finditer(source))):
        del offsets[match.start() + 1 : match.end()]
    spans, reading = [], []
    for word in mapping:
        ids = kana_ids(word["surface"] if word["pos"] == "記号" else word["pron"])
        if not ids:
            continue
        a, b = word["char_span"]
        if a == b:
            if not spans:
                return result
        else:
            start, end = offsets[offset + a], offsets[offset + b]
            if spans and start < spans[-1][1]:
                return result
            if spans and start == spans[-1][1] and source[start - 1:start + 1].isdigit():
                spans[-1][1] = end
            else:
                spans.append([start, end, len(reading)])
        reading.extend(ids)
    if reading == kana:
        result["words"] = spans
    return result


class Activity(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(259, 192, kernel_size=5, padding=2),
            nn.GroupNorm(8, 192),
            nn.SiLU(),
            nn.Conv1d(192, 192, kernel_size=3, padding=1),
            nn.GroupNorm(8, 192),
            nn.SiLU(),
        )
        self.gru = nn.GRU(192, 128, num_layers=2, batch_first=True, bidirectional=True)
        self.out = nn.Linear(256, 1)

    def forward(self, features, log_probs):
        p = log_probs.exp()
        entropy = -(p * log_probs).sum(-1) / math.log(p.shape[-1])
        stats = torch.stack((p[..., 0], p[..., 1:].amax(-1), entropy), dim=1)
        h = self.conv(torch.cat((features.float(), stats), dim=1)).transpose(1, 2)
        h, _ = self.gru(h)
        return self.out(h).sigmoid().squeeze(-1)


class Acoustic(nn.Module):
    def __init__(self, bins):
        super().__init__()
        self.primary = bins == 80
        self.register_buffer("filters", torch.empty((80, 257) if self.primary else (257, 128)))
        config = ParakeetEncoderConfig(
            num_mel_bins=bins,
            num_hidden_layers=24,
            hidden_size=1024,
            intermediate_size=4096,
            num_attention_heads=8,
            num_key_value_heads=8,
            conv_kernel_size=9,
            subsampling_factor=8,
            subsampling_conv_channels=256,
            subsampling_conv_kernel_size=3,
            subsampling_conv_stride=2,
            attention_bias=False,
            scale_input=not self.primary,
        )
        self.encoder = ParakeetEncoder(config)
        if self.primary:
            for layer in self.encoder.layers:
                layer.conv.norm = nn.LayerNorm(1024)
                for conv in (layer.conv.pointwise_conv1, layer.conv.pointwise_conv2, layer.conv.depthwise_conv):
                    conv.bias = None
        self.activity = Activity()
        d_model = 256
        self.frame_projection = nn.Sequential(
            nn.Conv1d(1024, 256, 3, padding=1),
            nn.GroupNorm(8, 256),
            nn.GELU(),
        )
        self.kana_head = nn.Linear(256, 83)
        self.phoneme_head = nn.Linear(256, 43)

        self.phone_embedding = nn.Embedding(43, 128, padding_idx=0)
        self.phone_role = nn.Embedding(3, 128)
        self.phone_encoder = nn.GRU(128, 128, num_layers=2, batch_first=True, bidirectional=True)
        self.start_query = nn.Linear(256, d_model)
        self.end_query = nn.Linear(256, d_model)

        self.audio_proj = nn.Sequential(nn.Conv1d(1024, 256, 1), nn.GroupNorm(8, 256), nn.GELU())
        self.mel_proj = nn.Sequential(nn.Conv1d(160, 128, 5, padding=2), nn.GroupNorm(8, 128), nn.GELU())
        self.in_proj = nn.Sequential(
            nn.Conv1d(256 + 128 + 16 + 16 + 4, d_model, 1), nn.GroupNorm(8, d_model), nn.GELU()
        )
        self.blocks = nn.Sequential(*(Residual(d_model, d) for d in (1, 2, 4, 8, 16, 1)))
        self.voice_head = nn.Sequential(nn.Conv1d(d_model, 64, 3, padding=1), nn.GELU(), nn.Conv1d(64, 2, 1))
        self.start_head = nn.Conv1d(d_model + 4, 1, 1)
        self.end_head = nn.Conv1d(d_model + 4, 1, 1)
        self.start_projection = nn.Conv1d(d_model, 48, 1)
        self.end_projection = nn.Conv1d(d_model, 48, 1)
        self.duration_head = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, 1))
        self.signal_head = nn.Sequential(
            nn.Conv1d(16 + 2, 48, 5, padding=2),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv1d(48, 2, 3, padding=1),
        )

        self.neighbor_head = nn.Sequential(
            nn.Conv1d(d_model + 6, 64, 5, padding=2),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv1d(64, 2, 3, padding=1),
        )

    def queries(self, toks, device):
        present = torch.tensor([bool(t["kana"] or t["phone"]) for _, t, _ in toks], device=device)[:, None]
        start, end = self._encode_text_queries(toks, device, context=False)
        start = F.pad(start * present, (0, 0, 1, 1))
        end = F.pad(end * present, (0, 0, 1, 1))
        qs, qe = self._encode_text_queries(toks, device, context=True)
        return torch.stack((qs, qe, start[:-2], start[2:], end[:-2], end[2:]), dim=1)

    def _neighbor_edge_delta(self, h, h_n, sim_s, sim_e, neighbors):
        pqs, nqs, pqe, nqe = neighbors
        sim_ps = torch.einsum("bc,bct->bt", F.normalize(pqs.float(), dim=-1), h_n) * 4.0
        sim_pe = torch.einsum("bc,bct->bt", F.normalize(pqe.float(), dim=-1), h_n) * 4.0
        sim_ns = torch.einsum("bc,bct->bt", F.normalize(nqs.float(), dim=-1), h_n) * 4.0
        sim_ne = torch.einsum("bc,bct->bt", F.normalize(nqe.float(), dim=-1), h_n) * 4.0
        nbr_sim = torch.stack([sim_ps, sim_pe, sim_ns, sim_ne, sim_s - sim_pe, sim_e - sim_ns], dim=1).to(h.dtype)
        nbr_d = self.neighbor_head(torch.cat([h, nbr_sim], dim=1))
        return nbr_d[:, 0].float(), nbr_d[:, 1].float()

    @staticmethod
    def _upsample_exact(x_bct: torch.Tensor, target_len: int, src_ms: float, dst_ms: float):
        T_src = x_bct.shape[-1]
        pos = (torch.arange(target_len, device=x_bct.device, dtype=torch.float32) * dst_ms) / src_ms
        idx0 = pos.floor().long().clamp(0, T_src - 1)
        idx1 = (idx0 + 1).clamp(0, T_src - 1)
        frac = (pos - idx0.float()).clamp(0.0, 1.0)[None, None, :]
        return x_bct[:, :, idx0] * (1.0 - frac) + x_bct[:, :, idx1] * frac

    @staticmethod
    def _batched_ctc_feats(lp, toks, key):
        batch, frames, vocab = lp.shape
        groups = []
        for prev, line, nxt in toks:
            curr = line[key]
            groups.extend(
                sorted({i for i in ids if 0 < i < vocab})
                for ids in (curr, curr[:3], curr[-3:], prev[key][-4:], nxt[key][:4])
            )
        width = max(1, max(map(len, groups)))

        ids = torch.tensor([g + [vocab] * (width - len(g)) for g in groups], device=lp.device)
        ids = ids.reshape(batch, 1, 5 * width).expand(-1, frames, -1)
        p = lp.exp()
        selected = F.pad(p, (0, 1)).gather(2, ids).reshape(batch, frames, 5, width)
        curr, head, tail, prev, nxt = selected.sum(-1).unbind(-1)
        speech = 1.0 - p[:, :, 0]
        delta = speech - F.pad(speech[:, :-1], (1, 0))
        return torch.stack((speech, delta, curr, selected[:, :, 0].amax(-1), head, tail, prev, nxt), dim=1)

    def _encode_text_queries(self, toks, device, *, context):
        rows, starts, ends = [], [], []
        for before, line, after in toks:
            prev = before["phone"][-6:] if context else []
            curr = line["phone"] or [1]
            nxt = after["phone"][:6] if context else []
            starts.append(len(prev))
            ends.append(len(prev) + len(curr) - 1)
            rows.append([(token, role) for role, group in enumerate((prev, curr, nxt)) for token in group])
        lengths = list(map(len, rows))
        width = max(lengths)
        padded = [row + [(0, 0)] * (width - len(row)) for row in rows]
        ids, roles = torch.tensor(padded, device=device).unbind(-1)
        x = self.phone_embedding(ids) + self.phone_role(roles)
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        output, _ = self.phone_encoder(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True)
        batch = torch.arange(len(rows), device=device)
        return self.start_query(h[batch, starts]), self.end_query(h[batch, ends])

    def _duration_bias(self, frames, n_mora):
        offsets = torch.arange(frames, device=n_mora.device)
        log_d = (offsets.clamp_min(1).float() * 10.0 / 1000.0).log()
        log_m = n_mora.float().clamp_min(1.0).log()
        log_d, log_m = torch.broadcast_tensors(log_d[None, :], log_m[:, None])
        features = torch.stack((log_d, log_m, log_d - log_m), dim=-1)
        by_lag = self.duration_head(features).squeeze(-1)
        lag = offsets[None, :] - offsets[:, None]
        return by_lag[:, lag.clamp_min(0)], lag < 2

    def encode(self, samples, lengths):
        pre = torch.cat((samples[:, :1], samples[:, 1:] - 0.97 * samples[:, :-1]), 1)
        if not self.primary:
            pre.masked_fill_(torch.arange(pre.size(1), device=pre.device)[None] >= lengths[:, None] * 160, 0)
        window = torch.hann_window(400, periodic=False, device=pre.device)
        spec = torch.stft(pre, 512, 160, 400, window, pad_mode="constant", return_complex=True)
        if self.primary:
            power = torch.view_as_real(spec).square().sum(-1).sqrt().square()
            mel = (self.filters @ power).transpose(1, 2)
        else:
            mel = (spec.real.square() + spec.imag.square()).transpose(1, 2) @ self.filters
        mel = (mel + 2**-24).log()
        mask = torch.arange(mel.size(1), device=mel.device)[None] < lengths[:, None]
        mean = (mel * mask[:, :, None]).sum(1, keepdim=True) / lengths[:, None, None]
        centered = (mel - mean) * mask[:, :, None]
        var = centered.square().sum(1, keepdim=True) / (lengths - 1).clamp_min(1)[:, None, None]
        features = centered / (var.sqrt() + 1e-5)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if not self.primary:
                return self.encoder(features, attention_mask=mask.long()).last_hidden_state
            features = F.pad(features, (0, 0, 0, -features.size(1) % 16))
            x = self.encoder.subsampling(features)
            batch, time, _ = x.shape
            valid = torch.arange(time, device=x.device)[None] < ((lengths + 7) // 8)[:, None]
            mask = valid[:, None, None, :] & valid[:, None, :, None]
            positions = self.positions[0, 160 - time : 159 + time].to(x.dtype)
            for layer in self.encoder.layers:
                x = x + 0.5 * layer.feed_forward1(layer.norm_feed_forward1(x))
                attn = layer.self_attn
                y = layer.norm_self_att(x)
                q = attn.q_proj(y).view(batch, time, 8, 128)
                k = attn.k_proj(y).view(batch, time, 8, 128).transpose(1, 2)
                v = attn.v_proj(y).view(batch, time, 8, 128).transpose(1, 2)
                rel = attn.relative_k_proj(positions).view(-1, 8, 128).permute(1, 2, 0)
                bias = attn._rel_shift((q + attn.bias_v).transpose(1, 2) @ rel)[..., :time]
                logits = ((q + attn.bias_u).transpose(1, 2) @ k.transpose(2, 3) + bias) / math.sqrt(128)
                weights = (
                    logits.masked_fill(~mask, -10000.0).softmax(-1, dtype=torch.float32).masked_fill(~mask, 0)
                )
                x = x + attn.o_proj((weights.to(q.dtype) @ v).transpose(1, 2).reshape(batch, time, 1024))
                conv = layer.conv
                y = F.glu(conv.pointwise_conv1(layer.norm_conv(x).transpose(1, 2)), dim=1)
                y = conv.depthwise_conv(y.masked_fill(~valid[:, None], 0))
                y = conv.norm(y.transpose(1, 2)).transpose(1, 2)
                x = x + conv.pointwise_conv2(F.silu(y)).transpose(1, 2)
                x = layer.norm_out(x + 0.5 * layer.feed_forward2(layer.norm_feed_forward2(x)))
            return x

    def emissions(self, samples, lengths, frames):
        hidden = self.encode(samples, lengths).float().transpose(1, 2)
        features = self.frame_projection(self._upsample_exact(hidden, frames, 80.0, 20.0))
        return hidden, features, F.log_softmax(self.kana_head(features.transpose(1, 2)), dim=-1)

    def forward(self, samples, lengths, phys10, toks, base_rel, n_mora, mel_cat, queries):
        T10 = phys10.shape[1]
        hid80_bct, h20, klp = self.emissions(samples, lengths, (T10 + 1) // 2)
        device = phys10.device
        plp = F.log_softmax(self.phoneme_head(h20.transpose(1, 2)), dim=-1)
        vad_end = self.activity(h20, klp)
        h10_audio = self.audio_proj(self._upsample_exact(hid80_bct, T10, 80.0, 10.0))

        kf = self._batched_ctc_feats(klp, toks, "kana")
        pf = self._batched_ctc_feats(plp, toks, "phone")
        ctc20 = torch.cat((kf, pf), dim=1)
        ctc10 = self._upsample_exact(ctc20, T10, 20.0, 10.0)
        t_grid = torch.arange(T10, device=device, dtype=torch.float32)[None, :] * 10.0
        bs, be = base_rel[:, :1], base_rel[:, 1:]
        dur = (be - bs).clamp_min(100.0)
        rel10 = torch.stack(
            (
                ((t_grid - bs) / 1000.0).clamp(-5, 5),
                ((t_grid - be) / 1000.0).clamp(-5, 5),
                ((t_grid >= bs) & (t_grid <= be)).float(),
                ((t_grid - 0.5 * (bs + be)) / dur).clamp(-3, 3),
            ),
            dim=1,
        )
        ph10 = phys10.transpose(1, 2)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            mel10 = self.mel_proj(mel_cat)
            x = torch.cat([h10_audio, mel10, ctc10, ph10, rel10], dim=1)
            h = self.blocks(self.in_proj(x))
            voc_p = self.voice_head(h).sigmoid()

            qs, qe, *neighbors = queries.unbind(1)
            h_n = F.normalize(h.float(), dim=1)
            sim_s = torch.einsum("bc,bct->bt", F.normalize(qs.float(), dim=-1), h_n) * 4.0
            sim_e = torch.einsum("bc,bct->bt", F.normalize(qe.float(), dim=-1), h_n) * 4.0
            sim_se = torch.stack([sim_s, sim_e], dim=1).to(h.dtype)

            h_edge = torch.cat([h, voc_p, sim_se], dim=1)
            fine_d = self.signal_head(torch.cat([ph10.to(h.dtype), voc_p], dim=1))
            nbr_s, nbr_e = self._neighbor_edge_delta(h, h_n, sim_s, sim_e, neighbors)
            s_log = self.start_head(h_edge).squeeze(1).float() + 0.5 * fine_d[:, 0].float() + nbr_s
            e_log = self.end_head(h_edge).squeeze(1).float() + 0.5 * fine_d[:, 1].float() + nbr_e

            sp = self.start_projection(h).transpose(1, 2)
            ep = self.end_projection(h).transpose(1, 2)
            bilin = (torch.bmm(sp, ep.transpose(1, 2)) / math.sqrt(48.0)).float()

        d_bias, illegal = self._duration_bias(T10, n_mora)
        joint = (s_log[:, :, None] + e_log[:, None, :] + bilin + d_bias).masked_fill(illegal[None, :, :], -1e4)
        return joint, klp, vad_end


class JointPosterior(NamedTuple):
    origin_ms: float
    frames: int
    start_offset: int
    end_offset: int
    probabilities: np.ndarray

    def covers(self, span):
        return self.origin_ms <= span[0] + 150 and self.origin_ms + self.frames * 10 >= span[1] - 150


class CueEvidence(NamedTuple):
    primary: JointPosterior
    secondary: JointPosterior | None
    vad_end: np.ndarray
    kana: list[int]
    primary_ctc: np.ndarray


def _pack_joint_batch(joint, crops, valid, *, base=None):
    joint.masked_fill_(~valid[:, :, None], -torch.inf)
    joint.masked_fill_(~valid[:, None, :], -torch.inf)
    posteriors = joint.flatten(1).softmax(1).view_as(joint)
    marginal = torch.stack((posteriors.sum(2), posteriors.sum(1)), 1)
    active = marginal > 1e-5
    dominant = None
    if base is not None:
        mass = F.avg_pool1d(marginal, 11, 1, 5).amax(-1) * 11
        dominant = (mass.amin(1) > 0.97) & ((base - 10 * marginal.argmax(-1)).abs().amax(1) < 700)
    indices = torch.arange(joint.size(1), device=joint.device)
    first = torch.where(active, indices, joint.size(1)).amin(2)
    last = torch.where(active, indices, -1).amax(2)
    boxes = torch.stack((first, last), dim=2).tolist()
    bounds, packed = [], []
    for c, p2d, ((first_s, last_s), (first_e, last_e)) in zip(crops, posteriors, boxes):
        t_len = c["t_len"]
        if last_s < 0 or last_e < 0:
            raise FloatingPointError("invalid acoustic scores")
        rs0, rs1 = max(0, first_s - 2), min(t_len, last_s + 3)
        re0, re1 = max(0, first_e - 2), min(t_len, last_e + 3)
        bounds.append((rs0, rs1, re0, re1))
        packed.append(p2d[rs0:rs1, re0:re1].to(torch.float16).flatten())
    payload = torch.cat(packed).cpu().numpy()
    out = []
    offset = 0
    for c, (rs0, rs1, re0, re1) in zip(crops, bounds):
        size = (rs1 - rs0) * (re1 - re0)
        sub_np = payload[offset : offset + size].reshape(rs1 - rs0, re1 - re0)
        offset += size
        out.append(JointPosterior(c["origin"], c["t_len"], rs0, re0, sub_np))
    return out, dominant.tolist() if dominant is not None else None


def prepare_text(texts):
    jtalk = pyopenjtalk.OpenJTalk(dn_mecab=pyopenjtalk.OPEN_JTALK_DICT_DIR)
    unique = {text: pronunciation(text, jtalk) for text in dict.fromkeys(texts)}
    lines = [unique[t] for t in texts]
    empty = {"kana": [], "phone": []}
    return list(zip([empty, *lines[:-1]], lines, [*lines[1:], empty]))


@torch.inference_mode()
def refine_audio(
    primary_model,
    secondary_model,
    raw_wav: np.ndarray,
    mel_filters,
    toks_all,
    base: np.ndarray,
    *,
    batch,
    publish,
    cancelled,
):
    dur_ms = len(raw_wav) * 1000.0 / SR
    N = len(toks_all)
    device = mel_filters.device
    with torch.autocast("cuda", dtype=torch.bfloat16):
        primary_queries = primary_model.queries(toks_all, device)
        secondary_queries = secondary_model.queries(toks_all, device)
    audio = torch.as_tensor(raw_wav, dtype=torch.float32, device=device)
    full_phys10 = signal_features(audio)
    T_full = len(full_phys10)

    signal = audio if len(audio) >= 400 else F.pad(audio, (0, 400 - len(audio)))
    spectrum = torch.stft(signal, 400, 160, window=torch.hann_window(400, device=device), return_complex=True)
    rm_full = (mel_filters @ (spectrum.real.square() + spectrum.imag.square())).clamp_min_(1e-10).log10_()
    del spectrum
    rm_full = (torch.maximum(rm_full, rm_full.max() - 8) + 4) / 4
    rm_full = rm_full[:, :T_full]
    rdt_full = rm_full - F.pad(rm_full[:, :-1], (1, 0))
    full_mel_cat = torch.cat([rm_full, rdt_full], dim=0)
    del rm_full, rdt_full

    meta_crops = []
    for c in range(N):
        bs, be = float(base[c, 0]), float(base[c, 1])
        lo = max(0.0, math.floor(min(bs - 2200.0, be - 3800.0) / 20.0) * 20.0)
        hi = min(dur_ms, math.ceil(min(max(be + 2200.0, bs + 3800.0), lo + 12500.0) / 20.0) * 20.0)
        f0 = round(lo / 10.0)
        f1 = min(T_full, round(hi / 10.0))
        t_len = f1 - f0
        meta_crops.append(
            {
                "origin": lo,
                "t_len": t_len,
                "f0": f0,
                "base_rel": [max(0.0, bs - lo), min(t_len * 10.0, be - lo)],
            }
        )

    window_sz = batch * 4
    order = []
    for w0 in range(0, N, window_sz):
        chunk = list(range(w0, min(N, w0 + window_sz)))
        chunk.sort(key=lambda i: meta_crops[i]["t_len"])
        order.extend(chunk)

    positions = torch.arange(max(c["t_len"] for c in meta_crops), device=device)

    for b0 in range(0, N, batch):
        if cancelled.is_set():
            return
        group = order[b0 : b0 + batch]
        crops = [meta_crops[i] for i in group]
        L_max = max(c["t_len"] for c in crops)
        offsets, lengths = torch.tensor([(c["f0"], c["t_len"]) for c in crops], device=device).T
        local = positions[:L_max]
        valid = local < lengths[:, None]
        frames = torch.where(valid, offsets[:, None] + local, 0)
        ph_t = full_phys10[frames].masked_fill_(~valid[:, :, None], 0)
        mel_t = full_mel_cat.T[frames].masked_fill_(~valid[:, :, None], 0).transpose(1, 2).contiguous()
        br_t = torch.tensor([c["base_rel"] for c in crops], dtype=torch.float32, device=device)
        toks = [toks_all[i] for i in group]
        nm_t = torch.tensor([len(line["kana"]) for _, line, _ in toks], device=device)
        rows = torch.tensor(group, device=device)
        samples = audio[: T_full * 160].view(-1, 160)[frames].masked_fill_(~valid[:, :, None], 0).flatten(1)

        j_primary, kana_scores, vad = primary_model(
            samples, lengths, ph_t, toks, br_t, nm_t, mel_t, primary_queries[rows]
        )
        primary_boxes, dominant = _pack_joint_batch(j_primary, crops, valid, base=br_t)
        primary_ctc = kana_scores.half().cpu().numpy()
        secondary_boxes = [None] * len(group)
        ids = [j for j, skip in enumerate(dominant) if not skip]
        if ids:
            idx = torch.as_tensor(ids, device=device)
            j_secondary, _, vh = secondary_model(
                samples[idx, : 160 * max(crops[j]["t_len"] for j in ids)],
                lengths[idx],
                ph_t[idx],
                [toks[j] for j in ids],
                br_t[idx],
                nm_t[idx],
                mel_t[idx],
                secondary_queries[rows[idx]],
            )
            packed, _ = _pack_joint_batch(j_secondary, [crops[j] for j in ids], valid[idx])
            for j, posterior in zip(ids, packed, strict=True):
                secondary_boxes[j] = posterior
            vad.index_copy_(0, idx, 0.5 * (vad[idx] + vh))
        vad_end_cpu = vad.half().cpu().numpy()
        pub_items = []
        for j, (cue, primary, secondary) in enumerate(zip(group, primary_boxes, secondary_boxes, strict=True)):
            frames = (primary.frames + 1) // 2
            evidence = CueEvidence(primary, secondary, vad_end_cpu[j, :frames], toks[j][1]["kana"], primary_ctc[j, :frames])
            pub_items.append((cue, evidence))
        publish(pub_items)


def kana_path(origin, lp, kana, span, words=None):
    a, b = (round((edge - origin) / 20) for edge in span)
    if a < 0 or b > len(lp) or b - a < len(kana) + sum(i == j for i, j in pairwise(kana)):
        return None
    scores = torch.from_numpy(lp[a:b].astype(np.float32))
    path, aligned = forced_align(scores[None], torch.tensor([kana], dtype=torch.int32))
    if words is None:
        return float((aligned[0] - scores.amax(1)).sum())
    output = []
    previous, token = 0, -1
    for frame, label in enumerate(path[0].tolist(), a):
        if label:
            if label != previous:
                token += 1
                if len(output) < len(words) and token == words[len(output)][2]:
                    x, y, _ = words[len(output)]
                    output.append([x, y, int(origin + 20 * frame), 0])
            output[-1][3] = int(origin + 20 * (frame + 1))
        previous = label
    return output


def align_words(primary, audio, evidence, texts, spans, batch):
    output = [None] * len(spans)
    missing = []
    for cue, (start, end) in enumerate(spans):
        words = texts[cue][1]["words"]
        item = evidence[cue]
        origin = item.primary.origin_ms
        if round((start - origin) / 20) >= 0 and round((end - origin) / 20) <= len(item.primary_ctc):
            output[cue] = kana_path(origin, item.primary_ctc, item.kana, spans[cue], words)
            continue
        first = max(0, min(start // 20, (start + end - 12500) // 40))
        last = (end + 19) // 20 - 625
        left = cut = first
        while left < last:
            following = min(left + 500, last)
            seam = (left + 625 + following) // 2
            missing.append((cue, first, left, cut - left, seam - left))
            left, cut = following, seam
        missing.append((cue, first, left, cut - left, 625))
    parts = []
    for group in batched(missing, max(1, batch // 2)):
        samples = np.zeros((len(group), 200000), np.float32)
        lengths = []
        for row, (_, _, left, _, _) in zip(samples, group, strict=True):
            clip = audio[left * 320 : (left + 625) * 320]
            row[:len(clip)] = clip
            lengths.append(len(clip) // 160)
        scores = primary.emissions(torch.from_numpy(samples).cuda(), torch.tensor(lengths, device="cuda"), 625)[2]
        for (cue, first, _, a, b), lp in zip(group, scores.half().cpu().numpy(), strict=True):
            if b < 625:
                parts.append(lp[a:b])
                continue
            if parts:
                lp = np.concatenate([*parts, lp[a:]])
                parts.clear()
            output[cue] = kana_path(first * 20, lp, evidence[cue].kana, spans[cue], texts[cue][1]["words"])
    return output


def _edge_peak(item: JointPosterior, edge):
    origin, _, start, end, joint = item
    marginal = joint.sum(axis=1 - edge, dtype=np.float32)
    peak = int(marginal.argmax())
    mass = marginal[max(0, peak - 10) : peak + 11].sum()
    return origin + 10 * ((start, end)[edge] + peak), mass


def recover_span(span, evidence: CueEvidence, *, covered: bool):
    kana = evidence.kana
    if len(kana) < 4:
        return None
    rate = (span[1] - span[0]) / len(kana)
    if not covered and rate <= 400:
        return None
    candidate = span.copy()
    anchored = False
    for edge in (0, 1):
        a, mass_a = _edge_peak(evidence.primary, edge)

        b, mass_b = (a, mass_a) if evidence.secondary is None else _edge_peak(evidence.secondary, edge)
        if abs(a - span[edge]) <= 200:
            anchored = abs(b - span[edge]) <= 200
            continue
        if abs(a - b) <= 100 and min(mass_a, mass_b) > 0.6:
            candidate[edge] = round((a + b) / 20) * 10
        elif rate < 80 and mass_a > 0.4:
            direction = 2 * edge - 1
            if min(direction * (x - span[edge]) for x in (a, b)) > 200:
                candidate[edge] = a
    if candidate == span or not 75 <= (candidate[1] - candidate[0]) / len(kana) <= 300:
        return None
    new = kana_path(evidence.primary.origin_ms, evidence.primary_ctc, kana, candidate)
    if new is None:
        return None
    old = kana_path(evidence.primary.origin_ms, evidence.primary_ctc, kana, span)
    if rate > 400 and anchored and (old is None or new >= old):
        return candidate
    if old is not None and new - old > 10:
        return candidate
    return None

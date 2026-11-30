"""
Sign-conditioned, component-factorised TCN (M5 step 5.2). docs/TCN_DESIGN.md section 3.

Input  : X (B, T, 93) normalised v2 features (masked groups = 0), M (B, T, 9)
         masks, pad (B, T) True on real frames, target_sign (B,).
Streams: 8 = {dominant, nondominant} x {handshape, location, movement, orientation};
         hand_distance (+ its mask) is appended to both location streams.
Per component (weights SHARED across the two hands, + a learned hand-role embedding):
         Linear([features * mask, mask]) -> C
         3 residual blocks, each Conv1d(k=3, d) -> GELU -> dropout -> Conv1d(k=3, d) -> FiLM(sign),
         dilations 1, 2, 4 (receptive field 29 frames ~ 2 s at 15 fps), non-causal.
         Padded frames are zeroed after every block, so a clip's outputs do not
         depend on how much padding its batch has.
Heads per stream, shared per component across hands, reading ONLY that stream's tokens:
         frame logit (B, 8, T); clip logit via masked attention pooling (B, 8);
         severity: 2 cumulative logits (>= moderate, >= severe); error-type logits per component.
Sign-match head: masked mean of all 8 streams' tokens -> MLP -> logit "this is the target sign".
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..features_v2 import COMPONENTS, GROUP_DIMS, MASK_NAMES_V2, group_slices
from .data import ERROR_TYPES

ROLES = ("dominant", "nondominant")
STREAMS = [(r, c) for r in ROLES for c in COMPONENTS]            # same order as synthesis_v2.TARGETS
HD_MASK = MASK_NAMES_V2.index("hand_distance")


class Block(nn.Module):
    def __init__(self, C, dilation, sign_dim, dropout):
        super().__init__()
        self.c1 = nn.Conv1d(C, C, 3, padding=dilation, dilation=dilation)
        self.c2 = nn.Conv1d(C, C, 3, padding=dilation, dilation=dilation)
        self.film = nn.Linear(sign_dim, 2 * C)
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, h, sign_emb, pad):
        # h (N, C, T), sign_emb (N, S), pad (N, 1, T)
        z = self.c2(self.drop(F.gelu(self.c1(h) * pad)))     # re-zero padding before the 2nd conv
        gamma, beta = self.film(sign_emb).unsqueeze(-1).chunk(2, dim=1)
        z = z * (1 + gamma) + beta
        return (h + F.gelu(z)) * pad


class ComponentEncoder(nn.Module):
    def __init__(self, in_dim, C, sign_dim, dilations, dropout):
        super().__init__()
        self.proj = nn.Linear(in_dim, C)
        self.role = nn.Embedding(2, C)
        self.blocks = nn.ModuleList([Block(C, d, sign_dim, dropout) for d in dilations])

    def forward(self, x, role, sign_emb, pad):
        # x (N, T, in_dim) -> (N, T, C)
        h = (self.proj(x) + self.role(role)[:, None, :]) * pad[..., None]
        h = h.transpose(1, 2)
        p = pad[:, None, :].to(h.dtype)
        for b in self.blocks:
            h = b(h, sign_emb, p)
        return h.transpose(1, 2)


class ComponentHeads(nn.Module):
    def __init__(self, C, n_types):
        super().__init__()
        self.frame = nn.Linear(C, 1)
        self.attn = nn.Linear(C, 1)
        self.clip = nn.Sequential(nn.Linear(C, C), nn.GELU(), nn.Linear(C, 1))
        self.severity = nn.Linear(C, 2)
        self.etype = nn.Linear(C, n_types)

    def forward(self, h, valid):
        # h (N, T, C), valid (N, T) bool
        frame = self.frame(h).squeeze(-1)
        a = self.attn(h).squeeze(-1).masked_fill(~valid, -1e9)
        att = torch.softmax(a, dim=1) * valid.any(dim=1, keepdim=True)
        pooled = (att.unsqueeze(-1) * h).sum(1)
        return frame, self.clip(pooled).squeeze(-1), self.severity(pooled), self.etype(pooled), att


class FeedbackTCN(nn.Module):
    def __init__(self, n_signs, C=32, sign_dim=16, dilations=(1, 2, 4), dropout=0.2):
        super().__init__()
        slices = {MASK_NAMES_V2[g]: (g, sl) for g, sl in group_slices()}
        self.slices = slices
        self.sign = nn.Embedding(n_signs, sign_dim)
        in_dim = {c: GROUP_DIMS[c] + 1 + (2 if c == "location" else 0) for c in COMPONENTS}
        self.enc = nn.ModuleDict({c: ComponentEncoder(in_dim[c], C, sign_dim, dilations, dropout)
                                  for c in COMPONENTS})
        self.heads = nn.ModuleDict({c: ComponentHeads(C, len(ERROR_TYPES[c])) for c in COMPONENTS})
        self.match = nn.Sequential(nn.Linear(len(STREAMS) * C, 64), nn.GELU(), nn.Dropout(dropout),
                                   nn.Linear(64, 1))

    def stream_input(self, X, M, role, comp):
        g, sl = self.slices[f"{role}.{comp}"]
        m = M[..., g:g + 1].to(X.dtype)
        parts = [X[..., sl] * m, m]
        if comp == "location":
            hg, hsl = self.slices["hand_distance"]
            hm = M[..., hg:hg + 1].to(X.dtype)
            parts += [X[..., hsl] * hm, hm]
        return torch.cat(parts, dim=-1), M[..., g]

    def forward(self, X, M, pad, target_sign):
        B, T, _ = X.shape
        s = self.sign(target_sign)
        padf = pad.to(X.dtype)
        out = {k: [] for k in ("frame", "clip", "severity", "attention")}
        out["error_type"] = {}
        tokens = []
        for i, (role, comp) in enumerate(STREAMS):
            x, valid = self.stream_input(X, M, role, comp)
            r = torch.full((B,), ROLES.index(role), dtype=torch.long, device=X.device)
            h = self.enc[comp](x, r, s, padf)
            tokens.append(h)
            fr, cl, sev, et, att = self.heads[comp](h, valid & pad)
            out["frame"].append(fr)
            out["clip"].append(cl)
            out["severity"].append(sev)
            out["attention"].append(att)
            out["error_type"][f"{role}.{comp}"] = et
        out["frame"] = torch.stack(out["frame"], 1)            # (B, 8, T)
        out["clip"] = torch.stack(out["clip"], 1)              # (B, 8)
        out["severity"] = torch.stack(out["severity"], 1)      # (B, 8, 2)
        out["attention"] = torch.stack(out["attention"], 1)    # (B, 8, T)
        denom = padf.sum(1, keepdim=True).clamp(min=1)
        pooled = torch.cat([(h * padf[..., None]).sum(1) / denom for h in tokens], dim=-1)
        out["match"] = self.match(pooled).squeeze(-1)          # (B,)
        return out


def n_parameters(model):
    return sum(p.numel() for p in model.parameters())

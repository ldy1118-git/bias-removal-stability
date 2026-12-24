"""언어 모델 추가 실험용 GPT. 사전 설계: docs/언어모델_추가실험_사전설계.md (§3).

구조는 nanoGPT(Andrej Karpathy, MIT License, https://github.com/karpathy/nanoGPT)의 model.py를 바탕으로 하고,
Wortsman et al. (ICLR 2024)의 소형 대리 실험 설정에 맞춰 다음을 바꿨다.
  - 위치 정보: RoPE(기본) 또는 학습 위치 임베딩(선택 실험 S1)
  - QK-norm: head마다 q·k에 LayerNorm(head 차원, γ만, head끼리 공유)을 적용한 뒤 RoPE
  - 입력 임베딩과 출력층을 공유하지 않음, 출력층 bias 없음
  - bias 요인(PaLM 정의): bias=True면 블록 선형층 bias + 블록·마지막 LayerNorm의 β, False면 둘 다 없음.
    LayerNorm γ는 항상 있다. QK-norm에는 bias 요인과 관계없이 β가 없다(설계 §3.3).
  - 초기화는 init_weights(model, seed)로 따로 한다. 난수를 쓰는 파라미터만 정해진 순서로 시드 전용 생성기에서
    뽑으므로, bias·QK-norm 수준이 달라도 공유 가중치가 비트 단위로 같다(짝 설계, 설계 §4.2).
  - 탐색 기록(stats): 층별 attention logit 최댓값, 첫 토큰 attention 비율, 잔차 흐름 활성값(설계 §5.4).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 50304      # GPT-2 어휘 50,257개를 64의 배수로 채움
    block_size: int = 512
    n_layer: int = 6
    n_embd: int = 256
    head_dim: int = 64
    bias: bool = True
    qk_norm: bool = False
    pos: str = "rope"            # "rope" | "learned"
    ln_eps: float = 1e-6
    rope_base: float = 10000.0
    mlp_ratio: int = 4

    @property
    def n_head(self) -> int:
        assert self.n_embd % self.head_dim == 0
        return self.n_embd // self.head_dim


class LayerNorm(nn.Module):
    """γ는 항상 두고, β는 bias=True일 때만 둔다."""

    def __init__(self, ndim: int, bias: bool, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None
        self.eps = eps

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, self.eps)


# ----------------------------------------------------------------------------
# RoPE
# ----------------------------------------------------------------------------
def rope_tables(T: int, hd: int, base: float):
    inv = 1.0 / (base ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
    ang = torch.outer(torch.arange(T, dtype=torch.float64), inv)      # (T, hd/2)
    return ang.cos().float(), ang.sin().float()


def apply_rope(x, cos, sin):
    """x: (B, H, T, hd). 앞 절반과 뒤 절반을 짝지어 회전한다(GPT-NeoX 방식). 계산은 fp32, 결과는 원래 dtype."""
    T = x.size(-2)
    c, s = cos[:T], sin[:T]
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).to(x.dtype)


@torch.no_grad()
def attention_stats(q, k):
    """탐색 기록용(설계 §5.4 E1·E3). 학습에는 쓰지 않는다. q·k는 SDPA에 들어가는 것과 같은 값(QK-norm·RoPE 뒤).
    fp16 autocast 안에서 불려도 fp32로 계산한다(autocast는 .float() 입력도 fp16 행렬곱으로 돌려서 logit이
    8,188을 넘으면 넘쳤다. 2026-12-25 코드 검토). 모델에 NaN이 생기면 sink_frac도 NaN으로 둔다."""
    with torch.autocast(device_type=q.device.type, enabled=False):
        hd, T = q.size(-1), q.size(-2)
        att = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(hd)  # (B, H, T, T)
        causal = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
        valid = att.masked_fill(~causal, float("-inf"))
        p = valid.softmax(-1)
        first = p[:, :, 1:, 0].mean(dim=(0, 2))                      # head별: 첫 위치를 뺀 질의들이 첫 토큰에 주는 평균 attention
        finite = bool(torch.isfinite(first).all())
        return {
            "att_logit_max": valid.amax().item(),
            "att_logit_absmax": att.masked_fill(~causal, 0.0).abs().amax().item(),
            "sink_frac": (first > 0.3).float().mean().item() if finite else float("nan"),   # Gu et al.의 기준 ε = 0.3
            "first_attn_mean": first.mean().item(),
        }


# ----------------------------------------------------------------------------
# 블록
# ----------------------------------------------------------------------------
class Attention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        C = cfg.n_embd
        self.nh, self.hd = cfg.n_head, cfg.head_dim
        self.qkv = nn.Linear(C, 3 * C, bias=cfg.bias)
        self.proj = nn.Linear(C, C, bias=cfg.bias)
        self.qk_norm = cfg.qk_norm
        if cfg.qk_norm:
            self.q_norm = LayerNorm(self.hd, bias=False, eps=cfg.ln_eps)
            self.k_norm = LayerNorm(self.hd, bias=False, eps=cfg.ln_eps)
        self.rope = cfg.pos == "rope"

    def forward(self, x, cos, sin, rec=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.nh, self.hd).transpose(1, 2)
        k = k.view(B, T, self.nh, self.hd).transpose(1, 2)
        v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
        if self.qk_norm:
            # autocast에서 layer_norm 출력은 fp32이므로 v와 같은 dtype으로 맞춘다
            q = self.q_norm(q).to(v.dtype)
            k = self.k_norm(k).to(v.dtype)
        if self.rope:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        if rec is not None:
            rec.update(attention_stats(q, k))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)   # 배율 1/sqrt(head_dim)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        C = cfg.n_embd
        self.fc = nn.Linear(C, cfg.mlp_ratio * C, bias=cfg.bias)
        self.proj = nn.Linear(cfg.mlp_ratio * C, C, bias=cfg.bias)

    def forward(self, x):
        return self.proj(F.gelu(self.fc(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = LayerNorm(cfg.n_embd, cfg.bias, cfg.ln_eps)
        self.attn = Attention(cfg)
        self.ln2 = LayerNorm(cfg.n_embd, cfg.bias, cfg.ln_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, rec=None):
        x = x + self.attn(self.ln1(x), cos, sin, rec)
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd) if cfg.pos == "learned" else None
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = LayerNorm(cfg.n_embd, cfg.bias, cfg.ln_eps)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.logits_fp32 = True      # 설계 §4.1: 출력 logit은 fp32로 계산(autocast를 끄고 출력층을 돌림)
        cos, sin = rope_tables(cfg.block_size, cfg.head_dim, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, idx, stats: list | None = None):
        """logit을 돌려준다(loss는 train.py에서 fp32로 계산). stats에 리스트를 주면 층별 탐색 기록을 채운다."""
        B, T = idx.shape
        x = self.wte(idx)                                             # 잔차 흐름은 fp32로 유지된다
        if self.wpe is not None:
            x = x + self.wpe(torch.arange(T, device=idx.device))
        for blk in self.blocks:
            rec = {} if stats is not None else None
            x = blk(x, self.rope_cos, self.rope_sin, rec)
            if stats is not None:
                a = x.detach().float().abs()
                rec["resid_max"] = a.amax().item()
                rec["resid_median"] = a.median().item()
                stats.append(rec)
        h = self.ln_f(x)
        if self.logits_fp32:
            with torch.autocast(device_type=h.device.type, enabled=False):
                return self.lm_head(h.float())
        return self.lm_head(h)


# ----------------------------------------------------------------------------
# 초기화(짝 설계)와 파라미터 수
# ----------------------------------------------------------------------------
TRUNC_STD = 0.87962566103423978   # ±2에서 자른 표준정규분포의 표준편차(Flax variance_scaling과 같은 상수)


def _trunc_normal(shape, std: float, g: torch.Generator):
    """±2σ에서 자른 정규분포로, 자른 뒤의 실제 표준편차가 std가 되게 σ = std / TRUNC_STD로 둔다
    (Flax lecun_normal과 같음). 역CDF 방식은 torch.nn.init.trunc_normal_과 같고, 생성기를 직접 받는다."""
    def cdf(z):
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    lo, hi = cdf(-2.0), cdf(2.0)
    sigma = std / TRUNC_STD
    t = torch.empty(shape, dtype=torch.float32).uniform_(2 * lo - 1, 2 * hi - 1, generator=g)
    return t.erfinv_().mul_(sigma * math.sqrt(2.0)).clamp_(-2 * sigma, 2 * sigma)


@torch.no_grad()
def init_weights(model: GPT, seed: int):
    """선형층 가중치: 절단 정규분포(표준편차 1/sqrt(fan_in)). 토큰 임베딩: 정규분포(표준편차 1/sqrt(d)).
    bias·β: 0, γ: 1(난수를 쓰지 않음). 학습 위치 임베딩(S1)은 맨 마지막에 뽑아 나머지 가중치를 RoPE 모델과 같게 둔다."""
    g = torch.Generator().manual_seed(seed)
    later = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            m.weight.copy_(_trunc_normal(m.weight.shape, 1.0 / math.sqrt(m.in_features), g))
            if m.bias is not None:
                m.bias.zero_()
        elif isinstance(m, nn.Embedding):
            if name == "wpe":
                later.append(m)
            else:
                m.weight.copy_(torch.empty(m.weight.shape).normal_(0.0, 1.0 / math.sqrt(m.embedding_dim), generator=g))
        elif isinstance(m, LayerNorm):
            m.weight.fill_(1.0)
            if m.bias is not None:
                m.bias.zero_()
    for m in later:
        m.weight.copy_(torch.empty(m.weight.shape).normal_(0.0, 0.02, generator=g))


def count_params(model: GPT) -> dict:
    total = sum(p.numel() for p in model.parameters())
    bias = sum(p.numel() for n, p in model.named_parameters() if n.endswith(".bias"))   # 선형층 bias + LayerNorm β
    emb = model.wte.weight.numel() + model.lm_head.weight.numel()
    if model.wpe is not None:
        emb += model.wpe.weight.numel()
    return {"n_params": total, "n_bias_params": bias, "n_nonemb_params": total - emb}


def expected_counts(cfg: GPTConfig) -> tuple[int, int]:
    """설계상 파라미터 수(점검용, P0-2). (전체, bias 묶음)"""
    V, C, L, hd = cfg.vocab_size, cfg.n_embd, cfg.n_layer, cfg.head_dim
    total = 2 * V * C + L * (12 * C * C + 2 * C) + C          # 임베딩·출력층, 블록 가중치와 γ 2개, 마지막 γ
    if cfg.qk_norm:
        total += L * 2 * hd
    if cfg.pos == "learned":
        total += cfg.block_size * C
    bias = (11 * L * C + C) if cfg.bias else 0               # 층마다 qkv 3C + 출력 C + MLP 4C·C + β 2C, 마지막 β C
    return total + bias, bias

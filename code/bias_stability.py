"""bias 항 제거가 학습 안정성에 미치는 영향 — 실험 러너.

주제 문서: 05_주제/확정_주제.md
설계: {bias 있음/없음} x {BatchNorm, LayerNorm, 정규화 없음} 2x3, CIFAR-100 처음부터 학습.
주 지표: 발산 전 최대 학습률. 보조: 손실 스파이크 횟수, 기울기 노름.

설계 문서 9절의 함정을 코드로 고정한다:
  - 정규화의 affine(gamma, beta)은 **항상 켠다**. BN beta 제거는 bias 제거가 아니므로
    --strip-norm-affine 으로만 따로 켤 수 있고 기본은 꺼져 있다.
  - weight decay를 bias/정규화 파라미터에 거는지는 --wd-on-bias-norm 으로
    **명시**한다. 기본 no(관례)이며 모든 결과 레코드에 값이 기록된다.
  - gradient clipping은 기본 끈다. 발산 판정을 교란하기 때문.

실행:
  python 02_코드/bias_stability.py smoke                  # CPU 파이프라인 검증
  python 02_코드/bias_stability.py run --arch resnet18 --norm bn --bias on --lr 0.1
  python 02_코드/bias_stability.py sweep --epochs 30      # 최대 LR 스윕 (본 실험)
  python 02_코드/bias_stability.py report                 # 결과 표
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import re
import random
import statistics
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# 2026-11-15: Ampere(RTX 3090 · A6000)에서는 cuDNN이 기본으로 TF32를 써서 conv 정밀도가 낮아진다.
# 기존 결과(V100, TF32 없음)와 같은 정밀도로 맞추려고 끈다. V100에서는 아무 영향이 없다.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

PROJECT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT / "data"
OUT_DIR = PROJECT / "07_실험"
RESULTS = OUT_DIR / "results.jsonl"

CIFAR100_MEAN = (0.5071, 0.4865, 0.4409)
CIFAR100_STD = (0.2673, 0.2564, 0.2762)
NUM_CLASSES = 100
RANDOM_LOSS = math.log(NUM_CLASSES)  # 4.605 — 아무것도 못 배운 상태의 손실


# ----------------------------------------------------------------------------
# 모델 — ResNet-18 (CIFAR 버전)
# ----------------------------------------------------------------------------
def make_norm(kind: str, channels: int, affine: bool):
    """정규화 층. kind='none'이면 항등."""
    if kind == "bn":
        return nn.BatchNorm2d(channels, affine=affine)
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"conv 계열에 쓸 수 없는 정규화: {kind}")


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride, *, bias, norm, affine, res_scale=1.0):
        super().__init__()
        # res_scale: residual 분기 출력에 곱하는 **고정 상수**(학습 파라미터 아님).
        # 정규화가 없으면 블록마다 분산이 누적되어 터지므로 1/sqrt(L)로 억제한다
        # (SkipInit — De & Smith, NeurIPS 2020). bias 토글과 독립이므로 교란이 아니다.
        self.res_scale = res_scale
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=bias)
        self.n1 = make_norm(norm, planes, affine)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=bias)
        self.n2 = make_norm(norm, planes, affine)
        self.short = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.short = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride, bias=bias),
                make_norm(norm, planes, affine),
            )

    def forward(self, x):
        out = F.relu(self.n1(self.conv1(x)))
        out = self.n2(self.conv2(out))
        return F.relu(out * self.res_scale + self.short(x))


class ResNetCifar(nn.Module):
    """32x32용 ResNet-18. 첫 층은 3x3, maxpool 없음."""

    def __init__(self, blocks=(2, 2, 2, 2), *, bias, norm, affine, width=64, res_scale=0.0,
                 bias_scope="all", logit_scale=False):
        super().__init__()
        # logit_scale (2026-11-04 원인 측정 3차): 로짓에 곱하는 학습 스칼라 1개(초기 1, WD 없음).
        # bias와 달리 망의 양의 동차성 f(cx)=c·f(x)를 깨지 않는다 — "분류층 bias가 메우는 것이
        # 출력 크기 조절인가"를 가르는 대조군. bias 개수에는 세지 않는다.
        self.lscale = nn.Parameter(torch.ones(())) if logit_scale else None
        self.in_planes = width
        # bias_scope (2026-11-04 원인 측정): bias=True일 때 어느 부분에만 bias를 둘지.
        #   all = 전부 · early = stem + 1단계 블록 · late = 2~4단계 블록(shortcut 포함) · fc = 분류층만
        # early ∪ late ∪ fc = all 이 되도록 나눴다.
        if bias_scope not in BIAS_SCOPES:
            raise SystemExit(f"bias_scope는 {BIAS_SCOPES} 중 하나 (받은 값: {bias_scope})")
        on = lambda part: bias and bias_scope in ("all", part)
        self.n_residual_blocks = sum(blocks)
        # 정규화가 없을 때만 residual 분기를 1/sqrt(L)로 억제한다.
        # res_scale > 0 을 주면 깊이와 무관한 **고정값**을 쓴다(2026-10-20 대조 실험:
        # 1/sqrt(L)이 깊이에 따라 바뀌므로, 깊이 효과가 이 값 때문인지 가르기 위해).
        if norm != "none":
            # 2026-11-15: BN에서도 배율을 줄 수 있다(A와 같은 배율로 정규화 층 하나만 다른 비교).
            # 0(기본)이면 표준 ResNet과 같은 1.0 — 기존 B 조건과 같다
            res_scale = res_scale if res_scale > 0 else 1.0
        elif res_scale <= 0:
            res_scale = self.n_residual_blocks ** -0.5
        self.conv1 = nn.Conv2d(3, width, 3, 1, 1, bias=on("early"))
        self.n1 = make_norm(norm, width, affine)
        layers = []
        for i, n in enumerate(blocks):
            planes = width * (2 ** i)
            stride = 1 if i == 0 else 2
            layers.append(self._make_layer(planes, n, stride,
                                           bias=on("early" if i == 0 else "late"), norm=norm,
                                           affine=affine, res_scale=res_scale))
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(width * (2 ** (len(blocks) - 1)), NUM_CLASSES, bias=on("fc"))
        self._init_weights()

    def _make_layer(self, planes, n, stride, **kw):  # kw: bias/norm/affine/res_scale
        seq = []
        for s in [stride] + [1] * (n - 1):
            seq.append(BasicBlock(self.in_planes, planes, s, **kw))
            self.in_planes = planes
        return nn.Sequential(*seq)

    def _init_weights(self):
        """모든 조건에 **같은** 초기화를 쓴다 — 초기화가 조건 간 교란이 되면 안 된다.

        정규화 없음 조건의 안정화는 가중치 스케일이 아니라 `res_scale`(residual
        분기 출력에 곱하는 고정 1/sqrt(L))로 처리한다.

        시도했다가 버린 두 가지, 둘 다 측정으로 걸러냈다:
          1. Fixup(ICLR 2019)의 0 초기화(블록 마지막 conv·분류층을 0으로) —
             Fixup 원본은 스칼라 bias/multiplier로 신호를 되살리는 것을 전제하고,
             우리는 bias를 토글 대상으로 두어 그것을 넣을 수 없다. 그래서 **첫
             step에서 분류층 앞 전체의 기울기가 0**이 됐다(bias 4,800개 grad=0).
          2. 모든 conv 가중치에 L^(-1/2)를 곱하기 — 18층을 지나며 신호가
             0.354^18 ~ 1e-8로 사라졌다(기울기 노름 0.16 vs BN 조건 2~6).
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = F.relu(self.n1(self.conv1(x)))
        x = self.layers(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        z = self.fc(x)
        return z * self.lscale if self.lscale is not None else z


# ----------------------------------------------------------------------------
# 모델 — ViT-Lite / CCT 계열 (LayerNorm)
# ----------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio, *, bias, affine, drop_path=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim, elementwise_affine=affine)
        self.attn = nn.MultiheadAttention(dim, heads, bias=bias, batch_first=True)
        self.ln2 = nn.LayerNorm(dim, elementwise_affine=affine)
        self.fc1 = nn.Linear(dim, int(dim * mlp_ratio), bias=bias)
        self.fc2 = nn.Linear(int(dim * mlp_ratio), dim, bias=bias)
        self.drop_path = drop_path

    def _dp(self, x):
        # stochastic depth — CCT 기본 레시피의 일부. 토글하지 않고 고정한다.
        if not self.training or self.drop_path <= 0.0:
            return x
        keep = 1.0 - self.drop_path
        mask = (torch.rand(x.shape[0], 1, 1, device=x.device) < keep).to(x.dtype)
        return x * mask / keep

    def forward(self, x):
        h = self.ln1(x)
        x = x + self._dp(self.attn(h, h, h, need_weights=False)[0])
        h = self.ln2(x)
        return x + self._dp(self.fc2(F.gelu(self.fc1(h))))


class ViTLite(nn.Module):
    """CCT류 소형 트랜스포머. conv 토크나이저 + SeqPool (CLS 토큰 없음)."""

    def __init__(self, *, bias, affine, dim=256, depth=7, heads=4, mlp_ratio=2.0, drop_path=0.1):
        super().__init__()
        self.tokenizer = nn.Sequential(
            nn.Conv2d(3, dim // 2, 3, 1, 1, bias=bias), nn.ReLU(),
            nn.MaxPool2d(3, 2, 1),
            nn.Conv2d(dim // 2, dim, 3, 1, 1, bias=bias), nn.ReLU(),
            nn.MaxPool2d(3, 2, 1),
        )
        n_tokens = 8 * 8
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, dim))
        nn.init.trunc_normal_(self.pos, std=0.2)
        dprs = [drop_path * i / max(depth - 1, 1) for i in range(depth)]
        self.blocks = nn.ModuleList(
            [Block(dim, heads, mlp_ratio, bias=bias, affine=affine, drop_path=dp) for dp in dprs]
        )
        self.ln = nn.LayerNorm(dim, elementwise_affine=affine)
        self.pool = nn.Linear(dim, 1, bias=bias)  # SeqPool
        self.fc = nn.Linear(dim, NUM_CLASSES, bias=bias)

    def forward(self, x):
        x = self.tokenizer(x).flatten(2).transpose(1, 2) + self.pos
        for b in self.blocks:
            x = b(x)
        x = self.ln(x)
        w = torch.softmax(self.pool(x).transpose(1, 2), dim=-1)
        return self.fc((w @ x).squeeze(1))


BIAS_SCOPES = ("all", "early", "late", "fc")


def build_model(arch: str, norm: str, bias: bool, affine: bool,
                blocks: tuple[int, ...] = (2, 2, 2, 2), res_scale: float = 0.0,
                bias_scope: str = "all", logit_scale: bool = False) -> nn.Module:
    if arch == "resnet18":
        if norm not in ("bn", "none"):
            raise SystemExit(f"resnet18에는 norm=bn 또는 none만 쓴다 (받은 값: {norm})")
        return ResNetCifar(blocks=blocks, bias=bias, norm=norm, affine=affine,
                           res_scale=res_scale, bias_scope=bias_scope, logit_scale=logit_scale)
    if logit_scale:
        raise SystemExit("--logit-scale 은 resnet18 에서만 쓴다")
    if bias_scope != "all":
        raise SystemExit("--bias-scope 는 resnet18 에서만 쓴다")
    if arch == "vitlite":
        if norm != "ln":
            raise SystemExit("vitlite는 norm=ln 고정이다")
        if tuple(blocks) != (2, 2, 2, 2):
            raise SystemExit("vitlite에는 --blocks(깊이 축)를 쓸 수 없다. resnet18로 돌릴 것")
        return ViTLite(bias=bias, affine=affine)
    raise SystemExit(f"모르는 arch: {arch}")


# ----------------------------------------------------------------------------
# 데이터
# ----------------------------------------------------------------------------
def get_loaders(batch_size, workers, subset=None, augment=True):
    tf_train = []
    if augment:
        tf_train += [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
    tf_train += [transforms.ToTensor(), transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD)]
    tf_test = [transforms.ToTensor(), transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD)]

    kw = dict(root=str(DATA_DIR), download=False)
    train = datasets.CIFAR100(train=True, transform=transforms.Compose(tf_train), **kw)
    test = datasets.CIFAR100(train=False, transform=transforms.Compose(tf_test), **kw)
    if subset:
        train = Subset(train, range(min(subset, len(train))))
        test = Subset(test, range(min(max(subset // 4, 1), len(test))))
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=workers,
                   drop_last=True, pin_memory=torch.cuda.is_available()),
        DataLoader(test, batch_size=max(batch_size, 256), shuffle=False, num_workers=workers),
    )


# ----------------------------------------------------------------------------
# 학습 설정
# ----------------------------------------------------------------------------
@dataclass
class Cfg:
    arch: str = "resnet18"
    norm: str = "bn"
    bias: bool = True
    # 깊이 축 (2026-10-13 지도교수 제안). BasicBlock 수를 스테이지별로 적는다.
    # "1,1,1,1"=10층 · "2,2,2,2"=18층 · "3,4,6,3"=34층
    # (층수 = stem 1 + 2*blocks합 + fc 1). 채널 사다리·스테이지 구조는 고정이므로
    # 깊이만 변한다. vitlite에는 쓰이지 않는다.
    blocks: str = "2,2,2,2"
    lr: float = 0.1
    seed: int = 0
    epochs: int = 30
    batch_size: int = 128
    wd: float = 5e-4
    wd_on_bias_norm: bool = False  # 함정 3 — 반드시 명시해 기록
    momentum: float = 0.9
    optimizer: str = "sgd"
    warmup_epochs: int = 1
    clip: float = 0.0  # 0 = 끔 (발산 판정 교란 방지)
    strip_norm_affine: bool = False  # 함정 2 — 기본 꺼짐
    subset: int = 0
    augment: bool = True
    workers: int = 0
    device: str = "auto"
    save_ckpt: bool = False  # probe용 체크포인트 저장. key()에 넣지 않는다(실험 조건이 아님)
    # 정규화 없음 조건의 residual 배율. 0 = 기본 1/sqrt(L). 0보다 크면 깊이와 무관한 고정값
    res_scale: float = 0.0
    # 원인 측정(2026-11-04): 학습 중 고정 배치로 층별 활성값을 잰다. key()에 넣지 않는다
    # (실험 조건이 아니라 기록 방식). 켜면 결과를 results가 아니라 diag_<tag>.jsonl 에 쓴다
    diag: bool = False
    # 층별 bias (2026-11-04): bias=True일 때 bias를 둘 부분. all이 기본(기존 런과 같음)
    bias_scope: str = "all"
    # 원인 측정 3차(2026-11-04): 로짓 학습 스칼라. 기본 False(기존 런과 같음)
    logit_scale: bool = False
    # 2026-11-15: 정규화 층의 beta만 0으로 고정(gamma는 학습). BN ResNet에서 "더해지는 상수"
    # (beta + 분류층 bias)를 모두 뺀 조건을 만들기 위한 것. 기본 False(기존 런과 같음)
    zero_norm_beta: bool = False

    def blocks_tuple(self) -> tuple[int, ...]:
        return tuple(int(x) for x in self.blocks.split(",") if x.strip())

    def n_layers(self) -> int:
        """가중치 층 수 = stem conv 1 + 블록당 conv 2 + fc 1. downsample 1x1은 세지 않는다."""
        return 2 + 2 * sum(self.blocks_tuple())

    def key(self) -> str:
        return (f"{self.arch}|{self.norm}|bias={'on' if self.bias else 'off'}"
                f"|blocks={self.blocks}"
                f"|lr={self.lr:g}|seed={self.seed}|ep={self.epochs}"
                f"|wdbn={'y' if self.wd_on_bias_norm else 'n'}"
                f"|affine={'off' if self.strip_norm_affine else 'on'}"
                # 기본값일 때는 붙이지 않는다 — 10-20 이전 런의 key를 바꾸지 않기 위해
                + (f"|rs={self.res_scale:g}" if self.res_scale > 0 else "")
                # 기본값 all이면 붙이지 않는다 — 기존 런의 key를 바꾸지 않기 위해
                + (f"|bscope={self.bias_scope}" if self.bias_scope != "all" else "")
                # 11-04 추가: 기본값(sgd · wd 5e-4 · 스칼라 없음)이면 붙이지 않는다 — 기존 key 유지
                + (f"|opt={self.optimizer}" if self.optimizer != "sgd" else "")
                + (f"|wd={self.wd:g}" if self.wd != 5e-4 else "")
                + ("|lscale" if self.logit_scale else "")
                + ("|beta0" if self.zero_norm_beta else ""))


BIAS_SUFFIXES = (".bias", "in_proj_bias")
NORM_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)


def norm_param_names(model: nn.Module) -> set[str]:
    out = set()
    for mod_name, m in model.named_modules():
        if isinstance(m, NORM_TYPES):
            for p_name, _ in m.named_parameters(recurse=False):
                out.add(f"{mod_name}.{p_name}" if mod_name else p_name)
    return out


def bias_param_names(model: nn.Module) -> set[str]:
    """정규화 층의 beta를 제외한 '진짜' bias 항의 이름.

    함정 2: BatchNorm/LayerNorm의 beta도 파라미터 이름이 '.bias'다. 그것까지
    세거나 0으로 만들면 bias 제거가 아니라 정규화 변경이 되어 질문이 달라진다.
    beta는 --strip-norm-affine 으로만 건드린다.
    """
    norms = norm_param_names(model)
    return {n for n, _ in model.named_parameters()
            if n.endswith(BIAS_SUFFIXES) and n not in norms}


def param_groups(model: nn.Module, cfg: Cfg):
    """bias/정규화 파라미터에 weight decay를 걸지 여부를 명시적으로 분리.

    여기서는 bias와 정규화 파라미터를 같이 묶는다(ndim<=1). 그것이 관례이고,
    무엇을 묶었는지는 결과 레코드의 wd_on_bias_norm 으로 남는다.
    """
    if cfg.wd_on_bias_norm:
        return [{"params": [p for p in model.parameters() if p.requires_grad],
                 "weight_decay": cfg.wd}]
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "pos" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": cfg.wd},
            {"params": no_decay, "weight_decay": 0.0}]


def count_bias(model: nn.Module) -> tuple[int, int, int]:
    """(bias 항 수, 정규화 파라미터 수, 전체 파라미터 수)."""
    params = dict(model.named_parameters())
    total = sum(p.numel() for p in params.values())
    bias = sum(params[n].numel() for n in bias_param_names(model))
    norm = sum(params[n].numel() for n in norm_param_names(model))
    return bias, norm, total


@torch.no_grad()
def param_profile(model: nn.Module) -> dict:
    """층별 bias·정규화 파라미터의 크기 프로파일.

    지도교수 지적 "점수표만 내놓고 땡하면 안 된다, 왜 그러냐를 찾아야 하지 않나"에
    답하기 위한 것. bias를 끈 조건에서 **정규화의 beta가 그 역할을 떠안는지**를
    보려면 두 조건의 beta 프로파일을 비교해야 한다. "beta가 흡수한다"는 설명은
    교과서지만 그것이 실제로 일어나는지는 측정된 적이 없다.

    층당 수치 몇 개라 결과 파일이 커지지 않는다.
    """
    biases = bias_param_names(model)
    norms = norm_param_names(model)
    out = {}
    for name, p in model.named_parameters():
        if name not in biases and name not in norms:
            continue
        # kind를 같이 적는다. 이름만으로는 BN의 beta(.bias)와 conv의 bias를
        # 사후에 구분할 수 없어 분석 단계에서 같은 혼동이 재발한다.
        if name in biases:
            kind = "bias"
        elif name.endswith(".bias"):
            kind = "norm_beta"
        else:
            kind = "norm_gamma"
        out[name] = {
            "kind": kind,
            "n": p.numel(),
            "l2": round(float(p.norm()), 6),
            "mean": round(float(p.mean()), 6),
            "absmean": round(float(p.abs().mean()), 6),
            "std": round(float(p.std()), 6) if p.numel() > 1 else 0.0,
        }
    return out


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


# ----------------------------------------------------------------------------
# 원인 측정 — 층별 활성값 진단
# ----------------------------------------------------------------------------
DIAG_N = 512          # 진단용 고정 배치: 테스트셋 앞 512장 (증강 없음)
DIAG_EVERY = 50       # 처음 DIAG_EARLY_EPOCHS 에폭은 50 step마다, 그 뒤로는 에폭 끝마다
DIAG_EARLY_EPOCHS = 2


def diag_batch(test_loader) -> tuple[torch.Tensor, torch.Tensor]:
    """DataLoader를 거치지 않고 데이터셋에서 직접 꺼낸다.

    DataLoader는 iterator를 만들 때마다 전역 난수에서 base_seed를 뽑는다. 진단 때문에
    난수 상태가 바뀌면 학습 자체가 달라지므로, 난수를 쓰지 않는 경로로만 가져온다
    (테스트 transform은 ToTensor·Normalize뿐이라 난수를 쓰지 않는다).
    """
    ds = test_loader.dataset
    n = min(DIAG_N, len(ds))  # --subset 디버그 런에서는 테스트셋도 작다
    return (torch.stack([ds[i][0] for i in range(n)]),
            torch.tensor([ds[i][1] for i in range(n)]))


def _stats(t: torch.Tensor) -> dict:
    """ReLU 출력 t (N,C,H,W)의 요약.

    dead  = 배치 512장 · 모든 위치에서 한 번도 켜지지 않은 채널의 비율 ("죽은 ReLU")
    zero  = 0인 값의 비율 (희소도)
    """
    t = t.float()
    return {
        "dead": round(float((t.amax(dim=(0, 2, 3)) <= 0).float().mean()), 4),
        "zero": round(float((t <= 0).float().mean()), 4),
        "rms": round(float(t.pow(2).mean().sqrt()), 4),
    }


@torch.no_grad()
def diag_snapshot(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> dict:
    """ResNetCifar.forward를 그대로 따라가며 블록마다 잰다. 학습 상태(train/eval)는 되돌린다.

    블록별: inner = 블록 안쪽 ReLU(conv1 뒤), out = 블록 출력 ReLU,
            branch = residual 분기 x res_scale 의 RMS, short = shortcut RMS,
            pre_mean = 합친 값(ReLU 직전)의 평균 — 음수로 밀리면 ReLU가 꺼진다.
    """
    was_training = model.training
    model.eval()
    h = F.relu(model.n1(model.conv1(x)))
    blocks = [{"name": "stem", "out": _stats(h)}]
    for si, stage in enumerate(model.layers):
        for bi, blk in enumerate(stage):
            a = F.relu(blk.n1(blk.conv1(h)))
            br = blk.n2(blk.conv2(a)) * blk.res_scale
            sc = blk.short(h)
            pre = br + sc
            h = F.relu(pre)
            blocks.append({
                "name": f"layer{si + 1}.{bi}",
                "inner": _stats(a),
                "out": _stats(h),
                "branch_rms": round(float(br.float().pow(2).mean().sqrt()), 4),
                "short_rms": round(float(sc.float().pow(2).mean().sqrt()), 4),
                "pre_mean": round(float(pre.float().mean()), 4),
            })
    logits = model.fc(F.adaptive_avg_pool2d(h, 1).flatten(1))
    if model.lscale is not None:
        logits = logits * model.lscale
    if was_training:
        model.train()
    finite = bool(torch.isfinite(logits).all())
    return {
        "blocks": blocks,
        "logit_rms": round(float(logits.float().pow(2).mean().sqrt()), 4) if finite else None,
        "logit_absmax": round(float(logits.float().abs().max()), 4) if finite else None,
        "acc": round(100.0 * float((logits.argmax(1) == y).float().mean()), 2),
        "finite": finite,
    }


# ----------------------------------------------------------------------------
# 한 번 학습
# ----------------------------------------------------------------------------
def train_one(cfg: Cfg, verbose=True) -> dict:
    set_seed(cfg.seed)
    device = pick_device(cfg.device)
    affine = not cfg.strip_norm_affine
    if cfg.bias_scope != "all" and not cfg.bias:
        raise SystemExit("--bias-scope 는 --bias on 과 함께 쓴다")
    model = build_model(cfg.arch, cfg.norm, cfg.bias, affine, cfg.blocks_tuple(),
                        cfg.res_scale, cfg.bias_scope, cfg.logit_scale).to(device)
    if cfg.zero_norm_beta:
        if not affine:
            raise SystemExit("--zero-norm-beta 는 affine이 켜진 정규화에서만 쓴다")
        n_beta = 0
        for m in model.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)) and m.bias is not None:
                nn.init.zeros_(m.bias)
                m.bias.requires_grad_(False)
                n_beta += 1
        if n_beta == 0:
            raise SystemExit("--zero-norm-beta: 정규화 층이 없다")
    n_bias, n_norm, n_total = count_bias(model)

    train_loader, test_loader = get_loaders(cfg.batch_size, cfg.workers,
                                            subset=cfg.subset or None, augment=cfg.augment)
    groups = param_groups(model, cfg)
    if cfg.optimizer == "sgd":
        opt = torch.optim.SGD(groups, lr=cfg.lr, momentum=cfg.momentum, nesterov=True)
    else:
        opt = torch.optim.AdamW(groups, lr=cfg.lr)

    steps_per_epoch = max(len(train_loader), 1)
    total_steps = steps_per_epoch * cfg.epochs
    warmup = steps_per_epoch * cfg.warmup_epochs

    def lr_at(step):
        if step < warmup:
            return cfg.lr * (step + 1) / max(warmup, 1)
        prog = (step - warmup) / max(total_steps - warmup, 1)
        return cfg.lr * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))

    step_losses: list[float] = []
    grad_norms: list[float] = []
    history: list[dict] = []
    nan_step = None
    t0 = time.time()

    diag: list[dict] = []
    if cfg.diag:
        if not isinstance(model, ResNetCifar):
            raise SystemExit("--diag 는 resnet18 만 지원한다")
        dx, dy = (t.to(device) for t in diag_batch(test_loader))
        diag.append({"step": 0, "epoch": 0.0, "lr": 0.0, **diag_snapshot(model, dx, dy)})

    for epoch in range(cfg.epochs):
        model.train()
        run_loss, seen = 0.0, 0
        for x, y in train_loader:
            for g in opt.param_groups:
                g["lr"] = lr_at(len(step_losses))
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.clip if cfg.clip > 0 else float("inf")
            )
            opt.step()

            lv = loss.item()
            step_losses.append(lv)
            grad_norms.append(float(gn))
            if not math.isfinite(lv):
                nan_step = len(step_losses)
                break
            run_loss += lv * y.size(0)
            seen += y.size(0)
            st_ = len(step_losses)
            if cfg.diag and epoch < DIAG_EARLY_EPOCHS and st_ % DIAG_EVERY == 0:
                diag.append({"step": st_, "epoch": round(st_ / steps_per_epoch, 3),
                             "lr": round(lr_at(st_ - 1), 5), "loss": round(lv, 4),
                             **diag_snapshot(model, dx, dy)})
        train_loss = run_loss / seen if seen else float("nan")
        history.append({"epoch": epoch, "train_loss": train_loss})
        if cfg.diag:
            st_ = len(step_losses)
            diag.append({"step": st_, "epoch": round(st_ / steps_per_epoch, 3),
                         "lr": round(lr_at(st_ - 1), 5), "loss": round(train_loss, 4),
                         "epoch_end": True, **diag_snapshot(model, dx, dy)})
        if verbose:
            recent = grad_norms[-steps_per_epoch:] or [0.0]
            finite = [g for g in recent if math.isfinite(g)] or [0.0]
            print(f"  ep{epoch + 1:>3}/{cfg.epochs}  loss {train_loss:.4f}"
                  f"  |g| {statistics.median(finite):.2f}", flush=True)
        if nan_step is not None:
            break

    diverged, reason = judge_divergence(history, nan_step)

    if cfg.save_ckpt and not diverged:
        # 발산한 런은 저장하지 않는다 — probe할 표현이 없다
        cp = ckpt_path(cfg)
        cp.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"cfg": asdict(cfg), "key": cfg.key(),
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, cp)

    acc = 0.0 if diverged else evaluate(model, test_loader, device)
    acc_zero_bias = None
    if cfg.bias and not diverged and n_bias > 0:
        acc_zero_bias = evaluate(model, test_loader, device, zero_bias=True)

    return {
        "cfg": asdict(cfg),
        "key": cfg.key(),
        "diverged": diverged,
        "reason": reason,
        "loss_curve": [round(h["train_loss"], 4) for h in history],
        "final_train_loss": history[-1]["train_loss"] if history else float("nan"),
        "best_train_loss": min((h["train_loss"] for h in history
                                if math.isfinite(h["train_loss"])), default=float("nan")),
        "test_acc": acc,
        "test_acc_bias_zeroed": acc_zero_bias,
        "loss_spikes": count_spikes(step_losses),
        "grad_norm_median": percentile(grad_norms, 0.5),
        "grad_norm_p99": percentile(grad_norms, 0.99),
        "param_profile": param_profile(model),
        "blocks": cfg.blocks,
        "n_layers": cfg.n_layers(),
        "n_bias_params": n_bias,
        "n_norm_params": n_norm,
        "n_params": n_total,
        "bias_fraction": n_bias / n_total if n_total else 0.0,
        "epochs_completed": len(history),
        "seconds": round(time.time() - t0, 1),
        "device": str(device),
        "torch": torch.__version__,
        "host": platform.node(),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        **({"diag": diag} if cfg.diag else {}),
    }


def judge_divergence(history, nan_step):
    """발산 판정. 기준을 한 곳에 모아 모든 런에 같은 잣대를 쓴다.

    세 가지를 구분해 기록한다. 최대 LR 판정에서는 셋 다 '실패'로 세지만,
    이유를 남겨야 "LR이 커서 터졌다"와 "애초에 학습이 안 되는 설정이다"를
    사후에 가려낼 수 있다.
      nan    — NaN/Inf 발생
      blowup — 한번 내려갔다가 되돌아와서 끝남 (전형적 발산)
      stuck  — 끝까지 랜덤 추측 수준 (학습 자체가 안 됨)
    """
    if nan_step is not None:
        return True, f"nan_at_step_{nan_step}"
    if not history:
        return True, "no_epoch_completed"
    losses = [h["train_loss"] for h in history]
    tail = losses[-3:]
    if any(not math.isfinite(v) for v in tail):
        return True, "nonfinite_loss"
    # 마지막 3에폭의 **최저값**을 "결국 도달한 수준"으로 본다.
    # 평균을 쓰면 아직 내려가는 중인 런(작은 LR·짧은 학습)의 초기 에폭이 평균을
    # 끌어올려 발산으로 오판된다. 최대 LR을 재는 실험에서 그 오판은 치명적이다.
    # 최저값을 쓰면 한 에폭 튄 스파이크는 견디고, 지속적으로 되돌아간 것만 걸린다.
    end = min(tail)
    best = min(v for v in losses if math.isfinite(v))
    if end > best + 0.5 and end > 0.8 * RANDOM_LOSS:
        return True, f"blowup(best={best:.3f},end={end:.3f})"
    if end > 0.95 * RANDOM_LOSS:
        return True, f"stuck(loss={end:.3f})"
    return False, "ok"


def count_spikes(step_losses, window=50, ratio=2.0):
    """이동 중앙값 대비 ratio배 이상 뛴 step 수. Wortsman 2024의 loss spike에 대응."""
    spikes = 0
    for i in range(window, len(step_losses)):
        ref = statistics.median(step_losses[i - window:i])
        v = step_losses[i]
        if math.isfinite(v) and ref > 0 and v > ratio * ref:
            spikes += 1
    return spikes


def percentile(xs, q):
    s = sorted(x for x in xs if math.isfinite(x))
    if not s:
        return None
    return s[min(int(q * len(s)), len(s) - 1)]


@torch.no_grad()
def evaluate(model, loader, device, zero_bias=False):
    """zero_bias=True면 bias를 0으로 둔 채 평가 — '필요성'이 아니라 '민감도' 측정."""
    saved = {}
    params = dict(model.named_parameters())
    if zero_bias:
        for name in bias_param_names(model):  # 정규화 beta는 건드리지 않는다
            saved[name] = params[name].detach().clone()
            params[name].data.zero_()
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.size(0)
    for name, v in saved.items():
        params[name].data.copy_(v)
    return 100.0 * correct / max(total, 1)


# ----------------------------------------------------------------------------
# 결과 저장 / 재개
# ----------------------------------------------------------------------------
def results_path(tag: str | None = None) -> Path:
    """tag를 주면 results_<tag>.jsonl 에 쓴다.

    여러 GPU에서 sweep을 **동시에** 돌릴 때 한 파일에 append하면 레코드가 길어서
    (loss_curve + param_profile) 한 줄이 원자적으로 안 써지고 **줄이 섞여 깨진다.**
    프로세스마다 tag를 다르게 주면 파일이 분리되고, 읽을 때는 전부 합친다.
    """
    return RESULTS if not tag else OUT_DIR / f"results_{tag}.jsonl"


def results_files() -> list[Path]:
    """results.jsonl + results_*.jsonl 전부. 재개 판정과 보고는 항상 전체를 본다."""
    if not OUT_DIR.exists():
        return []
    return sorted(OUT_DIR.glob("results.jsonl")) + sorted(OUT_DIR.glob("results_*.jsonl"))


def load_done() -> set[str]:
    """이미 끝난 런의 key. 결과 파일 전부를 본다 — 병렬 스윕에서도 중복을 피한다."""
    return {rec["key"] for rec in read_results()
            if "key" in rec and "error" not in rec}


def append_result(rec: dict, tag: str | None = None):
    OUT_DIR.mkdir(exist_ok=True)
    with results_path(tag).open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()


def read_results() -> list[dict]:
    out = []
    for path in results_files():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # 동시 append로 깨진 줄이 있으면 건너뛴다
    return out


# ----------------------------------------------------------------------------
# 명령
# ----------------------------------------------------------------------------
CONDITIONS = [
    ("resnet18", "bn"),    # BatchNorm
    ("vitlite", "ln"),     # LayerNorm
    ("resnet18", "none"),  # 정규화 없음
]


def cmd_run(args):
    tag = getattr(args, "results_tag", None)
    fields = Cfg.__dataclass_fields__
    cfg = Cfg(**{k: v for k, v in vars(args).items() if k in fields})
    print(f"[run] {cfg.key()}")
    rec = train_one(cfg)
    if cfg.diag:
        # 같은 key의 본 실험 결과와 섞이지 않게 별도 파일에 쓴다 (results*.jsonl 집계에서 빠진다)
        OUT_DIR.mkdir(exist_ok=True)
        with (OUT_DIR / f"diag_{tag or 'main'}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    else:
        append_result(rec, tag)
    print(f"  -> diverged={rec['diverged']} ({rec['reason']})  acc={rec['test_acc']:.2f}"
          f"  spikes={rec['loss_spikes']}  bias={rec['n_bias_params']:,}/{rec['n_params']:,}")


def cmd_sweep(args):
    tag = getattr(args, "results_tag", None)
    done = set() if args.force else load_done()
    lrs = args.lrs or [0.0125, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8]
    seeds = args.seeds or [0, 1, 2, 3, 4]
    conds = [(a, n) for a, n in CONDITIONS
             if (not args.arch or a == args.arch) and (not args.norm or n == args.norm)]
    if not conds:
        raise SystemExit(f"조건이 없다: arch={args.arch} norm={args.norm}. CONDITIONS를 볼 것")
    blocks_list = args.blocks_list or ["2,2,2,2"]
    plan = []
    for arch, norm in conds:
        for bl in blocks_list:
            # vitlite는 깊이 축을 쓰지 않는다 — 중복 계획을 만들지 않도록 건너뛴다
            if arch == "vitlite" and bl != "2,2,2,2":
                continue
            for bias in (True, False):
                for lr in lrs:
                    for seed in seeds:
                        plan.append((arch, norm, bl, bias, lr, seed))
    todo = []
    for arch, norm, bl, bias, lr, seed in plan:
        cfg = Cfg(arch=arch, norm=norm, bias=bias, blocks=bl, lr=lr, seed=seed,
                  epochs=args.epochs, batch_size=args.batch_size,
                  wd_on_bias_norm=args.wd_on_bias_norm, subset=args.subset,
                  workers=args.workers, device=args.device, res_scale=args.res_scale)
        if cfg.key() not in done:
            todo.append(cfg)
    print(f"[sweep] 계획 {len(plan)}런 · 완료 {len(plan) - len(todo)} · 남은 {len(todo)}")
    print(f"        조건 {len(conds)} × 깊이 {len(blocks_list)} × bias 2 × LR {len(lrs)} × 시드 {len(seeds)}")
    for i, cfg in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {cfg.key()}")
        try:
            rec = train_one(cfg, verbose=args.verbose)
        except RuntimeError as e:  # OOM 등은 기록하고 계속
            print(f"  !! 실패: {e}")
            append_result({"cfg": asdict(cfg), "key": cfg.key(), "error": str(e)}, tag)
            continue
        append_result(rec, tag)
        print(f"  -> diverged={rec['diverged']} acc={rec['test_acc']:.2f}"
              f" spikes={rec['loss_spikes']} ({rec['seconds']}s)")


def cmd_report(args):
    recs = [r for r in read_results() if "error" not in r and "cfg" in r]
    # res_scale 고정 대조 런은 기본 표와 섞지 않는다(깊이 x bias 표가 오염된다)
    n_rs = sum(1 for r in recs if r["cfg"].get("res_scale", 0) > 0)
    recs = [r for r in recs if r["cfg"].get("res_scale", 0) <= 0]
    if n_rs:
        print(f"(res_scale 고정 런 {n_rs}개는 이 표에서 뺐다 — code/analyze_stability.py 에서 본다)\n")
    if not recs:
        print("결과 없음. sweep을 먼저 돌릴 것.")
        return

    def gkey(c):
        """그룹 키. 깊이(blocks)를 포함한다 — 2026-10-13 지도교수이 제안한 축."""
        return (c["arch"], c["norm"], c.get("blocks", "2,2,2,2"), c["bias"])

    def depth_of(blocks):
        return 2 + 2 * sum(int(x) for x in blocks.split(",") if x.strip())

    def glabel(arch, norm, blocks, bias):
        d = f"/{depth_of(blocks)}층" if arch == "resnet18" else ""
        return f"{arch}/{norm}{d}/bias={'on' if bias else 'off'}"

    # 조건별 '발산 전 최대 학습률' = 시드 전체가 수렴한 가장 큰 LR
    buckets: dict[tuple, dict[float, list[bool]]] = {}
    for r in recs:
        c = r["cfg"]
        buckets.setdefault(gkey(c), {}).setdefault(c["lr"], []).append(not r["diverged"])

    def max_lr(lrmap, how="all"):
        if how == "all":
            ok = [lr for lr, oks in lrmap.items() if all(oks)]
        else:
            ok = [lr for lr, oks in lrmap.items() if sum(oks) > len(oks) / 2]
        return max(ok) if ok else 0.0

    print(f"\n{'조건':<34} {'최대LR(전시드)':>14} {'최대LR(과반)':>13} {'시드':>5}")
    print("-" * 70)
    for key, lrmap in sorted(buckets.items()):
        nseed = max(len(v) for v in lrmap.values())
        print(f"{glabel(*key):<34} {max_lr(lrmap, 'all'):>14g}"
              f" {max_lr(lrmap, 'maj'):>13g} {nseed:>5}")

    print(f"\n{'조건':<34} {'정확도(평균±σ)':>17} {'스파이크':>9} {'bias 0화':>10}")
    print("-" * 74)
    for key in sorted(buckets):
        rs = [r for r in recs if gkey(r["cfg"]) == key and not r["diverged"]]
        if not rs:
            continue
        best_lr = max(r["cfg"]["lr"] for r in rs)
        at_best = [r for r in rs if r["cfg"]["lr"] == best_lr]
        accs = [r["test_acc"] for r in at_best]
        zb = [r["test_acc_bias_zeroed"] for r in at_best if r.get("test_acc_bias_zeroed") is not None]
        sd = statistics.stdev(accs) if len(accs) > 1 else 0.0
        print(f"{glabel(*key):<34} {statistics.mean(accs):>11.2f} ±{sd:<4.2f}"
              f" {statistics.mean(r['loss_spikes'] for r in at_best):>9.1f}"
              f" {(statistics.mean(zb) if zb else float('nan')):>10.2f}")
    print("\n주: '최대LR(전시드)'는 모든 시드가 수렴한 가장 큰 LR — 스윕 격자 안에서만 의미 있다.")
    print("    'bias 0화'는 학습 후 bias를 0으로 둔 평가(민감도)이지 bias 없이 학습한 것이 아니다.")

    # ---- 깊이 x bias — 2026-10-13 지도교수 가설의 검정 ----
    # "레이어가 적을 때에는 바이어스 역할이 클 거 같아. 어느 수준으로 쌓다 보면 상쇄된다"
    depths: dict[tuple, dict[bool, float]] = {}
    for key, lrmap in buckets.items():
        arch, norm, blocks, bias = key
        if arch != "resnet18":
            continue
        depths.setdefault((norm, depth_of(blocks)), {})[bias] = max_lr(lrmap, "all")
    if len({d for _, d in depths}) > 1:
        print(f"\n[깊이 x bias] 지도교수 가설: 얕으면 bias 역할이 크고 깊어지면 상쇄된다")
        print(f"{'정규화':<10} {'깊이':>7} {'bias on':>9} {'bias off':>9} {'off/on':>8}")
        print("-" * 48)
        for norm, depth in sorted(depths):
            v = depths[(norm, depth)]
            on, off = v.get(True, 0.0), v.get(False, 0.0)
            ratio = (off / on) if on else float("nan")
            print(f"{norm:<10} {depth:>6}층 {on:>9g} {off:>9g} {ratio:>8.2f}")
        print("    해석: off/on > 1 이면 bias를 뺀 쪽이 더 큰 LR을 견딘다(PaLM 주장 방향).")
        print("    지도교수 가설이 맞으면 깊어질수록 이 비율이 1로 수렴한다.")
        print("    주: BatchNorm 조건은 beta가 bias를 흡수하므로 깊이와 무관하게 1 근처여야")
        print("        정상이다 — 대조군이고, 1에서 크게 벗어나면 구현을 의심할 것.")
        print("    주: res_scale(1/sqrt(L))은 깊이에 따라 바뀌지만 bias on/off 비교는 같은")
        print("        깊이 안에서만 하므로 비율 자체에는 교란이 아니다.")

    # 정규화 beta 흡수 검사 — "왜 그러냐"에 답하는 측정
    print(f"\n[정규화 beta 흡수] bias를 끈 조건에서 beta가 그 역할을 떠안는가")
    print(f"{'조건':<34} {'beta L2 평균':>13} {'beta |평균|':>12} {'런':>4}")
    print("-" * 66)
    rows = []
    for key in sorted(buckets):
        arch, norm, blocks, bias = key
        if norm == "none":
            continue  # 정규화가 없으니 beta도 없다
        rs = [r for r in recs if gkey(r["cfg"]) == key
              and not r["diverged"] and r.get("param_profile")]
        if not rs:
            continue
        l2s, ams = [], []
        for r in rs:
            betas = [v for v in r["param_profile"].values() if v["kind"] == "norm_beta"]
            if betas:
                l2s.append(statistics.mean(v["l2"] for v in betas))
                ams.append(statistics.mean(abs(v["mean"]) for v in betas))
        if not l2s:
            continue
        print(f"{glabel(*key):<34} {statistics.mean(l2s):>13.4f} {statistics.mean(ams):>12.4f} {len(l2s):>4}")
        rows.append((arch, norm, blocks, bias, statistics.mean(l2s)))
    for arch, norm, blocks in {(a, n, bl) for a, n, bl, _, _ in rows}:
        on = [v for a, n, bl, b, v in rows if (a, n, bl, b) == (arch, norm, blocks, True)]
        off = [v for a, n, bl, b, v in rows if (a, n, bl, b) == (arch, norm, blocks, False)]
        if on and off:
            d = 100 * (off[0] - on[0]) / on[0] if on[0] else float("nan")
            tag = glabel(arch, norm, blocks, True).rsplit("/", 1)[0]
            print(f"  -> {tag}: bias를 끄면 beta L2가 {d:+.1f}% 변한다"
                  f" ({'흡수 징후' if d > 5 else '흡수 징후 없음'})")
    print("    주: 이 수치는 상관이지 인과가 아니다. 층별 분포는 param_profile 원자료를 볼 것.")

def cmd_smoke(args):
    """CPU에서 파이프라인만 검증한다. 과학적 의미 없음 — 돌아가는지만 본다."""
    print(f"torch {torch.__version__} · cuda {torch.cuda.is_available()} · {platform.node()}")
    print("\n[1] bias 항 수 — 정규화의 beta는 세지 않는다 (함정 2)")
    print(f"  {'설정':<28} {'bias 항':>9} {'정규화 param':>12} {'전체':>12} {'bias 비율':>9}")
    for arch, norm in CONDITIONS:
        for bias in (True, False):
            m = build_model(arch, norm, bias, True)
            nb, nn_, nt = count_bias(m)
            label = f"{arch}/{norm}/bias={'on' if bias else 'off'}"
            print(f"  {label:<28} {nb:>9,} {nn_:>12,} {nt:>12,} {100 * nb / nt:>8.3f}%")

    print("\n[2] 짧은 학습 — 손실이 내려가는지만 본다 (subset 1024, 3에폭, CPU)")
    print("     판정이 stuck으로 나오는 것은 정상이다: 1024장 3에폭으로는 아직 못 배운다")
    for arch, norm in CONDITIONS:
        for bias in (True, False):
            cfg = Cfg(arch=arch, norm=norm, bias=bias, lr=0.05, epochs=3, batch_size=64,
                      subset=1024, augment=False, warmup_epochs=1, device="cpu")
            rec = train_one(cfg, verbose=False)
            curve = " -> ".join(f"{v:.3f}" for v in rec["loss_curve"])
            label = f"{arch}/{norm}/bias={'on' if bias else 'off'}"
            print(f"  {label:<28} {curve}   [{rec['reason']}]  {rec['seconds']}s")

    print("\n[3] 발산 판정 분기 확인")
    for lr, expect in [(5.0, "blowup 또는 stuck"), (1e4, "nan")]:
        cfg = Cfg(arch="resnet18", norm="none", bias=True, lr=lr, epochs=3, batch_size=64,
                  subset=1024, augment=False, device="cpu")
        rec = train_one(cfg, verbose=False)
        print(f"  lr={lr:<8g} -> diverged={rec['diverged']:<5} {rec['reason']}"
              f"   (기대: {expect})")

    print("\n[4] bias 0화 평가가 정규화 beta를 건드리지 않는지")
    cfg = Cfg(arch="resnet18", norm="bn", bias=True, lr=0.05, epochs=1, batch_size=64,
              subset=1024, augment=False, device="cpu")
    set_seed(0)
    m = build_model("resnet18", "bn", True, True)
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    _, test_loader = get_loaders(64, 0, subset=1024, augment=False)
    evaluate(m, test_loader, torch.device("cpu"), zero_bias=True)
    changed = [n for n, p in m.named_parameters() if not torch.equal(p.detach(), before[n])]
    norm_names = norm_param_names(m)
    print(f"  평가 후 값이 바뀐 파라미터: {len(changed)}개 (0이어야 복원 성공)")
    print(f"  0화 대상 bias 항 {len(bias_param_names(m))}개 · 정규화 파라미터"
          f" {len(norm_names)}개는 대상에서 제외됨")

    print("\n[5] 깊이 축 (2026-10-13 지도교수 제안) — 구조와 1-step 기울기 스케일")
    print("     기울기 노름이 깊이마다 다르면 LR 격자를 깊이별로 따로 잡아야 한다.")
    print(f"  {'설정':<30} {'층':>4} {'res_scale':>10} {'bias항':>8} {'전체':>11} {'|grad|':>9}")
    train_loader, _ = get_loaders(64, 0, subset=1024, augment=False)
    xb, yb = next(iter(train_loader))
    for blocks in ("1,1,1,1", "2,2,2,2", "3,4,6,3"):
        bt = tuple(int(v) for v in blocks.split(","))
        for norm in ("none", "bn"):
            for bias in (True, False):
                set_seed(0)
                m = build_model("resnet18", norm, bias, True, bt)
                nb, _, nt = count_bias(m)
                rs = m.layers[0][0].res_scale
                m.zero_grad(set_to_none=True)
                F.cross_entropy(m(xb), yb).backward()
                gn = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in m.parameters()
                                   if p.grad is not None))
                label = f"resnet/{norm}/{blocks}/bias={'on' if bias else 'off'}"
                print(f"  {label:<30} {2 + 2 * sum(bt):>4} {rs:>10.3f}"
                      f" {nb:>8,} {nt:>11,} {gn:>9.3f}")
    print("     주: res_scale은 norm=none에서만 1/sqrt(L)로 걸린다(bn은 1.0).")
    print("         깊이에 따라 값이 바뀌지만 bias on/off 비교는 같은 깊이 안에서만 한다.")

    print("\n파이프라인 정상. GPU에서 sweep을 돌릴 것.")


# ----------------------------------------------------------------------------
# 층별 linear probe — "bias를 빼면 결정이 일어나는 층이 움직이는가"
#
# 설계 근거: 05_주제/확정_주제.md §13
#   - 도구는 GAIL ②(CVPR 2026)가 쓴 것과 같다 = Alain & Bengio 2016의
#     linear classifier probe. 층마다 선형 분류기를 따로 학습해 그 층의
#     표현이 얼마나 분류 가능한지 본다.
#   - 지표 이름은 **prediction depth** (Baldock, Maennel, Neyshabur,
#     NeurIPS 2021)를 쓴다. 2021년에 정립된 용어이므로 새로 만들지 않는다.
#     원전 정의: 네트워크의 **최종 예측이 이미 (실질적으로) 결정된** 뒤의
#     은닉층 수. 원전은 k-NN probe, 우리는 linear probe이므로 **값은 직접
#     비교할 수 없다** — 조건 간 상대 비교로만 쓴다.
# ----------------------------------------------------------------------------
def ckpt_path(cfg: Cfg) -> Path:
    """런 하나의 체크포인트 경로. key를 파일명으로 쓰되 윈도에서 금지된 문자를 바꾼다."""
    safe = re.sub(r"[^A-Za-z0-9._,=-]", "_", cfg.key())
    return OUT_DIR / "ckpt" / f"{safe}.pt"


def probe_points(model: nn.Module) -> list[tuple[str, nn.Module, bool]]:
    """(이름, 모듈, relu를 씌울지) 목록.

    ResNetCifar의 forward는 `F.relu(self.n1(self.conv1(x)))` 뒤에 블록들을 지난다.
    - stem은 `n1`에 훅을 걸면 **relu 이전** 값이 잡히므로 relu를 직접 씌운다.
    - BasicBlock은 forward가 이미 `F.relu(...)`를 반환하므로 그대로 쓴다.
    """
    if not isinstance(model, ResNetCifar):
        raise SystemExit("probe는 resnet18 계열만 지원한다 (vitlite는 2단계)")
    pts: list[tuple[str, nn.Module, bool]] = [("stem", model.n1, True)]
    for si, stage in enumerate(model.layers):
        for bi, blk in enumerate(stage):
            pts.append((f"s{si}b{bi}", blk, False))
    return pts


@torch.no_grad()
def extract_features(model, loader, device, pts, limit=None):
    """층별 **공간평균 풀링된** 특징과 모델 자신의 최종 예측을 한 번에 뽑는다.

    풀링을 하는 이유: 층마다 해상도·채널이 달라 평탄화하면 차원이 수십만이 되고
    probe가 층 간 비교 불가능해진다. GAIL ②·Alain&Bengio도 풀링된 표현을 쓴다.
    """
    store: dict[str, torch.Tensor] = {}
    hooks = []
    for name, mod, do_relu in pts:
        def mk(nm, r):
            def hook(_m, _i, out):
                t = F.relu(out) if r else out
                store[nm] = F.adaptive_avg_pool2d(t, 1).flatten(1).detach()
            return hook
        hooks.append(mod.register_forward_hook(mk(name, do_relu)))

    feats = {name: [] for name, _, _ in pts}
    ys, finals = [], []
    model.eval()
    seen = 0
    try:
        for x, y in loader:
            out = model(x.to(device, non_blocking=True))
            for name, _, _ in pts:
                feats[name].append(store[name].float().cpu())
            ys.append(y)
            finals.append(out.argmax(1).cpu())
            seen += y.size(0)
            if limit and seen >= limit:
                break
    finally:
        for h in hooks:
            h.remove()
    return ({k: torch.cat(v) for k, v in feats.items()},
            torch.cat(ys), torch.cat(finals))


def fit_linear_probe(Xtr, ytr, Xte, device, epochs=40, lr=1e-2, wd=1e-4, bs=1024):
    """캐시된 특징 위에 선형 분류기 하나. 학습된 네트워크는 건드리지 않는다."""
    mu = Xtr.mean(0, keepdim=True)
    sd = Xtr.std(0, keepdim=True).clamp_min(1e-6)
    Xtr_n = ((Xtr - mu) / sd).to(device)
    Xte_n = ((Xte - mu) / sd).to(device)
    ytr_d = ytr.to(device)

    lin = nn.Linear(Xtr_n.shape[1], NUM_CLASSES).to(device)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = Xtr_n.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(lin(Xtr_n[idx]), ytr_d[idx]).backward()
            opt.step()
        sched.step()
    with torch.no_grad():
        return lin(Xte_n).argmax(1).cpu()


def prediction_depth(layer_preds: list[torch.Tensor], final_pred: torch.Tensor) -> torch.Tensor:
    """Baldock et al. 2021의 prediction depth.

    예제별로 **그 층부터 끝까지 전부** 최종 예측과 같아지는 가장 이른 층 번호.
    끝까지 한 번도 일치하지 않으면 L(= 층 수)을 준다.
    """
    L = len(layer_preds)
    match = torch.stack([(p == final_pred) for p in layer_preds])  # [L, N]
    # 뒤에서부터 누적 AND → suffix_all[k] = k..L-1 전부 일치하는가
    suffix_all = torch.ones_like(match)
    acc = torch.ones_like(match[0])
    for k in range(L - 1, -1, -1):
        acc = acc & match[k]
        suffix_all[k] = acc
    depth = torch.full((match.shape[1],), float(L))
    for k in range(L - 1, -1, -1):
        depth[suffix_all[k]] = float(k)
    return depth


def cmd_probe(args):
    device = pick_device(args.device)
    ck_dir = OUT_DIR / "ckpt"
    files = sorted(ck_dir.glob("*.pt")) if ck_dir.exists() else []
    if not files:
        raise SystemExit(f"체크포인트가 없다: {ck_dir}\n"
                         f"  sweep/run에 --save-ckpt 를 주고 다시 돌릴 것")
    if args.filter:
        files = [f for f in files if all(t in f.name for t in args.filter)]
        if not files:
            raise SystemExit(f"--filter {args.filter} 에 맞는 체크포인트가 없다")

    train_loader, test_loader = get_loaders(256, args.workers, augment=False)
    rows = []
    for f in files:
        blob = torch.load(f, map_location="cpu", weights_only=False)
        cfg = Cfg(**blob["cfg"])
        model = build_model(cfg.arch, cfg.norm, cfg.bias,
                            not cfg.strip_norm_affine, cfg.blocks_tuple(),
                            cfg.res_scale, cfg.bias_scope, cfg.logit_scale).to(device)
        model.load_state_dict(blob["state_dict"])
        pts = probe_points(model)

        Ftr, ytr, _ = extract_features(model, train_loader, device, pts, limit=args.fit_n)
        Fte, yte, final = extract_features(model, test_loader, device, pts)

        accs, preds = [], []
        for name, _, _ in pts:
            p = fit_linear_probe(Ftr[name], ytr, Fte[name], device, epochs=args.probe_epochs)
            preds.append(p)
            accs.append(100.0 * (p == yte).float().mean().item())
        pd = prediction_depth(preds, final)

        rec = {
            "key": cfg.key(), "arch": cfg.arch, "norm": cfg.norm, "bias": cfg.bias,
            "blocks": cfg.blocks, "n_layers": cfg.n_layers(), "lr": cfg.lr, "seed": cfg.seed,
            "probe_points": [n for n, _, _ in pts],
            "probe_acc": [round(a, 2) for a in accs],
            "final_acc": round(100.0 * (final == yte).float().mean().item(), 2),
            "pred_depth_mean": round(pd.mean().item(), 3),
            "pred_depth_median": round(pd.median().item(), 3),
            "n_probe_points": len(pts),
            "fit_n": args.fit_n, "probe_epochs": args.probe_epochs,
        }
        rows.append(rec)
        with (OUT_DIR / "probe.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[probe] {cfg.key()}")
        print(f"  층별 정확도: {' '.join(f'{a:.1f}' for a in accs)}")
        print(f"  최종 {rec['final_acc']:.2f} · prediction depth 평균 {rec['pred_depth_mean']:.2f}"
              f" / {len(pts)}지점")

    # 조건별 비교 — bias on/off가 결정 위치를 움직이는가
    print(f"\n{'조건':<34} {'최종acc':>7} {'PD평균':>7} {'PD/지점수':>9}")
    print("-" * 62)
    for r in sorted(rows, key=lambda r: (r["norm"], r["n_layers"], not r["bias"])):
        d = f"/{r['n_layers']}층"
        label = f"{r['arch']}/{r['norm']}{d}/bias={'on' if r['bias'] else 'off'}"
        print(f"{label:<34} {r['final_acc']:>7.2f} {r['pred_depth_mean']:>7.2f}"
              f" {r['pred_depth_mean'] / r['n_probe_points']:>9.3f}")
    print("\n주: prediction depth는 **상대 비교용**이다. Baldock et al. 2021은 k-NN probe를")
    print("    썼고 우리는 linear probe이므로 원전 수치와 직접 비교하면 안 된다.")
    print("    'PD/지점수'를 보면 깊이가 다른 모델끼리도 비교할 수 있다.")
    print(f"    결과는 {OUT_DIR / 'probe.jsonl'} 에 누적된다.")

def main():
    p = argparse.ArgumentParser(description="bias 제거와 학습 안정성 실험")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q):
        q.add_argument("--epochs", type=int, default=30)
        q.add_argument("--batch-size", type=int, default=128)
        q.add_argument("--wd-on-bias-norm", action="store_true",
                       help="bias/정규화 파라미터에도 weight decay를 건다 (기본: 걸지 않음)")
        q.add_argument("--subset", type=int, default=0, help="학습 데이터 앞 N장만 (디버그용)")
        q.add_argument("--workers", type=int, default=0)
        q.add_argument("--device", default="auto")
        q.add_argument("--save-ckpt", action="store_true",
                       help="수렴한 런의 가중치를 07_실험/ckpt/ 에 저장한다 "
                            "(probe 명령에 필요. 발산한 런은 저장하지 않는다)")
        q.add_argument("--res-scale", type=float, default=0.0,
                       help="norm=none의 residual 배율을 깊이와 무관한 고정값으로 (기본 0 = 1/sqrt(L))")
        q.add_argument("--results-tag", default=None,
                       help="결과를 results_<TAG>.jsonl 에 쓴다. 여러 GPU에서 동시에 "
                            "sweep을 돌릴 때 **반드시** 프로세스마다 다르게 줄 것 "
                            "— 한 파일에 같이 append하면 줄이 섞여 깨진다")

    q = sub.add_parser("run", help="한 조건 1회 학습")
    q.add_argument("--arch", default="resnet18", choices=["resnet18", "vitlite"])
    q.add_argument("--norm", default="bn", choices=["bn", "ln", "none"])
    q.add_argument("--bias", default="on", choices=["on", "off"])
    q.add_argument("--blocks", default="2,2,2,2",
                   help="깊이 축. 스테이지별 BasicBlock 수. 1,1,1,1=10층 / 2,2,2,2=18층 / 3,4,6,3=34층")
    q.add_argument("--lr", type=float, default=0.1)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--strip-norm-affine", action="store_true",
                   help="정규화의 gamma/beta까지 제거 — bias 제거와 다른 개입이므로 따로 보고할 것")
    q.add_argument("--bias-scope", default="all", choices=["all", "early", "late", "fc"],
                   help="--bias on 일 때 bias를 둘 부분. early = stem + 1단계 블록, "
                        "late = 2~4단계 블록, fc = 분류층만 (기본 all)")
    q.add_argument("--logit-scale", action="store_true",
                   help="원인 측정 3차: 로짓에 학습 스칼라 1개를 곱한다(동차성 유지 대조군, resnet18만)")
    q.add_argument("--zero-norm-beta", action="store_true",
                   help="11-15: 정규화 층의 beta만 0으로 고정(gamma는 학습). key에 |beta0 으로 기록")
    q.add_argument("--optimizer", default="sgd", choices=["sgd", "adamw"],
                   help="기본 sgd(nesterov). vitlite는 adamw로 돌린다 — key에 기록된다")
    q.add_argument("--wd", type=float, default=5e-4,
                   help="weight decay (기본 5e-4). 기본값이 아니면 key에 기록된다")
    q.add_argument("--diag", action="store_true",
                   help="원인 측정: 고정 배치 512장으로 층별 죽은 ReLU·활성값 크기를 기록한다. "
                        "결과는 07_실험/diag_<TAG>.jsonl (본 결과 집계에 섞이지 않는다)")
    common(q)
    q.set_defaults(func=lambda a: cmd_run(_fix_bias(a)))

    q = sub.add_parser("sweep", help="최대 LR 스윕 (본 실험)")
    q.add_argument("--arch", default=None, choices=["resnet18", "vitlite"])
    q.add_argument("--norm", default=None, choices=["bn", "ln", "none"],
                   help="조건을 하나만 돌린다. 정규화별로 LR 격자가 달라야 하므로 보통 같이 쓴다")
    q.add_argument("--blocks-list", nargs="*", default=None, metavar="BLOCKS",
                   help='깊이 축 목록. 예: --blocks-list 1,1,1,1 2,2,2,2 3,4,6,3 (기본: 2,2,2,2만)')
    q.add_argument("--lrs", type=float, nargs="*")
    q.add_argument("--seeds", type=int, nargs="*")
    q.add_argument("--force", action="store_true", help="끝난 런도 다시 돌린다")
    q.add_argument("--verbose", action="store_true")
    common(q)
    q.set_defaults(func=cmd_sweep)

    q = sub.add_parser("report", help="결과 표")
    q.set_defaults(func=cmd_report)

    q = sub.add_parser("probe", help="층별 linear probe — 결정이 일어나는 층을 잰다")
    q.add_argument("--filter", nargs="*", default=None, metavar="SUBSTR",
                   help="체크포인트 파일명에 이 문자열이 모두 들어간 것만. 예: --filter none bias=off")
    q.add_argument("--fit-n", type=int, default=10000,
                   help="probe 학습에 쓸 학습 데이터 수 (기본 10000)")
    q.add_argument("--probe-epochs", type=int, default=40)
    q.add_argument("--workers", type=int, default=0)
    q.add_argument("--device", default="auto")
    q.set_defaults(func=cmd_probe)

    q = sub.add_parser("smoke", help="CPU 파이프라인 검증")
    q.set_defaults(func=cmd_smoke)

    args = p.parse_args()
    args.func(args)


def _fix_bias(args):
    args.bias = args.bias == "on"
    return args


if __name__ == "__main__":
    main()

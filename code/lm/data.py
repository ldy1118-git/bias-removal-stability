"""FineWeb GPT-2 토큰 파일 읽기. 사전 설계 §4.1·§4.2.

파일은 kjj0/fineweb10B-gpt2(llm.c 형식): int32 256개 헤더(매직 20240520, 버전 1, 토큰 수) 뒤에 uint16 토큰.
- 학습: 학습 파일들을 512토큰 덩어리로 나누고(입력 512 + 정답용 1토큰, 이웃 덩어리와 1토큰 겹침),
  시드별 생성기로 섞어 앞에서부터 쓴다. 같은 덩어리를 두 번 쓰지 않는다.
- 검증: 검증 파일 앞에서부터 같은 방식의 덩어리를 차례로 쓴다(모든 런이 같은 토큰).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from common import DATA

MAGIC, VERSION, HEADER_INTS = 20240520, 1, 256
DATA_SEED_TAG = 0xDA7A      # 데이터 순서 생성기를 초기화 생성기와 분리하기 위한 값


def train_files(n: int) -> list[Path]:
    return [DATA / f"fineweb_train_{i:06d}.bin" for i in range(1, n + 1)]


def val_file() -> Path:
    return DATA / "fineweb_val_000000.bin"


def read_header(path) -> int:
    h = np.fromfile(path, dtype=np.int32, count=HEADER_INTS)
    if h[0] != MAGIC or h[1] != VERSION:
        raise ValueError(f"{path}: 헤더가 다르다 {h[:3].tolist()}")
    n = int(h[2])
    size = os.path.getsize(path)
    if size != HEADER_INTS * 4 + 2 * n:
        raise ValueError(f"{path}: 파일 크기 {size}가 헤더의 토큰 수 {n}과 맞지 않는다")
    return n


def open_tokens(path) -> np.memmap:
    n = read_header(path)
    return np.memmap(path, dtype=np.uint16, mode="r", offset=HEADER_INTS * 4, shape=(n,))


class ChunkSampler:
    """학습 덩어리를 시드별 순서로 꺼낸다. 마이크로 배치 크기와 상관없이 꺼내는 순서는 같다."""

    def __init__(self, files, T: int, seed: int):
        self.toks = [open_tokens(f) for f in files]
        self.T = T
        counts = [(len(t) - 1) // T for t in self.toks]
        self.offsets = np.cumsum([0] + counts)
        self.n = int(self.offsets[-1])
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, DATA_SEED_TAG])))
        self.perm = rng.permutation(self.n)
        self.pos = 0

    def next(self, b: int) -> torch.Tensor:
        if self.pos + b > self.n:
            raise RuntimeError(f"학습 덩어리 {self.n}개를 다 썼다. 학습 파일을 더 받아야 한다(반복 사용 금지, 설계 §4.2).")
        idx = self.perm[self.pos:self.pos + b]
        self.pos += b
        fi = np.searchsorted(self.offsets, idx, side="right") - 1
        out = np.empty((b, self.T + 1), dtype=np.int64)
        for j in range(b):
            s = int(idx[j] - self.offsets[fi[j]]) * self.T
            out[j] = self.toks[fi[j]][s:s + self.T + 1]
        return torch.from_numpy(out)


def val_batch(val: np.memmap, start: int, b: int, T: int) -> torch.Tensor:
    """검증 덩어리 start ~ start+b-1 (덩어리 i는 토큰 i*T ~ i*T+T)."""
    out = np.empty((b, T + 1), dtype=np.int64)
    for j in range(b):
        s = (start + j) * T
        out[j] = val[s:s + T + 1]
    return torch.from_numpy(out)


def load_meta() -> dict:
    p = DATA / "meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

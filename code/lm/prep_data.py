"""데이터 준비(설계 §4.1, §6 P0-5): FineWeb GPT-2 토큰 파일을 받고, 헤더로 토큰 수를 확인하고,
학습 데이터만으로 유니그램 엔트로피를 계산해 data/fineweb10B-gpt2/meta.json에 쓴다.

    python code/lm/prep_data.py --train-files 4
    python code/lm/prep_data.py --train-files 4 --no-download     # 이미 받은 파일만 확인
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, SEQ  # noqa: E402
from data import open_tokens, read_header, train_files, val_file  # noqa: E402

URL = "https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/resolve/main/{}"
EOT = 50256      # GPT-2 <|endoftext|>: 문서 경계


def download(path: Path) -> str:
    if path.exists():
        try:
            read_header(path)
            return "이미 있음"
        except Exception:
            path.unlink()
    tmp = path.with_name(path.name + ".part")
    t0 = time.time()
    urllib.request.urlretrieve(URL.format(path.name), tmp)
    read_header(tmp)
    tmp.rename(path)
    return f"받음 {path.stat().st_size / 2 ** 20:.0f}MB, {time.time() - t0:.0f}s"


def token_counts(path: Path, step: int = 50_000_000):
    t = open_tokens(path)
    c = np.zeros(65536, dtype=np.int64)
    for s in range(0, len(t), step):
        c += np.bincount(np.asarray(t[s:s + step]), minlength=65536)
    return len(t), c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-files", type=int, default=4)
    ap.add_argument("--no-download", action="store_true")
    a = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    files = [val_file()] + train_files(a.train_files)
    if not a.no_download:
        for f in files:
            print(f"{f.name}: {download(f)}", flush=True)

    meta = {"files": {}, "made": time.strftime("%Y-%m-%d %H:%M:%S"), "source": URL.format("")}
    total = np.zeros(65536, dtype=np.int64)
    n_train = 0
    n_chunks = 0
    for f in train_files(a.train_files):
        n, c = token_counts(f)
        meta["files"][f.name] = n
        total += c
        n_train += n
        n_chunks += (n - 1) // SEQ
    nv, cv = token_counts(val_file())
    meta["files"][val_file().name] = nv
    p = total[total > 0] / total.sum()
    meta.update({
        "train_tokens": int(n_train),
        "train_chunks": int(n_chunks),
        "val_tokens": int(nv),
        "unigram_entropy": float(-(p * np.log(p)).sum()),      # nats. 학습 데이터만 사용
        "max_token_id_train": int(np.nonzero(total)[0].max()),
        "max_token_id_val": int(np.nonzero(cv)[0].max()),
        "eot_train": int(total[EOT]),
        "eot_val": int(cv[EOT]),
    })
    (DATA / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

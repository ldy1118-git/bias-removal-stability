# bias를 빼도 괜찮은가: 대형 모델의 bias 제거 관습을 소형 모델에서 검증하다

**Is It Safe to Remove Bias Terms? Testing a Large-Model Convention on Small Models**

임대윤 (Daeyun Lim) · 수원대학교 AI데이터과학부 · 캡스톤디자인1 (2026)
📄 [논문 (PDF)](paper/bias_paper.pdf) · 🖼️ [포스터 (PDF)](poster/bias_poster.pdf)

---

## English summary

Large language models such as PaLM and OLMo remove all bias terms from their linear layers "to improve training stability",
and Falcon reports that doing so does not hurt accuracy. The convention has spread to small-model training code (e.g., nanoGPT),
yet neither claim has been measured directly. We test **both claims** on CIFAR-100 by training about 1,400 small models from scratch
that differ only in whether bias terms are present, sweeping the learning rate up to divergence.

- **Claim 1 — "removing bias stabilizes training": not observed.** In none of the 10 conditions (ResNets with/without BatchNorm, small ViTs with LayerNorm
  or OLMo-style non-parametric LayerNorm) did removing bias reduce divergence, learning-rate sensitivity (the metric of Wortsman et al., ICLR 2024), or loss spikes.
- **Claim 2 — "removing bias costs nothing": holds only with normalization.** Without normalization, bias-free ResNets lose accuracy at every learning rate
  that trains reliably (3.6–5.0 pp at lr 0.4; still present after 3× longer training). Adding only BatchNorm to the *same* ResNet removes the loss at all three depths,
  and the loss does not return when BatchNorm's β is fixed to zero — so it is the normalization itself, not β, that makes bias unnecessary.
- **Where the loss comes from:** keeping only the 100 classifier biases (2% of all biases) recovers 41% of the loss.

All follow-up comparisons were designed as single-factor comparisons within the same model, with decision rules written down before the results were seen
([pre-registration notes, Korean](docs/추가실험_사전설계.md)).

---

## 한 줄 요약

**bias를 빼서 학습이 안정되는 효과는 어떤 조건에서도 관찰되지 않았고, "빼도 정확도가 떨어지지 않는다"는 정규화 층이 있을 때만 맞았다.**

## 배경과 질문

PaLM·OLMo 같은 대형 언어 모델은 "학습 안정성을 위해" 선형층의 bias를 모두 뺐고, Falcon은 빼도 평가 점수가 떨어지지 않는다고 확인했다.
이 관습은 소형 GPT 학습 코드(nanoGPT)로도 퍼졌다. 그러나 PaLM·OLMo는 이 선택을 모델 구조 설명의 한두 문장으로만 적었을 뿐 측정 결과를 내지 않았다.
이 관습에 담긴 두 주장을 소형 모델에서 직접 검증했다.

| | 주장 | 출처 | 검증 |
|---|---|---|---|
| ① | bias를 빼면 학습이 더 안정된다 | PaLM, OLMo | 실험 1 |
| ② | bias를 빼도 정확도가 떨어지지 않는다 | Falcon, nanoGPT | 실험 2 · 3 |

## 실험 설계

CIFAR-100에서 bias 유무만 다르고 나머지는 모두 같은 모델을 처음부터 학습했다(30에폭, 배치 128, SGD/AdamW, 그래디언트 클리핑 없음).
학습률을 2배 간격으로 올려 발산이 시작되는 구간을 찾고, 그 구간을 1.19배 간격·seed 6개로 다시 쟀다.

| 조건 | 모델 | 정규화 | 역할 |
|---|---|---|---|
| A | ResNet 10·18·34층 (residual 배율 1/√L) | 없음 | bias를 대신할 층이 없는 조건 |
| N | A와 같은 ResNet · 같은 배율 | BatchNorm | A에 정규화 층만 추가 |
| Nβ0 | ResNet-18 | BatchNorm, β = 0 | N에서 β만 제거 |
| B | ResNet-18 (배율 1) | BatchNorm | 표준 ResNet (참고) |
| C | ViT-Lite (7블록) | LayerNorm | 대형 언어 모델과 설계 공유 |
| D | ViT-Lite (7블록) | LayerNorm, γ·β 제거 | OLMo의 설정 |

**안정성 지표:** 같은 학습률에서의 발산 비율(같은 학습률끼리 bias 라벨을 섞는 순열 검정), 학습률 민감도(학습률을 올릴 때 정확도가 최고점보다 평균 얼마나 나빠지는가, Wortsman 등의 척도), loss 급등(loss spike).
**비교 원칙:** 조건 사이의 비교는 같은 모델·같은 배율에서 한 요인만 다를 때만 한다(A–N, N–Nβ0, C–D).

## 핵심 결과

### 실험 1 · 주장 ①: bias를 빼도 더 안정되지 않았다

![그림 1](figures/fig1_exp1_stability.png)

- 10개 조건 모두 발산 횟수 차이가 유의하지 않았다(p ≥ 0.22).
- 학습률 민감도 차이(bias 없음 − 있음)의 95% 구간이 0 아래(= bias를 빼서 더 안정)인 조건은 하나도 없었다.
  대형 언어 모델 설정인 ViT에서는 C +0.4 [−0.6, +1.5], D +0.2 [−0.9, +1.1]로 구간이 좁다.
- 쓸 만한 학습률(최고 정확도에서 10%p 이내)에서는 bias 유무와 관계없이 loss 급등이 거의 없었다.

### 실험 2 · 주장 ②: 정규화 층이 없을 때만 성능이 떨어진다

![그림 3](figures/fig3_exp2_normalization.png)

| ResNet (같은 배율) | 정규화 층 없음 (A): 있음 → 없음 | BatchNorm 있음 (N): 있음 → 없음 | 성능 저하의 차이 [95%] |
|---|---|---|---|
| 10층 | 67.7 → 65.8 (−1.9) | 73.6 → 73.5 (−0.1) | −1.8 [−2.3, −1.3] |
| 18층 | 68.9 → 67.2 (−1.7) | 75.3 → 75.5 (+0.2) | −1.9 [−2.4, −1.3] |
| 34층 | 69.1 → 67.4 (−1.7) | 76.2 → 76.4 (+0.2) | −1.9 [−2.3, −1.5] |
| 18층, β = 0 (Nβ0) | 68.9 → 67.2 (−1.7) | 74.8 → 74.8 (−0.1) | −1.6 [−2.1, −1.1] |

(테스트 정확도 %, 각자 최적 학습률. 정규화 층이 없는 A에서는 학습률 0.1~0.4(18·34층은 0.48까지)의 모든 학습률에서 성능 저하가 Holm 보정 후에도 유의했다.)

- 같은 ResNet에 BatchNorm만 넣으면 bias 제거에 따른 성능 저하가 세 깊이 모두 사라졌다.
- β를 0으로 고정해 더해지는 상수를 모두 없애도 성능 저하가 다시 나타나지 않았다 → β가 bias를 대신한 결과로 보기 어렵다.
- 얕을수록 성능 저하가 커 보인 것은 깊이가 아니라 residual 배율 차이 때문이었다.

### 실험 3 · 성능 저하의 특성

| bias를 넣은 위치 (개수) | 회복률 |
|---|---|
| 분류층만 (100, 2%) | **41%** |
| 뒤쪽 블록 (4,480, 91%) | 73% |
| 앞쪽 블록 (320, 6.5%) | 24% |

| A 18층 성능 저하 (%p) | 30에폭 | 90에폭 |
|---|---|---|
| lr 0.4 | −6.3 [−10.9, −3.7] | −2.7 [−3.3, −2.2] |
| lr 0.48 | −7.2 [−9.1, −5.4] | −6.3 [−8.1, −4.3] |

- 분류층 bias 100개만으로 성능 저하의 41%가 회복되었고, 3배(90에폭) 오래 학습해도 성능 저하가 남았다.
- 죽은 ReLU, 출력 크기, weight decay 범위라는 단순한 설명은 각각의 대조 실험과 맞지 않았다. 성능 저하가 왜 생기는지는 밝히지 못했다.

## 한계

- 수백만 파라미터의 이미지 분류 모델에서 얻은 결과다. PaLM 스스로 loss 급등을 "작은 모델에서는 관찰하지 못했다"고 밝혔듯, 학습률을 높여 불안정을 끌어내는
  소형 모델 실험의 불안정이 대형 모델의 불안정과 원인이 같은지는 확인하지 않았다.
- 학습률마다 seed 3~6개로는 큰 차이만 검출할 수 있다("관찰하지 못했다"가 "없다"는 뜻은 아니다).
- 정규화 층이 없는 ViT는 돌리지 않았으므로, 정규화 층의 효과는 ResNet 안에서만 말한다.
- 조건에 따라 V100 · RTX A6000 · RTX 3090에서 돌렸다. 미리 정한 하드웨어 확인(같은 설정을 다시 돌려 비교)은 통과했다.

## 저장소 구조

```
paper/      논문 (PDF, Word) — KCC(정보과학회) 2단 양식
poster/     포스터 (A1 PDF, 미리보기 PNG)
figures/    README·논문에 쓴 그림
code/
  bias_stability.py   실험 러너 (모델 · 학습 · 발산 판정 · 결과 기록)
  run_queue.py        여러 GPU에 실험을 나눠 돌린 큐 (자동 경계 보강, 공용 GPU 양보 모드)
  analysis/           논문의 표·숫자를 만드는 분석 코드 (v2/: 배율 표 등 이전 집계)
results/    모든 학습 실험의 원본 기록 (jsonl, 실험 하나 = 한 줄; 설정 · 발산 여부 · 정확도 · 손실 곡선)
  v100/ · a6000/ · rtx3090/   학습한 GPU별
docs/
  추가실험_사전설계.md       추가 실험의 설계와 판정 기준 (결과를 보기 전에 작성)
  analysis_outputs/          분석 코드의 출력 (논문 숫자의 출처)
```

## 재현

**분석만 다시 하기** (GPU 불필요, 포함된 원본 결과로 논문의 숫자를 다시 계산):

```bash
pip install -r requirements.txt
python code/analysis/analysis.py          # 조건별 요약 · 같은 모델 비교 · 하드웨어 확인
python code/analysis/paper_tables.py      # 논문 표 2·3·4·8·9 (약 4분)
python code/analysis/training_length.py   # 표 14 (학습 길이)
python code/analysis/loss_spike_test.py   # loss 급등 검정 · 쓸 만한 학습률 구간
```

출력은 `docs/analysis_outputs/`의 파일과 같다. 배율 실험의 집계(논문 표 5~7)는 `code/analysis/v2/`의 이전 집계 코드(그 폴더에서 실행)로 만들었고,
원인 측정(표 10~13)은 원본 기록만 `results/v100/diag_*.jsonl`에 있다.

**실험 다시 돌리기** (GPU 필요): CIFAR-100(python 버전)을 `data/cifar-100-python/`에 두고

```bash
python code/bias_stability.py smoke                                   # CPU로 파이프라인 점검
python code/bias_stability.py run --arch resnet18 --norm none --bias off --lr 0.4 --seed 0
python code/bias_stability.py run --arch resnet18 --norm bn --bias on --lr 0.4 --res-scale 0.3535533905932738 --zero-norm-beta
```

결과는 `07_실험/results*.jsonl`에 한 줄씩 쌓인다. 사용한 환경: Python 3.10~3.11, PyTorch 2.1.2 (CUDA 11.8), cuDNN 8.7, TF32 끔.

## 주요 참고문헌

- A. Chowdhery et al., "PaLM: Scaling Language Modeling with Pathways," JMLR, 2023.
- D. Groeneveld et al., "OLMo: Accelerating the Science of Language Models," ACL, 2024.
- E. Almazrouei et al., "The Falcon Series of Open Language Models," arXiv, 2023.
- M. Wortsman et al., "Small-scale Proxies for Large-scale Transformer Training Instabilities," ICLR, 2024.
- S. Ioffe and C. Szegedy, "Batch Normalization," ICML, 2015.

전체 참고문헌은 [논문](paper/bias_paper.pdf)에 있다.

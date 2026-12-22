# CatBoost Ranker 실험 기록

- 목적: `/recommend`, `/generate-course`에서 쓰는 `shared-next-poi-gru-v1`(GRU)을 CatBoost로 대체할 수 있는지 검증
- 노트북: [notebooks/catboost_ranker_experiment.ipynb](../../notebooks/catboost_ranker_experiment.ipynb)
- 상태: **완료** (2026-10-11 ~ 2026-10-12). 최종 수치는 `metrics.json`에 있다.
- 요약:
  - `/recommend`: CatBoost가 GRU를 유의하게 앞선다. test masked_mrr@4는 0.2404 vs 0.2136, Δ +0.0267, 95% CI [+0.0126, +0.0400].
  - `/generate-course`: 제약 게이트는 모두 통과했다. 하지만 기존 코스 recall 지표가 코스 품질을 판별하지 못해서(인기순 greedy가 두 모델을 이김) **판정을 보류**한다. 자세한 내용은 5장.

## 1. 제약과 평가 프로토콜

- **요청 입력은 GRU와 같다**: `areaCode`, `travelPersona`, `companionCount`, `residenceArea`, `gender`, `ageGroup`, `travelerStyle`, `preferredArea`, 방문 prefix.
  - `travelDuration`, `hasChild/hasElderly/hasDisabled`는 GRU 입력이 아니므로 쓰지 않는다.
  - 입력의 변환·조합은 허용한다. POI 정적 메타(콘텐츠 타입, 좌표)는 artifact로 배포되므로 사용한다.
- **데이터와 split은 GRU와 같다**: `data/processed/final/*`, `(travel_id, day_index, area_code)` 하루 시퀀스, travel_id 70/15/15, seed 42.
- **주 지표는 `masked_mrr@4`**: 서빙 마스크(지역 ∩ train 정답 후보 − prefix) 안의 **전체 후보**를 순위화해서 계산한다.
  - 보조 지표: hit@1, hit@4, first_poi / next_poi 분해, macro_area_mrr@4.
  - 코스 지표: rollout recall과 제약 게이트.
  - 운영 지표: 지연 시간.
- **선택 절차**: train+valid 5-fold grouped CV(라운드마다 학습 3 / early stopping 1 / 평가 1 fold)의 pooled OOF 쿼리 3,993개로 고른다.
  - 비교는 travel_id 단위 paired cluster bootstrap(2,000회)으로 한다.
  - 복잡도를 늘리는 변경은 P(Δ>0) ≥ 0.8일 때만 채택한다.
  - **test는 최종 1회만** 쓴다.
- **누수 방지**: 인기도, 전이, 동시방문, 친화도 통계는 label에서 유도된다. 그래서 학습 쿼리에는 자기 travel_id를 제외한 inner 5-fold OOF 통계를 쓴다.

## 2. 사전 검증 (실험 설계를 정하기 위한 프로토타입)

| # | 확인 내용 | 결과 | 결정 |
|---|---|---|---|
| P1 | 같은 split, 마스크, 지표 코드로 운영 GRU(ONNX)를 다시 채점 | valid 0.22668, test 0.21363. artifact `metrics.json`과 **정확히 일치** | GRU와 같은 프로토콜임을 확인. 노트북에 assert로 고정 |
| P2 | 후보 집합 크기 | 지역별 21(광주·창원) ~ 345(서울). 전체 후보 기준 train 약 55.5만 행 | — |
| P3 | 정답 커버리지 상한 | valid 정답의 88.5%, test 88.4%만 후보 마스크 안에 있음 | hit@K 상한은 약 0.885 |
| P4 | POI 메타 커버리지 | 콘텐츠 타입 100%, 좌표 100%(972개 POI). 시군구 코드는 99% 결측 | 시군구 대신 좌표 2km 격자 사용 |
| P5 | 범주형 + QuerySoftMax, 전체 후보, ES=valid | valid mrr@4 0.2449, **반복당 약 5초** | 이 설정으로는 CV 불가. 속도 개선 필요 |
| P6 | 속도 설정 비교 (valid, ES=valid) | 전체 후보 ctr1 0.2486(5.3s/iter), neg50 ctr1 0.2538(2.0s/iter), neg50 ctr2 0.2549(2.0s/iter) | negative 50개 샘플링은 성능 손실 없음 |
| P7 | 반복당 비용 분해 (16만 행, 20회) | 숫자형만: QuerySoftMax 0.59s, YetiRank 0.18s, Logloss 0.07s. 범주형 포함 시 약 +1.2s | 저카디널리티 범주는 직접 one-hot, ID는 OOF 통계 피처로 대체 |
| P8 | 숫자형 피처에서 손실 비교 (valid, ES=valid, lr 0.03) | YetiRank 0.2568(545 iter, 149s), PairLogit 0.2562, QuerySoftMax 0.2537, **Logloss 0.2296(AUC early stopping이 16 iter에서 멈춤)** | 기본은 YetiRank. AUC를 early stopping 지표로 쓰면 안 됨을 확인 → 모든 모델에 `MRR:top=4` ES 적용 |

주의: P5~P8은 valid 하나로 early stopping과 평가를 함께 한 수치라 낙관적이다. 설계 방향을 정하는 데만 썼고, 선택에는 아래 CV 결과를 쓴다.

## 3. CV 결과 (train+valid pooled OOF, 3,993 쿼리)

| 설정 | mrr@4 | hit@1 | hit@4 | first_poi hit@1 | next_poi mrr@4 | macro area mrr@4 | 평균 best iter | 학습 시간(s) |
|---|---|---|---|---|---|---|---|---|
| baseline_popularity | 0.2065 | 0.1483 | 0.2940 | 0.1661 | 0.1889 | 0.2324 | — | — |
| baseline_markov | 0.2119 | 0.1528 | 0.3020 | 0.1651 | 0.1990 | 0.2359 | — | — |
| F0_gru_equivalent (context+position+popularity+transition) | 0.2228 | 0.1628 | 0.3173 | 0.1651 | 0.2209 | 0.2415 | 355.6 | 324 |
| **F1_full** (전체 엔지니어링 그룹) | **0.2443** | 0.1778 | 0.3451 | 0.1691 | 0.2627 | 0.2625 | 204.4 | 256 |
| F1_minus_context | 0.2446 | 0.1791 | 0.3466 | 0.1691 | 0.2633 | 0.2626 | 163.2 | 229 |
| F1_minus_transition | 0.2444 | 0.1783 | 0.3446 | 0.1651 | 0.2647 | 0.2593 | 248.4 | 314 |
| F1_minus_poi_meta | 0.2198 | 0.1600 | 0.3133 | 0.1716 | 0.2117 | 0.2425 | 325.6 | 370 |
| F1_minus_affinity | 0.2437 | 0.1763 | 0.3474 | 0.1651 | 0.2635 | 0.2644 | 201.4 | 240 |
| F1_minus_context_derived | 0.2434 | 0.1768 | 0.3451 | 0.1651 | 0.2630 | 0.2598 | 206.8 | 285 |
| F1_plus_id_cats (cand_id, last_id, geo_cell을 native 범주형으로 추가) | 0.2436 | 0.1776 | 0.3454 | 0.1676 | 0.2617 | 0.2612 | 165.0 | 507 |

### S1 판정 (paired cluster bootstrap, 그룹 기여 = F1_full − F1_minus_g)

| 그룹 | 기여 Δmrr@4 | 95% CI | P(기여>0) | 판정 (기준 P ≥ 0.8) |
|---|---|---|---|---|
| poi_meta | +0.0245 | [+0.0190, +0.0305] | 1.000 | **유지** |
| context_derived | +0.0009 | [−0.0011, +0.0030] | 0.800 | 유지 (경계값) |
| affinity | +0.0006 | [−0.0024, +0.0036] | 0.649 | 제거 |
| transition | −0.0001 | [−0.0035, +0.0031] | 0.472 | 제거 |
| context (one-hot) | −0.0003 | [−0.0026, +0.0020] | 0.381 | 제거 |
| id_cats (추가 시) | −0.0008 | [−0.0032, +0.0016] | 0.267 | 추가 안 함. 학습 시간도 약 2배 |

참고: F1_full − F0_gru_equivalent = +0.0215, 95% CI [+0.0162, +0.0272]. 피처 엔지니어링 효과가 확실하다.

- 선택 세트: `position + popularity + poi_meta + context_derived`. 노트북이 `F2_selected`로 다시 CV 검증한다. 축소 세트가 전체 세트보다 확실히(P ≥ 0.8) 나쁘지 않으면 축소 세트를 채택한다.
- 해석:
  - **요청 입력 중 실제로 쓰이는 것은 `context_derived`의 플래그 4개뿐이다**(거주지=여행지, 여행지∈선호지역, 거주지∈선호지역, 연령 숫자). 그마저도 기여가 +0.001 수준이다.
  - 다음 방문지 예측은 거의 전적으로 **인기도와 POI 메타(거리, 타입)**에서 나온다.
  - 개별 판정은 그룹별 제거 실험 기준이다. 여러 그룹을 동시에 뺐을 때의 상호작용은 `F2_selected` 검증으로 확인한다.
- **`F2_selected` 검증 결과**: mrr@4 0.2448, hit@1 0.1778, next_poi mrr@4 0.2664, best iter 320.8.
  - 전체 세트(0.2443)와 동등하거나 약간 높다. 그룹 3개를 동시에 빼도 손실이 없으므로 **축소 세트를 채택**하고, S2 이후의 기준(S1_REF)으로 쓴다.
  - 피처 수: 129개 → 약 30개(위치 2 + 인기도 5 + POI 메타 24 + 파생 컨텍스트 4). 서빙 피처 생성 비용도 줄어든다.

F1_full과 인기도의 paired 비교: Δ = +0.0378, 95% CI [+0.0315, +0.0445], P(Δ>0) = 1.0.

### 지금까지의 관찰 (잠정)
- **피처 엔지니어링 효과가 크다.** GRU 동등 정보(F0) 0.2228 → 전체(F1) 0.2443으로 +0.0215.
- **개선은 next_poi에 집중된다** (0.189 → 0.263). first_poi hit@1은 모든 설정에서 0.165~0.169로 인기도 수준이다. 요청 컨텍스트만으로 첫 방문지를 맞히는 능력은 아직 확인되지 않았다.
- **context one-hot을 빼도 성능이 같다** (0.2446). 친화도(affinity) 그룹이 같은 정보를 담고 있을 수 있다. 판단은 LOGO 실험을 모두 마친 뒤 규칙(P≥0.8)으로 한다.
- **transition을 빼도 성능이 같다** (0.2444). 거리·POI 메타가 시퀀스 신호를 대신하는 것으로 추정한다.
- **poi_meta가 가장 큰 기여를 한다.** 제거하면 0.2443 → 0.2198(−0.0245)이고, next_poi는 0.263 → 0.212로 떨어진다. 직전 POI와의 거리와 콘텐츠 타입이 다음 방문지 예측의 핵심 신호이며, 위의 transition 추정과도 맞는다.
- **affinity를 빼도 거의 같다** (0.2437, −0.0006). context one-hot 제거(0.2446)와 합쳐 보면, 요청 컨텍스트는 one-hot이든 친화도 통계든 **순위 기여가 거의 없다**. GRU의 개인화 기여(+0.005)와 같은 방향이다. 데이터 규모(train 하루 시퀀스 1,652개, 정답 클래스 835개 중 370개가 1회 등장)에서는 컨텍스트×POI 상호작용을 학습할 신호가 부족한 것으로 본다. 최종 개인화 기여는 test에서 paired로 다시 잰다.

## 3-2. S2 구조 실험 (기준: F2_selected 0.2448, YetiRank / neg50 / global 후보)

| 설정 | mrr@4 | hit@1 | next_poi mrr@4 | 평균 best iter | 학습 시간(s) |
|---|---|---|---|---|---|
| S2_PairLogit | 0.2428 | 0.1771 | 0.2627 | 149.8 | 304 |
| S2_QuerySoftMax | 0.2457 | 0.1776 | 0.2698 | 109.4 | 575 |
| S2_Logloss (분류기, ES=`MRR:top=4`) | 0.2444 | 0.1788 | 0.2666 | 183.4 | 86 |
| S2_neg20 (쿼리당 negative 20개) | 0.2450 | 0.1796 | 0.2659 | 258.6 | 134 |
| S2_neg100 (쿼리당 negative 100개) | 0.2423 | 0.1758 | 0.2613 | 336.2 | 649 |
| S2_neg_all (샘플링 없이 후보 전체) | 0.2427 | 0.1766 | 0.2616 | 405.0 | 1509 |

- negative 수 비교 (mrr@4 / 학습 시간): 20개 0.2450 / 134s, **50개 0.2448 / 344s (기준)**, 100개 0.2423 / 649s, 전체 0.2427 / 1509s.
  - negative를 늘려도 나아지지 않는다. 후보 전체로 학습하면 시간만 약 4.4배 든다.
  - 순위 신호는 대부분 쉽게 구분되는 후보(인기도, 거리)에 있고, 추가 negative는 잡음을 늘린다.
  - 프로토타입 P6(valid 단일 평가)의 "샘플링이 손해가 아니다"라는 결론을 CV로 확인했다.

| S2_stats_outputs (학습 후보 = OOF 통계에 정답으로 나온 POI만) | 0.2436 | 0.1773 | 0.2633 | 290.8 | 233 |
|---|---|---|---|---|---|

### S2 판정 (paired cluster bootstrap, 각 변형 − F2_selected)

| 변형 | 축 | Δmrr@4 | 95% CI | P(Δ>0) | 판정 (기준 P ≥ 0.8) |
|---|---|---|---|---|---|
| QuerySoftMax | 손실 | +0.0008 | [−0.0031, +0.0046] | 0.661 | 채택 안 함 |
| neg20 | negative 수 | +0.0001 | [−0.0020, +0.0023] | 0.543 | 채택 안 함 |
| Logloss | 손실 | −0.0004 | [−0.0040, +0.0032] | 0.401 | 채택 안 함 |
| stats_outputs | 학습 후보 정의 | −0.0012 | [−0.0036, +0.0012] | 0.157 | 채택 안 함 |
| PairLogit | 손실 | −0.0021 | [−0.0059, +0.0018] | 0.143 | 채택 안 함 |
| neg_all | negative 수 | −0.0021 | [−0.0045, −0.0000] | 0.023 | 채택 안 함 (유의하게 나쁨) |
| neg100 | negative 수 | −0.0025 | [−0.0047, −0.0003] | 0.013 | 채택 안 함 (유의하게 나쁨) |

- **결론**: 구조 기준을 기본값(YetiRank, negative 50, global 후보)으로 유지한다(S2_REF = F2_selected).
  - 손실 함수 간 차이는 ±0.002 이내로 통계적으로 구분되지 않는다.
  - negative를 늘리는 것만 유의하게 나쁘다.
- **운영 관점의 참고**: Logloss와 neg20은 성능이 기준과 동등하다. 학습 시간은 Logloss가 1/4, neg20이 약 1/2.5이다. 재학습 비용이 중요하면 이 둘이 대안이 된다.
- **서빙 일관성 가설은 기각**: 학습 후보를 서빙 마스크와 똑같이 맞추는 `stats_outputs`가 더 낫다는 가설은 지지되지 않았다(−0.0012). 1회 등장 POI를 학습 후보에서 빼면서 잃는 정보가 더 큰 것으로 본다.

- Logloss 분류기는 **early stopping 지표를 `MRR:top=4`로 바꾸자** 랭커들과 같은 수준(0.2444)이 됐다. P8에서 AUC로 early stopping했을 때는 0.2296이었다. 차이를 만든 것은 손실 함수가 아니라 **early stopping 지표 선택**이었다.
- Logloss의 학습 시간은 86초로 YetiRank(344초)의 1/4이다. 성능이 동등하면 운영 재학습 비용 측면에서 유력한 대안이다.

## 3-3. S3 하이퍼파라미터 random search (기준: F2_selected 0.2448, depth 6 / lr 0.08 / l2 10)

| 설정 | mrr@4 | hit@1 | next_poi mrr@4 | 평균 best iter | 학습 시간(s) |
|---|---|---|---|---|---|
| depth 4, lr 0.08, l2 10, random_strength 1, bagging_temp 0, rsm 1.0 | 0.2401 | 0.1731 | 0.2560 | 221.6 | 218 |
| depth 4, lr 0.08, l2 3, random_strength 1, bagging_temp 1, rsm 1.0 | 0.2441 | 0.1778 | 0.2645 | 243.6 | 228 |
| depth 8, lr 0.08, l2 30, random_strength 4, bagging_temp 1, rsm 0.5 | 0.2375 | 0.1718 | 0.2516 | 343.0 | 340 |
| depth 8, lr 0.05, l2 10, random_strength 1, bagging_temp 0, rsm 1.0 | 0.2423 | 0.1746 | 0.2612 | 391.2 | 380 |
| depth 8, lr 0.05, l2 10, random_strength 4, bagging_temp 1, rsm 0.5 | 0.2420 | 0.1736 | 0.2600 | 355.0 | 342 |
| depth 6, lr 0.03, l2 3, random_strength 4, bagging_temp 1, rsm 0.5 | 0.2439 | 0.1771 | 0.2637 | 367.4 | 328 |

- **S3 결론**: 탐색한 6개 설정이 모두 기준(depth 6 / lr 0.08 / l2 10, 0.2448)보다 낮다(0.2375~0.2441). 따라서 **기준 하이퍼파라미터를 유지한다**(S3_REF = F2_selected).
  - depth 8은 모든 조합에서 0.2375~0.2423으로 가장 낮다. 데이터 규모에 비해 과하다.
  - depth 4는 정규화를 약하게(l2 3) 했을 때만 기준에 근접했다(0.2441).
  - rsm 0.5(피처 샘플링)는 피처가 약 35개뿐이고 인기도·거리가 핵심이어서 불리했다.
  - 기준값 주변의 성능 지형은 평탄하다. 하이퍼파라미터에 따른 이득 여지는 ±0.001 수준이다.

## 3-4. S4 seed 앙상블

| 설정 | mrr@4 | hit@1 | next_poi mrr@4 | 평균 best iter | 학습 시간(s) |
|---|---|---|---|---|---|
| F2_selected (단일 seed) | 0.2448 | 0.1778 | 0.2664 | 320.8 | 344 |
| S4_seed_ensemble3 (seed 3개 평균) | 0.2446 | 0.1786 | 0.2658 | 300.1 | 827 |

- 앙상블은 CV 평균을 올리지 못했다(−0.0002). 그래서 **채택하지 않는다**.
  - 학습 비용은 2.4배, 추론 비용은 3배다.
  - 단일 모델의 seed 분산이 이미 작다는 뜻이다. 그만큼 순위 신호가 인기도·거리처럼 안정적인 피처에 몰려 있다.

### 최종 선택 (CV 기준)
`F2_selected`를 최종 설정으로 고른다. 구성은 다음과 같다.
- 피처: position + popularity + poi_meta + context_derived (약 35개)
- 학습: CatBoostRanker YetiRank, depth 6, lr 0.08, l2 10, 쿼리당 negative 50개, early stopping `MRR:top=4`, 단일 seed
- CV 결과: masked_mrr@4 0.2448. 인기도 baseline(0.2065) 대비 +0.038, Markov(0.2119) 대비 +0.033이다.

## 4. Final: 공식 split test 1회 평가

조건은 GRU와 같다. train으로 학습하고(통계는 OOF), valid로 early stopping했다(best iteration 320). 후보 마스크는 운영 GRU 마스크와 같은지 assert로 확인했다.
학습 경로(배치 피처)와 서빙 경로(요청 1건씩 피처 생성)의 점수가 일치하는지도 25개 쿼리에서 assert로 확인했다.

### 4-1. next-POI (`/recommend`)

| test (692 쿼리) | CatBoost | GRU (운영) | Markov | 인기도 |
|---|---|---|---|---|
| masked_mrr@4 (95% CI) | **0.2404** [0.2145, 0.2680] | 0.2136 [0.1861, 0.2446] | 0.2216 | 0.2111 |
| hit@1 | **0.1691** | 0.1488 | 0.1604 | 0.1488 |
| hit@4 | **0.3425** | 0.3078 | 0.3150 | 0.3006 |
| hit@10 | **0.4957** | 0.4465 | 0.4436 | 0.4292 |
| first_poi hit@1 | 0.1653 | 0.1653 | 0.1653 | 0.1653 |
| next_poi mrr@4 | **0.2562** | 0.2027 | 0.2157 | 0.1955 |
| macro_area_mrr@4 | **0.2272** | 0.2044 | 0.2100 | 0.2056 |
| catalog coverage@4 | 0.265 | 0.093 | 0.250 | 0.054 |
| 추천 항목의 평균 인기도 percentile | 0.938 | 0.972 | 0.950 | 0.979 |

Paired 비교 (CatBoost − 비교 대상, travel_id cluster bootstrap):

| 비교 | Δmrr@4 (95% CI) | P(Δ>0) | Δhit@1 | Δhit@4 |
|---|---|---|---|---|
| vs GRU | **+0.0267** [+0.0126, +0.0400] | 1.000 | +0.0202 (P 0.99) | +0.0347 (P 1.00) |
| vs Markov | +0.0188 [+0.0049, +0.0329] | 0.995 | +0.0087 (P 0.81) | +0.0275 (P 0.99) |
| vs 인기도 | +0.0293 [+0.0164, +0.0427] | 1.000 | +0.0202 (P 0.99) | +0.0419 (P 1.00) |

지역별 mrr@4 (CatBoost / GRU): 서울(214) 0.148 / 0.096, 부산(118) 0.300 / 0.252, 대전(173) 0.304 / 0.308, 수원(89) 0.310 / 0.288, 대구(42) 0.200 / 0.167, 광주(26) **0.240 / 0.295**, 인천(24) 0.149 / 0.146, 창원(6) 0.167 / 0.083.

- CV 선택값(0.2448)과 test(0.2404)가 가깝다. 선택 과정에서 큰 과적합은 없었다.
- 참고: 운영 GRU는 test에서 Markov baseline(0.2216)보다 낮다.

### 4-2. 개인화 · 중요도 · 지연
- **개인화 기여**(컨텍스트 그룹을 모두 뺀 모델 대비): test mrr@4 +0.0039, 95% CI [+0.0011, +0.0072]. first_poi에서는 0이다. GRU는 +0.0053(valid)이었다.
- **피처 중요도**(LossFunctionChange, 그룹 합): popularity 0.104, poi_meta 0.071, position 0.0008, context_derived 0.0001.
  상위 피처는 `pop_rank_pct`, `dist_last_km`, `pop_log`, `same_geo_cell_last`, `dist_min_prefix_km` 순이다.
- **지연**(p50 / p95 ms, 현재 pandas 기반 피처 생성):

| 항목 | CatBoost | GRU |
|---|---|---|
| `/recommend` | 13.1 / 21.6 | 4.6 / 7.7 |
| `/generate-course` 1일 | 81.7 / 174.4 | 31.2 / 36.9 |
| `/generate-course` 3일 | 259.2 / 364.0 | 90.6 / 155.3 |

### 4-3. 사전 채택 기준 판정
| 기준 | 결과 |
|---|---|
| test mrr@4 CatBoost vs GRU, P(Δ>0) ≥ 0.95 | 통과 (P = 1.00) |
| macro_area_mrr@4 ≥ GRU | 통과 (0.2272 vs 0.2044) |
| first_poi hit@1 ≥ GRU − 0.01 | 통과 (동일) |
| 코스 제약 게이트 전부 | 통과 |
| (잠정) 3일 코스 p95 < 500ms | 통과 (364ms) |

## 5. `/generate-course` rollout 심층 점검 (노트북에 셀로 추가)

사전 기준은 모두 통과했다. 그러나 rollout 평균에서 CatBoost가 GRU보다 약간 낮아, 코스 단위 paired bootstrap과 지표 타당성을 추가로 점검했다.

| 시나리오 / 지표 | CatBoost | GRU | 인기순 greedy | CatBoost − GRU (95% CI) | P(CatBoost>GRU) | P(GRU>인기순) |
|---|---|---|---|---|---|---|
| empty / course_recall | 0.310 | 0.334 | **0.352** | −0.024 [−0.049, +0.002] | 0.04 | 0.07 |
| one / free_slot_recall | 0.286 | 0.308 | **0.335** | −0.022 [−0.055, +0.009] | 0.08 | 0.05 |
| partial / free_slot_recall | 0.314 | 0.331 | **0.341** | −0.017 [−0.057, +0.011] | 0.11 | 0.34 |
| near_all / free_slot_recall | 0.280 | 0.301 | **0.332** | −0.021 [−0.056, +0.011] | 0.08 | 0.04 |

연속 방문지 평균 거리(empty 시나리오 생성 코스): 실제 test 시퀀스 **3.41km**, CatBoost 1.26km, GRU 5.12km, 인기순 greedy 6.74km.

- **기존 코스 recall 지표는 코스 품질을 판별하지 못한다.** 모델 없는 인기순 greedy가 두 모델보다 높다.
  실제 하루 방문이 평균 약 2곳이어서, 6칸 코스와의 집합 recall은 인기 POI를 흩어 넣는 전략을 보상한다. GRU가 CatBoost보다 이 지표에서 조금 높은 것도 GRU가 더 인기순에 가깝기 때문(평균 인기도 percentile 0.972)으로 해석된다.
- **동선은 두 모델 모두 실제와 다르다.** CatBoost 코스는 실제보다 촘촘하고(1.26km), GRU 코스는 흩어져 있다(5.12km).
  CatBoost는 거리 피처에 강하게 의존해, 자기 선택을 따라가는 greedy 생성에서 근거리 연쇄가 누적된다. next-POI 평가는 실제 직전 방문지를 조건으로 주기 때문에(teacher forcing) 이 효과가 드러나지 않는다.
- **판단**: `/generate-course`는 코스 품질 지표(동선 현실성, 타입 다양성 등)를 먼저 정의한 뒤 판정해야 한다. CatBoost 쪽은 거리 가중 조정이나 다양성 제약을 후속 실험 후보로 둔다.

## 6. 결론과 권장
1. **`/recommend`는 CatBoost로 전환할 근거가 충분하다.** next-POI 정확도, 지역 평균, 인기 쏠림 완화에서 모두 GRU보다 낫다.
   필요한 작업은 서빙 런타임 구현이다(numpy 피처 생성, 학습 경로와의 점수 일치 테스트).
2. **`/generate-course`는 판정을 보류한다.** 코스 품질 지표를 정의한 뒤 CatBoost(+동선 보정)와 GRU를 다시 비교한다.
3. **개인화는 두 모델 모두 미미하다**(+0.004~0.005). 현재 데이터로는 요청 컨텍스트가 순위를 거의 바꾸지 못한다. 개인화를 강화하려면 데이터 확대가 필요하다.
4. **운영 학습**: 이번 artifact는 비교를 위해 train만으로 통계와 모델을 적합했다. 배포용은 train+valid 전체로 다시 적합한다.
   Logloss나 neg20은 성능이 같으면서 학습 시간이 1/2.5~1/4이다.

## 7. 실행 이력
- 1차 실행: 2026-10-11 ~ 10-12 전체 실행(S0~Final, 약 4시간). 출력 백업은 `data/processed/catboost_ranker_cache/notebook_run1_backup.ipynb`.
- 2차 실행: 5장 rollout 점검 셀과 결론 셀을 추가해 재실행했다. CV는 캐시를 재사용했고 최종 평가만 다시 계산했다.

## 5. 파일 위치
- CV 결과 캐시: `data/processed/catboost_ranker_cache/cv_results.pkl`. 설정마다 자동 저장되며 재실행 시 이어서 진행된다. gitignore 대상.
- CV 라운드 피처 캐시: `data/processed/catboost_ranker_cache/cv_round_*.pkl`, `official_round.pkl`. 약 1.5GB, gitignore 대상.
  - 피처 코드를 바꾸면 이 캐시를 지워야 한다.
- 최종 artifact(실행 완료 후 생성): 이 디렉터리의 `catboost_ranker_seed*.cbm`, `feature_spec.json`, `sequence_stats.pkl`, `poi_features.csv`, `metrics.json`

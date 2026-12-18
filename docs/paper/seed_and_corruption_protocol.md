# Seed와 controlled corruption 실험 프로토콜

2026-09-26 기준 최종 논문 그림과 저장된 평가 실행 기록을 대조한 설명이다. 학습 코드, YAML, 데이터 전처리 및 metric 정의는 이 문서 작성으로 변경하지 않았다. 논문에 사용할 영문은 `seed_and_corruption_details.tex`, 출처와 집계 검증은 `seed_and_corruption_provenance.json`에 기록했다.

## 1. Seed의 역할

동일한 정수를 사용하더라도 training seed, sampling seed, metric seed, corruption seed는 서로 다른 역할이다. 데이터셋의 고정 train/validation/test partition을 세 번 다시 나누는 실험이 아니다.

| 역할 | 설정 | 변화시키는 대상 | 반복의 의미 |
|---|---|---|---|
| 메인 비교의 학습 seed | 12345, 12346, 12347 | 모델 초기화, minibatch 순서, dropout 및 학습 중 stochastic noise | 서로 다른 학습 결과 |
| 생성 sampling seed | baseline 실행의 대응 seed | 학습된 모델에서 생성할 때 사용하는 random noise 및 stochastic choices | 해당 체크포인트에서 생성한 샘플 집합 |
| 최종 SDS 재평가 metric seed | 12345 고정 | 분류기 초기화, dropout, minibatch sampling, 내부 train/validation/test 분할 | 생성 모델 seed별 샘플은 달라지지만 분류기 seed 정책은 동일 |
| Corruption seed | 12345, 12346, 12347 | 고정 real control에 적용하는 삭제·이동·noise·shuffle | 세 가지 corruption realization이며 생성 모델 재학습이 아님 |
| Corruption direct metric 내부 sampling | 해당 코드에서 12345 고정 | 제한된 수의 transition을 추출할 때의 난수 | corruption 변화와 metric 내부 sampling 변화를 구분 |
| 최종 UMAP | 12345 | 시각화 샘플 선택과 UMAP 관련 난수 | 단일 seed의 설명용 시각화이며 3-seed 성능 평균이 아님 |

ChronoFlow의 최종 main table도 독립 학습 3개 체크포인트를 사용한다는 공동연구자의 확인을 반영한다. 과거 동일 체크포인트를 세 번 sampling한 실험과 혼동하지 않는다. 다만 이 확인을 ablation, oracle intervention, sampling-step 실험의 반복 방식까지 확대하지 않는다. 그 실험들은 해당 체크포인트와 실행 manifest를 별도로 확인해야 한다. 동료의 최종 3개 체크포인트를 이 문서 작업에서 새로 대조하지는 않았다.

메인 테이블의 각 값은 학습 결과와 그 결과에서 생성한 샘플에 기반한다. 따라서 표준편차는 순수한 학습 초기화 효과만 분리한 분산이 아니라 학습 및 sampling을 포함한 반복 간 변동이다. 반대로 분류기 seed를 고정했으므로 세 번 독립 초기화한 SDS 분류기의 분산을 추정한 것은 아니다. 같은 seed 숫자로 학습한 서로 다른 모델도 동일한 noise realization이나 minibatch 경로를 공유한다고 보장되지 않는다.

세 점수 q_r의 평균은 sum(q_r)/3이고 sample standard deviation은 sqrt(sum((q_r-mean)^2)/2)이다. 표준오차나 신뢰구간이 아니다. 표준편차가 겹친다는 사실만으로 통계적 동등성을 주장하지 않는다.

## 2. SDS에서 seed가 적용되는 위치

최종 재평가 runner는 LR 0.0003, 100 epochs, batch size 256, encoder width 128, 4 attention heads, 2 layers, dropout 0.1을 사용했다. 분류기 seed 12345는 metric별 독립 RNG context에서 적용한다.

- Real 내부 분할은 seed 12345, generated 내부 분할은 12346을 사용한다. 각각 약 80%가 outer training, 20%가 classifier test다.
- Outer training에서 별도로 약 10%를 validation으로 분리한다. Real에는 12446, generated에는 12447을 사용한다.
- 5 epochs마다 그리고 마지막 epoch에 validation BCE를 확인하고 최소 BCE 체크포인트를 선택한다. Classifier test는 최종 점수 산출에만 사용한다.
- 이는 100 epochs를 실행한 뒤 validation으로 체크포인트를 선택하는 정책이다. Patience 기반으로 학습 자체를 일찍 끝내는 early stopping으로 기술하지 않는다.
- Set-Discr.는 abs(classifier test accuracy - 0.5)다. 낮은 값은 해당 분류기가 구별하기 어렵다는 의미이며, 생성 분포가 실제 분포와 동일하다는 증명은 아니다.

공통 평가 함수의 기본값과 논문 재평가 runner의 명시적 설정은 다를 수 있다. 현재 함수 기본값은 LR 0.001 및 last checkpoint이므로, 기본 실행만으로 최종 재평가 정책을 재현했다고 쓰면 안 된다. 최종 MIMIC-IV LatentODE 기록의 seed별 값은 0.4979818365, 0.4939455096, 0.4959636731이고 평균과 sample std는 0.4959636731 및 0.0020181635다.

Seed 고정만으로 서버 간 bitwise 재현을 보장하지 않는다. 코드, 데이터·샘플 hash, normalization/calibration, library 및 CUDA 버전, attention backend와 수치 연산 경로도 맞아야 한다. 현재 helper의 np.random.default_rng(seed) 호출은 새 Generator를 반환할 뿐 이후 만들어지는 모든 Generator의 기본 seed를 전역 고정하지 않는다. 실제 corruption은 자체 default_rng(seed)를 명시적으로 생성하므로 이 문제에 의존하지 않는다.

## 3. Corruption 실험의 입력과 반복

생성 모델의 출력을 변형하는 실험이 아니라, 고정된 real test reference와 별도의 real training control을 비교한다. Training control은 calibration에 쓰인 1024개 training records와 겹치지 않도록 구성된 저장 cache를 사용한다. Reference와 control은 dataset별로 같은 sample 수를 사용한다.

| Dataset | 각 집합의 samples | Features | 시간 index 수 |
|---|---|---|---|
| Activity | 478 | 12 | 228 |
| eICU | 4739 | 11 | 1440 |
| P12 | 2397 | 35 | 2880 |
| MIMIC-III | 3844 | 28 | 2880 |
| MIMIC-IV | 4955 | 28 | 2880 |

Control에만 corruption을 적용하고 reference, calibration, normalization은 유지한다. Severity는 0, 0.25, 0.5, 0.75, 1이다. 양의 severity마다 corruption seed 3개를 사용한다. Severity 0은 동일한 uncorrupted control을 한 번 평가해 공유하며 이를 독립 반복 3개로 세지 않는다. 한 operator와 seed에 대해 severity마다 RNG를 다시 초기화하므로 가능한 경우 동일한 random draws를 공유한다. 이를 다른 종류의 corruption 사이에서 동일한 개입을 했다는 의미로 해석하지 않는다.

Mask가 관측 여부를 결정한다. 관측값 0도 관측으로 유지하며 삭제된 위치는 mask false와 value 0으로 표시한다. Missingness를 value==0으로 추론하지 않는다. Severity 1은 각 operator의 최대 실험 강도이지 모든 관측을 파괴한다는 뜻이 아니다.

## 4. 본문 그림의 다섯 corruption

### Count dropout → Pattern-MMD²

각 관측 entry를 독립적으로 확률 0.6s로 삭제한다. Uniform random U에 대해 B'=B AND (U>=0.6s)이다. Severity 1에서도 기대상 40%의 관측 entry가 남는다. 이 연산은 sample이나 occasion 전체를 확률 s로 삭제하는 방식이 아니다.

같은 seed를 재사용하므로 severity가 커질 때 삭제 집합은 nested하다. 관측 수뿐 아니라 occasion 크기, co-observation, feature-time 구조, 인접 관측 간격도 변한다. 남은 값 자체는 바꾸지 않지만 유한 샘플 value marginal은 달라질 수 있다. Pattern-MMD 전용으로만 반응하는 개입이 아니다.

### Co-observation shift → CoOb

각 sample-feature trajectory를 확률 s로 선택하고, 길이 L인 시간축에서 1부터 L-1 사이 정수 offset을 균등하게 추출해 mask와 value를 함께 cyclic shift한다. Feature별 선택과 offset은 개별적으로 추출한다.

Sample별 feature count와 feature별 value multiset은 보존되지만 여러 feature가 같은 시간에 관측되는 정렬이 바뀐다. 시간축 경계를 넘어 wrap하므로 transition 및 feature-time 통계도 변할 수 있다. L은 임상 데이터에서 minute index 수, Activity에서 10 ms index 수다.

### Time jitter → Trans-MMD²

각 sample의 occupied timestamp를 오름차순으로 순회한다. 각 occasion의 목적 시간을 round(t+0.25Ls*epsilon)으로 계산하고 0부터 L-1까지 clip한다. Epsilon은 표준정규 난수다. 목적 시간이 이미 사용되었으면 가장 가까운 미사용 time index에 배치한다. 거리가 같으면 작은 index가 먼저 선택된다.

Occasion의 전체 mask/value row를 함께 이동하므로 관측을 합치거나 평균하지 않는다. Sample별 feature count, panel multiset, feature별 value multiset은 보존된다. 시간 간격과 occasion 순서는 바뀔 수 있어 시간 transition과 값의 시간적 연결은 보존되지 않는다. 경계 clipping과 충돌 해결 때문에 최종 displacement가 정확한 Gaussian인 것은 아니다.

### Value noise → Value-W1

관측 entry에만 독립 Gaussian noise를 더한다. X'=X+0.5s*epsilon이며 단위는 저장 cache의 고정된 normalization 단위다. Perturbation 이후 normalization을 다시 계산하거나 값 범위를 clip하지 않는다.

Mask, timestamp, feature identity, observation count는 그대로다. Value marginal, transition과 feature 간 value 관계는 달라질 수 있다. 따라서 Value-W1만 변해야 하는 연산은 아니다.

### Feature shuffle → Set-Corr.

정확한 구현 명칭은 cross_feature_shuffle이다. Feature마다 동일한 관측 개수를 가진 samples를 하나의 group으로 묶는다. Group size가 n이면 random ordering의 앞 floor(sn)개 samples를 선택하고, 선택된 samples 사이에서 전체 observed value sequence를 cyclic donor assignment로 교환한다. 선택 개수가 2보다 작으면 바꾸지 않는다. Feature마다 독립적으로 시행하며 recipient의 mask와 timestamp는 유지한다.

이는 feature label을 섞거나 sample 안의 time order를 무작위로 섞는 방법이 아니다. Donor sequence의 순서를 유지한 채 recipient의 관측 위치에 순서대로 배치한다. Mask와 sample별 feature count, dataset 전체 feature별 value multiset, feature별 인접 value-pair multiset은 보존된다. 그러나 다른 feature와의 sample-level 결합과 gap-value association은 변할 수 있다. Transition metric의 입력에 gap이 포함되면 완전한 불변성을 주장할 수 없다. Singleton count groups는 severity 1에서도 바뀌지 않는다.

Transition shuffle, panel-time permutation, occasion-order shuffle 및 time translation은 탐색 과정의 별도 후보이며 최종 본문 5열 heatmap에는 포함되지 않는다. Oracle-intervention 표의 intensity/panel perturbation과 이 metric-validation corruption은 다른 실험이므로 동일한 s의 의미로 설명하지 않는다.

## 5. 그림의 집계와 수식

m[d,k,c,r](s)를 dataset d, metric k, corruption c, corruption seed r, severity s의 점수라고 하자. 우선 양의 severity에서 seed 3개 중 정의된 점수의 평균 q[d,k,c](s)를 구한다. Severity 0에서는 공유된 단일 baseline을 사용한다.

Target sensitivity는 metric별 designated corruption c_k에 대해

    A[d,k](s) = (q[d,k,c_k](s) - q[d,k,c_k](0))
                / (q[d,k,c_k](1) - q[d,k,c_k](0))

를 dataset마다 계산한 뒤 datasets를 동일 가중치로 평균한다. 음영은 이 normalized curve들의 dataset 간 sample std다. Seed 간 std나 confidence interval이 아니다. 분모의 절댓값이 1e-15보다 작거나 endpoint가 정의되지 않으면 해당 dataset-curve를 제외한다. 이 정규화로 endpoint 1은 정의상 강제된다. Endpoint가 1이라는 사실 자체는 sensitivity의 검증이 아니다. Raw endpoint가 실제 증가하는지와 중간 severity의 반응을 함께 확인해야 한다.

Heatmap은 다음 순서다.

    delta[d,k,c] = max(q[d,k,c](1) - q[d,k,c](0), 0)
    H[d,k,c] = delta[d,k,c] / max_over_c(delta[d,k,c])
    H[k,c] = mean_over_d(H[d,k,c])

각 dataset 및 metric 안에서 최종 5개 corruption 중 최대 양의 변화로 나눈 뒤 dataset 평균을 취한다. 최대값이 1e-15 이하이면 구현은 해당 normalized row를 0으로 처리한다. 일반적으로 undefined pair는 NaN으로 유지하고 유효한 값들만 집계한다. 이 예외 처리를 숨기지 않기 위해 provenance에 실제 유효 반복 수를 기록했다.

Target corruption을 분모로 사용하지 않으므로 빨간 테두리 cell을 1로 강제하지 않는다. 각 dataset의 maximum corruption이 서로 다르면 평균 heatmap row의 maximum은 1보다 작을 수 있다. 음의 변화는 0으로 처리한 positive-increase profile이다. 색은 한 metric 내부 상대 반응이고 서로 다른 metric의 절대 민감도나 통계적 유의성을 비교하는 수단이 아니다. Specificity score라고 단정하기보다 cross-metric response라고 부른다.

MMD는 squared unbiased U-statistic 계산 후 보고 점수를 0 아래에서 clip한 값이다. Signed U estimates는 별도로 저장한다. 따라서 0이 나오더라도 분포가 동일하다거나 해당 corruption에 전혀 반응하지 않는다고 결론 내리지 않는다.

## 6. 본문과 caption에 반영할 표현

본문은 평균 반응이 designated severity에 따라 증가했다고 기술하고 완전한 specificity 또는 orthogonality를 주장하지 않는다. Five direct metrics의 그림은 SDS classifier training을 포함하지 않는다. Main table의 6종 metric 전체를 이 그림 하나로 모두 validation했다고 쓰지 않는다.

Caption에는 sensitivity curve가 dataset별 endpoint normalization 이후 5개 datasets에서 집계됐으며, shading이 dataset 간 std라는 점을 추가한다. 영문 caption 예시는 함께 저장한 LaTeX 파일에 포함했다.

## 7. 실제 유효 반복 수의 예외

최종 5 metrics × 5 corruptions × 5 datasets × 5 severity의 summary 625행 중 12행은 유효 점수가 3개보다 적다. 해당 실험 파일은 모두 존재하며 실행 누락이 아니라 일부 metric의 support 부족으로 null이 저장된 경우다.

- P12의 Count Dropout과 CoOb Shift에서 Set-Corr.는 모든 양의 severity에서 3개 seed 모두 undefined다.
- P12 Time Jitter의 Set-Corr.는 s=0.25, 0.5, 1에서 각각 2개 유효 seed로 평균했다.
- P12 Count Dropout의 Trans-MMD²는 s=1에서 2개 유효 seed로 평균했다.
- 최종 target sensitivity의 designated metric–corruption 조합은 모든 datasets의 양의 severity에서 3개 seed가 모두 유효하다.

따라서 heatmap의 Set-Corr. × Count Dropout 및 Set-Corr. × CoOb Shift cell은 4개 dataset 평균이다. 다른 cell은 5개 dataset 평균이지만 위에 명시한 P12 endpoint는 2개 seed 평균일 수 있다. 이를 모든 cell에서 완전한 5×3 반복이라고 기술하면 안 된다. 필터링한 metric_validation_summary.csv와 provenance JSON에 실제 counts를 함께 저장했다.

# M7~M10과 Logic Pro 기준 빈 기능: 외부 레퍼런스 (2026-12-31 23:00 KST, 클라우드)

조사만 했고 아무것도 받지 않았다. 점수는 원 논문·모델 쪽 공개값이라 시험이 서로 다르다. **(확인)** = 이번에 원문을 읽음, **(기억)** = 원문을 다시 확인하지 못함, **모름** = 공개된 값 없음.
그래픽카드 메모리는 공개값이 없어 매개변수 수로 어림한 **추정**이다(추론만, fp16/fp32).

## M7. 음표 찾기 모델 (비상업 포함, 악기별)

| 악기 | 모델 | 출처 | 라이선스 (코드 / 가중치) | 크기·8GB에서 | 공개 점수 (시험 자료) | 학습 자료 · 시험 자료가 학습에 들어갔나 |
|---|---|---|---|---|---|---|
| 보컬 | **ROSVOT** (2024) | github.com/RickyL-2000/ROSVOT, arXiv 2405.09940 | 모름(저장소에서 확인 필요) / 모름 | 모름 · 작은 모델로 보임(추정) | COnPOff F1 77.4 깨끗함, 77.0 잡음 섞음 (M4Singer·자체 자료 3% 떼어 둔 것). VOCANO 50.2, TONY 43.9 (확인) | M4Singer + 자체 20.9시간, 중국어. 시험이 같은 자료의 떼어 둔 부분 → **같은 분포**. 나눈 보컬로는 시험 안 함 |
| 보컬 | **SOME** (openvpi) | github.com/openvpi/SOME (releases에 가중치) | MIT / MIT (확인) | 모름 · CPU 9배속, 3080Ti 300배속(확인) → 8GB 충분(추정) | **모름**(정확도 공개 없음) | 모름. 소수점 음높이 MIDI를 냄 |
| 보컬 | YourMT3+ (YPTF.MoE+M) | github.com/mimbres/YourMT3, HF mimbres/YourMT3 | 모름 / Apache-2.0 | 모름 · 8GB 돌아감(추정) | MIR-ST500 노래 음 시작 F1 71.6 (확인) | MIR-ST500 **학습에 들어감** |
| 베이스 | YourMT3+ | 위와 같음 | 위와 같음 | 위와 같음 | **베이스 단독 점수 모름**(Slakh 악기별 표를 못 읽음) | Slakh·SMT-Bass 학습 |
| 베이스 | MuScriptor | HF muscriptor/muscriptor-large (등록 필요) | MIT / **CC BY-NC 4.0** + 조건 (확인) | large 1.3B · fp16 약 3GB로 8GB에 들어감(추정). small 100M, medium 300M 있음 | 악기별 점수 모름. 자체 시험 372곡 전체 음 시작 F1 60.4, 여러 악기 F1 47.8 (확인) | 자체 자료(합성·실제·강화학습), 팝·서양 고전 쪽 |
| 기타 | **GAPS 모델** (2024) | arXiv 2408.08653 | **가중치 공개 안 함**(공개 검토 중) (확인) | Kong 피아노 모델 바탕 | GuitarSet 처음 보는 곡 86.1~88.1, 지도 학습 90.4~91.2. MT3 90.0, **Basic Pitch 79.0** (확인) | GAPS(클래식 기타, YouTube 소리) |
| 기타 | YourMT3+ | 위와 같음 | 위와 같음 | 위와 같음 | GuitarSet 값 못 읽음 | GuitarSet **학습에 들어감** |
| 건반 | **Transkun** | github.com/Yujia-Yan/Skipping-The-Frame-Level | MIT / MIT (확인) | ONNX 53MB → 8GB 넉넉(확인) | MAESTRO 음 F1 0.984 (확인) | MAESTRO(**CC BY-NC-SA**) 학습 |
| 건반 | **hFT-Transformer** (Sony) | github.com/sony/hFT-Transformer | 모름(저장소에서 확인 필요) | 5.5M (확인) | MAESTRO v3 음 97.43, 끝까지 맞춘 음 90.32. MAPS 85.07 / 66.03 (확인) | MAESTRO 학습. 피아노 전용이라 신스에는 안 맞을 수 있음 |
| 드럼 | **ADTOF** | github.com/MZehren/ADTOF (PyTorch판 ADTOF-pytorch) | **CC BY-NC-SA 4.0** (저장소 전체) (확인) | 작음(추정) | 이번에 점수 못 읽음 | 리듬 게임 악보 359시간, 5종(킥·스네어·하이햇·탐·심벌) (확인) |
| 드럼 | YourMT3+ | 위와 같음 | 위와 같음 | 위와 같음 | ENST-Drums 음 시작 F1 88.8 (확인) | ENST **학습에 들어감** |
| 여러 악기 | MuScriptor / YourMT3+ / MT3 | F4.md 참고 | F4.md 참고 | | 2025 AMT 대회 새 시험곡에서 **Basic Pitch 14팀 중 꼴찌** (F4) | |

### PC가 먼저 돌려 볼 순서 (각자 나눈 트랙 1곡으로, 정답 있는 짝수 곡에서)
1. **건반 → Transkun** (MIT, 가볍고 점수 가장 높음): `pip install transkun` 후 `transkun 입력.wav 출력.mid` *(기억: 저장소 README의 명령. 실행 전에 README 확인)*
2. **보컬 → SOME** (MIT, 나눈 보컬에 바로 씀): 저장소 받고 releases의 가중치로 `python infer.py --model 가중치.ckpt --wav 보컬.wav` (확인)
3. **드럼 → ADTOF-pytorch** (비상업, 개인용이라 가능): 저장소 README 따라 설치. 하이햇 기준(5-3) 미달 문제와 바로 견줄 수 있음
4. **베이스·기타·그 밖 → YourMT3+** (Apache-2.0 가중치): HF mimbres/YourMT3 Space의 코드로 악기 하나씩
5. 여유가 있으면 **MuScriptor medium**(300M, 비상업·등록 필요) — 등록과 조건 동의는 사용자 몫
- 잴 것: 지금(Basic Pitch + attack.py)과 같은 곡, 같은 정답으로 음 시작 F1(50ms)과 끝까지 맞춘 음 F1. 나눈 트랙의 새어 든 소리 탓에 공개값보다 낮을 것이니 **차이만** 본다.
- 주의: ROSVOT·hFT·YourMT3 코드의 라이선스는 저장소에서 확인 못 했다. 개인용이라 문제는 작지만 THIRD_PARTY.md에 적을 때 확인.

## M8. 긴 구간 나누기 (D4)

| 이름 | 무엇 | 라이선스 | 쓸 점 |
|---|---|---|---|
| **SongFormer** (ASLP-lab, 2025) | 소리만 듣고 구간 시작·끝·이름(verse 등) | 가중치 **CC BY 4.0** (확인), 24kHz 입력, `AutoModel.from_pretrained(..., trust_remote_code=True)` (확인) | 받은 코드를 실행하므로 SheetSage2처럼 **살펴본 판(revision)만** 쓰기. 점수·크기는 모델 쪽에 없음 → PC가 자기 곡으로 재야 함 |
| all-in-one (mir-aidj, 2023) | 박·마디 첫 박·구간 함께 | MIT (기억) | SongFormer 논문의 비교 대상. Harmonix 학습 |
| 자기 유사 행렬 + Foote 새로움 곡선, MSAF | 고전 방법 | MIT (기억) | 음표가 있을 때: **박 단위 화음 줄·멜로디 음높이 줄**로 유사 행렬을 만들면 소리보다 반복이 또렷함. PR #33(recur.py)의 마디 유사도(옮김 포함 Jaccard)를 그대로 쓸 수 있음 |
- 제안: 소리 모델(SongFormer)의 경계 + 음표 반복(recur.py 마디 유사도)의 경계를 합치고, 둘이 ±1마디 안에서 맞으면 확신 높음. 맞추는 기준은 D4 합격 기준 그대로.

## M9. 음 있는 루프의 빠르기 (D2)

- **Font & Serra, "Tempo Estimation for Music Loops and a Simple Confidence Measure" (ISMIR 2016)** (확인): 루프 길이가 박 길이의 정수배(1~128박)에 얼마나 가까운지로 확신을 매김. 확신 = 1 − (가장 가까운 정수배와의 차이 ÷ 반 박). 앞뒤 무음을 뺀 길이로도 재서 가장 큰 값을 씀. 확신 0.95 이상만 남기면 정확도가 90% 넘음(남는 루프는 약 절반). 코드 github.com/ffont/ismir2016, Essentia에 LoopBpmConfidence가 있음.
- 트랙 툴에 맞추면: 빠르기 후보(박 찾기, 화음 바뀌는 주기, 음 시작 격자)마다 위 확신을 매겨 **루프 길이에 정수 박·정수 마디로 맞는 후보**를 고름. 화음 바뀌는 주기가 1·2·4마디로 루프를 나누는지도 같은 식으로 셀 수 있음. 코드 없이 수식만 가져오면 됨(라이선스 걱정 없음).

## M10. 음표로 나눈 트랙의 남은 오차 줄이기

| 이름 | 무엇 | 결과 | 쓸 점 |
|---|---|---|---|
| Score-informed MSS (2025, arXiv 2503.07352) | 악기별 피아노롤을 BiLSTM으로 읽어 X-UMX에 붙임 | 합성 실내악 +1.06dB, 실제 URMP +0.45dB, 관현악은 차이 없음. **틀린 악보에 대한 강건성은 안 잼** (확인) | 코드 github.com/ee7u/score-mss(라이선스 모름). 새로 학습해야 해서 M10 범위(이미 나눈 트랙에서 시작)와 다름 |
| Ewert & Müller 식 악보 기반 NMF (기억) | 음표 자리에만 배음 틀을 켜는 NMF | 고전 방법 | M10에 가장 가까움: 음표가 있는 시간·배음 칸만 "이 트랙 것"으로 표시 |
| Transcription Is All You Need (2020, arXiv 2010.11904) | 악보를 지도 신호로 분리 학습 | (안 읽음) | 참고만 |

- 제안하는 틀(합을 지키는 법): 각 트랙 스펙트로그램 |S_k|와 음표 배음 표시 H_k(0~1)로 가중치 W_k = |S_k|² · (1 + trust·α·(H_k − 평균))를 만들고, **섞은 소리 X에 W_k/ΣW로 다시 나눔**(Wiener식). 모든 트랙의 합이 X 그대로라는 조건이 자동으로 지켜짐.
- 안전장치: trust가 낮거나, 칸마다 여러 트랙의 음표가 겹치면 W를 원래 값으로 둠. E4에서 음표로 주인 바꾸기가 나빠진 일을 막으려면 **칸을 옮기는 양에 상한**(예: 원래 몫의 ±30%)을 둠.
- 재는 자료: Slakh2100(악기별 소리·MIDI, CC BY 4.0, 기억). M10 지시대로 정답·흐트린 음표·음표 없음·악기 이름 틀림 조건을 나눠 잼.

## Logic Pro 기준 빈 기능 (LOGIC_PARITY.md의 "일부")

| 기능 | Logic Pro가 하는 법 | 가져올 곳 |
|---|---|---|
| 퀀타이즈 풀기(Dequantize) | 음표마다 원래 자리를 따로 기억하고 언제든 되돌림 (기억) | 음표에 처음 시각 `t0`를 함께 저장하고 snap 때만 `t`를 바꾸면 됨. 따로 소스 필요 없음 |
| 무음 자동 제거(Strip Silence) | 문턱값, 가장 짧은 길이, 앞(pre-attack)·뒤(post-release) 여유 네 값 (기억) | Audacity "Truncate Silence"(GPL)·Ardour "Strip Silence"(GPL)가 같은 값 구성. 앱은 이미 고른 구간 비우기가 있으니 찾기만 더하면 됨 |
| 드럼 바꾸기·겹치기 (하이햇 미달) | Drum Replacer: 문턱값, 상대 모드, 시각 맞춤(offset) (기억) | 하이햇 구분은 위 M7의 **ADTOF**(하이햇 따로 냄)로 재 보기 |
| 플렉스 피치 35센트 넘게 옮길 때 음색 | 포먼트 유지 (기억) | D3(포먼트)는 미뤄 둔 일. 그때 WORLD(pyworld)·Signalsmith Stretch(MIT, 포먼트 보정 있음)·Rubber Band(GPL, 포먼트 유지 옵션) 견주기 (기억) |
| 트랙 나누기·구성 바꾸기 되돌리기 | 프로젝트 전체 되돌리기 | D5(되돌리기 설계)는 미뤄 둔 일 |

## 출처 (이번에 읽음)
- https://arxiv.org/html/2405.09940v2 (ROSVOT)
- https://github.com/openvpi/SOME
- https://arxiv.org/html/2407.04822v3 (YourMT3+)
- https://huggingface.co/muscriptor/muscriptor-large
- https://arxiv.org/html/2408.08653v2 (GAPS)
- https://huggingface.co/TuesdayCrowd/transkun-onnx (Transkun MIT, 크기)
- https://arxiv.org/html/2307.04305v1 (hFT-Transformer)
- https://github.com/MZehren/ADTOF
- https://huggingface.co/ASLP-lab/SongFormer/blob/main/README.md
- https://archives.ismir.net/ismir2016/paper/000195.pdf (Font & Serra)
- https://arxiv.org/html/2503.07352v2 (Score-informed MSS)

# 외부 레퍼런스와 빌려 쓸 소스 (기준: 로직 프로, 2026-12-30)

받아들일지는 로컬이 정한다. 라이선스 칸: **✓**는 이번에 원문 페이지에서 확인, **?**는 기억에 의존해 확인이 더 필요.
상업 칸: 툴과 만든 곡을 팔아도 되는가. **GPL·AGPL·NC(비상업)는 쓰지 않는다**(툴 전체가 묶이거나 판매 불가).

## A. 분리 품질 과제 (우선순위 순)

| 순위 | 과제 | 레퍼런스 | 라이선스 / 상업 | 이 툴에 적용하는 법 | 기대 / 위험 |
|---|---|---|---|---|---|
| 1 | 조용한 연주와 샌 소리 구별(레벨로 안 됨), p4 베이스 소실 15→26% | NMF로 간섭을 찾고 KAM으로 거르는 방법(Fano Yela 외 2016) https://arxiv.org/pdf/1609.06210 | 논문(알고리즘만 씀) | 크기 대신 **"주인 트랙으로 설명되는가"**로 가른다. ① `restore.py`가 배운 주인 트랙 음색(NMF 본)으로 쉬는 구간 소리를 설명해 보고 ② 그 소리의 시간 변화가 주인 트랙의 시간 변화와 같이 움직이면(상관 높음) 샌 소리, 따로 움직이면 연주. ③ 베이스는 Basic Pitch 음표가 있는 높이의 배음은 지키기 | 논문에서 NMF 단독보다 1.4~2.0dB. 위험: 주인과 같은 박에 같이 치는 연주(베이스+킥)는 샌 소리로 볼 수 있음 |
| 2 | 연주 중에 겹쳐 새는 소리(남은 약점 1), 쉴 때 노이즈 기준 미달 | KAMIR: 다채널 녹음의 마이크 번짐 줄이기(Prätzlich 외 ICASSP 2015) https://www.audiolabs-erlangen.com/content/05_fau/professor/00_mueller/03_publications/2015_PraetzlichBittnerLiutkusMueller_KAMIR_ICASSP.pdf · 페이지 https://members.loria.fr/ALiutkus/kamir/ · 상용 예: iZotope RX De-bleed(참조 트랙을 받아 번짐을 뺌) | 논문(알고리즘만) | 분리된 트랙을 "마이크"로 본다. `clean.py`가 이미 찾는 쉬는 구간에서 **트랙 i로 새는 소스 j의 주파수별 비율 λᵢⱼ(f)**를 재고, 그 비율로 연주 중에도 λ·|Sⱼ| 만큼을 주인에게 옮긴다(모두 위너로 다시 나누지 않고 잰 비율만). 합은 원곡 그대로 | 위너 전체 재분배(정확도 -1.4~4.4dB)보다 덜 건드림. 위험: λ를 잘못 재면 연주를 깎음 → 3-2(정확도) 기준으로 막기 |
| 3 | 재는 잣대 | MSST의 bleedless·fullness 지표 https://arxiv.org/pdf/2607.23395 | MIT ✓ | 노이즈(bleedless)와 소실(fullness)을 한 표에 같이 재서 둘의 맞바꿈을 숫자로 본다. 지금 3단계 보완 표와 같은 방향 | 잣대만 바뀜, 위험 없음 |
| 4 | 트랙 음량 0.7~2.1dB 작음 | UVR MDX 모델마다 `compensate` 계수 1.009~1.075(대부분 1.035) https://huggingface.co/spaces/aavi21458/UVR5/blob/main/models/MDX_Net_Models/model_data/model_data.json | UVR은 MIT ? (계수 생각만 씀) | p1~p4에서 트랙마다 정답에 맞는 최적 크기(최소제곱)를 재어 **트랙 종류별 고정 계수**로 둔다. 늘린 만큼은 "나머지"에서 빼서 합=원곡 유지 | 이 툴 수치(0.7~2.1dB)는 UVR(0.1~0.6dB)보다 커서 원인이 모델만은 아닐 수 있음(추측) → 먼저 계수를 재 보고 곡마다 흔들리면 포기 |
| 5 | 분리 자체의 정확도 | MSST 앙상블·TTA https://arxiv.org/pdf/2607.23395 | MIT ✓ | TTA(좌우 바꾸기·극성 뒤집기 평균)는 +0.00~0.06dB뿐이라 비추천. 앙상블(시간 영역 가중 평균)은 +0.2~0.46dB지만 두 번째 모델이 필요(예: Demucs, MIT ?) | 시간 2배 이상. 효과 작음 → 나중 |
| 6 | 하이햇 5-3 미달(-5.4dB), 열린 하이햇 | 드럼 분리로 드럼 악보 찾기 개선(2025) https://arxiv.org/html/2509.24853v1 — **열린/닫힌 하이햇 규칙**: 다음 하이햇까지(최대 150ms) 음량 최솟값이 최댓값의 75% 넘으면 열림 | 논문 CC BY-NC-SA(글), 규칙은 생각만 씀 | `drums._fit`이 묶기 전에 이 규칙으로 열림/닫힘을 먼저 나눠 본을 따로 만든다 | 열린 하이햇(-1.7)에 직접 효과 기대. 위험 작음 |
| 6' | (같은 과제, 큰 투자) | 드럼 전용 분리 모델: LarsNet https://github.com/polimi-ispl/larsnet · MVSep DrumSep 6종(하이햇 SDR 6.7~8.8) https://mvsep.com/algorithms/29 · StemGMD 자료 | LarsNet 가중치 **CC BY-NC ✓ → 불가**. DrumSep 라이선스 표기 없음 → 불가. inagoy drumsep(4종, 하이햇 없음) MIT ✓. **StemGMD 자료 CC-BY 4.0 ✓ → 직접 학습은 가능** | 상업 가능한 길은 StemGMD로 하이햇 전용 모델을 직접 학습하는 것뿐 | 큰 일(학습 GPU 시간). 규칙(6)을 먼저 |
| 7 | 화음 속 음 고치기(4-2 합성음에서 겨우 합격) | 악보를 아는 NMF 분리(score-informed NMF, Ewert·Müller 2012, 주소 미확인) · 상용: Melodyne DNA | 논문(알고리즘) / Melodyne은 독점 | 음표 목록으로 배음 본과 시간 구간을 묶어 놓고 NMF를 돌려 음마다 나누는 비율을 정한다. `layers.py` 분해에 음표 제약을 넣는 형태 | 실제 곡 정답이 없어 측정부터 필요 |

## B. 분리된 트랙을 참조해 원래 톤으로 새 트랙 만들기

**결론: 외부 라이브러리·플러그인 없이 된다.** 이미 `play.Sampled`(트랙에서 음마다 잘라 만든 샘플러)가 있고, 이번 브랜치에서 두 가지를 더했다(`claude/project-thread-gualiq`, 측정은 `tests/measure_tone.py`, 기록은 LOGIC_PLAN 보완 9).

- **세기 층**: 높이마다 세기가 다른 깨끗한 소리를 3개까지 모아, 연주할 음의 높이·세기에 가장 가까운 소리를 쓴다(로직 Sampler의 Velocity Zone과 같은 생각). 확인 곡에서 원래 톤과의 거리 3.12 → **1.87dB**.
- **톤 맞춤 EQ**: 신스·사운드폰트로 바꿀 때 원래 트랙의 평균 톤에 맞춘다(로직 Match EQ, iZotope Ozone Match EQ와 같은 생각). 신스 3.61 → **3.29dB**. 뽑은 소리에는 걸면 나빠져서 걸지 않는다.

외부 소스가 필요해지는 경우와 받을 곳:

| 경우 | 소스 | 라이선스 / 상업 | 비고 |
|---|---|---|---|
| 트랙에 없는 악기를 새로 넣기 | MuseScore General sf3(이미 연결, 받기만 하면 됨) | MIT ✓(THIRD_PARTY.md) | GM 드럼 키트(뱅크 128)도 들어 있어 12단계 드럼 키트를 새 파일 없이 할 수 있음 |
| 더 좋은 GM 음색 | GeneralUser GS | 자체 허용 라이선스 ?(상업 음악 제작 허용으로 알려짐, 원문 확인 필요) https://scancode-licensedb.aboutcode.org/generaluser-gs-2.0.html | 받기는 사용자 허락 뒤 |
| 트랙에 없는 높이까지 원래 톤으로(멀리 옮기면 음색 변함) | DDSP(Magenta) — 트랙 몇 분으로 그 악기의 배음+잡음 합성기를 학습 https://magenta.tensorflow.org/ddsp | Apache-2.0 ?(코드) | TensorFlow 필요, 학습 시간. 세기 층을 실제 곡으로 재 본 뒤 모자라면 |
| 신스 곡의 음색을 손잡이로 맞추기 | 신스 파라미터 추정(sound matching), 예: DDX7(FM) https://arxiv.org/pdf/2208.06169.pdf | 논문 CC BY 4.0, 코드 라이선스 미확인 | 연구 단계. 나중 |
| 음색 전이(목소리→악기) | RAVE https://github.com/acids-ircam/RAVE | 라이선스 이름이 페이지에 없음 → 확인 전 쓰지 않기 | 목표와 거리 있음 |
| 비슷한 샘플 찾기 | LAION CLAP(이미 씀) | 모델 라이선스 ? 확인 필요 | 이미 연결 |

## C. 메뉴·기능별 (LOGIC_PARITY.md의 필요·나중 항목 중 아직 없거나 일부인 것)

| 기능 | 로직 프로 | 빌려 쓸 것 | 라이선스 / 상업 | 차이·제안 |
|---|---|---|---|---|
| 스템 분리 | Stem Splitter(보컬·드럼·베이스·기타·피아노·나머지) | 지금 MVSep Mega 53(MSST 구조) | MIT ✓ | 종류는 로직보다 많음. 품질 과제는 A |
| 저장·되돌리기 통합 | Save, Undo History | 없음(직접) | - | 임시 파일 뒤 바꿔치기, 앞뒤 값 목록. 라이브러리 불필요 |
| MIDI 불러오기 | File > Import > MIDI | pretty_midi, mido | MIT ? | 이미 requirements에 pretty_midi를 테스트가 씀 |
| 구간 자르기·합치기·반복·넣기/빼기 | 트랙 영역 Edit | 설계 참고: Ardour·Tracktion의 "구간 목록" | GPL → 코드 가져오지 않음 | 화면은 waveform-playlist(MIT ?)·wavesurfer.js(BSD-3 ?) 참고 가능 |
| 퀀타이즈·스윙 | Quantize, Swing % | Magenta note_seq의 퀀타이즈 | Apache-2.0 ? | 공식이 간단해 직접 구현이 낫다 |
| 시간 늘이기·플렉스 타임 | Flex Time | **Signalsmith Stretch**(python-stretch, 윈도 휠 있음) https://pypi.org/project/python-stretch | MIT ✓(둘 다) | librosa 위상 보코더보다 품질 좋음. Rubber Band는 GPL/유료 → 불가 |
| 플렉스 피치(센트, 포먼트 지킴) | Flex Pitch | 음높이: torchcrepe ? 또는 librosa pyin(ISC). 포먼트: Signalsmith Stretch 또는 WORLD(pyworld) | pyworld는 윈도 휠이 3.8까지라 3.13에서 어려움 ✓ | 계획대로 직접 TD-PSOLA가 현실적. 높이 바꾸기만은 Signalsmith로 먼저 시험 |
| 박·첫 박·빠르기 두 배/절반 | Smart Tempo | **Beat This!**(첫 박까지) https://pypi.org/project/beat-this/ | 코드·가중치 MIT ✓ | 지금 librosa 박 찾기보다 강함, 첫 박이 나옴. madmom은 모델이 **NC ✓ → 불가** |
| 화음 트랙·조 | Chord Track, Key | madmom 화음 모델 | NC ✓ → 불가 | 지금 chords.py 유지 + Beat This 첫 박에 맞춰 화음 경계 |
| 마커·편곡 구간 | Arrangement Markers | librosa 구조 분석(되풀이 행렬) | ISC ? | 화음 반복 후보와 함께 |
| 새 악기 트랙·사운드폰트 | Software Instrument, Sampler 라이브러리 | TinySoundFont + MuseScore General(이미) | MIT ✓ | B 참고 |
| 샘플러·퀵 샘플러 | Quick Sampler | 이번 세기 층(B), TinySoundFont 구조 | MIT ✓ | 샘플 고르고 바꾸는 화면이 남음 |
| 드럼 바꾸기·드럼 키트 | Drum Replacement, Drum Machine Designer | MuseScore General 드럼 뱅크 | MIT ✓ | 타점은 이미 있음(drums.py) |
| 세션 플레이어 | Session Players | Magenta GrooVAE/Drumify | Apache-2.0 ?(TensorFlow) | 나중. 규칙 기반이 먼저 |
| EQ·컴프레서·리버브·딜레이 | Channel EQ, Compressor, ChromaVerb, Delay | RBJ 바이쿼드 공식, Freeverb 구조(공개) | 공식·공개 ? | Pedalboard는 **GPL ✓(계획 문서)** → 불가 |
| 레벨 미터·음량 | Level Meter, Loudness Meter | pyloudnorm | MIT ? | remaster.lufs가 있음. 트랙별 최대값만 추가 |
| 자동화 | Automation | 없음(직접) | - | 점 목록 직선 보간 |
| 루프 찾아 넣기 | Loop Browser, Apple Loops | 빠르기 맞춤: Signalsmith Stretch. 소스: Freesound(소리마다 CC0/CC-BY/NC 다름) | 소리마다 다름 → NC 거르기 필수 | 애플 루프는 로직 밖 사용 불가로 알려짐 ? |
| 화면 건반 | Musical Typing | Tone.js | MIT ✓(계획 문서) | 나중 |
| 피아노롤 화면 | Piano Roll | signal(ryohey) | MIT ✓(계획 문서) | 이미 참고 중 |
| 다른 DAW로 | Export | dawproject | MIT ? | 이미 됨 |

## 한 줄 요약(로컬에 넘길 우선순위)
1. 샌 소리/조용한 연주 구별을 "주인 트랙 음색으로 설명되고 시간 변화가 같이 움직이는가"로 바꾸기(A-1), 2. 잰 번짐 비율로 연주 중 번짐 옮기기(A-2), 3. 열린/닫힌 하이햇 규칙(A-6), 4. 세기 층 샘플러를 실제 곡 베이스·기타로 재기(B, 브랜치에 있음), 5. Beat This!로 박·첫 박 교체(C), 6. Signalsmith Stretch로 시간 늘이기(C).

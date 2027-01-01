# 23단계(박자·화음·음정 교정)와 14단계의 '없음' 기능 레퍼런스 (2027-01-01 12:30 KST, 클라우드)

범위: tests/parity/features.csv에서 '지금'이 '없음'인데 받은편지함에 레퍼런스가 없던 것.
- 23단계: I04, I07, I08, I14, I15, I16, I18, I21, I24, I28, I29, I32
- 14단계: J04, J05, J13

각 항목은 Logic Pro에서 하는 일, 차용할 소스(라이선스), 만드는 법, 잴 기준 순서로 적었다. 라이선스 가운데 확인하지 못한 것은 그렇게 적었다. 트랙 툴은 개인용이라 비상업 조건(NC)도 후보로 둔다.

## 빠르기·박자표 (I04, I07, I08)
- **I04 두드려 빠르기 찾기**: Logic은 Tap Tempo(키 명령)를 쓴다. 외부 소스는 필요 없다.
  - 만드는 법: 두드린 시각 간격의 가운데값으로 빠르기를 정한다. 가운데값이라 한 번 어긋난 두드림에 흔들리지 않는다. 마지막 8번만 보고, 2초 쉬면 새로 시작한다.
  - 잴 기준: 합성 메트로놈에 ±20ms 흔든 두드림 16번 → 빠르기 오차 1% 이내.
- **I07 빠르기 계산 명령(일정·곡선·늘이기)**: Logic은 Tempo Operations 창을 쓴다. 외부 소스는 필요 없다.
  - 만드는 법: 점 사이를 일정·직선·곡선(지수)으로 채우는 식이다. 박 지도는 빠르기를 적분해 다시 만든다. '늘이기'는 구간의 박 수를 고정하고 길이를 바꾼다.
  - 잴 기준: 120→60 BPM 4마디 직선일 때 박 시각이 해석식과 1ms 안.
- **I08 빠르기·박자표·표시 여러 벌**: Logic은 Tempo Sets와 Marker Sets를 쓴다.
  - 만드는 법: score.json에 `sets: {이름: {beats, bar, meter, marks}}`를 두고 고르면 바꿔 끼운다. 구간 편집이 모든 벌을 함께 옮겨야 한다(N5의 keys처럼 `_follow`에 넣는다).

## 화음 (I14, I15, I16)
- **I14 화음을 음으로·음을 화음으로**: Logic은 Chord Track → Pattern·Session Player를 쓴다.
  - 차용: **music21**(BSD-3)의 `chord.Chord`, `harmony.ChordSymbol`(이름 ↔ 구성음), voice leading 도구. 이미 `chords.py`에 구성음 표가 있으면 새로 들이지 않고 '가까운 자리바꿈'(앞 화음과 움직임 합이 가장 작은 자리바꿈) 규칙만 더한다.
  - 잴 기준: I–vi–IV–V에서 각 성부 이동이 장2도 이하.
- **I15 화음 패드·화음 추천**: Logic은 Chord Pads와 '다음 화음' 제안을 쓴다.
  - 차용 자료: **Chordonomicon**(66만 곡 화음 진행, 장르·구간 정보, **CC BY-NC 4.0**, huggingface ailsntua/Chordonomicon). 개인용이면 쓸 수 있다.
  - 만드는 법: 조에 맞춘 도수로 바꾼 뒤 2~3 화음 연쇄 빈도(n-gram)로 '다음 화음' 상위 5개를 낸다. 모델 없이 표 하나다.
  - 조심할 것: 화음 출처가 사용자 탭일 수 있다(README에 없음). 그래서 '정답'이 아니라 추천용으로만 쓴다. 확인곡(Isophonics·RWC)과 겹치는지는 쓰기 전에 본다.
- **I16 화음 리듬·묶음·진행 틀**: Logic은 Chord Pads의 Progression·Strum을 쓴다.
  - 만드는 법: 틀을 `{박 자리, 화음 도수}` 목록으로 저장하고 조·빠르기에 맞춰 편다. I15의 표에서 흔한 4마디 틀을 고르면 바로 채울 수 있다.

## 조옮김 트랙 (I18)
- Logic은 Transposition Track(구간마다 반음, 드럼 제외)을 쓴다. 외부 소스는 필요 없다.
- 만드는 법: 구간 `[{s, e, semis}]`를 두고, 재생할 때 악기 트랙의 음표에 더한다. 오디오 트랙이면 음높이 바꾸기(Rubber Band 또는 Signalsmith)를 쓴다. 드럼·'높이 없음' 트랙은 빼고, 화음·조(`keys`)도 같이 옮긴다.
- 잴 기준: +2 구간의 음표가 모두 +2, 드럼 음표는 그대로, MusicXML의 조표가 바뀐다.

## 노래 음색 (I21, I24)
- **I21 음색(포먼트)·치찰음 따로**: Logic은 Flex Pitch의 Formant Shift와 DeEsser 2를 쓴다.
  - 차용(포먼트): **Signalsmith Stretch**(MIT)의 `formantSemitones`, `formantCompensation`, `formantBaseHz`(1.3.2 README에서 확인). 음높이만 바꾸고 포먼트는 지키는 데 바로 쓸 수 있다.
  - 차용(분해): **pyworld**(래퍼는 MIT, 본체 WORLD의 라이선스는 확인 못 함). harvest·cheaptrick·d4c로 f0, 스펙트럼 포락, 비주기를 나눈다. 포락을 주파수 축으로 늘리면 포먼트가 옮겨진다.
  - 치찰음: 4~10kHz 밴드의 크기가 전체보다 일정 dB 넘는 곳만 줄인다(DeEsser 방식). 비주기 성분이 큰 곳만 다룬다.
  - 잴 기준: 반음 ±4 바꾼 노래에서 포먼트(LPC 첫 두 봉우리)가 원래와 5% 안.
- **I24 배음별 음색 고치기(멜로다인 Sound Editor)**: Melodyne Sound Editor가 같은 일을 한다. Logic에는 없다.
  - 만드는 법: 음마다 f0를 따라 배음 k의 크기를 재고(정현파 모델), 배음마다 이득을 곱해 다시 합친다. 잔차(배음 밖 소리)는 그대로 더한다.
  - 차용 후보: **sms-tools**(AGPL-3, 정현파+잔차 모델의 교과서 구현). 공개 저장소라 AGPL은 괜찮다. THIRD_PARTY.md에 적는다.
  - 잴 기준: 합성 톱니파에서 배음 3만 -12dB → 그 배음만 12±1dB 줄고 나머지는 ±0.5dB.

## 여러 트랙·두 소리 맞추기 (I28, I29)
- **I28 여러 트랙 함께 박자 맞춤(위상 유지)**: Logic은 Quantize-Locked(위상 고정) 그룹 Flex를 쓴다.
  - 만드는 법: 기준 트랙(보통 킥·스네어)의 타점으로 한 개의 시간 지도를 만든다. 그 지도를 같은 그룹 트랙 모두에 같은 늘이기로 쓴다. 트랙마다 따로 늘이면 마이크 사이 위상이 어긋나므로 지도가 하나여야 한다. N6의 ADTOF 타점을 기준으로 쓸 수 있다.
  - 잴 기준: 같은 소리를 다른 지연(0·1·3ms)으로 둔 세 트랙을 맞춘 뒤 서로의 지연이 그대로(상관 최대 자리 ±1샘플).
- **I29 두 노래 맞추기(Audio Alignment)**: Logic에는 없다. Cubase·Pro Tools의 Audio Alignment, Revoice가 같은 일을 한다.
  - 차용: **Sync Toolbox**(groupmm/synctoolbox, **MIT**). 크로마+온셋 특징과 메모리 제한 다중 해상도 DTW(MrMsDTW)로 오디오끼리 맞춘다. librosa 위에서 돈다.
  - 만드는 법: 기준 노래와 맞출 노래의 DTW 경로 → 시간 지도 → 지금 늘이기 엔진으로 맞출 노래를 휜다.
  - 잴 기준: 같은 노래를 ±5% 빠르기로 흔든 합성에서 음 시작이 20ms 안.

## 곡 이해표 (I32)
- 지금 있는 것을 한 자료로 묶는 일이라 새 소스는 거의 필요 없다. 박(beats), 화음(SheetSage2), 조(keys), 드럼 타점(ADTOF), 음표(notes와 확신 `maybe`), 구간(marks)이 있다.
- 만드는 법: 시각마다 `{무엇, 값, 확실한 정도}`를 한 표로 두고, 확실한 정도가 낮은 곳부터 듣기 목록을 만든다.
- 확실한 정도로 쓸 값: 모델마다 이미 나오는 값을 쓴다. ADTOF는 활성값, SheetSage2는 확률, 음표는 세기와 '아마' 판정이다. 새 숫자를 만들지 않는다.

## 14단계: 주파수 그림 편집과 가사 (J04, J05, J13)
- **J04·J05 분리 결과를 붓으로 고치기, 지우고 메우기(SpectraLayers)**: Logic에는 없다. Steinberg SpectraLayers, iZotope RX Spectral Repair가 같은 일을 한다.
  - 차용: Audacity의 스펙트럼 선택 편집(GPL-2). 소리 처리 자체는 STFT 마스크라 외부 코드가 필요 없다.
  - 만드는 법: 화면에서 시간·주파수 사각형이나 붓 마스크를 그린다. 그 칸을 다른 트랙으로 옮기거나, 지운 칸을 앞뒤 프레임 크기의 보간으로 메운다. 위상은 원래 것을 쓴다.
  - 잴 기준: 옮긴 뒤 두 트랙의 합이 원래 합과 같아야 한다(-90dB 안, 되돌릴 수 있음).
- **J13 말·가사를 글자로**: Logic에는 없다(Logic 11의 가사 기능은 손으로 적기).
  - 차용: **WhisperX**(m-bain/whisperX, **BSD-2-Clause**). wav2vec2 정렬로 낱말마다 시각을 준다. large-v2가 그래픽카드 8GB 안에 들어간다(README). 한국어 정렬 모델이 기본 목록에 있는지는 README에 없어 `alignment.py`의 `DEFAULT_ALIGN_MODELS_HF`를 봐야 한다.
  - 만드는 법: 나눈 보컬 트랙을 넣는다. 낱말 시각을 노래 음표와 묶으면 악보 가사(MusicXML lyric)가 된다.
  - 잴 기준: 공개 가사 정렬 자료(예: DALI, JamendoLyrics)의 낱말 시작 오차 중앙값. 확인곡과 겹치지 않는 곡으로 잰다.

## 출처
- Sync Toolbox https://github.com/groupmm/synctoolbox (MIT, README)
- Chordonomicon https://huggingface.co/datasets/ailsntua/Chordonomicon (cc-by-nc-4.0, README 메타데이터)
- WhisperX https://github.com/m-bain/whisperx (BSD-2-Clause), README https://raw.githubusercontent.com/m-bain/whisperX/v3.8.6/README.md
- Signalsmith Stretch 1.3.2 README https://unpkg.com/signalsmith-stretch@1.3.2/README.md (formant 옵션)
- pyworld https://github.com/JeremyCCHsu/Python-Wrapper-for-World-Vocoder (래퍼 MIT, WORLD 본체 라이선스 미확인)

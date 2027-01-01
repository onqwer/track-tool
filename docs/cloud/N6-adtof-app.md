# N6: 드럼 트랙 타점을 ADTOF로 (PR 54, 2027-01-01, 클라우드)

Before: 앱은 분리 원자료에서 소리가 커진 곳으로 킥·스네어·하이햇·탐만 찾았고 심벌은 찾지 않았다(MDB 12곡 전체 F1 67.1).

After: '드럼' 트랙의 타점을 ADTOF 모델로 찾는다. 심벌(크래시·라이드)까지 다섯 갈래를 찾는다. 새 PC에서 N4 도구로 잰 같은 방법의 점수는 86.3이다. 모델을 받지 못하거나 오류가 나면 예전 방법으로 찾고 까닭을 알린다. 이미 만든 노트는 바뀌지 않는다(노트를 새로 만들 때만).

## 바뀐 것
- **`tracktool/adtof.py`(새 파일)**: ADTOF-pytorch(커밋 85c192e)의 스펙트럼, Frame RNN, 봉우리 찾기에서 계산에 필요한 만큼만 옮겼다. 새 라이브러리는 없다(torch·librosa·numpy). 가중치 3.6MB는 `fission.py`처럼 `mega.cached_model`로 처음 쓸 때 고정된 커밋 주소에서 받고 크기와 SHA-256을 확인한다. 저장소에는 넣지 않았다.
- **`tracktool/drums.py`**
  - `hits_in`: '드럼' 트랙 파일을 원래 크기로 넣는다. raw의 FLAC이면 `RAW_GAIN`을 되돌리고 구간 편집(runs)을 따른다. 따로 꺼낸 킥·스네어·하이햇·탐 트랙이 있으면 그 갈래는 드럼 트랙에 없으니 드럼 트랙에서 찾은 것은 버리고, 그 트랙에서 지금처럼 `find_hits`로 찾는다. 드럼 트랙에 나눈 트랙을 더해 넣지는 않는다(두 번 들어간다).
  - `model_hits`: 세기(`v`)는 `find_hits`와 같은 식으로 잰다(타격 뒤 0.07초의 가장 큰 소리 ÷ 그 갈래의 90% 타격). 갈래의 원자료가 있으면 그것으로, 심벌과 원자료가 없는 갈래는 드럼 트랙으로.
  - 심벌은 `CYMBAL = 49`이고 `PART`·`NAMES`에 넣었다. `PITCH`(분리 모델이 내는 네 가지)는 그대로다.
- **하이햇 거르기**: 모델이 낸 하이햇마다, 그 시각부터 0.1초 동안 하이햇 원자료(`raw/hh.flac`, 없으면 PR 43의 `raw/hits/hh.flac`)가 드럼 트랙보다 20dB 이내로 크고 -50dBFS를 넘을 때만 남긴다. 이는 `choose_stems`가 '들리는 구간'으로 보는 기준이고 `_heard`와 같다. 킥·스네어·탐 원자료는 있는데 하이햇만 지워졌으면(분리할 때 너무 작음) 하이햇을 모두 뺀다. 원자료가 하나도 없으면 알 길이 없어 거르지 않는다. `TRACKTOOL_HH_CHECK=0`으로 끈다.
- **못 쓸 때**: `adtof.Unavailable`이면 `find_hits`로 돌아간다. 까닭은 노트 만들기의 진행 메시지("… 드럼 타점은 기본 방법으로 찾았어요.")와 `score.json`의 `hits_by`에 남긴다. `TRACKTOOL_BASIC_HITS=1`이면 모델을 쓰지 않는다. 예전 방법의 값을 재는 시험 9개가 이것을 켠다(`test_extras`의 `TRACKTOOL_BASIC_CHORDS`와 같은 방식).
- **심벌이 지나가는 곳**: 악보(`notation.GM_DRUMS`, `staff.js`)와 MIDI는 이미 49를 안다. 소리 바꾸기는 지금처럼 심벌을 원래 소리로 둔다.
  - `tracktool/assets/score.js`를 세 줄 고쳤다. **지시의 파일 목록 밖이다.** 드럼 줄의 범위가 35~46이라 심벌 음표가 줄 밖에 그려져 고를 수 없었다. 그래서 범위를 50으로 넓히고 이름 '심벌'을 붙였고, 타격 소리 '모두'의 종류에서 심벌을 뺐다(안 빼면 늘 '섞임'으로 보인다).

## 시각 (10ms 이름)
- 코드에서 칸과 시각을 잇는 곳: 칸 i는 i×441 샘플을 가운데로 한 2048 샘플 창이고(`center=True`, 원본의 madmom과 같음), 봉우리 칸 j를 j/100초로 낸다. 원본이 배울 때도 정답을 가장 가까운 칸(반올림)에 놓았다(`track.py getDenseEncoding`, Frame_RNN의 `labelOffset` 0). 그래서 코드에는 까닭이 없다.
- 시작을 샘플까지 아는 합성 드럼에서도 이르다. 칸 사이 아무 데나 친 30초 곡 6개에서 평균 킥 -5ms, 스네어 -9ms, 하이햇 -9.5ms였다(칸 어림만이면 평균 0). 즉 MDB 정답의 버릇이 아니라 모델이 배운 시각이 이른 것이다.
- 갈래와 소리마다 달라 한 값으로 밀 근거가 약하다. 그래서 밀지 않았다. 재 볼 수 있게 `TRACKTOOL_ADTOF_LAG_MS`만 두었다(기본 0).

## 재는 법 (새 PC, 같은 12곡)
`tests/run_adtof.py`에 앱 코드로 재는 길을 더했다.
```
:: 거른 것
.venv\Scripts\python.exe tests\run_adtof.py 앱결과폴더 결과\on --from drums --engine app --hh-check on --truth MDB\annotations --json on.json
:: 거르지 않은 것
.venv\Scripts\python.exe tests\run_adtof.py 앱결과폴더 결과\off --from drums --engine app --hh-check off --truth MDB\annotations --json off.json
```
- 하이햇 원자료는 드럼 파일 곁의 `raw/hh.flac`(없으면 `raw/hits/hh.flac`)에서 찾는다. 앱과 같은 규칙이다.
- **N4 도구의 빠진 점을 고쳤다**: `raw/` 안의 FLAC을 절반 크기로 넣고 있었다. 이제 원래 크기로 되돌린다(`--engine package`도).

## 확인한 것 (클라우드, 리눅스, 파이썬 3.11)
- `tests/test_adtof.py` 6개 통과.
  - 원본 패키지와 같음: 44.1kHz와 48kHz에서 스펙트럼 완전히 같음, 모델 출력 차이 0, 타점 46개 모두 같음. 패키지가 없으면 건너뛴다.
  - 그 밖: 봉우리 찾기, raw FLAC 크기 되돌리기, 따로 꺼낸 킥, 하이햇 거르기 켜고 끄기(원자료 지워짐, `raw/hits` 포함), 못 쓸 때 돌아가기.
  - 심벌이 옮기기·지우기·새 타격·소리 바꾸기·MusicXML·MIDI를 지나가는지.
- test.bat 목록(test_adtof 더함)을 돌렸다. 실패는 전과 같은 환경 문제 4개뿐이다(yt-dlp·basic_pitch 없음, root로 실행).
- 실제 모델을 `hits_in`으로 합성 드럼에 돌렸다: 킥 15/16, 스네어 16/16, 하이햇 63/64, 헛것 0. 합성 심벌은 찾지 못했다(실제 심벌 소리가 아님).
- MDB 12곡과 나머지 11곡은 PC 몫이다.

## 알아 둘 것
- PR 43도 `drums.hits_in`을 고친다. 43이 먼저 병합되면 main을 합친다.
- 심벌은 크래시와 라이드를 가르지 못해 모두 49(Crash Cymbal 1)다.
- 곡 전체를 모델에 한 번에 넣는다(원본과 같음). 그래픽카드에서 오류가 나면 CPU로 한 번 더 한다.


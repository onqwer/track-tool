# N4: ADTOF로 심벌까지 드럼 타점 재기 (PR 47, 2027-01-01 08:35 KST, 클라우드)

Before: 앱은 심벌(크래시·라이드)을 찾지 않아 MDB Drums 정답 4,791개 가운데 729개를 늘 놓친다. 심벌까지 찾는 다른 모델을 같은 잣대로 잴 도구가 없었다.

After: `tests/run_adtof.py`가 ADTOF 모델(킥·스네어·탐·하이햇·심벌 다섯 갈래)로 곡마다 타점을 찾아 `measure_drums.py`가 읽는 글자 파일로 저장하고, 바로 재면 앱의 지금 방법과 갈래마다 F1을 나란히 보인다. 앱 코드는 건드리지 않는다.

## 쓰는 법 (새 PC, 같은 12곡)
```
.venv\Scripts\python.exe -m pip install pretty_midi git+https://github.com/xavriley/ADTOF-pytorch@85c192e78f716ea0b111cc8a5ee4a8f6a3a4f8a9
:: 완성곡 그대로
.venv\Scripts\python.exe tests\run_adtof.py MDB\audio\full_mix 결과\mix --from mix --truth MDB\annotations --app 나눈소리폴더 --json mix.json
:: 앱이 나눈 드럼 트랙 (앱이 킥 등을 따로 꺼냈으면 --parts drums,kick,snare,hh,toms)
.venv\Scripts\python.exe tests\run_adtof.py 앱결과폴더 결과\drums --from drums --truth MDB\annotations --app 나눈소리폴더 --json drums.json
```
- 12곡만 든 폴더를 준다. 정답 폴더의 곡 가운데 타점 파일이 없는 곡은 "뺀 곡"으로 센다.
- 따로 잴 때: `measure_drums.py --hits 결과\mix MDB\annotations`.

## 가중치: ADTOF 자료만으로 배운 판
- 공개 가중치는 하나뿐: 원본 `Frame_RNN_adtofAll_0`(5.4MB)을 옮긴 `adtof_frame_rnn_pytorch_weights.pth`(3.6MB, SHA-256 `1bc986e5…7320`), 패키지 안에 들어 있다.
- 근거 ① 원본 `adtof/model/dataLoader.py`에서 같은 꼴의 이름 `tmidt-valAdtofAll`의 검증 자료가 `adtof_yt`·`adtof_F70`(둘 다 ADTOF)이고, `adtof-all`의 배움 자료도 그 둘뿐이다. MDB를 넣은 판은 `all`·`public`이라는 다른 이름이다.
- 근거 ② 공개 모델을 그대로 잰 논문 Noise-to-Notes(arXiv 2509.21739, 표 1)가 배움 자료를 "ADTOF"만으로 적는다(그 논문의 MDB 전체 F1 86.87).
- 원본 논문(Signals 2023)은 ADTOF-RGW+YT로 배운 모델을 MDB에서 배우지 않고 재 전체 F 0.81이라고 적었다. 12곡 점수가 이보다 훨씬 높으면 의심할 것.
- 라이선스 CC BY-NC-SA 4.0(비상업, 개인용이라 쓸 수 있음). 가중치·소리·결과는 저장소에 올리지 않는다.

## 확인한 것 (클라우드, 리눅스, 파이썬 3.11)
- `tests/test_measure_drums.py` 10개 통과(새 시험 2개: `--hits` 읽기와 심벌 세기, 완성곡·드럼 폴더 찾기와 트랙 더하기).
- 실제 모델로 ADTOF-pytorch의 예제 곡을 돌려, 패키지가 낸 예제 MIDI와 타점 136개가 모두 같았다(도구가 모델 출력을 바꾸지 않는다는 확인일 뿐, 정확도 근거는 아니다). CPU로 약 5초.
- 윈도우에서 깔리는지와 MDB 12곡 점수는 보지 못했다(PC 몫).

## 알아 둘 것
- ADTOF의 심벌은 크래시와 라이드다. MDB의 심벌 묶음에는 차이나·스플래시도 있어 그만큼 놓침으로 센다.
- 문턱값은 원본 Frame_RNN의 값(0.22, 0.24, 0.32, 0.22, 0.30). 12곡을 보고 바꾸지 않았다.


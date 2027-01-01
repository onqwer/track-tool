Before: 계획의 J16("트랙의 99% 이상에서 악기 이름이 맞음")을 잰 적이 없다.

After: `python tests/measure_instrument.py --slakh <babyslakh_16k> --jobs <output> [--half calib|check|all] [--json out.json]`가 BabySlakh 곡마다 정답 트랙을 앱이 그 소리를 담은 트랙의 이름과 견주고, 갈래별 맞은 비율과 무엇을 무엇으로 불렀는지 낸다. 앱 코드는 고치지 않았다.

## 앱이 이름을 붙이는 방법 (0.26.0 코드에서 찾은 것)
- 트랙 이름은 분리 모델(MegaStem)이 낸 소리의 이름 그대로다(`separate.STEM_KO`의 키). `plan.choose_stems`가 따로 둘 것을 고르고 나머지는 `other`에 모인다. 소리를 다시 듣고 이름을 바꾸는 단계는 없다.
- 묶음 이름(keys, guitar, wind, bowed_strings, percussion, vocals, drums)은 안의 악기가 하나뿐이거나 가를 수 없을 때 남는다(`plan._split_mixed`).
- 더 나눈 트랙의 꼬리(synth-1, piano-melody, other-ai-piano)는 떼고 본다(`plan.SPLIT_NAME`, `separate.kind`).
- 분석 화면의 '악기 추정'(`insight.classify`, AST)은 보여 주기만 해서 재지 않는다.

## 맞음의 정의 (자료를 보기 전에 정함)
- **담긴 트랙**: 16kHz 모노로 앱 트랙마다 c = <정답, 앱 트랙>을 구해 가장 큰 트랙. 앱 트랙의 합이 원곡이라 c의 합은 <정답, 원곡>이고, 그 몫을 '담긴 몫'으로 적는다.
- **엄격**: 그 트랙 이름이 정답의 갈래 하나만 가리킬 때 맞음. **너그러움**: 묶음 이름도 그 안의 갈래면 맞음(keys → 피아노·오르간·신스·건반 타악기). `other`에 들었으면 '이름 없음'으로 틀림.
- **뺀 것**: 원곡 에너지의 0.2% 미만(`MIN_LISTED`, 앱이 직접 고를 수 있게 남기는 문턱)은 '작아서 뺌', `audio_rendered: false`는 '소리 없음'.
- **반 나누기**: 곡 이름의 SHA-256 차례로 앞 반은 정하는 곡(calib), 뒤 반은 확인하는 곡(check). 기본값은 calib.

## 갈래를 잇는 표
정답 쪽은 GM 악기 번호(`program_num`, 0부터)의 8개 묶음을 따른다. 묶음 안에서 앱 이름과 갈래가 갈리는 것만 따로 뒀다.

| 갈래 | GM 번호(드럼은 is_drum) | 앱 이름 |
|---|---|---|
| 드럼 | is_drum | drums, kick, snare, hh, toms |
| 베이스 | 32~39 | bass, double-bass(현악기도) |
| 기타 | 24~31, 46 하프, 104~107 시타르·밴조·샤미센·고토 | guitar, acoustic-/electric-guitar, ukulele, mandolin, banjo, dobro, sitar, harp |
| 피아노 | 0~7 | piano, digital-piano, harpsichord |
| 오르간 | 16~21, 23(아코디언 포함) | organ, accordion |
| 건반 타악기 | 8~15, 108 칼림바 | glockenspiel, marimba, bells |
| 현악기 | 40~45, 48~51, 110 피들 | violin, viola, cello, bowed_strings |
| 금관 | 56~63 | brass, trumpet, trombone, french-horn, tuba |
| 목관 | 22 하모니카, 64~79, 109 백파이프, 111 샤나이 | woodwind, saxophone, flute, clarinet, oboe, bassoon, harmonica |
| 신스 | 80~103 | synth |
| 보컬 | 52~54 | vocals, lead-vocal, back-vocal |
| 타악기 | 47 팀파니, 112~119 | percussion, congas, tambourine, triangle, timpani, wind-chimes |
| 효과음 | 55, 120~127 | (없음) |
| 묶음 | | keys, wind(금관·목관), percussion(타악기·건반 타악기) |

## 악기를 알아맞히는 공개 모델 (글로만)
| 모델 | 쓰는 조건 | 크기 | 배운 자료 | 공개된 점수 |
|---|---|---|---|---|
| AST `MIT/ast-finetuned-audioset-10-10-0.4593` (앱의 `insight.classify`가 이미 씀) | BSD-3-Clause(모델 카드 기준, 여기서 다시 확인 못 함) | 약 350MB | AudioSet 527갈래 | AudioSet mAP 0.459 |
| PANNs Cnn14 (Kong 외 2020) | 가중치 CC BY 4.0(Zenodo 3987831) | 327.4MB, 작은 Cnn10은 25.2MB | AudioSet | mAP 0.431, Cnn10 0.380 |
| Essentia `mtg_jamendo_instrument` (discogs-effnet 위 분류기) | CC BY-NC-SA 4.0(비상업, 개인용이라 후보) | 분류기는 작고 EffNet 바탕 모델이 따로 든다(크기 확인 못 함) | MTG-Jamendo 악기 40갈래 | 시험 자료 ROC-AUC 0.78, PR-AUC 0.20 |
| (참고) YourMT3+ | 확인 못 함 | 확인 못 함 | **Slakh를 포함해 배움** | Slakh 점수는 부풀려져 있어 이 자료로 잴 수 없다 |

- 앞의 셋은 곡 전체나 10초 조각의 소리 종류를 맞히는 모델이고, 나눈 트랙 하나에 돌리는 것이라 앱에 쓰려면 트랙마다 돌리면 된다. AudioSet·Jamendo는 Slakh와 겹치지 않는다(Slakh는 렌더링한 MIDI).

## 시험
- 새 `tests/test_measure_instrument.py` 6개: GM 128개가 모두 갈래에 들어감, 꼬리 떼기, PyYAML 없이 읽기, 반 나누기, 가짜 두 곡의 점수(엄격 4/7, 너그러움 5/7), 이름 없는 작업을 소리로 잇기. 지시대로 새 파일만 더해 `test.bat`에는 넣지 않았다.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

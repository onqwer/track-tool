# 음악을 이해하는 데 필요한 이론, 자료, 학습 방법

조사와 측정: 2026-12-31. 비용이 드는 것은 넣지 않았다. 소리와 받은 자료는 PC에만 두고 저장소에 올리지 않는다.

## 1. 맞고 틀림의 기준

정답은 앱 밖에 있어야 하고, 전문가끼리 갈리는 만큼은 어떤 방법으로도 99%를 확인할 수 없다. 목표 99%는 그대로 두고, 아래 일치율을 점수 옆에 적는다.

| 무엇 | 정답을 정한 사람 | 전문가끼리 일치 | 잰 곳 |
|---|---|---|---|
| 곡 전체의 중심음 | 음악학자 2명이 따로 적음 | 99.0% (95% 범위 97.4~100) | Rock Corpus 195곡, 직접 잼 |
| 중심음, 시간마다 | 같음 | 98.5% (97.4~99.3) | 같음 |
| 화음의 밑음, 시간마다 | 같음 | 95.2% (94.1~96.3) | 같음 |
| 화음의 밑음, 귀로만 | 연주자 4명 | 75.7% (71.9~79.2) | CASD 50곡, 직접 잼([논문](https://pure.uva.nl/ws/files/62264010/Annotator_subjectivity_in_harmony_annotations_of_popular_music.pdf) 값 76%와 같음) |
| 화음의 장·단 | 같음 | 73.4% (68.9~77.3) | 같음 |
| 화음의 7음까지 | 같음 | 59.2% (54.3~64.1) | 같음 |
| 구간마다의 조(클래식 가곡) | 3명 | 둘씩 77.3% (66.1~86.1), 셋 모두 71.2% | Winterreise 24곡, 직접 잼 |
| 노래 음표의 시작 | 2명 | 81.9% | vocadito 고르기 20곡, 14단계에서 잼 |
| 박 | 찾지 못함 | 모름 | |

채점 규칙:

1. 악보나 MIDI로 만든 곡은 그 악보가 정답이다.
2. 실제 곡은 두 사람 이상이 일치한 시간만 채점한다. 갈린 시간은 "애매함"으로 따로 세고, 그 길이를 점수 옆에 적는다.
3. 한 사람만 적은 자료(RWC 화음, Isophonics)의 점수는 "그 사람과 일치한 비율"이라고 적는다.
4. 조는 완전히 같을 때만 맞은 것으로 센다. 딸림조·나란한조에 부분 점수를 주는 MIREX 점수는 참고로만 적는다.

## 2. 배울 이론과 쓸 곳

| 이론 | 볼 곳 | 이용 조건 | 앱에서 쓰는 방식 |
|---|---|---|---|
| 조, 화음, 종지, 전조, 악구와 형식, 재즈·팝 화성, 관현악법, 박자 | [Open Music Theory 2판](https://viva.pressbooks.pub/openmusictheory/) | CC BY-SA 4.0 | 규칙: 종지로 으뜸음 정하기, 흔한 진행, 구간 길이 |
| 음악 신호 분석: 화음, 박, 구간, 악보 맞추기, 악보를 아는 분리 | [FMP 노트북](https://www.audiolabs-erlangen.de/FMP) | 글 CC BY-NC-SA 4.0, 코드(libfmp) MIT | 규칙과 견줄 기본 코드 |
| 악기가 소리를 내는 원리: 줄, 관, 타악기, 울림, 효과 | [Physical Audio Signal Processing](https://ccrma.stanford.edu/~jos/pasp) | 웹에 공개, 이용 조건은 확인 못 함 | 다시 연주해 맞춰 보기의 소리 모델 |
| 귀가 소리를 묶는 원리: 배음, 같이 시작하는 소리 | [청각 장면 분석 총설](https://pmc.ncbi.nlm.nih.gov/articles/PMC2885481) (검색으로 찾음, 아직 읽지 않음) | 읽기 공개 | 규칙: 어느 배음이 어느 악기 것인지 |
| 조 느낌의 원리와 계산 | [Temperley의 조 찾기 논문](https://music.informatics.indiana.edu/courses/I546/pdf/temperley.pdf) | 논문 | 규칙: 조마다 음이 나올 확률 |
| 화음에 의견이 갈리는 까닭 | [Koops 등](https://pure.uva.nl/ws/files/62264010/Annotator_subjectivity_in_harmony_annotations_of_popular_music.pdf) | 논문 | 정답 기준(1절) |
| 박 찾기가 틀리는 까닭 | [SMC 분석](https://arxiv.org/html/2605.12287) | CC BY 4.0 | 느리고 흔들리는 곡, 두 배 빠르기 판정 |

## 3. 자료

쓰임: **배움**은 가르치거나 통계를 내는 데, **고르기**는 방법을 견주는 데, **확인**은 마지막 한 번만.

### 이미 표로 만든 것 (`tests/knowledge/build.py`)

| 자료 | 양 | 조건 | 쓰임 | 얻은 것 |
|---|---|---|---|---|
| [ChoCo 1.0.0](https://zenodo.org/records/7706751) 안의 Billboard | 890곡 | CC BY 4.0 | 배움 | 으뜸음에서 본 화음 비율 |
| ChoCo 안의 Isophonics | 224곡 | CC BY 4.0 | 확인 | 조와 화음(소리는 없음) |
| [Chordonomicon](https://huggingface.co/datasets/Musictheory94/Chordonomicon) | 66만 곡, 264MB (8만 5천 곡을 셈) | CC BY-NC 4.0 | 배움 | 화음이 옮겨 가는 확률 |
| [Harmonix](https://huggingface.co/datasets/Archit00/harmonix-mirror) | 912곡 | 원 저장소 MIT, 사본에는 CC BY 4.0으로 적힘 | 배움 | 박자, 빠르기, 구간 길이(소리는 없음) |
| [Groove MIDI](https://magenta.tensorflow.org/datasets/groove) | 4/4 연주 491개를 셈, 3.3MB | 확인 필요 | 배움 | 드럼 세기와 밀고 당김 |
| MuseScore 3 악기 목록 | 470종 | GPL | 규칙 | 악기마다 낼 수 있는 음과 흔한 음 |

표에서 본 것:

- Billboard와 Isophonics에서 으뜸음 화음이 약 40%, 4도 화음이 17%, 5도 화음이 16%의 시간을 차지한다.
- 후렴의 68%, 절의 72%가 8마디의 배수다. 912곡 가운데 890곡이 4/4다.
- 사람이 친 닫힌 하이햇의 세기 중앙값은 박 머리 83, 그다음 16분 자리 43이다. 스네어의 시작은 격자 앞뒤 약 85ms 폭에 퍼진다(가운데 80%). 격자에 붙이면 연주가 사라진다.
- **화음 비율만으로 중심음을 찾으면 77.7%, 처음과 끝 화음까지 보면 82.6%다(Isophonics 224곡).** 통계만으로는 모자라고, 종지와 베이스, 소리를 함께 봐야 한다.

### 소리와 정답이 짝인 것

| 자료 | 정답 | 크기 | 조건 | 쓰임 |
|---|---|---|---|---|
| [RWC 2.0](https://zenodo.org/records/18656623) 팝 100곡(전체 315곡) + [정답](https://github.com/rwc-music/rwc-annotations) | 사람이 확인한 MIDI, 박, 화음, 멜로디 | 4.07GB(전체 13.4GB) | CC BY-NC 4.0 | 앞 50곡 고르기, 뒤 50곡 확인 |
| [GiantSteps+](https://zenodo.org/records/4153506) 전자음악 600곡 | 조, 확신도(두 사람이 분석) | 0.86GB | CC BY-SA 4.0 | 고르기 |
| [FMAKv2](https://zenodo.org/records/12759100) 5,489곡 | 조와 장·단 | [소리](https://zenodo.org/records/10719860) 39.3GB | CC BY 4.0 | 배움 |
| [Slakh2100](https://zenodo.org/records/4599666) | 악기별 소리와 MIDI(만든 소리) | 104.3GB | CC BY 4.0 | 배움. 직접 가르칠 때까지 미룸 |
| [BabySlakh](https://zenodo.org/records/4603870) 20곡 | 같음, 16kHz | 0.88GB | CC BY 4.0 | 고르기 |
| [Guitar-TECHS](https://zenodo.org/records/14963133) | 전자기타 주법, 화음, 음계 | 4.13GB | CC BY 4.0 | 배움 |
| [IDMT 베이스](https://zenodo.org/records/7188892), [기타](https://zenodo.org/records/7544110), [드럼](https://zenodo.org/records/7544164) | 주법, 음, 타격 | 1.58, 1.33, 0.29GB | CC BY-NC-ND 4.0 | 배움 |
| [ENST-Drums](https://zenodo.org/records/21506051) | 드럼 타격, 마이크별 소리 | 9.6GB | CC BY-NC-ND 4.0 | 배움 |
| [StemGMD](https://zenodo.org/records/7882857) | 드럼 갈래별 소리(만든 소리) | 30GB와 187GB | CC BY 4.0 | 배움 |
| [MAESTRO 3](https://magenta.tensorflow.org/datasets/maestro) | 피아노 소리와 MIDI | 108GB, MIDI만 58MB | CC BY-NC-SA 4.0 | 배움(MIDI는 받음) |
| [EGFxSet](https://zenodo.org/records/7044411) | 전자기타 음과 실제 이펙터 12종 | 5.8GB | CC BY 4.0 | 배움(믹스) |
| [GTSinger](https://huggingface.co/datasets/AaronZ345/GTSinger) | 노래 음표, 발음, 창법 | 34GB | CC BY-NC-SA 4.0 | 배움 |
| [SynTheory](https://huggingface.co/datasets/meganwei/syntheory) | 음정, 화음, 박자를 하나씩 담은 만든 소리 약 10만 개 | 확인 필요 | MIT | 모델이 이론을 아는지 검사 |
| MoisesDB, MDB Drums, vocadito, CSD, GuitarSet, URMP | [SONGS.md](https://github.com/onqwer/track-tool/pull/21) 참고 | | | 14단계의 시험곡. 배움에 쓰지 않음 |

RWC 팝의 나눔: "RWC_P001" 꼴의 이름을 SHA-256으로 바꿔 작은 순서로 늘어놓은 앞 50곡이 고르기, 뒤 50곡이 확인이다. `tests/knowledge/measure.py`는 고르기 50곡만 쓴다. 같은 곡의 화음이 ChoCo 안의 rwc-pop에도 있으니 배움에 섞지 않는다.

## 4. 음악 AI가 배우는 방법

| 방법 | 확인된 효과 | 드는 것 | 새 PC(RTX 2070 SUPER, 8GB) |
|---|---|---|---|
| 많이 듣고 스스로 배우기 | [OMAR-RQ](https://arxiv.org/pdf/2507.03482): 33만 시간, H100 8장으로 약 5일 | 매우 큼 | 처음부터는 못 함. 배운 모델을 받아 씀 |
| 배운 모델에 작은 덧붙임(LoRA)만 가르치기 | [연구](https://arxiv.org/pdf/2411.19371): MusicFM의 조 찾기 .642 → .704(GTZAN), 바꾸는 값은 전체의 0.22% | 정답 있는 소리 수백 곡 | 될 것으로 보임(추측). 전체를 바꾸면 24GB 넘게 든다고 적혀 있음 |
| 만든 곡으로 배우기 | [MuScriptor](https://arxiv.org/html/2607.08168v1): 만든 소리만으로는 음표 시작 F1 26.1 | MIDI와 음색 | 작은 모델이면 될 것으로 보임(추측) |
| 진짜 녹음으로 이어 배우기 | 같은 모델이 52.5, 점수를 보상으로 더 배우면 60.4 | 진짜 녹음 약 1만 1천 시간 | 자료가 모자람 |
| 자기 답으로 더 배우기 | [화음 연구](https://arxiv.org/html/2602.19778v3): 정답 없는 1,000시간을 더해 평균 2.5점 오름 | 정답 없는 음악 | 작은 모델(300만 개 값)이라 될 것으로 보임(추측) |
| 생성 모델이 아는 것 꺼내 쓰기 | [연구](https://arxiv.org/pdf/2410.00872): Jukebox가 음정·화음·박자 문제에서 평균 0.984. 만든 소리에서 잰 값 | 큰 모델 | Jukebox는 크기 때문에 어려울 것으로 보임(추측) |

가장 큰 차이는 진짜 녹음에서 났다. 만든 곡으로 시작하고, 정답 있는 진짜 녹음으로 이어 가르치는 순서가 맞다.

받아 쓸 모델(크기는 Hugging Face에서 확인):

| 모델 | 하는 일 | 크기 | 조건 | 주의 |
|---|---|---|---|---|
| [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) + [MERT-v2-FullSong](https://huggingface.co/m-a-p/MERT-v2-FullSong) | 조, 화음, 박, 멜로디, 구간 | 0.23 + 2.53GB | CC BY-NC 4.0 | 5절 참고 |
| [MusicFM](https://huggingface.co/minzwon/MusicFM) | 덧붙여 가르칠 바탕 | 2.63GB | MIT | |
| [MuQ](https://huggingface.co/OpenMuQ/MuQ-large-msd-iter) | 덧붙여 가르칠 바탕 | 2.67GB | CC BY-NC 4.0 | |
| [OMAR-RQ](https://huggingface.co/mtg-upf/omar-rq-multifeature-25hz-fsq) | 덧붙여 가르칠 바탕 | 2.33GB | CC BY-NC-SA 4.0 | |
| [Beat This!](https://arxiv.org/html/2407.21658v1) | 박과 첫 박 | 약 80MB | MIT로 적힌 사본 있음 | **RWC로 배워** RWC로 재면 점수가 부풀려짐 |
| [MuScriptor](https://huggingface.co/MuScriptor/muscriptor-large) | 악기별 음표 | 0.41~5.47GB | CC BY-NC 4.0, 동의 필요 | |

## 5. 실제 노래로 잰 결과

RWC 팝 고르기 곡 가운데 10곡에서 0.21.0판의 앱과 SheetSage2를 같은 정답으로 견줬다(`tests/knowledge/measure.py`). 정답은 한 벌이라 점수는 "그 정답과 일치한 비율"이다.

| 무엇 | 앱 | SheetSage2 | 차이(95% 범위) | SheetSage2가 나은 곡 |
|---|---|---|---|---|
| 화음의 밑음 | 68.0% | 89.2% | +21.2 (13.7~28.8) | 10곡 모두 |
| 화음의 장·단 | 62.3% | 88.1% | +25.8 (18.4~33.4) | 10곡 모두 |
| 화음의 7음까지 | 39.5% | 76.6% | +37.1 (27.5~47.1) | 10곡 모두 |
| 첫 박 | 67.5% | 80.1% | +12.6 (-1.7~26.6) | 6곡 |
| 박 | 81.8% | 83.9% | +2.1 (-10.7~17.2) | 3곡 |

- **화음은 SheetSage2를 쓴다.** 박과 첫 박은 10곡으로는 가려지지 않는다. 박은 7곡에서 앱이 나았다.
- 99%에는 어느 것도 닿지 못했다. 확인 50곡은 아직 재지 않았다.
- 앱에는 분리하지 않은 소리를 넣었다. 실제 앱은 분리한 소리로 화음을 찾으므로 앱의 실제 점수와 다를 수 있다.
- SheetSage2가 RWC로 배웠는지는 확인하지 못했다. 배웠다면 점수가 부풀려졌을 수 있다.
- 앱만 20곡에서 재면 박 83.7%, 첫 박 68.5%, 화음 밑음 63.2%, 장·단 55.8%, 7음까지 33.6%다.
- 앱의 조 찾기는 GiantSteps+ 전자음악 100곡에서 43.0%만 정확히 맞았다. SheetSage2의 조는 직접 재지 않았다.

앱에는 0.23.0에서 `tracktool/chord_ai.py`로 넣었다. 앱의 화음 이름으로 바꾼 뒤에도 같은 10곡의 점수는 그대로다(밑음 89.3%, 장·단 88.3%, 7음까지 76.7%). 화음의 시각을 앱의 박에 맞추면 88.2 / 87.3 / 75.9%로 조금 떨어져 맞추지 않는다. 앱의 마디 첫 박은 새 화음으로 정해도 거의 같다(67.5 → 67.2%).

소리를 24kHz로 바꾸는 방법도 점수를 바꾼다. RWC_P098에서 torchaudio로 바꾸면 박 97%·화음 밑음 98%, librosa로 바꾸면 83%·94%였다. 모델이 배울 때 쓴 torchaudio를 쓴다.

SheetSage2에 곡 전체를 한 번에 들려주면 중간부터 박의 시각이 밀린다. `tests/knowledge/listen.py`는 40초씩 듣고 30초씩 옮긴다. 이 설정은 아래 한 곡(RWC_P098)으로 골랐고, 이 곡은 위 10곡에도 들어 있다. CPU 4개로 한 곡에 약 3분, 새 PC의 RTX 2070 SUPER로는 18~31초 걸리고 그래픽 메모리는 3.9GB까지 쓴다(전체 사용량). 그래픽카드로 재도 같은 10곡의 점수가 같다.

| 듣는 길이, 뒤를 채운 길이 | 박 | 화음 밑음 |
|---|---|---|
| 곡 전체 | 36.6% | 89.9% |
| 60초, 120초까지 | 85.8% | 94.5% |
| 40초, 채우지 않음 | 78.3% | 93.5% |
| 40초, 120초까지(고름) | 97.1% | 97.7% |
| 40초, 300초까지 | 97.5% | 97.6% |

## 6. 부족한 것

- 실제 노래의 악기별 소리와 음표가 함께 있는 자료: 팝에서는 찾지 못했다. RWC는 음표만, MoisesDB는 악기별 소리만 있다.
- 한국 대중가요에 조, 화음, 음표가 적힌 자료: 이번에는 찾지 못했다.
- 여러 사람이 따로 적은 박: 찾지 못했다.
- 이펙트를 걸기 전과 뒤가 짝인 완성곡 믹스: 악기 하나짜리(EGFxSet)만 찾았다.

앞의 두 가지는 만들어서 채운다. 악보(MIDI)를 악기별로 연주하고, 드럼의 세기와 밀고 당김, 악기 음역 표를 적용하고, 음량·좌우·울림을 무작위로 건다. 정답은 정확하지만 진짜 녹음과의 차이가 크므로(4절), 점수는 언제나 진짜 녹음으로 잰다.

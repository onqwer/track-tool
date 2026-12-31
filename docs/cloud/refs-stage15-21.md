# 15·18·21단계(엔진·믹서·효과) 기능 레퍼런스 (2027-01-01 03:40 KST, 클라우드)

main은 31e4968 그대로다(마지막 품질검사 뒤 코드 바뀜 없음). 합격한 #31·#32·#38은 아직 병합되지 않았다. 그래서 이번에는 features.csv의 15·18·21단계에서 구현 방법에 출처가 없는 기능만 찾았다. **(확인)** = 원문을 읽음, **(기억)** = 다시 확인 못 함.

| 기능 | 이름 | 라이선스·조건 | 쓸 점 |
|---|---|---|---|
| A01 실시간 엔진 (csv: Tracktion Engine) | Tracktion Engine | 무료·GPL 사용자와 유료 사용자가 따로 있음, JUCE 라이선스는 따로 (확인, 2023 공지). 개인·비배포면 GPL 쪽으로 충분(기억) | csv 계획과 맞음. 배포할 때만 GPL 조건(소스 공개)을 다시 봄 |
| G05·G17·G20·G23 빈티지 EQ·특수 리버브·회전 스피커·새츄레이션 | **Airwindows Consolidated** | 무료·공개 소스, 400~500개 알고리즘, Windows VST3 (확인). 코드 라이선스는 MIT(기억, 기사에는 이름 없음) | PR #22(Pedalboard VST3)가 들어가면 플러그인 하나로 여러 칸을 채움. 직접 만들기 전에 이것부터 견줌 |
| G40 잡음 줄이기 | **noisereduce** | MIT(BSD로도 표기), `pip install noisereduce` (확인) | 스펙트럼 게이팅. 고정 잡음(stationary)과 바뀌는 잡음 둘. PyTorch로 그래픽카드 사용 가능 (확인). 음악에는 잡음 구간을 따로 주는 고정 방식이 안전 |
| G40 클릭 없애기 | IPOL 2015 AR 디클릭 | GPL-3.0-or-later, 코드 내려받기 (확인) | 손상된 샘플을 자동으로 찾고 자기회귀 모형으로 메움 (확인). 레코드판 같은 원본 곡의 클릭용 |
| G40 험 없애기 | 50/60Hz와 배음 노치 빗살 필터 | 소스 필요 없음 | scipy 노치 필터 몇 개. 험 주파수는 스펙트럼에서 찾음 |
| G16 컨볼루션 리버브 | Pedalboard `Convolution` | GPLv3 (G2에서 확인) | 내 응답 파일로 바로 됨 |
| G42 디더 | 직접(삼각 분포 디더 + 잡음 모양) | 소스 필요 없음 | Airwindows에도 디더 플러그인이 여럿 있음(기억) |

## 제안 (PR 없음)
- 21단계는 PR #22가 들어간 뒤 "Pedalboard 내장 효과 + Airwindows Consolidated"로 42개 기능 가운데 몇 칸이 채워지는지 먼저 세는 것이 가장 싸다. 손으로 만드는 것은 남는 칸만.
- G40은 분리 뒤 새어 든 잡음에도 쓸 수 있지만, E4·M10처럼 진짜 소리를 깎을 수 있으니 정답 트랙이 있는 자료로 SDR을 재고 넣는다.

## 출처 (이번에 읽음)
- https://forum.juce.com/t/announcement-tracktion-engine-licensing-update/56897
- https://synthanatomy.com/2026/03/airwindows-consolidated.html
- https://pypi.org/project/noisereduce
- https://www.ipol.im/pub/art/2015/64/

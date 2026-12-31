# 16·19·20·27단계 빈 칸 레퍼런스 (2027-01-01 06:40 KST, 클라우드)

이 네 단계의 기능은 대부분 앱 안에서 만드는 일(트랙·구간 상태, 화면, 단축키, 녹음 흐름)이라 바깥 소스가 필요 없다. 바깥 규격이나 공개 코드가 실제로 쓰일 칸만 찾았다. **(확인)** = 원문을 읽음, **(기억)** = 다시 확인 못 함.

| 기능 | 이름 | 라이선스 | 확인한 내용 | 쓸 점 |
|---|---|---|---|---|
| F02 CLAP 플러그인 | CLAP 규격 (free-audio/clap) | MIT (확인) | 고정된 ABI, CLAP 1.x용 플러그인은 다른 1.y 호스트에서도 열림 (확인) | 엔진에 붙일 때 규격 파일만 넣으면 됨. Pedalboard가 CLAP을 여는지는 확인 못 함 |
| F10 ARA 2 | **Celemony ARA SDK** | Apache-2.0 (확인) | ARA 2.0 전체(화음 트랙, 복사·붙이기, 컴핑) 무료, GPLv3 프로젝트에도 넣을 수 있음 (확인) | 멜로다인 같은 편집기를 구간에 붙이는 길. 호스트 쪽 구현은 엔진(JUCE·Tracktion) 몫 |
| F20 MIDI 2.0 | **Windows MIDI Services** | "관대한 공개 라이선스"라고만 씀, 이름 없음 (확인). MIT(기억) | 여러 앱이 한 장치를 함께 씀, MIDI 2.0, 시각 붙은 송수신, 앱끼리 가상 MIDI. Windows 11 25H2부터 들어 있음. SDK는 WinRT, 파이썬 바인딩 언급 없음 (확인) | 사용자의 새 PC가 Windows 11이면 따로 깔 것 없이 씀. 파이썬에서는 WinRT를 부르는 다리가 필요 |
| D19 멀리 있는 사람과 녹음 | **SonoBus** | GPLv3 (확인) | 서로 직접 잇는 저지연 소리 주고받기, 무손실(PCM)부터 Opus까지 사람마다 품질, 모두의 소리 녹음, Windows·맥 VST 플러그인 있음. 암호화 없음 (확인) | 만들지 말고 SonoBus 플러그인을 F01(VST3)로 걸면 됨 |
| D16 튜너 | pYIN (librosa) | ISC (기억) | — | 앱이 쓰는 librosa에 있음 |
| F13 컨트롤 서피스 OSC | python-osc | Unlicense (기억) | — | OSC 받기·보내기 |

## 소스가 필요 없는 칸 (요약)
- 16단계(B02~B42): 구간·트랙 상태와 화면. B18·B40 페이드, B28 0점 붙기, B33 조용한 곳 자르기는 수십 줄 계산(앞서 Strip Silence 네 값은 refs-logic-gaps에 적음).
- 19단계(D01~D22): 녹음은 엔진(A01)이 생긴 뒤의 일. D09·D21 미리 녹음은 늘 도는 원형 버퍼.
- 27단계(N01~N32): 색인·설정·화면. N05 기본 소리 묶음은 refs-logic-gaps-2의 CC0·CC-BY 드럼·베이스 목록을 씀.

## 출처 (이번에 읽음)
- https://awesome.ecosyste.ms/projects/github.com%2Ffree-audio%2Fclap
- https://www.synthtopia.com/content/2021/05/13/celemony-releases-ara-sdk-under-open-source-license/
- https://microsoft.github.io/MIDI
- https://github.com/essej/sonobus

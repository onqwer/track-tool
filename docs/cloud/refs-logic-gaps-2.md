# Logic Pro 기준 아직 안 본 메뉴: 외부 레퍼런스 2 (2026-12-31 23:45 KST, 클라우드)

G2(악기 소리·효과·마스터링·음정)에서 "다음 조사 거리"로 남긴 것과 LOGIC_PARITY.md의 "나중" 항목만 봤다. 아무것도 받지 않았다. **(확인)** = 원문을 읽음, **(기억)** = 다시 확인 못 함.

## 1. 드럼·베이스·기타 샘플 악기 (Logic의 Drum Kit Designer, Studio Bass 자리)
PR #22(Pedalboard VST3)가 들어가면 sfizz(BSD, 기억)나 Sforzando(무료, 기억) 같은 SFZ 재생기로 아래를 바로 쓸 수 있다.

| 종류 | 이름 | 라이선스 | 크기 | 비고 |
|---|---|---|---|---|
| 드럼 | **Naked Drums** | CC-BY-4.0 | 1.3GB | 세기 층 5, 번갈아 치기 10, 마이크 여러 자리 (확인) — 드럼 바꾸기(Drum Replacer)와 12단계 드럼 소리 1순위 |
| 드럼 | Muldjord Kit (DrumGizmo) | CC-BY-4.0 | 347MB | (확인) |
| 드럼 | SM Drums | Public Domain | 2.2GB+ | (확인) |
| 드럼 | Big Rusty / Swirly / Unruly Drums | CC0 | 1.6~2.3GB | (확인) |
| 드럼·타악기·건반 | VCSL (Versilian) | CC0 | 약 5GB, 4,000개 넘는 샘플 | SFZ. 베이스·기타는 없음 (확인) |
| 베이스 | **Black And Blue Basses** | CC0 | 961MB | 5현 베이스 둘 (확인) |
| 베이스 | Fashionbass / Pastabass / Growlybass / Swagbass (Karoryfer) | CC0 | 138~302MB | (확인) |
| 베이스 | Rickenbacker 4001 | CC-BY-NC-SA-3.0 | 508MB | 핑거·뮤트·슬랩 (확인). 개인용이라 후보 |
| 기타·베이스 | Standard Guitar V2 / Standard Bass / METAL-GTX (Unreal Instruments) | 조건 표기 못 찾음 | 200~300MB | FLAC+SFZ (확인). 받기 전에 조건 확인 필요 |
- 견줄 법: 분리한 원곡 트랙과 같은 음표로 만든 소리의 음색 거리(C6 톤맞춤에서 쓰던 값)를 SoundFont(지금)와 견준다. 오디오 판정은 PC.

## 2. 앰프·디스토션 (Logic의 Amp Designer, Pedalboard 자리)
| 이름 | 라이선스 | 무엇 |
|---|---|---|
| **NeuralAmpModelerPlugin** (sdatkinson) | MIT, VST3, Windows 10 64비트 (확인) | 실제 앰프를 학습한 모델(.nam)을 불러 연주. Pedalboard로 VST3을 부르면 바로 씀 |
| TONE3000 플러그인 (2026) | 공개 소스(라이선스 이름 못 찾음), 무료 (확인) | NAM A2 캡처 수십만 개를 고름. 오프라인 사용 여부는 확인 못 함 |
| AIDA-X | GPL (기억) | NAM과 비슷한 모델 재생기 |
- 쓸 점: 기타 트랙을 "깨끗한 소리 + 앰프"로 다시 만들 때, 원곡 기타와의 음색 거리가 가장 가까운 캡처를 고르는 방식이 가능(캡처 고르기를 자동으로).

## 3. 나머지 "나중" 항목 (따로 소스가 거의 필요 없음)
| 기능 | Logic Pro | 가져올 것 |
|---|---|---|
| 센드·버스·Aux | 트랙마다 보내는 양, 공용 효과 | Pedalboard의 Mix/Chain(GPLv3, 기억)으로 공용 리버브 버스 하나부터. LOGIC_PARITY 계획과 같음 |
| 메트로놈·카운트인 | 박마다 클릭, 첫 박 강조 | score["beats"]·bar로 클릭 소리를 섞어 재생(소스 필요 없음) |
| 대안 저장(Project Alternatives) | 이름 붙인 저장본 | session.json 이름 붙여 복사(계획과 같음) |
| 화면 건반(Musical Typing) | 키보드 A~K 줄이 흰 건반, W·E·T·Y·U가 검은 건반, Z·X 옥타브 (기억) | 같은 배치를 브라우저에서. 소리는 play.Font |
| 스택·숨기기 | 폴더 스택·합주 스택 | 트랙 16개 안이라 계속 나중 |

## 출처 (이번에 읽음)
- https://sfzinstruments.github.io/drums
- https://sfzinstruments.github.io/basses
- https://versilian-studios.com/vcsl/
- https://www.kvraudio.com/forum/viewtopic.php?p=7264812
- https://awesome.ecosyste.ms/projects/github.com%2Fsdatkinson%2FNeuralAmpModelerPlugin
- https://www.musicradar.com/guitars/tone3000-has-launched-a-free-open-source-plugin-that-puts-hundreds-of-thousands-of-nam-a2-device-captures-at-your-fingertips

Before: 드럼이 작은 곡(MDB 앞 12곡의 2번, 재즈)은 `choose_stems`가 드럼 트랙을 만들지 않아 앱이 타점을 하나도 내지 못했다. 그 한 곡 때문에 앱의 전체 F1이 86.3이 아니라 84.7이다.

After: 드럼 원자료가 목록에 들 만큼 있고(원곡의 0.2%, `MIN_LISTED`) 타점 모델(ADTOF)이 곡의 5% 이상(`MIN_ACTIVE`, 0.1초 칸)에서 친 때를 찾으면 드럼 트랙을 따로 둔다. 새어 든 소리만 있는 곡에서는 타점이 거의 나오지 않아 두지 않는다.

이 규칙은 먼저 타점 없이 고른 뒤 드럼이 빠졌을 때만 ADTOF를 한 번 돌린다. ADTOF를 쓰지 못하면 베이스와 같은 규칙(들리는 시간 5%, 에너지 1%)을 쓴다. 트랙 수 한도는 그대로 두고, 넘치면 베이스·드럼이 아닌 마지막 트랙을 뺀다. '나머지' = 원곡 − 고른 트랙이라 합은 그대로 원곡이다.

## How
- `tracktool/plan.py` `choose_stems`: `hits`(타점이 든 칸의 비율), `drums_rule`(재기용으로 끄기) 인자. 드럼 규칙, 베이스 규칙은 같은 `add()`로 한도를 지킨다.
- `tracktool/separate.py`: `drum_hit_share()`와, 드럼이 빠졌을 때 한 번 다시 고르는 4줄.
- 새 `tests/why_stems.py`: 곡마다 드럼의 몫·들리는 시간·타점 비율·걸린 조건(목록/시간/에너지/겹침/한도)·예전과 새 판단을 찍는다. `python tests/why_stems.py output [--no-adtof] [--tsv]`. 작업 폴더의 stems/raw를 읽기만 한다.
- 새 `tests/test_quiet_drums.py` 7개(test.bat에 넣음).

## 재야 할 것 (서버PC)
- MDB 앞 12곡을 `why_stems.py`로: 2번 곡이 어느 조건에 걸렸는지, 타점 비율이 얼마인지.
- MUSDB 짝수 25곡 분리 점수, 드럼이 없는 곡에서 드럼 트랙이 생기는지.
- 여기서 ADTOF는 크기를 맞추지 않는다. 앱이 그 트랙에 돌릴 ADTOF와 같은 크기로 재므로, 너무 작아 ADTOF가 못 듣는 드럼은 두어도 타점이 나오지 않는다(합성 소리로 본 것: 최고점 −20dBFS쯤의 짧은 잡음 타격은 0.8%만 잡힘, 키우면 43%). 근거는 아니고 참고만.

## 기존 시험에서 바뀐 트랙 목록
`choose_stems`에 들어간 모든 입력을 main과 견줬다(test.bat 목록 + test_auto_fetch). 바뀐 곳은 한 곳이다.
- `test_auto_fetch`의 `Loose` 모델(베이스 절반이 드럼에 새는 가짜 모델): main은 드럼이 베이스와 겹친다고 빼고 킥을 따로 둔다(`bass, kick, vocals`). 이제는 드럼을 두고 킥은 드럼에 합친다(`bass, drums, vocals`). 그 시험의 확인(새는 양)은 그대로 통과한다.

## 시험
- test.bat 41개 가운데 37개 통과(test_auto_fetch는 yt-dlp를 깔고 다시 돌려 통과). 남은 4개(test_app의 잠금 시험 2개와 test_track_limits, test_pack, test_attack, test_open_ready)는 main에서도 똑같이 실패하는 클라우드 환경 탓이다(basic_pitch 없음, root라 잠금 시험 안 됨).

🤖 Generated with [Claude Code](https://claude.com/claude-code)

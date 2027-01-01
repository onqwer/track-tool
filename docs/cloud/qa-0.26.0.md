# 0.26.0 점검 (main 27f1cd1, 2027-01-01)

## 결과
- test.bat 38개 중 33개 통과. 실패 5개는 모두 이 클라우드 환경 탓:
  - test_auto_fetch(yt_dlp 없음), test_pack·test_attack(basic_pitch 없음), test_open_ready(basic_pitch 없음, 0.25.0에서도 같음)
  - test_app 3개: test_note_undo·test_replan_locked(root로 돌아 잠금 시험이 안 됨, 전과 같음),
    test_track_limits(새로 보임. basic_pitch가 없어 `_notes_first`가 "음표 없이 파형만" 경고를 더 띄워 `len(warned)==1`이 깨짐. PC처럼 음표 찾기가 깔린 곳에선 통과할 것. 시험을 경고 문구로 거르면 환경과 무관해짐)
- 0.25.0에서 낸 [P2](노트 만드는 동안 작업 지우기)는 고쳐짐: `_notes_first`가 `_busy`로 감쌈, 재현 스크립트가 이제 지우지 못함(deleted False).
- 새 기능 시험(test_beats, test_sheet_beats, test_lines, test_notation)은 통과.

## 찾은 것
1. [P3] `renew_beats`가 실패하면 열 때마다 다시 돈다. `_make_notes`의 노트가 이미 있는 경로에서 매번 부르고,
   Beat This!가 없거나(install_extra 전), 결과가 박 4개 미만·첫 박 없음이면 False만 내고 아무것도 적지 않는다.
   그때마다 모든 트랙을 읽고 섞고 리샘플해 박을 찾는다(여기서 4분 곡 트랙 3개로 첫 회 8.1초, 다음 1.4초; PC에선 모델을 GPU에 올리는 시간이 더해짐).
   제안: 시도한 것을 노트에 적어(예: "beats_tried": 모델 판) 같은 판으로는 다시 하지 않기.
2. [문서] THIRD_PARTY.md에 Beat This!(코드 beat-this 1.1.0, MIT, CPJKU)와 가중치(safe-models/beat-this-final0)가 없다. 다른 모델처럼 적어 둘 것.
   가중치 저장소의 출처·라이선스는 여기서 huggingface.co에 닿지 않아 확인 못 함(원본은 CPJKU 배포본, 거울 저장소인지 PC에서 확인 권장).
3. [작음] 선율별로 나누기(`_cut_lines`)가 드럼 트랙도 받는다. 노트를 넘기지 않아(`is_drum`) basic_pitch로 음높이를 다시 듣는데, 드럼에선 뜻이 없음. 드럼이면 막거나 '비슷한 소리끼리'로 안내 제안.
4. 확인만 함(문제 없음): renew는 사람이 고친 박("found")을 건드리지 않음, 화음은 초 단위라 박을 바꿔도 어긋나지 않음, `split_track`은 `_save`에서 stems를 제자리에서 고침.

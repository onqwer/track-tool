# 0.23.0 품질검사 (main 931da4d, 2026-12-31 22:30 KST)

## 결함 1건
1. **노트 만들기가 짧은 곡에서 멈춘다** (`score.build_score`, cc23838부터).
   - 0.23.0 전에는 화음을 `len(beats) >= 3`일 때만 찾았다. 이제는 SheetSage2가 박 수와 상관없이 화음을 찾고, 그 뒤 `bar_offset(chords, beats)`를 부른다.
   - 박이 3개보다 적으면(곡이 3초 이하라 박 찾기를 건너뛸 때, 또는 박 찾기가 박을 거의 못 찾을 때) `beats`가 빈 목록이라 `np.abs(beats - c["start"]).argmin()`이 `ValueError: attempt to get argmin of an empty sequence`로 멈춘다. 확인: `bar_offset([{"start": .1}, {"start": .9}], [])`이 이 오류를 낸다.
   - 1~3초 곡: `chord_ai.find`는 1초 넘으면 모델을 돌리므로 화음이 나오고, 바로 이 자리에서 멈춘다.
   - 고치는 방법(제안): `offset = bar_offset(chords, beats) if chords and len(beats) >= 3 else 0`, 또는 `bar_offset` 안에서 `beats`가 비면 0을 돌려준다. 시험은 SheetSage2를 흉내 낸 가짜 `chord_ai.find`(화음 하나를 돌려줌)와 2초 곡으로 `build_score`가 끝나는지 보면 된다.
   - 로컬 지시대로 새 PR은 만들지 않았다.

## 낮은 위험
- `chord_ai.parse`: `KINDS`에 없는 이름(예: `7#9`처럼 괄호 없이 덧붙은 음)은 None이 되어 그 화음이 빠지고 그 자리가 비어 보인다. 멈추지는 않는다.

## 확인한 것
- `app.py` 오선 악보 두 곳 `grid="auto"`, `SHEET_VERSION` 2: PR #26 판정 권고대로 들어갔다.
- `chord_ai.listen`의 창 이어 붙이기(40초 창, 30초씩, 가장자리 5초 버림): 쓰는 구간이 빈틈·겹침 없이 이어진다.

## 시험 (리눅스, 그래픽카드 없음)
main과 대기 PR 8개(#22, #27, #28, #29, #31, #32, #33, #34)를 한 판에 합쳐 test.bat의 시험을 모두 돌렸다.
- 통과: test_pipeline, test_ai_insight, test_extras, test_generate, test_chat, test_samples, test_arrange, test_beats, test_effects, test_flex, test_sounds, test_qa_0150, test_sections, test_loops, test_choose, test_qa_0180, test_qa_0220, test_qa_0221, test_pb, test_tidy, test_notation, test_staff, test_staff_range, test_recur, test_prior, test_chord_ai, test_parity_board. test.bat 밖의 test_key, test_harmony, test_meter도 통과.
- 이 환경 탓으로 못 돌림: test_auto_fetch(yt-dlp 없음), test_pack·test_attack(basic_pitch 없음), test_app 2개(test_note_undo, test_replan_locked, root로 돌아서. 예전부터 같음).

## 대기 PR을 합칠 때
- 자동으로 합쳐지는 것: #22, #27, #28(#27 다음), #31.
- 충돌: `THIRD_PARTY.md`(#29, #33, #34가 #27과 같은 자리에 단락을 더함), `test.bat` 둘째 목록(#32, #33, #34가 이름 하나씩). 둘 다 양쪽을 모두 남기면 된다.
- 다 합친 `test.bat` 둘째 목록: `... test_qa_0220 test_qa_0221 test_pb test_tidy test_notation test_staff test_staff_range test_recur test_prior test_attack test_chord_ai test_parity_board`
- 다 합친 `THIRD_PARTY.md`의 "재는 데만 쓰는 것"은 When in Rome, Groove MIDI, POP909, music21·pretty_midi·scikit-learn 네 줄로 합칠 수 있다(같은 자료가 여러 번 나오지 않게).

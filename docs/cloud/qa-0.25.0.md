# 0.25.0 점검 (main 596ece7, 2027-01-01 11:29 KST, 클라우드)

범위: 0.24.0 뒤 바뀐 것(PR 55) — 음표를 누르면 소리(do_hear, score.js), 노트까지 만든 뒤에 열기(_notes_first), 저장된 작업 지우기(do_delete_jobs).

## 찾은 결함

### [P2] 노트를 만드는 동안 그 작업을 지울 수 있다
- `_busy(out)`는 트랙을 나누거나 저장하는 동안만 작업 이름을 `_making`에 둔다. 그 뒤 `_notes_first`가 노트를 만드는 동안에는 빠져 있다. `do_reopen`은 아예 `_busy`를 쓰지 않는다.
- `_make_notes`는 `_note_lock`을 잡지 않는다(0.22.0 점검의 P2와 같은 뿌리). 그래서 `_delete_job`의 잠금 확인도 통과한다.
- 재현(`/tmp/qa025.py` 방식): `do_load`에서 `do_score`가 도는 동안 같은 작업을 `_delete_job`으로 지웠다. 그 사이 `_making`에 없음(False), '지울 작업' 목록에 있음(True), 지우기 성공(True), 폴더가 사라짐.
- 결과: 다른 기기(폰)에서, 또는 같은 화면의 '저장된 작업 지우기'에서 지우면 노트 만들기가 사라진 폴더에 쓰다가 오류가 난다. `_notes_first`는 `gr.Error`만 잡으므로 OSError가 그대로 올라간다. 노트 파일만 든 반쪽 폴더가 남을 수도 있다.
- 고치는 길(한 줄): `_notes_first` 안에서 `with _busy(state["dir"]):`로 `do_score`를 감싼다. 그러면 나누기·불러오기·다시 열기·대화 모두 노트를 다 만들 때까지 지우지 못한다.

## 본 것(문제 없음)
- `_wav_data`: WAVE_FORMAT_EXTENSIBLE의 SubFormat 자리(24바이트), 짝수 맞춤, 길이가 0xFFFFFFFF인 data도 파일 크기로 자른다. 트랙 파일은 모두 `save_audio(..., "float")`라 32비트 float다.
- 지우기: 이름은 `recent_jobs(None)`에 있는 것만 받는다(경로 밖으로 나가지 않음). `_trash` 폴더는 stems가 없어 목록에 뜨지 않는다. 윈도우에서 열린 파일이 있으면 `os.replace`가 통째로 실패해 반쪽이 남지 않는다.
- score.js: 옮길 트랙 select를 `.tt-act select`로 바꾼 것이 새 `data-hear` select와 섞이지 않는다. 다른 곳에 옛 선택자가 남지 않았다. `mobile.py`의 `.tt-pick select { flex: 1 }`이 새 select에도 먹지만 보기만 다르다.
- 시험: main 0.25.0과 합친 PR 54 판에서 test_hear·test_delete와 test.bat 목록이 통과했다. test_open_ready는 이 클라우드에 basic_pitch가 없어 실패한다(환경, main에서도 같음).

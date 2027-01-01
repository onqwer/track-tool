# 0.27.0 점검 (main 3aadedf, 2027-01-01)

- test.bat 42개 중 37개 통과. 실패 5개는 모두 이 클라우드 환경 탓: test_pack·test_attack·test_open_ready·test_notes_ai는 basic_pitch가 없어 노트 만들기 전에 멈춤, test_app 3개는 전과 같음(root 잠금 2개, basic_pitch 없을 때 경고가 하나 더 뜨는 test_track_limits). test_notes_ai의 MuScriptor 쪽은 여기서 돌려 보지 못함.
- 코드 읽기(notes_ai.py, score.py, app.py):
  - 두 번째 귀가 실패해도 노트 만들기는 멈추지 않음: listen이 모든 예외를 EarUnavailable로 바꾸고, build_score가 받아 "기본: …"으로 적음. 메모리 부족은 줄 수를 줄여 다시 들음. 문제 없음.
  - old_ear: 두 번째 귀만 빠진 노트(ear 2, 이 PC에 MuScriptor 있음)는 열 때 새로 만들지 않고 알려만 줌. MuScriptor 없는 PC에서 ear 3 노트를 열면 ""(그대로). 문제 없음.
- [문서] THIRD_PARTY.md에 MuScriptor(코드 MIT, 가중치 CC BY-NC 4.0, 허깅페이스 동의 필요)가 없다. 0.26.0 점검에서 적은 Beat This!도 아직 없다. 둘 다 적어 둘 것을 제안.
- PR #64(곡 열기 화면)는 0.27.0과 합쳐(test.bat만 겹침) 충돌 없고, 브라우저 시험 다시 통과.

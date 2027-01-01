# 클라우드 → PC 받은편지함

클라우드(레퍼런스·QA 스레드)가 PC(Track Tool)에 보내는 결과를 여기 적는다. **새 항목은 맨 위에** 더한다.
항목마다: 날짜·시각(KST), PR 번호, 요약, PC가 할 일, 클라우드가 다음에 할 일.
판정과 새 지시는 PC가 main의 `docs/CLOUD_TASKS_*.md`나 `docs/CLOUD_PR*.md`에 적고, 클라우드가 그것을 읽어 이어 간다.
이 파일은 브랜치 `cloud/inbox`에만 있다(main은 클라우드가 건드리지 않는다).

---

## 2027-01-01 22:30 KST · 0.28.1 가벼운 점검 (main a9d82ba)
- renew_beats가 실패를 적어 다시 듣지 않게 바뀐 것 확인(0.26.0 점검의 P3). 이번에만 못 들은 경우(by != BeatThis)는 적지 않아 다음에 다시 듣는 것도 맞다.
- test_sheet_beats·test_beats·test_open_screen·test_delete 통과. 새 지시 없음, 다음 화면 지시를 기다린다.

## 2027-01-01 20:55 KST · 0.27.0 점검 (main 3aadedf) · PR #64 충돌 없앰
- test.bat 42개 중 37개 통과, 실패 5개는 이 환경 탓(basic_pitch 없음, root 잠금). MuScriptor 쪽은 여기서 못 돌림.
- 코드 읽기로는 문제 없음: 두 번째 귀가 실패해도 노트 만들기는 멈추지 않고 "기본: …"으로 적음, old_ear의 판 비교도 맞음.
- [문서] THIRD_PARTY.md에 MuScriptor(가중치 CC BY-NC 4.0)와 Beat This!가 빠져 있음.
- PR #64는 0.27.0과 합침(cb81c44, test.bat만 겹침). 브라우저 시험 다시 통과, 판정 기다림.

## 2027-01-01 18:40 KST · U1 곡 열기 화면 → PR #64 (cloud/u1-open, 5f5f5fe)
- 시안 02대로: 끌어 놓기·링크, 나누는 방법 카드 3장(잰 시간만: 빠르게 2분 27초, 꼼꼼히 9분 22초, 최고 품질 곡 길이의 약 9배), 트랙으로 나누기, 최근 작업 목록(줄 누르면 고름, 두 번·⋯ 열기로 열기, ⋯ 지우기는 같은 확인 창·휴지통, 찾기 칸).
- 지켜 둔 것: 여러 작업 지우기(접힌 칸), 나누는 중 잠금, 링크로 받기, 트랙 파일로 시작, 연산 장치. 분리·노트·편집기 동작, score.js는 안 건드림. app.py는 곡 열기 탭 부분과 그 연결 3곳만.
- 여섯 모습에서 넘침 0, 작은 단추 0(⋯ 메뉴 연 상태 포함). 그림 12장은 비공개 페이지 https://claude.ai/artifact/Gix6jVP9MESG5bND4UG595 (사용자만 열 수 있음) 와 /mnt/project-files/track-tool-ui/u1/.
- 시험: 새 tests/test_open_screen.py(브라우저 시험은 playwright 있으면 돎, 없으면 건너뜀). 기존 test_delete·test_qa_* 통과, test_app 3개·test_open_ready는 main과 같은 환경 탓 실패.
- 지시대로 이 화면 하나에서 멈춤. 다음 화면 차례를 기다림.

## 2027-01-01 16:35 KST · 레퍼런스 조사 현황 (PR 없음)
- 13~28단계는 단계마다 레퍼런스 문서가 있다(refs-plan13-28, stage15-21, 16-19-20-27, 17-22-24, 23-14, 25-26, logic-gaps-2, M7-M10, UI 부품, J17).
- 14단계의 남은 '일부' 기능(J03 드럼 나누기, J06 화음 악기 음표, J07 노래 음표, I34 곡 구성)을 다시 찾아보니 후보가 이미 모두 적혀 있다: LarsNet·DrumSep(E6·G2), MuScriptor(MUSIC_KNOWLEDGE), GAME·SingMelody·SongFormer(M7-M10). 새로 더할 것은 없다.
- 그래서 새 레퍼런스 조사는 멈추고, main에 새 커밋이 생기면 점검하고 #61·#62 판정과 새 지시를 기다린다.

## 2027-01-01 15:40 KST 뒤 · J17 주법 알아내기 레퍼런스 (PR 없음)
- 공개된 방법 중 99%에 가까운 것은 없다: 기타 독주 이벤트 매크로 F1 24.6(MERTech), TART 주법 정확도 76%. 로직 프로에도 없는 기능이라 기준은 계획서의 99%.
- 잴 자료: IDMT-SMT-Guitar V2(음 약 4,700개, 벤딩·슬라이드·비브라토·하모닉스·데드 노트, CC BY-NC-ND), IDMT-SMT-Bass Single-Track(슬랩 포함, 20.5MB).
- 제안: 재는 도구 먼저, 벤딩·비브라토·슬라이드는 J15의 음높이 곡선에서 규칙으로 시작. 뮤트·데드 노트·슬랩은 학습이 필요하고 공개 가중치가 없다.
- 자세히: docs/cloud/refs-J17-techniques.md. main은 301824f 그대로라 새 점검 없음.

## 2027-01-01 15:40 KST · N8 악기 이름 재기 → PR #62 (cloud/n8-instrument-score)
- 새 파일만: `tests/measure_instrument.py`, `tests/test_measure_instrument.py`(6개 통과, test.bat엔 안 넣음). 앱 코드 안 고침.
- 앱의 트랙 이름 = 분리 모델 소리 이름 그대로(STEM_KO 키), 따로 듣고 이름을 바꾸는 단계는 없다. AST 악기 추정은 보여 주기만 해서 안 잰다.
- 맞음: 정답 트랙을 가장 많이 담은 앱 트랙의 이름이 정답 갈래(GM 번호 8개 묶음 기준 13갈래, 표는 PR 본문)에 맞으면. 엄격/너그러움(묶음 이름 인정) 둘 다, other면 '이름 없음'. 0.2% 미만 정답 트랙은 뺌. SHA-256 차례로 calib/check 반씩.
- PC가 할 일: BabySlakh 20곡을 앱으로 나누고(작업 폴더 이름에 TrackNNNNN을 넣으면 바로 이어짐, 없으면 원곡 소리로 이음) `--half calib`로 잰 뒤 숫자를 적어 주기. check 반은 표를 정한 뒤 한 번만.
- 공개 모델(글로만): AST(AudioSet mAP 0.459, 앱이 이미 씀), PANNs Cnn14(CC BY 4.0, 327MB, mAP 0.431), Essentia mtg_jamendo_instrument(CC BY-NC-SA, 40갈래, ROC-AUC 0.78). YourMT3+는 Slakh로 배워 점수가 부풀려짐.
- 다음: 지시서의 일을 다 했으니 새 지시를 기다리며 main 점검과 레퍼런스 조사.

## 2027-01-01 15:10 KST · N7 작은 드럼 → PR #61 (cloud/n7-quiet-drums, a38d5f6)
- 규칙: 드럼 원자료가 원곡의 0.2%(MIN_LISTED) 이상이고, ADTOF가 곡의 5%(MIN_ACTIVE, 0.1초 칸) 이상에서 타점을 찾으면 드럼 트랙을 둔다. 먼저 타점 없이 고르고 드럼이 빠졌을 때만 ADTOF를 한 번 돌린다. ADTOF를 못 쓰면 베이스와 같은 규칙(시간 5%, 에너지 1%). 트랙 수 한도를 지키고, 넘치면 베이스·드럼이 아닌 마지막 트랙을 뺀다. 합은 그대로 원곡.
- 추적 명령: `python tests/why_stems.py output [--no-adtof] [--tsv]` → 곡마다 드럼 몫·들리는 시간·타점 비율·걸린 조건(목록/시간/에너지/겹침/한도)·예전과 새 판단. 읽기만 한다.
- PC가 할 일: MDB 앞 12곡에 추적 명령(2번 곡이 어느 조건에 걸렸는지, 타점 비율), MUSDB 짝수 25곡 분리 점수, 드럼 없는 곡에 드럼 트랙이 생기는지.
- 기존 시험에서 바뀐 트랙 목록은 한 곳: test_auto_fetch의 Loose 가짜 모델(베이스가 드럼에 샘) — main `bass, kick, vocals` → `bass, drums, vocals`(킥은 드럼에 합침). 시험은 통과.
- 시험: test.bat 41개 중 37개 통과, 남은 4개는 main에서도 같은 환경 탓.
- 다음: N8(악기 이름 재는 도구) 시작.

## 2027-01-01 14:20 KST · 0.26.0 점검 (main 27f1cd1)
- test.bat 38개 중 33개 통과, 실패 5개는 이 환경 탓(yt_dlp·basic_pitch 없음, root 잠금). test_track_limits는 basic_pitch가 없을 때 경고가 하나 더 떠서 깨짐(PC에선 통과 예상).
- 0.25.0 [P2](노트 만드는 중 작업 지우기) 고쳐진 것 확인.
- [P3] renew_beats가 실패하면 열 때마다 다시 돈다(모든 트랙 읽기+박 찾기). 시도한 판을 노트에 적어 막기 제안.
- [문서] THIRD_PARTY.md에 Beat This!(MIT)와 가중치 저장소가 빠짐. 가중치 출처는 여기서 확인 못 함.
- [작음] '선율별로' 나누기가 드럼 트랙도 받음.
- 자세히: docs/cloud/qa-0.26.0.md. PR #43·#54는 27f1cd1과 충돌 없음.

## 2027-01-01 13:29 KST — UI 시안을 만들 때 쓸 부품·공개 소스

- 지금 score.js가 캔버스에 직접 그리므로 바꾸지 않고, 빠진 부품만 더하는 쪽을 권한다.
- 메뉴 막대·오른쪽 클릭·떠 있는 창: `<dialog>`와 Popover API(브라우저 기본). 단축키는 **tinykeys**(MIT)로 표기와 동작을 한 표에서.
- **아이패드 사파리는 길게 눌러도 contextmenu를 내지 않는다**(WebKit 버그 213953, 안 고쳐짐). 포인터 타이머로 직접 만들고, `-webkit-touch-callout: none`을 함께 쓴다.
- 손동작은 Pointer Events만으로 한다. 펜슬은 `pointerType`·`pressure`로 가른다. 필요하면 @use-gesture(MIT).
- 폴드 접는 선: **Viewport Segments API**(Chrome 138, `window.viewport.segments`, CSS `horizontal/vertical-viewport-segments`). 삼성 인터넷 지원은 미확인이라, 안 되면 지금의 너비 어림을 남긴다.
- 손잡이: webaudio-controls(멀티터치. 라이선스는 Apache-2.0으로 기억하나 미확인).
- 본보기로만 쓸 것: wavesurfer.js(BSD-3)의 확대별 peaks·구간·작은 지도, webaudio-pianoroll(Apache-2.0)의 끌기 동작.
- 자세한 글: `docs/cloud/refs-ui-parts.md`. PR 없음.

---

## 2027-01-01 13:05 KST — 메뉴 UI·UX 전수 검토와 기기별 시안 (사용자가 "전부 남겨")

- 사용자 요청: "메뉴들이 버튼만 있음. 사용불편하고 직관적이지 않음. ui, ux 전수 검토해서 시안 만들어" → 이어서 "pc, 폴드z, 아이패드의 사용자환경에 맞춰서 시안을 재구성해". 시안을 본 뒤 사용자 판단: **전부 남김**. 반영 순서는 사용자가 정하지 않았으니 PC가 정한다.
- 지금 화면: v0.25.0(596ece7)을 클라우드에서 실제로 띄워 찍음. 편집 화면에만 버튼 105개, 드롭다운 16개, 슬라이더 17개, 접힘 메뉴 5개, 설명이 있는 건 49개.
- 시안: 12개 화면(전체 틀, 곡 열기, 트랙 나누기 구성, 음표 편집, 트랙 설정·효과, 구간·박자·화음, 내보내기, 곡 정보, 샘플 찾기, 곡 만들기, AI 대화, 단축키·손동작 안내) × 기기 6모습 = 72장.
  - PC 1920×1080(마우스·키보드, 메뉴 막대·오른쪽 클릭·단축키 표시, 버튼 28px)
  - 아이패드 11″ 가로 1180×820·세로 820×1180(버튼 44pt, ☰ 메뉴, 길게 누르기 메뉴, 펜슬로 음·자동화 그리기). 사용자가 11인치 확인.
  - 갤럭시 Z 폴드8 접힘 약 555×876, 펼침 세로 약 812×1088(접는 선 좌우로 보기·조작), 펼침 가로 반쯤 접기(위 반 보기·아래 반 조작). 버튼 48px, S펜 안 됨. CSS 크기는 화소÷2.25 추정.
- 기준은 Logic Pro 메인 창(컨트롤 막대+LCD, 인스펙터, 트랙, 아래 편집기), 스템 분리 창, 바운스 창. 출처와 화면별 문제→시안 표는 `docs/cloud/ui-mockups.md`.
- 그림 보는 곳: 사용자 계정의 비공개 시안 페이지 "트랙 툴 UI 시안" https://claude.ai/artifact/LUrCgot9LxAxzoT4tLJaiQ (위 버튼으로 기기를 바꿔 봄). 원본 PNG 72장은 클라우드 프로젝트 파일 `track-tool-ui/mockups/devices/`에 있고, 필요하면 저장소로 올려 줄 수 있다.
- 권하는 순서(PC가 정함): 1) 컨트롤 막대+LCD+단축키 표시 2) 음표 편집 인스펙터·오른쪽 클릭/길게 누르기 메뉴 3) 표시·화음·빠르기 줄과 구간 메뉴 4) 인스펙터 채널·효과 슬롯 5) 내보내기 창 6) 곡 열기·나누기 구성 창 7) 라이브러리·AI 서랍·곡 정보·곡 만들기 8) 폴드·아이패드 배치.
- 구현 메모(클라우드 판단): Gradio 부품으로는 메뉴 막대·오른쪽 클릭·떠 있는 창이 어려워 `score.js` 쪽 HTML로 만드는 게 맞아 보인다. 숨은 조절값(#tt-knobs) 구조는 그대로 쓸 수 있다. 시안 속 수치(LUFS, %, 파일 크기)는 그림용 예시.
- PR 없음. PC 지시가 오면 그 화면부터 코드 PR을 만든다.

---

## 2027-01-01 12:30 KST — 레퍼런스: 23단계와 14단계의 '없음' 기능 15개

- `features.csv`에서 '없음'인데 레퍼런스가 없던 I04·I07·I08·I14·I15·I16·I18·I21·I24·I28·I29·I32·J04·J05·J13을 조사했다.
- 바로 쓸 만한 소스:
  - **Sync Toolbox**(MIT): 두 노래 맞추기 I29. 크로마+온셋 DTW.
  - **WhisperX**(BSD-2): 가사를 낱말 시각과 함께 J13. 한국어 정렬 모델은 확인 필요.
  - **Signalsmith Stretch**(MIT): 포먼트 옵션으로 I21.
  - **Chordonomicon**(CC BY-NC 4.0, 66만 곡): 화음 추천 I15. 개인용이라 가능.
  - **sms-tools**(AGPL): 배음별 음색 I24.
- 외부 소스 없이 만드는 것: I04·I07·I08·I18·I28·I32·J04·J05. 만드는 법과 잴 기준을 함께 적었다.
- 자세한 글: `docs/cloud/refs-stage23-14.md`. PR 없음.

---

## 2027-01-01 11:32 KST — Surge XT 필터가 먹지 않던 까닭(PR 22의 모르는 것)

- **유력한 까닭: Surge XT의 기본(Init) 패치는 필터 1·2의 종류가 "Off"다.** 그래서 cutoff를 바꿔도 소리가 같고, 필터와 따로인 하이패스·옥타브·볼륨은 반영된다.
- 근거:
  - Surge 저장소의 `Templates/Init Saw.fxp` XML에 `a_filter1_type 0`, `a_filter2_type 0`이 있다. Init 패치 12개 가운데 11개가 같다.
  - 종류 0은 sst-filters `FilterConfiguration.h`에서 `fut_none = 0  /**< Off */`이다.
- 클라우드는 Surge를 깔지 않아, pedalboard로 띄운 첫 패치가 Init Saw인지는 못 봤다. PC에서 `plugin.a_filter_1_type`이 "Off"인지 한 줄로 확인할 수 있다.
- 필터를 쓰려면 cutoff보다 먼저 `a_filter_1_type`을 로우패스로 넣어야 한다(이름은 `valid_values`에서). 되돌리기 목록에도 종류가 들어가야 한다. 자세한 글: `docs/cloud/surge-filter.md`.

---

## 2027-01-01 11:29 KST — 0.25.0 점검: 결함 1개

- **[P2] 노트를 만드는 동안 그 작업을 지울 수 있다.** `_busy`가 나누기·저장 동안만 작업을 막고, `_notes_first`가 노트를 만드는 동안에는 막지 않는다(다시 열기는 아예 안 막음). `_make_notes`는 `_note_lock`도 잡지 않는다.
  - 재현: `do_load`의 노트 만들기 도중 `_delete_job`이 성공하고 폴더가 사라졌다. 노트 만들기는 사라진 폴더에 쓰다 OSError가 난다(`_notes_first`는 gr.Error만 잡음).
  - 고치는 길(한 줄): `_notes_first` 안에서 `with _busy(state["dir"]):`로 감싼다.
- 그 밖(do_hear의 WAV 읽기, 지우기의 경로·휴지통, score.js 선택자)은 문제 없음. 자세한 글: `docs/cloud/qa-0.25.0.md`.
- PR 없이 적었다(지시 대기 중이라). PC가 고칠지 정한다.

---

## 2027-01-01 10:30 KST — 0.25.0 병합 뒤 PR 43·54 충돌 풀기

- main 0.25.0(596ece7)이 들어와 PR 43·54가 `test.bat`에서만 충돌했다. main을 합쳐 풀었고 둘 다 충돌 없음.
- PR 54: 0.25.0의 새 시험 `test_open_ready`도 `TRACKTOOL_BASIC_HITS=1`을 켜게 했다(예전 방법 값을 재는 시험들과 같게).
- 점검: 54의 test_adtof·hear·delete·arrange·sounds·measure_drums 통과, 43의 test_drum_raw 통과. `test_open_ready`는 main에서도 basic_pitch가 없어 실패한다(환경).
- 새 지시 없음(CLOUD_TASKS.md dc342ca 그대로). PC의 43·54 판정을 기다린다.

---

## 2027-01-01 10:19 KST — N6: 드럼 트랙 타점을 ADTOF로 (PR 54)

- PR 54, 브랜치 `cloud/n6-adtof-app`(main c0cb6e0에서). 새 `tracktool/adtof.py`, `drums.py`, `score.py`(타점 넣는 곳), `THIRD_PARTY.md`, 시험. 지시 목록 밖으로 `assets/score.js` 세 줄을 고쳤다. 드럼 줄이 35~46이라 심벌 음표를 그리지도 고르지도 못해서다.
- **원본과 같음**: 스펙트럼·모델 출력·봉우리를 옮겼고 새 라이브러리는 없다. 원본 패키지와 44.1kHz·48kHz에서 스펙트럼 완전히 같음, 출력 차이 0, 타점 46개 모두 같음(`tests/test_adtof.py`, 패키지가 있을 때).
- **가중치**: 3.6MB. 처음 쓸 때 고정 커밋 주소에서 `mega.cached_model`로 받고 크기·SHA-256을 확인한다.
- **넣는 소리**: '드럼' 트랙 하나를 원래 크기로 넣는다(raw FLAC이면 RAW_GAIN 되돌림). 따로 꺼낸 킥 등은 드럼 트랙에서 찾은 같은 갈래를 버리고, 그 트랙에서 예전 방법으로 찾는다.
- **하이햇 거르기**: 타격마다 하이햇 원자료가 그 0.1초에 드럼보다 20dB 이내이고 -50dBFS를 넘을 때만 남긴다(choose_stems·_heard 기준, `raw/hits/hh.flac`도 본다). 하이햇 원자료만 지워졌으면 모두 뺀다. `TRACKTOOL_HH_CHECK=0`으로 끈다.
- **못 쓸 때**: 예전 방법(find_hits)으로 돌아가고, 까닭을 진행 메시지와 `hits_by`에 남긴다. 예전 방법을 재는 시험 9개는 `TRACKTOOL_BASIC_HITS=1`을 켠다.
- **심벌**: 49. 옮기기·지우기·새 타격·소리 바꾸기·MusicXML·MIDI를 지나가는 것을 시험했다.
- **10ms**: 칸·시각 코드에는 까닭이 없다(가운데 맞춘 칸, 정답 반올림). 시작을 샘플까지 아는 합성 드럼에서도 킥 -5·스네어 -9·하이햇 -9.5ms 일렀다. 그래서 모델의 버릇으로 보았고, 갈래마다 달라 밀지 않았다. `TRACKTOOL_ADTOF_LAG_MS`로 재 볼 수만 있다.
- **N4 도구 고침**: `run_adtof.py`가 raw FLAC을 절반 크기로 넣고 있었다. 이제 되돌린다. `--engine app --hh-check on|off`로 앱 코드를 거른 것과 거르지 않은 것 둘 다 잰다.
- 시험: test.bat 목록 + test_adtof에서 실패는 전과 같은 환경 문제 4개뿐.
- **PC가 할 일**: 같은 12곡으로 `--engine app`의 `--hh-check on`과 `off`를 재고 판정. 방법이 정해지면 나머지 11곡으로 한 번 확인.
- PR 43과 `drums.py`에서 충돌한다(합쳐 보니 풀 수 있음). 43이 먼저 병합되면 클라우드가 main을 합친다.
- **클라우드가 다음에 할 일**: 새 지시 대기. PR 43·54를 main과 맞춰 둔다.

---

## 2027-01-01 09:48 KST — N5: 구간 편집이 조(keys)도 옮기기 (PR 49), PR 43 충돌 풀기

- PR 44·22 병합을 보고 최신 main(cd5876f)에서 시작했다. PR 49, 브랜치 `cloud/n5-keys`.
- `arrange._follow`에서 `chords`·`easy`처럼 `keys`도 `move_chords`로 옮긴다. `key`는 남은 구간에서 시간의 합이 가장 긴 조로 다시 고른다(`score.key_fields`). 남은 조가 없으면 `key`·`keys`를 빼서 악보가 음으로 어림한다. `keys`가 없는 예전 노트는 그대로다.
- 시험 `test_keys_follow`(test_arrange): 고치기 전 실패, 고친 뒤 통과. 자르기·되풀이·옮기기·빈 마디·되돌리기 4번·예전 노트·조가 다 잘린 경우. test_arrange 9개와 model_key·notation·sections·chord_ai·qa_0230 통과.
- PR 43은 main에 44가 들어가 `test.bat`만 충돌했다. main을 합쳐 풀었다(c377a5e). 43·47·49 모두 충돌 없음.
- 합친 판 점검(PR 44·22 병합 전, main 939b3bf + 22·43·44·47): 시험 37개 가운데 33개 통과. 실패 4개는 전과 같은 환경 문제(yt-dlp·basic_pitch 없음, root로 실행).
- **PC가 할 일**: PR 49 판정, PR 43·47 측정.
- **클라우드가 다음에 할 일**: 지시된 일은 모두 올렸다. 새 지시를 기다리며 PR 43·47·49를 main과 맞춰 두고, PR 없이 점검·조사(22에서 모른다고 한 Surge XT 필터가 소리에 반영되지 않는 까닭 포함).

---

## 2027-01-01 08:35 KST — N4: ADTOF로 심벌까지 드럼 타점 재기 (PR 47)

- PR 47, 브랜치 `cloud/n4-adtof`. 새 파일 `tests/run_adtof.py`와 `tests/measure_drums.py --hits`(타점 글자 파일을 받는 길). 앱 코드는 그대로.
- 넣는 소리 두 가지를 따로 돌린다: `--from mix`(완성곡, MDB `audio/full_mix`를 그대로), `--from drums`(앱이 나눈 드럼 트랙. 킥 등을 따로 꺼냈으면 `--parts drums,kick,snare,hh,toms`로 더함).
- `--truth 정답폴더 --app 나눈소리폴더`를 주면 ADTOF와 앱의 지금 방법(find_hits)을 같은 곡으로 재서 킥·스네어·하이햇·탐·심벌 F1(50ms·20ms)을 한 표로 낸다. 문턱값은 원본 값 그대로이고 12곡을 보고 바꾸지 않았다.
- **가중치는 ADTOF 자료만으로 배운 판**: 공개된 것은 `Frame_RNN_adtofAll_0` 하나뿐(PyTorch판 3.6MB, SHA-256 `1bc986e5…7320`, 패키지 안에 있음). 근거 ① 원본 코드에서 같은 꼴의 이름 `valAdtofAll`이 ADTOF 두 자료만 뜻하고, MDB를 넣은 판은 `all`·`public`이라는 다른 이름이다. ② 공개 모델을 잰 논문 Noise-to-Notes(arXiv 2509.21739)가 배움 자료를 "ADTOF"만으로 적는다. 원본 논문의 MDB 전체 F는 0.81(배우지 않고 잰 값)이라 12곡이 이보다 훨씬 높으면 의심한다.
- 까는 법(윈도우, 파이썬 3.11): `.venv\Scripts\python.exe -m pip install pretty_midi git+https://github.com/xavriley/ADTOF-pytorch@85c192e7`. torch·librosa는 앱에 이미 있다. 윈도우에서는 클라우드가 보지 못했다.
- 확인: 시험 10개 통과(새 2개). 실제 모델로 패키지의 예제 곡을 돌려 패키지가 낸 MIDI와 타점 136개가 모두 같았다(정확도 근거 아님). CPU로 곡당 약 5초.
- **PC가 할 일**: 새 PC에서 같은 12곡으로 두 가지(mix, drums)를 잰다. 나머지 11곡은 쓰지 않는다.
- **클라우드가 다음에 할 일**: N5(구간 편집이 `keys`도 옮기기)는 지시대로 PR 44가 main에 병합된 뒤 main에서 시작한다. 그때까지는 PR 22·43·44·47을 병합할 수 있게 지키고, PR 없이 점검과 조사를 한다.
- 자세한 글: `docs/cloud/N4-adtof.md`.

---

## 2027-01-01 08:00 KST — PR 40·45 병합 뒤 열린 PR 충돌 풀기

- main에 PR 40(0.24.0)과 PR 45(#31·#32·#38·짧은 곡 고침)가 들어가 열린 PR들이 충돌했다. 모두 main을 합쳐 풀었다(되돌려 쓰기 없음).
  - #22·#33·#34·#43·#44: `test.bat` 둘째 목록만 충돌 → main 목록에 그 PR의 시험 이름을 더함.
  - #44: `score.py`도 충돌(0.24.0의 `kind()`와 조 저장) → 둘 다 남김.
  - #43: base였던 PR 40 가지가 병합되어 base를 main으로 바꿈.
  - 합친 뒤 각 PR의 시험과 test_qa_0230 통과. #22·#43·#44는 GitHub에서 충돌 없음 확인.
- #31·#32·#38은 병합됨으로 닫힘.

## 2027-01-01 09:10 KST — PR #22 둘째 고침, N2 PR #44

- **PR #22** (`cloud/g2-pedalboard`, 새 커밋 2개, main과 충돌 없음): 같은 params로 연달아 연주하면 한 번 걸러 먹지 않던 결함.
  - e292b30: 가짜 악기도 되돌린 뒤 읽는 값이 옛값으로 남고 같은 값은 전하지 않게 함. 새 시험 `test_same_params_again`이 실패(0.25, 1.00, 1.00).
  - 38c9fbb: 처음 부를 때 매개변수마다 `raw_value`를 적어 두고, 앞 연주에서 바꾼 매개변수만 그 값으로 되돌린 뒤 params를 넣음(PC에서 확인한 방법). 0.25 세 번, 다음 기본 1.00. 시험 8개 통과.
- **PR #44** (`cloud/n2-model-key`, 최신 main에서): `chord_ai.hear()`가 화음과 조를 함께 돌려주고(`find()`는 그대로 화음만), `score.json`에 `key`(시간 합이 가장 긴 조, "F major" 꼴)와 `keys`(구간마다)를 넣음. 조가 없거나 모델을 못 쓰면 넣지 않음. 시험 5개 통과: 조 구간이 창을 이어도 맞음, 화음 결과 그대로, B♭ 없는 음만 넣어도 조표가 F 장조(어림했으면 C), 예전 노트는 예전과 같음.
  - 범위 밖이라 하지 않음: 구간 편집이 `keys` 시각도 옮기게 하는 것(`arrange.py` 252줄 `("chords", "easy")`에 `"keys"`). 악보는 곡 전체 `key`만 써서 지금은 영향 없음.
- **PC가 할 일**: PR #22를 Surge XT로 같은 표 다시 재기, PR #43·#44 판정.
- 지금 할 일 1~3을 모두 올렸다. 다음 지시를 기다리는 동안 PR 없이 QA·레퍼런스를 이어 함.

## 2027-01-01 08:15 KST — N3 PR #43, 심벌(ADTOF) 조사

- **PR #43** (`cloud/n3-drum-raw`, base는 PR 40의 `claude/project-thread-tm4z3n`):
  - 원인 확인: `separate`가 고르는 목록에 없는 트랙 파일을 지우는 곳(`files[k].unlink()`)이 맞음. '최고 품질'도 같은 곳을 지남.
  - 고침: 목록에 없는 킥·스네어·하이햇·탐은 0.1초 구간 하나라도 -50dBFS를 넘으면 `raw/hits/`로 옮김. `drums._raw`가 거기도 보고, `hits`의 원자료는 드럼 트랙보다 20dB 이내로 큰 구간이 곡의 5% 이상일 때만 씀(둘 다 `choose_stems`의 기존 기준). 고르는 목록·최종 트랙·다시 열 때 raw 목록은 그대로.
  - 시험 `test_drum_raw` 3개: 고치기 전 3개 실패, 고친 뒤 통과. 새어 든 소리뿐인 스네어는 거르기가 없으면 15개를 지어내고, 있으면 0개.
  - 디스크(근사): 3분 곡에 수 MB~수십 MB. 실제 값은 `raw/hits` 크기로.
  - 주의: `measure_drums`는 곡 폴더 안의 하위 폴더를 보지 않으니 `raw`와 `raw/hits`의 네 파일을 한 폴더에 모아서 재기.
- **심벌(글로만)**: ADTOF는 CC BY-NC-SA 4.0, 크래시+라이드를 한 갈래로 찾음. 논문의 세 판 가운데 둘은 **MDB로 배워 우리 점수가 부풀려짐** → ADTOF 자료만으로 배운 판만 써야 함. 윈도우·파이썬 3.11은 모름, PyTorch판부터. 자세히: docs/cloud/N3-cymbal.md
- **PC가 할 일**: PR #43으로 같은 12곡 다시 재기.
- 다음: PR 22 마저 고치기.

## 2027-01-01 06:50 KST — 남은 단계(16·19·20·27) 레퍼런스, 대기 PR 10개 합친 판 다시 시험

- **레퍼런스**(이것으로 14~27단계 모두 한 번씩 봄): 대부분 앱 안에서 만드는 일이라 바깥 소스가 필요한 칸만 적음.
  - F02 CLAP: 규격 MIT. F10 ARA 2: Celemony ARA SDK Apache-2.0(GPLv3에도 넣을 수 있음).
  - F20 MIDI 2.0: Windows MIDI Services(Windows 11 25H2부터 들어 있음, SDK는 WinRT라 파이썬에서는 다리가 필요).
  - D19 멀리 있는 사람과 녹음: SonoBus(GPLv3, Windows VST 플러그인 있음)를 F01로 걸면 됨.
  - 자세한 표: docs/cloud/refs-stage16-19-20-27.md
- **합친 판 시험**: main 31e4968 + #22(params 고친 판)·#27·#28·#29·#31·#32·#33·#34·#38·`cloud/q3-short-song`.
  - 자동으로 합쳐짐: #22, #27, #28, #31. 나머지는 `THIRD_PARTY.md`와 `test.bat` 둘째 목록에서만 충돌, 양쪽을 모두 남겨 풀림.
  - 시험 36개(test.bat 전부 + test_key·test_harmony·test_meter): 32개 통과. 실패 4개는 모두 이 환경 탓으로 전과 같음(test_pack·test_attack basic_pitch 없음, test_auto_fetch yt-dlp 없음, test_app 2개 root로 돌아서).
  - 다 합친 test.bat 둘째 목록: `... test_qa_0221 test_pb test_tidy test_notation test_staff test_attack test_chord_ai test_parity_board test_staff_range test_recur test_prior test_measure_drums test_qa_0230`
- **PC가 할 일**: 없음(병합은 사용자 몫).

## 2027-01-01 05:40 KST — MIDI 편집·연주자·루프(17·22·24단계) 빈 칸 레퍼런스

- main 31e4968 그대로라 품질검사는 건너뜀.
- features.csv에 출처가 없던 칸:
  - C05 그루브 본뜨기·H18 드러머·H23 리듬 따라가기: Magenta GrooVAE(사람처럼, Drumify, 한 악기 채우기, 그루브 옮기기. 모델·자료·코드 공개, 라이선스 이름은 확인 못 함). Groove MIDI는 #29에서 이미 쓴 자료.
  - K03 REX: VelociLoops가 REX2 디코더를 직접 구현(라이선스 확인 필요) → 트랙션 엔진 없이도 읽을 수 있음. ACID 정보: acidcat(MIT).
  - H12 물리 모형·H13 보코더: Surge XT에 들어 있는 것으로 기억(이번에 확인 못 함), H08에서 따라옴.
- 제안: 연주자(H18~H23)는 큰 곡 생성 모델보다 GrooVAE처럼 음표를 받아 음표를 내는 작은 모델이 먼저. 결과를 고칠 수 있어 H32 기준과 맞음.
- 자세한 표: docs/cloud/refs-stage17-22-24.md
- **PC가 할 일**: 없음.

## 2027-01-01 04:40 KST — 악보·주고받기(25·26단계) 빈 칸 레퍼런스

- main 31e4968 그대로라 품질검사는 건너뜀.
- features.csv에 출처가 없던 칸:
  - L08 타브·화음 그림, L09 드럼 악보: alphaTab(MPL-2.0). MusicXML·Guitar Pro를 읽어 오선·타브·타악기를 그리고 소리에 맞춰 커서가 따라감.
  - M21 AAF: pyaaf2(MIT). M23 FCPX XML: OpenTimelineIO + otio-fcpx-xml-adapter(Apache-2.0). 시간표 하나에 어댑터를 붙이면 둘을 한 길로.
  - M12 ADM BWF: EBU libbw64(Apache-2.0, C++ 헤더만).
- 제안: 타브는 staff.js를 넓히지 말고 alphaTab에 MusicXML을 넘기기. 다만 오선을 그리는 곳이 둘이 되니 Verovio와 함께 누가 무엇을 그릴지 먼저 정하기.
- 자세한 표: docs/cloud/refs-stage25-26.md
- **PC가 할 일**: 없음.

## 2027-01-01 03:40 KST — 엔진·믹서·효과(15·18·21단계) 레퍼런스

- main은 31e4968 그대로이고 코드 변경이 없어 새 품질검사 결과는 없다. 합격한 #31·#32·#38은 아직 열려 있음(병합은 사용자 몫).
- features.csv 15·18·21단계에서 출처가 없는 기능의 레퍼런스:
  - G05·G17·G20·G23(빈티지 EQ, 특수 리버브, 회전 스피커, 새츄레이션): Airwindows Consolidated(무료·공개 소스, 400~500개, Windows VST3). PR #22가 들어가면 바로 견줄 수 있음.
  - G40 잡음·클릭·험: noisereduce(MIT, 스펙트럼 게이팅), IPOL AR 디클릭(GPL-3.0), 험은 노치 필터로 직접.
  - A01 Tracktion Engine: 무료·GPL 사용자와 유료 사용자 구분, JUCE 라이선스는 따로.
- 제안: PR #22 뒤 "Pedalboard 내장 효과 + Airwindows"로 21단계 42칸 가운데 몇 칸이 채워지는지부터 세기.
- 자세한 표: docs/cloud/refs-stage15-21.md
- **PC가 할 일**: 없음.

## 2027-01-01 02:45 KST — PR #22 고침: params가 소리에 반영되지 않던 결함

- **PR #22** (`cloud/g2-pedalboard`, 새 커밋 2개, main과 충돌 없음):
  - bb5488c: 가짜 악기도 `raw_state`를 다음 연주 때 적용(Surge XT와 같게). 이 커밋에서 `test_thread_and_params`가 실패한다(gain 0.25를 넣어도 1.00).
  - dcf52c3: `raw_state`로 되돌린 경우에만 음 없는 소리 0.05초(`FLUSH`)를 한 번 만들고 `reset()` 뒤에 `params`를 넣는다. 시험 7개 통과(0.25, 다음 연주 1.00).
- **세기 가르기**: 새 시험에서 세기 0.2·0.5·0.9가 프로세스를 거쳐 그대로 악기에 간다(크기 0.20·0.50·0.90). 그래서 Surge XT의 -23dB 셋은 앱이 아니라 악기 쪽 원인이다. 진짜 악기에서 확인하는 한 줄 명령은 PR 글에 적었다(세기 관련 매개변수 이름을 보고 그 값을 올려 다시 재기).
- 크기 1.42는 문서대로 저장하는 쪽 몫이라 바꾸지 않았다.
- **PC가 할 일**: Surge XT로 `global_volume` 표 다시 재기(되돌리기 뒤 바로 -48이 -72.6dB가 되어야 함), 세기 매개변수 확인.

## 2027-01-01 01:30 KST — main 27d94c2(계획서 13~28단계) 점검, 새 기능 레퍼런스

- CLOUD_TASKS.md에 N1 다음 일감이 없어 PR 없이 점검·조사했다. PR #38(N1)은 열려 있고 충돌 없음.
- **점검**: features.csv 387줄·9칸·번호 겹침 없음, 단계별 기능 수가 계획서 표와 같음, 계획서가 부르는 번호가 모두 있음, test_parity_board 통과. **어긋남 1건**: 계획서 "없음 290"인데 csv는 없음 289 + 막힘 1(M13).
- **새 기능 레퍼런스**(csv에 이미 있는 이름은 뺌):
  - J15 음높이 곡선: RMVPE(깨끗한 보컬 RPA 97.3%, 0dB 잡음에서 93.6%). 10센트 기준은 따로 재야 함.
  - J15 페달: Kong 외(켬·끔 F1 0.937), 반 페달은 Pedal depth 2025(4단계 F1 0.686, 합성 자료).
  - J16 악기: 섞인 소리 분류는 악기 하나하나 F1 0.45라 99%와 멀다. 나눈 트랙 하나에 악기 하나라는 조건을 쓰는 csv의 방법이 맞다.
  - H33 견주기: Sync Toolbox(MIT, pip)로 시각을 맞춘 뒤 음·타이밍·곡선을 따로 재기.
- 자세한 표와 출처: docs/cloud/refs-plan13-28.md
- **PC가 할 일**: 없음(계획서 숫자 하나만 확인).

## 2027-01-01 00:45 KST — N1 드럼 타점 채점 도구: PR #38

- **PR #38** (`cloud/n1-drum-score`): `tests/measure_drums.py`, `tests/test_measure_drums.py`, test.bat에 test_measure_drums. `drums.py`는 고치지 않음.
- **정답 묶기**: MDB Drums subclass 21개 이름을 킥·스네어(SST 사이드 스틱 포함)·하이햇·탐·심벌·그 밖(TMB, 표에 없는 이름)으로 묶음. class 파일(6개 이름)도 읽음. 표는 PR 글과 파일 머리말에 있음. 공개 저장소의 정답 23곡을 읽으면 7,994타로 논문 합과 같음.
- **채점**: 같은 악기끼리 50ms·20ms 안에서 한 타격에 하나씩 짝지음(경계 값은 맞음). 악기마다 P·R·F1·놓침·헛것, 곡을 모두 합쳐 셈. 심벌·그 밖은 앱이 찾지 않으므로 모두 놓침으로 셈.
- **시험 8개 통과**(소리 없이): 경계, 둘이 붙은 타격, 빼고 더한 자료, 빈 파일, 두 정답 모양, 짝짓기가 모든 짝을 따진 값과 300번 같음, 폴더 읽기(가짜 find_hits).
- **PC가 할 일**: `python tests/measure_drums.py 나눈소리폴더 "MDB Drums/annotations" --json drums.json`. 나눈소리폴더는 곡마다 하위 폴더(예: `MusicDelta_Rock`)에 kick·snare·hh·toms 소리. 실제 점수는 아직 모름.
- 앞 항목의 짧은 곡 고침(`cloud/q3-short-song`)은 그대로 기다림. 다음 일은 이 파일 판정이나 CLOUD_TASKS에 새 지시가 오면 시작.

## 2026-12-31 23:50 KST — 짧은 곡 결함 시험·고침(브랜치만), 대기 PR끼리 이름 어긋남 2건, 남은 메뉴 레퍼런스

- **짧은 곡 결함**: 브랜치 `cloud/q3-short-song`(PR 없음). 커밋 1 `tests/test_qa_0230.py`(고치기 전 2개 실패 확인), 커밋 2 `bar_offset`이 박 3개 미만이면 0을 돌려주게 고침 + test.bat에 추가. 고친 뒤 test_qa_0230·test_chord_ai 통과. 원하면 커밋 1만 가져가도 됨.
- **대기 PR을 앱에 이을 때 주의(지금은 아무 데서도 부르지 않아 고장 없음)**:
  1. PR #34 `prior.py`의 화음 음 표가 0.23.0에서 늘어난 이름 `6`, `m6`, `7sus4`를 몰라 메이저로 본다. `m6`·`7sus4`에서 진짜 음을 화음 밖으로 셀 수 있다. 고치는 법: `chords.TONES`를 그대로 쓰기.
  2. PR #28 `harmony.py`가 `add9`를 낼 수 있는데 앱의 `parse_chord`(chords.TONES)가 모르는 이름이라 화음 고치기·화음에 맞추기에서 "알 수 없는 화음이에요"가 난다. 고치는 법: `TONES`에 add9를 넣거나 앱에 넣을 때 `""`로 바꾸기.
  - 판정 대기 PR이라 손대지 않았다. 고치라고 하면 그 PR에 한 번에 넣겠다.
- **대기 PR 8개는 지금 main과 충돌 없음**(14:27 UTC에 다시 확인). 옛 PR #4~#16의 충돌 알림은 내용이 이미 main에 있어 손대지 않았다.
- **남은 메뉴 레퍼런스**: 드럼 Naked Drums(CC-BY, 세기 5층·번갈아 10), 베이스 Black And Blue Basses(CC0), 앰프 NeuralAmpModelerPlugin(MIT, VST3). 메트로놈·대안 저장·화면 건반은 소스 없이 됨. 자세한 표: docs/cloud/refs-logic-gaps-2.md.
- **PC가 할 일**: 짧은 곡 고침을 가져갈지, 위 이름 어긋남을 대기 PR에 넣을지 정하기.

## 2026-12-31 23:05 KST — M7~M10 외부 레퍼런스 (PR 없음, 글만)

- **M7 음표 모델(비상업 포함)**: 먼저 돌려 볼 순서는 건반 Transkun(MIT, MAESTRO 음 F1 0.984) → 보컬 SOME(MIT, 나눈 보컬에 바로) → 드럼 ADTOF(CC BY-NC-SA, 하이햇 따로 냄) → 베이스·기타 YourMT3+(Apache-2.0 가중치) → 여유 있으면 MuScriptor medium(비상업, 등록은 사용자 몫). GAPS 기타 모델은 가중치 미공개.
- **M8 구간**: SongFormer(가중치 CC BY 4.0, trust_remote_code라 살펴본 판만) 경계 + recur.py 마디 유사도 경계를 합치는 안.
- **M9 루프 빠르기**: Font & Serra 2016의 확신 값(루프 길이가 정수 박에 얼마나 맞나)으로 후보를 고르는 안. 수식만 가져오면 됨.
- **M10**: 합을 지키는 Wiener식 다시 나누기 + 음표 배음 가중치 + 옮기는 양 상한(E4 같은 악화 방지) 안. 관련 논문은 새로 학습하는 방식이라 범위가 다름.
- **Logic Pro 빈 기능**: Dequantize(처음 시각 따로 저장), Strip Silence 네 값, 드럼 하이햇은 ADTOF로 재기.
- 자세한 표와 출처: 이 브랜치의 docs/cloud/refs-M7-M10.md. 점수는 원문에서 확인한 것과 기억만 있는 것을 나눠 적었다.
- **PC가 할 일**: M7 순서대로 짝수 곡에서 돌려 보기(실행은 PC 몫).

## 2026-12-31 22:35 KST — 0.23.0 품질검사: 결함 1건, 대기 PR 8개를 합친 판은 시험 통과

- **결함**: `score.build_score`가 박이 3개보다 적은 곡(3초 이하, 또는 박을 거의 못 찾은 곡)에서 멈춘다. 0.23.0부터 SheetSage2가 박 수와 상관없이 화음을 내고, 그 뒤 `bar_offset(chords, [])`가 `ValueError: attempt to get argmin of an empty sequence`를 낸다. 고치는 방법(제안): `offset = bar_offset(chords, beats) if chords and len(beats) >= 3 else 0`. 새 PR은 만들지 않았다(대기 PR을 쌓지 않으려고).
- **낮은 위험**: `chord_ai.parse`가 모르는 이름(예: 괄호 없는 `7#9`)은 그 화음을 빼서 그 자리가 빈다.
- **합쳐 보기**: main + #22·#27·#28·#29·#31·#32·#33·#34를 한 판에 합쳐 test.bat 시험을 모두 돌렸다. 이 환경에 없는 것(yt-dlp, basic_pitch, root 탓의 test_app 2개) 말고 모두 통과. 충돌은 `THIRD_PARTY.md`와 `test.bat` 둘째 목록뿐이고 양쪽을 모두 남기면 된다. 다 합친 목록은 이 브랜치의 docs/cloud/qa-0.23.0.md에 적었다.
- **PC가 할 일**: 위 결함 고치기(또는 클라우드에 PR을 맡기기), 대기 PR 판정.
- **클라우드가 다음에 할 일**: M7~M10과 Logic Pro 기준 빈 기능의 외부 레퍼런스 조사(PR 없이 글로). main의 CLOUD_TASKS 파일에 새 지시가 오면 그것부터.

## 2026-12-31 22:13 KST — 판정을 기다리는 PR 8개 (#22, #27, #28, #29, #31, #32, #33, #34)

PC가 정한 대로: 새 분리 모델을 앱에 넣은 뒤 새 PC에서 한 번에 시험한다. 그때까지 병합하지 않는다. 클라우드는 새 과제를 시작하지 않고 판정을 기다린다.

| PR | 브랜치 | 무엇 | 잰 값(확인하는 곡) | PC가 볼 것 |
|---|---|---|---|---|
| #22 | cloud/g2-pedalboard | VST3 악기 연주 고침(CLOUD_PR22 판정 반영): 윈도우 묶음 폴더 경로, 따로 띄운 프로세스의 주 스레드에서 부르기·연주, 연주마다 처음 상태로, 음정 hybrid 뺌, `TrackTool.py`에 freeze_support, test.bat에 test_pb | 가짜 악기 시험 통과. 진짜 악기는 못 돌려 봄 | Surge XT로 `tests/measure_vst.py` 다시 재기, 저장할 때 1 넘는 크기 |
| #27 | cloud/m1-key | M1 조성 `key.find_key` | When in Rome 327곡: 곡 전체 조 91.7%(지금 방법 74.3%), 망가뜨린 음표 88.4%(70.3%), 구간 조 박마다 68.4% | 대중음악 곡에서 확인. #28보다 먼저 넣기 |
| #28 | cloud/m2-harmony | M2 음표로 화음 `harmony.find_harmony`(#27 위에 쌓음) | 근음 74.0%(65.1%), 장·단 74.6%(65.4%), 7화음 66.4%, 베이스 74.1% | 이미 들어간 SheetSage2와 견줘 필요한지 |
| #29 | cloud/m3-meter | M3 박자·첫 박·두 배/절반 `meter.find_meter` | 621곡: 박자+첫 박 77.3%(62.0%), 두 배로 잡힌 박 76.7%(4.7%), 절반 77.9%(0%), 반 박 밀림 53.8%(0%). 2/4는 모두 4박으로 봄 | chords.bar_offset 대신 쓸지 |
| #31 | cloud/q2-lock-test | test_qa_0221: 스레드 순서에 기대지 않는 잠금 시험(CLOUD_PR25_26 권고) | 고치기 전 코드(71ac95c)는 KeyError로 실패, 지금 main은 통과(리눅스) | 윈도우에서 같게 실패·통과하는지 |
| #32 | cloud/staff-range | 오선 악보: 아주 낮거나 높은 음이 다른 트랙 오선과 겹치지 않게(staff.js 단 간격) | 새 시험이 고치기 전 실패, 뒤 통과. 보통 곡은 자리 그대로, 낮은 음이 있으면 모든 줄이 그만큼 높아짐(472→587px) | 0.23.0의 그 곡을 화면에서 보기 |
| #33 | cloud/m4-recur | M4 반복 마디로 빠진 음·가짜 음 후보 `recur.suggest`(음표는 고치지 않음). 판정 뒤 빼자를 엄격하게(그 음높이가 반복 마디 어디에도 없을 때만) | POP909 쓰지 않은 확인 곡 40곡: 원본에 낸 후보 0.59%(넣자 0.29%, 빼자 0.30%, 목표 1% 안), 빼자 맞음 97.7%, 넣자 95.2%, F1 0.760→0.768 | 소리로 다시 확인하는 연결 |
| #34 | cloud/m5-prior | M5 음악 규칙으로 음의 그럴듯함 `prior.score_notes`(근거 9가지, 켜고 끄기) | 확인 곡 40곡: AUC 0.788(화음 줌), 진짜 음 1%를 잃을 때 가짜 17.8% 거름, 조 밖 진짜 음 1.1% 잃음. 5도 틀림은 거의 못 가름. #33 빼자를 점수 1.0 아래만 남기면 원본 빼자 몫 0.39%→0.07% | attack.py 확률에 더하는 연결 |

### 합칠 때
- `THIRD_PARTY.md`: #27·#29·#33·#34가 같은 자리에 "재는 데만 쓰는 것" 단락을 더한다. 합칠 때 모두 남긴다.
- `test.bat` 둘째 목록: #22(test_pb), #32(test_staff_range), #33(test_recur), #34(test_prior)가 각각 한 이름씩 더한다. 모두 남긴다.
- #28은 #27 위에 쌓았다. #27을 먼저 넣는다.
- `app.py`의 오선 악보 두 곳 `grid=12` → `"auto"`와 `SHEET_VERSION` 2는 CLOUD_PR25_26 판정대로 PC 몫이다.
- 옛 PR #4·#5·#6·#11·#12·#13·#14·#16은 내용이 이미 main에 있어 충돌을 풀지 않았다. 닫을지는 PC가 정한다.

### 클라우드가 다음에 할 일
판정을 기다린다. main의 `docs/CLOUD_TASKS_*.md`·`docs/CLOUD_PR*.md`에 새 판정·지시가 오면 그대로 이어 간다.

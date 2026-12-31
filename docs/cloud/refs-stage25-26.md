# 25단계(악보)·26단계(주고받기) 빈 칸 레퍼런스 (2027-01-01 04:40 KST, 클라우드)

main 31e4968 그대로라 품질검사는 건너뛰었다. features.csv에서 출처가 적히지 않은 25·26단계 기능만 찾았다(Verovio·MuseScore·DAWproject·logicx·cpr 도구처럼 이미 적힌 것은 뺐다). **(확인)** = 원문을 읽음, **(기억)** = 다시 확인 못 함.

| 기능 | 이름 | 라이선스 | 확인한 내용 | 쓸 점 |
|---|---|---|---|---|
| L08 기타 화음 그림·타브, L09 드럼 악보 | **alphaTab** | MPL-2.0 (확인) | 오선·기타 타브·타악기 타브·슬래시·숫자보를 한 악보에서 그림. Guitar Pro 3~8·MusicXML·Capella·TablEdit를 읽음. 브라우저 SoundFont 재생, 바깥 소리·영상에 맞춰 커서 따라감, 구간 반복, 빠르기 조절. npm `@coderline/alphatab` (확인) | 앱이 이미 MusicXML을 쓰므로 그것을 그대로 넘겨 타브를 그림. MPL은 고친 그 파일만 공개하면 되어 가장 부담이 적음 |
| M21 AAF | **pyaaf2** | MIT (확인) | AAF 읽기·쓰기·고치기, AAF SDK 없이 의존 없음, WAV 넣기 가능 (확인) | 프로 툴스·Avid로 트랙 넘기기 |
| M23 Final Cut Pro XML | **OpenTimelineIO + otio-fcpx-xml-adapter** | Apache-2.0 (확인) | FCPX XML 읽기·쓰기, 오디오 트랙·클립 지원, `pip install otio-fcpx-xml-adapter` (확인). AAF 어댑터(otio-aaf-adapter)도 있음 (확인, 이름만) | 시간표 하나(OTIO)로 만들고 어댑터로 FCPX·AAF 둘 다 쓰면 M21·M23을 한 길로 |
| M12 ADM BWF | **libbw64** (EBU) | Apache-2.0 (확인) | C++ 헤더만, BW64(4GB 넘음)와 ADM의 axml·chna 덩이 읽기·쓰기 (확인). ADM 내용 편집은 libadm(라이선스 확인 못 함) | 돌비 인증 없이 ADM 파일까지는 만들 수 있다는 M13 메모와 맞음 |
| M07 Ableton Link | Ableton Link | GPLv2 또는 상용 (기억) | csv에 "GPL로 공개된 Link 코드"로 이미 적힘 | 개인용이면 GPL 쪽 |
| I31 평균율 아닌 조율 | Scala `.scl`·`.kbm` 파일 형식 | 공개 형식 (기억) | 음마다 센트 또는 비율 | csv의 "표준 파일 읽기"가 이것. 형식이 단순해 직접 읽으면 됨 |

## 제안 (PR 없음)
- 25단계의 타브·드럼 악보는 staff.js를 넓히기보다 alphaTab에 MusicXML을 넘기는 쪽이 싸다. 다만 앱의 오선(PR #32 등)과 그림이 둘이 되므로, Verovio와 함께 "누가 무엇을 그릴지"를 먼저 정해야 한다.
- 26단계는 OpenTimelineIO 하나로 시간표를 두고 FCPX·AAF 어댑터를 붙이는 구조가 가장 적게 만든다.

## 출처 (이번에 읽음)
- https://alphatab.net/
- https://pypi.org/project/pyaaf2
- https://pypi.org/project/otio-fcpx-xml-adapter
- https://github.com/ebu/libbw64

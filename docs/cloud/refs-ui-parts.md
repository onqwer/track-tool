# UI 시안을 만들 때 쓸 부품·공개 소스 (2027-01-01 13:29 KST, 클라우드)

대상: 받은편지함 13:05 항목의 UI 시안 12화면 × 6기기 (`docs/cloud/ui-mockups.md`).
전제: 지금 편집 화면은 `tracktool/assets/score.js`(918줄)가 캔버스 하나에 파형·음표·자동화를 직접 그린다. 새 라이브러리로 바꾸는 것보다 이 캔버스를 그대로 두고 빠진 부품만 더하는 쪽이 작다. 아래는 그 판단에 맞춘 것이다.
라이선스는 npm 레지스트리의 latest 메타데이터에서 읽었다(2027-01-01). '기억'이라고 적은 것은 확인하지 못했다.

## 1. 메뉴 막대·오른쪽 클릭·떠 있는 창 (시안 1·2·4·7)
- **라이브러리 없이 브라우저 기본 부품**: 떠 있는 창은 `<dialog>`, 펼침 메뉴와 오른쪽 클릭 메뉴는 Popover API(`popover` 속성)로 만든다. 바깥을 누르면 닫히고 Esc로 닫히고 맨 위 층에 뜨는 것이 기본이라 z-index 싸움이 없다. Gradio의 감싸는 div 안에서도 맨 위 층(top layer)에 뜬다. 지원(기억): Chrome 114+, Safari 17+, 삼성 인터넷은 Chromium 기반이라 같이 된다.
- **단축키 표시와 처리**: **tinykeys**(MIT, 4.0.1)는 "$mod+S" 같은 표기 하나로 Ctrl(윈도우)과 ⌘(맥·아이패드 키보드)를 함께 처리한다. 또는 **hotkeys-js**(MIT, 4.1.10). 메뉴 항목 옆의 단축키 글자도 같은 표에서 만들면 표시와 동작이 어긋나지 않는다.

## 2. 길게 누르기 메뉴 (아이패드·폴드)
- **아이패드 사파리는 길게 눌러도 `contextmenu` 이벤트를 내지 않는다**(WebKit 버그 213953, 상태 NEW, 2026년 댓글까지 안 고쳐짐). 마우스 오른쪽 클릭에는 낸다. 그래서 직접 만들어야 한다.
  - 만드는 법: pointerdown에서 타이머를 켜고, pointermove(몇 px 넘게)·pointerup·pointercancel에서 끈다. 버그 댓글의 방식과 같다.
  - 함께 둘 것: `-webkit-touch-callout: none`, `user-select: none`, `touch-action`. 안 두면 돋보기·글자 고르기가 먼저 뜬다.
- 길게 누르기 시간은 안드로이드 기본(ViewConfiguration 500ms)에 맞추면 폴드에서 손에 익은 느낌과 같다(값은 기억).

## 3. 손동작·펜슬 (음표 끌기, 두 손가락 확대, 펜으로 그리기)
- **기본은 Pointer Events만으로**(라이브러리 없음). 지금 score.js가 이미 pointerType으로 `coarse`를 가른다.
  - 두 손가락 확대·이동: 활성 포인터 두 개의 거리와 가운데로 계산한다.
  - 필요하면 **@use-gesture/vanilla**(MIT, 10.3.1)의 pinch·drag 계산을 빌린다.
  - 끌어 옮기기·크기 바꾸기 틀이 필요하면 **interact.js**(MIT, 1.10.29)도 있지만, 캔버스 안 그림에는 맞지 않는다.
- **애플 펜슬**: `pointerType === "pen"`, `pressure`, `tiltX/Y`로 손가락과 가른다. 펜은 그리기(음표·자동화), 손가락은 스크롤로 나누면 Logic 아이패드판과 같다. 빠른 선은 `getCoalescedEvents()`로 모자란 점을 채운다(사파리 지원 여부는 확인 못 함, 없으면 그냥 쓴다).
- 갤럭시 Z 폴드8은 S펜을 쓰지 못하니(시안 메모), 펜 분기는 아이패드에서만 의미가 있다.

## 4. 폴더블 접는 선 (시안의 폴드 펼침 세로·반쯤 접기)
- **Viewport Segments API**: Chrome 138부터 나왔다(Chrome 블로그). JS는 `window.viewport.segments`, CSS는 미디어 특성 `horizontal-viewport-segments`·`vertical-viewport-segments`와 `env(viewport-segment-*)` 값(MDN에 문서가 있음). Firefox·Safari는 지원하지 않는다.
  - 삼성 인터넷이 지원하는지는 확인하지 못했다. 안 되면 화면 너비·높이 비율로 어림하는 지금 방식을 남긴다.
- **반쯤 접기(위는 보기, 아래는 조작)**: `vertical-viewport-segments: 2`일 때 위 칸에 트랙·음표, 아래 칸에 조작 막대를 둔다. 접는 선 둘레에는 버튼을 두지 않는다(`env(viewport-segment-bottom 0 0)`에서 `env(viewport-segment-top 0 1)`까지).

## 5. 파형·음표 캔버스 (시안 4·6)
- 지금 캔버스를 유지하되 빌릴 기법:
  - **wavesurfer.js**(BSD-3-Clause, 8.1.7): 긴 파일은 미리 계산한 peaks로만 그리고, 확대하면 그 해상도의 peaks를 다시 받는다. 구간(Regions)·눈금(Timeline)·작은 지도(Minimap) 플러그인의 동작을 '반복 구간·박자 줄·전체 보기'의 본보기로 쓴다. 코드를 가져오면 BSD 고지를 THIRD_PARTY.md에 적는다.
  - **peaks.js / waveform-data.js**(LGPL-3.0, BBC): 확대 단계별 peaks 만드는 법(`audiowaveform` 형식)만 참고한다. LGPL이라 코드를 섞지는 않는다.
- **피아노롤**: **webaudio-pianoroll**(Apache-2.0, 0.6.0, g200kg). 격자 맞춤, 끌어 늘이기, 여러 음 고르기 동작의 본보기로 쓴다. 지금 score.js의 피아노롤이 더 많은 일을 하니 통째로 바꾸지는 않는다.

## 6. 인스펙터·믹서 손잡이 (시안 5)
- **webaudio-controls**(g200kg, 웹 컴포넌트 `<webaudio-knob>` `<webaudio-slider>` `<webaudio-switch>` `<webaudio-keyboard>`). 문서에 멀티터치를 특별한 코드 없이 지원한다고 적혀 있다. 라이선스는 Apache-2.0으로 기억하지만 npm 메타데이터에서 읽지 못해 확인하지 못했다.
  - 손잡이를 위아래로 끌기, 두 번 눌러 처음 값, Shift로 잘게 움직이기가 Logic의 손잡이 동작과 같다.
  - 지금의 숨은 조절값(#tt-knobs)에 값을 넘기는 겉모습으로 쓰면 서버 쪽은 그대로다.
- 레벨 미터: 서버가 주는 `_meters` 값을 `requestAnimationFrame`으로 그리는 막대 하나면 된다. 라이브러리는 필요 없다.

## 7. 권하는 묶음 (새로 들이는 것이 적은 순)
1. 브라우저 기본: `<dialog>` + Popover + Pointer Events + Viewport Segments. 들이는 것 0개.
2. tinykeys(MIT, 아주 작음). 단축키 표기를 한 곳에서.
3. webaudio-controls. 인스펙터 손잡이. 라이선스 확인 뒤.
4. wavesurfer.js·webaudio-pianoroll은 코드를 들이지 않고 동작만 본보기로.

## 출처
- WebKit 버그 213953(길게 누르기에 contextmenu 없음) https://bugs.webkit.org/show_bug.cgi?id=213953
- Viewport Segments API, Chrome 138 https://developer.chrome.com/blog/viewport-segments-api-shipped , MDN https://developer.mozilla.org/en-US/docs/Web/CSS/@media/horizontal-viewport-segments
- wavesurfer.js README https://cdn.jsdelivr.net/gh/katspaugh/wavesurfer.js@main/README.md (플러그인·미리 계산한 peaks)
- webaudio-controls 멀티터치 https://g200kg.github.io/webaudio-controls/docs/multitouch.html
- 라이선스: registry.npmjs.org의 wavesurfer.js, peaks.js, waveform-data, webaudio-pianoroll, interactjs, tinykeys, hotkeys-js, @use-gesture/vanilla (latest)

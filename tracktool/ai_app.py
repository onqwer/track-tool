"""AI 대화가 앱 자체를 알고 부리게 하는 부분.

- GUIDE: 기능마다 어디에 있고 어떻게 쓰는지. AI는 제목만 고르고 글은 여기 적힌 것이 그대로 나간다(AI가 사용법을 지어내지 않게).
- 명령: 화면의 단추가 하는 일을 말로 시킨다. AI가 고른 명령을 여기서 안전한 꼴로 정리하고, 실행은 score.js의 ttDo가
  단추와 같은 함수로 한다. 그래서 되돌리기와 막는 조건이 단추를 누른 것과 같다.
"""
from __future__ import annotations

import re

from .ai_edit import _match_track, _num
from .mix_ai import WISHES
from .separate import STEM_KO

# 제목: (알아듣는 데 쓰는 짧은 풀이, 사용자에게 보일 글, 말로 여는 자리 또는 "")
GUIDE: dict[str, tuple[str, str, str]] = {
    "곡 열기": ("음원 파일·링크 넣기, 처음 시작", "'곡 열기' 화면에서 파일을 끌어 놓거나 링크를 넣고 '불러오기'를 누른 뒤 '트랙으로 나누기'를 누르세요. 편집 화면에서는 왼쪽 위의 < 단추를 누르면 그 화면으로 돌아가요.", ""),
    "작업 다시 열기·지우기": ("저장된 작업 열기, 삭제", "'곡 열기' 화면의 최근 작업에서 줄을 두 번 누르거나 ⋯에서 열어요. 지우기도 ⋯에 있고, 작업을 지우면 되돌릴 수 없어요.", ""),
    "트랙 구성 바꾸기": ("따로 둘 악기 다시 고르기", "오른쪽 '작업' 칸의 '나누기'에서 따로 둘 악기를 고르고 '이 구성으로 다시 만들기'를 누르세요. 분리를 다시 하지 않아 금방 끝나지만 볼륨과 음표 편집은 처음으로 돌아가요.", "split"),
    "한 트랙 더 나누기": ("섞인 악기, 신디 여러 개를 다시 분리, 조각 합치기", "트랙을 고르고 오른쪽 '작업' 칸의 '나누기'에서 방법을 고른 뒤 '나누기'를 누르세요. 선율별로, AI로 다시 분리하기, 비슷한 소리끼리, 예시를 들려주고 뽑기가 있어요. 별로면 '나뉜 조각 합치기'로 되돌려요.", "split"),
    "재생과 반복": ("듣기, 멈춤, 구간 반복, 재생 위치", "맨 위의 재생 단추나 스페이스로 듣고 멈춰요. 반복 단추(C)를 켜고 트랙 위쪽의 마디 줄을 끌면 그 구간만 되풀이해요. 마디 줄이나 빈 곳을 누르면 그 자리로 가요.", ""),
    "볼륨·좌우·끄기": ("볼륨, 팬, 뮤트, 솔로", "트랙 이름 옆의 M은 끄기, S는 이것만 듣기예요. 트랙 이름을 누르면 설정 칸에서 볼륨과 좌우를 바꿀 수 있어요. 여러 트랙을 고르면 함께 바뀌어요.", "track"),
    "트랙 이름·색·순서": ("이름 바꾸기, 색, 위아래로 옮기기", "트랙을 고르면 설정 칸에 이름과 색이 나와요. 순서는 트랙 메뉴나 트랙 이름을 오른쪽 클릭(폰은 길게 누르기)해서 바꿔요.", "track"),
    "트랙 복제·합치기·지우기": ("트랙 복사, 하나로 합치기, 삭제", "트랙을 고른 뒤 '트랙' 메뉴에서 해요. 트랙 이름을 오른쪽 클릭하거나 길게 눌러도 나와요. 모두 되돌릴 수 있어요.", ""),
    "새 악기 트랙": ("빈 트랙 만들어 직접 연주 넣기, MIDI 불러오기", "'트랙' 메뉴의 '새 악기 트랙'을 누르고 '음 넣기'로 음표를 넣어요. MIDI 파일은 '파일' 메뉴의 'MIDI 불러오기'로 넣어요.", ""),
    "악기 바꾸기": ("트랙 소리를 피아노 같은 다른 악기로 연주", "트랙을 고르고 설정 칸의 '소리'에서 악기를 고르세요. 음표만 연주하고 원래 소리는 섞지 않아요. '원래 소리 그대로'를 고르면 돌아와요. 드럼은 킥·스네어마다 소리를 바꿀 수 있어요.", "track"),
    "내 소리 넣기": ("내 녹음·샘플을 악기나 드럼 소리로 쓰기", "'트랙' 메뉴의 '내 소리 넣기'에서 한 음이나 한 번 친 소리 파일(20초까지)을 고르면 악기 목록에 생겨요.", ""),
    "원본과 악기 바꿔 듣기": ("원래 소리와 바꾼 악기 비교", "악기로 바꾼 트랙이 있으면 맨 위에 '원본'과 '악기' 단추가 나와요. 단축키는 A예요. 내보낼 때는 고른 악기 소리가 들어가요.", ""),
    "음표 고르기": ("음표 선택, 여러 개 고르기", "아래 음표 칸에서 음표를 누르세요. 여러 개는 마우스로 네모를 그리거나, 폰에서는 '끌어서 고르기'를 켜고 끌어요. Ctrl+A는 모두 고르기, Esc는 풀기예요.", "notes"),
    "음표 고치기": ("음 높이·위치·길이·세기 바꾸기, 음 지우기", "트랙을 하나 고르면 아래에 음표가 크게 나와요. 고른 음을 끌면 높이와 위치가, 오른쪽 끝을 끌면 길이가 바뀌어요. 음표를 고르면 나오는 칸에 값을 적거나 −·＋로 바꿀 수도 있어요. Delete는 지우기예요.", "notes"),
    "음표를 다른 트랙으로 옮기기": ("음표 트랙 이동", "음표를 고르면 나오는 칸에서 옮길 트랙을 고르고 '옮기기'를 누르세요. 그 음의 소리도 함께 옮겨 가요.", "notes"),
    "음 넣기": ("새 음표 추가", "'음 넣기'를 켜고 아래 음표 칸에서 넣을 자리를 누르세요. 그 트랙에서 뽑은 소리로 들어가요. 다 넣었으면 다시 눌러 끄세요.", "notes"),
    "박자에 맞추기": ("퀀타이즈, 음표를 박에 정렬", "음표를 고르면 나오는 칸에서 맞출 박자와 세기를 고르고 '맞추기'를 누르세요. 노래처럼 이어지는 소리는 '늘여서 맞추기'가 좋아요.", "notes"),
    "음정 고치기": ("노래 음정 보정, 튠, 떨림", "음표를 고른 뒤 '반음에 맞추기'를 누르면 가장 가까운 음에 맞고, −10·＋10은 조금씩 옮기고, '떨림 줄이기'는 흔들림을 절반으로 줄여요.", "notes"),
    "음표 듣기": ("음표 누르면 나는 소리", "음표를 누르면 그 자리의 트랙 소리가 나요. 음표 칸 위에서 그 음만 듣거나 소리가 나지 않게 바꿀 수 있어요.", "notes"),
    "노트 새로 찾기": ("음표를 처음부터 다시 찾기, 놓친 음", "'트랙' 메뉴의 '노트 새로 찾기'예요. 몇 분 걸리고, 음표에 한 편집은 사라지며 되돌릴 수 없어요.", ""),
    "새어 든 소리 치우기": ("다른 악기 소리가 섞여 들림", "'트랙' 메뉴의 '새어 든 소리 치우기'가 쉬는 트랙에 남은 다른 악기 소리를 제 트랙으로 옮겨요. 되돌릴 수 있어요.", ""),
    "섞인 소리 옮기기": ("함께 연주하는 동안 다른 악기가 섞여 들림", "트랙을 고르고 '트랙' 메뉴나 트랙 이름의 오른쪽 클릭에서 '섞인 소리 옮기기…'를 누른 뒤 보낼 트랙을 골라요. 소리와 음표가 함께 가요. 저에게 말로 시켜도 돼요.", ""),
    "오선 악보": ("악보 보기, 오선지", "아래 칸의 '악보'를 누르세요. 고른 트랙만, 고르지 않으면 모두 나와요. 보기만 되고, 고치는 것은 '음표'에서 해요. 악보 파일은 내보낼 때 '음표도'를 켜면 나와요.", "sheet"),
    "효과": ("리버브, 메아리, 컴프레서, EQ 음색", "트랙을 고르고 아래 칸의 '효과'를 누르세요. 음색(EQ), 컴프레서, 메아리(딜레이), 울림(리버브)이 있어요. 원래 소리는 그대로 남아요.", "fx"),
    "자동화": ("볼륨이나 좌우가 시간에 따라 변하게 그리기", "아래 칸의 '효과'에서 '볼륨 그리기'나 '좌우 그리기'를 켜고 그 트랙 줄을 누르면 점이 생겨요. 트랙을 하나만 골랐을 때 돼요.", "fx"),
    "박자·빠르기 고치기": ("BPM이 두 배·절반으로 잡힘, 3박자, 마디 첫 박", "오른쪽 '박자·화음' 칸에서 고쳐요. 맨 위의 빠르기나 박자를 눌러도 열려요. 소리는 그대로이고 박 자리만 바뀌어요.", "beats"),
    "화음 고치기": ("코드 이름 바꾸기", "트랙 위쪽의 화음 줄을 누르고 오른쪽 '박자·화음' 칸에서 근음과 종류를 고르세요.", "beats"),
    "구간 편집": ("곡 구조, 구간 빼기·반복·복사·옮기기", "반복 단추를 켜고 마디 줄을 끌어 구간을 고른 뒤 오른쪽 '구간' 칸에서 빼기, 한 번 더, 복사, 오려 두기를 해요. 곡 전체나 고른 트랙만 고칠 수 있어요.", "parts"),
    "구간 표시": ("후렴·절 이름표", "오른쪽 '구간' 칸에서 이름을 적어 재생 위치에 표시를 달아요. '비슷한 구간 찾기'는 추측이라 틀릴 수 있어요.", "parts"),
    "루프·샘플 넣기": ("루프 파일, 내 샘플 찾아 넣기", "루프 파일은 오른쪽 '구간' 칸의 '루프 파일 넣기'로 박자에 맞춰 들어가요. 오른쪽 '작업' 칸의 '샘플'에서는 내 샘플 폴더에서 비슷한 소리를 찾아 넣어요.", "samples"),
    "곡 정보": ("BPM·키·음량 보는 곳", "오른쪽 '작업' 칸의 '곡 정보'에서 봐요. 저에게 \"BPM이랑 키 알려 줘\"라고 물어도 돼요.", "info"),
    "내보내기": ("저장, mp3·wav·MIDI·DAW 프로젝트 파일 받기", "'파일' 메뉴의 '내보내기'나 오른쪽 '작업' 칸의 '내보내기'예요. 완성본, 트랙별 파일, 음표(MIDI·악보), DAW 프로젝트를 받을 수 있어요.", "export"),
    "일부만 내보내기": ("구간만 저장", "반복으로 구간을 고른 뒤 '파일' 메뉴의 '반복 구간만'을 누르고 내보내세요. '곡 전체'를 누르면 돌아와요.", "export"),
    "높이·빠르기 바꿔 내보내기": ("키 조절, 템포, 페이드", "'내보내기' 칸의 '바꿔서 내보내기'에 페이드, 피치, 템포가 있어요. 내보낸 파일에만 들어가고 화면에서 재생할 때는 들리지 않아요.", "export"),
    "되돌리기": ("실행 취소, 다시 하기", "맨 위의 되돌리기 단추나 Ctrl+Z예요. 다시 하기는 Ctrl+Y예요. 음표 편집은 최근 10번까지(긴 곡은 더 적게) 돌아가고, 끄기와 이것만은 빠져요.", ""),
    "저장": ("작업 저장, 껐다 켜도 남는지", "따로 저장하지 않아도 바꿀 때마다 저장돼요. 앱을 껐다 켜도 최근 작업에서 그대로 열려요.", ""),
    "단축키": ("키보드, 손가락 동작", "스페이스 재생, C 반복, A 원본·악기, I 설정 칸, E 음표 칸, +− 확대, ←→ 2초 이동이에요. 오른쪽 위 자판 단추에 모두 나와요.", "keys"),
    "화면 구성·확대": ("어디에 무엇이 있나, 확대 축소", "맨 위는 메뉴와 재생, 왼쪽은 고른 트랙의 설정, 가운데는 트랙, 아래는 음표·악보·효과, 오른쪽은 구간·박자·작업·AI예요. 폰과 접은 폴드는 탭으로 하나씩 봐요. 확대는 + 단추나 두 손가락으로 해요.", ""),
    "폰·태블릿에서 쓰기": ("아이패드, 폴드, 휴대폰으로 접속", "PC와 기기에 Tailscale을 깔고 PC의 주소로 들어와요. 순서는 README의 안내에 있어요. 소리 계산은 PC가 하므로 PC가 켜져 있어야 해요.", ""),
    "곡 만들기": ("새 노래 생성", "'추가 기능' 화면의 '곡 만들기'예요. 따로 설치해야 쓸 수 있어요. 스타일과 가사, 길이를 정해요.", ""),
    "AI에게 시킬 수 있는 일": ("너 뭐 할 수 있어, 도움말", "맡겨 보세요: \"신스에 섞인 보컬을 보컬로 옮겨 줘\", \"보컬이 묻혀\", \"믹스 어디가 문제야?\", \"1분으로 줄여 줘\", \"기타 연주 다듬어 줘\". 곡을 재고 고친 뒤 무엇을 했는지 적어요. 볼륨·효과·악기 바꾸기, 음표와 박자·화음 고치기, 구간 편집, 트랙 나누기·합치기·지우기, 재생과 되돌리기, 내보내기, 곡 분석, 작업 열기를 말로 시킬 수 있어요. 예: \"드럼 박자 맞춰 줘\", \"5마디부터 8마디까지 빼 줘\". 이런 일은 '적용'을 눌러야 실행돼요. 모두 \"되돌려\"로 되돌릴 수 있어요.", ""),
}

OPENS = {"tracks": "트랙 화면", "notes": "음표 칸", "sheet": "오선 악보", "fx": "효과 칸", "track": "트랙 설정", "parts": "구간 칸", "beats": "박자·화음 칸",
         "split": "나누기", "info": "곡 정보", "samples": "샘플", "export": "내보내기", "keys": "단축키"}
FX_KINDS = {"reverb": "울림(리버브)", "echo": "메아리", "comp": "컴프레서", "low": "저음", "mid": "가운데 음", "high": "고음", "cut": "저음 자르기", "all": "모든 효과"}
AMOUNTS = {"약하게": 0.5, "보통": 1.0, "강하게": 1.7, "더": "+", "덜": "-", "끄기": 0.0}
# '보통'의 값. 정답이 있는 값이 아니라 처음 걸어 볼 만한 크기로 정했다(화면의 손잡이로 고칠 수 있다)
FX_MID = {"reverb": {"verb": 0.3}, "echo": {"echo": 0.3}, "comp": {"thr": -18, "make": 3}, "low": {"low": 4}, "mid": {"mid": 4}, "high": {"high": 4}, "cut": {"cut": 100}}
FX_TOP = {"verb": (0, 1), "echo": (0, 1), "thr": (-60, 0), "make": (0, 24), "low": (-15, 15), "mid": (-15, 15), "high": (-15, 15), "cut": (0, 400)}
BEATS = {"double": "빠르기를 두 배로", "half": "빠르기를 절반으로", "steady": "박을 고르게", "fine": "박을 소리에 맞추기", "found": "처음 찾은 박으로",
         "meter": "한 마디의 박 수", "first": "지금 자리를 마디 첫 박으로", "earlier": "모든 박을 조금 앞으로", "later": "모든 박을 조금 뒤로"}
PARTS = {"cut": "빼고 당겨 붙이기", "silence": "소리 비우기", "repeat": "바로 뒤에 한 번 더", "copy": "복사해 붙이기", "move": "옮기기", "blank": "앞에 빈 자리 넣기"}
NOTES = {"snap": "박자에 맞추기", "pitch": "높이 바꾸기", "shift": "앞뒤로 옮기기", "length": "길이 바꾸기", "loud": "세기 바꾸기", "erase": "지우기", "move": "다른 트랙으로 옮기기",
         "chord": "화음에 맞추기", "tune": "음정을 반음에 맞추기", "vibrato": "떨림 줄이기", "legato": "다음 음까지 잇기", "select": "고르기"}
VALUED = ("pitch", "shift", "length", "loud")
TRACKS = {"rename": "이름 바꾸기", "copy": "복제", "delete": "지우기", "merge": "하나로 합치기", "up": "위로", "down": "아래로", "new": "새 악기 트랙 만들기"}
PLAYS = {"play": "재생", "pause": "멈춤", "stop": "정지하고 처음으로", "seek": "재생 위치 옮기기", "loop": "구간 반복", "unloop": "반복 끄기", "original": "원본 소리로 듣기", "instrument": "악기 소리로 듣기"}
SPLITS = {"lines": "선율(악기)별로", "ai": "AI로 다시 분리하기", "similar": "비슷한 소리끼리", "roles": "음 높낮이·길이로", "join": "나뉜 조각 합치기"}
MAKES = {"clean": "새어 든 소리 치우기", "again": "노트 새로 찾기 (음표 편집이 사라지고 되돌릴 수 없어요)", "marks": "비슷한 구간 찾아 표시하기", "mark": "재생 위치에 표시 달기",
         "export": "내보내기", "similar": "고른 트랙과 비슷한 샘플 찾기", "suggest": "곡에 어울리는 샘플 찾기"}
# AI에게는 부호 대신 뜻이 드러나는 한국어를 고르게 한다. 작은 모델은 "떨림 줄여 줘"를 듣고 vibrato가 아니라 tune을, "반복 그만"에 unloop가 아니라 stop을 골랐다
# (처음 보는 지시 38개에서 28개, 2027-01-02). 답은 _codes가 부호로 되돌린다
SAY = {
    "cmd": {"fx": "효과", "voice": "악기 바꾸기", "mix": "볼륨·좌우·끄기", "beats": "박자 고치기", "chord": "화음 이름 바꾸기", "part": "구간 편집", "notes": "음표 고치기", "track": "트랙 관리",
            "give": "섞인 소리를 제 트랙으로 옮기기", "balance": "믹스 진단하고 고치기", "shorten": "곡 길이 줄이기", "polish": "연주 다듬기", "split": "트랙 더 나누기", "play": "듣기", "history": "되돌리기", "open": "화면 열기", "make": "작업"},
    "kind": {"reverb": "울림(리버브·공간감)", "echo": "메아리(딜레이·에코)", "comp": "컴프레서", "low": "저음", "mid": "가운데 음", "high": "고음", "cut": "웅웅거리는 저음 자르기", "all": "모든 효과"},
    "beats": {"half": "BPM 숫자를 절반으로", "double": "BPM 숫자를 두 배로", "steady": "고르게 펴기", "fine": "소리에 맞추기", "found": "처음 찾은 박으로",
              "meter": "몇 박자인지 바꾸기", "first": "여기를 첫 박으로", "earlier": "앞으로 당기기", "later": "뒤로 밀기"},
    "part": {"cut": "잘라 내고 당기기", "silence": "소리만 비우기", "repeat": "이어서 더 넣기", "copy": "복사해 붙이기", "move": "옮기기", "blank": "빈 자리 넣기"},
    "notes": {"snap": "박자에 맞추기", "pitch": "높이 올리기·내리기", "shift": "앞으로·뒤로 밀기", "length": "길이 바꾸기", "loud": "세기 바꾸기", "erase": "지우기", "move": "트랙 옮기기",
              "chord": "코드에 맞는 음으로", "tune": "음정 맞추기", "vibrato": "떨림 줄이기", "legato": "다음 음까지 잇기", "select": "고르기만 하기"},
    "track": {"rename": "이름 바꾸기", "copy": "복제", "delete": "트랙 삭제", "merge": "하나로 합치기", "up": "위로 올리기", "down": "아래로 내리기", "new": "새 악기 트랙 만들기"},
    "split": {"lines": "선율별로", "ai": "섞인 다른 악기 떼어 내기", "similar": "비슷한 소리끼리", "roles": "음 높낮이로", "join": "나눈 조각 도로 합치기"},
    "play": {"play": "재생", "pause": "멈춤", "stop": "정지하고 처음으로", "seek": "그 자리로 가기", "loop": "반복 켜기", "unloop": "반복 끄기", "original": "원본 소리로 듣기", "instrument": "바꾼 악기 소리로 듣기"},
    "history": {"undo": "되돌리기", "redo": "다시 하기"},
    "balance": {"fix": "고치기", "tell": "문제만 알려 주기"},
    "where": {"tracks": "트랙 화면", "notes": "음표", "sheet": "오선 악보", "fx": "효과", "track": "트랙 설정", "parts": "구간 편집", "beats": "박자·화음", "split": "나누기", "info": "곡 정보", "samples": "샘플", "export": "내보내기", "keys": "단축키"},
    "make": {"export": "파일로 내보내기·저장", "clean": "새어 든 소리 치우기", "again": "음표 처음부터 다시 찾기", "marks": "비슷한 구간 찾기", "mark": "여기에 이름표 달기", "similar": "고른 트랙과 비슷한 샘플 찾기", "suggest": "곡에 어울리는 샘플 찾기"},
}


def _codes(step: dict) -> dict:
    """AI가 한국어로 고른 것을 부호로. 이미 부호면 그대로 둔다."""
    back = lambda name, v: next((k for k, t in SAY[name].items() if t == v), v)  # noqa: E731
    out = {**step, "cmd": back("cmd", step.get("cmd"))}
    for field, name in (("how", out["cmd"]), ("kind", "kind"), ("where", "where"), ("way", "split")):
        if field in out and name in SAY:
            out[field] = back(name, out[field])
    return out


TASKS = ("give", "balance", "shorten", "polish")   # 재고 판단해서 여러 곳을 고치는 일(tasks.py). 되돌릴 수 있으니 시키면 바로 한다
EVERY, AUTO = "모든 트랙", "알아서 살피기"
AT_ONCE = {"play", "history", "open"}  # 듣기·되돌리기·화면 열기는 묻지 않고 바로 한다
_INT, _NUM = {"type": "integer"}, {"type": "number"}
_obj = lambda props, *need: {"type": "object", "properties": props, "required": list(need or props), "additionalProperties": False}  # noqa: E731
BARS, SECS = _obj({"from_bar": _INT, "to_bar": _INT}), _obj({"from_sec": _NUM, "to_sec": _NUM})
FROM = [_obj({"from_bar": _INT}), _obj({"from_sec": _NUM})]
HERE, WHOLE = {"type": "string", "enum": ["고른 곳"]}, {"type": "string", "enum": ["전체"]}
# 구간은 빠뜨리지 못하게 반드시 적는다. 없어도 되는 칸이면 "10초부터 20초까지"를 듣고도 비워 둔다(2027-01-02, gemma4:e4b로 확인)
RANGE, TO = {"anyOf": [BARS, SECS, *FROM, HERE]}, {"anyOf": [_obj({"bar": _INT}), _obj({"sec": _NUM}), HERE]}
CHORD = re.compile(r"^([A-G][#b]?)(m7b5|7sus4|maj7|dim7|sus4|sus2|dim|aug|m7|m6|m|7|6)?$")
MAX_STEPS = 6


def step_schemas(tracks: list[str]) -> list[dict]:
    """명령마다 꼭 있어야 하는 값을 적게 하는 답 형식."""
    some = {"type": "array", "minItems": 1, "maxItems": 15, "items": {"type": "string", "enum": tracks}}
    num, text, some_notes = _NUM, {"type": "string"}, {"anyOf": [WHOLE, BARS, SECS, *FROM, HERE]}
    one = lambda name, pick=None: {"type": "string", "enum": [t for k, t in SAY[name].items() if pick is None or k in pick]}  # noqa: E731
    rest = lambda name, *skip: one(name, [k for k in SAY[name] if k not in skip])  # noqa: E731

    def shape(cmd: str, need: dict, more: dict | None = None) -> dict:
        return {"type": "object", "properties": {"cmd": one("cmd", [cmd]), **need, **(more or {})}, "required": ["cmd", *need], "additionalProperties": False}
    return [
        shape("fx", {"tracks": some, "kind": one("kind"), "amount": {"type": "string", "enum": list(AMOUNTS)}}, {"db": num}),
        shape("voice", {"tracks": some, "voice": text}),
        shape("mix", {"tracks": some}, {"gain_change_db": num, "gain_db": num, "pan": num, "mute": {"type": "boolean"}, "solo": {"type": "boolean"}}),
        shape("beats", {"how": rest("beats", "meter")}),
        shape("beats", {"how": one("beats", ["meter"]), "value": num}),
        shape("chord", {"range": RANGE, "name": text}),
        shape("part", {"how": one("part", ["cut", "silence", "blank"]), "range": RANGE}, {"tracks": some}),
        shape("part", {"how": one("part", ["repeat"]), "range": RANGE, "times": _INT}, {"tracks": some}),
        shape("part", {"how": one("part", ["copy", "move"]), "range": RANGE, "to": TO}, {"times": _INT, "tracks": some}),
        shape("notes", {"how": rest("notes", *VALUED, "move"), "range": some_notes}, {"tracks": some}),
        shape("notes", {"how": one("notes", VALUED), "range": some_notes, "value": num}, {"tracks": some}),
        shape("notes", {"how": one("notes", ["move"]), "range": some_notes, "to": {"type": "string", "enum": tracks}}, {"tracks": some}),
        shape("track", {"how": rest("track", "rename", "new"), "tracks": some}),
        shape("track", {"how": one("track", ["rename"]), "tracks": {**some, "maxItems": 1}, "name": text}),
        shape("track", {"how": one("track", ["new"])}),
        shape("give", {"from": {"anyOf": [some, {"type": "string", "enum": [EVERY]}]}, "to": {"type": "string", "enum": tracks}}),
        shape("balance", {"how": one("balance"), "want": {"type": "array", "minItems": 1, "maxItems": 4, "items": {"type": "string", "enum": [AUTO, *(w[2] for w in WISHES.values())]}}}),
        shape("shorten", {"seconds": num}),
        shape("polish", {}, {"tracks": some}),
        shape("split", {"track": {"type": "string", "enum": tracks}, "way": one("split")}),
        shape("play", {"how": rest("play", "seek", "loop")}),
        shape("play", {"how": one("play", ["play", "seek"]), "range": {"anyOf": [*FROM, BARS, SECS]}}),
        shape("play", {"how": one("play", ["loop"]), "range": RANGE}),
        shape("history", {"how": one("history"), "times": _INT}),
        shape("open", {"where": one("where")}, {"tracks": some}),
        shape("make", {"how": rest("make", "mark", "export")}),
        shape("make", {"how": one("make", ["mark"]), "name": text}),
        shape("make", {"how": one("make", ["export"])}, {"format": {"type": "string", "enum": ["wav", "wav16", "flac", "mp3"]}}),
    ]


RULES = """- 앱의 기능이 어디 있는지, 어떻게 쓰는지, 되는지 **묻는다**("~법", "어떻게", "어디", "~할 수 있어?", "~돼?") → "help". 하는 일을 말하더라도 방법을 묻는 것이면 help다. help.topics에 아래 제목 가운데 맞는 것 1~2개. 사용법을 네가 지어내거나 "그런 기능은 없다"고 하지 않는다.
  제목: TOPICS
- 앱의 기능을 **시킨다**("~해 줘", "~해", "~그만", "여기가 ~야", "~창 열어/띄워") → "do". do는 명령 목록이고 말한 순서대로 적는다. how는 말한 뜻과 가장 가까운 것을 고른다.
  트랙의 볼륨·좌우·끄기·이것만 듣기만 시키면 do가 아니라 "edit"이다("드럼만 들려줘"도 edit의 solo). 다른 명령과 함께 시키면 do 안에 "볼륨·좌우·끄기"로 적는다.
  range는 구간이다. 마디를 말하면 from_bar와 to_bar(끝 마디 포함, "3마디만" = 3과 3, "맨 앞 2마디" = 1과 2), 시간을 말하면 초로 from_sec와 to_sec, 시작만 말하면 from만. "여기", "이 구간", "고른 음"처럼 화면에서 고른 것이거나 구간을 말하지 않았으면 "고른 곳". 음표를 트랙만 말하고 시켰으면 "전체".
  구간을 말하며 소리를 없애라고 하면 트랙 끄기가 아니라 구간 편집의 "소리만 비우기"와 tracks다.
  효과: 걸기·빼기·줄이기·키우기 모두. amount는 말이 없으면 "보통", 지금보다 세게는 "더", 줄이면 "덜", 빼면 "끄기". "고음 3dB 깎아"처럼 저음·고음의 수를 말했으면 db에(줄이면 음수). 효과 이름을 말했으면 볼륨(edit)이 아니라 효과다.
  악기 바꾸기: voice에 악기 한글 이름, 되돌리면 "원래 소리".
  박자 고치기: 곡의 소리를 빠르게 하는 tempo와 다르다. 나온 BPM이 실제보다 크면 "BPM 숫자를 절반으로", 작으면 "BPM 숫자를 두 배로". "3박자야·왈츠야"는 "몇 박자인지 바꾸기"와 value 3. 음표를 박에 맞추는 것은 음표 고치기의 "박자에 맞추기"다.
  음표 고치기: value는 높이면 반음 수(한 옥타브 12, 내리면 음수), 앞뒤·길이면 박 수, 세기면 dB. to는 옮길 트랙.
  트랙 관리: "트랙 지워/삭제해"만 트랙 삭제다. "빼/꺼/없애"는 끄기(mute)다.
  섞인 소리를 제 트랙으로 옮기기: 한 트랙에 다른 악기가 섞여 있으니 가려내 그 악기의 트랙으로 보내라는 것. from은 섞여 있는 트랙(말이 없으면 "모든 트랙"), to는 그 소리가 있어야 할 트랙. 트랙을 통째로 합치는 것(하나로 합치기)이나 고른 음만 옮기는 것과 다르다.
  믹스 진단하고 고치기: dB나 효과 이름 없이 **소리가 어떻다고 불평하거나**("묻혀", "답답해", "시끄러워", "약해") 믹스를 알아서 다듬어 달라고 할 때. want에 불평과 맞는 것, 없으면 "알아서 살피기". 어떤 소리가 안 들려·묻혀·가려 = 그 소리가 묻히거나 약한 것("노래"는 보컬), 쏴·찌르다·따갑다·귀가 아파 = "날카롭고 귀가 아픔", 웅웅·벙벙·답답 = "답답하고 웅웅거림", 먹먹·어두움 = "먹먹하고 어두움". 고치라는 말 없이 어디가 문제인지만 물으면 "문제만 알려 주기".
  연주 다듬기: 박자가 튀는 음만 찾아 고치라는 것("연주가 서툰데 다듬어 줘", "박자 나간 음만 고쳐"). 트랙을 말하지 않았으면 tracks를 적지 않는다. 믹스(소리 크기·음색)를 다듬는 것은 "믹스 진단하고 고치기"고, 트랙의 음을 **모두** 박자나 음정에 맞추라면 음표 고치기, 박(메트로놈) 간격이 들쭉날쭉하다면 박자 고치기의 "고르게 펴기"다.
  곡 길이 줄이기: "1분으로 줄여 줘", "30초짜리로 만들어"처럼 곡 전체를 말한 길이로 맞추는 것. seconds는 초(1분 = 60). 어느 구간을 빼라고 말하면 구간 편집이고, 빨리 재생해 달라면 tempo다.
  트랙 더 나누기: 이미 있는 트랙 하나를 나눈다. 곡 전체를 악기로 나누는 것은 separate다."""
RULES = RULES.replace("TOPICS", ", ".join(f"{k}({v[0]})" for k, v in GUIDE.items()))
# 답 형식은 AI에게 보이지 않는다. 고를 말을 적어 주지 않으면 첫 글자가 비슷한 엉뚱한 것을 고른다("음정 맞추기" → "음 지우기")
RULES += "\n  cmd: " + " | ".join(SAY["cmd"].values())
RULES += "\n  cmd마다 고를 수 있는 how(적힌 그대로 쓴다):\n" + "\n".join(f"    {SAY['cmd'][c]}: " + " | ".join(SAY[c].values()) for c in ("beats", "part", "notes", "track", "play", "history", "make", "balance"))
RULES += "\n    효과(kind): " + " | ".join(SAY["kind"].values()) + "\n    화면 열기(where): " + " | ".join(SAY["where"].values()) + "\n    트랙 더 나누기(way): " + " | ".join(SAY["split"].values())
RULES += "\n    믹스 진단하고 고치기(want): " + " | ".join([AUTO, *(w[2] for w in WISHES.values())])

EXAMPLES = [
    ("뭘 시키면 돼?", {"action": "help", "reply": "", "help": {"topics": ["AI에게 시킬 수 있는 일"]}}),
    ("신스 빼 줘", {"action": "edit", "reply": "신스를 끌게요. 적용을 누르면 반영돼요.", "edit": {"scope": "트랙", "summary": "신스 끄기", "tracks": {"synth": {"mute": True}}}}),
    ("베이스만 틀어 줘", {"action": "edit", "reply": "베이스만 들리게 할게요. 적용을 누르면 반영돼요.", "edit": {"scope": "트랙", "summary": "베이스 이것만", "tracks": {"bass": {"solo": True}}}}),
    ("빠르기 1.1배로 하고 건반은 없애", {"action": "edit", "reply": "빠르기를 1.1배로 하고 건반을 끌게요. 적용을 누르면 반영돼요.", "edit": {"scope": "트랙", "summary": "건반 끄기, 빠르기 1.1배", "tracks": {"keys": {"mute": True}}, "tempo": 1.1}}),
    ("기타 메아리 없애 줘", {"action": "do", "reply": "기타의 메아리를 끌게요. 적용을 누르면 반영돼요.", "do": [{"cmd": "효과", "tracks": ["guitar"], "kind": "메아리(딜레이·에코)", "amount": "끄기"}]}),
    ("음표는 어디서 고쳐?", {"action": "help", "reply": "", "help": {"topics": ["음표 고치기"]}}),
    ("보컬 좀 더 울리게 하고 악보 보여 줘", {"action": "do", "reply": "보컬의 울림을 더하고 악보를 열게요. 적용을 누르면 반영돼요.", "do": [{"cmd": "효과", "tracks": ["vocals"], "kind": "울림(리버브·공간감)", "amount": "더"}, {"cmd": "화면 열기", "where": "오선 악보"}]}),
    ("9마디에서 12마디까지 지우고 당겨", {"action": "do", "reply": "9~12마디를 빼고 당겨 붙일게요. 적용을 누르면 반영돼요.", "do": [{"cmd": "구간 편집", "how": "잘라 내고 당기기", "range": {"from_bar": 9, "to_bar": 12}}]}),
    ("베이스 음 한 옥타브 내려", {"action": "do", "reply": "베이스의 음을 한 옥타브 내릴게요. 적용을 누르면 반영돼요.", "do": [{"cmd": "음표 고치기", "how": "높이 올리기·내리기", "range": "전체", "value": -12, "tracks": ["bass"]}]}),
    ("드럼 이름 비트로 고쳐 줘", {"action": "do", "reply": "드럼 트랙의 이름을 바꿀게요. 적용을 누르면 반영돼요.", "do": [{"cmd": "트랙 관리", "how": "이름 바꾸기", "tracks": ["drums"], "name": "비트"}]}),
    ("wav로 저장해", {"action": "do", "reply": "WAV로 내보낼게요. 적용을 누르면 반영돼요.", "do": [{"cmd": "작업", "how": "파일로 내보내기·저장", "format": "wav"}]}),
    ("30초에서 40초까지 오려서 1분 자리로 옮겨", {"action": "do", "reply": "0:30~0:40을 1:00으로 옮길게요. 적용을 누르면 반영돼요.", "do": [{"cmd": "구간 편집", "how": "옮기기", "range": {"from_sec": 30, "to_sec": 40}, "to": {"sec": 60}}]}),
    ("2분 10초부터 들려줘", {"action": "do", "reply": "2:10부터 재생할게요.", "do": [{"cmd": "듣기", "how": "재생", "range": {"from_sec": 130}}]}),
    ("건반 트랙 지워 버려", {"action": "do", "reply": "건반 트랙을 지울게요. 적용을 누르면 반영돼요.", "do": [{"cmd": "트랙 관리", "how": "트랙 삭제", "tracks": ["keys"]}]}),
    ("드럼 트랙 안에 다른 악기가 섞였어, 더 쪼개 줘", {"action": "do", "reply": "드럼 트랙을 다시 나눌게요. 적용을 누르면 반영돼요.", "do": [{"cmd": "트랙 더 나누기", "track": "drums", "way": "섞인 다른 악기 떼어 내기"}]}),
    ("방금 한 거 취소", {"action": "do", "reply": "되돌릴게요.", "do": [{"cmd": "되돌리기", "how": "되돌리기", "times": 1}]}),
    ("보컬 트랙을 더 쪼개는 방법은?", {"action": "help", "reply": "", "help": {"topics": ["한 트랙 더 나누기"]}}),
    ("BPM이 반밖에 안 되게 나와, 맞게 해 줘", {"action": "do", "reply": "빠르기를 두 배로 고칠게요. 적용을 누르면 반영돼요.", "do": [{"cmd": "박자 고치기", "how": "BPM 숫자를 두 배로"}]}),
    ("기타 트랙에 피아노 소리가 섞였어. 골라서 건반으로 보내 줘", {"action": "do", "reply": "기타에 섞인 건반 소리를 찾아 음표와 함께 옮길게요.", "do": [{"cmd": "섞인 소리를 제 트랙으로 옮기기", "from": ["guitar"], "to": "keys"}]}),
    ("베이스가 너무 커서 정신없어", {"action": "do", "reply": "곡을 재 보고 베이스를 알맞게 줄일게요.", "do": [{"cmd": "믹스 진단하고 고치기", "how": "고치기", "want": ["베이스가 과함"]}]}),
    ("전체적으로 프로처럼 다듬어", {"action": "do", "reply": "곡을 재서 어긋난 곳을 고칠게요.", "do": [{"cmd": "믹스 진단하고 고치기", "how": "고치기", "want": ["알아서 살피기"]}]}),
    ("기타를 좀 못 쳤어, 이상한 데만 살짝 손봐 줘", {"action": "do", "reply": "기타에서 튀는 음만 찾아 고칠게요.", "do": [{"cmd": "연주 다듬기", "tracks": ["guitar"]}]}),
    ("쇼츠에 올리게 40초로 만들어 줘", {"action": "do", "reply": "자연스럽게 이어지는 자리를 골라 40초쯤으로 줄일게요.", "do": [{"cmd": "곡 길이 줄이기", "seconds": 40}]}),
    ("소리에서 이상한 데 있으면 짚어 줘", {"action": "do", "reply": "곡을 재서 어긋난 곳을 알려 드릴게요.", "do": [{"cmd": "믹스 진단하고 고치기", "how": "문제만 알려 주기", "want": ["알아서 살피기"]}]}),
]


def help_text(topics: list) -> str:
    """고른 제목의 글. 맞는 제목이 없으면 시킬 수 있는 일을 보여 준다."""
    found = [t for t in dict.fromkeys(str(x) for x in topics or []) if t in GUIDE][:3] or ["AI에게 시킬 수 있는 일"]
    return "\n\n".join(f"**{t}** — {GUIDE[t][1]}" + (f" \"{OPENS[GUIDE[t][2]]} 열어 줘\"라고 해도 돼요." if GUIDE[t][2] else "") for t in found)


def _span(step: dict) -> dict:
    """마디나 초로 말한 구간. 거꾸로 적었으면 바로잡는다. 화면에서 고른 곳이면 빈 것."""
    raw = step.get("range") if isinstance(step.get("range"), dict) else {}
    for a, b, low in (("from_bar", "to_bar", 1), ("from_sec", "to_sec", 0)):
        x, y = (_num(raw.get(k), low, 36000) if raw.get(k) is not None else None for k in (a, b))
        if x is None and y is None:
            continue
        x, y = (low if x is None else x), y
        if y is not None and y < x:
            x, y = y, x
        cast = int if low else float
        return {a: cast(x), **({b: cast(y)} if y is not None else {})}
    return {}


def match_voice(said: str, voices: dict[str, str]) -> str | None:
    """말한 악기와 가장 가까운 악기의 번호. voices: {번호: 화면 이름}. 원래 소리로 돌아가면 빈 글."""
    flat = lambda s: re.sub(r"[\W_]+", "", s).lower()  # noqa: E731
    want = flat(STEM_KO.get(said.strip().lower().replace(" ", "-"), said))  # 영어로 답해도(piano) 화면 이름으로 찾는다
    if not want:
        return None
    if want.startswith(("원래", "원본", "original")):
        return ""
    return next((k for k, n in voices.items() if flat(n) == want), None) or next((k for k, n in voices.items() if flat(n).startswith(want)), None) \
        or next((k for k, n in voices.items() if want in flat(n) or len(flat(n)) > 1 and flat(n) in want), None)


def fx_values(kind: str, amount, db: float | None, was: dict) -> dict[str, float]:
    """효과의 바뀐 뒤 값. was: 그 트랙에 지금 걸린 값. 걸려 있지 않은 효과를 '더'는 세게, '덜'은 약하게 거는 것으로 듣는다."""
    mid = FX_MID[kind] if kind != "all" else {k: 0 for f in FX_MID.values() for k in f}
    if kind in ("low", "mid", "high"):
        now = was.get(kind) or 0
        put = {kind: db if db else now + {"+": 2, "-": -2}[amount] if isinstance(amount, str) and now else mid[kind] * ({"+": 1, "-": -1}[amount] if isinstance(amount, str) else amount)}
    elif isinstance(amount, str) and any(was.get(k) for k in mid):
        put = {k: (was.get(k) or 0) * (1.5 if amount == "+" else .6) for k in mid}
    else:
        put = {k: v * ({"+": AMOUNTS["강하게"], "-": AMOUNTS["약하게"]}[amount] if isinstance(amount, str) else amount) for k, v in mid.items()}
    return {k: round(min(max(v, FX_TOP[k][0]), FX_TOP[k][1]), 2) + 0 for k, v in put.items()}


# 화면 이름이 사용자의 말에 이렇게 나온다
SCREENS = {"notes": "음표|노트|피아노 ?롤", "sheet": "악보|오선", "info": "곡 정보", "samples": "샘플", "export": "내보내", "keys": "단축키", "parts": "구간", "beats": "박자|화음|코드", "split": "나누기", "track": "트랙 설정", "fx": "효과"}


def screen_for(message: str) -> str | None:
    """"~ 열어/띄워/보여 줘"라고 시킨 화면. 시키는 말이 아니거나 화면 이름이 없으면 None"""
    if not re.search(r"(열어|띄워|보여) ?(줘|줄래|라|봐)?[.!]*$", message.strip()) or re.search(r"어떻게|방법|어디", message):
        return None
    return next((w for w, words in SCREENS.items() if re.search(words, message)), None)


def said_so(message: str, raw: list) -> list:
    """트랙 지우기와 노트 새로 찾기는 사용자가 그렇게 말했을 때만. AI는 "드럼 끄고"를 지우기로 적기도 한다(2027-01-02, gemma4:e4b로 확인)."""
    gone, anew = re.search(r"지우|지워|지운|삭제|제거|트랙\S* 없애", message), re.search(r"새로|다시|재분석|처음부터", message)
    out = []
    for s in raw if isinstance(raw, list) else []:
        s = _codes(s) if isinstance(s, dict) else s
        if isinstance(s, dict) and s.get("cmd") == "track" and s.get("how") == "delete" and not gone:
            s = {"cmd": "mix", "tracks": s.get("tracks"), "mute": True}
        if isinstance(s, dict) and s.get("cmd") == "make" and s.get("how") == "again" and not (anew and re.search(r"노트|음표|음", message)):
            continue
        if isinstance(s, dict) and s.get("cmd") == "notes" and s.get("how") == "erase" and not re.search(r"지우|지워|지운|삭제|제거|없애|빼|날려", message):
            s = {"cmd": "notes", "how": "?"}   # 못 알아들은 것으로 답한다
        out.append(s)
    return [as_written(message, s) if isinstance(s, dict) else s for s in out] if len(out) == 1 else out


COUNT = {"한": 1, "두": 2, "세": 3, "네": 4, "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9, "열": 10}


def _count(word: str | None) -> int:
    return COUNT.get(word or "한") or int(word)


def said_time(message: str) -> int | None:
    """시간을 한 번만 말했으면 그 초. 없거나 여러 번이면 None"""
    times = re.findall(r"(?:(\d+) ?분(?: ?(\d+) ?초| ?(반))?|(\d+) ?초)", message)
    if len(times) != 1:
        return None
    m, sec, half, only = times[0]
    return int(only) if only else int(m) * 60 + int(sec or 0) + (30 if half else 0)


def as_written(message: str, s: dict) -> dict:
    """글에 답이 그대로 적혀 있는 것은 AI가 적은 값 대신 글에서 읽는다(2027-01-02, gemma4:e4b가 자주 틀린 것들). 지시가 하나일 때만 부른다."""
    s, cmd, how, number = dict(s), s.get("cmd"), s.get("how"), r"(\d+|" + "|".join(COUNT) + r")? ?"
    if cmd == "notes" and how == "pitch":
        octave, half = re.search(number + "옥타브", message), re.search(number + "반음", message)
        if bool(octave) != bool(half) and not re.search(r"온음|칸", message):
            up = 12 * _count(octave[1]) if octave else _count(half[1])
            down = re.search(r"내려|내리|낮", message)
            if bool(down) != bool(re.search(r"올려|올리|높", message)):
                s["value"] = -up if down else up
    elif cmd == "beats" and how in ("half", "double"):
        said = [float(x) for x in re.findall(r"(?<![\d.])(\d{2,3}(?:\.\d+)?)(?![\d.])", message)]
        wrong = re.search(r"(두 ?배|절반|반)(밖에|으로|로|만)? ?(안 ?되게 ?)?(잘못 ?)?(잡|나오|나와|떠|떴)", message)
        if len(said) == 2 and min(said) > 0 and 1.8 < max(said) / min(said) < 2.2:
            s["how"] = "half" if said[0] > said[1] else "double"   # "200으로 나오는데 100이야"
        elif wrong:
            s["how"] = "half" if wrong[1].startswith("두") else "double"
    elif cmd == "part":
        one = re.findall(r"(\d+) ?마디", message)
        if len(one) == 1 and re.search(r"\d+ ?마디(만|를|의)? ", message) and not re.search(r"\d+ ?(~|-|에서|부터) ?\d+|(맨 ?앞|처음|첫|마지막|앞|뒤) ?\d+ ?마디|마디(부터|까지)", message):
            s["range"] = {"from_bar": int(one[0]), "to_bar": int(one[0])}
        if how in ("copy", "move") and re.search(r"반복|되풀이|번 더", message) and not re.search(r"자리|(마디|초|분|뒤|끝|앞)에(?!서)", message):
            s["how"] = "repeat"
            s.pop("to", None)
            if more := re.search(r"(\d+|" + "|".join(COUNT) + r") ?번", message):
                s["times"] = _count(more[1])
    elif cmd == "shorten":
        s["seconds"] = said_time(message) or s.get("seconds")
    elif cmd == "give" and re.search(r"음표|노트", message) and not re.search(r"섞|구분|가려|골라|새어|샌|묻|들어", message):
        froms = s.get("from")
        s = {"cmd": "notes", "how": "move", "tracks": [froms] if isinstance(froms, str) else froms or [], "to": s.get("to"), "range": "전체"}
    elif cmd == "give" and re.search(r"(다른|모든|전체) ?트랙|여기저기|곳곳", message):   # AI는 트랙을 늘어놓다가 하나씩 빠뜨린다
        s["from"] = EVERY
    return s


def normalize_steps(raw: list, tracks: list[str], voices: dict[str, str] | None = None, fx: dict[str, dict] | None = None) -> tuple[list[dict], list[str]]:
    """AI가 적은 명령을 안전한 꼴로. (명령, 못 알아들은 까닭). fx: 트랙마다 지금 걸린 효과 값"""
    out, lost = [], []
    for x in (raw if isinstance(raw, list) else [])[:MAX_STEPS]:
        if not isinstance(x, dict):
            continue
        x = _codes(x)
        cmd, how = x.get("cmd"), x.get("how")
        names = x.get("tracks") if isinstance(x.get("tracks"), list) else []
        on = list(dict.fromkeys(t for t in (_match_track(str(n), tracks) for n in names) if t))
        if names and not on:
            lost.append(f"없는 트랙이에요: {', '.join(map(str, names))[:60]}")
            continue
        s: dict = {"cmd": cmd, **({"tracks": on} if on else {})}
        val = _num(x.get("value"), -600, 600) if x.get("value") is not None else None
        if cmd == "fx" and x.get("kind") in FX_KINDS and on:
            amount = AMOUNTS.get(x.get("amount"), 1.0)
            if x["kind"] == "all" and amount != 0:
                lost.append("어떤 효과를 걸지 말해 주세요. 예: 보컬에 리버브 걸어 줘")
                continue
            db = _num(x.get("db"), -15, 15) if x["kind"] in ("low", "mid", "high") else None
            s |= {"kind": x["kind"], "sets": {t: fx_values(x["kind"], amount, db, (fx or {}).get(t) or {}) for t in on}}
        elif cmd == "voice" and on:
            key = match_voice(str(x.get("voice") or ""), voices or {})
            if key is None:
                lost.append(f"'{str(x.get('voice'))[:20]}' 악기를 찾지 못했어요. 설정 칸의 '소리'에 고를 수 있는 악기가 있어요.")
                continue
            s |= {"voice": key, "name": (voices or {}).get(key, "원래 소리")}
        elif cmd == "mix" and on:
            s |= {k: x[k] for k in ("gain_change_db", "gain_db", "pan", "mute", "solo") if k in x}
        elif cmd == "beats" and how in BEATS:
            s["how"] = how
            if how == "meter":
                if val is None or not 2 <= round(val) <= 7:
                    lost.append("한 마디를 몇 박으로 할지 2에서 7 사이로 말해 주세요.")
                    continue
                s["value"] = round(val)
        elif cmd == "chord":
            name = str(x.get("name") or "").strip()
            if name and name not in ("없음", "N") and not CHORD.match(name):
                lost.append(f"'{name[:12]}' 화음은 쓸 수 없어요. 예: Am7, F#, Bbmaj7")
                continue
            s |= {"name": "" if name in ("없음", "N") else name, **_span(x)}
        elif cmd == "part" and how in PARTS:
            if how == "cut" and on:
                how = "silence"  # 트랙 하나만 당기면 다른 트랙과 어긋나므로 그 트랙의 소리만 비운다
            if how == "blank":
                s.pop("tracks", None)  # 빈 자리는 곡 전체에만 넣을 수 있다
            s |= {"how": how, **_span(x)}
            to = x.get("to") if isinstance(x.get("to"), dict) else {}
            for k, at, low in (("bar", "at_bar", 1), ("sec", "at_sec", 0)):
                if to.get(k) is not None and (v := _num(to[k], low, 36000)) is not None:
                    s[at] = int(v) if low else v
            if how in ("copy", "move") and not {"at_bar", "at_sec"} & set(s):
                s["at_now"] = True
            s["times"] = int(_num(x.get("times") or 1, 1, 16) or 1)
        elif cmd == "notes" and how in NOTES:
            s |= {"how": how, **_span(x)}
            if how in ("pitch", "shift", "length", "loud"):
                if not val:
                    lost.append("얼마나 바꿀지 말해 주세요. 예: 베이스 음을 반음 올려 줘")
                    continue
                s["value"] = min(max(val, -48), 48) if how != "pitch" else max(min(round(val), 48), -48)
            if how == "move":
                to = _match_track(str(x.get("to") or ""), tracks)
                if not to:
                    lost.append("어느 트랙으로 옮길지 말해 주세요.")
                    continue
                s["to"] = to
        elif cmd == "track" and how in TRACKS and (on or how == "new"):
            s["how"] = how
            if how == "merge" and len(on) < 2:
                lost.append("합칠 트랙을 두 개 이상 말해 주세요.")
                continue
            if how == "rename":
                name = " ".join(str(x.get("name") or "").split())[:40]
                if not name or len(on) != 1:
                    lost.append("트랙 하나와 새 이름을 함께 말해 주세요.")
                    continue
                s["name"] = name
        elif cmd == "give" and (to := _match_track(str(x.get("to") or ""), tracks)):
            froms = [x["from"]] if isinstance(x.get("from"), str) else x.get("from") or []
            froms = [] if EVERY in froms else [t for t in dict.fromkeys(_match_track(str(f), tracks) for f in froms) if t and t != to]
            s |= {"from": froms, "to": to}
        elif cmd == "balance" and how in SAY["balance"]:
            back = {w[2]: k for k, w in WISHES.items()}
            s |= {"how": how, "want": list(dict.fromkeys(back.get(w, w) for w in x.get("want") or [] if back.get(w, w) in WISHES))}
        elif cmd == "polish":
            pass
        elif cmd == "shorten":
            if not (sec := _num(x.get("seconds"), 0, 36000) if x.get("seconds") is not None else None):
                lost.append("몇 분이나 몇 초로 줄일지 말해 주세요. 예: 1분으로 줄여 줘")
                continue
            s["seconds"] = sec
        elif cmd == "split" and x.get("way") in SPLITS and (t := _match_track(str(x.get("track") or ""), tracks)):
            s |= {"track": t, "way": x["way"]}
        elif cmd == "play" and how in PLAYS:
            s |= {"how": how, **_span(x)}
        elif cmd == "history" and how in ("undo", "redo"):
            s |= {"how": how, "times": int(_num(x.get("times") or 1, 1, 10) or 1)}
        elif cmd == "open" and x.get("where") in OPENS:
            s["where"] = x["where"]
        elif cmd == "make" and how in MAKES:
            s["how"] = how
            if how == "mark":
                s["name"] = " ".join(str(x.get("name") or "").split())[:24]
            if how == "export" and x.get("format") in ("wav", "wav16", "flac", "mp3"):
                s["format"] = x["format"]
        else:
            lost.append("어느 트랙인지 말해 주세요." if cmd in ("fx", "voice", "mix", "track", "split") and not on else "알아듣지 못한 부분이 있어요.")
            continue
        if cmd == "history" and out and out[-1]["cmd"] == cmd and out[-1]["how"] == s["how"]:
            out[-1]["times"] = min(out[-1]["times"] + s["times"], 10)  # "세 번 되돌려"를 세 명령으로 적기도 한다
            continue
        out.append(s)
    return out, list(dict.fromkeys(lost))


def _where(s: dict, label) -> str:
    """어느 트랙·어느 구간인지 사람 말로."""
    clock = lambda t: f"{int(t // 60)}:{t % 60:04.1f}"  # noqa: E731
    who = ", ".join(label(t) for t in s.get("tracks", []))
    if "from_bar" in s:
        when = f"{s['from_bar']}마디" + (f"~{s['to_bar']}마디" if s.get("to_bar", s["from_bar"]) != s["from_bar"] else "" if "to_bar" in s else "부터")
    elif "from_sec" in s:
        when = clock(s["from_sec"]) + (f"~{clock(s['to_sec'])}" if "to_sec" in s else "부터")
    else:
        when = ""
    return " ".join(x for x in (who, when) if x)


def step_line(s: dict, label) -> str:
    """적용 전에 보여 줄 한 줄. label: 트랙 이름 → 화면 이름"""
    cmd, at = s["cmd"], _where(s, label)
    if cmd == "fx":
        unit = {"verb": "크기 {:g}", "echo": "크기 {:g}", "thr": "{:g}dB부터 누르기", "make": "{:+g}dB 키우기", "low": "{:+g}dB", "mid": "{:+g}dB", "high": "{:+g}dB", "cut": "{:g}Hz 아래"}
        say = lambda put: f"{FX_KINDS[s['kind']]} " + (", ".join(unit[k].format(v) for k, v in put.items()) if any(put.values()) else "끄기")  # noqa: E731
        same = len({str(p) for p in s["sets"].values()}) == 1
        return f"{at}: {say(next(iter(s['sets'].values())))}" if same else ", ".join(f"{label(t)}: {say(p)}" for t, p in s["sets"].items())
    if cmd == "voice":
        return f"{at}: " + (f"소리를 {s['name']}(으)로" if s["voice"] else "원래 소리로")
    if cmd == "beats":
        return f"{BEATS[s['how']]}" + (f" {s['value']}박으로" if "value" in s else "")
    if cmd == "chord":
        return f"{at or '고른 자리'} 화음: {s['name'] or '없음'}"
    if cmd == "part":
        to = f" → {s['at_bar']}마디" if "at_bar" in s else f" → {s['at_sec']:g}초" if "at_sec" in s else " → 재생 위치" if s.get("at_now") else ""
        return f"{at if 'from_bar' in s or 'from_sec' in s else (at + ' ' if at else '') + '고른 구간'}: {PARTS[s['how']]}{to}" + (f" ({s['times']}번)" if s["times"] > 1 else "") + ("" if s.get("tracks") else " · 곡 전체")
    if cmd == "notes":
        unit = {"pitch": "{:+g}반음", "shift": "{:+g}박", "length": "{:+g}박", "loud": "{:+g}dB"}
        return f"{at or '고른'} 음: {NOTES[s['how']]}" + (" " + unit[s["how"]].format(s["value"]) if "value" in s else "") + (f" → {label(s['to'])}" if "to" in s else "")
    if cmd == "track":
        return (f"{at}: " if at else "") + TRACKS[s["how"]] + (f" → {s['name']}" if "name" in s else "")
    if cmd == "give":
        return f"{', '.join(map(label, s['from'])) or '다른 모든 트랙'}에 섞인 {label(s['to'])} 소리를 찾아 {label(s['to'])} 트랙으로 옮기기"
    if cmd == "polish":
        return f"{at or '곡 전체'} 연주 다듬기: 박자가 튀는 음만 고치기"
    if cmd == "shorten":
        m, sec = divmod(round(s["seconds"]), 60)
        return "곡을 " + " ".join(x for x in (f"{m}분" if m else "", f"{sec}초" if sec or not m else "") if x) + "쯤으로 줄이기"
    if cmd == "balance":
        return f"믹스 {'진단' if s['how'] == 'tell' else '고치기'}: {', '.join(WISHES[w][2] for w in s['want']) or '알아서 살피기'}"
    if cmd == "split":
        return f"{label(s['track'])}: " + (SPLITS["join"] if s["way"] == "join" else f"더 나누기 ({SPLITS[s['way']]})")
    if cmd == "play":
        return PLAYS[s["how"]] + (f" {at}" if at else "")
    if cmd == "history":
        return ("되돌리기" if s["how"] == "undo" else "다시 하기") + (f" {s['times']}번" if s["times"] > 1 else "")
    if cmd == "open":
        return f"{OPENS[s['where']]} 열기"
    return MAKES[s["how"]] + (f" ({s['format'].upper()})" if "format" in s else "") + (f": {s['name']}" if s.get("name") else "")

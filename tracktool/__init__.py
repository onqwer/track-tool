"""TrackTool: 음원을 트랙(스템)으로 분리하고, 트랙별로 분석·편집·믹스다운하는 오픈소스 도구."""
__version__ = "0.17.0"

import os as _os

# PyTorch가 다 쓴 메모리를 붙잡지 않고 윈도우에 바로 돌려주게 한다. PyTorch를 불러오기 전에 정해야 한다.
# 1분 29초 곡의 앞 30초를 나눈 뒤 남는 메모리: 5.5GB → 3.6GB, 걸린 시간은 같음
_os.environ.setdefault("MIMALLOC_PURGE_DELAY", "0")

if _os.environ.get("TRACKTOOL_NO_DOWNLOAD"):  # 악기 추정·샘플 찾기 모델도 이미 받은 것만 쓴다
    _os.environ["HF_HUB_OFFLINE"] = "1"

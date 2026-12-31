"""스트리밍 링크에서 음원 받기.

- 직접 오디오 주소(…/song.mp3 등)는 그대로 내려받는다.
- 그 밖의 공개 링크(유튜브, 사운드클라우드, 밴드캠프 무료 곡 등)는 오픈소스 yt-dlp로 받는다.
- Spotify·멜론·Apple Music처럼 DRM으로 보호된 서비스는 지원하지 않는다(보호를 우회하지 않음).
받은 파일은 output 폴더 안에만 저장된다. 권리가 있거나 개인 연습·분석용 음원에만 쓰세요.
"""
from __future__ import annotations

import filecmp
import http.client
import re
import shutil
import subprocess
import tempfile
import threading
import urllib.parse
import urllib.request
from pathlib import Path

from . import __version__

DRM_HOSTS = {
    "spotify.com": "Spotify", "music.apple.com": "Apple Music", "melon.com": "멜론", "genie.co.kr": "지니",
    "music.bugs.co.kr": "벅스", "bugs.co.kr": "벅스", "flo.com": "FLO", "music-flo.com": "FLO",
    "vibe.naver.com": "바이브", "tidal.com": "TIDAL", "deezer.com": "Deezer", "music.amazon": "Amazon Music",
    "music.youtube.com": "YouTube Music", "netflix.com": "Netflix",
}
AUDIO_EXT = (".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".webm")

NOTICE = ("⚠️ 본인이 권리를 가진 음원이나 개인 연습·분석용으로만 쓰세요. "
          "DRM으로 보호된 서비스(Spotify, 멜론, Apple Music 등)는 지원하지 않습니다.")


class FetchError(Exception):
    pass


def ffmpeg_exe() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def to_wav(src: str | Path, dst: str | Path) -> Path:
    """ffmpeg로 아무 오디오 형식이나 44.1kHz 스테레오 WAV로 바꾼다."""
    exe = ffmpeg_exe()
    if not exe:
        raise FetchError("ffmpeg가 없습니다. install.bat을 다시 실행해 주세요.")
    dst = Path(dst)
    r = subprocess.run([exe, "-y", "-v", "error", "-i", str(src), "-ac", "2", "-ar", "44100", str(dst)],
                       capture_output=True, encoding="utf-8", errors="replace")
    if r.returncode != 0 or not dst.exists():
        raise FetchError(f"오디오 변환 실패: {r.stderr.strip()[:300]}")
    return dst


def check_url(url: str) -> str:
    url = (url or "").strip()
    u = urllib.parse.urlparse(url)
    if u.scheme not in ("http", "https") or not u.netloc:
        raise FetchError("http:// 또는 https:// 로 시작하는 링크를 넣어 주세요.")
    host = u.netloc.lower().split(":")[0]
    for h, name in DRM_HOSTS.items():
        if host == h or host.endswith("." + h) or (h.endswith("amazon") and "music.amazon." in host):
            raise FetchError(f"{name}은(는) DRM으로 보호된 서비스라 지원하지 않습니다. "
                             "가지고 있는 음원 파일을 직접 올려 주세요.")
    return url


def _safe(name: str) -> str:
    name = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", name).strip(" .")
    name = name[:80].rstrip(" .") or "stream"
    # 윈도우는 con, nul 같은 이름을 파일이 아니라 장치로 연다
    return name + "_" if re.fullmatch(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", name, re.I) else name


_place = threading.Lock()


def _settle(wav: Path, out_dir: Path, title: str) -> Path:
    """받은 파일을 out_dir에 놓는다. 제목이 같은 다른 곡이 있으면 '제목 (2)'로 둔다: 앞 곡은 열린 작업의 원본일 수 있다."""
    with _place:
        for i in range(1, 10000):
            to = out_dir / f"{title}{f' ({i})' if i > 1 else ''}.wav"
            if not to.exists():
                return Path(shutil.move(wav, to))
            if filecmp.cmp(wav, to, shallow=False):  # 같은 곡을 다시 받았다
                return to
    raise FetchError("같은 제목의 곡이 너무 많아요. output/downloads 폴더를 정리해 주세요.")


def fetch(url: str, out_dir: str | Path, max_minutes: float = 20, progress=None) -> tuple[Path, str]:
    """링크의 음원을 out_dir에 WAV로 받아 (경로, 제목)을 돌려준다. 이미 있는 파일은 덮지 않는다."""
    url = check_url(url)
    home = Path(out_dir)
    home.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="_", dir=home, ignore_cleanup_errors=True) as tmp:
        wav, title = _download(url, Path(tmp), max_minutes, progress)
        return _settle(wav, home, title), title


def _download(url: str, out_dir: Path, max_minutes: float, progress) -> tuple[Path, str]:
    report = progress or (lambda f, m: None)
    path = urllib.parse.urlparse(url).path.lower()

    if path.endswith(AUDIO_EXT):
        title = _safe(Path(urllib.parse.unquote(path)).stem)
        raw = out_dir / f"{title}_download{Path(path).suffix}"
        report(0.1, "음원 내려받는 중")
        req = urllib.request.Request(url, headers={"User-Agent": f"TrackTool/{__version__}"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(raw, "wb") as f:
                limit = 500 * 1024 * 1024
                done = 0
                while chunk := r.read(1 << 16):
                    done += len(chunk)
                    if done > limit:
                        raise FetchError("파일이 500MB를 넘어 중단했습니다.")
                    f.write(chunk)
        except FetchError:
            raw.unlink(missing_ok=True)
            raise
        except (OSError, http.client.HTTPException) as e:
            raw.unlink(missing_ok=True)
            raise FetchError(f"음원을 내려받지 못했어요. 주소와 인터넷 연결을 확인해 주세요. [{e}]") from e
    else:
        try:
            import yt_dlp
        except ImportError as e:
            raise FetchError("yt-dlp가 설치되지 않았습니다. install.bat을 다시 실행해 주세요.") from e

        def hook(d):
            if d.get("status") == "downloading" and d.get("total_bytes"):
                report(0.1 + 0.7 * d["downloaded_bytes"] / d["total_bytes"], "음원 내려받는 중")

        opts = {"format": "bestaudio/best", "noplaylist": True, "quiet": True, "no_warnings": True,
                "outtmpl": str(out_dir / "%(title).80s_download.%(ext)s"), "progress_hooks": [hook],
                "allow_unplayable_formats": False}
        report(0.05, "링크 확인 중")
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False)
                if info.get("_type") == "playlist":
                    raise FetchError("재생목록이 아니라 곡 하나의 링크를 넣어 주세요.")
                dur = info.get("duration") or 0
                if dur and dur > max_minutes * 60:
                    raise FetchError(f"{max_minutes:.0f}분이 넘는 음원은 받지 않습니다 ({dur / 60:.0f}분).")
                if info.get("is_live"):
                    raise FetchError("실시간 방송은 지원하지 않습니다.")
                info = ydl.process_ie_result(info, download=True)
                raw = Path(ydl.prepare_filename(info))
        except FetchError:
            raise
        except Exception as e:
            msg = re.sub(r"\x1b?\[[0-9;]*m", "", str(e)).removeprefix("ERROR:").strip()  # 글자 색 표시는 화면에서 깨져 보인다
            if "403" in msg:
                raise FetchError("이 링크의 사이트가 소리 파일을 내주지 않았어요(403 거부). 잠시 뒤 다시 하거나, 가지고 있는 음원 파일을 올려 주세요.") from e
            if "DRM" in msg:
                raise FetchError("DRM으로 보호된 음원이라 받을 수 없습니다.") from e
            raise FetchError(f"이 링크에서 음원을 받지 못했습니다: {msg[:300]}") from e
        title = _safe(info.get("title") or "stream")

    report(0.85, "WAV로 변환 중")
    try:
        wav = to_wav(raw, out_dir / f"{title}.wav")
    finally:
        raw.unlink(missing_ok=True)
    report(1.0, "완료")
    return wav, title

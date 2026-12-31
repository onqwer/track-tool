"""자동 트랙 구성과 링크 받기 테스트 (인터넷 없이 내 컴퓨터 안의 임시 서버로 검사).
   python tests/test_auto_fetch.py
"""
import http.server
import os
import sys
import atexit
import shutil
import tempfile
import threading
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
os.environ.setdefault("no_proxy", "127.0.0.1,localhost")

from tracktool.audio_io import load_audio, save_audio  # noqa: E402
from tracktool.fetch import FetchError, fetch, to_wav  # noqa: E402
from tracktool import mega  # noqa: E402
from tracktool.plan import MIX_FILE, STATS_FILE, apply_plan, choose_stems, load_stats, plan_markdown  # noqa: E402
from tracktool.separate import CHUNK, STEM_KO, STEP, separate  # noqa: E402
from fake_model import FakeModel  # noqa: E402


def make_song(path: Path, sec=12.0, sr=44100):
    """베이스 55Hz + 간헐적인 440Hz 멜로디(보컬 자리) + 고음 타격음(드럼 자리)."""
    t = np.arange(int(sr * sec)) / sr
    hit = np.sin(2 * np.pi * 1500 * t) * np.exp(-(t % 0.5) * 30)
    mel = 0.3 * np.sin(2 * np.pi * 440 * t) * (np.sin(2 * np.pi * 0.25 * t) > 0)
    v = 0.3 * np.sin(2 * np.pi * 55 * t) + mel + 0.4 * hit
    return save_audio(np.stack([v, 0.8 * v]) * 0.6, sr, path, "float")


def total(paths):
    return sum(load_audio(p)[0] for p in paths.values())


def check_separation(tmp: Path):
    # 겹침 처리 경로가 다른 길이들: 아주 짧음 / 한 조각 안 / 조각 경계 / 여러 조각
    for sec in (0.05, 12.0, CHUNK / 44100, 33.3):
        song = make_song(tmp / f"s{sec:.2f}.wav", sec)
        seen = []
        final, raw, stats = separate(song, tmp / f"out{sec:.2f}", model=FakeModel(), progress=lambda f, m: seen.append(f))
        mix = load_audio(song)[0]
        assert np.abs(total(final) - mix).max() < 1e-5, sec  # 모두 더하면 원곡
        assert seen == sorted(seen) and seen[-1] == 1.0
        if sec >= 12:
            keep = {s.name for s in stats if s.keep}
            assert keep == {"bass", "vocals", "drums"}, (sec, keep)   # 킥은 드럼과 겹치므로 빠짐
            kick = next(s for s in stats if s.name == "kick")
            assert "겹치는" in kick.reason and "strings" not in raw and "flute" not in raw, (kick, list(raw))
            # 원곡에서 고른 트랙을 빼면 가짜 모델의 guitar 대역만 남는다. 조각 이음매에서도 곡 전체를 한 번에 거른 값과 같아야 한다
            hz = np.fft.rfftfreq(mix.shape[1], 1 / 44100)
            want = np.fft.irfft(np.fft.rfft(mix) * ((hz >= 100) & (hz < 380)), n=mix.shape[1])
            left = mix - sum(load_audio(raw[k])[0] * 2 for k in keep)
            assert np.abs(left - want)[:, 44100:-44100].max() < 1e-3, sec
    print(plan_markdown(stats))

    out = tmp / "out33.30"
    f2 = apply_plan(raw, ["vocals"], out)
    assert set(f2) == {"vocals", "other"} and not (out / "drums.wav").exists()
    assert np.abs(total(f2) - mix).max() < 1e-5
    f3 = apply_plan(raw, ["drums", "kick"], out)  # 묶음과 세부를 같이 고르면 묶음에서 세부를 뺀다
    assert np.abs(total(f3) - mix).max() < 1e-5
    d, k = load_audio(raw["drums"])[0] * 2, load_audio(raw["kick"])[0] * 2
    assert np.abs(load_audio(f3["drums"])[0] - (d - k)).max() < 1e-4
    assert set(apply_plan(raw, [], out)) == {"other"}
    assert (out / "raw" / MIX_FILE).exists()

    # 보컬을 먼저 듣고, 보컬을 줄여 악기를 듣는다. 빨리 들을 때는 보컬이 없으면 한 번만
    class Greedy(FakeModel):   # 보컬이 크면 베이스 절반을 보컬로 끌어가는 모델
        heard = 0

        def separate_chunk(self, wav):
            self.heard += 1
            out = super().separate_chunk(wav)
            g, v = self.names.index("bass"), self.names.index("vocal")
            pull = 0.5 * (float(out[v].abs().max()) > 0.5 * self.peak)
            out[v] += pull * out[g]
            out[g] = (1 - pull) * out[g]
            return out

    song = make_song(tmp / "twice.wav", 12.0)
    clean = FakeModel().separate_chunk(torch.as_tensor(load_audio(song)[0]).float())
    m = Greedy()
    m.peak = float(clean[m.names.index("vocal")].abs().max())
    final, raw, _ = separate(song, tmp / "twice", model=m)
    twice = m.heard
    mid = slice(3 * 44100, 9 * 44100)
    want = clean[m.names.index("bass")].numpy()[:, mid]
    got = load_audio(raw["bass"])[0][:, mid] * 2
    voice = load_audio(raw["vocals"])[0][:, mid] * 2
    # 한 번만 들으면 베이스가 0.5배. 보컬(베이스 절반 포함)을 0.8만큼 줄이면 베이스가 1 - 0.8 × 0.5 = 0.6배 남고 더 끌려가지 않는다
    assert np.sqrt(np.mean((got - 0.6 * want) ** 2) / np.mean(want ** 2)) < 0.03, "두 번째로 들은 악기를 써야 함"
    assert np.abs(voice - clean[m.names.index("vocal")].numpy()[:, mid] - 0.5 * want).max() < 0.02, "보컬은 첫 번째 것"
    assert np.abs(total(final) - load_audio(song)[0]).max() < 1e-5
    quiet = Greedy()
    quiet.peak = 1e9
    x = load_audio(song)[0] - clean[m.names.index("vocal")].numpy()
    novoice = save_audio(x, 44100, tmp / "novoice.wav", "float")
    separate(novoice, tmp / "novoice", model=quiet, careful=False)
    fast = Greedy()
    fast.peak = m.peak
    final, raw, _ = separate(song, tmp / "fast", model=fast, careful=False)
    assert fast.heard == 2 * quiet.heard and twice > 5 * fast.heard, (twice, fast.heard, quiet.heard)
    got = load_audio(raw["bass"])[0][:, mid] * 2
    assert np.sqrt(np.mean((got - 0.6 * want) ** 2) / np.mean(want ** 2)) < 0.03, "빨리 들어도 악기는 두 번째 것"
    assert np.abs(total(final) - load_audio(song)[0]).max() < 1e-5

    # 드럼은 보컬과 악기를 줄인 소리에서 듣는다: 베이스 절반을 드럼으로 끌어가는 모델
    class Loose(FakeModel):
        def separate_chunk(self, wav):
            out = super().separate_chunk(wav)
            out[self.names.index("drums")] += 0.5 * out[self.names.index("bass")]
            return out

    _, raw, _ = separate(song, tmp / "loose", model=Loose())
    leak = load_audio(raw["drums"])[0][:, mid] * 2 - clean[m.names.index("drums")].numpy()[:, mid]
    assert np.sqrt(np.mean((leak - 0.1 * want) ** 2) / np.mean(want ** 2)) < 0.02, "베이스를 0.8만큼 줄였으므로 새는 것은 0.5 × 0.2"

    # 자르는 자리를 옮겨 들어도 평균한 소리가 제자리에 있고 이음매가 없다
    from tracktool.separate import SHIFTS, _steady
    class Same:
        names = ["x"]
        def separate_chunk(self, wav):
            return wav[None]
    for size in (2205, SHIFTS[1], CHUNK - 1, CHUNK + 1, 2 * CHUNK + 12345):
        x = np.random.default_rng(size).standard_normal((2, size)).astype("float32")
        got = list(_steady(Same(), x))
        assert [s for s, _ in got] == list(range(0, size, STEP)) and np.abs(np.concatenate([b[0] for _, b in got], 1) - x).max() < 1e-5, size

    silent = save_audio(np.zeros((1, 44100 * 3)), 44100, tmp / "silent.wav", "wav")
    final, raw0, stats0 = separate(silent, tmp / "silent", model=FakeModel())
    assert set(final) == {"other"} and not stats0

    # 모델이 세부 트랙을 실제보다 크게 내놓아도 묶음에 뒤집힌 소리가 남지 않고, 크기가 원곡에 맞는다
    rng, g = np.random.default_rng(0), tmp / "big" / "raw"
    lead, back, bass = (rng.standard_normal((2, 44100 * 2)).astype("float32") * a for a in (0.1, 0.03, 0.08))
    song = lead + back + bass
    for k, a in {"vocals": 0.9 * (lead + back), "lead-vocal": 1.9 * lead, "back-vocal": 0.6 * back, "bass": bass}.items():
        save_audio(a / 2, 44100, g / f"{k}.flac", "flac")
    save_audio(song, 44100, g / MIX_FILE, "float")
    big = {k: g / f"{k}.flac" for k in ("vocals", "lead-vocal", "back-vocal", "bass")}
    # 셋 다 같은 잡음이라 음색으로 주인을 가릴 수 없다. 여기서는 크기 계산만 보려고 되돌리기를 끈다(test_app이 따로 검사)
    from tracktool import restore
    real, restore.give_back = restore.give_back, lambda tracks, rest, *a: rest
    f4 = apply_plan(big, list(big), tmp / "big")
    t = {k: load_audio(p)[0] for k, p in f4.items()}
    corr = lambda a, b: float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))  # noqa: E731
    assert np.abs(sum(t.values()) - song).max() < 1e-5
    assert np.abs(t["lead-vocal"] - lead).max() < 0.005 and corr(t["vocals"], lead) > -0.05, corr(t["vocals"], lead)
    assert np.allclose(t["back-vocal"], 0.6 * back, atol=1e-3) and corr(t["vocals"], back) > 0.9  # 덜 뽑힌 코러스는 묶음에 남음
    only = load_audio(apply_plan(big, ["lead-vocal", "bass"], tmp / "big")["lead-vocal"])[0]  # 묶음 없이 골라도
    assert np.abs(only - lead).max() < 0.01
    restore.give_back = real

    # '건반' 묶음에 다른 악기 둘이 들어 있으면 따로 두고, 하나뿐이면 묶음을 쓴다
    def pick(parts):
        x = np.stack([*parts.values()]).reshape(len(parts), -1).astype(np.float64)
        mix, fr = x[-1], lambda v: np.sqrt((v[:, : v.shape[1] // 4410 * 4410].reshape(len(v), -1, 4410) ** 2).mean(-1))
        x = x[:-1]
        st = choose_stems(list(parts)[:-1], x @ x.T, x @ mix, float(mix @ mix), fr(x), fr(mix[None])[0], mix.size // 2)
        return {s.name for s in st if s.keep}
    assert pick({"keys": lead + bass, "piano": lead, "harpsichord": bass, "mix": lead + bass}) == {"piano", "harpsichord"}
    assert pick({"keys": lead, "piano": lead, "digital-piano": 0.9 * lead, "mix": lead + bass}) == {"keys"}
    assert pick({"vocals": lead + back, "lead-vocal": lead, "back-vocal": back, "mix": lead + back}) == {"vocals"}

    # 예전 작업(판단 표 없음)도 소리에서 같은 표를 다시 만든다
    final, raw, stats = separate(make_song(tmp / "old.wav"), tmp / "old", model=FakeModel())
    saved = load_stats(raw)
    (tmp / "old" / "raw" / STATS_FILE).unlink()
    again = load_stats(raw)
    assert saved == stats and [(s.name, s.keep) for s in again] == [(s.name, s.keep) for s in stats]
    assert all(abs(a.share - s.share) < 0.002 and abs(a.active - s.active) < 0.05 for a, s in zip(again, stats)), (again, stats)
    print("겹침 합치기·자동 구성·직접 바꾸기·무음 통과")


def check_model(tmp: Path):
    """실제와 같은 구조의 아주 작은 모델(학습 안 됨)로 계산 경로를 확인하고, 이름표가 빠짐없는지 본다."""
    import torch
    m = mega.Mega(["bass", "vocal", "drums"], dim=16, depth=1, heads=2, dim_head=8).eval()
    y = m.separate_chunk(torch.randn(2, 30000), group=2)
    assert y.shape == (3, 2, 30000) and torch.isfinite(y).all()
    assert len(mega.STEMS) == 53 and sum(mega.BANDS) == 1025 and STEP * 2 == CHUNK
    assert {("vocals" if s == "vocal" else s) for s in mega.STEMS} - {"strings"} == set(STEM_KO) - {"other"}

    # 모델 위치: 기본은 프로그램 폴더 안의 models, 환경변수가 있으면 그곳
    old = os.environ.pop("TRACKTOOL_MODELS", None)
    assert mega.default_folder() == Path(__file__).resolve().parents[1] / "models"
    os.environ["TRACKTOOL_MODELS"] = str(tmp / "else")
    assert mega.default_folder() == tmp / "else"
    del os.environ["TRACKTOOL_MODELS"]
    if old is not None:
        os.environ["TRACKTOOL_MODELS"] = old

    # 내려받기를 끈 채로는 모델이 없어도 받지 않는다 (시험용 앱이 1.4GB를 받기 시작한 적이 있음)
    os.environ["TRACKTOOL_NO_DOWNLOAD"] = "1"
    try:
        mega.cached_model(tmp / "none", url="http://127.0.0.1:9/m.ckpt")
        raise AssertionError("받지 말아야 함")
    except mega.ModelError as e:
        assert "NO_DOWNLOAD" in str(e) and not (tmp / "none").exists()
    finally:
        del os.environ["TRACKTOOL_NO_DOWNLOAD"]

    # 모델 받기: 이어받기, 해시 확인 (내 PC 안 임시 서버)
    import hashlib
    data = np.random.default_rng(0).bytes(3_000_000)
    (tmp / "srv").mkdir()
    (tmp / "srv" / "m.ckpt").write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    srv = serve(tmp / "srv")
    url = f"http://127.0.0.1:{srv.server_address[1]}/m.ckpt"
    try:
        (tmp / "md").mkdir()
        (tmp / "md" / "m.part").write_bytes(data[:1_000_000])
        p = mega.cached_model(tmp / "md", url=url, sha256=sha, size=len(data))
        assert p.read_bytes() == data and srv.ranges == ["bytes=1000000-"], srv.ranges
        for kw in ({"sha256": "0" * 64}, {"sha256": sha, "url": url + "x"}):
            try:
                mega.cached_model(tmp / "md2", **{"url": url, "size": len(data), **kw})
                raise AssertionError("실패해야 함")
            except mega.ModelError as e:
                print("  안내 확인:", str(e)[:40])
        assert not list((tmp / "md2").glob("*.ckpt"))
    finally:
        srv.shutdown()
    print("모델 구조·받기 통과")


def serve(directory: Path):
    class H(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(directory), **kw)

        def log_message(self, *a):
            pass

        def do_GET(self):
            rng = self.headers.get("Range")
            if rng and self.path.endswith(".ckpt"):
                srv.ranges.append(rng)
                data = (directory / self.path[1:]).read_bytes()[int(rng[6:-1]):]
                self.send_response(206)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if self.path.startswith("/watch"):  # 확장자 없는 '스트리밍 페이지' 흉내
                data = (directory / "song.mp3").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "audio/mpeg")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            super().do_GET()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    srv.ranges = []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def run():
    tmp = Path(tempfile.mkdtemp(prefix="tracktool_auto_"))
    atexit.register(shutil.rmtree, tmp, ignore_errors=True)  # 시험 결과가 디스크에 쌓이지 않게
    check_separation(tmp)
    check_model(tmp)
    song_wav = tmp / "song.wav"
    save_audio(load_audio(tmp / "s12.00.wav")[0], 44100, song_wav, "wav")

    # 링크 받기: mp3/m4a 만들어 로컬 서버로 제공
    to_wav(song_wav, tmp / "tmp.wav")
    import subprocess
    from tracktool.fetch import ffmpeg_exe
    subprocess.run([ffmpeg_exe(), "-y", "-v", "error", "-i", str(song_wav), str(tmp / "song.mp3")], check=True)
    subprocess.run([ffmpeg_exe(), "-y", "-v", "error", "-i", str(song_wav), "-c:a", "aac", str(tmp / "song.m4a")], check=True)
    a, sr = load_audio(tmp / "song.m4a")  # soundfile이 못 읽는 형식 → ffmpeg 변환 경로
    assert a.shape[0] == 2 and abs(a.shape[1] / sr - 12) < 0.1
    srv = serve(tmp)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    w1, t1 = fetch(f"{base}/song.mp3", tmp / "dl")
    print("직접 주소 받기:", w1.name, f"{load_audio(w1)[0].shape[1] / 44100:.1f}초")
    w2, t2 = fetch(f"{base}/watch?v=abc", tmp / "dl2")   # yt-dlp 경로
    print("yt-dlp 경로 받기:", w2.name, f"{load_audio(w2)[0].shape[1] / 44100:.1f}초")
    for bad in ["https://open.spotify.com/track/xyz", "https://www.melon.com/song/detail.htm?songId=1",
                "https://music.apple.com/kr/album/x", "ftp://example.com/a.mp3"]:
        try:
            fetch(bad, tmp / "x")
            raise AssertionError("막혀야 함: " + bad)
        except FetchError as e:
            print("  차단 확인:", str(e)[:50])
    srv.shutdown()
    print("\n모든 테스트 통과. 결과 폴더:", tmp)


if __name__ == "__main__":
    run()

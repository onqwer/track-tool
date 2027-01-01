"""명령줄 사용법:
  python -m tracktool app                       # 화면(웹 UI) 실행
  python -m tracktool fetch "https://링크" [-o output]          # 스트리밍 링크에서 음원 받기
  python -m tracktool separate 노래.mp3 [-o output] [--keep vocals drums]
  python -m tracktool analyze 트랙.wav [--plots 폴더]
  python -m tracktool mix 트랙폴더 -o mix.mp3 [--gain vocals=-6] [--pan bass=-0.3] [--mute drums] [--solo vocals]
                         [--start 10 --end 40 --fade-in 1 --fade-out 2 --semitones -2 --tempo 0.9]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _kv(items, cast=float):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = cast(v)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="tracktool", description="음원 트랙 분리·분석·편집 도구")
    sub = p.add_subparsers(dest="cmd")

    a = sub.add_parser("app", help="화면 실행")
    a.add_argument("--port", type=int, default=7860)
    a.add_argument("--no-browser", action="store_true")

    s = sub.add_parser("separate", help="트랙 분리")
    s.add_argument("input")
    s.add_argument("-o", "--out", default="output")
    s.add_argument("--device", default="auto")
    how = s.add_mutually_exclusive_group()
    how.add_argument("--fast", action="store_true", help="빠르게 나누기(한두 번만 듣는다)")
    how.add_argument("--best", action="store_true", help="최고 품질로 나누기(아주 오래 걸리고 NVIDIA 그래픽카드가 있어야 한다)")
    s.add_argument("--keep", nargs="*", help="따로 둘 트랙 이름(예: vocals drums kick). 안 쓰면 자동")
    s.add_argument("--model-dir", default=None)

    fe = sub.add_parser("fetch", help="스트리밍 링크에서 음원 받기")
    fe.add_argument("url")
    fe.add_argument("-o", "--out", default="output")

    an = sub.add_parser("analyze", help="트랙 분석")
    an.add_argument("inputs", nargs="+")
    an.add_argument("--plots", default=None, help="파형·스펙트로그램 PNG를 저장할 폴더")
    an.add_argument("--json", action="store_true")

    m = sub.add_parser("mix", help="편집·믹스다운·내보내기")
    m.add_argument("stem_dir")
    m.add_argument("-o", "--out", required=True)
    m.add_argument("--gain", nargs="*")
    m.add_argument("--pan", nargs="*")
    m.add_argument("--mute", nargs="*", default=[])
    m.add_argument("--solo", nargs="*", default=[])
    m.add_argument("--start", type=float, default=0)
    m.add_argument("--end", type=float, default=None)
    m.add_argument("--fade-in", type=float, default=0)
    m.add_argument("--fade-out", type=float, default=0)
    m.add_argument("--semitones", type=float, default=0)
    m.add_argument("--tempo", type=float, default=1.0)
    m.add_argument("--no-normalize", action="store_true")
    m.add_argument("--stems", action="store_true", help="편집된 개별 트랙도 함께 저장")

    args = p.parse_args(argv)
    if args.cmd in (None, "app"):
        from .app import launch
        launch(port=getattr(args, "port", 7860), inbrowser=not getattr(args, "no_browser", False))
        return 0

    if args.cmd == "fetch":
        from .fetch import NOTICE, fetch
        print(NOTICE)
        wav, title = fetch(args.url, Path(args.out) / "downloads",
                           progress=lambda f, msg: print(f"\r[{f * 100:5.1f}%] {msg}", end="", flush=True))
        print("\n저장:", wav)
        return 0

    if args.cmd == "separate":
        from .mega import ModelError
        from .plan import apply_plan, plan_markdown
        from .separate import separate
        out = Path(args.out) / Path(args.input).stem
        prog = lambda f, msg: print(f"\r[{f * 100:5.1f}%] {msg}", end="", flush=True)  # noqa: E731
        try:
            res, raw, stats = separate(args.input, out, device=args.device, careful=False if args.fast else None, best=args.best, model_dir=args.model_dir, progress=prog)
        except ModelError as e:
            print("\n" + str(e), file=sys.stderr)
            return 1
        print("\n" + plan_markdown(stats))
        if args.keep:
            missing = [k for k in args.keep if k not in raw]
            if missing:
                print("이 곡에서 찾지 못한 트랙:", ", ".join(missing), file=sys.stderr)
            res = apply_plan(raw, args.keep, out)
        print()
        for k, v in res.items():
            print(f"{k}: {v}")
        return 0

    if args.cmd == "analyze":
        from .analyze import analyze, plot_waveform, plot_spectrogram
        for f in args.inputs:
            r = analyze(f)
            print(json.dumps(r.to_dict(), ensure_ascii=False, indent=1) if args.json else r.to_markdown())
            if args.plots:
                plot_waveform(f, Path(args.plots) / f"{Path(f).stem}_wave.png", r.beat_times)
                plot_spectrogram(f, Path(args.plots) / f"{Path(f).stem}_spec.png")
        return 0

    if args.cmd == "mix":
        from . import pack
        from .edit import Session, TrackSettings, EditOptions, export_all
        d = Path(args.stem_dir)
        if (d / pack.LIST).is_file():  # 앱이 줄여 둔 작업
            pack.wake(d.parent)
        stems = {f.stem: f for f in sorted(d.iterdir()) if f.suffix.lower() in (".wav", ".flac", ".mp3")}
        if not stems:
            print("트랙 파일이 없습니다:", d, file=sys.stderr)
            return 1
        gains, pans = _kv(args.gain), _kv(args.pan)
        settings = {k: TrackSettings(gain_db=gains.get(k, 0), pan=pans.get(k, 0),
                                     mute=k in args.mute, solo=k in args.solo) for k in stems}
        opt = EditOptions(start_sec=args.start, end_sec=args.end, fade_in_sec=args.fade_in,
                          fade_out_sec=args.fade_out, semitones=args.semitones, tempo=args.tempo,
                          normalize=not args.no_normalize)
        out = Path(args.out)
        fmt = out.suffix.lstrip(".").lower() or "wav"
        files = export_all(Session(stems, settings), out.parent, opt, fmt=fmt, basename=out.stem,
                           stems_too=args.stems)
        for k, v in files.items():
            print(f"{k}: {v}")
        return 0
    return 1


def run(argv=None) -> int:
    """잘못된 파일이나 값이면 긴 오류 대신 이유 한 줄과 종료 코드 1."""
    from .fetch import FetchError
    try:
        return main(argv)
    except (FetchError, ValueError, OSError, RuntimeError) as e:
        print("오류:", e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(run())

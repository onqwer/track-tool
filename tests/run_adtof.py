"""ADTOF 드럼 타점 모델(심벌까지 다섯 갈래)로 곡마다 타점을 찾아 measure_drums.py가 읽는 글자 파일로 저장한다(N4). 앱 코드에는 넣지 않는 재기 도구.

python tests/run_adtof.py 소리폴더 타점폴더 --from mix|drums [--engine app|package] [--hh-check on|off] [--parts drums] [--device cpu|cuda]
                          [--truth 정답폴더 [--app 나눈소리폴더] [--each] [--json 결과.json]]

넣는 소리(--from, 두 가지를 따로 돌린다)
- mix: 완성곡 그대로. 소리폴더 안의 소리 파일 하나가 곡 하나다(MDB Drums의 audio/full_mix 폴더를 그대로 줘도 된다).
  하위 폴더를 주면 그 안(또는 그 안의 raw/)의 mix.wav·mix.flac을 쓴다.
- drums: 앱이 나눈 드럼 트랙. 소리폴더 안의 하위 폴더 하나가 곡 하나이고, 그 안(또는 raw/)의 drums.flac·drums.wav를 쓴다.
  앱이 킥·스네어·하이햇·탐을 따로 꺼내 드럼 트랙에서 빠졌다면 --parts drums,kick,snare,hh,toms로 더해서 넣는다
  (이름마다 첫 번째로 찾은 파일 하나만. raw/hits/는 보지 않는다). 하위 폴더 대신 소리 파일을 줘도 된다.
  raw/ 안의 FLAC은 앱이 절반 크기로 저장하므로 원래 크기로 되돌려 넣는다(ADTOF는 크기를 맞추지 않는다).

어느 코드로(--engine)
- app(기본): 앱에 넣은 코드(tracktool/adtof.py, tracktool/drums.model_hits). --hh-check on이면 드럼 파일 곁의 raw/hh.flac
  (없으면 raw/hits/hh.flac)에서 소리가 나지 않는 하이햇을 버린다(앱과 같은 규칙). off와 둘 다 재서 견준다. 문턱값은 원본 값 고정.
- package: ADTOF-pytorch 패키지(N4에서 잰 길). 앱 코드와 타점이 같은지는 tests/test_adtof.py가 본다.
- 곡 이름: 파일이나 폴더 이름에서 끝의 _MIX, _Drum, _mix, _drums를 뗀 것. measure_drums의 정답 파일 이름
  (MusicDelta_Rock_subclass.txt → MusicDelta_Rock)과 같아야 한다.

내는 것
- 타점폴더/<곡 이름>.txt: 한 줄에 "시각<탭>이름". 이름은 KD(킥) SD(스네어) TT(탐) HH(하이햇) CY(크래시와 라이드).
  measure_drums.py --hits 타점폴더 정답폴더 로 바로 잴 수 있다.
- 타점폴더/_run.json: 넣은 소리의 종류, 가중치 파일의 SHA-256, 문턱값, 곡 목록.
- --truth를 주면 다 돌린 뒤 바로 잰다. --app 나눈소리폴더(measure_drums가 읽는 kick·snare·hh·toms 폴더)도 주면
  앱의 지금 방법(tracktool.drums.find_hits)을 같은 곡으로 재서 갈래마다 나란히 보인다.

가중치(어느 판인가, 근거)
- 공개된 가중치는 하나뿐이다: 원본 저장소 MZehren/ADTOF의 adtof/models/Frame_RNN_adtofAll_0(TensorFlow, 5.4MB),
  그것을 옮긴 xavriley/ADTOF-pytorch의 data/adtof_frame_rnn_pytorch_weights.pth(3,617,805바이트,
  SHA-256 1bc986e596ec47ba0b44916f87cd4a39f0b2bec23596df3fb5d0e87749217320). 옮긴 코드(dev/convert_weights.py)가
  modelFactory(modelName="Frame_RNN", scenario="adtofAll")로 원본을 읽는다.
- "adtofAll"이 ADTOF 자료만인 근거 둘: ① 원본 adtof/model/dataLoader.py에서 같은 꼴의 이름 "tmidt-valAdtofAll"의 검증 자료가
  ["adtof_yt", "adtof_F70"](둘 다 ADTOF)이고, "adtof-all"의 배움 자료도 그 둘뿐이다. MDB를 넣은 판은 "all"·"public"이라는
  다른 이름이다. ② 공개 모델을 그대로 잰 논문 Noise-to-Notes(arXiv 2509.21739, 표 1)가 그 배움 자료를 "ADTOF"만으로 적는다.
  원본 논문(Signals 2023)은 ADTOF-RGW+ADTOF-YT로 배운 모델을 MDB에서 "zero-shot"(배우지 않고)으로 재 F 0.81을 냈다.
- 그래서 이 가중치는 MDB로 배우지 않은 판으로 본다. 다른 .pth를 --weights로 주면 _run.json에 SHA-256이 남는다.
  MDB로 배운 판("all", "public")은 쓰지 않는다(점수가 부풀려진다).
- 라이선스: 원본은 CC BY-NC-SA 4.0(비상업). 트랙 툴은 개인용이라 쓸 수 있으나, 가중치는 저장소에 올리지 않는다.
  ADTOF-pytorch 저장소에는 라이선스 파일이 없다.

까는 법(윈도우, 파이썬 3.11; 앱의 .venv에 torch·librosa가 이미 있다)
    .venv\\Scripts\\python.exe -m pip install pretty_midi git+https://github.com/xavriley/ADTOF-pytorch@85c192e78f716ea0b111cc8a5ee4a8f6a3a4f8a9
- 가중치는 패키지 안에 들어 있어 따로 받지 않는다(약 3.6MB). 위 커밋에서 받은 것을 시험했다(리눅스, 파이썬 3.11, torch 2.x).
  윈도우에서 깔리는지는 클라우드가 보지 못했다. 필요한 것은 torch·librosa·pretty_midi·numpy뿐이다.
- 그래픽카드 없이도 돈다(--device cpu). 곡 하나를 통째로 넣는다.

심벌 갈래를 잴 때 알아 둘 것
- ADTOF의 CY는 크래시와 라이드(벨 포함)다. MDB의 심벌 묶음에는 차이나(CHC)와 스플래시(SPC)도 있다(measure_drums의 표).
- 소리와 정답, 결과 파일은 저장소에 올리지 않는다(MDB Drums는 CC BY-NC-SA 4.0). 곡 이름은 --each일 때만 번호로 찍는다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import measure_drums as M  # noqa: E402

LABEL = {35: "KD", 38: "SD", 47: "TT", 42: "HH", 49: "CY"}   # ADTOF 다섯 갈래(LABELS_5 순서)의 GM 음 → MDB 이름
SUFFIX = re.compile(r"_(MIX|Drum|mix|drums)$")
SR = 44100


def song_name(path: Path) -> str:
    return SUFFIX.sub("", path.stem if path.is_file() else path.name)


def find_inputs(folder, kind: str, parts: list[str]) -> dict[str, list[Path]]:
    """소리폴더 → {곡 이름: [더해서 넣을 소리 파일]}. 파일 하나면 그대로, 하위 폴더면 parts 이름의 파일들."""
    names = ["mix"] if kind == "mix" else parts
    out: dict[str, list[Path]] = {}
    for p in sorted(Path(folder).iterdir()):
        if p.is_file() and p.suffix.lower() in M.SOUND:
            out[song_name(p)] = [p]
        elif p.is_dir():
            got = []
            for n in names:
                for d in (p, p / "raw"):
                    hit = next((d / f"{n}{e}" for e in M.SOUND if (d / f"{n}{e}").exists()), None)
                    if hit:
                        got.append(hit)
                        break
            if got:
                out[song_name(p)] = got
    return out


def half(f: Path) -> bool:
    """앱의 raw 폴더에 든 FLAC은 절반 크기(plan.RAW_GAIN)로 저장돼 있다. ADTOF는 크기를 맞추지 않으니 되돌려 넣어야 한다."""
    return f.suffix.lower() == ".flac" and "raw" in (f.parent.name, f.parent.parent.name)


def load_sum(files: list[Path]):
    """44.1kHz 한 채널로 더한 소리(raw FLAC은 원래 크기로 되돌림)"""
    import librosa
    import numpy as np
    from tracktool.plan import RAW_GAIN
    xs = [librosa.load(str(f), sr=SR, mono=True)[0] / (RAW_GAIN if half(f) else 1) for f in files]
    x = np.zeros(max(map(len, xs)), dtype=np.float32)
    for y in xs:
        x[:len(y)] += y
    return x


def mono(files: list[Path], tmp: Path) -> Path:
    """패키지에 넣을 파일: 하나이고 크기를 되돌릴 것이 없으면 그대로, 아니면 더해 임시 wav로."""
    if len(files) == 1 and not half(files[0]):
        return files[0]
    import soundfile as sf
    out = tmp / "sum.wav"
    sf.write(str(out), load_sum(files), SR, subtype="FLOAT")
    return out


APP_NAMES = {"kick": "KD", "snare": "SD", "toms": "TT", "hh": "HH", "cymbal": "CY"}


def app_hits(files: list[Path], check: bool) -> dict[str, list[float]]:
    """앱의 방법(tracktool.drums.model_hits): 옮긴 ADTOF + 하이햇 원자료로 거르기(check). 하이햇 원자료는 드럼 파일 곁의 raw/에서."""
    from tracktool import drums as D
    x = load_sum(files)
    d = files[0].parent
    raw = d if d.name == "raw" else d / "raw"
    fake = {"drums": str(raw.parent / "drums.wav")}
    parts = {"hh": raw / "hh.flac"} if D._readable(raw / "hh.flac") else {}
    src = D._hh_source(fake, "drums", parts)
    hh = src if src is None or src is False else load_sum([src])
    got = D.model_hits(x, SR, None, hh, check=check)
    return {APP_NAMES[k]: [t for t, _ in v] for k, v in got.items()}


def load_model(weights, device: str):
    import torch
    import adtof_pytorch as A
    path = Path(weights) if weights else Path(A.get_default_weights_path() or "")
    if not path.is_file():
        raise SystemExit(f"가중치 파일이 없어요: {path}")
    model = A.create_frame_rnn_model(A.calculate_n_bins())
    A.load_pytorch_weights(model, str(path), strict=True)   # 빠진 값이 있으면 멈춘다(마구잡이 값으로 돌지 않게)
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    return model.eval().to(device), device, path


def transcribe(model, device: str, audio: Path, thresholds) -> dict[str, list[float]]:
    """소리 하나 → {MDB 이름: [시각]}"""
    import torch
    import adtof_pytorch as A
    x = A.load_audio_for_model(str(audio)).to(device)
    with torch.no_grad():
        act = model(x).cpu().numpy()
    peaks = A.PeakPicker(thresholds=thresholds, fps=100).pick(act, labels=A.LABELS_5, label_offset=0)[0]
    return {LABEL[k]: sorted(v) for k, v in peaks.items()}


def write_hits(path: Path, hits: dict[str, list[float]]) -> int:
    rows = sorted((t, n) for n, ts in hits.items() for t in ts)
    path.write_text("".join(f"{t:.3f}\t{n}\n" for t, n in rows), encoding="utf-8")
    return len(rows)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def side_by_side(adtof: dict, app: dict | None) -> str:
    """두 결과의 갈래별 F1(50ms·20ms)을 한 표로"""
    a, b = M.summary(adtof["counts"]), (M.summary(app["counts"]) if app else None)
    def f1(s, tol, g):
        return M.fmt(s.get(tol, {}).get(g, {}).get("F1"))

    head = "| 악기 | ADTOF 50ms | ADTOF 20ms |" + (" 앱 50ms | 앱 20ms |" if b else "")
    lines = [head, "|---" * (head.count("|") - 1) + "|"]
    for g in M.GROUPS + ("all",):
        row = f"| {M.NAMES[g]} | {f1(a, 0.05, g)} | {f1(a, 0.02, g)} |"
        if b:
            row += f" {f1(b, 0.05, g)} | {f1(b, 0.02, g)} |"
        lines.append(row)
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sounds")
    ap.add_argument("out")
    ap.add_argument("--from", dest="kind", choices=("mix", "drums"), required=True, help="완성곡 그대로(mix) 또는 앱이 나눈 드럼 트랙(drums)")
    ap.add_argument("--parts", default="drums", help="drums일 때 더해서 넣을 트랙 이름(쉼표로)")
    ap.add_argument("--engine", choices=("app", "package"), default="app", help="app: 앱의 코드(tracktool.adtof, N6), package: ADTOF-pytorch 패키지")
    ap.add_argument("--hh-check", choices=("on", "off"), default="on", help="app일 때 하이햇 원자료로 없는 하이햇 거르기")
    ap.add_argument("--weights", help="package일 때 다른 .pth 가중치(없으면 패키지에 든 것)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--thresholds", default="0.22,0.24,0.32,0.22,0.30", help="KD,SD,TT,HH,CY 문턱값(원본 Frame_RNN의 값)")
    ap.add_argument("--truth", help="정답폴더(주면 바로 잰다)")
    ap.add_argument("--app", help="앱이 나눈 kick·snare·hh·toms 폴더(주면 앱의 지금 방법도 잰다)")
    ap.add_argument("--each", action="store_true")
    ap.add_argument("--json", help="잰 결과를 이 파일에")
    a = ap.parse_args(argv)

    thresholds = [float(v) for v in a.thresholds.split(",")]
    if len(thresholds) != 5:
        raise SystemExit("--thresholds는 다섯 개(KD,SD,TT,HH,CY)")
    inputs = find_inputs(a.sounds, a.kind, [p.strip() for p in a.parts.split(",") if p.strip()])
    if not inputs:
        raise SystemExit(f"넣을 소리를 찾지 못했어요: {a.sounds} (--from {a.kind})")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.engine == "package":
        model, device, wpath = load_model(a.weights, a.device)
    else:
        from tracktool import adtof as T
        if a.device == "cpu":
            import os
            os.environ["TRACKTOOL_ADTOF_CPU"] = "1"
        _, device = T.load()
        wpath = T.weights_path()
    songs = {}
    with tempfile.TemporaryDirectory() as tmp:
        for no, (song, files) in enumerate(inputs.items()):
            got = transcribe(model, device, mono(files, Path(tmp)), thresholds) if a.engine == "package" else app_hits(files, a.hh_check == "on")
            n = write_hits(out / f"{song}.txt", got)
            songs[song] = {"files": [f.name for f in files], "hits": n}
            print(f"곡{no}: 타점 {n}개 ({'+'.join(f.stem for f in files)})")
    (out / "_run.json").write_text(json.dumps({"from": a.kind, "parts": a.parts if a.kind == "drums" else "mix", "engine": a.engine,
                                               "hh_check": a.hh_check if a.engine == "app" else None, "weights": wpath.name,
                                               "sha256": sha256(wpath) if wpath.is_file() else None, "thresholds": thresholds, "device": device, "songs": songs},
                                              ensure_ascii=False, indent=1), encoding="utf-8")
    if not a.truth:
        return songs
    adtof = M.measure(out, a.truth, each=a.each, hits=True)
    print(M.report(adtof, hits=True))
    app = M.measure(a.app, a.truth, each=a.each) if a.app else None
    print("\n## 갈래마다 F1\n" + side_by_side(adtof, app))
    if a.json:
        res = {"adtof": M.summary(adtof["counts"]), "app": M.summary(app["counts"]) if app else None, "songs": adtof["songs"], "from": a.kind}
        Path(a.json).write_text(json.dumps({k: ({f"{int(round(t * 1000))}ms": s for t, s in v.items()} if isinstance(v, dict) else v)
                                            for k, v in res.items()}, ensure_ascii=False, indent=1), encoding="utf-8")
    return adtof, app


if __name__ == "__main__":
    main()

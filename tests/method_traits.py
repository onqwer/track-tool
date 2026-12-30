"""E3 방법 파일: tests/measure_real.py score 저장폴더 --part 짝 --method tests/method_traits.py

모델 출력의 `drums`를 세부 드럼(kick·snare·hh·toms)과 칸마다 견줘, 차이가 드럼다운 소리일 때만 고친다(tracktool/traits.py).
세부 트랙과 다른 트랙은 그대로 두므로 고르기(choose_stems)와 뒤 단계는 지금과 같다. 판정이 애매한 곡은 지금과 같다.

환경 변수
  TRAITS_MODE = fill(기본) | clean | both | only
     only: fill로 고친 `drums`만 남기고 세부 드럼을 지운다(갈라진 드럼을 막는 쪽, E5와 겹치니 견주기용)
  TRAITS_GUARD = 1(기본) | 0 — 1이면 지금 방식이 `drums`를 세부 드럼 없이 혼자 고르는 곡에서만 고친다.
     세부 드럼을 함께 고르면 plan._split_groups가 이미 세부를 쓰고, 고친 drums가 그 빼기를 흐트러뜨린다
     (합성 곡: 세부가 완벽할 때 드럼 70dB → 21dB). 0이면 늘 고친다(견주기용)
  TRAITS_FEAT = diff(기본) | parts — fill의 드럼다움을 차이 소리로 잴지, 세부 드럼 합으로 잴지
  TRAITS_AGREE = 수(기본 없음) — 곡마다 drums와 세부 드럼의 어택 상관(traits.agreement)이 이보다 낮으면 그 곡은 그대로
  TRAITS_LOG  = 파일 이름 — 곡마다 바꾼 칸 비율(음역별)을 한 줄씩 적는다. score의 --json 과 같은 순서다.
나빠지는 곡의 까닭 보기:
  python tests/method_traits.py why 기록.jsonl 결과.jsonl
칸마다 판정이 정답과 맞는지(앱의 뒤 단계 없이 모델 출력만):
  python tests/method_traits.py probe 저장폴더 [짝|홀]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import traits as T  # noqa: E402

SR = 44100
MODE = os.environ.get("TRAITS_MODE", "fill")
LOG = os.environ.get("TRAITS_LOG")
GUARD = os.environ.get("TRAITS_GUARD", "1") != "0"
FEAT = os.environ.get("TRAITS_FEAT", "diff")
AGREE = float(os.environ["TRAITS_AGREE"]) if os.environ.get("TRAITS_AGREE") else None


def kept(tracks: dict, mix: np.ndarray) -> set:
    """지금 방식(measure_real.finish와 같은 계산)이 따로 둘 트랙."""
    from tracktool import plan as PL
    names, x = list(tracks), np.stack(list(tracks.values()))
    f = int(SR * PL.FRAME_SEC)
    rms = lambda y: np.sqrt((y.mean(1)[:, :y.shape[2] // f * f].reshape(len(y), -1, f) ** 2).mean(-1))  # noqa: E731
    flat, m = x.reshape(len(x), -1).astype(np.float64), mix.reshape(-1).astype(np.float64)
    st = PL.choose_stems(names, flat @ flat.T, flat @ m, float(m @ m), rms(x), rms(mix[None])[0], mix.shape[1])
    return {s.name for s in st if s.keep}


def raw(tracks: dict, mix: np.ndarray) -> dict:
    parts = {k: tracks[k] for k in T.DRUM_PARTS if k in tracks}
    if "drums" not in tracks or not parts:
        info = {"skip": "drums 또는 세부 드럼 없음"}
        out = dict(tracks)
    elif GUARD and ("drums" not in (k := kept(tracks, mix)) or k & set(parts)):
        info = {"skip": "지금 방식이 drums를 혼자 고르지 않음", "kept": sorted(k & {"drums", *parts})}
        out = dict(tracks)
    else:
        mode = "fill" if MODE == "only" else MODE
        d, g = T.merge_drums(tracks["drums"], parts, mix, SR, mode, FEAT, AGREE)
        out = dict(tracks)
        out["drums"] = d.astype(tracks["drums"].dtype)
        if MODE == "only":
            for k in parts:
                out.pop(k)
        e = lambda x: float((x.astype(np.float64) ** 2).sum())  # noqa: E731
        info = {"parts": sorted(parts), "moved": T.report(g, tracks["drums"], SR),
                "energy_db": round(10 * np.log10((e(out["drums"]) + 1e-12) / (e(tracks["drums"]) + 1e-12)), 2)}
    if LOG:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"mode": MODE, **info}, ensure_ascii=False) + "\n")
    return out


def why(log: str, result: str):
    """드럼 점수 차이가 바꾼 양·음역과 어떻게 함께 움직이는지. 나빠진 곡을 먼저 보여 준다."""
    a = [json.loads(x) for x in Path(log).read_text(encoding="utf-8").splitlines() if x.strip()]
    b = [json.loads(x) for x in Path(result).read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = []
    for x, r in zip(a[-len(b):], b):
        if "new" in r:
            rows.append((r["new"]["d"] - r["now"]["d"], r["new"]["o"] - r["now"]["o"], r["name"], x))
    for dd, do, name, x in sorted(rows, key=lambda t: t[0]):
        print(f"드럼 {dd:+.2f} 나머지 {do:+.2f}  {name[:30]:30s} {x.get('moved')} 드럼크기 {x.get('energy_db')}dB {x.get('parts')}")
    if len(rows) > 2:
        for k in ("low<250", "mid250-2.5k", "high>2.5k"):
            m = np.array([r[3].get("moved", {}).get(k, 0) for r in rows])
            d = np.array([r[0] for r in rows])
            if m.std() > 0:
                print(f"{k}: 바꾼 비율과 드럼 차이의 상관 {np.corrcoef(m, d)[0, 1]:+.2f}")


def probe(folder: str, part: str | None = None):
    """저장한 모델 출력과 정답 드럼으로, 칸(순간·음역)마다 `drums`와 세부 드럼 합 가운데 정답에 가까운 쪽(정답 판정)과
    traits의 판정이 맞는지 본다. 음역별 '세부가 맞는 칸' 에너지 비율, 바꾼 칸이 맞은 비율, 놓친 비율, 원자료 SDR."""
    for f in sorted(Path(folder).glob("*.npz")):
        i = int(f.stem)
        if part and (i % 2 == 1) != (part == "홀"):
            continue
        z = np.load(f)
        tr = {k[2:]: z[k] for k in z.files if k[:2] == "R_"}
        parts = {k: tr[k] for k in T.DRUM_PARTS if k in tr}
        if "drums" not in tr or not parts:
            print(f"{i:02d} 세부 드럼 없음")
            continue
        mix, true = z["mix"], z["T_d"]
        new, g = T.merge_drums(tr["drums"], parts, mix, SR, MODE if MODE != "only" else "fill", FEAT, AGREE)
        D = T._spec(tr["drums"], SR)
        Y = G = T._spec(true, SR)
        C = sum(T._spec(x, SR) * T._prior(k, SR) for k, x in parts.items())
        w = (np.abs(G) ** 2).mean(0)
        c_ok = ((np.abs(C - Y) ** 2).mean(0) < (np.abs(D - Y) ** 2).mean(0))
        fr = T._freqs(SR)[:, None]
        share = {b: round(float((w * c_ok * m).sum() / ((w * m).sum() + 1e-20)), 2)
                 for b, m in (("저", fr < 250), ("중", (fr >= 250) & (fr < 2500)), ("고", fr >= 2500))}
        moved = g > 0.5
        hit = float((w * moved * c_ok).sum() / ((w * moved).sum() + 1e-20))
        miss = float((w * c_ok * ~moved).sum() / ((w * c_ok).sum() + 1e-20))
        s = lambda est: 10 * np.log10((true ** 2).sum() / (((true - est) ** 2).sum() + 1e-9))  # noqa: E731
        print(f"{i:02d} {str(z['name'])[:24]:24s} 세부가 맞는 칸 {share} 바꾼 칸 {moved.mean():.3f} 맞음 {hit:.2f} "
              f"놓침 {miss:.2f} | 원자료 SDR drums {s(tr['drums']):5.2f} 세부합 {s(sum(parts.values())):5.2f} 고친것 {s(new):5.2f}"
              f" | 어택 상관 {T.agreement(tr['drums'], parts, SR):+.2f}")
        why = causes(D, C, (np.abs(T._spec(mix, SR)) ** 2).mean(0), w * c_ok * ~moved, fr[:, 0])
        print("     놓친 까닭(놓친 에너지 중 %, 저/중/고): " + "  ".join(f"{k} {v}" for k, v in why.items()))


def causes(D, C, pm, missed, f) -> dict:
    """놓친 칸(정답은 세부 쪽인데 바꾸지 않음)이 어느 문에서 막혔나. 문은 merge_drums(fill)의 순서대로:
    조용(원곡 -40dB 아래) → 세부가 더 작음(차이 0 아래) → 차이 부족(0~GAP_DB) → 드럼답지 않음(나머지)."""
    pd, pc = (np.abs(D) ** 2).mean(0), (np.abs(C) ** 2).mean(0)
    ratio = 10 * np.log10((pc + 1e-20) / (pd + 1e-20))
    quiet = pm <= pm.max(0, keepdims=True) * 1e-4
    gates = {"조용": quiet, "세부작음": ~quiet & (ratio <= 0), "차이부족": ~quiet & (ratio > 0) & (ratio < 2 * T.GAP_DB)}
    gates["드럼답지않음"] = ~quiet & (ratio >= 2 * T.GAP_DB)
    out = {}
    for k, m in gates.items():
        cells = []
        for b in (f < 250, (f >= 250) & (f < 2500), f >= 2500):
            tot = (missed * b[:, None]).sum() + 1e-20
            cells.append(f"{100 * (missed * m * b[:, None]).sum() / tot:.0f}")
        out[k] = "/".join(cells)
    return out


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "why":
        why(sys.argv[2], sys.argv[3])
    elif len(sys.argv) in (3, 4) and sys.argv[1] == "probe":
        probe(sys.argv[2], sys.argv[3] if len(sys.argv) == 4 else None)
    else:
        print(__doc__)

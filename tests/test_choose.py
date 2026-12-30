"""갈라진 드럼 막기(E5): choose_stems가 `drums`와 세부 드럼(kick·snare·hh·toms)을 함께 골라
드럼 트랙만 들으면 킥이 비는 경우를 재현하고, 고친 뒤에는 드럼이 한 트랙으로 남는지 본다.

   python tests/test_choose.py                      # 시험(1분 안)
   python tests/test_choose.py count 저장폴더        # measure_real.py cache로 저장한 곡에서 갈라지는 곡 수 전→뒤
   python tests/measure_real.py score 저장폴더 --part 짝 --method tests/test_choose.py   # fold_drums를 넣었을 때 SDR 차이

--method로 불러오면 plan._grow 뒤에 plan.fold_drums를 부르도록 바꿔치기한다(앱의 apply_plan에 넣을 자리와 같다)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracktool import plan as PL  # noqa: E402

SR = 44100
KIT = set(PL.CHILDREN[PL.DRUMS])


def inputs(raw: dict[str, np.ndarray], mix: np.ndarray):
    """measure_real.finish와 같은 방법으로 choose_stems의 입력을 만든다."""
    names, x = list(raw), np.stack(list(raw.values()))
    f = int(SR * PL.FRAME_SEC)
    rms = lambda y: np.sqrt((y.mean(1)[:, :y.shape[2] // f * f].reshape(len(y), -1, f) ** 2).mean(-1))  # noqa: E731
    flat, m = x.reshape(len(x), -1).astype(np.float64), mix.reshape(-1).astype(np.float64)
    return names, flat @ flat.T, flat @ m, float(m @ m), rms(x), rms(mix[None])[0], mix.shape[1]


def kept(raw, mix, old=False) -> set[str]:
    real = PL._one_drum_set
    if old:  # 고치기 전(origin/main)과 같은 고르기
        PL._one_drum_set = lambda names, k, *a: k
    try:
        return {s.name for s in PL.choose_stems(*inputs(raw, mix)) if s.keep}
    finally:
        PL._one_drum_set = real


def split(keep: set[str]) -> bool:
    return PL.DRUMS in keep and bool(keep & KIT)


# ---------- 시험용 소리 ----------
def song(seed: int, kick_in_drums: float, kick_db: float = 0.0, extra=(), kick_gain: float = 1.0):
    rng = np.random.default_rng(seed)
    n = 7 * SR
    t = np.arange(n) / SR
    beat = 60 / rng.uniform(90, 140)

    def hits(every, offset, decay, sig):
        env = np.zeros(n)
        for at in np.arange(offset, 7, every):
            i = int(at * SR)
            env[i:] += np.exp(-(t[i:] - t[i]) / decay) * rng.uniform(0.7, 1.0)
        return env * sig

    def st(x, pan=0.5):
        return np.stack([x * (1 - pan) * 2 ** .5, x * pan * 2 ** .5]).astype(np.float32)

    noise = lambda: rng.standard_normal(n)  # noqa: E731
    true = {
        "kick": st(hits(beat, 0, 0.12, np.sin(2 * np.pi * 55 * t)) * 0.5 * 10 ** (kick_db / 20)),
        "snare": st(hits(2 * beat, beat, 0.08, noise()) * 0.35),
        "hh": st(hits(beat / 2, 0, 0.03, np.diff(noise(), prepend=0)) * 0.1, 0.6),
        "cym": st(hits(4 * beat, 0, 0.8, noise()) * 0.06, 0.4),
        "bass": st(np.sin(2 * np.pi * rng.choice([41.2, 55, 61.7]) * t) * 0.15),
        "voc": st(sum(np.sin(2 * np.pi * 220 * h * t) / h for h in range(1, 6)) * 0.08 * (np.sin(t * 1.3) > -0.3)),
        "gtr": st(sum(np.sin(2 * np.pi * 330 * h * t + h) / h ** 1.5 for h in range(1, 8)) * 0.05, 0.3),
        "pno": st(sum(np.sin(2 * np.pi * 262 * h * t) / h ** 2 for h in range(1, 6)) * 0.05, 0.7),
    }
    for k in extra:
        true[k] = st(np.sin(2 * np.pi * rng.uniform(400, 900) * t) * 0.04 * (np.sin(t * rng.uniform(1, 3)) > 0), rng.uniform())
    mix = sum(true.values())
    leak = lambda a, b, s: (a + s * b).astype(np.float32)  # noqa: E731  모델이 다른 소리를 조금 섞어 내놓음
    raw = {
        "drums": leak(true["snare"] + true["hh"] + true["cym"] + kick_in_drums * true["kick"], true["bass"], 0.03),
        "kick": leak(kick_gain * true["kick"], true["snare"], 0.05),  # 모델은 세부 트랙을 작게 내기도 한다
        "snare": leak(0.9 * true["snare"], true["hh"], 0.1),
        "hh": leak(true["hh"], true["cym"], 0.3),
        "bass": leak(true["bass"], true["kick"], 0.05),
        "vocals": leak(true["voc"], true["gtr"], 0.1),
        "guitar": leak(true["gtr"], true["pno"], 0.15),
        "keys": leak(true["pno"], true["gtr"], 0.1),
        **{f"x{i}" if k not in ("synth", "organ") else k: true[k] for i, k in enumerate(extra)},
    }
    return raw, mix, true


def test_split_found_and_fixed():
    rows = []
    for share in (0.12, 0.3, 0.45, 0.58):  # 실제 곡에서 잰 '킥 음역 중 drums에 든 비율'
        for seed in range(18):  # 곡에 따라 drums 없이 세부만 고르기도 해서(아래 count가 따로 센다), 갈리는 곡을 찾는다
            raw, mix, _ = song(seed // 6, share, kick_db=(0, 4)[seed % 2], kick_gain=(1, 0.7, 0.5)[seed // 2 % 3])
            old, new = kept(raw, mix, old=True), kept(raw, mix)
            if split(old):
                break
        rows.append((share, seed, sorted(old), sorted(new)))
        assert split(old), (share, old)  # 고치기 전에는 drums와 kick을 함께 고른다(문제 재현)
        assert old - KIT - {PL.DRUMS} == new - KIT - {PL.DRUMS}, (old, new)  # 다른 악기는 그대로
        # 킥을 빼면 원곡의 1% 넘게 잃으므로 고르기는 둘 다 두고, apply_plan 길에서 한 트랙으로 합친다
        tracks = {k: raw[k].copy() for k in new}
        PL._split_groups(tracks, mix)
        PL._grow(tracks, mix)
        PL.fold_drums(tracks)
        assert not split(set(tracks)) and PL.DRUMS in tracks, list(tracks)
    print("갈라짐 재현 (킥이 drums에 든 비율, 곡, 전, 고르기 뒤):", *rows, sep="\n  ")


def test_drop_when_cheap():
    """세부가 drums에 거의 다 들어 있어 따로 두어도 1% 안쪽으로만 나아지면 drums만 둔다."""
    raw, mix, _ = song(3, 0.97)
    names, gram, dot, energy, *_ = inputs(raw, mix)
    both = [names.index(k) for k in ("drums", "kick", "bass", "vocals")]
    got = PL._one_drum_set(names, both, gram, dot, energy)
    assert [names[i] for i in got] == ["drums", "bass", "vocals"], [names[i] for i in got]
    alone = [names.index(k) for k in ("kick", "snare", "bass")]  # drums를 고르지 않았으면 손대지 않는다
    assert PL._one_drum_set(names, alone, gram, dot, energy) == alone


def test_fold_keeps_kick_in_drums():
    """고른 뒤 apply_plan의 길(_split_groups → _grow → fold_drums)에서 드럼 트랙에 킥이 다시 들고, 합은 그대로."""
    raw, mix, true = song(0, 0.3)
    keep = kept(raw, mix)
    assert split(keep), keep
    tracks = {k: raw[k].copy() for k in keep}
    PL._split_groups(tracks, mix)
    PL._grow(tracks, mix)
    total = sum(tracks.values())
    share = lambda a: float(np.sum(a * true["kick"]) / np.sum(true["kick"] ** 2))  # noqa: E731  드럼 트랙에 든 킥의 몫
    before = share(tracks["drums"])
    PL.fold_drums(tracks)
    assert not set(tracks) & KIT and np.allclose(sum(tracks.values()), total, atol=1e-5)
    after = share(tracks["drums"])
    assert before < 0.5 < 0.9 < after < 1.1, (before, after)
    print(f"드럼 트랙에 든 킥: 합치기 전 {before:.2f} → 뒤 {after:.2f}")
    only = {"kick": raw["kick"].copy(), "bass": raw["bass"].copy()}  # 세부만 고른 경우는 그대로
    PL.fold_drums(only)
    assert set(only) == {"kick", "bass"}


def test_others_unchanged():
    """드럼이 갈리지 않는 곡·여러 악기 조합에서 고르기가 고치기 전과 똑같다. 갈리는 곡도 드럼 밖은 같다."""
    same = 0
    for seed in range(12):
        share = (0.95, 0.6, 0.3, 1.0)[seed % 4]
        extra = (("synth",), ("organ", "z"), (), ("a", "b", "c"))[seed % 4]
        raw, mix, _ = song(100 + seed, share, kick_db=(-6, 0, 3, -3)[seed % 4], extra=extra)
        if seed % 3 == 0:
            raw.pop("kick")
        old, new = kept(raw, mix, old=True), kept(raw, mix)
        assert old - KIT - {PL.DRUMS} == new - KIT - {PL.DRUMS}, (seed, old, new)
        assert not split(new) or (PL.DRUMS in new and new & KIT <= old & KIT)
        if not split(old):
            assert old == new, (seed, old, new)
            same += 1
    assert same >= 4, same
    print(f"드럼 밖 고르기 12곡 모두 같음, 안 갈린 {same}곡은 전부 같음")


# ---------- PC에서: 저장한 실제 곡으로 세기 ----------
def count(folder: Path):
    rows = {"짝": [0, 0, 0, 0, 0], "홀": [0, 0, 0, 0, 0]}  # 곡 수, 전 갈림, 뒤 갈림(고르기만), 뒤 갈림(fold_drums까지), drums 없이 세부만
    for f in sorted(folder.glob("*.npz")):
        z = np.load(f)
        raw, mix = {k[2:]: z[k] for k in z.files if k[:2] == "R_"}, z["mix"]
        old, new = kept(raw, mix, old=True), kept(raw, mix)
        final = (new - KIT) if PL.DRUMS in new else new  # fold_drums 뒤의 트랙 이름
        r = rows["홀" if int(f.stem) % 2 else "짝"]
        r[0] += 1
        r[1] += split(old)
        r[2] += split(new)
        r[3] += split(final)
        r[4] += PL.DRUMS not in new and bool(new & KIT)
        if split(old) or split(new) or (PL.DRUMS not in new and new & KIT):
            d = raw.get("drums")
            ins = {c: round(float(np.sum(raw[c] * d) / max(np.sum(raw[c] ** 2), 1e-12)), 2) for c in KIT & old}
            print(f"{f.stem} {z['name']}: 전 {sorted(old & (KIT | {'drums'}))} → 뒤 {sorted(new & (KIT | {'drums'}))}"
                  f" | 세부가 drums에 든 몫 {ins} | 드럼 밖 같음 {old - KIT - {'drums'} == new - KIT - {'drums'}}")
    for p, (n, a, b, c, e) in rows.items():
        print(f"{p}수 {n}곡: 갈라지는 곡 {a} → 고르기만 고친 뒤 {b} → fold_drums까지 {c} | drums 없이 세부만 고른 곡 {e}(이 일에서 안 고침)")


def raw(tracks, mix):  # measure_real.py --method 용: 모델 출력은 그대로
    return tracks


if __name__ != "__main__":  # measure_real.py --method로 불릴 때: apply_plan에 넣을 자리(_grow 뒤)에 fold_drums
    _grow = PL._grow

    def _grow_fold(tracks, mix):
        _grow(tracks, mix)
        PL.fold_drums(tracks)
    PL._grow = _grow_fold

if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "count":
        count(Path(sys.argv[2]))
    else:
        test_split_found_and_fixed()
        test_drop_when_cheap()
        test_fold_keeps_kick_in_drums()
        test_others_unchanged()
        print("갈라진 드럼 막기 통과")

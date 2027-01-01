"""라인의 음표를 알려 주면 그 라인의 소리만 골라내는 신경망을 가르친다(lines.py 마지막 단계 voices._fit을 대신할 후보).
크기만 나누는 지금 방법은 정답을 알아도 평균 14 dB쯤이 끝이라, 위상까지 고치는 방법이 있어야 20 dB에 갈 수 있다.
python tests/train_part.py make <자료 폴더> <첫 씨앗> <곡 수>       배울 곡 만들기(make_lines.py, 고르기·확인과 다른 씨앗)
python tests/train_part.py fit <자료 폴더> <나갈 pt> <분> [묶음]     정한 시간만큼 배우고 5분마다 저장한다. 나갈 pt가 있으면 이어서 배운다
python tests/train_part.py test <make_lines 폴더> <pt>               정답 음표를 주고 라인마다 SDR을 _fit과 견준다(4~16초)"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
SR, NFFT, HOP, CUT = 44100, 2048, 512, 768  # CUT 칸(약 16.5 kHz) 위는 지금 방법대로 둔다
SPAN = 256  # 한 번에 보는 칸 수(약 3초)


def make(folder, seed):
    import make_lines
    f = Path(folder) / f"{seed}.npz"
    if f.exists():
        return
    y, N, _ = make_lines.song(seed)
    top = np.abs(y).max()
    np.savez(f, y=(y / top * 32767).astype(np.int16), notes=N.astype(np.float32))


def comb(pitch, size):
    w, f0 = np.zeros(size, np.float32), 440 * 2 ** ((pitch - 69) / 12)
    for k in range(1, 60):
        c = f0 * k * NFFT / SR
        if c > size - 3:
            break
        b = np.arange(max(int(c) - 2, 0), int(c) + 4)
        w[b] = np.maximum(w[b], np.maximum(0, 1 - np.abs(b - c) / 2.5) / k ** .5)
    return w


def maps(notes, start, frames, combs={}):  # noqa: B006
    """(울리는 음의 배음 자리, 막 시작한 음의 배음 자리) 2 × CUT × frames"""
    out = np.zeros((2, CUT, frames), np.float32)
    for s, e, p in notes:
        a, b = s * SR / HOP - start, (e + .1) * SR / HOP - start
        if b <= 0 or a >= frames:
            continue
        p = int(p)
        if p not in combs:
            combs[p] = comb(p, CUT)
        t = np.arange(max(int(a), 0), min(int(b) + 1, frames))
        out[0][:, t] = np.maximum(out[0][:, t], combs[p][:, None])
        t = np.arange(max(int(a) - 1, 0), min(int(a) + 5, frames))
        if len(t):
            out[1][:, t] = np.maximum(out[1][:, t], combs[p][:, None])
    return out


def net():
    import torch
    from torch import nn

    class Res(nn.Module):
        def __init__(self, a, b, hole=1):
            super().__init__()
            self.f = nn.Sequential(nn.GroupNorm(4, a), nn.GELU(), nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(4, b), nn.GELU(), nn.Conv2d(b, b, 3, padding=(1, hole), dilation=(1, hole)))
            self.g = nn.Conv2d(a, b, 1) if a != b else nn.Identity()

        def forward(self, x):
            return self.f(x) + self.g(x)

    class Net(nn.Module):
        def __init__(self, w=(32, 64, 96, 128, 160)):
            super().__init__()
            self.inp = nn.Conv2d(4 + 1 + 4 + 1, w[0], 3, padding=1)  # 소리, 크기, 이 라인과 다른 라인의 음표, 높이 자리
            self.down = nn.ModuleList(Res(a, b) for a, b in zip((w[0], *w[:-1]), w))
            self.mid = nn.Sequential(Res(w[-1], w[-1], 2), Res(w[-1], w[-1], 4))
            self.up = nn.ModuleList(Res(a + b, b) for a, b in zip((w[-1], *w[:0:-1]), w[::-1]))
            self.out = nn.Conv2d(w[0], 8, 3, padding=1)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

        def forward(self, X, M):
            """X: B×2×CUT×T 복소, M: B×4×CUT×T → 이 라인의 복소 스펙트럼"""
            size = X.abs().square().mean((1, 2, 3), keepdim=True).sqrt() + 1e-6
            x = torch.cat([X.real, X.imag], 1) / size
            loud = x.square().sum(1, keepdim=True).add(1e-4).log() / 5
            x = x / (x.square().sum(1, keepdim=True) + 1e-3) ** .25
            high = torch.linspace(-1, 1, x.shape[2], device=x.device)[None, None, :, None].expand(len(x), 1, -1, x.shape[3])
            h, keep = self.inp(torch.cat([x, loud, M, high], 1)), []
            for d in self.down:
                h = d(h)
                keep.append(h)
                h = nn.functional.avg_pool2d(h, 2)
            h = self.mid(h)
            for u, k in zip(self.up, keep[::-1]):
                h = u(torch.cat([nn.functional.interpolate(h, scale_factor=2.), k], 1))
            a = self.out(h).float()
            mask = torch.complex(a[:, :2] + .5, a[:, 2:4])  # 가면에, 가면으로 못 만드는 소리를 조금 더한다
            return X * mask + torch.complex(a[:, 4:6], a[:, 6:8]) * size * .1

    return Net()


def stft(x):
    import torch
    return torch.stft(x.reshape(-1, x.shape[-1]), NFFT, HOP, window=torch.hann_window(NFFT, device=x.device), return_complex=True).reshape(*x.shape[:-1], NFFT // 2 + 1, -1)


def crop(f, rng):
    """한 곡에서 3초와 라인 하나 → (섞인 소리, 그 라인, 음표 그림)"""
    z = np.load(f)
    y, N = z["y"], z["notes"]
    n = (SPAN - 1) * HOP
    a = int(rng.integers(0, max(y.shape[2] - n, 1)) // HOP)
    y = y[:, :, a * HOP:a * HOP + n].astype(np.float32) / 32767
    y = y * (10 ** (rng.uniform(-8, 4, len(y)) / 20))[:, None, None].astype(np.float32)
    if rng.random() < .5:
        y = y[:, ::-1]
    live = [j for j in range(len(y)) if (y[j] ** 2).mean() > 1e-7] or [0]
    j = int(rng.choice(live))
    N = N[rng.random(len(N)) > .03]  # 가끔 음표가 빠진다
    return y.sum(0), y[j].copy(), np.concatenate([maps(N[N[:, 3] == j][:, :3], a, SPAN), maps(N[N[:, 3] != j][:, :3], a, SPAN)])


class Crops:
    def __init__(self, files, count):
        self.files, self.count = files, count

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        rng = np.random.default_rng()
        return crop(self.files[int(rng.integers(len(self.files)))], rng)


def fit(folder, out, minutes, batch):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    files = sorted(Path(folder).glob("*.npz"))
    hold, files = files[:16], files[16:]
    m = net().to(dev)
    opt, step, spent = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=.01), 0, 0.
    if Path(out).exists():
        s = torch.load(out, map_location=dev)
        m.load_state_dict(s["net"])
        opt.load_state_dict(s["opt"])
        step, spent = s["step"], s["spent"]
    scale = torch.amp.GradScaler(dev, enabled=dev == "cuda")
    rng = np.random.default_rng(0)
    check = [crop(f, rng) for f in hold for _ in range(2)]
    print(dev, len(files), "곡, 값", sum(p.numel() for p in m.parameters()), "이어서", step, flush=True)

    def loss(x, y, M):
        X = stft(x)[:, :, :CUT]
        with torch.autocast(dev, torch.float16, enabled=dev == "cuda"):
            Z = m(X, M)
        Y = stft(y)[:, :, :CUT]
        err, all_ = (Z - Y).abs().square().sum((1, 2, 3)), Y.abs().square().sum((1, 2, 3))
        return 10 * torch.log10((err + 1e-3 * X.abs().square().sum((1, 2, 3)) * .1 + 1e-6) / (all_ + 1e-6))
    t0 = last = time.time()
    seen = []
    load = torch.utils.data.DataLoader(Crops(files, 10 ** 9), batch, num_workers=4, persistent_workers=True)
    for x, y, M in load:
        for g in opt.param_groups:  # 천천히 올렸다가, 온 시간(spent+minutes) 끝으로 갈수록 내린다
            g["lr"] = 1e-3 * min((step + 1) / 500, 1) * max(1 - (time.time() - t0) / 60 / minutes, .03) ** .5
        v = loss(*(a.to(dev) for a in (x, y, M))).mean()
        opt.zero_grad()
        scale.scale(v).backward()
        scale.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
        scale.step(opt)
        scale.update()
        seen.append(v.item())
        step += 1
        done = time.time() - t0 > minutes * 60
        if done or time.time() - last > 300:
            last = time.time()
            m.eval()
            with torch.no_grad():
                h = [-loss(*(torch.as_tensor(a[None].copy(), device=dev) for a in c)).item() for c in check]
            m.train()
            s = {"net": m.state_dict(), "opt": opt.state_dict(), "step": step, "spent": spent + (time.time() - t0) / 60}
            torch.save(s, str(out) + ".part")
            Path(str(out) + ".part").replace(out)
            print(f"{s['spent']:.0f}분 {step}번: 배우는 곡 {-np.mean(seen):.2f} dB, 남긴 곡 {np.mean(h):.2f} dB", flush=True)
            seen = []
        if done:
            break


def run(m, x, notes, role, dev):
    """라인마다의 소리. 모두 더하면 x가 되게 남는 차이를 크기대로 나눈다."""
    import torch
    k = int(role.max()) + 1
    X = stft(torch.as_tensor(x, device=dev))
    T = X.shape[-1]
    Y = torch.zeros((k, *X.shape), dtype=X.dtype, device=dev)
    W = torch.zeros(T, device=dev)
    fade = torch.hann_window(SPAN + 2, periodic=False, device=dev)[1:-1]
    with torch.inference_mode():
        for a in range(0, max(T - SPAN // 2, 1), SPAN // 2):
            n = min(SPAN, T - a)
            part = torch.zeros((1, 2, CUT, SPAN), dtype=X.dtype, device=dev)
            part[0, :, :, :n] = X[:, :CUT, a:a + n]
            for j in range(k):
                M = np.concatenate([maps(notes[role == j][:, :3], a, SPAN), maps(notes[role != j][:, :3], a, SPAN)])
                Y[j, :, :CUT, a:a + n] += m(part, torch.as_tensor(M[None], device=dev))[0, :, :, :n] * fade[:n]
            W[a:a + n] += fade[:n]
        Y = Y / (W + 1e-9)
        size = Y.abs().square() + 1e-9
        Y = Y + (X - Y.sum(0)) * size / size.sum(0)
        return torch.istft(Y.reshape(-1, *Y.shape[2:]), NFFT, HOP, window=torch.hann_window(NFFT, device=dev), length=x.shape[1]).reshape(k, 2, -1).cpu().numpy()


def test(folder, weights):
    import torch
    from measure_lines import sdr
    from tracktool import lines
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = net().to(dev).eval()
    m.load_state_dict(torch.load(weights, map_location=dev)["net"])
    rows = []
    for f in sorted(Path(folder).glob("*.npz")):
        z = np.load(f)
        N, a, b = z["notes"], 4, 16
        y = np.array([z[f"line_{j}"] for j in range(len(z["kind"]))])[:, :, a * SR:b * SR]
        N = N[(N[:, 1] > a) & (N[:, 0] < b)].copy()
        N[:, :2] = np.clip(N[:, :2] - a, 0, b - a)
        x, t = y.sum(0), N[:, 3].astype(int)
        if len(set(t)) < len(y):
            continue
        rows.append([sdr(y, q) for q in (lines.separate(x, SR, N, t, dev), run(m, x, N, t, dev))])
        print(f.stem, np.round(rows[-1], 1), flush=True)
    print("평균: 지금 방법 {:.2f}, 새 방법 {:.2f} dB, 나아진 곡 {}/{}".format(*np.mean(rows, 0), sum(b > a for a, b in rows), len(rows)))


if __name__ == "__main__":
    if sys.argv[1] == "make":
        from multiprocessing import Pool
        Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
        a = int(sys.argv[3])
        with Pool(4) as P:
            P.starmap(make, [(sys.argv[2], s) for s in range(a, a + int(sys.argv[4]))], chunksize=2)
    elif sys.argv[1] == "fit":
        fit(sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 4)
    else:
        test(sys.argv[2], sys.argv[3])

"""Stem Fission 큰 모델로 다시 듣기를 잰다(그래픽카드용, 짝수 25곡만). measure_stemfission.py의 결과에서 시작한다.
python measure_relisten.py <stem-fission 소스> <가중치 폴더> <musdb7 test 폴더> <저장 폴더> <겹침 1|2|4> <처음 결과 폴더> <방법 more|clean> [bfloat16|float16]
more : 되풀이를 3번에서 6번으로 늘린다.
clean: 이미 찾은 다른 트랙을 원곡에서 빼고 다시 듣는다. 드럼과 베이스는 보컬을 뺀 소리에서, 보컬은 드럼과 베이스를 뺀 소리에서.
       CUT만큼만 뺀다(앱의 다시 듣기와 같은 0.8. 여기서 고르지 않은 값이다)."""
import hashlib, json, subprocess, sys, time
from pathlib import Path
import numpy as np, torch, imageio_ffmpeg
src, wdir, data, out, overlap, first, how = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5]), Path(sys.argv[6]), sys.argv[7]
sys.path.insert(0, src)
import torch.nn.functional as F
import stem_fission.separator as SP
from stem_fission.pipeline import StemSeparator

def fwd(self, x, _c=128):  # 메모리를 아끼려고 프레임을 나눠 계산(결과는 같음)
    outs = []
    for z in x.split(_c, 1):
        b, f, _, _ = z.shape
        k, v = self.key_value(self.norm(z)).flatten(0, 1).unflatten(-1, (self.heads, 2, -1)).permute(3, 0, 2, 1, 4)
        q = self.queries.expand(b * f, -1, -1, -1)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=self.bias)
        a = self.out(a.transpose(1, 2).flatten(-2)).unflatten(0, (b, f))
        val, g = self.feed_forward_in(self.feed_forward_norm(a)).chunk(2, dim=-1)
        outs.append(a + self.feed_forward_out(val * F.silu(g)))
    return torch.cat(outs, 1)
SP.SpectralAttention.forward = fwd
_tb = SP.TransformerBlock.forward
SP.TransformerBlock.forward = lambda self, x, rot: torch.cat([_tb(self, z, rot) for z in x.split(64, 0)], 0)

for f in wdir.glob('stem-fission-v1-Large-*.pt'):
    h = hashlib.sha256(f.read_bytes()).hexdigest()[:8]
    assert f.stem.endswith(h), f'깨진 파일 {f}'

SR = 44100
def stems(p):
    exe, g = imageio_ffmpeg.get_ffmpeg_exe(), {}
    for n, i in (('d', 1), ('b', 2), ('o', 3), ('v', 4)):
        r = subprocess.run([exe, '-v', 'error', '-i', str(p), '-map', f'0:a:{i}', '-ar', str(SR), '-ac', '2', '-f', 'f32le', '-'], capture_output=True, check=True).stdout
        g[n] = np.frombuffer(r, '<f4').reshape(-1, 2).T
    m = min(x.shape[1] for x in g.values())
    return {a: x[:, :m].copy() for a, x in g.items()}
sdr = lambda a, b: float(10 * np.log10((a ** 2).sum() / (((a - b) ** 2).sum() + 1e-9) + 1e-9))

DTYPE = getattr(torch, sys.argv[8] if len(sys.argv) > 8 else 'bfloat16')
CUT = 0.8
S = StemSeparator.from_pretrained('v1-Large', quality='highest', weights_dir=str(wdir), dtype=DTYPE)
S.overlap, S.residual = overlap, None
S.passes = 6 if how == 'more' else 3
seps, NAME = dict(S.separators), {'v': 'vocals', 'd': 'drums', 'b': 'bass'}

def hear(x, k):
    n = x.shape[1]
    S.separators, S.stems = {(NAME[k],): seps[(NAME[k],)]}, (NAME[k],)
    y = S.separate(torch.from_numpy(np.concatenate([x[:, ::-1], x, x[:, ::-1]], 1).copy()), SR)
    return y[NAME[k]].numpy()[:, n:2 * n]

out.mkdir(parents=True, exist_ok=True)
rows, base = [], []
for i, f in enumerate(sorted(data.glob('*.mp4'))):
    if i % 2:  # 홀수 곡은 확인용이라 열지 않는다
        continue
    p, t = out / f'{i:02d}.npz', time.time()
    T = stems(f); mix = sum(T.values()); one = np.load(first / f'{i:02d}.npz')
    if not p.exists():
        if how == 'more':
            y = {k: hear(mix, k) for k in 'dvb'}
        else:
            y = {k: hear(mix - np.float32(CUT) * one['v'], k) for k in 'db'}
            y['v'] = hear(mix - np.float32(CUT) * (one['d'] + one['b']), 'v')
        np.savez(p, **y, o=mix - sum(y.values()))
    z = np.load(p)
    base.append([sdr(T[k], one[k]) for k in 'dvbo'])
    rows.append([sdr(T[k], z[k]) for k in 'dvbo'])
    print(i, '처음', np.round(base[-1], 2), '다시', np.round(rows[-1], 2), round(time.time() - t, 1), '초', flush=True)
a, b = np.array(base), np.array(rows)
pick = np.random.default_rng(0).integers(0, len(a), (4000, len(a)))
lo, hi = np.percentile((b - a)[pick].mean(1), [2.5, 97.5], axis=0)
for j, k in enumerate(('드럼', '보컬', '베이스', '나머지')):
    print(f'{k} 처음 {a[:, j].mean():.2f} 다시 {b[:, j].mean():.2f} 차이 {(b - a)[:, j].mean():+.2f} [95% {lo[j]:+.2f} ~ {hi[j]:+.2f}] 나빠진 곡 {((b - a)[:, j] < -.1).sum()} 가장 나쁜 곡 {(b - a)[:, j].min():+.1f}')

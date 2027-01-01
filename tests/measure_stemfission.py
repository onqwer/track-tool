"""Stem Fission 출력을 저장한다(그래픽카드용). 기본은 방법을 고르는 짝수 25곡.
python run_sf.py <stem-fission 소스> <가중치 폴더> <musdb7 test 폴더> <저장 폴더> <조각 겹침 1|2|4> <되풀이 1|3> [v1-Large|v1-Small] [bfloat16|float16] [짝|홀]
홀은 확인용이다. 방법을 다 정한 뒤 한 번만 쓴다.
RTX 20 계열은 bfloat16이 매우 느리니 float16을 쓴다(짝수 25곡 평균 차이 0.01dB 안).
가중치 파일은 이름 끝 8자리가 SHA-256 앞자리다. 여기서 확인한다."""
import hashlib, json, subprocess, sys, time
from pathlib import Path
import numpy as np, torch, imageio_ffmpeg
src, wdir, data, out, overlap, passes = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
sys.path.insert(0, src)
MODEL = sys.argv[7] if len(sys.argv) > 7 else 'v1-Large'
ODD = len(sys.argv) > 9 and sys.argv[9] == '홀'
DTYPE = getattr(torch, sys.argv[8] if len(sys.argv) > 8 else 'bfloat16')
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

for f in wdir.glob(f'stem-fission-{MODEL}-*.pt'):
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

S = StemSeparator.from_pretrained(MODEL, quality='highest', weights_dir=str(wdir), dtype=DTYPE)
S.overlap, S.passes = overlap, passes
out.mkdir(parents=True, exist_ok=True)
rows = []
for i, f in enumerate(sorted(data.glob('*.mp4'))):
    if (i % 2 == 1) != ODD:
        continue
    p = out / f'{i:02d}.npz'
    T = stems(f); mix = sum(T.values()); n = mix.shape[1]
    t = time.time()
    if not p.exists():
        x = np.concatenate([mix[:, ::-1], mix, mix[:, ::-1]], 1)  # 앞뒤를 되비춰 늘리고 가운데만 쓴다(measure_real.py와 같음)
        y = S.separate(torch.from_numpy(x.copy()), SR)
        np.savez(p, **{k[0]: v.numpy()[:, n:2 * n] for k, v in y.items()})
    z = np.load(p)
    rows.append({'i': i, **{k: round(sdr(T[k], z[k]), 3) for k in 'dvbo'}})
    print(json.dumps(rows[-1]), round(time.time() - t, 1), '초, 최대 VRAM', round(torch.cuda.max_memory_allocated() / 1e9, 2), 'GB', flush=True)
print('평균', {k: round(float(np.mean([r[k] for r in rows])), 2) for k in 'dvbo'}, len(rows), '곡')
(out / 'scores.jsonl').write_text('\n'.join(map(json.dumps, rows)), encoding='utf-8')

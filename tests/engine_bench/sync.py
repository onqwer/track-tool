"""How far a web page's playhead is from the sound actually leaving the engine. sync.py <engine> <dir> <period>
engine prints position every 20 ms -> this bridge -> WebSocket -> page extrapolates between messages on requestAnimationFrame."""
import asyncio, json, sys, subprocess as S, time, threading, queue, websockets, numpy as np, run, cmpref, os
PAGE = """<body><div id=h style="position:absolute;width:2px;height:99px;background:red"></div><script>
let L=null,off=null,log=[];const now=()=>(performance.timeOrigin+performance.now())/1000;
const w=new WebSocket('ws://127.0.0.1:8765');w.onmessage=e=>{const m=JSON.parse(e.data);if(m.end){w.send(JSON.stringify(log));return}
 // clock follow: keep position-minus-time as a slowly corrected offset so timer jitter does not show
 const o=m.p-m.t; off=(off===null||Math.abs(o-off)>.05)?o:off+(o-off)*.1};
function f(){if(off!==null){const t=now(),p=t+off;h.style.left=(p*50%900)+'px';log.push([t,p])}requestAnimationFrame(f)}f()</script>"""
def main(eng, d, period):
    open('/tmp/p.html', 'w').write(PAGE); secs = 12
    jk = S.Popen(['jackd', '-R', '-P75', '-p', '4096', '-d', 'dummy', '-r', '48000', '-p', period, '-C', '0', '-P', '0'], stdout=S.DEVNULL, stderr=S.DEVNULL); time.sleep(1.5)
    pr = S.Popen(['./probe/probe', str(secs), '1', '/tmp/caps.f32', '0'], stdin=S.PIPE, stdout=S.PIPE, text=True, bufsize=1); pq = run.lines(pr); run.wait(pq, 'READY', 10)
    b = {'te': './te/build/tebench_artefacts/Release/tebench', 'ardour': './ardour/build/ardbench', 'magda': './magda/magbench'}[eng]
    en = S.Popen([b, 'play', d, '64', '0', '0', run.PL, 'probe', '0', '0'] + ([period] if eng == 'ardour' else []), stdin=S.PIPE, stdout=S.PIPE, stderr=S.DEVNULL, text=True, bufsize=1); eq = run.lines(en); run.wait(eq, 'ready', 120)
    snd = lambda p, s: (p.stdin.write(s+'\n'), p.stdin.flush()); pts = []; res = {}
    async def h(ws):
        snd(en, 'play'); snd(en, 'poll'); await asyncio.sleep(.5); snd(pr, 'go'); end = time.time()+secs-1
        while time.time() < end:
            try: l = eq.get_nowait()
            except queue.Empty: await asyncio.sleep(.002); continue
            if l and l.startswith('P '): p, t = map(float, l.split()[1:]); pts.append((t, p)); await ws.send(json.dumps({'p': p, 't': t}))
        await ws.send('{"end":1}'); res['log'] = json.loads(await ws.recv()); done.set_result(1)
    async def go():
        global done; done = asyncio.get_running_loop().create_future()
        async with websockets.serve(h, '127.0.0.1', 8765, max_size=None):
            br = S.Popen(['/opt/pw-browsers/chromium', '--headless', '--no-sandbox', '--remote-debugging-port=0', '--user-data-dir=/tmp/chr', 'file:///tmp/p.html'], stdout=S.DEVNULL, stderr=S.DEVNULL); await asyncio.wait_for(done, 60); br.kill()
    try:
        asyncio.run(go()); info = run.wait(pq, 'sr', 30)
        c = cmpref.run('/tmp/caps.f32', d+'/ref.npy'); start = c['start']      # song sample 0 is at capture index start (negative: before capture)
        true = lambda t: (t-info['ep0'])-start/48000
        f = lambda a: {k: round(float(v)*1000, 1) for k, v in zip(('median', 'p01', 'p99', 'maxabs'), (np.median(a), *np.percentile(a, [1, 99]), np.abs(a).max()))}
        P = np.array(pts)[50:]; W = np.array(res['log']); W = W[(W[:, 0] > P[0, 0]) & (W[:, 0] < P[-1, 0])]
        print(json.dumps({'engine': eng, 'period': period, 'null_db': c['null_db'], 'engine_minus_sound_ms': f(P[:, 1]-true(P[:, 0])), 'page_minus_sound_ms': f(W[:, 1]-true(W[:, 0])), 'frames': len(W)}))
    finally:
        for p in (en, pr, jk): p.kill()
        S.run('pkill -f user-data-dir=/tmp/chr', shell=True)
main(*sys.argv[1:4])

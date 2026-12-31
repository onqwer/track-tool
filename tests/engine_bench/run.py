"""One engine run against the JACK probe. run.py <te|ardour|magda> <play|rec|mon> <dir> <tracks> <plugins> <latent> <period> <secs> [threads]"""
import subprocess as S, sys, json, time, os, re, signal, threading, queue
import cmpref, reccheck, monlat
B = '/home/user/bench'; PL = f'{B}/vst3'
def lines(p):
    q = queue.Queue()
    def r():
        for l in p.stdout: q.put(l.rstrip())
        q.put(None)
    threading.Thread(target=r, daemon=True).start(); return q
def wait(q, key, t=240):
    end = time.time()+t; got = {}
    while time.time() < end:
        try: l = q.get(timeout=1)
        except queue.Empty: continue
        if l is None: got['died'] = True; break
        if l.startswith('{'):
            try: got.update(json.loads(l))
            except ValueError: got['raw'] = l
            if key in got: break
        elif 'READY' in l and key == 'READY': break
    return got
def main(eng, mode, d, nt, np_, lat, period, secs, thr='0', act=''):
    period = int(period); secs = float(secs); nin = int(nt) if mode == 'rec' else 1 if mode == 'mon' else 0
    jk = S.Popen(f'exec chrt -f 80 jackd -R -P75 -p 4096 -d dummy -r 48000 -p {period} -C 0 -P 0'.split()[1:], stdout=open('/tmp/jack.log', 'w'), stderr=S.STDOUT); time.sleep(1.5)
    out = {'engine': eng, 'mode': mode, 'tracks': int(nt), 'plugins': int(np_), 'latent_every': int(lat), 'period': period, 'threads': int(thr), 'act': act}
    pr = S.Popen([f'{B}/probe/probe', str(secs), str(max(1, nin)), '/tmp/cap.f32', '1' if mode == 'mon' else '0'], stdin=S.PIPE, stdout=S.PIPE, text=True, bufsize=1); pq = lines(pr); wait(pq, 'READY', 10)
    pre = ['taskset', '-c', os.environ['CPUS']] if 'CPUS' in os.environ else []; out['cpus'] = os.environ.get('CPUS', 'all')
    cmd = {'te': [f'{B}/te/build/tebench_artefacts/Release/tebench', mode, d, nt, np_, lat, PL, 'probe', str(nin), thr],
           'ardour': [f'{B}/ardour/build/ardbench', mode, d, nt, np_, lat, PL, 'probe', str(nin), thr, str(period)],
           'magda': [f'{B}/magda/magbench', mode, d, nt, np_, lat, PL, 'probe', str(nin), thr]}[eng]
    en = S.Popen(pre+cmd, stdin=S.PIPE, stdout=S.PIPE, stderr=open('/tmp/engine.err', 'w'), text=True, bufsize=1, preexec_fn=lambda: S.os.setpgrp()); eq = lines(en)
    try:
        out.update(wait(eq, 'ready', 300))
        c = S.run(['jack_lsp', '-c'], capture_output=True, text=True).stdout; out['probe_in_connected'] = len(re.findall(r'^probe:in_\d\n   ', c, re.M)); out['ports'] = c.count('\n')
        send = lambda p, s: (p.stdin.write(s+'\n'), p.stdin.flush())
        
        if act == 'loop': send(en, 'loop'); wait(eq, 'loop', 5)
        send(pr, 'go'); time.sleep(.3); t0 = time.process_time(); send(en, 'rec' if mode == 'rec' else 'play')
        def cpu(): f = open(f'/proc/{en.pid}/stat').read().rsplit(')', 1)[1].split(); return (int(f[11])+int(f[12]))/os.sysconf('SC_CLK_TCK')
        time.sleep(2)
        if act == 'churn': send(en, 'churn')
        a = cpu(); w = time.time(); time.sleep(max(1, secs-6)); out['cpu_cores'] = round((cpu()-a)/(time.time()-w), 3)
        send(en, 'stat'); out.update(wait(eq, 'xruns', 10)); xe = out.pop('xruns', None); out['engine_xruns'] = xe
        out['rss_mb'] = int(re.search(r'VmRSS:\s+(\d+)', open(f'/proc/{en.pid}/status').read())[1])//1024
        if mode == 'rec': send(en, 'stop'); out.update(wait(eq, 'clips', 60))
        out.update(wait(pq, 'sr', secs+30)); send(en, 'quit')
        try: en.wait(20)
        except S.TimeoutExpired: out['quit_hang'] = True
        if mode == 'play': out['cmp'] = (cmpref.loop if act == 'loop' else cmpref.run)('/tmp/cap.f32', d+'/ref.npy')
        if mode == 'rec': out['rec'] = reccheck.run(out.pop('clips', []), period)
        if mode == 'mon': out['mon'] = monlat.run('/tmp/cap.f32', out['cap0'])
    finally:
        for p in (en, pr, jk):
            if p.poll() is None: p.kill()
        time.sleep(.5)
    print(json.dumps(out, ensure_ascii=False)); open(f'{B}/results.jsonl', 'a').write(json.dumps(out)+'\n'); return out
if __name__ == '__main__': main(*sys.argv[1:])

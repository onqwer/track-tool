import json,sys,collections
g=collections.OrderedDict()
for l in open(sys.argv[1]):
    r=json.loads(l)
    if r['mode']!='play': continue
    k=(r['engine'],r['plugins'],r['period'],r['cpus'],r['act']); g.setdefault(k,[]).append(r)
for k,v in g.items(): print(k,'cores',[x.get('cpu_cores') for x in v],'load',[x.get('load_avg') for x in v],'max',[x.get('load_max') for x in v],'xr',[x.get('xruns') for x in v],'drop',[(x.get('cmp') or {}).get('dropouts',x.get('cmp')) for x in v],'null',[(x.get('cmp') or {}).get('null_db') for x in v],'rss',v[-1].get('rss_mb'))

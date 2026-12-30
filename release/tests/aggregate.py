import json,statistics
from pathlib import Path
logs=Path(__file__).resolve().parents[1]/'evidence'/'development'
runs={}
for role in ('16a','17b','17c','16d'):
    x=list(map(json.loads,(logs/('pair-'+role+'.jsonl')).read_text().splitlines()))
    assert len(x)==5
    runs[role]=x
out={}
for name,inds in [('c32',[1]),('c4',[3,4])]:
    out[name]={}
    for v in ['16','17']:
        data=[r[i] for p,r in runs.items() if p.startswith(v) for i in inds]
        out[name][v]={k:statistics.mean(row[k] for row in data) for k in ('ttft','tpot','throughput')}
    out[name]['delta_pct']={k:(out[name]['17'][k]/out[name]['16'][k]-1)*100 for k in out[name]['16']}
    for i in inds:
        cols=list(zip(*(run[i]['digests'] for run in runs.values()),strict=True))
        out[name]['identical_'+str(i)]={'equal':sum(len(set(col))==1 for col in cols),'all':len(cols)}
print(json.dumps(out,indent=2))


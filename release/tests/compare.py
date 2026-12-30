"""Development observations on synthetic IDs. No official requests or data."""
import hashlib,json,os,statistics,threading,time,sys
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request,build_opener,ProxyHandler

if __name__ != "__main__" or sys.argv[1:] != ["--reset-isolated-instance"]:
    raise SystemExit("Use --reset-isolated-instance on a private development endpoint only")
base="http://127.0.0.1:19094"
def batch(c,n,sampling,round):
    barrier=threading.Barrier(c)
    def run(i):
        opener=build_opener(ProxyHandler({}))
        ids=[17+i%10,198,248045,846,198]+[45+(k*67+i*129+round*1024)%3800 for k in range(2024)]
        ids+=[17,10,17,28,248046,198,248045,74455,198,248068,271,248069,271,16,11,220,17,11,220]
        assert len(ids)==2048
        body=dict(model="qwen3.6",prompt=ids,ignore_eos=True,stream=True,max_tokens=n,stream_options=dict(include_usage=True),cache_salt=str(i))
        if sampling:body.update(temperature=.8,top_p=.95,seed=i+21,top_k=-1)
        req=Request(base+'/v1/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
        barrier.wait(timeout=20)
        start=time.perf_counter()
        first=finish=None
        done=0
        text=''
        with opener.open(req,timeout=75) as f:
            for line in f:
                if not line.startswith(b'data: '):continue
                line=line[6:].strip()
                if line==b'[DONE]':
                    done+=1
                    continue
                obj=json.loads(line)
                assert 'error' not in obj
                if obj['choices']:
                    x=obj['choices'][0]
                    if x['text'] and first is None:first=time.perf_counter()
                    text+=x['text']
                    if x['finish_reason']:
                        assert x['finish_reason']=='length'
                        finish=time.perf_counter()
                else:usage=obj['usage']
        assert done==1 and first and finish and usage['completion_tokens']==n and usage['prompt_tokens']==2048
        assert not usage['prompt_tokens_details']['cached_tokens']
        return (first-start)*1000,(finish-first)*1000/(n-1),hashlib.sha256(text.encode()).hexdigest(),start,finish
    with build_opener(ProxyHandler({})).open(Request(base+'/reset_prefix_cache',b'')) as f:assert json.load(f)['ok']
    with ThreadPoolExecutor(max_workers=c) as pool:
        res=list(pool.map(run,range(c)))
    tt,tp,digests,start,finish=zip(*res)
    print(json.dumps(dict(c=c,n=n,sampling=sampling,round=round,ttft=statistics.mean(tt),tpot=statistics.mean(tp),throughput=c*n/(max(finish)-min(start)),digests=digests)),flush=True)
batch(1,16,False,0)
batch(32,128,False,1)
batch(4,16,True,0)
batch(4,256,True,1)
batch(4,256,True,2)


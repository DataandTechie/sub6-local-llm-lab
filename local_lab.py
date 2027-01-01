"""Local-only benchmark. No remote endpoints, dependencies or personal prompts."""
import argparse, concurrent.futures, json, math, re, statistics, threading, time, urllib.request
from collections import OrderedDict

BASE = "http://127.0.0.1:11434"
MODEL = "llama3.2:latest"
NS = re.compile(r"[a-zA-Z0-9_-]{1,64}\Z")
MAX_PROMPT = 8192
MAX_OUTPUT = 256

def validate(prompt, namespace="bench", num_predict=8):
    if not isinstance(prompt, str) or not prompt.strip(): raise ValueError("empty prompt")
    if len(prompt.encode("utf-8")) > MAX_PROMPT: raise ValueError("prompt too long")
    if not isinstance(namespace, str) or not NS.fullmatch(namespace): raise ValueError("invalid namespace")
    if not isinstance(num_predict, int) or isinstance(num_predict, bool) or not 1 <= num_predict <= MAX_OUTPUT: raise ValueError("invalid output limit")

def stats(xs):
    xs = sorted(xs)
    if not xs: return {}
    p = lambda q: round(xs[max(0, math.ceil(q*len(xs))-1)], 4)
    return {"n":len(xs),"min":round(xs[0],4),"p50":p(.5),"p95":p(.95),"p99":p(.99),"max":round(xs[-1],4),"mean":round(statistics.mean(xs),4)}

def stream_request(prompt, *, num_predict=8, timeout=30.0, cancel=None):
    validate(prompt, num_predict=num_predict)
    if not math.isfinite(timeout) or timeout <= 0: raise ValueError("invalid timeout")
    if cancel is not None and cancel.is_set(): raise InterruptedError("cancelled")
    data = json.dumps({"model":MODEL,"prompt":prompt,"stream":True,"keep_alive":"5m","options":{"temperature":0,"seed":42,"num_predict":num_predict,"num_ctx":2048}}).encode()
    req = urllib.request.Request(BASE+"/api/generate", data=data, headers={"Content-Type":"application/json"})
    # Do not consult global proxies; enforce local endpoint.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    start=time.perf_counter_ns(); stamps=[]; pieces=[]; final=None
    with opener.open(req, timeout=timeout) as res:
        for line in res:
            if cancel is not None and cancel.is_set(): raise InterruptedError("cancelled")
            if (time.perf_counter_ns()-start)/1e9 > timeout: raise TimeoutError("deadline passed")
            row=json.loads(line)
            if row.get("error"): raise RuntimeError("local model error")
            chunk=row.get("response", "")
            if chunk:
                stamps.append(time.perf_counter_ns()); pieces.append(chunk)
            if row.get("done"):
                final=row; break
    if final is None or not stamps: raise RuntimeError("incomplete/empty response")
    end=time.perf_counter_ns()
    ev=final.get("eval_count",0)
    return {"text":"".join(pieces),"ttft_ms":(stamps[0]-start)/1e6,"e2e_ms":(end-start)/1e6,
            "chunk_gap_ms":[(b-a)/1e6 for a,b in zip(stamps,stamps[1:])],
            "server_load_ms":final.get("load_duration",0)/1e6,
            "server_prefill_ms":final.get("prompt_eval_duration",0)/1e6,
            "server_decode_ms":final.get("eval_duration",0)/1e6,
            "server_avg_decode_per_token_ms":final.get("eval_duration",0)/1e6/ev if ev else None,
            "prompt_eval_count":final.get("prompt_eval_count"),"eval_count":ev,
            "done_reason":final.get("done_reason"),"chunks":len(stamps)}

class ExactCache:
    """Opt-in in-process exact-result LRU. No persistence, no partial/error insertion."""
    def __init__(self, capacity=128, byte_budget=1_048_576):
        if capacity<1 or byte_budget<1: raise ValueError("capacity")
        self._entries=OrderedDict(); self._bytes=0; self._max=capacity; self._budget=byte_budget; self._lock=threading.Lock()
    def _key(self,namespace,digest,prompt,num_predict):
        validate(prompt,namespace,num_predict)
        if not re.fullmatch(r"[a-f0-9]{64}",digest): raise ValueError("model digest")
        # Static benchmark sampling configuration is part of the key; false cache hits across configs are prevented.
        return namespace,digest,prompt,num_predict,0,42,2048
    def get(self,namespace,digest,prompt,num_predict):
        key=self._key(namespace,digest,prompt,num_predict)
        with self._lock:
            item=self._entries.get(key)
            if item is None:return None
            self._entries.move_to_end(key); return item[0]
    def put(self,namespace,digest,prompt,num_predict,result):
        key=self._key(namespace,digest,prompt,num_predict)
        if not isinstance(result,str) or not result: raise ValueError("invalid completed result")
        size=len(prompt.encode())+len(result.encode())+256 # approximate payload; not RSS
        if size>self._budget:return False
        with self._lock:
            old=self._entries.pop(key,None)
            if old:self._bytes-=old[1]
            while self._entries and (len(self._entries)>=self._max or self._bytes+size>self._budget):
                _,v=self._entries.popitem(last=False); self._bytes-=v[1]
            self._entries[key]=(result,size);self._bytes+=size
        return True

def summarize(rs):
    fields=["ttft_ms","e2e_ms","server_load_ms","server_prefill_ms","server_decode_ms","server_avg_decode_per_token_ms"]
    return {**{f:stats([r[f] for r in rs if r[f] is not None]) for f in fields},
            "stream_chunk_gap_ms":stats([g for r in rs for g in r["chunk_gap_ms"]])}

def benchmark(n=12):
    cold=stream_request("Return the single word BLUE and no other text.",num_predict=8)
    warm=[]
    for i in range(n):
        # distinct leading random-looking test ID minimizes prior-prefix reuse; Ollama may still reuse common tokens.
        p=f"Case {i*173+521}. What is 2+2? Answer with only the number."
        r=stream_request(p,num_predict=8);r["expected"]="4";warm.append(r)
    repeated_prompt="Return the exact letter A, nothing else."
    repeated=[stream_request(repeated_prompt,num_predict=8) for _ in range(5)]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        parallel=list(pool.map(lambda i:stream_request(f"Parallel {i*419+7}. Return only the word CAT.",num_predict=8),range(4)))
    edge={}
    for key,prompt in [("unicode","తెలుగు పదం నమస్కారం ను మాత్రమే రాయండి."),("strict_json","Return only JSON: {\"ok\":true}"),("long_prompt","prefix filler "*130+"\nReturn only OK.")]:
        r=stream_request(prompt,num_predict=16); edge[key]=r
    try: stream_request("Return X",timeout=.0001)
    except Exception as e:edge["short_timeout"]={"type":type(e).__name__}
    cancel=threading.Event();cancel.set()
    try:stream_request("Return X",cancel=cancel)
    except Exception as e:edge["pre_cancel"]={"type":type(e).__name__}
    edge["json_parseable"]=False
    try:edge["json_parseable"]=json.loads(edge["strict_json"]["text"])=={"ok":True}
    except (ValueError,TypeError):pass
    digest="a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72"
    cache=ExactCache(); cache.put("bench", digest, repeated_prompt,8,repeated[-1]["text"])
    hit=[];miss=[]
    for i in range(5000):
        t=time.perf_counter_ns(); v=cache.get("bench",digest,repeated_prompt,8); hit.append((time.perf_counter_ns()-t)/1e6); assert v==repeated[-1]["text"]
        t=time.perf_counter_ns(); v=cache.get("other",digest,repeated_prompt,8);miss.append((time.perf_counter_ns()-t)/1e6);assert v is None
    start=time.perf_counter()
    def cache_worker(i):
        own=[]
        for _ in range(1000):
            t=time.perf_counter_ns();v=cache.get("bench",digest,repeated_prompt,8); own.append((time.perf_counter_ns()-t)/1e6);assert v is not None
        return own
    with concurrent.futures.ThreadPoolExecutor(4) as pool:concurrent_hits=[v for group in pool.map(cache_worker,range(4)) for v in group]
    return {"units":"milliseconds","model":MODEL,"model_digest":digest,"cold_first_request":cold,
            "warm_distinct_prompts":summarize(warm),"warm_distinct_raw":warm,
            "warm_repeated_prompts":summarize(repeated),"warm_repeated_raw":repeated,
            "parallel_4":summarize(parallel),"parallel_raw":parallel,
            "edge_cases":edge,"arithmetic_exact":sum(r["text"].strip()=="4" for r in warm),
            "cache_hit_in_process":stats(hit),"cache_namespace_miss_in_process":stats(miss),
            "cache_parallel_4":stats(concurrent_hits),"cache_parallel_wall_seconds":time.perf_counter()-start}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--n",type=int,default=12);p.add_argument("--output",default="benchmark.json")
    args=p.parse_args()
    if not 1<=args.n<=100: p.error("n must be 1–100")
    data=benchmark(args.n)
    with open(args.output,"x",encoding="utf8") as f:json.dump(data,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in data.items() if not k.endswith("_raw")},ensure_ascii=False,indent=2))

"""Compare genuine model fast paths; ephemeral authenticated loopback cache service."""
import http.client, http.server, json, math, secrets, time, threading, urllib.request
from collections import Counter
from local_lab import ExactCache, MODEL, BASE, stats, validate, stream_request, summarize

DIGEST="a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72"

def measure(prompt,num_ctx,raw=False,predict=8):
    validate(prompt,num_predict=predict)
    payload={"model":MODEL,"prompt":prompt,"raw":raw,"stream":True,"keep_alive":"5m","options":{"temperature":0,"seed":42,"num_predict":predict,"num_ctx":num_ctx}}
    req=urllib.request.Request(BASE+"/api/generate",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
    op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    start=time.perf_counter_ns();stamps=[];pieces=[];done=None
    with op.open(req,timeout=30) as r:
        for l in r:
            row=json.loads(l);assert not row.get("error")
            if row.get("response"):
                stamps.append(time.perf_counter_ns());pieces.append(row["response"])
            if row.get("done"):
                done=row;break
    assert done and stamps
    return {"text":"".join(pieces),"ttft_ms":(stamps[0]-start)/1e6,"e2e_ms":(time.perf_counter_ns()-start)/1e6,
            "prefill_ms":done.get("prompt_eval_duration",0)/1e6,"eval_count":done.get("eval_count",0),
            "prompt_eval_count":done.get("prompt_eval_count",0),
            "decode_per_token_ms":done.get("eval_duration",0)/1e6/max(done.get("eval_count",1),1),
            "chunk_gaps_ms":[(b-a)/1e6 for a,b in zip(stamps,stamps[1:])],"done_reason":done.get("done_reason")}

def aggregate(rows):
    return {**{k:stats([r[k] for r in rows]) for k in ("ttft_ms","e2e_ms","prefill_ms","decode_per_token_ms")},
            "exact_4":sum(r["text"].strip()=="4" for r in rows),
            "stream_chunk_gaps_ms":stats([g for r in rows for g in r["chunk_gaps_ms"]])}

class FastPath:
    """Explicit deterministic opt-in only. A cold miss invokes real Ollama."""
    def __init__(self):self.cache=ExactCache();self.slots=threading.BoundedSemaphore(2)
    def call(self,ns,prompt,num_predict=8,cacheable=False):
        validate(prompt,ns,num_predict)
        if type(cacheable) is not bool:raise ValueError("cacheable must be bool")
        if cacheable:
            v=self.cache.get(ns,DIGEST,prompt,num_predict)
            if v is not None:return {"text":v,"cache":"hit"}
        if not self.slots.acquire(timeout=0.1):raise TimeoutError("busy")
        try:r=stream_request(prompt,num_predict=num_predict)
        finally:self.slots.release()
        # Avoid storing a response cut off by token limit, timeout, or cancellation.
        if cacheable and r["done_reason"]=="stop":self.cache.put(ns,DIGEST,prompt,num_predict,r["text"])
        return {"text":r["text"],"cache":"miss"}

def measure_http():
    app=FastPath();token=secrets.token_urlsafe(24)
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self,*a):pass
        def do_POST(self):
            if self.path!="/generate" or not secrets.compare_digest(self.headers.get("Authorization",""),"Bearer "+token):
                self.send_error(403);return
            try:
                length=int(self.headers.get("Content-Length","0"))
                if not 1<=length<=16384:raise ValueError("body limit")
                args=json.loads(self.rfile.read(length))
                if not isinstance(args,dict) or set(args)!={"ns","prompt","num_predict","cacheable"}:raise ValueError("schema")
                result=app.call(**args);status=200
            except (ValueError,TypeError):result={"error":"invalid request"};status=400
            except TimeoutError:result={"error":"busy or timeout"};status=503
            except Exception:result={"error":"backend failed"};status=502
            body=json.dumps(result).encode()
            self.send_response(status);self.send_header("Content-Type","application/json");self.send_header("Content-Length",str(len(body)));self.end_headers();self.wfile.write(body)
    with http.server.ThreadingHTTPServer(("127.0.0.1",0),Handler) as server:
        t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
        def call(ns,p,cacheable,auth=True):
            start=time.perf_counter_ns()
            conn=http.client.HTTPConnection("127.0.0.1",server.server_port,timeout=35)
            try:
                conn.request("POST","/generate",json.dumps({"ns":ns,"prompt":p,"num_predict":8,"cacheable":cacheable}),{"Authorization":("Bearer "+token) if auth else "bad","Content-Type":"application/json"})
                resp=conn.getresponse();raw=resp.read();status=resp.status
            finally:conn.close()
            return (time.perf_counter_ns()-start)/1e6,status,json.loads(raw) if status!=403 else {}
        try:
            p="Return exactly the word BLUE and nothing else."
            first=call("ns1",p,True);assert first[1]==200 and first[2]["cache"]=="miss"
            h=[call("ns1",p,True) for _ in range(300)];assert all(x[1]==200 and x[2]["cache"]=="hit" and x[2]["text"]==first[2]["text"] for x in h)
            isolated=call("ns2",p,True);assert isolated[1]==200 and isolated[2]["cache"]=="miss"
            disabled=call("ns1",p,False);assert disabled[1]==200 and disabled[2]["cache"]=="miss"
            invalid=call("ns1","",True);assert invalid[1]==400
            unauthorized=call("ns1",p,True,False);assert unauthorized[1]==403
            return {"cold_cache_miss_ms":first[0],"cached_e2e_loopback":stats([x[0] for x in h]),"separate_namespace_miss_ms":isolated[0],"cache_disabled_model_ms":disabled[0],"invalid_status":invalid[1],"unauthorized_status":unauthorized[1],"example":first[2]}
        finally:server.shutdown();t.join(timeout=2)

if __name__=="__main__":
    modes=[(2048,False),(512,False),(512,True)]
    out={}
    for ctx,raw in modes:
        # First call configuration warm-up excluded; model load changes marked.
        measure("Question: What is 2+2? Answer only the number.",ctx,raw)
        rows=[]
        for i in range(12):
            rows.append(measure(f"Case {701+i*197}. Question: What is 2+2? Answer only the number.",ctx,raw))
        out[f"context{ctx}_raw{raw}"]={"summary":aggregate(rows),"rows":rows}
    more=[measure(f"Case {i+800}. Name three colors in a comma-separated list.",2048,False,predict=16) for i in range(8)]
    out["multi_token"]={"summary":aggregate(more),"rows":more}
    # Restore config expected by FastPath and run authenticated ephemeral endpoint.
    out["http_fast_path"]=measure_http()
    with open("optimization.json","x") as f:json.dump(out,f,indent=2)
    print(json.dumps({k:v.get("summary",v) for k,v in out.items()},indent=2))

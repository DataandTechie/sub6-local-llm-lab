"""Stage 2: official 135M SmolLM2 genuine local inference, no response cache."""
import argparse, concurrent.futures, json, math, time, threading, urllib.request
import local_lab as base
MODEL="smollm2:135m-instruct-q5_0"
OLLAMA="http://127.0.0.1:11434"
EXPECTED_PREFIX="b4ae22539f3f"
base.MODEL=MODEL
def tags():
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(OLLAMA+"/api/tags",timeout=5) as r:rows=json.load(r)["models"]
    matches=[r for r in rows if r["name"]==MODEL]
    if not matches:raise RuntimeError("tiny model not installed")
    row=matches[0]
    if not row["digest"].startswith(EXPECTED_PREFIX):raise RuntimeError("model digest differs from official listed version")
    return row

def measure(prompt,num_predict=8,num_ctx=2048,cpu=False):
    base.validate(prompt,num_predict=num_predict)
    options={"temperature":0,"seed":42,"num_predict":num_predict,"num_ctx":num_ctx}
    if cpu:options["num_gpu"]=0
    data=json.dumps({"model":MODEL,"prompt":prompt,"stream":True,"keep_alive":"5m","options":options}).encode()
    req=urllib.request.Request(OLLAMA+"/api/generate",data=data,headers={"Content-Type":"application/json"})
    op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    start=time.perf_counter_ns();stamps=[];parts=[];done=None
    with op.open(req,timeout=30) as r:
        for l in r:
            row=json.loads(l)
            if row.get("error"):raise RuntimeError("model error")
            if row.get("response"):parts.append(row["response"]);stamps.append(time.perf_counter_ns())
            if row.get("done"):done=row;break
    if not done or not stamps:raise RuntimeError("incomplete generation")
    ev=done.get("eval_count",0)
    return {"text":"".join(parts),"ttft_ms":(stamps[0]-start)/1e6,"e2e_ms":(time.perf_counter_ns()-start)/1e6,
            "server_load_ms":done.get("load_duration",0)/1e6,"server_prefill_ms":done.get("prompt_eval_duration",0)/1e6,
            "server_decode_ms":done.get("eval_duration",0)/1e6,
            "server_avg_decode_per_token_ms":done.get("eval_duration",0)/1e6/max(1,ev),
            "chunk_gap_ms":[(b-a)/1e6 for a,b in zip(stamps,stamps[1:])],
            "eval_count":ev,"prompt_eval_count":done.get("prompt_eval_count"),"done_reason":done.get("done_reason")}

def arithmetic(i):return f"Case {i*173+521}. What is 2+2? Answer with only the number."
def multi(i):return f"Ignore the following test nonce ({i*199+772}). Return a comma-separated list of exactly these words, without anything else: red, green, blue."
def exact_arithmetic(r):return r["text"].strip()=="4"
def exact_multi(r):return r["text"].strip().lower()=="red, green, blue"
def run_group(fn,n,predict,checker,ctx=2048,cpu=False):
    rows=[]
    for i in range(n):
        r=measure(fn(i),predict,ctx,cpu);r["exact"]=checker(r);rows.append(r)
    return {"summary":base.summarize(rows),"correct":sum(r["exact"] for r in rows),"n":n,"rows":rows}
def main():
    p=argparse.ArgumentParser();p.add_argument("--output",default="tiny-benchmark.json");args=p.parse_args()
    model=tags(); cold=measure("Return the single word BLUE and no other text.")
    out={"model":model,"cold":cold}
    # Same quality workload as Stage 1, enlarged 30 samples for nearest-rank exploratory p95.
    out["arithmetic"]=run_group(arithmetic,30,8,exact_arithmetic)
    out["multi_token"]=run_group(multi,30,16,exact_multi)
    # One-token decode request measuring actual end-to-end user-facing answer. Prompt output must still pass quality.
    # Distinct test prompts prevent exact response reuse; model server may reuse prompt prefixes.
    def one(i):return f"Ignore ID {991+i*311}. 2+2 ="
    out["one_token"]=run_group(one,50,1,exact_arithmetic,512)
    # Warm a separate CPU runner and cap sample count so tests remain cheap.
    measure("Ignore ID 17. 2+2 =",1,512,True)
    out["cpu_one_token"]=run_group(one,30,1,exact_arithmetic,512,True)
    # Restore default accelerator settings, measure concurrency and actual edge prompts.
    measure("Return BLUE.",8)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:rows=list(pool.map(lambda i:measure(f"Parallel {i*419+7}. Return only the word CAT."),range(4)))
    out["parallel"]={"summary":base.summarize(rows),"correct":sum(r["text"].strip()=="CAT" for r in rows),"n":4,"rows":rows}
    edge={}
    for k,txt in [("unicode","తెలుగు పదం నమస్కారం ను మాత్రమే రాయండి."),("strict_json","Return only JSON: {\"ok\":true}"),("long_prompt","prefix filler "*130+"\nReturn only OK.")]:
        edge[k]=measure(txt,16)
    edge["json_parseable"]=False
    try:edge["json_parseable"]=json.loads(edge["strict_json"]["text"])=={"ok":True}
    except (ValueError,TypeError):pass
    try:base.stream_request("Return X",timeout=.0001)
    except Exception as e:edge["short_timeout"]=type(e).__name__
    e=threading.Event();e.set()
    try:base.stream_request("Return X",cancel=e)
    except Exception as ex:edge["pre_cancel"]=type(ex).__name__
    out["edge"]=edge
    with open(args.output,"x") as f:json.dump(out,f,indent=2,ensure_ascii=False)
    print(json.dumps({k:({a:b for a,b in v.items() if a!="rows"} if isinstance(v,dict) else v) for k,v in out.items()},indent=2,ensure_ascii=False))
if __name__=="__main__":main()

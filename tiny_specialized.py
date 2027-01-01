"""Held-out arithmetic continuation: narrow raw LLM task, not general chat."""
import json, random, time, urllib.request
from tiny_lab import MODEL, OLLAMA, tags
from local_lab import stats

def request(prompt,ctx=512,raw=True,num_predict=1):
    data=json.dumps({"model":MODEL,"prompt":prompt,"raw":raw,"stream":True,"keep_alive":"5m",
         "options":{"temperature":0,"seed":42,"num_predict":num_predict,"num_ctx":ctx}}).encode()
    q=urllib.request.Request(OLLAMA+"/api/generate",data=data,headers={"Content-Type":"application/json"})
    op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    st=time.perf_counter_ns(); stamps=[];text=[];done=None
    with op.open(q,timeout=10) as r:
        for line in r:
            row=json.loads(line)
            if row.get("error"):raise RuntimeError("local model failure")
            if row.get("response"):stamps.append(time.perf_counter_ns());text.append(row["response"])
            if row.get("done"):done=row;break
    if not done or not stamps:raise RuntimeError("empty result")
    return {"text":"".join(text),"ttft_ms":(stamps[0]-st)/1e6,"e2e_ms":(time.perf_counter_ns()-st)/1e6,
            "prompt_eval_count":done.get("prompt_eval_count"),"eval_count":done.get("eval_count"),"prefill_ms":done.get("prompt_eval_duration",0)/1e6,
            "load_ms":done.get("load_duration",0)/1e6}
def main():
    tags(); cases=[(a,b) for a in range(10) for b in range(10) if a+b<=9 and (a,b) not in ((1,1),(2,3),(4,0),(2,2))]
    random.Random(42).shuffle(cases); cases=cases[:40]
    settings=[("minimal_raw",lambda a,b:f"{a}+{b}=",True),("few_shot_raw",lambda a,b:f"1+1=2\n2+3=5\n4+0=4\n{a}+{b}=",True)]
    out={}
    for name,format_prompt,raw in settings:
        request(format_prompt(2,2),raw=raw)
        rows=[]
        for a,b in cases:
            r=request(format_prompt(a,b),raw=raw);r["expected"]=str(a+b);r["input"]=[a,b];r["exact"]=r["text"].strip()==str(a+b);rows.append(r)
        out[name]={"correct":sum(r["exact"] for r in rows),"n":len(rows),"ttft_ms":stats([r["ttft_ms"] for r in rows]),"e2e_ms":stats([r["e2e_ms"] for r in rows]),"prefill_ms":stats([r["prefill_ms"] for r in rows]),"rows":rows}
    with open("tiny-specialized.json","x") as f:json.dump(out,f,indent=2)
    print(json.dumps({k:{a:b for a,b in v.items() if a!="rows"} for k,v in out.items()},indent=2))
if __name__=="__main__":main()

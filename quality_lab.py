"""Small deterministic functional smoke suite; not a broad benchmark."""
import json,time,threading
from local_lab import stream_request,summarize,stats
def main():
    rows=[]
    for i in range(12):
        p=f"Ignore the following test nonce ({i*199+772}). Return a comma-separated list of exactly these words, without anything else: red, green, blue."
        r=stream_request(p,num_predict=16);r["pass"]=r["text"].strip().lower()=="red, green, blue";rows.append(r)
    multi=summarize(rows)
    out={"multi_token_quality":sum(r["pass"] for r in rows),"multi_token_count":len(rows),"multitoken_performance":multi,"rows":rows}
    event=threading.Event();t=threading.Timer(.1,event.set);t.start();start=time.perf_counter()
    try:
        stream_request("Count slowly from 1 to 100 and list every number.",num_predict=128,cancel=event)
        out["midstream_cancel"]="did_not_cancel"
    except Exception as e:out["midstream_cancel"]={"type":type(e).__name__,"elapsed_ms":(time.perf_counter()-start)*1000}
    finally:t.cancel()
    out["recovery"]=stream_request("Return only the word YES.",num_predict=8)
    with open("quality.json","x") as f:json.dump(out,f,indent=2,ensure_ascii=False)
    print(json.dumps({k:v for k,v in out.items() if k!="rows"},indent=2,ensure_ascii=False))
if __name__=="__main__":main()

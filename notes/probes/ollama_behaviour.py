import json, time, requests
U="http://127.0.0.1:11434/api/chat"
def call(body, timeout=120):
    t=time.time(); r=requests.post(U,json={"stream":False,**body},timeout=timeout)
    d=r.json() if r.headers.get("content-type","").startswith("application/json") else r.text
    return r.status_code, d, round(time.time()-t,2)
def short(d):
    if not isinstance(d,dict): return d
    m=d.get("message",{})
    return {"content":m.get("content","")[:160],"thinking":(m.get("thinking") or "")[:80],"keys":list(m.keys()),
            "pe":d.get("prompt_eval_count"),"ec":d.get("eval_count"),"done":d.get("done_reason"),
            "load_s":round((d.get("load_duration") or 0)/1e9,2),"err":d.get("error")}
msg=[{"role":"user","content":"What is 2+3? Answer with one number."}]
print("1 qwen2.5 think=true:", *call({"model":"qwen2.5:1.5b","messages":msg,"think":True,"options":{"num_predict":20,"num_ctx":4096}})[:2:1])
s,d,t=call({"model":"qwen3:8b","messages":msg,"options":{"num_predict":300,"num_ctx":4096}}); print("2 qwen3:8b think unset:",s,short(d),t)
s,d,t=call({"model":"qwen3:8b","messages":msg,"think":True,"options":{"num_predict":300,"num_ctx":4096}}); print("3 qwen3:8b think=true:",s,short(d),t)
s,d,t=call({"model":"qwen3:8b","messages":msg,"think":False,"format":"json","options":{"num_predict":60,"num_ctx":4096}}); print("4 format json:",s,short(d),t)
sch={"type":"object","properties":{"answer":{"type":"integer"}},"required":["answer"]}
s,d,t=call({"model":"qwen3:8b","messages":msg,"think":False,"format":sch,"options":{"num_predict":60,"num_ctx":4096}}); print("5 format schema:",s,short(d),t)
s,d,t=call({"model":"nope:1b","messages":msg}); print("6 missing model:",s,d,t)
s,d,t=call({"model":"qwen3:8b","messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}],"think":False}); print("7 list content:",s,str(d)[:200],t)
big="The quick brown fox jumps over the lazy dog. "*400  # ~18k chars ~ 4k tokens
s,d,t=call({"model":"qwen3:8b","messages":[{"role":"user","content":"Repeat the first word of this text: "+big+" What was the very first sentence? Reply in 5 words."}],"think":False,"options":{"num_predict":20,"num_ctx":4096}}); print("8 overflow 4096:",s,short(d),t, "chars",len(big))
s,d,t=call({"model":"qwen3:8b","messages":msg,"think":False,"options":{"num_predict":20,"num_ctx":4096,"stop":["5"],"top_p":0.9,"top_k":20}}); print("9 stop/top_p:",s,short(d),t)

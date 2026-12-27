import time, requests, threading
U="http://127.0.0.1:11434/api/chat"
# A: does Ollama keep generating after the client gives up?
t=time.time()
try:
    requests.post(U,json={"model":"qwen3:8b","stream":False,"think":False,"messages":[{"role":"user","content":"Write a 600 word story about a lighthouse."}],"options":{"num_predict":700,"num_ctx":4096}},timeout=2)
except requests.Timeout: print("A: client gave up at", round(time.time()-t,2))
t=time.time()
r=requests.post(U,json={"model":"qwen3:8b","stream":False,"think":False,"messages":[{"role":"user","content":"Say ok."}],"options":{"num_predict":5,"num_ctx":4096}},timeout=120).json()
print("A: next short call took", round(time.time()-t,2), "s")
# B: truncation of a too-long prompt
big="The quick brown fox jumps over the lazy dog. "*800
r=requests.post(U,json={"model":"qwen3:8b","stream":False,"think":False,"messages":[{"role":"system","content":"SECRET WORD: pineapple."},{"role":"user","content":big+" What is the secret word? One word."}],"options":{"num_predict":20,"num_ctx":4096}},timeout=300).json()
print("B: pe",r.get("prompt_eval_count"),"content",r["message"]["content"][:80], "done", r.get("done_reason"))
# C: parallel two calls, same model: serialized?
res=[]
def one(i):
    t=time.time(); requests.post(U,json={"model":"qwen3:8b","stream":False,"think":False,"messages":[{"role":"user","content":"Count from 1 to 40."}],"options":{"num_predict":120,"num_ctx":4096}},timeout=300); res.append((i,round(time.time()-t,2)))
ts=[threading.Thread(target=one,args=(i,)) for i in range(3)]; [x.start() for x in ts]; [x.join() for x in ts]
print("C: 3 parallel", sorted(res))

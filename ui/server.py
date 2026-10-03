import os,json,time,threading
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
import torch
MODEL='qwen/qwen3.5-35b-a3b'
for role in ('OPENROUTER_MODEL','OBSERVER_MODEL','ROUTER_MODEL'):
    print(f'{role}={os.environ.get(role)}',flush=True)
    if os.environ.get(role)!=MODEL: raise RuntimeError('Unauthorized model configuration')
os.environ['OPENROUTER_API_KEY']=Path('/run/secrets/openrouter').read_text().strip()
torch.set_num_threads(2)
from rag import AuthenticSearchRAG
rag=AuthenticSearchRAG(opensearch_host=os.environ['OPENSEARCH_HOST'])
lock=threading.Lock()
class Handler(BaseHTTPRequestHandler):
    def send(self,status,data,mime='application/json'):
        raw=data if isinstance(data,bytes) else json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status); self.send_header('Content-Type',mime+'; charset=utf-8'); self.send_header('Content-Length',str(len(raw))); self.end_headers(); self.wfile.write(raw)
    def do_GET(self):
        if self.path=='/': return self.send(200,Path('index.html').read_bytes(),'text/html')
        if self.path=='/health':
            try:
                counts={n:rag.opensearch_client.count(index=n)['count'] for n in [rag.vector_index_name,rag.bm25_index_name]}
                return self.send(200,{'ready':True,'counts':counts,'model':MODEL,'device':str(rag.embed_model.device)})
            except Exception: return self.send(503,{'ready':False})
        self.send(404,{'error':'ไม่พบหน้านี้'})
    def do_POST(self):
        if self.path!='/ask': return self.send(404,{'error':'ไม่พบหน้านี้'})
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=12000: return self.send(400,{'error':'คำถามยาวเกินไป'})
            question=json.loads(self.rfile.read(size)).get('question','').strip()
            if not question or len(question)>2000: return self.send(400,{'error':'กรุณาระบุคำถามไม่เกิน 2,000 ตัวอักษร'})
        except Exception: return self.send(400,{'error':'รูปแบบคำถามไม่ถูกต้อง'})
        if not lock.acquire(False): return self.send(429,{'error':'กำลังตอบคำถามของผู้เรียนอีกคน กรุณาลองใหม่สักครู่'})
        try:
            start=time.monotonic()
            print('Resolved request model:',MODEL,flush=True)
            result=rag.search_for_question(question,k=5)
            if not result['answer'] or result['answer'].startswith('Qwen API error:'): raise RuntimeError('Model returned no answer')
            result['seconds']=round(time.monotonic()-start,2)
            self.send(200,result)
        except Exception as e:
            print('Query failed:',type(e).__name__,flush=True)
            self.send(502,{'error':'ระบบตอบคำถามไม่สำเร็จ กรุณาลองใหม่'})
        finally: lock.release()
print('RAG UI ready: CPU; 0.0.0.0:7860',flush=True)
ThreadingHTTPServer(('0.0.0.0',7860),Handler).serve_forever()

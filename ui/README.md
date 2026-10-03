# ต้นแบบ UI สำหรับ Authentic RAG

## ความสัมพันธ์กับ branch main

Repository มี 2 branches สำหรับงานนี้:

- `main`: โค้ดและเอกสารต้นทาง
- `codex/complete-system-prototype`: โค้ดหลักเหมือนกับ `main` และเพิ่มต้นแบบ UI แยก container

Branch ต้นแบบเริ่มจาก main commit `4567d3d5d377f6e38ac18afd62133476425f98bf` ไฟล์หลัก [authenticRAG.py](../authenticRAG.py) และ [onlysearchAuthenticRAG.py](../onlysearchAuthenticRAG.py) รวมถึง corpus เดิม ไม่ได้แก้ไข การเปลี่ยนแปลงไฟล์เดิมมีเฉพาะ README เพื่อเพิ่มคำอธิบายและลิงก์ส่วน UI

ส่วนที่เพิ่มเติมอยู่ใน [ui/](README.md): หน้าเว็บถาม–ตอบพร้อมคำถามตัวอย่างและหลักฐาน, เว็บเซิร์ฟเวอร์, Dockerfile และคู่มือใช้งาน

[ui/rag.py](rag.py) เป็นสำเนาแยกจากโค้ดค้นหาเดิม โดยคง BM25, vector search, RRF และ prompt เดิม แต่ตั้งโมเดลเป็น `qwen/qwen3.5-35b-a3b`, บังคับ CPU, ปิด reasoning ตามปัญหา token-budget ที่ตรวจพบ และบันทึก API response จึงไม่ได้อ้างว่าสำเนา UI เหมือนต้นฉบับทุกบรรทัด

เมนูล้างข้อมูล อัปโหลด และนำเข้าใหม่ยังเป็นงานถัดไป ไม่รวมใน revision นี้


UI แยก container สำหรับถาม–ตอบด้วยข้อมูลที่นำเข้า OpenSearch แล้ว มีคำถามตัวอย่าง 5 ข้อ แสดงคำตอบ เวลา และหลักฐาน 5 chunks พร้อมคะแนน RRF รับคำถามทีละหนึ่งคำถาม

## ไฟล์

- [หน้าเว็บ](index.html)
- [เว็บเซิร์ฟเวอร์](server.py)
- [RAG retrieval และ generation](rag.py)
- [Dockerfile](Dockerfile)

## เตรียมและรัน

ต้องมี OpenSearch ที่มี indices `anthropic-vector-index` และ `anthropic-bm25-index` จากขั้นตอน [นำเข้าเอกสาร](../lab1-readme-from-text-to-vectordb.md), Hugging Face cache ที่ดาวน์โหลด BAAI/bge-m3 แล้ว และ API key ของ OpenRouter ในไฟล์นอก repository ที่ permission 0600

Build จาก root repository:

```sh
docker build -t authentic-rag-ui:prototype ui
```

กำหนด `RAG_OPENSEARCH_HOST` เป็น hostname หรือ IP ของ OpenSearch ที่เข้าถึงได้จาก container, `RAG_HF_CACHE` เป็น absolute path ของ Hugging Face cache และ `RAG_SECRET_FILE` เป็น absolute path ของไฟล์ key นอก repository ก่อนรัน:

```sh
docker run -d --name authentic-rag-ui   -p 127.0.0.1:7860:7860 --memory=5g --cpus=2   -e OPENSEARCH_HOST="$RAG_OPENSEARCH_HOST" -e HF_HOME=/hf   --mount "type=bind,src=$RAG_HF_CACHE,dst=/hf,readonly"   --mount "type=bind,src=$RAG_SECRET_FILE,dst=/run/secrets/openrouter,readonly"   authentic-rag-ui:prototype
```

เปิด http://127.0.0.1:7860 และตรวจ http://127.0.0.1:7860/health

ใช้ CPU เท่านั้นและ qwen/qwen3.5-35b-a3b เท่านั้น ตรวจ model ของทุก role ก่อนเริ่มและ log model ก่อนคำถามแต่ละข้อ ปิด reasoning ตามปัญหา token-budget ที่พิสูจน์จากการรันจริง ไม่มี mocks หรือ external model grader

## สถานะต้นแบบ

การรัน local เมื่อ 2026-10-03 (Asia/Bangkok): container UI แยก เชื่อมกับ 53 documents ในทั้งสอง indices ทดสอบคำถามจริงผ่านหน้าเว็บ ได้คำตอบกับหลักฐาน 5 chunks ใน 10.39 วินาที และเปิดรายละเอียดหลักฐานได้ คำตอบยังไม่ได้รับการประเมินความถูกต้องทางการแพทย์โดย Codex

ปุ่มล้างข้อมูล อัปโหลดและนำเข้าใหม่ยังไม่ได้ implement ใน revision นี้ ไม่มี API key, model cache หรือผลคำตอบจากการทดสอบใน branch

เปิดพอร์ตเฉพาะ localhost การเปิด LAN หรืออินเทอร์เน็ตต้องกำหนดขอบเขตการเข้าถึงของผู้เรียนและสิทธิ์ผู้สอนก่อน

ทดสอบ Dockerfile ใน branch จาก python:3.11-slim ผ่าน: health ตอบ 200 พร้อม device=cpu และ 53 documents ต่อ index; POST /ask ด้วยคำถามสาเหตุและการป้องกันหัดเยอรมัน ได้คำตอบไม่ว่างกับหลักฐาน 5 chunks ใน 11.63 วินาที

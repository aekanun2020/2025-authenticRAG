# คู่มือการจัดเตรียมระบบ Authentic RAG

คู่มือนี้ให้คำแนะนำการจัดเตรียมระบบ ก่อนรัน authenticRAG.py หรือ onlysearchAuthenticRAG.py

**ผู้ใช้ Windows:** ใช้คู่มือ [readme-for-windows.md](readme-for-windows.md) แทน เพราะคำสั่งในหน้านี้เป็นของ Mac/Linux

## ความต้องการของระบบ

- Python 3.10+
- Docker Desktop
- RAM 8GB+ (แนะนำ)
- API Key สำหรับ OpenRouter (เรียกโมเดล Qwen ผ่าน OpenRouter) สมัครได้ที่ https://openrouter.ai/keys

## โครงสร้างโฟลเดอร์

```
project_root/
├── corpus_input/          # โฟลเดอร์สำหรับเก็บไฟล์ Markdown
├── authenticRAG.py        # โค้ดหลักสำหรับ AuthenticRAG
├── onlysearchAuthenticRAG.py  # สคริปต์สำหรับการค้นหาโดยใช้ AuthenticRAG
└── authentic_rag_search_results.json # ไฟล์ผลลัพธ์จากการค้นหา
```

## การติดตั้งเพื่อจัดเตรียมระบบ

```bash
# 1. สร้างสภาพแวดล้อมใหม่ด้วย Conda
** กรณียังไม่มี conda โปรดติดตั้งตาม link ต่อไปนี้ก่อน https://www.anaconda.com/docs/getting-started/miniconda/install#quickstart-install-instructions

conda create -n advrag python=3.10
conda activate advrag

# 2. ติดตั้ง dependencies
pip install opensearch-py sentence-transformers llama-index llama-index-embeddings-huggingface openai tqdm "langchain<0.1"
# หมายเหตุ: ถ้าท้ายผลลัพธ์มีข้อความ ERROR เรื่อง dependency conflicts ของ packaging/wheel ให้ข้ามได้ การติดตั้งสำเร็จแล้ว

# 3. ติดตั้ง OpenSearch
docker run -d \
  --name opensearch \
  -p 9200:9200 -p 9600:9600 \
  -e "discovery.type=single-node" \
  -e "DISABLE_SECURITY_PLUGIN=true" \
  -e "network.host=0.0.0.0" \
  opensearchproject/opensearch:2.19.1

# 4. ตั้งค่า API Key สำหรับ OpenRouter (ใช้เรียกโมเดล qwen/qwen-2.5-72b-instruct)
export OPENROUTER_API_KEY='your_api_key_here'

# 5. ไม่ต้องติดตั้งอะไรเพิ่ม: รันครั้งแรกโค้ดจะดาวน์โหลดโมเดล BAAI/bge-m3 จาก Hugging Face เอง (หลาย GB ใช้เวลาตามความเร็วเน็ต)

# 6. การนำเข้าเอกสาร
# ถ้าเคยนำเข้าไว้ก่อนวันที่ 11 ธ.ค. 2026 ให้ลบ index เดิมก่อน เพราะ index เดิมตัดคำภาษาไทยไม่ได้:
#   curl -X DELETE "localhost:9200/anthropic-bm25-index"
python authenticRAG.py
```

หากต้องการปรับแต่งโค้ด อ่านต่อที่: https://github.com/aekanun2020/2025-authenticRAG/blob/main/lab1-readme-from-text-to-vectordb.md

```bash
# 7. การถาม ค้นหา วิเคราะห์ และสรุป
python onlysearchAuthenticRAG.py
```

อ่านต่อที่: https://github.com/aekanun2020/2025-authenticRAG/blob/main/lab2-readme-from-vectordb-to-final-answer.md

```bash
# 8. ปัญหา error เกี่ยวกับ langchain ลองแก้ไขด้วย:
pip uninstall langchain langchain-core langchain-community -y
pip install langchain==0.0.354
```
# คู่มือการจัดเตรียมระบบ Authentic RAG

คู่มือนี้ให้คำแนะนำการจัดเตรียมระบบ ก่อนรัน authenticRAG.py หรือ onlysearchAuthenticRAG.py

## ความต้องการของระบบ

- Python 3.10+
- Docker Desktop
- RAM 8GB+ (แนะนำ)
- API Key สำหรับ OpenRouter (เรียกโมเดล Qwen ผ่าน OpenRouter) สมัครได้ที่ https://openrouter.ai/keys
- Ollama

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
pip install opensearch-py sentence-transformers llama-index llama-index-embeddings-huggingface openai tqdm

pip install langchain

pip install langchain_community

# 3. ติดตั้ง OpenSearch
docker network create opensearch-net
docker run -d \
  --name opensearch \
  -p 9200:9200 -p 9600:9600 \
  -e "discovery.type=single-node" \
  -e "DISABLE_SECURITY_PLUGIN=true" \
  -e "network.host=0.0.0.0" \
  opensearchproject/opensearch:2.19.1

# 4. ตั้งค่า API Key สำหรับ OpenRouter (ใช้เรียกโมเดล qwen/qwen-2.5-72b-instruct)
export OPENROUTER_API_KEY='your_api_key_here'

# 5. ติดตั้ง Ollama ตาม https://ollama.com/download แล้วดาวน์โหลด BAAI/bge-m3 ด้วยคำสั่ง
ollama pull bge-m3

# 6. การนำเข้าเอกสาร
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
## ต้นแบบระบบผ่าน UI

- [UI แบบแยก container](ui/README.md): ถาม–ตอบและเปิดดูหลักฐานจากข้อมูลที่นำเข้าแล้ว
- [อธิบายการนำเข้าเอกสาร](lab1-readme-from-text-to-vectordb.md)
- [อธิบายการค้นหาและสร้างคำตอบ](lab2-readme-from-vectordb-to-final-answer.md)

FROM python:3.11-slim
RUN pip install --no-cache-dir torch==2.6.0 sentence-transformers==5.1.2 transformers==4.57.6 opensearch-py==2.8.0 openai==2.26.0
WORKDIR /ui
COPY rag.py server.py index.html ./
ENV HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENROUTER_MODEL=qwen/qwen3.5-35b-a3b OBSERVER_MODEL=qwen/qwen3.5-35b-a3b ROUTER_MODEL=qwen/qwen3.5-35b-a3b
EXPOSE 7860
ENTRYPOINT ["python", "-u", "server.py"]

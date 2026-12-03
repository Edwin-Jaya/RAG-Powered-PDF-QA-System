# Run anywhere with Docker:
#   docker build -t pdf-rag-chat .
#   docker run -p 8501:8501 -e LLM_API=your-groq-key pdf-rag-chat
# then open http://localhost:8501
FROM python:3.12-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/home/user/app/.fastembed_cache
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user . .

# Download the embedding model at build time, so the first question doesn't wait for it
RUN python -c "from services.embeddings import get_model; get_model()"

EXPOSE 8501
CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true", \
     "--browser.gatherUsageStats=false"]

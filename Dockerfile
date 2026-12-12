FROM python:3.12-slim
WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
# CPU-only PyTorch keeps the image ~2 GB smaller than the default CUDA build
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt
COPY app/ app/
COPY core/ core/
COPY stats_engine/ stats_engine/
COPY pedagogy/ pedagogy/
COPY database/ database/
COPY integrations/ integrations/
EXPOSE 8501
# progress.db lives outside the read-only data mount
ENV PROGRESS_DB=/app/state/progress.db
CMD ["python", "-m", "streamlit", "run", "app/main.py", \
     "--server.address=0.0.0.0"]

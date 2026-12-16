FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt \
 && pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml .
COPY src src
COPY dashboard dashboard
RUN pip install --no-deps -e .
EXPOSE 8000 8501

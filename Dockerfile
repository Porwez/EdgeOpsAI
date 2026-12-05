
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONPATH=/app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .

RUN pip install --no-cache-dir --retries 15 --timeout 600 -r requirements.txt

COPY . .

CMD ["sh", "-c", "streamlit run src/dashboard.py --server.address=0.0.0.0 --server.port=${PORT:-8501}"]

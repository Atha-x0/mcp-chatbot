FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["sh", "-c", "mkdir -p .streamlit && ([ -f /etc/secrets/secrets.toml ] && cp /etc/secrets/secrets.toml .streamlit/secrets.toml || true) && streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0"]

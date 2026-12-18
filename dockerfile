FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["sh", "-c", "mkdir -p .streamlit && if [ -f /etc/secrets/secrets.toml ]; then cp /etc/secrets/secrets.toml .streamlit/secrets.toml; elif [ -f secrets.toml ]; then cp secrets.toml .streamlit/secrets.toml; fi && streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0"]

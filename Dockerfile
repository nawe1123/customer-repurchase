FROM python:3.12-slim

WORKDIR /srv
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[api,app]"
COPY api ./api
COPY app ./app

# one image, two services (see docker-compose.yml)
EXPOSE 8000 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

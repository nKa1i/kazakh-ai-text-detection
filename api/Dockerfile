FROM python:3.11-slim

WORKDIR /app

COPY api/requirements.txt ./api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt

COPY fst_analyzer.py ./
COPY api ./api
COPY src ./src
COPY models ./models
COPY kaz_mage ./kaz_mage
COPY verification ./verification
COPY data ./data

ENV PYTHONPATH=/app

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

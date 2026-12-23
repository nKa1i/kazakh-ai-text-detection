FROM python:3.11-slim

WORKDIR /app

COPY ui/requirements.txt ./ui/requirements.txt
RUN pip install --no-cache-dir -r ui/requirements.txt

COPY fst_analyzer.py ./
COPY ui ./ui
COPY api ./api
COPY src ./src
COPY models ./models
COPY kaz_mage ./kaz_mage
COPY verification ./verification
COPY data ./data

ENV PYTHONPATH=/app
ENV GRADIO_SERVER_NAME="0.0.0.0"

EXPOSE 7860

CMD ["python", "ui/app.py"]

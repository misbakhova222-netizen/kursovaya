FROM python:3.11-slim
WORKDIR /app
# в контейнере нужен только инференс (без torch/lightgbm) -> образ маленький, старт быстрый
RUN pip install --no-cache-dir numpy pandas onnxruntime fastapi "uvicorn[standard]" pydantic streamlit pyyaml
COPY src ./src
COPY web ./web
COPY models/*.onnx ./models/
COPY artifacts/*.json ./artifacts/
COPY data/history_tail.csv ./data/history_tail.csv
ENV PYTHONPATH=/app/src
EXPOSE 8000 8501
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]

FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY environment.py server.py inference.py openenv.yaml README.md ./

EXPOSE 7860

CMD ["python", "server.py"]

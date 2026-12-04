FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# 7860 is the port Hugging Face Docker Spaces expect; override with -e PORT=... elsewhere
ENV PORT=7860
EXPOSE 7860
CMD streamlit run app_rag.py --server.port=${PORT} --server.address=0.0.0.0

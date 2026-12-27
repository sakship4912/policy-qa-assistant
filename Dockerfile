FROM python:3.12-slim
RUN useradd --create-home app
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN chown app /srv
USER app
COPY --chown=app policy_qa/ policy_qa/
COPY --chown=app data/ data/
# Build the search index into the image, so the app starts without downloading anything.
RUN mkdir -p logs && python -m policy_qa.ingest --reset
CMD ["sh", "-c", "exec uvicorn policy_qa.api:app --host 0.0.0.0 --port ${PORT:-8080}"]

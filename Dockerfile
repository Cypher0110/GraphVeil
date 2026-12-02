FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir -e .
COPY tests ./tests
COPY experiments ./experiments
RUN useradd -m graphveil
USER graphveil
CMD ["pytest", "-q"]

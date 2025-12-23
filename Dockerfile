FROM ghcr.io/berriai/litellm:main-latest

WORKDIR /app

# Install gigachat SDK
RUN pip install --no-cache-dir gigachat>=0.1.0

# Copy handler and config
COPY gigachat_handler.py .
COPY config.yaml .

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import httpx; httpx.get('http://localhost:8000/health/liveliness')" || exit 1

# Run LiteLLM proxy (entrypoint already set in base image)
CMD ["--config", "config.yaml", "--host", "0.0.0.0", "--port", "8000"]

FROM python:3.11-slim

WORKDIR /app

# Without this, print() is block-buffered when stdout isn't a tty, so startup
# diagnostics (including the embedding-model mismatch warning) sit invisible in a
# buffer until some unrelated request happens to flush them.
ENV PYTHONUNBUFFERED=1

# pip over TLS through our cloud egress: with OpenSSL 3.5 (current python:*-slim) the default
# post-quantum key share makes the ClientHello larger, and ~30% of handshakes to PyPI's CDN hang
# (pip read timeouts). Classic groups avoid it. Revert: drop the OPENSSL_CONF lines.
RUN printf 'openssl_conf=i\n[i]\nssl_conf=s\n[s]\nsystem_default=d\n[d]\nGroups=X25519:P-256:P-384\n' > /tmp/openssl-classic.cnf \
 && OPENSSL_CONF=/tmp/openssl-classic.cnf pip install --no-cache-dir fastapi==0.115.0 "uvicorn[standard]==0.30.6" httpx==0.27.2 pydantic==2.9.2 python-dotenv==1.0.1 fastembed==0.8.0 onnxruntime==1.23.2 \
 && rm /tmp/openssl-classic.cnf

# Bake the embedding model (~2.2 GB) into the image so startup needs no network.
ENV FASTEMBED_CACHE_PATH=/models
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('intfloat/multilingual-e5-large')"

COPY memory_api.py /app/memory_api.py
COPY embedding.py jsonlog.py profile_schema.py profile_fields.json episode.py runtime_config.py /app/

EXPOSE 8100

CMD ["uvicorn", "memory_api:app", "--host", "0.0.0.0", "--port", "8100"]

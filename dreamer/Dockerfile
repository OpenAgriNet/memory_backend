# Build from the repo root: docker build -f dreamer/Dockerfile .
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1

# pip over TLS through our cloud egress: with OpenSSL 3.5 (current python:*-slim) the default
# post-quantum key share makes the ClientHello larger, and ~30% of handshakes to PyPI's CDN hang
# (pip read timeouts). Classic groups avoid it. Revert: drop the OPENSSL_CONF lines.
RUN printf 'openssl_conf=i\n[i]\nssl_conf=s\n[s]\nsystem_default=d\n[d]\nGroups=X25519:P-256:P-384\n' > /tmp/openssl-classic.cnf \
 && OPENSSL_CONF=/tmp/openssl-classic.cnf pip install --no-cache-dir openai==1.109.1 requests==2.32.5 python-dotenv==1.0.1 \
 && rm /tmp/openssl-classic.cnf

COPY service/runtime_config.py service/jsonlog.py service/profile_schema.py service/profile_fields.json service/episode.py /app/service/
COPY dreamer/ /app/dreamer/

WORKDIR /app/dreamer
CMD ["python", "worker.py"]

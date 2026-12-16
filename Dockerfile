FROM python:3.11-slim

ARG HORIZON_BUILD_ID=
WORKDIR /app
RUN if [ -z "$HORIZON_BUILD_ID" ]; then \
      echo 'HORIZON_BUILD_ID must be set to the source commit before building.' >&2; \
      exit 1; \
    fi
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app HORIZON_BUILD_ID=${HORIZON_BUILD_ID}
LABEL org.opencontainers.image.revision=${HORIZON_BUILD_ID}

# libgomp1 : runtime OpenMP requis par LightGBM / XGBoost
RUN apt-get update -y \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock

COPY configs ./configs
COPY src ./src
COPY data/raw/sales ./data/raw/sales
RUN python - <<'PY'
import hashlib
import subprocess
from pathlib import Path

root = Path('/app')
digest = hashlib.sha256()
files = sorted(path for path in root.rglob('*') if path.is_file())
for path in files:
    digest.update(path.relative_to(root).as_posix().encode('utf-8'))
    digest.update(b'\\0')
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    digest.update(b'\\0')
for command in (
    ('python', '--version'),
    ('python', '-m', 'pip', 'freeze', '--all'),
    ('dpkg-query', '-W', '-f=${binary:Package}=${Version}\\n'),
):
    digest.update(subprocess.check_output(command, stderr=subprocess.STDOUT))
(root / '.horizon-build-id').write_text(digest.hexdigest(), encoding='ascii')
PY

EXPOSE 8000
CMD ["uvicorn", "src.serve.api:app", "--host", "0.0.0.0", "--port", "8000"]

# Image for local run_code. Built once:
#   docker build -t run-code-sandbox docker/

# Same Python version as E2B (its tracebacks said python3.13),
# so the results of both backends are comparable.
FROM python:3.13.18

# No .pyc files: the filesystem will be read-only.
ENV PYTHONDONTWRITEBYTECODE=1

RUN pip install --no-cache-dir pandas==2.2.3 numpy==2.3.5

RUN groupadd -g 1000 user && \
    useradd -m -u 1000 -g user user

WORKDIR /home/user
USER user
# Agent image (Agent SDK). Built from agent_sdk/, which has agent.py and no secrets:
#   docker build -t sdk-agent -f agent_sdk/docker/Dockerfile agent_sdk/
#
# The image contains no key. A proxy running outside injects it (see proxy.py and compose.yaml).

FROM python:3.13-slim

# No .pyc files: in compose the filesystem is read-only.
ENV PYTHONDONTWRITEBYTECODE=1

# The SDK ships its own Claude Code executable for Linux (_bundled/claude), so Node is not needed.
# pandas and numpy, with the same versions as E2B and the run_code image.
RUN pip install --no-cache-dir \
        claude-agent-sdk==0.2.189 \
        pandas==2.2.3 \
        numpy==2.3.5 \
        python-dotenv==1.2.4

# Unprivileged user (same uid/gid as the run_code image) and the agent's working directory,
# which has to be owned by it so it can write the scripts.
RUN groupadd -g 1000 user && \
    useradd -m -u 1000 -g user user && \
    mkdir /workspace && chown user:user /workspace

# Only the agent code: no COPY . . (it would bring in workspace/, __pycache__, etc.).
COPY agent.py /app/agent.py

# Paths inside the container. agent.py reads them from here; outside it uses the local default paths.
ENV DATA_DIR=/home/user/data \
    WORKSPACE=/workspace

USER user
WORKDIR /app

# The question is passed as an argument:  docker run ... sdk-agent "...?"
ENTRYPOINT ["python", "/app/agent.py"]

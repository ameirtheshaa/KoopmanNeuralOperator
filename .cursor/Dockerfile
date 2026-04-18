# Cloud Agent base: Python 3.12 with stdlib venv + pip for project-local environments.
# Do not COPY the repo; Cursor mounts the workspace at /workspace at runtime.

FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        python3.12 \
        python3.12-dev \
        python3.12-venv \
        python3-pip \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1

# When the workspace venv exists, prefer it in interactive/non-login shells used by tooling.
RUN printf '%s\n' \
        'if [ -x /workspace/.venv/bin/python ]; then' \
        '  export PATH="/workspace/.venv/bin:$PATH"' \
        'fi' \
        > /etc/profile.d/workspace-venv.sh \
    && chmod 644 /etc/profile.d/workspace-venv.sh

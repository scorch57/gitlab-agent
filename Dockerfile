# Build:  docker build -t gitlab-agent .
# Mirror:  docker build --build-arg BASE_IMAGE=registry.internal/python:3.12-slim -t gitlab-agent .
#
# The agent runs the target repository's own build/test commands, so the image needs
# whatever toolchains your projects use. Add Debian packages with EXTRA_APT_PACKAGES
# (e.g. "nodejs npm golang") or build your own image FROM this one.

ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}

ARG INSTALL_SYSTEM_PACKAGES=true
ARG EXTRA_APT_PACKAGES=""
RUN if [ "$INSTALL_SYSTEM_PACKAGES" = "true" ]; then \
      apt-get update \
      && apt-get install -y --no-install-recommends git ripgrep ca-certificates curl jq make $EXTRA_APT_PACKAGES \
      && rm -rf /var/lib/apt/lists/*; \
    fi

# Extra CA certificates (internal GitLab, model gateway, TLS-inspecting proxy): drop
# PEM files named *.crt into ./certs before building.
COPY certs/ /usr/local/share/ca-certificates/
RUN if command -v update-ca-certificates >/dev/null; then update-ca-certificates >/dev/null; fi

ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
    REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt \
    PIP_CERT=/etc/ssl/certs/ca-certificates.crt \
    GIT_SSL_CAINFO=/etc/ssl/certs/ca-certificates.crt

# Optional Rust toolchain (for Rust projects), installed with rustup for all users, e.g.
#   --build-arg RUST_TOOLCHAIN=stable      or a pinned version matching CI, e.g. 1.91
# Includes rustfmt and clippy plus a C linker, so the agent can run the same checks as the pipeline.
ARG RUST_TOOLCHAIN=""
ENV RUSTUP_HOME=/opt/rust/rustup \
    CARGO_HOME=/opt/rust/cargo
RUN if [ -n "$RUST_TOOLCHAIN" ]; then \
      apt-get update \
      && apt-get install -y --no-install-recommends gcc libc6-dev pkg-config \
      && rm -rf /var/lib/apt/lists/* \
      && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
         | sh -s -- -y --no-modify-path --profile minimal --default-toolchain "$RUST_TOOLCHAIN" \
              --component rustfmt --component clippy \
      && chmod -R a+rX /opt/rust \
      && /opt/rust/cargo/bin/cargo --version; \
    fi

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    GITLAB_AGENT_CONFIG=/etc/gitlab-agent/agent.yaml \
    PATH=/opt/gitlab-agent/venv/bin:/opt/rust/cargo/bin:$PATH

# A virtualenv keeps the agent's dependencies separate from whatever the target
# repositories install, and works on python:*-slim as well as distro Python bases.
WORKDIR /opt/gitlab-agent
COPY pyproject.toml README.md ./
COPY src ./src
RUN python3 -m venv /opt/gitlab-agent/venv && pip install .

# Extra Python tools for skills, e.g. EXTRA_PIP_PACKAGES="markitdown[pdf,docx,pptx,xlsx]" for the markitdown skill.
ARG EXTRA_PIP_PACKAGES=""
RUN if [ -n "$EXTRA_PIP_PACKAGES" ]; then pip install --no-cache-dir $EXTRA_PIP_PACKAGES; fi

# Unprivileged runtime user. Workspaces and state live on a volume.
RUN useradd --create-home --uid 10001 --shell /bin/bash agent \
    && mkdir -p /var/lib/gitlab-agent/workspaces /var/lib/gitlab-agent/state /etc/gitlab-agent /tasking /home/agent/.cargo \
    && chown -R agent:agent /var/lib/gitlab-agent /home/agent/.cargo

# Defaults baked in; mount your own over these paths in production.
COPY config/agent.yaml /etc/gitlab-agent/agent.yaml
COPY tasking /tasking

ENV CARGO_HOME=/home/agent/.cargo
USER agent
WORKDIR /home/agent
VOLUME ["/var/lib/gitlab-agent"]

HEALTHCHECK --interval=60s --timeout=15s --start-period=90s --retries=3 \
    CMD ["gitlab-agent", "healthcheck"]

# Run with `--init` (or `init: true` in compose) so child processes started by the agent are reaped.
ENTRYPOINT ["gitlab-agent"]
CMD ["run"]

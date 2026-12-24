FROM debian:trixie-slim
RUN apt-get -o Acquire::Retries=3 update && apt-get install -y --no-install-recommends gcc libc6-dev libssl3t64 && rm -rf /var/lib/apt/lists/*

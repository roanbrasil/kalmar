FROM kalmar-rust-base:local
COPY rust /opt/rust
COPY bin /opt/bin
COPY Cargo.toml Cargo.lock /opt/kalmar/
COPY crates /opt/kalmar/crates
COPY samples /data
ENV PATH=/opt/bin:/opt/rust/bin:/usr/bin:/bin HOME=/tmp CARGO_HOME=/opt/bin/cargo-home CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=2 CARGO_PROFILE_DEV_DEBUG=0 LD_LIBRARY_PATH=/gpu/0:/gpu/1:/gpu/2
RUN mkdir /opt/cache && chown 1000:1000 /opt/cache
USER 1000:1000
WORKDIR /tmp
RUN /bin/sh /opt/bin/kernel.sh prepare > /opt/cache/kernel.tar && rm -rf /tmp/kalmar /tmp/build.log
ENTRYPOINT ["/bin/sh","/opt/bin/kernel.sh"]

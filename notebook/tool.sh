#!/usr/bin/env bash
# Run code analysis or a native debug replay with no network or host workspace.
set -euo pipefail
extra=()
case "$1" in
  debug)
    [[ $2 =~ ^[1-9][0-9]{0,5}$ ]] || exit 2
    tool=(/bin/bash -ec 'cat >cell.rs
      rustc --edition=2021 -g -C opt-level=0 cell.rs -o cell 2>&1
      exec gdb -nx -q -batch -iex "set auto-load off" -ex "set debuginfod enabled off" -ex "break cell.rs:$1" -ex run -ex bt -ex "info locals" ./cell 2>&1' bash "$2")
    ;;
  lsp)
    ra=.kalmar/rust-analyzer
    [[ -x $ra ]] || ra=.kalmar/rust/bin/rust-analyzer
    extra=(--ro-bind "$ra" /opt/analyzer)
    tool=(/bin/bash -ec 'mkdir src; touch src/main.rs
      printf "[package]\nname=\"cell\"\nversion=\"0.1.0\"\nedition=\"2021\"\n" >Cargo.toml
      exec /opt/analyzer')
    ;;
  *) exit 2;;
esac
ulimit -f 131072
exec timeout -k 1 18 bwrap --die-with-parent --new-session --unshare-all --clearenv \
 --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
 --ro-bind /etc/alternatives /etc/alternatives --dev /dev --proc /proc --tmpfs /tmp --chdir /tmp \
 --ro-bind "$(readlink -f .kalmar/rust)" /opt/rust "${extra[@]}" \
 --setenv HOME /tmp --setenv PATH /opt/rust/bin:/usr/bin:/bin --setenv CARGO_NET_OFFLINE true \
 --setenv LD_LIBRARY_PATH /opt/rust/lib --setenv RAYON_NUM_THREADS 2 "${tool[@]}"

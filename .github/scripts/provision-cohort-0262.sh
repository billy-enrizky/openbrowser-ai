#!/usr/bin/env bash
# Provision the pinned nine-arm benchmark toolchain on a clean Ubuntu 24.04 runner.
# The OpenBrowser candidate is built from the checked-out commit, not from PyPI.
# Mirrors the macOS cache layout under ~/.cache/openbrowser-interactive-bench.
set -euo pipefail

ROOT="${COHORT_ROOT:-$HOME/.cache/openbrowser-interactive-bench}"
NODE_VERSION="22.24.0"
UV_VERSION="0.14.0"
CHROME_VERSION="159.0.8154.112"

apt_stage() {
  sudo apt-get update -qq
  sudo apt-get install -y --no-install-recommends \
    curl ca-certificates git xz-utils unzip zip build-essential pkg-config \
    python3 python3-venv python3-dev \
    libnss3 libnspr4 libatk1.0-0 libatk-bridge2.0-0 libcups2 libdrm2 libxkbcommon0 \
    libxcomposite1 libxdamage1 libxfixes3 libxrandr2 libgbm1 libpango-1.0-0 libcairo2 \
    libasound2t64 libxshmfence1 libx11-xcb1 libxcb-dri3-0 libxcursor1 libxi6 libxtst6 \
    libbrotli-dev libssl-dev musl-tools fonts-liberation >/tmp/cohort-apt.log 2>&1
  echo "apt=ok"
}

node_stage() {
  if [ -x "$ROOT/node-$NODE_VERSION/bin/node" ]; then
    "$ROOT/node-$NODE_VERSION/bin/node" --version
    return
  fi
  curl -fsSL "https://nodejs.org/dist/v$NODE_VERSION/node-v$NODE_VERSION-linux-x64.tar.xz" -o /tmp/cohort-node.tar.xz
  mkdir -p "$ROOT/node-$NODE_VERSION"
  tar -xJf /tmp/cohort-node.tar.xz -C "$ROOT/node-$NODE_VERSION" --strip-components=1
  "$ROOT/node-$NODE_VERSION/bin/node" --version
}

uv_stage() {
  if [ -x "$ROOT/uv/uv" ]; then
    "$ROOT/uv/uv" --version
    return
  fi
  curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" -o /tmp/cohort-uv-install.sh
  env UV_INSTALL_DIR="$ROOT/uv" sh /tmp/cohort-uv-install.sh >/tmp/cohort-uv-install.log 2>&1
  "$ROOT/uv/uv" --version
}

rust_stage() {
  export CARGO_HOME="$ROOT/cargo" RUSTUP_HOME="$ROOT/rustup"
  export PATH="$ROOT/cargo/bin:$PATH"
  if [ ! -x "$CARGO_HOME/bin/cargo" ]; then
    curl -sSf https://sh.rustup.rs -o /tmp/cohort-rustup.sh
    sh /tmp/cohort-rustup.sh -y --profile minimal --default-toolchain stable >/tmp/cohort-rustup.log 2>&1
  fi
  rustup target add x86_64-unknown-linux-musl >>/tmp/cohort-rustup.log 2>&1
  cargo --version
  rustc --version
  musl-gcc --version | head -1
}

chrome_stage() {
  mkdir -p "$ROOT/chrome-$CHROME_VERSION" "$ROOT/chrome-headless-shell-$CHROME_VERSION" /tmp/cohort-cft
  if [ ! -x "$ROOT/chrome-$CHROME_VERSION/chrome-linux64/chrome" ]; then
    curl -fsSL "https://storage.googleapis.com/chrome-for-testing-public/$CHROME_VERSION/linux64/chrome-linux64.zip" -o /tmp/cohort-cft/chrome.zip
    unzip -q -o /tmp/cohort-cft/chrome.zip -d "$ROOT/chrome-$CHROME_VERSION"
  fi
  if [ ! -x "$ROOT/chrome-headless-shell-$CHROME_VERSION/chrome-headless-shell-linux64/chrome-headless-shell" ]; then
    curl -fsSL "https://storage.googleapis.com/chrome-for-testing-public/$CHROME_VERSION/linux64/chrome-headless-shell-linux64.zip" -o /tmp/cohort-cft/headless.zip
    unzip -q -o /tmp/cohort-cft/headless.zip -d "$ROOT/chrome-headless-shell-$CHROME_VERSION"
  fi
  # Ubuntu 24.04 blocks unprivileged user namespaces via AppArmor; give Chrome for Testing its
  # SUID sandbox helper instead of passing --no-sandbox (which the pinned harness never passes).
  sudo chown root:root "$ROOT/chrome-$CHROME_VERSION/chrome-linux64/chrome_sandbox"
  sudo chmod 4755 "$ROOT/chrome-$CHROME_VERSION/chrome-linux64/chrome_sandbox"
  "$ROOT/chrome-$CHROME_VERSION/chrome-linux64/chrome" --version
  "$ROOT/chrome-headless-shell-$CHROME_VERSION/chrome-headless-shell-linux64/chrome-headless-shell" --version
  stat -c '%a %U:%G %n' "$ROOT/chrome-$CHROME_VERSION/chrome-linux64/chrome_sandbox"
}

npm_stage() {
  export PATH="$ROOT/node-$NODE_VERSION/bin:$PATH"
  mkdir -p "$ROOT/npm" "$ROOT/playwright-native-0.0.88-0.1.27"
  if [ ! -x "$ROOT/npm/node_modules/.bin/agent-browser" ]; then
    (cd "$ROOT/npm" && npm init -y >/dev/null 2>&1 && npm install --no-audit --no-fund agent-browser@0.45.1 chrome-devtools-mcp@1.17.0 >>/tmp/cohort-npm.log 2>&1)
  fi
  if [ ! -x "$ROOT/playwright-native-0.0.88-0.1.27/node_modules/.bin/playwright-cli" ]; then
    (cd "$ROOT/playwright-native-0.0.88-0.1.27" && npm init -y >/dev/null 2>&1 && npm install --no-audit --no-fund @playwright/cli@0.1.27 @playwright/mcp@0.0.88 >>/tmp/cohort-npm.log 2>&1)
  fi
  "$ROOT/npm/node_modules/.bin/agent-browser" --version
  node -p "require('$ROOT/npm/node_modules/chrome-devtools-mcp/package.json').version"
  node -p "require('$ROOT/playwright-native-0.0.88-0.1.27/node_modules/@playwright/cli/package.json').version"
  node -p "require('$ROOT/playwright-native-0.0.88-0.1.27/node_modules/@playwright/mcp/package.json').version"
}

python_stage() {
  export PATH="$ROOT/uv:$ROOT/cargo/bin:$PATH"
  export CARGO_HOME="$ROOT/cargo" RUSTUP_HOME="$ROOT/rustup"
  if [ ! -x "$ROOT/browser-use-venv/bin/browser-use" ]; then
    "$ROOT/uv/uv" venv --python 3.12 "$ROOT/browser-use-venv" >/tmp/cohort-venv.log 2>&1
    "$ROOT/uv/uv" pip install --python "$ROOT/browser-use-venv/bin/python" browser-use==1.0.12 >>/tmp/cohort-venv.log 2>&1
  fi
  local candidate_src="${CANDIDATE_SOURCE_DIR:-${GITHUB_WORKSPACE:-$PWD}}"
  local candidate_sha
  candidate_sha="$(git -C "$candidate_src" rev-parse HEAD 2>/dev/null || echo unknown)"
  if [ ! -x "$ROOT/candidate-venv/bin/openbrowser-ai" ]; then
    "$ROOT/uv/uv" venv --python 3.12 "$ROOT/candidate-venv" >>/tmp/cohort-venv.log 2>&1
    # The release wheel ships the native CLI as openbrowser-ai. Build the
    # candidate the same way: OPENBROWSER_BUILD_NATIVE=1 compiles the crate for
    # the musl target, so the hidden worker and recognizer subcommands exist.
    (
      cd "$candidate_src"
      export OPENBROWSER_BUILD_NATIVE=1
      export OPENBROWSER_NATIVE_TARGET=x86_64-unknown-linux-musl
      export CC_x86_64_unknown_linux_musl=musl-gcc
      export CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER=musl-gcc
      "$ROOT/uv/uv" pip install --python "$ROOT/candidate-venv/bin/python" ".[mcp]" >>/tmp/cohort-venv.log 2>&1
    )
  fi
  echo "candidate_commit=$candidate_sha"
  "$ROOT/browser-use-venv/bin/browser-use" --version
  "$ROOT/candidate-venv/bin/openbrowser-ai" --version
  # A pure Python wheel answers this hidden probe with a Click error. Fail the
  # provisioning step here instead of failing the gates ten minutes later.
  if ! "$ROOT/candidate-venv/bin/openbrowser-ai" __mcp-catalog | grep -q '"hash"'; then
    echo "candidate is not the native CLI"
    exit 1
  fi
  echo "candidate_native=ok"
}

bench_env_stage() {
  export PATH="$ROOT/uv:$PATH"
  cd "${GITHUB_WORKSPACE:-$PWD}"
  if [ ! -x "$ROOT/openbrowser-env/bin/python" ]; then
    UV_PROJECT_ENVIRONMENT="$ROOT/openbrowser-env" "$ROOT/uv/uv" sync --locked --all-extras >/tmp/cohort-uv-sync.log 2>&1
  fi
  "$ROOT/openbrowser-env/bin/python" -c "import psutil, selectolax; print('bench_python=ok')"
}

lightpanda_stage() {
  mkdir -p "$ROOT/lightpanda-1.0.11"
  if [ ! -x "$ROOT/lightpanda-1.0.11/lightpanda" ]; then
    curl -fsSL https://github.com/lightpanda-io/browser/releases/download/1.0.11/lightpanda-x86_64-linux -o "$ROOT/lightpanda-1.0.11/lightpanda"
    chmod +x "$ROOT/lightpanda-1.0.11/lightpanda"
  fi
  "$ROOT/lightpanda-1.0.11/lightpanda" version
}

firecrawl_stage() {
  mkdir -p "$ROOT/firecrawl-tools"
  if [ ! -x "$ROOT/firecrawl-tools/bin/firecrawl-local" ]; then
    if ! command -v cargo >/dev/null 2>&1; then
      curl -sSf https://sh.rustup.rs -o /tmp/cohort-rustup.sh
      env CARGO_HOME="$ROOT/cargo" RUSTUP_HOME="$ROOT/rustup" sh /tmp/cohort-rustup.sh -y --profile minimal --default-toolchain stable >/tmp/cohort-rustup.log 2>&1
      export PATH="$ROOT/cargo/bin:$PATH"
    fi
    cargo install firecrawl-local --version 0.1.1 --locked --root "$ROOT/firecrawl-tools" >/tmp/cohort-firecrawl.log 2>&1
  fi
  "$ROOT/firecrawl-tools/bin/firecrawl-local" --version
}

blood_browser_stage() {
  local version="0.1.12"
  local archive_sha="8671c280575f8b568869f02c2dc51c84338bcbe4a8cd6ff359641ea9d3a6fd2c"
  mkdir -p "$ROOT/blood-browser-$version"
  if [ ! -x "$ROOT/blood-browser-$version/blood-browser" ]; then
    curl -fsSL "https://github.com/context-dot-dev/blood-browser/releases/download/v$version/blood-browser-linux-x64.gz" -o /tmp/cohort-blood-browser.gz
    echo "$archive_sha  /tmp/cohort-blood-browser.gz" | sha256sum -c -
    gzip -dc /tmp/cohort-blood-browser.gz > "$ROOT/blood-browser-$version/blood-browser"
    chmod +x "$ROOT/blood-browser-$version/blood-browser"
  fi
  "$ROOT/blood-browser-$version/blood-browser" --version
}

bareweb_stage() {
  local commit="e1a8ffeee69cf729db6dc251e093f73df44aaf2a"
  local src="$ROOT/bareweb-${commit:0:8}"
  if [ -x "$ROOT/cargo/bin/cargo" ]; then
    export PATH="$ROOT/cargo/bin:$PATH"
  fi
  if [ ! -x "$src/target/release/bareweb" ]; then
    if ! command -v cargo >/dev/null 2>&1; then
      curl -sSf https://sh.rustup.rs -o /tmp/cohort-rustup.sh
      env CARGO_HOME="$ROOT/cargo" RUSTUP_HOME="$ROOT/rustup" sh /tmp/cohort-rustup.sh -y --profile minimal --default-toolchain stable >/tmp/cohort-rustup.log 2>&1
      export PATH="$ROOT/cargo/bin:$PATH"
    fi
    if [ ! -d "$src/.git" ]; then
      mkdir -p "$src"
      git -C "$src" init -q
      git -C "$src" remote add origin https://github.com/chetanchet/bareweb.git
    fi
    git -C "$src" fetch -q --depth 1 origin "$commit"
    git -C "$src" checkout -q --detach FETCH_HEAD
    if ! (cd "$src" && cargo build --release >>/tmp/cohort-bareweb.log 2>&1); then
      tail -40 /tmp/cohort-bareweb.log
      exit 1
    fi
  fi
  "$src/target/release/bareweb" --version
}

all_stages() {
  apt_stage
  node_stage
  uv_stage
  rust_stage
  chrome_stage
  npm_stage
  python_stage
  bench_env_stage
  lightpanda_stage
  firecrawl_stage
  blood_browser_stage
  bareweb_stage
}

published_stages() {
  apt_stage
  node_stage
  uv_stage
  rust_stage
  chrome_stage
  npm_stage
  python_stage
  bench_env_stage
  lightpanda_stage
  firecrawl_stage
}

"${1:-all_stages}"

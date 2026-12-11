#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# Abstracts Explorer — Podman quadlet installer
# https://abstracts-explorer.readthedocs.io/en/latest/docker.html
#
# Downloads configuration files, generates secrets, installs systemd units,
# and pulls the Ollaya guard model by default so that Abstracts Explorer starts
# automatically on boot.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/thawn/abstracts-explorer/main/scripts/install-podman.sh | bash -s -- [OPTIONS]
#
# Options:
#   --variant caddy|nginx   TLS variant (default: caddy)
#   --branch  BRANCH        Git branch to download from (default: main)
#   --reinstall             Refresh files without root (skips system socket units)
#   --no-pull-ollaya        Skip pulling the Ollaya guard model (default: pull)
#   --help                  Show this help message
# ──────────────────────────────────────────────────────────────────────────────
set -euo pipefail

# ── defaults ──────────────────────────────────────────────────────────────────
VARIANT="caddy"
BRANCH="main"
REINSTALL=false
PULL_OLLAYA=true
OLLAYA_GUARD_MODEL="laya:multilingual"
ABSTRACTS_EXPLORER_TAG="${ABSTRACTS_EXPLORER_TAG:-latest}"
BASE_URL=""  # set after parsing args
DEPLOY_DIR="$HOME/abstracts-explorer"
QUADLET_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/containers/systemd"
ENVIRONMENT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/environment.d"

# ── helpers ───────────────────────────────────────────────────────────────────
info()  { printf '\033[1;34m▸ %s\033[0m\n' "$*"; }
ok()    { printf '\033[1;32m✔ %s\033[0m\n' "$*"; }
warn()  { printf '\033[1;33m⚠ %s\033[0m\n' "$*" >&2; }
die()   { printf '\033[1;31m✘ %s\033[0m\n' "$*" >&2; exit 1; }

usage() {
    sed -n '/^# Usage:/,/^# ─/{ /^# ─/d; s/^# //; p }' "$0" 2>/dev/null || cat <<'EOF'
Usage: install-podman.sh [OPTIONS]
  --variant caddy|nginx   TLS variant (default: caddy)
  --branch  BRANCH        Git branch to download from (default: main)
  --reinstall             Refresh files without root (skips system socket units)
  --no-pull-ollaya        Skip pulling the Ollaya guard model (default: pull)
  --help                  Show this help message
EOF
    exit 0
}

require_cmd() {
    command -v "$1" >/dev/null 2>&1 || die "'$1' is required but not installed."
}

download() {
    # download URL DEST
    curl -fsSL "$1" -o "$2" || die "Failed to download $1"
}

merge_env_file() {
    # merge_env_file NEW OLD DEST
    # Use NEW as the template, but keep every KEY=value pair from OLD.
    # Keys that only exist in OLD are appended at the end.
    local new_file="$1" old_file="$2" dest="$3"
    local tmp

    if [ ! -f "$old_file" ]; then
        chmod 600 "$new_file"
        mv "$new_file" "$dest"
        return
    fi

    tmp="$(mktemp "${dest}.new.XXXXXX")"
    awk '
        FNR == NR {
            key = $0
            sub(/^[[:space:]]*/, "", key)
            if (key ~ /^[A-Za-z_][A-Za-z0-9_]*=/) {
                name = key
                sub(/=.*/, "", name)
                if (!(name in old)) {
                    order[++count] = name
                }
                old[name] = $0
            }
            next
        }
        {
            key = $0
            sub(/^[[:space:]]*/, "", key)
            if (key ~ /^[A-Za-z_][A-Za-z0-9_]*=/) {
                name = key
                sub(/=.*/, "", name)
                if (name in old) {
                    print old[name]
                    emitted[name] = 1
                    next
                }
            }
            print
        }
        END {
            for (i = 1; i <= count; i++) {
                name = order[i]
                if (!(name in emitted)) {
                    print old[name]
                }
            }
        }
    ' "$old_file" "$new_file" > "$tmp" || {
        rm -f "$tmp" "$new_file"
        die "Failed to merge environment file"
    }

    chmod 600 "$tmp"
    mv "$tmp" "$dest"
    rm -f "$new_file"
}

generate_password() {
    # 32-character alphanumeric password.  Read 48 random bytes to ensure
    # enough characters survive the base64 + alphanumeric filter.
    head -c 48 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 32
}

pull_ollaya_model() {
    # Start Ollaya, pull the guard model, reload it, and wait for readiness.
    # Returns nonzero on failure so the installer can continue with a warning.
    local deadline

    info "Starting Ollaya and pulling the guard model ($OLLAYA_GUARD_MODEL)"
    if ! systemctl --user start abstracts-ollaya; then
        warn "Could not start abstracts-ollaya; pull the guard model manually later:"
        warn "  podman exec abstracts-ollaya ollaya pull $OLLAYA_GUARD_MODEL"
        return 1
    fi

    if ! podman exec abstracts-ollaya ollaya pull "$OLLAYA_GUARD_MODEL"; then
        warn "Failed to pull $OLLAYA_GUARD_MODEL; retry manually later:"
        warn "  podman exec abstracts-ollaya ollaya pull $OLLAYA_GUARD_MODEL"
        return 1
    fi

    info "Reloading Ollaya with the guard model"
    if ! systemctl --user restart abstracts-ollaya; then
        warn "Pulled $OLLAYA_GUARD_MODEL but could not restart abstracts-ollaya."
        return 1
    fi

    info "Waiting for Ollaya readiness"
    deadline=$((SECONDS + 120))
    while (( SECONDS < deadline )); do
        if podman healthcheck run abstracts-ollaya >/dev/null 2>&1; then
            ok "Ollaya guard model is ready"
            return 0
        fi
        sleep 2
    done

    warn "Ollaya did not become healthy within 120s; check 'podman healthcheck run abstracts-ollaya'."
    return 1
}

# ── parse arguments ──────────────────────────────────────────────────────────
while [ $# -gt 0 ]; do
    case "$1" in
        --variant) VARIANT="${2:?--variant requires a value}"; shift 2 ;;
        --branch)  BRANCH="${2:?--branch requires a value}";   shift 2 ;;
        --reinstall) REINSTALL=true; shift ;;
        --pull-ollaya) PULL_OLLAYA=true; shift ;;
        --no-pull-ollaya) PULL_OLLAYA=false; shift ;;
        --help)    usage ;;
        *)         die "Unknown option: $1" ;;
    esac
done

case "$VARIANT" in
    nginx|caddy) ;;
    *) die "Invalid variant '$VARIANT'. Use 'nginx' or 'caddy'." ;;
esac

if [[ ! "$ABSTRACTS_EXPLORER_TAG" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$ ]]; then
    die "Invalid ABSTRACTS_EXPLORER_TAG '$ABSTRACTS_EXPLORER_TAG'."
fi

BASE_URL="https://raw.githubusercontent.com/thawn/abstracts-explorer/${BRANCH}"

# ── pre-flight checks ────────────────────────────────────────────────────────
require_cmd curl
require_cmd podman
require_cmd systemctl
require_cmd loginctl

info "Installing Abstracts Explorer (variant: $VARIANT, branch: $BRANCH)"

# ── 1. Create directory structure ─────────────────────────────────────────────
info "Creating directory structure under $DEPLOY_DIR"
mkdir -p "$DEPLOY_DIR"
mkdir -p "$QUADLET_DIR"
mkdir -p "$ENVIRONMENT_DIR"

printf 'ABSTRACTS_EXPLORER_TAG=%s\n' "$ABSTRACTS_EXPLORER_TAG" \
    > "$ENVIRONMENT_DIR/abstracts-explorer.conf"
chmod 644 "$ENVIRONMENT_DIR/abstracts-explorer.conf"
systemctl --user set-environment "ABSTRACTS_EXPLORER_TAG=$ABSTRACTS_EXPLORER_TAG"
ok "Container tag '$ABSTRACTS_EXPLORER_TAG' configured for this user"

if [ "$VARIANT" = "nginx" ]; then
    mkdir -p "$DEPLOY_DIR/nginx" "$DEPLOY_DIR/certs"
elif [ "$VARIANT" = "caddy" ]; then
    mkdir -p "$DEPLOY_DIR/caddy"
fi

# ── 2. Download configuration files ──────────────────────────────────────────
info "Downloading configuration files from branch '$BRANCH'"

# Environment file (no secrets — restrict permissions anyway for safety).
# Merge with an existing file so locally customized values are preserved.
ENV_FILE="$DEPLOY_DIR/abstracts-explorer.env"
ENV_NEW="$(mktemp "${ENV_FILE}.new.XXXXXX")"
download "$BASE_URL/systemd/abstracts-explorer.env" "$ENV_NEW"
merge_env_file "$ENV_NEW" "$ENV_FILE" "$ENV_FILE"

# Update script
download "$BASE_URL/scripts/update-podman.sh" \
         "$DEPLOY_DIR/update-podman.sh"
chmod +x "$DEPLOY_DIR/update-podman.sh"

# Readiness probe mounted into the Ollaya container.
download "$BASE_URL/scripts/ollaya-guard-healthcheck.sh" \
         "$DEPLOY_DIR/ollaya-guard-healthcheck.sh"
chmod 755 "$DEPLOY_DIR/ollaya-guard-healthcheck.sh"

# Shared quadlet files
for f in \
    abstracts-explorer.container \
    abstracts-postgres.container \
    abstracts-chromadb.container \
    abstracts-ollaya.container \
    abstracts.network \
    abstracts-data.volume \
    abstracts-chromadb-data.volume \
    abstracts-postgres-data.volume \
    abstracts-ollaya.volume; do
    download "$BASE_URL/systemd/user/$f" "$QUADLET_DIR/$f"
done

# Log-retention timer (regular user units, not Quadlet)
SYSTEMD_USER_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
mkdir -p "$SYSTEMD_USER_DIR"
for f in \
    abstracts-log-cleanup.service \
    abstracts-log-cleanup.timer \
    abstracts-data-export.service \
    abstracts-data-export.timer \
    abstracts-ollaya-ready.service; do
    download "$BASE_URL/systemd/user/$f" "$SYSTEMD_USER_DIR/$f"
done

# Variant-specific files
if [ "$VARIANT" = "nginx" ]; then
    download "$BASE_URL/systemd/user/nginx/abstracts-nginx.container" \
             "$QUADLET_DIR/abstracts-nginx.container"
    download "$BASE_URL/nginx/nginx.quadlet.conf" \
             "$DEPLOY_DIR/nginx/nginx.quadlet.conf"
elif [ "$VARIANT" = "caddy" ]; then
    download "$BASE_URL/systemd/user/caddy/abstracts-caddy.container" \
             "$QUADLET_DIR/abstracts-caddy.container"
    download "$BASE_URL/systemd/user/caddy/abstracts-caddy-data.volume" \
             "$QUADLET_DIR/abstracts-caddy-data.volume"
    download "$BASE_URL/caddy/Caddyfile" \
             "$DEPLOY_DIR/caddy/Caddyfile"
fi

# System socket units (needs sudo)
if [ "$REINSTALL" = true ]; then
    if [ -f /etc/systemd/system/abstracts-web.socket ] \
        && [ -f /etc/systemd/system/abstracts-web-proxy.service ]; then
        ok "System socket units already installed — skipping (no sudo needed)"
    else
        warn "System socket units are not installed. Run once without --reinstall to install them with sudo."
    fi
else
    info "Installing system socket units (requires sudo)"
    TMPDIR_SYSTEM=$(mktemp -d)
    download "$BASE_URL/systemd/system/abstracts-web.socket" \
             "$TMPDIR_SYSTEM/abstracts-web.socket"
    download "$BASE_URL/systemd/system/abstracts-web-proxy.service" \
             "$TMPDIR_SYSTEM/abstracts-web-proxy.service"

    # Set SocketUser to the current user's UID
    CURRENT_UID=$(id -u)
    sed -i "s/^SocketUser=.*/SocketUser=${CURRENT_UID}/" \
        "$TMPDIR_SYSTEM/abstracts-web.socket"

    sudo cp "$TMPDIR_SYSTEM/abstracts-web.socket"       /etc/systemd/system/
    sudo cp "$TMPDIR_SYSTEM/abstracts-web-proxy.service" /etc/systemd/system/
    rm -rf "$TMPDIR_SYSTEM"

    sudo systemctl daemon-reload
    sudo systemctl enable --now abstracts-web.socket
    ok "System socket units installed and enabled"
fi

# Reload the user systemd manager so Podman Quadlet generates the .service
# units from the .container / .volume / .network files installed above.
# Without this step 'abstracts-explorer.service' (and friends) do not exist yet.
info "Reloading user systemd daemon (Podman Quadlet generator)"
systemctl --user daemon-reload
ok "User systemd daemon reloaded — quadlet service units are now available"

# ── 3. Enable lingering ──────────────────────────────────────────────────────
if loginctl show-user "$USER" -p Linger 2>/dev/null | grep -q '^Linger=yes$'; then
    ok "Lingering already enabled for user $USER"
else
    info "Enabling lingering for user $USER"
    loginctl enable-linger "$USER"
    ok "Lingering enabled"
fi

# ── 4. Generate database password and store as Podman secret ─────────────────
if podman secret inspect postgres-password >/dev/null 2>&1; then
    ok "Podman secret 'postgres-password' already exists — keeping it"
else
    info "Generating database password"
    DB_PASSWORD=$(generate_password)
    printf '%s' "$DB_PASSWORD" | podman secret create postgres-password -
    ok "Podman secret 'postgres-password' created"
fi

# ── 4b. Generate Ollaya guard API key and store as Podman secret ────────────
if podman secret inspect ollaya-api-key >/dev/null 2>&1; then
    ok "Podman secret 'ollaya-api-key' already exists — keeping it"
else
    info "Generating Ollaya API key"
    GUARD_API_KEY=$(generate_password)
    printf '%s' "$GUARD_API_KEY" | podman secret create ollaya-api-key -
    ok "Podman secret 'ollaya-api-key' created"
fi

# ── 4c. Pull the Ollaya guard model (default on) ────────────────────────────
GUARD_ENABLED_IN_ENV=0
if grep -Eiq '^GUARD_ENABLED=(true|1|yes|on)' "$DEPLOY_DIR/abstracts-explorer.env" 2>/dev/null; then
    GUARD_ENABLED_IN_ENV=1
fi

OLLAYA_MODEL_READY=0
if [ "$PULL_OLLAYA" != true ]; then
    info "Skipping Ollaya model pull (--no-pull-ollaya)"
elif [ "$GUARD_ENABLED_IN_ENV" != "1" ]; then
    info "Skipping Ollaya model pull (GUARD_ENABLED is not true)"
elif pull_ollaya_model; then
    OLLAYA_MODEL_READY=1
fi

# ── 5. Enable log-retention timer (GDPR: 7 days) ────────────────────────────
info "Enabling log-retention timer (GDPR: 7-day vacuum)"
# The timer runs 'journalctl --user --vacuum-time=7d' daily so container logs
# are automatically deleted after 7 days.
# Reload to ensure the timer unit is visible before enabling it.
systemctl --user daemon-reload
systemctl --user enable --now abstracts-log-cleanup.timer
ok "Log-retention timer enabled"

# ── 5b. Enable daily data-export timer ──────────────────────────────────────
info "Enabling daily monitoring/feedback JSONL export timer"
systemctl --user enable --now abstracts-data-export.timer
ok "Data-export timer enabled"

# ── 6. Prompt for remaining configuration ────────────────────────────────────
echo ""
info "Configuration files are in $DEPLOY_DIR"

if [ "$VARIANT" = "nginx" ]; then
    warn "Place the full certificate chain and private key in:"
    echo "  $DEPLOY_DIR/certs/cert.pem   (leaf + intermediates)"
    echo "  $DEPLOY_DIR/certs/key.pem"
    echo "  PKCS#12 bundle? Use scripts/extract-pkcs12-certs.sh (--fetch-intermediate if it has no chain)."
    echo ""
elif [ "$VARIANT" = "caddy" ]; then
    warn "Edit the Caddyfile to set your domain and email:"
    echo "  $DEPLOY_DIR/caddy/Caddyfile"
    echo ""
fi

if podman secret inspect llm-backend-auth-token >/dev/null 2>&1; then
    LLM_TOKEN_EXISTS=1
    ok "Podman secret 'llm-backend-auth-token' already exists — keeping it"
else
    LLM_TOKEN_EXISTS=0
    warn "Create the LLM backend API token secret:"
    echo "  printf '%s' 'YOUR_TOKEN' | podman secret create llm-backend-auth-token -"
fi
echo ""
warn "Review and edit the environment file:"
echo "  $DEPLOY_DIR/abstracts-explorer.env"
echo ""
if [ "$GUARD_ENABLED_IN_ENV" = "1" ] && [ "$OLLAYA_MODEL_READY" != "1" ]; then
    warn "The Ollaya guard model is not ready; pull it before starting the app (see next steps)."
    echo ""
fi

# ── 7. Print next steps ──────────────────────────────────────────────────────
if [ "$LLM_TOKEN_EXISTS" = "1" ]; then
    TOKEN_STEP="  1. LLM backend API token secret 'llm-backend-auth-token' already exists."
else
    TOKEN_STEP="  1. Create the LLM backend API token secret:
       printf '%s' 'YOUR_TOKEN' | podman secret create llm-backend-auth-token -"
fi

if [ "$GUARD_ENABLED_IN_ENV" = "1" ] && [ "$OLLAYA_MODEL_READY" != "1" ]; then
    START_STEP="  4. Start the data services and Ollaya:
       systemctl --user start abstracts-postgres abstracts-chromadb abstracts-ollaya

  5. Pull the Ollaya guard model and reload it:
       podman exec abstracts-ollaya ollaya pull $OLLAYA_GUARD_MODEL
       systemctl --user restart abstracts-ollaya

  6. Start the application (it waits up to 120s for Ollaya readiness, then starts fail-open):
       systemctl --user start abstracts-explorer"
    PROXY_STEP=7
    STATUS_STEP=8
else
    START_STEP="  4. Start all services:
       systemctl --user start abstracts-postgres abstracts-chromadb abstracts-ollaya abstracts-explorer"
    PROXY_STEP=5
    STATUS_STEP=6
fi

cat <<EOF

$(ok "Installation complete!")

Next steps:
$TOKEN_STEP

  2. Edit the environment file:
       nano $DEPLOY_DIR/abstracts-explorer.env
EOF

if [ "$VARIANT" = "nginx" ]; then
    cat <<EOF

  3. Place the full SSL certificate chain and key:
       cp /path/to/cert.pem $DEPLOY_DIR/certs/   # leaf + intermediates
       cp /path/to/key.pem  $DEPLOY_DIR/certs/
     For PKCS#12 bundles, extract the full chain instead of using -clcerts:
       openssl pkcs12 -legacy -in bundle.p12 -nokeys -out $DEPLOY_DIR/certs/cert.pem
       openssl pkcs12 -legacy -in bundle.p12 -nocerts -noenc -out $DEPLOY_DIR/certs/key.pem
       chmod 600 $DEPLOY_DIR/certs/key.pem
EOF
elif [ "$VARIANT" = "caddy" ]; then
    cat <<EOF

  3. Edit the Caddyfile (set domain and email):
       nano $DEPLOY_DIR/caddy/Caddyfile
EOF
fi

cat <<EOF

$START_STEP
EOF

if [ "$VARIANT" = "nginx" ]; then
    echo ""
    echo "  $PROXY_STEP. Start the reverse proxy:"
    echo "       systemctl --user start abstracts-nginx"
else
    echo ""
    echo "  $PROXY_STEP. Start the reverse proxy:"
    echo "       systemctl --user start abstracts-caddy"
fi

cat <<EOF

  $STATUS_STEP. Check status:
       systemctl --user status 'abstracts-*'

  Optional — enable GitHub token (only required for OCI registry uploads, downloads work without):
       printf '%s' 'YOUR_GITHUB_TOKEN' | podman secret create github-token -
       # Then uncomment the Secret=github-token line in:
       #   $QUADLET_DIR/abstracts-explorer.container

Documentation: https://abstracts-explorer.readthedocs.io/en/latest/docker.html
EOF

# Docker and Podman Setup Guide

This guide explains how to run Abstracts Explorer using containers with Podman (recommended) or Docker.

**Note:** The Docker build compiles the TypeScript web UI bundle in a dedicated Node.js build stage (esbuild); the runtime container is production-optimized and does **not** require Node.js. CSS/font assets are committed to the repository.

## Rootless Containers with Podman Quadlets (recommended systemd-native setup)

The `systemd/` directory contains Podman
[quadlet](https://docs.podman.io/en/latest/markdown/podman-systemd.unit.5.html)
files that integrate the container stack directly with systemd.  Quadlets are
the modern, daemonless alternative to podman-compose: each container, volume,
and network is a native systemd unit, giving you the full `systemctl` and
`journalctl` experience with no compose wrapper needed.

Two TLS variants are provided:

| Variant             | Reverse proxy        | Certificate source                                       |
| ------------------- | -------------------- | -------------------------------------------------------- |
| **caddy** (default) | Caddy                | Automatic Let's Encrypt (recommended for public domains) |
| **nginx**           | nginx (unprivileged) | Your own certificate files (`cert.pem` / `key.pem`)      |

### Architecture

```{mermaid}
flowchart TD
    Internet["Internet"]
    socket["systemd socket<br/>:80 / :443 (root)"]
    proxy["systemd-socket-proxyd"]
    rproxy["nginx or Caddy<br/>(rootless Podman)"]
    app["abstracts-explorer:5000"]
    pg["PostgreSQL"]
    chroma["ChromaDB"]
    ollaya["Ollaya<br/>(CPU decision model)"]

    Internet --> socket
    socket --> proxy
    proxy -->|"127.0.0.1:8080"| rproxy
    rproxy --> app
    app --> pg
    app --> chroma
    app -->|"guard requests"| ollaya
```

Privileged ports 80/443 are held by a system-level systemd socket.
All containers run rootless under your normal user account — no `sysctl`
changes, no Docker daemon, no root containers.

Sensitive values (API tokens, database password) are stored as
[Podman secrets](https://docs.podman.io/en/latest/markdown/podman-secret-create.1.html)
and injected at runtime — they never appear in plain text in unit files or
environment files.

Container logs are automatically deleted after 7 days to comply with GDPR.
The install script sets up a daily systemd user timer (`abstracts-log-cleanup.timer`)
that vacuums journal entries older than 7 days.

The install script also enables `abstracts-data-export.timer`, which runs the
monitoring and user-feedback JSONL exports inside the application container
once a day. The files are written to `/app/data/exports/`, inside the
persistent `abstracts-data` volume.

### Optional chat input guard (Ollaya)

The optional guard runs a local decision model in a second CPU-only container.
It is reachable only on `abstracts.network`; no host port is published. The
model is stored in the `abstracts-ollaya` volume. The install script pulls it
by default. If you skipped that (`--no-pull-ollaya`), start Ollaya and pull it
once:

```bash
systemctl --user start abstracts-ollaya
podman exec abstracts-ollaya ollaya pull laya:multilingual
systemctl --user restart abstracts-ollaya
systemctl --user start abstracts-explorer
```

Ollaya's healthcheck is a readiness probe: it posts to `POST /v1/systemone`,
the same endpoint the guard uses, and only reports healthy once the configured
model can answer. The `abstracts-ollaya-ready` gate waits up to 120 seconds for
that probe before starting the application. The wait is bounded and the gate
always succeeds, so a stopped or misconfigured guard cannot prevent the app
from starting; chat then stays available and simply runs without the guard.
When `GUARD_ENABLED=false` the gate is skipped.

The install script also creates the `ollaya-api-key` Podman secret. It is
injected into both containers (as `OLLAYA_API_KEY` and `GUARD_API_KEY`).
Guard settings live in `abstracts-explorer.env`:

```bash
GUARD_ENABLED=true
GUARD_BACKEND_URL=http://abstracts-ollaya:11435
GUARD_MODEL=laya:multilingual
GUARD_TIMEOUT=2.0
GUARD_TOPIC_THRESHOLD=0.8
GUARD_JAILBREAK_THRESHOLD=0.8
```

`OLLAYA_HEALTH_MODEL` in `abstracts-ollaya.container` must match
`GUARD_MODEL` above. The guard is fail-open: if the Ollaya container is
stopped, unavailable, or too slow, chat continues normally. Tune
`OLLAYA_THREADS` in the `abstracts-ollaya.container` unit to the number of
physical cores; values above that can regress CPU throughput.

**macOS development note:** the image is Linux (`linux/amd64` and
`linux/arm64`), so it runs inside Podman’s Linux VM on macOS. Give that VM at
least 4 GB; the default 2 GB fails to load `laya:multilingual` with
`MODEL_LOAD_FAILED`. The ONNX Runtime
`Unknown CPU vendor. cpuinfo_vendor value: 0` warning is harmless. If needed,
use the native Ollaya installer for macOS instead.

### Automated install

An install script automates the full setup:

```bash
# Optional: choose the Abstracts Explorer container tag (defaults to latest):
export ABSTRACTS_EXPLORER_TAG=v1.2.3

# Caddy variant (automatic Let's Encrypt — default):
curl -fsSL https://raw.githubusercontent.com/thawn/abstracts-explorer/main/scripts/install-podman.sh | bash

# nginx variant (existing SSL certificate):
curl -fsSL https://raw.githubusercontent.com/thawn/abstracts-explorer/main/scripts/install-podman.sh \
  | bash -s -- --variant nginx

# Refresh files/config later without root (after the initial install):
curl -fsSL https://raw.githubusercontent.com/thawn/abstracts-explorer/main/scripts/install-podman.sh \
  | bash -s -- --reinstall

# Skip the default Ollaya guard model pull:
curl -fsSL https://raw.githubusercontent.com/thawn/abstracts-explorer/main/scripts/install-podman.sh \
  | bash -s -- --no-pull-ollaya
```

The `--reinstall` flag re-downloads quadlet and configuration files, creates any
missing Podman secrets, and reloads the user systemd daemon without requiring
`sudo`. It skips the root-owned system socket units (already installed by the
initial run) and preserves the existing `abstracts-explorer.env` by merging it
with the new template.

The installer pulls the Ollaya guard model (`laya:multilingual`) by default,
then restarts Ollaya and waits for the `/v1/systemone` readiness check. Use
`--no-pull-ollaya` to skip the download and pull it manually later.

The script:

1. Downloads all quadlet, configuration, and environment files. If
   `abstracts-explorer.env` already exists, it is merged with the new template:
   existing values are kept, new keys are added, and old-only keys are
   retained.
2. Saves `ABSTRACTS_EXPLORER_TAG` in the user's `environment.d` configuration
3. Installs the system socket units (requires `sudo`)
4. Enables lingering for your user
5. Generates a secure database password and stores it as a Podman secret
   (skipped if the secret already exists)
6. Generates the `ollaya-api-key` Podman secret
7. Pulls the Ollaya guard model, restarts Ollaya, and waits for readiness
   (skipped with `--no-pull-ollaya` or when `GUARD_ENABLED` is false)
8. Prints the remaining manual steps

The configured tag is used by both Quadlet and the update script. To change it
later, update `ABSTRACTS_EXPLORER_TAG` in
`~/.config/environment.d/abstracts-explorer.conf`, set the value in the current
user manager, then run the update script:

```bash
systemctl --user set-environment ABSTRACTS_EXPLORER_TAG=v1.2.3
~/abstracts-explorer/update-podman.sh
```

After the script finishes, you only need to:

1. **Create the LLM backend API token secret** (only if it does not already
   exist — the install script reports whether it is present):

   ```bash
   printf '%s' 'YOUR_BLABLADOR_TOKEN' | podman secret create llm-backend-auth-token -
   ```

2. **Edit the environment file** (`~/abstracts-explorer/abstracts-explorer.env`) to
   adjust model names, LLM backend URL, and other settings.

3. **Set up TLS:**
   - **Caddy:** edit `~/abstracts-explorer/caddy/Caddyfile` — replace
     `abstracts.example.com` with your domain and `your@email.com` with
     your email address.

   - **nginx:** place your certificate and key in `~/abstracts-explorer/certs/`

     ```bash
     cp /path/to/cert.pem ~/abstracts-explorer/certs/
     cp /path/to/key.pem  ~/abstracts-explorer/certs/
     ```

     `cert.pem` **must contain the full chain** — your server certificate followed
     by every intermediate certificate.  A leaf-only file makes non-browser
     clients (Python `requests`, `curl`, monitoring) fail with
     `unable to get local issuer certificate`, even though browsers may hide the
     problem by fetching the intermediate via AIA.

     ```bash
     # concatenate leaf + intermediate(s) into the served chain
     cat /path/to/leaf.pem /path/to/intermediate.pem > ~/abstracts-explorer/certs/cert.pem
     cp /path/to/key.pem ~/abstracts-explorer/certs/

     # verify the deployed chain (look for a chain depth > 0 and "Verify return code: 0")
     openssl s_client -connect abstracts.example.com:443 \
       -servername abstracts.example.com -showcerts
     ```

     **Extracting from a PKCS#12 bundle (.p12/.pfx):** do **not** use
     `openssl pkcs12 -clcerts` — it extracts only the leaf certificate and
     discards the intermediates. Export all certificates instead:

     ```bash
     # All certificates (leaf + intermediates) in one chain file
     openssl pkcs12 -legacy -in /path/to/bundle.p12 -nokeys \
       -out ~/abstracts-explorer/certs/cert.pem

     # Unencrypted private key (works for RSA and EC keys)
     openssl pkcs12 -legacy -in /path/to/bundle.p12 -nocerts -noenc \
       -out ~/abstracts-explorer/certs/key.pem
     chmod 600 ~/abstracts-explorer/certs/key.pem

     # chain count should be >= 2; the first certificate must be the server cert
     grep -c 'BEGIN CERTIFICATE' ~/abstracts-explorer/certs/cert.pem
     openssl crl2pkcs7 -nocrl -certfile ~/abstracts-explorer/certs/cert.pem \
       | openssl pkcs7 -print_certs -noout
     ```

     Use `-nodes` instead of `-noenc` on older OpenSSL/LibreSSL. The bundled
     helper [`scripts/extract-pkcs12-certs.sh`](https://github.com/thawn/abstracts-explorer/blob/main/scripts/extract-pkcs12-certs.sh)
     automates the extraction, checks the key matches the leaf certificate, and
     validates the assembled chain:

     ```bash
     ./scripts/extract-pkcs12-certs.sh /path/to/bundle.p12 ~/abstracts-explorer/certs
     ```

     If the helper reports `cert.pem still contains only the leaf certificate`,
     the `.p12` itself has no intermediate. Supply one or let the helper fetch it
     from the leaf's `CA Issuers` (AIA) URI:

     ```bash
     # With an intermediate you already have (PEM or DER)
     ./scripts/extract-pkcs12-certs.sh /path/to/bundle.p12 ~/abstracts-explorer/certs \
       --intermediate /path/to/intermediate.pem

     # Or fetch the missing intermediate from the leaf's AIA URI
     ./scripts/extract-pkcs12-certs.sh /path/to/bundle.p12 ~/abstracts-explorer/certs \
       --fetch-intermediate
     ```

     Fetching is opt-in because it uses the network and the AIA URI may be plain
     HTTP; the helper validates that the downloaded certificate signs the leaf
     before replacing `cert.pem`. For the staging certificate the intermediate is
     `GEANT TLS RSA 1` (AIA: `http://crt.harica.gr/HARICA-GEANT-TLS-R1.cer`).

4. **Start all services:**

   ```bash
   systemctl --user daemon-reload
   systemctl --user start abstracts-postgres abstracts-chromadb abstracts-ollaya abstracts-explorer
   # Caddy variant:
   systemctl --user start abstracts-caddy
   # nginx variant:
   systemctl --user start abstracts-nginx
   ```

### Configuration

All non-secret settings live in a single environment file:

```text
~/abstracts-explorer/abstracts-explorer.env
```

Edit this file to change the LLM backend URL, model names, log level, RAG
parameters, and other options.  Changes take effect after restarting the
abstracts-explorer service:

```bash
systemctl --user restart abstracts-explorer
```

### Managing secrets

| Secret                   | Required | Purpose                                                         |
| ------------------------ | -------- | --------------------------------------------------------------- |
| `postgres-password`      | Yes      | PostgreSQL database password (auto-generated by install script) |
| `llm-backend-auth-token` | Yes      | Blablador or other LLM backend API key                          |
| `ollaya-api-key`         | No       | Bearer token shared by the app and the Ollaya guard container   |
| `github-token`           | No       | GitHub token for the OCI registry feature                       |

Create or update a secret:

```bash
printf '%s' 'NEW_VALUE' | podman secret create --replace SECRET_NAME -
systemctl --user restart abstracts-explorer  # pick up the new value
```

**GitHub token (optional):** To enable OCI registry pulls, create the
secret and then uncomment the `Secret=github-token` line in
`~/.config/containers/systemd/abstracts-explorer.container`:

```bash
printf '%s' 'YOUR_GITHUB_TOKEN' | podman secret create github-token -
# Then edit ~/.config/containers/systemd/abstracts-explorer.container
# and uncomment:  Secret=github-token,type=env,target=GITHUB_TOKEN
systemctl --user daemon-reload
systemctl --user restart abstracts-explorer
```

### Checking status and logs

```bash
# Status of all services
systemctl --user status 'abstracts-*'

# Follow logs for a specific container
journalctl --user -u abstracts-explorer -f

# Follow logs for all containers
journalctl --user -u 'abstracts-*' -f
```

Log entries older than 7 days are vacuumed automatically by the
`abstracts-log-cleanup.timer` user timer installed by the install script.
To check the timer's status:

```bash
systemctl --user status abstracts-log-cleanup.timer
```

### Updating containers

An update script pulls the latest images and restarts all services:

```bash
~/abstracts-explorer/update-podman.sh
```

Or download and run it directly:

```bash
curl -fsSL https://raw.githubusercontent.com/thawn/abstracts-explorer/main/scripts/update-podman.sh | bash
```

### Download data

The final step is to populate the database. There are three options:

#### Get pre-generated data from the registry

After the services are running, use the CLI to [download pre-generated data from the registry](registry.md):

```bash
podman exec abstracts-explorer \
  abstracts-explorer registry pull
```

#### Run the full pipeline inside the container

Alternatively, you can run the full [download and embedding pipeline](cli_reference.md) inside the container:

```bash
podman exec abstracts-explorer \
  abstracts-explorer data download
podman exec abstracts-explorer \
  abstracts-explorer embeddings create
podman exec abstracts-explorer \
  abstracts-explorer clustering cache populate
```

#### Migrate existing data

If you have an existing Docker Compose deployment and want to migrate to the
Podman quadlet setup, execute the migration script in the directory of your existing `docker-compose.yml`:

```bash
curl -fsSL https://raw.githubusercontent.com/thawn/abstracts-explorer/main/scripts/migrate-to-podman.sh | bash
```

The script copies data from `./data`, `./chroma`, and the `./postgres` data
directories into the new Podman named volumes and sets the correct ownership and
permissions.  It creates a timestamped backup of the existing data before
migrating.

#### Run repository helper scripts

Production images do not include the `scripts/` directory. To run a helper
script that is not baked into the image, stream it from the repository ref that
matches the running image and execute it with the container's Python:

```bash
podman exec -i abstracts-explorer sh -c '
  curl -fsSL https://raw.githubusercontent.com/thawn/abstracts-explorer/<tag-or-branch>/scripts/<script>.py \
  | python - --help
'
```

Pin `<tag-or-branch>` to the same release or branch as the running image; the
script must exist at that ref. Arguments after `-` are passed to the script. The
command uses the container's existing configuration (`POSTGRES_*` variables and
the `ABSTRACTS_DB_PASSWORD` secret), so no `PAPER_DB` override is needed.

For example, to backfill `generated_keywords` for existing papers:

```bash
# Preview the changes (the script still adds the generated_keywords column
# when missing, even in dry-run mode)
podman exec -i abstracts-explorer sh -c '
  curl -fsSL https://raw.githubusercontent.com/thawn/abstracts-explorer/<tag-or-branch>/scripts/backfill_generated_keywords.py \
  | python - --dry-run
'

# Backfill all scopes, or limit to one conference/year
podman exec -i abstracts-explorer sh -c '
  curl -fsSL https://raw.githubusercontent.com/thawn/abstracts-explorer/<tag-or-branch>/scripts/backfill_generated_keywords.py \
  | python -
'
podman exec -i abstracts-explorer sh -c '
  curl -fsSL https://raw.githubusercontent.com/thawn/abstracts-explorer/<tag-or-branch>/scripts/backfill_generated_keywords.py \
  | python - --conference NeurIPS --year 2025
'
```

The backfill adds the `generated_keywords` column when missing and is safe to
re-run.

#### Create PostgreSQL search indexes

Search performance on PostgreSQL can be improved with trigram indexes for
`ILIKE` searches and composite indexes for conference/year/session lookups.
Missing indexes are created automatically after `download` and `registry pull`.
The migration script below remains available for explicit runs, dry runs, and
rollbacks.

Run the script with the [helper-script recipe](#run-repository-helper-scripts),
passing `--dry-run` to preview, no argument to apply, or `--drop` to roll back:

```bash
podman exec -i abstracts-explorer sh -c '
  curl -fsSL https://raw.githubusercontent.com/thawn/abstracts-explorer/<tag-or-branch>/scripts/migrate_pg_search_indexes.py \
  | python - --dry-run
'
```

The migration requires the `pg_trgm` extension;
the container's PostgreSQL user normally has permission to create it. If it does
not, ask a database administrator to run `CREATE EXTENSION pg_trgm;` and rerun the
script with `--skip-extension`.

`CREATE INDEX CONCURRENTLY` avoids blocking writes but can take several minutes
on large databases and temporarily increases disk usage. The script runs
`ANALYZE papers` after creating the indexes.

#### Schema migrations

The application applies pending schema migrations at startup (`AUTO_MIGRATE=true`,
the default). Migrations are serialized with a PostgreSQL advisory lock so a
single container can start safely. Set `AUTO_MIGRATE=false` to only verify the
revision; the container then refuses to start when the database is behind.

Inspect the schema from inside the container:

```bash
podman exec abstracts-explorer abstracts-explorer db status
```

Apply pending migrations manually (for example before switching images):

```bash
podman exec abstracts-explorer abstracts-explorer db migrate
```

A fresh database is created from the models and stamped at the head revision.
Existing databases from before Alembic was introduced are stamped at head on
first start, so bring a lagging database up to the baseline schema first (for
example with the helper script above).

Downgrades are destructive and may drop columns or tables. The OCI registry is
the recovery path: push before a risky change, and pull to restore afterwards.

```bash
podman exec abstracts-explorer abstracts-explorer db downgrade base --yes
podman exec abstracts-explorer abstracts-explorer registry pull --conference neurips --year 2025
```

#### Startup and health checks

The application applies migrations and warms up the database and ChromaDB
before it starts listening, so startup can take several minutes on a large
deployment. The container health checks are sized for this:

- The `abstracts-explorer` unit uses `Notify=healthy`, so systemd only marks the
  service started once the container is healthy. The nginx and Caddy units
  depend on that, so they do not route traffic before the app is ready.
- The optional Ollaya container uses a model-aware readiness probe
  (`POST /v1/systemone`) instead of the image's liveness-only `GET /` check.
  `abstracts-ollaya-ready.service` waits for it (bounded to 120 seconds) before
  `abstracts-explorer` starts. The gate exits successfully even on timeout, so
  a missing or stopped guard cannot block the application.
- Startup health checks use an infinite retry count (`HealthStartupRetries=0`)
  and `TimeoutStartSec=0`. Podman never restarts the container and systemd never
  kills the unit while a migration is still running. The startup grace period is
  300 seconds; Compose and the image use the same budget.
- `/health` only runs a cheap `SELECT 1` on a direct connection. It never
  applies or joins a schema migration, so probing an unhealthy or migrating
  database cannot interfere with Alembic.

To shorten startup, set `WARMUP_EMBEDDINGS=0` (skips loading the ChromaDB HNSW
index) or `AUTO_MIGRATE=false` (verify the schema instead of upgrading it). See
[Configuration](configuration.md#embedding-database) for details.

## Available Images

Pre-built container images are available from:

- **GitHub Container Registry**: `ghcr.io/thawn/abstracts-explorer:latest`
- **Docker Hub** (releases only): `thawn/abstracts-explorer:latest`

Available tags (following container best practices):

- `latest` - Latest stable release only (never points to branch builds)
- `develop` - Latest development branch build
- `v*.*.*` - Specific version releases (e.g., `v0.1.0`)
- `v*.*` - Major.minor version (e.g., `v0.1`)
- `v*` - Major version (e.g., `v0`)
- `sha-*` - Specific commit SHA for traceability (e.g., `sha-5f8567d`)
- `pr-*` - Pull request builds for testing (e.g., `pr-40`)
- `<tag>-profiling` - Profiling variant of any pushed tag (e.g., `develop-profiling`, `1.0.0-profiling`)

### Profiling image

`Dockerfile.profiling` builds a non-production image with `py-spy`,
`pyinstrument`, and the `scripts/` directory. Production images stay unchanged.

It is a thin layer on top of the production image, selected with the
`BASE_IMAGE` build argument. Build the production image first, then the
profiling image from its local tag:

```bash
podman build -t localhost/abstracts-explorer:develop .
podman build \
  --build-arg BASE_IMAGE=localhost/abstracts-explorer:develop \
  -f Dockerfile.profiling -t localhost/abstracts-explorer:profiling .
```

CI publishes a `<tag>-profiling` image (e.g. `develop-profiling`,
`sha-5f8567d-profiling`) layered on the exact image built in the same run,
referenced by its manifest digest. Pull e.g.
`ghcr.io/thawn/abstracts-explorer:develop-profiling`.

Use it for request/SQL/CPU profiling only.  Web request profiling is enabled
with `WEB_PROFILE=1`; see `PLAN.md` for the full local and staging workflow.

### Cleaning up obsolete deployment images

Registry storage accumulates old `sha-*` and closed `pr-*` images. Clean them
with [`scripts/prune_deployment_images.py`](https://github.com/thawn/abstracts-explorer/blob/main/scripts/prune_deployment_images.py):

```bash
# Read-only plan, written to prune-plan.json
uv run python scripts/prune_deployment_images.py --dry-run

# Delete the planned versions
uv run python scripts/prune_deployment_images.py --yes

# Quiet run (no tqdm progress bars)
uv run python scripts/prune_deployment_images.py --dry-run --no-progress
```

Progress is shown with `tqdm`; the full plan and result are written as JSON to
`prune-plan.json` (override with `--output`). The broken-tag scan runs in
parallel (`--max-workers`, default 16).

Set `GH_TOKEN`/`GITHUB_TOKEN` or pass `--token`. A classic PAT needs
`read:packages` and `delete:packages`; a fine-grained token needs Packages
read/write and Pull requests read.

Do **not** delete untagged versions directly. Every tagged multi-arch image
references platform child manifests that have no tags, so an "untagged"
cleanup would break the tagged images. The script therefore:

- never deletes untagged versions;
- keeps `latest`, `main`, `develop`, semver releases, and their `-profiling`
  variants;
- keeps images for currently open pull requests;
- deletes only tagged versions whose tags are all disposable (`sha-*`,
  legacy `sha256-*`, closed `pr-*`);
- defers recent sha-only versions, skips digests referenced by kept indexes,
  and re-verifies tags immediately before deletion.

Deletions are capped per run (`--max-deletions`, default 500). Transient API
errors (`500/502/503/504`) are retried with backoff; if a delete still fails,
the run stops cleanly and `prune-plan.json` records `deleted`, `missing`,
`remaining`, and `failed_version_id`. Rerun to continue. Use `--report-broken`
to list tagged indexes whose children are already missing.

CI runs `.github/workflows/cleanup-images.yml`: a manual dispatch workflow
with a `dry_run` input that defaults to `true`, plus automatic runs when a
same-repository PR is closed. Manual and automatic
runs upload the plan as an artifact; manual runs delete only when
`dry_run=false`. Automatic runs pass `--yes` and check out the base/default
branch, never pull-request code. Fork PR closes are skipped because their
`pull_request` token is read-only; a later same-repository or manual run
catches anything they produced. Keep `max_deletions` modest (default 500) to
avoid the `GITHUB_TOKEN` hourly rate limit and rerun to continue. Protected
tags are never touched.

Broken old releases are repaired with the manual
`.github/workflows/repair-release.yml` workflow, which rebuilds a specific git
tag and publishes explicit tags only (it never moves `latest` or the major
alias). It defaults to a build-only dry run.

## Security hardening

Both nginx and caddy configurations include the following security hardening out of the box:

| Setting                             | Value / Behaviour                                                                       |
| ----------------------------------- | --------------------------------------------------------------------------------------- |
| **TLS protocol**                    | TLS 1.3 only (TLS 1.2 disabled; see comments in config to re-enable for legacy clients) |
| **TLS 1.2 ciphers** (if re-enabled) | ECDHE + AES-GCM + ChaCha20-Poly1305 only; weak/export ciphers excluded                  |
| **SSL session tickets**             | Disabled (`ssl_session_tickets off`) to preserve forward secrecy                        |
| **SSL session cache**               | Shared 10 MB cache, 1 day timeout                                                       |
| **OCSP stapling**                   | Enabled — reduces handshake latency and supports revocation checking                    |
| **Server version**                  | Hidden (`server_tokens off`)                                                            |
| **HSTS**                            | `max-age=63072000; includeSubDomains` (2 years)                                         |
| **X-Content-Type-Options**          | `nosniff`                                                                               |
| **X-Frame-Options**                 | `SAMEORIGIN`                                                                            |
| **Referrer-Policy**                 | `strict-origin-when-cross-origin`                                                       |
| **X-XSS-Protection**                | `1; mode=block`                                                                         |
| **X-Powered-By**                    | Stripped from upstream responses                                                        |

> **OCSP stapling note (Option 1 — existing cert):** OCSP stapling requires a certificate
> issued by a public CA and the full certificate chain in `cert.pem`.  If you are using a
> self-signed certificate, remove the `ssl_stapling`, `ssl_stapling_verify`,
> `ssl_trusted_certificate`, `resolver`, and `resolver_timeout` lines from
> `nginx/nginx.conf`.

## Testing Pull Requests

To test changes from a pull request before they're merged:

1. **Find the PR number** (e.g., PR #40)
2. **Update ~/.config/containers/systemd/abstracts-explorer.service** to use the PR image:

   ```ini
   [Service]
   # Change this line to test the PR image
   Image=ghcr.io/thawn/abstracts-explorer:pr-40
                                          ^^^^^
   ```

## Data Persistence

All data is stored in named volumes:

- `abstracts-data` - Application data directory
- `abstracts-chromadb-data` - ChromaDB vector embeddings
- `abstracts-postgres-data` - PostgreSQL database

### JSONL monitoring and feedback exports

The daily `abstracts-data-export.timer` writes raw JSONL backups to the
persistent data volume:

```text
/app/data/exports/monitoring.jsonl
/app/data/exports/feedback.jsonl
/app/data/exports/monitoring.meta.json
/app/data/exports/feedback.meta.json
```

Run them on demand with `abstracts-explorer monitoring export` and
`abstracts-explorer feedback export` inside the container, and restore with the
matching `import` commands (duplicates are skipped). Laya fine-tuning exports
are manual only; see `monitoring export-training` and `feedback export-training`.

Check the timer with:

```bash
systemctl --user status abstracts-data-export.timer
```

### Backup

```bash
# Stop services to ensure data consistency
systemctl --user stop abstracts-explorer abstracts-postgres abstracts-chromadb

# Backup PostgreSQL database
podman exec abstracts-postgres pg_dump -U abstracts abstracts > backup.sql

# Backup ChromaDB data
cp -a ~/local/share/containers/storage/volumes/abstracts-chromadb-data/_data/chroma ./chroma-backup

# Restart services
systemctl --user start abstracts-postgres abstracts-chromadb abstracts-ollaya abstracts-explorer
```

### Restore

```bash
# Stop services before restoring
systemctl --user stop abstracts-explorer abstracts-postgres abstracts-chromadb

# Restore PostgreSQL database
cat backup.sql | podman-compose exec -T abstracts-postgres psql -U abstracts

# Restore ChromaDB data
cp -a ./chroma-backup/* ~/local/share/containers/storage/volumes/abstracts-chromadb-data/_data/chroma/

# Restart services
systemctl --user start abstracts-postgres abstracts-chromadb abstracts-ollaya abstracts-explorer
```

## Traditional Docker Compose Setup (deprecated)

This setup uses a single `docker-compose.yml` file to run all services.  It is provided mainly as a reference and for users who prefer the Docker Compose workflow, but the Podman quadlet setup is recommended for better integration with systemd and improved security.

### 1. Create .env File

First create a `.env` file with your [blablador token](https://sdlaml.pages.jsc.fz-juelich.de/ai/guides/blablador_api_access/):

```bash
LLM_BACKEND_AUTH_TOKEN=your_blablador_token_here
```

### 2. Download the compose file

```bash
curl -L https://github.com/thawn/abstracts-explorer/raw/main/docker-compose.yml -o docker-compose.yml
mkdir -p scripts
curl -L https://github.com/thawn/abstracts-explorer/raw/main/scripts/ollaya-guard-healthcheck.sh \
  -o scripts/ollaya-guard-healthcheck.sh
chmod +x scripts/ollaya-guard-healthcheck.sh
```

> **HTTPS certificates required** — the default `docker-compose.yml` uses nginx with
> your own certificate files.  See [HTTPS / SSL Setup](#https--ssl-setup) below for
> how to place your certificate (Option 1) or use Let's Encrypt (Option 2).

### 3. Start Services

The Ollaya healthcheck posts to `/v1/systemone`, so the application waits until
the guard model can answer. Pull the model before starting the full stack:

```bash
# Podman
podman-compose up -d ollaya
podman-compose exec ollaya ollaya pull laya:multilingual
podman-compose restart ollaya
podman-compose up -d
```

### HTTPS / SSL Setup

Both Docker Compose files include an **nginx reverse proxy** that handles SSL termination.
Waitress (the application server) continues to serve plain HTTP on port 5000 inside the
container network while nginx exposes the service securely on port 443.

Choose the approach that matches your situation:

| Approach                 | Compose file                     | When to use                                                                          |
| ------------------------ | -------------------------------- | ------------------------------------------------------------------------------------ |
| **Let's Encrypt**        | `docker-compose.letsencrypt.yml` | You need a free, automatically renewed certificate for a public domain               |
| **Existing certificate** | `docker-compose.yml`             | You already have a valid certificate (e.g. from your institution or a wildcard cert) |

Fo the detailed setup instructions, refer to popular guides on setting up nginx with Let's Encrypt or your existing certificate.  The nginx configuration files in the `nginx/` directory are pre-configured for secure TLS settings and can be used as a reference for your own setup.

## Further Reading

- [Podman Documentation](https://docs.podman.io/)
- [Main README](https://github.com/thawn/abstracts-explorer/blob/main/README.md)
- [Configuration Guide](configuration.md)

## Support

- 🐛 [Report issues](https://github.com/thawn/abstracts-explorer/issues)
- 💬 [Discussions](https://github.com/thawn/abstracts-explorer/discussions)

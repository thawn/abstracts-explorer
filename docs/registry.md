# Registry: Sharing Data via OCI Container Registries

The `registry` command group lets you exchange pre-built paper databases, embeddings, and clustering caches between different instances of Abstracts Explorer via any OCI-compatible container registry (e.g. GitHub Container Registry — `ghcr.io`).

This eliminates the need to re-download paper data, regenerate embeddings, and re-cluster papers on every new instance.

## Overview

Data is packaged and pushed as [OCI artifacts](https://github.com/opencontainers/image-spec) using the [ORAS](https://oras.land/) protocol. Each artifact tag identifies a conference, year, and embedding model, for example:

```text
ghcr.io/thawn/abstracts-data:neurips-2024_text-embedding-qwen3-embedding-4b
```

Each uploaded artifact contains:

- **Paper database** (`papers-YYYY.db`) — all papers, clustering cache, hierarchical labels, and embedding metadata for the given conference and year
- **Embeddings** (`embeddings-YYYY.json`) — v1 artifact with paper IDs, content hashes, and vectors

Old embedding artifacts without a `format_version` field are no longer supported; re-export them after running `uv run python scripts/migrate_embeddings_compaction.py`.

Data for all years of a conference is bundled into a single tag (e.g. `neurips_model-name`) where each year is stored as its own pair of layers. The OCI registry deduplicates blobs by content hash, so no data is stored twice even when individual year tags and the all-years tag both exist.

## Authentication

Downloading from a public registry requires **no authentication**. You can run `registry pull` and `registry list` without a token.

Uploading and deleting data requires a GitHub Personal Access Token (PAT) with the `write:packages` scope.

You can provide the token in three ways:

### 1. `.env` file (recommended)

```bash
GITHUB_TOKEN=ghp_xxxxxxxxxxxxxxxxxxxx
REGISTRY_REPOSITORY=ghcr.io/thawn/abstracts-data
```

### 2. Environment variable

```bash
export GITHUB_TOKEN=ghp_xxxxxxxxxxxxxxxxxxxx
```

### 3. CLI flag

```bash
abstracts-explorer registry push --token $GITHUB_TOKEN -r ghcr.io/thawn/abstracts-data ...
```

## Commands

### `registry push`

Upload paper database and embeddings for a conference/year to the registry.

**Usage:**

```bash
abstracts-explorer registry push [OPTIONS]
```

**Options:**

| Option | Description |
| -------- | ------------- |
| `-r, --repository TEXT` | OCI repository (e.g. `ghcr.io/thawn/abstracts-data`). Falls back to `REGISTRY_REPOSITORY` env var. |
| `--token TEXT` | Registry authentication token. Falls back to `GITHUB_TOKEN` env var. |
| `-c, --conference TEXT` | Conference name to upload (e.g. `neurips`). Use `all` to upload every conference. Case-insensitive. |
| `--year INTEGER` | Year to upload. When omitted, all available years are uploaded. |

**Upload validation:**

- Raises an error if no papers exist for the specified conference/year
- Raises an error if no embeddings exist for the specified conference/year
- Raises an error if no embedding model is recorded in the local database (run `embeddings create` first)

**Examples:**

```bash
# Upload NeurIPS 2024 (tag derived automatically from embedding model)
abstracts-explorer registry push \
  -r ghcr.io/thawn/abstracts-data \
  --token $GITHUB_TOKEN \
  --conference neurips \
  --year 2024

# Upload all available NeurIPS years (pushes individual year tags then an all-years tag)
abstracts-explorer registry push \
  -r ghcr.io/thawn/abstracts-data \
  --token $GITHUB_TOKEN \
  --conference neurips

# Upload all conferences
abstracts-explorer registry push \
  -r ghcr.io/thawn/abstracts-data \
  --token $GITHUB_TOKEN \
  --conference all
```

### `registry pull`

Download paper database and embeddings for a conference/year from the registry.

**Usage:**

```bash
abstracts-explorer registry pull [OPTIONS]
```

**Options:**

| Option | Description |
| -------- | ------------- |
| `-r, --repository TEXT` | OCI repository. Falls back to `REGISTRY_REPOSITORY` env var. |
| `--token TEXT` | Registry authentication token. Falls back to `GITHUB_TOKEN` env var. |
| `-c, --conference TEXT` | Conference name to download (e.g. `neurips`). Use `all` to download every available conference. Case-insensitive. |
| `--year INTEGER` | Year to download. When omitted, all available years are downloaded. |
| `--embedding-model TEXT` | Embedding model name, used to derive the correct tag when no local data exists. Falls back to local DB metadata or `EMBEDDING_MODEL` env var. |
| `--yes, -y` | Skip confirmation prompts (for CI/non-interactive use). |

**Download behavior:**

- Existing local data for the specified conference/year is **replaced** (no merge)
- The replace confirmation prompt is shown **only when matching local data already exists**; a fresh download proceeds without prompting
- Both paper database and embeddings are always downloaded together to ensure consistency
- If the downloaded data was created with a different embedding model than the local database, the download is rejected to prevent data corruption

**Embedding model mismatch recovery:**

If your local database uses a different embedding model from the one stored in the registry artifact, but the **configured `EMBEDDING_MODEL`** matches the remote model, the CLI offers to:

1. Clear all local embeddings, clustering cache, and embedding metadata
2. Retry the download with the new model

```text
⚠️  Embedding model mismatch detected:
  Local database:  'model-a'
  Downloaded data: 'model-b'

The configured model ('model-b') matches the downloaded data.
To proceed, all local embeddings, clustering cache, and embedding metadata
must be cleared so the new model's data can be imported.
⚠️  This will delete ALL local embeddings and clustering cache!
Clear all local embedding data and retry download? [y/N]:
```

With `--yes`, this clear-and-retry happens automatically without prompting.

**Examples:**

```bash
# Download NeurIPS 2024
abstracts-explorer registry pull \
  -r ghcr.io/thawn/abstracts-data \
  --token $GITHUB_TOKEN \
  --conference neurips \
  --year 2024

# Download when no local data exists (specify embedding model explicitly)
abstracts-explorer registry pull \
  -r ghcr.io/thawn/abstracts-data \
  --token $GITHUB_TOKEN \
  --conference neurips \
  --year 2024 \
  --embedding-model text-embedding-qwen3-embedding-4b

# Download all available conferences (non-interactive, for CI)
abstracts-explorer registry pull \
  -r ghcr.io/thawn/abstracts-data \
  --token $GITHUB_TOKEN \
  --conference all
```

### `registry list`

List available tags in the registry, or inspect a specific tag's metadata.

**Usage:**

```bash
abstracts-explorer registry list [OPTIONS]
```

**Options:**

| Option | Description |
| -------- | ------------- |
| `-r, --repository TEXT` | OCI repository. Falls back to `REGISTRY_REPOSITORY` env var. |
| `--token TEXT` | Registry authentication token. Falls back to `GITHUB_TOKEN` env var. |
| `--tag TEXT` | Inspect a specific tag and display its metadata (conference, year, embedding model, etc.). |

**Examples:**

```bash
# List all available tags
abstracts-explorer registry list -r ghcr.io/thawn/abstracts-data

# Inspect a specific tag
abstracts-explorer registry list \
  -r ghcr.io/thawn/abstracts-data \
  --tag neurips-2024_text-embedding-qwen3-embedding-4b
```

## Tag Format

Tags are automatically derived from the conference, year, and embedding model:

| Data scope | Tag format | Example |
| ----------- | ----------- | --------- |
| Single year | `{conference}-{year}_{model}` | `neurips-2024_text-embedding-qwen3-embedding-4b` |
| All years | `{conference}_{model}` | `neurips_text-embedding-qwen3-embedding-4b` |

The embedding model name is sanitized for OCI tag compatibility (lowercased, special characters replaced with hyphens, consecutive hyphens collapsed).

## Typical Workflow

### Uploading data from one instance

```bash
# 1. Download papers
abstracts-explorer data download --conference neurips --year 2025

# 2. Generate embeddings
abstracts-explorer embeddings create

# 3. (Optional) cluster embeddings to pre-populate the cache
abstracts-explorer clustering run

# 4. Upload to registry
abstracts-explorer registry push \
  -r ghcr.io/thawn/abstracts-data \
  --token $GITHUB_TOKEN \
  --conference neurips \
  --year 2025
```

### Downloading data on another instance

```bash
# Download and import NeurIPS 2025 (no download/embedding generation needed!)
abstracts-explorer registry pull \
  -r ghcr.io/thawn/abstracts-data \
  --token $GITHUB_TOKEN \
  --conference neurips \
  --year 2025
```

## Data Integrity

The registry feature is designed for safe, conflict-free imports:

- **No merges**: Downloads always replace existing data for the specified conference+year. This prevents ID conflicts between instances.
- **Atomic import**: If either the paper DB or embedding import fails, any partial changes are rolled back.
- **Pre-validation**: Both the paper DB and embeddings files must be present before any import begins.
- **Embedding model consistency**: The local database rejects imported data created with a different embedding model, preventing silent data corruption.
- **Scoped cache invalidation**: Only clustering cache entries for the imported conference+year are replaced; other conferences and years are unaffected.

## Automated Data Refresh

The `Refresh Registry Data` GitHub Actions workflow
(`.github/workflows/refresh-data.yml`) keeps the published artifacts up to date.

It runs monthly and can also be started manually from the Actions tab. Each run:

1. Determines which supported conferences are **new** or are missing data for
   the target year (no registry tag for the configured embedding model, or the
   target year absent from the conference summary).
2. Restores the latest existing artifact for that conference.
3. Runs `abstracts-explorer pipeline run` for the target year.
4. Uploads only the missing year data, then rebuilds the conference summary
   from existing per-year artifacts. Earlier years are reused by digest and are
   **not re-uploaded**.

The workflow checks out the released `main` branch (override with the
`REFRESH_REF` repository variable) so version tags use a stable, released
version instead of a per-commit dev version from `develop`.

The target year defaults to the current UTC year. Manual runs accept optional
`year` and `conference` filters, plus `only_new`, `force`, and `upload` toggles.

`only_new` defaults to `true`, so both scheduled and manual runs only process
data that is not yet in the registry: entirely new conferences and conferences
missing the target year. Existing conferences that already contain the target
year are skipped entirely. Set `only_new=false` on a manual run to fully
refresh existing conferences.

`force` defaults to `false`. When enabled, the target year is re-downloaded,
re-embedded, and re-clustered instead of reusing cached data.

Conferences are processed **sequentially**, one at a time. Each job has its own
`REQUESTS_PER_MINUTE` limiter, so running conferences in parallel would
multiply the effective request rate against the shared LLM backend.

The matrix is filtered during preparation to only the conferences that need
work, so no-op conferences do not start a job at all. When nothing needs
updating, the `refresh` job is skipped entirely (the matrix still contains one
inert entry because GitHub rejects an empty dynamic matrix).

### Adding a year without re-uploading earlier years

When a new year is added to an existing conference, the workflow runs
`registry push --conference X --year Y` to upload only that year, then
`registry update-conference-image --conference X` to rebuild the conference-level tag.
The summary manifest reuses the existing per-year layer descriptors, so data
for earlier years is not uploaded again.

If only the abstracts-explorer version changed (not the data), re-tag the
existing artifacts without exporting or uploading data:

```bash
# Re-tag the latest artifact for every tag base to the installed version
abstracts-explorer registry push --only-tags

# Restrict to one conference (and optionally one year)
abstracts-explorer registry push --conference neurips --only-tags
abstracts-explorer registry push --conference neurips --year 2024 --only-tags
```

For each tag base (for example `neurips-2024_model` or `neurips_model`), the
highest existing version is selected and a new tag with the installed version
is created. Only the manifest is re-pushed; existing data layers and the config
blob are reused. Tags that already exist for the installed version are skipped.
Use `--dry-run` to preview and `--force` to overwrite existing installed-version
tags.

After the refresh, a cleanup job removes orphaned untagged registry versions
(this step runs in dry-run mode first; see `registry delete --untagged`).

Plugins that require a manually supplied input file, such as CHI, are skipped
because they cannot run unattended.

The workflow authenticates to the registry with the built-in `GITHUB_TOKEN`,
which must have `packages: write` permission. Model and backend settings are
set explicitly in the workflow environment (defaults match `.env.tests`).
Optional repository variables:

| Variable | Default | Purpose |
| ---------- | --------- | --------- |
| `REGISTRY_REPOSITORY` | `ghcr.io/thawn/abstracts-data` | Target OCI repository |
| `REFRESH_REF` | `main` | Git ref checked out for the refresh jobs (stable version source) |
| `LLM_BACKEND_URL` | `https://api.helmholtz-blablador.fz-juelich.de` | Embedding/clustering backend |
| `EMBEDDING_MODEL` | `alias-qwen3-8b-embeddings` | Embedding model and registry tag component |
| `CHAT_MODEL` | `deepseek-v4.1-flash-at-hzdr` | Chat model |
| `CLUSTER_LABEL_MODEL` | `alias-fast` | Cluster-label model |
| `REQUESTS_PER_MINUTE` | `60` | Embedding API rate limit |
| `LLM_CONNECT_TIMEOUT` | `30` | TCP/TLS connect timeout in seconds for backend requests |
| `LLM_REQUEST_TIMEOUT` | `120` | Per-request timeout in seconds for backend requests |

The Blablador token is read from the `BLABLADOR_TOKEN` repository secret and
exposed to the pipeline as `LLM_BACKEND_AUTH_TOKEN`. The workflow fails fast if
the secret is empty and logs a non-fatal connectivity probe before running the
pipeline so token and network problems are distinguishable in the job output.

## Docker / Container Usage

When running Abstracts Explorer in Docker, you can pre-populate the databases by running a one-off download command inside the container.

See [Docker Setup](docker.md#get-pre-generated-data-from-the-registry) for details.

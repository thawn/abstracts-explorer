# Docker Container Workflow

This workflow automatically builds and publishes Docker container images for Abstracts Explorer.

## Triggers

The workflow runs on:
- **Push to main/develop branches** - Builds and pushes to GitHub Container Registry
- **Pull requests** - Builds only (no push) for validation
- **Git tags** (v*.*.*, including prereleases like `v1.0.0-RC1`) - Builds and pushes to both GitHub Container Registry and Docker Hub
- **Manual trigger** - Via workflow_dispatch

## Published Images

### GitHub Container Registry (GHCR)
- **Registry**: `ghcr.io`
- **Image**: `ghcr.io/thawn/abstracts-explorer`
- **Authentication**: Automatic via GitHub token
- **Availability**: All builds (branches, PRs, releases)

### Docker Hub
- **Registry**: `docker.io`
- **Image**: `thawn/abstracts-explorer`
- **Authentication**: Requires secrets (see below)
- **Availability**: Release tags only (v*.*.*)

## Image Tags

The workflow creates the following tags following best practices:

| Tag Pattern | When Created | Example | Notes |
|-------------|--------------|---------|-------|
| `latest` | Stable release tags only | `latest` | Always points to latest stable release; never updated by prereleases |
| `main` | Main branch | `main` | Latest main branch build |
| `develop` | Develop branch | `develop` | Latest develop branch build |
| `X.Y.Z` | Stable release tags | `1.0.0` | Full semver version |
| `X.Y` | Stable release tags | `1.0` | Major.minor version |
| `X` | Stable release tags | `1` | Major version |
| `X.Y.Z-<pre>` | Prerelease tags | `1.0.0-RC1` | Full version only; does not update `latest`/major/minor |
| `sha-*` | All builds | `sha-5f8567d` | Git commit SHA (short) |
| `pr-*` | Pull requests | `pr-123` | Pull request number |
| `<tag>-profiling` | Whenever the image is pushed | `develop-profiling`, `sha-5f8567d-profiling` | Thin profiling layer (py-spy, pyinstrument) on the same-run image |

### Profiling image

For every build that pushes the production image, the workflow also builds and
pushes a `<tag>-profiling` variant (e.g. `develop-profiling`,
`sha-5f8567d-profiling`, `1.0.0-profiling`, `latest-profiling`). It is a thin
layer over the image built in the same run, referenced by its manifest digest,
so it always matches that exact build. `Dockerfile.profiling` only adds
`py-spy`, `pyinstrument`, and the `scripts/` directory; production images are
unchanged. The profiling variant is currently built for **linux/amd64 only**,
so its `<tag>-profiling` images cannot be pulled on Apple Silicon/arm64 hosts.
Fork pull requests skip the profiling build because their production image is
not pushed.

### Tagging Best Practices

This workflow follows container image tagging best practices:

1. **`latest` tag** - Points ONLY to the latest *stable* release, never to branch builds or prereleases (`v1.0.0-RC1`, `v1.0.0-beta.1`)
2. **Git tags** - Each git tag (`v*.*.*`) creates corresponding container tags; prerelease tags produce only their full version tag
3. **Git commit SHA** - Every container has a `sha-*` tag for traceability to source code
4. **Branch tags** - Development branches have their own tags for testing

## Cleanup Policy

Obsolete deployment images are cleaned up by the standalone
[`scripts/prune_deployment_images.py`](../../scripts/prune_deployment_images.py)
tool. Do **not** use `actions/delete-package-versions` (or any other
"delete-untagged" cleanup): every tagged multi-arch image references platform
child manifests that have no tags of their own, so deleting untagged versions
breaks the tagged images.

The script instead deletes only *tagged* versions whose tags are all
disposable:

1. **Protected tags**: never deleted — `latest`, `main`, `develop`, semver
   releases (`X`, `X.Y`, `X.Y.Z`, `X.Y.Z-RC*`), and their `-profiling` variants.
2. **Open pull requests**: images for currently open PRs are kept.
3. **Disposable tags**: `sha-*`, legacy `sha256-*`, and `pr-*` images for
   closed pull requests (including their `-profiling` variants).
4. **Safety guards**: a version is deleted only when *every* tag on it is
   disposable; recent sha-only versions are deferred; digests still referenced
   as children of a kept index are skipped; and tags are re-verified
   immediately before deletion.

### Rollout

1. **Phase 1**: dry-run validation. `.github/workflows/cleanup-images.yml` is
   manual (`workflow_dispatch`), uploads the plan as an artifact, and defaults
   to `dry_run=true`.
2. **Phase 2**: review the dry-run artifact and validate a repair build with
   `.github/workflows/repair-release.yml` (manual, build-only by default).
3. **Phase 3**: live manual runs are enabled. Dispatch the cleanup
   workflow with `dry_run=false` to pass `--yes`; the workflow has
   `packages: write`. Keep `max_deletions` modest (default 500) to avoid the
   `GITHUB_TOKEN` hourly rate limit; rerun to continue if it stops early.
4. **Phase 4 (current)**: the workflow also runs automatically on
   `pull_request_target: closed`. Set the repository variable
   `CLEANUP_IMAGES_ENABLED=true` to enable it; when unset or any other value,
   automatic runs are skipped. Automatic runs pass `--yes` and never check
   out pull-request code. The workflow file must be on the repository's
   default branch for `pull_request_target` to fire.

For long-term reproducibility, use release version tags (`v*.*.*`); `sha-*`
tags are primarily for debugging.

## Required Secrets

### For Docker Hub Publishing

To publish to Docker Hub (for releases), add these repository secrets:

1. **DOCKERHUB_USERNAME**: Your Docker Hub username
2. **DOCKERHUB_TOKEN**: Docker Hub access token

To create a Docker Hub access token:
1. Log in to [Docker Hub](https://hub.docker.com/)
2. Go to Account Settings → Security
3. Click "New Access Token"
4. Name it (e.g., "GitHub Actions")
5. Copy the token and add it to GitHub repository secrets

### GitHub Container Registry

No additional secrets needed - uses automatic `GITHUB_TOKEN`.

## Permissions

The workflow requires these GitHub Actions permissions:
- `contents: read` - Read repository code
- `packages: write` - Push to GitHub Container Registry
- `id-token: write` - Generate attestations

## Multi-architecture Support

Images are built for:
- `linux/amd64` (x86_64)
- `linux/arm64` (ARM64/Apple Silicon)

Each architecture is built on a **native** runner (`ubuntu-latest` for amd64,
`ubuntu-24.04-arm` for arm64) instead of emulating arm64 with QEMU. The per-arch
images are pushed by digest, then a `merge` job stitches them into a single
multi-arch manifest list with all the release/branch/PR tags. Fork pull requests
cannot push images, so they only build a single native `amd64` image for
validation.

## Build Features

- **Multi-stage build** - Optimized image size
- **Native multi-arch builds** - arm64 built on native runners, no QEMU emulation
- **Layer caching** - Per-architecture GitHub Actions cache scopes
- **SBOM generation** - Software Bill of Materials (release tags only)
- **Provenance attestation** - Build provenance for releases (release tags only)
- **Security scanning** - Via GitHub Security tab

## Using Published Images

### Pull and run from GHCR (latest release)
```bash
podman pull ghcr.io/thawn/abstracts-explorer:latest
podman run -p 5000:5000 -v abstracts-data:/app/data ghcr.io/thawn/abstracts-explorer:latest
```

### Pull and run from Docker Hub (releases)
```bash
docker pull thawn/abstracts-explorer:v1.0.0
docker run -p 5000:5000 -v abstracts-data:/app/data thawn/abstracts-explorer:v1.0.0
```

### Pull specific commit (for debugging or testing)
```bash
# Using git SHA tag for precise version control
docker pull ghcr.io/thawn/abstracts-explorer:sha-5f8567d
docker run -p 5000:5000 -v abstracts-data:/app/data ghcr.io/thawn/abstracts-explorer:sha-5f8567d
```

### Use with docker-compose
```yaml
services:
  abstracts-explorer:
    image: ghcr.io/thawn/abstracts-explorer:latest
    # ... rest of configuration
```

## Troubleshooting

### Docker Hub push fails
- Verify DOCKERHUB_USERNAME and DOCKERHUB_TOKEN secrets are set
- Check Docker Hub token has write permissions
- Ensure Docker Hub repository exists or allows auto-creation

### Build fails
- Check Dockerfile syntax
- Verify all COPY sources exist
- Review build logs in GitHub Actions

### Image not found
- Wait for workflow to complete
- Check if workflow succeeded
- Verify you're using the correct registry and image name
- For Docker Hub, ensure it's a release tag (not a branch)

## Manual Workflow Dispatch

To manually trigger the workflow:
1. Go to Actions tab
2. Select "Build and Push Docker Images"
3. Click "Run workflow"
4. Select branch and run

## Further Reading

- [GitHub Container Registry Documentation](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry)
- [Docker Hub Documentation](https://docs.docker.com/docker-hub/)
- [Docker Buildx Documentation](https://docs.docker.com/buildx/working-with-buildx/)

#!/usr/bin/env bash
# Extract nginx TLS material from a PKCS#12 (.p12/.pfx) bundle.
#
# Writes cert.pem (full certificate chain, server certificate first) and
# key.pem (unencrypted private key) into the output directory. Unlike
# `openssl pkcs12 -clcerts`, this keeps the intermediate certificates that
# nginx must serve alongside the leaf certificate. Missing intermediates can be
# supplied with --intermediate or fetched from the leaf's AIA URI.
#
# Usage:
#   scripts/extract-pkcs12-certs.sh bundle.p12 [output_dir] \
#       [--intermediate FILE]... [--fetch-intermediate]
#
# Environment:
#   PKCS12_PASSWORD   Optional import password for the PKCS#12 bundle
#   OUTPUT_DIR        Alternative to the second positional argument
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: extract-pkcs12-certs.sh <bundle.p12|bundle.pfx> [output_dir] [OPTIONS]

Extract cert.pem (full chain) and key.pem (unencrypted private key) from a
PKCS#12 bundle for use with the nginx deployment.

Options:
  --intermediate FILE   Append an intermediate certificate (PEM or DER).
                        May be repeated.
  --fetch-intermediate  Follow the leaf's CA Issuers (AIA) URI and append the
                        missing intermediate certificate(s). Downloaded
                        certificates are validated before use.
  -h, --help            Show this help

Environment variables:
  PKCS12_PASSWORD   Import password for the bundle (prompted when unset)
  OUTPUT_DIR        Alternative to the output_dir argument (default: certs)

Examples:
  ./scripts/extract-pkcs12-certs.sh ~/bundle.p12
  ./scripts/extract-pkcs12-certs.sh ~/bundle.pfx ~/abstracts-explorer/certs
  ./scripts/extract-pkcs12-certs.sh bundle.p12 certs --intermediate intermediate.pem
  ./scripts/extract-pkcs12-certs.sh bundle.p12 certs --fetch-intermediate
  PKCS12_PASSWORD=secret ./scripts/extract-pkcs12-certs.sh bundle.p12
EOF
}

info() { printf '\033[1;34m▸ %s\033[0m\n' "$*"; }
ok()   { printf '\033[1;32m✔ %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m⚠ %s\033[0m\n' "$*" >&2; }
die()  { printf '\033[1;31m✖ %s\033[0m\n' "$*" >&2; exit 1; }

TMP_DIR=$(mktemp -d)
cleanup() { rm -rf "$TMP_DIR"; }
trap cleanup EXIT

INPUT_FILE=""
OUTPUT_DIR_ARG=""
INTERMEDIATE_FILES=()
FETCH_INTERMEDIATE=0
MAX_AIA_DEPTH=5

set_positional() {
    if [ -z "$INPUT_FILE" ]; then
        INPUT_FILE=$1
    elif [ -z "$OUTPUT_DIR_ARG" ]; then
        OUTPUT_DIR_ARG=$1
    else
        die "Unexpected argument: $1"
    fi
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --intermediate)
            [ "$#" -ge 2 ] || die "Missing value for --intermediate"
            INTERMEDIATE_FILES+=("$2")
            shift 2
            ;;
        --intermediate=*)
            INTERMEDIATE_FILES+=("${1#*=}")
            shift
            ;;
        --fetch-intermediate)
            FETCH_INTERMEDIATE=1
            shift
            ;;
        --)
            shift
            while [ "$#" -gt 0 ]; do
                set_positional "$1"
                shift
            done
            break
            ;;
        -*)
            die "Unknown option: $1"
            ;;
        *)
            set_positional "$1"
            shift
            ;;
    esac
done

if [ -z "$INPUT_FILE" ]; then
    usage >&2
    exit 1
fi
OUTPUT_DIR=${OUTPUT_DIR_ARG:-${OUTPUT_DIR:-certs}}

command -v openssl >/dev/null 2>&1 || die "openssl is not installed"
[ -f "$INPUT_FILE" ] || die "Input file not found: $INPUT_FILE"

mkdir -p "$OUTPUT_DIR"
CERT_OUT="$OUTPUT_DIR/cert.pem"
CERT_RAW="$TMP_DIR/extracted-cert.pem"
KEY_OUT="$OUTPUT_DIR/key.pem"

cert_fingerprint() {
    openssl x509 -in "$1" -noout -fingerprint -sha256 | sed 's/^[^=]*=//'
}

cert_subject() {
    openssl x509 -in "$1" -noout -subject -nameopt RFC2253 | sed 's/^subject=//'
}

cert_issuer() {
    openssl x509 -in "$1" -noout -issuer -nameopt RFC2253 | sed 's/^issuer=//'
}

public_key_hash_from_cert() {
    openssl x509 -in "$1" -noout -pubkey \
        | openssl pkey -pubin -outform DER \
        | openssl dgst -sha256 | awk '{print $NF}'
}

public_key_hash_from_key() {
    openssl pkey -in "$1" -pubout -outform DER \
        | openssl dgst -sha256 | awk '{print $NF}'
}

convert_to_pem() {
    local src=$1 dest=$2
    if grep -q -- '-----BEGIN CERTIFICATE-----' "$src"; then
        cp "$src" "$dest"
        return 0
    fi
    openssl x509 -inform DER -in "$src" -out "$dest" >/dev/null 2>&1 \
        && grep -q -- '-----BEGIN CERTIFICATE-----' "$dest"
}

split_pem_certs() {
    local src=$1 dir=$2
    mkdir -p "$dir"
    awk -v dir="$dir" '
        /-----BEGIN CERTIFICATE-----/ {
            n++
            file = sprintf("%s/p12-%d.pem", dir, n)
        }
        n { print > file }
    ' "$src"
}

aia_uri() {
    openssl x509 -in "$1" -noout -text \
        | sed -n 's/^[[:space:]]*CA Issuers - URI://p' \
        | head -n 1 | tr -d '\r'
}

download() {
    local url=$1 dest=$2
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --max-time 30 "$url" -o "$dest"
    elif command -v wget >/dev/null 2>&1; then
        wget -q -T 30 -O "$dest" "$url"
    else
        die "curl or wget is required for --fetch-intermediate"
    fi
}

LEGACY_FLAG=()
if openssl pkcs12 -help 2>&1 | grep -q -- "-legacy"; then
    LEGACY_FLAG=(-legacy)
fi

PASSIN_ARGS=()
if [ -n "${PKCS12_PASSWORD:-}" ]; then
    PASSIN_ARGS=(-passin "pass:$PKCS12_PASSWORD")
fi

info "Extracting certificates and private key from $INPUT_FILE"
openssl pkcs12 "${LEGACY_FLAG[@]}" "${PASSIN_ARGS[@]}" \
    -in "$INPUT_FILE" -nokeys -out "$CERT_RAW"

KEY_ENC_FLAG="-nodes"
if openssl pkcs12 -help 2>&1 | grep -q -- "-noenc"; then
    KEY_ENC_FLAG="-noenc"
fi
openssl pkcs12 "${LEGACY_FLAG[@]}" "${PASSIN_ARGS[@]}" \
    -in "$INPUT_FILE" -nocerts "$KEY_ENC_FLAG" -out "$KEY_OUT"
chmod 600 "$KEY_OUT"

P12_DIR="$TMP_DIR/p12"
split_pem_certs "$CERT_RAW" "$P12_DIR"
P12_CERTS=()
for cert in "$P12_DIR"/*.pem; do
    [ -e "$cert" ] || continue
    P12_CERTS+=("$cert")
done
[ "${#P12_CERTS[@]}" -gt 0 ] || die "No certificates found in $INPUT_FILE"

KEY_HASH=$(public_key_hash_from_key "$KEY_OUT")
LEAF_CERT=""
for cert in "${P12_CERTS[@]}"; do
    if [ "$(public_key_hash_from_cert "$cert")" = "$KEY_HASH" ]; then
        LEAF_CERT=$cert
        break
    fi
done
[ -n "$LEAF_CERT" ] || die "The private key does not match any certificate in $INPUT_FILE"

USED_FPS="$TMP_DIR/used-fingerprints"
: > "$USED_FPS"
mark_used() { cert_fingerprint "$1" >> "$USED_FPS"; }
is_used() { grep -qxF "$(cert_fingerprint "$1")" "$USED_FPS" 2>/dev/null; }

CANDIDATES=()
mark_used "$LEAF_CERT"
for cert in "${P12_CERTS[@]}"; do
    [ "$cert" = "$LEAF_CERT" ] && continue
    is_used "$cert" && continue
    mark_used "$cert"
    CANDIDATES+=("$cert")
done

provided_idx=0
for file in "${INTERMEDIATE_FILES[@]:-}"; do
    [ -n "$file" ] || continue
    [ -f "$file" ] || die "Intermediate file not found: $file"
    provided_idx=$((provided_idx + 1))
    provided_pem="$TMP_DIR/provided-$provided_idx.pem"
    convert_to_pem "$file" "$provided_pem" || die "Not a PEM/DER certificate: $file"
    if is_used "$provided_pem"; then
        warn "Skipping duplicate certificate: $file"
        continue
    fi
    mark_used "$provided_pem"
    CANDIDATES+=("$provided_pem")
done

CHAIN_CERTS=("$LEAF_CERT")

extend_chain() {
    local last issuer subject found cert
    local new_candidates=()
    while :; do
        last=${CHAIN_CERTS[${#CHAIN_CERTS[@]} - 1]}
        issuer=$(cert_issuer "$last")
        subject=$(cert_subject "$last")
        [ "$issuer" = "$subject" ] && break
        found=""
        new_candidates=()
        for cert in "${CANDIDATES[@]:-}"; do
            [ -n "$cert" ] || continue
            if [ -z "$found" ] && [ "$(cert_subject "$cert")" = "$issuer" ]; then
                found=$cert
            else
                new_candidates+=("$cert")
            fi
        done
        [ -n "$found" ] || break
        CHAIN_CERTS+=("$found")
        CANDIDATES=("${new_candidates[@]:-}")
    done
}

extend_chain

if [ "$FETCH_INTERMEDIATE" -eq 1 ]; then
    depth=0
    while [ "$depth" -lt "$MAX_AIA_DEPTH" ]; do
        last=${CHAIN_CERTS[${#CHAIN_CERTS[@]} - 1]}
        [ "$(cert_issuer "$last")" = "$(cert_subject "$last")" ] && break
        uri=$(aia_uri "$last")
        if [ -z "$uri" ]; then
            warn "No CA Issuers (AIA) URI found for $(cert_subject "$last")"
            break
        fi
        case "$uri" in
            http://*) warn "AIA URI uses plain HTTP; validating the fetched certificate" ;;
        esac
        depth=$((depth + 1))
        raw="$TMP_DIR/aia-$depth.bin"
        fetched_pem="$TMP_DIR/aia-$depth.pem"
        info "Fetching intermediate from $uri"
        if ! download "$uri" "$raw"; then
            warn "Failed to download $uri"
            break
        fi
        if ! convert_to_pem "$raw" "$fetched_pem"; then
            warn "Downloaded file is not a certificate: $uri"
            break
        fi
        if is_used "$fetched_pem"; then
            warn "Fetched certificate is already in the chain"
            break
        fi
        if [ "$(cert_subject "$fetched_pem")" = "$(cert_issuer "$fetched_pem")" ]; then
            info "Reached self-signed root certificate; not appending it"
            break
        fi
        mark_used "$fetched_pem"
        CANDIDATES+=("$fetched_pem")
        extend_chain
    done
fi

verify_links() {
    local i next
    for ((i = 0; i < ${#CHAIN_CERTS[@]} - 1; i++)); do
        next=${CHAIN_CERTS[$((i + 1))]}
        if ! openssl verify -partial_chain -CAfile "$next" "${CHAIN_CERTS[$i]}" >/dev/null 2>&1; then
            return 1
        fi
    done
    return 0
}

verify_links || die "Certificate chain validation failed; cert.pem was not modified"

FULLCHAIN_TMP="$TMP_DIR/fullchain.pem"
: > "$FULLCHAIN_TMP"
for cert in "${CHAIN_CERTS[@]}"; do
    cat "$cert" >> "$FULLCHAIN_TMP"
done
CERT_COUNT=$(grep -c 'BEGIN CERTIFICATE' "$FULLCHAIN_TMP" || true)
CERT_COUNT=${CERT_COUNT:-0}
[ "$CERT_COUNT" -eq "${#CHAIN_CERTS[@]}" ] \
    || die "Produced $CERT_COUNT PEM certificate(s) for ${#CHAIN_CERTS[@]} chain entries; cert.pem was not modified"
mv "$FULLCHAIN_TMP" "$CERT_OUT"

ok "Wrote $CERT_COUNT certificate(s) to $CERT_OUT"
ok "Wrote private key to $KEY_OUT (mode 600)"

if [ "$CERT_COUNT" -lt 2 ]; then
    warn "cert.pem still contains only the leaf certificate."
    warn "Provide --intermediate FILE or use --fetch-intermediate to complete the chain."
fi

echo ""
openssl crl2pkcs7 -nocrl -certfile "$CERT_OUT" \
    | openssl pkcs7 -print_certs -noout

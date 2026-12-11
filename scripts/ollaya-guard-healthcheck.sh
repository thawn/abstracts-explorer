#!/usr/bin/env bash
# Readiness probe for the Ollaya chat input guard.
#
# Ollaya's built-in /usr/local/bin/ollaya-healthcheck only performs GET /, which
# proves the server process is alive. The guard itself uses POST /v1/systemone,
# so this probe sends the same kind of request and succeeds only when the
# configured model answers. It has no curl dependency and mirrors the upstream
# healthcheck's bash /dev/tcp approach.
set -euo pipefail

host=${OLLAYA_HOST:-127.0.0.1:11435}
host=${host#*://}
host=${host%%/*}
port=${host##*:}
[[ $port =~ ^[0-9]+$ ]] || port=11435

model=${OLLAYA_HEALTH_MODEL:-${OLLAYA_PRELOAD:-laya:multilingual}}
model=${model%%,*}

payload=$(printf \
    '{"model":"%s","state":"health probe","questions":{"scope":{"type":"choice","instructions":"Is this a conference abstract research question?","criteria":{"A":"yes","B":"no"}}}}' \
    "$model")

exec 3<>"/dev/tcp/127.0.0.1/${port}"
{
    printf 'POST /v1/systemone HTTP/1.0\r\n'
    printf 'Host: 127.0.0.1\r\n'
    printf 'Content-Type: application/json\r\n'
    printf 'Content-Length: %d\r\n' "${#payload}"
    if [[ -n ${OLLAYA_API_KEY:-} ]]; then
        printf 'Authorization: Bearer %s\r\n' "$OLLAYA_API_KEY"
    fi
    printf 'Connection: close\r\n\r\n'
    printf '%s' "$payload"
} >&3

response=$(cat <&3)
[[ $response == HTTP/*\ 200* ]] || exit 1
[[ $response == *'"answers"'* ]] || exit 1

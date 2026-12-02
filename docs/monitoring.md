# Monitoring Dataset (GDPR)

This page documents the consent-gated monitoring dataset captured by the web UI:
user messages, assistant answers, the Ollaya input-guard classification, and
thumbs up/down answer ratings.

## Collection flow

1. On first chat open, `initMonitoringConsent()` fetches
   `GET /api/monitoring/consent` and shows a consent modal when the user has not
   yet accepted the current `MONITORING_CONSENT_VERSION`.
2. The decision is stored in `localStorage` (`monitoringConsent`) and recorded
   server-side with `POST /api/monitoring/consent`.
3. With consent, every completed chat turn is persisted server-side by
   `/api/chat`. User turns include the guard label, probabilities, blocked
   flag, and reason. Assistant turns carry the thumbs rating.
4. Thumbs buttons call `POST /api/monitoring/rating`.
5. The shield button in the chat header opens privacy settings, where the user
   can stop sharing and/or delete all conversations captured in the session
   (`POST /api/monitoring/forget`).

## PII anonymization

Text is redacted before it is written to the database; the original is never
stored. The default detector is
`bardsai/eu-pii-anonimization-multilang-v3` (Apache-2.0, 24 EU languages, 37
entity types including Article 9 special categories). Spans are replaced with
deterministic, type-consistent surrogates (fake names, emails, phone numbers,
and so on) seeded per conversation so replacements stay consistent. The
mapping is discarded, making the result irreversible.

Without the optional transformer dependencies, a regex detector still catches
emails, URLs, IP addresses, phone numbers, card numbers, and IBANs. Names and
other unstructured identifiers are only caught by the transformer model.

## Data model

- `chat_monitoring_conversations`: UUID, source, chat model, consent version,
  consent timestamp, review status (`pending`/`approved`/`rejected`).
- `chat_monitoring_messages`: conversation id, turn index, role, redacted text,
  redaction metadata, guard fields (user turns), rating (assistant turns).
- `guard_telemetry_daily`: text-free daily counts and scope/jailbreak probability sums.

## Review and export

```bash
abstracts-explorer monitoring stats
abstracts-explorer monitoring list
abstracts-explorer monitoring review                       # approve/reject
abstracts-explorer monitoring export                       # JSONL backup
abstracts-explorer monitoring export --only-approved -o approved.jsonl
abstracts-explorer monitoring import                       # merge a backup
abstracts-explorer monitoring purge --older-than 730 --yes
```

`monitoring export` writes `<DATA_DIR>/exports/monitoring.jsonl` plus a
`monitoring.meta.json` sidecar by default. Each line is a `conversation`,
`message`, or `guard_telemetry` record; `monitoring import` merges it back
without duplicating conversations, messages, or telemetry buckets.

Exports default to all conversations (including unreviewed); use
`--only-approved` to restrict the backup to human-vetted data only.

### Laya fine-tuning export

`monitoring export-training` (manual, not part of the daily timer) writes rows in
Laya's fine-tuning format to `<DATA_DIR>/exports/training/`:

- `monitoring-guard.jsonl` — one row per user turn with a guard label:
  `state` is the redacted user text and the questions are `guard` (`choice`
  A/B/C) and `blocked` (`noul`), with the stored guard result as `expected`.
- `monitoring-helpful.jsonl` — one row per rated assistant turn: `state` is
  `{"user": ..., "assistant": ...}` and the question is `helpful` (`noul`).

The guard file uses approved conversations only unless `--include-unreviewed`
is passed; `--no-ratings` skips the helpfulness file.

## GDPR / DPIA checklist

- **Lawful basis:** consent (Art. 6(1)(a)) for text samples. Aggregate guard
  telemetry contains no personal data.
- **Purpose limitation:** improving the service and model training only.
- **Data minimization:** only redacted chat text, guard fields, and ratings are
  stored; the raw message is never persisted and is no longer logged on block.
- **Special categories (Art. 9):** the default detector covers health,
  biometric, ethnic origin, political opinion, religion, sexual orientation,
  trade-union membership, and criminal-offence labels, which are replaced with
  tags rather than surrogates.
- **Storage limitation:** `MONITORING_RETENTION_DAYS` plus `monitoring purge`.
- **Erasure / withdrawal:** the shield button stops future capture and deletes
  all conversations captured in the session; withdrawal does not delete prior
  data automatically, the user triggers deletion explicitly.
- **Data residency:** inference runs locally/on-prem; the database must be
  hosted in the EU.
- **Security:** restrict database access, encrypt at rest on PostgreSQL, and
  never export raw text to third parties.
- **Accountability:** consent version and timestamp are stored per conversation;
  keep the DPIA record updated with categories, recipients, and retention.

> Residual re-identification risk remains because free text can contain
> personal data. Treat the dataset as personal data, keep access restricted, and
> use human review for high-sensitivity deployments.

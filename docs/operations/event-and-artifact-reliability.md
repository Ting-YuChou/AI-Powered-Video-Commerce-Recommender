# Event And Artifact Reliability

Apply `migrations/postgres/008_recommendation_event_reliability.sql` before
deploying the updated interaction, recommendation, or Flink services. The
migration is additive and introduces the interaction idempotency ledger,
served-impression outbox, and viewed-impression table.

Apply `migrations/postgres/012_recommendation_outbox_terminal.sql` before
deploying recommendation or catalog-event-publisher builds that know about
terminal outbox rows (startup applies the same additive columns when
`DATABASE_AUTO_CREATE_SCHEMA=true`). It adds `terminal_at` / `terminal_reason`
to `recommendation_event_outbox` and `catalog_feature_outbox`, plus
`next_attempt_at` to the catalog outbox, which previously retried immediately.

Apply `migrations/postgres/009_content_task_reliability.sql` before deploying
the gateway, content-task publisher, or content workers. Uploads first persist
the object and then atomically create the authoritative `content_jobs` row and
`content_task_outbox` event. The event ID is UUIDv5 over content ID and content
pipeline version, so every inline or background publish attempt uses the same
Kafka identity. The gateway returns `queued` only after Kafka acknowledges the
event. If publication is still pending, it returns HTTP 503 with
`CONTENT_ENQUEUE_PENDING`, `content_id`, `status=pending_publish`,
`effective_priority`, and `Retry-After`; the durable object and outbox row remain available for retry.

Run `content-task-publisher` in every environment that accepts uploads. Multiple
replicas safely claim rows with `FOR UPDATE SKIP LOCKED` and owner-token leases.
It also reconciles managed upload objects: unreferenced objects are retained for
the configured grace period before deletion, referenced missing objects
terminalize the job as `failed_missing_object`, and published outbox records are
retained for seven days by default. `content_jobs` is authoritative for status;
Redis is only the completed projection/cache.

Content workers claim `(content_id, pipeline_version)` in
`content_processing_runs`. A valid competing lease skips duplicate model work,
an expired or failed lease can be taken over, and an old owner cannot complete a
new owner's run. Feature artifacts are immutable and committed with the run and
job completion in one database transaction before the Redis projection is
updated. A redelivery after that commit repairs projections from the durable
artifact without recomputing the model. Keep
`MODEL_CONTENT_PIPELINE_VERSION` identical on the gateway and workers; an
explicit mismatched event is failed for investigation. Legacy events without a
version map to the configured worker version during migration.

The Redis `cf:` projection expires after `CACHE_CONTENT_FEATURES_TTL` (24 h by
default) and the worker never rewrites it, so the recommendation service
rehydrates it: on a Redis or snapshot miss for a request's `content_id` it reads
`content_feature_artifacts` by primary key (hot-path statement timeout) and
re-projects the row into Redis. Concurrent misses share one read, at most
`RECOMMENDATION_CONTENT_FEATURES_REHYDRATE_MAX_CONCURRENCY` (4) reads run per
process, and IDs without an artifact are remembered for
`RECOMMENDATION_CONTENT_FEATURES_REHYDRATE_NEGATIVE_TTL_SECONDS` (60). The read
runs under `CACHE_HOT_PATH_READ_TIMEOUT_MS`; a slower read still finishes in the
background, so only that one request is served without content features. Set
`RECOMMENDATION_CONTENT_FEATURES_REHYDRATE_ENABLED=false` to go back to
Redis-only reads (with trimodal ranking on, serving views' multimodal contexts
are still rebuilt from their artifacts; see below). Watch
`video_commerce_content_feature_rehydrations_total{outcome}` (`rehydrated`,
`not_found`, `negative_cached`, `invalid`, `error`, `shed`).

### Content feature artifacts

Each processed video's features are published once to
`<prefix>/content-features/<content_id>/<sha256>.json` (`.npz` for v4) and
never rewritten. PIT
examples pin an artifact by URI, SHA-256, schema version, and creation time,
so an artifact stays readable for as long as a dataset references it.

- `content_feature_artifact_v2` and `_v3`: canonical JSON of the features
  (v3 for `temporal_multimodal_v3` content).
- `content_feature_artifact_v4`: an uncompressed `.npz` archive with exactly
  these members:
  - `frame_embeddings` (float32, frames x 512);
  - `frame_timestamps` (float64);
  - `ocr_embeddings` and `asr_embeddings` (float32 rows);
  - `ocr_embedding_track_index` and `asr_embedding_segment_index` (int64): the
    OCR track or ASR segment each row belongs to. Tracks without an embedding
    have no row.
  - `features_json` (uint8): every other field as canonical JSON.

  Decoding restores exactly the encoded features. The encoder refuses values
  that float32 would change. Model outputs are float32, so the archive is much
  smaller: 129 KB against 592 KB of JSON for a video with 16 frames, 20 OCR
  tracks, and 30 ASR segments.

`MODEL_CONTENT_ARTIFACT_FORMAT` selects what content workers and the visual
retrieval backfill publish: `json` (the default) or `npz` (v4). Model-trainer
(PIT staging and training) and the training, evaluation, and backfill scripts
load artifacts, and they accept all three encodings. A version without v4
support rejects a v4 reference as an incompatible schema.

`ContentFeatures.heavy_fields_externalized` marks a serving view: features
without frame embeddings, frame timestamps, or OCR/ASR text embeddings, which
remain in the artifact. Content whose artifact is a v4 archive is stored as a
serving view: `SystemStore` and `FeatureStore` project it on every write to
Postgres `content_feature_artifacts` and Redis `cf:`. Content with a JSON
artifact, or none, is stored whole. For the video above, the view is 28 KB of
JSON instead of 594 KB, and 16 KB in Redis instead of 264 KB. Retrieval,
candidate generation, PIT references, and release evaluation read only
fields a view keeps. The following refuse a view instead of reading its empty
lists as "no frames or text":
- publishing it as an artifact, or persisting it to Postgres and Redis, with
  or without object storage;
- the visual retrieval v3 upgrade and training;
- trimodal ranking training.

Trimodal ranking (`RANKING_TRIMODAL_ENABLED=true`) needs the embeddings a
view leaves out:
- Content workers write their packed form, the ranking wire format (75 KB in
  Redis for the video above), to `cfmm:<content_id>:<artifact_sha256>` along
  with the features. Keyed by artifact, so a reprocessed video never pairs
  with an old context. Entries expire after `CACHE_CONTENT_FEATURES_TTL` and
  live in the cache Redis when one is configured.
- The recommendation service reads it for a serving view. On a miss (expired,
  evicted, written before trimodal ranking was on, or in an older wire
  format) the content feature rehydrator rebuilds it from the artifact under
  the hot-path timeout and keeps rebuilding past it for the next request. It
  does so whenever trimodal ranking is on, also with
  `RECOMMENDATION_CONTENT_FEATURES_REHYDRATE_ENABLED=false`. Decoding and
  packing run in a thread, off the serving event loop. A failed rebuild is
  not retried for `RECOMMENDATION_CONTENT_FEATURES_REHYDRATE_NEGATIVE_TTL_SECONDS`.
  Rebuilds are counted in
  `video_commerce_content_multimodal_context_rebuilds_total{outcome}`.
- A cache read that times out or fails is not a miss, so it triggers no
  rebuild: the request is ranked without the context.
- A request without a context is ranked without it instead of failing, is
  counted in `video_commerce_ranking_trimodal_context_skipped_total{reason}`
  (`multimodal_context_missing` or `multimodal_context_read_failed`), and its
  ranking is not written to the recommendation cache. Full features are
  packed at request time as before.

Without trimodal ranking nothing reads or writes `cfmm:`.

Release quality evaluation accepts a serving view: modality presence reads the
visual embedding, OCR tracks, extracted text, and transcript, which a view
keeps.

Pydantic drops unknown fields, so a service that predates the flag would take
a serving view from Redis or Postgres for full features.

#### Turning on v4 artifacts

1. Deploy this version to every service that reads content features:
   recommendation, content workers, model-trainer, and the scripts image.
   With the default `json` nothing changes.
2. Set `MODEL_CONTENT_ARTIFACT_FORMAT=npz` (Helm
   `appConfig.contentArtifactFormat`, shared by all backend workloads) and
   restart the content workers. It requires `OBJECT_STORAGE_BACKEND=s3`, and
   every service refuses to start otherwise: the archive is the only full
   copy of the embeddings, and a local file stays inside the container that
   wrote it. New and reprocessed content gets a v4 artifact and is stored as
   a serving view. Existing rows stay whole until they are reprocessed or
   slimmed (see [Slimming rows written before npz](#slimming-rows-written-before-npz)).
3. When trimodal ranking is on, or before turning it on later, the
   recommendation service needs read access to `<prefix>/content-features/`
   in object storage. To fill `cfmm:` ahead of requests, run
   `python scripts/rebuild_content_multimodal_cache.py --apply` (a dry run
   without `--apply` loads and packs without writing). It scans the content
   features in Redis and builds a context for each serving view without a
   current one, so a rerun continues where an interrupted run stopped.
   `--limit N` stops after N views; by default it does all of them.

Once v4 artifacts exist, never roll back to a version without v4 support: it
rejects v4 references and takes serving views for full features. Setting the
format back to `json` is safe: new content is stored whole again and existing
serving views keep working.

Memory bounds for decoded features:
- PIT training counts `FEATURE_LAKE_PIT_CONTENT_CACHE_BYTES` (512 MiB) against
  the decoded size: about 32 bytes per embedding value, roughly 0.9 MB for a
  video with 16 frames, 20 OCR tracks, and 30 ASR segments. It used to count
  the artifact's byte length, so the same budget now holds fewer JSON
  artifacts (decoded features are about 1.5 times their JSON). Raise the
  budget to keep the old cache hit rate.
- Each process caches content features in memory, least recently used
  dropped first, and reads a dropped entry from Redis again. The bound counts
  entries, not bytes. An entry holds what Redis holds: full features (about
  0.9 MB for the video above by the same estimate) or a serving view (about
  50 KB).
  - Content workers and backfills keep 256 entries. Before this, every
    feature a worker stored stayed in memory.
  - The recommendation service keeps
    `RECOMMENDATION_CONTENT_FEATURES_SNAPSHOT_MAX_ITEMS` entries, at least
    256: its snapshot fills the cache, and a smaller bound would drop part of
    every refresh. The default of 100000 allows roughly 90 GB of full
    features; lower it to bound memory while most rows are whole. 0 leaves
    the cache unbounded only while the snapshot is enabled (it then loads all
    of Redis); with the snapshot disabled, 0 means 256 entries.
- The content ids known to have features, which let the recommendation
  service skip Redis for unknown content, are kept only once a snapshot has
  loaded. Each refresh replaces them, keeping content stored or read while
  the refresh ran. Content workers no longer collect an id for every video
  they process.

#### Slimming rows written before npz

`scripts/slim_content_feature_rows.py` stores the rows written before `npz`
as serving views. Run it after `npz` has been on for a while, once every
service that reads content features runs a version with v4 support.

For each row stored whole, in content id order, it:
1. Loads the row's artifact and checks that it holds exactly the row's
   features, apart from the `artifact_*` fields that name the artifact. A row
   without an artifact, or whose artifact differs or cannot be read, stays
   whole and is reported. Reprocessing the video is the only way to slim a
   row without an artifact.
2. Publishes the features as a v4 archive, reads it back, and checks it the
   same way. The archive reference keeps the row's artifact creation time, so
   PIT treats the features as available from the same time. The encoder
   refuses values that float32 would change ("v4 archive refused"). Such a
   row stays whole until it is reprocessed.
3. With trimodal ranking on, writes the archive's `cfmm:` context before the
   view is stored anywhere. If that write fails, the row stays whole, is
   listed in `context_failures`, and a rerun retries it.
4. Replaces the row with the serving view, but only if the row still
   references the artifact checked in step 1. Content reprocessed meanwhile
   keeps its new row and is reported as changed. The archive published for
   it in step 2, and its context, are left unreferenced; the context expires.
5. Replaces the Redis `cf:` entry with the view, but only if Redis still
   holds the old features, and keeps the entry's expiry. This uses WATCH and
   `SET XX KEEPTTL`, so Redis must be 6.0 or later. Any other entry is left
   to expire, after which it is read from Postgres again.

The JSON artifacts stay. Logged impressions and PIT datasets pin them by
checksum, so do not delete them.

Usage:
- `python scripts/slim_content_feature_rows.py` is a dry run. It reads
  Postgres and object storage, checks steps 1 and 2 in memory, and writes
  nothing. It needs `DATABASE_ENABLE=true` and `DATABASE_URL`, and, for
  artifacts in S3, `OBJECT_STORAGE_BACKEND=s3` with its credentials.
- `--apply` writes. It also needs `MODEL_CONTENT_ARTIFACT_FORMAT=npz`, which
  requires `OBJECT_STORAGE_BACKEND=s3`.
- `--limit N` stops after examining N rows. To continue, pass the report's
  `next_after` to `--after`. A run without `--after` skips the rows already
  slimmed and checks the rest again.

The report is JSON on stdout:
- `examined` and `slimmed`: row counts. A dry run counts the rows it would
  slim.
- `skipped`: rows changed meanwhile, or without an artifact. `failed`: rows
  that need a look. Each comes with its reason.
- `redis`: how many entries were `replaced`, already held the view
  (`current`), were `missing`, or held `other` features.
- `cache_failures`: slimmed rows whose view could not be put in Redis. Not
  fatal: the old entry expires and is read from Postgres again.
- `context_failures`: rows left whole because their context could not be
  written.
- `error`: why the run stopped early, if it did. `next_after` then says
  where to continue.

Exit codes:
- 0: done, perhaps with skipped rows or `cache_failures`.
- 1: a row failed, a context could not be written, or the run stopped on an
  `error`. Rows that can never be slimmed, such as those refused by the
  encoder, keep every full run at 1 until they are reprocessed.
- 2: refused before anything was written: `--apply` without `npz`, Postgres
  not enabled, or rows with S3 artifacts while `OBJECT_STORAGE_BACKEND` is
  not `s3`.

Rows are processed one at a time. Each costs a Postgres read and an artifact
read. With `--apply` it also costs an archive write and read, a Postgres
write, and the Redis writes.

Afterwards, run `VACUUM (ANALYZE) content_feature_artifacts` so Postgres can
reuse the freed space. To shrink the table on disk, use `pg_repack` (online)
or `VACUUM FULL`, which locks the table against reads and writes while it
runs. To see the effect, compare before and after:
- `SELECT pg_size_pretty(pg_total_relation_size('content_feature_artifacts'))`;
- `used_memory` in `INFO memory` of the main Redis, which holds `cf:`. The
  savings arrive as entries are replaced or expire.

There is no undo: the full features live in the archives. Setting the format
back to `json` stores reprocessed content whole again but leaves slimmed rows
as they are.

### Content pipeline failure handling (migration 013)

Apply `migrations/postgres/013_content_upload_idempotency.sql` before deploying
the gateway, content-task publisher, or content workers from Stage B. It is
additive: `content_jobs.idempotency_key`, `content_jobs.request_fingerprint`, a
unique index on `(COALESCE(user_id, ''), idempotency_key)`, an index on
`content_jobs.storage_path`, and `content_processing_runs.redrive_count`.
`auto_create_schema` applies the same statements idempotently at startup.

- **Upload retries.** Clients may send `Idempotency-Key` (1-128 characters of
  `A-Z a-z 0-9 _ . : ~ -`) on `POST /api/content/upload`; a key requires a
  `user_id`. The gateway hashes the body while streaming it and stores a `v1:`
  fingerprint over the body SHA-256, size, filename, and effective priority
  (bearer callers without the admin scope have `high` lowered to `normal`; a
  replay also accepts the requested priority's fingerprint, see
  `object-storage-and-auth.md`).
  - Same key and same request: the original `content_id` and current status
    with `idempotent_replay: true` (a `pending_publish` job is re-published
    inline).
  - Same key, different request: `409 IDEMPOTENCY_KEY_REUSED`.
  - Same key after the job terminally failed: `409 IDEMPOTENCY_KEY_JOB_FAILED`;
    re-upload with a new key.
  - Scope is `(user_id, key)`. With bearer auth `user_id` is bound to the token
    subject, so keys are per authenticated user. In `disabled` or `api_key`
    mode `user_id` is supplied by the trusted caller (the BFF), and two callers
    that send the same `user_id` share one key namespace.
- **Unknown staging outcome.** If staging the job raises (for example the
  connection drops during COMMIT), the gateway looks the job up before touching
  the object: it deletes the object only when the job is definitely absent, keeps
  it and returns `CONTENT_ENQUEUE_PENDING` when the job exists, and keeps it when
  the lookup also fails. The orphan reconciler removes unreferenced objects after
  `SERVICE_CONTENT_ORPHAN_GRACE_SECONDS`.
- **Publisher tasks.** Publishing runs in its own loop. Outbox stats (5 s),
  the reaper, orphan reconciliation (5 min), and pruning (1 h) each run as a
  separate task with their own error guard, so a slow S3 listing or a failing
  maintenance query never delays publishing. Failures are counted in
  `video_commerce_content_task_publisher_errors_total{stage}`.
- **Orphan reconciliation.** The publisher lists upload objects one page at a
  time (`SERVICE_CONTENT_RECONCILE_PAGE_SIZE`, default 1000) and checks each page
  against `content_jobs.storage_path` with one batched `IN` query. Only objects
  directly under an upload prefix are considered; `artifacts/` and
  `content-features/` under the same S3 prefix are never treated as orphans.
  - In S3 mode it lists `<prefix>/raw/` and, for uploads written before that
    layout, `<prefix>/` ([Key Layout](object-storage-and-auth.md#key-layout)).
    A failure on one prefix does not stop the other; the stage still reports
    the failure.
  - With an empty `OBJECT_STORAGE_PREFIX` it lists nothing and logs
    `object_storage_orphan_reconcile_disabled` at startup. The bucket root and
    a root-level `raw/` may hold other systems' objects, so set a prefix to
    get orphan cleanup.
  - In local mode it lists `DATA_UPLOAD_DIR`.
  - The reference check needs Postgres. With `DATABASE_ENABLE=false` it raises
    instead of reporting every object as unreferenced, so nothing is deleted.
- **Dead workers.** A delivery that finds a live competing lease (`lease_held`)
  commits its offset. The publisher's reaper (every
  `SERVICE_CONTENT_PROCESSING_REAPER_INTERVAL_SECONDS`, default 15) finds
  `processing` runs whose lease expired more than
  `SERVICE_CONTENT_PROCESSING_REDRIVE_GRACE_SECONDS` (default 60) ago, using the
  database clock (every lease timestamp is written with the database clock too,
  so app/DB skew cannot expire a live lease), and resets their existing outbox
  row so the same event ID is
  republished; the next worker takes over the expired lease. After
  `SERVICE_CONTENT_PROCESSING_MAX_REDRIVES` (default 3) the run, job, and outbox
  row become terminal `failed` with `processing_attempts_exhausted`. Watch
  `video_commerce_content_processing_redrives_total{outcome}` (`redriven`,
  `exhausted`, `superseded`).
- **Retry classification.** Consumer handler retries use exponential backoff
  with equal jitter (`KAFKA_CONSUMER_HANDLER_RETRY_BACKOFF_MS` base, capped at
  `KAFKA_CONSUMER_HANDLER_RETRY_MAX_BACKOFF_MS`). A `NonRetryableProcessingError`
  (pipeline version mismatch, missing source object, undecodable video) goes to
  the DLQ without retries. A local source file that is not visible yet, I/O
  errors, and model failures stay retryable. All attempts of one message stop
  before 90% of `KAFKA_CONSUMER_MAX_POLL_INTERVAL_MS` and the message is
  dead-lettered, so retries never trigger a consumer rebalance.
- **Lease renewal.** A failed renewal is retried while the current lease is
  still valid; the worker reports `lease_lost` only when the lease was taken or
  is about to expire.
- **Modalities.** A CLIP failure fails the attempt (retryable) instead of
  storing a zero vector as completed. OCR and object-detection failures are
  recorded in `ContentFeatures.modality_status` (`failed`/`degraded`) and the
  job still completes. Watch `video_commerce_content_modality_status_total` and
  `video_commerce_content_zero_norm_embeddings_total`.
- **Local sources.** In `OBJECT_STORAGE_BACKEND=local` mode the upload path is
  the durable source and the worker never deletes it; only temporary files
  materialized from S3 are removed.

### Direct uploads (migration 014)

With `DATA_DIRECT_UPLOAD_ENABLED=true` (S3 only, off by default) the client
uploads the video straight to object storage instead of through the gateway.
`POST /api/content/upload` keeps working either way.

Apply `migrations/postgres/014_content_direct_upload.sql` before deploying the
gateway, content-task publisher, or content workers, whether or not the flag is
on: the `content_jobs` model maps the new columns, so any service that loads a
content job fails until they exist. It is additive:
`content_jobs.declared_size_bytes`, `declared_content_type`,
`upload_expires_at`, and a partial index on `upload_expires_at` for
`status = 'awaiting_upload'`. `auto_create_schema` applies the same statements
at startup.

1. **Reserve.** `POST /api/content/uploads` with JSON
   `{filename, content_type, size_bytes, priority, user_id}`. It needs a user:
   the bearer subject, or `user_id` from an API-key caller. The gateway applies
   the multipart endpoint's rules (extension, MIME type,
   `DATA_MAX_FILE_SIZE`, priority lowering) and inserts an `awaiting_upload`
   job with no `storage_path` and no outbox row. The response has
   `content_id`, `upload.url` and `upload.fields` (a presigned POST),
   `expires_at`, and `complete_path`.
   - The POST policy allows only `<prefix>/incoming/<content_id><suffix>`,
     exactly `size_bytes` bytes, the declared `Content-Type`, and the
     configured SSE. It expires after `DATA_DIRECT_UPLOAD_URL_TTL_SECONDS`
     (900, at least 300). The gateway signs it before inserting the job, so a
     signing failure leaves no reservation behind.
   - A user may hold `DATA_DIRECT_UPLOAD_MAX_PENDING_PER_USER` (5)
     reservations that can still be completed (until `expires_at` plus the
     grace period below); the next one gets `429 TOO_MANY_PENDING_UPLOADS`.
   - With the flag off it answers `404 DIRECT_UPLOAD_DISABLED`;
     `GET /api/content/upload-limits` reports `direct_upload_enabled`.
2. **Upload.** The client sends `upload.fields` and then the file as
   `multipart/form-data` to `upload.url`.
3. **Complete.** `POST /api/content/uploads/{content_id}/complete` (API-key
   callers add `?user_id=`). Only the owner can complete; anyone else gets
   404. The gateway:
   1. HEADs the incoming object and checks its size and `Content-Type`
      against the reservation: `422 DIRECT_UPLOAD_MISMATCH` if they differ,
      `409 DIRECT_UPLOAD_OBJECT_MISSING` (retryable) before the file arrives.
   2. Copies it server-side to `<prefix>/raw/<content_id>-<random><suffix>`
      with `CopySourceIfMatch` on the checked ETag. If the object changed in
      between: `409 DIRECT_UPLOAD_CHANGED` (retryable), unless a concurrent
      complete already staged the job, in which case it answers with the
      job's status.
   3. Moves the job to `pending_publish`, writes `storage_path`, and inserts
      the outbox row in one transaction, then publishes inline and answers
      like the multipart endpoint (`queued`, or `503 CONTENT_ENQUEUE_PENDING`).
   4. Deletes the incoming object (best effort).
   The presigned POST stays usable until it expires, but it can only replace
   the incoming object, never the `raw/` copy a job points at; a fresh raw key
   per attempt means concurrent completes cannot overwrite each other either.
   A complete that loses the race deletes its own copy and answers with the
   job's current status, as does any repeated complete (`already_completed:
   true`; a `pending_publish` job is re-published inline). A job whose
   processing failed answers `409 CONTENT_JOB_FAILED`; start a new upload.
4. **Expiry.** /complete is accepted until `expires_at` plus
   `DATA_DIRECT_UPLOAD_COMPLETE_GRACE_SECONDS` (3600), for uploads that started
   before the URL expired; after that it answers `410 DIRECT_UPLOAD_EXPIRED`.
   The content-task-publisher's `upload_expiry` stage (every minute, database
   clock) marks those jobs `upload_expired`, a terminal status like `failed`.
   Their incoming objects are left to the `incoming/` lifecycle rule
   ([Lifecycle](object-storage-and-auth.md#lifecycle)); URL TTL plus grace must
   stay under that rule's one day.

`Idempotency-Key` works on the reserve call: a retry with the same request
gets the same `content_id` and a newly signed POST for the time the
reservation has left (`409 DIRECT_UPLOAD_URL_EXPIRED` once less than a minute
is left), or the job's status once it was completed. Its fingerprint is `v2:`
over filename, content type, size, and priority, so a key used for a
multipart upload cannot be reused for a direct upload or the other way round
(`409 IDEMPOTENCY_KEY_REUSED`).

Between the copy and the commit the `raw/` object is unreferenced, like a
multipart upload between its S3 write and staging; the orphan reconciler keeps
it for `SERVICE_CONTENT_ORPHAN_GRACE_SECONDS`. If staging raises, the gateway
checks whether it committed before deleting the copy, as for multipart uploads.
Turning the flag off stops new reservations only: /complete stays available
so reservations already handed out can finish.

The workbench frontend uses this flow when `GET /api/content/upload-limits`
reports `direct_upload_enabled`:
- It shows upload progress, and fails a storage upload that stalls (60 s plus
  about 1 s per 128 KB).
- It retries /complete on `DIRECT_UPLOAD_OBJECT_MISSING`,
  `DIRECT_UPLOAD_CHANGED` and network errors, and keeps the key afterwards,
  so the next attempt replays the same reservation. A replayed reservation
  tries /complete before sending the file again.
- It starts over with a new key on `DIRECT_UPLOAD_URL_EXPIRED`,
  `DIRECT_UPLOAD_EXPIRED` and `CONTENT_JOB_FAILED`.
- When the reservation answers 404 it uses `POST /api/content/upload`, with
  its own key, and skips direct uploads until the limits are loaded again.
  Each method keeps its own key per file, so retries replay the same job.
- The bucket needs a CORS rule for the frontend's origin
  ([CORS](object-storage-and-auth.md#cors)).

### Priority lanes (migration 015)

Uploads carry a priority: `high`, `normal` or `low` (bearer callers without
the admin scope get `high` lowered to `normal`, see
[object-storage-and-auth.md](object-storage-and-auth.md)). With
`KAFKA_VIDEO_PRIORITY_LANES_ENABLED=true` (off by default) the priority
decides which task a content worker takes next:

- **Topics.** Tasks go to `video-processing-tasks-high`,
  `video-processing-tasks` (normal) or `video-processing-tasks-low`
  (`KAFKA_VIDEO_PROCESSING_HIGH_TOPIC`, `KAFKA_VIDEO_PROCESSING_TOPIC`,
  `KAFKA_VIDEO_PROCESSING_LOW_TOPIC`), 12 partitions each in Compose and Helm.
  The gateway's inline publish, the content-task-publisher and the reaper's
  redrives all pick the topic from the task's `priority`, so a redriven task
  stays in its lane; any other value goes to normal. On managed Kafka, create
  the two new topics and grant the gateway and content-task-publisher write
  access and the content worker group read access before turning this on.
- **Workers.** Content workers subscribe to all three lanes in their existing
  consumer group (`<KAFKA_CONSUMER_GROUP_ID>-video-processor`) and take the
  next task from the highest lane that has one fetched.
  - Each partition belongs to one worker, so a `high` task waits for the
    worker that owns its partition, even while other workers are idle. That
    worker first finishes the task it is on (tasks are not interrupted) and,
    if lower lanes have reached the starvation limit, one waiting task from
    each of them.
  - After `KAFKA_PRIORITY_STARVATION_LIMIT` (8) tasks from higher lanes, a
    worker takes one waiting task from a lower lane, so `low` tasks keep
    moving under a steady stream of `high` ones.
  - Fetched tasks wait in the consumer's per-partition buffer (up to 1 MiB per
    partition) until they are taken. When a worker takes the last fetched task
    of a partition, it fetches the partition again right away; before it takes
    a task from a lower lane, it waits up to 0.7 s for that fetch, and for the
    rest of a partition whose last fetch stopped at the 1 MiB limit. Tasks that
    arrive while a task runs are seen when the worker picks the next one.
  - Workers match the lane topics by pattern, so a missing lane does not stop
    the others. A worker logs `priority_lane_topics_missing` at startup and
    consumes the lane within a minute of its creation (its next metadata
    refresh). Until then, tasks for that lane cannot be published and stay in
    the outbox.
- **Outbox.** `migrations/postgres/015_content_priority_lanes.sql` adds
  `content_task_outbox.priority_rank` (0 high, 1 normal, 2 low) and an index.
  With or without the flag, the publisher claims rows by rank, then age, so a
  backlog of unpublished tasks (after a Kafka outage, say) publishes `high`
  first. Apply it before deploying the gateway or content-task-publisher,
  whether or not the flag is on: the outbox model maps the column. It is
  additive and ranks the tasks already waiting to be published. Run it with
  psql in autocommit mode: its index uses `CREATE INDEX CONCURRENTLY`. With
  `DATABASE_AUTO_CREATE_SCHEMA=true` (the Compose and Helm default), startup
  adds a missing column and index itself. It does not rank tasks already
  waiting (they claim as `normal`), and it builds the index in one
  transaction, which blocks uploads on a large outbox until it finishes. In
  production, apply the migration first and turn schema creation off
  ([Startup DDL lock](postgres-connection-budget.md#startup-ddl-lock)).
- **Queued status.** A job becomes `queued` only from `pending_publish`. A
  publish acknowledged before it is marked can already be claimed by a worker
  (or, after a lost mark, re-published once the job finished); marking it no
  longer moves such a job back to `queued`. A job left `queued` after its run
  completed (by that mark before this fix, or a hand republish) is not counted
  as waiting, and the next delivery of its task marks it `completed`.
- **Re-runs.** `scripts/backfill_temporal_multimodal.py --enqueue` publishes
  at `low`, so workers take live uploads first. A re-run a worker is already
  processing still delays the next task, and past the starvation limit a
  worker takes one re-run.
- **Metrics.** These work with the lanes off too.
  - `video_commerce_content_queue_wait_seconds{priority}` (content worker):
    time from staging a task to a worker first starting it.
  - `video_commerce_content_oldest_queued_seconds{priority}`
    (content-task-publisher, from Postgres every 15 s): how long the oldest
    `queued` job has waited for a worker. `ContentHighPriorityQueueStale`
    fires when it stays above 5 minutes for `high`.
  - Kafka consumer-group lag is not used: one long task keeps its partition's
    lag up even when nothing waits behind it.

Rollout:

1. Create `video-processing-tasks-high` and `video-processing-tasks-low`
   (Compose `kafka-init` and the Helm topic init job do).
2. Apply migration 015.
3. Set `KAFKA_VIDEO_PRIORITY_LANES_ENABLED=true` on every service. Workers
   consume the lanes whenever it or `KAFKA_VIDEO_PRIORITY_LANES_CONSUMER_ENABLED`
   is on, so you can also turn the consumer flag on first and the producer flag
   later. During a rolling update, workers that are not updated yet keep
   consuming `video-processing-tasks` only; the group has no committed offsets
   on the new lanes, so updated workers read them from the beginning and no
   task is skipped.

Rollback: set `KAFKA_VIDEO_PRIORITY_LANES_ENABLED=false` and
`KAFKA_VIDEO_PRIORITY_LANES_CONSUMER_ENABLED=true`, wait until the worker group
has no lag on the high and low lanes, then turn the consumer flag off. Turning
both off at once strands the tasks still in the lanes; their jobs stay
`queued` ([runbook](alert-runbooks.md#contenthighpriorityqueuestale)).

A dead-lettered task records its lane as `source_topic`, and
`scripts/replay_kafka_dlq.py` writes it back to that topic; pass
`--allowed-source-topic` once per lane.

`scripts/priority_lanes_smoke.py` checks against a real broker that a worker
starts with a lane missing and consumes it once created, the routing, that a
`high` task overtakes a `low` backlog, and the starvation limit. It creates
its own three topics and consumer groups and deletes them afterwards, so it
needs only Kafka and does not touch the configured lanes:

```bash
docker compose -p vc-lanes-smoke --profile test up -d --wait zookeeper kafka
docker compose -p vc-lanes-smoke --profile test run --rm --no-deps \
  backend-tests python scripts/priority_lanes_smoke.py
docker compose -p vc-lanes-smoke down -v
```

`video-processing-tasks` defaults to 12 partitions in Compose and Helm so up to
12 content workers can consume in parallel. The Compose `kafka-init` service and
the Helm topic init job (`alterPartitions: true`) also run `kafka-topics --alter`
for this topic, which grows an existing 3-partition topic and is a no-op
otherwise. Keys are re-hashed after a partition increase, and partitions can
never be decreased. To do it by hand, during a quiet period:

```bash
kafka-topics --bootstrap-server "$KAFKA_BOOTSTRAP_SERVERS" --alter \
  --topic video-processing-tasks --partitions 12
kafka-topics --bootstrap-server "$KAFKA_BOOTSTRAP_SERVERS" --describe \
  --topic video-processing-tasks
```

In Compose, run the same command with
`docker compose exec kafka kafka-topics --bootstrap-server kafka:9092 ...`.

Production must set `VECTOR_BOOTSTRAP_MODE=required`. A vector activation is
accepted only when the FAISS file, metadata, optional embedding sidecar, and
manifest agree on checksums, dimensions, row count, and index map. Local demos
may set `ENVIRONMENT=development` and `VECTOR_BOOTSTRAP_MODE=sample`; the
`vector-sample-bootstrap` one-shot service creates that artifact before the
application starts. `load_index()` never generates sample products.
Local/shared-volume publication writes an immutable directory under
`<index>.generations/` and changes only `<index>.active.json` after the whole
generation has been verified. When
`RETRIEVAL_VISUAL_PRODUCT_INDEX_MANIFEST_PATH` is configured, recommendation
startup first downloads the recorded object-storage bundle to staging, verifies
every checksum and lineage field, and activates it directly without requiring a
legacy local index file.

`./startup.sh start` enables the Flink profile and submits
`video-commerce-interaction-features` idempotently. `./startup.sh health`
requires exactly one running job. The `FlinkInteractionFeatureJobMissing`
alert detects a missing or duplicated job from JobManager metrics.

Interaction clients should create one UUID per user action and reuse it for
HTTP retries. The ingest service leases that ID in Postgres, rejects payload
collisions with HTTP 409, and marks it published only after Kafka acknowledges
the write. Lease completion is conditional on its owner token, so an expired
publisher cannot overwrite a newer claimant. Flink and Postgres then
deduplicate on the same event ID.

Recommendation responses expose an impression ID only after the complete
served slate is in the Postgres outbox. Clients report an item as viewed after
at least 50 percent remains in the viewport for one second. Unknown impression
IDs, products, positions, or users outside the durable slate are isolated and
counted. Training negatives are drawn from viewed items inside the configured
attribution window;
legacy served-only rows remain useful for delivery-funnel analysis only.

Public event times come from client clocks, but the PIT jobs anchor on
`event_time`, so ingest bounds them with server times. A view's `event_time`
is the client `viewed_at` clamped into `[served_at, server_received_at]`, where
`served_at` is the durable slate's `created_at`. An interaction's `event_time`
is clamped to at most `server_received_at`; its lower bound is the PIT jobs'
server `available_at`, not an ingest lookup. Events keep the raw client value
as `client_viewed_at` or `client_event_time` (null when the server filled the
time). Interaction idempotency hashes the client value, so retries stay
duplicates even when each retry clamps differently. Watch
`video_commerce_public_event_clock_skew_seconds{kind}` (client minus receive
time; signed buckets, so no `_sum`) and
`video_commerce_public_event_time_clamped_total{kind,bound}`.

The ranking artifact records `score_policy_version` and value-normalization
metadata. `business-value-v1` computes the canonical serving score as clipped
CTCVR multiplied by inverse-transformed predicted value; disabling business
scoring uses the raw ranking score. Training objectives, validation NDCG, and
serving post-processing share the same Torch/NumPy policy and product-ID tie
breaker. Keep the previous verified artifact available until shadow parity has
passed for Python and exported inference. Both latest and exact-version
production activation reject missing policy or value-normalization metadata.

The impression outbox write is bounded by
`RECOMMENDATION_IMPRESSION_OUTBOX_TIMEOUT_MS` (100 ms). A slower write still
returns the slate, without `impression_id`, and records `status="timeout"`.
Concurrent impressions are committed together in micro-batches. See
`docs/operations/postgres-connection-budget.md` for the batching limits, the
untracked-cause metric, and the `not_exposed` terminal state of inserts that
commit late.

The serialized `feature_context` in a served event is capped at
`RECOMMENDATION_FEATURE_CONTEXT_MAX_BYTES` (256 KiB). Over the cap, the ranker
history embeddings, then DIN sequences, then realtime window features are
dropped. If that is not enough, every remaining value is cut to the
impression-context bounds (scalars, strings of 512 characters, lists of 20).
The event then carries `feature_context_truncated: true` and
`feature_context_truncated_keys`. The truncation happens before the payload
hash, so Flink's hash check still holds.

Outbox rows stop retrying in two cases. A non-retryable publish error, such as
a record over the producer `KAFKA_PRODUCER_MAX_REQUEST_SIZE` (1 MiB, explicit)
or the broker limit, ends the row at once. Any other row ends once it has used
`RECOMMENDATION_OUTBOX_MAX_ATTEMPTS` (20) publishes with exponential backoff
capped at 256 s. Failures that aiokafka classifies as transient do not count
toward the cap, such as an unreachable broker, a send timeout, or a
leader election. Those rows keep retrying through an outage of any length. Either way the row is marked terminal:
never claimed again, excluded from `video_commerce_recommendation_outbox_pending`,
and counted in
`video_commerce_recommendation_outbox_terminal_total{reason}`. The reason is
`message_too_large`, `max_attempts`, `non_retryable` or `not_exposed`. The
catalog outbox uses the same rules and counts in
`catalog_outbox_terminal_total{reason}`. Terminal rows stay in the table for
investigation. To retry one after fixing the cause, clear `terminal_at` and set
`next_attempt_at = now()`. Impression rows become claimable one second after the serving budget (see
the hold-off in `postgres-connection-budget.md`). The idle dispatcher backs off
from 0.25 s to 2 s between empty claims. A local insert restarts the short
polls, and outbox stats are read every 10 s instead of every loop. Terminal
rows older than `RECOMMENDATION_OUTBOX_TERMINAL_RETENTION_DAYS` (7) are deleted
hourly in batches; published rows are kept, because view ingest may still
resolve slates from them. Catalog terminal rows are pruned with the published
ones.

Use `video_commerce_recommendation_impression_events_total` by stage and
status together with Kafka consumer lag, Flink job state, and the durable
outbox retry fields for reconciliation. Exclude responses with
`impression_tracking=unavailable` from attribution and training datasets.
For content delivery, alert on `content_task_outbox_pending`,
`content_task_outbox_oldest_age_seconds`, missing-object retries, and
`content_processing_events_total{outcome="lease_lost"}`. A growing outbox means
uploads may be durable but are not yet available to workers.

For an isolated release smoke with real Kafka and Postgres, use a disposable
Compose project and test-only vector mode:

```bash
ENVIRONMENT=test VECTOR_BOOTSTRAP_MODE=empty \
  docker compose -p vc-phase-a-smoke --profile test up -d \
  postgres redis redis-cache zookeeper kafka kafka-init
ENVIRONMENT=test VECTOR_BOOTSTRAP_MODE=empty \
  docker compose -p vc-phase-a-smoke run --rm --build \
  content-task-publisher python -m scripts.content_reliability_smoke
docker compose -p vc-phase-a-smoke --profile test down -v
```

The script verifies ordinary publication, Kafka-ack-before-outbox-mark
redelivery with a stable event ID, one model computation across worker
redelivery, and durable projection repair. The project name and volumes are
separate from the operator's normal stack.

The PR-required Flink closed-loop smoke uses the same isolation rule:

```bash
COMPOSE_PROJECT_NAME=vc-flink-closed-loop-local \
  scripts/run_flink_closed_loop_smoke.sh
```

It bootstraps a test-only sample vector generation, starts exactly one official
`video-commerce-interaction-features` job, and sends one stable click event. The
test waits for one Postgres interaction row and the matching official Redis
`uf:`/`uiz:` state, retries the event to prove no duplicate effects, then asks
for a recommendation. The final assertion reads the durable served-impression
outbox and requires its `user_feature_snapshot` to contain the Flink-produced
interaction. A failure saves Compose logs and Flink REST state under
`FLINK_CLOSED_LOOP_ARTIFACT_DIR`; the runner always removes only its named
project and volumes.

The runner disables the known-user negative snapshot optimization so a newly
created test user immediately exercises the authoritative official Redis keys.
Production keeps the optimization enabled; its refresh interval can delay the
first feature read for a newly observed user and is tracked as a separate
freshness concern.

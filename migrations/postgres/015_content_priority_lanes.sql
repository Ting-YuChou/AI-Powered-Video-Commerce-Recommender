-- Priority lanes (KAFKA_VIDEO_PRIORITY_LANES_ENABLED).
--
-- The content-task-publisher claims unpublished outbox rows by priority, then
-- by age, so a backlog of normal or low uploads cannot hold back a high one.
-- priority_rank is 0 for high, 1 for normal, 2 for low.
--
-- Apply this before deploying (production should run with
-- DATABASE_AUTO_CREATE_SCHEMA=false). SystemStore startup adds the same column
-- and index only when they are missing, without ranking waiting tasks, and its
-- index build blocks uploads on a large outbox until it finishes.

-- The constant default makes this a metadata-only change.
ALTER TABLE content_task_outbox
    ADD COLUMN IF NOT EXISTS priority_rank SMALLINT NOT NULL DEFAULT 1;

-- Tasks still waiting to be published keep their priority. Published rows are
-- left as they are: only a redrive claims one again, and the rank only orders
-- that claim (the payload still picks the lane).
UPDATE content_task_outbox
SET priority_rank = CASE event_payload->>'priority' WHEN 'high' THEN 0 ELSE 2 END
WHERE published_at IS NULL
  AND terminal_at IS NULL
  AND priority_rank = 1
  AND event_payload->>'priority' IN ('high', 'low');

-- The claim scans only rows that can still be published, in claim order. Run
-- it outside a transaction (psql autocommit) so CONCURRENTLY does not block
-- inserts.
CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_content_task_outbox_claim_order
    ON content_task_outbox (priority_rank, created_at, event_id)
    WHERE published_at IS NULL AND terminal_at IS NULL;

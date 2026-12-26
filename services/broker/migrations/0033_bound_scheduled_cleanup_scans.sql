ALTER TABLE managed_operations ADD COLUMN cleanup_settled INTEGER NOT NULL DEFAULT 0 CHECK (cleanup_settled IN (0, 1));

UPDATE managed_operations
   SET cleanup_settled = 1
 WHERE state = 'FAILED'
   AND (current_attempt_index = 0 OR EXISTS (
     SELECT 1 FROM managed_operation_attempts attempt
      WHERE attempt.operation_id = managed_operations.operation_id
        AND attempt.attempt_index = managed_operations.current_attempt_index
        AND attempt.outcome = 'cleaned' AND attempt.create_in_flight = 0
   ))
   AND NOT EXISTS (
     SELECT 1 FROM managed_key_deliveries delivery
      WHERE delivery.operation_id = managed_operations.operation_id
        AND delivery.attempt_index = managed_operations.current_attempt_index
        AND delivery.status = 'acknowledged'
   );

CREATE INDEX idx_managed_operations_failed_unsettled
  ON managed_operations(state, cleanup_settled) WHERE state = 'FAILED' AND cleanup_settled = 0;

CREATE INDEX idx_managed_key_deliveries_cleanup_claimed
  ON managed_key_deliveries(status, failed_at)
  WHERE status = 'expired' AND failure_reason = 'stale_delivery_cleanup_claimed';

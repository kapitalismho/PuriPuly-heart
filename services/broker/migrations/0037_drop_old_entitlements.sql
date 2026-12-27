CREATE TRIGGER managed_entitlements_cleanup_guard
BEFORE UPDATE OF status, revoked, managed_credential_ref ON managed_entitlements
WHEN NEW.managed_credential_ref IS NOT NULL
  AND (NEW.status = 'delivery_pending' OR (NEW.status = 'active' AND NEW.revoked = 0))
  AND EXISTS (SELECT 1 FROM managed_operation_attempts WHERE managed_credential_ref = NEW.managed_credential_ref)
  AND NOT EXISTS (
    SELECT 1 FROM managed_operation_attempts attempt
      JOIN managed_operations operation ON operation.operation_id = attempt.operation_id
     WHERE attempt.managed_credential_ref = NEW.managed_credential_ref
       AND operation.current_attempt_index = attempt.attempt_index
       AND operation.state IN ('CREATING', 'DELIVERY_PENDING', 'ACTIVE', 'FAILED')
       AND attempt.outcome = 'created' AND attempt.cleanup_token IS NULL
  )
BEGIN
  SELECT RAISE(ABORT, 'managed delivery cleanup owns attempt');
END;

DROP TRIGGER managed_entitlements_inserted;
DROP TRIGGER managed_entitlements_updated;
DROP TRIGGER managed_entitlements_removed;

DROP VIEW changed_old_entitlements;
DROP VIEW openrouter_entitlement_copies;
DROP VIEW discord_identity_copies;
DROP VIEW qq_managed_entitlement_copies;

DROP TABLE openrouter_entitlements;
DROP TABLE discord_identities;
DROP TABLE qq_managed_entitlements;
DROP TABLE deleted_old_entitlements;

DROP TABLE locked_accounts;
DROP TABLE locked_account_runs;

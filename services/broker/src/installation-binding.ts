import { installationProofAlgorithm } from './crypto';

export const existingOrNewInstallationBindingSql = `(
  EXISTS (SELECT 1 FROM installations WHERE installation_id = ? AND device_public_key = ?)
  OR (? AND NOT EXISTS (
    SELECT 1 FROM installations WHERE installation_id = ? OR device_public_key = ?
  ))
)`;

export function existingOrNewInstallationBindingParameters(installationId: string, devicePublicKey: string) {
  return [
    installationId, devicePublicKey,
    installationProofAlgorithm(devicePublicKey) === 'ml-dsa-44' ? 1 : 0,
    installationId, devicePublicKey,
  ];
}

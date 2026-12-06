import { readFileSync } from 'node:fs';
import { expect } from 'vitest';

export const authoredGuide = readFileSync(new URL('../prompts/agent/guide.md', import.meta.url), 'utf8');

const diagnosisHeading = '## Diagnosis and recovery\n';

function diagnosisSections(text: string): string[] {
  const sections: string[] = [];
  for (const part of text.replaceAll('\r\n', '\n').split(/(?=^## )/m)) {
    if (part.startsWith(diagnosisHeading)) sections.push(part.slice(diagnosisHeading.length).trim());
  }
  return sections;
}

const authoredSections = diagnosisSections(authoredGuide);
const [authoredDiagnosis] = authoredSections;
if (authoredSections.length !== 1 || !authoredDiagnosis) {
  throw new Error('Expected one non-empty "Diagnosis and recovery" section in guide.md');
}

export function expectCurrentDiagnosis(
  prefix: { role?: string; content?: { type?: string; text?: string }[] } | undefined,
  request: string,
): void {
  const input = prefix?.content?.[0];
  const sentSections = prefix?.role === 'developer' && input?.type === 'input_text' && typeof input.text === 'string'
    ? diagnosisSections(input.text)
    : [];
  expect(sentSections.length, `${request}: duplicate "Diagnosis and recovery" in upstream developer input`).toBeLessThanOrEqual(1);
  const [sentDiagnosis] = sentSections;
  expect(sentDiagnosis, `${request}: missing "Diagnosis and recovery" in upstream developer input`).toBeTruthy();
  expect(sentDiagnosis, `${request}: stale "Diagnosis and recovery" in upstream developer input`).toBe(authoredDiagnosis);
}

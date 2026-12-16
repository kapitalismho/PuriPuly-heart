import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';

import { exportRelayContext, extractContext } from '../operations/export-context.mjs';

const input = [{ type: 'configuration_update', reasoning: { effort: 'high' } },
  { role: 'user', content: 'Synthetic current app request' }];
const prefix = { role: 'developer', content: [{ type: 'input_text', text: 'Exact emitted trusted guide.',
  prompt_cache_breakpoint: { mode: 'explicit' } }] };

describe('offline emitted relay context export', () => {
  it('extracts the actual trusted prefix and static fields without identity or client input', () => {
    const options = { model: 'gpt-5.6-terra', tools: [{ type: 'function', name: 'synthetic_tool' }],
      reasoning: { effort: 'high' }, prompt_cache_options: { mode: 'implicit', ttl: '30m' },
      store: false, stream: true, parallel_tool_calls: true, max_output_tokens: 25000,
      include: ['reasoning.encrypted_content'] };
    expect(extractContext({ ...options, safety_identifier: 'synthetic-installation', tool_choice: 'none',
      input: [prefix, ...input] }, input)).toEqual({ input_prefix: [prefix], ...options });
  });

  it('retains server-owned classification questions and social instructions exactly', () => {
    const questions = { route: { type: 'choice', instructions: 'Exact emitted route instructions.', criteria: { work: '' } } };
    const [user] = input.slice(-1);
    expect(extractContext({ model: 'gemini-decision-2', input: user.content, questions }, [user])).toEqual({
      input_prefix: [], model: 'gemini-decision-2', questions,
    });
    expect(extractContext({ model: 'gpt-5.6-terra', input, instructions: 'Exact emitted social instructions.',
      tools: [], reasoning: { effort: 'low' } }, input)).toEqual({ input_prefix: [], model: 'gpt-5.6-terra',
      instructions: 'Exact emitted social instructions.', tools: [], reasoning: { effort: 'low' } });
  });

  it('keeps the Decider questions and privacy policy but never exports per-turn state', () => {
    const [user] = input.slice(-1);
    const context = { model: 'perplexity/pplx-decider-v1.3:free', provider: { data_collection: 'deny' },
      questions: { route: { type: 'choice', instructions: 'Classify.', criteria: { work: '' } } } };
    expect(extractContext({ ...context, state: user.content }, [user])).toEqual({ ...context, input_prefix: [] });
    expect(() => extractContext({ ...context, state: 'changed' }, [user])).toThrow('changed client input');
    expect(() => extractContext({ ...context, state: user.content, input: 'private' }, [user])).toThrow('Unrecognized');
  });

  it('never treats sampled allow_tools-dependent choice as static context', () => {
    const body = { model: 'gpt-5.6-terra', input: [prefix, ...input], tools: [{ type: 'function', name: 'synthetic_tool' }] };
    expect(extractContext({ ...body, tool_choice: 'auto' }, input))
      .toEqual(extractContext({ ...body, tool_choice: 'none' }, input));
  });

  it('rejects changed client input and unknown static fields rather than guessing', () => {
    expect(() => extractContext({ model: 'gpt-5.6-terra', input: [prefix] }, input)).toThrow('changed client input');
    expect(() => extractContext({ model: 'gpt-5.6-terra', input: [...input].reverse() }, input)).toThrow('changed client input');
    expect(() => extractContext({ model: 'gpt-5.6-terra', input, unknown_option: true }, input)).toThrow('Unrecognized outbound static field');
  });

  it('rejects a wrong emitted build before starting the controlled runtime', async () => {
    const root = await mkdtemp(join(tmpdir(), 'puri-context-build-'));
    try {
      const emitted = join(root, 'index.js');
      await writeFile(emitted, 'export default {};\n');
      await expect(exportRelayContext({ emitted, relayBuild: '0'.repeat(64), compatibilityDate: '2026-04-08' }))
        .rejects.toThrow('does not match SHA256');
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  });

  it('requires the measured runtime compatibility settings before reading any source', async () => {
    await expect(exportRelayContext({ emitted: 'not-a-bundle', compatibilityDate: '' }))
      .rejects.toThrow('compatibility date and flags explicitly');
  });
});

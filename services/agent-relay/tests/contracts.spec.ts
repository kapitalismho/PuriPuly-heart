import { readdirSync, readFileSync } from 'node:fs';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { contracts, currentProtocol, supportedProtocols } from '../src/contracts';
import relay from '../src/index';
import { workInstructions } from '../src/instructions';
import { classifierQuestions } from '../src/scope';
import { photoPolicy } from '../src/usage';
import { authHeaders, decisionResult, installationHash, responseEvents, testEnv, usageDatabase } from './fixtures';
import { authoredGuide, expectCurrentDiagnosis } from './troubleshooting';

type AppRequest = { path: string; body: { agent_protocol: number; route?: string; allow_tools?: boolean; input: Record<string, unknown>[] } };

const fixtures = new URL('./app-requests/', import.meta.url);
const recorded = new Map(readdirSync(fixtures).map((name) => {
  const protocol = /^protocol-(\d+)\.json$/.exec(name)?.[1];
  if (!protocol) throw new Error(`Unexpected app request fixture ${name}`);
  return [Number(protocol), JSON.parse(readFileSync(new URL(name, fixtures), 'utf8')) as AppRequest[]];
}));
const prompts = new URL('../prompts/agent/', import.meta.url);
const sharedPrompts = [
  authoredGuide,
  ...['system.md', 'scope.md', 'references/keys-and-costs.md', 'references/benchmark.md']
    .map((name) => readFileSync(new URL(name, prompts), 'utf8')),
].join('\n');

afterEach(() => vi.restoreAllMocks());

describe('app protocol contracts', () => {
  it('keeps a recorded app request fixture for exactly the supported protocols, including the current one', () => {
    expect(supportedProtocols).toContain(currentProtocol);
    expect([...recorded.keys()].sort((a, b) => a - b)).toEqual(supportedProtocols);
  });

  it.each(supportedProtocols)('serves recorded protocol %i app requests with that protocol contract', async (protocol) => {
    const contract = contracts.get(protocol)!;
    const names = contract.tools.map((tool) => tool.name);
    const fetch = vi.spyOn(globalThis, 'fetch').mockImplementation(async (url) => String(url).endsWith('/decisions')
      ? Response.json(decisionResult())
      : responseEvents({ object: 'response', status: 'completed', output: [] }));
    const env = testEnv();
    for (const { path, body } of recorded.get(protocol)!) {
      const response = await relay.fetch(new Request(`http://127.0.0.1${path}`, {
        method: 'POST', headers: authHeaders(), body: JSON.stringify(body),
      }), env);
      expect(response.status, `${path} ${body.route ?? ''}`).toBe(200);
      const wireBody = fetch.mock.calls.at(-1)![1]?.body as string;
      const sent = JSON.parse(wireBody);
      if (path === '/v1/classify') {
        expect(Object.keys(sent.questions)).toEqual(expect.arrayContaining(contract.contextModules.map(({ name }) => `context_${name}`)));
        expect(sent).toEqual({ model: 'perplexity/pplx-decider-v1.3:free', state: body.input[0].content,
          provider: { data_collection: 'deny' }, questions: classifierQuestions(contract) });
      } else if (body.route === 'work' || body.route === 'unclear') {
        expectCurrentDiagnosis(sent.input[0], `protocol ${protocol} ${path} ${body.route}`);
        expect(wireBody).toBe(JSON.stringify({
          model: 'gpt-5.6-terra',
          safety_identifier: installationHash,
          tools: contract.tools,
          reasoning: { effort: 'high' },
          prompt_cache_options: { mode: 'implicit', ttl: '30m' },
          input: [{
            role: 'developer',
            content: [{
              type: 'input_text',
              text: workInstructions(contract, photoPolicy().allowance),
              prompt_cache_breakpoint: { mode: 'explicit', ttl: '12h' },
            }],
          }, ...body.input],
          store: false,
          stream: true,
          parallel_tool_calls: true,
          tool_choice: body.allow_tools ? 'auto' : 'none',
          max_output_tokens: 25000,
          include: ['reasoning.encrypted_content'],
        }));
      }
      for (const item of body.input) {
        if (item.type === 'function_call') expect(names).toContain(item.name);
      }
    }
    expect(fetch).toHaveBeenCalledTimes(recorded.get(protocol)!.length);
  });

  it.each([undefined, null, 0, 3, 6, 7, 8, 9, 12, '11'])('answers unsupported protocol %j before admission or upstream', async (agent_protocol) => {
    const fetch = vi.spyOn(globalThis, 'fetch');
    const database = usageDatabase();
    for (const { path, body } of recorded.get(currentProtocol)!) {
      const response = await relay.fetch(new Request(`http://127.0.0.1${path}`, {
        method: 'POST', headers: authHeaders(), body: JSON.stringify({ ...body, agent_protocol }),
      }), { ...testEnv(), AGENT_USAGE_DB: database.db });
      expect(response.status).toBe(400);
      expect(await response.json()).toMatchObject({ error: { code: 'unsupported_agent_protocol' } });
    }
    expect(database.admission).not.toHaveBeenCalled();
    expect(fetch).not.toHaveBeenCalled();
  });

  it('keeps shared prompts limited to tools every supported protocol provides', () => {
    const all = new Set([...contracts.values()].flatMap(({ tools }) => tools.map(({ name }) => name)));
    for (const name of all) {
      if (!new RegExp(`\\b${name}\\b`).test(sharedPrompts)) continue;
      for (const [protocol, { tools }] of contracts) {
        expect(tools.map((tool) => tool.name), `${name} in shared prompts, protocol ${protocol}`).toContain(name);
      }
    }
  });
});

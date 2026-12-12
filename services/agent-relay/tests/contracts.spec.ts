import { readdirSync, readFileSync } from 'node:fs';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { contracts, currentProtocol, supportedProtocols } from '../src/contracts';
import relay from '../src/index';
import { workInstructions } from '../src/instructions';
import { classifierQuestions } from '../src/scope';
import { photoPolicy } from '../src/usage';
import { authHeaders, decisionResult, installationHash, responseEvents, testEnv } from './fixtures';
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

  it('retains protocol six meaning and selects the complete six-tool protocol seven contract', () => {
    const previous = contracts.get(6)!;
    const current = contracts.get(7)!;
    expect(previous.tools.map(({ name }) => name)).toEqual(['read_app', 'execute_app', 'propose_app']);
    expect(current.tools.map(({ name }) => name)).toEqual([
      'read_app', 'set_app', 'probe_app', 'retry_app', 'open_app', 'manage_proposal',
    ]);
    expect(current.tools.every((tool) => tool.strict === false)).toBe(true);
    const previousInstructions = workInstructions(previous, 23);
    const currentInstructions = workInstructions(current, 23);
    expect(previousInstructions).toContain(previous.executionBoundary);
    expect(previousInstructions).toContain('Explicit execute_app actions ui.accounts and ui.provider_setup');
    expect(previousInstructions).not.toContain('normal tools available on your next response');
    expect(currentInstructions).toContain(current.executionBoundary);
    expect(currentInstructions).toContain('Explicit open_app views accounts and provider_setup');
    expect(currentInstructions).toContain('independent reads still run and every call gets a result');
    expect(currentInstructions).not.toContain('{{execution_boundary}}');
    expect(currentInstructions).not.toContain('execute_app');
  });

  it.each([
    [6, 'propose_app'],
    [7, 'manage_proposal'],
    [8, 'manage_proposal'],
  ] as const)('offers DeepSeek V4.1 but not V4.0 in protocol %i', (protocol, settingsTool) => {
    const { tools } = contracts.get(protocol)!;
    expect(JSON.stringify(tools)).not.toContain('"deepseek_v4_flash"');
    const parameters = tools.find(({ name }) => name === settingsTool)?.parameters;
    expect(parameters).toHaveProperty(
      ['$defs', 'translation_model', 'enum'],
      expect.arrayContaining(['deepseek_v4_flash_41']),
    );
    expect(parameters).toHaveProperty(
      ['properties', 'changes', 'properties', 'translation.connection_history', 'properties', 'deepseek_v4_flash_41', 'enum'],
      ['managed', 'managed_china', 'openrouter', 'official_byok'],
    );
  });

  it.each([
    [6, 'propose_app', false],
    [7, 'manage_proposal', false],
    [8, 'manage_proposal', true],
  ] as const)('offers OpenRouter Korea only in compatible settings proposals (protocol %i)', (protocol, settingsTool, supportsKorea) => {
    const parameters = contracts.get(protocol)!.tools.find(({ name }) => name === settingsTool)?.parameters;
    const changes = ['properties', 'changes', 'properties'];
    const koreaChoice = supportsKorea
      ? expect.arrayContaining(['openrouter_korea'])
      : expect.not.arrayContaining(['openrouter_korea']);
    expect(parameters).toHaveProperty([...changes, 'translation.connection', 'enum'], koreaChoice);
    expect(parameters).toHaveProperty(
      [...changes, 'translation.connection_history', 'properties', 'gemma4_26b_31b', 'enum'],
      koreaChoice,
    );
  });

  it.each([[7, false], [8, false], [9, true], [10, true]] as const)('offers the chatbox format template only to compatible apps (protocol %i)', (protocol, offered) => {
    const parameters = contracts.get(protocol)!.tools.find(({ name }) => name === 'manage_proposal')?.parameters;
    const field = ['properties', 'changes', 'properties', 'chatbox.source.format'];
    if (offered) expect(parameters).toHaveProperty(field, { type: 'string' });
    else expect(parameters).not.toHaveProperty(field);
  });

  it('offers the VR compatibility setting only to apps that accept it', () => {
    const offered = (protocol: number) => contracts.get(protocol)!.tools
      .find(({ name }) => name === 'manage_proposal')?.parameters as { properties: { changes: { properties: Record<string, unknown> } } };
    expect(offered(7).properties.changes.properties).not.toHaveProperty(['overlay.vr_compatibility_mode']);
    expect(offered(8).properties.changes.properties['overlay.vr_compatibility_mode']).toEqual({ type: 'boolean' });
  });

  it.each(supportedProtocols)('offers only the compatible local ASR providers to protocol %i', (protocol) => {
    const tool = contracts.get(protocol)!.tools.find(({ name }) => name === (protocol === 6 ? 'propose_app' : 'manage_proposal'))!;
    const params = tool.parameters as { $defs: { stt_provider: { enum: string[] } } };
    const providers = params.$defs.stt_provider.enum;
    expect(providers).toContain('local_qwen_gpu');
    for (const provider of ['local_cohere_nano', 'local_cohere_gpu']) expect(providers.includes(provider)).toBe(protocol >= 9);
    for (const provider of ['local_granite', 'local_fun_asr_mlt_nano']) expect(providers.includes(provider)).toBe(protocol < 9);
    expect(providers.includes('local_kanaria_ja')).toBe(protocol >= 10);
    expect(providers.includes('local_parakeet_ja')).toBe(protocol < 10);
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

import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { delimiter, join } from 'node:path';
import { fileURLToPath } from 'node:url';

export interface TraceStep<State> {
  action: string;
  picks: Record<string, unknown>;
  state: State;
}

export interface TraceRequest {
  spec: URL;
  main: string;
  step: string;
  traces: number;
  steps: number;
}

const program = process.platform === 'win32' ? 'quint.cmd' : 'quint';
const quint = (process.env.PATH ?? process.env.Path ?? '')
  .split(delimiter)
  .map((folder) => join(folder, program))
  .find((path) => existsSync(path));

if (!quint && process.env.CI) throw new Error('Quint is not on PATH');

export const hasQuint = quint !== undefined;

function decode(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(decode);
  if (typeof value !== 'object' || value === null) return value;
  const fields = value as Record<string, unknown>;
  if ('#bigint' in fields) return Number(fields['#bigint']);
  if ('#set' in fields) return new Set((fields['#set'] as unknown[]).map(decode));
  if ('#tup' in fields) return (fields['#tup'] as unknown[]).map(decode);
  if ('#map' in fields) {
    return new Map((fields['#map'] as [unknown, unknown][]).map(([key, entry]) => [decode(key), decode(entry)]));
  }
  return Object.fromEntries(Object.entries(fields).map(([key, entry]) => [key, decode(entry)]));
}

function readTrace<State>(path: string): TraceStep<State>[] {
  const { states } = JSON.parse(readFileSync(path, 'utf8')) as { states: Record<string, unknown>[] };
  return states.map((raw) => {
    const { 'mbt::actionTaken': action, 'mbt::nondetPicks': choices, ...state } = decode(raw) as Record<string, unknown>;
    const picks = Object.fromEntries(
      Object.entries(choices as Record<string, { tag: string; value: unknown }>)
        .filter(([, choice]) => choice.tag === 'Some')
        .map(([name, choice]) => [name, choice.value]),
    );
    return { action: action as string, picks, state: state as State };
  });
}

export interface Room<World> {
  follow(step: TraceStep<World>, before: World): Promise<void>;
}

export async function followTraces<World>(request: TraceRequest, enter: (world: World) => Room<World>): Promise<void> {
  const { seed, traces } = readTraces<{ w: World }>(request);
  for (const [number, [first, ...steps]] of traces.entries()) {
    const room = enter(first.state.w);
    let before = first.state.w;
    const taken: string[] = [];
    for (const { action, picks, state } of steps) {
      taken.push(`${action} ${JSON.stringify(picks)}`);
      try {
        await room.follow({ action, picks, state: state.w }, before);
      } catch (error) {
        throw new Error(`Trace ${number} of QUINT_SEED=${seed} ${request.step} fails at step ${taken.length}\n${taken.join('\n')}`, {
          cause: error,
        });
      }
      before = state.w;
    }
  }
}

function readTraces<State>(request: TraceRequest): { seed: string; traces: TraceStep<State>[][] } {
  const saved = process.env.QUINT_TRACE;
  if (saved) return { seed: saved, traces: [readTrace<State>(saved)] };
  const seed = process.env.QUINT_SEED ?? `0x${crypto.getRandomValues(new Uint32Array(1))[0].toString(16)}`;
  const folder = mkdtempSync(join(tmpdir(), 'quint-'));
  try {
    const spec = fileURLToPath(request.spec);
    const count = process.env.QUINT_TRACES ?? String(request.traces);
    const args = [
      'run', spec, '--main', request.main, '--step', request.step, '--seed', seed, '--mbt', '--no-invariant',
      '--max-samples', count, '--n-traces', count, '--max-steps', String(request.steps),
      '--out-itf', join(folder, '{seq}.itf.json'), '--verbosity', '0',
    ];
    const windows = process.platform === 'win32';
    const quoted = windows ? args.map((argument) => `"${argument}"`) : args;
    const ran = spawnSync(windows ? `"${quint!}"` : quint!, quoted, { encoding: 'utf8', shell: windows });
    if (ran.status !== 0) throw new Error(`Quint exited with ${ran.status}\n${ran.stdout}${ran.stderr}`);
    const files = readdirSync(folder).sort((a, b) => Number.parseInt(a) - Number.parseInt(b));
    const traces = files.map((file) => readTrace<State>(join(folder, file)));
    if (traces.length === 0) throw new Error('Quint wrote no traces');
    return { seed, traces };
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
}

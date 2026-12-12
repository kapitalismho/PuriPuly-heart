import { contracts } from './contracts';
import { outOfScopeInstructions, socialInstructions, workInstructions } from './instructions';
import { isMuse, ResponseModel } from './providers';
import { RespondRequest } from './requests';
import { isRecord } from './type-guards';
import { Accounting } from './usage';

const prepared = new Map([...contracts].map(([protocol, contract]) => {
  const work = new Map<number, { instructions: string; prefix: string }>();
  const options = JSON.stringify({ tools: contract.tools, reasoning: { effort: 'high' },
    prompt_cache_options: { mode: 'implicit', ttl: '30m' } }).slice(1, -1);
  return [protocol, { tools: contract.tools, work(allowance: number) {
    let context = work.get(allowance);
    if (!context) {
      const instructions = workInstructions(contract, allowance);
      const message = { role: 'developer', content: [{ type: 'input_text', text: instructions,
        prompt_cache_breakpoint: { mode: 'explicit', ttl: '12h' } }] };
      context = { instructions, prefix: `,${options},"input":[${JSON.stringify(message)}` };
      work.set(allowance, context);
    }
    return context;
  } }];
}));

export function visibleHistory(items: Record<string, unknown>[]) {
  const history: Record<string, unknown>[] = [];
  for (const item of items) {
    if (item.type === 'configuration_update' || item.type === 'reasoning') continue;
    if (item.type === 'function_call') history.push({ type: item.type, call_id: item.call_id, name: item.name, arguments: item.arguments });
    else if (item.type === 'function_call_output') history.push({ type: item.type, call_id: item.call_id, output: item.output });
    else if (item.role === 'assistant' || item.role === 'user') {
      const content = Array.isArray(item.content) ? item.content.filter(isRecord).map((part) => part.type === 'refusal'
        ? { type: 'refusal', refusal: part.refusal } : { type: part.type, text: part.text }) : item.content;
      history.push({ role: item.role, content });
    }
  }
  return history;
}

export function responseRequest(model: ResponseModel, request: RespondRequest, a: Accounting, allowance: number) {
  const contract = prepared.get(request.agent_protocol)!;
  const brief = request.route === 'social' || request.route === 'out_of_scope';
  const briefInstructions = request.route === 'social' ? socialInstructions : outOfScopeInstructions;
  const tools = !brief && request.allow_tools && !a.finalAdmission;
  if (isMuse(model)) return JSON.stringify({ model, instructions: brief ? briefInstructions : contract.work(allowance).instructions,
    input: visibleHistory(request.input), ...(tools ? { tools: contract.tools, tool_choice: 'auto' } : {}),
    reasoning: { effort: brief ? 'low' : request.effort }, store: false, stream: true,
    provider: { data_collection: 'deny' } });
  const identity = { model, safety_identifier: a.installation };
  const options = { store: false, stream: true, parallel_tool_calls: !brief, tool_choice: tools ? 'auto' : 'none',
    max_output_tokens: 25000, include: ['reasoning.encrypted_content'] };
  if (brief) return JSON.stringify({ ...identity, instructions: briefInstructions, tools: [], reasoning: { effort: 'low' },
    input: request.input, ...options });
  return `${JSON.stringify(identity).slice(0, -1)}${contract.work(allowance).prefix}${request.input.length ? ',' : ''}${JSON.stringify(request.input).slice(1)},${JSON.stringify(options).slice(1)}`;
}

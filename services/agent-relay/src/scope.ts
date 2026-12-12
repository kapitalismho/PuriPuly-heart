import type { Contract } from './contracts';
import { classifierInstructions } from './instructions';
import { checkReceipt, configuration, DecisionModel, google } from './providers';
import { isRecord } from './type-guards';

type Questions = Record<string, { type: string; instructions: string; criteria: Record<string, string> }>;
export function classifierQuestions(contract: Contract): Questions {
  const [shared, ...sections] = classifierInstructions(contract).split('\n## ');
  const input = `${shared}\n## ${sections[0]}`;
  function question(section: string, instruction: string, choices: string[]) {
    const rules = sections.find((text) => text.startsWith(`${section}\n`));
    if (!rules) throw new Error('missing_classifier_section');
    return { type: 'choice', instructions: `${input}\n## ${rules}\n${instruction}`,
      criteria: Object.fromEntries(choices.map((choice) => [choice, ''])) };
  }
  return {
    route: question('Route', 'Classify current_message.', ['work', 'social', 'out_of_scope', 'unclear']),
    effort: question('Effort', 'Choose the reply effort.', ['medium', 'high']),
    ...Object.fromEntries(contract.contextModules.map(({ name }) => [`context_${name}`,
      question('Context modules', `Decide whether the ${name} module is needed.`, ['include', 'omit', 'unclear'])])),
    context_relation: question('Task relation', 'Classify the task relation.', ['new', 'continue', 'unclear']),
  };
}

export function decisionUsage(model: DecisionModel, result: unknown) {
  const usage = isRecord(result) && isRecord(result.usage) ? result.usage : undefined;
  return model === google && usage ? { input_tokens: usage.total_input_tokens, output_tokens: usage.total_output_tokens } : usage;
}

export const refusedAnswers = [{ name: 'route', type: 'refusal' }];

const invalidDecision = () => configuration({ stage: 'response' });

export function normalizeDecision(model: DecisionModel, questions: Questions, result: unknown) {
  if (!isRecord(result)) throw invalidDecision();
  const usage = decisionUsage(model, result);
  const selected = checkReceipt(model, result, usage);
  if (!isRecord(result.answers)) throw invalidDecision();
  if (model !== google && typeof result.model !== 'string') throw configuration();
  const identity = { requested_model: model, model: result.model ?? model, model_source: result.model ? 'response' : 'request' };
  const source = result.answers;
  const provider = model === google ? 'Google' : selected?.provider ?? (typeof result.provider === 'string' ? result.provider : undefined);
  if (Object.values(source).some((answer) => isRecord(answer) && answer.type === 'refusal')) {
    return { ...identity, selected_model: selected?.selected_model, provider, usage, answers: refusedAnswers };
  }
  if (Object.keys(source).length !== Object.keys(questions).length) throw invalidDecision();
  const answers = Object.entries(questions).map(([name, question]) => {
    const answer = source[name];
    if (!isRecord(answer) || answer.type !== 'choice' || typeof answer.choice !== 'string' || !Object.hasOwn(question.criteria, answer.choice)) {
      throw invalidDecision();
    }
    return { name, type: 'choice', choice: answer.choice };
  });
  return { ...identity, selected_model: selected?.selected_model, provider, usage, answers };
}

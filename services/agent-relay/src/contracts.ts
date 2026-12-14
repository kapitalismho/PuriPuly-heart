import appContextSource from '../prompts/agent/app-context.md?raw';
import { appTools } from './app-tools';
import { appTools as appToolsV6 } from './app-tools-v6';
import { appTools as appToolsV7 } from './app-tools-v7';
import { appTools as appToolsV8 } from './app-tools-v8';
import { appTools as appToolsV9 } from './app-tools-v9';
import { appTools as appToolsV10 } from './app-tools-v10';
import { contextModules } from './context-modules';

export type Contract = {
  tools: readonly ({ name: string } & Record<string, unknown>)[];
  contextModules: readonly { name: string; description: string }[];
  appContext: string;
  setupControls: string;
  executionBoundary: string;
};

export const currentProtocol = 11;

const flatToolContract = {
  contextModules, appContext: appContextSource,
  setupControls: 'Use retained facts before another read. Explicit open_app views accounts and provider_setup stage account or provider controls; reads never do. provider_setup also returns setup metadata. Staging is not display, user click, verification or readiness.',
  executionBoundary: '- Repair authority and batching: a repair request authorizes relevant reversible local fixes within tool permissions. When the target and safe next action are clear, do it rather than ask permission again. Batch at most four tool calls; they run in order. Independent reads may share a batch but are not one atomic snapshot. Within the current batch, approval, required user action, pending work or a failure stops subsequent potentially dependent effects; independent reads still run and every call gets a result. Reconsider after those results with the normal tools available on your next response.',
};

export const contracts: ReadonlyMap<number, Contract> = new Map([
  [6, {
    tools: appToolsV6, contextModules, appContext: appContextSource,
    setupControls: 'Use retained facts before another read. Explicit execute_app actions ui.accounts and ui.provider_setup stage account or provider controls; reads never do. ui.provider_setup also returns setup metadata. Staging is not display, user click, verification or readiness.',
    executionBoundary: '- Repair authority and batching: a repair request authorizes relevant reversible local fixes within tool permissions. When the target and safe next action are clear, do it rather than ask permission again. Batch at most four tool calls; they run in order. Independent reads may share a batch but are not one atomic snapshot. Approval, required user action, pending work or a failure stops later effects.',
  }],
  [7, { tools: appToolsV7, ...flatToolContract }],
  [8, { tools: appToolsV8, ...flatToolContract }],
  [9, { tools: appToolsV9, ...flatToolContract }],
  [10, { tools: appToolsV10, ...flatToolContract }],
  [11, { tools: appTools, ...flatToolContract }],
]);

export const supportedProtocols = [...contracts.keys()].sort((a, b) => a - b);

export function contractFor(protocol: unknown): Contract | undefined {
  return typeof protocol === 'number' ? contracts.get(protocol) : undefined;
}

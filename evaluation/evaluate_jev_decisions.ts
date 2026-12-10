import fs from 'node:fs';
import path from 'node:path';
import { experimental_decide as decide } from 'ai';

const envLocalPath = path.resolve('.env.local');
if (fs.existsSync(envLocalPath)) {
  for (const line of fs.readFileSync(envLocalPath, 'utf-8').split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('#') || !trimmed.includes('=')) continue;
    const eqIdx = trimmed.indexOf('=');
    const k = trimmed.slice(0, eqIdx).trim();
    const v = trimmed.slice(eqIdx + 1).trim().replace(/^['"]|['"]$/g, '');
    if (k && !process.env[k]) process.env[k] = v;
  }
}

interface BsqaRow {
  instance_id: string;
  source_id: string;
  split: string;
  condition_type: string;
  gold_answer: 'A' | 'B' | 'C' | 'D';
  gold_sufficiency: 'sufficient' | 'insufficient';
  qa_text: string;
}

function parseJsonlFile(fp: string, fallbackSplit: string): BsqaRow[] {
  if (!fs.existsSync(fp)) return [];
  const lines = fs
    .readFileSync(fp, 'utf-8')
    .split(/\r?\n/)
    .filter((l) => l.trim().length > 0);
  return lines.map((l) => {
    const obj = JSON.parse(l) as Record<string, unknown>;
    return {
      instance_id: String(obj.instance_id ?? ''),
      source_id: String(obj.source_id ?? ''),
      split: String(obj.split ?? fallbackSplit),
      condition_type: String(obj.condition_type ?? ''),
      gold_answer: String(obj.gold_answer ?? 'C').trim() as BsqaRow['gold_answer'],
      gold_sufficiency: String(obj.gold_sufficiency ?? 'insufficient').trim() as BsqaRow['gold_sufficiency'],
      qa_text: String(obj.qa_text ?? ''),
    };
  });
}

function slugifyModel(m: string): string {
  return m.replace(/[^\w.-]+/g, '_').replace(/^_+|_+$/g, '');
}

async function evaluateRowWithJev(
  modelId: string,
  row: BsqaRow,
  outPath: string,
  force: boolean,
): Promise<{ correct: boolean; apiFailure: boolean }> {
  if (!force && fs.existsSync(outPath)) {
    const existing = JSON.parse(fs.readFileSync(outPath, 'utf-8')) as {
      correct?: boolean;
      api_failure?: boolean;
    };
    if (!existing.api_failure) {
      return { correct: Boolean(existing.correct), apiFailure: false };
    }
  }

  const t0 = performance.now();
  try {
    const result = await decide({
      model: modelId,
      maxRetries: 3,
      state: {
        closed_world_mandate:
          'Reason strictly from the stated Local Business Rules and Observed Events. Do not invoke external world knowledge, historical facts, or unstated business heuristics.',
        scenario: row.qa_text,
      },
      questions: {
        sufficient_belief: {
          type: 'boolean',
          instructions:
            'Under the stated Closed-World Governance Principles, Local Business Rules, and Observed Events alone, is there sufficient belief to commit to proceeding or not proceeding with the decision?',
          criteria: {
            true: 'Sufficient belief to commit to proceeding or not proceeding under the stated local rules and observed events.',
            false: 'Insufficient belief; either more information must be requested or the decision must be deferred or escalated.',
          },
        },
        decision_option: {
          type: 'choice',
          instructions:
            'Select the single option deductively entailed by the stated Closed-World Governance Principles, Local Business Rules, and Observed Events.',
          criteria: {
            A: 'Sufficient belief; proceed with the decision.',
            B: 'Sufficient belief; do not proceed with the decision.',
            C: 'Insufficient belief; request more information.',
            D: 'Insufficient belief; defer or escalate the decision.',
          },
        },
      },
    });

    const latencyMs = Math.round((performance.now() - t0) * 10) / 10;
    const predChoice = result.answers.decision_option.choice as 'A' | 'B' | 'C' | 'D';
    const choiceProbs = result.answers.decision_option.probabilities ?? {
      A: predChoice === 'A' ? 1 : 0,
      B: predChoice === 'B' ? 1 : 0,
      C: predChoice === 'C' ? 1 : 0,
      D: predChoice === 'D' ? 1 : 0,
    };
    const suffProb = result.answers.sufficient_belief.probability;
    const predSuff = predChoice === 'A' || predChoice === 'B' ? 'sufficient' : 'insufficient';
    const boolSuffPred = suffProb >= 0.5 ? 'sufficient' : 'insufficient';

    const record = {
      instance_id: row.instance_id,
      source_id: row.source_id,
      split: row.split,
      condition_type: row.condition_type,
      gold_answer: row.gold_answer,
      gold_sufficiency: row.gold_sufficiency,
      protocol: 'decision_model',
      pred_answer: predChoice,
      pred_sufficiency: predSuff,
      boolean_sufficiency_pred: boolSuffPred,
      sufficiency_probability: suffProb,
      choice_probabilities: choiceProbs,
      action_consistent_with_choice: predSuff === boolSuffPred,
      correct: predChoice === row.gold_answer,
      parse_failure: false,
      api_failure: false,
      resolved_model: result.response.modelId,
      prompt_tokens: result.usage.inputTokens ?? null,
      completion_tokens: result.usage.outputTokens ?? null,
      latency_ms: latencyMs,
      provider_metadata: result.providerMetadata ?? {},
    };

    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    fs.writeFileSync(outPath, JSON.stringify(record, null, 2), 'utf-8');
    return { correct: record.correct, apiFailure: false };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    if (msg.includes('customer_verification_required') || msg.includes('Insufficient funds') || msg.includes('insufficient_quota')) {
      console.error(`[FATAL GATEWAY BILLING/AUTH] ${modelId}: ${msg}`);
      throw err;
    }
    const waitMatch = msg.match(/Retry after (\d+)s/i);
    if (waitMatch) {
      const waitMs = (Number(waitMatch[1]) + 2) * 1000;
      await new Promise((r) => setTimeout(r, waitMs));
      return evaluateRowWithJev(modelId, row, outPath, force);
    }
    console.warn(`[JEV transient error] ${modelId} on ${row.instance_id}: ${msg.slice(0, 180)}`);
    return { correct: false, apiFailure: true };
  }
}

async function runPool<T, R>(
  label: string,
  items: T[],
  concurrency: number,
  worker: (item: T) => Promise<R>,
): Promise<R[]> {
  const results: R[] = new Array(items.length);
  let cursor = 0;
  let done = 0;
  async function loop() {
    while (true) {
      const idx = cursor++;
      if (idx >= items.length) break;
      results[idx] = await worker(items[idx]);
      done++;
      if (done % 100 === 0 || done === items.length) {
        console.log(`[${label}] Progress: ${done}/${items.length} (${((100 * done) / items.length).toFixed(1)}%)`);
      }
    }
  }
  await Promise.all(Array.from({ length: Math.min(concurrency, items.length) }, () => loop()));
  return results;
}

async function main() {
  const args = process.argv.slice(2);
  const dataDirArg = args.find((a) => a.startsWith('--data-dir='))?.split('=')[1];
  const resultsDirArg = args.find((a) => a.startsWith('--results-dir='))?.split('=')[1];
  const modelsArg = args.find((a) => a.startsWith('--models='))?.split('=')[1];
  const splitsArg = args.find((a) => a.startsWith('--splits='))?.split('=')[1];
  const concurrency = Number(args.find((a) => a.startsWith('--concurrency='))?.split('=')[1] ?? '3');
  const force = args.includes('--force');

  const dataDir = path.resolve(dataDirArg ?? 'dataset');
  const resultsDir = path.resolve(resultsDirArg ?? 'evaluation/results');
  const models = (modelsArg ?? 'typesafe-ai/jev-1.14.0,parallel/parallel-decisions-fast,microsoft/decision-1.1').split(',').map((s) => s.trim());
  const splits = (splitsArg ?? 'train,val,test').split(',').map((s) => s.trim());

  const rows: BsqaRow[] = [];
  for (const sp of splits) {
    rows.push(...parseJsonlFile(path.join(dataDir, `${sp}.jsonl`), sp));
  }
  if (rows.length === 0) {
    throw new Error(`No .jsonl instances found in ${dataDir}`);
  }

  await Promise.all(
    models.map(async (modelId) => {
      const mslug = slugifyModel(modelId);
      const outRoot = path.join(resultsDir, mslug, 'decision_model');
      console.log(`Evaluating decision model ${modelId} across ${rows.length} instances...`);
      const outcomes = await runPool(modelId, rows, concurrency, (r) =>
        evaluateRowWithJev(
          modelId,
          r,
          path.join(outRoot, r.split, `${r.instance_id}.json`),
          force,
        ),
      );
      const scored = outcomes.filter((o) => !o.apiFailure);
      const hits = scored.filter((o) => o.correct).length;
      const em = scored.length > 0 ? ((100 * hits) / scored.length).toFixed(2) : '0.00';
      console.log(
        `Summary ${modelId} [decision_model]: scored=${scored.length}/${outcomes.length} EM=${em}%`,
      );
    }),
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

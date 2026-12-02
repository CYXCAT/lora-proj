"""A bounded 10-step training + independent A/B/C evaluation on one GPU."""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

RUN = 'part1_cont5_a100_20261130_c91d72'
PREVIOUS = Path('ckpt/part1_10_a100_20261130_ef82b4')
ROOT = Path('results') / RUN
CKPT = Path('ckpt') / RUN
DATA = Path('data/bamboogle_test.jsonl')


def invoke(label, args, limit):
    print(f'\n=== {label}: starting ===', flush=True)
    start = time.monotonic()
    try:
        subprocess.run(args, check=True, timeout=limit)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f'{label} exceeded {limit} seconds; stopping without overwriting other results')
    elapsed = time.monotonic() - start
    print(f'=== {label}: complete in {elapsed:.1f}s ===', flush=True)
    return round(elapsed, 1)


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def select_checkpoint(metrics):
    updates = [x for x in metrics if 'reward' in x]
    if len(updates) != 5 or [x['step'] for x in updates] != list(range(1, 6)):
        raise RuntimeError('Continued segment did not complete exactly 5 steps')
    if any(x.get('valid_traj', 0) < 0.95 or x.get('trained_trajs', 0) < 1 for x in updates):
        raise RuntimeError('Training contains invalid or no-signal steps; not proceeding to evaluation')
    wiki_total = sum(x.get('wiki_steps', 0) for x in updates)
    wiki_errors = sum(x.get('wiki_errors', 0) for x in updates)
    if not wiki_total or wiki_errors / wiki_total > 0.05:
        raise RuntimeError(f'Wikipedia search is unavailable or too unreliable: {wiki_errors}/{wiki_total}')
    if not all(math.isfinite(x.get('grad_norm', float('nan'))) and math.isfinite(x.get('lora_B_norm', float('nan'))) for x in updates):
        raise RuntimeError('Training contains nonfinite gradient or adapter weights')
    if updates[-1]['lora_B_norm'] <= 0:
        raise RuntimeError('LoRA parameters did not change')
    val = {x['step'] + 4: x['val_acc'] for x in metrics if 'val_acc' in x}
    if 5 not in val or 10 not in val:
        raise RuntimeError('Missing independent validation at steps 5 or 10')
    chosen = 10 if val[10] >= val[5] else 5
    return chosen, val, wiki_total, wiki_errors


def load_adapter(name, path):
    url = os.getenv('LLM_BASE_URL', 'http://localhost:8000/v1').removesuffix('/v1')
    response = requests.post(url + '/v1/load_lora_adapter', json={'lora_name': name, 'lora_path': str(path.resolve())}, timeout=300)
    response.raise_for_status()
    response = requests.get(url + '/v1/models', timeout=30)
    response.raise_for_status()
    if name not in [item['id'] for item in response.json()['data']]:
        raise RuntimeError('Selected adapter not registered in server model list')


def check_group(path, n, expected_mode, planner=None):
    summary = json.loads((path / 'summary.json').read_text())
    preds = read_rows(path / 'preds.jsonl')
    if summary['total'] != n or len(preds) != n or len({r['id'] for r in preds}) != n:
        raise RuntimeError(f'Incomplete or duplicated predictions in {path}')
    if summary['config']['mode'] != expected_mode or (planner is not None and summary['config']['planner'] != planner):
        raise RuntimeError(f'Unexpected configuration in {path}')
    if summary['run_errors']:
        raise RuntimeError(f'{summary["run_errors"]} whole-question failures in {path}')
    if expected_mode == 'agentflow':
        wiki = summary.get('tool_steps', {}).get('Wikipedia_Search_Tool', {})
        steps = wiki.get('steps', 0)
        if not steps or wiki.get('errors', 0) / steps > 0.05 or not wiki.get('success', 0):
            raise RuntimeError(f'Wikipedia search unhealthy in {path}: {wiki}')
    return summary, preds


def main():
    if CKPT.exists() or ROOT.exists():
        raise RuntimeError('Target checkpoint or results already exists; refusing to overwrite')
    test = read_rows(DATA)
    if len(test) != 125 or len({x['id'] for x in test}) != 125:
        raise RuntimeError('Expected 125 unique Bamboogle examples')
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], text=True).strip()
    print('Allocated GPU:', gpu, flush=True)
    if 'A100' not in gpu or '81920' not in gpu:
        raise RuntimeError('Expected A100 80GB; stopping to keep the run within the approved configuration')
    ROOT.mkdir(parents=True)
    t = {}
    t['preflight'] = invoke('Wikipedia preflight', [sys.executable, 'scripts/check_wikipedia.py'], 120)
    print('Continuing from step 5 weights with a new AdamW optimizer; optimizer and RNG state from the first run were not saved.', flush=True)
    t['training'] = invoke('5 additional training steps', [sys.executable, '-u', 'train.py', '--run', RUN,
        '--data', 'data/general_train.jsonl', '--val', 'data/general_val.jsonl',
        '--steps', '5', '--init-adapter', str(PREVIOUS / 'step_5'), '--data-offset', '80',
        '--val-n', '20', '--val-every', '5'], 3 * 3600)
    metrics = read_rows(CKPT / 'metrics.jsonl')
    chosen, val, wiki_total, wiki_errors = select_checkpoint(metrics)
    checkpoint = (CKPT / 'final') if chosen == 10 else (PREVIOUS / 'step_5')
    for filename in ('adapter_config.json', 'adapter_model.safetensors'):
        if not (checkpoint / filename).is_file():
            raise RuntimeError(f'Missing checkpoint file: {checkpoint / filename}')
    selection = {'selected_step': chosen, 'checkpoint': str(checkpoint), 'validation_accuracy': val,
                 'selection_rule': 'best accuracy on fixed 20-item validation at steps 5 and 10; ties select step 10',
                 'training_wikipedia_steps': wiki_total, 'training_wikipedia_errors': wiki_errors,
                 'continuation': 'Steps 6–10 initialize LoRA from step 5; AdamW and RNG state restarted because previous state was not saved.'}
    (ROOT / 'selection.json').write_text(json.dumps(selection, indent=2))
    print('Checkpoint selection:', json.dumps(selection), flush=True)
    load_adapter('part1_10_selected', checkpoint)
    for label, mode, planner in [('A_direct', 'direct', 'base'), ('B_agentflow', 'agentflow', 'base'),
                                 ('C_flow_grpo', 'agentflow', 'part1_10_selected')]:
        out = ROOT / label
        args = [sys.executable, '-u', 'eval.py', '--data', str(DATA), '--mode', mode,
                '--planner', planner, '--workers', '8', '--out', str(out)]
        t[label] = invoke(label, args, 2 * 3600)
        summary, _ = check_group(out, 125, mode, planner)
        print(f'Validated {label}: {summary["correct"]}/{summary["total"]}', flush=True)
    groups = {}
    summaries = {}
    for label, mode, planner in [('A_direct', 'direct', 'base'), ('B_agentflow', 'agentflow', 'base'),
                                 ('C_flow_grpo', 'agentflow', 'part1_10_selected')]:
        summary, preds = check_group(ROOT / label, 125, mode, planner)
        summaries[label] = summary
        groups[label] = {r['id']: r for r in preds}
    ids = set(groups['A_direct'])
    if any(set(x) != ids for x in groups.values()):
        raise RuntimeError('Evaluation groups have different question IDs')
    b, c = groups['B_agentflow'], groups['C_flow_grpo']
    c_only = sum(c[i]['correct'] and not b[i]['correct'] for i in ids)
    b_only = sum(b[i]['correct'] and not c[i]['correct'] for i in ids)
    discordant = c_only + b_only
    p = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(c_only, b_only) + 1)) / 2 ** discordant) if discordant else 1.0
    result = {'groups': {k: {'correct': s['correct'], 'total': s['total'], 'accuracy': s['accuracy'],
                            'tool_steps': s.get('tool_steps', {})} for k, s in summaries.items()},
              'selected_checkpoint': selection, 'seconds': t,
              'paired_bc': {'C_correct_B_wrong': c_only, 'B_correct_C_wrong': b_only, 'mcnemar_exact_p': p}}
    (ROOT / 'comparison.json').write_text(json.dumps(result, indent=2))
    print('Final comparison:', json.dumps(result, indent=2), flush=True)

if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'EXPERIMENT STOPPED: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        raise

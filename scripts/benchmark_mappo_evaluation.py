"""Benchmark CPU evaluation processes on identical historical scenarios."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from deep_rl_for_swarms.mappo_tools import resolve_checkpoint
from deep_rl_for_swarms.mappo_eval_pool import evaluate_candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint')
    parser.add_argument('--workers', nargs='+', type=int, default=[4, 8, 16, 32, 64])
    parser.add_argument('--episodes', type=int, default=96)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--output', default='logs/evaluation_process_benchmark.json')
    args = parser.parse_args()
    if args.episodes < 1 or args.episodes > 200 or args.repeats < 1 or min(args.workers) < 1:
        parser.error('Use 1..200 episodes, positive repeats and workers.')
    source = resolve_checkpoint(args.checkpoint)
    suite = json.loads(Path('test_scenarios/pursuit_58bcaab2ef_seed30000_200episodes.json').read_text())
    suite['scenarios'] = suite['scenarios'][:args.episodes]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        parser.error('Output already exists; choose a new output path.')
    result = dict(checkpoint=source['checkpoint'], episodes=args.episodes,
                  scenario_seeds=[s['seed'] for s in suite['scenarios']], results=[])
    fingerprint = None
    for repeat in range(args.repeats):
        # Reverse the second pass to reduce ordering bias.
        for workers in args.workers if repeat % 2 == 0 else reversed(args.workers):
            start = time.perf_counter()
            _, reports, active = next(iter(evaluate_candidates([source], suite, workers)))
            elapsed = time.perf_counter() - start
            signature = hashlib.sha256(json.dumps(reports, sort_keys=True).encode()).hexdigest()
            if fingerprint is None:
                fingerprint = signature
            if signature != fingerprint:
                raise RuntimeError('Scenario results differ between process counts.')
            row = dict(workers=workers, repeat=repeat, seconds=elapsed, active_seconds=active,
                       scenarios_per_second=args.episodes / elapsed, identical_results=True,
                       report_sha256=signature)
            result['results'].append(row)
            output.write_text(json.dumps(result, indent=2) + '\n')
            print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()

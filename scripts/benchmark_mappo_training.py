"""Time real short continuations, excluding first-rollout warmup and evaluation/IO."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from deep_rl_for_swarms.mappo_tools import resolve_checkpoint, resume_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint')
    parser.add_argument('--device', choices=['cpu', 'gpu'], default='cpu')
    parser.add_argument('--num-envs', type=int, default=1)
    parser.add_argument('--minibatch-steps', type=int, default=64)
    parser.add_argument('--steps', type=int, default=8192)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.steps < 4096 or args.repeats < 1:
        parser.error('Use at least 4096 steps and positive repeats.')
    source = resolve_checkpoint(args.checkpoint)
    directory = Path(source['checkpoint']).parent
    def hashes():
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir() if p.is_file()}
    before = hashes()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        parser.error('Output already exists; choose a new output path.')
    result = dict(checkpoint=source['checkpoint'], device=args.device, num_envs=args.num_envs,
                  minibatch_steps=args.minibatch_steps, rollout_steps=2048, epochs=5,
                  excluded='First rollout, evaluation and checkpoint writes', results=[])
    score = dict(mean_episode_return=0., std_episode_return=0., success_rate=0.,
                 mean_minimum_distance=1., mean_final_distance=2.)
    for repeat in range(args.repeats):
        import tensorflow as tf
        original_run = tf.Session.run
        trace_devices = []
        def traced_run(session, fetches, *run_args, **kwargs):
            trace = (not trace_devices and isinstance(fetches, (list, tuple)) and len(fetches) == 4
                     and isinstance(fetches[0], tf.Operation))
            if trace:
                metadata = tf.RunMetadata()
                kwargs.update(options=tf.RunOptions(output_partition_graphs=True), run_metadata=metadata)
            values = original_run(session, fetches, *run_args, **kwargs)
            if trace:
                trace_devices.extend(sorted({node.device for graph in metadata.partition_graphs
                                             for node in graph.node
                                             if 'MatMul' in node.op or 'Adam' in node.op}))
            return values
        with patch('deep_rl_for_swarms.rl_algo.mappo._evaluate', return_value=score), \
                patch('deep_rl_for_swarms.rl_algo.mappo._save_checkpoint', return_value=None), \
                patch.object(tf.Session, 'run', traced_run):
            run = Path(resume_training(args.checkpoint, args.steps, seed=1,
                                      log_dir=str(output.parent / 'training_bench_runs'),
                                      device=args.device, num_envs=args.num_envs,
                                      rollout_steps=2048, minibatch_steps=args.minibatch_steps,
                                      epochs=5, replay_mode='none', test=False))
        with (run / 'progress.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        seconds = float(rows[-1]['ElapsedSeconds']) - float(rows[0]['ElapsedSeconds'])
        steps = int(rows[-1]['TimestepsThisRun']) - int(rows[0]['TimestepsThisRun'])
        row = dict(repeat=repeat, seconds=seconds, measured_steps=steps,
                   steps_per_second=steps / seconds, run_dir=str(run),
                   optimizer_trace_devices=trace_devices,
                   runtime=json.loads((run / 'config.json').read_text())['runtime'])
        if args.device == 'gpu' and not any('GPU' in name.upper() for name in trace_devices):
            raise RuntimeError('No GPU optimizer/matmul operations found in the warmup trace.')
        result['results'].append(row)
        result['source_checkpoint_unchanged'] = hashes() == before
        if not result['source_checkpoint_unchanged']:
            raise RuntimeError('Source checkpoint changed.')
        output.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()

"""Run the A/C/D controls, two 1000-scene tests, and fresh 2M training in order."""

import argparse
import csv
import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from deep_rl_for_swarms.mappo_eval_pool import evaluation_workers


TASK_IDS = ['A', 'C', 'D', 'test_1804928', 'test_1954720', 'fresh_2m']


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_state(path, state):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(str(temporary), str(path))


def build_plan(root, directory, workers):
    python = sys.executable
    source = root / 'runs/20261201_191914_301097_200000steps/1454720'
    tested_run = root / 'runs/20261202_195030_975141_500000steps'
    tools = [python, '-u', '-m', 'deep_rl_for_swarms.mappo_tools']
    common = ['--additional-timesteps', '500000', '--seed', '1',
              '--rollout-steps', '2048', '--epochs', '5', '--gamma', '0.99', '--lam', '0.98', '--clip', '0.2',
              '--learning-rate-schedule', 'cosine', '--entropy-coef', '0.001',
              '--entropy-coef-schedule', 'constant', '--min-entropy-coef', '0',
              '--capture-bonus', '1', '--replay-mode', 'none',
              '--eval-interval', '50000', '--eval-episodes', '20', '--eval-seed', '10000',
              '--checkpoint-interval', '50000', '--test-interval', '0',
              '--test-seed', '30000', '--test-episodes', '200',
              '--test-scenarios', str(root / 'test_scenarios/pursuit_58bcaab2ef_seed30000_200episodes.json'),
              '--test-workers', str(workers)]
    jobs = []
    for name, batch, initial, minimum in [('A', 64, '0.00005', '0.00001'),
                                           ('C', 64, '0.00001', '0.000002'),
                                           ('D', 1024, '0.00001', '0.000002')]:
        parent = directory / name
        command = tools + ['resume', str(source)] + common + [
            '--minibatch-steps', str(batch), '--learning-rate', initial, '--min-learning-rate', minimum,
            '--log-dir', str(parent), '--note', 'Factorial {}: batch={}, cosine {}->{}, seed=1'.format(
                name, batch, initial, minimum)]
        jobs.append(dict(id=name, kind='train', command=command, run_parent=str(parent),
                         target_step=1954720, test_interval=0))
    suite = root / 'test_scenarios/pursuit_58bcaab2ef_seed40000_1000episodes.json'
    for step in (1804928, 1954720):
        checkpoint = tested_run / str(step)
        canonical = tested_run / 'test' / str(step) / 'validation_1000_seed40000'
        command = tools + ['test', str(checkpoint), '--test-seed', '40000', '--test-episodes', '1000',
                           '--test-scenarios', str(suite), '--workers', str(workers)]
        jobs.append(dict(id='test_' + str(step), kind='test', command=command,
                         canonical_report=str(canonical), step=step))
    parent = directory / 'fresh_2m'
    command = [python, '-u', '-m', 'deep_rl_for_swarms.run_multiagent_mappo',
               '--num-timesteps', '2000000', '--rollout-steps', '2048', '--epochs', '5',
               '--minibatch-steps', '1024', '--entropy-coef', '0.01', '--entropy-coef-schedule', 'cosine',
               '--min-entropy-coef', '0.001', '--learning-rate-schedule', 'cosine',
               '--learning-rate', '0.0003', '--min-learning-rate', '0.00001',
               '--seed', '1', '--capture-bonus', '1', '--replay-mode', 'none',
               '--eval-interval', '100000', '--eval-episodes', '20', '--eval-seed', '10000',
               '--checkpoint-interval', '50000', '--test-interval', '200000',
               '--test-episodes', '200', '--test-seed', '30000',
               '--test-workers', str(workers), '--log-dir', str(parent)]
    jobs.append(dict(id='fresh_2m', kind='train', command=command, run_parent=str(parent),
                     target_step=2000000, test_interval=200000))
    return jobs


def preflight(root):
    for run, step in [('20261201_191914_301097_200000steps', 1454720),
                      ('20261202_195030_975141_500000steps', 1804928),
                      ('20261202_195030_975141_500000steps', 1954720)]:
        prefix = root / 'runs' / run / str(step) / 'model'
        if not prefix.with_suffix('.index').is_file() or not list(prefix.parent.glob('model.data-*')):
            raise ValueError('Missing checkpoint: {}'.format(prefix))
    existing_b = root / 'runs/20261202_195030_975141_500000steps'
    config = read_json(existing_b / 'config.json')
    expected = dict(rollout_steps=2048, minibatch_steps=1024, epochs=5, learning_rate=.00005,
                    min_learning_rate=.00001, learning_rate_schedule='cosine',
                    entropy_coef=.001, replay_mode='none')
    if (config.get('num_timesteps') != 500000 or config.get('seed') != 1 or
            any(config['training'].get(key) != value for key, value in expected.items()) or
            not report_complete(existing_b / 'test/validation_200_seed30000', 200, 30000) or
            read_json(existing_b / 'test/validation_200_seed30000/scenarios.json') !=
            read_json(root / 'test_scenarios/pursuit_58bcaab2ef_seed30000_200episodes.json')):
        raise ValueError('Existing B must be the completed 500K, batch1024, seed1 reference run.')
    suite = root / 'test_scenarios/pursuit_58bcaab2ef_seed40000_1000episodes.json'
    baseline = root / 'runs/20261201_162630_682742_500000steps/test/1454720/validation_1000_seed40000'
    metadata = read_json(baseline / 'metadata.json')
    if (metadata.get('status') != 'complete' or metadata.get('episodes') != 1000 or
            metadata.get('seed') != 40000 or metadata.get('actions') != 'policy_mean' or
            metadata.get('max_episode_steps') != 1024 or metadata.get('capture_radius') != 1.0 or
            metadata.get('reward', {}).get('capture_bonus') != 1.0 or
            read_json(baseline / 'scenarios.json') != read_json(suite)):
        raise ValueError('Baseline must be complete and use the same 1000 scenarios.')
    return baseline


def report_complete(directory, episodes, seed):
    directory = Path(directory)
    if not (directory / 'metadata.json').is_file() or not (directory / 'summary.csv').is_file():
        return False
    metadata = read_json(directory / 'metadata.json')
    return (metadata.get('status') == 'complete' and metadata.get('episodes') == episodes
            and metadata.get('seed') == seed)


def report_row(directory, step):
    with (Path(directory) / 'summary.csv').open(encoding='utf-8-sig', newline='') as stream:
        matches = [row for row in csv.DictReader(stream) if int(row['step']) == step]
    if len(matches) != 1:
        raise ValueError('Expected one result for step {} in {}'.format(step, directory))
    return matches[0]


def finished_run(job):
    """The final manifest is written only after the last optimizer update/eval."""
    parent = Path(job['run_parent'])
    for path in sorted(parent.glob('*/checkpoints.json'), reverse=True):
        final = read_json(path).get('final', {})
        prefix = path.parent / final.get('path', 'missing')
        if (final.get('step') == job['target_step'] and Path(str(prefix) + '.index').is_file()
                and list(prefix.parent.glob(prefix.name + '.data-*'))):
            return path.parent
    return None


def run_command(command, root, log_path):
    environment = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
    with log_path.open('w', encoding='utf-8') as log:
        child = subprocess.Popen(command, cwd=str(root), env=environment, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, universal_newlines=True, encoding='utf-8',
                                 errors='replace', bufsize=1)
        try:
            for line in child.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            code = child.wait()
        except BaseException:
            if child.poll() is None:
                child.terminate()
            child.wait()
            raise
        finally:
            child.stdout.close()
    if code:
        raise RuntimeError('Command exited with code {}. See {}'.format(code, log_path))


def prepare_job_command(job, task, root, directory):
    command = list(job['command'])
    attempt = task['attempts']
    if job['kind'] == 'test':
        # Never overwrite canonical or partial reports. The evaluator validates
        # the complete protocol/scenario set before reusing a model result.
        previous = Path(task.get('report_dir') or job['canonical_report'])
        output = directory / 'reports' / '{}_attempt{}'.format(job['id'], attempt)
        command += ['--output-dir', str(output)]
        if (previous / 'metadata.json').is_file():
            command += ['--reuse-report', str(previous)]
        task['report_dir'] = str(output)
        return command
    run = finished_run(job)
    if run is not None:
        task['run_dir'] = str(run)
        canonical = run / 'test/validation_200_seed30000'
        previous = Path(task.get('report_dir') or canonical)
        if report_complete(previous, 200, 30000):
            task['report_dir'] = str(previous)
            return None
        # Training already completed; resume its post-training evaluation only.
        output = run / 'test' / 'validation_200_seed30000_retry{}'.format(attempt)
        command = [sys.executable, '-u', '-m', 'deep_rl_for_swarms.mappo_tools',
                   'test-all', str(run), '--test-seed', '30000', '--test-episodes', '200',
                   '--test-interval', str(job['test_interval']), '--workers', str(task['workers']),
                   '--output-dir', str(output)]
        if (previous / 'metadata.json').is_file():
            command += ['--reuse-report', str(previous)]
        task['report_dir'] = str(output)
    return command


def finish_job(job, task):
    if job['kind'] == 'train':
        run = finished_run(job)
        if run is None:
            raise ValueError('No complete final checkpoint for task {}'.format(job['id']))
        task['run_dir'] = str(run)
        report = task.get('report_dir') or str(run / 'test/validation_200_seed30000')
        task['report_dir'] = report
        episodes, seed = 200, 30000
    else:
        report = task['report_dir']
        episodes, seed = 1000, 40000
    if not report_complete(report, episodes, seed):
        raise ValueError('Missing complete validation report: {}'.format(report))


def write_comparison(directory, baseline, tasks):
    if not all(tasks[name]['status'] == 'complete' for name in ('test_1804928', 'test_1954720')):
        return
    reports = [(1454720, baseline)] + [(step, Path(tasks['test_' + str(step)]['report_dir']))
                                     for step in (1804928, 1954720)]
    rows = []
    for step, report in reports:
        source = report_row(report, step)
        row = {k: source[k] for k in ('step', 'episodes', 'success_count', 'success_rate',
                                      'mean_minimum_distance', 'mean_minimum_distance_failure',
                                      'mean_final_distance', 'mean_capture_steps_success')}
        row['delta_success_rate_vs_1454720'] = float(row['success_rate']) - float(rows[0]['success_rate']) if rows else 0.
        row['source_report'] = str(report / 'summary.csv')
        rows.append(row)
    output = directory / 'reports/comparison_1000_seed40000.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('\n1000-scene comparison (same seed40000 suite):', flush=True)
    for row in rows:
        print('  step {}: {}/{} = {:.1%}, delta {:+.1f} pp'.format(
            row['step'], row['success_count'], row['episodes'], float(row['success_rate']),
            row['delta_success_rate_vs_1454720'] * 100), flush=True)
    print('Comparison saved to {}'.format(output), flush=True)


def write_factorial_comparison(root, directory, tasks):
    if not all(tasks[name]['status'] == 'complete' for name in ('A', 'C', 'D')):
        return
    reference = root / 'runs/20261202_195030_975141_500000steps/test/validation_200_seed30000'
    rows = []
    for group, batch, initial, minimum in [('A', 64, .00005, .00001), ('B', 1024, .00005, .00001),
                                           ('C', 64, .00001, .000002), ('D', 1024, .00001, .000002)]:
        report = reference if group == 'B' else Path(tasks[group]['report_dir'])
        source = report_row(report, 1954720)
        row = dict(group=group, minibatch_steps=batch, learning_rate=initial, min_learning_rate=minimum)
        row.update({k: source[k] for k in ('step', 'episodes', 'success_count', 'success_rate',
                                          'mean_minimum_distance', 'mean_minimum_distance_failure',
                                          'mean_final_distance', 'mean_episode_return')})
        row['source_report'] = str(report / 'summary.csv')
        rows.append(row)
    output = directory / 'reports/factorial_final_200_seed30000.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('\nFixed 500K endpoint comparison: {}'.format(output), flush=True)
    for row in rows:
        print('  {}: {:.1%}'.format(row['group'], float(row['success_rate'])), flush=True)


def execute_suite(root, directory, state, baseline, runner=run_command):
    manifest = directory / 'state.json'
    jobs = build_plan(root, directory, state['workers'])
    for job in jobs:
        task = state['tasks'][job['id']]
        if task['status'] == 'complete':
            finish_job(job, task)
            print('SKIP completed task {}'.format(job['id']), flush=True)
            continue
        task.update(status='running', attempts=task['attempts'] + 1, workers=state['workers'],
                    started_at=datetime.datetime.now().astimezone().isoformat())
        task.pop('error', None)
        log_path = Path(state['log_directory']) / '{}_attempt{}.log'.format(job['id'], task['attempts'])
        task['log_path'] = str(log_path)
        try:
            command = prepare_job_command(job, task, root, directory)
            task['command'] = command
            write_state(manifest, state)
            print('\n=== {} ({}/{}) ===\nLog: {}'.format(job['id'], TASK_IDS.index(job['id']) + 1, len(TASK_IDS), log_path), flush=True)
            if command is not None:
                runner(command, root, log_path)
            else:
                log_path.write_text('Verified completed training and validation; no command needed.\n', encoding='utf-8')
            finish_job(job, task)
            task['status'] = 'complete'
            task['finished_at'] = datetime.datetime.now().astimezone().isoformat()
        except BaseException as error:
            task.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error))
            write_state(manifest, state)
            raise
        write_state(manifest, state)
        if job['id'] == 'D':
            write_factorial_comparison(root, directory, state['tasks'])
        if job['id'] == 'test_1954720':
            write_comparison(directory, baseline, state['tasks'])
    write_factorial_comparison(root, directory, state['tasks'])
    write_comparison(directory, baseline, state['tasks'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, help='Evaluation processes (default: up to 32 on Linux, 8 elsewhere; inherited on resume).')
    parser.add_argument('--resume', help='Existing experiment-suite directory containing state.json.')
    parser.add_argument('--dry-run', action='store_true', help='Validate inputs and print all six commands without executing.')
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    directory = None
    try:
        baseline = preflight(root)
        if args.resume:
            directory = Path(args.resume).resolve()
            state = read_json(directory / 'state.json')
            if state.get('version') != 1 or state.get('repository') != str(root):
                raise ValueError('Suite state belongs to another repository/version.')
            if args.workers is not None:
                state['workers'] = args.workers
        else:
            stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            directory = root / 'runs/experiment_suites' / stamp
            state = dict(version=1, repository=str(root), workers=evaluation_workers(args.workers),
                         log_directory=str(root / 'logs' / ('mappo_experiments_' + stamp)),
                         tasks={name: dict(status='pending', attempts=0) for name in TASK_IDS})
        if state['workers'] < 1 or (os.name == 'nt' and state['workers'] > 61):
            raise ValueError('workers must be positive (at most 61 on Windows).')
        print('Suite directory: {}'.format(directory), flush=True)
        if args.dry_run:
            for job in build_plan(root, directory, state['workers']):
                task = dict(state['tasks'][job['id']], workers=state['workers'])
                task['attempts'] += 1
                command = None if task['status'] == 'complete' else prepare_job_command(job, task, root, directory)
                print('\n{} [{}]\n{}'.format(job['id'], state['tasks'][job['id']]['status'],
                      (('& ' + ' '.join("'" + arg.replace("'", "''") + "'" for arg in command))
                       if os.name == 'nt' else ' '.join(shlex.quote(arg) for arg in command))
                      if command is not None else 'Already complete; no command needed.'))
            print('\nTests write separate reports under this suite; existing matching reports are reused. No tasks executed.')
            return 0
        directory.mkdir(parents=True, exist_ok=True)
        Path(state['log_directory']).mkdir(parents=True, exist_ok=True)
        write_state(directory / 'state.json', state)
        execute_suite(root, directory, state, baseline)
        print('\nAll six tasks completed. Results: {}'.format(directory), flush=True)
        return 0
    except KeyboardInterrupt:
        print('\nInterrupted. Use --resume with the suite directory to continue.', file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        recovery = ('Use --resume with the suite directory after resolving the error.'
                    if directory is not None and (directory / 'state.json').is_file()
                    else 'Resolve the input error, then run the command again.')
        print('\nStopped: {}\n{}'.format(error, recovery), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())

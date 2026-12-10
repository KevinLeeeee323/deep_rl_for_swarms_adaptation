"""Paired 2x2 continuation study; no formal runs are started by --dry-run."""
import argparse
import csv
from datetime import datetime
import hashlib
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
GROUPS = {'A': ('joint', 'none'), 'B': ('separate', 'none'),
          'C': ('separate', 'popart'), 'D': ('joint', 'popart')}
DEFAULT_SOURCE = 'runs/capture_bonus_experiments/bonus_10/20261203_165021_661933_500000steps/1954720'


def command(checkpoint, parent, group, seed, options):
    clipping, normalization = GROUPS[group]
    return [sys.executable, '-u', '-m', 'deep_rl_for_swarms.mappo_tools', 'resume', str(checkpoint),
            '--additional-timesteps', str(options.steps), '--seed', str(seed),
            '--device', options.device, '--num-envs', str(options.num_envs),
            '--rollout-steps', '2048', '--minibatch-steps', '64', '--epochs', '5',
            '--learning-rate', '5e-5', '--learning-rate-schedule', 'cosine', '--min-learning-rate', '1e-5',
            '--entropy-coef', '.001', '--entropy-coef-schedule', 'constant', '--min-entropy-coef', '0',
            '--gamma', '.99', '--lam', '.98', '--clip', '.2', '--capture-bonus', '10', '--replay-mode', 'none',
            '--gradient-clipping', clipping, '--value-normalization', normalization,
            '--checkpoint-interval', '50000', '--eval-interval', '50000', '--eval-episodes', '20',
            '--eval-seed', '10000', '--no-test', '--log-dir', str(parent),
            '--note', 'update ablation {} seed {}; same source, paired continuation'.format(group, seed)]


def write_csv(path, rows):
    if not rows:
        return
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(str(temporary), str(path))


def signatures(source):
    code = hashlib.sha256()
    for relative in ['scripts/run_mappo_update_ablation.py', 'deep_rl_for_swarms/rl_algo/mappo.py',
                     'deep_rl_for_swarms/mappo_value_normalization.py',
                     'deep_rl_for_swarms/run_multiagent_mappo.py', 'deep_rl_for_swarms/mappo_tools.py']:
        code.update(relative.encode())
        code.update((ROOT/relative).read_bytes())
    weights = hashlib.sha256()
    checkpoint = Path(source['checkpoint'])
    for file in sorted(checkpoint.parent.glob(checkpoint.name+'.*')):
        weights.update(file.name.encode())
        weights.update(file.read_bytes())
    weights.update((source['run_dir']/'config.json').read_bytes())
    return dict(code=code.hexdigest(), source=weights.hexdigest())


def evaluate_final(checkpoint, output, workers):
    from deep_rl_for_swarms.mappo_tools import resolve_checkpoint
    from deep_rl_for_swarms.mappo_eval_pool import evaluate_candidates
    from deep_rl_for_swarms.common.mappo_evaluation import atomic_json, load_scenarios, summarize
    source = resolve_checkpoint(checkpoint)
    suite, _ = load_scenarios(source['config']['environment_settings'], 40000, 1000,
                             ROOT/'test_scenarios/pursuit_58bcaab2ef_seed40000_1000episodes.json')
    metadata_path = output/'summary.json'
    suite_hash = hashlib.sha256(json.dumps(suite, sort_keys=True).encode()).hexdigest()
    if metadata_path.exists():
        saved = json.loads(metadata_path.read_text())
        if saved['checkpoint'] != source['checkpoint'] or saved['suite_sha256'] != suite_hash:
            raise ValueError('Existing evaluation belongs to a different model or suite.')
        with (output/'scenarios.csv').open() as stream:
            reports = list(csv.DictReader(stream))
        if [int(row['seed']) for row in reports] != list(range(40000,41000)):
            raise ValueError('Saved scenario results have incomplete or reordered seeds.')
        return saved['metrics'], reports
    output.mkdir(parents=True, exist_ok=True)
    _, reports, elapsed = next(iter(evaluate_candidates([source], suite, workers)))
    write_csv(output/'scenarios.csv', reports)
    metrics = summarize(reports)
    atomic_json(metadata_path, dict(checkpoint=source['checkpoint'], suite_sha256=suite_hash,
                                    seed=40000, episodes=1000, actions='policy_mean', device='CPU',
                                    workers=workers, elapsed_seconds=elapsed, metrics=metrics))
    return metrics, reports


def evaluate_model_roles(run, final_step, output, workers):
    """Select on 200 scenes; assess that fixed choice on 1000, alongside final."""
    from deep_rl_for_swarms.mappo_tools import resolve_checkpoint
    from deep_rl_for_swarms.common.mappo_evaluation import atomic_json
    selected = resolve_checkpoint(run, model='selected')
    final = resolve_checkpoint(run/str(final_step))
    metrics, reports = evaluate_final(final['checkpoint'], output, workers)
    roles = {'final': dict(step=final['step'], checkpoint=final['checkpoint'],
                           report=str(output), metrics=metrics)}
    scenario_reports = {'final': reports}
    if selected['checkpoint'] == final['checkpoint']:
        selected_metrics, selected_reports, selected_output = metrics, reports, output
    else:
        selected_output = output/'selected_1000'
        selected_metrics, selected_reports = evaluate_final(selected['checkpoint'], selected_output, workers)
    roles['selected'] = dict(step=selected['step'], checkpoint=selected['checkpoint'],
                             report=str(selected_output), metrics=selected_metrics)
    scenario_reports['selected'] = selected_reports
    atomic_json(output/'model_roles.json', dict(selection='200 scenarios, seed30000',
                assessment='1000 scenarios, seed40000; selected is not reselected here',
                shared_checkpoint=selected['checkpoint']==final['checkpoint'], roles=roles))
    return roles, scenario_reports


def write_comparisons(output, rows, per_seed):
    """Keep the old final tables and add explicit selected-model comparisons."""
    import numpy as np
    comparisons = []
    for role in ('final', 'selected'):
        role_rows = rows[role]
        write_csv(output/(role+'_1000.csv'), role_rows)
        comparisons.extend(role_rows)
        pairs = []
        for seed in sorted({row['seed'] for row in role_rows}):
            for control, changed in [('A','B'),('A','D'),('B','C'),('D','C'),('A','C')]:
                a = per_seed[role].get((seed, control))
                b = per_seed[role].get((seed, changed))
                if a is None or b is None:
                    continue
                if [int(r['seed']) for r in a] != [int(r['seed']) for r in b]:
                    raise ValueError('Paired comparisons require identical scenario seeds and order.')
                captured = lambda r: r['captured'] is True or r['captured'] == 'True'
                gained = sum(not captured(x) and captured(y) for x,y in zip(a,b))
                lost = sum(captured(x) and not captured(y) for x,y in zip(a,b))
                pairs.append(dict(model_role=role, seed=seed, control=control, changed=changed,
                                  gained=gained, lost=lost,
                                  difference_percentage_points=100.*(gained-lost)/len(a)))
        suffix = '' if role == 'final' else '_selected'
        write_csv(output/('paired'+suffix+'_1000.csv'), pairs)
        group_rows = []
        for group in sorted({row['group'] for row in role_rows}):
            rates = [row['success_rate'] for row in role_rows if row['group'] == group]
            group_rows.append(dict(model_role=role, group=group, seeds=len(rates),
                                   mean_success_rate=float(np.mean(rates)),
                                   std_across_training_seeds=float(np.std(rates,ddof=1)) if len(rates)>1 else '',
                                   minimum_success_rate=min(rates),maximum_success_rate=max(rates)))
        write_csv(output/('group_summary'+suffix+'_1000.csv'), group_rows)
    write_csv(output/'model_comparison_1000.csv', comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default=DEFAULT_SOURCE)
    parser.add_argument('--device', choices=['gpu', 'cpu'], default='gpu')
    parser.add_argument('--num-envs', type=int, default=8)
    parser.add_argument('--steps', type=int, default=500000)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
    parser.add_argument('--groups', nargs='+', choices=list(GROUPS), default=list(GROUPS))
    parser.add_argument('--workers', type=int, default=32)
    parser.add_argument('--output', help='Parent for a new suite (default runs/update_ablation).')
    parser.add_argument('--resume', help='Continue a suite; reuse completed training and evaluations.')
    parser.add_argument('--backfill-completed', action='store_true',
                        help='Only assess already finished runs in --resume; never start training.')
    parser.add_argument('--evaluation-workers', type=int,
                        help='Override only assessment process count, including on resume.')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    os.chdir(str(ROOT))
    if args.backfill_completed and not args.resume:
        parser.error('--backfill-completed requires --resume.')
    if args.evaluation_workers is not None and args.evaluation_workers < 1:
        parser.error('--evaluation-workers must be positive.')
    if args.steps < 1 or not 1 <= args.num_envs <= 2048 or args.workers < 1:
        parser.error('Use positive steps/workers and 1..2048 environments.')
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.groups)) != len(args.groups):
        parser.error('Seeds and groups must be unique.')
    if any(not 0 <= s <= 2**32 - 1 for s in args.seeds):
        parser.error('Seeds outside the NumPy range.')
    from deep_rl_for_swarms.mappo_tools import resolve_checkpoint
    from deep_rl_for_swarms.common.mappo_evaluation import atomic_json
    if args.resume:
        suite = Path(args.resume).resolve()
        state = json.loads((suite/'state.json').read_text())
        # Resume uses recorded options; avoid silently changing any factor.
        for name, value in state['options'].items():
            setattr(args, name, value)
        source = resolve_checkpoint(state['checkpoint'])
    else:
        source = resolve_checkpoint(args.checkpoint)
        parent = Path(args.output or 'runs/update_ablation').resolve()
        suite = parent/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        state = dict(checkpoint=source['checkpoint'], status='running', jobs={},
                     options={k: getattr(args, k) for k in
                              ['device', 'num_envs', 'steps', 'seeds', 'groups', 'workers']},
                     python=sys.executable, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                     git_commit=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip())
    if source['config']['training'].get('value_normalization', 'none') != 'none':
        parser.error('The common source must have an unnormalized critic.')
    expected = source['step'] + args.steps
    print('Suite: {}'.format(suite), flush=True)
    print('Same source step {}; each run ends at {}; {} jobs'.format(
        source['step'], expected, len(args.groups)*len(args.seeds)), flush=True)
    if args.dry_run:
        for seed in args.seeds:
            for group in args.groups:
                print(' '.join(shlex.quote(x) for x in command(
                    source['checkpoint'], suite/group/('seed'+str(seed)), group, seed, args)))
        print('After each job: select on 200 scenes; assess final and selected on the same 1000 scenes.')
        return
    signature = signatures(source)
    if args.resume and signature != state['signatures']:
        parser.error('Training code or common source changed; start a new suite.')
    state['signatures'] = signature
    if args.resume and (state['python'] != sys.executable or
            state['cuda_visible_devices'] != os.environ.get('CUDA_VISIBLE_DEVICES')):
        parser.error('Resume must use the recorded Python environment and visible GPU selection.')
    # Fail before creating any output or starting any training if GPU unavailable.
    if args.device == 'gpu' and not args.backfill_completed:
        import tensorflow as tf
        from deep_rl_for_swarms.common.tf_util import make_session
        with tf.Graph().as_default(), make_session(num_cpu=1, device='gpu') as session:
            if not tf.test.is_built_with_cuda() or not any(d.device_type == 'GPU' for d in session.list_devices()):
                raise RuntimeError('GPU unavailable; do not silently fall back to CPU.')
    suite.mkdir(parents=True, exist_ok=True)
    lock = (suite/'.lock').open('a')
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('This suite is already running in another process.')
    atomic_json(suite/'state.json', state)
    (ROOT/'logs').mkdir(exist_ok=True)
    workers = args.evaluation_workers or args.workers
    rows = {'final': [], 'selected': []}
    per_seed = {'final': {}, 'selected': {}}
    from deep_rl_for_swarms.mappo_tools import test_all_checkpoints
    try:
        evaluate_final(source['checkpoint'], suite/'reports/baseline_1000', workers)
        for seed in args.seeds:
            for group in args.groups:
                key = '{}_seed{}'.format(group, seed)
                parent = suite/group/('seed'+str(seed))
                runs = sorted(parent.glob('*/config.json'))
                if len(runs) > 1:
                    raise RuntimeError('Multiple runs under {}; resolve before resume.'.format(parent))
                if args.backfill_completed and (not runs or not (runs[0].parent/str(expected)/'model.index').is_file()):
                    print('Skipping unfinished {}'.format(key), flush=True)
                    continue
                if not runs:
                    log = ROOT/'logs'/('update_ablation_{}_{}.log'.format(suite.name, key))
                    state['jobs'][key] = dict(status='training', log=str(log))
                    atomic_json(suite/'state.json', state)
                    print('Starting {}: {}'.format(key, log), flush=True)
                    with log.open('w') as stream:
                        subprocess.run(command(source['checkpoint'], parent, group, seed, args),
                                       stdout=stream, stderr=subprocess.STDOUT, check=True)
                    runs = sorted(parent.glob('*/config.json'))
                if len(runs) != 1 or not (runs[0].parent/str(expected)/'model.index').is_file():
                    raise RuntimeError('Incomplete training in {}. Preserve/move partial run before retrying this job.'.format(parent))
                run = runs[0].parent
                config = json.loads(runs[0].read_text())
                expected_settings = dict(gradient_clipping=GROUPS[group][0], value_normalization=GROUPS[group][1],
                                         num_envs=args.num_envs, rollout_steps=2048, minibatch_steps=64, epochs=5,
                                         learning_rate=5e-5, learning_rate_schedule='cosine', min_learning_rate=1e-5,
                                         entropy_coef=.001, entropy_coef_schedule='constant', gamma=.99, lam=.98,
                                         clip=.2, replay_mode='none', eval_episodes=20, eval_seed=10000,
                                         checkpoint_interval=50000, eval_interval=50000)
                if (config['seed'] != seed or config['num_timesteps'] != args.steps or
                        config['reward']['capture_bonus'] != 10 or config['runtime']['device'] != args.device or
                        config['continuation']['source_checkpoint'] != source['checkpoint'] or
                        any(config['training'][k] != v for k,v in expected_settings.items())):
                    raise ValueError('Run settings differ from the suite: {}'.format(run))
                report = Path(state['jobs'].get(key, {}).get('report_200', run/'test/validation_200_seed30000'))
                metadata = report/'metadata.json'
                if not metadata.exists() or json.loads(metadata.read_text())['status'] != 'complete':
                    target = report if not report.exists() else run/'test'/('validation_200_retry_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
                    result = test_all_checkpoints(run, test_seed=30000, test_episodes=200, workers=workers,
                        output_dir=target, reuse_report=report if metadata.exists() else None)
                    report = Path(result['output_dir'])
                roles, reports = evaluate_model_roles(run, expected, suite/'reports'/key, workers)
                for role in ('final', 'selected'):
                    item = roles[role]
                    per_seed[role][(seed, group)] = reports[role]
                    rows[role].append(dict(group=group, seed=seed, run=str(run), model_role=role,
                        step=item['step'], checkpoint=item['checkpoint'],
                        gradient_clipping=GROUPS[group][0], value_normalization=GROUPS[group][1], **item['metrics']))
                if not args.backfill_completed:
                    write_comparisons(suite/'reports', rows, per_seed)
                previous = state['jobs'].get(key, {})
                state['jobs'][key] = dict(previous, status='complete', run=str(run), report_200=str(report),
                    success_rate_1000=roles['final']['metrics']['success_rate'],
                    selected_step=roles['selected']['step'],
                    selected_success_rate_1000=roles['selected']['metrics']['success_rate'],
                    assessment_1000=roles)
                atomic_json(suite/'state.json', state)
                print('{} complete: final {}/1000; selected step {} {}/1000 captures'.format(key,
                    roles['final']['metrics']['success_count'],roles['selected']['step'],
                    roles['selected']['metrics']['success_count']),flush=True)
        write_comparisons(suite/'reports', rows, per_seed)
        if args.backfill_completed:
            state['evaluation_status'] = 'complete_for_finished_runs'
        else:
            state['status'] = 'complete'
    except BaseException as error:
        field = 'evaluation_status' if args.backfill_completed else 'status'
        state.update({field:'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', 'error':str(error)})
        raise
    finally:
        atomic_json(suite/'state.json', state)
        lock.close()
    print('Primary selected-model results: {}'.format(suite/'reports/selected_1000.csv'),flush=True)


if __name__ == '__main__':
    main()

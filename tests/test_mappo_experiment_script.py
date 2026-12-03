"""Experiment plan, safe report reuse, failure handling and completed-task recovery."""

import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location(
    'mappo_experiment_runner', Path(__file__).resolve().parents[1] / 'scripts/run_mappo_experiments.py')
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def put_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')


def make_report(path, step, count=100, episodes=200, status='complete'):
    put_json(path / 'metadata.json', dict(status=status, episodes=episodes,
                                         seed=40000 if episodes == 1000 else 30000))
    row = dict(step=step, episodes=episodes, success_count=count, success_rate=count / episodes,
               mean_minimum_distance=1., mean_minimum_distance_failure=1.5,
               mean_final_distance=7., mean_capture_steps_success=450., mean_episode_return=-80.)
    with (path / 'summary.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def make_run(job, complete_report=False):
    path = Path(job['run_parent']) / 'fake_run'
    checkpoint = path / str(job['target_step']) / 'model'
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.with_suffix('.index').write_bytes(b'index')
    Path(str(checkpoint) + '.data-00000-of-00001').write_bytes(b'weights')
    put_json(path / 'checkpoints.json', {'final': {'step': job['target_step'],
                                                  'path': str(job['target_step']) + '/model'}})
    if complete_report:
        make_report(path / 'test/validation_200_seed30000', job['target_step'])
    return path


class ExperimentScriptTests(unittest.TestCase):
    def test_plan_has_exact_controls_tests_and_fresh_command(self):
        root, suite = Path('workspace').resolve(), Path('suite').resolve()
        jobs = runner.build_plan(root, suite, 4)
        self.assertEqual([job['id'] for job in jobs], runner.TASK_IDS)
        for job in jobs:
            self.assertEqual(job['command'][0], sys.executable)
            self.assertNotIn('powershell.exe', job['command'])
        for job, expected in zip(jobs[:3], [('64', '0.00005', '0.00001'),
                                          ('64', '0.00001', '0.000002'),
                                          ('1024', '0.00001', '0.000002')]):
            command = job['command']
            def arg(flag): return command[command.index(flag) + 1]
            self.assertEqual((arg('--minibatch-steps'), arg('--learning-rate'), arg('--min-learning-rate')), expected)
            self.assertEqual(arg('--additional-timesteps'), '500000')
            self.assertEqual(arg('--seed'), '1')
            self.assertEqual(arg('--entropy-coef'), '0.001')
            self.assertEqual(arg('--entropy-coef-schedule'), 'constant')
            self.assertEqual(arg('--replay-mode'), 'none')
            self.assertEqual(arg('--test-workers'), '4')
            self.assertIn(str(root / 'runs/20261201_191914_301097_200000steps/1454720'), command)
        for job in jobs[3:5]:
            self.assertEqual(job['command'][job['command'].index('--test-episodes') + 1], '1000')
            self.assertEqual(job['command'][job['command'].index('--test-seed') + 1], '40000')
            self.assertIn('pursuit_58bcaab2ef_seed40000_1000episodes.json', ' '.join(job['command']))
        fresh = jobs[-1]['command']
        for flag, value in [('--num-timesteps', '2000000'), ('--minibatch-steps', '1024'),
                            ('--entropy-coef', '0.01'), ('--entropy-coef-schedule', 'cosine'),
                            ('--min-entropy-coef', '0.001'), ('--test-workers', '4')]:
            self.assertEqual(fresh[fresh.index(flag) + 1], value)

    def test_test_retry_reuses_report_without_overwriting(self):
        with tempfile.TemporaryDirectory(prefix='mappo_plan_') as folder:
            root = Path(folder)
            job = runner.build_plan(root, root / 'suite', 8)[3]
            canonical = Path(job['canonical_report'])
            make_report(canonical, 1804928, 600, 1000)
            original = (canonical / 'summary.csv').read_bytes()
            task = dict(attempts=1)
            command = runner.prepare_job_command(job, task, root, root / 'suite')
            self.assertEqual(command[command.index('--reuse-report') + 1], str(canonical))
            first_output = task['report_dir']
            self.assertNotEqual(first_output, str(canonical))
            make_report(Path(first_output), 1804928, 600, 1000, 'failed')
            task['attempts'] = 2
            command = runner.prepare_job_command(job, task, root, root / 'suite')
            self.assertEqual(command[command.index('--reuse-report') + 1], first_output)
            self.assertNotEqual(task['report_dir'], first_output)
            self.assertEqual((canonical / 'summary.csv').read_bytes(), original)

    def test_training_finished_validation_failed_recovers_without_retraining_and_stops_on_error(self):
        with tempfile.TemporaryDirectory(prefix='mappo_suite_') as folder:
            root = Path(folder)
            suite = root / 'suite'
            suite.mkdir()
            logs = root / 'logs'
            logs.mkdir()
            jobs = runner.build_plan(root, suite, 1)[:2]
            state = dict(workers=1, log_directory=str(logs),
                         tasks={name: dict(status='pending', attempts=0) for name in runner.TASK_IDS})

            def fail_after_training(command, cwd, log):
                make_run(jobs[0])
                raise RuntimeError('evaluation interrupted')

            with patch.object(runner, 'build_plan', return_value=jobs):
                with self.assertRaisesRegex(RuntimeError, 'evaluation interrupted'):
                    runner.execute_suite(root, suite, state, root / 'baseline', fail_after_training)
                saved = runner.read_json(suite / 'state.json')
                self.assertEqual(saved['tasks']['A']['status'], 'failed')
                self.assertEqual(saved['tasks']['C']['status'], 'pending')
                commands = []

                def complete(command, cwd, log):
                    commands.append(command)
                    if 'test-all' in command:
                        output = Path(command[command.index('--output-dir') + 1])
                        make_report(output, 1954720)
                    else:
                        make_run(jobs[1], complete_report=True)

                runner.execute_suite(root, suite, saved, root / 'baseline', complete)
                self.assertIn('test-all', commands[0])
                self.assertNotIn('resume', commands[0])
                self.assertIn('resume', commands[1])
                self.assertEqual(saved['tasks']['A']['attempts'], 2)
                self.assertEqual(saved['tasks']['A']['status'], 'complete')
                self.assertNotIn('error', saved['tasks']['A'])
                with patch.object(runner, 'run_command', side_effect=AssertionError('unexpected work')):
                    runner.execute_suite(root, suite, saved, root / 'baseline',
                                         lambda *_: self.fail('Completed task reran'))

    def test_native_process_logs_stdout_stderr_and_reports_nonzero_exit(self):
        with tempfile.TemporaryDirectory(prefix='mappo_process_') as folder:
            root = Path(folder)
            log = root / 'process.log'
            runner.run_command([sys.executable, '-c', 'import sys; print("out"); print("warn", file=sys.stderr)'], root, log)
            self.assertIn('out', log.read_text())
            self.assertIn('warn', log.read_text())
            with self.assertRaisesRegex(RuntimeError, 'code 3'):
                runner.run_command([sys.executable, '-c', 'raise SystemExit(3)'], root, log)

    def test_comparison_uses_actual_baseline_value_and_existing_b_endpoint(self):
        with tempfile.TemporaryDirectory(prefix='mappo_comparison_') as folder:
            root = Path(folder)
            baseline = root / 'baseline'
            make_report(baseline, 1454720, 609, 1000)
            tasks = {name: dict(status='pending', attempts=0) for name in runner.TASK_IDS}
            for step, count in [(1804928, 610), (1954720, 590)]:
                report = root / str(step)
                make_report(report, step, count, 1000)
                tasks['test_' + str(step)] = dict(status='complete', report_dir=str(report))
            runner.write_comparison(root / 'suite', baseline, tasks)
            with (root / 'suite/reports/comparison_1000_seed40000.csv').open(encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertAlmostEqual(float(rows[1]['delta_success_rate_vs_1454720']), .001)
            self.assertAlmostEqual(float(rows[2]['delta_success_rate_vs_1454720']), -.019)
            for group in ('A', 'C', 'D'):
                report = root / group
                make_report(report, 1954720)
                tasks[group] = dict(status='complete', report_dir=str(report))
            existing = root / 'runs/20261202_195030_975141_500000steps/test/validation_200_seed30000'
            make_report(existing, 1954720, 115)
            runner.write_factorial_comparison(root, root / 'suite', tasks)
            with (root / 'suite/reports/factorial_final_200_seed30000.csv').open(encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row['group'] for row in rows], ['A', 'B', 'C', 'D'])
            self.assertEqual(rows[1]['success_count'], '115')


if __name__ == '__main__':
    unittest.main()

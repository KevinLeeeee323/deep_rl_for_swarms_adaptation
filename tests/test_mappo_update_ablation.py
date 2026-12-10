"""The factorial launcher must keep every non-factor setting matched."""
import argparse
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location('update_ablation',
    Path(__file__).resolve().parents[1]/'scripts/run_mappo_update_ablation.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class AblationLauncherTests(unittest.TestCase):
    def test_suite_writes_paired_reports_and_resume_does_not_retrain_completed_jobs(self):
        from deep_rl_for_swarms import mappo_tools
        with tempfile.TemporaryDirectory() as directory:
            source = dict(step=1954720, checkpoint='/source/model', config={'training':{}})

            def train_command(command, **kwargs):
                value = lambda flag: command[command.index(flag)+1]
                run = Path(value('--log-dir'))/'run'
                (run/'1954724').mkdir(parents=True)
                (run/'1954724/model.index').touch()
                training = {key: value('--'+key.replace('_','-')) for key in
                            ['gradient_clipping','value_normalization','learning_rate_schedule',
                             'entropy_coef_schedule','replay_mode']}
                for key in ['num_envs','rollout_steps','minibatch_steps','epochs','eval_episodes',
                            'eval_seed','checkpoint_interval','eval_interval']:
                    training[key] = int(value('--'+key.replace('_','-')))
                for key in ['learning_rate','min_learning_rate','entropy_coef','gamma','lam','clip']:
                    training[key] = float(value('--'+key.replace('_','-')))
                config = dict(seed=1,num_timesteps=4,training=training,reward={'capture_bonus':10},
                              runtime={'device':'cpu'}, continuation={'source_checkpoint':'/source/model'})
                (run/'config.json').write_text(json.dumps(config))

            def final_evaluation(checkpoint, output, workers):
                output.mkdir(parents=True,exist_ok=True)
                reports = [dict(seed=i,captured=True) for i in range(1000)]
                return dict(episodes=1000,success_count=1000,success_rate=1.), reports

            def checkpoint_selection(run, **kwargs):
                output = Path(kwargs['output_dir'])
                output.mkdir(parents=True)
                (output/'metadata.json').write_text(json.dumps({'status':'complete'}))
                return dict(output_dir=str(output))

            def model_roles(run, final_step, output, workers):
                output.mkdir(parents=True,exist_ok=True)
                metrics, reports = final_evaluation(run/str(final_step),output,workers)
                selected_reports = [dict(seed=i,captured=i<800) for i in range(1000)]
                return dict(final=dict(step=final_step,checkpoint=str(run/str(final_step)/'model'),
                                       report=str(output),metrics=metrics),
                            selected=dict(step=1954720,checkpoint=str(run/'1954720/model'),
                                          report=str(output/'selected_1000'),
                                          metrics=dict(episodes=1000,success_count=800,success_rate=.8))), \
                       dict(final=reports,selected=selected_reports)

            with patch.object(mappo_tools,'resolve_checkpoint',return_value=source), \
                    patch.object(MODULE,'signatures',return_value={'code':'same','source':'same'}), \
                    patch.object(MODULE,'evaluate_final',side_effect=final_evaluation), \
                    patch.object(MODULE,'evaluate_model_roles',side_effect=model_roles), \
                    patch.object(mappo_tools,'test_all_checkpoints',side_effect=checkpoint_selection), \
                    patch.object(MODULE.subprocess,'check_output',return_value=b'test-commit'), \
                    patch.object(MODULE.subprocess,'run',side_effect=train_command) as launch, \
                    patch('sys.stdout',io.StringIO()):
                args = ['ablation','--output',directory,'--device','cpu','--steps','4','--seeds','1']
                with patch('sys.argv',args): MODULE.main()
                self.assertEqual(launch.call_count,4)
                suite = next(Path(directory).iterdir())
                self.assertEqual(json.loads((suite/'state.json').read_text())['status'],'complete')
                self.assertTrue((suite/'reports/paired_1000.csv').is_file())
                self.assertTrue((suite/'reports/paired_selected_1000.csv').is_file())
                self.assertIn('0.8',(suite/'reports/selected_1000.csv').read_text())
                self.assertIn('0.8',(suite/'reports/group_summary_selected_1000.csv').read_text())
                with patch('sys.argv',['ablation','--resume',str(suite)]): MODULE.main()
                self.assertEqual(launch.call_count,4)
                # Backfill must not train a missing/partial group, or mark the
                # original interrupted suite complete merely after assessments.
                state=json.loads((suite/'state.json').read_text())
                state['status']='interrupted'
                (suite/'state.json').write_text(json.dumps(state))
                (suite/'C/seed1/run/1954724/model.index').unlink()
                with patch('sys.argv',['ablation','--resume',str(suite),'--backfill-completed',
                                       '--evaluation-workers','2']): MODULE.main()
                self.assertEqual(launch.call_count,4)
                self.assertEqual(json.loads((suite/'state.json').read_text())['status'],'interrupted')

    def test_selected_and_final_are_evaluated_once_per_distinct_checkpoint(self):
        from deep_rl_for_swarms import mappo_tools
        for selected_step in [100,200]:
            with self.subTest(selected_step=selected_step), tempfile.TemporaryDirectory() as directory:
                run=Path(directory)/'run'
                output=Path(directory)/'reports'
                def resolve(path,model='final'):
                    step=selected_step if model=='selected' else 200
                    return dict(step=step,checkpoint=str(run/str(step)/'model'))
                def evaluate(path,destination,workers):
                    destination.mkdir(parents=True,exist_ok=True)
                    return dict(success_rate=.5),[dict(seed=40000,captured=True)]
                with patch.object(mappo_tools,'resolve_checkpoint',side_effect=resolve), \
                        patch.object(MODULE,'evaluate_final',side_effect=evaluate) as assessment:
                    roles,reports=MODULE.evaluate_model_roles(run,200,output,2)
                self.assertEqual(assessment.call_count,1 if selected_step==200 else 2)
                self.assertEqual(roles['selected']['step'],selected_step)
                metadata=json.loads((output/'model_roles.json').read_text())
                self.assertEqual(metadata['shared_checkpoint'],selected_step==200)
                if selected_step==200:
                    self.assertIs(reports['selected'],reports['final'])

    def test_factorial_commands_change_only_the_two_factors(self):
        options = argparse.Namespace(steps=500000, device='gpu', num_envs=8)
        commands = {}
        for group in MODULE.GROUPS:
            command = MODULE.command('/a source/model', '/output', group, 2, options)
            self.assertIn('/a source/model', command)
            clip = command.index('--gradient-clipping')
            norm = command.index('--value-normalization')
            self.assertEqual((command[clip+1],command[norm+1]),MODULE.GROUPS[group])
            # Remove the two explicit factors and the human-readable note.
            normalized = command[:]
            for flag in ['--gradient-clipping','--value-normalization','--note']:
                index = normalized.index(flag)
                del normalized[index:index+2]
            commands[group] = normalized
        self.assertTrue(all(c == commands['A'] for c in commands.values()))

    def test_dry_run_emits_twelve_jobs_without_creating_suite(self):
        from deep_rl_for_swarms import mappo_tools
        with tempfile.TemporaryDirectory() as directory:
            output = io.StringIO()
            source = dict(step=1954720, checkpoint='/source/model', config={'training':{}})
            with patch.object(mappo_tools,'resolve_checkpoint',return_value=source), \
                    patch('sys.argv',['ablation','--dry-run','--output',directory]), \
                    patch('sys.stdout',output):
                MODULE.main()
            self.assertEqual(output.getvalue().count('--gradient-clipping'),12)
            self.assertIn('2454720',output.getvalue())
            self.assertEqual(list(Path(directory).iterdir()),[])

"""Check the Bash entry point's argument handling and failure exit status."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.name == 'posix' and shutil.which('bash'), 'Requires Bash')
class LinuxLauncherTests(unittest.TestCase):
    def test_dry_run_never_starts_python(self):
        environment = dict(os.environ, MAPPO_PYTHON='/nonexistent/python')
        result = subprocess.run(
            ['bash', str(ROOT / 'scripts/train_mappo_long.sh'), '--dry-run',
             '--num-timesteps', '16', '--log-dir', 'runs/带空格 run'],
            cwd=tempfile.gettempdir(), env=environment, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, universal_newlines=True)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn('/nonexistent/python', result.stdout)
        self.assertIn('--num-timesteps 16', result.stdout)
        self.assertNotIn('Console log:', result.stdout)

    def test_tee_preserves_training_failure_and_arguments(self):
        with tempfile.TemporaryDirectory(prefix='mappo launcher ') as folder:
            executable = Path(folder) / 'fake python'
            executable.write_text('#!/usr/bin/env bash\nprintf "arg=<%s>\\n" "$@"\nexit 7\n')
            executable.chmod(0o755)
            environment = dict(os.environ, MAPPO_PYTHON=str(executable))
            result = subprocess.run(
                ['bash', str(ROOT / 'scripts/train_mappo_long.sh'), '--log-dir', 'runs/space run'],
                cwd=folder, env=environment, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, universal_newlines=True)
            self.assertEqual(result.returncode, 7, result.stdout)
            self.assertIn('arg=<runs/space run>', result.stdout)
            log_line = next(line for line in result.stdout.splitlines() if line.startswith('Console log: '))
            log_path = ROOT / log_line[len('Console log: '):]
            self.assertEqual(log_path.parent, ROOT / 'logs')
            self.assertIn('arg=<runs/space run>', log_path.read_text())


if __name__ == '__main__':
    unittest.main()

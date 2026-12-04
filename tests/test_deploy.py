"""Synthetic control-flow evidence only, never numerical qualification."""
import contextlib
from functools import partial
import io
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import Mock, patch

from atlas_mlir import deploy as b
from atlas_mlir.deployment_link import _SCALAR_ENTRY_BYTES, _scalar_section_check
from atlascc import cli


class DeployTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.export = self.root / 'export'
        self.export.mkdir()
        self.out = self.root / 'out'

    def test_cli_real_refusals_return_failure(self):
        with contextlib.redirect_stderr(io.StringIO()) as error:
            self.assertEqual(cli.main(['deploy', str(self.export / 'missing'), '-o', str(self.out)]), 1)
            self.assertEqual(error.getvalue(), 'atlascc: EXPORT must be an export directory\n')
        with contextlib.redirect_stderr(io.StringIO()) as error:
            self.assertEqual(cli.main(['run', str(self.out)]), 1)
            self.assertIn('incomplete', error.getvalue())

    def test_console_entrypoint(self):
        metadata = tomllib.loads((Path(__file__).parents[1] / 'pyproject.toml').read_text())
        scripts = metadata['project']['scripts']
        self.assertEqual(scripts['atlascc'], 'atlascc.cli:main')
        self.assertNotIn('atlas-button', scripts)
        self.assertFalse(hasattr(b, 'main'))

    def test_cli_flags(self):
        args = ['deploy', str(self.export), '--jtag', '-o', str(self.out)]
        with patch.object(b, 'deploy') as deploy, patch.object(cli, 'deployment_preflight'), contextlib.redirect_stdout(io.StringIO()):
            for flags in ([], ['--allow-host-vector']):
                self.assertEqual(cli.main([*args, *flags]), 0)
                deploy.assert_called_with(export=str(self.export), jtag=True, out=str(self.out),
                                          allow_host_vector=bool(flags), cycles_only=False, runner_tools=cli.tools())
        for removed in (['--precision-policy', 'policy.json'], ['--clock-mhz', '500'], ['--oot']):
            with patch.object(b, 'deploy') as deploy, contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result:
                cli.main([*args, *removed])
            self.assertEqual(result.exception.code, 2)
            deploy.assert_not_called()

    def test_cycles_only_requires_selected_platform(self):
        with contextlib.redirect_stderr(io.StringIO()) as error:
            self.assertEqual(cli.main(['deploy', str(self.export), '-o', str(self.out), '--cycles-only']), 1)
        self.assertIn('cycles-only requires the staged TL100 FireSim DDR profile', error.getvalue())
        self.assertFalse(self.out.exists())

    def test_cli_refuses_host_vector_by_default(self):
        entry = 0x80000000
        code = [(entry, _SCALAR_ENTRY_BYTES + bytes.fromhex('57000002'))]  # vadd.vv v0, v0, v0

        def link(context):
            _scalar_section_check(code, entry=entry,
                                  allow_host_vector=context['settings'].get('allow_host_vector', False))

        stages = Mock()
        stages.measure.return_value = None
        stages.exact.return_value = b.Gate(self.out / 'exact.json', {})
        stages.link.side_effect = link
        deploy = partial(b.deploy, stages=stages)
        with patch.object(b, 'deploy', wraps=deploy), patch.object(b.Gate, 'verify'):
            for target, flags in (('ddr', []), ('jtag', ['--jtag'])):
                with self.subTest(target=target), contextlib.redirect_stderr(io.StringIO()) as error:
                    args = ['deploy', str(self.export), '-o', str(self.out / target), *flags]
                    self.assertEqual(cli.main(args), 1)
                    self.assertIn('host code contains OP-V vector instruction', error.getvalue())
        stages.package.assert_not_called()

    def test_public_cli_help(self):
        for args, expected in ((['--help'], ('deploy', 'run')),
                               (['deploy', '--help'], ('-o OUT', '--jtag', '--allow-host-vector')),
                               (['run', '--help'], ('--simulate',))):
            with self.subTest(args=args), contextlib.redirect_stdout(io.StringIO()) as output:
                with self.assertRaises(SystemExit) as result:
                    cli.main(args)
                self.assertEqual(result.exception.code, 0)
                for option in expected:
                    self.assertIn(option, output.getvalue())
                for option in ('--oot', '--dry-run', '--negative', '--serial', '--inputs', '--reference'):
                    self.assertNotIn(option, output.getvalue())

    def test_cli_run_flags(self):
        with patch.object(cli.run, 'execute') as run:
            for flags in ([], ['--simulate']):
                self.assertEqual(cli.main(['run', str(self.out), *flags]), 0)
                run.assert_called_with(str(self.out), simulate=bool(flags))
            for flag in ('--dry-run', '--negative', '--serial', '--inputs', '--reference', '--allow-transport'):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result:
                    cli.main(['run', str(self.out), flag])
                self.assertEqual(result.exception.code, 2)

    def test_public_deploy_refusal_is_one_diagnostic(self):
        with patch.object(b, 'deploy', side_effect=b.Refusal('runner tools missing')), contextlib.redirect_stderr(io.StringIO()) as error:
            self.assertEqual(cli.main(['deploy', str(self.export), '-o', str(self.out), '--jtag']), 1)
        self.assertEqual(error.getvalue(), 'atlascc: runner tools missing\n')

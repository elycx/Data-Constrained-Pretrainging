import importlib.util
from pathlib import Path
import tempfile
import unittest

spec=importlib.util.spec_from_file_location('pilot',Path(__file__).with_name('run.py'))
pilot=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)

class IntegrityTests(unittest.TestCase):
    def test_missing_and_truncated_data_rejected(self):
        original=pilot.OUT
        with tempfile.TemporaryDirectory() as d:
            pilot.OUT=Path(d)
            try:
                with self.assertRaises(SystemExit): pilot.validate_data()
                (pilot.OUT/'data').mkdir()
                (pilot.OUT/'data'/'train.bin').write_bytes(b'\x00')
                with self.assertRaises(SystemExit): pilot.validate_data()
                with (pilot.OUT/'data'/'train.bin').open('wb') as f:
                    f.truncate(2*(pilot.U-1))
                with self.assertRaisesRegex(SystemExit,'expected'): pilot.validate_data()
            finally: pilot.OUT=original

    def test_four_runs_pairing_and_compute(self):
        plan=pilot.manifest(4)
        self.assertEqual(plan['training_runs'],len(plan['arms'])*len(plan['seeds']))
        self.assertEqual(plan['effective_train_tokens_per_epoch']*plan['epochs'],
                         plan['optimizer_steps_per_run']*491520)
        for arm in pilot.configurations():
            cmd=pilot.command('train',arm,4)
            self.assertEqual(cmd[cmd.index('-s')+1],'0,1')
            self.assertEqual(cmd[cmd.index('-U')+1],'10')
        self.assertNotEqual(pilot.configurations()['fixed'],pilot.configurations()['transfer'])

if __name__=='__main__': unittest.main()

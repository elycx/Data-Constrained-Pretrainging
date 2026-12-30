"""CPU-only fault injection for the Linux worker's depth lock."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from microbatch import probe, RetryProbe, selected


class TestProbe(TestCase):
    def test_policy(self):
        with TemporaryDirectory() as tmp:
            home=Path(tmp)
            def check(d, fn):
                return probe(home,d,'manifest','123',fn,MemoryError)
            def fail(b):
                raise MemoryError(b)
            with self.assertRaises(RetryProbe):
                check(10,fail)
            self.assertEqual(check(10,lambda b:240//b),(24,10))
            self.assertEqual(selected(home,10,'manifest'),24)
            with self.assertRaises(ValueError):
                selected(home,10,'wrong')
            with self.assertRaises(MemoryError):
                check(10,fail)
            self.assertEqual(check(10,str),(24,'24'))
            with self.assertRaises(ZeroDivisionError):
                check(13,lambda b:1/0)
            self.assertEqual(check(13,str),(24,'24'))
            with self.assertRaises(MemoryError):
                check(14,fail)
            for _ in range(4):
                with self.assertRaises(RetryProbe):
                    check(7,fail)
            with self.assertRaises(MemoryError):
                check(7,fail)
            with self.assertRaises(RuntimeError):
                check(7,str)


if __name__=='__main__':
    main()

import unittest


class TestImports(unittest.TestCase):
    def test_package_imports(self) -> None:
        # Avoid importing heavy optional deps in environments without torch/pandas.
        import importlib.util

        self.assertIsNotNone(importlib.util.find_spec("mimic_hyper"))
        self.assertIsNotNone(importlib.util.find_spec("mimic_hyper.config"))
        self.assertIsNotNone(importlib.util.find_spec("mimic_hyper.data"))
        self.assertIsNotNone(importlib.util.find_spec("mimic_hyper.geom"))
        self.assertIsNotNone(importlib.util.find_spec("mimic_hyper.model"))
        self.assertIsNotNone(importlib.util.find_spec("mimic_hyper.train"))
        self.assertIsNotNone(importlib.util.find_spec("mimic_hyper.cli.train"))


if __name__ == "__main__":
    unittest.main()



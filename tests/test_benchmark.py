import unittest


class BenchmarkTests(unittest.TestCase):
    def test_methods_registry(self):
        from CREvaluator.benchmark import DEFAULT_SEED, get_method, list_methods

        methods = list_methods()
        self.assertEqual(
            [m.name for m in methods],
            ["RP-CRE", "CRL", "ACA", "KIP-Framework", "CEAR", "CREST", "DP-CRE"],
        )
        self.assertEqual(get_method("RPCRE").name, "RP-CRE")
        self.assertEqual(get_method("cear").seed, DEFAULT_SEED)
        self.assertIsNone(get_method("CREST").repository)
        with self.assertRaises(KeyError):
            get_method("missing")

    def test_rendering(self):
        from CREvaluator.benchmark import to_latex, to_markdown

        self.assertIn("https://github.com/thuiar/CRL/", to_markdown())
        self.assertIn(r"\url{https://github.com/kg4sci/DP-CRE/}", to_latex())
        self.assertIn("cui-etal-2021-refining", to_latex())

    def test_tools_fetch_and_command(self):
        import subprocess
        import tempfile
        from pathlib import Path

        from CREvaluator.benchmark import get_tool, list_tools

        self.assertEqual(len(list_tools()), 6)
        with self.assertRaises(KeyError):
            get_tool("CREST")
        for name in ("RP-CRE", "CRL", "ACA", "KIP-Framework", "DP-CRE"):
            t = get_tool(name)
            self.assertTrue(t.vendored)
            self.assertTrue((t.path() / t.workdir / t.entry_point).is_file(), name)
        tool = get_tool("cear")
        with tempfile.TemporaryDirectory() as tmp:
            cmd = tool.command(["--x"], seed=1, cache_dir=tmp)
            self.assertTrue(cmd[1].endswith("CEAR/main.py"))
            self.assertEqual(cmd[-2:], ["--seed", "1"])
            self.assertFalse(tool.is_fetched(tmp))
            # fetch from a local repo to avoid network access
            src = Path(tmp) / "src"
            src.mkdir()
            git = ["git", "-C", str(src)]
            subprocess.run(git + ["init", "-q"], check=True)
            (src / "main.py").write_text("print('ok')")
            subprocess.run(git + ["add", "."], check=True)
            subprocess.run(
                git + ["-c", "user.name=t", "-c", "user.email=t@t", "-c",
                       "uploadpack.allowAnySHA1InWant=true", "commit", "-qm", "x"],
                check=True)
            sha = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
            subprocess.run(git + ["config", "uploadpack.allowAnySHA1InWant", "true"], check=True)
            local = type(tool)(tool.name, str(src), sha, "main.py")
            local.fetch(Path(tmp) / "cache")
            res = local.run(cache_dir=Path(tmp) / "cache", fetch=False, capture_output=True, text=True)
            self.assertEqual(res.stdout.strip(), "ok")


if __name__ == "__main__":
    unittest.main()

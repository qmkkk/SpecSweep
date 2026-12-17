"""ESL preset and reporting contract. Synthetic rows never leave a temporary directory."""

import csv, json, sys, unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server_suite"))
import matrix as mx
import aggregate_results as ag
from worker import is_oom
from paper_esl.export_esl_tables import export


class ESL(unittest.TestCase):
    def test_scope(self):
        plan = list(mx.jobs("esl_fast"))
        self.assertEqual(
            Counter(r["phase"] for r in plan), dict(zip(mx.ESL_CORE, (308, 108, 72, 72)))
        )
        self.assertEqual(Counter(r["method"] for r in plan), dict(zip(mx.METHODS, (312, 44, 204))))
        self.assertEqual(len(set(j["run_id"] for j in plan)), 560)
        self.assertEqual(len(list(mx.jobs("esl_lhg_fast"))), 12)
        for j in plan:
            if j["method"] == mx.HY:
                self.assertEqual(j["seed"], 42)
            if j["phase"] == "esl_kway":
                self.assertEqual(
                    (j["dims"], j["irls_rounds"], j["objective"], j["balance_mode"]),
                    (24, 1, "km1", "kahypar"),
                )
            if j["phase"] == "esl_ablation":
                self.assertNotEqual(j["mode"], "full")
            if j["phase"] == "esl_weighted":
                self.assertEqual(mx.input_path(j).parent.name, "server_weighted")
                self.assertEqual(j["balance_mode"], "kahypar")

    def test_failures(self):
        self.assertTrue(is_oom(RuntimeError("CUDA out of memory.")))
        self.assertTrue(is_oom(type("OutOfMemoryError", (RuntimeError,), {})()))
        self.assertFalse(is_oom(ValueError("invalid")))
        with TemporaryDirectory(dir=".") as tmp:
            root = Path(tmp)
            plan = list(mx.jobs("smoke", [mx.SS]))
            with patch.object(mx, "OUT", root), patch.object(ag, "OUT", root), patch.object(
                ag, "FREEZE", root / "frozen"
            ), patch.object(sys, "argv", ["aggregate"]):
                mx.atomic(root / "plans" / "smoke.json", plan)
                for j, s in zip(plan, ["OOM", "TIMEOUT"]):
                    mx.atomic(mx.runfile(j), dict(j, status=s))
                with self.assertRaises(SystemExit):
                    ag.main()
                audit = json.loads((root / "frozen/audit_report.json").read_text())
                self.assertEqual((audit["oom"], audit["timeouts"], audit["verified"]), (1, 1, 0))

    def test_export(self):
        with TemporaryDirectory(dir=".") as tmp:
            root = Path(tmp)
            out = root / "out"
            self.assertEqual(export(root, out)["TitanTightHySPGainPct"], "--")
            rows = []
            for phase in mx.ESL_PHASES:
                for r in mx.jobs(phase):
                    ss = r["mode"] == "full"
                    rows.append(
                        dict(
                            r,
                            cut_size=90 if ss else 100,
                            connectivity=170 if ss else 200,
                            t_total=1,
                            wall_seconds=1 if ss else 2,
                            peak_vram_mb=10,
                            verified=True,
                            feasible_kahypar=True,
                            feasible_hyspec=True,
                            status="ok",
                        )
                    )
            with patch.object(ag, "FREEZE", root):
                ag.write_csv("verified_runs.csv", rows)
            mx.atomic(
                root / "audit_report.json",
                dict(
                    complete=True,
                    sha256={"verified_runs.csv": mx.digest(root / "verified_runs.csv")},
                ),
            )
            macros = export(root, out)
            self.assertEqual(macros["TitanLooseHySPGainPct"], "10.00")
            self.assertEqual(macros["KFourMtGainPct"], "15.00")
            self.assertEqual(macros["AblationTightAffineFMPairs"], 6)
            self.assertEqual(macros["EslVerified"], 572)
            self.assertEqual(macros["TitanTightHySPSpeedup"], "2.000")
            summary, paired, _ = ag.summarize(rows)
            self.assertEqual(len(paired), 16)
            self.assertEqual(sum(r["n"] for r in summary), 572)
            self.assertTrue(all(r["geomean_wall_speedup"] == 2 for r in paired))

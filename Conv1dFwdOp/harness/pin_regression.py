"""Fill `sha256: PENDING` regression pins in a workload's suite.yaml.

Mirrors evaluation/benchmark/suite.py::Suite.add for the regression group:
case = dict(spec, shapes=[values[k] for k in axes], distribution="random"),
data = golden.generate(case, seed)[0]; sha256(data). Existing non-PENDING pins are
left untouched (the suite loader verifies them at run time). The file is edited
textually so its hand-written layout is preserved.

Usage (from the AKO4ALL root, inside the AKO venv):
    python <this>/pin_regression.py evaluation/workloads/<workload>/suite.yaml
"""

import hashlib
import importlib
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path.cwd()))

from core.target_loader import load_workload  # noqa: E402


def main(suite_path):
    suite_path = Path(suite_path)
    text = suite_path.read_text(encoding="utf-8")
    plan = yaml.safe_load(text)
    workload = plan["workload"]
    spec = load_workload(workload)
    module = importlib.import_module(spec["golden_ref"].split(":")[0])
    axes = plan["input"]["axes"]
    digests = []
    for item in plan["suites"]["regression"]:
        if item.get("sha256") != "PENDING":
            continue
        values = dict(plan["base"], **{k: item[k] for k in axes if k in item})
        case = dict(spec, shapes=[values[k] for k in axes], distribution="random")
        data = module.generate(case, item["seed"])[0]
        digest = hashlib.sha256(data).hexdigest()
        digests.append(digest)
        print(f"{item['id']}: shapes={case['shapes']} seed={item['seed']} sha256={digest}")
    if not digests:
        print("nothing to pin")
        return
    it = iter(digests)
    new = re.sub(r"sha256: PENDING", lambda m: "sha256: " + next(it), text)
    suite_path.write_text(new, encoding="utf-8")
    # Round-trip check with the real loader.
    from evaluation.benchmark.suite import Suite

    s = Suite(workload)
    print("suite loads:", len(s.cases), "cases;", "fingerprint", s.fingerprint[:16])


if __name__ == "__main__":
    main(sys.argv[1])

"""ENG-492 (R77, R1): NemotronH's tiny model through the family suite's P1 script (tests/families/): the script runs,
two runs give the same digests, and one ulp on one stored weight moves digests. A process of its own (the
family's CPU environment is set before any kernel is imported).

Run: python tests/test_family_nemotron_h.py
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from families import base  # noqa: E402

NAME = "nemotron_h"
for _k, _v in base.cpu_env(base.FAMILIES[NAME]).items():
    os.environ.setdefault(_k, _v)


def test_p1_script_on_the_tiny_model():
    from families import cases
    return cases.check(NAME)


if __name__ == "__main__":
    from scriptmode import run
    run(globals())

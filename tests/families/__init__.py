"""Every family's tiny model and one suite over them (ENG-492: R77, R1).

    base.py     what a family's builder hands the suite: a `Driver` over its engine's own verbs
                (prefill, a decode step, a verify block, a commit, a joint pass of several lanes, the
                cache state), the registry of families, the one-ulp perturbation
    script.py   P1, the fixed script every family runs: a prefill, decode steps, a chain block and a
                rollback, a tree and a commit, two lanes in one pass; the digest of every logit row and
                of the state after it
    p1.py       P1 as a job on two trees: the script's digests on the tree before and the tree after,
                compared key by key; a missing key on either side fails (never "skipped")
    <family>.py one module a family: its tiny model built from the helpers its own tests already
                have, and its driver

The family test files keep their own builders until the suite takes them over (wave K); nothing here
edits them. A family's module may name its family; the suite's own modules name none.
"""

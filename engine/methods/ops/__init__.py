"""The op library (design D1, D48, section 3.3): one kind of layer part a file, each with what serving it needs: its
steps for a row, a block of up to 33 rows and a prompt chunk, its state, its staging columns, its commit and its
torch reference. `base.py` holds the interface, `registry.py` finds an op by name. An op takes its kernel group as an
argument where its kernels still live in a family's package (D52); shared code names no family.

This package imports no op: a description imports the ops it uses, so an op's file reaches only the families that
use it (D48)."""

"""Weight formats as strategies (design D11, D48): one format a file, each binding the existing products of its
weights for a regime, unchanged. A format holds the rule a family's `lin` applies today (its row limit, its row
kernel, the rates its kernel decodes, what a CPU tensor takes), handed in by the family's description, so one
format serves every family whose weights it holds. `base.py` holds the interface; this package imports no format."""

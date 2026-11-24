"""inclusionAI's LingSante-3.1-air-VL (`bailing_hybrid` text model) on the op library's runtime, from our EXL3 pack
(ENG-E20).

  arch.py     the registry entry: both architectures, the serving data, the generic serving object's builder
  config.py   the text config of both architectures, validated
  names.py    the tensors by upstream's names, and the loader glue on the shared pack loader
  spec.py     the serving data: the tool-call form, the reasoning close, where system messages stand
  describe.py the forward as sites on the op library, its host kernel group (the model's torch reference), the
              capabilities the serving object reads
"""

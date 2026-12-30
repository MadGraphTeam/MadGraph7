# Helicity recycling at NLO

An NLO output made with `--me_exporter=mg7` uses helicity recycling, as the
leading-order outputs do: a wavefunction that several helicities share is
computed once, and the amplitudes that vanish are skipped. The results do not
change. Two hidden run-card parameters, `True` by default, turn it off:

```text
  False = hel_recycling_real   ! real emission
  False = hel_recycling_born   ! Born and the other counterterms
```

Add the lines to `Cards/run_card.dat`, or type `set hel_recycling_real False`
when editing the cards. `update hel_recycling` adds the section of both
parameters to the card. They are independent and can change between two launches
of the same output.

- The first launch measures which amplitudes vanish at the parameters of the
  run, and compiles the matrix elements with that. This takes about one more
  compilation of each matrix element. A later launch repeats it only if the
  `param_card` or `me_frame` changed.
- A launch with `--nocompile` stops if one of these parameters is `False` and the
  matrix elements were last compiled with recycling. If it is `True` and they were
  compiled without, a warning says that it has no effect.
- The result stays right at any parameters. If an amplitude that was skipped
  turns out not to vanish, the matrix element prints a warning and uses the
  complete code.

The plain code is used, whatever the parameters say, for matrix elements with
several amplitude orders (such as `[QCD QED]` corrections or interference with
an effective operator), with parameters that run (`running.py` of the model), or
with particles of spin 3/2 or 2, and on GPU backends. The launch says how many
matrix elements are concerned. `output --hel_recycling=False` removes the
recycled code from the output.

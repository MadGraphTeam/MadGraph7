# Full-precision references of the e+ e- rows

`ee_refs.py` evaluates the analytic one-loop results of the two e+ e-
processes of the validation at 40 digits (mpmath) and writes `values.json`.
It replaces the 7-digit literature numbers, whose truncation made the report
relax its 1e-8 target to 1e-6 for these rows.

| Process | Source | c0 (Born alpha_s/(2 pi)), 10.58 GeV, m_c = 1.5 |
|---|---|---|
| `e+ e- > etac(1\|1S01) a` | Sang, Chen, arXiv:0910.4071, eqs. (32), (64): c0 = 2 C(r), r = 4 m^2/s | -5.1460587431735985 |
| `e+ e- > Jpsi(1\|3S11) etac(1\|1S01)` | Gong, Wang, arXiv:0712.4220, appendix A (K_1), converted to n_l = 3: c0 = 2 [K_1/6 + (2/3) ln 2 + 9 ln(mu/(2 m_c))] | 24.536420973905365 (mu = 2 m_c) |

- **Sang–Chen.** The formula is that of `../literature.md` (section C.1). The
  script also checks the r -> 0 limit of their eq. (33). The table in C.1 is
  mis-rounded: -2.573030 should read -2.5730294. That is why the e+ e- > eta_c
  gamma row was 2.4e-7 off.
- **Gong–Wang.** K_1(s), s = s_hat/(4 m_c^2), is transcribed from the arXiv
  TeX source of the paper (appendix A, eqs. (11)-(12): about 30 logarithms
  and real parts of dilogarithms; aln(x) = ln|x|, Li2^r(x) = Re Li2(x)). The
  conversion from their scheme (n_f = 4, charm not decoupled) to MadLoop's
  (n_l = 3) is that of `../literature.md` C.4. The result agrees with
  MadLoop's quadruple-precision value at every point, 24.536420973905, to
  1.5e-14. The K_1/6 = 11.806107 of `literature.md` C.4 is 4.6e-7 off, while
  its converted value, 12.268210, is right.

Run it with a Python that has mpmath, which `tools/tirust_env.sh`'s Python
lacks, for example on itphlies:

```sh
/nix/store/c6nxx4wpd2j84by23drfqjfwcljdws43-python3-3.13.12-env/bin/python3 -I ee_refs.py
```

It prints `ALL CHECKS PASSED` and exits 0.

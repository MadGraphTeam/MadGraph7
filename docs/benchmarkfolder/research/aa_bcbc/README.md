# a a > Bc+ B*c- at one loop against arXiv:2005.07317

An independent analytic check of a virtual with two bound states of unequal constituent masses.

Process: `a a > Bc+(1|1S01) B*c-(1|3S11) / t t~ QED=2 QCD=2 [virt=QCD]` in `loop_sm_onia-c_mass`, m_b = 4.8, m_c = 1.5 GeV, mu_R = sqrt(s),
TIRust e4f03f1 with the bridge v16. A point is (M/E, k_z/E), with M = m_b + m_c and E = sqrt(s)/2.

## Result

V/B = 2 Re(M1 M0*)/|M0|^2 per alpha_s, summed over the polarisations, five flavours. MadLoop runs in its default mode (double precision).

| M/E | k_z/E | sqrt(s) [GeV] | MadLoop | arXiv:2005.07317 | rel. diff. |
|---|---|---|---|---|---|
| 0.4 | 0.3 | 31.5 | 1.0720443012086 | 1.0720443012082 | 3.4e-13 |
| 0.4 | 0.0 | 31.5 | 9.9746409063605 | 9.9746409062917 | 6.9e-12 |
| 0.4 | 0.7 | 31.5 | 1.8417968348135 | 1.8417968348091 | 2.4e-12 |
| 0.7 | 0.2 | 18.0 | 0.9880670222954 | 0.9880670222948 | 6.7e-13 |
| 0.2 | 0.5 | 63.0 | 1.1759463808336 | 1.1759463808290 | 3.9e-12 |
| 0.6 | -0.5 | 21.0 | 1.2754779102782 | 1.2754779102764 | 1.4e-12 |

- **Agreement:** 6.9e-12 or better. Every point is stable (code 213).
- **Poles:** the process has none (two colour singlets, no coloured external leg). MadLoop's 1/eps is below 1.7e-10 and its 1/eps^2 below 7.4e-15,
  per Born alpha_s/(2 pi).
- **Boost** of velocity 0.6 in a generic direction: the finite part changes by at most 1.2e-10.
- **Renormalisation scale:** from mu_R to 2 mu_R the finite part moves by beta_0 ln 4 with three flavours, to 1.8e-12.
- **Quadruple precision** (CTModeRun 4) agrees with double precision to 6.3e-12 at five points. At (0.2, 0.5) TIRust refuses integrals; MadLoop flags the
  point (code 420) and its finite part is then 1.6% off. Four points boosted along z by y = 1.2 are refused as well, with the finite part up to
  32% off. In the onia_fks build, on another platform, (0.4, 0.7) is refused too. The refused calls were kept outside the repository
  (`references/tirust_traces/aa_bcbc_qp_e4f03f1`): the identity between the propagators of a box holds to 1.2e-32 to 2.9e-31, and TIRust's limit is 1.2e-32.

## Where the reference comes from

The paper's values are those of the onia_fks session (2027-01-01): the ancillary amplitudes of the paper, with the scalar integrals from
OneLOop 3.6 in quadruple precision. They were not recomputed here, and the paper's files are not in this repository. That session's own
MadLoop results agree with those below to 1.1e-11.

Two conventions:
- The paper's files contain ln(pi^2 mu^2) where ln mu^2 is meant. Read literally, every point would differ by the same constant,
  -(beta_0/2) ln pi^2 alpha_s/pi = -8.7763 alpha_s/pi with five flavours.
- MadGraph decouples b and c (three flavours), the paper has five MS-bar flavours. For alpha_s^2 in the Born,
  V/B(5) = V/B(3) - (1/3) (alpha_s/pi) [ln mu^2/m_b^2 + ln mu^2/m_c^2].

## What it does not test

The photons couple to quarks only. So this check does not cover the diagrams in which a gluon attaches to an external gluon, and it says
nothing direct about g g > Bc+ B*c- or q q~ > Bc+ B*c-.

## Rerun

```bash
source tools/tirust_env.sh
python3 docs/benchmarkfolder/research/aa_bcbc/aa_bcbc.py --work WORKDIR --json docs/benchmarkfolder/research/aa_bcbc/data/aa_bcbc.json
```

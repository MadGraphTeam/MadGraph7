// SPDX-License-Identifier: 0BSD

use super::*;
use crate::loop_v2::plan::KernelTerm;

/// A kernel of `terms` monomials of degree up to 5 over `inputs` lanes,
/// with constants and inputs from a fixed xorshift stream (signed,
/// spread over a few binades).
fn case(terms: usize, inputs: usize) -> (Vec<KernelTerm>, Vec<Complex<f64>>, Vec<f64>) {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let value = |next: &mut dyn FnMut() -> u64| {
        let r = next();
        let mantissa = (r >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
        mantissa * f64::powi(2.0, (r % 7) as i32 - 3)
    };
    let constants = (0..terms)
        .map(|_| Complex::new(value(&mut next), value(&mut next)))
        .collect();
    let kernel = (0..terms)
        .map(|t| KernelTerm {
            constant: t,
            monomial: (0..1 + next() % 4)
                .map(|_| ((next() % inputs as u64) as usize, 1 + (next() % 2) as u32))
                .collect(),
        })
        .collect();
    let x = (0..inputs * 16).map(|_| value(&mut next)).collect();
    (kernel, constants, x)
}

#[test]
fn wide_closure_kernels_are_bitwise_the_baseline() {
    let (kernel, constants, x) = case(72, 24);
    let layout: Vec<TermInput> = (0..24)
        .map(|i| {
            if i % 4 == 0 {
                TermInput::Momentum {
                    slot: i / 4,
                    mu: i % 4,
                }
            } else {
                TermInput::Current {
                    slot: i / 4,
                    component: i % 4,
                }
            }
        })
        .collect();
    let ck = CompiledKernel::build(&kernel, &layout);
    let out_reg = ck.output.expect("non-empty kernel") as usize;
    let n_real = ck.real_inputs.len() + ck.real_ops.len();
    let n_cplx = ck.cplx_inputs.len() + ck.cplx_ops.len();
    let mut real_regs = vec![[0.0_f64; 8]; n_real];
    let mut cplx_re_in = vec![[0.0_f64; 8]; n_cplx];
    let mut cplx_im_in = vec![[0.0_f64; 8]; n_cplx];
    let mut ri = 0;
    let mut ci = 0;
    for (idx, inp) in layout.iter().enumerate() {
        match inp {
            TermInput::Momentum { .. } => {
                for l in 0..8 {
                    real_regs[ri][l] = x[idx * 16 + l];
                }
                ri += 1;
            }
            TermInput::Current { .. } => {
                for l in 0..8 {
                    cplx_re_in[ci][l] = x[idx * 16 + l];
                    cplx_im_in[ci][l] = x[idx * 16 + 8 + l];
                }
                ci += 1;
            }
        }
    }
    eval_dag_real::<f64, 8>(&ck.real_ops, &mut real_regs, ck.real_inputs.len());
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn eval_avx512(
        ops: &[DagCplxOp],
        constants: &[Complex<f64>],
        real_regs: &[[f64; 8]],
        re: &mut [[f64; 8]],
        im: &mut [[f64; 8]],
        base: usize,
    ) {
        eval_dag_cplx::<f64, 8>(ops, constants, real_regs, re, im, base);
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn eval_avx2(
        ops: &[DagCplxOp],
        constants: &[Complex<f64>],
        real_regs: &[[f64; 8]],
        re: &mut [[f64; 8]],
        im: &mut [[f64; 8]],
        base: usize,
    ) {
        eval_dag_cplx::<f64, 8>(ops, constants, real_regs, re, im, base);
    }
    let run = |mode: super::super::kernels::Simd| -> ([u64; 8], [u64; 8]) {
        let mut re = cplx_re_in.clone();
        let mut im = cplx_im_in.clone();
        match mode {
            #[cfg(target_arch = "x86_64")]
            super::super::kernels::Simd::Avx512 => unsafe {
                eval_avx512(
                    &ck.cplx_ops,
                    &constants,
                    &real_regs,
                    &mut re,
                    &mut im,
                    ck.cplx_inputs.len(),
                );
            },
            #[cfg(target_arch = "x86_64")]
            super::super::kernels::Simd::Avx2 => unsafe {
                eval_avx2(
                    &ck.cplx_ops,
                    &constants,
                    &real_regs,
                    &mut re,
                    &mut im,
                    ck.cplx_inputs.len(),
                );
            },
            _ => {
                eval_dag_cplx::<f64, 8>(
                    &ck.cplx_ops,
                    &constants,
                    &real_regs,
                    &mut re,
                    &mut im,
                    ck.cplx_inputs.len(),
                );
            }
        }
        (re[out_reg].map(f64::to_bits), im[out_reg].map(f64::to_bits))
    };
    let baseline = run(super::super::kernels::Simd::Baseline);
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            assert_eq!(run(super::super::kernels::Simd::Avx2), baseline);
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            assert_eq!(run(super::super::kernels::Simd::Avx512), baseline);
        }
    }
    // Each lane agrees with scalar direct polynomial evaluation.
    for lane in 0..8 {
        let mut value = Complex::new(0.0, 0.0);
        for term in &kernel {
            let mut product = constants[term.constant];
            for &(input, power) in &term.monomial {
                let factor = match layout[input] {
                    TermInput::Momentum { .. } => Complex::new(x[input * 16 + lane], 0.0),
                    TermInput::Current { .. } => {
                        Complex::new(x[input * 16 + lane], x[input * 16 + 8 + lane])
                    }
                };
                for _ in 0..power {
                    product *= factor;
                }
            }
            value += product;
        }
        let got_re = f64::from_bits(baseline.0[lane]);
        let got_im = f64::from_bits(baseline.1[lane]);
        let scale = value.re.abs().max(value.im.abs()).max(1e-12);
        assert!(
            (got_re - value.re).abs() <= 1e-12 * scale
                && (got_im - value.im).abs() <= 1e-12 * scale,
            "lane {lane}: got ({got_re}, {got_im}) vs ({}, {})",
            value.re,
            value.im
        );
    }
}

#[test]
fn squared_metric_dense_and_sparse_match_scalar_and_simd_widths() {
    let comp = 10usize;
    let mut entries: Vec<MetricCell> = Vec::new();
    for l in 0..comp {
        for r in 0..comp {
            let v = Rational::from(((l + 1) * (r + 1) % 7) as i64 - 3);
            if !v.is_zero() {
                entries.push((0, l, r, [v, Rational::from(0)]));
            }
        }
    }
    let dense = SquaredMetric::build(1, comp, &entries, &0.0_f64).unwrap();
    assert!(matches!(dense, SquaredMetric::RealSymmetricDense { .. }));
    let mut bra = vec![Vec::new(); 3];
    for p in 0..3 {
        for r in 0..4 {
            for c in 0..comp {
                bra[p].push(Complex::new(
                    ((p * 17 + r * 5 + c) as f64) * 0.1 - 0.5,
                    ((p * 11 + r * 3 + c * 2) as f64) * 0.07 - 0.3,
                ));
            }
        }
    }
    let live: Vec<(usize, usize)> = (0..3).flat_map(|p| (0..4).map(move |r| (p, r))).collect();
    let mut got = vec![vec![0.0_f64; 1]; 3];
    dense.accumulate_batch(&bra, &bra, true, comp, &live, &mut got, &0.0_f64);
    for p in 0..3 {
        let mut expected = 0.0_f64;
        for r in 0..4 {
            let row = &bra[p][r * comp..(r + 1) * comp];
            for &(_, l, rr, ref val) in &entries {
                let m = cast(&0.0_f64, &val[0]);
                expected += (row[l].conj() * Complex::new(m, 0.0) * row[rr]).re;
            }
        }
        assert!(
            (got[p][0] - expected).abs() <= 1e-12 * expected.abs().max(1.0),
            "point {p}: got {} vs {expected}",
            got[p][0]
        );
    }
}

#[test]
fn lane_runs_cover_the_batch_in_the_fewest_chunks() {
    for points in 0..40 {
        let runs = lane_runs(points);
        let mut next = 0;
        let mut chunks = 0;
        for &(first, count, lanes) in &runs {
            assert_eq!(first, next);
            assert!(
                count > 0 && lanes.is_power_of_two() && lanes <= 8,
                "{runs:?}"
            );
            next += count;
            chunks += count.div_ceil(lanes);
        }
        assert_eq!(next, points);
        assert_eq!(chunks, points.div_ceil(8), "{points}: {runs:?}");
    }
    assert_eq!(lane_runs(9), vec![(0, 8, 8), (8, 1, 1)]);
    assert_eq!(lane_runs(11), vec![(0, 8, 8), (8, 3, 4)]);
    assert_eq!(lane_runs(7), vec![(0, 7, 8)]);
    assert_eq!(lane_runs(16), vec![(0, 16, 8)]);
}

#[test]
fn carrier_values_read_exactly() {
    // A derived mass is bound to its carrier value's exact rational (its
    // square is the legs' invariant): every carrier reads back exactly.
    let third = parse_rational("1/3").unwrap();
    let double = cast(&0.0_f64, &third);
    assert_eq!(cast(&0.0_f64, &double.exact().unwrap()), double);
    assert_ne!(double.exact().unwrap(), third);
    let pair = cast(&DoubleFloat::from(0.0), &third);
    let parts = pair.into_inner();
    assert_ne!(parts.lo(), 0.0);
    assert_ne!(pair.exact().unwrap(), parts.hi().exact().unwrap());
    assert_eq!(cast(&DoubleFloat::from(0.0), &pair.exact().unwrap()), pair);
    let zero = Float::with_val(200, 0);
    let float = cast(&zero, &third);
    assert_eq!(cast(&zero, &float.exact().unwrap()), float);
    assert!(f64::NAN.exact().is_err());
}

#[test]
fn plan_masses_read_inputs_or_outputs() {
    // A plan mass is massless, an external parameter's index or
    // `["output", o]`, a derived mass (`load_parameters` checks the tag, the
    // output and that it is in `positive`).
    let masses: Vec<Option<MassFile>> =
        serde_json::from_str(r#"[null, 2, ["output", 5]]"#).unwrap();
    assert!(masses[0].is_none());
    assert!(matches!(masses[1], Some(MassFile::Input(2))));
    assert!(matches!(&masses[2], Some(MassFile::Output(tag, 5)) if tag == "output"));
}

#[test]
fn complex_mass_master_guard_refuses_widths_below_1e150_of_the_mass() {
    // M^2 - i M Gamma at M = 91: a physical width and a zero width pass, 0 <
    // |Im| / Re < 1e-150 refuses.
    let re = Rational::from(8281);
    let physical = Rational::from((-227, 1));
    let tiny = Rational::from((-1, 1)) / Rational::from(10).pow(160);
    assert!(require_complex_mass_master(0, &re, &physical).is_ok());
    assert!(require_complex_mass_master(1, &re, &Rational::from(0)).is_ok());
    let error = require_complex_mass_master(3, &re, &tiny).unwrap_err();
    assert_eq!(error.kind(), crate::RusticolErrorKind::ModelParameter);
    let text = error.to_string();
    assert!(
        text.starts_with(
            "complex-mass-master: the complex pole mass m = 91.000000 (m^2 = 8.281e3 \
             -1e-160 i; loop mass 3)"
        ),
        "{text}"
    );
}

#[test]
fn the_complex_mass_master_guard_is_double_double_only() {
    assert!(<DoubleFloat as TreeCarrier>::COMPLEX_MASS_MASTER_GUARD);
    assert!(!<f64 as TreeCarrier>::COMPLEX_MASS_MASTER_GUARD);
    assert!(!<Float as TreeCarrier>::COMPLEX_MASS_MASTER_GUARD);
}

#[test]
fn a_plane_takes_the_exact_side_of_a_cut() {
    // sqrt(-x) through the plane: SymJIT negates a real into a -0
    // imaginary part where Symbolica's evaluator (and exact arithmetic) has
    // +0; the translation canonicalises a cut argument's zero
    // (`symjit_plane::canonical_cut_row`), so on the cut (x > 0) and off it
    // the plane equals the exact evaluator, at -O2 and level 0, with no
    // run-time check (M-SM MS-MASTERS).
    use symbolica::atom::AtomCore;
    let _unlock = crate::licence::unlock();
    let x = symbolica::parse!("pyamplicol_trees_tests::x");
    let evaluator = symbolica::parse!("sqrt(-pyamplicol_trees_tests::x)")
        .evaluator(&[x])
        .build()
        .expect("an evaluator");
    let binary64 = evaluator.map_coeff(&|r| Complex::new(r.re.to_f64(), r.im.to_f64()));
    let mut exact = Kernel::Exact(RowEvaluator::new(binary64.clone()));
    for level in [2, 0] {
        let (bytes, inputs, outputs) =
            crate::engine::compile_symbolica_evaluator_to_plane_application_bytes(
                &binary64, level, false,
            )
            .expect("a plane application");
        let mut plane = Kernel::Plane(Box::new(
            BinaryPlane::load(&bytes, (inputs, outputs)).expect("loads"),
        ));
        for x in [-4.0, 4.0] {
            let input = [Complex::new(x, 0.0); 2];
            let rows = |kernel: &mut Kernel<f64>| {
                let mut rows = [Complex::new(0.0, 0.0); 2];
                kernel.evaluate_batch(&input, &mut rows, 2).expect("runs");
                rows
            };
            let (got, expected) = (rows(&mut plane), rows(&mut exact));
            assert_eq!(got, expected, "x = {x}, level {level}");
            assert!(x < 0.0 || got[0].im > 0.0, "x = {x}: +i sqrt(x)");
        }
    }
}

#[test]
fn scale_dependent_shared_outputs_are_the_recorded_born_constant_and_mass_ones() {
    // Generation records every output that reads the scale
    // (`native_trees._scale_outputs`); the batch-shared ones among them are
    // the Born couplings, kernel constants and derived (external and loop)
    // masses. Counterterm couplings (the usual NLO models' MU_R) are not.
    let parameters = |scale_outputs: Option<Vec<(usize, String)>>| Parameters {
        names: vec!["MU_R".into(), "aS".into()],
        defaults: vec![Rational::from(91), Rational::from(0)],
        saved: Vec::new(),
        plane: None,
        outputs: 6,
        model: Vec::new(),
        counterterm_model: Vec::new(),
        couplings: vec![0],
        counterterm_couplings: vec![1],
        finite: Vec::new(),
        constants: vec![2],
        positive: vec![3, 4],
        masses: Vec::new(),
        derived_masses: vec![(6, 3)],
        plan_masses: vec![None, Some(MassSource::Output(4))],
        scale: Some(0),
        scale_outputs,
        photons: None,
        guards: None,
    };
    let named = |indices: &[usize]| -> Option<Vec<(usize, String)>> {
        Some(
            indices
                .iter()
                .map(|&o| (o, format!("output {o}")))
                .collect(),
        )
    };
    // An artifact written before the record: unknown.
    assert_eq!(parameters(None).scale_dependent_shared(), None);
    // NLOCT: only a counterterm coupling (and an unrelated output) reads it.
    assert_eq!(
        parameters(named(&[1, 5])).scale_dependent_shared(),
        Some(Vec::<&str>::new())
    );
    // A running coupling and an MSbar mass: the Born coupling, a constant,
    // the derived external mass and the loop mass are listed, in output order.
    let running = parameters(named(&[0, 1, 2, 3, 4]));
    assert_eq!(
        running.scale_dependent_shared(),
        Some(vec!["output 0", "output 2", "output 3", "output 4"])
    );
}

#[test]
fn slot_sets_without_a_finite_slot_are_pole_work() {
    // Slot table (epsilon powers): two finite slots, a 1/eps and a 1/eps^2
    // slot. masks[0] is every slot, then one set per slot, then a pole pair.
    let powers = [0, -1, 0, -2];
    let masks = vec![
        vec![0, 1, 2, 3],
        vec![0],
        vec![1],
        vec![2],
        vec![3],
        vec![1, 3],
    ];
    assert_eq!(
        pole_slot_sets(&masks, &powers).unwrap(),
        vec![false, false, true, false, true, true]
    );
    // A pole-only table skips every current; a finite-only one none.
    assert_eq!(
        pole_slot_sets(&[vec![0, 1]], &[-1, -2]).unwrap(),
        vec![true]
    );
    assert_eq!(pole_slot_sets(&[vec![0, 1]], &[0, 0]).unwrap(), vec![false]);
    // Malformed sets are refused: none, an empty set, slots out of order or
    // repeated, a slot outside the table.
    for bad in [
        vec![],
        vec![vec![]],
        vec![vec![1, 0]],
        vec![vec![0, 0]],
        vec![vec![4]],
    ] {
        assert!(pole_slot_sets(&bad, &powers).is_err(), "{bad:?}");
    }
}

#[test]
fn plane_mismatch_names_the_output_row_and_part() {
    // Two rows of three outputs; rounding-level differences agree.
    let expected: Vec<Complex<f64>> = (0..6)
        .map(|k| Complex::new(1.0 + k as f64, -0.5 * k as f64))
        .collect();
    let mut got = expected.clone();
    got[4].re += 1e-14;
    assert_eq!(first_mismatch(&expected, &got, 3), None);
    // A sign on a branch cut: output 1 of row 1 (value 4), imaginary part.
    got[4].im = -got[4].im;
    let mismatch = first_mismatch(&expected, &got, 3).expect("a mismatch");
    assert_eq!(
        mismatch,
        PlaneMismatch {
            output: 1,
            probe: PlaneProbe::Row {
                row: 1,
                real_axis: false,
                imaginary: true,
                plane: 2.0,
                exact: -2.0
            }
        }
    );
    let text = mismatch.to_string();
    assert!(
        text.contains("output 1 (imaginary part, complex probe row 1"),
        "{text}"
    );
    assert!(!text.contains("exact evaluator;"), "{text}");
    // The rounding floor is the output's own scale: a small output's error
    // is not hidden by a large output (row 0's output 2 at 1e12), while a
    // part that cancels to rounding against its own size agrees.
    let mut expected = vec![
        Complex::new(1e-3, 0.0),
        Complex::new(2.0, 0.0),
        Complex::new(1e12, 0.0),
    ];
    let mut got = expected.clone();
    got[0].re = 1.5e-3;
    let mismatch = first_mismatch(&expected, &got, 3).expect("a mismatch");
    assert_eq!(mismatch.output, 0);
    got[0].re = 1e-3;
    got[1].im = 1e-13;
    assert_eq!(first_mismatch(&expected, &got, 3), None);
    expected[1].im = 0.0;
    got[1].im = 3e-12;
    assert_eq!(
        first_mismatch(&expected, &got, 3).map(|m| m.output),
        Some(1)
    );
    let text = PlaneMismatch {
        output: 3,
        probe: PlaneProbe::NoRealPoint,
    }
    .to_string();
    assert!(text.starts_with("output 3 reads a branch-cut"), "{text}");
}

#[test]
fn off_axis_probes_are_distinct_and_off_the_real_axis() {
    // Two rows of five inputs: every imaginary part at least 0.25 in
    // magnitude, positive in the first row and negative in the second, every
    // value distinct, real parts in (0.5, 1.5).
    let probes = off_axis_probes(5, 2);
    assert_eq!(probes.len(), 10);
    for (k, z) in probes.iter().enumerate() {
        assert!(z.re > 0.5 && z.re < 1.5, "{z:?}");
        assert!(z.im.abs() >= 0.25 && z.im.abs() <= 0.75, "{z:?}");
        assert_eq!(z.im > 0.0, k < 5, "{z:?}");
    }
    for (i, a) in probes.iter().enumerate() {
        for b in &probes[i + 1..] {
            assert!(a.re != b.re && a.im != b.im, "{a:?} {b:?}");
        }
    }
}

#[test]
fn a_probe_row_mismatch_falls_back_to_level_zero() {
    // `level_zero_fallback` (`compile_plane_application_checked`): SymJIT's
    // optimised SIMD code gave NaN where level 0 is right (CM05, M-SM
    // MS-MASTERS, DESIGN risk 13): a plane that fails the check at a probe
    // row (here the optimised one, "O2") is compiled again at level 0 and
    // kept if that one passes; refused with the first mismatch when both
    // fail; never recompiled for a program without a real point, or when
    // the first compilation was already at level 0.
    let row = PlaneMismatch {
        output: 7,
        probe: PlaneProbe::Row {
            row: 0,
            real_axis: true,
            imaginary: false,
            // A wrong value (NaN in CM05; not NaN here: PartialEq compares).
            plane: 0.5,
            exact: 1.0,
        },
    };
    let fails = |bad: &'static [&'static str], mismatch: PlaneMismatch| {
        move |plane: &&str| -> RusticolResult<Option<PlaneMismatch>> {
            Ok(bad.contains(plane).then(|| mismatch.clone()))
        }
    };
    // The optimised plane fails, level 0 passes: level 0 is kept.
    assert_eq!(
        level_zero_fallback("O2", 2, || Ok("O0"), fails(&["O2"], row.clone())).unwrap(),
        Ok("O0")
    );
    // Both fail: refused, with the optimised plane's mismatch.
    let mut seen = Vec::new();
    let verdict = level_zero_fallback(
        "O2",
        2,
        || Ok("O0"),
        |plane: &&str| {
            seen.push(*plane);
            Ok(Some(PlaneMismatch {
                output: seen.len(),
                ..row.clone()
            }))
        },
    )
    .unwrap();
    assert_eq!(
        verdict,
        Err(PlaneMismatch {
            output: 1,
            ..row.clone()
        })
    );
    assert_eq!(seen, ["O2", "O0"]);
    // A passing plane is kept without a recompilation.
    assert_eq!(
        level_zero_fallback(
            "O2",
            2,
            || panic!("no recompilation"),
            fails(&[], row.clone())
        )
        .unwrap(),
        Ok("O2")
    );
    // No real point to certify a side: no level certifies it.
    let no_point = PlaneMismatch {
        output: 3,
        probe: PlaneProbe::NoRealPoint,
    };
    assert_eq!(
        level_zero_fallback(
            "O2",
            2,
            || panic!("no recompilation"),
            fails(&["O2"], no_point.clone())
        )
        .unwrap(),
        Err(no_point)
    );
    // Already at level 0: refused as it is.
    assert_eq!(
        level_zero_fallback(
            "O0",
            0,
            || panic!("no recompilation"),
            fails(&["O0"], row.clone())
        )
        .unwrap(),
        Err(row)
    );
}

#[test]
fn single_row_checks_measure_against_every_rows_scale() {
    // The plane check's single-row SIMD calls (`verify_plane`) compare a row
    // with the scales of all its rows: output 0 is O(1) in row 0 and cancels
    // to rounding in row 1, where the plane's -6.6e-16 against the exact
    // -1.67e-15 is rounding of an O(1) output, not a mistranslation.
    let expected = [Complex::new(1.0, 0.0), Complex::new(-1.67e-15, 0.0)];
    let got = [Complex::new(-6.6e-16, 0.0)];
    let scales = output_scales(&expected, 1);
    assert_eq!(first_mismatch_at(&expected[1..], &got, 1, &scales), None);
    assert!(first_mismatch(&expected[1..], &got, 1).is_some());
    // A wrong value is still one.
    let wrong = [Complex::new(0.5, 0.0)];
    assert!(first_mismatch_at(&expected[1..], &wrong, 1, &scales).is_some());
}

/// A two-step interaction program on random states: vertex kernel 0 (two
/// two-component currents, both momenta and model parameter 0 in, two
/// components out) and propagator kernel 1 (a two-component sum, a
/// momentum and model parameter 1 in, two components out). Step 1 has
/// interactions enough to run on several workers at one point, step 2 only
/// from a few points on.
fn parallel_program() -> (Interactions, StateLayout, Vec<Complex<f64>>) {
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    // 8 source currents (0..16), 12 momenta (16..64), step 1's 6 currents
    // (64..76), step 2's 4 (76..84), 2 model parameters (84..86).
    let layout = StateLayout {
        size: 86,
        model_offset: 84,
        model_block: 2,
    };
    let edge = |next: &mut dyn FnMut() -> u64, left: u32, right: u32, accumulator: u32| Edge {
        left,
        left_dimension: 2,
        right,
        right_dimension: 2,
        left_momentum: 16 + 4 * (next() % 12) as u32,
        right_momentum: 16 + 4 * (next() % 12) as u32,
        accumulator,
        weight: (next() % 3) as u32,
        pole: next().is_multiple_of(5),
    };
    let first: Vec<Edge> = (0..150)
        .map(|k| {
            let (left, right) = (2 * (next() % 8) as u32, 2 * (next() % 8) as u32);
            edge(&mut next, left, right, 2 * (k % 6))
        })
        .collect();
    let second: Vec<Edge> = (0..30)
        .map(|k| {
            let (left, right) = (64 + 2 * (next() % 6) as u32, 2 * (next() % 8) as u32);
            edge(&mut next, left, right, 2 * (k % 4))
        })
        .collect();
    let outputs = |count: usize, start: usize| {
        (0..count)
            .map(|j| {
                let propagator = (j % 2 == 0).then_some(1);
                (
                    2 * j,
                    propagator,
                    16 + 4 * (j % 12),
                    start + 2 * j,
                    2,
                    j == 3,
                )
            })
            .collect()
    };
    let program = Interactions {
        saved: Vec::new(),
        models: vec![vec![0], vec![1]],
        planes: None,
        shapes: Vec::new(),
        steps: vec![
            Step {
                groups: vec![(0, first)],
                width: 12,
                outputs: outputs(6, 64),
                index: std::sync::OnceLock::new(),
                own_reads: std::sync::OnceLock::new(),
                calls: std::sync::OnceLock::new(),
            },
            Step {
                groups: vec![(0, second)],
                width: 8,
                outputs: outputs(4, 76),
                index: std::sync::OnceLock::new(),
                own_reads: std::sync::OnceLock::new(),
                calls: std::sync::OnceLock::new(),
            },
        ],
        weights: vec![[Rational::from(1), Rational::from(0)]; 3],
    };
    let value = |next: &mut dyn FnMut() -> u64| {
        let r = next();
        ((r >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * f64::powi(2.0, (r % 5) as i32 - 2)
    };
    let states = (0..16 * layout.size)
        .map(|_| Complex::new(value(&mut next), value(&mut next)))
        .collect();
    (program, layout, states)
}

/// The kernels of `parallel_program`, exact evaluators or plane applications.
fn parallel_kernels(plane: bool) -> Vec<Kernel<f64>> {
    parallel_evaluators()
        .into_iter()
        .map(|evaluator| {
            let binary64 = evaluator.map_coeff(&|r| Complex::new(r.re.to_f64(), r.im.to_f64()));
            if plane {
                let (bytes, inputs, outputs) =
                    crate::engine::compile_symbolica_evaluator_to_plane_application_bytes(
                        &binary64, 2, false,
                    )
                    .expect("a plane application");
                Kernel::Plane(Box::new(
                    BinaryPlane::load(&bytes, (inputs, outputs)).expect("loads"),
                ))
            } else {
                Kernel::Exact(RowEvaluator::new(binary64))
            }
        })
        .collect()
}

/// The kernels of `parallel_program` as exact evaluators in carrier `T`
/// (double-double, MPFR), as `exact_kernel` maps a saved evaluator.
fn wide_kernels<T: Carrier + Real>(zero: &T) -> Vec<Kernel<T>>
where
    Complex<T>: Real + EvaluationDomain,
{
    parallel_evaluators()
        .into_iter()
        .map(|evaluator| {
            Kernel::Exact(RowEvaluator::map_coeff_with_prec(
                evaluator,
                &|r: &Complex<Rational>| Complex::new(cast(zero, &r.re), cast(zero, &r.im)),
                zero.get_precision(),
            ))
        })
        .collect()
}

/// The exact evaluators of `parallel_program`'s kernels.
fn parallel_evaluators() -> Vec<symbolica::evaluate::ExpressionEvaluator<Complex<Rational>>> {
    use symbolica::atom::{Atom, AtomCore};
    let _unlock = crate::licence::unlock();
    let symbols = |names: &str| -> Vec<Atom> {
        names
            .split(' ')
            .map(|name| symbolica::parse!(&format!("pyamplicol_trees_tests::{name}")))
            .collect()
    };
    let kernel = |inputs: &str, outputs: [&str; 2]| {
        let parameters = symbols(inputs);
        let expressions: Vec<Atom> = outputs
            .iter()
            .map(|e| {
                let mut text = (*e).to_owned();
                for name in inputs.split(' ') {
                    text = text.replace(
                        &format!("{{{name}}}"),
                        &format!("pyamplicol_trees_tests::{name}"),
                    );
                }
                symbolica::parse!(&text)
            })
            .collect();
        Atom::evaluator_multiple(&expressions, &parameters)
            .build()
            .expect("an evaluator")
    };
    vec![
        kernel(
            "l0 l1 r0 r1 p0 p1 p2 p3 q0 q1 q2 q3 m",
            [
                "{l0}*{r1} - {l1}*{r0} + ({p0}*{q1} - {p1}*{q0})*{m}",
                "{l0}*{r0}*{m} + ({p2} + {q3})*{l1} + {r1}/3",
            ],
        ),
        kernel(
            "v0 v1 k0 k1 k2 k3 m",
            [
                "{v0}/({k0}^2 - {k1}^2 - {k2}^2 - {k3}^2 - {m} + 7)",
                "{v1}*{m} + {v0}*{k0}",
            ],
        ),
    ]
}

fn bits(states: &[Complex<f64>]) -> Vec<(u64, u64)> {
    states
        .iter()
        .map(|z| (z.re.to_bits(), z.im.to_bits()))
        .collect()
}

/// The interaction program on 1, 2, 4 and 8 workers (the workers' kernel
/// copies, `parallel_step`) gives every state bitwise as on one thread, for
/// exact and plane kernels, with and without the pole-only interactions,
/// at 1, 3 and 16 points; a second fill reuses the copies.
#[test]
fn the_interaction_program_on_several_workers_is_bitwise_the_serial_one() {
    let (program, layout, all) = parallel_program();
    let weights = [
        Complex::new(1.0, 0.0),
        Complex::new(-0.5, 0.25),
        Complex::new(0.0, 2.0),
    ];
    let czero = Complex::new(0.0, 0.0);
    for plane in [false, true] {
        let mut kernels = parallel_kernels(plane);
        for points in [1, 3, 16] {
            for poles in [true, false] {
                let initial = all[..points * layout.size].to_vec();
                let serial = rayon::ThreadPoolBuilder::new()
                    .start_handler(|_| crate::licence::unlock_thread())
                    .num_threads(1)
                    .build()
                    .unwrap();
                let mut expected = initial.clone();
                let mut forks = Forks::default();
                serial
                    .install(|| {
                        run_interactions(
                            &program,
                            layout,
                            &mut kernels,
                            Some(&mut forks),
                            &weights,
                            &mut expected,
                            points,
                            poles,
                            None,
                            &czero,
                        )
                    })
                    .unwrap();
                assert!(forks.workers.is_empty(), "one thread forks no kernel");
                assert_ne!(bits(&expected), bits(&initial));
                for threads in [2, 4, 8] {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .start_handler(|_| crate::licence::unlock_thread())
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    let mut forks = Forks::default();
                    for fill in 0..2 {
                        let mut got = initial.clone();
                        pool.install(|| {
                            run_interactions(
                                &program,
                                layout,
                                &mut kernels,
                                Some(&mut forks),
                                &weights,
                                &mut got,
                                points,
                                poles,
                                None,
                                &czero,
                            )
                        })
                        .unwrap();
                        assert_eq!(
                            bits(&got),
                            bits(&expected),
                            "plane {plane}, {points} points, poles {poles}, {threads} threads, fill {fill}"
                        );
                    }
                    if plane {
                        assert!(
                            forks.workers.len() >= threads,
                            "the steps ran on the workers"
                        );
                        assert!(
                            program.steps[0].index.get().is_some_and(Option::is_some),
                            "step 1 ran in parallel"
                        );
                    } else {
                        assert_eq!(forks.copies(), 0, "an exact kernel is never copied");
                    }
                }
            }
        }
    }
}

/// A propagator reading a current its own step writes keeps the step serial
/// (`propagators_read_outputs`).
#[test]
fn a_propagator_reading_its_steps_outputs_keeps_the_step_serial() {
    let (mut program, layout, _) = parallel_program();
    let step = &program.steps[0];
    let written: Vec<usize> = (0..step.outputs.len()).collect();
    assert!(!propagators_read_outputs(&program, layout, step, &written));
    // Output 0's propagator reads the momentum at output 1's current.
    program.steps[0].outputs[0].2 = 66;
    let step = &program.steps[0];
    assert!(propagators_read_outputs(&program, layout, step, &written));
}

/// The slot-major state (`c * points + p`): every point's components of a
/// 16-point run are bitwise those of the point run alone (where the
/// layouts coincide), for exact and plane kernels, on one thread and on
/// several (the parallel step).
#[test]
fn each_point_of_a_slot_major_batch_is_the_point_alone() {
    let (program, layout, all) = parallel_program();
    let weights = [
        Complex::new(1.0, 0.0),
        Complex::new(-0.5, 0.25),
        Complex::new(0.0, 2.0),
    ];
    let czero = Complex::new(0.0, 0.0);
    let points = 16;
    let size = layout.size;
    // Point `p`'s state: its own random values, read point-major from `all`.
    let point = |p: usize| all[p * size..(p + 1) * size].to_vec();
    let mut batch = vec![czero; points * size];
    for p in 0..points {
        for (c, value) in point(p).into_iter().enumerate() {
            batch[c * points + p] = value;
        }
    }
    for plane in [false, true] {
        let mut kernels = parallel_kernels(plane);
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .start_handler(|_| crate::licence::unlock_thread())
                .num_threads(threads)
                .build()
                .unwrap();
            let mut forks = Forks::default();
            let mut run = |states: &mut Vec<Complex<f64>>, points: usize| {
                pool.install(|| {
                    run_interactions(
                        &program,
                        layout,
                        &mut kernels,
                        Some(&mut forks),
                        &weights,
                        states,
                        points,
                        true,
                        None,
                        &czero,
                    )
                })
                .unwrap();
            };
            let mut got = batch.clone();
            run(&mut got, points);
            for p in 0..points {
                let mut alone = point(p);
                run(&mut alone, 1);
                let column: Vec<Complex<f64>> = (0..size).map(|c| got[c * points + p]).collect();
                assert_eq!(
                    bits(&column),
                    bits(&alone),
                    "plane {plane}, {threads} threads, point {p}"
                );
            }
        }
    }
}

/// Propagators batched per kernel (`propagate` on several outputs at once,
/// rows request-major then point, in calls of at most `PLANE_ROWS` rows)
/// give every output bitwise as its own call does, on exact and plane
/// kernels, at 1, 3, 16 and 100 points (100: several calls).
#[test]
fn batched_propagators_are_bitwise_each_output_alone() {
    let (program, layout, all) = parallel_program();
    let czero = Complex::new(0.0, 0.0);
    let models = &program.models[1];
    for plane in [false, true] {
        let mut kernels = parallel_kernels(plane);
        for points in [1, 3, 16, 100] {
            // Slot-major states and sums of `points` points from the random
            // values (repeated past 16 points).
            let states: Vec<Complex<f64>> = (0..points * layout.size)
                .map(|k| all[k % all.len()])
                .collect();
            let sums: Vec<Complex<f64>> = (0..points * 12)
                .map(|k| all[(7 * k + 3) % all.len()])
                .collect();
            let requests: Vec<Propagation<'_, f64>> = (0..37)
                .map(|r| (sums.as_slice(), 2 * (r % 6), 16 + 4 * (r % 12), 1 + r % 2))
                .collect();
            let together = propagate(
                &mut kernels[1],
                models,
                layout,
                &requests,
                &states,
                points,
                &czero,
            )
            .unwrap();
            assert_eq!(
                together.len(),
                requests.iter().map(|r| r.3 * points).sum::<usize>()
            );
            let mut offset = 0;
            for request in &requests {
                let values = &together[offset..offset + points * request.3];
                offset += points * request.3;
                let alone = propagate(
                    &mut kernels[1],
                    models,
                    layout,
                    std::slice::from_ref(request),
                    &states,
                    points,
                    &czero,
                )
                .unwrap();
                assert_eq!(bits(values), bits(&alone), "plane {plane}, {points} points");
            }
        }
    }
}

/// A fill on several workers in double-double and in MPFR (exact kernels,
/// which own their instructions) copies no evaluator: no worker copy is
/// made, even on the first fill, every step runs on the built evaluators,
/// and every state is the one-thread state exactly.
#[test]
fn wide_carrier_fills_on_several_workers_copy_no_evaluator() {
    fn check<T: TreeCarrier + Real + Send + Sync>(zero: T)
    where
        Complex<T>: Real + EvaluationDomain,
    {
        let (program, layout, all) = parallel_program();
        let value = |x: f64| cast(&zero, &Rational::try_from(x).expect("finite"));
        let complex = |z: &Complex<f64>| Complex::new(value(z.re), value(z.im));
        let weights = [
            complex(&Complex::new(1.0, 0.0)),
            complex(&Complex::new(-0.5, 0.25)),
            complex(&Complex::new(0.0, 2.0)),
        ];
        let czero = Complex::new(zero.clone(), zero.clone());
        let exact = |states: &[Complex<T>]| -> Vec<(Rational, Rational)> {
            states
                .iter()
                .map(|z| (z.re.exact().expect("finite"), z.im.exact().expect("finite")))
                .collect()
        };
        let mut kernels = wide_kernels(&zero);
        for points in [1, 16] {
            let initial: Vec<Complex<T>> =
                all[..points * layout.size].iter().map(complex).collect();
            let run = |threads: usize, kernels: &mut Vec<Kernel<T>>| {
                let pool = rayon::ThreadPoolBuilder::new()
                    .start_handler(|_| crate::licence::unlock_thread())
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let mut forks = Forks::default();
                let mut states = Vec::new();
                // Two fills: the first one forks nothing either.
                for _ in 0..2 {
                    states = initial.clone();
                    pool.install(|| {
                        run_interactions(
                            &program,
                            layout,
                            kernels,
                            Some(&mut forks),
                            &weights,
                            &mut states,
                            points,
                            true,
                            None,
                            &czero,
                        )
                    })
                    .unwrap();
                }
                assert_eq!(forks.copies(), 0, "{threads} threads copied an evaluator");
                states
            };
            let serial = run(1, &mut kernels);
            assert_ne!(exact(&serial), exact(&initial));
            for threads in [2, 4, 8] {
                assert_eq!(exact(&run(threads, &mut kernels)), exact(&serial));
            }
        }
    }
    check(DoubleFloat::from(0.0));
    check(Float::new(200));
}

/// Regression tests for `CompiledKernel::build` stack-overflow safety on huge
/// shared exponents (`x^1_000_000 + x^1_000_001`) and deep power series
/// (`sum_{k=1}^{128} x^k`), plus `RowSet::all` constant closure coverage.
#[test]
fn compiled_kernel_handles_large_exponents_and_deep_power_series() {
    let layout = [TermInput::Momentum { slot: 0, mu: 0 }];
    // Two monomials sharing exponent 1_000_000 previously recursed 1M times.
    let huge = vec![
        KernelTerm {
            constant: 0,
            monomial: vec![(0, 1_000_000)],
        },
        KernelTerm {
            constant: 0,
            monomial: vec![(0, 1_000_001)],
        },
    ];
    let ck = CompiledKernel::build(&huge, &layout);
    let out_reg = ck.output.expect("non-empty kernel") as usize;
    let constants = [Complex::new(1.0_f64, 0.0)];
    let mut real_regs = vec![[1.0_f64; 1]; ck.real_inputs.len() + ck.real_ops.len()];
    let mut cplx_re = vec![[0.0_f64; 1]; ck.cplx_inputs.len() + ck.cplx_ops.len()];
    let mut cplx_im = vec![[0.0_f64; 1]; ck.cplx_inputs.len() + ck.cplx_ops.len()];
    eval_dag_real::<f64, 1>(&ck.real_ops, &mut real_regs, ck.real_inputs.len());
    eval_dag_cplx::<f64, 1>(
        &ck.cplx_ops,
        &constants,
        &real_regs,
        &mut cplx_re,
        &mut cplx_im,
        ck.cplx_inputs.len(),
    );
    assert!((cplx_re[out_reg][0] - 2.0).abs() < 1e-12);
    assert!(cplx_im[out_reg][0].abs() < 1e-12);

    // 128 distinct powers `sum_{k=1}^{128} x^k` at `x = 0.5` -> `1 - 2^-128`.
    let series: Vec<KernelTerm> = (1..=128)
        .map(|k| KernelTerm {
            constant: 0,
            monomial: vec![(0, k)],
        })
        .collect();
    let ck_s = CompiledKernel::build(&series, &layout);
    let out_s = ck_s.output.expect("non-empty series kernel") as usize;
    let mut real_s = vec![[0.5_f64; 1]; ck_s.real_inputs.len() + ck_s.real_ops.len()];
    let mut cplx_re_s = vec![[0.0_f64; 1]; ck_s.cplx_inputs.len() + ck_s.cplx_ops.len()];
    let mut cplx_im_s = vec![[0.0_f64; 1]; ck_s.cplx_inputs.len() + ck_s.cplx_ops.len()];
    eval_dag_real::<f64, 1>(&ck_s.real_ops, &mut real_s, ck_s.real_inputs.len());
    eval_dag_cplx::<f64, 1>(
        &ck_s.cplx_ops,
        &constants,
        &real_s,
        &mut cplx_re_s,
        &mut cplx_im_s,
        ck_s.cplx_inputs.len(),
    );
    assert!((cplx_re_s[out_s][0] - 1.0).abs() < 1e-12);
    assert!(cplx_im_s[out_s][0].abs() < 1e-12);

    // RowSet::all sets every bit in 0..rows (including multi-word rows > 64)
    // and leaves trailing bits clear.
    for rows in [1usize, 3, 64, 65, 130] {
        let all = RowSet::all(rows);
        let mut out = Vec::new();
        all.collect_intersection(&all, &mut out);
        assert_eq!(out, (0..rows).collect::<Vec<_>>());
    }
}

/// Regression test for Finding #1 (small live_count 1..=3 with points >= 4
/// previously panicked on `.clamp(4, live_count)`).
#[test]
fn closure_small_live_row_counts_with_multi_point_batch_do_not_panic() {
    let plan_json = br#"{"schema":4,"legs":2,"rows":4,"helicities":[[-1,1],[-1,1]],"columns":1,
        "average":1,"born_components":1,"constants":1,"masses":1,"block_rows":[],
        "kernels":[{"inputs":[],"outputs":[[[0,[]]]]}],
        "contents":[],
        "factors":[],
        "seed_classes":[],
        "seeds":[],
        "families":[],
        "forward":null,"merged":null,"column_rows":null}"#;
    let plan = LoopProgramV4::load(plan_json).unwrap();
    // Constant empty-block closure term (Finding #7) evaluated on 4 points
    // with 1, 2, 3, and 4 live rows (Finding #1).
    let term = Term {
        blocks: Vec::new(),
        masks: Vec::new(),
        kernel: 0,
        layout: 0,
        sign: 1,
        contributions: vec![(0, 0, 0)],
    };
    let program = TreeProgram {
        legs: 2,
        rows: 4,
        initial: vec![true, false],
        state_size: 0,
        model_offset: 0,
        model_count: 0,
        couplings: 1,
        components: 1,
        plan_components: vec![Some(0)],
        squared: vec![Vec::new()],
        metric: None,
        average: Rational::from(1),
        sources: SchemaSources::from_value(&serde_json::json!({"source_count": 0, "sources": []}))
            .unwrap(),
        momentum_slots: Vec::new(),
        interactions: Interactions {
            steps: Vec::new(),
            saved: Vec::new(),
            planes: None,
            shapes: Vec::new(),
            weights: Vec::new(),
            models: Vec::new(),
        },
        blocks: Vec::new(),
        block_rows: Vec::new(),
        block_row_terms: Vec::new(),
        block_row_offsets: Vec::new(),
        masks: Vec::new(),
        layouts: vec![Vec::new()],
        weights: vec![([Rational::from(1), Rational::from(0)], 0)],
        terms: vec![term],
        parameters: Parameters {
            names: Vec::new(),
            defaults: Vec::new(),
            outputs: 0,
            saved: Vec::new(),
            plane: None,
            model: Vec::new(),
            counterterm_model: Vec::new(),
            couplings: Vec::new(),
            counterterm_couplings: Vec::new(),
            finite: Vec::new(),
            constants: Vec::new(),
            positive: Vec::new(),
            masses: Vec::new(),
            derived_masses: Vec::new(),
            plan_masses: Vec::new(),
            scale: None,
            scale_outputs: None,
            photons: None,
            guards: None,
        },
        counterterm_trees: None,
        counterterms: None,
        columns: None,
        restriction: None,
        closure_rows: None,
        closure_plan: std::sync::OnceLock::new(),
        slot_maps: None,
    };
    let weights = [Complex::new(1.0_f64, 0.0)];
    let c0 = [Complex::new(2.5_f64, -1.25_f64)];
    let couplings = vec![c0.as_slice(); 4];
    let constants = [Complex::new(3.0_f64, 0.0)];
    let momenta = vec![Vec::new(); 4];
    for live_count in 1..=4usize {
        let mut flags = vec![false; 4];
        for flag in flags.iter_mut().take(live_count) {
            *flag = true;
        }
        let out = program.close_planned(
            &program.closure_plan,
            &program.terms,
            None,
            &weights,
            &couplings,
            None,
            Some(&flags),
            1,
            &plan,
            &momenta,
            (&[], 0),
            (&[], 0),
            &constants,
            &0.0_f64,
        );
        assert_eq!(out.len(), 4);
        for pt in &out {
            assert_eq!(pt.len(), 4);
            for (r, z) in pt.iter().enumerate() {
                if r < live_count {
                    assert!((z.re - 7.5).abs() < 1e-12 && (z.im + 3.75).abs() < 1e-12);
                } else {
                    assert_eq!(z.re, 0.0);
                    assert_eq!(z.im, 0.0);
                }
            }
        }
    }
}

/// Regression tests for binary64 floating-point sensitivity:
/// - `CompiledKernel::build` must preserve distinct constant summation order
///   (`[2^54, -2^54, 1] -> 1.0`, not `(2^54 + 1) - 2^54 = 0.0`).
/// - Born metric diagonal squaring must multiply by `d` before squaring
///   (`a = 1e200`, `d = 1e-200` -> `1e200`, not `+inf`).
#[test]
fn closure_dag_constant_order_and_born_metric_scaling_no_overflow() {
    let m = (1u64 << 54) as f64;
    let constants = [
        Complex::new(m, 0.0),
        Complex::new(1.0, 0.0),
        Complex::new(-m, 0.0),
    ];
    let terms = vec![
        KernelTerm {
            constant: 0,
            monomial: Vec::new(),
        },
        KernelTerm {
            constant: 2,
            monomial: Vec::new(),
        },
        KernelTerm {
            constant: 1,
            monomial: Vec::new(),
        },
    ];
    let ck = CompiledKernel::build(&terms, &[]);
    let out_reg = ck.output.expect("non-empty constant kernel") as usize;
    let mut real_regs: Vec<[f64; 1]> = Vec::new();
    let mut cplx_re = vec![[0.0_f64; 1]; ck.cplx_ops.len()];
    let mut cplx_im = vec![[0.0_f64; 1]; ck.cplx_ops.len()];
    eval_dag_real::<f64, 1>(&ck.real_ops, &mut real_regs, 0);
    eval_dag_cplx::<f64, 1>(
        &ck.cplx_ops,
        &constants,
        &real_regs,
        &mut cplx_re,
        &mut cplx_im,
        0,
    );
    assert_eq!(cplx_re[out_reg][0], 1.0);
    assert_eq!(cplx_im[out_reg][0], 0.0);

    // Born metric scaling: `a = 1e200`, `diag = 1e-200` -> `1e200` (finite!).
    let a_re = [[1e200_f64; 1]];
    let a_im = [[0.0_f64; 1]];
    let dense_out = sq_dense_sym(&[1e-200_f64], &[], &[0, 0], &a_re, &a_im, &0.0_f64);
    assert!(dense_out[0].is_finite() && (dense_out[0] - 1e200).abs() < 1e188);
    let sparse_out = sq_sparse_sym(
        &[(0, 1e-200_f64)],
        &[0, 0],
        &[],
        &[],
        &a_re,
        &a_im,
        &0.0_f64,
    );
    assert!(sparse_out[0].is_finite() && (sparse_out[0] - 1e200).abs() < 1e188);
}

#[test]
fn deduplicated_plane_calls_accumulate_bitwise_the_per_interaction_sums() {
    // Repeated kernel calls of a group (same currents and momenta) evaluate
    // once on the plane path (`plane_interactions`, `Step::calls`); every
    // interaction still adds its call's row with its own weight, into its
    // own accumulator, in the original order. The sums must be bitwise the
    // ones of a row per interaction, signed zeros, subnormals, infinities
    // and NaNs included, for one point and for lane tails.
    use symbolica::atom::AtomCore;
    let _unlock = crate::licence::unlock();
    let names = ["l", "r", "p0", "p1", "p2", "p3", "q0", "q1", "q2", "q3"];
    let vars: Vec<_> = names
        .iter()
        .map(|n| symbolica::parse!(&format!("pyamplicol_trees_tests::dd_{n}")))
        .collect();
    let v = |n: &str| format!("pyamplicol_trees_tests::dd_{n}");
    let exprs = [
        symbolica::parse!(&format!(
            "{}*{} + {}^2/{} - {}",
            v("l"),
            v("r"),
            v("p0"),
            v("l"),
            v("q3")
        )),
        symbolica::parse!(&format!(
            "{} - {}*{} + {}*{}",
            v("l"),
            v("r"),
            v("q1"),
            v("p2"),
            v("q0")
        )),
    ];
    let evaluator = symbolica::atom::Atom::evaluator_multiple(&exprs, &vars)
        .build()
        .expect("an evaluator");
    let binary64 = evaluator.map_coeff(&|r| Complex::new(r.re.to_f64(), r.im.to_f64()));
    let (bytes, inputs, outputs) =
        crate::engine::compile_symbolica_evaluator_to_plane_application_bytes(&binary64, 2, false)
            .expect("a plane application");
    assert_eq!((inputs, outputs), (10, 2));
    let mut plane = BinaryPlane::load(&bytes, (inputs, outputs)).expect("loads");
    // State: components 0..6 are currents (dimension 1), 6..14 two momenta.
    let specials = [
        0.0,
        -0.0,
        f64::MIN_POSITIVE / 8.0,
        -1.5,
        2.25,
        f64::INFINITY,
        f64::NAN,
        1e300,
    ];
    let layout = StateLayout {
        size: 14,
        model_offset: 14,
        model_block: 0,
    };
    let edge = |left: u32, right: u32, momentum: u32, accumulator: u32, weight: u32| Edge {
        left,
        left_dimension: 1,
        right,
        right_dimension: 1,
        left_momentum: 6 + 4 * momentum,
        right_momentum: 6 + 4 * (1 - momentum),
        accumulator,
        weight,
        pole: false,
    };
    // Duplicates with differing weights and accumulators, interleaved.
    let edges = [
        edge(0, 1, 0, 0, 0),
        edge(2, 3, 1, 1, 1),
        edge(0, 1, 0, 2, 2),
        edge(4, 5, 0, 0, 3),
        edge(2, 3, 1, 0, 0),
        edge(0, 1, 0, 1, 4),
        edge(4, 5, 0, 3, 1),
    ];
    let weights = [
        Complex::new(1.0, 0.0),
        Complex::new(-0.0, 1.0),
        Complex::new(-1.0, -0.0),
        Complex::new(0.5, -2.0),
        Complex::new(0.0, 0.0),
    ];
    let bits = |sums: &[Complex<f64>]| -> Vec<(u64, u64)> {
        sums.iter()
            .map(|z| (z.re.to_bits(), z.im.to_bits()))
            .collect()
    };
    for points in [1usize, 3, 9] {
        let mut seed = 0x2545_f491_4f6c_dd1d_u64 ^ points as u64;
        let mut pick = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            specials[(seed % specials.len() as u64) as usize]
        };
        let states: Vec<Complex<f64>> = (0..layout.size * points)
            .map(|_| Complex::new(pick(), pick()))
            .collect();
        let active: Vec<(&Edge, &Complex<f64>)> = edges
            .iter()
            .map(|e| (e, &weights[e.weight as usize]))
            .collect();
        let width = 4;
        let calls = CallIds::of(&edges).expect("the edges repeat calls");
        let mut call_rows = Vec::new();
        let mut run = |repeats: bool| {
            let mut sums = vec![Complex::new(0.0, 0.0); points * width];
            plane_interactions(
                &mut plane,
                layout,
                &[],
                &active,
                repeats.then_some((calls.ids.as_slice(), calls.distinct)),
                &mut call_rows,
                (&states, points),
                (&mut sums, width),
            )
            .expect("runs");
            sums
        };
        let (deduplicated, direct) = (run(true), run(false));
        assert_eq!(bits(&deduplicated), bits(&direct), "{points} points");
    }
}

/// The row liveness keeping everything of `program` (every interaction and
/// output of both interaction programs), with the given closure rows.
fn keep_everything(
    program: &TreeProgram,
    closure_rows: Vec<bool>,
    partners: Option<std::sync::Arc<crate::loop_v2::parity::BornPartners>>,
    fallback: Option<Box<TreeRows>>,
) -> TreeRows {
    let all = |interactions: &Interactions| rows::Liveness {
        steps: interactions
            .steps
            .iter()
            .map(|step| {
                (
                    step.groups
                        .iter()
                        .map(|(_, edges)| vec![true; edges.len()])
                        .collect(),
                    vec![true; step.outputs.len()],
                )
            })
            .collect(),
    };
    TreeRows {
        ct_closure_rows: Some(vec![true; program.rows]),
        born_square_rows: None,
        trees: all(&program.interactions),
        counterterms: program
            .counterterm_trees
            .as_ref()
            .map(|ct| all(&ct.interactions)),
        closure_rows,
        structural: true,
        born_partners: partners,
        fallback,
    }
}

fn complex_bits(values: &[Vec<Complex<f64>>]) -> Vec<(u64, u64)> {
    values
        .iter()
        .flatten()
        .map(|z| (z.re.to_bits(), z.im.to_bits()))
        .collect()
}

#[test]
fn born_partner_fills_reconstruct_after_the_closures_and_replay_otherwise() {
    use super::compact::tests::{selftest, stored};
    let stored = stored(&selftest("ew"));
    let program = stored.trees(true);
    let rows = program.rows;
    let components = program.components;
    assert!(rows >= 4 && components > 0);
    // Every pair, alternating directions and units.
    let pairs: Vec<(usize, usize, usize)> = (0..rows / 2)
        .map(|h| {
            if h % 2 == 0 {
                (h, rows - 1 - h, h % 4)
            } else {
                (rows - 1 - h, h, h % 4)
            }
        })
        .collect();
    let partners = std::sync::Arc::new(crate::loop_v2::parity::BornPartners::for_tests(
        rows, &pairs,
    ));
    let whole = || keep_everything(&program, vec![true; rows], None, None);
    let reconstructing = keep_everything(
        &program,
        partners.representatives().to_vec(),
        Some(partners.clone()),
        Some(Box::new(whole())),
    );
    let fill = |rows: Option<&TreeRows>, loop_sources: bool, infinite: bool| {
        let mut runtime = program.runtime::<f64>(&0.0).unwrap();
        let mut momenta = stored.incoming(&program);
        momenta.extend(stored.incoming(&program));
        let scales = vec![Rational::from(8315); momenta.len()];
        let values = program.parameter_defaults().to_vec();
        let mut bound = program.bind(&mut runtime, &values, &scales, &0.0).unwrap();
        if infinite {
            // A nonfinite model value of the second point.
            bound.trees.model[1][0] = f64::INFINITY;
        }
        let empty: Vec<LoopSources<f64>> = vec![Vec::new(); momenta.len()];
        program
            .inputs_chunked(
                &mut runtime,
                &stored.plan,
                &bound.trees,
                &momenta,
                &bound.constants,
                true,
                None,
                loop_sources.then_some(empty.as_slice()),
                0,
                rows,
                &0.0,
            )
            .unwrap()
    };
    let full = fill(None, false, false);
    let rebuilt = fill(Some(&reconstructing), false, false);
    for (point, (full, rebuilt)) in full.amplitudes.iter().zip(&rebuilt.amplitudes).enumerate() {
        for &(rep, partner, unit) in &pairs {
            for c in 0..components {
                let z = &full[rep * components + c];
                // The representatives ran their closures as the full fill.
                let got = &rebuilt[rep * components + c];
                assert_eq!(
                    (got.re.to_bits(), got.im.to_bits()),
                    (z.re.to_bits(), z.im.to_bits())
                );
                let expected = match unit {
                    0 => (z.re, -z.im),
                    1 => (-z.re, z.im),
                    2 => (z.im, z.re),
                    _ => (-z.im, -z.re),
                };
                let got = &rebuilt[partner * components + c];
                assert_eq!(
                    (got.re.to_bits(), got.im.to_bits()),
                    (expected.0.to_bits(), expected.1.to_bits()),
                    "point {point} pair ({rep}, {partner}) component {c}"
                );
            }
        }
    }
    // Loop-side sources (another ket) and nonfinite values replay the fill
    // with the fallback liveness: bitwise its fill.
    for (loop_sources, infinite) in [(true, false), (false, true)] {
        let replayed = fill(Some(&reconstructing), loop_sources, infinite);
        let fallback = fill(Some(&whole()), loop_sources, infinite);
        assert_eq!(
            complex_bits(&replayed.amplitudes),
            complex_bits(&fallback.amplitudes)
        );
        assert_eq!(
            complex_bits(&replayed.block_rows),
            complex_bits(&fallback.block_rows)
        );
        assert_eq!(
            super::compact::tests::fill_bits(&replayed),
            super::compact::tests::fill_bits(&fallback)
        );
    }
}

/// Signed zeros, subnormals and NaNs (single and multiple points; one
/// and several workers): with a NaN model value of point 1 the
/// whole fill replays without the reconstruction (bitwise its fallback's
/// fill), and a fill chunked per point replays point 1 alone, the other
/// points keeping the reconstruction of the clean fill; a subnormal model
/// value is finite and reconstructed by exact exchange and negation; the
/// reconstructing fill is bitwise the same on one and on four workers.
#[test]
fn born_partner_fills_replay_nans_per_chunk_and_keep_subnormals_on_any_workers() {
    use super::compact::tests::{selftest, stored};
    let stored = stored(&selftest("ew"));
    let program = stored.trees(true);
    let rows = program.rows;
    let components = program.components;
    let pairs: Vec<(usize, usize, usize)> = (0..rows / 2)
        .map(|h| (h, rows - 1 - h, (h + 1) % 4))
        .collect();
    let partners = std::sync::Arc::new(crate::loop_v2::parity::BornPartners::for_tests(
        rows, &pairs,
    ));
    let whole = || keep_everything(&program, vec![true; rows], None, None);
    let reconstructing = keep_everything(
        &program,
        partners.representatives().to_vec(),
        Some(partners.clone()),
        Some(Box::new(whole())),
    );
    // Three equal points; `model` replaces point 1's first model value.
    let fill = |rows: Option<&TreeRows>, model: Option<f64>, chunk: usize| {
        let mut runtime = program.runtime::<f64>(&0.0).unwrap();
        let mut momenta = stored.incoming(&program);
        for _ in 0..2 {
            momenta.extend(stored.incoming(&program));
        }
        let scales = vec![Rational::from(8315); momenta.len()];
        let values = program.parameter_defaults().to_vec();
        let mut bound = program.bind(&mut runtime, &values, &scales, &0.0).unwrap();
        if let Some(value) = model {
            bound.trees.model[1][0] = value;
        }
        program
            .inputs_chunked(
                &mut runtime,
                &stored.plan,
                &bound.trees,
                &momenta,
                &bound.constants,
                true,
                None,
                None,
                chunk,
                rows,
                &0.0,
            )
            .unwrap()
    };
    let point_bits =
        |values: &[Vec<Complex<f64>>], point: usize| complex_bits(&values[point..=point]);
    let clean = fill(Some(&reconstructing), None, 0);
    // A NaN: the whole fill replays.
    let replayed = fill(Some(&reconstructing), Some(f64::NAN), 0);
    let fallback = fill(Some(&whole()), Some(f64::NAN), 0);
    assert_eq!(
        super::compact::tests::fill_bits(&replayed),
        super::compact::tests::fill_bits(&fallback)
    );
    // (The test pairs are no physical partners: a reconstructed point
    // differs from its full fill, so the equality above is a replay.)
    assert_ne!(
        point_bits(&clean.amplitudes, 0),
        point_bits(&fallback.amplitudes, 0)
    );
    // Per point: point 1 replays alone.
    let chunked = fill(Some(&reconstructing), Some(f64::NAN), 1);
    for point in [0, 2] {
        assert_eq!(
            point_bits(&chunked.amplitudes, point),
            point_bits(&clean.amplitudes, point),
            "point {point}"
        );
    }
    assert_eq!(
        point_bits(&chunked.amplitudes, 1),
        point_bits(&fallback.amplitudes, 1)
    );
    // A subnormal (and a negative zero): finite, reconstructed exactly.
    for value in [f64::MIN_POSITIVE / 1024.0, -0.0] {
        assert!(!value.is_normal());
        let full = fill(None, Some(value), 0);
        let rebuilt = fill(Some(&reconstructing), Some(value), 0);
        for (point, (full, rebuilt)) in full.amplitudes.iter().zip(&rebuilt.amplitudes).enumerate()
        {
            for &(rep, partner, unit) in &pairs {
                for c in 0..components {
                    let z = &full[rep * components + c];
                    let got = &rebuilt[rep * components + c];
                    assert_eq!(
                        (got.re.to_bits(), got.im.to_bits()),
                        (z.re.to_bits(), z.im.to_bits())
                    );
                    let expected = match unit {
                        0 => (z.re, -z.im),
                        1 => (-z.re, z.im),
                        2 => (z.im, z.re),
                        _ => (-z.im, -z.re),
                    };
                    let got = &rebuilt[partner * components + c];
                    assert_eq!(
                        (got.re.to_bits(), got.im.to_bits()),
                        (expected.0.to_bits(), expected.1.to_bits()),
                        "{value:e} point {point} pair ({rep}, {partner}) component {c}"
                    );
                }
            }
        }
    }
    // One and four workers, whole and per point.
    let on = |threads: usize, chunk: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| fill(Some(&reconstructing), None, chunk))
    };
    let one = super::compact::tests::fill_bits(&on(1, 0));
    assert_eq!(one, super::compact::tests::fill_bits(&clean));
    assert_eq!(one, super::compact::tests::fill_bits(&on(4, 0)));
    assert_eq!(
        complex_bits(&on(4, 1).amplitudes),
        complex_bits(&clean.amplitudes)
    );
}

#[test]
fn a_skipped_closure_row_keeps_the_currents_a_read_block_row_needs() {
    use super::compact::tests::{selftest, stored};
    let stored = stored(&selftest("ew"));
    let program = stored.trees(true);
    let rows = program.rows;
    let full = super::compact::tests::fill(&stored, &program, 1, true);
    let offsets: Vec<usize> = program
        .block_rows
        .iter()
        .scan(0, |offset, &(_, dimension, _)| {
            let start = *offset;
            *offset += dimension;
            Some(start)
        })
        .collect();
    for block in 0..program.block_rows.len() {
        // Born closures on row 0 only, counterterm closures on none; one
        // read block row.
        let mut read = vec![false; program.block_rows.len()];
        read[block] = true;
        let mut born_rows = vec![false; rows];
        born_rows[0] = true;
        let (mut trees, mut counterterms) =
            program.needed_split(&born_rows, &vec![false; rows], &read);
        let liveness = TreeRows {
            trees: rows::liveness(&program.interactions, program.model_offset, &mut trees),
            counterterms: program.counterterm_trees.as_ref().map(|ct| {
                rows::liveness(&ct.interactions, ct.layout.model_offset, &mut counterterms)
            }),
            closure_rows: born_rows,
            ct_closure_rows: Some(vec![false; rows]),
            born_square_rows: None,
            structural: true,
            born_partners: None,
            fallback: None,
        };
        let mut runtime = program.runtime::<f64>(&0.0).unwrap();
        let momenta = stored.incoming(&program);
        let scales = vec![Rational::from(8315); momenta.len()];
        let values = program.parameter_defaults().to_vec();
        let bound = program.bind(&mut runtime, &values, &scales, &0.0).unwrap();
        let pruned = program
            .inputs_chunked(
                &mut runtime,
                &stored.plan,
                &bound.trees,
                &momenta,
                &bound.constants,
                true,
                None,
                None,
                0,
                Some(&liveness),
                &0.0,
            )
            .unwrap();
        let dimension = program.block_rows[block].1;
        let range = offsets[block]..offsets[block] + dimension;
        let bits = |values: &[Complex<f64>]| -> Vec<(u64, u64)> {
            values
                .iter()
                .map(|z| (z.re.to_bits(), z.im.to_bits()))
                .collect()
        };
        assert_eq!(
            bits(&pruned.block_rows[0][range.clone()]),
            bits(&full.block_rows[0][range]),
            "block row {block}"
        );
    }
}

/// Lane registers that fill whole 64- or 32-byte lines start on such a
/// boundary and keep their values as a plain contiguous register array.
#[test]
fn lane_registers_start_on_their_line_boundaries() {
    fn check<const L: usize>(align: usize) {
        let fill: [f64; L] = std::array::from_fn(|l| l as f64 + 0.5);
        let mut regs = LaneRegs::<f64, L>::new(&fill, 7);
        assert_eq!(regs.len(), 7);
        assert_eq!(regs.as_ptr() as usize % align, 0, "L = {L}");
        assert!(regs.iter().all(|r| r == &fill));
        regs[3][L - 1] = -1.0;
        let flat: Vec<f64> = regs.iter().flatten().copied().collect();
        assert_eq!(flat.len(), 7 * L);
        assert_eq!(flat[3 * L + L - 1], -1.0);
        assert_eq!(flat.iter().filter(|&&x| x == -1.0).count(), 1);
    }
    check::<1>(std::mem::align_of::<f64>());
    check::<2>(std::mem::align_of::<f64>());
    check::<4>(32);
    check::<8>(64);
    check::<16>(64);
}

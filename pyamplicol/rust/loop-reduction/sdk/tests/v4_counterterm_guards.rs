// SPDX-License-Identifier: 0BSD
//! The safe Rust SDK on the branch guards of the lowered counterterms
//! (refusal `counterterm-parameter-branch`): the cases of the Python
//! property test (`tests/unit/test_loop_v2_counterterm_assumptions.py`,
//! `test_every_entry_point_serves_the_branch_or_refuses`), which writes them
//! with the Python runtime's verdicts (its refusal text, or its values) and
//! checks the C ABI on the same cases; here each must be the SDK's verdict
//! too: a binding refused at open or as an update with the same text (a
//! typed `ModelParameter` error), a point refused with the same text in its
//! failure reasons (status `Failed`, the call succeeding), or a point served
//! with the Python runtime's values. Ignored by default and run on the
//! cases: `PYAMPLICOL_V4_CT_GUARD_CASES=<cases.json> cargo test --release
//! --test v4_counterterm_guards -- --ignored` (it fails without the
//! variable). This executable does not start or link Python.
use rusticol_core::RusticolErrorKind;
use rusticol_loop_sdk::{Arithmetic, PointStatus, Runtime, SourceOverrides};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize)]
struct Case {
    /// What the case is (shown on a failure).
    name: String,
    artifact: String,
    /// The physical momenta of every leg, 4 per leg (exact decimals).
    momenta: Vec<String>,
    mu_r2: String,
    parameters: BTreeMap<String, String>,
    /// "open" (the parameters at open) or "update" (after an open with the
    /// defaults).
    binding: String,
    arithmetic: String,
    #[serde(default)]
    digits: Option<u32>,
    /// The Python runtime's verdict: "binding" or "point" with `text`, or
    /// "served" with `virtual` (finite, single, double pole).
    verdict: String,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    r#virtual: Option<Vec<f64>>,
}

fn overrides(values: &BTreeMap<String, String>) -> SourceOverrides {
    values
        .iter()
        .map(|(name, value)| (name.clone(), [value.clone(), "0".to_owned()]))
        .collect()
}

#[test]
#[ignore = "needs PYAMPLICOL_V4_CT_GUARD_CASES (the Python property test's cases); run with --ignored"]
fn every_case_has_the_python_runtimes_verdict() {
    let path = std::env::var("PYAMPLICOL_V4_CT_GUARD_CASES")
        .expect("set PYAMPLICOL_V4_CT_GUARD_CASES to the property test's cases");
    let cases: Vec<Case> = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert!(!cases.is_empty());
    for case in &cases {
        let name = &case.name;
        let values = overrides(&case.parameters);
        let opened = match case.binding.as_str() {
            "open" => Runtime::open(&case.artifact, None, Some(&values), "auto"),
            "update" => Runtime::open(&case.artifact, None, None, "auto").and_then(|mut r| {
                r.update_parameters(&values)?;
                Ok(r)
            }),
            other => panic!("{name}: unknown binding {other:?}"),
        };
        if case.verdict == "binding" {
            let error = opened
                .err()
                .unwrap_or_else(|| panic!("{name}: binding served"));
            assert_eq!(error.kind(), RusticolErrorKind::ModelParameter, "{name}");
            assert_eq!(Some(error.message()), case.text.as_deref(), "{name}");
            continue;
        }
        let mut runtime = opened.unwrap_or_else(|e| panic!("{name}: {}", e.message()));
        runtime
            .set_arithmetic(Arithmetic::parse(&case.arithmetic, case.digits).unwrap())
            .unwrap();
        let result = runtime
            .evaluate_decimal(
                case.momenta.clone(),
                vec![0],
                vec![case.mu_r2.clone()],
                false,
                None,
            )
            .unwrap_or_else(|e| panic!("{name}: {}", e.message()));
        match case.verdict.as_str() {
            "point" => {
                assert_eq!(result.statuses, [PointStatus::Failed], "{name}");
                let diagnostics: serde_json::Value =
                    serde_json::from_str(&result.diagnostics_json).unwrap();
                let reasons = &diagnostics["failures"]["0"];
                let text = case.text.as_deref().unwrap();
                assert!(
                    reasons
                        .as_array()
                        .is_some_and(|items| items.iter().any(|item| item.as_str() == Some(text))),
                    "{name}: {reasons}"
                );
            }
            "served" => {
                assert_ne!(result.statuses, [PointStatus::Failed], "{name}");
                let expected = case.r#virtual.as_ref().unwrap();
                assert_eq!(result.virtual_values.len(), expected.len(), "{name}");
                for (got, want) in result.virtual_values.iter().zip(expected) {
                    assert!(
                        (got - want).abs() <= 1e-10 * want.abs(),
                        "{name}: {got} != {want}"
                    );
                }
            }
            other => panic!("{name}: unknown verdict {other:?}"),
        }
    }
}

// SPDX-License-Identifier: 0BSD

//! The branch guards of the lowered counterterms (refusal
//! `counterterm-parameter-branch`).
//!
//! The counterterm lowering resolves each UFO `cond` and `reglog` of a
//! counterterm coefficient once, on the nonzero side of the adjustable
//! parameters it depends on, and records the condition. Generation stores,
//! with the parameter program, one guard per base of every condition the
//! request's counterterm program reads (`native_trees._parameter_program`):
//! an expression that must not vanish, saved as an exact evaluator built
//! like the program's own outputs (the scalar front end's expressions and
//! helper functions, the same inputs; the renormalisation scale enters as
//! the point's `mu_R²`, the value the caller gives). The model's
//! counterterms differ between a zero and a nonzero value of such an
//! expression (the massless counterterm of a quark is not the massless
//! limit of the massive one), so a binding or a point at which a guard
//! vanishes, is singular or cannot be decided is refused.
//!
//! A guard is decided from the inputs as given, never from inputs first
//! rounded to the evaluation's carrier and taken as exact: its value is
//! exact (Gaussian-rational arithmetic on the exact values) where it is a
//! rational function of them, otherwise computed at two precisions from the
//! exact inputs and known when they agree to a quarter of it. A value that
//! vanishes, is singular or is unknown is refused. At an evaluation the
//! program computes its own outputs (and any condition it keeps) in the
//! carrier, from the inputs as the carrier holds them and in its own order of
//! operations, so the value must also stand out of that rounding: beyond
//! 2^(10 - p) times its sensitivity to relative changes of its inputs for a
//! carrier of p bits, else the point is undecided at the evaluation's
//! precision (a higher precision serves it). [`TreeProgram::bind`] decides every
//! guard at every evaluation (each distinct scale of a batch), and the
//! runtimes decide the guards that do not read the scale at every binding
//! ([`TreeProgram::check_counterterm_binding`]).
//!
//! [`TreeProgram::bind`]: super::TreeProgram::bind
//! [`TreeProgram::check_counterterm_binding`]: super::TreeProgram::check_counterterm_binding

use crate::{RusticolError, RusticolResult};
use serde::Deserialize;
use symbolica::domains::Ring;
use symbolica::domains::float::{Complex, Float, FloatField, SingleFloat as _};
use symbolica::domains::rational::Rational;
use symbolica::evaluate::{EvaluationError, ExpressionEvaluator};

/// The listed refusal (`refusals.LOOP_ADMISSION_REFUSALS`).
pub const REFUSAL_KEY: &str = "counterterm-parameter-branch";

/// The listed refusal's rule and remedy (`refusals.LOOP_ADMISSION_REFUSALS`,
/// `refusals.refusal_text`), word for word: the Python side compares them.
pub const RULE: &str = "the counterterm lowering resolves each cond and reglog once, on the \
     nonzero side of the adjustable parameters it depends on; the model's counterterms differ \
     between a zero and a nonzero value (the massless counterterm is not the massless limit of \
     the massive one), so the lowered counterterms hold only while that expression stays \
     nonzero";
pub const REMEDY: &str = "fix the parameter at generation (loop.preparation.fixed_parameters, \
     e.g. MB = \"0\"; the lowering then takes the zero side), give the parameters values at \
     which the expression is nonzero, or keep model.simplify = true so that the restriction \
     card fixes them";

/// The stored guards (`ParameterFile::counterterm_guards`).
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct GuardsFile {
    /// The model's name (what the refusal names).
    model: String,
    guards: Vec<GuardFile>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GuardFile {
    /// The expression in the model's parameters (what the refusal names).
    expression: String,
    /// The external parameter the expression is, when it is one (the
    /// refusal then offers fixing it to zero).
    #[serde(default)]
    parameter: Option<String>,
    /// The parameter-program inputs it reads (the scale's: `mu_R²`).
    reads: Vec<usize>,
    /// Its saved exact evaluator (`Evaluator.save()`, base64): one output on
    /// the parameter program's inputs.
    saved: String,
}

struct Guard {
    expression: String,
    parameter: Option<String>,
    reads: Vec<usize>,
    evaluator: ExpressionEvaluator<Complex<Rational>>,
}

/// A guard's value at a binding or a point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    NonZero,
    Zero,
    Singular,
    Undecided,
}

/// One broken guard: its expression, the external parameter it is (if it
/// is one), the values of what it reads, as given, and its decision.
#[derive(Clone, Debug)]
pub struct Violation {
    pub expression: String,
    pub parameter: Option<String>,
    pub values: Vec<(String, String)>,
    pub decision: Decision,
}

/// The guards of a parameter program.
pub(super) struct Guards {
    model: String,
    guards: Vec<Guard>,
}

impl Guards {
    /// Load the stored guards of a program of `width` inputs.
    pub(super) fn load(file: GuardsFile, width: usize) -> RusticolResult<Self> {
        use base64::Engine as _;
        let guards = file
            .guards
            .into_iter()
            .map(|guard| {
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(guard.saved.as_bytes())
                    .map_err(|e| invalid(format!("a counterterm guard's evaluator: {e}")))?;
                let evaluator = crate::engine::decode_exact_evaluator_state(&bytes)?;
                if evaluator.get_input_len() != width || evaluator.get_output_len() != 1 {
                    return Err(invalid(
                        "a counterterm guard's evaluator does not read the parameter program's \
                         inputs or has more than one output",
                    ));
                }
                if guard.reads.iter().any(|&input| input >= width) {
                    return Err(invalid("a counterterm guard reads no input of the program"));
                }
                Ok(Guard {
                    expression: guard.expression,
                    parameter: guard.parameter,
                    reads: guard.reads,
                    evaluator,
                })
            })
            .collect::<RusticolResult<Vec<_>>>()?;
        Ok(Self {
            model: file.model,
            guards,
        })
    }

    /// Whether a guard reads the renormalisation scale's input `scale`
    /// (decided per point, so a batch of mixed scales runs per scale).
    pub(super) fn read_scale(&self, scale: Option<usize>) -> bool {
        scale.is_some_and(|scale| self.guards.iter().any(|g| g.reads.contains(&scale)))
    }

    /// Refuse a binding (`values`, exact, in the program's input order) at
    /// which a guard that does not read the scale breaks: the guards a
    /// binding decides (the others are decided at every point). `place` is
    /// what the refusal calls it ("this binding").
    pub(super) fn check_binding(
        &self,
        names: &[String],
        values: &[Rational],
        scale: Option<usize>,
        place: &str,
    ) -> RusticolResult<()> {
        let _unlock = crate::licence::unlock();
        let inputs = complex_inputs(values, scale, None);
        let broken: Vec<Violation> = self
            .guards
            .iter()
            .filter(|guard| !scale.is_some_and(|s| guard.reads.contains(&s)))
            .filter_map(|guard| guard.violation(names, &inputs, None, scale))
            .collect();
        self.refuse(place, &broken)
    }

    /// Refuse an evaluation (`values` at each of `scales`, mu_R²) in a
    /// carrier of `precision` bits at which a guard breaks: every guard at
    /// every distinct scale, its value standing out of that carrier's
    /// rounding (`Guard::decide`).
    pub(super) fn check_points(
        &self,
        names: &[String],
        values: &[Rational],
        scales: &[Rational],
        scale: Option<usize>,
        precision: u32,
    ) -> RusticolResult<()> {
        let _unlock = crate::licence::unlock();
        let mut seen: Vec<&Rational> = Vec::new();
        for mu in scales {
            if seen.contains(&mu) {
                continue;
            }
            seen.push(mu);
            let inputs = complex_inputs(values, scale, Some(mu));
            let broken: Vec<Violation> = self
                .guards
                .iter()
                .filter_map(|guard| guard.violation(names, &inputs, Some(precision), scale))
                .collect();
            self.refuse("this evaluation", &broken)?;
        }
        Ok(())
    }

    fn refuse(&self, place: &str, broken: &[Violation]) -> RusticolResult<()> {
        if broken.is_empty() {
            return Ok(());
        }
        Err(RusticolError::model_parameter(refusal(
            &self.model,
            place,
            broken,
        )))
    }
}

/// The precision of a binding's decision of a guard that is not a rational
/// function of its inputs (the evaluations decide again at their own).
const BINDING_PRECISION: u32 = 256;

/// A guard's value at exact inputs.
enum Value {
    /// Exact (a rational function of the inputs), or certain to the shown
    /// digits (else: the difference of two precisions within a quarter of
    /// it).
    Known(Complex<Rational>),
    Singular,
    Unknown,
}

/// The margin, in bits, a guard's value keeps over the rounding of an
/// evaluation at the carrier's precision (`Guard::decide`).
const MARGIN_BITS: u32 = 10;
/// The relative step of the sensitivity's perturbations (2^-STEP_BITS).
const STEP_BITS: u64 = 64;

fn size(value: &Complex<Rational>) -> Rational {
    let (re, im) = (value.re.abs(), value.im.abs());
    if re > im { re } else { im }
}

impl Guard {
    fn violation(
        &self,
        names: &[String],
        inputs: &[Complex<Rational>],
        carrier: Option<u32>,
        scale: Option<usize>,
    ) -> Option<Violation> {
        let decision = self.decide(inputs, carrier);
        if decision == Decision::NonZero {
            return None;
        }
        let values = self
            .reads
            .iter()
            .map(|&input| {
                let value = decimal(&inputs[input].re);
                if Some(input) == scale {
                    ("mu_r2".to_owned(), value)
                } else {
                    (names[input].clone(), value)
                }
            })
            .collect();
        Some(Violation {
            expression: self.expression.clone(),
            parameter: self.parameter.clone(),
            values,
            decision,
        })
    }

    /// The guard's decision at the exact `inputs`: its value (`value`)
    /// vanishing, singular or unknown is refused. At an evaluation in a
    /// carrier of `carrier` bits the program computes its own outputs (and
    /// any condition it keeps) in that carrier, from the inputs it holds and
    /// in its own order of operations, so the value must also stand out of
    /// that rounding: beyond 2^(MARGIN_BITS - carrier) times its sensitivity
    /// to relative changes of the inputs it reads (`sum_i |x_i dg/dx_i|`,
    /// from exact perturbations), else it is undecided at the evaluation's
    /// precision (a higher precision serves the point). A binding
    /// (`carrier` none) is decided by the value alone.
    fn decide(&self, inputs: &[Complex<Rational>], carrier: Option<u32>) -> Decision {
        let reference = carrier.map_or(BINDING_PRECISION, |bits| 2 * bits.max(53) + 64);
        let value = match self.value(inputs, reference) {
            Value::Known(value) => value,
            Value::Singular => return Decision::Singular,
            Value::Unknown => return Decision::Undecided,
        };
        if value.re.is_zero() && value.im.is_zero() {
            return Decision::Zero;
        }
        let Some(bits) = carrier else {
            return Decision::NonZero;
        };
        let step = Rational::from(2).pow(STEP_BITS);
        let mut sensitivity = Rational::zero();
        for &input in &self.reads {
            let mut moved = inputs.to_vec();
            let shift = inputs[input].re.clone() / &step;
            if shift.is_zero() {
                continue;
            }
            moved[input] = Complex::new(inputs[input].re.clone() + &shift, Rational::zero());
            let Value::Known(at) = self.value(&moved, reference) else {
                return Decision::Undecided;
            };
            let change = Complex::new(at.re - &value.re, at.im - &value.im);
            sensitivity += size(&change) * &step;
        }
        let headroom = Rational::from(2).pow(u64::from(bits.max(53) - MARGIN_BITS));
        if size(&value) * headroom > sensitivity {
            Decision::NonZero
        } else {
            Decision::Undecided
        }
    }

    /// The guard's value at `inputs`: exactly where it is a rational
    /// function of them (an inversion of zero: singular), else at `bits`
    /// bits, known when it agrees with the same evaluator at a higher
    /// precision to a quarter of its size (both from the exact inputs), zero
    /// when both are exactly zero.
    fn value(&self, inputs: &[Complex<Rational>], bits: u32) -> Value {
        let ring = FloatField::from_rep(Complex::new(Rational::zero(), Rational::zero()));
        if let Ok(mut exact) = self.evaluator.clone().map_to_ring(&ring) {
            let mut out = vec![ring.zero()];
            match exact.try_evaluate_in_ring(inputs, &mut out, &ring) {
                Ok(()) => return Value::Known(out.swap_remove(0)),
                Err(EvaluationError::EvaluationFailed { reason, .. })
                    if reason.starts_with("Could not invert") =>
                {
                    return Value::Singular;
                }
                // Not a rational function of the inputs (a fractional power,
                // a function): evaluated numerically.
                Err(_) => {}
            }
        }
        let (Some(low), Some(high)) = (
            self.float_value(inputs, bits),
            self.float_value(inputs, 2 * bits + 64),
        ) else {
            return Value::Unknown;
        };
        let finite = |z: &Complex<Float>| z.re.is_finite() && z.im.is_finite();
        if !(finite(&low) && finite(&high)) {
            return Value::Singular;
        }
        let exact = |z: &Complex<Float>| Complex::new(z.re.to_rational(), z.im.to_rational());
        let (low, high) = (exact(&low), exact(&high));
        let error = size(&Complex::new(
            low.re.clone() - &high.re,
            low.im.clone() - &high.im,
        ));
        if high.re.is_zero() && high.im.is_zero() {
            return if error.is_zero() {
                Value::Known(high)
            } else {
                Value::Unknown
            };
        }
        if size(&high) > error * Rational::from(4) {
            Value::Known(high)
        } else {
            Value::Unknown
        }
    }

    /// The guard's value at `bits` bits of precision from the exact inputs
    /// (none where Symbolica cannot evaluate it there).
    fn float_value(&self, inputs: &[Complex<Rational>], bits: u32) -> Option<Complex<Float>> {
        let zero = Float::new(bits);
        let cast = |value: &Complex<Rational>| {
            Complex::new(zero.from_rational(&value.re), zero.from_rational(&value.im))
        };
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut evaluator = self.evaluator.clone().map_coeff_with_prec(&cast, bits);
            let arguments: Vec<Complex<Float>> = inputs.iter().map(|value| cast(value)).collect();
            let mut out = vec![cast(&Complex::new(Rational::zero(), Rational::zero()))];
            evaluator.try_evaluate(&arguments, &mut out).ok()?;
            Some(out.swap_remove(0))
        }))
        .ok()
        .flatten()
    }
}

/// The guards' inputs: the binding's exact values, the scale's entry its
/// `mu_R²` (zero at a binding, where no guard that reads it is decided).
fn complex_inputs(
    values: &[Rational],
    scale: Option<usize>,
    mu_r2: Option<&Rational>,
) -> Vec<Complex<Rational>> {
    values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let value = if Some(index) == scale {
                mu_r2.cloned().unwrap_or_else(Rational::zero)
            } else {
                value.clone()
            };
            Complex::new(value, Rational::zero())
        })
        .collect()
}

fn invalid(message: impl Into<String>) -> RusticolError {
    RusticolError::compatibility(format!("loop v2 trees: {}", message.into()))
}

/// `value` as a decimal when it has a finite one (a binding's decimal text,
/// a binary64 scale), else as its fraction.
pub fn decimal(value: &Rational) -> String {
    let mut scaled = value.clone();
    for places in 0..=1100usize {
        if scaled.is_integer() {
            let digits = scaled.numerator().to_string();
            let (sign, digits) = match digits.strip_prefix('-') {
                Some(rest) => ("-", rest.to_owned()),
                None => ("", digits),
            };
            if places == 0 {
                return format!("{sign}{digits}");
            }
            let padded = format!("{digits:0>width$}", width = places + 1);
            let (whole, fraction) = padded.split_at(padded.len() - places);
            let fraction = fraction.trim_end_matches('0');
            return if fraction.is_empty() {
                format!("{sign}{whole}")
            } else {
                format!("{sign}{whole}.{fraction}")
            };
        }
        // (A binary64 value has at most 1074 decimal places.)
        scaled = scaled * Rational::from(10);
    }
    value.to_string()
}

/// The refusal of `place` (a binding, an evaluation, the card in use)
/// against the guards `broken` of the counterterms of `model`: what
/// vanished (or is singular, or undecided), at which values, why, and the
/// remedies (fixing to zero offered for a guard that is one parameter).
pub fn refusal(model: &str, place: &str, broken: &[Violation]) -> String {
    format!(
        "{REFUSAL_KEY}: {}. Rule: {RULE}. Instead: {REMEDY}",
        message(model, place, broken)
    )
}

/// [`refusal`] without its key, rule and remedy (the Python refusal's
/// message, `refusals.refusal_text` adds them).
pub fn message(model: &str, place: &str, broken: &[Violation]) -> String {
    let plural = broken.len() > 1;
    let shown = broken
        .iter()
        .map(|v| v.expression.as_str())
        .collect::<Vec<_>>()
        .join(" and ");
    let clauses = broken
        .iter()
        .map(|v| {
            let values = v
                .values
                .iter()
                .map(|(name, value)| format!("{name} = {value}"))
                .collect::<Vec<_>>()
                .join(", ");
            let verb = match v.decision {
                Decision::Zero => format!("makes {} vanish", v.expression),
                Decision::Singular => format!("makes {} singular", v.expression),
                Decision::Undecided | Decision::NonZero => format!(
                    "leaves {} undecided at the evaluation's precision",
                    v.expression
                ),
            };
            if values.is_empty() {
                verb
            } else {
                format!("{verb} ({values})")
            }
        })
        .collect::<Vec<_>>()
        .join(" and ");
    let zeros: Vec<&str> = broken
        .iter()
        .filter(|v| v.decision == Decision::Zero)
        .filter_map(|v| v.parameter.as_deref())
        .collect();
    let rest: Vec<&str> = broken
        .iter()
        .filter(|v| !(v.decision == Decision::Zero && v.parameter.is_some()))
        .map(|v| v.expression.as_str())
        .collect();
    let mut remedies = Vec::new();
    if !zeros.is_empty() {
        let fixed = zeros
            .iter()
            .map(|name| format!("{name} = \"0\""))
            .collect::<Vec<_>>()
            .join(", ");
        let (them, value) = if zeros.len() > 1 {
            ("them", "nonzero values")
        } else {
            ("it", "a nonzero value")
        };
        remedies.push(format!(
            "fix {} to zero at generation, [loop.preparation] fixed_parameters = {{ {fixed} }}, \
             or give {them} {value}",
            zeros.join(" and ")
        ));
    }
    if !rest.is_empty() {
        let verb = if rest.len() > 1 { "are" } else { "is" };
        remedies.push(format!(
            "give the parameters values at which {} {verb} nonzero",
            rest.join(" and ")
        ));
    }
    let of_model = if model.is_empty() {
        String::new()
    } else {
        format!(" of the model '{model}'")
    };
    let they = if plural { "they cannot" } else { "it cannot" };
    format!(
        "the counterterms{of_model} were lowered with {shown} nonzero (the nonzero branch of a \
         UFO cond or reglog), but {place} {clauses}: the model's counterterms differ between a \
         zero and a nonzero value (the massless counterterm is not the massless limit of the \
         massive one), so {they} cross zero after generation; {}",
        remedies.join("; ")
    )
}

/// Whether `error` is a refusal of [`Guards`] (its key starts its message).
pub fn is_counterterm_branch(error: &RusticolError) -> bool {
    error.message().starts_with(&format!("{REFUSAL_KEY}: "))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn violation(expression: &str, parameter: Option<&str>, values: &[(&str, &str)]) -> Violation {
        Violation {
            expression: expression.to_owned(),
            parameter: parameter.map(str::to_owned),
            values: values
                .iter()
                .map(|(n, v)| ((*n).to_owned(), (*v).to_owned()))
                .collect(),
            decision: Decision::Zero,
        }
    }

    #[test]
    fn decimals_are_the_values_as_given() {
        let r = |n: i64, d: i64| Rational::from((n, d));
        assert_eq!(decimal(&r(5, 1)), "5");
        assert_eq!(decimal(&r(-47, 10)), "-4.7");
        assert_eq!(decimal(&r(10000, 1)), "10000");
        assert_eq!(decimal(&r(1, 3)), "1/3");
        assert_eq!(decimal(&r(9007199254740993, 1)), "9007199254740993");
    }

    #[test]
    fn the_refusal_names_the_expression_and_offers_zero_for_a_parameter() {
        let one = refusal(
            "loop_sm",
            "this binding",
            &[violation("MB", Some("MB"), &[("MB", "0")])],
        );
        assert!(one.starts_with(
            "counterterm-parameter-branch: the counterterms of the model 'loop_sm' were \
             lowered with MB nonzero (the nonzero branch of a UFO cond or reglog), but this \
             binding makes MB vanish (MB = 0): "
        ));
        assert!(one.contains(
            "so it cannot cross zero after generation; fix MB to zero at generation, \
             [loop.preparation] fixed_parameters = { MB = \"0\" }, or give it a nonzero value. \
             Rule: "
        ));
        let difference = refusal(
            "loop_sm",
            "this binding",
            &[violation("-MB+aEWM1", None, &[("MB", "5"), ("aEWM1", "5")])],
        );
        assert!(difference.contains("makes -MB+aEWM1 vanish (MB = 5, aEWM1 = 5)"));
        assert!(difference.contains("give the parameters values at which -MB+aEWM1 is nonzero."));
        assert!(!difference.contains("fixed_parameters = {"));
        let two = message(
            "loop_sm",
            "the card in use",
            &[
                violation("MB", Some("MB"), &[("MB", "0")]),
                violation("MC", Some("MC"), &[("MC", "0")]),
            ],
        );
        assert!(two.contains(
            "were lowered with MB and MC nonzero (the nonzero branch of a UFO cond or reglog), \
             but the card in use makes MB vanish (MB = 0) and makes MC vanish (MC = 0)"
        ));
        assert!(two.ends_with(
            "fix MB and MC to zero at generation, [loop.preparation] fixed_parameters = \
             { MB = \"0\", MC = \"0\" }, or give them nonzero values"
        ));
        let error = RusticolError::model_parameter(one);
        assert!(is_counterterm_branch(&error));
    }
}

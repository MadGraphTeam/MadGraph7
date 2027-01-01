// SPDX-License-Identifier: 0BSD

use crate::{RUNTIME_PHYSICS_SCHEMA_VERSION, RusticolError, RusticolResult};
use bincode::Decode;
#[cfg(any(feature = "python-generation-bridge", test))]
use bincode::Encode;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, Decode, Deserialize, Eq, PartialEq, Serialize)]
#[cfg_attr(any(feature = "python-generation-bridge", test), derive(Encode))]
#[serde(rename_all = "lowercase")]
pub enum ColorAccuracy {
    Lc,
    Nlc,
    Full,
    /// Leading degree of the formal 1/N_c expansion (U(1)-subtraction pieces
    /// graded); one contracted colour component per reported N_c degree.
    #[serde(rename = "strict-lc")]
    StrictLc,
    /// Leading three degrees of the formal 1/N_c expansion.
    #[serde(rename = "strict-nlc")]
    StrictNlc,
}

impl ColorAccuracy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lc => "lc",
            Self::Nlc => "nlc",
            Self::Full => "full",
            Self::StrictLc => "strict-lc",
            Self::StrictNlc => "strict-nlc",
        }
    }

    /// Whether the accuracy is a truncation of the formal 1/N_c expansion.
    pub fn is_strict(self) -> bool {
        matches!(self, Self::StrictLc | Self::StrictNlc)
    }
}

impl std::fmt::Display for ColorAccuracy {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

#[derive(Clone, Copy, Debug, Decode, Deserialize, Eq, PartialEq, Serialize)]
#[cfg_attr(any(feature = "python-generation-bridge", test), derive(Encode))]
#[serde(rename_all = "lowercase")]
pub enum ParticleRole {
    Initial,
    Final,
}

#[derive(Clone, Copy, Debug, Decode, Deserialize, Eq, PartialEq, Serialize)]
#[cfg_attr(any(feature = "python-generation-bridge", test), derive(Encode))]
#[serde(rename_all = "kebab-case")]
pub enum ParameterKind {
    Normalization,
    Mass,
    Width,
    Coupling,
    External,
    Derived,
}

#[derive(Clone, Copy, Debug, Decode, Deserialize, Eq, PartialEq, Serialize)]
#[cfg_attr(any(feature = "python-generation-bridge", test), derive(Encode))]
pub enum ReductionKind {
    #[serde(rename = "lc-diagonal")]
    LcDiagonal,
    #[serde(rename = "contracted-color")]
    ContractedColor,
}

#[derive(Clone, Debug, Decode, Deserialize, PartialEq, Serialize)]
#[cfg_attr(any(feature = "python-generation-bridge", test), derive(Encode))]
#[serde(deny_unknown_fields)]
pub struct Coverage {
    pub helicities: String,
    pub color: String,
    pub color_kind: String,
    pub structural_zero_helicity_count: usize,
}

#[derive(Clone, Debug, Decode, Deserialize, Eq, PartialEq, Serialize)]
#[cfg_attr(any(feature = "python-generation-bridge", test), derive(Encode))]
#[serde(deny_unknown_fields)]
pub struct ExternalParticle {
    pub index: usize,
    pub label: usize,
    pub particle: String,
    pub pdg: i32,
    pub role: ParticleRole,
    pub momentum_slot: usize,
    pub momentum_components: [String; 4],
}

#[derive(Clone, Debug, Decode, Deserialize, PartialEq, Serialize)]
#[cfg_attr(any(feature = "python-generation-bridge", test), derive(Encode))]
#[serde(deny_unknown_fields)]
pub struct Helicity {
    pub id: String,
    pub index: usize,
    pub values: Vec<i32>,
    pub computed: bool,
    pub structural_zero: bool,
    pub representative_id: String,
    pub coefficient: f64,
}

#[derive(Clone, Debug, Decode, Deserialize, PartialEq, Serialize)]
#[cfg_attr(any(feature = "python-generation-bridge", test), derive(Encode))]
#[serde(deny_unknown_fields)]
pub struct LcColorFlow {
    pub id: String,
    pub index: usize,
    pub word: Vec<usize>,
    pub computed: bool,
    pub representative_id: String,
    pub coefficient: f64,
}

#[derive(Clone, Debug, Decode, Deserialize, Eq, PartialEq, Serialize)]
#[cfg_attr(any(feature = "python-generation-bridge", test), derive(Encode))]
#[serde(deny_unknown_fields)]
pub struct ContractedColor {
    pub id: String,
    pub index: usize,
    pub description: String,
    /// The N_c degree whose contribution this component reports, in an
    /// artifact graded by power of N_c (strict colour, graded full colour).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nc_degree: Option<i32>,
}

#[derive(Clone, Debug, Decode, Deserialize, PartialEq, Serialize)]
#[cfg_attr(any(feature = "python-generation-bridge", test), derive(Encode))]
#[serde(tag = "kind")]
pub enum ColorComponent {
    #[serde(rename = "lc-flow")]
    LcFlow(LcColorFlow),
    #[serde(rename = "contracted-color")]
    ContractedColor(ContractedColor),
}

impl ColorComponent {
    pub fn id(&self) -> &str {
        match self {
            Self::LcFlow(value) => &value.id,
            Self::ContractedColor(value) => &value.id,
        }
    }

    pub fn index(&self) -> usize {
        match self {
            Self::LcFlow(value) => value.index,
            Self::ContractedColor(value) => value.index,
        }
    }

    pub fn coefficient(&self) -> f64 {
        match self {
            Self::LcFlow(value) => value.coefficient,
            Self::ContractedColor(_) => 1.0,
        }
    }
}

#[derive(Clone, Debug, Decode, Deserialize, PartialEq, Serialize)]
#[cfg_attr(any(feature = "python-generation-bridge", test), derive(Encode))]
#[serde(deny_unknown_fields)]
pub struct ReductionGroup {
    pub id: String,
    pub representative_helicity_id: String,
    pub representative_color_id: String,
    pub physical_helicity_ids: Vec<String>,
    pub physical_color_ids: Vec<String>,
}

#[derive(Clone, Debug, Decode, Deserialize, PartialEq, Serialize)]
#[cfg_attr(any(feature = "python-generation-bridge", test), derive(Encode))]
#[serde(deny_unknown_fields)]
pub struct Reduction {
    pub kind: ReductionKind,
    pub groups: Vec<ReductionGroup>,
}

#[derive(Clone, Debug, Decode, Deserialize, PartialEq, Serialize)]
#[cfg_attr(any(feature = "python-generation-bridge", test), derive(Encode))]
#[serde(deny_unknown_fields)]
pub struct ModelParameter {
    pub name: String,
    pub kind: ParameterKind,
    pub default_real: f64,
    pub default_imaginary: f64,
    pub mutable: bool,
}

#[derive(Clone, Debug, Decode, Deserialize, Eq, PartialEq, Serialize)]
#[cfg_attr(any(feature = "python-generation-bridge", test), derive(Encode))]
#[serde(deny_unknown_fields)]
pub struct SelectorCapabilities {
    pub helicity: bool,
    pub color_flow: bool,
    pub contracted_color: bool,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ProcessPhysics {
    pub schema_version: u32,
    pub kind: String,
    pub process_id: String,
    pub process: String,
    pub color_accuracy: ColorAccuracy,
    pub coverage: Coverage,
    pub external_particles: Vec<ExternalParticle>,
    pub helicities: Vec<Helicity>,
    pub color_components: Vec<ColorComponent>,
    pub reduction: Reduction,
    pub model_parameters: Vec<ModelParameter>,
    pub selectors: SelectorCapabilities,
    #[serde(default)]
    pub extensions: BTreeMap<String, Value>,
}

impl ProcessPhysics {
    /// The N_c degree of every colour component of a graded artifact, in
    /// component order; `None` unless every component is a contracted colour
    /// with a degree.
    pub fn nc_degrees(&self) -> Option<Vec<i32>> {
        if self.color_components.is_empty() {
            return None;
        }
        self.color_components
            .iter()
            .map(|component| match component {
                ColorComponent::ContractedColor(color) => color.nc_degree,
                ColorComponent::LcFlow(_) => None,
            })
            .collect()
    }

    pub fn from_json(bytes: &[u8], path: &str) -> RusticolResult<Self> {
        let value: Self = serde_json::from_slice(bytes).map_err(|error| {
            RusticolError::serialization(format!(
                "could not parse runtime physics payload {path:?}: {error}"
            ))
        })?;
        value.validate()?;
        Ok(value)
    }

    pub fn validate(&self) -> RusticolResult<()> {
        if self.schema_version != RUNTIME_PHYSICS_SCHEMA_VERSION
            || self.kind != "pyamplicol-resolved-physics"
        {
            let own = crate::artifact::rusticol_package_version();
            return Err(RusticolError::compatibility(format!(
                "unsupported runtime physics kind {:?} schema {} (this pyAmpliCol reads runtime physics version {RUNTIME_PHYSICS_SCHEMA_VERSION}); this pyAmpliCol {own} does not read it: regenerate the artifact with pyAmpliCol {own}",
                self.kind, self.schema_version
            )));
        }
        if self.external_particles.len() < 3 || self.helicities.is_empty() {
            return Err(RusticolError::artifact(
                "runtime physics requires at least three particles and one helicity",
            ));
        }
        if self.process.is_empty()
            || !matches!(self.coverage.helicities.as_str(), "complete" | "selected")
            || !matches!(
                self.coverage.color.as_str(),
                "complete" | "selected" | "contracted"
            )
            || !matches!(
                self.coverage.color_kind.as_str(),
                "physical-lc-flows" | "contracted-color"
            )
        {
            return Err(RusticolError::artifact(
                "runtime physics has an invalid process or coverage value",
            ));
        }
        validate_process_id(&self.process_id, "process id")?;
        let expected_components = ["E", "px", "py", "pz"];
        let mut momentum_slots = BTreeSet::new();
        for (index, particle) in self.external_particles.iter().enumerate() {
            if particle.index != index || particle.label != index + 1 {
                return Err(RusticolError::artifact(format!(
                    "external particle {index} has inconsistent index/label metadata"
                )));
            }
            if particle.particle.is_empty() {
                return Err(RusticolError::artifact(format!(
                    "external particle {index} has an empty particle name"
                )));
            }
            if !momentum_slots.insert(particle.momentum_slot) {
                return Err(RusticolError::artifact(format!(
                    "external particle {index} reuses momentum slot {}",
                    particle.momentum_slot
                )));
            }
            if particle
                .momentum_components
                .iter()
                .map(String::as_str)
                .ne(expected_components)
            {
                return Err(RusticolError::artifact(format!(
                    "external particle {index} must use momentum components [E, px, py, pz]"
                )));
            }
        }
        if momentum_slots != (0..self.external_particles.len()).collect::<BTreeSet<_>>() {
            return Err(RusticolError::artifact(
                "external particle momentum slots must form a complete zero-based permutation",
            ));
        }

        let mut helicity_ids = BTreeMap::new();
        for (index, helicity) in self.helicities.iter().enumerate() {
            validate_public_id(&helicity.id, "helicity id")?;
            validate_public_id(&helicity.representative_id, "representative helicity id")?;
            if helicity.index != index || helicity.values.len() != self.external_particles.len() {
                return Err(RusticolError::artifact(format!(
                    "helicity {} has inconsistent index or particle count",
                    helicity.id
                )));
            }
            if !helicity.coefficient.is_finite() || helicity.coefficient < 0.0 {
                return Err(RusticolError::artifact(format!(
                    "helicity {} has an invalid reduction coefficient",
                    helicity.id
                )));
            }
            if helicity_ids
                .insert(helicity.id.as_str(), helicity)
                .is_some()
            {
                return Err(RusticolError::artifact(format!(
                    "duplicate helicity id {:?}",
                    helicity.id
                )));
            }
        }
        for helicity in &self.helicities {
            if !helicity_ids.contains_key(helicity.representative_id.as_str()) {
                return Err(RusticolError::artifact(format!(
                    "helicity {} references unknown representative {:?}",
                    helicity.id, helicity.representative_id
                )));
            }
            if helicity.structural_zero && helicity.computed {
                return Err(RusticolError::artifact(format!(
                    "structural-zero helicity {} may not be marked computed",
                    helicity.id
                )));
            }
            if helicity.structural_zero && helicity.coefficient != 0.0 {
                return Err(RusticolError::artifact(format!(
                    "structural-zero helicity {} must have a zero reduction coefficient",
                    helicity.id
                )));
            }
            if !helicity.structural_zero {
                if helicity.coefficient <= 0.0 {
                    return Err(RusticolError::artifact(format!(
                        "nonzero helicity {} must have a positive reduction coefficient",
                        helicity.id
                    )));
                }
                let representative = helicity_ids
                    .get(helicity.representative_id.as_str())
                    .expect("representative existence checked");
                if !representative.computed || representative.structural_zero {
                    return Err(RusticolError::artifact(format!(
                        "helicity {} references a non-computed representative {:?}",
                        helicity.id, helicity.representative_id
                    )));
                }
                if helicity.computed && helicity.representative_id != helicity.id {
                    return Err(RusticolError::artifact(format!(
                        "computed helicity {} must represent itself",
                        helicity.id
                    )));
                }
            }
        }
        let structural_zeros = self
            .helicities
            .iter()
            .filter(|helicity| helicity.structural_zero)
            .count();
        if structural_zeros != self.coverage.structural_zero_helicity_count {
            return Err(RusticolError::artifact(format!(
                "coverage declares {} structural-zero helicities, metadata contains {structural_zeros}",
                self.coverage.structural_zero_helicity_count
            )));
        }

        let mut color_ids = BTreeMap::new();
        for (index, color) in self.color_components.iter().enumerate() {
            validate_color_id(color.id())?;
            if color.index() != index
                || !color.coefficient().is_finite()
                || color.coefficient() < 0.0
            {
                return Err(RusticolError::artifact(format!(
                    "color component {} has an invalid index or coefficient",
                    color.id()
                )));
            }
            if color_ids.insert(color.id(), color).is_some() {
                return Err(RusticolError::artifact(format!(
                    "duplicate color component id {:?}",
                    color.id()
                )));
            }
            if let ColorComponent::LcFlow(flow) = color {
                if flow
                    .word
                    .iter()
                    .any(|label| *label == 0 || *label > self.external_particles.len())
                {
                    return Err(RusticolError::artifact(format!(
                        "LC color component {} contains an out-of-range external label",
                        flow.id
                    )));
                }
            } else if let ColorComponent::ContractedColor(color) = color
                && color.description.is_empty()
            {
                return Err(RusticolError::artifact(format!(
                    "contracted color component {} has an empty description",
                    color.id
                )));
            }
        }
        for color in &self.color_components {
            if let ColorComponent::LcFlow(flow) = color {
                let Some(representative) = color_ids.get(flow.representative_id.as_str()) else {
                    return Err(RusticolError::artifact(format!(
                        "color component {} references unknown representative {:?}",
                        flow.id, flow.representative_id
                    )));
                };
                let ColorComponent::LcFlow(representative) = representative else {
                    return Err(RusticolError::artifact(format!(
                        "LC color component {} references a contracted representative",
                        flow.id
                    )));
                };
                if !representative.computed {
                    return Err(RusticolError::artifact(format!(
                        "LC color component {} references a non-computed representative {:?}",
                        flow.id, flow.representative_id
                    )));
                }
                if flow.computed && flow.representative_id != flow.id {
                    return Err(RusticolError::artifact(format!(
                        "computed LC color component {} must represent itself",
                        flow.id
                    )));
                }
            }
        }
        match self.color_accuracy {
            ColorAccuracy::Lc => {
                if self.color_components.is_empty()
                    || self
                        .color_components
                        .iter()
                        .any(|item| !matches!(item, ColorComponent::LcFlow(_)))
                {
                    return Err(RusticolError::artifact(
                        "LC physics requires one or more physical LC color flows",
                    ));
                }
                if self.reduction.kind != ReductionKind::LcDiagonal
                    || self.coverage.color_kind != "physical-lc-flows"
                    || !self.selectors.color_flow
                    || self.selectors.contracted_color
                {
                    return Err(RusticolError::artifact(
                        "LC physics has inconsistent reduction, coverage, or selector metadata",
                    ));
                }
            }
            ColorAccuracy::Nlc
            | ColorAccuracy::Full
            | ColorAccuracy::StrictLc
            | ColorAccuracy::StrictNlc => {
                if let Some(degrees) = self.nc_degrees() {
                    // Graded: one contracted component per N_c degree,
                    // strictly decreasing (strict colour always is).
                    if degrees.is_empty() || degrees.windows(2).any(|pair| pair[0] <= pair[1]) {
                        return Err(RusticolError::artifact(
                            "graded physics requires contracted color components with strictly decreasing N_c degrees",
                        ));
                    }
                    if self.color_accuracy == ColorAccuracy::Nlc {
                        return Err(RusticolError::artifact(
                            "the inherited NLC approximation has no N_c degrees",
                        ));
                    }
                } else if self.color_accuracy.is_strict()
                    || self.color_components.len() != 1
                    || !matches!(
                        self.color_components.first(),
                        Some(ColorComponent::ContractedColor(ContractedColor {
                            index: 0,
                            nc_degree: None,
                            ..
                        }))
                    )
                {
                    return Err(RusticolError::artifact(
                        "NLC/full physics requires exactly one contracted color component; strict colour one per N_c degree",
                    ));
                }
                if self.reduction.kind != ReductionKind::ContractedColor
                    || self.coverage.color != "contracted"
                    || self.coverage.color_kind != "contracted-color"
                    || self.selectors.color_flow
                    || self.selectors.contracted_color
                {
                    return Err(RusticolError::artifact(
                        "NLC/full physics has inconsistent reduction, coverage, or selector metadata",
                    ));
                }
            }
        }

        let mut parameter_names = BTreeSet::new();
        for parameter in &self.model_parameters {
            if parameter.name.is_empty()
                || !parameter_names.insert(&parameter.name)
                || !parameter.default_real.is_finite()
                || !parameter.default_imaginary.is_finite()
                || (parameter.kind == ParameterKind::Derived && parameter.mutable)
            {
                return Err(RusticolError::artifact(format!(
                    "invalid or duplicate model parameter {:?}",
                    parameter.name
                )));
            }
        }

        let mut seen_groups = BTreeSet::new();
        for group in &self.reduction.groups {
            validate_public_id(&group.id, "reduction group id")?;
            if !seen_groups.insert(&group.id) {
                return Err(RusticolError::artifact(format!(
                    "duplicate reduction group id {:?}",
                    group.id
                )));
            }
            if group.physical_helicity_ids.is_empty() || group.physical_color_ids.is_empty() {
                return Err(RusticolError::artifact(format!(
                    "reduction group {} has an empty physical expansion",
                    group.id
                )));
            }
            let has_representative_helicity =
                helicity_ids.contains_key(group.representative_helicity_id.as_str());
            let has_representative_color =
                color_ids.contains_key(group.representative_color_id.as_str());
            if !has_representative_helicity || !has_representative_color {
                return Err(RusticolError::artifact(format!(
                    "reduction group {} references an unknown representative: helicity {:?} present={has_representative_helicity}, color {:?} present={has_representative_color}; available colors={:?}",
                    group.id,
                    group.representative_helicity_id,
                    group.representative_color_id,
                    color_ids.keys().collect::<Vec<_>>(),
                )));
            }
            if !group
                .physical_helicity_ids
                .contains(&group.representative_helicity_id)
                || !group
                    .physical_color_ids
                    .contains(&group.representative_color_id)
            {
                return Err(RusticolError::artifact(format!(
                    "reduction group {} does not include its representative in its physical expansion",
                    group.id
                )));
            }
            let mut physical_helicities = BTreeSet::new();
            for id in &group.physical_helicity_ids {
                if !helicity_ids.contains_key(id.as_str()) || !physical_helicities.insert(id) {
                    return Err(RusticolError::artifact(format!(
                        "reduction group {} has an unknown or duplicate helicity {:?}",
                        group.id, id
                    )));
                }
            }
            let mut physical_colors = BTreeSet::new();
            for id in &group.physical_color_ids {
                if !color_ids.contains_key(id.as_str()) || !physical_colors.insert(id) {
                    return Err(RusticolError::artifact(format!(
                        "reduction group {} has an unknown or duplicate color {:?}",
                        group.id, id
                    )));
                }
            }
        }
        Ok(())
    }
}

/// A process id: a public id that also names a path component (255 bytes,
/// the file-name limit of the supported platforms).
fn validate_process_id(value: &str, description: &str) -> RusticolResult<()> {
    if value.len() > 255 {
        return Err(RusticolError::artifact(format!(
            "invalid {description} {value:?}: a path-component id holds at most 255 bytes"
        )));
    }
    validate_public_id(value, description)
}

/// A public id's characters. Helicity, colour and reduction-group ids grow
/// with the legs (`h:+1,-1,...`, `flow:...`) and name no path: no length cap.
fn validate_public_id(value: &str, description: &str) -> RusticolResult<()> {
    let valid = !value.is_empty()
        && value.bytes().enumerate().all(|(index, byte)| {
            byte.is_ascii_alphanumeric()
                || (index > 0 && matches!(byte, b'.' | b'_' | b':' | b'+' | b',' | b'~' | b'-'))
        });
    if !valid {
        return Err(RusticolError::artifact(format!(
            "invalid {description} {value:?}"
        )));
    }
    Ok(())
}

/// A colour id: a public id whose `flow:` word may also separate the closed
/// traces of a lines-and-traces flow with `|` (`flow:3,4|1,2`); the open-line
/// word is empty for two or more traces without an open line
/// (`flow:|1,2|3,4`).
fn validate_color_id(value: &str) -> RusticolResult<()> {
    match value.strip_prefix("flow:") {
        Some(word) if word.contains('|') => {
            let parts = word.split('|').collect::<Vec<_>>();
            if parts.iter().enumerate().any(|(index, part)| {
                (part.is_empty() && (index > 0 || parts.len() < 3))
                    || !part
                        .bytes()
                        .all(|byte| byte.is_ascii_digit() || byte == b',')
            }) {
                return Err(RusticolError::artifact(format!(
                    "invalid color id {value:?}"
                )));
            }
            Ok(())
        }
        _ => validate_public_id(value, "color id"),
    }
}

#[cfg(test)]
#[path = "metadata_tests.rs"]
mod tests;

/// The canonical spelling of a leading-colour flow word given in any
/// spelling (a stored flow read on another leg order): open colour lines,
/// each from a fundamental label (3) through adjoint labels (8) to an
/// antifundamental label (-3), ordered by their fundamental label, the
/// order the leading-colour plan writes them in (`color.plan_build`, the
/// on-the-fly selector's canonical block order), or one adjoint trace
/// rotated to start at its smallest label. `colour(label)` is a 1-based
/// label's representation with every leg outgoing. `None` for a word of
/// another shape (a caller keeps it as given).
pub fn canonical_lc_flow_word(
    word: &[usize],
    colour: impl Fn(usize) -> Option<i32>,
) -> Option<Vec<usize>> {
    if word.is_empty() {
        return Some(Vec::new());
    }
    if word.iter().all(|label| colour(*label) == Some(8)) {
        let start = word
            .iter()
            .enumerate()
            .min_by_key(|(_, label)| **label)
            .map(|(index, _)| index)?;
        return Some(
            word[start..]
                .iter()
                .chain(&word[..start])
                .copied()
                .collect(),
        );
    }
    let mut blocks: Vec<&[usize]> = Vec::new();
    let mut start = 0;
    while start < word.len() {
        if colour(word[start]) != Some(3) {
            return None;
        }
        let mut end = start + 1;
        while end < word.len() && colour(word[end]) == Some(8) {
            end += 1;
        }
        if end >= word.len() || colour(word[end]) != Some(-3) {
            return None;
        }
        blocks.push(&word[start..=end]);
        start = end + 1;
    }
    blocks.sort_by_key(|block| block[0]);
    Some(blocks.concat())
}

#[cfg(test)]
mod canonical_flow_tests {
    use super::canonical_lc_flow_word;

    #[test]
    fn open_lines_sort_by_their_fundamental_label_and_traces_start_at_the_smallest() {
        // u d > u d: legs 3, 4 outgoing quarks (3), 1, 2 incoming quarks (-3).
        let quarks = |label: usize| Some(if label >= 3 { 3 } else { -3 });
        assert_eq!(
            canonical_lc_flow_word(&[4, 2, 3, 1], quarks),
            Some(vec![3, 1, 4, 2])
        );
        assert_eq!(
            canonical_lc_flow_word(&[3, 2, 4, 1], quarks),
            Some(vec![3, 2, 4, 1])
        );
        // g u > g u: gluons 1, 3; incoming u 2 (-3), outgoing u 4 (3).
        let mixed = |label: usize| {
            Some(match label {
                1 | 3 => 8,
                2 => -3,
                _ => 3,
            })
        };
        assert_eq!(
            canonical_lc_flow_word(&[4, 3, 1, 2], mixed),
            Some(vec![4, 3, 1, 2])
        );
        let gluons = |_: usize| Some(8);
        assert_eq!(
            canonical_lc_flow_word(&[3, 4, 1, 2], gluons),
            Some(vec![1, 2, 3, 4])
        );
        assert_eq!(canonical_lc_flow_word(&[], gluons), Some(vec![]));
        // Not a flow: a line starting at an antifundamental label.
        assert_eq!(canonical_lc_flow_word(&[1, 3, 2, 4], quarks), None);
        assert_eq!(canonical_lc_flow_word(&[3, 1, 4], quarks), None);
    }
}

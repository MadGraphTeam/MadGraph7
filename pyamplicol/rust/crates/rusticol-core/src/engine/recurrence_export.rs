// SPDX-License-Identifier: 0BSD

//! Cold, static export of the resolved batched LC recurrence program.
//!
//! This reads the same process binding and source domains as the loader and
//! resolves them at the runtime's current model parameters. It never evaluates
//! a phase-space point and adds no state to the ordinary execution path.

use super::recurrence_export_executors::{export_executors, export_source_templates};
use super::recurrence_process_pack::{ProcessDirectExecutorBinding, ProcessDirectExecutorPack};
use super::*;
use crate::engine::evaluator::recurrence_source_direct::DirectSourceDispatchDomainSpec;
use crate::recurrence::direct_backend::{DirectCurrentClearRange, DirectStageClearRanges};
use crate::recurrence::direct_export::{
    DirectExportInstruction, DirectExportKernelBinding, DirectExportSource, ExportComplex,
    export_direct_body,
};
use crate::recurrence::direct_runtime::DirectReplaySelectorPlan;
use crate::recurrence::{DirectNodeKind, DirectRecurrencePlan, RecurrenceStrategy};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde_json::json;

/// The versioned, self-contained result of [`NativeRuntime::export_recurrence`].
#[derive(Clone, Debug, Serialize)]
pub struct RecurrenceExport {
    /// The layout only; what a reader must implement is `required_features`.
    pub schema_version: u32,
    pub rusticol_version: String,
    pub artifact_id: String,
    /// Sorted features the programs use; a reader refuses any it does not know.
    pub required_features: Vec<String>,
    pub parameters: Vec<RecurrenceExportParameter>,
    pub programs: Vec<RecurrenceExportProgram>,
    pub kernels: Vec<RecurrenceExportKernel>,
}

#[derive(Clone, Debug, Serialize)]
pub struct RecurrenceExportParameter {
    pub name: String,
    pub value: ExportComplex,
}

#[derive(Clone, Debug, Serialize)]
pub struct RecurrenceExportKernel {
    pub sha256: String,
    /// Base64-encoded unmodified saved `.plane.symjit` application bytes.
    pub application_base64: String,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RecurrenceExportLeg {
    pub pdg: i32,
    pub name: String,
    pub role: crate::ParticleRole,
}

#[derive(Clone, Debug, Serialize)]
pub struct RecurrenceExportCrossing {
    pub program_leg: usize,
    pub caller_leg: usize,
    pub sign: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct RecurrenceExportMomentumTerm {
    pub leg: u32,
    pub coefficient: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct RecurrenceExportCurrent {
    pub semantic_id: u32,
    /// Instructions address these physical component offsets. Ranges may be
    /// reused by semantic currents with disjoint lifetimes.
    pub current: u32,
    pub component_count: u16,
    pub physical_type: Option<String>,
    pub initial_state: String,
    pub stage: u16,
    pub first_use: u32,
    pub last_use: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct RecurrenceExportHelicity {
    pub id: String,
    pub helicities: Vec<i32>,
}

#[derive(Clone, Debug, Serialize)]
pub struct RecurrenceExportAlphaS {
    pub parameter: String,
    pub value: ExportComplex,
    /// Present only for a homogeneous QCD order. Mixed-order programs have
    /// no single alpha_s exponent.
    pub squared_amplitude_power: Option<u32>,
}

#[derive(Clone, Debug, Serialize)]
pub struct RecurrenceExportReduction {
    pub helicity_output: usize,
    pub amplitude: u32,
    /// First perform the non-fused complex multiply by this resolved replay
    /// scale, even for (1,0). Then compute fma(re,re,im*im), multiply by weight,
    /// and add to the output in the serialized reduction order.
    pub amplitude_scale: ExportComplex,
    /// Union execution skips replay entirely, rather than multiplying by one.
    pub apply_amplitude_scale: bool,
    pub weight: f64,
    /// Pattern-resolved templates (schema 3): square the signed sum of these
    /// scaled amplitudes instead of `amplitude` alone, which is the first term.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pattern_terms: Option<Vec<RecurrenceExportPatternTerm>>,
}

/// One amplitude of a pattern-resolved reduction; its sign is the program's
/// `pattern_signs[pattern]`.
#[derive(Clone, Debug, Serialize)]
pub struct RecurrenceExportPatternTerm {
    pub amplitude: u32,
    pub pattern: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct RecurrenceExportRun {
    /// Source variants in the encounter order of `program.body` source slots.
    pub sources: Vec<DirectExportSource>,
    pub reduction: Vec<RecurrenceExportReduction>,
}

#[derive(Clone, Debug, Serialize)]
pub struct RecurrenceExportProgram {
    pub process_key: String,
    pub process: String,
    pub representative_process_key: String,
    pub representative_colour_id: String,
    pub colour_id: String,
    pub external_count: usize,
    pub legs: Vec<RecurrenceExportLeg>,
    pub caller_legs: Vec<RecurrenceExportLeg>,
    pub crossing: Option<Vec<RecurrenceExportCrossing>>,
    /// Ordered sums, each starting at positive zero. Momentum terms refer to
    /// program legs; apply `crossing` to caller momenta before these sums.
    pub momentum_forms: Vec<Vec<RecurrenceExportMomentumTerm>>,
    pub currents: Vec<RecurrenceExportCurrent>,
    pub current_component_count: u32,
    pub amplitude_count: u32,
    pub scales: Vec<ExportComplex>,
    pub factors: Vec<ExportComplex>,
    pub helicity_outputs: Vec<RecurrenceExportHelicity>,
    pub body: Vec<DirectExportInstruction>,
    pub kernel_bindings: Vec<DirectExportKernelBinding>,
    /// Execute the shared body and each run's reduction in order. Runs may
    /// reuse one arena: their clears and initializing writes define live data.
    /// Initialize the output vector to positive zero once before the first run.
    pub runs: Vec<RecurrenceExportRun>,
    /// Apply once, after every run's reductions, only if numerator differs
    /// from denominator: `(value * (numerator as f64)) / (denominator as f64)`.
    /// Do not precompute their ratio: its rounding can differ.
    pub group_factor: NativeRationalFactor,
    pub alpha_s: Option<RecurrenceExportAlphaS>,
    /// Pattern-resolved templates (schema 3): the selected flavour-union
    /// member's sign per template pattern, +1, -1 or 0 (unselected).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pattern_signs: Option<Vec<i32>>,
}

/// The export layout (`required_features`, optional pattern fields).
pub(crate) const SCHEMA_VERSION: u32 = 3;

/// Base arithmetic contract of every export: the tiled f64 path with its explicit FMAs.
pub(crate) const BATCHED_F64_FEATURE: &str = "batched-f64.v1";
/// A Weyl source whose stored helicity disagrees with chirality * sgn(E) (a
/// crossed slot) is that crossed state; without this feature it would be zero.
pub(crate) const WEYL_ENERGY_SIGN_HELICITY_FEATURE: &str = "weyl-energy-sign-helicity.v1";
/// `pattern_signs` and `pattern_terms` of flavour-union templates and members.
pub(crate) const PATTERN_RESOLVED_UNIONS_FEATURE: &str = "pattern-resolved-unions.v1";
/// Crossed flavour-union members exported through their template.
pub(crate) const CROSSED_MEMBERS_FEATURE: &str = "crossed-members.v1";
/// Prefix of the feature of a named vertex or propagator, before its full template name.
pub(crate) const INTRINSIC_FEATURE_PREFIX: &str = "intrinsic:";

struct ExportContext {
    artifact: VerifiedArtifact,
    executors: ProcessDirectExecutorPack,
    domains: Vec<DirectSourceDispatchDomainSpec>,
    payload_root: PathBuf,
    legs: Vec<RecurrenceExportLeg>,
    colour_ids: Vec<String>,
    alpha_s_parameter: Option<String>,
}

impl NativeRuntime {
    /// Export every requested LC colour of this selected process at its current
    /// parameters, without evaluating momenta. `None` selects all colours.
    ///
    /// Process-group members preserve their public identity, crossing and exact
    /// group factor. Export other provider processes using separately selected
    /// runtimes and concatenate their `programs`, deduplicating kernels by SHA.
    pub fn export_recurrence(
        &mut self,
        colours: Option<&[String]>,
    ) -> RusticolResult<RecurrenceExport> {
        if !matches!(self.execution_lane, NativeExecutionLane::Recurrence(_)) {
            return Err(RusticolError::compatibility(
                "recurrence export requires an LC recurrence artifact",
            ));
        }
        let context = self.recurrence_export_context()?;
        let physics = self.physics_v1.get()?.clone();
        if physics.color_accuracy.as_str() != "lc" {
            return Err(RusticolError::compatibility(
                "recurrence export requires LC colour accuracy",
            ));
        }
        let requested = colours.map(|values| values.iter().cloned().collect::<BTreeSet<_>>());
        if let Some(requested) = &requested {
            for colour in requested {
                if !physics
                    .color_components
                    .iter()
                    .any(|component| component.id() == colour)
                {
                    // Colour-flow IDs name leg permutations of one process,
                    // so the same ID can be absent from another process.
                    let available = physics
                        .color_components
                        .iter()
                        .map(|component| component.id())
                        .collect::<Vec<_>>()
                        .join(", ");
                    return Err(RusticolError::selector(format!(
                        "unknown recurrence export colour {colour:?} for process {:?} ({}); \
                         colour-flow IDs are per process, this process has: {available}",
                        self.process_key, self.process
                    )));
                }
            }
        }
        let parameters = self
            .runtime
            .model_parameter_runtime_slots
            .keys()
            .map(|name| {
                let (re, im) = self.runtime.current_model_parameter_value(name)?;
                Ok(RecurrenceExportParameter {
                    name: name.clone(),
                    value: ExportComplex { re, im },
                })
            })
            .collect::<RusticolResult<Vec<_>>>()?;
        let group_factor = self.process_group_factor();
        let crossing: Option<Vec<RecurrenceExportCrossing>> =
            self.input_crossing_map.as_ref().map(|entries| {
                entries
                    .iter()
                    .map(|entry| RecurrenceExportCrossing {
                        program_leg: entry.target_index,
                        caller_leg: entry.source_index,
                        sign: entry.sign,
                    })
                    .collect()
            });
        let NativeExecutionLane::Recurrence(lane) = &mut self.execution_lane else {
            unreachable!()
        };
        lane.prepare_parameters(&self.runtime)?;
        let (re, im) = lane.scheduler.parameters_mut();
        let scales = split_values(re, im);
        let (re, im) = lane.scheduler.factors_mut();
        let factors = split_values(re, im);
        let plan = lane.scheduler.plan();
        // Pattern-resolved templates sum signed pattern amplitudes before squaring.
        let pattern_signs = lane
            .pattern_signs()
            .map(|signs| signs.iter().map(|sign| *sign as i32).collect::<Vec<_>>());
        let destination_patterns = pattern_signs
            .is_some()
            .then(|| plan.destination_patterns().destination_patterns.as_slice());
        let executors = export_executors(&context.executors.descriptors, &scales)?;
        let alpha_s_parameter =
            resolve_alpha_s_parameter(context.alpha_s_parameter.as_deref(), &parameters);
        let alpha_s = export_alpha_s(
            &parameters,
            plan.amplitude_orders(),
            self.runtime.normalization_qcd_coupling_power,
            alpha_s_parameter.as_deref(),
        );
        let runtime_physics = self.runtime.physics.as_ref().ok_or_else(|| {
            RusticolError::artifact("recurrence export requires reduction metadata")
        })?;
        let caller_legs = export_legs(&physics.external_particles);
        let helicity_outputs: Vec<_> = physics
            .helicities
            .iter()
            .map(|helicity| RecurrenceExportHelicity {
                id: helicity.id.clone(),
                helicities: helicity.values.clone(),
            })
            .collect();
        let currents = export_currents(plan);
        let mut programs = Vec::new();
        for (colour_index, colour) in physics.color_components.iter().enumerate() {
            if requested
                .as_ref()
                .is_some_and(|ids| !ids.contains(colour.id()))
            {
                continue;
            }
            let mut program = RecurrenceExportProgram {
                process_key: self.process_key.clone(),
                process: self.process.clone(),
                representative_process_key: self.runtime.key.clone(),
                representative_colour_id: context.colour_ids[colour_index].clone(),
                colour_id: colour.id().to_owned(),
                external_count: self.runtime.external_count,
                legs: context.legs.clone(),
                caller_legs: caller_legs.clone(),
                crossing: crossing.clone(),
                momentum_forms: Vec::new(),
                currents: currents.clone(),
                current_component_count: plan.current_arena_components()
                    + lane.scheduler.export_fanout().scratch_component_count(),
                amplitude_count: plan.amplitude_destination_count(),
                scales: scales.clone(),
                factors: factors.clone(),
                helicity_outputs: helicity_outputs.clone(),
                body: Vec::new(),
                kernel_bindings: Vec::new(),
                runs: Vec::new(),
                group_factor,
                alpha_s: alpha_s.clone(),
                pattern_signs: pattern_signs.clone(),
            };
            match &lane.selectors {
                RecurrenceNativeSelectors::TopologyReplay {
                    replay_selectors,
                    direct_helicity_to_physics,
                } => {
                    let selector = &replay_selectors[colour_index];
                    program.momentum_forms = export_momentum_forms(plan, Some(selector))?;
                    if runtime_physics.color_is_computed(colour_index) {
                        let mut sources =
                            export_source_templates(&context.domains, plan, &scales, None)?;
                        for source in sources.values_mut() {
                            source.leg = selector
                                .mapped_external_source_slot(source.leg)
                                .ok_or_else(|| {
                                    RusticolError::integrity(
                                        "export source leg permutation is incomplete",
                                    )
                                })?;
                        }
                        let clears =
                            export_stage_clears(plan, Some(selector.representative_flow_id()))?;
                        let (body, bindings, source_rows) = export_direct_body(
                            plan,
                            &factors,
                            selector.selected_row_groups(),
                            &clears,
                            &executors,
                            Some(lane.scheduler.export_fanout()),
                        )?;
                        program.body = body;
                        program.kernel_bindings = bindings;
                        let mut reduction = Vec::new();
                        let (re, im) = selector.amplitude_scale();
                        let amplitude_scale = ExportComplex { re, im };
                        let destinations = plan
                            .amplitude_destinations()
                            .iter()
                            .filter(|destination| {
                                destination.target_sector_id == selector.representative_flow_id()
                            })
                            .collect::<Vec<_>>();
                        // Pattern-resolved: consecutive destinations of one helicity form a
                        // group, as in the runtime's pattern sum; otherwise one per group.
                        let mut groups = Vec::new();
                        for (index, destination) in destinations.iter().enumerate() {
                            let joins = destination_patterns.is_some()
                                && index > 0
                                && destinations[index - 1].target_helicity_id_or_sentinel
                                    == destination.target_helicity_id_or_sentinel;
                            if joins {
                                let group: &mut Vec<_> = groups.last_mut().expect("open group");
                                group.push(*destination);
                            } else {
                                groups.push(vec![*destination]);
                            }
                        }
                        for group in groups {
                            let destination = group[0];
                            let pattern_terms = destination_patterns
                                .map(|patterns| {
                                    export_pattern_terms(&group, patterns, selector.pattern_map())
                                })
                                .transpose()?;
                            let direct_id = destination.target_helicity_id_or_sentinel as usize;
                            let mapped =
                                *selector.helicity_map().get(direct_id).ok_or_else(|| {
                                    RusticolError::integrity(
                                        "export replay helicity map is incomplete",
                                    )
                                })?;
                            let physics_index = *direct_helicity_to_physics
                                .get(mapped as usize)
                                .ok_or_else(|| {
                                    RusticolError::integrity(
                                        "export replay helicity index is absent",
                                    )
                                })?;
                            let helicity = &runtime_physics.manifest.helicities[physics_index];
                            if !helicity.computed
                                || helicity.structural_zero
                                || helicity.coefficient == 0.0
                            {
                                continue;
                            }
                            for &output in
                                &runtime_physics.helicity_members_by_representative[physics_index]
                            {
                                let weight = runtime_physics.manifest.helicities[output]
                                    .coefficient
                                    * colour.coefficient()
                                    * self.runtime.normalization_factor;
                                reduction.push(RecurrenceExportReduction {
                                    helicity_output: output,
                                    amplitude: destination.id,
                                    amplitude_scale,
                                    apply_amplitude_scale: true,
                                    weight,
                                    pattern_terms: pattern_terms.clone(),
                                });
                            }
                        }
                        program.runs.push(RecurrenceExportRun {
                            sources: ordered_sources(&sources, &source_rows)?,
                            reduction,
                        });
                    }
                }
                RecurrenceNativeSelectors::AllFlowUnion {
                    helicity_selectors_by_physics,
                    destination_by_public_flow,
                } => {
                    if pattern_signs.is_some() {
                        return Err(RusticolError::compatibility(
                            "recurrence export of pattern-resolved templates requires topology replay",
                        ));
                    }
                    program.momentum_forms = export_momentum_forms(plan, None)?;
                    let mut source_rows = Vec::new();
                    if runtime_physics.color_is_computed(colour_index) {
                        for (output, helicity) in
                            runtime_physics.manifest.helicities.iter().enumerate()
                        {
                            if !helicity.computed
                                || helicity.structural_zero
                                || helicity.coefficient == 0.0
                            {
                                continue;
                            }
                            let selector = helicity_selectors_by_physics[output]
                                .as_ref()
                                .ok_or_else(|| {
                                    RusticolError::integrity(
                                        "export union helicity selector is absent",
                                    )
                                })?;
                            let sources = export_source_templates(
                                &context.domains,
                                plan,
                                &scales,
                                Some(selector.resolved_helicity_id()),
                            )?;
                            if program.runs.is_empty() {
                                let clears = export_stage_clears(plan, None)?;
                                let (body, bindings, rows) = export_direct_body(
                                    plan,
                                    &factors,
                                    plan.row_groups(),
                                    &clears,
                                    &executors,
                                    Some(lane.scheduler.export_fanout()),
                                )?;
                                program.body = body;
                                program.kernel_bindings = bindings;
                                source_rows = rows;
                            }
                            let weight = helicity.coefficient
                                * colour.coefficient()
                                * self.runtime.normalization_factor;
                            program.runs.push(RecurrenceExportRun {
                                sources: ordered_sources(&sources, &source_rows)?,
                                reduction: vec![RecurrenceExportReduction {
                                    helicity_output: output,
                                    amplitude: destination_by_public_flow[colour_index],
                                    amplitude_scale: ExportComplex::ONE,
                                    apply_amplitude_scale: false,
                                    weight,
                                    pattern_terms: None,
                                }],
                            });
                        }
                    }
                }
                RecurrenceNativeSelectors::ContractedColorUnion { .. } => {
                    return Err(RusticolError::compatibility(
                        "recurrence export requires LC colour flows",
                    ));
                }
            }
            refine_current_metadata(&mut program);
            programs.push(program);
        }
        let payloads = context
            .artifact
            .evaluator_payload_store(&context.payload_root)?;
        let mut kernels = BTreeMap::new();
        for descriptor in &context.executors.descriptors {
            if let ProcessDirectExecutorBinding::Jit(binding) = &descriptor.binding {
                let sha256: String = binding
                    .source_application_sha256
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect();
                if !kernels.contains_key(&sha256) {
                    let source = payloads.source(&binding.source_application_path)?;
                    let application = source.read()?;
                    kernels.insert(
                        sha256.clone(),
                        RecurrenceExportKernel {
                            sha256,
                            application_base64: BASE64.encode(application.as_ref()),
                        },
                    );
                }
            }
        }
        let export = RecurrenceExport {
            schema_version: SCHEMA_VERSION,
            rusticol_version: crate::package_version().to_owned(),
            artifact_id: self.artifact_id.clone(),
            required_features: required_features(&programs, false),
            parameters,
            programs,
            kernels: kernels.into_values().collect(),
        };
        // JSON has no non-finite numbers (serde_json would write `null`).
        for parameter in &export.parameters {
            finite::require_finite(
                &format!("model parameter {:?}", parameter.name),
                &parameter.value,
            )?;
        }
        for program in &export.programs {
            finite::require_finite(
                &format!(
                    "process {:?} colour {:?}",
                    program.process_key, program.colour_id
                ),
                program,
            )?;
        }
        finite::require_finite("the recurrence export", &export)?;
        Ok(export)
    }

    pub fn export_recurrence_json(&mut self, colours: Option<&[String]>) -> RusticolResult<String> {
        serde_json::to_string(&self.export_recurrence(colours)?).map_err(|error| {
            RusticolError::serialization(format!("could not serialize recurrence export: {error}"))
        })
    }

    /// Export the crossed flavour-union member `member` of this loaded template:
    /// the template's programs at `q[r] = sigma_r * p_member[pi_r]`, with the
    /// member's identity, legs, crossing, rho-relabelled helicity labels (template
    /// order), own flow ids, pattern signs and factor. Crossed members cannot be
    /// loaded on their own; `colours` are the member's flow ids.
    pub fn export_recurrence_crossed_member(
        &mut self,
        member: &str,
        colours: Option<&[String]>,
    ) -> RusticolResult<RecurrenceExport> {
        if self.process_group.is_some() || self.input_crossing_map.is_some() {
            return Err(RusticolError::compatibility(format!(
                "a crossed flavour-union member is exported from its template loaded \
                 by its own id, not from {:?}",
                self.process_key
            )));
        }
        let assignments = self.flavour_union_assignments().ok_or_else(|| {
            RusticolError::compatibility(format!(
                "{:?} is not a pattern-resolved flavour-union template",
                self.process_key
            ))
        })?;
        let index = assignments
            .iter()
            .enumerate()
            .skip(1)
            .find(|(_, assignment)| {
                assignment.relabelled.is_none() && assignment.process_id == member
            })
            .map(|(index, _)| index)
            .ok_or_else(|| {
                RusticolError::selector(format!(
                    "{member:?} is not a flavour-union member of template {:?}",
                    self.process_key
                ))
            })?;
        let assignment = assignments[index].clone();
        if assignment.crossing == 0 {
            return Err(RusticolError::compatibility(format!(
                "flavour-union member {member:?} is not crossed: export it by loading it"
            )));
        }
        let crossing = self
            .flavour_union_crossing(index)
            .cloned()
            .ok_or_else(|| RusticolError::internal("assignment crossing left the table"))?;
        let physics = self.physics_v1.get()?.clone();
        let count = physics.external_particles.len();
        let names = assignment
            .expression
            .split_whitespace()
            .filter(|token| *token != ">")
            .collect::<Vec<_>>();
        if assignment.permutation.len() != count
            || assignment.pdgs.len() != count
            || names.len() != count
            || crossing.momentum_signs.len() != count
            || crossing.helicity_signs.len() != count
        {
            return Err(RusticolError::integrity(format!(
                "crossed member {member:?} does not have one leg per template slot"
            )));
        }
        let initial_count = physics
            .external_particles
            .iter()
            .take_while(|particle| particle.role == crate::ParticleRole::Initial)
            .count();
        // Template flow id -> member flow id: word labels through pi, as member loads.
        let mut flow_ids = Vec::with_capacity(physics.color_components.len());
        for colour in &physics.color_components {
            let PhysicsColorComponentV1::LcFlow(flow) = colour else {
                return Err(RusticolError::compatibility(
                    "recurrence export requires LC colour flows",
                ));
            };
            let relabel = |word: &[usize]| {
                word.iter()
                    .map(|label| {
                        label
                            .checked_sub(1)
                            .and_then(|slot| assignment.permutation.get(slot))
                            .map(|leg| leg + 1)
                            .ok_or_else(|| {
                                RusticolError::artifact(
                                    "LC color-flow label is not a template slot",
                                )
                            })
                    })
                    .collect::<RusticolResult<Vec<_>>>()
            };
            // A lines-and-traces flow keeps its open line and re-anchors each trace.
            let member_id = match split_line_trace_color_id(&flow.id)? {
                Some((open, traces)) => line_trace_color_id(
                    &relabel(&open)?,
                    &canonical_closed_traces(
                        traces
                            .iter()
                            .map(|trace| relabel(trace))
                            .collect::<RusticolResult<Vec<_>>>()?,
                    ),
                ),
                None => canonical_color_id(&relabel(&flow.word)?),
            };
            flow_ids.push((flow.id.clone(), member_id));
        }
        let template_colours = colours
            .map(|requested| {
                requested
                    .iter()
                    .map(|id| {
                        flow_ids
                            .iter()
                            .find(|(_, own)| own == id)
                            .map(|(template, _)| template.clone())
                            .ok_or_else(|| {
                                let available = flow_ids
                                    .iter()
                                    .map(|(_, own)| own.as_str())
                                    .collect::<Vec<_>>()
                                    .join(", ");
                                RusticolError::selector(format!(
                                    "unknown recurrence export colour {id:?} for process \
                                     {member:?} ({}); colour-flow IDs are per process, this \
                                     process has: {available}",
                                    assignment.expression
                                ))
                            })
                    })
                    .collect::<RusticolResult<Vec<_>>>()
            })
            .transpose()?;
        let mut export = self.export_recurrence(template_colours.as_deref())?;
        let caller_legs = (0..count)
            .map(|leg| RecurrenceExportLeg {
                pdg: assignment.pdgs[leg],
                name: names[leg].to_owned(),
                role: if leg < initial_count {
                    crate::ParticleRole::Initial
                } else {
                    crate::ParticleRole::Final
                },
            })
            .collect::<Vec<_>>();
        let crossing_entries = assignment
            .permutation
            .iter()
            .enumerate()
            .map(|(slot, leg)| RecurrenceExportCrossing {
                program_leg: slot,
                caller_leg: *leg,
                sign: f64::from(crossing.momentum_signs[slot]),
            })
            .collect::<Vec<_>>();
        // lambda_member[pi_r] = rho_r * lambda_template[r], in template helicity order.
        let helicity_outputs = physics
            .helicities
            .iter()
            .map(|helicity| {
                let mut values = vec![0; count];
                for (slot, leg) in assignment.permutation.iter().enumerate() {
                    values[*leg] = i32::from(crossing.helicity_signs[slot]) * helicity.values[slot];
                }
                RecurrenceExportHelicity {
                    id: canonical_helicity_id(&values),
                    helicities: values,
                }
            })
            .collect::<Vec<_>>();
        let pattern_signs = assignment
            .signs
            .iter()
            .map(|sign| *sign as i32)
            .collect::<Vec<_>>();
        for program in &mut export.programs {
            program.colour_id = flow_ids
                .iter()
                .find(|(template, _)| *template == program.colour_id)
                .map(|(_, own)| own.clone())
                .ok_or_else(|| RusticolError::integrity("exported colour left the template"))?;
            program.process_key = assignment.process_id.clone();
            program.process = assignment.expression.clone();
            program.caller_legs = caller_legs.clone();
            program.crossing = Some(crossing_entries.clone());
            program.helicity_outputs = helicity_outputs.clone();
            program.group_factor = assignment.factor;
            program.pattern_signs = Some(pattern_signs.clone());
        }
        export.required_features = required_features(&export.programs, true);
        Ok(export)
    }

    pub fn export_recurrence_crossed_member_json(
        &mut self,
        member: &str,
        colours: Option<&[String]>,
    ) -> RusticolResult<String> {
        serde_json::to_string(&self.export_recurrence_crossed_member(member, colours)?).map_err(
            |error| {
                RusticolError::serialization(format!(
                    "could not serialize recurrence export: {error}"
                ))
            },
        )
    }

    fn recurrence_export_context(&self) -> RusticolResult<ExportContext> {
        if let Some(bootstrap) = VerifiedArtifact::try_open_recurrence_bootstrap(
            &self.root,
            Some(&self.representative_process_id),
        )? {
            let crate::artifact::RecurrenceBootstrapArtifact {
                mut artifact,
                selection,
                ready_execution,
                evaluator_payload_container,
                physics,
            } = bootstrap;
            if artifact.manifest().artifact_id != self.artifact_id {
                return Err(RusticolError::integrity(
                    "recurrence artifact changed since the runtime was loaded",
                ));
            }
            let evaluator_root = artifact
                .root()
                .join("processes")
                .join(&selection.process.id);
            let loaded = super::recurrence_load::load_ready_plan(
                &artifact,
                &evaluator_root,
                &ready_execution,
                &ready_execution.primary_plan,
                super::recurrence_load::RecurrenceReadyPlanRoleV1::Primary,
            )?;
            let domains = super::recurrence_load::decode_ready_source_domains(
                &ready_execution.runtime.source_domains,
                &loaded.plan,
            )?;
            artifact.install_evaluator_payload_container(&evaluator_payload_container)?;
            let payload_root = artifact.root().join(confined_internal_path(
                &ready_execution.kernel_pack.payload_root,
                "recurrence export payload root",
            )?);
            let legs = export_legs(&physics.external_particles);
            let colour_ids = ready_execution.runtime.public_flow_public_ids.clone();
            let alpha_s_parameter = load_alpha_s_parameter(&artifact, &selection.process.id)?;
            return Ok(ExportContext {
                artifact,
                executors: loaded.process_executors,
                domains,
                payload_root,
                legs,
                colour_ids,
                alpha_s_parameter,
            });
        }
        let artifact = VerifiedArtifact::open(&self.root)?;
        if artifact.manifest().artifact_id != self.artifact_id {
            return Err(RusticolError::integrity(
                "recurrence artifact changed since the runtime was loaded",
            ));
        }
        let selection = artifact.select_process(Some(&self.representative_process_id))?;
        let (manifest, evaluator_root) = load_verified_evaluator(&artifact, &selection)?;
        let LoadedExecutionManifest::Recurrence(manifest) = manifest else {
            return Err(RusticolError::compatibility(
                "recurrence export requires a recurrence artifact",
            ));
        };
        let loaded = super::recurrence_load::load_plan_summary(
            &artifact,
            &evaluator_root,
            &manifest,
            super::recurrence_load::primary_plan_summary(&manifest)?,
        )?;
        let domains = super::recurrence_load::build_direct_source_domains(
            &loaded.plan,
            &manifest.runtime_metadata,
            &self.runtime.model_parameter_runtime_slots,
        )?;
        let payload_root = artifact.root().join(confined_internal_path(
            &manifest.kernel_pack.payload_root,
            "recurrence export payload root",
        )?);
        let physics = ProcessPhysicsV1::from_json(
            &artifact.read_payload(&selection.process.physics_path)?,
            &selection.process.physics_path,
        )?;
        let legs = export_legs(&physics.external_particles);
        let colour_ids = physics
            .color_components
            .iter()
            .map(|colour| colour.id().to_owned())
            .collect();
        let alpha_s_parameter = load_alpha_s_parameter(&artifact, &selection.process.id)?;
        Ok(ExportContext {
            artifact,
            executors: loaded.process_executors,
            domains,
            payload_root,
            legs,
            colour_ids,
            alpha_s_parameter,
        })
    }
}

/// Every feature a reader needs for `programs`, sorted: the f64 arithmetic, the
/// Weyl energy sign, pattern-resolved unions, crossed members and each intrinsic.
pub(super) fn required_features(
    programs: &[RecurrenceExportProgram],
    crossed_members: bool,
) -> Vec<String> {
    let mut features = BTreeSet::from([BATCHED_F64_FEATURE.to_owned()]);
    if weyl_energy_sign_disagrees(programs) {
        features.insert(WEYL_ENERGY_SIGN_HELICITY_FEATURE.to_owned());
    }
    if programs
        .iter()
        .any(|program| program.pattern_signs.is_some())
    {
        features.insert(PATTERN_RESOLVED_UNIONS_FEATURE.to_owned());
    }
    if crossed_members {
        features.insert(CROSSED_MEMBERS_FEATURE.to_owned());
    }
    for instruction in programs.iter().flat_map(|program| &program.body) {
        let (DirectExportInstruction::Vertex {
            vertex: template, ..
        }
        | DirectExportInstruction::Propagator {
            propagator: template,
            ..
        }) = instruction
        else {
            continue;
        };
        features.insert(format!("{INTRINSIC_FEATURE_PREFIX}{template}"));
    }
    features.into_iter().collect()
}

/// Whether some Weyl source, at physical caller momenta (E > 0) taken through
/// the program's crossing, sees an energy sign that disagrees with its stored
/// helicity (helicity != chirality * sgn(E)).
fn weyl_energy_sign_disagrees(programs: &[RecurrenceExportProgram]) -> bool {
    let disagrees = |program: &RecurrenceExportProgram, source: &DirectExportSource| {
        if source.family != "weyl" {
            return false;
        }
        let Some([term]) = program
            .momentum_forms
            .get(source.momentum_form as usize)
            .map(Vec::as_slice)
        else {
            return true;
        };
        let crossing_sign = program
            .crossing
            .as_ref()
            .and_then(|entries| {
                entries
                    .iter()
                    .find(|entry| entry.program_leg == term.leg as usize)
            })
            .map_or(1.0, |entry| entry.sign);
        let sign = term.coefficient * crossing_sign;
        !(sign == 1.0 || sign == -1.0) || source.helicity != source.chirality * sign as i32
    };
    programs.iter().any(|program| {
        program
            .runs
            .iter()
            .flat_map(|run| &run.sources)
            .any(|source| disagrees(program, source))
    })
}

/// Terms of one pattern-resolved group in destination order, with each
/// destination's pattern relabelled for the replayed flow.
fn export_pattern_terms(
    group: &[&crate::recurrence::DirectAmplitudeDestinationDescriptor],
    destination_patterns: &[u32],
    pattern_map: Option<&[u32]>,
) -> RusticolResult<Vec<RecurrenceExportPatternTerm>> {
    group
        .iter()
        .map(|destination| {
            let pattern = destination_patterns
                .get(destination.id as usize)
                .copied()
                .and_then(|pattern| match pattern_map {
                    Some(map) => map.get(pattern as usize).copied(),
                    None => Some(pattern),
                })
                .ok_or_else(|| RusticolError::integrity("export destination has no pattern"))?;
            Ok(RecurrenceExportPatternTerm {
                amplitude: destination.id,
                pattern,
            })
        })
        .collect()
}

fn split_values(re: &[f64], im: &[f64]) -> Vec<ExportComplex> {
    re.iter()
        .zip(im)
        .map(|(&re, &im)| ExportComplex { re, im })
        .collect()
}

fn export_legs(particles: &[crate::ExternalParticle]) -> Vec<RecurrenceExportLeg> {
    particles
        .iter()
        .map(|particle| RecurrenceExportLeg {
            pdg: particle.pdg,
            name: particle.particle.clone(),
            role: particle.role,
        })
        .collect()
}

fn ordered_sources(
    sources: &BTreeMap<u32, DirectExportSource>,
    rows: &[u32],
) -> RusticolResult<Vec<DirectExportSource>> {
    rows.iter()
        .map(|row| {
            sources
                .get(row)
                .cloned()
                .ok_or_else(|| RusticolError::integrity("export source slot has no variant"))
        })
        .collect()
}

fn refine_current_metadata(program: &mut RecurrenceExportProgram) {
    let mut source_families = BTreeMap::new();
    for source in program.runs.iter().flat_map(|run| &run.sources) {
        source_families
            .entry(source.current)
            .or_insert_with(|| source.family.clone());
    }
    let mut ranges: Vec<_> = program
        .body
        .iter()
        .filter_map(|instruction| match instruction {
            DirectExportInstruction::Clear {
                current,
                component_count,
            } => Some((*current, current + component_count)),
            _ => None,
        })
        .collect();
    ranges.sort_unstable();
    // Merge overlapping physical spans once. A predecessor lookup then finds
    // the only possible covering clear, including aliased semantic currents.
    let mut cleared: Vec<(u32, u32)> = Vec::new();
    for (base, end) in ranges {
        if let Some((_, previous_end)) = cleared.last_mut()
            && base <= *previous_end
        {
            *previous_end = (*previous_end).max(end);
            continue;
        }
        cleared.push((base, end));
    }
    for current in &mut program.currents {
        if current.initial_state == "source" {
            current.physical_type = source_families.get(&current.current).cloned();
        } else if cleared[..cleared.partition_point(|(base, _)| *base <= current.current)]
            .last()
            .is_some_and(|(_, end)| current.current + u32::from(current.component_count) <= *end)
        {
            current.initial_state = "zero".to_owned();
        }
    }
}

fn export_currents(plan: &DirectRecurrencePlan) -> Vec<RecurrenceExportCurrent> {
    plan.currents()
        .iter()
        .map(|current| RecurrenceExportCurrent {
            semantic_id: current.semantic_current_id,
            current: current.component_base,
            component_count: current.component_count,
            physical_type: None,
            initial_state: if current.node_kind == DirectNodeKind::Source {
                "source"
            } else {
                "first_instruction"
            }
            .to_owned(),
            stage: current.stage,
            first_use: current.first_use,
            last_use: current.last_use,
        })
        .collect()
}

fn export_momentum_forms(
    plan: &DirectRecurrencePlan,
    replay: Option<&DirectReplaySelectorPlan>,
) -> RusticolResult<Vec<Vec<RecurrenceExportMomentumTerm>>> {
    plan.momentum_forms()
        .iter()
        .map(|form| {
            plan.momentum_terms()
                [form.term_start as usize..form.term_start as usize + form.term_count as usize]
                .iter()
                .map(|term| {
                    let (leg, sign) = if let Some(replay) = replay {
                        (
                            replay
                                .mapped_external_source_slot(term.source_slot)
                                .ok_or_else(|| {
                                    RusticolError::integrity(
                                        "export source permutation is incomplete",
                                    )
                                })?,
                            replay
                                .mapped_external_source_sign(term.source_slot)
                                .ok_or_else(|| {
                                    RusticolError::integrity(
                                        "export momentum-sign map is incomplete",
                                    )
                                })?,
                        )
                    } else {
                        (term.source_slot, 1)
                    };
                    Ok(RecurrenceExportMomentumTerm {
                        leg,
                        coefficient: f64::from(term.coefficient) * f64::from(sign),
                    })
                })
                .collect()
        })
        .collect()
}

fn export_stage_clears(
    plan: &DirectRecurrencePlan,
    sector: Option<u32>,
) -> RusticolResult<Vec<DirectStageClearRanges>> {
    if sector.is_none() && plan.strategy() != RecurrenceStrategy::AllFlowUnion {
        return Ok(Vec::new());
    }
    let mut stages = BTreeMap::<u16, Vec<DirectCurrentClearRange>>::new();
    for current in plan.currents() {
        if current.node_kind != DirectNodeKind::Current {
            continue;
        }
        if let Some(sector) = sector
            && !plan.selector_domain_contains(current.selector_domain_id, sector)?
        {
            continue;
        }
        stages
            .entry(current.stage)
            .or_default()
            .push(DirectCurrentClearRange {
                component_base: current.component_base,
                component_count: u32::from(current.component_count),
            });
    }
    Ok(stages
        .into_iter()
        .map(|(stage, ranges)| DirectStageClearRanges {
            stage,
            ranges: ranges.into_boxed_slice(),
        })
        .collect())
}

fn declared_alpha_s_parameter(model: &Value) -> Option<String> {
    let ir = model
        .get("ir")
        .or_else(|| model.get("model"))
        .unwrap_or(model);
    if let Some(name) = [
        "/extensions/alpha_s_parameter",
        "/model/extensions/alpha_s_parameter",
        "/ir/extensions/alpha_s_parameter",
    ]
    .into_iter()
    .find_map(|path| model.pointer(path).and_then(Value::as_str))
    .filter(|name| !name.is_empty())
    {
        return Some(name.to_owned());
    }
    let mut candidates = ir
        .get("parameters")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|parameter| {
            parameter["nature"].as_str() == Some("external")
                && parameter["lhablock"]
                    .as_str()
                    .is_some_and(|block| block.eq_ignore_ascii_case("SMINPUTS"))
                && parameter["lhacode"] == json!([3])
        })
        .filter_map(|parameter| parameter["name"].as_str());
    let candidate = candidates.next()?;
    candidates.next().is_none().then(|| candidate.to_owned())
}

fn load_alpha_s_parameter(
    artifact: &VerifiedArtifact,
    process_key: &str,
) -> RusticolResult<Option<String>> {
    if let Some(payload) = artifact
        .manifest()
        .payloads
        .iter()
        .find(|payload| payload.role == PayloadRole::CompiledModel)
    {
        let model: Value = serde_json::from_slice(&artifact.read_payload(&payload.path)?)
            .map_err(|error| RusticolError::artifact(format!("compiled model: {error}")))?;
        if let Some(name) = declared_alpha_s_parameter(&model) {
            return Ok(Some(name));
        }
    }
    for payload in &artifact.manifest().payloads {
        // the provider document is stored gzip-compressed unless exported raw
        let compressed = payload.path.ends_with("/umami/metadata.json.gz");
        if payload.role != PayloadRole::SdkMetadata
            || !(compressed || payload.path.ends_with("/umami/metadata.json"))
        {
            continue;
        }
        let mut bytes = artifact.read_payload(&payload.path)?;
        if compressed {
            use std::io::Read as _;
            let mut plain = Vec::new();
            flate2::read::GzDecoder::new(bytes.as_slice())
                .read_to_end(&mut plain)
                .map_err(|error| RusticolError::artifact(format!("UMAMI metadata: {error}")))?;
            bytes = plain;
        }
        let provider: Value = serde_json::from_slice(&bytes)
            .map_err(|error| RusticolError::artifact(format!("UMAMI metadata: {error}")))?;
        let process = provider["runtime_processes"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|process| process["id"].as_str() == Some(process_key));
        if let Some(name) = process
            .and_then(|process| process["alpha_s_parameter"].as_str())
            .or_else(|| {
                provider
                    .pointer("/provider/alpha_s_parameter")
                    .and_then(Value::as_str)
            })
        {
            return Ok(Some(name.to_owned()));
        }
    }
    Ok(None)
}

/// Prefer a model or provider declaration that names a runtime parameter.
/// Otherwise use the runtime's own normalization contract whenever the runtime
/// defines its parameter: built-in models, compiled or not, apply
/// `(4 pi alpha_s)^p` through it (see `refresh_normalization_factor`). This
/// reads the runtime's contract, not a guess at an imported model's names.
fn resolve_alpha_s_parameter(
    declared: Option<&str>,
    parameters: &[RecurrenceExportParameter],
) -> Option<String> {
    let defined = |name: &str| parameters.iter().any(|parameter| parameter.name == name);
    declared
        .filter(|name| defined(name))
        .or_else(|| {
            defined(super::model_parameters::NORMALIZATION_ALPHA_S_PARAMETER)
                .then_some(super::model_parameters::NORMALIZATION_ALPHA_S_PARAMETER)
        })
        .map(str::to_owned)
}

fn export_alpha_s(
    parameters: &[RecurrenceExportParameter],
    orders: &crate::recurrence::DirectAmplitudeOrders,
    normalization_power: usize,
    parameter_name: Option<&str>,
) -> Option<RecurrenceExportAlphaS> {
    let name = parameter_name?;
    let parameter = parameters.iter().find(|parameter| parameter.name == name)?;
    let qcd = orders.names().iter().position(|name| name == "QCD");
    let mut powers = (0..orders.component_count()).map(|index| {
        qcd.map_or(0, |position| {
            orders.component(index).expect("validated order component")[position]
        })
    });
    let first = powers.next();
    let homogeneous = first.filter(|first| powers.all(|power| power == *first));
    // The semantic QCD order already includes couplings factored into the
    // global builtin normalization. Adding normalization_power double-counts
    // them. Without order metadata only the explicit normalization is known.
    let squared_amplitude_power = if orders.names().is_empty() {
        u32::try_from(normalization_power)
            .ok()
            .filter(|power| *power > 0)
    } else {
        homogeneous
    };
    Some(RecurrenceExportAlphaS {
        parameter: parameter.name.clone(),
        value: parameter.value,
        squared_amplitude_power,
    })
}

/// Walks any serializable export value and refuses the first non-finite
/// float with the path of the quantity that holds it.
mod finite {
    use crate::{RusticolError, RusticolResult};
    use serde::ser::{self, Serialize};
    use std::fmt;

    /// `owner` names the checked value in the error, e.g. a program's process
    /// and colour; the quantity's field path follows it.
    pub(super) fn require_finite<T: Serialize + ?Sized>(
        owner: &str,
        value: &T,
    ) -> RusticolResult<()> {
        let mut checker = Checker { path: Vec::new() };
        value.serialize(&mut checker).map_err(|error| match error {
            Error::NonFinite { path, value } => RusticolError::evaluation(format!(
                "recurrence export quantity `{path}` of {owner} is not finite ({value}); \
                 JSON cannot represent it, so the export is refused (check the model \
                 parameters)"
            )),
            Error::Custom(message) => RusticolError::serialization(format!(
                "could not inspect recurrence export: {message}"
            )),
        })
    }

    #[derive(Debug)]
    pub(super) enum Error {
        NonFinite { path: String, value: f64 },
        Custom(String),
    }

    impl fmt::Display for Error {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                Self::NonFinite { path, value } => write!(formatter, "{path}: {value}"),
                Self::Custom(message) => formatter.write_str(message),
            }
        }
    }

    impl std::error::Error for Error {}

    impl ser::Error for Error {
        fn custom<T: fmt::Display>(message: T) -> Self {
            Self::Custom(message.to_string())
        }
    }

    struct Checker {
        path: Vec<String>,
    }

    impl Checker {
        fn float(&self, value: f64) -> Result<(), Error> {
            if value.is_finite() {
                return Ok(());
            }
            let mut path = String::new();
            for segment in &self.path {
                if !segment.starts_with('[') && !path.is_empty() {
                    path.push('.');
                }
                path.push_str(segment);
            }
            Err(Error::NonFinite { path, value })
        }

        fn nested<T: Serialize + ?Sized>(
            &mut self,
            segment: String,
            value: &T,
        ) -> Result<(), Error> {
            self.path.push(segment);
            let result = value.serialize(&mut *self);
            self.path.pop();
            result
        }
    }

    struct Compound<'a> {
        checker: &'a mut Checker,
        index: usize,
    }

    impl Compound<'_> {
        fn element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Error> {
            let segment = format!("[{}]", self.index);
            self.index += 1;
            self.checker.nested(segment, value)
        }
    }

    macro_rules! ignore {
        ($($method:ident($type:ty)),* $(,)?) => {
            $(fn $method(self, _value: $type) -> Result<(), Error> { Ok(()) })*
        };
    }

    impl<'a> ser::Serializer for &'a mut Checker {
        type Ok = ();
        type Error = Error;
        type SerializeSeq = Compound<'a>;
        type SerializeTuple = Compound<'a>;
        type SerializeTupleStruct = Compound<'a>;
        type SerializeTupleVariant = Compound<'a>;
        type SerializeMap = Compound<'a>;
        type SerializeStruct = Compound<'a>;
        type SerializeStructVariant = Compound<'a>;

        ignore!(
            serialize_bool(bool),
            serialize_i8(i8),
            serialize_i16(i16),
            serialize_i32(i32),
            serialize_i64(i64),
            serialize_u8(u8),
            serialize_u16(u16),
            serialize_u32(u32),
            serialize_u64(u64),
            serialize_char(char),
            serialize_str(&str),
            serialize_bytes(&[u8]),
        );

        fn serialize_f32(self, value: f32) -> Result<(), Error> {
            self.float(f64::from(value))
        }

        fn serialize_f64(self, value: f64) -> Result<(), Error> {
            self.float(value)
        }

        fn serialize_none(self) -> Result<(), Error> {
            Ok(())
        }

        fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Result<(), Error> {
            value.serialize(self)
        }

        fn serialize_unit(self) -> Result<(), Error> {
            Ok(())
        }

        fn serialize_unit_struct(self, _name: &'static str) -> Result<(), Error> {
            Ok(())
        }

        fn serialize_unit_variant(
            self,
            _name: &'static str,
            _index: u32,
            _variant: &'static str,
        ) -> Result<(), Error> {
            Ok(())
        }

        fn serialize_newtype_struct<T: Serialize + ?Sized>(
            self,
            _name: &'static str,
            value: &T,
        ) -> Result<(), Error> {
            value.serialize(self)
        }

        fn serialize_newtype_variant<T: Serialize + ?Sized>(
            self,
            _name: &'static str,
            _index: u32,
            variant: &'static str,
            value: &T,
        ) -> Result<(), Error> {
            self.nested(variant.to_owned(), value)
        }

        fn serialize_seq(self, _len: Option<usize>) -> Result<Compound<'a>, Error> {
            Ok(Compound {
                checker: self,
                index: 0,
            })
        }

        fn serialize_tuple(self, len: usize) -> Result<Compound<'a>, Error> {
            self.serialize_seq(Some(len))
        }

        fn serialize_tuple_struct(
            self,
            _name: &'static str,
            len: usize,
        ) -> Result<Compound<'a>, Error> {
            self.serialize_seq(Some(len))
        }

        fn serialize_tuple_variant(
            self,
            _name: &'static str,
            _index: u32,
            _variant: &'static str,
            len: usize,
        ) -> Result<Compound<'a>, Error> {
            self.serialize_seq(Some(len))
        }

        fn serialize_map(self, len: Option<usize>) -> Result<Compound<'a>, Error> {
            self.serialize_seq(len)
        }

        fn serialize_struct(self, _name: &'static str, len: usize) -> Result<Compound<'a>, Error> {
            self.serialize_seq(Some(len))
        }

        fn serialize_struct_variant(
            self,
            _name: &'static str,
            _index: u32,
            _variant: &'static str,
            len: usize,
        ) -> Result<Compound<'a>, Error> {
            self.serialize_seq(Some(len))
        }
    }

    impl ser::SerializeSeq for Compound<'_> {
        type Ok = ();
        type Error = Error;

        fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Error> {
            self.element(value)
        }

        fn end(self) -> Result<(), Error> {
            Ok(())
        }
    }

    impl ser::SerializeTuple for Compound<'_> {
        type Ok = ();
        type Error = Error;

        fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Error> {
            self.element(value)
        }

        fn end(self) -> Result<(), Error> {
            Ok(())
        }
    }

    impl ser::SerializeTupleStruct for Compound<'_> {
        type Ok = ();
        type Error = Error;

        fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Error> {
            self.element(value)
        }

        fn end(self) -> Result<(), Error> {
            Ok(())
        }
    }

    impl ser::SerializeTupleVariant for Compound<'_> {
        type Ok = ();
        type Error = Error;

        fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Error> {
            self.element(value)
        }

        fn end(self) -> Result<(), Error> {
            Ok(())
        }
    }

    impl ser::SerializeMap for Compound<'_> {
        type Ok = ();
        type Error = Error;

        fn serialize_key<T: Serialize + ?Sized>(&mut self, key: &T) -> Result<(), Error> {
            key.serialize(&mut *self.checker)
        }

        fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Error> {
            self.element(value)
        }

        fn end(self) -> Result<(), Error> {
            Ok(())
        }
    }

    impl ser::SerializeStruct for Compound<'_> {
        type Ok = ();
        type Error = Error;

        fn serialize_field<T: Serialize + ?Sized>(
            &mut self,
            key: &'static str,
            value: &T,
        ) -> Result<(), Error> {
            self.checker.nested(key.to_owned(), value)
        }

        fn end(self) -> Result<(), Error> {
            Ok(())
        }
    }

    impl ser::SerializeStructVariant for Compound<'_> {
        type Ok = ();
        type Error = Error;

        fn serialize_field<T: Serialize + ?Sized>(
            &mut self,
            key: &'static str,
            value: &T,
        ) -> Result<(), Error> {
            self.checker.nested(key.to_owned(), value)
        }

        fn end(self) -> Result<(), Error> {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_finite_export_values_are_refused_with_their_quantity() {
        use crate::recurrence::direct_export::DirectExportInstruction;
        let run = |weight: f64| RecurrenceExportRun {
            sources: Vec::new(),
            reduction: vec![RecurrenceExportReduction {
                helicity_output: 0,
                amplitude: 0,
                amplitude_scale: ExportComplex::ONE,
                apply_amplitude_scale: false,
                weight,
                pattern_terms: None,
            }],
        };
        finite::require_finite("finite runs", &[run(0.5), run(-0.0)]).unwrap();
        let error = finite::require_finite(
            "process \"p0\" colour \"flow:0\"",
            &[run(0.5), run(f64::INFINITY)],
        )
        .unwrap_err();
        assert_eq!(error.kind(), crate::RusticolErrorKind::Evaluation);
        assert!(
            error.to_string().starts_with(
                "recurrence export quantity `[1].reduction[0].weight` of process \"p0\" \
                 colour \"flow:0\" is not finite (inf)"
            ),
            "{error}"
        );
        let closure = DirectExportInstruction::Closure {
            amplitude: 0,
            left: 0,
            right: 1,
            component_factors: vec![
                ExportComplex::ONE,
                ExportComplex {
                    re: 1.0,
                    im: f64::NAN,
                },
            ],
            factor: ExportComplex::ONE,
        };
        let error = finite::require_finite("a body", &[closure]).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("`[0].component_factors[1].im` of a body is not finite (NaN)"),
            "{error}"
        );
        let parameter = RecurrenceExportParameter {
            name: "particle.23.width".to_owned(),
            value: ExportComplex {
                re: f64::NEG_INFINITY,
                im: 0.0,
            },
        };
        let error = finite::require_finite("the recurrence export", &[parameter]).unwrap_err();
        assert!(error.to_string().contains("`[0].value.re`"), "{error}");
        assert!(error.to_string().contains("(-inf)"), "{error}");
    }

    #[test]
    fn alpha_s_export_does_not_double_count_factored_builtin_couplings() {
        let mut parts = crate::recurrence::valid_direct_plan_parts_fixture();
        parts.amplitude_orders.names = vec!["QCD".to_owned()];
        parts.amplitude_orders.powers = vec![3];
        let plan = DirectRecurrencePlan::new(parts).unwrap();
        let parameters = [RecurrenceExportParameter {
            name: "normalization.alpha_s_me_check".to_owned(),
            value: ExportComplex { re: 0.118, im: 0.0 },
        }];
        let exported = export_alpha_s(
            &parameters,
            plan.amplitude_orders(),
            3,
            Some("normalization.alpha_s_me_check"),
        )
        .unwrap();
        assert_eq!(exported.squared_amplitude_power, Some(3));
        assert_eq!(exported.value, parameters[0].value);

        let without_orders = crate::recurrence::valid_direct_plan_fixture();
        assert_eq!(
            export_alpha_s(
                &parameters,
                without_orders.amplitude_orders(),
                3,
                Some("normalization.alpha_s_me_check")
            )
            .unwrap()
            .squared_amplitude_power,
            Some(3),
        );
    }

    #[test]
    fn alpha_s_uses_declared_custom_parameter_and_keeps_mixed_order_identity() {
        let model = json!({ "ir": { "parameters": [
            { "name": "custom_strong_input", "nature": "external", "lhablock": "sminputs", "lhacode": [3] },
            { "name": "aS", "nature": "external", "lhablock": "UNRELATED", "lhacode": [1] }
        ]}});
        let name = declared_alpha_s_parameter(&model).unwrap();
        assert_eq!(name, "custom_strong_input");
        let parameters = [RecurrenceExportParameter {
            name: name.clone(),
            value: ExportComplex { re: 0.117, im: 0.0 },
        }];
        let orders = crate::recurrence::DirectAmplitudeOrders {
            names: vec!["QCD".to_owned()],
            component_count: 2,
            powers: vec![2, 3],
            closure_components: vec![0, 1],
        };
        let exported = export_alpha_s(&parameters, &orders, 0, Some(&name)).unwrap();
        assert_eq!(exported.parameter, name);
        assert_eq!(exported.value, parameters[0].value);
        assert_eq!(exported.squared_amplitude_power, None);
        assert!(export_alpha_s(&parameters, &orders, 0, None).is_none());

        let explicit = json!({ "extensions": { "alpha_s_parameter": "declared_strong" }, "ir": { "parameters": [] } });
        assert_eq!(
            declared_alpha_s_parameter(&explicit).as_deref(),
            Some("declared_strong")
        );
        let nested = json!({
            "model": { "extensions": { "alpha_s_parameter": "nested_strong" } },
            "ir": { "parameters": [{ "name": "nested_strong", "nature": "external", "lhablock": "CUSTOM", "lhacode": [7] }] }
        });
        assert_eq!(
            declared_alpha_s_parameter(&nested).as_deref(),
            Some("nested_strong")
        );
        let name_only = json!({ "ir": { "parameters": [{ "name": "aS", "nature": "external" }] } });
        assert_eq!(declared_alpha_s_parameter(&name_only), None);
    }

    #[test]
    fn alpha_s_falls_back_to_the_runtime_normalization_contract() {
        let parameter = |name: &str| RecurrenceExportParameter {
            name: name.to_owned(),
            value: ExportComplex { re: 0.118, im: 0.0 },
        };
        let normalization = super::super::model_parameters::NORMALIZATION_ALPHA_S_PARAMETER;
        // A compiled built-in model declares nothing, but its runtime applies
        // alpha_s through the normalization parameter.
        let builtin = [parameter("particle.23.mass"), parameter(normalization)];
        assert_eq!(
            resolve_alpha_s_parameter(None, &builtin).as_deref(),
            Some(normalization)
        );
        // A declaration naming a runtime parameter wins; one naming no runtime
        // parameter cannot hide the contract.
        let ufo = [parameter("aS"), parameter("MZ")];
        assert_eq!(
            resolve_alpha_s_parameter(Some("aS"), &ufo).as_deref(),
            Some("aS")
        );
        assert_eq!(
            resolve_alpha_s_parameter(Some("alpha_s"), &builtin).as_deref(),
            Some(normalization)
        );
        assert_eq!(resolve_alpha_s_parameter(Some("alpha_s"), &ufo), None);
        assert_eq!(resolve_alpha_s_parameter(None, &ufo), None);
    }
}

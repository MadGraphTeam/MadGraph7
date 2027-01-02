// SPDX-License-Identifier: 0BSD

//! Python-independent Rusticol runtime core.

#[cfg(not(any(
    feature = "f64-compiled",
    feature = "f64-symjit",
    feature = "symbolica-runtime"
)))]
compile_error!("rusticol-core requires at least one evaluator runtime feature");

mod artifact;
#[cfg(feature = "symbolica-runtime")]
pub mod diagnostics;
pub mod direct_arena;
pub mod eager_layout;
mod eager_lowering_v3;
mod eager_plan_v3_pacbin;
#[cfg(any(feature = "f64-compiled", feature = "f64-symjit"))]
mod eager_runtime;
mod eager_tables;
mod engine;
mod error;
mod fx_hash;
pub mod kinematics_improvement;
#[cfg(feature = "symbolica-runtime")]
mod licence;
#[cfg(feature = "symbolica-runtime")]
pub mod loop_artifact;
#[cfg(feature = "symbolica-runtime")]
pub mod loop_execution;
#[cfg(feature = "symbolica-runtime")]
pub mod loop_runtime;
#[cfg(feature = "loop-v2")]
pub mod loop_v2;
mod metadata;
#[cfg(feature = "symbolica-runtime")]
pub mod model_proofs;
pub mod narrow;
pub mod pacbin;
#[cfg(feature = "symbolica-runtime")]
pub mod phase_space;
pub mod recurrence;
#[cfg(feature = "symbolica-runtime")]
mod row_evaluator;
pub mod scalar_primitives;
#[cfg(feature = "symbolica-runtime")]
pub mod source_bindings;
#[cfg(feature = "symbolica-runtime")]
pub mod source_scalar;
pub mod specialization_guards;
#[cfg(feature = "symbolica-runtime")]
pub mod symbol_order;
mod symjit_huge_pages;

pub use artifact::{
    ArtifactKind, ArtifactManifest, ArtifactProcess, ArtifactSelection, FlavourUnionMemberRecord,
    FlavourUnionPatterns, Payload, PayloadRole, ProcessAlias, ProcessGroupRelation, Target,
    VerifiedArtifact, runtime_target_info,
};
pub use eager_lowering_v3::*;
pub use eager_plan_v3_pacbin::*;
#[cfg(any(feature = "f64-compiled", feature = "f64-symjit"))]
pub use eager_runtime::{
    DEFAULT_EAGER_POINT_TILE_SIZE, DEFAULT_EAGER_WORKSPACE_MIB,
    EAGER_HOMOGENEOUS_LINEAR_CURRENT_PROOF, EAGER_INDEPENDENT_BLOCK_SIZE, EagerComplex64,
    EagerDirectClosureSpec, EagerExecutionPlan, EagerExecutionRuntime, EagerKernelBackend,
    EagerKernelCall, EagerKernelInput, EagerKernelRole, EagerKernelSpec, EagerPlanDefinition,
    EagerPlanDimensions, EagerPlanPayloads, EagerReductionEntry, EagerReductionGroup,
    EagerRuntimeOptions, EagerSelectorPayloads, EagerSelectorStagePayload, EagerStagePayload,
};
pub use eager_tables::{
    EAGER_KERNEL_ABI, EAGER_LC_TOPOLOGY_REPLAY_RUNTIME_CAPABILITY,
    EAGER_OUTPUT_FACTOR_COUPLING_IMAG, EAGER_OUTPUT_FACTOR_COUPLING_REAL, EAGER_OUTPUT_FACTOR_NONE,
    EAGER_PLAN_ABI, EAGER_RUNTIME_CAPABILITY, EAGER_SELECTOR_DOMAINS_ABI, EagerAttachmentRow,
    EagerClosureRow, EagerCouplingRow, EagerFinalizationRow, EagerInvocationRow,
    EagerSelectorDomainIdRow, EagerSelectorDomainRow, EagerSelectorGroupRow, MISSING_U32,
};
#[cfg(feature = "f64-symjit")]
pub use engine::eager_direct_descriptor_for_source_application_bytes;
pub use engine::{
    AmplitudeOrderCatalog, AssignmentOutputMode, COMPANION_LC_RUNTIME_CAPABILITY, CompanionLcKind,
    FLAVOUR_UNION_ASSIGNMENTS_RUNTIME_CAPABILITY, FLAVOUR_UNION_CONTRACTED_RUNTIME_CAPABILITY,
    FLAVOUR_UNION_CROSS_SIDE_RELABELLING_RUNTIME_CAPABILITY,
    FLAVOUR_UNION_CROSSING_RUNTIME_CAPABILITY, FLAVOUR_UNION_RELABELLING_RUNTIME_CAPABILITY,
    MAX_RELABELLED_ASSIGNMENTS, NativeAssignmentRelabelling, NativeColorComponent,
    NativeCorrelatedEvaluation, NativeCorrelatedRequest, NativeDecimalCorrelatedEvaluation,
    NativeDecimalCorrelatedRequest, NativeDecimalEvaluation, NativeDecimalGradedEvaluation,
    NativeDecimalResolvedEvaluation, NativeDecimalSpinCorrelationVectors,
    NativeEagerExactAttachment, NativeEagerExactClosure, NativeEagerExactCoupling,
    NativeEagerExactFinalization, NativeEagerExactInvocation, NativeEagerExactSections,
    NativeEagerExactStage, NativeExternalParticle, NativeGradedCorrelatedEvaluation,
    NativeGradedEvaluation, NativeHelicityConfiguration, NativeModelParameter, NativeNcExpansion,
    NativeProfiledEvaluation, NativeRationalFactor, NativeRecurrenceExactExecutor,
    NativeRecurrenceExactFactor, NativeRecurrenceExactSections, NativeRecurrenceSelectorPlan,
    NativeResolvedEvaluation, NativeRuntime, NativeRuntimeMetadata, NativeRuntimeProfile,
    NativeSpinCorrelationVectors, NativeUnionAssignment, NativeUnionCrossing, RuntimeCapability,
    SquaredAmplitudeOrder, preflight_prepared_kernel_pack, supported_runtime_capabilities,
};
#[cfg(feature = "on-the-fly-test-support")]
pub use engine::{
    NativeOnTheFlyArtifactProbeV1, NativeOnTheFlyCurrentProbeV1,
    NativeOnTheFlyExecutionComponentV1, NativeOnTheFlyExecutionDiagnosticV1,
    NativeOnTheFlyFamilyProbeV1, NativeOnTheFlyFamilyQueryProbeV1,
};
#[cfg(any(feature = "f64-compiled", feature = "f64-symjit"))]
pub use engine::{
    NativeOnTheFlyWarmUpEvent, NativeOnTheFlyWarmUpEventKind, NativeOnTheFlyWarmUpObserver,
    NativeOnTheFlyWarmUpResult, NativeOnTheFlyWarmUpStage,
};
#[cfg(any(feature = "f64-compiled", feature = "f64-symjit"))]
pub use engine::{
    RecurrenceExport, RecurrenceExportAlphaS, RecurrenceExportCrossing, RecurrenceExportCurrent,
    RecurrenceExportHelicity, RecurrenceExportKernel, RecurrenceExportLeg,
    RecurrenceExportMomentumTerm, RecurrenceExportParameter, RecurrenceExportPatternTerm,
    RecurrenceExportProgram, RecurrenceExportReduction, RecurrenceExportRun,
};
pub use error::{RusticolError, RusticolErrorKind, RusticolResult};
pub use metadata::{
    ColorAccuracy, ColorComponent, ContractedColor, Coverage, ExternalParticle, Helicity,
    LcColorFlow, ModelParameter, ParameterKind, ParticleRole, ProcessPhysics, Reduction,
    ReductionGroup, ReductionKind, SelectorCapabilities, canonical_lc_flow_word,
};

pub const PYTHON_API_VERSION: u32 = 1;
pub const TOML_SCHEMA_VERSION: u32 = 1;
pub const COMPILED_MODEL_SCHEMA_VERSION: u32 = 9;
pub const PROCESS_ARTIFACT_SCHEMA_VERSION: u32 = 3;
/// The physics a runtime serves: raised whenever artifacts of earlier builds
/// may hold values this build no longer serves (the format floor: every reader
/// refuses another number, so nothing an earlier build wrote is evaluated).
pub const RUNTIME_PHYSICS_SCHEMA_VERSION: u32 = 2;
pub const C_ABI_VERSION: u32 = 1;
// The whole-state import of a Python Evaluator.save()
// (`evaluator::backend::whole_state_for_import`) also reads Symbolica's
// private `Symbol::export` record layout of this ABI; it falls back to the
// unpatched import when the layout does not parse.
pub const SYMBOLICA_SERIALIZATION_ABI: &str = "symbolica-bincode2-v2";

/// The pyamplicol (PyPI) version this runtime reports and admits.
pub fn package_version() -> &'static str {
    artifact::rusticol_package_version()
}

/// Unstable implementation details shared with pyAmpliCol's private PyO3
/// extension and native loop consumer. Absent from ordinary/default builds.
#[cfg(feature = "python-generation-bridge")]
#[doc(hidden)]
pub mod __private {
    use crate::RusticolResult;
    use crate::recurrence::template::{
        OwnedRecurrenceTemplateInput, ValidatedRecurrenceTemplateInput,
    };
    use crate::recurrence::{PreparedDirectExecutorCatalog, SemanticDigest};

    /// Reuse the generic tree massless Dirac wavefunctions in one native batch.
    #[cfg(feature = "symbolica-runtime")]
    pub fn massless_dirac_batch<T>(
        momenta: &[[T; 4]],
        helicities: &[i32],
        antiquarks: &[bool],
    ) -> RusticolResult<Vec<[symbolica::domains::float::Complex<T>; 4]>>
    where
        T: symbolica::domains::float::Real
            + symbolica::domains::float::RealLike
            + From<f64>
            + PartialOrd
            + Clone,
    {
        crate::engine::massless_dirac_batch(momenta, helicities, antiquarks)
    }

    /// Decode the exact coefficients of a Python `Evaluator.save()` payload.
    /// Reuses the production decoder and its complete-input validation.
    #[cfg(feature = "symbolica-runtime")]
    pub fn decode_exact_evaluator_state(
        bytes: &[u8],
    ) -> RusticolResult<
        symbolica::evaluate::ExpressionEvaluator<
            symbolica::domains::float::Complex<symbolica::domains::rational::Rational>,
        >,
    > {
        crate::engine::decode_exact_evaluator_state(bytes)
    }

    /// Symbolica's scalar evaluator over row-major batches, one row at a time.
    #[cfg(feature = "symbolica-runtime")]
    pub use crate::row_evaluator::RowEvaluator;

    /// A Python `Evaluator.save()` in its canonical stored form (an empty
    /// Symbolica state for an evaluator without symbolic data, else only the
    /// state its evaluator references, numbered canonically);
    /// `None` when it already is in it (the generation writers' form,
    /// `pyamplicol.evaluators.symbolica_helpers.saved_evaluator`).
    #[cfg(feature = "symbolica-runtime")]
    pub fn canonical_saved_evaluator(bytes: &[u8]) -> RusticolResult<Option<Vec<u8>>> {
        crate::engine::canonical_saved_evaluator(bytes)
    }

    /// Unstable cold-path bridge for the private PyO3 artifact generator.
    #[doc(hidden)]
    pub fn compile_symbolica_program_to_plane_application_bytes(
        program_repr: &str,
        input_complex_count: usize,
        output_complex_count: usize,
        optimization_level: u8,
        compress: bool,
    ) -> RusticolResult<Vec<u8>> {
        crate::engine::compile_symbolica_program_to_plane_application_bytes(
            program_repr,
            input_complex_count,
            output_complex_count,
            optimization_level,
            compress,
        )
    }

    /// Unstable diagnostic bridge: the CPU features that decide SymJIT's code
    /// path on this CPU and whether its load-time code generation runs here
    /// (the loaders' CPU gate).
    #[doc(hidden)]
    #[cfg(any(feature = "f64-compiled", feature = "f64-symjit"))]
    pub fn symjit_host_cpu() -> (Vec<&'static str>, bool) {
        (
            crate::engine::symjit_cpu_features(),
            crate::engine::symjit_host_cpu_supported(),
        )
    }

    /// Unstable diagnostic bridge: the distinct SymJIT P-kernel applications
    /// compiled in this process (each is compiled once and shared by every
    /// later load of the same bytes).
    #[doc(hidden)]
    #[cfg(any(feature = "f64-compiled", feature = "f64-symjit"))]
    pub fn symjit_plane_code_cache_len() -> usize {
        crate::engine::plane_code_cache_len()
    }

    /// Unstable diagnostic bridge: the SymJIT P-kernel builds started in this
    /// process (one per distinct application whatever the concurrency, plus
    /// the retries of failed builds).
    #[doc(hidden)]
    #[cfg(any(feature = "f64-compiled", feature = "f64-symjit"))]
    pub fn symjit_plane_code_builds() -> usize {
        crate::engine::plane_code_builds()
    }

    /// Unstable diagnostic bridge: `rounds` SymJIT kernels compiled,
    /// executed and dropped in turn outside the kernel cache, each on pages
    /// an earlier one may have vacated; `(rounds, reused)` or the error of a
    /// wrong value or of no observed reuse.
    #[doc(hidden)]
    #[cfg(any(feature = "f64-compiled", feature = "f64-symjit"))]
    pub fn symjit_reused_code_pages_selftest(
        rounds: usize,
    ) -> crate::RusticolResult<(usize, usize)> {
        crate::engine::reused_code_pages_selftest(rounds)
    }

    /// Unstable cold-path bridge: evaluate a stored complex plane application
    /// through the production loader ((re, im) per value, row-major by point).
    #[doc(hidden)]
    pub fn evaluate_plane_application_bytes(
        application: &[u8],
        input_complex_count: usize,
        output_complex_count: usize,
        inputs: &[f64],
        point_count: usize,
    ) -> RusticolResult<Vec<f64>> {
        crate::engine::evaluate_plane_application_bytes(
            application,
            input_complex_count,
            output_complex_count,
            inputs,
            point_count,
        )
    }

    /// Build one authenticated compact recurrence cold-load image from the
    /// already staged, ordinary JSON payloads and typed payload inventory.
    #[doc(hidden)]
    pub fn build_recurrence_bootstrap_image_v1(
        context_json: &[u8],
        execution_json: &[u8],
        physics_json: &[u8],
    ) -> RusticolResult<Vec<u8>> {
        crate::engine::build_recurrence_bootstrap_image_v1(
            context_json,
            execution_json,
            physics_json,
        )
    }

    /// Unstable cold-path bridge for constructing the compact private
    /// on-the-fly process seed from source-only projection JSON.
    #[doc(hidden)]
    pub fn project_recurrence_template_catalog_json_v1(
        value: &serde_json::Value,
    ) -> RusticolResult<OwnedRecurrenceTemplateInput> {
        crate::recurrence::template_json::project_recurrence_template_catalog_json_v1(value)
    }

    /// Unstable cold-path bridge for encoding ordered validated compact seeds.
    #[doc(hidden)]
    pub fn build_on_the_fly_process_seed_bytes_batch_v1(
        ordered_source_projection_jsons: &[Vec<u8>],
        templates: &ValidatedRecurrenceTemplateInput,
        direct_catalog: &PreparedDirectExecutorCatalog,
        prepared_pack_digest: SemanticDigest,
    ) -> RusticolResult<Vec<Vec<u8>>> {
        let mut projections = Vec::new();
        projections
            .try_reserve_exact(ordered_source_projection_jsons.len())
            .map_err(|error| {
                crate::RusticolError::invalid_argument(format!(
                    "process-projection allocation failed: {error}"
                ))
            })?;
        for (index, source_projection_json) in ordered_source_projection_jsons.iter().enumerate() {
            let projection =
                crate::recurrence::on_the_fly::parse_on_the_fly_process_seed_projection_v1(
                    source_projection_json,
                )
                .map_err(|error| {
                    crate::RusticolError::with_kind(
                        error.kind(),
                        format!(
                            "on-the-fly process seed projection at index {index} failed: {error}"
                        ),
                    )
                })?;
            projections.push(projection);
        }
        let seeds = crate::recurrence::on_the_fly::build_on_the_fly_process_seeds_v1(
            projections,
            templates,
            direct_catalog,
            prepared_pack_digest,
        )?;
        let mut encoded = Vec::new();
        encoded.try_reserve_exact(seeds.len()).map_err(|error| {
            crate::RusticolError::invalid_argument(format!(
                "encoded process-seed allocation failed: {error}"
            ))
        })?;
        for (index, seed) in seeds.iter().enumerate() {
            encoded.push(
                crate::recurrence::on_the_fly::seed_codec::encode_on_the_fly_process_seed_v1(seed)
                    .map_err(|error| {
                        crate::RusticolError::with_kind(
                            error.kind(),
                            format!(
                                "on-the-fly process seed encoding at index {index} failed: {error}"
                            ),
                        )
                    })?,
            );
        }
        Ok(encoded)
    }

    /// Unstable singleton wrapper retained for the private PyO3 generator.
    #[doc(hidden)]
    pub fn build_on_the_fly_process_seed_bytes_v1(
        source_projection_json: &[u8],
        templates: &ValidatedRecurrenceTemplateInput,
        direct_catalog: &PreparedDirectExecutorCatalog,
        prepared_pack_digest: SemanticDigest,
    ) -> RusticolResult<Vec<u8>> {
        let payloads = build_on_the_fly_process_seed_bytes_batch_v1(
            &[source_projection_json.to_vec()],
            templates,
            direct_catalog,
            prepared_pack_digest,
        )?;
        let [payload] = <[Vec<u8>; 1]>::try_from(payloads).map_err(|payloads| {
            crate::RusticolError::internal(format!(
                "singleton process-seed byte batch returned {} payloads",
                payloads.len()
            ))
        })?;
        Ok(payload)
    }

    /// Unstable cold-path bridge for inspecting one authoritative native
    /// process seed without exposing the internal seed representation.
    #[doc(hidden)]
    pub fn inspect_on_the_fly_process_seed_identity_json_v1(
        payload: &[u8],
    ) -> RusticolResult<String> {
        let seed = crate::recurrence::on_the_fly::decode_on_the_fly_process_seed_v1(payload)?;
        serde_json::to_string(&seed.identity()).map_err(|error| {
            crate::RusticolError::serialization(format!(
                "could not serialize on-the-fly process-seed identity: {error}"
            ))
        })
    }
}
pub const ARTIFACT_MANIFEST_FILE: &str = "artifact.json";

/// Mach-O section that groups the artifact cold-load functions on Apple
/// targets, so loading an artifact touches few `__TEXT` pages. Use it as
/// `#[cfg_attr(target_vendor = "apple", unsafe(link_section = crate::rcl_load_section!()))]`
/// next to `inline(never)`, on functions only. `regular,pure_instructions`
/// declares a code section: without it the macOS linker warns that the
/// functions' unwind information lies outside a code section.
#[cfg(target_vendor = "apple")]
macro_rules! rcl_load_section {
    () => {
        "__TEXT,__rcl_load,regular,pure_instructions"
    };
}
#[cfg(target_vendor = "apple")]
pub(crate) use rcl_load_section;

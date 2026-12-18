// SPDX-License-Identifier: 0BSD

use super::*;

#[test]
fn json_model_parameter_defaults_round_trip_binary64() {
    let expected = f64::from_bits(0x3fdd_8fdb_d004_403d);
    let encoded = serde_json::to_vec(&ModelParameter {
        name: "derived_coupling_88".to_owned(),
        kind: ParameterKind::Derived,
        default_real: 0.0,
        default_imaginary: expected,
        mutable: false,
    })
    .expect("serialize model parameter");
    let decoded: ModelParameter = serde_json::from_slice(&encoded).expect("parse model parameter");

    assert_eq!(decoded.default_imaginary.to_bits(), expected.to_bits());
}

fn valid_physics() -> ProcessPhysics {
    ProcessPhysics {
        schema_version: RUNTIME_PHYSICS_SCHEMA_VERSION,
        kind: "pyamplicol-resolved-physics".to_string(),
        process_id: "p0".to_string(),
        process: "a b > c".to_string(),
        color_accuracy: ColorAccuracy::Full,
        coverage: Coverage {
            helicities: "complete".to_string(),
            color: "contracted".to_string(),
            color_kind: "contracted-color".to_string(),
            structural_zero_helicity_count: 0,
        },
        external_particles: (0..3)
            .map(|index| ExternalParticle {
                index,
                label: index + 1,
                particle: format!("particle-{index}"),
                pdg: index as i32 + 1,
                role: if index < 2 {
                    ParticleRole::Initial
                } else {
                    ParticleRole::Final
                },
                momentum_slot: index,
                momentum_components: [
                    "E".to_string(),
                    "px".to_string(),
                    "py".to_string(),
                    "pz".to_string(),
                ],
            })
            .collect(),
        helicities: vec![Helicity {
            id: "helicity:0".to_string(),
            index: 0,
            values: vec![1, -1, 1],
            computed: true,
            structural_zero: false,
            representative_id: "helicity:0".to_string(),
            coefficient: 1.0,
        }],
        color_components: vec![ColorComponent::ContractedColor(ContractedColor {
            id: "contracted".to_string(),
            index: 0,
            description: "coherent contracted color".to_string(),
            nc_degree: None,
        })],
        reduction: Reduction {
            kind: ReductionKind::ContractedColor,
            groups: vec![ReductionGroup {
                id: "group:0".to_string(),
                representative_helicity_id: "helicity:0".to_string(),
                representative_color_id: "contracted".to_string(),
                physical_helicity_ids: vec!["helicity:0".to_string()],
                physical_color_ids: vec!["contracted".to_string()],
            }],
        },
        model_parameters: Vec::new(),
        selectors: SelectorCapabilities {
            helicity: true,
            color_flow: false,
            contracted_color: false,
        },
        extensions: BTreeMap::new(),
    }
}

#[test]
fn normative_physics_metadata_validates() {
    valid_physics().validate().unwrap();
}

#[test]
fn nonzero_members_require_computed_representatives() {
    let mut physics = valid_physics();
    physics.helicities[0].computed = false;

    let error = physics.validate().unwrap_err();

    assert_eq!(error.kind(), crate::RusticolErrorKind::Artifact);
    assert!(error.to_string().contains("non-computed representative"));
}

#[test]
fn momentum_slots_must_be_a_complete_permutation() {
    let mut physics = valid_physics();
    physics.external_particles[2].momentum_slot = 1;

    let error = physics.validate().unwrap_err();

    assert_eq!(error.kind(), crate::RusticolErrorKind::Artifact);
    assert!(error.to_string().contains("momentum slot"));
}

#[test]
fn leg_dependent_public_ids_have_no_length_cap() {
    // A 100-leg helicity id (3n + 1 characters) is past the old 255-byte cap.
    let helicity = format!("h:{}", vec!["+1"; 100].join(","));
    assert!(helicity.len() > 255);
    validate_public_id(&helicity, "helicity id").unwrap();
    validate_public_id(&format!("flow:{}", vec!["7"; 200].join(",")), "color id").unwrap();
    // A process id names a path component: 255 bytes at most.
    validate_process_id(&"p".repeat(255), "process id").unwrap();
    let error = validate_process_id(&"p".repeat(256), "process id").unwrap_err();
    assert!(error.message().contains("255 bytes"), "{error:?}");
    assert!(validate_public_id("", "helicity id").is_err());
    assert!(validate_public_id("h:+1/2", "helicity id").is_err());
}

#[test]
fn lines_and_traces_colour_ids_may_separate_their_traces() {
    for valid in [
        "flow:3,4|1,2",
        "flow:1,5,2|3,4|6,7",
        "flow:1,3,4,2",
        "flow:|1,2|3,4",
    ] {
        validate_color_id(valid).unwrap();
    }
    for invalid in [
        "flow:3,4|",
        "flow:|1,2",
        "flow:||1,2",
        "flow:3,4||1,2",
        "flow:3,a|1,2",
        "h:+1|-1",
        "|flow:1",
    ] {
        assert!(validate_color_id(invalid).is_err(), "{invalid}");
    }
    assert!(validate_public_id("flow:3,4|1,2", "helicity id").is_err());
}

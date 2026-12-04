// SPDX-License-Identifier: 0BSD

use super::*;
use crate::recurrence::direct_plan::tests::valid_plan;
use std::io::{self, Write};

#[derive(Default)]
struct CountingWriter {
    written: u64,
}

impl Write for CountingWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.written += bytes.len() as u64;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn direct_codec_round_trips_deterministically() {
    let plan = valid_plan();
    let first = encode_recurrence_direct_plan_v2(&plan).unwrap();
    let second = encode_recurrence_direct_plan_v2(&plan).unwrap();
    assert_eq!(first, second);
    let decoded = decode_recurrence_direct_plan_v2(&first).unwrap();
    assert_eq!(
        decoded
            .closure_proofs()
            .three_line_traversal_certificates()
            .len(),
        1
    );
    assert_eq!(decoded, plan);
}

#[test]
fn direct_codec_stream_matches_the_vec_adapter() {
    let plan = valid_plan();
    let expected = encode_recurrence_direct_plan_v2(&plan).unwrap();
    let mut streamed = Vec::new();
    let byte_count = encode_recurrence_direct_plan_v2_to_writer(&plan, &mut streamed).unwrap();
    assert_eq!(streamed, expected);
    assert_eq!(byte_count, expected.len() as u64);
}

#[test]
fn direct_codec_rejects_runtime_compacted_plans() {
    let complete = valid_plan();
    let runtime_layout_digest = complete.runtime_layout_digest();
    let closure_proof_digest = complete
        .closure_proofs()
        .expected_semantic_completeness_digest();
    let plan = complete.into_runtime_compacted();
    assert_eq!(plan.runtime_layout_digest(), runtime_layout_digest);
    assert_eq!(
        plan.closure_proofs()
            .expected_semantic_completeness_digest(),
        closure_proof_digest
    );
    assert!(plan.closure_proofs().contributions().is_empty());
    assert!(plan.closure_proofs().groups().is_empty());
    assert!(
        encode_recurrence_direct_plan_v2(&plan)
            .unwrap_err()
            .to_string()
            .contains("runtime-compacted plan cannot be serialized")
    );
}

#[test]
fn direct_codec_stream_crosses_the_former_eight_gib_boundary_without_allocating() {
    const EIGHT_GIB: u64 = 8 * 1024 * 1024 * 1024;
    let mut writer = Writer::with_bytes_written(CountingWriter::default(), EIGHT_GIB - 1);
    writer.raw(&[1, 2]).unwrap();
    assert_eq!(writer.bytes_written, EIGHT_GIB + 1);
    assert_eq!(writer.destination.written, 2);
}

#[test]
fn direct_codec_stream_rejects_only_true_u64_length_overflow() {
    let mut writer = Writer::with_bytes_written(CountingWriter::default(), u64::MAX);
    let error = writer.raw(&[1]).unwrap_err();
    assert!(error.to_string().contains("payload length overflows u64"));
    assert_eq!(writer.destination.written, 0);
}

#[test]
fn direct_codec_rejects_every_tested_truncation_boundary() {
    let bytes = encode_recurrence_direct_plan_v2(&valid_plan()).unwrap();
    for length in [0, 1, 7, 8, 15, 64, bytes.len() / 2, bytes.len() - 1] {
        let error = decode_recurrence_direct_plan_v2(&bytes[..length]).unwrap_err();
        assert!(
            error.to_string().contains("truncated")
                || error.to_string().contains("unsupported recurrence")
                || error.to_string().contains("cannot fit"),
            "unexpected error at truncation {length}: {error}"
        );
    }
}

#[test]
fn direct_codec_rejects_old_v1_magic_explicitly() {
    let mut bytes = encode_recurrence_direct_plan_v2(&valid_plan()).unwrap();
    bytes[..8].copy_from_slice(b"PACRPLAN");
    let error = decode_recurrence_direct_plan_v2(&bytes).unwrap_err();
    assert!(error.to_string().contains("regenerate with direct-plan v2"));
}

#[test]
fn direct_codec_detects_a_valid_field_mutation_through_layout_digest() {
    let mut bytes = encode_recurrence_direct_plan_v2(&valid_plan()).unwrap();
    // Header offset 20 is point_tile_size. Keep it nonzero and structurally
    // valid so the authenticated layout digest is the rejecting invariant.
    bytes[20..24].copy_from_slice(&128_u32.to_le_bytes());
    let error = decode_recurrence_direct_plan_v2(&bytes).unwrap_err();
    assert!(error.to_string().contains("runtime-layout digest mismatch"));
}

#[test]
fn direct_codec_rejects_nonzero_reserved_fields() {
    let mut bytes = encode_recurrence_direct_plan_v2(&valid_plan()).unwrap();
    // The replay-map flag without the destination-pattern flag.
    bytes[12..16].copy_from_slice(&HEADER_FLAG_REPLAY_PATTERN_MAPS.to_le_bytes());
    let error = decode_recurrence_direct_plan_v2(&bytes).unwrap_err();
    assert!(error.to_string().contains("header flags"));
}

#[test]
fn direct_codec_round_trips_flavour_union_destination_patterns() {
    let plan = valid_plan();
    let normal = encode_recurrence_direct_plan_v2(&plan).unwrap();
    assert_eq!(&normal[12..16], &0_u32.to_le_bytes());
    let mut parts = plan.clone().into_parts();
    parts.destination_patterns = DirectDestinationPatterns {
        pattern_count: 2,
        destination_patterns: vec![1; parts.amplitude_destinations.len()],
        replay_pattern_maps: Vec::new(),
    };
    let patterned = DirectRecurrencePlan::new(parts.clone()).unwrap();
    assert_ne!(
        patterned.runtime_layout_digest(),
        plan.runtime_layout_digest()
    );
    let bytes = encode_recurrence_direct_plan_v2(&patterned).unwrap();
    assert_eq!(
        &bytes[12..16],
        &HEADER_FLAG_DESTINATION_PATTERNS.to_le_bytes()
    );
    assert_eq!(decode_recurrence_direct_plan_v2(&bytes).unwrap(), patterned);

    if !parts.replay_targets.is_empty() {
        let mut mapped = parts.clone();
        mapped.destination_patterns.replay_pattern_maps =
            [1, 0].repeat(mapped.replay_targets.len());
        let mapped = DirectRecurrencePlan::new(mapped).unwrap();
        assert_ne!(mapped.runtime_layout_digest(), patterned.runtime_layout_digest());
        let bytes = encode_recurrence_direct_plan_v2(&mapped).unwrap();
        assert_eq!(
            &bytes[12..16],
            &(HEADER_FLAG_DESTINATION_PATTERNS | HEADER_FLAG_REPLAY_PATTERN_MAPS).to_le_bytes()
        );
        assert_eq!(decode_recurrence_direct_plan_v2(&bytes).unwrap(), mapped);
        let mut repeated = parts.clone();
        repeated.destination_patterns.replay_pattern_maps =
            [1, 1].repeat(repeated.replay_targets.len());
        assert!(DirectRecurrencePlan::new(repeated).is_err());
    }

    parts.destination_patterns.destination_patterns[0] = 2;
    assert!(DirectRecurrencePlan::new(parts).is_err());
}

#[test]
fn direct_codec_authenticates_three_line_traversal_payloads() {
    let mut bytes = encode_recurrence_direct_plan_v2(&valid_plan()).unwrap();
    let last = bytes
        .last_mut()
        .expect("encoded three-line proof payload is nonempty");
    *last ^= 1;
    let error = decode_recurrence_direct_plan_v2(&bytes).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("three-line traversal proof digest mismatch")
    );
}

#[test]
fn direct_codec_header_flag_marks_zero_colour_flow_destinations() {
    // A plan without zero colour-flow destinations keeps zero header flags
    // (bytes 12..16, after the magic and the version), as before.
    let bytes = encode_recurrence_direct_plan_v2(&valid_plan()).unwrap();
    assert_eq!(&bytes[12..16], &0_u32.to_le_bytes());
    // The flag must agree with the destinations; flag 2 marks the trailing
    // line-trace section (absent here), flags 4 and 8 the pattern table.
    for (flags, message) in [
        (
            HEADER_FLAG_ZERO_FLOW_DESTINATIONS,
            "zero colour-flow header flags disagree",
        ),
        (
            HEADER_FLAG_LINE_TRACE_SECTORS,
            "truncated line-trace sectors",
        ),
        (16, "unsupported nonzero header flags"),
    ] {
        let mut flagged = bytes.clone();
        flagged[12..16].copy_from_slice(&flags.to_le_bytes());
        let error = decode_recurrence_direct_plan_v2(&flagged).unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }
}

fn line_trace_descriptor() -> DirectLineTraceSectorDescriptor {
    // g(0) g(1) > t(2) t~(3) through a colour singlet.
    DirectLineTraceSectorDescriptor {
        physical_sector_id: 0,
        open_words: vec![vec![2, 3]],
        trace_words: vec![vec![0, 1]],
    }
}

fn four_source_parts() -> DirectRecurrencePlanParts {
    let mut parts = crate::recurrence::direct_plan::tests::valid_parts();
    parts.external_source_count = 4;
    parts.replay_targets[0].source_permutation_count = 4;
    parts.source_permutations = vec![0, 1, 2, 3];
    parts.replay_momentum_signs = vec![1; 4];
    parts.resolved_helicities[0].source_state_count = 4;
    parts.source_state_assignments = (0..4)
        .map(|source_slot| DirectSourceStateAssignment {
            source_slot,
            state_index: 0,
        })
        .collect();
    let helicity = parts.public_helicities[0];
    parts.resolved_helicities[0].public_helicity_count = 4;
    parts.public_helicities = vec![helicity; 4];
    parts
}

fn line_trace_plan() -> DirectRecurrencePlan {
    let mut parts = four_source_parts();
    parts.line_trace_sectors = vec![line_trace_descriptor()];
    DirectRecurrencePlan::new(parts).unwrap()
}

#[test]
fn direct_codec_writes_the_line_trace_section_only_when_present() {
    let plain = valid_plan();
    let plain_bytes = encode_recurrence_direct_plan_v2(&plain).unwrap();
    // Header flags (offset 12) of a plan without line-trace sectors keep the
    // line-trace bit clear, and its digest ignores the absent section.
    let flags = u32::from_le_bytes(plain_bytes[12..16].try_into().unwrap());
    assert_eq!(flags & HEADER_FLAG_LINE_TRACE_SECTORS, 0);
    let mut parts = crate::recurrence::direct_plan::tests::valid_parts();
    parts.line_trace_sectors = Vec::new();
    assert_eq!(
        DirectRecurrencePlan::new(parts)
            .unwrap()
            .runtime_layout_digest(),
        plain.runtime_layout_digest()
    );

    let plan = line_trace_plan();
    let bytes = encode_recurrence_direct_plan_v2(&plan).unwrap();
    let flags = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    assert_ne!(flags & HEADER_FLAG_LINE_TRACE_SECTORS, 0);
    let decoded = decode_recurrence_direct_plan_v2(&bytes).unwrap();
    assert_eq!(decoded.line_trace_sectors(), [line_trace_descriptor()]);
    assert_eq!(
        decoded.runtime_layout_digest(),
        plan.runtime_layout_digest()
    );
    assert_eq!(encode_recurrence_direct_plan_v2(&decoded).unwrap(), bytes);

    // The section is bound by the layout digest.
    let mut other = four_source_parts();
    other.line_trace_sectors = vec![DirectLineTraceSectorDescriptor {
        trace_words: vec![vec![0, 1]],
        open_words: vec![vec![3, 2]],
        physical_sector_id: 0,
    }];
    assert_ne!(
        DirectRecurrencePlan::new(other)
            .unwrap()
            .runtime_layout_digest(),
        plan.runtime_layout_digest()
    );

    // A reader without the section (flag cleared) finds trailing bytes; the
    // flag without the section is truncated; an unknown flag is refused.
    let mut cleared = bytes.clone();
    cleared[12..16].copy_from_slice(&(flags & !HEADER_FLAG_LINE_TRACE_SECTORS).to_le_bytes());
    assert!(decode_recurrence_direct_plan_v2(&cleared).is_err());
    let mut forged = plain_bytes.clone();
    forged[12..16].copy_from_slice(&(HEADER_FLAG_LINE_TRACE_SECTORS).to_le_bytes());
    assert!(decode_recurrence_direct_plan_v2(&forged).is_err());
    let mut unknown = plain_bytes;
    unknown[12..16].copy_from_slice(&4_u32.to_le_bytes());
    assert!(decode_recurrence_direct_plan_v2(&unknown).is_err());
}

#[test]
fn line_trace_descriptors_are_validated() {
    let valid = line_trace_descriptor();
    valid.validate(1, 4).unwrap();
    DirectLineTraceSectorDescriptor {
        physical_sector_id: 0,
        open_words: Vec::new(),
        trace_words: vec![vec![0, 1], vec![2, 3]],
    }
    .validate(1, 4)
    .expect("two closed traces without an open line");
    for (label, descriptor, sectors, sources) in [
        ("absent sector", valid.clone(), 0, 4),
        ("absent source", valid.clone(), 1, 3),
        (
            "unanchored trace",
            DirectLineTraceSectorDescriptor {
                trace_words: vec![vec![1, 0]],
                ..valid.clone()
            },
            1,
            4,
        ),
        (
            "one-source trace",
            DirectLineTraceSectorDescriptor {
                trace_words: vec![vec![0], vec![1]],
                ..valid.clone()
            },
            1,
            4,
        ),
        (
            "one trace without an open line",
            DirectLineTraceSectorDescriptor {
                open_words: Vec::new(),
                ..valid.clone()
            },
            1,
            4,
        ),
        (
            "no trace",
            DirectLineTraceSectorDescriptor {
                trace_words: Vec::new(),
                ..valid.clone()
            },
            1,
            4,
        ),
        (
            "repeated source",
            DirectLineTraceSectorDescriptor {
                open_words: vec![vec![2, 0]],
                ..valid.clone()
            },
            1,
            4,
        ),
    ] {
        assert!(descriptor.validate(sectors, sources).is_err(), "{label}");
    }
}

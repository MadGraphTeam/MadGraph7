// SPDX-License-Identifier: 0BSD

//! LC(h) beside FC from one selector-only companion pass (`lc_extraction`):
//! the owner-plane norm on colour-flow bases, or an LC kernel on the FC
//! symmetric-group transform (pure-gluon DDM).

use super::*;

/// How a companion derives LC(h) from its FC planes (fixed at load).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::engine) enum CompanionLcForm {
    /// `L * sum_g |A_g|^2` over the owner planes the FC reducer reads.
    OwnerSum { color_factor: f64 },
    /// `A^dagger M_LC A` with the LC kernels on the FC symmetric-group reducer.
    ColorKernel,
}

impl CompanionLcForm {
    pub(in crate::engine) const fn kind(self) -> CompanionLcKind {
        match self {
            Self::OwnerSum { .. } => CompanionLcKind::OwnerSum,
            Self::ColorKernel => CompanionLcKind::ColorKernel,
        }
    }
}

/// LC destination of one companion call, indexed exactly like the FC values;
/// every contracted entry is overwritten with `scale * LC`.
pub(in crate::engine) struct CompanionLc<'a> {
    pub(in crate::engine) form: CompanionLcForm,
    pub(in crate::engine) values: &'a mut [f64],
}

impl CompanionLc<'_> {
    pub(super) fn reborrow(&mut self) -> CompanionLc<'_> {
        CompanionLc {
            form: self.form,
            values: self.values,
        }
    }

    /// The destination of `range` (one tile, or one lane run).
    pub(super) fn slice(
        &mut self,
        range: std::ops::Range<usize>,
    ) -> RusticolResult<CompanionLc<'_>> {
        let values = self.values.get_mut(range).ok_or_else(|| {
            RusticolError::internal("companion LC destination does not cover the tile")
        })?;
        Ok(CompanionLc {
            form: self.form,
            values,
        })
    }
}

/// `out[p] = scale(p) * L * sum_g |A_g(p)|^2` over the tile's owner planes.
pub(super) fn owner_sum_tile<T: ContractedAmplitudeTile>(
    tile: &T,
    destinations: &[u32],
    scale: &impl Fn(usize) -> f64,
    color_factor: f64,
    out: &mut [f64],
) -> RusticolResult<()> {
    let point_count = tile.point_count();
    if out.len() != point_count {
        return Err(RusticolError::internal(
            "companion LC destination does not match its tile",
        ));
    }
    out.fill(0.0);
    for destination in destinations {
        let re = primary_local_plane(tile.destination_re(*destination))?;
        let im = primary_local_plane(tile.destination_im(*destination))?;
        let (re, im) = match (re.get(..point_count), im.get(..point_count)) {
            (Some(re), Some(im)) => (re, im),
            _ => {
                return Err(RusticolError::integrity(
                    "companion owner plane is shorter than its tile",
                ));
            }
        };
        // Plain mul/add vectorises without target FMA.
        for ((value, re), im) in out.iter_mut().zip(re).zip(im) {
            *value += re * re + im * im;
        }
    }
    for (point, value) in out.iter_mut().enumerate() {
        *value *= scale(point) * color_factor;
    }
    Ok(())
}

/// The load-time LC form of a selector-only companion, attaching a kernel
/// payload to `contraction`; `color_factor` is the raw manifest L.
pub(in crate::engine) fn companion_lc_form(
    extraction: Option<&RecurrenceCompanionLcExtraction>,
    color_factor: f64,
    contraction: &mut RecurrenceColorContraction,
    kernel: Option<RecurrenceColorContraction>,
) -> RusticolResult<Option<CompanionLcForm>> {
    let Some(extraction) = extraction else {
        if kernel.is_some() {
            return Err(RusticolError::internal(
                "companion LC kernel loaded without an LC extraction",
            ));
        }
        return Ok(None);
    };
    if !contraction.includes_color_factor() || contraction.component_count() != 1 {
        return Err(RusticolError::integrity(
            "companion LC extraction needs a one-component FC contraction with its colour factor",
        ));
    }
    match (extraction.kind.as_str(), kernel) {
        (COMPANION_LC_OWNER_SUM_KIND, None) => {
            if !is_power_of_three(color_factor) {
                return Err(RusticolError::integrity(format!(
                    "companion owner-sum LC needs a colour factor 3^k, found {color_factor}"
                )));
            }
            Ok(Some(CompanionLcForm::OwnerSum { color_factor }))
        }
        (COMPANION_LC_COLOR_KERNEL_KIND, Some(kernel)) => {
            contraction.attach_lc_kernel(kernel)?;
            Ok(Some(CompanionLcForm::ColorKernel))
        }
        (kind, _) => Err(RusticolError::integrity(format!(
            "companion LC extraction {kind:?} does not match its loaded kernel"
        ))),
    }
}

/// Whether `value` is exactly `3^k` for some integer `k >= 0`.
fn is_power_of_three(value: f64) -> bool {
    if !value.is_finite() || value < 1.0 {
        return false;
    }
    let mut power = 1.0_f64;
    while power < value {
        power *= 3.0;
    }
    power == value
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Planes {
        planes: Vec<(Vec<f64>, Vec<f64>)>,
        points: usize,
    }

    impl ContractedAmplitudeTile for Planes {
        fn point_count(&self) -> usize {
            self.points
        }
        fn destination_re(&self, destination_id: u32) -> Option<&[f64]> {
            self.planes
                .get(destination_id as usize)
                .map(|plane| &plane.0[..])
        }
        fn destination_im(&self, destination_id: u32) -> Option<&[f64]> {
            self.planes
                .get(destination_id as usize)
                .map(|plane| &plane.1[..])
        }
    }

    fn view(groups: usize, destinations: usize) -> PrimaryLocalColorViewV1 {
        PrimaryLocalColorViewV1 {
            auxiliary_destination_by_local_group: (0..groups as u32).collect(),
            local_group_by_primary_destination: (0..destinations as u32)
                .map(|destination| {
                    if (destination as usize) < groups {
                        destination
                    } else {
                        DIRECT_NONE_U32
                    }
                })
                .collect(),
            sparse_entries: None,
        }
    }

    fn planes(destinations: usize, points: usize) -> Planes {
        Planes {
            planes: (0..destinations)
                .map(|destination| {
                    (
                        (0..points)
                            .map(|point| ((destination * 7 + point * 3) % 11) as f64 / 3.0 - 1.5)
                            .collect(),
                        (0..points)
                            .map(|point| ((destination * 5 + point) % 13) as f64 / 7.0 - 0.5)
                            .collect(),
                    )
                })
                .collect(),
            points,
        }
    }

    /// FC and LC of one tile through the shared contraction entry point.
    fn contract(
        tile: &impl ContractedAmplitudeTile,
        contraction: &RecurrenceColorContraction,
        view: &PrimaryLocalColorViewV1,
        scales: &[f64],
        lc_form: Option<CompanionLcForm>,
    ) -> RusticolResult<(Vec<f64>, Vec<f64>)> {
        let points = tile.point_count();
        let groups = view.auxiliary_destination_by_local_group.len();
        let mut transform_re = vec![0.0; groups * points];
        let mut transform_im = vec![0.0; groups * points];
        let mut workspace = match contraction.runtime_reducer() {
            Some(RuntimeColorContractionReducer::SymmetricGroupFourier(reducer)) => {
                Some(reducer.workspace(points).unwrap())
            }
            _ => None,
        };
        let mut fc = vec![0.0; points];
        let mut lc = vec![f64::NAN; points];
        contract_primary_local_color_tile(
            tile,
            contraction,
            view,
            LaneScale::PerLane(scales),
            &mut transform_re,
            &mut transform_im,
            workspace.as_mut(),
            lc_form.map(|form| CompanionLc {
                form,
                values: &mut lc,
            }),
            |point, value| fc[point] += value,
        )?;
        Ok((fc, lc))
    }

    #[test]
    fn owner_sum_is_the_scaled_plane_norm_and_leaves_fc_bitwise_unchanged() {
        let contractions = [
            RecurrenceColorContraction::expanded_identity_for_runtime_test(),
            crate::recurrence::klein_four_walsh_color_contraction_fixture(),
            RecurrenceColorContraction::symmetric_group_s3_for_runtime_test((0..13).collect(), 13),
        ];
        let points = 5;
        let scales = [0.75, -1.25, 3.0e-3, 2.5, -0.5];
        let color_factor = 27.0;
        for contraction in contractions {
            let groups = contraction.local_group_count() as usize;
            let destinations = (contraction.destination_count() as usize).max(groups);
            let view = view(groups, destinations);
            let tile = planes(destinations, points);
            let (fc_only, untouched) = contract(&tile, &contraction, &view, &scales, None).unwrap();
            assert!(untouched.iter().all(|value| value.is_nan()));
            let (fc, lc) = contract(
                &tile,
                &contraction,
                &view,
                &scales,
                Some(CompanionLcForm::OwnerSum { color_factor }),
            )
            .unwrap();
            for (with, without) in fc.iter().zip(&fc_only) {
                assert_eq!(with.to_bits(), without.to_bits());
            }
            for (point, value) in lc.iter().enumerate() {
                let norm = (0..groups)
                    .map(|group| {
                        let (re, im) = &tile.planes[group];
                        re[point] * re[point] + im[point] * im[point]
                    })
                    .sum::<f64>();
                let expected = scales[point] * color_factor * norm;
                assert!((value - expected).abs() <= 1.0e-14 * expected.abs().max(1.0));
            }
            // No LC kernel is attached to any of these reducers.
            assert!(
                contract(
                    &tile,
                    &contraction,
                    &view,
                    &scales,
                    Some(CompanionLcForm::ColorKernel),
                )
                .is_err()
            );
        }
    }

    #[test]
    fn owner_sum_runs_on_combined_patterns_and_skips_zero_signs() {
        // Destinations (group, pattern): (0, 0), (0, 1), (1, 1); pattern 1 of
        // point 1 is non-finite under a zero sign and must stay out of LC.
        let tile = Planes {
            planes: vec![
                (vec![1.0, 2.0, 3.0], vec![0.5, 0.5, 0.5]),
                (vec![10.0, f64::INFINITY, 30.0], vec![1.0, f64::NAN, 3.0]),
                (vec![7.0, 8.0, 9.0], vec![0.0, 0.0, 0.0]),
            ],
            points: 3,
        };
        let (a, b, c) = ([1.0, -1.0], [1.0, 0.0], [0.0, 1.0]);
        let rows: [&[f64]; 3] = [&a, &b, &c];
        let (mut re, mut im) = (vec![f64::NAN; 2], vec![f64::NAN; 2]);
        let combined =
            combine_companion_patterns(&tile, &[0, 1, 1], &[0, 0, 1], 2, &rows, &mut re, &mut im)
                .unwrap();
        let scales = [2.0, 0.5, -1.0];
        let mut lc = vec![f64::NAN; 3];
        owner_sum_tile(&combined, &[0, 1], &|point| scales[point], 9.0, &mut lc).unwrap();
        // Combined planes: group 0 (-9-0.5i, 2+0.5i, 30+3i), group 1 (-7, 0, 9).
        let expected = [
            2.0 * 9.0 * (81.0 + 0.25 + 49.0),
            0.5 * 9.0 * (4.0 + 0.25),
            -9.0 * (900.0 + 9.0 + 81.0),
        ];
        for (value, expected) in lc.iter().zip(expected) {
            assert!((value - expected).abs() <= 1.0e-13 * expected.abs());
        }
        // A short destination is refused, not truncated.
        assert!(owner_sum_tile(&combined, &[0, 1], &|_| 1.0, 9.0, &mut lc[..2]).is_err());
    }

    #[test]
    fn symmetric_group_lc_kernel_matches_its_dense_form_with_fc_unchanged() {
        use crate::recurrence::{S3_FC_TEST_KERNELS, S3_LC_TEST_KERNELS};
        let fc_plan =
            RecurrenceColorContraction::symmetric_group_s3_for_runtime_test((0..13).collect(), 13);
        let lc_plan = RecurrenceColorContraction::symmetric_group_s3_with_kernels_for_runtime_test(
            (0..13).collect(),
            13,
            crate::recurrence::RecurrenceColorAccuracy::Lc,
            S3_LC_TEST_KERNELS,
        );
        let mut with_lc = fc_plan.clone();
        assert_eq!(
            companion_lc_form(
                Some(&RecurrenceCompanionLcExtraction {
                    kind: COMPANION_LC_COLOR_KERNEL_KIND.to_string(),
                    kernel: None,
                }),
                f64::NAN,
                &mut with_lc,
                Some(lc_plan),
            )
            .unwrap(),
            Some(CompanionLcForm::ColorKernel)
        );
        let points = 4;
        let view = view(13, 13);
        let tile = planes(13, points);
        let scales = [1.5, -0.25, 2.0, 0.125];
        let (fc_only, _) = contract(&tile, &fc_plan, &view, &scales, None).unwrap();
        let (fc, lc) = contract(
            &tile,
            &with_lc,
            &view,
            &scales,
            Some(CompanionLcForm::ColorKernel),
        )
        .unwrap();
        for (with, without) in fc.iter().zip(&fc_only) {
            assert_eq!(with.to_bits(), without.to_bits());
        }
        let amplitudes = (0..13)
            .flat_map(|group| {
                let (re, im) = &tile.planes[group];
                (0..points).map(move |point| (re[point], im[point]))
            })
            .collect::<Vec<_>>();
        let dense = |kernels| {
            RecurrenceColorContraction::symmetric_group_s3_dense_with_kernels_for_runtime_test(
                &amplitudes,
                points,
                kernels,
            )
        };
        for (point, (value, expected)) in lc.iter().zip(dense(S3_LC_TEST_KERNELS)).enumerate() {
            let expected = scales[point] * expected;
            assert!((value - expected).abs() <= 2.0e-11 * expected.abs().max(1.0));
        }
        for (point, (value, expected)) in fc.iter().zip(dense(S3_FC_TEST_KERNELS)).enumerate() {
            let expected = scales[point] * expected;
            assert!((value - expected).abs() <= 2.0e-11 * expected.abs().max(1.0));
        }
    }

    #[test]
    fn load_form_validates_kind_kernel_and_colour_factor() {
        let mut plan = RecurrenceColorContraction::expanded_identity_for_runtime_test();
        let owner_sum = RecurrenceCompanionLcExtraction {
            kind: COMPANION_LC_OWNER_SUM_KIND.to_string(),
            kernel: None,
        };
        assert_eq!(
            companion_lc_form(Some(&owner_sum), 81.0, &mut plan, None).unwrap(),
            Some(CompanionLcForm::OwnerSum { color_factor: 81.0 })
        );
        assert_eq!(
            companion_lc_form(None, 81.0, &mut plan, None).unwrap(),
            None
        );
        for bad in [0.0, -3.0, 8.0, 24.0, f64::INFINITY, f64::NAN] {
            assert!(companion_lc_form(Some(&owner_sum), bad, &mut plan, None).is_err());
        }
        // A colour-kernel extraction on a non-symmetric-group FC is refused.
        let kernel = RecurrenceColorContraction::symmetric_group_s3_with_kernels_for_runtime_test(
            (0..13).collect(),
            13,
            crate::recurrence::RecurrenceColorAccuracy::Lc,
            crate::recurrence::S3_LC_TEST_KERNELS,
        );
        let color_kernel = RecurrenceCompanionLcExtraction {
            kind: COMPANION_LC_COLOR_KERNEL_KIND.to_string(),
            kernel: None,
        };
        let mut walsh = crate::recurrence::klein_four_walsh_color_contraction_fixture();
        assert!(
            companion_lc_form(Some(&color_kernel), 1.0, &mut walsh, Some(kernel.clone())).is_err()
        );
        assert!(companion_lc_form(Some(&owner_sum), 27.0, &mut plan, Some(kernel)).is_err());
        assert!(companion_lc_form(Some(&color_kernel), 27.0, &mut plan, None).is_err());
        assert!(is_power_of_three(1.0) && is_power_of_three(3.0f64.powi(20)));
    }
}

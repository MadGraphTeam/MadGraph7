// SPDX-License-Identifier: 0BSD

//! Batched trie-node segment kernels (DESIGN.md §3.7, §5.2, §5.4): one
//! dressing step of an open-loop object, generic over the real carrier and
//! the SIMD lane count.
//!
//! The algebra is that of [`super::poly`]: an object holds, per row and
//! open-end column, the raw coefficients of a polynomial in `q` in NinjaRS's
//! tensor layout, a segment is a [`SegmentLayout`] of sparse entries
//! `X[loop_in][out] += c q^a`, and every product of monomials is looked up in
//! one [`MonomialProductTable`], so no kernel is specialised to a rank. What
//! these kernels add for the executor is the trie node:
//!
//! - **row links**: an edge contracts input row `link.input` of its child
//!   object with row `link.block` of its block (current or fused factor) into
//!   output row `link.output`, so helicity rows are gathered per edge;
//! - **cut rows**: every link applies the segment to the `cut` rows of the
//!   cut-line index (4 for vector and Dirac lines, 1 for scalars and ghosts).
//!   An object row of the executor is therefore `cut` consecutive rows of an
//!   [`super::poly::OpenLoopPolynomial`], in the same
//!   `[row][column][monomial][lane]` order;
//! - **lane blocks**: lanes are the innermost index as in `poly.rs`, but one
//!   complex coefficient over `L` lanes is stored as `L` real parts followed
//!   by `L` imaginary parts (a *lane vector*, [`lane_vector_len`]), so the
//!   complex multiply-add vectorises without shuffles. Gate G0 measured this
//!   form; `benches/loop_v2_kernels.rs` also times `poly::apply_segment` on
//!   `Complex` lanes for comparison.
//!
//! Three kernel forms compute the same node:
//!
//! - **fused** ([`fused_edge`]): `O'[h] += O[in] · X(J)[block]`, where the
//!   segment is already contracted with the block current row (vertex times
//!   outgoing propagator numerator); the executor runs it in the
//!   output-stationary order of a [`GatherSchedule`] ([`fused_edge_gathered`],
//!   bitwise the same values) wherever an output coefficient receives more
//!   than one term;
//! - **register-blocked fused** ([`fused_edge_blocked`]): the same product
//!   for a dense `X` with compile-time end dimensions, accumulating each
//!   output coefficient in registers;
//! - **split** ([`split_edge`] then [`split_vertex`]): first
//!   `T[h][b][nu] += O[in][b] · J[block][nu]` over all edges of a vertex
//!   group, then one application of the block-independent vertex
//!   `V[(b, nu)][b']` per output row. The vertex is a segment layout whose
//!   loop-in column is `b * current + nu` ([`Segment::vertex_column`]).
//!
//! Dense layouts ([`dense_layout`]) give the dense forms and sparse layouts
//! from the kernel catalogue the structured forms. All kernels accumulate into
//! their output; the carrier `T` is any [`FloatLike`] real (`f64`,
//! `DoubleFloat`, `Float`, or `Rational` for exact oracles).
//!
//! **Vector width** (WP4.6). The builds target baseline x86-64, so the
//! binary64 kernels ([`fused_edge`], [`split_edge`], [`split_vertex`]) are
//! also compiled for AVX-512 and AVX2 and run in the widest width the running
//! CPU reports ([`Simd::detect`]; never a build-host feature). The wider forms
//! perform the same operations per lane in the same order (no fused
//! multiply-add, no reassociation), so their values are bitwise the
//! baseline's; only the speed depends on the CPU. Double-double kernels run
//! the baseline width compiled with FMA where the CPU has it ([`Simd::Fma`]:
//! `DoubleFloat`'s own `mul_add` as the instruction instead of a call),
//! bitwise the baseline's too.

use super::poly::{MonomialProductTable, SegmentEntry, SegmentLayout};
use super::seeds::SeedSource;
use ninjars::fast::tensor_layout::{monomials, ncoeff};
use symbolica::domains::float::FloatLike;

/// Number of reals in one complex lane vector of `lanes` lanes.
pub const fn lane_vector_len(lanes: usize) -> usize {
    2 * lanes
}

/// The vector width the binary64 kernels run in (dressing, seed sums,
/// interference z sums, root closures): binary64 lanes take the widest the
/// running CPU reports, every other carrier the baseline (double-double with
/// the fused multiply-add instruction, [`Simd::Fma`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Simd {
    Baseline,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
    /// Double-double (`DoubleFloat`) on a CPU with FMA: the baseline kernels
    /// compiled with the `fma` feature. `DoubleFloat`'s two-product rounds
    /// with `f64::mul_add`, which the baseline build compiles to a call of
    /// the runtime-dispatched `fma` routine per product (about 40 % of the
    /// double-double dressing, perf on g g > z z); with the feature it is
    /// the instruction. Both round the exact `a * b + c` once and nothing
    /// else is contracted, so the values are bitwise the baseline's.
    #[cfg(target_arch = "x86_64")]
    Fma,
}

/// Caps the kernels' vector width ([`Simd::detect`]) at `baseline` or
/// `avx2`, so that an AVX-512 host also runs the code paths of an AVX2-only
/// or a baseline x86-64 host (the bitwise check of
/// `tests/unit/test_loop_v2_native_trees.py`); any other value, or none,
/// caps nothing. It never enables a feature the CPU lacks.
pub const KERNEL_SIMD_ENV: &str = "RUSTICOL_TEST_KERNEL_SIMD";

impl Simd {
    /// The width for carrier `T` (read once per process).
    #[inline]
    pub fn detect<T: 'static>() -> Self {
        #[cfg(target_arch = "x86_64")]
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>() {
            static WIDTH: std::sync::OnceLock<Simd> = std::sync::OnceLock::new();
            return *WIDTH.get_or_init(|| {
                let cap = std::env::var(KERNEL_SIMD_ENV).ok();
                Self::widest(cap.as_deref())
            });
        }
        #[cfg(target_arch = "x86_64")]
        if std::any::TypeId::of::<T>()
            == std::any::TypeId::of::<symbolica::domains::float::DoubleFloat>()
        {
            static FMA: std::sync::OnceLock<Simd> = std::sync::OnceLock::new();
            return *FMA.get_or_init(|| {
                let cap = std::env::var(KERNEL_SIMD_ENV).ok();
                Self::fused(cap.as_deref())
            });
        }
        Self::Baseline
    }

    /// The widest width the CPU reports within the cap `value`.
    #[cfg(target_arch = "x86_64")]
    fn widest(value: Option<&str>) -> Self {
        let cap = Self::cap(value);
        if cap == Self::Avx512 && std::arch::is_x86_feature_detected!("avx512f") {
            return Self::Avx512;
        }
        if cap != Self::Baseline && std::arch::is_x86_feature_detected!("avx2") {
            return Self::Avx2;
        }
        Self::Baseline
    }

    /// Double-double's width: [`Simd::Fma`] when the CPU reports FMA and the
    /// cap is not the baseline.
    #[cfg(target_arch = "x86_64")]
    fn fused(value: Option<&str>) -> Self {
        if Self::cap(value) != Self::Baseline
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return Self::Fma;
        }
        Self::Baseline
    }

    /// The widest width [`KERNEL_SIMD_ENV`]'s value allows.
    #[cfg(target_arch = "x86_64")]
    fn cap(value: Option<&str>) -> Self {
        match value {
            Some("baseline") => Self::Baseline,
            Some("avx2") => Self::Avx2,
            _ => Self::Avx512,
        }
    }
}

/// Defines `$name` as `$body` (an `#[inline(always)]` kernel generic over
/// the carrier `T: $bound` and optionally a const `L`) dispatched on
/// [`Simd::detect`]: the same body compiled for AVX-512, AVX2 and the
/// baseline (the dressing kernels here; the seed sums and the
/// interference z sums).
macro_rules! dispatched {
    (
        $(#[$meta:meta])*
        $vis:vis fn $name:ident<T: $bound:path $(, const $c:ident: usize)?>(
            $($arg:ident: $ty:ty),* $(,)?
        ) => $body:ident;
    ) => {
        $(#[$meta])*
        $vis fn $name<T: $bound + 'static $(, const $c: usize)?>($($arg: $ty),*) {
            #[cfg(target_arch = "x86_64")]
            {
                #[allow(clippy::too_many_arguments)]
                #[target_feature(enable = "avx512f")]
                fn avx512<T: $bound $(, const $c: usize)?>($($arg: $ty),*) {
                    $body::<T $(, $c)?>($($arg),*)
                }
                #[allow(clippy::too_many_arguments)]
                #[target_feature(enable = "avx2")]
                fn avx2<T: $bound $(, const $c: usize)?>($($arg: $ty),*) {
                    $body::<T $(, $c)?>($($arg),*)
                }
                #[allow(clippy::too_many_arguments)]
                #[target_feature(enable = "avx2,fma")]
                fn fma<T: $bound $(, const $c: usize)?>($($arg: $ty),*) {
                    $body::<T $(, $c)?>($($arg),*)
                }
                use $crate::loop_v2::kernels::Simd;
                match Simd::detect::<T>() {
                    // SAFETY: `Simd::detect` returns a width only when the
                    // running CPU reports its feature.
                    Simd::Avx512 => return unsafe { avx512::<T $(, $c)?>($($arg),*) },
                    Simd::Avx2 => return unsafe { avx2::<T $(, $c)?>($($arg),*) },
                    Simd::Fma => return unsafe { fma::<T $(, $c)?>($($arg),*) },
                    Simd::Baseline => {}
                }
            }
            $body::<T $(, $c)?>($($arg),*)
        }
    };
}
pub(crate) use dispatched;

/// [`dispatched!`] at most at the AVX2 width: the same body compiled for
/// AVX2 (taken on AVX2 and AVX-512 CPUs alike) and the baseline. For loops
/// whose regular outer stride LLVM's AVX-512 cost model vectorises with
/// gathers and scatters instead of the contiguous lanes (the dressed-row
/// closure, `closure::close_row`: about 7x slower than the baseline on Zen 4
/// in lit-dress's micro-benchmark, while AVX2 is 0.8-0.9x of it); the same
/// operations per lane in every width.
macro_rules! dispatched_avx2 {
    (
        $(#[$meta:meta])*
        $vis:vis fn $name:ident<T: $bound:path $(, const $c:ident: usize)?>(
            $($arg:ident: $ty:ty),* $(,)?
        ) => $body:ident;
    ) => {
        $(#[$meta])*
        $vis fn $name<T: $bound + 'static $(, const $c: usize)?>($($arg: $ty),*) {
            #[cfg(target_arch = "x86_64")]
            {
                #[allow(clippy::too_many_arguments)]
                #[target_feature(enable = "avx2")]
                fn avx2<T: $bound $(, const $c: usize)?>($($arg: $ty),*) {
                    $body::<T $(, $c)?>($($arg),*)
                }
                #[allow(clippy::too_many_arguments)]
                #[target_feature(enable = "avx2,fma")]
                fn fma<T: $bound $(, const $c: usize)?>($($arg: $ty),*) {
                    $body::<T $(, $c)?>($($arg),*)
                }
                use $crate::loop_v2::kernels::Simd;
                match Simd::detect::<T>() {
                    // SAFETY: `Simd::detect` returns AVX-512 or AVX2 only when
                    // the running CPU reports AVX2 (AVX-512 implies it), and
                    // FMA only when it reports FMA.
                    Simd::Avx512 | Simd::Avx2 => return unsafe { avx2::<T $(, $c)?>($($arg),*) },
                    Simd::Fma => return unsafe { fma::<T $(, $c)?>($($arg),*) },
                    Simd::Baseline => {}
                }
            }
            $body::<T $(, $c)?>($($arg),*)
        }
    };
}
pub(crate) use dispatched_avx2;

/// Every entry of a `loop_in x out` segment of degree `degree`, in
/// `[monomial][loop_in][out]` order: the layout [`fused_edge_blocked`] reads.
pub fn dense_layout(loop_in: usize, out: usize, degree: usize) -> SegmentLayout {
    let entries = monomials(degree)
        .into_iter()
        .flat_map(|exponents| {
            (0..loop_in).flat_map(move |loop_in| {
                (0..out).map(move |out| SegmentEntry {
                    loop_in,
                    out,
                    exponents,
                })
            })
        })
        .collect();
    SegmentLayout::new(loop_in, out, entries).expect("a dense layout is consistent")
}

/// Dimensions of one dressing step.
///
/// `cut` is the dimension of the cut line, `incoming` and `outgoing` those of
/// the open end before and after the segment, and `current` that of the
/// attached block current. Rows of the input object have
/// `cut * incoming * ncoeff(rank)` lane vectors, rows of the output
/// `cut * outgoing * ncoeff(output_rank)`; the graded layout lets the output
/// rank exceed `rank + degree`.
#[derive(Clone, Copy, Debug)]
pub struct Segment<'a> {
    cut: usize,
    incoming: usize,
    current: usize,
    outgoing: usize,
    products: &'a MonomialProductTable,
    output_rank: usize,
}

impl<'a> Segment<'a> {
    /// `products` is the table of `(input rank, segment degree)`.
    pub fn new(
        cut: usize,
        incoming: usize,
        current: usize,
        outgoing: usize,
        products: &'a MonomialProductTable,
        output_rank: usize,
    ) -> Self {
        assert!(
            output_rank >= products.output_rank(),
            "output rank {output_rank} below input rank {} plus segment degree {}",
            products.left_rank(),
            products.right_rank()
        );
        Self {
            cut,
            incoming,
            current,
            outgoing,
            products,
            output_rank,
        }
    }

    pub fn cut(&self) -> usize {
        self.cut
    }

    pub fn incoming(&self) -> usize {
        self.incoming
    }

    pub fn current(&self) -> usize {
        self.current
    }

    pub fn outgoing(&self) -> usize {
        self.outgoing
    }

    pub fn products(&self) -> &'a MonomialProductTable {
        self.products
    }

    pub fn rank(&self) -> usize {
        self.products.left_rank()
    }

    pub fn degree(&self) -> usize {
        self.products.right_rank()
    }

    pub fn output_rank(&self) -> usize {
        self.output_rank
    }

    /// Lane vectors per input row.
    pub fn input_row_len(&self) -> usize {
        self.cut * self.incoming * ncoeff(self.rank())
    }

    /// Lane vectors per output row.
    pub fn output_row_len(&self) -> usize {
        self.cut * self.outgoing * ncoeff(self.output_rank)
    }

    /// Lane vectors per row of the split-form accumulator `T[a][b][nu][m]`.
    pub fn accumulator_row_len(&self) -> usize {
        self.cut * self.incoming * self.current * ncoeff(self.rank())
    }

    /// Loop-in column of the split-form vertex for open end `incoming` and
    /// current component `current`.
    pub fn vertex_column(&self, incoming: usize, current: usize) -> usize {
        incoming * self.current + current
    }

    /// The dense fused factor `X[n][b][b']`.
    pub fn dense_fused_layout(&self) -> SegmentLayout {
        dense_layout(self.incoming, self.outgoing, self.degree())
    }

    /// The dense split-form vertex `V[n][(b, nu)][b']`.
    pub fn dense_vertex_layout(&self) -> SegmentLayout {
        dense_layout(self.incoming * self.current, self.outgoing, self.degree())
    }

    fn check_layout(&self, layout: &SegmentLayout, loop_in: usize) {
        assert!(
            layout.loop_in_dimension() == loop_in
                && layout.out_dimension() == self.outgoing
                && layout.degree() <= self.degree(),
            "a {}x{} layout of degree {} does not fit a {loop_in}x{} segment of degree {}",
            layout.loop_in_dimension(),
            layout.out_dimension(),
            layout.degree(),
            self.outgoing,
            self.degree()
        );
    }
}

/// One helicity contraction of an edge: output row `output` receives input
/// row `input` of the edge's child object times row `block` of its block
/// current (or of its fused factor).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowLink {
    pub output: u32,
    pub input: u32,
    pub block: u32,
}

/// `acc += x * y` on complex lane vectors.
#[inline(always)]
fn cmac<T: FloatLike, const L: usize>(acc: &mut [T], x: &[T], y: &[T]) {
    let (acc_re, acc_im) = acc[..2 * L].split_at_mut(L);
    let (x_re, x_im) = x[..2 * L].split_at(L);
    let (y_re, y_im) = y[..2 * L].split_at(L);
    for l in 0..L {
        acc_re[l] += x_re[l].clone() * &y_re[l] - x_im[l].clone() * &y_im[l];
        acc_im[l] += x_re[l].clone() * &y_im[l] + x_im[l].clone() * &y_re[l];
    }
}

/// `acc += x * y` on complex lane arrays held in registers (separate `re`/`im`
/// locals so LLVM promotes every accumulator to SIMD registers with zero spills).
#[inline(always)]
fn cmac_acc<T: FloatLike, const L: usize>(
    acc_re: &mut [T; L],
    acc_im: &mut [T; L],
    x: &[T],
    y_re: &[T],
    y_im: &[T],
) {
    let (x_re, x_im) = x[..2 * L].split_at(L);
    for l in 0..L {
        acc_re[l] += x_re[l].clone() * &y_re[l] - x_im[l].clone() * &y_im[l];
        acc_im[l] += x_re[l].clone() * &y_im[l] + x_im[l].clone() * &y_re[l];
    }
}

/// `acc += o * j` on complex lane arrays held in registers, the leaf
/// value `o` the left factor as in [`cmac`]`(acc, o, j)`: a double-double
/// product is not bitwise commutative, so every path of one product keeps
/// its operand order.
#[inline(always)]
fn cmac_acc_by<T: FloatLike, const L: usize>(
    acc_re: &mut [T; L],
    acc_im: &mut [T; L],
    o_re: &[T; L],
    o_im: &[T; L],
    j: &[T],
) {
    let (j_re, j_im) = j[..2 * L].split_at(L);
    for l in 0..L {
        acc_re[l] += o_re[l].clone() * &j_re[l] - o_im[l].clone() * &j_im[l];
        acc_im[l] += o_re[l].clone() * &j_im[l] + o_im[l].clone() * &j_re[l];
    }
}

/// Load a complex lane vector into `(re, im)` arrays.
#[inline(always)]
fn load_acc<T: FloatLike, const L: usize>(src: &[T], re: &mut [T; L], im: &mut [T; L]) {
    let (s_re, s_im) = src[..2 * L].split_at(L);
    for l in 0..L {
        re[l].clone_from(&s_re[l]);
        im[l].clone_from(&s_im[l]);
    }
}

/// Store `(re, im)` arrays into a complex lane vector.
#[inline(always)]
fn store_acc<T: FloatLike, const L: usize>(dst: &mut [T], re: &[T; L], im: &[T; L]) {
    let (d_re, d_im) = dst[..2 * L].split_at_mut(L);
    for l in 0..L {
        d_re[l].clone_from(&re[l]);
        d_im[l].clone_from(&im[l]);
    }
}

/// Clear `(re, im)` arrays to `zero`.
#[inline(always)]
fn zero_acc<T: FloatLike, const L: usize>(re: &mut [T; L], im: &mut [T; L], zero: &T) {
    for l in 0..L {
        re[l].clone_from(zero);
        im[l].clone_from(zero);
    }
}

/// Sets every value to zero, keeping each value's precision.
pub fn clear<T: FloatLike>(values: &mut [T]) {
    for value in values {
        *value = value.zero();
    }
}

/// `output[a][out][m*n] += input[a][loop_in][m] * x[entry]` for every cut
/// index `a` and layout entry, on one input row (`loop_in` columns) and one
/// output row; `x` holds one lane vector per entry.
#[inline(always)]
fn apply_row<T: FloatLike, const L: usize>(
    segment: &Segment<'_>,
    layout: &SegmentLayout,
    loop_in: usize,
    input: &[T],
    x: &[T],
    output: &mut [T],
) {
    let v = lane_vector_len(L);
    let m_in = ncoeff(segment.rank());
    let m_out = ncoeff(segment.output_rank);
    let products = segment.products;
    for a in 0..segment.cut {
        for ((entry, &n), y) in layout
            .entries()
            .iter()
            .zip(layout.monomials())
            .zip(x.chunks_exact(v))
        {
            let src = &input[(a * loop_in + entry.loop_in) * m_in * v..][..m_in * v];
            let dst = &mut output[(a * segment.outgoing + entry.out) * m_out * v..][..m_out * v];
            for (m, o) in src.chunks_exact(v).enumerate() {
                cmac::<T, L>(&mut dst[products.target(m, n) * v..], o, y);
            }
        }
    }
}

dispatched! {
    /// Fused segment for one edge:
    /// `output[h][a][b'][m*n] += input[in][a][b][m] * factor[block][entry(n, b, b')]`
    /// for every link `(h, in, block)`. Each factor row holds one lane vector
    /// per entry of `layout` (`incoming x outgoing`).
    pub fn fused_edge<T: FloatLike, const L: usize>(
        segment: &Segment<'_>,
        layout: &SegmentLayout,
        input: &[T],
        factor: &[T],
        links: &[RowLink],
        output: &mut [T],
    ) => fused_edge_body;
}

#[inline(always)]
fn fused_edge_body<T: FloatLike, const L: usize>(
    segment: &Segment<'_>,
    layout: &SegmentLayout,
    input: &[T],
    factor: &[T],
    links: &[RowLink],
    output: &mut [T],
) {
    segment.check_layout(layout, segment.incoming);
    let v = lane_vector_len(L);
    let input_row = segment.input_row_len() * v;
    let output_row = segment.output_row_len() * v;
    let factor_row = layout.entries().len() * v;
    debug_assert_eq!(input.len() % input_row, 0, "input is not whole rows");
    debug_assert_eq!(factor.len() % factor_row, 0, "factor is not whole rows");
    debug_assert_eq!(output.len() % output_row, 0, "output is not whole rows");
    for link in links {
        apply_row::<T, L>(
            segment,
            layout,
            segment.incoming,
            &input[link.input as usize * input_row..][..input_row],
            &factor[link.block as usize * factor_row..][..factor_row],
            &mut output[link.output as usize * output_row..][..output_row],
        );
    }
}

/// The output-stationary order of a fused segment (lit-perf): per output
/// coefficient `(out, t)` of one cut index, the terms
/// `input[loop_in][m] · factor[entry]` with `products.target(m, n) = t`, in
/// layout entry order. [`fused_edge_gathered`] adds them to the output
/// coefficient in a register accumulator and stores it once, where
/// [`fused_edge`] reads and writes the output coefficient once per term.
/// Each output coefficient receives the same products in the same order (an
/// entry reaches a coefficient through at most one input monomial), so both
/// forms give bitwise the same values in every carrier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GatherSchedule {
    /// Open-end columns of the input and the output (the layout's).
    loop_in: usize,
    out: usize,
    /// Input coefficients per column (`ncoeff(rank)`).
    sources: usize,
    /// Output coefficients per column (`ncoeff(rank + degree)`).
    targets: usize,
    /// Factor entries per factor row.
    entries: usize,
    /// Per output coefficient `out * targets + t`, the end (exclusive) of its
    /// terms in `terms`; its start is the previous end.
    ends: Vec<u32>,
    /// `(input lane vector within one cut index, factor entry)` per term.
    terms: Vec<[u32; 2]>,
}

impl GatherSchedule {
    /// The schedule of `layout` (`loop_in x out`) on input rank
    /// `products.left_rank()`, or `None` where no output coefficient receives
    /// two terms: [`fused_edge`] then performs the same loads and stores.
    /// Panics where an index exceeds `u32` (as [`RowLink`]'s rows).
    pub fn new(layout: &SegmentLayout, products: &MonomialProductTable) -> Option<Self> {
        assert!(
            layout.degree() <= products.right_rank(),
            "a layout of degree {} on a products table of degree {}",
            layout.degree(),
            products.right_rank()
        );
        let m_in = ncoeff(products.left_rank());
        let targets = ncoeff(products.output_rank());
        let index = |value: usize| u32::try_from(value).expect("a gather index exceeds u32");
        let mut counts = vec![0usize; layout.out_dimension() * targets];
        for (entry, &n) in layout.entries().iter().zip(layout.monomials()) {
            for m in 0..m_in {
                counts[entry.out * targets + products.target(m, n)] += 1;
            }
        }
        if counts.iter().all(|&count| count <= 1) {
            return None;
        }
        let mut ends = Vec::with_capacity(counts.len());
        let mut next = Vec::with_capacity(counts.len());
        let mut total = 0;
        for &count in &counts {
            next.push(total);
            total += count;
            ends.push(index(total));
        }
        let mut terms = vec![[0u32; 2]; total];
        for (e, (entry, &n)) in layout.entries().iter().zip(layout.monomials()).enumerate() {
            for m in 0..m_in {
                let slot = &mut next[entry.out * targets + products.target(m, n)];
                terms[*slot] = [index(entry.loop_in * m_in + m), index(e)];
                *slot += 1;
            }
        }
        Some(Self {
            loop_in: layout.loop_in_dimension(),
            out: layout.out_dimension(),
            sources: m_in,
            targets,
            entries: layout.entries().len(),
            ends,
            terms,
        })
    }
}

dispatched! {
    /// [`fused_edge`] in the output-stationary order of `schedule` (the
    /// schedule of the segment's layout and products table): bitwise the same
    /// values.
    pub fn fused_edge_gathered<T: FloatLike, const L: usize>(
        segment: &Segment<'_>,
        schedule: &GatherSchedule,
        input: &[T],
        factor: &[T],
        links: &[RowLink],
        output: &mut [T],
    ) => fused_edge_gathered_body;
}

#[inline(always)]
fn fused_edge_gathered_body<T: FloatLike, const L: usize>(
    segment: &Segment<'_>,
    schedule: &GatherSchedule,
    input: &[T],
    factor: &[T],
    links: &[RowLink],
    output: &mut [T],
) {
    let m_in = ncoeff(segment.rank());
    let m_out = ncoeff(segment.output_rank);
    assert!(
        schedule.loop_in == segment.incoming
            && schedule.out == segment.outgoing
            && schedule.sources == m_in
            && schedule.targets <= m_out,
        "a gather schedule does not fit its segment"
    );
    let Some(zero) = input.first().map(FloatLike::zero) else {
        return;
    };
    let v = lane_vector_len(L);
    let input_row = segment.input_row_len() * v;
    let output_row = segment.output_row_len() * v;
    let factor_row = schedule.entries * v;
    let cut_in = segment.incoming * m_in * v;
    let cut_out = segment.outgoing * m_out * v;
    debug_assert_eq!(input.len() % input_row, 0, "input is not whole rows");
    debug_assert_eq!(factor.len() % factor_row, 0, "factor is not whole rows");
    debug_assert_eq!(output.len() % output_row, 0, "output is not whole rows");
    if segment.cut == 4 && L < 4 {
        let mut a0_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a0_im: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a1_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a1_im: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a2_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a2_im: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a3_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a3_im: [T; L] = std::array::from_fn(|_| zero.clone());
        for link in links {
            let source = &input[link.input as usize * input_row..][..input_row];
            let (s0, rest) = source.split_at(cut_in);
            let (s1, rest) = rest.split_at(cut_in);
            let (s2, s3) = rest.split_at(cut_in);
            let x = &factor[link.block as usize * factor_row..][..factor_row];
            let target = &mut output[link.output as usize * output_row..][..output_row];
            let (t0, rest) = target.split_at_mut(cut_out);
            let (t1, rest) = rest.split_at_mut(cut_out);
            let (t2, t3) = rest.split_at_mut(cut_out);
            let mut start = 0;
            for (col, ends) in schedule.ends.chunks_exact(schedule.targets).enumerate() {
                for (t, &end) in ends.iter().enumerate() {
                    let end = end as usize;
                    if end == start {
                        continue;
                    }
                    let d_off = (col * m_out + t) * v;
                    load_acc::<T, L>(&t0[d_off..], &mut a0_re, &mut a0_im);
                    load_acc::<T, L>(&t1[d_off..], &mut a1_re, &mut a1_im);
                    load_acc::<T, L>(&t2[d_off..], &mut a2_re, &mut a2_im);
                    load_acc::<T, L>(&t3[d_off..], &mut a3_re, &mut a3_im);
                    for &[s, e] in &schedule.terms[start..end] {
                        let (y_re, y_im) = x[e as usize * v..][..v].split_at(L);
                        let s_off = s as usize * v;
                        cmac_acc::<T, L>(&mut a0_re, &mut a0_im, &s0[s_off..], y_re, y_im);
                        cmac_acc::<T, L>(&mut a1_re, &mut a1_im, &s1[s_off..], y_re, y_im);
                        cmac_acc::<T, L>(&mut a2_re, &mut a2_im, &s2[s_off..], y_re, y_im);
                        cmac_acc::<T, L>(&mut a3_re, &mut a3_im, &s3[s_off..], y_re, y_im);
                    }
                    store_acc::<T, L>(&mut t0[d_off..], &a0_re, &a0_im);
                    store_acc::<T, L>(&mut t1[d_off..], &a1_re, &a1_im);
                    store_acc::<T, L>(&mut t2[d_off..], &a2_re, &a2_im);
                    store_acc::<T, L>(&mut t3[d_off..], &a3_re, &a3_im);
                    start = end;
                }
            }
        }
        return;
    }
    if segment.cut == 4 {
        let mut a0_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a0_im: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a1_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a1_im: [T; L] = std::array::from_fn(|_| zero.clone());
        for link in links {
            let source = &input[link.input as usize * input_row..][..input_row];
            let x = &factor[link.block as usize * factor_row..][..factor_row];
            let target = &mut output[link.output as usize * output_row..][..output_row];
            for pair in 0..2 {
                let s_pair = &source[pair * 2 * cut_in..(pair + 1) * 2 * cut_in];
                let (s0, s1) = s_pair.split_at(cut_in);
                let t_pair = &mut target[pair * 2 * cut_out..(pair + 1) * 2 * cut_out];
                let (t0, t1) = t_pair.split_at_mut(cut_out);
                let mut start = 0;
                for (col, ends) in schedule.ends.chunks_exact(schedule.targets).enumerate() {
                    for (t, &end) in ends.iter().enumerate() {
                        let end = end as usize;
                        if end == start {
                            continue;
                        }
                        let d_off = (col * m_out + t) * v;
                        load_acc::<T, L>(&t0[d_off..], &mut a0_re, &mut a0_im);
                        load_acc::<T, L>(&t1[d_off..], &mut a1_re, &mut a1_im);
                        for &[s, e] in &schedule.terms[start..end] {
                            let (y_re, y_im) = x[e as usize * v..][..v].split_at(L);
                            let s_off = s as usize * v;
                            cmac_acc::<T, L>(&mut a0_re, &mut a0_im, &s0[s_off..], y_re, y_im);
                            cmac_acc::<T, L>(&mut a1_re, &mut a1_im, &s1[s_off..], y_re, y_im);
                        }
                        store_acc::<T, L>(&mut t0[d_off..], &a0_re, &a0_im);
                        store_acc::<T, L>(&mut t1[d_off..], &a1_re, &a1_im);
                        start = end;
                    }
                }
            }
        }
        return;
    }
    let mut acc_re: [T; L] = std::array::from_fn(|_| zero.clone());
    let mut acc_im: [T; L] = std::array::from_fn(|_| zero.clone());
    for link in links {
        let source = &input[link.input as usize * input_row..][..input_row];
        let x = &factor[link.block as usize * factor_row..][..factor_row];
        let target = &mut output[link.output as usize * output_row..][..output_row];
        for a in 0..segment.cut {
            let src = &source[a * cut_in..][..cut_in];
            let dst = &mut target[a * cut_out..][..cut_out];
            let mut start = 0;
            for (column, ends) in dst
                .chunks_exact_mut(m_out * v)
                .zip(schedule.ends.chunks_exact(schedule.targets))
            {
                for (d, &end) in column.chunks_exact_mut(v).zip(ends) {
                    let end = end as usize;
                    if end == start {
                        continue;
                    }
                    let (d_re, d_im) = d.split_at_mut(L);
                    for l in 0..L {
                        acc_re[l].clone_from(&d_re[l]);
                        acc_im[l].clone_from(&d_im[l]);
                    }
                    for &[s, e] in &schedule.terms[start..end] {
                        let (o_re, o_im) = src[s as usize * v..][..v].split_at(L);
                        let (y_re, y_im) = x[e as usize * v..][..v].split_at(L);
                        for l in 0..L {
                            acc_re[l] += o_re[l].clone() * &y_re[l] - o_im[l].clone() * &y_im[l];
                            acc_im[l] += o_re[l].clone() * &y_im[l] + o_im[l].clone() * &y_re[l];
                        }
                    }
                    for l in 0..L {
                        d_re[l].clone_from(&acc_re[l]);
                        d_im[l].clone_from(&acc_im[l]);
                    }
                    start = end;
                }
            }
        }
    }
}

/// The diagonal of a trace step's fused segment (lit-dress lever A): a
/// trace step's output row is read only by its trace
/// `τ[t] = Σ_α O'[α][α][t]` (`closure.rs`), so the step needs, per cut
/// index α, only the output coefficients of the open end β' = α. Per
/// diagonal block `k` (output block `k · d_out + k` of a row, in the
/// segment's `[cut][out]` order: cut index `k` and open end `k` for an
/// open-loop input, open end `k · d_out + k` of the one cut index for a
/// seeded input) and output coefficient `t`, the terms
/// `input[s] · factor[e]` that reach it, in layout entry order: the terms
/// and the order of [`GatherSchedule`] and of [`fused_edge`] on those
/// coefficients. `s` indexes the lane vectors of a whole input row (the cut
/// index folded in), `e` the factor entries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiagonalSchedule {
    /// Diagonal blocks (`d_alpha`).
    blocks: usize,
    /// Output coefficients per block (`ncoeff(rank + degree)`).
    targets: usize,
    /// Per `k * targets + t`, the end (exclusive) of its terms in `terms`;
    /// its start is the previous end.
    ends: Vec<u32>,
    /// `(input lane vector within one input row, factor entry)` per term.
    terms: Vec<[u32; 2]>,
}

impl DiagonalSchedule {
    /// The diagonal of a segment of `cut` cut indices and `incoming` open-end
    /// columns in, laid out by `layout` (`incoming x out`), on input rank
    /// `products.left_rank()`, whose output rows hold `d_alpha x d_out`
    /// blocks; `None` where those blocks are not the segment's
    /// `cut x out` (no square diagonal). Panics where an index exceeds `u32`.
    pub fn new(
        layout: &SegmentLayout,
        products: &MonomialProductTable,
        cut: usize,
        incoming: usize,
        d_alpha: usize,
        d_out: usize,
    ) -> Option<Self> {
        let outgoing = layout.out_dimension();
        if layout.loop_in_dimension() != incoming
            || d_alpha * d_out != cut * outgoing
            || layout.degree() > products.right_rank()
        {
            return None;
        }
        let m_in = ncoeff(products.left_rank());
        let targets = ncoeff(products.output_rank());
        let index = |value: usize| u32::try_from(value).expect("a diagonal index exceeds u32");
        let mut lists: Vec<Vec<[u32; 2]>> = vec![Vec::new(); d_alpha * targets];
        for k in 0..d_alpha {
            let flat = k * d_out + k;
            let (c, o) = (flat / outgoing, flat % outgoing);
            for (e, (entry, &n)) in layout.entries().iter().zip(layout.monomials()).enumerate() {
                if entry.out != o {
                    continue;
                }
                for m in 0..m_in {
                    let s = (c * incoming + entry.loop_in) * m_in + m;
                    lists[k * targets + products.target(m, n)].push([index(s), index(e)]);
                }
            }
        }
        let mut ends = Vec::with_capacity(lists.len());
        let mut terms = Vec::new();
        for list in lists {
            terms.extend(list);
            ends.push(index(terms.len()));
        }
        Some(Self {
            blocks: d_alpha,
            targets,
            ends,
            terms,
        })
    }

    /// Diagonal blocks (the trace's cut indices).
    pub fn blocks(&self) -> usize {
        self.blocks
    }

    /// Products this schedule performs per input row (one per term).
    pub fn work(&self) -> usize {
        self.terms.len()
    }
}

/// One contribution to a trace row ([`trace_row`]): an input row of an
/// edge's source, the factor row of the link's block and the edge's
/// [`DiagonalSchedule`].
#[derive(Clone, Copy, Debug)]
pub struct TraceTerm<'a, T> {
    pub input: &'a [T],
    pub factor: &'a [T],
    pub schedule: &'a DiagonalSchedule,
}

dispatched! {
    /// The trace of one output row of a fused trace step (lit-dress lever
    /// A): `trace[t] = Σ_α O'[α][α][t]` (α in order, into `trace` cleared to
    /// zero), where each diagonal coefficient `O'[α][α][t]` is accumulated
    /// from zero over the row's `contributions` in order (the step's edges in
    /// order, each edge's links in order), each in its schedule's term order.
    /// These are the operations [`fused_edge`] (or [`fused_edge_gathered`])
    /// into a zeroed output and its row trace perform on the diagonal, so the
    /// trace is bitwise theirs in every carrier; the off-diagonal blocks the
    /// trace never reads are not formed. A coefficient no term reaches stays
    /// out of the sum (the full form adds its exact zero, which changes no
    /// value: an accumulator started at `+0` never holds `-0`). `trace`
    /// holds `targets` lane vectors (`ncoeff` of the step's output rank),
    /// at least every schedule's.
    pub fn trace_row<T: FloatLike, const L: usize>(
        contributions: &[TraceTerm<'_, T>],
        trace: &mut [T],
    ) => trace_row_body;
}

#[inline(always)]
fn trace_row_body<T: FloatLike, const L: usize>(
    contributions: &[TraceTerm<'_, T>],
    trace: &mut [T],
) {
    clear(trace);
    let Some(first) = contributions.first() else {
        return;
    };
    let v = lane_vector_len(L);
    let targets = trace.len() / v;
    let blocks = first.schedule.blocks;
    assert!(
        contributions
            .iter()
            .all(|c| c.schedule.blocks == blocks && c.schedule.targets <= targets),
        "trace contributions of different shapes"
    );
    let Some(zero) = trace.first().map(FloatLike::zero) else {
        return;
    };
    let mut acc_re: [T; L] = std::array::from_fn(|_| zero.clone());
    let mut acc_im: [T; L] = std::array::from_fn(|_| zero.clone());
    for k in 0..blocks {
        for (t, d) in trace.chunks_exact_mut(v).enumerate() {
            let mut reached = false;
            for c in contributions {
                let schedule = c.schedule;
                if t >= schedule.targets {
                    continue;
                }
                let slot = k * schedule.targets + t;
                let start = if slot == 0 {
                    0
                } else {
                    schedule.ends[slot - 1] as usize
                };
                let end = schedule.ends[slot] as usize;
                if start == end {
                    continue;
                }
                if !reached {
                    for l in 0..L {
                        acc_re[l].clone_from(&zero);
                        acc_im[l].clone_from(&zero);
                    }
                    reached = true;
                }
                for &[s, e] in &schedule.terms[start..end] {
                    let (o_re, o_im) = c.input[s as usize * v..][..v].split_at(L);
                    let (y_re, y_im) = c.factor[e as usize * v..][..v].split_at(L);
                    for l in 0..L {
                        acc_re[l] += o_re[l].clone() * &y_re[l] - o_im[l].clone() * &y_im[l];
                        acc_im[l] += o_re[l].clone() * &y_im[l] + o_im[l].clone() * &y_re[l];
                    }
                }
            }
            if reached {
                let (d_re, d_im) = d.split_at_mut(L);
                for l in 0..L {
                    d_re[l] += &acc_re[l];
                    d_im[l] += &acc_im[l];
                }
            }
        }
    }
}

/// Register-blocked fused segment for a dense factor with `B` incoming and
/// `BP` outgoing components, stored as `factor[block][n][b][b']` (the order
/// of [`dense_layout`]). Per input coefficient the `B` components are loaded
/// once and the `BP` products of every factor monomial are summed in
/// registers before they are written. `segment.incoming()` and
/// `segment.outgoing()` must equal `B` and `BP`.
pub fn fused_edge_blocked<T: FloatLike, const L: usize, const B: usize, const BP: usize>(
    segment: &Segment<'_>,
    input: &[T],
    factor: &[T],
    links: &[RowLink],
    output: &mut [T],
) {
    assert!(
        segment.incoming == B && segment.outgoing == BP,
        "blocked kernel instantiated for {B}x{BP}, segment is {}x{}",
        segment.incoming,
        segment.outgoing
    );
    let Some(zero) = input.first().map(FloatLike::zero) else {
        return;
    };
    let v = lane_vector_len(L);
    let m_in = ncoeff(segment.rank());
    let m_out = ncoeff(segment.output_rank);
    let n_factor = ncoeff(segment.degree());
    let factor_row = n_factor * B * BP * v;
    debug_assert_eq!(input.len() % (segment.input_row_len() * v), 0);
    debug_assert_eq!(factor.len() % factor_row, 0, "factor is not whole rows");
    debug_assert_eq!(output.len() % (segment.output_row_len() * v), 0);
    let products = segment.products;
    let lanes = || std::array::from_fn::<T, L, _>(|_| zero.clone());
    let mut o_re: [[T; L]; B] = std::array::from_fn(|_| lanes());
    let mut o_im: [[T; L]; B] = std::array::from_fn(|_| lanes());
    let mut acc_re: [[T; L]; BP] = std::array::from_fn(|_| lanes());
    let mut acc_im: [[T; L]; BP] = std::array::from_fn(|_| lanes());
    for link in links {
        let x_row = &factor[link.block as usize * factor_row..][..factor_row];
        for a in 0..segment.cut {
            let src_base = (link.input as usize * segment.cut + a) * B * m_in;
            let dst_base = (link.output as usize * segment.cut + a) * BP * m_out;
            for m in 0..m_in {
                for b in 0..B {
                    let o = &input[(src_base + b * m_in + m) * v..][..v];
                    o_re[b].clone_from_slice(&o[..L]);
                    o_im[b].clone_from_slice(&o[L..]);
                }
                for n in 0..n_factor {
                    for bp in 0..BP {
                        for l in 0..L {
                            acc_re[bp][l] = zero.clone();
                            acc_im[bp][l] = zero.clone();
                        }
                    }
                    for b in 0..B {
                        for bp in 0..BP {
                            let x = &x_row[((n * B + b) * BP + bp) * v..][..v];
                            let (x_re, x_im) = x.split_at(L);
                            for l in 0..L {
                                acc_re[bp][l] +=
                                    o_re[b][l].clone() * &x_re[l] - o_im[b][l].clone() * &x_im[l];
                                acc_im[bp][l] +=
                                    o_re[b][l].clone() * &x_im[l] + o_im[b][l].clone() * &x_re[l];
                            }
                        }
                    }
                    let t = products.target(m, n);
                    for bp in 0..BP {
                        let dst = &mut output[(dst_base + bp * m_out + t) * v..][..v];
                        let (d_re, d_im) = dst.split_at_mut(L);
                        for l in 0..L {
                            d_re[l] += &acc_re[bp][l];
                            d_im[l] += &acc_im[bp][l];
                        }
                    }
                }
            }
        }
    }
}

dispatched! {
    /// First half of the split form for one edge:
    /// `accumulator[h][a][b][nu][m] += input[in][a][b][m] * current[block][nu]`.
    /// The accumulator rows are those of the node's output rows; it is shared
    /// by all edges of one vertex group and cleared by the caller.
    pub fn split_edge<T: FloatLike, const L: usize>(
        segment: &Segment<'_>,
        input: &[T],
        current: &[T],
        links: &[RowLink],
        accumulator: &mut [T],
    ) => split_edge_body;
}

#[inline(always)]
fn split_edge_body<T: FloatLike, const L: usize>(
    segment: &Segment<'_>,
    input: &[T],
    current: &[T],
    links: &[RowLink],
    accumulator: &mut [T],
) {
    let v = lane_vector_len(L);
    let m_in = ncoeff(segment.rank());
    let current_row = segment.current * v;
    debug_assert_eq!(input.len() % (segment.input_row_len() * v), 0);
    debug_assert_eq!(current.len() % current_row, 0, "current is not whole rows");
    debug_assert_eq!(accumulator.len() % (segment.accumulator_row_len() * v), 0);
    for link in links {
        let j_row = &current[link.block as usize * current_row..][..current_row];
        for ab in 0..segment.cut * segment.incoming {
            let src = &input
                [(link.input as usize * segment.cut * segment.incoming + ab) * m_in * v..]
                [..m_in * v];
            let dst_base =
                (link.output as usize * segment.cut * segment.incoming + ab) * segment.current;
            for (nu, j) in j_row.chunks_exact(v).enumerate() {
                let dst = &mut accumulator[(dst_base + nu) * m_in * v..][..m_in * v];
                for (d, o) in dst.chunks_exact_mut(v).zip(src.chunks_exact(v)) {
                    cmac::<T, L>(d, o, j);
                }
            }
        }
    }
}

dispatched! {
    /// Second half of the split form: for the first `rows` output rows,
    /// `output[h][a][b'][m*n] += accumulator[h][a][(b, nu)][m] * vertex[entry(n, (b, nu), b')]`.
    /// `layout` is `(incoming * current) x outgoing` with loop-in columns from
    /// [`Segment::vertex_column`]; `vertex` holds one lane vector per entry.
    pub fn split_vertex<T: FloatLike, const L: usize>(
        segment: &Segment<'_>,
        layout: &SegmentLayout,
        vertex: &[T],
        rows: usize,
        accumulator: &[T],
        output: &mut [T],
    ) => split_vertex_body;
}

#[inline(always)]
fn split_vertex_body<T: FloatLike, const L: usize>(
    segment: &Segment<'_>,
    layout: &SegmentLayout,
    vertex: &[T],
    rows: usize,
    accumulator: &[T],
    output: &mut [T],
) {
    let loop_in = segment.incoming * segment.current;
    segment.check_layout(layout, loop_in);
    let v = lane_vector_len(L);
    let accumulator_row = segment.accumulator_row_len() * v;
    let output_row = segment.output_row_len() * v;
    assert_eq!(
        vertex.len(),
        layout.entries().len() * v,
        "vertex tensor does not match its layout"
    );
    debug_assert_eq!(accumulator.len() % accumulator_row, 0);
    debug_assert_eq!(output.len() % output_row, 0, "output is not whole rows");
    debug_assert!(accumulator.len() >= rows * accumulator_row && output.len() >= rows * output_row);
    for (source, target) in accumulator
        .chunks_exact(accumulator_row)
        .zip(output.chunks_exact_mut(output_row))
        .take(rows)
    {
        apply_row::<T, L>(segment, layout, loop_in, source, vertex, target);
    }
}

/// Apply one [`GatherSchedule`] to a single row (`source -> target`), blocking
/// across all four cut indices when `cut == 4` so each `x[e]` entry is loaded
/// once per 4 cuts. When `overwrite` is true, every element of `target` is
/// written from zero without reading prior contents.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn apply_row_gathered_inner<T: FloatLike, const L: usize>(
    cut: usize,
    cut_in: usize,
    outgoing: usize,
    m_out: usize,
    schedule: &GatherSchedule,
    source: &[T],
    x: &[T],
    target: &mut [T],
    overwrite: bool,
    zero: &T,
) {
    let v = lane_vector_len(L);
    let cut_out = outgoing * m_out * v;
    if cut == 4 && L < 4 {
        let mut a0_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a0_im: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a1_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a1_im: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a2_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a2_im: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a3_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a3_im: [T; L] = std::array::from_fn(|_| zero.clone());
        let (s0, rest) = source.split_at(cut_in);
        let (s1, rest) = rest.split_at(cut_in);
        let (s2, s3) = rest.split_at(cut_in);
        let (t0, rest) = target.split_at_mut(cut_out);
        let (t1, rest) = rest.split_at_mut(cut_out);
        let (t2, t3) = rest.split_at_mut(cut_out);
        let mut start = 0;
        for (col, ends) in schedule.ends.chunks_exact(schedule.targets).enumerate() {
            for (t, &end) in ends.iter().enumerate() {
                let end = end as usize;
                let d_off = (col * m_out + t) * v;
                if end == start {
                    if overwrite {
                        for dst in [
                            &mut t0[d_off..d_off + v],
                            &mut t1[d_off..d_off + v],
                            &mut t2[d_off..d_off + v],
                            &mut t3[d_off..d_off + v],
                        ] {
                            for val in dst.iter_mut() {
                                val.clone_from(zero);
                            }
                        }
                    }
                    continue;
                }
                if overwrite {
                    zero_acc::<T, L>(&mut a0_re, &mut a0_im, zero);
                    zero_acc::<T, L>(&mut a1_re, &mut a1_im, zero);
                    zero_acc::<T, L>(&mut a2_re, &mut a2_im, zero);
                    zero_acc::<T, L>(&mut a3_re, &mut a3_im, zero);
                } else {
                    load_acc::<T, L>(&t0[d_off..], &mut a0_re, &mut a0_im);
                    load_acc::<T, L>(&t1[d_off..], &mut a1_re, &mut a1_im);
                    load_acc::<T, L>(&t2[d_off..], &mut a2_re, &mut a2_im);
                    load_acc::<T, L>(&t3[d_off..], &mut a3_re, &mut a3_im);
                }
                for &[s, e] in &schedule.terms[start..end] {
                    let (y_re, y_im) = x[e as usize * v..][..v].split_at(L);
                    let s_off = s as usize * v;
                    cmac_acc::<T, L>(&mut a0_re, &mut a0_im, &s0[s_off..], y_re, y_im);
                    cmac_acc::<T, L>(&mut a1_re, &mut a1_im, &s1[s_off..], y_re, y_im);
                    cmac_acc::<T, L>(&mut a2_re, &mut a2_im, &s2[s_off..], y_re, y_im);
                    cmac_acc::<T, L>(&mut a3_re, &mut a3_im, &s3[s_off..], y_re, y_im);
                }
                store_acc::<T, L>(&mut t0[d_off..], &a0_re, &a0_im);
                store_acc::<T, L>(&mut t1[d_off..], &a1_re, &a1_im);
                store_acc::<T, L>(&mut t2[d_off..], &a2_re, &a2_im);
                store_acc::<T, L>(&mut t3[d_off..], &a3_re, &a3_im);
                start = end;
            }
            if overwrite && schedule.targets < m_out {
                let tail_start = (col * m_out + schedule.targets) * v;
                let tail_end = (col + 1) * m_out * v;
                for dst in [
                    &mut t0[tail_start..tail_end],
                    &mut t1[tail_start..tail_end],
                    &mut t2[tail_start..tail_end],
                    &mut t3[tail_start..tail_end],
                ] {
                    for val in dst.iter_mut() {
                        val.clone_from(zero);
                    }
                }
            }
        }
        return;
    }
    if cut == 4 {
        let mut a0_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a0_im: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a1_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a1_im: [T; L] = std::array::from_fn(|_| zero.clone());
        for pair in 0..2 {
            let s_pair = &source[pair * 2 * cut_in..(pair + 1) * 2 * cut_in];
            let (s0, s1) = s_pair.split_at(cut_in);
            let t_pair = &mut target[pair * 2 * cut_out..(pair + 1) * 2 * cut_out];
            let (t0, t1) = t_pair.split_at_mut(cut_out);
            let mut start = 0;
            for (col, ends) in schedule.ends.chunks_exact(schedule.targets).enumerate() {
                for (t, &end) in ends.iter().enumerate() {
                    let end = end as usize;
                    let d_off = (col * m_out + t) * v;
                    if end == start {
                        if overwrite {
                            for val in &mut t0[d_off..d_off + v] {
                                val.clone_from(zero);
                            }
                            for val in &mut t1[d_off..d_off + v] {
                                val.clone_from(zero);
                            }
                        }
                        continue;
                    }
                    if overwrite {
                        zero_acc::<T, L>(&mut a0_re, &mut a0_im, zero);
                        zero_acc::<T, L>(&mut a1_re, &mut a1_im, zero);
                    } else {
                        load_acc::<T, L>(&t0[d_off..], &mut a0_re, &mut a0_im);
                        load_acc::<T, L>(&t1[d_off..], &mut a1_re, &mut a1_im);
                    }
                    for &[s, e] in &schedule.terms[start..end] {
                        let (y_re, y_im) = x[e as usize * v..][..v].split_at(L);
                        let s_off = s as usize * v;
                        cmac_acc::<T, L>(&mut a0_re, &mut a0_im, &s0[s_off..], y_re, y_im);
                        cmac_acc::<T, L>(&mut a1_re, &mut a1_im, &s1[s_off..], y_re, y_im);
                    }
                    store_acc::<T, L>(&mut t0[d_off..], &a0_re, &a0_im);
                    store_acc::<T, L>(&mut t1[d_off..], &a1_re, &a1_im);
                    start = end;
                }
                if overwrite && schedule.targets < m_out {
                    let tail_start = (col * m_out + schedule.targets) * v;
                    let tail_end = (col + 1) * m_out * v;
                    for val in &mut t0[tail_start..tail_end] {
                        val.clone_from(zero);
                    }
                    for val in &mut t1[tail_start..tail_end] {
                        val.clone_from(zero);
                    }
                }
            }
        }
        return;
    }
    let mut acc_re: [T; L] = std::array::from_fn(|_| zero.clone());
    let mut acc_im: [T; L] = std::array::from_fn(|_| zero.clone());
    for a in 0..cut {
        let src = &source[a * cut_in..][..cut_in];
        let dst = &mut target[a * cut_out..][..cut_out];
        let mut start = 0;
        for (column, ends) in dst
            .chunks_exact_mut(m_out * v)
            .zip(schedule.ends.chunks_exact(schedule.targets))
        {
            for (d, &end) in column.chunks_exact_mut(v).zip(ends) {
                let end = end as usize;
                if end == start {
                    if overwrite {
                        for val in d.iter_mut() {
                            val.clone_from(zero);
                        }
                    }
                    continue;
                }
                let (d_re, d_im) = d.split_at_mut(L);
                if overwrite {
                    for l in 0..L {
                        acc_re[l].clone_from(zero);
                        acc_im[l].clone_from(zero);
                    }
                } else {
                    for l in 0..L {
                        acc_re[l].clone_from(&d_re[l]);
                        acc_im[l].clone_from(&d_im[l]);
                    }
                }
                for &[s, e] in &schedule.terms[start..end] {
                    let (o_re, o_im) = src[s as usize * v..][..v].split_at(L);
                    let (y_re, y_im) = x[e as usize * v..][..v].split_at(L);
                    for l in 0..L {
                        acc_re[l] += o_re[l].clone() * &y_re[l] - o_im[l].clone() * &y_im[l];
                        acc_im[l] += o_re[l].clone() * &y_im[l] + o_im[l].clone() * &y_re[l];
                    }
                }
                for l in 0..L {
                    d_re[l].clone_from(&acc_re[l]);
                    d_im[l].clone_from(&acc_im[l]);
                }
                start = end;
            }
            if overwrite && schedule.targets < m_out {
                for val in &mut column[schedule.targets * v..] {
                    val.clone_from(zero);
                }
            }
        }
    }
}

dispatched! {
    /// Output-stationary [`split_vertex`] for a single row using `schedule`
    /// (with 4-cut blocking and optional overwrite-from-zero). Bitwise equal
    /// to [`split_vertex`].
    #[allow(clippy::too_many_arguments)]
    pub fn split_vertex_row_gathered<T: FloatLike, const L: usize>(
        segment: &Segment<'_>,
        schedule: &GatherSchedule,
        vertex: &[T],
        source: &[T],
        target: &mut [T],
        overwrite: bool,
        zero: &T,
    ) => split_vertex_row_gathered_body;
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn split_vertex_row_gathered_body<T: FloatLike, const L: usize>(
    segment: &Segment<'_>,
    schedule: &GatherSchedule,
    vertex: &[T],
    source: &[T],
    target: &mut [T],
    overwrite: bool,
    zero: &T,
) {
    let m_in = ncoeff(segment.rank());
    let m_out = ncoeff(segment.output_rank);
    let loop_in = segment.incoming * segment.current;
    assert!(
        schedule.loop_in == loop_in
            && schedule.out == segment.outgoing
            && schedule.sources == m_in
            && schedule.targets <= m_out,
        "a vertex gather schedule does not fit its segment"
    );
    let v = lane_vector_len(L);
    assert_eq!(
        vertex.len(),
        schedule.entries * v,
        "vertex tensor does not match its gather schedule"
    );
    let cut_in = loop_in * m_in * v;
    apply_row_gathered_inner::<T, L>(
        segment.cut,
        cut_in,
        segment.outgoing,
        m_out,
        schedule,
        source,
        vertex,
        target,
        overwrite,
        zero,
    );
}

/// One row-indexed link entry for row-stationary split execution.
#[derive(Clone, Copy, Debug)]
pub(super) struct SplitRowEntry {
    pub part_id: u32,
    pub input: u32,
    pub block: u32,
}

/// Metadata of one split part in a seeded split group (direct seed access,
/// without materialising per-edge leaf buffers).
pub(super) struct SeededSplitPart<'a, T> {
    pub seed: SeedSource<'a, T>,
    pub weight: &'a T,
    pub current: &'a [T],
}

impl<T> Clone for SeededSplitPart<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for SeededSplitPart<'_, T> {}

/// Metadata of one split part in an open (non-seeded) split group.
pub(super) struct OpenSplitPart<'a, T> {
    pub input: &'a [T],
    pub current: &'a [T],
}

impl<T> Clone for OpenSplitPart<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for OpenSplitPart<'_, T> {}

/// Evaluate one leaf row `weight * U0[key][row]` directly into `(re, im)`
/// register arrays (bitwise identical to [`super::seeds::Seeds::leaf_into`]).
/// Scalar weights are cloned to local values before the lane loop so LLVM
/// always broadcasts into SIMD registers without pointer-aliasing guards.
#[inline(always)]
fn eval_leaf_row<T: FloatLike, const L: usize>(
    source: SeedSource<'_, T>,
    weight: &T,
    row: usize,
    zero: &T,
) -> ([T; L], [T; L]) {
    let v = lane_vector_len(L);
    let offset = row * v;
    let w = weight.clone();
    match source {
        SeedSource::Direct(values) => {
            let (s_re, s_im) = values[offset..offset + v].split_at(L);
            let out_re: [T; L] = std::array::from_fn(|l| w.clone() * &s_re[l]);
            let out_im: [T; L] = std::array::from_fn(|l| w.clone() * &s_im[l]);
            (out_re, out_im)
        }
        SeedSource::Sum { classes, terms } => {
            let mut sum_re: [T; L] = std::array::from_fn(|_| zero.clone());
            let mut sum_im: [T; L] = std::array::from_fn(|_| zero.clone());
            for (class, re_ref, im_ref) in terms {
                let re = re_ref.clone();
                let im = im_ref.clone();
                let (c, d) = classes[*class][offset..offset + v].split_at(L);
                for l in 0..L {
                    sum_re[l] += re.clone() * &c[l] - im.clone() * &d[l];
                    sum_im[l] += re.clone() * &d[l] + im.clone() * &c[l];
                }
            }
            let out_re: [T; L] = std::array::from_fn(|l| w.clone() * &sum_re[l]);
            let out_im: [T; L] = std::array::from_fn(|l| w.clone() * &sum_im[l]);
            (out_re, out_im)
        }
    }
}

dispatched! {
    /// Edge-outer seeded split accumulation directly from [`SeedSource`] into
    /// a small L2-resident `accumulator` (`rows * width * v` reals): avoids
    /// materialising per-edge leaf buffers, avoids CSR bucketing, and streams
    /// each edge's seed class(es) sequentially so L3/DRAM prefetchers hit 100%.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn split_seeded_edge<T: FloatLike, const L: usize>(
        width: usize,
        source: SeedSource<'_, T>,
        weight: &T,
        current: &[T],
        links: &[RowLink],
        accumulator: &mut [T],
        zero: &T,
    ) => split_seeded_edge_body;
}

#[inline(always)]
fn cmac_dst_by_arr<T: FloatLike, const L: usize>(
    dst: &mut [T],
    j: &[T],
    o_re: &[T; L],
    o_im: &[T; L],
) {
    let (d_re, d_im) = dst[..2 * L].split_at_mut(L);
    let (j_re, j_im) = j[..2 * L].split_at(L);
    for l in 0..L {
        d_re[l] += o_re[l].clone() * &j_re[l] - o_im[l].clone() * &j_im[l];
        d_im[l] += o_re[l].clone() * &j_im[l] + o_im[l].clone() * &j_re[l];
    }
}

#[inline(always)]
fn cmac_dst_slices<T: FloatLike, const L: usize>(
    dst: &mut [T],
    o_re: &[T; L],
    o_im: &[T; L],
    j_re: &[T; L],
    j_im: &[T; L],
) {
    let (d_re, d_im) = dst[..2 * L].split_at_mut(L);
    let d_re: &mut [T; L] = d_re.try_into().expect("lane real slice");
    let d_im: &mut [T; L] = d_im.try_into().expect("lane imag slice");
    for l in 0..L {
        d_re[l] += o_re[l].clone() * &j_re[l] - o_im[l].clone() * &j_im[l];
        d_im[l] += o_re[l].clone() * &j_im[l] + o_im[l].clone() * &j_re[l];
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn split_seeded_edge_body<T: FloatLike, const L: usize>(
    width: usize,
    source: SeedSource<'_, T>,
    weight: &T,
    current: &[T],
    links: &[RowLink],
    accumulator: &mut [T],
    zero: &T,
) {
    let v = lane_vector_len(L);
    let row_reals = width * v;
    if width == 4 {
        for link in links {
            let (o_re, o_im) = eval_leaf_row::<T, L>(source, weight, link.input as usize, zero);
            let j_row = &current[link.block as usize * 4 * v..][..4 * v];
            let dst = &mut accumulator[link.output as usize * 4 * v..][..4 * v];
            let (j0, jr) = j_row.split_at(v);
            let (j1, jr) = jr.split_at(v);
            let (j2, j3) = jr.split_at(v);
            let (d0, dr) = dst.split_at_mut(v);
            let (d1, dr) = dr.split_at_mut(v);
            let (d2, d3) = dr.split_at_mut(v);
            cmac_dst_by_arr::<T, L>(d0, j0, &o_re, &o_im);
            cmac_dst_by_arr::<T, L>(d1, j1, &o_re, &o_im);
            cmac_dst_by_arr::<T, L>(d2, j2, &o_re, &o_im);
            cmac_dst_by_arr::<T, L>(d3, j3, &o_re, &o_im);
        }
        return;
    }
    for link in links {
        let (o_re, o_im) = eval_leaf_row::<T, L>(source, weight, link.input as usize, zero);
        let j_row = &current[link.block as usize * row_reals..][..row_reals];
        let dst = &mut accumulator[link.output as usize * row_reals..][..row_reals];
        for (d, j) in dst.chunks_exact_mut(v).zip(j_row.chunks_exact(v)) {
            let (d_re, d_im) = d.split_at_mut(L);
            let (j_re, j_im) = j.split_at(L);
            for l in 0..L {
                d_re[l] += o_re[l].clone() * &j_re[l] - o_im[l].clone() * &j_im[l];
                d_im[l] += o_re[l].clone() * &j_im[l] + o_im[l].clone() * &j_re[l];
            }
        }
    }
}

dispatched! {
    /// Accumulate one output row of a seeded split group directly from
    /// [`SeedSource`] into `t_row` (`width` lane vectors), keeping all four
    /// accumulators in separate register arrays when `width == 4`. Bitwise
    /// equal to `Seeds::leaf_into` followed by [`split_edge`].
    pub(super) fn split_seeded_row<T: FloatLike, const L: usize>(
        width: usize,
        parts: &[SeededSplitPart<'_, T>],
        entries: &[SplitRowEntry],
        t_row: &mut [T],
        zero: &T,
    ) => split_seeded_row_body;
}

#[inline(always)]
fn split_seeded_row_body<T: FloatLike, const L: usize>(
    width: usize,
    parts: &[SeededSplitPart<'_, T>],
    entries: &[SplitRowEntry],
    t_row: &mut [T],
    zero: &T,
) {
    let v = lane_vector_len(L);
    debug_assert_eq!(t_row.len(), width * v);
    if width == 4 {
        let mut a0_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a0_im: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a1_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a1_im: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a2_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a2_im: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a3_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a3_im: [T; L] = std::array::from_fn(|_| zero.clone());
        for entry in entries {
            let part = &parts[entry.part_id as usize];
            let (o_re, o_im) =
                eval_leaf_row::<T, L>(part.seed, part.weight, entry.input as usize, zero);
            let j_row = &part.current[entry.block as usize * 4 * v..][..4 * v];
            let (j0, rest) = j_row.split_at(v);
            let (j1, rest) = rest.split_at(v);
            let (j2, j3) = rest.split_at(v);
            cmac_acc_by::<T, L>(&mut a0_re, &mut a0_im, &o_re, &o_im, j0);
            cmac_acc_by::<T, L>(&mut a1_re, &mut a1_im, &o_re, &o_im, j1);
            cmac_acc_by::<T, L>(&mut a2_re, &mut a2_im, &o_re, &o_im, j2);
            cmac_acc_by::<T, L>(&mut a3_re, &mut a3_im, &o_re, &o_im, j3);
        }
        let (t0, rest) = t_row.split_at_mut(v);
        let (t1, rest) = rest.split_at_mut(v);
        let (t2, t3) = rest.split_at_mut(v);
        store_acc::<T, L>(t0, &a0_re, &a0_im);
        store_acc::<T, L>(t1, &a1_re, &a1_im);
        store_acc::<T, L>(t2, &a2_re, &a2_im);
        store_acc::<T, L>(t3, &a3_re, &a3_im);
        return;
    }
    for val in t_row.iter_mut() {
        val.clone_from(zero);
    }
    let cur_row = width * v;
    for entry in entries {
        let part = &parts[entry.part_id as usize];
        let (o_re, o_im) =
            eval_leaf_row::<T, L>(part.seed, part.weight, entry.input as usize, zero);
        let j_row = &part.current[entry.block as usize * cur_row..][..cur_row];
        for (dst, j) in t_row.chunks_exact_mut(v).zip(j_row.chunks_exact(v)) {
            let (d_re, d_im) = dst.split_at_mut(L);
            let (j_re, j_im) = j.split_at(L);
            for l in 0..L {
                d_re[l] += o_re[l].clone() * &j_re[l] - o_im[l].clone() * &j_im[l];
                d_im[l] += o_re[l].clone() * &j_im[l] + o_im[l].clone() * &j_re[l];
            }
        }
    }
}

dispatched! {
    /// Accumulate one output row of an open (non-seeded) split group into
    /// `t_row` (`cut * incoming * width * m_in` lane vectors), keeping all
    /// four current components in registers when `width == 4`. Bitwise equal
    /// to [`split_edge`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn split_open_row<T: FloatLike, const L: usize>(
        cut_in: usize,
        width: usize,
        m_in: usize,
        parts: &[OpenSplitPart<'_, T>],
        entries: &[SplitRowEntry],
        t_row: &mut [T],
        zero: &T,
    ) => split_open_row_body;
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn split_open_row_body<T: FloatLike, const L: usize>(
    cut_in: usize,
    width: usize,
    m_in: usize,
    parts: &[OpenSplitPart<'_, T>],
    entries: &[SplitRowEntry],
    t_row: &mut [T],
    zero: &T,
) {
    let v = lane_vector_len(L);
    debug_assert_eq!(t_row.len(), cut_in * width * m_in * v);
    for val in t_row.iter_mut() {
        val.clone_from(zero);
    }
    let in_row = cut_in * m_in * v;
    let cur_row = width * v;
    if width == 4 {
        let block_reals = m_in * v;
        for entry in entries {
            let part = &parts[entry.part_id as usize];
            let j_row = &part.current[entry.block as usize * cur_row..][..cur_row];
            let (j0, jr) = j_row.split_at(v);
            let (j1, jr) = jr.split_at(v);
            let (j2, j3) = jr.split_at(v);
            let (j0_re, j0_im) = j0.split_at(L);
            let (j1_re, j1_im) = j1.split_at(L);
            let (j2_re, j2_im) = j2.split_at(L);
            let (j3_re, j3_im) = j3.split_at(L);
            let j0_re: &[T; L] = j0_re.try_into().expect("lane slice");
            let j0_im: &[T; L] = j0_im.try_into().expect("lane slice");
            let j1_re: &[T; L] = j1_re.try_into().expect("lane slice");
            let j1_im: &[T; L] = j1_im.try_into().expect("lane slice");
            let j2_re: &[T; L] = j2_re.try_into().expect("lane slice");
            let j2_im: &[T; L] = j2_im.try_into().expect("lane slice");
            let j3_re: &[T; L] = j3_re.try_into().expect("lane slice");
            let j3_im: &[T; L] = j3_im.try_into().expect("lane slice");
            let src_row = &part.input[entry.input as usize * in_row..][..in_row];
            for ab in 0..cut_in {
                let src_ab = &src_row[ab * block_reals..][..block_reals];
                let dst_ab = &mut t_row[ab * 4 * block_reals..][..4 * block_reals];
                let (d0, dr) = dst_ab.split_at_mut(block_reals);
                let (d1, dr) = dr.split_at_mut(block_reals);
                let (d2, d3) = dr.split_at_mut(block_reals);
                for m in 0..m_in {
                    let off = m * v;
                    let (o_re, o_im) = src_ab[off..off + v].split_at(L);
                    let o_re: &[T; L] = o_re.try_into().expect("lane slice");
                    let o_im: &[T; L] = o_im.try_into().expect("lane slice");
                    cmac_dst_slices::<T, L>(&mut d0[off..off + v], o_re, o_im, j0_re, j0_im);
                    cmac_dst_slices::<T, L>(&mut d1[off..off + v], o_re, o_im, j1_re, j1_im);
                    cmac_dst_slices::<T, L>(&mut d2[off..off + v], o_re, o_im, j2_re, j2_im);
                    cmac_dst_slices::<T, L>(&mut d3[off..off + v], o_re, o_im, j3_re, j3_im);
                }
            }
        }
        return;
    }
    for entry in entries {
        let part = &parts[entry.part_id as usize];
        let j_row = &part.current[entry.block as usize * cur_row..][..cur_row];
        let src_row = &part.input[entry.input as usize * in_row..][..in_row];
        for ab in 0..cut_in {
            let src_ab = &src_row[ab * m_in * v..][..m_in * v];
            let dst_ab = &mut t_row[ab * width * m_in * v..][..width * m_in * v];
            for (nu, j) in j_row.chunks_exact(v).enumerate() {
                let dst = &mut dst_ab[nu * m_in * v..][..m_in * v];
                for (d, o) in dst.chunks_exact_mut(v).zip(src_ab.chunks_exact(v)) {
                    cmac::<T, L>(d, o, j);
                }
            }
        }
    }
}

/// One link contribution to an output row of a fused step ([`fused_row_gathered`]).
pub(super) struct FusedTerm<'a, T> {
    pub input: &'a [T],
    pub factor: &'a [T],
    pub schedule: &'a GatherSchedule,
    pub cut_in: usize,
}

impl<T> Clone for FusedTerm<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for FusedTerm<'_, T> {}

dispatched! {
    /// Accumulate one output row of a fused step from zero across all its
    /// incoming links in edge-then-link order, blocking across all four cut
    /// indices when `cut == 4`, and write `target` once. Bitwise equal to
    /// running [`fused_edge_gathered`] over each edge into a zeroed output.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fused_row_gathered<T: FloatLike, const L: usize>(
        cut: usize,
        outgoing: usize,
        m_out: usize,
        contributions: &[FusedTerm<'_, T>],
        target: &mut [T],
        zero: &T,
    ) => fused_row_gathered_body;
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn fused_row_gathered_body<T: FloatLike, const L: usize>(
    cut: usize,
    outgoing: usize,
    m_out: usize,
    contributions: &[FusedTerm<'_, T>],
    target: &mut [T],
    zero: &T,
) {
    if let [single] = contributions {
        apply_row_gathered_inner::<T, L>(
            cut,
            single.cut_in,
            outgoing,
            m_out,
            single.schedule,
            single.input,
            single.factor,
            target,
            true,
            zero,
        );
        return;
    }
    let v = lane_vector_len(L);
    let cut_out = outgoing * m_out * v;
    let max_targets = contributions
        .iter()
        .map(|c| c.schedule.targets)
        .max()
        .unwrap_or(0);
    debug_assert!(max_targets <= m_out);
    if cut == 4 && L < 4 {
        let mut a0_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a0_im: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a1_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a1_im: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a2_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a2_im: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a3_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a3_im: [T; L] = std::array::from_fn(|_| zero.clone());
        let (t0, rest) = target.split_at_mut(cut_out);
        let (t1, rest) = rest.split_at_mut(cut_out);
        let (t2, t3) = rest.split_at_mut(cut_out);
        for col in 0..outgoing {
            for t in 0..max_targets {
                let mut reached = false;
                for c in contributions {
                    let schedule = c.schedule;
                    if t >= schedule.targets {
                        continue;
                    }
                    let slot = col * schedule.targets + t;
                    let start = if slot == 0 {
                        0
                    } else {
                        schedule.ends[slot - 1] as usize
                    };
                    let end = schedule.ends[slot] as usize;
                    if start == end {
                        continue;
                    }
                    if !reached {
                        zero_acc::<T, L>(&mut a0_re, &mut a0_im, zero);
                        zero_acc::<T, L>(&mut a1_re, &mut a1_im, zero);
                        zero_acc::<T, L>(&mut a2_re, &mut a2_im, zero);
                        zero_acc::<T, L>(&mut a3_re, &mut a3_im, zero);
                        reached = true;
                    }
                    let (s0, rest) = c.input.split_at(c.cut_in);
                    let (s1, rest) = rest.split_at(c.cut_in);
                    let (s2, s3) = rest.split_at(c.cut_in);
                    for &[s, e] in &schedule.terms[start..end] {
                        let (y_re, y_im) = c.factor[e as usize * v..][..v].split_at(L);
                        let s_off = s as usize * v;
                        cmac_acc::<T, L>(&mut a0_re, &mut a0_im, &s0[s_off..], y_re, y_im);
                        cmac_acc::<T, L>(&mut a1_re, &mut a1_im, &s1[s_off..], y_re, y_im);
                        cmac_acc::<T, L>(&mut a2_re, &mut a2_im, &s2[s_off..], y_re, y_im);
                        cmac_acc::<T, L>(&mut a3_re, &mut a3_im, &s3[s_off..], y_re, y_im);
                    }
                }
                let d_off = (col * m_out + t) * v;
                if reached {
                    store_acc::<T, L>(&mut t0[d_off..], &a0_re, &a0_im);
                    store_acc::<T, L>(&mut t1[d_off..], &a1_re, &a1_im);
                    store_acc::<T, L>(&mut t2[d_off..], &a2_re, &a2_im);
                    store_acc::<T, L>(&mut t3[d_off..], &a3_re, &a3_im);
                } else {
                    for dst in [
                        &mut t0[d_off..d_off + v],
                        &mut t1[d_off..d_off + v],
                        &mut t2[d_off..d_off + v],
                        &mut t3[d_off..d_off + v],
                    ] {
                        for val in dst.iter_mut() {
                            val.clone_from(zero);
                        }
                    }
                }
            }
            if max_targets < m_out {
                let tail_start = (col * m_out + max_targets) * v;
                let tail_end = (col + 1) * m_out * v;
                for dst in [
                    &mut t0[tail_start..tail_end],
                    &mut t1[tail_start..tail_end],
                    &mut t2[tail_start..tail_end],
                    &mut t3[tail_start..tail_end],
                ] {
                    for val in dst.iter_mut() {
                        val.clone_from(zero);
                    }
                }
            }
        }
        return;
    }
    if cut == 4 {
        let mut a0_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a0_im: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a1_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut a1_im: [T; L] = std::array::from_fn(|_| zero.clone());
        for pair in 0..2 {
            let t_pair = &mut target[pair * 2 * cut_out..(pair + 1) * 2 * cut_out];
            let (t0, t1) = t_pair.split_at_mut(cut_out);
            for col in 0..outgoing {
                for t in 0..max_targets {
                    let mut reached = false;
                    for c in contributions {
                        let schedule = c.schedule;
                        if t >= schedule.targets {
                            continue;
                        }
                        let slot = col * schedule.targets + t;
                        let start = if slot == 0 {
                            0
                        } else {
                            schedule.ends[slot - 1] as usize
                        };
                        let end = schedule.ends[slot] as usize;
                        if start == end {
                            continue;
                        }
                        if !reached {
                            zero_acc::<T, L>(&mut a0_re, &mut a0_im, zero);
                            zero_acc::<T, L>(&mut a1_re, &mut a1_im, zero);
                            reached = true;
                        }
                        let s_pair = &c.input[pair * 2 * c.cut_in..(pair + 1) * 2 * c.cut_in];
                        let (s0, s1) = s_pair.split_at(c.cut_in);
                        for &[s, e] in &schedule.terms[start..end] {
                            let (y_re, y_im) = c.factor[e as usize * v..][..v].split_at(L);
                            let s_off = s as usize * v;
                            cmac_acc::<T, L>(&mut a0_re, &mut a0_im, &s0[s_off..], y_re, y_im);
                            cmac_acc::<T, L>(&mut a1_re, &mut a1_im, &s1[s_off..], y_re, y_im);
                        }
                    }
                    let d_off = (col * m_out + t) * v;
                    if reached {
                        store_acc::<T, L>(&mut t0[d_off..], &a0_re, &a0_im);
                        store_acc::<T, L>(&mut t1[d_off..], &a1_re, &a1_im);
                    } else {
                        for val in &mut t0[d_off..d_off + v] {
                            val.clone_from(zero);
                        }
                        for val in &mut t1[d_off..d_off + v] {
                            val.clone_from(zero);
                        }
                    }
                }
                if max_targets < m_out {
                    let tail_start = (col * m_out + max_targets) * v;
                    let tail_end = (col + 1) * m_out * v;
                    for val in &mut t0[tail_start..tail_end] {
                        val.clone_from(zero);
                    }
                    for val in &mut t1[tail_start..tail_end] {
                        val.clone_from(zero);
                    }
                }
            }
        }
        return;
    }
    let mut acc_re: [T; L] = std::array::from_fn(|_| zero.clone());
    let mut acc_im: [T; L] = std::array::from_fn(|_| zero.clone());
    for a in 0..cut {
        let dst_cut = &mut target[a * cut_out..][..cut_out];
        for col in 0..outgoing {
            let column = &mut dst_cut[col * m_out * v..][..m_out * v];
            for t in 0..max_targets {
                let mut reached = false;
                for c in contributions {
                    let schedule = c.schedule;
                    if t >= schedule.targets {
                        continue;
                    }
                    let slot = col * schedule.targets + t;
                    let start = if slot == 0 {
                        0
                    } else {
                        schedule.ends[slot - 1] as usize
                    };
                    let end = schedule.ends[slot] as usize;
                    if start == end {
                        continue;
                    }
                    if !reached {
                        for l in 0..L {
                            acc_re[l].clone_from(zero);
                            acc_im[l].clone_from(zero);
                        }
                        reached = true;
                    }
                    let src = &c.input[a * c.cut_in..][..c.cut_in];
                    for &[s, e] in &schedule.terms[start..end] {
                        let (o_re, o_im) = src[s as usize * v..][..v].split_at(L);
                        let (y_re, y_im) = c.factor[e as usize * v..][..v].split_at(L);
                        for l in 0..L {
                            acc_re[l] += o_re[l].clone() * &y_re[l] - o_im[l].clone() * &y_im[l];
                            acc_im[l] += o_re[l].clone() * &y_im[l] + o_im[l].clone() * &y_re[l];
                        }
                    }
                }
                let d = &mut column[t * v..(t + 1) * v];
                if reached {
                    let (d_re, d_im) = d.split_at_mut(L);
                    for l in 0..L {
                        d_re[l].clone_from(&acc_re[l]);
                        d_im[l].clone_from(&acc_im[l]);
                    }
                } else {
                    for val in d.iter_mut() {
                        val.clone_from(zero);
                    }
                }
            }
            if max_targets < m_out {
                for val in &mut column[max_targets * v..] {
                    val.clone_from(zero);
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "kernels_tests.rs"]
mod tests;

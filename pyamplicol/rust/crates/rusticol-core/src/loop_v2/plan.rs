// SPDX-License-Identifier: 0BSD

//! Plan v4: the generated schedule program of the v2 executor (DESIGN.md
//! §3.8), as exported by `pyamplicol.loops.v2.plan_export`.
//!
//! A plan holds no numerical value. It lists
//!
//! - **kernels**: catalogue segment kernels as exact polynomial terms over
//!   their inputs, with numbered model constants valued per batch;
//! - **contents**: per position content its loop-line dimensions, q-degree
//!   and fused entries `(β, β', q^a)`, and per routing term the kernel
//!   bindings that build the fused factor `X(J)` of each content row from
//!   block-current rows, block momenta and the frame shift;
//! - **factors**: the (content, frame shift) pairs whose `X(J)` steps read;
//! - **seed classes and seeds**: the exact colour weights `K[c, b]` of each
//!   (seed class, loop orders) per observable column, contracted with the
//!   Born components at run time, and per seed key its combination
//!   `Σ_c x_c` of seed classes (exact `x_c`);
//! - **families**: frame reading, rank and loop orders, the leaves and the
//!   schedule-B steps (edges, row links, trace targets);
//! - **forward**: the schedule-F prefix tree, an oracle of B.
//!
//! [`LoopProgramV4::load`] parses and validates the JSON and derives the
//! executor tables: segment layouts per content (open-loop and seeded
//! forms), product tables per (input rank, degree), per-family factor sets
//! and row links expanded over the observable columns. [`read_binary`] loads
//! the binary plan member ([`binary`]) through the same validation and
//! derivations.
//!
//! Both loads fail closed, with an error, on plans whose derivations would
//! crash or exhaust the process: before deriving, the bound of the
//! derivations (`binary::derive`) refuses the values the derivations would
//! trust beyond the plan's tables (a fused entry's q-degree above its
//! content's, before the segment layouts whose monomial indices recurse once
//! per unit of exponent; a decimal weight's power of ten of 2^32 or more;
//! vertex ids, family and step ranks), and the allocator must grant the
//! bound's peak (a fallible probe); the tables the derivations size by plan
//! scalars are reserved fallibly. A member also pays for its derivations
//! per byte; a JSON is not bounded per byte (it cannot be padded, and its
//! derivations follow its scalars), so a crafted JSON makes the loader
//! allocate at most what the allocator grants.

use super::observables::ColumnRows;
use super::poly::{MonomialProductTable, SegmentEntry, SegmentLayout};
use crate::{RusticolError, RusticolResult};

pub mod binary;
pub(crate) mod hash;
mod links;
mod live;
mod packed;
pub use binary::{read_binary, read_binary_with};
use hash::WordMap;
pub use live::{KEPT_SHARE, LiveRows, with_compact_layouts};
use ninjars::fast::tensor_layout::ncoeff;
pub use packed::{LinkInterner, PackedLinks, SharedLinks};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;
use symbolica::domains::rational::Rational;

/// The plan schema version of the seeded (Born-interfered) plans.
pub const PLAN_SCHEMA: u32 = 4;
/// The plan schema of amplitude-mode plans (loop-induced |A_loop|^2, M-LIT
/// RULED Q42 = (a)): route R1's one-hot columns `(h, t)`, each seeding one
/// Born helicity row (`column_rows`) with the coefficient cells `c_{c,t}`
/// of its seed-weight column on unit Born components, and the executor's
/// native amplitude sum per (loop order, column) instead of the bare
/// interference. Seeded plans keep schema 4 and their bytes.
pub const AMPLITUDE_PLAN_SCHEMA: u32 = 5;

/// Whether this executor runs plans of `schema` (4 seeded, 5 amplitude
/// mode).
pub fn admitted_schema(schema: u32) -> bool {
    schema == PLAN_SCHEMA || schema == AMPLITUDE_PLAN_SCHEMA
}

fn invalid(message: impl Into<String>) -> RusticolError {
    RusticolError::compatibility(format!("loop v2 plan: {}", message.into()))
}

fn require(condition: bool, message: &str) -> RusticolResult<()> {
    if condition {
        Ok(())
    } else {
        Err(invalid(message))
    }
}

// ------------------------------------------------------------------ file form
//
// Every record declares its fields in the order the exporter writes them
// (`plan_export`, the JSON writer `binary/json.rs`): the Python records'
// reader (`V2PlanModel.from_program`) refuses keys out of this order, so the
// native JSON of the records it accepts is `json.dumps`'s.

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanFile {
    schema: u32,
    legs: usize,
    rows: usize,
    /// Per leg its sorted helicities: the Born rows are their product (last
    /// leg fastest).
    helicities: Vec<Vec<i32>>,
    columns: usize,
    average: u64,
    born_components: usize,
    constants: usize,
    masses: usize,
    block_rows: Vec<usize>,
    kernels: Vec<KernelFile>,
    contents: Vec<ContentFile>,
    factors: Vec<(usize, u64)>,
    seed_classes: Vec<SeedFile>,
    seeds: Vec<SeedKeyFile>,
    families: Vec<FamilyFile>,
    forward: Option<ForwardFile>,
    merged: Option<MergedFile>,
    /// Per observable column its Born helicity rows (helicity-resolved
    /// columns); absent when every column keeps every row.
    #[serde(default)]
    column_rows: Option<Vec<Option<Vec<usize>>>>,
    /// Per observable column the seed-weight column it reads (columns that
    /// differ only by their rows share one: helicity-resolved columns);
    /// absent when every column has its own (the seed classes then hold one
    /// weight list per column).
    #[serde(default)]
    column_weights: Option<Vec<usize>>,
    /// Dressed-leg rows (amplitude mode, route R2; M-LIT LIT-R2): every
    /// leaf seeds one row (a constant seed: the leaf weight), a step's rows
    /// are the helicities of the legs dressed so far, and a trace step closes
    /// each of its rows with the amplitude vector of its leaves' seed key
    /// into the columns of that row (`plan/links.rs`, `closure::trace_rows`).
    /// Written only as `true`, and only by amplitude-mode plans (schema 5).
    #[serde(default)]
    dressed: Option<bool>,
}

/// A column set's seed records over a plan (`native_observables.SEED_FIELDS`,
/// the overlay of `with_overlay`): a field the overlay lacks keeps the
/// plan's, a null one is removed (an optional field becomes absent; a
/// required one is refused, as the merged plan JSON's load refuses it), and
/// other keys are not read.
#[derive(Deserialize)]
struct SeedOverlayFile {
    #[serde(default, deserialize_with = "present")]
    seed_classes: Option<Option<Vec<SeedFile>>>,
    #[serde(default, deserialize_with = "present")]
    seeds: Option<Option<Vec<SeedKeyFile>>>,
    #[serde(default, deserialize_with = "present")]
    columns: Option<Option<usize>>,
    #[serde(default, deserialize_with = "present")]
    column_rows: Option<Option<Vec<Option<Vec<usize>>>>>,
    #[serde(default, deserialize_with = "present")]
    column_weights: Option<Option<Vec<usize>>>,
    #[serde(default, deserialize_with = "present")]
    born_components: Option<Option<usize>>,
}

/// A present overlay field: its value, null as None.
fn present<'de, D, T>(field: D) -> Result<Option<Option<T>>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(field).map(Some)
}

impl PlanFile {
    /// The plan with a column set's seed records ([`SeedOverlayFile`]).
    fn overlay_seeds(&mut self, overlay: SeedOverlayFile) -> RusticolResult<()> {
        fn required<T>(field: &mut T, value: Option<Option<T>>, name: &str) -> RusticolResult<()> {
            match value {
                None => Ok(()),
                Some(Some(value)) => {
                    *field = value;
                    Ok(())
                }
                Some(None) => Err(invalid(format!("missing field `{name}`"))),
            }
        }
        required(&mut self.seed_classes, overlay.seed_classes, "seed_classes")?;
        required(&mut self.seeds, overlay.seeds, "seeds")?;
        required(&mut self.columns, overlay.columns, "columns")?;
        required(
            &mut self.born_components,
            overlay.born_components,
            "born_components",
        )?;
        if let Some(rows) = overlay.column_rows {
            self.column_rows = rows;
        }
        if let Some(weights) = overlay.column_weights {
            self.column_weights = weights;
        }
        Ok(())
    }
}

/// One exported kernel term: (constant id, monomial as (input, power)).
type TermFileEntry = (usize, Vec<(usize, u32)>);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KernelFile {
    inputs: Vec<(String, usize, usize)>,
    outputs: Vec<Vec<TermFileEntry>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ContentFile {
    d_in: usize,
    d_out: usize,
    degree: usize,
    rows: usize,
    /// The content's legs and, per block row, their helicities (leg order).
    mask: u64,
    /// Shared by the contents whose lists are equal (one per distinct list
    /// in a decoded binary member: `binary::shared_arc`).
    #[serde(deserialize_with = "shared_list")]
    row_helicities: Arc<Vec<Vec<i32>>>,
    #[serde(deserialize_with = "shared_list")]
    fused: Arc<Vec<[u32; 6]>>,
    terms: Vec<TermFile>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TermFile {
    slots: Vec<u64>,
    #[serde(deserialize_with = "shared_list")]
    dimensions: Arc<Vec<usize>>,
    bindings: Vec<BindingFile>,
    vertex: i64,
    split: Vec<SplitFile>,
    #[serde(deserialize_with = "term_rows")]
    rows: TermRows,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SplitFile {
    kernel: usize,
    #[serde(deserialize_with = "shared_list")]
    inputs: Arc<Vec<(String, usize, usize)>>,
    #[serde(deserialize_with = "shared_list")]
    entries: Arc<Vec<(usize, usize)>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BindingFile {
    kernel: usize,
    #[serde(deserialize_with = "shared_list")]
    inputs: Arc<Vec<(String, usize, usize)>>,
    #[serde(deserialize_with = "shared_list")]
    entries: Arc<Vec<usize>>,
}

/// A shared list of the file model from its JSON (each record its own).
fn shared_list<'de, D, T>(deserializer: D) -> Result<Arc<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Arc::new)
}

/// A content term's rows from their JSON (`[[row, [block, ...]], ...]`).
fn term_rows<'de, D>(deserializer: D) -> Result<TermRows, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let rows = Vec::<(usize, Vec<usize>)>::deserialize(deserializer)?;
    let mut out = TermRows::default();
    for (row, blocks) in &rows {
        out.push(*row, blocks)
            .map_err(|error| serde::de::Error::custom(error.message()))?;
    }
    Ok(out)
}

/// The rows of a content term, `(content row, block row id per slot)`,
/// stored flat (a large plan has tens of millions of term rows: one list
/// per row was most of its decoded model and of its loaded contents).
/// Iterated as `(&row, &[block])`; its `Debug` form is the list of pairs.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct TermRows {
    rows: Vec<u32>,
    /// Row `k`'s blocks are `blocks[ends[k - 1]..ends[k]]` (`0` before the
    /// first).
    ends: Vec<u32>,
    blocks: Vec<u32>,
}

impl TermRows {
    /// Append a row (its values and block count must fit `u32`, as every
    /// row index of the loaded plan does).
    pub(crate) fn push(&mut self, row: usize, blocks: &[usize]) -> RusticolResult<()> {
        let narrow = |value: usize| u32::try_from(value).map_err(|_| invalid("content term row"));
        self.rows.push(narrow(row)?);
        for &block in blocks {
            self.blocks.push(narrow(block)?);
        }
        self.ends.push(narrow(self.blocks.len())?);
        Ok(())
    }

    /// Reserve `rows` rows and `blocks` blocks more, fallibly.
    pub(crate) fn try_reserve(&mut self, rows: usize, blocks: usize) -> Result<(), ()> {
        self.rows.try_reserve_exact(rows).map_err(|_| ())?;
        self.ends.try_reserve_exact(rows).map_err(|_| ())?;
        self.blocks.try_reserve(blocks).map_err(|_| ())
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Row `k`: its content row and block row ids.
    pub fn get(&self, k: usize) -> (usize, &[u32]) {
        let start = if k == 0 { 0 } else { self.ends[k - 1] as usize };
        (
            self.rows[k] as usize,
            &self.blocks[start..self.ends[k] as usize],
        )
    }

    pub fn iter(&self) -> impl Iterator<Item = (usize, &[u32])> + '_ {
        (0..self.len()).map(move |k| self.get(k))
    }

    /// The heap the rows hold.
    pub fn heap_bytes(&self) -> usize {
        4 * (self.rows.capacity() + self.ends.capacity() + self.blocks.capacity())
    }
}

impl std::fmt::Debug for TermRows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SeedFile {
    /// Per column its `(Born component, re, im)` terms; the weights' texts
    /// are the decoded member's string table's (`Stream::text`), shared.
    #[serde(deserialize_with = "seed_columns")]
    columns: Vec<Vec<(usize, Text, Text)>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SeedKeyFile {
    #[serde(deserialize_with = "seed_terms")]
    classes: Vec<(usize, Text, Text)>,
}

/// An exact weight's text in the file model, shared with the decoded
/// member's string table (a large plan holds tens of millions of weights
/// over a few hundred distinct texts).
pub(crate) type Text = Arc<str>;

/// A text from its JSON.
fn text<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Text, D::Error> {
    String::deserialize(deserializer).map(Text::from)
}

/// `(index, re, im)` terms from their JSON.
fn seed_terms<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<(usize, Text, Text)>, D::Error> {
    let terms = Vec::<(usize, String, String)>::deserialize(deserializer)?;
    Ok(terms
        .into_iter()
        .map(|(k, re, im)| (k, Text::from(re), Text::from(im)))
        .collect())
}

/// A seed class's columns from their JSON.
fn seed_columns<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<Vec<(usize, Text, Text)>>, D::Error> {
    let columns = Vec::<Vec<(usize, String, String)>>::deserialize(deserializer)?;
    Ok(columns
        .into_iter()
        .map(|terms| {
            terms
                .into_iter()
                .map(|(k, re, im)| (k, Text::from(re), Text::from(im)))
                .collect()
        })
        .collect())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FamilyFile {
    sequence: Vec<(u64, usize)>,
    rank: usize,
    orders: Vec<usize>,
    leaves: Vec<LeafFile>,
    steps: Vec<StepFile>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LeafFile {
    seed: usize,
    #[serde(deserialize_with = "text")]
    weight: Text,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StepFile {
    seeded: bool,
    trace: i64,
    /// The legs the step leaves open (its rows are restricted to them).
    out: u64,
    d_alpha: usize,
    d_out: usize,
    degree: usize,
    rank_in: usize,
    edges: Vec<EdgeFile>,
    /// Derived by the loader (`links`); checked when written (appended by
    /// the exporter after the other keys).
    #[serde(default)]
    rows: Option<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EdgeFile {
    leaf: i64,
    child: i64,
    factor: usize,
    /// Derived by the loader (`links`); checked when written.
    #[serde(default)]
    links: Option<Vec<u32>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ForwardFile {
    states: Vec<StateFile>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StateFile {
    parent: i64,
    factor: usize,
    seeded: bool,
    rows: usize,
    d_alpha: usize,
    d_out: usize,
    degree: usize,
    rank: usize,
    links: Vec<u32>,
    closures: Vec<ClosureFile>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ClosureFile {
    family: usize,
    accumulator: usize,
    seed: usize,
    weight: String,
    rows: Vec<i64>,
    relabel: Option<(i8, u64)>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MergedFile {
    families: Vec<usize>,
    entries: Vec<EntryFile>,
    states: Vec<MergedStateFile>,
    chunks: Vec<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EntryFile {
    seed: usize,
    weight: [String; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MergedStateFile {
    seeded: bool,
    rows: usize,
    d_alpha: usize,
    d_out: usize,
    degree: usize,
    rank_in: usize,
    edges: Vec<MergedEdgeFile>,
    closure: Option<MergedClosureFile>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MergedEdgeFile {
    entry: i64,
    parent: i64,
    factor: usize,
    links: Vec<u32>,
    weight: Option<[String; 2]>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MergedClosureFile {
    family: usize,
    accumulator: usize,
    relabel: Option<(i8, u64)>,
}

// --------------------------------------------------------------- program form

/// One input of a kernel binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelInput {
    /// Component `mu` of the loop-line momentum at the frame position.
    Loop(usize),
    /// Component of the block current of a slot.
    Current { slot: usize, component: usize },
    /// Component `mu` of the summed incoming momentum of a slot's block.
    Momentum { slot: usize, mu: usize },
    /// A model parameter, folded into the kernel constants.
    Parameter,
}

/// One term `constant × Π input^power` of a kernel output.
#[derive(Clone, Debug)]
pub struct KernelTerm {
    pub constant: usize,
    pub monomial: Vec<(usize, u32)>,
}

/// A catalogue kernel: per output (fused entry of its binding) its terms.
#[derive(Clone, Debug)]
pub struct Kernel {
    pub inputs: usize,
    pub outputs: Vec<Vec<KernelTerm>>,
}

/// A kernel applied to a routing term's slots: its resolved inputs and the
/// entry (of the fused factor, or of a split vertex) each output adds into.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Binding {
    pub kernel: usize,
    pub inputs: Vec<KernelInput>,
    pub entries: Vec<usize>,
}

/// One entry `(β, ν, β', q exponents)` of a split vertex tensor.
pub type VertexEntry = (usize, usize, usize, [u32; 4]);

/// A split-form vertex tensor `V[(β, ν), β']` (DESIGN.md §5.2): the
/// block-independent kernels of every routing term with one vertex key
/// (rule, couplings, legs, chiralities, block masks and loop species), so
/// one evaluation per frame shift serves every content and edge of a step
/// that attaches the same blocks through the same vertex. `ν` runs over the
/// products of the slots' current components, first slot slowest.
#[derive(Clone, Debug)]
pub struct Vertex {
    pub width: usize,
    pub d_in: usize,
    pub d_out: usize,
    pub degree: usize,
    /// Leg mask of each slot's block (the block momenta of the kernels).
    pub slots: Vec<u64>,
    /// Kernels whose outputs add into vertex entries.
    pub bindings: Vec<Binding>,
    pub entries: Vec<VertexEntry>,
    /// `(d_in · width) × d_out` layout for open-loop inputs, loop-in column
    /// `β · width + ν` ([`super::kernels::Segment::vertex_column`]).
    pub open: SegmentLayout,
    /// `width × (d_in · d_out)` layout for seeded inputs (`δ_αβ` seeds).
    pub seeded: SegmentLayout,
}

impl Vertex {
    fn same_kernels(&self, other: &Self) -> bool {
        self.width == other.width
            && self.d_in == other.d_in
            && self.d_out == other.d_out
            && self.slots == other.slots
            && self.entries == other.entries
            && self.bindings == other.bindings
    }
}

/// The split vertex of a routing term and, per vertex entry, the fused
/// entry it feeds (`X[row][fused] += V[entry] J[row][ν]`).
#[derive(Clone, Debug)]
pub struct TermVertex {
    pub id: usize,
    pub fused: Vec<usize>,
}

/// One routing term of a content with fixed block chiralities.
#[derive(Clone, Debug)]
pub struct ContentTerm {
    /// Leg mask of each slot's block.
    pub slots: Vec<u64>,
    /// Current components of each slot.
    pub dimensions: Vec<usize>,
    /// Kernels of `X(J)` itself (block currents among their inputs).
    pub bindings: Vec<Binding>,
    /// The term as a vertex tensor times block components, when its kernels
    /// split; the factor builder then evaluates the vertex once per (content,
    /// shift) and contracts it with each row's block components.
    pub vertex: Option<TermVertex>,
    /// (content row, block row id per slot).
    pub rows: TermRows,
}

impl ContentTerm {
    /// Block components `nu` of the split form: the product of the slots'.
    pub fn width(&self) -> usize {
        self.dimensions.iter().product()
    }
}

/// One position content: dimensions, q-degree, fused entries and the
/// segment layouts of both step kinds (same entry order).
#[derive(Clone, Debug)]
pub struct Content {
    pub d_in: usize,
    pub d_out: usize,
    pub degree: usize,
    pub rows: usize,
    /// Bitmask of external legs dressed by this content.
    pub mask: u64,
    /// For each content row `r`, the index of its negated-helicity partner
    /// row (`-row_helicities[r]`), or `u32::MAX` when absent.
    pub flip_row: Arc<Vec<u32>>,
    pub terms: Vec<ContentTerm>,
    /// `(d_in, d_out)` layout for open-loop inputs (shared by the contents
    /// of one fused list and dimensions).
    pub open: Arc<SegmentLayout>,
    /// `(1, d_in * d_out)` layout for seeded inputs: a seed is `δ_ab` times
    /// a scalar, so the cut index `a` becomes the incoming index `β`.
    pub seeded: Arc<SegmentLayout>,
}

impl Content {
    /// Lane vectors per content row of the fused factor.
    pub fn factor_row(&self) -> usize {
        self.open.entries().len()
    }

    /// The fused form of an edge of this content: its layout and its cut,
    /// incoming and outgoing dimensions. A seeded step reads `δ_αβ` seeds
    /// (cut and open end of dimension 1, output end `α × β'`); an open-loop
    /// step reads `d_alpha × d_in` per row.
    pub fn fused_shape(
        &self,
        seeded: bool,
        d_alpha: usize,
    ) -> (&SegmentLayout, usize, usize, usize) {
        if seeded {
            (&*self.seeded, 1, 1, self.d_in * self.d_out)
        } else {
            (&*self.open, d_alpha, self.d_in, self.d_out)
        }
    }

    /// The fused segment of an edge of this content on products table
    /// `products` ([`Self::fused_shape`]) and its layout.
    pub fn fused_segment<'a>(
        &'a self,
        seeded: bool,
        d_alpha: usize,
        products: &'a MonomialProductTable,
        rank_out: usize,
    ) -> (super::kernels::Segment<'a>, &'a SegmentLayout) {
        let (layout, cut, incoming, outgoing) = self.fused_shape(seeded, d_alpha);
        (
            super::kernels::Segment::new(cut, incoming, 1, outgoing, products, rank_out),
            layout,
        )
    }
}

/// A seed term `K × conj(A0[component])`, exact: `weight` indexes the
/// program's distinct seed weights ([`LoopProgramV4::seed_weights`]; M-FINAL
/// MF-8G-2 item 4: a term takes eight bytes, a full-colour class has one per
/// Born component).
#[derive(Clone, Debug)]
pub struct SeedTerm {
    pub component: u32,
    pub weight: u32,
}

/// A seed class at one loop order: per observable column its terms.
#[derive(Clone, Debug)]
pub struct Seed {
    pub columns: Vec<Vec<SeedTerm>>,
}

/// A seed key: its combination `Σ_c x_c` of seed classes (indices into
/// `LoopProgramV4::seed_classes`, exact complex `x_c`).
#[derive(Clone, Debug)]
pub struct SeedKey {
    pub classes: Vec<(usize, [Rational; 2])>,
}

#[derive(Clone, Debug)]
pub struct Leaf {
    pub seed: u32,
    /// Exact leaf weight (automorphism, flavour multiplicity, fermion sign):
    /// an index into the program's distinct leaf weights
    /// ([`LoopProgramV4::leaf_weights`]; M-FINAL MF-8G-2 item 4).
    pub weight: u32,
}

/// The distinct leaf weights of a plan's families, each text parsed once.
#[derive(Default)]
struct LeafWeights {
    values: Vec<Rational>,
    /// By text (owned: the family records are dropped as they are loaded).
    index: HashMap<String, u32>,
}

impl LeafWeights {
    fn get(&mut self, text: &str) -> RusticolResult<u32> {
        if let Some(&found) = self.index.get(text) {
            return Ok(found);
        }
        let next = u32::try_from(self.values.len()).map_err(|_| invalid("leaf weights"))?;
        self.values.push(exact(text)?);
        self.index.insert(text.to_owned(), next);
        Ok(next)
    }
}

/// The source of an edge: a leaf seed or the output of an earlier step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Leaf(usize),
    Step(usize),
}

/// One edge of a step: source, fused factor, products table of (source
/// rank, content degree) and row links over object rows `(row, column)`.
#[derive(Clone, Debug)]
pub struct Edge {
    pub source: Source,
    pub factor: usize,
    pub content: usize,
    pub source_rank: usize,
    pub products: usize,
    /// The row links of a fused step's edge. A split step's edges keep none
    /// once its form is chosen ([`release_split_links`]): its parts hold
    /// the links it runs ([`SplitPart::links`]).
    pub links: Vec<super::kernels::RowLink>,
}

/// Release the edges' row links of a step that runs split (M-FINAL MF-8G-2
/// item 4): the split form reads its parts' links only (`trie`, `merged`),
/// which repeat the edges' links per routing term, so a loaded plan holds
/// each split link once. The form choice and the modelled costs have read
/// them already.
fn release_split_links(edges: &mut [Edge], split: &Option<SplitStep>) {
    if split.is_some() {
        for edge in edges {
            edge.links = Vec::new();
        }
    }
}

/// The kernel form of a dressing step (DESIGN.md §5.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    /// `O' += O · X(J)` per edge with the fused factors.
    Fused,
    /// `T += O ⊗ J` per edge, then each vertex tensor once per output row.
    Split,
}

/// How [`LoopProgramV4::load_with`] picks each step's form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormPolicy {
    /// Gate G0's rule (production default).
    Rule,
    /// Every step fused.
    Fused,
    /// Split wherever a step can split (oracle of the split kernels).
    Split,
}

/// Gate G0's per-form step-time model (DESIGN.md §5.4 item 4): `t =
/// per_iteration · iterations + work · lanes / rate`, fitted on the
/// gg→gggg FC program at 16 lanes in the production code generation
/// (`workspace/tmp/g0-real-tries/run2/costmodel.json`, `selection_rule`).
/// Only the ratio of the two forms' times matters.
///
/// Deviation from §5.4 item 4: the rule chooses between fused-structured and
/// split-structured only. G0's third form, fused-blocked
/// (`kernels::fused_edge_blocked`), is not selectable: the fitted rule
/// (11.67 ns per iteration, 1.429 G/s) picks it on 1,470 of 18,712 gg→gggg
/// steps (rank_in ≥ 3) and saves about 1–2 % on them, far below the 15 %
/// that a wave-4 kernel optimisation must measure to be kept.
struct FormModel {
    per_iteration: f64,
    rate: f64,
}

const FUSED_MODEL: FormModel = FormModel {
    per_iteration: 4.51e-9,
    rate: 1.389e9,
};
const SPLIT_MODEL: FormModel = FormModel {
    per_iteration: 0.0,
    rate: 1.276e9,
};
const RULE_LANES: f64 = 16.0;

/// Kernel work of one step in one form: complex multiply-adds per lane and
/// the kernels' inner-loop iterations (the work without the factor of input
/// coefficients), counted as the G0 bench counts them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepCost {
    pub work: u64,
    pub iterations: u64,
}

impl FormModel {
    fn seconds(&self, cost: StepCost) -> f64 {
        self.per_iteration * cost.iterations as f64 + cost.work as f64 * RULE_LANES / self.rate
    }
}

/// The split form of a step: its vertex groups and, per edge, one part per
/// routing term of the edge's content.
#[derive(Clone, Debug)]
pub struct SplitStep {
    pub groups: Vec<SplitGroup>,
    pub parts: Vec<Vec<SplitPart>>,
}

/// One vertex tensor of a split step: the edges whose terms share it
/// accumulate `T = Σ O ⊗ J` into one buffer, and the tensor is applied once
/// per target row.
#[derive(Clone, Debug)]
pub struct SplitGroup {
    pub vertex: usize,
    /// Frame shift of the step's position.
    pub shift: u64,
    /// Index into [`LoopProgramV4::vertex_instances`] (vertex, shift).
    pub instance: usize,
    /// Products table of (step input rank, vertex degree).
    pub products: usize,
    /// Object rows (`row × columns + column`) the group writes.
    pub targets: Vec<u32>,
}

/// One routing term of one edge in a split step.
#[derive(Clone, Debug)]
pub struct SplitPart {
    pub content: usize,
    pub term: usize,
    /// Index into [`LoopProgramV4::currents`] (content, term).
    pub current: usize,
    /// The step group of the term's vertex.
    pub group: usize,
    /// Row links whose `block` is the term row (its current row), packed
    /// and shared by the parts with equal links (`plan/packed.rs`; the
    /// dressing unpacks them per part).
    pub links: SharedLinks,
}

/// The per-row closure of a trace step of a dressed-row plan
/// ([`LoopProgramV4::dressed`]): each object row `r` is traced and added,
/// times the amplitude vector of seed key `key` at the seed-weight column
/// of each observable column of Born row `rows[r]`, into that column.
#[derive(Clone, Debug)]
pub struct RowTrace {
    pub key: u32,
    /// Per object row its Born helicity row.
    pub rows: Vec<u32>,
}

/// One schedule-B step: a dressed trie node, or one cut species of a
/// family accumulator (`trace`).
#[derive(Clone, Debug)]
pub struct Step {
    pub seeded: bool,
    pub trace: Option<usize>,
    /// Helicity rows of the output (objects carry `rows × columns` rows).
    pub rows: usize,
    pub d_alpha: usize,
    pub d_out: usize,
    pub degree: usize,
    pub rank_in: usize,
    pub rank_out: usize,
    pub edges: Vec<Edge>,
    /// Present when the step runs in the split form.
    pub split: Option<SplitStep>,
    /// Modelled kernel work in the fused and (when it can split) split form.
    pub costs: (StepCost, Option<StepCost>),
    /// The physical layout of the output's object rows ([`RowLayout`]):
    /// the identity in a loaded plan, compact in an evaluation's row-pruned
    /// execution copies (`plan::LiveRows`).
    pub layout: RowLayout,
}

impl Step {
    /// Lane vectors per object row of the output.
    pub fn out_row(&self) -> usize {
        self.d_alpha * self.d_out * ncoeff(self.rank_out)
    }

    /// The object rows the output stores physically: `rows × columns` for
    /// the identity layout, the retained rows of a compact one. A compact
    /// step's retained rows are object indices `row × columns + column`
    /// that need not form whole rows, so this is never their count divided
    /// by `columns`.
    pub fn object_rows(&self, columns: usize) -> usize {
        match &self.layout {
            RowLayout::Identity => self.rows * columns,
            RowLayout::Compact { local_to_original } => local_to_original.len(),
        }
    }
}

/// The physical layout of a step's output object rows (Wave B §3.1).
///
/// A loaded plan stores every object row `row × columns + column` of a step
/// ([`RowLayout::Identity`]). An evaluation's row-pruned execution copy
/// (`plan::LiveRows`) writes and reads only the rows its kept links reach,
/// so it stores those rows densely ([`RowLayout::Compact`]): its links'
/// `output`, its consumers' `input`, its split groups' `targets` and a
/// dressed trace step's [`RowTrace::rows`] are rewritten into the local
/// numbering, and `local_to_original` keeps each local row's original
/// object index (ascending). Leaf inputs stay in the seed numbering. The
/// kernels see the same rows with the same values in the same order, so the
/// numerators are bitwise those of the identity layout.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum RowLayout {
    #[default]
    Identity,
    Compact { local_to_original: Box<[u32]> },
}

/// One family: its trie-frame reading `(leg mask, mass id)`, rank, loop
/// orders per accumulator, leaves and steps (children before parents).
#[derive(Clone, Debug)]
pub struct Family {
    pub sequence: Vec<(u64, usize)>,
    pub rank: usize,
    pub orders: Vec<usize>,
    pub leaves: Vec<Leaf>,
    pub steps: Vec<Step>,
    /// Distinct fused factors the fused steps read, ascending.
    pub factors: Vec<usize>,
    /// Distinct vertex instances the split steps read, ascending.
    pub vertices: Vec<usize>,
    /// Distinct split currents the split steps read, ascending.
    pub currents: Vec<usize>,
    /// Dressed-row plans: per step its per-row closure (trace steps only);
    /// empty for seeded plans.
    pub row_traces: Vec<Option<RowTrace>>,
    /// Dressed-row plans: the observable columns the family's trace steps
    /// close into ([`Support`], derived at load and for every row-pruned
    /// copy, never stored); `None`: every column (seeded plans).
    pub support: Option<Arc<Support>>,
    /// What a walk of the family reads besides its steps ([`Walk`]):
    /// derived from the plan's data by the family's first walk and kept
    /// (never stored; outside the loader's derivations and their bound).
    pub walk: WalkCache,
    /// Dressed-row plans: the stored columns that are exact multiples of
    /// another of the same accumulator ([`Dependents`], M-LIT lit-fold
    /// F1d), derived from the plan's exact key vectors by the family's
    /// first reduction and kept (never stored; as [`Walk`]).
    pub dependents: DependentsCache,
}

/// A family's walk data ([`Walk`]), derived by its first walk and kept for
/// the later ones. Whether it is set is the family's evaluation history, not
/// its data: its `Debug` form shows nothing of it, so a loaded program's
/// `Debug` form ([`binary::program_digest`]) is the same before and after
/// a walk.
#[derive(Clone, Default)]
pub struct WalkCache(std::sync::OnceLock<Walk>);

impl WalkCache {
    /// The walk data, derived by `derive` on the first call.
    #[inline]
    pub fn get_or_init(&self, derive: impl FnOnce() -> Walk) -> &Walk {
        self.0.get_or_init(derive)
    }
}

impl std::fmt::Debug for WalkCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("WalkCache")
    }
}

/// A family's dependent columns ([`Dependents`]), derived by its first
/// reduction and kept. Whether it is set is the family's evaluation history,
/// not its data: its `Debug` form shows nothing of it, so a loaded
/// program's `Debug` form (its digest) is the same before and after a
/// reduction.
#[derive(Clone, Default)]
pub struct DependentsCache(std::sync::OnceLock<Dependents>);

impl DependentsCache {
    /// The dependent columns, derived by `derive` on the first call.
    #[inline]
    pub fn get_or_init(&self, derive: impl FnOnce() -> Dependents) -> &Dependents {
        self.0.get_or_init(derive)
    }
}

impl std::fmt::Debug for DependentsCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DependentsCache")
    }
}

/// The dependent columns of a dressed-row family (M-LIT lit-fold F1d): a
/// stored column `o'` of accumulator `k` is `c` times another stored column
/// `o` of the same Born row when every trace step closing into `k` closes
/// the two with key weights in the exact ratio `c` (`U[key][w'] = c
/// U[key][w]` for each of the accumulator's seed keys, the key vectors
/// being exact). Folded chains (`fold`) close an orientation pair into
/// both columns with `U_t + eta U_t'`; the reduction is linear in the
/// numerator, so `o'` is not reduced: its Laurent integrals (re-test,
/// term scale) are `c` (`|c|`) times `o`'s, formed after the reduction.
/// The rule reads the plan's exact key vectors, not the fold: an unfolded
/// family whose keys weight two columns in one exact ratio (u u~ > d d~ h:
/// one key whose colour vector has two entries) has them too.
///
/// Rank r (exact column-space compression): a column whose key vector is a
/// linear combination `Σ_p α_p` of earlier independent ones (the pivots,
/// exact Gaussian elimination over Q[i] in column order with bounded
/// coefficients, [`LoopProgramV4::dependents_of`]) is formed as `Σ_p α_p`
/// times their integrals, when every pivot's column of its Born row is
/// stored; a rank-1 dependent of such a column is formed from the same
/// pivots (`c α_p`). Such a column has one entry per pivot: its formed
/// value is the sum of its entries' (`c` times their pivot's), its term
/// scale and rescue uncertainty the sum of `|c|` times theirs
/// (conservative). Empty for seeded plans and for a family without such
/// columns (every stored column reduced, as before).
#[derive(Clone, Debug, Default)]
pub struct Dependents {
    /// Per accumulator, per observable column whether it is dependent (not
    /// reduced); empty when no accumulator has a dependent column. In
    /// columns, not slots: it holds for the family's row-pruned copies too
    /// (a dependency of every trace step holds for any subset of them).
    pub dependent: Vec<Vec<bool>>,
    /// Per accumulator `(representative, dependent, c)` sorted by
    /// representative column (then dependent), `c` exact `[re, im]`; a
    /// rank-r dependent has one entry per pivot (its representatives).
    pub columns: Vec<Vec<(u32, u32, [Rational; 2])>>,
}

impl Dependents {
    /// Whether no column of the family is dependent.
    pub fn is_empty(&self) -> bool {
        self.dependent.is_empty()
    }

    /// The positions in `columns[k]` of the dependents of representative
    /// column `column` of accumulator `k`.
    pub fn of(&self, k: usize, column: usize) -> std::ops::Range<usize> {
        let list = &self.columns[k];
        let start = list.partition_point(|&(rep, _, _)| (rep as usize) < column);
        let end = list.partition_point(|&(rep, _, _)| (rep as usize) <= column);
        start..end
    }
}

/// The bound on the numerator and denominator bits of a rank-r dependent's
/// exact coefficients ([`LoopProgramV4::dependents_of`]): beyond it the
/// column is reduced.
pub const COMBINATION_BITS: u64 = 256;

/// `a b` over Q[i] (`[re, im]`).
fn complex_mul(a: &[Rational; 2], b: &[Rational; 2]) -> [Rational; 2] {
    [
        &a[0] * &b[0] - &(&a[1] * &b[1]),
        &a[0] * &b[1] + &(&a[1] * &b[0]),
    ]
}

/// `a + b` over Q[i].
fn complex_add(a: &[Rational; 2], b: &[Rational; 2]) -> [Rational; 2] {
    [&a[0] + &b[0], &a[1] + &b[1]]
}

/// `a - b` over Q[i].
fn complex_sub(a: &[Rational; 2], b: &[Rational; 2]) -> [Rational; 2] {
    [&a[0] - &b[0], &a[1] - &b[1]]
}

/// `1 / a` over Q[i] (`a` non-zero).
fn complex_inv(a: &[Rational; 2]) -> [Rational; 2] {
    let norm = &a[0] * &a[0] + &(&a[1] * &a[1]);
    [&a[0] / &norm, &(-a[1].clone()) / &norm]
}

fn complex_is_zero(a: &[Rational; 2]) -> bool {
    a[0].is_zero() && a[1].is_zero()
}

/// The largest numerator or denominator bit count of `a`'s parts.
fn complex_bits(a: &[Rational; 2]) -> u64 {
    a.iter()
        .flat_map(|x| [x.numerator_ref(), x.denominator_ref()])
        .map(|n| n.significant_bits())
        .max()
        .unwrap_or(0)
}

/// What a family walk reads besides its steps (lit-dress: derived from the
/// plan's data once per family or row-pruned copy, by its first walk, so no
/// later walk recomputes it): per step the rows its output zeroes
/// ([`super::dress::written_rows`]) and per trace step the rows it closes
/// ([`TraceRows`]).
#[derive(Clone, Debug, Default)]
pub struct Walk {
    pub written: Vec<Option<Vec<bool>>>,
    pub traces: Vec<Option<TraceRows>>,
}

/// The rows a trace step closes: the traced object rows some link writes,
/// ascending (every other row's trace is an exact zero, which no closure
/// adds), and for a fused step whose every edge has a diagonal schedule
/// (lit-dress lever A) how it forms their diagonals ([`DiagonalLinks`]).
#[derive(Clone, Debug, Default)]
pub struct TraceRows {
    pub closed: Vec<u32>,
    pub diagonal: Option<DiagonalLinks>,
}

/// A diagonal trace step's edges and links (lit-dress lever A).
#[derive(Clone, Debug, Default)]
pub struct DiagonalLinks {
    /// Per edge its diagonal schedule ([`LoopProgramV4::diagonal_schedule`]).
    pub schedules: Vec<u32>,
    /// Per edge its input and fused factor row lengths, in lane vectors.
    pub shapes: Vec<(usize, usize)>,
    /// Per closed row `i` its links `links[starts[i]..starts[i + 1]]`, as
    /// (edge, link) in edge then link order.
    pub starts: Vec<u32>,
    pub links: Vec<(u32, u32)>,
}

/// The support of a dressed-row family's accumulators (lit-dress lever D):
/// the observable columns `(Born row, colour class)` some trace step of the
/// family closes a row with a link into (the non-zero key weights of
/// [`KeyColumns`] on the Born rows of those rows). Every other column of the
/// family is an exact zero, so its accumulators store these columns only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Support {
    /// The stored columns, ascending.
    pub columns: Vec<u32>,
    /// Per observable column its slot in `columns`, or `u32::MAX`.
    pub slots: Vec<u32>,
}

impl Support {
    /// The support of `family` in a dressed-row plan of `columns`
    /// observable columns closing through `key_columns`.
    pub fn of(family: &Family, key_columns: &[KeyColumns], columns: usize) -> Self {
        let mut stored = vec![false; columns];
        for (step, trace) in family.steps.iter().zip(&family.row_traces) {
            let Some(trace) = trace else {
                continue;
            };
            let mut reached = vec![false; trace.rows.len()];
            match &step.split {
                None => {
                    for link in step.edges.iter().flat_map(|edge| &edge.links) {
                        if let Some(row) = reached.get_mut(link.output as usize) {
                            *row = true;
                        }
                    }
                }
                Some(split) => {
                    for link in split
                        .parts
                        .iter()
                        .flatten()
                        .flat_map(|part| part.links.iter())
                    {
                        if let Some(row) = reached.get_mut(link.output as usize) {
                            *row = true;
                        }
                    }
                }
            }
            let keys = &key_columns[trace.key as usize];
            for (&h, _) in trace.rows.iter().zip(&reached).filter(|(_, r)| **r) {
                for &(o, _) in keys.row(h as usize) {
                    stored[o as usize] = true;
                }
            }
        }
        let mut slots = vec![u32::MAX; columns];
        let mut kept = Vec::new();
        for (o, _) in stored.iter().enumerate().filter(|(_, s)| **s) {
            slots[o] = u32::try_from(kept.len()).expect("columns exceed u32");
            kept.push(u32::try_from(o).expect("columns exceed u32"));
        }
        Self {
            columns: kept,
            slots,
        }
    }
}

impl Family {
    pub fn propagators(&self) -> usize {
        self.sequence.len()
    }

    /// Cumulative leg masks `V_1..V_N` of the frame shifts.
    pub fn shift_masks(&self) -> Vec<u64> {
        let mut total = 0;
        self.sequence
            .iter()
            .map(|&(mask, _)| {
                total |= mask;
                total
            })
            .collect()
    }
}

/// A closure of a schedule-F state into a family accumulator.
#[derive(Clone, Debug)]
pub struct Closure {
    pub family: usize,
    pub accumulator: usize,
    pub seed: usize,
    pub weight: Rational,
    /// Born row of each state row (`None`: no seed row).
    pub rows: Vec<Option<usize>>,
    /// `q = sign q' - V(mask)` into the family's trie frame.
    pub relabel: Option<(i8, u64)>,
}

/// One schedule-F state: dressing of its parent (or the unit seed) by one
/// content, with helicity-explicit rows of the attached legs.
#[derive(Clone, Debug)]
pub struct State {
    pub parent: Option<usize>,
    pub factor: usize,
    pub content: usize,
    pub seeded: bool,
    pub rows: usize,
    pub d_alpha: usize,
    pub d_out: usize,
    pub source_rank: usize,
    pub rank: usize,
    pub products: usize,
    pub links: Vec<super::kernels::RowLink>,
    pub closures: Vec<Closure>,
    pub children: usize,
}

impl State {
    pub fn out_row(&self) -> usize {
        self.d_alpha * self.d_out * ncoeff(self.rank)
    }
}

/// A schedule-M entry: the seed of one colour ordering read from the cut,
/// times its exact complex weight (leaf weight, primitive sign, class ratio).
#[derive(Clone, Debug)]
pub struct Entry {
    pub seed: usize,
    pub weight: [Rational; 2],
}

/// The closure of a full schedule-M state into a family accumulator, in the
/// family's frame map `variant` ([`Merged::variants`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MergedClosure {
    pub family: usize,
    pub accumulator: usize,
    pub variant: usize,
}

/// One schedule-M state: a dressing step whose edges read entries
/// ([`Source::Leaf`]) or earlier states ([`Source::Step`]), each with an
/// optional exact weight (index into [`Merged::weights`]).
#[derive(Clone, Debug)]
pub struct MergedState {
    pub step: Step,
    pub weights: Vec<Option<usize>>,
    pub closure: Option<MergedClosure>,
    /// Edges that read this state's output.
    pub readers: usize,
}

/// Schedule M: the planar state graph of the certified families
/// (`loops.v2.merged`), states in execution order, chunk by chunk.
#[derive(Clone, Debug)]
pub struct Merged {
    /// Families dressed by M (ascending); the others run schedule B.
    pub families: Vec<usize>,
    pub entries: Vec<Entry>,
    pub states: Vec<MergedState>,
    /// End (exclusive) of every chunk; no edge crosses a chunk boundary.
    pub chunks: Vec<usize>,
    /// Distinct exact edge weights.
    pub weights: Vec<[Rational; 2]>,
    /// Per family, the distinct frame maps of its closures (`None`: the
    /// trie frame itself).
    pub variants: Vec<Vec<Option<(i8, u64)>>>,
    /// Per family, the last chunk that closes into it.
    pub last_chunk: Vec<Option<usize>>,
    /// Per chunk, its parallel layout.
    pub layout: Vec<ChunkLayout>,
}

/// The parallel layout of one schedule-M chunk: its seeded states, which
/// read entries only, and the groups of its other states. A group reads
/// seeded states of its chunk and states of its own group, so the seeded
/// states run first and the groups after them, independently. Indices are
/// ascending (execution order) within the head and within each group;
/// groups are ordered by their first state.
#[derive(Clone, Debug, Default)]
pub struct ChunkLayout {
    pub head: Vec<usize>,
    pub groups: Vec<Vec<usize>>,
}

impl ChunkLayout {
    /// The layout of the states `range` (no edge leaves the range).
    fn of(states: &[MergedState], range: std::ops::Range<usize>) -> Self {
        let start = range.start;
        let mut parent: Vec<usize> = (0..range.len()).collect();
        fn root(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }
        let mut layout = Self::default();
        for s in range.clone() {
            let step = &states[s].step;
            if step.seeded {
                layout.head.push(s);
                continue;
            }
            for edge in &step.edges {
                if let Source::Step(p) = edge.source
                    && !states[p].step.seeded
                {
                    let (a, b) = (root(&mut parent, s - start), root(&mut parent, p - start));
                    parent[a.max(b)] = a.min(b);
                }
            }
        }
        let mut group_of: HashMap<usize, usize> = HashMap::new();
        for s in range {
            if states[s].step.seeded {
                continue;
            }
            let r = root(&mut parent, s - start);
            let next = layout.groups.len();
            let g = *group_of.entry(r).or_insert(next);
            if g == next {
                layout.groups.push(Vec::new());
            }
            layout.groups[g].push(s);
        }
        layout
    }
}

impl Merged {
    /// The states of chunk `k`.
    pub fn chunk(&self, k: usize) -> std::ops::Range<usize> {
        let start = if k == 0 { 0 } else { self.chunks[k - 1] };
        start..self.chunks[k]
    }

    /// Inputs read by the states of chunks `chunks`.
    pub fn reads(&self, chunks: std::ops::Range<usize>) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        let mut factors = BTreeSet::new();
        let mut vertices = BTreeSet::new();
        let mut currents = BTreeSet::new();
        for k in chunks {
            for state in &self.states[self.chunk(k)] {
                let step = &state.step;
                match &step.split {
                    None => factors.extend(step.edges.iter().map(|edge| edge.factor)),
                    Some(split) => {
                        vertices.extend(split.groups.iter().map(|group| group.instance));
                        currents.extend(split.parts.iter().flatten().map(|part| part.current));
                    }
                }
            }
        }
        (
            factors.into_iter().collect(),
            vertices.into_iter().collect(),
            currents.into_iter().collect(),
        )
    }
}

/// A validated plan v4 with its derived executor tables.
#[derive(Debug)]
pub struct LoopProgramV4 {
    pub legs: usize,
    /// Born helicity rows (seed rows).
    pub rows: usize,
    /// Per leg its sorted helicities: the Born rows are their Cartesian product
    /// (last leg fastest).
    pub helicities: Vec<Vec<i32>>,
    /// Observable columns (per squared-order sector and observable).
    pub columns: usize,
    /// The Born helicity rows each column seeds.
    pub column_rows: ColumnRows,
    /// The seed-weight column of each observable column (an index into
    /// every `Seed::columns`).
    pub column_weights: Vec<usize>,
    pub average: u64,
    pub born_components: usize,
    pub constants: usize,
    pub masses: usize,
    pub block_rows: Vec<usize>,
    pub kernels: Vec<Kernel>,
    pub contents: Vec<Content>,
    pub factors: Vec<(usize, u64)>,
    pub vertices: Vec<Vertex>,
    /// Split vertex tensors at a frame shift: (vertex, shift mask).
    pub vertex_instances: Vec<(usize, u64)>,
    /// Block currents of the split form: (content, term), one row of `width`
    /// components per term row.
    pub currents: Vec<(usize, usize)>,
    pub seed_classes: Vec<Seed>,
    /// The distinct exact weights of the seed classes' terms.
    pub seed_weights: Vec<[Rational; 2]>,
    pub seeds: Vec<SeedKey>,
    pub families: Vec<Family>,
    /// The distinct exact weights of the families' leaves.
    pub leaf_weights: Vec<Rational>,
    pub forward: Option<Vec<State>>,
    pub merged: Option<Merged>,
    pub products: Vec<MonomialProductTable>,
    /// Loop orders labels used by the families (indices as exported).
    pub order_count: usize,
    /// The rows of the chunk inputs schedule B reads, when the live-row
    /// pruning restricts them (`plan/live.rs`); `None`: every row.
    pub read_rows: Option<ReadRows>,
    /// Amplitude mode ([`AMPLITUDE_PLAN_SCHEMA`]): the executor sums the
    /// families into the loop amplitude per (loop order, column) instead of
    /// the bare interference (`loop_execution::v2`).
    pub amplitude: bool,
    /// Dressed-leg rows (route R2, [`PlanFile::dressed`]): the leaves seed
    /// one row and one object column, the steps' rows grow with the dressed
    /// legs, and the trace steps close per row ([`RowTrace`]).
    pub dressed: bool,
    /// Dressed-row plans: per seed key its amplitude vector per seed-weight
    /// column, `Σ_c x_c Σ K[c, ·]` on the one unit Born component (the value
    /// a route-R1 seed takes on its row); empty for other plans.
    pub key_vectors: Vec<Vec<[Rational; 2]>>,
    /// Dressed-row plans: per Born row its observable columns and their
    /// seed-weight columns `(o, w)` (the route-R1 columns of the row); empty
    /// for other plans.
    pub row_columns: Vec<Vec<(usize, usize)>>,
    /// Dressed-row plans: per seed key, per Born row, the `(o, w)` of
    /// `row_columns` whose amplitude-vector weight `key_vectors[key][w]` is
    /// not exactly zero (lit-dress lever C1: the closure skips the exact
    /// zeros; derived at load from the key vectors, which may hold any
    /// number of non-zero weights); empty for other plans.
    pub key_columns: Vec<KeyColumns>,
    /// The output-stationary schedules of the fused dressing edges
    /// (derived at load, never stored: [`Gathers`]).
    pub gathers: Gathers,
}

/// One seed key's closure columns per Born row ([`LoopProgramV4::key_columns`]),
/// row major: Born row `h` closes into `pairs[starts[h]..starts[h + 1]]`.
#[derive(Clone, Debug, Default)]
pub struct KeyColumns {
    starts: Vec<u32>,
    pairs: Vec<(u32, u32)>,
}

impl KeyColumns {
    /// The `(o, w)` of `row_columns` with a non-zero weight in `vector`.
    pub fn new(vector: &[[Rational; 2]], row_columns: &[Vec<(usize, usize)>]) -> Self {
        let index = |value: usize| u32::try_from(value).expect("closure columns exceed u32");
        let mut starts = Vec::with_capacity(row_columns.len() + 1);
        let mut pairs = Vec::new();
        starts.push(0);
        for columns in row_columns {
            for &(o, w) in columns {
                if !(vector[w][0].is_zero() && vector[w][1].is_zero()) {
                    pairs.push((index(o), index(w)));
                }
            }
            starts.push(index(pairs.len()));
        }
        Self { starts, pairs }
    }

    /// The closure columns `(o, w)` of Born row `h`.
    #[inline]
    pub fn row(&self, h: usize) -> &[(u32, u32)] {
        &self.pairs[self.starts[h] as usize..self.starts[h + 1] as usize]
    }
}

impl LoopProgramV4 {
    /// The accumulator support of `family` ([`Support`]; `None` outside
    /// dressed-row plans: every column).
    pub fn support_of(&self, family: &Family) -> Option<Arc<Support>> {
        self.dressed
            .then(|| Arc::new(Support::of(family, &self.key_columns, self.columns)))
    }

    /// The dependent columns of `family` ([`Dependents`]): from the exact
    /// key vectors of its trace steps per accumulator, on its support; empty
    /// outside dressed-row plans.
    pub fn dependents_of(&self, family: &Family) -> Dependents {
        let Some(support) = family.support.as_deref().filter(|_| self.dressed) else {
            return Dependents::default();
        };
        let zero = |z: &[Rational; 2]| z[0].is_zero() && z[1].is_zero();
        let width = self.key_vectors.first().map_or(0, Vec::len);
        let mut keys: Vec<Vec<u32>> = vec![Vec::new(); family.orders.len()];
        for (step, trace) in family.steps.iter().zip(&family.row_traces) {
            if let (Some(k), Some(trace)) = (step.trace, trace) {
                keys[k].push(trace.key);
            }
        }
        let mut columns = Vec::with_capacity(keys.len());
        for mut keys in keys {
            keys.sort_unstable();
            keys.dedup();
            // Weight columns grouped by the keys weighting them (a column can
            // only be a multiple of one with the same keys), in column order.
            let mut groups: BTreeMap<Vec<u32>, Vec<usize>> = BTreeMap::new();
            for w in 0..width {
                let weighting: Vec<u32> = keys
                    .iter()
                    .copied()
                    .filter(|&key| !zero(&self.key_vectors[key as usize][w]))
                    .collect();
                if !weighting.is_empty() {
                    groups.entry(weighting).or_default().push(w);
                }
            }
            let mut representative: Vec<Option<(usize, [Rational; 2])>> = vec![None; width];
            for (weighting, ws) in &groups {
                let mut kept: Vec<usize> = Vec::new();
                for &w in ws {
                    match kept
                        .iter()
                        .find_map(|&r| self.key_ratio(weighting, w, r).map(|c| (r, c)))
                    {
                        Some(found) => representative[w] = Some(found),
                        None => kept.push(w),
                    }
                }
            }
            // Rank r: the columns without a representative, eliminated over
            // Q[i] in column order ([`Self::combinations`]).
            let kept: Vec<usize> = groups
                .values()
                .flatten()
                .copied()
                .filter(|&w| representative[w].is_none())
                .collect::<BTreeSet<usize>>()
                .into_iter()
                .collect();
            let combination = self.combinations(&keys, &kept, &representative, width);
            let index = |v: usize| u32::try_from(v).expect("columns exceed u32");
            let stored = |column: usize| support.slots[column] != u32::MAX;
            let mut found = Vec::new();
            for row in &self.row_columns {
                let mut of_weight = vec![usize::MAX; width];
                for &(o, w) in row {
                    of_weight[w] = o;
                }
                let column_of =
                    |w: usize| Some(of_weight[w]).filter(|&o| o != usize::MAX && stored(o));
                // The columns of this row a combination of `w` reads (its
                // pivots'), when each is stored here: else `w` is reduced in
                // this row.
                let formed = |w: usize| -> Option<Vec<(usize, &[Rational; 2])>> {
                    combination[w]
                        .as_ref()?
                        .iter()
                        .map(|(p, a)| column_of(*p).map(|o| (o, a)))
                        .collect()
                };
                for &(o, w) in row {
                    if !stored(o) {
                        continue;
                    }
                    if let Some((r, c)) = &representative[w] {
                        let Some(rep) = column_of(*r) else {
                            continue;
                        };
                        match formed(*r) {
                            // The representative is a combination here: `c`
                            // times it, from its pivots.
                            Some(terms) => {
                                for (pivot, a) in terms {
                                    found.push((index(pivot), index(o), complex_mul(c, a)));
                                }
                            }
                            None => found.push((index(rep), index(o), c.clone())),
                        }
                    } else if let Some(terms) = formed(w) {
                        for (pivot, a) in terms {
                            found.push((index(pivot), index(o), a.clone()));
                        }
                    }
                }
            }
            found.sort_by_key(|&(rep, dependent, _)| (rep, dependent));
            columns.push(found);
        }
        if columns.iter().all(Vec::is_empty) {
            return Dependents::default();
        }
        let dependent = columns
            .iter()
            .map(|found| {
                let mut dependent = vec![false; self.columns];
                for &(_, o, _) in found {
                    dependent[o as usize] = true;
                }
                dependent
            })
            .collect();
        Dependents { dependent, columns }
    }

    /// The rank-r dependents of one accumulator (exact column-space
    /// compression): per weight column `w` of `kept` (the columns without a
    /// rank-1 representative, ascending), `Some(α)` when its key vector
    /// `v_w = (U[key][w])_key` is `Σ_p α_p v_p` over the pivots `p` before
    /// it (the earlier kept columns independent of their predecessors),
    /// from an exact Gaussian elimination over Q[i] in column order (the
    /// pivots' vectors kept in reduced row echelon form). A combination is
    /// taken only when every `α_p` (and `c α_p` for each rank-1 dependent
    /// of `w`, formed from the same pivots) has numerator and denominator
    /// within [`COMBINATION_BITS`]; else `w` is reduced (not a pivot: no
    /// column reads it). Once an echelon entry exceeds four times that, the
    /// rest of `kept` is reduced (the elimination stops). `None` for every
    /// other column.
    fn combinations(
        &self,
        keys: &[u32],
        kept: &[usize],
        representative: &[Option<(usize, [Rational; 2])>],
        width: usize,
    ) -> Vec<Option<Vec<(usize, [Rational; 2])>>> {
        struct Echelon {
            position: usize,
            vector: Vec<[Rational; 2]>,
            /// Per pivot (in `pivots` order) its coefficient in `vector`.
            combination: Vec<[Rational; 2]>,
        }
        let zero = || [Rational::from(0), Rational::from(0)];
        let mut out: Vec<Option<Vec<(usize, [Rational; 2])>>> = vec![None; width];
        let mut pivots: Vec<usize> = Vec::new();
        let mut basis: Vec<Echelon> = Vec::new();
        for &w in kept {
            let mut rest: Vec<[Rational; 2]> = keys
                .iter()
                .map(|&key| self.key_vectors[key as usize][w].clone())
                .collect();
            let mut alpha: Vec<[Rational; 2]> = vec![zero(); pivots.len()];
            for b in &basis {
                let f = rest[b.position].clone();
                if complex_is_zero(&f) {
                    continue;
                }
                for (x, y) in rest.iter_mut().zip(&b.vector) {
                    *x = complex_sub(x, &complex_mul(&f, y));
                }
                for (a, y) in alpha.iter_mut().zip(&b.combination) {
                    *a = complex_add(a, &complex_mul(&f, y));
                }
            }
            match rest.iter().position(|x| !complex_is_zero(x)) {
                None => {
                    let within = |z: &[Rational; 2]| complex_bits(z) <= COMBINATION_BITS;
                    let dependents_within = representative.iter().flatten().all(|(r, c)| {
                        *r != w || alpha.iter().all(|a| within(&complex_mul(c, a)))
                    });
                    if alpha.iter().all(within) && dependents_within {
                        out[w] = Some(
                            pivots
                                .iter()
                                .zip(alpha)
                                .filter(|(_, a)| !complex_is_zero(a))
                                .map(|(&p, a)| (p, a))
                                .collect(),
                        );
                    }
                }
                Some(position) => {
                    let scale = complex_inv(&rest[position]);
                    let vector: Vec<[Rational; 2]> =
                        rest.iter().map(|x| complex_mul(x, &scale)).collect();
                    let mut combination: Vec<[Rational; 2]> = alpha
                        .iter()
                        .map(|a| complex_sub(&zero(), &complex_mul(a, &scale)))
                        .collect();
                    combination.push(scale);
                    for b in &mut basis {
                        b.combination.push(zero());
                        let g = b.vector[position].clone();
                        if complex_is_zero(&g) {
                            continue;
                        }
                        for (x, y) in b.vector.iter_mut().zip(&vector) {
                            *x = complex_sub(x, &complex_mul(&g, y));
                        }
                        for (x, y) in b.combination.iter_mut().zip(&combination) {
                            *x = complex_sub(x, &complex_mul(&g, y));
                        }
                    }
                    pivots.push(w);
                    basis.push(Echelon {
                        position,
                        vector,
                        combination,
                    });
                    let bounded = basis.iter().all(|b| {
                        b.vector
                            .iter()
                            .chain(&b.combination)
                            .all(|z| complex_bits(z) <= 4 * COMBINATION_BITS)
                    });
                    if !bounded {
                        break;
                    }
                }
            }
        }
        out
    }

    /// `c` with `U[key][w] = c U[key][r]` for every key of `keys` (each
    /// weighting both columns), exact; `None` when the ratio varies.
    fn key_ratio(&self, keys: &[u32], w: usize, r: usize) -> Option<[Rational; 2]> {
        let vector = |key: u32| &self.key_vectors[key as usize];
        let (first, rest) = keys.split_first()?;
        let [a, b] = &vector(*first)[w];
        let [x, y] = &vector(*first)[r];
        let norm = x.clone() * x + y.clone() * y;
        let c = [
            (a.clone() * x + b.clone() * y) / &norm,
            (b.clone() * x - a.clone() * y) / &norm,
        ];
        rest.iter()
            .all(|&key| {
                let [a, b] = &vector(key)[w];
                let [x, y] = &vector(key)[r];
                *a == c[0].clone() * x - c[1].clone() * y
                    && *b == c[0].clone() * y + c[1].clone() * x
            })
            .then_some(c)
    }

    /// Derive every family's accumulator support (at load).
    fn set_supports(&mut self) {
        let supports: Vec<_> = self.families.iter().map(|f| self.support_of(f)).collect();
        for (family, support) in self.families.iter_mut().zip(supports) {
            family.support = support;
        }
    }

    /// The walk data of `family` ([`Walk`]): its steps' written rows and
    /// its trace steps' closed rows, from the plan's data only.
    pub fn walk_of(&self, family: &Family) -> Walk {
        let columns = self.object_columns();
        let index = |value: usize| u32::try_from(value).expect("trace links exceed u32");
        let traces = family
            .steps
            .iter()
            .enumerate()
            .map(|(s, step)| {
                step.trace?;
                let traced = family
                    .row_traces
                    .get(s)
                    .and_then(Option::as_ref)
                    .map_or(columns, |trace| trace.rows.len());
                let mut reached = vec![false; traced];
                let mut reach = |output: u32| {
                    if let Some(row) = reached.get_mut(output as usize) {
                        *row = true;
                    }
                };
                match &step.split {
                    None => step
                        .edges
                        .iter()
                        .flat_map(|edge| &edge.links)
                        .for_each(|link| reach(link.output)),
                    Some(split) => split
                        .parts
                        .iter()
                        .flatten()
                        .flat_map(|part| part.links.iter())
                        .for_each(|link| reach(link.output)),
                }
                let closed: Vec<u32> = (0..traced).filter(|&r| reached[r]).map(index).collect();
                let schedules: Option<Vec<u32>> = step
                    .split
                    .is_none()
                    .then(|| {
                        step.edges
                            .iter()
                            .map(|edge| {
                                (self.contents[edge.content].d_out == step.d_out)
                                    .then(|| {
                                        self.gathers.diagonals.get(&(
                                            edge.content,
                                            edge.products,
                                            step.seeded,
                                            step.d_alpha,
                                        ))
                                    })
                                    .flatten()
                                    .map(|&id| index(id))
                            })
                            .collect()
                    })
                    .flatten();
                let diagonal = schedules.map(|schedules| {
                    let shapes = step
                        .edges
                        .iter()
                        .map(|edge| {
                            let content = &self.contents[edge.content];
                            let (segment, _layout) = content.fused_segment(
                                step.seeded,
                                step.d_alpha,
                                &self.products[edge.products],
                                step.rank_out,
                            );
                            (segment.input_row_len(), content.factor_row())
                        })
                        .collect();
                    // The links into each closed row, in edge then link
                    // order (the order `fused_edge_gathered` adds them).
                    let mut slot = vec![u32::MAX; traced];
                    for (i, &r) in closed.iter().enumerate() {
                        slot[r as usize] = index(i);
                    }
                    let mut starts = vec![0u32; closed.len() + 1];
                    for link in step.edges.iter().flat_map(|edge| &edge.links) {
                        if let Some(&i) = slot.get(link.output as usize) {
                            starts[i as usize + 1] += 1;
                        }
                    }
                    for i in 0..closed.len() {
                        starts[i + 1] += starts[i];
                    }
                    let mut next = starts.clone();
                    let mut links = vec![(0u32, 0u32); starts[closed.len()] as usize];
                    for (e, edge) in step.edges.iter().enumerate() {
                        for (l, link) in edge.links.iter().enumerate() {
                            if let Some(&i) = slot.get(link.output as usize) {
                                links[next[i as usize] as usize] = (index(e), index(l));
                                next[i as usize] += 1;
                            }
                        }
                    }
                    DiagonalLinks {
                        schedules,
                        shapes,
                        starts,
                        links,
                    }
                });
                Some(TraceRows { closed, diagonal })
            })
            .collect();
        Walk {
            written: super::dress::written_rows(family, columns),
            traces,
        }
    }

    /// The diagonal schedule `id` of a [`DiagonalLinks`].
    #[inline]
    pub fn diagonal_schedule(&self, id: u32) -> &super::kernels::DiagonalSchedule {
        &self.gathers.diagonal_schedules[id as usize]
    }

    /// The observable columns an open-loop object carries per row: one in a
    /// dressed-row plan (its trace steps spread the rows over the columns),
    /// else every observable column.
    pub fn object_columns(&self) -> usize {
        if self.dressed { 1 } else { self.columns }
    }

    /// The gather schedule of a fused edge of content `content` on products
    /// table `products` (`None`: the edge runs [`super::kernels::fused_edge`]).
    #[inline]
    pub fn gather(
        &self,
        content: usize,
        products: usize,
        seeded: bool,
    ) -> Option<&super::kernels::GatherSchedule> {
        self.gathers.get(content, products, seeded)
    }

    /// The gather schedule of a split vertex `vertex` on products table
    /// `products` (`None`: the vertex runs [`super::kernels::split_vertex`]).
    #[inline]
    pub fn vertex_gather(
        &self,
        vertex: usize,
        products: usize,
        seeded: bool,
    ) -> Option<&super::kernels::GatherSchedule> {
        self.gathers
            .vertex_gathers
            .get(&(vertex, products, seeded))
            .map(|&id| &self.gathers.vertex_schedules[id])
    }

    /// The diagonal schedule of a fused trace step's edge of content
    /// `content` on products table `products` with `d_alpha` cut indices
    /// (lit-dress lever A; `None`: the step forms its whole output).
    #[inline]
    pub fn diagonal(
        &self,
        content: usize,
        products: usize,
        seeded: bool,
        d_alpha: usize,
    ) -> Option<&super::kernels::DiagonalSchedule> {
        self.gathers
            .diagonals
            .get(&(content, products, seeded, d_alpha))
            .map(|&id| &self.gathers.diagonal_schedules[id])
    }
}

/// The output-stationary schedules ([`super::kernels::GatherSchedule`]) of
/// the fused dressing edges a loaded plan runs (schedule B's fused steps,
/// schedule F's states and schedule M's fused steps), one per distinct
/// (content, products table, seeded) and only where an output coefficient
/// receives more than one term: a property of the plan's data, decided once
/// at load. The schedules change the order of loads and stores only, never a
/// value; they are derived, so stored plans are unchanged.
///
/// The fused trace steps of schedule B also get the diagonal of their
/// edges' segments ([`super::kernels::DiagonalSchedule`], lit-dress lever
/// A), one per distinct (content, products table, seeded, cut indices): a
/// trace step forms only the diagonal its trace reads.
#[derive(Clone, Debug, Default)]
pub struct Gathers {
    products: usize,
    /// Per `(content * products + table) * 2 + seeded`, the schedule index
    /// plus one (0: none).
    index: Vec<u32>,
    schedules: Vec<super::kernels::GatherSchedule>,
    /// Per `(content, products table, seeded, d_alpha)` of a fused trace
    /// step's edge, its index in `diagonal_schedules`. Ordered: the `Debug`
    /// form of a loaded program ([`binary::program_digest`]) must be a
    /// function of the plan alone, and a `HashMap` would print its entries
    /// in its per-instance random order (two loads of one plan, by one
    /// reader or by both, then digested differently). Read only by
    /// [`LoopProgramV4::walk_of`], once per family, and by
    /// [`LoopProgramV4::diagonal`].
    diagonals: BTreeMap<(usize, usize, bool, usize), usize>,
    diagonal_schedules: Vec<super::kernels::DiagonalSchedule>,
    /// Per `(vertex, products table, seeded)` of a split step's vertex group,
    /// its index in `vertex_schedules` (ordered for canonical `Debug`).
    vertex_gathers: BTreeMap<(usize, usize, bool), usize>,
    vertex_schedules: Vec<super::kernels::GatherSchedule>,
}

impl Gathers {
    /// The schedules of every fused edge and split vertex of `program`.
    fn build(program: &LoopProgramV4) -> Self {
        let products = program.products.len();
        let mut gathers = Self {
            products,
            index: vec![0; program.contents.len() * products * 2],
            schedules: Vec::new(),
            diagonals: BTreeMap::new(),
            diagonal_schedules: Vec::new(),
            vertex_gathers: BTreeMap::new(),
            vertex_schedules: Vec::new(),
        };
        let mut used = BTreeSet::new();
        let mut used_vertices = BTreeSet::new();
        let collect_step = |step: &Step,
                            used: &mut BTreeSet<(usize, usize, bool)>,
                            used_vertices: &mut BTreeSet<(usize, usize, bool)>| {
            match &step.split {
                None => {
                    for edge in &step.edges {
                        used.insert((edge.content, edge.products, step.seeded));
                    }
                }
                Some(split) => {
                    for group in &split.groups {
                        used_vertices.insert((group.vertex, group.products, step.seeded));
                    }
                }
            }
        };
        for family in &program.families {
            for step in &family.steps {
                collect_step(step, &mut used, &mut used_vertices);
            }
        }
        if let Some(merged) = &program.merged {
            for state in &merged.states {
                collect_step(&state.step, &mut used, &mut used_vertices);
            }
        }
        for state in program.forward.iter().flatten() {
            used.insert((state.content, state.products, state.seeded));
        }
        for (content, table, seeded) in used {
            let layout = if seeded {
                &program.contents[content].seeded
            } else {
                &program.contents[content].open
            };
            let products = &program.products[table];
            if let Some(schedule) = super::kernels::GatherSchedule::new(layout, products) {
                gathers.schedules.push(schedule);
                let slot = gathers.slot(content, table, seeded);
                gathers.index[slot] =
                    u32::try_from(gathers.schedules.len()).expect("gather schedules exceed u32");
            }
        }
        for (vertex, table, seeded) in used_vertices {
            let layout = if seeded {
                &program.vertices[vertex].seeded
            } else {
                &program.vertices[vertex].open
            };
            let products = &program.products[table];
            if let Some(schedule) = super::kernels::GatherSchedule::new(layout, products) {
                gathers
                    .vertex_gathers
                    .insert((vertex, table, seeded), gathers.vertex_schedules.len());
                gathers.vertex_schedules.push(schedule);
            }
        }
        // The diagonals of schedule B's fused trace steps (the row-pruned
        // copies of `plan/live.rs` keep their steps' edges, so they read
        // these too).
        let mut traced = BTreeSet::new();
        for family in &program.families {
            for step in family
                .steps
                .iter()
                .filter(|s| s.trace.is_some() && s.split.is_none())
            {
                for edge in &step.edges {
                    traced.insert((edge.content, edge.products, step.seeded, step.d_alpha));
                }
            }
        }
        for (content, table, seeded, d_alpha) in traced {
            let content_ = &program.contents[content];
            let (layout, cut, incoming, _outgoing) = content_.fused_shape(seeded, d_alpha);
            if let Some(schedule) = super::kernels::DiagonalSchedule::new(
                layout,
                &program.products[table],
                cut,
                incoming,
                d_alpha,
                content_.d_out,
            ) {
                gathers.diagonals.insert(
                    (content, table, seeded, d_alpha),
                    gathers.diagonal_schedules.len(),
                );
                gathers.diagonal_schedules.push(schedule);
            }
        }
        gathers
    }

    fn slot(&self, content: usize, products: usize, seeded: bool) -> usize {
        (content * self.products + products) * 2 + usize::from(seeded)
    }

    #[inline]
    fn get(
        &self,
        content: usize,
        products: usize,
        seeded: bool,
    ) -> Option<&super::kernels::GatherSchedule> {
        match self.index.get(self.slot(content, products, seeded)) {
            Some(&id) if id > 0 => Some(&self.schedules[id as usize - 1]),
            _ => None,
        }
    }
}

/// The rows of the chunk inputs schedule B reads (`plan/live.rs`): the
/// builders leave the others zero.
#[derive(Clone, Debug)]
pub struct ReadRows {
    /// Per fused factor, per content row.
    pub factors: Vec<Vec<bool>>,
    /// Per split current, per term row.
    pub currents: Vec<Vec<bool>>,
}

/// The compact chunk-input slabs of an evaluation's row liveness (Wave B
/// §3.2, `plan::LiveRows`): a fused factor or split current that only the
/// liveness's row-pruned execution copies read is built on the rows they
/// read only ([`ReadRows`]), stored densely in ascending original order, and
/// the copies' links address it by that local row (`link.block`). An input
/// a whole family (the loaded plan's, whose links stay in the original
/// numbering) also reads keeps the full layout, as does one whose every
/// row is read.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompactInputs {
    /// Per fused factor, its stored content rows when compact (`None`: the
    /// full layout).
    pub factors: Vec<Option<u32>>,
    /// Per split current, its stored term rows when compact.
    pub currents: Vec<Option<u32>>,
    /// Per compact fused factor, the local row of each original content
    /// row ([`Self::local_rows`] of its read rows), formed once for every
    /// build of the factor (empty: formed per build).
    pub factor_rows: Vec<Option<Vec<u32>>>,
    /// Per compact split current, the local row of each original term row.
    pub current_rows: Vec<Option<Vec<u32>>>,
}

impl CompactInputs {
    /// Whether no input is compact.
    pub fn is_empty(&self) -> bool {
        self.factors.iter().chain(&self.currents).all(Option::is_none)
    }

    /// The local row of each original row flagged in `read` (`u32::MAX`
    /// for the others): the rank of the row among the flagged ones.
    pub fn local_rows(read: &[bool]) -> Vec<u32> {
        let mut next = 0u32;
        read.iter()
            .map(|&kept| {
                if kept {
                    next += 1;
                    next - 1
                } else {
                    u32::MAX
                }
            })
            .collect()
    }
}

struct Tables {
    index: WordMap<(usize, usize), usize>,
    tables: Vec<MonomialProductTable>,
    /// The split parts' distinct link lists (`plan/packed.rs`).
    links: LinkInterner,
}

/// Ids of the split inputs the chosen split steps read.
#[derive(Default)]
struct SplitInputs {
    instances: WordMap<(usize, u64), usize>,
    currents: WordMap<(usize, usize), usize>,
}

impl SplitInputs {
    fn instance(&mut self, vertex: usize, shift: u64) -> usize {
        let next = self.instances.len();
        *self.instances.entry((vertex, shift)).or_insert(next)
    }

    fn current(&mut self, content: usize, term: usize) -> usize {
        let next = self.currents.len();
        *self.currents.entry((content, term)).or_insert(next)
    }

    fn ordered<K: Copy>(map: &WordMap<K, usize>) -> Vec<K> {
        let mut out: Vec<(usize, K)> = map.iter().map(|(&key, &id)| (id, key)).collect();
        out.sort_unstable_by_key(|&(id, _)| id);
        out.into_iter().map(|(_, key)| key).collect()
    }
}

/// The ids a family's load draws (products tables, interned link lists,
/// split inputs, leaf weights), each by first use. The sequential load draws
/// them from the plan's registries ([`Registries`]); a parallel worker records
/// its calls with ids of its own ([`Recording`]), which the merge replays on
/// the registries in family order ([`Recording::replay`]), so every id, every
/// shared list and every table is the sequential load's whatever the threads.
trait Ids {
    fn table(&mut self, rank: usize, degree: usize) -> usize;
    fn intern(&mut self, links: PackedLinks) -> SharedLinks;
    fn instance(&mut self, vertex: usize, shift: u64) -> usize;
    fn current(&mut self, content: usize, term: usize) -> usize;
    fn leaf_weight(&mut self, text: &str) -> RusticolResult<u32>;
}

/// The plan's registries (the sequential load's [`Ids`]).
struct Registries<'r> {
    tables: &'r mut Tables,
    split_inputs: &'r mut SplitInputs,
    leaf_weights: &'r mut LeafWeights,
}

impl Ids for Registries<'_> {
    fn table(&mut self, rank: usize, degree: usize) -> usize {
        self.tables.get(rank, degree)
    }

    fn intern(&mut self, links: PackedLinks) -> SharedLinks {
        self.tables.links.intern(links)
    }

    fn instance(&mut self, vertex: usize, shift: u64) -> usize {
        self.split_inputs.instance(vertex, shift)
    }

    fn current(&mut self, content: usize, term: usize) -> usize {
        self.split_inputs.current(content, term)
    }

    fn leaf_weight(&mut self, text: &str) -> RusticolResult<u32> {
        self.leaf_weights.get(text)
    }
}

/// One recorded call of a parallel worker ([`Recording`]).
enum Call {
    Table(usize, usize),
    Intern(SharedLinks),
    Instance(usize, u64),
    Current(usize, usize),
    Leaf(String),
}

/// A parallel worker's [`Ids`]: per call a local id (one per distinct key,
/// as the registries give one), and the calls in order.
#[derive(Default)]
struct Recording {
    calls: Vec<Call>,
    tables: WordMap<(usize, usize), usize>,
    instances: WordMap<(usize, u64), usize>,
    currents: WordMap<(usize, usize), usize>,
    leaves: HashMap<String, u32>,
}

impl Ids for Recording {
    fn table(&mut self, rank: usize, degree: usize) -> usize {
        self.calls.push(Call::Table(rank, degree));
        let next = self.tables.len();
        *self.tables.entry((rank, degree)).or_insert(next)
    }

    fn intern(&mut self, links: PackedLinks) -> SharedLinks {
        let links = Arc::new(links);
        self.calls.push(Call::Intern(Arc::clone(&links)));
        links
    }

    fn instance(&mut self, vertex: usize, shift: u64) -> usize {
        self.calls.push(Call::Instance(vertex, shift));
        let next = self.instances.len();
        *self.instances.entry((vertex, shift)).or_insert(next)
    }

    fn current(&mut self, content: usize, term: usize) -> usize {
        self.calls.push(Call::Current(content, term));
        let next = self.currents.len();
        *self.currents.entry((content, term)).or_insert(next)
    }

    fn leaf_weight(&mut self, text: &str) -> RusticolResult<u32> {
        if let Some(&found) = self.leaves.get(text) {
            self.calls.push(Call::Leaf(text.to_owned()));
            return Ok(found);
        }
        // Parsed as the registries parse a weight's first use (the same
        // refusal at the same leaf).
        exact(text)?;
        let next = u32::try_from(self.leaves.len()).map_err(|_| invalid("leaf weights"))?;
        self.leaves.insert(text.to_owned(), next);
        self.calls.push(Call::Leaf(text.to_owned()));
        Ok(next)
    }
}

impl Recording {
    /// Replay the calls on `ids` in their order and give `family` the ids
    /// (and shared link lists) they return.
    fn replay(self, family: &mut Family, ids: &mut impl Ids) -> RusticolResult<()> {
        let mut tables = vec![usize::MAX; self.tables.len()];
        let mut instances = vec![usize::MAX; self.instances.len()];
        let mut currents = vec![usize::MAX; self.currents.len()];
        let mut leaves = vec![u32::MAX; self.leaves.len()];
        let mut interned: WordMap<usize, SharedLinks> = WordMap::default();
        for call in self.calls {
            match call {
                Call::Table(rank, degree) => {
                    tables[self.tables[&(rank, degree)]] = ids.table(rank, degree);
                }
                Call::Intern(links) => {
                    let global = ids.intern((*links).clone());
                    interned.insert(Arc::as_ptr(&links) as usize, global);
                }
                Call::Instance(vertex, shift) => {
                    instances[self.instances[&(vertex, shift)]] = ids.instance(vertex, shift);
                }
                Call::Current(content, term) => {
                    currents[self.currents[&(content, term)]] = ids.current(content, term);
                }
                Call::Leaf(text) => {
                    leaves[self.leaves[text.as_str()] as usize] = ids.leaf_weight(&text)?;
                }
            }
        }
        for leaf in &mut family.leaves {
            leaf.weight = leaves[leaf.weight as usize];
        }
        for step in &mut family.steps {
            for edge in &mut step.edges {
                edge.products = tables[edge.products];
            }
            if let Some(split) = &mut step.split {
                for group in &mut split.groups {
                    group.products = tables[group.products];
                    group.instance = instances[group.instance];
                }
                for part in split.parts.iter_mut().flatten() {
                    part.current = currents[part.current];
                    part.links = Arc::clone(&interned[&(Arc::as_ptr(&part.links) as usize)]);
                }
            }
        }
        // The family's sets of split inputs, in the registries' ids.
        let mut vertices = BTreeSet::new();
        let mut used = BTreeSet::new();
        for split in family.steps.iter().filter_map(|step| step.split.as_ref()) {
            vertices.extend(split.groups.iter().map(|group| group.instance));
            used.extend(split.parts.iter().flatten().map(|part| part.current));
        }
        family.vertices = vertices.into_iter().collect();
        family.currents = used.into_iter().collect();
        Ok(())
    }
}

impl Tables {
    fn get(&mut self, rank: usize, degree: usize) -> usize {
        *self.index.entry((rank, degree)).or_insert_with(|| {
            self.tables.push(MonomialProductTable::new(rank, degree));
            self.tables.len() - 1
        })
    }
}

/// The amplitude vector of a seed key of a dressed-row plan: per
/// seed-weight column `Σ_c x_c Σ_terms K` (exact; the terms read the one unit
/// Born component), the value `U0[key]` of a route-R1 column on its row
/// (`seeds::contract`: `K conj(1)`, then `x_c` times it).
fn key_vector(
    key: &SeedKey,
    classes: &[Seed],
    weights: &[[Rational; 2]],
    columns: usize,
) -> Vec<[Rational; 2]> {
    (0..columns)
        .map(|w| {
            let mut re = Rational::from(0);
            let mut im = Rational::from(0);
            for (class, [xr, xi]) in &key.classes {
                let (mut kr, mut ki) = (Rational::from(0), Rational::from(0));
                for term in &classes[*class].columns[w] {
                    let [a, b] = &weights[term.weight as usize];
                    kr += a;
                    ki += b;
                }
                re += &(xr.clone() * &kr - xi.clone() * &ki);
                im += &(xr.clone() * &ki + xi.clone() * &kr);
            }
            [re, im]
        })
        .collect()
}

/// Row links `(target, source, block)` of one helicity row each, expanded
/// over the observable columns: object row `row * columns + column`.
fn expand_links(flat: &[u32], columns: usize) -> RusticolResult<Vec<super::kernels::RowLink>> {
    require(flat.len().is_multiple_of(3), "row links are not triples")?;
    let columns = u32::try_from(columns).map_err(|_| invalid("too many columns"))?;
    let mut out = reserved(flat.len() / 3 * columns as usize, "row links")?;
    if columns == 1 {
        // Object row = helicity row: the links as they are.
        out.extend(flat.chunks_exact(3).map(|link| super::kernels::RowLink {
            output: link[0],
            input: link[1],
            block: link[2],
        }));
        return Ok(out);
    }
    for link in flat.chunks_exact(3) {
        for o in 0..columns {
            let row = |r: u32| {
                r.checked_mul(columns)
                    .and_then(|x| x.checked_add(o))
                    .ok_or_else(|| invalid("object row overflows"))
            };
            out.push(super::kernels::RowLink {
                output: row(link[0])?,
                input: row(link[1])?,
                block: link[2],
            });
        }
    }
    Ok(out)
}

/// An empty list with room for exactly `len` items (`Vec::with_capacity`),
/// or an error when the allocator refuses it: the loader's tables sized by
/// plan scalars, beyond the bound's probe of their peak.
fn reserved<T>(len: usize, what: &str) -> RusticolResult<Vec<T>> {
    let mut items = Vec::new();
    items
        .try_reserve_exact(len)
        .map_err(|_| invalid(format!("the allocator refuses {len} {what}")))?;
    Ok(items)
}

fn exact(value: &str) -> RusticolResult<Rational> {
    super::dress::parse_rational(value).map_err(|error| invalid(error.message()))
}

fn kernel_input(kind: &str, a: usize, b: usize) -> RusticolResult<KernelInput> {
    Ok(match kind {
        "loop" => KernelInput::Loop(a),
        "current" => KernelInput::Current {
            slot: a,
            component: b,
        },
        "momentum" => KernelInput::Momentum { slot: a, mu: b },
        "parameter" => KernelInput::Parameter,
        _ => return Err(invalid(format!("unknown kernel input kind {kind:?}"))),
    })
}

fn layouts(file: &ContentFile) -> RusticolResult<(SegmentLayout, SegmentLayout)> {
    let entry = |loop_in: usize, out: usize, e: &[u32; 6]| SegmentEntry {
        loop_in,
        out,
        exponents: [e[2], e[3], e[4], e[5]],
    };
    let open = file
        .fused
        .iter()
        .map(|e| entry(e[0] as usize, e[1] as usize, e))
        .collect();
    let seeded = file
        .fused
        .iter()
        .map(|e| entry(0, e[0] as usize * file.d_out + e[1] as usize, e))
        .collect();
    Ok((
        SegmentLayout::new(file.d_in, file.d_out, open)?,
        SegmentLayout::new(1, file.d_in * file.d_out, seeded)?,
    ))
}

/// The split vertex of one routing term: its vertex (shared by every term of
/// equal key) and, per vertex entry, the term's fused entry.
/// A resolved split kernel of a routing term: kernel, inputs and, per
/// output, (fused entry, block component `ν`).
type SplitKernel = (usize, Vec<KernelInput>, Vec<(usize, usize)>);

fn term_vertex(
    term: &TermFile,
    content: &ContentFile,
    split: &[SplitKernel],
    width: usize,
) -> RusticolResult<(Vertex, Vec<usize>)> {
    let key = |e: usize, nu: usize| -> VertexEntry {
        let f = content.fused[e];
        (f[0] as usize, nu, f[1] as usize, [f[2], f[3], f[4], f[5]])
    };
    let mut entries: Vec<VertexEntry> = split
        .iter()
        .flat_map(|(_, _, outputs)| outputs.iter().map(|&(e, nu)| key(e, nu)))
        .collect();
    entries.sort_unstable();
    entries.dedup();
    let index: WordMap<VertexEntry, usize> =
        entries.iter().enumerate().map(|(i, &e)| (e, i)).collect();
    let fused_index: WordMap<(usize, usize, [u32; 4]), usize> = content
        .fused
        .iter()
        .enumerate()
        .map(|(i, f)| ((f[0] as usize, f[1] as usize, [f[2], f[3], f[4], f[5]]), i))
        .collect();
    let fused = entries
        .iter()
        .map(|&(b, _nu, bp, exponents)| {
            fused_index
                .get(&(b, bp, exponents))
                .copied()
                .ok_or_else(|| invalid("a vertex entry outside its content's fused entries"))
        })
        .collect::<RusticolResult<Vec<_>>>()?;
    let bindings = split
        .iter()
        .map(|(kernel, inputs, outputs)| Binding {
            kernel: *kernel,
            inputs: inputs.clone(),
            entries: outputs.iter().map(|&(e, nu)| index[&key(e, nu)]).collect(),
        })
        .collect();
    let (d_in, d_out) = (content.d_in, content.d_out);
    let layout = |seeded: bool| {
        let entries = entries
            .iter()
            .map(|&(b, nu, bp, exponents)| {
                let (loop_in, out) = if seeded {
                    (nu, b * d_out + bp)
                } else {
                    (b * width + nu, bp)
                };
                SegmentEntry {
                    loop_in,
                    out,
                    exponents,
                }
            })
            .collect();
        if seeded {
            SegmentLayout::new(width, d_in * d_out, entries)
        } else {
            SegmentLayout::new(d_in * width, d_out, entries)
        }
    };
    let degree = entries
        .iter()
        .map(|e| e.3.iter().sum::<u32>() as usize)
        .max()
        .unwrap_or(0);
    let vertex = Vertex {
        width,
        d_in,
        d_out,
        degree,
        slots: term.slots.clone(),
        bindings,
        open: layout(false)?,
        seeded: layout(true)?,
        entries,
    };
    Ok((vertex, fused))
}

/// What every family of one plan reads while loading.
struct Shared<'a> {
    file: &'a PlanFile,
    contents: &'a [Content],
    vertices: &'a [Vertex],
    seeds: usize,
    policy: FormPolicy,
    rows: &'a links::RowSpace,
    content_rows: &'a [Arc<WordMap<links::Row, u32>>],
    /// Dressed-row plans: each content's rows in block-row order.
    dressed: Option<&'a [Vec<links::Row>]>,
}

/// What the kernel-form choice reads of a step.
struct StepShape {
    seeded: bool,
    d_alpha: usize,
    rank_in: usize,
}

/// Cut index and input coefficients of a step's kernels: a seeded step's
/// input is `δ_αβ` times one value per row.
fn step_shape(seeded: bool, d_alpha: usize, rank: usize) -> (usize, usize) {
    if seeded {
        (1, 1)
    } else {
        (d_alpha, ncoeff(rank))
    }
}

/// Kernel work of a step in the fused form.
fn fused_cost(seeded: bool, d_alpha: usize, edges: &[Edge], contents: &[Content]) -> StepCost {
    let mut cost = StepCost::default();
    for edge in edges {
        let (cut, m_in) = step_shape(seeded, d_alpha, edge.source_rank);
        let iterations = (edge.links.len() * cut * contents[edge.content].factor_row()) as u64;
        cost.iterations += iterations;
        cost.work += iterations * m_in as u64;
    }
    cost
}

/// The split form of a step and its kernel work, if the step can split:
/// every term of every edge's content has a vertex, and every source is
/// stored at the step's input rank (one accumulator layout per group).
fn split_candidate(
    s: &StepShape,
    edges: &[Edge],
    shared: &Shared<'_>,
    ids: &mut impl Ids,
) -> RusticolResult<Option<(SplitStep, StepCost)>> {
    let rank_in = if s.seeded { 0 } else { s.rank_in };
    let splits = edges.iter().all(|edge| {
        edge.source_rank == rank_in
            && shared.contents[edge.content]
                .terms
                .iter()
                .all(|term| term.vertex.is_some())
    });
    if !splits {
        return Ok(None);
    }
    let (cut, m_in) = step_shape(s.seeded, s.d_alpha, rank_in);
    let mut groups: Vec<SplitGroup> = Vec::new();
    let mut group_of: WordMap<(usize, u64), usize> = WordMap::default();
    // Per group the outputs its parts' links write (sorted and deduplicated
    // once at the end: the B-tree set's iteration order).
    let mut targets: Vec<Vec<u32>> = Vec::new();
    // One part's filtered links and its block-row map (reused).
    let mut filtered: Vec<super::kernels::RowLink> = Vec::new();
    let mut row_of: Vec<Option<u32>> = Vec::new();
    let mut iterations = 0;
    let mut parts = Vec::with_capacity(edges.len());
    for edge in edges {
        let content = &shared.contents[edge.content];
        let shift = shared.file.factors[edge.factor].1;
        let mut edge_parts = Vec::with_capacity(content.terms.len());
        for (t, term) in content.terms.iter().enumerate() {
            let vertex = term.vertex.as_ref().expect("checked above").id;
            let shape = &shared.vertices[vertex];
            require(
                shape.d_in == content.d_in && shape.d_out == content.d_out,
                "a vertex does not fit its content",
            )?;
            let group = *group_of.entry((vertex, shift)).or_insert_with(|| {
                groups.push(SplitGroup {
                    vertex,
                    shift,
                    instance: 0,
                    products: ids.table(rank_in, shape.degree),
                    targets: Vec::new(),
                });
                targets.push(Vec::new());
                groups.len() - 1
            });
            row_of.clear();
            if row_of.capacity() < content.rows {
                row_of = reserved(content.rows, "content rows")?;
            }
            row_of.resize(content.rows, None);
            for (k, (row, _blocks)) in term.rows.iter().enumerate() {
                row_of[row] = Some(crate::narrow::checked::<u32>(k, "content row position")?);
            }
            filtered.clear();
            filtered.extend(edge.links.iter().filter_map(|link| {
                row_of[link.block as usize].map(|block| super::kernels::RowLink { block, ..*link })
            }));
            let links = PackedLinks::from_links(&filtered);
            targets[group].extend(filtered.iter().map(|link| link.output));
            let incoming = if s.seeded { 1 } else { content.d_in };
            iterations += links.len() * cut * incoming * shape.width;
            edge_parts.push(SplitPart {
                content: edge.content,
                term: t,
                current: 0,
                group,
                links: ids.intern(links),
            });
        }
        parts.push(edge_parts);
    }
    for (group, mut rows) in groups.iter_mut().zip(targets) {
        rows.sort_unstable();
        rows.dedup();
        rows.shrink_to_fit();
        group.targets = rows;
        iterations += group.targets.len() * cut * shared.vertices[group.vertex].entries.len();
    }
    let cost = StepCost {
        work: (iterations * m_in) as u64,
        iterations: iterations as u64,
    };
    Ok(Some((SplitStep { groups, parts }, cost)))
}

/// A step's split form (None: fused) and its modelled costs (fused, split).
type FormChoice = (Option<SplitStep>, (StepCost, Option<StepCost>));

/// A step's kernel form under the plan's policy (gate G0's rule by
/// default), with the split inputs it reads registered, and its modelled
/// costs in both forms.
fn choose_form(
    shape: &StepShape,
    edges: &[Edge],
    shared: &Shared<'_>,
    ids: &mut impl Ids,
) -> RusticolResult<FormChoice> {
    let fused_cost = fused_cost(shape.seeded, shape.d_alpha, edges, shared.contents);
    let candidate = split_candidate(shape, edges, shared, ids)?;
    let split_cost = candidate.as_ref().map(|(_, cost)| *cost);
    let split = match (shared.policy, candidate) {
        (_, None) | (FormPolicy::Fused, _) => None,
        (FormPolicy::Split, Some((split, _))) => Some(split),
        (FormPolicy::Rule, Some((split, cost))) => {
            (SPLIT_MODEL.seconds(cost) < FUSED_MODEL.seconds(fused_cost)).then_some(split)
        }
    };
    let split = split.map(|mut split| {
        for group in &mut split.groups {
            group.instance = ids.instance(group.vertex, group.shift);
        }
        for part in split.parts.iter_mut().flatten() {
            part.current = ids.current(part.content, part.term);
        }
        split
    });
    Ok((split, (fused_cost, split_cost)))
}

/// The thread bound of a load running on this thread ([`with_load_threads`]):
/// the bound (0 outside such a load), the decode's pool started for it so far
/// (`binary::Reader`), and the threads the load started.
struct LoadThreads {
    bound: usize,
    pool: Option<Arc<rayon::ThreadPool>>,
    started: usize,
}

thread_local! {
    static LOAD: std::cell::RefCell<LoadThreads> = const {
        std::cell::RefCell::new(LoadThreads { bound: 0, pool: None, started: 0 })
    };
}

/// Run `run` (a plan load) on the calling thread with at most `threads`
/// threads, without starting a thread pool for it: the load starts the
/// threads its work uses, up to the bound and no more. The families'
/// derivation starts its workers one by one as the families' work asks for
/// them, on the decode's pool when it has one (`LoopProgramV4::pipeline`);
/// a decoded list of `n` records uses one thread per [`binary`]'s parallel
/// chunk of records (at most `n / PARALLEL_RECORDS`), on a pool started for
/// the load at the first such list and grown when a later one uses more
/// ([`load_pool`]). A cheap plan loads on the calling thread alone. The
/// threads working at once never exceed the bound; while the decode's pool
/// grows, the threads of the pool it replaces exit asynchronously (rayon
/// does not join them), so up to about twice the bound may be alive for a
/// moment. The program is the same for any bound.
pub fn with_load_threads<R>(threads: usize, run: impl FnOnce() -> R) -> R {
    struct Restore(usize, Option<Arc<rayon::ThreadPool>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            LOAD.with(|load| {
                let mut load = load.borrow_mut();
                load.bound = self.0;
                load.pool = self.1.take();
            });
        }
    }
    let _restore = LOAD.with(|load| {
        let mut load = load.borrow_mut();
        load.started = 0;
        Restore(
            std::mem::replace(&mut load.bound, threads.max(1)),
            load.pool.take(),
        )
    });
    run()
}

/// The threads the last load on this thread under [`with_load_threads`]
/// started (its decode pools' and its derivation's workers). A diagnostic.
#[doc(hidden)]
pub fn load_threads_started() -> usize {
    LOAD.with(|load| load.borrow().started)
}

/// The thread bound of a load on this thread ([`with_load_threads`]).
pub(super) fn load_bound() -> Option<usize> {
    LOAD.with(|load| match load.borrow().bound {
        0 => None,
        bound => Some(bound),
    })
}

/// Records `threads` threads started by the load on this thread.
fn load_started(threads: usize) {
    LOAD.with(|load| load.borrow_mut().started += threads);
}

/// A pool of at least `threads` threads for the load on this thread (its
/// decode, [`with_load_threads`]): the load's pool when it has as many,
/// else a new one of `threads` (at least twice the former's, within the
/// load's bound, so a load starts at most about twice the threads its
/// largest list uses), its threads holding pyAmpliCol's Symbolica key as an
/// executor's do. None when the pool cannot start.
pub(super) fn load_pool(threads: usize) -> Option<Arc<rayon::ThreadPool>> {
    LOAD.with(|load| {
        let mut load = load.borrow_mut();
        if let Some(pool) = &load.pool
            && pool.current_num_threads() >= threads
        {
            return Some(Arc::clone(pool));
        }
        let former = load
            .pool
            .as_ref()
            .map_or(0, |pool| pool.current_num_threads());
        let threads = threads.max(2 * former).min(load.bound.max(threads));
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .start_handler(|_| crate::licence::unlock_thread())
            .build()
            .ok()
            .map(Arc::new)?;
        load.started += threads;
        load.pool = Some(Arc::clone(&pool));
        Some(pool)
    })
}

/// The pool the load on this thread started so far (its decode's), if any.
fn load_pool_started() -> Option<Arc<rayon::ThreadPool>> {
    LOAD.with(|load| load.borrow().pool.clone())
}

/// The threads a family load may use: the bound of a load on this thread
/// ([`with_load_threads`]), else those of the pool the caller runs on, else
/// one (a load outside both is sequential).
pub(super) fn pool_threads() -> usize {
    if let Some(bound) = load_bound() {
        bound
    } else if rayon::current_thread_index().is_some() {
        rayon::current_num_threads()
    } else {
        1
    }
}

/// The most families a parallel load on `threads` threads has in flight:
/// one being derived and one waiting for the merge per worker (the
/// caller merges); 0 for one thread.
pub(super) fn family_window(threads: usize) -> usize {
    2 * threads.saturating_sub(1)
}

/// Tests: every parallel load takes the pipeline with all its workers
/// (`LoopProgramV4::pipeline`'s rule otherwise decides from the families'
/// work). The program is the same either way.
static FORCE_PIPELINE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[doc(hidden)]
pub fn force_pipeline_for_tests(force: bool) {
    FORCE_PIPELINE.store(force, std::sync::atomic::Ordering::Relaxed);
}

/// Tests: the parallel load's merge panics before it replays this family
/// (`usize::MAX`: never), as a bug in the replay would.
static PANIC_IN_MERGE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);

#[doc(hidden)]
pub fn panic_in_merge_for_tests(family: Option<usize>) {
    PANIC_IN_MERGE.store(
        family.unwrap_or(usize::MAX),
        std::sync::atomic::Ordering::Relaxed,
    );
}

impl LoopProgramV4 {
    /// Parse and validate a plan exported by `plan_export.export_plan`,
    /// choosing kernel forms by gate G0's rule.
    pub fn load(json: &[u8]) -> RusticolResult<Self> {
        Self::load_with(json, FormPolicy::Rule)
    }

    /// [`Self::load`] with an explicit kernel-form policy. The derivations
    /// are bounded (module docs): refused values and an ungranted peak give
    /// an error before deriving. A binary plan member (the stored form,
    /// M-FINAL MF-8G-1 item 5; [`binary::is_binary`]) is read by its one
    /// reader within the caller's thread bound ([`binary::read_binary_bounded`]:
    /// sequential outside a pool); anything else is read as a plan JSON.
    pub fn load_with(data: &[u8], policy: FormPolicy) -> RusticolResult<Self> {
        if binary::is_binary(data) {
            return binary::read_binary_bounded(data, policy);
        }
        binary::PlanModel::from_json(data)?.program(policy)
    }

    /// [`Self::load_with`] of a column set's plan: the stored plan (its
    /// binary member, read within the caller's thread bound as
    /// [`Self::load_with`] reads it, or a plan JSON) with the set's seed
    /// records (`overlay`, its JSON; `null`: the plan itself), the program
    /// [`Self::load_with`] gives for the merged plan JSON
    /// (`native_observables.with_overlay`) without forming that JSON. The
    /// derivations are bounded as for a plan JSON (the overlay is JSON).
    pub fn load_overlaid(data: &[u8], overlay: &[u8], policy: FormPolicy) -> RusticolResult<Self> {
        let overlay: Option<SeedOverlayFile> = serde_json::from_slice(overlay)
            .map_err(|error| invalid(format!("column seeds: {error}")))?;
        let Some(overlay) = overlay else {
            return Self::load_with(data, policy);
        };
        let overlaid = |mut model: binary::PlanModel| {
            model.overlay_seeds(overlay)?;
            model.program(policy)
        };
        if binary::is_binary(data) {
            binary::read_bounded(|| overlaid(binary::PlanModel::from_binary(data)?))
        } else {
            overlaid(binary::PlanModel::from_json(data)?)
        }
    }

    /// The derivations of a plan JSON after the bound's refusals, without
    /// the probe of their peak: the address-space measurement of the bound
    /// (`tests/loop_v2_plan_derive_bound.rs`), where the probe would be the
    /// peak. Loaders call [`Self::load`].
    #[doc(hidden)]
    pub fn load_unprobed(json: &[u8], policy: FormPolicy) -> RusticolResult<Self> {
        binary::PlanModel::from_json(json)?.program_unprobed(policy)
    }

    fn from_file(file: PlanFile, policy: FormPolicy) -> RusticolResult<Self> {
        Self::from_file_with(file, policy, 0)
    }

    /// [`Self::from_file`] with up to `window` families in flight in a
    /// parallel load of the families ([`Self::pipeline`]; 0: sequential).
    fn from_file_with(
        mut file: PlanFile,
        policy: FormPolicy,
        window: usize,
    ) -> RusticolResult<Self> {
        require(admitted_schema(file.schema), "unsupported plan schema")?;
        let amplitude = file.schema == AMPLITUDE_PLAN_SCHEMA;
        if amplitude {
            // Every column seeds one Born helicity row, or none: a row the
            // exact helicity-zero filter dropped (an integrand zero).
            let rows = file
                .column_rows
                .as_deref()
                .ok_or_else(|| invalid("an amplitude-mode plan needs column rows"))?;
            require(
                rows.len() == file.columns
                    && rows
                        .iter()
                        .all(|kept| kept.as_ref().is_some_and(|kept| kept.len() <= 1)),
                "an amplitude-mode column seeds at most one Born helicity row",
            )?;
        }
        let dressed = match file.dressed {
            None => false,
            Some(true) => true,
            Some(false) => return Err(invalid("a plan writes `dressed` only as true")),
        };
        if dressed {
            // Route R2: the columns are route R1's (one Born row and the
            // seed-weight column of one basis element each); the seeds are
            // constant and the amplitude vectors close the trace steps.
            require(
                amplitude,
                "dressed rows are an amplitude-mode route (schema 5)",
            )?;
            require(
                file.forward.is_none() && file.merged.is_none(),
                "a dressed-row plan runs schedule B only",
            )?;
            require(
                file.born_components == 1,
                "a dressed-row plan seeds one unit Born component",
            )?;
        }
        super::bounds::check_legs(file.legs).map_err(invalid)?;
        // An amplitude-mode plan of an exact colour zero (no coefficient
        // cell and no counterterm ket: an empty amplitude basis, e.g.
        // h > g a, Tr T^a = 0) has no column: its |A|^2 is 0.
        require(
            file.rows > 0 && (file.columns > 0 || amplitude),
            "empty process",
        )?;
        require(file.average > 0, "normalisation divisor must be positive")?;
        let columns = file.columns;
        let kernels = file
            .kernels
            .iter()
            .map(|k| {
                let outputs = k
                    .outputs
                    .iter()
                    .map(|terms| {
                        terms
                            .iter()
                            .map(|(constant, monomial)| {
                                require(*constant < file.constants, "kernel constant index")?;
                                require(
                                    monomial.iter().all(|&(p, _)| p < k.inputs.len()),
                                    "kernel monomial input index",
                                )?;
                                // Reject duplicate input exponents whose combined power overflows `u32`.
                                let mut totals: Vec<(usize, u32)> = Vec::new();
                                for &(p, e) in monomial {
                                    if let Some(slot) = totals.iter_mut().find(|(v, _)| *v == p) {
                                        slot.1 = slot.1.checked_add(e).ok_or_else(|| {
                                            invalid("kernel monomial exponent overflow")
                                        })?;
                                    } else {
                                        totals.push((p, e));
                                    }
                                }
                                Ok(KernelTerm {
                                    constant: *constant,
                                    monomial: monomial.clone(),
                                })
                            })
                            .collect::<RusticolResult<Vec<_>>>()
                    })
                    .collect::<RusticolResult<Vec<_>>>()?;
                Ok(Kernel {
                    inputs: k.inputs.len(),
                    outputs,
                })
            })
            .collect::<RusticolResult<Vec<_>>>()?;
        let mut contents = Vec::with_capacity(file.contents.len());
        let mut vertices: Vec<Option<Vertex>> = Vec::new();
        // A content's layouts are a function of its fused list (shared when
        // decoded) and dimensions: the contents of one key share them.
        type Layouts = (Arc<SegmentLayout>, Arc<SegmentLayout>);
        let mut layouts_of: WordMap<(usize, usize, usize), Layouts> = WordMap::default();
        let mut flip_of: WordMap<usize, Arc<Vec<u32>>> = WordMap::default();
        for index in 0..file.contents.len() {
            let c = &file.contents[index];
            let flip_key = Arc::as_ptr(&c.row_helicities) as usize;
            let flip_row = match flip_of.get(&flip_key) {
                Some(found) => Arc::clone(found),
                None => {
                    let hels = c.row_helicities.as_slice();
                    let mut by_hel: HashMap<&[i32], u32> = HashMap::with_capacity(hels.len());
                    for (r, h) in hels.iter().enumerate() {
                        if let Ok(r32) = u32::try_from(r) {
                            by_hel.insert(h.as_slice(), r32);
                        }
                    }
                    let mut neg = Vec::new();
                    let mut flip = Vec::with_capacity(hels.len());
                    for h in hels {
                        neg.clear();
                        let mut valid = true;
                        for &v in h {
                            match v.checked_neg() {
                                Some(nv) => neg.push(nv),
                                None => {
                                    valid = false;
                                    break;
                                }
                            }
                        }
                        if valid {
                            flip.push(by_hel.get(neg.as_slice()).copied().unwrap_or(u32::MAX));
                        } else {
                            flip.push(u32::MAX);
                        }
                    }
                    let made = Arc::new(flip);
                    flip_of.insert(flip_key, Arc::clone(&made));
                    made
                }
            };
            let key = (Arc::as_ptr(&c.fused) as usize, c.d_in, c.d_out);
            let (open, seeded) = match layouts_of.get(&key) {
                Some((open, seeded)) => (Arc::clone(open), Arc::clone(seeded)),
                None => {
                    let (open, seeded) = layouts(c)?;
                    let made = (Arc::new(open), Arc::new(seeded));
                    layouts_of.insert(key, (Arc::clone(&made.0), Arc::clone(&made.1)));
                    made
                }
            };
            require(
                open.degree() <= c.degree,
                "content kernel degree above q-degree",
            )?;
            let mut terms = Vec::with_capacity(c.terms.len());
            for t in &c.terms {
                let bindings = t
                    .bindings
                    .iter()
                    .map(|b| {
                        let kernel = kernels
                            .get(b.kernel)
                            .ok_or_else(|| invalid("binding kernel index"))?;
                        require(
                            b.inputs.len() == kernel.inputs
                                && b.entries.len() == kernel.outputs.len()
                                && b.entries.iter().all(|&e| e < c.fused.len()),
                            "binding shape",
                        )?;
                        let inputs = b
                            .inputs
                            .iter()
                            .map(|(kind, a, b)| kernel_input(kind, *a, *b))
                            .collect::<RusticolResult<Vec<_>>>()?;
                        for input in &inputs {
                            match *input {
                                KernelInput::Loop(mu) | KernelInput::Momentum { mu, .. }
                                    if mu >= 4 =>
                                {
                                    return Err(invalid("momentum component"));
                                }
                                KernelInput::Current { slot, .. }
                                | KernelInput::Momentum { slot, .. }
                                    if slot >= t.slots.len() =>
                                {
                                    return Err(invalid("binding slot index"));
                                }
                                _ => {}
                            }
                        }
                        Ok(Binding {
                            kernel: b.kernel,
                            inputs,
                            entries: b.entries.to_vec(),
                        })
                    })
                    .collect::<RusticolResult<Vec<_>>>()?;
                for (row, blocks) in t.rows.iter() {
                    require(
                        row < c.rows
                            && blocks.len() == t.slots.len()
                            && blocks.iter().all(|&b| (b as usize) < file.block_rows.len()),
                        "content term row",
                    )?;
                    for binding in &bindings {
                        for input in &binding.inputs {
                            if let KernelInput::Current { slot, component } = *input {
                                require(
                                    component < file.block_rows[blocks[slot] as usize],
                                    "block current component",
                                )?;
                            }
                        }
                    }
                }
                require(
                    t.dimensions.len() == t.slots.len(),
                    "content term dimensions",
                )?;
                let width: usize = t.dimensions.iter().product();
                let split = t
                    .split
                    .iter()
                    .map(|b| {
                        let kernel = kernels
                            .get(b.kernel)
                            .ok_or_else(|| invalid("split kernel index"))?;
                        require(
                            b.inputs.len() == kernel.inputs
                                && b.entries.len() == kernel.outputs.len()
                                && b.entries
                                    .iter()
                                    .all(|&(e, nu)| e < c.fused.len() && nu < width),
                            "split binding shape",
                        )?;
                        let inputs = b
                            .inputs
                            .iter()
                            .map(|(kind, a, b)| kernel_input(kind, *a, *b))
                            .collect::<RusticolResult<Vec<_>>>()?;
                        for input in &inputs {
                            match *input {
                                KernelInput::Current { .. } => {
                                    return Err(invalid("a split vertex reads a block current"));
                                }
                                KernelInput::Loop(mu) | KernelInput::Momentum { mu, .. }
                                    if mu >= 4 =>
                                {
                                    return Err(invalid("momentum component"));
                                }
                                KernelInput::Momentum { slot, .. } if slot >= t.slots.len() => {
                                    return Err(invalid("split slot index"));
                                }
                                _ => {}
                            }
                        }
                        Ok((b.kernel, inputs, b.entries.to_vec()))
                    })
                    .collect::<RusticolResult<Vec<_>>>()?;
                for (_row, blocks) in t.rows.iter() {
                    for (slot, &block) in blocks.iter().enumerate() {
                        require(
                            file.block_rows[block as usize] == t.dimensions[slot],
                            "block row dimension",
                        )?;
                    }
                }
                let vertex = match usize::try_from(t.vertex) {
                    Err(_) => {
                        require(t.split.is_empty(), "split kernels without a vertex")?;
                        None
                    }
                    Ok(id) => {
                        require(!t.split.is_empty(), "a vertex without split kernels")?;
                        let (vertex, fused) = term_vertex(t, c, &split, width)?;
                        if vertices.len() <= id {
                            vertices
                                .try_reserve(id + 1 - vertices.len())
                                .map_err(|_| invalid("the allocator refuses the vertex table"))?;
                            vertices.resize(id + 1, None);
                        }
                        match &vertices[id] {
                            Some(known) => require(
                                known.same_kernels(&vertex),
                                "one vertex key with different split kernels",
                            )?,
                            None => vertices[id] = Some(vertex),
                        }
                        Some(TermVertex { id, fused })
                    }
                };
                terms.push(ContentTerm {
                    slots: t.slots.clone(),
                    dimensions: t.dimensions.to_vec(),
                    bindings,
                    vertex,
                    // Moved from the file model below (no copy).
                    rows: TermRows::default(),
                });
            }
            let (d_in, d_out, degree, rows, mask) = (c.d_in, c.d_out, c.degree, c.rows, c.mask);
            // The file's term rows are read only here: the program takes them.
            for (term, from) in terms.iter_mut().zip(&mut file.contents[index].terms) {
                term.rows = std::mem::take(&mut from.rows);
            }
            contents.push(Content {
                d_in,
                d_out,
                degree,
                rows,
                mask,
                flip_row,
                terms,
                open,
                seeded,
            });
        }
        for &(content, _shift) in &file.factors {
            require(content < contents.len(), "factor content index")?;
        }
        let vertices = vertices
            .into_iter()
            .map(|vertex| vertex.ok_or_else(|| invalid("a vertex id no term defines")))
            .collect::<RusticolResult<Vec<_>>>()?;
        // Per observable column its seed-weight column: shared (the
        // file's `column_weights`) or its own.
        let column_weights = match &file.column_weights {
            Some(weights) => {
                require(weights.len() == columns, "column weights")?;
                weights.clone()
            }
            None => (0..columns).collect(),
        };
        let weight_columns = column_weights.iter().max().map_or(0, |w| w + 1);
        require(
            file.column_weights.is_none() || weight_columns <= columns,
            "column weights",
        )?;
        // Each distinct weight text parsed and kept once.
        let mut seed_weights: Vec<[Rational; 2]> = Vec::new();
        let mut weight_index: HashMap<(&str, &str), u32> = HashMap::new();
        let born_components =
            u32::try_from(file.born_components).map_err(|_| invalid("Born components"))?;
        let seed_classes = file
            .seed_classes
            .iter()
            .map(|s| {
                require(s.columns.len() == weight_columns, "seed columns")?;
                Ok(Seed {
                    columns: s
                        .columns
                        .iter()
                        .map(|terms| {
                            terms
                                .iter()
                                .map(|(component, re, im)| {
                                    let component = u32::try_from(*component)
                                        .ok()
                                        .filter(|&c| c < born_components)
                                        .ok_or_else(|| invalid("seed component"))?;
                                    let weight = match weight_index.get(&(&**re, &**im)) {
                                        Some(&found) => found,
                                        None => {
                                            let next = u32::try_from(seed_weights.len())
                                                .map_err(|_| invalid("seed weights"))?;
                                            seed_weights.push([exact(re)?, exact(im)?]);
                                            weight_index.insert((&**re, &**im), next);
                                            next
                                        }
                                    };
                                    Ok(SeedTerm { component, weight })
                                })
                                .collect::<RusticolResult<Vec<_>>>()
                        })
                        .collect::<RusticolResult<Vec<_>>>()?,
                })
            })
            .collect::<RusticolResult<Vec<_>>>()?;
        drop(weight_index);
        let seeds = file
            .seeds
            .iter()
            .map(|key| {
                Ok(SeedKey {
                    classes: key
                        .classes
                        .iter()
                        .map(|(class, re, im)| {
                            require(*class < seed_classes.len(), "seed class index")?;
                            Ok((*class, [exact(re)?, exact(im)?]))
                        })
                        .collect::<RusticolResult<Vec<_>>>()?,
                })
            })
            .collect::<RusticolResult<Vec<_>>>()?;
        let mut tables = Tables {
            index: WordMap::default(),
            tables: Vec::new(),
            links: LinkInterner::default(),
        };
        let mut order_count = 0;
        let mut families = Vec::with_capacity(file.families.len());
        let mut split_inputs = SplitInputs::default();
        let key_vectors = if dressed {
            seeds
                .iter()
                .map(|key| key_vector(key, &seed_classes, &seed_weights, weight_columns))
                .collect()
        } else {
            Vec::new()
        };
        let rows = links::RowSpace::new(&file)?;
        // A content's row map is a function of its legs, row count and row
        // helicities: the contents of one decoded list (shared) and legs share
        // one map (a large plan has hundreds of thousands of contents over a
        // few thousand such keys).
        let mut known: WordMap<(u64, usize, usize), Arc<WordMap<links::Row, u32>>> =
            WordMap::default();
        let content_rows = file
            .contents
            .iter()
            .map(|content| {
                let key = (
                    content.mask,
                    content.rows,
                    Arc::as_ptr(&content.row_helicities) as usize,
                );
                if let Some(found) = known.get(&key) {
                    return Ok(Arc::clone(found));
                }
                let found = Arc::new(rows.content_rows(content)?);
                known.insert(key, Arc::clone(&found));
                Ok(found)
            })
            .collect::<RusticolResult<Vec<_>>>()?;
        drop(known);
        let content_lists = if dressed {
            links::content_lists(&content_rows)
        } else {
            Vec::new()
        };
        // The family records are consumed one by one below: each is dropped
        // once its family is derived, so the decoded families shrink while
        // the program grows (nothing after the loop reads them).
        let family_files = std::mem::take(&mut file.families);
        let shared = Shared {
            file: &file,
            contents: &contents,
            vertices: &vertices,
            seeds: seeds.len(),
            policy,
            rows: &rows,
            content_rows: &content_rows,
            dressed: dressed.then_some(content_lists.as_slice()),
        };
        let mut leaf_weights = LeafWeights::default();
        {
            let mut ids = Registries {
                tables: &mut tables,
                split_inputs: &mut split_inputs,
                leaf_weights: &mut leaf_weights,
            };
            // Families in parallel on the caller's pool when the probe
            // granted a window ([`Self::pipeline`]), else sequentially.
            if window == 0 || family_files.len() < 2 {
                for f in family_files {
                    order_count =
                        order_count.max(f.orders.iter().map(|&o| o + 1).max().unwrap_or(0));
                    families.push(Self::family(&f, &shared, &mut ids)?);
                }
            } else {
                order_count = order_count.max(Self::pipeline(
                    family_files,
                    window,
                    &shared,
                    &mut ids,
                    &mut families,
                )?);
            }
        }
        let leaf_weights = leaf_weights.values;
        let forward = file
            .forward
            .as_ref()
            .map(|forward| Self::forward(forward, &file, &contents, &families, &mut tables))
            .transpose()?;
        let merged = file
            .merged
            .as_ref()
            .map(|merged| Self::merged(merged, &shared, &families, &mut tables, &mut split_inputs))
            .transpose()?;
        let mut program = Self {
            legs: file.legs,
            rows: file.rows,
            helicities: file.helicities,
            columns,
            column_rows: ColumnRows::new(file.rows, columns, file.column_rows.as_deref())?,
            column_weights,
            average: file.average,
            born_components: file.born_components,
            constants: file.constants,
            masses: file.masses,
            block_rows: file.block_rows,
            kernels,
            contents,
            factors: file.factors,
            vertices,
            vertex_instances: SplitInputs::ordered(&split_inputs.instances),
            currents: SplitInputs::ordered(&split_inputs.currents),
            seed_classes,
            seed_weights,
            seeds,
            families,
            leaf_weights,
            forward,
            merged,
            products: tables.tables,
            order_count,
            read_rows: None,
            amplitude,
            dressed,
            key_vectors,
            row_columns: Vec::new(),
            key_columns: Vec::new(),
            gathers: Gathers::default(),
        };
        if dressed {
            let mut row_columns = vec![Vec::new(); program.rows];
            for (o, &w) in program.column_weights.iter().enumerate() {
                for (h, columns) in row_columns.iter_mut().enumerate() {
                    if program.column_rows.keeps(h, o) {
                        columns.push((o, w));
                    }
                }
            }
            program.key_columns = program
                .key_vectors
                .iter()
                .map(|vector| KeyColumns::new(vector, &row_columns))
                .collect();
            program.row_columns = row_columns;
        }
        // Helicity-resolved and selected columns: the steps keep the rows
        // their kept Born rows reach (`live`); dressed rows: the trace steps
        // close the Born rows a column reads (the exact helicity-zero
        // filter's drops are not dressed).
        program.prune_dead_rows(&mut tables.links);
        program.set_supports();
        program.gathers = Gathers::build(&program);
        Ok(program)
    }

    /// The families derived in parallel and merged in family order (an
    /// ordered pipeline): worker threads derive families against a
    /// [`Recording`] of the ids they draw, into a reorder window of at most
    /// `window` families started and not yet merged; the caller replays each
    /// recording on the registries in family order as soon as it is there
    /// ([`Recording::replay`]), so every id and shared list is the
    /// sequential load's. The families' own work decides how many workers
    /// run: the first family is derived and merged by the caller, timing
    /// both, and as many workers derive at once as the derivation takes
    /// replays (the running means' ratio, at least one, at most the window's
    /// workers and the families left), the pipeline running only when the
    /// bound allows two workers or more (one worker never pays: the caller
    /// would only replay). A worker is started only when that
    /// count grows (a load starts no thread its families do not use), as a
    /// job on the pool the load's decode started, else on a thread of its
    /// own; one that is no longer allowed waits on a condition, asleep. When a
    /// family derives faster than it replays, the bound allows fewer than two
    /// workers, or no worker thread can start, the rest load sequentially. The
    /// first error in family order is the one returned, and a later family's
    /// panic is raised only if the merge reaches it (as sequentially). Returns
    /// the largest loop order + 1.
    fn pipeline(
        files: Vec<FamilyFile>,
        window: usize,
        shared: &Shared<'_>,
        ids: &mut Registries<'_>,
        families: &mut Vec<Family>,
    ) -> RusticolResult<usize> {
        use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
        use std::sync::{Condvar, Mutex};
        use std::time::Instant;

        let orders = |f: &FamilyFile| f.orders.iter().map(|&o| o + 1).max().unwrap_or(0);
        let total = files.len();
        let mut files = files.into_iter();
        let mut order_count = 0;
        // The first family on the caller: its derivation and replay times.
        let first = files.next().expect("two families or more");
        order_count = order_count.max(orders(&first));
        let start = Instant::now();
        let mut recording = Recording::default();
        let mut family = Self::family(&first, shared, &mut recording)?;
        let mut derive = start.elapsed().as_secs_f64();
        drop(first);
        let start = Instant::now();
        recording.replay(&mut family, ids)?;
        families.push(family);
        let mut replay = start.elapsed().as_secs_f64();
        let workers_most = (window / 2).max(1).min(total - 1);
        // Workers for a derivation of `derive` s against replays of `replay` s.
        let forced = FORCE_PIPELINE.load(std::sync::atomic::Ordering::Relaxed);
        let wanted = |derive: f64, replay: f64| -> usize {
            if forced || replay <= 0.0 {
                return workers_most;
            }
            ((derive / replay).floor() as usize).clamp(1, workers_most)
        };
        // One worker never pays: the caller then only replays, so a family
        // takes at least its derivation (with its recording) either way, plus
        // the replay and the hand-off (g g > 7g at bound 2: 5.7 s against
        // 4.8 s sequentially). A bound that allows fewer than two workers
        // (two threads) loads sequentially; above it the running means decide
        // (the first family's ratio understates the later ones').
        if !forced && (workers_most < 2 || derive < replay) {
            for f in files {
                order_count = order_count.max(orders(&f));
                families.push(Self::family(&f, shared, ids)?);
            }
            return Ok(order_count);
        }
        type Derived = std::thread::Result<RusticolResult<(Family, Recording)>>;
        struct State {
            /// The next family to start (index into the rest).
            next: usize,
            /// The families merged so far (of the rest).
            merged: usize,
            /// Workers allowed to derive at once, and deriving now.
            allowed: usize,
            busy: usize,
            /// No family is started any more (an error, or the end).
            stop: bool,
            /// Derived families waiting for the merge, by index.
            done: BTreeMap<usize, (Derived, f64)>,
        }
        let rest: Vec<Mutex<Option<FamilyFile>>> = files.map(|f| Mutex::new(Some(f))).collect();
        let count = rest.len();
        let state = Mutex::new(State {
            next: 0,
            merged: 0,
            allowed: wanted(derive, replay),
            busy: 0,
            stop: false,
            done: BTreeMap::new(),
        });
        let (start_work, merge_work) = (Condvar::new(), Condvar::new());
        let lock = || {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        };
        let mut outcome: RusticolResult<()> = Ok(());
        let mut panic = None;
        let mut sequential = false;
        // A worker: starts the next family while the window and the
        // allowed workers let it, else waits (asleep) for the merge.
        let worker = || {
            loop {
                let index = {
                    let mut st = lock();
                    loop {
                        if st.stop || st.next >= count {
                            return;
                        }
                        if st.busy < st.allowed && st.next < st.merged + window {
                            break;
                        }
                        st = start_work
                            .wait(st)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                    st.busy += 1;
                    st.next += 1;
                    st.next - 1
                };
                let f = rest[index]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
                    .expect("a family is derived once");
                let start = Instant::now();
                let derived = catch_unwind(AssertUnwindSafe(|| {
                    let mut recording = Recording::default();
                    Self::family(&f, shared, &mut recording).map(|family| (family, recording))
                }));
                let seconds = start.elapsed().as_secs_f64();
                drop(f);
                let mut st = lock();
                st.busy -= 1;
                st.done.insert(index, (derived, seconds));
                merge_work.notify_one();
            }
        };
        // Under a load's bound, the workers run on the pool its decode started
        // (`with_load_threads`), as jobs: the threads that decoded the plan,
        // whose malloc arenas hold what the decode frees as the families are
        // derived (workers on threads of their own allocate in arenas of
        // their own: g g > 8g at 8 threads peaked 2.4 GiB higher). Workers
        // beyond its threads, or without one, are threads of their own.
        let pool = if rayon::current_thread_index().is_none() && load_bound().is_some() {
            load_pool_started()
        } else {
            None
        };
        let jobs = pool.as_ref().map_or(0, |pool| pool.current_num_threads());
        let worker = &worker;
        let mut run = |spawn: &dyn Fn(usize) -> bool| {
            // Workers are started one by one as the families' work allows
            // more (never more than it uses: an idle worker waits, asleep);
            // one that cannot start leaves the others to it.
            let mut spawned = 0;
            let mut spawn_to = |allowed: usize| {
                while spawned < allowed {
                    if !spawn(spawned) {
                        break;
                    }
                    spawned += 1;
                }
                spawned
            };
            if spawn_to(lock().allowed) == 0 {
                // No worker: the caller derives the rest itself.
                sequential = true;
                return;
            }
            // However the merge ends (the end, an error, a worker's panic,
            // or a panic of its own), no family starts any more and every
            // waiting worker wakes and returns, so the scope joins them.
            struct Stop<F: FnMut()>(F);
            impl<F: FnMut()> Drop for Stop<F> {
                fn drop(&mut self) {
                    (self.0)();
                }
            }
            let _stop = Stop(|| {
                lock().stop = true;
                start_work.notify_all();
            });
            // The merge, in family order.
            let mut merged = 1.0;
            for index in 0..count {
                let (derived, seconds) = {
                    let mut st = lock();
                    loop {
                        if let Some(found) = st.done.remove(&index) {
                            break found;
                        }
                        st = merge_work
                            .wait(st)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                };
                let (mut family, recording) = match derived {
                    Ok(Ok(found)) => found,
                    Ok(Err(error)) => {
                        outcome = Err(error);
                        break;
                    }
                    Err(payload) => {
                        panic = Some(payload);
                        break;
                    }
                };
                if PANIC_IN_MERGE.load(std::sync::atomic::Ordering::Relaxed) == index + 1 {
                    panic!("test: a panic in the merge of family {}", index + 1);
                }
                let start = Instant::now();
                if let Err(error) = recording.replay(&mut family, ids) {
                    outcome = Err(error);
                    break;
                }
                families.push(family);
                derive += seconds;
                replay += start.elapsed().as_secs_f64();
                merged += 1.0;
                let allowed = wanted(derive / merged, replay / merged);
                {
                    let mut st = lock();
                    st.merged = index + 1;
                    let more = allowed > st.allowed;
                    st.allowed = allowed;
                    // The window moved by one family: one waiting worker may
                    // start it (all, when more workers are allowed).
                    if more {
                        start_work.notify_all();
                    } else {
                        start_work.notify_one();
                    }
                }
                spawn_to(allowed);
            }
        };
        std::thread::scope(|threads| {
            let thread = |_: usize| {
                let started = std::thread::Builder::new()
                    .name("rusticol-load".into())
                    .spawn_scoped(threads, move || {
                        let _unlock = crate::licence::unlock();
                        worker()
                    });
                if started.is_ok() {
                    load_started(1);
                }
                started.is_ok()
            };
            match &pool {
                Some(pool) => pool.in_place_scope(|scope| {
                    run(&|k| {
                        if k < jobs {
                            scope.spawn(move |_| worker());
                            true
                        } else {
                            thread(k)
                        }
                    })
                }),
                None => run(&thread),
            }
        });
        if let Some(payload) = panic {
            resume_unwind(payload);
        }
        outcome?;
        if sequential {
            for f in rest {
                let f = f
                    .into_inner()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .expect("no family was started");
                families.push(Self::family(&f, shared, ids)?);
            }
        }
        // The orders of the families merged by the workers' records.
        for family in families.iter() {
            order_count = order_count.max(family.orders.iter().map(|&o| o + 1).max().unwrap_or(0));
        }
        Ok(order_count)
    }

    fn family(f: &FamilyFile, shared: &Shared<'_>, ids: &mut impl Ids) -> RusticolResult<Family> {
        let (file, contents, seeds) = (shared.file, shared.contents, shared.seeds);
        let full = super::bounds::check_legs(file.legs).map_err(invalid)?;
        let mut covered = 0u64;
        for &(mask, mass) in &f.sequence {
            require(
                mask != 0 && mask & covered == 0 && mass < file.masses,
                "family reading",
            )?;
            covered |= mask;
        }
        require(covered == full, "family reading does not cover every leg")?;
        if let Some(refusal) = super::bounds::admission_refusal(f.sequence.len(), f.rank) {
            return Err(invalid(format!("family rank: {refusal}")));
        }
        let leaves = f
            .leaves
            .iter()
            .map(|leaf| {
                require(leaf.seed < seeds, "leaf seed index")?;
                Ok(Leaf {
                    seed: u32::try_from(leaf.seed).map_err(|_| invalid("leaf seed index"))?,
                    weight: ids.leaf_weight(&leaf.weight)?,
                })
            })
            .collect::<RusticolResult<Vec<_>>>()?;
        let derived = links::derive(f, file, shared.rows, shared.content_rows, shared.dressed)?;
        let dressed = shared.dressed.is_some();
        // A dressed-row plan's objects carry one column; each trace step
        // closes with the seed key its leaves share (`keys`, per step).
        let object_columns = if dressed { 1 } else { file.columns };
        let mut keys: Vec<Option<u32>> = Vec::new();
        let mut row_traces: Vec<Option<RowTrace>> = Vec::new();
        let mut steps: Vec<Step> = Vec::with_capacity(f.steps.len());
        let mut consumed = vec![false; f.steps.len()];
        let mut factors = BTreeSet::new();
        let mut instances = BTreeSet::new();
        let mut currents = BTreeSet::new();
        for (index, s) in f.steps.iter().enumerate() {
            let rows = derived.rows[index];
            require(
                s.rows.is_none_or(|written| written == rows),
                "step rows differ from the derived rows",
            )?;
            let rank_out = s.rank_in + s.degree;
            let trace = usize::try_from(s.trace).ok();
            if let Some(trace) = trace {
                require(trace < f.orders.len(), "trace accumulator index")?;
                require(
                    (dressed || rows == 1) && s.d_alpha == s.d_out && s.out == 0,
                    "trace of an open object",
                )?;
                require(rank_out <= f.rank, "a trace step above the family rank")?;
            }
            let mut step_key: Option<u32> = None;
            let mut edges = Vec::with_capacity(s.edges.len());
            for (e, links) in s.edges.iter().zip(&derived.links[index]) {
                require(
                    e.links.as_ref().is_none_or(|written| written == links),
                    "row links differ from the derived links",
                )?;
                require(e.factor < file.factors.len(), "edge factor index")?;
                let content = file.factors[e.factor].0;
                let c = &contents[content];
                require(
                    c.d_out == s.d_out && c.degree <= s.degree,
                    "edge content does not fit its step",
                )?;
                let (source, source_rank, source_rows) = match (e.leaf, e.child) {
                    (leaf, -1) if leaf >= 0 => {
                        require(s.seeded, "leaf edge of an open step")?;
                        require((leaf as usize) < leaves.len(), "edge leaf index")?;
                        require(c.d_in == s.d_alpha, "seed does not fit its content")?;
                        let seed_rows = if dressed { 1 } else { file.rows };
                        (Source::Leaf(leaf as usize), 0, seed_rows)
                    }
                    (-1, child) if child >= 0 => {
                        let child = child as usize;
                        require(!s.seeded, "child edge of a seeded step")?;
                        require(child < index, "child step after its parent")?;
                        require(!consumed[child], "a step output feeds two edges")?;
                        consumed[child] = true;
                        let previous = &steps[child];
                        require(
                            previous.trace.is_none()
                                && previous.d_alpha == s.d_alpha
                                && previous.d_out == c.d_in,
                            "child object does not fit its edge",
                        )?;
                        (Source::Step(child), previous.rank_out, previous.rows)
                    }
                    _ => return Err(invalid("edge needs one leaf or one child")),
                };
                if dressed {
                    let key = match source {
                        Source::Leaf(leaf) => Some(leaves[leaf].seed),
                        Source::Step(child) => keys[child],
                    };
                    require(
                        step_key.is_none() || step_key == key,
                        "a dressed-row step joins leaves of different seed keys",
                    )?;
                    step_key = key;
                }
                require(source_rank <= s.rank_in, "source rank above step rank")?;
                // Every link a triple in range: each column's largest value.
                let mut most = [0u32; 3];
                for link in links.chunks_exact(3) {
                    most = [
                        most[0].max(link[0]),
                        most[1].max(link[1]),
                        most[2].max(link[2]),
                    ];
                }
                require(
                    links.len().is_multiple_of(3)
                        && (links.is_empty()
                            || ((most[0] as usize) < rows
                                && (most[1] as usize) < source_rows
                                && (most[2] as usize) < c.rows)),
                    "row link out of range",
                )?;
                edges.push(Edge {
                    source,
                    factor: e.factor,
                    content,
                    source_rank,
                    products: ids.table(source_rank, c.degree),
                    links: expand_links(links, object_columns)?,
                });
            }
            require(!edges.is_empty(), "a step without edges")?;
            if dressed {
                keys.push(step_key);
                row_traces.push(match (trace, &derived.born[index]) {
                    (Some(_), Some(born)) => Some(RowTrace {
                        key: step_key.ok_or_else(|| invalid("a dressed trace without a seed"))?,
                        rows: born.clone(),
                    }),
                    _ => None,
                });
            }
            let shape = StepShape {
                seeded: s.seeded,
                d_alpha: s.d_alpha,
                rank_in: s.rank_in,
            };
            let (split, costs) = choose_form(&shape, &edges, shared, ids)?;
            release_split_links(&mut edges, &split);
            match &split {
                None => factors.extend(edges.iter().map(|edge| edge.factor)),
                Some(split) => {
                    instances.extend(split.groups.iter().map(|group| group.instance));
                    currents.extend(split.parts.iter().flatten().map(|part| part.current));
                }
            }
            steps.push(Step {
                seeded: s.seeded,
                trace,
                rows,
                d_alpha: s.d_alpha,
                d_out: s.d_out,
                degree: s.degree,
                rank_in: s.rank_in,
                rank_out,
                edges,
                split,
                costs,
                layout: RowLayout::Identity,
            });
        }
        for (index, step) in steps.iter().enumerate() {
            require(
                consumed[index] == step.trace.is_none(),
                "every open object feeds exactly one edge",
            )?;
        }
        Ok(Family {
            sequence: f.sequence.clone(),
            rank: f.rank,
            orders: f.orders.clone(),
            leaves,
            steps,
            factors: factors.into_iter().collect(),
            vertices: instances.into_iter().collect(),
            currents: currents.into_iter().collect(),
            row_traces,
            support: None,
            walk: WalkCache::default(),
            dependents: DependentsCache::default(),
        })
    }

    fn forward(
        forward: &ForwardFile,
        file: &PlanFile,
        contents: &[Content],
        families: &[Family],
        tables: &mut Tables,
    ) -> RusticolResult<Vec<State>> {
        let mut states: Vec<State> = Vec::with_capacity(forward.states.len());
        for (index, s) in forward.states.iter().enumerate() {
            require(s.factor < file.factors.len(), "state factor index")?;
            let content = file.factors[s.factor].0;
            let c = &contents[content];
            let parent = usize::try_from(s.parent).ok();
            let (source_rows, source_rank) = match parent {
                None => {
                    require(s.seeded && c.d_in == s.d_alpha, "root state")?;
                    (1, 0)
                }
                Some(parent) => {
                    require(parent < index && !s.seeded, "state parent")?;
                    let p = &states[parent];
                    require(
                        p.d_out == c.d_in && p.d_alpha == s.d_alpha,
                        "state does not fit its parent",
                    )?;
                    (p.rows, p.rank)
                }
            };
            require(
                c.d_out == s.d_out && c.degree == s.degree && s.rank == source_rank + s.degree,
                "state shape",
            )?;
            for link in s.links.chunks(3) {
                require(
                    link.len() == 3
                        && (link[0] as usize) < s.rows
                        && (link[1] as usize) < source_rows
                        && (link[2] as usize) < c.rows,
                    "state row link",
                )?;
            }
            let closures = s
                .closures
                .iter()
                .map(|closure| {
                    let family = families
                        .get(closure.family)
                        .ok_or_else(|| invalid("closure family index"))?;
                    require(
                        closure.accumulator < family.orders.len()
                            && closure.seed < file.seeds.len()
                            && closure.rows.len() == s.rows
                            && s.d_alpha == s.d_out,
                        "state closure",
                    )?;
                    require(
                        closure
                            .rows
                            .iter()
                            .all(|&r| r < 0 || (r as usize) < file.rows),
                        "closure seed row",
                    )?;
                    require(
                        closure
                            .relabel
                            .is_none_or(|(sign, _)| sign == 1 || sign == -1),
                        "closure frame map sign",
                    )?;
                    Ok(Closure {
                        family: closure.family,
                        accumulator: closure.accumulator,
                        seed: closure.seed,
                        weight: exact(&closure.weight)?,
                        rows: closure
                            .rows
                            .iter()
                            .map(|&r| usize::try_from(r).ok())
                            .collect(),
                        relabel: closure.relabel,
                    })
                })
                .collect::<RusticolResult<Vec<_>>>()?;
            if let Some(parent) = parent {
                states[parent].children += 1;
            }
            states.push(State {
                parent,
                factor: s.factor,
                content,
                seeded: s.seeded,
                rows: s.rows,
                d_alpha: s.d_alpha,
                d_out: s.d_out,
                source_rank,
                rank: s.rank,
                products: tables.get(source_rank, c.degree),
                links: expand_links(&s.links, 1)?,
                closures,
                children: 0,
            });
        }
        Ok(states)
    }

    fn merged(
        merged: &MergedFile,
        shared: &Shared<'_>,
        families: &[Family],
        tables: &mut Tables,
        split_inputs: &mut SplitInputs,
    ) -> RusticolResult<Merged> {
        let (file, contents) = (shared.file, shared.contents);
        let complex = |pair: &[String; 2]| -> RusticolResult<[Rational; 2]> {
            Ok([exact(&pair[0])?, exact(&pair[1])?])
        };
        require(
            merged.families.windows(2).all(|w| w[0] < w[1])
                && merged.families.iter().all(|&f| f < families.len()),
            "merged families",
        )?;
        let entries = merged
            .entries
            .iter()
            .map(|entry| {
                require(entry.seed < shared.seeds, "entry seed index")?;
                Ok(Entry {
                    seed: entry.seed,
                    weight: complex(&entry.weight)?,
                })
            })
            .collect::<RusticolResult<Vec<_>>>()?;
        let mut weights: Vec<[Rational; 2]> = Vec::new();
        let mut weight_index: HashMap<[Rational; 2], usize> = HashMap::new();
        let mut variants: Vec<Vec<Option<(i8, u64)>>> = vec![Vec::new(); families.len()];
        let mut last_chunk: Vec<Option<usize>> = vec![None; families.len()];
        let mut chunk_of = Vec::with_capacity(merged.states.len());
        let mut start = 0;
        for (k, &end) in merged.chunks.iter().enumerate() {
            require(
                end > start && end <= merged.states.len(),
                "merged chunk bounds",
            )?;
            chunk_of.extend(std::iter::repeat_n(k, end - start));
            start = end;
        }
        require(
            start == merged.states.len(),
            "merged chunks cover every state",
        )?;
        let mut states: Vec<MergedState> = Vec::with_capacity(merged.states.len());
        for (index, s) in merged.states.iter().enumerate() {
            let mut edges = Vec::with_capacity(s.edges.len());
            let mut edge_weights = Vec::with_capacity(s.edges.len());
            for e in &s.edges {
                require(e.factor < file.factors.len(), "merged edge factor index")?;
                let content = file.factors[e.factor].0;
                let c = &contents[content];
                require(
                    c.d_out == s.d_out && c.degree <= s.degree,
                    "merged edge content does not fit its state",
                )?;
                let (source, source_rank, source_rows) = match (e.entry, e.parent) {
                    (entry, -1) if entry >= 0 => {
                        require(s.seeded, "entry edge of an open state")?;
                        require((entry as usize) < entries.len(), "merged entry index")?;
                        require(c.d_in == s.d_alpha, "entry does not fit its content")?;
                        (Source::Leaf(entry as usize), 0, file.rows)
                    }
                    (-1, parent) if parent >= 0 => {
                        let parent = parent as usize;
                        require(!s.seeded, "parent edge of a seeded state")?;
                        require(parent < index, "parent state after its child")?;
                        require(
                            chunk_of[parent] == chunk_of[index],
                            "a merged edge crosses a chunk",
                        )?;
                        let previous = &states[parent];
                        require(
                            previous.closure.is_none()
                                && previous.step.d_alpha == s.d_alpha
                                && previous.step.d_out == c.d_in,
                            "parent object does not fit its edge",
                        )?;
                        states[parent].readers += 1;
                        let previous = &states[parent].step;
                        (Source::Step(parent), previous.rank_out, previous.rows)
                    }
                    _ => return Err(invalid("merged edge needs one entry or one parent")),
                };
                require(source_rank <= s.rank_in, "source rank above state rank")?;
                for link in e.links.chunks(3) {
                    require(
                        link.len() == 3
                            && (link[0] as usize) < s.rows
                            && (link[1] as usize) < source_rows
                            && (link[2] as usize) < c.rows,
                        "merged row link out of range",
                    )?;
                }
                edges.push(Edge {
                    source,
                    factor: e.factor,
                    content,
                    source_rank,
                    products: tables.get(source_rank, c.degree),
                    links: expand_links(&e.links, file.columns)?,
                });
                edge_weights.push(
                    e.weight
                        .as_ref()
                        .map(|pair| {
                            let value = complex(pair)?;
                            let next = weights.len();
                            Ok(*weight_index.entry(value.clone()).or_insert_with(|| {
                                weights.push(value);
                                next
                            }))
                        })
                        .transpose()?,
                );
            }
            require(!edges.is_empty(), "a merged state without edges")?;
            let closure = s
                .closure
                .as_ref()
                .map(|closure| {
                    let family = families
                        .get(closure.family)
                        .ok_or_else(|| invalid("closure family index"))?;
                    require(
                        merged.families.binary_search(&closure.family).is_ok()
                            && closure.accumulator < family.orders.len()
                            && s.rows == 1
                            && s.d_alpha == s.d_out
                            && s.rank_in + s.degree <= family.rank
                            && closure
                                .relabel
                                .is_none_or(|(sign, _)| sign == 1 || sign == -1),
                        "merged closure",
                    )?;
                    let list = &mut variants[closure.family];
                    let variant = match list.iter().position(|v| *v == closure.relabel) {
                        Some(found) => found,
                        None => {
                            list.push(closure.relabel);
                            list.len() - 1
                        }
                    };
                    last_chunk[closure.family] = Some(chunk_of[index]);
                    Ok(MergedClosure {
                        family: closure.family,
                        accumulator: closure.accumulator,
                        variant,
                    })
                })
                .transpose()?;
            let shape = StepShape {
                seeded: s.seeded,
                d_alpha: s.d_alpha,
                rank_in: s.rank_in,
            };
            let mut ids = Registries {
                tables,
                split_inputs,
                leaf_weights: &mut LeafWeights::default(),
            };
            let (split, costs) = choose_form(&shape, &edges, shared, &mut ids)?;
            release_split_links(&mut edges, &split);
            states.push(MergedState {
                step: Step {
                    seeded: s.seeded,
                    trace: None,
                    rows: s.rows,
                    d_alpha: s.d_alpha,
                    d_out: s.d_out,
                    degree: s.degree,
                    rank_in: s.rank_in,
                    rank_out: s.rank_in + s.degree,
                    edges,
                    split,
                    costs,
                    layout: RowLayout::Identity,
                },
                weights: edge_weights,
                closure,
                readers: 0,
            });
        }
        for state in &states {
            require(
                state.closure.is_some() == (state.readers == 0),
                "every open merged state is read and every closing one is not",
            )?;
        }
        for &family in &merged.families {
            require(
                last_chunk[family].is_some(),
                "a merged family without closures",
            )?;
        }
        let mut layout = Vec::with_capacity(merged.chunks.len());
        let mut start = 0;
        for &end in &merged.chunks {
            layout.push(ChunkLayout::of(&states, start..end));
            start = end;
        }
        Ok(Merged {
            families: merged.families.clone(),
            entries,
            states,
            chunks: merged.chunks.clone(),
            weights,
            variants,
            last_chunk,
            layout,
        })
    }

    /// Families grouped by NinjaRS bucket `(propagators, rank)`, buckets in
    /// ascending order and families in plan order within a bucket.
    pub fn buckets(&self) -> BTreeMap<(usize, usize), Vec<usize>> {
        let mut out: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for (index, family) in self.families.iter().enumerate() {
            out.entry((family.propagators(), family.rank))
                .or_default()
                .push(index);
        }
        out
    }

    /// Lane vectors of one fused factor.
    pub fn factor_len(&self, factor: usize) -> usize {
        let content = &self.contents[self.factors[factor].0];
        content.rows * content.factor_row()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn links_expand_over_columns() {
        let links = expand_links(&[1, 0, 2, 0, 1, 1], 2).unwrap();
        let triples: Vec<_> = links.iter().map(|l| (l.output, l.input, l.block)).collect();
        assert_eq!(triples, [(2, 0, 2), (3, 1, 2), (0, 2, 1), (1, 3, 1)]);
        assert!(expand_links(&[1, 0], 1).is_err());
    }

    #[test]
    fn rejects_other_schemas() {
        let text = br#"{"schema":3,"legs":4,"rows":1,"helicities":[],"columns":1,"average":1,
            "born_components":0,"constants":0,"masses":0,"block_rows":[],"kernels":[],
            "contents":[],"factors":[],"seed_classes":[],"seeds":[],"families":[],"forward":null}"#;
        let error = LoopProgramV4::load(text).unwrap_err();
        assert!(error.message().contains("schema"), "{error}");
    }

    /// The `Debug` form of the derived tables (`binary::program_digest`'s
    /// input) is a function of their content: the diagonal index prints in
    /// key order whatever the insertion order (a `HashMap` printed its
    /// per-instance random order, so two loads of one plan digested
    /// differently), and a family's walk cache prints the same before and
    /// after its first walk.
    #[test]
    fn derived_tables_debug_canonically() {
        let keys: Vec<_> = (0..64)
            .map(|k| (k % 7, k / 7, k % 2 == 0, 1 + k % 3))
            .collect();
        let gathers = |order: &mut dyn Iterator<Item = usize>| {
            let mut gathers = Gathers::default();
            for id in order {
                gathers.diagonals.insert(keys[id], id);
            }
            format!("{gathers:?}")
        };
        assert_eq!(
            gathers(&mut (0..keys.len())),
            gathers(&mut (0..keys.len()).rev())
        );
        let walk = WalkCache::default();
        let before = format!("{walk:?}");
        walk.get_or_init(|| Walk {
            written: vec![Some(vec![true])],
            traces: vec![None],
        });
        assert_eq!(format!("{walk:?}"), before);
        let dependents = DependentsCache::default();
        let before = format!("{dependents:?}");
        dependents.get_or_init(Dependents::default);
        assert_eq!(format!("{dependents:?}"), before);
    }

    /// A dressed-row plan (schema 5) of one bubble family over a leg of two
    /// helicity rows and three basis elements, whose trace steps close with
    /// seed keys of class weights `weights` (one key per entry; each its own
    /// seeded leaf and trace step into accumulator 0).
    fn dressed(weights: &[[i64; 3]]) -> LoopProgramV4 {
        let weights: Vec<Vec<[String; 2]>> = weights
            .iter()
            .map(|w| w.iter().map(|x| [x.to_string(), "0".into()]).collect())
            .collect();
        dressed_exact(&weights)
    }

    /// [`dressed`] over as many basis elements as each key has weights,
    /// exact complex weights `[re, im]`.
    fn dressed_exact(weights: &[Vec<[String; 2]>]) -> LoopProgramV4 {
        use serde_json::json;
        let width = weights[0].len();
        let term = |row: usize, kernel: usize| {
            json!({"slots": [], "dimensions": [], "vertex": -1, "split": [],
                   "rows": [[row, []]],
                   "bindings": [{"kernel": kernel, "inputs": [], "entries": [0]}]})
        };
        let mut steps = Vec::new();
        let mut leaves = Vec::new();
        for key in 0..weights.len() {
            leaves.push(json!({"seed": key, "weight": "3"}));
            steps.push(json!({"seeded": true, "trace": -1, "out": 2, "d_alpha": 1,
                "d_out": 1, "degree": 0, "rank_in": 0,
                "edges": [{"leaf": key, "child": -1, "factor": 0}]}));
            steps.push(json!({"seeded": false, "trace": 0, "out": 0, "d_alpha": 1,
                "d_out": 1, "degree": 0, "rank_in": 0,
                "edges": [{"leaf": -1, "child": 2 * key, "factor": 1}]}));
        }
        let classes: Vec<_> = weights
            .iter()
            .map(|w| {
                let columns: Vec<_> = w.iter().map(|[re, im]| json!([[0, re, im]])).collect();
                json!({ "columns": columns })
            })
            .collect();
        let column_rows: Vec<_> = (0..2 * width).map(|o| json!([o / width])).collect();
        let column_weights: Vec<_> = (0..2 * width).map(|o| o % width).collect();
        let seeds: Vec<_> = (0..weights.len())
            .map(|c| json!({"classes": [[c, "1", "0"]]}))
            .collect();
        let plan = json!({
            "schema": 5, "legs": 2, "rows": 2, "helicities": [[0, 1], [0]],
            "columns": 2 * width,
            "average": 1, "born_components": 1, "constants": 2, "masses": 1,
            "block_rows": [],
            "kernels": [{"inputs": [], "outputs": [[[0, []]]]},
                        {"inputs": [], "outputs": [[[1, []]]]}],
            "contents": [
                {"d_in": 1, "d_out": 1, "degree": 0, "rows": 2, "mask": 1,
                 "row_helicities": [[0], [1]], "fused": [[0, 0, 0, 0, 0, 0]],
                 "terms": [term(0, 0), term(1, 1)]},
                {"d_in": 1, "d_out": 1, "degree": 0, "rows": 1, "mask": 2,
                 "row_helicities": [[0]], "fused": [[0, 0, 0, 0, 0, 0]],
                 "terms": [term(0, 1)]}],
            "factors": [[0, 0], [1, 1]],
            "seed_classes": classes, "seeds": seeds,
            "families": [{"sequence": [[1, 0], [2, 0]], "rank": 0, "orders": [0],
                          "leaves": leaves, "steps": steps}],
            "forward": null, "merged": null,
            "column_rows": column_rows,
            "column_weights": column_weights, "dressed": true,
        });
        LoopProgramV4::load(&serde_json::to_vec(&plan).unwrap()).unwrap()
    }

    /// M-LIT lit-fold F1d: a stored column is dependent on another of the
    /// same accumulator and Born row exactly when every key closing into the
    /// accumulator weights the two in one exact ratio (`c`); a ratio that
    /// differs between the keys leaves both columns reduced, and a seeded
    /// plan has none.
    #[test]
    fn dressed_columns_in_one_exact_ratio_are_dependent() {
        let r = |x: i64| [Rational::from(x), Rational::from(0)];
        let one = dressed(&[[1, 2, -3]]);
        let found = one.dependents_of(&one.families[0]);
        assert_eq!(
            found.columns,
            [vec![
                (0, 1, r(2)),
                (0, 2, r(-3)),
                (3, 4, r(2)),
                (3, 5, r(-3))
            ]]
        );
        assert_eq!(
            found.dependent,
            [vec![false, true, true, false, true, true]]
        );
        assert_eq!(found.of(0, 3), 2..4);
        assert_eq!(found.of(0, 1), 2..2);
        // Two keys: t = 1 is twice t = 0 under both, t = 2 is 3 and 5 times.
        let two = dressed(&[[1, 2, 3], [1, 2, 5]]);
        let found = two.dependents_of(&two.families[0]);
        assert_eq!(found.columns, [vec![(0, 1, r(2)), (3, 4, r(2))]]);
        // One key with one non-zero weight: nothing is dependent.
        let lone = dressed(&[[0, 7, 0]]);
        assert!(lone.dependents_of(&lone.families[0]).is_empty());
    }

    /// Rank r: a column whose key vector is an exact combination of earlier
    /// independent ones (the pivots) is formed from them, one entry per
    /// pivot (real and complex coefficients, rank 2 and 3); a rank-1
    /// dependent of such a column is formed from the same pivots; a
    /// coefficient beyond [`COMBINATION_BITS`] leaves the column reduced.
    #[test]
    fn dressed_columns_in_the_span_of_others_are_combinations() {
        let q = |re: i64, im: i64| [Rational::from(re), Rational::from(im)];
        let half = |re: i64| [Rational::from((re, 2)), Rational::from(0)];
        let exact = |keys: &[&[(i64, i64)]]| {
            let weights: Vec<Vec<[String; 2]>> = keys
                .iter()
                .map(|w| w.iter().map(|(a, b)| [a.to_string(), b.to_string()]).collect())
                .collect();
            dressed_exact(&weights)
        };
        // Rank 2, real: v2 = v0 + v1.
        let plan = dressed(&[[1, 0, 1], [0, 1, 1]]);
        let found = plan.dependents_of(&plan.families[0]);
        assert_eq!(
            found.columns,
            [vec![
                (0, 2, q(1, 0)),
                (1, 2, q(1, 0)),
                (3, 5, q(1, 0)),
                (4, 5, q(1, 0))
            ]]
        );
        assert_eq!(
            found.dependent,
            [vec![false, false, true, false, false, true]]
        );
        // Rank 2, complex: v2 = (2 - i) v0 + 3i v1.
        let plan = exact(&[&[(1, 1), (0, 1), (0, 1)], &[(2, 0), (1, -1), (7, 1)]]);
        let found = plan.dependents_of(&plan.families[0]);
        assert_eq!(
            found.columns,
            [vec![
                (0, 2, q(2, -1)),
                (1, 2, q(0, 3)),
                (3, 5, q(2, -1)),
                (4, 5, q(0, 3))
            ]]
        );
        // Rank 3: v3 = 3/2 v0 + 1/2 v1 + 5/2 v2.
        let plan = dressed_exact(
            &[[1, 1, 0, 2], [0, 1, 1, 3], [1, 0, 1, 4]]
                .map(|w| w.map(|x| [x.to_string(), "0".into()]).to_vec()),
        );
        let found = plan.dependents_of(&plan.families[0]);
        assert_eq!(
            found.columns,
            [vec![
                (0, 3, half(3)),
                (1, 3, half(1)),
                (2, 3, half(5)),
                (4, 7, half(3)),
                (5, 7, half(1)),
                (6, 7, half(5))
            ]]
        );
        assert_eq!(
            found.dependent,
            [vec![false, false, false, true, false, false, false, true]]
        );
        // A rank-1 dependent (v3 = 2 v2) of a combination (v2 = v0 + v1):
        // both formed from the pivots.
        let plan = exact(&[&[(1, 0), (0, 0), (1, 0), (2, 0)], &[(0, 0), (1, 0), (1, 0), (2, 0)]]);
        let found = plan.dependents_of(&plan.families[0]);
        assert_eq!(
            found.columns,
            [vec![
                (0, 2, q(1, 0)),
                (0, 3, q(2, 0)),
                (1, 2, q(1, 0)),
                (1, 3, q(2, 0)),
                (4, 6, q(1, 0)),
                (4, 7, q(2, 0)),
                (5, 6, q(1, 0)),
                (5, 7, q(2, 0))
            ]]
        );
        // v2 = 2^300 v0 + v1: beyond the bound, every column is reduced.
        let big = "2037035976334486086268445688409378161051468393665936250636140449354381299763336706183397376".to_string();
        let plan = dressed_exact(&[
            vec![["1".into(), "0".into()], ["0".into(), "0".into()], [big, "0".into()]],
            vec![["0".into(), "0".into()], ["1".into(), "0".into()], ["1".into(), "0".into()]],
        ]);
        assert!(plan.dependents_of(&plan.families[0]).is_empty());
    }
}

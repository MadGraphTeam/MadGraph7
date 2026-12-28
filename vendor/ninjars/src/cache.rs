//! A cache of master integrals by exact arguments.
//!
//! The loops of one event ask for the same masters again and again: in
//! g g > t t~ g each one about five times, over the loop groups and the two
//! loop directions. A master is a function of its arguments alone (the
//! provider's on-shell threshold and poles are fixed), so a value found here
//! has the bits that its evaluation would give, whatever event asked first,
//! and nothing needs to be forgotten between events: each family has a table
//! of fixed size, where a new value takes the place of the one in its slot.
//!
//! Loops share more boxes and triangles than that: one loop counts the
//! propagators of a box from another one, or the other way round, and asks for
//! the same function with its arguments permuted. When a call says in which of
//! the stability test's two directions its loops are (`Order`), the masters are
//! evaluated at one of these lists of arguments, the same whichever was asked
//! for. The value is still a function of the request alone. The two directions
//! take different lists: MadLoop judges a loop by the difference between its
//! two directions, and would not see the error of a value common to both.
use ninjars::Result;
use ninjars::fast::{C64, FastMaster, FastMasters};
use std::cmp::Ordering;

/// Slots per family. A page of four events of g g > t t~ g asks for about 3000
/// masters; the time was the same with 1024, 4096 and 16384 slots, and 7 %
/// longer with 256.
const SLOTS: usize = 2048;
/// Real numbers in the largest key: six invariants, four complex masses, mu².
const KEY: usize = 15;
const NONE: u32 = u32::MAX;

struct Table {
    /// Real numbers per slot: the key, then the values.
    key: usize,
    stride: usize,
    /// The hash of the key in each slot, 0 for an empty slot.
    tags: Vec<u64>,
    /// The place in the evaluation under way of a slot without its value yet.
    pending: Vec<u32>,
    data: Vec<f64>,
}

impl Table {
    fn new(key: usize, triples: usize, slots: usize) -> Self {
        let stride = key + 6 * triples;
        Self { key, stride, tags: vec![0; slots], pending: vec![NONE; slots], data: vec![0.; slots * stride] }
    }
    fn slot(&self, tag: u64) -> usize {
        // from the high bits, the best mixed
        (((tag >> 32) * self.tags.len() as u64) >> 32) as usize
    }
    fn holds(&self, slot: usize, tag: u64, key: &[f64]) -> bool {
        let stored = &self.data[slot * self.stride..][..self.key];
        self.tags[slot] == tag && stored.iter().zip(key).all(|(a, b)| a.to_bits() == b.to_bits())
    }
    fn values(&self, slot: usize, out: &mut [[C64; 3]]) {
        let stored = &self.data[slot * self.stride + self.key..(slot + 1) * self.stride];
        for (z, v) in out.iter_mut().flatten().zip(stored.as_chunks::<2>().0) {
            *z = C64::new(v[0], v[1]);
        }
    }
    fn store(&mut self, slot: usize, values: &[[C64; 3]]) {
        let stored = &mut self.data[slot * self.stride + self.key..(slot + 1) * self.stride];
        for (v, z) in stored.as_chunks_mut::<2>().0.iter_mut().zip(values.iter().flatten()) {
            *v = [z.re, z.im];
        }
    }
}

/// The number of invariants of a family with a table; None for the tadpoles,
/// a logarithm each, and for the bubbles of rank n+2, which are rare.
fn invariants(family: FastMaster) -> Option<usize> {
    match family {
        FastMaster::BubbleRank2 | FastMaster::BubbleRank3 => Some(1),
        FastMaster::C0 => Some(3),
        FastMaster::D0 => Some(6),
        FastMaster::A0 | FastMaster::BubbleRank4 => None,
    }
}

/// Which of the equivalent argument lists of a triangle or a box is evaluated.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Order {
    /// The one asked for.
    Asked,
    /// The smallest, for the loops in the first direction.
    Smallest,
    /// The largest, for the loops in the second direction.
    Largest,
}

/// The equivalent argument lists, D for the D/2 propagators of a loop: from
/// each propagator, both ways round. Entry i of a list is the place, in the
/// arguments asked for, of its argument i. The arguments are the invariants of
/// consecutive propagators, for a box those of its two diagonals, and the
/// masses; mu² stays last.
const fn lists<const A: usize, const D: usize>() -> [[usize; A]; D] {
    let n = D / 2;
    let mut all = [[A - 1; A]; D];
    let mut d = 0;
    while d < D {
        let (first, step) = (d % n, if d < n { 1 } else { n - 1 });
        let mut i = 0;
        while i < n {
            let a = (first + i * step) % n;
            let b = (a + step) % n;
            all[d][i] = if step == 1 { a } else { b };
            all[d][A - 1 - n + i] = A - 1 - n + a;
            if n == 4 && i < 2 {
                all[d][4 + i] = 4 + a % 2;
            }
            i += 1;
        }
        d += 1;
    }
    all
}
const TRIANGLES: [[usize; 7]; 6] = lists();
const BOXES: [[usize; 11]; 8] = lists();

fn chosen<const A: usize, const D: usize>(lists: &[[usize; A]; D], asked: &[C64], order: Order) -> [C64; A] {
    let wanted = if order == Order::Smallest { Ordering::Less } else { Ordering::Greater };
    let mut best = &lists[0];
    for list in &lists[1..] {
        let mut pairs = list.iter().zip(best).map(|(&a, &b)| (asked[a], asked[b]));
        let first = pairs.find(|(a, b)| a.re.to_bits() != b.re.to_bits() || a.im.to_bits() != b.im.to_bits());
        if first.is_some_and(|(a, b)| a.re.total_cmp(&b.re).then(a.im.total_cmp(&b.im)) == wanted) {
            best = list;
        }
    }
    best.map(|i| asked[i])
}

/// Round numbers have only high bits, and a product carries upwards only: the
/// shift brings them down for the next one.
fn mix(x: u64) -> u64 {
    let x = x.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^ (x >> 32)
}

/// The real numbers that make a row and their hash; None for complex
/// invariants or scale, which the provider refuses.
fn key_of(row: &[C64], invariants: usize, key: &mut [f64]) -> Option<u64> {
    let (head, rest) = row.split_at(invariants);
    let (masses, mu2) = rest.split_at(rest.len() - 1);
    if head.iter().chain(mu2).any(|z| z.im.to_bits() != 0) {
        return None;
    }
    let reals = head.iter().map(|z| z.re).chain(masses.iter().flat_map(|z| [z.re, z.im])).chain([mu2[0].re]);
    let mut hash = 0u64;
    for (k, x) in key.iter_mut().zip(reals) {
        *k = x;
        hash = mix(hash ^ x.to_bits());
    }
    Some(mix(hash) | 1)
}

pub struct CachedMasters<M> {
    /// For the calls that follow.
    pub order: Order,
    provider: M,
    slots: usize,
    /// BubbleRank2, BubbleRank3, C0 and D0, each made when first asked for.
    tables: [Option<Table>; 4],
    /// Set while the tables have slots without a value: still set at the next
    /// call when the evaluation returned an error or panicked.
    unfinished: bool,
    args: Vec<C64>,
    out: Vec<[C64; 3]>,
    ok: Vec<bool>,
    /// The slot of each row evaluated, and the rows that wait for one.
    owned: Vec<Option<usize>>,
    waiting: Vec<(usize, usize)>,
}

impl<M: FastMasters> CachedMasters<M> {
    pub fn new(provider: M) -> Self {
        Self::with_slots(provider, SLOTS)
    }
    fn with_slots(provider: M, slots: usize) -> Self {
        assert!(slots.is_power_of_two());
        Self {
            order: Order::Asked,
            provider,
            slots,
            tables: [None, None, None, None],
            unfinished: false,
            args: vec![],
            out: vec![],
            ok: vec![],
            owned: vec![],
            waiting: vec![],
        }
    }
}

impl<M: FastMasters> FastMasters for CachedMasters<M> {
    fn requires_scaleless_bubbles(&self) -> bool {
        self.provider.requires_scaleless_bubbles()
    }

    fn evaluate(&mut self, family: FastMaster, args: &[C64], out: &mut [[C64; 3]], ok: &mut [bool]) -> Result<()> {
        let (arity, width) = (family.arity(), family.outputs());
        let consistent = args.len() == ok.len() * arity && out.len() == ok.len() * width;
        let Some(invariants) = invariants(family).filter(|_| consistent) else {
            return self.provider.evaluate(family, args, out, ok);
        };
        if self.unfinished {
            self.tables = [None, None, None, None];
            self.unfinished = false;
        }
        let place = match family {
            FastMaster::BubbleRank2 => 0,
            FastMaster::BubbleRank3 => 1,
            FastMaster::C0 => 2,
            _ => 3,
        };
        // every argument is one real number, the masses two
        let length = 2 * arity - invariants - 1;
        let slots = self.slots;
        let table = self.tables[place].get_or_insert_with(|| Table::new(length, width, slots));
        self.args.clear();
        self.owned.clear();
        self.waiting.clear();
        let mut key = [0.; KEY];
        let key = &mut key[..length];
        for (row, asked) in args.chunks_exact(arity).enumerate() {
            let (triangle, square);
            let point = match family {
                FastMaster::C0 if self.order != Order::Asked => {
                    triangle = chosen(&TRIANGLES, asked, self.order);
                    &triangle[..]
                }
                FastMaster::D0 if self.order != Order::Asked => {
                    square = chosen(&BOXES, asked, self.order);
                    &square[..]
                }
                _ => asked,
            };
            let mut slot = None;
            if let Some(tag) = key_of(point, invariants, key) {
                let at = table.slot(tag);
                if table.holds(at, tag, key) {
                    if table.pending[at] == NONE {
                        table.values(at, &mut out[row * width..(row + 1) * width]);
                        ok[row] = true;
                    } else {
                        self.waiting.push((row, table.pending[at] as usize));
                    }
                    continue;
                }
                self.unfinished = true;
                table.tags[at] = tag;
                table.pending[at] = self.owned.len() as u32;
                table.data[at * table.stride..][..length].copy_from_slice(key);
                slot = Some(at);
            }
            self.waiting.push((row, self.owned.len()));
            self.owned.push(slot);
            self.args.extend_from_slice(point);
        }
        let rows = self.owned.len();
        if rows == 0 {
            return Ok(());
        }
        self.out.clear();
        self.out.resize(rows * width, [C64::ZERO; 3]);
        self.ok.clear();
        self.ok.resize(rows, false);
        self.provider.evaluate(family, &self.args, &mut self.out, &mut self.ok)?;
        for (i, slot) in self.owned.iter().enumerate() {
            // a later row of this evaluation may have taken the slot
            if let Some(at) = slot.filter(|&at| table.pending[at] == i as u32) {
                table.pending[at] = NONE;
                if self.ok[i] {
                    table.store(at, &self.out[i * width..(i + 1) * width]);
                } else {
                    table.tags[at] = 0;
                }
            }
        }
        self.unfinished = false;
        for &(row, i) in &self.waiting {
            out[row * width..(row + 1) * width].copy_from_slice(&self.out[i * width..(i + 1) * width]);
            ok[row] = self.ok[i];
        }
        Ok(())
    }

    fn evaluate_rescue(
        &mut self,
        family: FastMaster,
        args: &[ninjars::fast::dd::Cd],
        out: &mut [[ninjars::fast::dd::Cd; 3]],
        ok: &mut [bool],
    ) -> Result<bool> {
        self.provider.evaluate_rescue(family, args, out, ok)
    }
}

#[cfg(test)]
#[path = "cache_tests.rs"]
mod tests;

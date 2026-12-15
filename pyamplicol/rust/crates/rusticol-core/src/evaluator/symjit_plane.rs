// SPDX-License-Identifier: 0BSD

//! Standard SymJIT P-kernel loading, binding, and execution.
//!
//! The generic raw-plane extension applied to SymJIT 2.22 exposes the existing
//! P-kernel machine code through a stable `#[repr(C)]` descriptor. Rusticol
//! keeps those descriptors in a cold-built vector, so duplicate inputs and
//! intentional input/output aliases never require overlapping Rust
//! references. Scalar/SIMD dispatch and descriptor rebinding allocate nothing.

use crate::{RusticolError, RusticolResult};
use sha2::{Digest, Sha256};
use std::any::Any;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
#[cfg(any(test, feature = "python-generation-bridge"))]
use symjit::Compiler;
use symjit::{
    Applet, Application, Compiled, CompiledPlaneFunc, CompilerType, Config, Defuns,
    PlaneDescriptor as SymjitPlaneDescriptor, Storage,
};

const SYMJIT_APPLICATION_MAGIC: usize = 0x4056_8795_410d_08e9;
const SYMJIT_APPLICATION_STORAGE_VERSION: usize = 4;
const MAX_OPTIMIZATION_LEVEL: u8 = 3;

type PlaneKernelFn = CompiledPlaneFunc<f64>;

/// Logical shape of a plane-oriented SymJIT application.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct SymjitPlaneLayout {
    input_count: usize,
    output_count: usize,
    complex: bool,
}

impl SymjitPlaneLayout {
    #[cfg(test)]
    pub(crate) const fn real(input_count: usize, output_count: usize) -> Self {
        Self {
            input_count,
            output_count,
            complex: false,
        }
    }

    pub(crate) const fn complex(input_count: usize, output_count: usize) -> Self {
        Self {
            input_count,
            output_count,
            complex: true,
        }
    }

    pub(crate) const fn is_complex(self) -> bool {
        self.complex
    }

    pub(crate) fn input_plane_count(self) -> RusticolResult<usize> {
        self.input_count
            .checked_mul(if self.complex { 2 } else { 1 })
            .ok_or_else(|| {
                RusticolError::invalid_argument("SymJIT input plane count overflows usize")
            })
    }

    pub(crate) fn output_plane_count(self) -> RusticolResult<usize> {
        self.output_count
            .checked_mul(if self.complex { 2 } else { 1 })
            .ok_or_else(|| {
                RusticolError::invalid_argument("SymJIT output plane count overflows usize")
            })
    }

    pub(crate) fn plane_count(self) -> RusticolResult<usize> {
        let components = if self.complex { 2 } else { 1 };
        self.input_count
            .checked_add(self.output_count)
            .and_then(|count| count.checked_mul(components))
            .ok_or_else(|| RusticolError::invalid_argument("SymJIT plane count overflows usize"))
    }
}

/// A lifetime-tagged wrapper around SymJIT's stable raw plane descriptor.
///
/// Safe slice construction ties the tag to a real exclusive borrow. Runtime
/// schedulers may instead use the unsafe cached constructor, whose `'static`
/// tag permits owner-managed storage but does not extend any allocation's
/// lifetime.
#[derive(Debug)]
#[repr(transparent)]
pub(crate) struct SymjitRawPlane<'a> {
    descriptor: SymjitPlaneDescriptor<f64>,
    _lifetime: PhantomData<&'a mut [f64]>,
}

/// Single cold-path descriptor type used by Rusticol schedulers.
pub(crate) type PlaneDescriptor<'a> = SymjitRawPlane<'a>;

impl<'a> SymjitRawPlane<'a> {
    #[cfg(any(test, feature = "python-generation-bridge", feature = "loop-v2"))]
    pub(crate) fn from_slice(values: &'a mut [f64]) -> Self {
        Self {
            // SAFETY: The returned wrapper retains the exclusive slice
            // lifetime, so the allocation outlives every use of the raw
            // descriptor.
            descriptor: unsafe {
                SymjitPlaneDescriptor::from_raw_parts(values.as_mut_ptr(), values.len())
            },
            _lifetime: PhantomData,
        }
    }

    /// Creates a cold-binding descriptor without creating a Rust reference.
    ///
    /// # Safety
    ///
    /// `pointer` must remain allocated, aligned, and writable for `len`
    /// consecutive `f64` values during every invocation that receives this
    /// descriptor. The caller must prevent every later invocation or
    /// dereference after its allocation moves, reallocates, or drops, and
    /// synchronize all accesses.
    /// Duplicate descriptors and exact input/output aliases can be represented
    /// because this wrapper never creates overlapping Rust references. A
    /// complete kernel table rejects overlapping outputs and shifted or
    /// otherwise partial input/output overlaps.
    pub(crate) unsafe fn from_raw_parts(pointer: *mut f64, len: usize) -> RusticolResult<Self> {
        let pointer = if len == 0 && pointer.is_null() {
            NonNull::<f64>::dangling().as_ptr()
        } else {
            NonNull::new(pointer)
                .ok_or_else(|| {
                    RusticolError::invalid_argument(
                        "a non-empty SymJIT plane has a null data pointer",
                    )
                })?
                .as_ptr()
        };
        if pointer.addr() % std::mem::align_of::<f64>() != 0 {
            return Err(RusticolError::invalid_argument(
                "a SymJIT plane data pointer is not aligned for f64",
            ));
        }
        Ok(Self {
            descriptor: unsafe { SymjitPlaneDescriptor::from_raw_parts(pointer, len) },
            _lifetime: PhantomData,
        })
    }

    fn interval(&self) -> RusticolResult<Option<(usize, usize)>> {
        if self.descriptor.len == 0 {
            return Ok(None);
        }
        let start = self.descriptor.data.addr();
        let bytes = self
            .descriptor
            .len
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or_else(|| {
                RusticolError::invalid_argument("SymJIT plane byte length overflows usize")
            })?;
        let end = start.checked_add(bytes).ok_or_else(|| {
            RusticolError::invalid_argument("SymJIT plane address range overflows usize")
        })?;
        Ok(Some((start, end)))
    }

    pub(crate) const fn len(&self) -> usize {
        self.descriptor.len
    }
}

impl SymjitRawPlane<'static> {
    /// Creates a descriptor for an owner-managed, address-stable runtime cache.
    ///
    /// The returned `'static` tag is a storage convenience, not an allocation
    /// lifetime claim.
    ///
    /// # Safety
    ///
    /// The owning runtime must prevent every invocation or descriptor
    /// dereference after the backing allocation moves, reallocates, or drops;
    /// keep the memory aligned and writable for `len` values during each
    /// invocation; and synchronize all descriptor use. Rebinding must finish
    /// before the old allocation is invalidated.
    pub(crate) unsafe fn from_cached_raw_parts(
        pointer: *mut f64,
        len: usize,
    ) -> RusticolResult<Self> {
        unsafe { SymjitRawPlane::from_raw_parts(pointer, len) }
    }
}

/// The compiled code of one P-kernel. The `Applet` owns the executable
/// mappings referenced by the cached function pointers; the code is
/// read-only after sealing (the kernel reads `applet.params` and writes only
/// the caller's planes), so one copy serves every loader in the process.
pub(crate) struct SymjitPlaneCode {
    applet: Applet,
    optimization_level: u8,
    compression: bool,
    scalar: PlaneKernelFn,
    simd: Option<PlaneKernelFn>,
    simd_lanes: usize,
}

/// Loaded P-kernel: the shared compiled code and this loader's view of it.
pub(crate) struct SymjitPlaneKernel {
    code: Arc<SymjitPlaneCode>,
    display_path: PathBuf,
    layout: SymjitPlaneLayout,
}

impl std::ops::Deref for SymjitPlaneKernel {
    type Target = SymjitPlaneCode;

    fn deref(&self) -> &SymjitPlaneCode {
        &self.code
    }
}

/// The compiled code of every P-kernel loaded in this process, by the SHA-256
/// of its storage-v4 bytes and its plane layout.
///
/// SymJIT never releases the executable pages of compiled code (its
/// `Memory` leaks them by design, and each kernel occupies its own pages:
/// two memory maps), so compiling the same application again at every
/// artifact load (an on-the-fly artifact loads its model's kernel library,
/// about a thousand applications for the built-in SM) grew the process by
/// those pages and maps at every load until it reached `vm.max_map_count`.
/// The code is a function of these bytes alone: the loader configuration
/// and the host CPU check are fixed for the process, the parameter values
/// are inputs at evaluation. Entries are never evicted: the cache holds one
/// copy per distinct application loaded, which SymJIT keeps anyway.
///
/// Each key is compiled at most once at a time and, once it succeeds, never
/// again: concurrent loaders of the same key wait for the one build and
/// share it (a second, concurrent compile would leak its pages), loaders of
/// other keys compile in parallel (no lock is held across a compile). A
/// failed build leaves the key unbuilt, so the next loader tries again, and a
/// builder that panics settles its build as failed. A waiter receives the
/// outcome the slot holds when it wakes: normally its own build's kernel or
/// error, but a waiter overtaken by a retry that completed before it woke
/// receives that retry's kernel or its error.
type PlaneCodeKey = ([u8; 32], SymjitPlaneLayout);

#[derive(Default)]
struct PlaneCodeSlot {
    state: Mutex<PlaneCodeState>,
    settled: Condvar,
    /// Builds started for this key (successful or not).
    #[cfg_attr(not(test), allow(dead_code))]
    attempts: AtomicUsize,
}

#[derive(Default)]
struct PlaneCodeState {
    phase: PlaneCodePhase,
    /// The latest failed build of this key, by build number.
    failure: Option<(u64, RusticolError)>,
}

#[derive(Default)]
enum PlaneCodePhase {
    #[default]
    Empty,
    Building(u64),
    Ready(Arc<SymjitPlaneCode>),
}

type PlaneCodeSlots = Mutex<HashMap<PlaneCodeKey, Arc<PlaneCodeSlot>>>;

fn plane_code_cache() -> &'static PlaneCodeSlots {
    static CACHE: OnceLock<PlaneCodeSlots> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

static PLANE_CODE_BUILDS: AtomicUsize = AtomicUsize::new(0);
static PLANE_CODE_BUILD_NUMBER: AtomicU64 = AtomicU64::new(0);

fn plane_code_slot(key: PlaneCodeKey) -> Arc<PlaneCodeSlot> {
    plane_code_cache()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .entry(key)
        .or_default()
        .clone()
}

impl PlaneCodeSlot {
    fn settle(&self, build: u64, outcome: Result<Arc<SymjitPlaneCode>, RusticolError>) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        match outcome {
            Ok(code) => state.phase = PlaneCodePhase::Ready(code),
            Err(error) => {
                state.phase = PlaneCodePhase::Empty;
                state.failure = Some((build, error));
            }
        }
        self.settled.notify_all();
    }
}

/// Settles a build as failed if its builder unwinds before settling it.
struct BuildGuard<'slot> {
    slot: &'slot PlaneCodeSlot,
    build: u64,
    armed: bool,
}

impl Drop for BuildGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.slot.settle(
                self.build,
                Err(RusticolError::internal(
                    "the SymJIT kernel build of another loader panicked",
                )),
            );
        }
    }
}

/// The shared compiled code of `key`, built by `build` if no loader has
/// built it yet (documentation of `PlaneCodeKey`).
fn shared_plane_code(
    key: PlaneCodeKey,
    build: impl FnOnce() -> RusticolResult<SymjitPlaneCode>,
) -> RusticolResult<Arc<SymjitPlaneCode>> {
    let slot = plane_code_slot(key);
    let mut state = slot.state.lock().unwrap_or_else(PoisonError::into_inner);
    match &state.phase {
        PlaneCodePhase::Ready(code) => return Ok(code.clone()),
        PlaneCodePhase::Building(awaited) => {
            let awaited = *awaited;
            state = slot
                .settled
                .wait_while(state, |state| {
                    matches!(state.phase, PlaneCodePhase::Building(current) if current == awaited)
                })
                .unwrap_or_else(PoisonError::into_inner);
            if let PlaneCodePhase::Ready(code) = &state.phase {
                return Ok(code.clone());
            }
            // The awaited build failed (the latest failure is its own
            // unless a later build of this key failed meanwhile).
            return Err(match &state.failure {
                Some((_, error)) => error.clone(),
                None => RusticolError::internal("the awaited SymJIT kernel build failed"),
            });
        }
        // No build yet, or only failed ones: this loader builds.
        PlaneCodePhase::Empty => {}
    }
    let number = PLANE_CODE_BUILD_NUMBER.fetch_add(1, Ordering::Relaxed);
    state.phase = PlaneCodePhase::Building(number);
    drop(state);
    slot.attempts.fetch_add(1, Ordering::Relaxed);
    PLANE_CODE_BUILDS.fetch_add(1, Ordering::Relaxed);
    let mut guard = BuildGuard {
        slot: &slot,
        build: number,
        armed: true,
    };
    let built = build().map(Arc::new);
    guard.armed = false;
    slot.settle(number, built.clone());
    built
}

/// Distinct P-kernel applications compiled in this process so far.
#[cfg(feature = "python-generation-bridge")]
pub(crate) fn plane_code_cache_len() -> usize {
    plane_code_cache()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .values()
        .filter(|slot| {
            matches!(
                slot.state
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .phase,
                PlaneCodePhase::Ready(_)
            )
        })
        .count()
}

/// Kernels on pages that earlier, executed kernels vacated run their own
/// code (the self-test of SymJIT's instruction-cache flush for reused code
/// pages, which matters on aarch64; x86-64 is coherent and passes with or
/// without it).
///
/// Bypasses the process-wide kernel cache: each round compiles a kernel
/// with SymJIT's own translator (four shapes in turn, a different constant
/// each round, as upstream's `reused_code_pages` test), executes it,
/// compares its value bit for bit with the exact one (dyadic inputs) and
/// drops it, which frees its pages for the next round's kernel. Returns
/// `(rounds, reused)`, `reused` = the rounds whose kernel ran at an address
/// an earlier, executed and dropped kernel had used; an error when a value
/// differs, or when no round ran on a vacated address (then the self-test
/// would prove nothing).
#[cfg(any(test, feature = "python-generation-bridge"))]
pub(crate) fn reused_code_pages_selftest(rounds: usize) -> RusticolResult<(usize, usize)> {
    use num_complex::Complex;
    use symjit::{Composer, Slot, Translator};

    let (x, y) = (1.25_f64, -3.5_f64);
    let mut addresses = std::collections::HashSet::new();
    let mut reused = 0;
    for round in 0..rounds {
        let shape = round % 4;
        let c = round as f64 + 0.5;
        let expected = match shape {
            0 => x * c,
            1 => x + c,
            2 => x * y + c,
            _ => (x + c) * y,
        };
        let config = explicit_loader_config()?;
        let application = guard_symjit_panic(
            || -> Result<Application, String> {
                let text = |error: &dyn std::fmt::Display| error.to_string();
                let mut translator = Translator::new(config);
                translator.set_num_params(2);
                let k = Slot::Const(
                    translator
                        .append_constant(Complex::new(c, 0.0))
                        .map_err(|e| text(&e))?,
                );
                let (p, q) = (Slot::Param(0), Slot::Param(1));
                let built = match shape {
                    0 => translator.append_mul(&Slot::Out(0), &[p, k], 0),
                    1 => translator.append_add(&Slot::Out(0), &[p, k], 0),
                    2 => translator
                        .append_mul(&Slot::Temp(0), &[p, q], 0)
                        .and_then(|()| {
                            translator.append_add(&Slot::Out(0), &[Slot::Temp(0), k], 0)
                        }),
                    _ => translator
                        .append_add(&Slot::Temp(0), &[p, k], 0)
                        .and_then(|()| {
                            translator.append_mul(&Slot::Out(0), &[Slot::Temp(0), q], 0)
                        }),
                };
                built.map_err(|e| text(&e))?;
                translator.compile().map_err(|e| text(&e))
            },
            || format!("compile reused-code-pages kernel {round}"),
        )?
        .map_err(|error| {
            RusticolError::internal(format!(
                "could not compile reused-code-pages kernel {round}: {error}"
            ))
        })?;
        let address = application
            .as_applet()
            .scalar_ptr()
            .map(|kernel| kernel as usize)
            .ok_or_else(|| {
                RusticolError::internal("reused-code-pages kernel has no machine code")
            })?;
        if !addresses.insert(address) {
            reused += 1;
        }
        let got = application.evaluate_single(&[x, y]);
        if got.to_bits() != expected.to_bits() {
            return Err(RusticolError::evaluation(format!(
                "kernel {round} (shape {shape}) at {address:#x} computed {got:e}, \
                 expected {expected:e}: stale instructions on a reused code page?"
            )));
        }
        drop(application);
    }
    if reused == 0 {
        return Err(RusticolError::internal(format!(
            "no reused-code-pages kernel ran at an address an earlier kernel had \
             vacated ({rounds} rounds): the self-test proved nothing"
        )));
    }
    Ok((rounds, reused))
}

/// P-kernel builds started in this process so far (each compiles a kernel:
/// with the cache, one per distinct application, plus retries of failures).
#[cfg(feature = "python-generation-bridge")]
pub(crate) fn plane_code_builds() -> usize {
    PLANE_CODE_BUILDS.load(Ordering::Relaxed)
}

impl std::fmt::Debug for SymjitPlaneKernel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SymjitPlaneKernel")
            .field("display_path", &self.display_path)
            .field("layout", &self.layout)
            .field("optimization_level", &self.optimization_level)
            .field("compression", &self.compression)
            .field("simd_lanes", &self.simd_lanes)
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for SymjitPlaneCode {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SymjitPlaneCode")
            .field("optimization_level", &self.optimization_level)
            .field("compression", &self.compression)
            .field("simd_lanes", &self.simd_lanes)
            .finish_non_exhaustive()
    }
}

impl SymjitPlaneKernel {
    /// Loads, authenticates, recompiles, and seals a storage-v4 P-kernel.
    pub(crate) fn load_bytes(
        bytes: &[u8],
        display_path: impl Into<PathBuf>,
        layout: SymjitPlaneLayout,
    ) -> RusticolResult<Self> {
        let display_path = display_path.into();
        authenticate_storage_v4(bytes, &display_path)?;
        require_symjit_host_cpu(&display_path)?;

        let key: PlaneCodeKey = (Sha256::digest(bytes).into(), layout);
        let code = shared_plane_code(key, || Self::compile_code(bytes, &display_path, layout))?;
        Ok(Self {
            code,
            display_path,
            layout,
        })
    }

    /// Recompiles and seals an authenticated storage-v4 P-kernel.
    fn compile_code(
        bytes: &[u8],
        display_path: &Path,
        layout: SymjitPlaneLayout,
    ) -> RusticolResult<SymjitPlaneCode> {
        let display_path = display_path.to_path_buf();
        let mut loader_config = explicit_loader_config()?;
        loader_config.set_defuns(scalar_primitive_defuns()?);
        // Never on huge pages (`crate::symjit_huge_pages`).
        let stored = crate::symjit_huge_pages::without_huge_pages(bytes);
        let mut input = stored.as_ref();
        let mut application = guard_symjit_panic(
            || Application::load(&mut input, &loader_config),
            || format!("load plane application {}", display_path.display()),
        )?
        .map_err(|error| {
            RusticolError::compatibility(format!(
                "could not load SymJIT storage-v4 plane application {}: {error}",
                display_path.display()
            ))
        })?;
        if !input.is_empty() {
            return Err(RusticolError::integrity(format!(
                "SymJIT plane application {} has {} unauthenticated trailing bytes",
                display_path.display(),
                input.len()
            )));
        }
        let optimization_level = validate_application(&application, &display_path, layout)?;
        let compression = application.config.compress();

        // SIMD compilation is lazy in SymJIT. Calling this before sealing
        // guarantees that a supported SIMD kernel is retained by the Applet.
        guard_symjit_panic(
            || application.prepare_simd(),
            || {
                format!(
                    "prepare SIMD for plane application {}",
                    display_path.display()
                )
            },
        )?;
        validate_compiled_kernels(&application, &display_path)?;

        let applet = guard_symjit_panic(
            || application.seal(),
            || format!("seal plane application {}", display_path.display()),
        )?
        .map_err(|error| {
            RusticolError::evaluation(format!(
                "could not seal SymJIT plane application {}: {error}",
                display_path.display()
            ))
        })?;
        let scalar = applet.scalar_plane_kernel().ok_or_else(|| {
            RusticolError::compatibility(format!(
                "SymJIT plane application {} has no scalar raw-plane kernel",
                display_path.display()
            ))
        })?;
        let (simd, simd_lanes) = match applet.compiled_simd.as_ref() {
            Some(compiled) if compiled.support_indirect() => {
                (applet.simd_plane_kernel(), compiled.count_lanes())
            }
            _ => (None, 1),
        };
        validate_simd_lane_width(simd.is_some(), simd_lanes, &display_path)?;

        Ok(SymjitPlaneCode {
            applet,
            optimization_level,
            compression,
            scalar,
            simd,
            simd_lanes,
        })
    }

    pub(crate) fn input_plane_count(&self) -> usize {
        self.layout
            .input_plane_count()
            .expect("validated SymJIT input plane count")
    }

    pub(crate) fn output_plane_count(&self) -> usize {
        self.layout
            .output_plane_count()
            .expect("validated SymJIT output plane count")
    }

    /// Points per SIMD call (1 without a SIMD kernel).
    #[cfg(any(test, feature = "loop-v2"))]
    pub(crate) fn simd_lanes(&self) -> usize {
        self.simd_lanes
    }

    pub(crate) fn optimization_level(&self) -> u8 {
        self.optimization_level
    }

    pub(crate) fn compression(&self) -> bool {
        self.compression
    }

    /// Cold-binds safe, mutually disjoint slices into one stable descriptor
    /// table. The vector is never resized on the execution path.
    #[cfg(test)]
    pub(crate) fn bind<'kernel, 'planes>(
        &'kernel self,
        planes: Vec<&'planes mut [f64]>,
    ) -> RusticolResult<SymjitBoundPlaneKernel<'kernel, 'planes>> {
        let table = self.build_table(planes)?;
        Ok(SymjitBoundPlaneKernel {
            kernel: self,
            table,
        })
    }

    /// Cold-builds a descriptor table which is independent of the kernel
    /// borrow and can be cached by recurrence/eager runtimes.
    #[cfg(test)]
    pub(crate) fn build_table<'planes>(
        &self,
        planes: Vec<&'planes mut [f64]>,
    ) -> RusticolResult<SymjitPlaneTable<'planes>> {
        validate_slice_table(self.layout, &planes)?;
        let point_count = planes.first().map_or(0, |plane| plane.len());
        let descriptors = planes
            .into_iter()
            .map(|plane| {
                // SAFETY: The table carries `'planes`, retaining each
                // exclusive slice borrow for the descriptor's lifetime.
                unsafe { SymjitPlaneDescriptor::from_raw_parts(plane.as_mut_ptr(), plane.len()) }
            })
            .collect();
        Ok(SymjitPlaneTable {
            descriptors,
            point_count,
            input_plane_count: self.input_plane_count(),
            output_plane_count: self.output_plane_count(),
            simd_safe: true,
            _lifetime: PhantomData,
        })
    }

    /// Cold-binds raw planes after validating their shape and address ranges.
    /// Duplicate input planes and exact input/output aliases are valid.
    #[cfg(test)]
    pub(crate) fn bind_raw<'kernel, 'planes>(
        &'kernel self,
        planes: Vec<SymjitRawPlane<'planes>>,
    ) -> RusticolResult<SymjitBoundPlaneKernel<'kernel, 'planes>> {
        let table = self.build_raw_table(planes)?;
        Ok(SymjitBoundPlaneKernel {
            kernel: self,
            table,
        })
    }

    /// Cold-builds a reusable table from raw plane descriptors.
    pub(crate) fn build_raw_table<'planes>(
        &self,
        planes: Vec<PlaneDescriptor<'planes>>,
    ) -> RusticolResult<SymjitPlaneTable<'planes>> {
        self.build_raw_table_from_descriptors(&planes)
    }

    /// Cold-builds a reusable table while retaining the caller's descriptor
    /// vector and capacity for subsequent allocation-free row preparation.
    pub(crate) fn build_raw_table_from_descriptors<'planes>(
        &self,
        planes: &[PlaneDescriptor<'planes>],
    ) -> RusticolResult<SymjitPlaneTable<'planes>> {
        validate_raw_table(self.layout, planes)?;
        let point_count = planes.first().map_or(0, PlaneDescriptor::len);
        let input_plane_count = self.input_plane_count();
        let output_plane_count = self.output_plane_count();
        let simd_safe = validate_raw_aliases(input_plane_count, output_plane_count, planes)?;
        Ok(SymjitPlaneTable {
            descriptors: planes.iter().map(|plane| plane.descriptor).collect(),
            point_count,
            input_plane_count,
            output_plane_count,
            simd_safe,
            _lifetime: PhantomData,
        })
    }

    pub(crate) fn execute_table(
        &self,
        table: &mut SymjitPlaneTable<'_>,
        point_start: usize,
        point_count: usize,
    ) -> RusticolResult<()> {
        if table.input_plane_count != self.input_plane_count()
            || table.output_plane_count != self.output_plane_count()
        {
            return Err(RusticolError::invalid_argument(format!(
                "SymJIT plane table shape ({}, {}) does not match kernel shape ({}, {})",
                table.input_plane_count,
                table.output_plane_count,
                self.input_plane_count(),
                self.output_plane_count()
            )));
        }
        self.invoke_descriptors(table, point_start, point_count)
    }

    /// Validates a scheduler-owned raw descriptor slice on the cold path.
    ///
    /// Retained as the checked counterpart required by the generic unsafe raw
    /// callable contract. Current schedulers perform equivalent validation
    /// while constructing their authenticated row storage.
    #[allow(dead_code)]
    pub(crate) fn validate_raw_descriptors(
        &self,
        planes: &[PlaneDescriptor<'_>],
    ) -> RusticolResult<usize> {
        validate_raw_table(self.layout, planes)?;
        let _ = validate_raw_aliases(self.input_plane_count(), self.output_plane_count(), planes)?;
        Ok(planes.first().map_or(0, PlaneDescriptor::len))
    }

    /// Executes a scheduler-owned descriptor slice without allocating or
    /// copying its entries.
    ///
    /// # Safety
    ///
    /// [`Self::validate_raw_descriptors`] or equivalent scheduler-owned cold
    /// validation must previously have succeeded for the same descriptor
    /// shape. Every pointed-to allocation must still be live, synchronized,
    /// and cover `point_start..point_start + point_count`.
    /// When this kernel has a SIMD callable, every input byte range must be
    /// disjoint from every output byte range. A divergent SIMD block writes
    /// its epilogue before returning the replay signal, so an aliased output
    /// could otherwise destroy an input before scalar replay. Callers that
    /// need input/output aliases must use a cold-built [`SymjitPlaneTable`],
    /// which detects the overlap and disables SIMD.
    pub(crate) unsafe fn execute_raw_descriptors_unchecked(
        &self,
        planes: &[PlaneDescriptor<'_>],
        point_start: usize,
        point_count: usize,
    ) -> RusticolResult<()> {
        if planes.len() != self.layout.plane_count()? {
            return Err(RusticolError::invalid_argument(
                "SymJIT raw descriptor shape changed after cold validation",
            ));
        }
        let point_end = point_start.checked_add(point_count).ok_or_else(|| {
            RusticolError::invalid_argument("SymJIT plane execution range overflows usize")
        })?;
        if point_end > planes.first().map_or(0, PlaneDescriptor::len) {
            return Err(RusticolError::invalid_argument(
                "SymJIT raw descriptor range exceeds its validated plane capacity",
            ));
        }
        if point_count == 0 {
            return Ok(());
        }
        // `SymjitRawPlane` is transparent over the upstream `#[repr(C)]`
        // descriptor; the lifetime marker has no storage.
        let table = planes.as_ptr().cast::<SymjitPlaneDescriptor<f64>>();
        let failure = invoke_range(
            self.scalar,
            self.simd,
            self.simd_lanes,
            table,
            self.applet.params.as_ptr(),
            point_start,
            point_end,
        )?;
        if let Some(failure) = failure {
            return Err(RusticolError::evaluation(format!(
                "SymJIT plane application {} returned status {} from its scalar kernel at point index {}",
                self.display_path.display(),
                failure.status,
                failure.index
            )));
        }
        Ok(())
    }

    /// Invokes a prebuilt, validated descriptor table without allocating or
    /// changing its address. This is the only runtime method coupled to
    /// SymJIT's raw P-kernel callable.
    fn invoke_descriptors(
        &self,
        table: &SymjitPlaneTable<'_>,
        point_start: usize,
        point_count: usize,
    ) -> RusticolResult<()> {
        let point_end = point_start.checked_add(point_count).ok_or_else(|| {
            RusticolError::invalid_argument("SymJIT plane execution range overflows usize")
        })?;
        if point_end > table.point_count {
            return Err(RusticolError::invalid_argument(format!(
                "SymJIT plane execution range {point_start}..{point_end} exceeds point capacity {}",
                table.point_count
            )));
        }
        if point_count == 0 {
            return Ok(());
        }

        let failure = invoke_range(
            self.scalar,
            self.simd.filter(|_| table.simd_safe),
            self.simd_lanes,
            table.as_symjit_ptr(),
            self.applet.params.as_ptr(),
            point_start,
            point_end,
        )?;
        if let Some(failure) = failure {
            return Err(RusticolError::evaluation(format!(
                "SymJIT plane application {} returned status {} from its scalar kernel at point index {}",
                self.display_path.display(),
                failure.status,
                failure.index
            )));
        }
        Ok(())
    }
}

/// The single representation-sensitive descriptor table. Descriptors are
/// allocated and validated on the cold path and never resized while bound.
pub(crate) struct SymjitPlaneTable<'planes> {
    descriptors: Vec<SymjitPlaneDescriptor<f64>>,
    point_count: usize,
    input_plane_count: usize,
    output_plane_count: usize,
    /// False when any input byte range overlaps any output byte range.
    ///
    /// SymJIT's vector epilogue runs before it returns a lane-divergence
    /// signal. Such tables therefore use the scalar kernel from the outset so
    /// replay can never observe inputs clobbered by a speculative epilogue.
    simd_safe: bool,
    _lifetime: PhantomData<&'planes mut [f64]>,
}

impl SymjitPlaneTable<'_> {
    fn as_symjit_ptr(&self) -> *const SymjitPlaneDescriptor<f64> {
        self.descriptors.as_ptr()
    }

    #[cfg(test)]
    pub(crate) const fn point_count(&self) -> usize {
        self.point_count
    }

    #[cfg(test)]
    const fn simd_safe(&self) -> bool {
        self.simd_safe
    }
}

#[cfg(test)]
impl<'planes> SymjitPlaneTable<'planes> {
    /// Rebinds the existing descriptor allocation to a new set of raw planes.
    ///
    /// The vector allocation and address remain unchanged. Validation finishes
    /// before any slot is replaced.
    ///
    /// # Safety
    ///
    /// Every descriptor must remain allocated and writable for `'planes`. No
    /// execution may overlap this call, the old descriptors must no longer be
    /// used after rebinding begins, and the caller must synchronize access to
    /// the new storage until this table is rebound again or dropped. Any
    /// input/output alias must cover exactly the same byte range and be valid
    /// for the particular P-kernel operation being invoked.
    pub(crate) unsafe fn rebind_raw(
        &mut self,
        planes: &[PlaneDescriptor<'planes>],
    ) -> RusticolResult<()> {
        validate_raw_plane_count_and_ranges(self.descriptors.len(), planes)?;
        let simd_safe =
            validate_raw_aliases(self.input_plane_count, self.output_plane_count, planes)?;

        for (descriptor, plane) in self.descriptors.iter_mut().zip(planes) {
            *descriptor = plane.descriptor;
        }
        self.point_count = planes.first().map_or(0, PlaneDescriptor::len);
        self.simd_safe = simd_safe;
        Ok(())
    }
}

/// A stable, allocation-free hot binding of a P-kernel to split planes.
#[cfg(test)]
pub(crate) struct SymjitBoundPlaneKernel<'kernel, 'planes> {
    // Keep the Applet reachable for at least as long as every machine-code
    // function pointer invocation.
    kernel: &'kernel SymjitPlaneKernel,
    table: SymjitPlaneTable<'planes>,
}

#[cfg(test)]
impl std::fmt::Debug for SymjitBoundPlaneKernel<'_, '_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SymjitBoundPlaneKernel")
            .field("kernel", &self.kernel)
            .field("plane_count", &self.table.descriptors.len())
            .field("point_count", &self.table.point_count)
            .finish()
    }
}

#[cfg(test)]
impl SymjitBoundPlaneKernel<'_, '_> {
    pub(crate) fn execute_all(&mut self) -> RusticolResult<()> {
        self.execute_range(0, self.table.point_count)
    }

    /// Executes `[point_start, point_start + point_count)`.
    ///
    /// Scalar and SIMD calls both receive a point index. Unaligned heads and
    /// incomplete tails are dispatched through the scalar kernel.
    pub(crate) fn execute_range(
        &mut self,
        point_start: usize,
        point_count: usize,
    ) -> RusticolResult<()> {
        self.kernel
            .execute_table(&mut self.table, point_start, point_count)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct StatusFailure {
    index: usize,
    status: i32,
}

fn invoke_range(
    scalar: PlaneKernelFn,
    simd: Option<PlaneKernelFn>,
    simd_lanes: usize,
    table: *const SymjitPlaneDescriptor<f64>,
    params: *const f64,
    point_start: usize,
    point_end: usize,
) -> RusticolResult<Option<StatusFailure>> {
    catch_unwind(AssertUnwindSafe(|| {
        let mut point = point_start;

        if let Some(simd) = simd.filter(|_| simd_lanes > 1) {
            while point < point_end && !point.is_multiple_of(simd_lanes) {
                // SAFETY: The caller has validated every descriptor and the
                // point range; all allocations remain live for this call.
                let status = unsafe { scalar(std::ptr::null(), table, point, params) };
                if status != 0 {
                    return Some(StatusFailure {
                        index: point,
                        status,
                    });
                }
                point += 1;
            }

            while point_end - point >= simd_lanes {
                // SAFETY: As above; the SIMD row index starts an aligned block
                // wholly inside the validated interior.
                let status = unsafe { simd(std::ptr::null(), table, point, params) };
                if status != 0 {
                    // A nonzero vector status is SymJIT's lane-divergence
                    // signal when vector branching is disabled. Match the
                    // standard Applet contract by replaying every lane with
                    // the scalar kernel. Table callers disable SIMD for
                    // input/output aliases, because the speculative vector
                    // epilogue has already written outputs at this point.
                    for replay_point in point..point + simd_lanes {
                        // SAFETY: The aligned block lies entirely inside the
                        // validated range and scalar replay uses point indices.
                        let scalar_status =
                            unsafe { scalar(std::ptr::null(), table, replay_point, params) };
                        if scalar_status != 0 {
                            return Some(StatusFailure {
                                index: replay_point,
                                status: scalar_status,
                            });
                        }
                    }
                }
                point += simd_lanes;
            }
        }

        while point < point_end {
            // SAFETY: The scalar tail lies inside the validated point range.
            let status = unsafe { scalar(std::ptr::null(), table, point, params) };
            if status != 0 {
                return Some(StatusFailure {
                    index: point,
                    status,
                });
            }
            point += 1;
        }
        None
    }))
    .map_err(|payload| {
        RusticolError::evaluation(format!(
            "SymJIT panicked while executing a plane kernel: {}",
            panic_detail(payload)
        ))
    })
}

/// Compiles `repr(Evaluator.get_instructions())` into a complex, SIMD-enabled,
/// direct-arena SymJIT storage-v4 application.
///
/// This is deliberately a cold-path function. It constructs every SymJIT
/// option explicitly so a process-local `symjit.toml` cannot alter generated
/// artifacts.
#[cfg(any(test, feature = "python-generation-bridge"))]
pub(crate) fn compile_symbolica_program_to_plane_application_bytes(
    program_repr: &str,
    input_complex_count: usize,
    output_complex_count: usize,
    opt_level: u8,
    compress: bool,
) -> RusticolResult<Vec<u8>> {
    if program_repr.trim().is_empty() {
        return Err(RusticolError::invalid_argument(
            "Symbolica instruction representation must not be empty",
        ));
    }
    let layout = SymjitPlaneLayout::complex(input_complex_count, output_complex_count);
    let config = explicit_plane_config(true, opt_level, compress)?;
    let mut compiler = Compiler::with_config(config);
    let application = guard_symjit_panic(
        || compiler.translate(program_repr.to_owned(), input_complex_count),
        || "translate Symbolica instructions to a SymJIT plane application".to_string(),
    )?
    .map_err(|error| {
        RusticolError::serialization(format!(
            "could not translate Symbolica instructions to a SymJIT plane application: {error}"
        ))
    })?;
    seal_generated_plane_application(application, layout)
}

/// Validates, prepares and serializes a generated plane application as
/// storage-v4 IR.
#[cfg(any(test, feature = "python-generation-bridge"))]
fn seal_generated_plane_application(
    mut application: Application,
    layout: SymjitPlaneLayout,
) -> RusticolResult<Vec<u8>> {
    let display_path = Path::new("<generated Symbolica plane application>");
    validate_application(&application, display_path, layout)?;
    guard_symjit_panic(
        || application.prepare_simd(),
        || "prepare SIMD for generated SymJIT plane application".to_string(),
    )?;
    validate_compiled_kernels(&application, display_path)?;

    let mut bytes = Vec::new();
    guard_symjit_panic(
        || application.save(&mut bytes),
        || "serialize generated SymJIT plane application".to_string(),
    )?
    .map_err(|error| {
        RusticolError::serialization(format!(
            "could not serialize generated SymJIT plane application: {error}"
        ))
    })?;
    authenticate_storage_v4(&bytes, display_path)?;
    Ok(bytes)
}

/// Compiles a binary64 Symbolica evaluator into a complex, SIMD-enabled,
/// direct-arena SymJIT storage-v4 plane application; returns it with its
/// input and output counts.
///
/// The program is Symbolica's own instruction export of the evaluator
/// (`ExpressionEvaluator::export_instructions`), so registered constants and
/// fixed-argument functions (pi, ...) carry the binary64 values the
/// evaluator itself uses (Symbolica's Python export writes them as 0). Bodies
/// of non-inlined functions (a model's helper functions) are inlined
/// ([`InlinedProgram`]); every other call keeps its name, which SymJIT
/// resolves as a built-in or one of pyAmpliCol's scalar primitives
/// (`scalar_primitive_defuns`) and refuses otherwise. The instructions reach
/// SymJIT through the same `Composer` calls as its text front end, with the
/// argument of every branch-cut function canonicalised first
/// ([`canonical_cut_row`]), so at real inputs the plane takes the side of a
/// cut exact arithmetic takes.
#[cfg(all(
    feature = "symbolica-runtime",
    any(test, feature = "python-generation-bridge")
))]
pub(crate) fn compile_symbolica_evaluator_to_plane_application_bytes(
    evaluator: &symbolica::evaluate::ExpressionEvaluator<symbolica::domains::float::Complex<f64>>,
    opt_level: u8,
    compress: bool,
) -> RusticolResult<(Vec<u8>, usize, usize)> {
    let exported = evaluator.export_instructions();
    let (inputs, outputs) = (exported.input_count, exported.output_count);
    let program = InlinedProgram::of(&exported)?;
    Ok((
        compile_inlined_program_bounded(&program, (inputs, outputs), opt_level, compress)?,
        inputs,
        outputs,
    ))
}

/// [`compile_inlined_program`] (canonical) whatever the size of the
/// expressions: as composed first, and when SymJIT refuses that translation
/// again with every operand of a call, of a power with a slot exponent and of
/// a branch condition held in memory ([`hold_operands`]); the first refusal
/// when the second translation fails too.
///
/// SymJIT folds an intermediate read once into the expression tree of its
/// reader and bounds the register need of an assignment's tree by splitting
/// it (`Block::trim`, at its scratch registers: five complex ones on x86-64
/// and AArch64 below level 3), but not that of the argument trees of a call
/// through memory (every function that is not one of its intrinsics: `log`
/// and `sqrt` through the cut canonicalisation [`canonical_cut_row`],
/// pyAmpliCol's scalar primitives), of a branch condition, nor the pair of a
/// two-argument call: such a tree whose balanced sums and products need more
/// registers ("the expression is too large (not enough scratch registers)";
/// already `log` of a sum of 32 inputs) is refused. An operand read twice is
/// not folded: SymJIT computes it as an assignment, whose tree it splits,
/// and the call reads it from memory. The arithmetic is the same; a program
/// SymJIT translates as composed is compiled as before.
#[cfg(all(
    feature = "symbolica-runtime",
    any(test, feature = "python-generation-bridge")
))]
fn compile_inlined_program_bounded(
    program: &InlinedProgram,
    shape: (usize, usize),
    opt_level: u8,
    compress: bool,
) -> RusticolResult<Vec<u8>> {
    compile_inlined_program(program, shape, opt_level, compress, true, false).or_else(|first| {
        compile_inlined_program(program, shape, opt_level, compress, true, true).map_err(|_| first)
    })
}

/// [`compile_symbolica_evaluator_to_plane_application_bytes`] of an inlined
/// program of `shape` (inputs, outputs); `canonical`: with the cut
/// arguments canonicalised ([`canonical_cut_row`]; production), else as
/// SymJIT translates them (the tests' control); `hold`: with the operands of
/// calls, powers and branches held in memory ([`hold_operands`]; the retry
/// of [`compile_inlined_program_bounded`]). Jumps and labels are
/// translated as they are: SymJIT 2.28.3 carries the fix of its
/// common-subexpression elimination across branches (siravan/symjit#31,
/// `upstream/symjit-cse-across-branches`), for which the translation used to
/// drop them and evaluate every branch.
#[cfg(all(
    feature = "symbolica-runtime",
    any(test, feature = "python-generation-bridge")
))]
fn compile_inlined_program(
    program: &InlinedProgram,
    (inputs, outputs): (usize, usize),
    opt_level: u8,
    compress: bool,
    canonical: bool,
    hold: bool,
) -> RusticolResult<Vec<u8>> {
    use symjit::{Composer, Translator};
    // The held operands' slot: past the program's temporaries and those of
    // the cut canonicalisation (`temporaries + position`).
    let held = symbolica::evaluate::Slot::Temp(program.temporaries + operand_arity(&program.rows));
    let layout = SymjitPlaneLayout::complex(inputs, outputs);
    let config = explicit_plane_config(true, opt_level, compress)?;
    let application = guard_symjit_panic(
        || -> Result<Application, String> {
            let mut translator = Translator::new(config);
            for value in &program.constants {
                translator
                    .append_constant(num_complex::Complex::new(value.re, value.im))
                    .map_err(|error| error.to_string())?;
            }
            for row in &program.rows {
                if hold {
                    hold_operands(&mut translator, row, held)?;
                }
                match canonical
                    .then(|| canonical_cut_row(&mut translator, row, program.temporaries))
                    .transpose()?
                    .flatten()
                {
                    Some(row) => compose(&mut translator, &row)?,
                    None => compose(&mut translator, row)?,
                }
            }
            translator.set_num_params(inputs);
            translator.compile().map_err(|error| error.to_string())
        },
        || "translate a Symbolica evaluator to a SymJIT plane application".to_string(),
    )?
    .map_err(|error| {
        RusticolError::serialization(format!(
            "could not translate a Symbolica evaluator to a SymJIT plane application: {error}"
        ))
    })?;
    seal_generated_plane_application(application, layout)
}

/// The outputs of a binary64 Symbolica evaluator whose values at real inputs
/// are not decided by the values off the real axis: those reading, on an
/// argument that depends on the inputs, a function with a branch cut on the
/// real axis (`log`, `sqrt`, `arg`, a power with a slot exponent: its side
/// there is a signed zero's, which the plane canonicalises,
/// [`canonical_cut_row`]), a discontinuous one
/// (pyAmpliCol's predicates `truth`, `equal`, `less`, `less_equal`) or any
/// function this rule does not know, a selection on such a condition
/// (`Join`), or written after a jump on such a condition. `exp`, `sin`,
/// `cos`, `conj`, `abs` and the predicates `real_part` and `imaginary_part`
/// are continuous and do not count. Sub-evaluator calls are read through
/// their bodies ([`InlinedProgram`]). The plane check
/// (`loop_v2::trees::compile_plane_application_checked`) certifies these
/// outputs only at real inputs it is given.
#[cfg(all(
    feature = "symbolica-runtime",
    any(test, feature = "python-generation-bridge")
))]
pub(crate) fn real_axis_sensitive_outputs(
    evaluator: &symbolica::evaluate::ExpressionEvaluator<symbolica::domains::float::Complex<f64>>,
) -> RusticolResult<Vec<usize>> {
    use symbolica::evaluate::{Instruction as I, Slot};
    let exported = evaluator.export_instructions();
    let program = InlinedProgram::of(&exported)?;
    // Per slot: (depends on the inputs, real-axis sensitive).
    let mut temporaries = vec![(false, false); program.temporaries];
    let mut outputs = vec![(false, false); exported.output_count];
    let read = |slot: &Slot, temporaries: &[(bool, bool)], outputs: &[(bool, bool)]| match *slot {
        Slot::Param(_) => (true, false),
        Slot::Const(_) => (false, false),
        Slot::Temp(i) => temporaries.get(i).copied().unwrap_or((true, true)),
        Slot::Out(i) => outputs.get(i).copied().unwrap_or((true, true)),
    };
    let fold = |slots: &[Slot], temporaries: &[(bool, bool)], outputs: &[(bool, bool)]| {
        slots.iter().fold((false, false), |(d, s), slot| {
            let (a, b) = read(slot, temporaries, outputs);
            (d || a, s || b)
        })
    };
    // After a jump on an input-dependent condition every write is sensitive
    // (the evaluator's control flow runs forward).
    let mut controlled = false;
    for row in &program.rows {
        let (destination, (dependent, sensitive)) = match row {
            I::Add(o, args, _) | I::Mul(o, args, _) => (o, fold(args, &temporaries, &outputs)),
            I::Pow(o, base, _, _) => (o, read(base, &temporaries, &outputs)),
            I::Powf(o, base, exponent, _) => {
                let (d, s) = fold(&[*base, *exponent], &temporaries, &outputs);
                (o, (d, s || d))
            }
            I::Fun(o, call, _) => {
                let (symbol, _tags, args) = &**call;
                let (d, s) = fold(args, &temporaries, &outputs);
                let continuous = if symbol.get_namespace() == "symbolica" {
                    matches!(
                        symbol.get_stripped_name(),
                        "exp" | "sin" | "cos" | "conj" | "abs"
                    )
                } else {
                    matches!(
                        symbol.get_name(),
                        "pyamplicol_scalar_v1::real_part" | "pyamplicol_scalar_v1::imaginary_part"
                    )
                };
                (o, (d, s || (d && !continuous)))
            }
            I::Assign(o, value) => (o, read(value, &temporaries, &outputs)),
            I::Join(o, condition, yes, no) => {
                let (c, cs) = read(condition, &temporaries, &outputs);
                let (d, s) = fold(&[*yes, *no], &temporaries, &outputs);
                (o, (c || d, s || cs || c))
            }
            I::IfElse(condition, _) => {
                let (c, cs) = read(condition, &temporaries, &outputs);
                controlled |= c || cs;
                continue;
            }
            I::Goto(_) | I::Label(_) => continue,
        };
        let value = (dependent || controlled, sensitive || controlled);
        match *destination {
            Slot::Temp(i) if i < temporaries.len() => temporaries[i] = value,
            Slot::Out(i) if i < outputs.len() => outputs[i] = value,
            _ => {
                return Err(RusticolError::serialization(
                    "a Symbolica instruction writes outside its temporaries and outputs",
                ));
            }
        }
    }
    Ok(outputs
        .iter()
        .enumerate()
        .filter_map(|(index, &(_, sensitive))| sensitive.then_some(index))
        .collect())
}

/// Symbolica's instruction export with every sub-evaluator call inlined.
///
/// A call `dst = f(args)` of a sub-evaluator `f` becomes `f`'s body with its
/// parameters read from the call's argument slots, its temporaries and
/// output in fresh temporaries, its constants appended to the program's and
/// its labels renumbered past every label in use; the call's destination
/// receives the body's output last, so a destination that is also an
/// argument is read before it is written. Nested sub-evaluators inline in
/// turn, on an explicit stack of bodies (no depth limit: the export is a
/// finite tree of owned bodies). The evaluated arithmetic is unchanged (the
/// Python twin is `evaluators/symbolica_helpers._InlinedProgram`).
#[cfg(all(
    feature = "symbolica-runtime",
    any(test, feature = "python-generation-bridge")
))]
struct InlinedProgram {
    rows: Vec<symbolica::evaluate::Instruction>,
    constants: Vec<symbolica::domains::float::Complex<f64>>,
    temporaries: usize,
    next_label: usize,
}

#[cfg(all(
    feature = "symbolica-runtime",
    any(test, feature = "python-generation-bridge")
))]
type Exported = symbolica::evaluate::ExportedInstructions<symbolica::domains::float::Complex<f64>>;

/// A body being inlined: its next instruction, its slots in the program's
/// slots, its label offset and, for a call, the call's destination and the
/// body's output temporary.
#[cfg(all(
    feature = "symbolica-runtime",
    any(test, feature = "python-generation-bridge")
))]
struct InlineFrame<'a> {
    program: &'a Exported,
    next: usize,
    /// `None` for the top level (its slots are the program's).
    call: Option<InlineCall>,
    offset: usize,
}

#[cfg(all(
    feature = "symbolica-runtime",
    any(test, feature = "python-generation-bridge")
))]
struct InlineCall {
    destination: symbolica::evaluate::Slot,
    arguments: Vec<symbolica::evaluate::Slot>,
    temporaries: usize,
    output: usize,
    constants: usize,
}

#[cfg(all(
    feature = "symbolica-runtime",
    any(test, feature = "python-generation-bridge")
))]
impl InlineFrame<'_> {
    fn slot(&self, slot: symbolica::evaluate::Slot) -> symbolica::evaluate::Slot {
        use symbolica::evaluate::Slot;
        let Some(call) = &self.call else {
            return slot;
        };
        match slot {
            Slot::Param(index) => call.arguments[index],
            Slot::Temp(index) => Slot::Temp(call.temporaries + index),
            Slot::Out(index) => Slot::Temp(call.output + index),
            Slot::Const(index) => Slot::Const(call.constants + index),
        }
    }
}

#[cfg(all(
    feature = "symbolica-runtime",
    any(test, feature = "python-generation-bridge")
))]
impl InlinedProgram {
    fn of(exported: &Exported) -> RusticolResult<Self> {
        use symbolica::evaluate::{Instruction as I, Slot};
        let mut inlined = Self {
            rows: Vec::new(),
            constants: exported.constants.clone(),
            temporaries: exported.temporary_count,
            next_label: 1 + max_label(&exported.instructions).unwrap_or(0),
        };
        let mut stack = vec![InlineFrame {
            program: exported,
            next: 0,
            call: None,
            offset: 0,
        }];
        while let Some(frame) = stack.last_mut() {
            let program = frame.program;
            let Some(row) = program.instructions.get(frame.next) else {
                if let Some(call) = &frame.call {
                    inlined
                        .rows
                        .push(I::Assign(call.destination, Slot::Temp(call.output)));
                }
                stack.pop();
                continue;
            };
            frame.next += 1;
            let frame = &*frame;
            let destination = match row {
                I::Add(o, ..)
                | I::Mul(o, ..)
                | I::Pow(o, ..)
                | I::Powf(o, ..)
                | I::Fun(o, ..)
                | I::Assign(o, _)
                | I::Join(o, ..) => Some(*o),
                I::IfElse(..) | I::Goto(_) | I::Label(_) => None,
            };
            if frame.call.is_some() && matches!(destination, Some(Slot::Param(_))) {
                return Err(RusticolError::serialization(
                    "a Symbolica function body writes one of its parameters",
                ));
            }
            let list = |slots: &[Slot]| slots.iter().map(|&slot| frame.slot(slot)).collect();
            let offset = frame.offset;
            let mapped = match row {
                I::Add(o, args, reals) => I::Add(frame.slot(*o), list(args), *reals),
                I::Mul(o, args, reals) => I::Mul(frame.slot(*o), list(args), *reals),
                I::Pow(o, base, exponent, real) => {
                    I::Pow(frame.slot(*o), frame.slot(*base), *exponent, *real)
                }
                I::Powf(o, base, exponent, real) => I::Powf(
                    frame.slot(*o),
                    frame.slot(*base),
                    frame.slot(*exponent),
                    *real,
                ),
                I::Fun(o, call, real) => {
                    let (symbol, tags, args) = &**call;
                    let body = program
                        .sub_evaluators
                        .iter()
                        .find(|sub| sub.symbol == *symbol && sub.tags == *tags);
                    if let Some(body) = body {
                        let entered =
                            inlined.enter(frame.slot(*o), list(args), &body.instructions)?;
                        stack.push(entered);
                        continue;
                    }
                    I::Fun(
                        frame.slot(*o),
                        Box::new((*symbol, tags.clone(), list(args))),
                        *real,
                    )
                }
                I::Assign(o, value) => I::Assign(frame.slot(*o), frame.slot(*value)),
                I::IfElse(condition, label) => I::IfElse(frame.slot(*condition), label + offset),
                I::Goto(label) => I::Goto(label + offset),
                I::Label(label) => I::Label(label + offset),
                I::Join(o, condition, yes, no) => I::Join(
                    frame.slot(*o),
                    frame.slot(*condition),
                    frame.slot(*yes),
                    frame.slot(*no),
                ),
            };
            inlined.rows.push(mapped);
        }
        Ok(inlined)
    }

    /// The frame of a call's body: its temporaries, output and constants
    /// appended to the program's, its labels past every label in use.
    fn enter<'a>(
        &mut self,
        destination: symbolica::evaluate::Slot,
        arguments: Vec<symbolica::evaluate::Slot>,
        body: &'a Exported,
    ) -> RusticolResult<InlineFrame<'a>> {
        if body.output_count != 1 || arguments.len() != body.input_count {
            return Err(RusticolError::serialization(
                "a Symbolica function body must have one output and the call's arity",
            ));
        }
        let temporaries = self.temporaries;
        let output = temporaries + body.temporary_count;
        self.temporaries = output + 1;
        let constants = self.constants.len();
        self.constants.extend(body.constants.iter().cloned());
        let offset = self.next_label;
        self.next_label += 1 + max_label(&body.instructions).unwrap_or(0);
        Ok(InlineFrame {
            program: body,
            next: 0,
            call: Some(InlineCall {
                destination,
                arguments,
                temporaries,
                output,
                constants,
            }),
            offset,
        })
    }
}

/// The SymJIT name of the plane translation's cut-argument
/// canonicalisation, z -> (re + 0) + i (im + 0) ([`canonical_cut_row`]): an
/// external function of pyAmpliCol's, registered with the scalar primitives
/// (`scalar_primitive_defuns`) at compilation and at every load.
const CUT_ARGUMENT: &str = "symbolica_pyamplicol_plane_v1::cut_argument";

/// The zero imaginary part of a branch-cut argument made +0: `row` with each
/// non-constant argument of a call (other than the continuous `exp`, `sin`,
/// `cos`, `conj`, `abs` and pyAmpliCol's scalar primitives, which no zero's
/// sign changes, [`zero_sign_blind`]) and a power's base with a slot
/// exponent first passed through [`CUT_ARGUMENT`] into temporary
/// `first + k` (k the argument's position; the translator's SSA form renames
/// every write), or `None` for any other row. Under round-to-nearest
/// x + 0 = x for every x but -0 (-0 + 0 = +0), so this changes no value but
/// a signed zero, and at real inputs a `log`, `sqrt` or power then takes the
/// side of its cut that exact arithmetic (which has no -0), Symbolica's
/// evaluators, double-double, arbitrary precision and MadLoop take (its
/// REGLOG and REGSQRT normalise a signed zero to +0 too): a negative real is
/// on the cut's upper side, log(-x) = log(x) + i pi. SymJIT, unlike
/// Symbolica's evaluator, negates (a product by -1) and multiplies by +-i on
/// the components, so a negated real gets a -0 imaginary part, which put
/// the plane on the lower side: CM01 with its widths set to zero at run time
/// on masses generated complex (the electroweak counterterms'
/// log(-(M^2 - i M W)/mu_R^2) at W = 0, finite part 3.9e-5 against MadLoop's
/// 1.8e-3; M-SM MS-MASTERS). A SymJIT sum with the constant 0 cannot do it:
/// SymJIT adds a constant with a zero imaginary part to the real part only.
/// Constants keep their exact zeros (cast from exact values: +0).
#[cfg(all(
    feature = "symbolica-runtime",
    any(test, feature = "python-generation-bridge")
))]
fn canonical_cut_row(
    translator: &mut symjit::Translator,
    row: &symbolica::evaluate::Instruction,
    first: usize,
) -> Result<Option<symbolica::evaluate::Instruction>, String> {
    use symbolica::evaluate::{Instruction as I, Slot};
    use symjit::Composer;
    let mut canonical = |position: usize, slot: Slot| -> Result<Slot, String> {
        if matches!(slot, Slot::Const(_)) {
            return Ok(slot);
        }
        let temporary = Slot::Temp(first + position);
        translator
            .append_fun(
                &symjit_slot(&temporary),
                CUT_ARGUMENT,
                &[symjit_slot(&slot)],
                false,
            )
            .map_err(|error| error.to_string())?;
        Ok(temporary)
    };
    Ok(match row {
        I::Fun(o, call, real) if !zero_sign_blind(&call.0) => {
            let (symbol, tags, args) = &**call;
            let args = args
                .iter()
                .enumerate()
                .map(|(position, &slot)| canonical(position, slot))
                .collect::<Result<Vec<_>, _>>()?;
            Some(I::Fun(*o, Box::new((*symbol, tags.clone(), args)), *real))
        }
        I::Powf(o, base, exponent, real) => {
            Some(I::Powf(*o, canonical(0, *base)?, *exponent, *real))
        }
        _ => None,
    })
}

/// The retry of [`compile_inlined_program_bounded`]: each temporary or
/// output slot that `row` reads as an operand of a call, of a power with a
/// slot exponent or as a branch condition read once more, into `held` (a
/// slot nothing reads), before `row`. Read twice, SymJIT keeps the operand in
/// memory instead of folding its expression into the call's argument, the
/// condition or the two-argument call (whose trees it does not split): the
/// operand's own assignment is split at SymJIT's register bound. Symbolica
/// also uses output slots as intermediates, which SymJIT folds like
/// temporaries (only an output's last value is kept); inputs and constants
/// need nothing.
#[cfg(all(
    feature = "symbolica-runtime",
    any(test, feature = "python-generation-bridge")
))]
fn hold_operands(
    translator: &mut symjit::Translator,
    row: &symbolica::evaluate::Instruction,
    held: symbolica::evaluate::Slot,
) -> Result<(), String> {
    use symbolica::evaluate::{Instruction as I, Slot};
    use symjit::Composer;
    let operands: Vec<Slot> = match row {
        I::Fun(_, call, _) => call.2.clone(),
        I::Powf(_, base, exponent, _) => vec![*base, *exponent],
        I::IfElse(condition, _) => vec![*condition],
        _ => Vec::new(),
    };
    for slot in &operands {
        if matches!(slot, Slot::Temp(_) | Slot::Out(_)) {
            translator
                .append_assign(&symjit_slot(&held), &symjit_slot(slot))
                .map_err(|error| error.to_string())?;
        }
    }
    Ok(())
}

/// The most operands a row of `rows` passes through [`canonical_cut_row`]
/// (a call's arguments, a power's base): its temporaries are
/// `temporaries + position` below it.
#[cfg(all(
    feature = "symbolica-runtime",
    any(test, feature = "python-generation-bridge")
))]
fn operand_arity(rows: &[symbolica::evaluate::Instruction]) -> usize {
    use symbolica::evaluate::Instruction as I;
    rows.iter()
        .map(|row| match row {
            I::Fun(_, call, _) => call.2.len(),
            I::Powf(..) => 1,
            _ => 0,
        })
        .max()
        .unwrap_or(0)
}

/// Whether a call's value is the same at -0 and +0 in every argument
/// component ([`canonical_cut_row`]): Symbolica's
/// continuous built-ins `exp`, `sin`, `cos`, `conj` (whose zero signs follow
/// its argument's, as everywhere outside a cut), `abs`, and pyAmpliCol's
/// scalar primitives (`truth`, `equal`, `less` and `less_equal` compare
/// -0 = +0; `real_part`, `imaginary_part` pass a component on).
#[cfg(all(
    feature = "symbolica-runtime",
    any(test, feature = "python-generation-bridge")
))]
fn zero_sign_blind(symbol: &symbolica::atom::Symbol) -> bool {
    if symbol.get_namespace() == "symbolica" {
        matches!(
            symbol.get_stripped_name(),
            "exp" | "sin" | "cos" | "conj" | "abs"
        )
    } else {
        crate::scalar_primitives::SCALAR_PRIMITIVES
            .iter()
            .any(|(name, _)| symbol.get_name() == *name)
    }
}

/// One instruction through SymJIT's `Composer` (the calls of its text front
/// end, `Translator::parse_model`).
#[cfg(all(
    feature = "symbolica-runtime",
    any(test, feature = "python-generation-bridge")
))]
fn compose(
    translator: &mut symjit::Translator,
    row: &symbolica::evaluate::Instruction,
) -> Result<(), String> {
    {
        use symbolica::evaluate::Instruction as I;
        use symjit::Composer;
        let slot = symjit_slot;
        let list = |slots: &[symbolica::evaluate::Slot]| slots.iter().map(slot).collect::<Vec<_>>();
        match row {
            I::Add(o, args, reals) => translator.append_add(&slot(o), &list(args), *reals),
            I::Mul(o, args, reals) => translator.append_mul(&slot(o), &list(args), *reals),
            I::Pow(o, base, exponent, real) => {
                translator.append_pow(&slot(o), &slot(base), *exponent, *real)
            }
            I::Powf(o, base, exponent, real) => {
                translator.append_powf(&slot(o), &slot(base), &slot(exponent), *real)
            }
            I::Fun(o, call, real) => {
                let (symbol, tags, args) = &**call;
                if !tags.is_empty() {
                    return Err(format!(
                        "SymJIT has no tagged function {}",
                        symbol.get_name()
                    ));
                }
                // The name of SymJIT's Symbolica front end: `symbolica_`
                // and the symbol as Symbolica prints it (built-ins without
                // their namespace).
                let name = if symbol.get_namespace() == "symbolica" {
                    symbol.get_stripped_name()
                } else {
                    symbol.get_name()
                };
                translator.append_fun(&slot(o), &format!("symbolica_{name}"), &list(args), *real)
            }
            I::Assign(o, value) => translator.append_assign(&slot(o), &slot(value)),
            I::IfElse(condition, label) => translator.append_if_else(&slot(condition), *label),
            I::Goto(label) => translator.append_goto(*label),
            I::Label(label) => translator.append_label(*label),
            I::Join(o, condition, yes, no) => {
                translator.append_join(&slot(o), &slot(condition), &slot(yes), &slot(no))
            }
        }
        .map_err(|error| error.to_string())
    }
}

/// A Symbolica instruction slot as SymJIT's.
#[cfg(all(
    feature = "symbolica-runtime",
    any(test, feature = "python-generation-bridge")
))]
fn symjit_slot(slot: &symbolica::evaluate::Slot) -> symjit::Slot {
    match *slot {
        symbolica::evaluate::Slot::Param(i) => symjit::Slot::Param(i),
        symbolica::evaluate::Slot::Const(i) => symjit::Slot::Const(i),
        symbolica::evaluate::Slot::Temp(i) => symjit::Slot::Temp(i),
        symbolica::evaluate::Slot::Out(i) => symjit::Slot::Out(i),
    }
}

#[cfg(all(
    feature = "symbolica-runtime",
    any(test, feature = "python-generation-bridge")
))]
fn max_label(rows: &[symbolica::evaluate::Instruction]) -> Option<usize> {
    use symbolica::evaluate::Instruction as I;
    rows.iter()
        .filter_map(|row| match row {
            I::IfElse(_, label) | I::Goto(label) | I::Label(label) => Some(*label),
            _ => None,
        })
        .max()
}

/// Loads a stored complex plane application through the production loader
/// and evaluates it at `point_count` points.
///
/// `inputs` holds (real, imaginary) per input, row-major by point; the result
/// holds (real, imaginary) per output, row-major by point. A cold-path bridge
/// for validating exports against Symbolica.
#[cfg(any(test, feature = "python-generation-bridge"))]
pub(crate) fn evaluate_plane_application_bytes(
    bytes: &[u8],
    input_complex_count: usize,
    output_complex_count: usize,
    inputs: &[f64],
    point_count: usize,
) -> RusticolResult<Vec<f64>> {
    let expected = input_complex_count
        .checked_mul(2)
        .and_then(|width| width.checked_mul(point_count))
        .ok_or_else(|| RusticolError::invalid_argument("plane input size overflows usize"))?;
    if inputs.len() != expected {
        return Err(RusticolError::invalid_argument(format!(
            "expected {expected} input values ({point_count} points of \
             {input_complex_count} complex inputs), got {}",
            inputs.len()
        )));
    }
    let layout = SymjitPlaneLayout::complex(input_complex_count, output_complex_count);
    let kernel = SymjitPlaneKernel::load_bytes(bytes, "<plane application>", layout)?;
    let input_planes = 2 * input_complex_count;
    let mut planes: Vec<Vec<f64>> = (0..input_planes + 2 * output_complex_count)
        .map(|plane| {
            if plane < input_planes {
                (0..point_count)
                    .map(|point| inputs[point * input_planes + plane])
                    .collect()
            } else {
                vec![f64::NAN; point_count]
            }
        })
        .collect();
    {
        let mut table = kernel.build_raw_table(
            planes
                .iter_mut()
                .map(|plane| PlaneDescriptor::from_slice(plane))
                .collect(),
        )?;
        kernel.execute_table(&mut table, 0, point_count)?;
    }
    let output_planes = &planes[input_planes..];
    Ok((0..point_count)
        .flat_map(|point| output_planes.iter().map(move |plane| plane[point]))
        .collect())
}

fn explicit_plane_config(complex: bool, opt_level: u8, compress: bool) -> RusticolResult<Config> {
    if opt_level > MAX_OPTIMIZATION_LEVEL {
        return Err(RusticolError::invalid_argument(format!(
            "SymJIT optimization level {opt_level} is unsupported; expected 0 through {MAX_OPTIMIZATION_LEVEL}"
        )));
    }
    let mut config = Config::new(CompilerType::Native, 0).map_err(|error| {
        RusticolError::internal(format!(
            "could not construct explicit SymJIT native configuration: {error}"
        ))
    })?;
    config.set_opt_level(opt_level);
    config.set_cse(true);
    config.set_fastmath(true);
    config.set_simd(true);
    // pyAmpliCol's portable direct-plane contract is f64x4 on x86 and
    // f64x2 on AArch64. AVX-512 remains an explicit future ABI.
    config.enable_simd512(false);
    config.set_simd_branch(false);
    config.set_complex(complex);
    config.set_fast_complex(false);
    config.set_threads(false);
    config.set_symbolica(true);
    config.set_compact(true);
    config.set_compress(compress);
    config.set_direct(false);
    config.set_huge(false);
    config.set_parallel_mul(true);
    config.set_direct_arena(true);
    // Standard P-kernels own only an identity overwrite. pyAmpliCol applies
    // factors and accumulation in its alias-safe arena epilogues. Set the
    // reserved operation option and the active 2.22 identity-output option
    // explicitly so a future SymJIT implementation cannot silently change
    // persisted application semantics.
    config.set_direct_arena_operation(0);
    config.set_direct_arena_identity_output(true);
    config.set_defuns(scalar_primitive_defuns()?);
    Ok(config)
}

/// pyAmpliCol's version-one scalar primitives (`source_scalar`) as SymJIT
/// external functions.
///
/// SymJIT's Symbolica front end names a `fun` call `symbolica_<symbol>`; a
/// stored application keeps that name and SymJIT binds it again when it
/// recompiles the IR at load. The compiler and every plane loader register the
/// same Rust functions, so an application calling them (a model's helper
/// functions, inlined by the exporter) is relocatable and evaluates without
/// Symbolica state. A call of any other non-built-in function is refused by the
/// compiler. The translation's cut-argument canonicalisation ([`CUT_ARGUMENT`],
/// z -> (re + 0) + i (im + 0), M-SM MS-MASTERS) is registered with them.
fn scalar_primitive_defuns() -> RusticolResult<Defuns> {
    use num_complex::Complex;
    let mut defuns = Defuns::new();
    for (name, mode) in crate::scalar_primitives::SCALAR_PRIMITIVES {
        defuns
            .add_sliced_func::<Complex<f64>>(
                &format!("symbolica_{name}"),
                Box::new(move |args: &[Complex<f64>]| {
                    let mut pairs = [(0.0, 0.0); 3];
                    for (pair, value) in pairs.iter_mut().zip(args) {
                        *pair = (value.re, value.im);
                    }
                    let (re, im) = crate::scalar_primitives::scalar_primitive_f64(
                        &pairs[..args.len().min(pairs.len())],
                        mode,
                    );
                    Complex::new(re, im)
                }),
            )
            .map_err(|error| {
                RusticolError::internal(format!(
                    "could not register the SymJIT scalar primitive {name}: {error}"
                ))
            })?;
    }
    defuns
        .add_sliced_func::<Complex<f64>>(
            CUT_ARGUMENT,
            Box::new(|args: &[Complex<f64>]| match args {
                // x + 0 = x, except -0 + 0 = +0 (round-to-nearest).
                [z] => Complex::new(z.re + 0.0, z.im + 0.0),
                _ => Complex::new(f64::NAN, 0.0),
            }),
        )
        .map_err(|error| {
            RusticolError::internal(format!(
                "could not register the SymJIT function {CUT_ARGUMENT}: {error}"
            ))
        })?;
    Ok(defuns)
}

/// The x86-64 features that decide SymJIT's code path, as this CPU reports
/// them (CPUID with the OS's XSAVE state, as `is_x86_feature_detected!` reads
/// them; under user-mode emulation the emulated CPU's): `sse2`, `sse4_2`,
/// `avx`, `fma`, `avx2`, `avx512f`. Empty on other architectures.
pub(crate) fn symjit_cpu_features() -> Vec<&'static str> {
    #[cfg(target_arch = "x86_64")]
    {
        [
            ("sse2", std::is_x86_feature_detected!("sse2")),
            ("sse4_2", std::is_x86_feature_detected!("sse4.2")),
            ("avx", std::is_x86_feature_detected!("avx")),
            ("fma", std::is_x86_feature_detected!("fma")),
            ("avx2", std::is_x86_feature_detected!("avx2")),
            ("avx512f", std::is_x86_feature_detected!("avx512f")),
        ]
        .into_iter()
        .filter_map(|(name, present)| present.then_some(name))
        .collect()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        Vec::new()
    }
}

/// Whether SymJIT's load-time code generation runs on this CPU
/// ([`require_symjit_host_cpu`]): x86-64 with AVX and FMA3, or another
/// architecture. Until a SymJIT release with the upstream fixes is pinned
/// (siravan/symjit issues 22 and 23, pull requests 24 and 25) this gate is
/// the fallback; afterwards it stays as a fallback.
pub(crate) fn symjit_host_cpu_supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        true
    }
}

/// Refuses a CPU on which SymJIT's load-time code generation would crash.
///
/// Stored applications are IR that SymJIT 2.27 recompiles for the loading CPU
/// (`CompilerType::Native`). Its x86-64 kernels need AVX and FMA3: the shared
/// epilogue emits `vzeroupper` (AVX) for every generator, the SSE one
/// included, and the AVX generator, chosen from the AVX CPUID bit alone, also
/// emits FMA3 instructions (complex products, fused multiply-add). On a CPU
/// without AVX (x86-64-v1/v2) or with AVX and without FMA3 (Intel Sandy and
/// Ivy Bridge, AMD Bulldozer, a virtual-machine CPU model masking them) a
/// kernel dies with SIGILL, which no caller can recover. Such a CPU is refused
/// here with the reason.
pub(crate) fn require_symjit_host_cpu(display_path: &Path) -> RusticolResult<()> {
    if symjit_host_cpu_supported() {
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    {
        let missing: Vec<&str> = [
            ("AVX", std::is_x86_feature_detected!("avx")),
            ("FMA3", std::is_x86_feature_detected!("fma")),
        ]
        .into_iter()
        .filter_map(|(name, present)| (!present).then_some(name))
        .collect();
        if !missing.is_empty() {
            return Err(RusticolError::compatibility(format!(
                "cannot compile SymJIT application {} on this CPU: it lacks {}, which \
                 the SymJIT code generator's x86-64 kernels use; use an x86-64 CPU with \
                 AVX and FMA3 (Intel Haswell, AMD Piledriver or newer) or AArch64",
                display_path.display(),
                missing.join(" and ")
            )));
        }
    }
    let _ = display_path;
    Ok(())
}

pub(crate) fn explicit_loader_config() -> RusticolResult<Config> {
    let mut config = Config::new(CompilerType::Native, 0).map_err(|error| {
        RusticolError::internal(format!(
            "could not construct explicit SymJIT loader configuration: {error}"
        ))
    })?;
    config.set_opt_level(0);
    config.set_cse(false);
    config.set_fastmath(false);
    config.set_simd(false);
    config.enable_simd512(false);
    config.set_simd_branch(false);
    config.set_complex(false);
    config.set_fast_complex(false);
    config.set_threads(false);
    config.set_symbolica(false);
    config.set_compact(false);
    config.set_compress(false);
    config.set_direct(false);
    config.set_huge(false);
    config.set_parallel_mul(false);
    config.set_direct_arena(false);
    Ok(config)
}

fn authenticate_storage_v4(bytes: &[u8], display_path: &Path) -> RusticolResult<()> {
    let word = std::mem::size_of::<usize>();
    let header_len = word
        .checked_mul(2)
        .ok_or_else(|| RusticolError::internal("SymJIT storage header length overflows usize"))?;
    if word != 8 {
        return Err(RusticolError::compatibility(
            "SymJIT storage-v4 plane applications require a 64-bit target",
        ));
    }
    if bytes.len() < header_len {
        return Err(RusticolError::integrity(format!(
            "SymJIT plane application {} is truncated before its storage-v4 header",
            display_path.display()
        )));
    }
    let magic = usize::from_le_bytes(
        bytes[..word]
            .try_into()
            .map_err(|_| RusticolError::internal("could not decode SymJIT application magic"))?,
    );
    if magic != SYMJIT_APPLICATION_MAGIC {
        return Err(RusticolError::compatibility(format!(
            "SymJIT plane application {} has invalid application magic",
            display_path.display()
        )));
    }
    let version = usize::from_le_bytes(
        bytes[word..header_len]
            .try_into()
            .map_err(|_| RusticolError::internal("could not decode SymJIT storage version"))?,
    );
    if version != SYMJIT_APPLICATION_STORAGE_VERSION {
        return Err(RusticolError::compatibility(format!(
            "SymJIT plane application {} uses storage version {version}, expected {SYMJIT_APPLICATION_STORAGE_VERSION}",
            display_path.display()
        )));
    }
    Ok(())
}

fn validate_application(
    application: &Application,
    display_path: &Path,
    layout: SymjitPlaneLayout,
) -> RusticolResult<u8> {
    let config = &application.config;
    if config.is_enabled_simd512() {
        return Err(RusticolError::compatibility(format!(
            "SymJIT plane application {} enables unsupported SIMD512 code generation; \
             regenerate it for the portable scalar/f64x2/f64x4 arena ABI",
            display_path.display()
        )));
    }
    let optimization_level = canonical_plane_optimization_level(config, display_path, layout)?;
    if !config.symbolica()
        || !config.direct_arena()
        || config.direct()
        || config.direct_arena_operation() != 0
        || !config.direct_arena_identity_output()
    {
        return Err(RusticolError::compatibility(format!(
            "SymJIT application {} is not an identity-overwrite indirect Symbolica \
             direct-arena P-kernel",
            display_path.display()
        )));
    }
    if config.is_complex() != layout.is_complex() {
        return Err(RusticolError::integrity(format!(
            "SymJIT plane application {} complex mode does not match its binding layout",
            display_path.display()
        )));
    }
    let input_plane_count = layout.input_plane_count()?;
    let output_plane_count = layout.output_plane_count()?;
    if application.count_states != input_plane_count {
        return Err(RusticolError::integrity(format!(
            "SymJIT plane application {} stores {} input planes, expected {}",
            display_path.display(),
            application.count_states,
            input_plane_count
        )));
    }
    if application.count_obs != output_plane_count {
        return Err(RusticolError::integrity(format!(
            "SymJIT plane application {} stores {} output planes, expected {}",
            display_path.display(),
            application.count_obs,
            output_plane_count
        )));
    }
    if application.count_params != 0 {
        return Err(RusticolError::compatibility(format!(
            "SymJIT plane application {} retains {} scalar parameters; direct-arena inputs must all be states",
            display_path.display(),
            application.count_params
        )));
    }
    if application.count_diffs != 0 {
        return Err(RusticolError::compatibility(format!(
            "SymJIT plane application {} contains differential outputs",
            display_path.display()
        )));
    }
    Ok(optimization_level)
}

/// Decodes and validates a storage-v4 SymJIT plane application's pre-complexifier
/// MIR without compiling native machine code (for exact algebraic verification
/// of the executed binary64 plane kernel alongside its saved exact state).
#[cfg(feature = "loop-v2")]
pub(crate) fn decode_plane_application_mir(
    bytes: &[u8],
    layout: SymjitPlaneLayout,
) -> RusticolResult<(
    symjit::Program,
    std::collections::HashSet<symjit::backend::Loc>,
    symjit::backend::Mir,
)> {
    let display_path = Path::new("<loop v2 tree plane kernel>");
    authenticate_storage_v4(bytes, display_path)?;
    let mut loader_config = explicit_loader_config()?;
    loader_config.set_defuns(scalar_primitive_defuns()?);
    let stored = crate::symjit_huge_pages::without_huge_pages(bytes);
    let mut input = stored.as_ref();
    let (prog, reals, mir) = guard_symjit_panic(
        || Application::read_sjb(&mut input, &loader_config),
        || format!("read plane application MIR {}", display_path.display()),
    )?
    .map_err(|error| {
        RusticolError::compatibility(format!(
            "could not decode SymJIT storage-v4 plane application {}: {error}",
            display_path.display()
        ))
    })?;
    if !input.is_empty() {
        return Err(RusticolError::integrity(format!(
            "SymJIT plane application {} has {} unauthenticated trailing bytes",
            display_path.display(),
            input.len()
        )));
    }
    let config = prog.config();
    if config.is_enabled_simd512() {
        return Err(RusticolError::compatibility(
            "SymJIT plane application enables unsupported SIMD512 code generation",
        ));
    }
    canonical_plane_optimization_level(config, display_path, layout)?;
    if !config.symbolica()
        || !config.direct_arena()
        || config.direct()
        || config.direct_arena_operation() != 0
        || !config.direct_arena_identity_output()
        || config.is_complex() != layout.is_complex()
    {
        return Err(RusticolError::integrity(
            "SymJIT plane application config does not match canonical direct-arena layout",
        ));
    }
    if prog.count_states != layout.input_plane_count()?
        || prog.count_obs != layout.output_plane_count()?
        || prog.count_params != 0
        || prog.count_diffs != 0
        || prog.count_loops != 0
        || mir.code.is_complexified
    {
        return Err(RusticolError::integrity(
            "SymJIT plane application counts or MIR form do not match binding layout",
        ));
    }
    let complexified = guard_symjit_panic(
        || symjit::backend::Complexifier::new(&reals, config.clone()).complexify(&mir),
        || {
            format!(
                "complexify plane application MIR {}",
                display_path.display()
            )
        },
    )?
    .map_err(|error| {
        RusticolError::integrity(format!(
            "SymJIT plane application {} failed complexification: {error}",
            display_path.display()
        ))
    })?;
    // Match `symjit::Application::with_mir`: native compilation uses
    // `prog.builder.consts` unless complexification appended more constants.
    let effective_consts = if complexified.consts.len() > prog.builder.consts.len() {
        &complexified.consts
    } else {
        &prog.builder.consts
    };
    let prefix_ok = complexified.consts.len() >= mir.consts.len()
        && complexified.consts[..mir.consts.len()]
            .iter()
            .zip(&mir.consts)
            .all(|(a, b)| a.to_bits() == b.to_bits());
    let effective_ok = effective_consts.len() == complexified.consts.len()
        && effective_consts
            .iter()
            .zip(&complexified.consts)
            .all(|(a, b)| a.to_bits() == b.to_bits());
    if !prefix_ok || !effective_ok {
        return Err(RusticolError::integrity(
            "SymJIT plane application builder and MIR constant tables diverge",
        ));
    }
    Ok((prog, reals, mir))
}

fn canonical_plane_optimization_level(
    config: &Config,
    display_path: &Path,
    layout: SymjitPlaneLayout,
) -> RusticolResult<u8> {
    if config.ty != CompilerType::Native {
        return Err(RusticolError::compatibility(format!(
            "SymJIT plane application {} uses a non-native compiler target; \
             regenerate it with the canonical pyAmpliCol plane configuration",
            display_path.display()
        )));
    }
    let mut canonical_optimization_level = None;
    for optimization_level in 0..=MAX_OPTIMIZATION_LEVEL {
        let expected =
            explicit_plane_config(layout.is_complex(), optimization_level, config.compress())?;
        if config.opt == expected.opt {
            canonical_optimization_level = Some(optimization_level);
            break;
        }
    }
    canonical_optimization_level.ok_or_else(|| {
        RusticolError::compatibility(format!(
            "SymJIT plane application {} uses noncanonical compiler options; \
             regenerate it with the canonical pyAmpliCol plane configuration",
            display_path.display()
        ))
    })
}

fn validate_simd_lane_width(
    has_simd_kernel: bool,
    simd_lanes: usize,
    display_path: &Path,
) -> RusticolResult<()> {
    let valid = if has_simd_kernel {
        matches!(simd_lanes, 2 | 4)
    } else {
        simd_lanes == 1
    };
    if !valid {
        return Err(RusticolError::compatibility(format!(
            "SymJIT plane application {} reports unsupported SIMD lane width {simd_lanes}; \
             expected scalar fallback, f64x2, or f64x4",
            display_path.display()
        )));
    }
    Ok(())
}

fn validate_compiled_kernels(application: &Application, display_path: &Path) -> RusticolResult<()> {
    let scalar = application.compiled.as_ref().ok_or_else(|| {
        RusticolError::compatibility(format!(
            "SymJIT plane application {} has no scalar native kernel",
            display_path.display()
        ))
    })?;
    if !scalar.support_indirect() {
        return Err(RusticolError::compatibility(format!(
            "SymJIT plane application {} scalar kernel does not support indirect plane descriptors",
            display_path.display()
        )));
    }
    if let Some(simd) = application.compiled_simd.as_ref()
        && (!simd.support_indirect() || simd.count_lanes() <= 1)
    {
        return Err(RusticolError::compatibility(format!(
            "SymJIT plane application {} has an invalid indirect SIMD kernel",
            display_path.display()
        )));
    }
    Ok(())
}

#[cfg(test)]
fn validate_slice_table(layout: SymjitPlaneLayout, planes: &[&mut [f64]]) -> RusticolResult<()> {
    let expected = layout.plane_count()?;
    if planes.len() != expected {
        return Err(RusticolError::invalid_argument(format!(
            "SymJIT plane table has {} planes, expected {expected}",
            planes.len()
        )));
    }
    let point_count = planes.first().map_or(0, |plane| plane.len());
    if let Some((index, plane)) = planes
        .iter()
        .enumerate()
        .find(|(_, plane)| plane.len() != point_count)
    {
        return Err(RusticolError::invalid_argument(format!(
            "SymJIT plane {index} has length {}, expected {point_count}",
            plane.len()
        )));
    }
    Ok(())
}

fn validate_raw_table(
    layout: SymjitPlaneLayout,
    planes: &[SymjitRawPlane<'_>],
) -> RusticolResult<()> {
    let expected = layout.plane_count()?;
    validate_raw_plane_count_and_ranges(expected, planes)
}

fn validate_raw_plane_count_and_ranges(
    expected: usize,
    planes: &[SymjitRawPlane<'_>],
) -> RusticolResult<()> {
    if planes.len() != expected {
        return Err(RusticolError::invalid_argument(format!(
            "SymJIT raw plane table has {} planes, expected {expected}",
            planes.len()
        )));
    }
    let point_count = planes.first().map_or(0, PlaneDescriptor::len);
    for (index, plane) in planes.iter().enumerate() {
        if plane.len() != point_count {
            return Err(RusticolError::invalid_argument(format!(
                "SymJIT raw plane {index} has length {}, expected {point_count}",
                plane.len()
            )));
        }
        let _ = plane.interval()?;
    }
    Ok(())
}

fn validate_raw_aliases(
    input_plane_count: usize,
    output_plane_count: usize,
    planes: &[SymjitRawPlane<'_>],
) -> RusticolResult<bool> {
    let expected = input_plane_count
        .checked_add(output_plane_count)
        .ok_or_else(|| RusticolError::invalid_argument("SymJIT plane count overflows usize"))?;
    if planes.len() != expected {
        return Err(RusticolError::invalid_argument(format!(
            "SymJIT raw plane table has {} planes, expected {expected}",
            planes.len()
        )));
    }

    // Sorted sweeps (O(n log n)): a table of thousands of planes is built
    // on every plane call. Output byte ranges sorted by start are mutually
    // disjoint iff every one ends at or before the next one starts; the
    // input/output relation then reads only the outputs whose range can
    // overlap each input's (outputs are disjoint, so their ends are sorted
    // too). The verdicts are those of the pairwise checks.
    let (inputs, outputs) = planes.split_at(input_plane_count);
    let mut sorted: Vec<(usize, usize)> = Vec::with_capacity(outputs.len());
    for output in outputs {
        if let Some(interval) = output.interval()? {
            sorted.push(interval);
        }
    }
    sorted.sort_unstable();
    if sorted.windows(2).any(|pair| pair[1].0 < pair[0].1) {
        return Err(RusticolError::invalid_argument(
            "SymJIT output planes overlap; output planes must be mutually disjoint",
        ));
    }

    let mut disjoint = true;
    for input in inputs {
        let Some(input_interval) = input.interval()? else {
            continue;
        };
        // The first output ending after the input starts; every overlapping
        // output follows it and starts before the input ends.
        let first = sorted.partition_point(|&(_, end)| end <= input_interval.0);
        for &output_interval in sorted[first..]
            .iter()
            .take_while(|&&(start, _)| start < input_interval.1)
        {
            if input_interval == output_interval {
                disjoint = false;
                continue;
            }
            return Err(RusticolError::invalid_argument(
                "a SymJIT input/output plane pair partially overlaps; only disjoint planes or exact aliases are supported",
            ));
        }
    }
    Ok(disjoint)
}

fn guard_symjit_panic<T>(
    operation: impl FnOnce() -> T,
    action: impl FnOnce() -> String,
) -> RusticolResult<T> {
    catch_unwind(AssertUnwindSafe(operation)).map_err(|payload| {
        RusticolError::compatibility(format!(
            "SymJIT panicked while trying to {}: {}",
            action(),
            panic_detail(payload)
        ))
    })
}

fn panic_detail(payload: Box<dyn Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RusticolErrorKind;

    /// The pairwise alias verdicts the sorted sweeps replaced.
    fn pairwise_aliases(
        inputs: &[Option<(usize, usize)>],
        outputs: &[Option<(usize, usize)>],
    ) -> Result<bool, &'static str> {
        let overlap = |a: (usize, usize), b: (usize, usize)| a.0 < b.1 && b.0 < a.1;
        for (i, a) in outputs.iter().enumerate() {
            for b in &outputs[i + 1..] {
                if let (Some(a), Some(b)) = (a, b)
                    && overlap(*a, *b)
                {
                    return Err("outputs");
                }
            }
        }
        let mut disjoint = true;
        for a in inputs.iter().flatten() {
            for b in outputs.iter().flatten() {
                if overlap(*a, *b) {
                    if a == b {
                        disjoint = false;
                    } else {
                        return Err("partial");
                    }
                }
            }
        }
        Ok(disjoint)
    }

    #[test]
    fn sorted_alias_sweeps_match_the_pairwise_verdicts() {
        // Random sub-slices of one buffer (shared, nested, exact, shifted
        // and empty ranges) against the pairwise checks.
        let mut buffer = vec![0.0_f64; 64];
        let base = buffer.as_mut_ptr();
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = |bound: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % bound as u64) as usize
        };
        let (mut accepted, mut aliased, mut refused) = (0, 0, 0);
        for round in 0..4000 {
            let len = 1 + round % 3;
            let (n_in, n_out) = (1 + next(4), 1 + next(4));
            let starts: Vec<usize> = (0..n_in + n_out)
                .map(|_| if next(9) == 0 { 0 } else { next(64 - 3) })
                .collect();
            let lens: Vec<usize> = (0..n_in + n_out)
                .map(|k| if next(17) == 0 && k > 0 { 0 } else { len })
                .collect();
            // Equal plane lengths are the table's, but the sweep itself
            // reads byte ranges only: vary them through the empty planes.
            let planes: Vec<SymjitRawPlane<'_>> = starts
                .iter()
                .zip(&lens)
                .map(|(&start, &len)| unsafe {
                    SymjitRawPlane::from_raw_parts(base.add(start), len).unwrap()
                })
                .collect();
            let intervals: Vec<Option<(usize, usize)>> = planes
                .iter()
                .map(|plane| plane.interval().unwrap())
                .collect();
            let expected = pairwise_aliases(&intervals[..n_in], &intervals[n_in..]);
            let got = validate_raw_aliases(n_in, n_out, &planes);
            match (expected, got) {
                (Ok(want), Ok(have)) => {
                    assert_eq!(want, have, "round {round}");
                    if want {
                        accepted += 1;
                    } else {
                        aliased += 1;
                    }
                }
                (Err(kind), Err(error)) => {
                    let message = error.message().to_owned();
                    assert_eq!(
                        message.contains("output planes overlap"),
                        kind == "outputs",
                        "round {round}: {message}"
                    );
                    refused += 1;
                }
                (want, have) => panic!(
                    "round {round}: {want:?} vs {:?}",
                    have.map_err(|e| e.message().to_owned())
                ),
            }
        }
        assert!(accepted > 0 && aliased > 0 && refused > 0);
    }

    #[cfg(feature = "symbolica-runtime")]
    #[test]
    fn cut_arguments_take_the_exact_side() {
        // At real inputs on a cut (a negated real under log, sqrt or a power
        // with a slot exponent; the complex-mass scheme's counterterm
        // argument -(m^2 - i m w) / mu^2 at a zero width) the plane equals
        // Symbolica's binary64 evaluator, exact arithmetic's side (+0), at
        // levels 0 and 2, and stays equal off the cut. Without the
        // canonicalisation (`canonical_cut_row`) SymJIT's negation takes the
        // other side (the control).
        use symbolica::atom::AtomCore;
        use symbolica::domains::float::Complex;
        let _unlock = crate::licence::unlock();
        let names = ["x", "m", "w", "mu", "p"];
        let symbols: Vec<_> = names
            .iter()
            .map(|n| symbolica::parse!(&format!("pyamplicol_symjit_tests::{n}")))
            .collect();
        let texts = [
            "sqrt(-{x})",
            "log(-{x})",
            "log(-({m}^2-1𝑖*{m}*{w})/{mu}^2)",
            "sqrt(-({m}^2-1𝑖*{m}*{w}))*{mu}",
            "(-{x}*{m})^{p}",
            "exp({x})*log({mu}^2/{m}^2)",
        ];
        let close = |a: f64, b: f64, scale: f64| (a - b).abs() <= 1e-12 * scale;
        let mut control_misses = Vec::new();
        for text in texts {
            let mut source = text.to_owned();
            for n in names {
                source = source.replace(
                    &format!("{{{n}}}"),
                    &format!("pyamplicol_symjit_tests::{n}"),
                );
            }
            let evaluator = symbolica::parse!(&source)
                .evaluator(&symbols)
                .build()
                .expect("an evaluator");
            let mut binary64 = evaluator.map_coeff(&|r| Complex::new(r.re.to_f64(), r.im.to_f64()));
            let exported = binary64.export_instructions();
            let program = InlinedProgram::of(&exported).expect("inlined");
            for x in [4.0, -4.0] {
                let point = [x, 91.188, 0.0, 1000.0, 0.5];
                let input: Vec<Complex<f64>> =
                    point.iter().map(|&v| Complex::new(v, 0.0)).collect();
                let mut expected = [Complex::new(0.0, 0.0)];
                binary64.evaluate(&input, &mut expected);
                let expected = expected[0];
                let scale = expected.re.abs().max(expected.im.abs());
                let values: Vec<f64> = point.iter().flat_map(|&v| [v, 0.0]).collect();
                for level in [0, 2] {
                    for is_canonical in [true, false] {
                        let bytes = compile_inlined_program(
                            &program,
                            (5, 1),
                            level,
                            false,
                            is_canonical,
                            false,
                        )
                        .expect("compiles");
                        let got = evaluate_plane_application_bytes(&bytes, 5, 1, &values, 1)
                            .expect("evaluates");
                        let agrees =
                            close(got[0], expected.re, scale) && close(got[1], expected.im, scale);
                        if is_canonical {
                            assert!(
                                agrees,
                                "{text} at x = {x}, level {level}: plane {got:?}, exact {expected:?}"
                            );
                        } else if !agrees {
                            control_misses.push((text, x, level));
                        }
                    }
                }
            }
        }
        // The control: SymJIT's own translation takes the other side of
        // every cut at both levels, at x = 4 (a negated real) and, for the
        // complex-mass forms (on the cut at w = 0 whatever x), at x = -4
        // too; never off a cut.
        for (text, x) in texts[..5].iter().flat_map(|t| [(*t, 4.0), (*t, -4.0)]) {
            let on_cut = x > 0.0 || !text.contains("{x}");
            for level in [0, 2] {
                assert_eq!(
                    control_misses.contains(&(text, x, level)),
                    on_cut,
                    "{text} at x = {x}, level {level}: {control_misses:?}"
                );
            }
        }
        assert!(
            control_misses.iter().all(|&(text, ..)| text != texts[5]),
            "{control_misses:?}"
        );
    }

    #[cfg(feature = "symbolica-runtime")]
    #[test]
    fn large_call_arguments_are_held_in_memory() {
        // SymJIT does not split the argument tree of a call through memory
        // (the cut canonicalisation of log and sqrt, a scalar primitive): a
        // balanced sum of 23 products of distinct inputs (nothing to factor)
        // read once by its call needs six
        // complex registers, one more than it has, and is refused as
        // composed (the control). Held in memory, the operand is an
        // assignment SymJIT splits: the plane equals Symbolica's binary64
        // evaluator, at levels 0 and 2. A program SymJIT translates as
        // composed compiles to the same bytes as before.
        use symbolica::atom::AtomCore;
        use symbolica::domains::float::Complex;
        let _unlock = crate::licence::unlock();
        // Inputs bound0 ... bound47; a chain multiplies the even input 2i
        // (i < 23, so 2i <= 44) by the input 2i + step (step odd, at most
        // 47): 23 products, each input at most once per chain.
        const WIDTH: usize = 48;
        const PRODUCTS: usize = 23;
        let name = |i: usize| format!("pyamplicol_symjit_tests::bound{i}");
        let symbols: Vec<_> = (0..WIDTH).map(|i| symbolica::parse!(&name(i))).collect();
        let chain = |step: usize| {
            (0..PRODUCTS)
                .map(|i| format!("{}*{}", name(2 * i), name((2 * i + step) % WIDTH)))
                .collect::<Vec<_>>()
                .join("+")
        };
        let texts = [
            format!("log({})", chain(1)),
            format!("sqrt({})*{}", chain(3), name(0)),
            format!("exp({})*log({}/{})", name(0), name(1), name(2)),
        ];
        let point: Vec<f64> = (0..WIDTH).map(|i| 0.5 + i as f64 / WIDTH as f64).collect();
        let values: Vec<f64> = point.iter().flat_map(|&v| [v, 0.0]).collect();
        let input: Vec<Complex<f64>> = point.iter().map(|&v| Complex::new(v, 0.0)).collect();
        for (index, text) in texts.iter().enumerate() {
            let evaluator = symbolica::parse!(text)
                .evaluator(&symbols)
                .build()
                .expect("an evaluator");
            let mut binary64 = evaluator.map_coeff(&|r| Complex::new(r.re.to_f64(), r.im.to_f64()));
            let mut expected = [Complex::new(0.0, 0.0)];
            binary64.evaluate(&input, &mut expected);
            let expected = expected[0];
            let scale = expected.re.abs().max(expected.im.abs());
            let program = InlinedProgram::of(&binary64.export_instructions()).expect("inlined");
            let shape = (WIDTH, 1);
            for level in [0, 2] {
                let composed = compile_inlined_program(&program, shape, level, false, true, false);
                let bounded = compile_inlined_program_bounded(&program, shape, level, false)
                    .expect("compiles");
                if index < 2 {
                    let error = composed.expect_err("the control is refused").to_string();
                    assert!(error.contains("not enough scratch registers"), "{error}");
                } else {
                    assert_eq!(composed.expect("compiles as composed"), bounded);
                }
                let got = evaluate_plane_application_bytes(&bounded, WIDTH, 1, &values, 1)
                    .expect("evaluates");
                assert!(
                    (got[0] - expected.re).abs() <= 1e-12 * scale
                        && (got[1] - expected.im).abs() <= 1e-12 * scale,
                    "{text}, level {level}: plane {got:?}, exact {expected:?}"
                );
            }
        }
    }

    const MODEL: &str = "
([('fun', ('temp', 0), 'square', [], [('param', 0)], False),
  ('add', ('temp', 1), [('temp', 0), ('param', 1)], 0),
  ('assign', ('out', 0), ('temp', 1))],
 2,
 [])
";
    const DIVERGENT_MODEL: &str = "
([('if_else', ('param', 0), 2),
  ('goto', 3),
  ('label', 2),
  ('label', 3),
  ('join', ('out', 0), ('param', 0), ('param', 1), ('param', 2))],
 2,
 [])
";
    const LENGTHS: &[usize] = &[1, 2, 3, 7, 8, 127, 128, 129, 1023, 1024, 1025];
    const SENTINEL: f64 = -9.876_543_210_123_456e211;

    fn application_bytes(complex: bool, opt_level: u8) -> Vec<u8> {
        let config = explicit_plane_config(complex, opt_level, true).unwrap();
        application_bytes_with_config(config)
    }

    fn application_bytes_with_config(config: Config) -> Vec<u8> {
        let mut compiler = Compiler::with_config(config);
        let mut application = compiler.translate(MODEL.to_string(), 2).unwrap();
        application.prepare_simd();
        let mut bytes = Vec::new();
        application.save(&mut bytes).unwrap();
        bytes
    }

    fn divergent_application_bytes() -> Vec<u8> {
        let config = explicit_plane_config(false, 3, true).unwrap();
        let mut compiler = Compiler::with_config(config);
        let mut application = compiler.translate(DIVERGENT_MODEL.to_string(), 3).unwrap();
        application.prepare_simd();
        let mut bytes = Vec::new();
        application.save(&mut bytes).unwrap();
        bytes
    }

    fn guarded_plane(len: usize, values: impl Fn(usize) -> f64) -> Vec<f64> {
        let mut plane = vec![SENTINEL; len + 2];
        for index in 0..len {
            plane[index + 1] = values(index);
        }
        plane
    }

    fn assert_guards(plane: &[f64]) {
        assert_eq!(plane.first().copied(), Some(SENTINEL));
        assert_eq!(plane.last().copied(), Some(SENTINEL));
    }

    fn assert_native_simd_lanes(kernel: &SymjitPlaneKernel) {
        #[cfg(target_arch = "aarch64")]
        assert_eq!(kernel.simd_lanes(), 2);
        #[cfg(target_arch = "x86_64")]
        assert_eq!(
            kernel.simd_lanes(),
            if std::is_x86_feature_detected!("avx") {
                4
            } else {
                1
            }
        );
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        assert_eq!(kernel.simd_lanes(), 1);
    }

    fn execute_forced_scalar(kernel: &SymjitPlaneKernel, table: &SymjitPlaneTable<'_>, len: usize) {
        for point in 0..len {
            let status = unsafe {
                (kernel.scalar)(
                    std::ptr::null(),
                    table.as_symjit_ptr(),
                    point,
                    kernel.applet.params.as_ptr(),
                )
            };
            assert_eq!(status, 0, "scalar status at point {point}");
        }
    }

    fn execute_forced_simd(kernel: &SymjitPlaneKernel, table: &SymjitPlaneTable<'_>, len: usize) {
        let mut point = 0;
        let mut simd_call_count = 0;
        if let Some(simd) = kernel.simd.filter(|_| kernel.simd_lanes() > 1) {
            while len - point >= kernel.simd_lanes() {
                let status = unsafe {
                    simd(
                        std::ptr::null(),
                        table.as_symjit_ptr(),
                        point,
                        kernel.applet.params.as_ptr(),
                    )
                };
                assert_eq!(status, 0, "SIMD status at row {point}");
                point += kernel.simd_lanes();
                simd_call_count += 1;
            }
        }
        if kernel.simd_lanes() > 1 && len >= kernel.simd_lanes() {
            assert!(simd_call_count > 0, "forced SIMD path executed no blocks");
        }
        while point < len {
            let status = unsafe {
                (kernel.scalar)(
                    std::ptr::null(),
                    table.as_symjit_ptr(),
                    point,
                    kernel.applet.params.as_ptr(),
                )
            };
            assert_eq!(status, 0, "scalar tail status at point {point}");
            point += 1;
        }
    }

    #[test]
    fn real_forced_scalar_and_simd_preserve_sentinels_for_all_lengths() {
        let bytes = application_bytes(false, 3);
        let kernel = SymjitPlaneKernel::load_bytes(
            &bytes,
            "real-contract.symjit",
            SymjitPlaneLayout::real(2, 1),
        )
        .unwrap();
        assert_eq!(kernel.input_plane_count(), 2);
        assert_eq!(kernel.output_plane_count(), 1);
        assert_native_simd_lanes(&kernel);

        for &len in LENGTHS {
            let mut x = guarded_plane(len, |i| i as f64 * 0.25 - 3.0);
            let mut y = guarded_plane(len, |i| 7.0 - i as f64 * 0.125);
            let mut scalar_out = guarded_plane(len, |_| f64::NAN);
            let mut simd_out = guarded_plane(len, |_| f64::NAN);
            {
                let table = kernel
                    .build_raw_table(vec![
                        PlaneDescriptor::from_slice(&mut x[1..len + 1]),
                        PlaneDescriptor::from_slice(&mut y[1..len + 1]),
                        PlaneDescriptor::from_slice(&mut scalar_out[1..len + 1]),
                    ])
                    .unwrap();
                assert_eq!(table.point_count(), len);
                execute_forced_scalar(&kernel, &table, len);
            }
            {
                let table = kernel
                    .build_raw_table(vec![
                        PlaneDescriptor::from_slice(&mut x[1..len + 1]),
                        PlaneDescriptor::from_slice(&mut y[1..len + 1]),
                        PlaneDescriptor::from_slice(&mut simd_out[1..len + 1]),
                    ])
                    .unwrap();
                execute_forced_simd(&kernel, &table, len);
            }
            for index in 0..len {
                let expected = x[index + 1] * x[index + 1] + y[index + 1];
                assert_eq!(
                    scalar_out[index + 1],
                    expected,
                    "scalar length {len}, point {index}"
                );
                assert_eq!(
                    simd_out[index + 1],
                    expected,
                    "SIMD length {len}, point {index}"
                );
            }
            assert_guards(&x);
            assert_guards(&y);
            assert_guards(&scalar_out);
            assert_guards(&simd_out);
        }
    }

    #[test]
    fn complex_forced_scalar_and_simd_cover_every_length() {
        let bytes =
            compile_symbolica_program_to_plane_application_bytes(MODEL, 2, 1, 3, true).unwrap();
        let kernel = SymjitPlaneKernel::load_bytes(
            &bytes,
            "complex-contract.symjit",
            SymjitPlaneLayout::complex(2, 1),
        )
        .unwrap();
        assert_eq!(kernel.input_plane_count(), 4);
        assert_eq!(kernel.output_plane_count(), 2);
        assert_native_simd_lanes(&kernel);

        for &len in LENGTHS {
            let mut x_re = guarded_plane(len, |i| i as f64 * 0.25 - 1.0);
            let mut x_im = guarded_plane(len, |i| 0.5 + i as f64 * 0.0625);
            let mut y_re = guarded_plane(len, |i| 2.0 - i as f64 * 0.125);
            let mut y_im = guarded_plane(len, |i| -0.75 + i as f64 * 0.03125);
            let mut scalar_out_re = guarded_plane(len, |_| f64::NAN);
            let mut scalar_out_im = guarded_plane(len, |_| f64::NAN);
            let mut simd_out_re = guarded_plane(len, |_| f64::NAN);
            let mut simd_out_im = guarded_plane(len, |_| f64::NAN);
            {
                let table = kernel
                    .build_raw_table(vec![
                        PlaneDescriptor::from_slice(&mut x_re[1..len + 1]),
                        PlaneDescriptor::from_slice(&mut x_im[1..len + 1]),
                        PlaneDescriptor::from_slice(&mut y_re[1..len + 1]),
                        PlaneDescriptor::from_slice(&mut y_im[1..len + 1]),
                        PlaneDescriptor::from_slice(&mut scalar_out_re[1..len + 1]),
                        PlaneDescriptor::from_slice(&mut scalar_out_im[1..len + 1]),
                    ])
                    .unwrap();
                execute_forced_scalar(&kernel, &table, len);
            }
            {
                let table = kernel
                    .build_raw_table(vec![
                        PlaneDescriptor::from_slice(&mut x_re[1..len + 1]),
                        PlaneDescriptor::from_slice(&mut x_im[1..len + 1]),
                        PlaneDescriptor::from_slice(&mut y_re[1..len + 1]),
                        PlaneDescriptor::from_slice(&mut y_im[1..len + 1]),
                        PlaneDescriptor::from_slice(&mut simd_out_re[1..len + 1]),
                        PlaneDescriptor::from_slice(&mut simd_out_im[1..len + 1]),
                    ])
                    .unwrap();
                execute_forced_simd(&kernel, &table, len);
            }
            for index in 0..len {
                let xr = x_re[index + 1];
                let xi = x_im[index + 1];
                let expected_re = xr * xr - xi * xi + y_re[index + 1];
                let expected_im = 2.0 * xr * xi + y_im[index + 1];
                for (lane, actual_re, actual_im) in [
                    ("scalar", scalar_out_re[index + 1], scalar_out_im[index + 1]),
                    ("SIMD", simd_out_re[index + 1], simd_out_im[index + 1]),
                ] {
                    assert_eq!(
                        actual_re, expected_re,
                        "{lane} length {len}, point {index}, real"
                    );
                    assert_eq!(
                        actual_im, expected_im,
                        "{lane} length {len}, point {index}, imaginary"
                    );
                }
            }
            for plane in [
                &x_re,
                &x_im,
                &y_re,
                &y_im,
                &scalar_out_re,
                &scalar_out_im,
                &simd_out_re,
                &simd_out_im,
            ] {
                assert_guards(plane);
            }
        }
    }

    #[test]
    fn unaligned_subrange_uses_scalar_head_and_tail() {
        let bytes = application_bytes(false, 2);
        let kernel = SymjitPlaneKernel::load_bytes(
            &bytes,
            "unaligned-contract.symjit",
            SymjitPlaneLayout::real(2, 1),
        )
        .unwrap();
        let len = 19;
        let mut x: Vec<f64> = (0..len).map(|i| i as f64 + 1.0).collect();
        let mut y: Vec<f64> = (0..len).map(|i| i as f64 * 0.5).collect();
        let mut out = vec![SENTINEL; len];
        {
            let mut bound = kernel
                .bind(vec![x.as_mut_slice(), y.as_mut_slice(), out.as_mut_slice()])
                .unwrap();
            bound.execute_range(1, len - 3).unwrap();
        }
        assert_eq!(out[0], SENTINEL);
        assert_eq!(out[len - 2], SENTINEL);
        assert_eq!(out[len - 1], SENTINEL);
        for index in 1..len - 2 {
            assert_eq!(out[index], x[index] * x[index] + y[index]);
        }
    }

    #[test]
    fn raw_binding_executes_duplicate_inputs_without_overlapping_references() {
        let bytes = application_bytes(false, 2);
        let kernel = SymjitPlaneKernel::load_bytes(
            &bytes,
            "duplicate-contract.symjit",
            SymjitPlaneLayout::real(2, 1),
        )
        .unwrap();
        for &len in LENGTHS {
            let mut input: Vec<f64> = (1..=len).map(|value| value as f64).collect();
            let mut output = vec![0.0; len];
            let duplicate = input.as_mut_ptr();
            {
                let mut bound = kernel
                    .bind_raw(vec![
                        // SAFETY: Both descriptors share live, synchronized
                        // read-only input storage for the duration of execution.
                        unsafe { PlaneDescriptor::from_raw_parts(duplicate, input.len()).unwrap() },
                        unsafe { PlaneDescriptor::from_raw_parts(duplicate, input.len()).unwrap() },
                        PlaneDescriptor::from_slice(output.as_mut_slice()),
                    ])
                    .unwrap();
                bound.execute_all().unwrap();
            }
            for (index, value) in input.iter().copied().enumerate() {
                assert_eq!(
                    output[index],
                    value * value + value,
                    "length {len}, point {index}"
                );
            }
        }
    }

    #[test]
    fn raw_binding_executes_input_output_alias_from_prologue_snapshot() {
        let bytes = application_bytes(false, 2);
        let kernel = SymjitPlaneKernel::load_bytes(
            &bytes,
            "alias-contract.symjit",
            SymjitPlaneLayout::real(2, 1),
        )
        .unwrap();
        for &len in LENGTHS {
            let mut first: Vec<f64> = (1..=len).map(|value| value as f64).collect();
            let original_first = first.clone();
            let mut second: Vec<f64> = (0..len).map(|index| 10.0 + index as f64).collect();
            let alias = first.as_mut_ptr();
            {
                let mut bound = kernel
                    .bind_raw(vec![
                        // SAFETY: The P-kernel snapshots its inputs in the
                        // prologue before overwriting the aliased output.
                        unsafe { PlaneDescriptor::from_raw_parts(alias, first.len()).unwrap() },
                        PlaneDescriptor::from_slice(second.as_mut_slice()),
                        unsafe { PlaneDescriptor::from_raw_parts(alias, first.len()).unwrap() },
                    ])
                    .unwrap();
                assert!(!bound.table.simd_safe());
                bound.execute_all().unwrap();
            }
            for index in 0..first.len() {
                assert_eq!(
                    first[index],
                    original_first[index] * original_first[index] + second[index],
                    "length {len}, point {index}"
                );
            }
        }
    }

    #[test]
    fn complex_raw_binding_supports_duplicate_inputs_for_all_lengths() {
        let bytes =
            compile_symbolica_program_to_plane_application_bytes(MODEL, 2, 1, 2, true).unwrap();
        let kernel = SymjitPlaneKernel::load_bytes(
            &bytes,
            "complex-duplicate-contract.symjit",
            SymjitPlaneLayout::complex(2, 1),
        )
        .unwrap();
        for &len in LENGTHS {
            let mut input_re: Vec<f64> = (0..len).map(|index| 0.5 + index as f64 * 0.25).collect();
            let mut input_im: Vec<f64> =
                (0..len).map(|index| -0.75 + index as f64 * 0.125).collect();
            let mut output_re = vec![0.0; len];
            let mut output_im = vec![0.0; len];
            let input_re_pointer = input_re.as_mut_ptr();
            let input_im_pointer = input_im.as_mut_ptr();
            {
                let mut bound = kernel
                    .bind_raw(vec![
                        unsafe {
                            PlaneDescriptor::from_raw_parts(input_re_pointer, input_re.len())
                                .unwrap()
                        },
                        unsafe {
                            PlaneDescriptor::from_raw_parts(input_im_pointer, input_im.len())
                                .unwrap()
                        },
                        unsafe {
                            PlaneDescriptor::from_raw_parts(input_re_pointer, input_re.len())
                                .unwrap()
                        },
                        unsafe {
                            PlaneDescriptor::from_raw_parts(input_im_pointer, input_im.len())
                                .unwrap()
                        },
                        PlaneDescriptor::from_slice(output_re.as_mut_slice()),
                        PlaneDescriptor::from_slice(output_im.as_mut_slice()),
                    ])
                    .unwrap();
                bound.execute_all().unwrap();
            }
            for index in 0..len {
                let real = input_re[index];
                let imaginary = input_im[index];
                let expected_re = real * real - imaginary * imaginary + real;
                let expected_im = 2.0 * real * imaginary + imaginary;
                assert_eq!(
                    output_re[index], expected_re,
                    "length {len}, point {index}, real"
                );
                assert_eq!(
                    output_im[index], expected_im,
                    "length {len}, point {index}, imaginary"
                );
            }
        }
    }

    #[test]
    fn complex_raw_binding_supports_exact_output_aliases_for_all_lengths() {
        let bytes =
            compile_symbolica_program_to_plane_application_bytes(MODEL, 2, 1, 2, true).unwrap();
        let kernel = SymjitPlaneKernel::load_bytes(
            &bytes,
            "complex-alias-contract.symjit",
            SymjitPlaneLayout::complex(2, 1),
        )
        .unwrap();
        for &len in LENGTHS {
            let mut first_re: Vec<f64> = (0..len).map(|index| 1.0 + index as f64 * 0.25).collect();
            let mut first_im: Vec<f64> =
                (0..len).map(|index| -0.5 + index as f64 * 0.125).collect();
            let original_first: Vec<(f64, f64)> = first_re
                .iter()
                .copied()
                .zip(first_im.iter().copied())
                .collect();
            let mut second_re: Vec<f64> =
                (0..len).map(|index| 3.0 - index as f64 * 0.125).collect();
            let mut second_im: Vec<f64> =
                (0..len).map(|index| 0.25 + index as f64 * 0.0625).collect();
            let first_re_pointer = first_re.as_mut_ptr();
            let first_im_pointer = first_im.as_mut_ptr();
            {
                let mut bound = kernel
                    .bind_raw(vec![
                        unsafe {
                            PlaneDescriptor::from_raw_parts(first_re_pointer, first_re.len())
                                .unwrap()
                        },
                        unsafe {
                            PlaneDescriptor::from_raw_parts(first_im_pointer, first_im.len())
                                .unwrap()
                        },
                        PlaneDescriptor::from_slice(second_re.as_mut_slice()),
                        PlaneDescriptor::from_slice(second_im.as_mut_slice()),
                        unsafe {
                            PlaneDescriptor::from_raw_parts(first_re_pointer, first_re.len())
                                .unwrap()
                        },
                        unsafe {
                            PlaneDescriptor::from_raw_parts(first_im_pointer, first_im.len())
                                .unwrap()
                        },
                    ])
                    .unwrap();
                assert!(!bound.table.simd_safe());
                bound.execute_all().unwrap();
            }
            for index in 0..len {
                let (real, imaginary) = original_first[index];
                let expected_re = real * real - imaginary * imaginary + second_re[index];
                let expected_im = 2.0 * real * imaginary + second_im[index];
                assert_eq!(
                    first_re[index], expected_re,
                    "length {len}, point {index}, real"
                );
                assert_eq!(
                    first_im[index], expected_im,
                    "length {len}, point {index}, imaginary"
                );
            }
        }
    }

    #[test]
    fn shifted_input_output_overlap_is_rejected() {
        let bytes = application_bytes(false, 2);
        let kernel = SymjitPlaneKernel::load_bytes(
            &bytes,
            "partial-overlap-contract.symjit",
            SymjitPlaneLayout::real(2, 1),
        )
        .unwrap();
        let len = 8;
        let mut overlapping = vec![1.0; len + 1];
        let base = overlapping.as_mut_ptr();
        let checked = [
            unsafe { PlaneDescriptor::from_raw_parts(base, len).unwrap() },
            unsafe { PlaneDescriptor::from_raw_parts(base.add(1), len).unwrap() },
            unsafe { PlaneDescriptor::from_raw_parts(base, len).unwrap() },
        ];
        let checked_error = kernel.validate_raw_descriptors(&checked).unwrap_err();
        assert_eq!(checked_error.kind(), RusticolErrorKind::InvalidArgument);
        assert!(checked_error.message().contains("partially overlaps"));

        let error = kernel
            .bind_raw(vec![
                unsafe { PlaneDescriptor::from_raw_parts(base, len).unwrap() },
                unsafe { PlaneDescriptor::from_raw_parts(base.add(1), len).unwrap() },
                unsafe { PlaneDescriptor::from_raw_parts(base, len).unwrap() },
            ])
            .unwrap_err();
        assert_eq!(error.kind(), RusticolErrorKind::InvalidArgument);
        assert!(error.message().contains("partially overlaps"));
        assert!(error.message().contains("exact aliases"));
    }

    #[test]
    fn overlapping_output_planes_are_rejected() {
        let len = 8;
        let mut input = vec![1.0; len];
        let mut overlapping_outputs = vec![0.0; len + 1];
        let output_base = overlapping_outputs.as_mut_ptr();
        let descriptors = [
            PlaneDescriptor::from_slice(input.as_mut_slice()),
            unsafe { PlaneDescriptor::from_raw_parts(output_base, len).unwrap() },
            unsafe { PlaneDescriptor::from_raw_parts(output_base.add(1), len).unwrap() },
        ];
        let error = validate_raw_aliases(1, 2, &descriptors).unwrap_err();
        assert_eq!(error.kind(), RusticolErrorKind::InvalidArgument);
        assert!(error.message().contains("output planes overlap"));
        assert!(error.message().contains("mutually disjoint"));
    }

    #[test]
    fn divergent_simd_block_replays_every_lane_with_the_scalar_kernel() {
        let bytes = divergent_application_bytes();
        let kernel = SymjitPlaneKernel::load_bytes(
            &bytes,
            "divergent-contract.symjit",
            SymjitPlaneLayout::real(3, 1),
        )
        .unwrap();
        let len = kernel.simd_lanes().max(2) * 2;
        let mut condition: Vec<f64> = (0..len)
            .map(|index| if index.is_multiple_of(2) { 1.0 } else { 0.0 })
            .collect();
        let mut if_true: Vec<f64> = (0..len).map(|index| 10.0 + index as f64).collect();
        let mut if_false: Vec<f64> = (0..len).map(|index| -20.0 - index as f64).collect();
        let mut output = vec![SENTINEL; len];

        let mut table = kernel
            .build_raw_table(vec![
                PlaneDescriptor::from_slice(condition.as_mut_slice()),
                PlaneDescriptor::from_slice(if_true.as_mut_slice()),
                PlaneDescriptor::from_slice(if_false.as_mut_slice()),
                PlaneDescriptor::from_slice(output.as_mut_slice()),
            ])
            .unwrap();
        assert!(table.simd_safe());

        if let Some(simd) = kernel.simd.filter(|_| kernel.simd_lanes() > 1) {
            // Establish that this input really exercises SymJIT's nonzero
            // lane-divergence status rather than only the scalar fallback.
            let status = unsafe {
                simd(
                    std::ptr::null(),
                    table.as_symjit_ptr(),
                    0,
                    kernel.applet.params.as_ptr(),
                )
            };
            assert_ne!(status, 0);
        }

        kernel.execute_table(&mut table, 0, len).unwrap();
        for index in 0..len {
            assert_eq!(
                output[index],
                if condition[index] != 0.0 {
                    if_true[index]
                } else {
                    if_false[index]
                }
            );
        }
    }

    #[test]
    fn divergent_input_output_alias_disables_simd_before_execution() {
        let bytes = divergent_application_bytes();
        let kernel = SymjitPlaneKernel::load_bytes(
            &bytes,
            "divergent-alias-contract.symjit",
            SymjitPlaneLayout::real(3, 1),
        )
        .unwrap();
        let len = kernel.simd_lanes().max(2) * 2;
        let mut condition_and_output: Vec<f64> = (0..len)
            .map(|index| if index.is_multiple_of(2) { 1.0 } else { 0.0 })
            .collect();
        let original_condition = condition_and_output.clone();
        let mut if_true: Vec<f64> = (0..len).map(|index| 30.0 + index as f64).collect();
        let mut if_false: Vec<f64> = (0..len).map(|index| -40.0 - index as f64).collect();
        let alias = condition_and_output.as_mut_ptr();

        let mut table = kernel
            .build_raw_table(vec![
                unsafe {
                    PlaneDescriptor::from_raw_parts(alias, condition_and_output.len()).unwrap()
                },
                PlaneDescriptor::from_slice(if_true.as_mut_slice()),
                PlaneDescriptor::from_slice(if_false.as_mut_slice()),
                unsafe {
                    PlaneDescriptor::from_raw_parts(alias, condition_and_output.len()).unwrap()
                },
            ])
            .unwrap();
        assert!(!table.simd_safe());

        kernel.execute_table(&mut table, 0, len).unwrap();
        for index in 0..len {
            assert_eq!(
                condition_and_output[index],
                if original_condition[index] != 0.0 {
                    if_true[index]
                } else {
                    if_false[index]
                }
            );
        }
    }

    #[test]
    fn disjoint_raw_binding_executes_without_descriptor_repacking() {
        let bytes = application_bytes(false, 2);
        let kernel = SymjitPlaneKernel::load_bytes(
            &bytes,
            "raw-contract.symjit",
            SymjitPlaneLayout::real(2, 1),
        )
        .unwrap();
        let mut x = vec![2.0, 3.0, 4.0, 5.0];
        let mut y = vec![1.0, 2.0, 3.0, 4.0];
        let mut out = vec![0.0; 4];
        {
            let mut table = kernel
                .build_raw_table(vec![
                    PlaneDescriptor::from_slice(x.as_mut_slice()),
                    PlaneDescriptor::from_slice(y.as_mut_slice()),
                    PlaneDescriptor::from_slice(out.as_mut_slice()),
                ])
                .unwrap();
            assert_eq!(table.point_count(), 4);
            let table_address = table.as_symjit_ptr().addr();
            kernel.execute_table(&mut table, 0, 4).unwrap();
            assert_eq!(table_address, table.as_symjit_ptr().addr());
        }
        assert_eq!(out, [5.0, 11.0, 19.0, 29.0]);
    }

    #[test]
    fn raw_table_rebind_preserves_descriptor_allocation_and_executes_new_planes() {
        let bytes = application_bytes(false, 2);
        let kernel = SymjitPlaneKernel::load_bytes(
            &bytes,
            "raw-rebind-contract.symjit",
            SymjitPlaneLayout::real(2, 1),
        )
        .unwrap();
        let mut first_x = vec![2.0, 3.0, 4.0, 5.0];
        let mut first_y = vec![1.0, 2.0, 3.0, 4.0];
        let mut first_out = vec![0.0; 4];
        let mut second_x = vec![6.0, 7.0, 8.0, 9.0];
        let mut second_y = vec![5.0, 6.0, 7.0, 8.0];
        let mut second_out = vec![0.0; 4];

        {
            let mut table = kernel
                .build_raw_table(vec![
                    PlaneDescriptor::from_slice(first_x.as_mut_slice()),
                    PlaneDescriptor::from_slice(first_y.as_mut_slice()),
                    PlaneDescriptor::from_slice(first_out.as_mut_slice()),
                ])
                .unwrap();
            let table_address = table.as_symjit_ptr().addr();
            kernel.execute_table(&mut table, 0, 4).unwrap();

            let replacement = [
                // SAFETY: Each allocation is live, aligned, synchronized, and
                // retains its length until the table is dropped.
                unsafe {
                    PlaneDescriptor::from_raw_parts(second_x.as_mut_ptr(), second_x.len()).unwrap()
                },
                unsafe {
                    PlaneDescriptor::from_raw_parts(second_y.as_mut_ptr(), second_y.len()).unwrap()
                },
                unsafe {
                    PlaneDescriptor::from_raw_parts(second_out.as_mut_ptr(), second_out.len())
                        .unwrap()
                },
            ];
            // SAFETY: No kernel invocation overlaps the rebind and all
            // replacement allocations outlive the table.
            unsafe { table.rebind_raw(&replacement) }.unwrap();
            assert_eq!(table_address, table.as_symjit_ptr().addr());
            kernel.execute_table(&mut table, 0, 4).unwrap();
            assert_eq!(table_address, table.as_symjit_ptr().addr());
        }

        assert_eq!(first_out, [5.0, 11.0, 19.0, 29.0]);
        assert_eq!(second_out, [41.0, 55.0, 71.0, 89.0]);
    }

    #[test]
    fn raw_table_rebind_recomputes_input_output_alias_simd_safety() {
        let bytes = application_bytes(false, 2);
        let kernel = SymjitPlaneKernel::load_bytes(
            &bytes,
            "raw-rebind-alias-contract.symjit",
            SymjitPlaneLayout::real(2, 1),
        )
        .unwrap();
        let mut x = vec![2.0, 3.0, 4.0, 5.0];
        let mut y = vec![1.0, 2.0, 3.0, 4.0];
        let mut first_output = vec![0.0; 4];
        let mut second_output = vec![0.0; 4];
        let x_pointer = x.as_mut_ptr();
        let y_pointer = y.as_mut_ptr();
        let first_output_pointer = first_output.as_mut_ptr();
        let second_output_pointer = second_output.as_mut_ptr();

        let mut table = kernel
            .build_raw_table(vec![
                unsafe { PlaneDescriptor::from_raw_parts(x_pointer, x.len()).unwrap() },
                unsafe { PlaneDescriptor::from_raw_parts(y_pointer, y.len()).unwrap() },
                unsafe {
                    PlaneDescriptor::from_raw_parts(first_output_pointer, first_output.len())
                        .unwrap()
                },
            ])
            .unwrap();
        assert!(table.simd_safe());

        let aliased = [
            unsafe { PlaneDescriptor::from_raw_parts(x_pointer, x.len()).unwrap() },
            unsafe { PlaneDescriptor::from_raw_parts(y_pointer, y.len()).unwrap() },
            unsafe { PlaneDescriptor::from_raw_parts(x_pointer, x.len()).unwrap() },
        ];
        unsafe { table.rebind_raw(&aliased) }.unwrap();
        assert!(!table.simd_safe());

        let disjoint = [
            unsafe { PlaneDescriptor::from_raw_parts(x_pointer, x.len()).unwrap() },
            unsafe { PlaneDescriptor::from_raw_parts(y_pointer, y.len()).unwrap() },
            unsafe {
                PlaneDescriptor::from_raw_parts(second_output_pointer, second_output.len()).unwrap()
            },
        ];
        unsafe { table.rebind_raw(&disjoint) }.unwrap();
        assert!(table.simd_safe());
    }

    unsafe fn status_kernel(
        _mem: *const f64,
        _states: *const SymjitPlaneDescriptor<f64>,
        index: usize,
        _params: *const f64,
    ) -> i32 {
        if index == 2 { 17 } else { 0 }
    }

    unsafe fn replay_scalar_kernel(
        _mem: *const f64,
        states: *const SymjitPlaneDescriptor<f64>,
        index: usize,
        _params: *const f64,
    ) -> i32 {
        unsafe {
            let input = *(*states).data.add(index);
            *(*states.add(1)).data.add(index) = input + 0.5;
        }
        0
    }

    unsafe fn divergent_vector_kernel(
        _mem: *const f64,
        states: *const SymjitPlaneDescriptor<f64>,
        point: usize,
        _params: *const f64,
    ) -> i32 {
        unsafe {
            for lane in 0..4 {
                *(*states.add(1)).data.add(point + lane) = SENTINEL;
            }
        }
        1
    }

    #[test]
    fn synthetic_divergence_status_replays_the_whole_simd_block() {
        let mut input: Vec<f64> = (0..11).map(|index| index as f64).collect();
        let mut output = vec![SENTINEL; input.len()];
        let descriptors = [
            unsafe { SymjitPlaneDescriptor::from_raw_parts(input.as_mut_ptr(), input.len()) },
            unsafe { SymjitPlaneDescriptor::from_raw_parts(output.as_mut_ptr(), output.len()) },
        ];

        let failure = invoke_range(
            replay_scalar_kernel,
            Some(divergent_vector_kernel),
            4,
            descriptors.as_ptr(),
            std::ptr::null(),
            1,
            input.len() - 1,
        )
        .unwrap();
        assert_eq!(failure, None);
        assert_eq!(output[0], SENTINEL);
        assert_eq!(output[input.len() - 1], SENTINEL);
        for index in 1..input.len() - 1 {
            assert_eq!(output[index], input[index] + 0.5);
        }
    }

    unsafe fn replay_status_kernel(
        _mem: *const f64,
        _states: *const SymjitPlaneDescriptor<f64>,
        index: usize,
        _params: *const f64,
    ) -> i32 {
        if index == 5 { 29 } else { 0 }
    }

    unsafe fn divergence_status_only_kernel(
        _mem: *const f64,
        _states: *const SymjitPlaneDescriptor<f64>,
        _point: usize,
        _params: *const f64,
    ) -> i32 {
        1
    }

    #[test]
    fn scalar_status_during_divergent_replay_is_reported_at_the_point() {
        let failure = invoke_range(
            replay_status_kernel,
            Some(divergence_status_only_kernel),
            4,
            std::ptr::null(),
            std::ptr::null(),
            4,
            8,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            failure,
            StatusFailure {
                index: 5,
                status: 29,
            }
        );
    }

    #[test]
    fn nonzero_kernel_status_is_contained() {
        let failure = invoke_range(
            status_kernel,
            None,
            1,
            std::ptr::null(),
            std::ptr::null(),
            0,
            4,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            failure,
            StatusFailure {
                index: 2,
                status: 17,
            }
        );
    }

    #[test]
    fn symjit_panics_are_contained_with_dependency_context() {
        let error = guard_symjit_panic(
            || panic!("probe panic"),
            || "exercise the panic-containment probe".to_string(),
        )
        .unwrap_err();
        assert_eq!(error.kind(), RusticolErrorKind::Compatibility);
        assert!(
            error
                .message()
                .contains("SymJIT panicked while trying to exercise the panic-containment probe")
        );
        assert!(error.message().contains("probe panic"));
    }

    #[test]
    fn storage_header_dimensions_and_trailing_bytes_fail_closed() {
        let bytes = application_bytes(false, 2);

        // v4 stores Config.num_args; a v3 payload needs regeneration, not
        // metadata relabeling or an implicit historical-format migration.
        for version in [3_usize, 5] {
            let mut unsupported_version = bytes.clone();
            unsupported_version[8..16].copy_from_slice(&version.to_le_bytes());
            let error = SymjitPlaneKernel::load_bytes(
                &unsupported_version,
                "unsupported-storage.symjit",
                SymjitPlaneLayout::real(2, 1),
            )
            .unwrap_err();
            assert_eq!(error.kind(), RusticolErrorKind::Compatibility);
            assert!(error.message().contains("expected 4"));
        }

        let mut bad_magic = bytes.clone();
        bad_magic[0] ^= 1;
        let error = SymjitPlaneKernel::load_bytes(
            &bad_magic,
            "bad-magic.symjit",
            SymjitPlaneLayout::real(2, 1),
        )
        .unwrap_err();
        assert_eq!(error.kind(), RusticolErrorKind::Compatibility);

        let error = SymjitPlaneKernel::load_bytes(
            &bytes,
            "bad-shape.symjit",
            SymjitPlaneLayout::real(3, 1),
        )
        .unwrap_err();
        assert_eq!(error.kind(), RusticolErrorKind::Integrity);

        let mut trailing = bytes;
        trailing.push(0);
        let error = SymjitPlaneKernel::load_bytes(
            &trailing,
            "trailing.symjit",
            SymjitPlaneLayout::real(2, 1),
        )
        .unwrap_err();
        assert_eq!(error.kind(), RusticolErrorKind::Integrity);
    }

    #[test]
    fn migration_contract_rejects_stored_simd512_configuration() {
        let mut config = explicit_plane_config(false, 2, true).unwrap();
        config.enable_simd512(true);
        let bytes = application_bytes_with_config(config);
        let error =
            SymjitPlaneKernel::load_bytes(&bytes, "simd512.symjit", SymjitPlaneLayout::real(2, 1))
                .unwrap_err();
        assert_eq!(error.kind(), RusticolErrorKind::Compatibility);
        assert!(error.message().contains("SIMD512"));
    }

    #[test]
    fn migration_contract_rejects_noncanonical_stored_configuration() {
        let mut config = explicit_plane_config(false, 2, true).unwrap();
        config.set_simd(false);
        let bytes = application_bytes_with_config(config);
        let error =
            SymjitPlaneKernel::load_bytes(&bytes, "scalar.symjit", SymjitPlaneLayout::real(2, 1))
                .unwrap_err();
        assert_eq!(error.kind(), RusticolErrorKind::Compatibility);
        assert!(error.message().contains("noncanonical compiler options"));
        assert!(error.message().contains("regenerate"));
    }

    #[test]
    fn migration_contract_rejects_non_native_compiler_target() {
        let mut config = explicit_plane_config(false, 2, true).unwrap();
        config.ty = CompilerType::ByteCode;
        let error = canonical_plane_optimization_level(
            &config,
            Path::new("bytecode.symjit"),
            SymjitPlaneLayout::real(2, 1),
        )
        .unwrap_err();
        assert_eq!(error.kind(), RusticolErrorKind::Compatibility);
        assert!(error.message().contains("non-native compiler target"));
        assert!(error.message().contains("regenerate"));
    }

    #[test]
    fn migration_contract_accepts_only_scalar_f64x2_or_f64x4_runtime_lanes() {
        let path = Path::new("lane-contract.symjit");
        for (has_simd, lanes) in [(false, 1), (true, 2), (true, 4)] {
            validate_simd_lane_width(has_simd, lanes, path).unwrap();
        }
        for (has_simd, lanes) in [(true, 1), (false, 2), (true, 8)] {
            let error = validate_simd_lane_width(has_simd, lanes, path).unwrap_err();
            assert_eq!(error.kind(), RusticolErrorKind::Compatibility);
            assert!(error.message().contains("unsupported SIMD lane width"));
        }
    }

    #[test]
    fn compile_helper_rejects_invalid_cold_path_inputs() {
        let error =
            compile_symbolica_program_to_plane_application_bytes("", 2, 1, 2, false).unwrap_err();
        assert_eq!(error.kind(), RusticolErrorKind::InvalidArgument);
        let error = compile_symbolica_program_to_plane_application_bytes(MODEL, 2, 1, 4, false)
            .unwrap_err();
        assert_eq!(error.kind(), RusticolErrorKind::InvalidArgument);
    }

    /// One output per scalar primitive, and the `equal`-guarded branch shape
    /// of a model helper function (Symbolica's `if`), all inlined calls.
    const PRIMITIVE_MODEL: &str = "
([('fun', ('temp', 0), 'pyamplicol_scalar_v1::equal', [], [('param', 0), ('param', 1)], False),
  ('if_else', ('temp', 0), 1),
  ('assign', ('temp', 1), ('param', 0)),
  ('goto', 2),
  ('label', 1),
  ('mul', ('temp', 2), [('param', 1), ('const', 0)], 0),
  ('label', 2),
  ('join', ('out', 0), ('temp', 0), ('temp', 1), ('temp', 2)),
  ('assign', ('out', 1), ('temp', 0)),
  ('fun', ('out', 2), 'pyamplicol_scalar_v1::truth', [], [('param', 0)], False),
  ('fun', ('out', 3), 'pyamplicol_scalar_v1::less', [], [('param', 0), ('param', 1)], False),
  ('fun', ('out', 4), 'pyamplicol_scalar_v1::less_equal', [], [('param', 0), ('param', 1)], False),
  ('fun', ('out', 5), 'pyamplicol_scalar_v1::real_part', [], [('param', 0)], False),
  ('fun', ('out', 6), 'pyamplicol_scalar_v1::imaginary_part', [], [('param', 0)], False)],
 3,
 [3])
";

    fn same_value(left: f64, right: f64) -> bool {
        left.to_bits() == right.to_bits() || (left.is_nan() && right.is_nan())
    }

    #[test]
    fn scalar_primitives_compile_relocate_and_match_the_native_semantics() {
        let bytes =
            compile_symbolica_program_to_plane_application_bytes(PRIMITIVE_MODEL, 2, 7, 2, false)
                .unwrap();
        // The stored IR names the primitives; loading binds them again.
        let name = b"symbolica_pyamplicol_scalar_v1::equal";
        assert!(bytes.windows(name.len()).any(|window| window == name));
        let pairs: [((f64, f64), (f64, f64)); 11] = [
            ((1.5, 0.0), (1.5, 0.0)),
            ((1.5, 0.0), (2.5, 0.0)),
            ((2.5, 0.0), (1.5, 0.0)),
            ((0.0, 0.0), (-0.0, 0.0)),
            ((1.0, 2.0), (1.0, 2.0)),
            ((1.0, 2.0), (1.0, -2.0)),
            ((0.0, 1.0), (3.0, 0.0)),
            ((f64::NAN, 0.0), (1.0, 0.0)),
            ((f64::INFINITY, 0.0), (1.0, 0.0)),
            ((-4.0, 0.0), (-4.0, 0.0)),
            ((0.0, 0.0), (0.0, 0.0)),
        ];
        // Long enough for SIMD blocks with divergent lanes, scalar replay
        // and a scalar tail.
        let points: Vec<_> = pairs.iter().cycle().take(3 * pairs.len()).collect();
        let inputs: Vec<f64> = points
            .iter()
            .flat_map(|(x, y)| [x.0, x.1, y.0, y.1])
            .collect();
        let outputs =
            evaluate_plane_application_bytes(&bytes, 2, 7, &inputs, points.len()).unwrap();
        for (point, (x, y)) in points.iter().enumerate() {
            let primitive = |args: &[(f64, f64)], mode| {
                crate::scalar_primitives::scalar_primitive_f64(args, mode)
            };
            let equal = primitive(&[*x, *y], 1);
            let branch = if equal.0 != 0.0 || equal.1 != 0.0 {
                *x
            } else {
                (3.0 * y.0, 3.0 * y.1)
            };
            let expected = [
                branch,
                equal,
                primitive(&[*x], 0),
                primitive(&[*x, *y], 2),
                primitive(&[*x, *y], 3),
                primitive(&[*x], 4),
                primitive(&[*x], 5),
            ];
            for (output, value) in expected.iter().enumerate() {
                let at = 14 * point + 2 * output;
                assert!(
                    same_value(outputs[at], value.0) && same_value(outputs[at + 1], value.1),
                    "point {point} {x:?} {y:?} output {output}: {:?} != {value:?}",
                    (outputs[at], outputs[at + 1])
                );
            }
        }
    }

    #[test]
    fn plane_compiler_refuses_unregistered_functions() {
        let program = PRIMITIVE_MODEL.replace("scalar_v1::truth", "scalar_v1::unknown");
        let error = compile_symbolica_program_to_plane_application_bytes(&program, 2, 7, 2, false)
            .unwrap_err();
        assert!(error.message().contains("unknown"), "{}", error.message());
    }

    fn real_code() -> SymjitPlaneCode {
        SymjitPlaneKernel::compile_code(
            &application_bytes(false, 3),
            Path::new("coordination.symjit"),
            SymjitPlaneLayout::real(2, 1),
        )
        .unwrap()
    }

    fn fake_key(tag: u8) -> PlaneCodeKey {
        let mut digest = [0xa5; 32];
        digest[0] = tag;
        (digest, SymjitPlaneLayout::real(2, 1))
    }

    fn attempts(key: PlaneCodeKey) -> usize {
        plane_code_slot(key).attempts.load(Ordering::Relaxed)
    }

    #[test]
    fn concurrent_loads_of_one_key_build_it_once() {
        let key = fake_key(1);
        let builds = AtomicUsize::new(0);
        let start = std::sync::Barrier::new(8);
        let codes: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        start.wait();
                        shared_plane_code(key, || {
                            builds.fetch_add(1, Ordering::Relaxed);
                            std::thread::sleep(std::time::Duration::from_millis(100));
                            Ok(real_code())
                        })
                        .unwrap()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(builds.load(Ordering::Relaxed), 1);
        assert_eq!(attempts(key), 1);
        assert!(codes.iter().all(|code| Arc::ptr_eq(code, &codes[0])));
        // Later loads share it too.
        let later = shared_plane_code(key, || panic!("no second build")).unwrap();
        assert!(Arc::ptr_eq(&later, &codes[0]));
    }

    #[test]
    fn different_keys_build_in_parallel() {
        let (to_second, from_first) = std::sync::mpsc::channel::<()>();
        let (to_first, from_second) = std::sync::mpsc::channel::<()>();
        let timeout = std::time::Duration::from_secs(10);
        std::thread::scope(|scope| {
            let first = scope.spawn(move || {
                shared_plane_code(fake_key(2), || {
                    to_second.send(()).unwrap();
                    from_second
                        .recv_timeout(timeout)
                        .expect("the other key's build ran meanwhile");
                    Ok(real_code())
                })
            });
            let second = scope.spawn(move || {
                shared_plane_code(fake_key(3), || {
                    to_first.send(()).unwrap();
                    from_first
                        .recv_timeout(timeout)
                        .expect("the other key's build ran meanwhile");
                    Ok(real_code())
                })
            });
            first.join().unwrap().unwrap();
            second.join().unwrap().unwrap();
        });
    }

    #[test]
    fn a_failed_build_reaches_every_waiter_and_a_later_load_retries() {
        let key = fake_key(4);
        let builds = AtomicUsize::new(0);
        let start = std::sync::Barrier::new(8);
        let outcomes: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        start.wait();
                        shared_plane_code(key, || {
                            builds.fetch_add(1, Ordering::Relaxed);
                            std::thread::sleep(std::time::Duration::from_millis(300));
                            Err(RusticolError::compatibility("the bytes do not load"))
                        })
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(builds.load(Ordering::Relaxed), 1);
        for outcome in &outcomes {
            let error = outcome.as_ref().expect_err("every waiter sees the failure");
            assert_eq!(error.kind(), RusticolErrorKind::Compatibility);
            assert_eq!(error.message(), "the bytes do not load");
        }
        // No stranded entry: the next load builds again, and succeeds.
        let code = shared_plane_code(key, || Ok(real_code())).unwrap();
        assert_eq!(attempts(key), 2);
        let again = shared_plane_code(key, || panic!("no third build")).unwrap();
        assert!(Arc::ptr_eq(&code, &again));
    }

    #[test]
    fn a_panicking_build_releases_its_waiters() {
        let key = fake_key(5);
        let (building, is_building) = std::sync::mpsc::channel::<()>();
        let (release, released) = std::sync::mpsc::channel::<()>();
        std::thread::scope(|scope| {
            let builder = scope.spawn(move || {
                shared_plane_code(key, || -> RusticolResult<SymjitPlaneCode> {
                    building.send(()).unwrap();
                    released.recv().unwrap();
                    panic!("builder failure");
                })
            });
            is_building.recv().unwrap();
            let waiter =
                scope.spawn(|| shared_plane_code(key, || panic!("the waiter never builds")));
            // The waiter is waiting for the build (or arrives after it).
            std::thread::sleep(std::time::Duration::from_millis(200));
            release.send(()).unwrap();
            assert!(
                builder.join().is_err(),
                "the builder's panic reaches its caller"
            );
            let error = waiter.join().unwrap().unwrap_err();
            assert_eq!(error.kind(), RusticolErrorKind::Internal);
            assert!(error.message().contains("panicked"), "{}", error.message());
        });
        assert!(shared_plane_code(key, || Ok(real_code())).is_ok());
        assert_eq!(attempts(key), 2);
    }

    #[test]
    fn concurrent_cold_loads_of_real_bytes_compile_once() {
        let bytes = application_bytes(false, 2);
        let layout = SymjitPlaneLayout::real(2, 1);
        let key: PlaneCodeKey = (Sha256::digest(&bytes).into(), layout);
        let start = std::sync::Barrier::new(8);
        let kernels: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        start.wait();
                        SymjitPlaneKernel::load_bytes(&bytes, "cold.symjit", layout).unwrap()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(attempts(key), 1);
        assert!(
            kernels
                .iter()
                .all(|kernel| Arc::ptr_eq(&kernel.code, &kernels[0].code))
        );
    }

    #[test]
    fn a_plane_application_that_asks_for_huge_pages_loads_on_ordinary_pages() {
        let bytes = crate::symjit_huge_pages::with_huge_pages(&application_bytes(false, 2));
        assert!(crate::symjit_huge_pages::asks_for_huge_pages(&bytes));
        let kernel =
            SymjitPlaneKernel::load_bytes(&bytes, "huge.symjit", SymjitPlaneLayout::real(2, 1))
                .unwrap();
        assert!(!kernel.applet.config.huge());
        let len = 5;
        let mut x = guarded_plane(len, |i| i as f64 + 0.5);
        let mut y = guarded_plane(len, |i| 2.0 * i as f64);
        let mut out = guarded_plane(len, |_| 0.0);
        let table = kernel
            .build_table(vec![&mut x[1..=len], &mut y[1..=len], &mut out[1..=len]])
            .unwrap();
        execute_forced_scalar(&kernel, &table, len);
        drop(table);
        for i in 0..len {
            let xi = i as f64 + 0.5;
            assert_eq!(out[i + 1], xi * xi + 2.0 * i as f64);
        }
    }

    #[test]
    fn kernels_on_reused_code_pages_run_their_own_code() {
        let (rounds, reused) = reused_code_pages_selftest(400).unwrap();
        assert_eq!(rounds, 400);
        assert!(reused > 0);
    }
}

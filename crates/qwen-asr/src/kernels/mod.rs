//! BLAS/vDSP bindings, thread pool, and SIMD kernel dispatch.

#[cfg(target_arch = "x86_64")]
pub mod avx;
pub mod generic;
#[cfg(target_arch = "aarch64")]
pub mod neon;

use std::cell::RefCell;
use std::ops::{Deref, DerefMut};
use std::thread;

// BLAS extern bindings
#[cfg(all(feature = "blas", target_vendor = "apple", not(qwen_openblas)))]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(
        order: i32,
        transa: i32,
        transb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

// vDSP/vForce bindings (macOS Accelerate)
#[cfg(all(feature = "vdsp", target_vendor = "apple"))]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn vDSP_dotpr(
        a: *const f32,
        a_stride: i32,
        b: *const f32,
        b_stride: i32,
        result: *mut f32,
        n: u64,
    );
    fn vDSP_vsmul(
        a: *const f32,
        a_stride: i32,
        scalar: *const f32,
        c: *mut f32,
        c_stride: i32,
        n: u64,
    );
    fn vDSP_vsma(
        a: *const f32,
        a_stride: i32,
        scalar: *const f32,
        b: *const f32,
        b_stride: i32,
        c: *mut f32,
        c_stride: i32,
        n: u64,
    );
    fn vvexpf(dst: *mut f32, src: *const f32, n: *const i32);
}

#[cfg(all(feature = "blas", any(not(target_vendor = "apple"), qwen_openblas)))]
extern "C" {
    fn cblas_sgemm(
        order: i32,
        transa: i32,
        transb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

#[cfg(feature = "blas")]
const CBLAS_ROW_MAJOR: i32 = 101;
#[cfg(feature = "blas")]
const CBLAS_NO_TRANS: i32 = 111;
#[cfg(feature = "blas")]
const CBLAS_TRANS: i32 = 112;

/// Accumulate `gram += h^T * h` where `h` is `[rows, cols]` row-major and `gram` is `[cols, cols]`.
pub fn accumulate_gram_f32(gram: &mut [f32], h: &[f32], rows: usize, cols: usize) {
    assert_eq!(gram.len(), cols * cols);
    assert_eq!(h.len(), rows * cols);
    if rows == 0 {
        return;
    }
    #[cfg(feature = "blas")]
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_TRANS,
            CBLAS_NO_TRANS,
            cols as i32,
            cols as i32,
            rows as i32,
            1.0,
            h.as_ptr(),
            cols as i32,
            h.as_ptr(),
            cols as i32,
            1.0,
            gram.as_mut_ptr(),
            cols as i32,
        );
    }
    #[cfg(not(feature = "blas"))]
    {
        for r in 0..rows {
            let row = &h[r * cols..(r + 1) * cols];
            for i in 0..cols {
                let a = row[i];
                let dst = &mut gram[i * cols..(i + 1) * cols];
                for j in 0..cols {
                    dst[j] += a * row[j];
                }
            }
        }
    }
}

// Verbose flag
static VERBOSE: AtomicI32 = AtomicI32::new(0);

// ========================================================================
// Profiling support
// ========================================================================

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

static PROFILE_ENABLED: AtomicBool = AtomicBool::new(false);

pub fn set_profile(enabled: bool) {
    PROFILE_ENABLED.store(enabled, Ordering::Relaxed);
}

#[derive(Debug, Clone)]
pub struct ProfileCounterSnapshot {
    pub name: &'static str,
    pub total_ms: f64,
    pub calls: u64,
    pub avg_ms: f64,
}

macro_rules! define_profile_counters {
    ($($name:ident),+) => {
        pub struct ProfileCounters {
            $(pub $name: (AtomicU64, AtomicU64),)+ // (total_ns, call_count)
        }

        impl ProfileCounters {
            pub const fn new() -> Self {
                ProfileCounters {
                    $($name: (AtomicU64::new(0), AtomicU64::new(0)),)+
                }
            }
        }

        impl Default for ProfileCounters {
            fn default() -> Self {
                Self::new()
            }
        }

        impl ProfileCounters {
            pub fn reset(&self) {
                $(
                    self.$name.0.store(0, Ordering::Relaxed);
                    self.$name.1.store(0, Ordering::Relaxed);
                )+
            }

            pub fn report(&self) {
                $(
                    let ns = self.$name.0.load(Ordering::Relaxed);
                    let calls = self.$name.1.load(Ordering::Relaxed);
                    if calls > 0 {
                        let ms = ns as f64 / 1_000_000.0;
                        let avg = ms / calls as f64;
                        eprintln!("[profile] {}: {:.1}ms ({} calls, {:.2}ms avg)",
                                  stringify!($name), ms, calls, avg);
                    }
                )+
            }

            pub fn snapshot(&self) -> Vec<ProfileCounterSnapshot> {
                let mut v = Vec::new();
                $(
                    let ns = self.$name.0.load(Ordering::Relaxed);
                    let calls = self.$name.1.load(Ordering::Relaxed);
                    let ms = ns as f64 / 1_000_000.0;
                    let avg = if calls > 0 { ms / calls as f64 } else { 0.0 };
                    v.push(ProfileCounterSnapshot {
                        name: stringify!($name),
                        total_ms: ms,
                        calls,
                        avg_ms: avg,
                    });
                )+
                v
            }
        }
    }
}

define_profile_counters!(
    rms_norm,
    layer_norm,
    gelu,
    swiglu,
    bf16_matvec,
    bf16_to_f32_conv,
    output_head,
    activation_pack,
    packed_matmul,
    attention_bidir,
    attention_causal,
    sgemm,
    conv2d_op,
    rope,
    add_inplace_op
);

pub static PROF: ProfileCounters = ProfileCounters::new();

pub struct ProfileGuard {
    start: Instant,
    counter: &'static (AtomicU64, AtomicU64),
}

impl ProfileGuard {
    #[inline]
    pub fn new(counter: &'static (AtomicU64, AtomicU64)) -> Option<Self> {
        if PROFILE_ENABLED.load(Ordering::Relaxed) {
            Some(ProfileGuard {
                start: Instant::now(),
                counter,
            })
        } else {
            None
        }
    }
}

impl Drop for ProfileGuard {
    #[inline]
    fn drop(&mut self) {
        let ns = self.start.elapsed().as_nanos() as u64;
        self.counter.0.fetch_add(ns, Ordering::Relaxed);
        self.counter.1.fetch_add(1, Ordering::Relaxed);
    }
}

// Convenience: unused ProfileTimer alias removed

pub fn profile_reset() {
    PROF.reset();
}
pub fn profile_report() {
    PROF.report();
}

pub fn profile_snapshot() -> Vec<ProfileCounterSnapshot> {
    PROF.snapshot()
}

pub fn set_verbose(v: i32) {
    VERBOSE.store(v, Ordering::Relaxed);
}

pub fn verbose() -> i32 {
    VERBOSE.load(Ordering::Relaxed)
}

// ========================================================================
// Thread Pool (persistent, mutex+condvar, matches C approach)
// ========================================================================

use std::sync::{Arc, Condvar, Mutex, OnceLock};

const MAX_THREADS: usize = 16;

struct ThreadPool {
    // Mutex+condvar only used as slow-path fallback when spin-wait misses
    state: Mutex<bool>, // shutdown flag only
    work_cv: Condvar,
    // All dispatch data is lock-free via atomics
    gen_atomic: AtomicU64,
    done_atomic: AtomicUsize,
    fn_ptr_atomic: AtomicUsize,
    fn_call_atomic: AtomicUsize,
    n_threads_atomic: AtomicUsize,
}

static THREAD_POOL: OnceLock<Arc<ThreadPool>> = OnceLock::new();

fn get_pool() -> &'static Arc<ThreadPool> {
    THREAD_POOL.get_or_init(|| {
        Arc::new(ThreadPool {
            state: Mutex::new(false),
            work_cv: Condvar::new(),
            gen_atomic: AtomicU64::new(0),
            done_atomic: AtomicUsize::new(0),
            fn_ptr_atomic: AtomicUsize::new(0),
            fn_call_atomic: AtomicUsize::new(0),
            n_threads_atomic: AtomicUsize::new(1),
        })
    })
}

fn pool_worker(pool: Arc<ThreadPool>, tid: usize, initial_generation: u64) {
    crate::affinity::ensure_current_thread_pinned();
    // Helpers added after an earlier dispatch must not execute its expired closure.
    let mut last_gen = initial_generation;
    loop {
        // Fast path: spin briefly on atomic generation counter
        let mut found = false;
        for _ in 0..512 {
            let gen = pool.gen_atomic.load(Ordering::Acquire);
            if gen != last_gen {
                last_gen = gen;
                found = true;
                break;
            }
            core::hint::spin_loop();
        }

        if !found {
            // Slow path: condvar wait (mutex only protects shutdown flag)
            let mut shutdown = match pool.state.lock() {
                Ok(s) => s,
                Err(p) => p.into_inner(),
            };
            while !*shutdown && pool.gen_atomic.load(Ordering::Relaxed) == last_gen {
                shutdown = match pool.work_cv.wait(shutdown) {
                    Ok(s) => s,
                    Err(p) => p.into_inner(),
                };
            }
            if *shutdown {
                return;
            }
            last_gen = pool.gen_atomic.load(Ordering::Acquire);
        }

        // Read dispatch data from atomics (ordered by gen_atomic Acquire)
        let fn_ptr = pool.fn_ptr_atomic.load(Ordering::Relaxed) as *const ();
        let fn_call: fn(*const (), usize, usize) =
            unsafe { core::mem::transmute(pool.fn_call_atomic.load(Ordering::Relaxed)) };
        let n_threads = pool.n_threads_atomic.load(Ordering::Relaxed);

        if tid < n_threads {
            fn_call(fn_ptr, tid, n_threads);
        }
        pool.done_atomic.fetch_add(1, Ordering::Release);
    }
}

static SPAWNED_THREADS: AtomicUsize = AtomicUsize::new(0);

fn ensure_workers(pool: &Arc<ThreadPool>, n_threads: usize) {
    let spawned = SPAWNED_THREADS.load(Ordering::Relaxed);
    if spawned >= n_threads - 1 {
        return;
    }
    let start = spawned + 1;
    let initial_generation = pool.gen_atomic.load(Ordering::Acquire);
    for tid in start..n_threads {
        let p = pool.clone();
        thread::Builder::new()
            .name(format!("qwen-worker-{}", tid))
            .spawn(move || pool_worker(p, tid, initial_generation))
            .expect("failed to spawn worker thread");
    }
    SPAWNED_THREADS.store(n_threads - 1, Ordering::Relaxed);
}

static THREAD_POOL_THREADS: AtomicUsize = AtomicUsize::new(1);

pub fn set_threads(n: usize) {
    crate::affinity::ensure_current_thread_pinned();
    let perf_cores = crate::affinity::get_performance_cores();
    let max_threads = if perf_cores.is_empty() {
        MAX_THREADS
    } else {
        perf_cores.len().min(MAX_THREADS)
    };
    let n = n.clamp(1, max_threads);
    THREAD_POOL_THREADS.store(n, Ordering::Relaxed);
    if n > 1 {
        let pool = get_pool();
        ensure_workers(pool, n);
    }
    if verbose() >= 2 {
        eprintln!("Thread pool: {} threads", n);
    }
}

pub fn get_num_threads() -> usize {
    THREAD_POOL_THREADS.load(Ordering::Relaxed)
}

pub fn get_num_cpus() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// Default worker count for inference. Apple Silicon performs best when the
/// hot matvec path stays on the four performance cores; callers can still
/// override this explicitly.
pub fn default_num_threads() -> usize {
    let cpus = get_num_cpus().min(MAX_THREADS);
    if cfg!(all(target_vendor = "apple", target_arch = "aarch64")) {
        cpus.min(4)
    } else if cfg!(any(target_os = "android", target_os = "linux")) {
        let perf_cores = crate::affinity::get_performance_cores();
        if !perf_cores.is_empty() {
            perf_cores.len().min(4)
        } else {
            cpus.min(4)
        }
    } else {
        cpus
    }
}

/// Run a closure in parallel using the persistent thread pool.
/// The closure takes (thread_id, n_threads).
fn parallel_for<F: Fn(usize, usize) + Send + Sync>(f: F) {
    crate::affinity::ensure_current_thread_pinned();
    let n_threads = get_num_threads();
    if n_threads <= 1 {
        f(0, 1);
        return;
    }

    let pool = get_pool();

    // Trampoline: cast *const () back to &F and call it
    fn trampoline<F: Fn(usize, usize) + Send + Sync>(ptr: *const (), tid: usize, nt: usize) {
        let f = unsafe { &*(ptr as *const F) };
        f(tid, nt);
    }

    // Publish dispatch data via atomics (Relaxed OK: gen_atomic Release provides ordering)
    pool.done_atomic.store(0, Ordering::Relaxed);
    pool.fn_ptr_atomic
        .store(&f as *const F as *const () as usize, Ordering::Relaxed);
    pool.fn_call_atomic
        .store(trampoline::<F> as *const () as usize, Ordering::Relaxed);
    pool.n_threads_atomic.store(n_threads, Ordering::Relaxed);
    // Release: ensures all stores above are visible to workers that Acquire gen_atomic
    pool.gen_atomic.fetch_add(1, Ordering::Release);

    // Wake workers that fell through to condvar wait
    // Lock scope is minimal: just notify, no data to write
    {
        let _guard = match pool.state.lock() {
            Ok(s) => s,
            Err(p) => p.into_inner(),
        };
        pool.work_cv.notify_all();
    }

    // Main thread does tid=0
    f(0, n_threads);

    // Wait for workers: spin on atomic done counter
    // Every spawned worker must acknowledge the dispatch, even when inactive.
    // Otherwise shrinking the pool can let an inactive worker count as an active
    // completion and leave the previous closure running after it has been dropped.
    let expected = SPAWNED_THREADS.load(Ordering::Relaxed);
    loop {
        if pool.done_atomic.load(Ordering::Acquire) >= expected {
            break;
        }
        core::hint::spin_loop();
    }
}

// ========================================================================
// Dispatch helpers - pick NEON/AVX/generic at compile time
// ========================================================================

#[inline]
pub fn bf16_to_f32(bf16: u16) -> f32 {
    f32::from_bits((bf16 as u32) << 16)
}

pub fn bf16_to_f32_buf(dst: &mut [f32], src: &[u16]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            neon::bf16_to_f32_buf(dst, src);
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        unsafe {
            avx::bf16_to_f32_buf(dst, src);
        }
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    for i in 0..src.len() {
        dst[i] = bf16_to_f32(src[i]);
    }
}

fn bf16_matvec_fused(
    y: &mut [f32],
    x: &[f32],
    w_bf16: *const u16,
    bias: Option<&[f32]>,
    in_dim: usize,
    out_dim: usize,
) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            neon::bf16_matvec_fused(y, x, w_bf16, bias, in_dim, out_dim);
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        unsafe {
            avx::bf16_matvec_fused(y, x, w_bf16, bias, in_dim, out_dim);
        }
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    generic::bf16_matvec_fused(y, x, w_bf16, bias, in_dim, out_dim);
}

fn argmax_bf16_range(
    x: &[f32],
    w_bf16: *const u16,
    in_dim: usize,
    start: usize,
    end: usize,
) -> (usize, f32) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::argmax_bf16_range(x, w_bf16, in_dim, start, end) }
    }

    #[cfg(target_arch = "x86_64")]
    {
        unsafe { avx::argmax_bf16_range(x, w_bf16, in_dim, start, end) }
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    generic::argmax_bf16_range(x, w_bf16, in_dim, start, end)
}

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32], n: usize) -> f32 {
    #[cfg(all(feature = "vdsp", target_vendor = "apple"))]
    {
        let mut result = 0.0f32;
        unsafe {
            vDSP_dotpr(a.as_ptr(), 1, b.as_ptr(), 1, &mut result, n as u64);
        }
        result
    }

    #[cfg(all(
        target_arch = "aarch64",
        not(all(feature = "vdsp", target_vendor = "apple"))
    ))]
    {
        unsafe { neon::dot_f32(a, b, n) }
    }

    #[cfg(all(
        target_arch = "x86_64",
        not(all(feature = "vdsp", target_vendor = "apple"))
    ))]
    {
        unsafe { avx::dot_f32(a, b, n) }
    }

    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(feature = "vdsp", target_vendor = "apple")
    )))]
    generic::dot_f32(a, b, n)
}

#[inline]
pub fn vec_scale_inplace(dst: &mut [f32], scale: f32, n: usize) {
    #[cfg(all(feature = "vdsp", target_vendor = "apple"))]
    {
        unsafe {
            vDSP_vsmul(dst.as_ptr(), 1, &scale, dst.as_mut_ptr(), 1, n as u64);
        }
    }

    #[cfg(all(
        target_arch = "aarch64",
        not(all(feature = "vdsp", target_vendor = "apple"))
    ))]
    {
        unsafe {
            neon::vec_scale_inplace(dst, scale, n);
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        not(all(feature = "vdsp", target_vendor = "apple"))
    ))]
    {
        unsafe {
            avx::vec_scale_inplace(dst, scale, n);
        }
    }

    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(feature = "vdsp", target_vendor = "apple")
    )))]
    generic::vec_scale_inplace(dst, scale, n);
}

#[inline]
pub fn vec_axpy_inplace(dst: &mut [f32], src: &[f32], alpha: f32, n: usize) {
    #[cfg(all(feature = "vdsp", target_vendor = "apple"))]
    {
        unsafe {
            vDSP_vsma(
                src.as_ptr(),
                1,
                &alpha,
                dst.as_ptr(),
                1,
                dst.as_mut_ptr(),
                1,
                n as u64,
            );
        }
    }

    #[cfg(all(
        target_arch = "aarch64",
        not(all(feature = "vdsp", target_vendor = "apple"))
    ))]
    {
        unsafe {
            neon::vec_axpy_inplace(dst, src, alpha, n);
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        not(all(feature = "vdsp", target_vendor = "apple"))
    ))]
    {
        unsafe {
            avx::vec_axpy_inplace(dst, src, alpha, n);
        }
    }

    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(feature = "vdsp", target_vendor = "apple")
    )))]
    generic::vec_axpy_inplace(dst, src, alpha, n);
}

#[inline]
pub fn vec_scale_add(dst: &mut [f32], src: &[f32], correction: f32, n: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            neon::vec_scale_add(dst, src, correction, n);
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        unsafe {
            avx::vec_scale_add(dst, src, correction, n);
        }
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    generic::vec_scale_add(dst, src, correction, n);
}

// ========================================================================
// Basic Operations
// ========================================================================

pub fn add_inplace(a: &mut [f32], b: &[f32], n: usize) {
    let _pg = ProfileGuard::new(&PROF.add_inplace_op);
    for i in 0..n {
        a[i] += b[i];
    }
}

// ========================================================================
// Matrix Operations
// ========================================================================

/// C = A @ B (no transpose): `A[M,K]`, `B[K,N]`, `C[M,N]`
pub fn matmul_nn(c: &mut [f32], a: &[f32], b: &[f32], m: usize, k: usize, n: usize) {
    #[cfg(feature = "blas")]
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            m as i32,
            n as i32,
            k as i32,
            1.0,
            a.as_ptr(),
            k as i32,
            b.as_ptr(),
            n as i32,
            0.0,
            c.as_mut_ptr(),
            n as i32,
        );
    }

    #[cfg(not(feature = "blas"))]
    {
        for mi in 0..m {
            for ni in 0..n {
                let mut sum = 0.0f32;
                for ki in 0..k {
                    sum += a[mi * k + ki] * b[ki * n + ni];
                }
                c[mi * n + ni] = sum;
            }
        }
    }
}

/// C = A @ B^T: `A[M,K]`, `B[N,K]`, `C[M,N]`
pub fn matmul_t(c: &mut [f32], a: &[f32], b: &[f32], m: usize, k: usize, n: usize) {
    #[cfg(feature = "blas")]
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            m as i32,
            n as i32,
            k as i32,
            1.0,
            a.as_ptr(),
            k as i32,
            b.as_ptr(),
            k as i32,
            0.0,
            c.as_mut_ptr(),
            n as i32,
        );
    }

    #[cfg(not(feature = "blas"))]
    {
        for mi in 0..m {
            for ni in 0..n {
                let mut sum = 0.0f32;
                for ki in 0..k {
                    sum += a[mi * k + ki] * b[ni * k + ki];
                }
                c[mi * n + ni] = sum;
            }
        }
    }
}

/// y = x @ W^T + b: `x[seq,in]`, `W[out,in]`, `b[out]`, `y[seq,out]`
pub fn linear(
    y: &mut [f32],
    x: &[f32],
    w: &[f32],
    b: Option<&[f32]>,
    seq_len: usize,
    in_dim: usize,
    out_dim: usize,
) {
    let _pg = ProfileGuard::new(&PROF.sgemm);
    #[cfg(feature = "blas")]
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            seq_len as i32,
            out_dim as i32,
            in_dim as i32,
            1.0,
            x.as_ptr(),
            in_dim as i32,
            w.as_ptr(),
            in_dim as i32,
            0.0,
            y.as_mut_ptr(),
            out_dim as i32,
        );
        if let Some(b) = b {
            for s in 0..seq_len {
                for o in 0..out_dim {
                    y[s * out_dim + o] += b[o];
                }
            }
        }
    }

    #[cfg(not(feature = "blas"))]
    {
        for s in 0..seq_len {
            let x_row = &x[s * in_dim..(s + 1) * in_dim];
            for o in 0..out_dim {
                let w_row = &w[o * in_dim..(o + 1) * in_dim];
                let mut sum = b.map_or(0.0, |b| b[o]);
                for i in 0..in_dim {
                    sum += x_row[i] * w_row[i];
                }
                y[s * out_dim + o] = sum;
            }
        }
    }
}

pub fn linear_nobias(
    y: &mut [f32],
    x: &[f32],
    w: &[f32],
    seq_len: usize,
    in_dim: usize,
    out_dim: usize,
) {
    linear(y, x, w, None, seq_len, in_dim, out_dim);
}

/// Write a contiguous range of output columns from `x @ W_tile.T` into a
/// row-major output whose full row stride is `out_dim`.
#[allow(clippy::too_many_arguments)]
pub fn linear_nobias_output_tile(
    y: &mut [f32],
    x: &[f32],
    w_tile: &[f32],
    seq_len: usize,
    in_dim: usize,
    out_dim: usize,
    out_start: usize,
    tile_out_dim: usize,
) {
    debug_assert!(out_start + tile_out_dim <= out_dim);
    debug_assert!(y.len() >= seq_len * out_dim);
    debug_assert!(x.len() >= seq_len * in_dim);
    debug_assert!(w_tile.len() >= tile_out_dim * in_dim);
    let _pg = ProfileGuard::new(&PROF.sgemm);

    #[cfg(feature = "blas")]
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            seq_len as i32,
            tile_out_dim as i32,
            in_dim as i32,
            1.0,
            x.as_ptr(),
            in_dim as i32,
            w_tile.as_ptr(),
            in_dim as i32,
            0.0,
            y.as_mut_ptr().add(out_start),
            out_dim as i32,
        );
    }

    #[cfg(not(feature = "blas"))]
    {
        for s in 0..seq_len {
            let x_row = &x[s * in_dim..(s + 1) * in_dim];
            for tile_o in 0..tile_out_dim {
                let w_row = &w_tile[tile_o * in_dim..(tile_o + 1) * in_dim];
                let mut sum = 0.0f32;
                for i in 0..in_dim {
                    sum += x_row[i] * w_row[i];
                }
                y[s * out_dim + out_start + tile_o] = sum;
            }
        }
    }
}

/// Accumulate a contiguous range of output columns from `x @ W_tile.T` into a
/// row-major output whose full row stride is `out_dim`.
#[allow(clippy::too_many_arguments)]
pub fn linear_accumulate_output_tile(
    y: &mut [f32],
    x: &[f32],
    w_tile: &[f32],
    seq_len: usize,
    in_dim: usize,
    out_dim: usize,
    out_start: usize,
    tile_out_dim: usize,
) {
    debug_assert!(out_start + tile_out_dim <= out_dim);
    debug_assert!(y.len() >= seq_len * out_dim);
    debug_assert!(x.len() >= seq_len * in_dim);
    debug_assert!(w_tile.len() >= tile_out_dim * in_dim);
    let _pg = ProfileGuard::new(&PROF.sgemm);

    #[cfg(feature = "blas")]
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            seq_len as i32,
            tile_out_dim as i32,
            in_dim as i32,
            1.0,
            x.as_ptr(),
            in_dim as i32,
            w_tile.as_ptr(),
            in_dim as i32,
            1.0,
            y.as_mut_ptr().add(out_start),
            out_dim as i32,
        );
    }

    #[cfg(not(feature = "blas"))]
    {
        for s in 0..seq_len {
            let x_row = &x[s * in_dim..(s + 1) * in_dim];
            for tile_o in 0..tile_out_dim {
                let w_row = &w_tile[tile_o * in_dim..(tile_o + 1) * in_dim];
                let mut sum = 0.0f32;
                for i in 0..in_dim {
                    sum += x_row[i] * w_row[i];
                }
                y[s * out_dim + out_start + tile_o] += sum;
            }
        }
    }
}

/// y += bias + x @ w.T  (accumulate into existing y, fusing residual add)
pub fn linear_accumulate(
    y: &mut [f32],
    x: &[f32],
    w: &[f32],
    b: Option<&[f32]>,
    seq_len: usize,
    in_dim: usize,
    out_dim: usize,
) {
    let _pg = ProfileGuard::new(&PROF.sgemm);
    #[cfg(feature = "blas")]
    unsafe {
        // Add bias to y first (y already has residual)
        if let Some(b) = b {
            for s in 0..seq_len {
                let row = &mut y[s * out_dim..(s + 1) * out_dim];
                for o in 0..out_dim {
                    row[o] += b[o];
                }
            }
        }
        // y = 1.0 * x @ w.T + 1.0 * y  (accumulate matmul into y)
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            seq_len as i32,
            out_dim as i32,
            in_dim as i32,
            1.0,
            x.as_ptr(),
            in_dim as i32,
            w.as_ptr(),
            in_dim as i32,
            1.0,
            y.as_mut_ptr(),
            out_dim as i32,
        );
    }

    #[cfg(not(feature = "blas"))]
    {
        for s in 0..seq_len {
            let x_row = &x[s * in_dim..(s + 1) * in_dim];
            for o in 0..out_dim {
                let w_row = &w[o * in_dim..(o + 1) * in_dim];
                let mut sum = b.map_or(0.0, |bb| bb[o]);
                for i in 0..in_dim {
                    sum += x_row[i] * w_row[i];
                }
                y[s * out_dim + o] += sum;
            }
        }
    }
}

fn bf16_to_f32_view(src: *const u16, n: usize) -> Vec<f32> {
    let mut buf = vec![0.0f32; n];
    let src_slice = unsafe { std::slice::from_raw_parts(src, n) };
    bf16_to_f32_buf(&mut buf, src_slice);
    buf
}

/// Threaded bf16 matvec
fn bf16_matvec_threaded(
    y: &mut [f32],
    x: &[f32],
    w_bf16: *const u16,
    bias: Option<&[f32]>,
    in_dim: usize,
    out_dim: usize,
) {
    let n_threads = get_num_threads();
    if n_threads <= 1 {
        bf16_matvec_fused(y, x, w_bf16, bias, in_dim, out_dim);
        return;
    }

    let y_ptr = y.as_mut_ptr();
    let x_ptr = x.as_ptr();
    let w_ptr = w_bf16;
    let bias_ptr = bias.map(|b| b.as_ptr());

    // SAFETY: Each thread writes to non-overlapping segments of y
    let y_send = y_ptr as usize;
    let x_send = x_ptr as usize;
    let w_send = w_ptr as usize;
    let bias_send = bias_ptr.map(|p| p as usize);

    parallel_for(|tid, nt| {
        let chunk = out_dim.div_ceil(nt);
        let start = tid * chunk;
        let end = (start + chunk).min(out_dim);
        if start >= end {
            return;
        }

        let y_local =
            unsafe { std::slice::from_raw_parts_mut((y_send as *mut f32).add(start), end - start) };
        let x_local = unsafe { std::slice::from_raw_parts(x_send as *const f32, in_dim) };
        let w_local = unsafe { (w_send as *const u16).add(start * in_dim) };
        let bias_local = bias_send.map(|p| unsafe {
            std::slice::from_raw_parts((p as *const f32).add(start), end - start)
        });

        bf16_matvec_fused(y_local, x_local, w_local, bias_local, in_dim, end - start);
    });
}

/// Like linear_nobias_bf16 for seq_len=1, but ADDS to the destination: `y[i] += W[i] @ x`.
/// Achieves fused residual add by passing y as its own "bias".
pub fn linear_nobias_bf16_addto(
    y: &mut [f32],
    x: &[f32],
    w_bf16: *const u16,
    in_dim: usize,
    out_dim: usize,
) {
    let _pg = ProfileGuard::new(&PROF.bf16_matvec);
    // SAFETY: bf16_matvec_fused reads bias[i] before writing y[i], so aliasing y as bias is safe.
    let bias = unsafe { std::slice::from_raw_parts(y.as_ptr(), out_dim) };
    bf16_matvec_threaded(y, x, w_bf16, Some(bias), in_dim, out_dim);
}

pub fn linear_nobias_bf16(
    y: &mut [f32],
    x: &[f32],
    w_bf16: *const u16,
    seq_len: usize,
    in_dim: usize,
    out_dim: usize,
) {
    let _pg = ProfileGuard::new(&PROF.bf16_matvec);
    if seq_len == 1 {
        bf16_matvec_threaded(y, x, w_bf16, None, in_dim, out_dim);
        return;
    }
    let w_f32 = bf16_to_f32_view(w_bf16, out_dim * in_dim);
    linear_nobias(y, x, &w_f32, seq_len, in_dim, out_dim);
}

/// Like linear_nobias_bf16 but reuses a caller-provided scratch buffer for bf16→f32 conversion.
/// # Safety
/// Caller must ensure w_bf16 points to at least out_dim * in_dim valid bf16 values.
pub unsafe fn linear_nobias_bf16_scratch(
    y: &mut [f32],
    x: &[f32],
    w_bf16: *const u16,
    seq_len: usize,
    in_dim: usize,
    out_dim: usize,
    scratch: &mut [f32],
) {
    let _pg = ProfileGuard::new(&PROF.bf16_matvec);
    if seq_len == 1 {
        bf16_matvec_threaded(y, x, w_bf16, None, in_dim, out_dim);
        return;
    }
    let n = out_dim * in_dim;
    let src = unsafe { std::slice::from_raw_parts(w_bf16, n) };
    bf16_to_f32_buf(&mut scratch[..n], src);
    linear_nobias(y, x, &scratch[..n], seq_len, in_dim, out_dim);
}

/// Like linear_bf16 but reuses caller-provided scratch for multi-token BF16->F32 conversion.
/// # Safety
/// Caller must ensure w_bf16 points to at least out_dim * in_dim valid bf16 values.
pub unsafe fn linear_bf16_scratch(
    y: &mut [f32],
    x: &[f32],
    w_bf16: *const u16,
    b: Option<&[f32]>,
    seq_len: usize,
    in_dim: usize,
    out_dim: usize,
    scratch: &mut [f32],
) {
    if seq_len == 1 {
        bf16_matvec_threaded(y, x, w_bf16, b, in_dim, out_dim);
        return;
    }
    let n = out_dim * in_dim;
    let src = unsafe { std::slice::from_raw_parts(w_bf16, n) };
    bf16_to_f32_buf(&mut scratch[..n], src);
    linear(y, x, &scratch[..n], b, seq_len, in_dim, out_dim);
}

/// Like linear_accumulate but reuses caller-provided scratch for BF16->F32 conversion.
/// # Safety
/// Caller must ensure w_bf16 points to at least out_dim * in_dim valid bf16 values.
pub unsafe fn linear_accumulate_bf16_scratch(
    y: &mut [f32],
    x: &[f32],
    w_bf16: *const u16,
    b: Option<&[f32]>,
    seq_len: usize,
    in_dim: usize,
    out_dim: usize,
    scratch: &mut [f32],
) {
    let n = out_dim * in_dim;
    let src = unsafe { std::slice::from_raw_parts(w_bf16, n) };
    bf16_to_f32_buf(&mut scratch[..n], src);
    linear_accumulate(y, x, &scratch[..n], b, seq_len, in_dim, out_dim);
}

pub fn linear_bf16(
    y: &mut [f32],
    x: &[f32],
    w_bf16: *const u16,
    b: Option<&[f32]>,
    seq_len: usize,
    in_dim: usize,
    out_dim: usize,
) {
    if seq_len == 1 {
        bf16_matvec_threaded(y, x, w_bf16, b, in_dim, out_dim);
        return;
    }
    let w_f32 = bf16_to_f32_view(w_bf16, out_dim * in_dim);
    linear(y, x, &w_f32, b, seq_len, in_dim, out_dim);
}

/// Fused gate_up matvec + SwiGLU for single-token decode.
/// Computes: `ffn_out[j] = silu(gate[j]) * up[j]` where gate/up come from interleaved gate_up_fused matvec.
/// Keeps gate_up output in L1 cache for the SwiGLU operation.
pub fn linear_nobias_bf16_swiglu(
    ffn_out: &mut [f32],
    x: &[f32],
    gate_up_bf16: *const u16,
    in_dim: usize,
    intermediate: usize,
) {
    let _pg = ProfileGuard::new(&PROF.bf16_matvec);
    let n_threads = get_num_threads();

    if n_threads <= 1 {
        // Single-threaded: compute gate_up, then SwiGLU inline
        let mut gate_buf = vec![0.0f32; 2 * intermediate];
        bf16_matvec_fused(
            &mut gate_buf,
            x,
            gate_up_bf16,
            None,
            in_dim,
            2 * intermediate,
        );
        for j in 0..intermediate {
            let g = gate_buf[2 * j];
            let u = gate_buf[2 * j + 1];
            ffn_out[j] = g / (1.0 + (-g).exp()) * u;
        }
        return;
    }

    let x_ptr = x.as_ptr() as usize;
    let w_ptr = gate_up_bf16 as usize;
    let ffn_ptr = ffn_out.as_mut_ptr() as usize;

    parallel_for(|tid, nt| {
        let chunk = intermediate.div_ceil(nt);
        let start = tid * chunk;
        let end = (start + chunk).min(intermediate);
        if start >= end {
            return;
        }
        let n_rows = end - start;

        let x_local = unsafe { std::slice::from_raw_parts(x_ptr as *const f32, in_dim) };
        let w_local = unsafe { (w_ptr as *const u16).add(2 * start * in_dim) };

        // Compute gate_up for this chunk (thread-local stack buffer)
        let mut gate_up_local = vec![0.0f32; 2 * n_rows];
        bf16_matvec_fused(
            &mut gate_up_local,
            x_local,
            w_local,
            None,
            in_dim,
            2 * n_rows,
        );

        // Apply SwiGLU inline while data is hot in L1
        let ffn_local =
            unsafe { std::slice::from_raw_parts_mut((ffn_ptr as *mut f32).add(start), n_rows) };
        for j in 0..n_rows {
            let g = gate_up_local[2 * j];
            let u = gate_up_local[2 * j + 1];
            ffn_local[j] = g / (1.0 + (-g).exp()) * u;
        }
    });
}

/// INT8 threaded matvec: y = W_int8 @ x + bias  (x is f32, quantized on the fly)
fn int8_matvec_threaded(
    y: &mut [f32],
    x: &[f32],
    w_int8: &[i8],
    w_scales: &[f32],
    bias: Option<&[f32]>,
    in_dim: usize,
    out_dim: usize,
) {
    let (x_int8, x_scale) = quantize_f32_to_int8_reused(x);
    let n_threads = get_num_threads();

    #[cfg(target_arch = "aarch64")]
    {
        if n_threads <= 1 {
            unsafe {
                neon::matvec_int8(
                    y,
                    x_int8.as_ptr(),
                    x_scale,
                    w_int8.as_ptr(),
                    w_scales,
                    bias,
                    in_dim,
                    out_dim,
                );
            }
            return;
        }

        let x_int8_ptr = x_int8.as_ptr() as usize;
        let w_int8_ptr = w_int8.as_ptr() as usize;
        let w_scales_ptr = w_scales.as_ptr() as usize;
        let y_ptr = y.as_mut_ptr() as usize;
        let bias_ptr = bias.map(|b| b.as_ptr() as usize);

        parallel_for(|tid, nt| {
            let chunk = out_dim.div_ceil(nt);
            let start = tid * chunk;
            let end = (start + chunk).min(out_dim);
            if start >= end {
                return;
            }

            let y_local = unsafe {
                std::slice::from_raw_parts_mut((y_ptr as *mut f32).add(start), end - start)
            };
            let w_local = unsafe { (w_int8_ptr as *const i8).add(start * in_dim) };
            let w_scales_local = unsafe {
                std::slice::from_raw_parts((w_scales_ptr as *const f32).add(start), end - start)
            };
            let bias_local = bias_ptr.map(|p| unsafe {
                std::slice::from_raw_parts((p as *const f32).add(start), end - start)
            });

            unsafe {
                neon::matvec_int8(
                    y_local,
                    x_int8_ptr as *const i8,
                    x_scale,
                    w_local,
                    w_scales_local,
                    bias_local,
                    in_dim,
                    end - start,
                );
            }
        });
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (
            y, x, w_int8, w_scales, bias, in_dim, out_dim, x_int8, x_scale, n_threads,
        );
        unimplemented!("INT8 matvec only on aarch64");
    }
}

#[cfg(feature = "kleidiai")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KleidiAiFormat {
    Int8I8mm,
    Int4Cx,
    Int4C32Bl32,
    Int4C32Bl64,
    Int4C32Bl128,
    Int4C32Bl64Nr4,
    Int4C32Bl128Nr4,
}

#[cfg(feature = "kleidiai")]
impl KleidiAiFormat {
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::Int8I8mm => "_kleidiai_i8mm_packed",
            Self::Int4Cx => "_kleidiai_q4cx_packed",
            Self::Int4C32Bl32 => "_kleidiai_q4c32_bl32_packed",
            Self::Int4C32Bl64 => "_kleidiai_q4c32_bl64_packed",
            Self::Int4C32Bl128 => "_kleidiai_q4c32_bl128_packed",
            Self::Int4C32Bl64Nr4 => "_kleidiai_q4c32_bl64_nr4_packed",
            Self::Int4C32Bl128Nr4 => "_kleidiai_q4c32_bl128_nr4_packed",
        }
    }

    pub const fn block_length(self) -> Option<usize> {
        match self {
            Self::Int8I8mm | Self::Int4Cx => None,
            Self::Int4C32Bl32 => Some(32),
            Self::Int4C32Bl64 | Self::Int4C32Bl64Nr4 => Some(64),
            Self::Int4C32Bl128 | Self::Int4C32Bl128Nr4 => Some(128),
        }
    }
}

#[cfg(feature = "kleidiai")]
pub fn kleidiai_packed_rhs_size_for(
    format: KleidiAiFormat,
    in_dim: usize,
    out_dim: usize,
) -> usize {
    match format {
        KleidiAiFormat::Int8I8mm => kleidiai_packed_rhs_size(in_dim, out_dim),
        KleidiAiFormat::Int4Cx => kleidiai_q4_cx_packed_rhs_size(in_dim, out_dim),
        KleidiAiFormat::Int4C32Bl32 => kleidiai_q4_c32_packed_rhs_size(in_dim, out_dim, 32),
        KleidiAiFormat::Int4C32Bl64 => kleidiai_q4_c32_packed_rhs_size(in_dim, out_dim, 64),
        KleidiAiFormat::Int4C32Bl128 => kleidiai_q4_c32_packed_rhs_size(in_dim, out_dim, 128),
        KleidiAiFormat::Int4C32Bl64Nr4 => kleidiai_q4_c32_nr4_packed_rhs_size(in_dim, out_dim, 64),
        KleidiAiFormat::Int4C32Bl128Nr4 => kleidiai_q4_c32_nr4_packed_rhs_size(in_dim, out_dim, 128),
    }
}

#[cfg(feature = "kleidiai")]
pub fn kleidiai_q4_cx_packed_rhs_size(in_dim: usize, out_dim: usize) -> usize {
    unsafe extern "C" {
        fn kai_get_nr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm() -> usize;
        fn kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm() -> usize;
        fn kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm() -> usize;
        fn kai_get_rhs_packed_size_rhs_pack_nxk_qsi4cxp_qs4cxs1s0(
            n: usize,
            k: usize,
            nr: usize,
            kr: usize,
            sr: usize,
        ) -> usize;
    }
    unsafe {
        let nr = kai_get_nr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm();
        let kr = kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm();
        let sr = kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm();
        kai_get_rhs_packed_size_rhs_pack_nxk_qsi4cxp_qs4cxs1s0(out_dim, in_dim, nr, kr, sr)
    }
}

#[cfg(feature = "kleidiai")]
pub fn kleidiai_q4_c32_packed_rhs_size(in_dim: usize, out_dim: usize, bl: usize) -> usize {
    const KAI_DT_BF16: i32 = 0x0213;
    unsafe extern "C" {
        fn kai_get_nr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm() -> usize;
        fn kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm() -> usize;
        fn kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm() -> usize;
        fn kai_get_rhs_packed_size_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0(
            n: usize,
            k: usize,
            nr: usize,
            kr: usize,
            sr: usize,
            bl: usize,
            scale_dt: i32,
        ) -> usize;
    }

    unsafe {
        let nr = kai_get_nr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm();
        let kr = kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm();
        let sr = kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm();
        kai_get_rhs_packed_size_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0(
            out_dim,
            in_dim,
            nr,
            kr,
            sr,
            bl,
            KAI_DT_BF16,
        )
    }
}

#[cfg(feature = "kleidiai")]
pub fn kleidiai_q4_c32_nr4_packed_rhs_size(in_dim: usize, out_dim: usize, bl: usize) -> usize {
    const KAI_DT_BF16: i32 = 0x0213;
    unsafe extern "C" {
        fn kai_get_nr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_16x4x32_neon_i8mm() -> usize;
        fn kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_16x4x32_neon_i8mm() -> usize;
        fn kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_16x4x32_neon_i8mm() -> usize;
        fn kai_get_rhs_packed_size_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0(
            n: usize,
            k: usize,
            nr: usize,
            kr: usize,
            sr: usize,
            bl: usize,
            scale_dt: i32,
        ) -> usize;
    }

    unsafe {
        let nr = kai_get_nr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_16x4x32_neon_i8mm();
        let kr = kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_16x4x32_neon_i8mm();
        let sr = kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_16x4x32_neon_i8mm();
        kai_get_rhs_packed_size_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0(
            out_dim,
            in_dim,
            nr,
            kr,
            sr,
            bl,
            KAI_DT_BF16,
        )
    }
}

#[cfg(feature = "kleidiai")]
#[allow(clippy::too_many_arguments)]
pub fn linear_nobias_kleidiai_packed(
    format: KleidiAiFormat,
    y: &mut [f32],
    x: &[f32],
    rhs_packed: &[i8],
    seq_len: usize,
    in_dim: usize,
    out_dim: usize,
) {
    linear_kleidiai_packed_shared(format, &mut [(y, rhs_packed, out_dim)], x, seq_len, in_dim);
}

#[cfg(feature = "kleidiai")]
pub fn linear_kleidiai_packed_shared(
    format: KleidiAiFormat,
    projections: &mut [(&mut [f32], &[i8], usize)],
    x: &[f32],
    seq_len: usize,
    in_dim: usize,
) {
    match format {
        KleidiAiFormat::Int8I8mm => linear_int8_kleidiai_shared(projections, x, seq_len, in_dim),
        KleidiAiFormat::Int4Cx => linear_int4_cx_kleidiai_impl(projections, x, seq_len, in_dim),
        KleidiAiFormat::Int4C32Bl32 => {
            linear_int4_c32_kleidiai_impl(projections, x, seq_len, in_dim, 32)
        }
        KleidiAiFormat::Int4C32Bl64 => {
            linear_int4_c32_kleidiai_impl(projections, x, seq_len, in_dim, 64)
        }
        KleidiAiFormat::Int4C32Bl128 => {
            linear_int4_c32_kleidiai_impl(projections, x, seq_len, in_dim, 128)
        }
        KleidiAiFormat::Int4C32Bl64Nr4 => {
            linear_int4_c32_nr4_kleidiai_impl(projections, x, seq_len, in_dim, 64)
        }
        KleidiAiFormat::Int4C32Bl128Nr4 => {
            linear_int4_c32_nr4_kleidiai_impl(projections, x, seq_len, in_dim, 128)
        }
    }
}

#[cfg(feature = "kleidiai")]
fn linear_int4_cx_kleidiai_impl(
    projections: &mut [(&mut [f32], &[i8], usize)],
    x: &[f32],
    seq_len: usize,
    in_dim: usize,
) {
    use std::ffi::c_void;

    unsafe extern "C" {
        fn kai_run_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod(
            m: usize,
            n: usize,
            k: usize,
            lhs_packed: *const c_void,
            rhs_packed: *const c_void,
            dst: *mut f32,
            dst_stride_row: usize,
            dst_stride_col: usize,
            scalar_min: f32,
            scalar_max: f32,
        );
        fn kai_get_mr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm() -> usize;
        fn kai_get_nr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm() -> usize;
        fn kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm() -> usize;
        fn kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm() -> usize;
        fn kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(
            m: usize,
            k: usize,
            mr: usize,
            kr: usize,
            sr: usize,
        ) -> usize;
        fn kai_run_lhs_quant_pack_qai8dxp_f32(
            m: usize,
            k: usize,
            mr: usize,
            kr: usize,
            sr: usize,
            m_idx_start: usize,
            lhs: *const f32,
            lhs_stride: usize,
            lhs_packed: *mut c_void,
        );
        fn kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm(
            n_idx: usize,
            k: usize,
        ) -> usize;
        fn kai_run_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm(
            m: usize,
            n: usize,
            k: usize,
            lhs_packed: *const c_void,
            rhs_packed: *const c_void,
            dst: *mut f32,
            dst_stride_row: usize,
            dst_stride_col: usize,
            scalar_min: f32,
            scalar_max: f32,
        );
    }

    debug_assert_eq!(x.len(), seq_len * in_dim);
    for (y, rhs, out_dim) in projections.iter() {
        assert_eq!(y.len(), seq_len * out_dim);
        assert_eq!(rhs.len(), kleidiai_q4_cx_packed_rhs_size(in_dim, *out_dim));
    }

    let use_matvec = seq_len == 1 && KLEIDIAI_MATVEC_ENABLED.load(Ordering::Relaxed);
    unsafe {
        let mr = if use_matvec {
            1
        } else {
            kai_get_mr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm()
        };
        let nr = kai_get_nr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm();
        let kr = kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm();
        let sr = kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm();
        let run = if use_matvec {
            kai_run_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod
        } else {
            kai_run_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm
        };
        let lhs_size =
            kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(seq_len, in_dim, mr, kr, sr);
        let mut lhs_packed = kleidiai_lhs_scratch(lhs_size);

        let pack_guard = ProfileGuard::new(&PROF.activation_pack);
        kai_run_lhs_quant_pack_qai8dxp_f32(
            seq_len,
            in_dim,
            mr,
            kr,
            sr,
            0,
            x.as_ptr(),
            in_dim * size_of::<f32>(),
            lhs_packed.as_mut_ptr().cast(),
        );
        drop(pack_guard);
        let _matmul_guard = ProfileGuard::new(&PROF.packed_matmul);
        let n_threads = get_num_threads();
        for (y, rhs_packed, out_dim) in projections.iter_mut() {
            let out_dim = *out_dim;
            let parallel_large = in_dim.saturating_mul(out_dim) >= 1_048_576;
            if n_threads > 1 && (seq_len >= 16 || parallel_large) {
                let y_ptr = y.as_mut_ptr() as usize;
                let rhs_ptr = rhs_packed.as_ptr() as usize;
                let lhs_ptr = lhs_packed.as_ptr() as usize;
                let total_blocks = out_dim.div_ceil(nr);

                parallel_for(|tid, nt| {
                    let blocks_per_thread = total_blocks.div_ceil(nt);
                    let start_block = tid * blocks_per_thread;
                    let end_block = (start_block + blocks_per_thread).min(total_blocks);
                    if start_block >= end_block {
                        return;
                    }
                    let n_start = start_block * nr;
                    let n_len = (end_block - start_block) * nr;
                    let n_actual = n_len.min(out_dim - n_start);

                    let rhs_offset =
                        kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm(
                            n_start, in_dim,
                        );
                    let local_rhs = (rhs_ptr as *const u8).add(rhs_offset);
                    let local_dst = (y_ptr as *mut f32).add(n_start);

                    run(
                        seq_len,
                        n_actual,
                        in_dim,
                        lhs_ptr as *const c_void,
                        local_rhs as *const c_void,
                        local_dst,
                        out_dim * size_of::<f32>(),
                        size_of::<f32>(),
                        f32::NEG_INFINITY,
                        f32::INFINITY,
                    );
                });
            } else {
                run(
                    seq_len,
                    out_dim,
                    in_dim,
                    lhs_packed.as_ptr().cast(),
                    rhs_packed.as_ptr().cast(),
                    y.as_mut_ptr(),
                    out_dim * size_of::<f32>(),
                    size_of::<f32>(),
                    f32::NEG_INFINITY,
                    f32::INFINITY,
                );
            }
        }
    }
}

#[cfg(feature = "kleidiai")]
fn linear_int4_c32_kleidiai_impl(
    projections: &mut [(&mut [f32], &[i8], usize)],
    x: &[f32],
    seq_len: usize,
    in_dim: usize,
    bl: usize,
) {
    use std::ffi::c_void;

    unsafe extern "C" {
        fn kai_run_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod(
            m: usize,
            n: usize,
            k: usize,
            bl: usize,
            lhs_packed: *const c_void,
            rhs_packed: *const c_void,
            dst: *mut f32,
            dst_stride_row: usize,
            dst_stride_col: usize,
            scalar_min: f32,
            scalar_max: f32,
        );
        fn kai_get_mr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm() -> usize;
        fn kai_get_nr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm() -> usize;
        fn kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm() -> usize;
        fn kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm() -> usize;
        fn kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(
            m: usize,
            k: usize,
            mr: usize,
            kr: usize,
            sr: usize,
        ) -> usize;
        fn kai_run_lhs_quant_pack_qai8dxp_f32(
            m: usize,
            k: usize,
            mr: usize,
            kr: usize,
            sr: usize,
            m_idx_start: usize,
            lhs: *const f32,
            lhs_stride: usize,
            lhs_packed: *mut c_void,
        );
        fn kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm(
            n_idx: usize,
            k: usize,
            bl: usize,
        ) -> usize;
        fn kai_run_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm(
            m: usize,
            n: usize,
            k: usize,
            bl: usize,
            lhs_packed: *const c_void,
            rhs_packed: *const c_void,
            dst: *mut f32,
            dst_stride_row: usize,
            dst_stride_col: usize,
            scalar_min: f32,
            scalar_max: f32,
        );
    }

    debug_assert_eq!(x.len(), seq_len * in_dim);
    for (y, rhs, out_dim) in projections.iter() {
        assert_eq!(y.len(), seq_len * out_dim);
        assert_eq!(rhs.len(), kleidiai_q4_c32_packed_rhs_size(in_dim, *out_dim, bl));
    }

    let use_matvec = seq_len == 1 && KLEIDIAI_MATVEC_ENABLED.load(Ordering::Relaxed);
    unsafe {
        let mr = if use_matvec {
            1
        } else {
            kai_get_mr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm()
        };
        let nr = kai_get_nr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm();
        let kr = kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm();
        let sr = kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm();
        let run = if use_matvec {
            kai_run_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod
        } else {
            kai_run_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm
        };
        let lhs_size =
            kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(seq_len, in_dim, mr, kr, sr);
        let mut lhs_packed = kleidiai_lhs_scratch(lhs_size);

        let pack_guard = ProfileGuard::new(&PROF.activation_pack);
        kai_run_lhs_quant_pack_qai8dxp_f32(
            seq_len,
            in_dim,
            mr,
            kr,
            sr,
            0,
            x.as_ptr(),
            in_dim * size_of::<f32>(),
            lhs_packed.as_mut_ptr().cast(),
        );
        drop(pack_guard);
        let _matmul_guard = ProfileGuard::new(&PROF.packed_matmul);
        let n_threads = get_num_threads();
        for (y, rhs_packed, out_dim) in projections.iter_mut() {
            let out_dim = *out_dim;
            let parallel_large = in_dim.saturating_mul(out_dim) >= 1_048_576;
            if n_threads > 1 && (seq_len >= 16 || parallel_large) {
                let y_ptr = y.as_mut_ptr() as usize;
                let rhs_ptr = rhs_packed.as_ptr() as usize;
                let lhs_ptr = lhs_packed.as_ptr() as usize;
                let total_blocks = out_dim.div_ceil(nr);

                parallel_for(|tid, nt| {
                    let blocks_per_thread = total_blocks.div_ceil(nt);
                    let start_block = tid * blocks_per_thread;
                    let end_block = (start_block + blocks_per_thread).min(total_blocks);
                    if start_block >= end_block {
                        return;
                    }
                    let n_start = start_block * nr;
                    let n_len = (end_block - start_block) * nr;
                    let n_actual = n_len.min(out_dim - n_start);

                    let rhs_offset =
                        kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm(
                            n_start, in_dim, bl,
                        );
                    let local_rhs = (rhs_ptr as *const u8).add(rhs_offset);
                    let local_dst = (y_ptr as *mut f32).add(n_start);

                    run(
                        seq_len,
                        n_actual,
                        in_dim,
                        bl,
                        lhs_ptr as *const c_void,
                        local_rhs as *const c_void,
                        local_dst,
                        out_dim * size_of::<f32>(),
                        size_of::<f32>(),
                        f32::NEG_INFINITY,
                        f32::INFINITY,
                    );
                });
            } else {
                run(
                    seq_len,
                    out_dim,
                    in_dim,
                    bl,
                    lhs_packed.as_ptr().cast(),
                    rhs_packed.as_ptr().cast(),
                    y.as_mut_ptr(),
                    out_dim * size_of::<f32>(),
                    size_of::<f32>(),
                    f32::NEG_INFINITY,
                    f32::INFINITY,
                );
            }
        }
    }
}

#[cfg(feature = "kleidiai")]
fn linear_int4_c32_nr4_kleidiai_impl(
    projections: &mut [(&mut [f32], &[i8], usize)],
    x: &[f32],
    seq_len: usize,
    in_dim: usize,
    bl: usize,
) {
    use std::ffi::c_void;

    unsafe extern "C" {
        fn kai_run_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod(
            m: usize,
            n: usize,
            k: usize,
            bl: usize,
            lhs_packed: *const c_void,
            rhs_packed: *const c_void,
            dst: *mut f32,
            dst_stride_row: usize,
            dst_stride_col: usize,
            scalar_min: f32,
            scalar_max: f32,
        );
        fn kai_get_mr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_16x4x32_neon_i8mm() -> usize;
        fn kai_get_nr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_16x4x32_neon_i8mm() -> usize;
        fn kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_16x4x32_neon_i8mm() -> usize;
        fn kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_16x4x32_neon_i8mm() -> usize;
        fn kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(
            m: usize,
            k: usize,
            mr: usize,
            kr: usize,
            sr: usize,
        ) -> usize;
        fn kai_run_lhs_quant_pack_qai8dxp_f32(
            m: usize,
            k: usize,
            mr: usize,
            kr: usize,
            sr: usize,
            m_idx_start: usize,
            lhs: *const f32,
            lhs_stride: usize,
            lhs_packed: *mut c_void,
        );
        fn kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_16x4x32_neon_i8mm(
            n_idx: usize,
            k: usize,
            bl: usize,
        ) -> usize;
        fn kai_run_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_16x4x32_neon_i8mm(
            m: usize,
            n: usize,
            k: usize,
            bl: usize,
            lhs_packed: *const c_void,
            rhs_packed: *const c_void,
            dst: *mut f32,
            dst_stride_row: usize,
            dst_stride_col: usize,
            scalar_min: f32,
            scalar_max: f32,
        );
    }

    debug_assert_eq!(x.len(), seq_len * in_dim);
    for (y, rhs, out_dim) in projections.iter() {
        assert_eq!(y.len(), seq_len * out_dim);
        assert_eq!(rhs.len(), kleidiai_q4_c32_nr4_packed_rhs_size(in_dim, *out_dim, bl));
    }

    let use_matvec = seq_len == 1 && KLEIDIAI_MATVEC_ENABLED.load(Ordering::Relaxed);
    unsafe {
        let mr = if use_matvec {
            1
        } else {
            kai_get_mr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_16x4x32_neon_i8mm()
        };
        let nr = kai_get_nr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_16x4x32_neon_i8mm();
        let kr = kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_16x4x32_neon_i8mm();
        let sr = kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_16x4x32_neon_i8mm();
        let run = if use_matvec {
            kai_run_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod
        } else {
            kai_run_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_16x4x32_neon_i8mm
        };
        let lhs_size =
            kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(seq_len, in_dim, mr, kr, sr);
        let mut lhs_packed = kleidiai_lhs_scratch(lhs_size);

        let pack_guard = ProfileGuard::new(&PROF.activation_pack);
        kai_run_lhs_quant_pack_qai8dxp_f32(
            seq_len,
            in_dim,
            mr,
            kr,
            sr,
            0,
            x.as_ptr(),
            in_dim * size_of::<f32>(),
            lhs_packed.as_mut_ptr().cast(),
        );
        drop(pack_guard);
        let _matmul_guard = ProfileGuard::new(&PROF.packed_matmul);
        let n_threads = get_num_threads();
        for (y, rhs_packed, out_dim) in projections.iter_mut() {
            let out_dim = *out_dim;
            let parallel_large = in_dim.saturating_mul(out_dim) >= 1_048_576;
            if n_threads > 1 && (seq_len >= 16 || parallel_large) {
                let y_ptr = y.as_mut_ptr() as usize;
                let rhs_ptr = rhs_packed.as_ptr() as usize;
                let lhs_ptr = lhs_packed.as_ptr() as usize;
                let total_blocks = out_dim.div_ceil(nr);

                parallel_for(|tid, nt| {
                    let blocks_per_thread = total_blocks.div_ceil(nt);
                    let start_block = tid * blocks_per_thread;
                    let end_block = (start_block + blocks_per_thread).min(total_blocks);
                    if start_block >= end_block {
                        return;
                    }
                    let n_start = start_block * nr;
                    let n_len = (end_block - start_block) * nr;
                    let n_actual = n_len.min(out_dim - n_start);

                    let rhs_offset =
                        kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_16x4x32_neon_i8mm(
                            n_start, in_dim, bl,
                        );
                    let local_rhs = (rhs_ptr as *const u8).add(rhs_offset);
                    let local_dst = (y_ptr as *mut f32).add(n_start);

                    run(
                        seq_len,
                        n_actual,
                        in_dim,
                        bl,
                        lhs_ptr as *const c_void,
                        local_rhs as *const c_void,
                        local_dst,
                        out_dim * size_of::<f32>(),
                        size_of::<f32>(),
                        f32::NEG_INFINITY,
                        f32::INFINITY,
                    );
                });
            } else {
                run(
                    seq_len,
                    out_dim,
                    in_dim,
                    bl,
                    lhs_packed.as_ptr().cast(),
                    rhs_packed.as_ptr().cast(),
                    y.as_mut_ptr(),
                    out_dim * size_of::<f32>(),
                    size_of::<f32>(),
                    f32::NEG_INFINITY,
                    f32::INFINITY,
                );
            }
        }
    }
}

#[cfg(feature = "kleidiai")]
pub fn kleidiai_packed_rhs_size(in_dim: usize, out_dim: usize) -> usize {
    unsafe extern "C" {
        fn kai_get_nr_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm() -> usize;
        fn kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm() -> usize;
        fn kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm() -> usize;
        fn kai_get_rhs_packed_size_rhs_pack_nxk_qsi8cxp_qsi8cx_neon(
            n: usize,
            k: usize,
            nr: usize,
            kr: usize,
            sr: usize,
        ) -> usize;
    }

    unsafe {
        let nr = kai_get_nr_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm();
        let kr = kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm();
        let sr = kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm();
        kai_get_rhs_packed_size_rhs_pack_nxk_qsi8cxp_qsi8cx_neon(out_dim, in_dim, nr, kr, sr)
    }
}

#[cfg(feature = "kleidiai")]
#[allow(clippy::too_many_arguments)]
pub fn linear_nobias_int8_kleidiai(
    y: &mut [f32],
    x: &[f32],
    rhs_packed: &[i8],
    seq_len: usize,
    in_dim: usize,
    out_dim: usize,
) {
    linear_int8_kleidiai_shared(&mut [(y, rhs_packed, out_dim)], x, seq_len, in_dim);
}

#[cfg(feature = "kleidiai")]
static KLEIDIAI_MATVEC_ENABLED: AtomicBool = AtomicBool::new(true);

#[cfg(feature = "kleidiai")]
pub(crate) fn set_kleidiai_matvec_enabled(enabled: bool) {
    KLEIDIAI_MATVEC_ENABLED.store(enabled, Ordering::Relaxed);
}

/// Quantize/pack one activation matrix and reuse it for independent projections.
#[cfg(feature = "kleidiai")]
pub fn linear_int8_kleidiai_shared(
    projections: &mut [(&mut [f32], &[i8], usize)],
    x: &[f32],
    seq_len: usize,
    in_dim: usize,
) {
    linear_int8_kleidiai_impl(
        projections,
        x,
        seq_len,
        in_dim,
        seq_len == 1 && KLEIDIAI_MATVEC_ENABLED.load(Ordering::Relaxed),
    );
}

#[cfg(feature = "kleidiai")]
fn linear_int8_kleidiai_impl(
    projections: &mut [(&mut [f32], &[i8], usize)],
    x: &[f32],
    seq_len: usize,
    in_dim: usize,
    use_matvec: bool,
) {
    use std::ffi::c_void;

    unsafe extern "C" {
        fn kai_run_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod(
            m: usize,
            n: usize,
            k: usize,
            lhs_packed: *const c_void,
            rhs_packed: *const c_void,
            dst: *mut f32,
            dst_stride_row: usize,
            dst_stride_col: usize,
            scalar_min: f32,
            scalar_max: f32,
        );
        fn kai_get_mr_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm() -> usize;
        fn kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm() -> usize;
        fn kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm() -> usize;
        fn kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(
            m: usize,
            k: usize,
            mr: usize,
            kr: usize,
            sr: usize,
        ) -> usize;
        fn kai_run_lhs_quant_pack_qai8dxp_f32(
            m: usize,
            k: usize,
            mr: usize,
            kr: usize,
            sr: usize,
            m_idx_start: usize,
            lhs: *const f32,
            lhs_stride: usize,
            lhs_packed: *mut c_void,
        );
        fn kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm(
            n_idx: usize,
            k: usize,
        ) -> usize;
        fn kai_run_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm(
            m: usize,
            n: usize,
            k: usize,
            lhs_packed: *const c_void,
            rhs_packed: *const c_void,
            dst: *mut f32,
            dst_stride_row: usize,
            dst_stride_col: usize,
            scalar_min: f32,
            scalar_max: f32,
        );
    }

    debug_assert_eq!(x.len(), seq_len * in_dim);
    for (y, rhs, out_dim) in projections.iter() {
        assert_eq!(y.len(), seq_len * out_dim);
        assert_eq!(rhs.len(), kleidiai_packed_rhs_size(in_dim, *out_dim));
    }

    unsafe {
        // The RHS layout (nr=4, kr=8, sr=1, K padded to 32) is shared.
        // Only the LHS needs mr=1 packing for single-token SDOT; packing it as
        // mr=4 and running the 16-row I8MM kernel wastes work on decode.
        let mr = if use_matvec {
            1
        } else {
            kai_get_mr_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm()
        };
        let run = if use_matvec {
            kai_run_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod
        } else {
            kai_run_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm
        };
        let kr = kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm();
        let sr = kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm();
        let lhs_size =
            kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(seq_len, in_dim, mr, kr, sr);
        let mut lhs_packed = kleidiai_lhs_scratch(lhs_size);

        let pack_guard = ProfileGuard::new(&PROF.activation_pack);
        kai_run_lhs_quant_pack_qai8dxp_f32(
            seq_len,
            in_dim,
            mr,
            kr,
            sr,
            0,
            x.as_ptr(),
            in_dim * size_of::<f32>(),
            lhs_packed.as_mut_ptr().cast(),
        );
        drop(pack_guard);
        let _matmul_guard = ProfileGuard::new(&PROF.packed_matmul);
        let n_threads = get_num_threads();
        for (y, rhs_packed, out_dim) in projections.iter_mut() {
            let out_dim = *out_dim;
            let parallel_large = in_dim.saturating_mul(out_dim) >= 1_048_576;
            if n_threads > 1 && (seq_len >= 16 || parallel_large) {
                let y_ptr = y.as_mut_ptr() as usize;
                let rhs_ptr = rhs_packed.as_ptr() as usize;
                let lhs_ptr = lhs_packed.as_ptr() as usize;
                let nr = 4;
                let total_blocks = out_dim.div_ceil(nr);

                parallel_for(|tid, nt| {
                    let blocks_per_thread = total_blocks.div_ceil(nt);
                    let start_block = tid * blocks_per_thread;
                    let end_block = (start_block + blocks_per_thread).min(total_blocks);
                    if start_block >= end_block {
                        return;
                    }
                    let n_start = start_block * nr;
                    let n_len = (end_block - start_block) * nr;
                    let n_actual = n_len.min(out_dim - n_start);

                    let rhs_offset = kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm(
                        n_start, in_dim,
                    );
                    let local_rhs = (rhs_ptr as *const u8).add(rhs_offset);
                    let local_dst = (y_ptr as *mut f32).add(n_start);

                    run(
                        seq_len,
                        n_actual,
                        in_dim,
                        lhs_ptr as *const c_void,
                        local_rhs as *const c_void,
                        local_dst,
                        out_dim * size_of::<f32>(),
                        size_of::<f32>(),
                        f32::NEG_INFINITY,
                        f32::INFINITY,
                    );
                });
            } else {
                run(
                    seq_len,
                    out_dim,
                    in_dim,
                    lhs_packed.as_ptr().cast(),
                    rhs_packed.as_ptr().cast(),
                    y.as_mut_ptr(),
                    out_dim * size_of::<f32>(),
                    size_of::<f32>(),
                    f32::NEG_INFINITY,
                    f32::INFINITY,
                );
            }
        }
    }
}

/// INT8 fused QKV matvec for single-token decode
#[allow(clippy::too_many_arguments)]
pub fn linear_nobias_int8_qkv(
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    x: &[f32],
    wq_int8: &[i8],
    wq_scales: &[f32],
    wk_int8: &[i8],
    wk_scales: &[f32],
    wv_int8: &[i8],
    wv_scales: &[f32],
    in_dim: usize,
    q_dim: usize,
    kv_dim: usize,
) {
    let _pg = ProfileGuard::new(&PROF.bf16_matvec);
    let (x_int8, x_scale) = quantize_f32_to_int8_reused(x);
    let n_threads = get_num_threads();

    #[cfg(target_arch = "aarch64")]
    {
        if n_threads <= 1 {
            unsafe {
                neon::matvec_int8(
                    q,
                    x_int8.as_ptr(),
                    x_scale,
                    wq_int8.as_ptr(),
                    wq_scales,
                    None,
                    in_dim,
                    q_dim,
                );
                neon::matvec_int8(
                    k,
                    x_int8.as_ptr(),
                    x_scale,
                    wk_int8.as_ptr(),
                    wk_scales,
                    None,
                    in_dim,
                    kv_dim,
                );
                neon::matvec_int8(
                    v,
                    x_int8.as_ptr(),
                    x_scale,
                    wv_int8.as_ptr(),
                    wv_scales,
                    None,
                    in_dim,
                    kv_dim,
                );
            }
            return;
        }

        let total_dim = q_dim + 2 * kv_dim;
        let q_ptr = q.as_mut_ptr() as usize;
        let k_ptr = k.as_mut_ptr() as usize;
        let v_ptr = v.as_mut_ptr() as usize;
        let x_int8_ptr = x_int8.as_ptr() as usize;
        let wq_ptr = wq_int8.as_ptr() as usize;
        let wk_ptr = wk_int8.as_ptr() as usize;
        let wv_ptr = wv_int8.as_ptr() as usize;
        let wq_scales_ptr = wq_scales.as_ptr() as usize;
        let wk_scales_ptr = wk_scales.as_ptr() as usize;
        let wv_scales_ptr = wv_scales.as_ptr() as usize;

        parallel_for(|tid, nt| {
            let chunk = total_dim.div_ceil(nt);
            let start = tid * chunk;
            let end = (start + chunk).min(total_dim);
            if start >= end {
                return;
            }

            let q_end = q_dim;
            let k_end = q_end + kv_dim;

            // Q range
            if start < q_end {
                let s = start;
                let e = end.min(q_end);
                if s < e {
                    let y_local = unsafe {
                        std::slice::from_raw_parts_mut((q_ptr as *mut f32).add(s), e - s)
                    };
                    let w_local = unsafe { (wq_ptr as *const i8).add(s * in_dim) };
                    let scales_local = unsafe {
                        std::slice::from_raw_parts((wq_scales_ptr as *const f32).add(s), e - s)
                    };
                    unsafe {
                        neon::matvec_int8(
                            y_local,
                            x_int8_ptr as *const i8,
                            x_scale,
                            w_local,
                            scales_local,
                            None,
                            in_dim,
                            e - s,
                        );
                    }
                }
            }
            // K range
            if start < k_end && end > q_end {
                let s = start.max(q_end) - q_end;
                let e = end.min(k_end) - q_end;
                if s < e {
                    let y_local = unsafe {
                        std::slice::from_raw_parts_mut((k_ptr as *mut f32).add(s), e - s)
                    };
                    let w_local = unsafe { (wk_ptr as *const i8).add(s * in_dim) };
                    let scales_local = unsafe {
                        std::slice::from_raw_parts((wk_scales_ptr as *const f32).add(s), e - s)
                    };
                    unsafe {
                        neon::matvec_int8(
                            y_local,
                            x_int8_ptr as *const i8,
                            x_scale,
                            w_local,
                            scales_local,
                            None,
                            in_dim,
                            e - s,
                        );
                    }
                }
            }
            // V range
            if end > k_end {
                let s = start.max(k_end) - k_end;
                let e = end.min(total_dim) - k_end;
                if s < e {
                    let y_local = unsafe {
                        std::slice::from_raw_parts_mut((v_ptr as *mut f32).add(s), e - s)
                    };
                    let w_local = unsafe { (wv_ptr as *const i8).add(s * in_dim) };
                    let scales_local = unsafe {
                        std::slice::from_raw_parts((wv_scales_ptr as *const f32).add(s), e - s)
                    };
                    unsafe {
                        neon::matvec_int8(
                            y_local,
                            x_int8_ptr as *const i8,
                            x_scale,
                            w_local,
                            scales_local,
                            None,
                            in_dim,
                            e - s,
                        );
                    }
                }
            }
        });
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (
            q, k, v, x, wq_int8, wq_scales, wk_int8, wk_scales, wv_int8, wv_scales, in_dim, q_dim,
            kv_dim, x_int8, x_scale, n_threads,
        );
        unimplemented!("INT8 QKV only on aarch64");
    }
}

/// INT8 fused gate_up + SwiGLU
pub fn linear_nobias_int8_swiglu(
    ffn_out: &mut [f32],
    gate_buf: &mut [f32],
    x: &[f32],
    w_int8: &[i8],
    w_scales: &[f32],
    in_dim: usize,
    intermediate: usize,
) {
    let _pg = ProfileGuard::new(&PROF.bf16_matvec);
    let (x_int8, x_scale) = quantize_f32_to_int8_reused(x);
    let n_threads = get_num_threads();

    #[cfg(target_arch = "aarch64")]
    {
        let x_int8_ptr = x_int8.as_ptr() as usize;
        let w_int8_ptr = w_int8.as_ptr() as usize;
        let w_scales_ptr = w_scales.as_ptr() as usize;
        let ffn_ptr = ffn_out.as_mut_ptr() as usize;
        let gate_buf_ptr = gate_buf.as_mut_ptr() as usize;

        if n_threads <= 1 {
            let gate_buf_slice = &mut gate_buf[..2 * intermediate];
            unsafe {
                neon::matvec_int8(
                    gate_buf_slice,
                    x_int8.as_ptr(),
                    x_scale,
                    w_int8.as_ptr(),
                    w_scales,
                    None,
                    in_dim,
                    2 * intermediate,
                );
            }
            for j in 0..intermediate {
                let g = gate_buf_slice[2 * j];
                let u = gate_buf_slice[2 * j + 1];
                ffn_out[j] = g / (1.0 + (-g).exp()) * u;
            }
            return;
        }

        parallel_for(|tid, nt| {
            let chunk = intermediate.div_ceil(nt);
            let start = tid * chunk;
            let end = (start + chunk).min(intermediate);
            if start >= end {
                return;
            }
            let n_rows = end - start;

            let w_local = unsafe { (w_int8_ptr as *const i8).add(2 * start * in_dim) };
            let w_scales_local = unsafe {
                std::slice::from_raw_parts((w_scales_ptr as *const f32).add(2 * start), 2 * n_rows)
            };

            let gate_up_local = unsafe {
                std::slice::from_raw_parts_mut(
                    (gate_buf_ptr as *mut f32).add(2 * start),
                    2 * n_rows,
                )
            };
            unsafe {
                neon::matvec_int8(
                    gate_up_local,
                    x_int8_ptr as *const i8,
                    x_scale,
                    w_local,
                    w_scales_local,
                    None,
                    in_dim,
                    2 * n_rows,
                );
            }

            let ffn_local =
                unsafe { std::slice::from_raw_parts_mut((ffn_ptr as *mut f32).add(start), n_rows) };
            for j in 0..n_rows {
                let g = gate_up_local[2 * j];
                let u = gate_up_local[2 * j + 1];
                ffn_local[j] = g / (1.0 + (-g).exp()) * u;
            }
        });
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (
            ffn_out,
            x,
            w_int8,
            w_scales,
            in_dim,
            intermediate,
            x_int8,
            x_scale,
            n_threads,
        );
        unimplemented!("INT8 swiglu only on aarch64");
    }
}

/// INT8 matvec with fused residual add: y += W_int8 @ x  (y acts as bias)
pub fn linear_nobias_int8_addto(
    y: &mut [f32],
    x: &[f32],
    w_int8: &[i8],
    w_scales: &[f32],
    in_dim: usize,
    out_dim: usize,
) {
    let _pg = ProfileGuard::new(&PROF.bf16_matvec);
    let bias = unsafe { std::slice::from_raw_parts(y.as_ptr(), out_dim) };
    int8_matvec_threaded(y, x, w_int8, w_scales, Some(bias), in_dim, out_dim);
}

// ========================================================================
// 2D Convolution (im2col + BLAS sgemm)
// ========================================================================

#[allow(clippy::too_many_arguments)]
fn im2col(
    input: &[f32],
    cols: &mut [f32],
    c_in: usize,
    h_in: usize,
    w_in: usize,
    kh: usize,
    kw: usize,
    stride: usize,
    padding: usize,
    h_out: usize,
    w_out: usize,
) {
    let col_len = h_out * w_out;
    for ic in 0..c_in {
        for ki in 0..kh {
            for kj in 0..kw {
                let col_row = (ic * kh + ki) * kw + kj;
                for oh in 0..h_out {
                    let ih = oh * stride + ki;
                    let ih = ih as isize - padding as isize;
                    for ow in 0..w_out {
                        let iw = ow * stride + kj;
                        let iw = iw as isize - padding as isize;
                        let val =
                            if ih >= 0 && (ih as usize) < h_in && iw >= 0 && (iw as usize) < w_in {
                                input[ic * h_in * w_in + ih as usize * w_in + iw as usize]
                            } else {
                                0.0
                            };
                        cols[col_row * col_len + oh * w_out + ow] = val;
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn conv2d_with_cols(
    out: &mut [f32],
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    cols: &mut Vec<f32>,
    c_in: usize,
    c_out: usize,
    h_in: usize,
    w_in: usize,
    kh: usize,
    kw: usize,
    stride: usize,
    padding: usize,
) {
    let h_out = (h_in + 2 * padding - kh) / stride + 1;
    let w_out = (w_in + 2 * padding - kw) / stride + 1;
    let patch_size = c_in * kh * kw;
    let spatial_out = h_out * w_out;
    cols.resize(patch_size * spatial_out, 0.0);
    conv2d_impl(
        out, input, weight, bias, cols, c_in, c_out, h_in, w_in, kh, kw, stride, padding,
    );
}

#[allow(clippy::too_many_arguments)]
fn conv2d_impl(
    out: &mut [f32],
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    cols: &mut [f32],
    c_in: usize,
    c_out: usize,
    h_in: usize,
    w_in: usize,
    kh: usize,
    kw: usize,
    stride: usize,
    padding: usize,
) {
    let _pg = ProfileGuard::new(&PROF.conv2d_op);
    let h_out = (h_in + 2 * padding - kh) / stride + 1;
    let w_out = (w_in + 2 * padding - kw) / stride + 1;
    let patch_size = c_in * kh * kw;
    let spatial_out = h_out * w_out;
    let cols = &mut cols[..patch_size * spatial_out];

    // Thread im2col across col_rows (each row is independent)
    let n_threads = get_num_threads();
    if n_threads > 1 && patch_size >= 16 {
        let input_ptr = input.as_ptr() as usize;
        let cols_ptr = cols.as_mut_ptr() as usize;
        parallel_for(|tid, nt| {
            let chunk = patch_size.div_ceil(nt);
            let start = tid * chunk;
            let end = (start + chunk).min(patch_size);
            if start >= end {
                return;
            }
            for col_row in start..end {
                let ic = col_row / (kh * kw);
                let rem = col_row % (kh * kw);
                let ki = rem / kw;
                let kj = rem % kw;
                for oh in 0..h_out {
                    let ih = (oh * stride + ki) as isize - padding as isize;
                    for ow in 0..w_out {
                        let iw = (ow * stride + kj) as isize - padding as isize;
                        let val =
                            if ih >= 0 && (ih as usize) < h_in && iw >= 0 && (iw as usize) < w_in {
                                unsafe {
                                    *(input_ptr as *const f32)
                                        .add(ic * h_in * w_in + ih as usize * w_in + iw as usize)
                                }
                            } else {
                                0.0
                            };
                        unsafe {
                            *(cols_ptr as *mut f32).add(col_row * spatial_out + oh * w_out + ow) =
                                val;
                        }
                    }
                }
            }
        });
    } else {
        im2col(
            input, cols, c_in, h_in, w_in, kh, kw, stride, padding, h_out, w_out,
        );
    }

    // GEMM: weight[c_out, patch_size] @ cols[patch_size, spatial_out] = out[c_out, spatial_out]
    #[cfg(feature = "blas")]
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            c_out as i32,
            spatial_out as i32,
            patch_size as i32,
            1.0,
            weight.as_ptr(),
            patch_size as i32,
            cols.as_ptr(),
            spatial_out as i32,
            0.0,
            out.as_mut_ptr(),
            spatial_out as i32,
        );
    }

    #[cfg(not(feature = "blas"))]
    {
        for oc in 0..c_out {
            for s in 0..spatial_out {
                let mut sum = 0.0f32;
                for p in 0..patch_size {
                    sum += weight[oc * patch_size + p] * cols[p * spatial_out + s];
                }
                out[oc * spatial_out + s] = sum;
            }
        }
    }

    if let Some(bias) = bias {
        for oc in 0..c_out {
            let b = bias[oc];
            for s in 0..spatial_out {
                out[oc * spatial_out + s] += b;
            }
        }
    }
}

// ========================================================================
// Normalization
// ========================================================================

pub fn layer_norm(
    out: &mut [f32],
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    seq_len: usize,
    hidden: usize,
    eps: f32,
) {
    let _pg = ProfileGuard::new(&PROF.layer_norm);
    for s in 0..seq_len {
        let x_row = &x[s * hidden..(s + 1) * hidden];
        let out_row = &mut out[s * hidden..(s + 1) * hidden];

        #[cfg(target_arch = "aarch64")]
        {
            unsafe {
                neon::layer_norm_row(out_row, x_row, weight, bias, hidden, eps);
            }
            continue;
        }

        #[cfg(target_arch = "x86_64")]
        {
            unsafe {
                avx::layer_norm_row(out_row, x_row, weight, bias, hidden, eps);
            }
            continue;
        }

        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            let mean: f32 = x_row.iter().sum::<f32>() / hidden as f32;

            let var: f32 = x_row
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f32>()
                / hidden as f32;

            let inv_std = 1.0 / (var + eps).sqrt();

            for i in 0..hidden {
                out_row[i] = (x_row[i] - mean) * inv_std * weight[i] + bias[i];
            }
        }
    }
}

pub fn rms_norm(
    out: &mut [f32],
    x: &[f32],
    weight: &[f32],
    seq_len: usize,
    hidden: usize,
    eps: f32,
) {
    let _pg = ProfileGuard::new(&PROF.rms_norm);
    for s in 0..seq_len {
        let x_row = &x[s * hidden..(s + 1) * hidden];
        let out_row = &mut out[s * hidden..(s + 1) * hidden];

        #[cfg(target_arch = "aarch64")]
        {
            unsafe {
                neon::rms_norm_row(out_row, x_row, weight, hidden, eps);
            }
            continue;
        }

        #[cfg(target_arch = "x86_64")]
        {
            unsafe {
                avx::rms_norm_row(out_row, x_row, weight, hidden, eps);
            }
            continue;
        }

        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            let sum_sq: f32 = x_row.iter().map(|&v| v * v).sum();
            let rms_inv = 1.0 / (sum_sq / hidden as f32 + eps).sqrt();
            for i in 0..hidden {
                out_row[i] = x_row[i] * rms_inv * weight[i];
            }
        }
    }
}

pub fn rms_norm_per_head(
    x: &mut [f32],
    weight: &[f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    eps: f32,
) {
    let hidden = n_heads * head_dim;
    for s in 0..seq_len {
        for h in 0..n_heads {
            let off = s * hidden + h * head_dim;

            #[cfg(target_arch = "aarch64")]
            {
                let vec = &mut x[off..off + head_dim];
                unsafe {
                    neon::rms_norm_inplace(vec, weight, head_dim, eps);
                }
                continue;
            }

            #[cfg(not(target_arch = "aarch64"))]
            {
                let vec = &mut x[off..off + head_dim];
                let sum_sq: f32 = vec.iter().map(|&v| v * v).sum();
                let rms_inv = 1.0 / (sum_sq / head_dim as f32 + eps).sqrt();
                for d in 0..head_dim {
                    vec[d] = vec[d] * rms_inv * weight[d];
                }
            }
        }
    }
}

// ========================================================================
// Activation Functions
// ========================================================================

pub fn silu(x: &mut [f32], n: usize) {
    for val in x.iter_mut().take(n) {
        *val = *val / (1.0 + (-*val).exp());
    }
}

pub fn gelu(x: &mut [f32], n: usize) {
    let _pg = ProfileGuard::new(&PROF.gelu);
    let n_threads = get_num_threads();
    // Thread GELU for large buffers (encoder FFN: ~320K floats)
    if n_threads > 1 && n > 4096 {
        let x_ptr = x.as_mut_ptr() as usize;
        parallel_for(|tid, nt| {
            let chunk = n.div_ceil(nt);
            let start = tid * chunk;
            let end = (start + chunk).min(n);
            if start >= end {
                return;
            }
            let x_local = unsafe {
                std::slice::from_raw_parts_mut((x_ptr as *mut f32).add(start), end - start)
            };
            #[cfg(target_arch = "aarch64")]
            unsafe {
                neon::gelu_inplace(x_local, end - start);
            }
            #[cfg(target_arch = "x86_64")]
            unsafe {
                avx::gelu_inplace(x_local, end - start);
            }
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            for i in 0..(end - start) {
                let val = x_local[i];
                let x3 = val * val * val;
                let inner = 0.7978845608028654f32 * (val + 0.044715 * x3);
                x_local[i] = 0.5 * val * (1.0 + inner.tanh());
            }
        });
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            neon::gelu_inplace(x, n);
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        unsafe {
            avx::gelu_inplace(x, n);
        }
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    for i in 0..n {
        let val = x[i];
        let x3 = val * val * val;
        let inner = 0.7978845608028654f32 * (val + 0.044715 * x3);
        x[i] = 0.5 * val * (1.0 + inner.tanh());
    }
}

pub fn swiglu_multiply(out: &mut [f32], gate_up: &[f32], seq_len: usize, intermediate: usize) {
    let _pg = ProfileGuard::new(&PROF.swiglu);
    let total = seq_len * intermediate;
    let n_threads = get_num_threads();

    // Thread SwiGLU for large prefill buffers
    if n_threads > 1 && total > 4096 {
        let out_ptr = out.as_mut_ptr() as usize;
        let gu_ptr = gate_up.as_ptr() as usize;
        parallel_for(|tid, nt| {
            let chunk = seq_len.div_ceil(nt);
            let start = tid * chunk;
            let end = (start + chunk).min(seq_len);
            if start >= end {
                return;
            }
            for s in start..end {
                let gu = unsafe {
                    std::slice::from_raw_parts(
                        (gu_ptr as *const f32).add(s * 2 * intermediate),
                        2 * intermediate,
                    )
                };
                let o = unsafe {
                    std::slice::from_raw_parts_mut(
                        (out_ptr as *mut f32).add(s * intermediate),
                        intermediate,
                    )
                };
                #[cfg(target_arch = "aarch64")]
                {
                    unsafe {
                        neon::swiglu_interleaved(o, gu, intermediate);
                    }
                    continue;
                }
                #[cfg(target_arch = "x86_64")]
                {
                    unsafe {
                        avx::swiglu_interleaved(o, gu, intermediate);
                    }
                    continue;
                }
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                for j in 0..intermediate {
                    let g = gu[2 * j];
                    let u = gu[2 * j + 1];
                    o[j] = g / (1.0 + (-g).exp()) * u;
                }
            }
        });
        return;
    }

    for s in 0..seq_len {
        let gu = &gate_up[s * 2 * intermediate..s * 2 * intermediate + 2 * intermediate];
        let o = &mut out[s * intermediate..(s + 1) * intermediate];

        #[cfg(target_arch = "aarch64")]
        {
            unsafe {
                neon::swiglu_interleaved(o, gu, intermediate);
            }
            continue;
        }

        #[cfg(target_arch = "x86_64")]
        {
            unsafe {
                avx::swiglu_interleaved(o, gu, intermediate);
            }
            continue;
        }

        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        for j in 0..intermediate {
            let g = gu[2 * j];
            let u = gu[2 * j + 1];
            let g_silu = g / (1.0 + (-g).exp());
            o[j] = g_silu * u;
        }
    }
}

pub fn softmax(x: &mut [f32], rows: usize, cols: usize) {
    for r in 0..rows {
        let row = &mut x[r * cols..(r + 1) * cols];
        let max_val = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        for val in row.iter_mut().take(cols) {
            *val -= max_val;
        }

        #[cfg(all(feature = "vdsp", target_vendor = "apple"))]
        {
            let n = cols as i32;
            unsafe {
                vvexpf(row.as_mut_ptr(), row.as_ptr(), &n);
            }
        }
        #[cfg(not(all(feature = "vdsp", target_vendor = "apple")))]
        {
            #[cfg(target_arch = "aarch64")]
            {
                unsafe {
                    neon::exp_inplace(row);
                }
            }

            #[cfg(target_arch = "x86_64")]
            {
                unsafe {
                    avx::exp_inplace(row);
                }
            }

            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            for c in 0..cols {
                row[c] = row[c].exp();
            }
        }

        let mut sum = 0.0f32;
        for val in row.iter().take(cols) {
            sum += val;
        }
        let inv_sum = 1.0 / sum;
        for val in row.iter_mut().take(cols) {
            *val *= inv_sum;
        }
    }
}

// ========================================================================
// Attention Operations
// ========================================================================

#[allow(clippy::too_many_arguments)]
fn bidirectional_attention_heads(
    out: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n_heads: usize,
    head_dim: usize,
    scale: f32,
    window_starts: &[i32],
    n_windows: usize,
    head_start: usize,
    head_end: usize,
) {
    let hidden = n_heads * head_dim;

    for h in head_start..head_end {
        for w in 0..n_windows {
            let ws = window_starts[w] as usize;
            let we = window_starts[w + 1] as usize;

            for i in ws..we {
                let q_off = i * hidden + h * head_dim;
                let q_row = &q[q_off..q_off + head_dim];
                let o_row =
                    &mut out[i * hidden + h * head_dim..i * hidden + h * head_dim + head_dim];

                let mut max_score = -1e30f32;
                let mut sum_exp = 0.0f32;
                for val in o_row.iter_mut().take(head_dim) {
                    *val = 0.0;
                }

                for j in ws..we {
                    let k_off = j * hidden + h * head_dim;
                    let v_off = j * hidden + h * head_dim;
                    let k_row = &k[k_off..k_off + head_dim];
                    let v_row = &v[v_off..v_off + head_dim];

                    let score = dot_f32(q_row, k_row, head_dim) * scale;

                    if score > max_score {
                        let correction = (max_score - score).exp();
                        sum_exp = sum_exp * correction + 1.0;
                        vec_scale_add(o_row, v_row, correction, head_dim);
                        max_score = score;
                    } else {
                        let wt = (score - max_score).exp();
                        sum_exp += wt;
                        vec_axpy_inplace(o_row, v_row, wt, head_dim);
                    }
                }

                if sum_exp > 0.0 {
                    let inv_sum = 1.0 / sum_exp;
                    vec_scale_inplace(o_row, inv_sum, head_dim);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn bidirectional_attention(
    out: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    n_heads: usize,
    head_dim: usize,
    scale: f32,
    window_starts: &[i32],
    n_windows: usize,
) {
    let _pg = ProfileGuard::new(&PROF.attention_bidir);
    let n_threads = get_num_threads();
    let hidden = n_heads * head_dim;

    if n_threads > 1 && n_heads >= 2 {
        let out_ptr = out.as_mut_ptr() as usize;
        let q_ptr = q.as_ptr() as usize;
        let k_ptr = k.as_ptr() as usize;
        let v_ptr = v.as_ptr() as usize;
        let ws_ptr = window_starts.as_ptr() as usize;

        parallel_for(|tid, nt| {
            let chunk = n_heads.div_ceil(nt);
            let h0 = tid * chunk;
            let h1 = (h0 + chunk).min(n_heads);
            if h0 >= h1 {
                return;
            }

            let out_local =
                unsafe { std::slice::from_raw_parts_mut(out_ptr as *mut f32, seq * hidden) };
            let q_local = unsafe { std::slice::from_raw_parts(q_ptr as *const f32, seq * hidden) };
            let k_local = unsafe { std::slice::from_raw_parts(k_ptr as *const f32, seq * hidden) };
            let v_local = unsafe { std::slice::from_raw_parts(v_ptr as *const f32, seq * hidden) };
            let ws_local =
                unsafe { std::slice::from_raw_parts(ws_ptr as *const i32, n_windows + 1) };

            bidirectional_attention_heads(
                out_local, q_local, k_local, v_local, n_heads, head_dim, scale, ws_local,
                n_windows, h0, h1,
            );
        });
        return;
    }

    bidirectional_attention_heads(
        out,
        q,
        k,
        v,
        n_heads,
        head_dim,
        scale,
        window_starts,
        n_windows,
        0,
        n_heads,
    );
}

/// Two-pass causal attention using BLAS sgemm with head-contiguous KV cache.
/// K/V layout: `[head][pos][head_dim]` — each head's data is contiguous across positions.
///
/// Single-token (seq_q=1): online softmax with NEON dot products — avoids BLAS overhead,
/// scores allocation, and fuses all 3 passes into a single scan over KV positions.
///
/// Multi-token (seq_q>1): 3-pass BLAS sgemm approach.
#[cfg(feature = "blas")]
#[allow(clippy::too_many_arguments)]
fn causal_attention_heads(
    out: &mut [f32],
    q: &[f32],
    k_base: *const f32,
    v_base: *const f32,
    head_stride: usize,
    seq_q: usize,
    seq_k: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    q_offset: usize,
    head_start: usize,
    head_end: usize,
) {
    let heads_per_kv = n_heads / n_kv_heads;
    let q_hidden = n_heads * head_dim;

    // Single-token path: online softmax without allocation or BLAS
    if seq_q == 1 {
        for h in head_start..head_end {
            let kv_h = h / heads_per_kv;
            let k_head = unsafe { k_base.add(kv_h * head_stride) };
            let v_head = unsafe { v_base.add(kv_h * head_stride) };
            let q_off = h * head_dim;
            let o_row = &mut out[q_off..q_off + head_dim];
            let k_end = (q_offset + 1).min(seq_k);

            if k_end == 0 {
                for val in o_row.iter_mut().take(head_dim) {
                    *val = 0.0;
                }
                continue;
            }

            let q_row = &q[q_off..q_off + head_dim];

            // Online softmax: single pass over KV positions
            let mut max_score = -1e30f32;
            let mut sum_exp = 0.0f32;
            for val in o_row.iter_mut().take(head_dim) {
                *val = 0.0;
            }

            for j in 0..k_end {
                let k_row =
                    unsafe { std::slice::from_raw_parts(k_head.add(j * head_dim), head_dim) };
                let v_row =
                    unsafe { std::slice::from_raw_parts(v_head.add(j * head_dim), head_dim) };

                let score = dot_f32(q_row, k_row, head_dim) * scale;

                if score > max_score {
                    let correction = (max_score - score).exp();
                    sum_exp = sum_exp * correction + 1.0;
                    vec_scale_add(o_row, v_row, correction, head_dim);
                    max_score = score;
                } else {
                    let wt = (score - max_score).exp();
                    sum_exp += wt;
                    vec_axpy_inplace(o_row, v_row, wt, head_dim);
                }
            }

            if sum_exp > 0.0 {
                let inv_sum = 1.0 / sum_exp;
                vec_scale_inplace(o_row, inv_sum, head_dim);
            }
        }
        return;
    }

    // Multi-token path: 3-pass BLAS sgemm
    let mut scores = vec![0.0f32; seq_k];

    for h in head_start..head_end {
        let kv_h = h / heads_per_kv;
        let k_head = unsafe { k_base.add(kv_h * head_stride) };
        let v_head = unsafe { v_base.add(kv_h * head_stride) };

        for i in 0..seq_q {
            let q_off = i * q_hidden + h * head_dim;
            let o_off = i * q_hidden + h * head_dim;
            let o_row = &mut out[o_off..o_off + head_dim];
            let global_pos = q_offset + i;
            let k_end = (global_pos + 1).min(seq_k);

            if k_end == 0 {
                for val in o_row.iter_mut().take(head_dim) {
                    *val = 0.0;
                }
                continue;
            }

            // Pass 1: scores = K_h @ q_h
            unsafe {
                cblas_sgemm(
                    CBLAS_ROW_MAJOR,
                    CBLAS_NO_TRANS,
                    CBLAS_NO_TRANS,
                    k_end as i32,
                    1,
                    head_dim as i32,
                    scale,
                    k_head,
                    head_dim as i32,
                    q.as_ptr().add(q_off),
                    1,
                    0.0,
                    scores.as_mut_ptr(),
                    1,
                );
            }

            // Pass 2: Softmax
            let mut max_s = scores[0];
            for &s in &scores[1..k_end] {
                if s > max_s {
                    max_s = s;
                }
            }
            for s in &mut scores[..k_end] {
                *s -= max_s;
            }

            #[cfg(all(feature = "vdsp", target_vendor = "apple"))]
            {
                let n = k_end as i32;
                unsafe {
                    vvexpf(scores.as_mut_ptr(), scores.as_ptr(), &n);
                }
            }
            #[cfg(not(all(feature = "vdsp", target_vendor = "apple")))]
            {
                for s in &mut scores[..k_end] {
                    *s = s.exp();
                }
            }

            let mut sum_exp = 0.0f32;
            for &s in &scores[..k_end] {
                sum_exp += s;
            }
            if sum_exp > 0.0 {
                let inv = 1.0 / sum_exp;
                for s in &mut scores[..k_end] {
                    *s *= inv;
                }
            }

            // Pass 3: out = V_h^T @ softmax_scores
            unsafe {
                cblas_sgemm(
                    CBLAS_ROW_MAJOR,
                    CBLAS_TRANS,
                    CBLAS_NO_TRANS,
                    head_dim as i32,
                    1,
                    k_end as i32,
                    1.0,
                    v_head,
                    head_dim as i32,
                    scores.as_ptr(),
                    1,
                    0.0,
                    o_row.as_mut_ptr(),
                    1,
                );
            }
        }
    }
}

/// Fallback: online softmax causal attention (no BLAS), head-contiguous KV layout.
#[cfg(not(feature = "blas"))]
#[allow(clippy::too_many_arguments)]
fn causal_attention_heads(
    out: &mut [f32],
    q: &[f32],
    k_base: *const f32,
    v_base: *const f32,
    head_stride: usize,
    seq_q: usize,
    seq_k: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    q_offset: usize,
    head_start: usize,
    head_end: usize,
) {
    let heads_per_kv = n_heads / n_kv_heads;
    let q_hidden = n_heads * head_dim;

    for h in head_start..head_end {
        let kv_h = h / heads_per_kv;

        for i in 0..seq_q {
            let q_off = i * q_hidden + h * head_dim;
            let q_row = &q[q_off..q_off + head_dim];
            let o_row =
                &mut out[i * q_hidden + h * head_dim..i * q_hidden + h * head_dim + head_dim];
            let global_pos = q_offset + i;
            let k_end = (global_pos + 1).min(seq_k);

            let mut max_score = -1e30f32;
            let mut sum_exp = 0.0f32;
            for val in o_row.iter_mut().take(head_dim) {
                *val = 0.0;
            }

            for j in 0..k_end {
                let k_row = unsafe {
                    std::slice::from_raw_parts(
                        k_base.add(kv_h * head_stride + j * head_dim),
                        head_dim,
                    )
                };
                let v_row = unsafe {
                    std::slice::from_raw_parts(
                        v_base.add(kv_h * head_stride + j * head_dim),
                        head_dim,
                    )
                };

                let score = dot_f32(q_row, k_row, head_dim) * scale;

                if score > max_score {
                    let correction = (max_score - score).exp();
                    sum_exp = sum_exp * correction + 1.0;
                    vec_scale_add(o_row, v_row, correction, head_dim);
                    max_score = score;
                } else {
                    let wt = (score - max_score).exp();
                    sum_exp += wt;
                    vec_axpy_inplace(o_row, v_row, wt, head_dim);
                }
            }

            if sum_exp > 0.0 {
                let inv_sum = 1.0 / sum_exp;
                vec_scale_inplace(o_row, inv_sum, head_dim);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn causal_attention(
    out: &mut [f32],
    q: &[f32],
    k_base: *const f32,
    v_base: *const f32,
    head_stride: usize,
    seq_q: usize,
    seq_k: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    q_offset: usize,
) {
    let _pg = ProfileGuard::new(&PROF.attention_causal);
    let n_threads = get_num_threads();
    // The Android OpenBLAS build is intentionally single-threaded. Calling
    // its SGEMM entry point concurrently from our worker threads corrupts
    // multi-token prefill results. The single-token path does not call BLAS,
    // so it remains safe (and useful) to parallelize across attention heads.
    let can_parallelize = n_threads > 1
        && n_heads >= 2
        && (seq_q == 1 || !cfg!(all(feature = "blas", target_os = "android")));
    if can_parallelize {
        let out_ptr = out.as_mut_ptr() as usize;
        let q_ptr = q.as_ptr() as usize;
        let k_ptr = k_base as usize;
        let v_ptr = v_base as usize;
        let q_hidden = n_heads * head_dim;

        parallel_for(|tid, nt| {
            let chunk = n_heads.div_ceil(nt);
            let h0 = tid * chunk;
            let h1 = (h0 + chunk).min(n_heads);
            if h0 >= h1 {
                return;
            }

            let out_local =
                unsafe { std::slice::from_raw_parts_mut(out_ptr as *mut f32, seq_q * q_hidden) };
            let q_local =
                unsafe { std::slice::from_raw_parts(q_ptr as *const f32, seq_q * q_hidden) };

            causal_attention_heads(
                out_local,
                q_local,
                k_ptr as *const f32,
                v_ptr as *const f32,
                head_stride,
                seq_q,
                seq_k,
                n_heads,
                n_kv_heads,
                head_dim,
                scale,
                q_offset,
                h0,
                h1,
            );
        });
        return;
    }

    causal_attention_heads(
        out,
        q,
        k_base,
        v_base,
        head_stride,
        seq_q,
        seq_k,
        n_heads,
        n_kv_heads,
        head_dim,
        scale,
        q_offset,
        0,
        n_heads,
    );
}

// ========================================================================
// Position Embeddings
// ========================================================================

pub fn sinusoidal_pe(pe: &mut [f32], n_pos: usize, d_model: usize) {
    let half = d_model / 2;
    let log_timescale = (10000.0f32).ln() / (half - 1) as f32;

    for p in 0..n_pos {
        let row = &mut pe[p * d_model..(p + 1) * d_model];
        for d in 0..half {
            let inv_timescale = (-(d as f32) * log_timescale).exp();
            let angle = p as f32 * inv_timescale;
            row[d] = angle.sin();
            row[half + d] = angle.cos();
        }
    }
}

pub fn apply_rope_neox(
    x: &mut [f32],
    cos_vals: &[f32],
    sin_vals: &[f32],
    seq: usize,
    n_heads: usize,
    head_dim: usize,
) {
    let _pg = ProfileGuard::new(&PROF.rope);
    let half = head_dim / 2;
    let hidden = n_heads * head_dim;

    for s in 0..seq {
        let c = &cos_vals[s * head_dim..];
        let sn = &sin_vals[s * head_dim..];

        for h in 0..n_heads {
            let base = s * hidden + h * head_dim;
            let vec = &mut x[base..base + head_dim];

            #[cfg(target_arch = "aarch64")]
            {
                let mut d = 0usize;
                while d + 4 <= half {
                    unsafe {
                        use core::arch::aarch64::*;
                        let x1 = vld1q_f32(vec.as_ptr().add(d));
                        let x2 = vld1q_f32(vec.as_ptr().add(half + d));
                        let cv = vld1q_f32(c.as_ptr().add(d));
                        let sv = vld1q_f32(sn.as_ptr().add(d));
                        // vec[d] = x1*cos - x2*sin
                        let new1 = vfmsq_f32(vmulq_f32(x1, cv), x2, sv);
                        // vec[half+d] = x2*cos + x1*sin (cos[half+d]==cos[d])
                        let new2 = vfmaq_f32(vmulq_f32(x2, cv), x1, sv);
                        vst1q_f32(vec.as_mut_ptr().add(d), new1);
                        vst1q_f32(vec.as_mut_ptr().add(half + d), new2);
                    }
                    d += 4;
                }
                while d < half {
                    let x1 = vec[d];
                    let x2 = vec[half + d];
                    vec[d] = x1 * c[d] - x2 * sn[d];
                    vec[half + d] = x2 * c[d] + x1 * sn[d];
                    d += 1;
                }
            }

            #[cfg(not(target_arch = "aarch64"))]
            {
                for d in 0..half {
                    let x1 = vec[d];
                    let x2 = vec[half + d];
                    vec[d] = x1 * c[d] + (-x2) * sn[d];
                    vec[half + d] = x2 * c[half + d] + x1 * sn[half + d];
                }
            }
        }
    }
}

/// Streaming argmax: finds argmax(W_bf16 @ x) without materializing full logits.
/// Quantize x (f32) to int8 with absmax scaling. Returns (x_int8, scale).
fn quantize_f32_to_int8_into(x: &[f32], int8: &mut Vec<i8>) -> f32 {
    let mut max_abs = 0.0f32;
    for &v in x {
        max_abs = max_abs.max(v.abs());
    }
    let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
    let inv_scale = 127.0 / max_abs.max(1e-10);
    int8.clear();
    int8.extend(
        x.iter()
            .map(|&v| (v * inv_scale).round().clamp(-127.0, 127.0) as i8),
    );
    scale
}

pub fn quantize_f32_to_int8(x: &[f32]) -> (Vec<i8>, f32) {
    let mut int8 = Vec::with_capacity(x.len());
    let scale = quantize_f32_to_int8_into(x, &mut int8);
    (int8, scale)
}

thread_local! {
    static INT8_ACTIVATION_SCRATCH: RefCell<Vec<i8>> = const { RefCell::new(Vec::new()) };
    #[cfg(feature = "kleidiai")]
    static KLEIDIAI_LHS_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

struct ReusableBuffer<T: 'static> {
    data: Vec<T>,
    pool: &'static std::thread::LocalKey<RefCell<Vec<T>>>,
}

impl<T: 'static> Deref for ReusableBuffer<T> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl<T: 'static> DerefMut for ReusableBuffer<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.data
    }
}

impl<T: 'static> Drop for ReusableBuffer<T> {
    fn drop(&mut self) {
        let data = std::mem::take(&mut self.data);
        self.pool.with(|slot| {
            let mut slot = slot.borrow_mut();
            if data.capacity() > slot.capacity() {
                *slot = data;
            }
        });
    }
}

fn quantize_f32_to_int8_reused(x: &[f32]) -> (ReusableBuffer<i8>, f32) {
    let mut data = INT8_ACTIVATION_SCRATCH.with(|slot| std::mem::take(&mut *slot.borrow_mut()));
    let scale = quantize_f32_to_int8_into(x, &mut data);
    (
        ReusableBuffer {
            data,
            pool: &INT8_ACTIVATION_SCRATCH,
        },
        scale,
    )
}

#[cfg(feature = "kleidiai")]
fn kleidiai_lhs_scratch(size: usize) -> ReusableBuffer<u8> {
    let mut data = KLEIDIAI_LHS_SCRATCH.with(|slot| std::mem::take(&mut *slot.borrow_mut()));
    data.resize(size, 0);
    ReusableBuffer {
        data,
        pool: &KLEIDIAI_LHS_SCRATCH,
    }
}

/// Quantize BF16 weights to INT8 per-row. Returns (int8_data, per_row_scales).
///
/// # Safety
/// `w_bf16` must point to at least `out_dim * in_dim` initialized `u16` values in memory.
pub unsafe fn quantize_bf16_weights_to_int8(
    w_bf16: *const u16,
    out_dim: usize,
    in_dim: usize,
) -> (Vec<i8>, Vec<f32>) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::quantize_bf16_to_int8(w_bf16, out_dim, in_dim)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut int8_data = vec![0i8; out_dim * in_dim];
        let mut scales = vec![0.0f32; out_dim];
        let src = unsafe { std::slice::from_raw_parts(w_bf16, out_dim * in_dim) };
        for row in 0..out_dim {
            let mut max_abs = 0.0f32;
            for k in 0..in_dim {
                let v = f32::from_bits((src[row * in_dim + k] as u32) << 16).abs();
                if v > max_abs {
                    max_abs = v;
                }
            }
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            let inv_scale = 127.0 / max_abs.max(1e-10);
            scales[row] = scale;
            for k in 0..in_dim {
                let v = f32::from_bits((src[row * in_dim + k] as u32) << 16);
                int8_data[row * in_dim + k] = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
            }
        }
        (int8_data, scales)
    }
}

/// Groupwise-32 affine INT8 threaded argmax: find argmax(x @ W.T) directly from tied g32 embed_tokens.
pub fn argmax_matvec_int8_affine_g32(
    x: &[f32],
    w_int8: &[i8],
    w_scales: *const f32,
    w_mins: *const f32,
    has_mins: bool,
    in_dim: usize,
    out_dim: usize,
) -> usize {
    let _pg = ProfileGuard::new(&PROF.output_head);
    debug_assert_eq!(in_dim % 32, 0);
    let groups = in_dim / 32;
    let mut x_int8 = vec![0i8; in_dim];
    let mut x_g_scales = vec![0.0f32; groups];
    let mut x_g_sums = vec![0.0f32; groups];
    for g in 0..groups {
        let base = g * 32;
        let mut amax = 0.0f32;
        let mut s = 0.0f32;
        for i in 0..32 {
            let v = x[base + i];
            s += v;
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        x_g_sums[g] = s;
        if amax > 0.0 {
            let sc = amax / 127.0;
            let inv = 127.0 / amax;
            x_g_scales[g] = sc;
            for i in 0..32 {
                x_int8[base + i] = (x[base + i] * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }

    let n_threads = get_num_threads();
    #[cfg(target_arch = "aarch64")]
    {
        if n_threads <= 1 {
            let (best, _) = unsafe {
                neon::argmax_int8_affine_g32_range(
                    x_int8.as_ptr(),
                    x_g_scales.as_ptr(),
                    x_g_sums.as_ptr(),
                    w_int8.as_ptr(),
                    w_scales,
                    w_mins,
                    has_mins,
                    in_dim,
                    0,
                    out_dim,
                )
            };
            return best;
        }

        let mut best_indices = [0usize; MAX_THREADS];
        let mut best_vals = [-1e30f32; MAX_THREADS];

        let xi_ptr = x_int8.as_ptr() as usize;
        let xs_ptr = x_g_scales.as_ptr() as usize;
        let xsum_ptr = x_g_sums.as_ptr() as usize;
        let wi_ptr = w_int8.as_ptr() as usize;
        let ws_ptr = w_scales as usize;
        let wm_ptr = w_mins as usize;
        let bi_ptr = best_indices.as_mut_ptr() as usize;
        let bv_ptr = best_vals.as_mut_ptr() as usize;

        parallel_for(|tid, nt| {
            let chunk = out_dim.div_ceil(nt);
            let start = tid * chunk;
            let end = (start + chunk).min(out_dim);
            if start >= end {
                unsafe {
                    *(bv_ptr as *mut f32).add(tid) = -1e30;
                    *(bi_ptr as *mut usize).add(tid) = 0;
                }
                return;
            }
            let (best, best_val) = unsafe {
                neon::argmax_int8_affine_g32_range(
                    xi_ptr as *const i8,
                    xs_ptr as *const f32,
                    xsum_ptr as *const f32,
                    wi_ptr as *const i8,
                    ws_ptr as *const f32,
                    wm_ptr as *const f32,
                    has_mins,
                    in_dim,
                    start,
                    end,
                )
            };
            unsafe {
                *(bi_ptr as *mut usize).add(tid) = best;
                *(bv_ptr as *mut f32).add(tid) = best_val;
            }
        });

        let mut best = best_indices[0];
        let mut best_val = best_vals[0];
        for i in 1..n_threads {
            if best_vals[i] > best_val {
                best_val = best_vals[i];
                best = best_indices[i];
            }
        }
        best
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (w_int8, w_scales, w_mins, has_mins, out_dim, n_threads, x_int8, x_g_scales, x_g_sums);
        unimplemented!("INT8 g32 affine argmax only implemented for aarch64")
    }
}

/// INT8 threaded argmax: find argmax(x @ W.T) using INT8 quantized weights.
pub fn argmax_matvec_int8(
    x: &[f32],
    w_int8: &[i8],
    w_scales: &[f32],
    in_dim: usize,
    out_dim: usize,
) -> usize {
    let _pg = ProfileGuard::new(&PROF.output_head);
    let (x_int8, x_scale) = quantize_f32_to_int8_reused(x);
    let n_threads = get_num_threads();
    #[cfg(target_arch = "aarch64")]
    {
        if n_threads <= 1 {
            let (best, _) = unsafe {
                neon::argmax_int8_range(
                    x_int8.as_ptr(),
                    x_scale,
                    w_int8.as_ptr(),
                    w_scales,
                    in_dim,
                    0,
                    out_dim,
                )
            };
            return best;
        }

        let mut best_indices = [0usize; MAX_THREADS];
        let mut best_vals = [-1e30f32; MAX_THREADS];

        let x_int8_ptr = x_int8.as_ptr() as usize;
        let w_int8_ptr = w_int8.as_ptr() as usize;
        let w_scales_ptr = w_scales.as_ptr() as usize;
        let bi_ptr = best_indices.as_mut_ptr() as usize;
        let bv_ptr = best_vals.as_mut_ptr() as usize;

        parallel_for(|tid, nt| {
            let chunk = out_dim.div_ceil(nt);
            let start = tid * chunk;
            let end = (start + chunk).min(out_dim);
            if start >= end {
                unsafe {
                    *(bv_ptr as *mut f32).add(tid) = -1e30;
                    *(bi_ptr as *mut usize).add(tid) = 0;
                }
                return;
            }

            let w_scales_local =
                unsafe { std::slice::from_raw_parts(w_scales_ptr as *const f32, out_dim) };
            let (best, best_val) = unsafe {
                neon::argmax_int8_range(
                    x_int8_ptr as *const i8,
                    x_scale,
                    w_int8_ptr as *const i8,
                    w_scales_local,
                    in_dim,
                    start,
                    end,
                )
            };
            unsafe {
                *(bi_ptr as *mut usize).add(tid) = best;
                *(bv_ptr as *mut f32).add(tid) = best_val;
            }
        });

        let mut best = best_indices[0];
        let mut best_val = best_vals[0];
        for i in 1..n_threads {
            if best_vals[i] > best_val {
                best_val = best_vals[i];
                best = best_indices[i];
            }
        }
        best
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        // Fallback: use f32 computation
        let _ = (
            x, w_int8, w_scales, in_dim, out_dim, n_threads, x_int8, x_scale,
        );
        unimplemented!("INT8 argmax only implemented for aarch64")
    }
}

/// Compute selected INT8 lm-head logits using the same activation quantization
/// as `argmax_matvec_int8`. Intended for opt-in decoding diagnostics.
pub fn matvec_int8_selected_logits(
    x: &[f32],
    w_int8: &[i8],
    w_scales: &[f32],
    in_dim: usize,
    rows: &[usize],
) -> Vec<f32> {
    let mut output = vec![0.0; rows.len()];
    matvec_int8_selected_logits_into(x, w_int8, w_scales, in_dim, rows, &mut output);
    output
}

pub fn matvec_int8_selected_logits_into(
    x: &[f32],
    w_int8: &[i8],
    w_scales: &[f32],
    in_dim: usize,
    rows: &[usize],
    output: &mut [f32],
) {
    debug_assert!(output.len() >= rows.len());
    let (x_int8, x_scale) = quantize_f32_to_int8_reused(x);
    for (&row, value) in rows.iter().zip(output.iter_mut()) {
        let weights = &w_int8[row * in_dim..(row + 1) * in_dim];
        let dot = x_int8
            .iter()
            .zip(weights)
            .map(|(&a, &b)| (a as i32) * (b as i32))
            .sum::<i32>();
        *value = dot as f32 * x_scale * w_scales[row];
    }
}

/// Compute selected BF16 lm-head logits without projecting the full vocabulary.
pub fn matvec_bf16_selected_logits(
    x: &[f32],
    w_bf16: *const u16,
    in_dim: usize,
    rows: &[usize],
) -> Vec<f32> {
    let mut output = vec![0.0; rows.len()];
    matvec_bf16_selected_logits_into(x, w_bf16, in_dim, rows, &mut output);
    output
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn matvec_bf16_selected_logits_into(
    x: &[f32],
    w_bf16: *const u16,
    in_dim: usize,
    rows: &[usize],
    output: &mut [f32],
) {
    debug_assert!(output.len() >= rows.len());
    for (&row, value) in rows.iter().zip(output.iter_mut()) {
        let weights = unsafe { std::slice::from_raw_parts(w_bf16.add(row * in_dim), in_dim) };
        *value = x
            .iter()
            .zip(weights.iter())
            .fold(0.0f32, |acc, (&input, &weight)| {
                let weight = f32::from_bits((weight as u32) << 16);
                weight.mul_add(input, acc)
            });
    }
}

pub fn argmax_matvec_bf16(x: &[f32], w_bf16: *const u16, in_dim: usize, out_dim: usize) -> usize {
    let n_threads = get_num_threads();
    if n_threads <= 1 {
        let (best, _) = argmax_bf16_range(x, w_bf16, in_dim, 0, out_dim);
        return best;
    }

    let mut best_indices = vec![0usize; n_threads];
    let mut best_vals = vec![-1e30f32; n_threads];

    let x_ptr = x.as_ptr() as usize;
    let w_ptr = w_bf16 as usize;
    let bi_ptr = best_indices.as_mut_ptr() as usize;
    let bv_ptr = best_vals.as_mut_ptr() as usize;

    parallel_for(|tid, nt| {
        let chunk = out_dim.div_ceil(nt);
        let start = tid * chunk;
        let end = (start + chunk).min(out_dim);
        if start >= end {
            unsafe {
                *(bv_ptr as *mut f32).add(tid) = -1e30;
                *(bi_ptr as *mut usize).add(tid) = 0;
            }
            return;
        }

        let x_local = unsafe { std::slice::from_raw_parts(x_ptr as *const f32, in_dim) };
        let (best, best_val) = argmax_bf16_range(x_local, w_ptr as *const u16, in_dim, start, end);
        unsafe {
            *(bi_ptr as *mut usize).add(tid) = best;
            *(bv_ptr as *mut f32).add(tid) = best_val;
        }
    });

    let mut best = best_indices[0];
    let mut best_val = best_vals[0];
    for i in 1..n_threads {
        if best_vals[i] > best_val {
            best_val = best_vals[i];
            best = best_indices[i];
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reusable_activation_quantization_matches_owned_path() {
        let input = [-3.25, -0.5, 0.0, 0.75, 4.0];
        let (owned, owned_scale) = quantize_f32_to_int8(&input);
        let (reused, reused_scale) = quantize_f32_to_int8_reused(&input);
        assert_eq!(&*reused, owned);
        assert_eq!(reused_scale, owned_scale);
        drop(reused);

        let (reused_again, scale_again) = quantize_f32_to_int8_reused(&input[..3]);
        let (owned_again, owned_scale_again) = quantize_f32_to_int8(&input[..3]);
        assert_eq!(&*reused_again, owned_again);
        assert_eq!(scale_again, owned_scale_again);
    }

    #[test]
    fn default_thread_count_is_valid() {
        let threads = default_num_threads();
        assert!((1..=MAX_THREADS).contains(&threads));
        #[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
        assert!(threads <= 4);
    }

    #[cfg(all(target_arch = "aarch64", target_os = "android", feature = "blas"))]
    #[test]
    fn android_prefill_attention_matches_single_thread() {
        let seq = 67;
        let n_heads = 16;
        let n_kv_heads = 2;
        let head_dim = 64;
        let q_hidden = n_heads * head_dim;
        let head_stride = seq * head_dim;
        let q: Vec<f32> = (0..seq * q_hidden)
            .map(|i| ((i * 17 % 251) as f32 - 125.0) / 125.0)
            .collect();
        let k: Vec<f32> = (0..n_kv_heads * head_stride)
            .map(|i| ((i * 29 % 241) as f32 - 120.0) / 120.0)
            .collect();
        let v: Vec<f32> = (0..n_kv_heads * head_stride)
            .map(|i| ((i * 43 % 239) as f32 - 119.0) / 119.0)
            .collect();

        let mut reference = vec![0.0; seq * q_hidden];
        set_threads(1);
        causal_attention(
            &mut reference,
            &q,
            k.as_ptr(),
            v.as_ptr(),
            head_stride,
            seq,
            seq,
            n_heads,
            n_kv_heads,
            head_dim,
            1.0 / (head_dim as f32).sqrt(),
            0,
        );

        let mut threaded = vec![0.0; seq * q_hidden];
        set_threads(get_num_cpus());
        causal_attention(
            &mut threaded,
            &q,
            k.as_ptr(),
            v.as_ptr(),
            head_stride,
            seq,
            seq,
            n_heads,
            n_kv_heads,
            head_dim,
            1.0 / (head_dim as f32).sqrt(),
            0,
        );
        assert_eq!(threaded, reference);
        set_threads(1);
    }
}

#[cfg(all(test, feature = "kleidiai", target_arch = "aarch64"))]
#[path = "kleidiai_matvec_tests.rs"]
mod kleidiai_matvec_tests;

#[cfg(test)]
mod pool_resize_tests {
    use super::*;
    #[test]
    fn shrinking_pool_waits_for_active_workers_and_dispatches_each_item_once() {
        for threads in [2, 4, 2, 1, 3, 1, 4, 2] {
            set_threads(threads);
            for _ in 0..32 {
                let counters: Vec<AtomicUsize> = (0..257).map(|_| AtomicUsize::new(0)).collect();
                parallel_for(|tid, count| {
                    assert!(tid < count);
                    if tid + 1 == count {
                        std::thread::yield_now();
                    }
                    for index in (tid..counters.len()).step_by(count) {
                        counters[index].fetch_add(1, Ordering::Relaxed);
                    }
                });
                assert!(counters
                    .iter()
                    .all(|counter| counter.load(Ordering::Relaxed) == 1));
            }
        }
        set_threads(1);
    }
}

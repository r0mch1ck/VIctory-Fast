/// The widest wave the host GPU runs (0: not known – no host-specific forms); see
/// [`set_host_max_wave`].
static HOST_MAX_WAVE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The host GPU's `WaveLaneCountMax`: 32 lets console wave64 compute programs whose cross-lane
/// code stays inside 32-lane halves run in waves of 32 instead of being refused.
pub fn set_host_max_wave(lanes: u32) {
    HOST_MAX_WAVE.store(lanes, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    /// See [`take_needs`].
    pub(super) static NEEDS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    /// See [`with_local_waves`].
    pub(super) static LOCAL_WAVES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_local_waves_any`].
    pub(super) static LOCAL_ANY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// As [`with_local_waves`], with every other use of a lane mask as a number
/// and every lane read and write taken per host wave too: the program runs
/// as it would on a console of 32-lane waves, lanes numbered 0..31 or
/// 32..63 by half. Right for code that only relies on what HLSL's wave
/// operations promise; a program that takes one wave to be its whole
/// thread group gets per-half results. The last resort for programs that
/// do not translate otherwise.
pub(in crate::emit) fn with_local_waves_any<R>(f: impl FnOnce() -> R) -> R {
    let was = LOCAL_ANY.replace(true);
    let r = with_local_waves(f);
    LOCAL_ANY.set(was);
    r
}

/// Runs `f` with console wave64 programs on 32-lane hosts lowered with each
/// host wave as a wave of its own ("local"): no exchange between the two
/// halves of a console wave, so no barriers and no need for every lane to
/// reach the code. What HLSL's wave operations promise holds for any
/// division of the threads into waves, and the idiom the title's compute
/// programs use them for does not care which wave a thread is in: count or
/// sum over the wave, the first lane reserves that many slots with an atomic
/// add, every lane takes the base (`WaveReadLaneFirst`) plus its prefix.
/// Each lane still gets a slot of its own; only the order differs.
/// Only that idiom's operations are lowered this way: a lane mask read as
/// a number by anything but a bit count, a first-set-bit or `v_mbcnt`, and
/// lane reads and writes outside whole-wave sections, stop the translation.
/// shortcut: where a count or sum goes is not checked. A program that uses
/// a wave-wide result as data for the whole console wave (a tile's maximum,
/// say, with one wave per thread group) gets its half's result. It is used
/// only for programs that do not translate otherwise.
pub(in crate::emit) fn with_local_waves<R>(f: impl FnOnce() -> R) -> R {
    let was = LOCAL_WAVES.replace(true);
    let r = f();
    LOCAL_WAVES.set(was);
    r
}

/// `VICTORY_F16_NEAREST=1`: the results of 16-bit float operations (`v_add_f16`,
/// `v_mul_f16`, `v_cvt_f16_f32` ...) are rounded to nearest as the console rounds them
/// ([`Lower::f16_nearest`]) instead of as the host's `f32tof16` does (toward zero on NVIDIA:
/// the last place of a result that is not exact is then one lower than the console's).
/// Off by default: it is exact but untried in a game run, and adds instructions to every
/// such operation. The wave sum of 16-bit floats ([`Lower::half_sum`]) is always exact.
pub(super) fn f16_nearest_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_F16_NEAREST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_F16_NEAREST").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`f16_nearest_on`], for its thread only.
    pub(in crate::emit) static TEST_F16_NEAREST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_WAVE_OWN_BITS=0`: a wave OR where not every lane runs is refused as before
/// ([`super::super::own_bits`]).
pub(super) fn own_bits_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAVE_OWN_BITS").is_none_or(|v| v != "0"))
}

/// Whether `FrontBackTrack` uses 2 pure HW `FORCE_OPAQUE` passes against the HostHeap
/// twin-slot cull-enabled Mirror TLAS (`VICTORY_NATIVE_RT_MIRROR_TLAS=0` disables and falls
/// back to 3-pass `fbt_mask_split`; on by default when `raw_views() != 0`, `ARCH-13`).
/// Part of the translation: [`host_settings`] keys on it.
pub(in crate::emit) fn native_rt_mirror_tlas_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_NATIVE_RT_MIRROR_TLAS.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_NATIVE_RT_MIRROR_TLAS").is_none_or(|v| v != "0")
    })
}

/// What the translator was told of the host and active optimization switches,
/// for a cache's key: the widest wave, the view heap's limit, where the raw
/// twins of its views start, what it writes for the console's own hardware,
/// and the optimization toggle bitmask.
pub fn host_settings() -> [u32; 5] {
    let opt_flags = u32::from(super::super::narrow_barrier_on())
        | (u32::from(super::super::mesh_alloc_counts_on()) << 1)
        | (u32::from(super::super::fast_rcp_on()) << 2)
        | (u32::from(super::super::rdna_opt_on()) << 3)
        | (u32::from(super::super::legacy_mul_opt_on()) << 4)
        | (u32::from(super::super::legacy_mul_plain_on()) << 5)
        | (u32::from(super::super::rdna_valu_opt_on()) << 6)
        | (u32::from(super::super::rdna_fp16_opt_on()) << 7)
        | (u32::from(super::super::native_rt_twopass_state()) << 8)
        | (u32::from(super::super::native_rt_fno_mode() & 0x3) << 9)
        | (u32::from(super::super::native_rt_no_hoist_anyhit()) << 11)
        | (u32::from(super::super::native_rt_fbt_split_mask()) << 12)
        | (u32::from(native_rt_mirror_tlas_on()) << 20);
    [
        host_max_wave(),
        super::super::shader::view_heap_limit(),
        super::super::shader::raw_views(),
        host_rdna(),
        opt_flags,
    ]
}

static HOST_RDNA: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tells the translator that the host's shaders run on AMD RDNA hardware
/// ([`super::super::rdna_float`]).
pub fn set_host_rdna(on: bool) {
    HOST_RDNA.store(on, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`host_rdna`], for its thread only.
    pub(in crate::emit) static TEST_RDNA: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
    /// Test hook to simulate a lifted `AnyHit` loop for RDNA Wave32 policy unit tests.
    pub(super) static TEST_FORCE_ANYHIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test hook for [`super::super::rdna_wave32`], for its thread only.
    pub(in crate::emit) static TEST_RDNA_WAVE32: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    /// Test hook for [`super::super::loop_limit_enabled`], for its thread only.
    pub(in crate::emit) static TEST_LOOP_LIMIT_ENABLED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test hook for [`super::super::narrow_barrier_on`], for its thread only.
    pub(in crate::emit) static TEST_NARROW_BARRIER: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test hook for [`super::super::mesh_alloc_counts_on`], for its thread only.
    pub(in crate::emit) static TEST_MESH_ALLOC_COUNTS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test hook for [`super::super::fast_rcp_on`], for its thread only.
    pub(in crate::emit) static TEST_FAST_RCP: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test hook for [`super::super::rdna_opt_on`], for its thread only.
    pub(in crate::emit) static TEST_RDNA_OPT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test hook for [`super::super::legacy_mul_opt_on`], for its thread only.
    pub(in crate::emit) static TEST_LEGACY_MUL_OPT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test hook for [`super::super::legacy_mul_plain_on`], for its thread only.
    pub(in crate::emit) static TEST_LEGACY_MUL_PLAIN: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test hook for [`super::super::rdna_valu_opt_on`], for its thread only.
    pub(in crate::emit) static TEST_RDNA_VALU_OPT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test hook for [`super::super::rdna_fp16_opt_on`], for its thread only.
    pub(in crate::emit) static TEST_RDNA_FP16_OPT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test hook for [`super::super::native_rt_twopass_state`], for its thread only.
    pub(in crate::emit) static TEST_NATIVE_RT_TWOPASS_STATE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test hook for [`super::super::native_rt_fno_mode`], for its thread only.
    pub(in crate::emit) static TEST_NATIVE_RT_FNO_MODE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    /// Test hook for [`super::super::native_rt_no_hoist_anyhit`], for its thread only.
    pub(in crate::emit) static TEST_NATIVE_RT_NO_HOIST_ANYHIT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test hook for [`super::super::native_rt_fbt_split_mask`], for its thread only.
    pub(in crate::emit) static TEST_NATIVE_RT_FBT_SPLIT_MASK: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    pub(in crate::emit) static TEST_NATIVE_RT_MIRROR_TLAS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(in crate::emit) fn test_rdna_wave32() -> Option<u8> {
    TEST_RDNA_WAVE32.get()
}

#[cfg(test)]
pub(in crate::emit) fn test_loop_limit_enabled() -> Option<bool> {
    TEST_LOOP_LIMIT_ENABLED.get()
}

#[cfg(test)]
pub(in crate::emit) fn test_narrow_barrier() -> Option<bool> {
    TEST_NARROW_BARRIER.get()
}

#[cfg(test)]
pub(in crate::emit) fn test_mesh_alloc_counts() -> Option<bool> {
    TEST_MESH_ALLOC_COUNTS.get()
}

#[cfg(test)]
pub(in crate::emit) fn test_fast_rcp() -> Option<bool> {
    TEST_FAST_RCP.get()
}

#[cfg(test)]
pub(in crate::emit) fn test_rdna_opt() -> Option<bool> {
    TEST_RDNA_OPT.get()
}

#[cfg(test)]
pub(in crate::emit) fn test_legacy_mul_opt() -> Option<bool> {
    TEST_LEGACY_MUL_OPT.get()
}

#[cfg(test)]
pub(in crate::emit) fn test_legacy_mul_plain() -> Option<bool> {
    TEST_LEGACY_MUL_PLAIN.get()
}

#[cfg(test)]
pub(in crate::emit) fn test_rdna_valu_opt() -> Option<bool> {
    TEST_RDNA_VALU_OPT.get()
}

#[cfg(test)]
pub(in crate::emit) fn test_rdna_fp16_opt() -> Option<bool> {
    TEST_RDNA_FP16_OPT.get()
}

#[cfg(test)]
pub(in crate::emit) fn test_native_rt_twopass_state() -> Option<bool> {
    TEST_NATIVE_RT_TWOPASS_STATE.get()
}

#[cfg(test)]
pub(in crate::emit) fn test_native_rt_fno_mode() -> Option<u8> {
    TEST_NATIVE_RT_FNO_MODE.get()
}

#[cfg(test)]
pub(in crate::emit) fn test_native_rt_no_hoist_anyhit() -> Option<bool> {
    TEST_NATIVE_RT_NO_HOIST_ANYHIT.get()
}

#[cfg(test)]
pub(in crate::emit) fn test_native_rt_fbt_split_mask() -> Option<u8> {
    TEST_NATIVE_RT_FBT_SPLIT_MASK.get()
}

/// The bits of [`super::super::rdna`] that count on this host.
pub(in crate::emit) fn host_rdna() -> u32 {
    #[cfg(test)]
    if let Some(bits) = TEST_RDNA.get() {
        return bits;
    }
    if HOST_RDNA.load(std::sync::atomic::Ordering::Relaxed) { super::super::rdna_float() } else { 0 }
}

/// The refusal of a first half of an interpolation whose result is read
/// as data ([`Lower::interp`]).
pub(in crate::emit) const FIRST_HALF: &str = "the first half of an interpolation";

thread_local! {
    /// Whether first halves of interpolations are evaluated as the pair
    /// they start ([`with_first_half_pairs`]).
    pub(super) static FIRST_HALF_PAIRS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `translate` with first halves of interpolations evaluated as the
/// pair they start: the translation of a program refused with
/// [`FIRST_HALF`] (`VICTORY_FIRST_HALF=0`: refused again, as before).
pub(in crate::emit) fn with_first_half_pairs<R>(translate: impl FnOnce() -> R) -> R {
    let before = FIRST_HALF_PAIRS.replace(true);
    let result = translate();
    FIRST_HALF_PAIRS.set(before);
    result
}

pub(in crate::emit) fn host_max_wave() -> u32 {
    #[cfg(test)]
    if let Some(lanes) = TEST_HOST_WAVE.get() {
        return lanes;
    }
    HOST_MAX_WAVE.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// A test's host wave size, for its thread only ([`set_host_max_wave`] is the process's).
    pub(in crate::emit) static TEST_HOST_WAVE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

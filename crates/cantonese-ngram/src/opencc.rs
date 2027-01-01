//! Thread-safe, mmap-friendly wrapper around `anotheropencc` for HK Traditional <-> Simplified
//! Chinese conversion inside the keyboard engine.

use crate::anotheropencc::{Converter, Direction, Scratch};
use std::sync::Mutex;

struct AlignedBytes {
    buf: Box<[u64]>,
    len: usize,
}

impl AlignedBytes {
    fn from_slice(bytes: &[u8]) -> Self {
        let words = (bytes.len() + 7) / 8;
        let mut buf = vec![0u64; words.max(1)].into_boxed_slice();
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.as_mut_ptr() as *mut u8, bytes.len());
        }
        Self { buf, len: bytes.len() }
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr() as *const u8, self.len) }
    }
}

#[cfg(unix)]
mod unix_map {
    use std::ffi::c_void;

    const PROT_READ: i32 = 1;
    const MAP_PRIVATE: i32 = 2;

    #[cfg(target_os = "macos")]
    const SC_PAGESIZE: i32 = 29;
    #[cfg(not(target_os = "macos"))]
    const SC_PAGESIZE: i32 = 30;

    extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn sysconf(name: i32) -> isize;
    }

    pub struct MmapRegion {
        base: *mut c_void,
        map_len: usize,
        delta: usize,
        len: usize,
    }

    unsafe impl Send for MmapRegion {}
    unsafe impl Sync for MmapRegion {}

    impl MmapRegion {
        pub fn map_fd(fd: i32, offset: u64, len: usize) -> Result<Self, String> {
            if len < 256 {
                return Err("AOCC model too small".into());
            }
            let page_size = unsafe { sysconf(SC_PAGESIZE) };
            let page = if page_size > 0 { page_size as u64 } else { 4096 };
            let aligned_offset = offset & !(page - 1);
            let delta = (offset - aligned_offset) as usize;
            let map_len = len.checked_add(delta).ok_or("mmap length overflow")?;
            let aligned_i64 = i64::try_from(aligned_offset).map_err(|_| "mmap offset overflow")?;
            let base = unsafe {
                mmap(std::ptr::null_mut(), map_len, PROT_READ, MAP_PRIVATE, fd, aligned_i64)
            };
            if base == (!0usize as *mut c_void) {
                return Err(format!("mmap failed: {}", std::io::Error::last_os_error()));
            }
            Ok(Self { base, map_len, delta, len })
        }

        pub fn as_slice(&self) -> &[u8] {
            unsafe {
                let ptr = (self.base as *const u8).add(self.delta);
                std::slice::from_raw_parts(ptr, self.len)
            }
        }
    }

    impl Drop for MmapRegion {
        fn drop(&mut self) {
            unsafe {
                let _ = munmap(self.base, self.map_len);
            }
        }
    }
}

enum Backing {
    Owned(AlignedBytes),
    #[cfg(unix)]
    Mapped(unix_map::MmapRegion),
}

impl Backing {
    fn as_slice(&self) -> &[u8] {
        match self {
            Backing::Owned(b) => b.as_slice(),
            #[cfg(unix)]
            Backing::Mapped(m) => m.as_slice(),
        }
    }
}

/// Self-owning thread-safe OpenCC engine.
pub struct OpenCcEngine {
    // `_backing` owns the stable memory referenced by `converter`.
    // Field order ensures `converter` is dropped before `_backing`.
    converter: Converter<'static>,
    scratch: Mutex<Scratch>,
    _backing: Box<Backing>,
}

unsafe impl Send for OpenCcEngine {}
unsafe impl Sync for OpenCcEngine {}

impl OpenCcEngine {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let backing = Box::new(Backing::Owned(AlignedBytes::from_slice(bytes)));
        Self::from_backing(backing)
    }

    #[cfg(unix)]
    pub fn from_fd(fd: i32, offset: u64, len: usize) -> Result<Self, String> {
        let region = unix_map::MmapRegion::map_fd(fd, offset, len)?;
        let ptr = region.as_slice().as_ptr() as usize;
        // `anotheropencc` casts slices to u16/u32/f32; require 4-byte alignment for zero-copy mmap.
        if ptr % 4 == 0 {
            let backing = Box::new(Backing::Mapped(region));
            Self::from_backing(backing)
        } else {
            Self::from_bytes(region.as_slice())
        }
    }

    fn from_backing(backing: Box<Backing>) -> Result<Self, String> {
        let slice: &'static [u8] = unsafe {
            let s = backing.as_slice();
            std::slice::from_raw_parts(s.as_ptr(), s.len())
        };
        let converter = Converter::from_bytes(slice).map_err(|e| format!("Invalid AOCC model: {e}"))?;
        Ok(Self {
            converter,
            scratch: Mutex::new(Scratch::default()),
            _backing: backing,
        })
    }

    pub fn convert(&self, input: &str, to_simplified: bool) -> String {
        if input.is_empty() {
            return String::new();
        }
        let dir = if to_simplified { Direction::Hk2S } else { Direction::S2Hk };
        let mut out = String::with_capacity(input.len());
        if let Ok(mut scratch) = self.scratch.lock() {
            self.converter.convert_into(input, dir, &mut scratch, &mut out);
        } else {
            let mut scratch = Scratch::default();
            self.converter.convert_into(input, dir, &mut scratch, &mut out);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn converts_bidirectional_hk_traditional_and_simplified() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../cantonese-voice-keyboard/app/src/main/assets/opencc/anotheropencc.aocc");
        if !path.exists() {
            return;
        }
        let file = std::fs::File::open(&path).unwrap();
        let len = file.metadata().unwrap().len() as usize;
        #[cfg(unix)]
        let engine = {
            use std::os::unix::io::AsRawFd;
            OpenCcEngine::from_fd(file.as_raw_fd(), 0, len).unwrap()
        };
        #[cfg(not(unix))]
        let engine = OpenCcEngine::from_bytes(&std::fs::read(&path).unwrap()).unwrap();

        let simp = engine.convert("廣東話鍵盤", true);
        assert_eq!(simp, "广东话键盘");
        let trad = engine.convert("广东话键盘", false);
        assert_eq!(trad, "廣東話鍵盤");
        // ASCII & punctuation pass through untouched
        assert_eq!(engine.convert("Hello 廣東話!", true), "Hello 广东话!");
    }
}

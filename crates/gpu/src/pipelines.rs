//! The host pipelines a game needs: compiled a few at a time and remembered on disk.
//!
//! The driver takes about 180 ms for each one it has not seen (GTX 1650) and a new scene brings a
//! hundred, so one after the other they froze the loading screens. The file keeps what each was
//! made of, not the driver's result: it holds for any driver and any build of XenRust.

use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::xenos::PipelineKey;

/// A pipeline once it is compiled; `None` inside when the device rejects it.
pub type Slot = Arc<OnceLock<Option<wgpu::RenderPipeline>>>;
type Job = Box<dyn FnOnce() -> Option<wgpu::RenderPipeline> + Send>;

#[derive(Default)]
struct Jobs {
    waiting: VecDeque<(PipelineKey, Slot, Job)>,
    closed: bool,
}

/// Threads that compile pipelines, those a draw waits for first.
pub struct Compiler(Arc<(Mutex<Jobs>, Condvar)>);

impl Compiler {
    pub fn new() -> Self {
        let jobs = Arc::new((Mutex::new(Jobs::default()), Condvar::new()));
        // Half the cores: the game's own threads need the others.
        let threads = std::thread::available_parallelism().map_or(2, |n| n.get() / 2);
        for _ in 0..threads.clamp(2, 6) {
            let jobs = Arc::clone(&jobs);
            let _ = std::thread::Builder::new()
                .name("xenrust-pipelines".into())
                .spawn(move || work(&jobs));
        }
        Self(jobs)
    }

    /// Compiles `key` with `job` as soon as a thread is free: next if a draw is waiting for it.
    pub fn compile(&self, key: PipelineKey, wanted: bool, job: Job) -> Slot {
        let slot = Slot::default();
        let mut jobs = self.0.0.lock().unwrap_or_else(|e| e.into_inner());
        let item = (key, Arc::clone(&slot), job);
        if wanted {
            jobs.waiting.push_front(item);
        } else {
            jobs.waiting.push_back(item);
        }
        self.0.1.notify_one();
        slot
    }

    /// A draw now waits for `key`: if it is still in line, it is the next one.
    pub fn hurry(&self, key: &PipelineKey) {
        let mut jobs = self.0.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = jobs.waiting.iter().position(|(k, ..)| k == key)
            && let Some(item) = jobs.waiting.remove(i)
        {
            jobs.waiting.push_front(item);
        }
    }
}

impl Default for Compiler {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Compiler {
    fn drop(&mut self) {
        let mut jobs = self.0.0.lock().unwrap_or_else(|e| e.into_inner());
        jobs.closed = true;
        jobs.waiting.clear();
        self.0.1.notify_all();
        #[cfg(test)]
        {
            // Another test's device must not meet a pipeline still being compiled.
            drop(jobs);
            while Arc::strong_count(&self.0) > 1 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    }
}

fn work(shared: &(Mutex<Jobs>, Condvar)) {
    loop {
        let (_, slot, job) = {
            let jobs = shared.0.lock().unwrap_or_else(|e| e.into_inner());
            let mut jobs = shared
                .1
                .wait_while(jobs, |j| j.waiting.is_empty() && !j.closed)
                .unwrap_or_else(|e| e.into_inner());
            let Some(item) = jobs.waiting.pop_front() else {
                return; // closed
            };
            item
        };
        // A draw may be waiting on the slot: it must be filled whatever happens.
        let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)).unwrap_or(None);
        let _ = slot.set(made);
    }
}

/// One thing a game's pipelines are made of.
#[derive(Clone, Debug, PartialEq)]
pub enum Record {
    /// Xenos microcode, the hash the pipelines know it by and the fetches it reads flat.
    Shader {
        pixel: bool,
        hash: u64,
        flat: u32,
        dwords: Vec<u32>,
    },
    Pipeline(PipelineKey),
}

/// "XRPL" and the layout's version: a file of another version is started over.
const HEADER: [u32; 2] = [0x5852_504C, 2];
const SHADER: u32 = 1;
const PIPELINE: u32 = 2;
/// The colour formats by their number in the file.
const COLORS: [wgpu::TextureFormat; 3] = [
    wgpu::TextureFormat::Rgba8Unorm,
    wgpu::TextureFormat::Rgb10a2Unorm,
    wgpu::TextureFormat::Rgba16Float,
];

impl Record {
    /// `[kind, length, words...]`, or `None` for what the file has no number for.
    fn words(&self) -> Option<Vec<u32>> {
        let split = |v: u64| [v as u32, (v >> 32) as u32];
        let (kind, body) = match self {
            Record::Shader {
                pixel,
                hash,
                flat,
                dwords,
            } => {
                let mut b = vec![u32::from(*pixel)];
                b.extend(split(*hash));
                b.push(*flat);
                b.extend(dwords);
                (SHADER, b)
            }
            Record::Pipeline(k) => {
                let color = COLORS.iter().position(|c| *c == k.color)? as u32;
                let mut b = split(k.vs).to_vec();
                b.extend(split(k.ps));
                b.extend([
                    color,
                    k.depth_control,
                    u32::from(k.stencil_mask),
                    k.blend,
                    k.mask,
                    k.faces,
                ]);
                (PIPELINE, b)
            }
        };
        let mut out = vec![kind, body.len() as u32];
        out.extend(body);
        Some(out)
    }

    fn parse(kind: u32, b: &[u32]) -> Option<Self> {
        let join = |lo: u32, hi: u32| u64::from(lo) | u64::from(hi) << 32;
        match (kind, b) {
            (SHADER, [pixel, lo, hi, flat, dwords @ ..]) => Some(Record::Shader {
                pixel: *pixel != 0,
                hash: join(*lo, *hi),
                flat: *flat,
                dwords: dwords.to_vec(),
            }),
            (
                PIPELINE,
                &[
                    v0,
                    v1,
                    p0,
                    p1,
                    color,
                    depth_control,
                    stencil_mask,
                    blend,
                    mask,
                    faces,
                ],
            ) => Some(Record::Pipeline(PipelineKey {
                vs: join(v0, v1),
                ps: join(p0, p1),
                color: *COLORS.get(color as usize)?,
                depth_control,
                stencil_mask: stencil_mask as u16,
                blend,
                mask,
                faces,
            })),
            _ => None,
        }
    }
}

/// The file, open to add to.
pub struct Store(File);

impl Store {
    /// Opens or creates the file: what it holds, up to the first damaged record (the game may
    /// have been closed while writing one), which later records replace.
    pub fn open(path: &Path) -> std::io::Result<(Self, Vec<Record>)> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        let words: Vec<u32> = (bytes.as_chunks::<4>().0.iter())
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        let (mut records, mut good) = (Vec::new(), 0);
        if words.starts_with(&HEADER) {
            good = HEADER.len();
            while let Some(&[kind, len]) = words.get(good..good + 2)
                && let Some(body) = words.get(good + 2..good + 2 + len as usize)
                && let Some(r) = Record::parse(kind, body)
            {
                records.push(r);
                good += 2 + len as usize;
            }
        }
        if good * 4 != bytes.len() {
            file.set_len(good as u64 * 4)?;
            file.seek(SeekFrom::End(0))?;
        }
        let mut store = Self(file);
        if good == 0 {
            store.write(&HEADER)?;
        }
        Ok((store, records))
    }

    /// Adds a record. Failing only costs the next start its compiling again.
    pub fn add(&mut self, r: &Record) {
        if let Some(words) = r.words() {
            let _ = self.write(&words);
        }
    }

    fn write(&mut self, words: &[u32]) -> std::io::Result<()> {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        self.0.write_all(&bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(vs: u64) -> PipelineKey {
        PipelineKey {
            vs,
            ps: 0x1234_5678_9ABC_DEF0,
            color: wgpu::TextureFormat::Rgba16Float,
            depth_control: 0x76,
            stencil_mask: 0xFFFF,
            blend: 0x1_0001,
            mask: 0xF,
            faces: 6,
        }
    }

    #[test]
    fn the_store_gives_back_what_it_was_given_and_drops_a_torn_end() {
        let path = std::env::temp_dir().join(format!("xenrust-store-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let shader = Record::Shader {
            pixel: true,
            hash: 0xFEDC_BA98_7654_3210,
            flat: 4,
            dwords: vec![1, 2, 3],
        };
        let (mut store, records) = Store::open(&path).expect("created");
        assert!(records.is_empty());
        store.add(&shader);
        store.add(&Record::Pipeline(key(7)));
        drop(store);
        let want = [shader, Record::Pipeline(key(7))];
        let (mut store, records) = Store::open(&path).expect("opened");
        assert_eq!(records, want);
        // Half a record at the end.
        store.write(&[PIPELINE, 9, 1, 2]).expect("written");
        drop(store);
        let (mut store, records) = Store::open(&path).expect("opened");
        assert_eq!(records, want);
        store.add(&Record::Pipeline(key(8)));
        drop(store);
        let (_, records) = Store::open(&path).expect("opened");
        assert_eq!(records.len(), 3, "added after the good part");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_pipeline_a_draw_waits_for_goes_before_the_rest() {
        // No worker: the line itself.
        let c = Compiler(Arc::new((Mutex::new(Jobs::default()), Condvar::new())));
        let line = |c: &Compiler| -> Vec<u64> {
            let jobs = c.0.0.lock().unwrap();
            jobs.waiting.iter().map(|(k, ..)| k.vs).collect()
        };
        for vs in [1, 2, 3] {
            c.compile(key(vs), false, Box::new(|| None));
        }
        c.compile(key(4), true, Box::new(|| None));
        assert_eq!(line(&c), [4, 1, 2, 3]);
        c.hurry(&key(3));
        assert_eq!(line(&c), [3, 4, 1, 2]);
    }

    #[test]
    fn a_compile_that_panics_still_answers() {
        let c = Compiler::new();
        let slot = c.compile(key(1), true, Box::new(|| panic!("driver")));
        assert!(slot.wait().is_none());
    }
}

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;

use xenrust_iso::{IsoEntry, Xdvdfs};

/// UbiArt IPK v5 package magic (`0x50EC_12BA` big-endian, used by Just Dance 2015 `*_X360.ipk`).
pub const UBIART_IPK_MAGIC: u32 = 0x50EC_12BA;

/// Parsed header of a UbiArt Engine IPK archive (Step 8).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IpkHeader {
    pub version: u32,
    pub platform: u32,
    pub base_offset: u32,
    pub file_count: u32,
    pub compressed: bool,
}

impl IpkHeader {
    /// Parses the 48-byte big-endian UbiArt IPK v5 header.
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 48 {
            return None;
        }
        let magic = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if magic != UBIART_IPK_MAGIC {
            return None;
        }
        Some(Self {
            version: u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            platform: u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
            base_offset: u32::from_be_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
            file_count: u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]),
            compressed: u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]) != 0,
        })
    }
}

/// Virtual filesystem mounting the Xbox 360 ISO disc image (`game:\`, `d:\`, `\Device\Cdrom0\`)
/// plus optional host directory fallback and symbolic links.
pub struct VirtualFs {
    iso: Option<Mutex<Xdvdfs<File>>>,
    host_game_dir: Option<PathBuf>,
    symlinks: Mutex<BTreeMap<String, String>>,
    /// Host folder holding saved content (`<root>/<title>/<type>/<file_name>/`), if any.
    save_root: Option<PathBuf>,
    /// Content roots (`save:`) that `XamContentCreateEx` opened, mapped to their host folder.
    content_mounts: Mutex<BTreeMap<String, PathBuf>>,
    /// Disc files checked for XCTD compression: their decompressed bytes, or None if plain.
    // shortcut: decompressed files stay in memory for the whole run; evict if titles need GBs.
    xctd: Mutex<BTreeMap<String, Option<std::sync::Arc<Vec<u8>>>>>,
}

impl Default for VirtualFs {
    fn default() -> Self {
        Self::new()
    }
}

impl VirtualFs {
    pub fn new() -> Self {
        let mut symlinks = BTreeMap::new();
        symlinks.insert("\\??\\game:".to_string(), "\\Device\\Cdrom0".to_string());
        symlinks.insert("\\??\\d:".to_string(), "\\Device\\Cdrom0".to_string());
        symlinks.insert("game:".to_string(), "\\Device\\Cdrom0".to_string());
        symlinks.insert("d:".to_string(), "\\Device\\Cdrom0".to_string());
        Self {
            iso: None,
            host_game_dir: None,
            symlinks: Mutex::new(symlinks),
            save_root: None,
            content_mounts: Mutex::new(BTreeMap::new()),
            xctd: Mutex::new(BTreeMap::new()),
        }
    }

    /// The decompressed bytes of an XCTD disc file (Kinect Sports' asset bundles), served in its
    /// place like an uncompressed file (ADR-039); None for any other file.
    fn xctd_data(
        &self,
        iso: &mut Xdvdfs<File>,
        entry: &IsoEntry,
    ) -> Option<std::sync::Arc<Vec<u8>>> {
        let mut cache = self.xctd.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = cache.get(&entry.path) {
            return v.clone();
        }
        let mut head = [0u8; 4];
        let is_xctd = !entry.is_dir
            && iso.read_entry_at(entry, 0, &mut head).ok() == Some(4)
            && u32::from_be_bytes(head) == crate::xctd::MAGIC;
        let data = is_xctd
            .then(|| {
                let mut raw = vec![0u8; entry.size as usize];
                iso.read_entry_at(entry, 0, &mut raw).ok()?;
                let out = crate::xctd::decompress(&raw);
                if out.is_none() {
                    eprintln!(
                        "[vfs] {} is XCTD but does not decode; served as is",
                        entry.path
                    );
                }
                out.map(std::sync::Arc::new)
            })
            .flatten();
        cache.insert(entry.path.clone(), data.clone());
        data
    }

    /// Mounts an Xbox 360 XDVDFS `.iso` file at `\Device\Cdrom0` / `game:\`.
    pub fn mount_iso(&mut self, path: &Path) -> Result<(), xenrust_iso::IsoError> {
        let reader = Xdvdfs::open_file(path)?;
        self.iso = Some(Mutex::new(reader));
        Ok(())
    }

    /// Mounts a host directory as a fallback game root if no `.iso` is mounted.
    pub fn mount_host_dir(&mut self, path: PathBuf) {
        self.host_game_dir = Some(path);
    }

    /// The host path of a disc path in the mounted game folder. `None` when there is no such folder
    /// or the path leads out of it.
    fn host_game_path(&self, disc_path: &str) -> Option<PathBuf> {
        let inside = |c| matches!(c, Component::Normal(_) | Component::CurDir);
        let dir = self.host_game_dir.as_ref()?;
        let path = Path::new(disc_path);
        path.components().all(inside).then(|| dir.join(path))
    }

    /// Saved content goes under `dir` (ADR-024).
    pub fn set_save_root(&mut self, dir: PathBuf) {
        self.save_root = Some(dir);
    }

    pub fn save_root(&self) -> Option<&Path> {
        self.save_root.as_deref()
    }

    /// Makes `<root>:\...` paths open files under the host folder `dir`.
    pub fn mount_content(&self, root: &str, dir: PathBuf) {
        let mut map = self
            .content_mounts
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        map.insert(root.to_ascii_lowercase(), dir);
    }

    pub fn unmount_content(&self, root: &str) {
        let mut map = self
            .content_mounts
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        map.remove(&root.to_ascii_lowercase());
    }

    /// The host path of a guest path under a mounted content root (`save:\savedata`). `None` when
    /// the root is not mounted or the path climbs out of its folder.
    pub fn host_path(&self, guest_path: &str) -> Option<PathBuf> {
        let path = guest_path.strip_prefix("\\??\\").unwrap_or(guest_path);
        let (root, rest) = path.split_once(':')?;
        let map = self
            .content_mounts
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut host = map.get(&root.to_ascii_lowercase())?.clone();
        for part in rest
            .split(['\\', '/'])
            .filter(|p| !p.is_empty() && *p != ".")
        {
            if part == ".." {
                return None;
            }
            host.push(part);
        }
        Some(host)
    }

    pub fn create_symlink(&self, name: &str, target: &str) {
        let mut map = self.symlinks.lock().unwrap_or_else(|e| e.into_inner());
        map.insert(name.to_ascii_lowercase(), target.to_string());
    }

    pub fn delete_symlink(&self, name: &str) -> bool {
        let mut map = self.symlinks.lock().unwrap_or_else(|e| e.into_inner());
        map.remove(&name.to_ascii_lowercase()).is_some()
    }

    pub fn query_symlink(&self, name: &str) -> Option<String> {
        let map = self.symlinks.lock().unwrap_or_else(|e| e.into_inner());
        map.get(&name.to_ascii_lowercase()).cloned()
    }

    /// Resolves an Xbox 360 NT path (e.g. `game:\secure_fat.gf`, `\Device\Cdrom0\default.xex`)
    /// into a normalized relative disc path (`secure_fat.gf`, `default.xex`).
    pub fn resolve_to_disc_path(&self, guest_path: &str) -> String {
        let mut s = guest_path.replace('/', "\\");
        let lower = s.to_ascii_lowercase();
        for prefix in [
            "\\device\\cdrom0\\",
            "\\device\\cdrom0",
            "\\??\\game:\\",
            "\\??\\game:",
            "\\??\\d:\\",
            "\\??\\d:",
            "game:\\",
            "game:",
            "d:\\",
            "d:",
        ] {
            if lower.starts_with(prefix) {
                s = s[prefix.len()..].to_string();
                break;
            }
        }
        s.replace('\\', "/").trim_matches('/').to_string()
    }

    /// Looks up file/directory metadata inside the mounted ISO (or host directory).
    pub fn stat(&self, guest_path: &str) -> Option<(String, bool, u64)> {
        if let Some(host) = self.host_path(guest_path) {
            let meta = std::fs::metadata(&host).ok()?;
            return Some((
                host.to_string_lossy().into_owned(),
                meta.is_dir(),
                meta.len(),
            ));
        }
        let rel = self.resolve_to_disc_path(guest_path);
        if let Some(iso_mtx) = &self.iso {
            let iso = iso_mtx.lock().unwrap_or_else(|e| e.into_inner());
            if rel.is_empty() {
                return Some((rel, true, 0));
            }
            if let Some(entry) = iso.find(&rel).cloned() {
                let mut iso = iso;
                let size = self
                    .xctd_data(&mut iso, &entry)
                    .map_or(entry.size, |d| d.len() as u64);
                return Some((entry.path, entry.is_dir, size));
            }
        }
        let meta = std::fs::metadata(self.host_game_path(&rel)?).ok()?;
        Some((rel, meta.is_dir(), meta.len()))
    }

    /// Lists entry names inside a mounted ISO directory.
    pub fn list_dir(&self, guest_path: &str) -> Vec<String> {
        let rel = self.resolve_to_disc_path(guest_path);
        if let Some(iso_mtx) = &self.iso {
            let iso = iso_mtx.lock().unwrap_or_else(|e| e.into_inner());
            return iso
                .list_dir(&rel)
                .into_iter()
                .map(|e| e.name.clone())
                .collect();
        }
        if let Some(full) = self.host_game_path(&rel)
            && let Ok(rd) = std::fs::read_dir(full)
        {
            return rd
                .flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect();
        }
        Vec::new()
    }

    /// Reads bytes from a mounted disc file starting at `offset`.
    pub fn read_at(&self, disc_path: &str, offset: u64, buf: &mut [u8]) -> Option<usize> {
        if let Some(iso_mtx) = &self.iso {
            let mut iso = iso_mtx.lock().unwrap_or_else(|e| e.into_inner());
            let entry: IsoEntry = iso.find(disc_path)?.clone();
            if let Some(data) = self.xctd_data(&mut iso, &entry) {
                let start = (offset as usize).min(data.len());
                let n = (data.len() - start).min(buf.len());
                buf[..n].copy_from_slice(&data[start..start + n]);
                return Some(n);
            }
            let n = iso.read_entry_at(&entry, offset, buf).ok()?;
            apply_patches(JD2015_DATA_PATCHES, disc_path, offset, &mut buf[..n]);
            return Some(n);
        }
        read_host_at(&self.host_game_path(disc_path)?, offset, buf)
    }
}

/// Bytes of the game's data that XenRust changes as they are read (ADR-025).
pub struct DataPatch {
    /// Disc file, e.g. `Bundle_X360.ipk`.
    pub path: &'static str,
    pub offset: u64,
    /// The bytes there in the edition the patch was made for; other bytes are left alone.
    pub original: &'static [u8],
    pub replacement: &'static [u8],
}

/// Just Dance 2015 (Europe): the online buttons, World Dance Floor on the song list
/// (`coverflow.isc.ckd`) and Uplay on the title screen (`title.isc.ckd`), get a scale of 0.001
/// so they are too small to see or to reach with the hand. A scale of 0 made the hand's hit
/// test pick the hidden button. Each patch is the transform the scene gives the actor after
/// its template path: position, depth, angle, scale. The transform before the actor's name is
/// not the one the screen uses.
pub const JD2015_DATA_PATCHES: &[DataPatch] = &[
    DataPatch {
        path: "Bundle_X360.ipk",
        offset: 0x30_8811,
        original: b"\x44\x20\0\x04\xc3\xb4\0\x05\x3d\xcc\x9d\x9d\0\0\0\0\x3f\x80\0\0\x3f\x80\0\0",
        replacement:
            b"\x44\x20\0\x04\xc3\xb4\0\x05\x3d\xcc\x9d\x9d\0\0\0\0\x3a\x83\x12\x6f\x3a\x83\x12\x6f",
    },
    DataPatch {
        path: "Bundle_X360.ipk",
        offset: 0x30_3656,
        original: b"\xc4\x02\xaf\x65\x43\x95\xbb\xb0\x40\xa0\0\0\0\0\0\0\x3f\0\0\0\x3f\0\0\0",
        replacement:
            b"\xc4\x02\xaf\x65\x43\x95\xbb\xb0\x40\xa0\0\0\0\0\0\0\x3a\x83\x12\x6f\x3a\x83\x12\x6f",
    },
];

/// Applies the `patches` of disc file `path` to `buf`, read from `offset`. A read may hold
/// only part of a patch; that part changes only if it matches the patch's original bytes.
pub fn apply_patches(patches: &[DataPatch], path: &str, offset: u64, buf: &mut [u8]) {
    let path = path.trim_start_matches(['/', '\\']);
    for p in patches.iter().filter(|p| p.path.eq_ignore_ascii_case(path)) {
        let start = p.offset.max(offset);
        let end = (p.offset + p.original.len() as u64).min(offset + buf.len() as u64);
        if start >= end {
            continue;
        }
        let (b, o, n) = (
            (start - offset) as usize,
            (start - p.offset) as usize,
            (end - start) as usize,
        );
        if buf[b..b + n] == p.original[o..o + n] {
            buf[b..b + n].copy_from_slice(&p.replacement[o..o + n]);
        }
    }
}

/// Reads bytes of a host file from `offset`.
pub fn read_host_at(path: &Path, offset: u64, buf: &mut [u8]) -> Option<usize> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = File::open(path).ok()?;
    f.seek(SeekFrom::Start(offset)).ok()?;
    f.read(buf).ok()
}

/// Writes `data` into a host file at `offset`, growing it as needed.
pub fn write_host_at(path: &Path, offset: u64, data: &[u8]) -> std::io::Result<()> {
    use std::io::{Seek, SeekFrom, Write};
    let mut f = std::fs::OpenOptions::new().write(true).open(path)?;
    f.seek(SeekFrom::Start(offset))?;
    f.write_all(data)
}

/// `NtCreateFile` on a host save file: applies the NT create `disposition` (0 supersede, 1 open,
/// 2 create, 3 open if, 4 overwrite, 5 overwrite if). Returns (is a folder, size, the
/// `IO_STATUS_BLOCK` information: 0 superseded, 1 opened, 2 created, 3 overwritten) or an NTSTATUS.
pub fn open_host(path: &Path, disposition: u32, directory: bool) -> Result<(bool, u64, u32), u32> {
    use crate::objects::status;
    let exists = path.exists();
    let created = |_| status::OBJECT_PATH_NOT_FOUND;
    let info = match (disposition, exists) {
        (2, true) => return Err(status::OBJECT_NAME_COLLISION),
        (1 | 4, false) => return Err(status::OBJECT_NAME_NOT_FOUND),
        (1 | 3, true) => 1,
        (0 | 4 | 5, true) => {
            if path.is_file() {
                File::create(path).map_err(created)?;
            }
            if disposition == 0 { 0 } else { 3 }
        }
        (0 | 2 | 3 | 5, false) => {
            if directory {
                std::fs::create_dir(path).map_err(created)?;
            } else {
                File::create(path).map_err(created)?;
            }
            2
        }
        _ => return Err(status::INVALID_PARAMETER),
    };
    let meta = std::fs::metadata(path).map_err(|_| status::OBJECT_PATH_NOT_FOUND)?;
    Ok((meta.is_dir(), meta.len(), info))
}

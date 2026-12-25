//! Xbox 360 XDVDFS ISO disc image reader for XenRust.
//!
//! Supports bare XISO, XGD1, XGD2, and XGD3 Redump images, streaming reads from any
//! `Read + Seek` source without loading multi-gigabyte disc images into RAM.

pub mod stfs;

use std::collections::HashSet;
use std::fmt;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

/// Sector size on Xbox 360 XDVDFS optical media (2 KiB).
pub const SECTOR_SIZE: u64 = 2048;

/// Volume descriptor magic at sector 32 (`offset 0x10000` from partition start).
pub const VOLUME_MAGIC: &[u8; 20] = b"MICROSOFT*XBOX*MEDIA";

/// Maximum accepted directory table size (32 MiB, matching Xenia `DiscImageDevice`).
const MAX_DIR_SIZE: u32 = 32 * 1024 * 1024;
const MAX_DIR_DEPTH: usize = 128;
/// Most memory the directory tables and entries of an image may take together, for a damaged image
/// whose directories share others: room for more than a million entries.
const MAX_TREE_SIZE: usize = 256 * 1024 * 1024;

/// XDVDFS attribute flag marking a directory entry.
pub const ATTR_DIRECTORY: u8 = 0x10;
/// XDVDFS attribute flag marking a read-only entry.
pub const ATTR_READ_ONLY: u8 = 0x01;

/// Candidate XDVDFS partition byte offsets probed in Xenia's exact order.
pub const PARTITION_OFFSETS: [u64; 5] = [
    0x0000_0000, // Bare XDVDFS / rebuilt XISO
    0x0000_FB20, // XGD1 variant
    0x0002_0600, // XGD
    0x0208_0000, // XGD3
    0x0FD9_0000, // XGD2
];

/// Errors returned while opening or reading an Xbox 360 XDVDFS ISO image.
#[derive(Debug)]
pub enum IsoError {
    Io(io::Error),
    NotXdvdfs,
    InvalidVolumeDescriptor(&'static str),
    CorruptDirectory(&'static str),
    EntryNotFound(String),
    NotAFile(String),
}

impl fmt::Display for IsoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "ISO I/O error: {e}"),
            Self::NotXdvdfs => write!(
                f,
                "no XDVDFS volume descriptor found at known partition offsets"
            ),
            Self::InvalidVolumeDescriptor(msg) => {
                write!(f, "invalid XDVDFS volume descriptor: {msg}")
            }
            Self::CorruptDirectory(msg) => write!(f, "corrupt XDVDFS directory tree: {msg}"),
            Self::EntryNotFound(path) => write!(f, "ISO entry not found: {path}"),
            Self::NotAFile(path) => write!(f, "ISO entry is a directory, not a file: {path}"),
        }
    }
}

impl std::error::Error for IsoError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for IsoError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

/// Metadata for one file or directory inside an XDVDFS image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IsoEntry {
    /// Entry filename (decoded from Windows-1252).
    pub name: String,
    /// Full normalized path using `/` separators without a leading slash.
    pub path: String,
    /// Whether this entry is a directory.
    pub is_dir: bool,
    /// Raw attribute flags (always includes `ATTR_READ_ONLY`).
    pub attributes: u8,
    /// Starting sector relative to `partition_offset`.
    pub sector: u32,
    /// Absolute byte offset in the ISO image (`0` for directories).
    pub data_offset: u64,
    /// File size in bytes (for directories, raw directory table byte size).
    pub size: u64,
}

/// Parsed XDVDFS filesystem backed by any seekable reader.
pub struct Xdvdfs<R> {
    reader: R,
    image_size: u64,
    partition_offset: u64,
    root_sector: u32,
    root_size: u32,
    entries: Vec<IsoEntry>,
}

impl Xdvdfs<File> {
    /// Opens an Xbox 360 ISO image from disk and parses its directory tree.
    pub fn open_file(path: &Path) -> Result<Self, IsoError> {
        let file = File::open(path)?;
        Self::open(file)
    }
}

impl<R: Read + Seek> Xdvdfs<R> {
    /// Opens an Xbox 360 ISO image from any seekable reader and parses its directory tree.
    pub fn open(mut reader: R) -> Result<Self, IsoError> {
        let image_size = reader.seek(SeekFrom::End(0))?;

        let mut found = None;
        let mut header_buf = [0u8; 28];
        for &part_off in &PARTITION_OFFSETS {
            let vd_off = part_off.saturating_add(32 * SECTOR_SIZE);
            if vd_off.saturating_add(28) > image_size {
                continue;
            }
            reader.seek(SeekFrom::Start(vd_off))?;
            reader.read_exact(&mut header_buf)?;
            if &header_buf[0..20] == VOLUME_MAGIC {
                let root_sector = u32::from_le_bytes([
                    header_buf[20],
                    header_buf[21],
                    header_buf[22],
                    header_buf[23],
                ]);
                let root_size = u32::from_le_bytes([
                    header_buf[24],
                    header_buf[25],
                    header_buf[26],
                    header_buf[27],
                ]);
                found = Some((part_off, root_sector, root_size));
                break;
            }
        }

        let (partition_offset, root_sector, root_size) = found.ok_or(IsoError::NotXdvdfs)?;
        if !(13..=MAX_DIR_SIZE).contains(&root_size) {
            return Err(IsoError::InvalidVolumeDescriptor(
                "root directory size out of valid bounds",
            ));
        }

        let mut tree = Tree::default();
        read_directory_recursive(
            &mut reader,
            image_size,
            partition_offset,
            root_sector,
            root_size,
            "",
            &mut Vec::new(),
            &mut tree,
        )?;

        Ok(Self {
            reader,
            image_size,
            partition_offset,
            root_sector,
            root_size,
            entries: tree.entries,
        })
    }

    pub const fn image_size(&self) -> u64 {
        self.image_size
    }

    pub const fn partition_offset(&self) -> u64 {
        self.partition_offset
    }

    pub const fn root_sector(&self) -> u32 {
        self.root_sector
    }

    pub const fn root_size(&self) -> u32 {
        self.root_size
    }

    /// Returns all files and directories in the image in in-order traversal order.
    pub fn entries(&self) -> &[IsoEntry] {
        &self.entries
    }

    /// Finds an entry by path (ASCII case-insensitive, accepting `/` or `\` separators).
    pub fn find(&self, path: &str) -> Option<&IsoEntry> {
        let norm = normalize_path(path);
        self.entries
            .iter()
            .find(|e| e.path.eq_ignore_ascii_case(&norm))
    }

    /// Lists direct children of a directory path (`""` or `"/"` for the disc root).
    pub fn list_dir(&self, dir_path: &str) -> Vec<&IsoEntry> {
        let prefix = normalize_path(dir_path);
        self.entries
            .iter()
            .filter(|e| match e.path.rsplit_once('/') {
                Some((parent, _)) => parent.eq_ignore_ascii_case(&prefix),
                None => prefix.is_empty(),
            })
            .collect()
    }

    /// Reads the entire contents of a file entry into memory.
    pub fn read_file(&mut self, path: &str) -> Result<Vec<u8>, IsoError> {
        let entry = self
            .find(path)
            .cloned()
            .ok_or_else(|| IsoError::EntryNotFound(path.to_string()))?;
        if entry.is_dir {
            return Err(IsoError::NotAFile(entry.path));
        }
        let mut buf = vec![0u8; entry.size as usize];
        let mut filled = 0usize;
        while filled < buf.len() {
            let n = self.read_entry_at(&entry, filled as u64, &mut buf[filled..])?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        buf.truncate(filled);
        Ok(buf)
    }

    /// Reads up to `buf.len()` bytes starting at `offset` within `entry`.
    pub fn read_entry_at(
        &mut self,
        entry: &IsoEntry,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<usize, IsoError> {
        if entry.is_dir {
            return Err(IsoError::NotAFile(entry.path.clone()));
        }
        if offset >= entry.size || buf.is_empty() {
            return Ok(0);
        }
        let end = entry
            .data_offset
            .checked_add(entry.size)
            .ok_or(IsoError::CorruptDirectory(
                "file data_offset + size overflow",
            ))?;
        if end > self.image_size {
            return Err(IsoError::CorruptDirectory("file extends past end of image"));
        }
        let available = (entry.size - offset).min(buf.len() as u64) as usize;
        self.reader
            .seek(SeekFrom::Start(entry.data_offset + offset))?;
        self.reader.read_exact(&mut buf[..available])?;
        Ok(available)
    }
}

/// The entries read so far, and the memory they and their directory tables took.
#[derive(Default)]
struct Tree {
    entries: Vec<IsoEntry>,
    size: usize,
}

impl Tree {
    fn take(&mut self, size: usize) -> Result<(), IsoError> {
        self.size += size;
        if self.size > MAX_TREE_SIZE {
            return Err(IsoError::CorruptDirectory("too many entries"));
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn read_directory_recursive<R: Read + Seek>(
    reader: &mut R,
    image_size: u64,
    partition_offset: u64,
    sector: u32,
    dir_size: u32,
    parent_path: &str,
    parents: &mut Vec<u32>,
    out: &mut Tree,
) -> Result<(), IsoError> {
    if dir_size == 0 {
        return Ok(());
    }
    if parents.contains(&sector) {
        return Err(IsoError::CorruptDirectory("directory inside itself"));
    }
    if parents.len() >= MAX_DIR_DEPTH {
        return Err(IsoError::CorruptDirectory("directories nested too deep"));
    }
    if dir_size > MAX_DIR_SIZE {
        return Err(IsoError::CorruptDirectory(
            "subdirectory table exceeds 32 MiB",
        ));
    }
    let dir_off = partition_offset
        .checked_add(u64::from(sector) * SECTOR_SIZE)
        .ok_or(IsoError::CorruptDirectory("directory offset overflow"))?;
    let dir_end = dir_off
        .checked_add(u64::from(dir_size))
        .ok_or(IsoError::CorruptDirectory("directory end overflow"))?;
    if dir_end > image_size {
        return Err(IsoError::CorruptDirectory(
            "directory table extends past end of image",
        ));
    }

    out.take(dir_size as usize)?;
    let mut dir_buf = vec![0u8; dir_size as usize];
    reader.seek(SeekFrom::Start(dir_off))?;
    reader.read_exact(&mut dir_buf)?;

    let mut subdirs: Vec<(String, u32, u32)> = Vec::new();
    walk_bst(&dir_buf, partition_offset, parent_path, out, &mut subdirs)?;

    parents.push(sector);
    for (sub_path, sub_sector, sub_size) in subdirs {
        read_directory_recursive(
            reader,
            image_size,
            partition_offset,
            sub_sector,
            sub_size,
            &sub_path,
            parents,
            out,
        )?;
    }
    parents.pop();

    Ok(())
}

/// The entries of one directory table, a binary tree: left, the node itself, right. Without calling
/// itself: a damaged table can chain thousands of nodes.
fn walk_bst(
    dir_buf: &[u8],
    partition_offset: u64,
    parent_path: &str,
    out: &mut Tree,
    subdirs: &mut Vec<(String, u32, u32)>,
) -> Result<(), IsoError> {
    let mut visited = HashSet::new();
    // Nodes whose left side is being read.
    let mut waiting = Vec::new();
    let mut next = Some(0u16);
    loop {
        while let Some(ordinal) = next {
            if !visited.insert(ordinal) {
                return Err(IsoError::CorruptDirectory("cycle in directory BST"));
            }
            let off = usize::from(ordinal) * 4;
            if off + 14 > dir_buf.len() {
                return Err(IsoError::CorruptDirectory(
                    "directory node offset out of bounds",
                ));
            }
            let node_l = u16::from_le_bytes([dir_buf[off], dir_buf[off + 1]]);
            let node_r = u16::from_le_bytes([dir_buf[off + 2], dir_buf[off + 3]]);
            if ordinal == 0 && node_l == 0xFFFF && node_r == 0xFFFF {
                return Ok(());
            }
            waiting.push((off, node_r));
            next = child(node_l);
        }
        let Some((off, node_r)) = waiting.pop() else {
            return Ok(());
        };

        let sector = u32::from_le_bytes([
            dir_buf[off + 4],
            dir_buf[off + 5],
            dir_buf[off + 6],
            dir_buf[off + 7],
        ]);
        let length = u32::from_le_bytes([
            dir_buf[off + 8],
            dir_buf[off + 9],
            dir_buf[off + 10],
            dir_buf[off + 11],
        ]);
        let raw_attrs = dir_buf[off + 12];
        let name_len = usize::from(dir_buf[off + 13]);
        let name_end = off + 14 + name_len;
        if name_end > dir_buf.len() {
            return Err(IsoError::CorruptDirectory(
                "entry filename extends past directory table",
            ));
        }
        let name = decode_win1252(&dir_buf[off + 14..name_end]);
        let path = if parent_path.is_empty() {
            name.clone()
        } else {
            format!("{parent_path}/{name}")
        };
        let is_dir = (raw_attrs & ATTR_DIRECTORY) != 0;
        let data_offset = if is_dir {
            0
        } else {
            partition_offset.saturating_add(u64::from(sector) * SECTOR_SIZE)
        };

        out.take(size_of::<IsoEntry>() + name.len() + path.len())?;
        out.entries.push(IsoEntry {
            name,
            path: path.clone(),
            is_dir,
            attributes: raw_attrs | ATTR_READ_ONLY,
            sector,
            data_offset,
            size: u64::from(length),
        });

        if is_dir && length != 0 {
            subdirs.push((path, sector, length));
        }

        next = child(node_r);
    }
}

/// A node's left or right ordinal, unless there is none.
fn child(ordinal: u16) -> Option<u16> {
    (ordinal != 0 && ordinal != 0xFFFF).then_some(ordinal)
}

fn normalize_path(path: &str) -> String {
    path.replace('\\', "/").trim_matches('/').to_string()
}

/// Decodes Windows-1252 bytes to UTF-8 (matching Xenia `win1252_to_utf8`).
fn decode_win1252(bytes: &[u8]) -> String {
    const CP1252_80_9F: [char; 32] = [
        '\u{20AC}', '\u{0081}', '\u{201A}', '\u{0192}', '\u{201E}', '\u{2026}', '\u{2020}',
        '\u{2021}', '\u{02C6}', '\u{2030}', '\u{0160}', '\u{2039}', '\u{0152}', '\u{008D}',
        '\u{017D}', '\u{008F}', '\u{0090}', '\u{2018}', '\u{2019}', '\u{201C}', '\u{201D}',
        '\u{2022}', '\u{2013}', '\u{2014}', '\u{02DC}', '\u{2122}', '\u{0161}', '\u{203A}',
        '\u{0153}', '\u{009D}', '\u{017E}', '\u{0178}',
    ];
    let mut s = String::with_capacity(bytes.len());
    for &b in bytes {
        if (0x80..=0x9F).contains(&b) {
            s.push(CP1252_80_9F[(b - 0x80) as usize]);
        } else {
            s.push(char::from(b));
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::path::PathBuf;

    fn append_node(
        buf: &mut Vec<u8>,
        node_l: u16,
        node_r: u16,
        sector: u32,
        length: u32,
        attrs: u8,
        name: &[u8],
    ) -> u16 {
        let ordinal = (buf.len() / 4) as u16;
        buf.extend_from_slice(&node_l.to_le_bytes());
        buf.extend_from_slice(&node_r.to_le_bytes());
        buf.extend_from_slice(&sector.to_le_bytes());
        buf.extend_from_slice(&length.to_le_bytes());
        buf.push(attrs);
        buf.push(name.len() as u8);
        buf.extend_from_slice(name);
        while !buf.len().is_multiple_of(4) {
            buf.push(0xFF);
        }
        ordinal
    }

    #[test]
    fn parses_synthetic_xdvdfs_tree_and_reads_files() {
        // Build a minimal bare XDVDFS image:
        // Sector 32: volume descriptor
        // Sector 33: root directory (3 entries in BST: "media" dir, "alpha.bin" left, "zeta.txt" right)
        // Sector 34: "media" subdir ("café.dat" with CP1252 0xE9)
        // Sector 35: "alpha.bin" content
        // Sector 36: "zeta.txt" content
        // Sector 37: "media/café.dat" content
        let mut image = vec![0u8; 38 * SECTOR_SIZE as usize];

        let alpha_data = b"ALPHA_PAYLOAD_0123456789";
        let zeta_data = b"ZETA";
        let cafe_data = b"CP1252_OK";

        image[35 * 2048..35 * 2048 + alpha_data.len()].copy_from_slice(alpha_data);
        image[36 * 2048..36 * 2048 + zeta_data.len()].copy_from_slice(zeta_data);
        image[37 * 2048..37 * 2048 + cafe_data.len()].copy_from_slice(cafe_data);

        let mut sub_dir = Vec::new();
        append_node(
            &mut sub_dir,
            0,
            0,
            37,
            cafe_data.len() as u32,
            0x01,
            b"caf\xE9.dat",
        );
        image[34 * 2048..34 * 2048 + sub_dir.len()].copy_from_slice(&sub_dir);

        // Root BST: root node at ordinal 0 ("media"), left child at ordinal 5 ("alpha.bin"),
        // right child at ordinal 11 ("zeta.txt").
        let mut root_dir = Vec::new();
        // Placeholder root node (5 dwords = 20 bytes: 14 + 5 = 19 -> padded to 20)
        append_node(
            &mut root_dir,
            5,
            11,
            34,
            sub_dir.len() as u32,
            ATTR_DIRECTORY,
            b"media",
        );
        let l_ord = append_node(
            &mut root_dir,
            0,
            0,
            35,
            alpha_data.len() as u32,
            0,
            b"alpha.bin",
        );
        assert_eq!(l_ord, 5);
        let r_ord = append_node(
            &mut root_dir,
            0,
            0,
            36,
            zeta_data.len() as u32,
            0,
            b"zeta.txt",
        );
        assert_eq!(r_ord, 11);
        image[33 * 2048..33 * 2048 + root_dir.len()].copy_from_slice(&root_dir);

        // Volume descriptor at sector 32
        let vd = 32 * 2048;
        image[vd..vd + 20].copy_from_slice(VOLUME_MAGIC);
        image[vd + 20..vd + 24].copy_from_slice(&33u32.to_le_bytes());
        image[vd + 24..vd + 28].copy_from_slice(&(root_dir.len() as u32).to_le_bytes());

        let mut iso = Xdvdfs::open(Cursor::new(image)).expect("synthetic ISO should open");
        assert_eq!(iso.partition_offset(), 0);
        assert_eq!(iso.entries().len(), 4);

        assert_eq!(iso.read_file("ALPHA.BIN").unwrap(), alpha_data);
        assert_eq!(iso.read_file("\\zeta.txt").unwrap(), zeta_data);
        assert_eq!(iso.read_file("MEDIA\\café.dat").unwrap(), cafe_data);

        // Partial offset read
        let entry = iso.find("alpha.bin").unwrap().clone();
        let mut slice = [0u8; 7];
        let n = iso.read_entry_at(&entry, 6, &mut slice).unwrap();
        assert_eq!(n, 7);
        assert_eq!(&slice, b"PAYLOAD");

        // Direct children listing
        assert_eq!(iso.list_dir("").len(), 3);
        assert_eq!(iso.list_dir("media").len(), 1);
    }

    /// A damaged or made-up image: "loop" is listed in the root and is the root itself.
    #[test]
    fn rejects_a_directory_inside_itself() {
        let mut image = vec![0u8; 34 * SECTOR_SIZE as usize];
        let mut root = Vec::new();
        append_node(&mut root, 0, 0, 33, 20, ATTR_DIRECTORY, b"loop");
        assert_eq!(root.len(), 20);
        image[33 * 2048..33 * 2048 + root.len()].copy_from_slice(&root);
        let vd = 32 * 2048;
        image[vd..vd + 20].copy_from_slice(VOLUME_MAGIC);
        image[vd + 20..vd + 24].copy_from_slice(&33u32.to_le_bytes());
        image[vd + 24..vd + 28].copy_from_slice(&20u32.to_le_bytes());
        assert!(matches!(
            Xdvdfs::open(Cursor::new(image)).err().unwrap(),
            IsoError::CorruptDirectory(_)
        ));
    }

    /// An image whose sectors from 33 on hold these directory tables, the first one as its root.
    fn image_of(tables: &[Vec<u8>]) -> Cursor<Vec<u8>> {
        let mut image = vec![0u8; 33 * SECTOR_SIZE as usize];
        let vd = 32 * SECTOR_SIZE as usize;
        image[vd..vd + 20].copy_from_slice(VOLUME_MAGIC);
        image[vd + 20..vd + 24].copy_from_slice(&33u32.to_le_bytes());
        image[vd + 24..vd + 28].copy_from_slice(&(tables[0].len() as u32).to_le_bytes());
        for table in tables {
            image.extend_from_slice(table);
            image.resize(image.len().next_multiple_of(SECTOR_SIZE as usize), 0);
        }
        Cursor::new(image)
    }

    /// Each entry the right-hand child of the one before it, as many as a table can point to.
    #[test]
    fn a_tree_that_leans_to_one_side_needs_no_deep_stack() {
        let mut root = Vec::new();
        for i in 1..=16_000u16 {
            let next = if i == 16_000 { 0 } else { i * 4 };
            append_node(&mut root, 0, next, 33, 0, 0, &i.to_le_bytes());
        }
        let image = image_of(&[root]);
        let entries = std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(|| Xdvdfs::open(image).unwrap().entries().len())
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(entries, 16_000);
    }

    /// Two entries in each directory, both of them the next one: 2^100 paths.
    #[test]
    fn rejects_directories_that_share_the_next_one_without_end() {
        let tables: Vec<_> = (0..100u32)
            .map(|i| {
                let mut table = Vec::new();
                for (right, name) in [(5, b"left"), (0, b"next")] {
                    append_node(&mut table, 0, right, 34 + i, 40, ATTR_DIRECTORY, name);
                }
                assert_eq!(table.len(), 40);
                table
            })
            .chain([vec![0xFF; 40]])
            .collect();
        assert!(matches!(
            Xdvdfs::open(image_of(&tables)).err().unwrap(),
            IsoError::CorruptDirectory(_)
        ));
    }

    #[test]
    fn rejects_non_xdvdfs_image() {
        let err = Xdvdfs::open(Cursor::new(vec![0u8; 0x20000])).err().unwrap();
        assert!(matches!(err, IsoError::NotXdvdfs));
    }

    fn jd2015_iso_path() -> Option<PathBuf> {
        if let Ok(p) = std::env::var("XENRUST_ISO") {
            let pb = PathBuf::from(p);
            if pb.exists() {
                return Some(pb);
            }
        }
        let default = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../Native-port/Just Dance 2015/iso/Just Dance 2015 (Europe).iso");
        default.exists().then_some(default)
    }

    /// Real-game verification against `Just Dance 2015 (Europe).iso`.
    /// Skips automatically if the user's ISO dump is not present.
    #[test]
    fn jd2015_iso_matches_inventory_and_default_xex() {
        let Some(iso_path) = jd2015_iso_path() else {
            return;
        };
        let mut iso = Xdvdfs::open_file(&iso_path).expect("JD2015 ISO should open");
        assert_eq!(iso.partition_offset(), 0x0208_0000);
        assert_eq!(iso.root_sector(), 475_308);
        assert_eq!(iso.entries().len(), 227);

        let xex_entry = iso.find("default.xex").expect("default.xex must exist");
        assert_eq!(xex_entry.size, 17_580_032);

        let iso_xex_bytes = iso
            .read_file("default.xex")
            .expect("read default.xex from ISO");
        let extracted = iso_path
            .parent()
            .and_then(Path::parent)
            .map(|p| p.join("out/extracted/default.xex"));
        if let Some(ext_path) = extracted.filter(|p| p.exists()) {
            let expected = std::fs::read(&ext_path).expect("read extracted default.xex");
            assert_eq!(iso_xex_bytes.len(), expected.len());
            assert_eq!(iso_xex_bytes, expected);
        }
    }
}

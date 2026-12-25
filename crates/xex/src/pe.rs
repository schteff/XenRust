use crate::error::XexError;
use crate::header::{
    XexHeader, XexVersion, read_be_u16, read_be_u32, read_le_u16, read_le_u32, slice_at,
};

/// Xbox 360 PowerPC big-endian PE machine type (`IMAGE_FILE_MACHINE_POWERPCBE`).
pub const PE_MACHINE_POWERPCBE: u16 = 0x01F2;
/// Xbox 360 PE subsystem (`IMAGE_SUBSYSTEM_XBOX`).
pub const PE_SUBSYSTEM_XBOX: u16 = 14;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeSection {
    pub name: String,
    pub virtual_address: u32,
    pub virtual_size: u32,
    pub raw_offset: u32,
    pub raw_size: u32,
    pub characteristics: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeInfo {
    pub machine: u16,
    pub timestamp: u32,
    pub characteristics: u16,
    pub entry_point_rva: u32,
    pub image_base: u32,
    pub size_of_image: u32,
    pub subsystem: u16,
    pub sections: Vec<PeSection>,
}

impl PeInfo {
    /// Parses and validates an Xbox 360 PowerPC PE header from the expanded image bytes.
    pub fn parse(image: &[u8], load_address: u32) -> Result<Self, XexError> {
        if image.len() < 0x40 {
            return Err(XexError::InvalidPeHeader("image smaller than DOS header"));
        }
        if read_le_u16(image, 0, "e_magic")? != 0x5A4D {
            return Err(XexError::InvalidPeHeader("bad DOS e_magic"));
        }
        let pe_off = read_le_u32(image, 0x3C, "e_lfanew")? as usize;
        if read_le_u32(image, pe_off, "PE signature")? != 0x0000_4550 {
            return Err(XexError::InvalidPeHeader("bad PE signature"));
        }

        let coff = pe_off + 4;
        let machine = read_le_u16(image, coff, "coff.machine")?;
        if machine != PE_MACHINE_POWERPCBE {
            return Err(XexError::InvalidPeHeader(
                "machine is not PowerPCBE (0x01F2)",
            ));
        }
        let num_sections = read_le_u16(image, coff + 2, "coff.number_of_sections")? as usize;
        let timestamp = read_le_u32(image, coff + 4, "coff.time_date_stamp")?;
        let opt_size = read_le_u16(image, coff + 16, "coff.size_of_optional_header")? as usize;
        let characteristics = read_le_u16(image, coff + 18, "coff.characteristics")?;
        if opt_size < 0x60 {
            return Err(XexError::InvalidPeHeader(
                "optional header smaller than PE32 minimum",
            ));
        }

        let opt = coff + 20;
        let opt_magic = read_le_u16(image, opt, "opt.magic")?;
        if opt_magic != 0x010B {
            return Err(XexError::InvalidPeHeader(
                "optional header magic is not PE32 (0x10B)",
            ));
        }
        let entry_point_rva = read_le_u32(image, opt + 0x10, "opt.address_of_entry_point")?;
        let image_base = read_le_u32(image, opt + 0x1C, "opt.image_base")?;
        let size_of_image = read_le_u32(image, opt + 0x38, "opt.size_of_image")?;
        let subsystem = read_le_u16(image, opt + 0x44, "opt.subsystem")?;

        let sec_table = opt + opt_size;
        let mut sections = Vec::with_capacity(num_sections);
        for i in 0..num_sections {
            let s = slice_at(image, sec_table + i * 40, 40, "pe_section")?;
            let name_end = s[..8].iter().position(|&b| b == 0).unwrap_or(8);
            let virtual_size = read_le_u32(s, 8, "sec.virtual_size")?;
            let rva = read_le_u32(s, 12, "sec.virtual_address")?;
            let raw_size = read_le_u32(s, 16, "sec.size_of_raw_data")?;
            let raw_offset = read_le_u32(s, 20, "sec.pointer_to_raw_data")?;
            let sec_chars = read_le_u32(s, 36, "sec.characteristics")?;
            sections.push(PeSection {
                name: String::from_utf8_lossy(&s[..name_end]).into_owned(),
                virtual_address: load_address.wrapping_add(rva),
                virtual_size,
                raw_offset,
                raw_size,
                characteristics: sec_chars,
            });
        }

        Ok(Self {
            machine,
            timestamp,
            characteristics,
            entry_point_rva,
            image_base,
            size_of_image,
            subsystem,
            sections,
        })
    }

    pub fn section(&self, name: &str) -> Option<&PeSection> {
        self.sections.iter().find(|s| s.name == name)
    }
}

/// Whether an import record refers to a data/variable slot or a callable thunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportKind {
    Variable,
    Function,
}

/// A resolved unique import entry from a XEX2 library (combining its variable slot and thunk).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportEntry {
    pub ordinal: u16,
    pub kind: ImportKind,
    /// Guest virtual address of the 32-bit import data slot (type 0 record), if present.
    pub value_address: Option<u32>,
    /// Guest virtual address of the 16-byte PPC call thunk (type 1 record), if present.
    pub thunk_address: Option<u32>,
    /// All raw record addresses in the XEX import table referencing this ordinal.
    pub record_addresses: Vec<u32>,
}

/// An imported module (`xboxkrnl.exe`, `xam.xex`, etc.) and all its resolved imports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportLibrary {
    pub name: String,
    pub id: u32,
    pub version: XexVersion,
    pub version_min: XexVersion,
    pub imports: Vec<ImportEntry>,
}

/// Parses `XEX_HEADER_IMPORT_LIBRARIES` (`0x000103FF`) and decodes every import record from
/// the loaded PE image memory.
pub fn parse_import_libraries(
    xex_bytes: &[u8],
    header: &XexHeader,
    pe_image: &[u8],
) -> Result<Vec<ImportLibrary>, XexError> {
    let Some(off) = header.import_libraries_offset else {
        return Ok(Vec::new());
    };

    let total_size = read_be_u32(xex_bytes, off, "import_libraries.size")? as usize;
    if total_size < 12 {
        return Err(XexError::InvalidImportTable("header smaller than 12 bytes"));
    }
    let section = slice_at(xex_bytes, off, total_size, "import_libraries")?;

    let str_table_size = read_be_u32(section, 4, "string_table.size")? as usize;
    let str_count = read_be_u32(section, 8, "string_table.count")? as usize;
    let str_data = slice_at(section, 12, str_table_size, "import_string_table")?;

    let mut names = Vec::new();
    let mut pos = 0usize;
    while pos < str_data.len() && names.len() < str_count {
        let rel_nul =
            str_data[pos..]
                .iter()
                .position(|&b| b == 0)
                .ok_or(XexError::InvalidImportTable(
                    "unterminated library name string",
                ))?;
        names.push(String::from_utf8_lossy(&str_data[pos..pos + rel_nul]).into_owned());
        pos += rel_nul + 1;
        let rem = pos % 4;
        if rem != 0 {
            pos = pos.saturating_add(4 - rem);
        }
    }

    let base_addr = header.base_address();
    let mut libraries = Vec::new();
    let mut lib_off = 12 + str_table_size;

    while lib_off + 4 <= section.len() {
        let lib_size = read_be_u32(section, lib_off, "import_library.size")? as usize;
        if lib_size == 0 {
            break;
        }
        if lib_size < 0x28 {
            return Err(XexError::InvalidImportTable(
                "library entry smaller than 0x28 bytes",
            ));
        }
        let lib_slice = slice_at(section, lib_off, lib_size, "import_library")?;
        let id = read_be_u32(lib_slice, 0x18, "import_library.id")?;
        let version = XexVersion::new(read_be_u32(lib_slice, 0x1C, "import_library.version")?);
        let version_min =
            XexVersion::new(read_be_u32(lib_slice, 0x20, "import_library.version_min")?);
        let name_index =
            (read_be_u16(lib_slice, 0x24, "import_library.name_index")? & 0xFF) as usize;
        let record_count = read_be_u16(lib_slice, 0x26, "import_library.count")? as usize;

        let name = names
            .get(name_index)
            .cloned()
            .ok_or(XexError::InvalidImportTable(
                "library name_index out of range",
            ))?;

        let records_needed = 0x28usize
            .checked_add(record_count * 4)
            .ok_or(XexError::InvalidImportTable("record count overflow"))?;
        if records_needed > lib_slice.len() {
            return Err(XexError::InvalidImportTable(
                "library record count exceeds entry size",
            ));
        }

        let mut imports: Vec<ImportEntry> = Vec::new();
        for i in 0..record_count {
            let record_addr = read_be_u32(lib_slice, 0x28 + i * 4, "import_record_addr")?;
            let img_off = record_addr
                .checked_sub(base_addr)
                .ok_or(XexError::InvalidImportTable(
                    "import record address below image base",
                ))? as usize;
            let record_value = read_be_u32(pe_image, img_off, "pe_import_record_value")?;
            let record_type = (record_value >> 24) & 0xFF;
            let ordinal = (record_value & 0xFFFF) as u16;

            // Group records with the same ordinal (typically a type-0 variable slot followed by
            // a type-1 function thunk).
            if let Some(existing) = imports.iter_mut().find(|e| e.ordinal == ordinal) {
                existing.record_addresses.push(record_addr);
                if record_type == 1 {
                    existing.kind = ImportKind::Function;
                    existing.thunk_address = Some(record_addr);
                } else if record_type == 0 && existing.value_address.is_none() {
                    existing.value_address = Some(record_addr);
                }
            } else {
                let (kind, value_address, thunk_address) = match record_type {
                    1 => (ImportKind::Function, None, Some(record_addr)),
                    _ => (ImportKind::Variable, Some(record_addr), None),
                };
                imports.push(ImportEntry {
                    ordinal,
                    kind,
                    value_address,
                    thunk_address,
                    record_addresses: vec![record_addr],
                });
            }
        }

        libraries.push(ImportLibrary {
            name,
            id,
            version,
            version_min,
            imports,
        });
        lib_off += lib_size;
    }

    Ok(libraries)
}

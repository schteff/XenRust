use std::collections::{BTreeMap, BTreeSet, VecDeque};

use xenrust_xex::XexImage;

use crate::decode::{Instruction, decode};
use crate::opcode::Opcode;

/// One 8-byte entry from the Xbox 360 `.pdata` unwind table (big-endian).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PdataEntry {
    pub begin_address: u32,
    pub unwind_word: u32,
    /// Prolog instruction count (`unwind_word & 0xFF`).
    pub prolog_len: u8,
    /// Function instruction count (`(unwind_word >> 8) & 0x3F_FFFF`).
    pub function_len: u32,
    /// Whether this function has an exception handler flag (`bit 31`).
    pub has_exception_handler: bool,
}

impl PdataEntry {
    /// End address implied by `begin_address + function_len * 4` (if `function_len > 0`).
    pub const fn end_address(&self) -> Option<u32> {
        if self.function_len == 0 {
            None
        } else {
            self.begin_address.checked_add(self.function_len * 4)
        }
    }
}

/// A discovered jump/switch table feeding an indirect `bctr` branch inside a function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwitchTable {
    /// Address of the `bctr` instruction.
    pub bctr_addr: u32,
    /// Base guest address of the jump table in `.text` or `.rdata`.
    pub table_addr: u32,
    /// Resolved case target addresses within the enclosing function.
    pub targets: Vec<u32>,
}

/// Discovered metadata for a single PowerPC function in `.text`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionInfo {
    pub start: u32,
    pub end: u32,
    pub from_pdata: bool,
    pub is_import_thunk: bool,
    pub direct_calls: Vec<u32>,
    pub switch_tables: Vec<SwitchTable>,
}

/// Complete static function and call-graph analysis of an Xbox 360 XEX2 executable.
#[derive(Debug, Clone)]
pub struct BinaryAnalysis {
    pub text_start: u32,
    pub text_end: u32,
    pub pdata_entries: Vec<PdataEntry>,
    pub functions: BTreeMap<u32, FunctionInfo>,
    pub import_thunks: BTreeMap<u32, (String, u16)>,
}

/// Parses `.pdata` (big-endian 8-byte `RUNTIME_FUNCTION` records) inside `xex`.
pub fn parse_pdata(xex: &XexImage) -> Vec<PdataEntry> {
    let Some(pdata) = xex.section_bytes(".pdata") else {
        return Vec::new();
    };
    let Some(text) = xex.pe_info.section(".text") else {
        return Vec::new();
    };
    let text_start = text.virtual_address;
    let text_end = text_start.saturating_add(text.virtual_size);

    let mut entries = Vec::with_capacity(pdata.len() / 8);
    for chunk in pdata.as_chunks::<8>().0 {
        let begin_address = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let unwind_word = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        if begin_address == 0 {
            break;
        }
        if begin_address < text_start || begin_address >= text_end || (begin_address & 3) != 0 {
            continue;
        }
        let prolog_len = (unwind_word & 0xFF) as u8;
        let function_len = (unwind_word >> 8) & 0x003F_FFFF;
        let has_exception_handler = (unwind_word & 0x8000_0000) != 0;
        entries.push(PdataEntry {
            begin_address,
            unwind_word,
            prolog_len,
            function_len,
            has_exception_handler,
        });
    }
    entries
}

/// Discovers all functions, switch tables, and direct call edges in a loaded `XexImage`.
pub fn analyze_binary(xex: &XexImage) -> BinaryAnalysis {
    let text_sec = xex.pe_info.section(".text");
    let (text_start, text_end) = match text_sec {
        Some(s) => (
            s.virtual_address,
            s.virtual_address.saturating_add(s.virtual_size),
        ),
        None => (0, 0),
    };

    let pdata_entries = parse_pdata(xex);

    let mut import_thunks = BTreeMap::new();
    for lib in &xex.import_libraries {
        for imp in &lib.imports {
            if let Some(thunk) = imp.thunk_address {
                import_thunks.insert(thunk, (lib.name.clone(), imp.ordinal));
            }
        }
    }

    // Seed function starts from .pdata, entry point, import thunks, direct `bl`, and external tail `b`.
    let mut pdata_map: BTreeMap<u32, PdataEntry> = BTreeMap::new();
    let mut pdata_ranges: Vec<(u32, u32)> = Vec::with_capacity(pdata_entries.len());
    let mut seeds: BTreeSet<u32> = BTreeSet::new();

    for &entry in &pdata_entries {
        pdata_map.insert(entry.begin_address, entry);
        seeds.insert(entry.begin_address);
        if let Some(end) = entry.end_address()
            && end > entry.begin_address
            && end <= text_end
        {
            pdata_ranges.push((entry.begin_address, end));
        }
    }
    pdata_ranges.sort_unstable();

    let ep = xex.entry_point();
    if ep >= text_start && ep < text_end {
        seeds.insert(ep);
    }
    for &thunk in import_thunks.keys() {
        if thunk >= text_start && thunk < text_end {
            seeds.insert(thunk);
        }
    }

    // Scan `.text` for `bl` and external tail-call `b` targets to catch helper stubs
    // omitted from `.pdata` (e.g., `__savegprlr_*`, `__restgprlr_*`, thunks, leaf helpers).
    if let Some(text_bytes) = xex.section_bytes(".text") {
        for (idx, word_bytes) in text_bytes.as_chunks::<4>().0.iter().enumerate() {
            let cia = text_start + (idx as u32) * 4;
            let raw = u32::from_be_bytes(*word_bytes);
            let insn = decode(raw);
            if insn.opcode == Opcode::B
                && let Some(target) = insn.branch_target(cia)
                && target >= text_start
                && target < text_end
                && (target & 3) == 0
            {
                if insn.lk() {
                    seeds.insert(target);
                } else {
                    let caller_range = enclosing_pdata_range(&pdata_ranges, cia);
                    let is_external_tail = match caller_range {
                        Some((cs, ce)) => target < cs || target >= ce,
                        None => enclosing_pdata_range(&pdata_ranges, target).is_some(),
                    };
                    if is_external_tail {
                        seeds.insert(target);
                    }
                }
            }
        }
    }

    if let Some(text_bytes) = xex.section_bytes(".text") {
        let data: Vec<&[u8]> = xex
            .pe_info
            .sections
            .iter()
            .filter(|sec| sec.name != ".text")
            .filter_map(|sec| xex.section_bytes(&sec.name))
            .collect();
        seeds.extend(pointer_seeds(&data, text_start, text_bytes, &pdata_ranges));
        leaf_tail_seeds(text_start, text_bytes, &pdata_ranges, &mut seeds);
    }

    // Build ordered boundaries so non-.pdata functions stop cleanly at the next known start,
    // while mid-function entries inside a `.pdata` range (e.g., `__savegprlr_15..31`) compile
    // straight through to the enclosing `.pdata` end.
    let ordered_starts: Vec<u32> = seeds.iter().copied().collect();
    let mut functions = BTreeMap::new();

    for (i, &start) in ordered_starts.iter().enumerate() {
        let next_start = ordered_starts.get(i + 1).copied().unwrap_or(text_end);
        let is_import_thunk = import_thunks.contains_key(&start);

        if is_import_thunk {
            functions.insert(
                start,
                FunctionInfo {
                    start,
                    end: (start + 16).min(next_start),
                    from_pdata: pdata_map.contains_key(&start),
                    is_import_thunk: true,
                    direct_calls: Vec::new(),
                    switch_tables: Vec::new(),
                },
            );
            continue;
        }

        let pdata_end = pdata_map
            .get(&start)
            .and_then(PdataEntry::end_address)
            .filter(|&e| e > start && e <= text_end);

        let enclosing_end = enclosing_pdata_range(&pdata_ranges, start)
            .map(|(_, e)| e)
            .filter(|&e| e > start && e <= text_end);

        let hard_limit = match (pdata_end, enclosing_end) {
            (Some(pe), _) => pe,
            (None, Some(ee)) => ee,
            (None, None) => next_start,
        };

        let (end, direct_calls, switch_tables) = scan_function_cfg(
            xex,
            start,
            hard_limit,
            pdata_end.or(enclosing_end),
            text_start,
            text_end,
        );

        functions.insert(
            start,
            FunctionInfo {
                start,
                end,
                from_pdata: pdata_map.contains_key(&start),
                is_import_thunk: false,
                direct_calls,
                switch_tables,
            },
        );
    }

    BinaryAnalysis {
        text_start,
        text_end,
        pdata_entries,
        functions,
        import_thunks,
    }
}

/// Finds the enclosing `.pdata` `[begin, end)` range containing `addr`, if any.
/// Function starts that only function pointers reach (vtables, callback tables), which `.pdata`
/// and `bl` miss: aligned data words, and addresses code builds with `lis` then `addi` or `ori`,
/// that point into `.text` outside every `.pdata` function, right after code that cannot fall
/// through (an unconditional branch or zero padding).
fn pointer_seeds(
    data: &[&[u8]],
    text_start: u32,
    text: &[u8],
    pdata_ranges: &[(u32, u32)],
) -> BTreeSet<u32> {
    let words = text.as_chunks::<4>().0;
    let text_end = text_start.saturating_add(words.len() as u32 * 4);
    // `lis` value of each register and where it was set. Compilers hoist the `lis` of a table
    // fill to the top of the function, so an `addi`/`ori` up to 512 words on still uses it.
    // Short of registers, compilers spill those values to the stack and reload them, so the
    // values follow `stw`/`lwz` through stack slots too.
    let mut lis: [Option<(u32, usize)>; 32] = [None; 32];
    let mut stack: BTreeMap<i16, (u32, usize)> = BTreeMap::new();
    let mut built = Vec::new();
    for (i, w) in words.iter().enumerate() {
        let insn = decode(u32::from_be_bytes(*w));
        let (src, low): (u8, fn(u32, Instruction) -> u32) = match insn.opcode {
            Opcode::Addis if insn.ra() == 0 => {
                lis[usize::from(insn.rt())] = Some((u32::from(insn.uimm()) << 16, i));
                continue;
            }
            Opcode::Stw if insn.ra() == 1 => {
                match lis[usize::from(insn.rt())] {
                    Some(v) => stack.insert(insn.simm(), v),
                    None => stack.remove(&insn.simm()),
                };
                continue;
            }
            Opcode::Lwz => {
                let slot = (insn.ra() == 1).then(|| stack.get(&insn.simm()).copied());
                lis[usize::from(insn.rt())] = slot.flatten();
                continue;
            }
            Opcode::Addi => (insn.ra(), |hi, x| hi.wrapping_add(x.simm() as i32 as u32)),
            // `ori rA, rS, UIMM`: the source sits where `addi` keeps its target.
            Opcode::Ori => (insn.rt(), |hi, x| hi | u32::from(x.uimm())),
            _ => continue,
        };
        if let Some((hi, at)) = lis[usize::from(src)]
            && src != 0
            && i - at <= 512
        {
            built.push(low(hi, insn));
        }
        // `addi r11, r11, lo` leaves r11 holding the full address, not the `lis` value.
        let dest = if insn.opcode == Opcode::Ori {
            insn.ra()
        } else {
            insn.rt()
        };
        lis[usize::from(dest)] = None;
    }
    let ends_code = |t: u32| {
        let i = ((t - text_start) / 4) as usize;
        let (w, here) = (
            u32::from_be_bytes(words[i - 1]),
            u32::from_be_bytes(words[i]),
        );
        // An address of code right after a `bctr` is that switch's table, not a function.
        let is_table = w == 0x4E80_0420 && here & 3 == 0 && (text_start..text_end).contains(&here);
        !is_table && (w == 0 || decode(w).is_unconditional_terminator())
    };
    data.iter()
        .flat_map(|d| d.as_chunks::<4>().0.iter().map(|w| u32::from_be_bytes(*w)))
        .chain(built)
        .filter(|&t| t > text_start && t < text_end && t & 3 == 0)
        .filter(|&t| enclosing_pdata_range(pdata_ranges, t).is_none() && ends_code(t))
        .collect()
}

/// Function starts that only the tail call of a function outside `.pdata` reaches, when they are
/// not in `.pdata` either: small helpers that hand over to each other. Added to `seeds`.
fn leaf_tail_seeds(
    text_start: u32,
    text: &[u8],
    pdata_ranges: &[(u32, u32)],
    seeds: &mut BTreeSet<u32>,
) {
    let words = text.as_chunks::<4>().0;
    let text_end = text_start.saturating_add(words.len() as u32 * 4);
    let branches: Vec<(u32, u32)> = (words.iter().enumerate())
        .filter_map(|(i, w)| {
            let (cia, insn) = (text_start + i as u32 * 4, decode(u32::from_be_bytes(*w)));
            let target = insn.branch_target(cia)?;
            let outside = |a| enclosing_pdata_range(pdata_ranges, a).is_none();
            (insn.opcode == Opcode::B
                && !insn.lk()
                && (text_start..text_end).contains(&target)
                && outside(cia)
                && outside(target))
            .then_some((cia, target))
        })
        .collect();
    // Each new start may make more branches leave their function.
    loop {
        let new: Vec<u32> = (branches.iter())
            .filter(|&&(cia, target)| {
                let start = seeds.range(..=cia).next_back();
                let next = seeds.range(cia + 1..).next();
                !seeds.contains(&target)
                    && (start.is_some_and(|&s| target < s) || next.is_some_and(|&n| target > n))
            })
            .map(|&(_, target)| target)
            .collect();
        if new.is_empty() {
            return;
        }
        seeds.extend(new);
    }
}

fn enclosing_pdata_range(sorted_ranges: &[(u32, u32)], addr: u32) -> Option<(u32, u32)> {
    let idx = sorted_ranges.partition_point(|&(s, _)| s <= addr);
    if idx == 0 {
        return None;
    }
    let (s, e) = sorted_ranges[idx - 1];
    if addr >= s && addr < e {
        Some((s, e))
    } else {
        None
    }
}

/// Reads a single 32-bit big-endian word at `guest_addr` from `xex`.
pub fn read_guest_u32(xex: &XexImage, guest_addr: u32) -> Option<u32> {
    let s = xex.guest_slice(guest_addr, 4)?;
    Some(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

fn scan_function_cfg(
    xex: &XexImage,
    start: u32,
    hard_limit: u32,
    pdata_end: Option<u32>,
    text_start: u32,
    text_end: u32,
) -> (u32, Vec<u32>, Vec<SwitchTable>) {
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    let mut direct_calls = BTreeSet::new();
    let mut switch_tables = Vec::new();
    let mut max_end = pdata_end.unwrap_or(start + 4);

    queue.push_back(start);

    while let Some(mut pc) = queue.pop_front() {
        while pc >= start && pc < hard_limit {
            if !visited.insert(pc) {
                break;
            }
            let Some(raw) = read_guest_u32(xex, pc) else {
                break;
            };
            if raw == 0 {
                break;
            }
            let insn = decode(raw);
            max_end = max_end.max(pc + 4);

            match insn.opcode {
                Opcode::B => {
                    if let Some(target) = insn.branch_target(pc) {
                        if insn.lk() {
                            if target >= text_start && target < text_end {
                                direct_calls.insert(target);
                            }
                        } else {
                            // Internal branch vs tail call
                            if target >= start && target < hard_limit {
                                queue.push_back(target);
                            } else if target >= text_start && target < text_end {
                                direct_calls.insert(target);
                            }
                            break;
                        }
                    }
                }
                Opcode::Bc => {
                    if let Some(target) = insn.branch_target(pc) {
                        if insn.lk() {
                            if target >= text_start && target < text_end {
                                direct_calls.insert(target);
                            }
                        } else if target >= start && target < hard_limit {
                            queue.push_back(target);
                        }
                    }
                    if insn.is_unconditional_terminator() {
                        break;
                    }
                }
                Opcode::Bclr => {
                    if insn.is_unconditional_terminator() {
                        break;
                    }
                }
                Opcode::Bcctr if !insn.lk() && insn.is_unconditional_bo() => {
                    if let Some(sw) =
                        detect_switch_table(|a, n| xex.guest_slice(a, n), pc, start, hard_limit)
                    {
                        for &t in &sw.targets {
                            if t >= start && t < hard_limit {
                                queue.push_back(t);
                            }
                        }
                        switch_tables.push(sw);
                    }
                    break;
                }
                _ => {}
            }

            pc = pc.wrapping_add(4);
        }
    }

    let end = pdata_end.unwrap_or(max_end).min(text_end);
    (end, direct_calls.into_iter().collect(), switch_tables)
}

/// Detects standard Xbox 360 MSVC switch jump tables feeding a `bctr` instruction.
///
/// Looks backward up to 24 instructions for the classic pattern:
///   cmplwi rIdx, max_case
///   bgt    default
///   lis    rBase, hi(table)
///   addi   rBase, rBase, lo(table)   (or ori)
///   ...
///   lbzx / lhzx / lwzx rOff, rBase, rIdx   (or word table of absolute addresses)
///   [slwi  rOff, rOff, 2]
///   [add   rDest, rBase2, rOff]
///   mtctr  rDest
///   bctr
fn detect_switch_table<'a>(
    slice: impl Fn(u32, usize) -> Option<&'a [u8]>,
    bctr_addr: u32,
    func_start: u32,
    func_limit: u32,
) -> Option<SwitchTable> {
    let win_start = bctr_addr.saturating_sub(24 * 4).max(func_start);
    let mut insns = Vec::new();
    let mut pc = win_start;
    while pc < bctr_addr {
        let raw = slice(pc, 4)?.first_chunk::<4>()?;
        insns.push((pc, decode(u32::from_be_bytes(*raw))));
        pc += 4;
    }

    // Track `lis` + `addi`/`ori` constant address loads per register, plus `cmpli` bound.
    let mut reg_hi: [Option<u32>; 32] = [None; 32];
    let mut reg_addr: [Option<u32>; 32] = [None; 32];
    let mut case_bound: Option<usize> = None;
    // The table's address and the base its offsets are from, as they are when used: the same
    // register often holds both, one after the other.
    let mut load: Option<(Opcode, u32)> = None;
    let mut shift_left: u32 = 0;
    let mut add_base: Option<u32> = None;
    let mut mtctr_src: Option<u8> = None;

    for &(_, insn) in &insns {
        match insn.opcode {
            Opcode::Cmpli => {
                // `cmplwi rX, N` has N + 1 cases (0..=N) when followed by `bgt`
                let n = usize::from(insn.uimm());
                if (1..=1024).contains(&n) {
                    case_bound = Some(n + 1);
                }
            }
            Opcode::Addis if insn.ra() == 0 => {
                let rt = usize::from(insn.rt());
                let hi = (insn.uimm() as u32) << 16;
                reg_hi[rt] = Some(hi);
                reg_addr[rt] = Some(hi);
            }
            Opcode::Addi if insn.ra() != 0 => {
                let ra = usize::from(insn.ra());
                let rt = usize::from(insn.rt());
                if let Some(hi) = reg_hi[ra] {
                    reg_addr[rt] = Some(hi.wrapping_add(insn.simm() as i32 as u32));
                }
            }
            Opcode::Ori => {
                let rs = usize::from(insn.rt());
                let ra = usize::from(insn.ra());
                if let Some(hi) = reg_hi[rs] {
                    reg_addr[ra] = Some(hi | u32::from(insn.uimm()));
                }
            }
            Opcode::Lbzx | Opcode::Lhzx | Opcode::Lwzx => {
                // Base register is whichever of ra/rb holds a resolved address
                let ra = insn.ra();
                let rb = insn.rb();
                if let Some(table) = reg_addr[usize::from(ra)].or(reg_addr[usize::from(rb)]) {
                    load = Some((insn.opcode, table));
                    // A shift before the load scaled the index, not the offset loaded.
                    (shift_left, add_base) = (0, None);
                }
            }
            Opcode::Rlwinm => {
                // `slwi rD, rS, sh` => ME = 31 - sh, MB = 0
                let sh = u32::from(insn.rb());
                if insn.fc() == 0 && u32::from(insn.me()) == 31u32.saturating_sub(sh) && sh <= 4 {
                    shift_left = sh;
                }
            }
            Opcode::Add => {
                let ra = insn.ra();
                let rb = insn.rb();
                if let Some(base) = reg_addr[usize::from(ra)].or(reg_addr[usize::from(rb)]) {
                    add_base = Some(base);
                }
            }
            Opcode::Mtspr if insn.spr() == 9 => {
                mtctr_src = Some(insn.rt());
            }
            _ => {}
        }
    }

    let _ = mtctr_src?;
    let (load_op, table_addr) = load?;
    if load_op == Opcode::Lwzx && add_base.is_none() && table_addr == bctr_addr + 4 {
        // Addresses right after the `bctr` end where the first case starts, so they need no
        // `cmplwi`: zlib's inflate checks the range once, far above its loop.
        let mut targets = Vec::new();
        let (mut at, mut first_case) = (table_addr, func_limit);
        while at < first_case {
            let target = u32::from_be_bytes(*slice(at, 4)?.first_chunk::<4>()?);
            if target < func_start || target >= func_limit || (target & 3) != 0 {
                break;
            }
            if target > at {
                first_case = first_case.min(target);
            }
            targets.push(target);
            at += 4;
        }
        return (!targets.is_empty()).then_some(SwitchTable {
            bctr_addr,
            table_addr,
            targets,
        });
    }
    let count = case_bound?;

    let mut targets = Vec::with_capacity(count);
    match load_op {
        Opcode::Lwzx => {
            let bytes = slice(table_addr, count * 4)?;
            let base = add_base;
            for chunk in bytes.as_chunks::<4>().0 {
                let val = u32::from_be_bytes(*chunk);
                let target = match base {
                    Some(b) => b.wrapping_add(val << shift_left),
                    None => val,
                };
                if target < func_start || target >= func_limit || (target & 3) != 0 {
                    return None;
                }
                targets.push(target);
            }
        }
        Opcode::Lhzx => {
            let base = add_base?;
            let bytes = slice(table_addr, count * 2)?;
            for chunk in bytes.as_chunks::<2>().0 {
                let off = u32::from(u16::from_be_bytes(*chunk)) << shift_left;
                let target = base.wrapping_add(off);
                if target < func_start || target >= func_limit || (target & 3) != 0 {
                    return None;
                }
                targets.push(target);
            }
        }
        Opcode::Lbzx => {
            let base = add_base?;
            let bytes = slice(table_addr, count)?;
            for &b in bytes {
                let off = u32::from(b) << shift_left;
                let target = base.wrapping_add(off);
                if target < func_start || target >= func_limit || (target & 3) != 0 {
                    return None;
                }
                targets.push(target);
            }
        }
        _ => return None,
    }

    if targets.is_empty() {
        return None;
    }

    Some(SwitchTable {
        bctr_addr,
        table_addr,
        targets,
    })
}

/// Finds the guest virtual address of an ASCII string inside `.rdata` (or anywhere in PE image).
pub fn find_ascii_string(xex: &XexImage, needle: &[u8]) -> Option<u32> {
    let sec = xex.pe_info.section(".rdata")?;
    let data = xex.section_bytes(".rdata")?;
    let pos = data.windows(needle.len()).position(|w| w == needle)?;
    Some(sec.virtual_address + pos as u32)
}

/// Scans all discovered functions for `lis` + `addi`/`ori` constant references to any target VA
/// in `targets`, returning `target_va -> Vec<function_start>`.
pub fn find_address_xrefs(
    xex: &XexImage,
    analysis: &BinaryAnalysis,
    targets: &BTreeSet<u32>,
) -> BTreeMap<u32, Vec<u32>> {
    let mut out: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    if targets.is_empty() {
        return BTreeMap::new();
    }

    // Precompute matching upper halves (accounting for signed low-half adjustment in `addi`).
    let mut hi_candidates: BTreeSet<u16> = BTreeSet::new();
    for &addr in targets {
        let hi_or = (addr >> 16) as u16;
        let lo = (addr & 0xFFFF) as u16;
        let hi_add = if lo >= 0x8000 {
            hi_or.wrapping_add(1)
        } else {
            hi_or
        };
        hi_candidates.insert(hi_or);
        hi_candidates.insert(hi_add);
    }

    for (&func_start, func) in &analysis.functions {
        if func.is_import_thunk {
            continue;
        }
        let mut reg_hi: [Option<u32>; 32] = [None; 32];
        let mut pc = func.start;
        while pc < func.end {
            let Some(raw) = read_guest_u32(xex, pc) else {
                break;
            };
            let insn = decode(raw);
            match insn.opcode {
                Opcode::Addis if insn.ra() == 0 => {
                    let hi16 = insn.uimm();
                    if hi_candidates.contains(&hi16) {
                        reg_hi[usize::from(insn.rt())] = Some(u32::from(hi16) << 16);
                    } else {
                        reg_hi[usize::from(insn.rt())] = None;
                    }
                }
                Opcode::Addi if insn.ra() != 0 => {
                    if let Some(hi) = reg_hi[usize::from(insn.ra())] {
                        let addr = hi.wrapping_add(insn.simm() as i32 as u32);
                        if targets.contains(&addr) {
                            out.entry(addr).or_default().insert(func_start);
                        }
                    }
                    if insn.rt() != insn.ra() {
                        reg_hi[usize::from(insn.rt())] = None;
                    }
                }
                Opcode::Ori => {
                    // `ori rA, rS, uimm` (note: in PowerPC D-form logical, rS is bits 6..10 = rt(), rA is bits 11..15 = ra())
                    if let Some(hi) = reg_hi[usize::from(insn.rt())] {
                        let addr = hi | u32::from(insn.uimm());
                        if targets.contains(&addr) {
                            out.entry(addr).or_default().insert(func_start);
                        }
                    }
                    if insn.ra() != insn.rt() {
                        reg_hi[usize::from(insn.ra())] = None;
                    }
                }
                Opcode::B | Opcode::Bc | Opcode::Bclr | Opcode::Bcctr => {
                    // Reset across basic block boundaries when linking/returning.
                    if insn.lk() || insn.is_unconditional_terminator() {
                        reg_hi = [None; 32];
                    }
                }
                _ => {}
            }
            pc += 4;
        }
    }

    out.into_iter()
        .map(|(k, v)| (k, v.into_iter().collect()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_switch_that_reuses_its_table_register_for_the_base_is_found() {
        // Kinect Sports 0x826CC36C: the index is scaled before the load, and r12 holds the
        // table, then the base the offsets are from.
        let text: Vec<u8> = [
            0x2B0B_0002u32, // 0x00 cmplwi cr6, r11, 2
            0x4199_0038,    // 0x04 bgt cr6, 0x3C
            0x3D80_8200,    // 0x08 lis r12, 0x8200
            0x5560_083C,    // 0x0C slwi r0, r11, 1
            0x398C_1000,    // 0x10 addi r12, r12, 0x1000
            0x7C0C_022E,    // 0x14 lhzx r0, r12, r0
            0x3D80_8200,    // 0x18 lis r12, 0x8200
            0x398C_0030,    // 0x1C addi r12, r12, 0x30
            0x6000_0000,    // 0x20 nop
            0x7D8C_0214,    // 0x24 add r12, r12, r0
            0x7D89_03A6,    // 0x28 mtctr r12
            0x4E80_0420,    // 0x2C bctr
            0x6000_0000,
            0x6000_0000,
            0x6000_0000,
            0x4E80_0020, // 0x3C blr
        ]
        .iter()
        .flat_map(|w| w.to_be_bytes())
        .collect();
        let table = [0u8, 0, 0, 8, 0, 4];
        let slice = |a: u32, n: usize| {
            let (from, at) = if a >= 0x8200_1000 {
                (&table[..], a - 0x8200_1000)
            } else {
                (&text[..], a - 0x8200_0000)
            };
            from.get(at as usize..at as usize + n)
        };
        let sw = detect_switch_table(slice, 0x8200_002C, 0x8200_0000, 0x8200_0040).expect("switch");
        assert_eq!(sw.table_addr, 0x8200_1000);
        assert_eq!(sw.targets, [0x8200_0030, 0x8200_0038, 0x8200_0034]);
    }

    #[test]
    fn a_switch_whose_addresses_follow_its_bctr_needs_no_bound_and_starts_no_function() {
        // Just Dance 2015: zlib's inflate checks the range 80 instructions before the `bctr`, and
        // 35 functions outside `.pdata` were cut at such a table, taken for the next function.
        let text: Vec<u8> = [
            0x2B06_0002u32, // 0x00 cmplwi cr6, r6, 2
            0x4199_0028,    // 0x04 bgt cr6, 0x2C
            0x3D80_8200,    // 0x08 lis r12, 0x8200
            0x54C0_103A,    // 0x0C slwi r0, r6, 2
            0x398C_0020,    // 0x10 addi r12, r12, 0x20
            0x7C0C_002E,    // 0x14 lwzx r0, r12, r0
            0x7C09_03A6,    // 0x18 mtctr r0
            0x4E80_0420,    // 0x1C bctr
            0x8200_0030,    // 0x20 the table: 0x30, 0x2C, 0x30
            0x8200_002C,
            0x8200_0030,
            0x4E80_0020, // 0x2C blr
            0x4E80_0020, // 0x30 blr
            0x4E80_0020, // 0x34 blr: another function
        ]
        .iter()
        .flat_map(|w| w.to_be_bytes())
        .collect();
        let slice = |a: u32, n: usize| {
            let at = (a - 0x8200_0000) as usize;
            // The bound is out of the window.
            (at >= 8).then(|| text.get(at..at + n)).flatten()
        };
        let sw = detect_switch_table(slice, 0x8200_001C, 0x8200_0008, 0x8200_0034).expect("switch");
        assert_eq!(sw.table_addr, 0x8200_0020);
        assert_eq!(sw.targets, [0x8200_0030, 0x8200_002C, 0x8200_0030]);
        assert!(pointer_seeds(&[], 0x8200_0000, &text, &[]).is_empty());
    }

    #[test]
    fn a_leaf_function_reached_only_by_another_leaf_s_tail_call_is_found() {
        let text: Vec<u8> = [
            0x3863_00A4u32, // 0x00 addi r3, r3, 0xA4: a known leaf
            0x4800_000C,    // 0x04 b 0x10
            0x3860_0001,    // 0x08 li r3, 1: another known leaf
            0x4E80_0020,    // 0x0C blr
            0x3860_0002,    // 0x10 li r3, 2
            0x4082_0008,    // 0x14 bne 0x1C
            0x4800_0008,    // 0x18 b 0x20, inside the function
            0x3860_0003,    // 0x1C li r3, 3
            0x4E80_0020,    // 0x20 blr
        ]
        .iter()
        .flat_map(|w| w.to_be_bytes())
        .collect();
        let mut seeds = BTreeSet::from([0x8200_0000, 0x8200_0008]);
        leaf_tail_seeds(0x8200_0000, &text, &[], &mut seeds);
        assert!(seeds.iter().eq(&[0x8200_0000, 0x8200_0008, 0x8200_0010]));
    }

    #[test]
    fn data_pointers_seed_functions_that_only_tables_reach() {
        let text: Vec<u8> = [
            0x4E80_0020u32, // 0x00 blr
            0x7C64_1B78,    // 0x04 mr r4, r3: starts after blr
            0x4800_0010,    // 0x08 b
            0x3860_0001,    // 0x0C li r3, 1: starts after b
            0x3860_0002,    // 0x10 li r3, 2: inside a .pdata function
            0x4E80_0420,    // 0x14 bctr
            0x0000_0000,    // 0x18 padding
            0x3860_0003,    // 0x1C li r3, 3: starts after padding
        ]
        .iter()
        .flat_map(|w| w.to_be_bytes())
        .collect();
        let data: Vec<u8> = [
            0x8200_0004u32,
            0x8200_000C,
            0x8200_0008, // after `mr`, mid-code
            0x8200_0010, // inside .pdata
            0x8200_0006, // unaligned
            0x9000_0000, // outside .text
            0x8200_001C,
            0x8200_0004, // twice
        ]
        .iter()
        .flat_map(|w| w.to_be_bytes())
        .collect();
        let seeds = pointer_seeds(&[&data], 0x8200_0000, &text, &[(0x8200_0010, 0x8200_0018)]);
        assert_eq!(
            seeds.into_iter().collect::<Vec<_>>(),
            [0x8200_0004, 0x8200_000C, 0x8200_001C]
        );
    }

    #[test]
    fn addresses_built_with_lis_seed_functions_too() {
        let text: Vec<u8> = [
            0x4E80_0020u32, // 0x00 blr
            0x3860_0003,    // 0x04 li r3, 3
            0x3D60_8200,    // 0x08 lis r11, 0x8200
            0x394B_0004,    // 0x0C addi r10, r11, 4: 0x8200_0004
            0x4E80_0020,    // 0x10 blr
            0x7C64_1B78,    // 0x14 mr r4, r3
            0x3D20_8200,    // 0x18 lis r9, 0x8200
            0x6129_0014,    // 0x1C ori r9, r9, 0x14: 0x8200_0014
            0x3D00_8200,    // 0x20 lis r8, 0x8200
            0x3908_0010,    // 0x24 addi r8, r8, 0x10: after `addi`, mid-code
            0x4E80_0020,    // 0x28 blr
            0x3860_0004,    // 0x2C li r3, 4
            0x3CE0_8200,    // 0x30 lis r7, 0x8200, hoisted far above its use
        ]
        .into_iter()
        .chain([0x6000_0000; 40]) // nop
        .chain([0x38C7_002C]) // addi r6, r7, 0x2C: 0x8200_002C
        .chain([
            0x4E80_0020, // 0xD8 blr
            0x3860_0005, // 0xDC li r3, 5
            0x3CC0_8200, // lis r6, 0x8200
            0x90C1_FF00, // stw r6, -0x100(r1): spilled
            0x38C9_0004, // addi r6, r9, 4: r6 reused
            0x80C1_FF00, // lwz r6, -0x100(r1): reloaded
            0x3926_00DC, // addi r9, r6, 0xDC: 0x8200_00DC
        ])
        .flat_map(u32::to_be_bytes)
        .collect();
        let seeds = pointer_seeds(&[], 0x8200_0000, &text, &[]);
        assert_eq!(
            seeds.into_iter().collect::<Vec<_>>(),
            [0x8200_0004, 0x8200_0014, 0x8200_002C, 0x8200_00DC]
        );
    }
}

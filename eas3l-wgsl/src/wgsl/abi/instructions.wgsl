
fn getInstructionEntry(idx: i32) -> InstructionEntry {
    return instrDataFlat.entries[chainInstrStart + u32(idx)];
}

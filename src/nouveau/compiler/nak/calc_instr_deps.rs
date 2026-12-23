// Copyright © 2022 Collabora, Ltd.
// SPDX-License-Identifier: MIT

use crate::api::{GetDebugFlags, DEBUG};
use crate::ir::*;
use crate::opt_instr_sched_common::{
    estimate_block_weight, estimate_variable_latency, is_tex_read,
    TEX_WAIT_CYCLES,
};
use crate::reg_tracker::{RegRefIterable, RegTracker, SparseRegTracker};

use compiler::dataflow::{BackwardDataflow, ForwardDataflow};
use rustc_hash::{FxHashMap, FxHashSet};
use std::cell::LazyCell;
use std::cmp::{max, min};
use std::hash::Hash;
use std::ops::Range;
use std::slice;

#[derive(Clone)]
enum RegUse<T: Clone> {
    None,
    Write(T),
    Reads(Vec<T>),
}

impl<T: Clone> RegUse<T> {
    pub fn deps(&self) -> &[T] {
        match self {
            RegUse::None => &[],
            RegUse::Write(dep) => slice::from_ref(dep),
            RegUse::Reads(deps) => &deps[..],
        }
    }

    pub fn clear(&mut self) -> Self {
        std::mem::replace(self, RegUse::None)
    }

    pub fn clear_write(&mut self) -> Self {
        if matches!(self, RegUse::Write(_)) {
            std::mem::replace(self, RegUse::None)
        } else {
            RegUse::None
        }
    }

    pub fn add_read(&mut self, dep: T) -> Self {
        match self {
            RegUse::None => {
                *self = RegUse::Reads(vec![dep]);
                RegUse::None
            }
            RegUse::Write(_) => {
                std::mem::replace(self, RegUse::Reads(vec![dep]))
            }
            RegUse::Reads(reads) => {
                reads.push(dep);
                RegUse::None
            }
        }
    }

    pub fn set_write(&mut self, dep: T) -> Self {
        std::mem::replace(self, RegUse::Write(dep))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum RegReadWrite {
    Read,
    Write,
}

/// Maps each register read/write to a value
/// a register can have multiple reads AND multiple writes at the same
/// point in time if it comes from a merge.
/// For edits inside a CFG block, a RegUseMap will never contain multiple
/// writes.
///
/// We need to track multiple reads as we don't know which one can cause
/// the highest latency for the interfering instruction (in RaW).  For the
/// same reason we might need to track both reads and writes in the case of
/// a CFG block with multiple successors.
/// We cannot flush writes after a read operation since we can still
/// encounter other, slower reads that could interfere with the write.
#[derive(Clone, PartialEq, Eq, Default)]
struct RegUseMap<K: Hash + Eq, V> {
    map: FxHashMap<(RegReadWrite, K), V>,
}

impl<K, V> RegUseMap<K, V>
where
    K: Copy + Default + Hash + Eq,
    V: Clone,
{
    pub fn add_read(&mut self, k: K, v: V) {
        self.map.insert((RegReadWrite::Read, k), v);
    }

    pub fn set_write(&mut self, k: K, v: V) {
        // Writes wait on all previous Reads and writes
        self.map.clear();
        self.map.insert((RegReadWrite::Write, k), v);
    }

    pub fn iter_reads(&self) -> impl Iterator<Item = (&K, &V)> {
        self.map
            .iter()
            .filter(|(k, _v)| k.0 == RegReadWrite::Read)
            .map(|(k, v)| (&k.1, v))
    }

    pub fn iter_writes(&self) -> impl Iterator<Item = (&K, &V)> {
        self.map
            .iter()
            .filter(|(k, _v)| k.0 == RegReadWrite::Write)
            .map(|(k, v)| (&k.1, v))
    }

    /// Merge two instances using a custom merger for value conflicts
    pub fn merge_with(
        &mut self,
        other: &Self,
        mut merger: impl FnMut(&V, &V) -> V,
    ) {
        use std::collections::hash_map::Entry;
        for (k, v) in other.map.iter() {
            match self.map.entry(*k) {
                Entry::Vacant(vacant_entry) => {
                    vacant_entry.insert(v.clone());
                }
                Entry::Occupied(mut occupied_entry) => {
                    let orig = occupied_entry.get_mut();
                    *orig = merger(orig, v);
                }
            }
        }
    }
}

struct DepNode {
    read_dep: Option<usize>,
    first_wait: Option<(usize, usize)>,
}

struct DepGraph {
    deps: Vec<DepNode>,
    instr_deps: FxHashMap<(usize, usize), (usize, usize)>,
    instr_waits: FxHashMap<(usize, usize), Vec<usize>>,
    active: FxHashSet<usize>,
}

impl DepGraph {
    pub fn new() -> Self {
        Self {
            deps: Vec::new(),
            instr_deps: Default::default(),
            instr_waits: Default::default(),
            active: Default::default(),
        }
    }

    fn add_new_dep(&mut self, read_dep: Option<usize>) -> usize {
        let dep = self.deps.len();
        self.deps.push(DepNode {
            read_dep: read_dep,
            first_wait: None,
        });
        dep
    }

    pub fn add_instr(&mut self, block_idx: usize, ip: usize) -> (usize, usize) {
        let rd = self.add_new_dep(None);
        let wr = self.add_new_dep(Some(rd));
        self.instr_deps.insert((block_idx, ip), (rd, wr));
        (rd, wr)
    }

    pub fn add_signal(&mut self, dep: usize) {
        self.active.insert(dep);
    }

    pub fn add_waits(
        &mut self,
        block_idx: usize,
        ip: usize,
        mut waits: Vec<usize>,
    ) {
        for dep in &waits {
            // A wait on a write automatically waits on the read.  By removing
            // it from the active set here we ensure that we don't record any
            // duplicate write/read waits in the retain below.
            if let Some(rd) = &self.deps[*dep].read_dep {
                self.active.remove(rd);
            }
        }

        waits.retain(|dep| {
            let node = &mut self.deps[*dep];
            if let Some(wait) = node.first_wait {
                // Someone has already waited on this dep
                debug_assert!(!self.active.contains(dep));
                debug_assert!((block_idx, ip) >= wait);
                false
            } else if !self.active.contains(dep) {
                // Even if it doesn't have a use, it may still be deactivated.
                // This can happen if we depend the the destination before any
                // of its sources.
                false
            } else {
                self.deps[*dep].first_wait = Some((block_idx, ip));
                self.active.remove(dep);
                true
            }
        });

        // Sort for stability.  The list of waits may come from a HashSet (see
        // add_barrier()) and so it's not guaranteed stable across Rust
        // versions.  This also ensures that everything always waits on oldest
        // dependencies first.
        waits.sort();

        let _old = self.instr_waits.insert((block_idx, ip), waits);
        debug_assert!(_old.is_none());
    }

    pub fn add_barrier(&mut self, block_idx: usize, ip: usize) {
        let waits = self.active.iter().cloned().collect();
        self.add_waits(block_idx, ip, waits);
        debug_assert!(self.active.is_empty());
    }

    pub fn dep_is_waited_after(
        &self,
        dep: usize,
        block_idx: usize,
        ip: usize,
    ) -> bool {
        if let Some(wait) = self.deps[dep].first_wait {
            wait > (block_idx, ip)
        } else {
            false
        }
    }

    pub fn get_instr_deps(
        &self,
        block_idx: usize,
        ip: usize,
    ) -> (usize, usize) {
        *self.instr_deps.get(&(block_idx, ip)).unwrap()
    }

    pub fn get_instr_waits(&self, block_idx: usize, ip: usize) -> &[usize] {
        if let Some(waits) = self.instr_waits.get(&(block_idx, ip)) {
            &waits[..]
        } else {
            &[]
        }
    }
}

/// How many instructions that are under way a barrier can count.
///
/// A barrier is a counter: an instruction that signals it adds one when it's
/// issued and takes that away when it's done, and a wait lasts until there's
/// zero.  Any number of instructions can signal the same barrier, up to what
/// the counter holds, and whoever waits for it waits for all of them.  See
/// ["Analyzing Modern NVIDIA GPU cores"](https://arxiv.org/pdf/2503.20481),
/// section 4.  Maxwell does it as well: codegen has always put everything it
/// had no barrier left for on the last one, and NVIDIA's own compiler has 20
/// loads and more on one.
const MAX_SIGNALS_PER_BAR: usize = 63;

/// When the instructions which signal a dependency are done, and when that is
/// needed, for a warp that has the GPU to itself and never runs out of
/// barriers.  Only good for comparing one with another.
struct DepTimes {
    /// The cycle in which each dependency is signaled
    done: Vec<u32>,
    /// The latest cycle for the first instruction that waits for it if the
    /// program isn't to take longer
    needed: Vec<u32>,
}

impl DepTimes {
    /// Cycles from an instruction to the next if there's nothing to wait for
    const ISSUE: u32 = 2;
    /// Cycles from the end of one texture read to the end of the next
    const TEX_STEP: u32 = 8;
    /// How long it takes until an instruction has read its sources
    const READ: u32 = 16;

    fn estimate(f: &Function, sm: &ShaderModelInfo, deps: &DepGraph) -> Self {
        let num_deps = deps.deps.len();
        let mut done = vec![0_u32; num_deps];
        let mut block_start = Vec::with_capacity(f.blocks.len());
        let mut issued = Vec::new();
        let mut cycle = 0;
        let mut tex_done = 0;
        for (bi, b) in f.blocks.iter().enumerate() {
            block_start.push(issued.len());
            for (ip, instr) in b.instrs.iter().enumerate() {
                for dep in deps.get_instr_waits(bi, ip) {
                    cycle = max(cycle, done[*dep]);
                }
                issued.push(cycle);

                if sm.op_needs_scoreboard(&instr.op) {
                    let (rd, wr) = deps.get_instr_deps(bi, ip);
                    done[rd] = cycle + Self::READ;
                    done[wr] = if is_tex_read(&instr.op) {
                        tex_done = max(
                            tex_done + Self::TEX_STEP,
                            cycle + TEX_WAIT_CYCLES,
                        );
                        tex_done
                    } else {
                        cycle + estimate_variable_latency(sm, &instr.op)
                    };
                }
                cycle += Self::ISSUE;
            }
        }

        // The same from the end, for how much later it could be.  Nothing is
        // under way after a branch, so a program is as long as the pieces
        // between them.
        let mut needed = vec![u32::MAX; num_deps];
        let mut latest = issued;
        let mut next = None;
        for (bi, b) in f.blocks.iter().enumerate().rev() {
            for (ip, instr) in b.instrs.iter().enumerate().rev() {
                let i = block_start[bi] + ip;
                let issued = latest[i];
                let mut cycle = match next {
                    Some(next) if !instr.is_branch() => next - Self::ISSUE,
                    _ => issued,
                };
                if sm.op_needs_scoreboard(&instr.op) {
                    let (rd, wr) = deps.get_instr_deps(bi, ip);
                    for dep in [rd, wr] {
                        if let Some((wbi, wip)) = deps.deps[dep].first_wait {
                            needed[dep] = latest[block_start[wbi] + wip];
                            let latency = done[dep] - issued;
                            cycle = min(cycle, needed[dep] - latency);
                        }
                    }
                }
                latest[i] = cycle;
                next = Some(cycle);
            }
        }

        DepTimes { done, needed }
    }

    /// How many cycles a program loses if all these dependencies are waited
    /// for when the first of them is needed.  Less than none if there's time
    /// to spare.
    fn cycles_lost<'a>(&self, deps: impl Iterator<Item = &'a usize>) -> i64 {
        let mut done = 0;
        let mut needed = u32::MAX;
        for dep in deps {
            done = max(done, self.done[*dep]);
            needed = min(needed, self.needed[*dep]);
        }
        i64::from(done) - i64::from(needed)
    }
}

/// Finds out which dependencies share a barrier
///
/// This hands out groups and not barriers because two groups can still become
/// one after others have come and gone: the barrier that one of them would
/// have had by then may have been used by someone else in the meantime.
/// There are never more groups at a time than there are barriers.
struct BarGroups {
    num_bars: usize,
    /// The dependencies of every group, oldest first
    groups: Vec<Vec<usize>>,
    dep_group: Vec<Option<usize>>,
    /// Those that are still to be waited for
    active: Vec<usize>,
}

impl BarGroups {
    fn new(num_deps: usize) -> Self {
        Self {
            num_bars: 6,
            groups: Vec::new(),
            dep_group: vec![None; num_deps],
            active: Vec::new(),
        }
    }

    /// Waits for a dependency and with that for everyone in its group.
    /// Returns the group if no one has waited for it before.
    fn wait(&mut self, dep: usize) -> Option<usize> {
        let group = self.dep_group[dep]?;
        let i = self.active.iter().position(|g| *g == group)?;
        self.active.remove(i);
        Some(group)
    }

    /// Adds a dependency.  If this makes one group too many, the two become
    /// one which cost the program the least time that way.  Returns a group
    /// that has to be waited for if they are all full, but never the one that
    /// `rd_dep` is in, which is signaled by the same instruction.
    fn signal(
        &mut self,
        dep: usize,
        rd_dep: usize,
        times: &DepTimes,
    ) -> Option<usize> {
        self.dep_group[dep] = Some(self.groups.len());
        self.active.push(self.groups.len());
        self.groups.push(vec![dep]);
        if self.active.len() <= self.num_bars {
            return None;
        }

        let mut best = None;
        for (i, a) in self.active.iter().enumerate() {
            for b in &self.active[(i + 1)..] {
                let (a_deps, b_deps) = (&self.groups[*a], &self.groups[*b]);
                if a_deps.len() + b_deps.len() > MAX_SIGNALS_PER_BAR {
                    continue;
                }
                let lost = times.cycles_lost(a_deps.iter().chain(b_deps));
                if best.is_none_or(|(least, _, _)| lost < least) {
                    best = Some((lost, *a, *b));
                }
            }
        }

        let Some((_, a, b)) = best else {
            let own = self.dep_group[rd_dep];
            let i = self.active.iter().position(|g| Some(*g) != own);
            return Some(self.active.remove(i.unwrap()));
        };
        for dep in &self.groups[b] {
            self.dep_group[*dep] = Some(a);
        }
        let mut b_deps = std::mem::take(&mut self.groups[b]);
        self.groups[a].append(&mut b_deps);
        self.active.retain(|g| *g != b);
        None
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
struct TexQueueSimulationEntry {
    min_pos: u8,
}

impl TexQueueSimulationEntry {
    const INVALID: Self = TexQueueSimulationEntry { min_pos: u8::MAX };

    // First element on the queue
    const FIRST: Self = TexQueueSimulationEntry { min_pos: 0 };

    fn is_valid(&self) -> bool {
        if *self == Self::INVALID {
            false
        } else {
            debug_assert!(self.min_pos <= OpTexDepBar::MAX_TEXTURES_LEFT);
            true
        }
    }

    fn push(&mut self) {
        if self.is_valid() {
            self.min_pos += 1;
        }
    }

    fn flush_after(&mut self, pos: u8) -> bool {
        if self.min_pos < pos {
            true
        } else {
            // This entry is either invalid or higher than the cull level
            *self = Self::INVALID;
            false
        }
    }

    fn merge(&mut self, other: &Self) {
        self.min_pos = self.min_pos.min(other.min_pos);
    }
}

/// Simulate the state of a register in the queue, in buckets of 4
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
struct TexQueueSimulationBucket {
    entries: [TexQueueSimulationEntry; 4],
}

impl TexQueueSimulationBucket {
    const EMPTY: Self = TexQueueSimulationBucket {
        entries: [TexQueueSimulationEntry::INVALID; 4],
    };

    fn min_queue_position(&self, range: Range<usize>) -> Option<u8> {
        self.entries[range]
            .iter()
            .filter(|x| x.is_valid())
            .map(|x| x.min_pos)
            .min()
    }

    fn set_as_first(&mut self, range: Range<usize>) {
        for i in range {
            debug_assert!(!self.entries[i].is_valid());
            self.entries[i] = TexQueueSimulationEntry::FIRST;
        }
    }

    fn push(&mut self) {
        for entry in &mut self.entries {
            entry.push();
        }
    }

    fn flush_after(&mut self, pos: u8) -> bool {
        debug_assert!(pos <= OpTexDepBar::MAX_TEXTURES_LEFT);

        let mut retain = false;
        for x in &mut self.entries {
            retain |= x.flush_after(pos);
        }
        retain
    }

    fn merge(&mut self, other: &Self) {
        for (x, y) in self.entries.iter_mut().zip(other.entries.iter()) {
            x.merge(y);
        }
    }
}

/// This state simulates the texture queue for each destination.
///
/// For example, at the start the queue is always empty, but if we encounter a
/// tex operation that writes in r4..r8, that is pushed on the queue at
/// position 0.  If we encounter another tex operation that only writes r5,
/// that will be pushed at position 0 and the old tex instruction will be in
/// position 1.  This data-structure keeps track of the position of the queue
/// for each destination register present in the queue, push operations
/// correspond to new texture instructions, while flush operations correspond to
/// the usage of registers which may still be on the queue.
///
/// Since all Kepler texture operations use at most 4 registers, and many
/// instruction use more than one destination at a time, we group registers in
/// buckets of 4.  With this optimization each RegRef only accesses a single
/// bucket.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TexQueueSimulationState {
    /// Min position of the destination register in the queue,
    /// in buckets of 4 (indexed by register_index / 4).
    queue_pos: FxHashMap<u8, TexQueueSimulationBucket>,
    /// Max length of the queue, needed to check for overflows
    max_queue_len: u8,
}

impl TexQueueSimulationState {
    pub fn new() -> Self {
        TexQueueSimulationState {
            queue_pos: Default::default(),
            max_queue_len: 0,
        }
    }

    /// Translate from RegRef to bucket_index + bucket_range
    #[inline]
    fn reg_ref_to_coords(reg: RegRef) -> (u8, Range<usize>) {
        debug_assert!(reg.base_idx() <= u8::MAX.into());
        let idx = reg.base_idx() as u8 / 4;
        let sub = (reg.base_idx() % 4) as usize;

        let range = sub..(sub + reg.comps() as usize);
        assert!(range.end <= 4);
        (idx, range)
    }

    fn min_queue_position(&self, reg: RegRef) -> Option<u8> {
        let (idx, range) = Self::reg_ref_to_coords(reg);

        self.queue_pos
            .get(&idx)
            .and_then(|x| x.min_queue_position(range))
    }

    fn is_queue_full(&self) -> bool {
        // MAX_TEXTURES_LEFT describes the maximum number encodable
        // in the texdepbar, but the queue must have an element more.
        self.max_queue_len > OpTexDepBar::MAX_TEXTURES_LEFT
    }

    /// Flush every element whose position >= pos
    ///
    /// Effectively simulates the execution of a `texdepbar pos`
    fn flush_after(&mut self, pos: u8) {
        self.max_queue_len = self.max_queue_len.min(pos);
        self.queue_pos.retain(|_, v| v.flush_after(pos));
    }

    pub fn push(&mut self, reg: RegRef) -> Option<u8> {
        // Assert we are not on the queue
        debug_assert!(self.min_queue_position(reg).is_none());

        // Check that the push operation does not overflow the queue,
        // if it does, we must insert a barrier
        let mut tex_bar = None;
        if self.is_queue_full() {
            // The queue is full, there are 64 in-flight tex-ops.
            // make space by making removing 1 texture.
            tex_bar = Some(OpTexDepBar::MAX_TEXTURES_LEFT);
            self.flush_after(OpTexDepBar::MAX_TEXTURES_LEFT);
            // Now the queue is not full anymore
            debug_assert!(!self.is_queue_full());
        }

        self.max_queue_len += 1;
        // Every entry is pushed by 1
        for x in self.queue_pos.values_mut() {
            x.push();
        }

        // Put us on the queue as first
        let (idx, range) = Self::reg_ref_to_coords(reg);
        self.queue_pos
            .entry(idx)
            .or_insert(TexQueueSimulationBucket::EMPTY)
            .set_as_first(range);

        tex_bar
    }

    pub fn flush(&mut self, reg: RegRef) -> Option<u8> {
        let queue_pos = self.min_queue_position(reg);

        let Some(queue_pos) = queue_pos else {
            return None; // Not in queue
        };

        // Cut the queue
        self.flush_after(queue_pos);
        debug_assert!(self.min_queue_position(reg).is_none());

        Some(queue_pos)
    }

    pub fn merge(&mut self, other: &Self) {
        self.max_queue_len = self.max_queue_len.max(other.max_queue_len);
        for (key, y) in other.queue_pos.iter() {
            let x = self
                .queue_pos
                .entry(*key)
                .or_insert(TexQueueSimulationBucket::EMPTY);
            x.merge(y);
        }
    }

    /// Simulates the execution of an instruction and returns the
    /// barrier level needed.
    pub fn visit_instr(&mut self, instr: &Instr) -> Option<u8> {
        // Flush register reads and writes
        // (avoid write-after-write and read-after-write hazards)
        // Compute the minimum required flush level (for barriers)
        let flush_level = if !self.queue_pos.is_empty() {
            let src_refs =
                instr.srcs().iter().filter_map(|x| x.src_ref.as_reg());
            let dst_refs = instr.dsts().iter().filter_map(|x| x.as_reg());

            src_refs
                .chain(dst_refs)
                .filter_map(|reg_ref| self.flush(*reg_ref))
                .reduce(|a, b| a.min(b))
        } else {
            // The queue is empty, no need to check the instruction
            None
        };

        // Push registers (if we are a tex instruction)
        // We might need to insert a barrier if the queue is full
        let push_level = if instr_needs_texbar(instr) {
            let dst = instr.dsts()[0].as_reg().unwrap();
            self.push(*dst)
        } else {
            None
        };

        // If the flush needs a barrier, the queue will not be full,
        // therefore the push will not need a barrier.
        debug_assert!(flush_level.is_none() || push_level.is_none());
        flush_level.or(push_level)
    }
}

fn instr_needs_texbar(instr: &Instr) -> bool {
    matches!(
        instr.op,
        Op::Tex(_)
            | Op::Tld(_)
            | Op::Tmml(_)
            | Op::Tld4(_)
            | Op::Txd(_)
            | Op::Txq(_)
    )
}

/// Hardware has a FIFO queue of texture that are still fetching,
/// when the oldest tex finishes executing, it's written to the reg,
/// removed from the queue and it begins executing the new one.
/// The problem arises when a texture is read while it is still being fetched
/// to avoid it, we have a `texdepbar {i}` instruction that stalls until
/// the texture fetch queue has at most {i} elements.
/// e.g. the most simple solution is to have texdepbar 0 after each texture
/// instruction, but this would stall the pipeline until the texture fetch
/// finishes executing.
/// This algorithm inserts `texdepbar` at each use of the texture results,
/// simulating the texture queue execution.
///
/// Note that the texture queue has for each entry (texture data, register output)
/// and each register can be on the queue only once (we don't want to have multiple texture
/// operations in-flight that write to the same registers).
/// This can lead to a neat algorithm:
/// instead of tracking the queue directly, which can exponentially explode in complexity,
/// track the position of each register, which needs at most 255/63 positions.
/// For branches the state is duplicated in each basic block,
/// for joins instead we want to keep both the minimum position of each
/// entry and the maximum length og the queue to avoid overflows.
///
/// TODO: IF this pass is too slow, there are still optimizations left:
/// - Our data-flow computes barrier levels and discards them,
///   but since most CFG blocks do not need recomputation, we could save
///   the barrier levels in a vec and save a pass later.
/// - Instead of pushing by 1 each element in the queue on a `push` op,
///   we could keep track of an in-flight range and use a wrapping timestamp
///   this improves performance but needs careful implementation to avoid bugs
fn insert_texture_barriers(f: &mut Function, sm: &ShaderModelInfo) {
    assert!(sm.is_kepler()); // Only kepler has texture barriers!

    let mut state_in: Vec<_> = (0..f.blocks.len())
        .map(|_| TexQueueSimulationState::new())
        .collect();
    let mut state_out: Vec<_> = (0..f.blocks.len())
        .map(|_| TexQueueSimulationState::new())
        .collect();
    ForwardDataflow {
        cfg: &f.blocks,
        block_in: &mut state_in[..],
        block_out: &mut state_out[..],
        transfer: |_block_idx, block, sim_out, sim_in| {
            let mut sim = sim_in.clone();

            for instr in block.instrs.iter() {
                // Ignore the barrier, we will recompute this later
                let _bar = sim.visit_instr(instr);
            }

            if *sim_out == sim {
                false
            } else {
                *sim_out = sim;
                true
            }
        },
        join: |sim_in, pred_sim_out| {
            sim_in.merge(pred_sim_out);
        },
    }
    .solve();

    for (block, mut sim) in f.blocks.iter_mut().zip(state_in.into_iter()) {
        block.map_instrs(|instr| {
            if let Some(textures_left) = sim.visit_instr(&instr) {
                let bar = Instr::new(OpTexDepBar { textures_left });
                [bar, instr].into()
            } else {
                [instr].into()
            }
        });
    }
}

fn assign_barriers(f: &mut Function, sm: &ShaderModelInfo) {
    let mut uses = Box::new(RegTracker::new_with(&|| RegUse::None));
    let mut deps = DepGraph::new();

    for (bi, b) in f.blocks.iter().enumerate() {
        for (ip, instr) in b.instrs.iter().enumerate() {
            if instr.is_branch() {
                deps.add_barrier(bi, ip);
            } else {
                // Execution predicates are handled immediately and we don't
                // need barriers for them, regardless of whether or not it's a
                // fixed-latency instruction.
                let mut waits = Vec::new();
                uses.for_each_instr_pred_mut(instr, |u| {
                    let u = u.clear_write();
                    waits.extend_from_slice(u.deps());
                });

                if sm.op_needs_scoreboard(&instr.op) {
                    let (rd, wr) = deps.add_instr(bi, ip);
                    uses.for_each_instr_src_mut(instr, |_, u| {
                        // Only mark a dep as signaled if we actually have
                        // something that shows up in the register file as
                        // needing scoreboarding
                        deps.add_signal(rd);
                        let u = u.add_read(rd);
                        waits.extend_from_slice(u.deps());
                    });
                    uses.for_each_instr_dst_mut(instr, |_, u| {
                        // Only mark a dep as signaled if we actually have
                        // something that shows up in the register file as
                        // needing scoreboarding
                        deps.add_signal(wr);
                        let u = u.set_write(wr);
                        for dep in u.deps() {
                            // Don't wait on ourselves
                            if *dep != rd {
                                waits.push(*dep);
                            }
                        }
                    });
                } else {
                    // Delays will cover us here.  We just need to make sure
                    // that we wait on any uses that we consume.
                    uses.for_each_instr_src_mut(instr, |_, u| {
                        let u = u.clear_write();
                        waits.extend_from_slice(u.deps());
                    });
                    uses.for_each_instr_dst_mut(instr, |_, u| {
                        let u = u.clear();
                        waits.extend_from_slice(u.deps());
                    });
                }
                deps.add_waits(bi, ip, waits);
            }
        }
    }

    // Who signals and waits for the same barrier.  How long everything takes
    // only matters once there are more dependencies than barriers.
    let times = LazyCell::new(|| DepTimes::estimate(f, sm, &deps));
    let mut groups = BarGroups::new(deps.deps.len());
    let mut instr_groups = FxHashMap::<_, Vec<usize>>::default();
    for (bi, b) in f.blocks.iter().enumerate() {
        for (ip, instr) in b.instrs.iter().enumerate() {
            let mut waits = Vec::new();
            for dep in deps.get_instr_waits(bi, ip) {
                waits.extend(groups.wait(*dep));
            }

            if sm.op_needs_scoreboard(&instr.op) {
                let (rd_dep, wr_dep) = deps.get_instr_deps(bi, ip);
                for dep in [rd_dep, wr_dep] {
                    if deps.dep_is_waited_after(dep, bi, ip) {
                        waits.extend(groups.signal(dep, rd_dep, &times));
                    }
                }
            }

            if !waits.is_empty() {
                instr_groups.insert((bi, ip), waits);
            }
        }
    }

    // Now that the groups are final, give each of them a barrier from the
    // first signal to the wait.
    let mut group_bar = vec![None; groups.groups.len()];
    let mut free_bars = 0x3f_u8;
    for (bi, b) in f.blocks.iter_mut().enumerate() {
        for (ip, instr) in b.instrs.iter_mut().enumerate() {
            for group in instr_groups.remove(&(bi, ip)).unwrap_or_default() {
                let bar: u8 = group_bar[group].unwrap();
                instr.deps.add_wt_bar(bar);
                free_bars |= 1 << bar;
            }

            if instr.needs_yield() {
                instr.deps.set_yield(true);
            }

            if !sm.op_needs_scoreboard(&instr.op) {
                continue;
            }

            let (rd_dep, wr_dep) = deps.get_instr_deps(bi, ip);
            let mut dep_bar = |dep: usize| {
                let group = groups.dep_group[dep]?;
                let bar = group_bar[group].get_or_insert_with(|| {
                    let bar: u8 =
                        free_bars.trailing_zeros().try_into().unwrap();
                    debug_assert!(bar < 6);
                    free_bars &= !(1 << bar);
                    bar
                });
                Some(*bar)
            };
            let rd_bar = dep_bar(rd_dep);
            let wr_bar = dep_bar(wr_dep);
            // What it writes comes after what it reads, so one signal does if
            // both are on the same barrier.
            if let Some(rd_bar) = rd_bar.filter(|_| rd_bar != wr_bar) {
                instr.deps.set_rd_bar(rd_bar);
            }
            if let Some(wr_bar) = wr_bar {
                instr.deps.set_wr_bar(wr_bar);
            }
        }
    }

    if cfg!(debug_assertions) {
        check_barriers(f, sm);
    }
}

/// Goes through the program like the hardware does and panics if an
/// instruction is issued while one before it hasn't yet read or written a
/// register that it touches, or if anything is under way at a branch.
fn check_barriers(f: &Function, sm: &ShaderModelInfo) {
    /// A barrier and how often it had been waited for when it was signaled
    type Signal = Option<(u8, u32)>;

    /// What an instruction signals for its sources and for its destinations
    #[derive(Clone)]
    struct Use {
        num: usize,
        rd: Signal,
        wr: Signal,
    }

    let mut num_waits = [0_u32; 6];
    let mut num_signals = [0_usize; 6];
    let mut uses = RegTracker::new_with(&|| RegUse::None);
    let instrs = f.blocks.iter().flat_map(|b| &b.instrs);
    for (num, instr) in instrs.enumerate() {
        for bar in 0..6 {
            if instr.deps.wt_bar_mask & (1 << bar) != 0 {
                num_waits[bar] += 1;
                num_signals[bar] = 0;
            }
        }

        let over = |signal: Signal| {
            signal.is_some_and(|(bar, n)| n < num_waits[usize::from(bar)])
        };
        let check = |u: RegUse<Use>| {
            let ok = match u {
                RegUse::None => true,
                RegUse::Write(u) => over(u.wr),
                // Whoever has written its results has read its sources
                RegUse::Reads(reads) => reads
                    .into_iter()
                    .all(|u| u.num == num || over(u.rd) || over(u.wr)),
            };
            assert!(ok, "Instruction {num} has to wait: {instr}");
        };

        uses.for_each_instr_pred_mut(instr, |u| check(u.clear_write()));
        if sm.op_needs_scoreboard(&instr.op) {
            let signal = |bar: Option<u8>| {
                bar.map(|bar| (bar, num_waits[usize::from(bar)]))
            };
            let rd = signal(instr.deps.rd_bar());
            let wr = signal(instr.deps.wr_bar());
            let u = Use { num, rd, wr };
            uses.for_each_instr_src_mut(instr, |_, reg| {
                check(reg.add_read(u.clone()));
            });
            uses.for_each_instr_dst_mut(instr, |_, reg| {
                check(reg.set_write(u.clone()));
            });
            for (bar, _) in [rd, wr].into_iter().flatten() {
                num_signals[usize::from(bar)] += 1;
            }
            assert!(num_signals.iter().all(|n| *n <= MAX_SIGNALS_PER_BAR));
        } else {
            uses.for_each_instr_src_mut(instr, |_, u| check(u.clear_write()));
            uses.for_each_instr_dst_mut(instr, |_, u| check(u.clear()));
        }

        if instr.is_branch() {
            assert!(num_signals == [0; 6], "{instr} has to wait");
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct RegOrigin {
    loc: InstrIdx,
    // Index of the src (for reads) or dst (for writes) in the instruction.
    src_dst_idx: u16,
}

impl Default for RegOrigin {
    fn default() -> Self {
        // Lower bound
        Self {
            loc: InstrIdx::new(0, 0),
            src_dst_idx: 0,
        }
    }
}

// Delay accumulated from the blocks it passed, used to check for cross-block hazards.
type AccumulatedDelay = u8;
type DelayRegTracker = SparseRegTracker<RegUseMap<RegOrigin, AccumulatedDelay>>;

struct BlockDelayScheduler<'a> {
    sm: &'a ShaderModelInfo,
    f: &'a Function,
    // Map from barrier to last waited cycle
    bars: [u32; 6],
    // Current cycle count until end-of-block.
    current_cycle: u32,
    // Map from idx (block, instr) to block-relative cycle
    instr_cycles: &'a mut Vec<Vec<u32>>,
}

impl BlockDelayScheduler<'_> {
    /// Compute the starting cycle for an instruction to avoid a dependency hazard.
    fn dependency_to_cycle(
        &self,
        curr_loc: InstrIdx, // Location of the current instruction
        reg: &RegOrigin, // Register and location of instruction that will be executed later
        delay: AccumulatedDelay, // Delay between the end of the current block and the later instruction
        latency: u32, // Latency between current and later instruction
    ) -> u32 {
        debug_assert!(latency <= self.sm.latency_upper_bound());

        let same_block = reg.loc.block_idx == curr_loc.block_idx
            && reg.loc.instr_idx > curr_loc.instr_idx;

        if same_block {
            // Created this transfer pass
            self.instr_cycles[reg.loc.block_idx as usize]
                [reg.loc.instr_idx as usize]
                + latency
        } else {
            // Remember that cycles are always counted from the end of a block.
            // The next instruction happens after `delay` cycles after the
            // current block is complete, so it is effectively executed at cycle
            // `0 - delay`, adding the latency we get `latency - delay`
            // Underflow means that the instruction is already done (delay > latency).
            latency.saturating_sub(delay.into())
        }
    }

    fn process_instr(&mut self, loc: InstrIdx, reg_uses: &mut DelayRegTracker) {
        let instr = &self.f[loc];

        let mut min_start =
            self.current_cycle + self.sm.exec_latency(&instr.op);

        // Wait on rd/wr barriers
        if let Some(bar) = instr.deps.rd_bar() {
            min_start = max(min_start, self.bars[usize::from(bar)] + 2);
        }
        if let Some(bar) = instr.deps.wr_bar() {
            min_start = max(min_start, self.bars[usize::from(bar)] + 2);
        }

        reg_uses.for_each_instr_dst_mut(instr, |i, u| {
            for (orig, delay) in u.iter_writes() {
                let l = self.sm.waw_latency(
                    &instr.op,
                    i,
                    !instr.pred.pred_ref.is_none(),
                    &self.f[orig.loc].op,
                    orig.src_dst_idx as usize,
                );
                let s = self.dependency_to_cycle(loc, orig, *delay, l);
                min_start = max(min_start, s);
            }
            for (orig, delay) in u.iter_reads() {
                let l = if orig.src_dst_idx == u16::MAX {
                    self.sm.paw_latency(&instr.op, i)
                } else {
                    self.sm.raw_latency(
                        &instr.op,
                        i,
                        &self.f[orig.loc].op,
                        orig.src_dst_idx as usize,
                    )
                };
                let s = self.dependency_to_cycle(loc, orig, *delay, l);
                min_start = max(min_start, s);
            }

            u.set_write(
                RegOrigin {
                    loc,
                    src_dst_idx: i as u16,
                },
                0,
            );
        });

        reg_uses.for_each_instr_pred_mut(instr, |c| {
            // WaP does not exist
            c.add_read(
                RegOrigin {
                    loc,
                    src_dst_idx: u16::MAX,
                },
                0,
            );
        });
        reg_uses.for_each_instr_src_mut(instr, |i, u| {
            for (orig, delay) in u.iter_writes() {
                let l = self.sm.war_latency(
                    &instr.op,
                    i,
                    &self.f[orig.loc].op,
                    orig.src_dst_idx as usize,
                );
                let s = self.dependency_to_cycle(loc, orig, *delay, l);
                min_start = max(min_start, s);
            }

            u.add_read(
                RegOrigin {
                    loc,
                    src_dst_idx: i as u16,
                },
                0,
            );
        });

        self.instr_cycles[loc.block_idx as usize][loc.instr_idx as usize] =
            min_start;

        // Kepler A membar conflicts with predicate writes
        if self.sm.is_kepler_a() && matches!(&instr.op, Op::MemBar(_)) {
            let read_origin = RegOrigin {
                loc,
                src_dst_idx: u16::MAX,
            };
            reg_uses.for_each_pred(|c| {
                c.add_read(read_origin, 0);
            });
            reg_uses.for_each_carry(|c| {
                c.add_read(read_origin, 0);
            });
        }

        // "Issue" barriers other instructions will wait on.
        for (bar, c) in self.bars.iter_mut().enumerate() {
            if instr.deps.wt_bar_mask & (1 << bar) != 0 {
                *c = min_start;
            }
        }

        self.current_cycle = min_start;
    }
}

fn calc_delays(f: &mut Function, sm: &ShaderModelInfo) -> u64 {
    let mut instr_cycles: Vec<Vec<u32>> =
        f.blocks.iter().map(|b| vec![0; b.instrs.len()]).collect();

    let mut state_in: Vec<_> = vec![DelayRegTracker::default(); f.blocks.len()];
    let mut state_out: Vec<_> =
        vec![DelayRegTracker::default(); f.blocks.len()];

    let latency_upper_bound: u8 = sm
        .latency_upper_bound()
        .try_into()
        .expect("Latency upper bound too large!");

    // Compute instruction delays using an optimistic backwards data-flow
    // algorithm.  For back-cycles we assume the best and recompute when
    // new data is available.  This is yields correct results as long as
    // the data flow analysis is run until completion.
    BackwardDataflow {
        cfg: &f.blocks,
        block_in: &mut state_in[..],
        block_out: &mut state_out[..],
        transfer: |block_idx, block, reg_in, reg_out| {
            let mut uses = reg_out.clone();

            let mut sched = BlockDelayScheduler {
                sm,
                f,
                // Barriers are handled by `assign_barriers`, and it does
                // not handle cross-block barrier signal/wait.
                // We can safely assume that no barrier is active at the
                // start and end of the block
                bars: [0_u32; 6],
                current_cycle: 0_u32,
                instr_cycles: &mut instr_cycles,
            };

            for ip in (0..block.instrs.len()).rev() {
                let loc = InstrIdx::new(block_idx, ip);
                sched.process_instr(loc, &mut uses);
            }

            // Update accumulated delay
            let block_cycles = sched.current_cycle;
            uses.retain(|reg_use| {
                reg_use.map.retain(|(_rw, k), v| {
                    let overcount = if k.loc.block_idx as usize == block_idx {
                        // Only instrs before instr_idx must be counted
                        instr_cycles[k.loc.block_idx as usize]
                            [k.loc.instr_idx as usize]
                    } else {
                        0
                    };
                    let instr_executed = (block_cycles - overcount)
                        .try_into()
                        .unwrap_or(u8::MAX);
                    // We only care about the accumulated delay until it
                    // is bigger than the maximum delay of an instruction.
                    // after that, it cannot cause hazards.
                    let (added, overflow) =
                        (*v).overflowing_add(instr_executed);
                    *v = added;
                    // Stop keeping track of entries that happened too
                    // many cycles "in the future", and cannot affect
                    // scheduling anymore
                    !overflow && added <= latency_upper_bound
                });
                !reg_use.map.is_empty()
            });

            if *reg_in == uses {
                false
            } else {
                *reg_in = uses;
                true
            }
        },
        join: |curr_in, succ_out| {
            // We start with an optimistic assumption and gradually make it
            // less optimistic.  So in the join operation we need to keep
            // the "worst" accumulated latency, that is the lowest one.
            // i.e. if an instruction has an accumulated latency of 2 cycles,
            // it can interfere with the next block, while if it had 200 cycles
            // it's highly unlikely that it could interfere.
            curr_in.merge_with(succ_out, |a, b| {
                a.merge_with(b, |ai, bi| (*ai).min(*bi))
            });
        },
    }
    .solve();

    // Update the deps.delay for each instruction and compute
    for (bi, b) in f.blocks.iter_mut().enumerate() {
        let cycles = &instr_cycles[bi];
        for (ip, i) in b.instrs.iter_mut().enumerate() {
            let delay = cycles[ip] - cycles.get(ip + 1).copied().unwrap_or(0);
            let delay: u8 = delay.try_into().expect("Delay overflow");
            i.deps.delay = delay.max(MIN_INSTR_DELAY);
        }
    }

    let min_num_static_cycles = instr_cycles
        .iter()
        .enumerate()
        .map(|(block_idx, cycles)| {
            let cycles = cycles.last().copied().unwrap_or(0);
            let block_weight = estimate_block_weight(&f.blocks, block_idx);
            u64::from(cycles)
                .checked_mul(block_weight)
                .expect("Cycle count estimate overflow")
        })
        .reduce(|a, b| a.checked_add(b).expect("Cycle count estimate overflow"))
        .unwrap_or(0);

    let max_instr_delay = sm.max_instr_delay();
    f.map_instrs(|mut instr, _| {
        if instr.deps.delay > max_instr_delay {
            let mut delay = instr.deps.delay - max_instr_delay;
            instr.deps.set_delay(max_instr_delay);
            let mut instrs = MappedInstrs::from([instr]);
            while delay > 0 {
                let mut nop = Instr::new(OpNop { label: None });
                nop.deps.set_delay(delay.min(max_instr_delay));
                delay -= nop.deps.delay;
                instrs.push(nop);
            }
            instrs
        } else if matches!(instr.op, Op::SrcBar(_)) {
            instr.op = Op::Nop(OpNop { label: None });
            [instr].into()
        } else if sm.exec_latency(&instr.op) > 1 {
            // It's unclear exactly why but the blob inserts a Nop with a delay
            // of 2 after every instruction which has an exec latency.  Perhaps
            // it has something to do with .yld?  In any case, the extra 2
            // cycles aren't worth the chance of weird bugs.
            let mut nop = Instr::new(OpNop { label: None });
            nop.deps.set_delay(2);
            [instr, nop].into()
        } else {
            [instr].into()
        }
    });

    min_num_static_cycles
}

impl Shader<'_> {
    pub fn assign_deps_serial(&mut self) {
        for f in &mut self.functions {
            for b in &mut f.blocks.iter_mut().rev() {
                let mut wt = 0_u8;
                for instr in &mut b.instrs {
                    if matches!(&instr.op, Op::Bar(_))
                        || matches!(&instr.op, Op::BClear(_))
                        || matches!(&instr.op, Op::BSSy(_))
                        || matches!(&instr.op, Op::BSync(_))
                    {
                        instr.deps.set_yield(true);
                    } else if instr.is_branch() {
                        instr.deps.add_wt_bar_mask(0x3f);
                    } else {
                        instr.deps.add_wt_bar_mask(wt);
                        if instr.dsts().len() > 0 {
                            instr.deps.set_wr_bar(0);
                            wt |= 1 << 0;
                        }
                        if !instr.pred.pred_ref.is_none()
                            || instr.srcs().len() > 0
                        {
                            instr.deps.set_rd_bar(1);
                            wt |= 1 << 1;
                        }
                    }
                }
            }
        }
    }

    pub fn calc_instr_deps(&mut self) {
        if self.sm.is_kepler() {
            for f in &mut self.functions {
                insert_texture_barriers(f, self.sm);
            }
        }

        if DEBUG.serial() {
            self.assign_deps_serial();
        } else {
            let mut min_num_static_cycles = 0u64;
            for f in &mut self.functions {
                assign_barriers(f, self.sm);
                min_num_static_cycles += calc_delays(f, self.sm);
            }

            if DEBUG.cycles() {
                // This is useful for debugging differences in the scheduler
                // cycle count model and the calc_delays() model.  However, it
                // isn't totally valid since assign_barriers() can add extra
                // dependencies for barrier re-use and those may add cycles.
                // The chances of it doing this are low, thanks to our LRU
                // allocation strategy, but it's still not an assert we want
                // running in production.
                assert!(self.info.num_static_cycles >= min_num_static_cycles);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use compiler::cfg::CFGBuilder;
    use rustc_hash::FxBuildHasher;

    fn reg_gpr(range: Range<usize>) -> RegRef {
        RegRef::new(
            RegFile::GPR,
            range.start as u32,
            (range.end - range.start) as u8,
        )
    }

    #[test]
    fn test_texdepbar_basic() {
        let mut sim = TexQueueSimulationState::new();

        // RaW
        assert_eq!(sim.push(reg_gpr(0..4)), None);
        assert_eq!(sim.flush(reg_gpr(2..3)), Some(0));

        // 2 entries in the queue
        assert_eq!(sim.push(reg_gpr(0..2)), None); // [A]
        assert_eq!(sim.push(reg_gpr(2..4)), None); // [B, A]
        assert_eq!(sim.flush(reg_gpr(0..1)), Some(1)); // [B]
        assert_eq!(sim.flush(reg_gpr(3..4)), Some(0)); // []

        // Test bucket conflicts
        assert_eq!(sim.push(reg_gpr(0..1)), None);
        assert_eq!(sim.flush(reg_gpr(1..3)), None);
        assert_eq!(sim.flush(reg_gpr(0..3)), Some(0));

        // Bucket conflict part 2: Electric Boogaloo
        assert_eq!(sim.push(reg_gpr(1..2)), None);
        assert_eq!(sim.push(reg_gpr(0..1)), None);
        assert_eq!(sim.flush(reg_gpr(1..2)), Some(1));
        assert_eq!(sim.flush(reg_gpr(0..1)), Some(0));

        // Interesting CFG case that the old pass got wrong.
        // CFG: A -> [B, C] -> D
        // A pushes
        assert_eq!(sim.push(reg_gpr(0..4)), None);
        // B: pushes a tex then flushes it
        let mut b_sim = sim.clone();
        assert_eq!(b_sim.push(reg_gpr(4..8)), None);
        assert_eq!(b_sim.flush(reg_gpr(4..8)), Some(0));
        // C: pushes 3 tex and never flishes them
        let mut c_sim = sim.clone();
        assert_eq!(c_sim.push(reg_gpr(4..5)), None);
        assert_eq!(c_sim.push(reg_gpr(5..6)), None);
        assert_eq!(c_sim.push(reg_gpr(6..7)), None);
        // D: flushes the tex pushed by A
        let mut d_sim = b_sim;
        d_sim.merge(&c_sim);
        assert_eq!(c_sim.flush(reg_gpr(0..4)), Some(3));
        // the "shortest push path" would pass by B but in fact
        // by passing in B our texture is flushed off the queue.
        // (old algorithm would insert a texdepbar 1)
    }

    #[test]
    fn test_texdepbar_overflow() {
        let mut sim = TexQueueSimulationState::new();

        // Fill the texture queue
        for i in 0..(usize::from(OpTexDepBar::MAX_TEXTURES_LEFT) + 1) {
            assert_eq!(sim.push(reg_gpr(i..(i + 1))), None);
        }
        // The new push would overflow the queue, we NEED a barrier
        assert_eq!(
            sim.push(reg_gpr(64..65)),
            Some(OpTexDepBar::MAX_TEXTURES_LEFT)
        );
        assert_eq!(
            sim.push(reg_gpr(65..66)),
            Some(OpTexDepBar::MAX_TEXTURES_LEFT)
        );
    }

    fn function(instrs: Vec<Instr>) -> Function {
        let mut label_alloc = LabelAllocator::new();
        let mut cfg = CFGBuilder::<_, _, FxBuildHasher>::new();
        cfg.add_node(
            0,
            BasicBlock {
                label: label_alloc.alloc(),
                uniform: true,
                instrs,
            },
        );
        Function {
            ssa_alloc: SSAValueAllocator::new(),
            phi_alloc: PhiAllocator::new(),
            blocks: cfg.as_cfg(true),
        }
    }

    fn gpr(idx: u32, comps: u8) -> RegRef {
        RegRef::new(RegFile::GPR, idx, comps)
    }

    fn tex(dst: u32, comps: u8, coord: u32) -> Instr {
        Instr::new(OpTex {
            dsts: [gpr(dst, comps).into(), Dst::None],
            fault: Dst::None,
            tex: TexRef::Bound(0),
            srcs: [gpr(coord, 2).into(), Src::ZERO],
            dim: TexDim::_2D,
            lod_mode: TexLodMode::Zero,
            deriv_mode: TexDerivMode::Auto,
            z_cmpr: false,
            offset_mode: TexOffsetMode::None,
            mem_eviction_priority: MemEvictionPriority::First,
            nodep: false,
            channel_mask: ChannelMask::for_comps(comps),
            scalar: false,
        })
    }

    fn rcp(dst: Dst, src: u32) -> Instr {
        Instr::new(OpMuFu {
            dst,
            op: MuFuOp::Rcp,
            src: gpr(src, 1).into(),
            op_type: FloatType::F32,
        })
    }

    fn fadd(dst: u32, a: u32, b: u32) -> Instr {
        Instr::new(OpFAdd {
            dst: gpr(dst, 1).into(),
            srcs: [gpr(a, 1).into(), gpr(b, 1).into()],
            saturate: false,
            rnd_mode: FRndMode::NearestEven,
            ftz: false,
        })
    }

    fn assign(mut instrs: Vec<Instr>) -> Vec<Instr> {
        instrs.push(Instr::new(OpExit {}));
        let sm = ShaderModelInfo::new(50, 0);
        let mut f = function(instrs);
        assign_barriers(&mut f, &sm);
        check_barriers(&f, &sm);
        std::mem::take(&mut f.blocks[0].instrs)
    }

    #[test]
    fn test_share_barriers() {
        // 20 textures, all asked for before the first is used
        let mut instrs: Vec<_> = (0..20).map(|i| tex(4 + i, 1, 0)).collect();
        instrs.extend((0..20).map(|i| fadd(2, 2, 4 + i)));
        // One that's done long before them and needed for the last of them
        instrs.insert(18, rcp(gpr(30, 1).into(), 1));
        instrs.insert(19, fadd(0, 30, 30));
        let instrs = assign(instrs);

        // Nobody waits before the first use, but for the reciprocal and for
        // those who still read the coordinates it is to replace. That is
        // never a barrier that has to do with what a texture returns.
        let mut results = 0_u8;
        for instr in &instrs[..18] {
            assert_eq!(instr.deps.wt_bar_mask, 0);
            results |= 1 << instr.deps.wr_bar().unwrap();
        }
        let bar = instrs[18].deps.wr_bar().unwrap();
        assert_ne!(instrs[19].deps.wt_bar_mask & (1 << bar), 0);
        assert_eq!(instrs[19].deps.wt_bar_mask & results, 0);

        // The first use waits for the first texture, not for the last
        let first = instrs[0].deps.wr_bar().unwrap();
        let last = instrs[21].deps.wr_bar().unwrap();
        assert_eq!(instrs[22].deps.wt_bar_mask, 1 << first);
        assert_ne!(first, last);
    }

    #[test]
    fn test_full_barriers() {
        // More than what fits on six barriers
        let mut instrs: Vec<_> = (0..500).map(|_| rcp(Dst::None, 0)).collect();
        instrs.push(fadd(0, 1, 1));
        let instrs = assign(instrs);
        let num_waits: u32 =
            instrs.iter().map(|i| i.deps.wt_bar_mask.count_ones()).sum();
        assert_eq!(num_waits, 500_u32.div_ceil(63));

        // The same with two for each instruction: everyone's source is
        // replaced after, and everyone's result is used
        let mut instrs: Vec<_> =
            (0..240).map(|i| rcp(gpr(4 + i, 1).into(), 0)).collect();
        instrs.push(fadd(0, 1, 1));
        instrs.extend((0..240).map(|i| fadd(1, 1, 4 + i)));
        assign(instrs);
    }

    #[test]
    fn test_full_barriers_of_one_instr() {
        // Six barriers, and only the oldest has room for one more
        let mut groups = BarGroups::new(400);
        for (group, len) in [62, 63, 63, 63, 63, 63].into_iter().enumerate() {
            let deps: Vec<_> = (0..len).map(|i| group * 63 + i).collect();
            for dep in &deps {
                groups.dep_group[*dep] = Some(group);
            }
            groups.groups.push(deps);
            groups.active.push(group);
        }
        let times = DepTimes {
            done: vec![0; 400],
            needed: vec![0; 400],
        };

        // The instruction can't wait for what it is about to signal itself
        let (rd_dep, wr_dep) = (390, 391);
        assert_eq!(groups.signal(rd_dep, rd_dep, &times), None);
        assert_eq!(groups.dep_group[rd_dep], Some(0));
        assert_eq!(groups.signal(wr_dep, rd_dep, &times), Some(1));
        assert_eq!(groups.active.len(), 6);
    }

    #[test]
    fn test_random_barriers() {
        let mut seed = 1_u32;
        let mut rand = |n: u32| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) % n
        };
        for i in 0..300 {
            let num_regs = 8 + i / 2;
            let num_kinds = 3 + i % 4;
            let instrs = (0..400).map(|_| match rand(num_kinds) {
                0 => rcp(gpr(rand(num_regs), 1).into(), rand(num_regs)),
                1 => tex(
                    rand(num_regs / 4) * 4,
                    1 + rand(4) as u8,
                    rand(num_regs / 2) * 2,
                ),
                _ => fadd(rand(num_regs), rand(num_regs), rand(num_regs)),
            });
            assign(instrs.collect());
        }
    }
}

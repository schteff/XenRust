//! Sends finished batches to the host GPU from a thread of their own: encoding and submitting
//! them took as long as walking the guest's commands, which can go on meanwhile.

use std::sync::mpsc::{Receiver, Sender as Channel, SyncSender, channel, sync_channel};

/// What a batch needs written to its arenas, its commands, and what to do once they are sent.
pub struct Batch {
    /// Arena number, buffer and bytes.
    pub writes: Vec<(usize, wgpu::Buffer, Vec<u8>)>,
    pub commands: Option<wgpu::CommandEncoder>,
    pub then: Option<Box<dyn FnOnce() + Send>>,
}

/// Batches may wait in line, so that a slow one does not hold the guest, but not pile up.
const IN_LINE: usize = 2;

pub struct Sender {
    batches: SyncSender<Batch>,
    /// Written arenas come back, to be filled again without asking the system for memory.
    back: Receiver<(usize, Vec<u8>)>,
    spare: [Vec<Vec<u8>>; 4],
}

impl Sender {
    pub fn new(queue: wgpu::Queue) -> Self {
        let (batches, work) = sync_channel::<Batch>(IN_LINE);
        let (used, back): (Channel<(usize, Vec<u8>)>, _) = channel();
        let run = move || {
            for batch in work {
                for (arena, buffer, bytes) in batch.writes {
                    queue.write_buffer(&buffer, 0, &bytes);
                    let _ = used.send((arena, bytes));
                }
                if let Some(commands) = batch.commands {
                    queue.submit(Some(commands.finish()));
                }
                if let Some(then) = batch.then {
                    then();
                }
            }
        };
        std::thread::Builder::new()
            .name("xenrust-gpu-send".into())
            .spawn(run)
            .expect("spawn the sending thread");
        Self {
            batches,
            back,
            spare: Default::default(),
        }
    }

    pub fn send(&self, batch: Batch) {
        // It fails only if the thread panicked, which the panic hook has reported.
        let _ = self.batches.send(batch);
    }

    /// Waits until everything sent so far is with the host GPU. Needed before touching what a
    /// waiting batch may still read.
    pub fn wait(&self) {
        let (done, all) = channel();
        self.send(Batch {
            writes: Vec::new(),
            commands: None,
            then: Some(Box::new(move || {
                let _ = done.send(());
            })),
        });
        let _ = all.recv();
    }

    /// An empty vector for `arena`, one that came back if there is any.
    pub fn vec(&mut self, arena: usize) -> Vec<u8> {
        for (arena, bytes) in self.back.try_iter() {
            self.spare[arena].push(bytes);
        }
        let mut v = self.spare[arena].pop().unwrap_or_default();
        v.clear();
        v
    }
}

/// Another test's device must not meet the one the thread still has: waits for the thread's end.
#[cfg(test)]
impl Drop for Sender {
    fn drop(&mut self) {
        self.batches = sync_channel(0).0;
        while self.back.recv().is_ok() {}
    }
}

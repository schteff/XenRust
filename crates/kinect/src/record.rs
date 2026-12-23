//! Records what the Kinect's cameras saw to a file (`XENRUST_KINECT_RECORD`) and plays it back in
//! place of the Kinect (`XENRUST_KINECT_REPLAY`), so that a change to the tracking can be tried on
//! the same movements again.
//!
//! The file holds one picture after the other: when it was taken (ns, `u64`), up in camera space
//! (3 `f32`), whether there is a depth picture (`u8`), the colour picture (RGB) and the depth
//! picture (mm, `u16`), all little-endian. It takes about 46 MB a second.

use std::error::Error;
use std::fs::File;
use std::io::{ErrorKind, Read, Seek, Write};
use std::path::Path;
use std::sync::mpsc::{SyncSender, TrySendError, sync_channel};
use std::time::Duration;

use crate::pose::{HEIGHT, WIDTH};

const PIXELS: usize = WIDTH * HEIGHT;
const HEAD: usize = 8 + 3 * 4 + 1;

/// What the cameras saw at one moment.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Picture {
    /// Since the Kinect was opened.
    pub at: Duration,
    pub up: [f32; 3],
    pub rgb: Vec<u8>,
    pub depth_mm: Option<Vec<u16>>,
}

impl Picture {
    fn write(&self, to: &mut impl Write) -> std::io::Result<()> {
        let mut head = (self.at.as_nanos() as u64).to_le_bytes().to_vec();
        head.extend(self.up.iter().flat_map(|v| v.to_le_bytes()));
        head.push(self.depth_mm.is_some().into());
        to.write_all(&head)?;
        to.write_all(&self.rgb)?;
        let depth = self.depth_mm.iter().flatten();
        to.write_all(&depth.flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
    }

    fn read(from: &mut impl Read) -> std::io::Result<Self> {
        let mut head = [0; HEAD];
        from.read_exact(&mut head)?;
        let (at, rest) = head.split_at(8);
        let mut rgb = vec![0; PIXELS * 3];
        from.read_exact(&mut rgb)?;
        let depth_mm = if rest[12] == 0 {
            None
        } else {
            let mut bytes = vec![0; PIXELS * 2];
            from.read_exact(&mut bytes)?;
            let values = bytes.as_chunks::<2>().0;
            Some(values.iter().map(|&b| u16::from_le_bytes(b)).collect())
        };
        Ok(Picture {
            at: Duration::from_nanos(u64::from_le_bytes(at.try_into().unwrap_or_default())),
            up: std::array::from_fn(|i| f32::from_le_bytes(rest.as_chunks().0[i])),
            rgb,
            depth_mm,
        })
    }
}

/// A recording being made. A thread writes it, so the disk never holds up the game; every picture
/// is on disk once written, so ending the game by closing its window costs the last few at most.
pub(crate) struct Recorder(SyncSender<Picture>);

impl Recorder {
    /// Refuses a file that is there already.
    pub fn create(path: &Path) -> std::io::Result<Self> {
        let mut file = File::create_new(path)?;
        let (tx, rx) = sync_channel::<Picture>(60);
        std::thread::spawn(move || {
            for p in rx {
                if let Err(e) = p.write(&mut file) {
                    eprintln!("[kinect] the recording stopped: {e}");
                    return;
                }
            }
        });
        Ok(Recorder(tx))
    }

    pub fn push(&self, p: Picture) {
        if let Err(TrySendError::Full(_)) = self.0.try_send(p) {
            eprintln!("[kinect] the disk is too slow: a picture was not recorded");
        }
    }
}

/// A recording being played, over and over.
pub(crate) struct Player {
    file: File,
    /// Where the recording's clock was at the start of this round, and the last picture's time.
    round: Duration,
    last: Duration,
}

impl Player {
    pub fn open(path: &Path) -> std::io::Result<Self> {
        Ok(Player {
            file: File::open(path)?,
            round: Duration::ZERO,
            last: Duration::ZERO,
        })
    }

    /// The next picture. After the last one it starts over, with later times.
    pub fn next(&mut self) -> Result<Picture, Box<dyn Error>> {
        let mut p = match Picture::read(&mut self.file) {
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => {
                self.file.rewind()?;
                self.round = self.last;
                Picture::read(&mut self.file).map_err(|_| "no picture in the recording")?
            }
            p => p?,
        };
        p.at += self.round;
        self.last = p.at;
        Ok(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recording_plays_back_what_was_recorded_and_starts_over() {
        let path = std::env::temp_dir().join(format!("xenrust-kinect-{}", std::process::id()));
        let picture = |n: u8| Picture {
            at: Duration::from_nanos(1_000_000_007 + u64::from(n) * 33_333_333),
            up: [0.1, 0.9, -f32::from(n)],
            rgb: (0..PIXELS * 3).map(|i| (i % 251) as u8 ^ n).collect(),
            // The depth camera starts later than the colour camera.
            depth_mm: (n > 0).then(|| (0..PIXELS).map(|i| i as u16 ^ u16::from(n)).collect()),
        };
        let recorder = Recorder::create(&path).unwrap();
        for n in 0..3 {
            recorder.push(picture(n));
        }
        assert!(Recorder::create(&path).is_err(), "never writes over one");
        let size = (3 * (HEAD + PIXELS * 3) + 2 * PIXELS * 2) as u64;
        for _ in 0..500 {
            if std::fs::metadata(&path).unwrap().len() == size {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(std::fs::metadata(&path).unwrap().len(), size);
        // The game was closed in the middle of the third picture.
        let file = File::options().write(true).open(&path).unwrap();
        file.set_len(size - 1).unwrap();
        let mut player = Player::open(&path).unwrap();
        let played: Vec<Picture> = (0..3).map(|_| player.next().unwrap()).collect();
        file.set_len(0).unwrap();
        let empty = Player::open(&path).unwrap().next();
        drop((recorder, player, file));
        let _ = std::fs::remove_file(&path);
        assert!(played[0] == picture(0) && played[1] == picture(1));
        assert!(played[2].rgb == picture(0).rgb, "starts over");
        assert_eq!(played[2].at, picture(1).at + picture(0).at);
        assert!(empty.is_err(), "nothing to play");
    }
}

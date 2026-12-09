//! The compiler's two standard streams, taken for the result.
//!
//! Upstream writes results to standard output by three routes (`safe_println!` in its driver, `print!` behind
//! `OutFileName::Stdout`, plain `println!` in passes) and text that is not a diagnostic to standard error with
//! `eprint!`. No socket covers them, so the bytes are taken where they all arrive: descriptors 1 and 2. For the
//! length of the compile each is a file beside the scratch directory; afterwards the file is read, removed, the
//! stream the process was started with is put back, and the same bytes are written to it, so whoever reads the
//! run's own log sees what they saw before.
//!
//! Text written before a trap (a stack that ran out, a runner that stopped the program) stays in the file and is
//! lost with it. A panic is not a trap: it unwinds through `Held`, which gives the streams back on the way.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

/// What the compiler wrote to its standard streams during a run. The default is "nothing": a run that never
/// started the compiler.
#[derive(Default)]
pub struct Texts {
    /// Every byte written to standard output, in order.
    pub output: Vec<u8>,
    /// Every byte written to standard error, in order. Diagnostics are not among them: they are collected in
    /// memory and never reach the stream.
    pub error: Vec<u8>,
}

/// Both streams held aside. Dropping it gives them back, so no way out of a run leaves a stream that is a file.
pub struct Held {
    output: Stream,
    error: Stream,
}

impl Held {
    /// Takes both streams. The two files are named after `beside`, a path the caller owns, and lie next to it.
    pub fn take(beside: &Path) -> io::Result<Self> {
        let output = Stream::take(Which::Output, beside.with_extension("standard-output"))?;
        let error = Stream::take(Which::Error, beside.with_extension("standard-error"))?;
        Ok(Self { output, error })
    }

    /// Gives both streams back and returns what was written to each.
    pub fn give_back(mut self) -> io::Result<Texts> {
        let output = self.output.give_back()?;
        let error = self.error.give_back()?;
        Ok(Texts { output, error })
    }
}

#[derive(Clone, Copy)]
enum Which {
    Output,
    Error,
}

impl Which {
    fn descriptor(self) -> i32 {
        match self {
            Self::Output => 1,
            Self::Error => 2,
        }
    }

    /// Standard output is buffered by line in this process; what the buffer holds belongs to whichever side of
    /// a switch it was written on.
    fn flush(self) -> io::Result<()> {
        match self {
            Self::Output => io::stdout().flush(),
            Self::Error => io::stderr().flush(),
        }
    }

    fn write(self, text: &[u8]) -> io::Result<()> {
        match self {
            Self::Output => io::stdout().write_all(text),
            Self::Error => io::stderr().write_all(text),
        }?;
        self.flush()
    }
}

/// Where the stream the process was started with is, while a file stands in for it.
enum Original {
    /// Waiting at this descriptor.
    Aside(i32),
    /// Back at its own descriptor.
    InPlace,
}

struct Stream {
    which: Which,
    file: PathBuf,
    original: Original,
}

impl Stream {
    fn take(which: Which, file: PathBuf) -> io::Result<Self> {
        which.flush()?;
        let aside = descriptors::put_file_in_place(which.descriptor(), &file)?;
        Ok(Self { which, file, original: Original::Aside(aside) })
    }

    /// Puts the original stream back, and returns what the file gathered after writing it to that stream. A
    /// second call finds nothing to do.
    fn give_back(&mut self) -> io::Result<Vec<u8>> {
        let Original::Aside(aside) = self.original else { return Ok(Vec::new()) };

        self.which.flush()?;
        descriptors::put_back(self.which.descriptor(), aside)?;
        self.original = Original::InPlace;

        let text = fs::read(&self.file)?;
        fs::remove_file(&self.file)?;
        self.which.write(&text)?;
        Ok(text)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // On the way out of a panic or a failure there is nobody to tell; the first error is the one reported.
        let _ = self.give_back();
    }
}

/// Under the run contract: `fd_renumber` is the one call of WASI preview 1 that moves a descriptor, and it
/// closes the number it moves from. So the original stream is moved onto a descriptor opened for the purpose,
/// which leaves the stream's own number closed, and the file opened next takes that number: the runner gives a
/// new descriptor the lowest closed number (`harness/sabi-wasi/src/lib.rs`, where descriptors are added). A runner
/// that numbers otherwise must accept a closed number as the target of `fd_renumber`, which is tried second.
#[cfg(target_os = "wasi")]
mod descriptors {
    use std::fs::File;
    use std::io;
    use std::os::fd::IntoRawFd;
    use std::path::Path;

    #[link(wasm_import_module = "wasi_snapshot_preview1")]
    unsafe extern "C" {
        /// Moves the open descriptor `from` to the number `to`, closing what `to` was. Answers an error number,
        /// zero for none.
        safe fn fd_renumber(from: i32, to: i32) -> i32;
    }

    fn renumber(from: i32, to: i32) -> io::Result<()> {
        match fd_renumber(from, to) {
            0 => Ok(()),
            error_number => Err(io::Error::other(format!("fd_renumber({from}, {to}) answered error number {error_number}"))),
        }
    }

    /// Makes `file` and puts it at `descriptor`. Returns the number the original stream waits at.
    pub fn put_file_in_place(descriptor: i32, file: &Path) -> io::Result<i32> {
        let aside = File::create(file)?.into_raw_fd();
        renumber(descriptor, aside)?;

        let opened = File::create(file)?.into_raw_fd();
        if opened != descriptor {
            renumber(opened, descriptor)?;
        }
        Ok(aside)
    }

    /// Puts the original stream back at `descriptor`, which closes the file's descriptor there.
    pub fn put_back(descriptor: i32, aside: i32) -> io::Result<()> {
        renumber(aside, descriptor)
    }
}

/// In the native tools: the C library's `dup` and `dup2`, which the standard library links and does not offer.
#[cfg(unix)]
mod descriptors {
    use std::ffi::c_int;
    use std::fs::File;
    use std::io;
    use std::os::fd::AsRawFd;
    use std::path::Path;

    unsafe extern "C" {
        /// A second descriptor for what `descriptor` is open on, or -1.
        safe fn dup(descriptor: c_int) -> c_int;
        /// Makes `to` a descriptor for what `from` is open on, closing what `to` was. Answers `to`, or -1.
        safe fn dup2(from: c_int, to: c_int) -> c_int;
        safe fn close(descriptor: c_int) -> c_int;
    }

    /// Makes `file` and puts it at `descriptor`. Returns the number the original stream waits at.
    pub fn put_file_in_place(descriptor: i32, file: &Path) -> io::Result<i32> {
        let aside = dup(descriptor);
        if aside < 0 {
            return Err(io::Error::last_os_error());
        }

        let opened = File::create(file)?;
        if dup2(opened.as_raw_fd(), descriptor) < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(aside)
    }

    /// Puts the original stream back at `descriptor`, which closes the file's descriptor there.
    pub fn put_back(descriptor: i32, aside: i32) -> io::Result<()> {
        if dup2(aside, descriptor) < 0 {
            return Err(io::Error::last_os_error());
        }
        close(aside);
        Ok(())
    }
}

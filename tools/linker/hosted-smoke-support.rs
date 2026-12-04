//! Models destructor unwinding through a function selected from a Rust archive.

use std::cell::Cell;

struct MarkDrop<'a>(&'a Cell<u32>);

impl Drop for MarkDrop<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

#[inline(never)]
pub fn unwind(marks: &Cell<u32>) -> ! {
    let _mark = MarkDrop(marks);
    std::panic::resume_unwind(Box::new("Bald compatibility fixture"));
}

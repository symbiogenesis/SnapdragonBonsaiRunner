//! Serialize bounded JSON without first retaining an oversized encoded document.

#![expect(
    clippy::redundant_pub_crate,
    reason = "Share the bounded encoder only within the native application."
)]

use std::io::{self, Write};

pub(crate) fn to_vec_with_capacity(
    value: &(impl serde::Serialize + ?Sized),
    limit: usize,
    initial_capacity: usize,
) -> Result<Vec<u8>, serde_json::Error> {
    let mut writer =
        BoundedWriter::with_capacity(limit, initial_capacity).map_err(serde_json::Error::io)?;
    writer.write_json(value)?;
    Ok(writer.into_vec())
}

pub(crate) struct BoundedWriter {
    bytes: Vec<u8>,
    limit: usize,
}

impl BoundedWriter {
    pub(crate) fn with_capacity(limit: usize, initial_capacity: usize) -> io::Result<Self> {
        let mut bytes = Vec::new();
        let reserve = initial_capacity.min(limit);
        if reserve > 0 {
            bytes
                .try_reserve_exact(reserve)
                .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
        }
        Ok(Self { bytes, limit })
    }

    pub(crate) const fn remaining(&self) -> usize {
        self.limit.saturating_sub(self.bytes.len())
    }

    pub(crate) fn write_json(
        &mut self,
        value: &(impl serde::Serialize + ?Sized),
    ) -> Result<(), serde_json::Error> {
        serde_json::to_writer(self, value)
    }

    pub(crate) fn write_raw(&mut self, bytes: &[u8]) -> Result<(), serde_json::Error> {
        self.write_all(bytes).map_err(serde_json::Error::io)
    }

    pub(crate) fn into_vec(self) -> Vec<u8> {
        self.bytes
    }
}

impl Write for BoundedWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let required = self
            .bytes
            .len()
            .checked_add(bytes.len())
            .filter(|required| *required <= self.limit)
            .ok_or_else(|| io::Error::from(io::ErrorKind::FileTooLarge))?;
        if required > self.bytes.capacity() {
            // Retain amortized growth, but never request capacity past the
            // encoded-byte limit, including expansion of escaped characters.
            let capacity = self
                .bytes
                .capacity()
                .saturating_mul(2)
                .max(1024)
                .max(required)
                .min(self.limit);
            self.bytes
                .try_reserve_exact(capacity - self.bytes.len())
                .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_output_preserves_bytes_and_enforces_exact_encoded_limits()
    -> Result<(), serde_json::Error> {
        for text in ["", "Plain text", "雨 🌱", "\0\n\t\\\""] {
            let value = serde_json::json!({"text": text, "values": [true, false, null]});
            let expected = serde_json::to_vec(&value)?;
            for initial_capacity in [0, expected.len()] {
                let exact = to_vec_with_capacity(&value, expected.len(), initial_capacity)?;
                assert_eq!(exact, expected);
                assert!(exact.capacity() <= expected.len());
                assert_eq!(
                    to_vec_with_capacity(&value, expected.len() + 1, initial_capacity)?,
                    expected
                );
                for limit in [0, expected.len() - 1] {
                    assert_eq!(
                        to_vec_with_capacity(&value, limit, initial_capacity)
                            .err()
                            .and_then(|error| error.io_error_kind()),
                        Some(io::ErrorKind::FileTooLarge)
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn rejected_json_stops_visiting_values_and_preserves_bounded_storage() -> io::Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct Observed<'a>(&'a AtomicUsize);
        impl serde::Serialize for Observed<'_> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                self.0.fetch_add(1, Ordering::Relaxed);
                serializer.serialize_str("\0\0\0\0\0\0\0\0")
            }
        }
        let visited = AtomicUsize::new(0);
        let values: [_; 100] = std::array::from_fn(|_| Observed(&visited));
        assert_eq!(
            to_vec_with_capacity(&values.as_slice(), 128, 0)
                .err()
                .and_then(|error| error.io_error_kind()),
            Some(io::ErrorKind::FileTooLarge)
        );
        assert!(visited.load(Ordering::Relaxed) < values.len());

        let mut writer = BoundedWriter {
            bytes: Vec::new(),
            limit: 1024,
        };
        for _ in 0..100 {
            writer.write_all(b"0123456789")?;
            assert!(writer.bytes.capacity() <= writer.limit);
        }
        assert_eq!(
            writer.write_all(&[0; 25]).err().map(|error| error.kind()),
            Some(io::ErrorKind::FileTooLarge)
        );
        assert_eq!(writer.bytes.len(), 1000);
        assert!(writer.bytes.capacity() <= writer.limit);
        Ok(())
    }
}

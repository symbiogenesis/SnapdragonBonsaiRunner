//! Freeze and replay the model-bound image bytes using the normal WIC decoder.
use std::{fs, io, path::Path};

const CASES: [&str; 6] = [
    "queue-cards",
    "weekly-bars",
    "sensor-map",
    "alert-trays",
    "route-lengths",
    "transfer-map",
];

fn replay(mut consume: impl FnMut(&str, &[u8]) -> io::Result<()>) -> io::Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/fixtures/zwz2/source");
    for id in CASES {
        let media = super::decode_image(&root.join(format!("{id}.png")))
            .map_err(|code| io::Error::other(format!("WIC failed for {id}: {code}")))?;
        assert_eq!((media.width, media.height), (1280, 640), "{id}");
        let [frame] = media.frames.as_slice() else {
            return Err(io::Error::other(format!("Expected one image for {id}")));
        };
        consume(id, &frame.png_bytes)?;
    }
    Ok(())
}

#[test]
fn zwz2_normalized_pngs_replay_through_wic() -> io::Result<()> {
    let frozen = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/fixtures/zwz2/normalized");
    replay(|id, png| {
        if fs::read(frozen.join(format!("{id}.png")))? != png {
            return Err(io::Error::other(format!(
                "Normalized image changed for {id}"
            )));
        }
        Ok(())
    })
}

#[test]
#[ignore = "fixture authoring writes six new images to BONSAI_ZWZ2_EXPORT_DIR"]
fn export_zwz2_normalized_pngs() -> io::Result<()> {
    use std::io::Write;
    let output = std::env::var_os("BONSAI_ZWZ2_EXPORT_DIR")
        .ok_or_else(|| io::Error::other("Set BONSAI_ZWZ2_EXPORT_DIR to a new directory"))?;
    let output = Path::new(&output);
    fs::create_dir(output)?;
    replay(|id, png| fs::File::create_new(output.join(format!("{id}.png")))?.write_all(png))
}

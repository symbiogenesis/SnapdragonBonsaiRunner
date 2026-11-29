//! Strict JSON and multipart supported subsets; all payloads stay in memory.

use crate::{ASR_MODEL, Kind, Request, TTS_MODEL, http::Error, wave};
use serde::Deserialize;
use std::borrow::Cow;

pub(super) enum Prepared<'a> {
    Health,
    Transcribe(&'a [f32]),
    Synthesize(SynthesisRequest<'a>),
}

impl Prepared<'_> {
    pub(super) fn streaming_pcm(&self) -> bool {
        matches!(self, Self::Synthesize(speech) if speech.response_format == "pcm")
    }

    pub(super) fn engine_request(&self) -> Option<Request<'_>> {
        match self {
            Self::Health => None,
            Self::Transcribe(samples) => Some(Request::Transcribe {
                samples,
                sample_rate: 16_000,
            }),
            Self::Synthesize(speech) => Some(Request::Synthesize {
                text: &speech.input,
                voice_description: &speech.voice_description,
                language: &speech.language,
            }),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SynthesisRequest<'a> {
    #[serde(borrow)]
    model: Cow<'a, str>,
    #[serde(borrow)]
    input: Cow<'a, str>,
    #[serde(borrow)]
    voice_description: Cow<'a, str>,
    #[serde(borrow)]
    language: Cow<'a, str>,
    #[serde(borrow)]
    response_format: Cow<'a, str>,
}

struct SynthesisRequestVisitor;

impl<'de> serde::de::Visitor<'de> for SynthesisRequestVisitor {
    type Value = SynthesisRequest<'de>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a speech request object")
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
        // Derived structs also accept positional arrays. Require named fields
        // while retaining duplicate detection and borrowing of unescaped text.
        SynthesisRequest::deserialize(serde::de::value::MapAccessDeserializer::new(map))
    }
}

pub(super) fn validate_media(kind: Kind, media: &str) -> Result<(), Error> {
    match kind {
        Kind::Canary => {
            let _ = parse_multipart_boundary(media)?;
            Ok(())
        }
        Kind::QwenTts => {
            if media.eq_ignore_ascii_case("application/json")
                || media.eq_ignore_ascii_case("application/json; charset=utf-8")
            {
                Ok(())
            } else {
                Err(Error::new(415, "unsupported_media_type"))
            }
        }
    }
}

pub(super) fn parse_synthesis_request<'a>(
    media: &str,
    bytes: &'a [u8],
) -> Result<SynthesisRequest<'a>, Error> {
    validate_media(Kind::QwenTts, media)?;
    let mut input = serde_json::Deserializer::from_slice(bytes);
    let speech = serde::Deserializer::deserialize_map(&mut input, SynthesisRequestVisitor)
        .map_err(|_| Error::bad("invalid_json"))?;
    input.end().map_err(|_| Error::bad("invalid_json"))?;
    if speech.model != TTS_MODEL {
        return Err(Error::bad("unsupported_model"));
    }
    if !matches!(speech.response_format.as_ref(), "wav" | "pcm") {
        return Err(Error::bad("unsupported_audio_format"));
    }
    if speech.language != "Auto" {
        return Err(Error::bad("unsupported_language"));
    }
    if !is_valid_bounded_text(&speech.input, 2048) {
        return Err(Error::bad("text_limit"));
    }
    if !is_valid_bounded_text(&speech.voice_description, 1024) {
        return Err(Error::bad("voice_description_limit"));
    }
    Ok(speech)
}

pub(super) fn decode_transcription_audio<'a>(
    media: &str,
    bytes: &[u8],
    samples: &'a mut Vec<f32>,
) -> Result<&'a [f32], Error> {
    // Multipart errors must not leave samples from an earlier request visible.
    samples.clear();
    wave::decode(multipart_audio_bytes(media, bytes)?, samples)
}

fn is_valid_bounded_text(value: &str, limit: usize) -> bool {
    !value.trim().is_empty()
        && !value.contains('\0')
        && value.chars().take(limit + 1).count() <= limit
}

fn parse_multipart_boundary(media: &str) -> Result<&str, Error> {
    let (name, parameter) = media
        .split_once(';')
        .ok_or(Error::new(415, "unsupported_media_type"))?;
    if !name
        .trim_end_matches([' ', '\t'])
        .eq_ignore_ascii_case("multipart/form-data")
    {
        return Err(Error::new(415, "unsupported_media_type"));
    }
    let (name, value) = parameter
        .trim_matches([' ', '\t'])
        .split_once('=')
        .ok_or(Error::new(415, "unsupported_media_type"))?;
    if !name.eq_ignore_ascii_case("boundary") {
        return Err(Error::new(415, "unsupported_media_type"));
    }
    let value = if let Some(quoted) = value.strip_prefix('"') {
        quoted
            .strip_suffix('"')
            .ok_or(Error::new(415, "unsupported_media_type"))?
    } else {
        value
    };
    if value.is_empty()
        || value.len() > 70
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return Err(Error::new(415, "unsupported_media_type"));
    }
    Ok(value)
}

fn split_bytes<'a>(bytes: &'a [u8], delimiter: &[u8]) -> impl Iterator<Item = &'a [u8]> {
    let mut remaining = Some(bytes);
    let finder = memchr::memmem::Finder::new(delimiter);
    std::iter::from_fn(move || {
        let bytes = remaining.take()?;
        Some(finder.find(bytes).map_or(bytes, |index| {
            remaining = Some(&bytes[index + delimiter.len()..]);
            &bytes[..index]
        }))
    })
}

const fn trim_http_whitespace(mut bytes: &[u8]) -> &[u8] {
    while let [b' ' | b'\t', rest @ ..] = bytes {
        bytes = rest;
    }
    while let [rest @ .., b' ' | b'\t'] = bytes {
        bytes = rest;
    }
    bytes
}

fn multipart_parts<'a>(bytes: &'a [u8], separator: &[u8]) -> Result<[Option<&'a [u8]>; 3], Error> {
    // The protocol allows only model, file and optional language. Do not first
    // collect an attacker-controlled number of delimiter matches into a Vec.
    let mut split = split_bytes(bytes, separator);
    let parts = std::array::from_fn(|_| split.next());
    if parts[1].is_none() || split.next().is_some() {
        return Err(Error::bad("invalid_multipart"));
    }
    Ok(parts)
}

fn multipart_audio_bytes<'a>(media: &str, body: &'a [u8]) -> Result<&'a [u8], Error> {
    let boundary = parse_multipart_boundary(media)?.as_bytes();
    let sep_len = boundary.len() + 6;
    let mut separator_buf = [0_u8; 76];
    separator_buf[..4].copy_from_slice(b"\r\n--");
    separator_buf[4..4 + boundary.len()].copy_from_slice(boundary);
    separator_buf[4 + boundary.len()..sep_len].copy_from_slice(b"\r\n");
    let separator = &separator_buf[..sep_len];
    let start = &separator[2..];

    let end_len = boundary.len() + 8;
    let mut end_buf = [0_u8; 78];
    end_buf[..4].copy_from_slice(b"\r\n--");
    end_buf[4..4 + boundary.len()].copy_from_slice(boundary);
    end_buf[4 + boundary.len()..end_len].copy_from_slice(b"--\r\n");
    let end = &end_buf[..end_len];

    let interior = body
        .strip_circumfix(start, end)
        .ok_or(Error::bad("invalid_multipart"))?;
    // The first closing delimiter must also be the final one. Searching through
    // the suffix catches a delimiter whose final CRLF overlaps that suffix;
    // otherwise valid PCM could hide an earlier MIME terminator inside a file.
    if memchr::memmem::find(&body[start.len()..], end) != Some(interior.len()) {
        return Err(Error::bad("invalid_multipart"));
    }
    let parts = multipart_parts(interior, separator)?;
    let mut model: Option<&'a [u8]> = None;
    let mut language: Option<&'a [u8]> = None;
    let mut file: Option<&'a [u8]> = None;
    for part in parts.into_iter().flatten() {
        let at = memchr::memmem::find(part, b"\r\n\r\n").ok_or(Error::bad("invalid_multipart"))?;
        if at > 1024 {
            return Err(Error::bad("invalid_multipart"));
        }
        let mut disposition: Option<&[u8]> = None;
        let mut content_type: Option<&[u8]> = None;
        for line in split_bytes(&part[..at], b"\r\n") {
            let colon = memchr::memchr(b':', line).ok_or(Error::bad("invalid_multipart"))?;
            let header_name = &line[..colon];
            let header_value = trim_http_whitespace(&line[colon + 1..]);
            let slot = if header_name.eq_ignore_ascii_case(b"content-disposition") {
                &mut disposition
            } else if header_name.eq_ignore_ascii_case(b"content-type") {
                &mut content_type
            } else {
                return Err(Error::bad("invalid_multipart"));
            };
            if slot.replace(header_value).is_some() {
                return Err(Error::bad("invalid_multipart"));
            }
        }
        let disposition = disposition.ok_or(Error::bad("invalid_multipart"))?;
        let (name, has_filename) = parse_disposition_field(disposition)?;
        if name == "file" {
            if !has_filename
                || content_type.is_none_or(|value| {
                    ![
                        b"audio/wav".as_slice(),
                        b"audio/x-wav",
                        b"application/octet-stream",
                    ]
                    .contains(&value)
                })
            {
                return Err(Error::bad("invalid_audio"));
            }
        } else if has_filename || content_type.is_some() {
            return Err(Error::bad("invalid_multipart"));
        }
        let field_slot = match name {
            "model" => &mut model,
            "language" => &mut language,
            "file" => &mut file,
            _ => return Err(Error::bad("invalid_multipart")),
        };
        if field_slot.replace(&part[at + 4..]).is_some() {
            return Err(Error::bad("invalid_multipart"));
        }
    }
    if model != Some(ASR_MODEL.as_bytes()) {
        return Err(Error::bad("unsupported_model"));
    }
    if language.is_some_and(|value| value != b"Auto") {
        return Err(Error::bad("unsupported_language"));
    }
    file.ok_or(Error::bad("invalid_audio"))
}

fn parse_disposition_field(bytes: &[u8]) -> Result<(&str, bool), Error> {
    let text = std::str::from_utf8(bytes).map_err(|_| Error::bad("invalid_multipart"))?;
    let value = text
        .strip_prefix("form-data;")
        .ok_or(Error::bad("invalid_multipart"))?
        .trim_start_matches([' ', '\t']);
    let value = value
        .strip_prefix("name=\"")
        .ok_or(Error::bad("invalid_multipart"))?;
    let (name, rest) = value
        .split_once('"')
        .ok_or(Error::bad("invalid_multipart"))?;
    if !matches!(name, "model" | "language" | "file") {
        return Err(Error::bad("invalid_multipart"));
    }
    if rest.is_empty() {
        return Ok((name, false));
    }
    let value = rest
        .strip_prefix(';')
        .ok_or(Error::bad("invalid_multipart"))?
        .trim_start_matches([' ', '\t']);
    let filename = value
        .strip_prefix("filename=\"")
        .and_then(|value| value.strip_suffix('"'))
        .ok_or(Error::bad("invalid_multipart"))?;
    if filename.is_empty() || filename.len() > 128 || filename.contains(['"', '\r', '\n', '\0']) {
        return Err(Error::bad("invalid_multipart"));
    }
    Ok((name, true))
}

#[cfg(test)]
mod tests {
    use super::{
        Cow, Error, TTS_MODEL, decode_transcription_audio, multipart_audio_bytes, multipart_parts,
        parse_synthesis_request, split_bytes,
    };

    #[test]
    fn multipart_syntax_accepts_only_http_whitespace_and_preserves_unicode_filenames() {
        assert_eq!(
            super::parse_multipart_boundary("multipart/form-data\t; \tboundary=a\t"),
            Ok("a")
        );
        assert_eq!(
            super::parse_disposition_field(
                "form-data;\tname=\"file\"; \tfilename=\"雨🌱.wav\"".as_bytes()
            ),
            Ok(("file", true))
        );
        for whitespace in [
            '\u{00a0}', '\u{2003}', '\u{0085}', '\u{000b}', '\u{000c}', '\r', '\n',
        ] {
            for value in [
                format!("multipart/form-data{whitespace}; boundary=a"),
                format!("multipart/form-data;{whitespace}boundary=a"),
                format!("multipart/form-data; boundary=a{whitespace}"),
            ] {
                assert_eq!(
                    super::parse_multipart_boundary(&value),
                    Err(Error::new(415, "unsupported_media_type"))
                );
            }
            for value in [
                format!("form-data;{whitespace}name=\"file\"; filename=\"clip.wav\""),
                format!("form-data; name=\"file\";{whitespace}filename=\"clip.wav\""),
            ] {
                assert_eq!(
                    super::parse_disposition_field(value.as_bytes()),
                    Err(Error::bad("invalid_multipart"))
                );
            }
        }
    }

    #[test]
    fn multipart_header_values_do_not_discard_control_whitespace() -> Result<(), Error> {
        let media = "multipart/form-data; boundary=a";
        let body = format!(
            "--a\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{}\r\n--a\r\nContent-Disposition: form-data; name=\"file\"; filename=\"雨🌱.wav\"\r\nContent-Type: audio/wav\r\n\r\naudio\r\n--a--\r\n",
            crate::ASR_MODEL
        );
        assert_eq!(multipart_audio_bytes(media, body.as_bytes())?, b"audio");
        for (name, value) in [
            ("Content-Disposition", "form-data; name=\"model\""),
            (
                "Content-Disposition",
                "form-data; name=\"file\"; filename=\"雨🌱.wav\"",
            ),
            ("Content-Type", "audio/wav"),
        ] {
            let line = format!("{name}: {value}\r\n");
            let expected_error = if name == "Content-Type" {
                "invalid_audio"
            } else {
                "invalid_multipart"
            };
            let valid = body.replacen(&line, &format!("{name}:\t {value} \t\r\n"), 1);
            assert_eq!(multipart_audio_bytes(media, valid.as_bytes())?, b"audio");
            for whitespace in [
                '\u{00a0}', '\u{2003}', '\u{0085}', '\u{000b}', '\u{000c}', '\r', '\n',
            ] {
                for invalid_line in [
                    format!("{name}: {whitespace}{value}\r\n"),
                    format!("{name}: {value}{whitespace}\r\n"),
                ] {
                    let invalid = body.replacen(&line, &invalid_line, 1);
                    assert_eq!(
                        multipart_audio_bytes(media, invalid.as_bytes()).err(),
                        Some(Error::bad(expected_error))
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn failed_multipart_clears_previous_recognition_samples() {
        let mut samples = vec![0.5; 16];
        assert_eq!(
            decode_transcription_audio("multipart/form-data; boundary=a", b"invalid", &mut samples)
                .err(),
            Some(Error::bad("invalid_multipart"))
        );
        assert_eq!(samples.len(), 0);
    }

    fn multipart_wave(payload: &[u8]) -> Result<Vec<u8>, Error> {
        let mut body = format!(
            "--a\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{}\r\n--a\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n",
            crate::ASR_MODEL
        )
        .into_bytes();
        body.extend_from_slice(
            &bonsai_audio::mono_pcm16_header(16_000, payload.len() / 2)
                .ok_or(Error::bad("invalid_fixture"))?,
        );
        body.extend_from_slice(payload);
        body.extend_from_slice(b"\r\n--a--\r\n");
        Ok(body)
    }

    #[test]
    fn multipart_rejects_early_closing_boundaries_and_recovers() -> Result<(), Error> {
        let media = "multipart/form-data; boundary=a";
        let mut samples = vec![0.5; 16];
        for payload in [b"\r\n--a--\r\n\0".as_slice(), b"\0\r\n--a--"] {
            let body = multipart_wave(payload)?;
            assert_eq!(
                decode_transcription_audio(media, &body, &mut samples).err(),
                Some(Error::bad("invalid_multipart"))
            );
            assert_eq!(samples, Vec::<f32>::new());
            // A rejected MIME body must not poison the next request or expose
            // samples retained before the malformed upload.
            assert_eq!(
                decode_transcription_audio(media, &multipart_wave(b"\0\0")?, &mut samples)?,
                &[0.0]
            );
        }
        Ok(())
    }

    #[test]
    fn multipart_closing_boundary_lookalikes_preserve_exact_borrowed_pcm() -> Result<(), Error> {
        for payload in [
            b"\r\n--ab--\r\n".as_slice(),
            b"\r\n--a--x\r\n",
            b"xx--a--\r\n\0",
        ] {
            let body = multipart_wave(payload)?;
            let file = multipart_audio_bytes("multipart/form-data; boundary=a", &body)?;
            let offset = body.len() - payload.len() - 44 - b"\r\n--a--\r\n".len();
            assert_eq!(file.as_ptr(), body[offset..].as_ptr());
            assert_eq!(
                bonsai_audio::mono_pcm16_data(file, 16_000, 480_000),
                Some(payload)
            );
        }
        Ok(())
    }

    #[test]
    fn synthesis_fields_borrow_plain_json_and_own_escaped_unicode() -> Result<(), Error> {
        let bytes = format!(
            r#"{{"model":"{TTS_MODEL}","input":"Hello 🌱","voice_description":"Warm and clear.","language":"Auto","response_format":"wav"}}"#
        );
        let speech = parse_synthesis_request("application/json", bytes.as_bytes())?;
        assert!(matches!(speech.model, Cow::Borrowed(_)));
        assert!(matches!(speech.input, Cow::Borrowed(_)));
        assert!(matches!(speech.voice_description, Cow::Borrowed(_)));
        assert!(matches!(speech.language, Cow::Borrowed(_)));
        assert!(matches!(speech.response_format, Cow::Borrowed(_)));
        assert_eq!(speech.input, "Hello 🌱");
        let escaped = bytes.replace("Hello 🌱", r"Hello \ud83c\udf31\n");
        let speech = parse_synthesis_request("application/json", escaped.as_bytes())?;
        assert!(matches!(speech.input, Cow::Owned(_)));
        assert_eq!(speech.input, "Hello 🌱\n");
        Ok(())
    }

    #[test]
    fn memory_multipart_parts_borrow_a_fixed_number_of_fields() -> Result<(), Error> {
        let bytes = b"model\r\n--a\r\nfile\r\n--a\r\nlanguage";
        let parts = multipart_parts(bytes, b"\r\n--a\r\n")?;
        assert_eq!(
            parts,
            [
                Some(&b"model"[..]),
                Some(&b"file"[..]),
                Some(&b"language"[..])
            ]
        );
        assert_eq!(parts[0].map(<[u8]>::as_ptr), Some(bytes.as_ptr()));
        assert_eq!(parts[1].map(<[u8]>::as_ptr), Some(bytes[12..].as_ptr()));
        assert_eq!(
            multipart_parts(b"model\r\n--a\r\nfile", b"\r\n--a\r\n")?,
            [Some(&b"model"[..]), Some(&b"file"[..]), None]
        );
        let mut lines = split_bytes(b"\r\nheader\r\n", b"\r\n");
        assert_eq!(lines.next(), Some(&b""[..]));
        assert_eq!(lines.next(), Some(&b"header"[..]));
        assert_eq!(lines.next(), Some(&b""[..]));
        assert_eq!(lines.next(), None);
        assert_eq!(lines.next(), None);
        Ok(())
    }

    #[test]
    fn memory_multipart_field_overflow_is_rejected_before_field_decoding() {
        let mut body = b"--a\r\n".to_vec();
        // Near the admitted wire limit, the old eager split retained over
        // 120,000 borrowed slices before discovering that only three fit.
        for _ in 0..120_000 {
            body.extend_from_slice(b"x\r\n--a\r\n");
        }
        body.extend_from_slice(b"invalid headers\r\n--a--\r\n");
        assert!(body.len() < 1024 * 1024);
        assert_eq!(
            multipart_audio_bytes("multipart/form-data; boundary=a", &body).err(),
            Some(Error::bad("invalid_multipart"))
        );
        assert_eq!(
            multipart_parts(b"only one field", b"\r\n--a\r\n").err(),
            Some(Error::bad("invalid_multipart"))
        );
    }
}

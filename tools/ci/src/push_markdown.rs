//! Structural Markdown integrity checks for outgoing Git snapshots.
//!
//! Enforces only defect-level invariants (unclosed fenced code blocks and
//! missing relative link targets outside code/comments) so prose and formatting
//! choices never produce false-positive push blocks.

use std::fs;
use std::path::{Component, Path, PathBuf};

use markdown_syntax::{
    Block, CodeBlockKind, HtmlContainerContent, Inline, LineIndex, LinkDestinationKind, Span,
};

use crate::Result;

const MAX_MARKDOWN_BYTES: u64 = 4 * 1024 * 1024;

pub(crate) fn check(source: &Path, markdown_paths: &[String]) -> Result<()> {
    for relative in markdown_paths {
        let path = source.join(relative);
        let metadata = match fs::symlink_metadata(&path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(format!("Cannot inspect {relative}: {error}")),
        };
        if metadata.is_dir() {
            continue;
        }
        if metadata.len() > MAX_MARKDOWN_BYTES {
            return Err(format!(
                "Push blocked: Markdown file {relative} exceeds 4 MiB bound."
            ));
        }
        let content = fs::read_to_string(&path)
            .map_err(|error| format!("Push blocked: cannot read {relative} as UTF-8: {error}"))?;
        check_document(source, relative, &content)?;
    }
    Ok(())
}

fn check_document(source: &Path, relative: &str, content: &str) -> Result<()> {
    let parsed = markdown_syntax::parse(content);
    let checker = DocumentChecker {
        source,
        relative,
        content,
        line_index: LineIndex::new(content),
    };
    checker.check_blocks(&parsed.document.children)
}

struct DocumentChecker<'a> {
    source: &'a Path,
    relative: &'a str,
    content: &'a str,
    line_index: LineIndex,
}

impl DocumentChecker<'_> {
    fn line_of(&self, span: Option<Span>) -> usize {
        span.map_or(1, |span| self.line_index.position(span.start).line)
    }

    fn check_blocks(&self, blocks: &[Block]) -> Result<()> {
        for block in blocks {
            self.check_block(block)?;
        }
        Ok(())
    }

    fn check_block(&self, block: &Block) -> Result<()> {
        match block {
            Block::Paragraph(node) => self.check_inlines(&node.children),
            Block::Heading(node) => self.check_inlines(&node.children),
            Block::Table(node) => {
                for row in &node.rows {
                    for cell in &row.cells {
                        self.check_inlines(&cell.children)?;
                    }
                }
                Ok(())
            }
            Block::LeafDirective(node) => self.check_inlines(&node.label),
            Block::BlockQuote(node) => self.check_blocks(&node.children),
            Block::Alert(node) => self.check_blocks(&node.children),
            Block::FootnoteDefinition(node) => self.check_blocks(&node.children),
            Block::List(node) => {
                for item in &node.children {
                    self.check_blocks(&item.children)?;
                }
                Ok(())
            }
            Block::ContainerDirective(node) => {
                self.check_inlines(&node.label)?;
                self.check_blocks(&node.children)
            }
            Block::HtmlContainer(node) => match &node.content {
                HtmlContainerContent::Blocks(children) => self.check_blocks(children),
                HtmlContainerContent::Inlines(children) => self.check_inlines(children),
            },
            Block::CodeBlock(cb) => {
                if matches!(cb.kind, CodeBlockKind::Fenced { .. }) {
                    let open_line = self.line_of(cb.meta.span);
                    let closed = cb
                        .meta
                        .span
                        .and_then(|span| self.content.get(span.start..span.end))
                        .is_some_and(|raw| line_count(raw) == line_count(&cb.value) + 2);
                    if !closed {
                        return Err(format!(
                            "Push blocked: {}:{open_line}: unclosed fenced code block.",
                            self.relative
                        ));
                    }
                }
                Ok(())
            }
            Block::Definition(def) => verify_destination(
                self.source,
                self.relative,
                self.line_of(def.meta.span),
                &def.destination,
            ),
            Block::HtmlBlock(_)
            | Block::ThematicBreak(_)
            | Block::MathBlock(_)
            | Block::Frontmatter(_)
            | Block::BlankLine(_) => Ok(()),
        }
    }

    fn check_inlines(&self, inlines: &[Inline]) -> Result<()> {
        for inline in inlines {
            self.check_inline(inline)?;
        }
        Ok(())
    }

    fn check_inline(&self, inline: &Inline) -> Result<()> {
        match inline {
            Inline::Link(link) => {
                if link.destination_kind != LinkDestinationKind::Omitted {
                    verify_destination(
                        self.source,
                        self.relative,
                        self.line_of(link.meta.span),
                        &link.destination,
                    )?;
                }
                self.check_inlines(&link.children)
            }
            Inline::Image(img) => {
                if img.destination_kind != LinkDestinationKind::Omitted {
                    verify_destination(
                        self.source,
                        self.relative,
                        self.line_of(img.meta.span),
                        &img.destination,
                    )?;
                }
                self.check_inlines(&img.alt)
            }
            Inline::Emphasis(node) => self.check_inlines(&node.children),
            Inline::Strong(node) => self.check_inlines(&node.children),
            Inline::Delete(node) => self.check_inlines(&node.children),
            Inline::Mark(node) => self.check_inlines(&node.children),
            Inline::LinkReference(node) => self.check_inlines(&node.children),
            Inline::InlineFootnote(node) => self.check_inlines(&node.children),
            Inline::ImageReference(node) => self.check_inlines(&node.alt),
            Inline::TextDirective(node) => self.check_inlines(&node.label),
            Inline::Code(_)
            | Inline::Html(_)
            | Inline::Autolink(_)
            | Inline::Math(_)
            | Inline::Text(_)
            | Inline::Escape(_)
            | Inline::CharacterReference(_)
            | Inline::Shortcode(_)
            | Inline::SoftBreak(_)
            | Inline::LineBreak(_)
            | Inline::FootnoteReference(_)
            | Inline::WikiLink(_)
            | Inline::Tag(_) => Ok(()),
        }
    }
}

fn line_count(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let bytes = text.as_bytes();
    let mut count = 0_usize;
    let mut index = 0_usize;
    while index < bytes.len() {
        match bytes[index] {
            b'\r' => {
                count += 1;
                if bytes.get(index + 1) == Some(&b'\n') {
                    index += 2;
                } else {
                    index += 1;
                }
            }
            b'\n' => {
                count += 1;
                index += 1;
            }
            _ => index += 1,
        }
    }
    if !bytes.ends_with(b"\n") && !bytes.ends_with(b"\r") {
        count += 1;
    }
    count
}

fn has_uri_scheme(target: &str) -> bool {
    let prefix = target.split(['/', '?', '#']).next().unwrap_or("");
    let Some((scheme, _)) = prefix.split_once(':') else {
        return false;
    };
    let mut chars = scheme.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    scheme.len() >= 2
        && first.is_ascii_alphabetic()
        && chars.all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '+' | '-' | '.'))
}

fn percent_decode(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0_usize;
    while index < bytes.len() {
        if bytes[index] == b'%'
            && index + 2 < bytes.len()
            && let (Some(hi), Some(lo)) =
                (hex_nibble(bytes[index + 1]), hex_nibble(bytes[index + 2]))
        {
            out.push((hi << 4) | lo);
            index += 3;
            continue;
        }
        out.push(bytes[index]);
        index += 1;
    }
    String::from_utf8(out).ok()
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn resolve_target_path(
    source: &Path,
    markdown_relative: &str,
    line: usize,
    path_part: &str,
) -> Result<PathBuf> {
    if path_part.contains('\\') {
        return Err(format!(
            "Push blocked: {markdown_relative}:{line}: Markdown link '{path_part}' uses backslashes; use '/'."
        ));
    }
    let mut components: Vec<String> = if path_part.starts_with('/') {
        Vec::new()
    } else {
        Path::new(markdown_relative)
            .parent()
            .into_iter()
            .flat_map(|parent| parent.components())
            .filter_map(|component| match component {
                Component::Normal(part) => part.to_str().map(str::to_owned),
                _ => None,
            })
            .collect()
    };

    for segment in path_part.split('/') {
        match segment {
            "" | "." => {}
            ".." => {
                if components.pop().is_none() {
                    return Err(format!(
                        "Push blocked: {markdown_relative}:{line}: relative link '{path_part}' escapes repository root."
                    ));
                }
            }
            other => components.push(other.to_owned()),
        }
    }

    let mut candidate = source.to_path_buf();
    for segment in components {
        candidate.push(segment);
    }
    Ok(candidate)
}

fn verify_destination(
    source: &Path,
    markdown_relative: &str,
    line: usize,
    raw_destination: &str,
) -> Result<()> {
    let trimmed = raw_destination.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') || has_uri_scheme(trimmed) {
        return Ok(());
    }
    let path_part = trimmed.split(['#', '?']).next().unwrap_or("");
    if path_part.is_empty() {
        return Ok(());
    }
    let raw_candidate = resolve_target_path(source, markdown_relative, line, path_part)?;
    if raw_candidate.exists() {
        return Ok(());
    }
    if let Some(decoded) = percent_decode(path_part)
        && decoded != path_part
    {
        let decoded_candidate = resolve_target_path(source, markdown_relative, line, &decoded)?;
        if decoded_candidate.exists() {
            return Ok(());
        }
    }
    Err(format!(
        "Push blocked: {markdown_relative}:{line}: relative link target '{path_part}' does not exist."
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;
    type Scratch = crate::impact::workspace::ScratchDir;

    #[test]
    fn push_markdown_detects_unclosed_fences_and_ignores_code_links() -> TestResult {
        let scratch = Scratch::new("Bonsai-PushMarkdown")?;
        fs::create_dir_all(scratch.0.join("docs"))?;
        fs::write(scratch.0.join("docs/real.md"), "# Real\n")?;
        fs::write(
            scratch.0.join("docs/good.md"),
            concat!(
                "# Good\n\n",
                "See [real](real.md#section), [root](/docs/real.md), [web](https://example.com),\n",
                "and inline `[ghost](missing.md)` or `` `[ghost2](missing2.md)` ``.\n",
                "<!-- [commented](missing3.md) -->\n\n",
                "```markdown\n",
                "[fenced](missing4.md)\n",
                "```\n\n",
                "````rust\n",
                "/// ```nested`\n",
                "fn ok() {}\n",
                "````\n",
            ),
        )?;
        assert!(
            check(
                &scratch.0,
                &["docs/good.md".into(), "docs/deleted.md".into()]
            )
            .is_ok()
        );

        fs::write(
            scratch.0.join("docs/unclosed.md"),
            "# Broken\n\n```rust\nfn missing_close() {}\n",
        )?;
        let fence_error = check(&scratch.0, &["docs/unclosed.md".into()])
            .err()
            .ok_or("Expected unclosed fence error.")?;
        assert!(
            fence_error.contains("unclosed fenced code block"),
            "{fence_error}"
        );

        fs::write(
            scratch.0.join("docs/broken-link.md"),
            "# Broken link\n\nSee [nope](does-not-exist.md).\n",
        )?;
        let link_error = check(&scratch.0, &["docs/broken-link.md".into()])
            .err()
            .ok_or("Expected broken link error.")?;
        assert!(link_error.contains("does-not-exist.md"), "{link_error}");

        fs::write(
            scratch.0.join("docs/escape.md"),
            "See [outside](../../outside.md).\n",
        )?;
        let escape_error = check(&scratch.0, &["docs/escape.md".into()])
            .err()
            .ok_or("Expected root-escape link error.")?;
        assert!(
            escape_error.contains("escapes repository root"),
            "{escape_error}"
        );
        Ok(())
    }

    #[test]
    fn push_markdown_handles_ast_edge_cases() -> TestResult {
        let scratch = Scratch::new("Bonsai-PushMarkdownEdge")?;
        fs::create_dir_all(scratch.0.join("docs"))?;
        fs::write(scratch.0.join("docs/real.md"), "# Real\n")?;
        fs::write(scratch.0.join("docs/path with spaces.md"), "# Spaces\n")?;
        fs::write(scratch.0.join("docs/foo(1).md"), "# Parens\n")?;

        // Valid complex links and closed container fences pass.
        fs::write(
            scratch.0.join("docs/ok.md"),
            concat!(
                "See [spaces](<path with spaces.md>) and [parens](foo(1).md).\n\n",
                "[ref]: real.md\n\n",
                "```\n```\n\n",
                "> ```rust\n",
                "> fn quoted() {}\n",
                "> ```\n",
            ),
        )?;
        check(&scratch.0, &["docs/ok.md".into()])?;

        // 1-line EOF unclosed fence.
        fs::write(scratch.0.join("docs/one-line-fence.md"), "```rust")?;
        let eof_fence = check(&scratch.0, &["docs/one-line-fence.md".into()])
            .err()
            .ok_or("Expected 1-line EOF unclosed fence error.")?;
        assert!(
            eof_fence.contains("docs/one-line-fence.md:1: unclosed fenced code block"),
            "{eof_fence}"
        );

        // 4-space indented fake closer inside unclosed fence.
        fs::write(
            scratch.0.join("docs/indented-closer.md"),
            "# Header\n\n```rust\nfn x() {}\n    ```\n",
        )?;
        let indented_fence = check(&scratch.0, &["docs/indented-closer.md".into()])
            .err()
            .ok_or("Expected unclosed fence error for 4-space indented closer.")?;
        assert!(
            indented_fence.contains("docs/indented-closer.md:3: unclosed fenced code block"),
            "{indented_fence}"
        );

        // Blockquote-unclosed fence.
        fs::write(
            scratch.0.join("docs/quote-unclosed.md"),
            "> # Header\n>\n> ```rust\n> fn x() {}\n",
        )?;
        let quote_fence = check(&scratch.0, &["docs/quote-unclosed.md".into()])
            .err()
            .ok_or("Expected blockquote unclosed fence error.")?;
        assert!(
            quote_fence.contains("docs/quote-unclosed.md:3: unclosed fenced code block"),
            "{quote_fence}"
        );

        // Nested image inside a valid link.
        fs::write(
            scratch.0.join("docs/nested-img.md"),
            "[![img](missing.png)](real.md)\n",
        )?;
        let nested_error = check(&scratch.0, &["docs/nested-img.md".into()])
            .err()
            .ok_or("Expected missing image error inside link.")?;
        assert!(nested_error.contains("missing.png"), "{nested_error}");

        // Reference link definition to missing target.
        fs::write(scratch.0.join("docs/broken-ref.md"), "[ref]: missing.md\n")?;
        let ref_error = check(&scratch.0, &["docs/broken-ref.md".into()])
            .err()
            .ok_or("Expected missing reference definition error.")?;
        assert!(ref_error.contains("missing.md"), "{ref_error}");

        // Backslash rejection.
        fs::write(
            scratch.0.join("docs/backslash.md"),
            "See [win](docs\\real.md).\n",
        )?;
        let backslash_error = check(&scratch.0, &["docs/backslash.md".into()])
            .err()
            .ok_or("Expected backslash rejection error.")?;
        assert!(
            backslash_error.contains("uses backslashes"),
            "{backslash_error}"
        );

        Ok(())
    }

    #[test]
    fn push_markdown_passes_every_repository_markdown_file() -> TestResult {
        let root = fs::canonicalize(crate::command::test_workspace_root())?;
        let mut stack = vec![root.clone()];
        let mut markdown = Vec::new();
        while let Some(dir) = stack.pop() {
            for entry in fs::read_dir(&dir)? {
                let entry = entry?;
                let path = entry.path();
                let rel = path
                    .strip_prefix(&root)?
                    .to_string_lossy()
                    .replace('\\', "/");
                if rel == ".git"
                    || rel == "target"
                    || rel == ".worktrees"
                    || rel.starts_with("third_party/")
                    || rel == "third_party"
                {
                    continue;
                }
                if entry.file_type()?.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|ext| {
                    ext.eq_ignore_ascii_case("md") || ext.eq_ignore_ascii_case("markdown")
                }) {
                    markdown.push(rel);
                }
            }
        }
        assert!(!markdown.is_empty());
        check(&root, &markdown).map_err(Into::into)
    }
}

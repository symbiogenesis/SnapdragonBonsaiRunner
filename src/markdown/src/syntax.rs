//! Linear-time pure-Rust syntax tokenizer for fenced and indented code blocks.
use bonsai_markdown_wire::{MAX_LANGUAGE_BYTES, SyntaxToken, is_valid_language_byte};
use std::ops::Range;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CStyleLang {
    C,
    Cpp,
    CSharp,
    Java,
    Go,
    Swift,
    Kotlin,
    Zig,
    Wgsl,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Language {
    Rust,
    Python,
    JavaScript,
    CStyle(CStyleLang),
    Shell,
    PowerShell,
    Sql,
    Json,
    Toml,
    Yaml,
    Markup,
    Css,
    Diff,
    Markdown,
    Plain,
}

impl Language {
    pub(crate) fn from_info(info: Option<&str>) -> Self {
        let Some(token) = info.and_then(|s| s.split_whitespace().next()) else {
            return Self::Plain;
        };
        let lower = token.to_ascii_lowercase();
        match lower.as_str() {
            "rs" | "rust" => Self::Rust,
            "py" | "python" | "py3" => Self::Python,
            "js" | "jsx" | "ts" | "tsx" | "mjs" | "cjs" | "javascript" | "typescript" => {
                Self::JavaScript
            }
            "c" | "h" => Self::CStyle(CStyleLang::C),
            "cpp" | "c++" | "cc" | "cxx" | "hpp" | "hh" => Self::CStyle(CStyleLang::Cpp),
            "cs" | "c#" | "csharp" => Self::CStyle(CStyleLang::CSharp),
            "java" => Self::CStyle(CStyleLang::Java),
            "go" | "golang" => Self::CStyle(CStyleLang::Go),
            "swift" => Self::CStyle(CStyleLang::Swift),
            "kt" | "kotlin" => Self::CStyle(CStyleLang::Kotlin),
            "zig" => Self::CStyle(CStyleLang::Zig),
            "wgsl" | "glsl" | "hlsl" => Self::CStyle(CStyleLang::Wgsl),
            "sh" | "bash" | "zsh" | "shell" | "console" => Self::Shell,
            "ps1" | "pwsh" | "powershell" => Self::PowerShell,
            "sql" | "sqlite" | "postgres" | "postgresql" | "mysql" | "tsql" => Self::Sql,
            "json" | "jsonc" | "jsonl" => Self::Json,
            "toml" => Self::Toml,
            "yaml" | "yml" => Self::Yaml,
            "html" | "htm" | "xml" | "svg" => Self::Markup,
            "css" | "scss" | "less" => Self::Css,
            "diff" | "patch" => Self::Diff,
            "md" | "markdown" => Self::Markdown,
            _ => Self::Plain,
        }
    }
}

pub(crate) fn sanitize_language(info: Option<&str>) -> String {
    let Some(token) = info.and_then(|s| s.split_whitespace().next()) else {
        return String::new();
    };
    if token.len() > MAX_LANGUAGE_BYTES || !token.bytes().all(is_valid_language_byte) {
        return String::new();
    }
    token.to_ascii_lowercase()
}

#[derive(Default)]
pub(crate) struct LexerState {
    block_comment_depth: usize,
    triple_quote: Option<u8>,
    in_markup_comment: bool,
    in_backtick_string: bool,
}

struct Emitter<'a, F> {
    line: &'a str,
    pos: usize,
    emit: F,
}

impl<'a, F: FnMut(Range<usize>, SyntaxToken)> Emitter<'a, F> {
    fn new(line: &'a str, emit: F) -> Self {
        Self { line, pos: 0, emit }
    }

    fn push_to(&mut self, end: usize, token: SyntaxToken) {
        let clamped = end.min(self.line.len());
        if clamped > self.pos && self.line.is_char_boundary(clamped) {
            (self.emit)(self.pos..clamped, token);
            self.pos = clamped;
        }
    }

    fn finish(mut self) {
        if self.pos < self.line.len() {
            self.push_to(self.line.len(), SyntaxToken::Plain);
        }
    }
}

pub(crate) fn tokenize_line(
    lang: Language,
    state: &mut LexerState,
    line: &str,
    emit: impl FnMut(Range<usize>, SyntaxToken),
) {
    if line.is_empty() {
        return;
    }
    let mut out = Emitter::new(line, emit);
    match lang {
        Language::Plain => out.push_to(line.len(), SyntaxToken::Plain),
        Language::Rust => tokenize_rust(state, line, &mut out),
        Language::Python => tokenize_python(state, line, &mut out),
        Language::JavaScript => tokenize_js(state, line, &mut out),
        Language::CStyle(c_lang) => tokenize_c_style(c_lang, state, line, &mut out),
        Language::Shell => tokenize_shell(line, &mut out),
        Language::PowerShell => tokenize_powershell(state, line, &mut out),
        Language::Sql => tokenize_sql(state, line, &mut out),
        Language::Json => tokenize_json(state, line, &mut out),
        Language::Toml => tokenize_toml(line, &mut out),
        Language::Yaml => tokenize_yaml(line, &mut out),
        Language::Markup => tokenize_markup(state, line, &mut out),
        Language::Css => tokenize_css(state, line, &mut out),
        Language::Diff => tokenize_diff(line, &mut out),
        Language::Markdown => tokenize_markdown_code(line, &mut out),
    }
    out.finish();
}

const fn is_ident_start_byte(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

const fn is_ident_continue_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn scan_ident_end(bytes: &[u8], start: usize) -> usize {
    let mut i = start;
    while i < bytes.len() && is_ident_continue_byte(bytes[i]) {
        i += 1;
    }
    i
}

fn scan_char_end(line: &str, pos: usize) -> usize {
    line[pos..]
        .chars()
        .next()
        .map_or(line.len(), |ch| pos + ch.len_utf8())
}

fn scan_quoted_end(line: &str, start: usize, quote: u8) -> usize {
    let bytes = line.as_bytes();
    let mut i = start + 1;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' {
            i = scan_char_end(line, i + 1);
        } else if b == quote {
            return i + 1;
        } else if b.is_ascii() {
            i += 1;
        } else {
            i = scan_char_end(line, i);
        }
    }
    line.len()
}

fn scan_raw_quoted_end(line: &str, start: usize, quote: u8) -> (usize, bool) {
    let bytes = line.as_bytes();
    let mut i = start;
    while i < bytes.len() {
        let b = bytes[i];
        if b == quote {
            return (i + 1, true);
        }
        if b.is_ascii() {
            i += 1;
        } else {
            i = scan_char_end(line, i);
        }
    }
    (line.len(), false)
}

fn scan_number_end(bytes: &[u8], start: usize) -> usize {
    let mut i = start;
    if i + 1 < bytes.len()
        && bytes[i] == b'0'
        && matches!(bytes[i + 1], b'x' | b'X' | b'b' | b'B' | b'o' | b'O')
    {
        i += 2;
        while i < bytes.len() && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
            i += 1;
        }
    } else {
        while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
            i += 1;
        }
        if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
        }
        if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
            let exp_start = i;
            i += 1;
            if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
                i += 1;
            }
            let digits_start = i;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
            if i == digits_start {
                i = exp_start;
            }
        }
    }
    while i < bytes.len() && is_ident_continue_byte(bytes[i]) {
        i += 1;
    }
    i
}

fn is_pascal_case(word: &str) -> bool {
    let bytes = word.as_bytes();
    bytes.first().is_some_and(u8::is_ascii_uppercase) && bytes.iter().any(u8::is_ascii_lowercase)
}

fn next_non_ws(bytes: &[u8], mut i: usize) -> Option<u8> {
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
        i += 1;
    }
    bytes.get(i).copied()
}

fn scan_c_block_comment_end(
    line: &str,
    start: usize,
    state: &mut LexerState,
    nested: bool,
) -> usize {
    let bytes = line.as_bytes();
    let mut i = start;
    while i < bytes.len() {
        if nested && i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            state.block_comment_depth += 1;
            i += 2;
        } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
            state.block_comment_depth = state.block_comment_depth.saturating_sub(1);
            i += 2;
            if state.block_comment_depth == 0 {
                return i;
            }
        } else if bytes[i].is_ascii() {
            i += 1;
        } else {
            i = scan_char_end(line, i);
        }
    }
    line.len()
}

fn scan_rust_raw_string(line: &str, start: usize) -> Option<usize> {
    let bytes = line.as_bytes();
    let mut i = start;
    if bytes.get(i) == Some(&b'b') {
        i += 1;
    }
    if bytes.get(i) != Some(&b'r') {
        return None;
    }
    i += 1;
    let mut hashes = 0_usize;
    while i < bytes.len() && bytes[i] == b'#' {
        hashes += 1;
        i += 1;
    }
    if bytes.get(i) != Some(&b'"') {
        return None;
    }
    i += 1;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            let mut matched = 0_usize;
            while matched < hashes && bytes.get(i + 1 + matched) == Some(&b'#') {
                matched += 1;
            }
            if matched == hashes {
                return Some(i + 1 + hashes);
            }
        }
        i = if bytes[i].is_ascii() {
            i + 1
        } else {
            scan_char_end(line, i)
        };
    }
    Some(line.len())
}

fn tokenize_rust<F: FnMut(Range<usize>, SyntaxToken)>(
    state: &mut LexerState,
    line: &str,
    out: &mut Emitter<'_, F>,
) {
    let bytes = line.as_bytes();
    let mut expect_fn_name = false;
    if state.block_comment_depth > 0 {
        let end = scan_c_block_comment_end(line, 0, state, true);
        out.push_to(end, SyntaxToken::Comment);
    }
    while out.pos < bytes.len() {
        let i = out.pos;
        let b = bytes[i];
        if matches!(b, b' ' | b'\t') {
            let mut j = i + 1;
            while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
                j += 1;
            }
            out.push_to(j, SyntaxToken::Plain);
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            out.push_to(bytes.len(), SyntaxToken::Comment);
            return;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            state.block_comment_depth = 1;
            let end = scan_c_block_comment_end(line, i + 2, state, true);
            out.push_to(end, SyntaxToken::Comment);
            continue;
        }
        if b == b'#'
            && (bytes.get(i + 1) == Some(&b'[')
                || (bytes.get(i + 1) == Some(&b'!') && bytes.get(i + 2) == Some(&b'[')))
        {
            let mut j = i + 2;
            let mut depth = 0_usize;
            while j < bytes.len() {
                if bytes[j] == b'[' {
                    depth += 1;
                } else if bytes[j] == b']' {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        j += 1;
                        break;
                    }
                }
                j = if bytes[j].is_ascii() {
                    j + 1
                } else {
                    scan_char_end(line, j)
                };
            }
            out.push_to(j, SyntaxToken::Attribute);
            continue;
        }
        if let Some(end) = scan_rust_raw_string(line, i) {
            expect_fn_name = false;
            out.push_to(end, SyntaxToken::String);
            continue;
        }
        if b == b'b' && bytes.get(i + 1) == Some(&b'"') {
            expect_fn_name = false;
            let end = scan_quoted_end(line, i + 1, b'"');
            out.push_to(end, SyntaxToken::String);
            continue;
        }
        if b == b'"' {
            expect_fn_name = false;
            let end = scan_quoted_end(line, i, b'"');
            out.push_to(end, SyntaxToken::String);
            continue;
        }
        if b == b'\'' {
            if let Some(next) = bytes.get(i + 1).copied()
                && is_ident_start_byte(next)
                && bytes.get(i + 2) != Some(&b'\'')
            {
                let ident_end = scan_ident_end(bytes, i + 1);
                if bytes.get(ident_end) != Some(&b'\'') {
                    out.push_to(ident_end, SyntaxToken::Attribute);
                    continue;
                }
            }
            let end = scan_quoted_end(line, i, b'\'');
            out.push_to(end, SyntaxToken::String);
            continue;
        }
        if b.is_ascii_digit() {
            expect_fn_name = false;
            let end = scan_number_end(bytes, i);
            out.push_to(end, SyntaxToken::Number);
            continue;
        }
        if is_ident_start_byte(b) {
            let end = scan_ident_end(bytes, i);
            let word = &line[i..end];
            if bytes.get(end) == Some(&b'!') && bytes.get(end + 1) != Some(&b'=') {
                expect_fn_name = false;
                out.push_to(end + 1, SyntaxToken::Attribute);
                continue;
            }
            let was_expect_fn = expect_fn_name;
            expect_fn_name = word == "fn";
            let token = match word {
                "fn" | "let" | "mut" | "pub" | "struct" | "enum" | "impl" | "trait" | "for"
                | "in" | "while" | "loop" | "match" | "if" | "else" | "return" | "use" | "mod"
                | "crate" | "super" | "self" | "Self" | "where" | "async" | "await" | "move"
                | "ref" | "const" | "static" | "type" | "unsafe" | "extern" | "as" | "break"
                | "continue" | "dyn" => SyntaxToken::Keyword,
                "true" | "false" | "None" | "Some" | "Ok" | "Err" => SyntaxToken::Number,
                "bool" | "char" | "str" | "i8" | "i16" | "i32" | "i64" | "i128" | "isize"
                | "u8" | "u16" | "u32" | "u64" | "u128" | "usize" | "f32" | "f64" | "String"
                | "Vec" | "Option" | "Result" | "Box" | "Arc" | "Rc" => SyntaxToken::Type,
                _ if was_expect_fn => SyntaxToken::Function,
                _ if is_pascal_case(word) => SyntaxToken::Type,
                _ if next_non_ws(bytes, end) == Some(b'(') => SyntaxToken::Function,
                _ => SyntaxToken::Plain,
            };
            out.push_to(end, token);
            continue;
        }
        expect_fn_name = false;
        out.push_to(scan_char_end(line, i), SyntaxToken::Plain);
    }
}

fn scan_triple_quote_end(line: &str, start: usize, quote: u8) -> (usize, bool) {
    let bytes = line.as_bytes();
    let mut i = start;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i = scan_char_end(line, i + 1);
        } else if bytes[i] == quote
            && bytes.get(i + 1) == Some(&quote)
            && bytes.get(i + 2) == Some(&quote)
        {
            return (i + 3, true);
        } else if bytes[i].is_ascii() {
            i += 1;
        } else {
            i = scan_char_end(line, i);
        }
    }
    (line.len(), false)
}

fn tokenize_python<F: FnMut(Range<usize>, SyntaxToken)>(
    state: &mut LexerState,
    line: &str,
    out: &mut Emitter<'_, F>,
) {
    let bytes = line.as_bytes();
    if let Some(quote) = state.triple_quote {
        let (end, closed) = scan_triple_quote_end(line, 0, quote);
        if closed {
            state.triple_quote = None;
        }
        out.push_to(end, SyntaxToken::String);
    }
    while out.pos < bytes.len() {
        let i = out.pos;
        let b = bytes[i];
        if matches!(b, b' ' | b'\t') {
            let mut j = i + 1;
            while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
                j += 1;
            }
            out.push_to(j, SyntaxToken::Plain);
            continue;
        }
        if b == b'#' {
            out.push_to(bytes.len(), SyntaxToken::Comment);
            return;
        }
        if b == b'@' && bytes.get(i + 1).is_some_and(|&c| is_ident_start_byte(c)) {
            let mut end = scan_ident_end(bytes, i + 1);
            while bytes.get(end) == Some(&b'.')
                && bytes.get(end + 1).is_some_and(|&c| is_ident_start_byte(c))
            {
                end = scan_ident_end(bytes, end + 1);
            }
            out.push_to(end, SyntaxToken::Attribute);
            continue;
        }
        let prefix_len = if matches!(b, b'r' | b'R' | b'f' | b'F' | b'b' | b'B' | b'u' | b'U')
            && matches!(bytes.get(i + 1), Some(b'"' | b'\''))
        {
            1
        } else if matches!(b, b'r' | b'R' | b'f' | b'F' | b'b' | b'B')
            && matches!(
                bytes.get(i + 1),
                Some(b'r' | b'R' | b'f' | b'F' | b'b' | b'B')
            )
            && matches!(bytes.get(i + 2), Some(b'"' | b'\''))
        {
            2
        } else {
            0
        };
        let quote_pos = i + prefix_len;
        if let Some(&q) = bytes.get(quote_pos).filter(|&&q| q == b'"' || q == b'\'') {
            if bytes.get(quote_pos + 1) == Some(&q) && bytes.get(quote_pos + 2) == Some(&q) {
                let (end, closed) = scan_triple_quote_end(line, quote_pos + 3, q);
                if !closed {
                    state.triple_quote = Some(q);
                }
                out.push_to(end, SyntaxToken::String);
            } else {
                let end = scan_quoted_end(line, quote_pos, q);
                out.push_to(end, SyntaxToken::String);
            }
            continue;
        }
        if b.is_ascii_digit() {
            let end = scan_number_end(bytes, i);
            out.push_to(end, SyntaxToken::Number);
            continue;
        }
        if is_ident_start_byte(b) {
            let end = scan_ident_end(bytes, i);
            let word = &line[i..end];
            let token = match word {
                "def" | "class" | "import" | "from" | "as" | "if" | "elif" | "else" | "for"
                | "while" | "in" | "return" | "yield" | "with" | "try" | "except" | "finally"
                | "raise" | "pass" | "break" | "continue" | "lambda" | "and" | "or" | "not"
                | "is" | "async" | "await" | "global" | "nonlocal" | "assert" | "del" | "match"
                | "case" => SyntaxToken::Keyword,
                "True" | "False" | "None" => SyntaxToken::Number,
                "int" | "str" | "float" | "bool" | "list" | "dict" | "set" | "tuple" | "bytes"
                | "object" | "Exception" | "Self" | "Any" | "Optional" => SyntaxToken::Type,
                _ if is_pascal_case(word) => SyntaxToken::Type,
                _ if next_non_ws(bytes, end) == Some(b'(') => SyntaxToken::Function,
                _ => SyntaxToken::Plain,
            };
            out.push_to(end, token);
            continue;
        }
        out.push_to(scan_char_end(line, i), SyntaxToken::Plain);
    }
}

fn tokenize_js<F: FnMut(Range<usize>, SyntaxToken)>(
    state: &mut LexerState,
    line: &str,
    out: &mut Emitter<'_, F>,
) {
    let bytes = line.as_bytes();
    if state.block_comment_depth > 0 {
        let end = scan_c_block_comment_end(line, 0, state, false);
        out.push_to(end, SyntaxToken::Comment);
    } else if state.in_backtick_string {
        let (end, closed) = scan_backtick_end(line, 0);
        if closed {
            state.in_backtick_string = false;
        }
        out.push_to(end, SyntaxToken::String);
    }
    while out.pos < bytes.len() {
        let i = out.pos;
        let b = bytes[i];
        if matches!(b, b' ' | b'\t') {
            let mut j = i + 1;
            while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
                j += 1;
            }
            out.push_to(j, SyntaxToken::Plain);
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            out.push_to(bytes.len(), SyntaxToken::Comment);
            return;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            state.block_comment_depth = 1;
            let end = scan_c_block_comment_end(line, i + 2, state, false);
            out.push_to(end, SyntaxToken::Comment);
            continue;
        }
        if b == b'"' || b == b'\'' {
            let end = scan_quoted_end(line, i, b);
            out.push_to(end, SyntaxToken::String);
            continue;
        }
        if b == b'`' {
            let (end, closed) = scan_backtick_end(line, i + 1);
            if !closed {
                state.in_backtick_string = true;
            }
            out.push_to(end, SyntaxToken::String);
            continue;
        }
        if b == b'@' && bytes.get(i + 1).is_some_and(|&c| is_ident_start_byte(c)) {
            let end = scan_ident_end(bytes, i + 1);
            out.push_to(end, SyntaxToken::Attribute);
            continue;
        }
        if b.is_ascii_digit() {
            let end = scan_number_end(bytes, i);
            out.push_to(end, SyntaxToken::Number);
            continue;
        }
        if is_ident_start_byte(b) {
            let end = scan_ident_end(bytes, i);
            let word = &line[i..end];
            let token = match word {
                "function" | "const" | "let" | "var" | "return" | "if" | "else" | "for"
                | "while" | "do" | "switch" | "case" | "default" | "break" | "continue"
                | "class" | "extends" | "implements" | "interface" | "type" | "enum" | "import"
                | "export" | "from" | "as" | "async" | "await" | "new" | "this" | "super"
                | "try" | "catch" | "finally" | "throw" | "typeof" | "instanceof" | "in" | "of"
                | "void" | "delete" | "yield" | "readonly" | "public" | "private" | "protected"
                | "static" | "abstract" | "declare" | "namespace" => SyntaxToken::Keyword,
                "true" | "false" | "null" | "undefined" | "NaN" | "Infinity" => SyntaxToken::Number,
                "string" | "number" | "boolean" | "any" | "unknown" | "never" | "bigint"
                | "symbol" | "object" | "Promise" | "Array" | "Map" | "Set" | "Record" => {
                    SyntaxToken::Type
                }
                _ if is_pascal_case(word) => SyntaxToken::Type,
                _ if next_non_ws(bytes, end) == Some(b'(') => SyntaxToken::Function,
                _ => SyntaxToken::Plain,
            };
            out.push_to(end, token);
            continue;
        }
        out.push_to(scan_char_end(line, i), SyntaxToken::Plain);
    }
}

fn scan_backtick_end(line: &str, start: usize) -> (usize, bool) {
    let bytes = line.as_bytes();
    let mut i = start;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i = scan_char_end(line, i + 1);
        } else if bytes[i] == b'`' {
            return (i + 1, true);
        } else if bytes[i].is_ascii() {
            i += 1;
        } else {
            i = scan_char_end(line, i);
        }
    }
    (line.len(), false)
}

fn c_style_word_token(lang: CStyleLang, word: &str, next_byte: Option<u8>) -> SyntaxToken {
    let is_keyword = match word {
        "if" | "else" | "for" | "while" | "do" | "switch" | "case" | "default" | "break"
        | "continue" | "return" | "struct" | "enum" | "const" | "static" | "sizeof" => true,
        _ => match lang {
            CStyleLang::C => matches!(
                word,
                "typedef" | "union" | "extern" | "inline" | "volatile" | "register" | "goto"
            ),
            CStyleLang::Cpp => matches!(
                word,
                "class"
                    | "public"
                    | "private"
                    | "protected"
                    | "virtual"
                    | "override"
                    | "final"
                    | "template"
                    | "typename"
                    | "namespace"
                    | "using"
                    | "auto"
                    | "constexpr"
                    | "consteval"
                    | "noexcept"
                    | "new"
                    | "delete"
                    | "try"
                    | "catch"
                    | "throw"
                    | "operator"
                    | "inline"
                    | "extern"
                    | "typedef"
                    | "union"
                    | "co_await"
                    | "co_return"
                    | "co_yield"
                    | "concept"
                    | "requires"
            ),
            CStyleLang::CSharp => matches!(
                word,
                "class"
                    | "interface"
                    | "record"
                    | "namespace"
                    | "using"
                    | "public"
                    | "private"
                    | "protected"
                    | "internal"
                    | "readonly"
                    | "virtual"
                    | "override"
                    | "abstract"
                    | "sealed"
                    | "async"
                    | "await"
                    | "var"
                    | "new"
                    | "try"
                    | "catch"
                    | "finally"
                    | "throw"
                    | "in"
                    | "out"
                    | "ref"
                    | "foreach"
                    | "where"
                    | "get"
                    | "set"
            ),
            CStyleLang::Java => matches!(
                word,
                "class"
                    | "interface"
                    | "extends"
                    | "implements"
                    | "package"
                    | "import"
                    | "public"
                    | "private"
                    | "protected"
                    | "final"
                    | "abstract"
                    | "synchronized"
                    | "volatile"
                    | "new"
                    | "this"
                    | "super"
                    | "try"
                    | "catch"
                    | "finally"
                    | "throw"
                    | "throws"
                    | "instanceof"
                    | "var"
                    | "record"
            ),
            CStyleLang::Go => matches!(
                word,
                "func"
                    | "package"
                    | "import"
                    | "type"
                    | "interface"
                    | "map"
                    | "chan"
                    | "go"
                    | "defer"
                    | "select"
                    | "range"
                    | "var"
                    | "fallthrough"
                    | "goto"
            ),
            CStyleLang::Swift => matches!(
                word,
                "func"
                    | "let"
                    | "var"
                    | "class"
                    | "protocol"
                    | "extension"
                    | "import"
                    | "public"
                    | "private"
                    | "internal"
                    | "fileprivate"
                    | "open"
                    | "guard"
                    | "defer"
                    | "in"
                    | "where"
                    | "async"
                    | "await"
                    | "throws"
                    | "try"
                    | "catch"
                    | "throw"
                    | "mutating"
                    | "self"
                    | "Self"
                    | "init"
            ),
            CStyleLang::Kotlin => matches!(
                word,
                "fun"
                    | "val"
                    | "var"
                    | "class"
                    | "object"
                    | "interface"
                    | "package"
                    | "import"
                    | "when"
                    | "in"
                    | "is"
                    | "as"
                    | "suspend"
                    | "inline"
                    | "data"
                    | "sealed"
                    | "override"
                    | "private"
                    | "public"
                    | "internal"
                    | "try"
                    | "catch"
                    | "finally"
                    | "throw"
                    | "companion"
            ),
            CStyleLang::Zig => matches!(
                word,
                "fn" | "const"
                    | "var"
                    | "pub"
                    | "comptime"
                    | "inline"
                    | "extern"
                    | "export"
                    | "defer"
                    | "errdefer"
                    | "try"
                    | "catch"
                    | "orelse"
                    | "and"
                    | "or"
                    | "unreachable"
                    | "union"
                    | "packed"
                    | "test"
            ),
            CStyleLang::Wgsl => matches!(
                word,
                "fn" | "let"
                    | "var"
                    | "override"
                    | "alias"
                    | "discard"
                    | "loop"
                    | "continuing"
                    | "enable"
                    | "in"
                    | "out"
                    | "uniform"
            ),
        },
    };
    if is_keyword {
        return SyntaxToken::Keyword;
    }
    if matches!(
        word,
        "true" | "false" | "null" | "nullptr" | "nil" | "NULL" | "undefined"
    ) {
        return SyntaxToken::Number;
    }
    if matches!(
        word,
        "void"
            | "bool"
            | "boolean"
            | "char"
            | "short"
            | "int"
            | "long"
            | "float"
            | "double"
            | "signed"
            | "unsigned"
            | "size_t"
            | "ssize_t"
            | "ptrdiff_t"
            | "int8_t"
            | "int16_t"
            | "int32_t"
            | "int64_t"
            | "uint8_t"
            | "uint16_t"
            | "uint32_t"
            | "uint64_t"
            | "string"
            | "String"
            | "byte"
            | "rune"
            | "error"
            | "anyerror"
            | "anytype"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "f16"
            | "f32"
            | "f64"
            | "usize"
            | "isize"
            | "vec2"
            | "vec3"
            | "vec4"
            | "mat4x4"
            | "Int"
            | "Bool"
            | "Double"
            | "Float"
    ) || is_pascal_case(word)
    {
        return SyntaxToken::Type;
    }
    if next_byte == Some(b'(') {
        return SyntaxToken::Function;
    }
    SyntaxToken::Plain
}

fn tokenize_c_style<F: FnMut(Range<usize>, SyntaxToken)>(
    lang: CStyleLang,
    state: &mut LexerState,
    line: &str,
    out: &mut Emitter<'_, F>,
) {
    let bytes = line.as_bytes();
    if state.block_comment_depth > 0 {
        let end = scan_c_block_comment_end(line, 0, state, false);
        out.push_to(end, SyntaxToken::Comment);
    } else if lang == CStyleLang::Go && state.in_backtick_string {
        let (end, closed) = scan_raw_quoted_end(line, 0, b'`');
        if closed {
            state.in_backtick_string = false;
        }
        out.push_to(end, SyntaxToken::String);
    }
    while out.pos < bytes.len() {
        let i = out.pos;
        let b = bytes[i];
        if matches!(b, b' ' | b'\t') {
            let mut j = i + 1;
            while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
                j += 1;
            }
            out.push_to(j, SyntaxToken::Plain);
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            out.push_to(bytes.len(), SyntaxToken::Comment);
            return;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            state.block_comment_depth = 1;
            let end = scan_c_block_comment_end(line, i + 2, state, false);
            out.push_to(end, SyntaxToken::Comment);
            continue;
        }
        if b == b'#'
            && matches!(
                lang,
                CStyleLang::C | CStyleLang::Cpp | CStyleLang::CSharp | CStyleLang::Wgsl
            )
            // Stop at the previous nonblank instead of rescanning the indent for every '#'.
            && bytes[..i].iter().rev().all(|&c| matches!(c, b' ' | b'\t'))
        {
            let mut j = i + 1;
            while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
                j += 1;
            }
            let end = scan_ident_end(bytes, j);
            out.push_to(end, SyntaxToken::Attribute);
            continue;
        }
        if b == b'@'
            && matches!(
                lang,
                CStyleLang::Java | CStyleLang::Kotlin | CStyleLang::Swift | CStyleLang::Wgsl
            )
            && bytes.get(i + 1).is_some_and(|&c| is_ident_start_byte(c))
        {
            let end = scan_ident_end(bytes, i + 1);
            out.push_to(end, SyntaxToken::Attribute);
            continue;
        }
        if b == b'"' || b == b'\'' {
            let end = scan_quoted_end(line, i, b);
            out.push_to(end, SyntaxToken::String);
            continue;
        }
        if b == b'`' && lang == CStyleLang::Go {
            let (end, closed) = scan_raw_quoted_end(line, i + 1, b'`');
            if !closed {
                state.in_backtick_string = true;
            }
            out.push_to(end, SyntaxToken::String);
            continue;
        }
        if b.is_ascii_digit() {
            let end = scan_number_end(bytes, i);
            out.push_to(end, SyntaxToken::Number);
            continue;
        }
        if is_ident_start_byte(b) {
            let end = scan_ident_end(bytes, i);
            let word = &line[i..end];
            let token = c_style_word_token(lang, word, next_non_ws(bytes, end));
            out.push_to(end, token);
            continue;
        }
        out.push_to(scan_char_end(line, i), SyntaxToken::Plain);
    }
}

fn tokenize_shell<F: FnMut(Range<usize>, SyntaxToken)>(line: &str, out: &mut Emitter<'_, F>) {
    let bytes = line.as_bytes();
    while out.pos < bytes.len() {
        let i = out.pos;
        let b = bytes[i];
        if matches!(b, b' ' | b'\t') {
            let mut j = i + 1;
            while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
                j += 1;
            }
            out.push_to(j, SyntaxToken::Plain);
            continue;
        }
        if b == b'#' && (i == 0 || matches!(bytes[i - 1], b' ' | b'\t' | b';' | b'&' | b'|' | b'('))
        {
            out.push_to(bytes.len(), SyntaxToken::Comment);
            return;
        }
        if b == b'"' {
            let end = scan_quoted_end(line, i, b'"');
            out.push_to(end, SyntaxToken::String);
            continue;
        }
        if b == b'\'' {
            let (end, _) = scan_raw_quoted_end(line, i + 1, b'\'');
            out.push_to(end, SyntaxToken::String);
            continue;
        }
        if b == b'$' {
            let end = if bytes.get(i + 1) == Some(&b'{') {
                bytes[i + 2..]
                    .iter()
                    .position(|&c| c == b'}')
                    .map_or(bytes.len(), |offset| i + 2 + offset + 1)
            } else if bytes.get(i + 1).is_some_and(|&c| is_ident_start_byte(c)) {
                scan_ident_end(bytes, i + 1)
            } else {
                i + 1
            };
            out.push_to(end, SyntaxToken::Attribute);
            continue;
        }
        if b == b'-'
            && (i == 0 || matches!(bytes[i - 1], b' ' | b'\t'))
            && bytes
                .get(i + 1)
                .is_some_and(|&c| c.is_ascii_alphanumeric() || c == b'-')
        {
            let mut j = i + 1;
            while j < bytes.len()
                && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'-' | b'_'))
            {
                j += 1;
            }
            out.push_to(j, SyntaxToken::Type);
            continue;
        }
        if b.is_ascii_digit() && (i == 0 || !is_ident_continue_byte(bytes[i - 1])) {
            let end = scan_number_end(bytes, i);
            out.push_to(end, SyntaxToken::Number);
            continue;
        }
        if is_ident_start_byte(b) {
            let end = scan_ident_end(bytes, i);
            let word = &line[i..end];
            let token = if matches!(
                word,
                "if" | "then"
                    | "else"
                    | "elif"
                    | "fi"
                    | "for"
                    | "in"
                    | "do"
                    | "done"
                    | "while"
                    | "until"
                    | "case"
                    | "esac"
                    | "function"
                    | "return"
                    | "export"
                    | "local"
                    | "readonly"
                    | "set"
                    | "unset"
                    | "exit"
            ) {
                SyntaxToken::Keyword
            } else if matches!(word, "true" | "false") {
                SyntaxToken::Number
            } else {
                SyntaxToken::Plain
            };
            out.push_to(end, token);
            continue;
        }
        out.push_to(scan_char_end(line, i), SyntaxToken::Plain);
    }
}

fn scan_ps_block_comment_end(line: &str, start: usize, state: &mut LexerState) -> usize {
    let bytes = line.as_bytes();
    let mut i = start;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'#' && bytes[i + 1] == b'>' {
            state.block_comment_depth = 0;
            return i + 2;
        }
        i = if bytes[i].is_ascii() {
            i + 1
        } else {
            scan_char_end(line, i)
        };
    }
    line.len()
}

fn tokenize_powershell<F: FnMut(Range<usize>, SyntaxToken)>(
    state: &mut LexerState,
    line: &str,
    out: &mut Emitter<'_, F>,
) {
    let bytes = line.as_bytes();
    if state.block_comment_depth > 0 {
        let end = scan_ps_block_comment_end(line, 0, state);
        out.push_to(end, SyntaxToken::Comment);
    }
    while out.pos < bytes.len() {
        let i = out.pos;
        let b = bytes[i];
        if matches!(b, b' ' | b'\t') {
            let mut j = i + 1;
            while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
                j += 1;
            }
            out.push_to(j, SyntaxToken::Plain);
            continue;
        }
        if b == b'<' && bytes.get(i + 1) == Some(&b'#') {
            state.block_comment_depth = 1;
            let end = scan_ps_block_comment_end(line, i + 2, state);
            out.push_to(end, SyntaxToken::Comment);
            continue;
        }
        if b == b'#' {
            out.push_to(bytes.len(), SyntaxToken::Comment);
            return;
        }
        if b == b'"' {
            let end = scan_quoted_end(line, i, b'"');
            out.push_to(end, SyntaxToken::String);
            continue;
        }
        if b == b'\'' {
            let (end, _) = scan_raw_quoted_end(line, i + 1, b'\'');
            out.push_to(end, SyntaxToken::String);
            continue;
        }
        if b == b'$' && bytes.get(i + 1).is_some_and(|&c| is_ident_start_byte(c)) {
            let mut end = scan_ident_end(bytes, i + 1);
            if bytes.get(end) == Some(&b':')
                && bytes.get(end + 1).is_some_and(|&c| is_ident_start_byte(c))
            {
                end = scan_ident_end(bytes, end + 1);
            }
            let var = &line[i..end];
            let token = if var.eq_ignore_ascii_case("$true")
                || var.eq_ignore_ascii_case("$false")
                || var.eq_ignore_ascii_case("$null")
            {
                SyntaxToken::Number
            } else {
                SyntaxToken::Attribute
            };
            out.push_to(end, token);
            continue;
        }
        if b == b'-'
            && (i == 0 || matches!(bytes[i - 1], b' ' | b'\t'))
            && bytes.get(i + 1).is_some_and(|&c| c.is_ascii_alphabetic())
        {
            let end = scan_ident_end(bytes, i + 1);
            out.push_to(end, SyntaxToken::Type);
            continue;
        }
        if b.is_ascii_digit() {
            let end = scan_number_end(bytes, i);
            out.push_to(end, SyntaxToken::Number);
            continue;
        }
        if is_ident_start_byte(b) {
            let mut end = scan_ident_end(bytes, i);
            if bytes.get(end) == Some(&b'-')
                && bytes.get(end + 1).is_some_and(|&c| is_ident_start_byte(c))
            {
                end = scan_ident_end(bytes, end + 1);
                out.push_to(end, SyntaxToken::Function);
                continue;
            }
            let lower = line[i..end].to_ascii_lowercase();
            let token = match lower.as_str() {
                "function" | "param" | "if" | "elseif" | "else" | "foreach" | "for" | "while"
                | "do" | "switch" | "try" | "catch" | "finally" | "throw" | "return" | "break"
                | "continue" | "begin" | "process" | "end" | "class" | "enum" | "using"
                | "filter" => SyntaxToken::Keyword,
                _ if next_non_ws(bytes, end) == Some(b'(') => SyntaxToken::Function,
                _ => SyntaxToken::Plain,
            };
            out.push_to(end, token);
            continue;
        }
        out.push_to(scan_char_end(line, i), SyntaxToken::Plain);
    }
}

fn tokenize_sql<F: FnMut(Range<usize>, SyntaxToken)>(
    state: &mut LexerState,
    line: &str,
    out: &mut Emitter<'_, F>,
) {
    let bytes = line.as_bytes();
    if state.block_comment_depth > 0 {
        let end = scan_c_block_comment_end(line, 0, state, false);
        out.push_to(end, SyntaxToken::Comment);
    }
    while out.pos < bytes.len() {
        let i = out.pos;
        let b = bytes[i];
        if matches!(b, b' ' | b'\t') {
            let mut j = i + 1;
            while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
                j += 1;
            }
            out.push_to(j, SyntaxToken::Plain);
            continue;
        }
        if b == b'-' && bytes.get(i + 1) == Some(&b'-') {
            out.push_to(bytes.len(), SyntaxToken::Comment);
            return;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            state.block_comment_depth = 1;
            let end = scan_c_block_comment_end(line, i + 2, state, false);
            out.push_to(end, SyntaxToken::Comment);
            continue;
        }
        if b == b'\'' {
            let mut j = i + 1;
            while j < bytes.len() {
                if bytes[j] == b'\'' {
                    if bytes.get(j + 1) == Some(&b'\'') {
                        j += 2;
                        continue;
                    }
                    j += 1;
                    break;
                }
                j = if bytes[j].is_ascii() {
                    j + 1
                } else {
                    scan_char_end(line, j)
                };
            }
            out.push_to(j, SyntaxToken::String);
            continue;
        }
        if b.is_ascii_digit() {
            let end = scan_number_end(bytes, i);
            out.push_to(end, SyntaxToken::Number);
            continue;
        }
        if is_ident_start_byte(b) {
            let end = scan_ident_end(bytes, i);
            let upper = line[i..end].to_ascii_uppercase();
            let token = match upper.as_str() {
                "SELECT" | "FROM" | "WHERE" | "JOIN" | "LEFT" | "RIGHT" | "INNER" | "OUTER"
                | "ON" | "AS" | "AND" | "OR" | "NOT" | "IN" | "IS" | "INSERT" | "INTO"
                | "VALUES" | "UPDATE" | "SET" | "DELETE" | "CREATE" | "ALTER" | "DROP"
                | "TABLE" | "INDEX" | "VIEW" | "GROUP" | "BY" | "ORDER" | "ASC" | "DESC"
                | "HAVING" | "LIMIT" | "OFFSET" | "DISTINCT" | "UNION" | "ALL" | "CASE"
                | "WHEN" | "THEN" | "ELSE" | "END" | "WITH" | "PRIMARY" | "KEY" | "FOREIGN"
                | "REFERENCES" | "CONSTRAINT" | "DEFAULT" | "UNIQUE" | "CHECK" => {
                    SyntaxToken::Keyword
                }
                "NULL" | "TRUE" | "FALSE" => SyntaxToken::Number,
                "INT" | "INTEGER" | "BIGINT" | "SMALLINT" | "TEXT" | "VARCHAR" | "CHAR"
                | "BOOLEAN" | "BOOL" | "FLOAT" | "DOUBLE" | "DECIMAL" | "NUMERIC" | "DATE"
                | "TIMESTAMP" | "JSON" | "JSONB" | "BLOB" | "UUID" => SyntaxToken::Type,
                _ if next_non_ws(bytes, end) == Some(b'(') => SyntaxToken::Function,
                _ => SyntaxToken::Plain,
            };
            out.push_to(end, token);
            continue;
        }
        out.push_to(scan_char_end(line, i), SyntaxToken::Plain);
    }
}

fn tokenize_json<F: FnMut(Range<usize>, SyntaxToken)>(
    state: &mut LexerState,
    line: &str,
    out: &mut Emitter<'_, F>,
) {
    let bytes = line.as_bytes();
    if state.block_comment_depth > 0 {
        let end = scan_c_block_comment_end(line, 0, state, false);
        out.push_to(end, SyntaxToken::Comment);
    }
    while out.pos < bytes.len() {
        let i = out.pos;
        let b = bytes[i];
        if matches!(b, b' ' | b'\t') {
            let mut j = i + 1;
            while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
                j += 1;
            }
            out.push_to(j, SyntaxToken::Plain);
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            out.push_to(bytes.len(), SyntaxToken::Comment);
            return;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            state.block_comment_depth = 1;
            let end = scan_c_block_comment_end(line, i + 2, state, false);
            out.push_to(end, SyntaxToken::Comment);
            continue;
        }
        if b == b'"' {
            let end = scan_quoted_end(line, i, b'"');
            let token = if next_non_ws(bytes, end) == Some(b':') {
                SyntaxToken::Type
            } else {
                SyntaxToken::String
            };
            out.push_to(end, token);
            continue;
        }
        if b.is_ascii_digit() || (b == b'-' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit)) {
            let start = if b == b'-' { i + 1 } else { i };
            let end = scan_number_end(bytes, start);
            out.push_to(end, SyntaxToken::Number);
            continue;
        }
        if is_ident_start_byte(b) {
            let end = scan_ident_end(bytes, i);
            let token = if matches!(&line[i..end], "true" | "false" | "null") {
                SyntaxToken::Number
            } else {
                SyntaxToken::Plain
            };
            out.push_to(end, token);
            continue;
        }
        out.push_to(scan_char_end(line, i), SyntaxToken::Plain);
    }
}

fn tokenize_toml<F: FnMut(Range<usize>, SyntaxToken)>(line: &str, out: &mut Emitter<'_, F>) {
    let bytes = line.as_bytes();
    let trimmed_start = bytes
        .iter()
        .position(|&b| !matches!(b, b' ' | b'\t'))
        .unwrap_or(bytes.len());
    if trimmed_start > 0 {
        out.push_to(trimmed_start, SyntaxToken::Plain);
    }
    if out.pos < bytes.len() && bytes[out.pos] == b'[' {
        let mut j = out.pos + 1;
        while j < bytes.len() && bytes[j] != b'#' {
            j = if bytes[j].is_ascii() {
                j + 1
            } else {
                scan_char_end(line, j)
            };
        }
        out.push_to(j, SyntaxToken::Keyword);
    }
    let mut after_equals = false;
    while out.pos < bytes.len() {
        let i = out.pos;
        let b = bytes[i];
        if matches!(b, b' ' | b'\t') {
            let mut j = i + 1;
            while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
                j += 1;
            }
            out.push_to(j, SyntaxToken::Plain);
            continue;
        }
        if b == b'#' {
            out.push_to(bytes.len(), SyntaxToken::Comment);
            return;
        }
        if b == b'=' {
            after_equals = true;
            out.push_to(i + 1, SyntaxToken::Plain);
            continue;
        }
        if b == b'"' {
            let end = scan_quoted_end(line, i, b'"');
            out.push_to(
                end,
                if after_equals {
                    SyntaxToken::String
                } else {
                    SyntaxToken::Type
                },
            );
            continue;
        }
        if b == b'\'' {
            let (end, _) = scan_raw_quoted_end(line, i + 1, b'\'');
            out.push_to(
                end,
                if after_equals {
                    SyntaxToken::String
                } else {
                    SyntaxToken::Type
                },
            );
            continue;
        }
        if after_equals
            && (b.is_ascii_digit()
                || (matches!(b, b'+' | b'-') && bytes.get(i + 1).is_some_and(u8::is_ascii_digit)))
        {
            let mut j = i + 1;
            while j < bytes.len()
                && (bytes[j].is_ascii_alphanumeric()
                    || matches!(bytes[j], b'.' | b'_' | b'-' | b':' | b'+'))
            {
                j += 1;
            }
            out.push_to(j, SyntaxToken::Number);
            continue;
        }
        if is_ident_start_byte(b) || (b.is_ascii_alphanumeric() && !after_equals) {
            let mut j = i + 1;
            while j < bytes.len()
                && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'_' | b'-'))
            {
                j += 1;
            }
            let word = &line[i..j];
            let token = if !after_equals {
                SyntaxToken::Type
            } else if matches!(word, "true" | "false") {
                SyntaxToken::Number
            } else {
                SyntaxToken::Plain
            };
            out.push_to(j, token);
            continue;
        }
        out.push_to(scan_char_end(line, i), SyntaxToken::Plain);
    }
}

fn tokenize_yaml<F: FnMut(Range<usize>, SyntaxToken)>(line: &str, out: &mut Emitter<'_, F>) {
    let bytes = line.as_bytes();
    let trimmed = line.trim_start_matches([' ', '\t']);
    if trimmed == "---" || trimmed == "..." {
        out.push_to(bytes.len(), SyntaxToken::Keyword);
        return;
    }
    let separator = |at: usize| matches!(&bytes[at..], [b':'] | [b':', b' ' | b'\t', ..]);
    let mut after_colon = false;
    while out.pos < bytes.len() {
        let i = out.pos;
        let b = bytes[i];
        if matches!(b, b' ' | b'\t') {
            let mut j = i + 1;
            while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
                j += 1;
            }
            out.push_to(j, SyntaxToken::Plain);
            continue;
        }
        if b == b'#' && (i == 0 || matches!(bytes[i - 1], b' ' | b'\t')) {
            out.push_to(bytes.len(), SyntaxToken::Comment);
            return;
        }
        if separator(i) {
            after_colon = true;
            out.push_to(i + 1, SyntaxToken::Plain);
            continue;
        }
        if b == b'"' || b == b'\'' {
            let end = if b == b'"' {
                scan_quoted_end(line, i, b'"')
            } else {
                scan_raw_quoted_end(line, i + 1, b'\'').0
            };
            let is_key = !after_colon && next_non_ws(bytes, end) == Some(b':');
            out.push_to(
                end,
                if is_key {
                    SyntaxToken::Type
                } else {
                    SyntaxToken::String
                },
            );
            continue;
        }
        if !after_colon && is_ident_continue_byte(b) {
            // Every suffix of this run ends at the same potential key separator.
            let mut end = i + 1;
            while end < bytes.len()
                && (is_ident_continue_byte(bytes[end]) || matches!(bytes[end], b'-' | b'.' | b' '))
            {
                end += 1;
            }
            let token = if separator(end) {
                SyntaxToken::Type
            } else {
                SyntaxToken::Plain
            };
            out.push_to(end, token);
            continue;
        }
        if after_colon
            && (b.is_ascii_digit()
                || (b == b'-' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit)))
        {
            let start = if b == b'-' { i + 1 } else { i };
            let end = scan_number_end(bytes, start);
            out.push_to(end, SyntaxToken::Number);
            continue;
        }
        if after_colon && is_ident_start_byte(b) {
            let end = scan_ident_end(bytes, i);
            let word = &line[i..end];
            let token = if matches!(
                word,
                "true" | "false" | "null" | "True" | "False" | "Null" | "TRUE" | "FALSE" | "NULL"
            ) {
                SyntaxToken::Number
            } else {
                SyntaxToken::Plain
            };
            out.push_to(end, token);
            continue;
        }
        out.push_to(scan_char_end(line, i), SyntaxToken::Plain);
    }
}

fn scan_markup_comment_end(line: &str, start: usize, state: &mut LexerState) -> usize {
    if let Some(rel) = line[start..].find("-->") {
        state.in_markup_comment = false;
        start + rel + 3
    } else {
        line.len()
    }
}

fn tokenize_markup<F: FnMut(Range<usize>, SyntaxToken)>(
    state: &mut LexerState,
    line: &str,
    out: &mut Emitter<'_, F>,
) {
    let bytes = line.as_bytes();
    if state.in_markup_comment {
        let end = scan_markup_comment_end(line, 0, state);
        out.push_to(end, SyntaxToken::Comment);
    }
    let mut in_tag = false;
    while out.pos < bytes.len() {
        let i = out.pos;
        let b = bytes[i];
        if line[i..].starts_with("<!--") {
            state.in_markup_comment = true;
            let end = scan_markup_comment_end(line, i + 4, state);
            out.push_to(end, SyntaxToken::Comment);
            continue;
        }
        if b == b'<' {
            in_tag = true;
            let mut name_start = i + 1;
            if matches!(bytes.get(name_start), Some(b'/' | b'!' | b'?')) {
                name_start += 1;
            }
            out.push_to(name_start, SyntaxToken::Plain);
            let mut j = name_start;
            while j < bytes.len()
                && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'-' | b'_' | b':'))
            {
                j += 1;
            }
            out.push_to(j, SyntaxToken::Function);
            continue;
        }
        if b == b'>' {
            in_tag = false;
            out.push_to(i + 1, SyntaxToken::Plain);
            continue;
        }
        if in_tag && (b == b'"' || b == b'\'') {
            let end = scan_quoted_end(line, i, b);
            out.push_to(end, SyntaxToken::String);
            continue;
        }
        if in_tag && (b.is_ascii_alphabetic() || b == b'_') {
            let mut j = i + 1;
            while j < bytes.len()
                && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'-' | b'_' | b':'))
            {
                j += 1;
            }
            let token = if next_non_ws(bytes, j) == Some(b'=') {
                SyntaxToken::Attribute
            } else {
                SyntaxToken::Plain
            };
            out.push_to(j, token);
            continue;
        }
        if b == b'&'
            && let Some(len) = bytes[i + 1..]
                .iter()
                .take(12)
                .position(|&c| !c.is_ascii_alphanumeric() && c != b'#')
            && len > 0
            && bytes[i + 1 + len] == b';'
        {
            out.push_to(i + len + 2, SyntaxToken::Number);
            continue;
        }
        out.push_to(scan_char_end(line, i), SyntaxToken::Plain);
    }
}

fn tokenize_css<F: FnMut(Range<usize>, SyntaxToken)>(
    state: &mut LexerState,
    line: &str,
    out: &mut Emitter<'_, F>,
) {
    let bytes = line.as_bytes();
    if state.block_comment_depth > 0 {
        let end = scan_c_block_comment_end(line, 0, state, false);
        out.push_to(end, SyntaxToken::Comment);
    }
    while out.pos < bytes.len() {
        let i = out.pos;
        let b = bytes[i];
        if matches!(b, b' ' | b'\t') {
            let mut j = i + 1;
            while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
                j += 1;
            }
            out.push_to(j, SyntaxToken::Plain);
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            state.block_comment_depth = 1;
            let end = scan_c_block_comment_end(line, i + 2, state, false);
            out.push_to(end, SyntaxToken::Comment);
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            out.push_to(bytes.len(), SyntaxToken::Comment);
            return;
        }
        if b == b'"' || b == b'\'' {
            let end = scan_quoted_end(line, i, b);
            out.push_to(end, SyntaxToken::String);
            continue;
        }
        if b == b'@' && bytes.get(i + 1).is_some_and(u8::is_ascii_alphabetic) {
            let mut j = i + 1;
            while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'-') {
                j += 1;
            }
            out.push_to(j, SyntaxToken::Keyword);
            continue;
        }
        if b == b'#' && bytes.get(i + 1).is_some_and(u8::is_ascii_hexdigit) {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_hexdigit() {
                j += 1;
            }
            let hex_len = j - (i + 1);
            let token = if matches!(hex_len, 3 | 4 | 6 | 8)
                && bytes.get(j).is_none_or(|&c| !is_ident_continue_byte(c))
            {
                SyntaxToken::Number
            } else {
                SyntaxToken::Function
            };
            out.push_to(j, token);
            continue;
        }
        if (b == b'.' || b == b'#')
            && bytes
                .get(i + 1)
                .is_some_and(|&c| c.is_ascii_alphabetic() || c == b'-')
        {
            let mut j = i + 1;
            while j < bytes.len()
                && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'-' | b'_'))
            {
                j += 1;
            }
            out.push_to(j, SyntaxToken::Function);
            continue;
        }
        if b.is_ascii_digit() {
            let mut j = scan_number_end(bytes, i);
            if bytes.get(j) == Some(&b'%') {
                j += 1;
            }
            out.push_to(j, SyntaxToken::Number);
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'-' {
            let mut j = i + 1;
            while j < bytes.len()
                && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'-' | b'_'))
            {
                j += 1;
            }
            let token = if next_non_ws(bytes, j) == Some(b':') {
                SyntaxToken::Type
            } else if next_non_ws(bytes, j) == Some(b'(') {
                SyntaxToken::Function
            } else {
                SyntaxToken::Plain
            };
            out.push_to(j, token);
            continue;
        }
        out.push_to(scan_char_end(line, i), SyntaxToken::Plain);
    }
}

fn tokenize_diff<F: FnMut(Range<usize>, SyntaxToken)>(line: &str, out: &mut Emitter<'_, F>) {
    let token = if line.starts_with("+++")
        || line.starts_with("---")
        || line.starts_with("@@")
        || line.starts_with("diff ")
        || line.starts_with("index ")
    {
        SyntaxToken::Keyword
    } else if line.starts_with('+') {
        SyntaxToken::String
    } else if line.starts_with('-') {
        SyntaxToken::Attribute
    } else {
        SyntaxToken::Plain
    };
    out.push_to(line.len(), token);
}

fn tokenize_markdown_code<F: FnMut(Range<usize>, SyntaxToken)>(
    line: &str,
    out: &mut Emitter<'_, F>,
) {
    let trimmed = line.trim_start_matches([' ', '\t']);
    if trimmed.starts_with('#') {
        out.push_to(line.len(), SyntaxToken::Keyword);
        return;
    }
    if trimmed.starts_with('>') {
        out.push_to(line.len(), SyntaxToken::Comment);
        return;
    }
    let bytes = line.as_bytes();
    while out.pos < bytes.len() {
        let i = out.pos;
        if bytes[i] == b'`'
            && let Some(rel_end) = line[i + 1..].find('`')
        {
            out.push_to(i + 1 + rel_end + 1, SyntaxToken::String);
            continue;
        }
        out.push_to(scan_char_end(line, i), SyntaxToken::Plain);
    }
}

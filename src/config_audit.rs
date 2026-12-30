//! Zero-dependency TOML key typo auditor for `<app> config-check [--strict]`.

use std::collections::BTreeSet;

/// An unrecognized key discovered in a TOML configuration string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownKey {
    /// 1-indexed line number in the TOML file.
    pub line: usize,
    /// Dotted key path (e.g. `"network.conenct_timeout_ms"`).
    pub path: String,
    /// Optional closest known key suggestion (Levenshtein distance <= 3).
    pub suggestion: Option<String>,
}

/// Audit top-level and `[section]` / `[[array_of_tables]]` keys in a TOML string against
/// `known_keys` (dotted paths such as `"network.connect_timeout_ms"` or `"port"`).
///
/// Handles comments, multiline arrays/strings, and inline tables without allocating a full AST.
pub fn audit_toml_keys(toml_src: &str, known_keys: &[&str]) -> Vec<UnknownKey> {
    let known: BTreeSet<&str> = known_keys.iter().copied().collect();
    let mut section = String::new();
    let mut unknown = Vec::new();
    let mut in_multiline_basic = false;
    let mut in_multiline_literal = false;
    let mut bracket_depth: i32 = 0;

    for (idx, raw_line) in toml_src.lines().enumerate() {
        let line_no = idx + 1;

        if in_multiline_basic {
            if raw_line.contains("\"\"\"") {
                in_multiline_basic = false;
            }
            continue;
        }
        if in_multiline_literal {
            if raw_line.contains("'''") {
                in_multiline_literal = false;
            }
            continue;
        }

        let trimmed = strip_comment(raw_line).trim();
        if trimmed.is_empty() {
            continue;
        }

        if bracket_depth > 0 {
            bracket_depth = (bracket_depth + net_brackets(trimmed)).max(0);
            continue;
        }

        // Section headers: [network.tls] or [[endpoints]]
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            let inner = if trimmed.starts_with("[[") && trimmed.ends_with("]]") {
                trimmed[2..trimmed.len() - 2].trim()
            } else {
                trimmed[1..trimmed.len() - 1].trim()
            };
            section = normalize_key(inner);
            continue;
        }

        // Key = value assignment
        if let Some((lhs, rhs)) = split_key_value(trimmed) {
            let key = normalize_key(lhs);
            let full = if section.is_empty() {
                key
            } else {
                format!("{section}.{key}")
            };

            if !known.contains(full.as_str()) {
                let suggestion = closest_key(&full, known_keys);
                unknown.push(UnknownKey {
                    line: line_no,
                    path: full,
                    suggestion,
                });
            }

            let rhs_trim = rhs.trim();
            if rhs_trim.starts_with("\"\"\"") && rhs_trim[3..].find("\"\"\"").is_none() {
                in_multiline_basic = true;
            } else if rhs_trim.starts_with("'''") && rhs_trim[3..].find("'''").is_none() {
                in_multiline_literal = true;
            } else {
                bracket_depth = net_brackets(rhs_trim).max(0);
            }
        }
    }

    unknown
}

fn strip_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (i, ch) in line.char_indices() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else if ch == '"' {
            in_double = true;
        } else if ch == '\'' {
            in_single = true;
        } else if ch == '#' {
            return &line[..i];
        }
    }
    line
}

fn split_key_value(line: &str) -> Option<(&str, &str)> {
    let mut in_double = false;
    let mut in_single = false;
    for (i, ch) in line.char_indices() {
        match ch {
            '"' if !in_single => in_double = !in_double,
            '\'' if !in_double => in_single = !in_single,
            '=' if !in_double && !in_single => {
                return Some((line[..i].trim(), line[i + 1..].trim()));
            }
            _ => {}
        }
    }
    None
}

fn normalize_key(raw: &str) -> String {
    raw.split('.')
        .map(|seg| seg.trim().trim_matches('"').trim_matches('\''))
        .filter(|seg| !seg.is_empty())
        .collect::<Vec<_>>()
        .join(".")
}

fn net_brackets(s: &str) -> i32 {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    let mut delta = 0i32;
    for ch in s.chars() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '[' | '{' => delta += 1,
                ']' | '}' => delta -= 1,
                _ => {}
            }
        }
    }
    delta
}

fn closest_key(needle: &str, known: &[&str]) -> Option<String> {
    let mut best: Option<(usize, &str)> = None;
    for &candidate in known {
        let d = levenshtein(needle, candidate);
        if d <= 3 && best.is_none_or(|(bd, _)| d < bd) {
            best = Some((d, candidate));
        }
    }
    best.map(|(_, s)| s.to_string())
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];
    for (i, &ac) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &bc) in b.iter().enumerate() {
            let cost = usize::from(ac != bc);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_typos_with_suggestions_and_handles_v11_multiline_inline_tables() {
        let raw = r#"
# Service config
[network]
connect_timeout_ms = 5000
conenct_timeout_ms = 3000
viewport = {
    width = 1280,
    height = 800,
}

[network.tls]
min_version = "1.3"
"#;
        let known = [
            "network.connect_timeout_ms",
            "network.viewport",
            "network.tls.min_version",
        ];
        let hits = audit_toml_keys(raw, &known);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].line, 5);
        assert_eq!(hits[0].path, "network.conenct_timeout_ms");
        assert_eq!(
            hits[0].suggestion.as_deref(),
            Some("network.connect_timeout_ms")
        );
    }
}

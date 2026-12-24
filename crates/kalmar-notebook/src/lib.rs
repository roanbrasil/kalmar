//! Git-friendly Markdown executable notebook format for Kalmar and AIDE Studio.

/// Type of a notebook cell.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CellKind {
    Markdown,
    Code { language: String },
}

/// Single parsed cell inside a [`Notebook`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cell {
    pub kind: CellKind,
    pub content: String,
}

/// Parsed Markdown notebook containing ordered Markdown and fenced code cells.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Notebook {
    pub cells: Vec<Cell>,
}

/// Parses a Markdown document into ordered [`Cell`]s (fenced code blocks become code cells).
pub fn parse_notebook(markdown: &str) -> Notebook {
    let mut cells = Vec::new();
    let mut md_buf = String::new();
    let mut code_buf = String::new();
    let mut active_lang: Option<String> = None;

    for line in markdown.lines() {
        if let Some(rest) = line.strip_prefix("```") {
            if let Some(lang) = active_lang.take() {
                cells.push(Cell {
                    kind: CellKind::Code { language: lang },
                    content: code_buf.trim_end().to_string(),
                });
                code_buf.clear();
            } else {
                let trimmed = md_buf.trim();
                if !trimmed.is_empty() {
                    cells.push(Cell {
                        kind: CellKind::Markdown,
                        content: trimmed.to_string(),
                    });
                }
                md_buf.clear();
                active_lang = Some(rest.trim().to_string());
            }
        } else if active_lang.is_some() {
            code_buf.push_str(line);
            code_buf.push('\n');
        } else {
            md_buf.push_str(line);
            md_buf.push('\n');
        }
    }

    let trimmed = md_buf.trim();
    if !trimmed.is_empty() {
        cells.push(Cell {
            kind: CellKind::Markdown,
            content: trimmed.to_string(),
        });
    }

    Notebook { cells }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_markdown_and_code_cells() {
        let src = "# Title\n\nIntro text.\n\n```rust\nlet x = 1;\n```\n\nDone.\n";
        let nb = parse_notebook(src);
        assert_eq!(nb.cells.len(), 3);
        assert_eq!(nb.cells[0].kind, CellKind::Markdown);
        assert_eq!(
            nb.cells[1].kind,
            CellKind::Code {
                language: "rust".into()
            }
        );
        assert_eq!(nb.cells[1].content, "let x = 1;");
        assert_eq!(nb.cells[2].kind, CellKind::Markdown);
    }
}

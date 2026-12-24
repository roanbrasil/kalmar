use quote::ToTokens;
use serde_json::{json, Value};
use syn::{parse::Parser, spanned::Spanned};

pub fn steps(src: &str) -> Result<Value, String> {
    if src.len() > 65536 {
        return Err("Limite de 64 KiB para depuração".into());
    }
    // Keep deeply nested expressions off the recursive parser's stack.
    if rustc_lexer::tokenize(src)
        .filter(|t| !matches!(t.kind, rustc_lexer::TokenKind::Whitespace))
        .nth(512)
        .is_some()
    {
        return Err("Divida o código em células menores para depurar (512 tokens)".into());
    }
    let statements = syn::Block::parse_within
        .parse_str(src)
        .map_err(|e| format!("Linha {}: {e}", e.span().start().line))?;
    let mut steps = Vec::new();
    for statement in statements {
        let span = statement.span();
        let text = src.get(span.byte_range()).ok_or("Intervalo inválido")?;
        steps.push(json!({"line":span.start().line,"source":text}));
    }
    Ok(Value::Array(steps))
}

pub fn methods() -> Value {
    static INDEX: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    INDEX.get_or_init(||{
        let mut rows=Vec::new();
        for item in syn::parse_file(include_str!("../../kalmar-tensor/src/lib.rs")).expect("tensor source").items {
            let syn::Item::Impl(block)=item else{continue};
            if block.trait_.is_some() || block.self_ty.to_token_stream().to_string()!="Tensor"{continue}
            for member in block.items{
                if let syn::ImplItem::Fn(f)=member{
                    if !matches!(f.vis,syn::Visibility::Public(_)){continue}
                    rows.push(json!({"name":f.sig.ident.to_string(),"receiver":f.sig.receiver().is_some(),"signature":f.sig.to_token_stream().to_string()}));
                }
            }
        }
        Value::Array(rows)
    }).clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn statements_keep_blocks_and_unicode() {
        let s = steps("// 🦀\nlet x = \";á\"; if true { dbg!(x); }\nx").unwrap();
        assert_eq!(s[0]["source"], "let x = \";á\";");
        assert_eq!(s[1]["source"], "if true { dbg!(x); }");
        assert_eq!(s[2]["line"], 3);
        assert!(steps("let a = ;").is_err());
        assert!(steps(&"!".repeat(600)).is_err());
    }
    #[test]
    fn tensor_index() {
        let m = methods();
        for (name, receiver) in [("matmul", true), ("zeros", false)] {
            assert!(m
                .as_array()
                .unwrap()
                .iter()
                .any(|r| r["name"] == name && r["receiver"] == receiver));
        }
    }
}

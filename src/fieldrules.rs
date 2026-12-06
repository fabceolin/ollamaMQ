//! Fork: field rules applied to a request body before it is queued.
//!
//! On a pool where every host keeps one model loaded at one context size, a
//! request with another tag of the same model, a different `options.num_ctx`
//! or a `keep_alive` makes Ollama reload or pin the model. These rules make
//! every request use the pool's own settings:
//! - `model`: another tag of the canonical model, or a listed alias, becomes
//!   the canonical name (all inference routes);
//! - `keep_alive`: removed (Ollama-native routes);
//! - `options.num_ctx`: removed when it is at most `max_num_ctx`, so the host
//!   default applies; refused with 400 when it is larger (Ollama-native routes).

use bytes::Bytes;

/// The rules; the default changes nothing.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FieldRules {
    pub canonical_model: Option<String>,
    pub model_aliases: Vec<String>,
    pub strip_keep_alive: bool,
    pub max_num_ctx: Option<u64>,
}

/// What the rules did to one body.
#[derive(Debug, PartialEq)]
pub enum Outcome {
    /// Forward the original bytes.
    Unchanged,
    /// Forward this body instead.
    Rewritten(Bytes),
    /// Answer 400 with this message.
    Rejected(String),
}

/// Apply the rules to the body of a request on `path`.
pub fn apply(rules: &FieldRules, path: &str, body: &[u8]) -> Outcome {
    let native = matches!(
        path,
        "/api/chat" | "/api/generate" | "/api/embed" | "/api/embeddings"
    );
    let openai = matches!(
        path,
        "/v1/chat/completions" | "/v1/completions" | "/v1/embeddings"
    );
    if !native && !openai || *rules == FieldRules::default() {
        return Outcome::Unchanged;
    }
    let Ok(serde_json::Value::Object(mut obj)) = serde_json::from_slice(body) else {
        return Outcome::Unchanged;
    };
    let mut changed = false;

    if let Some(canonical) = &rules.canonical_model
        && let Some(serde_json::Value::String(model)) = obj.get("model")
        && model != canonical
        && (base_name(model) == base_name(canonical)
            || rules
                .model_aliases
                .iter()
                .any(|a| a.eq_ignore_ascii_case(model)))
    {
        obj.insert("model".into(), serde_json::Value::String(canonical.clone()));
        changed = true;
    }

    if native && rules.strip_keep_alive && obj.remove("keep_alive").is_some() {
        changed = true;
    }

    if native
        && let Some(max) = rules.max_num_ctx
        && let Some(serde_json::Value::Object(options)) = obj.get_mut("options")
        && let Some(num_ctx) = options.get("num_ctx")
    {
        if let Some(n) = num_ctx.as_f64()
            && n > max as f64
        {
            return Outcome::Rejected(format!(
                "options.num_ctx {num_ctx} is above the pool limit {max}"
            ));
        }
        options.remove("num_ctx");
        changed = true;
    }

    if !changed {
        return Outcome::Unchanged;
    }
    match serde_json::to_vec(&obj) {
        Ok(v) => Outcome::Rewritten(Bytes::from(v)),
        Err(_) => Outcome::Unchanged,
    }
}

/// Model name without its tag, lower case: `Qwen3:Q8` -> `qwen3`.
fn base_name(model: &str) -> String {
    model
        .split(':')
        .next()
        .unwrap_or(model)
        .to_ascii_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn pool_rules() -> FieldRules {
        FieldRules {
            canonical_model: Some("qwen3.6-35b-a3b-mtp:UD-IQ4_XS".into()),
            model_aliases: vec!["qwen3.6:35b".into()],
            strip_keep_alive: true,
            max_num_ctx: Some(131072),
        }
    }

    fn rewritten(out: Outcome) -> Value {
        match out {
            Outcome::Rewritten(b) => serde_json::from_slice(&b).expect("json"),
            other => panic!("expected a rewrite, got {other:?}"),
        }
    }

    fn body(v: Value) -> Vec<u8> {
        serde_json::to_vec(&v).expect("json")
    }

    #[test]
    fn native_call_gets_the_pool_settings() {
        let out = apply(
            &pool_rules(),
            "/api/chat",
            &body(json!({
                "model": "qwen3.6-35b-a3b-mtp:OTRA",
                "messages": [],
                "keep_alive": -1,
                "format": {"type": "object"},
                "options": {"num_ctx": 32768, "temperature": 0}
            })),
        );
        assert_eq!(
            rewritten(out),
            json!({
                "model": "qwen3.6-35b-a3b-mtp:UD-IQ4_XS",
                "messages": [],
                "format": {"type": "object"},
                "options": {"temperature": 0}
            })
        );
    }

    #[test]
    fn alias_becomes_the_canonical_model_on_every_route() {
        for path in ["/api/generate", "/v1/chat/completions"] {
            let out = apply(&pool_rules(), path, &body(json!({"model": "QWEN3.6:35b"})));
            assert_eq!(
                rewritten(out)["model"],
                json!("qwen3.6-35b-a3b-mtp:UD-IQ4_XS"),
                "{path}"
            );
        }
    }

    #[test]
    fn other_model_keeps_its_name() {
        let out = apply(
            &pool_rules(),
            "/api/embed",
            &body(json!({"model": "nomic-embed-text", "input": "x", "keep_alive": "5m"})),
        );
        assert_eq!(
            rewritten(out),
            json!({"model": "nomic-embed-text", "input": "x"})
        );
    }

    #[test]
    fn num_ctx_above_the_limit_is_refused() {
        let out = apply(
            &pool_rules(),
            "/api/chat",
            &body(
                json!({"model": "qwen3.6-35b-a3b-mtp:UD-IQ4_XS", "options": {"num_ctx": 262144}}),
            ),
        );
        assert!(matches!(out, Outcome::Rejected(m) if m.contains("262144")));
    }

    #[test]
    fn num_ctx_at_the_limit_is_removed() {
        let out = apply(
            &pool_rules(),
            "/api/generate",
            &body(
                json!({"model": "qwen3.6-35b-a3b-mtp:UD-IQ4_XS", "options": {"num_ctx": 131072}}),
            ),
        );
        assert_eq!(
            rewritten(out),
            json!({"model": "qwen3.6-35b-a3b-mtp:UD-IQ4_XS", "options": {}})
        );
    }

    #[test]
    fn nothing_to_change_forwards_the_original_bytes() {
        let canonical = body(json!({"model": "qwen3.6-35b-a3b-mtp:UD-IQ4_XS", "messages": []}));
        let cases: Vec<(FieldRules, &str, Vec<u8>)> = vec![
            (pool_rules(), "/api/chat", canonical.clone()),
            (pool_rules(), "/api/chat", b"not json".to_vec()),
            (
                pool_rules(),
                "/api/pull",
                body(json!({"model": "qwen3.6:35b"})),
            ),
            (
                FieldRules::default(),
                "/api/chat",
                body(json!({"model": "qwen3.6:35b", "keep_alive": -1})),
            ),
        ];
        for (rules, path, b) in cases {
            assert_eq!(apply(&rules, path, &b), Outcome::Unchanged, "{path}");
        }
    }
}

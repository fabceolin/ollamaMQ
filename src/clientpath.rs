//! Fork: client identity from a URL prefix.
//!
//! A client that calls `http://broker/c/<client>/api/chat` is served exactly as
//! a call to `/api/chat` with the header `X-User-ID: <client>`. So each
//! pipeline gets its own fair-share queue by changing only its base URL, with
//! no code change for a new header. The rewrite runs before routing, so every
//! route, the auth middleware and the body limit see the plain path.

use axum::extract::Request;

/// Header that carries the client identity (`X-User-ID`).
pub const CLIENT_HEADER: &str = "x-user-id";

/// Rewrite `/c/<client>/<rest>` to `/<rest>` and set `X-User-ID: <client>`,
/// replacing any header the client sent. A name is 1 to 64 characters of
/// `A-Z a-z 0-9 . _ -`. Any other path is left unchanged.
pub fn rewrite_client_prefix<B>(mut req: Request<B>) -> Request<B> {
    let Some((name, tail)) = req
        .uri()
        .path()
        .strip_prefix("/c/")
        .and_then(|rest| rest.split_once('/'))
    else {
        return req;
    };
    if !valid_client_name(name) {
        return req;
    }
    let Ok(value) = axum::http::HeaderValue::from_str(name) else {
        return req;
    };
    let path_and_query = match req.uri().query() {
        Some(q) => format!("/{tail}?{q}"),
        None => format!("/{tail}"),
    };
    let mut parts = req.uri().clone().into_parts();
    let Ok(pq) = path_and_query.parse() else {
        return req;
    };
    parts.path_and_query = Some(pq);
    let Ok(uri) = axum::http::Uri::from_parts(parts) else {
        return req;
    };
    *req.uri_mut() = uri;
    req.headers_mut().insert(CLIENT_HEADER, value);
    req
}

fn valid_client_name(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-'))
}

/// Wrap a service (the whole router) so the rewrite runs before routing.
pub fn with_client_prefix<S>(svc: S) -> tower::util::MapRequest<S, fn(Request) -> Request> {
    tower::util::MapRequest::new(svc, rewrite_client_prefix::<axum::body::Body>)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use tower::ServiceExt;

    fn run(uri: &str, header: Option<&str>) -> (String, Option<String>) {
        let mut b = Request::builder().uri(uri);
        if let Some(h) = header {
            b = b.header(CLIENT_HEADER, h);
        }
        let out = rewrite_client_prefix(b.body(()).expect("request"));
        let user = out
            .headers()
            .get(CLIENT_HEADER)
            .map(|v| v.to_str().expect("ascii").to_string());
        (out.uri().to_string(), user)
    }

    #[test]
    fn prefix_becomes_the_client_header() {
        let cases: &[(&str, Option<&str>, &str, Option<&str>)] = &[
            ("/c/waz/api/chat", None, "/api/chat", Some("waz")),
            ("/c/waz/api/tags?a=1", None, "/api/tags?a=1", Some("waz")),
            (
                "/c/priming/v1/chat/completions",
                Some("other"),
                "/v1/chat/completions",
                Some("priming"),
            ),
            (
                "/c/a.b_c-9/api/generate",
                None,
                "/api/generate",
                Some("a.b_c-9"),
            ),
        ];
        for (uri, hdr, want_uri, want_user) in cases {
            let (got_uri, got_user) = run(uri, *hdr);
            assert_eq!(got_uri, *want_uri, "uri for {uri}");
            assert_eq!(got_user.as_deref(), *want_user, "user for {uri}");
        }
    }

    #[test]
    fn other_paths_pass_unchanged() {
        let long = format!("/c/{}/api/chat", "x".repeat(65));
        let cases: &[(&str, Option<&str>)] = &[
            ("/api/chat", Some("kept")),
            ("/api/chat", None),
            ("/c/waz", None),
            ("/c//api/chat", None),
            ("/c/bad%20name/api/chat", None),
            (long.as_str(), None),
        ];
        for (uri, hdr) in cases {
            let (got_uri, got_user) = run(uri, *hdr);
            assert_eq!(got_uri, *uri);
            assert_eq!(got_user.as_deref(), *hdr, "header for {uri}");
        }
    }

    /// The rewrite must wrap the router (it runs before routing): as a
    /// `Router::layer` it would run after routing, and `/c/waz/api/chat`
    /// would be a 404.
    #[tokio::test]
    async fn prefixed_call_reaches_the_plain_route() {
        let router = axum::Router::new().route(
            "/api/chat",
            axum::routing::post(|headers: axum::http::HeaderMap| async move {
                headers
                    .get(CLIENT_HEADER)
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("none")
                    .to_string()
            }),
        );
        let app = with_client_prefix(router);
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/c/waz/api/chat")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("infallible");
        assert_eq!(res.status(), 200);
        let body = axum::body::to_bytes(res.into_body(), 1024)
            .await
            .expect("body");
        assert_eq!(&body[..], b"waz");
    }
}

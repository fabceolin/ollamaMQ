//! Tests for the licityeasy fork additions (backend cooldown and requeue,
//! weighted fair share, loaded model after a served call).

use super::*;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::time::Duration;

type Script = Arc<dyn Fn(usize) -> (u16, u64) + Send + Sync>;

fn fork_state(urls: Vec<String>) -> Arc<AppState> {
    Arc::new(AppState::new(
        urls.into_iter().map(|u| (u, None)).collect(),
        5,     // request timeout
        86400, // load keep alive
        30,    // stuck_timeout
        1,     // max concurrent per backend
        "appconf.yaml".into(),
        Vec::new(),
        crate::reqlog::RequestLogger::disabled(),
        65_536,
        512 * 1024 * 1024,
    ))
}

/// Mark every backend as an online Ollama that lists `llama3`.
fn arm_all(state: &Arc<AppState>) {
    for b in state.backends.lock_or_recover().iter_mut() {
        b.is_online = true;
        b.api_type = BackendApiType::Ollama;
        b.available_models = Arc::new(["llama3".to_string()].into_iter().collect());
    }
}

fn enqueue(state: &Arc<AppState>, user: &str) -> mpsc::Receiver<ResponsePart> {
    let (tx, rx) = mpsc::channel(32);
    let body = Bytes::from(r#"{"model":"llama3","messages":[]}"#);
    state.queued_bytes.fetch_add(body.len() as u64, SeqCst);
    state
        .queues
        .lock_or_recover()
        .entry(user.to_string())
        .or_default()
        .push_back(Task {
            method: Method::POST,
            user: "127.0.0.1:41000".to_string(),
            path: "/api/chat".into(),
            headers: HeaderMap::new(),
            body,
            responder: tx,
            requested_model: Some("llama3".to_string()),
            stuck_warned: false,
            queued_at: std::time::Instant::now(),
            requeues: 0,
        });
    rx
}

/// First part the client receives: `Some(status)`, or `None` when the
/// proxy reported a transport error instead of a status.
async fn first_status(rx: &mut mpsc::Receiver<ResponsePart>) -> Option<u16> {
    let part = tokio::time::timeout(Duration::from_secs(15), rx.recv())
        .await
        .expect("no response within 15 s")
        .expect("responder closed");
    match part {
        ResponsePart::Status(s, _) => Some(s.as_u16()),
        ResponsePart::Error(_) => None,
        ResponsePart::Chunk(_) => panic!("chunk before status"),
    }
}

/// Ollama-like mock: lists `llama3` on `/api/tags`; every inference POST
/// is counted, recorded, and answered with `script(call_index)` =
/// (status, delay ms). 5xx answers carry a dead-runner error body.
async fn spawn_scripted_backend(
    script: Script,
) -> (String, Arc<AtomicUsize>, Arc<std::sync::Mutex<Vec<Bytes>>>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let bodies: Arc<std::sync::Mutex<Vec<Bytes>>> = Arc::default();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind scripted backend");
    let url = format!("http://{}", listener.local_addr().expect("addr"));
    let (c, b) = (calls.clone(), bodies.clone());
    tokio::spawn(async move {
        let app = axum::Router::new().route(
            "/{*path}",
            axum::routing::any(
                move |method: Method, uri: axum::extract::OriginalUri, body: Bytes| {
                    let (c, b, script) = (c.clone(), b.clone(), script.clone());
                    async move {
                        let path = uri.0.path().to_string();
                        if method == Method::GET && path == "/api/tags" {
                            return (
                                StatusCode::OK,
                                axum::Json(serde_json::json!({"models": [{"name": "llama3"}]})),
                            );
                        }
                        if method != Method::POST {
                            return (StatusCode::NOT_FOUND, axum::Json(serde_json::json!({})));
                        }
                        let n = c.fetch_add(1, SeqCst);
                        b.lock_or_recover().push(body);
                        let (status, delay) = script(n);
                        tokio::time::sleep(Duration::from_millis(delay)).await;
                        let status = StatusCode::from_u16(status).expect("status");
                        if status.is_server_error() {
                            (
                                status,
                                axum::Json(serde_json::json!(
                                    {"error": "llama runner process has terminated"}
                                )),
                            )
                        } else {
                            (
                                status,
                                axum::Json(serde_json::json!(
                                    {"message": {"role": "assistant", "content": "ok"}, "done": true}
                                )),
                            )
                        }
                    }
                },
            ),
        );
        let _ = axum::serve(listener, app).await;
    });
    (url, calls, bodies)
}

/// Mock that lists `llama3` but closes every inference connection without
/// answering (a host that died between two health probes).
async fn spawn_dropping_backend() -> (String, Arc<AtomicUsize>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let posts = Arc::new(AtomicUsize::new(0));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind dropping backend");
    let url = format!("http://{}", listener.local_addr().expect("addr"));
    let p = posts.clone();
    tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            let p = p.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 16384];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let head = String::from_utf8_lossy(&buf[..n]).to_string();
                if head.starts_with("GET /api/tags") {
                    let body = r#"{"models":[{"name":"llama3"}]}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                } else if head.starts_with("POST") {
                    p.fetch_add(1, SeqCst);
                    // Drop the socket without an answer.
                } else {
                    let _ = sock
                        .write_all(b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n")
                        .await;
                }
            });
        }
    });
    (url, posts)
}

fn always(status: u16, delay_ms: u64) -> Script {
    Arc::new(move |_| (status, delay_ms))
}

/// S5c of the field test: a host that answers 500 at once used to receive
/// every waiting request while the healthy host was busy.
#[tokio::test]
async fn fast_500_backend_does_not_swallow_the_queue() {
    let (bad, bad_calls, _) = spawn_scripted_backend(always(500, 0)).await;
    let (good, _, _) = spawn_scripted_backend(always(200, 150)).await;
    let state = fork_state(vec![bad, good]);
    arm_all(&state);
    let mut rxs: Vec<_> = (0..4).map(|_| enqueue(&state, "priming")).collect();
    let worker = tokio::spawn(run_worker(state.clone()));
    for rx in rxs.iter_mut() {
        assert_eq!(first_status(rx).await, Some(200));
    }
    worker.abort();
    assert!(
        bad_calls.load(SeqCst) <= 1,
        "the failing host kept getting calls"
    );
}

/// S5 of the field test: a host that drops connections (died after the
/// last probe) used to turn the whole queue into errors.
#[tokio::test]
async fn dropping_backend_does_not_swallow_the_queue() {
    let (bad, bad_posts) = spawn_dropping_backend().await;
    let (good, _, _) = spawn_scripted_backend(always(200, 150)).await;
    let state = fork_state(vec![bad, good]);
    arm_all(&state);
    let mut rxs: Vec<_> = (0..4).map(|_| enqueue(&state, "priming")).collect();
    let worker = tokio::spawn(run_worker(state.clone()));
    for rx in rxs.iter_mut() {
        assert_eq!(first_status(rx).await, Some(200));
    }
    worker.abort();
    assert!(
        bad_posts.load(SeqCst) <= 1,
        "the dead host kept getting calls"
    );
}

/// A request is tried at most 1 + MAX_REQUEUES (= 3) times; the third
/// failure reaches the client.
#[tokio::test]
async fn request_gets_the_error_after_two_requeues() {
    let (bad, bad_calls, _) = spawn_scripted_backend(always(500, 0)).await;
    let state = fork_state(vec![bad]);
    arm_all(&state);
    state.backend_cooldown_ms.store(50, SeqCst);
    let mut rx = enqueue(&state, "priming");
    let worker = tokio::spawn(run_worker(state.clone()));
    assert_eq!(first_status(&mut rx).await, Some(500));
    worker.abort();
    assert_eq!(bad_calls.load(SeqCst), 3);
}

/// After the cooldown the host is tried again; a success clears its
/// failure streak.
#[tokio::test]
async fn backend_serves_again_after_its_cooldown() {
    let script: Script = Arc::new(|n| if n == 0 { (500, 0) } else { (200, 0) });
    let (url, calls, _) = spawn_scripted_backend(script).await;
    let state = fork_state(vec![url]);
    arm_all(&state);
    state.backend_cooldown_ms.store(50, SeqCst);
    let mut rx = enqueue(&state, "priming");
    let worker = tokio::spawn(run_worker(state.clone()));
    assert_eq!(first_status(&mut rx).await, Some(200));
    worker.abort();
    assert_eq!(calls.load(SeqCst), 2);
    let b = &state.backends.lock_or_recover()[0];
    assert_eq!(b.fail_streak, 0);
    assert!(b.down_until.is_none());
}

fn enqueue_tagged(state: &Arc<AppState>, user: &str, tag: &str) -> mpsc::Receiver<ResponsePart> {
    let (tx, rx) = mpsc::channel(32);
    let body = Bytes::from(format!(
        r#"{{"model":"llama3","messages":[{{"role":"user","content":"{tag}"}}]}}"#
    ));
    state.queued_bytes.fetch_add(body.len() as u64, SeqCst);
    state
        .queues
        .lock_or_recover()
        .entry(user.to_string())
        .or_default()
        .push_back(Task {
            method: Method::POST,
            user: "127.0.0.1:41000".to_string(),
            path: "/api/chat".into(),
            headers: HeaderMap::new(),
            body,
            responder: tx,
            requested_model: Some("llama3".to_string()),
            stuck_warned: false,
            queued_at: std::time::Instant::now(),
            requeues: 0,
        });
    rx
}

/// Queue `n` calls for each user, run one backend, and return the users
/// in the order the backend served them.
async fn served_order(weights: &[(&str, f64)], users: &[&str], n: usize) -> Vec<String> {
    let (url, _, bodies) = spawn_scripted_backend(always(200, 10)).await;
    let state = fork_state(vec![url]);
    arm_all(&state);
    *state.user_weights.lock_or_recover() =
        weights.iter().map(|(u, w)| (u.to_string(), *w)).collect();
    let mut rxs = Vec::new();
    for i in 0..n {
        for u in users {
            rxs.push(enqueue_tagged(&state, u, &format!("{u}:{i}")));
        }
    }
    let worker = tokio::spawn(run_worker(state.clone()));
    for rx in rxs.iter_mut() {
        assert_eq!(first_status(rx).await, Some(200));
    }
    worker.abort();
    bodies
        .lock_or_recover()
        .iter()
        .map(|b| {
            let v: serde_json::Value = serde_json::from_slice(b).expect("json");
            let tag = v["messages"][0]["content"]
                .as_str()
                .expect("tag")
                .to_string();
            tag.split(':').next().expect("user").to_string()
        })
        .collect()
}

/// Weights a:3, b:1 with both queues full: of the first 8 calls served,
/// a gets 6 and b gets 2 (upstream round robin gives 4 and 4).
#[tokio::test]
async fn weights_split_the_slots_three_to_one() {
    let order = served_order(&[("a", 3.0), ("b", 1.0)], &["a", "b"], 6).await;
    let first8 = &order[..8];
    assert_eq!(first8.iter().filter(|u| *u == "a").count(), 6, "{order:?}");
}

/// A user missing from the weight table counts as weight 1.
#[tokio::test]
async fn unlisted_user_counts_as_weight_one() {
    let order = served_order(&[("heavy", 3.0)], &["heavy", "zz"], 6).await;
    let first8 = &order[..8];
    assert_eq!(
        first8.iter().filter(|u| *u == "heavy").count(),
        6,
        "{order:?}"
    );
}

#[test]
fn unusable_weights_are_dropped() {
    let input: HashMap<String, f64> = [
        ("ok", 2.0),
        ("zero", 0.0),
        ("neg", -1.0),
        ("nan", f64::NAN),
        ("inf", f64::INFINITY),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    let out = sanitize_user_weights(input);
    let mut keys: Vec<_> = out.keys().cloned().collect();
    keys.sort();
    assert_eq!(keys, vec!["ok".to_string()]);
}

/// A host that comes back online (restarted) starts without cooldown.
#[tokio::test]
async fn health_round_clears_cooldown_of_a_restarted_backend() {
    let (url, _, _) = spawn_scripted_backend(always(200, 0)).await;
    let state = fork_state(vec![url]);
    {
        let mut backends = state.backends.lock_or_recover();
        backends[0].is_online = false;
        backends[0].down_until = Some(std::time::Instant::now() + Duration::from_secs(60));
        backends[0].fail_streak = 3;
    }
    let client = state.client.clone();
    health_check_round(&state, &client, true, Duration::from_secs(2)).await;
    let b = &state.backends.lock_or_recover()[0];
    assert!(b.is_online);
    assert!(b.down_until.is_none());
    assert_eq!(b.fail_streak, 0);
}

fn llama_rules() -> crate::fieldrules::FieldRules {
    crate::fieldrules::FieldRules {
        canonical_model: Some("llama3".into()),
        model_aliases: Vec::new(),
        strip_keep_alive: true,
        max_num_ctx: Some(8192),
    }
}

/// Call the real handler; a request that waits in the queue for more than
/// 5 s fails the test instead of hanging it.
async fn call_handler_with(
    state: &Arc<AppState>,
    headers: HeaderMap,
    body: &'static str,
) -> axum::response::Response {
    let fut = proxy_handler(
        State(state.clone()),
        ConnectInfo("127.0.0.1:41001".parse().expect("addr")),
        Method::POST,
        headers,
        axum::extract::OriginalUri("/api/chat".parse().expect("uri")),
        Bytes::from_static(body.as_bytes()),
    );
    tokio::time::timeout(Duration::from_secs(5), fut)
        .await
        .expect("the handler did not answer within 5 s")
        .into_response()
}

async fn call_handler(state: &Arc<AppState>, body: &'static str) -> axum::response::Response {
    call_handler_with(state, HeaderMap::new(), body).await
}

/// Field test S6: the client's Content-Length describes the original body.
/// Forwarded with a shorter rewritten body, it made the host wait for bytes
/// that never came, until the request timeout.
#[tokio::test]
async fn rewritten_body_goes_out_with_its_own_length() {
    let (url, _, bodies) = spawn_scripted_backend(always(200, 0)).await;
    let state = fork_state(vec![url]);
    arm_all(&state);
    *state.field_rules.lock_or_recover() = llama_rules();
    let worker = tokio::spawn(run_worker(state.clone()));
    let body = r#"{"model":"llama3:q8","messages":[],"keep_alive":-1}"#;
    let mut headers = HeaderMap::new();
    headers.insert(axum::http::header::CONTENT_LENGTH, body.len().into());
    headers.insert(
        axum::http::header::CONTENT_TYPE,
        "application/json".parse().expect("header"),
    );
    let res = call_handler_with(&state, headers, body).await;
    worker.abort();
    assert_eq!(res.status(), StatusCode::OK);
    let got: serde_json::Value =
        serde_json::from_slice(&bodies.lock_or_recover()[0]).expect("json");
    assert_eq!(got, serde_json::json!({"model": "llama3", "messages": []}));
}

/// The backend receives the body after the rules, not the client's body.
#[tokio::test]
async fn backend_receives_the_rewritten_body() {
    let (url, _, bodies) = spawn_scripted_backend(always(200, 0)).await;
    let state = fork_state(vec![url]);
    arm_all(&state);
    *state.field_rules.lock_or_recover() = llama_rules();
    let worker = tokio::spawn(run_worker(state.clone()));
    let res = call_handler(
        &state,
        r#"{"model":"llama3:q8","messages":[],"keep_alive":-1,"options":{"num_ctx":4096}}"#,
    )
    .await;
    worker.abort();
    assert_eq!(res.status(), StatusCode::OK);
    let got: serde_json::Value =
        serde_json::from_slice(&bodies.lock_or_recover()[0]).expect("json");
    assert_eq!(
        got,
        serde_json::json!({"model": "llama3", "messages": [], "options": {}})
    );
}

/// A refused body never reaches the queue.
#[tokio::test]
async fn num_ctx_above_the_limit_gets_400_and_is_not_queued() {
    let state = fork_state(vec!["http://127.0.0.1:9".into()]);
    *state.field_rules.lock_or_recover() = llama_rules();
    let res = call_handler(&state, r#"{"model":"llama3","options":{"num_ctx":16384}}"#).await;
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    assert!(
        state
            .queues
            .lock_or_recover()
            .values()
            .all(|q| q.is_empty())
    );
}

/// Mock of a cold Ollama host: it lists `llama3`, its `/api/ps` reports no
/// loaded model (what a health probe taken before the call sees), and it
/// answers every inference call with 200.
async fn spawn_cold_ollama_backend() -> (String, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind cold backend");
    let url = format!("http://{}", listener.local_addr().expect("addr"));
    let c = calls.clone();
    tokio::spawn(async move {
        let app = axum::Router::new().route(
            "/{*path}",
            axum::routing::any(move |method: Method, uri: axum::extract::OriginalUri| {
                let c = c.clone();
                async move {
                    match (method, uri.0.path()) {
                        (Method::GET, "/api/tags") => (
                            StatusCode::OK,
                            axum::Json(serde_json::json!({"models": [{"name": "llama3"}]})),
                        ),
                        (Method::GET, "/api/ps") => {
                            (StatusCode::OK, axum::Json(serde_json::json!({"models": []})))
                        }
                        (Method::POST, _) => {
                            c.fetch_add(1, SeqCst);
                            (
                                StatusCode::OK,
                                axum::Json(serde_json::json!(
                                    {"message": {"role": "assistant", "content": "ok"}, "done": true}
                                )),
                            )
                        }
                        _ => (StatusCode::NOT_FOUND, axum::Json(serde_json::json!({}))),
                    }
                }
            }),
        );
        let _ = axum::serve(listener, app).await;
    });
    (url, calls)
}

/// Wait until `n` requests are done and every slot is free again.
async fn wait_until_done(state: &Arc<AppState>, n: usize) {
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let done = {
                let backends = state.backends.lock_or_recover();
                backends.iter().map(|b| b.processed_count).sum::<usize>() == n
                    && backends.iter().all(|b| b.active_requests == 0)
            };
            if done {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the requests were not done within 10s");
}

/// A host that has just served a model has that model loaded. The next
/// request for the model must go there and not to a cold host, also before
/// the next health probe (every 10 s) sees the load. Before, a client that
/// sent one call after another to cold hosts paid one cold load per host:
/// 57 s, then 208 s on the second host, in production on 2026-12-07.
#[tokio::test]
async fn a_served_model_counts_as_loaded_before_the_next_probe() {
    let (a, a_calls) = spawn_cold_ollama_backend().await;
    let (b, b_calls) = spawn_cold_ollama_backend().await;
    let state = fork_state(vec![a, b]);
    arm_all(&state);
    for backend in state.backends.lock_or_recover().iter_mut() {
        backend.loaded_state_known = true; // probed: nothing loaded
    }
    let worker = tokio::spawn(run_worker(state.clone()));
    // The first health round starts with the worker. Let it finish, so that
    // it cannot overwrite the loaded state between the two requests.
    tokio::time::sleep(Duration::from_millis(500)).await;

    let mut first = enqueue(&state, "waz");
    assert_eq!(first_status(&mut first).await, Some(200));
    wait_until_done(&state, 1).await;
    let mut second = enqueue(&state, "waz");
    assert_eq!(first_status(&mut second).await, Some(200));
    wait_until_done(&state, 2).await;
    worker.abort();

    let calls = (a_calls.load(SeqCst), b_calls.load(SeqCst));
    assert!(
        calls == (2, 0) || calls == (0, 2),
        "the second call went to a cold host: calls {calls:?}"
    );
}

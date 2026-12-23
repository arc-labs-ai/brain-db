//! Native SPACE_LIST over a real placement catalog and keystore.
//!
//! Every test runs with two namespace stores and three resident spaces per
//! shard, so a test's second namespace is admitted beside its first.

#![cfg(target_os = "linux")]

use brain_metadata::api_keys::bits;
use brain_protocol::envelope::{request::RequestBody, response::ResponseBody};
use brain_protocol::{
    ActAs, ErrorCodeWire, SessionCreateRequest, SpaceCreateRequest, SpaceDeleteRequest,
    SpaceListRequest, SpaceListResponse, SpaceView, SPACE_LIST_MAX_LIMIT, SPACE_LIST_MAX_SPACES,
};
use brain_server::config;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

mod support_derived;
mod support_harness;

use support_derived::{Client, Space};
use support_harness::start_with_real_keystore;

const TENANT: &str = "tenant-space-list";
const OTHER_TENANT: &str = "tenant-space-list-other";
const SUBJECT: &str = "list-reader";
const ACTIVE: Space = Space::new(TENANT, "active");
const RETIRED: Space = Space::new(TENANT, "retired");

async fn page(client: &mut Client, scope: Space, limit: u32, cursor: Vec<u8>) -> ResponseBody {
    named_page(client, scope, limit, cursor, Vec::new()).await
}

async fn named_page(
    client: &mut Client,
    scope: Space,
    limit: u32,
    cursor: Vec<u8>,
    spaces: Vec<String>,
) -> ResponseBody {
    let request = RequestBody::SpaceList(SpaceListRequest {
        limit,
        cursor,
        spaces,
        act_as: scope.act_as(SUBJECT),
    });
    client.call(request).await.1
}

async fn named(
    client: &mut Client,
    scope: Space,
    limit: u32,
    cursor: Vec<u8>,
    spaces: &[&str],
) -> SpaceListResponse {
    let spaces = spaces.iter().map(|space| (*space).to_owned()).collect();
    let response = named_page(client, scope, limit, cursor, spaces).await;
    let ResponseBody::SpaceList(listed) = response else {
        panic!("SPACE_LIST with spaces failed: {response:?}");
    };
    assert!(listed.cross_shard_complete);
    listed
}

async fn listed(
    client: &mut Client,
    scope: Space,
    limit: u32,
    cursor: Vec<u8>,
) -> SpaceListResponse {
    let response = page(client, scope, limit, cursor).await;
    let ResponseBody::SpaceList(listed) = response else {
        panic!("SPACE_LIST failed: {response:?}");
    };
    assert!(listed.cross_shard_complete);
    listed
}

async fn list(client: &mut Client, scope: Space, limit: u32) -> Vec<String> {
    let listed = listed(client, scope, limit, Vec::new()).await;
    assert!(
        listed.next_cursor.is_empty(),
        "one page holds the namespace"
    );
    listed.spaces.into_iter().map(|row| row.space).collect()
}

/// The request field a refusal names, asserting it is InvalidArgument.
fn refused_field(response: ResponseBody) -> String {
    let ResponseBody::Error(error) = response else {
        panic!("expected a refusal, got {response:?}");
    };
    assert_eq!(error.code, ErrorCodeWire::InvalidArgument, "{error:?}");
    error
        .details
        .and_then(|details| details.field)
        .expect("the refused field")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lists_created_spaces_and_excludes_retired_spaces_across_restart() {
    support_harness::install_multi_namespace_bounds();
    let data = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data.path()).await;
    let mut client = Client::connect(&server, &[TENANT]).await;
    client.create_space(ACTIVE, SUBJECT).await;
    client.create_space(RETIRED, SUBJECT).await;

    let mut before = list(&mut client, ACTIVE, 10).await;
    before.sort_unstable();
    assert_eq!(before, [ACTIVE.name, RETIRED.name]);

    let (_, response) = client
        .call(RequestBody::SpaceDelete(SpaceDeleteRequest {
            act_as: RETIRED.act_as(SUBJECT),
        }))
        .await;
    let ResponseBody::SpaceDelete(deleted) = response else {
        panic!("SPACE_DELETE failed: {response:?}");
    };
    assert!(deleted.existed);
    assert_eq!(list(&mut client, ACTIVE, 10).await, [ACTIVE.name]);
    drop(client);
    server.stop().await;

    let server = start_with_real_keystore(data.path()).await;
    let mut client = Client::connect(&server, &[TENANT]).await;
    assert_eq!(list(&mut client, ACTIVE, 10).await, [ACTIVE.name]);
    drop(client);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lists_only_the_callers_namespace() {
    support_harness::install_multi_namespace_bounds();
    let data = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data.path()).await;
    let mut first = Client::connect(&server, &[TENANT]).await;
    let mut second = Client::connect(&server, &[OTHER_TENANT]).await;
    let other = Space::new(OTHER_TENANT, "other-active");
    first.create_space(ACTIVE, SUBJECT).await;
    second.create_space(other, SUBJECT).await;

    assert_eq!(list(&mut first, ACTIVE, 10).await, [ACTIVE.name]);
    assert_eq!(list(&mut second, other, 10).await, [other.name]);
    drop((first, second));
    server.stop().await;
}

async fn create_numbered_space(client: &mut Client, index: usize) {
    let request = RequestBody::SpaceCreate(SpaceCreateRequest {
        metadata: None,
        act_as: Some(ActAs {
            namespace: TENANT.into(),
            space: format!("space-{index:04}"),
            subject: SUBJECT.into(),
            grant: bits::STANDARD_SPACE,
        }),
        extraction: brain_protocol::ExtractionMode::Enabled,
    });
    let (_, response) = client.call(request).await;
    assert!(
        matches!(&response, ResponseBody::SpaceCreate(created) if created.created),
        "SPACE_CREATE failed for space {index}: {response:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pages_cross_their_boundaries_without_gaps_or_duplicates() {
    support_harness::install_multi_namespace_bounds();
    let data = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data.path()).await;
    let mut client = Client::connect(&server, &[TENANT]).await;
    for index in 0..7 {
        create_numbered_space(&mut client, index).await;
    }
    let mut other = Client::connect(&server, &[OTHER_TENANT]).await;
    let foreign = Space::new(OTHER_TENANT, "other-active");
    other.create_space(foreign, SUBJECT).await;
    let scope = Space::new(TENANT, "space-0000");

    let whole = list(&mut client, scope, 7).await;
    assert_eq!(whole.len(), 7);
    let (mut paged, mut lengths, mut cursor) = (Vec::new(), Vec::new(), Vec::new());
    loop {
        let listed = listed(&mut client, scope, 3, cursor).await;
        lengths.push(listed.spaces.len());
        paged.extend(listed.spaces.into_iter().map(|row| row.space));
        if listed.next_cursor.is_empty() {
            break;
        }
        assert_eq!(listed.next_cursor.len(), 16);
        cursor = listed.next_cursor;
    }
    assert_eq!(lengths, [3, 3, 1]);
    assert_eq!(
        paged, whole,
        "the pages are the whole listing, in its order"
    );

    // A cursor is a position, not an authority: another tenant's cursor
    // positions inside the caller's own spaces.
    let first = listed(&mut client, scope, 1, Vec::new()).await;
    let resumed = listed(&mut other, foreign, 10, first.next_cursor).await;
    assert!(resumed.spaces.iter().all(|row| row.space == foreign.name));

    for limit in [0, SPACE_LIST_MAX_LIMIT + 1] {
        assert_eq!(
            refused_field(page(&mut client, scope, limit, Vec::new()).await),
            "limit"
        );
    }
    for cursor in [vec![0; 16], vec![7; 15]] {
        assert_eq!(
            refused_field(page(&mut client, scope, 3, cursor).await),
            "cursor"
        );
    }
    drop((client, other));
    server.stop().await;
}

/// Cold space generations opened since the server started, over every shard.
async fn cold_opens(server: &support_harness::Server) -> u64 {
    let mut stream = TcpStream::connect(server.admin_addr)
        .await
        .expect("metrics connect");
    stream
        .write_all(b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .await
        .expect("metrics request");
    let mut metrics = String::new();
    stream
        .read_to_string(&mut metrics)
        .await
        .expect("metrics response");
    let opens: Vec<u64> = metrics
        .lines()
        .filter(|line| line.starts_with("brain_space_cold_opens_total{"))
        .map(|line| {
            line.rsplit(' ')
                .next()
                .and_then(|count| count.parse().ok())
                .expect("a cold-open count")
        })
        .collect();
    assert!(
        !opens.is_empty(),
        "the scrape carries the cold-open counter"
    );
    opens.iter().sum()
}

async fn create_session(client: &mut Client, scope: Space, session_id: u64) {
    let (_, response) = client
        .call(RequestBody::SessionCreate(SessionCreateRequest {
            session_id,
            title: None,
            act_as: scope.act_as(SUBJECT),
        }))
        .await;
    assert!(
        matches!(&response, ResponseBody::SessionCreate(created) if created.created),
        "SESSION_CREATE failed: {response:?}"
    );
}

fn by_name<'a>(rows: &'a [SpaceView], name: &str) -> &'a SpaceView {
    rows.iter()
        .find(|row| row.space == name)
        .unwrap_or_else(|| panic!("{name} is listed"))
}

/// A space that left residency through a close is listed, whole and named,
/// from its summary: neither the listing nor `spaces` opens it. A write
/// reopens the space and the next listing shows it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn closed_spaces_are_listed_without_opening_them() {
    support_harness::install_multi_namespace_bounds();
    let data = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data.path()).await;
    let mut client = Client::connect(&server, &[TENANT]).await;
    for index in 0..3 {
        create_numbered_space(&mut client, index).await;
    }
    let scope = Space::new(TENANT, "space-0000");
    let busy = Space::new(TENANT, "space-0001");
    create_session(&mut client, busy, 1).await;
    create_session(&mut client, busy, 2).await;
    let mut other = Client::connect(&server, &[OTHER_TENANT]).await;
    let foreign = Space::new(OTHER_TENANT, "space-0002-foreign");
    other.create_space(foreign, SUBJECT).await;
    let resident = listed(&mut client, scope, 10, Vec::new()).await.spaces;
    assert_eq!(resident.len(), 3);
    assert_eq!(by_name(&resident, busy.name).session_count, 2);
    drop((client, other));
    server.stop().await;

    let server = start_with_real_keystore(data.path()).await;
    let mut client = Client::connect(&server, &[TENANT]).await;
    let opened = cold_opens(&server).await;
    let closed = listed(&mut client, scope, 10, Vec::new()).await;
    assert_eq!(
        closed.spaces, resident,
        "a closed space lists the row it had while resident"
    );
    let picked = named(
        &mut client,
        scope,
        10,
        Vec::new(),
        &["space-0002", "space-0000", "missing", foreign.name],
    )
    .await;
    assert!(picked.next_cursor.is_empty());
    let expected: Vec<SpaceView> = resident
        .iter()
        .filter(|row| row.space == "space-0000" || row.space == "space-0002")
        .cloned()
        .collect();
    assert_eq!(
        picked.spaces, expected,
        "only the named spaces of the caller's namespace, in listing order"
    );
    assert_eq!(
        cold_opens(&server).await,
        opened,
        "listing and naming spaces opened none of them"
    );

    create_session(&mut client, busy, 3).await;
    let written = named(&mut client, scope, 10, Vec::new(), &[busy.name]).await;
    assert_eq!(written.spaces.len(), 1);
    assert_eq!(
        written.spaces[0].session_count, 3,
        "a write reopens the space"
    );
    drop(client);
    server.stop().await;

    let server = start_with_real_keystore(data.path()).await;
    let mut client = Client::connect(&server, &[TENANT]).await;
    let opened = cold_opens(&server).await;
    let listed_again = listed(&mut client, scope, 10, Vec::new()).await.spaces;
    assert_eq!(by_name(&listed_again, busy.name).session_count, 3);
    assert_eq!(cold_opens(&server).await, opened);
    drop(client);
    server.stop().await;
}

/// `spaces` pages by `limit` and `cursor` like the whole listing, and is
/// refused naming `spaces` when it names more than the most, a space twice,
/// or a string no space can have.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn named_spaces_page_and_refuse_a_bad_list() {
    support_harness::install_multi_namespace_bounds();
    let data = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data.path()).await;
    let mut client = Client::connect(&server, &[TENANT]).await;
    for index in 0..3 {
        create_numbered_space(&mut client, index).await;
    }
    let scope = Space::new(TENANT, "space-0000");
    let whole: Vec<String> = list(&mut client, scope, 10).await;
    let names = ["space-0002", "space-0000", "space-0001"];

    let (mut paged, mut cursor) = (Vec::new(), Vec::new());
    loop {
        let page = named(&mut client, scope, 2, cursor, &names).await;
        paged.extend(page.spaces.into_iter().map(|row| row.space));
        if page.next_cursor.is_empty() {
            break;
        }
        assert_eq!(page.next_cursor.len(), 16);
        cursor = page.next_cursor;
    }
    assert_eq!(
        paged, whole,
        "the named pages are the listing, in its order"
    );

    let too_many: Vec<String> = (0..=SPACE_LIST_MAX_SPACES)
        .map(|index| format!("space-{index:04}"))
        .collect();
    let twice = vec!["space-0000".to_owned(), "space-0000".to_owned()];
    let blank = vec![" ".to_owned()];
    for spaces in [too_many, twice, blank] {
        assert_eq!(
            refused_field(named_page(&mut client, scope, 10, Vec::new(), spaces).await),
            "spaces"
        );
    }
    drop(client);
    server.stop().await;
}

//! Extraction fixtures for suites whose guarantee needs derived entities and
//! facts but not any particular model output.
//!
//! Brain derives an entity only from a detected referent that a composed fact
//! cites, and composes facts only through the namespace's chat provider. The
//! fixtures stand in for both models:
//! - [`InitialsDetections`] detects initials-form names (`A. Johnson`) under
//!   [`LABEL`], which [`schema`] maps to the declared `Person` type;
//! - [`composer`] answers every compose call with one fact citing the memory,
//!   its detected names as participants and its first ISO calendar date
//!   (`2024-03-01`, or `2024-03-01T09:00:00Z` to date it on the timeline) as
//!   the fact's time.
//!
//! A space resolves the label only after [`declare`] or [`declare_names`]
//! uploads its schema.

#![cfg(target_os = "linux")]
#![allow(dead_code)]

use std::path::Path;
use std::sync::Arc;

use brain_metadata::api_keys::bits;
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{ActAs, SchemaScope, SchemaUploadRequest};
use brain_server::shard::ShardSpawnConfig;
use serde_json::{json, Value};

use super::support_extraction_provider::Provider;
use super::support_harness::{self, ProviderKey, Server};

/// The detection prompt of initials-form names.
pub const LABEL: &str = "initials-form person name";

/// The grant a caller needs to create a space, write into it and declare its
/// schema.
pub const GRANT: u32 = bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD;

/// The declared predicate every fixture fact maps to, by its alias.
pub const PREDICATE: &str = "mentions";

const DEFINITION: &str = "Name the participants of a statement.";

/// A schema for `namespace` that types every initials-form name as `Person`
/// and declares [`PREDICATE`], so each composed fact is also a statement.
pub fn schema(namespace: &str) -> String {
    format!(
        "{}define predicate {PREDICATE} {{\n\
             kind: Event\n\
             subject: Entity<Person>\n\
             object: Any\n\
             roles: [subject: required Entity<Person> slot subject, \
                     object: required Entity<Person> | text slot object]\n\
             aliases: [\"mention\"]\n\
             description: \"{DEFINITION}\"\n\
         }}\n",
        names_schema(namespace)
    )
}

/// A schema for `namespace` that types every initials-form name as `Person`
/// and declares no predicate: composed facts stay open assertions and file
/// their statements under the space's open `mention` predicate.
pub fn names_schema(namespace: &str) -> String {
    format!(
        "namespace {namespace}\n\
         define entity_type Person {{}}\n\
         define label_group initials_names {{\n\
             kind: Entity\n\
             labels: [initials_name: \"{LABEL}\" -> Person]\n\
         }}\n"
    )
}

/// SCHEMA_UPLOAD of [`schema`] into the space `act_as` names, with the
/// schema grant added to it.
pub fn declare(namespace: &str, act_as: Option<ActAs>) -> RequestBody {
    upload(schema(namespace), act_as)
}

/// SCHEMA_UPLOAD of [`names_schema`] into the space `act_as` names.
pub fn declare_names(namespace: &str, act_as: Option<ActAs>) -> RequestBody {
    upload(names_schema(namespace), act_as)
}

fn upload(schema_document: String, act_as: Option<ActAs>) -> RequestBody {
    RequestBody::SchemaUpload(SchemaUploadRequest {
        schema_document,
        dry_run: false,
        act_as: act_as.map(|mut act_as| {
            act_as.grant |= GRANT;
            act_as
        }),
        scope: SchemaScope::Space,
    })
}

/// Panics unless `body` accepts a [`declare`] or [`declare_names`] upload.
pub fn assert_declared(body: &ResponseBody) {
    match body {
        ResponseBody::SchemaUpload(upload) => assert!(
            upload.validation_errors.is_empty(),
            "the extraction schema is refused: {upload:?}"
        ),
        other => panic!("SCHEMA_UPLOAD of the extraction schema failed: {other:?}"),
    }
}

/// Detects `X. Name` spans: one capital letter and a period, a space, then a
/// capitalised word.
pub struct InitialsDetections;

impl InitialsDetections {
    pub fn spans(text: &str) -> Vec<(usize, usize)> {
        let bytes = text.as_bytes();
        let mut spans = Vec::new();
        for (start, initial) in text.char_indices() {
            let after_boundary = text[..start]
                .chars()
                .next_back()
                .is_none_or(|previous| !previous.is_alphanumeric());
            if !initial.is_ascii_uppercase()
                || !after_boundary
                || bytes.get(start + 1..start + 3) != Some(b". ")
            {
                continue;
            }
            let word = &text[start + 3..];
            if !word.chars().next().is_some_and(char::is_uppercase) {
                continue;
            }
            let len = word
                .char_indices()
                .find(|(_, c)| !c.is_alphanumeric())
                .map_or(word.len(), |(index, _)| index);
            spans.push((start, start + 3 + len));
        }
        spans
    }
}

impl brain_extractors::ClassifierModel for InitialsDetections {
    fn predict(
        &self,
        text: &str,
        labels: &[&str],
    ) -> Result<Vec<brain_extractors::ClassifiedSpan>, brain_extractors::ExtractorError> {
        if !labels.contains(&LABEL) {
            return Ok(Vec::new());
        }
        Ok(Self::spans(text)
            .into_iter()
            .map(|(start, end)| brain_extractors::ClassifiedSpan {
                label: LABEL.into(),
                text: text[start..end].into(),
                char_start: start,
                char_end: end,
                confidence: 0.99,
            })
            .collect())
    }

    fn version(&self) -> &str {
        "initials-detections"
    }
}

/// A chat provider composing [`facts`] for every memory. Detection runs
/// beside composition, so a compose call may carry no hints; the names then
/// reach the recall follow-up as its target mentions, and it composes the same
/// fact there.
pub async fn composer() -> Provider {
    Provider::scripted(|request| {
        let parts: Vec<Value> = request["messages"]
            .as_array()?
            .iter()
            .filter_map(|message| serde_json::from_str(message["content"].as_str()?).ok())
            .collect();
        let text = parts.iter().find(|part| part["sentences"].is_array())?["text"].as_str()?;
        let task = parts.iter().find(|part| part["instruction"].is_string())?;
        let names: Vec<&str> = task["hints"]
            .as_array()
            .or_else(|| task["target_mentions"].as_array())
            .into_iter()
            .flatten()
            .filter_map(|mention| mention["text"].as_str())
            .collect();
        Some(json!({"assertions": facts(text, &names)}))
    })
    .await
}

/// One fact quoting the whole memory or, past [`WHOLE_MEMORY_QUOTE_BYTES`],
/// the stretch from the first detected name to the last. Each name is a
/// person the role names with the system `person` kind. The first name is
/// its subject; its object is the second name or, for a single name, the
/// words after it; further names are participants. A name that recurs in the
/// quote is left out, since its quote would be ambiguous.
pub fn facts(text: &str, names: &[&str]) -> Vec<Value> {
    let mut found: Vec<(usize, &str)> = names
        .iter()
        .filter_map(|name| Some((text.find(name)?, *name)))
        .collect();
    found.sort_unstable();
    found.dedup_by_key(|(_, name)| *name);
    let (Some(first), Some(last)) = (
        found.first().map(|(start, _)| *start),
        found.iter().map(|(start, name)| start + name.len()).max(),
    ) else {
        return Vec::new();
    };
    let quote = if text.trim().len() <= WHOLE_MEMORY_QUOTE_BYTES {
        text.trim()
    } else {
        &text[first..last]
    };
    let cited: Vec<&str> = found
        .iter()
        .map(|(_, name)| *name)
        .filter(|name| quote.matches(name).count() == 1)
        .collect();
    if cited.is_empty() || text.matches(quote).count() != 1 {
        return Vec::new();
    }
    let remainder = quote
        .split_once(cited[0])
        .map(|(_, rest)| rest.trim().trim_end_matches('.').trim())
        .filter(|rest| !rest.is_empty() && quote.matches(*rest).count() == 1);
    vec![fact(quote, &cited, remainder, iso_date(text))]
}

/// The longest memory a fixture fact quotes whole.
pub const WHOLE_MEMORY_QUOTE_BYTES: usize = 1024;

fn fact(quote: &str, names: &[&str], remainder: Option<&str>, date: Option<(&str, &str)>) -> Value {
    let mut roles: Vec<_> = names
        .iter()
        .enumerate()
        .map(|(index, name)| {
            let role = match index {
                0 => "subject",
                1 => "object",
                _ => "participant",
            };
            json!({"role": role, "quote": name, "description": null, "name": name, "kind": "person"})
        })
        .collect();
    if let ([_], Some(remainder)) = (names, remainder) {
        roles.push(json!({"role": "object", "quote": remainder, "description": null}));
    }
    let time = date.map_or_else(
        || json!({"value": null, "precision": "unknown", "anchor": "time unstated", "quote": null, "rule": null}),
        |(date, precision)| json!({"value": date, "precision": precision, "anchor": "explicit date", "quote": date, "rule": null}),
    );
    json!({
        "id": null, "quote": quote,
        "predicate": {"base_form": "mention", "definition": DEFINITION, "symmetric": false},
        "roles": roles, "circumstances": [], "polarity": "positive", "modality": "actual",
        "recurrence": "single", "property": null, "basis": "stated", "links": [], "value_time": null, "time": time,
        "source": {"who": "unknown creator", "relayed_by": null}
    })
}

/// The first ISO calendar date in `text` with its precision: `second` when a
/// UTC time follows it (`2024-03-01T09:00:00Z`), otherwise `day`. A civil
/// date names no instant, so only the UTC form dates a fact on the timeline.
fn iso_date(text: &str) -> Option<(&str, &'static str)> {
    let bytes = text.as_bytes();
    let shaped = |start: usize, pattern: &[u8]| {
        bytes
            .get(start..start + pattern.len())
            .is_some_and(|window| {
                window
                    .iter()
                    .zip(pattern)
                    .all(|(byte, expected)| match expected {
                        b'9' => byte.is_ascii_digit(),
                        literal => byte == literal,
                    })
            })
    };
    (0..bytes.len()).find_map(|start| {
        let bounded_before = start == 0 || !bytes[start - 1].is_ascii_digit();
        if !bounded_before || !shaped(start, b"9999-99-99") {
            return None;
        }
        if shaped(start + 10, b"T99:99:99Z") {
            return Some((&text[start..start + 20], "second"));
        }
        let bounded_after = bytes
            .get(start + 10)
            .is_none_or(|next| !next.is_ascii_digit());
        bounded_after.then(|| (&text[start..start + 10], "day"))
    })
}

/// The chat credential [`composer`] answers for, registered for `namespace`.
pub fn provider_key<'a>(namespace: &'a str, provider: &'a Provider) -> ProviderKey<'a> {
    ProviderKey {
        namespace,
        provider: "openai",
        base_url: &provider.base_url,
        model: "fixture-chat",
        api_key: "sk-fixture-extraction",
    }
}

/// Boot one shard on the deployment's real key material with [`composer`]
/// registered for `namespace` and [`InitialsDetections`] as its classifier.
pub async fn start(
    data_dir: &Path,
    namespace: &str,
    provider: &Provider,
    dispatcher: Arc<dyn brain_embed::Dispatcher>,
    configure: impl Fn(ShardSpawnConfig) -> ShardSpawnConfig,
) -> Server {
    support_harness::start_with_configured_provider(
        data_dir,
        dispatcher,
        provider_key(namespace, provider),
        move |spawn| configure(spawn.with_fixture_classifier(Arc::new(InitialsDetections))),
    )
    .await
}

/// [`support_harness::start_with_statement_vectors`] with [`composer`]
/// registered for each of `namespaces` and [`InitialsDetections`] as its
/// classifier.
pub async fn start_with_statement_vectors(
    data_dir: &Path,
    namespaces: &[&str],
    provider: &Provider,
    dispatcher: Arc<dyn brain_embed::Dispatcher>,
    configure: impl Fn(&mut brain_server::config::Config),
) -> Server {
    let keys: Vec<_> = namespaces
        .iter()
        .map(|namespace| provider_key(namespace, provider))
        .collect();
    support_harness::start_with_statement_vectors_and_provider(
        data_dir,
        dispatcher,
        &keys,
        configure,
        |spawn| spawn.with_fixture_classifier(Arc::new(InitialsDetections)),
    )
    .await
}

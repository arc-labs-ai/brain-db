//! Sample the write-time composer in an isolated, single-memory metadata store.

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("compose_probe needs the Linux Brain metadata engine");
    std::process::exit(1);
}

#[cfg(target_os = "linux")]
mod probe {
    use std::fs;
    use std::io::{self, Write};
    use std::os::unix::fs::FileTypeExt;
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use brain_core::nodes::assertion_derivation::{
        ComposeDisposition, ComposeFailure, ComposeLimits, ComposeReason, ComposeWindowFailure,
        DerivationAttemptContext, DerivationGeneration, DerivationKey, DetectedMatch,
        MAX_DERIVATION_CANDIDATES, MAX_DETECTED_SPANS, MAX_SLOT_DOWNGRADES,
    };
    use brain_core::nodes::source_context::SourceIdentity;
    use brain_core::nodes::{
        Attachment, AudienceMember, CreatedAt, SegmentSource, Source, SourceContext,
        SourceContextParts, Zone,
    };
    use brain_core::time::{CivilDateTime, Span, TimePoint, TimePrecision, ZoneOffset};
    use brain_core::{
        MemoryId, MemoryKind, NamespaceId, RequestId, SessionId, SpaceId, SubjectId, TrustTier,
    };
    use brain_extractors::framework::assertion_stages::{
        compose_windows, ComposeCallFailure, ComposeInput, ComposeStageLimits, ComposeWindowLimits,
        DetectInput, DetectLimits,
    };
    use brain_extractors::llm::{LlmComposer, LLM_INPUT_TOKEN_BUDGET};
    use brain_extractors::ExtractorError;
    use brain_llm::client::{model_id_hash, LlmFuture, ProviderCallDiagnostics};
    use brain_llm::providers::openai::{OpenAIProbeEvent, OpenAIProbeFormat};
    use brain_llm::{FixedResolver, LlmClient, LlmError, LlmRequest, OpenAIClient, TenantGate};
    use brain_metadata::db::SPACE_RECORDS_OWNER_TABLE;
    use brain_metadata::namespace::namespace_intern_or_get;
    use brain_metadata::recovery::memory::seal_encode_source_context;
    use brain_metadata::schema::declared::ActiveVocabulary;
    use brain_metadata::space_schema::{
        commit_space_schema, SpaceSchemaDecls, SpaceSchemaMode, SpaceSchemaOrigin,
        SpaceSchemaRequest,
    };
    use brain_metadata::system_schema::system_declarations;
    use brain_metadata::tables::entity_mention::InMemoryEntityKeys;
    use brain_metadata::tables::entity_type::ENTITY_TYPES_TABLE;
    use brain_metadata::tables::memory::{MemoryMetadata, MemorySubject, MEMORIES_TABLE};
    use brain_metadata::tables::memory_payload::put_text;
    use brain_metadata::tables::relation_type::RELATION_TYPES_TABLE;
    use brain_metadata::tables::scope::RowScope;
    use brain_metadata::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
    use brain_metadata::{project_derivation_receipt, AdmissionInput, MetadataDb, SpaceDerivation};
    use brain_protocol::ops::assertion_read::{
        AssertionInspectRow, ComposeReceiptRowView, DerivationReceiptView,
        DERIVATION_RECEIPT_MAX_ROWS,
    };
    use brain_protocol::schema::{parse_schema, validator::validate_composed};
    use brain_storage::{wal::Lsn, NamespaceUuid, SpaceIdentity};
    use brain_workers::workers::extractor::ExtractorRetryPolicy;
    use redb::ReadableTable;
    use serde::{Deserialize, Serialize};
    use serde_json::{json, Value};

    type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
    const SUBJECT: SubjectId = SubjectId::from_bytes([0x22; 16]);
    const SOURCE_REVISION: u64 = 10;
    const COMPOSE_ATTEMPT_TIMEOUT: Duration = Duration::from_secs(30);

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Fixture {
        id: String,
        text: String,
        source_context: Option<FixtureSourceContext>,
        overlay: Option<String>,
        #[serde(default)]
        findings: Vec<Finding>,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct FixtureSourceContext {
        created_at: Option<FixtureCreatedAt>,
        creator: Option<SourceIdentity>,
        submitter: Option<SourceIdentity>,
        #[serde(default)]
        audience: Vec<FixtureAudienceMember>,
        source: Option<FixtureSource>,
        #[serde(default)]
        attachments: Vec<FixtureAttachment>,
        lang: Option<Box<str>>,
        region: Option<Box<str>>,
        #[serde(default)]
        segments: Vec<FixtureSegment>,
    }

    #[derive(Deserialize, Serialize)]
    #[serde(deny_unknown_fields)]
    struct FixtureCreatedAt {
        value: FixtureTimePoint,
        precision: TimePrecision,
        zone: Option<FixtureZone>,
    }

    #[derive(Deserialize, Serialize)]
    #[serde(rename_all = "snake_case")]
    enum FixtureTimePoint {
        Civil(CivilDateTime),
        UnixNanos(Box<str>),
    }

    #[derive(Deserialize, Serialize)]
    #[serde(rename_all = "snake_case")]
    enum FixtureZone {
        Iana(Box<str>),
        OffsetSeconds(ZoneOffset),
        Floating,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct FixtureAudienceMember {
        agent: SourceIdentity,
        primary: bool,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct FixtureSource {
        id: Option<Box<str>>,
        title: Option<Box<str>>,
        part_of: Option<Box<str>>,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct FixtureAttachment {
        text: Box<str>,
        media_type: Box<str>,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct FixtureSegment {
        span: Span,
        created_at: Option<FixtureCreatedAt>,
        creator: Option<SourceIdentity>,
    }

    impl FixtureCreatedAt {
        fn checked(&self) -> Result<CreatedAt> {
            let value = match &self.value {
                FixtureTimePoint::Civil(value) => TimePoint::Civil(*value),
                FixtureTimePoint::UnixNanos(value) => TimePoint::Instant(value.parse()?),
            };
            let zone = self.zone.as_ref().map(|zone| match zone {
                FixtureZone::Iana(name) => Zone::Iana(name.clone()),
                FixtureZone::OffsetSeconds(offset) => Zone::Offset(*offset),
                FixtureZone::Floating => Zone::Floating,
            });
            Ok(CreatedAt::new(value, self.precision, zone)?)
        }
    }

    impl FixtureSourceContext {
        fn into_checked(self, text: &str) -> Result<SourceContext> {
            let segments = self
                .segments
                .into_iter()
                .map(|segment| {
                    let created_at = segment.created_at.as_ref().map(FixtureCreatedAt::checked);
                    Ok(SegmentSource::new(
                        segment.span,
                        created_at.transpose()?,
                        segment.creator,
                    ))
                })
                .collect::<Result<_>>()?;
            let audience = self
                .audience
                .into_iter()
                .map(|member| AudienceMember {
                    agent: member.agent,
                    primary: member.primary,
                })
                .collect();
            let attachments = self
                .attachments
                .into_iter()
                .map(|attachment| Attachment {
                    text: attachment.text,
                    media_type: attachment.media_type,
                })
                .collect();
            Ok(SourceContext::new(
                SourceContextParts {
                    created_at: self
                        .created_at
                        .as_ref()
                        .map(FixtureCreatedAt::checked)
                        .transpose()?,
                    creator: self.creator,
                    submitter: self.submitter,
                    audience,
                    source: self.source.map(|source| Source {
                        id: source.id,
                        title: source.title,
                        part_of: source.part_of,
                    }),
                    attachments,
                    lang: self.lang,
                    region: self.region,
                    segments,
                },
                text,
            )?)
        }
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Finding {
        label: String,
        start: u32,
        end: u32,
        score: f32,
    }

    fn schema_properties(schema: &Value) -> usize {
        match schema {
            Value::Object(fields) => {
                fields
                    .get("properties")
                    .and_then(Value::as_object)
                    .map_or(0, |fields| fields.len())
                    + fields.values().map(schema_properties).sum::<usize>()
            }
            Value::Array(items) => items.iter().map(schema_properties).sum(),
            _ => 0,
        }
    }

    #[derive(Default)]
    struct Capture {
        requests: Mutex<Vec<Value>>,
        calls: Mutex<Vec<Arc<Mutex<CallMetrics>>>>,
    }

    #[derive(Default, Serialize)]
    struct CallMetrics {
        elapsed_ms: Option<u128>,
        ttfb_ms: Option<u128>,
        http_status: Option<u16>,
        response_bytes: Option<usize>,
        usage: Option<Usage>,
        #[serde(skip)]
        raw_response: Option<Value>,
    }

    #[derive(Deserialize, Serialize)]
    struct Usage {
        prompt_tokens: Option<u64>,
        completion_tokens: Option<u64>,
        total_tokens: Option<u64>,
    }

    impl CallMetrics {
        fn observe(&mut self, event: OpenAIProbeEvent<'_>, started: Instant) {
            if self.elapsed_ms.is_some() {
                return;
            }
            match event {
                OpenAIProbeEvent::Request => *self = Self::default(),
                OpenAIProbeEvent::Headers(status) => {
                    self.http_status = Some(status);
                    self.response_bytes = Some(0);
                }
                OpenAIProbeEvent::Chunk(bytes) => {
                    self.ttfb_ms
                        .get_or_insert_with(|| started.elapsed().as_millis());
                    *self.response_bytes.get_or_insert(0) += bytes;
                }
                OpenAIProbeEvent::Error => {
                    self.raw_response = Some(json!({"status": self.http_status, "body": ""}));
                }
                OpenAIProbeEvent::Body(body) => {
                    #[derive(Deserialize)]
                    struct Envelope {
                        usage: Option<Usage>,
                    }

                    self.usage = serde_json::from_slice::<Envelope>(body)
                        .ok()
                        .and_then(|envelope| envelope.usage);
                    self.raw_response = Some(json!({
                        "status": self.http_status, "body": String::from_utf8_lossy(body)
                    }));
                }
            }
        }
    }

    struct CallTimer {
        started: Instant,
        metrics: Arc<Mutex<CallMetrics>>,
    }

    impl Drop for CallTimer {
        fn drop(&mut self) {
            self.metrics.lock().unwrap().elapsed_ms = Some(self.started.elapsed().as_millis());
        }
    }

    fn record_window_failures(details: &mut Value, failures: &[ComposeWindowFailure]) {
        if !failures.is_empty() {
            details["decode"]["window_failures"] = json!(failures.iter().map(|failure| {
                json!({"window": failure.window, "span": failure.span, "reason": compose_failure_code(failure.reason)})
            }).collect::<Vec<_>>());
        }
    }

    fn compose_failure_code(reason: ComposeFailure) -> &'static str {
        match reason {
            ComposeFailure::Deferred => "deferred",
            ComposeFailure::Deadline => "deadline",
            ComposeFailure::ProviderRefused => "provider_refused",
            ComposeFailure::Unavailable => "unavailable",
            ComposeFailure::InvalidOutput => "invalid_output",
            ComposeFailure::LimitExceeded => "limit_exceeded",
            ComposeFailure::Declined => "declined",
        }
    }

    fn call_failure_json(failure: ComposeCallFailure) -> Value {
        let mut value = json!(failure.provider);
        value["window"] = json!(failure.window);
        value["window_count"] = json!(failure.window_count);
        value["elapsed_ms"] = json!(failure.elapsed_ms);
        value["reason"] = json!(compose_failure_code(failure.reason));
        value
    }

    struct ObservedClient {
        client: OpenAIClient,
        capture: Arc<Capture>,
        attempts: u32,
        compose_deadline: Option<Duration>,
        response_format: OpenAIProbeFormat,
    }

    fn compose_backoff(attempt: u32) -> Duration {
        Duration::from_nanos(brain_metadata::retry_backoff_nanos(
            u8::try_from(attempt).unwrap_or(u8::MAX),
        ))
    }

    impl ObservedClient {
        fn complete_once(
            &self,
            request: LlmRequest,
            diagnostics: Option<ProviderCallDiagnostics>,
        ) -> LlmFuture<'_> {
            let prompt = serde_json::from_str::<Value>(&request.messages[0].content)
                .unwrap_or_else(|_| json!(request.messages[0].content));
            let schema = request.response_schema.as_ref().expect("compose schema");
            self.capture.requests.lock().unwrap().push(json!({
                "schema_bytes": schema.to_string().len(),
                "schema_properties": schema_properties(schema),
                "model": request.model, "temperature": request.temperature,
                "max_tokens": request.max_tokens, "timeout_ms": request.timeout.as_millis() as u64,
                "system": request.system_blocks.iter().map(|block| &block.text).collect::<Vec<_>>(),
                "prompt": prompt, "response_schema": request.response_schema,
            }));
            let metrics = Arc::new(Mutex::new(CallMetrics::default()));
            self.capture
                .calls
                .lock()
                .unwrap()
                .push(Arc::clone(&metrics));
            let timer = CallTimer {
                started: Instant::now(),
                metrics: Arc::clone(&metrics),
            };
            let started = timer.started;
            let call = self.client.complete_for_probe(
                request,
                diagnostics,
                self.response_format,
                move |event| metrics.lock().unwrap().observe(event, started),
            );
            Box::pin(async move {
                let result = call.await;
                drop(timer);
                result
            })
        }

        fn complete_with_capture(
            &self,
            mut request: LlmRequest,
            diagnostics: Option<ProviderCallDiagnostics>,
        ) -> LlmFuture<'_> {
            // The compose stage bounds the whole window, including retries and backoff.
            request.timeout = self
                .compose_deadline
                .unwrap_or_else(|| request.timeout.min(COMPOSE_ATTEMPT_TIMEOUT));
            Box::pin(async move {
                for attempt in 1..self.attempts {
                    match self
                        .complete_once(request.clone(), diagnostics.clone())
                        .await
                    {
                        Err(LlmError::Timeout) => {
                            tokio::time::sleep(compose_backoff(attempt)).await
                        }
                        result => return result,
                    }
                }
                self.complete_once(request, diagnostics).await
            })
        }
    }

    impl LlmClient for ObservedClient {
        fn complete(&self, request: LlmRequest) -> LlmFuture<'_> {
            self.complete_with_capture(request, None)
        }

        fn complete_observed(
            &self,
            request: LlmRequest,
            diagnostics: ProviderCallDiagnostics,
        ) -> LlmFuture<'_> {
            self.complete_with_capture(request, Some(diagnostics))
        }

        fn model(&self) -> &str {
            self.client.model()
        }

        fn model_id_hash(&self) -> u64 {
            model_id_hash(self.model())
        }
    }

    struct Args {
        fixture: PathBuf,
        samples: usize,
        detect: String,
        socket: Option<PathBuf>,
        model: Option<String>,
        worker_model: String,
        max_tokens: Option<u32>,
        scratch: PathBuf,
        offline_port: Option<u16>,
        verbose: bool,
        one_call: bool,
        compose_deadline: Option<Duration>,
        response_format: Option<OpenAIProbeFormat>,
    }

    fn args() -> Result<Args> {
        let mut fixture = None;
        let mut samples = 1;
        let mut detect = "scripted".to_owned();
        let mut socket = None;
        let mut model = None;
        let mut worker_model = brain_extractors::NER_MODEL_DIR_NAME.to_owned();
        let mut max_tokens = None;
        let mut scratch = None;
        let mut offline_port = None;
        let mut verbose = false;
        let mut one_call = false;
        let mut compose_deadline = None;
        let mut response_format = None;
        let mut args = std::env::args().skip(1);
        while let Some(option) = args.next() {
            match option.as_str() {
                "--verbose" => {
                    verbose = true;
                    continue;
                }
                "--one-call" => {
                    one_call = true;
                    continue;
                }
                _ => {}
            }
            let value = args.next().ok_or("missing option value")?;
            match option.as_str() {
                "--fixture" => fixture = Some(PathBuf::from(value)),
                "--samples" => samples = value.parse::<usize>()?,
                "--detect" => detect = value,
                "--worker-socket" => socket = Some(PathBuf::from(value)),
                "--worker-model" => worker_model = value,
                "--model" => model = Some(value),
                "--max-tokens" => max_tokens = Some(value.parse::<u32>()?),
                "--offline-port" => offline_port = Some(value.parse()?),
                "--scratch" => scratch = Some(PathBuf::from(value)),
                "--compose-deadline-ms" => {
                    let millis = value.parse::<std::num::NonZeroU64>()?;
                    compose_deadline = Some(Duration::from_millis(millis.get()));
                }
                "--response-format" => {
                    response_format = Some(match value.as_str() {
                        "strict" => OpenAIProbeFormat::Strict,
                        "json-object" => OpenAIProbeFormat::JsonObject,
                        _ => return Err("--response-format requires strict or json-object".into()),
                    });
                }

                _ => return Err("unknown option".into()),
            }
        }
        if samples == 0 || max_tokens == Some(0) || model.as_deref() == Some("") {
            return Err("samples, model and max tokens must be nonempty".into());
        }
        if one_call && samples != 1 {
            return Err("--one-call requires one sample".into());
        }
        if !matches!(
            (detect.as_str(), socket.is_some()),
            ("scripted", false) | ("live" | "auto", true)
        ) {
            return Err("use --detect scripted or --detect live|auto --worker-socket PATH".into());
        }
        Ok(Args {
            fixture: fixture.ok_or("provide --fixture PATH")?,
            samples,
            detect,
            socket,
            model,
            worker_model,
            max_tokens,
            scratch: scratch.ok_or("provide --scratch DIR")?,
            offline_port,
            verbose,
            one_call,
            compose_deadline,
            response_format,
        })
    }

    fn default_model() -> String {
        if let Ok(model) = std::env::var("BRAIN__LLM__MODEL") {
            if !model.is_empty() {
                return model;
            }
        }
        "gpt-6.2-sol".to_owned()
    }

    struct Store {
        _directory: tempfile::TempDir,
        db: MetadataDb,
        identity: SpaceIdentity,
        memory: MemoryId,
        scope: RowScope,
        ingested_at: u64,
        keys: InMemoryEntityKeys,
        vocabulary: ActiveVocabulary,
        entity_types: Value,
        relation_types: Value,
        schema_namespace: String,
    }

    impl Store {
        fn new(
            scratch: &std::path::Path,
            fixture: &Fixture,
            source_context: Option<&SourceContext>,
        ) -> Result<Self> {
            let directory = tempfile::tempdir_in(scratch)?;
            let db = MetadataDb::open(directory.path().join("compose.redb"))?;
            let identity = SpaceIdentity::new(
                NamespaceUuid::allocate(),
                SpaceId::new(),
                uuid::Uuid::now_v7(),
            )?;
            let system = system_declarations()?;
            let baseline = system.baseline().initial(identity)?;
            let overlay = fixture.overlay.as_deref().map(parse_schema).transpose()?;
            let schema_namespace = overlay
                .as_ref()
                .map_or("probe", |document| document.namespace.as_str())
                .to_owned();
            let txn = db.write_txn()?;
            let namespace = namespace_intern_or_get(&txn, &schema_namespace, 1)?;
            let scope = RowScope::new(namespace, identity.space());
            let mut owner = [0; 64];
            owner[..16].copy_from_slice(identity.namespace().as_bytes());
            owner[16..32].copy_from_slice(&scope.space_id_bytes);
            owner[32..48].copy_from_slice(identity.generation().as_bytes());
            txn.open_table(SPACE_RECORDS_OWNER_TABLE)?
                .insert("generation", owner.as_slice())?;
            txn.open_table(SPACES_TABLE)?.insert(
                space_key(scope.namespace_id, scope.space_id_bytes),
                SpaceMetadata::new(0, "org:compose-probe".into(), None),
            )?;
            txn.open_table(MetadataDb::SPACE_SCHEMA_GENERATION_TABLE)?
                .insert(
                    (),
                    (
                        baseline.effective_epoch(),
                        *baseline.generation_id().as_bytes(),
                    ),
                )?;
            txn.commit()?;

            if let Some(overlay) = overlay {
                let validated = validate_composed(&overlay, system.schema().as_schema())
                    .map_err(|errors| format!("overlay validation: {errors:?}"))?;
                let request = SpaceSchemaRequest::new(
                    SpaceSchemaOrigin {
                        identity,
                        namespace,
                        request_id: RequestId::from([1; 16]),
                        request_digest: [1; 32],
                        at_unix_nanos: 1,
                    },
                    SpaceSchemaMode::Replace(SpaceSchemaDecls::from_schema(validated)?),
                    1,
                )?;
                commit_space_schema(db.statement_write_txn()?, &request, Lsn(1))?;
            }
            let read = db.read_txn()?;
            let vocabulary =
                MetadataDb::generation_records(&read, scope).assertion_vocabulary(identity)?;
            let mut entity_types = serde_json::Map::new();
            let entity_table = match read.open_table(ENTITY_TYPES_TABLE) {
                Ok(table) => Some(table),
                Err(redb::TableError::TableDoesNotExist(_)) => None,
                Err(error) => return Err(error.into()),
            };
            let entries = entity_table.as_ref().map(ReadableTable::iter).transpose()?;
            for entry in entries.into_iter().flatten() {
                let (key, row) = entry?;
                let row = row.value();
                let owner = if row.namespace_id == NamespaceId::SYSTEM.raw() {
                    "brain"
                } else {
                    &schema_namespace
                };
                entity_types.insert(
                    key.value().to_string(),
                    json!(format!("{owner}:{}", row.name)),
                );
            }
            let mut relation_types = serde_json::Map::new();
            for entry in read.open_table(RELATION_TYPES_TABLE)?.iter()? {
                let (key, row) = entry?;
                let row = row.value();
                relation_types.insert(
                    key.value().to_string(),
                    json!(format!("{}:{}", row.namespace, row.name)),
                );
            }
            let memory = MemoryId::pack(namespace.raw(), 1, 1);
            let mut keys = InMemoryEntityKeys::new([0x5a; 32]);
            keys.admit_subject(SUBJECT, [0x33; 32]);
            let subject = MemorySubject::new(SUBJECT)?;
            let sealed = seal_encode_source_context(
                Some(&keys),
                scope,
                memory,
                Some(subject),
                source_context,
            )?;
            let txn = db.write_txn()?;
            let ingested_at = brain_ops::clock::now_unix_nanos();
            let row = MemoryMetadata::new_active(
                memory,
                namespace,
                identity.space(),
                SessionId(1),
                memory.slot(),
                memory.version(),
                Some(subject),
                TrustTier::Observed,
                MemoryKind::Episodic,
                [0; 16],
                0.5,
                u32::try_from(fixture.text.len())?,
                ingested_at,
            )
            .with_encoded_at_lsn(SOURCE_REVISION)
            .with_sealed_source_context(sealed);
            txn.open_table(MEMORIES_TABLE)?
                .insert(memory.to_be_bytes(), row)?;
            put_text(&txn, Some(&keys), scope, memory, fixture.text.as_bytes())?;
            txn.commit()?;

            Ok(Self {
                _directory: directory,
                db,
                identity,
                memory,
                scope,
                ingested_at,
                keys,
                vocabulary,
                entity_types: Value::Object(entity_types),
                relation_types: Value::Object(relation_types),
                schema_namespace,
            })
        }
    }

    fn required_env(key: &'static str) -> Result<String> {
        std::env::var(key)
            .ok()
            .filter(|value| !value.trim().is_empty())
            .ok_or_else(|| format!("{key} is required").into())
    }

    #[derive(Serialize)]
    struct Sample {
        #[serde(flatten)]
        details: Value,
        assertions: Vec<AssertionInspectRow>,
        receipt: Option<DerivationReceiptView>,
    }

    fn write_row(out: &mut impl Write, row: &impl Serialize, secrets: &[&str]) -> Result<()> {
        let mut line = serde_json::to_string(row)?;
        for secret in secrets {
            let escaped = serde_json::to_string(secret)?;
            line = line.replace(&escaped[1..escaped.len() - 1], "[redacted]");
        }
        writeln!(out, "{line}")?;
        out.flush()?;
        Ok(())
    }

    fn classifier_failure_code(error: &(dyn std::error::Error + 'static)) -> &'static str {
        if let Some(ExtractorError::ClassifierUnavailable { code, .. }) =
            error.downcast_ref::<ExtractorError>()
        {
            return match *code {
                "overloaded" => "classifier_overloaded",
                "deadline" => "classifier_deadline",
                _ => "classifier_unavailable",
            };
        }
        if error.downcast_ref::<io::Error>().is_some_and(|error| {
            matches!(
                error.kind(),
                io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
            )
        }) {
            return "classifier_deadline";
        }
        "classifier_failed"
    }

    pub fn run() -> Result<()> {
        let args = args()?;
        let model = args.model.unwrap_or_else(default_model);
        let mut fixture: Fixture = serde_json::from_slice(&fs::read(&args.fixture)?)?;
        let created_at = serde_json::to_value(
            fixture
                .source_context
                .as_ref()
                .and_then(|source| source.created_at.as_ref()),
        )?;
        let source_context = fixture
            .source_context
            .take()
            .map(|source| source.into_checked(&fixture.text))
            .transpose()?;
        let store = Store::new(&args.scratch, &fixture, source_context.as_ref())?;
        let schema = store.vocabulary.schema();
        let input = DetectInput {
            memory_id: store.memory,
            text: &fixture.text,
            schema,
            deadline: Instant::now() + Duration::from_secs(60),
            limits: DetectLimits {
                max_group_windows: 4096,
                max_findings: MAX_DETECTED_SPANS,
            },
        };
        let socket = match args.socket.as_deref() {
            Some(path) if args.detect == "auto" => match path.metadata() {
                Ok(metadata) if metadata.file_type().is_socket() => Some(path),
                Ok(_) => None,
                Err(error) if error.kind() == io::ErrorKind::NotFound => None,
                Err(error) => return Err(error.into()),
            },
            socket => socket,
        };
        let detect = if socket.is_some() { "live" } else { "scripted" };
        let detect_fallback =
            (args.detect == "auto" && socket.is_none()).then_some("worker_socket_unavailable");
        let sample_details = |sample| {
            json!({
                "fixture": fixture.id, "sample": sample, "model": model,
                "output_shape": "lean",
                "compose_deadline_ms": args.compose_deadline.map(|deadline| deadline.as_millis()),
                "response_format": match args.response_format.unwrap_or_default() {
                    OpenAIProbeFormat::Strict => "strict",
                    OpenAIProbeFormat::JsonObject => "json-object",
                },
                "created_at": created_at, "ingested_at": store.ingested_at,
                "detect": detect, "detect_fallback": detect_fallback,
                "entity_types": store.entity_types, "relation_types": store.relation_types,
                "schema_namespace": store.schema_namespace,
            })
        };
        let mut out = io::stdout().lock();
        let findings = if let Some(socket) = socket {
            let progress_stall = std::time::Duration::from_secs(u64::from(
                brain_server::config::ExtractionWorkerConfig::default()
                    .progress_stall_sec
                    .get(),
            ));
            match brain_server::detect_on_socket(socket, &args.worker_model, input, progress_stall)
            {
                Ok(findings) => findings,
                Err(error) => {
                    let reason = classifier_failure_code(error.as_ref());
                    for sample in 1..=args.samples {
                        let mut details = sample_details(sample);
                        details["detections"] = json!([]);
                        details["request"] = Value::Null;
                        details["raw_response"] = Value::Null;
                        details["calls"] = json!([]);
                        details["decode"] = json!({"status": "failed", "reason": reason});
                        let row = Sample {
                            details,
                            assertions: Vec::new(),
                            receipt: None,
                        };
                        write_row(&mut out, &row, &[])?;
                    }
                    return Ok(());
                }
            }
        } else {
            let labels = input.labels();
            let matches = fixture
                .findings
                .iter()
                .map(|finding| {
                    let label = labels
                        .groups()
                        .iter()
                        .flat_map(|group| &group.labels)
                        .find(|label| label.key.as_ref() == finding.label)
                        .ok_or_else(|| format!("undeclared detection label {}", finding.label))?;
                    Ok(DetectedMatch {
                        label: label.id,
                        span: Span::new(finding.start, finding.end)?,
                        score: finding.score,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            input
                .complete(matches)
                .map_err(|failure| format!("detect: {failure:?}"))?
        };
        let detections: Vec<_> = findings
            .value()
            .as_slice()
            .iter()
            .map(|finding| {
                json!({"label": finding.label.0, "start": finding.span.start(),
                       "end": finding.span.end(), "score": finding.score})
            })
            .collect();

        let (base, key) = if let Some(port) = args.offline_port {
            brain_llm::egress::configure(brain_llm::EgressPolicy::Development);
            (
                format!("http://127.0.0.1:{port}/v1"),
                "compose-probe-offline-key".to_owned(),
            )
        } else {
            (
                required_env("OPENAI_PROXY_BASE_URL")?,
                required_env("OPENAI_PROXY_API_KEY")?,
            )
        };
        let raw_base = base.trim_end_matches('/');
        let capture = Arc::new(Capture::default());
        let client = OpenAIClient::with_endpoint(
            Arc::new(TenantGate::new(1, 16 * 1024 * 1024)),
            model.clone(),
            key.clone(),
            raw_base,
        );
        let client = if args.one_call || args.response_format.is_some() {
            client.without_feature_negotiation()
        } else {
            client
        };
        let attempts = if args.one_call {
            1
        } else {
            ExtractorRetryPolicy::default().max_apply_attempts_per_memory
        };
        let window_timeout = args.compose_deadline.unwrap_or_else(|| {
            COMPOSE_ATTEMPT_TIMEOUT * attempts
                + (1..attempts).map(compose_backoff).sum::<Duration>()
        });
        Instant::now()
            .checked_add(window_timeout)
            .ok_or("--compose-deadline-ms exceeds the supported clock range")?;
        let resolver = FixedResolver::new(Arc::new(ObservedClient {
            client,
            capture: Arc::clone(&capture),
            attempts,
            compose_deadline: args.compose_deadline,
            response_format: args.response_format.unwrap_or_default(),
        }));
        let composer = LlmComposer::new(&resolver, &store.schema_namespace, args.max_tokens);
        let attempt = DerivationAttemptContext::new(
            DerivationKey::new(store.memory, DerivationGeneration::new(1)?)?,
            SOURCE_REVISION,
            source_context,
            brain_core::nodes::IngestedAt::from_commit_clock(0),
            Arc::clone(schema),
        )?;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()?;
        for sample in 1..=args.samples {
            let call_failures = std::cell::RefCell::new(Vec::new());
            let record_failure = |failure| call_failures.borrow_mut().push(failure);
            let input = ComposeInput::new(
                &fixture.text,
                brain_extractors::framework::assertion_stages::MemoryOrigin::of_attempt(&attempt),
                &findings,
                schema,
                Instant::now() + window_timeout,
                ComposeStageLimits {
                    max_document_bytes: brain_protocol::MAX_PAYLOAD_BYTES,
                    candidates: ComposeLimits {
                        max_candidates: MAX_DERIVATION_CANDIDATES,
                        max_roles: MAX_SLOT_DOWNGRADES,
                    },
                },
            )
            .map_err(|failure| format!("compose input: {failure:?}"))?
            .with_failure_observer(&record_failure);
            let limits = if args.one_call {
                ComposeWindowLimits::new(usize::MAX, usize::MAX, 1)
            } else {
                ComposeWindowLimits::for_prompt(LLM_INPUT_TOKEN_BUDGET as usize, 1)
            };
            let started = Instant::now();
            let decoded = runtime.block_on(compose_windows(
                &composer,
                input,
                limits,
                window_timeout,
                tokio::time::sleep,
            ));
            let compose_elapsed_ms = started.elapsed().as_millis();
            let requests = std::mem::take(&mut *capture.requests.lock().unwrap());
            let calls = std::mem::take(&mut *capture.calls.lock().unwrap());
            let (metrics, responses): (Vec<_>, Vec<_>) = calls
                .iter()
                .map(|call| {
                    let mut call = call.lock().unwrap();
                    (json!(*call), call.raw_response.take())
                })
                .unzip();
            let responses: Vec<_> = responses.into_iter().flatten().collect();
            let mut details = sample_details(sample);
            details["detections"] = json!(detections);
            details["calls"] = json!(metrics);
            details["compose_elapsed_ms"] = json!(compose_elapsed_ms);
            details["request"] = json!(requests.first());
            details["raw_response"] = json!(responses.first());
            if requests.len() > 1 {
                details["requests"] = json!(requests);
                details["raw_responses"] = json!(responses);
            }
            let mut assertions = Vec::new();
            let mut admission_receipt = None;
            match decoded {
                Ok(decoded) => {
                    let composed = decoded.value();
                    let input = AdmissionInput::new(
                        store.identity,
                        store.scope,
                        &attempt,
                        &fixture.text,
                        findings.value(),
                        composed,
                    )?;
                    let receipt = composed.receipt_rows(findings.value())?;
                    details["decode"] = json!({
                        "status": "completed",
                        "used": receipt.used().iter().map(|id| id.0).collect::<Vec<_>>(),
                        "unused": receipt.unused().iter().map(|id| id.0).collect::<Vec<_>>(),
                        "outcomes": receipt.outcomes().iter().map(|entry| {
                            let (outcome, time_path) = match &entry.outcome {
                                ComposeDisposition::Rejected(ComposeReason::MalformedTimeAt(path)) => (
                                    ComposeDisposition::Rejected(ComposeReason::MalformedTime),
                                    Some(*path),
                                ),
                                outcome => (outcome.clone(), None),
                            };
                            ComposeReceiptRowView { ordinal: entry.ordinal, outcome, time_path }
                        }).collect::<Vec<_>>(),
                    });
                    record_window_failures(&mut details, receipt.window_failures());
                    let txn = store.db.statement_write_txn()?;
                    match SpaceDerivation::prepare_assertions(
                        &txn,
                        &store.keys,
                        &store.vocabulary,
                        input,
                        &|_| None,
                    ) {
                        Ok(prepared) => {
                            let rows = prepared.rows();
                            assertions = rows.rows().map(AssertionInspectRow::from).collect();
                            admission_receipt = Some(project_derivation_receipt(
                                rows,
                                DERIVATION_RECEIPT_MAX_ROWS,
                            )?);
                        }
                        Err(error) => details["admission_error"] = json!(error.to_string()),
                    }
                }
                Err(error) => {
                    let (reason, windows) = error.into_parts();
                    details["decode"] =
                        json!({"status": "failed", "reason": compose_failure_code(reason)});
                    record_window_failures(&mut details, &windows);
                }
            }
            let mut call_failures = call_failures.into_inner();
            call_failures.sort_by_key(|failure| failure.window);
            let call_failures: Vec<_> = call_failures.into_iter().map(call_failure_json).collect();
            let secrets = &[raw_base, &base, &key];
            if !call_failures.is_empty() {
                if args.verbose {
                    let mut stderr = io::stderr().lock();
                    for failure in &call_failures {
                        write_row(&mut stderr, failure, secrets)?;
                    }
                }
                details["decode"]["call_failures"] = json!(call_failures);
            }
            let row = Sample {
                details,
                assertions,
                receipt: admission_receipt,
            };
            write_row(&mut out, &row, secrets)?;
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn main() {
    if let Err(error) = probe::run() {
        eprintln!("compose_probe: {error}");
        std::process::exit(1);
    }
}

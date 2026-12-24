//! Exact-space schema validation, activation and mutation receipts.
//!
//! An activation becomes visible after its sealed WAL record syncs. A dry
//! run or exact repeat appends no record and leaves rebuild progress intact.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Instant;

use brain_core::nodes::assertion_derivation::SchemaGenerationId;
use brain_core::RequestId;
use brain_metadata::space_schema::{
    read_space_schema, read_space_schema_receipt, ActiveSchemaError, QualifiedName, SchemaScan,
    SchemaSnapshotLimits, SpaceSchemaCorruption, SpaceSchemaDecls, SpaceSchemaError,
    SpaceSchemaInvalid, SpaceSchemaMode, SpaceSchemaModeKind, SpaceSchemaOrigin,
    SpaceSchemaOutcome, SpaceSchemaPreparation, SpaceSchemaRefusal, SpaceSchemaRequest,
};
use brain_ops::dispatch::{authorize_native_request, blocking_storage};
use brain_ops::handlers::limits::{check_byte_len, SCHEMA_DOCUMENT_MAX_BYTES};
use brain_ops::handlers::schema_wire;
use brain_ops::writer::WalSinkError;
use brain_ops::{OpError, RequestCaller};
use brain_planner::executor::ResidentSpaceRecordsError;
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::schema::ops::schema_drop_target;
use brain_protocol::schema::{
    locate_spans, parse_schema_with_limits, validate_namespace, Schema, SchemaItem,
    SchemaParseLimits, ValidationError, ValidationErrorCode, ValidationErrors,
};
use brain_protocol::{
    SchemaDropResponse, SchemaReplaceResponse, SchemaScope, SchemaUploadResponse,
    SchemaValidateResponse, SchemaValidationErrorWire,
};
use brain_storage::wal::payload::{SchemaActivationRecordError, SpaceSchemaPayload};
use brain_storage::wal::Lsn;

use crate::machine::SchemaResourceLimits;

use super::errors::{unavailable, use_refusal};
use super::registry::JobClass;
use super::writes::{apply_failed, unresolved, Effect, LaneCtx, Stage, StageError};
use super::{
    check_schema_deadline, now_unix_nanos, require_scope, SchemaPreparation, SpaceOperations,
};

const DIGEST_CONTEXT: &str = "brain-db space schema request";

fn request_scope(request: &RequestBody) -> Option<SchemaScope> {
    match request {
        RequestBody::SchemaUpload(request) => Some(request.scope),
        RequestBody::SchemaReplace(request) => Some(request.scope),
        RequestBody::SchemaDrop(request) => Some(request.scope),
        RequestBody::SchemaValidate(request) => Some(request.scope.unwrap_or(SchemaScope::Space)),
        _ => None,
    }
}

impl SpaceOperations {
    pub async fn write_schema(
        self: Arc<Self>,
        caller: RequestCaller,
        request: RequestBody,
    ) -> Result<ResponseBody, OpError> {
        authorize_native_request(&caller, &request)?;
        require_scope(&caller)?;
        if request_scope(&request) != Some(SchemaScope::Space) {
            return Err(OpError::InvalidRequest(
                "a caller with a space declares schema at scope=space; scope=namespace is refused"
                    .into(),
            ));
        }
        let preparing = caller.clone();
        let (prepared, reservation) = if let Some(admission) = &self.schema_admission {
            let deadline = self.wait_until(None);
            let (prepared, reservation) = admission
                .prepare(deadline, move |limits, _, _| {
                    SchemaWrite::prepare(&preparing, request, Some((limits, deadline)))
                })
                .await?;
            (prepared, Some(reservation))
        } else {
            let prepared =
                blocking_storage(move || SchemaWrite::prepare(&preparing, request, None)).await?;
            (prepared, None)
        };
        let write = match prepared {
            PreparedSchema::Answer(answer) => return Ok(answer),
            PreparedSchema::Write(write) => write.with_reservation(reservation),
        };
        let key = self.slot_key(&caller).await?;
        let deadline = write.budget.map(|(_, deadline)| deadline);
        self.submit(key, write, JobClass::Foreground, deadline)
            .await
    }
}

enum Change {
    Document {
        schema: Schema,
        kind: DocumentRequest,
    },
    Drop {
        target_kind: u8,
        qualified: QualifiedName,
    },
}

pub struct SchemaWrite {
    namespace: String,
    request_id: RequestId,
    digest: [u8; 32],
    change: Change,
    budget: Option<(SchemaResourceLimits, Instant)>,
    reservation: Option<SchemaPreparation>,
}

enum PreparedSchema {
    Answer(ResponseBody),
    Write(SchemaWrite),
}

pub struct PendingSchema {
    payload: SpaceSchemaPayload,
    limits: SchemaSnapshotLimits,
    generation: Option<SchemaGenerationId>,
    answer: Answered,
    _reservation: Option<SchemaPreparation>,
}

struct Answered {
    namespace: String,
    kind: AnswerKind,
}

enum AnswerKind {
    Upload,
    Validate,
    Replace {
        dropped_count: u32,
    },
    Drop {
        target_kind: u8,
        target_name: String,
    },
}

impl Answered {
    fn accepted(self, revision: u32) -> ResponseBody {
        self.respond(Some(revision), Vec::new())
    }

    fn respond(
        self,
        revision: Option<u32>,
        validation_errors: Vec<SchemaValidationErrorWire>,
    ) -> ResponseBody {
        let namespace = self.namespace;
        let version = revision.unwrap_or(0);
        match self.kind {
            AnswerKind::Upload => ResponseBody::SchemaUpload(SchemaUploadResponse {
                namespace,
                schema_version: version,
                validation_errors,
            }),
            AnswerKind::Validate => ResponseBody::SchemaValidate(SchemaValidateResponse {
                namespace,
                would_be_version: version,
                validation_errors,
            }),
            AnswerKind::Replace { dropped_count } => {
                ResponseBody::SchemaReplace(SchemaReplaceResponse {
                    namespace,
                    schema_version: version,
                    dropped_count: revision.map_or(0, |_| dropped_count),
                    validation_errors,
                })
            }
            AnswerKind::Drop {
                target_kind,
                target_name,
            } => ResponseBody::SchemaDrop(SchemaDropResponse {
                namespace,
                schema_version: version,
                target_kind,
                target_name,
                dropped: revision.is_some(),
                live_rows: 0,
                validation_errors,
            }),
        }
    }

    fn rejected(self, mut errors: ValidationErrors, source: Option<&str>) -> ResponseBody {
        if let Some(source) = source {
            locate_spans(source, &mut errors);
        }
        self.respond(None, schema_wire::validation_errors(errors.iter()))
    }
}

#[derive(Clone, Copy)]
enum DocumentRequest {
    Upload { dry_run: bool },
    Replace,
    Validate,
}

impl DocumentRequest {
    fn answer(self) -> AnswerKind {
        match self {
            Self::Upload { .. } => AnswerKind::Upload,
            Self::Replace => AnswerKind::Replace { dropped_count: 0 },
            Self::Validate => AnswerKind::Validate,
        }
    }
}

impl SchemaWrite {
    fn with_reservation(mut self, reservation: Option<SchemaPreparation>) -> Self {
        self.reservation = reservation;
        self
    }

    fn prepare(
        caller: &RequestCaller,
        request: RequestBody,
        budget: Option<(SchemaResourceLimits, Instant)>,
    ) -> Result<PreparedSchema, OpError> {
        let namespace = caller.namespace.clone();
        let (document, kind) = match request {
            RequestBody::SchemaUpload(request) => (
                request.schema_document,
                DocumentRequest::Upload {
                    dry_run: request.dry_run,
                },
            ),
            RequestBody::SchemaReplace(request) => {
                if !request.force_drop_existing {
                    return Err(OpError::InvalidRequest(
                        "SCHEMA_REPLACE requires force_drop_existing=true".into(),
                    ));
                }
                (request.schema_document, DocumentRequest::Replace)
            }
            RequestBody::SchemaValidate(request) => {
                (request.schema_document, DocumentRequest::Validate)
            }
            RequestBody::SchemaDrop(request) => {
                if request.target_kind != schema_drop_target::PREDICATE
                    && request.target_kind != schema_drop_target::RELATION_TYPE
                {
                    return Err(OpError::InvalidRequest(format!(
                        "SCHEMA_DROP target_kind {} is neither a predicate nor a relation type",
                        request.target_kind
                    )));
                }
                if request.namespace != namespace {
                    return Err(OpError::Unauthorized(format!(
                        "SCHEMA_DROP: caller in namespace {namespace:?} cannot drop from namespace {:?}",
                        request.namespace
                    )));
                }
                let local = match request.target_name.split_once(':') {
                    Some((prefix, local)) if prefix == namespace => local,
                    Some((prefix, _)) => {
                        return Err(OpError::Unauthorized(format!(
                            "SCHEMA_DROP: caller in namespace {namespace:?} cannot drop from namespace {prefix:?}"
                        )));
                    }
                    None => request.target_name.as_str(),
                };
                let qualified = QualifiedName::new(&format!("{namespace}:{local}"))
                    .map_err(|error| OpError::InvalidRequest(error.to_string()))?;
                let change = Change::Drop {
                    target_kind: request.target_kind,
                    qualified,
                };
                let digest = change.digest();
                return Ok(PreparedSchema::Write(Self {
                    namespace,
                    request_id: RequestId::from(caller.operation_key()?),
                    digest,
                    change,
                    budget,
                    reservation: None,
                }));
            }
            _ => {
                return Err(OpError::Internal(
                    "a space schema write was prepared from another request".into(),
                ))
            }
        };
        let limits = budget.map_or_else(SchemaParseLimits::default, |(limits, _)| limits.parser());
        let schema = match parse_document(&namespace, &document, kind, limits)? {
            Ok(schema) => schema,
            Err(answer) => return Ok(PreparedSchema::Answer(answer)),
        };
        let request_id = if matches!(kind, DocumentRequest::Validate) {
            RequestId::new()
        } else {
            RequestId::from(caller.operation_key()?)
        };
        let change = Change::Document { schema, kind };
        let digest = change.digest();
        Ok(PreparedSchema::Write(Self {
            namespace,
            request_id,
            digest,
            change,
            budget,
            reservation: None,
        }))
    }

    pub fn stage(self, ctx: &mut LaneCtx<'_>) -> Stage<ResponseBody, PendingSchema> {
        self.try_stage(ctx).into()
    }

    fn try_stage(
        self,
        ctx: &mut LaneCtx<'_>,
    ) -> Result<Stage<ResponseBody, PendingSchema>, StageError> {
        let operation = ctx.records();
        let snapshot = operation.with_scoped_snapshot(unavailable, |txn, scope| {
            if !matches!(
                self.change,
                Change::Document {
                    kind: DocumentRequest::Validate,
                    ..
                }
            ) {
                let receipt = read_space_schema_receipt(
                    txn,
                    ctx.identity(),
                    ctx.namespace(),
                    self.request_id,
                )
                .map_err(unavailable)?;
                if let Some(receipt) = receipt {
                    return Ok(Err(receipt));
                }
            }
            read_space_schema(txn, scope).map(Ok).map_err(unavailable)
        })?;
        let mut answer = Answered {
            namespace: self.namespace,
            kind: self.change.answer(),
        };
        let active = match snapshot {
            Ok(active) => active,
            Err(receipt) => {
                if receipt.request_digest() != self.digest || receipt.mode() != self.change.mode() {
                    return Err(schema_repeat_conflict().into());
                }
                return Ok(Stage::Answer(Ok(answer.accepted(receipt.version()))));
            }
        };
        let expected_revision = active
            .as_ref()
            .map_or(0, |schema| schema.version())
            .checked_add(1)
            .ok_or_else(|| OpError::Conflict("schema revision is exhausted".into()))?;
        let prior = active.as_ref().map(|schema| schema.decls());
        let (mode, source, dry_run) = match self.change {
            Change::Document { mut schema, kind } => {
                let source = schema.source.take();
                let proposal = match typed_proposal(schema) {
                    Ok(proposal) => proposal,
                    Err(issue) => {
                        return Ok(Stage::Answer(Ok(
                            answer.rejected(vec![issue], source.as_deref())
                        )));
                    }
                };
                match kind {
                    DocumentRequest::Upload { dry_run } => {
                        (SpaceSchemaMode::Merge(proposal), source, dry_run)
                    }
                    DocumentRequest::Validate => (SpaceSchemaMode::Merge(proposal), source, true),
                    DocumentRequest::Replace => {
                        answer.kind = AnswerKind::Replace {
                            dropped_count: prior.map_or(0, |prior| removed(prior, &proposal)),
                        };
                        (SpaceSchemaMode::Replace(proposal), source, false)
                    }
                }
            }
            Change::Drop {
                target_kind,
                qualified,
            } => {
                if !check_drop_target(prior, target_kind, &qualified)? {
                    return Ok(Stage::Answer(Ok(answer.respond(None, Vec::new()))));
                }
                (
                    SpaceSchemaMode::Drop {
                        qualified_names: vec![qualified],
                    },
                    None,
                    false,
                )
            }
        };
        let mode = if prior.is_none()
            && matches!(&mode, SpaceSchemaMode::Merge(proposal) if !proposal.is_empty())
        {
            let store = ctx.stores().get(ctx.namespace()).map_err(unavailable)?;
            let txn = store.read_txn().map_err(unavailable)?;
            let base = brain_metadata::schema::store::effective_schema(
                &txn,
                brain_metadata::DeclScope::base(&answer.namespace),
            )
            .map_err(unavailable)?;
            match base {
                Some(base) => {
                    let declarations = typed_proposal(base.schema().clone()).map_err(|error| {
                        unavailable(format!(
                            "invalid namespace schema declaration: {}",
                            error.message
                        ))
                    })?;
                    match mode.with_namespace_base(&declarations, &answer.namespace) {
                        Ok(merged) => merged,
                        Err(error) => {
                            return Ok(Stage::Answer(refusal(
                                answer,
                                ResidentSpaceRecordsError::SpaceSchema(error),
                                source.as_deref(),
                            )))
                        }
                    }
                }
                None => mode,
            }
        } else {
            mode
        };
        let origin = SpaceSchemaOrigin {
            identity: ctx.identity(),
            namespace: ctx.namespace(),
            request_id: self.request_id,
            request_digest: self.digest,
            at_unix_nanos: now_unix_nanos()?,
        };
        let request = match SpaceSchemaRequest::new(origin, mode, expected_revision) {
            Ok(request) => request,
            Err(error @ SpaceSchemaInvalid::EmptyMerge) => {
                return Err(OpError::InvalidRequest(error.to_string()).into());
            }
            Err(error) => {
                return Ok(Stage::Answer(Ok(
                    answer.rejected(vec![invalid_proposal(error)], source.as_deref())
                )));
            }
        };
        let limits = self
            .budget
            .map_or(SchemaSnapshotLimits::EMBEDDED, |(limits, _)| {
                limits.snapshot()
            });
        let sealed = match operation.prepare_schema(ctx.placement(), &request, limits) {
            Ok(SpaceSchemaPreparation::Ready(sealed)) => sealed,
            Ok(SpaceSchemaPreparation::ExactRepeat(receipt)) => {
                return Ok(Stage::Answer(Ok(answer.accepted(receipt.version()))));
            }
            Err(error) => return Ok(Stage::Answer(refusal(answer, error, source.as_deref()))),
        };
        let activation = sealed.activation();
        let revision = activation.revision();
        let rebuild = activation.rebuild();
        let generation = rebuild.map(|state| state.target());
        let scan_pending =
            rebuild.is_some_and(|state| matches!(state.scan(), SchemaScan::Scanning { .. }));
        let payload = sealed.into_record();
        let record = payload.wal_record();
        if let Some((limits, deadline)) = self.budget {
            if let Err(error) = limits.check_wal_payload(record.payload.len()) {
                return Ok(Stage::Answer(Ok(answer.rejected(
                    vec![issue(
                        ValidationErrorCode::SchemaBudgetExceeded,
                        error.to_string(),
                    )],
                    source.as_deref(),
                ))));
            }
            check_schema_deadline(deadline)?;
        }
        if dry_run {
            return Ok(Stage::Answer(Ok(answer.accepted(revision))));
        }
        if scan_pending {
            // A synced activation with a scan must remain discoverable after replay.
            ctx.mark_derivation()?;
        }
        Ok(Stage::Append {
            record,
            pending: PendingSchema {
                payload,
                limits,
                generation,
                answer,
                _reservation: self.reservation,
            },
        })
    }
}

impl PendingSchema {
    /// A synced activation must apply or leave the space faulted for replay.
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<ResponseBody, OpError>) {
        let request_id = self.payload.request_id();
        let lsn = match outcome {
            Ok(lsn) => lsn,
            Err(error) => return unresolved("space schema", request_id, error),
        };
        let revision = match ctx.records().commit_schema(
            ctx.placement(),
            lsn,
            &self.payload,
            self.limits,
        ) {
            Ok(SpaceSchemaOutcome::Applied { version }) => {
                if let Some(generation) = self.generation {
                    tracing::info!(
                        wal_lsn = lsn.raw(),
                        schema_revision = version,
                        schema_generation_id = %blake3::Hash::from_bytes(*generation.as_bytes()).to_hex(),
                        "space schema activated"
                    );
                }
                version
            }
            Ok(SpaceSchemaOutcome::ExactRepeat { version }) => version,
            Err(error) => {
                tracing::error!(wal_lsn = lsn.raw(), error = %error, "synced space schema needs replay reconciliation");
                return apply_failed(request_id, lsn);
            }
        };
        (
            Effect::Applied {
                lsn,
                lexical: Vec::new(),
            },
            Ok(self.answer.accepted(revision)),
        )
    }
}

fn refusal(
    answer: Answered,
    error: ResidentSpaceRecordsError,
    source: Option<&str>,
) -> Result<ResponseBody, OpError> {
    let ResidentSpaceRecordsError::SpaceSchema(schema) = error else {
        return Err(use_refusal(error));
    };
    match schema {
        SpaceSchemaError::Refused(SpaceSchemaRefusal::NotDeclared(_))
            if matches!(answer.kind, AnswerKind::Drop { .. }) =>
        {
            Ok(answer.respond(None, Vec::new()))
        }
        SpaceSchemaError::Refused(error @ SpaceSchemaRefusal::VersionMismatch { .. })
        | SpaceSchemaError::Refused(error @ SpaceSchemaRefusal::VocabularyInUse { .. })
        | SpaceSchemaError::Refused(error @ SpaceSchemaRefusal::AdoptionViolated { .. }) => {
            Err(OpError::Conflict(error.to_string()))
        }
        SpaceSchemaError::Refused(SpaceSchemaRefusal::DeclarationConflict { kind, name }) => {
            Err(OpError::SchemaConflict {
                kind,
                name,
                namespace: answer.namespace,
                conflict: "the declaration differs from the active schema".into(),
            })
        }
        SpaceSchemaError::Effective(ActiveSchemaError::Validation(errors)) => {
            Ok(answer.rejected(errors, source))
        }
        error @ (SpaceSchemaError::Refused(SpaceSchemaRefusal::TooMany { .. })
        | SpaceSchemaError::Effective(
            ActiveSchemaError::BudgetExceeded { .. } | ActiveSchemaError::ChargeOverflow,
        )
        | SpaceSchemaError::Activation(SchemaActivationRecordError::OverlayLimit {
            ..
        })) => Ok(answer.rejected(
            vec![issue(
                ValidationErrorCode::SchemaBudgetExceeded,
                error.to_string(),
            )],
            source,
        )),
        error @ SpaceSchemaError::Effective(
            ActiveSchemaError::EpochExhausted | ActiveSchemaError::RevisionExhausted,
        ) => Err(OpError::Conflict(error.to_string())),
        SpaceSchemaError::Invalid(invalid) => {
            Ok(answer.rejected(vec![invalid_proposal(invalid)], source))
        }
        SpaceSchemaError::Corruption(SpaceSchemaCorruption::ConflictingRepeat) => {
            Err(schema_repeat_conflict())
        }
        other => Err(unavailable(other)),
    }
}

fn schema_repeat_conflict() -> OpError {
    OpError::Conflict("schema request_id was used with different inputs".into())
}

impl Change {
    fn answer(&self) -> AnswerKind {
        match self {
            Self::Document { kind, .. } => kind.answer(),
            Self::Drop {
                target_kind,
                qualified,
            } => AnswerKind::Drop {
                target_kind: *target_kind,
                target_name: qualified.local_name().to_owned(),
            },
        }
    }

    fn mode(&self) -> SpaceSchemaModeKind {
        match self {
            Self::Document {
                kind: DocumentRequest::Upload { .. } | DocumentRequest::Validate,
                ..
            } => SpaceSchemaModeKind::Merge,
            Self::Document {
                kind: DocumentRequest::Replace,
                ..
            } => SpaceSchemaModeKind::Replace,
            Self::Drop { .. } => SpaceSchemaModeKind::Drop,
        }
    }

    /// A dry run has the same request digest as the upload it previews.
    fn digest(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new_derive_key(DIGEST_CONTEXT);
        match self {
            Self::Document { schema, kind } => {
                let tag = match kind {
                    DocumentRequest::Upload { .. } => 1,
                    DocumentRequest::Replace => 2,
                    DocumentRequest::Validate => 4,
                };
                hasher.update(&[tag]);
                let source = schema.source.as_deref().expect("parsed schema has source");
                hash_bytes(&mut hasher, source.as_bytes());
            }
            Self::Drop {
                target_kind,
                qualified,
            } => {
                hasher.update(&[3, *target_kind]);
                hash_bytes(&mut hasher, qualified.as_str().as_bytes());
            }
        }
        *hasher.finalize().as_bytes()
    }
}

fn hash_bytes(hasher: &mut blake3::Hasher, bytes: &[u8]) {
    hasher.update(&(bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

fn parse_document(
    namespace: &str,
    document: &str,
    request: DocumentRequest,
    limits: SchemaParseLimits,
) -> Result<Result<Schema, ResponseBody>, OpError> {
    if document.is_empty() {
        return Err(OpError::InvalidRequest(
            "schema_document must be non-empty".into(),
        ));
    }
    check_byte_len("schema_document", document.len(), SCHEMA_DOCUMENT_MAX_BYTES)?;
    let schema = match parse_schema_with_limits(document, limits) {
        Ok(schema) => schema,
        Err(error) => {
            return Ok(Err(Answered {
                namespace: String::new(),
                kind: request.answer(),
            }
            .respond(None, vec![schema_wire::parse_error(&error)])));
        }
    };
    if let Err(errors) = validate_namespace(&schema) {
        return Ok(Err(Answered {
            namespace: schema.namespace,
            kind: request.answer(),
        }
        .rejected(errors, Some(document))));
    }
    if schema.namespace != namespace {
        return Err(OpError::Unauthorized(format!(
            "caller in namespace {namespace:?} cannot declare schema for namespace {:?}",
            schema.namespace
        )));
    }
    Ok(Ok(schema))
}

fn typed_proposal(schema: Schema) -> Result<SpaceSchemaDecls, ValidationError> {
    let mut proposal = SpaceSchemaDecls::default();
    for item in schema.items {
        let (kind, name) = match &item {
            SchemaItem::EntityType(def) => ("entity_type", def.name.as_str()),
            SchemaItem::DetectionLabelGroup(def) => ("label_group", def.name.as_str()),
            SchemaItem::Predicate(def) => ("predicate", def.name.as_str()),
            SchemaItem::RelationType(def) => ("relation_type", def.name.as_str()),
            SchemaItem::Extractor(def) => ("extractor", def.name.as_str()),
            SchemaItem::Kind(def) => ("kind", def.name.as_str()),
        };
        let key = QualifiedName::new(&format!("{}:{name}", schema.namespace))
            .map_err(invalid_proposal)?;
        let result = proposal.insert(key, item);
        if let Err(error) = result {
            let issue = match error {
                SpaceSchemaInvalid::Duplicate(qualified) => {
                    let name = qualified
                        .split_once(':')
                        .map_or(qualified.as_str(), |(_, local)| local);
                    let code = if kind == "label_group" {
                        ValidationErrorCode::SchemaNameConflict
                    } else {
                        ValidationErrorCode::DuplicateDefinition
                    };
                    issue(code, format!("duplicate {kind} {name:?}"))
                }
                error => invalid_proposal(error),
            };
            return Err(issue);
        }
    }
    proposal.validate_bounds().map_err(invalid_proposal)?;
    Ok(proposal)
}

fn invalid_proposal(error: SpaceSchemaInvalid) -> ValidationError {
    let code = match &error {
        SpaceSchemaInvalid::TooMany { .. } => ValidationErrorCode::SchemaBudgetExceeded,
        SpaceSchemaInvalid::SystemNamespace | SpaceSchemaInvalid::ReservedNamespace(_) => {
            ValidationErrorCode::SchemaNameConflict
        }
        _ => ValidationErrorCode::NameInvalidIdentifier,
    };
    issue(code, error.to_string())
}

fn issue(code: ValidationErrorCode, message: String) -> ValidationError {
    ValidationError {
        code,
        message,
        source_span: None,
    }
}

/// A drop may remove only the declaration kind named on the wire.
fn check_drop_target(
    prior: Option<&SpaceSchemaDecls>,
    target_kind: u8,
    target: &QualifiedName,
) -> Result<bool, OpError> {
    let Some(prior) = prior else {
        return Ok(false);
    };
    let predicate = prior.predicate(target.as_str()).is_some();
    let relation = prior.relation_types().any(|decl| decl.name() == target);
    let (declared, other_kind) = if target_kind == schema_drop_target::PREDICATE {
        (predicate, relation)
    } else {
        (relation, predicate)
    };
    if declared
        && (other_kind
            || prior.entity_types().any(|name| name == target)
            || prior.label_groups().any(|(name, _)| name == target))
    {
        return Err(OpError::Conflict(format!(
            "{target} names multiple schema declarations; use SCHEMA_REPLACE to remove one"
        )));
    }
    Ok(declared)
}

fn removed(prior: &SpaceSchemaDecls, next: &SpaceSchemaDecls) -> u32 {
    fn missing<'a>(
        prior: impl Iterator<Item = &'a QualifiedName>,
        next: impl Iterator<Item = &'a QualifiedName>,
    ) -> usize {
        let kept: BTreeSet<_> = next.collect();
        prior.filter(|name| !kept.contains(name)).count()
    }

    let count = missing(prior.entity_types(), next.entity_types())
        + missing(
            prior.label_groups().map(|(name, _)| name),
            next.label_groups().map(|(name, _)| name),
        )
        + missing(
            prior.predicates().map(|decl| decl.name()),
            next.predicates().map(|decl| decl.name()),
        )
        + missing(
            prior.relation_types().map(|decl| decl.name()),
            next.relation_types().map(|decl| decl.name()),
        );
    u32::try_from(count).expect("schema declaration bounds fit u32")
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_protocol::schema::parse_schema;

    const ROLES: &str = r#"
namespace acme
define entity_type Person {}
define entity_type Team {
    gliner_label: "team"
}
define label_group team_referents {
    kind: Entity
    labels: [team: "team" -> Team]
}
define predicate role {
    kind: Attribute
    subject: Entity<Team>
    object: Value<text>
    volatile: true
}
define relation_type member_of {
    from: acme:Person
    to: Team
    cardinality: many-to-one
}
"#;

    #[test]
    fn a_document_preserves_typed_space_declarations() {
        let schema = parse_schema(ROLES).expect("document parses");
        let proposal = typed_proposal(schema.clone()).unwrap();
        let overlay = proposal.to_schema("acme").unwrap();
        assert_eq!(overlay.items, schema.items);
    }

    #[test]
    fn a_duplicate_declaration_is_refused() {
        let document = r#"
namespace acme
define entity_type Team {}
define entity_type Team {}
"#;
        let proposal = typed_proposal(parse_schema(document).unwrap());
        assert!(matches!(
            proposal,
            Err(ValidationError {
                code: ValidationErrorCode::DuplicateDefinition,
                ..
            })
        ));
    }

    #[test]
    fn a_repeat_digest_binds_operation_and_content() {
        let upload = Change::Document {
            schema: parse_schema(ROLES).unwrap(),
            kind: DocumentRequest::Upload { dry_run: false },
        };
        let dry = Change::Document {
            schema: parse_schema(ROLES).unwrap(),
            kind: DocumentRequest::Upload { dry_run: true },
        };
        let replace = Change::Document {
            schema: parse_schema(ROLES).unwrap(),
            kind: DocumentRequest::Replace,
        };
        assert_eq!(upload.digest(), dry.digest());
        assert_ne!(upload.digest(), replace.digest());
    }
}

//! SCHEMA_UPLOAD, SCHEMA_REPLACE and SCHEMA_DROP at `scope = space` as writes
//! of the caller's exact generation.
//!
//! An upload merges its declarations into the space's schema, a replace makes
//! them the whole schema, and a drop removes one declared predicate or
//! relation type. Each change creates the space's next schema version and is
//! one `SpaceSchema` WAL record, durable before the answer. The record carries
//! the validated declarations;
//! replay applies them and never re-reads schema text.
//!
//! A document is parsed and its namespace bound to the caller's before the
//! space's lane is entered. On the lane it is validated against the system
//! schema and, for an upload, the space's active declarations, so a document
//! may reference what the space already declares. Before the first upload,
//! relation endpoints may reference namespace entity types. The upload owns
//! those referenced types in its generation. A space schema holds entity
//! type names, each predicate's cardinality, volatility and statement kind,
//! and each relation type's endpoints. A document declaring an extractor, a
//! user kind, entity attributes, relation properties, a hierarchy, a
//! retention or a subject constraint is refused, because the space would not
//! enforce it. Object types are validated and not stored.
//!
//! A repeat of a recorded request id with the same content answers the version
//! the first request created and appends nothing; with other content it is a
//! conflict. A dry-run upload, and a SCHEMA_VALIDATE at `scope = space`,
//! answer the version the upload would create and append nothing.
//!
//! A caller with an exact space declares schema only at `scope = space`; a
//! schema change or validation it sends at `scope = namespace` is refused.

use std::collections::BTreeSet;
use std::sync::Arc;

use brain_core::{RequestId, StatementKind};
use brain_metadata::schema::store::{declared_context, effective_schema};
use brain_metadata::space_schema::{
    read_space_schema, read_space_schema_receipt, PredicateCardinality, PredicateDecl,
    QualifiedName, RelationTypeDecl, SpaceSchemaCorruption, SpaceSchemaDecls, SpaceSchemaError,
    SpaceSchemaMode, SpaceSchemaModeKind, SpaceSchemaOrigin, SpaceSchemaOutcome,
    SpaceSchemaRefusal, SpaceSchemaRequest,
};
use brain_metadata::system_schema::SYSTEM_SCHEMA_NAMESPACE;
use brain_metadata::DeclScope;
use brain_ops::dispatch::blocking_storage;
use brain_ops::handlers::limits::{check_byte_len, SCHEMA_DOCUMENT_MAX_BYTES};
use brain_ops::handlers::schema_wire;
use brain_ops::writer::WalSinkError;
use brain_ops::{OpError, RequestCaller};
use brain_planner::executor::ResidentSpaceRecordsError;
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::schema::ops::schema_drop_target;
use brain_protocol::schema::{
    parse_schema_with_limits, validate_located_with, validate_namespace, DeclaredContext, Schema,
    SchemaItem, SchemaParseLimits, StatementKindAst, SubjectTypeDecl,
};
use brain_protocol::{
    SchemaDropResponse, SchemaReplaceResponse, SchemaScope, SchemaUploadResponse,
    SchemaValidateResponse, SchemaValidationErrorWire,
};
use brain_storage::wal::Lsn;

use super::errors::{unavailable, use_refusal};
use super::registry::JobClass;
use super::writes::{apply_failed, unresolved, Effect, LaneCtx, Stage, StageError};
use super::{now_unix_nanos, require_scope, SchemaPreparation, SpaceOperations};

/// The domain separation of a schema request's digest.
const DIGEST_CONTEXT: &str = "brain-db space schema request";

/// The entity type name a relation endpoint uses to admit any type.
const ANY_ENTITY_TYPE: &str = "Any";

/// The scope a schema change or validation names.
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
    /// Serve a schema change at `scope = space` in the caller's exact
    /// generation. The WAL record is durable before the answer, and a failed
    /// apply faults the space until replay reconciles it. The caller is the
    /// effective identity, the `act_as` target when the request names one.
    pub async fn write_schema(
        self: Arc<Self>,
        caller: RequestCaller,
        request: RequestBody,
    ) -> Result<ResponseBody, OpError> {
        brain_ops::dispatch::authorize_native_request(&caller, &request)?;
        require_scope(&caller)?;
        let preparing = caller.clone();
        let prepare = move |limits| SchemaWrite::prepare(&preparing, request, limits);
        let (prepared, reservation, deadline) = if let Some(admission) = &self.schema_admission {
            let deadline = self.wait_until(None);
            let (prepared, reservation) = admission
                .prepare(deadline, move |limits, _, _| prepare(limits.parser()))
                .await?;
            (prepared, Some(reservation), Some(deadline))
        } else {
            let prepared = blocking_storage(move || prepare(SchemaParseLimits::default())).await?;
            (prepared, None, None)
        };
        let write = match prepared {
            PreparedSchema::Answer(answer) => return Ok(answer),
            PreparedSchema::Write(write) => write.with_reservation(reservation),
        };
        let key = self.slot_key(&caller).await?;
        self.submit(key, write, JobClass::Foreground, deadline)
            .await
    }
}

/// A schema change as its wire request names it, before validation.
enum Change {
    Upload {
        document: String,
        schema: Schema,
        dry_run: bool,
    },
    Replace {
        document: String,
        schema: Schema,
    },
    Validate {
        document: String,
        schema: Schema,
    },
    Drop {
        target_kind: u8,
        target_name: String,
        qualified: QualifiedName,
    },
}

/// A space schema change by its effective caller, parsed and bound to the
/// caller's namespace.
pub struct SchemaWrite {
    namespace: String,
    request_id: RequestId,
    digest: [u8; 32],
    change: Change,
    reservation: Option<SchemaPreparation>,
}

/// A schema request answered before the space's lane, or the write it becomes.
pub enum PreparedSchema {
    Answer(ResponseBody),
    Write(SchemaWrite),
}

/// A schema change staged on its space's lane, waiting for its WAL append.
pub struct PendingSchema {
    request: SpaceSchemaRequest,
    answer: Answered,
    _reservation: Option<SchemaPreparation>,
}

/// How a staged change answers once it holds a version.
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
    fn version(self, version: u32) -> ResponseBody {
        let namespace = self.namespace;
        match self.kind {
            AnswerKind::Upload => ResponseBody::SchemaUpload(SchemaUploadResponse {
                namespace,
                schema_version: version,
                validation_errors: Vec::new(),
            }),
            AnswerKind::Validate => ResponseBody::SchemaValidate(SchemaValidateResponse {
                namespace,
                would_be_version: version,
                validation_errors: Vec::new(),
            }),
            AnswerKind::Replace { dropped_count } => {
                ResponseBody::SchemaReplace(SchemaReplaceResponse {
                    namespace,
                    schema_version: version,
                    dropped_count,
                    validation_errors: Vec::new(),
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
                dropped: true,
                live_rows: 0,
                validation_errors: Vec::new(),
            }),
        }
    }
}

/// The request a schema document arrived in.
#[derive(Clone, Copy)]
enum DocumentRequest {
    Upload,
    Replace,
    Validate,
}

/// An upload, replace or validate whose document did not validate: version 0
/// with the reasons, never a WAL record.
fn rejected(
    namespace: String,
    request: DocumentRequest,
    validation_errors: Vec<SchemaValidationErrorWire>,
) -> ResponseBody {
    match request {
        DocumentRequest::Replace => ResponseBody::SchemaReplace(SchemaReplaceResponse {
            namespace,
            schema_version: 0,
            dropped_count: 0,
            validation_errors,
        }),
        DocumentRequest::Upload => ResponseBody::SchemaUpload(SchemaUploadResponse {
            namespace,
            schema_version: 0,
            validation_errors,
        }),
        DocumentRequest::Validate => ResponseBody::SchemaValidate(SchemaValidateResponse {
            namespace,
            would_be_version: 0,
            validation_errors,
        }),
    }
}

impl SchemaWrite {
    fn with_reservation(mut self, reservation: Option<SchemaPreparation>) -> Self {
        self.reservation = reservation;
        self
    }

    /// Parse `request` and bind it to the caller's namespace. A request at
    /// `scope = namespace` is refused. A document that does not parse, or
    /// whose namespace declaration is malformed, is answered with its
    /// validation errors. A document or drop target naming another namespace
    /// is unauthorized.
    pub fn prepare(
        caller: &RequestCaller,
        request: RequestBody,
        limits: SchemaParseLimits,
    ) -> Result<PreparedSchema, OpError> {
        if request_scope(&request) != Some(SchemaScope::Space) {
            return Err(OpError::InvalidRequest(
                "a caller with a space declares schema at scope=space; scope=namespace is refused"
                    .into(),
            ));
        }
        let namespace = caller.namespace.clone();
        let (request_id, change) = match request {
            RequestBody::SchemaUpload(request) => {
                let schema = match parse_document(
                    &namespace,
                    &request.schema_document,
                    DocumentRequest::Upload,
                    limits,
                )? {
                    Ok(schema) => schema,
                    Err(answer) => return Ok(PreparedSchema::Answer(answer)),
                };
                (
                    caller.operation_key()?,
                    Change::Upload {
                        document: request.schema_document,
                        schema,
                        dry_run: request.dry_run,
                    },
                )
            }
            RequestBody::SchemaReplace(request) => {
                if !request.force_drop_existing {
                    return Err(OpError::InvalidRequest(
                        "SCHEMA_REPLACE requires force_drop_existing=true".into(),
                    ));
                }
                let schema = match parse_document(
                    &namespace,
                    &request.schema_document,
                    DocumentRequest::Replace,
                    limits,
                )? {
                    Ok(schema) => schema,
                    Err(answer) => return Ok(PreparedSchema::Answer(answer)),
                };
                (
                    caller.operation_key()?,
                    Change::Replace {
                        document: request.schema_document,
                        schema,
                    },
                )
            }
            RequestBody::SchemaValidate(request) => {
                let schema = match parse_document(
                    &namespace,
                    &request.schema_document,
                    DocumentRequest::Validate,
                    limits,
                )? {
                    Ok(schema) => schema,
                    Err(answer) => return Ok(PreparedSchema::Answer(answer)),
                };
                (
                    RequestId::new().into(),
                    Change::Validate {
                        document: request.schema_document,
                        schema,
                    },
                )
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
                        )))
                    }
                    None => request.target_name.as_str(),
                };
                let qualified = QualifiedName::new(&format!("{namespace}:{local}"))
                    .map_err(|error| OpError::InvalidRequest(error.to_string()))?;
                (
                    caller.operation_key()?,
                    Change::Drop {
                        target_kind: request.target_kind,
                        target_name: local.to_owned(),
                        qualified,
                    },
                )
            }
            _ => {
                return Err(OpError::Internal(
                    "a space schema write was prepared from another request".into(),
                ))
            }
        };
        let digest = change.digest();
        Ok(PreparedSchema::Write(Self {
            namespace,
            request_id: RequestId::from(request_id),
            digest,
            change,
            reservation: None,
        }))
    }

    /// Answer a recorded request or a dry run, or validate the change against
    /// the space's active schema and yield its schema record.
    pub fn stage(self, ctx: &mut LaneCtx<'_>) -> Stage<ResponseBody, PendingSchema> {
        self.try_stage(ctx).into()
    }

    fn try_stage(
        self,
        ctx: &LaneCtx<'_>,
    ) -> Result<Stage<ResponseBody, PendingSchema>, StageError> {
        let operation = ctx.records();
        let snapshot = operation.with_scoped_snapshot(unavailable, |txn, scope| {
            if matches!(self.change, Change::Upload { .. }) {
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
            let active = read_space_schema(txn, scope).map_err(unavailable)?;
            let system = declared_context(txn, DeclScope::base(SYSTEM_SCHEMA_NAMESPACE))
                .map_err(unavailable)?;
            Ok(Ok((active, system)))
        })?;
        let (active, system) = match snapshot {
            Ok(snapshot) => snapshot,
            Err(receipt) => {
                let answer = if receipt.request_digest() == self.digest
                    && receipt.mode() == SpaceSchemaModeKind::Merge
                {
                    Ok(Answered {
                        namespace: self.namespace,
                        kind: AnswerKind::Upload,
                    }
                    .version(receipt.version()))
                } else {
                    Err(schema_repeat_conflict())
                };
                return Ok(Stage::Answer(answer));
            }
        };
        let prior = active.as_ref().map(|active| active.decls());
        let expected_version = active
            .as_ref()
            .map_or(1, |active| active.version().saturating_add(1));
        let namespace = self.namespace;
        let (mode, kind, dry_run) = match self.change {
            Change::Upload {
                document,
                schema,
                dry_run,
            } => {
                let decls = match merge_declarations(ctx, &document, &schema, &system, prior)? {
                    Ok(decls) => decls,
                    Err(errors) => {
                        return Ok(Stage::Answer(Ok(rejected(
                            namespace,
                            DocumentRequest::Upload,
                            errors,
                        ))));
                    }
                };
                (SpaceSchemaMode::Merge(decls), AnswerKind::Upload, dry_run)
            }
            Change::Validate { document, schema } => {
                let decls = match merge_declarations(ctx, &document, &schema, &system, prior)? {
                    Ok(decls) => decls,
                    Err(errors) => {
                        return Ok(Stage::Answer(Ok(rejected(
                            namespace,
                            DocumentRequest::Validate,
                            errors,
                        ))));
                    }
                };
                (SpaceSchemaMode::Merge(decls), AnswerKind::Validate, true)
            }
            Change::Replace { document, schema } => {
                let decls = match declarations(&document, &schema, &system, None)? {
                    Ok(decls) => decls,
                    Err(errors) => {
                        return Ok(Stage::Answer(Ok(rejected(
                            namespace,
                            DocumentRequest::Replace,
                            errors,
                        ))));
                    }
                };
                let dropped_count = prior.map_or(0, |prior| removed(prior, &decls));
                (
                    SpaceSchemaMode::Replace(decls),
                    AnswerKind::Replace { dropped_count },
                    false,
                )
            }
            Change::Drop {
                target_kind,
                target_name,
                qualified,
            } => (
                SpaceSchemaMode::Drop {
                    qualified_names: vec![qualified],
                },
                AnswerKind::Drop {
                    target_kind,
                    target_name,
                },
                false,
            ),
        };
        let origin = SpaceSchemaOrigin {
            identity: ctx.identity(),
            namespace: ctx.namespace(),
            request_id: self.request_id,
            request_digest: self.digest,
            at_unix_nanos: now_unix_nanos()?,
        };
        let request = SpaceSchemaRequest::new(origin, mode, expected_version)
            .map_err(|error| OpError::InvalidRequest(error.to_string()))?;
        let answer = Answered { namespace, kind };
        let outcome = match operation.check_schema(&request) {
            Ok(outcome) => outcome,
            Err(error) => return Ok(Stage::Answer(refusal(answer, error))),
        };
        let version = match outcome {
            SpaceSchemaOutcome::ExactRepeat { version } => {
                return Ok(Stage::Answer(Ok(answer.version(version))));
            }
            SpaceSchemaOutcome::Applied { version } => version,
        };
        if dry_run {
            return Ok(Stage::Answer(Ok(answer.version(version))));
        }
        let record = request.to_record().map_err(|error| {
            OpError::InvalidRequest(format!("schema change does not fit one record: {error}"))
        })?;
        Ok(Stage::Append {
            record: record.wal_record(),
            pending: PendingSchema {
                request,
                answer,
                _reservation: self.reservation,
            },
        })
    }
}

impl PendingSchema {
    /// Apply the change at its synced LSN. An unresolved append or a failed
    /// apply faults the space; a storage fault is answered as the shard's.
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<ResponseBody, OpError>) {
        let request_id = self.request.origin().request_id;
        let lsn = match outcome {
            Ok(lsn) => lsn,
            Err(error) => return unresolved("space schema", request_id, error),
        };
        match ctx
            .records()
            .commit_schema(ctx.placement(), lsn, &self.request)
        {
            Ok(
                SpaceSchemaOutcome::Applied { version }
                | SpaceSchemaOutcome::ExactRepeat { version },
            ) => (
                Effect::Applied {
                    lsn,
                    lexical: Vec::new(),
                },
                Ok(self.answer.version(version)),
            ),
            Err(error) => {
                tracing::error!(wal_lsn = lsn.raw(), error = %error, "synced space schema needs replay reconciliation");
                apply_failed(request_id, lsn)
            }
        }
    }
}

/// How the space's refusal of a schema change answers its caller. A drop of
/// a name the space does not declare drops nothing.
fn refusal(answer: Answered, error: ResidentSpaceRecordsError) -> Result<ResponseBody, OpError> {
    let ResidentSpaceRecordsError::SpaceSchema(schema) = error else {
        return Err(use_refusal(error));
    };
    match schema {
        SpaceSchemaError::Refused(SpaceSchemaRefusal::NotDeclared(_)) => match answer.kind {
            AnswerKind::Drop {
                target_kind,
                target_name,
            } => Ok(ResponseBody::SchemaDrop(SchemaDropResponse {
                namespace: answer.namespace,
                schema_version: 0,
                target_kind,
                target_name,
                dropped: false,
                live_rows: 0,
                validation_errors: Vec::new(),
            })),
            AnswerKind::Upload | AnswerKind::Validate | AnswerKind::Replace { .. } => Err(
                OpError::Internal("a schema merge or replace was refused as undeclared".into()),
            ),
        },
        SpaceSchemaError::Refused(SpaceSchemaRefusal::VersionMismatch { expected, next }) => {
            Err(OpError::Conflict(format!(
                "schema change expects version {expected}; the space's next version is {next}"
            )))
        }
        SpaceSchemaError::Refused(SpaceSchemaRefusal::DeclarationConflict { kind, name }) => {
            Err(OpError::SchemaConflict {
                kind,
                name,
                namespace: answer.namespace,
                conflict: "the declaration differs from the active schema".into(),
            })
        }
        SpaceSchemaError::Refused(refused @ SpaceSchemaRefusal::VocabularyInUse { .. }) => {
            Err(OpError::Conflict(refused.to_string()))
        }
        SpaceSchemaError::Refused(refused) => Err(OpError::InvalidRequest(refused.to_string())),
        SpaceSchemaError::Invalid(invalid) => Err(OpError::InvalidRequest(invalid.to_string())),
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
    /// What a repeat of the request id must match: the operation and its
    /// document or target. A dry run is never recorded, so it is not part of
    /// the digest.
    fn digest(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new_derive_key(DIGEST_CONTEXT);
        match self {
            Self::Upload { document, .. } => {
                hasher.update(&[1]);
                hash_bytes(&mut hasher, document.as_bytes());
            }
            Self::Validate { document, .. } => {
                hasher.update(&[4]);
                hash_bytes(&mut hasher, document.as_bytes());
            }
            Self::Replace { document, .. } => {
                hasher.update(&[2]);
                hash_bytes(&mut hasher, document.as_bytes());
            }
            Self::Drop {
                target_kind,
                qualified,
                ..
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

/// Parse `document` and check its namespace declaration. An empty document
/// is refused. A document that does not parse or names a malformed namespace
/// is answered with its errors; one naming another namespace than the
/// caller's is unauthorized.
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
            return Ok(Err(rejected(
                String::new(),
                request,
                vec![schema_wire::parse_error(&error)],
            )))
        }
    };
    if let Err(errors) = validate_namespace(&schema) {
        return Ok(Err(rejected(
            schema.namespace.clone(),
            request,
            schema_wire::validation_errors(errors.iter()),
        )));
    }
    if schema.namespace != namespace {
        return Err(OpError::Unauthorized(format!(
            "caller in namespace {namespace:?} cannot declare schema for namespace {:?}",
            schema.namespace
        )));
    }
    Ok(Ok(schema))
}

/// Resolves merge references against the space schema or, before the
/// first upload, the namespace schema. The resulting declaration set owns
/// any inherited endpoints so the WAL carries everything replay will need.
fn merge_declarations(
    ctx: &LaneCtx<'_>,
    document: &str,
    schema: &Schema,
    system: &DeclaredContext,
    prior: Option<&SpaceSchemaDecls>,
) -> Result<Result<SpaceSchemaDecls, Vec<SchemaValidationErrorWire>>, OpError> {
    if prior.is_some() {
        return declarations(document, schema, system, prior);
    }
    let store = ctx.stores().get(ctx.namespace()).map_err(unavailable)?;
    let txn = store.read_txn().map_err(unavailable)?;
    let scope = DeclScope::base(&schema.namespace);
    let Some(base) = effective_schema(&txn, scope).map_err(unavailable)? else {
        return declarations(document, schema, system, None);
    };
    let declared_here: BTreeSet<_> = schema
        .items
        .iter()
        .filter_map(|item| match item {
            SchemaItem::EntityType(entity) => Some(entity.name.as_str()),
            _ => None,
        })
        .collect();
    let endpoints: BTreeSet<_> = schema
        .items
        .iter()
        .flat_map(|item| match item {
            SchemaItem::RelationType(relation) => {
                Some([relation.from_type.as_str(), relation.to_type.as_str()])
            }
            _ => None,
        })
        .flatten()
        .filter(|endpoint| *endpoint != ANY_ENTITY_TYPE)
        .collect();
    let inherited = Schema {
        namespace: schema.namespace.clone(),
        items: base.schema().items.iter().filter(|item| {
            matches!(item, SchemaItem::EntityType(entity)
                if endpoints.contains(entity.name.as_str()) && !declared_here.contains(entity.name.as_str()))
        }).cloned().collect(),
        source: None,
    };
    let inherited = space_declarations(&inherited, None)?;
    let mut declared = declared_context(&txn, scope).map_err(unavailable)?;
    declared
        .entity_types
        .extend(system.entity_types.iter().cloned());
    declared
        .relation_types
        .extend(system.relation_types.iter().cloned());
    declarations(document, schema, &declared, Some(&inherited))
        .map(|result| result.map(|decls| inherited.merged(&decls)))
}

/// The declarations `schema` makes, validated against the system schema and,
/// when it merges, the space's `prior` declarations. A document the validator
/// refuses yields its validation errors.
fn declarations(
    document: &str,
    schema: &Schema,
    system: &DeclaredContext,
    prior: Option<&SpaceSchemaDecls>,
) -> Result<Result<SpaceSchemaDecls, Vec<SchemaValidationErrorWire>>, OpError> {
    let mut declared = system.clone();
    if let Some(prior) = prior {
        declared.entity_types.extend(
            prior
                .entity_types()
                .map(|name| name.local_name().to_owned()),
        );
        declared.relation_types.extend(
            prior
                .relation_types()
                .map(|decl| decl.name().local_name().to_owned()),
        );
    }
    if let Err(errors) = validate_located_with(document, schema, &declared) {
        return Ok(Err(schema_wire::validation_errors(errors.iter())));
    }
    space_declarations(schema, prior).map(Ok)
}

/// `schema`'s declarations as a space schema holds them. An endpoint naming
/// an entity type the document or `prior` declares is the space's; any other
/// named endpoint is a system type.
fn space_declarations(
    schema: &Schema,
    prior: Option<&SpaceSchemaDecls>,
) -> Result<SpaceSchemaDecls, OpError> {
    let namespace = schema.namespace.as_str();
    let qualified = |name: &str| {
        QualifiedName::new(&format!("{namespace}:{name}"))
            .map_err(|error| OpError::InvalidRequest(error.to_string()))
    };
    let unheld =
        |what: String| OpError::InvalidRequest(format!("a space schema does not hold {what}"));
    let mut space_types: BTreeSet<String> = prior
        .into_iter()
        .flat_map(SpaceSchemaDecls::entity_types)
        .map(|name| name.as_str().to_owned())
        .collect();
    let mut entity_types = Vec::new();
    for item in &schema.items {
        if let SchemaItem::EntityType(entity) = item {
            if !entity.attributes.is_empty() {
                return Err(unheld(format!(
                    "attributes of entity type {:?}",
                    entity.name
                )));
            }
            let name = qualified(&entity.name)?;
            space_types.insert(name.as_str().to_owned());
            entity_types.push(name);
        }
    }
    let endpoint = |name: &str| -> Option<String> {
        if name == ANY_ENTITY_TYPE {
            return None;
        }
        let space = format!("{namespace}:{name}");
        Some(if space_types.contains(&space) {
            space
        } else {
            format!("{SYSTEM_SCHEMA_NAMESPACE}:{name}")
        })
    };
    let mut predicates = Vec::new();
    let mut relation_types = Vec::new();
    for item in &schema.items {
        match item {
            SchemaItem::EntityType(_) => {}
            SchemaItem::Predicate(predicate) => {
                if predicate.retention.is_some() {
                    return Err(unheld(format!(
                        "a retention for predicate {:?}",
                        predicate.name
                    )));
                }
                if let Some(SubjectTypeDecl::Entity { .. }) = predicate.subject {
                    return Err(unheld(format!(
                        "a subject constraint for predicate {:?}",
                        predicate.name
                    )));
                }
                let cardinality = if predicate.resolved_stateful() {
                    PredicateCardinality::Single
                } else {
                    PredicateCardinality::Multi
                };
                predicates.push(
                    PredicateDecl::new(
                        qualified(&predicate.name)?,
                        cardinality,
                        predicate.volatile,
                        statement_kind(predicate.kind),
                    )
                    .map_err(|error| OpError::InvalidRequest(error.to_string()))?,
                );
            }
            SchemaItem::RelationType(relation) => {
                if relation.hierarchy.is_some() {
                    return Err(unheld(format!(
                        "a hierarchy for relation type {:?}",
                        relation.name
                    )));
                }
                if !relation.properties.is_empty() {
                    return Err(unheld(format!(
                        "properties of relation type {:?}",
                        relation.name
                    )));
                }
                let from = endpoint(&relation.from_type);
                let to = endpoint(&relation.to_type);
                relation_types.push(
                    RelationTypeDecl::new(
                        qualified(&relation.name)?,
                        from.as_deref(),
                        to.as_deref(),
                    )
                    .map_err(|error| OpError::InvalidRequest(error.to_string()))?,
                );
            }
            SchemaItem::Extractor(extractor) => {
                return Err(unheld(format!("extractor {:?}", extractor.name)));
            }
            SchemaItem::Kind(kind) => {
                return Err(unheld(format!("statement kind {:?}", kind.name)));
            }
            SchemaItem::DetectionLabelGroup(group) => {
                return Err(unheld(format!("detection label group {:?}", group.name)));
            }
        }
    }
    SpaceSchemaDecls::new(entity_types, predicates, relation_types)
        .map_err(|error| OpError::InvalidRequest(error.to_string()))
}

/// The built-in kind a predicate constrains its claims to; `Any` admits every
/// kind.
fn statement_kind(kind: StatementKindAst) -> Option<StatementKind> {
    match kind {
        StatementKindAst::Fact => Some(StatementKind::Fact),
        StatementKindAst::Preference => Some(StatementKind::Preference),
        StatementKindAst::Event => Some(StatementKind::Event),
        StatementKindAst::Attribute => Some(StatementKind::Attribute),
        StatementKindAst::Relation => Some(StatementKind::Relation),
        StatementKindAst::Directive => Some(StatementKind::Directive),
        StatementKindAst::Any => None,
    }
}

/// How many of `prior`'s declarations `next` no longer makes.
fn removed(prior: &SpaceSchemaDecls, next: &SpaceSchemaDecls) -> u32 {
    let kept_entities: BTreeSet<&str> = next.entity_types().map(QualifiedName::as_str).collect();
    let entities = prior
        .entity_types()
        .filter(|name| !kept_entities.contains(name.as_str()))
        .count();
    let predicates = prior
        .predicates()
        .filter(|decl| next.predicate(decl.name().as_str()).is_none())
        .count();
    let kept_relations: BTreeSet<&str> = next
        .relation_types()
        .map(|decl| decl.name().as_str())
        .collect();
    let relations = prior
        .relation_types()
        .filter(|decl| !kept_relations.contains(decl.name().as_str()))
        .count();
    u32::try_from(entities + predicates + relations).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_protocol::schema::parse_schema;

    fn parsed(document: &str) -> Schema {
        parse_schema(document).expect("document parses")
    }

    const ROLES: &str = r#"
namespace acme
define entity_type Team {}
define predicate role {
    kind: Attribute
    object: Value<text>
    volatile: true
}
define predicate likes {
    kind: Preference
    object: Any
}
define relation_type member_of {
    from: Person
    to: Team
    cardinality: many-to-one
}
"#;

    #[test]
    fn a_document_projects_to_space_declarations() {
        let decls = space_declarations(&parsed(ROLES), None).unwrap();
        let role = decls.predicate("acme:role").unwrap();
        assert_eq!(role.cardinality(), PredicateCardinality::Single);
        assert!(role.volatile());
        assert_eq!(role.kind(), Some(StatementKind::Attribute));
        let likes = decls.predicate("acme:likes").unwrap();
        assert_eq!(likes.cardinality(), PredicateCardinality::Multi);
        assert!(!likes.volatile());
        let relation = decls.relation_types().next().unwrap();
        assert_eq!(relation.from(), Some("brain:Person"));
        assert_eq!(relation.to(), Some("acme:Team"));
    }

    #[test]
    fn a_declaration_the_space_would_not_enforce_is_refused() {
        let retained = parsed(
            r#"
namespace acme
define predicate role {
    kind: Attribute
    object: Value<text>
    retention: 30d
}
"#,
        );
        assert!(matches!(
            space_declarations(&retained, None),
            Err(OpError::InvalidRequest(reason)) if reason.contains("retention")
        ));
    }

    #[test]
    fn a_repeat_digest_binds_operation_and_content() {
        let upload = Change::Upload {
            document: ROLES.into(),
            schema: parsed(ROLES),
            dry_run: false,
        };
        let dry = Change::Upload {
            document: ROLES.into(),
            schema: parsed(ROLES),
            dry_run: true,
        };
        let replace = Change::Replace {
            document: ROLES.into(),
            schema: parsed(ROLES),
        };
        assert_eq!(upload.digest(), dry.digest());
        assert_ne!(upload.digest(), replace.digest());
    }
}

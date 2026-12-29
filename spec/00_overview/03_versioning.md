# 00.03 Format contracts and reset

The spec describes the contracts at its repository revision. Build and deploy
the server, clients, and extraction worker together for those contracts.

## Native protocol

The frame reader validates magic, length and checksums, and closes the
connection on a frame validation failure. HELLO requires protocol version **1**. HELLO and WELCOME use one typed
payload each. AUTH establishes the connection's permissions and scope.

## Stored data

Each artifact has one typed layout. Readers validate exact sizes or complete
record consumption, type discriminants, checksums, authentication, and owner
scope as applicable to the artifact. Store admission and record validation
failures must identify the affected artifact before it can be replayed or
published.

Tenant schema revisions track accepted declarations. When requested, statement
classification is computed against predicates in the active schema. Statements
remain queryable under their existing scope and query rules.

## Reset procedure

1. Stop all writers, clients and extraction workers. Account for any audit
   evidence subject to retention before authorizing disposal.
2. Clear the data roots and discard recovery copies, staged generations,
   derived indexes and caches associated with those roots. Discard client
   continuations and in-flight worker requests.
3. Deploy the coordinated binaries and initialize an empty store. Provision
   tenants and spaces, enroll credentials, and submit schema declarations.
4. Ingest the source corpus and regenerate derived state. Verify readiness,
   authenticated writes and scoped recall using the initialized store.

# 07.06 Embedding model cutover

A stored vector belongs to the model fingerprint and dimension bound to its
store. Startup requires that binding to match the configured endpoint. Writes
and semantic reads require vectors in the bound vector space.

To change the bound model, follow the [store reset procedure](../00_overview/03_versioning.md#reset-procedure).
Configure the endpoint for the engine's required width, initialize the store,
and ingest the source corpus through the normal write path. Rebuild derived
indexes and caches from the ingested data. A dimension change requires the
configured model and the engine's vector width to agree at every boundary.

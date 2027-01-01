# Changelog

## Unreleased

### Features

* Add native `MEMORY_GET` (0x002B / 0x00AB) for memory detail and durable pipeline stages, `SESSION_GET` (0x002C / 0x00AC) for session metadata and memory count, and `MEMORY_SIMILAR` (0x002D / 0x00AD) for ranked peers with optional same-speaker matching. `MEMORY_SIMILAR` returns the ranked prefix that fits in the response frame and sets `incomplete` when the scan budget leaves rows unvisited or the frame budget omits ranked peers.
* Add `SPACE_CREATE.extraction` with `enabled` (default) and `disabled` modes fixed for the lifetime of the space. A replay with a different mode fails with `InvalidField(extraction)`. Writes in disabled spaces project extraction and stages that depend solely on it as `skipped`.
* Add the `[memory]` settings `forget_grace` (604800 seconds) and `list_visit_budget` (4096 candidates per page).

### Breaking changes

* `MEMORY_LIST` adds literal `q` search, lifecycle and pipeline filters, scoped row filters, tagged totals and `scanned_through` for budget-limited pages. Creation time is the sole sort axis. Remove occurred, last-accessed and salience sort options, plus `text_contains`, `include_tombstoned` and `time_axis`. Rows add speaker, session ordinal, lifecycle, current and initial salience, counts and pipeline status. Remove `access_count`, `last_accessed_at_unix_nanos` and `source_request_id` from rows and `cumulative_count` and `is_final` from list pages.
* `RECALL` replaces `kind_filter` with `kinds`, adds `speaker`, `entity` and lifecycle `state` filters, and returns a nullable per-hit `matched_question`. `state=forgotten` recalls soft-forgotten memories before their restore deadline.
* `MEMORY_INSPECT` replaces the `found` response field with a not-found error for unavailable memories. Inspect returns anatomy sections with totals, truncation and pending indicators, accepts record-time and section-limit options, and makes vectors opt-in.
* `SPACE_STATE` adds statement and restorable forgotten counts and per-kind census facets with explicit exactness.

## [0.4.5](https://github.com/arc-labs-ai/brain-db/compare/v0.4.4...v0.4.5) (2027-01-01)


### Bug Fixes

* **extraction:** finished compositions are never thrown away; shutdown stops workers before the registry ([fb2a888](https://github.com/arc-labs-ai/brain-db/commit/fb2a8886370ee7434cbd43ee1802209183d90dbc))
* **extraction:** finished compositions are never thrown away; shutdown stops workers before the registry ([43a0bd1](https://github.com/arc-labs-ai/brain-db/commit/43a0bd15b7d3124fc7f3d957752e2aed3c780b0a))
* **recall:** a fitted evidence listing charges its field key against the frame budget ([e099a6a](https://github.com/arc-labs-ai/brain-db/commit/e099a6aaa64bf5a0fd7e099f5e976a0d9f8f972b))
* **recall:** a fitted evidence listing charges its field key against the frame budget ([964787e](https://github.com/arc-labs-ai/brain-db/commit/964787e7aca11b489f9371ac3621159b2b20b4e5))
* **storage:** a read during an append answers from the complete frames ([8244b7b](https://github.com/arc-labs-ai/brain-db/commit/8244b7bd98f75deaab1ed330f7d3bc87fd86ccb4))
* **storage:** a read during an append answers from the complete frames ([83811ec](https://github.com/arc-labs-ai/brain-db/commit/83811ece4263cc40f8f4068a40a6243d1ee928a0))


### Refactoring

* **extraction:** one owner for a member's extraction state; closing is a typed admission refusal ([85246ab](https://github.com/arc-labs-ai/brain-db/commit/85246ab1695a9729dfba6e0afd7f81d3a56b0ac3))


### Chores

* release 0.4.5 ([6e641a9](https://github.com/arc-labs-ai/brain-db/commit/6e641a9996558df5350173d959dd4f3842db4403))

## [0.4.4](https://github.com/arc-labs-ai/brain-db/compare/v0.4.3...v0.4.4) (2026-12-31)


### Bug Fixes

* **ci:** OpenTelemetry lockfile, cargo audit, Miri gating, runner disk ([ec1b6b3](https://github.com/arc-labs-ai/brain-db/commit/ec1b6b3fdf63058ed89186aad03cded7c31fc02f))


### Chores

* release 0.4.4 ([fdc43f1](https://github.com/arc-labs-ai/brain-db/commit/fdc43f1cf84aa598ce4474bc248a87fcb985e2f1))

## [0.4.3](https://github.com/arc-labs-ai/brain-db/compare/v0.4.2...v0.4.3) (2026-11-20)


### Features

* added kinds.json for local ([38a0b17](https://github.com/arc-labs-ai/brain-db/commit/38a0b1751a18c4fb876fa16d0ab4cf90c3468e9d))
* **llm:** admit derivation by the bytes it holds, and price every billed call ([6eae7e0](https://github.com/arc-labs-ai/brain-db/commit/6eae7e0dd99d71d88d05b9b87740f182b65d3309))
* machine-sized capacity, derivation off the request lane, and a boot that will not lose a write ([4ff427c](https://github.com/arc-labs-ai/brain-db/commit/4ff427c7fa8b68e815bf11ac73ad5f0884a364ea))


### Bug Fixes

* boot past a refused replay, and accept both nullable conventions ([7589baa](https://github.com/arc-labs-ai/brain-db/commit/7589baad57cfb972531d8495c980d11c1a65726b))
* **metadata:** give the id allocators a persistent high-water mark ([f8c779e](https://github.com/arc-labs-ai/brain-db/commit/f8c779e3a7d9cd40a6fa0b063c04112514398932))
* **ops:** ack the row that exists, bound what a client may send, and name a degraded read ([302d52b](https://github.com/arc-labs-ai/brain-db/commit/302d52b6426c1de35304c489369e64a840fd6ada))
* **ops:** require a minimum provider-key length before sealing ([6cf45ca](https://github.com/arc-labs-ai/brain-db/commit/6cf45ca6e6bb389903e98f216a837996e1bc83e2))
* **storage:** stop boot from silently discarding acked writes ([a84f665](https://github.com/arc-labs-ai/brain-db/commit/a84f665b25a53ac2e028632db15ca52cae51d9b7))
* **tests:** drop the schema argument two call sites still passed ([dbddc2c](https://github.com/arc-labs-ai/brain-db/commit/dbddc2c0697d3fc90421eac7fd10377791dfc6c5))
* **workers:** keep derivation out of the request lane ([10b3cb7](https://github.com/arc-labs-ai/brain-db/commit/10b3cb7036a753f7fa1148bd10defb4edb74de32))


### Refactoring

* **server:** give brain-server a lib target, and derive capacity from the machine ([0fd81fe](https://github.com/arc-labs-ai/brain-db/commit/0fd81fe544c663b5850cc4091d5a84c56f6c257a))

## [0.4.2](https://github.com/arc-labs-ai/brain-db/compare/v0.4.1...v0.4.2) (2026-11-13)


### Features

* **entity:** report the entity types a caller can use, with their ids ([17757c9](https://github.com/arc-labs-ai/brain-db/commit/17757c996ba6829fd169dbba233563eb8a9c6d48))


### Bug Fixes

* **core:** refuse a server-stamped tombstone reason from a caller ([75f73e9](https://github.com/arc-labs-ai/brain-db/commit/75f73e9b48c6ec807894f80f2dce2bb8b1d71729))
* **deps:** take the quinn-udp patch for RUSTSEC-2026-0538 ([2f718e0](https://github.com/arc-labs-ai/brain-db/commit/2f718e0ff49bc42096863d83efe4a98755c3ab3a))
* **extraction:** stop a capitalisation heuristic corrupting names, and keep a named object a thing ([f24f3ea](https://github.com/arc-labs-ai/brain-db/commit/f24f3eacf0790e27f23439a07e0a69e6882f40d0))
* **extractors:** cover long input with overlapping GLiNER windows ([64cc46c](https://github.com/arc-labs-ai/brain-db/commit/64cc46c2ae4ef34eef4985aba652fd8fd8e7d748))
* **extractors:** extract entities as their own section, not per statement ([8bd20c9](https://github.com/arc-labs-ai/brain-db/commit/8bd20c97c8cbe3020aa3051fef050ed5898e7045))
* **extractors:** refuse to coin an entity type the schema cannot declare ([346d340](https://github.com/arc-labs-ai/brain-db/commit/346d340d6918b89aa8c50955c4232dfca8f7445a))
* **extractors:** resolve the LLM extractor's credential at dispatch ([5f7ffb6](https://github.com/arc-labs-ai/brain-db/commit/5f7ffb617e9f57ed75d866bce8b6daae2e09efcd))
* **llm:** retry a completion the model rejects over its temperature ([9027da0](https://github.com/arc-labs-ai/brain-db/commit/9027da04339854490af6c889254aeb3c517674d1))
* **metadata:** skip a replayed record that no longer applies ([1f62931](https://github.com/arc-labs-ai/brain-db/commit/1f62931fe6387ca9eaa5d9caacc54b5ea0c1dcff))
* **ops:** refuse an edge to itself, and a recall gate outside [0, 1] ([9773863](https://github.com/arc-labs-ai/brain-db/commit/977386391ccb2d499a1efeefa0f666dc7a4cebbe))
* **ops:** resolve an entity by alias without a type hint ([5be6f3c](https://github.com/arc-labs-ai/brain-db/commit/5be6f3ce575866dd2f7ba61fd4020148f29f2d77))
* **ops:** stamp the caller's namespace on a vector-direct write ([6aeaf29](https://github.com/arc-labs-ai/brain-db/commit/6aeaf29f6a257e268112c395dfb2fd005487e85a))
* **planner:** reject text that is only whitespace ([6c94690](https://github.com/arc-labs-ai/brain-db/commit/6c94690197da1614385ef98115cc63a850ee7904))
* **protocol:** classify a retired relation like a retired statement ([c94d927](https://github.com/arc-labs-ai/brain-db/commit/c94d92748fa0a1ed0ce85c5da273496a0190e760))
* **protocol:** remove the LLM credential scope selector ([34e2c57](https://github.com/arc-labs-ai/brain-db/commit/34e2c573d8eba1b3e5135c08fcee3539e9a9960f))
* **workers:** stamp the caller namespace on derived edges, and skip a refused statement on replay ([775a201](https://github.com/arc-labs-ai/brain-db/commit/775a2010809952553acb74520c4845cc9cff5ec5))

## [0.4.1](https://github.com/arc-labs-ai/brain-db/compare/v0.4.0...v0.4.1) (2026-11-11)


### ⚠ BREAKING CHANGES

* `[llm] api_key` and the `[llm.broker]` block are removed. A deployment that set either must register a provider credential per namespace instead; there is no migration path, because an operator key and a tenant key are not the same money.

### Features

* give every tenant its own sealed provider key ([#50](https://github.com/arc-labs-ai/brain-db/issues/50)) ([0d77533](https://github.com/arc-labs-ai/brain-db/commit/0d7753334d879f00b6afbeacdf28b111e6820ee1))


### Bug Fixes

* **config:** resolve LLM credentials through the per-namespace broker ([5640b9f](https://github.com/arc-labs-ai/brain-db/commit/5640b9f3752d2dee980ff1dc174650cf97c96f18))
* **storage:** report each reflink failure once, not once per file ([a8d299e](https://github.com/arc-labs-ai/brain-db/commit/a8d299e928a65643c7a5c8182566b550caf8c7d2))

## [0.4.0](https://github.com/arc-labs-ai/brain-db/compare/v0.3.1...v0.4.0) (2026-10-29)


### ⚠ BREAKING CHANGES

* **protocol:** one shape per id, one name per value
* **llm:** `[llm] mode` is gone and `[llm.broker]` is required. A config without a broker section no longer starts, and `[llm] api_key` does not substitute for one.

### Features

* **llm:** resolve every namespace's credential through the broker ([4958900](https://github.com/arc-labs-ai/brain-db/commit/4958900625c7e0c733ceaa1d00ea4bdc2f4906ea))
* **protocol:** let every tenant-scoped request carry act_as ([721a96b](https://github.com/arc-labs-ai/brain-db/commit/721a96b4f292bf3fe1fe1ef358e813b861536954))


### Bug Fixes

* **extractor:** let a failed stage say why it failed ([4617234](https://github.com/arc-labs-ai/brain-db/commit/46172343d24d52272f6a51711e15e5849e0d003f))
* **graph:** export the entities no statement names ([fb0b815](https://github.com/arc-labs-ai/brain-db/commit/fb0b815ed78b03687c71481df7c5fdbb97c26994))
* **hype:** let a failed stage say why it failed ([49ed8bd](https://github.com/arc-labs-ai/brain-db/commit/49ed8bd48d9cbdff13315f94b7fed167b69e4104))
* **hype:** size the completion budget for reasoning models, and say so when it is not ([7f9f5e6](https://github.com/arc-labs-ai/brain-db/commit/7f9f5e6f0d2019003d9c270a840218cd1205f3b7))
* **llm:** let the broker's negative credential gate heal itself ([fe99f0c](https://github.com/arc-labs-ai/brain-db/commit/fe99f0c6f4039aae6f4307889ead5cd361a375c9))
* **llm:** retry without temperature when a model refuses an explicit one ([c00bf9e](https://github.com/arc-labs-ai/brain-db/commit/c00bf9e4cceac2f6398ef6dc9793d12a7320b425))
* **llm:** run provider completions on a Tokio runtime, not the shard executor ([8089eb8](https://github.com/arc-labs-ai/brain-db/commit/8089eb83d6c476c0403e10b0526eb09a39058a50))
* **memory:** refuse an inspect of a forgotten memory ([9987ed8](https://github.com/arc-labs-ai/brain-db/commit/9987ed882c2439645b0a7a1db013bf220c71a135))
* **memory:** report an absent memory as NotFound, not a success flag ([2be3d7f](https://github.com/arc-labs-ai/brain-db/commit/2be3d7fe4597817359d767e32649a9ab743702e6))
* **protocol:** one shape per id, one name per value ([17bd159](https://github.com/arc-labs-ai/brain-db/commit/17bd159e1fadfbfb9eaf9390dadb41f7b86c2f77))
* **schema:** answer a failed drop with its reasons, not an internal error ([68fd372](https://github.com/arc-labs-ai/brain-db/commit/68fd372cebb1b66caefcf49d56943dcbe44adf5e))
* **schema:** resolve shared entity types when re-validating a narrowed schema ([77b2546](https://github.com/arc-labs-ai/brain-db/commit/77b2546445f9a0c7a9d5a2101a65625d8559d500))
* **workers:** distinguish a hype stage that failed from one that found nothing ([ffbdd8d](https://github.com/arc-labs-ai/brain-db/commit/ffbdd8d46e2213ba40bbffe65c7ce8b8cc4aea1a))


### Refactoring

* **ops:** collapse the wall-clock and the last reach-arounds ([98266d7](https://github.com/arc-labs-ai/brain-db/commit/98266d7fc90e6dd5a23ad7563f4f53b73ebc3a24))
* **ops:** give the writer downcast its own module ([0df285a](https://github.com/arc-labs-ai/brain-db/commit/0df285a676df06ec5124cd167bdfeeb3566dc9c3))

## [0.3.1](https://github.com/arc-labs-ai/brain-db/compare/v0.3.0...v0.3.1) (2026-10-21)


### Bug Fixes

* **release:** match Cargo.lock entries the way release-please parses them ([#44](https://github.com/arc-labs-ai/brain-db/issues/44)) ([111f80d](https://github.com/arc-labs-ai/brain-db/commit/111f80d81cdd253a0ec6f642382f9ba5916d0203))


### Tests

* **index:** measure the over-fetch tests, stop rolling dice on them ([e6dd2d1](https://github.com/arc-labs-ai/brain-db/commit/e6dd2d1777ff262de3cd4a5fe3329f158f990737))

## [0.3.0](https://github.com/arc-labs-ai/brain-db/compare/v0.2.1...v0.3.0) (2026-10-21)


### ⚠ BREAKING CHANGES

* **protocol:** `MemoryInspectResponse` gains an `edges` field. SDKs decode by name and default it to empty, so an older client reading a newer server is unaffected, but each SDK must mirror `MemoryEdgeWire` to surface the edges.

### Features

* **protocol:** memory edges on MEMORY_INSPECT, conflict classification, namespace resolution ([5eaa4c7](https://github.com/arc-labs-ai/brain-db/commit/5eaa4c7c45288a024ac40e5cee9c7f9a23bd7d4a))

## [0.2.1](https://github.com/arc-labs-ai/brain-db/compare/v0.2.0...v0.2.1) (2026-10-21)


### Bug Fixes

* broker resolver, release config, and four tuning gaps ([8664784](https://github.com/arc-labs-ai/brain-db/commit/8664784954207787eae759b64ed4c42c54d5c586))
* close four of the six open tuning and release gaps ([1271c7e](https://github.com/arc-labs-ai/brain-db/commit/1271c7ef02a0a4c6638ac145d7c7f68c009581e3))
* **llm:** run the broker resolver's HTTP off the shard executor ([083039e](https://github.com/arc-labs-ai/brain-db/commit/083039e83e06173e3012dee0d96027a6cfdab201))
* **recovery:** skip a create the API already refused instead of aborting ([ff13c50](https://github.com/arc-labs-ai/brain-db/commit/ff13c500e41e023075d1387855810dfc4894a311))
* **release:** revert release-type to simple; rust cannot read a virtual workspace ([9666b37](https://github.com/arc-labs-ai/brain-db/commit/9666b37a11dff729769707dcd52cebdefdf36737))

## [0.2.0](https://github.com/arc-labs-ai/brain-db/compare/v0.1.0...v0.2.0) (2026-10-19)


### ⚠ BREAKING CHANGES

* **byok:** a cache file written before the credential-scope key is refused at open, so `llm_cache.redb` must be deleted when upgrading. The shard fails to start rather than silently reusing rows whose payer is unknown. Nothing durable is lost — the cache is a derived accelerator in its own file and every row is recomputable by re-asking the model.

### Features

* **byok:** resolve LLM credentials per namespace, and make the index tunable ([320cf83](https://github.com/arc-labs-ai/brain-db/commit/320cf83bba08d7320476784cb955507cdb308ec3))

## 0.1.0 (2026-10-07)


### Features

* **admin:** deployment-wide (cross-shard) audit query + export ([17fee77](https://github.com/arc-labs-ai/brain-db/commit/17fee77252dc77af68f02d3b80597b952c613020))
* **admin:** live config reload + log-level set on the admin plane ([e157ea8](https://github.com/arc-labs-ai/brain-db/commit/e157ea8ed14a2e390da6200c5745fb1c223ac646))
* **admin:** on-demand rebuild for every redb-authoritative HNSW index ([1e39ec8](https://github.com/arc-labs-ai/brain-db/commit/1e39ec8d5ba4ee475a4d0b46cfe9c32b3fd93741))
* **admin:** tantivy reindex targets for /v1/rebuild (requires restart) ([95a0d31](https://github.com/arc-labs-ai/brain-db/commit/95a0d312411f7ac58b6a7e5276ed01617ea1f5c6))
* **admin:** wire audit query + export endpoints over the historical audit tables ([a967d2c](https://github.com/arc-labs-ai/brain-db/commit/a967d2c7ec5b3998ff82086d66caac2532ddde38))
* **admin:** wire DELETE /v1/spaces/{id} to the existing space cascade-delete ([7b7e233](https://github.com/arc-labs-ai/brain-db/commit/7b7e233b01c845e3b5e918b7f3a6ecb7b45650a3))
* **audit:** emit per-call extraction audit rows; sweep the historical audit tables ([c490408](https://github.com/arc-labs-ai/brain-db/commit/c49040840174a4c2a578c0c26eb6385b4c85480c))
* **audit:** log cross-type exact-reuse resolutions (last derivation gap) ([3f238dc](https://github.com/arc-labs-ai/brain-db/commit/3f238dc0d1ce90b44ae012ca57049a42142bba51))
* **audit:** log per-mention entity-resolution derivations from the extractor ([10c97f6](https://github.com/arc-labs-ai/brain-db/commit/10c97f6b7f71c63919988fffa2a60765fe1ce43e))
* **backfill:** wire the resumable BackfillWorker to ADMIN_BACKFILL/CANCEL ([2348812](https://github.com/arc-labs-ai/brain-db/commit/2348812ba2642e51e69afdbdaafb0709d1c07977))
* **diagnostics:** populate pending_requests and in_memory_state_summary in debug-snapshot ([1cbb0a3](https://github.com/arc-labs-ai/brain-db/commit/1cbb0a3516c7730bdf06d101ab1f88d0be7aab96))
* **docker:** bundle the GLiNER classifier so extraction isn't silently degraded ([56a8771](https://github.com/arc-labs-ai/brain-db/commit/56a8771c4dcb64c47bc76a5fdbc72b716513428d))
* **entity:** implement merge re-targeting, read redirect, and precise unmerge ([fa69ef0](https://github.com/arc-labs-ai/brain-db/commit/fa69ef0287fafcbfbc1fdb1d95b53f10d51f47dd))
* **entity:** surface the merge-redirect chain in ENTITY_GET (resolved_from) ([eb57e0e](https://github.com/arc-labs-ai/brain-db/commit/eb57e0e6bfda753709b8c9b47aa65bfa5a563b83))
* fixed corpos fixes [#2](https://github.com/arc-labs-ai/brain-db/issues/2) ([e67e545](https://github.com/arc-labs-ai/brain-db/commit/e67e5457d20f9854b6239e326f62f8c78a76ff1a))
* fixed corpos fixes [#3](https://github.com/arc-labs-ai/brain-db/issues/3) ([eb81e7b](https://github.com/arc-labs-ai/brain-db/commit/eb81e7b1e356925c7d52c9d2b96f7fca49d7e675))
* fixed corpos fixes [#4](https://github.com/arc-labs-ai/brain-db/issues/4) ([22bc6a9](https://github.com/arc-labs-ai/brain-db/commit/22bc6a967fa9f07158adbf5ed621fb1b7a2dd924))
* fixed corpos fixes [#5](https://github.com/arc-labs-ai/brain-db/issues/5) ([64ec488](https://github.com/arc-labs-ai/brain-db/commit/64ec4886adcf994151c28869a6a3e664ef35c143))
* fixed release cycle package dependency ([de79988](https://github.com/arc-labs-ai/brain-db/commit/de799886e134998fc6ae9bf28b5355f6b129e257))
* **forget:** soft-cascade revert via additive undo-log ([b083c58](https://github.com/arc-labs-ai/brain-db/commit/b083c5892e7a36e27cec3762965622f8f8cc209b))
* **forget:** wire the admin restore trigger for soft-cascade revert (WAL-durable) ([cde7609](https://github.com/arc-labs-ai/brain-db/commit/cde7609c50bebf3d22da03ca97ecc91ce47a79a4))
* made accuracy improvement ([dad129d](https://github.com/arc-labs-ai/brain-db/commit/dad129d52ff7f2f40411ed365b744568625438a4))
* made accuracy improvement ([31166ca](https://github.com/arc-labs-ai/brain-db/commit/31166ca4e392466fedad245d014daa77b5eea849))
* **metrics:** emit retriever_* and query_* metric families ([ce5e478](https://github.com/arc-labs-ai/brain-db/commit/ce5e47804b78d52f880a5c2dc203f2c9be0b94d0))
* namespace-wide RECALL, retention TTL, statement-history pagination, precision infra ([2f36137](https://github.com/arc-labs-ai/brain-db/commit/2f36137a62998223785a9cb2763656abe4f7b10d))
* **read:** cursor pagination for entity/statement/relation list ops ([0ad6cab](https://github.com/arc-labs-ai/brain-db/commit/0ad6cabdbfae5843be224fdc6c2f3bbd45cd312e))
* **rebuild:** live-swap tantivy reindex via quiesce → rebuild → swap ([720619c](https://github.com/arc-labs-ai/brain-db/commit/720619c552c57323da397f4cba84addcf0bb56be))
* **schema:** SCHEMA_DROP opcode to narrow a declaration without full replace ([ee71f95](https://github.com/arc-labs-ai/brain-db/commit/ee71f9569c54d5730792bacc7b1cda3af9461fc0))
* **txn:** thread act_as through transactions for delegated writes ([626623a](https://github.com/arc-labs-ai/brain-db/commit/626623aa94bfabb55f7837f0bf31216abedc9ea8))
* **workers:** implement EntityGc inbound-reference counting + sweep ([b45e8dd](https://github.com/arc-labs-ai/brain-db/commit/b45e8dde48384c4df55fb096cfcf3f7664746930))
* **workers:** reclaim coined predicates nothing references any more ([826e4f3](https://github.com/arc-labs-ai/brain-db/commit/826e4f326dd202994a61541bf65ba2ba535276f1))
* **workers:** track worker-cycle panics in a distinct panics_total metric ([d33a54c](https://github.com/arc-labs-ai/brain-db/commit/d33a54c82b0f4bc13976c01c777250e3ae688f9b))


### Bug Fixes

* **admin:** bound api-keys body; stop internal-detail leaks in error responses ([d128be6](https://github.com/arc-labs-ai/brain-db/commit/d128be63e521ff1d94444b62b18278fbc223e4e5))
* **admin:** surface partial per-shard failures on DELETE /v1/spaces (207 + errors) ([1f2611e](https://github.com/arc-labs-ai/brain-db/commit/1f2611ee091d2ca61d96c2e8586a9b8d11d4b442))
* **admin:** surface per-shard errors in GET /v1/workers instead of a silently-partial list ([54a10de](https://github.com/arc-labs-ai/brain-db/commit/54a10de1fdf8ae8345d3701bea14656910b16133))
* **auth:** re-check key revocation on live connections ([8072396](https://github.com/arc-labs-ai/brain-db/commit/80723967548d8fa4407895d898dc7437fff495a5))
* **backfill:** cancel pending runs, keep the id on partial submit, enforce submit idempotency ([838ea0b](https://github.com/arc-labs-ai/brain-db/commit/838ea0b7df82c2cd00b1a139a92c95b2e32c5a05))
* **backfill:** surface partial per-shard failures on cancel + status (207 + errors), like submit ([b2dd3d1](https://github.com/arc-labs-ai/brain-db/commit/b2dd3d1b2a1aa6110020a4798762e1a457aa29d8))
* **backfill:** surface per-shard errors on partial submit fan-out ([668c3de](https://github.com/arc-labs-ai/brain-db/commit/668c3dea930c90fb6b0f74b810346241346baa0c))
* **brain:** schema enforcement, extraction diagnosability, and tenant-scoped types ([fcf592d](https://github.com/arc-labs-ai/brain-db/commit/fcf592dc3b8da3077e90a36df2b9280a1127e433))
* **checkpoint:** stamp durable_lsn from redb-committed watermark, not the WAL tail ([339be90](https://github.com/arc-labs-ai/brain-db/commit/339be90cdb9974b9ea45b6fd13f1e9c62f5157d9))
* **ci:** check out the repo before the local setup-rust action ([3dac3ac](https://github.com/arc-labs-ai/brain-db/commit/3dac3ac444f0bd42a0115283bf52ae710d5262e0))
* **ci:** label the published images so they trace back to a commit ([17b7f83](https://github.com/arc-labs-ai/brain-db/commit/17b7f8335767f271ab86f8e4faa818a52146f35c))
* **ci:** repair the release pipeline and stop duplicate CI runs ([7860393](https://github.com/arc-labs-ai/brain-db/commit/786039328c58e12a155b0476464f5257f3261064))
* **ci:** stop the release workflow silently dropping the image coordinates ([edc6684](https://github.com/arc-labs-ai/brain-db/commit/edc66840202950be712301ce743aa98c92d1229a))
* **clippy:** clear doc_lazy_continuation warnings surfaced by CI ([16280c3](https://github.com/arc-labs-ai/brain-db/commit/16280c3ae1fa4a483126dcf2efb3a17868676ef3))
* **config:** rename stale cross_context to cross_session in docker.toml ([c2b7016](https://github.com/arc-labs-ai/brain-db/commit/c2b7016f19a470e664e1fcc11098ade5ea681134))
* **config:** trim admin-token gate; type-aware env coercion; validate cadences; redact secrets ([8dbc7d6](https://github.com/arc-labs-ai/brain-db/commit/8dbc7d641545ac1fd1779d96e84c1eed3bc84747))
* **conformance:** thread resolved_from through the merged ENTITY_GET golden ([4da31d0](https://github.com/arc-labs-ai/brain-db/commit/4da31d0abeda3a15e8e84889d52f9fdd0d57ec88))
* **core:** restore faithful MemoryId decode; drop reserved-bit masking ([b059835](https://github.com/arc-labs-ai/brain-db/commit/b059835552f452fd1baac4542fd0f85110efe466))
* **deps:** bump crossbeam-epoch to 0.9.20 for RUSTSEC-2026-0204 ([f64b782](https://github.com/arc-labs-ai/brain-db/commit/f64b782c9a30c8c0f99600816a3c451ba5341330))
* **deps:** upgrade rkyv 0.7 -&gt; 0.8.18 (RUSTSEC-2026-0235) ([3add439](https://github.com/arc-labs-ai/brain-db/commit/3add4398c3240913fdc2915ad1dfaac5b888c2b3))
* **deps:** upgrade rkyv 0.7 -&gt; 0.8.18 (RUSTSEC-2026-0235) ([ef74ed6](https://github.com/arc-labs-ai/brain-db/commit/ef74ed628c4a28f7a2bedb9af9c26165d7fd3a05))
* **docker:** bundle the embedding model so the image can actually start ([d50add3](https://github.com/arc-labs-ai/brain-db/commit/d50add342b0618c432a9cc2262f74a92e8e4c1b7))
* **docs:** clear rustdoc warnings (broken + private intra-doc links) ([4a5cfe7](https://github.com/arc-labs-ai/brain-db/commit/4a5cfe7bd8bd0c921bc4b60cab95c70bf46954c0))
* **entity:** re-key name/alias/trigram indexes on entity type change ([f424630](https://github.com/arc-labs-ai/brain-db/commit/f42463092d42f4aa7abee3194fd3bcb493435d5d))
* **extraction:** scope consolidation to tenant; stable cache key; unblock queue head-of-line ([8c38c53](https://github.com/arc-labs-ai/brain-db/commit/8c38c53e33f29a67b1867786cffd4e4da07ebb16))
* **extractor:** count LLM cost on failure; conservative missing-confidence; fold tier status ([9ef86ef](https://github.com/arc-labs-ai/brain-db/commit/9ef86ef718abaee97e2416b4323c7f388614377d))
* **extractors:** drop classifier spans that only restate their own type ([d0384aa](https://github.com/arc-labs-ai/brain-db/commit/d0384aa56b547f7bf27e9e360f350b7ee268666b))
* **extractors:** fold prompt context + tenant into the LLM cache key ([86bfb39](https://github.com/arc-labs-ai/brain-db/commit/86bfb3900224257a58a864d4c0eac1ccbe3a252a))
* **extract:** surface partial per-shard backfill failures (207 + errors) like the sibling handler ([abf90bd](https://github.com/arc-labs-ai/brain-db/commit/abf90bdb9bbd3d8905d3a50994f825f2c766d910))
* **forget:** converge recovery with live tombstone; reclaim text+artifact after grace ([40f7fdb](https://github.com/arc-labs-ai/brain-db/commit/40f7fdbdb0cea02376ea3b986b7c3e18a1387aa5))
* **forget:** strip STATEMENTS_BY_EVIDENCE rows on cascade + reclaim (was asymmetric with relations) ([0455b4d](https://github.com/arc-labs-ai/brain-db/commit/0455b4dd6d4c655080d0bfbad26af32fb678679e))
* **forget:** surface unimplemented cascade-revert instead of silently dropping ([f844603](https://github.com/arc-labs-ai/brain-db/commit/f84460382ad2d024901e038de4ec328af55ed8d6))
* **graph:** bind GRAPH_FETCH cursor to caller tenant to close a cross-tenant leak ([2b75bdf](https://github.com/arc-labs-ai/brain-db/commit/2b75bdfba2ab293ef82be49e5e80a060bad8e434))
* **graph:** content-dedup relation/statement apply (retry idempotency) ([68dfa04](https://github.com/arc-labs-ai/brain-db/commit/68dfa047af79d727a83f103357d66675c479e1b3))
* **graph:** tenant-scope the retriever anchor + emitted nodes; bound the walk ([0766943](https://github.com/arc-labs-ai/brain-db/commit/0766943a4b323f8cbf74d8ee21396921ffa158ec))
* **hardening:** single-source VECTOR_DIM; bound schema-filtered metric ([9daaca7](https://github.com/arc-labs-ai/brain-db/commit/9daaca740349c848d2a1b6c8d51aa85a93adde3e))
* **http:** return generic bodies for internal errors instead of leaking detail ([d55edea](https://github.com/arc-labs-ai/brain-db/commit/d55edea02ac4ed6ce7ec1be11a3a5b90f807152f))
* **index:** join the lexical indexers at shard teardown instead of detaching ([bee997f](https://github.com/arc-labs-ai/brain-db/commit/bee997f38fed12c82c2dce9b6b77d6682e27be53))
* **index:** replay post-snapshot forgets into recovered HNSW; widen statement-question search ([c7739ec](https://github.com/arc-labs-ai/brain-db/commit/c7739ec39159f09f2a42ccd9eb047d78dda1e4ec))
* **index:** widen entity/statement HNSW search under tombstone attrition ([5163cfd](https://github.com/arc-labs-ai/brain-db/commit/5163cfd573acd2fd9185e682acc7495c454457ae))
* **llm-cache:** sweep only truly-expired rows; count schema-retry tokens ([8d3437a](https://github.com/arc-labs-ai/brain-db/commit/8d3437af233a0d83b204079dc1e6641ed44320fb))
* **names:** unify name-length limits on code points, not bytes ([006a4e0](https://github.com/arc-labs-ai/brain-db/commit/006a4e0a9b9cc5ad0551c9b61b08180d7551284d))
* **ops:** SCHEMA_REPLACE enqueues the flag-sweep; direct sweep counts; backfill yields ([d93c5ac](https://github.com/arc-labs-ai/brain-db/commit/d93c5ac48713064c90baed7e0a751c76a2311f57))
* **ops:** scope the in-txn LINK/FORGET existence probe (close oracle) ([2b35edf](https://github.com/arc-labs-ai/brain-db/commit/2b35edf53cd9ee7940be8417643062b3a126d24d))
* **planner:** union deepening pass; report effective fusion k; drop dead branch; guard rerank len ([2239980](https://github.com/arc-labs-ai/brain-db/commit/22399803a7882fa3f966bf959d81c24ac7dd8721))
* **planner:** wall PLAN/REASON traversal seeds to the caller's tenant ([89b21a4](https://github.com/arc-labs-ai/brain-db/commit/89b21a4be0273d70cb4e54aeae2d92f7fda5c11f))
* **plugins:** enforce connector max_items and enricher batch ceiling ([7153530](https://github.com/arc-labs-ai/brain-db/commit/7153530041af2fb13df0efb872b9d3f39b36cb9f))
* **protocol:** close schema nesting-depth DoS; bound type names; mask MemoryId reserved; fix is_admin ([7130946](https://github.com/arc-labs-ai/brain-db/commit/713094663b93ddffbc4dd12c7a40d0216c0e91e3))
* **protocol:** use unwrap_or over map_or identity in the error-drift test (clippy -D warnings) ([1cc4a05](https://github.com/arc-labs-ai/brain-db/commit/1cc4a05570835ca48f13e7ceef96ec457ff13d68))
* **read:** fail-stop on an undecodable present statement row during pagination (invariant [#7](https://github.com/arc-labs-ai/brain-db/issues/7)) ([fdee2f6](https://github.com/arc-labs-ai/brain-db/commit/fdee2f6c9ca4470fdeede8299ffae32206dbc11b))
* **read:** fail-stop on undecodable present rows in the non-paged statement_list too (invariant [#7](https://github.com/arc-labs-ai/brain-db/issues/7)) ([4332a0c](https://github.com/arc-labs-ai/brain-db/commit/4332a0cbe6681af642758aa17f94fe249fc48e89))
* **read:** resume list pagination on an immutable id ordering (no mid-page gaps/dups) ([d5e26cf](https://github.com/arc-labs-ai/brain-db/commit/d5e26cfc91377d50cfad2d13365986b49c34a3e0))
* **read:** seek statement/relation pagination past the cursor in-store (page beyond 1000) ([dab5e78](https://github.com/arc-labs-ai/brain-db/commit/dab5e78d8a132d2b778df08bdce07b4ef771b7c3))
* **rebuild:** fail-stop tantivy live-swap on writer/quiesce/swap failure instead of silent loss ([075906c](https://github.com/arc-labs-ai/brain-db/commit/075906cd65b22ce47472339c332d5bda38f52ba0))
* **rebuild:** resume on first-quiesce failure too (was asymmetric with the second) ([19b7bbb](https://github.com/arc-labs-ai/brain-db/commit/19b7bbb8fd9bb5220e5b0d27d711827aa2615bf4))
* **recall:** bound cue-token resolution; scope slot-projection; align RYOW confidence ([5ca5572](https://github.com/arc-labs-ai/brain-db/commit/5ca55726697b06008ba465e38e99787a209b2779))
* **recall:** embed the HyPE answer-lead cue query-side (prefix parity) ([064415d](https://github.com/arc-labs-ai/brain-db/commit/064415da32000976351117e1dbe3c72d812f29e5))
* **recall:** lead with the unique exact-token lexical match on flat corpora ([b52d117](https://github.com/arc-labs-ai/brain-db/commit/b52d117fd32661cb1912a6280178312c769998c4))
* **recall:** thread planner-escalated ef into the HyPE + question-bridge probes ([6c8d915](https://github.com/arc-labs-ai/brain-db/commit/6c8d9157a309a589cd55de40b458edca8b2162a8))
* **recall:** wall the trace surface to the caller scope ([0ad647f](https://github.com/arc-labs-ai/brain-db/commit/0ad647f0fd97367e9ab5e3b91095a4949ff1d9cb))
* **recovery:** grow the arena on demand during WAL replay ([b5e283f](https://github.com/arc-labs-ai/brain-db/commit/b5e283fd45ee992ce4f03863170badb32d3791ef))
* **recovery:** unify last-segment corruption handling; never silently drop survivors ([ef03e6a](https://github.com/arc-labs-ai/brain-db/commit/ef03e6a2ca8f49391dbafbd272ef8fffceba0d77))
* **release:** simple release-type for the workspace + silence Node 20 warnings ([5ecdd3b](https://github.com/arc-labs-ai/brain-db/commit/5ecdd3be6e4d8d4119c5d7e70d4cbfbe51ffc95e))
* repair the two build breaks CI never reached ([6e41d01](https://github.com/arc-labs-ai/brain-db/commit/6e41d01039bb7520ef7117ced47fc888303ef829))
* **rerank:** clamp over-long query; guard non-finite logits; pad from config ([62ee127](https://github.com/arc-labs-ai/brain-db/commit/62ee1273d3312fb92d058b97a56f8ed6ceddac25))
* **rerank:** truncate the passage, not the query (OnlySecond) ([f3688e2](https://github.com/arc-labs-ai/brain-db/commit/f3688e285d87cc2834d286abd788abf9286cbd20))
* resolve live vectors from redb, not the recovery-only arena ([8ccb18a](https://github.com/arc-labs-ai/brain-db/commit/8ccb18a94820fa6f9cbb50a1af2bdb748813995d))
* **resolver:** embed explicit entity creates + scope-filter tier-3 ([2f1db44](https://github.com/arc-labs-ai/brain-db/commit/2f1db44b933074a99c9a2f62f6ae6314630a7ab6))
* **resolver:** over-fetch entity-HNSW pool before scope+type filter ([bfa58ca](https://github.com/arc-labs-ai/brain-db/commit/bfa58cad2c68c23e8177dbd7850c5884b7a597f4))
* **resolver:** tier-3 embedding requires lexical corroboration ([416243f](https://github.com/arc-labs-ai/brain-db/commit/416243f9b906315ede38d2b09c19a9cc2094c54e))
* **resolver:** tier-3 filters scope+type under one txn (not per-hit) ([0ccf77c](https://github.com/arc-labs-ai/brain-db/commit/0ccf77c0f3ef81cb27e1737d4ef7245394e6443c))
* **resolver:** wire tier-3 embedding + tier-5 create-fallback (§11/03) ([446e27d](https://github.com/arc-labs-ai/brain-db/commit/446e27d8368fc08c68f22c549667e052fc5fe2da))
* **retrieval:** MMR relevance uses the rerank blend; recency sized to fusion k ([9ac30c5](https://github.com/arc-labs-ai/brain-db/commit/9ac30c58a4e6ee5d379ec66766cac14e0c23bd7c))
* **schema:** bind schema ops to the caller namespace ([54703f3](https://github.com/arc-labs-ai/brain-db/commit/54703f3d57da820c0a087b85131357a997fb29c1))
* **schema:** bind SCHEMA_VALIDATE to the caller namespace ([0b37988](https://github.com/arc-labs-ai/brain-db/commit/0b3798859e5c0bb9d9adfaabcc2ce666c0a948c4))
* **schema:** DSL name-length error messages say bytes, not chars ([58870aa](https://github.com/arc-labs-ai/brain-db/commit/58870aa3ab1427055de7a591e607a4bc30c35f9b))
* **schema:** enforce a declared enum object as a closed vocabulary ([424c5ba](https://github.com/arc-labs-ai/brain-db/commit/424c5ba2e108a43f34ad143bc3ab6f986e6fb29b))
* **schema:** guard schema-parser nesting depth (DoS) ([ddce296](https://github.com/arc-labs-ai/brain-db/commit/ddce2960f29b19aa661047d052266a1eda702013))
* **schema:** make SCHEMA_REPLACE idempotent (invariant [#5](https://github.com/arc-labs-ai/brain-db/issues/5)) ([b42999b](https://github.com/arc-labs-ai/brain-db/commit/b42999b7b0ff8647139651e8bc44ccff25a741d0))
* **schema:** make SCHEMA_UPLOAD additive in storage, not just in effect ([2f0c7fc](https://github.com/arc-labs-ai/brain-db/commit/2f0c7fc4fb5a7eb9910ae13b59ca5535b1c36b00))
* **schema:** return the merged schema from SCHEMA_GET, rendered as DSL ([4381321](https://github.com/arc-labs-ai/brain-db/commit/4381321f3eb16f5c8fcf6d93906631a320b6db65))
* **schema:** route SCHEMA_REPLACE / SCHEMA_DROP through the WAL ([d5d7ac1](https://github.com/arc-labs-ai/brain-db/commit/d5d7ac1c159761c7891384a422e3c1d17245d7fe))
* **security:** enforce tenant space walls on FORGET/LINK/GRAPH_FETCH ([2316dd7](https://github.com/arc-labs-ai/brain-db/commit/2316dd73c4f42d8d39d899cb3d9645a465e6267e))
* **server:** fail-fast on shard WAL-init failure; skip orphan-txn sweep when no txn opened ([9ce8dda](https://github.com/arc-labs-ai/brain-db/commit/9ce8dda74ebfbe68f5483547485085b120bd269b))
* **server:** free subscription slot on every task exit; stream-bound chunked bodies ([974c9a6](https://github.com/arc-labs-ai/brain-db/commit/974c9a6286a1b0974db8cf1b993964cc6d8f5529))
* **shard:** bind the classifier requirement to the boot path, not every spawn ([bafd681](https://github.com/arc-labs-ai/brain-db/commit/bafd6816d665262704b1cb7334393bb61f3bbab2))
* **shard:** cancel WAL-drain/fanout before wal.take() (shutdown panic) ([73c3f23](https://github.com/arc-labs-ai/brain-db/commit/73c3f235ca4c92f05781d2b5de5e817e81fcc459))
* **shard:** register EntityGc and StaleExtractionDetector workers at spawn ([d1b8b42](https://github.com/arc-labs-ai/brain-db/commit/d1b8b422a6c56b1e3dc515916f11687639ebb57b))
* **shard:** require the classifier model; stop degrading silently ([b4d9a18](https://github.com/arc-labs-ai/brain-db/commit/b4d9a18a0e587fe59edeb774bb30b737bff86fcc))
* **shutdown:** drain shards within budget by cancelling detached tasks ([890ec47](https://github.com/arc-labs-ai/brain-db/commit/890ec472a9bdc747f733479c214c25419688f8e2))
* **snapshot:** stop backup destruction on restart + WAL-retention data loss ([6a8ed8a](https://github.com/arc-labs-ai/brain-db/commit/6a8ed8a359f1814a5c9fecfca7e3980f192676b0))
* **statement:** enforce Event validity invariant; contradiction overlap; arrival extracted_at; event-time age_bound ([2de9dcd](https://github.com/arc-labs-ai/brain-db/commit/2de9dcd1a00125795fcee518769702b07bc293fc))
* **subscribe:** honor include_history instead of silently ignoring it ([00d0042](https://github.com/arc-labs-ai/brain-db/commit/00d0042e7fd0611bbd49356cceef90e80202356b))
* **sweep:** strip all secondary indexes when sweeping superseded statements (no orphans) ([5fabd3e](https://github.com/arc-labs-ai/brain-db/commit/5fabd3eebcdb01aad0590af5a228024446222280))
* **tantivy:** crash-safe rebuild swap; consistent bucketing; hard-forget purge ([98f85d0](https://github.com/arc-labs-ai/brain-db/commit/98f85d0a6c60b3fe0cf01d2514085de1ac25c0ee))
* **temporal:** honor as-of over superseded/tombstoned rows; default valid_from; decay to salience_floor ([c15b578](https://github.com/arc-labs-ai/brain-db/commit/c15b5785750bf3f6b0232e1fa9eeff1c81197aef))
* **tenant:** wall typed-graph mutations and txn-commit to the caller scope ([820f2cf](https://github.com/arc-labs-ai/brain-db/commit/820f2cf6a95f18125c57e6c000fdb2e524848200))
* **txn,forget:** enforce txn connection ownership; clean up forget orphans ([a88458f](https://github.com/arc-labs-ai/brain-db/commit/a88458fd7290c931f5f0cf0bbcbf9ee631478361))
* **txn:** evict per-connection txn-&gt;shard routing entries on commit/abort ([d6abcb1](https://github.com/arc-labs-ai/brain-db/commit/d6abcb120b9cb5857a7d9362cec3f0bfd70f90ef))
* **txn:** evict routes only on confirmed terminal + bound the active routing tier ([4287f6b](https://github.com/arc-labs-ai/brain-db/commit/4287f6b8b74bb46b7aeb6ac18116a3a4eb9c1ed8))
* **txn:** pin delegated txn commit/abort to the shard TXN_BEGIN landed on ([b7503a4](https://github.com/arc-labs-ai/brain-db/commit/b7503a494376633fc10c89b40e6290a77ce888a4))
* **txn:** reject new begins at the active-route cap instead of evicting a live txn route ([ada9546](https://github.com/arc-labs-ai/brain-db/commit/ada954643ea8b0322ad4f2e20fbddf423e6b367d))
* **wal:** make segment rollover race-free under concurrent append ([f5f592c](https://github.com/arc-labs-ai/brain-db/commit/f5f592c6ef11284668ebe98851bcd4a6bb7c686f))
* **wal:** truncate to the recovered tail on reopen; bound dangling-txn buffer ([82d32c2](https://github.com/arc-labs-ai/brain-db/commit/82d32c28459bd2e004f052464c635f9c3022435b))
* **workers:** explicit C0 control guard; surface paused; render worker health metrics; last_run on attempt ([dc3c3ca](https://github.com/arc-labs-ai/brain-db/commit/dc3c3cac9d9d5a508ec83242fbedfcd87968f409))
* **workers:** extractor candidate sort must be a total order (was crashing the shard) ([e51ccce](https://github.com/arc-labs-ai/brain-db/commit/e51ccce87ab815805a62b15936716c6479e8d7a6))
* **workers:** idempotent access_boost; confidence_sweep cursor ([43e26e2](https://github.com/arc-labs-ai/brain-db/commit/43e26e27fd593495276099657f49732c2d827b2a))
* **workers:** isolate worker-cycle panics from the scheduler and shutdown ([0ca757b](https://github.com/arc-labs-ai/brain-db/commit/0ca757b03034064f716397191c9fcc8cdbfeabc6))
* **workers:** submit similarity edges in the memories' real scope ([2de2eb0](https://github.com/arc-labs-ai/brain-db/commit/2de2eb0b1286d1568862aeae82b2edc435f333c2))
* **write:** persist a dateless Event instead of rejecting it ([39baeec](https://github.com/arc-labs-ai/brain-db/commit/39baeec6033c551baeac4968e76209c67589ee9c))


### Performance

* **entity:** add a (scope,type)-keyed index for capped ENTITY_LIST ([fe71c2d](https://github.com/arc-labs-ai/brain-db/commit/fe71c2d412e228342f82aa1a11048243b6fe21a4))
* **index:** run tantivy writer work off the shard reactor ([751077c](https://github.com/arc-labs-ai/brain-db/commit/751077c3372f2ac2b2597bfabaf7948bdd591ce3))
* **read:** resolve stored vectors by id and skip redundant tantivy reloads ([d628c0d](https://github.com/arc-labs-ai/brain-db/commit/d628c0de8eb9a70af4982d431932c199209222e3))
* **workers:** run statement embedding off the shard reactor ([580f379](https://github.com/arc-labs-ai/brain-db/commit/580f37932c1d506a8f33f0061abaa7097171f209))


### Refactoring

* **backfill:** home the resumable BackfillWorker on the HTTP admin plane ([b298e80](https://github.com/arc-labs-ai/brain-db/commit/b298e80049b4606bd50d258874a6da041e820e97))
* **config:** move 4 bespoke BRAIN_* retrieval knobs into [retrieval] TOML ([dcf147e](https://github.com/arc-labs-ai/brain-db/commit/dcf147e9a596e5d72afa3a472eb0f4a85e0df81f))
* **extractors:** remove the inert per-tier extractor gate (C0) ([5fc6f35](https://github.com/arc-labs-ai/brain-db/commit/5fc6f3576517ea187fe766c6a79fd1b921a171e1))
* **metadata:** delete dead TieredSupersedeDecider cluster ([cffdacf](https://github.com/arc-labs-ai/brain-db/commit/cffdacf528fa9db56a177e8efd8de9513eccad76))


### Chores

* re-cut 0.1.0 as the first proper release ([349e589](https://github.com/arc-labs-ai/brain-db/commit/349e589c8e397a61859c1e44fd3b2354bbf4e7b6))
* **release:** re-cut 0.1.0 with a working image ([3a609d2](https://github.com/arc-labs-ai/brain-db/commit/3a609d2f4e6d78ba6f1ba1e40e3d40e6b0c540a5))
* **release:** re-cut 0.1.0 with a working image ([3f41396](https://github.com/arc-labs-ai/brain-db/commit/3f41396c341d8e71720ebe1d84be86d8496700af))

## 0.1.0 (2026-10-06)


### Features

* **admin:** deployment-wide (cross-shard) audit query + export ([17fee77](https://github.com/arc-labs-ai/brain-db/commit/17fee77252dc77af68f02d3b80597b952c613020))
* **admin:** live config reload + log-level set on the admin plane ([e157ea8](https://github.com/arc-labs-ai/brain-db/commit/e157ea8ed14a2e390da6200c5745fb1c223ac646))
* **admin:** on-demand rebuild for every redb-authoritative HNSW index ([1e39ec8](https://github.com/arc-labs-ai/brain-db/commit/1e39ec8d5ba4ee475a4d0b46cfe9c32b3fd93741))
* **admin:** tantivy reindex targets for /v1/rebuild (requires restart) ([95a0d31](https://github.com/arc-labs-ai/brain-db/commit/95a0d312411f7ac58b6a7e5276ed01617ea1f5c6))
* **admin:** wire audit query + export endpoints over the historical audit tables ([a967d2c](https://github.com/arc-labs-ai/brain-db/commit/a967d2c7ec5b3998ff82086d66caac2532ddde38))
* **admin:** wire DELETE /v1/spaces/{id} to the existing space cascade-delete ([7b7e233](https://github.com/arc-labs-ai/brain-db/commit/7b7e233b01c845e3b5e918b7f3a6ecb7b45650a3))
* **audit:** emit per-call extraction audit rows; sweep the historical audit tables ([c490408](https://github.com/arc-labs-ai/brain-db/commit/c49040840174a4c2a578c0c26eb6385b4c85480c))
* **audit:** log cross-type exact-reuse resolutions (last derivation gap) ([3f238dc](https://github.com/arc-labs-ai/brain-db/commit/3f238dc0d1ce90b44ae012ca57049a42142bba51))
* **audit:** log per-mention entity-resolution derivations from the extractor ([10c97f6](https://github.com/arc-labs-ai/brain-db/commit/10c97f6b7f71c63919988fffa2a60765fe1ce43e))
* **backfill:** wire the resumable BackfillWorker to ADMIN_BACKFILL/CANCEL ([2348812](https://github.com/arc-labs-ai/brain-db/commit/2348812ba2642e51e69afdbdaafb0709d1c07977))
* **diagnostics:** populate pending_requests and in_memory_state_summary in debug-snapshot ([1cbb0a3](https://github.com/arc-labs-ai/brain-db/commit/1cbb0a3516c7730bdf06d101ab1f88d0be7aab96))
* **docker:** bundle the GLiNER classifier so extraction isn't silently degraded ([56a8771](https://github.com/arc-labs-ai/brain-db/commit/56a8771c4dcb64c47bc76a5fdbc72b716513428d))
* **entity:** implement merge re-targeting, read redirect, and precise unmerge ([fa69ef0](https://github.com/arc-labs-ai/brain-db/commit/fa69ef0287fafcbfbc1fdb1d95b53f10d51f47dd))
* **entity:** surface the merge-redirect chain in ENTITY_GET (resolved_from) ([eb57e0e](https://github.com/arc-labs-ai/brain-db/commit/eb57e0e6bfda753709b8c9b47aa65bfa5a563b83))
* fixed corpos fixes [#2](https://github.com/arc-labs-ai/brain-db/issues/2) ([e67e545](https://github.com/arc-labs-ai/brain-db/commit/e67e5457d20f9854b6239e326f62f8c78a76ff1a))
* fixed corpos fixes [#3](https://github.com/arc-labs-ai/brain-db/issues/3) ([eb81e7b](https://github.com/arc-labs-ai/brain-db/commit/eb81e7b1e356925c7d52c9d2b96f7fca49d7e675))
* fixed corpos fixes [#4](https://github.com/arc-labs-ai/brain-db/issues/4) ([22bc6a9](https://github.com/arc-labs-ai/brain-db/commit/22bc6a967fa9f07158adbf5ed621fb1b7a2dd924))
* fixed corpos fixes [#5](https://github.com/arc-labs-ai/brain-db/issues/5) ([64ec488](https://github.com/arc-labs-ai/brain-db/commit/64ec4886adcf994151c28869a6a3e664ef35c143))
* fixed release cycle package dependency ([de79988](https://github.com/arc-labs-ai/brain-db/commit/de799886e134998fc6ae9bf28b5355f6b129e257))
* **forget:** soft-cascade revert via additive undo-log ([b083c58](https://github.com/arc-labs-ai/brain-db/commit/b083c5892e7a36e27cec3762965622f8f8cc209b))
* **forget:** wire the admin restore trigger for soft-cascade revert (WAL-durable) ([cde7609](https://github.com/arc-labs-ai/brain-db/commit/cde7609c50bebf3d22da03ca97ecc91ce47a79a4))
* made accuracy improvement ([dad129d](https://github.com/arc-labs-ai/brain-db/commit/dad129d52ff7f2f40411ed365b744568625438a4))
* made accuracy improvement ([31166ca](https://github.com/arc-labs-ai/brain-db/commit/31166ca4e392466fedad245d014daa77b5eea849))
* **metrics:** emit retriever_* and query_* metric families ([ce5e478](https://github.com/arc-labs-ai/brain-db/commit/ce5e47804b78d52f880a5c2dc203f2c9be0b94d0))
* namespace-wide RECALL, retention TTL, statement-history pagination, precision infra ([2f36137](https://github.com/arc-labs-ai/brain-db/commit/2f36137a62998223785a9cb2763656abe4f7b10d))
* **read:** cursor pagination for entity/statement/relation list ops ([0ad6cab](https://github.com/arc-labs-ai/brain-db/commit/0ad6cabdbfae5843be224fdc6c2f3bbd45cd312e))
* **rebuild:** live-swap tantivy reindex via quiesce → rebuild → swap ([720619c](https://github.com/arc-labs-ai/brain-db/commit/720619c552c57323da397f4cba84addcf0bb56be))
* **schema:** SCHEMA_DROP opcode to narrow a declaration without full replace ([ee71f95](https://github.com/arc-labs-ai/brain-db/commit/ee71f9569c54d5730792bacc7b1cda3af9461fc0))
* **txn:** thread act_as through transactions for delegated writes ([626623a](https://github.com/arc-labs-ai/brain-db/commit/626623aa94bfabb55f7837f0bf31216abedc9ea8))
* **workers:** implement EntityGc inbound-reference counting + sweep ([b45e8dd](https://github.com/arc-labs-ai/brain-db/commit/b45e8dde48384c4df55fb096cfcf3f7664746930))
* **workers:** reclaim coined predicates nothing references any more ([826e4f3](https://github.com/arc-labs-ai/brain-db/commit/826e4f326dd202994a61541bf65ba2ba535276f1))
* **workers:** track worker-cycle panics in a distinct panics_total metric ([d33a54c](https://github.com/arc-labs-ai/brain-db/commit/d33a54c82b0f4bc13976c01c777250e3ae688f9b))


### Bug Fixes

* **admin:** bound api-keys body; stop internal-detail leaks in error responses ([d128be6](https://github.com/arc-labs-ai/brain-db/commit/d128be63e521ff1d94444b62b18278fbc223e4e5))
* **admin:** surface partial per-shard failures on DELETE /v1/spaces (207 + errors) ([1f2611e](https://github.com/arc-labs-ai/brain-db/commit/1f2611ee091d2ca61d96c2e8586a9b8d11d4b442))
* **admin:** surface per-shard errors in GET /v1/workers instead of a silently-partial list ([54a10de](https://github.com/arc-labs-ai/brain-db/commit/54a10de1fdf8ae8345d3701bea14656910b16133))
* **auth:** re-check key revocation on live connections ([8072396](https://github.com/arc-labs-ai/brain-db/commit/80723967548d8fa4407895d898dc7437fff495a5))
* **backfill:** cancel pending runs, keep the id on partial submit, enforce submit idempotency ([838ea0b](https://github.com/arc-labs-ai/brain-db/commit/838ea0b7df82c2cd00b1a139a92c95b2e32c5a05))
* **backfill:** surface partial per-shard failures on cancel + status (207 + errors), like submit ([b2dd3d1](https://github.com/arc-labs-ai/brain-db/commit/b2dd3d1b2a1aa6110020a4798762e1a457aa29d8))
* **backfill:** surface per-shard errors on partial submit fan-out ([668c3de](https://github.com/arc-labs-ai/brain-db/commit/668c3dea930c90fb6b0f74b810346241346baa0c))
* **brain:** schema enforcement, extraction diagnosability, and tenant-scoped types ([fcf592d](https://github.com/arc-labs-ai/brain-db/commit/fcf592dc3b8da3077e90a36df2b9280a1127e433))
* **checkpoint:** stamp durable_lsn from redb-committed watermark, not the WAL tail ([339be90](https://github.com/arc-labs-ai/brain-db/commit/339be90cdb9974b9ea45b6fd13f1e9c62f5157d9))
* **ci:** check out the repo before the local setup-rust action ([3dac3ac](https://github.com/arc-labs-ai/brain-db/commit/3dac3ac444f0bd42a0115283bf52ae710d5262e0))
* **ci:** label the published images so they trace back to a commit ([17b7f83](https://github.com/arc-labs-ai/brain-db/commit/17b7f8335767f271ab86f8e4faa818a52146f35c))
* **ci:** repair the release pipeline and stop duplicate CI runs ([7860393](https://github.com/arc-labs-ai/brain-db/commit/786039328c58e12a155b0476464f5257f3261064))
* **ci:** stop the release workflow silently dropping the image coordinates ([edc6684](https://github.com/arc-labs-ai/brain-db/commit/edc66840202950be712301ce743aa98c92d1229a))
* **clippy:** clear doc_lazy_continuation warnings surfaced by CI ([16280c3](https://github.com/arc-labs-ai/brain-db/commit/16280c3ae1fa4a483126dcf2efb3a17868676ef3))
* **config:** rename stale cross_context to cross_session in docker.toml ([c2b7016](https://github.com/arc-labs-ai/brain-db/commit/c2b7016f19a470e664e1fcc11098ade5ea681134))
* **config:** trim admin-token gate; type-aware env coercion; validate cadences; redact secrets ([8dbc7d6](https://github.com/arc-labs-ai/brain-db/commit/8dbc7d641545ac1fd1779d96e84c1eed3bc84747))
* **conformance:** thread resolved_from through the merged ENTITY_GET golden ([4da31d0](https://github.com/arc-labs-ai/brain-db/commit/4da31d0abeda3a15e8e84889d52f9fdd0d57ec88))
* **core:** restore faithful MemoryId decode; drop reserved-bit masking ([b059835](https://github.com/arc-labs-ai/brain-db/commit/b059835552f452fd1baac4542fd0f85110efe466))
* **deps:** bump crossbeam-epoch to 0.9.20 for RUSTSEC-2026-0204 ([f64b782](https://github.com/arc-labs-ai/brain-db/commit/f64b782c9a30c8c0f99600816a3c451ba5341330))
* **deps:** upgrade rkyv 0.7 -&gt; 0.8.18 (RUSTSEC-2026-0235) ([3add439](https://github.com/arc-labs-ai/brain-db/commit/3add4398c3240913fdc2915ad1dfaac5b888c2b3))
* **deps:** upgrade rkyv 0.7 -&gt; 0.8.18 (RUSTSEC-2026-0235) ([ef74ed6](https://github.com/arc-labs-ai/brain-db/commit/ef74ed628c4a28f7a2bedb9af9c26165d7fd3a05))
* **docker:** bundle the embedding model so the image can actually start ([d50add3](https://github.com/arc-labs-ai/brain-db/commit/d50add342b0618c432a9cc2262f74a92e8e4c1b7))
* **docs:** clear rustdoc warnings (broken + private intra-doc links) ([4a5cfe7](https://github.com/arc-labs-ai/brain-db/commit/4a5cfe7bd8bd0c921bc4b60cab95c70bf46954c0))
* **entity:** re-key name/alias/trigram indexes on entity type change ([f424630](https://github.com/arc-labs-ai/brain-db/commit/f42463092d42f4aa7abee3194fd3bcb493435d5d))
* **extraction:** scope consolidation to tenant; stable cache key; unblock queue head-of-line ([8c38c53](https://github.com/arc-labs-ai/brain-db/commit/8c38c53e33f29a67b1867786cffd4e4da07ebb16))
* **extractor:** count LLM cost on failure; conservative missing-confidence; fold tier status ([9ef86ef](https://github.com/arc-labs-ai/brain-db/commit/9ef86ef718abaee97e2416b4323c7f388614377d))
* **extractors:** drop classifier spans that only restate their own type ([d0384aa](https://github.com/arc-labs-ai/brain-db/commit/d0384aa56b547f7bf27e9e360f350b7ee268666b))
* **extractors:** fold prompt context + tenant into the LLM cache key ([86bfb39](https://github.com/arc-labs-ai/brain-db/commit/86bfb3900224257a58a864d4c0eac1ccbe3a252a))
* **extract:** surface partial per-shard backfill failures (207 + errors) like the sibling handler ([abf90bd](https://github.com/arc-labs-ai/brain-db/commit/abf90bdb9bbd3d8905d3a50994f825f2c766d910))
* **forget:** converge recovery with live tombstone; reclaim text+artifact after grace ([40f7fdb](https://github.com/arc-labs-ai/brain-db/commit/40f7fdbdb0cea02376ea3b986b7c3e18a1387aa5))
* **forget:** strip STATEMENTS_BY_EVIDENCE rows on cascade + reclaim (was asymmetric with relations) ([0455b4d](https://github.com/arc-labs-ai/brain-db/commit/0455b4dd6d4c655080d0bfbad26af32fb678679e))
* **forget:** surface unimplemented cascade-revert instead of silently dropping ([f844603](https://github.com/arc-labs-ai/brain-db/commit/f84460382ad2d024901e038de4ec328af55ed8d6))
* **graph:** bind GRAPH_FETCH cursor to caller tenant to close a cross-tenant leak ([2b75bdf](https://github.com/arc-labs-ai/brain-db/commit/2b75bdfba2ab293ef82be49e5e80a060bad8e434))
* **graph:** content-dedup relation/statement apply (retry idempotency) ([68dfa04](https://github.com/arc-labs-ai/brain-db/commit/68dfa047af79d727a83f103357d66675c479e1b3))
* **graph:** tenant-scope the retriever anchor + emitted nodes; bound the walk ([0766943](https://github.com/arc-labs-ai/brain-db/commit/0766943a4b323f8cbf74d8ee21396921ffa158ec))
* **hardening:** single-source VECTOR_DIM; bound schema-filtered metric ([9daaca7](https://github.com/arc-labs-ai/brain-db/commit/9daaca740349c848d2a1b6c8d51aa85a93adde3e))
* **http:** return generic bodies for internal errors instead of leaking detail ([d55edea](https://github.com/arc-labs-ai/brain-db/commit/d55edea02ac4ed6ce7ec1be11a3a5b90f807152f))
* **index:** join the lexical indexers at shard teardown instead of detaching ([bee997f](https://github.com/arc-labs-ai/brain-db/commit/bee997f38fed12c82c2dce9b6b77d6682e27be53))
* **index:** replay post-snapshot forgets into recovered HNSW; widen statement-question search ([c7739ec](https://github.com/arc-labs-ai/brain-db/commit/c7739ec39159f09f2a42ccd9eb047d78dda1e4ec))
* **index:** widen entity/statement HNSW search under tombstone attrition ([5163cfd](https://github.com/arc-labs-ai/brain-db/commit/5163cfd573acd2fd9185e682acc7495c454457ae))
* **llm-cache:** sweep only truly-expired rows; count schema-retry tokens ([8d3437a](https://github.com/arc-labs-ai/brain-db/commit/8d3437af233a0d83b204079dc1e6641ed44320fb))
* **names:** unify name-length limits on code points, not bytes ([006a4e0](https://github.com/arc-labs-ai/brain-db/commit/006a4e0a9b9cc5ad0551c9b61b08180d7551284d))
* **ops:** SCHEMA_REPLACE enqueues the flag-sweep; direct sweep counts; backfill yields ([d93c5ac](https://github.com/arc-labs-ai/brain-db/commit/d93c5ac48713064c90baed7e0a751c76a2311f57))
* **ops:** scope the in-txn LINK/FORGET existence probe (close oracle) ([2b35edf](https://github.com/arc-labs-ai/brain-db/commit/2b35edf53cd9ee7940be8417643062b3a126d24d))
* **planner:** union deepening pass; report effective fusion k; drop dead branch; guard rerank len ([2239980](https://github.com/arc-labs-ai/brain-db/commit/22399803a7882fa3f966bf959d81c24ac7dd8721))
* **planner:** wall PLAN/REASON traversal seeds to the caller's tenant ([89b21a4](https://github.com/arc-labs-ai/brain-db/commit/89b21a4be0273d70cb4e54aeae2d92f7fda5c11f))
* **plugins:** enforce connector max_items and enricher batch ceiling ([7153530](https://github.com/arc-labs-ai/brain-db/commit/7153530041af2fb13df0efb872b9d3f39b36cb9f))
* **protocol:** close schema nesting-depth DoS; bound type names; mask MemoryId reserved; fix is_admin ([7130946](https://github.com/arc-labs-ai/brain-db/commit/713094663b93ddffbc4dd12c7a40d0216c0e91e3))
* **protocol:** use unwrap_or over map_or identity in the error-drift test (clippy -D warnings) ([1cc4a05](https://github.com/arc-labs-ai/brain-db/commit/1cc4a05570835ca48f13e7ceef96ec457ff13d68))
* **read:** fail-stop on an undecodable present statement row during pagination (invariant [#7](https://github.com/arc-labs-ai/brain-db/issues/7)) ([fdee2f6](https://github.com/arc-labs-ai/brain-db/commit/fdee2f6c9ca4470fdeede8299ffae32206dbc11b))
* **read:** fail-stop on undecodable present rows in the non-paged statement_list too (invariant [#7](https://github.com/arc-labs-ai/brain-db/issues/7)) ([4332a0c](https://github.com/arc-labs-ai/brain-db/commit/4332a0cbe6681af642758aa17f94fe249fc48e89))
* **read:** resume list pagination on an immutable id ordering (no mid-page gaps/dups) ([d5e26cf](https://github.com/arc-labs-ai/brain-db/commit/d5e26cfc91377d50cfad2d13365986b49c34a3e0))
* **read:** seek statement/relation pagination past the cursor in-store (page beyond 1000) ([dab5e78](https://github.com/arc-labs-ai/brain-db/commit/dab5e78d8a132d2b778df08bdce07b4ef771b7c3))
* **rebuild:** fail-stop tantivy live-swap on writer/quiesce/swap failure instead of silent loss ([075906c](https://github.com/arc-labs-ai/brain-db/commit/075906cd65b22ce47472339c332d5bda38f52ba0))
* **rebuild:** resume on first-quiesce failure too (was asymmetric with the second) ([19b7bbb](https://github.com/arc-labs-ai/brain-db/commit/19b7bbb8fd9bb5220e5b0d27d711827aa2615bf4))
* **recall:** bound cue-token resolution; scope slot-projection; align RYOW confidence ([5ca5572](https://github.com/arc-labs-ai/brain-db/commit/5ca55726697b06008ba465e38e99787a209b2779))
* **recall:** embed the HyPE answer-lead cue query-side (prefix parity) ([064415d](https://github.com/arc-labs-ai/brain-db/commit/064415da32000976351117e1dbe3c72d812f29e5))
* **recall:** lead with the unique exact-token lexical match on flat corpora ([b52d117](https://github.com/arc-labs-ai/brain-db/commit/b52d117fd32661cb1912a6280178312c769998c4))
* **recall:** thread planner-escalated ef into the HyPE + question-bridge probes ([6c8d915](https://github.com/arc-labs-ai/brain-db/commit/6c8d9157a309a589cd55de40b458edca8b2162a8))
* **recall:** wall the trace surface to the caller scope ([0ad647f](https://github.com/arc-labs-ai/brain-db/commit/0ad647f0fd97367e9ab5e3b91095a4949ff1d9cb))
* **recovery:** grow the arena on demand during WAL replay ([b5e283f](https://github.com/arc-labs-ai/brain-db/commit/b5e283fd45ee992ce4f03863170badb32d3791ef))
* **recovery:** unify last-segment corruption handling; never silently drop survivors ([ef03e6a](https://github.com/arc-labs-ai/brain-db/commit/ef03e6a2ca8f49391dbafbd272ef8fffceba0d77))
* **release:** simple release-type for the workspace + silence Node 20 warnings ([5ecdd3b](https://github.com/arc-labs-ai/brain-db/commit/5ecdd3be6e4d8d4119c5d7e70d4cbfbe51ffc95e))
* repair the two build breaks CI never reached ([6e41d01](https://github.com/arc-labs-ai/brain-db/commit/6e41d01039bb7520ef7117ced47fc888303ef829))
* **rerank:** clamp over-long query; guard non-finite logits; pad from config ([62ee127](https://github.com/arc-labs-ai/brain-db/commit/62ee1273d3312fb92d058b97a56f8ed6ceddac25))
* **rerank:** truncate the passage, not the query (OnlySecond) ([f3688e2](https://github.com/arc-labs-ai/brain-db/commit/f3688e285d87cc2834d286abd788abf9286cbd20))
* resolve live vectors from redb, not the recovery-only arena ([8ccb18a](https://github.com/arc-labs-ai/brain-db/commit/8ccb18a94820fa6f9cbb50a1af2bdb748813995d))
* **resolver:** embed explicit entity creates + scope-filter tier-3 ([2f1db44](https://github.com/arc-labs-ai/brain-db/commit/2f1db44b933074a99c9a2f62f6ae6314630a7ab6))
* **resolver:** over-fetch entity-HNSW pool before scope+type filter ([bfa58ca](https://github.com/arc-labs-ai/brain-db/commit/bfa58cad2c68c23e8177dbd7850c5884b7a597f4))
* **resolver:** tier-3 embedding requires lexical corroboration ([416243f](https://github.com/arc-labs-ai/brain-db/commit/416243f9b906315ede38d2b09c19a9cc2094c54e))
* **resolver:** tier-3 filters scope+type under one txn (not per-hit) ([0ccf77c](https://github.com/arc-labs-ai/brain-db/commit/0ccf77c0f3ef81cb27e1737d4ef7245394e6443c))
* **resolver:** wire tier-3 embedding + tier-5 create-fallback (§11/03) ([446e27d](https://github.com/arc-labs-ai/brain-db/commit/446e27d8368fc08c68f22c549667e052fc5fe2da))
* **retrieval:** MMR relevance uses the rerank blend; recency sized to fusion k ([9ac30c5](https://github.com/arc-labs-ai/brain-db/commit/9ac30c58a4e6ee5d379ec66766cac14e0c23bd7c))
* **schema:** bind schema ops to the caller namespace ([54703f3](https://github.com/arc-labs-ai/brain-db/commit/54703f3d57da820c0a087b85131357a997fb29c1))
* **schema:** bind SCHEMA_VALIDATE to the caller namespace ([0b37988](https://github.com/arc-labs-ai/brain-db/commit/0b3798859e5c0bb9d9adfaabcc2ce666c0a948c4))
* **schema:** DSL name-length error messages say bytes, not chars ([58870aa](https://github.com/arc-labs-ai/brain-db/commit/58870aa3ab1427055de7a591e607a4bc30c35f9b))
* **schema:** enforce a declared enum object as a closed vocabulary ([424c5ba](https://github.com/arc-labs-ai/brain-db/commit/424c5ba2e108a43f34ad143bc3ab6f986e6fb29b))
* **schema:** guard schema-parser nesting depth (DoS) ([ddce296](https://github.com/arc-labs-ai/brain-db/commit/ddce2960f29b19aa661047d052266a1eda702013))
* **schema:** make SCHEMA_REPLACE idempotent (invariant [#5](https://github.com/arc-labs-ai/brain-db/issues/5)) ([b42999b](https://github.com/arc-labs-ai/brain-db/commit/b42999b7b0ff8647139651e8bc44ccff25a741d0))
* **schema:** make SCHEMA_UPLOAD additive in storage, not just in effect ([2f0c7fc](https://github.com/arc-labs-ai/brain-db/commit/2f0c7fc4fb5a7eb9910ae13b59ca5535b1c36b00))
* **schema:** return the merged schema from SCHEMA_GET, rendered as DSL ([4381321](https://github.com/arc-labs-ai/brain-db/commit/4381321f3eb16f5c8fcf6d93906631a320b6db65))
* **schema:** route SCHEMA_REPLACE / SCHEMA_DROP through the WAL ([d5d7ac1](https://github.com/arc-labs-ai/brain-db/commit/d5d7ac1c159761c7891384a422e3c1d17245d7fe))
* **security:** enforce tenant space walls on FORGET/LINK/GRAPH_FETCH ([2316dd7](https://github.com/arc-labs-ai/brain-db/commit/2316dd73c4f42d8d39d899cb3d9645a465e6267e))
* **server:** fail-fast on shard WAL-init failure; skip orphan-txn sweep when no txn opened ([9ce8dda](https://github.com/arc-labs-ai/brain-db/commit/9ce8dda74ebfbe68f5483547485085b120bd269b))
* **server:** free subscription slot on every task exit; stream-bound chunked bodies ([974c9a6](https://github.com/arc-labs-ai/brain-db/commit/974c9a6286a1b0974db8cf1b993964cc6d8f5529))
* **shard:** cancel WAL-drain/fanout before wal.take() (shutdown panic) ([73c3f23](https://github.com/arc-labs-ai/brain-db/commit/73c3f235ca4c92f05781d2b5de5e817e81fcc459))
* **shard:** register EntityGc and StaleExtractionDetector workers at spawn ([d1b8b42](https://github.com/arc-labs-ai/brain-db/commit/d1b8b422a6c56b1e3dc515916f11687639ebb57b))
* **shutdown:** drain shards within budget by cancelling detached tasks ([890ec47](https://github.com/arc-labs-ai/brain-db/commit/890ec472a9bdc747f733479c214c25419688f8e2))
* **snapshot:** stop backup destruction on restart + WAL-retention data loss ([6a8ed8a](https://github.com/arc-labs-ai/brain-db/commit/6a8ed8a359f1814a5c9fecfca7e3980f192676b0))
* **statement:** enforce Event validity invariant; contradiction overlap; arrival extracted_at; event-time age_bound ([2de9dcd](https://github.com/arc-labs-ai/brain-db/commit/2de9dcd1a00125795fcee518769702b07bc293fc))
* **subscribe:** honor include_history instead of silently ignoring it ([00d0042](https://github.com/arc-labs-ai/brain-db/commit/00d0042e7fd0611bbd49356cceef90e80202356b))
* **sweep:** strip all secondary indexes when sweeping superseded statements (no orphans) ([5fabd3e](https://github.com/arc-labs-ai/brain-db/commit/5fabd3eebcdb01aad0590af5a228024446222280))
* **tantivy:** crash-safe rebuild swap; consistent bucketing; hard-forget purge ([98f85d0](https://github.com/arc-labs-ai/brain-db/commit/98f85d0a6c60b3fe0cf01d2514085de1ac25c0ee))
* **temporal:** honor as-of over superseded/tombstoned rows; default valid_from; decay to salience_floor ([c15b578](https://github.com/arc-labs-ai/brain-db/commit/c15b5785750bf3f6b0232e1fa9eeff1c81197aef))
* **tenant:** wall typed-graph mutations and txn-commit to the caller scope ([820f2cf](https://github.com/arc-labs-ai/brain-db/commit/820f2cf6a95f18125c57e6c000fdb2e524848200))
* **txn,forget:** enforce txn connection ownership; clean up forget orphans ([a88458f](https://github.com/arc-labs-ai/brain-db/commit/a88458fd7290c931f5f0cf0bbcbf9ee631478361))
* **txn:** evict per-connection txn-&gt;shard routing entries on commit/abort ([d6abcb1](https://github.com/arc-labs-ai/brain-db/commit/d6abcb120b9cb5857a7d9362cec3f0bfd70f90ef))
* **txn:** evict routes only on confirmed terminal + bound the active routing tier ([4287f6b](https://github.com/arc-labs-ai/brain-db/commit/4287f6b8b74bb46b7aeb6ac18116a3a4eb9c1ed8))
* **txn:** pin delegated txn commit/abort to the shard TXN_BEGIN landed on ([b7503a4](https://github.com/arc-labs-ai/brain-db/commit/b7503a494376633fc10c89b40e6290a77ce888a4))
* **txn:** reject new begins at the active-route cap instead of evicting a live txn route ([ada9546](https://github.com/arc-labs-ai/brain-db/commit/ada954643ea8b0322ad4f2e20fbddf423e6b367d))
* **wal:** make segment rollover race-free under concurrent append ([f5f592c](https://github.com/arc-labs-ai/brain-db/commit/f5f592c6ef11284668ebe98851bcd4a6bb7c686f))
* **wal:** truncate to the recovered tail on reopen; bound dangling-txn buffer ([82d32c2](https://github.com/arc-labs-ai/brain-db/commit/82d32c28459bd2e004f052464c635f9c3022435b))
* **workers:** explicit C0 control guard; surface paused; render worker health metrics; last_run on attempt ([dc3c3ca](https://github.com/arc-labs-ai/brain-db/commit/dc3c3cac9d9d5a508ec83242fbedfcd87968f409))
* **workers:** extractor candidate sort must be a total order (was crashing the shard) ([e51ccce](https://github.com/arc-labs-ai/brain-db/commit/e51ccce87ab815805a62b15936716c6479e8d7a6))
* **workers:** idempotent access_boost; confidence_sweep cursor ([43e26e2](https://github.com/arc-labs-ai/brain-db/commit/43e26e27fd593495276099657f49732c2d827b2a))
* **workers:** isolate worker-cycle panics from the scheduler and shutdown ([0ca757b](https://github.com/arc-labs-ai/brain-db/commit/0ca757b03034064f716397191c9fcc8cdbfeabc6))
* **workers:** submit similarity edges in the memories' real scope ([2de2eb0](https://github.com/arc-labs-ai/brain-db/commit/2de2eb0b1286d1568862aeae82b2edc435f333c2))
* **write:** persist a dateless Event instead of rejecting it ([39baeec](https://github.com/arc-labs-ai/brain-db/commit/39baeec6033c551baeac4968e76209c67589ee9c))


### Performance

* **entity:** add a (scope,type)-keyed index for capped ENTITY_LIST ([fe71c2d](https://github.com/arc-labs-ai/brain-db/commit/fe71c2d412e228342f82aa1a11048243b6fe21a4))
* **index:** run tantivy writer work off the shard reactor ([751077c](https://github.com/arc-labs-ai/brain-db/commit/751077c3372f2ac2b2597bfabaf7948bdd591ce3))
* **read:** resolve stored vectors by id and skip redundant tantivy reloads ([d628c0d](https://github.com/arc-labs-ai/brain-db/commit/d628c0de8eb9a70af4982d431932c199209222e3))
* **workers:** run statement embedding off the shard reactor ([580f379](https://github.com/arc-labs-ai/brain-db/commit/580f37932c1d506a8f33f0061abaa7097171f209))


### Refactoring

* **backfill:** home the resumable BackfillWorker on the HTTP admin plane ([b298e80](https://github.com/arc-labs-ai/brain-db/commit/b298e80049b4606bd50d258874a6da041e820e97))
* **config:** move 4 bespoke BRAIN_* retrieval knobs into [retrieval] TOML ([dcf147e](https://github.com/arc-labs-ai/brain-db/commit/dcf147e9a596e5d72afa3a472eb0f4a85e0df81f))
* **extractors:** remove the inert per-tier extractor gate (C0) ([5fc6f35](https://github.com/arc-labs-ai/brain-db/commit/5fc6f3576517ea187fe766c6a79fd1b921a171e1))
* **metadata:** delete dead TieredSupersedeDecider cluster ([cffdacf](https://github.com/arc-labs-ai/brain-db/commit/cffdacf528fa9db56a177e8efd8de9513eccad76))


### Chores

* re-cut 0.1.0 as the first proper release ([349e589](https://github.com/arc-labs-ai/brain-db/commit/349e589c8e397a61859c1e44fd3b2354bbf4e7b6))
* **release:** re-cut 0.1.0 with a working image ([3f41396](https://github.com/arc-labs-ai/brain-db/commit/3f41396c341d8e71720ebe1d84be86d8496700af))

## 0.1.0 (2026-10-06)


### Features

* **admin:** deployment-wide (cross-shard) audit query + export ([17fee77](https://github.com/arc-labs-ai/brain-db/commit/17fee77252dc77af68f02d3b80597b952c613020))
* **admin:** live config reload + log-level set on the admin plane ([e157ea8](https://github.com/arc-labs-ai/brain-db/commit/e157ea8ed14a2e390da6200c5745fb1c223ac646))
* **admin:** on-demand rebuild for every redb-authoritative HNSW index ([1e39ec8](https://github.com/arc-labs-ai/brain-db/commit/1e39ec8d5ba4ee475a4d0b46cfe9c32b3fd93741))
* **admin:** tantivy reindex targets for /v1/rebuild (requires restart) ([95a0d31](https://github.com/arc-labs-ai/brain-db/commit/95a0d312411f7ac58b6a7e5276ed01617ea1f5c6))
* **admin:** wire audit query + export endpoints over the historical audit tables ([a967d2c](https://github.com/arc-labs-ai/brain-db/commit/a967d2c7ec5b3998ff82086d66caac2532ddde38))
* **admin:** wire DELETE /v1/spaces/{id} to the existing space cascade-delete ([7b7e233](https://github.com/arc-labs-ai/brain-db/commit/7b7e233b01c845e3b5e918b7f3a6ecb7b45650a3))
* **audit:** emit per-call extraction audit rows; sweep the historical audit tables ([c490408](https://github.com/arc-labs-ai/brain-db/commit/c49040840174a4c2a578c0c26eb6385b4c85480c))
* **audit:** log cross-type exact-reuse resolutions (last derivation gap) ([3f238dc](https://github.com/arc-labs-ai/brain-db/commit/3f238dc0d1ce90b44ae012ca57049a42142bba51))
* **audit:** log per-mention entity-resolution derivations from the extractor ([10c97f6](https://github.com/arc-labs-ai/brain-db/commit/10c97f6b7f71c63919988fffa2a60765fe1ce43e))
* **backfill:** wire the resumable BackfillWorker to ADMIN_BACKFILL/CANCEL ([2348812](https://github.com/arc-labs-ai/brain-db/commit/2348812ba2642e51e69afdbdaafb0709d1c07977))
* **diagnostics:** populate pending_requests and in_memory_state_summary in debug-snapshot ([1cbb0a3](https://github.com/arc-labs-ai/brain-db/commit/1cbb0a3516c7730bdf06d101ab1f88d0be7aab96))
* **entity:** implement merge re-targeting, read redirect, and precise unmerge ([fa69ef0](https://github.com/arc-labs-ai/brain-db/commit/fa69ef0287fafcbfbc1fdb1d95b53f10d51f47dd))
* **entity:** surface the merge-redirect chain in ENTITY_GET (resolved_from) ([eb57e0e](https://github.com/arc-labs-ai/brain-db/commit/eb57e0e6bfda753709b8c9b47aa65bfa5a563b83))
* fixed corpos fixes [#2](https://github.com/arc-labs-ai/brain-db/issues/2) ([e67e545](https://github.com/arc-labs-ai/brain-db/commit/e67e5457d20f9854b6239e326f62f8c78a76ff1a))
* fixed corpos fixes [#3](https://github.com/arc-labs-ai/brain-db/issues/3) ([eb81e7b](https://github.com/arc-labs-ai/brain-db/commit/eb81e7b1e356925c7d52c9d2b96f7fca49d7e675))
* fixed corpos fixes [#4](https://github.com/arc-labs-ai/brain-db/issues/4) ([22bc6a9](https://github.com/arc-labs-ai/brain-db/commit/22bc6a967fa9f07158adbf5ed621fb1b7a2dd924))
* fixed corpos fixes [#5](https://github.com/arc-labs-ai/brain-db/issues/5) ([64ec488](https://github.com/arc-labs-ai/brain-db/commit/64ec4886adcf994151c28869a6a3e664ef35c143))
* fixed release cycle package dependency ([de79988](https://github.com/arc-labs-ai/brain-db/commit/de799886e134998fc6ae9bf28b5355f6b129e257))
* **forget:** soft-cascade revert via additive undo-log ([b083c58](https://github.com/arc-labs-ai/brain-db/commit/b083c5892e7a36e27cec3762965622f8f8cc209b))
* **forget:** wire the admin restore trigger for soft-cascade revert (WAL-durable) ([cde7609](https://github.com/arc-labs-ai/brain-db/commit/cde7609c50bebf3d22da03ca97ecc91ce47a79a4))
* made accuracy improvement ([dad129d](https://github.com/arc-labs-ai/brain-db/commit/dad129d52ff7f2f40411ed365b744568625438a4))
* made accuracy improvement ([31166ca](https://github.com/arc-labs-ai/brain-db/commit/31166ca4e392466fedad245d014daa77b5eea849))
* **metrics:** emit retriever_* and query_* metric families ([ce5e478](https://github.com/arc-labs-ai/brain-db/commit/ce5e47804b78d52f880a5c2dc203f2c9be0b94d0))
* namespace-wide RECALL, retention TTL, statement-history pagination, precision infra ([2f36137](https://github.com/arc-labs-ai/brain-db/commit/2f36137a62998223785a9cb2763656abe4f7b10d))
* **read:** cursor pagination for entity/statement/relation list ops ([0ad6cab](https://github.com/arc-labs-ai/brain-db/commit/0ad6cabdbfae5843be224fdc6c2f3bbd45cd312e))
* **rebuild:** live-swap tantivy reindex via quiesce → rebuild → swap ([720619c](https://github.com/arc-labs-ai/brain-db/commit/720619c552c57323da397f4cba84addcf0bb56be))
* **schema:** SCHEMA_DROP opcode to narrow a declaration without full replace ([ee71f95](https://github.com/arc-labs-ai/brain-db/commit/ee71f9569c54d5730792bacc7b1cda3af9461fc0))
* **txn:** thread act_as through transactions for delegated writes ([626623a](https://github.com/arc-labs-ai/brain-db/commit/626623aa94bfabb55f7837f0bf31216abedc9ea8))
* **workers:** implement EntityGc inbound-reference counting + sweep ([b45e8dd](https://github.com/arc-labs-ai/brain-db/commit/b45e8dde48384c4df55fb096cfcf3f7664746930))
* **workers:** reclaim coined predicates nothing references any more ([826e4f3](https://github.com/arc-labs-ai/brain-db/commit/826e4f326dd202994a61541bf65ba2ba535276f1))
* **workers:** track worker-cycle panics in a distinct panics_total metric ([d33a54c](https://github.com/arc-labs-ai/brain-db/commit/d33a54c82b0f4bc13976c01c777250e3ae688f9b))


### Bug Fixes

* **admin:** bound api-keys body; stop internal-detail leaks in error responses ([d128be6](https://github.com/arc-labs-ai/brain-db/commit/d128be63e521ff1d94444b62b18278fbc223e4e5))
* **admin:** surface partial per-shard failures on DELETE /v1/spaces (207 + errors) ([1f2611e](https://github.com/arc-labs-ai/brain-db/commit/1f2611ee091d2ca61d96c2e8586a9b8d11d4b442))
* **admin:** surface per-shard errors in GET /v1/workers instead of a silently-partial list ([54a10de](https://github.com/arc-labs-ai/brain-db/commit/54a10de1fdf8ae8345d3701bea14656910b16133))
* **auth:** re-check key revocation on live connections ([8072396](https://github.com/arc-labs-ai/brain-db/commit/80723967548d8fa4407895d898dc7437fff495a5))
* **backfill:** cancel pending runs, keep the id on partial submit, enforce submit idempotency ([838ea0b](https://github.com/arc-labs-ai/brain-db/commit/838ea0b7df82c2cd00b1a139a92c95b2e32c5a05))
* **backfill:** surface partial per-shard failures on cancel + status (207 + errors), like submit ([b2dd3d1](https://github.com/arc-labs-ai/brain-db/commit/b2dd3d1b2a1aa6110020a4798762e1a457aa29d8))
* **backfill:** surface per-shard errors on partial submit fan-out ([668c3de](https://github.com/arc-labs-ai/brain-db/commit/668c3dea930c90fb6b0f74b810346241346baa0c))
* **brain:** schema enforcement, extraction diagnosability, and tenant-scoped types ([fcf592d](https://github.com/arc-labs-ai/brain-db/commit/fcf592dc3b8da3077e90a36df2b9280a1127e433))
* **checkpoint:** stamp durable_lsn from redb-committed watermark, not the WAL tail ([339be90](https://github.com/arc-labs-ai/brain-db/commit/339be90cdb9974b9ea45b6fd13f1e9c62f5157d9))
* **ci:** check out the repo before the local setup-rust action ([3dac3ac](https://github.com/arc-labs-ai/brain-db/commit/3dac3ac444f0bd42a0115283bf52ae710d5262e0))
* **clippy:** clear doc_lazy_continuation warnings surfaced by CI ([16280c3](https://github.com/arc-labs-ai/brain-db/commit/16280c3ae1fa4a483126dcf2efb3a17868676ef3))
* **config:** rename stale cross_context to cross_session in docker.toml ([c2b7016](https://github.com/arc-labs-ai/brain-db/commit/c2b7016f19a470e664e1fcc11098ade5ea681134))
* **config:** trim admin-token gate; type-aware env coercion; validate cadences; redact secrets ([8dbc7d6](https://github.com/arc-labs-ai/brain-db/commit/8dbc7d641545ac1fd1779d96e84c1eed3bc84747))
* **conformance:** thread resolved_from through the merged ENTITY_GET golden ([4da31d0](https://github.com/arc-labs-ai/brain-db/commit/4da31d0abeda3a15e8e84889d52f9fdd0d57ec88))
* **core:** restore faithful MemoryId decode; drop reserved-bit masking ([b059835](https://github.com/arc-labs-ai/brain-db/commit/b059835552f452fd1baac4542fd0f85110efe466))
* **deps:** bump crossbeam-epoch to 0.9.20 for RUSTSEC-2026-0204 ([f64b782](https://github.com/arc-labs-ai/brain-db/commit/f64b782c9a30c8c0f99600816a3c451ba5341330))
* **deps:** upgrade rkyv 0.7 -&gt; 0.8.18 (RUSTSEC-2026-0235) ([3add439](https://github.com/arc-labs-ai/brain-db/commit/3add4398c3240913fdc2915ad1dfaac5b888c2b3))
* **deps:** upgrade rkyv 0.7 -&gt; 0.8.18 (RUSTSEC-2026-0235) ([ef74ed6](https://github.com/arc-labs-ai/brain-db/commit/ef74ed628c4a28f7a2bedb9af9c26165d7fd3a05))
* **docs:** clear rustdoc warnings (broken + private intra-doc links) ([4a5cfe7](https://github.com/arc-labs-ai/brain-db/commit/4a5cfe7bd8bd0c921bc4b60cab95c70bf46954c0))
* **entity:** re-key name/alias/trigram indexes on entity type change ([f424630](https://github.com/arc-labs-ai/brain-db/commit/f42463092d42f4aa7abee3194fd3bcb493435d5d))
* **extraction:** scope consolidation to tenant; stable cache key; unblock queue head-of-line ([8c38c53](https://github.com/arc-labs-ai/brain-db/commit/8c38c53e33f29a67b1867786cffd4e4da07ebb16))
* **extractor:** count LLM cost on failure; conservative missing-confidence; fold tier status ([9ef86ef](https://github.com/arc-labs-ai/brain-db/commit/9ef86ef718abaee97e2416b4323c7f388614377d))
* **extractors:** drop classifier spans that only restate their own type ([d0384aa](https://github.com/arc-labs-ai/brain-db/commit/d0384aa56b547f7bf27e9e360f350b7ee268666b))
* **extractors:** fold prompt context + tenant into the LLM cache key ([86bfb39](https://github.com/arc-labs-ai/brain-db/commit/86bfb3900224257a58a864d4c0eac1ccbe3a252a))
* **extract:** surface partial per-shard backfill failures (207 + errors) like the sibling handler ([abf90bd](https://github.com/arc-labs-ai/brain-db/commit/abf90bdb9bbd3d8905d3a50994f825f2c766d910))
* **forget:** converge recovery with live tombstone; reclaim text+artifact after grace ([40f7fdb](https://github.com/arc-labs-ai/brain-db/commit/40f7fdbdb0cea02376ea3b986b7c3e18a1387aa5))
* **forget:** strip STATEMENTS_BY_EVIDENCE rows on cascade + reclaim (was asymmetric with relations) ([0455b4d](https://github.com/arc-labs-ai/brain-db/commit/0455b4dd6d4c655080d0bfbad26af32fb678679e))
* **forget:** surface unimplemented cascade-revert instead of silently dropping ([f844603](https://github.com/arc-labs-ai/brain-db/commit/f84460382ad2d024901e038de4ec328af55ed8d6))
* **graph:** bind GRAPH_FETCH cursor to caller tenant to close a cross-tenant leak ([2b75bdf](https://github.com/arc-labs-ai/brain-db/commit/2b75bdfba2ab293ef82be49e5e80a060bad8e434))
* **graph:** content-dedup relation/statement apply (retry idempotency) ([68dfa04](https://github.com/arc-labs-ai/brain-db/commit/68dfa047af79d727a83f103357d66675c479e1b3))
* **graph:** tenant-scope the retriever anchor + emitted nodes; bound the walk ([0766943](https://github.com/arc-labs-ai/brain-db/commit/0766943a4b323f8cbf74d8ee21396921ffa158ec))
* **hardening:** single-source VECTOR_DIM; bound schema-filtered metric ([9daaca7](https://github.com/arc-labs-ai/brain-db/commit/9daaca740349c848d2a1b6c8d51aa85a93adde3e))
* **http:** return generic bodies for internal errors instead of leaking detail ([d55edea](https://github.com/arc-labs-ai/brain-db/commit/d55edea02ac4ed6ce7ec1be11a3a5b90f807152f))
* **index:** join the lexical indexers at shard teardown instead of detaching ([bee997f](https://github.com/arc-labs-ai/brain-db/commit/bee997f38fed12c82c2dce9b6b77d6682e27be53))
* **index:** replay post-snapshot forgets into recovered HNSW; widen statement-question search ([c7739ec](https://github.com/arc-labs-ai/brain-db/commit/c7739ec39159f09f2a42ccd9eb047d78dda1e4ec))
* **index:** widen entity/statement HNSW search under tombstone attrition ([5163cfd](https://github.com/arc-labs-ai/brain-db/commit/5163cfd573acd2fd9185e682acc7495c454457ae))
* **llm-cache:** sweep only truly-expired rows; count schema-retry tokens ([8d3437a](https://github.com/arc-labs-ai/brain-db/commit/8d3437af233a0d83b204079dc1e6641ed44320fb))
* **names:** unify name-length limits on code points, not bytes ([006a4e0](https://github.com/arc-labs-ai/brain-db/commit/006a4e0a9b9cc5ad0551c9b61b08180d7551284d))
* **ops:** SCHEMA_REPLACE enqueues the flag-sweep; direct sweep counts; backfill yields ([d93c5ac](https://github.com/arc-labs-ai/brain-db/commit/d93c5ac48713064c90baed7e0a751c76a2311f57))
* **ops:** scope the in-txn LINK/FORGET existence probe (close oracle) ([2b35edf](https://github.com/arc-labs-ai/brain-db/commit/2b35edf53cd9ee7940be8417643062b3a126d24d))
* **planner:** union deepening pass; report effective fusion k; drop dead branch; guard rerank len ([2239980](https://github.com/arc-labs-ai/brain-db/commit/22399803a7882fa3f966bf959d81c24ac7dd8721))
* **planner:** wall PLAN/REASON traversal seeds to the caller's tenant ([89b21a4](https://github.com/arc-labs-ai/brain-db/commit/89b21a4be0273d70cb4e54aeae2d92f7fda5c11f))
* **plugins:** enforce connector max_items and enricher batch ceiling ([7153530](https://github.com/arc-labs-ai/brain-db/commit/7153530041af2fb13df0efb872b9d3f39b36cb9f))
* **protocol:** close schema nesting-depth DoS; bound type names; mask MemoryId reserved; fix is_admin ([7130946](https://github.com/arc-labs-ai/brain-db/commit/713094663b93ddffbc4dd12c7a40d0216c0e91e3))
* **protocol:** use unwrap_or over map_or identity in the error-drift test (clippy -D warnings) ([1cc4a05](https://github.com/arc-labs-ai/brain-db/commit/1cc4a05570835ca48f13e7ceef96ec457ff13d68))
* **read:** fail-stop on an undecodable present statement row during pagination (invariant [#7](https://github.com/arc-labs-ai/brain-db/issues/7)) ([fdee2f6](https://github.com/arc-labs-ai/brain-db/commit/fdee2f6c9ca4470fdeede8299ffae32206dbc11b))
* **read:** fail-stop on undecodable present rows in the non-paged statement_list too (invariant [#7](https://github.com/arc-labs-ai/brain-db/issues/7)) ([4332a0c](https://github.com/arc-labs-ai/brain-db/commit/4332a0cbe6681af642758aa17f94fe249fc48e89))
* **read:** resume list pagination on an immutable id ordering (no mid-page gaps/dups) ([d5e26cf](https://github.com/arc-labs-ai/brain-db/commit/d5e26cfc91377d50cfad2d13365986b49c34a3e0))
* **read:** seek statement/relation pagination past the cursor in-store (page beyond 1000) ([dab5e78](https://github.com/arc-labs-ai/brain-db/commit/dab5e78d8a132d2b778df08bdce07b4ef771b7c3))
* **rebuild:** fail-stop tantivy live-swap on writer/quiesce/swap failure instead of silent loss ([075906c](https://github.com/arc-labs-ai/brain-db/commit/075906cd65b22ce47472339c332d5bda38f52ba0))
* **rebuild:** resume on first-quiesce failure too (was asymmetric with the second) ([19b7bbb](https://github.com/arc-labs-ai/brain-db/commit/19b7bbb8fd9bb5220e5b0d27d711827aa2615bf4))
* **recall:** bound cue-token resolution; scope slot-projection; align RYOW confidence ([5ca5572](https://github.com/arc-labs-ai/brain-db/commit/5ca55726697b06008ba465e38e99787a209b2779))
* **recall:** embed the HyPE answer-lead cue query-side (prefix parity) ([064415d](https://github.com/arc-labs-ai/brain-db/commit/064415da32000976351117e1dbe3c72d812f29e5))
* **recall:** lead with the unique exact-token lexical match on flat corpora ([b52d117](https://github.com/arc-labs-ai/brain-db/commit/b52d117fd32661cb1912a6280178312c769998c4))
* **recall:** thread planner-escalated ef into the HyPE + question-bridge probes ([6c8d915](https://github.com/arc-labs-ai/brain-db/commit/6c8d9157a309a589cd55de40b458edca8b2162a8))
* **recall:** wall the trace surface to the caller scope ([0ad647f](https://github.com/arc-labs-ai/brain-db/commit/0ad647f0fd97367e9ab5e3b91095a4949ff1d9cb))
* **recovery:** grow the arena on demand during WAL replay ([b5e283f](https://github.com/arc-labs-ai/brain-db/commit/b5e283fd45ee992ce4f03863170badb32d3791ef))
* **recovery:** unify last-segment corruption handling; never silently drop survivors ([ef03e6a](https://github.com/arc-labs-ai/brain-db/commit/ef03e6a2ca8f49391dbafbd272ef8fffceba0d77))
* **release:** simple release-type for the workspace + silence Node 20 warnings ([5ecdd3b](https://github.com/arc-labs-ai/brain-db/commit/5ecdd3be6e4d8d4119c5d7e70d4cbfbe51ffc95e))
* repair the two build breaks CI never reached ([6e41d01](https://github.com/arc-labs-ai/brain-db/commit/6e41d01039bb7520ef7117ced47fc888303ef829))
* **rerank:** clamp over-long query; guard non-finite logits; pad from config ([62ee127](https://github.com/arc-labs-ai/brain-db/commit/62ee1273d3312fb92d058b97a56f8ed6ceddac25))
* **rerank:** truncate the passage, not the query (OnlySecond) ([f3688e2](https://github.com/arc-labs-ai/brain-db/commit/f3688e285d87cc2834d286abd788abf9286cbd20))
* resolve live vectors from redb, not the recovery-only arena ([8ccb18a](https://github.com/arc-labs-ai/brain-db/commit/8ccb18a94820fa6f9cbb50a1af2bdb748813995d))
* **resolver:** embed explicit entity creates + scope-filter tier-3 ([2f1db44](https://github.com/arc-labs-ai/brain-db/commit/2f1db44b933074a99c9a2f62f6ae6314630a7ab6))
* **resolver:** over-fetch entity-HNSW pool before scope+type filter ([bfa58ca](https://github.com/arc-labs-ai/brain-db/commit/bfa58cad2c68c23e8177dbd7850c5884b7a597f4))
* **resolver:** tier-3 embedding requires lexical corroboration ([416243f](https://github.com/arc-labs-ai/brain-db/commit/416243f9b906315ede38d2b09c19a9cc2094c54e))
* **resolver:** tier-3 filters scope+type under one txn (not per-hit) ([0ccf77c](https://github.com/arc-labs-ai/brain-db/commit/0ccf77c0f3ef81cb27e1737d4ef7245394e6443c))
* **resolver:** wire tier-3 embedding + tier-5 create-fallback (§11/03) ([446e27d](https://github.com/arc-labs-ai/brain-db/commit/446e27d8368fc08c68f22c549667e052fc5fe2da))
* **retrieval:** MMR relevance uses the rerank blend; recency sized to fusion k ([9ac30c5](https://github.com/arc-labs-ai/brain-db/commit/9ac30c58a4e6ee5d379ec66766cac14e0c23bd7c))
* **schema:** bind schema ops to the caller namespace ([54703f3](https://github.com/arc-labs-ai/brain-db/commit/54703f3d57da820c0a087b85131357a997fb29c1))
* **schema:** bind SCHEMA_VALIDATE to the caller namespace ([0b37988](https://github.com/arc-labs-ai/brain-db/commit/0b3798859e5c0bb9d9adfaabcc2ce666c0a948c4))
* **schema:** DSL name-length error messages say bytes, not chars ([58870aa](https://github.com/arc-labs-ai/brain-db/commit/58870aa3ab1427055de7a591e607a4bc30c35f9b))
* **schema:** enforce a declared enum object as a closed vocabulary ([424c5ba](https://github.com/arc-labs-ai/brain-db/commit/424c5ba2e108a43f34ad143bc3ab6f986e6fb29b))
* **schema:** guard schema-parser nesting depth (DoS) ([ddce296](https://github.com/arc-labs-ai/brain-db/commit/ddce2960f29b19aa661047d052266a1eda702013))
* **schema:** make SCHEMA_REPLACE idempotent (invariant [#5](https://github.com/arc-labs-ai/brain-db/issues/5)) ([b42999b](https://github.com/arc-labs-ai/brain-db/commit/b42999b7b0ff8647139651e8bc44ccff25a741d0))
* **schema:** make SCHEMA_UPLOAD additive in storage, not just in effect ([2f0c7fc](https://github.com/arc-labs-ai/brain-db/commit/2f0c7fc4fb5a7eb9910ae13b59ca5535b1c36b00))
* **schema:** return the merged schema from SCHEMA_GET, rendered as DSL ([4381321](https://github.com/arc-labs-ai/brain-db/commit/4381321f3eb16f5c8fcf6d93906631a320b6db65))
* **schema:** route SCHEMA_REPLACE / SCHEMA_DROP through the WAL ([d5d7ac1](https://github.com/arc-labs-ai/brain-db/commit/d5d7ac1c159761c7891384a422e3c1d17245d7fe))
* **security:** enforce tenant space walls on FORGET/LINK/GRAPH_FETCH ([2316dd7](https://github.com/arc-labs-ai/brain-db/commit/2316dd73c4f42d8d39d899cb3d9645a465e6267e))
* **server:** fail-fast on shard WAL-init failure; skip orphan-txn sweep when no txn opened ([9ce8dda](https://github.com/arc-labs-ai/brain-db/commit/9ce8dda74ebfbe68f5483547485085b120bd269b))
* **server:** free subscription slot on every task exit; stream-bound chunked bodies ([974c9a6](https://github.com/arc-labs-ai/brain-db/commit/974c9a6286a1b0974db8cf1b993964cc6d8f5529))
* **shard:** cancel WAL-drain/fanout before wal.take() (shutdown panic) ([73c3f23](https://github.com/arc-labs-ai/brain-db/commit/73c3f235ca4c92f05781d2b5de5e817e81fcc459))
* **shard:** register EntityGc and StaleExtractionDetector workers at spawn ([d1b8b42](https://github.com/arc-labs-ai/brain-db/commit/d1b8b422a6c56b1e3dc515916f11687639ebb57b))
* **shutdown:** drain shards within budget by cancelling detached tasks ([890ec47](https://github.com/arc-labs-ai/brain-db/commit/890ec472a9bdc747f733479c214c25419688f8e2))
* **snapshot:** stop backup destruction on restart + WAL-retention data loss ([6a8ed8a](https://github.com/arc-labs-ai/brain-db/commit/6a8ed8a359f1814a5c9fecfca7e3980f192676b0))
* **statement:** enforce Event validity invariant; contradiction overlap; arrival extracted_at; event-time age_bound ([2de9dcd](https://github.com/arc-labs-ai/brain-db/commit/2de9dcd1a00125795fcee518769702b07bc293fc))
* **subscribe:** honor include_history instead of silently ignoring it ([00d0042](https://github.com/arc-labs-ai/brain-db/commit/00d0042e7fd0611bbd49356cceef90e80202356b))
* **sweep:** strip all secondary indexes when sweeping superseded statements (no orphans) ([5fabd3e](https://github.com/arc-labs-ai/brain-db/commit/5fabd3eebcdb01aad0590af5a228024446222280))
* **tantivy:** crash-safe rebuild swap; consistent bucketing; hard-forget purge ([98f85d0](https://github.com/arc-labs-ai/brain-db/commit/98f85d0a6c60b3fe0cf01d2514085de1ac25c0ee))
* **temporal:** honor as-of over superseded/tombstoned rows; default valid_from; decay to salience_floor ([c15b578](https://github.com/arc-labs-ai/brain-db/commit/c15b5785750bf3f6b0232e1fa9eeff1c81197aef))
* **tenant:** wall typed-graph mutations and txn-commit to the caller scope ([820f2cf](https://github.com/arc-labs-ai/brain-db/commit/820f2cf6a95f18125c57e6c000fdb2e524848200))
* **txn,forget:** enforce txn connection ownership; clean up forget orphans ([a88458f](https://github.com/arc-labs-ai/brain-db/commit/a88458fd7290c931f5f0cf0bbcbf9ee631478361))
* **txn:** evict per-connection txn-&gt;shard routing entries on commit/abort ([d6abcb1](https://github.com/arc-labs-ai/brain-db/commit/d6abcb120b9cb5857a7d9362cec3f0bfd70f90ef))
* **txn:** evict routes only on confirmed terminal + bound the active routing tier ([4287f6b](https://github.com/arc-labs-ai/brain-db/commit/4287f6b8b74bb46b7aeb6ac18116a3a4eb9c1ed8))
* **txn:** pin delegated txn commit/abort to the shard TXN_BEGIN landed on ([b7503a4](https://github.com/arc-labs-ai/brain-db/commit/b7503a494376633fc10c89b40e6290a77ce888a4))
* **txn:** reject new begins at the active-route cap instead of evicting a live txn route ([ada9546](https://github.com/arc-labs-ai/brain-db/commit/ada954643ea8b0322ad4f2e20fbddf423e6b367d))
* **wal:** make segment rollover race-free under concurrent append ([f5f592c](https://github.com/arc-labs-ai/brain-db/commit/f5f592c6ef11284668ebe98851bcd4a6bb7c686f))
* **wal:** truncate to the recovered tail on reopen; bound dangling-txn buffer ([82d32c2](https://github.com/arc-labs-ai/brain-db/commit/82d32c28459bd2e004f052464c635f9c3022435b))
* **workers:** explicit C0 control guard; surface paused; render worker health metrics; last_run on attempt ([dc3c3ca](https://github.com/arc-labs-ai/brain-db/commit/dc3c3cac9d9d5a508ec83242fbedfcd87968f409))
* **workers:** extractor candidate sort must be a total order (was crashing the shard) ([e51ccce](https://github.com/arc-labs-ai/brain-db/commit/e51ccce87ab815805a62b15936716c6479e8d7a6))
* **workers:** idempotent access_boost; confidence_sweep cursor ([43e26e2](https://github.com/arc-labs-ai/brain-db/commit/43e26e27fd593495276099657f49732c2d827b2a))
* **workers:** isolate worker-cycle panics from the scheduler and shutdown ([0ca757b](https://github.com/arc-labs-ai/brain-db/commit/0ca757b03034064f716397191c9fcc8cdbfeabc6))
* **workers:** submit similarity edges in the memories' real scope ([2de2eb0](https://github.com/arc-labs-ai/brain-db/commit/2de2eb0b1286d1568862aeae82b2edc435f333c2))
* **write:** persist a dateless Event instead of rejecting it ([39baeec](https://github.com/arc-labs-ai/brain-db/commit/39baeec6033c551baeac4968e76209c67589ee9c))


### Performance

* **entity:** add a (scope,type)-keyed index for capped ENTITY_LIST ([fe71c2d](https://github.com/arc-labs-ai/brain-db/commit/fe71c2d412e228342f82aa1a11048243b6fe21a4))
* **index:** run tantivy writer work off the shard reactor ([751077c](https://github.com/arc-labs-ai/brain-db/commit/751077c3372f2ac2b2597bfabaf7948bdd591ce3))
* **read:** resolve stored vectors by id and skip redundant tantivy reloads ([d628c0d](https://github.com/arc-labs-ai/brain-db/commit/d628c0de8eb9a70af4982d431932c199209222e3))
* **workers:** run statement embedding off the shard reactor ([580f379](https://github.com/arc-labs-ai/brain-db/commit/580f37932c1d506a8f33f0061abaa7097171f209))


### Refactoring

* **backfill:** home the resumable BackfillWorker on the HTTP admin plane ([b298e80](https://github.com/arc-labs-ai/brain-db/commit/b298e80049b4606bd50d258874a6da041e820e97))
* **config:** move 4 bespoke BRAIN_* retrieval knobs into [retrieval] TOML ([dcf147e](https://github.com/arc-labs-ai/brain-db/commit/dcf147e9a596e5d72afa3a472eb0f4a85e0df81f))
* **extractors:** remove the inert per-tier extractor gate (C0) ([5fc6f35](https://github.com/arc-labs-ai/brain-db/commit/5fc6f3576517ea187fe766c6a79fd1b921a171e1))
* **metadata:** delete dead TieredSupersedeDecider cluster ([cffdacf](https://github.com/arc-labs-ai/brain-db/commit/cffdacf528fa9db56a177e8efd8de9513eccad76))


### Chores

* re-cut 0.1.0 as the first proper release ([349e589](https://github.com/arc-labs-ai/brain-db/commit/349e589c8e397a61859c1e44fd3b2354bbf4e7b6))

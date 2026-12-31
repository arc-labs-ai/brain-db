# 03.06 System Schema

Brain uses a fixed assertion structure with open entity types and predicate
senses. The system schema supplies detector hints and extraction configuration.
An exact space can extend those defaults by uploading declarations using the
[same DSL](./01_grammar.md).

## 1. Sources and ownership

The binary embeds `crates/brain-metadata/src/system_schema/schema.brain`.
Brain parses and validates the declarations, prepares a shared immutable
extraction baseline, and registers system declarations for explicit operations.
A failure loading or validating the embedded schema prevents startup. The
[validator](./03_validator.md) reserves the `brain` namespace for this seed.

The extraction baseline contains detection label groups and extractor
configuration. Detection labels supply prompt text for finding cited spans.
The baseline declares no entity types or attributes. A grounded referent can
carry an open proposed type or no type when a user declaration is unavailable.
A detected label is evidence for a span and does not by itself declare its
type. A surface without grounded entity evidence can remain a cited literal.

The system namespace adds one generic relation type, `brain:related_to`.
The three detector groups and two extractors supply the extraction baseline.
Authorized callers can inspect the declarations through `SCHEMA_GET` in
namespace `brain`.

Authored relation writes use active user relation types when present. An
unmatched relation surface with a definition uses `brain:related_to` and
retains the surface, definition and caller's endpoint order. Authored
procedures use the active user predicate or an open preference predicate in
their own space.

## 2. Fixed assertion structure

The checked assertion stores an ID and schema generation, a self-contained
`text` and its supporting half-open UTF-8 byte `span`, an event or state
`kind`, and the predicate sense if one can be formed. A sense carries
`base_form`, `definition`, optional source `text` and `span`, `lang` and its
resolution. The source citation preserves the original wording independently
of the searchable restatement.

| Field | Structural content |
|---|---|
| Roles | `subject`, `object`, `recipient`, `participant`, `content`, `origin`, `destination`, labeled `qualifiers`, and unstructured `about` |
| Circumstances | `location`, `time`, `reason`, `manner`, `condition` and `quantity` |
| Qualification | `polarity`, `modality` and `recurrence` |
| Provenance | Ordered `attribution`, scoped assertion `links`, `nested` and `fallback` |

Fillers carry supported values and their provenance. Structured time can carry
precision, zone and an anchor to another assertion. A structured quantity
preserves its value or range, unit, property, `of` target, `subset_of` link,
approximation and source spans. A nested assertion contributes to its parent's
meaning as its content or condition, or as a reason within one. An assertion
given as the reason for a fact the speaker states is not nested.

## 3. User extension and precedence

A user overlay can declare entity types and attributes, detector groups and
labels, predicates with descriptions and aliases, ordered role constraints,
inverses and relation projections. The exact space pins one effective schema
generation for detection, composition and admission.

- A user group replaces a same-named default detector group. A user label key
  also replaces the same key in other default groups. The remaining default
  detector groups and labels continue to supply span hints. A declared type's
  `gliner_label` contributes a typed detector prompt unless an explicit user
  label already supplies that prompt. A user entity prompt also replaces an
  identical default entity prompt.
- A compatible user entity declaration supplies the declared type for a
  grounded referent. The open type or absence of a type remains available
  when no declaration fits.
- Admission tries a declared name or alias match on the cited surface, then
  on the base form. If a compatible binding is unavailable there, it tries
  a unique match between the declaration description and the sense definition.
  A compatible declaration takes precedence over the open sense.
- A matched filler keeps its user role name and structural slot. A role
  without a slot is a labeled qualifier. Shape and requiredness constraints
  apply to the specialization within the fixed assertion envelope.

An effective schema change schedules bounded re-derivation within its own
space. Each memory keeps its last complete set until the owner atomically
publishes the replacement with its receipts and projections. See
[activation and rebuild](./05_versioning.md).

## 4. Fallback and projections

Admission retains supported text and structure at the strongest applicable
level.

| Level | Stored assertion and retrieval |
|---|---|
| `declared` | Stores a matching active predicate ID, its sense and the bound role names and slots. A compatible declared relation projection takes precedence and uses the declared `from_role` and `to_role` in that order. Every other entity link of the subject projects a relation typed by the declared predicate (`brain:predicate_<id>`, see below), labelled with the predicate surface, definition, the link's role and the declared predicate. The assertion remains available without an eligible typed edge. |
| `open` | Stores the sense, text and citation, and all supported structural fillers. When a declaration fails to match the role or value shape, the receipt carries the mismatch. A non-nested assertion links its entity `subject` to every entity filler of a participant slot (`object`, `recipient`, `participant`, `origin`, `destination`, a labelled qualifier naming a role such as `organization`, and `location`); a known entity merely named inside the quote (a `referent` qualifier) is a mention and links nothing. Each link projects one relation typed by the canonical predicate its statement is filed under (`brain:predicate_<id>`, see below) and labelled with the predicate sense, the link's role and that canonical predicate; it is directed from the subject except for a `participant` link, which is symmetric, and carries its statement's validity. The same canonical predicate and role between the same entities in several memories is one relation evidenced by each. An entity `subject` also projects a statement under the space's open predicate for its sense (or under its property predicate when the assertion sets `property`) whose value is the value the assertion states: its `destination`, else its `object`, else its `recipient` or `participant`, else its first stated quantity, else a qualifier time it fills as a value. Only when it states none of these is the value the time the assertion cites: the typed stated time its normalized value names when resolved (`Time("2026-03-02")`), otherwise the cited words (`"two days later"`), except that a property's value is never the words of when it holds ("renew the contract for 2 years" states no price); an assertion citing no time projects no statement. An `origin` is never the value. An assertion that fills no `subject` role at all is about what it affects: its entity `object` is the statement's subject and never its value ("Sensor T-12 was recalibrated on Friday" → Sensor T-12, value the Friday); it projects no edges. Only an assertion whose modality is `actual` or a commitment (`intended`, `scheduled`, `required`, `permitted`) files a statement; a `possible`, `expected`, `desired`, `counterfactual` or `recommended` one is stored and projects its links but files no statement, so it never supersedes a stated value. A nested assertion files no statement, except content its own subject tells of itself: the `content` of a non-nested, asserted assertion whose entity subject is the content's entity subject, itself asserted and attributed on no `inferred` basis ("Patient reports chest pain since Tuesday" → Patient experience chest pain). A told fact that cites no time of its own is dated by the time its telling cites. It files its statement and projects no edges, no search document and no event record, and the fact that tells it files no statement of its own, so one told fact is one statement; content told by anyone else ("Lee says the lift works") stays inside the fact that carries it. Each stated amount an asserted assertion with a statement gives beside its value — a quantity filling a qualifier or a circumstance, neither inferred nor derived — files its own statement: kind `Fact`, under the space's property predicate named from the fact it belongs to — the fact's sense and what the amount measures: its property, else its unit when the property is a generic kind or only repeats words of the amount's own quote ("cada 12 horas" → `start horas`, never `cada`) (cardinality `one`), held by the entity the quantity is of, else by the statement's subject, valid as a standing claim from the assertion's time ("renew the contract for 2 years" → Acme Corp `renew term duration` 2 years; "Started amlodipine 5 mg" → Patient `start dose` 5 mg). An amount another assertion of the memory already states, as its value or as an amount and for any holder, files once, and an amount never files in a cell a fact of the memory states its own value in (a renewal's term is never its price). |
| `unstructured` | Stores the cited fragment with literal content, grounded `about` entities and the source's `created_at` when present. It remains searchable by text, entity and available source time. |

Native graph and relation reads represent generic labels by structural slot
and predicate sense. Declared projections carry their typed relation identity.
Both retain assertion origin, polarity, modality and recurrence. An open
sense projects under one open predicate per exact space: the registry row
`brain:<stem>--<digest>` is bound only in that space, where the stem is the
base form folded to lowercase `_`-joined words and the digest is 16 hex
digits of a keyed BLAKE3 hash of the base form and definition. The same sense
in two spaces files under two registry rows, and the reserved `brain` owner
keeps user declarations from taking the name. Its statements reach the
statement text index and statement vectors like declared ones, and FORGET,
replay and space purge treat them alike. An assertion's role edges are typed
by its canonical predicate: the space's relation type `brain:predicate_<id>`,
interned once per space and predicate, where `<id>` is the predicate's ID.
Wordings filed under one predicate (one property, or one declared predicate)
share that type, so "is in", "sits in" and "is located in" a hall under
`location` are one relation; senses with no property and no declaration stay
distinct predicates and distinct relations. Unstructured and nested assertions
have no standalone fact edges.

An open assertion that carries a `property` files its statement under the
space's predicate for that property instead of its sense, so every value one
subject is given for one property meets in one `(subject, predicate)` cell
whatever verb stated it. The registry row is `brain:<stem>--<digest>` bound
only in that space, with the digest over the normalized property name in a
digest domain no sense shares, and the property name as its description. The
first use declares the cardinality: a `one` property is stateful and
volatile, a `many` property is neither. The statement's value is the value
the assertion states (its destination, object, recipient or participant, first
stated quantity, or a qualifier time, in that order), else the time the fact
cites as its normalized value (`T09:30` for "the standup is at 9:30"). The
value is typed so that one value compares equal however the source wrote it: a
quantity reads as its canonical amount — no `+` sign, no trailing fractional
zeros — and its unit (`36.1 C`); a time is a typed `Time` value in its single
form (`Time("T09:30")`, `Time("XXXX-03-03")`), never text; a repeating time is
its RFC 5545 rule (`Time("FREQ=MONTHLY;BYDAY=1MO")`), never one of its occurrences. It is a standing claim (statement kind `Fact`, even for an
event assertion) whose `valid_from` is the assertion's resolved start, or the
memory's said-at when the resolved time is the said-at's own period at a
coarser precision or when no time resolved; a period whose last unit holds the said-at ("since Tuesday" resolved
through the day of writing) states no end; it carries no `valid_to` until a
later value closes it. The cell then resolves it by the statement resolution
ladder ([`07_statement.md`](../02_data_model/07_statement.md#supersession-of-stated-property-values)).
A declared predicate keeps its declared cardinality: a `property` on a
declared assertion is stored but does not re-file its statement.

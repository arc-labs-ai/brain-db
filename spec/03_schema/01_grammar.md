# 03.01 Schema DSL — Formal Grammar

EBNF-style grammar for the typed-graph schema DSL. The authoritative form is
the pest grammar at `crates/brain-protocol/src/schema/grammar.pest`; this file
describes that language in EBNF. The embedded system schema and uploaded
documents use this parser and the same declaration syntax.

## Top level

```ebnf
schema           := whitespace? (statement whitespace?)*
statement        := namespace_decl
                  | use_decl
                  | entity_type_def
                  | label_group_def
                  | kind_def
                  | predicate_def
                  | relation_type_def
                  | extractor_def
                  | comment

comment          := "#" any_char_except_newline* (newline | end_of_input)
```

## Namespace and imports

```ebnf
namespace_decl   := "namespace" ws namespace_name

use_decl         := "use" ws qualified_identifier
                    # e.g. `use brain.entity_mentions`

qualified_identifier := namespace_name ("." identifier)*
schema_reference := (namespace_name ":")? identifier
namespace_name   := [a-z0-9] [a-z0-9_-]*
```

Declaration names are local identifiers. References may be local or qualified
as `namespace:name`. Visibility is defined by the composed schema
([validator](./03_validator.md#23-effective-namespace-references)).

## Entity types

```ebnf
entity_type_def  := "define" ws "entity_type" ws identifier ws? "{" ws?
                       ((attributes_block | gliner_label) ws?)*
                    ws? "}"

gliner_label     := "gliner_label:" ws? string_literal
attributes_block := "attributes" ws? "{" ws? (attribute_decl ws?)* "}"

attribute_decl   := identifier ":" ws? attr_type (ws modifier)*
attr_type        := "text"
                  | "number"
                  | "bool"
                  | "date"
                  | "timestamp"
                  | "enum" ws? "[" ws? identifier_list ws? "]"
                  | "ref" ws? "<" ws? schema_reference ws? ">"
modifier         := "required" | "optional" | "unique" | "indexed"
                  | "default" ws literal
identifier_list  := identifier (ws? "," ws? identifier)* (ws? ",")?
```

## Detection label groups

```ebnf
label_group_def   := "define" ws "label_group" ws identifier ws? "{"
                       (ws? label_group_field)+ ws? "}"
label_group_field := "kind:" ws? label_group_kind
                   | "labels:" ws? "[" ws? detection_labels? ws? "]"
label_group_kind  := "Entity" | "TimeExpression" | "Quantity" | "ActionState" | "Qualifier"
detection_labels  := detection_label (ws? "," ws? detection_label)* (ws? ",")?
detection_label   := identifier ":" ws? string_literal (ws? "->" ws? schema_reference)?
```

A group has one kind and one nonempty ordered label list. Each entry declares a
stable key and a model prompt string. An `Entity` label can name a declared
entity type after `->`. Without a target it is a span hint. The other kinds
omit that reference. Prompt strings are quoted data. Detect takes its groups
and labels from the active schema.

## Predicates

```ebnf
predicate_def    := "define" ws "predicate" ws identifier ws? "{" ws?
                       (predicate_field ws?)+
                    "}"

predicate_field  := "kind:" ws? statement_kind
                  | "subject:" ws? subject_type
                  | "object:" ws? object_type
                  | "stateful:" ws? bool_literal
                  | "volatile:" ws? bool_literal
                  | "description:" ws? string_literal
                  | "retention:" ws? duration_literal
                  | "roles:" ws? "[" ws? role_list ws? "]"
                  | "aliases:" ws? "[" ws? alias_list? ws? "]"
                  | "inverse:" ws? inverse_binding
                  | "relation:" ws? relation_binding
                  | "fact_types:" ws? "[" ws? fact_type_list ws? "]"

role_list        := predicate_role (ws? "," ws? predicate_role)* (ws? ",")?
predicate_role   := identifier ":" ws? ("required" | "optional") ws role_shape
                     (ws role_slot)? (ws role_quantity_of)?
role_shape       := role_atom (ws? "|" ws? role_atom)*
role_atom        := "Entity" ws? "<" ws? schema_reference ws? ">"
                  | "quantity"
                  | attr_type
role_slot        := "slot" ws structural_slot
structural_slot  := "subject" | "object" | "recipient" | "participant"
                  | "content" | "origin" | "destination" | "qualifiers"
                  | "about" | "location" | "time" | "reason" | "manner"
                  | "condition" | "quantity"
role_quantity_of := "of" ws identifier
alias_list       := string_literal (ws? "," ws? string_literal)* (ws? ",")?
inverse_binding  := "{" ws? "predicate:" ws? schema_reference ws?
                       "roles:" ws? "[" ws? identifier_list ws? "]" ws? "}"
relation_binding := "{" ws? "relation_type:" ws? schema_reference ws?
                       "from_role:" ws? identifier ws? "to_role:" ws? identifier ws? "}"
fact_type_list   := fact_type (ws? "," ws? fact_type)* (ws? ",")?
fact_type        := "Event" | "State" | "Preference" | "Attribute" | "Relationship" | "Rule"

statement_kind   := "Fact" | "Preference" | "Event"
                  | "Attribute" | "Relation" | "Directive" | "Any"

subject_type     := "Entity" ws? "<" ws? schema_reference ws? ">"
                  | "Any"     # the explicit spelling of the default

object_type      := "Value" ws? "<" ws? attr_type ws? ">"
                  | "Entity" ws? "<" ws? schema_reference ws? ">"
                  | "Memory"
                  | "Statement"
                  | "Any"     # stored as Value<text> at the storage layer
```

The fields are unordered and each may appear at most once; the name is a local
identifier, and the qname is `{namespace}:{name}`.

`subject` defaults to `Any`. When `roles` is omitted, `subject` and `object`
give the compact two-role declaration. An explicit list is ordered and each
role name is unique. `|` declares alternative shapes for one value in that
role. The projection roles must agree with `subject` and `object`. A
`relation` selects these roles by name and gives their `from` → `to`
orientation. The names in an `inverse` list are target roles in source role
order. `fact_types` limits which assertions can use the predicate. When
omitted, applicability comes from the predicate kind.

`slot` binds a user role to a built-in structural slot. A role without this
clause is a labeled qualifier. `of` is allowed only after `slot quantity`
and names a role in the same predicate.
`tolerance: optional quantity slot quantity of object` attaches a structured
tolerance to the role named `object`. An entity role uses `Entity<T>` and a
scalar role uses a scalar attribute type. The
[validator](./03_validator.md#23b-structural-bindings) checks compatible
shapes and reserved slots.

`stateful` (optional) is the explicit per-predicate supersession flag. Set, a
new statement on the same `(subject, predicate)` tombstones the prior active
one; unset, observations accumulate. Omitting it defers to the kind-derived
default, which is stateful **only** for `Attribute` and `Directive` — `Fact`,
`Preference`, `Event`, `Relation` and `Any` accumulate. A single-valued
preference therefore has to declare `stateful: true`.

## User-declared kinds

```ebnf
kind_def         := "define" ws "kind" ws identifier ws? "{" ws?
                       (kind_field ws?)+
                    "}"

kind_field       := "cardinality:" ws? ("single" | "set")
                  | "temporal:" ws? ("state" | "event" | "none")
                  | "object:" ws? "[" ws? object_kind_list ws? "]"
                  | "polarity:" ws? bool_literal
                  | "hint:" ws? string_literal

object_kind      := "entity" | "value" | "time" | "quantity" | "list"
object_kind_list := object_kind (ws? "," ws? object_kind)* (ws? ",")?
```

`define kind` is how the statement-kind set is extended. It declares the
*shape* of a class of facts — how many current values a `(subject, predicate)`
pair may hold, how the kind relates to time, which object shapes it accepts,
whether polarity is meaningful, and an optional `hint`. A kind name matches
`[a-z][a-z0-9_]*` and must be distinct from built-in kind names. Exact-space
assertion extraction uses the predicate and role vocabulary in the active
schema ([activation](./05_versioning.md)).

`retention` (optional) is an explicit time-to-live for statements of this predicate — distinct
from confidence decay, which only dims a statement's confidence and never removes it. When set, a
statement whose age exceeds the duration is soft-tombstoned by the reclamation worker (then hard-
reclaimed on the standard tombstone grace, so the removal is auditable and recoverable within the
grace window). Age is measured per kind from the statement's own time anchor — `event_at` for
Events, `valid_from` for Facts and Preferences. Omitting `retention` keeps the prior behaviour:
statements persist indefinitely (subject only to decay, supersession, and explicit FORGET/RETRACT).
`duration_literal` is the same `<amount><unit>` form used elsewhere in the grammar (e.g. `90d`,
`24h`); units are `s`/`m`/`h`/`d`. Retention is a per-predicate (hence per-namespace, per-domain)
policy declared in the tenant's uploaded schema — Brain seeds none.

The worker that acts on it, `StatementReclaim`, is **off by default**. A
declared `retention` is persisted on the predicate row and read back, but no
statement expires until the operator sets `[workers.statement_reclaim] enabled
= true`.

## Relation types

```ebnf
relation_type_def := "define" ws "relation_type" ws identifier ws? "{" ws?
                       (relation_field ws?)+ "}"

relation_field   := "from:" ws? schema_reference
                  | "to:" ws? schema_reference
                  | "cardinality:" ws? cardinality
                  | "symmetric:" ws? bool_literal
                  | "hierarchy:" ws? ("curated" | "asserted" | "observed" | "reported" | "false")
                  | "properties" ws? "{" ws? (attribute_decl ws?)* "}"
                  | "description:" ws? string_literal

cardinality      := "one-to-one"
                  | "one-to-many"
                  | "many-to-one"
                  | "many-to-many"
```

## Extractors

```ebnf
extractor_def    := "define" ws "extractor" ws identifier ws? "{" ws?
                       (extractor_field ws?)+
                    "}"

# `kind:` and `target:` are two of the fields below; the grammar accepts them
# in any position and the validator requires them.

extractor_kind   := "pattern" | "classifier" | "llm"

target_decl      := "entity" ws schema_reference              # produces entities of this type
                  | "statement" ws statement_kind             # produces statements of this kind
                  | "relation" ws schema_reference            # produces relations of this type
                  | "entity_or_statement"                     # produces either; type inferred

extractor_field  := "kind:" ws? extractor_kind
                  | "target:" ws? target_decl
                  | "patterns" ws? "[" ws? (regex_literal ws?)* "]"     # pattern only
                  | "model:" ws? string_literal                          # classifier/llm
                  | "feature_extraction:" ws? ("builtin" | identifier)   # classifier
                  | "prompt:" ws? heredoc_or_string                      # llm
                  | "examples:" ws? json_array                           # llm
                  | "schema:" ws? json_object                            # llm output schema
                  | "cache:" ws? ("enabled" | "disabled")                # llm
                  | "cache_ttl:" ws? duration                            # llm
                  | "confidence:" ws? number                             # pattern fixed conf
                  | "confidence_threshold:" ws? number                   # classifier/llm
                  | "trigger:" ws? trigger_expr
                  | "cost_budget:" ws? cost_expr                         # llm, declarative
                  | "depends_on:" ws? "[" ws? identifier_list ws? "]"
                  | "resolver" ws? "{" ws? resolver_config_fields "}"
```

## Triggers

```ebnf
trigger_expr     := "on" ws "encode"
                  | "on" ws "encode" ws "where" ws condition_expr
                  | "on" ws "demand"
                  | "on" ws "schema_change"
                  | "periodic" ws "at" ws cron_string

condition_expr   := condition_atom (ws ("and" | "or") ws condition_atom)*

condition_atom   := field_ref ws op ws value_expr
                  | field_ref ws "matches" ws regex_literal
                  | "(" ws? condition_expr ws? ")"

field_ref        := identifier ("." identifier)*
op               := "=" | "!=" | "<" | "<=" | ">" | ">=" | "in"
```

## Literals

```ebnf
identifier       := letter (letter | digit | "_")*
letter           := "a".."z" | "A".."Z"
digit            := "0".."9"

number           := digit+ ("." digit+)?
bool_literal     := "true" | "false"
string_literal   := '"' (any_char except '"' or escape)* '"'
heredoc_or_string := '"""' any_char* '"""'
                   | string_literal
regex_literal    := "/" any_char_except_unescaped_slash+ "/"
duration         := digit+ ("s" | "m" | "h" | "d")
cost_expr        := "$" number ws "per" ws ("memory" | "request" | "day")
cron_string      := string_literal                  # stored verbatim; not parsed as cron
json_object      := any well-formed JSON object
json_array       := any well-formed JSON array

literal          := number | string_literal | bool_literal
```

## Whitespace and comments

```ebnf
ws               := (" " | "\t" | "\n" | "\r" | comment)+
whitespace       := ws
newline          := "\n" | "\r\n"
```

`examples:` and `schema:` capture their braces balanced and then decode with
`serde_json`, so their contents are JSON — quoted keys, commas between members.
A DSL-shaped block there is refused as invalid JSON, not parsed as DSL.

## Examples covered by this grammar

All examples in `00_purpose.md` parse under this grammar. Edge cases the parser must handle:

- Mixed CRLF/LF line endings (treated identically).
- Comments anywhere except inside string/regex literals.
- Trailing commas in lists and blocks (allowed and ignored).
- UTF-8 in string literals.
- Escaped characters in strings (`\n`, `\t`, `\"`, `\\`).
- Heredoc strings (`"""..."""`) for multiline prompts.

## Parser

The parser is generated by `pest` from
`crates/brain-protocol/src/schema/grammar.pest`. Whitespace and comments are
implicit between tokens via silent rules; string, heredoc, regex and JSON
literals do their own inner-character handling so the silent rules do not leak
inside them. A `use` declaration parses and is discarded — nothing resolves
through it.

Parsing checks document bytes, nesting and parser work before collecting the
AST. The error envelope carries a stable code and source location where one
is available ([validator](./03_validator.md#3-error-reporting)).

## What's NOT in the grammar

- Comments inside JSON objects (use `description` field instead).
- Procedural code blocks.
- Imports of other schema files.
- Conditional compilation / preprocessor (no `if` / `else` at the schema level).

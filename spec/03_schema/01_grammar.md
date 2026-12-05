# 03.01 Schema DSL — Formal Grammar

EBNF-style grammar for the typed-graph schema DSL. The authoritative form is
the pest grammar at `crates/brain-protocol/src/schema/grammar.pest`; this file
is the same language in EBNF shape.

## Top level

```ebnf
schema           := whitespace? (statement whitespace?)*
statement        := namespace_decl
                  | use_decl
                  | entity_type_def
                  | kind_def
                  | predicate_def
                  | relation_type_def
                  | extractor_def
                  | comment

comment          := "#" any_char* newline
```

## Namespace and imports

```ebnf
namespace_decl   := "namespace" ws identifier

use_decl         := "use" ws qualified_identifier
                    # e.g. `use brain.entity_mentions`

qualified_identifier := identifier ("." identifier)*
```

## Entity types

```ebnf
entity_type_def  := "define" ws "entity_type" ws identifier ws? "{" ws? 
                       attributes_block? 
                    ws? "}"

attributes_block := "attributes" ws? "{" ws? (attribute_decl ws?)* "}"

attribute_decl   := identifier ":" ws? attr_type (ws modifier)*
attr_type        := "text"
                  | "number"
                  | "bool"
                  | "date"
                  | "timestamp"
                  | "enum" ws? "[" ws? identifier_list ws? "]"
                  | "ref" ws? "<" ws? identifier ws? ">"
modifier         := "required" | "optional" | "unique" | "indexed"
                  | "default" ws literal
identifier_list  := identifier (ws? "," ws? identifier)* (ws? ",")?
```

## Predicates

```ebnf
predicate_def    := "define" ws "predicate" ws identifier ws? "{" ws?
                       (predicate_field ws?)+
                    "}"

predicate_field  := "kind:" ws? statement_kind
                  | "subject:" ws? subject_type
                  | "object:" ws? object_type
                  | "stateful:" ws? bool_literal
                  | "description:" ws? string_literal
                  | "retention:" ws? duration_literal

statement_kind   := "Fact" | "Preference" | "Event"
                  | "Attribute" | "Relation" | "Directive" | "Any"

subject_type     := "Entity" ws? "<" ws? identifier ws? ">"
                  | "Any"     # the explicit spelling of the default

object_type      := "Value" ws? "<" ws? attr_type ws? ">"
                  | "Entity" ws? "<" ws? identifier ws? ">"
                  | "Memory"
                  | "Statement"
                  | "Any"     # stored as Value<text> at the storage layer
```

The fields are unordered and each may appear at most once; the name is a local
identifier, and the qname is `{namespace}:{name}`.

`subject` (optional) names the entity type that may carry this predicate.
Omitted means `Any`. It is the one constraint `object` cannot express — a
predicate could say "takes a text value" but not "and it belongs to a Person",
so nothing stopped it landing on the wrong kind of thing. A `subject` naming an
undeclared type fails at upload.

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
whether polarity is meaningful — plus a natural-language `hint` the extractor's
kind classifier reads to decide when a fact belongs to it. A kind name matches
`[a-z][a-z0-9_]*` and may not collide with a built-in kind name. Declaring a
kind is the expansion lever; declaring predicates is not, because predicates
are open-vocabulary and coined at write time.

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
                       "from:" ws? identifier ws?
                       "to:" ws? identifier ws?
                       ("cardinality:" ws? cardinality ws?)?
                       ("symmetric:" ws? bool_literal ws?)?
                       ("properties" ws? "{" ws? (attribute_decl ws?)* "}")?
                       ("description:" ws? string_literal ws?)?
                    "}"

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

target_decl      := "entity" ws identifier                    # produces entities of this type
                  | "statement" ws statement_kind             # produces statements of this kind
                  | "relation" ws identifier                  # produces relations of this type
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

The AST carries no source spans. A validator error is positioned afterwards, by
matching the error's message against the DSL text the document was parsed from
(§03 §3); a document with no source text therefore carries no positions.

## What's NOT in the grammar

- Comments inside JSON objects (use `description` field instead).
- Procedural code blocks.
- Imports of other schema files (single-file schema for the typed graph; multi-file is future versions).
- Conditional compilation / preprocessor (no `if` / `else` at the schema level).

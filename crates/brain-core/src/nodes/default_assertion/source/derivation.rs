use std::borrow::Cow;

use crate::time::Span;

use super::{Attachment, SourceContext};

/// What separates the stored text and each attachment description in a
/// memory's derivation text: a blank line, so every description is a
/// paragraph of its own.
const ATTACHMENT_BREAK: &str = "\n\n";

/// Where a span of a memory's derivation text lies.
///
/// - Chat "Look at this" by the author, photo described "a red bicycle" → the
///   span of `Look at this` is `utterance`; the span of `a red bicycle` is
///   `attachment`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CitationOrigin {
    /// The span quotes the memory's own stored text.
    Utterance,
    /// The span quotes a single attachment's description: what
    /// the creator shared, not what the creator said.
    Attachment,
}

/// The text a memory's facts are derived from and cite: the stored text,
/// then each nonblank attachment description, trimmed, after a blank line.
/// Every span a derivation records indexes this text, and the stored text is
/// its prefix, so a span of the stored text means the same in both.
///
/// - Chat "Look at this" by the author with a photo described "a red bicycle" →
///   `Look at this\n\na red bicycle`.
/// - Chat "I moved" with no attachments → `I moved`, borrowed.
#[must_use]
pub fn derivation_text<'a>(text: &'a str, source: Option<&SourceContext>) -> Cow<'a, str> {
    source.map_or(Cow::Borrowed(text), |source| source.derivation_text(text))
}

impl SourceContext {
    /// The memory's derivation text; see [`derivation_text`].
    #[must_use]
    pub fn derivation_text<'a>(&self, text: &'a str) -> Cow<'a, str> {
        let appended = self.appended_bytes();
        if appended == 0 {
            return Cow::Borrowed(text);
        }
        let mut derived = String::with_capacity(text.len() + appended);
        derived.push_str(text);
        for (_, description) in self.described() {
            derived.push_str(ATTACHMENT_BREAK);
            derived.push_str(description);
        }
        Cow::Owned(derived)
    }

    /// Each described attachment with the span its description occupies in
    /// `derivation_text`, in the order they were supplied. Empty when
    /// `derivation_text` is not this context's derivation text of a memory.
    pub fn attachment_spans<'s>(
        &'s self,
        derivation_text: &str,
    ) -> impl Iterator<Item = (Span, &'s Attachment)> + 's {
        self.attachment_spans_after(self.stored_text_end(derivation_text))
    }

    fn attachment_spans_after(
        &self,
        mut cursor: Option<usize>,
    ) -> impl Iterator<Item = (Span, &Attachment)> {
        self.described()
            .map_while(move |(attachment, description)| {
                let start = cursor?.checked_add(ATTACHMENT_BREAK.len())?;
                let end = start.checked_add(description.len())?;
                cursor = Some(end);
                let span = Span::new(u32::try_from(start).ok()?, u32::try_from(end).ok()?).ok()?;
                Some((span, attachment))
            })
    }

    /// The source fragment containing the entire citation in this context's
    /// derivation text. Citations crossing a synthetic separator have no origin.
    #[must_use]
    pub fn citation_origin(&self, derivation_text: &str, citation: Span) -> Option<CitationOrigin> {
        citation.slice(derivation_text).ok()?;
        let stored_end = self.stored_text_end(derivation_text)?;
        if citation.end() as usize <= stored_end {
            return Some(CitationOrigin::Utterance);
        }
        self.attachment_spans_after(Some(stored_end))
            .any(|(fragment, _)| {
                fragment.start() <= citation.start() && citation.end() <= fragment.end()
            })
            .then_some(CitationOrigin::Attachment)
    }

    /// The bytes the attachment descriptions add after the stored text.
    fn appended_bytes(&self) -> usize {
        self.described()
            .map(|(_, description)| ATTACHMENT_BREAK.len() + description.len())
            .sum()
    }

    /// Where the stored text ends inside `derivation_text`; `None` when the
    /// text is too short to hold this context's descriptions.
    fn stored_text_end(&self, derivation_text: &str) -> Option<usize> {
        derivation_text.len().checked_sub(self.appended_bytes())
    }

    fn described(&self) -> impl Iterator<Item = (&Attachment, &str)> + Clone {
        self.attachments()
            .iter()
            .map(|attachment| (attachment, attachment.text.trim()))
            .filter(|(_, description)| !description.is_empty())
    }
}

#[cfg(test)]
mod tests {
    use super::{derivation_text, CitationOrigin};
    use crate::nodes::source_context::SourceIdentity;
    use crate::nodes::{Attachment, SourceContext, SourceContextParts};
    use crate::time::Span;

    fn shared(text: &str, descriptions: &[&str]) -> SourceContext {
        SourceContext::new(
            SourceContextParts {
                created_at: None,
                creator: Some(SourceIdentity::new("author".into()).unwrap()),
                submitter: None,
                audience: Vec::new(),
                source: None,
                attachments: descriptions
                    .iter()
                    .map(|text| Attachment {
                        text: (*text).into(),
                        media_type: "image/jpeg".into(),
                    })
                    .collect(),
                lang: None,
                region: None,
                segments: Vec::new(),
            },
            text,
        )
        .unwrap()
    }

    #[test]
    fn a_caption_follows_the_stored_text_as_its_own_paragraph() {
        let text = "Look at this";
        let source = shared(text, &[" a sketch of a red bicycle ", "  "]);
        let derived = source.derivation_text(text);
        assert_eq!(derived, "Look at this\n\na sketch of a red bicycle");
        let spans: Vec<_> = source
            .attachment_spans(&derived)
            .map(|(span, attachment)| (span.slice(&derived).unwrap(), &*attachment.media_type))
            .collect();
        assert_eq!(spans, [("a sketch of a red bicycle", "image/jpeg")]);
    }

    #[test]
    fn a_memory_without_descriptions_derives_from_its_stored_text_alone() {
        let text = "I moved";
        assert!(matches!(
            derivation_text(text, None),
            std::borrow::Cow::Borrowed("I moved")
        ));
        let blank = shared(text, &["   "]);
        assert!(matches!(
            blank.derivation_text(text),
            std::borrow::Cow::Borrowed("I moved")
        ));
        assert_eq!(blank.attachment_spans(text).count(), 0);
    }

    #[test]
    fn a_citation_into_a_description_is_attachment_sourced() {
        let text = "Results attached.";
        let source = shared(text, &["MRI scan: torn ACL in the left knee", "lab panel"]);
        let derived = source.derivation_text(text);
        let at = |words: &str| {
            let start = derived.find(words).unwrap();
            Span::new(start as u32, (start + words.len()) as u32).unwrap()
        };
        assert_eq!(
            source.citation_origin(&derived, at("Results attached")),
            Some(CitationOrigin::Utterance)
        );
        assert_eq!(
            source.citation_origin(&derived, at("torn ACL in the left knee")),
            Some(CitationOrigin::Attachment)
        );
        assert_eq!(
            source.citation_origin(&derived, at("lab panel")),
            Some(CitationOrigin::Attachment)
        );
        assert_eq!(
            derived.len(),
            text.len() + "\n\nMRI scan: torn ACL in the left knee\n\nlab panel".len()
        );
    }

    #[test]
    fn a_citation_has_no_origin_across_source_boundaries() {
        let text = "record α";
        for count in 1..=5 {
            let descriptions: Vec<_> = (0..count).map(|index| format!("entry β{index}")).collect();
            let mut supplied = vec![" "];
            supplied.extend(descriptions.iter().map(String::as_str));
            let source = shared(text, &supplied);
            let derived = source.derivation_text(text);
            let mut previous_end = text.len() as u32;
            for (fragment, _) in source.attachment_spans(&derived) {
                assert_eq!(
                    source.citation_origin(&derived, fragment),
                    Some(CitationOrigin::Attachment)
                );
                for citation in [
                    Span::new(previous_end, fragment.start()).unwrap(),
                    Span::new(previous_end - 1, fragment.end()).unwrap(),
                    Span::new(fragment.start() - 1, fragment.end()).unwrap(),
                ] {
                    assert_eq!(
                        source.citation_origin(&derived, citation),
                        None,
                        "{citation:?}"
                    );
                }
                previous_end = fragment.end();
            }
        }
    }
}

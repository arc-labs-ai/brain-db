//! One page of a name-ordered listing merged from a scope chain's index
//! ranges, narrowest scope first.
//!
//! Each source yields `(name, id)` in ascending name order from one scope's
//! index range. A name held by several scopes is visited once, as the id the
//! narrowest source holds; the wider rows it shadows are read past, never
//! listed.

use redb::StorageError;

/// Where a merged page stopped.
pub struct MergeStop {
    /// The last name the page visited, when names may follow it.
    pub next: Option<String>,
    /// Index entries the page read, look-ahead included.
    pub visited: usize,
}

/// Visit names from `sources` (narrowest scope first) in ascending order,
/// handing each name and the narrowest source's id to `list`, which answers
/// whether it listed a row. The page stops after `limit` listed rows, or
/// once it has read `max_scan` entries and visited at least one name. It
/// carries the last visited name when another entry follows; a `limit` of 0
/// visits no name.
///
/// # Errors
/// The first storage error a source yields, or the first error of `list`.
pub fn merge_page<I, E>(
    mut sources: Vec<I>,
    limit: usize,
    max_scan: usize,
    mut list: impl FnMut(&str, u32) -> Result<bool, E>,
) -> Result<MergeStop, E>
where
    I: Iterator<Item = Result<(String, u32), StorageError>>,
    E: From<StorageError>,
{
    let mut visited = 0;
    let mut heads = Vec::with_capacity(sources.len());
    for source in &mut sources {
        heads.push(advance(source, &mut visited)?);
    }
    let mut listed = 0;
    let mut last: Option<String> = None;
    loop {
        let Some(name) = heads
            .iter()
            .flatten()
            .map(|(name, _)| name.as_str())
            .min()
            .map(str::to_owned)
        else {
            return Ok(MergeStop {
                next: None,
                visited,
            });
        };
        if listed >= limit || (last.is_some() && visited >= max_scan) {
            return Ok(MergeStop {
                next: last,
                visited,
            });
        }
        let mut winner = None;
        for (source, head) in sources.iter_mut().zip(heads.iter_mut()) {
            if let Some((_, id)) = head.take_if(|(held, _)| *held == name) {
                winner.get_or_insert(id);
                *head = advance(source, &mut visited)?;
            }
        }
        if let Some(id) = winner {
            if list(&name, id)? {
                listed += 1;
            }
        }
        last = Some(name);
    }
}

fn advance<I>(source: &mut I, visited: &mut usize) -> Result<Option<(String, u32)>, StorageError>
where
    I: Iterator<Item = Result<(String, u32), StorageError>>,
{
    let next = source.next().transpose()?;
    if next.is_some() {
        *visited += 1;
    }
    Ok(next)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(names: &[(&str, u32)]) -> std::vec::IntoIter<Result<(String, u32), StorageError>> {
        names
            .iter()
            .map(|(name, id)| Ok(((*name).to_owned(), *id)))
            .collect::<Vec<_>>()
            .into_iter()
    }

    fn page(after: &str, limit: usize, max_scan: usize) -> (Vec<(String, u32)>, MergeStop) {
        let narrow = [("b", 10), ("d", 11)];
        let wide = [("a", 20), ("b", 21), ("c", 22), ("e", 23)];
        let from = |names: &[(&'static str, u32)]| {
            source(
                &names
                    .iter()
                    .copied()
                    .filter(|(n, _)| *n > after)
                    .collect::<Vec<_>>(),
            )
        };
        let mut listed = Vec::new();
        let stop = merge_page::<_, StorageError>(
            vec![from(&narrow), from(&wide)],
            limit,
            max_scan,
            |name, id| {
                listed.push((name.to_owned(), id));
                Ok(true)
            },
        )
        .unwrap();
        (listed, stop)
    }

    #[test]
    fn the_narrowest_source_wins_a_name_and_pages_resume_after_the_last() {
        let (first, stop) = page("", 3, usize::MAX);
        assert_eq!(
            first,
            [("a".into(), 20), ("b".into(), 10), ("c".into(), 22)],
            "b is the narrow source's"
        );
        assert_eq!(stop.next.as_deref(), Some("c"));
        let (second, stop) = page("c", 3, usize::MAX);
        assert_eq!(second, [("d".into(), 11), ("e".into(), 23)]);
        assert_eq!(stop.next, None, "an exhausted listing carries no cursor");
    }

    #[test]
    fn the_scan_budget_stops_a_page_at_the_last_visited_name() {
        let (listed, stop) = page("", 10, 3);
        assert_eq!(
            listed,
            [("a".into(), 20)],
            "two heads and a's successor read"
        );
        assert_eq!((stop.next.as_deref(), stop.visited), (Some("a"), 3));
        let (listed, stop) = page("", 0, usize::MAX);
        assert!(listed.is_empty() && stop.next.is_none());
    }
}

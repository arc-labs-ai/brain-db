use super::{spans::Window, windows::MAX_TOKENS};
use crate::protocol::Failure;

pub const BATCH_WIDTH: usize = 8;
pub const MAX_PADDED_PAIRS: usize = 2 * MAX_TOKENS * MAX_TOKENS;
pub const SORT_WINDOW: usize = 32;

pub fn visit_buckets(
    windows: &mut [Window<'_>],
    visit: &mut impl FnMut(&[Window<'_>]) -> Result<(), Failure>,
) -> Result<(), Failure> {
    windows.sort_unstable_by_key(Window::tokens);
    let mut remaining = &*windows;
    while !remaining.is_empty() {
        let width = remaining
            .iter()
            .take(BATCH_WIDTH)
            .enumerate()
            .skip(1)
            .take_while(|(index, window)| {
                let tokens = window.tokens();
                (index + 1) * tokens * tokens <= MAX_PADDED_PAIRS
            })
            .count()
            + 1;
        let (bucket, tail) = remaining.split_at(width);
        visit(bucket)?;
        remaining = tail;
    }
    Ok(())
}

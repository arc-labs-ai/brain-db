//! `is_default_ignorable` holds exactly Unicode 17's
//! Default_Ignorable_Code_Point ranges (DerivedCoreProperties.txt,
//! https://www.unicode.org/Public/17.0.0/ucd/DerivedCoreProperties.txt):
//! both ends of every range are ignorable, and the code points just outside
//! each range are not.

use brain_core::is_default_ignorable;

/// Default_Ignorable_Code_Point ranges of Unicode 17.0, merged where
/// adjacent, as `(first, last)` code points.
const RANGES: [(u32, u32); 17] = [
    (0x00AD, 0x00AD),
    (0x034F, 0x034F),
    (0x061C, 0x061C),
    (0x115F, 0x1160),
    (0x17B4, 0x17B5),
    (0x180B, 0x180F),
    (0x200B, 0x200F),
    (0x202A, 0x202E),
    (0x2060, 0x206F),
    (0x3164, 0x3164),
    (0xFE00, 0xFE0F),
    (0xFEFF, 0xFEFF),
    (0xFFA0, 0xFFA0),
    (0xFFF0, 0xFFF8),
    (0x1BCA0, 0x1BCA3),
    (0x1D173, 0x1D17A),
    (0xE0000, 0xE0FFF),
];

fn ignorable(code_point: u32) -> bool {
    char::from_u32(code_point).is_some_and(is_default_ignorable)
}

#[test]
fn both_ends_of_every_default_ignorable_range_are_ignorable() {
    for (first, last) in RANGES {
        assert!(ignorable(first), "U+{first:04X}");
        assert!(ignorable(last), "U+{last:04X}");
    }
}

#[test]
fn the_code_points_just_outside_every_range_are_not_ignorable() {
    for (first, last) in RANGES {
        assert!(!ignorable(first - 1), "U+{:04X}", first - 1);
        assert!(!ignorable(last + 1), "U+{:04X}", last + 1);
    }
}

//! Plaintext directory and list metadata authenticated by a storage manifest.

use std::mem::size_of;

use brain_core::{SubjectId, VECTOR_DIM};
use brain_storage::vector_index::ManifestKind;

// A list row stores its coordinates, radius, and two counters.
const LIST_BYTES: usize = (VECTOR_DIM + 1) * size_of::<f32>() + 2 * size_of::<u64>();
// A calibration point stores a depth and its recall.
const POINT_BYTES: usize = size_of::<u32>() + size_of::<f32>();
// An L0 range stores a list id, first code, and code count.
const RANGE_BYTES: usize = 3 * size_of::<u32>();
// A removed list update is a tag and a list id.
const MIN_UPDATE_BYTES: usize = size_of::<u8>() + size_of::<u32>();
// The shortest chunk entry has two tags, a list id or range count, and a code count.
const MIN_ENTRY_BYTES: usize = 2 * size_of::<u8>() + 2 * size_of::<u32>();
// A delta starts with its tag, epoch, and update count.
pub const DELTA_UPDATES_AT: usize = size_of::<u8>() + size_of::<u64>() + size_of::<u32>();

/// A plaintext manifest payload refusal at a byte offset.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("manifest payload at byte {offset}: {refusal}")]
pub struct PayloadError {
    pub offset: usize,
    pub refusal: PayloadRefusal,
}

impl PayloadError {
    pub fn new(offset: usize, refusal: PayloadRefusal) -> Self {
        Self { offset, refusal }
    }
}

/// The format or directory rule a payload violated.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PayloadRefusal {
    #[error("truncated {0}")]
    Truncated(&'static str),
    #[error("{field} count {count} cannot fit")]
    Count { field: &'static str, count: usize },
    #[error("unknown {field} tag {tag}")]
    Tag { field: &'static str, tag: u8 },
    #[error("payload kind differs from the manifest kind")]
    Kind,
    #[error("bytes after the last payload field")]
    TrailingBytes,
    #[error("invalid list centroid or radius")]
    Geometry,
    #[error("list dead count exceeds its code count")]
    DeadExceedsCodes,
    #[error("list counters overflow the view totals")]
    CounterOverflow,
    #[error("calibration depths must increase and recall must be in [0, 1]")]
    Calibration,
    #[error("L0 ranges must be in list order, disjoint, and within the code count")]
    Range,
    #[error("L0 ranges do not cover the chunk's code count")]
    RangeTotal,
    #[error("list {list} is absent or removed")]
    List { list: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KeyDomain {
    Space,
    Subject(SubjectId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct L0Range {
    pub list: u32,
    pub first_code: u32,
    pub codes: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChunkLevel {
    L0(Box<[L0Range]>),
    L1 { list: u32 },
}

/// The directory entry for a chunk named by the storage manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkEntry {
    domain: KeyDomain,
    level: ChunkLevel,
    codes: u32,
}

impl ChunkEntry {
    pub fn new(domain: KeyDomain, level: ChunkLevel, codes: u32) -> Result<Self, PayloadError> {
        let entry = Self {
            domain,
            level,
            codes,
        };
        entry.validate(0)?;
        Ok(entry)
    }

    pub fn domain(&self) -> KeyDomain {
        self.domain
    }

    pub fn level(&self) -> &ChunkLevel {
        &self.level
    }

    pub fn codes(&self) -> u32 {
        self.codes
    }

    fn ranges_at(&self) -> usize {
        let subject_bytes = match self.domain {
            KeyDomain::Space => 0,
            KeyDomain::Subject(_) => size_of::<u128>(),
        };
        // Domain and level tags, optional subject id, and the L0 range count.
        2 * size_of::<u8>() + subject_bytes + size_of::<u32>()
    }

    pub fn wire_len(&self) -> usize {
        self.ranges_at()
            + match &self.level {
                ChunkLevel::L1 { .. } => 0,
                ChunkLevel::L0(ranges) => ranges.len() * RANGE_BYTES,
            }
            + size_of::<u32>()
    }

    fn validate(&self, offset: usize) -> Result<(), PayloadError> {
        let ChunkLevel::L0(ranges) = &self.level else {
            return Ok(());
        };
        let start = offset + self.ranges_at();
        count_u32(ranges.len(), "L0 ranges", start - size_of::<u32>())?;
        let mut previous_list = None;
        let mut end = 0;
        let mut total = 0;
        for (i, range) in ranges.iter().enumerate() {
            let next_end = range.first_code.checked_add(range.codes);
            if previous_list.is_some_and(|list| range.list < list)
                || range.first_code < end
                || next_end.is_none_or(|last| last > self.codes)
            {
                return Err(PayloadError::new(
                    start + i * RANGE_BYTES,
                    PayloadRefusal::Range,
                ));
            }
            end = next_end.unwrap();
            previous_list = Some(range.list);
            // Disjoint ranges within the chunk cannot sum to more than its code count.
            total += range.codes;
        }
        if total != self.codes {
            return Err(PayloadError::new(
                start + ranges.len() * RANGE_BYTES,
                PayloadRefusal::RangeTotal,
            ));
        }
        Ok(())
    }

    fn read(input: &mut Reader<'_>) -> Result<Self, PayloadError> {
        let offset = input.offset();
        let domain = match input.tag("key domain")? {
            false => KeyDomain::Space,
            true => {
                let id = u128::from_le_bytes(input.take("subject id")?);
                KeyDomain::Subject(SubjectId::from_bytes(id.to_be_bytes()))
            }
        };
        let level = if input.tag("chunk level")? {
            ChunkLevel::L1 {
                list: input.u32("L1 list")?,
            }
        } else {
            let at = input.offset();
            let count = input.u32("L0 range count")? as usize;
            input.bound(count, RANGE_BYTES, "L0 ranges", at)?;
            let mut ranges = Vec::with_capacity(count);
            for _ in 0..count {
                ranges.push(L0Range {
                    list: input.u32("L0 list")?,
                    first_code: input.u32("L0 first code")?,
                    codes: input.u32("L0 code count")?,
                });
            }
            ChunkLevel::L0(ranges.into_boxed_slice())
        };
        let entry = Self {
            domain,
            level,
            codes: input.u32("chunk code count")?,
        };
        entry.validate(offset)?;
        Ok(entry)
    }
}

/// A list's centroid, radius, and accounting at one publication.
#[derive(Debug, Clone, PartialEq)]
pub struct ListRow {
    centroid: [f32; VECTOR_DIM],
    radius: f32,
    codes: u64,
    dead: u64,
}

impl ListRow {
    pub fn into_parts(self) -> ([f32; VECTOR_DIM], f32, u64, u64) {
        (self.centroid, self.radius, self.codes, self.dead)
    }

    fn checked(
        centroid: [f32; VECTOR_DIM],
        radius: f32,
        codes: u64,
        dead: u64,
        offset: usize,
    ) -> Result<Self, PayloadError> {
        if let Some(index) = centroid.iter().position(|value| !value.is_finite()) {
            return Err(PayloadError::new(
                offset + index * size_of::<f32>(),
                PayloadRefusal::Geometry,
            ));
        }
        if !radius.is_finite() || radius < 0.0 {
            return Err(PayloadError::new(
                offset + VECTOR_DIM * size_of::<f32>(),
                PayloadRefusal::Geometry,
            ));
        }
        if dead > codes {
            return Err(PayloadError::new(
                offset + LIST_BYTES - size_of::<u64>(),
                PayloadRefusal::DeadExceedsCodes,
            ));
        }
        Ok(Self {
            centroid,
            radius,
            codes,
            dead,
        })
    }

    fn read(input: &mut Reader<'_>) -> Result<Self, PayloadError> {
        let offset = input.offset();
        let mut centroid = [0.0; VECTOR_DIM];
        for cell in &mut centroid {
            *cell = input.f32("centroid coordinate")?;
        }
        let radius = input.f32("list radius")?;
        let codes = input.u64("list code count")?;
        let dead = input.u64("list dead count")?;
        Self::checked(centroid, radius, codes, dead, offset)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ListUpdate {
    Set { list: u32, row: Box<ListRow> },
    Removed { list: u32 },
}

impl ListUpdate {
    pub fn wire_len(&self) -> usize {
        MIN_UPDATE_BYTES
            + match self {
                Self::Set { .. } => LIST_BYTES,
                Self::Removed { .. } => 0,
            }
    }

    fn read(input: &mut Reader<'_>) -> Result<Self, PayloadError> {
        let offset = input.offset();
        match input.byte("list update tag")? {
            0x01 => Ok(Self::Set {
                list: input.u32("updated list")?,
                row: Box::new(ListRow::read(input)?),
            }),
            0x02 => Ok(Self::Removed {
                list: input.u32("removed list")?,
            }),
            tag => Err(PayloadError::new(
                offset,
                PayloadRefusal::Tag {
                    field: "list update",
                    tag,
                },
            )),
        }
    }
}

/// Depth-to-recall points in strictly increasing depth order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Calibration(Box<[(u32, f32)]>);

impl Calibration {
    pub fn new(points: Box<[(u32, f32)]>) -> Result<Self, PayloadError> {
        Self::checked(points, 0)
    }

    pub fn points(&self) -> &[(u32, f32)] {
        &self.0
    }

    fn checked(points: Box<[(u32, f32)]>, offset: usize) -> Result<Self, PayloadError> {
        if u16::try_from(points.len()).is_err() {
            return Err(PayloadError::new(
                offset,
                PayloadRefusal::Count {
                    field: "calibration points",
                    count: points.len(),
                },
            ));
        }
        let mut previous = None;
        for (index, &(depth, recall)) in points.iter().enumerate() {
            if previous.is_some_and(|last| last >= depth) || !(0.0..=1.0).contains(&recall) {
                return Err(PayloadError::new(
                    offset + size_of::<u16>() + index * POINT_BYTES,
                    PayloadRefusal::Calibration,
                ));
            }
            previous = Some(depth);
        }
        Ok(Self(points))
    }

    fn read(input: &mut Reader<'_>) -> Result<Self, PayloadError> {
        let offset = input.offset();
        let count = u16::from_le_bytes(input.take("calibration count")?) as usize;
        input.bound(count, POINT_BYTES, "calibration points", offset)?;
        let mut points = Vec::with_capacity(count);
        for _ in 0..count {
            points.push((
                input.u32("calibration depth")?,
                input.f32("calibration recall")?,
            ));
        }
        Self::checked(points.into_boxed_slice(), offset)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ManifestPayload {
    Base {
        erasure_epoch: u64,
        rotation_seed: u64,
        lists: Vec<ListRow>,
        calibration: Calibration,
        chunks: Vec<ChunkEntry>,
    },
    Delta {
        erasure_epoch: u64,
        updates: Vec<ListUpdate>,
        chunks: Vec<ChunkEntry>,
        calibration: Option<Calibration>,
    },
}

impl ManifestPayload {
    pub fn decode(
        kind: ManifestKind,
        plaintext: &[u8],
        added_len: usize,
    ) -> Result<Self, PayloadError> {
        let mut input = Reader {
            remaining: plaintext,
            len: plaintext.len(),
        };
        let is_base = match input.byte("payload kind")? {
            0x01 => true,
            0x02 => false,
            tag => {
                return Err(PayloadError::new(
                    0,
                    PayloadRefusal::Tag {
                        field: "payload kind",
                        tag,
                    },
                ))
            }
        };
        if is_base != (kind == ManifestKind::Base) {
            return Err(PayloadError::new(0, PayloadRefusal::Kind));
        }
        let erasure_epoch = input.u64("erasure epoch")?;
        let payload = if is_base {
            let rotation_seed = input.u64("rotation seed")?;
            let offset = input.offset();
            let count = input.u32("list count")? as usize;
            input.bound(count, LIST_BYTES, "lists", offset)?;
            let mut lists = Vec::with_capacity(count);
            for _ in 0..count {
                lists.push(ListRow::read(&mut input)?);
            }
            let calibration = Calibration::read(&mut input)?;
            let chunks = input.chunks(added_len)?;
            Self::Base {
                erasure_epoch,
                rotation_seed,
                lists,
                calibration,
                chunks,
            }
        } else {
            let offset = input.offset();
            let count = input.u32("list update count")? as usize;
            input.bound(count, MIN_UPDATE_BYTES, "list updates", offset)?;
            // A count alone does not reserve space for variable-width entries.
            let mut updates = Vec::new();
            for _ in 0..count {
                updates.push(ListUpdate::read(&mut input)?);
            }
            let chunks = input.chunks(added_len)?;
            let calibration = if input.tag("calibration presence")? {
                Some(Calibration::read(&mut input)?)
            } else {
                None
            };
            Self::Delta {
                erasure_epoch,
                updates,
                chunks,
                calibration,
            }
        };
        if !input.remaining.is_empty() {
            return Err(PayloadError::new(
                input.offset(),
                PayloadRefusal::TrailingBytes,
            ));
        }
        Ok(payload)
    }
}

fn base_lists_at() -> usize {
    // Base tag, epoch, rotation seed, and list count.
    size_of::<u8>() + 2 * size_of::<u64>() + size_of::<u32>()
}

pub fn base_chunks_at(lists: usize, calibration: &Calibration) -> usize {
    base_lists_at()
        + lists * LIST_BYTES
        + size_of::<u16>()
        + calibration.points().len() * POINT_BYTES
}

fn count_u32(count: usize, field: &'static str, offset: usize) -> Result<u32, PayloadError> {
    u32::try_from(count)
        .map_err(|_| PayloadError::new(offset, PayloadRefusal::Count { field, count }))
}

struct Reader<'a> {
    remaining: &'a [u8],
    len: usize,
}

impl Reader<'_> {
    fn offset(&self) -> usize {
        self.len - self.remaining.len()
    }

    fn take<const N: usize>(&mut self, field: &'static str) -> Result<[u8; N], PayloadError> {
        let (value, rest) = self
            .remaining
            .split_first_chunk()
            .ok_or_else(|| PayloadError::new(self.offset(), PayloadRefusal::Truncated(field)))?;
        self.remaining = rest;
        Ok(*value)
    }

    fn byte(&mut self, field: &'static str) -> Result<u8, PayloadError> {
        Ok(self.take::<1>(field)?[0])
    }

    fn tag(&mut self, field: &'static str) -> Result<bool, PayloadError> {
        let offset = self.offset();
        match self.byte(field)? {
            0 => Ok(false),
            1 => Ok(true),
            tag => Err(PayloadError::new(
                offset,
                PayloadRefusal::Tag { field, tag },
            )),
        }
    }

    fn u32(&mut self, field: &'static str) -> Result<u32, PayloadError> {
        Ok(u32::from_le_bytes(self.take(field)?))
    }

    fn u64(&mut self, field: &'static str) -> Result<u64, PayloadError> {
        Ok(u64::from_le_bytes(self.take(field)?))
    }

    fn f32(&mut self, field: &'static str) -> Result<f32, PayloadError> {
        Ok(f32::from_le_bytes(self.take(field)?))
    }

    fn bound(
        &self,
        count: usize,
        min_bytes: usize,
        field: &'static str,
        offset: usize,
    ) -> Result<(), PayloadError> {
        if count > self.remaining.len() / min_bytes {
            return Err(PayloadError::new(
                offset,
                PayloadRefusal::Count { field, count },
            ));
        }
        Ok(())
    }

    fn chunks(&mut self, count: usize) -> Result<Vec<ChunkEntry>, PayloadError> {
        self.bound(count, MIN_ENTRY_BYTES, "chunk entries", self.offset())?;
        let mut entries = Vec::new();
        for _ in 0..count {
            entries.push(ChunkEntry::read(self)?);
        }
        Ok(entries)
    }
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the builder encodes payloads when disk IVF is wired"
    )
)]
mod encode {
    use super::*;

    impl ChunkEntry {
        fn write(&self, out: &mut Vec<u8>) {
            // Domain tags are space (0x00) and subject (0x01 + u128 LE).
            match self.domain {
                KeyDomain::Space => out.push(0x00),
                KeyDomain::Subject(subject) => {
                    out.push(0x01);
                    out.extend(u128::from_be_bytes(subject.to_bytes()).to_le_bytes());
                }
            }
            // Level tags are L0 (0x00 + ranges) and L1 (0x01 + list id).
            match &self.level {
                ChunkLevel::L0(ranges) => {
                    out.push(0x00);
                    out.extend((ranges.len() as u32).to_le_bytes());
                    for range in ranges {
                        out.extend(range.list.to_le_bytes());
                        out.extend(range.first_code.to_le_bytes());
                        out.extend(range.codes.to_le_bytes());
                    }
                }
                ChunkLevel::L1 { list } => {
                    out.push(0x01);
                    out.extend(list.to_le_bytes());
                }
            }
            out.extend(self.codes.to_le_bytes());
        }
    }

    impl ListRow {
        pub fn new(
            centroid: [f32; VECTOR_DIM],
            radius: f32,
            codes: u64,
            dead: u64,
        ) -> Result<Self, PayloadError> {
            Self::checked(centroid, radius, codes, dead, 0)
        }

        fn write(&self, out: &mut Vec<u8>) {
            for value in &self.centroid {
                out.extend(value.to_le_bytes());
            }
            out.extend(self.radius.to_le_bytes());
            out.extend(self.codes.to_le_bytes());
            out.extend(self.dead.to_le_bytes());
        }
    }

    impl ListUpdate {
        fn write(&self, out: &mut Vec<u8>) {
            // Update tags are Set (0x01 + id and row) and Removed (0x02 + id).
            match self {
                Self::Set { list, row } => {
                    out.push(0x01);
                    out.extend(list.to_le_bytes());
                    row.write(out);
                }
                Self::Removed { list } => {
                    out.push(0x02);
                    out.extend(list.to_le_bytes());
                }
            }
        }
    }

    impl Calibration {
        fn write(&self, out: &mut Vec<u8>) {
            out.extend((self.0.len() as u16).to_le_bytes());
            for (depth, recall) in &self.0 {
                out.extend(depth.to_le_bytes());
                out.extend(recall.to_le_bytes());
            }
        }
    }

    impl ManifestPayload {
        /// Encode chunk entries in the same order as the storage manifest's added pointers.
        pub fn encode(&self) -> Result<Vec<u8>, PayloadError> {
            let mut out = Vec::new();
            // Payload tags are Base (0x01) and Delta (0x02).
            match self {
                Self::Base {
                    erasure_epoch,
                    rotation_seed,
                    lists,
                    calibration,
                    chunks,
                } => {
                    out.push(0x01);
                    out.extend(erasure_epoch.to_le_bytes());
                    out.extend(rotation_seed.to_le_bytes());
                    out.extend(count_u32(lists.len(), "lists", out.len())?.to_le_bytes());
                    for row in lists {
                        row.write(&mut out);
                    }
                    calibration.write(&mut out);
                    for entry in chunks {
                        entry.write(&mut out);
                    }
                }
                Self::Delta {
                    erasure_epoch,
                    updates,
                    chunks,
                    calibration,
                } => {
                    out.push(0x02);
                    out.extend(erasure_epoch.to_le_bytes());
                    out.extend(count_u32(updates.len(), "list updates", out.len())?.to_le_bytes());
                    for update in updates {
                        update.write(&mut out);
                    }
                    for entry in chunks {
                        entry.write(&mut out);
                    }
                    // The optional calibration starts with a presence byte (0 or 1).
                    out.push(u8::from(calibration.is_some()));
                    if let Some(curve) = calibration {
                        curve.write(&mut out);
                    }
                }
            }
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_payload_round_trips_through_its_codec() {
        let subject = SubjectId::from_bytes(std::array::from_fn(|i| i as u8));
        let row = ListRow::new([0.25; VECTOR_DIM], 1.5, 4, 3).unwrap();
        let curve = Calibration::new(vec![(1, 0.75), (3, 1.0)].into()).unwrap();
        let l0 = ChunkEntry::new(
            KeyDomain::Subject(subject),
            ChunkLevel::L0(
                vec![
                    L0Range {
                        list: 0,
                        first_code: 0,
                        codes: 2,
                    },
                    L0Range {
                        list: 1,
                        first_code: 2,
                        codes: 3,
                    },
                ]
                .into(),
            ),
            5,
        )
        .unwrap();
        let l1 = ChunkEntry::new(KeyDomain::Space, ChunkLevel::L1 { list: 0 }, 2).unwrap();
        let base = ManifestPayload::Base {
            erasure_epoch: 1,
            rotation_seed: 2,
            lists: vec![row.clone()],
            calibration: curve.clone(),
            chunks: vec![l1.clone(), l0.clone()],
        };
        let delta = ManifestPayload::Delta {
            erasure_epoch: 2,
            updates: vec![
                ListUpdate::Set {
                    list: 1,
                    row: Box::new(row),
                },
                ListUpdate::Removed { list: 0 },
            ],
            chunks: vec![l0, l1],
            calibration: Some(curve),
        };
        for (kind, payload) in [
            (ManifestKind::Base, base),
            (ManifestKind::Delta { base: 1 }, delta),
        ] {
            let bytes = payload.encode().unwrap();
            assert_eq!(ManifestPayload::decode(kind, &bytes, 2).unwrap(), payload);
        }
    }

    #[test]
    fn a_count_larger_than_the_remaining_bytes_is_refused_before_allocating() {
        let mut base = vec![0x01];
        base.extend(1_u64.to_le_bytes());
        base.extend(2_u64.to_le_bytes());
        base.extend(u32::MAX.to_le_bytes());
        assert_eq!(
            ManifestPayload::decode(ManifestKind::Base, &base, 0).unwrap_err(),
            PayloadError::new(
                base_lists_at() - size_of::<u32>(),
                PayloadRefusal::Count {
                    field: "lists",
                    count: u32::MAX as usize,
                }
            )
        );
        let mut delta = vec![0x02];
        delta.extend(1_u64.to_le_bytes());
        delta.extend(u32::MAX.to_le_bytes());
        assert_eq!(
            ManifestPayload::decode(ManifestKind::Delta { base: 1 }, &delta, 0).unwrap_err(),
            PayloadError::new(
                DELTA_UPDATES_AT - size_of::<u32>(),
                PayloadRefusal::Count {
                    field: "list updates",
                    count: u32::MAX as usize,
                }
            )
        );
        let empty = ManifestPayload::Delta {
            erasure_epoch: 0,
            updates: vec![],
            chunks: vec![],
            calibration: None,
        }
        .encode()
        .unwrap();
        assert_eq!(
            ManifestPayload::decode(ManifestKind::Delta { base: 1 }, &empty, usize::MAX)
                .unwrap_err(),
            PayloadError::new(
                DELTA_UPDATES_AT,
                PayloadRefusal::Count {
                    field: "chunk entries",
                    count: usize::MAX,
                }
            )
        );
    }

    #[test]
    fn an_l0_entry_with_overlapping_ranges_is_refused() {
        let level = ChunkLevel::L0(
            vec![
                L0Range {
                    list: 0,
                    first_code: 0,
                    codes: 2,
                },
                L0Range {
                    list: 1,
                    first_code: 1,
                    codes: 2,
                },
            ]
            .into(),
        );
        let error = ChunkEntry::new(KeyDomain::Space, level.clone(), 4).unwrap_err();
        assert_eq!(error.refusal, PayloadRefusal::Range);

        // Feed the same malformed range table through the wire reader.
        let corrupted = ManifestPayload::Delta {
            erasure_epoch: 1,
            updates: vec![],
            chunks: vec![ChunkEntry {
                domain: KeyDomain::Space,
                level,
                codes: 4,
            }],
            calibration: None,
        }
        .encode()
        .unwrap();
        let decoded =
            ManifestPayload::decode(ManifestKind::Delta { base: 1 }, &corrupted, 1).unwrap_err();
        assert_eq!(decoded.offset, DELTA_UPDATES_AT + error.offset);
        assert_eq!(decoded.refusal, PayloadRefusal::Range);
    }

    #[test]
    fn a_payload_refuses_kind_mismatches_and_trailing_bytes() {
        let mut encoded = ManifestPayload::Delta {
            erasure_epoch: 0,
            updates: vec![],
            chunks: vec![],
            calibration: None,
        }
        .encode()
        .unwrap();
        assert_eq!(
            ManifestPayload::decode(ManifestKind::Base, &encoded, 0)
                .unwrap_err()
                .refusal,
            PayloadRefusal::Kind
        );
        encoded.push(0);
        assert_eq!(
            ManifestPayload::decode(ManifestKind::Delta { base: 1 }, &encoded, 0)
                .unwrap_err()
                .refusal,
            PayloadRefusal::TrailingBytes
        );
    }
}

//! A space generation's similarity calibrations: one
//! [`SimilarityCalibration`] per (embedding model, population), measured from
//! the generation's own arbitrary pairs.
//!
//! A record that measured pairs folds them in through
//! [`observe_calibration`] in the transaction that applies it, so the stored
//! calibration is exactly the fold of the applied records in LSN order and a
//! replay rebuilds it. A generation, model or population with no row is cold.

use brain_core::similarity_calibration::{
    CalibrationDecodeError, SimilarityCalibration, SimilarityPopulation,
};
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

/// Embedding-model fingerprint, then population byte.
const CALIBRATIONS: TableDefinition<[u8; 17], &[u8]> =
    TableDefinition::new("__similarity_calibration");

#[derive(Debug, thiserror::Error)]
pub enum SimilarityCalibrationError {
    #[error("redb table: {0}")]
    Table(#[from] redb::TableError),
    #[error("redb storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("stored similarity calibration: {0}")]
    Corrupt(#[from] CalibrationDecodeError),
}

/// One measured arbitrary pair: its score and the draw derived from its
/// identity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairSample {
    score: f32,
    draw: u64,
}

impl PairSample {
    pub fn new(score: f32, draw: u64) -> Self {
        Self { score, draw }
    }
    pub fn score(&self) -> f32 {
        self.score
    }
    pub fn draw(&self) -> u64 {
        self.draw
    }
}

fn key(model: [u8; 16], population: SimilarityPopulation) -> [u8; 17] {
    let mut key = [0u8; 17];
    key[..16].copy_from_slice(&model);
    key[16] = population.to_byte();
    key
}

fn decode(bytes: Option<&[u8]>) -> Result<SimilarityCalibration, SimilarityCalibrationError> {
    Ok(bytes
        .map(SimilarityCalibration::decode)
        .transpose()?
        .unwrap_or_default())
}

/// Creates the calibration table for a fresh generation.
pub fn materialize_similarity_tables(wtxn: &WriteTransaction) -> Result<(), redb::TableError> {
    wtxn.open_table(CALIBRATIONS)?;
    Ok(())
}

/// The calibration of `population` under `model` as `txn` sees it; cold when
/// none was measured.
pub fn read_calibration(
    txn: &ReadTransaction,
    model: [u8; 16],
    population: SimilarityPopulation,
) -> Result<SimilarityCalibration, SimilarityCalibrationError> {
    let table = match txn.open_table(CALIBRATIONS) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(SimilarityCalibration::cold()),
        Err(error) => return Err(error.into()),
    };
    let row = table.get(key(model, population))?;
    decode(row.as_ref().map(|row| row.value()))
}

/// The calibration of `population` under `model` inside a write transaction.
pub fn read_calibration_in_txn(
    txn: &WriteTransaction,
    model: [u8; 16],
    population: SimilarityPopulation,
) -> Result<SimilarityCalibration, SimilarityCalibrationError> {
    let table = txn.open_table(CALIBRATIONS)?;
    let row = table.get(key(model, population))?;
    decode(row.as_ref().map(|row| row.value()))
}

/// Folds `samples` into the stored calibration of `population` under
/// `model`, in order. Constant work per sample.
pub fn observe_calibration(
    txn: &WriteTransaction,
    model: [u8; 16],
    population: SimilarityPopulation,
    samples: &[PairSample],
) -> Result<(), SimilarityCalibrationError> {
    if samples.is_empty() {
        return Ok(());
    }
    let mut table = txn.open_table(CALIBRATIONS)?;
    let key = key(model, population);
    let mut calibration = {
        let row = table.get(key)?;
        decode(row.as_ref().map(|row| row.value()))?
    };
    for sample in samples {
        calibration.observe(sample.score, sample.draw);
    }
    table.insert(key, calibration.encode().as_slice())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::similarity_calibration::{SimilarityJudgement, SAMPLE};
    use redb::ReadableDatabase;

    fn db() -> redb::Database {
        redb::Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap()
    }

    #[test]
    fn a_generation_with_no_measured_pairs_is_cold_for_every_model() {
        let db = db();
        let read = db.begin_read().unwrap();
        let calibration =
            read_calibration(&read, [7; 16], SimilarityPopulation::MemoryText).unwrap();
        assert_eq!(calibration.judge(1.0), SimilarityJudgement::Uncalibrated);
    }

    #[test]
    fn stored_calibration_is_the_fold_of_committed_samples_per_model_and_population() {
        let db = db();
        let samples: Vec<PairSample> = (0..SAMPLE as u64)
            .map(|i| PairSample::new(i as f32 / 100.0, i))
            .collect();
        let write = db.begin_write().unwrap();
        materialize_similarity_tables(&write).unwrap();
        observe_calibration(&write, [1; 16], SimilarityPopulation::MemoryText, &samples).unwrap();
        write.commit().unwrap();

        let read = db.begin_read().unwrap();
        let stored = read_calibration(&read, [1; 16], SimilarityPopulation::MemoryText).unwrap();
        let mut expected = SimilarityCalibration::cold();
        for sample in &samples {
            expected.observe(sample.score(), sample.draw());
        }
        assert_eq!(stored, expected);
        assert!(stored.related(1.0));
        let other_model =
            read_calibration(&read, [2; 16], SimilarityPopulation::MemoryText).unwrap();
        let other_population =
            read_calibration(&read, [1; 16], SimilarityPopulation::EntityName).unwrap();
        assert_eq!(other_model, SimilarityCalibration::cold());
        assert_eq!(other_population, SimilarityCalibration::cold());
    }

    #[test]
    fn an_uncommitted_fold_leaves_the_stored_calibration_unchanged() {
        let db = db();
        {
            let write = db.begin_write().unwrap();
            observe_calibration(
                &write,
                [1; 16],
                SimilarityPopulation::MemoryText,
                &[PairSample::new(0.5, 1)],
            )
            .unwrap();
            write.abort().unwrap();
        }
        let read = db.begin_read().unwrap();
        let stored = read_calibration(&read, [1; 16], SimilarityPopulation::MemoryText).unwrap();
        assert_eq!(stored.observed(), 0);
    }
}

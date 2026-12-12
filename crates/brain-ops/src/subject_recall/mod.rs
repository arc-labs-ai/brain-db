//! The subject recall lane retrieves memories through statements about resolved subjects.

mod limits;

pub use limits::{SubjectRecallLimitError, SubjectRecallLimits, MAX_NAME_WINDOW};

mod detect;
mod scorer;

pub use detect::{detect_subjects, SubjectCandidates};
pub use scorer::{SubjectRanking, SubjectRecall, SubjectWork, SUBJECT_LANE_TAG};

#[cfg(test)]
mod tests;

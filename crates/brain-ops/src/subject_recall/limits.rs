use std::fmt;

pub const MAX_NAME_WINDOW: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubjectRecallLimits {
    max_subjects: usize,
    max_cue_tokens: usize,
    max_name_probes: usize,
    per_subject_window: usize,
    request_window: usize,
}

impl SubjectRecallLimits {
    pub fn new(
        max_subjects: usize,
        max_cue_tokens: usize,
        max_name_probes: usize,
        per_subject_window: usize,
        request_window: usize,
    ) -> Result<Self, SubjectRecallLimitError> {
        for (setting, found, min, max) in [
            ("max_subjects", max_subjects, 0, 8),
            ("max_cue_tokens", max_cue_tokens, 1, 64),
            ("max_name_probes", max_name_probes, 1, 2048),
            ("per_subject_window", per_subject_window, 1, 256),
            ("request_window", request_window, 1, 512),
        ] {
            if !(min..=max).contains(&found) {
                return Err(SubjectRecallLimitError::OutOfRange {
                    setting,
                    min,
                    max,
                    found,
                });
            }
        }
        if per_subject_window > request_window {
            return Err(SubjectRecallLimitError::WindowsInverted {
                per_subject: per_subject_window,
                request: request_window,
            });
        }
        let required = Self::windows(max_cue_tokens) + 4 * max_subjects;
        if max_name_probes < required {
            return Err(SubjectRecallLimitError::ProbesBelowCue {
                required,
                found: max_name_probes,
            });
        }
        Ok(Self {
            max_subjects,
            max_cue_tokens,
            max_name_probes,
            per_subject_window,
            request_window,
        })
    }

    pub fn max_subjects(self) -> usize {
        self.max_subjects
    }

    pub fn max_cue_tokens(self) -> usize {
        self.max_cue_tokens
    }

    pub fn max_name_probes(self) -> usize {
        self.max_name_probes
    }

    pub fn per_subject_window(self) -> usize {
        self.per_subject_window
    }

    pub fn request_window(self) -> usize {
        self.request_window
    }

    pub fn enabled(self) -> bool {
        self.max_subjects > 0
    }

    pub fn windows(tokens: usize) -> usize {
        (0..MAX_NAME_WINDOW)
            .map(|offset| tokens.saturating_sub(offset))
            .sum()
    }
}

impl Default for SubjectRecallLimits {
    fn default() -> Self {
        Self::new(4, 32, 256, 64, 128).expect("default subject recall limits are valid")
    }
}

#[derive(Debug)]
pub enum SubjectRecallLimitError {
    OutOfRange {
        setting: &'static str,
        min: usize,
        max: usize,
        found: usize,
    },
    WindowsInverted {
        per_subject: usize,
        request: usize,
    },
    ProbesBelowCue {
        required: usize,
        found: usize,
    },
}

impl fmt::Display for SubjectRecallLimitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfRange {
                setting,
                min,
                max,
                found,
            } => write!(f, "{setting} must be in {min}..={max}, got {found}"),
            Self::WindowsInverted {
                per_subject,
                request,
            } => write!(
                f,
                "per_subject_window ({per_subject}) must be at most request_window ({request})"
            ),
            Self::ProbesBelowCue { required, found } => {
                write!(
                    f,
                    "max_name_probes must be at least {required}, got {found}"
                )
            }
        }
    }
}

impl std::error::Error for SubjectRecallLimitError {}

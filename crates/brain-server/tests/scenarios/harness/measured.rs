//! Texts with the vectors a real embedding model gave them, for scenarios
//! whose verdict rests on how close a model places a cue to a memory's
//! questions, statements and contrast questions.
//!
//! Each text was embedded by text-embedding-3-small at 1024 dimensions and
//! cut to its 256-wide statement-vector prefix, normalised; the vectors are
//! written in the texts' own basis (the Cholesky factor of their cosine
//! matrix), so every pairwise cosine is the measured one to within 1e-5.
//! The statement texts are the statements' rendered embedding text:
//! subject, predicate, object. The first memory, its statements and the
//! answered question "What role did Priya Raman take at Halcyon Robotics?"
//! reproduce a live one-memory recall: cue to memory 0.633, to that question
//! 0.698, to the closest statement 0.748.

pub const MEASURED: [(&str, [f32; 19]); 19] = [
    (
        "On 14 March 2026, Priya Raman joined Halcyon Robotics as its head of research.",
        [
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0,
        ],
    ),
    (
        "Priya Raman join Halcyon Robotics",
        [
            0.80623, 0.5916, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
        ],
    ),
    (
        "Priya Raman role head of research",
        [
            0.65322, 0.2011, 0.72998, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
        ],
    ),
    (
        "When did Priya Raman join Halcyon Robotics?",
        [
            0.86538, 0.35313, -0.10804, 0.33875, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0,
        ],
    ),
    (
        "What role did Priya Raman take at Halcyon Robotics?",
        [
            0.80006, 0.35211, 0.06181, 0.29354, 0.38201, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
    ),
    (
        "Who is the head of research at Halcyon Robotics?",
        [
            0.67029, 0.12233, -0.07244, -0.09488, 0.16929, 0.70202, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
    ),
    (
        "When did Priya Raman leave Halcyon Robotics?",
        [
            0.8313, 0.25085, -0.04534, 0.31929, 0.10965, -0.02866, 0.35941, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
    ),
    (
        "What role did Priya Raman take at Vireo Labs?",
        [
            0.61402, 0.25248, 0.32886, 0.2664, 0.20885, -0.09849, 0.03122, 0.57081, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
    ),
    (
        "The community garden on Elm Street harvested forty kilos of tomatoes this summer.",
        [
            0.07337, 0.08795, 0.02539, -0.03543, -0.00983, 0.01743, -0.12869, 0.02402, 0.98359,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
    ),
    (
        "community garden harvest forty kilos of tomatoes",
        [
            0.13594, 0.13372, 0.00691, -0.00809, -0.04164, -0.00934, -0.11512, 0.05889, 0.81552,
            0.52906, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
    ),
    (
        "community garden location Elm Street",
        [
            0.08044, 0.12096, 0.0063, -0.04314, -0.06279, 0.07763, -0.15539, 0.0708, 0.65435,
            0.05289, 0.71197, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
    ),
    (
        "How many kilos of tomatoes did the Elm Street garden harvest?",
        [
            0.06222, 0.01429, 0.07673, 0.0963, 0.05862, 0.02279, -0.05506, 0.00538, 0.79217,
            0.07101, 0.03909, 0.58279, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
    ),
    (
        "What did the community garden on Elm Street harvest this summer?",
        [
            0.08498, 0.0829, 0.03923, 0.00404, 0.03189, 0.0868, -0.07236, -0.00281, 0.82531,
            -0.01552, 0.23978, 0.02654, 0.48061, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
    ),
    (
        "Where is the community garden?",
        [
            0.07169, 0.10605, -0.01558, 0.00921, -0.0347, 0.10914, -0.15994, 0.09006, 0.55345,
            0.1598, 0.37462, -0.14593, 0.09897, 0.65818, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
    ),
    (
        "Who runs the community garden?",
        [
            0.13321, 0.13003, 0.10101, -0.04863, 0.05626, 0.24801, -0.19361, 0.10158, 0.51226,
            0.17377, 0.29482, -0.12546, 0.18532, 0.37698, 0.51825, 0.0, 0.0, 0.0, 0.0,
        ],
    ),
    (
        "What other vegetables grow in the garden?",
        [
            0.13028, 0.06641, 0.05835, -0.02516, 0.07167, 0.01683, -0.14419, 0.05716, 0.40866,
            0.21044, 0.09952, 0.04221, 0.16243, 0.23823, 0.04217, 0.79826, 0.0, 0.0, 0.0,
        ],
    ),
    (
        "Where does Priya Raman work?",
        [
            0.6326, 0.20915, 0.40147, 0.23617, 0.06269, -0.24638, 0.04395, 0.11994, 0.01064,
            -0.052, 0.01124, -0.05881, -0.03101, 0.11278, -0.00845, -0.02567, 0.48719, 0.0, 0.0,
        ],
    ),
    (
        "What colour is the sky on Mars?",
        [
            0.08658, 0.01822, 0.00242, 0.07125, -0.01212, 0.22116, -0.09953, 0.14008, 0.14969,
            0.02991, 0.01795, 0.16964, -0.02022, -0.00703, -0.08235, 0.10093, 0.11491, 0.90856,
            0.0,
        ],
    ),
    (
        "Where does Arjun Mehta work?",
        [
            0.30218, 0.18054, 0.15405, 0.05542, 0.0539, 0.1466, -0.00265, 0.13559, 0.14756,
            -0.04294, 0.08854, -0.08095, -0.0184, 0.13927, 0.00441, 0.02463, 0.28476, 0.04263,
            0.81561,
        ],
    ),
];

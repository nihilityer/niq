//! 概率决策模块。

mod dataset;
mod head;
mod json;
mod prompt;
mod types;

pub use dataset::DatasetRecord;
pub use head::{
    DecisionAnswer, DecisionHead, HeadConfig, Temperatures, build_answer,
    compute_model_fingerprint, softmax_with_temp,
};
pub use json::{JVal, MapEntries, python_json_dumps, strip_asset_refs};
pub use prompt::{
    DECISION_SUFFIX, DEFAULT_NUM_SLOTS, DecisionPrompt, IMAGE_PLACEHOLDER, build_state_prefix_text,
};
pub use types::{DecisionJobSpec, DecisionOutput, JobKind, QuestionType};

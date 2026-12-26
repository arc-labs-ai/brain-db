//! The consolidation prompt builder.
//!
//! The space consolidation adapter uses this one prompt. It is hard-coded:
//! no configuration carries a prompt knob, so there is nothing an operator
//! can override.

#![cfg(target_os = "linux")]

const SYSTEM_PROMPT: &str =
    "You are a memory consolidation system. Below are several memories from the same context. \
     Summarize them into a single, concise paragraph that captures the key information.";

/// Build the user-side prompt from a slice of memory texts. Returns
/// `(system_prompt, user_prompt)` for a chat request's system and user
/// messages.
pub fn build_consolidation_prompt(memories: &[&str]) -> (&'static str, String) {
    let mut user = String::with_capacity(64 + memories.iter().map(|m| m.len() + 8).sum::<usize>());
    user.push_str("Memories:\n");
    for (idx, memory) in memories.iter().enumerate() {
        // Indices match the spec's "1.", "2." formatting.
        user.push_str(&format!("{}. {}\n", idx + 1, memory.trim()));
    }
    user.push_str("\nSummary:");
    (SYSTEM_PROMPT, user)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_consolidation_prompt_numbers_memories() {
        let (system, user) = build_consolidation_prompt(&["a", "b", "c"]);
        assert!(system.contains("memory consolidation system"));
        assert!(user.contains("1. a"));
        assert!(user.contains("2. b"));
        assert!(user.contains("3. c"));
        assert!(user.ends_with("Summary:"));
    }

    #[test]
    fn build_consolidation_prompt_trims_memory_text() {
        let (_, user) = build_consolidation_prompt(&["   hello\n"]);
        assert!(user.contains("1. hello\n"));
    }
}

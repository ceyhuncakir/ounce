//! Friendly run names such as `brisk-heron-12`.

use crate::util::random_u64;

const ADJECTIVES: &[&str] = &[
    "amber", "ancient", "autumn", "bold", "brave", "bright", "brisk", "calm", "clever", "cosmic",
    "crisp", "curious", "daring", "dawn", "deep", "eager", "early", "electric", "fancy", "fast",
    "gentle", "giddy", "glad", "golden", "happy", "hidden", "icy", "jolly", "keen", "kind",
    "lively", "lucky", "lunar", "mellow", "misty", "noble", "polar", "proud", "quick", "quiet",
    "rapid", "royal", "rustic", "silent", "silver", "smooth", "snowy", "solar", "spry", "steady",
    "stellar", "stoic", "sunny", "swift", "tidy", "vivid", "warm", "wild", "wise", "witty",
    "young", "zany", "zesty", "azure",
];

const NOUNS: &[&str] = &[
    "badger", "beacon", "birch", "breeze", "brook", "canyon", "cedar", "cloud", "comet", "coral",
    "crane", "creek", "dune", "ember", "falcon", "fern", "finch", "fjord", "forest", "fox",
    "glacier", "grove", "harbor", "hawk", "heron", "hill", "island", "jungle", "lake", "lark",
    "lynx", "maple", "meadow", "mesa", "moon", "moss", "otter", "owl", "panda", "peak", "pine",
    "pond", "prairie", "quartz", "raven", "reef", "ridge", "river", "robin", "sage", "sparrow",
    "spruce", "star", "stone", "summit", "thunder", "tiger", "tundra", "valley", "wave", "willow",
    "wolf", "wren", "yak",
];

/// A random two-word name followed by a running number.
pub(crate) fn generate(number: usize) -> String {
    let x = random_u64();
    let adjective = ADJECTIVES[(x % ADJECTIVES.len() as u64) as usize];
    let noun = NOUNS[((x >> 32) % NOUNS.len() as u64) as usize];
    format!("{adjective}-{noun}-{number}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_have_three_parts_and_vary() {
        let names: std::collections::HashSet<String> = (0..50).map(|_| generate(7)).collect();
        assert!(names.len() > 10);
        for name in &names {
            let parts: Vec<&str> = name.split('-').collect();
            assert_eq!(parts.len(), 3, "{name}");
            assert_eq!(parts[2], "7");
        }
    }

    #[test]
    fn word_lists_are_clean() {
        for word in ADJECTIVES.iter().chain(NOUNS) {
            assert!(word.bytes().all(|b| b.is_ascii_lowercase()), "{word}");
        }
        let unique: std::collections::HashSet<_> = ADJECTIVES.iter().collect();
        assert_eq!(unique.len(), ADJECTIVES.len());
        let unique: std::collections::HashSet<_> = NOUNS.iter().collect();
        assert_eq!(unique.len(), NOUNS.len());
    }
}

//! Deterministic byte BPE. Merge the most frequent adjacent pair, with
//! lexicographic tie-breaking, then replace non-overlapping occurrences.
use std::collections::BTreeMap;
#[derive(serde::Serialize, serde::Deserialize, PartialEq)]
pub(super) struct Corpus {
    pub ids: Vec<usize>,
    pub pieces: Vec<Vec<u8>>,
    pub merges: usize,
}
fn merge(ids: &[usize], a: usize, b: usize, token: usize) -> Vec<usize> {
    let mut next = Vec::new();
    let mut i = 0;
    while i < ids.len() {
        if ids[i] == a && ids.get(i + 1) == Some(&b) {
            next.push(token);
            i += 2;
        } else {
            next.push(ids[i]);
            i += 1;
        }
    }
    next
}
impl Corpus {
    pub fn new(text: &str) -> Result<Self, String> {
        Self::fit(text, &mut Vec::new())
    }
    fn fit(text: &str, rules: &mut Vec<(usize, usize)>) -> Result<Self, String> {
        if text.is_empty() {
            return Ok(Self {
                ids: vec![0, 1, 2, 3],
                pieces: b"ABCD".iter().map(|&b| vec![b]).collect(),
                merges: 0,
            });
        }
        if !(16..=65536).contains(&text.len()) {
            return Err("Select 16–65536 UTF-8 bytes".into());
        }
        let mut pieces = Vec::new();
        let mut table = [usize::MAX; 256];
        let mut ids: Vec<_> = text
            .bytes()
            .map(|b| {
                let slot = &mut table[b as usize];
                if *slot == usize::MAX {
                    *slot = pieces.len();
                    pieces.push(vec![b]);
                }
                *slot
            })
            .collect();
        let mut merges = 0;
        for _ in 0..32 {
            if ids.len() < 10 {
                break;
            }
            let mut counts = BTreeMap::new();
            for pair in ids.windows(2) {
                *counts.entry((pair[0], pair[1])).or_insert(0usize) += 1;
            }
            let Some(((a, b), freq)) = counts
                .into_iter()
                .max_by_key(|&(pair, count)| (count, std::cmp::Reverse(pair)))
            else {
                break;
            };
            if freq < 2 {
                break;
            }
            rules.push((a, b));
            let token = pieces.len();
            pieces.push([pieces[a].as_slice(), pieces[b].as_slice()].concat());
            ids = merge(&ids, a, b, token);
            merges += 1;
        }
        Ok(Self {
            ids,
            pieces,
            merges,
        })
    }
    /// Recover the original merge order for v2 snapshots, which store pieces
    /// and tokens but no pair table. Never learn new merges from the prompt.
    pub fn rules(&self) -> Result<Vec<(usize, usize)>, String> {
        if !(2..=288).contains(&self.pieces.len())
            || !(4..=65536).contains(&self.ids.len())
            || self.merges > 32
            || self.merges >= self.pieces.len()
            || self.pieces.iter().any(|p| p.is_empty() || p.len() > 65536)
        {
            return Err("Invalid tokenizer".into());
        }
        let mut bytes = Vec::new();
        for &id in &self.ids {
            let piece = self.pieces.get(id).ok_or("Invalid token")?;
            if bytes.len() + piece.len() > 65536 {
                return Err("Invalid corpus".into());
            }
            bytes.extend_from_slice(piece);
        }
        let mut rules = Vec::new();
        let text = if self.ids.len() == 4 {
            ""
        } else {
            std::str::from_utf8(&bytes).map_err(|_| "Invalid corpus")?
        };
        if *self != Self::fit(text, &mut rules)? {
            return Err("Invalid vocabulary".into());
        }
        Ok(rules)
    }
    pub fn encode_prompt(&self, prompt: &str) -> Result<Vec<usize>, String> {
        let rules = self.rules()?;
        if prompt.is_empty() {
            return Ok(self.ids[..4].to_vec());
        }
        self.encode(prompt, rules)
    }
    pub fn encode(&self, prompt: &str, rules: Vec<(usize, usize)>) -> Result<Vec<usize>, String> {
        let mut table = [None; 256];
        let base = self.pieces.len() - self.merges;
        for (id, piece) in self.pieces[..base].iter().enumerate() {
            table[piece[0] as usize] = Some(id);
        }
        let mut tokens = prompt
            .bytes()
            .map(|b| {
                table[b as usize].ok_or("Prompt contains bytes outside the training vocabulary")
            })
            .collect::<Result<Vec<_>, _>>()?;
        for (index, (a, b)) in rules.into_iter().enumerate() {
            tokens = merge(&tokens, a, b, base + index);
        }
        Ok(tokens)
    }
    pub fn window(&self, step: usize, rank: usize, nodes: usize, context: usize) -> Vec<f32> {
        let offset = if self.ids.len() == 4 {
            rank
        } else {
            context * (step * nodes + rank)
        };
        (0..=context)
            .map(|i| self.ids[(offset + i) % self.ids.len()] as f32)
            .collect()
    }
}
#[test]
fn reversible() {
    let text = "café ☀️ café ☀️ café ☀️ café ☀️";
    let c = Corpus::new(text).unwrap();
    assert!(c.merges > 0);
    assert_eq!(c.encode_prompt(text).unwrap(), c.ids);
    assert!(c.encode_prompt("z").is_err());
    assert_eq!(
        c.ids
            .iter()
            .flat_map(|&i| c.pieces[i].clone())
            .collect::<Vec<_>>(),
        text.as_bytes()
    );
    assert!(c == Corpus::new(text).unwrap());
}

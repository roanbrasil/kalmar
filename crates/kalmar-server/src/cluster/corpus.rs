//! Deterministic byte BPE. Merge the most frequent adjacent pair, with
//! lexicographic tie-breaking, then replace non-overlapping occurrences.
use std::collections::BTreeMap;
#[derive(serde::Serialize, serde::Deserialize, PartialEq)]
pub(super) struct Corpus {
    pub ids: Vec<usize>,
    pub pieces: Vec<Vec<u8>>,
    pub merges: usize,
}
impl Corpus {
    pub fn new(text: &str) -> Result<Self, String> {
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
            let token = pieces.len();
            pieces.push([pieces[a].as_slice(), pieces[b].as_slice()].concat());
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
            ids = next;
            merges += 1;
        }
        Ok(Self {
            ids,
            pieces,
            merges,
        })
    }
    pub fn window(&self, step: usize, rank: usize, nodes: usize) -> [f32; 5] {
        let offset = if self.ids.len() == 4 {
            rank
        } else {
            4 * (step * nodes + rank)
        };
        std::array::from_fn(|i| self.ids[(offset + i) % self.ids.len()] as f32)
    }
}
#[test]
fn reversible() {
    let text = "café ☀️ café ☀️ café ☀️ café ☀️";
    let c = Corpus::new(text).unwrap();
    assert!(c.merges > 0);
    assert_eq!(
        c.ids
            .iter()
            .flat_map(|&i| c.pieces[i].clone())
            .collect::<Vec<_>>(),
        text.as_bytes()
    );
    assert!(c == Corpus::new(text).unwrap());
}

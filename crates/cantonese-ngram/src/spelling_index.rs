//! Shared compact trie. Terminal IDs retain the vocabulary's lexical order.
use std::collections::BTreeMap;
const NONE: u32 = u32::MAX;
struct Node { first: u32, count: u32, terminal: u32 }
struct Edge { letter: u8, child: u32 }
pub(crate) struct SpellingIndex { nodes: Vec<Node>, edges: Vec<Edge> }
impl SpellingIndex {
    pub fn new<'a>(words: impl Iterator<Item=&'a str>) -> Self {
        let mut nodes = vec![(BTreeMap::<u8,usize>::new(), NONE)];
        for (id, word) in words.enumerate() {
            let mut node = 0;
            for letter in word.bytes() {
                node = if let Some(&child) = nodes[node].0.get(&letter) { child } else {
                    let child = nodes.len();
                    nodes.push((BTreeMap::new(), NONE));
                    nodes[node].0.insert(letter, child);
                    child
                };
            }
            nodes[node].1 = u32::try_from(id).expect("Spelling vocabulary too large");
        }
        let mut result = Self { nodes: Vec::with_capacity(nodes.len()), edges: Vec::new() };
        for (children, terminal) in nodes {
            result.nodes.push(Node { first: result.edges.len() as u32, count: children.len() as u32, terminal });
            result.edges.extend(children.into_iter().map(|(letter,child)| Edge { letter, child: child as u32 }));
        }
        result
    }
    fn children(&self, node: usize) -> &[Edge] {
        let n = &self.nodes[node];
        &self.edges[n.first as usize..(n.first+n.count) as usize]
    }
    fn prefix(&self, input: &[u8]) -> Option<usize> {
        let mut node = 0;
        for &letter in input {
            let edges = self.children(node);
            node = edges[edges.binary_search_by_key(&letter, |e| e.letter).ok()?].child as usize;
        }
        Some(node)
    }
    fn descendants(&self, node: usize, out: &mut Vec<(usize,u8)>) -> Result<(),String> {
        crate::suggestion_request::check()?;
        let n = &self.nodes[node];
        if n.terminal != NONE { out.push((n.terminal as usize, 0)); }
        for edge in self.children(node) { self.descendants(edge.child as usize, out)?; }
        Ok(())
    }
    // Same OSA recurrence and row pruning as cnn_spelling::distance, shared
    // once per trie prefix instead of recomputing it for every complete word.
    fn fuzzy(&self, node: usize, input: &[u8], radius: usize, depth: usize, last: u8,
        previous: &[u8;33], before_previous: &[u8;33], out: &mut Vec<(usize,u8)>) -> Result<(),String> {
        crate::suggestion_request::check()?;
        for edge in self.children(node) {
            let mut current = [0u8;33];
            current[0] = (depth+1) as u8;
            for j in 1..=input.len() {
                current[j] = (previous[j]+1).min(current[j-1]+1)
                    .min(previous[j-1]+u8::from(edge.letter != input[j-1]));
                if depth > 0 && j > 1 && edge.letter == input[j-2] && last == input[j-1] {
                    current[j] = current[j].min(before_previous[j-2]+1);
                }
            }
            if *current[..=input.len()].iter().min().unwrap() as usize > radius { continue; }
            let terminal = self.nodes[edge.child as usize].terminal;
            if terminal != NONE && current[input.len()] as usize <= radius {
                out.push((terminal as usize,current[input.len()]));
            }
            if depth+1 < 32 {
                self.fuzzy(edge.child as usize,input,radius,depth+1,edge.letter,&current,previous,out)?;
            }
        }
        Ok(())
    }
    fn fuzzy_prefixes(&self, node: usize, input: &[u8], max_prefix: usize, radius: usize, depth: usize, last: u8,
        previous: &[u8;33], before_previous: &[u8;33], out: &mut Vec<(usize,usize,u8)>) -> Result<(),String> {
        crate::suggestion_request::check()?;
        for edge in self.children(node) {
            let mut current = [0u8;33];
            current[0] = (depth+1) as u8;
            let mut row_min = current[0];
            for j in 1..=max_prefix {
                let mut v = (previous[j]+1).min(current[j-1]+1)
                    .min(previous[j-1]+u8::from(edge.letter != input[j-1]));
                if depth > 0 && j > 1 && edge.letter == input[j-2] && last == input[j-1] {
                    v = v.min(before_previous[j-2]+1);
                }
                current[j] = v;
                if v < row_min { row_min = v; }
            }
            if row_min as usize > radius { continue; }
            let terminal = self.nodes[edge.child as usize].terminal;
            if terminal != NONE {
                for j in 1..=max_prefix {
                    if current[j] as usize <= radius {
                        out.push((terminal as usize, j, current[j]));
                    }
                }
            }
            if depth+1 < 32 {
                self.fuzzy_prefixes(edge.child as usize,input,max_prefix,radius,depth+1,edge.letter,&current,previous,out)?;
            }
        }
        Ok(())
    }
    /// All `(word_id, prefix_end, edits)` where `OSA(word, input[..prefix_end]) <= radius`
    /// and `1 <= prefix_end < input.len()`.
    pub fn prefix_matches(&self, input: &str, radius: usize) -> Result<Vec<(usize,usize,u8)>,String> {
        let mut out = Vec::new();
        if input.len() < 2 || input.len() > 32 { return Ok(out); }
        let max_prefix = input.len() - 1;
        let mut previous = [0u8;33];
        for j in 0..=max_prefix { previous[j] = j as u8; }
        self.fuzzy_prefixes(0,input.as_bytes(),max_prefix,radius,0,0,&previous,&[0u8;33],&mut out)?;
        Ok(out)
    }
    pub fn matches(&self, input: &str, radius: usize, completions: bool) -> Result<Vec<(usize,u8)>,String> {
        let mut out = Vec::new();
        if input.is_empty() || input.len() > 32 { return Ok(out); }
        if completions {
            if let Some(node) = self.prefix(input.as_bytes()) { self.descendants(node, &mut out)?; }
        }
        let mut previous = [0u8;33];
        for j in 0..=input.len() { previous[j] = j as u8; }
        self.fuzzy(0,input.as_bytes(),radius,0,0,&previous,&[0u8;33],&mut out)?;
        // Completion distance zero wins over a fuzzy match for the same word.
        out.sort_unstable();
        out.dedup_by_key(|entry| entry.0);
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn fuzzy_weighted(
        &self,
        node: usize,
        input: &[u8],
        input_ids: &[u8; 32],
        sub_costs: &[[f32; 29]],
        ins_costs: &[f32; 32],
        min_del: &[f32; 29],
        trans: &[[f32; 29]; 29],
        max_cost: f32,
        base_radius: u8,
        max_edits: u8,
        depth: usize,
        last_letter: u8,
        last_cid: usize,
        prev_cost: &[f32; 33],
        before_prev_cost: &[f32; 33],
        prev_osa: &[u8; 33],
        before_prev_osa: &[u8; 33],
        out: &mut Vec<(usize, u8)>,
    ) -> Result<(), String> {
        crate::suggestion_request::check()?;
        let n = input.len();
        for edge in self.children(node) {
            let cid = match edge.letter {
                b'a'..=b'z' => (edge.letter - b'a' + 1) as usize,
                b'\'' => 27,
                b' ' => 28,
                _ => 0,
            };
            let del_c = min_del[cid];
            let mut cur_cost = [0.0f32; 33];
            let mut cur_osa = [0u8; 33];
            cur_cost[0] = prev_cost[0] + del_c;
            cur_osa[0] = (depth + 1).min(255) as u8;
            let mut row_min_cost = cur_cost[0];
            let mut row_min_osa = cur_osa[0];
            for j in 1..=n {
                let mut c = (prev_cost[j] + del_c)
                    .min(cur_cost[j - 1] + ins_costs[j - 1])
                    .min(prev_cost[j - 1] + sub_costs[j - 1][cid]);
                let mut o = (prev_osa[j].saturating_add(1))
                    .min(cur_osa[j - 1].saturating_add(1))
                    .min(prev_osa[j - 1].saturating_add(u8::from(edge.letter != input[j - 1])));
                if depth > 0 && j > 1 && edge.letter == input[j - 2] && last_letter == input[j - 1] {
                    c = c.min(before_prev_cost[j - 2] + trans[last_cid][cid]);
                    o = o.min(before_prev_osa[j - 2].saturating_add(1));
                }
                cur_cost[j] = c;
                cur_osa[j] = o;
                if c < row_min_cost {
                    row_min_cost = c;
                }
                if o < row_min_osa {
                    row_min_osa = o;
                }
            }
            let keep_by_cost = row_min_cost <= max_cost && row_min_osa <= max_edits;
            let keep_by_osa = row_min_osa <= base_radius;
            if !keep_by_cost && !keep_by_osa {
                continue;
            }
            let terminal = self.nodes[edge.child as usize].terminal;
            if terminal != NONE {
                let end_osa = cur_osa[n];
                let end_cost = cur_cost[n];
                if end_osa <= base_radius || (end_cost <= max_cost && end_osa <= max_edits) {
                    out.push((terminal as usize, end_osa));
                }
            }
            if depth + 1 < 32 {
                self.fuzzy_weighted(
                    edge.child as usize,
                    input,
                    input_ids,
                    sub_costs,
                    ins_costs,
                    min_del,
                    trans,
                    max_cost,
                    base_radius,
                    max_edits,
                    depth + 1,
                    edge.letter,
                    cid,
                    &cur_cost,
                    prev_cost,
                    &cur_osa,
                    prev_osa,
                    out,
                )?;
            }
        }
        Ok(())
    }

    /// Weighted Damerau-Levenshtein trie search with admissible lower-bound pruning.
    /// Returns every word matching either `osa <= base_radius` OR (`weighted_cost <= max_cost`
    /// and `osa <= max_edits`), plus prefix completions when `completions` is true.
    #[allow(clippy::too_many_arguments)]
    pub fn matches_weighted(
        &self,
        input: &str,
        sub_costs: &[[f32; 29]],
        ins_mat: &[[f32; 29]; 29],
        min_del: &[f32; 29],
        trans: &[[f32; 29]; 29],
        max_cost: f32,
        base_radius: u8,
        max_edits: u8,
        completions: bool,
    ) -> Result<Vec<(usize, u8)>, String> {
        let mut out = Vec::new();
        let bytes = input.as_bytes();
        let n = bytes.len();
        if n == 0 || n > 32 || sub_costs.len() != n {
            return Ok(out);
        }
        if completions {
            if let Some(node) = self.prefix(bytes) {
                self.descendants(node, &mut out)?;
            }
        }
        let mut input_ids = [0u8; 32];
        let mut ins_costs = [0.0f32; 32];
        let mut prev_cost = [0.0f32; 33];
        let mut prev_osa = [0u8; 33];
        for j in 0..n {
            let cid = match bytes[j] {
                b'a'..=b'z' => bytes[j] - b'a' + 1,
                b'\'' => 27,
                b' ' => 28,
                _ => 0,
            };
            input_ids[j] = cid;
            let p = if j > 0 { input_ids[j - 1] as usize } else { 0 };
            ins_costs[j] = ins_mat[p][cid as usize];
            prev_cost[j + 1] = prev_cost[j] + ins_costs[j];
            prev_osa[j + 1] = (j + 1) as u8;
        }
        self.fuzzy_weighted(
            0,
            bytes,
            &input_ids,
            sub_costs,
            &ins_costs,
            min_del,
            trans,
            max_cost,
            base_radius,
            max_edits,
            0,
            0,
            0,
            &prev_cost,
            &[0.0f32; 33],
            &prev_osa,
            &[0u8; 33],
            &mut out,
        )?;
        out.sort_unstable();
        out.dedup_by_key(|entry| entry.0);
        Ok(out)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn trie_matches_linear_prefix_and_osa_search() {
        let mut words = vec![String::new()];
        for _ in 0..5 {
            let mut next = Vec::new();
            for word in &words { for c in ['a','b','\''] { next.push(format!("{word}{c}")); } }
            words.extend(next);
            words.sort(); words.dedup();
        }
        words.retain(|w| !w.is_empty());
        words.extend(["x".repeat(32), "x".repeat(31), "transposition".into()]);
        words.sort(); words.dedup();
        let index = SpellingIndex::new(words.iter().map(String::as_str));
        for input in words.iter().chain(["baabx","x","transpositoin"].iter().map(|s| *s).map(str::to_owned).collect::<Vec<_>>().iter()) {
            for radius in 1..=3 { for completions in [false,true] {
                let expected: Vec<_> = words.iter().enumerate().filter_map(|(id,w)| {
                    if completions && w.starts_with(input) { Some((id,0)) } else {
                        crate::cnn_spelling::distance(input.as_bytes(), w.as_bytes(),radius).map(|d| (id,d))
                    }
                }).collect();
                assert_eq!(index.matches(input,radius,completions).unwrap(),expected,"{input} {radius} {completions}");
            } }
        }
        for input in ["baabx", "transpositoin", "ab'ba"] {
            for radius in 0..=1 {
                let mut got = index.prefix_matches(input, radius).unwrap();
                got.sort_unstable();
                let mut expected = Vec::new();
                for (id, w) in words.iter().enumerate() {
                    for j in 1..input.len() {
                        if let Some(d) = crate::cnn_spelling::distance(&input.as_bytes()[..j], w.as_bytes(), radius) {
                            expected.push((id, j, d));
                        }
                    }
                }
                expected.sort_unstable();
                assert_eq!(got, expected, "prefix_matches {input} {radius}");
            }
        }
    }
}

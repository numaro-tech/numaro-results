// Standalone independent decision procedure. Compile with rustc -O audit.rs.
use std::{env, fs::File, io::Write, ops::BitAnd};
#[derive(Clone, Copy, Default)]
struct Set([u64; 4]);
impl Set {
    fn insert(&mut self, v: usize) {
        self.0[v / 64] |= 1 << (v % 64);
    }
    fn remove(&mut self, v: usize) {
        self.0[v / 64] &= !(1 << (v % 64));
    }
    fn difference(self, other: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] & !other.0[i]))
    }
    fn first(self) -> Option<usize> {
        for (i, b) in self.0.into_iter().enumerate() {
            if b != 0 {
                return Some(i * 64 + b.trailing_zeros() as usize);
            }
        }
        None
    }
    fn len(self) -> usize {
        self.0.iter().map(|x| x.count_ones() as usize).sum()
    }
}
impl BitAnd for Set {
    type Output = Self;
    fn bitand(self, b: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] & b.0[i]))
    }
}
fn ternary(mut x: usize) -> [u8; 6] {
    let mut w = [0; 6];
    for p in (0..6).rev() {
        w[p] = (x % 3) as u8;
        x /= 3;
    }
    w
}
fn value(w: &[u8]) -> usize {
    w.iter().fold(0, |v, &s| v * 3 + s as usize)
}
// At most two edits between equal-length words means at most two substitutions
// or an insertion and a deletion. The latter is equivalent to a shared deletion.
fn deletions(w: &[u8; 6]) -> Set {
    let mut d = Set::default();
    for skip in 0..6 {
        let mut id = 0;
        for (i, &c) in w.iter().enumerate() {
            if i != skip {
                id = id * 3 + c as usize
            }
        }
        d.insert(id);
    }
    d
}
struct Problem {
    order: Vec<usize>,
    full: Set,
    inner: Vec<Set>,
    cross: Vec<Vec<Vec<Set>>>,
}
impl Problem {
    fn new() -> Self {
        let words: Vec<_> = (0..729).map(ternary).collect();
        let drops: Vec<_> = words.iter().map(deletions).collect();
        let mut ok = vec![vec![false; 729]; 729];
        let mut edges = 0;
        for i in 0..729 {
            for j in 0..i {
                let h = words[i]
                    .iter()
                    .zip(words[j])
                    .filter(|(a, b)| **a != *b)
                    .count();
                ok[i][j] = h >= 3 && (drops[i] & drops[j]).first().is_none();
                ok[j][i] = ok[i][j];
                edges += usize::from(!ok[i][j]);
            }
        }
        assert_eq!(edges, 33834);
        let mut order: Vec<_> = (0..243).collect();
        // Reverse ties to vary the search from the other implementation.
        order.sort_by_key(|&i| {
            (
                std::cmp::Reverse(ok[i][..243].iter().filter(|&&b| b).count()),
                std::cmp::Reverse(i),
            )
        });
        let mut cross = vec![vec![vec![Set::default(); 243]; 3]; 3];
        let mut full = Set::default();
        for i in 0..243 {
            full.insert(i);
            for j in 0..243 {
                for p in 0..3 {
                    for q in 0..3 {
                        if ok[p * 243 + order[i]][q * 243 + order[j]] {
                            cross[p][q][i].insert(j);
                        }
                    }
                }
            }
        }
        for p in 1..3 {
            for v in 0..243 {
                assert_eq!(cross[0][0][v].0, cross[p][p][v].0);
            }
        }
        Self {
            order,
            full,
            inner: cross[0][0].clone(),
            cross,
        }
    }
    // Cover the available vertices by conflict cliques. Every valid set takes
    // at most one per class. Recursing by the last selected vertex is exhaustive.
    fn visit<F: FnMut(&[usize]) -> bool>(
        &self,
        mut allow: Set,
        depth: usize,
        need: usize,
        picked: &mut [usize; 16],
        callback: &mut F,
    ) -> bool {
        if need == 0 {
            return callback(&picked[..depth]);
        }
        if allow.len() < need {
            return false;
        }
        let mut rest = allow;
        let mut colors = 0;
        let mut stack = [0u8; 243];
        let mut top = 0;
        while rest.first().is_some() {
            colors += 1;
            let mut group = rest;
            while let Some(v) = group.first() {
                if colors >= need {
                    stack[top] = v as u8;
                    top += 1;
                }
                rest.remove(v);
                group.remove(v);
                group = group.difference(self.inner[v]);
            }
        }
        for &v in stack[..top].iter().rev() {
            let v = v as usize;
            allow.remove(v);
            picked[depth] = v;
            if self.visit(allow & self.inner[v], depth + 1, need - 1, picked, callback) {
                return true;
            }
        }
        false
    }
    fn candidates(&self, from: usize, to: usize, group: &[usize], initial: Set) -> Set {
        group
            .iter()
            .fold(initial, |mask, &v| mask & self.cross[from][to][v])
    }
    fn search(&self, goal: usize, r: usize, shard: u64, nshards: u64) -> bool {
        let mut full_seeds = 0u64;
        let mut handled = 0u64;
        let found = self.visit(self.full, 0, r, &mut [0; 16], &mut |seed| {
            full_seeds += 1;
            let mut a = Vec::with_capacity(r);
            let mut b = Vec::with_capacity(r);
            for &v in seed {
                let id = self.order[v];
                a.push(id);
                let mut w = ternary(id);
                for s in &mut w {
                    *s = match *s {
                        0 => 0,
                        1 => 2,
                        _ => 1,
                    };
                }
                b.push(value(&w));
            }
            a.sort_unstable();
            b.sort_unstable();
            if a > b {
                return false;
            }
            let hash = a
                .iter()
                .fold(1u64, |h, &x| h.wrapping_mul(1099511628211) ^ x as u64);
            if hash % nshards != shard {
                return false;
            }
            handled += 1;
            if handled % 250000 == 0 {
                println!("checked {handled} canonical seeds in shard {shard}/{nshards}");
            }
            let both = [
                self.candidates(0, 1, seed, self.full),
                self.candidates(0, 2, seed, self.full),
            ];
            // Only row 0 was designated largest. Enumerate every feasible size
            // of row 1, including both orders for unequal residual sizes.
            for size in goal - 2 * r..=r {
                let other = goal - r - size;
                let row = if size < other { 2 } else { 1 };
                let next = 3 - row;
                let yes = self.visit(
                    both[row - 1],
                    0,
                    size.max(other),
                    &mut [0; 16],
                    &mut |selected| {
                        let last = self.candidates(row, next, selected, both[next - 1]);
                        self.visit(last, 0, size.min(other), &mut [0; 16], &mut |tail| {
                            let mut f =
                                File::create(format!("audit-witness-{goal}-{r}-{shard}.txt"))
                                    .unwrap();
                            for (p, group) in [(0, seed), (row, selected), (next, tail)] {
                                for &i in group {
                                    for d in ternary(p * 243 + self.order[i]) {
                                        write!(f, "{d}").unwrap();
                                    }
                                    writeln!(f).unwrap();
                                }
                            }
                            true
                        })
                    },
                );
                if yes {
                    return true;
                }
            }
            false
        });
        println!("target={goal} largest={r} shard={shard}/{nshards} full_seeds={full_seeds} checked={handled} found={found}");
        found
    }
}
fn main() {
    let a: Vec<usize> = env::args().skip(1).map(|v| v.parse().unwrap()).collect();
    let (target, r) = (a[0], a[1]);
    let shard = *a.get(2).unwrap_or(&0);
    let count = *a.get(3).unwrap_or(&1);
    assert!(matches!(target, 35 | 36) && r <= 15 && 3 * r >= target && shard < count);
    Problem::new().search(target, r, shard as u64, count as u64);
}

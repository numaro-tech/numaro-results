# An exhaustive test for 36 single-edit messages

A codeword has six symbols from the alphabet `012`. The receiver can see the original word or the result of one insertion, deletion, or substitution. Two codewords conflict exactly when they admit a common received string. Since each edit is reversible, this is equivalent to Levenshtein distance at most two.

## Build the graph two ways

The Python channel model generates every received string of lengths five, six, and seven and joins every pair with a common output. The independent Levenshtein recurrence checks the decision on all 265,356 unordered pairs. There are 729 vertices and 33,834 conflict edges.

The Rust search constructs its own input. Two distinct length-six words at distance at most two either differ in at most two positions, or share a five-symbol subsequence. In the second case, deleting one symbol from each word gives exactly that subsequence. A shared seven-symbol supersequence gives the same test by deleting the two omitted positions from the supersequence.

## Reduce to four finite cases

Partition any putative 36-word code according to its first symbol. Deleting a common initial symbol preserves Levenshtein distance. This also follows directly here from the Hamming-or-common-deletion test. If a common deletion uses the initial symbol on just one side, deleting the corresponding position in the two suffixes still gives a common four-symbol subsequence. The graph checker additionally verifies the common-prefix equality for all pairs and all three initial symbols.

The largest part contains at least 12 words. It contains at most 15, because 16 compatible five-symbol suffixes do not exist. The short Python program `suffix_bound.py` exhausts the 16-word decision and finds a 15-word positive control.

Write the largest part size as **r**. Rename its initial symbol to 0. Every admissible first part is now a size-r set of compatible five-symbol suffixes. The global swap of 1 and 2 preserves the channel and the initial 0. Take the lexicographically earlier of each pair of first parts under this swap. A first part fixed by the swap is examined once. The solver imposes no invariance requirement on a complete code.

| r | First parts before the swap | Representatives |
|---:|---:|---:|
| 12 | 45,325,712 | 22,662,864 |
| 13 | 821,520 | 410,768 |
| 14 | 5,628 | 2,814 |
| 15 | 78 | 39 |

## Test a representative for completion

For a fixed first part A, construct the lists of words starting with 1 and 2 compatible with **every** word in A. The remaining two part sizes sum to 36 − r and each is at most r.

1. Enumerate every feasible split of 36 − r between the two labels.
2. Enumerate every mutually compatible selection of the required size in one list.
3. Filter the other list against every selected word and test for a mutually compatible set of the remaining size.

For equal part sizes, either list can be searched first since the other still has to be completed. For unequal sizes, both assignments to the two labels are tested. A solution to any leaf gives 36 explicit words. Exhaustion of every representative in all four cases rules out 36. Any larger code would contain a subset of size 36.

## Why coloring can safely skip branches

The implementations use the compatibility graph, whose edges join words that can coexist. At a search node they greedily partition the candidates into classes of pairwise incompatible words. At most one word from each class can enter a code. Order the candidates by their classes and branch in reverse order. For a branch whose greatest selected vertex is in class j, all its available vertices lie in the first j classes. If the target needs more than j words, this branch is impossible. Otherwise select the vertex and recurse on earlier compatible neighbors. Every desired set has a greatest vertex in this order. The coloring may use more classes than necessary, which increases work but preserves exhaustiveness.

## Independent checks

The C++ program reads the channel-generated conflict list. Its search carries the remaining allowed words forward as it constructs each part. The Rust program builds its own graph from deletions and substitutions, uses a different vertex order and filters the third part after constructing the second. It also divides work differently. C++ assigns first parts to workers by their enumeration index, while Rust hashes their sorted contents. Summing completed worker receipts checks coverage against the table. The 35-word file can be verified independently with no native compiler.

The published comparison point is the 35–36 entry in [Sheridan Houghten’s fixed-length table](https://www.cosc.brocku.ca/~shoughten/ternaryedit.html) and [Abraham Yeung’s bounds table](https://abrahamyeung.com/edit-codes/).

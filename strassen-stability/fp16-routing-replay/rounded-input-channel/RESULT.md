# What seven rounded Strassen operands remember

Two different sources of error can be distinguished exactly at one level of standard Strassen multiplication. Some correct output entries are uniquely determined by the stored FP16 operands and are subsequently lost during multiplication or summation. For other entries two sets of original FP16 inputs give precisely the same operand arrays and different correctly rounded answers. An exact certificate identifies which case applies to each requested output. A repair using the certificate reduced 507 incorrectly rounded entries to 258 on the confirmatory sample. Native MPS GEMM returned the correct rounded value for every entry of that sample.

## A finite, reproducible collision

Take the following binary16 inputs, in round-to-nearest, ties-to-even.

$$
 A=\begin{pmatrix}1&b\\c&1\end{pmatrix},\qquad |b|,|c|\le2^{-12}.
$$

The seven standard left operands in conventional order are the rounded values of
$(2,1+c,1,1,1+b,c-1,b-1)$. They always equal $(2,1,1,1,1,-1,-1)$. The nearest number below 1 is $1-2^{-11}$. Its midpoint with 1 rounds to 1. The spacing above 1 is larger. Reflection gives the same result at $-1$. Thus every choice of $b,c$ in the stated closed interval is invisible to the seven products for **any fixed right operand**. If the right operand is the identity then every original choice requires a different correctly rounded product.

For a block example, let $H$ be a Sylvester Hadamard matrix of order $m=64$ with entries $\pm1$. Use

$$
 A=\begin{pmatrix}H&X\\Y&H\end{pmatrix},\qquad
 X_{ij},Y_{ij}\in[-2^{-12},2^{-12}]\cap\mathrm{binary16}.
$$

The 8,192 entries in $X,Y$ vary independently. All seven left operands are bitwise identical on the tested nonzero sign family. Numerically identical operands follow for the entire family. The diagonal-block matrix has all singular values 8. Its perturbation has spectral norm at most $64/4096=1/64$, so every member has 2-norm condition number at most $513/511$. There are 4,099 distinct numeric choices per hidden entry using only zero and normal numbers, or 6,145 including subnormals. With identity on the right, any side message of fixed length that makes correctly rounded recovery possible for every member requires at least $\lceil8192\log_2(4099)\rceil=98{,}313$ bits even in the first case. This is a worst-case lower bound conditional on this particular encoded message and input domain.

On the Apple M4 Max, a pair of opposite random sign fillings gave identical FP16 bit patterns for all seven left operands and all seven products. For identity on the right, standard reconstruction, FP32 reconstruction of the stored products, and a reference-assisted oracle over all 15 four-term addition trees per eligible output each missed 8,192 exact entries on each matrix. Native GPU multiplication returned the entire matrix exactly. Swapping the inner block coordinates before the seven products also recovered this identity case exactly.

As a nonidentity control, take the right operand $\mathrm{diag}(H,H)$. Its condition number is 1. Native multiplication returned both full products exactly. Standard reconstruction missed 7,338 entries on each, including with wide decoding and the tree oracle. The best of eight input/output permutations still missed 7,222. A fully dense Hadamard right operand also gave identical product bits for the two fillings. Its exact product has some entries between adjacent FP16 values, so raw mismatch counts against real and correctly rounded targets answer different questions. [Device data](metal.json)

## The general obstruction

Consider a fixed exact real rank-seven bilinear formula for ordinary 2×2 multiplication. Suppose each of the seven input forms of one operand is evaluated exactly and then independently rounded once into a fixed-precision radix-two format, with arbitrary integer exponents. Only those seven numbers are passed on from that operand. There are distinct representable inputs giving the same code. Even an arbitrary downstream decoder with access to the exact right operand cannot be correctly rounded on all inputs. This statement concerns the interface and formula; data-dependent choice of formula, side information, fused computation retaining more precision, and intermediate rounding in an alternative encoder have different hypotheses.

**Proof.** For the standard decomposition, projectivize the left and right directions of each rank-one coefficient matrix on one tensor leg. In row-major coordinates, let $e=(1,0)^T$, $f=(0,1)^T$, $j=(1,1)^T$, and $k=(1,-1)^T$. The six pairs of directions for the left operand are $(f,j),(e,e),(f,f),(e,j),(k,e),(k,f)$, up to nonzero scalar. They give a six-cycle. The seventh coefficient matrix has rank two. The other tensor legs have the same incidence pattern. The four singleton coordinates of a 2×2 matrix would form a complete 2×2 rectangle on two row directions and two column directions. The six-cycle contains no such rectangle. De Groote's orbit theorem transfers the obstruction to all real rank-seven formulas, since invertible changes on either side preserve projective incidences, and a transpose merely exchanges sides. [Chiantini et al., Theorem 3.2 and Proposition 4.1](https://arxiv.org/abs/1610.08364)

Choose a coordinate $x$ lacking any singleton form. Each form that depends on $x$ also depends on another coordinate. Fix the other three floating numbers to $1,t,t^2$ for some positive representable power of two $t$. Each relevant linear form at $x=0$ is a nonzero polynomial in $t$ of degree at most two, apart from finitely many excluded choices of $t$. Now send $x$ to zero through positive representable powers of two. Near each of the finitely many nonzero limiting form values, rounding is constant on a sufficiently short one-sided interval, even when the limiting value is a rounding midpoint. Hence infinitely many distinct positive $x$ give the same code. Multiplication by the identity must return each original input exactly, a contradiction. This ideal-exponent proof does not assert a format-specific collision for every possible real coefficient choice in finite IEEE binary16. The explicit construction above establishes that claim for standard Strassen.

The obstruction is sharp in the number of auxiliary scalar observations per operand. A single extra raw input entry per operand suffices for an appropriate fixed seven-product formula. Apply the cyclic basis transformation $(P_i U_i P_{i+1}^{-1})$ on the three tensor legs with $P_1=P_3=((0,1),(1,0))$ and $P_2=((1,0),(1,1))$. The resulting formula exposes three distinct signed-unit singletons on each input leg. The remaining raw entry completes each operand. The checker verifies all 64 tensor coefficients and both sets of singleton positions. This establishes lossless input transmission. Computing the final rounded product after transmission is a separate operation. [Exact checks](checks.json)

## Computing exactly what is recoverable

Use finite binary16 inputs, ties-to-even rounding and numerical equality of signed zeros. For an observed valid standard left encoding, the diagonal quadrants $a,d$ are raw. Each unknown entry of $b$ must satisfy both stored sums

$$
 \mathrm{RN}(a+b)=p,\qquad \mathrm{RN}(b-d)=q.
$$

Each constraint is an interval in the ordered lattice of finite representable inputs. Their intersection is the exact set of possible entries. For $c$ use the stored $\mathrm{RN}(c+d)$ and $\mathrm{RN}(c-a)$. The input pairs at distinct block positions, and the two off-diagonal quadrants, are independent. The fixed form $\mathrm{RN}(a+d)$ imposes no further restriction on a code that actually occurred. The right operand has the same representation after reordering its seven forms. Consequently the full inverse image of both stored operand stacks is the Cartesian product of the individual intervals. Side information can be stored as the mixed-radix rank inside that product. This uses exactly the minimum fixed number of bits conditional on those codes, rounded up to a byte when serialized. The codec treats signed zeros as the same real value.

For each output $C_{ij}$ take the minimum and maximum of $A_{ik} B_{kj}$ over the four endpoint pairs of the two recovered scalar intervals. Sum those minima to obtain $L$ and the maxima to obtain $U$. Both totals are attainable for this individual output because distinct $k$ use disjoint scalar variables. Extrema for different output entries need not be attained by the same pair of matrices. The product may use both operands' preimages even if particular application inputs satisfy extra constraints. Knowledge of an integer-only input domain, symmetry, or shared storage can tighten the answer.

* If $\mathrm{RN}(L)=\mathrm{RN}(U)$, this value is forced. Otherwise there exist two compatible inputs with different rounded answers. Both directions of the test are exact.
* Clamp the current FP16 result to $[\mathrm{RN}(L),\mathrm{RN}(U)]$. The unknown correctly rounded answer lies inside, so the operation can only reduce or preserve its entrywise absolute error. For the finite outputs in the trials this also preserves or improves absolute error to the exact real answer by monotonicity and nearest rounding.
* A finite FP16 number nearest $(L+U)/2$ minimizes worst-case absolute error to the exact value over all compatible inputs. The proof follows from the maximum of the distances to the two attainable endpoints. This rule can worsen an individual actual answer.
* A complete check of all $n^2$ outputs takes $O(n^3)$ scalar work in the reference implementation. A queried output after input decoding takes $O(n)$ work. The validator retains the rounded operand stacks. The seven already-multiplied blocks alone are a weaker source of information.

## Independent confirmation

We froze the repair rules before drawing 24 new 64×64 matrix pairs across four distributions. Each pair contributed 48 uniformly sampled output positions. Stored inputs were compared using integer dot products and exact nearest-even rounding. The certificate received the operands retrieved from the GPU. The original matrices and reference answers were used only for evaluation of the repair. The unit of measurement is an output entry whose value differs from the correctly rounded FP16 answer. [Protocol](PANELS.md) · [Discovery sample](panels.json) · [Confirmation data](confirmation.json)

| Distribution, 288 entries each | Standard wrong | Wrong after clamping | Wrong after midpoint | Native MPS wrong |
|---|---:|---:|---:|---:|
| Gaussian | 176 | 150 | 81 | 0 |
| Positive uniform | 135 | 22 | 5 | 0 |
| Small integer | 0 | 0 | 41 | 0 |
| Wide dynamic range | 196 | 86 | 53 | 0 |
| All | 507 | 258 | 180 | 0 |

Clamping brought 361 entries closer, recovered 249 exactly and worsened zero. The exact midpoint reduced the aggregate mismatch count further but changed 70 previously correct values into errors. The integer panel illustrates why that distinction matters. Minimizing the input ambiguity count to select one of eight conventional orientations was also tested. It lowered peak error on three confirmatory pairs, tied on 16 and increased it on five relative to fixed Strassen. We found no practical advantage over direct GEMM. These are accuracy experiments; no runtime speedup was measured.

The verifier separately compared 330 inverse-interval calculations against all 63,487 finite numeric binary16 values, exhaustively checked compatible input pairs for 200 output cells, tested tie and overflow boundaries, and round-tripped the lossless side packet on four matrix distributions. [Source](verify_channel.py) · [Receipt](checks.json)

## Prior work and scope

Miller established the classical multiplication-count lower bound for a strong componentwise stability requirement. Ballard and colleagues analyze fast multiplication's normwise bounds, input scaling and nonuniform recursive formulas. De Groote's orbit theorem and the geometry of the Strassen family are established. Bagnara and colleagues study inverse interval propagation for floating-point operations. None of these ingredients is claimed as a new general technique. The research candidate here is the exact inverse image for the seven stored operands, its sharp per-output decision and repair, and the quantitative loss for a well-conditioned block family. Priority for this particular combination is unconfirmed. [Miller](https://doi.org/10.1137/0204009) · [Ballard et al.](https://www.cs.cornell.edu/~arb/papers/fast-matmul-simax2016.pdf) · [Geometry](https://arxiv.org/abs/1610.08364) · [Bagnara et al.](https://doi.org/10.1007/s10601-021-09322-9)

Replay in this directory using Python with NumPy 2.2.6 and, for the device experiments, PyTorch 2.9.1 with Apple MPS.

```sh
python verify_channel.py
python metal.py
python panels.py
python panels.py --confirmation
```

# The cost of adaptive routing in rounded Strassen multiplication

At one standard Strassen level, allow an individual swap of each corresponding pair of rows of the left matrix, inner coordinates of both matrices, and columns of the right matrix. At size 128, this permits $2^{192}$ labeled routes. There is a well-conditioned family on which, even if the encoder chooses its route after seeing the inputs and its route tag is free, **exactly 42,916 additional fixed-length bits** are necessary and sufficient to recover the correctly rounded product. The right operand is the identity. The decoder sees the seven rounded input forms, the chosen route and the side bits. This is a zero-error statement for every input in the specified family. Access to the original left matrix, an identity shortcut that uses it, different encodings, retaining more precision, and arbitrary permutations across pairs change the problem.

## 1. A routing problem on signs

Write $n=2m$. Let $r_i,s_k,t_j$ be the row, inner and column pair-swap bits. The operation is algebraically legal since $(P_r A P_s^T)(P_s B P_t^T)=P_r AB P_t^T$. At a scalar position $(i,k)$ of the four left quadrants the raw diagonal consists of one of the two opposite pairs. Its choice depends only on $r_i\mathbin\oplus s_k$. Simultaneously interchanging rows and columns exchanges the two raw entries and permutes the stored sums, giving exactly the same number of compatible inputs.

In particular, let $h^A_{ik}(p)$ be the base-two logarithm of the number of numeric FP16 local inputs consistent with the seven stored forms when the local parity is $p$. The earlier [inverse-image formula](../RESULT.md) computes it. Compute $h^B$ similarly for the right operand. The two-sided fixed-route log ambiguity is exactly

$$
 \sum_{ik} h^A_{ik}(r_i\oplus s_k)+\sum_{kj} h^B_{kj}(s_k\oplus t_j).
$$

Write each cost as its average minus a coefficient times the sign product, with coefficient $(h(1)-h(0))/2$. With signs $(-1)^r,(-1)^s,(-1)^t$, minimizing this expression is equivalent to maximizing the bipartite sign sum of the stacked matrix of left coefficients and transposed right coefficients. For fixed inner signs the best outer signs are obtained by taking the signs of the corresponding row sums. This identity holds for actual observed numerical inputs. Optimizing input ambiguity alone gives no guarantee on measured forward error.

## 2. A carrier for any sign matrix

At each quadrant position use two identical anchors from $\{1,-1\}$ on one opposite pair and two independently chosen small numbers on the other. A mask $M_{ik}\in\{-1,+1\}$ prescribes the parity that puts the small numbers on the raw diagonal. Under that parity the encoder transmits both small numbers exactly. Under the other parity, the seven stored values are independent of both numbers since $\operatorname{RN}(\pm1+x)=\pm1$ for $|x|\le2^{-12}$ in binary16 with ties-to-even. The placement of small entries is fixed and known; their values vary independently over an alphabet of size $q$. With $B=I$, all distinct assignments require different correctly rounded outputs.

For route signs $u,v$ the count of positions whose small entries are hidden is

$$
 d(u,v)=(m^2-u^T Mv)/2.
$$

This gives a polynomial reduction even on nominal input matrices with entries only zero and one. Use anchors $+1$ and set all small entries to zero. At a matched position the inverse image in the *entire finite binary16 lattice* consists of one local input. At an unmatched position its size is $6145^2$. The exact objective is therefore equivalent to the Gale–Berlekamp switching problem. The decision whether some route leaves at most a specified number of hidden sites is NP-complete. The certificate is the pair of sign vectors. On an easy subclass a perfect route exists exactly when every 2-by-2 sign rectangle has product $+1$. Reading the first row and column then reconstructs and verifies a route in $O(m^2)$ time. For example, alternating the required parity by row defeats any single global quadrant choice on half the sites, but the local row switches recover every small input.

The complexity result uses a known hardness theorem. The new ingredient proposed here is the realization of every sign board by the seven *actual rounded* numerical operands. [Roth and Viswanathan, Theorem 4.1](https://ronny.cswp.cs.technion.ac.il/wp-content/uploads/sites/54/2016/05/gale.pdf)

## 3. An explicit sharp obstruction with condition number close to one

Let $m=4^k$, and use the Walsh sign mask $H_{ij}=(-1)^{i\cdot j}$ on binary indices of length $2k$. Since $HH^T=mI$, every route satisfies $u^THv\le m^{3/2}$. Equality is attained by the quadratic signs $v_j=(-1)^{j_1j_2+\dots+j_{2k-1}j_{2k}}$ and $u=\operatorname{sign}(Hv)$. Indeed the Walsh transform of the one-pair sign table factors, with every component of magnitude 2. Tensoring gives constant magnitude $\sqrt m$. Hence exactly $m^2-m^{3/2}$ independently chosen small entries remain hidden even under the best fixed route.

For conditioning, choose $S_{ij}=(-1)^{i^TLj}$, where $L$ is block diagonal over the binary field with blocks $((0,1),(1,1))$. Both $L$ and $I+L$ are invertible. Use the same anchor $S_{ij}$ on the two large entries of each site. The unperturbed matrix has the form $((U,V),(V,U))$. Under an orthogonal change of coordinates its diagonal blocks are $U+V=S$ and $U-V=\pm(S\circ H)$, both Hadamard. All singular values of the unperturbed matrix are $\sqrt m$. Each row and column of its perturbation has at most $m$ small entries, so its spectral norm is at most $m2^{-12}$. At $m=64$, every left input has condition number at most $513/511$. The best fixed route hides 3,584 entries. The binary16 replay flips all their signs simultaneously and checks equality of the seven stored operand arrays bit for bit.

## 4. Counting what the choice of route itself can convey

Suppose a route $a$ reveals a coordinate subset and hides $k_a$ independent $q$-ary symbols among $N$ symbols. A deterministic selector may use all symbols when choosing its route. The decoder knows the route. The exact number of additional fixed-length bits required in the worst case is

$$
 b_* = \max\!\left(0,\left\lceil -\log_2 \sum_a q^{-k_a}\right\rceil\right).
$$

The counting lower bound follows since there are $q^{N-k_a}$ distinct labels for each route. For sufficiency, construct a bipartite graph with full assignments on the left and all labeled observations, each with $2^b$ copies, on the right. An assignment is adjacent to its legal transcripts. For any set $T$ of assignments, the projection under route $a$ takes at least $|T|/q^{k_a}$ values, since no inverse image has more than $q^{k_a}$ members. Because the route labels are disjoint, the counting bound implies Hall’s condition for every $T$. A matching assigns a uniquely decodable transcript to each input. This is an existence proof; it does not give a practical encoder at size 128. Charging the route tag itself adds its transmission cost.

Here $N=2m^2$ and $k_a=m^2-u^THv$. The exact sum involves a bipartite Ising partition function. The $m$ column bits of the output are free labels in this protocol even though they cannot alter the left encoder. Dropping those bits increases the result by $m$ whenever both bit minima are positive.

## 5. Exact binary16 value at size 128

At $m=64$ let $w=Hv$ and $D=512-\sum_i|w_i|$. The number of possible transcripts before side bits equals $2^{64}q^{4096+512}F$, where

$$
 F=\sum_{v\in\{-1,1\}^{64}} q^{-D}\prod_i(1+q^{-2|w_i|}).
$$

When $D=0$, all Walsh coefficients have magnitude 8. There are $K=5{,}425{,}430{,}528$ such sign vectors by the published enumeration of six-variable bent functions. We use this published count as an input. The verifier independently enumerates all spectra in the four- and sixteen-site versions. [Preneel, Chapter 8](https://homes.esat.kuleuven.be/~preneel/phd_preneel_feb1993.pdf)

For the remaining terms, $D$ is a positive multiple of four since every coefficient is even and $\sum_i w_i$ is a multiple of 64. Parseval gives $\sum_i(|w_i|-8)^2=16D$, so the number of zero coefficients is at most $D/4$. Each nonzero coefficient has magnitude at least 2. For $q\ge4096$, the total contribution of nonflat spectra is less than $2^{64}(2^{1/4}/q)^4(1+q^{-4})^{64}<2^{18}$. The flat spectra contribute $K(1+q^{-16})^{64}$, which lies between $K$ and $K+1$. Thus

$$
 K\le F<K+2^{18}+1.
$$

Using integers alone, the two endpoints give the same minimum $b$ such that $2^b 2^{64} F\ge q^{3584}$. All zero and normal binary16 values with magnitude at most $2^{-12}$ give $q=4099$; including subnormals gives $q=6145$.

| Family at 128×128 | Best fixed route | Adaptive route, 192-bit tag free |
|---|---:|---:|
| Zero and normal numbers | 43,012 extra bits | **42,916 extra bits** |
| Subnormals also allowed | 45,106 extra bits | **45,010 extra bits** |

## Checks and prior work

The [replay](verify.py) checks 256 small switching reductions, 64 two-operand cases, three orthogonal constructions, the exact integer bounds and maximum bipartite matchings of FP16 transcripts on a small complete input set. [Numeric receipt](checks.json). Run with NumPy and SciPy using a single BLAS thread.

The underlying switching complexity, Walsh transforms, bent counts and Hall’s theorem are established mathematics. Prior numerical work includes recursive rotations and randomized bilinear formulas. The candidate result is the reduction for stored Strassen operands, the well-conditioned carrier and its sharp zero-error bit cost under adaptive routing. Priority has not been independently established. The statements concern one standard Strassen level and paired coordinate permutations with tags. They make no assertion about arbitrary algorithms retaining the inputs or about typical GPU speed. [Recursive rotations](https://www.comp.nus.edu.sg/~wongwf/papers/HiPC-2018.pdf) · [Malik and Becker](https://arxiv.org/abs/1905.07439) · [Prior zero-error coding work](https://doi.org/10.3390/e26040338)

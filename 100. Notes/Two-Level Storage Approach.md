---
Data: 2026-10-30T14:07:00
Tags:
  - note
  - youngling
Connection:
  - "[[Algorithm Engineering]]"
  - "[[Set Intersection]]"
Area:
  - "[[Master's Degree.base]]"
---
# Two-Level Storage Approach

To bypass the issues with the high number of recursive call in [[Mutual Partitioning]] and [[Merge-Based Approach]] we can use [[Doubling Search]], but this last approach stil suffering of inefficient when it is executed in a hierarchical memory. 

To avoid scanning long posting lists sequentially, we can use the **Two-Level Storage Approach**. The main idea is to:
1. **Pre-process** the lists in the collection (specifically the longer list $A$ of size $n$).
2. Logically **partition** the list into blocks of size $L$.
3. Copy the first element (header) of each block into an **auxiliary sequence** $A'$.
4. Use this auxiliary sequence during queries to skip blocks that cannot contain intersecting elements.

**1. Pre-processing Phase**
- Consider a sorted set $A$ of length $n$, assuming $n$ is a multiple of $L$ (i.e., $n = h \cdot L$).
- $A$ is partitioned into $h = n/L$ contiguous blocks $A_i$ of size $L$ each.
- The first element of each block $A_i$ is copied into an auxiliary sequence $A'$ of size $h$: 
$$A'[i] = A_i[1] = A[(i-1) \cdot L + 1]$$
**2. Query Phase (**$A \cap B$**)**
Given a preprocessed set $A$ (size $n$) and a query set $B$ (size $m$, with $n \ge m$), the intersection proceeds in **two phases**:
- **Phase 1: Merge** $A'$ **and** $B$
    - Apply the linear `MERGE` procedure to combine the auxiliary sequence $A'$ (size $n/L$) and the list $B$ (size $m$) into a single sorted sequence.
    - **Time complexity**: $O(n/L + m)$.
    - **Outcome**: This partitions $B$ into sub-sequences $B_i$, where $B_i$ contains elements of $B$ falling in the range $[A_i[1], A_{i+1}[1])$.
    - **Key optimization**: If $B_i = \emptyset$, the corresponding block $A_i$ is **skipped entirely** (never loaded or scanned).
- **Phase 2: Local Block Intersections**
    - For each **non-empty** sub-sequence $B_i \neq \emptyset$, execute a standard [[Merge-Based Approach|merge-based set-intersection]] between block $A_i$ (size $L$) and $B_i$ (size $|B_i|$).
    - **Time per non-empty block**: $O(|A_i| + |B_i|) = O(L + |B_i|)$.

 Since $B$ has $m$ elements, there are at most $m$ non-empty sub-sequences $B_i$. Summing over all non-empty blocks: 
$$\sum_{B_i \neq \emptyset} (L + |B_i|) \le m \cdot L + \sum |B_i| = m \cdot L + m = O(m \cdot L)$$
So, in the end, the **time complexity**: 
$$T(n, m) = \text{Phase 1} + \text{Phase 2} = O\left(\frac{n}{L} + m\right) + O(m \cdot L) = \mathbf{O\left(\frac{n}{L} + m \cdot L\right)}$$
If we consider a **optimal Block Size (**$L$**)** to minimize $T(n, m)$, balance the two terms $\frac{n}{L} = m \cdot L$: 
$$L = \sqrt{\frac{n}{m}}$$
the **final optimal complexity**: Substituting $L = \sqrt{n/m}$ into the total time formula yields: $$T(n, m) = O\left(\frac{n}{\sqrt{n/m}} + m \sqrt{\frac{n}{m}}\right) = \mathbf{O(\sqrt{n \cdot m})}$$

Summing up the time complexity of the two phases we can say this:

> [!success] Theorem
> The algorithm based on the two-level storage paradigm solves the sorted set intersection problem in $O(\frac{n}{L} + mL)$ time and $O(\frac{n}{LB} + \frac{mL}{B} + m)$ I/Os, where $B$ is the disk-page size of the two-level memory model



# References
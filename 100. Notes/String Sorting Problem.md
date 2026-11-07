---
Data: 2026-11-01T16:39:00
Tags:
  - note
  - youngling
Connection:
  - "[[Algorithm Engineering]]"
  - "[[String Sorting]]"
Area:
  - "[[Master's Degree.base]]"
---
# String Sorting Problem

In the part related to [[Sorting Atomic Items]] we spoke about sorting atomic elements, that means they occupy fixed-constant space or have to be managed in their entirety as atomic objects, now we will speak about **variable-length size** elements (aka **strings**)

> [!NOTE] Definition
> Given a sequence $S[1,n]$ of strings, with total length $N$ and drawn from an alphabet of size $\sigma$, sort these strings into ascending lexicographic order.

A first naive approach can be to to use **comparison-based** algorithms such as [[Quick-Sort]] and [[Merge-Sort]] by implementing a proper comparison function between pairs of strings, but this can be a lot expensive:
1. for example with a $L=N/2$ average length of strings in $S$, che time complexity would be $O(Ln\log n) = $O(N\log n)$  average time on RAM
2. Another key limitation in the memory hierarchy is that $S$ is typically implemented as **array of pointers** to strings that are spread in the internal memory of the computer, that is not optimal in terms of I/O complexity

### Lower Bound
To analyze the lower bound of the sorting problem let $d_s$ be the length of the shortest prefix of the strings $s\in S$ that distinguishes it from other strings in the set.
- This value is called **distinguishing prefix** of the string $s$
- The sum of these values over all strings in $S$ is called the **distinguishing prefix of the set $S$** detonated by
$$
d = \sum_{s\in S} d_s
$$
It's evident that any string sorter must compare the initial $d_s$ characters of $s$, otherwise it would be unable to distinguish $s$ from the other strings in $S$ and thus find its lexicographic position in the sorted set.

So $\Omega(d)$ is a term that must appear in the string-sorting lower bound, but his term does not take into account the cost of computing the sorted order among the $n$ strings, which is $\Omega(n\log n)$ string comparisons, and thus at least $\Omega(n\log n)$ character comparisons

> [!success] Theorem
> Any algorithm solving the string-sorting problem must execute $\Omega(d + n \log n)$ character comparisons

This formula deserves a few comments, Assume that $n$ is a power of two:
- the $n$ strings of $S$ are binary, share the initial $l$ bits, 
- and differ for the other $\log n$ bits

So we have:
$$
d_s = l + \log n \text{ and } d = n(l + \log n) = N
$$
The **lower bound** ins this case is $\Omega(N + n\log n) = \Omega(N)$ bacause $N = n(l + \log n) \geq n\log n$

# References
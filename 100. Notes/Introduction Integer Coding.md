---
Data: 2026-12-07T23:47:00
Tags:
  - note
  - youngling
Connection:
  - "[[Algorithm Engineering]]"
  - "[[Integer Coding]]"
Area:
  - "[[Master's Degree.base]]"
---
# Introduction Integer Coding

First of all let's define the problem that we want solve:

> [!NOTE] Definition
> Let $S = s_1, \dots, s_n$ be a sequence of positive integers $s_i$, possibly repeated. The goal is to represent the integers of $S$ as binary sequences that are self-delimiting and use just a few bits

So we can note that the **basc requirements** is to have **positive integers**. This requirements **can be relaxed** by computing the minimum value in $S$ among the negative integers and then summing its absolute value of all $s_i$

### Fixed-Size Approach
The first and simplest idea to solve this problem is surely the one that takes $m = \max_j s_j$ and then encodes each integer $s_i \in S$ by using $\big \lceil \log_2 (m+1) \big\rceil$ bits. This **fixed-size encoding** is efficient whever the set $S$ **is not very spread out** and is concentrated around the value zero.

Another problem here is that this code is not self-delimiting, and in fact we cannot concatenate the binary encoding of all $s_i$ and still be able to distinguish each codeword.

**Example**: $S=\{1,2,3\}$ an the output bit sequence 11011, which is produced by using their binary encoding: $1, 10, 11$. It's evident that we could derive many compatible sequence of integers from $11011$ such as $\{6, 1, 1\}$ or $\{1,2,11\}$

### Unary Code
The unary code $U(x)$ for an integer $x\geq 1$ is given by a sequence of $x-1$ bits set to 0, ended by a (delimiting) bit set to 1.

The **correctness** of the condition that $x\neq 0$ is easily established although this code can also be made to work on all non negative integers just by writing $x$ bits set to $0$ rather than $x-1$

All this technicality will be neglected with more advance technique, we can formalize the amount of bits to encode integers with a statement deriving from **Shannon's coding theorem**

> [!success] Theorem
> From **Shannon** we can say that the ideal code length $L(c)$ for a symbol $c$ is equal to $\frac{1}{P(c)}$ bits, where $P(c)$ is the probability of occurrence of symbol $c$.


# References
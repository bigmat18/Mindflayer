---
Data: 2026-11-03T21:13:00
Tags:
  - note
  - youngling
Connection:
  - "[[Algorithm Engineering]]"
  - "[[Substring Search]]"
Area:
  - "[[Master's Degree.base]]"
---
# Suffix Array

The suffix array for a text $T$ is the array of pointers to all text suffices **ordered lexicographical** (ordinati alfabeticamente). We use the notation $SA(T)$ to denotate the suffix array built over $T$.
- It occupy $O(n + n) = O(n)$ where first $n$ is int and second char
- Because of the lexicographic ordering, $SA[i]$ is the i-th smallest text suffix, so $suff_{SA[1]} < suff_{SA[2]} < \dots < suff_{SA[n]}$ where $<$ is the lexicographic order between strings.
- Another usefull concepts is the **longest common prefix** between two consecutive suffixes $suff_{SA[i]}$ and $suff_SA[i+1]$

![[Pasted image 20261103211521.png|491]]

The algorithm is built using a [[Binary Search]] we just an extra complexity for `strncmp`

![[Pasted image 20261103212122.png|523]]

So we have that:
- **Time Complexity**: $O(p \log n)$ where $p$ is the length of the prefix
- **I/O Complexity**: $O(\log n)$ memory access in the worst case
- **Space Complexity**: $\Theta(n(\log n + \log \sigma))$ bits, where the first term accounts for the suffix array, and the second for the text

### Suffix-Array Construction
Given that the suffix array is a sorted sequence of suffixes, the most intuitive way to construct $SA$ is to use an efficient comparison-based sorting algorithm.

![[Pasted image 20261103213056.png|546]]

This algorithm use the C-Style built-in procedure `QSort` as sorter and a properly defined `Suffix_cmp` for comparing suffixes:
```
Suffix_cmp(char **p, char **q){ return strcmp(*p,*q); }
```

> [!NOTE] Note
> Notice that the suffix array is **initialized with the pointers to the real starting positions in memory of the suffixes to be sorted**, and not the integer offsets from 1 to n as stated in the formal description of SA. 
> The reason for this is that, here, `Suffix_cmp` **does not need to know T’s position in memory**, because its actual parameters, passed during an invocation, provide directly the starting memory positions of the suffixes to be compared.

A major drawback of this simple approach is that it's not I/O-efficient for two main reasons:
- the optimal number $O(n \log n)$ of comparisons new involves variable length strings which may consist of up to $O(n)$ char
- and locality in SA does not translate into locality in suffix comparisons because of the fact that sorting permutes the string pointers rather the strings themselves.
# References
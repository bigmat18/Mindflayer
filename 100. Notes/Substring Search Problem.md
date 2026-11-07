---
Data: 2026-11-03T20:21:00
Tags:
  - note
  - youngling
Connection:
  - "[[Algorithm Engineering]]"
  - "[[Substring Search]]"
Area:
---
# Substring Search Problem

This problem is also known as **full-text searching** or **substring searching** and it's formally defined as follow:

> [!NOTE] Definition
> **The substring-search problem**: given a text string $T[1,n]$, drawn from an alphabet of size $\sigma$, preprocess it in a way that it is efficient to subsequently retrive (or just count) all text positions where a query pattern $P[1, p]$ occurs as a substring of test $T$.

It's evident that this problem can be solved by brute-forcefully comparing $P$ against every substring of $T$, thus taking $O(np)$ time in the worst case.

We have already seen many different way to resolve the search of a pattern $P$ in a dictionary $D = \{s_1, \dots, s_n\}$ like [[Patricia Trie]], [[Compacted Trie]], [[MW Quick-Sort for String#Ternary Search Tree|Ternary Search Tree]] but this problem can not be solved with this approaches.

First of all we can reformulate this problem in the following way:
- We assume that text $T$ ends with a special charachter $T[n] = \$$ which is smaller than any other alphabet 
- We use $suff_i$ to denote the i-th suffix of text $T$, namely the sub-string $T[1,n]$.

> [!NOTE] Observation
> If $P=T[i, i+p-1]$, then the pattern occurs at text position $i$ and thus we can state that $P$ is a prefix of the $i-th$ text suffix, that is, $P$ is a prefix of the string $stuff_i$

Given this observation, we can form with all text suffixes the dictionary $SUF(T)$ and state that **searching for P as a substring of T boils down to searching for $P$ as a prefix of some string in $SUF(T)$**. In addition, since there is a bijective correspondence among the text suffixes prefixed by $P$ and the pattern occurrences in $T$, then:
- the suffixes prefixed by $P$ occur contiguously into the lexicographically sorted $SUF(T)$
- the lexicographic position of $P$ in $SUF(T)$ immediately precedes the block of suffices prefixed by $P$

![[Pasted image 20261103211041.png|634]]
# References
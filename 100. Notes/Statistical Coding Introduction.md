---
Data: 2026-11-29T17:56:00
Tags:
  - note
  - youngling
Connection:
  - "[[Algorithm Engineering]]"
  - "[[Statistical Coding]]"
Area:
  - "[[Master's Degree.base]]"
---
# Statistical Coding Introduction

The statistical coding is an operation that we execute on a sequence $S$ of symbols (aka test) drawn from an alphabet $\sum$. Symbol can represent many things:
- **Text compression** when we work with characters
- **DNA** bases for genomic-database compression
- **bits** this is the realm of classic data compression
- **integers** in this case we go in the [[Integer Coding]] category

When we work with statistical coding the code that we derive is an **optimal prefix-free code for the integers of S** which anyway is slower in both compression and decompression if it compared with [[Integer Coding]]

Conceptually this type of compression is divided in two phase:
1. **Modelling Phase**: here the statistical properties of the input sequence are computed and a **model** is built
2. **Coding Phase**:  in this phase the model is used to derive codewords for the symbols of $\sum$ and they are then used to compress the input sequence
### [[Huffman Coding]]
### [[Canonical Huffman Coding]]
### [[Arithmetic Coding]]
# References
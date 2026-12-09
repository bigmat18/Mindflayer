---
Data: 2026-11-29T19:57:00
Tags:
  - note
  - youngling
Connection:
  - "[[Algorithm Engineering]]"
  - "[[Statistical Coding]]"
Area:
  - "[[Master's Degree.base]]"
---
# Canonical Huffman Coding

The [[Huffman Coding]] has two main limitations:
- It ha to store the structure of the tree in the **preamble** and this ca be costly if alphabet $\sum$ is large
- **Decoding is slow** because it has to traverse the whole tree for each codeword, and every edge of the path (bit of the codeword) may elicit one **[[Cache Memory|cache misses]]**. Thus the total number of cache misses could be equal to the total number of bits constituting the compressed file

This is an elegant variant of classic Huffman code that alleviates these problems by introducing a special restructuring of the Huffman tree that allows extremely fast decoding and a small memory footpring

The idea is **to transform the classic Huffman tree into another Huffman tree**, it will be equivalent but structured in a way that **path lengths do not increase as we move from the leftmost to the rightmost left**.

This restructuring is obtain in a surprising way via five steps which involve only arrays and basic arithmetic operations:
1. Compute the codeword length $L(\sigma)$ for each symbol $\sigma \in \sum$ according to the classical Huffman's algorithm. Say `max` is the maximum codeword length (in bits)
2. Construct the array `symb[1, max]` which stores in the entry `symb[l]` the list of symbols having Huffman codeword of $l$ bits
3. Construct the array `num[1, max]` which stores in the entry `num[l]` the number of symbols having Huffman codeword of $l$ bits
4. Derive from the array `num` (then discarded) the array `fc[1, max]` which stores in the entry `fc[l]` the first codeword of all symbols encoded with $l$ bits.
$$\mathbf{fc[l] = \left\lfloor \frac{fc[l+1] + num[l+1]}{2} \right\rfloor}$$
5. Implicitly assign consecutive codewords to the symbols in `symb[l]` starting from the codeword `fc[l]` and having length `l` bits. "Implicitly" here means that they are not stored in memory but they are created on the fly as needed by the encoding/decoding process.

![[Pasted image 20261130000341.png]]

At the end, we will store only `fc` and `symb` for a total space complexity that is at most $max²$ bits to store `fc` and at most $(|\sum| + max)\log_s(|\sum|+1)$ bits to encode table symb. 
1. So the first advantage its that we don't need to store explicitly the tree structure via pointers with a saving of $\Theta(|\sum| \log_2|\sum|)$ bits. Now in the **preamble** we can just store codeword lengths
2. Se second important advantage is in decoding procedure which does not need to percolate the huffman tree, but only operates on the two available arrays, thus inducing at most two cache misses per decoded symbol

![[Pasted image 20261130000309.png]]


# References
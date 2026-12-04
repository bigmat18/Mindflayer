---
Data: 
Tags:
  - note
  - youngling
Connection:
Area:
---
# Arithmetic Coding

The advantage of this algorithm is that **it can code symbols arbitrary close to the 0-th order entropy, by possibly using a fraction of bits per symbol.** This bring to a much better compressione than [[Huffman Coding]] on skewed distributions

As we have already saw, the Huffman code cannot achive a compression ratio better than $1/\log_2|\sum|$ the best case occuring when we substitute one symbol with just one bit.

To overcome this problem, arithmetic coding relaxes the request to define a prefix-free code-word for each individual symbol by adopting a different strategy in which every bit of the compressed output can represent more than one input symbol.

![[Pasted image 20261202230342.png|557]]


# References
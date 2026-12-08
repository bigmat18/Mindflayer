---
Data: 2026-12-08T02:07:00
Tags:
  - note
  - youngling
Connection:
  - "[[Algorithm Engineering]]"
  - "[[Integer Coding]]"
Area:
  - "[[Master's Degree.base]]"
---
# Variable-Byte Code

This technique uses a sequence of bytes to represent an integer, thus achieving a significant decoding speed. The variable-byte code for $x$ is constructed as follows:
- its binary represent $B(x)$ is padded to the left with a sequence of 0 in order to guarantee that its length is a multiple of 7
- then, this binary sequence is partitioned into **groups of seven bits** each
- a flag bit is appended to each such group to indicate whether it is the last one (bit set to 0) or not (bit set to 1) of x's representation

![[Pasted image 20261208021228.png]]

The **decode** is simple:
- the byte sequence is scanned until a byte is found whose value is smaller than 128
- then all flag bits are removed and the resulting binary sequence is interpreted as a positive integer

The minimum amount of bits necessary to encode an integer $x$ is 8, and on average four bits are wasted because of the padding. Hence this method is appropriate for large values of $x$


> [!NOTE] Fact
> The variable-byte coe of a positive integer $x$ takes $8\big\lceil \frac{|B(x)|}{7} \big\rceil$ bits, and thus it is optimal for the distribution $P[x] \approx \sqrt[7]{1/x^8}$

La dimensione minima è sempre **8 bit** (1 byte) e, in media, si sprecano **4 bit** per intero a causa del padding. Per questo motivo è poco adatto a interi molto piccoli (dove spreca spazio), mentre funziona bene su numeri grandi

# References
---
Data: 2026-12-08T00:10:00
Tags:
  - note
  - youngling
Connection:
  - "[[Algorithm Engineering]]"
  - "[[Integer Coding]]"
Area:
  - "[[Master's Degree.base]]"
---
# Elias Codes
There are two very simple **universal codes** for integers that use a **fixed model**. 

> [!NOTE] Note
> The adjective **universal** here relates to the property that the length of the code is $O(\log x)$ for any integer $x$. So it's just a **constant factor** longer than the binary code $B(x)$ which has length $\lceil \log(x+1) \rceil$ with the additional desirable property of being prefix-free

### Gamma ($\gamma$)
The $\gamma$-code represent an integer $x$ as a binary sequence composed by two parts:
- a sequence of $|B(x)| - 1$ zeros delimited by the first 1, which also correspond to the first bit of the binary representation of $B(x)$
- followed by the binary representation $B(x)$

**Decode**: the decode operation can be done linearly:
1. Count the consecutive number of zeros up to the first 1, let's say this number is $c$
2. Fetch the following $c+1$ bits and interpret the $c$-long binary sequence as the integer $x$

![[Pasted image 20261208002453.png]]

We can say the bits complexity via Shannon's condition

> [!success] Theorem
> The $\gamma$-code of a positive integer $x$ takes $2 \lceil \log_2(x+2)\rceil -1$ bits, and thus it is optimal for the distribution $P(x) \approx 1/x²$. This within a factor of two from the bit length $|B(x)| = \lceil \log_2 (x+1) \rceil$ of the binary code of $x$

### Delta ($\delta$)
The **inefficiency** in the $\gamma$-code resides in the unary coding of the length $|B(x)|$, which is really costly as $x$ becomes larger and larger. In order to mitigate this problem Elias introduced the $\delta$-code, which applies the $\gamma$-code in place of the unary code

![[Pasted image 20261208004435.png]]

The $\gamma(x)$ consists of two parts:
1. the first encodes $\gamma(|B(x)|)$
2. the second encodes $x$ in binary

Note that, since we are using the $\gamma$-code for $B(x)$'s length, the first and the second parts do no share any bits; moreover, we observe that $\gamma$ is applied to $|B(x)|$ which is guaranted to be a number greater than zero

**Decode**: is spited in two phases:
1. We decode $\gamma(|B(x)|)$ 
2. Than we fetch the next $|B(x)|$ bits which encode the value $x$ in binary

As see above for gamma also here we can analyze the bits complexity using Shannon's condition:

> [!success] Theorem
> The $\delta$-code of a positive integer $x$ takes about $1 + \log_2 x + 2\log_2 \log_2 x$  bits, and thus it is optimal for the distribution $P[x] \approx \frac{1}{x(\log x)^2}$. This is within a factor of $1 + o(1)$ from the bit length $|B(x)| = 2 \rceil \log_2 (x+1) \lceil$ of the binary code of $x$


# References
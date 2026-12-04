---
Data: 2026-12-04T01:04:00
Tags:
  - note
  - youngling
Connection:
  - "[[Algorithm Engineering]]"
  - "[[Dictionary-Based Compressors]]"
Area: "[[Master's Degree.base]]"
---
# LZW

The main objective for this algorithm then [[LZ78]] is to avoid the need for the second component of the pair $<id(\alpha),c>$, and thus for the byte representing the additional symbol. To accomplish this goal, before the start of the algorithm **all possible one-symbol strings are written to the dictionary**, this means that the phrase-ids from 0 to 255 have been allocated tho these one-byte symbols.

After this inizialization we can exectue the compression algorithm via **parsing** of $S$:
1. **Ricerca**: Trova il più lungo prefisso $\alpha$ già presente nel dizionario.
2. **Emissione**: Emette **soltanto l'ID di** $\alpha$ (nessun carattere esplicito allegato).
3. **Aggiornamento del dizionario**: Inserisce la nuova frase estesa $\alpha \cdot c$ assegnandole il prossimo ID libero (es. 256, poi 257, ecc.).
4. **Avanzamento**: La ricerca della frase successiva riparte da $c$ (non dal carattere successivo a $c$, a differenza di LZ77 e LZ78).

Poiché il flusso compresso contiene solo ID, il decompressore deve aggiornare il proprio dizionario con **un passo di ritardo (disallineamento)** rispetto al compressore

![[Pasted image 20261204013407.png]]

Let's assume that decoding has to process two consecutive ids $i'$ and $i''$, the **decoder**, in order to realign the dictionary, has to create the new phrase $f$ from the reading of $i'$ and $i''$, setting $f = \alpha' \alpha''$ where $\alpha''$ is the first character of the phrase $\alpha''$

Il decompressore parte con lo stesso dizionario base del compressore: i caratteri da 0 a 255 (singoli byte ASCII). Il primo ID libero per le nuove frasi è **256**. Mantiene in memoria l'ultima frase decodificata al passo precedente, che chiamiamo $\alpha'$:
1. Legge il nuovo ID dal file, che chiamiamo $i''$.
2. Cerca $i''$ nel dizionario e recupera la stringa corrispondente $\alpha''$.
3. **Emette in output** la stringa $\alpha''$.
4. **Aggiorna il dizionario**: la nuova frase che il compressore aveva generato al passo precedente era formata dalla vecchia frase $\alpha'$ più il primo carattere della nuova frase $\alpha''$1. Quindi il decompressore inserisce: $$f = \alpha' \cdot \alpha''$$1 nel dizionario con il prossimo ID libero.
5. Pone $\alpha' = \alpha''$ e ripete per l'ID successivo.

**Example**: $S = \text{"aabbabab"}$. Il compressore produce questa sequenza di ID: $$\mathbf{97, \quad 97, \quad 98, \quad 98, \quad 257, \quad 260}$$

| ID Letto | Frase nel Dizionario   | Output    | Nuova voce aggiunta al Dizionario   | Note                                                                                                                       |
| -------- | ---------------------- | --------- | ----------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| **97**   | `'a'`                  | `"a"`     | _Nessuna (è il primo carattere)_    | Memorizza $\alpha' = \text{"a"}$.                                                                                          |
| **97**   | `'a'`                  | `"a"`     | ID 256 = `"a"` + `'a'` = **"aa"**   | Memorizza $\alpha' = \text{"a"}$.                                                                                          |
| **98**   | `'b'`                  | `"b"`     | ID 257 = `"a"` + `'b'` = **"ab"**   | Memorizza $\alpha' = \text{"b"}$.                                                                                          |
| **98**   | `'b'`                  | `"b"`     | ID 258 = `"b"` + `'b'` = **"bb"**   | Memorizza $\alpha' = \text{"b"}$.                                                                                          |
| **257**  | `"ab"`                 | `"ab"`    | ID 259 = `"b"` + `'a'` = **"ba"**   | Memorizza $\alpha' = \text{"ab"}$.                                                                                         |
| **260**  | **NON ESISTE ANCORA!** | **"aba"** | ID 260 = `"ab"` + `'a'` = **"aba"** | **CASO CRITICO!** L'ID 260 è sconosciuto. Lo deduce facendo $\alpha' + \alpha' = \text{"ab"} + \text{'a'} = \text{"aba"}$. |

Testo finale decodificato: **"aabbabab"**.
# References
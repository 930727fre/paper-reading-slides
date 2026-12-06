---
marp: true
theme: gh-readme
paginate: true
header: '# xKV'
title: 'xKV: Cross-Layer KV-Cache Compression via Aligned Singular Vector Extraction'
description: '相鄰層的 KV cache 共用同一組低秩係數：把數層 concat 後做一次 SVD，8 倍壓縮下準度幾乎不掉；搭配 selective reconstruction，throughput 最高 4.23 倍。'
---

<!-- _class: cover -->
<!-- _paginate: false -->

# xKV: Cross-Layer KV-Cache Compression via Aligned Singular Vector Extraction

`Cornell` `NYCU` `ICML 2026` `arXiv 2503.18893`

Chi-Chih Chang, Wei-Cheng Lin, Chien-Yu Lin, Hung-Yueh Chiang, Yash Akhauri, Yucheng Li, Huiqiang Jiang, Xilai Dai, Luis Ceze, Kai-Chiang Wu, Mohamed Abdelfattah

報告人：莊翔鈞

<!--
今天報告的是 xKV，發表在 ICML 2026。主要是康乃爾 Abdelfattah 教授和交大吳凱強教授的團隊，另外還有華盛頓大學、UT Austin、Surrey 和微軟亞洲研究院。第一作者張機智跟上次報的 Palu 是同一位，可以把它看成 Palu 團隊的下一步。
它處理的一樣是長文本 KV cache 太大的問題，也是 low rank 的方法。差別是 Palu 在每一層裡面壓縮，xKV 是跨好幾層一起壓縮，而且是 post-training。跟 Palu 一樣，這篇是純演算法加 GPU 系統，沒有做硬體。
-->

---

## 動機

| 做法 | 代表方法 | 限制 |
|---|---|---|
| 單層壓縮 | quantization、eviction、Palu | 只用到同一層內的冗餘 |
| 跨層，要重新訓練 | CLA、YOCO | 不適用現成模型 |
| 跨層，post-training | MiniCache | 假設不成立，只壓得到 **1.3x** |
| **xKV** | — | 跨層、post-training，壓到 **8x** |

<!--
上次的 Palu，還有 quantization、token eviction，都是在每一層裡面各自壓縮，沒有用到層跟層之間的冗餘。
跨層的做法有一類要重新訓練模型，這裡就不細講。
post-training 的前人做法是 MiniCache。它假設相鄰兩層裡，同一個 token 的向量很像，所以直接把兩層合併成一份。但 xKV 的作者實際量了之後發現，這個相似度其實很低，所以 MiniCache 只壓到 1.3 倍，準度就掉很多。
xKV 想做的是跨層、而且是 post-training，壓到 8 倍。
-->


---

## cosine vs CKA

$X_\ell$：第 $\ell$ 層的 KV cache（$L \times d$），每個 row 是一個 token

| | token-wise cosine | CKA |
|---|---|---|
| 比什麼 | 同一個 token 在兩層的向量 | 兩層各自的 Gram matrix $X_\ell X_\ell^\top$（$L \times L$） |
| 看到什麼 | 每個向量指向哪裡 | token 之間的相對關係 |
| 兩層只差一個整體旋轉 | 變低 | 不變 |

$$
X = AB \ \Rightarrow\ XX^\top = A\,BB^\top A^\top = AA^\top \qquad (B \text{ 的 row 正交})
$$

> CKA 高 → 兩層的係數 $A$ 很像，可以共用

<!--
要量兩層像不像，有兩種量法。
MiniCache 用 token-wise cosine similarity：同一個 token，拿它在第一層和第二層的向量算 cosine，再對所有 token 取平均。它看的是每個向量指向哪裡。
CKA 是先在每一層裡面算 Gram matrix，也就是 token 兩兩之間的內積，得到一張 L 乘 L 的表，再比較兩層的這張表像不像。它看的是 token 之間的相對關係。
兩者差在哪？假設第二層只是把第一層所有 token 一起轉了一個角度。每個向量都換了方向，所以 cosine 會變低；但 token 之間的距離跟夾角都沒變，Gram 一樣，所以 CKA 不變。
SVD可以把矩陣拆成 A 乘 B：A 是每個 token 的係數，B 是方向。代進 Gram，B 會消掉，只剩 A 乘 A transpose。所以 Gram 只跟係數有關，CKA 高就代表兩層的係數很像，可以共用一份。
-->

---

<!-- _class: fig -->

![](fig2ab.png)

<!--
這是作者實際量出來的結果，Llama-3.1-8B 的 V，x軸跟y軸都是層數，每一格是兩層之間的相似度，越紅越像。
左邊是 token-wise cosine similarity。除了對角線是自己跟自己，其他地方幾乎都沒有到很像。所以 MiniCache 那一篇的假設其實有一點問題。
右邊是 CKA。對角線附近是一條很寬的紅帶，代表相鄰好幾層的 CKA 都很高；離得很遠的層才會變藍。
所以同一份資料，用 cosine 看會覺得層跟層不像，用 CKA 看，相鄰層其實共用了很多結構。作者在附錄也驗證了其他模型有同樣的現象。
-->

---

<!-- _class: fig -->

![](fig2c.png)

<!--
CKA 告訴我們相鄰層很像，這張圖直接量化可以省多少。
作者把相鄰的 W 層 KV cache concatenate 起來，變成 L 乘 W·d 的大矩陣，再看要保留 95% 的能量（能量是 singular value 的平方加總，保留 95% 大約等於近似誤差只剩 5%），需要的 rank 佔總維度幾 %。x 軸是接了幾層，紅線是 key，藍線是 value。
如果層跟層之間完全沒有重疊，每多接一層，需要的 rank 也跟著多一份，比例會是一條水平線。但實際上是往下掉的：value 從單層的 63% 掉到接 8 層的 25%。代表接起來之後有大量重疊，可以共用同一組係數。
另外也可以看到 value 需要的 rank 比 key 多很多，比較難壓。
-->

---

## Cross-Layer Factorization

```text
[ X_0 | X_1 | X_2 | X_3 ]  ≈  A · [ B_0 | B_1 | B_2 | B_3 ]
       L × W·d               L×r      每塊 r × d
```

- $W$：一組幾層（預設 4），$r$：保留的 rank
- 一組只做一次 SVD：$A$ 整組共用，$B_\ell$ 每層各一份
- 儲存量：$W L d \ \rightarrow\ L r + W r d$
- prefill 時線上做，128K tokens 時約佔 prefill 時間的 **2.5%**

<!--
Cross layer factorization 具體的做法是把相鄰 W 層的 KV cache concatenate 起來，對這個大矩陣做一次 SVD。
SVD 拆出來的係數 A 只有一份，整組 4 層共用；右邊的方向按層切開，每層各對應到一塊 B。
儲存量原本是 W 乘 L 乘 d，現在 A 那一項只存一次。L 是長文本的長度，是最大的那一項，所以省很多。
跟 Palu 不一樣的是，Palu 分解的是固定的權重，可以離線做一次；xKV 分解的是 KV cache 本身，每個 prompt 都不一樣，所以要在 prefill 時線上做。作者說拆解的成本不大，128K 的時候大約佔 prefill 的 2.5%。而且 L 越長，比例越小，因為 attention 是 L 的平方，SVD 只隨 L 線性成長。
另外 key 存的是還沒做 RoPE 的版本，因為 RoPE 讓每個 token 依位置轉不同的角度，會讓 rank 變高，不好壓。
-->

---

## Decode 重建

cache 只存 $A$、$B_\ell$，每一步算 attention 前要先還原：$\hat{X}_\ell = A\,B_\ell$（key 再補 RoPE）

| | Full attention | xKV 完整重建 |
|---|---|---|
| 每一步讀的資料 | 整份 KV | 比較小的 $A$、$B_\ell$ |
| 每一步多出的運算 | — | $L \cdot r \cdot d$，跟 $L$ 成正比 |
| 瓶頸 | memory-bound | compute-bound |

> 122K tokens 時，attention 只剩 full attention 的 **0.4x**

<!--
decode 的時候，要先把剛剛拆解的A跟B還原回來 變成KV cache。
問題是這個重建的運算量是 L 乘 r 乘 d，跟序列長度成正比，而且每 decode 一個 token，每一層都要各自還原一次自己的 KV。
原本 decode 是 memory-bound，每讀一個元素只做一兩次運算。重建之後，讀的資料變少了，但多了一大堆乘法，瓶頸變成 compute-bound。結果序列越長越慢，122K 的時候 attention 只剩 full attention 的 0.4 倍。
所以作者提出挑選一部分token重建就好的方法，叫做selective reconstruction。
-->

---

## Selective Reconstruction

$$
\hat{X}_{\ell,g}[S,:] = A[S,:]\;B_{\ell,g}
$$

- $g$：KV head，$S$：這一步選中的 token，每個 head 各選各的
- 只重建選中的 row：成本從 $L \cdot r \cdot d_h$ 變成 $|S| \cdot r \cdot d_h$，$|S|$ 固定 **2048**，跟序列長度無關

```text
token:     [ t1 … tc | tc+1 … t2c | … ]   L 個，存成 A、B
landmark:  [   ℓ1    |     ℓ2     | … ]   L/c 個，每個 chunk 的平均 key
```

- 怎麼選：$q$ 先跟 landmark 打分數，挑分數最高的幾個 chunk

<!--
attention（matrix P）本身很稀疏，每一步真正重要的 token 只有少數幾個，所以不用把全部 L 個 token 都還原，只還原選中的就好。
因為 A 的每個 row 就是一個 token 的係數，所以只要挑出 A 裡選中的那幾個 row，乘上這個 head 的 B，就能還原那幾個 token。每個 head 關注的 token 不一樣，所以每個 head 各選各的。
這樣重建的成本就從跟 L 成正比，變成跟選中的數量成正比，論文固定選 2048 個。那要怎麼在還沒算 attention 之前就知道選誰？作者沿用 ShadowKV 的做法：prefill 的時候，把 key 每 c 個token切成一個 chunk，存每個 chunk 的平均，叫做 landmark。decode 時，query 先跟這些 landmark 做內積、算出分數，挑分數高的 chunk，再展開成 token。
-->

---

## 跨層 vs 單層

Llama-3.1-8B，RULER（64K tokens）

| 方法 | 做法 | 壓縮率 | 準確度 |
|---|---|---|---|
| Full attention | — | 1x | 91.89 |
| Single SVD | 每層各自 SVD | 8.4x | **45.71** |
| MiniCache | 跨層，cosine 合併 | **1.3x** | 45.04 |
| xKV | 跨層，concat 後一次 SVD | 8.03x | **88.50** |

- 同樣壓 8 倍，跨層比單層高了 40 幾分
- MiniCache 只壓 1.3 倍就掉到一半

<!--
先看準確度。資料集是 RULER，長度 64K，是長文本常用的 benchmark，裡面有 needle in a haystack、多跳追蹤這類任務，分數是平均。
第一個比較是跨層跟單層。Single SVD 就是每層各自做 SVD，跟 xKV 壓縮率差不多，都是 8 倍左右，但 accuracy 會爆開；xKV 則是有維持著跟 full attention 差不多。原因是同樣的記憶體預算下，單層 SVD 每層只分到很小的 rank；xKV 讓 4 層共用一份 A，相鄰層的係數又有大量重疊，所以同樣的預算可以保留更多資訊。
第二個是 MiniCache，它也是跨層，但只壓 1.3 倍準確度就掉到 45，就是前面說的，token-wise cosine similarity其實很低，直接合併會破壞資訊。
其他 baseline 和 Qwen 模型的結果趨勢也差不多。
-->

---

<!-- _class: fig -->

![](fig4.png)

<!--
接下來跟 token eviction 比，代表是 SnapKV。
在剛剛的單輪 RULER 上，SnapKV 跟 xKV 其實差不多，Llama 上 SnapKV 89.7，xKV 88.5，甚至略輸一點。
但換成多輪對話就不一樣了。這張圖是 multi-turn 的 needle in a haystack，同一份 64K 的文件，連續問 5 個不同的問題，壓縮率都是 8 倍。SnapKV 和 PyramidKV 第一輪還有 90 分左右，從第二輪開始直接掉到接近 0。
原因是 eviction 在第一輪就依照第一個問題，把它覺得不重要的 token 永久刪掉了。第二輪換了問題，需要的資訊已經不在了。xKV 只是把所有 token 近似壓縮，一個都沒刪，所以每一輪都維持在 90 分以上。
-->

---

## vs ShadowKV

Llama-3.1-8B，RULER（64K tokens），每一步選 2048 個 token

| 方法 | Key | Value | GPU 記憶體壓縮 | 準確度 |
|---|---|---|---|---|
| ShadowKV | 單層 SVD | offload 到 RAM | 9.08x | 87.17 |
| ShadowKV（V 也壓） | 單層 SVD | 單層 SVD | 5.51x | **70.94** |
| xK-SR | 跨層 SVD | offload 到 RAM | 8.90x | 89.70 |
| xKV-SR | 跨層 SVD | 跨層 SVD | 5.35x | **89.69** |

- 單層 SVD 壓不動 value，ShadowKV 只能把 value 放到 RAM，每一步走 PCIe 傳回來
- 跨層之後 value 也壓得動，全部留在 GPU

<!--
接下來跟 ShadowKV 比，它也是 SVD 加上 token selection 的做法，這裡全部都固定每一步選 2048 個 token。
ShadowKV 的 key 用單層 SVD 壓縮，但 value 沒有壓，而是整份 offload 到 RAM，每一步再把選中的 value 透過 PCIe 傳回 GPU。不壓縮 value的原因是：如果 value 也用單層 SVD 壓，accuracy 會掉不少。前面的投影片有提到，value 在單層的時候相對 key 需要很高的 rank，很難壓縮。
xKV 換成跨層之後，value 也壓得動了。xKV-SR 兩個都壓，準確度還有 89.7，所以可以全部留在 GPU 上，不用走 PCIe。下一頁會看到這對速度的影響。
-->

---

<!-- _class: fig -->

![](fig5.png)

<!--
最後看速度，在一張 A100 上跑 Llama-3.1-8B。x 軸是 batch size 跟序列長度的組合。左邊是 attention 這個運算的 speedup，右邊是端到端的 throughput。粉紅色是完整重建的 xKV，會變成 compute-bound，而且還原成本高到比 full attention 還慢。
加上 selective reconstruction 之後就快起來了。xK-SR 跟 ShadowKV 都要從 RAM 經過 PCIe 傳 value，速度差不多，xK-SR 還稍微慢一點，因為跨層的 rank 比較大，重建多了一點運算，但準確度比較高。
xKV-SR 全部留在 GPU，不用走 PCIe，是最快的。右邊的 throughput 在 122K 的時候是 full attention 的 4.23 倍。
-->

---

## Limitations

| 問題 | 影響 |
|---|---|
| 只在 prefill 壓縮一次 | 生成的 token、後續輪次的新內容都不壓縮；要壓就得每輪重做 SVD |
| 完整重建在 GPU 上反而變慢 | 要靠 SR；用運算換頻寬的取捨，GPU 不一定划算 |
| 單輪準確度不一定贏 eviction | Llama 上 SnapKV 89.68，略高於 xKV 88.50 |

> 方向：cache 持續變長時的增量壓縮，以及壓縮與還原的硬體實作

<!--
最後講這篇的限制，以及我覺得可以延伸的方向。
第一，它只在 prefill 的時候壓縮一次最初那段長 context，作者自己在 limitation 也有承認。之後 decode 生成的 token、多輪對話後面新進來的內容，都不壓縮。現在 reasoning 模型很普遍，cache 很大一部分是生成出來的，這種情況 xKV 幫助不大。
要壓縮也不是不行，可以每輪把舊的還原回來、跟新的一起重做 SVD，只是每輪都要付 O(L) 的成本，而且近似值反覆壓縮，誤差每輪都會累積。比較好的做法應該是增量更新，但論文沒有處理。
第二，完整重建在 GPU 上反而比 full attention 慢，因為多出來的運算超過了省下的讀取。這其實是用運算去換頻寬的取捨，GPU 的算力跟頻寬比例是固定的，所以不一定划算；如果是自己設計的硬體，就可以針對這個比例去設計，這是硬體可以發揮的地方。
第三，單輪的準確度不一定贏 token eviction，它的優勢主要在多輪。
所以我覺得可以延伸的方向是：cache 持續變長時的增量壓縮，以及壓縮跟還原在硬體上要怎麼做才不會變成新的瓶頸。
-->

---

<!-- _class: cover -->
<!-- _paginate: false -->

# Thanks!

<!--
以上是 xKV 的報告，謝謝大家。
-->

---

## Backup：CKA 怎麼算

1. 每層先 centering，再算 Gram：$G_\ell = (HX_\ell)(HX_\ell)^\top$，$H$：每個 token 減掉所有 token 的平均
2. 把兩層的 Gram（$L \times L$）攤平成向量
3. 算 cosine：

$$
\text{CKA}(X_1, X_2) = \frac{\text{trace}(G_1 G_2)}{\sqrt{\text{trace}(G_1^2)\,\text{trace}(G_2^2)}}
$$

- $\text{trace}(G_1 G_2)$ = 兩張表對應格相乘再加總，就是攤平後的內積
- 結果在 0 到 1 之間，對整體旋轉、整體縮放都免疫

<!--
這頁是備用的，被問到 CKA 怎麼算時再翻過來。
第一步，每一層先做 centering，也就是每個 token 減掉所有 token 的平均向量，再算 Gram matrix，得到一張 L 乘 L 的表。centering 是為了避免所有 token 共有的偏移量把每一格都灌大，讓不相關的兩層看起來很像。
第二、三步，把兩層的表攤平，算 cosine。公式裡的 trace 看起來複雜，其實因為 Gram 是對稱的，trace(G1 G2) 就是兩張表對應格相乘再加總，也就是攤平之後的內積；分母是兩張表各自的長度。
所以 CKA 就是兩張 Gram 表的 cosine similarity，值在 0 到 1 之間。整體旋轉不會改變 Gram，整體縮放會在分子分母消掉，所以這兩種變化 CKA 都看不到。
-->
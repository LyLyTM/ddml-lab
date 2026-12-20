# ddml-lab — Deep Debiased ML (DDML-U3 / JLOO) trên quần thể hữu hạn chính xác

Phòng thí nghiệm chính xác cho *Deep Debiased Machine Learning: Practical
Guide and Empirical Applications* (Chernozhukov & Shi, arXiv:2612.28545,
nộp 17/12/2026). Đã đọc abstract + toàn văn HTML Mục 1–2 (mô hình (1.1),
khai triển (2.1), kernel leave-one-out (2.2), hạng cubic (2.3), cập nhật
JLOO (2.4), Algorithm 1 factored `O(nk²)` + jackknife delete-one chính xác,
Algorithm 2 JLOO, working space Mục 2.2, sensitivity interval) và tóm tắt
kết quả Mục 3–7 qua đối chiếu độc lập; chưa đọc paper lý thuyết đồng hành
và replication code của tác giả.

**English summary.** Exact finite-population laboratory for deep debiased
machine learning: plug-in, first-order DML, DDML-U2, DDML-U3 (factored
Algorithm 1 with exact delete-one jackknife) and DDML-JLOO (Algorithm 2)
for direct functionals `E[phi(g0(X))]`. With rational populations and
polynomial/rational `phi`, bias/variance/MSE/coverage over *all*
evaluation-fold samples are computed exactly with `Fraction` arithmetic
(multiset enumeration); entropy and large-`n` regimes use float Monte Carlo
cross-checked against the exact layer. Standard library only.

## Phạm vi analogue (ghi rõ chỗ đơn giản hoá)

- Chỉ **direct functional** `θ0 = E[φ(g0(X))]`; không có counterfactual arm,
  propensity hay chain term `C3` (Appendix A.1).
- Pilot `ĝ` và ma trận `M` của working space được **điều kiện hoá** như đã
  fit trên training fold riêng — đúng cách Mục 2 phân tích bias. Không mô
  phỏng việc học residual direction (ridge/GBT, inner OOF) hay chọn `Hk`.
- Quần thể hữu hạn: mặc định `x ∈ {0,1,2}` đều, `g0 = (0, 1/2, 1)`, sai số
  pilot `r = g0 − ĝ = a(1,−2,1) + b(−1,0,1)` với `a=1/4, b=1/8`;
  `Y = g0 ± σ`. Basis hằng/tuyến tính chỉ bắt được phần `b` (capture
  `E[(Tr)²]/E[r²] = 1/13`), basis bậc hai/full bắt toàn bộ `r` (`Tr = r`).
- Entropy Bernoulli `p0 = (1/20, 1/2, 19/20)`, pilot co về `1/2`, là lớp
  float (log), còn lại chính xác tuyệt đối.

## Chạy

```bash
python3 -m unittest discover -s tests -v     # 27 test
python3 -u benchmarks/bench_ddml.py          # 15 bảng, ~72 giây
```

## Phát hiện chính (số từ benchmark; bias/RMSE)

1. **Đẳng thức khớp tuyệt đối.** U3 factored Algorithm 1 = định nghĩa
   triple-sum (2.2)–(2.3) nguyên văn; jackknife Algorithm 1 = brute-force
   delete-one; kỳ vọng giải tích của plug-in/DML/U2/U3/naive = liệt kê mọi
   mẫu, mọi basis × 5 họ φ. Với φ bậc hai, **JLOO ≡ U3 từng mẫu** (không chỉ
   kỳ vọng). Khi `Tr = r`: U3 không chệch đúng cho φ bậc hai và bậc ba, U2
   còn bias cubic `+0,0234`, φ bậc bốn U3 còn đúng `−E[r⁴] = −0,0275`.
2. **Working space là toàn bộ câu chuyện.** Capture `0` (basis hằng, vì
   `E[r]=0`): U2/U3 bias = DML bias `−0,1354` nhưng phương sai lớn hơn —
   khử chệch không bắt được hướng sai số thì chỉ mua nhiễu. Capture `1/13`
   (tuyến tính): U3 bias chỉ `−0,1354 → −0,1250`. Capture `1`: bias `0`.
   Dấu bias còn lại đúng như bài báo: φ lồi U3 thấp, φ lõm (entropy,
   `−t²`) U3 cao, và bằng `−E[(r−Tr)²]` chính xác cho φ bậc hai.
3. **Giá phương sai rất đắt ở mẫu nhỏ — plug-in thắng RMSE rất lâu.**
   φ bậc hai, σ=1/2, capture 1 (MC): n=10 plug-in RMSE `0,133` so U3
   `0,258`; n=50 `0,079` so `0,113`; mãi n≈200 mới hoà (`0,059/0,059`),
   n=400 U3 thắng `0,042` so `0,057`. Plug-in chỉ biến thiên theo `X`
   (không ăn nhiễu `Y`) nên bias `+0,052` nhỏ hơn bias DML `−0,135` trong
   kịch bản này — DML bậc một ở đây *tệ hơn plug-in cả bias lẫn RMSE*,
   đúng cảnh báo curvature bias của bài báo nhưng mạnh hơn.
4. **Bẫy own-noise có mặt trái.** Naive cộng `½φ''εᵢ²` có bias đúng `+σ²`
   (φ bậc hai). Khi σ nhỏ nó thắng RMSE mọi estimator kể cả U3 không chệch
   (n=6, σ=1/8: naive `0,186` so U3 `0,203` capture 1, `0,243` capture
   1/13); σ=1 nó nổ (`1,144`). Leave-one-out chỉ đáng giá khi nhiễu kết cục
   đủ lớn so sai số pilot.
5. **Ridge trên `M` có điểm ngọt.** η từ `0 → 1/100`: capture `1 → 0,735`,
   bias U3 `0 → −0,0039` nhưng RMSE n=6 giảm `0,239 → 0,231`; η=1 capture
   `0,096`, RMSE `0,270` tệ hơn DML. Khoảng η bài báo gợi ý (0,002–0,01 sau
   chuẩn hoá) nằm quanh vùng ngọt này trong analogue.
6. **Jackknife chính xác nhưng hiệu chuẩn kém ở n tí hon.**
   `E[Vjack]/Var(U3)` = `3,30/1,51/1,24` tại n=4/6/8 (φ bậc hai), tới
   `6,27` φ bậc bốn n=4 — jackknife *ước lượng thừa* phương sai dữ dội,
   vậy mà độ phủ 95% vẫn chỉ `0,86–0,97` vì phân phối U3 lệch/nặng đuôi và
   xấp xỉ chuẩn. Sensitivity interval: ngân sách đúng bằng |bias| thật
   (`0,125`) chỉ nâng độ phủ `0,784 → 0,895` tại n=8 capture 1/13, chưa
   tới 0,95 — ngân sách bias đúng không cứu được SE/xấp xỉ chuẩn ở mẫu tí
   hon (bài báo dùng n hàng nghìn).
7. **JLOO: thảm hoạ mẫu nhỏ, hoà ở mẫu lớn, clip quyết định.** Entropy
   n=6: JLOO clip `[0,02;0,98]` bias/RMSE `−0,253/0,481` tệ nhất bảng,
   clip lỏng `[0,001;0,999]` nổ `−3,84/6,58`, clip chặt `[0,25;0,75]` lại
   tốt nhất `+0,036/0,137`; tắt Jensen correction ở n=6 *cải thiện* RMSE
   `0,481 → 0,335` (ngược kết quả calibrated của bài báo ở n lớn). MC:
   n=20 JLOO RMSE `0,191` so U3 `0,109`; n=500 JLOO bias `−0,001` (U3 còn
   `+0,016`) và RMSE hoà `0,0263/0,0264`. LOO plug-in thuần (không score,
   không Jensen) bất ngờ mạnh ở n nhỏ–vừa (n=20 RMSE `0,099`, thắng cả U3).
8. **U3 không luôn thắng U2/JLOO theo RMSE.** φ bậc ba n=6: U3 bias `0`
   nhưng RMSE `0,434` so U2 `0,333`, JLOO `0,338`; φ bậc bốn U3 `0,911`
   so U2 `0,551`. Khử thêm một bậc bias mua bằng phương sai triple-product.
9. **Cross-fitting và chiều basis.** Hai fold 5+5 pilot khác nhau, capture
   1: U3 bias `0`, RMSE `0,184`, độ phủ jackknife gộp `0,935`; capture
   1/13 độ phủ tụt `0,849`. Thêm chiều basis không bắt hướng `r` (6 loại x:
   quad capture vẫn `0,079` như linear) chỉ tăng leverage (`max Kii`
   `3,14 → 4,93`) mà RMSE không đổi; full basis capture 1, `max Kii = 6`,
   RMSE tốt nhất. Leverage đuôi nặng: x=10 hiếm cho `Kii = 18,06` với basis
   thô nhưng RMSE U3 vẫn nhỉnh hơn basis bị chặn `x/(1+|x|)`
   (`Kii = 5,43`, capture tụt `0,165 → 0,032`) — chặn leverage đánh đổi
   capture, không miễn phí.

## Cấu trúc

- `ddml_lab/core.py` — quần thể hữu hạn Fraction, kernel/`Tr`/capture,
  plug-in/DML/U2/U3/naive/JLOO/LOO-plug-in, U3 triple-sum đối chiếu,
  jackknife Algorithm 1 + brute-force, kỳ vọng giải tích, liệt kê chính xác
  mọi mẫu (đa tập + trọng số đa thức) gồm độ phủ/sensitivity.
- `ddml_lab/extra.py` — MC float n lớn, cross-fitting chính xác 2 fold
  (gộp SE theo Algorithm 1 bước 5), leverage `K(x,x)`.
- `tests/test_core.py` — 27 test; `benchmarks/bench_ddml.py` — 15 bảng.

## Việc tiếp theo (v0.2)

Counterfactual arm + chain term `C3`/jackknife `ΔC3` Appendix A.1 với
propensity sai; học working space từ inner-OOF residual thật (ridge trên
dictionary bị chặn) thay basis cho trước; SD(CATE) qua pseudo-outcome +
delta-method jackknife đồng thời hai moment; jackknife cho JLOO và hiệu
chuẩn độ phủ theo n tới vùng bài báo; sensitivity budget suy từ
`q_Y, s_Y²` như Appendix A.2 thay ngân sách cho trước.

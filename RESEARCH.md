# Tái dựng tài liệu tiếng Việt từ ảnh trang

## Bài toán và phạm vi

Từ tập ảnh trang chưa có thứ tự, ước lượng cấu trúc vùng, phiên âm Unicode NFC và hoán vị trang rồi tái dựng đối tượng biên tập. Các nhóm thử nghiệm cần phân biệt tài liệu in, chữ viết tay và ảnh suy giảm. Độ giống hình học, độ chính xác dấu tiếng Việt và tính sửa được là ba tiêu chí độc lập.

```mermaid
flowchart LR
    I["Ảnh trang"] --> S["Chuẩn hóa và homography"]
    S --> L["Model 2 · layout và dòng"]
    L --> C["Cắt vùng đã phát hiện"]
    C --> O["Model 1 · chữ và dấu"]
    O --> M["Model 3 · quan hệ trang"]
    L --> M
    M --> F["Fusion · IR kiểu hóa"]
    F --> R["DOCX / PDF + bất định"]
```

## Phương pháp đã công bố

- CTC tổng xác suất trên các căn chỉnh hợp lệ. CRNN kết hợp CNN, recurrent encoder và CTC cho ảnh chuỗi. [Graves và cộng sự, ICML 2006](https://doi.org/10.1145/1143844.1143891) · [Shi và cộng sự, CRNN](https://arxiv.org/abs/1507.05717)
- Transformer và FPN là thành phần kiến trúc phổ biến. TrOCR là đối chứng ngoài có thể chạy với snapshot cục bộ. [Transformer](https://arxiv.org/abs/1706.03762) · [FPN](https://arxiv.org/abs/1612.03144) · [TrOCR](https://arxiv.org/abs/2109.10282)
- PhoBERT là lựa chọn semantic đối chứng về sau. Temperature scaling biến đổi logit confidence trước khi fusion. [PhoBERT](https://aclanthology.org/2020.findings-emnlp.92/) · [Guo và cộng sự, ICML 2017](https://arxiv.org/abs/1706.04599)

Các hàm loss và tín hiệu kết hợp ở đây là giả thuyết triển khai. Kết luận về tính mới cần rà soát tài liệu chuyên sâu và benchmark thực nghiệm.

## Model 1 · CNN–BiLSTM và CNN–Transformer

Ảnh vào dạng `[B,3,32,W]`, mỗi dòng có độ rộng riêng. Backbone tạo `[B,Hc,8,ceil(W/2)]`. Baseline gom trục cao, chạy BiLSTM và CTC với logits `[B,T,V]`. Improved giữ token 2D với vị trí theo hàng/cột, Transformer encoder, rồi giải mã autoregressive với causal mask. Đầu glyph trả `[B,L,V]`, ba đầu phụ lần lượt dự đoán ký tự gốc, loại dấu cấu tạo và dấu thanh.

$$
L_{ocr}=\lambda_{rec}CE(y,\hat y)+\lambda_{dia}\left(\lambda_b CE(b,\hat b)+\lambda_s CE(s,\hat s)+\lambda_t CE(t,\hat t)\right)
$$

Phân rã NFD chỉ dùng để tạo nhãn phụ. PAD được loại khỏi CE chính và token điều khiển được loại khỏi CE phụ. Backprop truyền gradient từ cả bốn đầu về decoder và visual encoder. Dấu ở đầu ra được chuẩn hóa về NFC. Đối chiếu trước/sau local context bằng cùng split, giữ nguyên ứng viên ảnh và các token được bảo vệ. [Hợp đồng OCR](docs/ocr.md)

## Model 2 · CNN detector và FPN–Transformer quan hệ

Ảnh `[B,3,H,W]` cho Q proposal theo lưới. BBox đầu ra ở dạng `[B,Q,4]` chuẩn hóa xyxy, lớp `[B,Q,C+1]`. Baseline CNN đề xuất vùng và style. Improved thêm FPN, lấy đặc trưng proposal từ nhiều scale, bias hình học và attention theo vùng. Đầu ra gồm bbox, lớp, style, size, quan hệ cha và thứ tự.

Hungarian matching chọn cặp query–ground truth với chi phí phân lớp và hình học. Matching rời rạc được tính ngoài gradient. Loss regression, GIoU, style, parent và thứ tự chạy trên tensor đã ghép và có mask theo nhãn. Loss cấu trúc phạt phần box con vượt biên box cha và phạt cặp đi ngược thứ tự được chú giải:

$$
L_{struct}=\operatorname{mean}_{(i,p)}\lVert [x_p^- - x_i^-, x_i^+ - x_p^+]_+\rVert_1+
\lambda_{read}\operatorname{mean}_{i\prec j}\operatorname{softplus}(s_i-s_j).
$$

Đây là phạt mềm theo quan hệ được chú giải. [Hợp đồng layout](docs/layout.md)

## Model 3 · Thứ tự dựa trên ảnh, chữ và layout

Ảnh `[B,P,3,H,W]`, văn bản theo ảnh, layout `[B,P,8]` và mask `[B,P]` tạo embedding từng trang. Baseline kết hợp CNN ảnh, embedding chữ và MLP cặp. Improved thêm đặc trưng layout, set attention không dùng vị trí mảng, quan hệ liền kề và đầu/cuối. Đầu cặp trả tensor `[B,P,P]`. Hạng gốc chỉ được loss và metric sử dụng.

$$
L_{order}=\lambda_r L_{rank}+\lambda_p BCE_{pair}+\lambda_a BCE_{adj}
+\lambda_h BCE_{head}+\lambda_t BCE_{tail}
+\lambda_c\frac{\sum_{i,j,k\; distinct}p_{ij}p_{jk}p_{ki}}{n(n-1)(n-2)}.
$$

Mỗi tích mô tả xác suất mềm của một chu trình có hướng. Gradient đi qua logit cặp về bộ ghép modality. Greedy và beam chạy ở inference để giữ đúng mỗi ảnh một lần. Khi vượt ngưỡng chunk, hệ thống xếp hạng thô theo điểm từng trang rồi giải mã quan hệ trong từng nhóm. [Hợp đồng ordering](docs/order.md)

## Fusion và chỉ số

Fusion giữ OCR, layout và ordering trong các biên riêng. Nhiệt độ T ngăn so trực tiếp confidence thô giữa các mô hình. Nếu có `stage_quality`, grid search chọn T bằng sai số Brier trên validation. Gating dùng `softmax(log prior + strength * calibrated confidence)`. Điểm ứng viên dựa trên confidence hướng trang, liên tục từ vựng và bằng chứng vùng đầu tài liệu. JSON giữ confidence, phương án thứ tự và vùng bất định.

CER và WER là edit distance chuẩn hóa theo số token tham chiếu. DER ở đây đo lỗi dấu trên ký tự có cùng chữ gốc trong căn chỉnh. Giữ số mẫu chữ in/viết tay, confusion và numeric accuracy để diễn giải các giá trị zero. Layout dùng AP nội suy 101 điểm theo ngưỡng IoU, đối chiếu style và thứ tự đọc trên cặp vùng được ghép. Ordering báo Kendall tau-b, Spearman, pair accuracy, exact order, adjacency và đầu/cuối theo độ dài. System giữ từng thành phần thô, chuẩn hóa chất lượng vào [0,1] và đo độ nhạy khi thay hệ số từng thành phần. [Định nghĩa và cách chạy](README.md)

## Giao thức thí nghiệm

| Nhóm | So sánh cần chạy |
|---|---|
| A | A1 CRNN, A2 Transformer chỉ CE, A3 thêm loss dấu, A4 thêm reranking bảo thủ. |
| B | B1 CNN, B2 quan hệ, B3 phạt cấu trúc, B4 style và thứ tự đọc. |
| C | C1 chỉ chữ, C2 chỉ ảnh, C3 đa phương thức, C4 thêm loss chu trình. |
| D | D1 tuần tự, D2 trọng số cố định, D3 validation tune, D4 adaptive, D5 có local AI. |
| E | Blur, noise, xoay, phối cảnh, thiếu sáng, thiếu số trang, shuffle, lỗi OCR và chữ in xen viết tay. |

Kế hoạch ablation JSON ánh xạ tên ca tới artifact địa phương. Ví dụ một ca đã có checkpoint:

```json
{"A1":{"model":{"checkpoint":"checkpoints/ocr/baseline/best.pt","manifest":"Datasets/prepared/ocr.jsonl","config":"configs/ocr.yaml","device":"cuda"}}}
```

Dùng cùng tài liệu tham chiếu, chi phí train, seed, split và chuẩn Unicode. Giữ cấu hình, hash checkpoint và manifest trong mỗi lần đo. Chạy nhiều seed, báo trung bình/độ lệch chuẩn, bootstrap theo tài liệu cho khoảng tin cậy khi đủ mẫu. Kiểm tra cả latency và memory trên cùng thiết bị. Chỉ dùng validation khi chọn hyperparameter và fusion weights. Bản tổng hợp có số lần chạy thật trong [TEST_REPORT.md](TEST_REPORT.md). Benchmark dữ liệu thật, ablation đạt chất lượng và thử nghiệm với endpoint AI hiện **NOT RUN**.

## Giới hạn và nguy cơ sai lệch

Dữ liệu giả có font, bố cục và nhiễu đơn giản. Mất cân bằng lớp, dấu lỗi, cắt vùng sai và OCR kém có thể lan qua ba stage. Bảng được suy từ các vùng ô, nên cần annotation đủ cho bảng phức tạp. Confidence cần hiệu chuẩn riêng theo miền. Độ giống render phụ thuộc font, renderer, kích thước trang và cách đo. Profile trình bày và suy luận font chưa xác nhận phục hồi chính xác. Không suy ra nội dung tài liệu khi không có bằng chứng nhận dạng.

Mở rộng luận văn theo thứ tự dữ liệu và nhãn đáng tin cậy, huấn luyện và so sánh có kiểm soát, rồi dewarp, chữ viết tay thực, bảng nâng cao và độ chính xác hình thức hành chính.

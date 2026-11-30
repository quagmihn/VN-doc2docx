# Mô hình sắp thứ tự trang

`models.model3_order.OrderModel` nhận ảnh `[B,P,3,H,W]`, văn bản OCR theo
thứ tự ảnh, đặc trưng layout `[B,P,8]` và mặt nạ `page_mask` `[B,P]`.
Chỉ hàm loss và metric đọc `ranks` (nhỏ hơn nghĩa là xuất hiện sớm hơn).
Giá trị âm đánh dấu nhãn thiếu. Hoán vị kết quả chứa chỉ số ban đầu của
mỗi trang thật đúng một lần, kể cả khi trang đó được gắn cờ trùng.

Baseline ghép CNN chia sẻ, embedding văn bản có thể học và số trang OCR.
MLP tạo logit cặp phản đối xứng, cộng với hiệu điểm thứ tự trang. Bản cải tiến ghép ảnh, layout, embedding
đầu và cuối văn bản có thể học, và số trang đọc được từ OCR. Self-attention
có mặt nạ và không dùng embedding vị trí đầu vào. Đầu dự đoán hướng cặp
dùng ngữ cảnh tài liệu và văn bản, với logit `[b,i,j]` dương thiên về
`i` đứng trước `j`. Hàm `semantic_order_consistency_loss` của bản cải tiến thêm kỳ vọng chu trình có
hướng qua ba trang khác nhau để phạt vi phạm tính bắc cầu. Có thể tắt
từng modality hoặc loss nhất quán bằng `use_visual`, `use_text`,
`use_layout` và `consistency`.

Ba đầu dự đoán riêng học quan hệ liền kề có hướng, trang đầu và trang
cuối. Loss dùng trọng số `adjacency`, `head`, `tail`. Giải mã dùng
log-xác suất từ các đầu này với trọng số `adjacency_decode_weight` và
`endpoint_decode_weight`. Cấu hình `auxiliary_heads: false` tắt các đầu
phụ trong cả loss và giải mã.

Giải mã greedy dùng một ứng viên ở mỗi bước. Beam search giữ tối đa
`beam_width` ứng viên, mặc định 8, và trả tối đa `top_k` kết quả.
Confidence là trung bình nhân xác suất hướng cặp theo thứ tự đã chọn,
cần hiệu chuẩn trên validation trước khi diễn giải thành xác suất tài
liệu được sắp đúng. Số trang rõ dạng `Trang 2/5` hoặc `Page 2 of 5`
có thể gợi ý vị trí trang thiếu. Cờ OCR chỉ dựa trên bằng chứng trực
tiếp như ô văn bản rỗng hoặc ký tự thay thế Unicode. So sánh tensor ảnh
phát hiện bản sao trùng pixel.

Pairwise accuracy tổng hợp trên các cặp đủ hai nhãn và khác hạng.
Kendall tau-b xét cả số cặp nhãn đồng hạng. Exact sequence match
cho phép hoán đổi các trang đồng hạng. Spearman rho là trung bình theo
tài liệu có thứ hạng biến thiên, dùng hạng trung bình khi đồng hạng.
Adjacency accuracy đo tỷ lệ quan hệ có hướng giữa hai hạng liên tiếp
được khôi phục. First và last page accuracy chấp nhận mọi trang có
hạng cực trị tương ứng trong các trang được gán nhãn. Cùng bộ metric
được báo cáo theo số trang đầu vào thật với tiền tố `length_{n}_`.

# OCR tiếng Việt theo dòng

`models.model1_ocr.OCRModel` nhận ảnh RGB đã đổi kích thước, tensor
`images` có dạng `[B, 3, 32, W]` và tensor `widths` có độ rộng hợp lệ
tính theo pixel. Batch huấn luyện có thêm `texts`, batch đánh giá có thể
có `handwritten` với một giá trị Boolean cho mỗi dòng. Bảng ký tự mặc định
có chữ Việt hoa và thường, chữ ASCII, số và các dấu câu thông dụng. Văn bản
được chuẩn hóa NFC, ký tự ngoài bảng được ánh xạ sang token chưa biết.

- `baseline` dùng CNN, BiLSTM với độ dài biến thiên, CTC và giải mã greedy.
  Với transcript có ký tự lặp liền nhau, độ rộng sau CNN phải chứa được
  token phân cách CTC. Batch không hợp lệ báo lỗi để phát hiện lỗi crop
  hoặc resize trong bộ dữ liệu.
- `improved` giữ đặc trưng CNN 2D, mã hóa vị trí hàng và cột, rồi dùng
  Transformer encoder-decoder tự hồi quy. Hàm mất mát gồm cross-entropy
  ký tự đích và ba đầu phân loại học được cho chữ cái gốc, dấu cấu tạo
  nguyên âm và dấu thanh.
  Các vị trí padding không tham gia loss. Trọng số mặc định cho tổng các
  nhóm là 0,25. `diacritic=0` dùng để chạy ablation.
- `predict` trả về văn bản, confidence và danh sách giả thuyết. Confidence
  là trung bình nhân xác suất các bước giải mã, chưa qua hiệu chỉnh.
  `max_length` giới hạn số bước Transformer và `beam_size` điều khiển số
  giả thuyết. Khi có nhiều giả thuyết, `context_scorer` là hàm chấm điểm
  cục bộ tùy chọn. Hàm chỉ đổi thứ tự các giả thuyết có confidence thấp,
  gần nhau và giữ nguyên các token chứa số, địa chỉ, URL hoặc viết hoa.

`evaluation.ocr_metrics` tính CER, WER, DER, độ chính xác token số và
exact match chung, theo chữ in và theo chữ viết tay. CER giữ khoảng trắng,
WER tách theo khoảng trắng. Cả hai chuẩn hóa NFC và phân biệt hoa thường.
DER đo tỷ lệ sai dấu trong các cặp ký tự căn chỉnh có cùng ký tự gốc và có
dấu ở ít nhất một phía. Lỗi đổi chữ gốc, thêm và bỏ ký tự được phản ánh
trong CER. Thống kê nhầm dấu theo cặp qua `diacritic_confusions`. Một
token số có thể có dấu phân cách như trong ngày hoặc số thập phân. Token
số thêm vào được tính là lỗi. Các tỷ lệ dùng tổng số cơ hội của từng nhóm
với mẫu số tối thiểu là một. Các phép đo trên fixture tổng hợp chỉ xác
minh việc thực thi và tính đúng của phép đo.

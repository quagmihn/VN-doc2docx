# Vấn đề còn mở

| Mục | Bằng chứng và ảnh hưởng | Bước xử lý |
|---|---|---|
| KI-001 — Thiếu dữ liệu và checkpoint thật | Các lần train/eval hiện dùng fixture. CER cao và mAP bằng 0 sau hai batch là kết quả smoke. Benchmark chữ in, viết tay, độ bền và ablation từ dữ liệu thật là NOT RUN. | Chuẩn bị dữ liệu có quyền sử dụng, khóa split nguồn, nạp pretrained phù hợp và đo trên tập giữ lại. |
| KI-002 — Adapter nhà phát hành | Bộ nhập chuẩn hỗ trợ JSON/JSONL, CSV, COCO, Parquet và file cục bộ. ViDocParse và Viet-Handwriting-OCR có điều kiện quyền như danh mục. XML nét bút HANDS và cấu trúc riêng của các bản phát hành chưa được nhập thực tế. | Kiểm tra schema và viết ánh xạ riêng từ mẫu được cấp quyền trước khi nhập toàn bộ. [Danh mục](dataset-needed.txt) |
| KI-003 — DOCX nguồn và bố cục khó | LibreOffice vắng trên máy nên bước raster hóa DOCX chưa chạy. Font gốc, cột, phân trang, hình học chính xác của PDF, dewarp ảnh cong, phương trình editable và GriTS/TEDS đầy đủ còn giới hạn. | Nghiệm thu bằng tài liệu và trình soạn thảo thực, bổ sung annotation để kiểm tra bảng/cột. |
| KI-004 — Local AI và đối chứng | Endpoint loopback có kiểm tra schema và fallback. Chưa có server/model thật chạy A4/D5. TrOCR đã smoke với snapshot nhỏ khởi tạo tổng hợp, chưa có trọng số tiếng Việt được xác minh. | Chạy đo bảo toàn tên, số và điều khoản trên candidate/reference thực. |
| KI-005 — Bàn giao | Git cục bộ chưa có HEAD. Checkpoint cũ thiếu digest manifest không dùng được với resume mới, nhưng có thể warm-start tensor tương thích. | Sau review tệp, tạo baseline Git khi được yêu cầu. |
| KI-006 — App Server | CLI thấy và chạy được Superpowers. Probe App Server báo metadata khác. | Duy trì workflow CLI và xác minh riêng nếu tích hợp qua App Server. |
| KI-007 — Chunking ordering | Sắp trang lớn theo rank thô rồi giải mã cục bộ. Quan hệ xuyên nhóm chỉ có xấp xỉ. | Đo độ lỗi theo chiều dài và so sánh với giải mã toàn cục. |
| KI-008 — Thí nghiệm nghiên cứu | Có bộ đo và runner cho A–E. Confidence intervals, so sánh đa seed và hiệu chuẩn trên miền thật chưa chạy. | Lập ngân sách thí nghiệm và báo các ca chưa có kết quả là NOT RUN. |

# Nhật ký quyết định

## D-001 — Bàn giao cục bộ trong Git

Ngày 2026-11-30. Thư mục hiện tại là phạm vi làm việc và được khởi tạo Git cục bộ trên `main`. Phiên thiết lập để người dùng rà soát tệp trước commit đầu tiên. Tài liệu dự án cung cấp trạng thái bàn giao cho cả phiên Codex mới và phiên được resume. Kết quả CLI kiểm tra trên máy này nằm tại [TEST_REPORT.md](TEST_REPORT.md).

## D-002 — Graph cấu trúc cục bộ

Dùng Graphify AST cho source và cấu trúc Markdown. Graph JSON và báo cáo có thể đưa vào Git sau khi rà soát. HTML, cache và bản graph cũ lưu cục bộ. [.graphifyignore](.graphifyignore) loại trừ plugin/skill, nguyên liệu tài liệu, dữ liệu nhạy cảm và artifacts khỏi corpus. Bản graph cũ được lưu riêng để có thể đối chiếu.

## D-003 — Phạm vi nghiên cứu và MVP cần xác nhận

Đặc tả kiến trúc ban đầu đặt adapter nhẹ để giao MVP tài liệu in. Đặc tả triển khai của người dùng yêu cầu đúng ba mô hình nghiên cứu PyTorch độc lập cho OCR/HTR, layout và page ordering, mỗi mô hình có baseline, phiên bản cải tiến, hàm cải tiến có gradient, train/eval riêng và checkpoint. Prompt cũng nêu fusion có hiệu chuẩn, ablation và sản phẩm DOCX/PDF có thể truy xuất nội dung.

Phiên này giữ cả hai mục tiêu và ghi phần giao nhau vào mốc IR. Trước khi chọn adapter hoặc kiến trúc trainable cho mốc học phần, xác nhận tiêu chí chấm nào cần đạt ở mốc đó và vai trò của từng adapter. Nếu cả hai áp dụng, đề xuất dùng adapter làm đối chứng hoặc backend tích hợp và giữ mô hình nghiên cứu là thành phần có thể huấn luyện, rồi ghi quyết định cập nhật.

## D-004 — Ba mô hình PyTorch làm kiến trúc triển khai

Chốt theo yêu cầu triển khai ngày 2026-11-30. Ba mô hình trainable độc lập nằm trong `models/`, với entry point theo đặc tả hiện tại ở `training/`, `evaluation/`, `pipeline.py`, `main.py` và `app.py`. Stack adapter ban đầu là phương án đối chứng hoặc tối ưu triển khai sau khi có benchmark. TrOCR là đối chứng cục bộ tùy chọn.

Đường dẫn yêu cầu `~/Project/vn-doc2Docx` được tạo làm liên kết tới workspace vật lý `~/Project/vn-docs2Docx` đang chứa Git, skills và lịch sử bàn giao. Môi trường dùng Python 3.12 và PyTorch 2.8.0 CUDA 12.6 được cài trong `.venv`, với fallback CPU đã kiểm tra.

Demo dùng nhãn tổng hợp, mô hình smoke dùng checkpoint có dấu nguồn tổng hợp. Pipeline tách hai mode để báo provenance. Resume khớp hash manifest. Khi chọn checkpoint, đọc kết quả validation và đối chiếu nhóm nguồn trước đánh giá test.

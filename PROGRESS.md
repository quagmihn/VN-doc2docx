# Tiến độ và bàn giao

## 2026-11-30 — Thiết lập Codex

- **Workspace** — `vn-docs2Docx`, Git cục bộ trên `main`, chưa có commit đầu tiên. Đã kiểm kê cấu trúc và lưu graph cũ tại `.graphify-backups/2026-11-30-before-setup/`.
- **M0 hoàn tất** — Có hướng dẫn [AGENTS.md](AGENTS.md), bộ tài liệu bàn giao, ba skill dự án, bộ lọc Git/Graphify và graph cục bộ. Giữ nguyên `init_prompt.txt` và hook Codex có sẵn.
- **Đã xác minh** — Codex khám phá ba skill, phiên CLI mới đọc bàn giao, resume phục hồi thread thử. Graphify chạy update, truy vấn và chặn đường dẫn giả theo bộ lọc. Xem lệnh và kết quả tại [TEST_REPORT.md](TEST_REPORT.md).
- **Còn mở** — Ứng dụng ở giai đoạn đặc tả. Chưa có mã ứng dụng, manifest dependency, dataset đã xác minh hay test suite. Các giới hạn và khác biệt giữa hai đặc tả nằm ở [KNOWN_ISSUES.md](KNOWN_ISSUES.md) và [DECISIONS.md](DECISIONS.md).

**Bước tiếp theo** — Xác nhận tiêu chí mốc học phần theo D-003, rồi lập fixture với tiếng Việt và một bảng có ô gộp để nghiệm thu hợp đồng IR. [Kế hoạch mốc IR](PLANS.md)

## 2026-11-30 — Bản triển khai PyTorch

- Workspace vật lý `vn-docs2Docx`, đường dẫn được yêu cầu `vn-doc2Docx` trỏ tới cùng repo. Đặc tả người dùng chốt ba mô hình trainable độc lập, ghi tại D-004.
- Đã triển khai Python, cấu hình YAML, dữ liệu tổng hợp, IR, huấn luyện, eval, fusion, CLI, hai bộ xuất và UI. Bàn giao qua [README.md](README.md), [RESEARCH.md](RESEARCH.md) và [ARCHITECTURE.md](ARCHITECTURE.md).
- Đã chạy train/eval cả sáu biến thể trên CPU, smoke CUDA cho ba bản improved, pipeline fixture và pipeline checkpoint tổng hợp. Xem kết quả và lệnh đã chạy trong [TEST_REPORT.md](TEST_REPORT.md).
- Review độc lập phát hiện rò rỉ ảnh trùng, resume provenance và vùng văn bản con bị bỏ. Bản sửa vào loader, checkpoint và exporter có regression xác minh.
- **Bước tiếp theo** — Chọn tập có quyền truy cập, kiểm tra schema trên mẫu, cấu hình split nguồn và train một baseline dữ liệu thật. Xem [PLANS.md](PLANS.md) và [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

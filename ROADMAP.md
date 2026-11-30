# Lộ trình

| Mốc | Trạng thái | Tiêu chí kiểm tra |
|---|---|---|
| M0 — Môi trường Codex | Hoàn tất | Discovery skill, Graphify, bàn giao và resume. |
| M1 — IR và dữ liệu | Smoke đạt | Manifest, kiểm soát split, fixture và round-trip JSON có dấu. |
| M2 — Ba mô hình | Smoke đạt | Sáu cấu hình huấn luyện CPU, ba biến thể CUDA, checkpoint và eval độc lập. |
| M3 — Fusion, xuất tài liệu, UI | Smoke đạt | Chạy fixture và checkpoint, DOCX có đối tượng chỉnh sửa, PDF trích xuất chữ, UI cục bộ. |
| M4 — Chất lượng tài liệu in | Chờ dữ liệu | CER/WER/DER, mAP, ordering và score end-to-end trên split theo nhóm nguồn. |
| M5 — Mở rộng luận văn | Chờ baseline thật | Alpha cho chữ viết tay thực, ảnh cong, phục hồi bảng phức tạp và kiểm chứng định dạng hành chính. |

[PLANS.md](PLANS.md) giữ bước triển khai gần nhất. [KNOWN_ISSUES.md](KNOWN_ISSUES.md) ghi các giới hạn và phụ thuộc.
